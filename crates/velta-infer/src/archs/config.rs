use std::path::Path;

use serde_json::Value;

use crate::error::{InferError, InferResult};

/// Per-layer token mixer kind in hybrid architectures (e.g., Qwen3.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    FullAttention,
    LinearAttention,
}

/// Pre-quantized checkpoint metadata parsed from `config.json` (`quantization_config`)
/// or `quantize_config.json` for zero-requantization direct loading (Stage 2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreQuantFormat {
    Awq {
        bits: u32,
        group_size: usize,
        zero_point: bool,
        version: String,
        modules_to_not_convert: Vec<String>,
    },
    Gptq {
        bits: u32,
        group_size: usize,
        sym: bool,
        desc_act: bool,
        checkpoint_format: String,
        modules_to_not_convert: Vec<String>,
    },
    CompressedTensors {
        bits: u32,
        group_size: usize,
        sym: bool,
        ignore: Vec<String>,
    },
}

impl PreQuantFormat {
    pub fn label(&self) -> &'static str {
        match self {
            PreQuantFormat::Awq { .. } => "AWQ",
            PreQuantFormat::Gptq { .. } => "GPTQ",
            PreQuantFormat::CompressedTensors { .. } => "CompressedTensors/ModelSlim",
        }
    }

    pub fn group_size(&self) -> usize {
        match self {
            PreQuantFormat::Awq { group_size, .. }
            | PreQuantFormat::Gptq { group_size, .. }
            | PreQuantFormat::CompressedTensors { group_size, .. } => *group_size,
        }
    }
}

/// Unified model configuration parsed from HuggingFace `config.json` across
/// `qwen3`, `qwen2`, `qwen3_5`, and `qwen3_5_text` (including nested `text_config`).
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,

    // Hybrid linear-attention (Qwen3.5 Gated DeltaNet) fields
    pub layer_types: Vec<LayerKind>,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    /// Whether `RMSNorm` weights use `1.0 + weight` parameterization (true for Qwen3.5).
    pub rms_norm_add_one: bool,
    /// Whether full-attention `q_proj` includes a fused sigmoid output gate (`2 * num_heads * head_dim`).
    pub attn_output_gate: bool,
    /// Optional pre-quantized checkpoint format (AWQ / GPTQ / CompressedTensors / ModelSlim).
    pub pre_quant: Option<PreQuantFormat>,

    // Sparse MoE (Qwen3-MoE / Qwen3MoeForCausalLM) fields
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub decoder_sparse_step: usize,
    pub mlp_only_layers: Vec<usize>,
}

impl ModelConfig {
    pub fn from_model_dir(model_dir: &Path) -> InferResult<Self> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| {
            InferError::Config(format!("failed to read {}: {e}", path.display()))
        })?;
        let mut cfg = Self::from_json_str(&text)?;
        // Also check standalone `quantize_config.json` (used by AutoGPTQ / some AWQ exports)
        if cfg.pre_quant.is_none() {
            let qpath = model_dir.join("quantize_config.json");
            if qpath.is_file() {
                if let Ok(qtext) = std::fs::read_to_string(&qpath) {
                    if let Ok(qval) = serde_json::from_str::<Value>(&qtext) {
                        cfg.pre_quant = parse_quantization_config(&qval);
                    }
                }
            }
        }
        Ok(cfg)
    }

    pub fn from_json_str(text: &str) -> InferResult<Self> {
        let root: Value = serde_json::from_str(text)?;
        let root_model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen3")
            .to_string();

        // Qwen3.5 VLM checkpoints nest language model parameters under `text_config`.
        let cfg = root.get("text_config").unwrap_or(&root);

        let model_type = cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or(&root_model_type)
            .to_string();

        let is_qwen3_5 = model_type.starts_with("qwen3_5")
            || root_model_type.starts_with("qwen3_5");

        let vocab_size = req_usize(cfg, "vocab_size")?;
        let hidden_size = req_usize(cfg, "hidden_size")?;
        let moe_intermediate_size_opt = opt_usize(cfg, "moe_intermediate_size");
        let intermediate_size = opt_usize(cfg, "intermediate_size")
            .or(moe_intermediate_size_opt)
            .ok_or_else(|| {
                InferError::Config(
                    "config.json missing integer field 'intermediate_size' (or 'moe_intermediate_size')"
                        .into(),
                )
            })?;
        let num_hidden_layers = req_usize(cfg, "num_hidden_layers")?;
        let num_attention_heads = req_usize(cfg, "num_attention_heads")?;
        let num_key_value_heads =
            opt_usize(cfg, "num_key_value_heads").unwrap_or(num_attention_heads);
        let head_dim = opt_usize(cfg, "head_dim")
            .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
        let rms_norm_eps = opt_f64(cfg, "rms_norm_eps").unwrap_or(1e-6);

        let rope_params = cfg.get("rope_parameters").or_else(|| cfg.get("rope_scaling"));
        let rope_theta = opt_f64(cfg, "rope_theta")
            .or_else(|| rope_params.and_then(|rp| opt_f64(rp, "rope_theta")))
            .unwrap_or(1_000_000.0);
        let partial_rotary_factor = opt_f64(cfg, "partial_rotary_factor")
            .or_else(|| rope_params.and_then(|rp| opt_f64(rp, "partial_rotary_factor")))
            .unwrap_or(if is_qwen3_5 { 0.25 } else { 1.0 });

        let max_position_embeddings =
            opt_usize(cfg, "max_position_embeddings").unwrap_or(32768);
        let tie_word_embeddings = opt_bool(cfg, "tie_word_embeddings")
            .or_else(|| opt_bool(&root, "tie_word_embeddings"))
            .unwrap_or(false);
        let attention_bias = opt_bool(cfg, "attention_bias")
            .unwrap_or_else(|| model_type == "qwen2");

        let bos_token_id = opt_u32(cfg, "bos_token_id")
            .or_else(|| opt_u32(&root, "bos_token_id"));
        let eos_token_ids = parse_eos_ids(cfg.get("eos_token_id"))
            .or_else(|| parse_eos_ids(root.get("eos_token_id")))
            .unwrap_or_else(|| vec![151645, 151643]);

        // Layer types for hybrid models
        let layer_types = if let Some(arr) = cfg.get("layer_types").and_then(|v| v.as_array()) {
            let mut kinds = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().unwrap_or("full_attention");
                if s.contains("linear") || s.contains("deltanet") {
                    kinds.push(LayerKind::LinearAttention);
                } else {
                    kinds.push(LayerKind::FullAttention);
                }
            }
            kinds
        } else if is_qwen3_5 {
            let interval = opt_usize(cfg, "full_attention_interval").unwrap_or(4).max(1);
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        LayerKind::FullAttention
                    } else {
                        LayerKind::LinearAttention
                    }
                })
                .collect()
        } else {
            vec![LayerKind::FullAttention; num_hidden_layers]
        };

        let linear_conv_kernel_dim = opt_usize(cfg, "linear_conv_kernel_dim").unwrap_or(4);
        let linear_num_key_heads =
            opt_usize(cfg, "linear_num_key_heads").unwrap_or(num_key_value_heads);
        let linear_num_value_heads =
            opt_usize(cfg, "linear_num_value_heads").unwrap_or(num_attention_heads);
        let linear_key_head_dim = opt_usize(cfg, "linear_key_head_dim").unwrap_or(head_dim);
        let linear_value_head_dim = opt_usize(cfg, "linear_value_head_dim").unwrap_or(head_dim);

        let rms_norm_add_one = opt_bool(cfg, "rms_norm_add_one").unwrap_or(is_qwen3_5);
        let attn_output_gate = opt_bool(cfg, "attn_output_gate").unwrap_or(is_qwen3_5);
        let pre_quant = cfg
            .get("quantization_config")
            .or_else(|| root.get("quantization_config"))
            .and_then(parse_quantization_config);

        let num_experts = opt_usize(cfg, "num_experts")
            .or_else(|| opt_usize(cfg, "num_local_experts"))
            .unwrap_or(0);
        let num_experts_per_tok = opt_usize(cfg, "num_experts_per_tok").unwrap_or(0);
        let moe_intermediate_size = moe_intermediate_size_opt.unwrap_or(intermediate_size);
        let norm_topk_prob = opt_bool(cfg, "norm_topk_prob").unwrap_or(false);
        let decoder_sparse_step = opt_usize(cfg, "decoder_sparse_step").unwrap_or(1).max(1);
        let mlp_only_layers = cfg
            .get("mlp_only_layers")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();

        Ok(Self {
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            partial_rotary_factor,
            max_position_embeddings,
            tie_word_embeddings,
            attention_bias,
            bos_token_id,
            eos_token_ids,
            layer_types,
            linear_conv_kernel_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            rms_norm_add_one,
            attn_output_gate,
            pre_quant,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            norm_topk_prob,
            decoder_sparse_step,
            mlp_only_layers,
        })
    }

    pub fn is_hybrid_qwen35(&self) -> bool {
        self.model_type.starts_with("qwen3_5")
            || self.layer_types.contains(&LayerKind::LinearAttention)
    }

    pub fn is_qwen3_moe(&self) -> bool {
        self.model_type == "qwen3_moe" || (self.num_experts > 0 && self.num_experts_per_tok > 0)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 0
            && !self.mlp_only_layers.contains(&layer_idx)
            && (layer_idx + 1).is_multiple_of(self.decoder_sparse_step)
    }
}

fn req_usize(v: &Value, key: &str) -> InferResult<usize> {
    opt_usize(v, key)
        .ok_or_else(|| InferError::Config(format!("config.json missing integer field '{key}'")))
}

fn opt_usize(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(|x| x.as_u64()).map(|x| x as usize)
}

fn opt_u32(v: &Value, key: &str) -> Option<u32> {
    v.get(key).and_then(|x| x.as_u64()).map(|x| x as u32)
}

fn opt_f64(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_f64())
}

fn opt_bool(v: &Value, key: &str) -> Option<bool> {
    v.get(key).and_then(|x| x.as_bool())
}

fn parse_quantization_config(v: &Value) -> Option<PreQuantFormat> {
    let method = v
        .get("quant_method")
        .and_then(|x| x.as_str())
        .map(|s| s.to_ascii_lowercase());

    let parse_group_size = |val: &Value, default: usize| -> usize {
        if let Some(gs) = val.get("group_size").and_then(|x| x.as_i64()) {
            if gs <= 0 {
                0
            } else {
                gs as usize
            }
        } else {
            default
        }
    };

    let parse_str_list = |val: &Value, key: &str| -> Vec<String> {
        val.get(key)
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    };

    match method.as_deref() {
        Some("awq") => Some(PreQuantFormat::Awq {
            bits: opt_u32(v, "bits").unwrap_or(4),
            group_size: parse_group_size(v, 128),
            zero_point: opt_bool(v, "zero_point").unwrap_or(true),
            version: v
                .get("version")
                .and_then(|x| x.as_str())
                .unwrap_or("gemm")
                .to_ascii_lowercase(),
            modules_to_not_convert: parse_str_list(v, "modules_to_not_convert"),
        }),
        Some("gptq") | Some("gptq_marlin") => Some(PreQuantFormat::Gptq {
            bits: opt_u32(v, "bits").unwrap_or(4),
            group_size: parse_group_size(v, 128),
            sym: opt_bool(v, "sym").unwrap_or(false),
            desc_act: opt_bool(v, "desc_act").unwrap_or(false),
            checkpoint_format: v
                .get("checkpoint_format")
                .and_then(|x| x.as_str())
                .unwrap_or("gptq")
                .to_ascii_lowercase(),
            modules_to_not_convert: parse_str_list(v, "modules_to_not_convert"),
        }),
        Some("compressed-tensors") | Some("modelslim") => {
            let group_size = v
                .get("config_groups")
                .and_then(|g| g.as_object())
                .and_then(|map| map.values().next())
                .and_then(|g0| g0.get("weights"))
                .map(|w| parse_group_size(w, 128))
                .unwrap_or_else(|| parse_group_size(v, 128));
            let sym = v
                .get("config_groups")
                .and_then(|g| g.as_object())
                .and_then(|map| map.values().next())
                .and_then(|g0| g0.get("weights"))
                .and_then(|w| opt_bool(w, "symmetric"))
                .unwrap_or_else(|| opt_bool(v, "sym").unwrap_or(true));
            let bits = v
                .get("config_groups")
                .and_then(|g| g.as_object())
                .and_then(|map| map.values().next())
                .and_then(|g0| g0.get("weights"))
                .and_then(|w| opt_u32(w, "num_bits"))
                .unwrap_or_else(|| opt_u32(v, "bits").unwrap_or(4));
            Some(PreQuantFormat::CompressedTensors {
                bits,
                group_size,
                sym,
                ignore: parse_str_list(v, "ignore"),
            })
        }
        None => {
            // Standalone AutoGPTQ `quantize_config.json` often omits `quant_method`.
            if v.get("bits").is_some() && v.get("group_size").is_some() {
                if v.get("zero_point").is_some() {
                    Some(PreQuantFormat::Awq {
                        bits: opt_u32(v, "bits").unwrap_or(4),
                        group_size: parse_group_size(v, 128),
                        zero_point: opt_bool(v, "zero_point").unwrap_or(true),
                        version: v
                            .get("version")
                            .and_then(|x| x.as_str())
                            .unwrap_or("gemm")
                            .to_ascii_lowercase(),
                        modules_to_not_convert: parse_str_list(v, "modules_to_not_convert"),
                    })
                } else {
                    Some(PreQuantFormat::Gptq {
                        bits: opt_u32(v, "bits").unwrap_or(4),
                        group_size: parse_group_size(v, 128),
                        sym: opt_bool(v, "sym").unwrap_or(false),
                        desc_act: opt_bool(v, "desc_act").unwrap_or(false),
                        checkpoint_format: v
                            .get("checkpoint_format")
                            .and_then(|x| x.as_str())
                            .unwrap_or("gptq")
                            .to_ascii_lowercase(),
                        modules_to_not_convert: parse_str_list(v, "modules_to_not_convert"),
                    })
                }
            } else {
                None
            }
        }
        Some(_) => None,
    }
}

fn parse_eos_ids(val: Option<&Value>) -> Option<Vec<u32>> {
    let v = val?;
    if let Some(id) = v.as_u64() {
        return Some(vec![id as u32]);
    }
    if let Some(arr) = v.as_array() {
        let ids: Vec<u32> = arr
            .iter()
            .filter_map(|x| x.as_u64().map(|n| n as u32))
            .collect();
        if !ids.is_empty() {
            return Some(ids);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_qwen3_and_nested_qwen35_configs() {
        let q3 = r#"{
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "tie_word_embeddings": true,
            "eos_token_id": [151645, 151643]
        }"#;
        let c3 = ModelConfig::from_json_str(q3).unwrap();
        assert_eq!(c3.model_type, "qwen3");
        assert_eq!(c3.head_dim, 128);
        assert!(!c3.is_hybrid_qwen35());
        assert!(!c3.rms_norm_add_one);
        assert_eq!(c3.eos_token_ids, vec![151645, 151643]);

        let q35 = r#"{
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "hidden_size": 1024,
                "intermediate_size": 3584,
                "num_hidden_layers": 8,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 },
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 16,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "full_attention_interval": 4
            }
        }"#;
        let c35 = ModelConfig::from_json_str(q35).unwrap();
        assert!(c35.is_hybrid_qwen35());
        assert!(c35.rms_norm_add_one);
        assert_eq!(c35.partial_rotary_factor, 0.25);
        assert_eq!(c35.layer_types.len(), 8);
        assert_eq!(c35.layer_types[0], LayerKind::LinearAttention);
        assert_eq!(c35.layer_types[3], LayerKind::FullAttention);
        assert_eq!(c35.layer_types[7], LayerKind::FullAttention);
    }

    #[test]
    fn parse_awq_gptq_and_compressed_tensors_quant_configs() {
        let awq_json = r#"{
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 5120,
            "intermediate_size": 25600,
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "quantization_config": {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "zero_point": true,
                "version": "gemm",
                "modules_to_not_convert": ["lm_head"]
            }
        }"#;
        let c = ModelConfig::from_json_str(awq_json).unwrap();
        assert_eq!(
            c.pre_quant,
            Some(PreQuantFormat::Awq {
                bits: 4,
                group_size: 128,
                zero_point: true,
                version: "gemm".into(),
                modules_to_not_convert: vec!["lm_head".into()],
            })
        );

        let gptq_json = r#"{
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "quantization_config": {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": -1,
                "sym": true,
                "desc_act": false,
                "checkpoint_format": "gptq_v2"
            }
        }"#;
        let g = ModelConfig::from_json_str(gptq_json).unwrap();
        assert_eq!(
            g.pre_quant,
            Some(PreQuantFormat::Gptq {
                bits: 4,
                group_size: 0,
                sym: true,
                desc_act: false,
                checkpoint_format: "gptq_v2".into(),
                modules_to_not_convert: vec![],
            })
        );
    }

    #[test]
    fn parse_qwen3_moe_30b_a3b_gptq_config() {
        let moe_json = r#"{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 768,
            "norm_topk_prob": true,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [0],
            "tie_word_embeddings": false,
            "quantization_config": {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": true,
                "desc_act": false
            }
        }"#;
        let c = ModelConfig::from_json_str(moe_json).unwrap();
        assert!(c.is_qwen3_moe());
        assert!(!c.is_hybrid_qwen35());
        assert_eq!(c.num_experts, 128);
        assert_eq!(c.num_experts_per_tok, 8);
        assert_eq!(c.moe_intermediate_size, 768);
        assert!(c.norm_topk_prob);
        assert_eq!(c.decoder_sparse_step, 1);
        assert!(!c.is_moe_layer(0));
        assert!(c.is_moe_layer(1));
        assert!(matches!(
            c.pre_quant,
            Some(PreQuantFormat::Gptq {
                bits: 4,
                group_size: 128,
                sym: true,
                desc_act: false,
                ..
            })
        ));
    }
}
