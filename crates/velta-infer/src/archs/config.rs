use std::path::Path;

use serde_json::Value;

use crate::error::{InferError, InferResult};

/// High-level model architecture family resolved from HuggingFace `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Qwen3,
    Qwen35,
    Qwen3Moe,
    Qwen4Moe,
    NemotronH,
    Llama,
}

/// Per-layer token / channel mixer kind in standard and hybrid architectures
/// (Qwen3.5 Gated DeltaNet, Qwen4 QSA, Nemotron-H Mamba-2 + MoE, DeepSeek MLA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    FullAttention,
    LinearAttention,
    QsaSparseAttention,
    Mamba2,
    MlaAttention,
    MlpOnly,
    MoeOnly,
}

/// Rotary positional embedding scaling configuration (`rope_scaling` / `rope_parameters`).
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScaling {
    None,
    Linear {
        factor: f64,
    },
    Yarn {
        factor: f64,
        original_max_position_embeddings: usize,
        beta_fast: f64,
        beta_slow: f64,
        mscale: f64,
        mscale_all_dim: f64,
    },
    Mrope {
        mrope_section: [usize; 3],
        mrope_interleaved: bool,
    },
    /// HuggingFace Llama-3.1 / 3.2 wavelength-based smooth RoPE frequency scaling.
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: usize,
    },
}

/// Vision encoder (ViT) configuration parsed from `vision_config` in Qwen3.5 / Qwen4 VLM checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub in_channels: usize,
    pub image_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub vision_rope_theta: f64,
    pub align_corners_pos_embed: bool,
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
    /// Block-wise FP8 E4M3FN (`quant_method: "fp8"`, `weight_block_size: [block_n, block_k]`).
    Fp8Block {
        block_n: usize,
        block_k: usize,
        modules_to_not_convert: Vec<String>,
    },
    /// OCP Microscaling FP4 (`quant_method: "mxfp4"`, `group_size: 32`, `F4E2M1 + F8E8M0`).
    Mxfp4 {
        group_size: usize,
        modules_to_not_convert: Vec<String>,
    },
}

impl PreQuantFormat {
    pub fn label(&self) -> &'static str {
        match self {
            PreQuantFormat::Awq { .. } => "AWQ",
            PreQuantFormat::Gptq { .. } => "GPTQ",
            PreQuantFormat::CompressedTensors { .. } => "CompressedTensors/ModelSlim",
            PreQuantFormat::Fp8Block { .. } => "FP8-E4M3FN-Block",
            PreQuantFormat::Mxfp4 { .. } => "OCP-MXFP4",
        }
    }

    pub fn group_size(&self) -> usize {
        match self {
            PreQuantFormat::Awq { group_size, .. }
            | PreQuantFormat::Gptq { group_size, .. }
            | PreQuantFormat::CompressedTensors { group_size, .. }
            | PreQuantFormat::Mxfp4 { group_size, .. } => *group_size,
            PreQuantFormat::Fp8Block { block_k, .. } => *block_k,
        }
    }
}

/// Unified model configuration parsed from HuggingFace `config.json` across
/// `qwen3`, `qwen2`, `qwen3_5`, `qwen3_moe`, `qwen4_moe`, `nemotron_h`, and `llama`
/// (including nested `text_config` and `vision_config`).
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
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
    pub rope_scaling: RopeScaling,
    pub mrope_section: Option<[usize; 3]>,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,

    // Hybrid linear-attention (Qwen3.5 / Qwen4 Gated DeltaNet) fields
    pub layer_types: Vec<LayerKind>,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    /// Whether Gated DeltaNet output gate uses `sigmoid` (Qwen4 `output_gate_type: "sigmoid"`) instead of `silu`.
    pub linear_output_gate_sigmoid: bool,
    /// Whether `RMSNorm` weights use `1.0 + weight` parameterization (true for Qwen3.5 / Qwen4).
    pub rms_norm_add_one: bool,
    /// Whether full-attention `q_proj` includes a fused sigmoid output gate (`2 * num_heads * head_dim`).
    pub attn_output_gate: bool,
    /// Optional pre-quantized checkpoint format (AWQ / GPTQ / CompressedTensors / ModelSlim / FP8 / MXFP4).
    pub pre_quant: Option<PreQuantFormat>,

    // Sparse MoE (Qwen3-MoE / Qwen4-MoE / Nemotron-H) fields
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub num_shared_experts: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub decoder_sparse_step: usize,
    pub mlp_only_layers: Vec<usize>,

    // Qwen4 Hyper-Connections, QSA sparse attention, PLE (Per-Layer Embeddings) & MTP draft head fields
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub qsa_micro_block_size: usize,
    pub qsa_max_selected_blocks: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub ple_enabled: bool,
    pub ple_layer_index: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_vocab_size: usize,
    pub ple_ngram_n: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub ple_seed: u64,
    pub split_ngram_parts: usize,
    /// EOS token ID parsed strictly from `text_config.eos_token_id` (before merging `generation_config.json`)
    /// used to mask padding/start positions in Qwen4 PLE n-gram hashing.
    pub ple_eos_token_id: u32,
    pub num_nextn_predict_layers: usize,

    // Nemotron-H Mamba-2 hybrid pattern & SSM dimensions
    pub hybrid_override_pattern: Option<String>,
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state_size: usize,
    pub conv_kernel: usize,
    pub n_groups: usize,

    // Multimodal Vision Encoder config (Qwen3.5 / Qwen4 VLM)
    pub vision_config: Option<VisionConfig>,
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
        // Merge EOS token IDs from `generation_config.json` (e.g. Qwen4 has `eos_token_id = 248044`
        // in `config.json` and `[248046, 248044]` in `generation_config.json`). Keep `ple_eos_token_id`
        // untouched so PLE masking still uses `text_config.eos_token_id`.
        let gen_path = model_dir.join("generation_config.json");
        if gen_path.is_file() {
            if let Ok(gtext) = std::fs::read_to_string(&gen_path) {
                if let Ok(gval) = serde_json::from_str::<Value>(&gtext) {
                    if let Some(extra_eos) = parse_eos_ids(gval.get("eos_token_id")) {
                        for id in extra_eos {
                            if !cfg.eos_token_ids.contains(&id) {
                                cfg.eos_token_ids.push(id);
                            }
                        }
                    }
                }
            }
        }
        // Override vision normalization `(image_mean, image_std)` from `preprocessor_config.json` when present.
        let prep_path = model_dir.join("preprocessor_config.json");
        if prep_path.is_file() {
            if let Some(ref mut vc) = cfg.vision_config {
                if let Ok(ptext) = std::fs::read_to_string(&prep_path) {
                    if let Ok(pval) = serde_json::from_str::<Value>(&ptext) {
                        if let Some(mean) = opt_f32_3(&pval, "image_mean") {
                            vc.image_mean = mean;
                        }
                        if let Some(std) = opt_f32_3(&pval, "image_std") {
                            vc.image_std = std;
                        }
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

        let architectures: Vec<String> = root
            .get("architectures")
            .or_else(|| cfg.get("architectures"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        let is_qwen3_5 = model_type.starts_with("qwen3_5")
            || root_model_type.starts_with("qwen3_5");
        let is_qwen4 = model_type.starts_with("qwen4")
            || root_model_type.starts_with("qwen4")
            || architectures.iter().any(|a| a.starts_with("Qwen4"));
        let is_nemotron_h = model_type == "nemotron_h"
            || model_type == "nemotron-h"
            || root_model_type == "nemotron_h"
            || architectures.iter().any(|a| a.contains("NemotronH"));
        let is_llama_or_mistral = model_type == "llama"
            || model_type == "mistral"
            || root_model_type == "llama"
            || root_model_type == "mistral"
            || architectures
                .iter()
                .any(|a| a == "LlamaForCausalLM" || a == "MistralForCausalLM");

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

        let hybrid_override_pattern = cfg
            .get("hybrid_override_pattern")
            .or_else(|| root.get("hybrid_override_pattern"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let num_hidden_layers = opt_usize(cfg, "num_hidden_layers")
            .or_else(|| {
                hybrid_override_pattern
                    .as_ref()
                    .map(|p| p.chars().filter(|c| !c.is_whitespace()).count())
            })
            .ok_or_else(|| {
                InferError::Config("config.json missing integer field 'num_hidden_layers'".into())
            })?;
        let num_attention_heads = req_usize(cfg, "num_attention_heads")?;
        let num_key_value_heads =
            opt_usize(cfg, "num_key_value_heads").unwrap_or(num_attention_heads);
        let head_dim = opt_usize(cfg, "head_dim")
            .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
        let rms_norm_eps = opt_f64(cfg, "rms_norm_eps")
            .or_else(|| opt_f64(cfg, "layer_norm_epsilon"))
            .unwrap_or(1e-6);

        let rope_params = cfg.get("rope_parameters").or_else(|| cfg.get("rope_scaling"));
        let rope_theta = opt_f64(cfg, "rope_theta")
            .or_else(|| rope_params.and_then(|rp| opt_f64(rp, "rope_theta")))
            .unwrap_or(if is_llama_or_mistral {
                10_000.0
            } else {
                1_000_000.0
            });
        let partial_rotary_factor = opt_f64(cfg, "partial_rotary_factor")
            .or_else(|| rope_params.and_then(|rp| opt_f64(rp, "partial_rotary_factor")))
            .unwrap_or(if is_qwen3_5 || is_qwen4 { 0.25 } else { 1.0 });

        let max_position_embeddings =
            opt_usize(cfg, "max_position_embeddings").unwrap_or(32768);
        let (rope_scaling, mrope_section) =
            parse_rope_scaling(rope_params, max_position_embeddings);

        let tie_word_embeddings = opt_bool(cfg, "tie_word_embeddings")
            .or_else(|| opt_bool(&root, "tie_word_embeddings"))
            .unwrap_or(false);
        let attention_bias = opt_bool(cfg, "attention_bias")
            .unwrap_or_else(|| model_type == "qwen2");

        let bos_token_id = opt_u32(cfg, "bos_token_id")
            .or_else(|| opt_u32(&root, "bos_token_id"));
        let text_eos_ids = parse_eos_ids(cfg.get("eos_token_id"));
        let eos_token_ids = text_eos_ids
            .clone()
            .or_else(|| parse_eos_ids(root.get("eos_token_id")))
            .unwrap_or_else(|| {
                if is_llama_or_mistral {
                    vec![2]
                } else {
                    vec![151645, 151643]
                }
            });
        let ple_eos_token_id = text_eos_ids
            .as_deref()
            .and_then(|ids| ids.first().copied())
            .or_else(|| eos_token_ids.first().copied())
            .unwrap_or(248044);

        // Qwen4 QSA indexer parameters (parsed before `layer_types` so Qwen4 `"full_attention"` remapping applies)
        let qsa_cfg = cfg.get("qsa_config");
        let qsa_micro_block_size_opt = opt_usize(cfg, "qsa_micro_block_size")
            .or_else(|| qsa_cfg.and_then(|q| opt_usize(q, "micro_block_size")));
        let indexer_n_heads = opt_usize(cfg, "indexer_n_heads").unwrap_or(0);
        let indexer_kv_heads = opt_usize(cfg, "indexer_kv_heads").unwrap_or(1);
        let indexer_head_dim = opt_usize(cfg, "indexer_head_dim").unwrap_or(128);
        let indexer_budget = opt_usize(cfg, "indexer_budget").unwrap_or(2048);
        let indexer_compress_ratio = opt_usize(cfg, "indexer_compress_ratio")
            .or(qsa_micro_block_size_opt)
            .unwrap_or(4);
        let qsa_micro_block_size = qsa_micro_block_size_opt.unwrap_or(if indexer_n_heads > 0 {
            indexer_compress_ratio
        } else {
            0
        });
        let qsa_max_selected_blocks = opt_usize(cfg, "qsa_max_selected_blocks")
            .or_else(|| qsa_cfg.and_then(|q| opt_usize(q, "max_selected_blocks")))
            .unwrap_or(0);

        // Layer types for hybrid models (`layer_types`, `hybrid_override_pattern`, or Qwen3.5/Qwen4 defaults)
        let mut layer_types = if let Some(arr) = cfg.get("layer_types").and_then(|v| v.as_array()) {
            let mut kinds = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().unwrap_or("full_attention").to_ascii_lowercase();
                kinds.push(parse_layer_kind_str(&s));
            }
            kinds
        } else if let Some(ref pat) = hybrid_override_pattern {
            parse_hybrid_override_pattern(pat)?
        } else if is_qwen3_5 || is_qwen4 {
            let interval = opt_usize(cfg, "full_attention_interval").unwrap_or(4).max(1);
            let qsa_enabled =
                qsa_micro_block_size > 0 || (is_qwen4 && indexer_n_heads > 0);
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        if qsa_enabled {
                            LayerKind::QsaSparseAttention
                        } else {
                            LayerKind::FullAttention
                        }
                    } else {
                        LayerKind::LinearAttention
                    }
                })
                .collect()
        } else {
            vec![LayerKind::FullAttention; num_hidden_layers]
        };
        // Real Qwen4 checkpoints label QSA indexed-attention layers as `"full_attention"` in `layer_types`
        // (matching `Qwen4MoeTextConfig.__post_init__` in `configuration_qwen4_moe.py:198-201`).
        if is_qwen4 && indexer_n_heads > 0 {
            for kind in &mut layer_types {
                if *kind == LayerKind::FullAttention {
                    *kind = LayerKind::QsaSparseAttention;
                }
            }
        }

        let linear_conv_kernel_dim = opt_usize(cfg, "linear_conv_kernel_dim").unwrap_or(4);
        let linear_num_key_heads =
            opt_usize(cfg, "linear_num_key_heads").unwrap_or(num_key_value_heads);
        let linear_num_value_heads =
            opt_usize(cfg, "linear_num_value_heads").unwrap_or(num_attention_heads);
        let linear_key_head_dim = opt_usize(cfg, "linear_key_head_dim").unwrap_or(head_dim);
        let linear_value_head_dim = opt_usize(cfg, "linear_value_head_dim").unwrap_or(head_dim);
        let linear_output_gate_sigmoid = cfg
            .get("output_gate_type")
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("sigmoid"));

        let rms_norm_add_one = opt_bool(cfg, "rms_norm_add_one").unwrap_or(is_qwen3_5 || is_qwen4);
        let attn_output_gate = opt_bool(cfg, "attn_output_gate").unwrap_or(is_qwen3_5 || is_qwen4);
        let pre_quant = cfg
            .get("quantization_config")
            .or_else(|| root.get("quantization_config"))
            .and_then(parse_quantization_config);

        let num_experts = opt_usize(cfg, "num_experts")
            .or_else(|| opt_usize(cfg, "num_local_experts"))
            .or_else(|| opt_usize(cfg, "n_routed_experts"))
            .unwrap_or(0);
        let num_experts_per_tok = opt_usize(cfg, "num_experts_per_tok")
            .or_else(|| opt_usize(cfg, "top_k"))
            .unwrap_or(0);
        let moe_intermediate_size = moe_intermediate_size_opt.unwrap_or(intermediate_size);
        let moe_shared_expert_intermediate_size =
            opt_usize(cfg, "moe_shared_expert_intermediate_size")
                .or_else(|| opt_usize(cfg, "shared_expert_intermediate_size"))
                .unwrap_or(0);
        let num_shared_experts = opt_usize(cfg, "num_shared_experts")
            .or_else(|| opt_usize(cfg, "n_shared_experts"))
            .unwrap_or(usize::from(moe_shared_expert_intermediate_size > 0));
        let norm_topk_prob = opt_bool(cfg, "norm_topk_prob").unwrap_or(is_qwen4);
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

        // Qwen4 Hyper-Connections + PLE + MTP
        let hc_count = opt_usize(cfg, "hc_count").unwrap_or(1);
        let hc_lowrank = opt_usize(cfg, "hc_lowrank").unwrap_or(256);

        let ple_cfg = cfg.get("ple_config");
        let mut ple_layer_ids: Vec<usize> = cfg
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        ple_layer_ids.sort_unstable();
        ple_layer_ids.dedup();

        let ple_vocab_size = opt_usize(cfg, "ple_vocab_size")
            .or_else(|| ple_cfg.and_then(|p| opt_usize(p, "vocab_size")))
            .unwrap_or(0);
        let mut ple_layer_index = opt_usize(cfg, "ple_layer_index")
            .or_else(|| ple_cfg.and_then(|p| opt_usize(p, "layer_index")))
            .unwrap_or(0);
        let ple_ngram_n = opt_usize(cfg, "ngram_size")
            .or_else(|| opt_usize(cfg, "ple_ngram_n"))
            .or_else(|| ple_cfg.and_then(|p| opt_usize(p, "ngram_n")))
            .unwrap_or(0);
        let mut ple_enabled = opt_bool(cfg, "ple_enabled")
            .or_else(|| ple_cfg.and_then(|p| opt_bool(p, "enabled")))
            .unwrap_or(ple_vocab_size > 0);
        if !ple_layer_ids.is_empty() {
            ple_enabled = true;
            ple_layer_index = ple_layer_ids[0].saturating_sub(1);
        }
        let ple_embed_dim = opt_usize(cfg, "ple_embed_dim").unwrap_or(hidden_size);
        let ple_conv_kernel_size = opt_usize(cfg, "ple_conv_kernel_size").unwrap_or(4);
        let heads_per_ngram = opt_usize(cfg, "heads_per_ngram").unwrap_or(8);
        let ngram_vocab_size_base =
            opt_usize(cfg, "ngram_vocab_size_base").unwrap_or(10_000_000);
        let make_ngram_vocab_size_divisible_by =
            opt_usize(cfg, "make_ngram_vocab_size_divisible_by").unwrap_or(512);
        let ple_seed = cfg
            .get("seed")
            .and_then(|x| x.as_u64())
            .unwrap_or(1234);
        let split_ngram_parts = opt_usize(cfg, "split_ngram_parts").unwrap_or(0);

        let num_nextn_predict_layers = opt_usize(cfg, "num_nextn_predict_layers")
            .or_else(|| opt_usize(cfg, "mtp_num_hidden_layers"))
            .or_else(|| opt_usize(&root, "num_nextn_predict_layers"))
            .unwrap_or(0);

        // Nemotron-H Mamba-2 fields
        let mamba_num_heads = opt_usize(cfg, "mamba_num_heads").unwrap_or(0);
        let mamba_head_dim = opt_usize(cfg, "mamba_head_dim").unwrap_or(0);
        let ssm_state_size = opt_usize(cfg, "ssm_state_size").unwrap_or(0);
        let conv_kernel = opt_usize(cfg, "conv_kernel").unwrap_or(linear_conv_kernel_dim);
        let n_groups = opt_usize(cfg, "n_groups").unwrap_or(1);

        let vision_config = root
            .get("vision_config")
            .and_then(|vc| parse_vision_config(vc, &root, is_qwen4));

        let _ = is_nemotron_h;

        Ok(Self {
            model_type,
            architectures,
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
            rope_scaling,
            mrope_section,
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
            linear_output_gate_sigmoid,
            rms_norm_add_one,
            attn_output_gate,
            pre_quant,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            num_shared_experts,
            moe_shared_expert_intermediate_size,
            norm_topk_prob,
            decoder_sparse_step,
            mlp_only_layers,
            hc_count,
            hc_lowrank,
            qsa_micro_block_size,
            qsa_max_selected_blocks,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            ple_enabled,
            ple_layer_index,
            ple_layer_ids,
            ple_vocab_size,
            ple_ngram_n,
            ple_embed_dim,
            ple_conv_kernel_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by,
            ple_seed,
            split_ngram_parts,
            ple_eos_token_id,
            num_nextn_predict_layers,
            hybrid_override_pattern,
            mamba_num_heads,
            mamba_head_dim,
            ssm_state_size,
            conv_kernel,
            n_groups,
            vision_config,
        })
    }

    /// Resolve canonical [`ModelArch`] family from `model_type`, `architectures`, and layer metadata.
    pub fn arch(&self) -> ModelArch {
        let mt = self.model_type.to_ascii_lowercase();
        if mt == "nemotron_h"
            || mt == "nemotron-h"
            || self.architectures.iter().any(|a| a.contains("NemotronH"))
            || self.layer_types.contains(&LayerKind::Mamba2)
        {
            return ModelArch::NemotronH;
        }
        if mt.starts_with("qwen4")
            || self.architectures.iter().any(|a| a.starts_with("Qwen4"))
            || self.qsa_micro_block_size > 0
            || self.ple_enabled
        {
            return ModelArch::Qwen4Moe;
        }
        if mt == "llama"
            || mt == "mistral"
            || self
                .architectures
                .iter()
                .any(|a| a == "LlamaForCausalLM" || a == "MistralForCausalLM")
        {
            return ModelArch::Llama;
        }
        if mt == "qwen3_moe"
            || (self.num_experts > 0
                && self.num_experts_per_tok > 0
                && !mt.starts_with("qwen3_5")
                && !self.layer_types.contains(&LayerKind::LinearAttention))
        {
            return ModelArch::Qwen3Moe;
        }
        if mt.starts_with("qwen3_5") || self.layer_types.contains(&LayerKind::LinearAttention) {
            return ModelArch::Qwen35;
        }
        ModelArch::Qwen3
    }

    pub fn is_hybrid_qwen35(&self) -> bool {
        matches!(self.arch(), ModelArch::Qwen35)
    }

    pub fn is_qwen3_moe(&self) -> bool {
        matches!(self.arch(), ModelArch::Qwen3Moe)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if let Some(&kind) = self.layer_types.get(layer_idx) {
            match kind {
                LayerKind::MoeOnly => return true,
                LayerKind::MlpOnly | LayerKind::Mamba2 => return false,
                _ => {}
            }
        }
        self.num_experts > 0
            && !self.mlp_only_layers.contains(&layer_idx)
            && (layer_idx + 1).is_multiple_of(self.decoder_sparse_step)
    }
}

fn parse_layer_kind_str(s: &str) -> LayerKind {
    if s.contains("qsa") || s.contains("sparse_attention") || s.contains("indexed_attention") {
        LayerKind::QsaSparseAttention
    } else if s.contains("mamba") {
        LayerKind::Mamba2
    } else if s.contains("mla") {
        LayerKind::MlaAttention
    } else if s.contains("linear") || s.contains("deltanet") {
        LayerKind::LinearAttention
    } else if s.contains("moe") && !s.contains("attn") && !s.contains("attention") {
        LayerKind::MoeOnly
    } else if s.contains("mlp") && !s.contains("attn") && !s.contains("attention") {
        LayerKind::MlpOnly
    } else {
        LayerKind::FullAttention
    }
}

fn parse_hybrid_override_pattern(pattern: &str) -> InferResult<Vec<LayerKind>> {
    let mut kinds = Vec::with_capacity(pattern.len());
    for ch in pattern.chars() {
        match ch {
            'M' => kinds.push(LayerKind::Mamba2),
            '*' => kinds.push(LayerKind::FullAttention),
            'E' => kinds.push(LayerKind::MoeOnly),
            '-' => kinds.push(LayerKind::MlpOnly),
            c if c.is_whitespace() => {}
            other => {
                return Err(InferError::Config(format!(
                    "unknown character '{other}' in hybrid_override_pattern"
                )));
            }
        }
    }
    Ok(kinds)
}

fn parse_rope_scaling(
    val: Option<&Value>,
    default_orig_max_pos: usize,
) -> (RopeScaling, Option<[usize; 3]>) {
    let Some(v) = val else {
        return (RopeScaling::None, None);
    };
    let mrope_section = v
        .get("mrope_section")
        .and_then(|x| x.as_array())
        .filter(|arr| arr.len() == 3)
        .and_then(|arr| {
            Some([
                arr[0].as_u64()? as usize,
                arr[1].as_u64()? as usize,
                arr[2].as_u64()? as usize,
            ])
        });
    let mrope_interleaved = opt_bool(v, "mrope_interleaved").unwrap_or(false);

    let rtype = v
        .get("rope_type")
        .or_else(|| v.get("type"))
        .and_then(|x| x.as_str())
        .map(|s| s.to_ascii_lowercase());

    let scaling = match rtype.as_deref() {
        Some("linear") => RopeScaling::Linear {
            factor: opt_f64(v, "factor").unwrap_or(1.0),
        },
        Some("yarn") => RopeScaling::Yarn {
            factor: opt_f64(v, "factor").unwrap_or(1.0),
            original_max_position_embeddings: opt_usize(v, "original_max_position_embeddings")
                .unwrap_or(default_orig_max_pos),
            beta_fast: opt_f64(v, "beta_fast").unwrap_or(32.0),
            beta_slow: opt_f64(v, "beta_slow").unwrap_or(1.0),
            mscale: opt_f64(v, "mscale").unwrap_or(1.0),
            mscale_all_dim: opt_f64(v, "mscale_all_dim").unwrap_or(0.0),
        },
        Some("mrope") => RopeScaling::Mrope {
            mrope_section: mrope_section.unwrap_or([16, 24, 24]),
            mrope_interleaved,
        },
        Some("llama3") => RopeScaling::Llama3 {
            factor: opt_f64(v, "factor").unwrap_or(8.0),
            low_freq_factor: opt_f64(v, "low_freq_factor").unwrap_or(1.0),
            high_freq_factor: opt_f64(v, "high_freq_factor").unwrap_or(4.0),
            original_max_position_embeddings: opt_usize(v, "original_max_position_embeddings")
                .unwrap_or(8192),
        },
        _ => {
            if let Some(sec) = mrope_section {
                RopeScaling::Mrope {
                    mrope_section: sec,
                    mrope_interleaved,
                }
            } else {
                RopeScaling::None
            }
        }
    };
    (scaling, mrope_section)
}

fn parse_vision_config(vc: &Value, root: &Value, is_qwen4: bool) -> Option<VisionConfig> {
    let depth = opt_usize(vc, "depth").or_else(|| opt_usize(vc, "num_hidden_layers"))?;
    let hidden_size = opt_usize(vc, "hidden_size")?;
    let intermediate_size = opt_usize(vc, "intermediate_size").unwrap_or(hidden_size * 4);
    let num_heads = opt_usize(vc, "num_heads")
        .or_else(|| opt_usize(vc, "num_attention_heads"))
        .unwrap_or(16);
    let patch_size = opt_usize(vc, "patch_size")
        .or_else(|| {
            vc.get("patch_size")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
        })
        .unwrap_or(14);
    let spatial_merge_size = opt_usize(vc, "spatial_merge_size").unwrap_or(2);
    let out_hidden_size = opt_usize(vc, "out_hidden_size").unwrap_or(hidden_size);
    let in_channels = opt_usize(vc, "in_channels")
        .or_else(|| opt_usize(vc, "in_chans"))
        .unwrap_or(3);
    let image_token_id = opt_u32(vc, "image_token_id").or_else(|| opt_u32(root, "image_token_id"));
    let vision_start_token_id =
        opt_u32(vc, "vision_start_token_id").or_else(|| opt_u32(root, "vision_start_token_id"));
    let vision_end_token_id =
        opt_u32(vc, "vision_end_token_id").or_else(|| opt_u32(root, "vision_end_token_id"));

    let vc_model_type = vc.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let is_qwen4_vision = vc_model_type == "qwen4_moe_vision" || is_qwen4;

    let image_mean = opt_f32_3(vc, "image_mean").unwrap_or(if is_qwen4_vision {
        [0.5, 0.5, 0.5]
    } else {
        [0.48145466, 0.4578275, 0.40821073]
    });
    let image_std = opt_f32_3(vc, "image_std").unwrap_or(if is_qwen4_vision {
        [0.5, 0.5, 0.5]
    } else {
        [0.26862954, 0.261_302_6, 0.275_777_1]
    });
    let vision_rope_theta = vc
        .get("rope_parameters")
        .and_then(|rp| opt_f64(rp, "rope_theta"))
        .or_else(|| opt_f64(vc, "rope_theta"))
        .unwrap_or(if is_qwen4_vision { 10_000.0 } else { 0.0 });
    let align_corners_pos_embed = opt_bool(vc, "align_corners_pos_embed").unwrap_or(is_qwen4_vision);

    Some(VisionConfig {
        depth,
        hidden_size,
        intermediate_size,
        num_heads,
        patch_size,
        spatial_merge_size,
        out_hidden_size,
        in_channels,
        image_token_id,
        vision_start_token_id,
        vision_end_token_id,
        image_mean,
        image_std,
        vision_rope_theta,
        align_corners_pos_embed,
    })
}

fn opt_f32_3(v: &Value, key: &str) -> Option<[f32; 3]> {
    let arr = v.get(key)?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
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
        Some("fp8") | Some("finegrained_fp8") => {
            let (block_n, block_k) = v
                .get("weight_block_size")
                .and_then(|x| x.as_array())
                .filter(|arr| arr.len() == 2)
                .map(|arr| {
                    let bn = arr[0].as_u64().unwrap_or(128).max(1) as usize;
                    let bk = arr[1].as_u64().unwrap_or(128).max(1) as usize;
                    (bn, bk)
                })
                .unwrap_or((128, 128));
            let mut skip = parse_str_list(v, "modules_to_not_convert");
            if skip.is_empty() {
                skip = parse_str_list(v, "ignore");
            }
            Some(PreQuantFormat::Fp8Block {
                block_n,
                block_k,
                modules_to_not_convert: skip,
            })
        }
        Some("mxfp4") => {
            let mut skip = parse_str_list(v, "modules_to_not_convert");
            if skip.is_empty() {
                skip = parse_str_list(v, "ignore");
            }
            Some(PreQuantFormat::Mxfp4 {
                group_size: parse_group_size(v, 32),
                modules_to_not_convert: skip,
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

        let fp8_json = r#"{
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": ["lm_head"]
            }
        }"#;
        let fp8 = ModelConfig::from_json_str(fp8_json).unwrap();
        assert_eq!(
            fp8.pre_quant,
            Some(PreQuantFormat::Fp8Block {
                block_n: 128,
                block_k: 128,
                modules_to_not_convert: vec!["lm_head".into()],
            })
        );

        let mx_json = r#"{
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "quantization_config": {
                "quant_method": "mxfp4",
                "group_size": 32
            }
        }"#;
        let mx = ModelConfig::from_json_str(mx_json).unwrap();
        assert_eq!(
            mx.pre_quant,
            Some(PreQuantFormat::Mxfp4 {
                group_size: 32,
                modules_to_not_convert: vec![],
            })
        );
    }

    #[test]
    fn parse_qwen4_nemotron_h_and_llama_configs() {
        // 1. Qwen4MoeForConditionalGeneration (nested text_config + vision_config + QSA + PLE + MTP + MRoPE)
        let qwen4_json = r#"{
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "image_token_id": 151655,
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_heads": 16,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "out_hidden_size": 4096,
                "in_channels": 3
            },
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 248320,
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "moe_intermediate_size": 1024,
                "num_hidden_layers": 8,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "num_shared_experts": 1,
                "moe_shared_expert_intermediate_size": 2048,
                "norm_topk_prob": true,
                "full_attention_interval": 4,
                "qsa_micro_block_size": 16,
                "qsa_max_selected_blocks": 64,
                "ple_enabled": true,
                "ple_layer_index": 0,
                "ple_vocab_size": 500000,
                "ple_ngram_n": 3,
                "num_nextn_predict_layers": 1,
                "rope_scaling": {
                    "rope_type": "mrope",
                    "mrope_section": [16, 24, 24],
                    "mrope_interleaved": true
                }
            }
        }"#;
        let q4 = ModelConfig::from_json_str(qwen4_json).unwrap();
        assert_eq!(q4.arch(), ModelArch::Qwen4Moe);
        assert!(!q4.is_qwen3_moe());
        assert_eq!(q4.qsa_micro_block_size, 16);
        assert_eq!(q4.qsa_max_selected_blocks, 64);
        assert_eq!(q4.num_shared_experts, 1);
        assert_eq!(q4.moe_shared_expert_intermediate_size, 2048);
        assert!(q4.ple_enabled);
        assert_eq!(q4.ple_layer_index, 0);
        assert_eq!(q4.ple_vocab_size, 500_000);
        assert_eq!(q4.ple_ngram_n, 3);
        assert_eq!(q4.num_nextn_predict_layers, 1);
        assert_eq!(q4.mrope_section, Some([16, 24, 24]));
        assert_eq!(
            q4.rope_scaling,
            RopeScaling::Mrope {
                mrope_section: [16, 24, 24],
                mrope_interleaved: true,
            }
        );
        assert_eq!(q4.layer_types.len(), 8);
        assert_eq!(q4.layer_types[0], LayerKind::LinearAttention);
        assert_eq!(q4.layer_types[3], LayerKind::QsaSparseAttention);
        assert_eq!(q4.layer_types[7], LayerKind::QsaSparseAttention);
        let vc = q4.vision_config.expect("vision_config must parse");
        assert_eq!(vc.depth, 27);
        assert_eq!(vc.hidden_size, 1152);
        assert_eq!(vc.out_hidden_size, 4096);
        assert_eq!(vc.patch_size, 14);
        assert_eq!(vc.spatial_merge_size, 2);
        assert_eq!(vc.image_token_id, Some(151655));

        // 2. NemotronHForCausalLM (Nemotron-Cascade-3-30B-A3B real 52-layer hybrid_override_pattern)
        let pattern_52 = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM";
        assert_eq!(pattern_52.len(), 52);
        let nemotron_json = format!(
            r#"{{
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "vocab_size": 131072,
            "hidden_size": 2688,
            "intermediate_size": 1856,
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "norm_topk_prob": true,
            "hybrid_override_pattern": "{pattern_52}",
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "conv_kernel": 4,
            "n_groups": 8
        }}"#
        );
        let nh = ModelConfig::from_json_str(&nemotron_json).unwrap();
        assert_eq!(nh.arch(), ModelArch::NemotronH);
        assert_eq!(nh.num_hidden_layers, 52);
        assert_eq!(nh.layer_types.len(), 52);
        assert_eq!(nh.layer_types[0], LayerKind::Mamba2);
        assert_eq!(nh.layer_types[1], LayerKind::MoeOnly);
        assert_eq!(nh.layer_types[5], LayerKind::FullAttention);
        assert_eq!(
            nh.layer_types.iter().filter(|&&k| k == LayerKind::Mamba2).count(),
            23
        );
        assert_eq!(
            nh.layer_types.iter().filter(|&&k| k == LayerKind::MoeOnly).count(),
            22
        );
        assert_eq!(
            nh.layer_types
                .iter()
                .filter(|&&k| k == LayerKind::FullAttention)
                .count(),
            7
        );
        assert!(!nh.is_moe_layer(0));
        assert!(nh.is_moe_layer(1));
        assert_eq!(nh.mamba_num_heads, 64);
        assert_eq!(nh.mamba_head_dim, 64);
        assert_eq!(nh.ssm_state_size, 128);
        assert_eq!(nh.conv_kernel, 4);
        assert_eq!(nh.n_groups, 8);
        assert_eq!(nh.num_experts, 128);
        assert_eq!(nh.num_experts_per_tok, 6);
        assert_eq!(nh.num_shared_experts, 1);
        assert_eq!(nh.moe_shared_expert_intermediate_size, 3712);

        // 3. LlamaForCausalLM with YaRN rope_scaling
        let llama_json = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 128256,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "max_position_embeddings": 131072,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 0.0
            }
        }"#;
        let ll = ModelConfig::from_json_str(llama_json).unwrap();
        assert_eq!(ll.arch(), ModelArch::Llama);
        assert_eq!(ll.head_dim, 128);
        assert_eq!(ll.rms_norm_eps, 1e-5);
        assert!(matches!(
            ll.rope_scaling,
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings: 32768,
                ..
            } if (factor - 4.0).abs() < 1e-9
        ));

        // 4. Llama-3.2 with `rope_type: "llama3"` + Llama-2 omitted `rope_theta` & `eos_token_id`
        let llama3_json = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 128256,
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 131072,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
            }
        }"#;
        let l3 = ModelConfig::from_json_str(llama3_json).unwrap();
        assert_eq!(l3.arch(), ModelArch::Llama);
        assert!((l3.rope_theta - 10_000.0).abs() < 1e-9);
        assert_eq!(l3.eos_token_ids, vec![2]);
        assert!(matches!(
            l3.rope_scaling,
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings: 8192,
            } if (factor - 32.0).abs() < 1e-9
                && (low_freq_factor - 1.0).abs() < 1e-9
                && (high_freq_factor - 4.0).abs() < 1e-9
        ));

        // 5. NemotronH hybrid_override_pattern with whitespace ignores spaces for num_hidden_layers
        let nh_ws = r#"{
            "model_type": "nemotron_h",
            "vocab_size": 1000,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "hybrid_override_pattern": "M * E -"
        }"#;
        let nh_w = ModelConfig::from_json_str(nh_ws).unwrap();
        assert_eq!(nh_w.num_hidden_layers, 4);
        assert_eq!(nh_w.layer_types.len(), 4);
    }

    #[test]
    fn parse_real_tech2wild_qwen4_35b_a3b_config_and_dir_metadata() {
        let real_qwen4_json = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "image_token_id": 248056,
            "language_model_only": false,
            "model_type": "qwen4_moe",
            "text_config": {
                "attention_bias": false,
                "attention_dropout": 0.0,
                "bos_token_id": 248044,
                "dtype": "bfloat16",
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "head_dim": 256,
                "heads_per_ngram": 8,
                "hidden_act": "silu",
                "hidden_size": 2048,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_kv_heads": 1,
                "indexer_n_heads": 4,
                "layer_types": [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "make_ngram_vocab_size_divisible_by": 512,
                "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text",
                "moe_intermediate_size": 512,
                "mtp_num_hidden_layers": 1,
                "ngram_size": 3,
                "ngram_vocab_size_base": 10000000,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 8,
                "num_key_value_heads": 2,
                "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128,
                "tie_word_embeddings": false,
                "vocab_size": 248320
            },
            "tie_word_embeddings": false,
            "video_token_id": 248057,
            "vision_config": {
                "depth": 27,
                "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152,
                "in_channels": 3,
                "intermediate_size": 4304,
                "model_type": "qwen4_moe_vision",
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 2048,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            },
            "vision_end_token_id": 248054,
            "vision_start_token_id": 248053,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {
                    "group_0": {
                        "targets": ["re:.*\\.experts\\..*"],
                        "weights": {
                            "num_bits": 4,
                            "type": "int",
                            "symmetric": true,
                            "strategy": "group",
                            "group_size": 32
                        }
                    }
                },
                "ignore": [
                    "lm_head",
                    "re:.*embed_tokens.*",
                    "re:.*visual.*",
                    "re:.*\\.ple\\..*"
                ]
            }
        }"#;

        let cfg = ModelConfig::from_json_str(real_qwen4_json).unwrap();
        assert_eq!(cfg.arch(), ModelArch::Qwen4Moe);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.ple_layer_ids, vec![2]);
        assert!(cfg.ple_enabled);
        assert_eq!(cfg.ple_layer_index, 1);
        assert_eq!(cfg.ple_embed_dim, 2048);
        assert_eq!(cfg.ple_conv_kernel_size, 4);
        assert_eq!(cfg.ple_ngram_n, 3);
        assert_eq!(cfg.heads_per_ngram, 8);
        assert_eq!(cfg.ngram_vocab_size_base, 10_000_000);
        assert_eq!(cfg.make_ngram_vocab_size_divisible_by, 512);
        assert_eq!(cfg.ple_seed, 1234);
        assert_eq!(cfg.split_ngram_parts, 128);
        assert_eq!(cfg.ple_eos_token_id, 248044);
        assert!(cfg.linear_output_gate_sigmoid);
        assert!(cfg.rms_norm_add_one);
        assert!(cfg.attn_output_gate);
        assert!(cfg.norm_topk_prob);
        assert!((cfg.partial_rotary_factor - 0.25).abs() < 1e-12);
        assert!((cfg.rope_theta - 10_000_000.0).abs() < 1e-6);
        assert_eq!(cfg.indexer_n_heads, 4);
        assert_eq!(cfg.indexer_kv_heads, 1);
        assert_eq!(cfg.indexer_head_dim, 128);
        assert_eq!(cfg.indexer_budget, 2048);
        assert_eq!(cfg.indexer_compress_ratio, 4);
        assert_eq!(cfg.qsa_micro_block_size, 4);
        assert_eq!(cfg.layer_types[0], LayerKind::LinearAttention);
        assert_eq!(cfg.layer_types[3], LayerKind::QsaSparseAttention);
        assert_eq!(cfg.layer_types[7], LayerKind::QsaSparseAttention);
        assert_eq!(cfg.num_nextn_predict_layers, 1);
        assert_eq!(cfg.num_shared_experts, 1);
        assert_eq!(cfg.moe_shared_expert_intermediate_size, 512);
        assert_eq!(
            cfg.rope_scaling,
            RopeScaling::Mrope {
                mrope_section: [11, 11, 10],
                mrope_interleaved: true,
            }
        );
        assert!(matches!(
            cfg.pre_quant,
            Some(PreQuantFormat::CompressedTensors {
                bits: 4,
                group_size: 32,
                sym: true,
                ..
            })
        ));
        let vc = cfg.vision_config.as_ref().expect("vision_config parsed");
        assert_eq!(vc.image_token_id, Some(248056));
        assert_eq!(vc.vision_start_token_id, Some(248053));
        assert_eq!(vc.vision_end_token_id, Some(248054));
        assert_eq!(vc.image_mean, [0.5, 0.5, 0.5]);
        assert_eq!(vc.image_std, [0.5, 0.5, 0.5]);
        assert!((vc.vision_rope_theta - 10_000.0).abs() < 1e-9);
        assert!(vc.align_corners_pos_embed);

        // Verify `from_model_dir` merges `generation_config.json` EOS IDs without mutating `ple_eos_token_id`,
        // and overrides `vision_config.image_mean` / `image_std` from `preprocessor_config.json`.
        let dir = std::env::temp_dir().join(format!("velta_qwen4_cfg_dir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), real_qwen4_json).unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"bos_token_id": 248044, "eos_token_id": [248046, 248044]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"image_mean": [0.4, 0.5, 0.6], "image_std": [0.25, 0.5, 0.75]}"#,
        )
        .unwrap();

        let dir_cfg = ModelConfig::from_model_dir(&dir).unwrap();
        assert_eq!(dir_cfg.ple_eos_token_id, 248044);
        assert_eq!(dir_cfg.eos_token_ids, vec![248044, 248046]);
        let dir_vc = dir_cfg.vision_config.as_ref().unwrap();
        assert_eq!(dir_vc.image_mean, [0.4, 0.5, 0.6]);
        assert_eq!(dir_vc.image_std, [0.25, 0.5, 0.75]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
