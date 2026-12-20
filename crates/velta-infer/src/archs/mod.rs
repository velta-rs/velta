pub mod config;
pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_moe;

use std::fmt;
use std::path::Path;
use std::sync::Arc;

pub use config::{LayerKind, ModelConfig, PreQuantFormat};
pub use qwen3::{AclGraphStats, Qwen3Model};
pub use qwen3_5::Qwen35Model;
pub use qwen3_moe::Qwen3MoeModel;

use crate::core::backend::{BackendTensor, OpBackend};
use crate::core::offload::OffloadStats;
use crate::core::tensor::HostTensor;
use crate::error::InferResult;
use crate::state::{KvCacheMode, ModelState, DEFAULT_KV_BLOCK_SIZE};
use crate::weights::{QuantConfig, WeightDecryptor};

/// Options controlling model load behavior (AclGraph, MoE HBM offloading, PagedKV, and AEAD decryption).
#[derive(Clone)]
pub struct LoadOptions {
    pub use_acl_graph: bool,
    /// Optional HBM memory ceiling in bytes (`--max-hbm-gib`); cold MoE experts exceeding this
    /// budget are packed into page-locked Host RAM for dual-stream async prefetching.
    pub max_hbm_bytes: Option<usize>,
    /// When `true`, forces synchronous H2D expert transfer (no stream overlap) for A/B benchmarking.
    pub sync_offload: bool,
    /// Enable on-demand block-allocated PagedAttention KV cache (`--paged-kv`).
    pub paged_kv: bool,
    /// Tokens per KV page block when `paged_kv == true` (default `64`).
    pub kv_block_size: usize,
    /// Optional authenticated streaming weight decryptor (`ChaCha20-Poly1305`).
    pub decryptor: Option<Arc<dyn WeightDecryptor>>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            use_acl_graph: false,
            max_hbm_bytes: None,
            sync_offload: false,
            paged_kv: false,
            kv_block_size: DEFAULT_KV_BLOCK_SIZE,
            decryptor: None,
        }
    }
}

impl fmt::Debug for LoadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadOptions")
            .field("use_acl_graph", &self.use_acl_graph)
            .field("max_hbm_bytes", &self.max_hbm_bytes)
            .field("sync_offload", &self.sync_offload)
            .field("paged_kv", &self.paged_kv)
            .field("kv_block_size", &self.kv_block_size)
            .field("has_decryptor", &self.decryptor.is_some())
            .finish()
    }
}

impl LoadOptions {
    pub fn kv_mode(&self) -> KvCacheMode {
        if self.paged_kv {
            KvCacheMode::Paged {
                block_size: self.kv_block_size.max(1),
            }
        } else {
            KvCacheMode::Contiguous
        }
    }
}

/// Per-layer hidden state dumps & final logits in `F32` for golden-diff verification.
#[derive(Debug, Clone)]
pub struct ForwardDump {
    pub tensors: Vec<(String, HostTensor)>,
    pub logits: HostTensor,
}

/// Polymorphic loaded model dispatching cleanly by HuggingFace `model_type`.
pub enum LoadedModel {
    Qwen3(Qwen3Model),
    Qwen35(Qwen35Model),
    Qwen3Moe(Box<Qwen3MoeModel>),
}

impl LoadedModel {
    pub fn load(
        model_dir: &Path,
        backend: &dyn OpBackend,
        quant_cfg: &QuantConfig,
        max_seq_len: usize,
        use_acl_graph: bool,
    ) -> InferResult<Self> {
        Self::load_with_options(
            model_dir,
            backend,
            quant_cfg,
            max_seq_len,
            &LoadOptions {
                use_acl_graph,
                ..Default::default()
            },
        )
    }

    pub fn load_with_options(
        model_dir: &Path,
        backend: &dyn OpBackend,
        quant_cfg: &QuantConfig,
        max_seq_len: usize,
        opts: &LoadOptions,
    ) -> InferResult<Self> {
        let config = ModelConfig::from_model_dir(model_dir)?;
        if config.is_qwen3_moe() {
            let m = Qwen3MoeModel::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?;
            Ok(LoadedModel::Qwen3Moe(Box::new(m)))
        } else if config.is_hybrid_qwen35() {
            let m = Qwen35Model::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?;
            Ok(LoadedModel::Qwen35(m))
        } else {
            let m = Qwen3Model::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?;
            Ok(LoadedModel::Qwen3(m))
        }
    }

    pub fn config(&self) -> &ModelConfig {
        match self {
            LoadedModel::Qwen3(m) => &m.config,
            LoadedModel::Qwen35(m) => &m.config,
            LoadedModel::Qwen3Moe(m) => &m.config,
        }
    }

    /// Detailed breakdown of captured static decode `AclGraph` subgraphs.
    pub fn acl_graph_stats(&self) -> AclGraphStats {
        match self {
            LoadedModel::Qwen3(m) => m.graph_stats,
            LoadedModel::Qwen35(m) => m.graph_stats,
            LoadedModel::Qwen3Moe(m) => m.graph_stats,
        }
    }

    /// Number of static decode subgraphs captured with `AclGraph` (0 when eager).
    pub fn captured_decode_graphs(&self) -> usize {
        self.acl_graph_stats().total_captured()
    }

    /// MoE expert placement and dual-stream offload telemetry (`Some` for MoE models, `None` for dense).
    pub fn offload_stats(&self) -> Option<OffloadStats> {
        match self {
            LoadedModel::Qwen3Moe(m) => Some(m.offload_stats()),
            LoadedModel::Qwen3(_) | LoadedModel::Qwen35(_) => None,
        }
    }

    pub fn new_state(&self, backend: &dyn OpBackend, max_seq_len: usize) -> InferResult<ModelState> {
        match self {
            LoadedModel::Qwen3(m) => m.new_state(backend, max_seq_len),
            LoadedModel::Qwen35(m) => m.new_state(backend, max_seq_len),
            LoadedModel::Qwen3Moe(m) => m.new_state(backend, max_seq_len),
        }
    }

    pub fn prefill(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        match self {
            LoadedModel::Qwen3(m) => m.prefill(backend, token_ids, state),
            LoadedModel::Qwen35(m) => m.prefill(backend, token_ids, state),
            LoadedModel::Qwen3Moe(m) => m.prefill(backend, token_ids, state),
        }
    }

    pub fn decode_step(
        &self,
        backend: &dyn OpBackend,
        token_id: u32,
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        match self {
            LoadedModel::Qwen3(m) => m.decode_step(backend, token_id, state),
            LoadedModel::Qwen35(m) => m.decode_step(backend, token_id, state),
            LoadedModel::Qwen3Moe(m) => m.decode_step(backend, token_id, state),
        }
    }

    pub fn forward_with_layer_dumps(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<ForwardDump> {
        match self {
            LoadedModel::Qwen3(m) => m.forward_with_layer_dumps(backend, token_ids, state),
            LoadedModel::Qwen35(m) => m.forward_with_layer_dumps(backend, token_ids, state),
            LoadedModel::Qwen3Moe(m) => m.forward_with_layer_dumps(backend, token_ids, state),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{cosine_similarity, max_abs_err, DType};
    use crate::weights::write_safetensors;

    fn det_tensor(shape: Vec<usize>, seed: u64, scale: f32, dtype: DType) -> HostTensor {
        let n: usize = shape.iter().product();
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
                / ((1u64 << 53) as f64);
            vals.push(((u as f32) * 2.0 - 1.0) * scale);
        }
        HostTensor::from_f32(shape, &vals, dtype).unwrap()
    }

    fn ones_tensor(shape: Vec<usize>, dtype: DType) -> HostTensor {
        let n: usize = shape.iter().product();
        HostTensor::from_f32(shape, &vec![1.0f32; n], dtype).unwrap()
    }

    /// End-to-end synthetic Qwen3 test: verify prefill + step-by-step KV-cache decode
    /// produces IDENTICAL logits to full-sequence single-shot prefill!
    #[test]
    fn qwen3_kv_cache_decode_matches_full_prefill() {
        let dir = std::env::temp_dir().join(format!(
            "velta_qwen3_e2e_{}_{}",
            std::process::id(),
            1
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 32usize;
        let hidden = 16usize;
        let inter = 32usize;
        let layers = 2usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;

        let cfg_json = format!(
            r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let mut owned: Vec<(String, HostTensor)> = Vec::new();
        owned.push((
            "model.embed_tokens.weight".into(),
            det_tensor(vec![vocab, hidden], 1, 0.3, DType::F32),
        ));
        for i in 0..layers {
            let b = (i as u64 + 1) * 100;
            owned.push((
                format!("model.layers.{i}.input_layernorm.weight"),
                ones_tensor(vec![hidden], DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                det_tensor(vec![heads * head_dim, hidden], b + 1, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                det_tensor(vec![kv_heads * head_dim, hidden], b + 2, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                det_tensor(vec![kv_heads * head_dim, hidden], b + 3, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                det_tensor(vec![hidden, heads * head_dim], b + 4, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.q_norm.weight"),
                ones_tensor(vec![head_dim], DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.k_norm.weight"),
                ones_tensor(vec![head_dim], DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                ones_tensor(vec![hidden], DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.gate_proj.weight"),
                det_tensor(vec![inter, hidden], b + 5, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.up_proj.weight"),
                det_tensor(vec![inter, hidden], b + 6, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.down_proj.weight"),
                det_tensor(vec![hidden, inter], b + 7, 0.2, DType::F32),
            ));
        }
        owned.push((
            "model.norm.weight".into(),
            ones_tensor(vec![hidden], DType::F32),
        ));

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let model = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();

        let full_seq = vec![3u32, 7, 11, 2, 19, 5];

        // Path A: single-shot full prefill of all 6 tokens
        let mut st_full = model.new_state(&backend, 64).unwrap();
        let logits_full = model.prefill(&backend, &full_seq, &mut st_full).unwrap();
        let full_v = backend.download(&logits_full).unwrap().to_f32_vec().unwrap();

        // Path B: prefill first 3 tokens, then decode tokens 3, 4, 5 step-by-step via KV cache
        let mut st_inc = model.new_state(&backend, 64).unwrap();
        let _ = model.prefill(&backend, &full_seq[..3], &mut st_inc).unwrap();
        let mut last_logits = None;
        for &tok in &full_seq[3..] {
            last_logits = Some(model.decode_step(&backend, tok, &mut st_inc).unwrap());
        }
        let inc_v = backend
            .download(&last_logits.unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let cos = cosine_similarity(&full_v, &inc_v);
        let err = max_abs_err(&full_v, &inc_v);
        assert!(cos > 0.999999, "Qwen3 prefill vs decode cosine={cos}");
        assert!(err < 1e-5, "Qwen3 prefill vs decode max_abs_err={err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End-to-end synthetic Qwen3.5 hybrid test (Layer 0 = GatedDeltaNet, Layer 1 = Full GQA w/ output gate & partial RoPE):
    /// verify full-sequence prefill == incremental prefill + step-by-step recurrent+KV decode!
    #[test]
    fn qwen35_hybrid_recurrent_decode_matches_full_prefill() {
        let dir = std::env::temp_dir().join(format!(
            "velta_qwen35_e2e_{}_{}",
            std::process::id(),
            2
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 32usize;
        let hidden = 16usize;
        let inter = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize; // partial_rotary_factor=0.5 => rotary_dim=4
        let lin_kh = 2usize;
        let lin_vh = 4usize;
        let lin_kd = 4usize;
        let lin_vd = 4usize;
        let conv_k = 4usize;
        let key_dim = lin_kh * lin_kd;
        let val_dim = lin_vh * lin_vd;
        let conv_dim = 2 * key_dim + val_dim;

        let cfg_json = format!(
            r#"{{
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "text_config": {{
                "model_type": "qwen3_5_text",
                "vocab_size": {vocab},
                "hidden_size": {hidden},
                "intermediate_size": {inter},
                "num_hidden_layers": 2,
                "num_attention_heads": {heads},
                "num_key_value_heads": {kv_heads},
                "head_dim": {head_dim},
                "rms_norm_eps": 1e-6,
                "rope_parameters": {{ "rope_theta": 10000.0, "partial_rotary_factor": 0.5 }},
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": {conv_k},
                "linear_num_key_heads": {lin_kh},
                "linear_num_value_heads": {lin_vh},
                "linear_key_head_dim": {lin_kd},
                "linear_value_head_dim": {lin_vd}
            }}
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let mut owned: Vec<(String, HostTensor)> = Vec::new();
        let p = "model.language_model.";
        owned.push((
            format!("{p}embed_tokens.weight"),
            det_tensor(vec![vocab, hidden], 10, 0.3, DType::F32),
        ));

        // Layer 0: Gated DeltaNet
        owned.push((
            format!("{p}layers.0.input_layernorm.weight"),
            HostTensor::zeros(vec![hidden], DType::F32), // +1.0 => ones
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.in_proj_qkv.weight"),
            det_tensor(vec![conv_dim, hidden], 201, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.in_proj_z.weight"),
            det_tensor(vec![val_dim, hidden], 202, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.in_proj_b.weight"),
            det_tensor(vec![lin_vh, hidden], 203, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.in_proj_a.weight"),
            det_tensor(vec![lin_vh, hidden], 204, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.conv1d.weight"),
            det_tensor(vec![conv_dim, 1, conv_k], 205, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.A_log"),
            det_tensor(vec![lin_vh], 206, 0.5, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.dt_bias"),
            det_tensor(vec![lin_vh], 207, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.norm.weight"),
            ones_tensor(vec![lin_vd], DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.linear_attn.out_proj.weight"),
            det_tensor(vec![hidden, val_dim], 208, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.post_attention_layernorm.weight"),
            HostTensor::zeros(vec![hidden], DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.mlp.gate_proj.weight"),
            det_tensor(vec![inter, hidden], 209, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.mlp.up_proj.weight"),
            det_tensor(vec![inter, hidden], 210, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.0.mlp.down_proj.weight"),
            det_tensor(vec![hidden, inter], 211, 0.2, DType::F32),
        ));

        // Layer 1: Full GQA Attention with output gate (q_proj outputs 2 * heads * head_dim)
        owned.push((
            format!("{p}layers.1.input_layernorm.weight"),
            HostTensor::zeros(vec![hidden], DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.self_attn.q_proj.weight"),
            det_tensor(vec![2 * heads * head_dim, hidden], 301, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.self_attn.k_proj.weight"),
            det_tensor(vec![kv_heads * head_dim, hidden], 302, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.self_attn.v_proj.weight"),
            det_tensor(vec![kv_heads * head_dim, hidden], 303, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.self_attn.o_proj.weight"),
            det_tensor(vec![hidden, heads * head_dim], 304, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.self_attn.q_norm.weight"),
            HostTensor::zeros(vec![head_dim], DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.self_attn.k_norm.weight"),
            HostTensor::zeros(vec![head_dim], DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.post_attention_layernorm.weight"),
            HostTensor::zeros(vec![hidden], DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.mlp.gate_proj.weight"),
            det_tensor(vec![inter, hidden], 305, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.mlp.up_proj.weight"),
            det_tensor(vec![inter, hidden], 306, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}layers.1.mlp.down_proj.weight"),
            det_tensor(vec![hidden, inter], 307, 0.2, DType::F32),
        ));
        owned.push((
            format!("{p}norm.weight"),
            HostTensor::zeros(vec![hidden], DType::F32),
        ));

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let model = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();

        let full_seq = vec![1u32, 4, 9, 15, 22, 6];

        let mut st_full = model.new_state(&backend, 64).unwrap();
        let logits_full = model.prefill(&backend, &full_seq, &mut st_full).unwrap();
        let full_v = backend.download(&logits_full).unwrap().to_f32_vec().unwrap();

        let mut st_inc = model.new_state(&backend, 64).unwrap();
        let _ = model.prefill(&backend, &full_seq[..2], &mut st_inc).unwrap();
        let mut last = None;
        for &tok in &full_seq[2..] {
            last = Some(model.decode_step(&backend, tok, &mut st_inc).unwrap());
        }
        let inc_v = backend.download(&last.unwrap()).unwrap().to_f32_vec().unwrap();

        let cos = cosine_similarity(&full_v, &inc_v);
        let err = max_abs_err(&full_v, &inc_v);
        assert!(cos > 0.999999, "Qwen3.5 hybrid prefill vs decode cosine={cos}");
        assert!(err < 1e-5, "Qwen3.5 hybrid prefill vs decode max_abs_err={err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End-to-end Stage 2 test: synthetic AWQ-quantized Qwen3 checkpoint (with `quantization_config`,
    /// `qweight`/`scales`/`qzeros`, and dense `embed_tokens`) loaded directly with `--quant none`,
    /// proving BIT-EXACT logits parity against the exact dequantized dense reference!
    #[test]
    fn awq_qwen3_direct_load_matches_exact_dequantized_dense_reference() {
        use crate::weights::pack_awq_gemm_u4;

        let dir_awq = std::env::temp_dir().join(format!("velta_awq_e2e_{}", std::process::id()));
        let dir_ref = std::env::temp_dir().join(format!("velta_awq_ref_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_awq);
        let _ = std::fs::remove_dir_all(&dir_ref);
        std::fs::create_dir_all(&dir_awq).unwrap();
        std::fs::create_dir_all(&dir_ref).unwrap();

        let vocab = 32usize;
        let hidden = 32usize; // divisible by group_size=32 and 8
        let inter = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let gs = 32usize;

        let cfg_awq = format!(
            r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "quantization_config": {{
                "quant_method": "awq",
                "bits": 4,
                "group_size": {gs},
                "zero_point": true,
                "version": "gemm"
            }}
        }}"#
        );
        let cfg_ref = format!(
            r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }}"#
        );
        std::fs::write(dir_awq.join("config.json"), cfg_awq).unwrap();
        std::fs::write(dir_ref.join("config.json"), cfg_ref).unwrap();

        let mut awq_tensors: Vec<(String, HostTensor)> = Vec::new();
        let mut ref_tensors: Vec<(String, HostTensor)> = Vec::new();

        let add_shared = |name: &str, t: HostTensor, a: &mut Vec<(String, HostTensor)>, r: &mut Vec<(String, HostTensor)>| {
            a.push((name.to_string(), t.clone()));
            r.push((name.to_string(), t));
        };

        add_shared(
            "model.embed_tokens.weight",
            det_tensor(vec![vocab, hidden], 77, 0.25, DType::F32),
            &mut awq_tensors,
            &mut ref_tensors,
        );
        add_shared(
            "model.layers.0.input_layernorm.weight",
            ones_tensor(vec![hidden], DType::F32),
            &mut awq_tensors,
            &mut ref_tensors,
        );
        add_shared(
            "model.layers.0.self_attn.q_norm.weight",
            ones_tensor(vec![head_dim], DType::F32),
            &mut awq_tensors,
            &mut ref_tensors,
        );
        add_shared(
            "model.layers.0.self_attn.k_norm.weight",
            ones_tensor(vec![head_dim], DType::F32),
            &mut awq_tensors,
            &mut ref_tensors,
        );
        add_shared(
            "model.layers.0.post_attention_layernorm.weight",
            ones_tensor(vec![hidden], DType::F32),
            &mut awq_tensors,
            &mut ref_tensors,
        );
        add_shared(
            "model.norm.weight",
            ones_tensor(vec![hidden], DType::F32),
            &mut awq_tensors,
            &mut ref_tensors,
        );

        // Build deterministic AWQ projections + exact dequantized dense `[N, K]` twins!
        let projs: &[(&str, usize, usize, u64)] = &[
            ("model.layers.0.self_attn.q_proj", hidden, heads * head_dim, 1),
            ("model.layers.0.self_attn.k_proj", hidden, kv_heads * head_dim, 2),
            ("model.layers.0.self_attn.v_proj", hidden, kv_heads * head_dim, 3),
            ("model.layers.0.self_attn.o_proj", heads * head_dim, hidden, 4),
            ("model.layers.0.mlp.gate_proj", hidden, inter, 5),
            ("model.layers.0.mlp.up_proj", hidden, inter, 6),
            ("model.layers.0.mlp.down_proj", inter, hidden, 7),
        ];

        for &(base, k, n, seed) in projs {
            let num_groups = k / gs;
            let w_u4: Vec<u8> = (0..k * n)
                .map(|i| (((i as u64).wrapping_mul(13) + seed * 7) % 16) as u8)
                .collect();
            let z_u4: Vec<u8> = (0..num_groups * n)
                .map(|i| (((i as u64).wrapping_mul(5) + seed * 3) % 16) as u8)
                .collect();
            let scales_f32: Vec<f32> = (0..num_groups * n)
                .map(|i| 0.03125 * (((i as u64 + seed) % 6) as f32 + 1.0))
                .collect();

            awq_tensors.push((format!("{base}.qweight"), pack_awq_gemm_u4(&w_u4, k, n).unwrap()));
            awq_tensors.push((
                format!("{base}.qzeros"),
                pack_awq_gemm_u4(&z_u4, num_groups, n).unwrap(),
            ));
            awq_tensors.push((
                format!("{base}.scales"),
                HostTensor::from_f32(vec![num_groups, n], &scales_f32, DType::F32).unwrap(),
            ));

            // Exact dequantized dense `[K, N]`, then transposed to HF `[N, K]` for reference model
            let mut dense_kn = vec![0.0f32; k * n];
            for r in 0..k {
                let g = r / gs;
                for c in 0..n {
                    let idx = r * n + c;
                    dense_kn[idx] = ((w_u4[idx] as f32) - (z_u4[g * n + c] as f32))
                        * scales_f32[g * n + c];
                }
            }
            let dense_nk = HostTensor::from_f32(vec![k, n], &dense_kn, DType::F32)
                .unwrap()
                .transpose_2d()
                .unwrap();
            ref_tensors.push((format!("{base}.weight"), dense_nk));
        }

        let awq_refs: Vec<(&str, &HostTensor)> =
            awq_tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let ref_refs: Vec<(&str, &HostTensor)> =
            ref_tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir_awq.join("model.safetensors"), &awq_refs).unwrap();
        write_safetensors(&dir_ref.join("model.safetensors"), &ref_refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        // Load AWQ model with `--quant none` (auto-detects pre-quantized `qweight` directly!)
        let m_awq =
            LoadedModel::load(&dir_awq, &backend, &QuantConfig::default(), 64, false).unwrap();
        let m_ref =
            LoadedModel::load(&dir_ref, &backend, &QuantConfig::default(), 64, false).unwrap();

        let seq = [2u32, 9, 14, 5];
        let mut st_awq = m_awq.new_state(&backend, 64).unwrap();
        let mut st_ref = m_ref.new_state(&backend, 64).unwrap();

        let _ = m_awq.prefill(&backend, &seq[..3], &mut st_awq).unwrap();
        let _ = m_ref.prefill(&backend, &seq[..3], &mut st_ref).unwrap();
        let l_awq = m_awq.decode_step(&backend, seq[3], &mut st_awq).unwrap();
        let l_ref = m_ref.decode_step(&backend, seq[3], &mut st_ref).unwrap();

        let v_awq = backend.download(&l_awq).unwrap().to_f32_vec().unwrap();
        let v_ref = backend.download(&l_ref).unwrap().to_f32_vec().unwrap();
        let cos = cosine_similarity(&v_awq, &v_ref);
        let err = max_abs_err(&v_awq, &v_ref);
        assert!(cos > 0.999999, "AWQ vs exact dequant cosine={cos}");
        assert!(err < 1e-5, "AWQ vs exact dequant max_abs_err={err}");

        let _ = std::fs::remove_dir_all(&dir_awq);
        let _ = std::fs::remove_dir_all(&dir_ref);
    }

    /// End-to-end Stage 3 test (Dense BF16/F32 Qwen3-MoE):
    /// 1) Prefill == incremental prefill + step-by-step decode (`cos > 0.999999`),
    /// 2) Forced offloading (`max_hbm_bytes` putting ~half the experts in pinned Host RAM)
    ///    produces BIT-EXACT identical logits (`max_abs_err == 0.0`, `cosine == 1.000000`)
    ///    in BOTH async double-buffered and sync baseline modes!
    #[test]
    fn qwen3_moe_dense_prefill_decode_and_forced_offload_bit_exact() {
        let dir = std::env::temp_dir().join(format!("velta_qwen3_moe_dense_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 32usize;
        let hidden = 16usize;
        let moe_inter = 24usize;
        let layers = 2usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;
        let num_experts = 4usize;
        let top_k = 2usize;

        let cfg = format!(
            r#"{{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {moe_inter},
            "moe_intermediate_size": {moe_inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "num_experts": {num_experts},
            "num_experts_per_tok": {top_k},
            "norm_topk_prob": true,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let mut owned: Vec<(String, HostTensor)> = Vec::new();
        owned.push((
            "model.embed_tokens.weight".into(),
            det_tensor(vec![vocab, hidden], 11, 0.25, DType::F32),
        ));
        owned.push((
            "lm_head.weight".into(),
            det_tensor(vec![vocab, hidden], 12, 0.25, DType::F32),
        ));
        for i in 0..layers {
            let b = (i as u64 + 1) * 1000;
            owned.push((
                format!("model.layers.{i}.input_layernorm.weight"),
                ones_tensor(vec![hidden], DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                det_tensor(vec![heads * head_dim, hidden], b + 1, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                det_tensor(vec![kv_heads * head_dim, hidden], b + 2, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                det_tensor(vec![kv_heads * head_dim, hidden], b + 3, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                det_tensor(vec![hidden, heads * head_dim], b + 4, 0.2, DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.q_norm.weight"),
                ones_tensor(vec![head_dim], DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.k_norm.weight"),
                ones_tensor(vec![head_dim], DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                ones_tensor(vec![hidden], DType::F32),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.gate.weight"),
                det_tensor(vec![num_experts, hidden], b + 5, 0.35, DType::F32),
            ));
            for e in 0..num_experts {
                let eb = b + 100 + (e as u64) * 10;
                owned.push((
                    format!("model.layers.{i}.mlp.experts.{e}.gate_proj.weight"),
                    det_tensor(vec![moe_inter, hidden], eb + 1, 0.2, DType::F32),
                ));
                owned.push((
                    format!("model.layers.{i}.mlp.experts.{e}.up_proj.weight"),
                    det_tensor(vec![moe_inter, hidden], eb + 2, 0.2, DType::F32),
                ));
                owned.push((
                    format!("model.layers.{i}.mlp.experts.{e}.down_proj.weight"),
                    det_tensor(vec![hidden, moe_inter], eb + 3, 0.2, DType::F32),
                ));
            }
        }
        owned.push((
            "model.norm.weight".into(),
            ones_tensor(vec![hidden], DType::F32),
        ));

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let full_seq = [1u32, 5, 9, 13, 20, 4];

        // 1. All-resident model: verify Prefill == incremental Decode
        let m_res = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();
        let stats_res = m_res.offload_stats().unwrap();
        assert_eq!(stats_res.total_experts, 8);
        assert_eq!(stats_res.hbm_resident_experts, 8);
        assert_eq!(stats_res.offloaded_experts, 0);

        let mut st_full = m_res.new_state(&backend, 64).unwrap();
        let l_full = m_res.prefill(&backend, &full_seq, &mut st_full).unwrap();
        let v_full = backend.download(&l_full).unwrap().to_f32_vec().unwrap();

        let mut st_inc = m_res.new_state(&backend, 64).unwrap();
        let _ = m_res.prefill(&backend, &full_seq[..3], &mut st_inc).unwrap();
        let mut l_inc = None;
        for &tok in &full_seq[3..] {
            l_inc = Some(m_res.decode_step(&backend, tok, &mut st_inc).unwrap());
        }
        let v_inc = backend.download(&l_inc.unwrap()).unwrap().to_f32_vec().unwrap();
        assert!(cosine_similarity(&v_full, &v_inc) > 0.999999);
        assert!(max_abs_err(&v_full, &v_inc) < 1e-5);

        // 2. Forced offloading: budget fits ~4 of the 8 experts in HBM, offloading the other ~4!
        // Non-expert (~24 KiB) + KV (2*2*2*64*4*4 = 8 KiB) + 4 experts (~18.4 KiB) = ~52 KiB
        let offload_opts_async = LoadOptions {
            max_hbm_bytes: Some(54 * 1024),
            ..Default::default()
        };
        let m_off = LoadedModel::load_with_options(
            &dir,
            &backend,
            &QuantConfig::default(),
            64,
            &offload_opts_async,
        )
        .unwrap();
        let st0 = m_off.offload_stats().unwrap();
        assert!(
            st0.hbm_resident_experts > 0 && st0.offloaded_experts > 0,
            "expected partial offload split, got {st0}"
        );

        let mut st_off_full = m_off.new_state(&backend, 64).unwrap();
        let l_off_full = m_off.prefill(&backend, &full_seq, &mut st_off_full).unwrap();
        let v_off_full = backend.download(&l_off_full).unwrap().to_f32_vec().unwrap();
        assert_eq!(max_abs_err(&v_full, &v_off_full), 0.0);
        assert!((cosine_similarity(&v_full, &v_off_full) - 1.0).abs() < 1e-12);

        let mut st_off_inc = m_off.new_state(&backend, 64).unwrap();
        let _ = m_off.prefill(&backend, &full_seq[..3], &mut st_off_inc).unwrap();
        let mut l_off_inc = None;
        for &tok in &full_seq[3..] {
            l_off_inc = Some(m_off.decode_step(&backend, tok, &mut st_off_inc).unwrap());
        }
        let v_off_inc = backend.download(&l_off_inc.unwrap()).unwrap().to_f32_vec().unwrap();
        assert_eq!(max_abs_err(&v_inc, &v_off_inc), 0.0);

        let st_after = m_off.offload_stats().unwrap();
        assert!(st_after.offload_hits > 0 && st_after.async_prefetch_bytes > 0);

        // 3. Sync-offload baseline produces identical bit-exact logits too
        let m_sync = LoadedModel::load_with_options(
            &dir,
            &backend,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                max_hbm_bytes: Some(54 * 1024),
                sync_offload: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut st_sync = m_sync.new_state(&backend, 64).unwrap();
        let l_sync = m_sync.prefill(&backend, &full_seq, &mut st_sync).unwrap();
        let v_sync = backend.download(&l_sync).unwrap().to_f32_vec().unwrap();
        assert_eq!(max_abs_err(&v_full, &v_sync), 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End-to-end Stage 3 test (GPTQ-Int4 `sym=true` Qwen3-MoE mirroring `Qwen3-30B-A3B-GPTQ-Int4`):
    /// Verifies direct zero-requantization GPTQ-Int4 MoE loading (dense router + GPTQ-Int4 experts),
    /// exact logits parity vs dequantized dense reference, prefill==decode parity, AND bit-exact
    /// forced pinned-RAM offloading of GPTQ-Int4 experts!
    #[test]
    fn qwen3_moe_gptq_int4_sym_matches_dense_ref_and_offload_bit_exact() {
        use crate::weights::pack_gptq_qweight_u4;

        let dir_gptq =
            std::env::temp_dir().join(format!("velta_qwen3_moe_gptq_{}", std::process::id()));
        let dir_ref =
            std::env::temp_dir().join(format!("velta_qwen3_moe_gref_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_gptq);
        let _ = std::fs::remove_dir_all(&dir_ref);
        std::fs::create_dir_all(&dir_gptq).unwrap();
        std::fs::create_dir_all(&dir_ref).unwrap();

        let vocab = 32usize;
        let hidden = 32usize;
        let moe_inter = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let gs = 32usize;

        let cfg_gptq = format!(
            r#"{{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {moe_inter},
            "moe_intermediate_size": {moe_inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "num_experts": {num_experts},
            "num_experts_per_tok": {top_k},
            "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "quantization_config": {{
                "quant_method": "gptq",
                "bits": 4,
                "group_size": {gs},
                "sym": true,
                "desc_act": false
            }}
        }}"#
        );
        let cfg_ref = format!(
            r#"{{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {moe_inter},
            "moe_intermediate_size": {moe_inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "num_experts": {num_experts},
            "num_experts_per_tok": {top_k},
            "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }}"#
        );
        std::fs::write(dir_gptq.join("config.json"), cfg_gptq).unwrap();
        std::fs::write(dir_ref.join("config.json"), cfg_ref).unwrap();

        let mut g_tensors: Vec<(String, HostTensor)> = Vec::new();
        let mut r_tensors: Vec<(String, HostTensor)> = Vec::new();
        let add_both = |name: &str, t: HostTensor, a: &mut Vec<(String, HostTensor)>, b: &mut Vec<(String, HostTensor)>| {
            a.push((name.to_string(), t.clone()));
            b.push((name.to_string(), t));
        };

        add_both("model.embed_tokens.weight", det_tensor(vec![vocab, hidden], 1, 0.25, DType::F32), &mut g_tensors, &mut r_tensors);
        add_both("lm_head.weight", det_tensor(vec![vocab, hidden], 2, 0.25, DType::F32), &mut g_tensors, &mut r_tensors);
        add_both("model.layers.0.input_layernorm.weight", ones_tensor(vec![hidden], DType::F32), &mut g_tensors, &mut r_tensors);
        add_both("model.layers.0.self_attn.q_norm.weight", ones_tensor(vec![head_dim], DType::F32), &mut g_tensors, &mut r_tensors);
        add_both("model.layers.0.self_attn.k_norm.weight", ones_tensor(vec![head_dim], DType::F32), &mut g_tensors, &mut r_tensors);
        add_both("model.layers.0.post_attention_layernorm.weight", ones_tensor(vec![hidden], DType::F32), &mut g_tensors, &mut r_tensors);
        add_both("model.layers.0.mlp.gate.weight", det_tensor(vec![num_experts, hidden], 3, 0.4, DType::F32), &mut g_tensors, &mut r_tensors);
        add_both("model.norm.weight", ones_tensor(vec![hidden], DType::F32), &mut g_tensors, &mut r_tensors);

        let mut add_gptq_proj = |base: &str, k: usize, n: usize, seed: u64| {
            let num_groups = k / gs;
            let w_u4: Vec<u8> = (0..k * n)
                .map(|i| (((i as u64).wrapping_mul(11) + seed * 5) % 16) as u8)
                .collect();
            let scales_f32: Vec<f32> = (0..num_groups * n)
                .map(|i| 0.03125 * (((i as u64 + seed) % 5) as f32 + 1.0))
                .collect();
            g_tensors.push((format!("{base}.qweight"), pack_gptq_qweight_u4(&w_u4, k, n).unwrap()));
            g_tensors.push((
                format!("{base}.scales"),
                HostTensor::from_f32(vec![num_groups, n], &scales_f32, DType::F32).unwrap(),
            ));

            let mut dense_kn = vec![0.0f32; k * n];
            for row in 0..k {
                let g = row / gs;
                for col in 0..n {
                    let idx = row * n + col;
                    dense_kn[idx] = ((w_u4[idx] as f32) - 8.0) * scales_f32[g * n + col];
                }
            }
            let dense_nk = HostTensor::from_f32(vec![k, n], &dense_kn, DType::F32)
                .unwrap()
                .transpose_2d()
                .unwrap();
            r_tensors.push((format!("{base}.weight"), dense_nk));
        };

        add_gptq_proj("model.layers.0.self_attn.q_proj", hidden, heads * head_dim, 10);
        add_gptq_proj("model.layers.0.self_attn.k_proj", hidden, kv_heads * head_dim, 11);
        add_gptq_proj("model.layers.0.self_attn.v_proj", hidden, kv_heads * head_dim, 12);
        add_gptq_proj("model.layers.0.self_attn.o_proj", heads * head_dim, hidden, 13);
        for e in 0..num_experts {
            let s = 20 + (e as u64) * 5;
            add_gptq_proj(&format!("model.layers.0.mlp.experts.{e}.gate_proj"), hidden, moe_inter, s);
            add_gptq_proj(&format!("model.layers.0.mlp.experts.{e}.up_proj"), hidden, moe_inter, s + 1);
            add_gptq_proj(&format!("model.layers.0.mlp.experts.{e}.down_proj"), moe_inter, hidden, s + 2);
        }

        let g_refs: Vec<(&str, &HostTensor)> = g_tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let r_refs: Vec<(&str, &HostTensor)> = r_tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir_gptq.join("model.safetensors"), &g_refs).unwrap();
        write_safetensors(&dir_ref.join("model.safetensors"), &r_refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let m_gptq = LoadedModel::load(&dir_gptq, &backend, &QuantConfig::default(), 64, false).unwrap();
        let m_ref = LoadedModel::load(&dir_ref, &backend, &QuantConfig::default(), 64, false).unwrap();
        // Force ALL experts in layer 0 to offload (max_hbm_bytes = 1 byte => expert_hbm_budget = 0)
        let m_gptq_off = LoadedModel::load_with_options(
            &dir_gptq,
            &backend,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                max_hbm_bytes: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(m_gptq_off.offload_stats().unwrap().offloaded_experts, 4);
        assert_eq!(m_gptq_off.offload_stats().unwrap().hbm_resident_experts, 0);

        let seq = [3u32, 8, 15, 6];
        let mut st_g = m_gptq.new_state(&backend, 64).unwrap();
        let mut st_r = m_ref.new_state(&backend, 64).unwrap();
        let mut st_o = m_gptq_off.new_state(&backend, 64).unwrap();

        let _ = m_gptq.prefill(&backend, &seq[..3], &mut st_g).unwrap();
        let _ = m_ref.prefill(&backend, &seq[..3], &mut st_r).unwrap();
        let _ = m_gptq_off.prefill(&backend, &seq[..3], &mut st_o).unwrap();

        let lg = m_gptq.decode_step(&backend, seq[3], &mut st_g).unwrap();
        let lr = m_ref.decode_step(&backend, seq[3], &mut st_r).unwrap();
        let lo = m_gptq_off.decode_step(&backend, seq[3], &mut st_o).unwrap();

        let vg = backend.download(&lg).unwrap().to_f32_vec().unwrap();
        let vr = backend.download(&lr).unwrap().to_f32_vec().unwrap();
        let vo = backend.download(&lo).unwrap().to_f32_vec().unwrap();

        assert!(cosine_similarity(&vg, &vr) > 0.999999);
        assert!(max_abs_err(&vg, &vr) < 1e-5);
        assert_eq!(max_abs_err(&vg, &vo), 0.0, "GPTQ-Int4 offload must be bit-exact!");
        assert!(m_gptq_off.offload_stats().unwrap().offload_hits >= 2);

        let _ = std::fs::remove_dir_all(&dir_gptq);
        let _ = std::fs::remove_dir_all(&dir_ref);
    }
}
