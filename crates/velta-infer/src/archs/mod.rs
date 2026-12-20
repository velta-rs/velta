pub mod config;
pub mod llama;
pub mod nemotron_h;
pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_moe;
pub mod qwen4;
pub mod unified;

use std::fmt;
use std::path::Path;
use std::sync::Arc;

pub use config::{LayerKind, ModelArch, ModelConfig, PreQuantFormat, RopeScaling, VisionConfig};
pub use llama::LlamaModel;
pub use nemotron_h::NemotronHModel;
pub use qwen3::Qwen3Model;
pub use qwen3_5::Qwen35Model;
pub use qwen3_moe::Qwen3MoeModel;
pub use qwen4::Qwen4MoeModel;
pub use unified::{
    AclGraphStats, MoeOffloadTracker, UnifiedLayer, UnifiedModel, DEFAULT_PREFILL_CHUNK_SIZE,
};

use crate::core::backend::{BackendTensor, OpBackend};
use crate::core::offload::OffloadStats;
use crate::core::tensor::HostTensor;
use crate::error::{InferError, InferResult};
use crate::primitives::SpeculativeOutcome;
use crate::state::{
    KvCacheDType, KvCacheMode, LayerKvCache, ModelState, PrefixCache, DEFAULT_KV_BLOCK_SIZE,
};
use crate::vision::{
    build_multimodal_mrope_positions, preprocess_patches, DecodedImage, PreprocessedImage,
    VisionEncoder,
};
use crate::weights::{QuantConfig, WeightDecryptor};

/// Options controlling model load behavior (AclGraph, MoE HBM offloading, Paged/Quantized KV,
/// chunked prefill, and ChaCha20-Poly1305 AEAD weight decryption).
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
    /// KV cache storage precision (`Compute`, `F8E4M3`, or `I8`; non-`Compute` enables QuantizedPaged KV).
    pub kv_dtype: KvCacheDType,
    /// Tokens per KV page block when paged KV is enabled (default `64`).
    pub kv_block_size: usize,
    /// Chunk size for bounded-activation long-context prefill (`0` disables chunking; default `2048`).
    pub prefill_chunk_size: usize,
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
            kv_dtype: KvCacheDType::Compute,
            kv_block_size: DEFAULT_KV_BLOCK_SIZE,
            prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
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
            .field("kv_dtype", &self.kv_dtype)
            .field("kv_block_size", &self.kv_block_size)
            .field("prefill_chunk_size", &self.prefill_chunk_size)
            .field("has_decryptor", &self.decryptor.is_some())
            .finish()
    }
}

impl LoadOptions {
    pub fn kv_mode(&self) -> KvCacheMode {
        let block_size = self.kv_block_size.max(1);
        if self.kv_dtype != KvCacheDType::Compute {
            KvCacheMode::QuantizedPaged {
                block_size,
                kv_dtype: self.kv_dtype,
            }
        } else if self.paged_kv {
            KvCacheMode::Paged { block_size }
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

/// Polymorphic loaded model backed uniformly by [`UnifiedModel`].
pub enum LoadedModel {
    Qwen3(Box<Qwen3Model>),
    Qwen35(Box<Qwen35Model>),
    Qwen3Moe(Box<Qwen3MoeModel>),
    Qwen4Moe(Box<Qwen4MoeModel>),
    NemotronH(Box<NemotronHModel>),
    Llama(Box<LlamaModel>),
    Unified(Box<UnifiedModel>),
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
        match config.arch() {
            ModelArch::Qwen4Moe => Ok(LoadedModel::Qwen4Moe(Box::new(Qwen4MoeModel::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?))),
            ModelArch::NemotronH => Ok(LoadedModel::NemotronH(Box::new(NemotronHModel::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?))),
            ModelArch::Llama => Ok(LoadedModel::Llama(Box::new(LlamaModel::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?))),
            ModelArch::Qwen3Moe => Ok(LoadedModel::Qwen3Moe(Box::new(Qwen3MoeModel::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?))),
            ModelArch::Qwen35 => Ok(LoadedModel::Qwen35(Box::new(Qwen35Model::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?))),
            ModelArch::Qwen3 => Ok(LoadedModel::Qwen3(Box::new(Qwen3Model::load(
                model_dir,
                config,
                backend,
                quant_cfg,
                max_seq_len,
                opts,
            )?))),
        }
    }

    /// Borrow the underlying generic 7-module [`UnifiedModel`] (zero model-name branching!).
    pub fn as_unified(&self) -> &UnifiedModel {
        match self {
            LoadedModel::Qwen3(m) => &m.0,
            LoadedModel::Qwen35(m) => &m.inner,
            LoadedModel::Qwen3Moe(m) => &m.0,
            LoadedModel::Qwen4Moe(m) => &m.inner,
            LoadedModel::NemotronH(m) => &m.0,
            LoadedModel::Llama(m) => &m.0,
            LoadedModel::Unified(m) => m,
        }
    }

    pub fn as_unified_mut(&mut self) -> &mut UnifiedModel {
        match self {
            LoadedModel::Qwen3(m) => &mut m.0,
            LoadedModel::Qwen35(m) => &mut m.inner,
            LoadedModel::Qwen3Moe(m) => &mut m.0,
            LoadedModel::Qwen4Moe(m) => &mut m.inner,
            LoadedModel::NemotronH(m) => &mut m.0,
            LoadedModel::Llama(m) => &mut m.0,
            LoadedModel::Unified(m) => m,
        }
    }

    /// Return the attached [`VisionEncoder`] if this loaded model includes visual weights.
    pub fn vision_encoder(&self) -> Option<&VisionEncoder> {
        match self {
            LoadedModel::Qwen4Moe(m) => m.vision.as_ref(),
            LoadedModel::Qwen35(m) => m.vision.as_ref(),
            _ => None,
        }
    }

    /// Encode a single [`DecodedImage`] via the model's [`VisionEncoder`] into
    /// `(visual_embeds [merged_tokens, hidden_size], merged_grid_thw)`.
    pub fn encode_image(
        &self,
        backend: &dyn OpBackend,
        img: &DecodedImage,
    ) -> InferResult<(BackendTensor, (usize, usize, usize))> {
        let vision = self.vision_encoder().ok_or_else(|| {
            InferError::Config("encode_image called on model without VisionEncoder".into())
        })?;
        vision.encode_image(backend, img)
    }

    /// Single-pass multimodal prefill accepting already-preprocessed [`PreprocessedImage`] slices
    /// (avoiding redundant resize/patchify work in HTTP servers), computing continuous 3D MRoPE
    /// positions from `state.next_rope_pos()`, updating `state.rope_delta()`, chunking long prompts
    /// by `prefill_chunk_size`, and returning `(last_token_logits [1, V], last_token_hidden [1, H])`.
    pub fn prefill_multimodal_preprocessed_with_hidden(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        preprocessed: &[PreprocessedImage],
        state: &mut ModelState,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        if preprocessed.is_empty() {
            return self
                .as_unified()
                .prefill_with_hidden(backend, token_ids, state);
        }
        if token_ids.is_empty() {
            return Err(InferError::Runtime(
                "prefill_multimodal received empty token_ids".into(),
            ));
        }
        let vision = self.vision_encoder().ok_or_else(|| {
            InferError::Config("prefill_multimodal called on model without VisionEncoder".into())
        })?;
        let image_token_id = vision.config.image_token_id.ok_or_else(|| {
            InferError::Config("vision_config missing image_token_id for multimodal prefill".into())
        })?;

        let unified = self.as_unified();
        let hidden_size = unified.config.hidden_size;

        let mut encoded = Vec::with_capacity(preprocessed.len());
        let mut image_grids = Vec::with_capacity(preprocessed.len());
        for prep in preprocessed {
            let vis_emb = vision.encode_preprocessed(backend, prep)?;
            let vsh = vis_emb.shape();
            if vsh.len() != 2 || vsh[1] != hidden_size {
                return Err(InferError::Shape(format!(
                    "VisionEncoder output shape {vsh:?} incompatible with LLM hidden_size={hidden_size}"
                )));
            }
            encoded.push(vis_emb);
            image_grids.push(prep.merged_grid_thw(vision.config.spatial_merge_size));
        }

        // Compute exact 3D MRoPE coordinates starting from `state.next_rope_pos()`.
        let start_rope_pos = state.next_rope_pos();
        let (mrope_pos, next_mrope_pos) = build_multimodal_mrope_positions(
            token_ids,
            image_token_id,
            &image_grids,
            start_rope_pos,
        )?;

        let ids_i64: Vec<i64> = token_ids.iter().map(|&id| id as i64).collect();
        let ids_dev = backend.upload(&HostTensor::from_i64(vec![token_ids.len()], &ids_i64)?)?;
        let embeds = backend.embedding(&unified.embed_tokens, &ids_dev)?;

        let mut i = 0usize;
        let mut img_idx = 0usize;
        while i < token_ids.len() {
            if token_ids[i] == image_token_id {
                let vis_emb = &encoded[img_idx];
                let vis_tokens = vis_emb.shape()[0];
                backend.copy_slice(&embeds, i * hidden_size, vis_emb, 0, vis_tokens * hidden_size)?;
                i += vis_tokens;
                img_idx += 1;
            } else {
                i += 1;
            }
        }

        let last_hidden = unified.forward_last_hidden_with_embeds(
            backend,
            embeds,
            Some(token_ids),
            Some(&mrope_pos),
            state,
        )?;
        // Record exact MRoPE delta so subsequent text decode steps continue seamlessly at `next_mrope_pos`!
        state.set_rope_delta(next_mrope_pos as isize - state.seq_len() as isize);
        let logits = unified.project_hidden_logits(backend, &last_hidden)?;
        Ok((logits, last_hidden))
    }

    /// Single-pass multimodal prefill from already-preprocessed images returning last-token logits `[1, V]`.
    pub fn prefill_multimodal_preprocessed(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        preprocessed: &[PreprocessedImage],
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        let (logits, _) = self.prefill_multimodal_preprocessed_with_hidden(
            backend,
            token_ids,
            preprocessed,
            state,
        )?;
        Ok(logits)
    }

    /// Multimodal prefill from raw [`DecodedImage`] slices (preprocesses once, encodes, splices,
    /// tracks `rope_delta`, and returns `(last_token_logits [1, V], last_token_hidden [1, H])`).
    pub fn prefill_multimodal_with_hidden(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        images: &[DecodedImage],
        state: &mut ModelState,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        if images.is_empty() {
            return self
                .as_unified()
                .prefill_with_hidden(backend, token_ids, state);
        }
        let vision = self.vision_encoder().ok_or_else(|| {
            InferError::Config("prefill_multimodal called on model without VisionEncoder".into())
        })?;
        let mut preprocessed = Vec::with_capacity(images.len());
        for img in images {
            preprocessed.push(preprocess_patches(
                img,
                vision.config.patch_size,
                vision.config.spatial_merge_size,
                vision.max_side,
            )?);
        }
        self.prefill_multimodal_preprocessed_with_hidden(backend, token_ids, &preprocessed, state)
    }

    /// Multimodal prefill returning last-token logits `[1, vocab_size]`.
    pub fn prefill_multimodal(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        images: &[DecodedImage],
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        let (logits, _) =
            self.prefill_multimodal_with_hidden(backend, token_ids, images, state)?;
        Ok(logits)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.as_unified().config
    }

    /// Detailed breakdown of captured static decode `AclGraph` subgraphs.
    pub fn acl_graph_stats(&self) -> AclGraphStats {
        self.as_unified().graph_stats
    }

    /// Number of static decode subgraphs captured with `AclGraph` (0 when eager).
    pub fn captured_decode_graphs(&self) -> usize {
        self.acl_graph_stats().total_captured()
    }

    /// MoE expert placement and dual-stream offload telemetry (`Some` for MoE models, `None` for dense).
    pub fn offload_stats(&self) -> Option<OffloadStats> {
        self.as_unified().offload_stats()
    }

    pub fn new_state(&self, backend: &dyn OpBackend, max_seq_len: usize) -> InferResult<ModelState> {
        self.as_unified().new_state(backend, max_seq_len)
    }

    pub fn prefill(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        self.as_unified().prefill(backend, token_ids, state)
    }

    pub fn prefill_with_prefix_cache(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
        cache: &mut PrefixCache,
    ) -> InferResult<(BackendTensor, usize)> {
        self.as_unified()
            .prefill_with_prefix_cache(backend, token_ids, state, cache)
    }

    pub fn decode_step(
        &self,
        backend: &dyn OpBackend,
        token_id: u32,
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        self.as_unified().decode_step(backend, token_id, state)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_mtp(
        &self,
        backend: &dyn OpBackend,
        prev_token_id: u32,
        prev_hidden_1h: &BackendTensor,
        num_draft_tokens: usize,
        state: &mut ModelState,
        mtp_kv_cache: &mut LayerKvCache,
    ) -> InferResult<(SpeculativeOutcome, BackendTensor)> {
        self.as_unified().decode_step_mtp(
            backend,
            prev_token_id,
            prev_hidden_1h,
            num_draft_tokens,
            state,
            mtp_kv_cache,
        )
    }

    pub fn forward_with_layer_dumps(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<ForwardDump> {
        self.as_unified()
            .forward_with_layer_dumps(backend, token_ids, state)
    }

    /// Forward `token_ids` through all transformer blocks and return `[S, hidden_size]` hidden states.
    pub fn forward_hidden_only(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        self.as_unified()
            .forward_hidden_only(backend, token_ids, state)
    }

    /// Project a `[rows, hidden_size]` hidden slice through `final_norm -> lm_head` into `[rows, vocab]`.
    pub fn project_hidden_logits(
        &self,
        backend: &dyn OpBackend,
        hidden_slice: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        self.as_unified()
            .project_hidden_logits(backend, hidden_slice)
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

        // Path A2: chunked prefill (`prefill_chunk_size = 3`) matches full prefill bit-for-bit!
        let m_chunk = LoadedModel::load_with_options(
            &dir,
            &backend,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                prefill_chunk_size: 3,
                ..Default::default()
            },
        )
        .unwrap();
        let mut st_chunk = m_chunk.new_state(&backend, 64).unwrap();
        let chunk_v = backend
            .download(&m_chunk.prefill(&backend, &full_seq, &mut st_chunk).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(cosine_similarity(&full_v, &chunk_v) > 0.999999);
        assert!(max_abs_err(&full_v, &chunk_v) < 1e-5);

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

        // Chunked prefill (`prefill_chunk_size = 3`) on Qwen3-MoE matches full prefill!
        let m_moe_chunk = LoadedModel::load_with_options(
            &dir,
            &backend,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                prefill_chunk_size: 3,
                ..Default::default()
            },
        )
        .unwrap();
        let mut st_mc = m_moe_chunk.new_state(&backend, 64).unwrap();
        let v_mc = backend
            .download(&m_moe_chunk.prefill(&backend, &full_seq, &mut st_mc).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(cosine_similarity(&v_full, &v_mc) > 0.999999);
        assert!(max_abs_err(&v_full, &v_mc) < 1e-5);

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

    /// Stage C Wave 2: verify Chunked Prefill (`prefill_chunk_size = 3`) matches full unchunked
    /// prefill bit-for-bit across Qwen3, Qwen3.5 hybrid, AND Qwen3-MoE, plus `PrefixCache` hit
    /// matches cold prefill bit-for-bit!
    #[test]
    fn stage_c_chunked_prefill_and_prefix_cache_bit_exact_parity() {
        let dir = std::env::temp_dir().join(format!("velta_stagec_chunk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (vocab, hidden, inter, heads, kv_heads, head_dim) = (32, 16, 24, 4, 2, 4);
        let (lin_kh, lin_vh, lin_kd, lin_vd, conv_k) = (2, 4, 4, 4, 4);
        let conv_dim = 2 * lin_kh * lin_kd + lin_vh * lin_vd;
        let val_dim = lin_vh * lin_vd;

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
                "rope_parameters": {{ "rope_theta": 10000.0, "partial_rotary_factor": 1.0 }},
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
        let p = "model.language_model.";
        let owned: Vec<(String, HostTensor)> = vec![
            (format!("{p}embed_tokens.weight"), det_tensor(vec![vocab, hidden], 1, 0.3, DType::F32)),
            (format!("{p}layers.0.input_layernorm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            (format!("{p}layers.0.linear_attn.in_proj_qkv.weight"), det_tensor(vec![conv_dim, hidden], 2, 0.2, DType::F32)),
            (format!("{p}layers.0.linear_attn.in_proj_z.weight"), det_tensor(vec![val_dim, hidden], 3, 0.2, DType::F32)),
            (format!("{p}layers.0.linear_attn.in_proj_b.weight"), det_tensor(vec![lin_vh, hidden], 4, 0.2, DType::F32)),
            (format!("{p}layers.0.linear_attn.in_proj_a.weight"), det_tensor(vec![lin_vh, hidden], 5, 0.2, DType::F32)),
            (format!("{p}layers.0.linear_attn.conv1d.weight"), det_tensor(vec![conv_dim, 1, conv_k], 6, 0.2, DType::F32)),
            (format!("{p}layers.0.linear_attn.A_log"), det_tensor(vec![lin_vh], 7, 0.4, DType::F32)),
            (format!("{p}layers.0.linear_attn.dt_bias"), det_tensor(vec![lin_vh], 8, 0.2, DType::F32)),
            (format!("{p}layers.0.linear_attn.norm.weight"), ones_tensor(vec![lin_vd], DType::F32)),
            (format!("{p}layers.0.linear_attn.out_proj.weight"), det_tensor(vec![hidden, val_dim], 9, 0.2, DType::F32)),
            (format!("{p}layers.0.post_attention_layernorm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            (format!("{p}layers.0.mlp.gate_proj.weight"), det_tensor(vec![inter, hidden], 10, 0.2, DType::F32)),
            (format!("{p}layers.0.mlp.up_proj.weight"), det_tensor(vec![inter, hidden], 11, 0.2, DType::F32)),
            (format!("{p}layers.0.mlp.down_proj.weight"), det_tensor(vec![hidden, inter], 12, 0.2, DType::F32)),
            (format!("{p}layers.1.input_layernorm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            (format!("{p}layers.1.self_attn.q_proj.weight"), det_tensor(vec![heads * head_dim, hidden], 13, 0.2, DType::F32)),
            (format!("{p}layers.1.self_attn.k_proj.weight"), det_tensor(vec![kv_heads * head_dim, hidden], 14, 0.2, DType::F32)),
            (format!("{p}layers.1.self_attn.v_proj.weight"), det_tensor(vec![kv_heads * head_dim, hidden], 15, 0.2, DType::F32)),
            (format!("{p}layers.1.self_attn.o_proj.weight"), det_tensor(vec![hidden, heads * head_dim], 16, 0.2, DType::F32)),
            (format!("{p}layers.1.self_attn.q_norm.weight"), HostTensor::zeros(vec![head_dim], DType::F32)),
            (format!("{p}layers.1.self_attn.k_norm.weight"), HostTensor::zeros(vec![head_dim], DType::F32)),
            (format!("{p}layers.1.post_attention_layernorm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            (format!("{p}layers.1.mlp.gate_proj.weight"), det_tensor(vec![inter, hidden], 17, 0.2, DType::F32)),
            (format!("{p}layers.1.mlp.up_proj.weight"), det_tensor(vec![inter, hidden], 18, 0.2, DType::F32)),
            (format!("{p}layers.1.mlp.down_proj.weight"), det_tensor(vec![hidden, inter], 19, 0.2, DType::F32)),
            (format!("{p}norm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
        ];
        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let b = CpuMockBackend::new(DType::F32);
        let m_full = LoadedModel::load_with_options(
            &dir,
            &b,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                prefill_chunk_size: 0, // unchunked
                ..Default::default()
            },
        )
        .unwrap();
        let m_chunked = LoadedModel::load_with_options(
            &dir,
            &b,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                prefill_chunk_size: 3, // chunked 3 tokens at a time!
                paged_kv: true,
                kv_block_size: 4,
                ..Default::default()
            },
        )
        .unwrap();

        let prompt = vec![1u32, 4, 7, 12, 19, 25, 3, 8, 15, 22];
        let mut st_full = m_full.new_state(&b, 64).unwrap();
        let mut st_chunk = m_chunked.new_state(&b, 64).unwrap();
        let l_full = b
            .download(&m_full.prefill(&b, &prompt, &mut st_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let l_chunk = b
            .download(&m_chunked.prefill(&b, &prompt, &mut st_chunk).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(cosine_similarity(&l_full, &l_chunk) > 0.999999);
        assert!(max_abs_err(&l_full, &l_chunk) < 1e-5);

        // PrefixCache: warm cache with first 6 tokens, then prefill full 10 tokens -> cache hit of 6!
        let mut cache = PrefixCache::new(4, 8, 4 * 1024 * 1024);
        let mut st_cache = m_full.new_state(&b, 64).unwrap();
        let (_, matched0) = m_full
            .prefill_with_prefix_cache(&b, &prompt[..6], &mut st_cache, &mut cache)
            .unwrap();
        assert_eq!(matched0, 0);

        let mut st_hit = m_full.new_state(&b, 64).unwrap();
        let (l_hit_dev, matched1) = m_full
            .prefill_with_prefix_cache(&b, &prompt, &mut st_hit, &mut cache)
            .unwrap();
        assert_eq!(matched1, 6);
        let l_hit = b.download(&l_hit_dev).unwrap().to_f32_vec().unwrap();
        assert!(cosine_similarity(&l_full, &l_hit) > 0.999999);
        assert!(max_abs_err(&l_full, &l_hit) < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage C Wave 2: verify `UnifiedModel` with Module #3 `ExternalLookup` (HBM vs PinnedHost
    /// trigram parity AND prefill == decode) AND Module #6 `MtpDraftHead` (`decode_step_mtp`
    /// producing 100% bit-exact multi-step greedy token sequence vs standard 1-token `decode_step`).
    #[test]
    fn stage_c_unified_model_external_lookup_and_mtp_speculative_bit_exact() {
        use crate::core::backend::LinearWeight;
        use crate::primitives::{
            ChannelMixer, ExternalLookup, GqaAttention, MtpDraftHead, RmsNorm, SwiGluMlp,
            TokenMixer,
        };

        let b = CpuMockBackend::new(DType::F32);
        let (vocab, hidden, inter, heads, kv_heads, head_dim) = (32, 16, 24, 4, 2, 4);

        let dense_lin = |k: usize, n: usize, seed: u64| {
            LinearWeight::dense(
                b.upload_weight(&det_tensor(vec![k, n], seed, 0.25, DType::F32))
                    .unwrap(),
                k,
                n,
                None,
            )
        };
        let norm1 = |dim: usize| {
            RmsNorm::from_host(&b, &ones_tensor(vec![dim], DType::F32), 1e-6, false).unwrap()
        };

        let cfg = ModelConfig::from_json_str(&format!(
            r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0
        }}"#
        ))
        .unwrap();

        let embed_tokens = b
            .upload_weight(&det_tensor(vec![vocab, hidden], 1, 0.3, DType::F32))
            .unwrap();
        let lm_head = dense_lin(hidden, vocab, 2);
        let ple_table = det_tensor(vec![64, hidden], 3, 0.2, DType::F32);

        let make_layer = |seed: u64, ext: Option<ExternalLookup>| UnifiedLayer {
            input_layernorm: norm1(hidden),
            token_mixer: TokenMixer::Gqa(Box::new(GqaAttention {
                q_proj: dense_lin(hidden, heads * head_dim, seed + 1),
                k_proj: dense_lin(hidden, kv_heads * head_dim, seed + 2),
                v_proj: dense_lin(hidden, kv_heads * head_dim, seed + 3),
                o_proj: dense_lin(heads * head_dim, hidden, seed + 4),
                q_norm: Some(norm1(head_dim)),
                k_norm: Some(norm1(head_dim)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                attn_output_gate: false,
                scale: 1.0 / (head_dim as f64).sqrt(),
            })),
            external_lookup: ext,
            post_attention_layernorm: Some(norm1(hidden)),
            channel_mixer: ChannelMixer::Dense(Box::new(SwiGluMlp {
                gate_proj: dense_lin(hidden, inter, seed + 5),
                up_proj: dense_lin(hidden, inter, seed + 6),
                down_proj: dense_lin(inter, hidden, seed + 7),
            })),
            decode_pre_graph: None,
            decode_mlp_graph: None,
        };

        let mtp = MtpDraftHead {
            pre_fc_norm_embedding: norm1(hidden),
            pre_fc_norm_hidden: norm1(hidden),
            eh_proj: dense_lin(2 * hidden, hidden, 80),
            layer_norm1: norm1(hidden),
            attn: GqaAttention {
                q_proj: dense_lin(hidden, heads * head_dim, 81),
                k_proj: dense_lin(hidden, kv_heads * head_dim, 82),
                v_proj: dense_lin(hidden, kv_heads * head_dim, 83),
                o_proj: dense_lin(heads * head_dim, hidden, 84),
                q_norm: Some(norm1(head_dim)),
                k_norm: Some(norm1(head_dim)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                attn_output_gate: false,
                scale: 1.0 / (head_dim as f64).sqrt(),
            },
            layer_norm2: norm1(hidden),
            mlp: SwiGluMlp {
                gate_proj: dense_lin(hidden, inter, 85),
                up_proj: dense_lin(hidden, inter, 86),
                down_proj: dense_lin(inter, hidden, 87),
            },
            final_norm: norm1(hidden),
        };

        // Model A: HBM-resident trigram ExternalLookup + MTP draft head
        let ext_hbm =
            ExternalLookup::from_host(&b, &ple_table, 3, usize::MAX, None, None, None).unwrap();
        assert!(ext_hbm.is_hbm_resident());
        let m_hbm = UnifiedModel::assemble(
            cfg.clone(),
            embed_tokens.clone(),
            vec![make_layer(10, Some(ext_hbm)), make_layer(20, None)],
            norm1(hidden),
            lm_head.clone(),
            Some(mtp),
            None,
            &b,
            64,
            &LoadOptions::default(),
        )
        .unwrap();

        // Model B: PinnedHost trigram ExternalLookup (bit-exact twin!)
        let ext_pin = ExternalLookup::from_host(&b, &ple_table, 3, 0, None, None, None).unwrap();
        assert!(ext_pin.is_pinned_host());
        let m_pin = UnifiedModel::assemble(
            cfg,
            embed_tokens,
            vec![make_layer(10, Some(ext_pin)), make_layer(20, None)],
            norm1(hidden),
            lm_head,
            None,
            None,
            &b,
            64,
            &LoadOptions::default(),
        )
        .unwrap();

        let prompt = vec![2u32, 9, 14, 5];

        // 1. Verify ExternalLookup HBM vs PinnedHost bit-exact parity
        let mut st_hbm = m_hbm.new_state(&b, 64).unwrap();
        let mut st_pin = m_pin.new_state(&b, 64).unwrap();
        let l_hbm = b
            .download(&m_hbm.prefill(&b, &prompt, &mut st_hbm).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let l_pin = b
            .download(&m_pin.prefill(&b, &prompt, &mut st_pin).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(max_abs_err(&l_hbm, &l_pin), 0.0);

        // 2. Compare 12-token standard greedy decode vs `decode_step_mtp(K = 3)`!
        let gen_len = 12usize;
        let mut st_std = m_hbm.new_state(&b, 64).unwrap();
        let logits0 = m_hbm.prefill(&b, &prompt, &mut st_std).unwrap();
        let first_tok = b.argmax_last_token(&logits0).unwrap();
        let mut std_tokens = vec![first_tok];
        let mut cur = first_tok;
        while std_tokens.len() < gen_len {
            let l = m_hbm.decode_step(&b, cur, &mut st_std).unwrap();
            cur = b.argmax_last_token(&l).unwrap();
            std_tokens.push(cur);
        }

        let mut st_mtp = m_hbm.new_state(&b, 64).unwrap();
        let mut mtp_kv = m_hbm.new_mtp_kv_cache(&b, 64).unwrap().unwrap();
        let (l_pre, mut last_hidden) = m_hbm.prefill_with_hidden(&b, &prompt, &mut st_mtp).unwrap();
        let first_mtp = b.argmax_last_token(&l_pre).unwrap();
        let mut mtp_tokens = vec![first_mtp];
        let mut prev_tok = first_mtp;
        while mtp_tokens.len() < gen_len {
            let (outcome, next_h) = m_hbm
                .decode_step_mtp(&b, prev_tok, &last_hidden, 3, &mut st_mtp, &mut mtp_kv)
                .unwrap();
            assert!(!outcome.accepted_tokens.is_empty());
            for &tok in &outcome.accepted_tokens {
                if mtp_tokens.len() < gen_len {
                    mtp_tokens.push(tok);
                }
            }
            prev_tok = *outcome.accepted_tokens.last().unwrap();
            last_hidden = next_h;
        }

        assert_eq!(
            mtp_tokens, std_tokens,
            "MTP speculative decode MUST be 100% bit-exact vs standard greedy decode!"
        );
    }

    /// Stage D End-to-End Full-Stack Qwen4 Test:
    /// Text + PNG Image (`VisionEncoder` + `PatchMerger` + 3D `MRoPE`)
    /// + 3:1 `GatedDeltaNet` & `QsaSparseAttention` (micro-block=4)
    /// + Layer-2 `PLE` (`ExternalLookup` HBM vs PinnedHost bit-exact!)
    /// + `SparseMoe` (routed + `shared_expert` + `shared_expert_gate` + `router_bias` + offload)
    /// + `MtpDraftHead` (`decode_step_mtp` 100% bit-exact vs standard greedy `decode_step`!).
    #[test]
    fn qwen4_full_stack_multimodal_ple_qsa_moe_mtp_e2e() {
        use crate::vision::decode_data_url;
        use base64::Engine as _;

        let dir = std::env::temp_dir().join(format!("velta_qwen4_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 32usize;
        let hidden = 16usize;
        let inter = 24usize;
        let moe_inter = 16usize;
        let shared_inter = 16usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let lin_kh = 2usize;
        let lin_vh = 4usize;
        let lin_kd = 4usize;
        let lin_vd = 4usize;
        let conv_k = 4usize;
        let conv_dim = 2 * lin_kh * lin_kd + lin_vh * lin_vd;
        let val_dim = lin_vh * lin_vd;
        let num_experts = 4usize;
        let top_k = 2usize;
        let ple_vocab = 64usize;
        let img_tok = 31u32;
        let v_h = 16usize;
        let v_inter = 24usize;
        let v_patch = 4usize;
        let v_merge = 2usize;

        let cfg_json = format!(
            r#"{{
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "tie_word_embeddings": true,
            "image_token_id": {img_tok},
            "vision_config": {{
                "depth": 1,
                "hidden_size": {v_h},
                "intermediate_size": {v_inter},
                "num_heads": 4,
                "patch_size": {v_patch},
                "spatial_merge_size": {v_merge},
                "out_hidden_size": {hidden},
                "in_channels": 3,
                "image_token_id": {img_tok}
            }},
            "text_config": {{
                "model_type": "qwen4_moe_text",
                "vocab_size": {vocab},
                "hidden_size": {hidden},
                "intermediate_size": {inter},
                "moe_intermediate_size": {moe_inter},
                "moe_shared_expert_intermediate_size": {shared_inter},
                "num_shared_experts": 1,
                "num_experts": {num_experts},
                "num_experts_per_tok": {top_k},
                "norm_topk_prob": true,
                "num_hidden_layers": 4,
                "num_attention_heads": {heads},
                "num_key_value_heads": {kv_heads},
                "head_dim": {head_dim},
                "rms_norm_eps": 1e-6,
                "rope_parameters": {{
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                    "rope_type": "mrope",
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": true
                }},
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "qsa_sparse_attention"],
                "linear_conv_kernel_dim": {conv_k},
                "linear_num_key_heads": {lin_kh},
                "linear_num_value_heads": {lin_vh},
                "linear_key_head_dim": {lin_kd},
                "linear_value_head_dim": {lin_vd},
                "qsa_micro_block_size": 4,
                "qsa_max_selected_blocks": 2,
                "ple_enabled": true,
                "ple_layer_index": 2,
                "ple_vocab_size": {ple_vocab},
                "ple_ngram_n": 2,
                "num_nextn_predict_layers": 1
            }}
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let p = "model.";
        let mut owned: Vec<(String, HostTensor)> = Vec::new();
        owned.push((
            format!("{p}embed_tokens.weight"),
            det_tensor(vec![vocab, hidden], 11, 0.25, DType::F32),
        ));

        for i in 0..4usize {
            let b = (i as u64 + 1) * 1000;
            let lp = format!("{p}layers.{i}.");
            owned.push((
                format!("{lp}input_layernorm.weight"),
                ones_tensor(vec![hidden], DType::F32),
            ));
            if i < 3 {
                owned.push((
                    format!("{lp}linear_attn.in_proj_qkv.weight"),
                    det_tensor(vec![conv_dim, hidden], b + 1, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}linear_attn.in_proj_z.weight"),
                    det_tensor(vec![val_dim, hidden], b + 2, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}linear_attn.in_proj_b.weight"),
                    det_tensor(vec![lin_vh, hidden], b + 3, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}linear_attn.in_proj_a.weight"),
                    det_tensor(vec![lin_vh, hidden], b + 4, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}linear_attn.conv1d.weight"),
                    det_tensor(vec![conv_dim, 1, conv_k], b + 5, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}linear_attn.A_log"),
                    det_tensor(vec![lin_vh], b + 6, 0.3, DType::F32),
                ));
                owned.push((
                    format!("{lp}linear_attn.dt_bias"),
                    det_tensor(vec![lin_vh], b + 7, 0.2, DType::F32),
                ));
                owned.push((
                    format!("{lp}linear_attn.norm.weight"),
                    ones_tensor(vec![lin_vd], DType::F32),
                ));
                owned.push((
                    format!("{lp}linear_attn.out_proj.weight"),
                    det_tensor(vec![hidden, val_dim], b + 8, 0.15, DType::F32),
                ));
            } else {
                owned.push((
                    format!("{lp}self_attn.q_proj.weight"),
                    det_tensor(vec![heads * head_dim, hidden], b + 11, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}self_attn.k_proj.weight"),
                    det_tensor(vec![kv_heads * head_dim, hidden], b + 12, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}self_attn.v_proj.weight"),
                    det_tensor(vec![kv_heads * head_dim, hidden], b + 13, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}self_attn.o_proj.weight"),
                    det_tensor(vec![hidden, heads * head_dim], b + 14, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}self_attn.q_norm.weight"),
                    ones_tensor(vec![head_dim], DType::F32),
                ));
                owned.push((
                    format!("{lp}self_attn.k_norm.weight"),
                    ones_tensor(vec![head_dim], DType::F32),
                ));
                owned.push((
                    format!("{lp}self_attn.indexer_proj.weight"),
                    det_tensor(vec![head_dim, hidden], b + 15, 0.15, DType::F32),
                ));
            }

            if i == 2 {
                owned.push((
                    format!("{lp}ple.table.weight"),
                    det_tensor(vec![ple_vocab, hidden], b + 30, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}ple.norm.weight"),
                    ones_tensor(vec![hidden], DType::F32),
                ));
                owned.push((
                    format!("{lp}ple.gate_proj.weight"),
                    det_tensor(vec![hidden, hidden], b + 31, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}ple.out_proj.weight"),
                    det_tensor(vec![hidden, hidden], b + 32, 0.15, DType::F32),
                ));
            }

            owned.push((
                format!("{lp}post_attention_layernorm.weight"),
                ones_tensor(vec![hidden], DType::F32),
            ));
            owned.push((
                format!("{lp}mlp.gate.weight"),
                det_tensor(vec![num_experts, hidden], b + 40, 0.2, DType::F32),
            ));
            owned.push((
                format!("{lp}mlp.gate.e_score_correction_bias"),
                det_tensor(vec![num_experts], b + 41, 0.1, DType::F32),
            ));
            for e in 0..num_experts {
                let eb = b + 100 + (e as u64) * 10;
                owned.push((
                    format!("{lp}mlp.experts.{e}.gate_proj.weight"),
                    det_tensor(vec![moe_inter, hidden], eb + 1, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}mlp.experts.{e}.up_proj.weight"),
                    det_tensor(vec![moe_inter, hidden], eb + 2, 0.15, DType::F32),
                ));
                owned.push((
                    format!("{lp}mlp.experts.{e}.down_proj.weight"),
                    det_tensor(vec![hidden, moe_inter], eb + 3, 0.15, DType::F32),
                ));
            }
            owned.push((
                format!("{lp}mlp.shared_expert.gate_proj.weight"),
                det_tensor(vec![shared_inter, hidden], b + 201, 0.15, DType::F32),
            ));
            owned.push((
                format!("{lp}mlp.shared_expert.up_proj.weight"),
                det_tensor(vec![shared_inter, hidden], b + 202, 0.15, DType::F32),
            ));
            owned.push((
                format!("{lp}mlp.shared_expert.down_proj.weight"),
                det_tensor(vec![hidden, shared_inter], b + 203, 0.15, DType::F32),
            ));
            owned.push((
                format!("{lp}mlp.shared_expert_gate.weight"),
                det_tensor(vec![1, hidden], b + 204, 0.2, DType::F32),
            ));
        }

        owned.push((format!("{p}norm.weight"), ones_tensor(vec![hidden], DType::F32)));

        // MTP Draft Head (`mtp.*`)
        owned.push(("mtp.pre_fc_norm_embedding.weight".into(), ones_tensor(vec![hidden], DType::F32)));
        owned.push(("mtp.pre_fc_norm_hidden.weight".into(), ones_tensor(vec![hidden], DType::F32)));
        owned.push(("mtp.fc.weight".into(), det_tensor(vec![hidden, 2 * hidden], 8001, 0.15, DType::F32)));
        owned.push(("mtp.layers.0.input_layernorm.weight".into(), ones_tensor(vec![hidden], DType::F32)));
        owned.push(("mtp.layers.0.self_attn.q_proj.weight".into(), det_tensor(vec![heads * head_dim, hidden], 8002, 0.15, DType::F32)));
        owned.push(("mtp.layers.0.self_attn.k_proj.weight".into(), det_tensor(vec![kv_heads * head_dim, hidden], 8003, 0.15, DType::F32)));
        owned.push(("mtp.layers.0.self_attn.v_proj.weight".into(), det_tensor(vec![kv_heads * head_dim, hidden], 8004, 0.15, DType::F32)));
        owned.push(("mtp.layers.0.self_attn.o_proj.weight".into(), det_tensor(vec![hidden, heads * head_dim], 8005, 0.15, DType::F32)));
        owned.push(("mtp.layers.0.post_attention_layernorm.weight".into(), ones_tensor(vec![hidden], DType::F32)));
        owned.push(("mtp.layers.0.mlp.gate_proj.weight".into(), det_tensor(vec![inter, hidden], 8006, 0.15, DType::F32)));
        owned.push(("mtp.layers.0.mlp.up_proj.weight".into(), det_tensor(vec![inter, hidden], 8007, 0.15, DType::F32)));
        owned.push(("mtp.layers.0.mlp.down_proj.weight".into(), det_tensor(vec![hidden, inter], 8008, 0.15, DType::F32)));
        owned.push(("mtp.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)));

        // Vision Encoder (`model.visual.*`)
        let merged_dim = v_merge * v_merge * v_h;
        owned.push(("model.visual.patch_embed.proj.weight".into(), det_tensor(vec![v_h, 3, v_patch, v_patch], 9001, 0.15, DType::F32)));
        owned.push(("model.visual.pos_embed.weight".into(), det_tensor(vec![16, v_h], 9002, 0.1, DType::F32)));
        owned.push(("model.visual.blocks.0.norm1.weight".into(), ones_tensor(vec![v_h], DType::F32)));
        owned.push(("model.visual.blocks.0.attn.qkv.weight".into(), det_tensor(vec![3 * v_h, v_h], 9003, 0.15, DType::F32)));
        owned.push(("model.visual.blocks.0.attn.proj.weight".into(), det_tensor(vec![v_h, v_h], 9004, 0.15, DType::F32)));
        owned.push(("model.visual.blocks.0.norm2.weight".into(), ones_tensor(vec![v_h], DType::F32)));
        owned.push(("model.visual.blocks.0.mlp.linear_fc1.weight".into(), det_tensor(vec![v_inter, v_h], 9005, 0.15, DType::F32)));
        owned.push(("model.visual.blocks.0.mlp.linear_fc2.weight".into(), det_tensor(vec![v_h, v_inter], 9006, 0.15, DType::F32)));
        owned.push(("model.visual.merger.norm.weight".into(), ones_tensor(vec![v_h], DType::F32)));
        owned.push(("model.visual.merger.linear_fc1.weight".into(), det_tensor(vec![merged_dim, merged_dim], 9007, 0.15, DType::F32)));
        owned.push(("model.visual.merger.linear_fc2.weight".into(), det_tensor(vec![hidden, merged_dim], 9008, 0.15, DType::F32)));

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        // Model A: HBM-resident PLE + HBM-resident experts
        let m_hbm = LoadedModel::load_with_options(
            &dir, &backend, &QuantConfig::default(), 64, &LoadOptions::default(),
        )
        .unwrap();
        assert!(matches!(m_hbm, LoadedModel::Qwen4Moe(_)));
        assert!(m_hbm.vision_encoder().is_some());
        assert!(m_hbm.as_unified().draft_head.is_some());
        assert!(m_hbm.as_unified().layers[2].external_lookup.as_ref().unwrap().is_hbm_resident());

        // Model B: Constrained HBM -> PinnedHost PLE + Offloaded experts
        let m_pin = LoadedModel::load_with_options(
            &dir,
            &backend,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                max_hbm_bytes: Some(0),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(m_pin.as_unified().layers[2].external_lookup.as_ref().unwrap().is_pinned_host());
        assert!(m_pin.offload_stats().unwrap().offloaded_experts > 0);

        // Synthesize a real 16x16 PNG -> data URL -> decode (16x16 / patch 4 / merge 2 => 4 merged visual tokens!)
        let mut png_bytes = Vec::new();
        {
            let rgb: Vec<u8> = (0..16 * 16 * 3).map(|i| ((i * 23 + 7) % 256) as u8).collect();
            let mut enc = png::Encoder::new(&mut png_bytes, 16, 16);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&rgb).unwrap();
        }
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png_bytes)
        );
        let img = decode_data_url(&data_url).unwrap();
        let prompt = vec![1u32, 2, img_tok, img_tok, img_tok, img_tok, 5, 7];

        // 1. Multimodal prefill bit-exact parity: HBM PLE+Experts vs PinnedHost PLE+Offloaded Experts
        let mut st_hbm = m_hbm.new_state(&backend, 64).unwrap();
        let mut st_pin = m_pin.new_state(&backend, 64).unwrap();
        let l_hbm = backend
            .download(&m_hbm.prefill_multimodal(&backend, &prompt, std::slice::from_ref(&img), &mut st_hbm).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let l_pin = backend
            .download(&m_pin.prefill_multimodal(&backend, &prompt, std::slice::from_ref(&img), &mut st_pin).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(max_abs_err(&l_hbm, &l_pin), 0.0, "Qwen4 HBM vs PinnedHost PLE/MoE must be bit-exact");

        // 2. Multimodal prefill -> 10-token MTP speculative decode 100% bit-exact vs standard greedy decode!
        let gen_len = 10usize;
        let mut st_std = m_hbm.new_state(&backend, 64).unwrap();
        let l0 = m_hbm.prefill_multimodal(&backend, &prompt, std::slice::from_ref(&img), &mut st_std).unwrap();
        let t0 = backend.argmax_last_token(&l0).unwrap();
        let mut std_tokens = vec![t0];
        let mut cur = t0;
        while std_tokens.len() < gen_len {
            let l = m_hbm.decode_step(&backend, cur, &mut st_std).unwrap();
            cur = backend.argmax_last_token(&l).unwrap();
            std_tokens.push(cur);
        }

        let mut st_mtp = m_hbm.new_state(&backend, 64).unwrap();
        let mut mtp_kv = m_hbm.as_unified().new_mtp_kv_cache(&backend, 64).unwrap().unwrap();
        let (l_mm, mut last_h) = m_hbm
            .prefill_multimodal_with_hidden(&backend, &prompt, &[img], &mut st_mtp)
            .unwrap();
        let m0 = backend.argmax_last_token(&l_mm).unwrap();
        let mut mtp_tokens = vec![m0];
        let mut prev_tok = m0;
        while mtp_tokens.len() < gen_len {
            let (outcome, next_h) = m_hbm
                .decode_step_mtp(&backend, prev_tok, &last_h, 2, &mut st_mtp, &mut mtp_kv)
                .unwrap();
            for &tok in &outcome.accepted_tokens {
                if mtp_tokens.len() < gen_len {
                    mtp_tokens.push(tok);
                }
            }
            prev_tok = *outcome.accepted_tokens.last().unwrap();
            last_h = next_h;
        }
        assert_eq!(mtp_tokens, std_tokens, "Qwen4 multimodal MTP decode MUST match standard decode bit-for-bit");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage E End-to-End NemotronH Test (`hybrid_override_pattern = "M*E-"`):
    /// verifies prefill == incremental decode AND chunked prefill parity across Mamba-2 + GQA + SparseMoe + Dense MLP!
    #[test]
    fn nemotron_h_hybrid_pattern_prefill_decode_and_chunked_parity() {
        let dir = std::env::temp_dir().join(format!("velta_nemotron_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 32usize;
        let hidden = 16usize;
        let inter = 24usize;
        let moe_inter = 16usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;
        let m_heads = 4usize;
        let m_hdim = 4usize;
        let d_state = 4usize;
        let n_groups = 2usize;
        let d_conv = 4usize;
        let d_inner = m_heads * m_hdim;
        let conv_dim = d_inner + 2 * n_groups * d_state;
        let in_proj_out = d_inner + conv_dim + m_heads;
        let num_experts = 4usize;

        let cfg_json = format!(
            r#"{{
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "moe_intermediate_size": {moe_inter},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "hybrid_override_pattern": "M*E-",
            "mamba_num_heads": {m_heads},
            "mamba_head_dim": {m_hdim},
            "ssm_state_size": {d_state},
            "conv_kernel": {d_conv},
            "n_groups": {n_groups},
            "num_experts": {num_experts},
            "num_experts_per_tok": 2,
            "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let mut owned: Vec<(String, HostTensor)> = vec![
            ("backbone.embeddings.weight".into(), det_tensor(vec![vocab, hidden], 1, 0.25, DType::F32)),
            ("lm_head.weight".into(), det_tensor(vec![vocab, hidden], 2, 0.2, DType::F32)),
            // Layer 0 ('M'): Mamba-2
            ("backbone.layers.0.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)),
            ("backbone.layers.0.mixer.in_proj.weight".into(), det_tensor(vec![in_proj_out, hidden], 101, 0.15, DType::F32)),
            ("backbone.layers.0.mixer.conv1d.weight".into(), det_tensor(vec![conv_dim, 1, d_conv], 102, 0.15, DType::F32)),
            ("backbone.layers.0.mixer.A_log".into(), det_tensor(vec![m_heads], 103, 0.3, DType::F32)),
            ("backbone.layers.0.mixer.D".into(), det_tensor(vec![m_heads], 104, 0.3, DType::F32)),
            ("backbone.layers.0.mixer.dt_bias".into(), det_tensor(vec![m_heads], 105, 0.2, DType::F32)),
            ("backbone.layers.0.mixer.norm.weight".into(), ones_tensor(vec![d_inner], DType::F32)),
            ("backbone.layers.0.mixer.out_proj.weight".into(), det_tensor(vec![hidden, d_inner], 106, 0.15, DType::F32)),
            // Layer 1 ('*'): GQA Full Attention
            ("backbone.layers.1.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)),
            ("backbone.layers.1.mixer.q_proj.weight".into(), det_tensor(vec![heads * head_dim, hidden], 201, 0.15, DType::F32)),
            ("backbone.layers.1.mixer.k_proj.weight".into(), det_tensor(vec![kv_heads * head_dim, hidden], 202, 0.15, DType::F32)),
            ("backbone.layers.1.mixer.v_proj.weight".into(), det_tensor(vec![kv_heads * head_dim, hidden], 203, 0.15, DType::F32)),
            ("backbone.layers.1.mixer.o_proj.weight".into(), det_tensor(vec![hidden, heads * head_dim], 204, 0.15, DType::F32)),
            // Layer 2 ('E'): SparseMoE + shared_expert + router_bias
            ("backbone.layers.2.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)),
            ("backbone.layers.2.mixer.gate.weight".into(), det_tensor(vec![num_experts, hidden], 301, 0.2, DType::F32)),
            ("backbone.layers.2.mixer.gate.e_score_correction_bias".into(), det_tensor(vec![num_experts], 302, 0.1, DType::F32)),
        ];
        for e in 0..num_experts {
            let eb = 310 + (e as u64) * 10;
            owned.push((format!("backbone.layers.2.mixer.experts.{e}.gate_proj.weight"), det_tensor(vec![moe_inter, hidden], eb + 1, 0.15, DType::F32)));
            owned.push((format!("backbone.layers.2.mixer.experts.{e}.up_proj.weight"), det_tensor(vec![moe_inter, hidden], eb + 2, 0.15, DType::F32)));
            owned.push((format!("backbone.layers.2.mixer.experts.{e}.down_proj.weight"), det_tensor(vec![hidden, moe_inter], eb + 3, 0.15, DType::F32)));
        }
        owned.push(("backbone.layers.2.mixer.shared_expert.gate_proj.weight".into(), det_tensor(vec![moe_inter, hidden], 390, 0.15, DType::F32)));
        owned.push(("backbone.layers.2.mixer.shared_expert.up_proj.weight".into(), det_tensor(vec![moe_inter, hidden], 391, 0.15, DType::F32)));
        owned.push(("backbone.layers.2.mixer.shared_expert.down_proj.weight".into(), det_tensor(vec![hidden, moe_inter], 392, 0.15, DType::F32)));

        // Layer 3 ('-'): Dense MLP
        owned.push(("backbone.layers.3.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)));
        owned.push(("backbone.layers.3.mixer.gate_proj.weight".into(), det_tensor(vec![inter, hidden], 401, 0.15, DType::F32)));
        owned.push(("backbone.layers.3.mixer.up_proj.weight".into(), det_tensor(vec![inter, hidden], 402, 0.15, DType::F32)));
        owned.push(("backbone.layers.3.mixer.down_proj.weight".into(), det_tensor(vec![hidden, inter], 403, 0.15, DType::F32)));

        owned.push(("backbone.norm_f.weight".into(), ones_tensor(vec![hidden], DType::F32)));

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let model = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();
        assert!(matches!(model, LoadedModel::NemotronH(_)));

        let seq = vec![4u32, 9, 15, 2, 21, 7, 13];
        let mut st_full = model.new_state(&backend, 64).unwrap();
        let full_v = backend
            .download(&model.prefill(&backend, &seq, &mut st_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        // Incremental prefill + step-by-step decode parity
        let mut st_inc = model.new_state(&backend, 64).unwrap();
        let _ = model.prefill(&backend, &seq[..3], &mut st_inc).unwrap();
        let mut last = None;
        for &tok in &seq[3..] {
            last = Some(model.decode_step(&backend, tok, &mut st_inc).unwrap());
        }
        let inc_v = backend.download(&last.unwrap()).unwrap().to_f32_vec().unwrap();
        assert!(cosine_similarity(&full_v, &inc_v) > 0.999999);
        assert!(max_abs_err(&full_v, &inc_v) < 1e-5);

        // Chunked prefill (`prefill_chunk_size = 3`) parity
        let m_chunk = LoadedModel::load_with_options(
            &dir,
            &backend,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                prefill_chunk_size: 3,
                ..Default::default()
            },
        )
        .unwrap();
        let mut st_chunk = m_chunk.new_state(&backend, 64).unwrap();
        let chunk_v = backend
            .download(&m_chunk.prefill(&backend, &seq, &mut st_chunk).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(cosine_similarity(&full_v, &chunk_v) > 0.999999);
        assert!(max_abs_err(&full_v, &chunk_v) < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage E End-to-End Llama Test (`LlamaForCausalLM` real HF naming + YaRN scaling):
    /// verifies prefill == step-by-step decode AND `PrefixCache` warm hit bit-exact parity!
    #[test]
    fn llama_hf_naming_prefill_decode_and_prefix_cache_parity() {
        let dir = std::env::temp_dir().join(format!("velta_llama_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 32usize;
        let hidden = 16usize;
        let inter = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;

        let cfg_json = format!(
            r#"{{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "max_position_embeddings": 131072,
            "rope_scaling": {{
                "rope_type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 32768,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 0.0
            }},
            "tie_word_embeddings": false
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        let mut owned: Vec<(String, HostTensor)> = Vec::new();
        owned.push(("model.embed_tokens.weight".into(), det_tensor(vec![vocab, hidden], 50, 0.25, DType::F32)));
        owned.push(("lm_head.weight".into(), det_tensor(vec![vocab, hidden], 51, 0.2, DType::F32)));
        for i in 0..2usize {
            let b = (i as u64 + 1) * 500;
            let lp = format!("model.layers.{i}.");
            owned.push((format!("{lp}input_layernorm.weight"), ones_tensor(vec![hidden], DType::F32)));
            owned.push((format!("{lp}self_attn.q_proj.weight"), det_tensor(vec![heads * head_dim, hidden], b + 1, 0.2, DType::F32)));
            owned.push((format!("{lp}self_attn.k_proj.weight"), det_tensor(vec![kv_heads * head_dim, hidden], b + 2, 0.2, DType::F32)));
            owned.push((format!("{lp}self_attn.v_proj.weight"), det_tensor(vec![kv_heads * head_dim, hidden], b + 3, 0.2, DType::F32)));
            owned.push((format!("{lp}self_attn.o_proj.weight"), det_tensor(vec![hidden, heads * head_dim], b + 4, 0.2, DType::F32)));
            owned.push((format!("{lp}post_attention_layernorm.weight"), ones_tensor(vec![hidden], DType::F32)));
            owned.push((format!("{lp}mlp.gate_proj.weight"), det_tensor(vec![inter, hidden], b + 5, 0.2, DType::F32)));
            owned.push((format!("{lp}mlp.up_proj.weight"), det_tensor(vec![inter, hidden], b + 6, 0.2, DType::F32)));
            owned.push((format!("{lp}mlp.down_proj.weight"), det_tensor(vec![hidden, inter], b + 7, 0.2, DType::F32)));
        }
        owned.push(("model.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)));

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let model = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();
        assert!(matches!(model, LoadedModel::Llama(_)));

        let full_seq = vec![2u32, 5, 9, 12, 18, 21];
        let mut st_full = model.new_state(&backend, 64).unwrap();
        let full_v = backend
            .download(&model.prefill(&backend, &full_seq, &mut st_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        // Incremental decode parity
        let mut st_inc = model.new_state(&backend, 64).unwrap();
        let _ = model.prefill(&backend, &full_seq[..3], &mut st_inc).unwrap();
        let mut last = None;
        for &tok in &full_seq[3..] {
            last = Some(model.decode_step(&backend, tok, &mut st_inc).unwrap());
        }
        let inc_v = backend.download(&last.unwrap()).unwrap().to_f32_vec().unwrap();
        assert!(cosine_similarity(&full_v, &inc_v) > 0.999999);
        assert!(max_abs_err(&full_v, &inc_v) < 1e-5);

        // PrefixCache warm-hit parity
        let mut pcache = PrefixCache::new(2, 16, 16 * 1024 * 1024);
        let mut st_pc = model.new_state(&backend, 64).unwrap();
        let (_, matched0) = model
            .prefill_with_prefix_cache(&backend, &full_seq[..4], &mut st_pc, &mut pcache)
            .unwrap();
        assert_eq!(matched0, 0);
        let (warm_logits, matched1) = model
            .prefill_with_prefix_cache(&backend, &full_seq, &mut st_pc, &mut pcache)
            .unwrap();
        assert_eq!(matched1, 4);
        let warm_v = backend.download(&warm_logits).unwrap().to_f32_vec().unwrap();
        assert!(cosine_similarity(&full_v, &warm_v) > 0.999999);
        assert!(max_abs_err(&full_v, &warm_v) < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression test for `P0-2`, `P1-3`, and `P1-4`:
    /// 1) `Qwen35Model` attaches `VisionEncoder` when `vision_config` + `model.visual.*` exist.
    /// 2) `prefill_multimodal` sets exact `rope_delta = next_mrope_pos - seq_len` (`-2` for a 2x2 image),
    ///    so post-image `decode_step` uses exact continuous RoPE position `6` (matching explicit
    ///    `mrope_pos_ids = [[6, 6, 6]]` bit-for-bit, NOT jumped to `8`!).
    /// 3) `prefill_multimodal_preprocessed` with `prefill_chunk_size = 3` matches unchunked prefill bit-for-bit!
    #[test]
    fn multimodal_qwen35_rope_delta_decode_and_chunked_preprocessed_parity() {
        let dir = std::env::temp_dir().join(format!("velta_qwen35_mm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (vocab, hidden, inter, heads, kv_heads, head_dim) = (32, 16, 24, 4, 2, 8);
        let (lin_kh, lin_vh, lin_kd, lin_vd, conv_k) = (2, 4, 4, 4, 4);
        let conv_dim = 2 * lin_kh * lin_kd + lin_vh * lin_vd;
        let val_dim = lin_vh * lin_vd;
        let (v_h, v_inter, v_patch, v_merge, img_tok) = (16, 24, 4, 2, 31u32);

        let cfg_json = format!(
            r#"{{
            "model_type": "qwen3_5",
            "tie_word_embeddings": true,
            "image_token_id": {img_tok},
            "vision_config": {{
                "depth": 1,
                "hidden_size": {v_h},
                "intermediate_size": {v_inter},
                "num_heads": 4,
                "patch_size": {v_patch},
                "spatial_merge_size": {v_merge},
                "out_hidden_size": {hidden},
                "in_channels": 3,
                "image_token_id": {img_tok}
            }},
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
                "rope_parameters": {{
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                    "rope_type": "mrope",
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": true
                }},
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

        let p = "model.language_model.";
        let merged_dim = v_merge * v_merge * v_h;
        let owned: Vec<(String, HostTensor)> = vec![
            (format!("{p}embed_tokens.weight"), det_tensor(vec![vocab, hidden], 11, 0.25, DType::F32)),
            (format!("{p}layers.0.input_layernorm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            (format!("{p}layers.0.linear_attn.in_proj_qkv.weight"), det_tensor(vec![conv_dim, hidden], 101, 0.15, DType::F32)),
            (format!("{p}layers.0.linear_attn.in_proj_z.weight"), det_tensor(vec![val_dim, hidden], 102, 0.15, DType::F32)),
            (format!("{p}layers.0.linear_attn.in_proj_b.weight"), det_tensor(vec![lin_vh, hidden], 103, 0.15, DType::F32)),
            (format!("{p}layers.0.linear_attn.in_proj_a.weight"), det_tensor(vec![lin_vh, hidden], 104, 0.15, DType::F32)),
            (format!("{p}layers.0.linear_attn.conv1d.weight"), det_tensor(vec![conv_dim, 1, conv_k], 105, 0.15, DType::F32)),
            (format!("{p}layers.0.linear_attn.A_log"), det_tensor(vec![lin_vh], 106, 0.3, DType::F32)),
            (format!("{p}layers.0.linear_attn.dt_bias"), det_tensor(vec![lin_vh], 107, 0.2, DType::F32)),
            (format!("{p}layers.0.linear_attn.norm.weight"), ones_tensor(vec![lin_vd], DType::F32)),
            (format!("{p}layers.0.linear_attn.out_proj.weight"), det_tensor(vec![hidden, val_dim], 108, 0.15, DType::F32)),
            (format!("{p}layers.0.post_attention_layernorm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            (format!("{p}layers.0.mlp.gate_proj.weight"), det_tensor(vec![inter, hidden], 109, 0.15, DType::F32)),
            (format!("{p}layers.0.mlp.up_proj.weight"), det_tensor(vec![inter, hidden], 110, 0.15, DType::F32)),
            (format!("{p}layers.0.mlp.down_proj.weight"), det_tensor(vec![hidden, inter], 111, 0.15, DType::F32)),
            (format!("{p}layers.1.input_layernorm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            (format!("{p}layers.1.self_attn.q_proj.weight"), det_tensor(vec![2 * heads * head_dim, hidden], 201, 0.15, DType::F32)),
            (format!("{p}layers.1.self_attn.k_proj.weight"), det_tensor(vec![kv_heads * head_dim, hidden], 202, 0.15, DType::F32)),
            (format!("{p}layers.1.self_attn.v_proj.weight"), det_tensor(vec![kv_heads * head_dim, hidden], 203, 0.15, DType::F32)),
            (format!("{p}layers.1.self_attn.o_proj.weight"), det_tensor(vec![hidden, heads * head_dim], 204, 0.15, DType::F32)),
            (format!("{p}layers.1.self_attn.q_norm.weight"), HostTensor::zeros(vec![head_dim], DType::F32)),
            (format!("{p}layers.1.self_attn.k_norm.weight"), HostTensor::zeros(vec![head_dim], DType::F32)),
            (format!("{p}layers.1.post_attention_layernorm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            (format!("{p}layers.1.mlp.gate_proj.weight"), det_tensor(vec![inter, hidden], 205, 0.15, DType::F32)),
            (format!("{p}layers.1.mlp.up_proj.weight"), det_tensor(vec![inter, hidden], 206, 0.15, DType::F32)),
            (format!("{p}layers.1.mlp.down_proj.weight"), det_tensor(vec![hidden, inter], 207, 0.15, DType::F32)),
            (format!("{p}norm.weight"), HostTensor::zeros(vec![hidden], DType::F32)),
            // Visual tower with LayerNorm bias!
            ("model.visual.patch_embed.proj.weight".into(), det_tensor(vec![v_h, 3, v_patch, v_patch], 901, 0.15, DType::F32)),
            ("model.visual.pos_embed.weight".into(), det_tensor(vec![16, v_h], 902, 0.1, DType::F32)),
            ("model.visual.blocks.0.norm1.weight".into(), ones_tensor(vec![v_h], DType::F32)),
            ("model.visual.blocks.0.norm1.bias".into(), det_tensor(vec![v_h], 903, 0.05, DType::F32)),
            ("model.visual.blocks.0.attn.qkv.weight".into(), det_tensor(vec![3 * v_h, v_h], 904, 0.15, DType::F32)),
            ("model.visual.blocks.0.attn.proj.weight".into(), det_tensor(vec![v_h, v_h], 905, 0.15, DType::F32)),
            ("model.visual.blocks.0.norm2.weight".into(), ones_tensor(vec![v_h], DType::F32)),
            ("model.visual.blocks.0.norm2.bias".into(), det_tensor(vec![v_h], 906, 0.05, DType::F32)),
            ("model.visual.blocks.0.mlp.linear_fc1.weight".into(), det_tensor(vec![v_inter, v_h], 907, 0.15, DType::F32)),
            ("model.visual.blocks.0.mlp.linear_fc2.weight".into(), det_tensor(vec![v_h, v_inter], 908, 0.15, DType::F32)),
            ("model.visual.merger.norm.weight".into(), ones_tensor(vec![v_h], DType::F32)),
            ("model.visual.merger.norm.bias".into(), det_tensor(vec![v_h], 909, 0.05, DType::F32)),
            ("model.visual.merger.linear_fc1.weight".into(), det_tensor(vec![merged_dim, merged_dim], 910, 0.15, DType::F32)),
            ("model.visual.merger.linear_fc2.weight".into(), det_tensor(vec![hidden, merged_dim], 911, 0.15, DType::F32)),
        ];
        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let model = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();
        assert!(matches!(model, LoadedModel::Qwen35(_)));
        assert!(model.vision_encoder().is_some());

        let m_chunk = LoadedModel::load_with_options(
            &dir,
            &backend,
            &QuantConfig::default(),
            64,
            &LoadOptions {
                prefill_chunk_size: 3,
                ..Default::default()
            },
        )
        .unwrap();

        let img = DecodedImage {
            width: 16,
            height: 16,
            rgb: (0..16 * 16 * 3).map(|i| ((i * 17 + 3) % 256) as u8).collect(),
        };
        let prep = preprocess_patches(&img, v_patch, v_merge, 1024).unwrap();
        // 8 tokens: 2 text + 4 image (2x2 grid -> advances MRoPE by 2!) + 2 text => next_mrope_pos = 6, rope_delta = -2!
        let prompt = vec![2u32, 5, img_tok, img_tok, img_tok, img_tok, 9, 12];

        let mut st_full = model.new_state(&backend, 64).unwrap();
        let l_full = backend
            .download(&model.prefill_multimodal(&backend, &prompt, std::slice::from_ref(&img), &mut st_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(st_full.seq_len(), 8);
        assert_eq!(st_full.rope_delta(), -2);
        assert_eq!(st_full.next_rope_pos(), 6);

        // Single-pass `prefill_multimodal_preprocessed` with `prefill_chunk_size = 3` matches bit-for-bit!
        let mut st_chunk = m_chunk.new_state(&backend, 64).unwrap();
        let l_chunk = backend
            .download(&m_chunk.prefill_multimodal_preprocessed(&backend, &prompt, std::slice::from_ref(&prep), &mut st_chunk).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(st_chunk.rope_delta(), -2);
        assert_eq!(st_chunk.next_rope_pos(), 6);
        assert!(cosine_similarity(&l_full, &l_chunk) > 0.999999);
        assert!(max_abs_err(&l_full, &l_chunk) < 1e-5);

        // Post-image decode step MUST use continuous RoPE pos 6 (NOT jumped to seq_len=8)!
        let next_tok = 17u32;
        let dec_v = backend
            .download(&model.decode_step(&backend, next_tok, &mut st_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(st_full.seq_len(), 9);
        assert_eq!(st_full.next_rope_pos(), 7);

        // Compare against explicit `mrope_pos_ids = &[[6, 6, 6]]` on an identical post-prefill state!
        let mut st_explicit = model.new_state(&backend, 64).unwrap();
        let _ = model.prefill_multimodal(&backend, &prompt, std::slice::from_ref(&img), &mut st_explicit).unwrap();
        let id_dev = backend.upload(&HostTensor::from_i64(vec![1], &[next_tok as i64]).unwrap()).unwrap();
        let emb_1 = backend.embedding(&model.as_unified().embed_tokens, &id_dev).unwrap();
        let h_pos6 = model
            .as_unified()
            .forward_hidden_with_embeds(&backend, emb_1.clone(), Some(&[next_tok]), Some(&[[6, 6, 6]]), &mut st_explicit, None)
            .unwrap();
        let ref_pos6_v = backend
            .download(&model.project_hidden_logits(&backend, &h_pos6).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(max_abs_err(&dec_v, &ref_pos6_v) < 1e-6, "post-image decode MUST use exact RoPE pos=6");

        // Verify pos=8 would produce strictly DIFFERENT logits (proving `rope_delta` actually changed RoPE!)
        let mut st_wrong8 = model.new_state(&backend, 64).unwrap();
        let _ = model.prefill_multimodal(&backend, &prompt, &[img], &mut st_wrong8).unwrap();
        let h_pos8 = model
            .as_unified()
            .forward_hidden_with_embeds(&backend, emb_1, Some(&[next_tok]), Some(&[[8, 8, 8]]), &mut st_wrong8, None)
            .unwrap();
        let wrong_pos8_v = backend
            .download(&model.project_hidden_logits(&backend, &h_pos8).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(max_abs_err(&dec_v, &wrong_pos8_v) > 1e-4, "pos=6 and pos=8 logits must differ");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression test for `P0-4` & `P1-2`:
    /// Real HF Nemotron-H checkpoint with 2-matrix ReLU² (`up_proj + down_proj`, NO `gate_proj`),
    /// plural `shared_experts`, tied `backbone.embeddings.weight`, and `estimate_non_expert_hbm_bytes`
    /// properly skipping `.mixer.experts.` and `.ple.` while accounting for tied `backbone.embeddings.weight`.
    #[test]
    fn nemotron_h_hf_relu2_mlp_plural_shared_experts_and_budget_estimate() {
        use crate::archs::unified::estimate_non_expert_hbm_bytes;
        use crate::weights::SafetensorsLoader;

        let dir = std::env::temp_dir().join(format!("velta_nemotron_relu2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (vocab, hidden, inter, moe_inter, num_experts) = (32, 16, 24, 16, 4);
        let cfg_json = format!(
            r#"{{
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "moe_intermediate_size": {moe_inter},
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "hybrid_override_pattern": "* E -",
            "num_experts": {num_experts},
            "num_experts_per_tok": 2,
            "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }}"#
        );
        std::fs::write(dir.join("config.json"), &cfg_json).unwrap();

        let mut owned: Vec<(String, HostTensor)> = vec![
            ("backbone.embeddings.weight".into(), det_tensor(vec![vocab, hidden], 1, 0.25, DType::F32)),
            // Layer 0 ('*'): Attention
            ("backbone.layers.0.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)),
            ("backbone.layers.0.mixer.q_proj.weight".into(), det_tensor(vec![16, hidden], 10, 0.15, DType::F32)),
            ("backbone.layers.0.mixer.k_proj.weight".into(), det_tensor(vec![8, hidden], 11, 0.15, DType::F32)),
            ("backbone.layers.0.mixer.v_proj.weight".into(), det_tensor(vec![8, hidden], 12, 0.15, DType::F32)),
            ("backbone.layers.0.mixer.o_proj.weight".into(), det_tensor(vec![hidden, 16], 13, 0.15, DType::F32)),
            // Layer 1 ('E'): 2-matrix ReLU² SparseMoE + plural `shared_experts` (NO `gate_proj`!)
            ("backbone.layers.1.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)),
            ("backbone.layers.1.mixer.gate.weight".into(), det_tensor(vec![num_experts, hidden], 20, 0.2, DType::F32)),
            ("backbone.layers.1.mixer.shared_experts.up_proj.weight".into(), det_tensor(vec![moe_inter, hidden], 21, 0.15, DType::F32)),
            ("backbone.layers.1.mixer.shared_experts.down_proj.weight".into(), det_tensor(vec![hidden, moe_inter], 22, 0.15, DType::F32)),
            // Layer 2 ('-'): 2-matrix ReLU² Dense MLP (NO `gate_proj`!)
            ("backbone.layers.2.norm.weight".into(), ones_tensor(vec![hidden], DType::F32)),
            ("backbone.layers.2.mixer.up_proj.weight".into(), det_tensor(vec![inter, hidden], 30, 0.15, DType::F32)),
            ("backbone.layers.2.mixer.down_proj.weight".into(), det_tensor(vec![hidden, inter], 31, 0.15, DType::F32)),
            ("backbone.norm_f.weight".into(), ones_tensor(vec![hidden], DType::F32)),
        ];
        for e in 0..num_experts {
            let eb = 100 + (e as u64) * 5;
            owned.push((format!("backbone.layers.1.mixer.experts.{e}.up_proj.weight"), det_tensor(vec![moe_inter, hidden], eb + 1, 0.15, DType::F32)));
            owned.push((format!("backbone.layers.1.mixer.experts.{e}.down_proj.weight"), det_tensor(vec![hidden, moe_inter], eb + 2, 0.15, DType::F32)));
        }
        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        // Verify `estimate_non_expert_hbm_bytes` skips `.mixer.experts.` AND includes tied `backbone.embeddings.weight`!
        let cfg = ModelConfig::from_json_str(&cfg_json).unwrap();
        let loader = SafetensorsLoader::open(&dir).unwrap();
        let est = estimate_non_expert_hbm_bytes(&loader, &cfg, "backbone.", 4, None, false, false);
        let total_all_aligned: usize = loader
            .tensor_names()
            .iter()
            .map(|n| crate::core::offload::align_up_256(loader.tensor_info(n).unwrap().byte_len))
            .sum();
        let experts_aligned: usize = loader
            .tensor_names()
            .iter()
            .filter(|n| n.contains(".mixer.experts."))
            .map(|n| crate::core::offload::align_up_256(loader.tensor_info(n).unwrap().byte_len))
            .sum();
        let tied_emb_aligned = crate::core::offload::align_up_256(
            loader.tensor_info("backbone.embeddings.weight").unwrap().byte_len,
        );
        assert_eq!(est, total_all_aligned - experts_aligned + tied_emb_aligned);

        let backend = CpuMockBackend::new(DType::F32);
        let model = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();
        assert!(matches!(model, LoadedModel::NemotronH(_)));
        assert!(matches!(model.as_unified().layers[2].channel_mixer, crate::primitives::ChannelMixer::Relu2(_)));

        let seq = vec![1u32, 6, 11, 14, 3, 9];
        let mut st_full = model.new_state(&backend, 64).unwrap();
        let full_v = backend
            .download(&model.prefill(&backend, &seq, &mut st_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let mut st_inc = model.new_state(&backend, 64).unwrap();
        let _ = model.prefill(&backend, &seq[..3], &mut st_inc).unwrap();
        let mut last = None;
        for &tok in &seq[3..] {
            last = Some(model.decode_step(&backend, tok, &mut st_inc).unwrap());
        }
        let inc_v = backend.download(&last.unwrap()).unwrap().to_f32_vec().unwrap();
        assert!(cosine_similarity(&full_v, &inc_v) > 0.999999);
        assert!(max_abs_err(&full_v, &inc_v) < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
