use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::archs::config::{ModelConfig, PreQuantFormat, RopeScaling as ConfigRopeScaling};
use crate::archs::{ForwardDump, LoadOptions};
use crate::core::backend::{BackendTensor, CapturedGraph, LinearWeight, OpBackend};
use crate::core::offload::{align_up_256, OffloadStats, OffloadTelemetry};
use crate::core::tensor::{DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::{
    verify_greedy_drafts, ChannelMixer, DepthSchedule, ExpertPlacement, ExternalLookup,
    GatedDeltaNet, GqaAttention, GroupedRmsNorm, HyperConnection, MtpDraftHead, Qwen4MtpDraftHead,
    Qwen4PleLayer, Qwen4PleState, Relu2Mlp, RmsNorm, RopeScaling as PosRopeScaling, RopeTable,
    SparseMoe, SpeculativeOutcome, SwiGluMlp, TokenMixer,
};
use crate::state::{
    KvCacheMode, LayerKvCache, LayerState, Mamba2State, ModelState, PrefixCache, PrefixSnapshot,
    QsaIndexerSnapshot, QsaState, RecurrentState,
};
use crate::weights::{
    is_encrypted_model_dir, pack_expert_to_pinned, prepare_linear_weight_host,
    try_load_prequant_linear, try_load_prequant_linear_host, upload_linear_weight,
    upload_transposed_2d_streaming, HostLinearWeight, QuantCacheSession, QuantConfig,
    SafetensorsLoader,
};

/// Default chunk size for bounded-memory long-context prefill (`--prefill-chunk-size`).
pub const DEFAULT_PREFILL_CHUNK_SIZE: usize = 2048;

/// Detailed breakdown of captured static `S=1` Decode `AclGraph` subgraphs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AclGraphStats {
    pub pre_captured: usize,
    pub pre_total: usize,
    pub mlp_captured: usize,
    pub mlp_total: usize,
    pub head_captured: usize,
    pub head_total: usize,
}

impl AclGraphStats {
    pub fn total_captured(&self) -> usize {
        self.pre_captured + self.mlp_captured + self.head_captured
    }

    pub fn total_possible(&self) -> usize {
        self.pre_total + self.mlp_total + self.head_total
    }
}

impl fmt::Display for AclGraphStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{} (pre={}/{}, mlp={}/{}, head={}/{})",
            self.total_captured(),
            self.total_possible(),
            self.pre_captured,
            self.pre_total,
            self.mlp_captured,
            self.mlp_total,
            self.head_captured,
            self.head_total,
        )
    }
}

/// Optional MoE expert placement and dual-stream offload tracker attached to `UnifiedModel`.
pub struct MoeOffloadTracker {
    pub telemetry: Arc<OffloadTelemetry>,
    pub total_experts: usize,
    pub hbm_resident_experts: usize,
    pub offloaded_experts: usize,
    pub hbm_budget_bytes: Option<usize>,
    pub pinned_ram_bytes: usize,
    pub sync_offload: bool,
}

impl MoeOffloadTracker {
    pub fn snapshot(&self) -> OffloadStats {
        let (offload_hits, async_prefetch_bytes) = self.telemetry.snapshot();
        OffloadStats {
            total_experts: self.total_experts,
            hbm_resident_experts: self.hbm_resident_experts,
            offloaded_experts: self.offloaded_experts,
            hbm_budget_bytes: self.hbm_budget_bytes,
            pinned_ram_bytes: self.pinned_ram_bytes,
            sync_offload: self.sync_offload,
            offload_hits,
            async_prefetch_bytes,
        }
    }
}

/// Static `AclGraph` capturing a Full-Attention layer's `S=1` decode front half:
/// `in_hidden [1, H] -> input_layernorm -> q/k/v_proj -> optional gate split -> q_norm/k_norm`.
pub struct StaticDecodeAttnPreGraph {
    in_hidden: BackendTensor,
    pub(crate) out_q: BackendTensor,
    pub(crate) out_k: BackendTensor,
    pub(crate) out_v: BackendTensor,
    pub(crate) out_gate: Option<BackendTensor>,
    graph: CapturedGraph,
}

impl StaticDecodeAttnPreGraph {
    pub(crate) fn replay(
        &self,
        backend: &dyn OpBackend,
        hidden: &BackendTensor,
        hidden_size: usize,
    ) -> InferResult<()> {
        backend.copy_slice(&self.in_hidden, 0, hidden, 0, hidden_size)?;
        backend.execute_graph(&self.graph)
    }
}

/// Static `AclGraph` capturing a GatedDeltaNet layer's `S=1` decode front half (11 ops):
/// `in_hidden [1, H] -> input_layernorm -> in_proj_{qkv,z,b,a} -> silu(z), sigmoid(b), g(F32)`.
pub struct StaticDecodeGdnPreGraph {
    in_hidden: BackendTensor,
    pub(crate) out_qkv: BackendTensor,
    pub(crate) out_z_silu: BackendTensor,
    pub(crate) out_beta: BackendTensor,
    pub(crate) out_g: BackendTensor,
    graph: CapturedGraph,
}

impl StaticDecodeGdnPreGraph {
    pub(crate) fn replay(
        &self,
        backend: &dyn OpBackend,
        hidden: &BackendTensor,
        hidden_size: usize,
    ) -> InferResult<()> {
        backend.copy_slice(&self.in_hidden, 0, hidden, 0, hidden_size)?;
        backend.execute_graph(&self.graph)
    }
}

/// Polymorphic static `S=1` decode front-half graph for a `UnifiedLayer`.
pub enum UnifiedDecodePreGraph {
    FullAttn(StaticDecodeAttnPreGraph),
    LinearAttn(StaticDecodeGdnPreGraph),
}

/// Static `AclGraph` capturing a single layer's `S=1` decode MLP + residual block
/// (`post_attention_layernorm + SwiGLU MLP + residual add`) while dynamic attention / GDN
/// executes Eager (动静分区执行).
pub struct StaticDecodeMlpGraph {
    in_hidden: BackendTensor,
    in_attn: BackendTensor,
    out_hidden: BackendTensor,
    graph: CapturedGraph,
}

impl StaticDecodeMlpGraph {
    pub(crate) fn replay(
        &self,
        backend: &dyn OpBackend,
        hidden: &BackendTensor,
        mixer_out: &BackendTensor,
        hidden_size: usize,
    ) -> InferResult<BackendTensor> {
        backend.copy_slice(&self.in_hidden, 0, hidden, 0, hidden_size)?;
        backend.copy_slice(&self.in_attn, 0, mixer_out, 0, hidden_size)?;
        backend.execute_graph(&self.graph)?;
        let next_hidden = backend.alloc(&[1, hidden_size], hidden.dtype())?;
        backend.copy_slice(&next_hidden, 0, &self.out_hidden, 0, hidden_size)?;
        Ok(next_hidden)
    }
}

/// Static `AclGraph` capturing `S=1` decode output head: `final_norm -> lm_head -> out_logits [1, V]`.
pub struct StaticDecodeHeadGraph {
    in_hidden: BackendTensor,
    out_logits: BackendTensor,
    graph: CapturedGraph,
}

impl StaticDecodeHeadGraph {
    /// Replay the captured head graph (`final_norm -> lm_head`) into the persistent `out_logits` slot.
    ///
    /// NOTE: The returned `BackendTensor` aliases `self.out_logits` (overwritten on the next
    /// `decode_step`); callers must download/sample logits before invoking another decode step.
    pub(crate) fn replay(
        &self,
        backend: &dyn OpBackend,
        hidden: &BackendTensor,
        hidden_size: usize,
    ) -> InferResult<BackendTensor> {
        backend.copy_slice(&self.in_hidden, 0, hidden, 0, hidden_size)?;
        backend.execute_graph(&self.graph)?;
        Ok(self.out_logits.clone())
    }
}

/// One composable layer in Velta's 7-module unified execution backbone:
/// supports paired Attn/GDN/QSA/Mamba2/MLA + Dense/SparseMoe layers, 4-stream `HyperConnection`,
/// `Qwen4PleLayer` / legacy `ExternalLookup`, AND standalone token-mixer-only or channel-mixer-only layers.
pub struct UnifiedLayer {
    pub input_layernorm: Option<RmsNorm>,
    pub attn_hc: Option<HyperConnection>,
    pub qwen4_ple: Option<Qwen4PleLayer>,
    pub token_mixer: TokenMixer,
    pub external_lookup: Option<ExternalLookup>,
    pub post_attention_layernorm: Option<RmsNorm>,
    pub mlp_hc: Option<HyperConnection>,
    pub channel_mixer: ChannelMixer,
    pub decode_pre_graph: Option<UnifiedDecodePreGraph>,
    pub decode_mlp_graph: Option<StaticDecodeMlpGraph>,
}

/// Generic 7-module LLM execution engine core shared across Qwen3, Qwen3.5, Qwen3-MoE,
/// Qwen4-MoE, Nemotron-H, and Llama with zero hardcoded model-name branches in execution!
pub struct UnifiedModel {
    pub config: ModelConfig,
    pub embed_tokens: BackendTensor,
    pub layers: Vec<UnifiedLayer>,
    pub norm: Option<RmsNorm>,
    pub hc_count: usize,
    pub final_hc_mixer: Option<HyperConnection>,
    pub lm_head: LinearWeight,
    pub rope: RopeTable,
    /// Optional dedicated RoPE table for `TokenMixer::Mla` layers whose decoupled `qk_rope_head_dim`
    /// differs from `config.head_dim`.
    pub mla_rope: Option<RopeTable>,
    pub schedule: DepthSchedule,
    pub draft_head: Option<MtpDraftHead>,
    pub qwen4_draft_head: Option<Qwen4MtpDraftHead>,
    pub use_acl_graph: bool,
    pub decode_head_graph: Option<StaticDecodeHeadGraph>,
    pub graph_stats: AclGraphStats,
    pub kv_mode: KvCacheMode,
    pub prefill_chunk_size: usize,
    pub offload_tracker: Option<MoeOffloadTracker>,
}

impl UnifiedModel {
    /// Assemble a `UnifiedModel` from loaded layers, building its `RopeTable`, `DepthSchedule`,
    /// and capturing all eligible static `S=1` decode `AclGraph` subgraphs automatically.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        config: ModelConfig,
        embed_tokens: BackendTensor,
        mut layers: Vec<UnifiedLayer>,
        norm: RmsNorm,
        lm_head: LinearWeight,
        draft_head: Option<MtpDraftHead>,
        offload_tracker: Option<MoeOffloadTracker>,
        backend: &dyn OpBackend,
        max_seq_len: usize,
        opts: &LoadOptions,
    ) -> InferResult<Self> {
        let effective_max_seq = max_seq_len.min(config.max_position_embeddings).max(64);
        let rope = build_rope_table(backend, &config, effective_max_seq)?;

        // Build a dedicated MLA RoPE table whenever any layer uses `TokenMixer::Mla`
        // (MLA applies decoupled RoPE strictly to `qk_rope_head_dim` with `partial_rotary_factor=1.0`).
        let mut mla_rope_dim: Option<usize> = None;
        for layer in &layers {
            if let TokenMixer::Mla(ref mla) = layer.token_mixer {
                match mla_rope_dim {
                    None => mla_rope_dim = Some(mla.qk_rope_head_dim),
                    Some(prev) if prev != mla.qk_rope_head_dim => {
                        return Err(InferError::Config(format!(
                            "inconsistent MLA qk_rope_head_dim across layers: {prev} vs {}",
                            mla.qk_rope_head_dim
                        )));
                    }
                    Some(_) => {}
                }
            }
        }
        let mla_rope = match mla_rope_dim {
            Some(d_rope) => Some(build_rope_table_with_dims(
                backend,
                &config,
                effective_max_seq,
                d_rope,
                1.0,
            )?),
            None => None,
        };

        let schedule = DepthSchedule::standard(layers.len());

        let (decode_head_graph, graph_stats) = if opts.use_acl_graph {
            capture_unified_decode_graphs(backend, &config, &mut layers, Some(&norm), None, &lm_head)?
        } else {
            (None, count_possible_decode_graphs(&layers))
        };

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm: Some(norm),
            hc_count: 1,
            final_hc_mixer: None,
            lm_head,
            rope,
            mla_rope,
            schedule,
            draft_head,
            qwen4_draft_head: None,
            use_acl_graph: opts.use_acl_graph,
            decode_head_graph,
            graph_stats,
            kv_mode: opts.kv_mode(),
            prefill_chunk_size: opts.prefill_chunk_size,
            offload_tracker,
        })
    }

    /// Assemble a multi-stream `HyperConnection` `UnifiedModel` (real `Qwen4-35B-A3B`) using
    /// `final_hc_mixer` for final readout and optional 4-stream `Qwen4MtpDraftHead`.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_with_hc(
        config: ModelConfig,
        embed_tokens: BackendTensor,
        mut layers: Vec<UnifiedLayer>,
        final_hc_mixer: HyperConnection,
        lm_head: LinearWeight,
        qwen4_draft_head: Option<Qwen4MtpDraftHead>,
        offload_tracker: Option<MoeOffloadTracker>,
        backend: &dyn OpBackend,
        max_seq_len: usize,
        opts: &LoadOptions,
    ) -> InferResult<Self> {
        let effective_max_seq = max_seq_len.min(config.max_position_embeddings).max(64);
        let rope = build_rope_table(backend, &config, effective_max_seq)?;
        let schedule = DepthSchedule::standard(layers.len());
        let hc_count = config.hc_count.max(1);
        let (decode_head_graph, graph_stats) = if opts.use_acl_graph {
            capture_unified_decode_graphs(
                backend,
                &config,
                &mut layers,
                None,
                Some(&final_hc_mixer),
                &lm_head,
            )?
        } else {
            (None, count_possible_decode_graphs(&layers))
        };

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm: None,
            hc_count,
            final_hc_mixer: Some(final_hc_mixer),
            lm_head,
            rope,
            mla_rope: None,
            schedule,
            draft_head: None,
            qwen4_draft_head,
            use_acl_graph: opts.use_acl_graph,
            decode_head_graph,
            graph_stats,
            kv_mode: opts.kv_mode(),
            prefill_chunk_size: opts.prefill_chunk_size,
            offload_tracker,
        })
    }

    pub fn has_draft_head(&self) -> bool {
        self.draft_head.is_some() || self.qwen4_draft_head.is_some()
    }

    pub fn has_qwen4_draft_head(&self) -> bool {
        self.qwen4_draft_head.is_some()
    }

    pub fn offload_stats(&self) -> Option<OffloadStats> {
        self.offload_tracker.as_ref().map(MoeOffloadTracker::snapshot)
    }

    /// Allocate per-layer inference state purely from each layer's `TokenMixer` variant.
    pub fn new_state(&self, backend: &dyn OpBackend, max_seq_len: usize) -> InferResult<ModelState> {
        let dtype = backend.compute_dtype();
        let mut layer_states = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let st = match &layer.token_mixer {
                TokenMixer::None => LayerState::Empty,
                TokenMixer::Gqa(attn) => LayerState::Kv(LayerKvCache::new(
                    backend,
                    attn.num_kv_heads,
                    max_seq_len,
                    attn.head_dim,
                    dtype,
                    self.kv_mode,
                )?),
                TokenMixer::Mla(mla) => LayerState::Kv(LayerKvCache::new(
                    backend,
                    mla.num_heads,
                    max_seq_len,
                    mla.qk_head_dim(),
                    dtype,
                    self.kv_mode,
                )?),
                TokenMixer::GatedDeltaNet(gdn) => {
                    let conv_dim =
                        2 * gdn.num_k_heads * gdn.head_k_dim + gdn.num_v_heads * gdn.head_v_dim;
                    LayerState::Recurrent(RecurrentState::new(
                        backend,
                        conv_dim,
                        gdn.conv_kernel_size,
                        gdn.num_v_heads,
                        gdn.head_k_dim,
                        gdn.head_v_dim,
                        dtype,
                    )?)
                }
                TokenMixer::Mamba2(m2) => LayerState::Mamba2(Mamba2State::new(
                    backend,
                    m2.conv_dim(),
                    m2.d_conv,
                    m2.num_heads,
                    m2.head_dim,
                    m2.d_state,
                    dtype,
                )?),
                TokenMixer::Qsa(qsa) => LayerState::Qsa(QsaState::new(
                    LayerKvCache::new(
                        backend,
                        qsa.attn.num_kv_heads,
                        max_seq_len,
                        qsa.attn.head_dim,
                        dtype,
                        self.kv_mode,
                    )?,
                    qsa.micro_block_size,
                )?),
            };
            layer_states.push(st);
        }
        let mut state = ModelState::new(layer_states, max_seq_len);
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ref ple) = layer.qwen4_ple {
                state.set_ple_state(i, ple.new_state())?;
            }
        }
        Ok(state)
    }

    /// Allocate a dedicated QSA state matching `self.qwen4_draft_head` (when Qwen4 MTP is attached).
    pub fn new_mtp_qsa_state(
        &self,
        backend: &dyn OpBackend,
        max_seq_len: usize,
    ) -> InferResult<Option<QsaState>> {
        let Some(ref head) = self.qwen4_draft_head else {
            return Ok(None);
        };
        let kv = LayerKvCache::new(
            backend,
            head.attn.attn.num_kv_heads,
            max_seq_len,
            head.attn.attn.head_dim,
            backend.compute_dtype(),
            KvCacheMode::Contiguous,
        )?;
        Ok(Some(QsaState::new(kv, head.attn.micro_block_size)?))
    }

    /// Allocate a dedicated KV cache matching `self.draft_head` (if MTP is attached).
    pub fn new_mtp_kv_cache(
        &self,
        backend: &dyn OpBackend,
        max_seq_len: usize,
    ) -> InferResult<Option<LayerKvCache>> {
        let Some(ref head) = self.draft_head else {
            return Ok(None);
        };
        Ok(Some(LayerKvCache::new(
            backend,
            head.attn.num_kv_heads,
            max_seq_len,
            head.attn.head_dim,
            backend.compute_dtype(),
            KvCacheMode::Contiguous,
        )?))
    }

    /// Prefill `token_ids` (automatically using chunked prefill when `token_ids.len() > prefill_chunk_size`)
    /// and return last-token logits `[1, vocab_size]`.
    pub fn prefill(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        let (logits, _last_hidden) = self.prefill_with_hidden(backend, token_ids, state)?;
        Ok(logits)
    }

    /// Prefill `token_ids` (chunked when `prefill_chunk_size > 0`) and return BOTH
    /// `(last_token_logits [1, V], last_token_hidden [1, H])` (ideal for starting MTP decoding).
    pub fn prefill_with_hidden(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        if token_ids.is_empty() {
            return Err(InferError::Runtime("prefill received empty token_ids".into()));
        }
        let chunk_sz = if self.prefill_chunk_size > 0 {
            self.prefill_chunk_size
        } else {
            token_ids.len()
        };

        let mut last_chunk_hidden = None;
        for chunk in token_ids.chunks(chunk_sz) {
            let h = self.forward_hidden(backend, chunk, state, None, false)?;
            last_chunk_hidden = Some(h);
        }
        let hidden = last_chunk_hidden.expect("token_ids non-empty");
        let last_len = hidden.shape()[0];
        let last_slice = backend.slice_dim0(&hidden, last_len - 1, 1)?;
        // Return an independently owned `[1, H]` buffer (never aliases a graph slot or multi-token slab).
        let last_hidden = copy_owned_tensor(backend, &last_slice)?;
        let logits = self.project_hidden_logits(backend, &last_hidden)?;
        Ok((logits, last_hidden))
    }

    /// Prefix-cached prefill: probes `cache.match_longest(token_ids)`, restores the longest matched
    /// KV/recurrent state into `state`, prefills ONLY the uncached suffix tokens, and caches the
    /// resulting full-prefix snapshot. Returns `(logits [1, V], matched_prefix_tokens)`.
    pub fn prefill_with_prefix_cache(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
        cache: &mut PrefixCache,
    ) -> InferResult<(BackendTensor, usize)> {
        if token_ids.is_empty() {
            return Err(InferError::Runtime(
                "prefill_with_prefix_cache received empty token_ids".into(),
            ));
        }

        let matched_len = if let Some((len, snap)) = cache.match_longest(token_ids) {
            let snap_owned = snap.clone();
            snap_owned.restore_into_state(backend, state)?;
            state.set_token_history(token_ids[..len].to_vec());
            len
        } else {
            state.reset(backend)?;
            0
        };

        let suffix = &token_ids[matched_len..];
        let logits = self.prefill(backend, suffix, state)?;
        let full_snap = PrefixSnapshot::capture_from_state(backend, state)?;
        let _ = cache.insert(token_ids.to_vec(), full_snap);
        Ok((logits, matched_len))
    }

    /// Decode a single token and return logits `[1, vocab_size]`.
    pub fn decode_step(
        &self,
        backend: &dyn OpBackend,
        token_id: u32,
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        let hidden = self.forward_hidden(backend, &[token_id], state, None, true)?;
        if let Some(ref hg) = self.decode_head_graph {
            return hg.replay(backend, &hidden, self.hc_count * self.config.hidden_size);
        }
        self.project_hidden_logits(backend, &hidden)
    }

    /// Lossless greedy speculative Multi-Token Prediction for real 4-stream `Qwen4MtpDraftHead`:
    /// chains `num_draft_tokens` draft steps on `prev_hc_hidden_1_4h` (`[1, hc_count * H]`),
    /// verifies in one batched target forward pass, and rolls back via lightweight
    /// `MtpNonKvRollback` + O(1) KV truncation + `QsaIndexerSnapshot` on mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_qwen4_mtp(
        &self,
        backend: &dyn OpBackend,
        prev_token_id: u32,
        prev_hc_hidden: &BackendTensor,
        num_draft_tokens: usize,
        state: &mut ModelState,
        mtp_qsa_state: &mut QsaState,
    ) -> InferResult<(SpeculativeOutcome, BackendTensor)> {
        let head = self.qwen4_draft_head.as_ref().ok_or_else(|| {
            InferError::Runtime("decode_step_qwen4_mtp called without Qwen4MtpDraftHead".into())
        })?;
        let pos_before = state.seq_len();
        let rope_pos_before = state.next_rope_pos();
        let mtp_pos_before = mtp_qsa_state.kv.seq_len();
        let rem_state = state.max_seq_len().saturating_sub(pos_before);
        let rem_rope = self.rope.max_seq_len.saturating_sub(rope_pos_before);
        let rem_mtp_kv = kv_max_seq_len(&mtp_qsa_state.kv).saturating_sub(mtp_pos_before);
        if rem_state == 0 || rem_rope == 0 {
            return Err(InferError::Runtime(format!(
                "decode_step_qwen4_mtp: sequence limit reached at pos={pos_before}"
            )));
        }
        let k = num_draft_tokens
            .min(rem_state.saturating_sub(1))
            .min(rem_mtp_kv)
            .min(rem_rope.saturating_sub(1));
        if k == 0 {
            let h = self.forward_hidden(backend, &[prev_token_id], state, None, false)?;
            let h_owned = copy_owned_tensor(backend, &h)?;
            let logits = self.project_hidden_logits(backend, &h_owned)?;
            let row = backend.download(&logits)?.to_f32_vec()?;
            return Ok((verify_greedy_drafts(&[], &[row]), h_owned));
        }

        let non_kv_rollback = MtpNonKvRollback::capture(backend, state)?;
        let mut mtp_idx_snaps = Vec::with_capacity(k + 1);
        mtp_idx_snaps.push(mtp_qsa_state.snapshot_indexer());

        let mut drafts = Vec::with_capacity(k);
        let mut cur_hc = prev_hc_hidden.clone();
        let mut cur_tok = prev_token_id;
        for step in 0..k {
            let id_dev = backend.upload(&HostTensor::from_i64(vec![1], &[cur_tok as i64])?)?;
            let tok_emb = backend.embedding(&self.embed_tokens, &id_dev)?;
            let (next_hc, draft_logits) = head.draft_step(
                backend,
                &cur_hc,
                &tok_emb,
                &self.lm_head,
                &self.rope,
                rope_pos_before + step,
                mtp_qsa_state,
            )?;
            let d_tok = backend.argmax_last_token(&draft_logits)?;
            drafts.push(d_tok);
            mtp_idx_snaps.push(mtp_qsa_state.snapshot_indexer());
            cur_hc = next_hc;
            cur_tok = d_tok;
        }

        let mut verify_input = Vec::with_capacity(k + 1);
        verify_input.push(prev_token_id);
        verify_input.extend_from_slice(&drafts);

        let hidden_all = self.forward_hidden(backend, &verify_input, state, None, false)?;
        let logits_all = self.project_hidden_logits(backend, &hidden_all)?;
        let logits_flat = backend.download(&logits_all)?.to_f32_vec()?;
        let vocab = self.config.vocab_size;
        let mut target_rows = Vec::with_capacity(k + 1);
        for r in 0..(k + 1) {
            target_rows.push(logits_flat[r * vocab..(r + 1) * vocab].to_vec());
        }

        let outcome = verify_greedy_drafts(&drafts, &target_rows);
        let accepted = outcome.num_draft_accepted;
        if accepted < k {
            non_kv_rollback.restore_and_truncate_kv(backend, state)?;
            let _ = self.forward_hidden(backend, &verify_input[..1 + accepted], state, None, false)?;
            mtp_qsa_state.kv.truncate(mtp_pos_before + accepted);
            mtp_qsa_state.restore_indexer(&mtp_idx_snaps[accepted]);
        }
        let row_slice = backend.slice_dim0(&hidden_all, accepted, 1)?;
        let next_last_hc = copy_owned_tensor(backend, &row_slice)?;
        Ok((outcome, next_last_hc))
    }

    /// Lossless greedy speculative Multi-Token Prediction (`MtpDraftHead`) decode step:
    ///
    /// Given the last emitted token `prev_token_id` (not yet fed into target KV cache) and its
    /// generating hidden state `prev_hidden_1h` (`[1, H]`):
    /// 1. Chains `num_draft_tokens` steps of `draft_head` to propose `drafts = [d_0, ..., d_{K-1}]`.
    /// 2. Verifies all `K` drafts in ONE batched target forward pass over `[prev_token_id, d_0, ..., d_{K-1}]`.
    /// 3. Runs [`verify_greedy_drafts`] and rolls back target `state` + `mtp_kv_cache` cleanly to
    ///    the exact accepted prefix length (`pos_before + 1 + num_draft_accepted`), guaranteeing
    ///    **100% bit-exact token parity** with standard 1-token greedy `decode_step`.
    ///
    /// Returns `(SpeculativeOutcome, next_last_hidden [1, H])`.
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
        let head = self.draft_head.as_ref().ok_or_else(|| {
            InferError::Runtime("decode_step_mtp called on model without MtpDraftHead".into())
        })?;
        let pos_before = state.seq_len();
        let rope_pos_before = state.next_rope_pos();
        let mtp_pos_before = mtp_kv_cache.seq_len();
        let rem_state = state.max_seq_len().saturating_sub(pos_before);
        let rem_rope = self.rope.max_seq_len.saturating_sub(rope_pos_before);
        if rem_state == 0 || rem_rope == 0 {
            return Err(InferError::Runtime(format!(
                "decode_step_mtp: sequence limit reached at pos={pos_before}, rope_pos={rope_pos_before} (state_max={}, rope_max={})",
                state.max_seq_len(),
                self.rope.max_seq_len
            )));
        }
        let rem_mtp_kv = kv_max_seq_len(mtp_kv_cache).saturating_sub(mtp_pos_before);
        // Clamp `k` across all 3 capacity bounds: target state, MTP KV cache, and RoPE table!
        let k = num_draft_tokens
            .min(rem_state.saturating_sub(1))
            .min(rem_mtp_kv)
            .min(rem_rope.saturating_sub(1));
        if k == 0 {
            // Degenerate 1-token step when only 1 slot remains or K == 0
            let h = self.forward_hidden(backend, &[prev_token_id], state, None, false)?;
            let h_owned = copy_owned_tensor(backend, &h)?;
            let logits = self.project_hidden_logits(backend, &h_owned)?;
            let row = backend.download(&logits)?.to_f32_vec()?;
            let outcome = verify_greedy_drafts(&[], &[row]);
            return Ok((outcome, h_owned));
        }

        let fast_rollback = state.supports_fast_rollback();
        let pre_rollback = if fast_rollback {
            None
        } else {
            Some(MtpNonKvRollback::capture(backend, state)?)
        };

        // 1. Propose `K` speculative draft tokens via chained `MtpDraftHead::draft_step`
        //    using true global sequence RoPE positions `pos_before + step`.
        let mut drafts = Vec::with_capacity(k);
        let mut cur_hidden = prev_hidden_1h.clone();
        let mut cur_tok = prev_token_id;
        for step in 0..k {
            let id_dev = backend.upload(&HostTensor::from_i64(vec![1], &[cur_tok as i64])?)?;
            let tok_emb = backend.embedding(&self.embed_tokens, &id_dev)?;
            let (new_h, draft_logits) = head.draft_step(
                backend,
                &cur_hidden,
                &tok_emb,
                &self.lm_head,
                &self.rope,
                rope_pos_before + step,
                mtp_kv_cache,
            )?;
            let d_tok = backend.argmax_last_token(&draft_logits)?;
            drafts.push(d_tok);
            cur_hidden = new_h;
            cur_tok = d_tok;
        }

        // 2. Single batched target verification pass over `[prev_token_id, d_0, ..., d_{K-1}]`.
        let mut verify_input = Vec::with_capacity(k + 1);
        verify_input.push(prev_token_id);
        verify_input.extend_from_slice(&drafts);

        let hidden_all = self.forward_hidden(backend, &verify_input, state, None, false)?;
        let logits_all = self.project_hidden_logits(backend, &hidden_all)?;
        let logits_flat = backend.download(&logits_all)?.to_f32_vec()?;
        let vocab = self.config.vocab_size;
        let mut target_rows = Vec::with_capacity(k + 1);
        for r in 0..(k + 1) {
            target_rows.push(logits_flat[r * vocab..(r + 1) * vocab].to_vec());
        }

        // 3. Lossless greedy verification.
        let outcome = verify_greedy_drafts(&drafts, &target_rows);
        let accepted = outcome.num_draft_accepted;
        let confirmed_kv_len = pos_before + 1 + accepted;

        // 4. Roll back target state & MTP KV cache on partial acceptance.
        if accepted < k {
            if fast_rollback {
                let ok = state.truncate_kv_only(confirmed_kv_len);
                debug_assert!(ok);
            } else if let Some(rollback) = pre_rollback {
                rollback.restore_and_truncate_kv(backend, state)?;
                let _ =
                    self.forward_hidden(backend, &verify_input[..1 + accepted], state, None, false)?;
            }
            mtp_kv_cache.truncate(mtp_pos_before + accepted);
        }

        // Return an independently owned `[1, H]` hidden state for row `accepted`.
        let row_slice = backend.slice_dim0(&hidden_all, accepted, 1)?;
        let next_last_hidden = copy_owned_tensor(backend, &row_slice)?;
        Ok((outcome, next_last_hidden))
    }

    /// Run transformer layers on `token_ids` and return unnormalized `[S, hidden_size]` hidden states.
    pub fn forward_hidden_only(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        if token_ids.is_empty() {
            return Err(InferError::Runtime(
                "forward_hidden_only received empty token_ids".into(),
            ));
        }
        let h = self.forward_hidden(backend, token_ids, state, None, false)?;
        copy_owned_tensor(backend, &h)
    }

    /// Collapse final multi-stream state via `hyper_connection_mixer` (or apply `final_norm`).
    pub fn apply_final_readout(
        &self,
        backend: &dyn OpBackend,
        hidden_slice: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        if let Some(ref mixer) = self.final_hc_mixer {
            mixer.final_mix(backend, hidden_slice)
        } else if let Some(ref norm) = self.norm {
            norm.forward(backend, hidden_slice)
        } else {
            Err(InferError::Config(
                "UnifiedModel has neither final_hc_mixer nor final norm".into(),
            ))
        }
    }

    /// Project a `[rows, H]` (or `[rows, hc*H]` for Qwen4) hidden slice into `[rows, vocab_size]`.
    pub fn project_hidden_logits(
        &self,
        backend: &dyn OpBackend,
        hidden_slice: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let normed = self.apply_final_readout(backend, hidden_slice)?;
        self.lm_head.forward(backend, &normed)
    }

    /// Full sequence forward pass capturing F32 per-layer hidden states & full logits for golden-diff.
    pub fn forward_with_layer_dumps(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<ForwardDump> {
        let mut dumps: Vec<(String, HostTensor)> = Vec::with_capacity(self.layers.len() + 3);
        let hidden = self.forward_hidden(backend, token_ids, state, Some(&mut dumps), false)?;
        let normed = self.apply_final_readout(backend, &hidden)?;
        let normed_f32 = backend.download(&normed)?.into_dtype(DType::F32)?;
        dumps.push(("final_norm".to_string(), normed_f32));

        let logits_dev = self.lm_head.forward(backend, &normed)?;
        let logits_f32 = backend.download(&logits_dev)?.into_dtype(DType::F32)?;
        dumps.push(("logits".to_string(), logits_f32.clone()));

        Ok(ForwardDump {
            tensors: dumps,
            logits: logits_f32,
        })
    }

    /// Multimodal-ready forward core accepting precomputed `[S, hidden_size]` embeddings and
    /// optional 3D `mrope_pos_ids: Option<&[[usize; 3]]>` (Stage D Vision ViT hook).
    ///
    /// Automatically chunks along the sequence dimension when `S > prefill_chunk_size` and
    /// `dumps.is_none()` so peak intermediate activation HBM stays strictly bounded.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hidden_with_embeds(
        &self,
        backend: &dyn OpBackend,
        embeds: BackendTensor,
        token_ids: Option<&[u32]>,
        mrope_pos_ids: Option<&[[usize; 3]]>,
        state: &mut ModelState,
        dumps: Option<&mut Vec<(String, HostTensor)>>,
    ) -> InferResult<BackendTensor> {
        let esh = embeds.shape();
        if esh.len() != 2 || esh[1] != self.config.hidden_size {
            return Err(InferError::Shape(format!(
                "forward_hidden_with_embeds expects [S, {}], got {esh:?}",
                self.config.hidden_size
            )));
        }
        let seq_len = esh[0];
        if let Some(toks) = token_ids {
            if toks.len() != seq_len {
                return Err(InferError::Shape(format!(
                    "forward_hidden_with_embeds token_ids len {} != embeds rows {seq_len}",
                    toks.len()
                )));
            }
        }
        if let Some(pos) = mrope_pos_ids {
            if pos.len() != seq_len {
                return Err(InferError::Shape(format!(
                    "forward_hidden_with_embeds mrope_pos_ids len {} != embeds rows {seq_len}",
                    pos.len()
                )));
            }
        }
        if self.prefill_chunk_size > 0 && seq_len > self.prefill_chunk_size && dumps.is_none() {
            let out_width = self.hc_count * self.config.hidden_size;
            let out = backend.alloc(&[seq_len, out_width], embeds.dtype())?;
            let mut offset = 0usize;
            while offset < seq_len {
                let clen = self.prefill_chunk_size.min(seq_len - offset);
                let emb_chunk = backend.slice_dim0(&embeds, offset, clen)?;
                let tok_chunk = token_ids.map(|t| &t[offset..offset + clen]);
                let pos_chunk = mrope_pos_ids.map(|p| &p[offset..offset + clen]);
                let h_chunk = self.forward_hidden_with_embeds_inner(
                    backend,
                    emb_chunk,
                    tok_chunk,
                    pos_chunk,
                    state,
                    None,
                    false,
                )?;
                backend.copy_slice(&out, offset * out_width, &h_chunk, 0, clen * out_width)?;
                offset += clen;
            }
            return Ok(out);
        }
        self.forward_hidden_with_embeds_inner(
            backend,
            embeds,
            token_ids,
            mrope_pos_ids,
            state,
            dumps,
            false,
        )
    }

    /// Chunked multimodal prefill returning ONLY an independently owned `[1, hidden_size]` last-token
    /// hidden state (drops prior chunk hidden tensors immediately for minimal HBM footprint).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_last_hidden_with_embeds(
        &self,
        backend: &dyn OpBackend,
        embeds: BackendTensor,
        token_ids: Option<&[u32]>,
        mrope_pos_ids: Option<&[[usize; 3]]>,
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        let esh = embeds.shape();
        if esh.len() != 2 || esh[0] == 0 || esh[1] != self.config.hidden_size {
            return Err(InferError::Shape(format!(
                "forward_last_hidden_with_embeds expects non-empty [S, {}], got {esh:?}",
                self.config.hidden_size
            )));
        }
        let seq_len = esh[0];
        if let Some(toks) = token_ids {
            if toks.len() != seq_len {
                return Err(InferError::Shape(format!(
                    "forward_last_hidden_with_embeds token_ids len {} != embeds rows {seq_len}",
                    toks.len()
                )));
            }
        }
        if let Some(pos) = mrope_pos_ids {
            if pos.len() != seq_len {
                return Err(InferError::Shape(format!(
                    "forward_last_hidden_with_embeds mrope_pos_ids len {} != embeds rows {seq_len}",
                    pos.len()
                )));
            }
        }
        let chunk_sz = if self.prefill_chunk_size > 0 {
            self.prefill_chunk_size
        } else {
            seq_len
        };
        let mut last_chunk_hidden = None;
        let mut offset = 0usize;
        while offset < seq_len {
            let clen = chunk_sz.min(seq_len - offset);
            let emb_chunk = if offset == 0 && clen == seq_len {
                embeds.clone()
            } else {
                backend.slice_dim0(&embeds, offset, clen)?
            };
            let tok_chunk = token_ids.map(|t| &t[offset..offset + clen]);
            let pos_chunk = mrope_pos_ids.map(|p| &p[offset..offset + clen]);
            let h_chunk = self.forward_hidden_with_embeds_inner(
                backend,
                emb_chunk,
                tok_chunk,
                pos_chunk,
                state,
                None,
                false,
            )?;
            last_chunk_hidden = Some(h_chunk);
            offset += clen;
        }
        let hidden = last_chunk_hidden.expect("seq_len > 0");
        let last_len = hidden.shape()[0];
        let last_slice = backend.slice_dim0(&hidden, last_len - 1, 1)?;
        copy_owned_tensor(backend, &last_slice)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hidden_with_embeds_inner(
        &self,
        backend: &dyn OpBackend,
        embeds: BackendTensor,
        token_ids: Option<&[u32]>,
        mrope_pos_ids: Option<&[[usize; 3]]>,
        state: &mut ModelState,
        mut dumps: Option<&mut Vec<(String, HostTensor)>>,
        allow_decode_graph: bool,
    ) -> InferResult<BackendTensor> {
        let kv_pos = state.seq_len();
        let rope_pos = state.next_rope_pos();
        let esh = embeds.shape();
        if esh.len() != 2 || esh[1] != self.config.hidden_size {
            return Err(InferError::Shape(format!(
                "forward_hidden_with_embeds expects [S, {}], got {esh:?}",
                self.config.hidden_size
            )));
        }
        let seq_len = esh[0];
        let mut hidden = embeds;
        if let Some(ref mut d) = dumps {
            d.push((
                "embed".to_string(),
                backend.download(&hidden)?.into_dtype(DType::F32)?,
            ));
        }
        if self.hc_count > 1 {
            hidden = HyperConnection::widen_streams(backend, &hidden, self.hc_count)?;
        }

        let mrope_interleaved = matches!(
            self.config.rope_scaling,
            ConfigRopeScaling::Mrope {
                mrope_interleaved: true,
                ..
            }
        );

        // When `rope_delta != 0` (post-image text continuation) and no explicit `mrope_pos_ids`
        // were provided, QSA needs `kv_pos` for KV/indexer alignment and `rope_pos` for RoPE.
        let uniform_mrope_fallback: Option<Vec<[usize; 3]>> =
            if mrope_pos_ids.is_none() && rope_pos != kv_pos {
                Some((rope_pos..rope_pos + seq_len).map(|p| [p, p, p]).collect())
            } else {
                None
            };

        let hidden_size = self.config.hidden_size;
        let allow_graph =
            allow_decode_graph && seq_len == 1 && dumps.is_none() && mrope_pos_ids.is_none();

        for layer_idx in self.schedule.execution_order() {
            let layer = &self.layers[layer_idx];

            // Qwen4 multi-stream PLE injection (runs BEFORE attn_hyper_connection on `layer.qwen4_ple`)
            if let (Some(ref ple), Some(toks)) = (&layer.qwen4_ple, token_ids) {
                if let Some(ple_st) = state.ple_state_mut(layer_idx) {
                    let ple_delta = ple.forward(backend, &hidden, toks, ple_st)?;
                    hidden = backend.add(&hidden, &ple_delta)?;
                }
            }

            // Case 0: Multi-stream Hyper-Connection layer (`Qwen4-35B-A3B` exact path)
            if let (Some(ref attn_hc), Some(ref mlp_hc)) = (&layer.attn_hc, &layer.mlp_hc) {
                let layer_rope = if matches!(layer.token_mixer, TokenMixer::Mla(_)) {
                    self.mla_rope.as_ref().unwrap_or(&self.rope)
                } else {
                    &self.rope
                };
                let is_qsa = matches!(layer.token_mixer, TokenMixer::Qsa(_));
                let effective_mrope = mrope_pos_ids.or(if is_qsa {
                    uniform_mrope_fallback.as_deref()
                } else {
                    None
                });
                let mrope_arg = effective_mrope.map(|pos_thw| {
                    let sec = self
                        .config
                        .mrope_section
                        .filter(|s| 2 * (s[0] + s[1] + s[2]) == layer_rope.rotary_dim)
                        .unwrap_or_else(|| {
                            let half = layer_rope.rotary_dim / 2;
                            let s0 = half / 3;
                            let s1 = half / 3;
                            [s0, s1, half - s0 - s1]
                        });
                    (pos_thw, sec, mrope_interleaved)
                });
                let mixer_start_pos = if is_qsa { kv_pos } else { rope_pos };

                let (mixed_attn_in, inj_attn_opt) = attn_hc.pre_block(backend, &hidden)?;
                let inj_attn = inj_attn_opt.ok_or_else(|| {
                    InferError::Config(format!("layer {layer_idx} attn_hc missing block_inject_weight"))
                })?;
                let lst = state.layer_mut(layer_idx)?;
                let mixer_out = layer.token_mixer.forward(
                    backend,
                    &mixed_attn_in,
                    layer_rope,
                    mixer_start_pos,
                    mrope_arg,
                    lst,
                )?;
                hidden = attn_hc.combine(backend, &hidden, &mixer_out, &inj_attn)?;

                let (mixed_mlp_in, inj_mlp_opt) = mlp_hc.pre_block(backend, &hidden)?;
                let inj_mlp = inj_mlp_opt.ok_or_else(|| {
                    InferError::Config(format!("layer {layer_idx} mlp_hc missing block_inject_weight"))
                })?;
                let ffn_out = layer.channel_mixer.forward(backend, &mixed_mlp_in)?;
                hidden = mlp_hc.combine(backend, &hidden, &ffn_out, &inj_mlp)?;

                if let Some(ref mut d) = dumps {
                    d.push((
                        format!("layer.{layer_idx}"),
                        backend.download(&hidden)?.into_dtype(DType::F32)?,
                    ));
                }
                continue;
            }

            // Case 1: Standalone ChannelMixer-only layer (e.g. Nemotron-H `E` / `-` layer)
            if layer.token_mixer.is_none() && !layer.channel_mixer.is_none() {
                let iln = layer.input_layernorm.as_ref().ok_or_else(|| {
                    InferError::Config(format!("layer {layer_idx} missing input_layernorm"))
                })?;
                let normed = iln.forward(backend, &hidden)?;
                let mut ffn_out = layer.channel_mixer.forward(backend, &normed)?;
                if let (Some(ref ext), Some(toks)) = (&layer.external_lookup, token_ids) {
                    let ext_delta = ext.forward(backend, toks, state.token_history())?;
                    ffn_out = backend.add(&ffn_out, &ext_delta)?;
                }
                hidden = backend.add(&hidden, &ffn_out)?;
                if let Some(ref mut d) = dumps {
                    d.push((
                        format!("layer.{layer_idx}"),
                        backend.download(&hidden)?.into_dtype(DType::F32)?,
                    ));
                }
                continue;
            }

            // Select MLA-dedicated RoPE table when executing `TokenMixer::Mla`
            let layer_rope = if matches!(layer.token_mixer, TokenMixer::Mla(_)) {
                self.mla_rope.as_ref().unwrap_or(&self.rope)
            } else {
                &self.rope
            };
            let is_qsa = matches!(layer.token_mixer, TokenMixer::Qsa(_));
            let effective_mrope = mrope_pos_ids.or(if is_qsa {
                uniform_mrope_fallback.as_deref()
            } else {
                None
            });
            let mrope_arg = effective_mrope.map(|pos_thw| {
                let sec = self
                    .config
                    .mrope_section
                    .filter(|s| 2 * (s[0] + s[1] + s[2]) == layer_rope.rotary_dim)
                    .unwrap_or_else(|| {
                        let half = layer_rope.rotary_dim / 2;
                        let s0 = half / 3;
                        let s1 = half / 3;
                        [s0, s1, half - s0 - s1]
                    });
                (pos_thw, sec, mrope_interleaved)
            });
            // QSA requires `kv_pos` for KV/micro-block alignment (receiving `rope_pos` via `mrope_arg`);
            // GQA & MLA track KV length inside `LayerKvCache` and use `start_pos` strictly for RoPE!
            let mixer_start_pos = if is_qsa { kv_pos } else { rope_pos };

            // Case 2: TokenMixer execution (with static AclGraph pre-projection replay when eligible)
            let mut mixer_out = match (&layer.token_mixer, &layer.decode_pre_graph) {
                (TokenMixer::Gqa(attn), Some(UnifiedDecodePreGraph::FullAttn(pg)))
                    if allow_graph =>
                {
                    let kv = state.layer_mut(layer_idx)?.as_kv_mut()?;
                    pg.replay(backend, &hidden, hidden_size)?;
                    attn.forward_from_qkv(
                        backend,
                        &pg.out_q,
                        &pg.out_k,
                        &pg.out_v,
                        pg.out_gate.as_ref(),
                        layer_rope,
                        rope_pos,
                        kv,
                    )?
                }
                (TokenMixer::GatedDeltaNet(gdn), Some(UnifiedDecodePreGraph::LinearAttn(pg)))
                    if allow_graph =>
                {
                    let rec = state.layer_mut(layer_idx)?.as_recurrent_mut()?;
                    pg.replay(backend, &hidden, hidden_size)?;
                    gdn.forward_from_pre(
                        backend,
                        &pg.out_qkv,
                        &pg.out_z_silu,
                        &pg.out_beta,
                        &pg.out_g,
                        rec,
                    )?
                }
                (mixer, _) => {
                    let iln = layer.input_layernorm.as_ref().ok_or_else(|| {
                        InferError::Config(format!("layer {layer_idx} missing input_layernorm"))
                    })?;
                    let normed_in = iln.forward(backend, &hidden)?;
                    let lst = state.layer_mut(layer_idx)?;
                    mixer.forward(
                        backend,
                        &normed_in,
                        layer_rope,
                        mixer_start_pos,
                        mrope_arg,
                        lst,
                    )?
                }
            };

            // Optional Module #3 `ExternalLookup` (PLE / Engram) residual injection
            if let (Some(ref ext), Some(toks)) = (&layer.external_lookup, token_ids) {
                let ext_delta = ext.forward(backend, toks, state.token_history())?;
                mixer_out = backend.add(&mixer_out, &ext_delta)?;
            }

            // Case 2a: Standalone TokenMixer-only layer (e.g. Nemotron-H `M` / `*` layer)
            if layer.channel_mixer.is_none() {
                hidden = backend.add(&hidden, &mixer_out)?;
                if let Some(ref mut d) = dumps {
                    d.push((
                        format!("layer.{layer_idx}"),
                        backend.download(&hidden)?.into_dtype(DType::F32)?,
                    ));
                }
                continue;
            }

            // Case 2b: Paired TokenMixer + ChannelMixer layer (with static AclGraph MLP replay)
            if allow_graph {
                if let Some(ref g) = layer.decode_mlp_graph {
                    hidden = g.replay(backend, &hidden, &mixer_out, hidden_size)?;
                    continue;
                }
            }

            let post_norm = layer.post_attention_layernorm.as_ref().ok_or_else(|| {
                InferError::Config(format!(
                    "layer {layer_idx} has paired TokenMixer+ChannelMixer without post_attention_layernorm"
                ))
            })?;
            let (normed_post, residual_mid) = post_norm.forward_add(backend, &hidden, &mixer_out)?;
            let ffn_out = layer.channel_mixer.forward(backend, &normed_post)?;
            hidden = backend.add(&residual_mid, &ffn_out)?;

            if let Some(ref mut d) = dumps {
                d.push((
                    format!("layer.{layer_idx}"),
                    backend.download(&hidden)?.into_dtype(DType::F32)?,
                ));
            }
        }

        state.advance_seq_len(seq_len);
        if let Some(toks) = token_ids {
            state.record_tokens(toks);
        }
        Ok(hidden)
    }

    fn forward_hidden(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
        dumps: Option<&mut Vec<(String, HostTensor)>>,
        allow_decode_graph: bool,
    ) -> InferResult<BackendTensor> {
        let seq_len = token_ids.len();
        let ids_i64: Vec<i64> = token_ids.iter().map(|&id| id as i64).collect();
        let ids_host = HostTensor::from_i64(vec![seq_len], &ids_i64)?;
        let ids_dev = backend.upload(&ids_host)?;
        let embeds = backend.embedding(&self.embed_tokens, &ids_dev)?;
        self.forward_hidden_with_embeds_inner(
            backend,
            embeds,
            Some(token_ids),
            None,
            state,
            dumps,
            allow_decode_graph,
        )
    }
}

fn kv_max_seq_len(kv: &LayerKvCache) -> usize {
    match kv {
        LayerKvCache::Contiguous(c) => c.max_seq_len,
        LayerKvCache::Paged(p) => p.max_seq_len,
        LayerKvCache::QuantizedPaged(qp) => qp.max_seq_len,
    }
}

fn copy_owned_tensor(backend: &dyn OpBackend, src: &BackendTensor) -> InferResult<BackendTensor> {
    let dst = backend.alloc(src.shape(), src.dtype())?;
    let elems = src.num_elems();
    if elems > 0 {
        backend.copy_slice(&dst, 0, src, 0, elems)?;
    }
    Ok(dst)
}

enum NonKvLayerRollback {
    Recurrent {
        conv: BackendTensor,
        ssm: BackendTensor,
        seq_len: usize,
    },
    Mamba2 {
        conv: BackendTensor,
        ssm: BackendTensor,
        seq_len: usize,
    },
    Qsa {
        indexer: QsaIndexerSnapshot,
    },
    KvOrEmpty,
}

/// Lightweight speculative MTP rollback snapshot: copies ONLY tiny non-KV states
/// (Recurrent/Mamba2 tensors via on-HBM D2D, host `QsaIndexerSnapshot`s, and `ple_states`)
/// while truncating every KV cache in O(1) — zero full-KV D2H/H2D per decode step.
struct MtpNonKvRollback {
    layers: Vec<NonKvLayerRollback>,
    ple_states: Vec<Option<Qwen4PleState>>,
    seq_len: usize,
    rope_delta: isize,
    token_history: Vec<u32>,
}

impl MtpNonKvRollback {
    fn capture(backend: &dyn OpBackend, state: &ModelState) -> InferResult<Self> {
        let mut layers = Vec::with_capacity(state.layers.len());
        for layer in &state.layers {
            match layer {
                LayerState::Recurrent(rec) => {
                    layers.push(NonKvLayerRollback::Recurrent {
                        conv: copy_owned_tensor(backend, &rec.conv_state)?,
                        ssm: copy_owned_tensor(backend, &rec.ssm_state)?,
                        seq_len: rec.seq_len,
                    });
                }
                LayerState::Mamba2(m2) => {
                    layers.push(NonKvLayerRollback::Mamba2 {
                        conv: copy_owned_tensor(backend, &m2.conv_state)?,
                        ssm: copy_owned_tensor(backend, &m2.ssm_state)?,
                        seq_len: m2.seq_len,
                    });
                }
                LayerState::Qsa(qsa) => {
                    layers.push(NonKvLayerRollback::Qsa {
                        indexer: qsa.snapshot_indexer(),
                    });
                }
                LayerState::Kv(_) | LayerState::Empty => {
                    layers.push(NonKvLayerRollback::KvOrEmpty);
                }
            }
        }
        Ok(Self {
            layers,
            ple_states: state.ple_states.clone(),
            seq_len: state.seq_len(),
            rope_delta: state.rope_delta(),
            token_history: state.token_history().to_vec(),
        })
    }

    fn restore_and_truncate_kv(
        self,
        backend: &dyn OpBackend,
        state: &mut ModelState,
    ) -> InferResult<()> {
        if self.layers.len() != state.layers.len() {
            return Err(InferError::Runtime(format!(
                "MtpNonKvRollback layer count {} != state layers {}",
                self.layers.len(),
                state.layers.len()
            )));
        }
        let target_pos = self.seq_len;
        let mut copied_device_state = false;
        for (saved, dst) in self.layers.iter().zip(state.layers.iter_mut()) {
            match (saved, dst) {
                (
                    NonKvLayerRollback::Recurrent { conv, ssm, seq_len },
                    LayerState::Recurrent(rec),
                ) => {
                    let ce = conv.num_elems();
                    if ce > 0 {
                        backend.copy_slice(&rec.conv_state, 0, conv, 0, ce)?;
                    }
                    let se = ssm.num_elems();
                    if se > 0 {
                        backend.copy_slice(&rec.ssm_state, 0, ssm, 0, se)?;
                    }
                    rec.seq_len = *seq_len;
                    copied_device_state = true;
                }
                (
                    NonKvLayerRollback::Mamba2 { conv, ssm, seq_len },
                    LayerState::Mamba2(m2),
                ) => {
                    let ce = conv.num_elems();
                    if ce > 0 {
                        backend.copy_slice(&m2.conv_state, 0, conv, 0, ce)?;
                    }
                    let se = ssm.num_elems();
                    if se > 0 {
                        backend.copy_slice(&m2.ssm_state, 0, ssm, 0, se)?;
                    }
                    m2.seq_len = *seq_len;
                    copied_device_state = true;
                }
                (NonKvLayerRollback::Qsa { indexer }, LayerState::Qsa(qsa)) => {
                    qsa.kv.truncate(target_pos);
                    qsa.restore_indexer(indexer);
                }
                (NonKvLayerRollback::KvOrEmpty, LayerState::Kv(kv)) => {
                    kv.truncate(target_pos);
                }
                (NonKvLayerRollback::KvOrEmpty, LayerState::Empty) => {}
                _ => {
                    return Err(InferError::Runtime(
                        "MtpNonKvRollback layer kind mismatch".into(),
                    ));
                }
            }
        }
        if copied_device_state {
            // Ensure async on-HBM D2D restores finish before temporary backup buffers drop.
            backend.sync()?;
        }
        state.ple_states = self.ple_states;
        state.set_seq_len(target_pos);
        state.set_rope_delta(self.rope_delta);
        state.set_token_history(self.token_history);
        Ok(())
    }
}

/// Build `RopeTable` honoring `config.rope_scaling` (None / Linear / YaRN including `mscale` & `mscale_all_dim`).
pub(crate) fn build_rope_table(
    backend: &dyn OpBackend,
    config: &ModelConfig,
    max_seq_len: usize,
) -> InferResult<RopeTable> {
    build_rope_table_with_dims(
        backend,
        config,
        max_seq_len,
        config.head_dim,
        config.partial_rotary_factor,
    )
}

pub(crate) fn build_rope_table_with_dims(
    backend: &dyn OpBackend,
    config: &ModelConfig,
    max_seq_len: usize,
    head_dim: usize,
    partial_rotary_factor: f64,
) -> InferResult<RopeTable> {
    let scaling = match config.rope_scaling {
        ConfigRopeScaling::None | ConfigRopeScaling::Mrope { .. } => PosRopeScaling::None,
        ConfigRopeScaling::Linear { factor } => PosRopeScaling::Linear { factor },
        ConfigRopeScaling::Yarn {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            mscale,
            mscale_all_dim,
        } => PosRopeScaling::Yarn {
            factor,
            original_max_pos: original_max_position_embeddings,
            beta_fast,
            beta_slow,
            mscale: (mscale > 0.0).then_some(mscale),
            mscale_all_dim: (mscale_all_dim > 0.0).then_some(mscale_all_dim),
        },
        ConfigRopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => PosRopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_pos: original_max_position_embeddings,
        },
    };
    RopeTable::new_with_scaling(
        backend,
        max_seq_len,
        head_dim,
        config.rope_theta,
        partial_rotary_factor,
        scaling,
    )
}

fn count_possible_decode_graphs(layers: &[UnifiedLayer]) -> AclGraphStats {
    let mut stats = AclGraphStats {
        head_total: 1,
        ..Default::default()
    };
    for layer in layers {
        if layer.attn_hc.is_some() {
            continue;
        }
        if layer.input_layernorm.is_some()
            && matches!(
                layer.token_mixer,
                TokenMixer::Gqa(_) | TokenMixer::GatedDeltaNet(_)
            )
        {
            stats.pre_total += 1;
        }
        if !layer.token_mixer.is_none()
            && matches!(layer.channel_mixer, ChannelMixer::Dense(_))
            && layer.post_attention_layernorm.is_some()
        {
            stats.mlp_total += 1;
        }
    }
    stats
}

fn capture_unified_decode_graphs(
    backend: &dyn OpBackend,
    config: &ModelConfig,
    layers: &mut [UnifiedLayer],
    norm: Option<&RmsNorm>,
    final_hc_mixer: Option<&HyperConnection>,
    lm_head: &LinearWeight,
) -> InferResult<(Option<StaticDecodeHeadGraph>, AclGraphStats)> {
    let mut stats = count_possible_decode_graphs(layers);
    if !backend.supports_graph_capture() {
        eprintln!(
            "[velta] AclGraph requested but backend {} does not support graph capture; using Eager mode",
            backend.device_name()
        );
        return Ok((None, stats));
    }

    // Capture Head FIRST so WorkspaceArena warms up to lm_head peak size before freezing!
    let mut decode_head_graph = None;
    if let Some(hg) = capture_decode_head_graph(
        backend,
        norm,
        final_hc_mixer,
        lm_head,
        config.hc_count.max(1) * config.hidden_size,
        config.vocab_size,
    )? {
        decode_head_graph = Some(hg);
        stats.head_captured = 1;
    }

    for layer in layers.iter_mut() {
        if layer.attn_hc.is_some() {
            continue;
        }
        if let Some(ref iln) = layer.input_layernorm {
            match &layer.token_mixer {
                TokenMixer::Gqa(attn) => {
                    if let Some(pg) =
                        capture_layer_decode_attn_pre_graph(backend, iln, attn, config.hidden_size)?
                    {
                        layer.decode_pre_graph = Some(UnifiedDecodePreGraph::FullAttn(pg));
                        stats.pre_captured += 1;
                    }
                }
                TokenMixer::GatedDeltaNet(gdn) => {
                    if let Some(pg) =
                        capture_layer_decode_gdn_pre_graph(backend, iln, gdn, config.hidden_size)?
                    {
                        layer.decode_pre_graph = Some(UnifiedDecodePreGraph::LinearAttn(pg));
                        stats.pre_captured += 1;
                    }
                }
                _ => {}
            }
        }
        if !layer.token_mixer.is_none() {
            if let (Some(ref post_norm), ChannelMixer::Dense(ref mlp)) =
                (&layer.post_attention_layernorm, &layer.channel_mixer)
            {
                if let Some(mg) =
                    capture_layer_decode_mlp_graph(backend, post_norm, mlp, config.hidden_size)?
                {
                    layer.decode_mlp_graph = Some(mg);
                    stats.mlp_captured += 1;
                }
            }
        }
    }

    eprintln!(
        "[velta] AclGraph static decode capture ({}): {stats} (dynamic Attention/GDN/MoE stay Eager)",
        config.model_type
    );
    Ok((decode_head_graph, stats))
}

fn capture_layer_decode_attn_pre_graph(
    backend: &dyn OpBackend,
    input_norm: &RmsNorm,
    attn: &GqaAttention,
    hidden_size: usize,
) -> InferResult<Option<StaticDecodeAttnPreGraph>> {
    let dt = backend.compute_dtype();
    let q_elems = attn.num_heads * attn.head_dim;
    let kv_elems = attn.num_kv_heads * attn.head_dim;

    let in_hidden = backend.zeros(&[1, hidden_size], dt)?;
    let out_q = backend.alloc(&[1, 1, attn.num_heads, attn.head_dim], dt)?;
    let out_k = backend.alloc(&[1, 1, attn.num_kv_heads, attn.head_dim], dt)?;
    let out_v = backend.alloc(&[1, 1, attn.num_kv_heads, attn.head_dim], dt)?;
    let out_gate = if attn.attn_output_gate {
        Some(backend.alloc(&[1, q_elems], dt)?)
    } else {
        None
    };

    {
        let normed = input_norm.forward(backend, &in_hidden)?;
        let (q, k, v, gate) = attn.project_qkv_norm(backend, &normed)?;
        backend.copy_slice(&out_q, 0, &q, 0, q_elems)?;
        backend.copy_slice(&out_k, 0, &k, 0, kv_elems)?;
        backend.copy_slice(&out_v, 0, &v, 0, kv_elems)?;
        if let (Some(ref dst_g), Some(ref src_g)) = (&out_gate, &gate) {
            backend.copy_slice(dst_g, 0, src_g, 0, q_elems)?;
        }
        backend.sync()?;
    }

    let mut body = || -> InferResult<()> {
        let normed = input_norm.forward(backend, &in_hidden)?;
        let (q, k, v, gate) = attn.project_qkv_norm(backend, &normed)?;
        backend.copy_slice(&out_q, 0, &q, 0, q_elems)?;
        backend.copy_slice(&out_k, 0, &k, 0, kv_elems)?;
        backend.copy_slice(&out_v, 0, &v, 0, kv_elems)?;
        if let (Some(ref dst_g), Some(ref src_g)) = (&out_gate, &gate) {
            backend.copy_slice(dst_g, 0, src_g, 0, q_elems)?;
        }
        Ok(())
    };

    let Some(graph) = backend.capture_graph(&mut body)? else {
        backend.sync()?;
        return Ok(None);
    };
    Ok(Some(StaticDecodeAttnPreGraph {
        in_hidden,
        out_q,
        out_k,
        out_v,
        out_gate,
        graph,
    }))
}

fn capture_layer_decode_gdn_pre_graph(
    backend: &dyn OpBackend,
    input_norm: &RmsNorm,
    gdn: &GatedDeltaNet,
    hidden_size: usize,
) -> InferResult<Option<StaticDecodeGdnPreGraph>> {
    let dt = backend.compute_dtype();
    let key_dim = gdn.num_k_heads * gdn.head_k_dim;
    let value_dim = gdn.num_v_heads * gdn.head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let nv = gdn.num_v_heads;

    let in_hidden = backend.zeros(&[1, hidden_size], dt)?;
    let out_qkv = backend.alloc(&[1, conv_dim], dt)?;
    let out_z_silu = backend.alloc(&[1, value_dim], dt)?;
    let out_beta = backend.alloc(&[1, nv], dt)?;
    let out_g = backend.alloc(&[1, nv], DType::F32)?;

    {
        let normed = input_norm.forward(backend, &in_hidden)?;
        let (qkv, z_silu, beta, g) = gdn.project_pre(backend, &normed)?;
        backend.copy_slice(&out_qkv, 0, &qkv, 0, conv_dim)?;
        backend.copy_slice(&out_z_silu, 0, &z_silu, 0, value_dim)?;
        backend.copy_slice(&out_beta, 0, &beta, 0, nv)?;
        backend.copy_slice(&out_g, 0, &g, 0, nv)?;
        backend.sync()?;
    }

    let mut body = || -> InferResult<()> {
        let normed = input_norm.forward(backend, &in_hidden)?;
        let (qkv, z_silu, beta, g) = gdn.project_pre(backend, &normed)?;
        backend.copy_slice(&out_qkv, 0, &qkv, 0, conv_dim)?;
        backend.copy_slice(&out_z_silu, 0, &z_silu, 0, value_dim)?;
        backend.copy_slice(&out_beta, 0, &beta, 0, nv)?;
        backend.copy_slice(&out_g, 0, &g, 0, nv)?;
        Ok(())
    };

    let Some(graph) = backend.capture_graph(&mut body)? else {
        backend.sync()?;
        return Ok(None);
    };
    Ok(Some(StaticDecodeGdnPreGraph {
        in_hidden,
        out_qkv,
        out_z_silu,
        out_beta,
        out_g,
        graph,
    }))
}

fn capture_layer_decode_mlp_graph(
    backend: &dyn OpBackend,
    post_norm: &RmsNorm,
    mlp: &SwiGluMlp,
    hidden_size: usize,
) -> InferResult<Option<StaticDecodeMlpGraph>> {
    let dt = backend.compute_dtype();
    let in_hidden = backend.zeros(&[1, hidden_size], dt)?;
    let in_attn = backend.zeros(&[1, hidden_size], dt)?;
    let out_hidden = backend.alloc(&[1, hidden_size], dt)?;

    {
        let (normed, residual) = post_norm.forward_add(backend, &in_hidden, &in_attn)?;
        let mlp_out = mlp.forward(backend, &normed)?;
        let sum = backend.add(&residual, &mlp_out)?;
        backend.copy_slice(&out_hidden, 0, &sum, 0, hidden_size)?;
        backend.sync()?;
    }

    let mut body = || -> InferResult<()> {
        let (normed, residual) = post_norm.forward_add(backend, &in_hidden, &in_attn)?;
        let mlp_out = mlp.forward(backend, &normed)?;
        let sum = backend.add(&residual, &mlp_out)?;
        backend.copy_slice(&out_hidden, 0, &sum, 0, hidden_size)?;
        Ok(())
    };

    let Some(graph) = backend.capture_graph(&mut body)? else {
        backend.sync()?;
        return Ok(None);
    };
    Ok(Some(StaticDecodeMlpGraph {
        in_hidden,
        in_attn,
        out_hidden,
        graph,
    }))
}

fn capture_decode_head_graph(
    backend: &dyn OpBackend,
    final_norm: Option<&RmsNorm>,
    final_hc_mixer: Option<&HyperConnection>,
    lm_head: &LinearWeight,
    in_dim: usize,
    vocab_size: usize,
) -> InferResult<Option<StaticDecodeHeadGraph>> {
    let dt = backend.compute_dtype();
    let in_hidden = backend.zeros(&[1, in_dim], dt)?;
    let out_logits = backend.alloc(&[1, vocab_size], dt)?;

    let run_head = |x: &BackendTensor| -> InferResult<BackendTensor> {
        let normed = if let Some(hc) = final_hc_mixer {
            hc.final_mix(backend, x)?
        } else if let Some(n) = final_norm {
            n.forward(backend, x)?
        } else {
            return Err(InferError::Config("missing final readout for head graph".into()));
        };
        lm_head.forward(backend, &normed)
    };

    {
        let logits = run_head(&in_hidden)?;
        backend.copy_slice(&out_logits, 0, &logits, 0, vocab_size)?;
        backend.sync()?;
    }

    let mut body = || -> InferResult<()> {
        let logits = run_head(&in_hidden)?;
        backend.copy_slice(&out_logits, 0, &logits, 0, vocab_size)?;
        Ok(())
    };

    let Some(graph) = backend.capture_graph(&mut body)? else {
        backend.sync()?;
        return Ok(None);
    };
    Ok(Some(StaticDecodeHeadGraph {
        in_hidden,
        out_logits,
        graph,
    }))
}

// =========================================================================
// Shared Streaming Safetensors Loading Helpers (8 GB Host RAM Safe)
// =========================================================================

pub(crate) fn open_safetensors_checked(
    model_dir: &Path,
    opts: &LoadOptions,
) -> InferResult<SafetensorsLoader> {
    if is_encrypted_model_dir(model_dir) && opts.decryptor.is_none() {
        return Err(InferError::Weight(
            "model directory contains AEAD-encrypted weights (.velta-enc.json); pass --key-env <ENV_VAR> to decrypt in RAM"
                .into(),
        ));
    }
    let mut loader = SafetensorsLoader::open(model_dir)?;
    if let Some(ref dec) = opts.decryptor {
        loader = loader.with_decryptor(Arc::clone(dec));
    }
    Ok(loader)
}

/// Defensively disable plaintext `.velta-w4` disk caching whenever loading an encrypted model
/// (`opts.decryptor.is_some()` or `.velta-enc.json` present) so decrypted weights NEVER touch disk.
pub(crate) fn open_quant_cache_checked(
    model_dir: &Path,
    quant_cfg: &QuantConfig,
    opts: &LoadOptions,
) -> InferResult<Option<QuantCacheSession>> {
    if opts.decryptor.is_some() || is_encrypted_model_dir(model_dir) {
        return Ok(None);
    }
    QuantCacheSession::open_for_config(quant_cfg)
}

pub(crate) fn detect_model_prefix(loader: &SafetensorsLoader) -> InferResult<&'static str> {
    if loader.contains("model.embed_tokens.weight") {
        Ok("model.")
    } else if loader.contains("model.language_model.embed_tokens.weight") {
        Ok("model.language_model.")
    } else if loader.contains("language_model.model.embed_tokens.weight") {
        Ok("language_model.model.")
    } else {
        Err(InferError::Weight(
            "could not locate embed_tokens.weight under model.*, model.language_model.*, or language_model.model.*"
                .into(),
        ))
    }
}

pub(crate) fn load_embed_and_lm_head(
    loader: &mut SafetensorsLoader,
    prefix: &str,
    config: &ModelConfig,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    cache: Option<&mut QuantCacheSession>,
) -> InferResult<(BackendTensor, LinearWeight)> {
    let compute_dtype = backend.compute_dtype();
    let embed_key = format!("{prefix}embed_tokens.weight");
    let embed_host = loader
        .read_tensor_owned(&embed_key)?
        .into_dtype(compute_dtype)?;
    let embed_tokens = backend.upload_weight(&embed_host)?;

    let lm_head = if let Some(pq_lm) =
        try_load_prequant_linear(loader, "lm_head", pre_quant, backend)?
    {
        drop(embed_host);
        pq_lm
    } else if loader.contains("lm_head.weight") {
        drop(embed_host);
        let w = loader.read_tensor_owned("lm_head.weight")?;
        upload_linear_weight("lm_head.weight", &w, None, backend, quant_cfg, cache)?
    } else if config.tie_word_embeddings {
        let w_dev = upload_transposed_2d_streaming(backend, &embed_host, compute_dtype)?;
        drop(embed_host);
        LinearWeight::dense(w_dev, config.hidden_size, config.vocab_size, None)
    } else {
        return Err(InferError::Weight(
            "lm_head.weight not found and tie_word_embeddings=false".into(),
        ));
    };

    Ok((embed_tokens, lm_head))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_hyper_connection(
    loader: &mut SafetensorsLoader,
    base: &str,
    config: &ModelConfig,
    use_combine: bool,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<HyperConnection> {
    let hc_norm_host = loader.read_tensor_owned(&format!("{base}.hc_norm.weight"))?;
    let hc_norm = GroupedRmsNorm::from_host(
        backend,
        &hc_norm_host,
        config.hidden_size,
        config.rms_norm_eps,
        true,
    )?;
    let input_mix_weight_down = load_linear(
        loader,
        &format!("{base}.input_mix_weight_down"),
        backend,
        quant_cfg,
        pre_quant,
        cache.as_deref_mut(),
    )?;
    let input_mix_weight_up = load_linear(
        loader,
        &format!("{base}.input_mix_weight_up"),
        backend,
        quant_cfg,
        pre_quant,
        cache.as_deref_mut(),
    )?;
    let block_inject_weight = if use_combine {
        Some(load_linear(
            loader,
            &format!("{base}.block_inject_weight"),
            backend,
            quant_cfg,
            pre_quant,
            cache,
        )?)
    } else {
        None
    };
    Ok(HyperConnection {
        hc_count: config.hc_count,
        hidden_size: config.hidden_size,
        hc_norm,
        input_mix_weight_down,
        input_mix_weight_up,
        block_inject_weight,
    })
}

pub(crate) fn load_rms_norm(
    loader: &mut SafetensorsLoader,
    key: &str,
    backend: &dyn OpBackend,
    eps: f64,
    add_one: bool,
) -> InferResult<RmsNorm> {
    let h = loader.read_tensor_owned(key)?;
    RmsNorm::from_host(backend, &h, eps, add_one)
}

pub(crate) fn load_linear(
    loader: &mut SafetensorsLoader,
    base_name: &str,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    cache: Option<&mut QuantCacheSession>,
) -> InferResult<LinearWeight> {
    if let Some(pq_weight) = try_load_prequant_linear(loader, base_name, pre_quant, backend)? {
        return Ok(pq_weight);
    }
    let w_key = format!("{base_name}.weight");
    let b_key = format!("{base_name}.bias");
    let w = loader.read_tensor_owned(&w_key)?;
    let b = if loader.contains(&b_key) {
        Some(loader.read_tensor_owned(&b_key)?)
    } else {
        None
    };
    upload_linear_weight(&w_key, &w, b.as_ref(), backend, quant_cfg, cache)
}

pub(crate) fn load_linear_host(
    loader: &mut SafetensorsLoader,
    base_name: &str,
    compute_dtype: DType,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    cache: Option<&mut QuantCacheSession>,
) -> InferResult<HostLinearWeight> {
    if let Some(pq_host) =
        try_load_prequant_linear_host(loader, base_name, pre_quant, compute_dtype)?
    {
        return Ok(pq_host);
    }
    let w_key = format!("{base_name}.weight");
    let b_key = format!("{base_name}.bias");
    let w = loader.read_tensor_owned(&w_key)?;
    let b = if loader.contains(&b_key) {
        Some(loader.read_tensor_owned(&b_key)?)
    } else {
        None
    };
    prepare_linear_weight_host(&w_key, &w, b.as_ref(), compute_dtype, quant_cfg, cache)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_gqa_attention(
    loader: &mut SafetensorsLoader,
    attn_base: &str,
    config: &ModelConfig,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<GqaAttention> {
    let q_proj = load_linear(
        loader,
        &format!("{attn_base}.q_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache.as_deref_mut(),
    )?;
    let k_proj = load_linear(
        loader,
        &format!("{attn_base}.k_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache.as_deref_mut(),
    )?;
    let v_proj = load_linear(
        loader,
        &format!("{attn_base}.v_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache.as_deref_mut(),
    )?;
    let o_proj = load_linear(
        loader,
        &format!("{attn_base}.o_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache,
    )?;

    let q_norm_key = format!("{attn_base}.q_norm.weight");
    let q_norm = if loader.contains(&q_norm_key) {
        Some(load_rms_norm(
            loader,
            &q_norm_key,
            backend,
            config.rms_norm_eps,
            config.rms_norm_add_one,
        )?)
    } else {
        None
    };
    let k_norm_key = format!("{attn_base}.k_norm.weight");
    let k_norm = if loader.contains(&k_norm_key) {
        Some(load_rms_norm(
            loader,
            &k_norm_key,
            backend,
            config.rms_norm_eps,
            config.rms_norm_add_one,
        )?)
    } else {
        None
    };

    let attn_output_gate = q_proj.out_features() == 2 * config.num_attention_heads * config.head_dim;

    Ok(GqaAttention {
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        num_heads: config.num_attention_heads,
        num_kv_heads: config.num_key_value_heads,
        head_dim: config.head_dim,
        attn_output_gate,
        scale: 1.0 / (config.head_dim as f64).sqrt(),
    })
}

pub(crate) fn load_swiglu_mlp(
    loader: &mut SafetensorsLoader,
    mlp_base: &str,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<SwiGluMlp> {
    let gate_proj = load_linear(
        loader,
        &format!("{mlp_base}.gate_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache.as_deref_mut(),
    )?;
    let up_proj = load_linear(
        loader,
        &format!("{mlp_base}.up_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache.as_deref_mut(),
    )?;
    let down_proj = load_linear(
        loader,
        &format!("{mlp_base}.down_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache,
    )?;
    Ok(SwiGluMlp {
        gate_proj,
        up_proj,
        down_proj,
    })
}

fn has_linear_tensor(loader: &SafetensorsLoader, base: &str) -> bool {
    loader.contains(&format!("{base}.weight"))
        || loader.contains(&format!("{base}.qweight"))
        || loader.contains(&format!("{base}.weight_packed"))
        || loader.contains(&format!("{base}.blocks"))
}

/// Load a dense FFN layer: 3-matrix SwiGLU when `gate_proj` exists, or 2-matrix ReLU²
/// (`up_proj + down_proj`, Nemotron-H standard) when `gate_proj` is absent.
pub(crate) fn load_dense_mlp(
    loader: &mut SafetensorsLoader,
    mlp_base: &str,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<ChannelMixer> {
    if has_linear_tensor(loader, &format!("{mlp_base}.gate_proj")) {
        Ok(ChannelMixer::Dense(Box::new(load_swiglu_mlp(
            loader, mlp_base, backend, quant_cfg, pre_quant, cache,
        )?)))
    } else {
        let up_proj = load_linear(
            loader,
            &format!("{mlp_base}.up_proj"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        let down_proj = load_linear(
            loader,
            &format!("{mlp_base}.down_proj"),
            backend,
            quant_cfg,
            pre_quant,
            cache,
        )?;
        Ok(ChannelMixer::Relu2(Box::new(Relu2Mlp {
            up_proj,
            down_proj,
        })))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_gated_delta_net(
    loader: &mut SafetensorsLoader,
    base: &str,
    config: &ModelConfig,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<GatedDeltaNet> {
    let key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
    let value_dim = config.linear_num_value_heads * config.linear_value_head_dim;
    let conv_dim = 2 * key_dim + value_dim;

    let has_split_qkv = loader.contains(&format!("{base}.in_proj_qkv.weight"))
        || loader.contains(&format!("{base}.in_proj_qkv.qweight"))
        || loader.contains(&format!("{base}.in_proj_qkv.weight_packed"))
        || loader.contains(&format!("{base}.in_proj_qkv.blocks"));

    let (in_proj_qkv, in_proj_z) = if has_split_qkv {
        let qkv = load_linear(
            loader,
            &format!("{base}.in_proj_qkv"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        let z = load_linear(
            loader,
            &format!("{base}.in_proj_z"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        (qkv, z)
    } else if loader.contains(&format!("{base}.in_proj_qkvz.weight")) {
        let fused = loader.read_tensor_owned(&format!("{base}.in_proj_qkvz.weight"))?;
        let qkv_h = fused.slice_dim0(0, conv_dim)?;
        let z_h = fused.slice_dim0(conv_dim, value_dim)?;
        let qkv = upload_linear_weight(
            &format!("{base}.in_proj_qkv.weight"),
            &qkv_h,
            None,
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;
        let z = upload_linear_weight(
            &format!("{base}.in_proj_z.weight"),
            &z_h,
            None,
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;
        (qkv, z)
    } else {
        return Err(InferError::Weight(format!(
            "missing {base}.in_proj_qkv.weight (or fused in_proj_qkvz.weight)"
        )));
    };

    let has_split_ba = loader.contains(&format!("{base}.in_proj_b.weight"))
        || loader.contains(&format!("{base}.in_proj_b.qweight"))
        || loader.contains(&format!("{base}.in_proj_b.weight_packed"))
        || loader.contains(&format!("{base}.in_proj_b.blocks"));

    let (in_proj_b, in_proj_a) = if has_split_ba {
        let b = load_linear(
            loader,
            &format!("{base}.in_proj_b"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        let a = load_linear(
            loader,
            &format!("{base}.in_proj_a"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        (b, a)
    } else if loader.contains(&format!("{base}.in_proj_ba.weight")) {
        let fused = loader.read_tensor_owned(&format!("{base}.in_proj_ba.weight"))?;
        let nh = config.linear_num_value_heads;
        let b_h = fused.slice_dim0(0, nh)?;
        let a_h = fused.slice_dim0(nh, nh)?;
        let b = upload_linear_weight(
            &format!("{base}.in_proj_b.weight"),
            &b_h,
            None,
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;
        let a = upload_linear_weight(
            &format!("{base}.in_proj_a.weight"),
            &a_h,
            None,
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;
        (b, a)
    } else {
        return Err(InferError::Weight(format!(
            "missing {base}.in_proj_b.weight (or fused in_proj_ba.weight)"
        )));
    };

    let compute_dtype = backend.compute_dtype();
    let mut conv_w = loader
        .read_tensor_owned(&format!("{base}.conv1d.weight"))?
        .into_dtype(compute_dtype)?;
    if conv_w.shape.len() == 3 && conv_w.shape[1] == 1 {
        conv_w.shape = vec![conv_w.shape[0], conv_w.shape[2]];
    }
    let conv_w_kc = conv_w.transpose_2d()?;
    let conv1d_weight = backend.upload_weight(&conv_w_kc)?;

    let conv_bias_key = format!("{base}.conv1d.bias");
    let conv1d_bias = if loader.contains(&conv_bias_key) {
        let b = loader
            .read_tensor_owned(&conv_bias_key)?
            .into_dtype(compute_dtype)?;
        Some(backend.upload_weight(&b)?)
    } else {
        None
    };

    let a_log_key = if loader.contains(&format!("{base}.A_log")) {
        format!("{base}.A_log")
    } else {
        format!("{base}.a_log")
    };
    let a_log_host = loader.read_tensor_owned(&a_log_key)?;
    let neg_exp_a_log = GatedDeltaNet::build_neg_exp_a_log(backend, &a_log_host)?;

    let dt_bias_host = loader
        .read_tensor_owned(&format!("{base}.dt_bias"))?
        .into_dtype(DType::F32)?;
    let dt_bias = backend.upload_weight(&dt_bias_host)?;

    let norm = load_rms_norm(
        loader,
        &format!("{base}.norm.weight"),
        backend,
        config.rms_norm_eps,
        false,
    )?;
    let out_proj = load_linear(
        loader,
        &format!("{base}.out_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache,
    )?;

    Ok(GatedDeltaNet {
        in_proj_qkv,
        in_proj_z,
        in_proj_b,
        in_proj_a,
        conv1d_weight,
        conv1d_bias,
        neg_exp_a_log,
        dt_bias,
        norm,
        out_proj,
        num_k_heads: config.linear_num_key_heads,
        num_v_heads: config.linear_num_value_heads,
        head_k_dim: config.linear_key_head_dim,
        head_v_dim: config.linear_value_head_dim,
        conv_kernel_size: config.linear_conv_kernel_dim,
        output_gate_sigmoid: config.linear_output_gate_sigmoid,
    })
}

/// Mutable accumulators threaded across MoE layers during streaming weight loading.
pub(crate) struct MoeLoadAccounting {
    pub total_experts: usize,
    pub hbm_resident_experts: usize,
    pub offloaded_experts: usize,
    pub used_expert_hbm_bytes: usize,
    pub pinned_ram_bytes: usize,
    pub telemetry: Arc<OffloadTelemetry>,
}

/// Shared streaming loader for a `SparseMoe` block (reused by Qwen3-MoE, Qwen4-MoE, Nemotron-H).
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_sparse_moe(
    loader: &mut SafetensorsLoader,
    mlp_base: &str,
    config: &ModelConfig,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>,
    layer_cum_budget: usize,
    sync_offload: bool,
    acct: &mut MoeLoadAccounting,
) -> InferResult<SparseMoe> {
    let compute_dtype = backend.compute_dtype();
    let router = load_linear(
        loader,
        &format!("{mlp_base}.gate"),
        backend,
        quant_cfg,
        pre_quant,
        cache.as_deref_mut(),
    )?;
    let bias_key = format!("{mlp_base}.gate.e_score_correction_bias");
    let router_bias = if loader.contains(&bias_key) {
        Some(loader.read_tensor_owned(&bias_key)?.to_f32_vec()?)
    } else {
        None
    };

    let mut experts = Vec::with_capacity(config.num_experts);
    let fused_gu_key = format!("{mlp_base}.experts.gate_up_proj");
    let fused_dn_key = format!("{mlp_base}.experts.down_proj");
    if loader.contains(&fused_gu_key)
        && loader.contains(&fused_dn_key)
        && !has_linear_tensor(loader, &format!("{mlp_base}.experts.0.gate_proj"))
    {
        // Official 3D fused experts (`gate_up_proj [E, 2*I, H]`, `down_proj [E, H, I]`, BF16/FP16/F32)
        let gu_all = loader.read_tensor_owned(&fused_gu_key)?;
        let dn_all = loader.read_tensor_owned(&fused_dn_key)?;
        if gu_all.shape.len() != 3 || dn_all.shape.len() != 3 {
            return Err(InferError::Shape(format!(
                "fused experts require 3D tensors, got gate_up_proj={:?}, down_proj={:?}",
                gu_all.shape, dn_all.shape
            )));
        }
        let (gu_e, gu_rows, gu_cols) = (gu_all.shape[0], gu_all.shape[1], gu_all.shape[2]);
        let (dn_e, dn_rows, dn_cols) = (dn_all.shape[0], dn_all.shape[1], dn_all.shape[2]);
        let inter = gu_rows / 2;
        if gu_e != config.num_experts
            || dn_e != config.num_experts
            || !gu_rows.is_multiple_of(2)
            || inter == 0
            || dn_cols != inter
            || gu_cols != dn_rows
        {
            return Err(InferError::Shape(format!(
                "fused experts shape mismatch: gate_up_proj={:?}, down_proj={:?}, num_experts={}",
                gu_all.shape, dn_all.shape, config.num_experts
            )));
        }
        for e in 0..config.num_experts {
            let gu_e_host = gu_all.slice_dim0(e, 1)?;
            let gu_2d = HostTensor::from_raw(vec![gu_rows, gu_cols], gu_e_host.dtype, gu_e_host.data)?;
            let gate_2d = gu_2d.slice_dim0(0, inter)?;
            let up_2d = gu_2d.slice_dim0(inter, inter)?;
            let dn_e_host = dn_all.slice_dim0(e, 1)?;
            let down_2d = HostTensor::from_raw(vec![dn_rows, dn_cols], dn_e_host.dtype, dn_e_host.data)?;
            let gate_h = prepare_linear_weight_host(
                &format!("{mlp_base}.experts.{e}.gate_proj.weight"),
                &gate_2d,
                None,
                compute_dtype,
                quant_cfg,
                cache.as_deref_mut(),
            )?
            .normalize_for_backend(backend)?;
            let up_h = prepare_linear_weight_host(
                &format!("{mlp_base}.experts.{e}.up_proj.weight"),
                &up_2d,
                None,
                compute_dtype,
                quant_cfg,
                cache.as_deref_mut(),
            )?
            .normalize_for_backend(backend)?;
            let down_h = prepare_linear_weight_host(
                &format!("{mlp_base}.experts.{e}.down_proj.weight"),
                &down_2d,
                None,
                compute_dtype,
                quant_cfg,
                cache.as_deref_mut(),
            )?
            .normalize_for_backend(backend)?;
            let exp_bytes = gate_h
                .aligned_byte_len()
                .saturating_add(up_h.aligned_byte_len())
                .saturating_add(down_h.aligned_byte_len());
            acct.total_experts += 1;
            if acct.used_expert_hbm_bytes.saturating_add(exp_bytes) <= layer_cum_budget {
                let mlp = SwiGluMlp {
                    gate_proj: gate_h.upload_to_hbm(backend)?,
                    up_proj: up_h.upload_to_hbm(backend)?,
                    down_proj: down_h.upload_to_hbm(backend)?,
                };
                acct.used_expert_hbm_bytes = acct.used_expert_hbm_bytes.saturating_add(exp_bytes);
                acct.hbm_resident_experts += 1;
                experts.push(ExpertPlacement::Resident(mlp));
            } else {
                let pinned = pack_expert_to_pinned(backend, gate_h, up_h, down_h)?;
                acct.pinned_ram_bytes = acct.pinned_ram_bytes.saturating_add(pinned.total_bytes());
                acct.offloaded_experts += 1;
                experts.push(ExpertPlacement::Offloaded(Box::new(pinned)));
            }
        }
    } else {
    for e in 0..config.num_experts {
        let ep = format!("{mlp_base}.experts.{e}.");
        let has_gate = has_linear_tensor(loader, &format!("{ep}gate_proj"));
        if has_gate {
            let gate_h = load_linear_host(
                loader,
                &format!("{ep}gate_proj"),
                compute_dtype,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?
            .normalize_for_backend(backend)?;
            let up_h = load_linear_host(
                loader,
                &format!("{ep}up_proj"),
                compute_dtype,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?
            .normalize_for_backend(backend)?;
            let down_h = load_linear_host(
                loader,
                &format!("{ep}down_proj"),
                compute_dtype,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?
            .normalize_for_backend(backend)?;

            let exp_bytes = gate_h
                .aligned_byte_len()
                .saturating_add(up_h.aligned_byte_len())
                .saturating_add(down_h.aligned_byte_len());
            acct.total_experts += 1;

            if acct.used_expert_hbm_bytes.saturating_add(exp_bytes) <= layer_cum_budget {
                let mlp = SwiGluMlp {
                    gate_proj: gate_h.upload_to_hbm(backend)?,
                    up_proj: up_h.upload_to_hbm(backend)?,
                    down_proj: down_h.upload_to_hbm(backend)?,
                };
                acct.used_expert_hbm_bytes = acct.used_expert_hbm_bytes.saturating_add(exp_bytes);
                acct.hbm_resident_experts += 1;
                experts.push(ExpertPlacement::Resident(mlp));
            } else {
                let pinned = pack_expert_to_pinned(backend, gate_h, up_h, down_h)?;
                acct.pinned_ram_bytes = acct.pinned_ram_bytes.saturating_add(pinned.total_bytes());
                acct.offloaded_experts += 1;
                experts.push(ExpertPlacement::Offloaded(Box::new(pinned)));
            }
        } else {
            // 2-matrix ReLU² MoE expert (`up_proj + down_proj`, Nemotron-H HF standard)
            let up_h = load_linear_host(
                loader,
                &format!("{ep}up_proj"),
                compute_dtype,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?
            .normalize_for_backend(backend)?;
            let down_h = load_linear_host(
                loader,
                &format!("{ep}down_proj"),
                compute_dtype,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?
            .normalize_for_backend(backend)?;
            let exp_bytes = up_h
                .aligned_byte_len()
                .saturating_add(down_h.aligned_byte_len());
            acct.total_experts += 1;
            acct.used_expert_hbm_bytes = acct.used_expert_hbm_bytes.saturating_add(exp_bytes);
            acct.hbm_resident_experts += 1;
            experts.push(ExpertPlacement::ResidentRelu2(Relu2Mlp {
                up_proj: up_h.upload_to_hbm(backend)?,
                down_proj: down_h.upload_to_hbm(backend)?,
            }));
        }
    }
    }

    // Support both singular `shared_expert` (Qwen/DeepSeek) and plural `shared_experts` (Nemotron-H),
    // and both 3-matrix SwiGLU and 2-matrix ReLU² shared experts.
    let shared_base = [
        format!("{mlp_base}.shared_expert"),
        format!("{mlp_base}.shared_experts"),
    ]
    .into_iter()
    .find(|sb| {
        has_linear_tensor(loader, &format!("{sb}.gate_proj"))
            || has_linear_tensor(loader, &format!("{sb}.up_proj"))
    });
    let (shared_expert, shared_expert_relu2) = match shared_base {
        Some(sb) if has_linear_tensor(loader, &format!("{sb}.gate_proj")) => (
            Some(Box::new(load_swiglu_mlp(
                loader,
                &sb,
                backend,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?)),
            None,
        ),
        Some(sb) => {
            let up_proj = load_linear(
                loader,
                &format!("{sb}.up_proj"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?;
            let down_proj = load_linear(
                loader,
                &format!("{sb}.down_proj"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_deref_mut(),
            )?;
            (None, Some(Box::new(Relu2Mlp { up_proj, down_proj })))
        }
        None => (None, None),
    };

    let sgb = format!("{mlp_base}.shared_expert_gate");
    let shared_expert_gate = if loader.contains(&format!("{sgb}.weight")) {
        Some(load_linear(
            loader,
            &sgb,
            backend,
            quant_cfg,
            pre_quant,
            cache,
        )?)
    } else {
        None
    };

    Ok(SparseMoe {
        router,
        experts,
        shared_expert,
        shared_expert_relu2,
        shared_expert_gate,
        router_bias,
        top_k: config.num_experts_per_tok,
        norm_topk_prob: config.norm_topk_prob,
        sync_offload,
        telemetry: Arc::clone(&acct.telemetry),
    })
}

/// Upfront estimate of HBM bytes occupied by all non-expert tensors (embeddings, lm_head, norms,
/// attention projections, routers, shared experts, and dense layers) from safetensors metadata alone.
pub(crate) fn estimate_non_expert_hbm_bytes(
    loader: &SafetensorsLoader,
    config: &ModelConfig,
    prefix: &str,
    compute_dtype_bytes: usize,
    pre_quant: Option<&PreQuantFormat>,
    native_fp8: bool,
    native_mxfp4: bool,
) -> usize {
    let mut total = 0usize;
    let is_sym_gptq = matches!(pre_quant, Some(PreQuantFormat::Gptq { sym: true, .. }));
    let is_mxfp4 = matches!(pre_quant, Some(PreQuantFormat::Mxfp4 { .. }));

    for name in loader.tensor_names() {
        if name.contains(".mlp.experts.")
            || name.contains(".mixer.experts.")
            || name.contains(".ple.")
            || name.starts_with("mtp.")
            || name.ends_with(".weight_shape")
        {
            continue;
        }
        let Some(info) = loader.tensor_info(name) else {
            continue;
        };
        let bytes = if name.ends_with(".g_idx")
            || (name.ends_with(".scales") && is_mxfp4 && !native_mxfp4)
        {
            0
        } else if name.ends_with(".blocks") {
            if native_mxfp4 {
                align_up_256(info.byte_len)
            } else {
                let elems = if info.dtype == DType::F4E2M1 {
                    info.shape.iter().product()
                } else {
                    info.byte_len.saturating_mul(2)
                };
                align_up_256(elems.saturating_mul(compute_dtype_bytes))
            }
        } else if name.ends_with(".qweight") || name.ends_with(".weight_packed") {
            if is_mxfp4 && !native_mxfp4 {
                align_up_256(
                    info.byte_len
                        .saturating_mul(2)
                        .saturating_mul(compute_dtype_bytes),
                )
            } else {
                align_up_256(info.byte_len)
            }
        } else if name.ends_with(".weight_scale_inv") {
            if native_fp8 {
                align_up_256(info.shape.iter().product::<usize>().saturating_mul(4))
            } else {
                0
            }
        } else if info.dtype == DType::F8E4M3FN && native_fp8 {
            align_up_256(info.byte_len)
        } else if name.ends_with(".qzeros") {
            if is_sym_gptq {
                0
            } else {
                align_up_256(
                    info.shape
                        .iter()
                        .product::<usize>()
                        .saturating_mul(8)
                        .saturating_mul(compute_dtype_bytes),
                )
            }
        } else {
            align_up_256(
                info.shape
                    .iter()
                    .product::<usize>()
                    .saturating_mul(compute_dtype_bytes),
            )
        };
        total = total.saturating_add(bytes);
    }
    if config.tie_word_embeddings
        && !loader.contains("lm_head.weight")
        && !loader.contains("lm_head.qweight")
    {
        if let Some(info) = loader
            .tensor_info(&format!("{prefix}embed_tokens.weight"))
            .or_else(|| loader.tensor_info("backbone.embeddings.weight"))
        {
            total = total.saturating_add(align_up_256(
                info.shape
                    .iter()
                    .product::<usize>()
                    .saturating_mul(compute_dtype_bytes),
            ));
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{cosine_similarity, max_abs_err};
    use crate::primitives::MlaAttention;

    fn det_host(shape: Vec<usize>, seed: u64, scale: f32) -> HostTensor {
        let n: usize = shape.iter().product();
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
            vals.push(((u as f32) * 2.0 - 1.0) * scale);
        }
        HostTensor::from_f32(shape, &vals, DType::F32).unwrap()
    }

    fn ones_norm(b: &dyn OpBackend, dim: usize) -> RmsNorm {
        let w = HostTensor::from_f32(vec![dim], &vec![1.0f32; dim], DType::F32).unwrap();
        RmsNorm::from_host(b, &w, 1e-6, false).unwrap()
    }

    fn dense_lin(b: &dyn OpBackend, k: usize, n: usize, seed: u64) -> LinearWeight {
        LinearWeight::dense(
            b.upload_weight(&det_host(vec![k, n], seed, 0.25)).unwrap(),
            k,
            n,
            None,
        )
    }

    /// Regression test for P0-2 & P1-3:
    /// 1) `UnifiedModel` with `TokenMixer::Mla` where `qk_rope_head_dim (4) != config.head_dim (16)`
    ///    builds a dedicated `mla_rope` (`rotary_dim == 4`) and produces bit-exact prefill == decode!
    /// 2) A standalone `ChannelMixer`-only layer (`TokenMixer::None`) does NOT get counted in
    ///    `mlp_total` for unreachable paired decode MLP graphs!
    #[test]
    fn unified_model_mla_dedicated_rope_and_standalone_channel_graph_count() {
        let b = CpuMockBackend::new(DType::F32);
        let (vocab, hidden, inter, num_heads) = (32, 16, 24, 4);
        let (q_lora, kv_lora, d_nope, d_rope, d_v) = (8, 8, 4, 4, 6);
        let d_qk = d_nope + d_rope;

        // Deliberately set `config.head_dim = 16` != `qk_rope_head_dim = 4`!
        let cfg = ModelConfig::from_json_str(&format!(
            r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {num_heads},
            "num_key_value_heads": {num_heads},
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0
        }}"#
        ))
        .unwrap();

        let mla_layer = UnifiedLayer {
            input_layernorm: Some(ones_norm(&b, hidden)),
            attn_hc: None,
            qwen4_ple: None,
            token_mixer: TokenMixer::Mla(Box::new(MlaAttention {
                q_a_proj: Some(dense_lin(&b, hidden, q_lora, 10)),
                q_a_layernorm: Some(ones_norm(&b, q_lora)),
                q_b_proj: dense_lin(&b, q_lora, num_heads * d_qk, 11),
                kv_a_proj_with_mqa: dense_lin(&b, hidden, kv_lora + d_rope, 12),
                kv_a_layernorm: ones_norm(&b, kv_lora),
                kv_b_proj: dense_lin(&b, kv_lora, num_heads * (d_nope + d_v), 13),
                o_proj: dense_lin(&b, num_heads * d_v, hidden, 14),
                num_heads,
                kv_lora_rank: kv_lora,
                qk_nope_head_dim: d_nope,
                qk_rope_head_dim: d_rope,
                v_head_dim: d_v,
                scale: 1.0 / (d_qk as f64).sqrt(),
            })),
            external_lookup: None,
            post_attention_layernorm: Some(ones_norm(&b, hidden)),
            mlp_hc: None,
            channel_mixer: ChannelMixer::Dense(Box::new(SwiGluMlp {
                gate_proj: dense_lin(&b, hidden, inter, 15),
                up_proj: dense_lin(&b, hidden, inter, 16),
                down_proj: dense_lin(&b, inter, hidden, 17),
            })),
            decode_pre_graph: None,
            decode_mlp_graph: None,
        };

        // Standalone ChannelMixer-only layer (even if post_attention_layernorm is Some, must NOT count for paired MLP graph!)
        let standalone_mlp_layer = UnifiedLayer {
            input_layernorm: Some(ones_norm(&b, hidden)),
            attn_hc: None,
            qwen4_ple: None,
            token_mixer: TokenMixer::None,
            external_lookup: None,
            post_attention_layernorm: Some(ones_norm(&b, hidden)),
            mlp_hc: None,
            channel_mixer: ChannelMixer::Dense(Box::new(SwiGluMlp {
                gate_proj: dense_lin(&b, hidden, inter, 25),
                up_proj: dense_lin(&b, hidden, inter, 26),
                down_proj: dense_lin(&b, inter, hidden, 27),
            })),
            decode_pre_graph: None,
            decode_mlp_graph: None,
        };

        let embed = b
            .upload_weight(&det_host(vec![vocab, hidden], 1, 0.3))
            .unwrap();
        let lm_head = dense_lin(&b, hidden, vocab, 2);

        let model = UnifiedModel::assemble(
            cfg,
            embed,
            vec![mla_layer, standalone_mlp_layer],
            ones_norm(&b, hidden),
            lm_head,
            None,
            None,
            &b,
            64,
            &LoadOptions::default(),
        )
        .unwrap();

        // Dedicated MLA RoPE table matches `qk_rope_head_dim = 4` while main `rope.rotary_dim == 16`!
        assert_eq!(model.rope.rotary_dim, 16);
        assert_eq!(model.mla_rope.as_ref().unwrap().rotary_dim, 4);
        // Only layer 0 has paired TokenMixer + Dense MLP; layer 1 is standalone (`TokenMixer::None`)!
        assert_eq!(model.graph_stats.mlp_total, 1);

        let seq = [2u32, 5, 9, 13, 4, 7];
        let mut st_full = model.new_state(&b, 64).unwrap();
        let l_full = b
            .download(&model.prefill(&b, &seq, &mut st_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let mut st_inc = model.new_state(&b, 64).unwrap();
        let _ = model.prefill(&b, &seq[..3], &mut st_inc).unwrap();
        let mut last = None;
        for &tok in &seq[3..] {
            last = Some(model.decode_step(&b, tok, &mut st_inc).unwrap());
        }
        let l_inc = b.download(&last.unwrap()).unwrap().to_f32_vec().unwrap();

        assert!(cosine_similarity(&l_full, &l_inc) > 0.999999);
        assert!(max_abs_err(&l_full, &l_inc) < 1e-5);
    }
}
