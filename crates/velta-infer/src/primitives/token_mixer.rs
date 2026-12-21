use std::sync::atomic::{AtomicBool, Ordering};

use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::tensor::{DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::norm::RmsNorm;
use crate::primitives::pos_emb::RopeTable;
use crate::state::{LayerKvCache, LayerState, Mamba2State, QsaState, RecurrentState};

/// 3D multimodal `MRoPE` slice parameters: `(pos_ids_thw, mrope_section, interleaved)`.
pub type MropeSlice<'a> = (&'a [[usize; 3]], [usize; 3], bool);

/// Grouped-Query Attention (GQA) token mixer supporting:
/// - Optional per-head QK-Norm (Qwen3 & Qwen3.5 full-attention layers)
/// - Optional sigmoid output gate fused into `q_proj` (`2 * num_heads * head_dim`, Qwen3.5)
/// - Full and partial RoPE
/// - BNSD KV-cache prefill (`aclnnPromptFlashAttentionV3`) and decode (`aclnnIncreFlashAttentionV4`)
/// - Split static-pre (`project_qkv_norm`) / dynamic-core (`forward_from_qkv`) for `AclGraph` capture
#[derive(Clone)]
pub struct GqaAttention {
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub q_norm: Option<RmsNorm>,
    pub k_norm: Option<RmsNorm>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
    pub scale: f64,
}

impl GqaAttention {
    /// Static front half: `q/k/v_proj` -> optional gate split -> optional `q_norm` / `k_norm`.
    /// Returns `(q_normed [1, S, H, D], k_normed [1, S, Hkv, D], v_bsnd [1, S, Hkv, D], gate_opt [S, H*D])`.
    pub fn project_qkv_norm(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
    ) -> InferResult<(
        BackendTensor,
        BackendTensor,
        BackendTensor,
        Option<BackendTensor>,
    )> {
        let seq_len = x.shape()[0];
        let q_raw = self.q_proj.forward(backend, x)?;
        let k_raw = self.k_proj.forward(backend, x)?;
        let v_raw = self.v_proj.forward(backend, x)?;

        let (q_bsnd, gate_opt) = if self.attn_output_gate {
            let (q_split, gate_split) = backend.split_interleaved_halves(
                &q_raw,
                seq_len * self.num_heads,
                self.head_dim,
            )?;
            let q4 = backend.reshape(&q_split, &[1, seq_len, self.num_heads, self.head_dim])?;
            let g2 = backend.reshape(&gate_split, &[seq_len, self.num_heads * self.head_dim])?;
            (q4, Some(g2))
        } else {
            let q4 = backend.reshape(&q_raw, &[1, seq_len, self.num_heads, self.head_dim])?;
            (q4, None)
        };

        let k_bsnd = backend.reshape(&k_raw, &[1, seq_len, self.num_kv_heads, self.head_dim])?;
        let v_bsnd = backend.reshape(&v_raw, &[1, seq_len, self.num_kv_heads, self.head_dim])?;

        let q_normed = match &self.q_norm {
            Some(norm) => norm.forward(backend, &q_bsnd)?,
            None => q_bsnd,
        };
        let k_normed = match &self.k_norm {
            Some(norm) => norm.forward(backend, &k_bsnd)?,
            None => k_bsnd,
        };

        Ok((q_normed, k_normed, v_bsnd, gate_opt))
    }

    /// Dynamic back half: RoPE -> KV cache append (Contiguous BNSD or Paged BSND) -> FlashAttention -> optional gate -> `o_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_qkv(
        &self,
        backend: &dyn OpBackend,
        q_normed: &BackendTensor,
        k_normed: &BackendTensor,
        v_bsnd: &BackendTensor,
        gate_opt: Option<&BackendTensor>,
        rope: &RopeTable,
        start_pos: usize,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<BackendTensor> {
        self.forward_from_qkv_with_mrope(
            backend,
            q_normed,
            k_normed,
            v_bsnd,
            gate_opt,
            rope,
            start_pos,
            None,
            kv_cache,
        )
    }

    /// Dynamic attention core: RoPE -> KV cache append (Contiguous/Paged/QuantizedPaged) -> FlashAttention.
    /// Returns `attn_bsnd [1, seq_len, num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_core_from_qkv_with_mrope(
        &self,
        backend: &dyn OpBackend,
        q_normed: &BackendTensor,
        k_normed: &BackendTensor,
        v_bsnd: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        mrope: Option<MropeSlice<'_>>,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<BackendTensor> {
        let seq_len = q_normed.shape().get(1).copied().ok_or_else(|| {
            InferError::Shape(format!(
                "GqaAttention expected 4D q_normed [1, S, H, D], got {:?}",
                q_normed.shape()
            ))
        })?;
        let (cos, sin) = match mrope {
            Some((pos_thw, section, interleaved)) => {
                rope.slice_mrope_with_layout(backend, pos_thw, section, interleaved)?
            }
            None => rope.slice(backend, start_pos, seq_len)?,
        };
        let q_rot = backend.rope(q_normed, &cos, &sin)?;
        let k_rot = backend.rope(k_normed, &cos, &sin)?;

        match kv_cache {
            LayerKvCache::Contiguous(kv) => {
                let q_bnsd = backend.transpose_bsnd_to_bnsd(&q_rot)?;
                let k_bnsd = backend.transpose_bsnd_to_bnsd(&k_rot)?;
                let v_bnsd = backend.transpose_bsnd_to_bnsd(v_bsnd)?;
                let total_kv_len = kv.append(backend, &k_bnsd, &v_bnsd)?;

                let attn_bnsd = if seq_len == 1 && total_kv_len > 1 {
                    backend.gqa_attention_decode(
                        &q_bnsd,
                        &kv.k,
                        &kv.v,
                        self.num_heads,
                        self.num_kv_heads,
                        total_kv_len,
                        self.scale,
                    )?
                } else if total_kv_len == seq_len {
                    backend.gqa_attention_prefill(
                        &q_bnsd,
                        &k_bnsd,
                        &v_bnsd,
                        self.num_heads,
                        self.num_kv_heads,
                        self.scale,
                    )?
                } else {
                    let (k_all, v_all) = kv.slice_valid_prefix(backend)?;
                    backend.gqa_attention_prefill(
                        &q_bnsd,
                        &k_all,
                        &v_all,
                        self.num_heads,
                        self.num_kv_heads,
                        self.scale,
                    )?
                };
                backend.transpose_bnsd_to_bsnd(&attn_bnsd)
            }
            LayerKvCache::Paged(pkv) => {
                let total_kv_len = pkv.append_bsnd(backend, &k_rot, v_bsnd)?;
                if seq_len == 1 && total_kv_len > 1 {
                    backend.gqa_attention_decode_paged(
                        &q_rot,
                        &pkv.k_pool,
                        &pkv.v_pool,
                        &pkv.block_table,
                        pkv.block_size,
                        self.num_heads,
                        self.num_kv_heads,
                        total_kv_len,
                        self.scale,
                    )
                } else if total_kv_len == seq_len {
                    let q_bnsd = backend.transpose_bsnd_to_bnsd(&q_rot)?;
                    let k_bnsd = backend.transpose_bsnd_to_bnsd(&k_rot)?;
                    let v_bnsd = backend.transpose_bsnd_to_bnsd(v_bsnd)?;
                    let attn_bnsd = backend.gqa_attention_prefill(
                        &q_bnsd,
                        &k_bnsd,
                        &v_bnsd,
                        self.num_heads,
                        self.num_kv_heads,
                        self.scale,
                    )?;
                    backend.transpose_bnsd_to_bsnd(&attn_bnsd)
                } else {
                    let q_bnsd = backend.transpose_bsnd_to_bnsd(&q_rot)?;
                    let (k_all, v_all) = pkv.slice_valid_prefix_bnsd(backend)?;
                    let attn_bnsd = backend.gqa_attention_prefill(
                        &q_bnsd,
                        &k_all,
                        &v_all,
                        self.num_heads,
                        self.num_kv_heads,
                        self.scale,
                    )?;
                    backend.transpose_bnsd_to_bsnd(&attn_bnsd)
                }
            }
            LayerKvCache::QuantizedPaged(qpkv) => {
                let total_kv_len = qpkv.append_bsnd(backend, &k_rot, v_bsnd)?;
                let q_bnsd = backend.transpose_bsnd_to_bnsd(&q_rot)?;
                let attn_bnsd = if total_kv_len == seq_len {
                    let k_bnsd = backend.transpose_bsnd_to_bnsd(&k_rot)?;
                    let v_bnsd = backend.transpose_bsnd_to_bnsd(v_bsnd)?;
                    backend.gqa_attention_prefill(
                        &q_bnsd,
                        &k_bnsd,
                        &v_bnsd,
                        self.num_heads,
                        self.num_kv_heads,
                        self.scale,
                    )?
                } else {
                    let (k_all, v_all) = qpkv.dequantize_valid_bnsd(backend)?;
                    if seq_len == 1 {
                        backend.gqa_attention_decode(
                            &q_bnsd,
                            &k_all,
                            &v_all,
                            self.num_heads,
                            self.num_kv_heads,
                            total_kv_len,
                            self.scale,
                        )?
                    } else {
                        backend.gqa_attention_prefill(
                            &q_bnsd,
                            &k_all,
                            &v_all,
                            self.num_heads,
                            self.num_kv_heads,
                            self.scale,
                        )?
                    }
                };
                backend.transpose_bnsd_to_bsnd(&attn_bnsd)
            }
        }
    }

    /// Static post-attention projection (capturable into `AclGraph` for `S=1` decode):
    /// `reshape([S, H*D]) -> optional sigmoid(gate) * attn_flat -> o_proj`.
    pub fn project_post(
        &self,
        backend: &dyn OpBackend,
        attn_bsnd: &BackendTensor,
        gate_opt: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let seq_len = attn_bsnd.shape().get(1).copied().ok_or_else(|| {
            InferError::Shape(format!(
                "GqaAttention::project_post expected 4D attn_bsnd [1, S, H, D], got {:?}",
                attn_bsnd.shape()
            ))
        })?;
        let mut attn_flat =
            backend.reshape(attn_bsnd, &[seq_len, self.num_heads * self.head_dim])?;

        if let Some(gate) = gate_opt {
            let sig = backend.sigmoid(gate)?;
            attn_flat = backend.mul(&attn_flat, &sig)?;
        }

        self.o_proj.forward(backend, &attn_flat)
    }

    /// Dynamic back half with optional 3D multimodal `MRoPE` position IDs (`([t, h, w], mrope_section, interleaved)`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_qkv_with_mrope(
        &self,
        backend: &dyn OpBackend,
        q_normed: &BackendTensor,
        k_normed: &BackendTensor,
        v_bsnd: &BackendTensor,
        gate_opt: Option<&BackendTensor>,
        rope: &RopeTable,
        start_pos: usize,
        mrope: Option<MropeSlice<'_>>,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<BackendTensor> {
        let attn_bsnd = self.forward_core_from_qkv_with_mrope(
            backend, q_normed, k_normed, v_bsnd, rope, start_pos, mrope, kv_cache,
        )?;
        self.project_post(backend, &attn_bsnd, gate_opt)
    }

    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<BackendTensor> {
        self.forward_with_mrope(backend, x, rope, start_pos, None, kv_cache)
    }

    pub fn forward_with_mrope(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        mrope: Option<MropeSlice<'_>>,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<BackendTensor> {
        let (q_normed, k_normed, v_bsnd, gate_opt) = self.project_qkv_norm(backend, x)?;
        self.forward_from_qkv_with_mrope(
            backend,
            &q_normed,
            &k_normed,
            &v_bsnd,
            gate_opt.as_ref(),
            rope,
            start_pos,
            mrope,
            kv_cache,
        )
    }
}

/// Gated DeltaNet linear-attention token mixer (Qwen3.5 hybrid architecture).
///
/// Uses CANN 9.2.1 canonical layouts end-to-end:
/// - `conv1d_weight [K, C]` and `conv_state [1, K-1, C]`
/// - `q/k [T, Nk, Dk]`, `v [T, Nv, Dv]` (`Nv % Nk == 0`, native group broadcast — zero repeat copy)
/// - `beta [T, Nv]` in compute dtype (`BF16`/`F32`), `g [T, Nv]` in `F32`
/// - `ssm_state [1, Nv, Dv, Dk]` in `F32`
/// - Split static-pre (`project_pre`: 10 ops capturable into `AclGraph`) / dynamic-core (`forward_from_pre`)
#[derive(Clone)]
pub struct GatedDeltaNet {
    pub in_proj_qkv: LinearWeight,
    pub in_proj_z: LinearWeight,
    pub in_proj_b: LinearWeight,
    pub in_proj_a: LinearWeight,
    /// Depthwise conv1d weight `[kernel_size, conv_dim]` in compute dtype (CANN 9.2.1 canonical).
    pub conv1d_weight: BackendTensor,
    /// Optional depthwise conv1d bias `[conv_dim]`.
    pub conv1d_bias: Option<BackendTensor>,
    /// Precomputed `-exp(A_log)` of shape `[num_v_heads]` in `F32`.
    pub neg_exp_a_log: BackendTensor,
    /// `dt_bias` of shape `[num_v_heads]` in `F32`.
    pub dt_bias: BackendTensor,
    /// Per-head RMSNorm over `head_v_dim`.
    pub norm: RmsNorm,
    pub out_proj: LinearWeight,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel_size: usize,
    /// Output gate activation: `false` = SiLU (Qwen3.5 default), `true` = Sigmoid (Qwen4 `output_gate_type="sigmoid"`).
    pub output_gate_sigmoid: bool,
}

impl GatedDeltaNet {
    /// Precompute `-exp(A_log)` in `F32` on host before uploading to device.
    pub fn build_neg_exp_a_log(
        backend: &dyn OpBackend,
        a_log_host: &HostTensor,
    ) -> InferResult<BackendTensor> {
        let vals: Vec<f32> = a_log_host
            .to_f32_vec()?
            .into_iter()
            .map(|v| -(v.exp()))
            .collect();
        let host = HostTensor::from_f32(a_log_host.shape.clone(), &vals, DType::F32)?;
        backend.upload_weight(&host)
    }

    /// Static front half (all 10 state-independent ops, capturable into 1 `AclGraph` for `S=1` decode):
    /// `in_proj_qkv`, `in_proj_z -> silu|sigmoid`, `in_proj_b -> sigmoid`, `in_proj_a -> cast(F32) -> add(dt_bias) -> softplus -> mul(-exp(A_log))`.
    /// Returns `(qkv [S, C], z_act [S, Vdim], beta [S, Nv], g [S, Nv] F32)`.
    pub fn project_pre(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
    ) -> InferResult<(BackendTensor, BackendTensor, BackendTensor, BackendTensor)> {
        let qkv = self.in_proj_qkv.forward(backend, x)?;
        let z = self.in_proj_z.forward(backend, x)?;
        let z_act = if self.output_gate_sigmoid {
            backend.sigmoid(&z)?
        } else {
            backend.silu(&z)?
        };
        let b_raw = self.in_proj_b.forward(backend, x)?;
        let beta = backend.sigmoid(&b_raw)?;
        let a_raw = self.in_proj_a.forward(backend, x)?;
        let a_f32 = backend.cast(&a_raw, DType::F32)?;
        let a_dt = backend.add(&a_f32, &self.dt_bias)?;
        let sp = backend.softplus(&a_dt, 1.0, 20.0)?;
        let g = backend.mul(&sp, &self.neg_exp_a_log)?;
        Ok((qkv, z_act, beta, g))
    }

    /// Dynamic recurrent core: CausalConv1d -> split QKV -> L2-norm -> GatedDeltaRule.
    /// Advances `state.seq_len += seq_len` and returns `o [seq_len, Nv, Dv]`.
    pub fn forward_core_from_pre(
        &self,
        backend: &dyn OpBackend,
        qkv: &BackendTensor,
        beta: &BackendTensor,
        g: &BackendTensor,
        state: &mut RecurrentState,
    ) -> InferResult<BackendTensor> {
        if !self.num_v_heads.is_multiple_of(self.num_k_heads) {
            return Err(InferError::Config(format!(
                "linear_num_value_heads ({}) not divisible by linear_num_key_heads ({})",
                self.num_v_heads, self.num_k_heads
            )));
        }
        let seq_len = qkv.shape().first().copied().ok_or_else(|| {
            InferError::Shape(format!(
                "GatedDeltaNet expected 2D qkv [S, C], got {:?}",
                qkv.shape()
            ))
        })?;
        let key_dim = self.num_k_heads * self.head_k_dim;
        let value_dim = self.num_v_heads * self.head_v_dim;

        let conv_out = if seq_len == 1 {
            backend.causal_conv1d_update(
                qkv,
                &self.conv1d_weight,
                self.conv1d_bias.as_ref(),
                &state.conv_state,
            )?
        } else {
            backend.causal_conv1d_prefill(
                qkv,
                &self.conv1d_weight,
                self.conv1d_bias.as_ref(),
                &state.conv_state,
            )?
        };

        let (q_flat, k_flat, v_flat) =
            backend.split_qkv_columns(&conv_out, seq_len, key_dim, value_dim)?;

        let q_kheads = backend.reshape(&q_flat, &[seq_len, self.num_k_heads, self.head_k_dim])?;
        let k_kheads = backend.reshape(&k_flat, &[seq_len, self.num_k_heads, self.head_k_dim])?;
        let v_vheads = backend.reshape(&v_flat, &[seq_len, self.num_v_heads, self.head_v_dim])?;

        let q_normed = backend.l2_norm_last_dim(&q_kheads, 1e-6)?;
        let k_normed = backend.l2_norm_last_dim(&k_kheads, 1e-6)?;

        let scale = 1.0f32 / (self.head_k_dim as f32).sqrt();
        let o = if seq_len == 1 {
            backend.gated_delta_rule_decode(
                &q_normed,
                &k_normed,
                &v_vheads,
                g,
                beta,
                &state.ssm_state,
                scale,
            )?
        } else {
            backend.gated_delta_rule_prefill(
                &q_normed,
                &k_normed,
                &v_vheads,
                g,
                beta,
                &state.ssm_state,
                scale,
            )?
        };
        state.seq_len += seq_len;
        Ok(o)
    }

    /// Static post-core projection (capturable into `AclGraph` for `S=1` decode):
    /// `norm(o) -> reshape([seq_len, value_dim]) -> mul(z_silu) -> out_proj`.
    pub fn project_post(
        &self,
        backend: &dyn OpBackend,
        o: &BackendTensor,
        z_silu: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let seq_len = o.shape().first().copied().ok_or_else(|| {
            InferError::Shape(format!(
                "GatedDeltaNet::project_post expected 3D o [S, Nv, Dv], got {:?}",
                o.shape()
            ))
        })?;
        let value_dim = self.num_v_heads * self.head_v_dim;
        let o_norm = self.norm.forward(backend, o)?;
        let o_flat = backend.reshape(&o_norm, &[seq_len, value_dim])?;
        let gated = backend.mul(&o_flat, z_silu)?;
        self.out_proj.forward(backend, &gated)
    }

    /// Dynamic recurrent back half: CausalConv1d -> split QKV -> L2-norm -> GatedDeltaRule -> gated RMSNorm -> `out_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_pre(
        &self,
        backend: &dyn OpBackend,
        qkv: &BackendTensor,
        z_silu: &BackendTensor,
        beta: &BackendTensor,
        g: &BackendTensor,
        state: &mut RecurrentState,
    ) -> InferResult<BackendTensor> {
        let o = self.forward_core_from_pre(backend, qkv, beta, g, state)?;
        self.project_post(backend, &o, z_silu)
    }

    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        state: &mut RecurrentState,
    ) -> InferResult<BackendTensor> {
        let (qkv, z_silu, beta, g) = self.project_pre(backend, x)?;
        self.forward_from_pre(backend, &qkv, &z_silu, &beta, &g, state)
    }
}

/// Official Qwen4 QSA block-compression indexer (`Qwen4MoeTextQSAIndexer`, ref `modeling_qwen4_moe.py:1111-1380`):
/// - `index_qk_proj`: `[H -> (n_heads + kv_heads) * head_dim]` (Qwen4: `n_heads=4, kv_heads=1, head_dim=128`)
/// - `q_layernorm` / `k_layernorm`: `Qwen4MoeTextRMSNorm` (`add_one_offset = true`)
/// - Compresses raw `k` in groups of `compress_ratio` (4) via mean-pool -> `k_layernorm` -> group-start partial RoPE
/// - Scores causal complete groups via `sum_h relu(dot(q_h, k_comp)) / sqrt(head_dim)`, selects top `budget / compress_ratio`
///   groups + incomplete tail (`include_tail = true`).
#[derive(Clone)]
pub struct Qwen4QsaIndexer {
    pub index_qk_proj: LinearWeight,
    pub q_layernorm: RmsNorm,
    pub k_layernorm: RmsNorm,
    pub n_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub compress_ratio: usize,
    pub budget: usize,
}

/// Qwen4 Sparse Attention (`QsaSparseAttention`): supports BOTH official Qwen4 `Qwen4QsaIndexer`
/// (`qwen4_indexer = Some(...)`) AND legacy micro-block key-summary scoring (`qwen4_indexer = None`).
/// Strictly causal with exact prefill == decode parity.
#[derive(Clone)]
pub struct QsaSparseAttention {
    pub attn: GqaAttention,
    /// Optional legacy lightweight indexer projection (`[hidden_size, index_dim]`).
    pub indexer_proj: Option<LinearWeight>,
    /// Optional official Qwen4 QSA block-compression indexer (`self_attn.indexer.*`).
    pub qwen4_indexer: Option<Qwen4QsaIndexer>,
    pub micro_block_size: usize,
    pub max_selected_blocks: usize,
    pub local_window_blocks: usize,
}

impl QsaSparseAttention {
    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        state: &mut QsaState,
    ) -> InferResult<BackendTensor> {
        self.forward_with_mrope(backend, x, rope, start_pos, None, state)
    }

    pub fn forward_with_mrope(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        mrope: Option<MropeSlice<'_>>,
        state: &mut QsaState,
    ) -> InferResult<BackendTensor> {
        self.forward_with_rope_pos(backend, x, rope, start_pos, start_pos, mrope, state)
    }

    /// Static front half (capturable into `AclGraph` for `S=1` decode):
    /// `attn.project_qkv_norm(x)` + optional `qwen4_indexer.index_qk_proj(x)`.
    /// Returns `(q_normed [1, S, H, D], k_normed [1, S, Hkv, D], v_bsnd [1, S, Hkv, D], gate_opt, idx_qk_opt)`.
    #[allow(clippy::type_complexity)]
    pub fn project_pre(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
    ) -> InferResult<(
        BackendTensor,
        BackendTensor,
        BackendTensor,
        Option<BackendTensor>,
        Option<BackendTensor>,
    )> {
        let (q_normed, k_normed, v_bsnd, gate_opt) = self.attn.project_qkv_norm(backend, x)?;
        let idx_qk_opt = match &self.qwen4_indexer {
            Some(idx) => Some(idx.index_qk_proj.forward(backend, x)?),
            None => None,
        };
        Ok((q_normed, k_normed, v_bsnd, gate_opt, idx_qk_opt))
    }

    /// Dynamic QSA attention core: RoPE -> KV cache append -> Qwen4 indexed or legacy sparse attention.
    /// Returns `attn_bsnd [1, seq_len, num_heads, head_dim]`.
    ///
    /// When `qwen4_indexer` is `Some` and `idx_qk_opt` is `Some`, uses `idx_qk_opt` directly
    /// without re-running `index_qk_proj` or requiring `x_opt`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_core_from_pre(
        &self,
        backend: &dyn OpBackend,
        x_opt: Option<&BackendTensor>,
        q_normed: &BackendTensor,
        k_normed: &BackendTensor,
        v_bsnd: &BackendTensor,
        idx_qk_opt: Option<&BackendTensor>,
        rope: &RopeTable,
        kv_start_pos: usize,
        rope_start_pos: usize,
        mrope: Option<MropeSlice<'_>>,
        state: &mut QsaState,
    ) -> InferResult<BackendTensor> {
        let start_pos = kv_start_pos;
        let seq_len = q_normed.shape().get(1).copied().ok_or_else(|| {
            InferError::Shape(format!(
                "QsaSparseAttention::forward_core_from_pre expected 4D q_normed [1, S, H, D], got {:?}",
                q_normed.shape()
            ))
        })?;
        let mb = self.micro_block_size.max(1);
        let local_win = self.local_window_blocks.max(1);

        let (cos, sin) = match mrope {
            Some((pos_thw, section, interleaved)) => {
                rope.slice_mrope_with_layout(backend, pos_thw, section, interleaved)?
            }
            None => rope.slice(backend, rope_start_pos, seq_len)?,
        };
        let q_rot = backend.rope(q_normed, &cos, &sin)?;
        let k_rot = backend.rope(k_normed, &cos, &sin)?;

        // Append K/V into QSA backing cache and strictly validate alignment with `start_pos`.
        let total_kv_len = match &mut state.kv {
            LayerKvCache::Contiguous(kv) => {
                let k_bnsd = backend.transpose_bsnd_to_bnsd(&k_rot)?;
                let v_bnsd = backend.transpose_bsnd_to_bnsd(v_bsnd)?;
                kv.append(backend, &k_bnsd, &v_bnsd)?
            }
            LayerKvCache::Paged(pkv) => pkv.append_bsnd(backend, &k_rot, v_bsnd)?,
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.append_bsnd(backend, &k_rot, v_bsnd)?,
        };
        if start_pos + seq_len != total_kv_len {
            return Err(InferError::Shape(format!(
                "QsaSparseAttention start_pos ({start_pos}) + seq_len ({seq_len}) != total_kv_len ({total_kv_len})"
            )));
        }

        // Official Qwen4 QSA block-compression indexer path (`Qwen4MoeTextQSAIndexer`).
        if let Some(ref q4_idx) = self.qwen4_indexer {
            let owned_idx_qk;
            let idx_qk = match idx_qk_opt {
                Some(t) => t,
                None => {
                    let x = x_opt.ok_or_else(|| {
                        InferError::Runtime(
                            "QsaSparseAttention::forward_core_from_pre requires idx_qk_opt or x_opt when qwen4_indexer is enabled"
                                .into(),
                        )
                    })?;
                    owned_idx_qk = q4_idx.index_qk_proj.forward(backend, x)?;
                    &owned_idx_qk
                }
            };
            return self.forward_qwen4_indexed_attn(
                backend,
                idx_qk,
                q4_idx,
                &q_rot,
                &cos,
                &sin,
                start_pos,
                seq_len,
                total_kv_len,
                state,
            );
        }

        // Compute per-token index summaries (`[S, idx_dim]`) and update `state.indexer_keys`
        // strictly incrementally so prefill and step-by-step decode produce bit-identical keys.
        let (q_idx_rows, k_idx_rows, idx_dim) = if let Some(ref proj) = self.indexer_proj {
            let x = x_opt.ok_or_else(|| {
                InferError::Runtime(
                    "QsaSparseAttention::forward_core_from_pre requires x_opt when legacy indexer_proj is enabled"
                        .into(),
                )
            })?;
            let projected = backend.download(&proj.forward(backend, x)?)?.to_f32_vec()?;
            let d = proj.out_features();
            (projected.clone(), projected, d)
        } else {
            let d = self.attn.head_dim;
            let q_vals = backend.download(&q_rot)?.to_f32_vec()?;
            let k_vals = backend.download(&k_rot)?.to_f32_vec()?;
            let mut q_mean = vec![0.0f32; seq_len * d];
            let mut k_mean = vec![0.0f32; seq_len * d];
            let inv_h = 1.0f64 / (self.attn.num_heads as f64);
            let inv_kv = 1.0f64 / (self.attn.num_kv_heads as f64);
            for t in 0..seq_len {
                for dim in 0..d {
                    let mut qs = 0.0f64;
                    for h in 0..self.attn.num_heads {
                        qs += q_vals[(t * self.attn.num_heads + h) * d + dim] as f64;
                    }
                    q_mean[t * d + dim] = (qs * inv_h) as f32;

                    let mut ks = 0.0f64;
                    for h in 0..self.attn.num_kv_heads {
                        ks += k_vals[(t * self.attn.num_kv_heads + h) * d + dim] as f64;
                    }
                    k_mean[t * d + dim] = (ks * inv_kv) as f32;
                }
            }
            (q_mean, k_mean, d)
        };

        for t in 0..seq_len {
            let abs_pos = start_pos + t;
            let blk = abs_pos / mb;
            let in_blk = abs_pos % mb;
            let k_tok = &k_idx_rows[t * idx_dim..(t + 1) * idx_dim];
            if blk == state.indexer_keys.len() {
                state.indexer_keys.push(k_tok.to_vec());
            } else if blk < state.indexer_keys.len() {
                let dst = &mut state.indexer_keys[blk];
                let prev_cnt = in_blk as f64;
                let new_cnt = (in_blk + 1) as f64;
                for (slot, &val) in dst.iter_mut().zip(k_tok.iter()) {
                    *slot = (((*slot as f64) * prev_cnt + (val as f64)) / new_cnt) as f32;
                }
            }
        }

        let total_blocks = total_kv_len.div_ceil(mb);
        let dense_threshold = self.max_selected_blocks.saturating_add(local_win).saturating_add(1);

        let attn_bsnd = if total_blocks <= dense_threshold {
            // All blocks fit inside sink + local window + top-K -> exact dense GQA attention.
            let (k_all, v_all) = state.kv.slice_valid_prefix_bnsd(backend)?;
            let q_bnsd = backend.transpose_bsnd_to_bnsd(&q_rot)?;
            let out_bnsd = if seq_len == 1 {
                backend.gqa_attention_decode(
                    &q_bnsd,
                    &k_all,
                    &v_all,
                    self.attn.num_heads,
                    self.attn.num_kv_heads,
                    total_kv_len,
                    self.attn.scale,
                )?
            } else {
                backend.gqa_attention_prefill(
                    &q_bnsd,
                    &k_all,
                    &v_all,
                    self.attn.num_heads,
                    self.attn.num_kv_heads,
                    self.attn.scale,
                )?
            };
            backend.transpose_bnsd_to_bsnd(&out_bnsd)?
        } else if seq_len <= 8 {
            // Single-token Decode & small MTP verification batches (`seq_len <= 8`):
            // exact per-token top-K sparse micro-block selection so speculative draft
            // verification past `dense_threshold` is 100% draft-invariant & bit-exact to `S = 1`.
            let (k_all_bnsd, v_all_bnsd) = state.kv.slice_valid_prefix_bnsd(backend)?;
            let n_h = self.attn.num_heads;
            let n_kv = self.attn.num_kv_heads;
            let d = self.attn.head_dim;
            let dt = q_rot.dtype();
            let q_bnsd_all = backend.transpose_bsnd_to_bnsd(&q_rot)?;
            let out_bsnd = if seq_len > 1 {
                Some(backend.alloc(&[1, seq_len, n_h, d], dt)?)
            } else {
                None
            };
            let mut single_out: Option<BackendTensor> = None;

            for t in 0..seq_len {
                let q_pos = start_pos + t;
                let q_blk = q_pos / mb;
                let win_start_blk = q_blk.saturating_sub(local_win - 1);
                let q_sum = &q_idx_rows[t * idx_dim..(t + 1) * idx_dim];

                let mut selected_blocks: Vec<usize> = Vec::new();
                if win_start_blk > 0 {
                    selected_blocks.push(0);
                }
                if win_start_blk > 1 && self.max_selected_blocks > 0 {
                    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(win_start_blk - 1);
                    for blk in 1..win_start_blk {
                        let key_sum = &state.indexer_keys[blk];
                        let dot: f64 = q_sum
                            .iter()
                            .zip(key_sum.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum();
                        scored.push((blk, dot));
                    }
                    scored.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    for &(blk, _) in scored.iter().take(self.max_selected_blocks) {
                        selected_blocks.push(blk);
                    }
                }
                for blk in win_start_blk..=q_blk {
                    selected_blocks.push(blk);
                }
                selected_blocks.sort_unstable();
                selected_blocks.dedup();

                let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(selected_blocks.len());
                let mut sel_len = 0usize;
                for blk in selected_blocks {
                    let s0 = blk * mb;
                    if s0 > q_pos {
                        continue;
                    }
                    let s1 = ((blk + 1) * mb).min(q_pos + 1);
                    let len = s1 - s0;
                    ranges.push((s0, len));
                    sel_len += len;
                }

                let k_sel = backend.alloc(&[1, n_kv, sel_len, d], dt)?;
                let v_sel = backend.alloc(&[1, n_kv, sel_len, d], dt)?;
                for h in 0..n_kv {
                    let mut dst_tok = 0usize;
                    for &(src_tok, len) in &ranges {
                        let src_off = (h * total_kv_len + src_tok) * d;
                        let dst_off = (h * sel_len + dst_tok) * d;
                        backend.copy_slice(&k_sel, dst_off, &k_all_bnsd, src_off, len * d)?;
                        backend.copy_slice(&v_sel, dst_off, &v_all_bnsd, src_off, len * d)?;
                        dst_tok += len;
                    }
                }

                let q_step = if seq_len == 1 {
                    q_bnsd_all.clone()
                } else {
                    let q_one = backend.alloc(&[1, n_h, 1, d], dt)?;
                    for h in 0..n_h {
                        backend.copy_slice(&q_one, h * d, &q_bnsd_all, (h * seq_len + t) * d, d)?;
                    }
                    q_one
                };

                let o_bnsd = backend.gqa_attention_decode(
                    &q_step,
                    &k_sel,
                    &v_sel,
                    n_h,
                    n_kv,
                    sel_len,
                    self.attn.scale,
                )?;
                if let Some(ref dst) = out_bsnd {
                    let o_bsnd = backend.transpose_bnsd_to_bsnd(&o_bnsd)?;
                    backend.copy_slice(dst, t * n_h * d, &o_bsnd, 0, n_h * d)?;
                } else {
                    single_out = Some(backend.transpose_bnsd_to_bsnd(&o_bnsd)?);
                }
            }
            out_bsnd.unwrap_or_else(|| single_out.expect("seq_len >= 1"))
        } else {
            // Multi-token sparse prefill: chunk queries by `chunk_tokens = 64.max(mb)`, take the
            // union of sink + top-K historical blocks + local window for each chunk, and dispatch
            // ONE batched `gqa_attention_prefill` kernel per chunk (`rightDownCausal` is exact
            // because the chunk's own `[c_start..c_end)` sits contiguously at the tail of `k_sel`).
            let (k_all_bnsd, v_all_bnsd) = state.kv.slice_valid_prefix_bnsd(backend)?;
            let n_h = self.attn.num_heads;
            let n_kv = self.attn.num_kv_heads;
            let d = self.attn.head_dim;
            let dt = q_rot.dtype();
            let q_bnsd_full = backend.transpose_bsnd_to_bnsd(&q_rot)?;
            let out_bsnd = backend.alloc(&[1, seq_len, n_h, d], dt)?;
            let chunk_tokens = 64usize.max(mb);

            let mut local_start = 0usize;
            while local_start < seq_len {
                let local_end = (local_start + chunk_tokens).min(seq_len);
                let c_len = local_end - local_start;
                let g_start = start_pos + local_start;
                let g_end = start_pos + local_end;
                let first_blk = g_start / mb;
                let last_blk = (g_end - 1) / mb;
                let win_start_blk = first_blk.saturating_sub(local_win - 1);

                let mut selected_blocks: Vec<usize> = Vec::new();
                if win_start_blk > 0 {
                    selected_blocks.push(0);
                }
                if win_start_blk > 1 && self.max_selected_blocks > 0 {
                    // Take union of each query token's top-K historical blocks in this chunk.
                    for t in local_start..local_end {
                        let q_sum = &q_idx_rows[t * idx_dim..(t + 1) * idx_dim];
                        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(win_start_blk - 1);
                        for blk in 1..win_start_blk {
                            let key_sum = &state.indexer_keys[blk];
                            let dot: f64 = q_sum
                                .iter()
                                .zip(key_sum.iter())
                                .map(|(&a, &b)| (a as f64) * (b as f64))
                                .sum();
                            scored.push((blk, dot));
                        }
                        scored.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.0.cmp(&b.0))
                        });
                        for &(blk, _) in scored.iter().take(self.max_selected_blocks) {
                            selected_blocks.push(blk);
                        }
                    }
                }
                for blk in win_start_blk..=last_blk {
                    selected_blocks.push(blk);
                }
                selected_blocks.sort_unstable();
                selected_blocks.dedup();

                let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(selected_blocks.len());
                let mut sel_len = 0usize;
                for blk in selected_blocks {
                    let s0 = blk * mb;
                    if s0 >= g_end {
                        continue;
                    }
                    let s1 = ((blk + 1) * mb).min(g_end);
                    let len = s1 - s0;
                    ranges.push((s0, len));
                    sel_len += len;
                }

                let k_sel = backend.alloc(&[1, n_kv, sel_len, d], dt)?;
                let v_sel = backend.alloc(&[1, n_kv, sel_len, d], dt)?;
                for h in 0..n_kv {
                    let mut dst_tok = 0usize;
                    for &(src_tok, len) in &ranges {
                        let src_off = (h * total_kv_len + src_tok) * d;
                        let dst_off = (h * sel_len + dst_tok) * d;
                        backend.copy_slice(&k_sel, dst_off, &k_all_bnsd, src_off, len * d)?;
                        backend.copy_slice(&v_sel, dst_off, &v_all_bnsd, src_off, len * d)?;
                        dst_tok += len;
                    }
                }

                let q_chunk = if c_len == seq_len {
                    q_bnsd_full.clone()
                } else {
                    let qc = backend.alloc(&[1, n_h, c_len, d], dt)?;
                    for h in 0..n_h {
                        let src_off = (h * seq_len + local_start) * d;
                        let dst_off = h * c_len * d;
                        backend.copy_slice(&qc, dst_off, &q_bnsd_full, src_off, c_len * d)?;
                    }
                    qc
                };

                let o_bnsd = backend.gqa_attention_prefill(
                    &q_chunk,
                    &k_sel,
                    &v_sel,
                    n_h,
                    n_kv,
                    self.attn.scale,
                )?;
                let o_bsnd = backend.transpose_bnsd_to_bsnd(&o_bnsd)?;
                backend.copy_slice(&out_bsnd, local_start * n_h * d, &o_bsnd, 0, c_len * n_h * d)?;
                local_start = local_end;
            }
            out_bsnd
        };

        Ok(attn_bsnd)
    }

    /// Static post-attention projection (delegates to [`GqaAttention::project_post`]).
    pub fn project_post(
        &self,
        backend: &dyn OpBackend,
        attn_bsnd: &BackendTensor,
        gate_opt: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        self.attn.project_post(backend, attn_bsnd, gate_opt)
    }

    /// Execute QSA attention with separate KV sequence start (`kv_start_pos`, matching
    /// `state.seq_len()` prior to append) and RoPE position start (`rope_start_pos`, used
    /// by `Qwen4MtpDraftHead` where MTP KV starts at 0 while RoPE tracks global sequence pos).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_rope_pos(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        kv_start_pos: usize,
        rope_start_pos: usize,
        mrope: Option<MropeSlice<'_>>,
        state: &mut QsaState,
    ) -> InferResult<BackendTensor> {
        let (q_normed, k_normed, v_bsnd, gate_opt, idx_qk_opt) = self.project_pre(backend, x)?;
        let attn_bsnd = self.forward_core_from_pre(
            backend,
            Some(x),
            &q_normed,
            &k_normed,
            &v_bsnd,
            idx_qk_opt.as_ref(),
            rope,
            kv_start_pos,
            rope_start_pos,
            mrope,
            state,
        )?;
        self.project_post(backend, &attn_bsnd, gate_opt.as_ref())
    }

    /// Official Qwen4 QSA indexer execution (`Qwen4MoeTextQSAIndexer` + `Qwen4MoeTextIndexerSelector`):
    /// incrementally maintains `state.qwen4_compressed_k` & `state.qwen4_tail_k`, takes the fast
    /// dense GQA FlashAttention path when all causal groups fit inside `budget`, and executes exact
    /// per-query `sum_h relu(dot(q_h, k_comp)) / sqrt(idx_d)` top-group + incomplete-tail selection
    /// once `total_kv_len / compress_ratio > budget / compress_ratio`.
    #[allow(clippy::too_many_arguments)]
    fn forward_qwen4_indexed_attn(
        &self,
        backend: &dyn OpBackend,
        idx_qk: &BackendTensor,
        idx: &Qwen4QsaIndexer,
        q_rot: &BackendTensor,
        cos: &BackendTensor,
        sin: &BackendTensor,
        start_pos: usize,
        seq_len: usize,
        total_kv_len: usize,
        state: &mut QsaState,
    ) -> InferResult<BackendTensor> {
        let ratio = idx.compress_ratio.max(1);
        let idx_d = idx.head_dim;
        let q_idx_dim = idx.n_heads * idx_d;
        let k_idx_dim = idx.kv_heads * idx_d;
        if idx.kv_heads != 1 {
            return Err(InferError::Config(format!(
                "Qwen4QsaIndexer currently expects kv_heads == 1, got {}",
                idx.kv_heads
            )));
        }

        let qk_row_dim = q_idx_dim + k_idx_dim;
        if idx_qk.shape() != [seq_len, qk_row_dim] {
            return Err(InferError::Shape(format!(
                "Qwen4QsaIndexer index_qk_proj output {:?} != [{seq_len}, {qk_row_dim}]",
                idx_qk.shape()
            )));
        }

        let dt = q_rot.dtype();
        // Download `idx_qk` once to update incremental `k` compression groups without `2 * seq_len`
        // per-row device copies; only upload `q_raw` if sparse selection is actually triggered.
        let qk_vals = backend.download(idx_qk)?.to_f32_vec()?;
        let cos_vals = backend.download(cos)?.to_f32_vec()?;
        let sin_vals = backend.download(sin)?.to_f32_vec()?;
        let rotary_dim = *cos.shape().last().unwrap_or(&0);
        if rotary_dim > idx_d || !rotary_dim.is_multiple_of(2) {
            return Err(InferError::Shape(format!(
                "Qwen4QsaIndexer rotary_dim ({rotary_dim}) incompatible with idx head_dim ({idx_d})"
            )));
        }
        if cos_vals.len() < seq_len * rotary_dim || sin_vals.len() < seq_len * rotary_dim {
            return Err(InferError::Shape(format!(
                "Qwen4QsaIndexer RoPE cos/sin len ({}, {}) < seq_len({seq_len}) * rotary_dim({rotary_dim})",
                cos_vals.len(),
                sin_vals.len()
            )));
        }
        // Cache `k_layernorm.weight` once on host inside `QsaState` to avoid per-token D2H downloads.
        if state.qwen4_k_norm_w.as_ref().is_none_or(|w| w.len() != idx_d) {
            let w = backend.download(&idx.k_layernorm.weight)?.to_f32_vec()?;
            if w.len() != idx_d {
                return Err(InferError::Shape(format!(
                    "Qwen4QsaIndexer k_layernorm weight len {} != head_dim ({idx_d})",
                    w.len()
                )));
            }
            state.qwen4_k_norm_w = Some(w);
        }
        let k_norm_w = state.qwen4_k_norm_w.as_deref().expect("k_norm_w cached");
        let k_norm_eps = idx.k_layernorm.eps;

        for t in 0..seq_len {
            let k_off = t * qk_row_dim + q_idx_dim;
            let k_tok = qk_vals[k_off..k_off + idx_d].to_vec();
            if state.qwen4_tail_k.is_empty() {
                state.qwen4_tail_cos0 =
                    Some(cos_vals[t * rotary_dim..(t + 1) * rotary_dim].to_vec());
                state.qwen4_tail_sin0 =
                    Some(sin_vals[t * rotary_dim..(t + 1) * rotary_dim].to_vec());
            }
            state.qwen4_tail_k.push(k_tok);

            if state.qwen4_tail_k.len() == ratio {
                // 1. Mean-pool raw `k` across the `ratio` tokens in f64.
                let inv_r = 1.0f64 / (ratio as f64);
                let mut k_mean = vec![0.0f64; idx_d];
                for vec_k in &state.qwen4_tail_k {
                    for (dst, &val) in k_mean.iter_mut().zip(vec_k.iter()) {
                        *dst += (val as f64) * inv_r;
                    }
                }
                // 2. Apply `k_layernorm` (RMSNorm with `1+w` already folded into `k_norm_w`).
                let mean_sq = k_mean.iter().map(|&v| v * v).sum::<f64>() / (idx_d as f64);
                let rsqrt = 1.0f64 / (mean_sq + k_norm_eps).sqrt();
                let mut k_normed = vec![0.0f32; idx_d];
                for d in 0..idx_d {
                    k_normed[d] = (k_mean[d] * rsqrt * (k_norm_w[d] as f64)) as f32;
                }
                // 3. Apply group-start partial half-rotation RoPE (`cos_groups[:, :, 0]`, `sin_groups[:, :, 0]`).
                let cos0 = state.qwen4_tail_cos0.as_deref().unwrap_or(&[]);
                let sin0 = state.qwen4_tail_sin0.as_deref().unwrap_or(&[]);
                if cos0.len() < rotary_dim || sin0.len() < rotary_dim {
                    return Err(InferError::Shape(format!(
                        "Qwen4QsaIndexer group-start RoPE cos0/sin0 len ({}, {}) < rotary_dim ({rotary_dim})",
                        cos0.len(),
                        sin0.len()
                    )));
                }
                let half = rotary_dim / 2;
                let mut k_comp = k_normed.clone();
                for i in 0..half {
                    let x1 = k_normed[i] as f64;
                    let x2 = k_normed[i + half] as f64;
                    k_comp[i] = (x1 * (cos0[i] as f64) + (-x2) * (sin0[i] as f64)) as f32;
                    k_comp[i + half] =
                        (x2 * (cos0[i + half] as f64) + x1 * (sin0[i + half] as f64)) as f32;
                }
                state.qwen4_compressed_k.push(k_comp);
                state.qwen4_tail_k.clear();
                state.qwen4_tail_cos0 = None;
                state.qwen4_tail_sin0 = None;
            }
        }

        let complete_groups_total = total_kv_len / ratio;
        let group_budget = idx.budget / ratio;

        // Fast dense path when all complete groups fit inside the token budget (`total_kv_len < budget + ratio`).
        if complete_groups_total <= group_budget {
            if seq_len == 1 {
                if let LayerKvCache::Paged(ref pkv) = state.kv {
                    return backend.gqa_attention_decode_paged(
                        q_rot,
                        &pkv.k_pool,
                        &pkv.v_pool,
                        &pkv.block_table,
                        pkv.block_size,
                        self.attn.num_heads,
                        self.attn.num_kv_heads,
                        total_kv_len,
                        self.attn.scale,
                    );
                }
            }
            let (k_all, v_all) = state.kv.slice_valid_prefix_bnsd(backend)?;
            let q_bnsd = backend.transpose_bsnd_to_bnsd(q_rot)?;
            let out_bnsd = if seq_len == 1 {
                backend.gqa_attention_decode(
                    &q_bnsd,
                    &k_all,
                    &v_all,
                    self.attn.num_heads,
                    self.attn.num_kv_heads,
                    total_kv_len,
                    self.attn.scale,
                )?
            } else {
                backend.gqa_attention_prefill(
                    &q_bnsd,
                    &k_all,
                    &v_all,
                    self.attn.num_heads,
                    self.attn.num_kv_heads,
                    self.attn.scale,
                )?
            };
            return backend.transpose_bnsd_to_bsnd(&out_bnsd);
        }

        // Sparse path: upload `q_raw` in 1 transfer -> `q_layernorm` + partial RoPE.
        static QSA_SPARSE_LOGGED: AtomicBool = AtomicBool::new(false);
        if !QSA_SPARSE_LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[velta] QSA sparse selection activated (kv_len={total_kv_len}, budget={}, compressed_groups={}/{})",
                idx.budget,
                group_budget,
                state.qwen4_compressed_k.len()
            );
        }
        let mut q_raw_flat = Vec::with_capacity(seq_len * q_idx_dim);
        for t in 0..seq_len {
            let base = t * qk_row_dim;
            q_raw_flat.extend_from_slice(&qk_vals[base..base + q_idx_dim]);
        }
        let q_raw = backend.upload(&HostTensor::from_f32(
            vec![1, seq_len, idx.n_heads, idx_d],
            &q_raw_flat,
            dt,
        )?)?;
        let q_norm = idx.q_layernorm.forward(backend, &q_raw)?;
        let q_idx_rot = backend.rope(&q_norm, cos, sin)?;

        let num_comp = state.qwen4_compressed_k.len();
        let n_h = self.attn.num_heads;
        let n_kv = self.attn.num_kv_heads;
        let d = self.attn.head_dim;
        let q_tok_2d = backend.reshape(q_rot, &[seq_len, n_h * d])?;
        let inv_sqrt_idx_d = 1.0f64 / (idx_d as f64).sqrt();
        let cmp_score = |a: &(usize, f64), b: &(usize, f64)| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        };

        // Incrementally sync `qwen4_comp_k_dev` (`[num_comp, idx_d]`) on device only when
        // on-NPU `linear_nt` scoring will run (`budget >= 64`).
        let comp_k_dev = if idx.budget >= 64 {
            state.sync_qwen4_comp_k_dev(backend, idx_d, dt)?
        } else {
            None
        };

        // Branch A (`seq_len <= 16` or tiny-budget tests `budget < 64`):
        // Covers `S=1` decode, MTP verify, and `S=14` golden-diff.
        // Uses ONE on-NPU `linear_nt` over incrementally cached `qwen4_comp_k_dev` when
        // `budget >= 64 && max_complete > group_budget`, keeping exact CPU `f64` fallback
        // strictly for tiny-budget unit tests (`budget < 64`).
        if seq_len <= 16 || idx.budget < 64 {
            let max_complete = ((start_pos + seq_len) / ratio).min(num_comp);
            let device_scores: Option<Vec<f32>> =
                if idx.budget >= 64 && max_complete > group_budget {
                    let comp_k_ref = comp_k_dev.as_ref().ok_or_else(|| {
                        InferError::Runtime(
                            "QsaSparseAttention Branch A expected non-empty comp_k_dev".into(),
                        )
                    })?;
                    let q_idx_2d =
                        backend.reshape(&q_idx_rot, &[seq_len * idx.n_heads, idx_d])?;
                    let k_active = backend.slice_dim0(comp_k_ref, 0, max_complete)?;
                    let raw_scores = backend.linear_nt(&q_idx_2d, &k_active)?;
                    Some(backend.download(&raw_scores)?.to_f32_vec()?)
                } else {
                    None
                };
            let q_idx_vals: Option<Vec<f32>> =
                if device_scores.is_none() && max_complete > group_budget {
                    Some(backend.download(&q_idx_rot)?.to_f32_vec()?)
                } else {
                    None
                };

            let out_bsnd = if seq_len > 1 {
                Some(backend.alloc(&[1, seq_len, n_h, d], dt)?)
            } else {
                None
            };
            let mut single_out: Option<BackendTensor> = None;

            for t in 0..seq_len {
                let q_pos = start_pos + t;
                let query_count = q_pos + 1;
                let complete_for_q = (query_count / ratio).min(num_comp);

                let selected_groups: Vec<usize> = if complete_for_q <= group_budget {
                    (0..complete_for_q).collect()
                } else if let Some(ref scores_vals) = device_scores {
                    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(complete_for_q);
                    for g in 0..complete_for_q {
                        let mut sum_relu = 0.0f64;
                        for h in 0..idx.n_heads {
                            let dot = scores_vals[(t * idx.n_heads + h) * max_complete + g] as f64;
                            if dot > 0.0 {
                                sum_relu += dot;
                            }
                        }
                        scored.push((g, sum_relu * inv_sqrt_idx_d));
                    }
                    if group_budget > 0 && group_budget < scored.len() {
                        scored.select_nth_unstable_by(group_budget - 1, cmp_score);
                    }
                    let mut top: Vec<usize> = scored
                        .iter()
                        .take(group_budget)
                        .map(|&(g, _)| g)
                        .collect();
                    top.sort_unstable();
                    top
                } else {
                    let q_idx_vals = q_idx_vals
                        .as_deref()
                        .expect("q_idx_vals downloaded for CPU fallback");
                    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(complete_for_q);
                    for (g, ck) in state
                        .qwen4_compressed_k
                        .iter()
                        .take(complete_for_q)
                        .enumerate()
                    {
                        let mut sum_relu = 0.0f64;
                        for h in 0..idx.n_heads {
                            let q_off = (t * idx.n_heads + h) * idx_d;
                            let q_vec = &q_idx_vals[q_off..q_off + idx_d];
                            let mut dot = 0.0f64;
                            for (&qv, &kv) in q_vec.iter().zip(ck.iter()) {
                                dot += (qv as f64) * (kv as f64);
                            }
                            if dot > 0.0 {
                                sum_relu += dot;
                            }
                        }
                        scored.push((g, sum_relu * inv_sqrt_idx_d));
                    }
                    if group_budget > 0 && group_budget < scored.len() {
                        scored.select_nth_unstable_by(group_budget - 1, cmp_score);
                    }
                    let mut top: Vec<usize> = scored
                        .iter()
                        .take(group_budget)
                        .map(|&(g, _)| g)
                        .collect();
                    top.sort_unstable();
                    top
                };

                let tail_start = complete_for_q * ratio;
                let tail_len = if tail_start <= q_pos {
                    query_count - tail_start
                } else {
                    0
                };
                let mut selected_toks =
                    Vec::with_capacity(selected_groups.len() * ratio + tail_len);
                for &g in &selected_groups {
                    let g_base = g * ratio;
                    selected_toks.extend(g_base..g_base + ratio);
                }
                selected_toks.extend(tail_start..tail_start + tail_len);
                let sel_len = selected_toks.len();
                let (k_sel, v_sel) = state.kv.gather_tokens_bnsd(backend, &selected_toks)?;

                // For `S=1`, `[1, 1, n_h, d]` and `[1, n_h, 1, d]` share identical contiguous memory!
                let q_row = backend.slice_dim0(&q_tok_2d, t, 1)?;
                let q_step = backend.reshape(&q_row, &[1, n_h, 1, d])?;

                let o_bnsd = backend.gqa_attention_decode(
                    &q_step,
                    &k_sel,
                    &v_sel,
                    n_h,
                    n_kv,
                    sel_len,
                    self.attn.scale,
                )?;
                let o_bsnd = backend.reshape(&o_bnsd, &[1, 1, n_h, d])?;
                if let Some(ref dst) = out_bsnd {
                    backend.copy_slice(dst, t * n_h * d, &o_bsnd, 0, n_h * d)?;
                } else {
                    single_out = Some(o_bsnd);
                }
            }
            return Ok(out_bsnd.unwrap_or_else(|| single_out.expect("seq_len >= 1")));
        }

        // Branch B (long-context prefill chunks `seq_len > 16`, `budget >= 64` at 4K–64K):
        // Reuse incrementally cached `comp_k_dev` (`[num_comp, idx_d]`) directly on device (zero
        // CPU transpose, zero full re-upload), tile queries by `tile_s = 64`, score each tile with
        // ONE `linear_nt(&q_tile, &k_active)` over `[0..complete_before_tile]`, take causal union
        // of top-`group_budget` groups + partial prefix + contiguous tile tokens at the tail,
        // gather ONCE via `gather_tokens_bnsd`, and run ONE batched `gqa_attention_prefill`!
        let q_idx_2d = backend.reshape(&q_idx_rot, &[seq_len * idx.n_heads, idx_d])?;

        let out_bsnd = backend.alloc(&[1, seq_len, n_h, d], dt)?;
        let tile_s = 64usize;
        let mut tile_start = 0usize;
        while tile_start < seq_len {
            let tile_len = tile_s.min(seq_len - tile_start);
            let tile_abs_start = start_pos + tile_start;
            let tile_abs_end = tile_abs_start + tile_len;
            let complete_before_tile = (tile_abs_start / ratio).min(num_comp);

            let mut union_toks = Vec::new();
            if complete_before_tile <= group_budget {
                union_toks.extend(0..(complete_before_tile * ratio));
            } else {
                let comp_k_ref = comp_k_dev.as_ref().ok_or_else(|| {
                    InferError::Runtime(
                        "QsaSparseAttention Branch B expected non-empty comp_k_dev".into(),
                    )
                })?;
                let q_tile = backend.slice_dim0(
                    &q_idx_2d,
                    tile_start * idx.n_heads,
                    tile_len * idx.n_heads,
                )?;
                let k_active = backend.slice_dim0(comp_k_ref, 0, complete_before_tile)?;
                let raw_scores = backend.linear_nt(&q_tile, &k_active)?;
                let scores_vals = backend.download(&raw_scores)?.to_f32_vec()?;

                let mut selected_mask = vec![false; complete_before_tile];
                let mut scored: Vec<(usize, f64)> = Vec::with_capacity(complete_before_tile);
                for local_t in 0..tile_len {
                    scored.clear();
                    for g in 0..complete_before_tile {
                        let mut sum_relu = 0.0f64;
                        for h in 0..idx.n_heads {
                            let dot = scores_vals
                                [(local_t * idx.n_heads + h) * complete_before_tile + g]
                                as f64;
                            if dot > 0.0 {
                                sum_relu += dot;
                            }
                        }
                        scored.push((g, sum_relu * inv_sqrt_idx_d));
                    }
                    if group_budget > 0 && group_budget < scored.len() {
                        scored.select_nth_unstable_by(group_budget - 1, cmp_score);
                    }
                    for &(g, _) in scored.iter().take(group_budget) {
                        selected_mask[g] = true;
                    }
                }
                for (g, &keep) in selected_mask.iter().enumerate() {
                    if keep {
                        let g_base = g * ratio;
                        union_toks.extend(g_base..g_base + ratio);
                    }
                }
            }
            // Append any incomplete group tokens immediately before `tile_abs_start` and all
            // current-tile tokens contiguously at the tail so `rightDownCausal` is 100% exact.
            union_toks.extend((complete_before_tile * ratio)..tile_abs_start);
            union_toks.extend(tile_abs_start..tile_abs_end);

            let (k_sel, v_sel) = state.kv.gather_tokens_bnsd(backend, &union_toks)?;
            let q_tile_2d = backend.slice_dim0(&q_tok_2d, tile_start, tile_len)?;
            let q_tile_bsnd = backend.reshape(&q_tile_2d, &[1, tile_len, n_h, d])?;
            let q_tile_bnsd = backend.transpose_bsnd_to_bnsd(&q_tile_bsnd)?;
            let o_bnsd = backend.gqa_attention_prefill(
                &q_tile_bnsd,
                &k_sel,
                &v_sel,
                n_h,
                n_kv,
                self.attn.scale,
            )?;
            let o_bsnd = backend.transpose_bnsd_to_bsnd(&o_bnsd)?;
            backend.copy_slice(&out_bsnd, tile_start * n_h * d, &o_bsnd, 0, tile_len * n_h * d)?;
            tile_start += tile_len;
        }
        Ok(out_bsnd)
    }
}

/// Mamba-2 selective state-space token mixer (Nemotron-H / Mamba-2 architecture):
/// `in_proj -> [z, xBC, dt] -> causal_conv1d+SiLU -> split(x, B, C) -> grouped SSM recurrence -> gated RMSNorm -> out_proj`.
#[derive(Clone)]
pub struct Mamba2Mixer {
    /// Projects `[S, H]` -> `[S, d_inner (z) + conv_dim (x, B, C) + num_heads (dt)]`.
    pub in_proj: LinearWeight,
    /// Depthwise causal conv1d weight `[d_conv, conv_dim]` in compute dtype.
    pub conv1d_weight: BackendTensor,
    /// Optional depthwise conv1d bias `[conv_dim]`.
    pub conv1d_bias: Option<BackendTensor>,
    /// `A_log` `[num_heads]` in `F32` (decay `A = -exp(A_log)`).
    pub a_log: BackendTensor,
    /// Skip connection `D` `[num_heads]` in `F32`.
    pub d_skip: BackendTensor,
    /// Precomputed host `-exp(A_log)` (`len == num_heads`) avoiding per-token D2H download.
    pub neg_exp_a_log_host: Vec<f64>,
    /// Precomputed host `D` skip weights (`len == num_heads`) avoiding per-token D2H download.
    pub d_skip_host: Vec<f64>,
    /// Discretization bias `dt_bias` `[num_heads]` in `F32`.
    pub dt_bias: BackendTensor,
    /// Gated RMSNorm (`weight` shape `[d_inner]` or grouped `[d_inner / n_groups]`).
    pub norm: RmsNorm,
    pub out_proj: LinearWeight,
    pub num_heads: usize,
    pub head_dim: usize,
    pub d_state: usize,
    pub n_groups: usize,
    pub d_conv: usize,
}

impl Mamba2Mixer {
    /// Precompute host-cached `(-exp(A_log), D)` vectors once at load time so `forward`
    /// never downloads invariant `a_log` / `d_skip` tensors per token.
    pub fn build_host_params(a_log_f32: &[f32], d_skip_f32: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let neg_exp_a = a_log_f32.iter().map(|&v| -(v as f64).exp()).collect();
        let d_skip = d_skip_f32.iter().map(|&v| v as f64).collect();
        (neg_exp_a, d_skip)
    }

    pub fn d_inner(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn conv_dim(&self) -> usize {
        self.d_inner() + 2 * self.n_groups * self.d_state
    }

    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        state: &mut Mamba2State,
    ) -> InferResult<BackendTensor> {
        let seq_len = x.shape()[0];
        let d_inner = self.d_inner();
        let bc_dim = self.n_groups * self.d_state;
        let conv_dim = d_inner + 2 * bc_dim;
        let total_proj = d_inner + conv_dim + self.num_heads;

        if self.n_groups == 0 || !self.num_heads.is_multiple_of(self.n_groups) {
            return Err(InferError::Config(format!(
                "Mamba2Mixer num_heads ({}) must be divisible by n_groups ({})",
                self.num_heads, self.n_groups
            )));
        }

        let proj = self.in_proj.forward(backend, x)?;
        if proj.shape() != [seq_len, total_proj] {
            return Err(InferError::Shape(format!(
                "Mamba2Mixer in_proj output {:?} != expected [{seq_len}, {total_proj}]",
                proj.shape()
            )));
        }

        // Split `[S, d_inner + conv_dim + num_heads]` into contiguous `z`, `xbc`, `dt_raw`
        let dt = x.dtype();
        let z_dev = backend.alloc(&[seq_len, d_inner], dt)?;
        let xbc_dev = backend.alloc(&[seq_len, conv_dim], dt)?;
        let dt_raw_dev = backend.alloc(&[seq_len, self.num_heads], dt)?;
        for t in 0..seq_len {
            let src_base = t * total_proj;
            backend.copy_slice(&z_dev, t * d_inner, &proj, src_base, d_inner)?;
            backend.copy_slice(&xbc_dev, t * conv_dim, &proj, src_base + d_inner, conv_dim)?;
            backend.copy_slice(
                &dt_raw_dev,
                t * self.num_heads,
                &proj,
                src_base + d_inner + conv_dim,
                self.num_heads,
            )?;
        }

        // Depthwise causal conv1d + SiLU updating `state.conv_state`
        let xbc_conv = if seq_len == 1 {
            backend.causal_conv1d_update(
                &xbc_dev,
                &self.conv1d_weight,
                self.conv1d_bias.as_ref(),
                &state.conv_state,
            )?
        } else {
            backend.causal_conv1d_prefill(
                &xbc_dev,
                &self.conv1d_weight,
                self.conv1d_bias.as_ref(),
                &state.conv_state,
            )?
        };

        // Compute `dt = softplus(dt_raw + dt_bias)` in F32
        let dt_f32 = backend.cast(&dt_raw_dev, DType::F32)?;
        let dt_biased = backend.add(&dt_f32, &self.dt_bias)?;
        let dt_sp = backend.softplus(&dt_biased, 1.0, 20.0)?;

        // Grouped Mamba-2 SSM recurrence updating `state.ssm_state [1, num_heads, head_dim, d_state]`
        let xbc_vals = backend.download(&xbc_conv)?.to_f32_vec()?;
        let dt_vals = backend.download(&dt_sp)?.to_f32_vec()?;
        let fallback_a: Vec<f64>;
        let a_vals: &[f64] = if self.neg_exp_a_log_host.len() == self.num_heads {
            &self.neg_exp_a_log_host
        } else {
            let raw = backend.download(&self.a_log)?.to_f32_vec()?;
            fallback_a = raw.iter().map(|&v| -(v as f64).exp()).collect();
            &fallback_a
        };
        let fallback_d: Vec<f64>;
        let d_vals: &[f64] = if self.d_skip_host.len() == self.num_heads {
            &self.d_skip_host
        } else {
            let raw = backend.download(&self.d_skip)?.to_f32_vec()?;
            fallback_d = raw.iter().map(|&v| v as f64).collect();
            &fallback_d
        };
        let mut ssm = backend.download(&state.ssm_state)?.to_f32_vec()?;

        let heads_per_group = self.num_heads / self.n_groups;
        let mut y_vals = vec![0.0f32; seq_len * d_inner];

        for t in 0..seq_len {
            let row = &xbc_vals[t * conv_dim..(t + 1) * conv_dim];
            let x_row = &row[0..d_inner];
            let b_row = &row[d_inner..d_inner + bc_dim];
            let c_row = &row[d_inner + bc_dim..conv_dim];

            for h in 0..self.num_heads {
                let g = h / heads_per_group;
                let dt_h = dt_vals[t * self.num_heads + h] as f64;
                let da = (dt_h * a_vals[h]).exp();
                let d_skip_h = d_vals[h];
                let b_g = &b_row[g * self.d_state..(g + 1) * self.d_state];
                let c_g = &c_row[g * self.d_state..(g + 1) * self.d_state];

                for p in 0..self.head_dim {
                    let x_hp = x_row[h * self.head_dim + p] as f64;
                    let s_off = (h * self.head_dim + p) * self.d_state;
                    let mut y_hp = d_skip_h * x_hp;
                    for n in 0..self.d_state {
                        let s_new = da * (ssm[s_off + n] as f64) + dt_h * (b_g[n] as f64) * x_hp;
                        ssm[s_off + n] = s_new as f32;
                        y_hp += (c_g[n] as f64) * s_new;
                    }
                    y_vals[t * d_inner + h * self.head_dim + p] = y_hp as f32;
                }
            }
        }

        let new_ssm = HostTensor::from_f32(
            vec![1, self.num_heads, self.head_dim, self.d_state],
            &ssm,
            DType::F32,
        )?;
        backend.upload_into_slice(&state.ssm_state, 0, &new_ssm)?;
        state.seq_len += seq_len;

        // Gated RMSNorm (`y * silu(z)` -> RMSNorm supporting full `[d_inner]` or grouped `[d_inner/G]`)
        let y_dev = backend.upload(&HostTensor::from_f32(vec![seq_len, d_inner], &y_vals, dt)?)?;
        let z_silu = backend.silu(&z_dev)?;
        let y_gated = backend.mul(&y_dev, &z_silu)?;

        let norm_dim = self.norm.weight.shape()[0];
        let y_norm = if norm_dim == d_inner {
            self.norm.forward(backend, &y_gated)?
        } else if norm_dim > 0 && d_inner.is_multiple_of(norm_dim) {
            let reshaped = backend.reshape(&y_gated, &[seq_len, d_inner / norm_dim, norm_dim])?;
            let normed = self.norm.forward(backend, &reshaped)?;
            backend.reshape(&normed, &[seq_len, d_inner])?
        } else {
            return Err(InferError::Shape(format!(
                "Mamba2Mixer norm weight dim {norm_dim} does not divide d_inner {d_inner}"
            )));
        };

        self.out_proj.forward(backend, &y_norm)
    }
}

/// Multi-Head Latent Attention (`MlaAttention`, DeepSeek-V2 / V3 architecture):
/// compressed KV latent (`kv_a_proj_with_mqa` -> `kv_a_layernorm` -> `kv_b_proj`) with
/// decoupled RoPE on `[qk_rope_head_dim]` and exact prefill == decode parity.
#[derive(Clone)]
pub struct MlaAttention {
    pub q_a_proj: Option<LinearWeight>,
    pub q_a_layernorm: Option<RmsNorm>,
    pub q_b_proj: LinearWeight,
    pub kv_a_proj_with_mqa: LinearWeight,
    pub kv_a_layernorm: RmsNorm,
    pub kv_b_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub num_heads: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub scale: f64,
}

impl MlaAttention {
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<BackendTensor> {
        self.forward_with_mrope(backend, x, rope, start_pos, None, kv_cache)
    }

    pub fn forward_with_mrope(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        mrope: Option<MropeSlice<'_>>,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<BackendTensor> {
        let seq_len = x.shape()[0];
        let d_nope = self.qk_nope_head_dim;
        let d_rope = self.qk_rope_head_dim;
        let d_qk = d_nope + d_rope;
        let d_v = self.v_head_dim;
        let n_h = self.num_heads;
        let dt = x.dtype();

        if d_v > d_qk {
            return Err(InferError::Config(format!(
                "MlaAttention requires v_head_dim ({d_v}) <= qk_head_dim ({d_qk})"
            )));
        }

        // 1. Query projection (optional LoRA compression `q_a_proj -> q_a_layernorm -> q_b_proj`)
        let q_mid = match (&self.q_a_proj, &self.q_a_layernorm) {
            (Some(qa), Some(qn)) => {
                let c_q = qa.forward(backend, x)?;
                qn.forward(backend, &c_q)?
            }
            (Some(qa), None) => qa.forward(backend, x)?,
            (None, _) => x.clone(),
        };
        let q_all = self.q_b_proj.forward(backend, &q_mid)?; // [S, n_h * d_qk]

        // Split `q_all` into `q_nope [S, n_h, d_nope]` and `q_pe [1, S, n_h, d_rope]`
        let q_nope = backend.alloc(&[seq_len * n_h, d_nope], dt)?;
        let q_pe_raw = backend.alloc(&[1, seq_len, n_h, d_rope], dt)?;
        for idx in 0..(seq_len * n_h) {
            backend.copy_slice(&q_nope, idx * d_nope, &q_all, idx * d_qk, d_nope)?;
            backend.copy_slice(&q_pe_raw, idx * d_rope, &q_all, idx * d_qk + d_nope, d_rope)?;
        }

        // Apply decoupled RoPE strictly to `q_pe` and shared `k_pe`
        let (cos, sin) = match mrope {
            Some((pos_thw, section, interleaved)) => {
                rope.slice_mrope_with_layout(backend, pos_thw, section, interleaved)?
            }
            None => rope.slice(backend, start_pos, seq_len)?,
        };
        let q_pe_rot = backend.rope(&q_pe_raw, &cos, &sin)?;

        // Re-assemble `q_bsnd [1, S, n_h, d_qk]` = `[q_nope; q_pe_rot]`
        let q_bsnd = backend.alloc(&[1, seq_len, n_h, d_qk], dt)?;
        for idx in 0..(seq_len * n_h) {
            backend.copy_slice(&q_bsnd, idx * d_qk, &q_nope, idx * d_nope, d_nope)?;
            backend.copy_slice(&q_bsnd, idx * d_qk + d_nope, &q_pe_rot, idx * d_rope, d_rope)?;
        }

        // 2. Latent KV compression: `kv_a = [c_kv (kv_lora_rank); k_pe (d_rope)]`
        let kv_a = self.kv_a_proj_with_mqa.forward(backend, x)?;
        let kv_a_dim = self.kv_lora_rank + d_rope;
        let c_kv = backend.alloc(&[seq_len, self.kv_lora_rank], dt)?;
        let k_pe_raw = backend.alloc(&[1, seq_len, 1, d_rope], dt)?;
        for t in 0..seq_len {
            backend.copy_slice(&c_kv, t * self.kv_lora_rank, &kv_a, t * kv_a_dim, self.kv_lora_rank)?;
            backend.copy_slice(
                &k_pe_raw,
                t * d_rope,
                &kv_a,
                t * kv_a_dim + self.kv_lora_rank,
                d_rope,
            )?;
        }
        let k_pe_rot = backend.rope(&k_pe_raw, &cos, &sin)?;

        let c_kv_norm = self.kv_a_layernorm.forward(backend, &c_kv)?;
        let kv_b = self.kv_b_proj.forward(backend, &c_kv_norm)?; // [S, n_h * (d_nope + d_v)]

        // Assemble `k_bsnd [1, S, n_h, d_qk]` and zero-padded `v_bsnd [1, S, n_h, d_qk]`
        let k_bsnd = backend.alloc(&[1, seq_len, n_h, d_qk], dt)?;
        let v_bsnd = backend.zeros(&[1, seq_len, n_h, d_qk], dt)?;
        let kv_h_stride = d_nope + d_v;
        for t in 0..seq_len {
            for h in 0..n_h {
                let idx = t * n_h + h;
                backend.copy_slice(&k_bsnd, idx * d_qk, &kv_b, idx * kv_h_stride, d_nope)?;
                backend.copy_slice(&k_bsnd, idx * d_qk + d_nope, &k_pe_rot, t * d_rope, d_rope)?;
                backend.copy_slice(&v_bsnd, idx * d_qk, &kv_b, idx * kv_h_stride + d_nope, d_v)?;
            }
        }

        // 3. Causal attention over standard `LayerKvCache`
        let attn_bsnd = match kv_cache {
            LayerKvCache::Contiguous(kv) => {
                let q_bnsd = backend.transpose_bsnd_to_bnsd(&q_bsnd)?;
                let k_bnsd = backend.transpose_bsnd_to_bnsd(&k_bsnd)?;
                let v_bnsd = backend.transpose_bsnd_to_bnsd(&v_bsnd)?;
                let total_kv_len = kv.append(backend, &k_bnsd, &v_bnsd)?;
                let out_bnsd = if seq_len == 1 {
                    backend.gqa_attention_decode(
                        &q_bnsd,
                        &kv.k,
                        &kv.v,
                        n_h,
                        n_h,
                        total_kv_len,
                        self.scale,
                    )?
                } else if total_kv_len == seq_len {
                    backend.gqa_attention_prefill(&q_bnsd, &k_bnsd, &v_bnsd, n_h, n_h, self.scale)?
                } else {
                    let (k_all, v_all) = kv.slice_valid_prefix(backend)?;
                    backend.gqa_attention_prefill(&q_bnsd, &k_all, &v_all, n_h, n_h, self.scale)?
                };
                backend.transpose_bnsd_to_bsnd(&out_bnsd)?
            }
            LayerKvCache::Paged(pkv) => {
                let total_kv_len = pkv.append_bsnd(backend, &k_bsnd, &v_bsnd)?;
                if seq_len == 1 {
                    backend.gqa_attention_decode_paged(
                        &q_bsnd,
                        &pkv.k_pool,
                        &pkv.v_pool,
                        &pkv.block_table,
                        pkv.block_size,
                        n_h,
                        n_h,
                        total_kv_len,
                        self.scale,
                    )?
                } else {
                    let q_bnsd = backend.transpose_bsnd_to_bnsd(&q_bsnd)?;
                    let (k_all, v_all) = pkv.slice_valid_prefix_bnsd(backend)?;
                    let out_bnsd =
                        backend.gqa_attention_prefill(&q_bnsd, &k_all, &v_all, n_h, n_h, self.scale)?;
                    backend.transpose_bnsd_to_bsnd(&out_bnsd)?
                }
            }
            LayerKvCache::QuantizedPaged(qpkv) => {
                let total_kv_len = qpkv.append_bsnd(backend, &k_bsnd, &v_bsnd)?;
                let q_bnsd = backend.transpose_bsnd_to_bnsd(&q_bsnd)?;
                let (k_all, v_all) = qpkv.dequantize_valid_bnsd(backend)?;
                let out_bnsd = if seq_len == 1 {
                    backend.gqa_attention_decode(
                        &q_bnsd,
                        &k_all,
                        &v_all,
                        n_h,
                        n_h,
                        total_kv_len,
                        self.scale,
                    )?
                } else {
                    backend.gqa_attention_prefill(&q_bnsd, &k_all, &v_all, n_h, n_h, self.scale)?
                };
                backend.transpose_bnsd_to_bsnd(&out_bnsd)?
            }
        };

        // Slice output back from `[1, S, n_h, d_qk]` to `[S, n_h * d_v]` and project via `o_proj`
        let attn_v = if d_v == d_qk {
            backend.reshape(&attn_bsnd, &[seq_len, n_h * d_v])?
        } else {
            let trimmed = backend.alloc(&[seq_len, n_h * d_v], dt)?;
            for idx in 0..(seq_len * n_h) {
                backend.copy_slice(&trimmed, idx * d_v, &attn_bsnd, idx * d_qk, d_v)?;
            }
            trimmed
        };
        self.o_proj.forward(backend, &attn_v)
    }
}

/// Unified token mixer dispatch across all 5 temporal mixing families plus `None`
/// (for standalone MLP/MoE layers in Nemotron-H).
#[derive(Clone)]
pub enum TokenMixer {
    None,
    Gqa(Box<GqaAttention>),
    GatedDeltaNet(Box<GatedDeltaNet>),
    Qsa(Box<QsaSparseAttention>),
    Mamba2(Box<Mamba2Mixer>),
    Mla(Box<MlaAttention>),
}

impl TokenMixer {
    pub fn is_none(&self) -> bool {
        matches!(self, TokenMixer::None)
    }

    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        mrope: Option<MropeSlice<'_>>,
        layer_state: &mut LayerState,
    ) -> InferResult<BackendTensor> {
        match self {
            TokenMixer::None => backend.zeros(x.shape(), x.dtype()),
            TokenMixer::Gqa(attn) => {
                let kv = layer_state.as_kv_mut()?;
                attn.forward_with_mrope(backend, x, rope, start_pos, mrope, kv)
            }
            TokenMixer::GatedDeltaNet(gdn) => {
                let rec = layer_state.as_recurrent_mut()?;
                gdn.forward(backend, x, rec)
            }
            TokenMixer::Qsa(qsa) => {
                let qsa_state = layer_state.as_qsa_mut()?;
                qsa.forward_with_mrope(backend, x, rope, start_pos, mrope, qsa_state)
            }
            TokenMixer::Mamba2(m2) => {
                let m2_state = layer_state.as_mamba2_mut()?;
                m2.forward(backend, x, m2_state)
            }
            TokenMixer::Mla(mla) => {
                let kv = layer_state.as_kv_mut()?;
                mla.forward_with_mrope(backend, x, rope, start_pos, mrope, kv)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{cosine_similarity, max_abs_err};
    use crate::state::KvCacheMode;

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

    #[test]
    fn qsa_sparse_attention_prefill_matches_step_by_step_decode() {
        let b = CpuMockBackend::new(DType::F32);
        let (hidden, heads, kv_heads, head_dim) = (16, 4, 2, 4);
        let mb = 4usize;

        let qsa = QsaSparseAttention {
            attn: GqaAttention {
                q_proj: dense_lin(&b, hidden, heads * head_dim, 10),
                k_proj: dense_lin(&b, hidden, kv_heads * head_dim, 11),
                v_proj: dense_lin(&b, hidden, kv_heads * head_dim, 12),
                o_proj: dense_lin(&b, heads * head_dim, hidden, 13),
                q_norm: Some(ones_norm(&b, head_dim)),
                k_norm: Some(ones_norm(&b, head_dim)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                attn_output_gate: false,
                scale: 1.0 / (head_dim as f64).sqrt(),
            },
            indexer_proj: None,
            qwen4_indexer: None,
            micro_block_size: mb,
            max_selected_blocks: 2,
            local_window_blocks: 2,
        };
        let rope = RopeTable::new(&b, 64, head_dim, 10000.0, 1.0).unwrap();

        // 1. Dense regime (16 tokens = 4 blocks <= 5): prefill == incremental decode bit-exact
        let x_all = b.upload(&det_host(vec![24, hidden], 99, 0.5)).unwrap();
        let x_16 = b.slice_dim0(&x_all, 0, 16).unwrap();

        let mut st_d16 = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap(),
            mb,
        )
        .unwrap();
        let y_d16 = qsa.forward(&b, &x_16, &rope, 0, &mut st_d16).unwrap();
        let d16_last = b
            .download(&b.slice_dim0(&y_d16, 15, 1).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let mut st_d16_inc = QsaState::new(
            LayerKvCache::new(
                &b,
                kv_heads,
                64,
                head_dim,
                DType::F32,
                KvCacheMode::Paged { block_size: 4 },
            )
            .unwrap(),
            mb,
        )
        .unwrap();
        let _ = qsa
            .forward(&b, &b.slice_dim0(&x_all, 0, 8).unwrap(), &rope, 0, &mut st_d16_inc)
            .unwrap();
        let mut last_d16_inc = None;
        for pos in 8..16 {
            last_d16_inc = Some(
                qsa.forward(&b, &b.slice_dim0(&x_all, pos, 1).unwrap(), &rope, pos, &mut st_d16_inc)
                    .unwrap(),
            );
        }
        let d16_inc_last = b
            .download(&last_d16_inc.unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(cosine_similarity(&d16_last, &d16_inc_last) > 0.999999);
        assert!(max_abs_err(&d16_last, &d16_inc_last) < 1e-5);

        // 2. Sparse regime (24 tokens = 6 micro-blocks > 5, genuinely dropping historical blocks):
        //    a) `prefill(0..20) + decode(20..24)` vs `prefill(0..16) + decode(16..24)` -> exact parity!
        //    b) Batched sparse prefill (`prefill(0..20)` then `prefill(20..24)` in 1 prefill kernel)
        //       runs cleanly without O(S) decode loops and validates `start_pos + seq_len == total_kv_len`!
        let mut st_a = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap(),
            mb,
        )
        .unwrap();
        let _ = qsa
            .forward(&b, &b.slice_dim0(&x_all, 0, 20).unwrap(), &rope, 0, &mut st_a)
            .unwrap();
        let mut out_a = None;
        for pos in 20..24 {
            out_a = Some(
                qsa.forward(&b, &b.slice_dim0(&x_all, pos, 1).unwrap(), &rope, pos, &mut st_a)
                    .unwrap(),
            );
        }
        let va = b.download(&out_a.unwrap()).unwrap().to_f32_vec().unwrap();

        let mut st_b = QsaState::new(
            LayerKvCache::new(
                &b,
                kv_heads,
                64,
                head_dim,
                DType::F32,
                KvCacheMode::Paged { block_size: 4 },
            )
            .unwrap(),
            mb,
        )
        .unwrap();
        let _ = qsa
            .forward(&b, &b.slice_dim0(&x_all, 0, 16).unwrap(), &rope, 0, &mut st_b)
            .unwrap();
        let mut out_b = None;
        for pos in 16..24 {
            out_b = Some(
                qsa.forward(&b, &b.slice_dim0(&x_all, pos, 1).unwrap(), &rope, pos, &mut st_b)
                    .unwrap(),
            );
        }
        let vb = b.download(&out_b.unwrap()).unwrap().to_f32_vec().unwrap();
        assert!(cosine_similarity(&va, &vb) > 0.999999);
        assert!(max_abs_err(&va, &vb) < 1e-5);

        // Batched sparse prefill on suffix `[20..24]` (1 kernel launch!)
        let mut st_batch = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap(),
            mb,
        )
        .unwrap();
        let _ = qsa
            .forward(&b, &b.slice_dim0(&x_all, 0, 20).unwrap(), &rope, 0, &mut st_batch)
            .unwrap();
        let y_suffix = qsa
            .forward(&b, &b.slice_dim0(&x_all, 20, 4).unwrap(), &rope, 20, &mut st_batch)
            .unwrap();
        let vsuf = b
            .download(&b.slice_dim0(&y_suffix, 3, 1).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(vsuf.iter().all(|v| v.is_finite()));
        assert!(cosine_similarity(&va, &vsuf) > 0.95);

        // Mismatched `start_pos` must fail cleanly with `InferError::Shape`
        let mut st_bad = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap(),
            mb,
        )
        .unwrap();
        assert!(qsa
            .forward(&b, &b.slice_dim0(&x_all, 0, 4).unwrap(), &rope, 1, &mut st_bad)
            .is_err());
    }

    #[test]
    fn mamba2_mixer_prefill_matches_step_by_step_decode() {
        let b = CpuMockBackend::new(DType::F32);
        let (hidden, num_heads, head_dim, d_state, n_groups, d_conv) = (16, 4, 4, 4, 2, 4);
        let d_inner = num_heads * head_dim;
        let conv_dim = d_inner + 2 * n_groups * d_state;
        let total_proj = d_inner + conv_dim + num_heads;

        let a_log_host = det_host(vec![num_heads], 23, 0.5);
        let d_skip_host = det_host(vec![num_heads], 24, 0.2);
        let (neg_exp_a_log_host, d_skip_cached) = Mamba2Mixer::build_host_params(
            &a_log_host.to_f32_vec().unwrap(),
            &d_skip_host.to_f32_vec().unwrap(),
        );
        let mamba2 = Mamba2Mixer {
            in_proj: dense_lin(&b, hidden, total_proj, 20),
            conv1d_weight: b
                .upload_weight(&det_host(vec![d_conv, conv_dim], 21, 0.25))
                .unwrap(),
            conv1d_bias: Some(
                b.upload_weight(&det_host(vec![conv_dim], 22, 0.1))
                    .unwrap(),
            ),
            a_log: b.upload_weight(&a_log_host).unwrap(),
            d_skip: b.upload_weight(&d_skip_host).unwrap(),
            neg_exp_a_log_host,
            d_skip_host: d_skip_cached,
            dt_bias: b
                .upload_weight(&det_host(vec![num_heads], 25, 0.2))
                .unwrap(),
            norm: ones_norm(&b, d_inner / n_groups), // exercise grouped RMSNorm!
            out_proj: dense_lin(&b, d_inner, hidden, 26),
            num_heads,
            head_dim,
            d_state,
            n_groups,
            d_conv,
        };

        let seq_len = 8usize;
        let x_all = b.upload(&det_host(vec![seq_len, hidden], 123, 0.5)).unwrap();

        let mut st_full =
            Mamba2State::new(&b, conv_dim, d_conv, num_heads, head_dim, d_state, DType::F32)
                .unwrap();
        let y_full = mamba2.forward(&b, &x_all, &mut st_full).unwrap();
        let full_v = b.download(&y_full).unwrap().to_f32_vec().unwrap();

        let mut st_inc =
            Mamba2State::new(&b, conv_dim, d_conv, num_heads, head_dim, d_state, DType::F32)
                .unwrap();
        let mut inc_v = Vec::new();
        for pos in 0..seq_len {
            let x_tok = b.slice_dim0(&x_all, pos, 1).unwrap();
            let y_tok = mamba2.forward(&b, &x_tok, &mut st_inc).unwrap();
            inc_v.extend_from_slice(&b.download(&y_tok).unwrap().to_f32_vec().unwrap());
        }

        assert!(cosine_similarity(&full_v, &inc_v) > 0.999999);
        assert!(max_abs_err(&full_v, &inc_v) < 1e-5);
    }

    #[test]
    fn mla_attention_prefill_matches_step_by_step_decode() {
        let b = CpuMockBackend::new(DType::F32);
        let (hidden, num_heads, q_lora, kv_lora, d_nope, d_rope, d_v) = (16, 4, 8, 8, 4, 4, 6);
        let d_qk = d_nope + d_rope;

        let mla = MlaAttention {
            q_a_proj: Some(dense_lin(&b, hidden, q_lora, 30)),
            q_a_layernorm: Some(ones_norm(&b, q_lora)),
            q_b_proj: dense_lin(&b, q_lora, num_heads * d_qk, 31),
            kv_a_proj_with_mqa: dense_lin(&b, hidden, kv_lora + d_rope, 32),
            kv_a_layernorm: ones_norm(&b, kv_lora),
            kv_b_proj: dense_lin(&b, kv_lora, num_heads * (d_nope + d_v), 33),
            o_proj: dense_lin(&b, num_heads * d_v, hidden, 34),
            num_heads,
            kv_lora_rank: kv_lora,
            qk_nope_head_dim: d_nope,
            qk_rope_head_dim: d_rope,
            v_head_dim: d_v,
            scale: 1.0 / (d_qk as f64).sqrt(),
        };
        // Decoupled RoPE operates strictly on `d_rope`!
        let rope = RopeTable::new(&b, 32, d_rope, 10000.0, 1.0).unwrap();

        let seq_len = 7usize;
        let x_all = b.upload(&det_host(vec![seq_len, hidden], 456, 0.5)).unwrap();

        let mut kv_full =
            LayerKvCache::new(&b, num_heads, 32, d_qk, DType::F32, KvCacheMode::Contiguous)
                .unwrap();
        let y_full = mla.forward(&b, &x_all, &rope, 0, &mut kv_full).unwrap();
        let full_v = b.download(&y_full).unwrap().to_f32_vec().unwrap();

        let mut kv_inc =
            LayerKvCache::new(&b, num_heads, 32, d_qk, DType::F32, KvCacheMode::Contiguous)
                .unwrap();
        let x_pre = b.slice_dim0(&x_all, 0, 3).unwrap();
        let mut inc_v = b
            .download(&mla.forward(&b, &x_pre, &rope, 0, &mut kv_inc).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        for pos in 3..seq_len {
            let x_tok = b.slice_dim0(&x_all, pos, 1).unwrap();
            let y_tok = mla.forward(&b, &x_tok, &rope, pos, &mut kv_inc).unwrap();
            inc_v.extend_from_slice(&b.download(&y_tok).unwrap().to_f32_vec().unwrap());
        }

        assert!(cosine_similarity(&full_v, &inc_v) > 0.999999);
        assert!(max_abs_err(&full_v, &inc_v) < 1e-5);
    }

    #[test]
    fn qwen4_qsa_indexer_and_gdn_sigmoid_gate_prefill_matches_decode() {
        let b = CpuMockBackend::new(DType::F32);
        let (hidden, heads, kv_heads, head_dim) = (16, 4, 2, 8);
        let (idx_heads, idx_d, ratio, budget) = (4, 8, 4, 8);

        let qsa = QsaSparseAttention {
            attn: GqaAttention {
                q_proj: dense_lin(&b, hidden, 2 * heads * head_dim, 50),
                k_proj: dense_lin(&b, hidden, kv_heads * head_dim, 51),
                v_proj: dense_lin(&b, hidden, kv_heads * head_dim, 52),
                o_proj: dense_lin(&b, heads * head_dim, hidden, 53),
                q_norm: Some(ones_norm(&b, head_dim)),
                k_norm: Some(ones_norm(&b, head_dim)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                attn_output_gate: true,
                scale: 1.0 / (head_dim as f64).sqrt(),
            },
            indexer_proj: None,
            qwen4_indexer: Some(Qwen4QsaIndexer {
                index_qk_proj: dense_lin(&b, hidden, (idx_heads + 1) * idx_d, 54),
                q_layernorm: RmsNorm::from_host(&b, &HostTensor::zeros(vec![idx_d], DType::F32), 1e-6, true).unwrap(),
                k_layernorm: RmsNorm::from_host(&b, &HostTensor::zeros(vec![idx_d], DType::F32), 1e-6, true).unwrap(),
                n_heads: idx_heads,
                kv_heads: 1,
                head_dim: idx_d,
                compress_ratio: ratio,
                budget,
            }),
            micro_block_size: ratio,
            max_selected_blocks: budget / ratio,
            local_window_blocks: 1,
        };
        // Partial RoPE (rotary_dim = 4 < head_dim = 8) matching Qwen4 partial_rotary_factor=0.25!
        let rope = RopeTable::new(&b, 64, head_dim, 10000.0, 0.5).unwrap();

        // 18 tokens (> budget=8, so complete_groups=4 > group_budget=2, plus 2-token tail!)
        let seq_len = 18usize;
        let x_all = b.upload(&det_host(vec![seq_len, hidden], 777, 0.5)).unwrap();

        let mut st_full = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap(),
            ratio,
        )
        .unwrap();
        let y_full = b
            .download(&qsa.forward(&b, &x_all, &rope, 0, &mut st_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(st_full.qwen4_compressed_k.len(), 4);
        assert_eq!(st_full.qwen4_tail_k.len(), 2);

        let mut st_inc = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap(),
            ratio,
        )
        .unwrap();
        let mut y_inc = b
            .download(
                &qsa.forward(&b, &b.slice_dim0(&x_all, 0, 5).unwrap(), &rope, 0, &mut st_inc)
                    .unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap();
        for pos in 5..seq_len {
            let y_t = qsa
                .forward(&b, &b.slice_dim0(&x_all, pos, 1).unwrap(), &rope, pos, &mut st_inc)
                .unwrap();
            y_inc.extend_from_slice(&b.download(&y_t).unwrap().to_f32_vec().unwrap());
        }
        assert!(
            max_abs_err(&y_full, &y_inc) < 1e-5,
            "Qwen4 QSA indexer prefill vs decode err={}",
            max_abs_err(&y_full, &y_inc)
        );
        assert_eq!(st_full.qwen4_compressed_k.len(), st_inc.qwen4_compressed_k.len());

        // Verify GatedDeltaNet output_gate_sigmoid=true prefill == decode & differs from silu gate.
        let (nk, nv, dk, dv, conv_k) = (2, 4, 4, 4, 4);
        let conv_dim = 2 * nk * dk + nv * dv;
        let val_dim = nv * dv;
        let make_gdn = |sigmoid_gate: bool| GatedDeltaNet {
            in_proj_qkv: dense_lin(&b, hidden, conv_dim, 60),
            in_proj_z: dense_lin(&b, hidden, val_dim, 61),
            in_proj_b: dense_lin(&b, hidden, nv, 62),
            in_proj_a: dense_lin(&b, hidden, nv, 63),
            conv1d_weight: b.upload_weight(&det_host(vec![conv_k, conv_dim], 64, 0.2)).unwrap(),
            conv1d_bias: None,
            neg_exp_a_log: GatedDeltaNet::build_neg_exp_a_log(&b, &det_host(vec![nv], 65, 0.3)).unwrap(),
            dt_bias: b.upload_weight(&det_host(vec![nv], 66, 0.2)).unwrap(),
            norm: ones_norm(&b, dv),
            out_proj: dense_lin(&b, val_dim, hidden, 67),
            num_k_heads: nk,
            num_v_heads: nv,
            head_k_dim: dk,
            head_v_dim: dv,
            conv_kernel_size: conv_k,
            output_gate_sigmoid: sigmoid_gate,
        };
        let gdn_sig = make_gdn(true);
        let gdn_silu = make_gdn(false);
        let x6 = b.slice_dim0(&x_all, 0, 6).unwrap();
        let mut r_full = RecurrentState::new(&b, conv_dim, conv_k, nv, dk, dv, DType::F32).unwrap();
        let ys_full = b
            .download(&gdn_sig.forward(&b, &x6, &mut r_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let mut r_inc = RecurrentState::new(&b, conv_dim, conv_k, nv, dk, dv, DType::F32).unwrap();
        let mut ys_inc = Vec::new();
        for pos in 0..6 {
            let yt = gdn_sig
                .forward(&b, &b.slice_dim0(&x6, pos, 1).unwrap(), &mut r_inc)
                .unwrap();
            ys_inc.extend_from_slice(&b.download(&yt).unwrap().to_f32_vec().unwrap());
        }
        assert!(max_abs_err(&ys_full, &ys_inc) < 1e-5);

        let mut r_silu = RecurrentState::new(&b, conv_dim, conv_k, nv, dk, dv, DType::F32).unwrap();
        let y_silu = b
            .download(&gdn_silu.forward(&b, &x6, &mut r_silu).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(max_abs_err(&ys_full, &y_silu) > 1e-3);
    }

    #[test]
    fn qwen4_qsa_paged_dense_decode_and_tiled_long_prefill_parity() {
        let b = CpuMockBackend::new(DType::F32);
        let (hidden, heads, kv_heads, head_dim) = (16, 4, 2, 8);
        let (idx_heads, idx_d, ratio, budget) = (4, 8, 4, 64);

        let qsa = QsaSparseAttention {
            attn: GqaAttention {
                q_proj: dense_lin(&b, hidden, 2 * heads * head_dim, 150),
                k_proj: dense_lin(&b, hidden, kv_heads * head_dim, 151),
                v_proj: dense_lin(&b, hidden, kv_heads * head_dim, 152),
                o_proj: dense_lin(&b, heads * head_dim, hidden, 153),
                q_norm: Some(ones_norm(&b, head_dim)),
                k_norm: Some(ones_norm(&b, head_dim)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                attn_output_gate: true,
                scale: 1.0 / (head_dim as f64).sqrt(),
            },
            indexer_proj: None,
            qwen4_indexer: Some(Qwen4QsaIndexer {
                index_qk_proj: dense_lin(&b, hidden, (idx_heads + 1) * idx_d, 154),
                q_layernorm: RmsNorm::from_host(&b, &HostTensor::zeros(vec![idx_d], DType::F32), 1e-6, true).unwrap(),
                k_layernorm: RmsNorm::from_host(&b, &HostTensor::zeros(vec![idx_d], DType::F32), 1e-6, true).unwrap(),
                n_heads: idx_heads,
                kv_heads: 1,
                head_dim: idx_d,
                compress_ratio: ratio,
                budget,
            }),
            micro_block_size: ratio,
            max_selected_blocks: budget / ratio,
            local_window_blocks: 1,
        };
        let rope = RopeTable::new(&b, 256, head_dim, 10000.0, 0.5).unwrap();
        let seq_len = 140usize;
        let x_all = b.upload(&det_host(vec![seq_len, hidden], 888, 0.4)).unwrap();

        // 1. Long-context tiled prefill (`seq_len = 140 > 16`, `budget = 64 >= 64`) on PagedKvCache
        //    vs Contiguous must be bit-exact (exercises Branch B tile_s=64 + gather_tokens_bnsd!).
        let mut st_paged = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 256, head_dim, DType::F32, KvCacheMode::Paged { block_size: 8 }).unwrap(),
            ratio,
        )
        .unwrap();
        let mut st_contig = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 256, head_dim, DType::F32, KvCacheMode::Contiguous).unwrap(),
            ratio,
        )
        .unwrap();
        let y_paged = b
            .download(&qsa.forward(&b, &x_all, &rope, 0, &mut st_paged).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let y_contig = b
            .download(&qsa.forward(&b, &x_all, &rope, 0, &mut st_contig).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(y_paged.iter().all(|v| v.is_finite()));
        assert_eq!(st_paged.qwen4_compressed_k.len(), seq_len / ratio);
        assert!(st_paged.qwen4_k_norm_w.is_some());
        assert!(
            max_abs_err(&y_paged, &y_contig) < 1e-6,
            "Tiled QSA Paged vs Contiguous mismatch: {}",
            max_abs_err(&y_paged, &y_contig)
        );

        // 2. Subsequent sparse S=1 decode (`total_kv_len = 141 > budget = 64`) Paged vs Contiguous exact!
        let x_next = b.upload(&det_host(vec![1, hidden], 999, 0.4)).unwrap();
        let yd_paged = b
            .download(&qsa.forward(&b, &x_next, &rope, seq_len, &mut st_paged).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let yd_contig = b
            .download(&qsa.forward(&b, &x_next, &rope, seq_len, &mut st_contig).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(max_abs_err(&yd_paged, &yd_contig) < 1e-6);

        // 3. Dense S=1 decode (`total_kv_len <= budget`) takes native `gqa_attention_decode_paged`
        //    on PagedKvCache and matches Contiguous bit-for-bit!
        let mut st_dp = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Paged { block_size: 4 }).unwrap(),
            ratio,
        )
        .unwrap();
        let mut st_dc = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Contiguous).unwrap(),
            ratio,
        )
        .unwrap();
        let x_prefix = b.slice_dim0(&x_all, 0, 10).unwrap();
        let _ = qsa.forward(&b, &x_prefix, &rope, 0, &mut st_dp).unwrap();
        let _ = qsa.forward(&b, &x_prefix, &rope, 0, &mut st_dc).unwrap();
        let x_s1 = b.slice_dim0(&x_all, 10, 1).unwrap();
        let o_dp = b
            .download(&qsa.forward(&b, &x_s1, &rope, 10, &mut st_dp).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let o_dc = b
            .download(&qsa.forward(&b, &x_s1, &rope, 10, &mut st_dc).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(max_abs_err(&o_dp, &o_dc) < 1e-6);
    }

    /// Reference CPU `f64` Qwen4 QSA Branch A scorer matching `modeling_qwen4_moe.py` verbatim.
    #[allow(clippy::too_many_arguments)]
    fn cpu_f64_qsa_branch_a_ref(
        b: &CpuMockBackend,
        qsa: &QsaSparseAttention,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        state: &QsaState,
    ) -> Vec<f32> {
        let idx = qsa.qwen4_indexer.as_ref().unwrap();
        let ratio = idx.compress_ratio;
        let idx_d = idx.head_dim;
        let group_budget = idx.budget / ratio;
        let seq_len = x.shape()[0];
        let (q_normed, _k_normed, _v_bsnd, gate_opt, idx_qk_opt) = qsa.project_pre(b, x).unwrap();
        let idx_qk = idx_qk_opt.unwrap();
        let (cos, sin) = rope.slice(b, start_pos, seq_len).unwrap();
        let q_rot = b.rope(&q_normed, &cos, &sin).unwrap();

        let qk_vals = b.download(&idx_qk).unwrap().to_f32_vec().unwrap();
        let q_idx_dim = idx.n_heads * idx_d;
        let qk_row_dim = q_idx_dim + idx.kv_heads * idx_d;
        let mut q_raw_flat = Vec::with_capacity(seq_len * q_idx_dim);
        for t in 0..seq_len {
            let base = t * qk_row_dim;
            q_raw_flat.extend_from_slice(&qk_vals[base..base + q_idx_dim]);
        }
        let q_raw = b
            .upload(&HostTensor::from_f32(vec![1, seq_len, idx.n_heads, idx_d], &q_raw_flat, DType::F32).unwrap())
            .unwrap();
        let q_norm = idx.q_layernorm.forward(b, &q_raw).unwrap();
        let q_idx_rot = b.rope(&q_norm, &cos, &sin).unwrap();
        let q_idx_vals = b.download(&q_idx_rot).unwrap().to_f32_vec().unwrap();

        let num_comp = state.qwen4_compressed_k.len();
        let n_h = qsa.attn.num_heads;
        let n_kv = qsa.attn.num_kv_heads;
        let d = qsa.attn.head_dim;
        let q_tok_2d = b.reshape(&q_rot, &[seq_len, n_h * d]).unwrap();
        let inv_sqrt = 1.0f64 / (idx_d as f64).sqrt();
        let cmp_score = |a: &(usize, f64), c: &(usize, f64)| {
            c.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&c.0))
        };

        let out_bsnd = b.alloc(&[1, seq_len, n_h, d], DType::F32).unwrap();
        for t in 0..seq_len {
            let q_pos = start_pos + t;
            let query_count = q_pos + 1;
            let complete_for_q = (query_count / ratio).min(num_comp);
            let selected_groups: Vec<usize> = if complete_for_q <= group_budget {
                (0..complete_for_q).collect()
            } else {
                let mut scored: Vec<(usize, f64)> = (0..complete_for_q)
                    .map(|g| {
                        let ck = &state.qwen4_compressed_k[g];
                        let mut sum_relu = 0.0f64;
                        for h in 0..idx.n_heads {
                            let q_off = (t * idx.n_heads + h) * idx_d;
                            let dot: f64 = q_idx_vals[q_off..q_off + idx_d]
                                .iter()
                                .zip(ck.iter())
                                .map(|(&qv, &kv)| (qv as f64) * (kv as f64))
                                .sum();
                            if dot > 0.0 {
                                sum_relu += dot;
                            }
                        }
                        (g, sum_relu * inv_sqrt)
                    })
                    .collect();
                if group_budget > 0 && group_budget < scored.len() {
                    scored.select_nth_unstable_by(group_budget - 1, cmp_score);
                }
                let mut top: Vec<usize> = scored.iter().take(group_budget).map(|&(g, _)| g).collect();
                top.sort_unstable();
                top
            };
            let tail_start = complete_for_q * ratio;
            let tail_len = if tail_start <= q_pos {
                query_count - tail_start
            } else {
                0
            };
            let mut toks = Vec::with_capacity(selected_groups.len() * ratio + tail_len);
            for &g in &selected_groups {
                toks.extend((g * ratio)..((g + 1) * ratio));
            }
            toks.extend(tail_start..(tail_start + tail_len));
            let (k_sel, v_sel) = state.kv.gather_tokens_bnsd(b, &toks).unwrap();
            let q_row = b.slice_dim0(&q_tok_2d, t, 1).unwrap();
            let q_step = b.reshape(&q_row, &[1, n_h, 1, d]).unwrap();
            let o_bnsd = b
                .gqa_attention_decode(&q_step, &k_sel, &v_sel, n_h, n_kv, toks.len(), qsa.attn.scale)
                .unwrap();
            let o_bsnd = b.reshape(&o_bnsd, &[1, 1, n_h, d]).unwrap();
            b.copy_slice(&out_bsnd, t * n_h * d, &o_bsnd, 0, n_h * d).unwrap();
        }
        let y = qsa.project_post(b, &out_bsnd, gate_opt.as_ref()).unwrap();
        b.download(&y).unwrap().to_f32_vec().unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    fn make_test_qwen4_qsa(
        b: &CpuMockBackend,
        hidden: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        idx_heads: usize,
        idx_d: usize,
        ratio: usize,
        budget: usize,
        seed_base: u64,
    ) -> QsaSparseAttention {
        QsaSparseAttention {
            attn: GqaAttention {
                q_proj: dense_lin(b, hidden, 2 * heads * head_dim, seed_base),
                k_proj: dense_lin(b, hidden, kv_heads * head_dim, seed_base + 1),
                v_proj: dense_lin(b, hidden, kv_heads * head_dim, seed_base + 2),
                o_proj: dense_lin(b, heads * head_dim, hidden, seed_base + 3),
                q_norm: Some(ones_norm(b, head_dim)),
                k_norm: Some(ones_norm(b, head_dim)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                attn_output_gate: true,
                scale: 1.0 / (head_dim as f64).sqrt(),
            },
            indexer_proj: None,
            qwen4_indexer: Some(Qwen4QsaIndexer {
                index_qk_proj: dense_lin(b, hidden, (idx_heads + 1) * idx_d, seed_base + 4),
                q_layernorm: RmsNorm::from_host(
                    b,
                    &HostTensor::zeros(vec![idx_d], DType::F32),
                    1e-6,
                    true,
                )
                .unwrap(),
                k_layernorm: RmsNorm::from_host(
                    b,
                    &HostTensor::zeros(vec![idx_d], DType::F32),
                    1e-6,
                    true,
                )
                .unwrap(),
                n_heads: idx_heads,
                kv_heads: 1,
                head_dim: idx_d,
                compress_ratio: ratio,
                budget,
            }),
            micro_block_size: ratio,
            max_selected_blocks: budget / ratio,
            local_window_blocks: 1,
        }
    }

    #[test]
    fn qwen4_qsa_on_npu_branch_a_growth_reference_and_rollback_parity() {
        use crate::state::prefix_cache::PrefixSnapshot;
        use crate::state::{LayerState, ModelState};

        let b = CpuMockBackend::new(DType::F32);
        let (hidden, heads, kv_heads, head_dim) = (16, 4, 2, 8);
        let (idx_heads, idx_d, ratio, budget) = (4, 8, 4, 64);
        let max_seq = 1280usize;

        let qsa = make_test_qwen4_qsa(&b, hidden, heads, kv_heads, head_dim, idx_heads, idx_d, ratio, budget, 310);
        let rope = RopeTable::new(&b, max_seq, head_dim, 10000.0, 0.5).unwrap();
        let x_all = b.upload(&det_host(vec![1100, hidden], 4141, 0.45)).unwrap();

        let mut st = QsaState::new(
            LayerKvCache::new(&b, kv_heads, max_seq, head_dim, DType::F32, KvCacheMode::Paged { block_size: 16 }).unwrap(),
            ratio,
        )
        .unwrap();

        // 1. Prefill to 317 tokens (79 complete groups + 1 tail token -> kv_len=317, cap=256).
        let _ = qsa.forward(&b, &b.slice_dim0(&x_all, 0, 317).unwrap(), &rope, 0, &mut st).unwrap();
        assert_eq!(st.qwen4_compressed_k.len(), 79);
        assert_eq!(st.qwen4_comp_k_dev_len, 79);
        assert_eq!(st.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[256, idx_d]);

        // S=1 decode at kv_len=318 (on-NPU linear_nt Branch A) vs exact CPU f64 reference.
        let x_317 = b.slice_dim0(&x_all, 317, 1).unwrap();
        let y_317 = b.download(&qsa.forward(&b, &x_317, &rope, 317, &mut st).unwrap()).unwrap().to_f32_vec().unwrap();
        let y_317_ref = cpu_f64_qsa_branch_a_ref(&b, &qsa, &x_317, &rope, 317, &st);
        assert!(
            max_abs_err(&y_317, &y_317_ref) < 1e-5,
            "Branch A S=1 at kv=318 err={}",
            max_abs_err(&y_317, &y_317_ref)
        );

        // S=3 MTP batch at start_pos=318 (kv_len=321, crossing group 80 mid-batch: tests strict causality!).
        let x_318_3 = b.slice_dim0(&x_all, 318, 3).unwrap();
        let y_318_3 = b.download(&qsa.forward(&b, &x_318_3, &rope, 318, &mut st).unwrap()).unwrap().to_f32_vec().unwrap();
        let y_318_3_ref = cpu_f64_qsa_branch_a_ref(&b, &qsa, &x_318_3, &rope, 318, &st);
        assert_eq!(st.qwen4_compressed_k.len(), 80);
        assert_eq!(st.qwen4_comp_k_dev_len, 80);
        assert!(
            max_abs_err(&y_318_3, &y_318_3_ref) < 1e-5,
            "Branch A S=3 at kv=321 err={}",
            max_abs_err(&y_318_3, &y_318_3_ref)
        );

        // 2. Grow past initial 256-group capacity (`1040` tokens = `260` groups -> cap grows 256 -> 512!).
        let _ = qsa.forward(&b, &b.slice_dim0(&x_all, 321, 719).unwrap(), &rope, 321, &mut st).unwrap();
        assert_eq!(st.kv.seq_len(), 1040);
        assert_eq!(st.qwen4_compressed_k.len(), 260);
        assert_eq!(st.qwen4_comp_k_dev_len, 260);
        assert_eq!(st.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[512, idx_d]);

        // Verify S=1 (pos 1040) & S=3 (pos 1041..1044, crossing group 261) after 256->512 growth!
        let snap_1040 = st.snapshot_indexer();
        let x_1040 = b.slice_dim0(&x_all, 1040, 1).unwrap();
        let y_1040 = b.download(&qsa.forward(&b, &x_1040, &rope, 1040, &mut st).unwrap()).unwrap().to_f32_vec().unwrap();
        let y_1040_ref = cpu_f64_qsa_branch_a_ref(&b, &qsa, &x_1040, &rope, 1040, &st);
        assert!(max_abs_err(&y_1040, &y_1040_ref) < 1e-5);

        let x_1041_3 = b.slice_dim0(&x_all, 1041, 3).unwrap();
        let y_1041_3 = b.download(&qsa.forward(&b, &x_1041_3, &rope, 1041, &mut st).unwrap()).unwrap().to_f32_vec().unwrap();
        let y_1041_3_ref = cpu_f64_qsa_branch_a_ref(&b, &qsa, &x_1041_3, &rope, 1041, &st);
        assert_eq!(st.qwen4_compressed_k.len(), 261);
        assert_eq!(st.qwen4_comp_k_dev_len, 261);
        assert!(max_abs_err(&y_1041_3, &y_1041_3_ref) < 1e-5);

        // 3. Verify `truncate` invalidates trailing device rows cleanly (no stale group leak!).
        let _ = qsa.forward(&b, &b.slice_dim0(&x_all, 1044, 8).unwrap(), &rope, 1044, &mut st).unwrap();
        assert_eq!(st.qwen4_compressed_k.len(), 263);
        assert_eq!(st.qwen4_comp_k_dev_len, 263);
        st.truncate(1040);
        assert_eq!(st.qwen4_compressed_k.len(), 260);
        assert_eq!(st.qwen4_comp_k_dev_len, 260);

        let x_alt = b.upload(&det_host(vec![5, hidden], 9090, 0.7)).unwrap();
        let y_after_trunc = b
            .download(&qsa.forward(&b, &b.slice_dim0(&x_alt, 0, 4).unwrap(), &rope, 1040, &mut st).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let y_after_trunc_s1 = b
            .download(&qsa.forward(&b, &b.slice_dim0(&x_alt, 4, 1).unwrap(), &rope, 1044, &mut st).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let y_after_trunc_s1_ref = cpu_f64_qsa_branch_a_ref(&b, &qsa, &b.slice_dim0(&x_alt, 4, 1).unwrap(), &rope, 1044, &st);
        assert!(max_abs_err(&y_after_trunc_s1, &y_after_trunc_s1_ref) < 1e-5);
        assert!(y_after_trunc.iter().all(|v| v.is_finite()));

        // 4. Verify `restore_indexer` retains `qwen4_comp_k_dev` slab with `len = 0` & matches clean forward after rollback!
        st.kv.truncate(1040);
        st.restore_indexer(&snap_1040);
        assert!(st.qwen4_comp_k_dev.is_some());
        assert_eq!(st.qwen4_comp_k_dev_len, 0);
        let y_1040_restored = b.download(&qsa.forward(&b, &x_1040, &rope, 1040, &mut st).unwrap()).unwrap().to_f32_vec().unwrap();
        assert!(
            max_abs_err(&y_1040, &y_1040_restored) < 1e-5,
            "restore_indexer mismatch: {}",
            max_abs_err(&y_1040, &y_1040_restored)
        );

        // 5. Verify `PrefixSnapshot::capture_from_state` + `restore_into_state` into a dirty QsaState!
        st.kv.truncate(1040);
        st.restore_indexer(&snap_1040);
        let mut ms_src = ModelState::new(vec![LayerState::Qsa(st)], max_seq);
        ms_src.set_seq_len(1040);
        let prefix_snap = PrefixSnapshot::capture_from_state(&b, &ms_src).unwrap();

        let mut st_dirty = QsaState::new(
            LayerKvCache::new(&b, kv_heads, max_seq, head_dim, DType::F32, KvCacheMode::Paged { block_size: 16 }).unwrap(),
            ratio,
        )
        .unwrap();
        // Pollute `st_dirty` with unrelated tokens so `st_dirty.qwen4_comp_k_dev` is non-empty & dirty.
        let x_dirty = b.upload(&det_host(vec![100, hidden], 7777, 0.9)).unwrap();
        let _ = qsa.forward(&b, &x_dirty, &rope, 0, &mut st_dirty).unwrap();
        assert!(st_dirty.qwen4_comp_k_dev.is_some());
        let mut ms_dst = ModelState::new(vec![LayerState::Qsa(st_dirty)], max_seq);
        ms_dst.set_seq_len(100);

        prefix_snap.restore_into_state(&b, &mut ms_dst).unwrap();
        let st_restored = ms_dst.layers[0].as_qsa_mut().unwrap();
        assert!(st_restored.qwen4_comp_k_dev.is_some());
        assert_eq!(st_restored.qwen4_comp_k_dev_len, 0);
        let y_1040_prefix = b
            .download(&qsa.forward(&b, &x_1040, &rope, 1040, st_restored).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(
            max_abs_err(&y_1040, &y_1040_prefix) < 1e-5,
            "PrefixSnapshot restore mismatch: {}",
            max_abs_err(&y_1040, &y_1040_prefix)
        );
    }

    #[test]
    fn qwen4_qsa_on_npu_branch_b_tiled_prefill_past_256_groups_parity() {
        let b = CpuMockBackend::new(DType::F32);
        let (hidden, heads, kv_heads, head_dim) = (16, 4, 2, 8);
        let (idx_heads, idx_d, ratio, budget) = (4, 8, 4, 64);
        let max_seq = 1280usize;

        let qsa = make_test_qwen4_qsa(&b, hidden, heads, kv_heads, head_dim, idx_heads, idx_d, ratio, budget, 420);
        let rope = RopeTable::new(&b, max_seq, head_dim, 10000.0, 0.5).unwrap();
        let x_all = b.upload(&det_host(vec![1080, hidden], 5252, 0.4)).unwrap();

        let mut st_paged = QsaState::new(
            LayerKvCache::new(&b, kv_heads, max_seq, head_dim, DType::F32, KvCacheMode::Paged { block_size: 16 }).unwrap(),
            ratio,
        )
        .unwrap();
        let mut st_contig = QsaState::new(
            LayerKvCache::new(&b, kv_heads, max_seq, head_dim, DType::F32, KvCacheMode::Contiguous).unwrap(),
            ratio,
        )
        .unwrap();

        // Prefill 1000 tokens (250 groups, within initial cap=256).
        let x_pre = b.slice_dim0(&x_all, 0, 1000).unwrap();
        let _ = qsa.forward(&b, &x_pre, &rope, 0, &mut st_paged).unwrap();
        let _ = qsa.forward(&b, &x_pre, &rope, 0, &mut st_contig).unwrap();
        assert_eq!(st_paged.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[256, idx_d]);
        assert_eq!(st_paged.qwen4_comp_k_dev_len, 250);

        // Prefill an 80-token chunk (`seq_len = 80 > 16`, two Branch B tiles: 64 + 16), crossing 256 -> 512!
        let x_chunk = b.slice_dim0(&x_all, 1000, 80).unwrap();
        let y_paged = b
            .download(&qsa.forward(&b, &x_chunk, &rope, 1000, &mut st_paged).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let y_contig = b
            .download(&qsa.forward(&b, &x_chunk, &rope, 1000, &mut st_contig).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(st_paged.qwen4_compressed_k.len(), 270);
        assert_eq!(st_paged.qwen4_comp_k_dev_len, 270);
        assert_eq!(st_paged.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[512, idx_d]);
        assert!(
            max_abs_err(&y_paged, &y_contig) < 1e-6,
            "Branch B Paged vs Contiguous err={}",
            max_abs_err(&y_paged, &y_contig)
        );

        // Verify Branch B output against independent exact CPU f64 tiled-union reference!
        let idx = qsa.qwen4_indexer.as_ref().unwrap();
        let group_budget = budget / ratio;
        let (q_normed, _, _, gate_opt, idx_qk_opt) = qsa.project_pre(&b, &x_chunk).unwrap();
        let (cos, sin) = rope.slice(&b, 1000, 80).unwrap();
        let q_rot = b.rope(&q_normed, &cos, &sin).unwrap();
        let qk_vals = b.download(idx_qk_opt.as_ref().unwrap()).unwrap().to_f32_vec().unwrap();
        let q_idx_dim = idx_heads * idx_d;
        let qk_row_dim = q_idx_dim + idx_d;
        let mut q_raw_flat = Vec::with_capacity(80 * q_idx_dim);
        for t in 0..80 {
            let base = t * qk_row_dim;
            q_raw_flat.extend_from_slice(&qk_vals[base..base + q_idx_dim]);
        }
        let q_raw = b
            .upload(&HostTensor::from_f32(vec![1, 80, idx_heads, idx_d], &q_raw_flat, DType::F32).unwrap())
            .unwrap();
        let q_idx_rot = b.rope(&idx.q_layernorm.forward(&b, &q_raw).unwrap(), &cos, &sin).unwrap();
        let q_idx_vals = b.download(&q_idx_rot).unwrap().to_f32_vec().unwrap();
        let inv_sqrt = 1.0f64 / (idx_d as f64).sqrt();
        let cmp_score = |a: &(usize, f64), c: &(usize, f64)| {
            c.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&c.0))
        };
        let q_tok_2d = b.reshape(&q_rot, &[80, heads * head_dim]).unwrap();
        let out_ref_bsnd = b.alloc(&[1, 80, heads, head_dim], DType::F32).unwrap();
        for &(tile_start, tile_len) in &[(0usize, 64usize), (64usize, 16usize)] {
            let tile_abs_start = 1000 + tile_start;
            let tile_abs_end = tile_abs_start + tile_len;
            let complete_before_tile = tile_abs_start / ratio;
            let mut selected_mask = vec![false; complete_before_tile];
            for local_t in 0..tile_len {
                let mut scored: Vec<(usize, f64)> = (0..complete_before_tile)
                    .map(|g| {
                        let ck = &st_paged.qwen4_compressed_k[g];
                        let mut sum_relu = 0.0f64;
                        for h in 0..idx_heads {
                            let q_off = ((tile_start + local_t) * idx_heads + h) * idx_d;
                            let dot: f64 = q_idx_vals[q_off..q_off + idx_d]
                                .iter()
                                .zip(ck.iter())
                                .map(|(&qv, &kv)| (qv as f64) * (kv as f64))
                                .sum();
                            if dot > 0.0 {
                                sum_relu += dot;
                            }
                        }
                        (g, sum_relu * inv_sqrt)
                    })
                    .collect();
                scored.select_nth_unstable_by(group_budget - 1, cmp_score);
                for &(g, _) in scored.iter().take(group_budget) {
                    selected_mask[g] = true;
                }
            }
            let mut union_toks = Vec::new();
            for (g, &keep) in selected_mask.iter().enumerate() {
                if keep {
                    union_toks.extend((g * ratio)..((g + 1) * ratio));
                }
            }
            union_toks.extend((complete_before_tile * ratio)..tile_abs_start);
            union_toks.extend(tile_abs_start..tile_abs_end);
            let (k_sel, v_sel) = st_paged.kv.gather_tokens_bnsd(&b, &union_toks).unwrap();
            let q_tile_bnsd = b
                .transpose_bsnd_to_bnsd(
                    &b.reshape(&b.slice_dim0(&q_tok_2d, tile_start, tile_len).unwrap(), &[1, tile_len, heads, head_dim])
                        .unwrap(),
                )
                .unwrap();
            let o_bnsd = b
                .gqa_attention_prefill(&q_tile_bnsd, &k_sel, &v_sel, heads, kv_heads, qsa.attn.scale)
                .unwrap();
            let o_bsnd = b.transpose_bnsd_to_bsnd(&o_bnsd).unwrap();
            b.copy_slice(
                &out_ref_bsnd,
                tile_start * heads * head_dim,
                &o_bsnd,
                0,
                tile_len * heads * head_dim,
            )
            .unwrap();
        }
        let y_ref = b
            .download(&qsa.project_post(&b, &out_ref_bsnd, gate_opt.as_ref()).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(
            max_abs_err(&y_paged, &y_ref) < 1e-5,
            "Branch B on-NPU linear_nt vs CPU f64 ref err={}",
            max_abs_err(&y_paged, &y_ref)
        );
    }

    #[test]
    fn split_pre_core_post_parity_all_mixers() {
        let b = CpuMockBackend::new(DType::F32);
        let (hidden, heads, kv_heads, head_dim) = (16, 4, 2, 8);
        let rope = RopeTable::new(&b, 256, head_dim, 10000.0, 0.5).unwrap();

        // 1. GatedDeltaNet: `forward` == `project_pre -> forward_core_from_pre -> project_post`
        let (nk, nv, dk, dv, conv_k) = (2, 4, 4, 4, 4);
        let conv_dim = 2 * nk * dk + nv * dv;
        let val_dim = nv * dv;
        for &sigmoid_gate in &[false, true] {
            let gdn = GatedDeltaNet {
                in_proj_qkv: dense_lin(&b, hidden, conv_dim, 600),
                in_proj_z: dense_lin(&b, hidden, val_dim, 601),
                in_proj_b: dense_lin(&b, hidden, nv, 602),
                in_proj_a: dense_lin(&b, hidden, nv, 603),
                conv1d_weight: b.upload_weight(&det_host(vec![conv_k, conv_dim], 604, 0.25)).unwrap(),
                conv1d_bias: None,
                neg_exp_a_log: GatedDeltaNet::build_neg_exp_a_log(&b, &det_host(vec![nv], 605, 0.3)).unwrap(),
                dt_bias: b.upload_weight(&det_host(vec![nv], 606, 0.2)).unwrap(),
                norm: ones_norm(&b, dv),
                out_proj: dense_lin(&b, val_dim, hidden, 607),
                num_k_heads: nk,
                num_v_heads: nv,
                head_k_dim: dk,
                head_v_dim: dv,
                conv_kernel_size: conv_k,
                output_gate_sigmoid: sigmoid_gate,
            };
            let mut st_ref = RecurrentState::new(&b, conv_dim, conv_k, nv, dk, dv, DType::F32).unwrap();
            let mut st_split = RecurrentState::new(&b, conv_dim, conv_k, nv, dk, dv, DType::F32).unwrap();

            for (step_idx, seq_len) in [6usize, 1, 1].into_iter().enumerate() {
                let x = b.upload(&det_host(vec![seq_len, hidden], 610 + step_idx as u64, 0.4)).unwrap();
                let y_ref = b.download(&gdn.forward(&b, &x, &mut st_ref).unwrap()).unwrap().to_f32_vec().unwrap();
                let (qkv, z_act, beta, g) = gdn.project_pre(&b, &x).unwrap();
                let o = gdn.forward_core_from_pre(&b, &qkv, &beta, &g, &mut st_split).unwrap();
                let y_split = b.download(&gdn.project_post(&b, &o, &z_act).unwrap()).unwrap().to_f32_vec().unwrap();
                assert_eq!(st_ref.seq_len, st_split.seq_len);
                assert!(max_abs_err(&y_ref, &y_split) < 1e-6);
            }
            let ssm_ref = b.download(&st_ref.ssm_state).unwrap().to_f32_vec().unwrap();
            let ssm_split = b.download(&st_split.ssm_state).unwrap().to_f32_vec().unwrap();
            assert!(max_abs_err(&ssm_ref, &ssm_split) < 1e-6);
        }

        // 2. GqaAttention: `forward` == `project_qkv_norm -> forward_core_from_qkv_with_mrope -> project_post`
        for &gated in &[false, true] {
            let q_out = if gated { 2 * heads * head_dim } else { heads * head_dim };
            let gqa = GqaAttention {
                q_proj: dense_lin(&b, hidden, q_out, 620),
                k_proj: dense_lin(&b, hidden, kv_heads * head_dim, 621),
                v_proj: dense_lin(&b, hidden, kv_heads * head_dim, 622),
                o_proj: dense_lin(&b, heads * head_dim, hidden, 623),
                q_norm: Some(ones_norm(&b, head_dim)),
                k_norm: Some(ones_norm(&b, head_dim)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                attn_output_gate: gated,
                scale: 1.0 / (head_dim as f64).sqrt(),
            };
            let mut kv_ref =
                LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Paged { block_size: 4 }).unwrap();
            let mut kv_split =
                LayerKvCache::new(&b, kv_heads, 64, head_dim, DType::F32, KvCacheMode::Paged { block_size: 4 }).unwrap();

            let mut pos = 0usize;
            for (step_idx, seq_len) in [5usize, 1, 1].into_iter().enumerate() {
                let x = b.upload(&det_host(vec![seq_len, hidden], 630 + step_idx as u64, 0.4)).unwrap();
                let y_ref = b
                    .download(&gqa.forward(&b, &x, &rope, pos, &mut kv_ref).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let (q, k, v, gate) = gqa.project_qkv_norm(&b, &x).unwrap();
                let attn = gqa
                    .forward_core_from_qkv_with_mrope(&b, &q, &k, &v, &rope, pos, None, &mut kv_split)
                    .unwrap();
                let y_split = b
                    .download(&gqa.project_post(&b, &attn, gate.as_ref()).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                assert!(max_abs_err(&y_ref, &y_split) < 1e-6);
                pos += seq_len;
            }
        }

        // 3. QsaSparseAttention: `forward` == `project_pre -> forward_core_from_pre(x_opt = None) -> project_post`
        let qsa = make_test_qwen4_qsa(&b, hidden, heads, kv_heads, head_dim, 4, 8, 4, 64, 640);
        let mut q_ref = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 256, head_dim, DType::F32, KvCacheMode::Paged { block_size: 8 }).unwrap(),
            4,
        )
        .unwrap();
        let mut q_split = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 256, head_dim, DType::F32, KvCacheMode::Paged { block_size: 8 }).unwrap(),
            4,
        )
        .unwrap();

        let mut pos = 0usize;
        // Covers dense prefill (S=10), sparse prefill crossing budget=64 (S=70), and sparse decode (S=1, S=1) with `x_opt = None`!
        for (step_idx, seq_len) in [10usize, 70, 1, 1].into_iter().enumerate() {
            let x = b.upload(&det_host(vec![seq_len, hidden], 650 + step_idx as u64, 0.4)).unwrap();
            let y_ref = b
                .download(&qsa.forward(&b, &x, &rope, pos, &mut q_ref).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let (q, k, v, gate, idx_qk) = qsa.project_pre(&b, &x).unwrap();
            let attn = qsa
                .forward_core_from_pre(
                    &b,
                    None, // proves zero `x` dependency once `idx_qk` is precomputed!
                    &q,
                    &k,
                    &v,
                    idx_qk.as_ref(),
                    &rope,
                    pos,
                    pos,
                    None,
                    &mut q_split,
                )
                .unwrap();
            let y_split = b
                .download(&qsa.project_post(&b, &attn, gate.as_ref()).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();
            assert!(
                max_abs_err(&y_ref, &y_split) < 1e-6,
                "QsaSparseAttention split parity failed at pos={pos}, S={seq_len}: err={}",
                max_abs_err(&y_ref, &y_split)
            );
            pos += seq_len;
        }
    }
}
