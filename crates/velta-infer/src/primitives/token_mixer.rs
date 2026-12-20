use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::tensor::{DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::norm::RmsNorm;
use crate::primitives::pos_emb::RopeTable;
use crate::state::{LayerKvCache, RecurrentState};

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
        let seq_len = q_normed.shape()[1];
        let (cos, sin) = rope.slice(backend, start_pos, seq_len)?;
        let q_rot = backend.rope(q_normed, &cos, &sin)?;
        let k_rot = backend.rope(k_normed, &cos, &sin)?;

        let attn_bsnd = match kv_cache {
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
                backend.transpose_bnsd_to_bsnd(&attn_bnsd)?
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
                    )?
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
                    backend.transpose_bnsd_to_bsnd(&attn_bnsd)?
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
                    backend.transpose_bnsd_to_bsnd(&attn_bnsd)?
                }
            }
        };

        let mut attn_flat =
            backend.reshape(&attn_bsnd, &[seq_len, self.num_heads * self.head_dim])?;

        if let Some(gate) = gate_opt {
            let sig = backend.sigmoid(gate)?;
            attn_flat = backend.mul(&attn_flat, &sig)?;
        }

        self.o_proj.forward(backend, &attn_flat)
    }

    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        rope: &RopeTable,
        start_pos: usize,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<BackendTensor> {
        let (q_normed, k_normed, v_bsnd, gate_opt) = self.project_qkv_norm(backend, x)?;
        self.forward_from_qkv(
            backend,
            &q_normed,
            &k_normed,
            &v_bsnd,
            gate_opt.as_ref(),
            rope,
            start_pos,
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
    /// `in_proj_qkv`, `in_proj_z -> silu`, `in_proj_b -> sigmoid`, `in_proj_a -> cast(F32) -> add(dt_bias) -> softplus -> mul(-exp(A_log))`.
    /// Returns `(qkv [S, C], z_silu [S, Vdim], beta [S, Nv], g [S, Nv] F32)`.
    pub fn project_pre(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
    ) -> InferResult<(BackendTensor, BackendTensor, BackendTensor, BackendTensor)> {
        let qkv = self.in_proj_qkv.forward(backend, x)?;
        let z = self.in_proj_z.forward(backend, x)?;
        let z_silu = backend.silu(&z)?;
        let b_raw = self.in_proj_b.forward(backend, x)?;
        let beta = backend.sigmoid(&b_raw)?;
        let a_raw = self.in_proj_a.forward(backend, x)?;
        let a_f32 = backend.cast(&a_raw, DType::F32)?;
        let a_dt = backend.add(&a_f32, &self.dt_bias)?;
        let sp = backend.softplus(&a_dt, 1.0, 20.0)?;
        let g = backend.mul(&sp, &self.neg_exp_a_log)?;
        Ok((qkv, z_silu, beta, g))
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
        if !self.num_v_heads.is_multiple_of(self.num_k_heads) {
            return Err(InferError::Config(format!(
                "linear_num_value_heads ({}) not divisible by linear_num_key_heads ({})",
                self.num_v_heads, self.num_k_heads
            )));
        }
        let seq_len = qkv.shape()[0];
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

        let o_norm = self.norm.forward(backend, &o)?;
        let o_flat = backend.reshape(&o_norm, &[seq_len, value_dim])?;
        let gated = backend.mul(&o_flat, z_silu)?;
        self.out_proj.forward(backend, &gated)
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
