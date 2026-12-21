use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::error::{InferError, InferResult};
use crate::primitives::channel_mixer::{ChannelMixer, SwiGluMlp};
use crate::primitives::hyper_conn::HyperConnection;
use crate::primitives::norm::RmsNorm;
use crate::primitives::pos_emb::RopeTable;
use crate::primitives::token_mixer::{GqaAttention, QsaSparseAttention};
use crate::state::{LayerKvCache, QsaState};

/// Module #6: Native Multi-Token Prediction (`MtpDraftHead`) matching Qwen3.5 / Qwen4 / DeepSeek-V3
/// `mtp.*` checkpoint weights:
///
/// 1. `pre_fc_norm_embedding` (`mtp.pre_fc_norm_embedding.weight`) on `embed(next_token)` `[1, H]`
/// 2. `pre_fc_norm_hidden` (`mtp.pre_fc_norm_hidden.weight`) on `prev_hidden` `[1, H]`
/// 3. Concat `[norm(embed); norm(hidden)]` (`[1, 2*H]`) -> `eh_proj` (`mtp.fc.weight`) -> `[1, H]`
/// 4. Single lightweight Transformer block (`mtp.layers.0.*`): `layer_norm1 -> attn -> layer_norm2+add -> mlp -> add`
/// 5. `final_norm` (`mtp.norm.weight`) -> shared `lm_head` -> draft logits `[1, V]`
#[derive(Clone)]
pub struct MtpDraftHead {
    pub pre_fc_norm_embedding: RmsNorm,
    pub pre_fc_norm_hidden: RmsNorm,
    pub eh_proj: LinearWeight,
    pub layer_norm1: RmsNorm,
    pub attn: GqaAttention,
    pub layer_norm2: RmsNorm,
    pub mlp: SwiGluMlp,
    pub final_norm: RmsNorm,
}

impl MtpDraftHead {
    /// Execute one speculative MTP draft step at sequence position `pos`, returning
    /// `(new_hidden [1, H], draft_logits [1, V])`.
    ///
    /// Returning `new_hidden` lets the caller chain `K >= 1` recursive speculative steps
    /// while sharing the base model's `embed_tokens` and `lm_head` with zero extra HBM!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step(
        &self,
        backend: &dyn OpBackend,
        prev_hidden_1h: &BackendTensor,
        next_token_embed_1h: &BackendTensor,
        lm_head: &LinearWeight,
        rope: &RopeTable,
        pos: usize,
        kv_cache: &mut LayerKvCache,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let h_sh = prev_hidden_1h.shape();
        let e_sh = next_token_embed_1h.shape();
        if h_sh.len() != 2 || e_sh.len() != 2 || h_sh[0] != 1 || e_sh[0] != 1 || h_sh[1] != e_sh[1]
        {
            return Err(InferError::Shape(format!(
                "MtpDraftHead::draft_step expects [1, H] inputs, got hidden={h_sh:?}, embed={e_sh:?}"
            )));
        }
        let hidden_size = h_sh[1];
        if self.eh_proj.in_features() != 2 * hidden_size || self.eh_proj.out_features() != hidden_size
        {
            return Err(InferError::Shape(format!(
                "MtpDraftHead eh_proj dims {}x{} incompatible with hidden_size={hidden_size}",
                self.eh_proj.in_features(),
                self.eh_proj.out_features()
            )));
        }

        // 1. Pre-FC RMSNorm on embedding & previous hidden state, then on-device concat `[1, 2*H]`.
        let normed_embed = self
            .pre_fc_norm_embedding
            .forward(backend, next_token_embed_1h)?;
        let normed_hidden = self.pre_fc_norm_hidden.forward(backend, prev_hidden_1h)?;

        let concat = backend.alloc(&[1, 2 * hidden_size], prev_hidden_1h.dtype())?;
        backend.copy_slice(&concat, 0, &normed_embed, 0, hidden_size)?;
        backend.copy_slice(&concat, hidden_size, &normed_hidden, 0, hidden_size)?;

        // 2. Project `[1, 2*H] -> [1, H]` (`mtp.fc`)
        let h_proj = self.eh_proj.forward(backend, &concat)?;

        // 3. Single MTP Transformer decoder layer (`mtp.layers.0.*`)
        let normed1 = self.layer_norm1.forward(backend, &h_proj)?;
        let attn_out = self
            .attn
            .forward(backend, &normed1, rope, pos, kv_cache)?;
        let (normed2, residual_mid) = self
            .layer_norm2
            .forward_add(backend, &h_proj, &attn_out)?;
        let mlp_out = self.mlp.forward(backend, &normed2)?;
        let new_hidden = backend.add(&residual_mid, &mlp_out)?;

        // 4. Final norm + shared `lm_head` -> draft logits `[1, V]`
        let final_h = self.final_norm.forward(backend, &new_hidden)?;
        let draft_logits = lm_head.forward(backend, &final_h)?;

        Ok((new_hidden, draft_logits))
    }
}

/// Official Qwen4 Hyper-Connection Multi-Token Prediction draft head (`Qwen4ExpForCausalLMMTP`,
/// ref `ref_sglang_qwen4_exp_mtp.py:80-123`):
///
/// 1. `pre_fc_norm_embedding` (`[H]`, `1+w`) -> `fc_embedding` (`[H, H]`) on `next_token_embed`
/// 2. Full-width `pre_fc_norm_hidden` (`[hc*H]`, `1+w`, NOT grouped!) -> reshape `[hc, H]` -> `fc_hidden` (`[H, H]`)
/// 3. Shared residual fusion: `reshape(e [1, H] + h_proj [hc, H], [1, hc*H])`
/// 4. Single Qwen4 HC decoder block (`attn_hc -> QsaSparseAttention -> combine -> mlp_hc -> ChannelMixer -> combine`)
/// 5. Final `hyper_connection_mixer` (`use_combine = false`) -> shared `lm_head` -> draft logits `[1, V]`
#[derive(Clone)]
pub struct Qwen4MtpDraftHead {
    pub pre_fc_norm_embedding: RmsNorm,
    pub pre_fc_norm_hidden: RmsNorm,
    pub fc_embedding: LinearWeight,
    pub fc_hidden: LinearWeight,
    pub attn_hc: HyperConnection,
    pub attn: QsaSparseAttention,
    pub mlp_hc: HyperConnection,
    pub mlp: ChannelMixer,
    pub hyper_connection_mixer: HyperConnection,
    pub hc_count: usize,
    pub hidden_size: usize,
}

impl Qwen4MtpDraftHead {
    /// Exact `_fuse_residual_linear_shared` fusion (`ref_sglang_qwen4_exp_mtp.py:112-123`):
    /// maps `prev_hc_hidden [S, hc*H]` and `next_token_embed [S, H]` to fused HC stream `[S, hc*H]`.
    pub fn fuse_inputs(
        &self,
        backend: &dyn OpBackend,
        prev_hc_hidden: &BackendTensor,
        next_token_embed: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let h_sh = prev_hc_hidden.shape();
        let e_sh = next_token_embed.shape();
        let hc_width = self.hc_count * self.hidden_size;
        if h_sh.len() != 2
            || e_sh.len() != 2
            || h_sh[0] != e_sh[0]
            || h_sh[1] != hc_width
            || e_sh[1] != self.hidden_size
        {
            return Err(InferError::Shape(format!(
                "Qwen4MtpDraftHead::fuse_inputs expects hidden=[S, {hc_width}] & embed=[S, {}], got {h_sh:?} & {e_sh:?}",
                self.hidden_size
            )));
        }
        let s = h_sh[0];
        let norm_e = self.pre_fc_norm_embedding.forward(backend, next_token_embed)?;
        let e = self.fc_embedding.forward(backend, &norm_e)?;
        let e3 = backend.reshape(&e, &[s, 1, self.hidden_size])?;

        let norm_h = self.pre_fc_norm_hidden.forward(backend, prev_hc_hidden)?;
        let h_view = backend.reshape(&norm_h, &[s * self.hc_count, self.hidden_size])?;
        let h_proj = self.fc_hidden.forward(backend, &h_view)?;
        let h3 = backend.reshape(&h_proj, &[s, self.hc_count, self.hidden_size])?;

        let fused3 = backend.add(&e3, &h3)?;
        backend.reshape(&fused3, &[s, hc_width])
    }

    /// Execute one speculative Qwen4 HC-MTP draft step at position `pos`, returning
    /// `(next_hc_hidden [1, hc*H], draft_logits [1, V])`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step(
        &self,
        backend: &dyn OpBackend,
        prev_hc_hidden_1_4h: &BackendTensor,
        next_token_embed_1h: &BackendTensor,
        lm_head: &LinearWeight,
        rope: &RopeTable,
        pos: usize,
        qsa_state: &mut QsaState,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        if prev_hc_hidden_1_4h.shape()[0] != 1 || next_token_embed_1h.shape()[0] != 1 {
            return Err(InferError::Shape(format!(
                "Qwen4MtpDraftHead::draft_step expects S=1, got hidden={:?}, embed={:?}",
                prev_hc_hidden_1_4h.shape(),
                next_token_embed_1h.shape()
            )));
        }
        let fused = self.fuse_inputs(backend, prev_hc_hidden_1_4h, next_token_embed_1h)?;

        let (attn_in, attn_inj_opt) = self.attn_hc.pre_block(backend, &fused)?;
        let attn_inj = attn_inj_opt.ok_or_else(|| {
            InferError::Config("Qwen4MtpDraftHead attn_hc missing block_inject_weight".into())
        })?;
        let attn_out = self.attn.forward_with_rope_pos(
            backend,
            &attn_in,
            rope,
            qsa_state.kv.seq_len(),
            pos,
            None,
            qsa_state,
        )?;
        let after_attn = self.attn_hc.combine(backend, &fused, &attn_out, &attn_inj)?;

        let (mlp_in, mlp_inj_opt) = self.mlp_hc.pre_block(backend, &after_attn)?;
        let mlp_inj = mlp_inj_opt.ok_or_else(|| {
            InferError::Config("Qwen4MtpDraftHead mlp_hc missing block_inject_weight".into())
        })?;
        let mlp_out = self.mlp.forward(backend, &mlp_in)?;
        let next_hc_hidden = self.mlp_hc.combine(backend, &after_attn, &mlp_out, &mlp_inj)?;

        let mixed = self.hyper_connection_mixer.final_mix(backend, &next_hc_hidden)?;
        let draft_logits = lm_head.forward(backend, &mixed)?;
        Ok((next_hc_hidden, draft_logits))
    }
}

/// Result of verifying a batch of `K` speculative draft tokens against `K + 1` target logit rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeOutcome {
    /// Emitted verified tokens (always length `1..=K+1`): accepted draft prefix plus either the
    /// target correction token (on first mismatch) or the target bonus token (when all `K` match).
    pub accepted_tokens: Vec<u32>,
    /// Number of proposed draft tokens accepted (`0..=num_draft_proposed`).
    pub num_draft_accepted: usize,
    /// Number of draft tokens proposed (`K`).
    pub num_draft_proposed: usize,
}

impl SpeculativeOutcome {
    /// Fraction of proposed draft tokens accepted (`0.0..=1.0`; `1.0` if `num_draft_proposed == 0`).
    pub fn acceptance_rate(&self) -> f64 {
        if self.num_draft_proposed == 0 {
            1.0
        } else {
            (self.num_draft_accepted as f64) / (self.num_draft_proposed as f64)
        }
    }
}

/// Mathematically **lossless** greedy speculative verification:
///
/// Given `K` proposed `draft_tokens = [d_0, ..., d_{K-1}]` and `K + 1` target logit rows
/// `target_logits_rows[0..=K]` produced by one batched target forward pass over
/// `[prev_tok, d_0, ..., d_{K-1}]`:
/// - Row `i` (`0 <= i < K`) predicts the token after `d_{i-1}` (or `prev_tok` for `i == 0`).
/// - If `argmax(target_logits_rows[i]) == d_i`, accept `d_i` and continue.
/// - On the first mismatch, emit `argmax(target_logits_rows[i])` as the exact target correction
///   token and stop immediately.
/// - If all `K` drafts match, also emit the bonus token `argmax(target_logits_rows[K])`.
///
/// By induction, the emitted token sequence is **100% bit-identical** to standard 1-token
/// autoregressive greedy decoding regardless of draft quality.
pub fn verify_greedy_drafts(
    draft_tokens: &[u32],
    target_logits_rows: &[Vec<f32>],
) -> SpeculativeOutcome {
    let k = draft_tokens.len();
    if target_logits_rows.is_empty() {
        return SpeculativeOutcome {
            accepted_tokens: Vec::new(),
            num_draft_accepted: 0,
            num_draft_proposed: k,
        };
    }

    let mut accepted_tokens = Vec::with_capacity(k + 1);
    let mut num_draft_accepted = 0usize;

    for (&draft_tok, logits_row) in draft_tokens.iter().zip(target_logits_rows.iter()) {
        let target_tok = argmax_slice(logits_row);
        accepted_tokens.push(target_tok);
        if target_tok == draft_tok {
            num_draft_accepted += 1;
        } else {
            return SpeculativeOutcome {
                accepted_tokens,
                num_draft_accepted,
                num_draft_proposed: k,
            };
        }
    }

    // All `K` drafts matched -> emit the bonus token from row `K` if present.
    if num_draft_accepted == k && target_logits_rows.len() > k {
        let bonus_tok = argmax_slice(&target_logits_rows[k]);
        accepted_tokens.push(bonus_tok);
    }

    SpeculativeOutcome {
        accepted_tokens,
        num_draft_accepted,
        num_draft_proposed: k,
    }
}

/// Convert raw logits to a normalized probability distribution at `temperature` (exact FP64 softmax;
/// one-hot argmax when `temperature <= 0.0`).
pub fn logits_to_probs(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    if temperature <= 0.0 {
        let mut one_hot = vec![0.0f32; logits.len()];
        one_hot[argmax_slice(logits) as usize] = 1.0;
        return one_hot;
    }
    let inv_t = 1.0 / (temperature as f64);
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let s = (x as f64) * inv_t;
        if s > max_v {
            max_v = s;
        }
    }
    let mut probs = vec![0.0f64; logits.len()];
    let mut sum = 0.0f64;
    for (dst, &x) in probs.iter_mut().zip(logits.iter()) {
        let e = ((x as f64) * inv_t - max_v).exp();
        *dst = e;
        sum += e;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    probs.into_iter().map(|p| (p * inv_sum) as f32).collect()
}

/// Standard Leviathan / Chen **lossless** speculative rejection sampling with deterministic PRNG:
///
/// - For each draft token `d_i` (`0 <= i < K`), accept with probability `min(1, p_i[d_i] / q_i[d_i])`.
/// - On first rejection, sample the correction token from the normalized residual distribution
///   `r[v] = max(0, p_i[v] - q_i[v]) / Z` (falling back to `p_i` if `Z <= 0`).
/// - If all `K` drafts are accepted, sample the bonus token from `target_probs_rows[K]`.
///
/// The resulting token distribution is mathematically identical to sampling directly from `p`.
pub fn verify_sampled_drafts(
    draft_tokens: &[u32],
    draft_probs_rows: &[Vec<f32>],
    target_probs_rows: &[Vec<f32>],
    seed: u64,
) -> InferResult<SpeculativeOutcome> {
    let k = draft_tokens.len();
    if draft_probs_rows.len() != k {
        return Err(InferError::Shape(format!(
            "verify_sampled_drafts: draft_probs_rows len {} != draft_tokens len {k}",
            draft_probs_rows.len()
        )));
    }
    if target_probs_rows.len() < k + 1 {
        return Err(InferError::Shape(format!(
            "verify_sampled_drafts: target_probs_rows len {} < k + 1 ({})",
            target_probs_rows.len(),
            k + 1
        )));
    }

    let mut rng = DeterministicRng::new(seed);
    let mut accepted_tokens = Vec::with_capacity(k + 1);
    let mut num_draft_accepted = 0usize;

    for (i, (&draft_tok, (q_row, p_row))) in draft_tokens
        .iter()
        .zip(draft_probs_rows.iter().zip(target_probs_rows.iter()))
        .enumerate()
    {
        let d = draft_tok as usize;
        if q_row.len() != p_row.len() || d >= p_row.len() {
            return Err(InferError::Shape(format!(
                "verify_sampled_drafts: step {i} vocab mismatch q={}, p={}, draft_tok={d}",
                q_row.len(),
                p_row.len()
            )));
        }
        let p_d = (p_row[d] as f64).max(0.0);
        let q_d = (q_row[d] as f64).max(0.0);
        let accept_prob = if q_d <= 0.0 {
            if p_d > 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            (p_d / q_d).min(1.0)
        };

        if rng.next_f64() < accept_prob {
            accepted_tokens.push(draft_tok);
            num_draft_accepted += 1;
        } else {
            // Sample from residual distribution `(p - q)_+ / Z`
            let mut residual = Vec::with_capacity(p_row.len());
            let mut z = 0.0f64;
            for (&p_v, &q_v) in p_row.iter().zip(q_row.iter()) {
                let diff = ((p_v as f64).max(0.0) - (q_v as f64).max(0.0)).max(0.0);
                residual.push(diff);
                z += diff;
            }
            let corr_tok = if z > 0.0 {
                sample_categorical(&residual, z, rng.next_f64())
            } else {
                let p_f64: Vec<f64> = p_row.iter().map(|&x| (x as f64).max(0.0)).collect();
                let p_sum: f64 = p_f64.iter().sum();
                sample_categorical(&p_f64, p_sum, rng.next_f64())
            };
            accepted_tokens.push(corr_tok);
            return Ok(SpeculativeOutcome {
                accepted_tokens,
                num_draft_accepted,
                num_draft_proposed: k,
            });
        }
    }

    // All `K` drafts accepted -> sample bonus token from `target_probs_rows[k]`
    let bonus_row: Vec<f64> = target_probs_rows[k]
        .iter()
        .map(|&x| (x as f64).max(0.0))
        .collect();
    let bonus_sum: f64 = bonus_row.iter().sum();
    let bonus_tok = sample_categorical(&bonus_row, bonus_sum, rng.next_f64());
    accepted_tokens.push(bonus_tok);

    Ok(SpeculativeOutcome {
        accepted_tokens,
        num_draft_accepted,
        num_draft_proposed: k,
    })
}

fn argmax_slice(row: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn sample_categorical(weights: &[f64], total: f64, u: f64) -> u32 {
    if weights.is_empty() {
        return 0;
    }
    if total <= 0.0 {
        return 0;
    }
    let target = (u.clamp(0.0, 1.0 - f64::EPSILON)) * total;
    let mut cum = 0.0f64;
    let mut last_nonzero = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            last_nonzero = i;
            cum += w;
            if cum > target {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

/// Deterministic xorshift64* PRNG for reproducible speculative rejection sampling.
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        if x == 0 {
            x = 0xD1B5_4A32_D192_ED03;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{DType, HostTensor};
    use crate::state::KvCacheMode;

    fn det_host(shape: Vec<usize>, seed: u64, scale: f32) -> HostTensor {
        let n: usize = shape.iter().product();
        let mut rng = DeterministicRng::new(seed);
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            vals.push(((rng.next_f64() as f32) * 2.0 - 1.0) * scale);
        }
        HostTensor::from_f32(shape, &vals, DType::F32).unwrap()
    }

    fn ones_norm(backend: &dyn OpBackend, dim: usize) -> RmsNorm {
        let w = HostTensor::from_f32(vec![dim], &vec![1.0f32; dim], DType::F32).unwrap();
        RmsNorm::from_host(backend, &w, 1e-6, false).unwrap()
    }

    fn build_tiny_mtp_head(
        backend: &dyn OpBackend,
        hidden: usize,
        inter: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> MtpDraftHead {
        MtpDraftHead {
            pre_fc_norm_embedding: ones_norm(backend, hidden),
            pre_fc_norm_hidden: ones_norm(backend, hidden),
            eh_proj: LinearWeight::dense(
                backend
                    .upload_weight(&det_host(vec![2 * hidden, hidden], 11, 0.25))
                    .unwrap(),
                2 * hidden,
                hidden,
                None,
            ),
            layer_norm1: ones_norm(backend, hidden),
            attn: GqaAttention {
                q_proj: LinearWeight::dense(
                    backend
                        .upload_weight(&det_host(vec![hidden, heads * head_dim], 12, 0.25))
                        .unwrap(),
                    hidden,
                    heads * head_dim,
                    None,
                ),
                k_proj: LinearWeight::dense(
                    backend
                        .upload_weight(&det_host(vec![hidden, kv_heads * head_dim], 13, 0.25))
                        .unwrap(),
                    hidden,
                    kv_heads * head_dim,
                    None,
                ),
                v_proj: LinearWeight::dense(
                    backend
                        .upload_weight(&det_host(vec![hidden, kv_heads * head_dim], 14, 0.25))
                        .unwrap(),
                    hidden,
                    kv_heads * head_dim,
                    None,
                ),
                o_proj: LinearWeight::dense(
                    backend
                        .upload_weight(&det_host(vec![heads * head_dim, hidden], 15, 0.25))
                        .unwrap(),
                    heads * head_dim,
                    hidden,
                    None,
                ),
                q_norm: Some(ones_norm(backend, head_dim)),
                k_norm: Some(ones_norm(backend, head_dim)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
                attn_output_gate: false,
                scale: 1.0 / (head_dim as f64).sqrt(),
            },
            layer_norm2: ones_norm(backend, hidden),
            mlp: SwiGluMlp {
                gate_proj: LinearWeight::dense(
                    backend
                        .upload_weight(&det_host(vec![hidden, inter], 16, 0.25))
                        .unwrap(),
                    hidden,
                    inter,
                    None,
                ),
                up_proj: LinearWeight::dense(
                    backend
                        .upload_weight(&det_host(vec![hidden, inter], 17, 0.25))
                        .unwrap(),
                    hidden,
                    inter,
                    None,
                ),
                down_proj: LinearWeight::dense(
                    backend
                        .upload_weight(&det_host(vec![inter, hidden], 18, 0.25))
                        .unwrap(),
                    inter,
                    hidden,
                    None,
                ),
            },
            final_norm: ones_norm(backend, hidden),
        }
    }

    #[test]
    fn mtp_draft_head_chained_steps_shapes_and_finite_logits() {
        let b = CpuMockBackend::new(DType::F32);
        let (vocab, hidden, inter, heads, kv_heads, head_dim) = (32, 16, 24, 4, 2, 4);
        let head = build_tiny_mtp_head(&b, hidden, inter, heads, kv_heads, head_dim);
        let lm_head = LinearWeight::dense(
            b.upload_weight(&det_host(vec![hidden, vocab], 19, 0.3))
                .unwrap(),
            hidden,
            vocab,
            None,
        );
        let rope = RopeTable::new(&b, 32, head_dim, 10000.0, 1.0).unwrap();
        let mut kv =
            LayerKvCache::new(&b, kv_heads, 32, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap();

        let mut prev_h = b.upload(&det_host(vec![1, hidden], 20, 0.5)).unwrap();
        for step in 0..3usize {
            let next_emb = b
                .upload(&det_host(vec![1, hidden], 30 + step as u64, 0.5))
                .unwrap();
            let (new_h, logits) = head
                .draft_step(&b, &prev_h, &next_emb, &lm_head, &rope, step, &mut kv)
                .unwrap();
            assert_eq!(new_h.shape(), &[1, hidden]);
            assert_eq!(logits.shape(), &[1, vocab]);
            let l_vals = b.download(&logits).unwrap().to_f32_vec().unwrap();
            assert!(l_vals.iter().all(|v| v.is_finite()));
            prev_h = new_h;
        }
    }

    /// Deterministic mock target model returning position+prefix-dependent logits over `vocab = 16`.
    fn target_logits_for_prefix(prefix: &[u32], vocab: usize) -> Vec<f32> {
        let mut h = 0x517C_C1B7_2722_0A95u64;
        for &tok in prefix {
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (tok as u64 + 1);
        }
        let mut rng = DeterministicRng::new(h);
        (0..vocab).map(|_| (rng.next_f64() as f32) * 4.0 - 2.0).collect()
    }

    #[test]
    fn verify_greedy_drafts_bit_exact_multi_step_equivalence_all_draft_regimes() {
        let vocab = 16usize;
        let prompt = vec![2u32, 7, 11];
        let target_len = 24usize;

        // Baseline: standard 1-token autoregressive greedy decoding
        let mut baseline = prompt.clone();
        while baseline.len() < prompt.len() + target_len {
            let logits = target_logits_for_prefix(&baseline, vocab);
            baseline.push(argmax_slice(&logits));
        }

        // Test 3 extreme draft regimes:
        // 0 = perfect oracle drafts (100% accept, K+1 tokens/step)
        // 1 = partial match (first 2 match, 3rd wrong)
        // 2 = adversarial 0%-match drafts (every draft guaranteed wrong)
        let k = 4usize;
        for regime in 0..3 {
            let mut spec_seq = prompt.clone();
            let mut total_proposed = 0usize;
            let mut total_accepted = 0usize;

            while spec_seq.len() < prompt.len() + target_len {
                // Build K drafts according to regime
                let mut drafts = Vec::with_capacity(k);
                let mut sim_prefix = spec_seq.clone();
                for step in 0..k {
                    let true_tok = argmax_slice(&target_logits_for_prefix(&sim_prefix, vocab));
                    let d_tok = match regime {
                        0 => true_tok,
                        1 => {
                            if step < 2 {
                                true_tok
                            } else {
                                (true_tok + 1) % (vocab as u32)
                            }
                        }
                        _ => (true_tok + 3) % (vocab as u32),
                    };
                    drafts.push(d_tok);
                    sim_prefix.push(d_tok);
                }

                // Target batched forward pass over `[prev_tok, d_0, ..., d_{K-1}]` yields K+1 rows
                let mut target_rows = Vec::with_capacity(k + 1);
                let mut ctx = spec_seq.clone();
                target_rows.push(target_logits_for_prefix(&ctx, vocab));
                for &d in &drafts {
                    ctx.push(d);
                    target_rows.push(target_logits_for_prefix(&ctx, vocab));
                }

                let outcome = verify_greedy_drafts(&drafts, &target_rows);
                total_proposed += outcome.num_draft_proposed;
                total_accepted += outcome.num_draft_accepted;
                assert!(!outcome.accepted_tokens.is_empty());
                assert!(outcome.accepted_tokens.len() <= k + 1);

                for tok in outcome.accepted_tokens {
                    if spec_seq.len() < prompt.len() + target_len {
                        spec_seq.push(tok);
                    }
                }
            }

            assert_eq!(
                spec_seq, baseline,
                "greedy speculative decode diverged in regime {regime}"
            );
            match regime {
                0 => assert_eq!(total_accepted, total_proposed),
                1 => assert!(total_accepted > 0 && total_accepted < total_proposed),
                _ => assert_eq!(total_accepted, 0),
            }
        }
    }

    #[test]
    fn verify_sampled_drafts_exact_marginal_distribution_and_determinism() {
        // When draft distribution q == target distribution p, acceptance rate MUST be 100%!
        let p = vec![0.1f32, 0.5, 0.3, 0.1];
        let drafts = vec![1u32, 2, 0];
        let q_rows = vec![p.clone(), p.clone(), p.clone()];
        let p_rows = vec![p.clone(), p.clone(), p.clone(), p.clone()];

        let out1 = verify_sampled_drafts(&drafts, &q_rows, &p_rows, 42).unwrap();
        let out2 = verify_sampled_drafts(&drafts, &q_rows, &p_rows, 42).unwrap();
        assert_eq!(out1, out2);
        assert_eq!(out1.num_draft_accepted, 3);
        assert_eq!(out1.accepted_tokens.len(), 4);
        assert_eq!(&out1.accepted_tokens[..3], &drafts[..]);
        assert!((out1.acceptance_rate() - 1.0).abs() < 1e-12);

        // Statistical unbiasedness check: single-step rejection sampling with mismatched q vs p
        // must converge to target distribution p!
        let p_target = vec![0.10f32, 0.60, 0.25, 0.05];
        let q_draft = vec![0.40f32, 0.20, 0.25, 0.15];
        let trials = 20_000usize;
        let mut counts = [0usize; 4];
        let mut draft_rng = DeterministicRng::new(999);
        let q_f64: Vec<f64> = q_draft.iter().map(|&x| x as f64).collect();
        let q_sum: f64 = q_f64.iter().sum();

        for t in 0..trials {
            let d = sample_categorical(&q_f64, q_sum, draft_rng.next_f64());
            let res = verify_sampled_drafts(
                &[d],
                std::slice::from_ref(&q_draft),
                &[p_target.clone(), p_target.clone()],
                t as u64 + 1,
            )
            .unwrap();
            counts[res.accepted_tokens[0] as usize] += 1;
        }
        for (v, &expected) in p_target.iter().enumerate() {
            let empirical = (counts[v] as f64) / (trials as f64);
            assert!(
                (empirical - (expected as f64)).abs() < 0.015,
                "token {v}: empirical={empirical:.4} vs expected={expected:.4}"
            );
        }
    }

    #[test]
    fn qwen4_mtp_draft_head_hc_fusion_and_chained_steps() {
        use crate::primitives::hyper_conn::GroupedRmsNorm;
        use crate::primitives::token_mixer::Qwen4QsaIndexer;

        let b = CpuMockBackend::new(DType::F32);
        let dense_lin = |backend: &dyn OpBackend, k: usize, n: usize, seed: u64| {
            LinearWeight::dense(
                backend
                    .upload_weight(&det_host(vec![k, n], seed, 0.25))
                    .unwrap(),
                k,
                n,
                None,
            )
        };
        let (hidden, hc_count, lowrank, inter, vocab) = (8, 4, 4, 16, 24);
        let hc_width = hc_count * hidden;
        let (heads, kv_heads, head_dim) = (2, 1, 4);

        let make_hc = |seed: u64, with_combine: bool| HyperConnection {
            hc_count,
            hidden_size: hidden,
            hc_norm: GroupedRmsNorm::from_host(
                &b,
                &HostTensor::zeros(vec![hc_width], DType::F32),
                hidden,
                1e-6,
                true,
            )
            .unwrap(),
            input_mix_weight_down: dense_lin(&b, hc_width, lowrank, seed),
            input_mix_weight_up: dense_lin(&b, lowrank, hc_width, seed + 1),
            block_inject_weight: with_combine.then(|| dense_lin(&b, hc_width, hc_count, seed + 2)),
        };

        let head = Qwen4MtpDraftHead {
            pre_fc_norm_embedding: RmsNorm::from_host(
                &b,
                &HostTensor::zeros(vec![hidden], DType::F32),
                1e-6,
                true,
            )
            .unwrap(),
            pre_fc_norm_hidden: RmsNorm::from_host(
                &b,
                &HostTensor::zeros(vec![hc_width], DType::F32),
                1e-6,
                true,
            )
            .unwrap(),
            fc_embedding: dense_lin(&b, hidden, hidden, 10),
            fc_hidden: dense_lin(&b, hidden, hidden, 11),
            attn_hc: make_hc(20, true),
            attn: QsaSparseAttention {
                attn: GqaAttention {
                    q_proj: dense_lin(&b, hidden, 2 * heads * head_dim, 30),
                    k_proj: dense_lin(&b, hidden, kv_heads * head_dim, 31),
                    v_proj: dense_lin(&b, hidden, kv_heads * head_dim, 32),
                    o_proj: dense_lin(&b, heads * head_dim, hidden, 33),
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
                    index_qk_proj: dense_lin(&b, hidden, 3 * head_dim, 34),
                    q_layernorm: RmsNorm::from_host(
                        &b,
                        &HostTensor::zeros(vec![head_dim], DType::F32),
                        1e-6,
                        true,
                    )
                    .unwrap(),
                    k_layernorm: RmsNorm::from_host(
                        &b,
                        &HostTensor::zeros(vec![head_dim], DType::F32),
                        1e-6,
                        true,
                    )
                    .unwrap(),
                    n_heads: 2,
                    kv_heads: 1,
                    head_dim,
                    compress_ratio: 4,
                    budget: 16,
                }),
                micro_block_size: 4,
                max_selected_blocks: 4,
                local_window_blocks: 1,
            },
            mlp_hc: make_hc(40, true),
            mlp: ChannelMixer::Dense(Box::new(SwiGluMlp {
                gate_proj: dense_lin(&b, hidden, inter, 50),
                up_proj: dense_lin(&b, hidden, inter, 51),
                down_proj: dense_lin(&b, inter, hidden, 52),
            })),
            hyper_connection_mixer: make_hc(60, false),
            hc_count,
            hidden_size: hidden,
        };

        let lm_head = dense_lin(&b, hidden, vocab, 70);
        let rope = RopeTable::new(&b, 32, head_dim, 10000.0, 1.0).unwrap();
        let mut qsa_state = QsaState::new(
            LayerKvCache::new(&b, kv_heads, 32, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap(),
            4,
        )
        .unwrap();

        let mut cur_hc = b.upload(&det_host(vec![1, hc_width], 80, 0.5)).unwrap();
        for step in 0..3usize {
            let emb = b
                .upload(&det_host(vec![1, hidden], 90 + step as u64, 0.5))
                .unwrap();
            let (next_hc, logits) = head
                .draft_step(&b, &cur_hc, &emb, &lm_head, &rope, step, &mut qsa_state)
                .unwrap();
            assert_eq!(next_hc.shape(), &[1, hc_width]);
            assert_eq!(logits.shape(), &[1, vocab]);
            let lv = b.download(&logits).unwrap().to_f32_vec().unwrap();
            assert!(lv.iter().all(|v| v.is_finite()));
            cur_hc = next_hc;
        }
        assert_eq!(qsa_state.kv.seq_len(), 3);
        assert_eq!(qsa_state.qwen4_tail_k.len(), 3);
    }
}
