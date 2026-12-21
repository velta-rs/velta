use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::tensor::HostTensor;
use crate::error::{InferError, InferResult};

/// Grouped RMSNorm (`Qwen4MoeTextRMSNorm` with `group_size = hidden_size`):
///
/// Reshapes `[..., total_dim]` into `[-1, group_size]`, normalizes each `group_size` slice
/// independently with unit scale (`rsqrt(mean(x^2) + eps)`), reshapes back to `[..., total_dim]`,
/// and multiplies elementwise by `1.0 + weight` (`[1, total_dim]` folded at load time).
/// Executes 100% on-device with zero CPU downloads for any sequence length `S >= 1`.
#[derive(Clone)]
pub struct GroupedRmsNorm {
    /// Weight tensor `[1, total_dim]` in compute dtype (with `+1.0` already baked in if `add_one_offset`).
    pub weight_1_d: BackendTensor,
    /// Unit vector `[group_size]` filled with `1.0` in compute dtype for grouped `rms_norm`.
    pub ones_g: BackendTensor,
    pub total_dim: usize,
    pub group_size: usize,
    pub eps: f64,
}

impl GroupedRmsNorm {
    /// Construct a `GroupedRmsNorm` from a 1D `[total_dim]` (or 2D `[1, total_dim]`) host weight.
    pub fn from_host(
        backend: &dyn OpBackend,
        host_weight: &HostTensor,
        group_size: usize,
        eps: f64,
        add_one_offset: bool,
    ) -> InferResult<Self> {
        let total_dim = match host_weight.shape.as_slice() {
            [d] => *d,
            [1, d] => *d,
            other => {
                return Err(InferError::Shape(format!(
                    "GroupedRmsNorm expects [D] or [1, D] weight, got {other:?}"
                )));
            }
        };
        if total_dim == 0 || group_size == 0 || !total_dim.is_multiple_of(group_size) {
            return Err(InferError::Config(format!(
                "GroupedRmsNorm total_dim ({total_dim}) must be non-zero and divisible by group_size ({group_size})"
            )));
        }

        let compute_dtype = backend.compute_dtype();
        let vals = host_weight.to_f32_vec()?;
        let shifted: Vec<f32> = if add_one_offset {
            vals.into_iter().map(|v| v + 1.0).collect()
        } else {
            vals
        };
        let w_host = HostTensor::from_f32(vec![1, total_dim], &shifted, compute_dtype)?;
        let weight_1_d = backend.upload_weight(&w_host)?;

        let ones_host =
            HostTensor::from_f32(vec![group_size], &vec![1.0f32; group_size], compute_dtype)?;
        let ones_g = backend.upload_weight(&ones_host)?;

        Ok(Self {
            weight_1_d,
            ones_g,
            total_dim,
            group_size,
            eps,
        })
    }

    /// Normalize `x` (`[S, total_dim]` or `[..., total_dim]`) in groups of `self.group_size`
    /// and apply elementwise `weight_1_d`.
    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() < 2 || *sh.last().unwrap_or(&0) != self.total_dim {
            return Err(InferError::Shape(format!(
                "GroupedRmsNorm::forward expects [..., {}], got {sh:?}",
                self.total_dim
            )));
        }
        let total_elems = x.num_elems();
        let num_groups = total_elems / self.group_size;
        let x_g = backend.reshape(x, &[num_groups, self.group_size])?;
        let normed_g = backend.rms_norm(&x_g, &self.ones_g, self.eps)?;
        let normed = backend.reshape(&normed_g, sh)?;
        backend.mul(&normed, &self.weight_1_d)
    }
}

/// Qwen4 Hyper-Connection gated residual stream block (`Qwen4MoeTextGatedResidual`).
///
/// Maintains `hc_count` parallel residual streams packed into `[S, hc_count * hidden_size]`:
/// - `pre_block`: normalizes streams per-group, computes low-rank SiLU+Sigmoid stream gates,
///   averages gated streams into a single `[S, hidden_size]` block input, and optionally computes
///   `2 * sigmoid(block_inject_weight(h_norm) / hc_count)` injection weights `[S, hc_count]`.
/// - `combine`: broadcasts `block_out [S, hidden_size]` by `inj [S, hc_count]` and adds into `hyper_input`.
/// - `final_mix`: `pre_block` without `block_inject_weight` (used by `hyper_connection_mixer`).
#[derive(Clone)]
pub struct HyperConnection {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub hc_norm: GroupedRmsNorm,
    pub input_mix_weight_down: LinearWeight,
    pub input_mix_weight_up: LinearWeight,
    pub block_inject_weight: Option<LinearWeight>,
}

impl HyperConnection {
    /// Widen token embeddings `x [S, H]` into `hc_count` identical residual streams `[S, hc_count * H]`
    /// (matching HF `hidden_states.repeat(1, 1, hc_count)`).
    pub fn widen_streams(
        backend: &dyn OpBackend,
        x: &BackendTensor,
        hc_count: usize,
    ) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 2 || hc_count == 0 {
            return Err(InferError::Shape(format!(
                "HyperConnection::widen_streams expects 2D [S, H] and hc_count > 0, got {sh:?}, hc_count={hc_count}"
            )));
        }
        if hc_count == 1 {
            return Ok(x.clone());
        }
        let (s, h) = (sh[0], sh[1]);
        if s == 1 {
            // Zero-upload path for S=1 decode (100% AclGraph-capture safe).
            let out = backend.alloc(&[1, hc_count * h], x.dtype())?;
            for k in 0..hc_count {
                backend.copy_slice(&out, k * h, x, 0, h)?;
            }
            return Ok(out);
        }
        // Single broadcast op on-device for any S > 1: `[S, 1, H] * [1, hc_count, 1] -> [S, hc_count, H]`.
        let x3 = backend.reshape(x, &[s, 1, h])?;
        let ones = backend.upload(&HostTensor::from_f32(
            vec![1, hc_count, 1],
            &vec![1.0f32; hc_count],
            x.dtype(),
        )?)?;
        let wide3 = backend.mul(&x3, &ones)?;
        backend.reshape(&wide3, &[s, hc_count * h])
    }

    /// Pre-block stream mixing: returns `(mixed_input [S, H], Option<inj_weights [S, hc_count]>)`.
    ///
    /// Exact equation (`Qwen4MoeTextGatedResidual.forward`):
    /// - `h_norm = hc_norm(hyper_input)`
    /// - `mix = sigmoid(up(silu(down(h_norm) / hc_count)))`
    /// - `mixed_input = mean_stream(mix * h_norm)`
    /// - `inj = 2.0 * sigmoid(block_inject_weight(h_norm) / hc_count)` (when `block_inject_weight` is `Some`)
    pub fn pre_block(
        &self,
        backend: &dyn OpBackend,
        hyper_input: &BackendTensor,
    ) -> InferResult<(BackendTensor, Option<BackendTensor>)> {
        let sh = hyper_input.shape();
        let expected_w = self.hc_count * self.hidden_size;
        if sh.len() != 2 || sh[1] != expected_w {
            return Err(InferError::Shape(format!(
                "HyperConnection::pre_block expects [S, {expected_w}], got {sh:?}"
            )));
        }
        let s = sh[0];
        let inv_hc = 1.0f32 / (self.hc_count as f32);

        let h_norm = self.hc_norm.forward(backend, hyper_input)?;
        let down_raw = self.input_mix_weight_down.forward(backend, &h_norm)?;
        let down_scaled = backend.muls(&down_raw, inv_hc)?;
        let down_act = backend.silu(&down_scaled)?;
        let up_raw = self.input_mix_weight_up.forward(backend, &down_act)?;
        let mix = backend.sigmoid(&up_raw)?;
        let weighted = backend.mul(&mix, &h_norm)?;

        let mixed_input = mean_over_streams(backend, &weighted, s, self.hc_count, self.hidden_size)?;

        let inj_opt = if let Some(ref inj_w) = self.block_inject_weight {
            let inj_raw = inj_w.forward(backend, &h_norm)?;
            let inj_scaled = backend.muls(&inj_raw, inv_hc)?;
            let inj_sig = backend.sigmoid(&inj_scaled)?;
            Some(backend.muls(&inj_sig, 2.0)?)
        } else {
            None
        };

        Ok((mixed_input, inj_opt))
    }

    /// Final stream collapse (`use_combine = false`, used by `model.hyper_connection_mixer` and MTP):
    /// returns `mixed_input [S, H]`.
    pub fn final_mix(
        &self,
        backend: &dyn OpBackend,
        hyper_input: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let (mixed, _) = self.pre_block(backend, hyper_input)?;
        Ok(mixed)
    }

    /// Post-block gated residual injection:
    /// `hyper_input [S, hc*H] + flatten(block_out [S, 1, H] * inj [S, hc, 1])`.
    pub fn combine(
        &self,
        backend: &dyn OpBackend,
        hyper_input: &BackendTensor,
        block_out: &BackendTensor,
        inj: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let h_sh = hyper_input.shape();
        let b_sh = block_out.shape();
        let i_sh = inj.shape();
        let expected_w = self.hc_count * self.hidden_size;
        if h_sh.len() != 2
            || b_sh.len() != 2
            || i_sh.len() != 2
            || h_sh[0] != b_sh[0]
            || h_sh[0] != i_sh[0]
            || h_sh[1] != expected_w
            || b_sh[1] != self.hidden_size
            || i_sh[1] != self.hc_count
        {
            return Err(InferError::Shape(format!(
                "HyperConnection::combine shape mismatch: hyper={h_sh:?}, block={b_sh:?}, inj={i_sh:?}"
            )));
        }
        let s = h_sh[0];
        let b3 = backend.reshape(block_out, &[s, 1, self.hidden_size])?;
        let i3 = backend.reshape(inj, &[s, self.hc_count, 1])?;
        let scaled = backend.mul(&b3, &i3)?;
        let flat = backend.reshape(&scaled, &[s, expected_w])?;
        backend.add(hyper_input, &flat)
    }
}

/// Mean over `hc_count` streams for `weighted [S, hc_count * H]` -> `[S, H]`.
fn mean_over_streams(
    backend: &dyn OpBackend,
    weighted: &BackendTensor,
    s: usize,
    hc_count: usize,
    hidden_size: usize,
) -> InferResult<BackendTensor> {
    match hc_count {
        1 => Ok(weighted.clone()),
        2 => {
            let (a, b) = backend.split_interleaved_halves(weighted, s, hidden_size)?;
            let sum = backend.add(&a, &b)?;
            backend.muls(&sum, 0.5)
        }
        4 => {
            // Fast 100% on-device tree reduction for Qwen4 standard `hc_count == 4`:
            // `[s0, s1, s2, s3]` -> `([s0, s1] + [s2, s3])` -> `(s0+s2) + (s1+s3)` -> `* 0.25`.
            let (a, b) = backend.split_interleaved_halves(weighted, s, 2 * hidden_size)?;
            let ab = backend.add(&a, &b)?;
            let (c, d) = backend.split_interleaved_halves(&ab, s, hidden_size)?;
            let sum = backend.add(&c, &d)?;
            backend.muls(&sum, 0.25)
        }
        _ => {
            let vals = backend.download(weighted)?.to_f32_vec()?;
            let mut out = vec![0.0f32; s * hidden_size];
            let inv = 1.0f64 / (hc_count as f64);
            for t in 0..s {
                let row_base = t * hc_count * hidden_size;
                let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
                for (d, dst_elem) in dst.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for k in 0..hc_count {
                        acc += vals[row_base + k * hidden_size + d] as f64;
                    }
                    *dst_elem = (acc * inv) as f32;
                }
            }
            backend.upload(&HostTensor::from_f32(
                vec![s, hidden_size],
                &out,
                weighted.dtype(),
            )?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{max_abs_err, DType};

    fn det_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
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
        vals
    }

    fn ref_matmul(x: &[f64], m: usize, k: usize, w_kn: &[f64], n: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += x[r * k + kk] * w_kn[kk * n + c];
                }
                out[r * n + c] = acc;
            }
        }
        out
    }

    #[test]
    fn hyper_connection_exact_parity_vs_f64_reference_s1_and_s4() {
        let b = CpuMockBackend::new(DType::F32);
        let hc_count = 4usize;
        let hidden = 8usize;
        let total = hc_count * hidden;
        let lowrank = 6usize;
        let eps = 1e-6f64;

        let norm_w_raw = det_vals(total, 1, 0.3);
        let down_w_vals = det_vals(total * lowrank, 2, 0.25);
        let up_w_vals = det_vals(lowrank * total, 3, 0.25);
        let inj_w_vals = det_vals(total * hc_count, 4, 0.25);

        let hc_norm = GroupedRmsNorm::from_host(
            &b,
            &HostTensor::from_f32(vec![total], &norm_w_raw, DType::F32).unwrap(),
            hidden,
            eps,
            true,
        )
        .unwrap();
        let hc = HyperConnection {
            hc_count,
            hidden_size: hidden,
            hc_norm,
            input_mix_weight_down: LinearWeight::dense(
                b.upload_weight(
                    &HostTensor::from_f32(vec![total, lowrank], &down_w_vals, DType::F32).unwrap(),
                )
                .unwrap(),
                total,
                lowrank,
                None,
            ),
            input_mix_weight_up: LinearWeight::dense(
                b.upload_weight(
                    &HostTensor::from_f32(vec![lowrank, total], &up_w_vals, DType::F32).unwrap(),
                )
                .unwrap(),
                lowrank,
                total,
                None,
            ),
            block_inject_weight: Some(LinearWeight::dense(
                b.upload_weight(
                    &HostTensor::from_f32(vec![total, hc_count], &inj_w_vals, DType::F32).unwrap(),
                )
                .unwrap(),
                total,
                hc_count,
                None,
            )),
        };

        let down_f64: Vec<f64> = down_w_vals.iter().map(|&v| v as f64).collect();
        let up_f64: Vec<f64> = up_w_vals.iter().map(|&v| v as f64).collect();
        let inj_f64: Vec<f64> = inj_w_vals.iter().map(|&v| v as f64).collect();

        for &s in &[1usize, 4usize] {
            // Verify widen_streams first
            let base_vals = det_vals(s * hidden, 10 + s as u64, 0.6);
            let base_t = b
                .upload(&HostTensor::from_f32(vec![s, hidden], &base_vals, DType::F32).unwrap())
                .unwrap();
            let wide_t = HyperConnection::widen_streams(&b, &base_t, hc_count).unwrap();
            assert_eq!(wide_t.shape(), &[s, total]);
            let wide_v = b.download(&wide_t).unwrap().to_f32_vec().unwrap();
            for t in 0..s {
                for k in 0..hc_count {
                    assert_eq!(
                        &wide_v[(t * hc_count + k) * hidden..(t * hc_count + k + 1) * hidden],
                        &base_vals[t * hidden..(t + 1) * hidden]
                    );
                }
            }

            // Distinct streams for full pre_block + combine test
            let hyper_vals = det_vals(s * total, 100 + s as u64, 0.7);
            let block_vals = det_vals(s * hidden, 200 + s as u64, 0.5);
            let hyper_t = b
                .upload(&HostTensor::from_f32(vec![s, total], &hyper_vals, DType::F32).unwrap())
                .unwrap();
            let block_t = b
                .upload(&HostTensor::from_f32(vec![s, hidden], &block_vals, DType::F32).unwrap())
                .unwrap();

            let (mixed_t, inj_opt) = hc.pre_block(&b, &hyper_t).unwrap();
            let inj_t = inj_opt.unwrap();
            let combined_t = hc.combine(&b, &hyper_t, &block_t, &inj_t).unwrap();

            // Independent exact f64 reference matching Qwen4MoeTextGatedResidual verbatim
            let mut h_norm_ref = vec![0.0f64; s * total];
            for t in 0..s {
                for g in 0..hc_count {
                    let base = t * total + g * hidden;
                    let mean_sq: f64 = (0..hidden)
                        .map(|d| {
                            let v = hyper_vals[base + d] as f64;
                            v * v
                        })
                        .sum::<f64>()
                        / (hidden as f64);
                    let rsqrt = 1.0 / (mean_sq + eps).sqrt();
                    for d in 0..hidden {
                        let w = 1.0 + (norm_w_raw[g * hidden + d] as f64);
                        h_norm_ref[base + d] = (hyper_vals[base + d] as f64) * rsqrt * w;
                    }
                }
            }
            let down_ref: Vec<f64> = ref_matmul(&h_norm_ref, s, total, &down_f64, lowrank)
                .into_iter()
                .map(|v| {
                    let sc = v / (hc_count as f64);
                    sc / (1.0 + (-sc).exp())
                })
                .collect();
            let mix_ref: Vec<f64> = ref_matmul(&down_ref, s, lowrank, &up_f64, total)
                .into_iter()
                .map(|v| 1.0 / (1.0 + (-v).exp()))
                .collect();
            let mut mixed_ref = vec![0.0f32; s * hidden];
            for t in 0..s {
                for d in 0..hidden {
                    let mut acc = 0.0f64;
                    for g in 0..hc_count {
                        let idx = t * total + g * hidden + d;
                        acc += mix_ref[idx] * h_norm_ref[idx];
                    }
                    mixed_ref[t * hidden + d] = (acc / (hc_count as f64)) as f32;
                }
            }
            let inj_ref_f64: Vec<f64> = ref_matmul(&h_norm_ref, s, total, &inj_f64, hc_count)
                .into_iter()
                .map(|v| 2.0 / (1.0 + (-(v / (hc_count as f64))).exp()))
                .collect();
            let inj_ref: Vec<f32> = inj_ref_f64.iter().map(|&v| v as f32).collect();

            let mut combined_ref = vec![0.0f32; s * total];
            for t in 0..s {
                for g in 0..hc_count {
                    let w = inj_ref_f64[t * hc_count + g];
                    for d in 0..hidden {
                        let idx = t * total + g * hidden + d;
                        combined_ref[idx] =
                            ((hyper_vals[idx] as f64) + (block_vals[t * hidden + d] as f64) * w)
                                as f32;
                    }
                }
            }

            let mixed_act = b.download(&mixed_t).unwrap().to_f32_vec().unwrap();
            let inj_act = b.download(&inj_t).unwrap().to_f32_vec().unwrap();
            let combined_act = b.download(&combined_t).unwrap().to_f32_vec().unwrap();

            assert!(
                max_abs_err(&mixed_act, &mixed_ref) < 1e-5,
                "S={s} mixed err={}",
                max_abs_err(&mixed_act, &mixed_ref)
            );
            assert!(
                max_abs_err(&inj_act, &inj_ref) < 1e-5,
                "S={s} inj err={}",
                max_abs_err(&inj_act, &inj_ref)
            );
            assert!(
                max_abs_err(&combined_act, &combined_ref) < 1e-5,
                "S={s} combined err={}",
                max_abs_err(&combined_act, &combined_ref)
            );
        }
    }
}
