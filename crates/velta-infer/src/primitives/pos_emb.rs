use std::f64::consts::PI;

use crate::core::backend::{BackendTensor, OpBackend};
use crate::core::tensor::HostTensor;
use crate::error::{InferError, InferResult};

/// Context-extension frequency scaling policy for Rotary Positional Embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RopeScaling {
    #[default]
    None,
    Linear {
        factor: f64,
    },
    Yarn {
        factor: f64,
        original_max_pos: usize,
        beta_fast: f64,
        beta_slow: f64,
        mscale: Option<f64>,
        mscale_all_dim: Option<f64>,
    },
    /// HuggingFace Llama-3.1 / 3.2 wavelength-based smooth RoPE frequency scaling.
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_pos: usize,
    },
}

/// Precomputed Rotary Positional Embedding (`cos` / `sin`) tables on device.
///
/// Uses half-rotation layout (`[cos_0..cos_{d/2-1}, cos_0..cos_{d/2-1}]`, matching
/// HuggingFace Qwen2/Qwen3/Qwen3.5/Qwen4 and CANN `aclnnRotaryPositionEmbedding` `mode = 0`).
/// Supports full RoPE (`partial_rotary_factor == 1.0`), partial RoPE (`rotary_dim < head_dim`),
/// Linear / YaRN context-length scaling, and 3D/2D multimodal `MRoPE` (`slice_mrope`).
#[derive(Clone)]
pub struct RopeTable {
    cos: BackendTensor, // [max_seq_len, rotary_dim]
    sin: BackendTensor, // [max_seq_len, rotary_dim]
    inv_freq: Vec<f64>, // [rotary_dim / 2]
    mscale: f64,
    scaling: RopeScaling,
    pub max_seq_len: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
}

fn find_yarn_correction_dim(
    num_rotations: f64,
    rotary_dim: usize,
    rope_theta: f64,
    original_max_pos: usize,
) -> f64 {
    ((rotary_dim as f64) * ((original_max_pos as f64) / (num_rotations * 2.0 * PI)).ln())
        / (2.0 * rope_theta.ln())
}

fn yarn_get_mscale(scale: f64, mscale_coeff: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale_coeff * scale.ln() + 1.0
    }
}

fn compute_inv_freq_and_mscale(
    rotary_dim: usize,
    rope_theta: f64,
    scaling: RopeScaling,
) -> InferResult<(Vec<f64>, f64)> {
    if !rope_theta.is_finite() || rope_theta <= 1.0 {
        return Err(InferError::Config(format!(
            "invalid rope_theta={rope_theta} (must be finite and > 1.0)"
        )));
    }
    let half = rotary_dim / 2;
    let mut base_inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f64 / (rotary_dim as f64);
        base_inv_freq.push(1.0 / rope_theta.powf(exp));
    }

    match scaling {
        RopeScaling::None => Ok((base_inv_freq, 1.0)),
        RopeScaling::Linear { factor } => {
            if !factor.is_finite() || factor <= 0.0 {
                return Err(InferError::Config(format!(
                    "invalid Linear RoPE scaling factor={factor}"
                )));
            }
            let scaled = base_inv_freq.into_iter().map(|f| f / factor).collect();
            Ok((scaled, 1.0))
        }
        RopeScaling::Yarn {
            factor,
            original_max_pos,
            beta_fast,
            beta_slow,
            mscale,
            mscale_all_dim,
        } => {
            if !factor.is_finite() || factor < 1.0 {
                return Err(InferError::Config(format!(
                    "invalid YaRN factor={factor} (must be finite and >= 1.0)"
                )));
            }
            if original_max_pos == 0 {
                return Err(InferError::Config(
                    "invalid YaRN original_max_pos=0 (must be > 0)".into(),
                ));
            }
            if !beta_fast.is_finite()
                || !beta_slow.is_finite()
                || beta_slow <= 0.0
                || beta_fast <= beta_slow
            {
                return Err(InferError::Config(format!(
                    "invalid YaRN betas: beta_fast={beta_fast}, beta_slow={beta_slow}"
                )));
            }
            if let Some(m) = mscale.filter(|m| !m.is_finite() || *m < 0.0) {
                return Err(InferError::Config(format!("invalid YaRN mscale={m}")));
            }
            if let Some(ma) = mscale_all_dim.filter(|ma| !ma.is_finite() || *ma < 0.0) {
                return Err(InferError::Config(format!(
                    "invalid YaRN mscale_all_dim={ma}"
                )));
            }
            if factor == 1.0 {
                return Ok((base_inv_freq, 1.0));
            }

            let max_dim = rotary_dim.saturating_sub(1) as f64;
            let low = find_yarn_correction_dim(beta_fast, rotary_dim, rope_theta, original_max_pos)
                .floor()
                .clamp(0.0, max_dim);
            let mut high =
                find_yarn_correction_dim(beta_slow, rotary_dim, rope_theta, original_max_pos)
                    .ceil()
                    .clamp(0.0, max_dim);
            if high <= low {
                high = low + 0.001;
            }

            let mut inv_freq = Vec::with_capacity(half);
            for (i, &base_f) in base_inv_freq.iter().enumerate() {
                // `ramp = 0` at high frequencies (preserve extrapolation),
                // `ramp = 1` at low frequencies (apply full linear interpolation).
                let ramp = (((i as f64) - low) / (high - low)).clamp(0.0, 1.0);
                let extrap = 1.0 - ramp;
                let interp = base_f / factor;
                inv_freq.push(interp * (1.0 - extrap) + base_f * extrap);
            }
            let attention_factor = match (mscale, mscale_all_dim) {
                (Some(m), Some(ma)) if m > 0.0 && ma > 0.0 => {
                    yarn_get_mscale(factor, m) / yarn_get_mscale(factor, ma)
                }
                (Some(m), _) if m > 0.0 => yarn_get_mscale(factor, m),
                _ => yarn_get_mscale(factor, 1.0),
            };
            Ok((inv_freq, attention_factor))
        }
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_pos,
        } => {
            if !factor.is_finite() || factor < 1.0 {
                return Err(InferError::Config(format!(
                    "invalid Llama3 RoPE factor={factor} (must be finite and >= 1.0)"
                )));
            }
            if original_max_pos == 0 {
                return Err(InferError::Config(
                    "invalid Llama3 RoPE original_max_pos=0 (must be > 0)".into(),
                ));
            }
            if !low_freq_factor.is_finite()
                || !high_freq_factor.is_finite()
                || low_freq_factor <= 0.0
                || high_freq_factor <= low_freq_factor
            {
                return Err(InferError::Config(format!(
                    "invalid Llama3 RoPE freq factors: low={low_freq_factor}, high={high_freq_factor}"
                )));
            }
            let old_ctx = original_max_pos as f64;
            let low_freq_wavelen = old_ctx / low_freq_factor;
            let high_freq_wavelen = old_ctx / high_freq_factor;
            let mut inv_freq = Vec::with_capacity(half);
            for &base_f in &base_inv_freq {
                let wavelen = 2.0 * PI / base_f;
                let f = if wavelen < high_freq_wavelen {
                    base_f
                } else if wavelen > low_freq_wavelen {
                    base_f / factor
                } else {
                    let smooth = (old_ctx / wavelen - low_freq_factor)
                        / (high_freq_factor - low_freq_factor);
                    (1.0 - smooth) * (base_f / factor) + smooth * base_f
                };
                inv_freq.push(f);
            }
            Ok((inv_freq, 1.0))
        }
    }
}

impl RopeTable {
    pub fn new(
        backend: &dyn OpBackend,
        max_seq_len: usize,
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: f64,
    ) -> InferResult<Self> {
        Self::new_with_scaling(
            backend,
            max_seq_len,
            head_dim,
            rope_theta,
            partial_rotary_factor,
            RopeScaling::None,
        )
    }

    pub fn new_with_scaling(
        backend: &dyn OpBackend,
        max_seq_len: usize,
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: f64,
        scaling: RopeScaling,
    ) -> InferResult<Self> {
        if max_seq_len == 0 {
            return Err(InferError::Config(
                "RopeTable max_seq_len must be > 0".into(),
            ));
        }
        let raw_rot = ((head_dim as f64) * partial_rotary_factor).round() as usize;
        let rotary_dim = (raw_rot / 2) * 2;
        if rotary_dim == 0 || rotary_dim > head_dim {
            return Err(InferError::Config(format!(
                "invalid rotary_dim={rotary_dim} for head_dim={head_dim}, partial_rotary_factor={partial_rotary_factor}"
            )));
        }
        let (inv_freq, mscale) = compute_inv_freq_and_mscale(rotary_dim, rope_theta, scaling)?;
        let half = rotary_dim / 2;

        let mut cos_vals = vec![0.0f32; max_seq_len * rotary_dim];
        let mut sin_vals = vec![0.0f32; max_seq_len * rotary_dim];
        for pos in 0..max_seq_len {
            let p = pos as f64;
            let row = pos * rotary_dim;
            for i in 0..half {
                let angle = p * inv_freq[i];
                let c = (angle.cos() * mscale) as f32;
                let s = (angle.sin() * mscale) as f32;
                cos_vals[row + i] = c;
                cos_vals[row + i + half] = c;
                sin_vals[row + i] = s;
                sin_vals[row + i + half] = s;
            }
        }

        let dtype = backend.compute_dtype();
        let cos_host = HostTensor::from_f32(vec![max_seq_len, rotary_dim], &cos_vals, dtype)?;
        let sin_host = HostTensor::from_f32(vec![max_seq_len, rotary_dim], &sin_vals, dtype)?;
        let cos = backend.upload_weight(&cos_host)?;
        let sin = backend.upload_weight(&sin_host)?;

        Ok(Self {
            cos,
            sin,
            inv_freq,
            mscale,
            scaling,
            max_seq_len,
            head_dim,
            rotary_dim,
        })
    }

    pub fn inv_freq(&self) -> &[f64] {
        &self.inv_freq
    }

    pub fn mscale(&self) -> f64 {
        self.mscale
    }

    pub fn scaling(&self) -> RopeScaling {
        self.scaling
    }

    /// Return zero-copy `[1, seq_len, 1, rotary_dim]` slices for `[start_pos..start_pos + seq_len]`.
    pub fn slice(
        &self,
        backend: &dyn OpBackend,
        start_pos: usize,
        seq_len: usize,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        if seq_len == 0 {
            return Err(InferError::Shape(
                "RopeTable::slice requires seq_len > 0".into(),
            ));
        }
        if start_pos
            .checked_add(seq_len)
            .is_none_or(|end| end > self.max_seq_len)
        {
            return Err(InferError::Runtime(format!(
                "RoPE position overflow: start_pos={start_pos} + seq_len={seq_len} > max_seq_len={}",
                self.max_seq_len
            )));
        }
        let c = backend.slice_dim0(&self.cos, start_pos, seq_len)?;
        let s = backend.slice_dim0(&self.sin, start_pos, seq_len)?;
        let c4 = backend.reshape(&c, &[1, seq_len, 1, self.rotary_dim])?;
        let s4 = backend.reshape(&s, &[1, seq_len, 1, self.rotary_dim])?;
        Ok((c4, s4))
    }

    /// Build `[1, seq_len, 1, rotary_dim]` `cos` and `sin` tensors for contiguous-section 3D/2D
    /// multimodal MRoPE (Qwen2-VL / Qwen2.5-VL), partitioning `[t, h, w]` frequencies per
    /// `mrope_section` where `2 * (s0 + s1 + s2) == self.rotary_dim`.
    pub fn slice_mrope(
        &self,
        backend: &dyn OpBackend,
        pos_ids_thw: &[[usize; 3]],
        mrope_section: [usize; 3],
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        self.slice_mrope_with_layout(backend, pos_ids_thw, mrope_section, false)
    }

    /// Build `[1, seq_len, 1, rotary_dim]` `cos` and `sin` tensors for 3D/2D multimodal MRoPE
    /// supporting both contiguous sections (`interleaved == false`, Qwen2-VL) and interleaved
    /// `[T, H, W, T, H, W, ...]` frequency assignment (`interleaved == true`, Qwen3-VL/Qwen3.5/Qwen4).
    pub fn slice_mrope_with_layout(
        &self,
        backend: &dyn OpBackend,
        pos_ids_thw: &[[usize; 3]],
        mrope_section: [usize; 3],
        interleaved: bool,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let seq_len = pos_ids_thw.len();
        if seq_len == 0 {
            return Err(InferError::Shape(
                "slice_mrope requires non-empty pos_ids_thw".into(),
            ));
        }
        let [s0, s1, s2] = mrope_section;
        let section_sum = s0
            .checked_add(s1)
            .and_then(|v| v.checked_add(s2))
            .ok_or_else(|| InferError::Shape("mrope_section overflow".into()))?;
        let half = self.rotary_dim / 2;
        if section_sum * 2 != self.rotary_dim || section_sum != half {
            return Err(InferError::Shape(format!(
                "invalid mrope_section={mrope_section:?}: 2 * sum = {} != rotary_dim={}",
                section_sum * 2,
                self.rotary_dim
            )));
        }

        // Precompute which axis (0=T, 1=H, 2=W) owns each frequency index in `0..half`.
        let mut axis_map = Vec::with_capacity(half);
        if !interleaved {
            axis_map.extend(std::iter::repeat_n(0usize, s0));
            axis_map.extend(std::iter::repeat_n(1usize, s1));
            axis_map.extend(std::iter::repeat_n(2usize, s2));
        } else {
            let mut rem = [s0, s1, s2];
            while axis_map.len() < half {
                for (axis, count) in rem.iter_mut().enumerate() {
                    if *count > 0 {
                        axis_map.push(axis);
                        *count -= 1;
                    }
                }
            }
        }

        let mut cos_vals = vec![0.0f32; seq_len * self.rotary_dim];
        let mut sin_vals = vec![0.0f32; seq_len * self.rotary_dim];

        for (tok, &pos_thw) in pos_ids_thw.iter().enumerate() {
            let row = tok * self.rotary_dim;
            for (i, &axis) in axis_map.iter().enumerate() {
                let pos = pos_thw[axis] as f64;
                let angle = pos * self.inv_freq[i];
                let c = (angle.cos() * self.mscale) as f32;
                let s = (angle.sin() * self.mscale) as f32;
                cos_vals[row + i] = c;
                cos_vals[row + i + half] = c;
                sin_vals[row + i] = s;
                sin_vals[row + i + half] = s;
            }
        }

        let dtype = backend.compute_dtype();
        let shape = vec![1, seq_len, 1, self.rotary_dim];
        let cos_host = HostTensor::from_f32(shape.clone(), &cos_vals, dtype)?;
        let sin_host = HostTensor::from_f32(shape, &sin_vals, dtype)?;
        Ok((backend.upload(&cos_host)?, backend.upload(&sin_host)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::DType;

    #[test]
    fn yarn_frequency_ramp_preserves_high_freq_and_scales_low_freq() {
        let b = CpuMockBackend::new(DType::F32);
        let base = RopeTable::new(&b, 64, 64, 10_000.0, 1.0).unwrap();
        let yarn = RopeTable::new_with_scaling(
            &b,
            64,
            64,
            10_000.0,
            1.0,
            RopeScaling::Yarn {
                factor: 4.0,
                original_max_pos: 2048,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: None,
                mscale_all_dim: None,
            },
        )
        .unwrap();

        let base_f = base.inv_freq();
        let yarn_f = yarn.inv_freq();
        assert_eq!(base_f.len(), 32);
        assert_eq!(yarn_f.len(), 32);

        // Highest frequency (dim 0) is preserved (extrapolation_factor == 1.0).
        assert!((yarn_f[0] - base_f[0]).abs() < 1e-12);
        // Lowest frequency (last dim) is fully interpolated by 1 / factor.
        let last = base_f.len() - 1;
        assert!((yarn_f[last] - base_f[last] / 4.0).abs() < 1e-12);
        // Ratio yarn_f[i] / base_f[i] monotonically decreases from 1.0 down to 0.25.
        let mut prev_ratio = 1.0 + 1e-9;
        for (i, (&bf, &yf)) in base_f.iter().zip(yarn_f.iter()).enumerate() {
            let ratio = yf / bf;
            assert!(ratio <= prev_ratio + 1e-12, "non-monotonic ramp at i={i}");
            assert!((0.25 - 1e-12..=1.0 + 1e-12).contains(&ratio));
            prev_ratio = ratio;
        }
        // YaRN mscale == 0.1 * ln(4.0) + 1.0.
        assert!((yarn.mscale() - (0.1 * 4.0f64.ln() + 1.0)).abs() < 1e-12);

        // Linear scaling divides every frequency uniformly by factor with mscale == 1.0.
        let lin = RopeTable::new_with_scaling(
            &b,
            64,
            64,
            10_000.0,
            1.0,
            RopeScaling::Linear { factor: 2.0 },
        )
        .unwrap();
        assert_eq!(lin.mscale(), 1.0);
        for (&bf, &lf) in base_f.iter().zip(lin.inv_freq().iter()) {
            assert!((lf - bf / 2.0).abs() < 1e-12);
        }
    }

    #[test]
    fn mrope_uniform_positions_match_1d_rope_bit_exact() {
        let b = CpuMockBackend::new(DType::F32);
        let rope = RopeTable::new(&b, 128, 32, 10_000.0, 1.0).unwrap();
        let start = 5usize;
        let len = 6usize;

        let (c1d, s1d) = rope.slice(&b, start, len).unwrap();
        let pos_thw: Vec<[usize; 3]> = (start..start + len).map(|p| [p, p, p]).collect();
        let (c3d, s3d) = rope.slice_mrope(&b, &pos_thw, [4, 6, 6]).unwrap();

        assert_eq!(c1d.shape(), c3d.shape());
        assert_eq!(s1d.shape(), s3d.shape());
        assert_eq!(
            b.download(&c1d).unwrap().data,
            b.download(&c3d).unwrap().data,
            "MRoPE [p,p,p] cos must be bit-exact equal to 1D RoPE"
        );
        assert_eq!(
            b.download(&s1d).unwrap().data,
            b.download(&s3d).unwrap().data,
            "MRoPE [p,p,p] sin must be bit-exact equal to 1D RoPE"
        );
    }

    #[test]
    fn mrope_divergent_thw_produces_exact_section_trig_values() {
        let b = CpuMockBackend::new(DType::F32);
        let rope = RopeTable::new(&b, 64, 16, 10_000.0, 1.0).unwrap();
        // rotary_dim = 16 -> half = 8 -> section [2, 3, 3]
        let pos_thw = [[3usize, 7, 11], [4, 1, 9]];
        let section = [2usize, 3, 3];
        let (cos_t, sin_t) = rope.slice_mrope(&b, &pos_thw, section).unwrap();

        let cos_v = b.download(&cos_t).unwrap().to_f32_vec().unwrap();
        let sin_v = b.download(&sin_t).unwrap().to_f32_vec().unwrap();
        let inv = rope.inv_freq();
        let half = 8usize;

        for (tok, &[pt, ph, pw]) in pos_thw.iter().enumerate() {
            let row = tok * 16;
            for i in 0..half {
                let p = if i < 2 {
                    pt
                } else if i < 5 {
                    ph
                } else {
                    pw
                } as f64;
                let expected_c = (p * inv[i]).cos() as f32;
                let expected_s = (p * inv[i]).sin() as f32;
                assert_eq!(cos_v[row + i], expected_c);
                assert_eq!(cos_v[row + i + half], expected_c);
                assert_eq!(sin_v[row + i], expected_s);
                assert_eq!(sin_v[row + i + half], expected_s);
            }
        }

        // Invalid section sum must fail cleanly.
        assert!(rope.slice_mrope(&b, &pos_thw, [2, 2, 2]).is_err());
    }

    #[test]
    fn yarn_inverted_clamp_and_custom_mscale_and_zero_bounds() {
        let b = CpuMockBackend::new(DType::F32);

        // Extreme original_max_pos forces raw `low > max_dim` before clamping; ramp must stay valid
        // and non-inverted with every frequency finite and in [base/factor, base].
        let base = RopeTable::new(&b, 32, 32, 100.0, 1.0).unwrap();
        let extreme = RopeTable::new_with_scaling(
            &b,
            32,
            32,
            100.0,
            1.0,
            RopeScaling::Yarn {
                factor: 4.0,
                original_max_pos: 1_000_000,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: Some(1.5),
                mscale_all_dim: Some(0.5),
            },
        )
        .unwrap();
        let expected_mscale = yarn_get_mscale(4.0, 1.5) / yarn_get_mscale(4.0, 0.5);
        assert!((extreme.mscale() - expected_mscale).abs() < 1e-12);
        for (&bf, &yf) in base.inv_freq().iter().zip(extreme.inv_freq().iter()) {
            assert!(yf.is_finite());
            let ratio = yf / bf;
            assert!((0.25 - 1e-12..=1.0 + 1e-12).contains(&ratio));
        }

        // Custom mscale only (no mscale_all_dim) uses `0.1 * mscale * ln(factor) + 1.0`.
        let custom_m = RopeTable::new_with_scaling(
            &b,
            16,
            32,
            10_000.0,
            1.0,
            RopeScaling::Yarn {
                factor: 4.0,
                original_max_pos: 2048,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: Some(2.0),
                mscale_all_dim: None,
            },
        )
        .unwrap();
        assert!((custom_m.mscale() - (0.1 * 2.0 * 4.0f64.ln() + 1.0)).abs() < 1e-12);

        // Reject max_seq_len == 0, seq_len == 0, and usize overflow in slice.
        assert!(RopeTable::new(&b, 0, 32, 10_000.0, 1.0).is_err());
        assert!(base.slice(&b, 0, 0).is_err());
        assert!(base.slice(&b, usize::MAX, 1).is_err());
    }

    #[test]
    fn mrope_interleaved_layout_assigns_thw_cycles_exact() {
        let b = CpuMockBackend::new(DType::F32);
        // rotary_dim = 16 -> half = 8 -> section [4, 2, 2]
        // Interleaved order: T(0), H(1), W(2), T(3), H(4), W(5), T(6), T(7)
        // Matches HuggingFace `apply_interleaved_mrope` (H at 1,4; W at 2,5; T everywhere else).
        let rope = RopeTable::new(&b, 64, 16, 10_000.0, 1.0).unwrap();
        let pos_thw = [[3usize, 7, 11]];
        let (cos_t, sin_t) = rope
            .slice_mrope_with_layout(&b, &pos_thw, [4, 2, 2], true)
            .unwrap();

        let cos_v = b.download(&cos_t).unwrap().to_f32_vec().unwrap();
        let sin_v = b.download(&sin_t).unwrap().to_f32_vec().unwrap();
        let inv = rope.inv_freq();
        let expected_axes = [0usize, 1, 2, 0, 1, 2, 0, 0];
        for (i, &axis) in expected_axes.iter().enumerate() {
            let p = pos_thw[0][axis] as f64;
            let ec = (p * inv[i]).cos() as f32;
            let es = (p * inv[i]).sin() as f32;
            assert_eq!(cos_v[i], ec);
            assert_eq!(cos_v[i + 8], ec);
            assert_eq!(sin_v[i], es);
            assert_eq!(sin_v[i + 8], es);
        }

        // Uniform `[p, p, p]` under interleaved layout is still bit-exact equal to 1D RoPE.
        let (c1d, s1d) = rope.slice(&b, 5, 3).unwrap();
        let (ci, si) = rope
            .slice_mrope_with_layout(&b, &[[5, 5, 5], [6, 6, 6], [7, 7, 7]], [4, 2, 2], true)
            .unwrap();
        assert_eq!(b.download(&c1d).unwrap().data, b.download(&ci).unwrap().data);
        assert_eq!(b.download(&s1d).unwrap().data, b.download(&si).unwrap().data);
    }

    #[test]
    fn llama3_wavelength_rope_scaling_matches_hf_exact() {
        let b = CpuMockBackend::new(DType::F32);
        // Real Llama-3.2-1B / 3B parameters: theta=500000, head_dim=64, factor=32, low=1, high=4, orig=8192
        let base = RopeTable::new(&b, 64, 64, 500_000.0, 1.0).unwrap();
        let llama3 = RopeTable::new_with_scaling(
            &b,
            64,
            64,
            500_000.0,
            1.0,
            RopeScaling::Llama3 {
                factor: 32.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_pos: 8192,
            },
        )
        .unwrap();

        assert_eq!(llama3.mscale(), 1.0);
        let base_f = base.inv_freq();
        let l3_f = llama3.inv_freq();
        let old_ctx = 8192.0f64;
        let low_wl = old_ctx / 1.0;
        let high_wl = old_ctx / 4.0;

        let mut saw_high = false;
        let mut saw_mid = false;
        let mut saw_low = false;
        for (&bf, &lf) in base_f.iter().zip(l3_f.iter()) {
            let wl = 2.0 * PI / bf;
            if wl < high_wl {
                saw_high = true;
                assert!((lf - bf).abs() < 1e-15);
            } else if wl > low_wl {
                saw_low = true;
                assert!((lf - bf / 32.0).abs() < 1e-15);
            } else {
                saw_mid = true;
                let smooth = (old_ctx / wl - 1.0) / (4.0 - 1.0);
                let expected = (1.0 - smooth) * (bf / 32.0) + smooth * bf;
                assert!((lf - expected).abs() < 1e-15);
            }
        }
        assert!(saw_high && saw_mid && saw_low, "expected all 3 wavelength regimes");
    }
}
