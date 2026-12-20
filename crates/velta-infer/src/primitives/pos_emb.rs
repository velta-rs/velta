use crate::core::backend::{BackendTensor, OpBackend};
use crate::core::tensor::HostTensor;
use crate::error::{InferError, InferResult};

/// Precomputed Rotary Positional Embedding (`cos` / `sin`) tables on device.
///
/// Uses half-rotation layout (`[cos_0..cos_{d/2-1}, cos_0..cos_{d/2-1}]`, matching
/// HuggingFace Qwen2/Qwen3/Qwen3.5 and CANN `aclnnRotaryPositionEmbedding` `mode = 0`).
/// Supports both full RoPE (`partial_rotary_factor == 1.0`) and partial RoPE
/// (`rotary_dim < head_dim`, e.g., Qwen3.5 `partial_rotary_factor = 0.25`).
#[derive(Clone)]
pub struct RopeTable {
    cos: BackendTensor, // [max_seq_len, rotary_dim]
    sin: BackendTensor, // [max_seq_len, rotary_dim]
    pub max_seq_len: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
}

impl RopeTable {
    pub fn new(
        backend: &dyn OpBackend,
        max_seq_len: usize,
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: f64,
    ) -> InferResult<Self> {
        let raw_rot = ((head_dim as f64) * partial_rotary_factor).round() as usize;
        let rotary_dim = (raw_rot / 2) * 2;
        if rotary_dim == 0 || rotary_dim > head_dim {
            return Err(InferError::Config(format!(
                "invalid rotary_dim={rotary_dim} for head_dim={head_dim}, partial_rotary_factor={partial_rotary_factor}"
            )));
        }
        let half = rotary_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let exp = (2 * i) as f64 / (rotary_dim as f64);
            inv_freq.push(1.0 / rope_theta.powf(exp));
        }

        let mut cos_vals = vec![0.0f32; max_seq_len * rotary_dim];
        let mut sin_vals = vec![0.0f32; max_seq_len * rotary_dim];
        for pos in 0..max_seq_len {
            let p = pos as f64;
            let row = pos * rotary_dim;
            for i in 0..half {
                let angle = p * inv_freq[i];
                let c = angle.cos() as f32;
                let s = angle.sin() as f32;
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
            max_seq_len,
            head_dim,
            rotary_dim,
        })
    }

    /// Return zero-copy `[1, seq_len, 1, rotary_dim]` slices for `[start_pos..start_pos + seq_len]`.
    pub fn slice(
        &self,
        backend: &dyn OpBackend,
        start_pos: usize,
        seq_len: usize,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        if start_pos + seq_len > self.max_seq_len {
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
}
