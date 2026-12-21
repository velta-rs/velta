use std::fmt;
use std::sync::{Arc, Mutex};

use crate::core::backend::{
    moe_topk_gating_f32_rows, BackendTensor, CpuBuffer, LinearWeight, OpBackend,
};
use crate::core::offload::{
    reconstruct_cpu_expert, PackedExpertDesc, PinnedBuffer, PinnedExpertWeights,
    StagedExpertWeights,
};
use crate::core::tensor::{
    e8m0_to_f32, f4e2m1_to_f32, f8e4m3fn_to_f32, num_elems_of, unpack_f4e2m1_pair,
    unpack_signed_i4, DType, HostTensor,
};
use crate::error::{InferError, InferResult};

/// Deterministic, mathematically exact CPU reference implementation of `OpBackend`.
///
/// Computes accumulations in `f32`/`f64` and quantizes results back to the tensor's
/// `DType` (`BF16`, `F16`, or `F32`) so unit tests validate exact parity on Windows/Linux
/// hosts without requiring NPU hardware.
#[derive(Clone)]
pub struct CpuMockBackend {
    compute_dtype: DType,
    grouped_linear_enabled: bool,
    /// Double-buffered mock staging slots mirroring `CannBackend`'s dual-stream HBM staging pool.
    staging_slots: Arc<Mutex<[Option<CpuBuffer>; 2]>>,
}

impl fmt::Debug for CpuMockBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuMockBackend")
            .field("compute_dtype", &self.compute_dtype)
            .field("grouped_linear_enabled", &self.grouped_linear_enabled)
            .finish()
    }
}

impl Default for CpuMockBackend {
    fn default() -> Self {
        Self::new(DType::F32)
    }
}

impl CpuMockBackend {
    pub fn new(compute_dtype: DType) -> Self {
        Self {
            compute_dtype,
            grouped_linear_enabled: true,
            staging_slots: Arc::new(Mutex::new([None, None])),
        }
    }

    pub fn with_grouped_linear(mut self, enabled: bool) -> Self {
        self.grouped_linear_enabled = enabled;
        self
    }

    fn read_host(&self, t: &BackendTensor) -> InferResult<HostTensor> {
        let buf = t.as_cpu()?;
        HostTensor::from_raw(t.shape().to_vec(), t.dtype(), buf.read_bytes())
    }

    fn write_f32(&self, shape: Vec<usize>, vals: &[f32], dtype: DType) -> InferResult<BackendTensor> {
        let host = HostTensor::from_f32(shape.clone(), vals, dtype)?;
        BackendTensor::from_cpu(CpuBuffer::from_vec(host.data), shape, dtype)
    }

    fn overwrite_f32(&self, dst: &BackendTensor, vals: &[f32]) -> InferResult<()> {
        let host = HostTensor::from_f32(dst.shape().to_vec(), vals, dst.dtype())?;
        dst.as_cpu()?.write_bytes(&host.data)
    }
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> InferResult<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1usize; rank];
    for (i, out_dim) in out.iter_mut().enumerate() {
        let da = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let db = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        if da != db && da != 1 && db != 1 {
            return Err(InferError::Shape(format!(
                "cannot broadcast shapes {a:?} and {b:?}"
            )));
        }
        *out_dim = da.max(db);
    }
    Ok(out)
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn binary_broadcast_op<F>(
    backend: &CpuMockBackend,
    a: &BackendTensor,
    b: &BackendTensor,
    op: F,
) -> InferResult<BackendTensor>
where
    F: Fn(f32, f32) -> f32,
{
    let out_shape = broadcast_shape(a.shape(), b.shape())?;
    let av = backend.read_host(a)?.to_f32_vec()?;
    let bv = backend.read_host(b)?.to_f32_vec()?;
    let rank = out_shape.len();
    let total = num_elems_of(&out_shape);

    if a.shape() == b.shape() {
        let out: Vec<f32> = av.iter().zip(bv.iter()).map(|(&x, &y)| op(x, y)).collect();
        return backend.write_f32(out_shape, &out, a.dtype());
    }

    let a_strides = compute_strides(a.shape());
    let b_strides = compute_strides(b.shape());
    let out_strides = compute_strides(&out_shape);
    let a_pad = rank - a.shape().len();
    let b_pad = rank - b.shape().len();

    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        let mut rem = idx;
        let mut ia = 0usize;
        let mut ib = 0usize;
        for (d, &stride_d) in out_strides.iter().enumerate() {
            let coord = rem / stride_d;
            rem %= stride_d;
            if d >= a_pad {
                let ad = d - a_pad;
                let c = if a.shape()[ad] == 1 { 0 } else { coord };
                ia += c * a_strides[ad];
            }
            if d >= b_pad {
                let bd = d - b_pad;
                let c = if b.shape()[bd] == 1 { 0 } else { coord };
                ib += c * b_strides[bd];
            }
        }
        out.push(op(av[ia], bv[ib]));
    }
    backend.write_f32(out_shape, &out, a.dtype())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32, beta: f32, threshold: f32) -> f32 {
    let bx = beta * x;
    if bx > threshold {
        x
    } else {
        (1.0 + bx.exp()).ln() / beta
    }
}

impl OpBackend for CpuMockBackend {
    fn device_name(&self) -> String {
        format!("CpuMockBackend({:?})", self.compute_dtype)
    }

    fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    fn mem_info(&self) -> InferResult<(usize, usize)> {
        Ok((16 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024))
    }

    fn upload(&self, host: &HostTensor) -> InferResult<BackendTensor> {
        BackendTensor::from_cpu(
            CpuBuffer::from_vec(host.data.clone()),
            host.shape.clone(),
            host.dtype,
        )
    }

    fn upload_into_slice(
        &self,
        dst: &BackendTensor,
        dst_offset_elems: usize,
        src: &HostTensor,
    ) -> InferResult<()> {
        if dst.dtype() != src.dtype {
            return Err(InferError::DType(format!(
                "upload_into_slice dtype mismatch: {:?} vs {:?}",
                dst.dtype(),
                src.dtype
            )));
        }
        let elem_bytes = dst.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("upload_into_slice unsupported for packed I4".into())
        })?;
        dst.as_cpu()?
            .write_bytes_at(dst_offset_elems * elem_bytes, &src.data)
    }

    fn download(&self, tensor: &BackendTensor) -> InferResult<HostTensor> {
        self.read_host(tensor)
    }

    fn supports_native_fp8_block(&self) -> bool {
        true
    }

    fn supports_native_mxfp4(&self) -> bool {
        true
    }

    fn alloc(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        let len = dtype.byte_len(num_elems_of(shape));
        BackendTensor::from_cpu(CpuBuffer::from_vec(vec![0u8; len]), shape.to_vec(), dtype)
    }

    fn zeros(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        self.alloc(shape, dtype)
    }

    fn copy_slice(
        &self,
        dst: &BackendTensor,
        dst_offset_elems: usize,
        src: &BackendTensor,
        src_offset_elems: usize,
        count_elems: usize,
    ) -> InferResult<()> {
        if dst.dtype() != src.dtype() {
            return Err(InferError::DType(format!(
                "copy_slice dtype mismatch: {:?} vs {:?}",
                dst.dtype(),
                src.dtype()
            )));
        }
        let elem_bytes = dst.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("copy_slice does not support packed I4".into())
        })?;
        let d_off = dst_offset_elems * elem_bytes;
        let s_off = src_offset_elems * elem_bytes;
        let len = count_elems * elem_bytes;
        let src_bytes = src.as_cpu()?.read_bytes();
        if s_off + len > src_bytes.len() {
            return Err(InferError::Shape("copy_slice src out of bounds".into()));
        }
        dst.as_cpu()?
            .write_bytes_at(d_off, &src_bytes[s_off..s_off + len])
    }

    fn copy_kv_cache_slot(
        &self,
        cache_bnsd: &BackendTensor,
        new_kv_bnsd: &BackendTensor,
        pos: usize,
    ) -> InferResult<()> {
        let cs = cache_bnsd.shape();
        let ns = new_kv_bnsd.shape();
        if cs.len() != 4 || ns.len() != 4 {
            return Err(InferError::Shape(format!(
                "copy_kv_cache_slot expects 4D BNSD tensors, got cache={cs:?}, new={ns:?}"
            )));
        }
        let (b, n_kv, max_seq, head_dim) = (cs[0], cs[1], cs[2], cs[3]);
        let (nb, nn_kv, new_len, n_hd) = (ns[0], ns[1], ns[2], ns[3]);
        if b != 1 || nb != 1 || n_kv != nn_kv || head_dim != n_hd || pos + new_len > max_seq {
            return Err(InferError::Shape(format!(
                "copy_kv_cache_slot incompatible shapes cache={cs:?}, new={ns:?}, pos={pos}"
            )));
        }
        for h in 0..n_kv {
            let dst_off = (h * max_seq + pos) * head_dim;
            let src_off = h * new_len * head_dim;
            self.copy_slice(cache_bnsd, dst_off, new_kv_bnsd, src_off, new_len * head_dim)?;
        }
        Ok(())
    }

    fn reshape(&self, tensor: &BackendTensor, new_shape: &[usize]) -> InferResult<BackendTensor> {
        if num_elems_of(new_shape) != tensor.num_elems() {
            return Err(InferError::Shape(format!(
                "cannot reshape {:?} ({}) to {:?} ({})",
                tensor.shape(),
                tensor.num_elems(),
                new_shape,
                num_elems_of(new_shape)
            )));
        }
        BackendTensor::from_cpu(tensor.as_cpu()?.clone(), new_shape.to_vec(), tensor.dtype())
    }

    fn slice_dim0(
        &self,
        tensor: &BackendTensor,
        start: usize,
        len: usize,
    ) -> InferResult<BackendTensor> {
        let sh = tensor.shape();
        if sh.is_empty() || start + len > sh[0] {
            return Err(InferError::Shape(format!(
                "slice_dim0 [{start}..+{len}] out of bounds for {sh:?}"
            )));
        }
        let elem_bytes = tensor.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("slice_dim0 unsupported for packed I4".into())
        })?;
        let inner: usize = sh[1..].iter().copied().product();
        let row_bytes = inner * elem_bytes;
        let sub = tensor.as_cpu()?.subslice(start * row_bytes, len * row_bytes)?;
        let mut new_shape = sh.to_vec();
        new_shape[0] = len;
        BackendTensor::from_cpu(sub, new_shape, tensor.dtype())
    }

    fn transpose_bsnd_to_bnsd(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 4 {
            return Err(InferError::Shape(format!(
                "transpose_bsnd_to_bnsd requires 4D tensor, got {sh:?}"
            )));
        }
        let (b, s, n, d) = (sh[0], sh[1], sh[2], sh[3]);
        if s == 1 {
            return self.reshape(x, &[b, n, s, d]);
        }
        let elem_bytes = x.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("transpose unsupported for packed I4".into())
        })?;
        let src = x.as_cpu()?.read_bytes();
        let mut dst = vec![0u8; src.len()];
        for bi in 0..b {
            for si in 0..s {
                for ni in 0..n {
                    let s_idx = (((bi * s + si) * n + ni) * d) * elem_bytes;
                    let d_idx = (((bi * n + ni) * s + si) * d) * elem_bytes;
                    dst[d_idx..d_idx + d * elem_bytes]
                        .copy_from_slice(&src[s_idx..s_idx + d * elem_bytes]);
                }
            }
        }
        BackendTensor::from_cpu(CpuBuffer::from_vec(dst), vec![b, n, s, d], x.dtype())
    }

    fn transpose_bnsd_to_bsnd(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 4 {
            return Err(InferError::Shape(format!(
                "transpose_bnsd_to_bsnd requires 4D tensor, got {sh:?}"
            )));
        }
        let (b, n, s, d) = (sh[0], sh[1], sh[2], sh[3]);
        if s == 1 {
            return self.reshape(x, &[b, s, n, d]);
        }
        let elem_bytes = x.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("transpose unsupported for packed I4".into())
        })?;
        let src = x.as_cpu()?.read_bytes();
        let mut dst = vec![0u8; src.len()];
        for bi in 0..b {
            for ni in 0..n {
                for si in 0..s {
                    let s_idx = (((bi * n + ni) * s + si) * d) * elem_bytes;
                    let d_idx = (((bi * s + si) * n + ni) * d) * elem_bytes;
                    dst[d_idx..d_idx + d * elem_bytes]
                        .copy_from_slice(&src[s_idx..s_idx + d * elem_bytes]);
                }
            }
        }
        BackendTensor::from_cpu(CpuBuffer::from_vec(dst), vec![b, s, n, d], x.dtype())
    }

    fn split_interleaved_halves(
        &self,
        src: &BackendTensor,
        rows: usize,
        half_dim: usize,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let elem_bytes = src.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("split_interleaved_halves unsupported for packed I4".into())
        })?;
        let half_bytes = half_dim * elem_bytes;
        let row_bytes = 2 * half_bytes;
        let raw = src.as_cpu()?.read_bytes();
        if raw.len() != rows * row_bytes {
            return Err(InferError::Shape(format!(
                "split_interleaved_halves byte length {} != rows({rows}) * 2 * half({half_dim})",
                raw.len()
            )));
        }
        let mut left = Vec::with_capacity(rows * half_bytes);
        let mut right = Vec::with_capacity(rows * half_bytes);
        for r in 0..rows {
            let base = r * row_bytes;
            left.extend_from_slice(&raw[base..base + half_bytes]);
            right.extend_from_slice(&raw[base + half_bytes..base + row_bytes]);
        }
        Ok((
            BackendTensor::from_cpu(CpuBuffer::from_vec(left), vec![rows, half_dim], src.dtype())?,
            BackendTensor::from_cpu(CpuBuffer::from_vec(right), vec![rows, half_dim], src.dtype())?,
        ))
    }

    fn split_qkv_columns(
        &self,
        src: &BackendTensor,
        seq_len: usize,
        key_dim: usize,
        value_dim: usize,
    ) -> InferResult<(BackendTensor, BackendTensor, BackendTensor)> {
        let elem_bytes = src.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("split_qkv_columns unsupported for packed I4".into())
        })?;
        let kb = key_dim * elem_bytes;
        let vb = value_dim * elem_bytes;
        let row_b = 2 * kb + vb;
        let raw = src.as_cpu()?.read_bytes();
        if raw.len() != seq_len * row_b {
            return Err(InferError::Shape(format!(
                "split_qkv_columns byte len {} != expected {}",
                raw.len(),
                seq_len * row_b
            )));
        }
        let mut q = Vec::with_capacity(seq_len * kb);
        let mut k = Vec::with_capacity(seq_len * kb);
        let mut v = Vec::with_capacity(seq_len * vb);
        for t in 0..seq_len {
            let base = t * row_b;
            q.extend_from_slice(&raw[base..base + kb]);
            k.extend_from_slice(&raw[base + kb..base + 2 * kb]);
            v.extend_from_slice(&raw[base + 2 * kb..base + row_b]);
        }
        let dt = src.dtype();
        Ok((
            BackendTensor::from_cpu(CpuBuffer::from_vec(q), vec![seq_len, key_dim], dt)?,
            BackendTensor::from_cpu(CpuBuffer::from_vec(k), vec![seq_len, key_dim], dt)?,
            BackendTensor::from_cpu(CpuBuffer::from_vec(v), vec![seq_len, value_dim], dt)?,
        ))
    }

    fn sync(&self) -> InferResult<()> {
        Ok(())
    }

    fn embedding(
        &self,
        weight: &BackendTensor,
        indices: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let wsh = weight.shape();
        if wsh.len() != 2 {
            return Err(InferError::Shape(format!(
                "embedding weight must be 2D [V, H], got {wsh:?}"
            )));
        }
        let (vocab, hidden) = (wsh[0], wsh[1]);
        let elem_bytes = weight.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("embedding weight cannot be packed I4".into())
        })?;
        let idx_vals = self.read_host(indices)?.to_i64_vec()?;
        let w_bytes = weight.as_cpu()?.read_bytes();
        let row_bytes = hidden * elem_bytes;
        let mut out = Vec::with_capacity(idx_vals.len() * row_bytes);
        for &id in &idx_vals {
            if id < 0 || (id as usize) >= vocab {
                return Err(InferError::Runtime(format!(
                    "embedding index {id} out of range for vocab_size={vocab}"
                )));
            }
            let off = (id as usize) * row_bytes;
            out.extend_from_slice(&w_bytes[off..off + row_bytes]);
        }
        let mut out_shape = indices.shape().to_vec();
        out_shape.push(hidden);
        BackendTensor::from_cpu(CpuBuffer::from_vec(out), out_shape, weight.dtype())
    }

    fn rms_norm(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        eps: f64,
    ) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.is_empty() {
            return Err(InferError::Shape("rms_norm input must be >= 1D".into()));
        }
        let hidden = *sh.last().unwrap();
        if weight.shape() != [hidden] {
            return Err(InferError::Shape(format!(
                "rms_norm weight {:?} does not match last dim {hidden}",
                weight.shape()
            )));
        }
        let xv = self.read_host(x)?.to_f32_vec()?;
        let wv = self.read_host(weight)?.to_f32_vec()?;
        let rows = xv.len() / hidden;
        let mut out = vec![0.0f32; xv.len()];
        for r in 0..rows {
            let row = &xv[r * hidden..(r + 1) * hidden];
            let mean_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                / (hidden as f64);
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            let dst = &mut out[r * hidden..(r + 1) * hidden];
            for c in 0..hidden {
                dst[c] = ((row[c] as f64) * inv_rms * (wv[c] as f64)) as f32;
            }
        }
        self.write_f32(sh.to_vec(), &out, x.dtype())
    }

    fn add_rms_norm(
        &self,
        x1: &BackendTensor,
        x2: &BackendTensor,
        weight: &BackendTensor,
        eps: f64,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let sum = self.add(x1, x2)?;
        let normed = self.rms_norm(&sum, weight, eps)?;
        Ok((normed, sum))
    }

    fn rope(
        &self,
        x_bsnd: &BackendTensor,
        cos: &BackendTensor,
        sin: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let xsh = x_bsnd.shape();
        let csh = cos.shape();
        let ssh = sin.shape();
        if xsh.len() != 4 || csh.len() != 4 || ssh.len() != 4 {
            return Err(InferError::Shape(format!(
                "rope expects 4D tensors x={xsh:?}, cos={csh:?}, sin={ssh:?}"
            )));
        }
        let (b, s, n, d) = (xsh[0], xsh[1], xsh[2], xsh[3]);
        let rotary_dim = csh[3];
        if csh != [1, s, 1, rotary_dim]
            || ssh != [1, s, 1, rotary_dim]
            || rotary_dim > d
            || !rotary_dim.is_multiple_of(2)
        {
            return Err(InferError::Shape(format!(
                "invalid rope shapes x={xsh:?}, cos={csh:?}, sin={ssh:?}"
            )));
        }
        let half = rotary_dim / 2;
        let xv = self.read_host(x_bsnd)?.to_f32_vec()?;
        let cv = self.read_host(cos)?.to_f32_vec()?;
        let sv = self.read_host(sin)?.to_f32_vec()?;
        let mut out = xv.clone();

        for bi in 0..b {
            for si in 0..s {
                let cs_off = si * rotary_dim;
                for ni in 0..n {
                    let base = ((bi * s + si) * n + ni) * d;
                    for i in 0..half {
                        let x0 = xv[base + i];
                        let x1 = xv[base + i + half];
                        let c0 = cv[cs_off + i];
                        let s0 = sv[cs_off + i];
                        let c1 = cv[cs_off + i + half];
                        let s1 = sv[cs_off + i + half];
                        out[base + i] = x0 * c0 - x1 * s0;
                        out[base + i + half] = x1 * c1 + x0 * s1;
                    }
                }
            }
        }
        self.write_f32(xsh.to_vec(), &out, x_bsnd.dtype())
    }

    fn linear(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let xsh = x.shape();
        let wsh = weight_kn.shape();
        if xsh.is_empty() || wsh.len() != 2 {
            return Err(InferError::Shape(format!(
                "linear invalid shapes x={xsh:?}, w={wsh:?}"
            )));
        }
        let k = *xsh.last().unwrap();
        let (wk, n) = (wsh[0], wsh[1]);
        if k != wk {
            return Err(InferError::Shape(format!(
                "linear K mismatch: x={xsh:?}, w={wsh:?}"
            )));
        }
        let m = x.num_elems() / k;
        let xv = self.read_host(x)?.to_f32_vec()?;
        let wv = self.read_host(weight_kn)?.to_f32_vec()?;
        let bv = match bias {
            Some(b) => {
                if b.shape() != [n] {
                    return Err(InferError::Shape(format!(
                        "linear bias shape {:?} != [{n}]",
                        b.shape()
                    )));
                }
                Some(self.read_host(b)?.to_f32_vec()?)
            }
            None => None,
        };

        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            let x_row = &xv[row * k..(row + 1) * k];
            let mut acc = vec![0.0f64; n];
            for (kk, &x_elem) in x_row.iter().enumerate() {
                let xval = x_elem as f64;
                let w_row = &wv[kk * n..(kk + 1) * n];
                for (a, &w_elem) in acc.iter_mut().zip(w_row.iter()) {
                    *a += xval * (w_elem as f64);
                }
            }
            let o_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let b_val = bv.as_ref().map_or(0.0f64, |b| b[col] as f64);
                o_row[col] = (acc[col] + b_val) as f32;
            }
        }
        let mut out_shape = xsh[..xsh.len() - 1].to_vec();
        out_shape.push(n);
        self.write_f32(out_shape, &out, x.dtype())
    }

    fn linear_nt(&self, a: &BackendTensor, b_nk: &BackendTensor) -> InferResult<BackendTensor> {
        let ash = a.shape();
        let bsh = b_nk.shape();
        if ash.len() != 2 || bsh.len() != 2 {
            return Err(InferError::Shape(format!(
                "linear_nt requires 2D tensors a=[M, K] and b_nk=[N, K], got a={ash:?}, b_nk={bsh:?}"
            )));
        }
        let (m, k) = (ash[0], ash[1]);
        let (n, bk) = (bsh[0], bsh[1]);
        if k != bk {
            return Err(InferError::Shape(format!(
                "linear_nt K mismatch: a={ash:?}, b_nk={bsh:?}"
            )));
        }
        if a.dtype() != b_nk.dtype() {
            return Err(InferError::DType(format!(
                "linear_nt dtype mismatch: a={:?} vs b_nk={:?}",
                a.dtype(),
                b_nk.dtype()
            )));
        }
        if !matches!(a.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            return Err(InferError::DType(format!(
                "linear_nt requires floating-point dtype (F32/F16/BF16), got {:?}",
                a.dtype()
            )));
        }

        let av = self.read_host(a)?.to_f32_vec()?;
        let bv = self.read_host(b_nk)?.to_f32_vec()?;
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            let a_row = &av[row * k..(row + 1) * k];
            let o_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let b_row = &bv[col * k..(col + 1) * k];
                let mut acc = 0.0f64;
                for (&ae, &be) in a_row.iter().zip(b_row.iter()) {
                    acc += (ae as f64) * (be as f64);
                }
                o_row[col] = acc as f32;
            }
        }
        self.write_f32(vec![m, n], &out, a.dtype())
    }

    fn linear_w4a16(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale: &BackendTensor,
        offset: Option<&BackendTensor>,
        group_size: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let xsh = x.shape();
        let wsh = weight_kn.shape();
        if xsh.is_empty() || wsh.len() != 2 {
            return Err(InferError::Shape(format!(
                "linear_w4a16 invalid shapes x={xsh:?}, w={wsh:?}, group={group_size}"
            )));
        }
        let k = *xsh.last().unwrap();
        let (wk, n) = (wsh[0], wsh[1]);
        let eff_group = if group_size == 0 { k } else { group_size };
        if k != wk || eff_group == 0 || !k.is_multiple_of(eff_group) {
            return Err(InferError::Shape(format!(
                "linear_w4a16 K={k} incompatible with w={wsh:?}, group_size={group_size}"
            )));
        }
        let num_groups = k / eff_group;
        if scale.shape() != [num_groups, n] {
            return Err(InferError::Shape(format!(
                "linear_w4a16 scale {:?} != [{num_groups}, {n}]",
                scale.shape()
            )));
        }
        let xv = self.read_host(x)?.to_f32_vec()?;
        let sv = self.read_host(scale)?.to_f32_vec()?;
        let ov = match offset {
            Some(o) => {
                if o.shape() != [num_groups, n] {
                    return Err(InferError::Shape(format!(
                        "linear_w4a16 offset {:?} != [{num_groups}, {n}]",
                        o.shape()
                    )));
                }
                Some(self.read_host(o)?.to_f32_vec()?)
            }
            None => None,
        };
        let bv = match bias {
            Some(b) => Some(self.read_host(b)?.to_f32_vec()?),
            None => None,
        };

        let w_bytes = weight_kn.as_cpu()?.read_bytes();
        let is_i4 = match weight_kn.dtype() {
            DType::I4 => true,
            DType::I8 => false,
            other => {
                return Err(InferError::DType(format!(
                    "linear_w4a16 requires I4 or I8 weight, got {other:?}"
                )))
            }
        };

        let m = x.num_elems() / k;
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            let x_row = &xv[row * k..(row + 1) * k];
            let mut acc = vec![0.0f64; n];
            for (kk, &x_elem) in x_row.iter().enumerate() {
                let g = kk / eff_group;
                let xval = x_elem as f64;
                let s_row = &sv[g * n..(g + 1) * n];
                let o_row = ov.as_ref().map(|v| &v[g * n..(g + 1) * n]);
                for (col, acc_col) in acc.iter_mut().enumerate() {
                    let linear_idx = kk * n + col;
                    let q_i8 = if is_i4 {
                        let byte = w_bytes[linear_idx / 2];
                        let nib = if linear_idx.is_multiple_of(2) {
                            byte & 0x0F
                        } else {
                            byte >> 4
                        };
                        unpack_signed_i4(nib)
                    } else {
                        w_bytes[linear_idx] as i8
                    };
                    let off = o_row.map_or(0.0f64, |r| r[col] as f64);
                    // Matches CANN aclnnWeightQuantBatchMatmulV2/V3: w_hat = (w + offset) * scale
                    let w_hat = ((q_i8 as f64) + off) * (s_row[col] as f64);
                    *acc_col += xval * w_hat;
                }
            }
            let o_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let b = bv.as_ref().map_or(0.0f64, |v| v[col] as f64);
                o_row[col] = (acc[col] + b) as f32;
            }
        }

        let mut out_shape = xsh[..xsh.len() - 1].to_vec();
        out_shape.push(n);
        self.write_f32(out_shape, &out, x.dtype())
    }

    fn linear_fp8_block(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale_kn: &BackendTensor,
        block_k: usize,
        block_n: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let xsh = x.shape();
        let wsh = weight_kn.shape();
        let ssh = scale_kn.shape();
        if xsh.is_empty() || wsh.len() != 2 || ssh.len() != 2 {
            return Err(InferError::Shape(format!(
                "linear_fp8_block invalid shapes x={xsh:?}, w={wsh:?}, scale={ssh:?}"
            )));
        }
        if weight_kn.dtype() != DType::F8E4M3FN {
            return Err(InferError::DType(format!(
                "linear_fp8_block requires F8E4M3FN weight, got {:?}",
                weight_kn.dtype()
            )));
        }
        let (k, n) = (wsh[0], wsh[1]);
        if *xsh.last().unwrap() != k || block_k == 0 || block_n == 0 {
            return Err(InferError::Shape(format!(
                "linear_fp8_block mismatched dims x={xsh:?}, w={wsh:?}, block=({block_k},{block_n})"
            )));
        }
        let (gk, gn) = (k.div_ceil(block_k), n.div_ceil(block_n));
        if ssh != [gk, gn] {
            return Err(InferError::Shape(format!(
                "linear_fp8_block scale shape {ssh:?} != [{gk}, {gn}]"
            )));
        }

        let xv = self.read_host(x)?.to_f32_vec()?;
        let w_bytes = weight_kn.as_cpu()?.read_bytes();
        let sv = self.read_host(scale_kn)?.to_f32_vec()?;
        let bv = match bias {
            Some(b) => Some(self.read_host(b)?.to_f32_vec()?),
            None => None,
        };

        let m = x.num_elems() / k;
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            let x_row = &xv[row * k..(row + 1) * k];
            let mut acc = vec![0.0f64; n];
            for (kk, &x_elem) in x_row.iter().enumerate() {
                let bk = kk / block_k;
                let xval = x_elem as f64;
                let w_row = &w_bytes[kk * n..(kk + 1) * n];
                let s_row = &sv[bk * gn..(bk + 1) * gn];
                for (col, acc_col) in acc.iter_mut().enumerate() {
                    let bn = col / block_n;
                    let w_hat = (f8e4m3fn_to_f32(w_row[col]) as f64) * (s_row[bn] as f64);
                    *acc_col += xval * w_hat;
                }
            }
            let o_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let b = bv.as_ref().map_or(0.0f64, |v| v[col] as f64);
                o_row[col] = (acc[col] + b) as f32;
            }
        }

        let mut out_shape = xsh[..xsh.len() - 1].to_vec();
        out_shape.push(n);
        self.write_f32(out_shape, &out, x.dtype())
    }

    fn linear_mxfp4(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale_kn: &BackendTensor,
        group_size: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let xsh = x.shape();
        let wsh = weight_kn.shape();
        let ssh = scale_kn.shape();
        if xsh.is_empty() || wsh.len() != 2 || ssh.len() != 2 {
            return Err(InferError::Shape(format!(
                "linear_mxfp4 invalid shapes x={xsh:?}, w={wsh:?}, scale={ssh:?}"
            )));
        }
        if weight_kn.dtype() != DType::F4E2M1 || scale_kn.dtype() != DType::F8E8M0 {
            return Err(InferError::DType(format!(
                "linear_mxfp4 requires F4E2M1 weight and F8E8M0 scale, got {:?} and {:?}",
                weight_kn.dtype(),
                scale_kn.dtype()
            )));
        }
        let (k, n) = (wsh[0], wsh[1]);
        if *xsh.last().unwrap() != k || group_size == 0 || !k.is_multiple_of(group_size) {
            return Err(InferError::Shape(format!(
                "linear_mxfp4 mismatched dims x={xsh:?}, w={wsh:?}, group_size={group_size}"
            )));
        }
        let num_groups = k / group_size;
        if ssh != [num_groups, n] {
            return Err(InferError::Shape(format!(
                "linear_mxfp4 scale shape {ssh:?} != [{num_groups}, {n}]"
            )));
        }

        let xv = self.read_host(x)?.to_f32_vec()?;
        let w_bytes = weight_kn.as_cpu()?.read_bytes();
        let s_bytes = scale_kn.as_cpu()?.read_bytes();
        let bv = match bias {
            Some(b) => Some(self.read_host(b)?.to_f32_vec()?),
            None => None,
        };

        let m = x.num_elems() / k;
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            let x_row = &xv[row * k..(row + 1) * k];
            let mut acc = vec![0.0f64; n];
            for (kk, &x_elem) in x_row.iter().enumerate() {
                let g = kk / group_size;
                let xval = x_elem as f64;
                let s_row = &s_bytes[g * n..(g + 1) * n];
                for (col, acc_col) in acc.iter_mut().enumerate() {
                    let linear_idx = kk * n + col;
                    let (lo, hi) = unpack_f4e2m1_pair(w_bytes[linear_idx / 2]);
                    let nib = if linear_idx.is_multiple_of(2) { lo } else { hi };
                    let w_hat = (f4e2m1_to_f32(nib) as f64) * (e8m0_to_f32(s_row[col]) as f64);
                    *acc_col += xval * w_hat;
                }
            }
            let o_row = &mut out[row * n..(row + 1) * n];
            for col in 0..n {
                let b = bv.as_ref().map_or(0.0f64, |v| v[col] as f64);
                o_row[col] = (acc[col] + b) as f32;
            }
        }

        let mut out_shape = xsh[..xsh.len() - 1].to_vec();
        out_shape.push(n);
        self.write_f32(out_shape, &out, x.dtype())
    }

    fn silu(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let xv = self.read_host(x)?.to_f32_vec()?;
        let out: Vec<f32> = xv.into_iter().map(silu_f32).collect();
        self.write_f32(x.shape().to_vec(), &out, x.dtype())
    }

    fn swiglu(&self, gate_up: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = gate_up.shape();
        if sh.is_empty() {
            return Err(InferError::Shape("swiglu requires rank >= 1".into()));
        }
        let last = *sh.last().unwrap();
        if last == 0 || !last.is_multiple_of(2) {
            return Err(InferError::Shape(format!(
                "swiglu requires positive even last dim, got {sh:?}"
            )));
        }
        let inter = last / 2;
        let rows = gate_up.num_elems() / last;
        let (gate, up) = self.split_interleaved_halves(gate_up, rows, inter)?;
        let act = self.silu(&gate)?;
        let prod = self.mul(&act, &up)?;
        let mut out_shape = sh[..sh.len() - 1].to_vec();
        out_shape.push(inter);
        self.reshape(&prod, &out_shape)
    }

    fn grouped_linear_into(
        &self,
        xs: &[BackendTensor],
        weights: &[&LinearWeight],
        outs: &[BackendTensor],
    ) -> InferResult<bool> {
        if xs.len() != weights.len() || xs.len() != outs.len() {
            return Err(InferError::Shape(format!(
                "grouped_linear_into list length mismatch: xs={}, weights={}, outs={}",
                xs.len(),
                weights.len(),
                outs.len()
            )));
        }
        if !self.grouped_linear_enabled || xs.is_empty() {
            return Ok(false);
        }
        let all_dense = weights.iter().all(|w| matches!(w, LinearWeight::Dense(_)));
        let all_w4a16 = weights
            .iter()
            .all(|w| matches!(w, LinearWeight::QuantW4A16(_)));
        if !all_dense && !all_w4a16 {
            return Ok(false);
        }
        for ((x, w), out) in xs.iter().zip(weights.iter()).zip(outs.iter()) {
            let xsh = x.shape();
            let osh = out.shape();
            if xsh.len() != 2 || osh.len() != 2 || xsh[0] != osh[0] {
                return Err(InferError::Shape(format!(
                    "grouped_linear_into expects 2D [M, K] -> [M, N], got x={xsh:?}, out={osh:?}"
                )));
            }
            let y = w.forward(self, x)?;
            if y.shape() != osh || y.dtype() != out.dtype() {
                return Err(InferError::Shape(format!(
                    "grouped_linear_into output mismatch: computed {:?}/{:?} vs dst {:?}/{:?}",
                    y.shape(),
                    y.dtype(),
                    osh,
                    out.dtype()
                )));
            }
            let bytes = y.as_cpu()?.read_bytes();
            out.as_cpu()?.write_bytes(&bytes)?;
        }
        Ok(true)
    }

    fn sigmoid(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let xv = self.read_host(x)?.to_f32_vec()?;
        let out: Vec<f32> = xv.into_iter().map(sigmoid_f32).collect();
        self.write_f32(x.shape().to_vec(), &out, x.dtype())
    }

    fn softplus(&self, x: &BackendTensor, beta: f32, threshold: f32) -> InferResult<BackendTensor> {
        let xv = self.read_host(x)?.to_f32_vec()?;
        let out: Vec<f32> = xv
            .into_iter()
            .map(|v| softplus_f32(v, beta, threshold))
            .collect();
        self.write_f32(x.shape().to_vec(), &out, x.dtype())
    }

    fn exp(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let xv = self.read_host(x)?.to_f32_vec()?;
        let out: Vec<f32> = xv.into_iter().map(f32::exp).collect();
        self.write_f32(x.shape().to_vec(), &out, x.dtype())
    }

    fn mul(&self, a: &BackendTensor, b: &BackendTensor) -> InferResult<BackendTensor> {
        binary_broadcast_op(self, a, b, |x, y| x * y)
    }

    fn muls(&self, a: &BackendTensor, scalar: f32) -> InferResult<BackendTensor> {
        let av = self.read_host(a)?.to_f32_vec()?;
        let out: Vec<f32> = av.into_iter().map(|x| x * scalar).collect();
        self.write_f32(a.shape().to_vec(), &out, a.dtype())
    }

    fn add(&self, a: &BackendTensor, b: &BackendTensor) -> InferResult<BackendTensor> {
        binary_broadcast_op(self, a, b, |x, y| x + y)
    }

    fn inplace_add(&self, dst: &BackendTensor, other: &BackendTensor) -> InferResult<()> {
        self.inplace_add_scaled(dst, other, 1.0)
    }

    fn inplace_add_scaled(
        &self,
        dst: &BackendTensor,
        other: &BackendTensor,
        alpha: f32,
    ) -> InferResult<()> {
        let sum = binary_broadcast_op(self, dst, other, |a, b| a + alpha * b)?;
        if sum.shape() != dst.shape() {
            return Err(InferError::Shape(format!(
                "inplace_add_scaled shape mismatch: dst={:?}, sum={:?}",
                dst.shape(),
                sum.shape()
            )));
        }
        let bytes = sum.as_cpu()?.read_bytes();
        dst.as_cpu()?.write_bytes(&bytes)
    }

    fn cast(&self, x: &BackendTensor, target: DType) -> InferResult<BackendTensor> {
        if x.dtype() == target {
            return Ok(x.clone());
        }
        let host = self.read_host(x)?.cast_to(target)?;
        self.upload(&host)
    }

    fn l2_norm_last_dim(&self, x: &BackendTensor, eps: f64) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.is_empty() {
            return Err(InferError::Shape("l2_norm_last_dim requires >= 1D".into()));
        }
        let d = *sh.last().unwrap();
        let xv = self.read_host(x)?.to_f32_vec()?;
        let rows = xv.len() / d;
        let mut out = vec![0.0f32; xv.len()];
        for r in 0..rows {
            let row = &xv[r * d..(r + 1) * d];
            let sq_sum: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = 1.0 / (sq_sum + eps).sqrt();
            let dst = &mut out[r * d..(r + 1) * d];
            for c in 0..d {
                dst[c] = ((row[c] as f64) * inv) as f32;
            }
        }
        self.write_f32(sh.to_vec(), &out, x.dtype())
    }

    fn gqa_attention_prefill(
        &self,
        q_bnsd: &BackendTensor,
        k_bnsd: &BackendTensor,
        v_bnsd: &BackendTensor,
        num_heads: usize,
        num_kv_heads: usize,
        scale: f64,
    ) -> InferResult<BackendTensor> {
        let qsh = q_bnsd.shape();
        let ksh = k_bnsd.shape();
        let vsh = v_bnsd.shape();
        if qsh.len() != 4 || ksh.len() != 4 || vsh.len() != 4 {
            return Err(InferError::Shape(format!(
                "gqa_attention_prefill expects 4D BNSD tensors: q={qsh:?}, k={ksh:?}, v={vsh:?}"
            )));
        }
        let (b, nh, q_len, d) = (qsh[0], qsh[1], qsh[2], qsh[3]);
        let (kb, nkv, kv_len, kd) = (ksh[0], ksh[1], ksh[2], ksh[3]);
        if b != 1 || kb != 1 || nh != num_heads || nkv != num_kv_heads || kd != d || vsh != ksh {
            return Err(InferError::Shape(format!(
                "gqa_attention_prefill mismatched dims q={qsh:?}, k={ksh:?}, v={vsh:?}"
            )));
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(InferError::Shape(format!(
                "num_heads ({num_heads}) not divisible by num_kv_heads ({num_kv_heads})"
            )));
        }
        let group = num_heads / num_kv_heads;
        let qv = self.read_host(q_bnsd)?.to_f32_vec()?;
        let kv = self.read_host(k_bnsd)?.to_f32_vec()?;
        let vv = self.read_host(v_bnsd)?.to_f32_vec()?;

        let mut out = vec![0.0f32; num_heads * q_len * d];
        let causal_offset = kv_len.saturating_sub(q_len);

        for h in 0..num_heads {
            let kv_h = h / group;
            for qi in 0..q_len {
                let max_k = (causal_offset + qi).min(kv_len - 1);
                let q_row = &qv[(h * q_len + qi) * d..(h * q_len + qi + 1) * d];
                let mut scores = Vec::with_capacity(max_k + 1);
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..=max_k {
                    let k_row = &kv[(kv_h * kv_len + ki) * d..(kv_h * kv_len + ki + 1) * d];
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        dot += (q_row[j] as f64) * (k_row[j] as f64);
                    }
                    let s = dot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_denom = 1.0 / denom;
                let mut acc = vec![0.0f64; d];
                for (ki, &p) in scores.iter().enumerate() {
                    let w = p * inv_denom;
                    let v_row = &vv[(kv_h * kv_len + ki) * d..(kv_h * kv_len + ki + 1) * d];
                    for (a, &v_elem) in acc.iter_mut().zip(v_row.iter()) {
                        *a += w * (v_elem as f64);
                    }
                }
                let o_row = &mut out[(h * q_len + qi) * d..(h * q_len + qi + 1) * d];
                for (o, &a) in o_row.iter_mut().zip(acc.iter()) {
                    *o = a as f32;
                }
            }
        }
        self.write_f32(vec![1, num_heads, q_len, d], &out, q_bnsd.dtype())
    }

    fn gqa_attention_bidirectional(
        &self,
        q_bnsd: &BackendTensor,
        k_bnsd: &BackendTensor,
        v_bnsd: &BackendTensor,
        num_heads: usize,
        scale: f64,
    ) -> InferResult<BackendTensor> {
        let qsh = q_bnsd.shape();
        if qsh.len() != 4
            || qsh[0] != 1
            || qsh[1] != num_heads
            || k_bnsd.shape() != qsh
            || v_bnsd.shape() != qsh
        {
            return Err(InferError::Shape(format!(
                "gqa_attention_bidirectional expects matching [1, {num_heads}, S, D], got q={qsh:?}, k={:?}, v={:?}",
                k_bnsd.shape(),
                v_bnsd.shape()
            )));
        }
        let s = qsh[2];
        let d = qsh[3];
        let qv = self.read_host(q_bnsd)?.to_f32_vec()?;
        let kv = self.read_host(k_bnsd)?.to_f32_vec()?;
        let vv = self.read_host(v_bnsd)?.to_f32_vec()?;

        let mut out = vec![0.0f32; num_heads * s * d];
        let mut scores = vec![0.0f64; s];
        for h in 0..num_heads {
            let h_base = h * s * d;
            for qi in 0..s {
                let q_row = &qv[h_base + qi * d..h_base + (qi + 1) * d];
                let mut max_s = f64::NEG_INFINITY;
                for (ki, slot) in scores.iter_mut().enumerate().take(s) {
                    let k_row = &kv[h_base + ki * d..h_base + (ki + 1) * d];
                    let mut dot = 0.0f64;
                    for j in 0..d {
                        dot += (q_row[j] as f64) * (k_row[j] as f64);
                    }
                    let val = dot * scale;
                    *slot = val;
                    if val > max_s {
                        max_s = val;
                    }
                }
                let mut sum_exp = 0.0f64;
                for slot in &mut scores {
                    *slot = (*slot - max_s).exp();
                    sum_exp += *slot;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let o_row = &mut out[h_base + qi * d..h_base + (qi + 1) * d];
                for j in 0..d {
                    let mut acc = 0.0f64;
                    for (ki, &w) in scores.iter().enumerate().take(s) {
                        acc += (w * inv_sum) * (vv[h_base + ki * d + j] as f64);
                    }
                    o_row[j] = acc as f32;
                }
            }
        }
        self.write_f32(qsh.to_vec(), &out, q_bnsd.dtype())
    }

    fn gqa_attention_decode(
        &self,
        q_bnsd: &BackendTensor,
        k_cache_bnsd: &BackendTensor,
        v_cache_bnsd: &BackendTensor,
        num_heads: usize,
        num_kv_heads: usize,
        kv_len: usize,
        scale: f64,
    ) -> InferResult<BackendTensor> {
        let qsh = q_bnsd.shape();
        let ksh = k_cache_bnsd.shape();
        let vsh = v_cache_bnsd.shape();
        if qsh.len() != 4 || ksh.len() != 4 || vsh.len() != 4 {
            return Err(InferError::Shape("gqa_attention_decode expects 4D BNSD".into()));
        }
        let (b, nh, q_len, d) = (qsh[0], qsh[1], qsh[2], qsh[3]);
        let (kb, nkv, max_seq, kd) = (ksh[0], ksh[1], ksh[2], ksh[3]);
        if b != 1
            || kb != 1
            || q_len != 1
            || nh != num_heads
            || nkv != num_kv_heads
            || kd != d
            || vsh != ksh
            || kv_len == 0
            || kv_len > max_seq
        {
            return Err(InferError::Shape(format!(
                "gqa_attention_decode invalid dims q={qsh:?}, cache={ksh:?}, kv_len={kv_len}"
            )));
        }
        let group = num_heads / num_kv_heads;
        let qv = self.read_host(q_bnsd)?.to_f32_vec()?;
        let kv = self.read_host(k_cache_bnsd)?.to_f32_vec()?;
        let vv = self.read_host(v_cache_bnsd)?.to_f32_vec()?;

        let mut out = vec![0.0f32; num_heads * d];
        for h in 0..num_heads {
            let kv_h = h / group;
            let q_row = &qv[h * d..(h + 1) * d];
            let mut scores = Vec::with_capacity(kv_len);
            let mut max_s = f64::NEG_INFINITY;
            for ki in 0..kv_len {
                let k_row = &kv[(kv_h * max_seq + ki) * d..(kv_h * max_seq + ki + 1) * d];
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += (q_row[j] as f64) * (k_row[j] as f64);
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut denom = 0.0f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_denom = 1.0 / denom;
            let mut acc = vec![0.0f64; d];
            for (ki, &p) in scores.iter().enumerate() {
                let w = p * inv_denom;
                let v_row = &vv[(kv_h * max_seq + ki) * d..(kv_h * max_seq + ki + 1) * d];
                for (a, &v_elem) in acc.iter_mut().zip(v_row.iter()) {
                    *a += w * (v_elem as f64);
                }
            }
            let o_row = &mut out[h * d..(h + 1) * d];
            for (o, &a) in o_row.iter_mut().zip(acc.iter()) {
                *o = a as f32;
            }
        }
        self.write_f32(vec![1, num_heads, 1, d], &out, q_bnsd.dtype())
    }

    fn gqa_attention_decode_paged(
        &self,
        q_bsnd: &BackendTensor,
        k_pool: &BackendTensor,
        v_pool: &BackendTensor,
        block_table: &[i32],
        block_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        kv_len: usize,
        scale: f64,
    ) -> InferResult<BackendTensor> {
        let qsh = q_bsnd.shape();
        let ksh = k_pool.shape();
        let vsh = v_pool.shape();
        if qsh.len() != 4 || ksh.len() != 4 || vsh.len() != 4 {
            return Err(InferError::Shape(
                "gqa_attention_decode_paged expects 4D q [1,1,H,D] and 4D pools [B,BS,Hkv,D]".into(),
            ));
        }
        let (b, s, nh, d) = (qsh[0], qsh[1], qsh[2], qsh[3]);
        let (pool_blocks, bs, nkv, kd) = (ksh[0], ksh[1], ksh[2], ksh[3]);
        if b != 1
            || s != 1
            || nh != num_heads
            || nkv != num_kv_heads
            || bs != block_size
            || bs == 0
            || kd != d
            || vsh != ksh
            || kv_len == 0
            || kv_len > block_table.len() * block_size
        {
            return Err(InferError::Shape(format!(
                "gqa_attention_decode_paged invalid dims q={qsh:?}, pool={ksh:?}, kv_len={kv_len}, blocks={}",
                block_table.len()
            )));
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(InferError::Shape(format!(
                "num_heads ({num_heads}) not divisible by num_kv_heads ({num_kv_heads})"
            )));
        }
        let group = num_heads / num_kv_heads;
        let qv = self.read_host(q_bsnd)?.to_f32_vec()?;
        let kv = self.read_host(k_pool)?.to_f32_vec()?;
        let vv = self.read_host(v_pool)?.to_f32_vec()?;

        let mut out = vec![0.0f32; num_heads * d];
        for h in 0..num_heads {
            let kv_h = h / group;
            let q_row = &qv[h * d..(h + 1) * d];
            let mut scores = Vec::with_capacity(kv_len);
            let mut max_s = f64::NEG_INFINITY;
            for ki in 0..kv_len {
                let phys_blk = block_table[ki / block_size] as usize;
                if phys_blk >= pool_blocks {
                    return Err(InferError::Shape(format!(
                        "block_table entry {phys_blk} >= pool_blocks {pool_blocks}"
                    )));
                }
                let slot = ki % block_size;
                let base = ((phys_blk * block_size + slot) * num_kv_heads + kv_h) * d;
                let k_row = &kv[base..base + d];
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += (q_row[j] as f64) * (k_row[j] as f64);
                }
                let score = dot * scale;
                if score > max_s {
                    max_s = score;
                }
                scores.push(score);
            }
            let mut denom = 0.0f64;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                denom += *sc;
            }
            let inv_denom = 1.0 / denom;
            let mut acc = vec![0.0f64; d];
            for (ki, &p) in scores.iter().enumerate() {
                let w = p * inv_denom;
                let phys_blk = block_table[ki / block_size] as usize;
                let slot = ki % block_size;
                let base = ((phys_blk * block_size + slot) * num_kv_heads + kv_h) * d;
                let v_row = &vv[base..base + d];
                for (a, &v_elem) in acc.iter_mut().zip(v_row.iter()) {
                    *a += w * (v_elem as f64);
                }
            }
            let o_row = &mut out[h * d..(h + 1) * d];
            for (o, &a) in o_row.iter_mut().zip(acc.iter()) {
                *o = a as f32;
            }
        }
        self.write_f32(vec![1, 1, num_heads, d], &out, q_bsnd.dtype())
    }

    /// CANN 9.2.1 canonical layout: `x [S, C]`, `weight [K, C]`, `conv_state [1, K-1, C]`.
    fn causal_conv1d_prefill(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        bias: Option<&BackendTensor>,
        conv_state: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let xsh = x.shape();
        let wsh = weight.shape();
        let ssh = conv_state.shape();
        if xsh.len() != 2 || wsh.len() != 2 || ssh.len() != 3 {
            return Err(InferError::Shape(format!(
                "causal_conv1d_prefill shapes x={xsh:?}, w={wsh:?}, state={ssh:?}"
            )));
        }
        let (seq_len, c) = (xsh[0], xsh[1]);
        let (k, wc) = (wsh[0], wsh[1]);
        let state_w = k.saturating_sub(1);
        if wc != c || k == 0 || ssh != [1, state_w, c] {
            return Err(InferError::Shape(format!(
                "causal_conv1d_prefill mismatched dims x={xsh:?}, w={wsh:?} (expected [K,C]), state={ssh:?} (expected [1,K-1,C])"
            )));
        }
        let xv = self.read_host(x)?.to_f32_vec()?;
        let wv = self.read_host(weight)?.to_f32_vec()?;
        let bv = match bias {
            Some(b) => Some(self.read_host(b)?.to_f32_vec()?),
            None => None,
        };
        let mut st = self.read_host(conv_state)?.to_f32_vec()?;
        let mut out = vec![0.0f32; seq_len * c];

        for t in 0..seq_len {
            let x_row = &xv[t * c..(t + 1) * c];
            let o_row = &mut out[t * c..(t + 1) * c];
            for ch in 0..c {
                let mut acc = bv.as_ref().map_or(0.0f64, |b| b[ch] as f64);
                for j in 0..state_w {
                    acc += (st[j * c + ch] as f64) * (wv[j * c + ch] as f64);
                }
                acc += (x_row[ch] as f64) * (wv[state_w * c + ch] as f64);
                o_row[ch] = silu_f32(acc as f32);
            }
            // Shift `[state_w, C]` history left by 1 row and insert `x_row` at `state_w - 1`.
            if state_w > 0 {
                for j in 0..state_w - 1 {
                    let dst_s = j * c;
                    let src_s = (j + 1) * c;
                    st.copy_within(src_s..src_s + c, dst_s);
                }
                st[(state_w - 1) * c..state_w * c].copy_from_slice(x_row);
            }
        }
        self.overwrite_f32(conv_state, &st)?;
        self.write_f32(vec![seq_len, c], &out, x.dtype())
    }

    fn causal_conv1d_update(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        bias: Option<&BackendTensor>,
        conv_state: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        if x.shape().len() != 2 || x.shape()[0] != 1 {
            return Err(InferError::Shape(format!(
                "causal_conv1d_update expects [1, C], got {:?}",
                x.shape()
            )));
        }
        self.causal_conv1d_prefill(x, weight, bias, conv_state)
    }

    /// CANN 9.2.1 canonical layout:
    /// `q/k [T, Nk, Dk]`, `v [T, Nv, Dv]` (`Nv % Nk == 0`), `g [T, Nv]` (`F32`),
    /// `beta [T, Nv]`, `ssm_state [1, Nv, Dv, Dk]` (`F32`) -> `[T, Nv, Dv]`.
    fn gated_delta_rule_prefill(
        &self,
        q: &BackendTensor,
        k: &BackendTensor,
        v: &BackendTensor,
        g: &BackendTensor,
        beta: &BackendTensor,
        ssm_state: &BackendTensor,
        scale: f32,
    ) -> InferResult<BackendTensor> {
        let qsh = q.shape();
        let ksh = k.shape();
        let vsh = v.shape();
        let gsh = g.shape();
        let bsh = beta.shape();
        let ssh = ssm_state.shape();
        if qsh.len() != 3 || ksh != qsh || vsh.len() != 3 || ssh.len() != 4 {
            return Err(InferError::Shape(format!(
                "gated_delta_rule invalid shapes q={qsh:?}, k={ksh:?}, v={vsh:?}, state={ssh:?}"
            )));
        }
        let (seq_len, nk, dk) = (qsh[0], qsh[1], qsh[2]);
        let (v_seq, nv, dv) = (vsh[0], vsh[1], vsh[2]);
        if v_seq != seq_len
            || !nv.is_multiple_of(nk)
            || gsh != [seq_len, nv]
            || bsh != [seq_len, nv]
            || ssh != [1, nv, dv, dk]
        {
            return Err(InferError::Shape(format!(
                "gated_delta_rule mismatched dims q={qsh:?}, v={vsh:?}, g={gsh:?}, beta={bsh:?}, state={ssh:?} (expected [1,Nv,Dv,Dk])"
            )));
        }

        let head_group = nv / nk;
        let qv = self.read_host(q)?.to_f32_vec()?;
        let kv = self.read_host(k)?.to_f32_vec()?;
        let vv = self.read_host(v)?.to_f32_vec()?;
        let gv = self.read_host(g)?.to_f32_vec()?;
        let betav = self.read_host(beta)?.to_f32_vec()?;
        let mut st: Vec<f64> = self
            .read_host(ssm_state)?
            .to_f32_vec()?
            .into_iter()
            .map(|x| x as f64)
            .collect();

        let mut out = vec![0.0f32; seq_len * nv * dv];
        let scale64 = scale as f64;

        for t in 0..seq_len {
            for h in 0..nv {
                let kh = h / head_group;
                let q_off = (t * nk + kh) * dk;
                let v_off = (t * nv + h) * dv;
                let s_off = h * dv * dk;
                let decay = (gv[t * nv + h] as f64).exp();
                let bt = betav[t * nv + h] as f64;

                // S has shape [Dv, Dk] row-major per head:
                // 1. Decay S <- exp(g_t) * S
                for val in &mut st[s_off..s_off + dv * dk] {
                    *val *= decay;
                }

                // 2. v_pred[j] = sum_i S[j, i] * k[i], delta[j] = beta * (v[j] - v_pred[j])
                // 3. S[j, i] += delta[j] * k[i]
                // 4. o[j] = sum_i S[j, i] * (q[i] * scale)
                let k_vec = &kv[q_off..q_off + dk];
                let q_vec = &qv[q_off..q_off + dk];
                for j in 0..dv {
                    let row = &mut st[s_off + j * dk..s_off + (j + 1) * dk];
                    let mut v_pred = 0.0f64;
                    for (s_ji, &ki) in row.iter().zip(k_vec.iter()) {
                        v_pred += (*s_ji) * (ki as f64);
                    }
                    let delta_j = bt * ((vv[v_off + j] as f64) - v_pred);
                    let mut o_j = 0.0f64;
                    for ((s_ji, &ki), &qi) in row.iter_mut().zip(k_vec.iter()).zip(q_vec.iter()) {
                        *s_ji += delta_j * (ki as f64);
                        o_j += (*s_ji) * (qi as f64) * scale64;
                    }
                    out[v_off + j] = o_j as f32;
                }
            }
        }

        let st_f32: Vec<f32> = st.into_iter().map(|x| x as f32).collect();
        self.overwrite_f32(ssm_state, &st_f32)?;
        self.write_f32(vec![seq_len, nv, dv], &out, v.dtype())
    }

    fn gated_delta_rule_decode(
        &self,
        q: &BackendTensor,
        k: &BackendTensor,
        v: &BackendTensor,
        g: &BackendTensor,
        beta: &BackendTensor,
        ssm_state: &BackendTensor,
        scale: f32,
    ) -> InferResult<BackendTensor> {
        if q.shape().len() != 3 || q.shape()[0] != 1 {
            return Err(InferError::Shape(format!(
                "gated_delta_rule_decode expects [1, Nk, Dk], got {:?}",
                q.shape()
            )));
        }
        self.gated_delta_rule_prefill(q, k, v, g, beta, ssm_state, scale)
    }

    fn argmax_last_token(&self, logits: &BackendTensor) -> InferResult<u32> {
        let sh = logits.shape();
        if sh.is_empty() {
            return Err(InferError::Shape("argmax_last_token on 0D tensor".into()));
        }
        let vocab = *sh.last().unwrap();
        if vocab == 0 {
            return Err(InferError::Shape("argmax_last_token on empty vocab".into()));
        }
        let vals = self.read_host(logits)?.to_f32_vec()?;
        let start = vals.len() - vocab;
        let last = &vals[start..];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in last.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        Ok(best_i as u32)
    }

    fn moe_topk_gating(
        &self,
        router_logits: &BackendTensor,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> InferResult<Vec<Vec<(usize, f32)>>> {
        let sh = router_logits.shape();
        if sh.len() != 2 {
            return Err(InferError::Shape(format!(
                "moe_topk_gating expects 2D [S, E], got {sh:?}"
            )));
        }
        let logits_f32 = self.read_host(router_logits)?.to_f32_vec()?;
        moe_topk_gating_f32_rows(&logits_f32, sh[0], sh[1], top_k, norm_topk_prob)
    }

    fn gather_rows(
        &self,
        x: &BackendTensor,
        row_indices: &[usize],
    ) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 2 {
            return Err(InferError::Shape(format!(
                "gather_rows expects 2D [S, D], got {sh:?}"
            )));
        }
        let (s, d) = (sh[0], sh[1]);
        let elem_bytes = x.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("gather_rows requires byte-aligned dtype".into())
        })?;
        let row_bytes = d * elem_bytes;
        let src = x.as_cpu()?.read_bytes();
        let mut out = vec![0u8; row_indices.len() * row_bytes];
        for (dst_row, &src_row) in row_indices.iter().enumerate() {
            if src_row >= s {
                return Err(InferError::Shape(format!(
                    "gather_rows index {src_row} out of bounds for S={s}"
                )));
            }
            let src_off = src_row * row_bytes;
            let dst_off = dst_row * row_bytes;
            out[dst_off..dst_off + row_bytes]
                .copy_from_slice(&src[src_off..src_off + row_bytes]);
        }
        BackendTensor::from_cpu(
            CpuBuffer::from_vec(out),
            vec![row_indices.len(), d],
            x.dtype(),
        )
    }

    fn alloc_pinned_buffer(
        &self,
        byte_len: usize,
        fill: &mut dyn FnMut(&mut [u8]) -> InferResult<()>,
    ) -> InferResult<PinnedBuffer> {
        let mut buf = vec![0u8; byte_len];
        fill(&mut buf)?;
        Ok(PinnedBuffer::Cpu(Arc::new(buf)))
    }

    fn prefetch_expert_async(
        &self,
        slot_idx: usize,
        expert: &PinnedExpertWeights,
    ) -> InferResult<()> {
        if slot_idx >= 2 {
            return Err(InferError::Runtime(format!(
                "staging slot_idx {slot_idx} out of range (expected 0 or 1)"
            )));
        }
        let pinned = expert.buffer.as_cpu()?;
        let bytes = expert.total_bytes();
        if pinned.len() < bytes {
            return Err(InferError::Shape(format!(
                "pinned buffer len {} < expert total_bytes {bytes}",
                pinned.len()
            )));
        }
        let mut slots = self
            .staging_slots
            .lock()
            .expect("CpuMockBackend staging_slots mutex poisoned");
        let need_alloc = match slots[slot_idx].as_ref() {
            Some(buf) => buf.byte_len < bytes,
            None => true,
        };
        if need_alloc {
            slots[slot_idx] = Some(CpuBuffer::from_vec(vec![0u8; bytes]));
        }
        slots[slot_idx]
            .as_ref()
            .expect("allocated above")
            .write_bytes_at(0, &pinned[..bytes])
    }

    fn acquire_staged_expert(
        &self,
        slot_idx: usize,
        desc: &PackedExpertDesc,
        _sync_transfer: bool,
    ) -> InferResult<StagedExpertWeights> {
        if slot_idx >= 2 {
            return Err(InferError::Runtime(format!(
                "staging slot_idx {slot_idx} out of range (expected 0 or 1)"
            )));
        }
        let slots = self
            .staging_slots
            .lock()
            .expect("CpuMockBackend staging_slots mutex poisoned");
        let slot = slots[slot_idx].as_ref().ok_or_else(|| {
            InferError::Runtime(format!(
                "staging slot {slot_idx} acquired before prefetch_expert_async"
            ))
        })?;
        reconstruct_cpu_expert(slot, desc)
    }

    fn release_staged_expert(
        &self,
        slot_idx: usize,
        _sync_transfer: bool,
    ) -> InferResult<()> {
        if slot_idx >= 2 {
            return Err(InferError::Runtime(format!(
                "staging slot_idx {slot_idx} out of range (expected 0 or 1)"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{cosine_similarity, max_abs_err};

    #[test]
    fn rms_norm_and_rope_and_gqa_consistency() {
        let b = CpuMockBackend::new(DType::F32);
        let x = b
            .upload(&HostTensor::from_f32(vec![1, 4], &[1.0, 2.0, 3.0, 4.0], DType::F32).unwrap())
            .unwrap();
        let w = b
            .upload(&HostTensor::from_f32(vec![4], &[1.0, 1.0, 1.0, 1.0], DType::F32).unwrap())
            .unwrap();
        let y = b
            .download(&b.rms_norm(&x, &w, 1e-6).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0f64 + 1e-6).sqrt() as f32;
        for (i, &yi) in y.iter().enumerate() {
            assert!((yi - ((i + 1) as f32) / rms).abs() < 1e-5);
        }

        // CausalConv1d CANN canonical layout: x [S, C], w [K, C], state [1, K-1, C]
        let seq = 5;
        let ch = 4;
        let k = 4;
        let x_seq: Vec<f32> = (0..seq * ch).map(|i| ((i as f32) * 0.13).sin()).collect();
        let w_conv: Vec<f32> = (0..k * ch).map(|i| ((i as f32) * 0.27).cos() * 0.5).collect();
        let x_t = b
            .upload(&HostTensor::from_f32(vec![seq, ch], &x_seq, DType::F32).unwrap())
            .unwrap();
        let w_t = b
            .upload(&HostTensor::from_f32(vec![k, ch], &w_conv, DType::F32).unwrap())
            .unwrap();
        let st_pre = b.zeros(&[1, k - 1, ch], DType::F32).unwrap();
        let y_pre = b.causal_conv1d_prefill(&x_t, &w_t, None, &st_pre).unwrap();
        let y_pre_v = b.download(&y_pre).unwrap().to_f32_vec().unwrap();

        let st_dec = b.zeros(&[1, k - 1, ch], DType::F32).unwrap();
        let mut y_dec_v = Vec::new();
        for t in 0..seq {
            let xt = b.slice_dim0(&x_t, t, 1).unwrap();
            let yt = b.causal_conv1d_update(&xt, &w_t, None, &st_dec).unwrap();
            y_dec_v.extend(b.download(&yt).unwrap().to_f32_vec().unwrap());
        }
        assert!(max_abs_err(&y_pre_v, &y_dec_v) < 1e-6);
        let st_pre_v = b.download(&st_pre).unwrap().to_f32_vec().unwrap();
        let st_dec_v = b.download(&st_dec).unwrap().to_f32_vec().unwrap();
        assert!(max_abs_err(&st_pre_v, &st_dec_v) < 1e-6);

        // Gated Delta Rule CANN canonical layout: q/k [T, Nk, Dk], v [T, Nv, Dv], state [1, Nv, Dv, Dk]
        let nk = 2;
        let nv = 4;
        let dk = 4;
        let dv = 4;
        let qv: Vec<f32> = (0..seq * nk * dk).map(|i| ((i as f32) * 0.17).sin() * 0.3).collect();
        let kv: Vec<f32> = (0..seq * nk * dk).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();
        let vv: Vec<f32> = (0..seq * nv * dv).map(|i| ((i as f32) * 0.31).sin() * 0.4).collect();
        let gv: Vec<f32> = (0..seq * nv).map(|i| -0.1 - 0.05 * (i % 3) as f32).collect();
        let bv: Vec<f32> = (0..seq * nv).map(|i| 0.2 + 0.1 * (i % 4) as f32).collect();
        let qt = b
            .upload(&HostTensor::from_f32(vec![seq, nk, dk], &qv, DType::F32).unwrap())
            .unwrap();
        let kt = b
            .upload(&HostTensor::from_f32(vec![seq, nk, dk], &kv, DType::F32).unwrap())
            .unwrap();
        let vt = b
            .upload(&HostTensor::from_f32(vec![seq, nv, dv], &vv, DType::F32).unwrap())
            .unwrap();
        let gt = b
            .upload(&HostTensor::from_f32(vec![seq, nv], &gv, DType::F32).unwrap())
            .unwrap();
        let bt = b
            .upload(&HostTensor::from_f32(vec![seq, nv], &bv, DType::F32).unwrap())
            .unwrap();

        let s_pre = b.zeros(&[1, nv, dv, dk], DType::F32).unwrap();
        let o_pre = b
            .gated_delta_rule_prefill(&qt, &kt, &vt, &gt, &bt, &s_pre, 0.5)
            .unwrap();
        let o_pre_v = b.download(&o_pre).unwrap().to_f32_vec().unwrap();

        let s_dec = b.zeros(&[1, nv, dv, dk], DType::F32).unwrap();
        let mut o_dec_v = Vec::new();
        for t in 0..seq {
            let q1 = b.slice_dim0(&qt, t, 1).unwrap();
            let k1 = b.slice_dim0(&kt, t, 1).unwrap();
            let v1 = b.slice_dim0(&vt, t, 1).unwrap();
            let g1 = b.slice_dim0(&gt, t, 1).unwrap();
            let b1 = b.slice_dim0(&bt, t, 1).unwrap();
            let o1 = b
                .gated_delta_rule_decode(&q1, &k1, &v1, &g1, &b1, &s_dec, 0.5)
                .unwrap();
            o_dec_v.extend(b.download(&o1).unwrap().to_f32_vec().unwrap());
        }
        assert!(cosine_similarity(&o_pre_v, &o_dec_v) > 0.999999);
        assert!(max_abs_err(&o_pre_v, &o_dec_v) < 1e-6);
    }

    #[test]
    fn linear_nt_parity_and_validation() {
        // 1. Non-square F32 `[M=5, K=13] @ [N=7, K=13]^T` matches `linear(a, b_nk.transpose_2d())`.
        let b_f32 = CpuMockBackend::new(DType::F32);
        let (m, k, n) = (5usize, 13usize, 7usize);
        let a_vals: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.19 - 0.5).sin() * 0.7)
            .collect();
        let b_vals: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.31 + 0.2).cos() * 0.6)
            .collect();
        let a_host = HostTensor::from_f32(vec![m, k], &a_vals, DType::F32).unwrap();
        let b_nk_host = HostTensor::from_f32(vec![n, k], &b_vals, DType::F32).unwrap();
        let b_kn_host = b_nk_host.transpose_2d().unwrap();

        let a_dev = b_f32.upload(&a_host).unwrap();
        let b_nk_dev = b_f32.upload(&b_nk_host).unwrap();
        let b_kn_dev = b_f32.upload(&b_kn_host).unwrap();

        let y_nt = b_f32
            .download(&b_f32.linear_nt(&a_dev, &b_nk_dev).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let y_ref = b_f32
            .download(&b_f32.linear(&a_dev, &b_kn_dev, None).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(y_nt.len(), m * n);
        assert!(max_abs_err(&y_nt, &y_ref) < 1e-6);

        // 2. M=1 decode shape in BF16 matches `linear(a, b_nk.transpose_2d())` bit-for-bit.
        let b_bf16 = CpuMockBackend::new(DType::BF16);
        let (dm, dk, dn) = (1usize, 32usize, 19usize);
        let da_vals: Vec<f32> = (0..dm * dk).map(|i| ((i as f32) * 0.23).sin() * 0.5).collect();
        let db_vals: Vec<f32> = (0..dn * dk).map(|i| ((i as f32) * 0.17).cos() * 0.4).collect();
        let da_host = HostTensor::from_f32(vec![dm, dk], &da_vals, DType::BF16).unwrap();
        let db_nk_host = HostTensor::from_f32(vec![dn, dk], &db_vals, DType::BF16).unwrap();
        let db_kn_host = db_nk_host.transpose_2d().unwrap();

        let da_dev = b_bf16.upload(&da_host).unwrap();
        let db_nk_dev = b_bf16.upload(&db_nk_host).unwrap();
        let db_kn_dev = b_bf16.upload(&db_kn_host).unwrap();

        let dy_nt = b_bf16
            .download(&b_bf16.linear_nt(&da_dev, &db_nk_dev).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let dy_ref = b_bf16
            .download(&b_bf16.linear(&da_dev, &db_kn_dev, None).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(dy_nt, dy_ref);

        // 3. Shape & dtype validation errors.
        let a_3d = b_f32.zeros(&[1, 2, k], DType::F32).unwrap();
        assert!(matches!(
            b_f32.linear_nt(&a_3d, &b_nk_dev),
            Err(InferError::Shape(_))
        ));
        let b_bad_k = b_f32.zeros(&[n, k + 1], DType::F32).unwrap();
        assert!(matches!(
            b_f32.linear_nt(&a_dev, &b_bad_k),
            Err(InferError::Shape(_))
        ));
        let b_bf16_t = b_f32.zeros(&[n, k], DType::BF16).unwrap();
        assert!(matches!(
            b_f32.linear_nt(&a_dev, &b_bf16_t),
            Err(InferError::DType(_))
        ));
        let a_i32 = b_f32.zeros(&[2, 4], DType::I32).unwrap();
        let b_i32 = b_f32.zeros(&[3, 4], DType::I32).unwrap();
        assert!(matches!(
            b_f32.linear_nt(&a_i32, &b_i32),
            Err(InferError::DType(_))
        ));
        let a_i4 = b_f32.zeros(&[2, 4], DType::I4).unwrap();
        let b_i4 = b_f32.zeros(&[3, 4], DType::I4).unwrap();
        assert!(matches!(
            b_f32.linear_nt(&a_i4, &b_i4),
            Err(InferError::DType(_))
        ));
    }

    #[test]
    fn swiglu_and_grouped_linear_into_parity_and_fallback() {
        // 1. `swiglu` matches `split_interleaved_halves + silu + mul` for 2D and 3D inputs (F32 & BF16).
        for dtype in [DType::F32, DType::BF16] {
            let b = CpuMockBackend::new(dtype);
            for shape in [vec![3usize, 12usize], vec![2usize, 3usize, 8usize]] {
                let n: usize = shape.iter().product();
                let vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.21 - 0.3).sin() * 1.1).collect();
                let x = b.upload(&HostTensor::from_f32(shape.clone(), &vals, dtype).unwrap()).unwrap();
                let y = b.swiglu(&x).unwrap();
                let last = *shape.last().unwrap();
                let inter = last / 2;
                let rows = n / last;
                let (g, u) = b.split_interleaved_halves(&x, rows, inter).unwrap();
                let ref_prod = b.mul(&b.silu(&g).unwrap(), &u).unwrap();
                let mut exp_shape = shape[..shape.len() - 1].to_vec();
                exp_shape.push(inter);
                let y_ref = b.reshape(&ref_prod, &exp_shape).unwrap();
                assert_eq!(y.shape(), exp_shape.as_slice());
                assert_eq!(
                    b.download(&y).unwrap().to_f32_vec().unwrap(),
                    b.download(&y_ref).unwrap().to_f32_vec().unwrap()
                );
            }
            // Odd and zero last dims rejected.
            let x_odd = b.zeros(&[2, 7], dtype).unwrap();
            assert!(matches!(b.swiglu(&x_odd), Err(InferError::Shape(_))));
            let x_zero = b.zeros(&[2, 0], dtype).unwrap();
            assert!(matches!(b.swiglu(&x_zero), Err(InferError::Shape(_))));
        }

        // 2. `grouped_linear_into` exact parity for Dense & QuantW4A16 batches, plus toggle fallback.
        let b_on = CpuMockBackend::new(DType::BF16);
        let b_off = CpuMockBackend::new(DType::BF16).with_grouped_linear(false);
        let (k, n) = (16usize, 8usize);
        let x0 = b_on
            .upload(
                &HostTensor::from_f32(
                    vec![2, k],
                    &(0..2 * k).map(|i| (i as f32) * 0.05 - 0.4).collect::<Vec<_>>(),
                    DType::BF16,
                )
                .unwrap(),
            )
            .unwrap();
        let x1 = b_on
            .upload(
                &HostTensor::from_f32(
                    vec![3, k],
                    &(0..3 * k).map(|i| ((i as f32) * 0.13).cos() * 0.5).collect::<Vec<_>>(),
                    DType::BF16,
                )
                .unwrap(),
            )
            .unwrap();
        let w0 = LinearWeight::dense(
            b_on.upload_weight(
                &HostTensor::from_f32(
                    vec![k, n],
                    &(0..k * n).map(|i| ((i as f32) * 0.17).sin() * 0.3).collect::<Vec<_>>(),
                    DType::BF16,
                )
                .unwrap(),
            )
            .unwrap(),
            k,
            n,
            None,
        );
        let w1 = LinearWeight::dense(
            b_on.upload_weight(
                &HostTensor::from_f32(
                    vec![k, n],
                    &(0..k * n).map(|i| ((i as f32) * 0.29).cos() * 0.3).collect::<Vec<_>>(),
                    DType::BF16,
                )
                .unwrap(),
            )
            .unwrap(),
            k,
            n,
            None,
        );
        let o0 = b_on.alloc(&[2, n], DType::BF16).unwrap();
        let o1 = b_on.alloc(&[3, n], DType::BF16).unwrap();

        let xs = [x0.clone(), x1.clone()];
        let ws = [&w0, &w1];
        let outs = [o0.clone(), o1.clone()];
        assert!(b_on.grouped_linear_into(&xs, &ws, &outs).unwrap());
        assert_eq!(
            b_on.download(&o0).unwrap().to_f32_vec().unwrap(),
            b_on.download(&w0.forward(&b_on, &x0).unwrap()).unwrap().to_f32_vec().unwrap()
        );
        assert_eq!(
            b_on.download(&o1).unwrap().to_f32_vec().unwrap(),
            b_on.download(&w1.forward(&b_on, &x1).unwrap()).unwrap().to_f32_vec().unwrap()
        );
        // Disabled backend returns Ok(false) cleanly.
        assert!(!b_off.grouped_linear_into(&xs, &ws, &outs).unwrap());
        // Mismatched lengths return Err(InferError::Shape).
        assert!(matches!(
            b_on.grouped_linear_into(&xs[..1], &ws, &outs),
            Err(InferError::Shape(_))
        ));

        // Homogeneous QuantW4A16 (I8) batch succeeds; heterogeneous (Dense + QuantW4A16) returns Ok(false).
        let q_w0 = LinearWeight::QuantW4A16(Box::new(crate::core::backend::QuantLinearData {
            weight_kn: b_on
                .upload_weight(
                    &HostTensor::from_raw(vec![k, n], DType::I8, vec![3u8; k * n]).unwrap(),
                )
                .unwrap(),
            scale: b_on
                .upload_weight(
                    &HostTensor::from_f32(vec![1, n], &vec![0.125f32; n], DType::BF16).unwrap(),
                )
                .unwrap(),
            offset: None,
            group_size: 0,
            in_features: k,
            out_features: n,
            bias: None,
        }));
        let q_w1 = LinearWeight::QuantW4A16(Box::new(crate::core::backend::QuantLinearData {
            weight_kn: b_on
                .upload_weight(
                    &HostTensor::from_raw(vec![k, n], DType::I8, vec![254u8; k * n]).unwrap(),
                )
                .unwrap(),
            scale: b_on
                .upload_weight(
                    &HostTensor::from_f32(vec![1, n], &vec![0.25f32; n], DType::BF16).unwrap(),
                )
                .unwrap(),
            offset: None,
            group_size: 0,
            in_features: k,
            out_features: n,
            bias: None,
        }));
        assert!(b_on.grouped_linear_into(&xs, &[&q_w0, &q_w1], &outs).unwrap());
        assert_eq!(
            b_on.download(&o0).unwrap().to_f32_vec().unwrap(),
            b_on.download(&q_w0.forward(&b_on, &x0).unwrap()).unwrap().to_f32_vec().unwrap()
        );
        assert_eq!(
            b_on.download(&o1).unwrap().to_f32_vec().unwrap(),
            b_on.download(&q_w1.forward(&b_on, &x1).unwrap()).unwrap().to_f32_vec().unwrap()
        );
        assert!(!b_on.grouped_linear_into(&xs, &[&w0, &q_w1], &outs).unwrap());
    }
}
