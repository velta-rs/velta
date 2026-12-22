//! Pure-Rust host fallbacks for low-frequency ops lacking verified CANN 9.2.1 ACLNN bindings.

use burn_backend::ops::{InterpolateMode, InterpolateOptions};
use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::{DType, Distribution, IntDType, Shape, Slice, TensorData};
use velta_cann::{CannError, CannResult};

use crate::device::{get_or_init_context, CannDevice};
use crate::tensor::{
    alloc_tensor, broadcast_shape, contiguous_strides, ensure_contiguous, int_dtype_to_burn,
    tensor_from_data, tensor_into_data, CannTensor,
};

/// Cumulative reduction kind.
#[derive(Clone, Copy)]
pub enum CumOp {
    Sum,
    Prod,
    Min,
    Max,
}

/// Integer binary op executed on host for exact integer semantics (`div`, `remainder`, bitwise).
#[derive(Clone, Copy)]
pub enum IntBinOp {
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

fn read_f64_vec(tensor: &CannTensor) -> CannResult<Vec<f64>> {
    let data = tensor_into_data(tensor.clone())?;
    let conv = data.convert_dtype(DType::F64);
    conv.try_to_vec::<f64>()
        .map_err(|e| CannError::InvalidArgument(e.to_string()))
}

fn write_f64_vec(vals: Vec<f64>, shape: Shape, dtype: DType, device: &CannDevice) -> CannResult<CannTensor> {
    let data = TensorData::new(vals, shape).convert_dtype(dtype);
    Ok(tensor_from_data(data, device))
}

fn read_i64_vec(tensor: &CannTensor) -> CannResult<Vec<i64>> {
    let data = tensor_into_data(tensor.clone())?;
    let conv = data.convert_dtype(DType::I64);
    conv.try_to_vec::<i64>()
        .map_err(|e| CannError::InvalidArgument(e.to_string()))
}

fn write_i64_vec(vals: Vec<i64>, shape: Shape, dtype: DType, device: &CannDevice) -> CannResult<CannTensor> {
    let data = TensorData::new(vals, shape).convert_dtype(dtype);
    Ok(tensor_from_data(data, device))
}

fn read_bool_vec(tensor: &CannTensor) -> CannResult<Vec<bool>> {
    let bytes = tensor_into_data(tensor.clone())?.into_bytes().to_vec();
    Ok(bytes.into_iter().map(|b| b != 0).collect())
}

fn write_bool_vec(vals: Vec<bool>, shape: Shape, dtype: DType, device: &CannDevice) -> CannResult<CannTensor> {
    let bytes: Vec<u8> = vals.into_iter().map(u8::from).collect();
    let data = TensorData::try_from_bytes_vec(bytes, shape, dtype)
        .map_err(|e| CannError::InvalidArgument(e.to_string()))?;
    Ok(tensor_from_data(data, device))
}

fn flat_to_coords(mut idx: usize, shape: &[usize], out: &mut [usize]) {
    for d in (0..shape.len()).rev() {
        out[d] = idx % shape[d];
        idx /= shape[d];
    }
}

fn coords_to_flat(coords: &[usize], strides: &[usize]) -> usize {
    coords.iter().zip(strides.iter()).map(|(c, s)| c * s).sum()
}

fn broadcast_strides_for(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let in_s = contiguous_strides(&Shape::from(in_shape.to_vec()));
    let offset = out_shape.len() - in_shape.len();
    let mut res = vec![0usize; out_shape.len()];
    for i in 0..in_shape.len() {
        res[offset + i] = if in_shape[i] == 1 { 0 } else { in_s[i] };
    }
    res
}

fn slice_indices_for_dim(sl: &Slice, dim_size: usize) -> Vec<usize> {
    let range = sl.to_range(dim_size);
    if range.start >= range.end {
        return Vec::new();
    }
    if sl.step > 0 {
        (range.start..range.end).step_by(sl.step as usize).collect()
    } else {
        let step = sl.step.unsigned_abs();
        (range.start..range.end).rev().step_by(step).collect()
    }
}

/// Host fallback for `slice` supporting negative steps.
pub fn slice_host(tensor: CannTensor, slices: &[Slice]) -> CannResult<CannTensor> {
    let shape = tensor.shape.to_vec();
    let dtype = tensor.dtype;
    let device = tensor.device;
    let elem_bytes = dtype.size();
    let rank = shape.len();
    let per_dim: Vec<Vec<usize>> = (0..rank)
        .map(|d| {
            let sl = slices.get(d).copied().unwrap_or_else(Slice::full);
            slice_indices_for_dim(&sl, shape[d])
        })
        .collect();
    let out_dims: Vec<usize> = per_dim.iter().map(Vec::len).collect();
    let out_shape = Shape::from(out_dims.clone());
    let total = out_shape.num_elements();
    if total == 0 {
        return alloc_tensor(out_shape, dtype, &device);
    }
    let src_data = tensor_into_data(ensure_contiguous(&tensor)?)?;
    let src_bytes = src_data.as_bytes();
    let src_strides = contiguous_strides(&tensor.shape);
    let mut out_bytes = vec![0u8; total * elem_bytes];
    let mut coords = vec![0usize; rank];
    let mut src_coords = vec![0usize; rank];
    for i in 0..total {
        flat_to_coords(i, &out_dims, &mut coords);
        for d in 0..rank {
            src_coords[d] = per_dim[d][coords[d]];
        }
        let s_off = coords_to_flat(&src_coords, &src_strides) * elem_bytes;
        let d_off = i * elem_bytes;
        out_bytes[d_off..d_off + elem_bytes].copy_from_slice(&src_bytes[s_off..s_off + elem_bytes]);
    }
    let data = TensorData::try_from_bytes_vec(out_bytes, out_shape, dtype)
        .map_err(|e| CannError::InvalidArgument(e.to_string()))?;
    Ok(tensor_from_data(data, &device))
}

/// Host fallback for `slice_assign` supporting negative steps.
pub fn slice_assign_host(tensor: CannTensor, slices: &[Slice], value: CannTensor) -> CannResult<CannTensor> {
    let shape = tensor.shape.to_vec();
    let dtype = tensor.dtype;
    let device = tensor.device;
    let elem_bytes = dtype.size();
    let rank = shape.len();
    let per_dim: Vec<Vec<usize>> = (0..rank)
        .map(|d| {
            let sl = slices.get(d).copied().unwrap_or_else(Slice::full);
            slice_indices_for_dim(&sl, shape[d])
        })
        .collect();
    let val_dims: Vec<usize> = per_dim.iter().map(Vec::len).collect();
    let total = val_dims.iter().product::<usize>();
    if total == 0 {
        return Ok(tensor);
    }
    let mut dst_bytes = tensor_into_data(ensure_contiguous(&tensor)?)?.into_bytes().to_vec();
    let val_bytes = tensor_into_data(ensure_contiguous(&value)?)?.into_bytes().to_vec();
    let dst_strides = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; rank];
    let mut dst_coords = vec![0usize; rank];
    for i in 0..total {
        flat_to_coords(i, &val_dims, &mut coords);
        for d in 0..rank {
            dst_coords[d] = per_dim[d][coords[d]];
        }
        let d_off = coords_to_flat(&dst_coords, &dst_strides) * elem_bytes;
        let v_off = i * elem_bytes;
        dst_bytes[d_off..d_off + elem_bytes].copy_from_slice(&val_bytes[v_off..v_off + elem_bytes]);
    }
    let data = TensorData::try_from_bytes_vec(dst_bytes, tensor.shape, dtype)
        .map_err(|e| CannError::InvalidArgument(e.to_string()))?;
    Ok(tensor_from_data(data, &device))
}

/// Host fallback for `flip` along arbitrary axes.
pub fn flip_host(tensor: CannTensor, axes: &[usize]) -> CannResult<CannTensor> {
    if tensor.is_empty() || axes.is_empty() {
        return Ok(tensor);
    }
    let rank = tensor.shape.num_dims();
    let mut slices = vec![Slice::full(); rank];
    for &ax in axes {
        slices[ax] = Slice::new(0, None, -1);
    }
    slice_host(tensor, &slices)
}

/// Host fallback for `unfold` along `dim` with window `size` and `step`.
pub fn unfold_host(tensor: CannTensor, dim: usize, size: usize, step: usize) -> CannResult<CannTensor> {
    let in_dims = tensor.shape.to_vec();
    let dtype = tensor.dtype;
    let device = tensor.device;
    let elem_bytes = dtype.size();
    let dim_len = in_dims[dim];
    let windows = if dim_len < size { 0 } else { (dim_len - size) / step + 1 };
    let mut out_dims = Vec::with_capacity(in_dims.len() + 1);
    out_dims.extend_from_slice(&in_dims[..dim]);
    out_dims.push(windows);
    out_dims.push(size);
    out_dims.extend_from_slice(&in_dims[dim + 1..]);
    let out_shape = Shape::from(out_dims.clone());
    let total = out_shape.num_elements();
    if total == 0 {
        return alloc_tensor(out_shape, dtype, &device);
    }
    let src_bytes = tensor_into_data(ensure_contiguous(&tensor)?)?.into_bytes().to_vec();
    let src_strides = contiguous_strides(&tensor.shape);
    let mut out_bytes = vec![0u8; total * elem_bytes];
    let mut out_coords = vec![0usize; out_dims.len()];
    let mut src_coords = vec![0usize; in_dims.len()];
    for i in 0..total {
        flat_to_coords(i, &out_dims, &mut out_coords);
        src_coords[..dim].copy_from_slice(&out_coords[..dim]);
        src_coords[dim] = out_coords[dim] * step + out_coords[dim + 1];
        src_coords[dim + 1..].copy_from_slice(&out_coords[dim + 2..]);
        let s_off = coords_to_flat(&src_coords, &src_strides) * elem_bytes;
        let d_off = i * elem_bytes;
        out_bytes[d_off..d_off + elem_bytes].copy_from_slice(&src_bytes[s_off..s_off + elem_bytes]);
    }
    let data = TensorData::try_from_bytes_vec(out_bytes, out_shape, dtype)
        .map_err(|e| CannError::InvalidArgument(e.to_string()))?;
    Ok(tensor_from_data(data, &device))
}

/// Host fallback for unary float ops missing native ACLNN bindings (inverse trig/hyperbolic).
pub fn float_unary_host(tensor: CannTensor, f: impl Fn(f64) -> f64) -> CannResult<CannTensor> {
    if tensor.is_empty() {
        return Ok(tensor);
    }
    let vals: Vec<f64> = read_f64_vec(&tensor)?.into_iter().map(f).collect();
    write_f64_vec(vals, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for binary float ops requiring full IEEE-754 edge semantics (`powf`, `atan2`).
pub fn float_binary_host(
    lhs: CannTensor,
    rhs: CannTensor,
    f: impl Fn(f64, f64) -> f64,
) -> CannResult<CannTensor> {
    let out_shape = broadcast_shape(&lhs.shape, &rhs.shape)?;
    let total = out_shape.num_elements();
    if total == 0 {
        return alloc_tensor(out_shape, lhs.dtype, &lhs.device);
    }
    let a = read_f64_vec(&lhs)?;
    let b = read_f64_vec(&rhs)?;
    let od = out_shape.to_vec();
    let sa = broadcast_strides_for(lhs.shape.as_slice(), &od);
    let sb = broadcast_strides_for(rhs.shape.as_slice(), &od);
    let mut coords = vec![0usize; od.len()];
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        flat_to_coords(i, &od, &mut coords);
        out.push(f(a[coords_to_flat(&coords, &sa)], b[coords_to_flat(&coords, &sb)]));
    }
    write_f64_vec(out, out_shape, lhs.dtype, &lhs.device)
}

/// Host fallback for exact integer division, floor modulo, and bitwise ops.
pub fn int_binary_host(lhs: CannTensor, rhs: CannTensor, op: IntBinOp) -> CannResult<CannTensor> {
    let out_shape = broadcast_shape(&lhs.shape, &rhs.shape)?;
    let total = out_shape.num_elements();
    if total == 0 {
        return alloc_tensor(out_shape, lhs.dtype, &lhs.device);
    }
    let a = read_i64_vec(&lhs)?;
    let b = read_i64_vec(&rhs)?;
    let od = out_shape.to_vec();
    let sa = broadcast_strides_for(lhs.shape.as_slice(), &od);
    let sb = broadcast_strides_for(rhs.shape.as_slice(), &od);
    let mut coords = vec![0usize; od.len()];
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        flat_to_coords(i, &od, &mut coords);
        let x = a[coords_to_flat(&coords, &sa)];
        let y = b[coords_to_flat(&coords, &sb)];
        let v = match op {
            IntBinOp::Div => x.wrapping_div(y),
            IntBinOp::Rem => {
                if y == -1 {
                    0
                } else {
                    let r = x % y;
                    if r != 0 && (r < 0) != (y < 0) {
                        r + y
                    } else {
                        r
                    }
                }
            }
            IntBinOp::BitAnd => x & y,
            IntBinOp::BitOr => x | y,
            IntBinOp::BitXor => x ^ y,
            IntBinOp::Shl => x.wrapping_shl(y as u32),
            IntBinOp::Shr => x.wrapping_shr(y as u32),
        };
        out.push(v);
    }
    write_i64_vec(out, out_shape, lhs.dtype, &lhs.device)
}

/// Host fallback for `bitwise_not`.
pub fn int_not_host(tensor: CannTensor) -> CannResult<CannTensor> {
    if tensor.is_empty() {
        return Ok(tensor);
    }
    let vals: Vec<i64> = read_i64_vec(&tensor)?.into_iter().map(|x| !x).collect();
    write_i64_vec(vals, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `int_matmul`.
pub fn int_matmul_host(lhs: CannTensor, rhs: CannTensor) -> CannResult<CannTensor> {
    let out_shape = burn_backend::calculate_matmul_output(&lhs.shape, &rhs.shape)
        .map_err(|e| CannError::InvalidShape(format!("{e:?}")))?;
    let total = out_shape.num_elements();
    if total == 0 {
        return alloc_tensor(out_shape, lhs.dtype, &lhs.device);
    }
    let a = read_i64_vec(&lhs)?;
    let b = read_i64_vec(&rhs)?;
    let lr = lhs.shape.num_dims();
    let rr = rhs.shape.num_dims();
    let or = out_shape.num_dims();
    let m = lhs.shape[lr - 2];
    let k = lhs.shape[lr - 1];
    let n = rhs.shape[rr - 1];
    let batch_out = &out_shape.as_slice()[..or - 2];
    let sa = broadcast_strides_for(&lhs.shape.as_slice()[..lr - 2], batch_out);
    let sb = broadcast_strides_for(&rhs.shape.as_slice()[..rr - 2], batch_out);
    let mut b_coords = vec![0usize; batch_out.len()];
    let mut out = vec![0i64; total];
    let batches: usize = batch_out.iter().product::<usize>().max(1);
    for bi in 0..batches {
        if !batch_out.is_empty() {
            flat_to_coords(bi, batch_out, &mut b_coords);
        }
        let ab = coords_to_flat(&b_coords, &sa) * m * k;
        let bb = coords_to_flat(&b_coords, &sb) * k * n;
        let ob = bi * m * n;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0i64;
                for p in 0..k {
                    acc = acc.wrapping_add(a[ab + i * k + p].wrapping_mul(b[bb + p * n + j]));
                }
                out[ob + i * n + j] = acc;
            }
        }
    }
    write_i64_vec(out, out_shape, lhs.dtype, &lhs.device)
}

/// Host fallback for `int_prod` and `int_prod_dim`.
pub fn int_prod_host(tensor: CannTensor, dim: Option<usize>) -> CannResult<CannTensor> {
    let vals = read_i64_vec(&tensor)?;
    match dim {
        None => {
            let p = vals.into_iter().fold(1i64, i64::wrapping_mul);
            write_i64_vec(vec![p], Shape::from([1usize]), tensor.dtype, &tensor.device)
        }
        Some(d) => {
            let mut out_dims = tensor.shape.to_vec();
            let dim_len = out_dims[d];
            out_dims[d] = 1;
            let out_shape = Shape::from(out_dims.clone());
            let total = out_shape.num_elements();
            let in_s = contiguous_strides(&tensor.shape);
            let mut coords = vec![0usize; out_dims.len()];
            let mut out = Vec::with_capacity(total);
            for i in 0..total {
                flat_to_coords(i, &out_dims, &mut coords);
                let mut p = 1i64;
                for j in 0..dim_len {
                    coords[d] = j;
                    p = p.wrapping_mul(vals[coords_to_flat(&coords, &in_s)]);
                }
                out.push(p);
            }
            write_i64_vec(out, out_shape, tensor.dtype, &tensor.device)
        }
    }
}

/// Host fallback for cumulative float ops (`cumsum`, `cumprod`, `cummin`, `cummax`).
pub fn cum_float_host(tensor: CannTensor, dim: usize, op: CumOp) -> CannResult<CannTensor> {
    if tensor.is_empty() {
        return Ok(tensor);
    }
    let mut vals = read_f64_vec(&tensor)?;
    let dims = tensor.shape.to_vec();
    let outer: usize = dims[..dim].iter().product();
    let axis = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    for o in 0..outer {
        for inn in 0..inner {
            let base = o * axis * inner + inn;
            let mut acc = vals[base];
            for k in 1..axis {
                let idx = base + k * inner;
                acc = match op {
                    CumOp::Sum => acc + vals[idx],
                    CumOp::Prod => acc * vals[idx],
                    CumOp::Min => acc.min(vals[idx]),
                    CumOp::Max => acc.max(vals[idx]),
                };
                vals[idx] = acc;
            }
        }
    }
    write_f64_vec(vals, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for cumulative int ops.
pub fn cum_int_host(tensor: CannTensor, dim: usize, op: CumOp) -> CannResult<CannTensor> {
    if tensor.is_empty() {
        return Ok(tensor);
    }
    let mut vals = read_i64_vec(&tensor)?;
    let dims = tensor.shape.to_vec();
    let outer: usize = dims[..dim].iter().product();
    let axis = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    for o in 0..outer {
        for inn in 0..inner {
            let base = o * axis * inner + inn;
            let mut acc = vals[base];
            for k in 1..axis {
                let idx = base + k * inner;
                acc = match op {
                    CumOp::Sum => acc.wrapping_add(vals[idx]),
                    CumOp::Prod => acc.wrapping_mul(vals[idx]),
                    CumOp::Min => acc.min(vals[idx]),
                    CumOp::Max => acc.max(vals[idx]),
                };
                vals[idx] = acc;
            }
        }
    }
    write_i64_vec(vals, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for float Bernoulli random sampling using deterministic `RngState`.
pub fn bernoulli_float_host(
    shape: Shape,
    prob: f64,
    device: &CannDevice,
    dtype: DType,
) -> CannResult<CannTensor> {
    let ctx = get_or_init_context(device.index)?;
    let n = shape.num_elements();
    let mut rng = ctx.rng_state.lock().expect("rng lock");
    let vals: Vec<f64> = (0..n).map(|_| if rng.next_f64() < prob { 1.0 } else { 0.0 }).collect();
    drop(rng);
    write_f64_vec(vals, shape, dtype, device)
}

/// Host fallback for integer random sampling using deterministic `RngState`.
pub fn int_random_host(
    shape: Shape,
    distribution: Distribution,
    device: &CannDevice,
    dtype: IntDType,
) -> CannResult<CannTensor> {
    let target = int_dtype_to_burn(dtype);
    let n = shape.num_elements();
    if n == 0 {
        return alloc_tensor(shape, target, device);
    }
    let ctx = get_or_init_context(device.index)?;
    let mut rng = ctx.rng_state.lock().expect("rng lock");
    let vals: Vec<i64> = (0..n)
        .map(|_| match distribution {
            Distribution::Default => (rng.next_u64() % 256) as i64,
            Distribution::Uniform(low, high) => (low + rng.next_f64() * (high - low)) as i64,
            Distribution::Bernoulli(p) => i64::from(rng.next_f64() < p),
            Distribution::Normal(mean, std) => {
                let u1 = rng.next_f64().max(1e-12);
                let u2 = rng.next_f64();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                (mean + std * z) as i64
            }
        })
        .collect();
    drop(rng);
    write_i64_vec(vals, shape, target, device)
}

/// Host fallback for `scatter` (`Min`/`Max` or bool OR).
pub fn scatter_host(
    dim: usize,
    tensor: CannTensor,
    indices: CannTensor,
    value: CannTensor,
    update: IndexingUpdateOp,
) -> CannResult<CannTensor> {
    let mut dst = read_f64_vec(&tensor)?;
    let idx = read_i64_vec(&indices)?;
    let val = read_f64_vec(&value)?;
    let dst_dims = tensor.shape.to_vec();
    let idx_dims = indices.shape.to_vec();
    let dst_s = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; dst_dims.len()];
    for i in 0..idx.len() {
        flat_to_coords(i, &idx_dims, &mut coords);
        coords[dim] = idx[i] as usize;
        let off = coords_to_flat(&coords, &dst_s);
        dst[off] = match update {
            IndexingUpdateOp::Assign => val[i],
            IndexingUpdateOp::Add => dst[off] + val[i],
            IndexingUpdateOp::Mul => dst[off] * val[i],
            IndexingUpdateOp::Min => dst[off].min(val[i]),
            IndexingUpdateOp::Max => dst[off].max(val[i]),
        };
    }
    write_f64_vec(dst, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `select_assign` (`Assign`/`Mul`/`Min`/`Max`).
pub fn select_assign_host(
    tensor: CannTensor,
    dim: usize,
    indices: CannTensor,
    value: CannTensor,
    update: IndexingUpdateOp,
) -> CannResult<CannTensor> {
    let mut dst = read_f64_vec(&tensor)?;
    let idx = read_i64_vec(&indices)?;
    let val = read_f64_vec(&value)?;
    let val_dims = value.shape.to_vec();
    let dst_s = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; val_dims.len()];
    for (i, &v) in val.iter().enumerate() {
        flat_to_coords(i, &val_dims, &mut coords);
        let mapped = idx[coords[dim]] as usize;
        coords[dim] = mapped;
        let off = coords_to_flat(&coords, &dst_s);
        dst[off] = match update {
            IndexingUpdateOp::Assign => v,
            IndexingUpdateOp::Add => dst[off] + v,
            IndexingUpdateOp::Mul => dst[off] * v,
            IndexingUpdateOp::Min => dst[off].min(v),
            IndexingUpdateOp::Max => dst[off].max(v),
        };
    }
    write_f64_vec(dst, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `bool_scatter_or`.
pub fn bool_scatter_or_host(
    dim: usize,
    tensor: CannTensor,
    indices: CannTensor,
    value: CannTensor,
) -> CannResult<CannTensor> {
    let mut dst = read_bool_vec(&tensor)?;
    let idx = read_i64_vec(&indices)?;
    let val = read_bool_vec(&value)?;
    let idx_dims = indices.shape.to_vec();
    let dst_s = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; idx_dims.len()];
    for i in 0..idx.len() {
        flat_to_coords(i, &idx_dims, &mut coords);
        coords[dim] = idx[i] as usize;
        dst[coords_to_flat(&coords, &dst_s)] |= val[i];
    }
    write_bool_vec(dst, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `bool_select_or`.
pub fn bool_select_or_host(
    tensor: CannTensor,
    dim: usize,
    indices: CannTensor,
    value: CannTensor,
) -> CannResult<CannTensor> {
    let mut dst = read_bool_vec(&tensor)?;
    let idx = read_i64_vec(&indices)?;
    let val = read_bool_vec(&value)?;
    let val_dims = value.shape.to_vec();
    let dst_s = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; val_dims.len()];
    for (i, &v) in val.iter().enumerate() {
        flat_to_coords(i, &val_dims, &mut coords);
        coords[dim] = idx[coords[dim]] as usize;
        dst[coords_to_flat(&coords, &dst_s)] |= v;
    }
    write_bool_vec(dst, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `avg_pool2d_backward`.
pub fn avg_pool2d_backward_host(
    x: CannTensor,
    grad: CannTensor,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    count_include_pad: bool,
) -> CannResult<CannTensor> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [_, _, h_out, w_out] = grad.shape.dims::<4>();
    let g = read_f64_vec(&grad)?;
    let mut out = vec![0.0f64; n * c * h_in * w_in];
    for bi in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let hs = oh as isize * stride[0] as isize - padding[0] as isize;
                    let ws = ow as isize * stride[1] as isize - padding[1] as isize;
                    let he = (hs + kernel_size[0] as isize).min(h_in as isize);
                    let we = (ws + kernel_size[1] as isize).min(w_in as isize);
                    let h0 = hs.max(0) as usize;
                    let w0 = ws.max(0) as usize;
                    let h1 = he.max(0) as usize;
                    let w1 = we.max(0) as usize;
                    let denom = if count_include_pad {
                        (kernel_size[0] * kernel_size[1]) as f64
                    } else {
                        ((h1 - h0) * (w1 - w0)).max(1) as f64
                    };
                    let val = g[((bi * c + ci) * h_out + oh) * w_out + ow] / denom;
                    for ih in h0..h1 {
                        for iw in w0..w1 {
                            out[((bi * c + ci) * h_in + ih) * w_in + iw] += val;
                        }
                    }
                }
            }
        }
    }
    write_f64_vec(out, x.shape, x.dtype, &x.device)
}

/// Host fallback for `adaptive_avg_pool2d`.
pub fn adaptive_avg_pool2d_host(x: CannTensor, output_size: [usize; 2]) -> CannResult<CannTensor> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [h_out, w_out] = output_size;
    let src = read_f64_vec(&x)?;
    let mut out = vec![0.0f64; n * c * h_out * w_out];
    for bi in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                let h0 = (oh * h_in) / h_out;
                let h1 = ((oh + 1) * h_in).div_ceil(h_out);
                for ow in 0..w_out {
                    let w0 = (ow * w_in) / w_out;
                    let w1 = ((ow + 1) * w_in).div_ceil(w_out);
                    let mut sum = 0.0f64;
                    let cnt = ((h1 - h0) * (w1 - w0)).max(1) as f64;
                    for ih in h0..h1 {
                        for iw in w0..w1 {
                            sum += src[((bi * c + ci) * h_in + ih) * w_in + iw];
                        }
                    }
                    out[((bi * c + ci) * h_out + oh) * w_out + ow] = sum / cnt;
                }
            }
        }
    }
    write_f64_vec(out, Shape::from([n, c, h_out, w_out]), x.dtype, &x.device)
}

/// Host fallback for `adaptive_avg_pool2d_backward`.
pub fn adaptive_avg_pool2d_backward_host(x: CannTensor, grad: CannTensor) -> CannResult<CannTensor> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [_, _, h_out, w_out] = grad.shape.dims::<4>();
    let g = read_f64_vec(&grad)?;
    let mut out = vec![0.0f64; n * c * h_in * w_in];
    for bi in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                let h0 = (oh * h_in) / h_out;
                let h1 = ((oh + 1) * h_in).div_ceil(h_out);
                for ow in 0..w_out {
                    let w0 = (ow * w_in) / w_out;
                    let w1 = ((ow + 1) * w_in).div_ceil(w_out);
                    let cnt = ((h1 - h0) * (w1 - w0)).max(1) as f64;
                    let val = g[((bi * c + ci) * h_out + oh) * w_out + ow] / cnt;
                    for ih in h0..h1 {
                        for iw in w0..w1 {
                            out[((bi * c + ci) * h_in + ih) * w_in + iw] += val;
                        }
                    }
                }
            }
        }
    }
    write_f64_vec(out, x.shape, x.dtype, &x.device)
}

/// Host fallback for `interpolate_backward` (`Nearest` / `Bilinear`).
pub fn interpolate_backward_host(
    x: CannTensor,
    grad: CannTensor,
    output_size: [usize; 2],
    options: InterpolateOptions,
) -> CannResult<CannTensor> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [h_out, w_out] = output_size;
    let g = read_f64_vec(&grad)?;
    let mut out = vec![0.0f64; n * c * h_in * w_in];
    match options.mode {
        InterpolateMode::Nearest => {
            for bi in 0..n {
                for ci in 0..c {
                    for oh in 0..h_out {
                        let ih = ((oh * h_in) / h_out).min(h_in - 1);
                        for ow in 0..w_out {
                            let iw = ((ow * w_in) / w_out).min(w_in - 1);
                            out[((bi * c + ci) * h_in + ih) * w_in + iw] +=
                                g[((bi * c + ci) * h_out + oh) * w_out + ow];
                        }
                    }
                }
            }
        }
        InterpolateMode::Bilinear => {
            let map_coord = |o: usize, len_in: usize, len_out: usize| -> f64 {
                if options.align_corners {
                    if len_out <= 1 { 0.0 } else { o as f64 * (len_in - 1) as f64 / (len_out - 1) as f64 }
                } else {
                    ((o as f64 + 0.5) * len_in as f64 / len_out as f64 - 0.5).clamp(0.0, (len_in - 1) as f64)
                }
            };
            for bi in 0..n {
                for ci in 0..c {
                    for oh in 0..h_out {
                        let hy = map_coord(oh, h_in, h_out);
                        let h0 = hy.floor() as usize;
                        let h1 = (h0 + 1).min(h_in - 1);
                        let wy = hy - h0 as f64;
                        for ow in 0..w_out {
                            let wx_c = map_coord(ow, w_in, w_out);
                            let w0 = wx_c.floor() as usize;
                            let w1 = (w0 + 1).min(w_in - 1);
                            let wx = wx_c - w0 as f64;
                            let gv = g[((bi * c + ci) * h_out + oh) * w_out + ow];
                            let base = (bi * c + ci) * h_in;
                            out[(base + h0) * w_in + w0] += gv * (1.0 - wy) * (1.0 - wx);
                            out[(base + h0) * w_in + w1] += gv * (1.0 - wy) * wx;
                            out[(base + h1) * w_in + w0] += gv * wy * (1.0 - wx);
                            out[(base + h1) * w_in + w1] += gv * wy * wx;
                        }
                    }
                }
            }
        }
        other => {
            return Err(CannError::InvalidArgument(format!(
                "interpolate_backward mode {other:?} is not yet supported on burn-cann"
            )));
        }
    }
    write_f64_vec(out, x.shape, x.dtype, &x.device)
}
