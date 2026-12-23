//! Pure-Rust host fallbacks for low-frequency ops lacking verified CANN 9.2.1 ACLNN bindings.

mod elem;
mod indexing_nn;

use burn_backend::{DType, Shape, Slice, TensorData};
use velta_cann::{CannError, CannResult};

use crate::device::CannDevice;
use crate::tensor::{
    alloc_tensor, contiguous_strides, ensure_contiguous, tensor_from_data, tensor_into_data,
    CannTensor,
};

pub use elem::{
    bernoulli_float_host, cum_float_host, cum_int_host, float_binary_host, float_unary_host,
    int_binary_host, int_matmul_host, int_not_host, int_prod_host, int_random_host,
};
pub use indexing_nn::{
    adaptive_avg_pool2d_backward_host, adaptive_avg_pool2d_host, avg_pool2d_backward_host,
    bool_scatter_or_host, bool_select_or_host, interpolate_backward_host, scatter_host,
    select_assign_host,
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

pub(crate) fn read_f64_vec(tensor: &CannTensor) -> CannResult<Vec<f64>> {
    let data = tensor_into_data(tensor.clone())?;
    let conv = data.convert_dtype(DType::F64);
    conv.try_to_vec::<f64>()
        .map_err(|e| CannError::InvalidArgument(e.to_string()))
}

pub(crate) fn write_f64_vec(
    vals: Vec<f64>,
    shape: Shape,
    dtype: DType,
    device: &CannDevice,
) -> CannResult<CannTensor> {
    let data = TensorData::new(vals, shape).convert_dtype(dtype);
    Ok(tensor_from_data(data, device))
}

pub(crate) fn read_i64_vec(tensor: &CannTensor) -> CannResult<Vec<i64>> {
    let data = tensor_into_data(tensor.clone())?;
    let conv = data.convert_dtype(DType::I64);
    conv.try_to_vec::<i64>()
        .map_err(|e| CannError::InvalidArgument(e.to_string()))
}

pub(crate) fn write_i64_vec(
    vals: Vec<i64>,
    shape: Shape,
    dtype: DType,
    device: &CannDevice,
) -> CannResult<CannTensor> {
    let data = TensorData::new(vals, shape).convert_dtype(dtype);
    Ok(tensor_from_data(data, device))
}

pub(crate) fn read_bool_vec(tensor: &CannTensor) -> CannResult<Vec<bool>> {
    let bytes = tensor_into_data(tensor.clone())?.into_bytes().to_vec();
    Ok(bytes.into_iter().map(|b| b != 0).collect())
}

pub(crate) fn write_bool_vec(
    vals: Vec<bool>,
    shape: Shape,
    dtype: DType,
    device: &CannDevice,
) -> CannResult<CannTensor> {
    let bytes: Vec<u8> = vals.into_iter().map(u8::from).collect();
    let data = TensorData::try_from_bytes_vec(bytes, shape, dtype)
        .map_err(|e| CannError::InvalidArgument(e.to_string()))?;
    Ok(tensor_from_data(data, device))
}

pub(crate) fn flat_to_coords(mut idx: usize, shape: &[usize], out: &mut [usize]) {
    for d in (0..shape.len()).rev() {
        out[d] = idx % shape[d];
        idx /= shape[d];
    }
}

pub(crate) fn coords_to_flat(coords: &[usize], strides: &[usize]) -> usize {
    coords.iter().zip(strides.iter()).map(|(c, s)| c * s).sum()
}

pub(crate) fn broadcast_strides_for(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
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
pub fn slice_assign_host(
    tensor: CannTensor,
    slices: &[Slice],
    value: CannTensor,
) -> CannResult<CannTensor> {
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
    let mut dst_bytes = tensor_into_data(ensure_contiguous(&tensor)?)?
        .into_bytes()
        .to_vec();
    let val_bytes = tensor_into_data(ensure_contiguous(&value)?)?
        .into_bytes()
        .to_vec();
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
pub fn unfold_host(
    tensor: CannTensor,
    dim: usize,
    size: usize,
    step: usize,
) -> CannResult<CannTensor> {
    let in_dims = tensor.shape.to_vec();
    let dtype = tensor.dtype;
    let device = tensor.device;
    let elem_bytes = dtype.size();
    let dim_len = in_dims[dim];
    let windows = if dim_len < size {
        0
    } else {
        (dim_len - size) / step + 1
    };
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
    let src_bytes = tensor_into_data(ensure_contiguous(&tensor)?)?
        .into_bytes()
        .to_vec();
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
