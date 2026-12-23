//! Slicing, indexing, scatter, RNG, and bool constant ACLNN dispatch helpers.

use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::{BoolDType, DType, Distribution, Scalar, Shape, Slice, TensorMetadata};
use velta_cann::{CannResult, TensorView};

use super::check_bool_dtype;
use crate::device::{get_or_init_context, CannDevice};
use crate::ops_host;
use crate::tensor::{
    alloc_tensor, bool_dtype_to_burn, clone_contiguous, dtype_byte_len, ensure_contiguous,
    full_tensor, indices_to_i64, plan_positive_slice, scalar_to_cann, shape_to_i64, CannTensor,
};

/// Slices a tensor using zero-copy strided `inplace_copy` for positive steps, else host fallback.
pub fn slice_tensor(tensor: CannTensor, slices: &[Slice]) -> CannResult<CannTensor> {
    let elem_bytes = dtype_byte_len(tensor.dtype, 1)?;
    let Some((byte_offset, out_shape, out_strides)) =
        plan_positive_slice(&tensor.shape, &tensor.strides, slices, elem_bytes)
    else {
        return ops_host::slice_host(tensor, slices);
    };
    if out_shape.num_elements() == 0 {
        return alloc_tensor(out_shape, tensor.dtype, &tensor.device);
    }
    let rem_len = tensor.buf.byte_len().saturating_sub(byte_offset);
    let sub = tensor.buf.subslice(byte_offset, rem_len)?;
    let view = CannTensor {
        buf: sub,
        shape: out_shape,
        strides: out_strides,
        dtype: tensor.dtype,
        format: tensor.format,
        device: tensor.device,
        runtime: tensor.runtime,
    };
    ensure_contiguous(&view)
}

/// Writes `value` into `tensor[slices]` using COW copy-if-shared + `inplace_copy` for positive steps.
pub fn slice_assign_tensor(
    tensor: CannTensor,
    slices: &[Slice],
    value: CannTensor,
) -> CannResult<CannTensor> {
    if tensor.is_empty() || value.is_empty() {
        return Ok(tensor);
    }
    let elem_bytes = dtype_byte_len(tensor.dtype, 1)?;
    let Some((byte_offset, dst_shape, dst_strides)) =
        plan_positive_slice(&tensor.shape, &tensor.strides, slices, elem_bytes)
    else {
        return ops_host::slice_assign_host(tensor, slices, value);
    };
    let out = if tensor.can_mut() {
        tensor
    } else {
        clone_contiguous(&tensor)?
    };
    let val_c = ensure_contiguous(&value)?;
    let rem_len = out.buf.byte_len().saturating_sub(byte_offset);
    let sub = out.buf.subslice(byte_offset, rem_len)?;
    let dst_view = TensorView::with_strides(
        sub,
        shape_to_i64(&dst_shape),
        dst_strides.iter().map(|&s| s as i64).collect(),
        out.cann_dtype()?,
    )?;
    let ctx = get_or_init_context(out.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops()
            .inplace_copy(&dst_view, &val_c.to_view()?, ws, rt.default_stream())
    })?;
    Ok(out)
}

/// Selects elements along `dim` via `aclnnIndexSelect` (indices cast to `I64`).
pub fn select_tensor(
    tensor: CannTensor,
    dim: usize,
    indices: CannTensor,
) -> CannResult<CannTensor> {
    let mut out_dims = tensor.shape.to_vec();
    out_dims[dim] = indices.shape[0];
    let out_shape = Shape::from(out_dims);
    let out = alloc_tensor(out_shape, tensor.dtype, &tensor.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let src = ensure_contiguous(&tensor)?;
    let idx = indices_to_i64(&ensure_contiguous(&indices)?)?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops().index_select(
            &src.to_view()?,
            dim as i64,
            &idx.to_view()?,
            &out.to_view()?,
            ws,
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

/// Updates selected slices along `dim` (`Add` -> `aclnnIndexAdd`; others -> host fallback).
pub fn select_assign_tensor(
    tensor: CannTensor,
    dim: usize,
    indices: CannTensor,
    value: CannTensor,
    update: IndexingUpdateOp,
) -> CannResult<CannTensor> {
    if tensor.is_empty() || indices.is_empty() || value.is_empty() {
        return Ok(tensor);
    }
    if update != IndexingUpdateOp::Add {
        return ops_host::select_assign_host(tensor, dim, indices, value, update);
    }
    let src = ensure_contiguous(&tensor)?;
    let idx = indices_to_i64(&ensure_contiguous(&indices)?)?;
    let val = ensure_contiguous(&value)?;
    let out = alloc_tensor(src.shape.clone(), src.dtype, &src.device)?;
    let alpha = scalar_to_cann(Scalar::Int(1), src.dtype)?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops().index_add(
            &src.to_view()?,
            dim as i64,
            &idx.to_view()?,
            &val.to_view()?,
            alpha,
            &out.to_view()?,
            ws,
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

/// Gathers elements along `dim` via `aclnnGather` (indices cast to `I64`).
pub fn gather_tensor(
    dim: usize,
    tensor: CannTensor,
    indices: CannTensor,
) -> CannResult<CannTensor> {
    let out = alloc_tensor(indices.shape.clone(), tensor.dtype, &tensor.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let src = ensure_contiguous(&tensor)?;
    let idx = indices_to_i64(&ensure_contiguous(&indices)?)?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops().gather(
            &src.to_view()?,
            dim as i64,
            &idx.to_view()?,
            &out.to_view()?,
            ws,
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

/// Scatters elements along `dim` (`Assign`/`Mul` -> `aclnnScatter`, `Add` -> `aclnnScatterAdd`).
pub fn scatter_tensor(
    dim: usize,
    tensor: CannTensor,
    indices: CannTensor,
    value: CannTensor,
    update: IndexingUpdateOp,
) -> CannResult<CannTensor> {
    if tensor.is_empty() || indices.is_empty() || value.is_empty() {
        return Ok(tensor);
    }
    if matches!(update, IndexingUpdateOp::Min | IndexingUpdateOp::Max) {
        return ops_host::scatter_host(dim, tensor, indices, value, update);
    }
    let src = ensure_contiguous(&tensor)?;
    let idx = indices_to_i64(&ensure_contiguous(&indices)?)?;
    let val = ensure_contiguous(&value)?;
    let out = alloc_tensor(src.shape.clone(), src.dtype, &src.device)?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        let ops = rt.ops();
        let st = rt.default_stream();
        match update {
            IndexingUpdateOp::Assign => ops.scatter(
                &src.to_view()?,
                dim as i64,
                &idx.to_view()?,
                &val.to_view()?,
                0,
                &out.to_view()?,
                ws,
                st,
            ),
            IndexingUpdateOp::Add => ops.scatter_add(
                &src.to_view()?,
                dim as i64,
                &idx.to_view()?,
                &val.to_view()?,
                &out.to_view()?,
                ws,
                st,
            ),
            IndexingUpdateOp::Mul => ops.scatter(
                &src.to_view()?,
                dim as i64,
                &idx.to_view()?,
                &val.to_view()?,
                2,
                &out.to_view()?,
                ws,
                st,
            ),
            IndexingUpdateOp::Min | IndexingUpdateOp::Max => unreachable!(),
        }
    })?;
    Ok(out)
}

/// Generates random floating-point tensors using native ACLNN RNG or deterministic host Bernoulli.
pub fn float_random_tensor(
    shape: Shape,
    distribution: Distribution,
    device: &CannDevice,
    dtype: DType,
) -> CannResult<CannTensor> {
    let out = alloc_tensor(shape.clone(), dtype, device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let ctx = get_or_init_context(device.index)?;
    match distribution {
        Distribution::Default => {
            let (seed, offset) = ctx
                .rng_state
                .lock()
                .expect("rng lock")
                .next_uniform_args(out.num_elements());
            ctx.with_workspace(|rt, ws| {
                rt.ops().inplace_uniform(
                    &out.to_view()?,
                    0.0,
                    1.0,
                    seed,
                    offset,
                    ws,
                    rt.default_stream(),
                )
            })?;
            Ok(out)
        }
        Distribution::Uniform(from, to) => {
            let (seed, offset) = ctx
                .rng_state
                .lock()
                .expect("rng lock")
                .next_uniform_args(out.num_elements());
            ctx.with_workspace(|rt, ws| {
                rt.ops().inplace_uniform(
                    &out.to_view()?,
                    from,
                    to,
                    seed,
                    offset,
                    ws,
                    rt.default_stream(),
                )
            })?;
            Ok(out)
        }
        Distribution::Normal(mean, std) => {
            let (seed, offset) = ctx
                .rng_state
                .lock()
                .expect("rng lock")
                .next_normal_args(out.num_elements());
            ctx.with_workspace(|rt, ws| {
                rt.ops().inplace_normal(
                    &out.to_view()?,
                    mean as f32,
                    std as f32,
                    seed,
                    offset,
                    ws,
                    rt.default_stream(),
                )
            })?;
            Ok(out)
        }
        Distribution::Bernoulli(prob) => ops_host::bernoulli_float_host(shape, prob, device, dtype),
    }
}

/// Helper converting bool tensors to native `Bool` dtype when constructing bool zeros/ones.
pub fn bool_const_tensor(
    shape: Shape,
    device: &CannDevice,
    dtype: BoolDType,
    value: bool,
) -> CannResult<CannTensor> {
    let bdtype = check_bool_dtype(dtype)?;
    let _ = bool_dtype_to_burn(dtype);
    full_tensor(shape, bdtype, Scalar::Bool(value), device)
}
