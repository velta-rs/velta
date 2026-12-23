//! Shared safe ACLNN dispatch helpers reused across float, int, and bool tensor ops.

mod indexing;
mod reduce_matmul;

use burn_backend::{BoolDType, BoolStore, DType, Scalar, Shape};
use velta_cann::{AclnnOps, CannError, CannResult, Stream, TensorView, WorkspaceArena};

use crate::device::get_or_init_context;
use crate::tensor::{
    alloc_tensor, broadcast_shape, ensure_contiguous, full_tensor, scalar_to_cann, CannTensor,
};

pub use indexing::{
    bool_const_tensor, float_random_tensor, gather_tensor, scatter_tensor, select_assign_tensor,
    select_tensor, slice_assign_tensor, slice_tensor,
};
pub use reduce_matmul::{
    matmul_float, reduce_argext, reduce_ext_dim_with_indices, reduce_sum_all, reduce_sum_dim,
};

/// Ensures `out_dtype` is a 1-byte bool representation supported by `burn-cann`.
pub fn check_bool_dtype(out_dtype: BoolDType) -> CannResult<DType> {
    match out_dtype {
        BoolDType::Native => Ok(DType::Bool(BoolStore::Native)),
        BoolDType::U8 => Ok(DType::Bool(BoolStore::U8)),
        BoolDType::U32 => Err(CannError::InvalidArgument(
            "BoolStore::U32 is not supported on burn-cann (1-byte bool layout required)".into(),
        )),
    }
}

/// Runs a same-shape unary ACLNN operator with zero-element guard.
pub fn unary_op<F>(tensor: CannTensor, f: F) -> CannResult<CannTensor>
where
    F: FnOnce(&AclnnOps<'_>, &TensorView, &TensorView, &mut WorkspaceArena, &Stream) -> CannResult<()>,
{
    let out = alloc_tensor(tensor.shape.clone(), tensor.dtype, &tensor.device)?;
    if tensor.is_empty() {
        return Ok(out);
    }
    let src = ensure_contiguous(&tensor)?;
    let ctx = get_or_init_context(tensor.device.index)?;
    ctx.with_workspace(|rt, ws| f(&rt.ops(), &src.to_view()?, &out.to_view()?, ws, rt.default_stream()))?;
    Ok(out)
}

/// Runs a broadcasting binary ACLNN operator with zero-element guard.
pub fn binary_op<F>(
    lhs: CannTensor,
    rhs: CannTensor,
    out_dtype: DType,
    f: F,
) -> CannResult<CannTensor>
where
    F: FnOnce(
        &AclnnOps<'_>,
        &TensorView,
        &TensorView,
        &TensorView,
        &mut WorkspaceArena,
        &Stream,
    ) -> CannResult<()>,
{
    let out_shape = broadcast_shape(&lhs.shape, &rhs.shape)?;
    let out = alloc_tensor(out_shape, out_dtype, &lhs.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let lhs_c = ensure_contiguous(&lhs)?;
    let rhs_c = ensure_contiguous(&rhs)?;
    let ctx = get_or_init_context(lhs.device.index)?;
    ctx.with_workspace(|rt, ws| {
        f(
            &rt.ops(),
            &lhs_c.to_view()?,
            &rhs_c.to_view()?,
            &out.to_view()?,
            ws,
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

/// Runs a broadcasting comparison ACLNN operator returning a 1-byte `Bool` tensor.
pub fn compare_op<F>(
    lhs: CannTensor,
    rhs: CannTensor,
    out_dtype: BoolDType,
    f: F,
) -> CannResult<CannTensor>
where
    F: FnOnce(
        &AclnnOps<'_>,
        &TensorView,
        &TensorView,
        &TensorView,
        &mut WorkspaceArena,
        &Stream,
    ) -> CannResult<()>,
{
    let target = check_bool_dtype(out_dtype)?;
    binary_op(lhs, rhs, target, f)
}

/// Runs a tensor-vs-scalar comparison by broadcasting a single-element constant tensor.
pub fn compare_scalar_op<F>(
    lhs: CannTensor,
    rhs: Scalar,
    out_dtype: BoolDType,
    f: F,
) -> CannResult<CannTensor>
where
    F: FnOnce(
        &AclnnOps<'_>,
        &TensorView,
        &TensorView,
        &TensorView,
        &mut WorkspaceArena,
        &Stream,
    ) -> CannResult<()>,
{
    let target = check_bool_dtype(out_dtype)?;
    let out = alloc_tensor(lhs.shape.clone(), target, &lhs.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let scalar_shape = Shape::from(vec![1usize; lhs.shape.num_dims().max(1)]);
    let rhs_t = full_tensor(scalar_shape, lhs.dtype, rhs, &lhs.device)?;
    compare_op(lhs, rhs_t, out_dtype, f)
}

/// Broadcasts `tensor` to `shape` and materializes contiguously.
pub fn expand_tensor(tensor: CannTensor, shape: Shape) -> CannResult<CannTensor> {
    let out = alloc_tensor(shape.clone(), tensor.dtype, &tensor.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    if tensor.shape == shape && tensor.is_contiguous() {
        return Ok(tensor);
    }
    let src = ensure_contiguous(&tensor)?;
    let in_rank = src.shape.num_dims();
    let out_rank = shape.num_dims();
    if in_rank > out_rank {
        return Err(CannError::InvalidShape(format!(
            "cannot expand rank {in_rank} tensor to smaller rank {out_rank}"
        )));
    }
    let offset = out_rank - in_rank;
    let mut bcast_strides = vec![0usize; out_rank];
    for i in 0..in_rank {
        let in_dim = src.shape[i];
        let out_dim = shape[offset + i];
        if in_dim == out_dim {
            bcast_strides[offset + i] = src.strides[i];
        } else if in_dim == 1 {
            bcast_strides[offset + i] = 0;
        } else {
            return Err(CannError::InvalidShape(format!(
                "cannot expand dim {i} from {in_dim} to {out_dim}"
            )));
        }
    }
    let bcast_view = CannTensor {
        buf: src.buf,
        shape,
        strides: bcast_strides,
        dtype: src.dtype,
        format: src.format,
        device: src.device,
        runtime: src.runtime,
    };
    ensure_contiguous(&bcast_view)
}

/// Conditional selection: Burn `mask_where(tensor, mask, value)` maps to
/// `aclnnSWhere(mask, value, tensor, out)`.
pub fn mask_where_op(
    tensor: CannTensor,
    mask: CannTensor,
    value: CannTensor,
) -> CannResult<CannTensor> {
    let tmp_shape = broadcast_shape(&tensor.shape, &mask.shape)?;
    let out_shape = broadcast_shape(&tmp_shape, &value.shape)?;
    let out = alloc_tensor(out_shape.clone(), tensor.dtype, &tensor.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let t_c = ensure_contiguous(&tensor)?;
    let m_c = ensure_contiguous(&mask)?;
    let v_c = ensure_contiguous(&value)?;
    let ctx = get_or_init_context(tensor.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops().s_where(
            &m_c.to_view()?,
            &v_c.to_view()?,
            &t_c.to_view()?,
            &out.to_view()?,
            ws,
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

/// Masked fill with scalar value.
pub fn mask_fill_op(tensor: CannTensor, mask: CannTensor, value: Scalar) -> CannResult<CannTensor> {
    let out_shape = broadcast_shape(&tensor.shape, &mask.shape)?;
    if out_shape.num_elements() == 0 {
        return alloc_tensor(out_shape, tensor.dtype, &tensor.device);
    }
    let val_t = full_tensor(Shape::from([1usize]), tensor.dtype, value, &tensor.device)?;
    mask_where_op(tensor, mask, val_t)
}

/// Adds or subtracts a scalar on a float tensor.
pub fn float_add_sub_scalar(lhs: CannTensor, rhs: Scalar, negate: bool) -> CannResult<CannTensor> {
    let out = alloc_tensor(lhs.shape.clone(), lhs.dtype, &lhs.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let src = ensure_contiguous(&lhs)?;
    let alpha = if negate { -1.0f64 } else { 1.0f64 };
    let c_other = scalar_to_cann(rhs, lhs.dtype)?;
    let c_alpha = scalar_to_cann(Scalar::Float(alpha), lhs.dtype)?;
    let ctx = get_or_init_context(lhs.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops()
            .adds(&src.to_view()?, c_other, c_alpha, &out.to_view()?, ws, rt.default_stream())
    })?;
    Ok(out)
}

/// Multiplies or divides a float tensor by a scalar (exact tensor fallback for `F64` or div by 0).
pub fn float_mul_div_scalar(lhs: CannTensor, rhs: Scalar, is_div: bool) -> CannResult<CannTensor> {
    let out = alloc_tensor(lhs.shape.clone(), lhs.dtype, &lhs.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let val = rhs.elem::<f64>();
    let use_tensor_path = lhs.dtype == DType::F64 || (is_div && (!val.is_finite() || val == 0.0));
    if use_tensor_path {
        let dtype = lhs.dtype;
        let scalar_t = full_tensor(Shape::from([1usize]), dtype, rhs, &lhs.device)?;
        return if is_div {
            binary_op(lhs, scalar_t, dtype, |ops, a, b, o, ws, st| ops.div(a, b, o, ws, st))
        } else {
            binary_op(lhs, scalar_t, dtype, |ops, a, b, o, ws, st| ops.mul(a, b, o, ws, st))
        };
    }
    let factor = if is_div { (1.0 / val) as f32 } else { val as f32 };
    let src = ensure_contiguous(&lhs)?;
    let ctx = get_or_init_context(lhs.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops()
            .muls(&src.to_view()?, factor, &out.to_view()?, ws, rt.default_stream())
    })?;
    Ok(out)
}
