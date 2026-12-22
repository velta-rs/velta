//! Shared safe ACLNN dispatch helpers reused across float, int, and bool tensor ops.

use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::{
    BoolDType, BoolStore, DType, Distribution, IntDType, Scalar, Shape, Slice, TensorMetadata,
};
use velta_cann::{AclnnOps, CannError, CannResult, Stream, TensorView, WorkspaceArena};

use crate::device::get_or_init_context;
use crate::ops_host;
use crate::tensor::{
    alloc_tensor, bool_dtype_to_burn, broadcast_shape, cast_tensor, clone_contiguous,
    dtype_byte_len, ensure_contiguous, full_tensor, indices_to_i64, int_dtype_to_burn,
    plan_positive_slice, scalar_to_cann, shape_to_i64, CannTensor,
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
pub fn binary_op<F>(lhs: CannTensor, rhs: CannTensor, out_dtype: DType, f: F) -> CannResult<CannTensor>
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
pub fn compare_op<F>(lhs: CannTensor, rhs: CannTensor, out_dtype: BoolDType, f: F) -> CannResult<CannTensor>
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
    ctx.with_workspace(|rt, ws| rt.ops().muls(&src.to_view()?, factor, &out.to_view()?, ws, rt.default_stream()))?;
    Ok(out)
}

/// Reduces all elements with `aclnnReduceSum`, returning shape `[1]`.
pub fn reduce_sum_all(tensor: CannTensor) -> CannResult<CannTensor> {
    let out = alloc_tensor(Shape::from([1usize]), tensor.dtype, &tensor.device)?;
    if tensor.is_empty() {
        return full_tensor(Shape::from([1usize]), tensor.dtype, Scalar::Float(0.0), &tensor.device);
    }
    let src = ensure_contiguous(&tensor)?;
    let rank = src.shape.num_dims();
    if rank == 0 {
        return crate::tensor::reshape_tensor(src, Shape::from([1usize]));
    }
    let dims: Vec<i64> = (0..rank as i64).collect();
    let cdtype = src.cann_dtype()?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops()
            .reduce_sum(&src.to_view()?, &dims, false, cdtype, &out.to_view()?, ws, rt.default_stream())
    })?;
    Ok(out)
}

/// Reduces along `dim` with `keepdim = true` using `aclnnReduceSum`.
pub fn reduce_sum_dim(tensor: CannTensor, dim: usize) -> CannResult<CannTensor> {
    let mut out_dims = tensor.shape.to_vec();
    out_dims[dim] = 1;
    let out_shape = Shape::from(out_dims);
    let out = alloc_tensor(out_shape.clone(), tensor.dtype, &tensor.device)?;
    if tensor.is_empty() {
        return full_tensor(out_shape, tensor.dtype, Scalar::Float(0.0), &tensor.device);
    }
    let src = ensure_contiguous(&tensor)?;
    let cdtype = src.cann_dtype()?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops().reduce_sum(
            &src.to_view()?,
            &[dim as i64],
            true,
            cdtype,
            &out.to_view()?,
            ws,
            rt.default_stream(),
        )
    })?;
    Ok(out)
}

/// Computes `argmax` or `argmin` along `dim` with `keepdim = true`, casting from `I64` to `out_dtype`.
pub fn reduce_argext(
    tensor: CannTensor,
    dim: usize,
    out_dtype: IntDType,
    is_max: bool,
) -> CannResult<CannTensor> {
    let mut out_dims = tensor.shape.to_vec();
    out_dims[dim] = 1;
    let out_shape = Shape::from(out_dims);
    let target = int_dtype_to_burn(out_dtype);
    if tensor.is_empty() {
        return alloc_tensor(out_shape, target, &tensor.device);
    }
    let src = ensure_contiguous(&tensor)?;
    let idx_i64 = alloc_tensor(out_shape, DType::I64, &src.device)?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        if is_max {
            rt.ops().argmax(&src.to_view()?, dim as i64, true, &idx_i64.to_view()?, ws, rt.default_stream())
        } else {
            rt.ops().argmin(&src.to_view()?, dim as i64, true, &idx_i64.to_view()?, ws, rt.default_stream())
        }
    })?;
    cast_tensor(&idx_i64, target)
}

/// Computes `max_dim` or `min_dim` with indices (`keepdim = true`), casting `I64` indices.
pub fn reduce_ext_dim_with_indices(
    tensor: CannTensor,
    dim: usize,
    indices_dtype: IntDType,
    is_max: bool,
) -> CannResult<(CannTensor, CannTensor)> {
    let mut out_dims = tensor.shape.to_vec();
    out_dims[dim] = 1;
    let out_shape = Shape::from(out_dims);
    let idx_target = int_dtype_to_burn(indices_dtype);
    let values = alloc_tensor(out_shape.clone(), tensor.dtype, &tensor.device)?;
    if tensor.is_empty() {
        let indices = alloc_tensor(out_shape, idx_target, &tensor.device)?;
        return Ok((values, indices));
    }
    let src = ensure_contiguous(&tensor)?;
    let idx_i64 = alloc_tensor(out_shape, DType::I64, &src.device)?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        if is_max {
            rt.ops().max_dim(
                &src.to_view()?,
                dim as i64,
                true,
                &values.to_view()?,
                &idx_i64.to_view()?,
                ws,
                rt.default_stream(),
            )
        } else {
            rt.ops().min_dim(
                &src.to_view()?,
                dim as i64,
                true,
                &values.to_view()?,
                &idx_i64.to_view()?,
                ws,
                rt.default_stream(),
            )
        }
    })?;
    let indices = cast_tensor(&idx_i64, idx_target)?;
    Ok((values, indices))
}

/// Computes the output shape for matrix multiplication, left-padding lower-rank operands with `1`s.
pub(crate) fn matmul_output_shape(lhs: &Shape, rhs: &Shape) -> CannResult<Shape> {
    let l_rank = lhs.num_dims();
    let r_rank = rhs.num_dims();
    if l_rank < 2 || r_rank < 2 {
        return Err(CannError::InvalidShape(format!(
            "matmul requires rank >= 2, got left={l_rank}, right={r_rank}"
        )));
    }
    let max_rank = l_rank.max(r_rank);
    let lhs_pad = left_pad_shape(lhs, max_rank);
    let rhs_pad = left_pad_shape(rhs, max_rank);
    burn_backend::calculate_matmul_output(&lhs_pad, &rhs_pad)
        .map_err(|e| CannError::InvalidShape(format!("{e:?}")))
}

fn left_pad_shape(shape: &Shape, target_rank: usize) -> Shape {
    let rank = shape.num_dims();
    if rank >= target_rank {
        return shape.clone();
    }
    let mut dims = vec![1usize; target_rank - rank];
    dims.extend_from_slice(shape);
    Shape::from(dims)
}

fn view_with_shape(tensor: &CannTensor, shape: &[i64]) -> CannResult<TensorView> {
    TensorView::contiguous(tensor.buf.clone(), shape.to_vec(), tensor.cann_dtype()?)
}

/// General matmul routing: 2D -> `mm`, ND×2D -> flattened `mm`, 3D (matching batch) -> `bmm`,
/// otherwise rank-aligned `matmul`.
pub fn matmul_float(lhs: CannTensor, rhs: CannTensor) -> CannResult<CannTensor> {
    let out_shape = matmul_output_shape(&lhs.shape, &rhs.shape)?;
    let out = alloc_tensor(out_shape, lhs.dtype, &lhs.device)?;
    if out.is_empty() {
        return Ok(out);
    }
    if lhs.is_empty() || rhs.is_empty() {
        return full_tensor(out.shape, out.dtype, Scalar::Float(0.0), &out.device);
    }
    let a = ensure_contiguous(&lhs)?;
    let b = ensure_contiguous(&rhs)?;
    let ctx = get_or_init_context(a.device.index)?;
    let a_rank = a.shape.num_dims();
    let b_rank = b.shape.num_dims();
    ctx.with_workspace(|rt, ws| {
        let ops = rt.ops();
        let st = rt.default_stream();
        if a_rank == 2 && b_rank == 2 {
            ops.mm(&a.to_view()?, &b.to_view()?, &out.to_view()?, 0, ws, st)
        } else if a_rank >= 3 && b_rank == 2 {
            let m_total = a.shape[..a_rank - 1]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| CannError::InvalidShape("matmul flattened M overflow".into()))?;
            let k = a.shape[a_rank - 1];
            let n = b.shape[1];
            let a_2d = view_with_shape(&a, &[m_total as i64, k as i64])?;
            let out_2d = view_with_shape(&out, &[m_total as i64, n as i64])?;
            ops.mm(&a_2d, &b.to_view()?, &out_2d, 0, ws, st)
        } else if a_rank == 3 && b_rank == 3 && a.shape[0] == b.shape[0] {
            ops.bmm(&a.to_view()?, &b.to_view()?, &out.to_view()?, 0, ws, st)
        } else {
            let max_rank = a_rank.max(b_rank);
            let a_view = view_with_shape(&a, &shape_to_i64(&left_pad_shape(&a.shape, max_rank)))?;
            let b_view = view_with_shape(&b, &shape_to_i64(&left_pad_shape(&b.shape, max_rank)))?;
            ops.matmul(&a_view, &b_view, &out.to_view()?, 0, ws, st)
        }
    })?;
    Ok(out)
}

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
pub fn select_tensor(tensor: CannTensor, dim: usize, indices: CannTensor) -> CannResult<CannTensor> {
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
pub fn gather_tensor(dim: usize, tensor: CannTensor, indices: CannTensor) -> CannResult<CannTensor> {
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
            IndexingUpdateOp::Assign => {
                ops.scatter(&src.to_view()?, dim as i64, &idx.to_view()?, &val.to_view()?, 0, &out.to_view()?, ws, st)
            }
            IndexingUpdateOp::Add => {
                ops.scatter_add(&src.to_view()?, dim as i64, &idx.to_view()?, &val.to_view()?, &out.to_view()?, ws, st)
            }
            IndexingUpdateOp::Mul => {
                ops.scatter(&src.to_view()?, dim as i64, &idx.to_view()?, &val.to_view()?, 2, &out.to_view()?, ws, st)
            }
            IndexingUpdateOp::Min | IndexingUpdateOp::Max => unreachable!(),
        }
    })?;
    Ok(out)
}

/// Generates random floating-point tensors using native ACLNN RNG or deterministic host Bernoulli.
pub fn float_random_tensor(
    shape: Shape,
    distribution: Distribution,
    device: &crate::device::CannDevice,
    dtype: DType,
) -> CannResult<CannTensor> {
    let out = alloc_tensor(shape.clone(), dtype, device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let ctx = get_or_init_context(device.index)?;
    match distribution {
        Distribution::Default => {
            let (seed, offset) = ctx.rng_state.lock().expect("rng lock").next_uniform_args(out.num_elements());
            ctx.with_workspace(|rt, ws| {
                rt.ops()
                    .inplace_uniform(&out.to_view()?, 0.0, 1.0, seed, offset, ws, rt.default_stream())
            })?;
            Ok(out)
        }
        Distribution::Uniform(from, to) => {
            let (seed, offset) = ctx.rng_state.lock().expect("rng lock").next_uniform_args(out.num_elements());
            ctx.with_workspace(|rt, ws| {
                rt.ops()
                    .inplace_uniform(&out.to_view()?, from, to, seed, offset, ws, rt.default_stream())
            })?;
            Ok(out)
        }
        Distribution::Normal(mean, std) => {
            let (seed, offset) = ctx.rng_state.lock().expect("rng lock").next_normal_args(out.num_elements());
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
    device: &crate::device::CannDevice,
    dtype: BoolDType,
    value: bool,
) -> CannResult<CannTensor> {
    let bdtype = check_bool_dtype(dtype)?;
    let _ = bool_dtype_to_burn(dtype);
    full_tensor(shape, bdtype, Scalar::Bool(value), device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_output_shape_handles_broadcast_and_errors() {
        assert_eq!(
            matmul_output_shape(&Shape::from([2usize, 3]), &Shape::from([3usize, 4])).unwrap(),
            Shape::from([2usize, 4])
        );
        assert_eq!(
            matmul_output_shape(&Shape::from([2usize, 3, 4]), &Shape::from([4usize, 3])).unwrap(),
            Shape::from([2usize, 3, 3])
        );
        assert_eq!(
            matmul_output_shape(&Shape::from([3usize, 4]), &Shape::from([2usize, 4, 5])).unwrap(),
            Shape::from([2usize, 3, 5])
        );
        assert_eq!(
            matmul_output_shape(
                &Shape::from([2usize, 1, 3, 4]),
                &Shape::from([5usize, 4, 6])
            )
            .unwrap(),
            Shape::from([2usize, 5, 3, 6])
        );
        assert!(matmul_output_shape(&Shape::from([2usize, 3]), &Shape::from([4usize, 5])).is_err());
        assert!(matmul_output_shape(&Shape::from([3usize]), &Shape::from([3usize, 4])).is_err());
    }
}
