//! Reduction and matrix-multiplication ACLNN dispatch helpers.

use burn_backend::{IntDType, Scalar, Shape};
use velta_cann::{CannError, CannResult, TensorView};

use crate::device::get_or_init_context;
use crate::tensor::{
    alloc_tensor, cast_tensor, ensure_contiguous, full_tensor, int_dtype_to_burn, shape_to_i64,
    CannTensor,
};

/// Reduces all elements with `aclnnReduceSum`, returning shape `[1]`.
pub fn reduce_sum_all(tensor: CannTensor) -> CannResult<CannTensor> {
    let out = alloc_tensor(Shape::from([1usize]), tensor.dtype, &tensor.device)?;
    if tensor.is_empty() {
        return full_tensor(
            Shape::from([1usize]),
            tensor.dtype,
            Scalar::Float(0.0),
            &tensor.device,
        );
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
        rt.ops().reduce_sum(
            &src.to_view()?,
            &dims,
            false,
            cdtype,
            &out.to_view()?,
            ws,
            rt.default_stream(),
        )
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
    let idx_i64 = alloc_tensor(out_shape, burn_backend::DType::I64, &src.device)?;
    let ctx = get_or_init_context(src.device.index)?;
    ctx.with_workspace(|rt, ws| {
        if is_max {
            rt.ops().argmax(
                &src.to_view()?,
                dim as i64,
                true,
                &idx_i64.to_view()?,
                ws,
                rt.default_stream(),
            )
        } else {
            rt.ops().argmin(
                &src.to_view()?,
                dim as i64,
                true,
                &idx_i64.to_view()?,
                ws,
                rt.default_stream(),
            )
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
    let idx_i64 = alloc_tensor(out_shape, burn_backend::DType::I64, &src.device)?;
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

/// General matmul routing: 2D -> `mm`, NDx2D -> flattened `mm`, 3D (matching batch) -> `bmm`,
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
