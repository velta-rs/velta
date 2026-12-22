//! `IntTensorOps` implementation for [`CannBackend`].

use std::future::Future;

use burn_backend::ops::IntTensorOps;
use burn_backend::tensor::{BoolTensor, Device, FloatTensor, IndexingUpdateOp, IntTensor};
use burn_backend::{
    BoolDType, Distribution, ExecutionError, FloatDType, IntDType, Scalar, Shape, Slice,
};

use crate::device::cann_err_to_exec;
use crate::ops_helpers::{
    binary_op, compare_op, compare_scalar_op, expand_tensor, gather_tensor, mask_fill_op,
    mask_where_op, reduce_argext, reduce_ext_dim_with_indices, reduce_sum_all, reduce_sum_dim,
    scatter_tensor, select_assign_tensor, select_tensor, slice_assign_tensor, slice_tensor,
    unary_op,
};
use crate::ops_host::{self, CumOp, IntBinOp};
use crate::tensor::{
    alloc_tensor, cast_tensor, float_dtype_to_burn, full_tensor, int_dtype_to_burn,
    permute_tensor, reshape_tensor, scalar_to_cann, swap_dims_tensor, tensor_from_data,
    tensor_into_data, to_device,
};
use crate::CannBackend;

fn int_scalar_tensor(lhs: &IntTensor<CannBackend>, rhs: Scalar) -> IntTensor<CannBackend> {
    full_tensor(Shape::from([1usize]), lhs.dtype, rhs, &lhs.device)
        .expect("burn-cann int scalar tensor failed")
}

impl IntTensorOps<Self> for CannBackend {
    fn int_empty(shape: Shape, device: &Device<Self>, dtype: IntDType) -> IntTensor<Self> {
        alloc_tensor(shape, int_dtype_to_burn(dtype), device).expect("burn-cann int_empty failed")
    }

    fn int_zeros(shape: Shape, device: &Device<Self>, dtype: IntDType) -> IntTensor<Self> {
        full_tensor(shape, int_dtype_to_burn(dtype), Scalar::Int(0), device)
            .expect("burn-cann int_zeros failed")
    }

    fn int_ones(shape: Shape, device: &Device<Self>, dtype: IntDType) -> IntTensor<Self> {
        full_tensor(shape, int_dtype_to_burn(dtype), Scalar::Int(1), device)
            .expect("burn-cann int_ones failed")
    }

    fn int_full(
        shape: Shape,
        fill_value: Scalar,
        device: &Device<Self>,
        dtype: IntDType,
    ) -> IntTensor<Self> {
        full_tensor(shape, int_dtype_to_burn(dtype), fill_value, device)
            .expect("burn-cann int_full failed")
    }

    fn int_into_data(
        tensor: IntTensor<Self>,
    ) -> impl Future<Output = Result<burn_backend::TensorData, ExecutionError>> + Send {
        let res = tensor_into_data(tensor).map_err(cann_err_to_exec);
        async move { res }
    }

    fn int_from_data(data: burn_backend::TensorData, device: &Device<Self>) -> IntTensor<Self> {
        tensor_from_data(data, device)
    }

    fn int_to_device(tensor: IntTensor<Self>, device: &Device<Self>) -> IntTensor<Self> {
        to_device(tensor, device)
    }

    fn int_reshape(tensor: IntTensor<Self>, shape: Shape) -> IntTensor<Self> {
        reshape_tensor(tensor, shape).expect("burn-cann int_reshape failed")
    }

    fn int_slice(tensor: IntTensor<Self>, slices: &[Slice]) -> IntTensor<Self> {
        slice_tensor(tensor, slices).expect("burn-cann int_slice failed")
    }

    fn int_slice_assign(
        tensor: IntTensor<Self>,
        slices: &[Slice],
        value: IntTensor<Self>,
    ) -> IntTensor<Self> {
        slice_assign_tensor(tensor, slices, value).expect("burn-cann int_slice_assign failed")
    }

    fn int_into_float(tensor: IntTensor<Self>, out_dtype: FloatDType) -> FloatTensor<Self> {
        cast_tensor(&tensor, float_dtype_to_burn(out_dtype)).expect("burn-cann int_into_float failed")
    }

    fn int_mask_where(
        tensor: IntTensor<Self>,
        mask: BoolTensor<Self>,
        value: IntTensor<Self>,
    ) -> IntTensor<Self> {
        mask_where_op(tensor, mask, value).expect("burn-cann int_mask_where failed")
    }

    fn int_mask_fill(
        tensor: IntTensor<Self>,
        mask: BoolTensor<Self>,
        value: Scalar,
    ) -> IntTensor<Self> {
        mask_fill_op(tensor, mask, value).expect("burn-cann int_mask_fill failed")
    }

    fn int_gather(
        dim: usize,
        tensor: IntTensor<Self>,
        indices: IntTensor<Self>,
    ) -> IntTensor<Self> {
        gather_tensor(dim, tensor, indices).expect("burn-cann int_gather failed")
    }

    fn int_scatter(
        dim: usize,
        tensor: IntTensor<Self>,
        indices: IntTensor<Self>,
        value: IntTensor<Self>,
        update: IndexingUpdateOp,
    ) -> IntTensor<Self> {
        scatter_tensor(dim, tensor, indices, value, update).expect("burn-cann int_scatter failed")
    }

    fn int_select(
        tensor: IntTensor<Self>,
        dim: usize,
        indices: IntTensor<Self>,
    ) -> IntTensor<Self> {
        select_tensor(tensor, dim, indices).expect("burn-cann int_select failed")
    }

    fn int_select_assign(
        tensor: IntTensor<Self>,
        dim: usize,
        indices: IntTensor<Self>,
        value: IntTensor<Self>,
        update: IndexingUpdateOp,
    ) -> IntTensor<Self> {
        select_assign_tensor(tensor, dim, indices, value, update)
            .expect("burn-cann int_select_assign failed")
    }

    fn int_equal(
        lhs: IntTensor<Self>,
        rhs: IntTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.eq_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_equal failed")
    }

    fn int_not_equal(
        lhs: IntTensor<Self>,
        rhs: IntTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.ne_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_not_equal failed")
    }

    fn int_equal_elem(
        lhs: IntTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.eq_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_equal_elem failed")
    }

    fn int_not_equal_elem(
        lhs: IntTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.ne_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_not_equal_elem failed")
    }

    fn int_greater(
        lhs: IntTensor<Self>,
        rhs: IntTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.gt_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_greater failed")
    }

    fn int_greater_elem(
        lhs: IntTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.gt_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_greater_elem failed")
    }

    fn int_greater_equal(
        lhs: IntTensor<Self>,
        rhs: IntTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.ge_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_greater_equal failed")
    }

    fn int_greater_equal_elem(
        lhs: IntTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.ge_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_greater_equal_elem failed")
    }

    fn int_lower(
        lhs: IntTensor<Self>,
        rhs: IntTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.lt_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_lower failed")
    }

    fn int_lower_elem(
        lhs: IntTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.lt_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_lower_elem failed")
    }

    fn int_lower_equal(
        lhs: IntTensor<Self>,
        rhs: IntTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.le_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_lower_equal failed")
    }

    fn int_lower_equal_elem(
        lhs: IntTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.le_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann int_lower_equal_elem failed")
    }

    fn int_add(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.add(a, b, 1.0, o, ws, st)
        })
        .expect("burn-cann int_add failed")
    }

    fn int_add_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let out = alloc_tensor(lhs.shape.clone(), lhs.dtype, &lhs.device)
            .expect("burn-cann int_add_scalar alloc failed");
        if out.is_empty() {
            return out;
        }
        let other = scalar_to_cann(rhs, lhs.dtype).expect("burn-cann int_add_scalar scalar");
        let alpha = scalar_to_cann(Scalar::Int(1), lhs.dtype).expect("burn-cann int_add_scalar alpha");
        let ctx = lhs.context().expect("burn-cann context");
        let src = crate::tensor::ensure_contiguous(&lhs).expect("burn-cann contiguous");
        ctx.with_workspace(|rt, ws| {
            rt.ops()
                .adds(&src.to_view()?, other, alpha, &out.to_view()?, ws, rt.default_stream())
        })
        .expect("burn-cann int_add_scalar failed");
        out
    }

    fn int_sub(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.sub(a, b, 1.0, o, ws, st)
        })
        .expect("burn-cann int_sub failed")
    }

    fn int_sub_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::int_sub(lhs, rhs_t)
    }

    fn int_mul(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.mul(a, b, o, ws, st)
        })
        .expect("burn-cann int_mul failed")
    }

    fn int_mul_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::int_mul(lhs, rhs_t)
    }

    fn int_div(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_binary_host(lhs, rhs, IntBinOp::Div).expect("burn-cann int_div failed")
    }

    fn int_div_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::int_div(lhs, rhs_t)
    }

    fn int_remainder(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_binary_host(lhs, rhs, IntBinOp::Rem).expect("burn-cann int_remainder failed")
    }

    fn int_remainder_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::int_remainder(lhs, rhs_t)
    }

    fn int_matmul(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_matmul_host(lhs, rhs).expect("burn-cann int_matmul failed")
    }

    fn int_neg(tensor: IntTensor<Self>) -> IntTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.neg(x, o, ws, st))
            .expect("burn-cann int_neg failed")
    }

    fn int_sum(tensor: IntTensor<Self>) -> IntTensor<Self> {
        reduce_sum_all(tensor).expect("burn-cann int_sum failed")
    }

    fn int_sum_dim(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        reduce_sum_dim(tensor, dim).expect("burn-cann int_sum_dim failed")
    }

    fn int_prod(tensor: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_prod_host(tensor, None).expect("burn-cann int_prod failed")
    }

    fn int_prod_dim(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        ops_host::int_prod_host(tensor, Some(dim)).expect("burn-cann int_prod_dim failed")
    }

    fn int_mean_dim(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        let len = tensor.shape[dim] as i64;
        let summed = reduce_sum_dim(tensor, dim).expect("burn-cann int_mean_dim sum failed");
        Self::int_div_scalar(summed, Scalar::Int(len))
    }

    fn int_cumsum(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        ops_host::cum_int_host(tensor, dim, CumOp::Sum).expect("burn-cann int_cumsum failed")
    }

    fn int_cumprod(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        ops_host::cum_int_host(tensor, dim, CumOp::Prod).expect("burn-cann int_cumprod failed")
    }

    fn int_cummin(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        ops_host::cum_int_host(tensor, dim, CumOp::Min).expect("burn-cann int_cummin failed")
    }

    fn int_cummax(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        ops_host::cum_int_host(tensor, dim, CumOp::Max).expect("burn-cann int_cummax failed")
    }

    fn int_argmax(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        let out_dtype = IntDType::from(tensor.dtype);
        reduce_argext(tensor, dim, out_dtype, true).expect("burn-cann int_argmax failed")
    }

    fn int_argmin(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        let out_dtype = IntDType::from(tensor.dtype);
        reduce_argext(tensor, dim, out_dtype, false).expect("burn-cann int_argmin failed")
    }

    fn int_max_dim(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        let idx_dtype = IntDType::from(tensor.dtype);
        reduce_ext_dim_with_indices(tensor, dim, idx_dtype, true)
            .expect("burn-cann int_max_dim failed")
            .0
    }

    fn int_min_dim(tensor: IntTensor<Self>, dim: usize) -> IntTensor<Self> {
        let idx_dtype = IntDType::from(tensor.dtype);
        reduce_ext_dim_with_indices(tensor, dim, idx_dtype, false)
            .expect("burn-cann int_min_dim failed")
            .0
    }

    fn int_abs(tensor: IntTensor<Self>) -> IntTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.abs(x, o, ws, st))
            .expect("burn-cann int_abs failed")
    }

    fn int_swap_dims(tensor: IntTensor<Self>, dim1: usize, dim2: usize) -> IntTensor<Self> {
        swap_dims_tensor(tensor, dim1, dim2).expect("burn-cann int_swap_dims failed")
    }

    fn int_permute(tensor: IntTensor<Self>, axes: &[usize]) -> IntTensor<Self> {
        permute_tensor(tensor, axes).expect("burn-cann int_permute failed")
    }

    fn int_flip(tensor: IntTensor<Self>, axes: &[usize]) -> IntTensor<Self> {
        ops_host::flip_host(tensor, axes).expect("burn-cann int_flip failed")
    }

    fn int_random(
        shape: Shape,
        distribution: Distribution,
        device: &Device<Self>,
        dtype: IntDType,
    ) -> IntTensor<Self> {
        ops_host::int_random_host(shape, distribution, device, dtype)
            .expect("burn-cann int_random failed")
    }

    fn int_expand(tensor: IntTensor<Self>, shape: Shape) -> IntTensor<Self> {
        expand_tensor(tensor, shape).expect("burn-cann int_expand failed")
    }

    fn bitwise_and(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_binary_host(lhs, rhs, IntBinOp::BitAnd).expect("burn-cann bitwise_and failed")
    }

    fn bitwise_and_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::bitwise_and(lhs, rhs_t)
    }

    fn bitwise_or(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_binary_host(lhs, rhs, IntBinOp::BitOr).expect("burn-cann bitwise_or failed")
    }

    fn bitwise_or_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::bitwise_or(lhs, rhs_t)
    }

    fn bitwise_xor(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_binary_host(lhs, rhs, IntBinOp::BitXor).expect("burn-cann bitwise_xor failed")
    }

    fn bitwise_xor_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::bitwise_xor(lhs, rhs_t)
    }

    fn bitwise_not(tensor: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_not_host(tensor).expect("burn-cann bitwise_not failed")
    }

    fn bitwise_left_shift(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_binary_host(lhs, rhs, IntBinOp::Shl)
            .expect("burn-cann bitwise_left_shift failed")
    }

    fn bitwise_left_shift_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::bitwise_left_shift(lhs, rhs_t)
    }

    fn bitwise_right_shift(lhs: IntTensor<Self>, rhs: IntTensor<Self>) -> IntTensor<Self> {
        ops_host::int_binary_host(lhs, rhs, IntBinOp::Shr)
            .expect("burn-cann bitwise_right_shift failed")
    }

    fn bitwise_right_shift_scalar(lhs: IntTensor<Self>, rhs: Scalar) -> IntTensor<Self> {
        let rhs_t = int_scalar_tensor(&lhs, rhs);
        Self::bitwise_right_shift(lhs, rhs_t)
    }

    fn int_cast(tensor: IntTensor<Self>, dtype: IntDType) -> IntTensor<Self> {
        cast_tensor(&tensor, int_dtype_to_burn(dtype)).expect("burn-cann int_cast failed")
    }

    fn int_unfold(
        tensor: IntTensor<Self>,
        dim: usize,
        size: usize,
        step: usize,
    ) -> IntTensor<Self> {
        ops_host::unfold_host(tensor, dim, size, step).expect("burn-cann int_unfold failed")
    }
}
