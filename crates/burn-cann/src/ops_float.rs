//! `FloatTensorOps` implementation for [`CannBackend`].

use std::future::Future;

use burn_backend::ops::{FloatTensorOps, IntTensorOps};
use burn_backend::tensor::{BoolTensor, Device, FloatTensor, IndexingUpdateOp, IntTensor};
use burn_backend::{
    BoolDType, Distribution, ExecutionError, FloatDType, IntDType, Scalar, Shape, Slice,
};

use crate::device::cann_err_to_exec;
use crate::ops_helpers::{
    binary_op, compare_op, compare_scalar_op, expand_tensor, float_add_sub_scalar,
    float_mul_div_scalar, float_random_tensor, gather_tensor, mask_fill_op, mask_where_op,
    matmul_float, reduce_argext, reduce_ext_dim_with_indices, reduce_sum_all, reduce_sum_dim,
    scatter_tensor, select_assign_tensor, select_tensor, slice_assign_tensor, slice_tensor,
    unary_op,
};
use crate::ops_host::{self, CumOp};
use crate::tensor::{
    alloc_tensor, cast_tensor, float_dtype_to_burn, full_tensor, int_dtype_to_burn,
    permute_tensor, reshape_tensor, scalar_to_cann, swap_dims_tensor, tensor_from_data,
    tensor_into_data, to_device,
};
use crate::CannBackend;

impl FloatTensorOps<Self> for CannBackend {
    fn float_from_data(data: burn_backend::TensorData, device: &Device<Self>) -> FloatTensor<Self> {
        tensor_from_data(data, device)
    }

    fn float_random(
        shape: Shape,
        distribution: Distribution,
        device: &Device<Self>,
        dtype: FloatDType,
    ) -> FloatTensor<Self> {
        float_random_tensor(shape, distribution, device, float_dtype_to_burn(dtype))
            .expect("burn-cann float_random failed")
    }

    fn float_zeros(shape: Shape, device: &Device<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        full_tensor(shape, float_dtype_to_burn(dtype), Scalar::Float(0.0), device)
            .expect("burn-cann float_zeros failed")
    }

    fn float_ones(shape: Shape, device: &Device<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        full_tensor(shape, float_dtype_to_burn(dtype), Scalar::Float(1.0), device)
            .expect("burn-cann float_ones failed")
    }

    fn float_full(
        shape: Shape,
        fill_value: Scalar,
        device: &Device<Self>,
        dtype: FloatDType,
    ) -> FloatTensor<Self> {
        full_tensor(shape, float_dtype_to_burn(dtype), fill_value, device)
            .expect("burn-cann float_full failed")
    }

    fn float_into_data(
        tensor: FloatTensor<Self>,
    ) -> impl Future<Output = Result<burn_backend::TensorData, ExecutionError>> + Send {
        let res = tensor_into_data(tensor).map_err(cann_err_to_exec);
        async move { res }
    }

    fn float_to_device(tensor: FloatTensor<Self>, device: &Device<Self>) -> FloatTensor<Self> {
        to_device(tensor, device)
    }

    fn float_into_int(tensor: FloatTensor<Self>, out_dtype: IntDType) -> IntTensor<Self> {
        cast_tensor(&tensor, int_dtype_to_burn(out_dtype)).expect("burn-cann float_into_int failed")
    }

    fn float_empty(shape: Shape, device: &Device<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        alloc_tensor(shape, float_dtype_to_burn(dtype), device)
            .expect("burn-cann float_empty failed")
    }

    fn float_add(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.add(a, b, 1.0, o, ws, st)
        })
        .expect("burn-cann float_add failed")
    }

    fn float_add_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        float_add_sub_scalar(lhs, rhs, false).expect("burn-cann float_add_scalar failed")
    }

    fn float_sub(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.sub(a, b, 1.0, o, ws, st)
        })
        .expect("burn-cann float_sub failed")
    }

    fn float_sub_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        float_add_sub_scalar(lhs, rhs, true).expect("burn-cann float_sub_scalar failed")
    }

    fn float_mul(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.mul(a, b, o, ws, st)
        })
        .expect("burn-cann float_mul failed")
    }

    fn float_mul_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        float_mul_div_scalar(lhs, rhs, false).expect("burn-cann float_mul_scalar failed")
    }

    fn float_div(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.div(a, b, o, ws, st)
        })
        .expect("burn-cann float_div failed")
    }

    fn float_div_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        float_mul_div_scalar(lhs, rhs, true).expect("burn-cann float_div_scalar failed")
    }

    fn float_remainder(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        let q = Self::float_floor(Self::float_div(lhs.clone(), rhs.clone()));
        Self::float_sub(lhs, Self::float_mul(rhs, q))
    }

    fn float_remainder_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        let rhs_t = full_tensor(Shape::from([1usize]), lhs.dtype, rhs, &lhs.device)
            .expect("burn-cann float_remainder_scalar failed");
        Self::float_remainder(lhs, rhs_t)
    }

    fn float_matmul(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        matmul_float(lhs, rhs).expect("burn-cann float_matmul failed")
    }

    fn float_cross(
        lhs: FloatTensor<Self>,
        rhs: FloatTensor<Self>,
        dim: usize,
    ) -> FloatTensor<Self> {
        let make_idx = |i: i64, dev: &Device<Self>| {
            Self::int_from_data(burn_backend::TensorData::from([i]), dev)
        };
        let i0 = make_idx(0, &lhs.device);
        let i1 = make_idx(1, &lhs.device);
        let i2 = make_idx(2, &lhs.device);
        let a0 = Self::float_select(lhs.clone(), dim, i0.clone());
        let a1 = Self::float_select(lhs.clone(), dim, i1.clone());
        let a2 = Self::float_select(lhs, dim, i2.clone());
        let b0 = Self::float_select(rhs.clone(), dim, i0);
        let b1 = Self::float_select(rhs.clone(), dim, i1);
        let b2 = Self::float_select(rhs, dim, i2);
        let c0 = Self::float_sub(
            Self::float_mul(a1.clone(), b2.clone()),
            Self::float_mul(a2.clone(), b1.clone()),
        );
        let c1 = Self::float_sub(
            Self::float_mul(a2, b0.clone()),
            Self::float_mul(a0.clone(), b2),
        );
        let c2 = Self::float_sub(Self::float_mul(a0, b1), Self::float_mul(a1, b0));
        Self::float_cat(vec![c0, c1, c2], dim)
    }

    fn float_neg(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.neg(x, o, ws, st))
            .expect("burn-cann float_neg failed")
    }

    fn float_recip(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.reciprocal(x, o, ws, st))
            .expect("burn-cann float_recip failed")
    }

    fn float_swap_dims(tensor: FloatTensor<Self>, dim1: usize, dim2: usize) -> FloatTensor<Self> {
        swap_dims_tensor(tensor, dim1, dim2).expect("burn-cann float_swap_dims failed")
    }

    fn float_permute(tensor: FloatTensor<Self>, axes: &[usize]) -> FloatTensor<Self> {
        permute_tensor(tensor, axes).expect("burn-cann float_permute failed")
    }

    fn float_flip(tensor: FloatTensor<Self>, axes: &[usize]) -> FloatTensor<Self> {
        ops_host::flip_host(tensor, axes).expect("burn-cann float_flip failed")
    }

    fn float_reshape(tensor: FloatTensor<Self>, shape: Shape) -> FloatTensor<Self> {
        reshape_tensor(tensor, shape).expect("burn-cann float_reshape failed")
    }

    fn float_gather(
        dim: usize,
        tensor: FloatTensor<Self>,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        gather_tensor(dim, tensor, indices).expect("burn-cann float_gather failed")
    }

    fn float_scatter(
        dim: usize,
        tensor: FloatTensor<Self>,
        indices: IntTensor<Self>,
        value: FloatTensor<Self>,
        update: IndexingUpdateOp,
    ) -> FloatTensor<Self> {
        scatter_tensor(dim, tensor, indices, value, update).expect("burn-cann float_scatter failed")
    }

    fn float_select(
        tensor: FloatTensor<Self>,
        dim: usize,
        indices: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        select_tensor(tensor, dim, indices).expect("burn-cann float_select failed")
    }

    fn float_select_assign(
        tensor: FloatTensor<Self>,
        dim: usize,
        indices: IntTensor<Self>,
        value: FloatTensor<Self>,
        update: IndexingUpdateOp,
    ) -> FloatTensor<Self> {
        select_assign_tensor(tensor, dim, indices, value, update)
            .expect("burn-cann float_select_assign failed")
    }

    fn float_slice(tensor: FloatTensor<Self>, slices: &[Slice]) -> FloatTensor<Self> {
        slice_tensor(tensor, slices).expect("burn-cann float_slice failed")
    }

    fn float_slice_assign(
        tensor: FloatTensor<Self>,
        slices: &[Slice],
        value: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        slice_assign_tensor(tensor, slices, value).expect("burn-cann float_slice_assign failed")
    }

    fn float_mask_where(
        tensor: FloatTensor<Self>,
        mask: BoolTensor<Self>,
        value: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        mask_where_op(tensor, mask, value).expect("burn-cann float_mask_where failed")
    }

    fn float_mask_fill(
        tensor: FloatTensor<Self>,
        mask: BoolTensor<Self>,
        value: Scalar,
    ) -> FloatTensor<Self> {
        mask_fill_op(tensor, mask, value).expect("burn-cann float_mask_fill failed")
    }

    fn float_equal(
        lhs: FloatTensor<Self>,
        rhs: FloatTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.eq_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_equal failed")
    }

    fn float_not_equal(
        lhs: FloatTensor<Self>,
        rhs: FloatTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.ne_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_not_equal failed")
    }

    fn float_equal_elem(
        lhs: FloatTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.eq_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_equal_elem failed")
    }

    fn float_not_equal_elem(
        lhs: FloatTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.ne_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_not_equal_elem failed")
    }

    fn float_greater(
        lhs: FloatTensor<Self>,
        rhs: FloatTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.gt_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_greater failed")
    }

    fn float_greater_elem(
        lhs: FloatTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.gt_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_greater_elem failed")
    }

    fn float_greater_equal(
        lhs: FloatTensor<Self>,
        rhs: FloatTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.ge_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_greater_equal failed")
    }

    fn float_greater_equal_elem(
        lhs: FloatTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.ge_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_greater_equal_elem failed")
    }

    fn float_lower(
        lhs: FloatTensor<Self>,
        rhs: FloatTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.lt_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_lower failed")
    }

    fn float_lower_elem(
        lhs: FloatTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.lt_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_lower_elem failed")
    }

    fn float_lower_equal(
        lhs: FloatTensor<Self>,
        rhs: FloatTensor<Self>,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.le_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_lower_equal failed")
    }

    fn float_lower_equal_elem(
        lhs: FloatTensor<Self>,
        rhs: Scalar,
        out_dtype: BoolDType,
    ) -> BoolTensor<Self> {
        compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| {
            ops.le_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann float_lower_equal_elem failed")
    }

    fn float_sum(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        reduce_sum_all(tensor).expect("burn-cann float_sum failed")
    }

    fn float_sum_dim(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        reduce_sum_dim(tensor, dim).expect("burn-cann float_sum_dim failed")
    }

    fn float_mean_dim(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        let len = tensor.shape[dim] as f64;
        let summed = reduce_sum_dim(tensor, dim).expect("burn-cann float_mean_dim sum failed");
        Self::float_div_scalar(summed, Scalar::Float(len))
    }

    fn float_cumsum(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        ops_host::cum_float_host(tensor, dim, CumOp::Sum).expect("burn-cann float_cumsum failed")
    }

    fn float_cumprod(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        ops_host::cum_float_host(tensor, dim, CumOp::Prod).expect("burn-cann float_cumprod failed")
    }

    fn float_cummin(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        ops_host::cum_float_host(tensor, dim, CumOp::Min).expect("burn-cann float_cummin failed")
    }

    fn float_cummax(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        ops_host::cum_float_host(tensor, dim, CumOp::Max).expect("burn-cann float_cummax failed")
    }

    fn float_cast(tensor: FloatTensor<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        cast_tensor(&tensor, float_dtype_to_burn(dtype)).expect("burn-cann float_cast failed")
    }

    fn float_exp(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.exp(x, o, ws, st))
            .expect("burn-cann float_exp failed")
    }

    fn float_log(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.log(x, o, ws, st))
            .expect("burn-cann float_log failed")
    }

    fn float_log1p(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::float_log(Self::float_add_scalar(tensor, Scalar::Float(1.0)))
    }

    fn float_powf(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_binary_host(lhs, rhs, f64::powf).expect("burn-cann float_powf failed")
    }

    fn float_powf_scalar_impl(tensor: FloatTensor<Self>, value: Scalar) -> FloatTensor<Self> {
        let dtype = tensor.dtype;
        let exp = scalar_to_cann(value, dtype).expect("burn-cann scalar conversion failed");
        unary_op(tensor, |ops, x, o, ws, st| {
            ops.pow_tensor_scalar(x, exp, o, ws, st)
        })
        .expect("burn-cann float_powf_scalar_impl failed")
    }

    fn float_sqrt(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.sqrt(x, o, ws, st))
            .expect("burn-cann float_sqrt failed")
    }

    fn float_abs(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.abs(x, o, ws, st))
            .expect("burn-cann float_abs failed")
    }

    fn float_cos(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.cos(x, o, ws, st))
            .expect("burn-cann float_cos failed")
    }

    fn float_sin(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.sin(x, o, ws, st))
            .expect("burn-cann float_sin failed")
    }

    fn float_tan(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        let s = Self::float_sin(tensor.clone());
        let c = Self::float_cos(tensor);
        Self::float_div(s, c)
    }

    fn float_cosh(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        let neg = Self::float_neg(tensor.clone());
        let sum = Self::float_add(Self::float_exp(tensor), Self::float_exp(neg));
        Self::float_mul_scalar(sum, Scalar::Float(0.5))
    }

    fn float_sinh(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        let neg = Self::float_neg(tensor.clone());
        let diff = Self::float_sub(Self::float_exp(tensor), Self::float_exp(neg));
        Self::float_mul_scalar(diff, Scalar::Float(0.5))
    }

    fn float_tanh(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.tanh(x, o, ws, st))
            .expect("burn-cann float_tanh failed")
    }

    fn float_acos(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_unary_host(tensor, f64::acos).expect("burn-cann float_acos failed")
    }

    fn float_acosh(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_unary_host(tensor, f64::acosh).expect("burn-cann float_acosh failed")
    }

    fn float_asin(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_unary_host(tensor, f64::asin).expect("burn-cann float_asin failed")
    }

    fn float_asinh(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_unary_host(tensor, f64::asinh).expect("burn-cann float_asinh failed")
    }

    fn float_atan(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_unary_host(tensor, f64::atan).expect("burn-cann float_atan failed")
    }

    fn float_atanh(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_unary_host(tensor, f64::atanh).expect("burn-cann float_atanh failed")
    }

    fn float_atan2(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_binary_host(lhs, rhs, f64::atan2).expect("burn-cann float_atan2 failed")
    }

    fn float_round(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        // Verified on Ascend 910B4: `aclnnRound` uses round-half-to-even, matching Burn's contract.
        unary_op(tensor, |ops, x, o, ws, st| ops.round(x, o, ws, st))
            .expect("burn-cann float_round failed")
    }

    fn float_floor(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.floor(x, o, ws, st))
            .expect("burn-cann float_floor failed")
    }

    fn float_ceil(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.ceil(x, o, ws, st))
            .expect("burn-cann float_ceil failed")
    }

    fn float_trunc(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        let abs_floor = Self::float_floor(Self::float_abs(tensor.clone()));
        Self::float_mul(Self::float_sign(tensor), abs_floor)
    }

    fn float_erf(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.erf(x, o, ws, st))
            .expect("burn-cann float_erf failed")
    }

    fn float_argmax(
        tensor: FloatTensor<Self>,
        dim: usize,
        out_dtype: IntDType,
    ) -> IntTensor<Self> {
        reduce_argext(tensor, dim, out_dtype, true).expect("burn-cann float_argmax failed")
    }

    fn float_argmin(
        tensor: FloatTensor<Self>,
        dim: usize,
        out_dtype: IntDType,
    ) -> IntTensor<Self> {
        reduce_argext(tensor, dim, out_dtype, false).expect("burn-cann float_argmin failed")
    }

    fn float_max(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        let out = alloc_tensor(Shape::from([1usize]), tensor.dtype, &tensor.device)
            .expect("burn-cann float_max alloc failed");
        if tensor.is_empty() {
            return out;
        }
        let ctx = tensor.context().expect("burn-cann context");
        let src = crate::tensor::ensure_contiguous(&tensor).expect("burn-cann contiguous");
        ctx.with_workspace(|rt, ws| {
            rt.ops()
                .max_all(&src.to_view()?, &out.to_view()?, ws, rt.default_stream())
        })
        .expect("burn-cann float_max failed");
        out
    }

    fn float_min(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        let out = alloc_tensor(Shape::from([1usize]), tensor.dtype, &tensor.device)
            .expect("burn-cann float_min alloc failed");
        if tensor.is_empty() {
            return out;
        }
        let ctx = tensor.context().expect("burn-cann context");
        let src = crate::tensor::ensure_contiguous(&tensor).expect("burn-cann contiguous");
        ctx.with_workspace(|rt, ws| {
            rt.ops()
                .min_all(&src.to_view()?, &out.to_view()?, ws, rt.default_stream())
        })
        .expect("burn-cann float_min failed");
        out
    }

    fn float_max_dim(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        reduce_ext_dim_with_indices(tensor, dim, IntDType::I64, true)
            .expect("burn-cann float_max_dim failed")
            .0
    }

    fn float_max_dim_with_indices(
        tensor: FloatTensor<Self>,
        dim: usize,
        indices_dtype: IntDType,
    ) -> (FloatTensor<Self>, IntTensor<Self>) {
        reduce_ext_dim_with_indices(tensor, dim, indices_dtype, true)
            .expect("burn-cann float_max_dim_with_indices failed")
    }

    fn float_min_dim(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        reduce_ext_dim_with_indices(tensor, dim, IntDType::I64, false)
            .expect("burn-cann float_min_dim failed")
            .0
    }

    fn float_min_dim_with_indices(
        tensor: FloatTensor<Self>,
        dim: usize,
        indices_dtype: IntDType,
    ) -> (FloatTensor<Self>, IntTensor<Self>) {
        reduce_ext_dim_with_indices(tensor, dim, indices_dtype, false)
            .expect("burn-cann float_min_dim_with_indices failed")
    }

    fn float_expand(tensor: FloatTensor<Self>, shape: Shape) -> FloatTensor<Self> {
        expand_tensor(tensor, shape).expect("burn-cann float_expand failed")
    }

    fn float_unfold(
        tensor: FloatTensor<Self>,
        dim: usize,
        size: usize,
        step: usize,
    ) -> FloatTensor<Self> {
        ops_host::unfold_host(tensor, dim, size, step).expect("burn-cann float_unfold failed")
    }

    // Note: `DType` helper retained implicitly via `float_dtype_to_burn`.
    fn float_clamp_min(tensor: FloatTensor<Self>, min: Scalar) -> FloatTensor<Self> {
        let dtype = tensor.dtype;
        let bound = full_tensor(Shape::from([1usize]), dtype, min, &tensor.device)
            .expect("burn-cann float_clamp_min failed");
        binary_op(tensor, bound, dtype, |ops, a, b, o, ws, st| {
            ops.maximum(a, b, o, ws, st)
        })
        .expect("burn-cann float_clamp_min failed")
    }

    fn float_clamp_max(tensor: FloatTensor<Self>, max: Scalar) -> FloatTensor<Self> {
        let dtype = tensor.dtype;
        let bound = full_tensor(Shape::from([1usize]), dtype, max, &tensor.device)
            .expect("burn-cann float_clamp_max failed");
        binary_op(tensor, bound, dtype, |ops, a, b, o, ws, st| {
            ops.minimum(a, b, o, ws, st)
        })
        .expect("burn-cann float_clamp_max failed")
    }
}
