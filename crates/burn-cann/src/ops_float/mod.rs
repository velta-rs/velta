//! `FloatTensorOps` implementation for [`CannBackend`].

mod helpers;

use std::future::Future;

use burn_backend::ops::FloatTensorOps;
use burn_backend::tensor::{BoolTensor, Device, FloatTensor, IndexingUpdateOp, IntTensor};
use burn_backend::{
    BoolDType, Distribution, ExecutionError, FloatDType, IntDType, Scalar, Shape, Slice,
};

use self::helpers::{
    float_clamp_bound, float_cross_impl, float_ext_dim_indices, float_extremum_all,
    float_hyperbolic, float_powf_scalar, float_remainder_impl,
};
use crate::device::cann_err_to_exec;
use crate::ops_helpers::{
    binary_op, compare_op, compare_scalar_op, expand_tensor, float_add_sub_scalar,
    float_mul_div_scalar, float_random_tensor, gather_tensor, mask_fill_op, mask_where_op,
    matmul_float, reduce_argext, reduce_sum_all, reduce_sum_dim, scatter_tensor,
    select_assign_tensor, select_tensor, slice_assign_tensor, slice_tensor, unary_op,
};
use crate::ops_host::{self, CumOp};
use crate::tensor::{
    alloc_tensor, cast_tensor, float_dtype_to_burn, full_tensor, int_dtype_to_burn,
    permute_tensor, reshape_tensor, swap_dims_tensor, tensor_from_data, tensor_into_data,
    to_device,
};
use crate::CannBackend;

macro_rules! float_cmp {
    ($name:ident, $op:ident) => {
        fn $name(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>, out_dtype: BoolDType) -> BoolTensor<Self> {
            compare_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| ops.$op(a, b, o, ws, st))
                .expect(concat!("burn-cann ", stringify!($name), " failed"))
        }
    };
}

macro_rules! float_cmp_elem {
    ($name:ident, $op:ident) => {
        fn $name(lhs: FloatTensor<Self>, rhs: Scalar, out_dtype: BoolDType) -> BoolTensor<Self> {
            compare_scalar_op(lhs, rhs, out_dtype, |ops, a, b, o, ws, st| ops.$op(a, b, o, ws, st))
                .expect(concat!("burn-cann ", stringify!($name), " failed"))
        }
    };
}

macro_rules! float_unary {
    ($name:ident, $op:ident) => {
        fn $name(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
            unary_op(tensor, |ops, x, o, ws, st| ops.$op(x, o, ws, st))
                .expect(concat!("burn-cann ", stringify!($name), " failed"))
        }
    };
}

macro_rules! float_unary_host {
    ($name:ident, $f:expr) => {
        fn $name(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
            ops_host::float_unary_host(tensor, $f)
                .expect(concat!("burn-cann ", stringify!($name), " failed"))
        }
    };
}

macro_rules! float_bin {
    ($name:ident, $op:ident $(, $alpha:expr)?) => {
        fn $name(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
            let dtype = lhs.dtype;
            binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| ops.$op(a, b, $($alpha,)? o, ws, st))
                .expect(concat!("burn-cann ", stringify!($name), " failed"))
        }
    };
}

impl FloatTensorOps<Self> for CannBackend {
    fn float_from_data(data: burn_backend::TensorData, device: &Device<Self>) -> FloatTensor<Self> {
        tensor_from_data(data, device)
    }
    fn float_random(shape: Shape, distribution: Distribution, device: &Device<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        float_random_tensor(shape, distribution, device, float_dtype_to_burn(dtype)).expect("burn-cann float_random failed")
    }
    fn float_zeros(shape: Shape, device: &Device<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        full_tensor(shape, float_dtype_to_burn(dtype), Scalar::Float(0.0), device).expect("burn-cann float_zeros failed")
    }
    fn float_ones(shape: Shape, device: &Device<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        full_tensor(shape, float_dtype_to_burn(dtype), Scalar::Float(1.0), device).expect("burn-cann float_ones failed")
    }
    fn float_full(shape: Shape, fill_value: Scalar, device: &Device<Self>, dtype: FloatDType) -> FloatTensor<Self> {
        full_tensor(shape, float_dtype_to_burn(dtype), fill_value, device).expect("burn-cann float_full failed")
    }
    fn float_into_data(tensor: FloatTensor<Self>) -> impl Future<Output = Result<burn_backend::TensorData, ExecutionError>> + Send {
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
        alloc_tensor(shape, float_dtype_to_burn(dtype), device).expect("burn-cann float_empty failed")
    }

    float_bin!(float_add, add, 1.0);
    float_bin!(float_sub, sub, 1.0);
    float_bin!(float_mul, mul);
    float_bin!(float_div, div);

    fn float_add_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        float_add_sub_scalar(lhs, rhs, false).expect("burn-cann float_add_scalar failed")
    }
    fn float_sub_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        float_add_sub_scalar(lhs, rhs, true).expect("burn-cann float_sub_scalar failed")
    }
    fn float_mul_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        float_mul_div_scalar(lhs, rhs, false).expect("burn-cann float_mul_scalar failed")
    }
    fn float_div_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        float_mul_div_scalar(lhs, rhs, true).expect("burn-cann float_div_scalar failed")
    }
    fn float_remainder(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        float_remainder_impl(lhs, rhs)
    }
    fn float_remainder_scalar(lhs: FloatTensor<Self>, rhs: Scalar) -> FloatTensor<Self> {
        let rhs_t = full_tensor(Shape::from([1usize]), lhs.dtype, rhs, &lhs.device)
            .expect("burn-cann float_remainder_scalar failed");
        float_remainder_impl(lhs, rhs_t)
    }
    fn float_matmul(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        matmul_float(lhs, rhs).expect("burn-cann float_matmul failed")
    }
    fn float_cross(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        float_cross_impl(lhs, rhs, dim)
    }

    float_unary!(float_neg, neg);
    float_unary!(float_recip, reciprocal);
    float_unary!(float_exp, exp);
    float_unary!(float_log, log);
    float_unary!(float_sqrt, sqrt);
    float_unary!(float_abs, abs);
    float_unary!(float_cos, cos);
    float_unary!(float_sin, sin);
    float_unary!(float_tanh, tanh);
    // Verified on Ascend 910B4: `aclnnRound` uses round-half-to-even, matching Burn's contract.
    float_unary!(float_round, round);
    float_unary!(float_floor, floor);
    float_unary!(float_ceil, ceil);
    float_unary!(float_erf, erf);

    float_unary_host!(float_acos, f64::acos);
    float_unary_host!(float_acosh, f64::acosh);
    float_unary_host!(float_asin, f64::asin);
    float_unary_host!(float_asinh, f64::asinh);
    float_unary_host!(float_atan, f64::atan);
    float_unary_host!(float_atanh, f64::atanh);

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
    fn float_gather(dim: usize, tensor: FloatTensor<Self>, indices: IntTensor<Self>) -> FloatTensor<Self> {
        gather_tensor(dim, tensor, indices).expect("burn-cann float_gather failed")
    }
    fn float_scatter(dim: usize, tensor: FloatTensor<Self>, indices: IntTensor<Self>, value: FloatTensor<Self>, update: IndexingUpdateOp) -> FloatTensor<Self> {
        scatter_tensor(dim, tensor, indices, value, update).expect("burn-cann float_scatter failed")
    }
    fn float_select(tensor: FloatTensor<Self>, dim: usize, indices: IntTensor<Self>) -> FloatTensor<Self> {
        select_tensor(tensor, dim, indices).expect("burn-cann float_select failed")
    }
    fn float_select_assign(tensor: FloatTensor<Self>, dim: usize, indices: IntTensor<Self>, value: FloatTensor<Self>, update: IndexingUpdateOp) -> FloatTensor<Self> {
        select_assign_tensor(tensor, dim, indices, value, update).expect("burn-cann float_select_assign failed")
    }
    fn float_slice(tensor: FloatTensor<Self>, slices: &[Slice]) -> FloatTensor<Self> {
        slice_tensor(tensor, slices).expect("burn-cann float_slice failed")
    }
    fn float_slice_assign(tensor: FloatTensor<Self>, slices: &[Slice], value: FloatTensor<Self>) -> FloatTensor<Self> {
        slice_assign_tensor(tensor, slices, value).expect("burn-cann float_slice_assign failed")
    }
    fn float_mask_where(tensor: FloatTensor<Self>, mask: BoolTensor<Self>, value: FloatTensor<Self>) -> FloatTensor<Self> {
        mask_where_op(tensor, mask, value).expect("burn-cann float_mask_where failed")
    }
    fn float_mask_fill(tensor: FloatTensor<Self>, mask: BoolTensor<Self>, value: Scalar) -> FloatTensor<Self> {
        mask_fill_op(tensor, mask, value).expect("burn-cann float_mask_fill failed")
    }

    float_cmp!(float_equal, eq_tensor);
    float_cmp!(float_not_equal, ne_tensor);
    float_cmp!(float_greater, gt_tensor);
    float_cmp!(float_greater_equal, ge_tensor);
    float_cmp!(float_lower, lt_tensor);
    float_cmp!(float_lower_equal, le_tensor);
    float_cmp_elem!(float_equal_elem, eq_tensor);
    float_cmp_elem!(float_not_equal_elem, ne_tensor);
    float_cmp_elem!(float_greater_elem, gt_tensor);
    float_cmp_elem!(float_greater_equal_elem, ge_tensor);
    float_cmp_elem!(float_lower_elem, lt_tensor);
    float_cmp_elem!(float_lower_equal_elem, le_tensor);

    fn float_sum(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        reduce_sum_all(tensor).expect("burn-cann float_sum failed")
    }
    fn float_sum_dim(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        reduce_sum_dim(tensor, dim).expect("burn-cann float_sum_dim failed")
    }
    fn float_mean_dim(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        let len = tensor.shape[dim] as f64;
        Self::float_div_scalar(reduce_sum_dim(tensor, dim).expect("burn-cann float_mean_dim failed"), Scalar::Float(len))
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
    fn float_log1p(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::float_log(Self::float_add_scalar(tensor, Scalar::Float(1.0)))
    }
    fn float_powf(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_binary_host(lhs, rhs, f64::powf).expect("burn-cann float_powf failed")
    }
    fn float_powf_scalar_impl(tensor: FloatTensor<Self>, value: Scalar) -> FloatTensor<Self> {
        float_powf_scalar(tensor, value)
    }
    fn float_tan(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::float_div(Self::float_sin(tensor.clone()), Self::float_cos(tensor))
    }
    fn float_cosh(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        float_hyperbolic(tensor, true)
    }
    fn float_sinh(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        float_hyperbolic(tensor, false)
    }
    fn float_atan2(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::float_binary_host(lhs, rhs, f64::atan2).expect("burn-cann float_atan2 failed")
    }
    fn float_trunc(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        let abs_floor = Self::float_floor(Self::float_abs(tensor.clone()));
        Self::float_mul(Self::float_sign(tensor), abs_floor)
    }
    fn float_argmax(tensor: FloatTensor<Self>, dim: usize, out_dtype: IntDType) -> IntTensor<Self> {
        reduce_argext(tensor, dim, out_dtype, true).expect("burn-cann float_argmax failed")
    }
    fn float_argmin(tensor: FloatTensor<Self>, dim: usize, out_dtype: IntDType) -> IntTensor<Self> {
        reduce_argext(tensor, dim, out_dtype, false).expect("burn-cann float_argmin failed")
    }
    fn float_max(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        float_extremum_all(tensor, true)
    }
    fn float_min(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        float_extremum_all(tensor, false)
    }
    fn float_max_dim(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        float_ext_dim_indices(tensor, dim, IntDType::I64, true).0
    }
    fn float_max_dim_with_indices(tensor: FloatTensor<Self>, dim: usize, indices_dtype: IntDType) -> (FloatTensor<Self>, IntTensor<Self>) {
        float_ext_dim_indices(tensor, dim, indices_dtype, true)
    }
    fn float_min_dim(tensor: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        float_ext_dim_indices(tensor, dim, IntDType::I64, false).0
    }
    fn float_min_dim_with_indices(tensor: FloatTensor<Self>, dim: usize, indices_dtype: IntDType) -> (FloatTensor<Self>, IntTensor<Self>) {
        float_ext_dim_indices(tensor, dim, indices_dtype, false)
    }
    fn float_expand(tensor: FloatTensor<Self>, shape: Shape) -> FloatTensor<Self> {
        expand_tensor(tensor, shape).expect("burn-cann float_expand failed")
    }
    fn float_unfold(tensor: FloatTensor<Self>, dim: usize, size: usize, step: usize) -> FloatTensor<Self> {
        ops_host::unfold_host(tensor, dim, size, step).expect("burn-cann float_unfold failed")
    }
    fn float_clamp_min(tensor: FloatTensor<Self>, min: Scalar) -> FloatTensor<Self> {
        float_clamp_bound(tensor, min, true)
    }
    fn float_clamp_max(tensor: FloatTensor<Self>, max: Scalar) -> FloatTensor<Self> {
        float_clamp_bound(tensor, max, false)
    }
}
