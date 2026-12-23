//! Helper implementations for non-trivial `FloatTensorOps` methods on [`CannBackend`].

use burn_backend::ops::{FloatTensorOps, IntTensorOps};
use burn_backend::tensor::{FloatTensor, IntTensor};
use burn_backend::{IntDType, Scalar, Shape};

use crate::ops_helpers::{binary_op, reduce_ext_dim_with_indices, unary_op};
use crate::tensor::{alloc_tensor, ensure_contiguous, full_tensor, scalar_to_cann};
use crate::CannBackend;

pub(crate) fn float_remainder_impl(
    lhs: FloatTensor<CannBackend>,
    rhs: FloatTensor<CannBackend>,
) -> FloatTensor<CannBackend> {
    let q = CannBackend::float_floor(CannBackend::float_div(lhs.clone(), rhs.clone()));
    CannBackend::float_sub(lhs, CannBackend::float_mul(rhs, q))
}

pub(crate) fn float_cross_impl(
    lhs: FloatTensor<CannBackend>,
    rhs: FloatTensor<CannBackend>,
    dim: usize,
) -> FloatTensor<CannBackend> {
    let make_idx = |i: i64, dev: &burn_backend::tensor::Device<CannBackend>| {
        CannBackend::int_from_data(burn_backend::TensorData::from([i]), dev)
    };
    let i0 = make_idx(0, &lhs.device);
    let i1 = make_idx(1, &lhs.device);
    let i2 = make_idx(2, &lhs.device);
    let a0 = CannBackend::float_select(lhs.clone(), dim, i0.clone());
    let a1 = CannBackend::float_select(lhs.clone(), dim, i1.clone());
    let a2 = CannBackend::float_select(lhs, dim, i2.clone());
    let b0 = CannBackend::float_select(rhs.clone(), dim, i0);
    let b1 = CannBackend::float_select(rhs.clone(), dim, i1);
    let b2 = CannBackend::float_select(rhs, dim, i2);
    let c0 = CannBackend::float_sub(
        CannBackend::float_mul(a1.clone(), b2.clone()),
        CannBackend::float_mul(a2.clone(), b1.clone()),
    );
    let c1 = CannBackend::float_sub(
        CannBackend::float_mul(a2, b0.clone()),
        CannBackend::float_mul(a0.clone(), b2),
    );
    let c2 = CannBackend::float_sub(
        CannBackend::float_mul(a0, b1),
        CannBackend::float_mul(a1, b0),
    );
    CannBackend::float_cat(vec![c0, c1, c2], dim)
}

pub(crate) fn float_hyperbolic(
    tensor: FloatTensor<CannBackend>,
    is_cosh: bool,
) -> FloatTensor<CannBackend> {
    let neg = CannBackend::float_neg(tensor.clone());
    let pos_e = CannBackend::float_exp(tensor);
    let neg_e = CannBackend::float_exp(neg);
    let combined = if is_cosh {
        CannBackend::float_add(pos_e, neg_e)
    } else {
        CannBackend::float_sub(pos_e, neg_e)
    };
    CannBackend::float_mul_scalar(combined, Scalar::Float(0.5))
}

pub(crate) fn float_extremum_all(
    tensor: FloatTensor<CannBackend>,
    is_max: bool,
) -> FloatTensor<CannBackend> {
    let out = alloc_tensor(Shape::from([1usize]), tensor.dtype, &tensor.device)
        .expect("burn-cann float_extremum_all alloc failed");
    if tensor.is_empty() {
        return out;
    }
    let ctx = tensor.context().expect("burn-cann context");
    let src = ensure_contiguous(&tensor).expect("burn-cann contiguous");
    ctx.with_workspace(|rt, ws| {
        if is_max {
            rt.ops()
                .max_all(&src.to_view()?, &out.to_view()?, ws, rt.default_stream())
        } else {
            rt.ops()
                .min_all(&src.to_view()?, &out.to_view()?, ws, rt.default_stream())
        }
    })
    .expect("burn-cann float_extremum_all failed");
    out
}

pub(crate) fn float_clamp_bound(
    tensor: FloatTensor<CannBackend>,
    bound_val: Scalar,
    is_min: bool,
) -> FloatTensor<CannBackend> {
    let dtype = tensor.dtype;
    let bound = full_tensor(Shape::from([1usize]), dtype, bound_val, &tensor.device)
        .expect("burn-cann float_clamp failed");
    binary_op(tensor, bound, dtype, |ops, a, b, o, ws, st| {
        if is_min {
            ops.maximum(a, b, o, ws, st)
        } else {
            ops.minimum(a, b, o, ws, st)
        }
    })
    .expect("burn-cann float_clamp failed")
}

pub(crate) fn float_powf_scalar(
    tensor: FloatTensor<CannBackend>,
    value: Scalar,
) -> FloatTensor<CannBackend> {
    let dtype = tensor.dtype;
    let exp = scalar_to_cann(value, dtype).expect("burn-cann scalar conversion failed");
    unary_op(tensor, |ops, x, o, ws, st| {
        ops.pow_tensor_scalar(x, exp, o, ws, st)
    })
    .expect("burn-cann float_powf_scalar_impl failed")
}

pub(crate) fn float_ext_dim_indices(
    tensor: FloatTensor<CannBackend>,
    dim: usize,
    indices_dtype: IntDType,
    is_max: bool,
) -> (FloatTensor<CannBackend>, IntTensor<CannBackend>) {
    reduce_ext_dim_with_indices(tensor, dim, indices_dtype, is_max)
        .expect("burn-cann float_ext_dim_with_indices failed")
}
