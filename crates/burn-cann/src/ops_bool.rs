//! `BoolTensorOps` implementation for [`CannBackend`].

use std::future::Future;

use burn_backend::ops::BoolTensorOps;
use burn_backend::tensor::{BoolTensor, Device, FloatTensor, IntTensor};
use burn_backend::{BoolDType, ExecutionError, FloatDType, IntDType, Scalar, Shape, Slice};

use crate::device::cann_err_to_exec;
use crate::ops_helpers::{
    binary_op, bool_const_tensor, check_bool_dtype, expand_tensor, gather_tensor, mask_fill_op,
    mask_where_op, select_tensor, slice_assign_tensor, slice_tensor,
};
use crate::ops_host;
use crate::tensor::{
    alloc_tensor, cast_tensor, float_dtype_to_burn, full_tensor, int_dtype_to_burn,
    permute_tensor, reshape_tensor, swap_dims_tensor, tensor_from_data, tensor_into_data,
    to_device,
};
use crate::CannBackend;

impl BoolTensorOps<Self> for CannBackend {
    fn bool_empty(shape: Shape, device: &Device<Self>, dtype: BoolDType) -> BoolTensor<Self> {
        let bdtype = check_bool_dtype(dtype).expect("burn-cann bool_empty dtype");
        alloc_tensor(shape, bdtype, device).expect("burn-cann bool_empty failed")
    }

    fn bool_zeros(shape: Shape, device: &Device<Self>, dtype: BoolDType) -> BoolTensor<Self> {
        bool_const_tensor(shape, device, dtype, false).expect("burn-cann bool_zeros failed")
    }

    fn bool_ones(shape: Shape, device: &Device<Self>, dtype: BoolDType) -> BoolTensor<Self> {
        bool_const_tensor(shape, device, dtype, true).expect("burn-cann bool_ones failed")
    }

    fn bool_into_data(
        tensor: BoolTensor<Self>,
    ) -> impl Future<Output = Result<burn_backend::TensorData, ExecutionError>> + Send {
        let res = tensor_into_data(tensor).map_err(cann_err_to_exec);
        async move { res }
    }

    fn bool_from_data(data: burn_backend::TensorData, device: &Device<Self>) -> BoolTensor<Self> {
        let _ = check_bool_dtype(BoolDType::from(data.dtype())).expect("burn-cann bool dtype");
        tensor_from_data(data, device)
    }

    fn bool_into_int(tensor: BoolTensor<Self>, out_dtype: IntDType) -> IntTensor<Self> {
        cast_tensor(&tensor, int_dtype_to_burn(out_dtype)).expect("burn-cann bool_into_int failed")
    }

    fn bool_into_float(tensor: BoolTensor<Self>, out_dtype: FloatDType) -> FloatTensor<Self> {
        cast_tensor(&tensor, float_dtype_to_burn(out_dtype))
            .expect("burn-cann bool_into_float failed")
    }

    fn bool_to_device(tensor: BoolTensor<Self>, device: &Device<Self>) -> BoolTensor<Self> {
        to_device(tensor, device)
    }

    fn bool_reshape(tensor: BoolTensor<Self>, shape: Shape) -> BoolTensor<Self> {
        reshape_tensor(tensor, shape).expect("burn-cann bool_reshape failed")
    }

    fn bool_slice(tensor: BoolTensor<Self>, slices: &[Slice]) -> BoolTensor<Self> {
        slice_tensor(tensor, slices).expect("burn-cann bool_slice failed")
    }

    fn bool_slice_assign(
        tensor: BoolTensor<Self>,
        slices: &[Slice],
        value: BoolTensor<Self>,
    ) -> BoolTensor<Self> {
        slice_assign_tensor(tensor, slices, value).expect("burn-cann bool_slice_assign failed")
    }

    fn bool_mask_where(
        tensor: BoolTensor<Self>,
        mask: BoolTensor<Self>,
        value: BoolTensor<Self>,
    ) -> BoolTensor<Self> {
        mask_where_op(tensor, mask, value).expect("burn-cann bool_mask_where failed")
    }

    fn bool_mask_fill(
        tensor: BoolTensor<Self>,
        mask: BoolTensor<Self>,
        value: Scalar,
    ) -> BoolTensor<Self> {
        mask_fill_op(tensor, mask, value).expect("burn-cann bool_mask_fill failed")
    }

    fn bool_gather(
        dim: usize,
        tensor: BoolTensor<Self>,
        indices: IntTensor<Self>,
    ) -> BoolTensor<Self> {
        gather_tensor(dim, tensor, indices).expect("burn-cann bool_gather failed")
    }

    fn bool_scatter_or(
        dim: usize,
        tensor: BoolTensor<Self>,
        indices: IntTensor<Self>,
        value: BoolTensor<Self>,
    ) -> BoolTensor<Self> {
        ops_host::bool_scatter_or_host(dim, tensor, indices, value)
            .expect("burn-cann bool_scatter_or failed")
    }

    fn bool_select(
        tensor: BoolTensor<Self>,
        dim: usize,
        indices: IntTensor<Self>,
    ) -> BoolTensor<Self> {
        select_tensor(tensor, dim, indices).expect("burn-cann bool_select failed")
    }

    fn bool_select_or(
        tensor: BoolTensor<Self>,
        dim: usize,
        indices: IntTensor<Self>,
        value: BoolTensor<Self>,
    ) -> BoolTensor<Self> {
        ops_host::bool_select_or_host(tensor, dim, indices, value)
            .expect("burn-cann bool_select_or failed")
    }

    fn bool_equal(lhs: BoolTensor<Self>, rhs: BoolTensor<Self>) -> BoolTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.eq_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann bool_equal failed")
    }

    fn bool_not_equal(lhs: BoolTensor<Self>, rhs: BoolTensor<Self>) -> BoolTensor<Self> {
        let dtype = lhs.dtype;
        binary_op(lhs, rhs, dtype, |ops, a, b, o, ws, st| {
            ops.ne_tensor(a, b, o, ws, st)
        })
        .expect("burn-cann bool_not_equal failed")
    }

    fn bool_equal_elem(lhs: BoolTensor<Self>, rhs: Scalar) -> BoolTensor<Self> {
        let dtype = lhs.dtype;
        let rhs_t = full_tensor(Shape::from([1usize]), dtype, rhs, &lhs.device)
            .expect("burn-cann bool_equal_elem failed");
        Self::bool_equal(lhs, rhs_t)
    }

    fn bool_not(tensor: BoolTensor<Self>) -> BoolTensor<Self> {
        let f_t = full_tensor(
            Shape::from([1usize]),
            tensor.dtype,
            Scalar::Bool(false),
            &tensor.device,
        )
        .expect("burn-cann bool_not failed");
        let t_t = full_tensor(
            Shape::from([1usize]),
            tensor.dtype,
            Scalar::Bool(true),
            &tensor.device,
        )
        .expect("burn-cann bool_not failed");
        mask_where_op(t_t, tensor, f_t).expect("burn-cann bool_not failed")
    }

    fn bool_and(lhs: BoolTensor<Self>, rhs: BoolTensor<Self>) -> BoolTensor<Self> {
        let f_t = full_tensor(
            Shape::from([1usize]),
            lhs.dtype,
            Scalar::Bool(false),
            &lhs.device,
        )
        .expect("burn-cann bool_and failed");
        mask_where_op(f_t, lhs, rhs).expect("burn-cann bool_and failed")
    }

    fn bool_or(lhs: BoolTensor<Self>, rhs: BoolTensor<Self>) -> BoolTensor<Self> {
        let t_t = full_tensor(
            Shape::from([1usize]),
            lhs.dtype,
            Scalar::Bool(true),
            &lhs.device,
        )
        .expect("burn-cann bool_or failed");
        mask_where_op(rhs, lhs, t_t).expect("burn-cann bool_or failed")
    }

    fn bool_swap_dims(tensor: BoolTensor<Self>, dim1: usize, dim2: usize) -> BoolTensor<Self> {
        swap_dims_tensor(tensor, dim1, dim2).expect("burn-cann bool_swap_dims failed")
    }

    fn bool_permute(tensor: BoolTensor<Self>, axes: &[usize]) -> BoolTensor<Self> {
        permute_tensor(tensor, axes).expect("burn-cann bool_permute failed")
    }

    fn bool_flip(tensor: BoolTensor<Self>, axes: &[usize]) -> BoolTensor<Self> {
        ops_host::flip_host(tensor, axes).expect("burn-cann bool_flip failed")
    }

    fn bool_expand(tensor: BoolTensor<Self>, shape: Shape) -> BoolTensor<Self> {
        expand_tensor(tensor, shape).expect("burn-cann bool_expand failed")
    }

    fn bool_unfold(
        tensor: BoolTensor<Self>,
        dim: usize,
        size: usize,
        step: usize,
    ) -> BoolTensor<Self> {
        ops_host::unfold_host(tensor, dim, size, step).expect("burn-cann bool_unfold failed")
    }
}
