//! `BackendTypes`, `Backend`, `ModuleOps`, `ActivationOps`, `QTensorOps`, `TransactionOps`,
//! and `DistributedOps` implementations for [`CannBackend`].

mod kernels;

use burn_backend::distributed::DistributedOps;
use burn_backend::ops::attention::attention_fallback;
use burn_backend::ops::{
    ActivationOps, AttentionModuleOptions, ConvOptions, ConvTransposeOptions, DeformConv2dBackward,
    DeformConvOptions, InterpolateOptions, MaxPool2dBackward, MaxPool2dWithIndices, ModuleOps,
    QTensorOps, TransactionOps,
};
use burn_backend::quantization::{QuantScheme, QuantizationParametersPrimitive};
use burn_backend::tensor::{BoolTensor, Device, FloatTensor, IntTensor, QuantizedTensor};
use burn_backend::{
    Backend, BackendTypes, DType, DTypeUsageSet, ExecutionError, FloatDType, GraphUnsupported,
    IntDType, Shape, TensorData,
};

use self::kernels::{
    avg_pool2d_impl, conv2d_impl, conv_transpose2d_impl, interpolate_impl,
    max_pool2d_backward_impl, max_pool2d_with_indices_impl,
};
use crate::device::{
    cann_device_count, cann_dtype_usage, cann_err_to_exec, get_context_if_initialized,
    get_or_init_context, CannDevice,
};
use crate::ops_helpers::unary_op;
use crate::ops_host;
use crate::tensor::{permute_tensor, reshape_tensor, swap_dims_tensor, CannQTensor, CannTensor};
use crate::CannBackend;

impl BackendTypes for CannBackend {
    type Device = CannDevice;
    type FloatTensorPrimitive = CannTensor;
    type IntTensorPrimitive = CannTensor;
    type BoolTensorPrimitive = CannTensor;
    type QuantizedTensorPrimitive = CannQTensor;
    type GraphPrimitive = GraphUnsupported;
}

impl Backend for CannBackend {
    fn name(device: &Self::Device) -> String {
        format!("cann:{}", device.index)
    }

    fn seed(device: &Self::Device, seed: u64) {
        if let Ok(ctx) = get_or_init_context(device.index) {
            ctx.set_seed(seed);
        }
    }

    fn sync(device: &Self::Device) -> Result<(), ExecutionError> {
        if let Some(ctx) = get_context_if_initialized(device.index) {
            ctx.sync_and_reclaim().map_err(cann_err_to_exec)?;
        }
        Ok(())
    }

    fn flush(device: &Self::Device) -> Result<(), ExecutionError> {
        Self::sync(device)
    }

    fn memory_cleanup(device: &Self::Device) {
        if let Some(ctx) = get_context_if_initialized(device.index) {
            let _ = ctx.sync_and_reclaim();
        }
    }

    fn dtype_usage(_device: &Self::Device, dtype: DType) -> DTypeUsageSet {
        cann_dtype_usage(dtype)
    }

    fn device_count(_type_id: u16) -> usize {
        cann_device_count()
    }
}

impl ActivationOps<Self> for CannBackend {
    fn relu(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.relu(x, o, ws, st))
            .expect("burn-cann relu failed")
    }

    fn sigmoid(tensor: FloatTensor<Self>) -> FloatTensor<Self> {
        unary_op(tensor, |ops, x, o, ws, st| ops.sigmoid(x, o, ws, st))
            .expect("burn-cann sigmoid failed")
    }
    // `gelu` intentionally uses Burn's default exact `erf` path (via native `aclnnErf`),
    // because `aclnnGelu` on Ascend 910B4 computes the `tanh` approximation.
    // `softmax` and `log_softmax` intentionally keep Burn's default decompositions for
    // exact autodiff gradient alignment with `burn-ndarray`.
}

impl ModuleOps<Self> for CannBackend {
    fn conv2d(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: Option<FloatTensor<Self>>, options: ConvOptions<2>) -> FloatTensor<Self> {
        conv2d_impl(x, weight, bias, options)
    }

    fn deform_conv2d(_x: FloatTensor<Self>, _offset: FloatTensor<Self>, _weight: FloatTensor<Self>, _mask: Option<FloatTensor<Self>>, _bias: Option<FloatTensor<Self>>, _options: DeformConvOptions<2>) -> FloatTensor<Self> {
        unimplemented!("deform_conv2d is not supported on burn-cann (missing ACLNN binding)")
    }

    fn deform_conv2d_backward(_x: FloatTensor<Self>, _offset: FloatTensor<Self>, _weight: FloatTensor<Self>, _mask: Option<FloatTensor<Self>>, _bias: Option<FloatTensor<Self>>, _output_grad: FloatTensor<Self>, _options: DeformConvOptions<2>) -> DeformConv2dBackward<Self> {
        unimplemented!("deform_conv2d_backward is not supported on burn-cann (missing ACLNN binding)")
    }

    fn conv3d(_x: FloatTensor<Self>, _weight: FloatTensor<Self>, _bias: Option<FloatTensor<Self>>, _options: ConvOptions<3>) -> FloatTensor<Self> {
        unimplemented!("conv3d is not supported in burn-cann phase 1")
    }

    fn conv_transpose2d(x: FloatTensor<Self>, weight: FloatTensor<Self>, bias: Option<FloatTensor<Self>>, options: ConvTransposeOptions<2>) -> FloatTensor<Self> {
        conv_transpose2d_impl(x, weight, bias, options)
    }

    fn conv_transpose3d(_x: FloatTensor<Self>, _weight: FloatTensor<Self>, _bias: Option<FloatTensor<Self>>, _options: ConvTransposeOptions<3>) -> FloatTensor<Self> {
        unimplemented!("conv_transpose3d is not supported in burn-cann phase 1")
    }

    fn avg_pool2d(x: FloatTensor<Self>, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], count_include_pad: bool, ceil_mode: bool) -> FloatTensor<Self> {
        avg_pool2d_impl(x, kernel_size, stride, padding, count_include_pad, ceil_mode)
    }

    fn avg_pool2d_backward(x: FloatTensor<Self>, grad: FloatTensor<Self>, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], count_include_pad: bool, _ceil_mode: bool) -> FloatTensor<Self> {
        ops_host::avg_pool2d_backward_host(x, grad, kernel_size, stride, padding, count_include_pad)
            .expect("burn-cann avg_pool2d_backward failed")
    }

    fn adaptive_avg_pool2d(x: FloatTensor<Self>, output_size: [usize; 2]) -> FloatTensor<Self> {
        ops_host::adaptive_avg_pool2d_host(x, output_size).expect("burn-cann adaptive_avg_pool2d failed")
    }

    fn adaptive_avg_pool2d_backward(x: FloatTensor<Self>, grad: FloatTensor<Self>) -> FloatTensor<Self> {
        ops_host::adaptive_avg_pool2d_backward_host(x, grad).expect("burn-cann adaptive_avg_pool2d_backward failed")
    }

    fn adaptive_avg_pool3d(_x: FloatTensor<Self>, _output_size: [usize; 3]) -> FloatTensor<Self> {
        unimplemented!("adaptive_avg_pool3d is not supported in burn-cann phase 1")
    }

    fn adaptive_avg_pool3d_backward(_x: FloatTensor<Self>, _grad: FloatTensor<Self>) -> FloatTensor<Self> {
        unimplemented!("adaptive_avg_pool3d_backward is not supported in burn-cann phase 1")
    }

    fn max_pool2d(x: FloatTensor<Self>, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], dilation: [usize; 2], ceil_mode: bool) -> FloatTensor<Self> {
        Self::max_pool2d_with_indices(x, kernel_size, stride, padding, dilation, ceil_mode, IntDType::I32).output
    }

    fn max_pool2d_with_indices(x: FloatTensor<Self>, kernel_size: [usize; 2], stride: [usize; 2], padding: [usize; 2], dilation: [usize; 2], ceil_mode: bool, indices_dtype: IntDType) -> MaxPool2dWithIndices<Self> {
        max_pool2d_with_indices_impl(x, kernel_size, stride, padding, dilation, ceil_mode, indices_dtype)
    }

    fn max_pool2d_with_indices_backward(x: FloatTensor<Self>, _kernel_size: [usize; 2], _stride: [usize; 2], _padding: [usize; 2], _dilation: [usize; 2], _ceil_mode: bool, output_grad: FloatTensor<Self>, indices: IntTensor<Self>) -> MaxPool2dBackward<Self> {
        max_pool2d_backward_impl(x, output_grad, indices)
    }

    fn interpolate(x: FloatTensor<Self>, output_size: [usize; 2], options: InterpolateOptions) -> FloatTensor<Self> {
        interpolate_impl(x, output_size, options)
    }

    fn interpolate_backward(x: FloatTensor<Self>, grad: FloatTensor<Self>, output_size: [usize; 2], options: InterpolateOptions) -> FloatTensor<Self> {
        ops_host::interpolate_backward_host(x, grad, output_size, options)
            .expect("burn-cann interpolate_backward failed")
    }

    fn attention(query: FloatTensor<Self>, key: FloatTensor<Self>, value: FloatTensor<Self>, mask: Option<BoolTensor<Self>>, attn_bias: Option<FloatTensor<Self>>, options: AttentionModuleOptions) -> FloatTensor<Self> {
        attention_fallback::<Self>(query, key, value, mask, attn_bias, options)
    }
}

impl QTensorOps<Self> for CannBackend {
    fn q_from_data(_data: TensorData, _device: &Device<Self>) -> QuantizedTensor<Self> {
        unimplemented!("quantized tensors are not enabled on burn-cann phase 1")
    }

    fn quantize(_tensor: FloatTensor<Self>, scheme: &QuantScheme, _qparams: QuantizationParametersPrimitive<Self>) -> QuantizedTensor<Self> {
        unimplemented!("quantize({scheme:?}) is not enabled on burn-cann phase 1")
    }

    fn dequantize(tensor: QuantizedTensor<Self>, _dtype: FloatDType) -> FloatTensor<Self> {
        unimplemented!("dequantize({:?}) is not enabled on burn-cann phase 1", tensor.scheme)
    }

    fn q_to_device(tensor: QuantizedTensor<Self>, device: &Device<Self>) -> QuantizedTensor<Self> {
        let codes = if tensor.codes.device == *device {
            tensor.codes
        } else {
            unimplemented!("cross-device q_to_device is not enabled on burn-cann phase 1")
        };
        CannQTensor { codes, ..tensor }
    }

    fn q_reshape(tensor: QuantizedTensor<Self>, shape: Shape) -> QuantizedTensor<Self> {
        let codes = reshape_tensor(tensor.codes, shape).expect("burn-cann q_reshape failed");
        CannQTensor { codes, ..tensor }
    }

    async fn q_into_data(_tensor: QuantizedTensor<Self>) -> Result<TensorData, ExecutionError> {
        Err(ExecutionError::generic("quantized tensors are not enabled on burn-cann phase 1"))
    }

    fn q_swap_dims(tensor: QuantizedTensor<Self>, dim1: usize, dim2: usize) -> QuantizedTensor<Self> {
        let codes = swap_dims_tensor(tensor.codes, dim1, dim2).expect("burn-cann q_swap_dims failed");
        CannQTensor { codes, ..tensor }
    }

    fn q_permute(tensor: QuantizedTensor<Self>, axes: &[usize]) -> QuantizedTensor<Self> {
        let codes = permute_tensor(tensor.codes, axes).expect("burn-cann q_permute failed");
        CannQTensor { codes, ..tensor }
    }

    fn q_flip(tensor: QuantizedTensor<Self>, axes: &[usize]) -> QuantizedTensor<Self> {
        let codes = ops_host::flip_host(tensor.codes, axes).expect("burn-cann q_flip failed");
        CannQTensor { codes, ..tensor }
    }
}

impl TransactionOps<Self> for CannBackend {}

impl DistributedOps<Self> for CannBackend {}
