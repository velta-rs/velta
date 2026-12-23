//! Convolution, pooling, and interpolation dispatch helpers for [`CannBackend`].

use burn_backend::ops::conv::{
    calculate_conv_output_shape, calculate_conv_transpose_output_shape,
    calculate_pool_output_shape, pad_asymmetric_conv_input,
};
use burn_backend::ops::{
    ConvOptions, ConvTransposeOptions, InterpolateMode, InterpolateOptions, MaxPool2dBackward,
    MaxPool2dWithIndices,
};
use burn_backend::tensor::{FloatTensor, IndexingUpdateOp, IntTensor};
use burn_backend::{DType, IntDType, Scalar, Shape};

use crate::device::get_or_init_context;
use crate::ops_helpers::scatter_tensor;
use crate::tensor::{
    alloc_tensor, cast_tensor, ensure_contiguous, full_tensor, int_dtype_to_burn, reshape_tensor,
    CannTensor,
};
use crate::CannBackend;

pub(crate) fn conv2d_impl(
    x: FloatTensor<CannBackend>,
    weight: FloatTensor<CannBackend>,
    bias: Option<FloatTensor<CannBackend>>,
    options: ConvOptions<2>,
) -> FloatTensor<CannBackend> {
    let (x, options) = pad_asymmetric_conv_input::<CannBackend, 2>(x, options);
    let pad = options.symmetric_padding();
    let out_shape = calculate_conv_output_shape(
        &x.shape,
        &weight.shape,
        &options.stride,
        &options.padding,
        &options.dilation,
    )
    .expect("burn-cann conv2d shape");
    let out = alloc_tensor(out_shape, x.dtype, &x.device).expect("burn-cann conv2d alloc");
    if out.is_empty() {
        return out;
    }
    let x_c = ensure_contiguous(&x).expect("burn-cann conv2d x");
    let w_c = ensure_contiguous(&weight).expect("burn-cann conv2d weight");
    let b_c = bias.map(|b| ensure_contiguous(&b).expect("burn-cann conv2d bias"));
    let stride = [options.stride[0] as i64, options.stride[1] as i64];
    let padding = [pad[0] as i64, pad[1] as i64];
    let dilation = [options.dilation[0] as i64, options.dilation[1] as i64];
    let out_pad = [0i64, 0i64];
    let ctx = get_or_init_context(x_c.device.index).expect("burn-cann context");
    ctx.with_workspace(|rt, ws| {
        let b_view = b_c.as_ref().map(CannTensor::to_view).transpose()?;
        rt.ops().convolution(
            &x_c.to_view()?,
            &w_c.to_view()?,
            b_view.as_ref(),
            &stride,
            &padding,
            &dilation,
            false,
            &out_pad,
            options.groups as i64,
            &out.to_view()?,
            0,
            ws,
            rt.default_stream(),
        )
    })
    .expect("burn-cann conv2d failed");
    out
}

pub(crate) fn conv_transpose2d_impl(
    x: FloatTensor<CannBackend>,
    weight: FloatTensor<CannBackend>,
    bias: Option<FloatTensor<CannBackend>>,
    options: ConvTransposeOptions<2>,
) -> FloatTensor<CannBackend> {
    let out_shape = calculate_conv_transpose_output_shape(
        &x.shape,
        &weight.shape,
        &options.stride,
        &options.padding,
        &options.padding_out,
        &options.dilation,
        options.groups,
    )
    .expect("burn-cann conv_transpose2d shape");
    let out =
        alloc_tensor(out_shape, x.dtype, &x.device).expect("burn-cann conv_transpose2d alloc");
    if out.is_empty() {
        return out;
    }
    let x_c = ensure_contiguous(&x).expect("burn-cann conv_transpose2d x");
    let w_c = ensure_contiguous(&weight).expect("burn-cann conv_transpose2d weight");
    let b_c = bias.map(|b| ensure_contiguous(&b).expect("burn-cann conv_transpose2d bias"));
    let stride = [options.stride[0] as i64, options.stride[1] as i64];
    let padding = [options.padding[0] as i64, options.padding[1] as i64];
    let dilation = [options.dilation[0] as i64, options.dilation[1] as i64];
    let out_pad = [options.padding_out[0] as i64, options.padding_out[1] as i64];
    let ctx = get_or_init_context(x_c.device.index).expect("burn-cann context");
    ctx.with_workspace(|rt, ws| {
        let b_view = b_c.as_ref().map(CannTensor::to_view).transpose()?;
        rt.ops().convolution(
            &x_c.to_view()?,
            &w_c.to_view()?,
            b_view.as_ref(),
            &stride,
            &padding,
            &dilation,
            true,
            &out_pad,
            options.groups as i64,
            &out.to_view()?,
            0,
            ws,
            rt.default_stream(),
        )
    })
    .expect("burn-cann conv_transpose2d failed");
    out
}

pub(crate) fn avg_pool2d_impl(
    x: FloatTensor<CannBackend>,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    count_include_pad: bool,
    ceil_mode: bool,
) -> FloatTensor<CannBackend> {
    let out_shape = calculate_pool_output_shape(
        &x.shape,
        &kernel_size,
        &stride,
        &padding,
        &[1, 1],
        ceil_mode,
    )
    .expect("burn-cann avg_pool2d shape");
    let out = alloc_tensor(out_shape, x.dtype, &x.device).expect("burn-cann avg_pool2d alloc");
    if out.is_empty() {
        return out;
    }
    let x_c = ensure_contiguous(&x).expect("burn-cann avg_pool2d x");
    let k = [kernel_size[0] as i64, kernel_size[1] as i64];
    let s = [stride[0] as i64, stride[1] as i64];
    let p = [padding[0] as i64, padding[1] as i64];
    let ctx = get_or_init_context(x_c.device.index).expect("burn-cann context");
    ctx.with_workspace(|rt, ws| {
        rt.ops().avg_pool2d(
            &x_c.to_view()?,
            &k,
            &s,
            &p,
            ceil_mode,
            count_include_pad,
            0,
            0,
            &out.to_view()?,
            ws,
            rt.default_stream(),
        )
    })
    .expect("burn-cann avg_pool2d failed");
    out
}

pub(crate) fn max_pool2d_with_indices_impl(
    x: FloatTensor<CannBackend>,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    ceil_mode: bool,
    indices_dtype: IntDType,
) -> MaxPool2dWithIndices<CannBackend> {
    let out_shape = calculate_pool_output_shape(
        &x.shape,
        &kernel_size,
        &stride,
        &padding,
        &dilation,
        ceil_mode,
    )
    .expect("burn-cann max_pool2d shape");
    let output =
        alloc_tensor(out_shape.clone(), x.dtype, &x.device).expect("burn-cann max_pool2d out");
    let indices_i32 = alloc_tensor(out_shape.clone(), DType::I32, &x.device)
        .expect("burn-cann max_pool2d indices");
    if output.is_empty() {
        let indices = alloc_tensor(out_shape, int_dtype_to_burn(indices_dtype), &x.device)
            .expect("burn-cann max_pool2d empty indices");
        return MaxPool2dWithIndices::new(output, indices);
    }
    let x_c = ensure_contiguous(&x).expect("burn-cann max_pool2d x");
    let k = [kernel_size[0] as i64, kernel_size[1] as i64];
    let s = [stride[0] as i64, stride[1] as i64];
    let p = [padding[0] as i64, padding[1] as i64];
    let d = [dilation[0] as i64, dilation[1] as i64];
    let ctx = get_or_init_context(x_c.device.index).expect("burn-cann context");
    ctx.with_workspace(|rt, ws| {
        rt.ops().max_pool2d_with_indices(
            &x_c.to_view()?,
            &k,
            &s,
            &p,
            &d,
            ceil_mode,
            &output.to_view()?,
            &indices_i32.to_view()?,
            ws,
            rt.default_stream(),
        )
    })
    .expect("burn-cann max_pool2d_with_indices failed");
    let indices = cast_tensor(&indices_i32, int_dtype_to_burn(indices_dtype))
        .expect("burn-cann max_pool2d indices cast");
    MaxPool2dWithIndices::new(output, indices)
}

pub(crate) fn max_pool2d_backward_impl(
    x: FloatTensor<CannBackend>,
    output_grad: FloatTensor<CannBackend>,
    indices: IntTensor<CannBackend>,
) -> MaxPool2dBackward<CannBackend> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [_, _, h_out, w_out] = output_grad.shape.dims::<4>();
    let zeros = full_tensor(
        Shape::from([n, c, h_in * w_in]),
        x.dtype,
        Scalar::Float(0.0),
        &x.device,
    )
    .expect("burn-cann max_pool2d_backward zeros");
    let flat_grad = reshape_tensor(output_grad, Shape::from([n, c, h_out * w_out]))
        .expect("burn-cann max_pool2d_backward flat grad");
    let flat_idx = reshape_tensor(indices, Shape::from([n, c, h_out * w_out]))
        .expect("burn-cann max_pool2d_backward flat idx");
    let acc = scatter_tensor(2, zeros, flat_idx, flat_grad, IndexingUpdateOp::Add)
        .expect("burn-cann max_pool2d_backward scatter_add");
    let x_grad = reshape_tensor(acc, Shape::from([n, c, h_in, w_in]))
        .expect("burn-cann max_pool2d_backward reshape");
    MaxPool2dBackward::new(x_grad)
}

pub(crate) fn interpolate_impl(
    x: FloatTensor<CannBackend>,
    output_size: [usize; 2],
    options: InterpolateOptions,
) -> FloatTensor<CannBackend> {
    let [n, c, _, _] = x.shape.dims::<4>();
    let out_shape = Shape::from([n, c, output_size[0], output_size[1]]);
    let out = alloc_tensor(out_shape, x.dtype, &x.device).expect("burn-cann interpolate alloc");
    if out.is_empty() {
        return out;
    }
    let x_c = ensure_contiguous(&x).expect("burn-cann interpolate x");
    let osz = [output_size[0] as i64, output_size[1] as i64];
    let ctx = get_or_init_context(x_c.device.index).expect("burn-cann context");
    match options.mode {
        InterpolateMode::Nearest => {
            ctx.with_workspace(|rt, ws| {
                rt.ops().upsample_nearest_2d(
                    &x_c.to_view()?,
                    &osz,
                    &out.to_view()?,
                    ws,
                    rt.default_stream(),
                )
            })
            .expect("burn-cann upsample_nearest_2d failed");
        }
        InterpolateMode::Bilinear => {
            ctx.with_workspace(|rt, ws| {
                rt.ops().upsample_bilinear_2d(
                    &x_c.to_view()?,
                    &osz,
                    options.align_corners,
                    0.0,
                    0.0,
                    &out.to_view()?,
                    ws,
                    rt.default_stream(),
                )
            })
            .expect("burn-cann upsample_bilinear_2d failed");
        }
        other => {
            unimplemented!("interpolate mode {other:?} is not supported in burn-cann phase 1");
        }
    }
    out
}
