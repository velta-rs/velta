//! Host fallbacks for scatter/select-assign reductions, pooling, and interpolation backward.

use burn_backend::ops::{InterpolateMode, InterpolateOptions};
use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::Shape;
use velta_cann::{CannError, CannResult};

use super::{
    coords_to_flat, flat_to_coords, read_bool_vec, read_f64_vec, read_i64_vec, write_bool_vec,
    write_f64_vec,
};
use crate::tensor::{contiguous_strides, CannTensor};

/// Host fallback for `scatter` (`Min`/`Max` or bool OR).
pub fn scatter_host(
    dim: usize,
    tensor: CannTensor,
    indices: CannTensor,
    value: CannTensor,
    update: IndexingUpdateOp,
) -> CannResult<CannTensor> {
    let mut dst = read_f64_vec(&tensor)?;
    let idx = read_i64_vec(&indices)?;
    let val = read_f64_vec(&value)?;
    let dst_dims = tensor.shape.to_vec();
    let idx_dims = indices.shape.to_vec();
    let dst_s = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; dst_dims.len()];
    for i in 0..idx.len() {
        flat_to_coords(i, &idx_dims, &mut coords);
        coords[dim] = idx[i] as usize;
        let off = coords_to_flat(&coords, &dst_s);
        dst[off] = match update {
            IndexingUpdateOp::Assign => val[i],
            IndexingUpdateOp::Add => dst[off] + val[i],
            IndexingUpdateOp::Mul => dst[off] * val[i],
            IndexingUpdateOp::Min => dst[off].min(val[i]),
            IndexingUpdateOp::Max => dst[off].max(val[i]),
        };
    }
    write_f64_vec(dst, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `select_assign` (`Assign`/`Mul`/`Min`/`Max`).
pub fn select_assign_host(
    tensor: CannTensor,
    dim: usize,
    indices: CannTensor,
    value: CannTensor,
    update: IndexingUpdateOp,
) -> CannResult<CannTensor> {
    let mut dst = read_f64_vec(&tensor)?;
    let idx = read_i64_vec(&indices)?;
    let val = read_f64_vec(&value)?;
    let val_dims = value.shape.to_vec();
    let dst_s = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; val_dims.len()];
    for (i, &v) in val.iter().enumerate() {
        flat_to_coords(i, &val_dims, &mut coords);
        let mapped = idx[coords[dim]] as usize;
        coords[dim] = mapped;
        let off = coords_to_flat(&coords, &dst_s);
        dst[off] = match update {
            IndexingUpdateOp::Assign => v,
            IndexingUpdateOp::Add => dst[off] + v,
            IndexingUpdateOp::Mul => dst[off] * v,
            IndexingUpdateOp::Min => dst[off].min(v),
            IndexingUpdateOp::Max => dst[off].max(v),
        };
    }
    write_f64_vec(dst, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `bool_scatter_or`.
pub fn bool_scatter_or_host(
    dim: usize,
    tensor: CannTensor,
    indices: CannTensor,
    value: CannTensor,
) -> CannResult<CannTensor> {
    let mut dst = read_bool_vec(&tensor)?;
    let idx = read_i64_vec(&indices)?;
    let val = read_bool_vec(&value)?;
    let idx_dims = indices.shape.to_vec();
    let dst_s = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; idx_dims.len()];
    for i in 0..idx.len() {
        flat_to_coords(i, &idx_dims, &mut coords);
        coords[dim] = idx[i] as usize;
        dst[coords_to_flat(&coords, &dst_s)] |= val[i];
    }
    write_bool_vec(dst, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `bool_select_or`.
pub fn bool_select_or_host(
    tensor: CannTensor,
    dim: usize,
    indices: CannTensor,
    value: CannTensor,
) -> CannResult<CannTensor> {
    let mut dst = read_bool_vec(&tensor)?;
    let idx = read_i64_vec(&indices)?;
    let val = read_bool_vec(&value)?;
    let val_dims = value.shape.to_vec();
    let dst_s = contiguous_strides(&tensor.shape);
    let mut coords = vec![0usize; val_dims.len()];
    for (i, &v) in val.iter().enumerate() {
        flat_to_coords(i, &val_dims, &mut coords);
        coords[dim] = idx[coords[dim]] as usize;
        dst[coords_to_flat(&coords, &dst_s)] |= v;
    }
    write_bool_vec(dst, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `avg_pool2d_backward`.
pub fn avg_pool2d_backward_host(
    x: CannTensor,
    grad: CannTensor,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    count_include_pad: bool,
) -> CannResult<CannTensor> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [_, _, h_out, w_out] = grad.shape.dims::<4>();
    let g = read_f64_vec(&grad)?;
    let mut out = vec![0.0f64; n * c * h_in * w_in];
    for bi in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let hs = oh as isize * stride[0] as isize - padding[0] as isize;
                    let ws = ow as isize * stride[1] as isize - padding[1] as isize;
                    let he = (hs + kernel_size[0] as isize).min(h_in as isize);
                    let we = (ws + kernel_size[1] as isize).min(w_in as isize);
                    let h0 = hs.max(0) as usize;
                    let w0 = ws.max(0) as usize;
                    let h1 = he.max(0) as usize;
                    let w1 = we.max(0) as usize;
                    let denom = if count_include_pad {
                        (kernel_size[0] * kernel_size[1]) as f64
                    } else {
                        ((h1 - h0) * (w1 - w0)).max(1) as f64
                    };
                    let val = g[((bi * c + ci) * h_out + oh) * w_out + ow] / denom;
                    for ih in h0..h1 {
                        for iw in w0..w1 {
                            out[((bi * c + ci) * h_in + ih) * w_in + iw] += val;
                        }
                    }
                }
            }
        }
    }
    write_f64_vec(out, x.shape, x.dtype, &x.device)
}

/// Host fallback for `adaptive_avg_pool2d`.
pub fn adaptive_avg_pool2d_host(x: CannTensor, output_size: [usize; 2]) -> CannResult<CannTensor> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [h_out, w_out] = output_size;
    let src = read_f64_vec(&x)?;
    let mut out = vec![0.0f64; n * c * h_out * w_out];
    for bi in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                let h0 = (oh * h_in) / h_out;
                let h1 = ((oh + 1) * h_in).div_ceil(h_out);
                for ow in 0..w_out {
                    let w0 = (ow * w_in) / w_out;
                    let w1 = ((ow + 1) * w_in).div_ceil(w_out);
                    let mut sum = 0.0f64;
                    let cnt = ((h1 - h0) * (w1 - w0)).max(1) as f64;
                    for ih in h0..h1 {
                        for iw in w0..w1 {
                            sum += src[((bi * c + ci) * h_in + ih) * w_in + iw];
                        }
                    }
                    out[((bi * c + ci) * h_out + oh) * w_out + ow] = sum / cnt;
                }
            }
        }
    }
    write_f64_vec(out, Shape::from([n, c, h_out, w_out]), x.dtype, &x.device)
}

/// Host fallback for `adaptive_avg_pool2d_backward`.
pub fn adaptive_avg_pool2d_backward_host(
    x: CannTensor,
    grad: CannTensor,
) -> CannResult<CannTensor> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [_, _, h_out, w_out] = grad.shape.dims::<4>();
    let g = read_f64_vec(&grad)?;
    let mut out = vec![0.0f64; n * c * h_in * w_in];
    for bi in 0..n {
        for ci in 0..c {
            for oh in 0..h_out {
                let h0 = (oh * h_in) / h_out;
                let h1 = ((oh + 1) * h_in).div_ceil(h_out);
                for ow in 0..w_out {
                    let w0 = (ow * w_in) / w_out;
                    let w1 = ((ow + 1) * w_in).div_ceil(w_out);
                    let cnt = ((h1 - h0) * (w1 - w0)).max(1) as f64;
                    let val = g[((bi * c + ci) * h_out + oh) * w_out + ow] / cnt;
                    for ih in h0..h1 {
                        for iw in w0..w1 {
                            out[((bi * c + ci) * h_in + ih) * w_in + iw] += val;
                        }
                    }
                }
            }
        }
    }
    write_f64_vec(out, x.shape, x.dtype, &x.device)
}

/// Host fallback for `interpolate_backward` (`Nearest` / `Bilinear`).
pub fn interpolate_backward_host(
    x: CannTensor,
    grad: CannTensor,
    output_size: [usize; 2],
    options: InterpolateOptions,
) -> CannResult<CannTensor> {
    let [n, c, h_in, w_in] = x.shape.dims::<4>();
    let [h_out, w_out] = output_size;
    let g = read_f64_vec(&grad)?;
    let mut out = vec![0.0f64; n * c * h_in * w_in];
    match options.mode {
        InterpolateMode::Nearest => {
            for bi in 0..n {
                for ci in 0..c {
                    for oh in 0..h_out {
                        let ih = ((oh * h_in) / h_out).min(h_in - 1);
                        for ow in 0..w_out {
                            let iw = ((ow * w_in) / w_out).min(w_in - 1);
                            out[((bi * c + ci) * h_in + ih) * w_in + iw] +=
                                g[((bi * c + ci) * h_out + oh) * w_out + ow];
                        }
                    }
                }
            }
        }
        InterpolateMode::Bilinear => {
            let map_coord = |o: usize, len_in: usize, len_out: usize| -> f64 {
                if options.align_corners {
                    if len_out <= 1 {
                        0.0
                    } else {
                        o as f64 * (len_in - 1) as f64 / (len_out - 1) as f64
                    }
                } else {
                    ((o as f64 + 0.5) * len_in as f64 / len_out as f64 - 0.5)
                        .clamp(0.0, (len_in - 1) as f64)
                }
            };
            for bi in 0..n {
                for ci in 0..c {
                    for oh in 0..h_out {
                        let hy = map_coord(oh, h_in, h_out);
                        let h0 = hy.floor() as usize;
                        let h1 = (h0 + 1).min(h_in - 1);
                        let wy = hy - h0 as f64;
                        for ow in 0..w_out {
                            let wx_c = map_coord(ow, w_in, w_out);
                            let w0 = wx_c.floor() as usize;
                            let w1 = (w0 + 1).min(w_in - 1);
                            let wx = wx_c - w0 as f64;
                            let gv = g[((bi * c + ci) * h_out + oh) * w_out + ow];
                            let base = (bi * c + ci) * h_in;
                            out[(base + h0) * w_in + w0] += gv * (1.0 - wy) * (1.0 - wx);
                            out[(base + h0) * w_in + w1] += gv * (1.0 - wy) * wx;
                            out[(base + h1) * w_in + w0] += gv * wy * (1.0 - wx);
                            out[(base + h1) * w_in + w1] += gv * wy * wx;
                        }
                    }
                }
            }
        }
        other => {
            return Err(CannError::InvalidArgument(format!(
                "interpolate_backward mode {other:?} is not yet supported on burn-cann"
            )));
        }
    }
    write_f64_vec(out, x.shape, x.dtype, &x.device)
}
