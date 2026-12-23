//! Host fallbacks for elementwise math, integer arithmetic, cumulative reductions, and RNG.

use burn_backend::{DType, Distribution, IntDType, Shape};
use velta_cann::{CannError, CannResult};

use super::{
    broadcast_strides_for, coords_to_flat, flat_to_coords, read_f64_vec, read_i64_vec,
    write_f64_vec, write_i64_vec, CumOp, IntBinOp,
};
use crate::device::{get_or_init_context, CannDevice};
use crate::tensor::{
    alloc_tensor, broadcast_shape, contiguous_strides, int_dtype_to_burn, CannTensor,
};

/// Host fallback for unary float ops missing native ACLNN bindings (inverse trig/hyperbolic).
pub fn float_unary_host(tensor: CannTensor, f: impl Fn(f64) -> f64) -> CannResult<CannTensor> {
    if tensor.is_empty() {
        return Ok(tensor);
    }
    let vals: Vec<f64> = read_f64_vec(&tensor)?.into_iter().map(f).collect();
    write_f64_vec(vals, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for binary float ops requiring full IEEE-754 edge semantics (`powf`, `atan2`).
pub fn float_binary_host(
    lhs: CannTensor,
    rhs: CannTensor,
    f: impl Fn(f64, f64) -> f64,
) -> CannResult<CannTensor> {
    let out_shape = broadcast_shape(&lhs.shape, &rhs.shape)?;
    let total = out_shape.num_elements();
    if total == 0 {
        return alloc_tensor(out_shape, lhs.dtype, &lhs.device);
    }
    let a = read_f64_vec(&lhs)?;
    let b = read_f64_vec(&rhs)?;
    let od = out_shape.to_vec();
    let sa = broadcast_strides_for(lhs.shape.as_slice(), &od);
    let sb = broadcast_strides_for(rhs.shape.as_slice(), &od);
    let mut coords = vec![0usize; od.len()];
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        flat_to_coords(i, &od, &mut coords);
        out.push(f(
            a[coords_to_flat(&coords, &sa)],
            b[coords_to_flat(&coords, &sb)],
        ));
    }
    write_f64_vec(out, out_shape, lhs.dtype, &lhs.device)
}

/// Host fallback for exact integer division, floor modulo, and bitwise ops.
pub fn int_binary_host(lhs: CannTensor, rhs: CannTensor, op: IntBinOp) -> CannResult<CannTensor> {
    let out_shape = broadcast_shape(&lhs.shape, &rhs.shape)?;
    let total = out_shape.num_elements();
    if total == 0 {
        return alloc_tensor(out_shape, lhs.dtype, &lhs.device);
    }
    let a = read_i64_vec(&lhs)?;
    let b = read_i64_vec(&rhs)?;
    let od = out_shape.to_vec();
    let sa = broadcast_strides_for(lhs.shape.as_slice(), &od);
    let sb = broadcast_strides_for(rhs.shape.as_slice(), &od);
    let mut coords = vec![0usize; od.len()];
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        flat_to_coords(i, &od, &mut coords);
        let x = a[coords_to_flat(&coords, &sa)];
        let y = b[coords_to_flat(&coords, &sb)];
        let v = match op {
            IntBinOp::Div => x.wrapping_div(y),
            IntBinOp::Rem => {
                if y == -1 {
                    0
                } else {
                    let r = x % y;
                    if r != 0 && (r < 0) != (y < 0) {
                        r + y
                    } else {
                        r
                    }
                }
            }
            IntBinOp::BitAnd => x & y,
            IntBinOp::BitOr => x | y,
            IntBinOp::BitXor => x ^ y,
            IntBinOp::Shl => x.wrapping_shl(y as u32),
            IntBinOp::Shr => x.wrapping_shr(y as u32),
        };
        out.push(v);
    }
    write_i64_vec(out, out_shape, lhs.dtype, &lhs.device)
}

/// Host fallback for `bitwise_not`.
pub fn int_not_host(tensor: CannTensor) -> CannResult<CannTensor> {
    if tensor.is_empty() {
        return Ok(tensor);
    }
    let vals: Vec<i64> = read_i64_vec(&tensor)?.into_iter().map(|x| !x).collect();
    write_i64_vec(vals, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for `int_matmul`.
pub fn int_matmul_host(lhs: CannTensor, rhs: CannTensor) -> CannResult<CannTensor> {
    let out_shape = burn_backend::calculate_matmul_output(&lhs.shape, &rhs.shape)
        .map_err(|e| CannError::InvalidShape(format!("{e:?}")))?;
    let total = out_shape.num_elements();
    if total == 0 {
        return alloc_tensor(out_shape, lhs.dtype, &lhs.device);
    }
    let a = read_i64_vec(&lhs)?;
    let b = read_i64_vec(&rhs)?;
    let lr = lhs.shape.num_dims();
    let rr = rhs.shape.num_dims();
    let or = out_shape.num_dims();
    let m = lhs.shape[lr - 2];
    let k = lhs.shape[lr - 1];
    let n = rhs.shape[rr - 1];
    let batch_out = &out_shape.as_slice()[..or - 2];
    let sa = broadcast_strides_for(&lhs.shape.as_slice()[..lr - 2], batch_out);
    let sb = broadcast_strides_for(&rhs.shape.as_slice()[..rr - 2], batch_out);
    let mut b_coords = vec![0usize; batch_out.len()];
    let mut out = vec![0i64; total];
    let batches: usize = batch_out.iter().product::<usize>().max(1);
    for bi in 0..batches {
        if !batch_out.is_empty() {
            flat_to_coords(bi, batch_out, &mut b_coords);
        }
        let ab = coords_to_flat(&b_coords, &sa) * m * k;
        let bb = coords_to_flat(&b_coords, &sb) * k * n;
        let ob = bi * m * n;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0i64;
                for p in 0..k {
                    acc = acc.wrapping_add(a[ab + i * k + p].wrapping_mul(b[bb + p * n + j]));
                }
                out[ob + i * n + j] = acc;
            }
        }
    }
    write_i64_vec(out, out_shape, lhs.dtype, &lhs.device)
}

/// Host fallback for `int_prod` and `int_prod_dim`.
pub fn int_prod_host(tensor: CannTensor, dim: Option<usize>) -> CannResult<CannTensor> {
    let vals = read_i64_vec(&tensor)?;
    match dim {
        None => {
            let p = vals.into_iter().fold(1i64, i64::wrapping_mul);
            write_i64_vec(vec![p], Shape::from([1usize]), tensor.dtype, &tensor.device)
        }
        Some(d) => {
            let mut out_dims = tensor.shape.to_vec();
            let dim_len = out_dims[d];
            out_dims[d] = 1;
            let out_shape = Shape::from(out_dims.clone());
            let total = out_shape.num_elements();
            let in_s = contiguous_strides(&tensor.shape);
            let mut coords = vec![0usize; out_dims.len()];
            let mut out = Vec::with_capacity(total);
            for i in 0..total {
                flat_to_coords(i, &out_dims, &mut coords);
                let mut p = 1i64;
                for j in 0..dim_len {
                    coords[d] = j;
                    p = p.wrapping_mul(vals[coords_to_flat(&coords, &in_s)]);
                }
                out.push(p);
            }
            write_i64_vec(out, out_shape, tensor.dtype, &tensor.device)
        }
    }
}

/// Host fallback for cumulative float ops (`cumsum`, `cumprod`, `cummin`, `cummax`).
pub fn cum_float_host(tensor: CannTensor, dim: usize, op: CumOp) -> CannResult<CannTensor> {
    if tensor.is_empty() {
        return Ok(tensor);
    }
    let mut vals = read_f64_vec(&tensor)?;
    let dims = tensor.shape.to_vec();
    let outer: usize = dims[..dim].iter().product();
    let axis = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    for o in 0..outer {
        for inn in 0..inner {
            let base = o * axis * inner + inn;
            let mut acc = vals[base];
            for k in 1..axis {
                let idx = base + k * inner;
                acc = match op {
                    CumOp::Sum => acc + vals[idx],
                    CumOp::Prod => acc * vals[idx],
                    CumOp::Min => acc.min(vals[idx]),
                    CumOp::Max => acc.max(vals[idx]),
                };
                vals[idx] = acc;
            }
        }
    }
    write_f64_vec(vals, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for cumulative int ops.
pub fn cum_int_host(tensor: CannTensor, dim: usize, op: CumOp) -> CannResult<CannTensor> {
    if tensor.is_empty() {
        return Ok(tensor);
    }
    let mut vals = read_i64_vec(&tensor)?;
    let dims = tensor.shape.to_vec();
    let outer: usize = dims[..dim].iter().product();
    let axis = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product();
    for o in 0..outer {
        for inn in 0..inner {
            let base = o * axis * inner + inn;
            let mut acc = vals[base];
            for k in 1..axis {
                let idx = base + k * inner;
                acc = match op {
                    CumOp::Sum => acc.wrapping_add(vals[idx]),
                    CumOp::Prod => acc.wrapping_mul(vals[idx]),
                    CumOp::Min => acc.min(vals[idx]),
                    CumOp::Max => acc.max(vals[idx]),
                };
                vals[idx] = acc;
            }
        }
    }
    write_i64_vec(vals, tensor.shape, tensor.dtype, &tensor.device)
}

/// Host fallback for float Bernoulli random sampling using deterministic `RngState`.
pub fn bernoulli_float_host(
    shape: Shape,
    prob: f64,
    device: &CannDevice,
    dtype: DType,
) -> CannResult<CannTensor> {
    let ctx = get_or_init_context(device.index)?;
    let n = shape.num_elements();
    let mut rng = ctx.rng_state.lock().expect("rng lock");
    let vals: Vec<f64> = (0..n)
        .map(|_| if rng.next_f64() < prob { 1.0 } else { 0.0 })
        .collect();
    drop(rng);
    write_f64_vec(vals, shape, dtype, device)
}

/// Host fallback for integer random sampling using deterministic `RngState`.
pub fn int_random_host(
    shape: Shape,
    distribution: Distribution,
    device: &CannDevice,
    dtype: IntDType,
) -> CannResult<CannTensor> {
    let target = int_dtype_to_burn(dtype);
    let n = shape.num_elements();
    if n == 0 {
        return alloc_tensor(shape, target, device);
    }
    let ctx = get_or_init_context(device.index)?;
    let mut rng = ctx.rng_state.lock().expect("rng lock");
    let vals: Vec<i64> = (0..n)
        .map(|_| match distribution {
            Distribution::Default => (rng.next_u64() % 256) as i64,
            Distribution::Uniform(low, high) => (low + rng.next_f64() * (high - low)) as i64,
            Distribution::Bernoulli(p) => i64::from(rng.next_f64() < p),
            Distribution::Normal(mean, std) => {
                let u1 = rng.next_f64().max(1e-12);
                let u2 = rng.next_f64();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                (mean + std * z) as i64
            }
        })
        .collect();
    drop(rng);
    write_i64_vec(vals, shape, target, device)
}
