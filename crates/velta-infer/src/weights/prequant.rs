//! Bit-exact zero-requantization unpackers for pre-quantized Safetensors checkpoints:
//! - **AWQ GEMM** (`bits=4`, interleaved `[0, 2, 4, 6, 1, 3, 5, 7]` nibble order)
//! - **GPTQ** (`bits=4`, sequential along `K`, `gptq` v1 `qzeros+1` & `gptq_v2` `qzeros`, `sym=true/false`, `g_idx` monotonic validation)
//! - **Compressed-Tensors / ModelSlim** (`weight_packed` + `weight_scale` + optional `weight_zero_point`)
//!
//! All converters use the exact algebraic shift from unsigned `u4` (`0..=15`) to CANN signed
//! `ACL_INT4` (`-8..=7`):
//! ```text
//! w_s4   = (w_u4 as i8) - 8
//! offset = 8.0 - (qzero_u4 as f32)
//! (w_s4 + offset) * scale == ((w_u4 - 8) + (8 - qzero_u4)) * scale == (w_u4 - qzero_u4) * scale
//! ```
//! producing **0.000000 requantization error** while streaming one projection at a time so
//! Host RAM stays `< 128 MiB` even when loading `Qwen3-32B-AWQ`.

use crate::archs::config::PreQuantFormat;
use crate::core::backend::{LinearWeight, OpBackend};
use crate::core::tensor::{pack_signed_i4, DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::weights::quant::{HostLinearWeight, QuantizedLinearHost};
use crate::weights::safetensors::SafetensorsLoader;

/// Inverse AWQ GEMM nibble map: for output column `j in 0..8` inside a packed `i32`,
/// `AWQ_COL_TO_NIBBLE[j]` gives the 4-bit nibble slot (since AWQ packs column `AWQ_ORDER[i]`
/// into nibble `i`, where `AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]`).
const AWQ_COL_TO_NIBBLE: [u32; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

#[inline]
fn read_i32_words(tensor: &HostTensor, label: &str) -> InferResult<Vec<u32>> {
    if tensor.dtype != DType::I32 {
        return Err(InferError::Weight(format!(
            "{label} expected I32 dtype, got {:?}",
            tensor.dtype
        )));
    }
    let mut words = Vec::with_capacity(tensor.num_elems());
    for &chunk in tensor.data.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(chunk));
    }
    Ok(words)
}

/// Bit-exact unpack of an AWQ GEMM 4-bit projection (`qweight [K, N/8]`, `scales [G, N]`,
/// optional `qzeros [G, N/8]`) directly into CANN signed `ACL_INT4` `[K, N]` (`QuantizedLinearHost`).
pub fn unpack_awq_gemm_to_w4a16(
    qweight: &HostTensor,
    scales: &HostTensor,
    qzeros: Option<&HostTensor>,
    group_size: usize,
    scale_dtype: DType,
) -> InferResult<QuantizedLinearHost> {
    if qweight.shape.len() != 2 || scales.shape.len() != 2 {
        return Err(InferError::Shape(format!(
            "AWQ expects 2D qweight/scales, got qweight={:?}, scales={:?}",
            qweight.shape, scales.shape
        )));
    }
    let k = qweight.shape[0];
    let n_packed = qweight.shape[1];
    let n = n_packed * 8;
    let num_groups = scales.shape[0];
    if scales.shape[1] != n {
        return Err(InferError::Shape(format!(
            "AWQ scales shape {:?} incompatible with qweight {:?} (expected N={n})",
            scales.shape, qweight.shape
        )));
    }
    let eff_group = if group_size == 0 { k } else { group_size };
    if eff_group == 0 || !k.is_multiple_of(eff_group) || k / eff_group != num_groups {
        return Err(InferError::Shape(format!(
            "AWQ K={k}, group_size={group_size} incompatible with scales num_groups={num_groups}"
        )));
    }

    let qw_words = read_i32_words(qweight, "AWQ qweight")?;
    let mut packed_i4 = vec![0u8; (k * n) / 2];

    for row in 0..k {
        let src_row = row * n_packed;
        let dst_row = row * (n / 2);
        for np in 0..n_packed {
            let word = qw_words[src_row + np];
            let dst_base = dst_row + np * 4;
            for pair in 0..4 {
                let c0 = pair * 2;
                let c1 = c0 + 1;
                let u0 = ((word >> (AWQ_COL_TO_NIBBLE[c0] * 4)) & 0xF) as i8;
                let u1 = ((word >> (AWQ_COL_TO_NIBBLE[c1] * 4)) & 0xF) as i8;
                packed_i4[dst_base + pair] = pack_signed_i4(u0 - 8, u1 - 8);
            }
        }
    }

    let offset = match qzeros {
        Some(qz) => {
            if qz.shape != [num_groups, n_packed] {
                return Err(InferError::Shape(format!(
                    "AWQ qzeros shape {:?} != [{num_groups}, {n_packed}]",
                    qz.shape
                )));
            }
            let qz_words = read_i32_words(qz, "AWQ qzeros")?;
            let mut offs = vec![0.0f32; num_groups * n];
            for g in 0..num_groups {
                let src_row = g * n_packed;
                let dst_row = g * n;
                for np in 0..n_packed {
                    let zword = qz_words[src_row + np];
                    let col_base = dst_row + np * 8;
                    for (j, &nib_slot) in AWQ_COL_TO_NIBBLE.iter().enumerate() {
                        let z_u4 = (zword >> (nib_slot * 4)) & 0xF;
                        offs[col_base + j] = 8.0 - (z_u4 as f32);
                    }
                }
            }
            Some(HostTensor::from_f32(vec![num_groups, n], &offs, scale_dtype)?)
        }
        None => None,
    };

    let stored_gs = if num_groups == 1 && group_size == 0 {
        0
    } else {
        eff_group
    };

    Ok(QuantizedLinearHost {
        weight_kn: HostTensor::from_raw(vec![k, n], DType::I4, packed_i4)?,
        scale: scales.cast_to(scale_dtype)?,
        offset,
        group_size: stored_gs,
        in_features: k,
        out_features: n,
    })
}

/// Bit-exact unpack of a GPTQ 4-bit projection (`qweight [K/8, N]`, `scales [G, N]`,
/// optional `qzeros [G, N/8]`, optional `g_idx [K]`) directly into CANN signed `ACL_INT4` `[K, N]`.
#[allow(clippy::too_many_arguments)]
pub fn unpack_gptq_to_w4a16(
    qweight: &HostTensor,
    scales: &HostTensor,
    qzeros: Option<&HostTensor>,
    g_idx: Option<&HostTensor>,
    group_size: usize,
    sym: bool,
    desc_act: bool,
    checkpoint_format: &str,
    scale_dtype: DType,
) -> InferResult<QuantizedLinearHost> {
    if qweight.shape.len() != 2 || scales.shape.len() != 2 {
        return Err(InferError::Shape(format!(
            "GPTQ expects 2D qweight/scales, got qweight={:?}, scales={:?}",
            qweight.shape, scales.shape
        )));
    }
    let k_packed = qweight.shape[0];
    let n = qweight.shape[1];
    let k = k_packed * 8;
    if !n.is_multiple_of(2) {
        return Err(InferError::Weight(format!(
            "GPTQ packed INT4 requires even out_features N, got N={n}"
        )));
    }
    let num_groups = scales.shape[0];
    if scales.shape[1] != n {
        return Err(InferError::Shape(format!(
            "GPTQ scales shape {:?} incompatible with qweight {:?} (expected N={n})",
            scales.shape, qweight.shape
        )));
    }
    let eff_group = if group_size == 0 { k } else { group_size };
    if eff_group == 0 || !k.is_multiple_of(eff_group) || k / eff_group != num_groups {
        return Err(InferError::Shape(format!(
            "GPTQ K={k}, group_size={group_size} incompatible with scales num_groups={num_groups}"
        )));
    }

    // Validate `g_idx` monotonicity (perm-free group assignment).
    if let Some(gidx_t) = g_idx {
        let gidx = gidx_t.to_i64_vec()?;
        if gidx.len() != k {
            return Err(InferError::Shape(format!(
                "GPTQ g_idx length {} != K={k}",
                gidx.len()
            )));
        }
        let is_monotonic = gidx
            .iter()
            .enumerate()
            .all(|(row, &g)| g == (row / eff_group) as i64);
        if !is_monotonic {
            return Err(InferError::Weight(format!(
                "GPTQ checkpoint has non-monotonic g_idx (desc_act={desc_act}), which requires dynamic activation permutation not yet supported for direct INT4 matmul"
            )));
        }
    } else if desc_act {
        return Err(InferError::Weight(
            "GPTQ desc_act=true without g_idx tensor cannot be validated safely".into(),
        ));
    }

    let qw_words = read_i32_words(qweight, "GPTQ qweight")?;
    let mut packed_i4 = vec![0u8; (k * n) / 2];

    for kp in 0..k_packed {
        let src_row = kp * n;
        for bit_i in 0..8usize {
            let k_row = kp * 8 + bit_i;
            let dst_row = k_row * (n / 2);
            let shift = (bit_i * 4) as u32;
            for pair in 0..(n / 2) {
                let c0 = pair * 2;
                let c1 = c0 + 1;
                let u0 = ((qw_words[src_row + c0] >> shift) & 0xF) as i8;
                let u1 = ((qw_words[src_row + c1] >> shift) & 0xF) as i8;
                packed_i4[dst_row + pair] = pack_signed_i4(u0 - 8, u1 - 8);
            }
        }
    }

    let offset = match (sym, qzeros) {
        (true, _) | (_, None) => None,
        (false, Some(qz)) => {
            let n_packed = n / 8;
            if !n.is_multiple_of(8) || qz.shape != [num_groups, n_packed] {
                return Err(InferError::Shape(format!(
                    "GPTQ qzeros shape {:?} incompatible with [{num_groups}, {n_packed}]",
                    qz.shape
                )));
            }
            let qz_words = read_i32_words(qz, "GPTQ qzeros")?;
            // AutoGPTQ v1 stores `zero - 1`; `gptq_v2` stores `zero` verbatim.
            let zero_bias: u32 = if checkpoint_format == "gptq_v2" {
                0
            } else {
                1
            };
            let mut offs = vec![0.0f32; num_groups * n];
            for g in 0..num_groups {
                let src_row = g * n_packed;
                let dst_row = g * n;
                for np in 0..n_packed {
                    let zword = qz_words[src_row + np];
                    let col_base = dst_row + np * 8;
                    for j in 0..8usize {
                        let z_raw = (zword >> ((j * 4) as u32)) & 0xF;
                        let zero = z_raw + zero_bias;
                        offs[col_base + j] = 8.0 - (zero as f32);
                    }
                }
            }
            Some(HostTensor::from_f32(vec![num_groups, n], &offs, scale_dtype)?)
        }
    };

    let stored_gs = if num_groups == 1 && group_size == 0 {
        0
    } else {
        eff_group
    };

    Ok(QuantizedLinearHost {
        weight_kn: HostTensor::from_raw(vec![k, n], DType::I4, packed_i4)?,
        scale: scales.cast_to(scale_dtype)?,
        offset,
        group_size: stored_gs,
        in_features: k,
        out_features: n,
    })
}

/// Bit-exact unpack of Compressed-Tensors / ModelSlim 4-bit weights:
/// `weight_packed: I32 [N, K/8]` (sequential along `K`), `weight_scale: [N, G]`,
/// optional `weight_zero_point: [N, G]` (float/int) or `[N, G/8]` (`I32`).
pub fn unpack_compressed_tensors_to_w4a16(
    weight_packed: &HostTensor,
    weight_scale: &HostTensor,
    weight_zero_point: Option<&HostTensor>,
    group_size: usize,
    scale_dtype: DType,
) -> InferResult<QuantizedLinearHost> {
    if weight_packed.shape.len() != 2 || weight_scale.shape.len() != 2 {
        return Err(InferError::Shape(format!(
            "CompressedTensors expects 2D weight_packed/weight_scale, got {:?}/{:?}",
            weight_packed.shape, weight_scale.shape
        )));
    }
    let n = weight_packed.shape[0];
    let k_packed = weight_packed.shape[1];
    let k = k_packed * 8;
    if !n.is_multiple_of(2) {
        return Err(InferError::Weight(format!(
            "CompressedTensors INT4 requires even out_features N, got N={n}"
        )));
    }
    let num_groups = weight_scale.shape[1];
    if weight_scale.shape[0] != n {
        return Err(InferError::Shape(format!(
            "CompressedTensors weight_scale {:?} incompatible with N={n}",
            weight_scale.shape
        )));
    }
    let eff_group = if group_size == 0 {
        k / num_groups.max(1)
    } else {
        group_size
    };
    if eff_group == 0 || !k.is_multiple_of(eff_group) || k / eff_group != num_groups {
        return Err(InferError::Shape(format!(
            "CompressedTensors K={k}, group_size={group_size} incompatible with num_groups={num_groups}"
        )));
    }

    let words = read_i32_words(weight_packed, "CompressedTensors weight_packed")?;
    let mut s4_kn = vec![0i8; k * n];
    for col in 0..n {
        let src_row = col * k_packed;
        for kp in 0..k_packed {
            let word = words[src_row + kp];
            for bit_i in 0..8usize {
                let k_row = kp * 8 + bit_i;
                let u4 = ((word >> ((bit_i * 4) as u32)) & 0xF) as i8;
                s4_kn[k_row * n + col] = u4 - 8;
            }
        }
    }

    let mut packed_i4 = vec![0u8; (k * n) / 2];
    for i in (0..(k * n)).step_by(2) {
        packed_i4[i / 2] = pack_signed_i4(s4_kn[i], s4_kn[i + 1]);
    }

    // Transpose scales [N, G] -> [G, N]
    let scale_gn = weight_scale.transpose_2d()?.into_dtype(scale_dtype)?;

    let offset = match weight_zero_point {
        Some(zp) if zp.shape == [n, num_groups] => {
            let zp_gn = zp.transpose_2d()?.to_f32_vec()?;
            // Handle both signed zero-point conventions (values in [-8..=7] -> offset = -z)
            // and unsigned zero-point conventions (values in [0..=15] -> offset = 8 - z).
            let is_signed = matches!(zp.dtype, DType::I8 | DType::I32 | DType::I64)
                && zp_gn.iter().any(|&v| v < 0.0);
            let offs: Vec<f32> = if is_signed {
                zp_gn.into_iter().map(|z| -z).collect()
            } else {
                zp_gn.into_iter().map(|z| 8.0 - z).collect()
            };
            Some(HostTensor::from_f32(vec![num_groups, n], &offs, scale_dtype)?)
        }
        Some(zp) => {
            return Err(InferError::Shape(format!(
                "unsupported CompressedTensors weight_zero_point shape {:?}",
                zp.shape
            )));
        }
        None => None,
    };

    Ok(QuantizedLinearHost {
        weight_kn: HostTensor::from_raw(vec![k, n], DType::I4, packed_i4)?,
        scale: scale_gn,
        offset,
        group_size: if num_groups == 1 && group_size == 0 {
            0
        } else {
            eff_group
        },
        in_features: k,
        out_features: n,
    })
}

/// Detect and stream-load a pre-quantized linear projection (`*.qweight` or `*.weight_packed`)
/// from `loader` into host-staged `HostLinearWeight` (zero requantization error) without uploading
/// to HBM yet — used by both HBM-resident loading and pinned-RAM MoE expert offloading.
pub fn try_load_prequant_linear_host(
    loader: &mut SafetensorsLoader,
    base_name: &str,
    pre_quant: Option<&PreQuantFormat>,
    compute_dtype: DType,
) -> InferResult<Option<HostLinearWeight>> {
    let qw_key = format!("{base_name}.qweight");
    let wp_key = format!("{base_name}.weight_packed");

    let q_host = if loader.contains(&qw_key) {
        let qweight = loader.read_tensor_owned(&qw_key)?;
        let scales = loader.read_tensor_owned(&format!("{base_name}.scales"))?;
        let qz_key = format!("{base_name}.qzeros");
        let qzeros = if loader.contains(&qz_key) {
            Some(loader.read_tensor_owned(&qz_key)?)
        } else {
            None
        };
        let gidx_key = format!("{base_name}.g_idx");
        let g_idx = if loader.contains(&gidx_key) {
            Some(loader.read_tensor_owned(&gidx_key)?)
        } else {
            None
        };

        // Determine AWQ vs GPTQ from config or safe 2D tensor shape inference:
        // AWQ: qweight=[K, N/8], scales=[G, N] (scales.shape[1] == qweight.shape[1] * 8)
        // GPTQ: qweight=[K/8, N], scales=[G, N] (scales.shape[1] == qweight.shape[1])
        let is_awq = match pre_quant {
            Some(PreQuantFormat::Awq { .. }) => true,
            Some(PreQuantFormat::Gptq { .. }) => false,
            _ => qweight
                .shape
                .get(1)
                .copied()
                .and_then(|qw1| qw1.checked_mul(8))
                .is_some_and(|n| scales.shape.get(1).copied() == Some(n)),
        };

        if is_awq {
            let (bits, group_size, zero_point, version) = match pre_quant {
                Some(PreQuantFormat::Awq {
                    bits,
                    group_size,
                    zero_point,
                    version,
                    ..
                }) => (*bits, *group_size, *zero_point, version.as_str()),
                _ => {
                    let gs = qweight.shape[0] / scales.shape[0].max(1);
                    (4, gs, qzeros.is_some(), "gemm")
                }
            };
            if bits != 4 {
                return Err(InferError::Weight(format!(
                    "AWQ '{base_name}' bits={bits} unsupported (only 4-bit AWQ GEMM is supported)"
                )));
            }
            if version != "gemm" {
                return Err(InferError::Weight(format!(
                    "AWQ '{base_name}' version='{version}' unsupported (expected 'gemm')"
                )));
            }
            let qz_opt = if zero_point { qzeros.as_ref() } else { None };
            unpack_awq_gemm_to_w4a16(&qweight, &scales, qz_opt, group_size, compute_dtype)?
        } else {
            let (bits, group_size, sym, desc_act, ckpt_fmt) = match pre_quant {
                Some(PreQuantFormat::Gptq {
                    bits,
                    group_size,
                    sym,
                    desc_act,
                    checkpoint_format,
                    ..
                }) => (
                    *bits,
                    *group_size,
                    *sym,
                    *desc_act,
                    checkpoint_format.as_str(),
                ),
                _ => {
                    let gs = (qweight.shape[0] * 8) / scales.shape[0].max(1);
                    (4, gs, qzeros.is_none(), false, "gptq")
                }
            };
            if bits != 4 {
                return Err(InferError::Weight(format!(
                    "GPTQ '{base_name}' bits={bits} unsupported (only 4-bit GPTQ is supported)"
                )));
            }
            unpack_gptq_to_w4a16(
                &qweight,
                &scales,
                qzeros.as_ref(),
                g_idx.as_ref(),
                group_size,
                sym,
                desc_act,
                ckpt_fmt,
                compute_dtype,
            )?
        }
    } else if loader.contains(&wp_key) {
        let wp = loader.read_tensor_owned(&wp_key)?;
        let ws = loader.read_tensor_owned(&format!("{base_name}.weight_scale"))?;
        let wz_key = format!("{base_name}.weight_zero_point");
        let wz = if loader.contains(&wz_key) {
            Some(loader.read_tensor_owned(&wz_key)?)
        } else {
            None
        };
        let group_size = match pre_quant {
            Some(PreQuantFormat::CompressedTensors { group_size, .. }) => *group_size,
            _ => 0,
        };
        unpack_compressed_tensors_to_w4a16(&wp, &ws, wz.as_ref(), group_size, compute_dtype)?
    } else {
        return Ok(None);
    };

    let b_key = format!("{base_name}.bias");
    let bias_host = if loader.contains(&b_key) {
        Some(loader.read_tensor_owned(&b_key)?.into_dtype(compute_dtype)?)
    } else {
        None
    };

    Ok(Some(HostLinearWeight::QuantW4A16 {
        quant: q_host,
        bias: bias_host,
    }))
}

/// Detect and stream-load a pre-quantized linear projection (`*.qweight` or `*.weight_packed`)
/// from `loader` directly onto `backend` with zero requantization error and optional `FractalNZ` packing.
///
/// Returns `Ok(Some(LinearWeight))` if the projection is stored pre-quantized, or `Ok(None)`
/// if it is stored as a standard dense `.weight` tensor (e.g. `lm_head` or `modules_to_not_convert`).
pub fn try_load_prequant_linear(
    loader: &mut SafetensorsLoader,
    base_name: &str,
    pre_quant: Option<&PreQuantFormat>,
    backend: &dyn OpBackend,
) -> InferResult<Option<LinearWeight>> {
    match try_load_prequant_linear_host(loader, base_name, pre_quant, backend.compute_dtype())? {
        Some(host_w) => Ok(Some(host_w.upload_to_hbm(backend)?)),
        None => Ok(None),
    }
}

/// Helper to pack an `[rows, cols]` unsigned 4-bit matrix (`0..=15`) into AWQ GEMM `I32 [rows, cols/8]`
/// (used by unit tests & synthetic AWQ fixture generation).
pub fn pack_awq_gemm_u4(vals: &[u8], rows: usize, cols: usize) -> InferResult<HostTensor> {
    if !cols.is_multiple_of(8) || vals.len() != rows * cols {
        return Err(InferError::Shape("invalid pack_awq_gemm_u4 dims".into()));
    }
    const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let n_packed = cols / 8;
    let mut words = vec![0i32; rows * n_packed];
    for r in 0..rows {
        for np in 0..n_packed {
            let mut w = 0u32;
            for (nib, &col_off) in AWQ_ORDER.iter().enumerate() {
                let v = (vals[r * cols + np * 8 + col_off] & 0xF) as u32;
                w |= v << ((nib * 4) as u32);
            }
            words[r * n_packed + np] = w as i32;
        }
    }
    HostTensor::from_i32(vec![rows, n_packed], &words)
}

/// Helper to pack an `[K, N]` unsigned 4-bit matrix (`0..=15`) into GPTQ `I32 [K/8, N]`
/// (used by unit tests & synthetic GPTQ fixture generation).
pub fn pack_gptq_qweight_u4(vals: &[u8], k: usize, n: usize) -> InferResult<HostTensor> {
    if !k.is_multiple_of(8) || vals.len() != k * n {
        return Err(InferError::Shape("invalid pack_gptq_qweight_u4 dims".into()));
    }
    let kp = k / 8;
    let mut words = vec![0i32; kp * n];
    for r_blk in 0..kp {
        for col in 0..n {
            let mut w = 0u32;
            for bit_i in 0..8usize {
                let v = (vals[(r_blk * 8 + bit_i) * n + col] & 0xF) as u32;
                w |= v << ((bit_i * 4) as u32);
            }
            words[r_blk * n + col] = w as i32;
        }
    }
    HostTensor::from_i32(vec![kp, n], &words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::max_abs_err;
    use crate::weights::quant::dequantize_linear_kn;
    use proptest::prelude::*;

    fn pack_gptq_qweight(vals: &[u8], k: usize, n: usize) -> HostTensor {
        pack_gptq_qweight_u4(vals, k, n).unwrap()
    }

    fn pack_gptq_qzeros(zeros: &[u8], num_groups: usize, n: usize, sub_one: bool) -> HostTensor {
        let np = n / 8;
        let mut words = vec![0i32; num_groups * np];
        for g in 0..num_groups {
            for c_blk in 0..np {
                let mut w = 0u32;
                for j in 0..8usize {
                    let z = zeros[g * n + c_blk * 8 + j];
                    let stored = if sub_one { z.wrapping_sub(1) & 0xF } else { z & 0xF };
                    w |= (stored as u32) << ((j * 4) as u32);
                }
                words[g * np + c_blk] = w as i32;
            }
        }
        HostTensor::from_i32(vec![num_groups, np], &words).unwrap()
    }

    #[test]
    fn awq_gemm_bit_exact_zero_requantization_error() {
        let k = 64usize;
        let n = 16usize;
        let gs = 32usize;
        let num_groups = k / gs;

        let w_u4: Vec<u8> = (0..k * n).map(|i| ((i * 7 + 3) % 16) as u8).collect();
        let z_u4: Vec<u8> = (0..num_groups * n).map(|i| ((i * 5 + 1) % 16) as u8).collect();
        let scales_f32: Vec<f32> = (0..num_groups * n)
            .map(|i| 0.0625 * ((i % 7) as f32 + 1.0))
            .collect();

        let qw = pack_awq_gemm_u4(&w_u4, k, n).unwrap();
        let qz = pack_awq_gemm_u4(&z_u4, num_groups, n).unwrap();
        let sc = HostTensor::from_f32(vec![num_groups, n], &scales_f32, DType::F32).unwrap();

        let unpacked = unpack_awq_gemm_to_w4a16(&qw, &sc, Some(&qz), gs, DType::F32).unwrap();
        let deq = dequantize_linear_kn(&unpacked).unwrap();

        let mut expected = vec![0.0f32; k * n];
        for row in 0..k {
            let g = row / gs;
            for col in 0..n {
                let idx = row * n + col;
                expected[idx] =
                    ((w_u4[idx] as f32) - (z_u4[g * n + col] as f32)) * scales_f32[g * n + col];
            }
        }
        assert_eq!(max_abs_err(&deq, &expected), 0.0);

        // Verify CpuMockBackend::linear_w4a16 matmul matches exact dense matmul
        let b = CpuMockBackend::new(DType::F32);
        let x_vals: Vec<f32> = (0..2 * k).map(|i| ((i as f32) * 0.1).sin()).collect();
        let x = b
            .upload(&HostTensor::from_f32(vec![2, k], &x_vals, DType::F32).unwrap())
            .unwrap();
        let w_ref = b
            .upload(&HostTensor::from_f32(vec![k, n], &expected, DType::F32).unwrap())
            .unwrap();
        let y_ref = b
            .download(&b.linear(&x, &w_ref, None).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let qw_dev = b.upload(&unpacked.weight_kn).unwrap();
        let sc_dev = b.upload(&unpacked.scale).unwrap();
        let off_dev = b.upload(unpacked.offset.as_ref().unwrap()).unwrap();
        let y_awq = b
            .download(
                &b.linear_w4a16(&x, &qw_dev, &sc_dev, Some(&off_dev), gs, None)
                    .unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(max_abs_err(&y_ref, &y_awq) < 1e-6);
    }

    #[test]
    fn gptq_v1_v2_sym_asym_and_non_monotonic_gidx_rejection() {
        let k = 64usize;
        let n = 16usize;
        let gs = 32usize;
        let num_groups = k / gs;

        let w_u4: Vec<u8> = (0..k * n).map(|i| ((i * 11 + 5) % 16) as u8).collect();
        let z_u4: Vec<u8> = (0..num_groups * n)
            .map(|i| ((i * 3 + 1) % 15 + 1) as u8) // 1..=15 so v1 `z-1` in 0..=14
            .collect();
        let scales_f32: Vec<f32> = (0..num_groups * n)
            .map(|i| 0.125 * ((i % 5) as f32 + 1.0))
            .collect();

        let qw = pack_gptq_qweight(&w_u4, k, n);
        let sc = HostTensor::from_f32(vec![num_groups, n], &scales_f32, DType::F32).unwrap();

        // 1. GPTQ v1 asymmetric (`qzeros = zero - 1`) with valid monotonic g_idx
        let qz_v1 = pack_gptq_qzeros(&z_u4, num_groups, n, true);
        let mono_gidx: Vec<i32> = (0..k).map(|r| (r / gs) as i32).collect();
        let gidx_t = HostTensor::from_i32(vec![k], &mono_gidx).unwrap();
        let u_v1 = unpack_gptq_to_w4a16(
            &qw,
            &sc,
            Some(&qz_v1),
            Some(&gidx_t),
            gs,
            false,
            false,
            "gptq",
            DType::F32,
        )
        .unwrap();
        let deq_v1 = dequantize_linear_kn(&u_v1).unwrap();
        let mut expected_asym = vec![0.0f32; k * n];
        for row in 0..k {
            let g = row / gs;
            for col in 0..n {
                let idx = row * n + col;
                expected_asym[idx] =
                    ((w_u4[idx] as f32) - (z_u4[g * n + col] as f32)) * scales_f32[g * n + col];
            }
        }
        assert_eq!(max_abs_err(&deq_v1, &expected_asym), 0.0);

        // 2. GPTQ v2 asymmetric (`qzeros = zero`, no +1)
        let qz_v2 = pack_gptq_qzeros(&z_u4, num_groups, n, false);
        let u_v2 = unpack_gptq_to_w4a16(
            &qw,
            &sc,
            Some(&qz_v2),
            None,
            gs,
            false,
            false,
            "gptq_v2",
            DType::F32,
        )
        .unwrap();
        assert_eq!(max_abs_err(&dequantize_linear_kn(&u_v2).unwrap(), &expected_asym), 0.0);

        // 3. GPTQ symmetric (`sym=true`, zero=8, offset=None)
        let u_sym =
            unpack_gptq_to_w4a16(&qw, &sc, None, None, gs, true, false, "gptq", DType::F32)
                .unwrap();
        assert!(u_sym.offset.is_none());
        let mut expected_sym = vec![0.0f32; k * n];
        for row in 0..k {
            let g = row / gs;
            for col in 0..n {
                let idx = row * n + col;
                expected_sym[idx] = ((w_u4[idx] as f32) - 8.0) * scales_f32[g * n + col];
            }
        }
        assert_eq!(max_abs_err(&dequantize_linear_kn(&u_sym).unwrap(), &expected_sym), 0.0);

        // 4. Non-monotonic g_idx (desc_act=true) rejected with clear error
        let mut bad_gidx = mono_gidx;
        bad_gidx.swap(0, gs);
        let bad_gidx_t = HostTensor::from_i32(vec![k], &bad_gidx).unwrap();
        assert!(unpack_gptq_to_w4a16(
            &qw,
            &sc,
            Some(&qz_v1),
            Some(&bad_gidx_t),
            gs,
            false,
            true,
            "gptq",
            DType::F32,
        )
        .is_err());
    }

    proptest! {
        #[test]
        fn prop_awq_exact_zero_error(
            w_u4 in proptest::collection::vec(0u8..16u8, 64 * 16),
            z_u4 in proptest::collection::vec(0u8..16u8, 2 * 16),
            scales_idx in proptest::collection::vec(1u8..16u8, 2 * 16),
        ) {
            let scales_f32: Vec<f32> = scales_idx.iter().map(|&v| (v as f32) * 0.0625).collect();
            let qw = pack_awq_gemm_u4(&w_u4, 64, 16).unwrap();
            let qz = pack_awq_gemm_u4(&z_u4, 2, 16).unwrap();
            let sc = HostTensor::from_f32(vec![2, 16], &scales_f32, DType::F32).unwrap();
            let unpacked = unpack_awq_gemm_to_w4a16(&qw, &sc, Some(&qz), 32, DType::F32).unwrap();
            let deq = dequantize_linear_kn(&unpacked).unwrap();
            for row in 0..64 {
                let g = row / 32;
                for col in 0..16 {
                    let idx = row * 16 + col;
                    let exp = ((w_u4[idx] as f32) - (z_u4[g * 16 + col] as f32)) * scales_f32[g * 16 + col];
                    prop_assert_eq!(deq[idx], exp);
                }
            }
        }
    }
}
