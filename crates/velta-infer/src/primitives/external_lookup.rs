use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::offload::PinnedBuffer;
use crate::core::tensor::{DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::norm::RmsNorm;

const FNV1A_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Storage placement for a large external vocabulary / conditional memory table (PLE / Engram).
///
/// Automatically selects `HbmResident` on high-HBM cards (e.g. Ascend 950PR 128GB) or
/// `PinnedHost` on constrained cards (e.g. Ascend 910B4 32GB + 64GB pinned host RAM),
/// transferring only the `seq_len` active rows per step when pinned on host.
#[derive(Clone)]
pub enum ExternalLookupPlacement {
    HbmResident(BackendTensor),
    PinnedHost {
        table: PinnedBuffer,
        num_rows: usize,
        dim: usize,
        dtype: DType,
    },
}

/// Module #3 (`ExternalLookup`): PLE / Engram dual-placement embedding & N-gram memory lookup.
#[derive(Clone)]
pub struct ExternalLookup {
    pub placement: ExternalLookupPlacement,
    pub ngram_n: usize,
    pub table_size: usize,
    pub dim: usize,
    pub gate_proj: Option<LinearWeight>,
    pub out_proj: Option<LinearWeight>,
    pub norm: Option<RmsNorm>,
}

/// Deterministic 64-bit FNV-1a hash of an N-gram token window modulo `table_size`.
///
/// Returns `0` safely if `table_size == 0` or `window` is empty (never panics on `% 0`).
#[inline]
pub fn hash_ngram_row(window: &[u32], table_size: usize) -> usize {
    if table_size == 0 || window.is_empty() {
        return 0;
    }
    if window.len() == 1 {
        return (window[0] as usize) % table_size;
    }
    let mut h = FNV1A_OFFSET_BASIS;
    for &tok in window {
        for b in tok.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV1A_PRIME);
        }
    }
    (h % (table_size as u64)) as usize
}

/// Compute lookup row indices for `token_ids` given preceding `prev_context_tokens`.
///
/// Guarantees bit-exact row index parity between full-sequence prefill (`prev_context_tokens = &[]`)
/// and incremental single-token decode (`prev_context_tokens = &history[..pos]`):
/// - `ngram_n == 1`: unigram index `tok % table_size`
/// - `ngram_n == 2 | 3`: deterministic FNV-1a hash of `(prev_toks..., tok) % table_size`,
///   left-padded with `0u32` at sequence start when fewer than `ngram_n - 1` prior tokens exist.
pub fn compute_row_indices(
    token_ids: &[u32],
    prev_context_tokens: &[u32],
    ngram_n: usize,
    table_size: usize,
) -> InferResult<Vec<usize>> {
    if !(1..=3).contains(&ngram_n) {
        return Err(InferError::Config(format!(
            "ExternalLookup ngram_n must be 1, 2, or 3; got {ngram_n}"
        )));
    }
    if table_size == 0 {
        return Err(InferError::Config(
            "ExternalLookup table_size must be > 0".into(),
        ));
    }
    if token_ids.is_empty() {
        return Err(InferError::Shape(
            "ExternalLookup token_ids must not be empty".into(),
        ));
    }

    let mut rows = Vec::with_capacity(token_ids.len());
    if ngram_n == 1 {
        for &tok in token_ids {
            rows.push((tok as usize) % table_size);
        }
        return Ok(rows);
    }

    // Build sliding left-context tail of length `ngram_n - 1`, padded on the left with `0u32`.
    let hist_need = ngram_n - 1;
    let mut window = [0u32; 3];
    let avail = prev_context_tokens.len().min(hist_need);
    let pad = hist_need - avail;
    let prev_tail = &prev_context_tokens[prev_context_tokens.len() - avail..];
    for (i, &tok) in prev_tail.iter().enumerate() {
        window[pad + i] = tok;
    }

    for &tok in token_ids {
        window[ngram_n - 1] = tok;
        rows.push(hash_ngram_row(&window[..ngram_n], table_size));
        // Shift left by 1 for next token in the sequence.
        window.copy_within(1..ngram_n, 0);
    }

    Ok(rows)
}

impl ExternalLookup {
    /// Construct an `ExternalLookup` from a 2D `[table_size, dim]` host table, automatically
    /// selecting `HbmResident` when `table_bytes <= max_hbm_bytes` and `PinnedHost` otherwise.
    pub fn from_host(
        backend: &dyn OpBackend,
        table_host: &HostTensor,
        ngram_n: usize,
        max_hbm_bytes: usize,
        gate_proj: Option<LinearWeight>,
        out_proj: Option<LinearWeight>,
        norm: Option<RmsNorm>,
    ) -> InferResult<Self> {
        if table_host.shape.len() != 2 {
            return Err(InferError::Shape(format!(
                "ExternalLookup expects 2D table [table_size, dim], got {:?}",
                table_host.shape
            )));
        }
        if !(1..=3).contains(&ngram_n) {
            return Err(InferError::Config(format!(
                "ExternalLookup ngram_n must be 1, 2, or 3; got {ngram_n}"
            )));
        }
        let table_size = table_host.shape[0];
        let dim = table_host.shape[1];
        if table_size == 0 || dim == 0 {
            return Err(InferError::Shape(format!(
                "ExternalLookup table dims must be non-zero, got [{table_size}, {dim}]"
            )));
        }

        let compute_dtype = backend.compute_dtype();
        let prepared = table_host.cast_to(compute_dtype)?;
        if prepared.dtype.elem_size_bytes().is_none() {
            return Err(InferError::DType(format!(
                "ExternalLookup requires byte-aligned table dtype, got {:?}",
                prepared.dtype
            )));
        }

        let table_bytes = prepared.byte_len();
        let placement = if table_bytes <= max_hbm_bytes {
            ExternalLookupPlacement::HbmResident(backend.upload_weight(&prepared)?)
        } else {
            let src = &prepared.data;
            let pinned = backend.alloc_pinned_buffer(table_bytes, &mut |dst| {
                dst.copy_from_slice(src);
                Ok(())
            })?;
            ExternalLookupPlacement::PinnedHost {
                table: pinned,
                num_rows: table_size,
                dim,
                dtype: prepared.dtype,
            }
        };

        Ok(Self {
            placement,
            ngram_n,
            table_size,
            dim,
            gate_proj,
            out_proj,
            norm,
        })
    }

    pub fn is_hbm_resident(&self) -> bool {
        matches!(self.placement, ExternalLookupPlacement::HbmResident(_))
    }

    pub fn is_pinned_host(&self) -> bool {
        matches!(self.placement, ExternalLookupPlacement::PinnedHost { .. })
    }

    /// Gather `[seq_len, dim]` rows for `token_ids` (using `prev_context_tokens` for N-gram context)
    /// and apply optional `norm`, `gate_proj`, and `out_proj`.
    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        prev_context_tokens: &[u32],
    ) -> InferResult<BackendTensor> {
        let row_indices =
            compute_row_indices(token_ids, prev_context_tokens, self.ngram_n, self.table_size)?;
        let seq_len = row_indices.len();

        let mut out = match &self.placement {
            ExternalLookupPlacement::HbmResident(weight) => {
                let ids_i64: Vec<i64> = row_indices.iter().map(|&r| r as i64).collect();
                let ids_host = HostTensor::from_i64(vec![seq_len], &ids_i64)?;
                let ids_dev = backend.upload(&ids_host)?;
                backend.embedding(weight, &ids_dev)?
            }
            ExternalLookupPlacement::PinnedHost {
                table,
                num_rows,
                dim,
                dtype,
            } => {
                let elem_bytes = dtype.elem_size_bytes().ok_or_else(|| {
                    InferError::DType(format!(
                        "ExternalLookup PinnedHost requires byte-aligned dtype, got {dtype:?}"
                    ))
                })?;
                let row_bytes = dim.checked_mul(elem_bytes).ok_or_else(|| {
                    InferError::Shape(format!(
                        "ExternalLookup PinnedHost row_bytes overflow: dim={dim} * elem_bytes={elem_bytes}"
                    ))
                })?;
                let expected_total = num_rows.checked_mul(row_bytes).ok_or_else(|| {
                    InferError::Shape(format!(
                        "ExternalLookup PinnedHost total bytes overflow: num_rows={num_rows} * row_bytes={row_bytes}"
                    ))
                })?;
                let gathered_bytes = seq_len.checked_mul(row_bytes).ok_or_else(|| {
                    InferError::Shape(format!(
                        "ExternalLookup PinnedHost gather bytes overflow: seq_len={seq_len} * row_bytes={row_bytes}"
                    ))
                })?;
                let raw_table: &[u8] = match table {
                    PinnedBuffer::Cpu(v) => v.as_slice(),
                    PinnedBuffer::Cann(b) => b.as_slice(),
                };
                if raw_table.len() < expected_total {
                    return Err(InferError::Shape(format!(
                        "ExternalLookup PinnedHost buffer truncated: {} < {expected_total}",
                        raw_table.len()
                    )));
                }
                let mut gathered = vec![0u8; gathered_bytes];
                for (dst_i, &row_idx) in row_indices.iter().enumerate() {
                    if row_idx >= *num_rows {
                        return Err(InferError::Shape(format!(
                            "ExternalLookup row index {row_idx} out of bounds ({num_rows})"
                        )));
                    }
                    let src_off = row_idx.checked_mul(row_bytes).ok_or_else(|| {
                        InferError::Shape(format!(
                            "ExternalLookup PinnedHost src_off overflow: row_idx={row_idx} * row_bytes={row_bytes}"
                        ))
                    })?;
                    let dst_off = dst_i.checked_mul(row_bytes).ok_or_else(|| {
                        InferError::Shape(format!(
                            "ExternalLookup PinnedHost dst_off overflow: dst_i={dst_i} * row_bytes={row_bytes}"
                        ))
                    })?;
                    gathered[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&raw_table[src_off..src_off + row_bytes]);
                }
                let host = HostTensor::from_raw(vec![seq_len, *dim], *dtype, gathered)?
                    .into_dtype(backend.compute_dtype())?;
                backend.upload(&host)?
            }
        };

        if let Some(norm) = &self.norm {
            out = norm.forward(backend, &out)?;
        }

        match (&self.gate_proj, &self.out_proj) {
            (Some(gp), Some(op)) => {
                let g = backend.sigmoid(&gp.forward(backend, &out)?)?;
                if g.shape() == out.shape() {
                    let gated = backend.mul(&out, &g)?;
                    out = op.forward(backend, &gated)?;
                } else {
                    let proj = op.forward(backend, &out)?;
                    if g.shape() != proj.shape() {
                        return Err(InferError::Shape(format!(
                            "ExternalLookup gate shape {:?} matches neither input {:?} nor out_proj {:?}",
                            g.shape(),
                            out.shape(),
                            proj.shape()
                        )));
                    }
                    out = backend.mul(&proj, &g)?;
                }
            }
            (Some(gp), None) => {
                let g = backend.sigmoid(&gp.forward(backend, &out)?)?;
                out = backend.mul(&out, &g)?;
            }
            (None, Some(op)) => {
                out = op.forward(backend, &out)?;
            }
            (None, None) => {}
        }

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::max_abs_err;

    fn sample_table(rows: usize, dim: usize) -> HostTensor {
        let mut vals = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            for c in 0..dim {
                vals.push(((r * dim + c) as f32) * 0.05 - 0.3);
            }
        }
        HostTensor::from_f32(vec![rows, dim], &vals, DType::F32).unwrap()
    }

    #[test]
    fn hbm_resident_and_pinned_host_produce_bit_exact_unigram_outputs() {
        let b = CpuMockBackend::new(DType::F32);
        let table = sample_table(16, 8);
        let table_bytes = table.byte_len();

        let hbm = ExternalLookup::from_host(&b, &table, 1, table_bytes, None, None, None).unwrap();
        let pinned =
            ExternalLookup::from_host(&b, &table, 1, table_bytes - 1, None, None, None).unwrap();
        assert!(hbm.is_hbm_resident());
        assert!(pinned.is_pinned_host());

        let toks = [3u32, 19, 0, 15]; // 19 wraps to 19 % 16 == 3
        let out_hbm = b
            .download(&hbm.forward(&b, &toks, &[]).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let out_pin = b
            .download(&pinned.forward(&b, &toks, &[]).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        assert_eq!(max_abs_err(&out_hbm, &out_pin), 0.0);
        // Token 3 and token 19 map to the exact same row (3).
        assert_eq!(&out_hbm[0..8], &out_hbm[8..16]);
    }

    #[test]
    fn ngram_prefill_matches_step_by_step_decode_across_pinned_and_hbm() {
        let b = CpuMockBackend::new(DType::F32);
        let table = sample_table(32, 6);
        let hbm = ExternalLookup::from_host(&b, &table, 3, usize::MAX, None, None, None).unwrap();
        let pinned = ExternalLookup::from_host(&b, &table, 3, 0, None, None, None).unwrap();

        let seq = [101u32, 202, 303, 404, 505];
        let prefill_hbm = b
            .download(&hbm.forward(&b, &seq, &[]).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let mut decode_pin_all = Vec::new();
        for pos in 0..seq.len() {
            let step = b
                .download(&pinned.forward(&b, &seq[pos..pos + 1], &seq[..pos]).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();
            decode_pin_all.extend_from_slice(&step);
        }

        assert_eq!(max_abs_err(&prefill_hbm, &decode_pin_all), 0.0);
    }

    #[test]
    fn external_lookup_applies_norm_gate_and_out_proj() {
        let b = CpuMockBackend::new(DType::F32);
        let table = sample_table(8, 4);
        let norm_w = HostTensor::from_f32(vec![4], &[1.0; 4], DType::F32).unwrap();
        let norm = RmsNorm::from_host(&b, &norm_w, 1e-6, false).unwrap();
        let gate_w = b
            .upload_weight(&HostTensor::from_f32(vec![4, 4], &[0.25; 16], DType::F32).unwrap())
            .unwrap();
        let out_w = b
            .upload_weight(&HostTensor::from_f32(vec![4, 6], &[0.5; 24], DType::F32).unwrap())
            .unwrap();

        let lookup = ExternalLookup::from_host(
            &b,
            &table,
            2,
            0, // force PinnedHost
            Some(LinearWeight::dense(gate_w, 4, 4, None)),
            Some(LinearWeight::dense(out_w, 4, 6, None)),
            Some(norm),
        )
        .unwrap();

        let y = lookup.forward(&b, &[1, 2, 3], &[]).unwrap();
        assert_eq!(y.shape(), &[3, 6]);
        let vals = b.download(&y).unwrap().to_f32_vec().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn hash_ngram_row_handles_zero_table_and_pinned_host_checked_mul_overflow() {
        assert_eq!(hash_ngram_row(&[42], 0), 0);
        assert_eq!(hash_ngram_row(&[1, 2, 3], 0), 0);
        assert_eq!(hash_ngram_row(&[], 16), 0);

        let b = CpuMockBackend::new(DType::F32);
        let pinned = b
            .alloc_pinned_buffer(16, &mut |dst| {
                dst.fill(0);
                Ok(())
            })
            .unwrap();
        let bad_lookup = ExternalLookup {
            placement: ExternalLookupPlacement::PinnedHost {
                table: pinned,
                num_rows: usize::MAX,
                dim: usize::MAX,
                dtype: DType::F32,
            },
            ngram_n: 1,
            table_size: 4,
            dim: 4,
            gate_proj: None,
            out_proj: None,
            norm: None,
        };
        assert!(bad_lookup.forward(&b, &[0], &[]).is_err());
    }
}
