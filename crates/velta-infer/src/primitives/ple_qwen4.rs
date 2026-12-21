use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::archs::config::PreQuantFormat;
use crate::archs::unified::load_linear;
use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::tensor::{f8e4m3fn_to_f32, DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::hyper_conn::GroupedRmsNorm;
use crate::weights::{QuantCacheSession, QuantConfig, SafetensorsLoader};

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

/// Default HBM threshold (2 GiB) for `PlePlacementMode::Auto` when no explicit HBM ceiling is set:
/// small tables stay HBM-resident while 19 GiB FP8 / 95 GiB BF16 tables auto-select `DiskMapped`.
const AUTO_PLE_HBM_THRESHOLD_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Storage placement policy for Qwen4's large N-gram Per-Layer Embedding (`PLE`) table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlePlacementMode {
    #[default]
    Auto,
    Hbm,
    Pinned,
    Disk,
}

/// Configuration parameters for a single [`Qwen4PleLayer`] (decoupled from full `ModelConfig`).
#[derive(Debug, Clone)]
pub struct Qwen4PleConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub ple_embed_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub ple_conv_kernel_size: usize,
    pub seed: u64,
    pub ple_layer_index: usize,
    pub eos_token_id: u32,
    pub rms_norm_eps: f64,
}

/// Metadata descriptor for one contiguous row shard of a safetensors PLE N-gram table on disk.
#[derive(Debug, Clone)]
pub struct PleShardDesc {
    pub file_path: PathBuf,
    pub data_offset: u64,
    pub start_row: usize,
    pub num_rows: usize,
    pub dtype: DType,
}

/// Backing storage for Qwen4's N-gram embedding table (`HbmResident`, `PinnedHost`, or zero-RAM `DiskMapped`).
#[derive(Clone)]
pub enum Qwen4PleStorage {
    /// Table stored directly on NPU HBM (`[num_rows, head_dim]` in compute dtype).
    HbmResident {
        table: BackendTensor,
        fp8_scale: Option<f32>,
        num_rows: usize,
        head_dim: usize,
    },
    /// Table stored in sharded pageable Host RAM (`Vec<(start_row, num_rows, raw_bytes)>`, e.g.
    /// 128 × 152.6 MiB shards) avoiding `aclrtMallocHost` DMA pin limits and 19 GiB contiguous
    /// allocation risk while keeping raw `F8E4M3FN` 1 byte/elem and decoding ONLY gathered rows!
    PinnedHost {
        shards: Vec<(usize, usize, Vec<u8>)>,
        num_rows: usize,
        head_dim: usize,
        dtype: DType,
        fp8_scale: Option<f32>,
    },
    /// Zero-HBM, zero-RAM direct disk seek+read across sharded safetensors (`std::fs::File`, zero `unsafe`).
    DiskMapped {
        shards: Vec<PleShardDesc>,
        open_files: Arc<Mutex<HashMap<PathBuf, File>>>,
        total_rows: usize,
        head_dim: usize,
        fp8_scale: Option<f32>,
    },
}

impl Qwen4PleStorage {
    pub fn placement_label(&self) -> &'static str {
        match self {
            Qwen4PleStorage::HbmResident { .. } => "HBM",
            Qwen4PleStorage::PinnedHost { .. } => "PinnedHost",
            Qwen4PleStorage::DiskMapped { .. } => "DiskMapped",
        }
    }

    pub fn num_rows(&self) -> usize {
        match self {
            Qwen4PleStorage::HbmResident { num_rows, .. }
            | Qwen4PleStorage::PinnedHost { num_rows, .. } => *num_rows,
            Qwen4PleStorage::DiskMapped { total_rows, .. } => *total_rows,
        }
    }

    /// Device HBM bytes occupied by this PLE table (`0` for `PinnedHost` / `DiskMapped`).
    pub fn hbm_bytes(&self) -> usize {
        match self {
            Qwen4PleStorage::HbmResident { table, .. } => {
                table.dtype().byte_len(table.num_elems())
            }
            Qwen4PleStorage::PinnedHost { .. } | Qwen4PleStorage::DiskMapped { .. } => 0,
        }
    }

    /// Gather `row_ids` (`len == seq_len * ngram_heads`) into `[seq_len, ngram_heads * head_dim]`
    /// on `backend` in `backend.compute_dtype()`.
    pub fn gather_rows(
        &self,
        backend: &dyn OpBackend,
        row_ids: &[usize],
        seq_len: usize,
        ngram_heads: usize,
    ) -> InferResult<BackendTensor> {
        let total_lookups = seq_len.checked_mul(ngram_heads).ok_or_else(|| {
            InferError::Shape("Qwen4PleStorage::gather_rows lookup count overflow".into())
        })?;
        if row_ids.len() != total_lookups {
            return Err(InferError::Shape(format!(
                "Qwen4PleStorage::gather_rows row_ids len {} != seq_len({seq_len}) * ngram_heads({ngram_heads})",
                row_ids.len()
            )));
        }
        let compute_dtype = backend.compute_dtype();
        match self {
            Qwen4PleStorage::HbmResident {
                table,
                fp8_scale,
                num_rows,
                head_dim,
            } => {
                for &rid in row_ids {
                    if rid >= *num_rows {
                        return Err(InferError::Shape(format!(
                            "PLE HBM row_id {rid} out of bounds ({num_rows})"
                        )));
                    }
                }
                let ids_i64: Vec<i64> = row_ids.iter().map(|&r| r as i64).collect();
                let ids_dev = backend.upload(&HostTensor::from_i64(vec![total_lookups], &ids_i64)?)?;
                let gathered = backend.embedding(table, &ids_dev)?;
                let scaled = if let Some(sc) = fp8_scale {
                    backend.muls(&gathered, *sc)?
                } else {
                    gathered
                };
                let out_width = ngram_heads.checked_mul(*head_dim).ok_or_else(|| {
                    InferError::Shape("PLE HBM output width overflow".into())
                })?;
                backend.reshape(&scaled, &[seq_len, out_width])
            }
            Qwen4PleStorage::PinnedHost {
                shards,
                num_rows,
                head_dim,
                dtype,
                fp8_scale,
            } => {
                let elem_bytes = dtype.elem_size_bytes().ok_or_else(|| {
                    InferError::DType(format!(
                        "PLE PinnedHost requires byte-aligned dtype, got {dtype:?}"
                    ))
                })?;
                let row_bytes = head_dim.checked_mul(elem_bytes).ok_or_else(|| {
                    InferError::Shape("PLE PinnedHost row_bytes overflow".into())
                })?;
                let out_elems = total_lookups.checked_mul(*head_dim).ok_or_else(|| {
                    InferError::Shape("PLE PinnedHost output elements overflow".into())
                })?;
                let out_width = ngram_heads.checked_mul(*head_dim).ok_or_else(|| {
                    InferError::Shape("PLE PinnedHost output width overflow".into())
                })?;
                let scale = fp8_scale.unwrap_or(1.0);
                let mut out_f32 = vec![0.0f32; out_elems];
                for (i, &rid) in row_ids.iter().enumerate() {
                    if rid >= *num_rows {
                        return Err(InferError::Shape(format!(
                            "PLE PinnedHost row_id {rid} out of bounds ({num_rows})"
                        )));
                    }
                    let shard_idx = shards.partition_point(|&(start, cnt, _)| start + cnt <= rid);
                    let (start_row, shard_rows, raw_shard) =
                        shards.get(shard_idx).ok_or_else(|| {
                            InferError::Shape(format!(
                                "PLE PinnedHost shard lookup failed for row_id {rid}"
                            ))
                        })?;
                    let local_row = rid.checked_sub(*start_row).ok_or_else(|| {
                        InferError::Shape(format!(
                            "PLE PinnedHost row_id {rid} precedes shard start {start_row}"
                        ))
                    })?;
                    if local_row >= *shard_rows {
                        return Err(InferError::Shape(format!(
                            "PLE PinnedHost local_row {local_row} >= shard_rows {shard_rows}"
                        )));
                    }
                    let src_off = local_row.checked_mul(row_bytes).ok_or_else(|| {
                        InferError::Shape("PLE PinnedHost row byte offset overflow".into())
                    })?;
                    let src_end = src_off.checked_add(row_bytes).ok_or_else(|| {
                        InferError::Shape("PLE PinnedHost row byte end overflow".into())
                    })?;
                    let raw_row = raw_shard.get(src_off..src_end).ok_or_else(|| {
                        InferError::Shape(format!(
                            "PLE PinnedHost shard truncated: need [{src_off}..{src_end}], len {}",
                            raw_shard.len()
                        ))
                    })?;
                    decode_row_to_f32(
                        raw_row,
                        *dtype,
                        scale,
                        &mut out_f32[i * head_dim..(i + 1) * head_dim],
                    )?;
                }
                let host = HostTensor::from_f32(vec![seq_len, out_width], &out_f32, compute_dtype)?;
                backend.upload(&host)
            }
            Qwen4PleStorage::DiskMapped {
                shards,
                open_files,
                total_rows,
                head_dim,
                fp8_scale,
            } => {
                let scale = fp8_scale.unwrap_or(1.0);
                let out_elems = total_lookups.checked_mul(*head_dim).ok_or_else(|| {
                    InferError::Shape("PLE DiskMapped output elements overflow".into())
                })?;
                let out_width = ngram_heads.checked_mul(*head_dim).ok_or_else(|| {
                    InferError::Shape("PLE DiskMapped output width overflow".into())
                })?;
                let mut out_f32 = vec![0.0f32; out_elems];
                let mut row_buf = Vec::new();
                let mut files = open_files.lock().map_err(|_| {
                    InferError::Runtime("PLE DiskMapped open_files mutex poisoned".into())
                })?;
                for (i, &rid) in row_ids.iter().enumerate() {
                    if rid >= *total_rows {
                        return Err(InferError::Shape(format!(
                            "PLE DiskMapped row_id {rid} out of bounds ({total_rows})"
                        )));
                    }
                    let shard_idx = shards.partition_point(|s| s.start_row + s.num_rows <= rid);
                    let shard = shards.get(shard_idx).ok_or_else(|| {
                        InferError::Shape(format!(
                            "PLE DiskMapped shard lookup failed for row_id {rid}"
                        ))
                    })?;
                    let elem_bytes = shard.dtype.elem_size_bytes().ok_or_else(|| {
                        InferError::DType(format!(
                            "PLE DiskMapped unsupported shard dtype {:?}",
                            shard.dtype
                        ))
                    })?;
                    let row_bytes = head_dim.checked_mul(elem_bytes).ok_or_else(|| {
                        InferError::Shape("PLE DiskMapped row_bytes overflow".into())
                    })?;
                    let local_row = rid - shard.start_row;
                    let file_off = shard
                        .data_offset
                        .checked_add((local_row as u64).saturating_mul(row_bytes as u64))
                        .ok_or_else(|| InferError::Shape("PLE DiskMapped offset overflow".into()))?;
                    let file = match files.entry(shard.file_path.clone()) {
                        std::collections::hash_map::Entry::Occupied(occ) => occ.into_mut(),
                        std::collections::hash_map::Entry::Vacant(vac) => {
                            vac.insert(File::open(&shard.file_path)?)
                        }
                    };
                    file.seek(SeekFrom::Start(file_off))?;
                    row_buf.resize(row_bytes, 0);
                    file.read_exact(&mut row_buf)?;
                    decode_row_to_f32(
                        &row_buf,
                        shard.dtype,
                        scale,
                        &mut out_f32[i * head_dim..(i + 1) * head_dim],
                    )?;
                }
                let host = HostTensor::from_f32(vec![seq_len, out_width], &out_f32, compute_dtype)?;
                backend.upload(&host)
            }
        }
    }
}

/// Per-request recurrent state for a single [`Qwen4PleLayer`]:
/// holds the last `ngram_size - 1` input tokens (initialized to `eos_token_id`) and the
/// dilated short-conv history (`(conv_kernel_size - 1) * conv_dilation` rows of `hc_hidden_size`).
#[derive(Debug, Clone)]
pub struct Qwen4PleState {
    pub prev_tokens: Vec<u32>,
    pub conv_state: Vec<f32>,
    pub eos_token_id: u32,
    pub short_conv_state_len: usize,
    pub hc_hidden_size: usize,
}

impl Qwen4PleState {
    pub fn new(
        ngram_size: usize,
        conv_kernel_size: usize,
        conv_dilation: usize,
        hc_hidden_size: usize,
        eos_token_id: u32,
    ) -> Self {
        let context_len = ngram_size.saturating_sub(1);
        let short_conv_state_len = conv_kernel_size.saturating_sub(1) * conv_dilation;
        Self {
            prev_tokens: vec![eos_token_id; context_len],
            conv_state: vec![0.0f32; short_conv_state_len * hc_hidden_size],
            eos_token_id,
            short_conv_state_len,
            hc_hidden_size,
        }
    }

    pub fn reset(&mut self) {
        self.prev_tokens.fill(self.eos_token_id);
        self.conv_state.fill(0.0);
    }

    pub fn byte_len(&self) -> usize {
        std::mem::size_of_val(self.prev_tokens.as_slice())
            + std::mem::size_of_val(self.conv_state.as_slice())
    }
}

/// Verbatim SplitMix64 mixer matching `modeling_qwen4_moe.py::_splitmix64`.
#[inline]
pub fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// Verbatim N-gram multiplier builder matching `modeling_qwen4_moe.py::_build_layer_multipliers`.
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    let mut multipliers = Vec::with_capacity(ngram_size);
    for index in 0..ngram_size {
        let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
        let m = 2 * (splitmix64(value) % half_bound) + 1;
        multipliers.push(m as i64);
    }
    multipliers
}

/// Exact primality test matching `modeling_qwen4_moe.py::_is_prime`.
pub fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let limit = value.isqrt();
    let mut d = 3usize;
    while d <= limit {
        if value.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Find the `count`-th prime strictly greater than `start` (matching `_find_nth_prime_after`).
pub fn find_nth_prime_after(start: usize, count: usize) -> usize {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Compute `(head_vocab_sizes, head_offsets, total_vocab_size)` for `ple_layer_index` verbatim
/// against `Qwen4MoeTextNGramEmbedding.__init__`.
pub fn build_head_vocab_and_offsets(
    ngram_vocab_size_base: usize,
    ple_layer_index: usize,
    ngram_heads: usize,
) -> (Vec<i64>, Vec<i64>, usize) {
    let mut sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut total = 0usize;
    let base_minus_one = ngram_vocab_size_base.saturating_sub(1);
    for head_idx in 0..ngram_heads {
        let global_head_idx = ple_layer_index * ngram_heads + head_idx;
        let size = find_nth_prime_after(base_minus_one, global_head_idx + 1);
        sizes.push(size as i64);
        offsets.push(total as i64);
        total += size;
    }
    (sizes, offsets, total)
}

/// Compute exact Qwen4 N-gram embedding row IDs (`[S * ngram_heads]`) and updated `prev_tokens`
/// (`len == ngram_size - 1`), matching `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos` and
/// `Qwen4MoeTextNGramEmbedding.forward` bit-for-bit across both prefill and step-by-step decode!
#[allow(clippy::too_many_arguments)]
pub fn compute_qwen4_ngram_ids(
    input_ids: &[u32],
    prev_tokens: &[u32],
    eos_token_id: u32,
    ngram_size: usize,
    heads_per_ngram: usize,
    multipliers: &[i64],
    vocab_sizes: &[i64],
    offsets: &[i64],
) -> InferResult<(Vec<usize>, Vec<u32>)> {
    if ngram_size < 2 {
        return Err(InferError::Config(format!(
            "compute_qwen4_ngram_ids requires ngram_size >= 2, got {ngram_size}"
        )));
    }
    let context_len = ngram_size - 1;
    let ngram_heads = context_len * heads_per_ngram;
    if multipliers.len() != ngram_size
        || vocab_sizes.len() != ngram_heads
        || offsets.len() != ngram_heads
    {
        return Err(InferError::Shape(format!(
            "compute_qwen4_ngram_ids table mismatch: multipliers={}, vocab_sizes={}, offsets={}, expected ({ngram_size}, {ngram_heads}, {ngram_heads})",
            multipliers.len(),
            vocab_sizes.len(),
            offsets.len()
        )));
    }
    for h in 0..ngram_heads {
        if vocab_sizes[h] <= 0 || offsets[h] < 0 {
            return Err(InferError::Config(format!(
                "compute_qwen4_ngram_ids invalid head {h} params: vocab_size={}, offset={} (require vocab_size > 0 && offset >= 0)",
                vocab_sizes[h], offsets[h]
            )));
        }
    }
    let seq_len = input_ids.len();
    let total_out_ids = seq_len.checked_mul(ngram_heads).ok_or_else(|| {
        InferError::Shape("compute_qwen4_ngram_ids output size overflow".into())
    })?;
    let mut history = Vec::with_capacity(context_len + seq_len);
    if prev_tokens.len() >= context_len {
        history.extend_from_slice(&prev_tokens[prev_tokens.len() - context_len..]);
    } else {
        let pad = context_len - prev_tokens.len();
        history.extend(std::iter::repeat_n(eos_token_id, pad));
        history.extend_from_slice(prev_tokens);
    }
    history.extend_from_slice(input_ids);
    let hist_len = history.len();

    // Compute `_shift_right_ignore_eos` segment starts (most recent strictly-prior EOS + 1).
    let mut prev_eos_inclusive = vec![-1isize; hist_len];
    let mut running_eos = -1isize;
    for (p, &tok) in history.iter().enumerate() {
        if tok == eos_token_id {
            running_eos = p as isize;
        }
        prev_eos_inclusive[p] = running_eos;
    }

    let mut row_ids = vec![0usize; total_out_ids];
    let mut shifted = vec![0u32; ngram_size];

    for t in 0..seq_len {
        let p = context_len + t;
        let prev_eos = if p == 0 { -1 } else { prev_eos_inclusive[p - 1] };
        let seg_start = prev_eos + 1;
        let pos_in_seg = (p as isize) - seg_start;

        shifted[0] = history[p];
        for (shift, slot) in shifted.iter_mut().enumerate().skip(1) {
            let src_pos = (p as isize) - (shift as isize);
            if pos_in_seg >= (shift as isize) && src_pos >= 0 {
                *slot = history[src_pos as usize];
            } else {
                *slot = eos_token_id;
            }
        }

        let dst_base = t * ngram_heads;
        for ngram in 2..=ngram_size {
            let start_idx = (ngram - 2) * heads_per_ngram;
            let end_idx = start_idx + heads_per_ngram;
            let mut mixed_ids: i64 = (shifted[0] as i64).wrapping_mul(multipliers[0]);
            for pos in 1..ngram {
                mixed_ids ^= (shifted[pos] as i64).wrapping_mul(multipliers[pos]);
            }
            for h in start_idx..end_idx {
                let rid = mixed_ids.rem_euclid(vocab_sizes[h]) + offsets[h];
                row_ids[dst_base + h] = rid as usize;
            }
        }
    }

    let new_prev = history[hist_len - context_len..hist_len].to_vec();
    Ok((row_ids, new_prev))
}

/// Complete Qwen4 Per-Layer N-gram Embedding injection block (`Qwen4MoeTextPLELayer`,
/// ref `modeling_qwen4_moe.py:905-986`).
#[derive(Clone)]
pub struct Qwen4PleLayer {
    pub storage: Qwen4PleStorage,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub eos_token_id: u32,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub key_proj: LinearWeight,
    pub value_proj: LinearWeight,
    pub norm_key: GroupedRmsNorm,
    pub norm_query: GroupedRmsNorm,
    pub norm_conv: GroupedRmsNorm,
    /// Depthwise dilated conv1d weights `[hc_hidden_size * conv_kernel_size]` in `[ch * K + k]` order.
    pub conv1d_weight_f32: Vec<f32>,
    pub conv_kernel_size: usize,
    pub conv_dilation: usize,
}

impl Qwen4PleLayer {
    /// Allocate a fresh zeroed [`Qwen4PleState`] matching this layer's configuration.
    pub fn new_state(&self) -> Qwen4PleState {
        Qwen4PleState::new(
            self.ngram_size,
            self.conv_kernel_size,
            self.conv_dilation,
            self.hc_count * self.hidden_size,
            self.eos_token_id,
        )
    }

    pub fn ngram_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Stream-load a complete [`Qwen4PleLayer`] from `loader` under `ple_base`
    /// (e.g. `"model.language_model.layers.1.ple"`), supporting BOTH sharded
    /// `ngram_embedding.shard_0..N-1.weight` (FP8 or BF16) AND single `ngram_embedding.weight`,
    /// plus optional `ngram_embedding.weight_scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_loader(
        loader: &mut SafetensorsLoader,
        ple_base: &str,
        ple_cfg: &Qwen4PleConfig,
        backend: &dyn OpBackend,
        quant_cfg: &QuantConfig,
        pre_quant: Option<&PreQuantFormat>,
        mut cache: Option<&mut QuantCacheSession>,
        ple_mode: PlePlacementMode,
        max_hbm_bytes: Option<usize>,
        has_decryptor: bool,
    ) -> InferResult<Self> {
        let ngram_size = ple_cfg.ngram_size.max(2);
        let heads_per_ngram = ple_cfg.heads_per_ngram.max(1);
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        if ple_cfg.ple_embed_dim == 0 || !ple_cfg.ple_embed_dim.is_multiple_of(ngram_heads) {
            return Err(InferError::Config(format!(
                "Qwen4PleConfig ple_embed_dim ({}) must be divisible by ngram_heads ({ngram_heads})",
                ple_cfg.ple_embed_dim
            )));
        }
        let head_dim = ple_cfg.ple_embed_dim / ngram_heads;
        let hc_hidden = ple_cfg.hc_count * ple_cfg.hidden_size;

        let mult_key = format!("{ple_base}.ple_embedding.layer_multipliers");
        let layer_multipliers = if loader.contains(&mult_key) {
            loader.read_tensor_owned(&mult_key)?.to_i64_vec()?
        } else {
            build_layer_multipliers(
                ple_cfg.vocab_size,
                ngram_size,
                ple_cfg.ple_layer_index,
                ple_cfg.seed,
            )
        };
        let vs_key = format!("{ple_base}.ple_embedding.ngram_heads_vocab_sizes");
        let off_key = format!("{ple_base}.ple_embedding.ngram_heads_offsets");
        let (head_vocab_sizes, head_offsets) =
            if loader.contains(&vs_key) && loader.contains(&off_key) {
                (
                    loader.read_tensor_owned(&vs_key)?.to_i64_vec()?,
                    loader.read_tensor_owned(&off_key)?.to_i64_vec()?,
                )
            } else {
                let (vs, offs, _total_vocab) = build_head_vocab_and_offsets(
                    ple_cfg.ngram_vocab_size_base,
                    ple_cfg.ple_layer_index,
                    ngram_heads,
                );
                (vs, offs)
            };

        let emb_prefix = format!("{ple_base}.ple_embedding.ngram_embedding");
        let fp8_scale = load_optional_scalar_scale(loader, &emb_prefix)?;
        let shard_keys = collect_ple_shard_keys(loader, &emb_prefix)?;
        let storage = load_ple_storage(
            loader,
            &shard_keys,
            head_dim,
            fp8_scale,
            backend,
            ple_mode,
            max_hbm_bytes,
            has_decryptor,
        )?;

        let key_proj = load_linear(
            loader,
            &format!("{ple_base}.key_proj"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        let value_proj = load_linear(
            loader,
            &format!("{ple_base}.value_proj"),
            backend,
            quant_cfg,
            pre_quant,
            cache,
        )?;

        let eps = ple_cfg.rms_norm_eps;
        let norm_key = GroupedRmsNorm::from_host(
            backend,
            &loader.read_tensor_owned(&format!("{ple_base}.norm_key.weight"))?,
            ple_cfg.hidden_size,
            eps,
            true,
        )?;
        let norm_query = GroupedRmsNorm::from_host(
            backend,
            &loader.read_tensor_owned(&format!("{ple_base}.norm_query.weight"))?,
            ple_cfg.hidden_size,
            eps,
            true,
        )?;
        let norm_conv = GroupedRmsNorm::from_host(
            backend,
            &loader.read_tensor_owned(&format!("{ple_base}.norm_conv.weight"))?,
            ple_cfg.hidden_size,
            eps,
            true,
        )?;

        let conv_w_host = loader.read_tensor_owned(&format!("{ple_base}.conv1d.weight"))?;
        let conv_w_f32 = conv_w_host.to_f32_vec()?;
        let conv_k = ple_cfg.ple_conv_kernel_size.max(1);
        if conv_w_f32.len() != hc_hidden * conv_k {
            return Err(InferError::Shape(format!(
                "PLE conv1d.weight len {} != hc_hidden({hc_hidden}) * kernel({conv_k})",
                conv_w_f32.len()
            )));
        }

        Ok(Self {
            storage,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            ngram_size,
            heads_per_ngram,
            head_dim,
            eos_token_id: ple_cfg.eos_token_id,
            hidden_size: ple_cfg.hidden_size,
            hc_count: ple_cfg.hc_count,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight_f32: conv_w_f32,
            conv_kernel_size: conv_k,
            conv_dilation: ngram_size,
        })
    }

    /// Execute `Qwen4MoeTextPLELayer.forward` (ref `modeling_qwen4_moe.py:963-986`):
    /// returns the residual delta `[S, hc_count * hidden_size]` to add onto `hyper_input`.
    pub fn forward(
        &self,
        backend: &dyn OpBackend,
        hyper_input: &BackendTensor,
        input_ids: &[u32],
        state: &mut Qwen4PleState,
    ) -> InferResult<BackendTensor> {
        let sh = hyper_input.shape();
        let hc_hidden = self.hc_count * self.hidden_size;
        if sh.len() != 2 || sh[1] != hc_hidden || sh[0] != input_ids.len() {
            return Err(InferError::Shape(format!(
                "Qwen4PleLayer::forward shape mismatch: hyper={sh:?}, input_ids={}, expected [S, {hc_hidden}]",
                input_ids.len()
            )));
        }
        let seq_len = sh[0];
        let ngram_heads = self.ngram_heads();

        // 1. N-gram hash lookup & update `state.prev_tokens`.
        let (row_ids, new_prev) = compute_qwen4_ngram_ids(
            input_ids,
            &state.prev_tokens,
            self.eos_token_id,
            self.ngram_size,
            self.heads_per_ngram,
            &self.layer_multipliers,
            &self.head_vocab_sizes,
            &self.head_offsets,
        )?;
        state.prev_tokens = new_prev;

        let embeddings = self
            .storage
            .gather_rows(backend, &row_ids, seq_len, ngram_heads)?;

        // 2. Project & normalize key/value/query.
        let key_proj_out = self.key_proj.forward(backend, &embeddings)?;
        let key_normed = self.norm_key.forward(backend, &key_proj_out)?;
        let value = self.value_proj.forward(backend, &embeddings)?;
        let query_normed = self.norm_query.forward(backend, hyper_input)?;

        // 3. Per-stream signed sqrt-clamped sigmoid gating:
        //    gate = (key_normed * query_normed).sum(-1) / sqrt(H)
        //    gate = sqrt(max(|gate|, 1e-6)) * sign(gate)   (with sign(0.0) == 0.0!)
        //    gated_value = sigmoid(gate) * value.unsqueeze(-2)
        let k_vals = backend.download(&key_normed)?.to_f32_vec()?;
        let q_vals = backend.download(&query_normed)?.to_f32_vec()?;
        let v_vals = backend.download(&value)?.to_f32_vec()?;

        let inv_sqrt_h = 1.0f64 / (self.hidden_size as f64).sqrt();
        let mut gated_vals = vec![0.0f32; seq_len * hc_hidden];
        for t in 0..seq_len {
            let v_row = &v_vals[t * self.hidden_size..(t + 1) * self.hidden_size];
            for stream in 0..self.hc_count {
                let off = t * hc_hidden + stream * self.hidden_size;
                let mut dot = 0.0f64;
                for d in 0..self.hidden_size {
                    dot += (k_vals[off + d] as f64) * (q_vals[off + d] as f64);
                }
                let raw = dot * inv_sqrt_h;
                let sign = if raw > 0.0 {
                    1.0f64
                } else if raw < 0.0 {
                    -1.0f64
                } else {
                    0.0f64
                };
                let shaped = raw.abs().max(1e-6).sqrt() * sign;
                let sig = 1.0f64 / (1.0 + (-shaped).exp());
                let dst = &mut gated_vals[off..off + self.hidden_size];
                for (d, dst_elem) in dst.iter_mut().enumerate() {
                    *dst_elem = (sig * (v_row[d] as f64)) as f32;
                }
            }
        }

        let dt = hyper_input.dtype();
        let gated_dev = backend.upload(&HostTensor::from_f32(
            vec![seq_len, hc_hidden],
            &gated_vals,
            dt,
        )?)?;
        let gated_normed = self.norm_conv.forward(backend, &gated_dev)?;
        let normed_vals = backend.download(&gated_normed)?.to_f32_vec()?;

        // 4. Dilated depthwise causal conv1d + SiLU (`dilation = ngram_size`, `kernel = 4`).
        let state_len = self.conv_kernel_size.saturating_sub(1) * self.conv_dilation;
        if state.conv_state.len() != state_len * hc_hidden {
            return Err(InferError::Shape(format!(
                "Qwen4PleState conv_state len {} != expected {}",
                state.conv_state.len(),
                state_len * hc_hidden
            )));
        }

        let mut combined = Vec::with_capacity((state_len + seq_len) * hc_hidden);
        combined.extend_from_slice(&state.conv_state);
        combined.extend_from_slice(&normed_vals);

        let k_len = self.conv_kernel_size;
        let dil = self.conv_dilation;
        let mut conv_out = vec![0.0f32; seq_len * hc_hidden];
        for t in 0..seq_len {
            let cur_idx = state_len + t;
            let dst_row = &mut conv_out[t * hc_hidden..(t + 1) * hc_hidden];
            for (c, dst_elem) in dst_row.iter_mut().enumerate() {
                let w_base = c * k_len;
                let mut acc = 0.0f64;
                for k in 0..k_len {
                    let src_row = cur_idx - (k_len - 1 - k) * dil;
                    acc += (self.conv1d_weight_f32[w_base + k] as f64)
                        * (combined[src_row * hc_hidden + c] as f64);
                }
                let silu = acc / (1.0 + (-acc).exp());
                *dst_elem = silu as f32;
            }
        }

        // Persist the last `state_len` rows of `combined` back into `state.conv_state`.
        if state_len > 0 {
            let keep_start = seq_len * hc_hidden;
            state
                .conv_state
                .copy_from_slice(&combined[keep_start..keep_start + state_len * hc_hidden]);
        }

        let conv_dev = backend.upload(&HostTensor::from_f32(
            vec![seq_len, hc_hidden],
            &conv_out,
            dt,
        )?)?;
        backend.add(&gated_dev, &conv_dev)
    }
}

fn decode_row_to_f32(raw: &[u8], dtype: DType, scale: f32, out: &mut [f32]) -> InferResult<()> {
    match dtype {
        DType::F8E4M3FN => {
            if raw.len() != out.len() {
                return Err(InferError::Shape(format!(
                    "PLE F8E4M3FN row bytes {} != elems {}",
                    raw.len(),
                    out.len()
                )));
            }
            for (dst, &b) in out.iter_mut().zip(raw.iter()) {
                *dst = f8e4m3fn_to_f32(b) * scale;
            }
        }
        DType::BF16 => {
            let (chunks, rem) = raw.as_chunks::<2>();
            if !rem.is_empty() || chunks.len() != out.len() {
                return Err(InferError::Shape(format!(
                    "PLE BF16 row bytes {} != 2 * elems {}",
                    raw.len(),
                    out.len()
                )));
            }
            for (dst, chunk) in out.iter_mut().zip(chunks.iter()) {
                *dst = half::bf16::from_le_bytes(*chunk).to_f32() * scale;
            }
        }
        DType::F16 => {
            let (chunks, rem) = raw.as_chunks::<2>();
            if !rem.is_empty() || chunks.len() != out.len() {
                return Err(InferError::Shape(format!(
                    "PLE F16 row bytes {} != 2 * elems {}",
                    raw.len(),
                    out.len()
                )));
            }
            for (dst, chunk) in out.iter_mut().zip(chunks.iter()) {
                *dst = half::f16::from_le_bytes(*chunk).to_f32() * scale;
            }
        }
        DType::F32 => {
            let (chunks, rem) = raw.as_chunks::<4>();
            if !rem.is_empty() || chunks.len() != out.len() {
                return Err(InferError::Shape(format!(
                    "PLE F32 row bytes {} != 4 * elems {}",
                    raw.len(),
                    out.len()
                )));
            }
            for (dst, chunk) in out.iter_mut().zip(chunks.iter()) {
                *dst = f32::from_le_bytes(*chunk) * scale;
            }
        }
        other => {
            return Err(InferError::DType(format!(
                "unsupported PLE embedding dtype {other:?}"
            )));
        }
    }
    Ok(())
}

fn load_optional_scalar_scale(
    loader: &mut SafetensorsLoader,
    emb_prefix: &str,
) -> InferResult<Option<f32>> {
    for suffix in ["weight_scale", "weight_scale_inv"] {
        let key = format!("{emb_prefix}.{suffix}");
        if loader.contains(&key) {
            let vals = loader.read_tensor_owned(&key)?.to_f32_vec()?;
            if let Some(&sc) = vals.first() {
                return Ok(Some(sc));
            }
        }
    }
    Ok(None)
}

fn collect_ple_shard_keys(
    loader: &SafetensorsLoader,
    emb_prefix: &str,
) -> InferResult<Vec<String>> {
    let shard_prefix = format!("{emb_prefix}.shard_");
    let mut numbered: Vec<(usize, String)> = Vec::new();
    for name in loader.tensor_names() {
        if let Some(rest) = name.strip_prefix(&shard_prefix) {
            if let Some(idx_str) = rest.strip_suffix(".weight") {
                if let Ok(idx) = idx_str.parse::<usize>() {
                    numbered.push((idx, name.clone()));
                }
            }
        }
    }
    if !numbered.is_empty() {
        numbered.sort_by_key(|(idx, _)| *idx);
        for (expected, (actual, _)) in numbered.iter().enumerate() {
            if *actual != expected {
                return Err(InferError::Weight(format!(
                    "non-contiguous PLE shard index: expected shard_{expected}, found shard_{actual}"
                )));
            }
        }
        return Ok(numbered.into_iter().map(|(_, k)| k).collect());
    }
    let single = format!("{emb_prefix}.weight");
    if loader.contains(&single) {
        return Ok(vec![single]);
    }
    Err(InferError::Weight(format!(
        "could not find PLE embedding under {emb_prefix}.weight or {shard_prefix}*.weight"
    )))
}

#[allow(clippy::too_many_arguments)]
fn load_ple_storage(
    loader: &mut SafetensorsLoader,
    shard_keys: &[String],
    head_dim: usize,
    fp8_scale: Option<f32>,
    backend: &dyn OpBackend,
    ple_mode: PlePlacementMode,
    max_hbm_bytes: Option<usize>,
    has_decryptor: bool,
) -> InferResult<Qwen4PleStorage> {
    let mut shards = Vec::with_capacity(shard_keys.len());
    let mut total_rows = 0usize;
    let mut common_dtype: Option<DType> = None;

    for key in shard_keys {
        let info = loader
            .tensor_info(key)
            .ok_or_else(|| InferError::Weight(format!("missing PLE shard info for {key}")))?;
        if info.shape.len() != 2 || info.shape[1] != head_dim {
            return Err(InferError::Shape(format!(
                "PLE shard {key} shape {:?} != [rows, {head_dim}]",
                info.shape
            )));
        }
        let num_rows = info.shape[0];
        if let Some(prev_dt) = common_dtype {
            if prev_dt != info.dtype {
                return Err(InferError::DType(format!(
                    "PLE shard {key} dtype {:?} mismatches prior shard dtype {prev_dt:?}",
                    info.dtype
                )));
            }
        } else {
            common_dtype = Some(info.dtype);
        }
        shards.push(PleShardDesc {
            file_path: info.file_path.clone(),
            data_offset: info.data_offset,
            start_row: total_rows,
            num_rows,
            dtype: info.dtype,
        });
        total_rows = total_rows.checked_add(num_rows).ok_or_else(|| {
            InferError::Shape("PLE total_rows overflow across shards".into())
        })?;
    }

    let shard_dtype = common_dtype.ok_or_else(|| {
        InferError::Weight("PLE shard list unexpectedly empty".into())
    })?;
    let compute_dtype = backend.compute_dtype();
    let compute_elem_bytes = compute_dtype.elem_size_bytes().unwrap_or(2);
    let hbm_bytes = total_rows
        .saturating_mul(head_dim)
        .saturating_mul(compute_elem_bytes);

    let effective_mode = match ple_mode {
        PlePlacementMode::Disk if has_decryptor => {
            eprintln!(
                "[velta WARN] --ple-mode disk incompatible with AEAD-encrypted weights; falling back to PinnedHost"
            );
            PlePlacementMode::Pinned
        }
        PlePlacementMode::Auto => {
            let hbm_cap = max_hbm_bytes.unwrap_or(AUTO_PLE_HBM_THRESHOLD_BYTES);
            if hbm_bytes <= hbm_cap {
                PlePlacementMode::Hbm
            } else if !has_decryptor {
                PlePlacementMode::Disk
            } else {
                PlePlacementMode::Pinned
            }
        }
        other => other,
    };

    match effective_mode {
        PlePlacementMode::Disk => Ok(Qwen4PleStorage::DiskMapped {
            shards,
            open_files: Arc::new(Mutex::new(HashMap::new())),
            total_rows,
            head_dim,
            fp8_scale,
        }),
        PlePlacementMode::Pinned => {
            let elem_bytes = shard_dtype.elem_size_bytes().ok_or_else(|| {
                InferError::DType(format!("PLE PinnedHost unsupported dtype {shard_dtype:?}"))
            })?;
            let row_bytes = head_dim
                .checked_mul(elem_bytes)
                .ok_or_else(|| InferError::Shape("PLE PinnedHost row_bytes overflow".into()))?;
            let mut host_shards = Vec::with_capacity(shard_keys.len());
            for (key, desc) in shard_keys.iter().zip(shards.iter()) {
                let expected_bytes = desc.num_rows.checked_mul(row_bytes).ok_or_else(|| {
                    InferError::Shape(format!("PLE shard {key} byte size overflow"))
                })?;
                let (_, bytes) = loader.read_tensor_into_scratch(key)?;
                if bytes.len() != expected_bytes {
                    return Err(InferError::Shape(format!(
                        "PLE shard {key} byte len {} != expected {expected_bytes} (rows={}, head_dim={head_dim}, dtype={shard_dtype:?})",
                        bytes.len(),
                        desc.num_rows
                    )));
                }
                host_shards.push((desc.start_row, desc.num_rows, bytes.to_vec()));
            }
            Ok(Qwen4PleStorage::PinnedHost {
                shards: host_shards,
                num_rows: total_rows,
                head_dim,
                dtype: shard_dtype,
                fp8_scale,
            })
        }
        PlePlacementMode::Hbm | PlePlacementMode::Auto => {
            let elem_bytes = shard_dtype.elem_size_bytes().ok_or_else(|| {
                InferError::DType(format!("PLE HBM unsupported shard dtype {shard_dtype:?}"))
            })?;
            let table = backend.alloc_weight(&[total_rows, head_dim], compute_dtype)?;
            let scale = fp8_scale.unwrap_or(1.0);
            let mut row_off = 0usize;
            for (key, desc) in shard_keys.iter().zip(shards.iter()) {
                let shard_elems = desc.num_rows.checked_mul(head_dim).ok_or_else(|| {
                    InferError::Shape(format!("PLE shard {key} element count overflow"))
                })?;
                let expected_bytes = shard_elems.checked_mul(elem_bytes).ok_or_else(|| {
                    InferError::Shape(format!("PLE shard {key} byte length overflow"))
                })?;
                let shard_host = loader.read_tensor_owned(key)?;
                if shard_host.data.len() != expected_bytes {
                    return Err(InferError::Shape(format!(
                        "PLE shard {key} byte len {} != expected {expected_bytes}",
                        shard_host.data.len()
                    )));
                }
                let upload_host = if shard_dtype == DType::F8E4M3FN || fp8_scale.is_some() {
                    let mut f32_vals = vec![0.0f32; shard_elems];
                    decode_row_to_f32(&shard_host.data, shard_dtype, scale, &mut f32_vals)?;
                    HostTensor::from_f32(vec![desc.num_rows, head_dim], &f32_vals, compute_dtype)?
                } else {
                    shard_host.into_dtype(compute_dtype)?
                };
                let dst_off = row_off.checked_mul(head_dim).ok_or_else(|| {
                    InferError::Shape("PLE HBM row upload offset overflow".into())
                })?;
                backend.upload_into_slice(&table, dst_off, &upload_host)?;
                row_off += desc.num_rows;
            }
            Ok(Qwen4PleStorage::HbmResident {
                table,
                fp8_scale: None,
                num_rows: total_rows,
                head_dim,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{f32_to_f8e4m3fn, max_abs_err};
    use crate::weights::write_safetensors;

    fn det_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
                / ((1u64 << 53) as f64);
            vals.push(((u as f32) * 2.0 - 1.0) * scale);
        }
        vals
    }

    #[test]
    fn qwen4_ple_hbm_pinned_disk_sharded_fp8_exact_parity_and_prefill_vs_decode() {
        let dir = std::env::temp_dir().join(format!("velta_ple_qwen4_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab_size = 64usize;
        let hidden_size = 8usize;
        let hc_count = 4usize;
        let hc_hidden = hc_count * hidden_size;
        let ngram_size = 3usize;
        let heads_per_ngram = 2usize;
        let ngram_heads = (ngram_size - 1) * heads_per_ngram; // 4
        let head_dim = 4usize;
        let ple_embed_dim = ngram_heads * head_dim; // 16
        let ngram_vocab_size_base = 17usize;
        let divisor = 8usize;
        let conv_k = 4usize;
        let eos_id = 63u32;

        let ple_cfg = Qwen4PleConfig {
            vocab_size,
            hidden_size,
            hc_count,
            ple_embed_dim,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: divisor,
            ple_conv_kernel_size: conv_k,
            seed: 1234,
            ple_layer_index: 0,
            eos_token_id: eos_id,
            rms_norm_eps: 1e-6,
        };

        let (_, _, total_vocab) = build_head_vocab_and_offsets(ngram_vocab_size_base, 0, ngram_heads);
        let padded_vocab = total_vocab.div_ceil(divisor) * divisor;
        // Split padded_vocab into 3 FP8 E4M3FN shards with a non-trivial scalar weight_scale!
        let fp8_scale = 0.125f32;
        let raw_table_f32 = det_vals(padded_vocab * head_dim, 77, 4.0);
        let fp8_bytes: Vec<u8> = raw_table_f32.iter().map(|&v| f32_to_f8e4m3fn(v)).collect();

        let s0_rows = padded_vocab / 3;
        let s1_rows = padded_vocab / 3;
        let s2_rows = padded_vocab - s0_rows - s1_rows;

        let base = "model.layers.1.ple";
        let owned: Vec<(String, HostTensor)> = vec![
            (
                format!("{base}.ple_embedding.ngram_embedding.shard_0.weight"),
                HostTensor::from_raw(
                    vec![s0_rows, head_dim],
                    DType::F8E4M3FN,
                    fp8_bytes[0..s0_rows * head_dim].to_vec(),
                )
                .unwrap(),
            ),
            (
                format!("{base}.ple_embedding.ngram_embedding.shard_1.weight"),
                HostTensor::from_raw(
                    vec![s1_rows, head_dim],
                    DType::F8E4M3FN,
                    fp8_bytes[s0_rows * head_dim..(s0_rows + s1_rows) * head_dim].to_vec(),
                )
                .unwrap(),
            ),
            (
                format!("{base}.ple_embedding.ngram_embedding.shard_2.weight"),
                HostTensor::from_raw(
                    vec![s2_rows, head_dim],
                    DType::F8E4M3FN,
                    fp8_bytes[(s0_rows + s1_rows) * head_dim..].to_vec(),
                )
                .unwrap(),
            ),
            (
                format!("{base}.ple_embedding.ngram_embedding.weight_scale"),
                HostTensor::from_f32(vec![1], &[fp8_scale], DType::F32).unwrap(),
            ),
            (
                format!("{base}.key_proj.weight"),
                HostTensor::from_f32(
                    vec![hc_hidden, ple_embed_dim],
                    &det_vals(hc_hidden * ple_embed_dim, 10, 0.25),
                    DType::F32,
                )
                .unwrap(),
            ),
            (
                format!("{base}.value_proj.weight"),
                HostTensor::from_f32(
                    vec![hidden_size, ple_embed_dim],
                    &det_vals(hidden_size * ple_embed_dim, 11, 0.25),
                    DType::F32,
                )
                .unwrap(),
            ),
            (
                format!("{base}.norm_key.weight"),
                HostTensor::from_f32(vec![hc_hidden], &det_vals(hc_hidden, 12, 0.2), DType::F32)
                    .unwrap(),
            ),
            (
                format!("{base}.norm_query.weight"),
                HostTensor::from_f32(vec![hc_hidden], &det_vals(hc_hidden, 13, 0.2), DType::F32)
                    .unwrap(),
            ),
            (
                format!("{base}.norm_conv.weight"),
                HostTensor::from_f32(vec![hc_hidden], &det_vals(hc_hidden, 14, 0.2), DType::F32)
                    .unwrap(),
            ),
            (
                format!("{base}.conv1d.weight"),
                HostTensor::from_f32(
                    vec![hc_hidden, 1, conv_k],
                    &det_vals(hc_hidden * conv_k, 15, 0.25),
                    DType::F32,
                )
                .unwrap(),
            ),
        ];

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

        let backend = CpuMockBackend::new(DType::F32);
        let qcfg = QuantConfig::default();

        let mut l1 = SafetensorsLoader::open(&dir).unwrap();
        let ple_hbm = Qwen4PleLayer::load_from_loader(
            &mut l1,
            base,
            &ple_cfg,
            &backend,
            &qcfg,
            None,
            None,
            PlePlacementMode::Hbm,
            None,
            false,
        )
        .unwrap();
        assert_eq!(ple_hbm.storage.placement_label(), "HBM");

        let mut l2 = SafetensorsLoader::open(&dir).unwrap();
        let ple_pin = Qwen4PleLayer::load_from_loader(
            &mut l2,
            base,
            &ple_cfg,
            &backend,
            &qcfg,
            None,
            None,
            PlePlacementMode::Pinned,
            None,
            false,
        )
        .unwrap();
        assert_eq!(ple_pin.storage.placement_label(), "PinnedHost");

        let mut l3 = SafetensorsLoader::open(&dir).unwrap();
        let ple_disk = Qwen4PleLayer::load_from_loader(
            &mut l3,
            base,
            &ple_cfg,
            &backend,
            &qcfg,
            None,
            None,
            PlePlacementMode::Disk,
            None,
            false,
        )
        .unwrap();
        assert_eq!(ple_disk.storage.placement_label(), "DiskMapped");

        // Sequence of 14 tokens (> dilation*kernel_minus_1 = 9) WITH mid-sequence EOS to exercise
        // BOTH `_shift_right_ignore_eos` segment reset AND dilated conv1d state boundary!
        let seq: Vec<u32> = vec![5, 12, 3, 21, 9, eos_id, 7, 14, 2, 19, 28, 4, 11, 30];
        let x_all = det_vals(seq.len() * hc_hidden, 99, 0.5);
        let x_dev = backend
            .upload(&HostTensor::from_f32(vec![seq.len(), hc_hidden], &x_all, DType::F32).unwrap())
            .unwrap();

        // 1. Full prefill across all 3 storage modes MUST be 100% bit-exact identical!
        let mut st_hbm = ple_hbm.new_state();
        let mut st_pin = ple_pin.new_state();
        let mut st_disk = ple_disk.new_state();
        let y_hbm = backend
            .download(&ple_hbm.forward(&backend, &x_dev, &seq, &mut st_hbm).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let y_pin = backend
            .download(&ple_pin.forward(&backend, &x_dev, &seq, &mut st_pin).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let y_disk = backend
            .download(&ple_disk.forward(&backend, &x_dev, &seq, &mut st_disk).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        assert_eq!(max_abs_err(&y_hbm, &y_pin), 0.0, "HBM vs PinnedHost mismatch");
        assert_eq!(max_abs_err(&y_hbm, &y_disk), 0.0, "HBM vs DiskMapped mismatch");

        // 2. Step-by-step S=1 decode via DiskMapped MUST match full prefill bit-for-bit!
        let mut st_step = ple_disk.new_state();
        let mut y_step_all = Vec::with_capacity(y_disk.len());
        for t in 0..seq.len() {
            let x_t = backend
                .upload(
                    &HostTensor::from_f32(
                        vec![1, hc_hidden],
                        &x_all[t * hc_hidden..(t + 1) * hc_hidden],
                        DType::F32,
                    )
                    .unwrap(),
                )
                .unwrap();
            let y_t = backend
                .download(
                    &ple_disk
                        .forward(&backend, &x_t, &seq[t..t + 1], &mut st_step)
                        .unwrap(),
                )
                .unwrap()
                .to_f32_vec()
                .unwrap();
            y_step_all.extend_from_slice(&y_t);
        }
        assert!(
            max_abs_err(&y_disk, &y_step_all) < 1e-6,
            "PLE prefill vs step-by-step decode err={}",
            max_abs_err(&y_disk, &y_step_all)
        );
        assert_eq!(st_disk.prev_tokens, st_step.prev_tokens);
        assert!(max_abs_err(&st_disk.conv_state, &st_step.conv_state) < 1e-6);

        // 3. Invalid vocab_sizes (<= 0) and negative offsets must return Err instead of panicking.
        assert!(compute_qwen4_ngram_ids(&[1, 2], &[], 0, 2, 1, &[1, 3], &[0], &[0]).is_err());
        assert!(compute_qwen4_ngram_ids(&[1, 2], &[], 0, 2, 1, &[1, 3], &[-5], &[0]).is_err());
        assert!(compute_qwen4_ngram_ids(&[1, 2], &[], 0, 2, 1, &[1, 3], &[7], &[-1]).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
