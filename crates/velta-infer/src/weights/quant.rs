use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::core::backend::{
    BackendTensor, Fp8BlockLinearData, LinearWeight, Mxfp4LinearData, OpBackend, QuantLinearData,
};
use crate::core::offload::{
    align_up_256, PackedExpertDesc, PackedLinearDesc, PackedTensorSlice, PinnedExpertWeights,
};
use crate::core::tensor::{
    e8m0_to_f32, f4e2m1_to_f32, f8e4m3fn_to_f32, pack_signed_i4, unpack_f4e2m1_pair,
    unpack_signed_i4, DType, HostTensor,
};
use crate::error::{InferError, InferResult};

static WARNED_FP8_LOAD_DEQUANT: AtomicBool = AtomicBool::new(false);
static WARNED_MXFP4_LOAD_DEQUANT: AtomicBool = AtomicBool::new(false);

const CACHE_MAGIC: &[u8; 8] = b"VW4C0001";
const STREAM_TRANSPOSE_THRESHOLD_BYTES: usize = 64 * 1024 * 1024; // 64 MiB

/// Quantization scheme applied during weight loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    None,
    W4A16Symmetric,
    W4A16Asymmetric,
    W8A16Symmetric,
}

impl QuantScheme {
    pub fn to_tag(self) -> u8 {
        match self {
            QuantScheme::None => 0,
            QuantScheme::W4A16Symmetric => 1,
            QuantScheme::W4A16Asymmetric => 2,
            QuantScheme::W8A16Symmetric => 3,
        }
    }

    pub fn from_tag(tag: u8) -> InferResult<Self> {
        match tag {
            0 => Ok(QuantScheme::None),
            1 => Ok(QuantScheme::W4A16Symmetric),
            2 => Ok(QuantScheme::W4A16Asymmetric),
            3 => Ok(QuantScheme::W8A16Symmetric),
            _ => Err(InferError::Weight(format!(
                "invalid quant scheme tag: {tag}"
            ))),
        }
    }
}

/// Configuration for on-the-fly/cached weight quantization.
#[derive(Debug, Clone)]
pub struct QuantConfig {
    pub scheme: QuantScheme,
    /// Must be `0` (per-channel) or a positive multiple of `32` (CANN `antiquantGroupSize` contract).
    pub group_size: usize,
    pub cache_path: Option<PathBuf>,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            scheme: QuantScheme::None,
            group_size: 128,
            cache_path: None,
        }
    }
}

/// Sensitive-layer BF16 protection policy.
///
/// NEVER quantize:
/// - `embed_tokens`, `lm_head`
/// - any normalization layer (`norm`, `q_norm`, `k_norm`, `input_layernorm`, `post_attention_layernorm`)
/// - `conv1d`
/// - routing/SSM gate tensors (`gate` segment such as MoE `mlp.gate.weight`, `shared_expert_gate`, `router`, `in_proj_a`, `in_proj_b`)
/// - `a_log` / `A_log`, `dt_bias`
/// - biases (`*.bias`)
///
/// NOTE: Dense SwiGLU `mlp.gate_proj.weight` IS a large projection matrix and IS eligible for quantization.
pub fn should_quantize_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("embed_tokens")
        || lower.contains("lm_head")
        || lower.contains("norm")
        || lower.contains("conv1d")
        || lower.contains("a_log")
        || lower.contains("dt_bias")
        || lower.contains("router")
        || lower.ends_with(".bias")
    {
        return false;
    }

    for seg in lower.split('.') {
        if seg == "gate" || seg == "shared_expert_gate" || seg == "in_proj_a" || seg == "in_proj_b"
        {
            return false;
        }
    }
    true
}

/// Host-side representation of a per-group quantized `[K, N]` linear weight.
#[derive(Debug, Clone)]
pub struct QuantizedLinearHost {
    /// Packed `I4` (`[K, N]`, 2 values/byte) or `I8` (`[K, N]`).
    pub weight_kn: HostTensor,
    /// Per-group scale `[num_groups, N]` in compute dtype.
    pub scale: HostTensor,
    /// Optional per-group offset `[num_groups, N]` (`w_hat = (w + offset) * scale`).
    pub offset: Option<HostTensor>,
    /// `0` denotes per-channel (`num_groups = 1`); otherwise positive multiple of 32.
    pub group_size: usize,
    pub in_features: usize,
    pub out_features: usize,
}

/// Validate `group_size` against CANN 9.2.1 `aclnnWeightQuantBatchMatmulV2/V3` rules:
/// MUST be `0` (per-channel) or a positive multiple of `32` that divides `k`.
/// Returns `(stored_group_size, effective_group_len)`.
pub fn validate_group_size(k: usize, requested: usize) -> InferResult<(usize, usize)> {
    if k == 0 {
        return Err(InferError::Weight("cannot quantize matrix with K=0".into()));
    }
    if requested == 0 {
        return Ok((0, k));
    }
    if !requested.is_multiple_of(32) {
        return Err(InferError::Weight(format!(
            "invalid W4A16 group_size={requested}: CANN requires 0 (per-channel) or a positive multiple of 32"
        )));
    }
    if k >= requested && k.is_multiple_of(requested) {
        return Ok((requested, requested));
    }
    // If K is smaller than requested (or not divisible by e.g. 128), try smaller 32-multiples or fall back to per-channel (0).
    for &cand in &[128usize, 64, 32] {
        if cand <= requested && k >= cand && k.is_multiple_of(cand) {
            return Ok((cand, cand));
        }
    }
    if k.is_multiple_of(32) {
        Ok((32, 32))
    } else {
        // Per-channel (group_size = 0) works for any K.
        Ok((0, k))
    }
}

/// Quantize a contiguous `[K, N]` dense `HostTensor` along `K` into per-group W4A16/W8A16.
///
/// Quantizes `scale` (and `offset` for asymmetric W4A16) into `scale_dtype` BEFORE computing
/// integer codes `q`, clamps zero into `[min_v, max_v]` for asymmetric quantization to prevent
/// zero-point drift/overflow, and rejects odd `N` for packed `DType::I4`.
pub fn quantize_linear_kn(
    weight_kn: &HostTensor,
    scheme: QuantScheme,
    requested_group_size: usize,
    scale_dtype: DType,
) -> InferResult<QuantizedLinearHost> {
    if weight_kn.shape.len() != 2 {
        return Err(InferError::Shape(format!(
            "quantize_linear_kn requires 2D [K, N], got {:?}",
            weight_kn.shape
        )));
    }
    let k = weight_kn.shape[0];
    let n = weight_kn.shape[1];
    if matches!(
        scheme,
        QuantScheme::W4A16Symmetric | QuantScheme::W4A16Asymmetric
    ) && !n.is_multiple_of(2)
    {
        return Err(InferError::Weight(format!(
            "packed INT4 requires even out_features N, got N={n}"
        )));
    }

    let (stored_group_size, eff_group) = validate_group_size(k, requested_group_size)?;
    let num_groups = k / eff_group;
    let w_f32 = weight_kn.to_f32_vec()?;

    let mut scales = vec![0.0f32; num_groups * n];
    let mut offsets_opt = if matches!(scheme, QuantScheme::W4A16Asymmetric) {
        Some(vec![0.0f32; num_groups * n])
    } else {
        None
    };

    let mut q_vals = vec![0i8; k * n];

    for g in 0..num_groups {
        let k_start = g * eff_group;
        let k_end = k_start + eff_group;
        for col in 0..n {
            match scheme {
                QuantScheme::W4A16Symmetric => {
                    let mut max_abs = 0.0f32;
                    for row in k_start..k_end {
                        let v = w_f32[row * n + col].abs();
                        if v > max_abs {
                            max_abs = v;
                        }
                    }
                    let raw_scale = if max_abs < 1e-12 { 1.0 } else { max_abs / 7.0 };
                    let mut scale_q = scale_dtype.round_f32(raw_scale);
                    if !scale_q.is_finite() || scale_q.abs() < 1e-7 {
                        scale_q = 1.0;
                    }
                    scales[g * n + col] = scale_q;
                    let inv = 1.0 / scale_q;
                    for row in k_start..k_end {
                        let q = (w_f32[row * n + col] * inv).round().clamp(-7.0, 7.0) as i8;
                        q_vals[row * n + col] = q;
                    }
                }
                QuantScheme::W4A16Asymmetric => {
                    let mut min_v = 0.0f32;
                    let mut max_v = 0.0f32;
                    for row in k_start..k_end {
                        let v = w_f32[row * n + col];
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                    let range = max_v - min_v;
                    let raw_scale = if range < 1e-12 { 1.0 } else { range / 15.0 };
                    let mut scale_q = scale_dtype.round_f32(raw_scale);
                    if !scale_q.is_finite() || scale_q.abs() < 1e-7 {
                        scale_q = 1.0;
                    }
                    // CANN formula: w_hat = (q + offset_q) * scale_q, q in [-8, 7].
                    // With min_v <= 0 <= max_v, offset_q is strictly bounded within [-8, +8].
                    let raw_offset = (min_v / scale_q) + 8.0;
                    let mut offset_q = scale_dtype.round_f32(raw_offset);
                    if !offset_q.is_finite() {
                        offset_q = 0.0;
                    }
                    scales[g * n + col] = scale_q;
                    if let Some(ref mut offs) = offsets_opt {
                        offs[g * n + col] = offset_q;
                    }
                    let inv = 1.0 / scale_q;
                    for row in k_start..k_end {
                        let q = (w_f32[row * n + col] * inv - offset_q)
                            .round()
                            .clamp(-8.0, 7.0) as i8;
                        q_vals[row * n + col] = q;
                    }
                }
                QuantScheme::W8A16Symmetric => {
                    let mut max_abs = 0.0f32;
                    for row in k_start..k_end {
                        let v = w_f32[row * n + col].abs();
                        if v > max_abs {
                            max_abs = v;
                        }
                    }
                    let raw_scale = if max_abs < 1e-12 { 1.0 } else { max_abs / 127.0 };
                    let mut scale_q = scale_dtype.round_f32(raw_scale);
                    if !scale_q.is_finite() || scale_q.abs() < 1e-7 {
                        scale_q = 1.0;
                    }
                    scales[g * n + col] = scale_q;
                    let inv = 1.0 / scale_q;
                    for row in k_start..k_end {
                        let q = (w_f32[row * n + col] * inv)
                            .round()
                            .clamp(-127.0, 127.0) as i8;
                        q_vals[row * n + col] = q;
                    }
                }
                QuantScheme::None => {
                    return Err(InferError::Weight(
                        "quantize_linear_kn called with QuantScheme::None".into(),
                    ))
                }
            }
        }
    }

    let q_tensor = match scheme {
        QuantScheme::W4A16Symmetric | QuantScheme::W4A16Asymmetric => {
            let total = k * n;
            let mut packed = vec![0u8; total.div_ceil(2)];
            for i in (0..total).step_by(2) {
                let a = q_vals[i];
                let b = if i + 1 < total { q_vals[i + 1] } else { 0 };
                packed[i / 2] = pack_signed_i4(a, b);
            }
            HostTensor::from_raw(vec![k, n], DType::I4, packed)?
        }
        QuantScheme::W8A16Symmetric => HostTensor::from_i8(vec![k, n], &q_vals)?,
        QuantScheme::None => unreachable!(),
    };

    let scale_tensor = HostTensor::from_f32(vec![num_groups, n], &scales, scale_dtype)?;
    let offset_tensor = match offsets_opt {
        Some(offs) => Some(HostTensor::from_f32(vec![num_groups, n], &offs, scale_dtype)?),
        None => None,
    };

    Ok(QuantizedLinearHost {
        weight_kn: q_tensor,
        scale: scale_tensor,
        offset: offset_tensor,
        group_size: stored_group_size,
        in_features: k,
        out_features: n,
    })
}

/// Dequantize a `QuantizedLinearHost` back to `Vec<f32>` `[K, N]` for accuracy verification.
pub fn dequantize_linear_kn(q: &QuantizedLinearHost) -> InferResult<Vec<f32>> {
    let k = q.in_features;
    let n = q.out_features;
    let eff_group = if q.group_size == 0 { k } else { q.group_size };
    let scales = q.scale.to_f32_vec()?;
    let offsets = match &q.offset {
        Some(o) => Some(o.to_f32_vec()?),
        None => None,
    };
    let is_i4 = q.weight_kn.dtype == DType::I4;
    let mut out = vec![0.0f32; k * n];
    for row in 0..k {
        let g = row / eff_group;
        for col in 0..n {
            let idx = row * n + col;
            let qv = if is_i4 {
                let byte = q.weight_kn.data[idx / 2];
                let nib = if idx.is_multiple_of(2) {
                    byte & 0x0F
                } else {
                    byte >> 4
                };
                unpack_signed_i4(nib) as f32
            } else {
                (q.weight_kn.data[idx] as i8) as f32
            };
            let off = offsets.as_ref().map_or(0.0, |v| v[g * n + col]);
            out[idx] = (qv + off) * scales[g * n + col];
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct CacheEntryLoc {
    k: usize,
    n: usize,
    group_size: usize,
    w_dtype: DType,
    w_offset: u64,
    w_len: usize,
    s_dtype: DType,
    s_offset: u64,
    s_len: usize,
    o_offset: Option<(u64, usize)>,
}

/// Streaming reader for `.velta-w4` disk cache keeping ONLY a tiny file-offset index in RAM.
pub struct QuantCacheReader {
    pub scheme: QuantScheme,
    pub group_size: usize,
    file: File,
    index: HashMap<String, CacheEntryLoc>,
}

impl QuantCacheReader {
    pub fn open(path: &Path) -> InferResult<Self> {
        let mut f = File::open(path)?;
        let mut r = BufReader::new(&mut f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CACHE_MAGIC {
            return Err(InferError::Weight(format!(
                "invalid .velta-w4 cache magic in {}",
                path.display()
            )));
        }
        let scheme = QuantScheme::from_tag(read_u8(&mut r)?)?;
        let group_size = read_u32(&mut r)? as usize;
        let num_entries = read_u32(&mut r)? as usize;

        let mut index = HashMap::with_capacity(num_entries);
        for _ in 0..num_entries {
            let name_len = read_u32(&mut r)? as usize;
            let mut name_buf = vec![0u8; name_len];
            r.read_exact(&mut name_buf)?;
            let name = String::from_utf8(name_buf)
                .map_err(|e| InferError::Weight(format!("invalid UTF-8 cache key: {e}")))?;
            let k = read_u32(&mut r)? as usize;
            let n = read_u32(&mut r)? as usize;
            let entry_gs = read_u32(&mut r)? as usize;
            let w_dtype = DType::from_tag(read_u8(&mut r)?)?;
            let w_len = read_u64(&mut r)? as usize;
            let w_offset = r.stream_position()?;
            r.seek(SeekFrom::Current(w_len as i64))?;

            let s_dtype = DType::from_tag(read_u8(&mut r)?)?;
            let s_len = read_u64(&mut r)? as usize;
            let s_offset = r.stream_position()?;
            r.seek(SeekFrom::Current(s_len as i64))?;

            let has_off = read_u8(&mut r)? != 0;
            let o_offset = if has_off {
                let o_len = read_u64(&mut r)? as usize;
                let off_pos = r.stream_position()?;
                r.seek(SeekFrom::Current(o_len as i64))?;
                Some((off_pos, o_len))
            } else {
                None
            };

            index.insert(
                name,
                CacheEntryLoc {
                    k,
                    n,
                    group_size: entry_gs,
                    w_dtype,
                    w_offset,
                    w_len,
                    s_dtype,
                    s_offset,
                    s_len,
                    o_offset,
                },
            );
        }
        drop(r);

        Ok(Self {
            scheme,
            group_size,
            file: f,
            index,
        })
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Stream a single quantized entry from disk into a transient `QuantizedLinearHost`.
    pub fn read_entry(&mut self, name: &str) -> InferResult<Option<QuantizedLinearHost>> {
        let Some(loc) = self.index.get(name).cloned() else {
            return Ok(None);
        };
        let eff_group = if loc.group_size == 0 {
            loc.k
        } else {
            loc.group_size
        };
        let num_groups = loc.k / eff_group;

        self.file.seek(SeekFrom::Start(loc.w_offset))?;
        let mut w_data = vec![0u8; loc.w_len];
        self.file.read_exact(&mut w_data)?;

        self.file.seek(SeekFrom::Start(loc.s_offset))?;
        let mut s_data = vec![0u8; loc.s_len];
        self.file.read_exact(&mut s_data)?;

        let offset = match loc.o_offset {
            Some((o_pos, o_len)) => {
                self.file.seek(SeekFrom::Start(o_pos))?;
                let mut o_data = vec![0u8; o_len];
                self.file.read_exact(&mut o_data)?;
                Some(HostTensor::from_raw(
                    vec![num_groups, loc.n],
                    loc.s_dtype,
                    o_data,
                )?)
            }
            None => None,
        };

        Ok(Some(QuantizedLinearHost {
            weight_kn: HostTensor::from_raw(vec![loc.k, loc.n], loc.w_dtype, w_data)?,
            scale: HostTensor::from_raw(vec![num_groups, loc.n], loc.s_dtype, s_data)?,
            offset,
            group_size: loc.group_size,
            in_features: loc.k,
            out_features: loc.n,
        }))
    }
}

/// Atomic streaming writer for `.velta-w4` disk cache writing each quantized weight directly to
/// `<path>.tmp`, deleting `<path>.tmp` on premature drop, and atomically renaming to `<path>`
/// only after flushing & patching the entry count in [`QuantCacheWriter::finish`].
pub struct QuantCacheWriter {
    final_path: PathBuf,
    tmp_path: PathBuf,
    writer: Option<BufWriter<File>>,
    count: u32,
    finished: bool,
}

impl QuantCacheWriter {
    pub fn create(path: &Path, scheme: QuantScheme, group_size: usize) -> InferResult<Self> {
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);

        let mut writer = BufWriter::new(File::create(&tmp_path)?);
        writer.write_all(CACHE_MAGIC)?;
        writer.write_all(&[scheme.to_tag()])?;
        writer.write_all(&(group_size as u32).to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?; // patched on finish()
        Ok(Self {
            final_path: path.to_path_buf(),
            tmp_path,
            writer: Some(writer),
            count: 0,
            finished: false,
        })
    }

    pub fn write_entry(&mut self, name: &str, q: &QuantizedLinearHost) -> InferResult<()> {
        let w = self
            .writer
            .as_mut()
            .ok_or_else(|| InferError::Weight("QuantCacheWriter already finished".into()))?;
        let nb = name.as_bytes();
        w.write_all(&(nb.len() as u32).to_le_bytes())?;
        w.write_all(nb)?;
        w.write_all(&(q.in_features as u32).to_le_bytes())?;
        w.write_all(&(q.out_features as u32).to_le_bytes())?;
        w.write_all(&(q.group_size as u32).to_le_bytes())?;
        w.write_all(&[q.weight_kn.dtype.to_tag()])?;
        w.write_all(&(q.weight_kn.data.len() as u64).to_le_bytes())?;
        w.write_all(&q.weight_kn.data)?;
        w.write_all(&[q.scale.dtype.to_tag()])?;
        w.write_all(&(q.scale.data.len() as u64).to_le_bytes())?;
        w.write_all(&q.scale.data)?;
        if let Some(ref off) = q.offset {
            w.write_all(&[1u8])?;
            w.write_all(&(off.data.len() as u64).to_le_bytes())?;
            w.write_all(&off.data)?;
        } else {
            w.write_all(&[0u8])?;
        }
        self.count += 1;
        Ok(())
    }

    pub fn finish(mut self) -> InferResult<()> {
        let Some(mut w) = self.writer.take() else {
            self.finished = true;
            return Ok(());
        };
        w.flush()?;
        let mut file = w.into_inner().map_err(|e| InferError::Io(e.into_error()))?;
        if self.count == 0 {
            drop(file);
            let _ = std::fs::remove_file(&self.tmp_path);
            self.finished = true;
            return Ok(());
        }
        // Patch num_entries at byte offset 8 (magic) + 1 (scheme) + 4 (group_size) = 13
        file.seek(SeekFrom::Start(13))?;
        file.write_all(&self.count.to_le_bytes())?;
        file.flush()?;
        file.sync_all()?;
        drop(file);

        // Windows rename fails if destination already exists; remove old cache cleanly first.
        if self.final_path.exists() {
            let _ = std::fs::remove_file(&self.final_path);
        }
        std::fs::rename(&self.tmp_path, &self.final_path)?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for QuantCacheWriter {
    fn drop(&mut self) {
        if !self.finished {
            // Close file handle before unlinking `.tmp` (required on Windows).
            drop(self.writer.take());
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

/// Streaming read-or-write `.velta-w4` cache handle used during model loading.
pub enum QuantCacheSession {
    Read(QuantCacheReader),
    Write(QuantCacheWriter),
}

impl QuantCacheSession {
    pub fn open_for_config(cfg: &QuantConfig) -> InferResult<Option<Self>> {
        if cfg.scheme == QuantScheme::None {
            return Ok(None);
        }
        let Some(ref path) = cfg.cache_path else {
            return Ok(None);
        };
        if path.is_file() {
            let reader = QuantCacheReader::open(path)?;
            if reader.scheme == cfg.scheme && reader.group_size == cfg.group_size {
                return Ok(Some(QuantCacheSession::Read(reader)));
            }
        }
        let writer = QuantCacheWriter::create(path, cfg.scheme, cfg.group_size)?;
        Ok(Some(QuantCacheSession::Write(writer)))
    }

    pub fn finish(self) -> InferResult<()> {
        match self {
            QuantCacheSession::Read(_) => Ok(()),
            QuantCacheSession::Write(w) => w.finish(),
        }
    }
}

/// Upload a 2D `[N, K]` host weight into contiguous `[K, N]` device weight memory.
///
/// For large matrices (`>= 64 MiB`, e.g. 9B/27B `embed_tokens` / `lm_head`), streams
/// `[strip_k, N]` horizontal strips directly to HBM via `upload_into_slice` (`h2d_at`) so
/// Host RAM never holds a second multi-GB transposed copy!
pub fn upload_transposed_2d_streaming(
    backend: &dyn OpBackend,
    weight_nk: &HostTensor,
    target_dtype: DType,
) -> InferResult<BackendTensor> {
    if weight_nk.shape.len() != 2 {
        return Err(InferError::Shape(format!(
            "upload_transposed_2d_streaming expects 2D [N, K], got {:?}",
            weight_nk.shape
        )));
    }
    let n = weight_nk.shape[0];
    let k = weight_nk.shape[1];
    let elem_bytes = target_dtype.elem_size_bytes().ok_or_else(|| {
        InferError::DType("upload_transposed_2d_streaming unsupported for packed I4".into())
    })?;
    let total_bytes = n * k * elem_bytes;

    if total_bytes < STREAM_TRANSPOSE_THRESHOLD_BYTES {
        let w_kn = if weight_nk.dtype == target_dtype {
            weight_nk.transpose_2d()?
        } else {
            weight_nk.cast_to(target_dtype)?.transpose_2d()?
        };
        return backend.upload_matmul_weight(&w_kn);
    }

    // Streaming stripped transpose: gather `strip_k` rows of `[K, N]` at a time (<= ~16 MiB)
    let dst = backend.alloc_matmul_weight(&[k, n], target_dtype)?;
    let strip_k = (16 * 1024 * 1024 / (n * elem_bytes).max(1)).clamp(1, k.min(256));

    if weight_nk.dtype == target_dtype {
        let mut strip_buf = vec![0u8; strip_k * n * elem_bytes];
        let mut k0 = 0usize;
        while k0 < k {
            let cur_k = (k - k0).min(strip_k);
            let cur_bytes = cur_k * n * elem_bytes;
            for r in 0..n {
                let src_row = r * k;
                for dk in 0..cur_k {
                    let s = (src_row + k0 + dk) * elem_bytes;
                    let d = (dk * n + r) * elem_bytes;
                    strip_buf[d..d + elem_bytes].copy_from_slice(&weight_nk.data[s..s + elem_bytes]);
                }
            }
            let chunk = HostTensor::from_raw(
                vec![cur_k, n],
                target_dtype,
                strip_buf[..cur_bytes].to_vec(),
            )?;
            backend.upload_into_slice(&dst, k0 * n, &chunk)?;
            k0 += cur_k;
        }
    } else {
        // Different source dtype: decode once into f32 strip-by-strip.
        let src_f32 = weight_nk.to_f32_vec()?;
        let mut strip_vals = vec![0.0f32; strip_k * n];
        let mut k0 = 0usize;
        while k0 < k {
            let cur_k = (k - k0).min(strip_k);
            for r in 0..n {
                let src_row = r * k;
                for dk in 0..cur_k {
                    strip_vals[dk * n + r] = src_f32[src_row + k0 + dk];
                }
            }
            let chunk = HostTensor::from_f32(
                vec![cur_k, n],
                &strip_vals[..cur_k * n],
                target_dtype,
            )?;
            backend.upload_into_slice(&dst, k0 * n, &chunk)?;
            k0 += cur_k;
        }
    }

    backend.finalize_matmul_weight(dst)
}

/// Convert a HuggingFace `[N, K]` linear weight (plus optional bias `[N]`) into an
/// uploaded `LinearWeight` in `[K, N]` layout, honoring `should_quantize_tensor`,
/// `QuantConfig`, and streaming `.velta-w4` cache.
pub fn upload_linear_weight(
    name: &str,
    weight_nk: &HostTensor,
    bias: Option<&HostTensor>,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    cache: Option<&mut QuantCacheSession>,
) -> InferResult<LinearWeight> {
    if weight_nk.shape.len() != 2 {
        return Err(InferError::Shape(format!(
            "linear weight '{name}' expected 2D [N, K], got {:?}",
            weight_nk.shape
        )));
    }
    let out_features = weight_nk.shape[0];
    let in_features = weight_nk.shape[1];
    let compute_dtype = backend.compute_dtype();

    let bias_dev = match bias {
        Some(b) => {
            let b_cast = b.cast_to(compute_dtype)?;
            Some(backend.upload_weight(&b_cast)?)
        }
        None => None,
    };

    let use_quant = quant_cfg.scheme != QuantScheme::None && should_quantize_tensor(name);

    if !use_quant {
        let weight_dev = upload_transposed_2d_streaming(backend, weight_nk, compute_dtype)?;
        return Ok(LinearWeight::dense(
            weight_dev,
            in_features,
            out_features,
            bias_dev,
        ));
    }

    let q_host = match cache {
        Some(QuantCacheSession::Read(reader)) => {
            if let Some(existing) = reader.read_entry(name)? {
                existing
            } else {
                let w_kn = weight_nk.transpose_2d()?;
                quantize_linear_kn(&w_kn, quant_cfg.scheme, quant_cfg.group_size, compute_dtype)?
            }
        }
        Some(QuantCacheSession::Write(writer)) => {
            let w_kn = weight_nk.transpose_2d()?;
            let q =
                quantize_linear_kn(&w_kn, quant_cfg.scheme, quant_cfg.group_size, compute_dtype)?;
            writer.write_entry(name, &q)?;
            q
        }
        None => {
            let w_kn = weight_nk.transpose_2d()?;
            quantize_linear_kn(&w_kn, quant_cfg.scheme, quant_cfg.group_size, compute_dtype)?
        }
    };

    let weight_dev = backend.upload_matmul_weight(&q_host.weight_kn)?;
    let scale_dev = backend.upload_weight(&q_host.scale.into_dtype(compute_dtype)?)?;
    let offset_dev = match q_host.offset {
        Some(o) => Some(backend.upload_weight(&o.into_dtype(compute_dtype)?)?),
        None => None,
    };

    Ok(LinearWeight::QuantW4A16(Box::new(QuantLinearData {
        weight_kn: weight_dev,
        scale: scale_dev,
        offset: offset_dev,
        group_size: q_host.group_size,
        in_features,
        out_features,
        bias: bias_dev,
    })))
}

/// Host-staged `[K, N]` linear weight ready to either upload into HBM (`WeightArena`)
/// or pack into a single contiguous page-locked `HostPinnedBuf` for MoE expert offloading.
#[derive(Debug, Clone)]
pub enum HostLinearWeight {
    Dense {
        weight_kn: HostTensor,
        bias: Option<HostTensor>,
        in_features: usize,
        out_features: usize,
    },
    QuantW4A16 {
        quant: QuantizedLinearHost,
        bias: Option<HostTensor>,
    },
    Fp8Block {
        weight_kn: HostTensor,
        scale_kn: HostTensor,
        block_k: usize,
        block_n: usize,
        in_features: usize,
        out_features: usize,
        bias: Option<HostTensor>,
    },
    Mxfp4 {
        weight_kn: HostTensor,
        scale_kn: HostTensor,
        group_size: usize,
        in_features: usize,
        out_features: usize,
        bias: Option<HostTensor>,
    },
}

/// Dequantize a block-wise FP8 E4M3FN `[K, N]` weight + `[Gk, Gn]` F32 scales into `[K, N]` `Vec<f32>`.
pub fn dequantize_fp8_block_kn(
    weight_kn: &HostTensor,
    scale_kn: &HostTensor,
    block_k: usize,
    block_n: usize,
) -> InferResult<Vec<f32>> {
    if weight_kn.dtype != DType::F8E4M3FN {
        return Err(InferError::DType(format!(
            "dequantize_fp8_block_kn requires F8E4M3FN weight, got {:?}",
            weight_kn.dtype
        )));
    }
    if weight_kn.shape.len() != 2 || scale_kn.shape.len() != 2 || block_k == 0 || block_n == 0 {
        return Err(InferError::Shape(format!(
            "dequantize_fp8_block_kn invalid shapes w={:?}, scale={:?}, block=({block_k},{block_n})",
            weight_kn.shape, scale_kn.shape
        )));
    }
    let (k, n) = (weight_kn.shape[0], weight_kn.shape[1]);
    let expected_gk = k.div_ceil(block_k);
    let expected_gn = n.div_ceil(block_n);
    if scale_kn.shape != [expected_gk, expected_gn] {
        return Err(InferError::Shape(format!(
            "dequantize_fp8_block_kn scale shape {:?} != expected [{expected_gk}, {expected_gn}]",
            scale_kn.shape
        )));
    }
    if weight_kn.data.len() != k * n {
        return Err(InferError::Shape(format!(
            "dequantize_fp8_block_kn weight byte_len {} != K*N ({})",
            weight_kn.data.len(),
            k * n
        )));
    }
    let s_f32 = scale_kn.to_f32_vec()?;
    if s_f32.len() != expected_gk * expected_gn {
        return Err(InferError::Shape(format!(
            "dequantize_fp8_block_kn scale len {} != {}",
            s_f32.len(),
            expected_gk * expected_gn
        )));
    }
    let mut out = vec![0.0f32; k * n];
    for row in 0..k {
        let bk = row / block_k;
        for col in 0..n {
            let bn = col / block_n;
            let idx = row * n + col;
            out[idx] = f8e4m3fn_to_f32(weight_kn.data[idx]) * s_f32[bk * expected_gn + bn];
        }
    }
    Ok(out)
}

/// Dequantize an OCP MXFP4 `[K, N]` (`F4E2M1`) weight + `[K/group_size, N]` (`F8E8M0`) scales into `[K, N]` `Vec<f32>`.
pub fn dequantize_mxfp4_kn(
    weight_kn: &HostTensor,
    scale_kn: &HostTensor,
    group_size: usize,
) -> InferResult<Vec<f32>> {
    if weight_kn.dtype != DType::F4E2M1 {
        return Err(InferError::DType(format!(
            "dequantize_mxfp4_kn requires F4E2M1 weight, got {:?}",
            weight_kn.dtype
        )));
    }
    if !matches!(scale_kn.dtype, DType::F8E8M0 | DType::U8) {
        return Err(InferError::DType(format!(
            "dequantize_mxfp4_kn requires F8E8M0 or U8 scale, got {:?}",
            scale_kn.dtype
        )));
    }
    if weight_kn.shape.len() != 2 || scale_kn.shape.len() != 2 || group_size == 0 {
        return Err(InferError::Shape(format!(
            "dequantize_mxfp4_kn invalid shapes w={:?}, scale={:?}, group_size={group_size}",
            weight_kn.shape, scale_kn.shape
        )));
    }
    let (k, n) = (weight_kn.shape[0], weight_kn.shape[1]);
    if !k.is_multiple_of(group_size) || !(k * n).is_multiple_of(2) {
        return Err(InferError::Shape(format!(
            "dequantize_mxfp4_kn invalid dims w={:?}, group_size={group_size}",
            weight_kn.shape
        )));
    }
    let expected_g = k / group_size;
    if scale_kn.shape != [expected_g, n] {
        return Err(InferError::Shape(format!(
            "dequantize_mxfp4_kn scale shape {:?} != expected [{expected_g}, {n}]",
            scale_kn.shape
        )));
    }
    if weight_kn.data.len() != (k * n) / 2 || scale_kn.data.len() != expected_g * n {
        return Err(InferError::Shape(format!(
            "dequantize_mxfp4_kn buffer lengths ({}, {}) do not match dims ({k}, {n}, {expected_g})",
            weight_kn.data.len(),
            scale_kn.data.len()
        )));
    }
    let mut out = vec![0.0f32; k * n];
    for row in 0..k {
        let g = row / group_size;
        for col in 0..n {
            let idx = row * n + col;
            let (lo, hi) = unpack_f4e2m1_pair(weight_kn.data[idx / 2]);
            let nib = if idx.is_multiple_of(2) { lo } else { hi };
            out[idx] = f4e2m1_to_f32(nib) * e8m0_to_f32(scale_kn.data[g * n + col]);
        }
    }
    Ok(out)
}

impl HostLinearWeight {
    /// Horizontally fuse two `[K, I]` weights (`self` = left/gate, `right` = right/up) into a
    /// single `[K, 2*I]` `HostLinearWeight` with ZERO extra bytes.
    ///
    /// Returns `Ok(None)` cleanly when the two projections have incompatible variants, shapes,
    /// dtypes, group sizes, bias/offset presence, odd `I` for packed `DType::I4`, or use
    /// native `Fp8Block` / `Mxfp4` layouts.
    pub fn try_fuse_pair_kn(&self, right: &HostLinearWeight) -> InferResult<Option<HostLinearWeight>> {
        match (self, right) {
            (
                HostLinearWeight::Dense {
                    weight_kn: lw,
                    bias: lb,
                    in_features: lk,
                    out_features: ln,
                },
                HostLinearWeight::Dense {
                    weight_kn: rw,
                    bias: rb,
                    in_features: rk,
                    out_features: rn,
                },
            ) => {
                if lk != rk
                    || ln != rn
                    || *lk == 0
                    || *ln == 0
                    || lw.dtype != rw.dtype
                    || lw.shape != [*lk, *ln]
                    || rw.shape != [*rk, *rn]
                {
                    return Ok(None);
                }
                let Some(elem_bytes) = lw.dtype.elem_size_bytes() else {
                    return Ok(None);
                };
                let Some(fused_bias) = try_concat_optional_bias(lb, rb, *ln)? else {
                    return Ok(None);
                };
                let row_bytes = ln.checked_mul(elem_bytes).ok_or_else(|| {
                    InferError::Shape("try_fuse_pair_kn dense row_bytes overflow".into())
                })?;
                let fused_w = concat_2d_horiz_bytes(lw, rw, *lk, row_bytes, *ln * 2)?;
                Ok(Some(HostLinearWeight::Dense {
                    weight_kn: fused_w,
                    bias: fused_bias,
                    in_features: *lk,
                    out_features: *ln * 2,
                }))
            }
            (
                HostLinearWeight::QuantW4A16 {
                    quant: lq,
                    bias: lb,
                },
                HostLinearWeight::QuantW4A16 {
                    quant: rq,
                    bias: rb,
                },
            ) => {
                if lq.in_features != rq.in_features
                    || lq.out_features != rq.out_features
                    || lq.in_features == 0
                    || lq.out_features == 0
                    || lq.group_size != rq.group_size
                    || lq.weight_kn.dtype != rq.weight_kn.dtype
                    || lq.scale.dtype != rq.scale.dtype
                    || lq.weight_kn.shape != [lq.in_features, lq.out_features]
                    || rq.weight_kn.shape != [rq.in_features, rq.out_features]
                    || lq.scale.shape.len() != 2
                    || lq.scale.shape != rq.scale.shape
                    || lq.scale.shape[1] != lq.out_features
                {
                    return Ok(None);
                }
                let k = lq.in_features;
                let n = lq.out_features;
                let num_groups = lq.scale.shape[0];
                let w_row_bytes = match lq.weight_kn.dtype {
                    DType::I4 => {
                        if !n.is_multiple_of(2) {
                            return Ok(None);
                        }
                        n / 2
                    }
                    DType::I8 => n,
                    _ => return Ok(None),
                };
                let Some(scale_elem_bytes) = lq.scale.dtype.elem_size_bytes() else {
                    return Ok(None);
                };
                let fused_offset = match (&lq.offset, &rq.offset) {
                    (None, None) => None,
                    (Some(lo), Some(ro)) => {
                        if lo.dtype != ro.dtype
                            || lo.shape != [num_groups, n]
                            || ro.shape != [num_groups, n]
                        {
                            return Ok(None);
                        }
                        let Some(off_elem_bytes) = lo.dtype.elem_size_bytes() else {
                            return Ok(None);
                        };
                        let off_row_bytes = n.checked_mul(off_elem_bytes).ok_or_else(|| {
                            InferError::Shape("try_fuse_pair_kn offset row_bytes overflow".into())
                        })?;
                        Some(concat_2d_horiz_bytes(
                            lo,
                            ro,
                            num_groups,
                            off_row_bytes,
                            n * 2,
                        )?)
                    }
                    _ => return Ok(None),
                };
                let Some(fused_bias) = try_concat_optional_bias(lb, rb, n)? else {
                    return Ok(None);
                };
                let scale_row_bytes = n.checked_mul(scale_elem_bytes).ok_or_else(|| {
                    InferError::Shape("try_fuse_pair_kn scale row_bytes overflow".into())
                })?;
                let fused_w =
                    concat_2d_horiz_bytes(&lq.weight_kn, &rq.weight_kn, k, w_row_bytes, n * 2)?;
                let fused_scale =
                    concat_2d_horiz_bytes(&lq.scale, &rq.scale, num_groups, scale_row_bytes, n * 2)?;
                Ok(Some(HostLinearWeight::QuantW4A16 {
                    quant: QuantizedLinearHost {
                        weight_kn: fused_w,
                        scale: fused_scale,
                        offset: fused_offset,
                        group_size: lq.group_size,
                        in_features: k,
                        out_features: n * 2,
                    },
                    bias: fused_bias,
                }))
            }
            _ => Ok(None),
        }
    }

    /// Approximate 256-byte-aligned HBM / pinned byte footprint of this linear projection.
    pub fn aligned_byte_len(&self) -> usize {
        match self {
            HostLinearWeight::Dense {
                weight_kn, bias, ..
            } => {
                align_up_256(weight_kn.byte_len())
                    + bias.as_ref().map_or(0, |b| align_up_256(b.byte_len()))
            }
            HostLinearWeight::QuantW4A16 { quant, bias } => {
                align_up_256(quant.weight_kn.byte_len())
                    + align_up_256(quant.scale.byte_len())
                    + quant
                        .offset
                        .as_ref()
                        .map_or(0, |o| align_up_256(o.byte_len()))
                    + bias.as_ref().map_or(0, |b| align_up_256(b.byte_len()))
            }
            HostLinearWeight::Fp8Block {
                weight_kn,
                scale_kn,
                bias,
                ..
            }
            | HostLinearWeight::Mxfp4 {
                weight_kn,
                scale_kn,
                bias,
                ..
            } => {
                align_up_256(weight_kn.byte_len())
                    + align_up_256(scale_kn.byte_len())
                    + bias.as_ref().map_or(0, |b| align_up_256(b.byte_len()))
            }
        }
    }

    /// Normalize this host-staged projection for `backend`: when `backend` lacks native
    /// FP8-block or MXFP4 kernels (e.g. Ascend 910B4), dequantizes once on load to
    /// `backend.compute_dtype()` so BOTH HBM-resident uploads AND pinned-RAM MoE offloaded
    /// experts execute via full-speed native Cube GEMM with zero runtime CPU roundtrips.
    pub fn normalize_for_backend(self, backend: &dyn OpBackend) -> InferResult<Self> {
        let compute_dtype = backend.compute_dtype();
        match self {
            HostLinearWeight::Fp8Block {
                weight_kn,
                scale_kn,
                block_k,
                block_n,
                in_features,
                out_features,
                bias,
            } if !backend.supports_native_fp8_block() => {
                if !WARNED_FP8_LOAD_DEQUANT.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "[velta INFO] backend {} lacks native FP8-block matmul; dequantizing FP8-block weights to {:?} on load",
                        backend.device_name(),
                        compute_dtype
                    );
                }
                let deq = dequantize_fp8_block_kn(&weight_kn, &scale_kn, block_k, block_n)?;
                let dense_kn =
                    HostTensor::from_f32(vec![in_features, out_features], &deq, compute_dtype)?;
                let bias = match bias {
                    Some(b) => Some(b.into_dtype(compute_dtype)?),
                    None => None,
                };
                Ok(HostLinearWeight::Dense {
                    weight_kn: dense_kn,
                    bias,
                    in_features,
                    out_features,
                })
            }
            HostLinearWeight::Mxfp4 {
                weight_kn,
                scale_kn,
                group_size,
                in_features,
                out_features,
                bias,
            } if !backend.supports_native_mxfp4() => {
                if !WARNED_MXFP4_LOAD_DEQUANT.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "[velta INFO] backend {} lacks native MXFP4 matmul; dequantizing MXFP4 weights to {:?} on load",
                        backend.device_name(),
                        compute_dtype
                    );
                }
                let deq = dequantize_mxfp4_kn(&weight_kn, &scale_kn, group_size)?;
                let dense_kn =
                    HostTensor::from_f32(vec![in_features, out_features], &deq, compute_dtype)?;
                let bias = match bias {
                    Some(b) => Some(b.into_dtype(compute_dtype)?),
                    None => None,
                };
                Ok(HostLinearWeight::Dense {
                    weight_kn: dense_kn,
                    bias,
                    in_features,
                    out_features,
                })
            }
            other => Ok(other),
        }
    }

    /// Upload this host-staged projection directly into permanent HBM weight memory.
    ///
    /// On backends without native FP8-block / MXFP4 matmul (e.g. Ascend 910B4), cleanly
    /// dequantizes to `compute_dtype` (`BF16`) at load time via [`Self::normalize_for_backend`].
    pub fn upload_to_hbm(self, backend: &dyn OpBackend) -> InferResult<LinearWeight> {
        let compute_dtype = backend.compute_dtype();
        match self.normalize_for_backend(backend)? {
            HostLinearWeight::Dense {
                weight_kn,
                bias,
                in_features,
                out_features,
            } => {
                let w_dev = backend.upload_matmul_weight(&weight_kn.into_dtype(compute_dtype)?)?;
                let b_dev = match bias {
                    Some(b) => Some(backend.upload_weight(&b.into_dtype(compute_dtype)?)?),
                    None => None,
                };
                Ok(LinearWeight::dense(w_dev, in_features, out_features, b_dev))
            }
            HostLinearWeight::QuantW4A16 { quant, bias } => {
                let w_dev = backend.upload_matmul_weight(&quant.weight_kn)?;
                let sc_dev = backend.upload_weight(&quant.scale.into_dtype(compute_dtype)?)?;
                let off_dev = match quant.offset {
                    Some(o) => Some(backend.upload_weight(&o.into_dtype(compute_dtype)?)?),
                    None => None,
                };
                let b_dev = match bias {
                    Some(b) => Some(backend.upload_weight(&b.into_dtype(compute_dtype)?)?),
                    None => None,
                };
                Ok(LinearWeight::QuantW4A16(Box::new(QuantLinearData {
                    weight_kn: w_dev,
                    scale: sc_dev,
                    offset: off_dev,
                    group_size: quant.group_size,
                    in_features: quant.in_features,
                    out_features: quant.out_features,
                    bias: b_dev,
                })))
            }
            HostLinearWeight::Fp8Block {
                weight_kn,
                scale_kn,
                block_k,
                block_n,
                in_features,
                out_features,
                bias,
            } => {
                let b_dev = match bias {
                    Some(b) => Some(backend.upload_weight(&b.into_dtype(compute_dtype)?)?),
                    None => None,
                };
                let w_dev = backend.upload_weight(&weight_kn)?;
                let sc_dev = backend.upload_weight(&scale_kn.into_dtype(DType::F32)?)?;
                Ok(LinearWeight::Fp8Block(Box::new(Fp8BlockLinearData {
                    weight_kn: w_dev,
                    scale_kn: sc_dev,
                    block_k,
                    block_n,
                    in_features,
                    out_features,
                    bias: b_dev,
                })))
            }
            HostLinearWeight::Mxfp4 {
                weight_kn,
                scale_kn,
                group_size,
                in_features,
                out_features,
                bias,
            } => {
                let b_dev = match bias {
                    Some(b) => Some(backend.upload_weight(&b.into_dtype(compute_dtype)?)?),
                    None => None,
                };
                let w_dev = backend.upload_weight(&weight_kn)?;
                let sc_dev = backend.upload_weight(&scale_kn)?;
                Ok(LinearWeight::Mxfp4(Box::new(Mxfp4LinearData {
                    weight_kn: w_dev,
                    scale_kn: sc_dev,
                    group_size,
                    in_features,
                    out_features,
                    bias: b_dev,
                })))
            }
        }
    }
}

fn concat_2d_horiz_bytes(
    left: &HostTensor,
    right: &HostTensor,
    rows: usize,
    row_bytes: usize,
    out_cols: usize,
) -> InferResult<HostTensor> {
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| InferError::Shape("try_fuse_pair_kn row byte size overflow".into()))?;
    if left.data.len() != expected || right.data.len() != expected {
        return Err(InferError::Shape(format!(
            "try_fuse_pair_kn byte length mismatch: left={}, right={}, expected={expected}",
            left.data.len(),
            right.data.len()
        )));
    }
    let out_bytes = expected
        .checked_mul(2)
        .ok_or_else(|| InferError::Shape("try_fuse_pair_kn fused byte size overflow".into()))?;
    let mut out = Vec::with_capacity(out_bytes);
    for r in 0..rows {
        let base = r * row_bytes;
        out.extend_from_slice(&left.data[base..base + row_bytes]);
        out.extend_from_slice(&right.data[base..base + row_bytes]);
    }
    HostTensor::from_raw(vec![rows, out_cols], left.dtype, out)
}

fn try_concat_optional_bias(
    left: &Option<HostTensor>,
    right: &Option<HostTensor>,
    out_features: usize,
) -> InferResult<Option<Option<HostTensor>>> {
    match (left, right) {
        (None, None) => Ok(Some(None)),
        (Some(lb), Some(rb)) => {
            if lb.dtype != rb.dtype
                || lb.dtype.elem_size_bytes().is_none()
                || lb.shape != [out_features]
                || rb.shape != [out_features]
            {
                return Ok(None);
            }
            let mut data = Vec::with_capacity(lb.data.len() + rb.data.len());
            data.extend_from_slice(&lb.data);
            data.extend_from_slice(&rb.data);
            let fused = HostTensor::from_raw(vec![out_features * 2], lb.dtype, data)?;
            Ok(Some(Some(fused)))
        }
        _ => Ok(None),
    }
}

/// Prepare a HuggingFace `[N, K]` dense weight into a `[K, N]` `HostLinearWeight` (honoring
/// `should_quantize_tensor`, `QuantConfig`, and streaming `.velta-w4` cache) without uploading to HBM.
pub fn prepare_linear_weight_host(
    name: &str,
    weight_nk: &HostTensor,
    bias: Option<&HostTensor>,
    compute_dtype: DType,
    quant_cfg: &QuantConfig,
    cache: Option<&mut QuantCacheSession>,
) -> InferResult<HostLinearWeight> {
    if weight_nk.shape.len() != 2 {
        return Err(InferError::Shape(format!(
            "linear weight '{name}' expected 2D [N, K], got {:?}",
            weight_nk.shape
        )));
    }
    let out_features = weight_nk.shape[0];
    let in_features = weight_nk.shape[1];
    let bias_host = match bias {
        Some(b) => Some(b.cast_to(compute_dtype)?),
        None => None,
    };

    let use_quant = quant_cfg.scheme != QuantScheme::None && should_quantize_tensor(name);
    if !use_quant {
        let w_kn = if weight_nk.dtype == compute_dtype {
            weight_nk.transpose_2d()?
        } else {
            weight_nk.cast_to(compute_dtype)?.transpose_2d()?
        };
        return Ok(HostLinearWeight::Dense {
            weight_kn: w_kn,
            bias: bias_host,
            in_features,
            out_features,
        });
    }

    let q_host = match cache {
        Some(QuantCacheSession::Read(reader)) => {
            if let Some(existing) = reader.read_entry(name)? {
                existing
            } else {
                let w_kn = weight_nk.transpose_2d()?;
                quantize_linear_kn(&w_kn, quant_cfg.scheme, quant_cfg.group_size, compute_dtype)?
            }
        }
        Some(QuantCacheSession::Write(writer)) => {
            let w_kn = weight_nk.transpose_2d()?;
            let q =
                quantize_linear_kn(&w_kn, quant_cfg.scheme, quant_cfg.group_size, compute_dtype)?;
            writer.write_entry(name, &q)?;
            q
        }
        None => {
            let w_kn = weight_nk.transpose_2d()?;
            quantize_linear_kn(&w_kn, quant_cfg.scheme, quant_cfg.group_size, compute_dtype)?
        }
    };

    Ok(HostLinearWeight::QuantW4A16 {
        quant: QuantizedLinearHost {
            weight_kn: q_host.weight_kn,
            scale: q_host.scale.into_dtype(compute_dtype)?,
            offset: match q_host.offset {
                Some(o) => Some(o.into_dtype(compute_dtype)?),
                None => None,
            },
            group_size: q_host.group_size,
            in_features,
            out_features,
        },
        bias: bias_host,
    })
}

fn plan_tensor_slice(t: &HostTensor, cursor: &mut usize) -> PackedTensorSlice {
    let off = align_up_256(*cursor);
    let len = t.byte_len();
    *cursor = off + len;
    PackedTensorSlice {
        byte_offset: off,
        byte_len: len,
        shape: t.shape.clone(),
        dtype: t.dtype,
    }
}

fn plan_linear_desc(w: &HostLinearWeight, cursor: &mut usize) -> PackedLinearDesc {
    match w {
        HostLinearWeight::Dense {
            weight_kn,
            bias,
            in_features,
            out_features,
        } => PackedLinearDesc::Dense {
            weight_kn: plan_tensor_slice(weight_kn, cursor),
            bias: bias.as_ref().map(|b| plan_tensor_slice(b, cursor)),
            in_features: *in_features,
            out_features: *out_features,
        },
        HostLinearWeight::QuantW4A16 { quant, bias } => PackedLinearDesc::QuantW4A16 {
            weight_kn: plan_tensor_slice(&quant.weight_kn, cursor),
            scale: plan_tensor_slice(&quant.scale, cursor),
            offset: quant.offset.as_ref().map(|o| plan_tensor_slice(o, cursor)),
            bias: bias.as_ref().map(|b| plan_tensor_slice(b, cursor)),
            group_size: quant.group_size,
            in_features: quant.in_features,
            out_features: quant.out_features,
        },
        HostLinearWeight::Fp8Block {
            weight_kn,
            scale_kn,
            block_k,
            block_n,
            in_features,
            out_features,
            bias,
        } => PackedLinearDesc::Fp8Block {
            weight_kn: plan_tensor_slice(weight_kn, cursor),
            scale_kn: plan_tensor_slice(scale_kn, cursor),
            bias: bias.as_ref().map(|b| plan_tensor_slice(b, cursor)),
            block_k: *block_k,
            block_n: *block_n,
            in_features: *in_features,
            out_features: *out_features,
        },
        HostLinearWeight::Mxfp4 {
            weight_kn,
            scale_kn,
            group_size,
            in_features,
            out_features,
            bias,
        } => PackedLinearDesc::Mxfp4 {
            weight_kn: plan_tensor_slice(weight_kn, cursor),
            scale_kn: plan_tensor_slice(scale_kn, cursor),
            bias: bias.as_ref().map(|b| plan_tensor_slice(b, cursor)),
            group_size: *group_size,
            in_features: *in_features,
            out_features: *out_features,
        },
    }
}

fn copy_linear_into_pinned(
    dst: &mut [u8],
    w: &HostLinearWeight,
    desc: &PackedLinearDesc,
) -> InferResult<()> {
    let copy_one = |dst: &mut [u8], s: &PackedTensorSlice, t: &HostTensor| -> InferResult<()> {
        if t.data.len() != s.byte_len || s.byte_offset + s.byte_len > dst.len() {
            return Err(InferError::Shape(format!(
                "packed expert copy out of bounds: off={} len={} dst={}",
                s.byte_offset,
                s.byte_len,
                dst.len()
            )));
        }
        dst[s.byte_offset..s.byte_offset + s.byte_len].copy_from_slice(&t.data);
        Ok(())
    };

    match (w, desc) {
        (
            HostLinearWeight::Dense {
                weight_kn, bias, ..
            },
            PackedLinearDesc::Dense {
                weight_kn: ws,
                bias: bs,
                ..
            },
        ) => {
            copy_one(dst, ws, weight_kn)?;
            if let (Some(b), Some(b_slice)) = (bias, bs) {
                copy_one(dst, b_slice, b)?;
            }
            Ok(())
        }
        (
            HostLinearWeight::QuantW4A16 { quant, bias },
            PackedLinearDesc::QuantW4A16 {
                weight_kn: ws,
                scale: ss,
                offset: os,
                bias: bs,
                ..
            },
        ) => {
            copy_one(dst, ws, &quant.weight_kn)?;
            copy_one(dst, ss, &quant.scale)?;
            if let (Some(o), Some(o_slice)) = (&quant.offset, os) {
                copy_one(dst, o_slice, o)?;
            }
            if let (Some(b), Some(b_slice)) = (bias, bs) {
                copy_one(dst, b_slice, b)?;
            }
            Ok(())
        }
        (
            HostLinearWeight::Fp8Block {
                weight_kn,
                scale_kn,
                bias,
                ..
            },
            PackedLinearDesc::Fp8Block {
                weight_kn: ws,
                scale_kn: ss,
                bias: bs,
                ..
            },
        )
        | (
            HostLinearWeight::Mxfp4 {
                weight_kn,
                scale_kn,
                bias,
                ..
            },
            PackedLinearDesc::Mxfp4 {
                weight_kn: ws,
                scale_kn: ss,
                bias: bs,
                ..
            },
        ) => {
            copy_one(dst, ws, weight_kn)?;
            copy_one(dst, ss, scale_kn)?;
            if let (Some(b), Some(b_slice)) = (bias, bs) {
                copy_one(dst, b_slice, b)?;
            }
            Ok(())
        }
        _ => Err(InferError::Runtime(
            "mismatched HostLinearWeight and PackedLinearDesc variants".into(),
        )),
    }
}

/// Pack all 3 projections of one SwiGLU expert (`gate + up + down`) into ONE contiguous
/// 256-byte-aligned page-locked `PinnedBuffer` (`HostPinnedBuf` on CANN) for single-DMA offload.
pub fn pack_expert_to_pinned(
    backend: &dyn OpBackend,
    gate: HostLinearWeight,
    up: HostLinearWeight,
    down: HostLinearWeight,
) -> InferResult<PinnedExpertWeights> {
    let gate = gate.normalize_for_backend(backend)?;
    let up = up.normalize_for_backend(backend)?;
    let down = down.normalize_for_backend(backend)?;
    let mut cursor = 0usize;
    let gate_desc = plan_linear_desc(&gate, &mut cursor);
    let up_desc = plan_linear_desc(&up, &mut cursor);
    let down_desc = plan_linear_desc(&down, &mut cursor);
    let total_bytes = align_up_256(cursor);

    let desc = PackedExpertDesc {
        gate_proj: gate_desc,
        up_proj: up_desc,
        down_proj: down_desc,
        total_bytes,
    };

    let mut fill = |dst: &mut [u8]| -> InferResult<()> {
        copy_linear_into_pinned(dst, &gate, &desc.gate_proj)?;
        copy_linear_into_pinned(dst, &up, &desc.up_proj)?;
        copy_linear_into_pinned(dst, &down, &desc.down_proj)?;
        Ok(())
    };
    let buffer = backend.alloc_pinned_buffer(total_bytes, &mut fill)?;

    Ok(PinnedExpertWeights { buffer, desc })
}

fn read_u8(r: &mut impl Read) -> InferResult<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32(r: &mut impl Read) -> InferResult<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> InferResult<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::cosine_similarity;

    #[test]
    fn sensitive_layer_protection_policy() {
        assert!(!should_quantize_tensor("model.embed_tokens.weight"));
        assert!(!should_quantize_tensor("lm_head.weight"));
        assert!(!should_quantize_tensor("model.norm.weight"));
        assert!(!should_quantize_tensor("model.layers.0.input_layernorm.weight"));
        assert!(!should_quantize_tensor("model.layers.0.self_attn.q_norm.weight"));
        assert!(!should_quantize_tensor("model.layers.0.self_attn.k_norm.weight"));
        assert!(!should_quantize_tensor("model.layers.0.linear_attn.conv1d.weight"));
        assert!(!should_quantize_tensor("model.layers.0.linear_attn.A_log"));
        assert!(!should_quantize_tensor("model.layers.0.linear_attn.dt_bias"));
        assert!(!should_quantize_tensor("model.layers.0.mlp.gate.weight"));
        assert!(!should_quantize_tensor("model.layers.0.self_attn.q_proj.bias"));

        assert!(should_quantize_tensor("model.layers.0.self_attn.q_proj.weight"));
        assert!(should_quantize_tensor("model.layers.0.self_attn.o_proj.weight"));
        assert!(should_quantize_tensor("model.layers.0.mlp.gate_proj.weight"));
        assert!(should_quantize_tensor("model.layers.0.mlp.up_proj.weight"));
        assert!(should_quantize_tensor("model.layers.0.mlp.down_proj.weight"));
    }

    #[test]
    fn w4a16_rejects_invalid_group_size_and_odd_n() {
        let w = HostTensor::from_f32(vec![64, 8], &vec![0.1; 512], DType::F32).unwrap();
        // Non-32-multiple group_size must fail
        assert!(quantize_linear_kn(&w, QuantScheme::W4A16Symmetric, 16, DType::BF16).is_err());
        assert!(quantize_linear_kn(&w, QuantScheme::W4A16Symmetric, 48, DType::BF16).is_err());
        // group_size = 0 (per-channel) succeeds
        let pc = quantize_linear_kn(&w, QuantScheme::W4A16Symmetric, 0, DType::BF16).unwrap();
        assert_eq!(pc.group_size, 0);
        assert_eq!(pc.scale.shape, vec![1, 8]);

        // Odd N must fail for packed I4
        let w_odd = HostTensor::from_f32(vec![32, 7], &vec![0.1; 224], DType::F32).unwrap();
        assert!(quantize_linear_kn(&w_odd, QuantScheme::W4A16Symmetric, 32, DType::BF16).is_err());
    }

    #[test]
    fn w4a16_asymmetric_zero_clamp_and_tiny_all_positive_no_overflow() {
        // Strictly positive tiny weights: zero-clamping ensures finite offset in [-8, 8] and no inf/NaN
        let vals: Vec<f32> = (0..64 * 4)
            .map(|i| 1e-4 + ((i % 16) as f32) * 1e-5)
            .collect();
        let w = HostTensor::from_f32(vec![64, 4], &vals, DType::F32).unwrap();
        let q = quantize_linear_kn(&w, QuantScheme::W4A16Asymmetric, 32, DType::BF16).unwrap();
        let offs = q.offset.as_ref().unwrap().to_f32_vec().unwrap();
        let scales = q.scale.to_f32_vec().unwrap();
        assert!(offs.iter().all(|v| v.is_finite() && (-8.5..=8.5).contains(v)));
        assert!(scales.iter().all(|v| v.is_finite() && *v > 0.0));
        let deq = dequantize_linear_kn(&q).unwrap();
        assert!(cosine_similarity(&vals, &deq) > 0.99);
    }

    #[test]
    fn w4a16_quant_dequant_accuracy_and_streaming_cache_roundtrip() {
        let k = 256usize;
        let n = 64usize;
        let mut vals = Vec::with_capacity(k * n);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..(k * n) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let u1 = ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
                / ((1u64 << 53) as f64);
            vals.push((u1 as f32 * 2.0 - 1.0) * 0.25);
        }
        let w_kn = HostTensor::from_f32(vec![k, n], &vals, DType::F32).unwrap();

        for scheme in [
            QuantScheme::W4A16Symmetric,
            QuantScheme::W4A16Asymmetric,
            QuantScheme::W8A16Symmetric,
        ] {
            let q = quantize_linear_kn(&w_kn, scheme, 128, DType::BF16).unwrap();
            let deq = dequantize_linear_kn(&q).unwrap();
            let cos = cosine_similarity(&vals, &deq);
            assert!(cos >= 0.995, "scheme {scheme:?} cosine too low: {cos}");

            let backend = CpuMockBackend::new(DType::F32);
            let x_vals: Vec<f32> = (0..3 * k).map(|i| ((i as f32) * 0.03).sin()).collect();
            let x = backend
                .upload(&HostTensor::from_f32(vec![3, k], &x_vals, DType::F32).unwrap())
                .unwrap();
            let w_dense = backend.upload(&w_kn).unwrap();
            let y_ref = backend
                .download(&backend.linear(&x, &w_dense, None).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();

            let qw = backend.upload(&q.weight_kn).unwrap();
            let qs = backend.upload(&q.scale.cast_to(DType::F32).unwrap()).unwrap();
            let qo = q
                .offset
                .as_ref()
                .map(|o| backend.upload(&o.cast_to(DType::F32).unwrap()).unwrap());
            let y_q = backend
                .download(
                    &backend
                        .linear_w4a16(&x, &qw, &qs, qo.as_ref(), q.group_size, None)
                        .unwrap(),
                )
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let matmul_cos = cosine_similarity(&y_ref, &y_q);
            assert!(
                matmul_cos >= 0.995,
                "scheme {scheme:?} matmul cosine too low: {matmul_cos}"
            );
        }

        // Verify streaming .velta-w4 disk cache write + seek-read roundtrip
        let cache_path = std::env::temp_dir().join(format!(
            "velta_qcache_stream_{}.velta-w4",
            std::process::id()
        ));
        let q1 = quantize_linear_kn(&w_kn, QuantScheme::W4A16Symmetric, 128, DType::BF16).unwrap();
        let q2 = quantize_linear_kn(&w_kn, QuantScheme::W4A16Asymmetric, 128, DType::BF16).unwrap();
        let mut writer =
            QuantCacheWriter::create(&cache_path, QuantScheme::W4A16Symmetric, 128).unwrap();
        writer.write_entry("layer.0.q_proj", &q1).unwrap();
        writer.write_entry("layer.0.k_proj", &q2).unwrap();
        writer.finish().unwrap();

        let mut reader = QuantCacheReader::open(&cache_path).unwrap();
        assert_eq!(reader.len(), 2);
        let r2 = reader.read_entry("layer.0.k_proj").unwrap().unwrap();
        let r1 = reader.read_entry("layer.0.q_proj").unwrap().unwrap();
        assert_eq!(r1.weight_kn.data, q1.weight_kn.data);
        assert_eq!(r1.scale.data, q1.scale.data);
        assert_eq!(r2.offset.as_ref().unwrap().data, q2.offset.as_ref().unwrap().data);
        let _ = std::fs::remove_file(&cache_path);
    }

    #[test]
    fn w4a16_atomic_cache_drop_without_finish_leaves_no_corrupt_file() {
        let final_path = std::env::temp_dir().join(format!(
            "velta_qcache_abort_{}.velta-w4",
            std::process::id()
        ));
        let mut tmp_os = final_path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        let _ = std::fs::remove_file(&final_path);
        let _ = std::fs::remove_file(&tmp_path);

        let w = HostTensor::from_f32(vec![64, 4], &vec![0.1; 256], DType::F32).unwrap();
        let q = quantize_linear_kn(&w, QuantScheme::W4A16Symmetric, 32, DType::BF16).unwrap();
        {
            let mut writer =
                QuantCacheWriter::create(&final_path, QuantScheme::W4A16Symmetric, 32).unwrap();
            writer.write_entry("layer.0.q_proj", &q).unwrap();
            assert!(tmp_path.is_file());
            assert!(!final_path.exists());
            // Drop without calling finish() — simulates crash/OOM mid-quantization!
        }
        assert!(
            !final_path.exists(),
            "unfinished QuantCacheWriter must never leave a file at final_path"
        );
        assert!(
            !tmp_path.exists(),
            "unfinished QuantCacheWriter Drop must clean up .tmp file"
        );
    }

    #[test]
    fn fp8_and_mxfp4_dequant_reject_malformed_dtypes_and_shapes_without_panicking() {
        // FP8 wrong dtype
        let bad_fp8_w = HostTensor::zeros(vec![8, 8], DType::U8);
        let ok_fp8_s = HostTensor::from_f32(vec![1, 1], &[1.0], DType::F32).unwrap();
        assert!(dequantize_fp8_block_kn(&bad_fp8_w, &ok_fp8_s, 8, 8).is_err());

        // FP8 mismatched scale shape (would OOB without check)
        let ok_fp8_w = HostTensor::from_raw(vec![16, 16], DType::F8E4M3FN, vec![0u8; 256]).unwrap();
        let tiny_s = HostTensor::from_f32(vec![1, 1], &[1.0], DType::F32).unwrap();
        assert!(dequantize_fp8_block_kn(&ok_fp8_w, &tiny_s, 8, 8).is_err());

        // MXFP4 wrong weight dtype & scale dtype
        let bad_mx_w = HostTensor::zeros(vec![32, 4], DType::U8);
        let ok_mx_s = HostTensor::from_raw(vec![1, 4], DType::F8E8M0, vec![127u8; 4]).unwrap();
        assert!(dequantize_mxfp4_kn(&bad_mx_w, &ok_mx_s, 32).is_err());

        let ok_mx_w = HostTensor::from_raw(vec![32, 4], DType::F4E2M1, vec![0u8; 64]).unwrap();
        let bad_mx_s = HostTensor::from_f32(vec![1, 4], &[1.0; 4], DType::F32).unwrap();
        assert!(dequantize_mxfp4_kn(&ok_mx_w, &bad_mx_s, 32).is_err());

        // MXFP4 non-divisible group_size & short scale shape
        assert!(dequantize_mxfp4_kn(&ok_mx_w, &ok_mx_s, 24).is_err());
        let short_mx_s = HostTensor::from_raw(vec![1, 2], DType::F8E8M0, vec![127u8; 2]).unwrap();
        assert!(dequantize_mxfp4_kn(&ok_mx_w, &short_mx_s, 32).is_err());
    }

    #[test]
    fn host_linear_weight_try_fuse_pair_kn_bit_exact_and_incompat_guards() {
        let k = 64usize;
        let inter = 16usize;
        let seq = 3usize;

        let mk_vals = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
            (0..n)
                .map(|_| {
                    s ^= s >> 12;
                    s ^= s << 25;
                    s ^= s >> 27;
                    let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
                        / ((1u64 << 53) as f64);
                    ((u as f32) * 2.0 - 1.0) * scale
                })
                .collect()
        };

        let gate_f32 = HostTensor::from_f32(vec![k, inter], &mk_vals(k * inter, 11, 0.35), DType::F32)
            .unwrap();
        let up_f32 = HostTensor::from_f32(vec![k, inter], &mk_vals(k * inter, 22, 0.35), DType::F32)
            .unwrap();
        let bias_g_f32 = HostTensor::from_f32(vec![inter], &mk_vals(inter, 33, 0.2), DType::F32)
            .unwrap();
        let bias_u_f32 = HostTensor::from_f32(vec![inter], &mk_vals(inter, 44, 0.2), DType::F32)
            .unwrap();
        let x_f32 = HostTensor::from_f32(vec![seq, k], &mk_vals(seq * k, 55, 0.5), DType::F32)
            .unwrap();

        let verify_fused_exact = |backend: &CpuMockBackend,
                                  gate_h: HostLinearWeight,
                                  up_h: HostLinearWeight,
                                  label: &str| {
            let fused_h = gate_h
                .try_fuse_pair_kn(&up_h)
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: expected Some(fused)"));
            let x_dev = backend
                .upload(&x_f32.cast_to(backend.compute_dtype()).unwrap())
                .unwrap();

            let gate_dev = gate_h.upload_to_hbm(backend).unwrap();
            let up_dev = up_h.upload_to_hbm(backend).unwrap();
            let fused_dev = fused_h.upload_to_hbm(backend).unwrap();

            let yg = backend
                .download(&gate_dev.forward(backend, &x_dev).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let yu = backend
                .download(&up_dev.forward(backend, &x_dev).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let ygu = backend
                .download(&fused_dev.forward(backend, &x_dev).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();

            let mut expected = Vec::with_capacity(seq * 2 * inter);
            for r in 0..seq {
                expected.extend_from_slice(&yg[r * inter..(r + 1) * inter]);
                expected.extend_from_slice(&yu[r * inter..(r + 1) * inter]);
            }
            assert_eq!(ygu, expected, "{label}: fused matmul output not bit-exact!");
        };

        // 1. Dense F32 & BF16, without and with bias
        for dt in [DType::F32, DType::BF16] {
            let backend = CpuMockBackend::new(dt);
            for with_bias in [false, true] {
                let g = HostLinearWeight::Dense {
                    weight_kn: gate_f32.cast_to(dt).unwrap(),
                    bias: with_bias.then(|| bias_g_f32.cast_to(dt).unwrap()),
                    in_features: k,
                    out_features: inter,
                };
                let u = HostLinearWeight::Dense {
                    weight_kn: up_f32.cast_to(dt).unwrap(),
                    bias: with_bias.then(|| bias_u_f32.cast_to(dt).unwrap()),
                    in_features: k,
                    out_features: inter,
                };
                verify_fused_exact(&backend, g, u, &format!("Dense-{dt:?}-bias={with_bias}"));
            }
        }

        // 2. QuantW4A16 symmetric (I4), asymmetric (I4), and W8A16 (I8), without and with bias
        let b_bf16 = CpuMockBackend::new(DType::BF16);
        for scheme in [
            QuantScheme::W4A16Symmetric,
            QuantScheme::W4A16Asymmetric,
            QuantScheme::W8A16Symmetric,
        ] {
            let qg = quantize_linear_kn(&gate_f32, scheme, 32, DType::BF16).unwrap();
            let qu = quantize_linear_kn(&up_f32, scheme, 32, DType::BF16).unwrap();
            for with_bias in [false, true] {
                let g = HostLinearWeight::QuantW4A16 {
                    quant: qg.clone(),
                    bias: with_bias.then(|| bias_g_f32.cast_to(DType::BF16).unwrap()),
                };
                let u = HostLinearWeight::QuantW4A16 {
                    quant: qu.clone(),
                    bias: with_bias.then(|| bias_u_f32.cast_to(DType::BF16).unwrap()),
                };
                verify_fused_exact(&b_bf16, g, u, &format!("{scheme:?}-bias={with_bias}"));
            }
        }

        // 3. Incompatible pairs must return Ok(None) cleanly
        let dense_g = HostLinearWeight::Dense {
            weight_kn: gate_f32.clone(),
            bias: None,
            in_features: k,
            out_features: inter,
        };
        let dense_u_bias = HostLinearWeight::Dense {
            weight_kn: up_f32.clone(),
            bias: Some(bias_u_f32.clone()),
            in_features: k,
            out_features: inter,
        };
        assert!(dense_g.try_fuse_pair_kn(&dense_u_bias).unwrap().is_none());

        let dense_bf16 = HostLinearWeight::Dense {
            weight_kn: up_f32.cast_to(DType::BF16).unwrap(),
            bias: None,
            in_features: k,
            out_features: inter,
        };
        assert!(dense_g.try_fuse_pair_kn(&dense_bf16).unwrap().is_none());

        let q_sym_32 = HostLinearWeight::QuantW4A16 {
            quant: quantize_linear_kn(&gate_f32, QuantScheme::W4A16Symmetric, 32, DType::BF16)
                .unwrap(),
            bias: None,
        };
        let q_sym_64 = HostLinearWeight::QuantW4A16 {
            quant: quantize_linear_kn(&up_f32, QuantScheme::W4A16Symmetric, 64, DType::BF16)
                .unwrap(),
            bias: None,
        };
        let q_asym_32 = HostLinearWeight::QuantW4A16 {
            quant: quantize_linear_kn(&up_f32, QuantScheme::W4A16Asymmetric, 32, DType::BF16)
                .unwrap(),
            bias: None,
        };
        assert!(q_sym_32.try_fuse_pair_kn(&q_sym_64).unwrap().is_none());
        assert!(q_sym_32.try_fuse_pair_kn(&q_asym_32).unwrap().is_none());
        assert!(dense_g.try_fuse_pair_kn(&q_sym_32).unwrap().is_none());

        // Odd out_features for I4 must return Ok(None)
        let odd_i4 = HostLinearWeight::QuantW4A16 {
            quant: QuantizedLinearHost {
                weight_kn: HostTensor::from_raw(vec![32, 3], DType::I4, vec![0u8; 48]).unwrap(),
                scale: HostTensor::from_f32(vec![1, 3], &[1.0; 3], DType::BF16).unwrap(),
                offset: None,
                group_size: 32,
                in_features: 32,
                out_features: 3,
            },
            bias: None,
        };
        assert!(odd_i4.try_fuse_pair_kn(&odd_i4).unwrap().is_none());

        // Fp8Block and Mxfp4 return Ok(None)
        let fp8 = HostLinearWeight::Fp8Block {
            weight_kn: HostTensor::from_raw(vec![16, 16], DType::F8E4M3FN, vec![0u8; 256]).unwrap(),
            scale_kn: HostTensor::from_f32(vec![1, 1], &[1.0], DType::F32).unwrap(),
            block_k: 16,
            block_n: 16,
            in_features: 16,
            out_features: 16,
            bias: None,
        };
        assert!(fp8.try_fuse_pair_kn(&fp8).unwrap().is_none());

        let mxfp4 = HostLinearWeight::Mxfp4 {
            weight_kn: HostTensor::from_raw(vec![32, 4], DType::F4E2M1, vec![0u8; 64]).unwrap(),
            scale_kn: HostTensor::from_raw(vec![1, 4], DType::F8E8M0, vec![127u8; 4]).unwrap(),
            group_size: 32,
            in_features: 32,
            out_features: 4,
            bias: None,
        };
        assert!(mxfp4.try_fuse_pair_kn(&mxfp4).unwrap().is_none());
    }
}
