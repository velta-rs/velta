use half::{bf16, f16};

use crate::error::{InferError, InferResult};

/// Tensor element data type supported across backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    BF16,
    F16,
    F32,
    I8,
    U8,
    Bool,
    I32,
    I64,
    I4,
    /// Microscaling (MX) 8-bit unsigned exponent scale (`ACL_FLOAT8_E8M0 = 37`).
    F8E8M0,
    /// Native packed 4-bit MXFP4 float (`ACL_FLOAT4_E2M1 = 40`, 2 elements per byte).
    F4E2M1,
}

impl DType {
    /// Returns the storage size in bytes for `num_elems` elements.
    pub fn byte_len(self, num_elems: usize) -> usize {
        match self {
            DType::I4 | DType::F4E2M1 => num_elems.div_ceil(2),
            DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 => num_elems,
            DType::BF16 | DType::F16 => num_elems * 2,
            DType::F32 | DType::I32 => num_elems * 4,
            DType::I64 => num_elems * 8,
        }
    }

    /// Element byte size for byte-aligned types; returns `None` for packed 4-bit types.
    pub fn elem_size_bytes(self) -> Option<usize> {
        match self {
            DType::I4 | DType::F4E2M1 => None,
            DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 => Some(1),
            DType::BF16 | DType::F16 => Some(2),
            DType::F32 | DType::I32 => Some(4),
            DType::I64 => Some(8),
        }
    }

    /// Parse HuggingFace safetensors dtype string.
    pub fn from_safetensors(s: &str) -> InferResult<Self> {
        match s {
            "BF16" => Ok(DType::BF16),
            "F16" => Ok(DType::F16),
            "F32" => Ok(DType::F32),
            "I8" => Ok(DType::I8),
            "U8" => Ok(DType::U8),
            "BOOL" => Ok(DType::Bool),
            "I32" => Ok(DType::I32),
            "I64" => Ok(DType::I64),
            other => Err(InferError::DType(format!(
                "unsupported safetensors dtype: {other}"
            ))),
        }
    }

    /// Convert to safetensors dtype string.
    pub fn to_safetensors(self) -> InferResult<&'static str> {
        match self {
            DType::BF16 => Ok("BF16"),
            DType::F16 => Ok("F16"),
            DType::F32 => Ok("F32"),
            DType::I8 => Ok("I8"),
            DType::U8 => Ok("U8"),
            DType::Bool => Ok("BOOL"),
            DType::I32 => Ok("I32"),
            DType::I64 => Ok("I64"),
            DType::I4 | DType::F8E8M0 | DType::F4E2M1 => Err(InferError::DType(format!(
                "{self:?} cannot be serialized directly as safetensors dtype"
            ))),
        }
    }

    /// Map to `velta_cann::DType`.
    pub fn to_cann(self) -> velta_cann::DType {
        match self {
            DType::BF16 => velta_cann::DType::BF16,
            DType::F16 => velta_cann::DType::F16,
            DType::F32 => velta_cann::DType::F32,
            DType::I8 => velta_cann::DType::I8,
            DType::U8 => velta_cann::DType::U8,
            DType::Bool => velta_cann::DType::Bool,
            DType::I32 => velta_cann::DType::I32,
            DType::I64 => velta_cann::DType::I64,
            DType::I4 => velta_cann::DType::I4,
            DType::F8E8M0 => velta_cann::DType::F8E8M0,
            DType::F4E2M1 => velta_cann::DType::F4E2M1,
        }
    }

    /// Map from `velta_cann::DType`.
    pub fn from_cann(dt: velta_cann::DType) -> InferResult<Self> {
        match dt {
            velta_cann::DType::BF16 => Ok(DType::BF16),
            velta_cann::DType::F16 => Ok(DType::F16),
            velta_cann::DType::F32 => Ok(DType::F32),
            velta_cann::DType::I8 => Ok(DType::I8),
            velta_cann::DType::U8 => Ok(DType::U8),
            velta_cann::DType::Bool => Ok(DType::Bool),
            velta_cann::DType::I32 => Ok(DType::I32),
            velta_cann::DType::I64 => Ok(DType::I64),
            velta_cann::DType::I4 => Ok(DType::I4),
            velta_cann::DType::F8E8M0 => Ok(DType::F8E8M0),
            velta_cann::DType::F4E2M1 => Ok(DType::F4E2M1),
        }
    }

    /// Compact u8 tag for binary cache formats.
    pub fn to_tag(self) -> u8 {
        match self {
            DType::BF16 => 0,
            DType::F16 => 1,
            DType::F32 => 2,
            DType::I8 => 3,
            DType::I32 => 4,
            DType::I64 => 5,
            DType::I4 => 6,
            DType::U8 => 7,
            DType::Bool => 8,
            DType::F8E8M0 => 9,
            DType::F4E2M1 => 10,
        }
    }

    pub fn from_tag(tag: u8) -> InferResult<Self> {
        match tag {
            0 => Ok(DType::BF16),
            1 => Ok(DType::F16),
            2 => Ok(DType::F32),
            3 => Ok(DType::I8),
            4 => Ok(DType::I32),
            5 => Ok(DType::I64),
            6 => Ok(DType::I4),
            7 => Ok(DType::U8),
            8 => Ok(DType::Bool),
            9 => Ok(DType::F8E8M0),
            10 => Ok(DType::F4E2M1),
            _ => Err(InferError::DType(format!("invalid dtype tag: {tag}"))),
        }
    }

    /// Quantize a single `f32` value to the nearest representable value in `self`.
    #[inline]
    pub fn round_f32(self, v: f32) -> f32 {
        match self {
            DType::BF16 => bf16::from_f32(v).to_f32(),
            DType::F16 => f16::from_f32(v).to_f32(),
            _ => v,
        }
    }
}

/// Physical memory layout of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    Dense,
    FractalNz,
}

impl Layout {
    pub fn to_cann(self) -> velta_cann::Format {
        match self {
            Layout::Dense => velta_cann::Format::Nd,
            Layout::FractalNz => velta_cann::Format::FractalNz,
        }
    }
}

/// Storage tier location of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceLocation {
    Npu,
    Host,
    Disk,
}

/// Logical metadata describing a tensor independent of its physical buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub layout: Layout,
    pub location: DeviceLocation,
}

impl TensorMeta {
    pub fn num_elems(&self) -> usize {
        num_elems_of(&self.shape)
    }

    pub fn byte_len(&self) -> usize {
        self.dtype.byte_len(self.num_elems())
    }
}

/// Safe product of shape dimensions (0-D scalar has 1 element).
pub fn num_elems_of(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

/// Contiguous tensor residing in host RAM with exact byte-level conversions.
#[derive(Debug, Clone)]
pub struct HostTensor {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub data: Vec<u8>,
}

impl HostTensor {
    /// Construct from raw little-endian bytes after validating exact byte length.
    pub fn from_raw(shape: Vec<usize>, dtype: DType, data: Vec<u8>) -> InferResult<Self> {
        let elems = num_elems_of(&shape);
        let expected = dtype.byte_len(elems);
        if data.len() != expected {
            return Err(InferError::Shape(format!(
                "HostTensor byte length mismatch for shape {shape:?} ({dtype:?}): expected {expected}, got {}",
                data.len()
            )));
        }
        Ok(Self { shape, dtype, data })
    }

    /// Encode `f32` values into `F32`, `BF16`, or `F16` host tensor.
    pub fn from_f32(shape: Vec<usize>, values: &[f32], target_dtype: DType) -> InferResult<Self> {
        let elems = num_elems_of(&shape);
        if values.len() != elems {
            return Err(InferError::Shape(format!(
                "HostTensor::from_f32 length mismatch for {shape:?}: expected {elems}, got {}",
                values.len()
            )));
        }
        let data = match target_dtype {
            DType::F32 => {
                let mut out = Vec::with_capacity(elems * 4);
                for &v in values {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            DType::BF16 => {
                let mut out = Vec::with_capacity(elems * 2);
                for &v in values {
                    out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                out
            }
            DType::F16 => {
                let mut out = Vec::with_capacity(elems * 2);
                for &v in values {
                    out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
                out
            }
            other => {
                return Err(InferError::DType(format!(
                    "HostTensor::from_f32 does not support target dtype {other:?}"
                )))
            }
        };
        Ok(Self {
            shape,
            dtype: target_dtype,
            data,
        })
    }

    pub fn from_i64(shape: Vec<usize>, values: &[i64]) -> InferResult<Self> {
        let elems = num_elems_of(&shape);
        if values.len() != elems {
            return Err(InferError::Shape(format!(
                "HostTensor::from_i64 length mismatch for {shape:?}: expected {elems}, got {}",
                values.len()
            )));
        }
        let mut data = Vec::with_capacity(elems * 8);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Ok(Self {
            shape,
            dtype: DType::I64,
            data,
        })
    }

    pub fn from_i32(shape: Vec<usize>, values: &[i32]) -> InferResult<Self> {
        let elems = num_elems_of(&shape);
        if values.len() != elems {
            return Err(InferError::Shape(format!(
                "HostTensor::from_i32 length mismatch for {shape:?}: expected {elems}, got {}",
                values.len()
            )));
        }
        let mut data = Vec::with_capacity(elems * 4);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Ok(Self {
            shape,
            dtype: DType::I32,
            data,
        })
    }

    pub fn from_i8(shape: Vec<usize>, values: &[i8]) -> InferResult<Self> {
        let elems = num_elems_of(&shape);
        if values.len() != elems {
            return Err(InferError::Shape(format!(
                "HostTensor::from_i8 length mismatch for {shape:?}: expected {elems}, got {}",
                values.len()
            )));
        }
        let data: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        Ok(Self {
            shape,
            dtype: DType::I8,
            data,
        })
    }

    pub fn from_u8(shape: Vec<usize>, values: Vec<u8>) -> InferResult<Self> {
        Self::from_raw(shape, DType::U8, values)
    }

    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Self {
        let len = dtype.byte_len(num_elems_of(&shape));
        Self {
            shape,
            dtype,
            data: vec![0u8; len],
        }
    }

    pub fn num_elems(&self) -> usize {
        num_elems_of(&self.shape)
    }

    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    /// Decode floating or integer host tensor into `Vec<f32>`.
    pub fn to_f32_vec(&self) -> InferResult<Vec<f32>> {
        let n = self.num_elems();
        match self.dtype {
            DType::F32 => {
                let mut out = Vec::with_capacity(n);
                for &chunk in self.data.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
                Ok(out)
            }
            DType::BF16 => {
                let mut out = Vec::with_capacity(n);
                for &chunk in self.data.as_chunks::<2>().0 {
                    out.push(bf16::from_le_bytes(chunk).to_f32());
                }
                Ok(out)
            }
            DType::F16 => {
                let mut out = Vec::with_capacity(n);
                for &chunk in self.data.as_chunks::<2>().0 {
                    out.push(f16::from_le_bytes(chunk).to_f32());
                }
                Ok(out)
            }
            DType::I8 => Ok(self.data.iter().map(|&b| (b as i8) as f32).collect()),
            DType::U8 | DType::Bool => Ok(self.data.iter().map(|&b| b as f32).collect()),
            DType::I32 => {
                let mut out = Vec::with_capacity(n);
                for &chunk in self.data.as_chunks::<4>().0 {
                    out.push(i32::from_le_bytes(chunk) as f32);
                }
                Ok(out)
            }
            DType::I64 => {
                let mut out = Vec::with_capacity(n);
                for &chunk in self.data.as_chunks::<8>().0 {
                    out.push(i64::from_le_bytes(chunk) as f32);
                }
                Ok(out)
            }
            DType::I4 => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let byte = self.data[i / 2];
                    let nib = if i.is_multiple_of(2) {
                        byte & 0x0F
                    } else {
                        byte >> 4
                    };
                    out.push(unpack_signed_i4(nib) as f32);
                }
                Ok(out)
            }
            DType::F8E8M0 | DType::F4E2M1 => Err(InferError::DType(format!(
                "to_f32_vec does not decode raw MXFP4/E8M0 dtype {:?}",
                self.dtype
            ))),
        }
    }

    /// Decode `I64` or `I32` tensor into `Vec<i64>`.
    pub fn to_i64_vec(&self) -> InferResult<Vec<i64>> {
        let n = self.num_elems();
        match self.dtype {
            DType::I64 => {
                let mut out = Vec::with_capacity(n);
                for &chunk in self.data.as_chunks::<8>().0 {
                    out.push(i64::from_le_bytes(chunk));
                }
                Ok(out)
            }
            DType::I32 => {
                let mut out = Vec::with_capacity(n);
                for &chunk in self.data.as_chunks::<4>().0 {
                    out.push(i32::from_le_bytes(chunk) as i64);
                }
                Ok(out)
            }
            other => Err(InferError::DType(format!(
                "to_i64_vec requires I32 or I64, got {other:?}"
            ))),
        }
    }

    /// Move-convert into `target_dtype` with ZERO allocation or copy when `self.dtype == target_dtype`.
    pub fn into_dtype(self, target_dtype: DType) -> InferResult<Self> {
        if self.dtype == target_dtype {
            return Ok(self);
        }
        self.cast_to(target_dtype)
    }

    /// Cast floating-point host tensor to `target_dtype`.
    pub fn cast_to(&self, target_dtype: DType) -> InferResult<Self> {
        if self.dtype == target_dtype {
            return Ok(self.clone());
        }
        let vals = self.to_f32_vec()?;
        Self::from_f32(self.shape.clone(), &vals, target_dtype)
    }

    /// Exact byte-level 2D transpose `[rows, cols] -> [cols, rows]`.
    pub fn transpose_2d(&self) -> InferResult<Self> {
        if self.shape.len() != 2 {
            return Err(InferError::Shape(format!(
                "transpose_2d requires 2D tensor, got {:?}",
                self.shape
            )));
        }
        let rows = self.shape[0];
        let cols = self.shape[1];
        let elem_bytes = self.dtype.elem_size_bytes().ok_or_else(|| {
            InferError::DType("transpose_2d does not support packed I4 directly".into())
        })?;
        let mut dst = vec![0u8; self.data.len()];
        for r in 0..rows {
            let src_row = r * cols;
            for c in 0..cols {
                let s = (src_row + c) * elem_bytes;
                let d = (c * rows + r) * elem_bytes;
                dst[d..d + elem_bytes].copy_from_slice(&self.data[s..s + elem_bytes]);
            }
        }
        Ok(Self {
            shape: vec![cols, rows],
            dtype: self.dtype,
            data: dst,
        })
    }

    /// Slice rows `[start_row..start_row+row_count]` along dimension 0 of a contiguous tensor.
    pub fn slice_dim0(&self, start_row: usize, row_count: usize) -> InferResult<Self> {
        if self.shape.is_empty() {
            return Err(InferError::Shape("cannot slice 0D tensor".into()));
        }
        if start_row + row_count > self.shape[0] {
            return Err(InferError::Shape(format!(
                "slice_dim0 [{start_row}..{}) out of bounds for dim0={}",
                start_row + row_count,
                self.shape[0]
            )));
        }
        let elem_bytes = self.dtype.elem_size_bytes().ok_or_else(|| {
            InferError::DType("slice_dim0 does not support packed I4 directly".into())
        })?;
        let inner: usize = self.shape[1..].iter().copied().product();
        let row_bytes = inner * elem_bytes;
        let mut new_shape = self.shape.clone();
        new_shape[0] = row_count;
        let start_b = start_row * row_bytes;
        let end_b = (start_row + row_count) * row_bytes;
        Ok(Self {
            shape: new_shape,
            dtype: self.dtype,
            data: self.data[start_b..end_b].to_vec(),
        })
    }
}

/// Sign-extend a 4-bit two's-complement nibble in `0..16` into `[-8, 7]`.
#[inline]
pub fn unpack_signed_i4(nibble: u8) -> i8 {
    let v = (nibble & 0x0F) as i8;
    if v >= 8 {
        v - 16
    } else {
        v
    }
}

/// Pack two signed 4-bit values `[-8, 7]` into one byte (low nibble = `a`, high nibble = `b`).
#[inline]
pub fn pack_signed_i4(a: i8, b: i8) -> u8 {
    let lo = (a.clamp(-8, 7) as u8) & 0x0F;
    let hi = (b.clamp(-8, 7) as u8) & 0x0F;
    lo | (hi << 4)
}

/// High-precision `f64` cosine similarity between two equal-length `f32` slices.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        if na == 0.0 && nb == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Maximum absolute elementwise error between two `f32` slices.
pub fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Mean absolute elementwise error between two `f32` slices.
pub fn mean_abs_err(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x as f64) - (y as f64)).abs())
        .sum();
    sum / (a.len() as f64)
}

/// Return top-k `(index, value)` sorted descending by value.
pub fn topk_indices(values: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = values.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_f16_roundtrip_and_metrics() {
        let vals = vec![-3.5f32, -0.25, 0.0, 0.125, 1.5, 42.0];
        let t_bf16 = HostTensor::from_f32(vec![2, 3], &vals, DType::BF16).unwrap();
        let back_bf16 = t_bf16.to_f32_vec().unwrap();
        assert!(cosine_similarity(&vals, &back_bf16) > 0.9999);
        assert!(max_abs_err(&vals, &back_bf16) < 0.1);

        let t_f16 = HostTensor::from_f32(vec![2, 3], &vals, DType::F16).unwrap();
        let back_f16 = t_f16.to_f32_vec().unwrap();
        assert!(cosine_similarity(&vals, &back_f16) > 0.99999);

        // Zero-copy into_dtype fast path
        let ptr_before = t_bf16.data.as_ptr();
        let moved = t_bf16.into_dtype(DType::BF16).unwrap();
        assert_eq!(moved.data.as_ptr(), ptr_before);
    }

    #[test]
    fn transpose_2d_exact() {
        let vals = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = HostTensor::from_f32(vec![2, 3], &vals, DType::BF16).unwrap();
        let tt = t.transpose_2d().unwrap();
        assert_eq!(tt.shape, vec![3, 2]);
        assert_eq!(tt.to_f32_vec().unwrap(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn pack_unpack_signed_i4_all_values() {
        for a in -8i8..=7 {
            for b in -8i8..=7 {
                let p = pack_signed_i4(a, b);
                assert_eq!(unpack_signed_i4(p & 0x0F), a);
                assert_eq!(unpack_signed_i4(p >> 4), b);
            }
        }
    }
}
