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
    /// IEEE/OCP 8-bit floating point E4M3FN (`ACL_FLOAT8_E4M3FN = 36`, 1 byte per element).
    F8E4M3FN,
}

impl DType {
    /// Returns the storage size in bytes for `num_elems` elements.
    pub fn byte_len(self, num_elems: usize) -> usize {
        match self {
            DType::I4 | DType::F4E2M1 => num_elems.div_ceil(2),
            DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 | DType::F8E4M3FN => num_elems,
            DType::BF16 | DType::F16 => num_elems * 2,
            DType::F32 | DType::I32 => num_elems * 4,
            DType::I64 => num_elems * 8,
        }
    }

    /// Element byte size for byte-aligned types; returns `None` for packed 4-bit types.
    pub fn elem_size_bytes(self) -> Option<usize> {
        match self {
            DType::I4 | DType::F4E2M1 => None,
            DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 | DType::F8E4M3FN => Some(1),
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
            "F8_E4M3" | "F8_E4M3FN" => Ok(DType::F8E4M3FN),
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
            DType::F8E4M3FN => Ok("F8_E4M3"),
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
            DType::F8E4M3FN => velta_cann::DType::F8E4M3FN,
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
            velta_cann::DType::F8E4M3FN => Ok(DType::F8E4M3FN),
            velta_cann::DType::I16 | velta_cann::DType::U32 | velta_cann::DType::F64 => Err(
                InferError::DType(format!("unsupported velta-cann dtype in velta-infer: {dt:?}")),
            ),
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
            DType::F8E4M3FN => 11,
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
            11 => Ok(DType::F8E4M3FN),
            _ => Err(InferError::DType(format!("invalid dtype tag: {tag}"))),
        }
    }

    /// Quantize a single `f32` value to the nearest representable value in `self`.
    #[inline]
    pub fn round_f32(self, v: f32) -> f32 {
        match self {
            DType::BF16 => bf16::from_f32(v).to_f32(),
            DType::F16 => f16::from_f32(v).to_f32(),
            DType::F8E4M3FN => f8e4m3fn_to_f32(f32_to_f8e4m3fn(v)),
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
            DType::F8E4M3FN => values.iter().map(|&v| f32_to_f8e4m3fn(v)).collect(),
            DType::F8E8M0 => values.iter().map(|&v| f32_to_e8m0(v)).collect(),
            DType::F4E2M1 => {
                let mut out = vec![0u8; elems.div_ceil(2)];
                for i in (0..elems).step_by(2) {
                    let lo = f32_to_f4e2m1(values[i]);
                    let hi = if i + 1 < elems {
                        f32_to_f4e2m1(values[i + 1])
                    } else {
                        0
                    };
                    out[i / 2] = pack_f4e2m1_pair(lo, hi);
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
            DType::F8E4M3FN => Ok(self.data.iter().map(|&b| f8e4m3fn_to_f32(b)).collect()),
            DType::F8E8M0 => Ok(self.data.iter().map(|&b| e8m0_to_f32(b)).collect()),
            DType::F4E2M1 => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let (lo, hi) = unpack_f4e2m1_pair(self.data[i / 2]);
                    let nib = if i.is_multiple_of(2) { lo } else { hi };
                    out.push(f4e2m1_to_f32(nib));
                }
                Ok(out)
            }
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

/// Exact OCP/IEEE FP8 E4M3FN (`1 sign | 4 exp (bias=7) | 3 mantissa`, no Inf, `0x7F`/`0xFF` NaN) -> `f32`.
#[inline]
pub fn f8e4m3fn_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        // Subnormal: (-1)^sign * 2^(-6) * (mant / 8) = (-1)^sign * mant * 2^(-9)
        let v = (mant as f32) * (1.0 / 512.0);
        return if sign == 1 { -v } else { v };
    }
    let f32_bits = ((sign as u32) << 31) | (((exp as u32) + 120) << 23) | ((mant as u32) << 20);
    f32::from_bits(f32_bits)
}

/// Exact `f32` -> OCP/IEEE FP8 E4M3FN (`round-to-nearest-even`, saturating finite overflow/Inf to `±448.0`, NaN -> `0x7F`/`0xFF`).
#[inline]
pub fn f32_to_f8e4m3fn(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign_bit = ((bits >> 24) & 0x80) as u8;
    if v.is_nan() {
        return sign_bit | 0x7F;
    }
    let abs_v = v.abs();
    if abs_v == 0.0 {
        return sign_bit;
    }
    if abs_v >= 448.0 {
        return sign_bit | 0x7E;
    }
    // Subnormal range: abs_v < 2^(-6) = 0.015625
    if abs_v < 0.015625 {
        let scaled = abs_v * 512.0; // in (0.0, 8.0)
        let q = scaled.round_ties_even() as u8;
        if q >= 8 {
            return sign_bit | 0x08; // rounded up to minimum normal (exp=1, mant=0)
        }
        return sign_bit | q;
    }
    // Normal range: 2^(-6) <= abs_v < 448.0
    let f_exp = (((bits >> 23) & 0xFF) as i32) - 127; // -6..=8
    let f_mant = bits & 0x007F_FFFF;
    let m3 = f_mant >> 20;
    let rem = f_mant & 0x000F_FFFF;
    let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) == 1);
    let mut e = (f_exp + 7) as u8;
    let mut m = (m3 as u8) + u8::from(round_up);
    if m == 8 {
        m = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && m >= 7) {
        sign_bit | 0x7E
    } else {
        sign_bit | (e << 3) | m
    }
}

/// Exact 16-entry OCP MXFP4 (`E2M1`) lookup table.
const F4E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact OCP MXFP4 `E2M1` 4-bit nibble -> `f32`.
#[inline]
pub fn f4e2m1_to_f32(nibble: u8) -> f32 {
    F4E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Exact `f32` -> OCP MXFP4 `E2M1` 4-bit nibble (`round-to-nearest-even`, saturating to `±6.0`).
#[inline]
pub fn f32_to_f4e2m1(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x08u8 } else { 0x00u8 };
    let a = v.abs();
    // Exact ties-to-even boundaries between [0.0(0), 0.5(1), 1.0(2), 1.5(3), 2.0(4), 3.0(5), 4.0(6), 6.0(7)]
    let code = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | code
}

/// Pack two 4-bit `F4E2M1` nibbles into one byte (low nibble = `lo`, high nibble = `hi`).
#[inline]
pub fn pack_f4e2m1_pair(lo: u8, hi: u8) -> u8 {
    (lo & 0x0F) | ((hi & 0x0F) << 4)
}

/// Unpack one byte into `(low_nibble, high_nibble)` `F4E2M1` codes.
#[inline]
pub fn unpack_f4e2m1_pair(byte: u8) -> (u8, u8) {
    (byte & 0x0F, (byte >> 4) & 0x0F)
}

/// Exact OCP MX `E8M0` unsigned exponent scale (bias = 127, `0xFF` = NaN) -> `f32`.
#[inline]
pub fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0xFF {
        return f32::NAN;
    }
    if b == 0 {
        // 2^(-127) exact IEEE f32 subnormal
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits((b as u32) << 23)
}

/// Exact `f32` -> OCP MX `E8M0` unsigned exponent scale (nearest power of 2, bias = 127, `0xFF` = NaN).
#[inline]
pub fn f32_to_e8m0(v: f32) -> u8 {
    if v.is_nan() {
        return 0xFF;
    }
    let a = v.abs();
    if a == 0.0 {
        return 0x00;
    }
    if a.is_infinite() {
        return 0xFE;
    }
    let bits = a.to_bits();
    let raw_exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if raw_exp == 0 {
        // f32 subnormals have value `mant * 2^-149`.
        // `e8m0=0x00` is `2^-127` (`mant = 0x0040_0000`), `e8m0=0x01` is `2^-126` (`raw_exp = 1`).
        // Geometric midpoint `2^-127 * sqrt(2)` corresponds to `mant = 4194304 * sqrt(2) = 5931641.6` -> `0x005A_827A`.
        return if mant >= 0x005A_827A { 0x01 } else { 0x00 };
    }
    if raw_exp >= 254 {
        return 0xFE;
    }
    // Nearest power-of-2 threshold: sqrt(2) - 1 = 0.41421356 -> 0x0035_04F3 in 23-bit mantissa.
    if mant >= 0x0035_04F3 {
        ((raw_exp + 1).min(254)) as u8
    } else {
        raw_exp as u8
    }
}

/// Exact `f32` -> OCP MX `E8M0` ceiling power-of-2 scale (`2^(e-127) >= |v|`, bias = 127, `0xFF` = NaN).
///
/// Preferred when computing shared MXFP4 block scales from `max_abs / 6.0` so peak group values
/// never clip against the `±6.0` E2M1 ceiling.
#[inline]
pub fn f32_to_e8m0_ceil(v: f32) -> u8 {
    if v.is_nan() {
        return 0xFF;
    }
    let a = v.abs();
    if a == 0.0 {
        return 0x00;
    }
    if a.is_infinite() {
        return 0xFE;
    }
    let bits = a.to_bits();
    let raw_exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if raw_exp == 0 {
        // `2^-127` is `mant = 0x0040_0000`; anything strictly above needs `2^-126` (`0x01`).
        return if mant > 0x0040_0000 { 0x01 } else { 0x00 };
    }
    if raw_exp >= 254 {
        return 0xFE;
    }
    if mant > 0 {
        ((raw_exp + 1).min(254)) as u8
    } else {
        raw_exp as u8
    }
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

    #[test]
    fn fp8_e4m3fn_exact_roundtrip_all_256_and_specials() {
        // Special values
        assert_eq!(f8e4m3fn_to_f32(0x00), 0.0);
        assert!(f8e4m3fn_to_f32(0x00).is_sign_positive());
        assert_eq!(f8e4m3fn_to_f32(0x80), 0.0);
        assert!(f8e4m3fn_to_f32(0x80).is_sign_negative());
        assert_eq!(f8e4m3fn_to_f32(0x7E), 448.0);
        assert_eq!(f8e4m3fn_to_f32(0xFE), -448.0);
        assert!(f8e4m3fn_to_f32(0x7F).is_nan());
        assert!(f8e4m3fn_to_f32(0xFF).is_nan());
        assert_eq!(f8e4m3fn_to_f32(0x01), 1.0 / 512.0); // min subnormal
        assert_eq!(f8e4m3fn_to_f32(0x07), 7.0 / 512.0); // max subnormal
        assert_eq!(f8e4m3fn_to_f32(0x08), 1.0 / 64.0); // min normal
        assert_eq!(f8e4m3fn_to_f32(0x38), 1.0);

        // Overflow saturates cleanly to ±448.0 (no Inf in E4M3FN)
        assert_eq!(f32_to_f8e4m3fn(500.0), 0x7E);
        assert_eq!(f32_to_f8e4m3fn(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_f8e4m3fn(-1000.0), 0xFE);
        assert_eq!(f32_to_f8e4m3fn(f32::NEG_INFINITY), 0xFE);
        assert_eq!(f32_to_f8e4m3fn(f32::NAN) & 0x7F, 0x7F);

        // Exhaustive bit-exact roundtrip across ALL 254 non-NaN encodings!
        for b in 0u8..=255 {
            if (b & 0x7F) == 0x7F {
                assert!(f8e4m3fn_to_f32(b).is_nan());
            } else {
                let v = f8e4m3fn_to_f32(b);
                let back = f32_to_f8e4m3fn(v);
                assert_eq!(back, b, "FP8 E4M3FN roundtrip failed for 0x{b:02X} (v={v})");
            }
        }

        // HostTensor + safetensors dtype tag roundtrip
        assert_eq!(DType::from_safetensors("F8_E4M3").unwrap(), DType::F8E4M3FN);
        assert_eq!(DType::F8E4M3FN.to_safetensors().unwrap(), "F8_E4M3");
        let vals = vec![-448.0, -1.5, -0.001953125, 0.0, 0.015625, 1.0, 448.0];
        let ht = HostTensor::from_f32(vec![vals.len()], &vals, DType::F8E4M3FN).unwrap();
        assert_eq!(ht.to_f32_vec().unwrap(), vals);
    }

    #[test]
    fn mxfp4_e2m1_and_e8m0_exact_roundtrip() {
        let expected_lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (code, &exp) in expected_lut.iter().enumerate() {
            let v = f4e2m1_to_f32(code as u8);
            assert_eq!(v.to_bits(), exp.to_bits());
            assert_eq!(f32_to_f4e2m1(v), code as u8);
        }
        // Saturation & ties-to-even checks
        assert_eq!(f32_to_f4e2m1(10.0), 7);
        assert_eq!(f32_to_f4e2m1(-10.0), 15);
        assert_eq!(f32_to_f4e2m1(0.25), 0); // tie -> 0.0 (even)
        assert_eq!(f32_to_f4e2m1(0.75), 2); // tie -> 1.0 (even)
        assert_eq!(f32_to_f4e2m1(2.5), 4); // tie -> 2.0 (even)

        for lo in 0u8..16 {
            for hi in 0u8..16 {
                let p = pack_f4e2m1_pair(lo, hi);
                assert_eq!(unpack_f4e2m1_pair(p), (lo, hi));
            }
        }

        // E8M0 exhaustive roundtrip across ALL 256 encodings
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(126), 0.5);
        assert!(e8m0_to_f32(0xFF).is_nan());
        assert_eq!(f32_to_e8m0(f32::NAN), 0xFF);
        assert_eq!(f32_to_e8m0_ceil(f32::NAN), 0xFF);
        for b in 0u8..=254 {
            let v = e8m0_to_f32(b);
            assert!(v > 0.0 && v.is_finite());
            assert_eq!(f32_to_e8m0(v), b, "E8M0 roundtrip failed for {b} (v={v})");
            assert_eq!(f32_to_e8m0_ceil(v), b, "E8M0 ceil roundtrip failed for {b} (v={v})");
        }

        // Subnormal boundary `[2^-127 * sqrt(2), 2^-126)` -> 0x01, below -> 0x00
        let sub_exact_m127 = f32::from_bits(0x0040_0000);
        let sub_above_m127 = f32::from_bits(0x0040_0001);
        let sub_just_below = f32::from_bits(0x005A_8279);
        let sub_just_above = f32::from_bits(0x005A_827A);
        assert_eq!(f32_to_e8m0(sub_exact_m127), 0x00);
        assert_eq!(f32_to_e8m0(sub_just_below), 0x00);
        assert_eq!(f32_to_e8m0(sub_just_above), 0x01);
        assert_eq!(f32_to_e8m0(f32::from_bits(0x007F_FFFF)), 0x01);

        // Ceiling power-of-2 checks (including peak 7.8 / 6.0 = 1.3 -> 2.0)
        assert_eq!(f32_to_e8m0_ceil(sub_exact_m127), 0x00);
        assert_eq!(f32_to_e8m0_ceil(sub_above_m127), 0x01);
        assert_eq!(f32_to_e8m0_ceil(7.8 / 6.0), 128);
        assert_eq!(e8m0_to_f32(f32_to_e8m0_ceil(7.8 / 6.0)), 2.0);
    }
}
