//! Safe validated tensor views ([`TensorView`]) and two-stage ACLNN operator dispatcher ([`AclnnOps`]).

use crate::arena::WorkspaceArena;
use crate::error::{CannError, CannResult};
use crate::ffi::aclnn::{self as ffi_aclnn, TensorDesc};
use crate::runtime::{CannRuntime, DType, DeviceBuffer, Format, Scalar, Stream};

fn checked_num_elems(shape: &[i64]) -> CannResult<usize> {
    let mut total: usize = 1;
    for &dim in shape {
        if dim < 0 {
            return Err(CannError::InvalidShape(format!(
                "dimension must be non-negative, got {dim} in shape {shape:?}"
            )));
        }
        let d = usize::try_from(dim).map_err(|_| {
            CannError::InvalidShape(format!("dimension {dim} exceeds usize in shape {shape:?}"))
        })?;
        total = total.checked_mul(d).ok_or_else(|| {
            CannError::InvalidShape(format!("element count overflow for shape {shape:?}"))
        })?;
    }
    Ok(total)
}

fn compute_contiguous_strides(shape: &[i64]) -> CannResult<Vec<i64>> {
    let mut strides = vec![0i64; shape.len()];
    let mut acc: i64 = 1;
    for i in (0..shape.len()).rev() {
        let dim = shape[i];
        if dim < 0 {
            return Err(CannError::InvalidShape(format!(
                "dimension must be non-negative, got {dim} in shape {shape:?}"
            )));
        }
        strides[i] = acc;
        acc = acc.checked_mul(dim.max(1)).ok_or_else(|| {
            CannError::InvalidShape(format!("stride overflow for shape {shape:?}"))
        })?;
    }
    Ok(strides)
}

fn required_storage_elems(shape: &[i64], strides: &[i64]) -> CannResult<usize> {
    if shape.len() != strides.len() {
        return Err(CannError::InvalidShape(format!(
            "shape rank {} does not match strides rank {}",
            shape.len(),
            strides.len()
        )));
    }
    for &dim in shape {
        if dim < 0 {
            return Err(CannError::InvalidShape(format!(
                "dimension must be non-negative, got {dim} in shape {shape:?}"
            )));
        }
    }
    for &stride in strides {
        if stride < 0 {
            return Err(CannError::InvalidShape(format!(
                "stride must be non-negative, got {stride} in strides {strides:?}"
            )));
        }
    }
    if shape.contains(&0) {
        return Ok(0);
    }

    let mut max_idx: usize = 0;
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        let extent = usize::try_from(dim - 1).map_err(|_| {
            CannError::InvalidShape(format!("dimension {dim} exceeds usize in shape {shape:?}"))
        })?;
        let step = usize::try_from(stride).map_err(|_| {
            CannError::InvalidShape(format!(
                "stride {stride} exceeds usize in strides {strides:?}"
            ))
        })?;
        let span = extent.checked_mul(step).ok_or_else(|| {
            CannError::InvalidShape(format!(
                "stride span overflow for shape {shape:?}, strides {strides:?}"
            ))
        })?;
        max_idx = max_idx.checked_add(span).ok_or_else(|| {
            CannError::InvalidShape(format!(
                "storage index overflow for shape {shape:?}, strides {strides:?}"
            ))
        })?;
    }

    max_idx.checked_add(1).ok_or_else(|| {
        CannError::InvalidShape(format!(
            "storage element count overflow for shape {shape:?}, strides {strides:?}"
        ))
    })
}

fn fractal_nz_storage_dims(shape: &[i64], dtype: DType) -> CannResult<Vec<i64>> {
    if shape.len() < 2 {
        return Err(CannError::InvalidShape(format!(
            "Format::FractalNz requires rank >= 2, got shape {shape:?}"
        )));
    }
    // DaVinci Cube 32-byte fractal line width (`c0 * elem_bytes == 32`).
    let c0: i64 = match dtype {
        DType::I4 | DType::F4E2M1 => 64,
        DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 | DType::F8E4M3FN => 32,
        DType::F16 | DType::BF16 | DType::I16 => 16,
        DType::F32 | DType::I32 | DType::U32 => 8,
        DType::I64 | DType::F64 => 4,
    };
    let rank = shape.len();
    let m = shape[rank - 2];
    let n = shape[rank - 1];
    let n1 = n
        .checked_add(c0 - 1)
        .ok_or_else(|| CannError::InvalidShape(format!("NZ N-dim overflow for shape {shape:?}")))?
        / c0;
    let m1 = m
        .checked_add(15)
        .ok_or_else(|| CannError::InvalidShape(format!("NZ M-dim overflow for shape {shape:?}")))?
        / 16;

    let mut dims = Vec::with_capacity(rank + 2);
    dims.extend_from_slice(&shape[..rank - 2]);
    dims.push(n1);
    dims.push(m1);
    dims.push(16);
    dims.push(c0);
    Ok(dims)
}

/// Resolves the physical row-major base shape for a contiguous or last-2-axes-transposed tensor
/// (rank >= 2), rejecting arbitrary non-contiguous strided views.
fn nz_physical_base_shape(shape: &[i64], strides: &[i64]) -> CannResult<Vec<i64>> {
    if shape.len() < 2 {
        return Err(CannError::InvalidShape(format!(
            "Format::FractalNz requires rank >= 2, got shape {shape:?}"
        )));
    }
    if shape.len() != strides.len() {
        return Err(CannError::InvalidShape(format!(
            "shape rank {} does not match strides rank {}",
            shape.len(),
            strides.len()
        )));
    }
    let contig_strides = compute_contiguous_strides(shape)?;
    if strides == contig_strides.as_slice() {
        return Ok(shape.to_vec());
    }
    let rank = shape.len();
    let mut phys = shape.to_vec();
    phys.swap(rank - 2, rank - 1);
    let mut transposed_strides = compute_contiguous_strides(&phys)?;
    transposed_strides.swap(rank - 2, rank - 1);
    if strides == transposed_strides.as_slice() {
        return Ok(phys);
    }
    Err(CannError::InvalidShape(format!(
        "Format::FractalNz only supports contiguous or last-2-axes-transposed views, got shape {shape:?} with strides {strides:?}"
    )))
}

fn capacity_elems_for_bytes(byte_len: usize, dtype: DType) -> CannResult<usize> {
    match dtype {
        DType::F32 | DType::I32 | DType::U32 => Ok(byte_len / 4),
        DType::F16 | DType::BF16 | DType::I16 => Ok(byte_len / 2),
        DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 | DType::F8E4M3FN => Ok(byte_len),
        DType::I64 | DType::F64 => Ok(byte_len / 8),
        DType::I4 | DType::F4E2M1 => byte_len.checked_mul(2).ok_or_else(|| {
            CannError::InvalidShape(format!(
                "4-bit packed element capacity overflow for {byte_len} bytes"
            ))
        }),
    }
}

/// Validated view over a [`DeviceBuffer`] describing logical shape, strides, dtype, and layout.
#[derive(Debug, Clone)]
pub struct TensorView {
    pub buf: DeviceBuffer,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
    pub dtype: DType,
    pub format: Format,
}

impl TensorView {
    /// Creates a row-major contiguous `Format::Nd` tensor view after validating buffer bounds.
    pub fn contiguous(buf: DeviceBuffer, shape: Vec<i64>, dtype: DType) -> CannResult<Self> {
        let num_elems = checked_num_elems(&shape)?;
        let strides = compute_contiguous_strides(&shape)?;
        let needed_bytes = dtype.checked_byte_len(num_elems).ok_or_else(|| {
            CannError::InvalidShape(format!(
                "byte length overflow for shape {shape:?} and dtype {dtype:?}"
            ))
        })?;
        if needed_bytes > buf.byte_len() {
            return Err(CannError::OutOfBounds {
                offset: 0,
                len: needed_bytes,
                capacity: buf.byte_len(),
            });
        }
        Ok(Self {
            buf,
            shape,
            strides,
            dtype,
            format: Format::Nd,
        })
    }

    /// Creates a strided `Format::Nd` tensor view after validating non-negativity and buffer bounds.
    pub fn with_strides(
        buf: DeviceBuffer,
        shape: Vec<i64>,
        strides: Vec<i64>,
        dtype: DType,
    ) -> CannResult<Self> {
        let _ = checked_num_elems(&shape)?;
        let storage_elems = required_storage_elems(&shape, &strides)?;
        let needed_bytes = dtype.checked_byte_len(storage_elems).ok_or_else(|| {
            CannError::InvalidShape(format!(
                "byte length overflow for shape {shape:?}, strides {strides:?}, dtype {dtype:?}"
            ))
        })?;
        if needed_bytes > buf.byte_len() {
            return Err(CannError::OutOfBounds {
                offset: 0,
                len: needed_bytes,
                capacity: buf.byte_len(),
            });
        }
        Ok(Self {
            buf,
            shape,
            strides,
            dtype,
            format: Format::Nd,
        })
    }

    /// Sets the CANN physical tensor layout format (`Format::Nd` or `Format::FractalNz`).
    pub fn with_format(mut self, format: Format) -> Self {
        self.format = format;
        self
    }

    /// Returns a zero-copy 2D transpose view swapping dimensions and strides `(0, 1)`.
    pub fn transpose_2d(&self) -> CannResult<Self> {
        if self.shape.len() != 2 || self.strides.len() != 2 {
            return Err(CannError::InvalidShape(format!(
                "transpose_2d requires rank-2 tensor, got shape {:?} with strides {:?}",
                self.shape, self.strides
            )));
        }
        Ok(Self {
            buf: self.buf.clone(),
            shape: vec![self.shape[1], self.shape[0]],
            strides: vec![self.strides[1], self.strides[0]],
            dtype: self.dtype,
            format: self.format,
        })
    }

    /// Returns `true` if elements follow row-major contiguous layout in memory.
    pub fn is_contiguous(&self) -> bool {
        if self.shape.len() != self.strides.len() {
            return false;
        }
        if self.shape.iter().any(|&d| d < 0) || self.strides.iter().any(|&s| s < 0) {
            return false;
        }
        if self.shape.contains(&0) {
            return true;
        }
        let mut expected_stride: i64 = 1;
        for (&dim, &stride) in self.shape.iter().zip(self.strides.iter()).rev() {
            if dim != 1 {
                if stride != expected_stride {
                    return false;
                }
                match expected_stride.checked_mul(dim) {
                    Some(next) => expected_stride = next,
                    None => return false,
                }
            }
        }
        true
    }

    /// Zero-copy reshape preserving element count; requires a contiguous `Format::Nd` view.
    pub fn reshape(&self, new_shape: Vec<i64>) -> CannResult<Self> {
        if self.format != Format::Nd {
            return Err(CannError::InvalidShape(format!(
                "reshape requires Format::Nd, got {:?}",
                self.format
            )));
        }
        if !self.is_contiguous() {
            return Err(CannError::InvalidShape(format!(
                "reshape requires contiguous tensor (shape {:?}, strides {:?})",
                self.shape, self.strides
            )));
        }
        let old_elems = checked_num_elems(&self.shape)?;
        let new_elems = checked_num_elems(&new_shape)?;
        if old_elems != new_elems {
            return Err(CannError::InvalidShape(format!(
                "cannot reshape tensor of {old_elems} elements ({:?}) to {new_elems} elements ({new_shape:?})",
                self.shape
            )));
        }
        let strides = compute_contiguous_strides(&new_shape)?;
        Ok(Self {
            buf: self.buf.clone(),
            shape: new_shape,
            strides,
            dtype: self.dtype,
            format: self.format,
        })
    }

    /// Returns total logical element count (`1` for 0-D scalar tensors, `0` if any dim is `0`).
    pub fn num_elems(&self) -> usize {
        checked_num_elems(&self.shape).unwrap_or(0)
    }

    pub(crate) fn to_ffi_desc(&self) -> CannResult<TensorDesc<'_>> {
        let _ = checked_num_elems(&self.shape)?;
        let storage_elems = required_storage_elems(&self.shape, &self.strides)?;

        let (storage_dims, required_elems) = match self.format {
            Format::FractalNz => {
                let base_shape = nz_physical_base_shape(&self.shape, &self.strides)?;
                let nz_dims = fractal_nz_storage_dims(&base_shape, self.dtype)?;
                let nz_elems = checked_num_elems(&nz_dims)?;
                (nz_dims, nz_elems.max(storage_elems))
            }
            Format::Nd | Format::Nchw | Format::Ncl => {
                let dims = if self.is_contiguous() {
                    self.shape.clone()
                } else if self.shape.len() == 2
                    && self.shape[0] > 0
                    && self.shape[1] > 0
                    && self.strides[0] == 1
                    && self.strides[1] == self.shape[0]
                {
                    // Exact 2D transpose of a contiguous `[shape[1], shape[0]]` buffer.
                    vec![self.shape[1], self.shape[0]]
                } else {
                    vec![i64::try_from(storage_elems).map_err(|_| {
                        CannError::InvalidShape(format!(
                            "storage element count {storage_elems} exceeds i64"
                        ))
                    })?]
                };
                (dims, storage_elems)
            }
        };

        let needed_bytes = self.dtype.checked_byte_len(required_elems).ok_or_else(|| {
            CannError::InvalidShape(format!(
                "byte length overflow for storage dims {storage_dims:?} and dtype {:?}",
                self.dtype
            ))
        })?;
        if needed_bytes > self.buf.byte_len() {
            return Err(CannError::OutOfBounds {
                offset: 0,
                len: needed_bytes,
                capacity: self.buf.byte_len(),
            });
        }

        Ok(TensorDesc {
            slab: self.buf.slab(),
            byte_offset: self.buf.byte_offset(),
            shape: &self.shape,
            strides: &self.strides,
            dtype_acl: self.dtype.to_acl(),
            format_acl: self.format.to_acl(),
            storage_dims,
        })
    }
}

/// Safe dispatcher for all verified CANN 9.2.1 ACLNN operators.
#[derive(Debug, Clone, Copy)]
pub struct AclnnOps<'a> {
    rt: &'a CannRuntime,
}

impl<'a> AclnnOps<'a> {
    pub(crate) fn new(rt: &'a CannRuntime) -> Self {
        Self { rt }
    }

    /// 2D matrix multiply (`aclnnMm`): `out = a @ b`.
    pub fn mm(
        &self,
        a: &TensorView,
        b: &TensorView,
        out: &TensorView,
        cube_math_type: i8,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let da = a.to_ffi_desc()?;
        let db = b.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::mm(
            self.rt.ctx(),
            &da,
            &db,
            &dout,
            cube_math_type,
            ws,
            stream.raw(),
        )
    }

    /// General N-D matrix multiply (`aclnnMatmul`): `out = a @ b`.
    pub fn matmul(
        &self,
        a: &TensorView,
        b: &TensorView,
        out: &TensorView,
        cube_math_type: i8,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let da = a.to_ffi_desc()?;
        let db = b.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::matmul(
            self.rt.ctx(),
            &da,
            &db,
            &dout,
            cube_math_type,
            ws,
            stream.raw(),
        )
    }

    /// 3D batched matrix multiply (`aclnnBatchMatMul`): `out = bmm(a, b)`.
    pub fn bmm(
        &self,
        a: &TensorView,
        b: &TensorView,
        out: &TensorView,
        cube_math_type: i8,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let da = a.to_ffi_desc()?;
        let db = b.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::bmm(
            self.rt.ctx(),
            &da,
            &db,
            &dout,
            cube_math_type,
            ws,
            stream.raw(),
        )
    }

    /// RMS normalization (`aclnnRmsNorm`). `rstd_out` is required (`F32`, shape `[..., 1]`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        x: &TensorView,
        gamma: &TensorView,
        epsilon: f64,
        y_out: &TensorView,
        rstd_out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dg = gamma.to_ffi_desc()?;
        let dy = y_out.to_ffi_desc()?;
        let dr = rstd_out.to_ffi_desc()?;
        ffi_aclnn::rms_norm(
            self.rt.ctx(),
            &dx,
            &dg,
            epsilon,
            &dy,
            &dr,
            ws,
            stream.raw(),
        )
    }

    /// Fused residual add + RMS normalization (`aclnnAddRmsNorm`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_norm(
        &self,
        x1: &TensorView,
        x2: &TensorView,
        gamma: &TensorView,
        epsilon: f64,
        y_out: &TensorView,
        rstd_out: &TensorView,
        x_out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx1 = x1.to_ffi_desc()?;
        let dx2 = x2.to_ffi_desc()?;
        let dg = gamma.to_ffi_desc()?;
        let dy = y_out.to_ffi_desc()?;
        let dr = rstd_out.to_ffi_desc()?;
        let dxo = x_out.to_ffi_desc()?;
        ffi_aclnn::add_rms_norm(
            self.rt.ctx(),
            &dx1,
            &dx2,
            &dg,
            epsilon,
            &dy,
            &dr,
            &dxo,
            ws,
            stream.raw(),
        )
    }

    /// Rotary position embedding (`aclnnRotaryPositionEmbedding`). `mode`: `0 = half`, `2 = interleave`.
    #[allow(clippy::too_many_arguments)]
    pub fn rotary_pos_emb(
        &self,
        x: &TensorView,
        cos: &TensorView,
        sin: &TensorView,
        mode: i64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dcos = cos.to_ffi_desc()?;
        let dsin = sin.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::rotary_pos_emb(
            self.rt.ctx(),
            &dx,
            &dcos,
            &dsin,
            mode,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// SiLU activation (`aclnnSilu`).
    pub fn silu(
        &self,
        x: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::silu(self.rt.ctx(), &dx, &dout, ws, stream.raw())
    }

    /// Elementwise multiplication (`aclnnMul`).
    pub fn mul(
        &self,
        a: &TensorView,
        b: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let da = a.to_ffi_desc()?;
        let db = b.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::mul(self.rt.ctx(), &da, &db, &dout, ws, stream.raw())
    }

    /// Elementwise multiplication by scalar (`aclnnMuls`).
    pub fn muls(
        &self,
        x: &TensorView,
        other: f32,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::muls(self.rt.ctx(), &dx, other, &dout, ws, stream.raw())
    }

    /// Elementwise addition (`aclnnAdd`): `out = a + alpha * b`.
    pub fn add(
        &self,
        a: &TensorView,
        b: &TensorView,
        alpha: f32,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let da = a.to_ffi_desc()?;
        let db = b.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::add(self.rt.ctx(), &da, &db, alpha, &dout, ws, stream.raw())
    }

    /// In-place addition (`aclnnInplaceAdd`): `self_ref += alpha * other`.
    pub fn inplace_add(
        &self,
        self_ref: &TensorView,
        other: &TensorView,
        alpha: f32,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dref = self_ref.to_ffi_desc()?;
        let dother = other.to_ffi_desc()?;
        ffi_aclnn::inplace_add(self.rt.ctx(), &dref, &dother, alpha, ws, stream.raw())
    }

    /// Elementwise subtraction (`aclnnSub`): `out = a - alpha * b`.
    pub fn sub(
        &self,
        a: &TensorView,
        b: &TensorView,
        alpha: f32,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let da = a.to_ffi_desc()?;
        let db = b.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::sub(self.rt.ctx(), &da, &db, alpha, &dout, ws, stream.raw())
    }

    /// Elementwise division (`aclnnDiv`): `out = a / b`.
    pub fn div(
        &self,
        a: &TensorView,
        b: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let da = a.to_ffi_desc()?;
        let db = b.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::div(self.rt.ctx(), &da, &db, &dout, ws, stream.raw())
    }

    /// Softmax along `dim` (`aclnnSoftmax`).
    pub fn softmax(
        &self,
        x: &TensorView,
        dim: i64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::softmax(self.rt.ctx(), &dx, dim, &dout, ws, stream.raw())
    }

    /// Type cast (`aclnnCast`) converting `x` into `dtype` written to `out`.
    pub fn cast(
        &self,
        x: &TensorView,
        dtype: DType,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::cast(self.rt.ctx(), &dx, dtype.to_acl(), &dout, ws, stream.raw())
    }

    /// Embedding table lookup (`aclnnEmbedding`).
    pub fn embedding(
        &self,
        weight: &TensorView,
        indices: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dw = weight.to_ffi_desc()?;
        let di = indices.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::embedding(self.rt.ctx(), &dw, &di, &dout, ws, stream.raw())
    }

    /// In-place tensor copy (`aclnnInplaceCopy`), supporting non-contiguous views.
    pub fn inplace_copy(
        &self,
        self_ref: &TensorView,
        src: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dref = self_ref.to_ffi_desc()?;
        let dsrc = src.to_ffi_desc()?;
        ffi_aclnn::inplace_copy(self.rt.ctx(), &dref, &dsrc, ws, stream.raw())
    }

    /// Sigmoid activation (`aclnnSigmoid`).
    pub fn sigmoid(
        &self,
        x: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::sigmoid(self.rt.ctx(), &dx, &dout, ws, stream.raw())
    }

    /// Softplus activation (`aclnnSoftplus`) with scalar `beta` and `threshold`.
    #[allow(clippy::too_many_arguments)]
    pub fn softplus(
        &self,
        x: &TensorView,
        beta: f32,
        threshold: f32,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::softplus(self.rt.ctx(), &dx, beta, threshold, &dout, ws, stream.raw())
    }

    /// Elementwise exponential (`aclnnExp`).
    pub fn exp(
        &self,
        x: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::exp(self.rt.ctx(), &dx, &dout, ws, stream.raw())
    }

    /// Elementwise reciprocal square root (`aclnnRsqrt`).
    pub fn rsqrt(
        &self,
        x: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::rsqrt(self.rt.ctx(), &dx, &dout, ws, stream.raw())
    }

    /// ArgMax reduction along `dim` (`aclnnArgMax`).
    #[allow(clippy::too_many_arguments)]
    pub fn argmax(
        &self,
        x: &TensorView,
        dim: i64,
        keepdim: bool,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::argmax(self.rt.ctx(), &dx, dim, keepdim, &dout, ws, stream.raw())
    }

    /// Prefill flash attention (`aclnnPromptFlashAttentionV3`).
    #[allow(clippy::too_many_arguments)]
    pub fn prompt_flash_attention_v3(
        &self,
        q: &TensorView,
        k: &TensorView,
        v: &TensorView,
        atten_mask: Option<&TensorView>,
        actual_seq_len: Option<&[i64]>,
        actual_seq_len_kv: Option<&[i64]>,
        num_heads: i64,
        num_kv_heads: i64,
        scale: f64,
        pre_tokens: i64,
        next_tokens: i64,
        input_layout: &str,
        sparse_mode: i64,
        inner_precise: i64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dq = q.to_ffi_desc()?;
        let dk = k.to_ffi_desc()?;
        let dv = v.to_ffi_desc()?;
        let dmask = atten_mask.map(TensorView::to_ffi_desc).transpose()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::prompt_flash_attention_v3(
            self.rt.ctx(),
            &dq,
            &dk,
            &dv,
            dmask.as_ref(),
            actual_seq_len,
            actual_seq_len_kv,
            num_heads,
            num_kv_heads,
            scale,
            pre_tokens,
            next_tokens,
            input_layout,
            sparse_mode,
            inner_precise,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// Incremental decode flash attention (`aclnnIncreFlashAttentionV4`).
    ///
    /// Wraps `k` and `v` as 1-element `aclTensorList`s and `actual_seq_len` as an `aclIntArray`.
    #[allow(clippy::too_many_arguments)]
    pub fn incre_flash_attention_v4(
        &self,
        q: &TensorView,
        k: &TensorView,
        v: &TensorView,
        atten_mask: Option<&TensorView>,
        actual_seq_len: &[i64],
        block_table: Option<&TensorView>,
        num_heads: i64,
        num_kv_heads: i64,
        scale: f64,
        input_layout: &str,
        block_size: i64,
        inner_precise: i64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dq = q.to_ffi_desc()?;
        let dk = k.to_ffi_desc()?;
        let dv = v.to_ffi_desc()?;
        let dmask = atten_mask.map(TensorView::to_ffi_desc).transpose()?;
        let dblk = block_table.map(TensorView::to_ffi_desc).transpose()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::incre_flash_attention_v4(
            self.rt.ctx(),
            &dq,
            &dk,
            &dv,
            dmask.as_ref(),
            actual_seq_len,
            dblk.as_ref(),
            num_heads,
            num_kv_heads,
            scale,
            input_layout,
            block_size,
            inner_precise,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// Incremental decode flash attention with PagedAttention KV cache blocks
    /// (`aclnnIncreFlashAttentionV4`).
    ///
    /// Validates `block_size > 0`, `actual_seq_len > 0`, and `block_table` (`I32`, contiguous shape
    /// `[1, max_blocks_per_seq]` covering at least `actual_seq_len` tokens), wrapping
    /// `k_cache_blocks` and `v_cache_blocks` as 1-element `aclTensorList`s.
    #[allow(clippy::too_many_arguments)]
    pub fn incre_flash_attention_v4_paged(
        &self,
        q: &TensorView,
        k_cache_blocks: &TensorView,
        v_cache_blocks: &TensorView,
        block_table: &TensorView,
        block_size: i64,
        actual_seq_len: i64,
        num_heads: i64,
        num_kv_heads: i64,
        scale: f64,
        input_layout: &str,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_incre_flash_attention_v4_paged(
            block_table,
            block_size,
            actual_seq_len,
            num_heads,
            num_kv_heads,
        )?;
        let seq_lens = [actual_seq_len];
        self.incre_flash_attention_v4(
            q,
            k_cache_blocks,
            v_cache_blocks,
            None,
            &seq_lens,
            Some(block_table),
            num_heads,
            num_kv_heads,
            scale,
            input_layout,
            block_size,
            0,
            out,
            ws,
            stream,
        )
    }

    /// Weight-only quantized batched matmul V2 (`aclnnWeightQuantBatchMatmulV2`).
    #[allow(clippy::too_many_arguments)]
    pub fn weight_quant_batch_matmul_v2(
        &self,
        x: &TensorView,
        weight: &TensorView,
        antiquant_scale: &TensorView,
        antiquant_offset: Option<&TensorView>,
        quant_scale: Option<&TensorView>,
        quant_offset: Option<&TensorView>,
        bias: Option<&TensorView>,
        antiquant_group_size: i32,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dw = weight.to_ffi_desc()?;
        let das = antiquant_scale.to_ffi_desc()?;
        let dao = antiquant_offset.map(TensorView::to_ffi_desc).transpose()?;
        let dqs = quant_scale.map(TensorView::to_ffi_desc).transpose()?;
        let dqo = quant_offset.map(TensorView::to_ffi_desc).transpose()?;
        let dbias = bias.map(TensorView::to_ffi_desc).transpose()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::weight_quant_batch_matmul_v2(
            self.rt.ctx(),
            &dx,
            &dw,
            &das,
            dao.as_ref(),
            dqs.as_ref(),
            dqo.as_ref(),
            dbias.as_ref(),
            antiquant_group_size,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// Weight-only quantized batched matmul V3 (`aclnnWeightQuantBatchMatmulV3`).
    #[allow(clippy::too_many_arguments)]
    pub fn weight_quant_batch_matmul_v3(
        &self,
        x: &TensorView,
        weight: &TensorView,
        antiquant_scale: &TensorView,
        antiquant_offset: Option<&TensorView>,
        quant_scale: Option<&TensorView>,
        quant_offset: Option<&TensorView>,
        bias: Option<&TensorView>,
        antiquant_group_size: i32,
        inner_precise: i32,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dw = weight.to_ffi_desc()?;
        let das = antiquant_scale.to_ffi_desc()?;
        let dao = antiquant_offset.map(TensorView::to_ffi_desc).transpose()?;
        let dqs = quant_scale.map(TensorView::to_ffi_desc).transpose()?;
        let dqo = quant_offset.map(TensorView::to_ffi_desc).transpose()?;
        let dbias = bias.map(TensorView::to_ffi_desc).transpose()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::weight_quant_batch_matmul_v3(
            self.rt.ctx(),
            &dx,
            &dw,
            &das,
            dao.as_ref(),
            dqs.as_ref(),
            dqo.as_ref(),
            dbias.as_ref(),
            antiquant_group_size,
            inner_precise,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// Prefill causal 1D depthwise convolution (`aclnnCausalConv1dFn`).
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_fn(
        &self,
        x: &TensorView,
        weight: &TensorView,
        conv_states_ref: &TensorView,
        bias: Option<&TensorView>,
        query_start_loc: Option<&TensorView>,
        cache_indices: Option<&TensorView>,
        initial_state_mode: Option<&TensorView>,
        block_idx_first_scheduled_token: Option<&TensorView>,
        block_idx_last_scheduled_token: Option<&TensorView>,
        initial_state_idx: Option<&TensorView>,
        num_computed_tokens: Option<&TensorView>,
        activation: &str,
        null_block_id: i64,
        block_size_to_align: i64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dw = weight.to_ffi_desc()?;
        let dstates = conv_states_ref.to_ffi_desc()?;
        let dbias = bias.map(TensorView::to_ffi_desc).transpose()?;
        let dqstart = query_start_loc.map(TensorView::to_ffi_desc).transpose()?;
        let dcache = cache_indices.map(TensorView::to_ffi_desc).transpose()?;
        let dinit_mode = initial_state_mode
            .map(TensorView::to_ffi_desc)
            .transpose()?;
        let dblk_first = block_idx_first_scheduled_token
            .map(TensorView::to_ffi_desc)
            .transpose()?;
        let dblk_last = block_idx_last_scheduled_token
            .map(TensorView::to_ffi_desc)
            .transpose()?;
        let dinit_idx = initial_state_idx.map(TensorView::to_ffi_desc).transpose()?;
        let dnum_comp = num_computed_tokens
            .map(TensorView::to_ffi_desc)
            .transpose()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::causal_conv1d_fn(
            self.rt.ctx(),
            &dx,
            &dw,
            &dstates,
            dbias.as_ref(),
            dqstart.as_ref(),
            dcache.as_ref(),
            dinit_mode.as_ref(),
            dblk_first.as_ref(),
            dblk_last.as_ref(),
            dinit_idx.as_ref(),
            dnum_comp.as_ref(),
            activation,
            null_block_id,
            block_size_to_align,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// Decode causal 1D depthwise convolution state update (`aclnnCausalConv1dUpdate`).
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_update(
        &self,
        x: &TensorView,
        weight: &TensorView,
        conv_states_ref: &TensorView,
        bias: Option<&TensorView>,
        query_start_loc: Option<&TensorView>,
        cache_indices: Option<&TensorView>,
        num_accepted_tokens: Option<&TensorView>,
        block_idx_last_scheduled_token: Option<&TensorView>,
        initial_state_idx: Option<&TensorView>,
        activation: &str,
        null_block_id: i64,
        max_query_len: i64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dx = x.to_ffi_desc()?;
        let dw = weight.to_ffi_desc()?;
        let dstates = conv_states_ref.to_ffi_desc()?;
        let dbias = bias.map(TensorView::to_ffi_desc).transpose()?;
        let dqstart = query_start_loc.map(TensorView::to_ffi_desc).transpose()?;
        let dcache = cache_indices.map(TensorView::to_ffi_desc).transpose()?;
        let dnum_acc = num_accepted_tokens
            .map(TensorView::to_ffi_desc)
            .transpose()?;
        let dblk_last = block_idx_last_scheduled_token
            .map(TensorView::to_ffi_desc)
            .transpose()?;
        let dinit_idx = initial_state_idx.map(TensorView::to_ffi_desc).transpose()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::causal_conv1d_update(
            self.rt.ctx(),
            &dx,
            &dw,
            &dstates,
            dbias.as_ref(),
            dqstart.as_ref(),
            dcache.as_ref(),
            dnum_acc.as_ref(),
            dblk_last.as_ref(),
            dinit_idx.as_ref(),
            activation,
            null_block_id,
            max_query_len,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// Prefill chunked Gated Delta Rule (`aclnnChunkGatedDeltaRule`).
    #[allow(clippy::too_many_arguments)]
    pub fn chunk_gated_delta_rule(
        &self,
        q: &TensorView,
        k: &TensorView,
        v: &TensorView,
        beta: &TensorView,
        initial_state: Option<&TensorView>,
        actual_seq_lengths: &TensorView,
        g: Option<&TensorView>,
        scale_value: f32,
        out: &TensorView,
        final_state: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dq = q.to_ffi_desc()?;
        let dk = k.to_ffi_desc()?;
        let dv = v.to_ffi_desc()?;
        let dbeta = beta.to_ffi_desc()?;
        let dinit = initial_state.map(TensorView::to_ffi_desc).transpose()?;
        let dseq = actual_seq_lengths.to_ffi_desc()?;
        let dg = g.map(TensorView::to_ffi_desc).transpose()?;
        let dout = out.to_ffi_desc()?;
        let dfinal = final_state.to_ffi_desc()?;
        ffi_aclnn::chunk_gated_delta_rule(
            self.rt.ctx(),
            &dq,
            &dk,
            &dv,
            &dbeta,
            dinit.as_ref(),
            &dseq,
            dg.as_ref(),
            scale_value,
            &dout,
            &dfinal,
            ws,
            stream.raw(),
        )
    }

    /// Decode recurrent Gated Delta Rule (`aclnnRecurrentGatedDeltaRule`).
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_gated_delta_rule(
        &self,
        q: &TensorView,
        k: &TensorView,
        v: &TensorView,
        beta: &TensorView,
        state_ref: &TensorView,
        actual_seq_lengths: Option<&TensorView>,
        ssm_state_indices: Option<&TensorView>,
        g: Option<&TensorView>,
        gk: Option<&TensorView>,
        num_accepted_tokens: Option<&TensorView>,
        scale_value: f32,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dq = q.to_ffi_desc()?;
        let dk = k.to_ffi_desc()?;
        let dv = v.to_ffi_desc()?;
        let dbeta = beta.to_ffi_desc()?;
        let dstate = state_ref.to_ffi_desc()?;
        let dseq = actual_seq_lengths
            .map(TensorView::to_ffi_desc)
            .transpose()?;
        let dssm = ssm_state_indices.map(TensorView::to_ffi_desc).transpose()?;
        let dg = g.map(TensorView::to_ffi_desc).transpose()?;
        let dgk = gk.map(TensorView::to_ffi_desc).transpose()?;
        let dacc = num_accepted_tokens
            .map(TensorView::to_ffi_desc)
            .transpose()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::recurrent_gated_delta_rule(
            self.rt.ctx(),
            &dq,
            &dk,
            &dv,
            &dbeta,
            &dstate,
            dseq.as_ref(),
            dssm.as_ref(),
            dg.as_ref(),
            dgk.as_ref(),
            dacc.as_ref(),
            scale_value,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// Calculates required NZ weight buffer size in elements (`aclnnCalculateMatmulWeightSizeV2`).
    pub fn calculate_matmul_weight_size_v2(&self, shape: &[i64], dtype: DType) -> CannResult<u64> {
        validate_matmul_weight_shape(shape)?;
        ffi_aclnn::calculate_matmul_weight_size_v2(self.rt.ctx(), shape, dtype.to_acl())
    }

    /// Transforms a matmul weight tensor in-place from `Format::Nd` to `Format::FractalNz`
    /// (`aclnnTransMatmulWeight`).
    pub fn trans_matmul_weight(
        &self,
        weight_ref: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let dw = prepare_trans_matmul_weight_desc(weight_ref)?;
        ffi_aclnn::trans_matmul_weight(self.rt.ctx(), &dw, ws, stream.raw())
    }

    /// Matrix multiplication with a `Format::FractalNz` weight matrix (`aclnnMatmulWeightNz`).
    pub fn matmul_weight_nz(
        &self,
        a: &TensorView,
        b_nz: &TensorView,
        out: &TensorView,
        cube_math_type: i8,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        require_fractal_nz(b_nz, "matmul_weight_nz", "b_nz")?;
        let da = a.to_ffi_desc()?;
        let db = b_nz.to_ffi_desc()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::matmul_weight_nz(
            self.rt.ctx(),
            &da,
            &db,
            &dout,
            cube_math_type,
            ws,
            stream.raw(),
        )
    }

    /// Weight-only quantized matmul with `Format::FractalNz` weight (`aclnnWeightQuantBatchMatmulNz`).
    #[allow(clippy::too_many_arguments)]
    pub fn weight_quant_batch_matmul_nz(
        &self,
        x: &TensorView,
        weight_nz: &TensorView,
        antiquant_scale: &TensorView,
        antiquant_offset: Option<&TensorView>,
        bias: Option<&TensorView>,
        group_size: i32,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        require_fractal_nz(weight_nz, "weight_quant_batch_matmul_nz", "weight_nz")?;
        let dx = x.to_ffi_desc()?;
        let dw = weight_nz.to_ffi_desc()?;
        let das = antiquant_scale.to_ffi_desc()?;
        let dao = antiquant_offset.map(TensorView::to_ffi_desc).transpose()?;
        let dbias = bias.map(TensorView::to_ffi_desc).transpose()?;
        let dout = out.to_ffi_desc()?;
        ffi_aclnn::weight_quant_batch_matmul_nz(
            self.rt.ctx(),
            &dx,
            &dw,
            &das,
            dao.as_ref(),
            dbias.as_ref(),
            group_size,
            &dout,
            ws,
            stream.raw(),
        )
    }

    /// MoE router gating top-k softmax (`aclnnMoeGatingTopKSoftmaxV2`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gating_top_k_softmax_v2(
        &self,
        x: &TensorView,
        k: i64,
        renorm: i64,
        y_out: &TensorView,
        expert_idx_out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let (dx, dy, didx) = validate_moe_gating_args(x, k, y_out, expert_idx_out)?;
        ffi_aclnn::moe_gating_top_k_softmax_v2(
            self.rt.ctx(),
            &dx,
            k,
            renorm,
            &dy,
            &didx,
            ws,
            stream.raw(),
        )
    }

    /// Grouped batched matrix multiply for sparse MoE experts (`aclnnGroupedMatmulV4`).
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_matmul_v4(
        &self,
        x: &[TensorView],
        weight: &[TensorView],
        bias: Option<&[TensorView]>,
        antiquant_scale: Option<&[TensorView]>,
        antiquant_offset: Option<&[TensorView]>,
        group_list: Option<&TensorView>,
        split_item: i64,
        group_type: i64,
        group_list_type: i64,
        act_type: i64,
        out: &[TensorView],
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let descs = validate_grouped_matmul_v4_args(
            x,
            weight,
            bias,
            antiquant_scale,
            antiquant_offset,
            group_list,
            out,
        )?;
        ffi_aclnn::grouped_matmul_v4(
            self.rt.ctx(),
            &descs.x,
            &descs.weight,
            descs.bias.as_deref(),
            descs.antiquant_scale.as_deref(),
            descs.antiquant_offset.as_deref(),
            descs.group_list.as_ref(),
            split_item,
            group_type,
            group_list_type,
            act_type,
            &descs.out,
            ws,
            stream.raw(),
        )
    }

    /// Fused SwiGLU activation along `dim`: `out = silu(x_left) * x_right` (`aclnnSwiGlu`).
    pub fn swi_glu(
        &self,
        x: &TensorView,
        dim: i64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let (dx, dout) = validate_swi_glu_args(x, dim, out)?;
        ffi_aclnn::swi_glu(self.rt.ctx(), &dx, dim, &dout, ws, stream.raw())
    }

    /// Grouped batched matrix multiply with `Format::FractalNz` weights (`aclnnGroupedMatmulWeightNz`).
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_matmul_weight_nz(
        &self,
        x: &[TensorView],
        weight_nz: &[TensorView],
        bias: Option<&[TensorView]>,
        antiquant_scale: Option<&[TensorView]>,
        antiquant_offset: Option<&[TensorView]>,
        group_list: Option<&TensorView>,
        split_item: i64,
        group_type: i64,
        group_list_type: i64,
        act_type: i64,
        quant_group_size: i64,
        out: &[TensorView],
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        let descs = validate_grouped_matmul_weight_nz_args(
            x,
            weight_nz,
            bias,
            antiquant_scale,
            antiquant_offset,
            group_list,
            out,
        )?;
        ffi_aclnn::grouped_matmul_weight_nz(
            self.rt.ctx(),
            &descs.x,
            &descs.weight,
            descs.bias.as_deref(),
            descs.antiquant_scale.as_deref(),
            descs.antiquant_offset.as_deref(),
            descs.group_list.as_ref(),
            split_item,
            group_type,
            group_list_type,
            act_type,
            quant_group_size,
            &descs.out,
            ws,
            stream.raw(),
        )
    }

    // -----------------------------------------------------------------------
    // Phase 1B Verified Tier-1 General Tensor ACLNN Operators (49 ops)
    // -----------------------------------------------------------------------

    /// Elementwise natural logarithm (`aclnnLog`).
    pub fn log(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::log(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise sine (`aclnnSin`).
    pub fn sin(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::sin(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise cosine (`aclnnCos`).
    pub fn cos(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::cos(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise absolute value (`aclnnAbs`).
    pub fn abs(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::abs(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise negation (`aclnnNeg`).
    pub fn neg(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::neg(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise reciprocal (`aclnnReciprocal`).
    pub fn reciprocal(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::reciprocal(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise square root (`aclnnSqrt`).
    pub fn sqrt(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::sqrt(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// GELU activation (`aclnnGelu`).
    pub fn gelu(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::gelu(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise error function (`aclnnErf`).
    pub fn erf(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::erf(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// ReLU activation (`aclnnRelu`).
    pub fn relu(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::relu(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Hyperbolic tangent activation (`aclnnTanh`).
    pub fn tanh(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::tanh(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise floor (`aclnnFloor`).
    pub fn floor(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::floor(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise ceiling (`aclnnCeil`).
    pub fn ceil(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::ceil(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise round (`aclnnRound`).
    pub fn round(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::round(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise sign (`aclnnSign`).
    pub fn sign(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::sign(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Global minimum reduction (`aclnnMin`).
    pub fn min_all(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::min_all(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Global maximum reduction (`aclnnMax`).
    pub fn max_all(&self, x: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::max_all(self.rt.ctx(), &x.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }

    /// Elementwise maximum (`aclnnMaximum`).
    pub fn maximum(&self, a: &TensorView, b: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::maximum(self.rt.ctx(), &a.to_ffi_desc()?, &b.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise minimum (`aclnnMinimum`).
    pub fn minimum(&self, a: &TensorView, b: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::minimum(self.rt.ctx(), &a.to_ffi_desc()?, &b.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise equality comparison (`aclnnEqTensor`).
    pub fn eq_tensor(&self, a: &TensorView, b: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::eq_tensor(self.rt.ctx(), &a.to_ffi_desc()?, &b.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise inequality comparison (`aclnnNeTensor`).
    pub fn ne_tensor(&self, a: &TensorView, b: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::ne_tensor(self.rt.ctx(), &a.to_ffi_desc()?, &b.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise less-or-equal comparison (`aclnnLeTensor`).
    pub fn le_tensor(&self, a: &TensorView, b: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::le_tensor(self.rt.ctx(), &a.to_ffi_desc()?, &b.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise greater-or-equal comparison (`aclnnGeTensor`).
    pub fn ge_tensor(&self, a: &TensorView, b: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::ge_tensor(self.rt.ctx(), &a.to_ffi_desc()?, &b.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise less-than comparison (`aclnnLtTensor`).
    pub fn lt_tensor(&self, a: &TensorView, b: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::lt_tensor(self.rt.ctx(), &a.to_ffi_desc()?, &b.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise greater-than comparison (`aclnnGtTensor`).
    pub fn gt_tensor(&self, a: &TensorView, b: &TensorView, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()> {
        ffi_aclnn::gt_tensor(self.rt.ctx(), &a.to_ffi_desc()?, &b.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }

    /// Multi-axis sum reduction (`aclnnReduceSum`).
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_sum(
        &self,
        x: &TensorView,
        dims: &[i64],
        keep_dims: bool,
        dtype: DType,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::reduce_sum(self.rt.ctx(), &x.to_ffi_desc()?, dims, keep_dims, dtype, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Multi-axis minimum reduction (`aclnnAmin`).
    #[allow(clippy::too_many_arguments)]
    pub fn amin(
        &self,
        x: &TensorView,
        dims: &[i64],
        keep_dim: bool,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::amin(self.rt.ctx(), &x.to_ffi_desc()?, dims, keep_dim, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Multi-axis maximum reduction (`aclnnAmax`).
    #[allow(clippy::too_many_arguments)]
    pub fn amax(
        &self,
        x: &TensorView,
        dims: &[i64],
        keep_dim: bool,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::amax(self.rt.ctx(), &x.to_ffi_desc()?, dims, keep_dim, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Single-axis minimum reduction with indices (`aclnnMinDim`).
    #[allow(clippy::too_many_arguments)]
    pub fn min_dim(
        &self,
        x: &TensorView,
        dim: i64,
        keepdim: bool,
        out: &TensorView,
        indices: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::min_dim(self.rt.ctx(), &x.to_ffi_desc()?, dim, keepdim, &out.to_ffi_desc()?, &indices.to_ffi_desc()?, ws, stream.raw())
    }
    /// Single-axis maximum reduction with indices (`aclnnMaxDim`).
    #[allow(clippy::too_many_arguments)]
    pub fn max_dim(
        &self,
        x: &TensorView,
        dim: i64,
        keepdim: bool,
        out: &TensorView,
        indices: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::max_dim(self.rt.ctx(), &x.to_ffi_desc()?, dim, keepdim, &out.to_ffi_desc()?, &indices.to_ffi_desc()?, ws, stream.raw())
    }
    /// ArgMin reduction along `dim` (`aclnnArgMin`).
    #[allow(clippy::too_many_arguments)]
    pub fn argmin(
        &self,
        x: &TensorView,
        dim: i64,
        keepdim: bool,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::argmin(self.rt.ctx(), &x.to_ffi_desc()?, dim, keepdim, &out.to_ffi_desc()?, ws, stream.raw())
    }

    /// Conditional element selection (`aclnnSWhere`): `condition ? x : other`.
    #[allow(clippy::too_many_arguments)]
    pub fn s_where(
        &self,
        condition: &TensorView,
        x: &TensorView,
        other: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::s_where(self.rt.ctx(), &condition.to_ffi_desc()?, &x.to_ffi_desc()?, &other.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Tensor-plus-scalar addition (`aclnnAdds`): `out = x + alpha * other`.
    #[allow(clippy::too_many_arguments)]
    pub fn adds(
        &self,
        x: &TensorView,
        other: Scalar,
        alpha: Scalar,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::adds(self.rt.ctx(), &x.to_ffi_desc()?, other, alpha, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Elementwise power with scalar exponent (`aclnnPowTensorScalar`).
    pub fn pow_tensor_scalar(
        &self,
        x: &TensorView,
        exponent: Scalar,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::pow_tensor_scalar(self.rt.ctx(), &x.to_ffi_desc()?, exponent, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// ELU activation (`aclnnElu`).
    #[allow(clippy::too_many_arguments)]
    pub fn elu(
        &self,
        x: &TensorView,
        alpha: Scalar,
        scale: Scalar,
        input_scale: Scalar,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::elu(self.rt.ctx(), &x.to_ffi_desc()?, alpha, scale, input_scale, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// In-place scalar fill (`aclnnInplaceFillScalar`).
    pub fn inplace_fill_scalar(
        &self,
        self_ref: &TensorView,
        value: Scalar,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::inplace_fill_scalar(self.rt.ctx(), &self_ref.to_ffi_desc()?, value, ws, stream.raw())
    }

    /// Select elements along `dim` by 1-D index tensor (`aclnnIndexSelect`).
    #[allow(clippy::too_many_arguments)]
    pub fn index_select(
        &self,
        x: &TensorView,
        dim: i64,
        index: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::index_select(self.rt.ctx(), &x.to_ffi_desc()?, dim, &index.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Gather elements along `dim` (`aclnnGather`).
    #[allow(clippy::too_many_arguments)]
    pub fn gather(
        &self,
        x: &TensorView,
        dim: i64,
        index: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::gather(self.rt.ctx(), &x.to_ffi_desc()?, dim, &index.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// In-place scatter (`aclnnInplaceScatter`). `reduce`: `0 = none`, `1 = add`, `2 = multiply`.
    #[allow(clippy::too_many_arguments)]
    pub fn inplace_scatter(
        &self,
        self_ref: &TensorView,
        dim: i64,
        index: &TensorView,
        src: &TensorView,
        reduce: i64,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::inplace_scatter(self.rt.ctx(), &self_ref.to_ffi_desc()?, dim, &index.to_ffi_desc()?, &src.to_ffi_desc()?, reduce, ws, stream.raw())
    }
    /// Out-of-place scatter (`aclnnScatter`). `reduce`: `0 = none`, `1 = add`, `2 = multiply`.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter(
        &self,
        x: &TensorView,
        dim: i64,
        index: &TensorView,
        src: &TensorView,
        reduce: i64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::scatter(self.rt.ctx(), &x.to_ffi_desc()?, dim, &index.to_ffi_desc()?, &src.to_ffi_desc()?, reduce, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Out-of-place scatter-add (`aclnnScatterAdd`).
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_add(
        &self,
        x: &TensorView,
        dim: i64,
        index: &TensorView,
        src: &TensorView,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::scatter_add(self.rt.ctx(), &x.to_ffi_desc()?, dim, &index.to_ffi_desc()?, &src.to_ffi_desc()?, &out.to_ffi_desc()?, ws, stream.raw())
    }
    /// Out-of-place index-add (`aclnnIndexAdd`): accumulates `alpha * source` into `out` along `dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn index_add(
        &self,
        x: &TensorView,
        dim: i64,
        index: &TensorView,
        source: &TensorView,
        alpha: Scalar,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::index_add(self.rt.ctx(), &x.to_ffi_desc()?, dim, &index.to_ffi_desc()?, &source.to_ffi_desc()?, alpha, &out.to_ffi_desc()?, ws, stream.raw())
    }

    /// General 1D/2D/3D (transposed) convolution (`aclnnConvolution`).
    #[allow(clippy::too_many_arguments)]
    pub fn convolution(
        &self,
        input: &TensorView,
        weight: &TensorView,
        bias: Option<&TensorView>,
        stride: &[i64],
        padding: &[i64],
        dilation: &[i64],
        transposed: bool,
        output_padding: &[i64],
        groups: i64,
        output: &TensorView,
        cube_math_type: i8,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_convolution_args(input, weight, stride, padding, dilation, output_padding, groups)?;
        let dbias = bias.map(TensorView::to_ffi_desc).transpose()?;
        ffi_aclnn::convolution(
            self.rt.ctx(),
            &input.to_ffi_desc()?,
            &weight.to_ffi_desc()?,
            dbias.as_ref(),
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            &output.to_ffi_desc()?,
            cube_math_type,
            ws,
            stream.raw(),
        )
    }

    /// 2D average pooling (`aclnnAvgPool2d`).
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d(
        &self,
        x: &TensorView,
        kernel_size: &[i64],
        strides: &[i64],
        paddings: &[i64],
        ceil_mode: bool,
        count_include_pad: bool,
        divisor_override: i64,
        cube_math_type: i8,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_avg_pool2d_args(x, kernel_size, strides, paddings)?;
        ffi_aclnn::avg_pool2d(
            self.rt.ctx(),
            &x.to_ffi_desc()?,
            kernel_size,
            strides,
            paddings,
            ceil_mode,
            count_include_pad,
            divisor_override,
            cube_math_type,
            &out.to_ffi_desc()?,
            ws,
            stream.raw(),
        )
    }

    /// 2D max pooling returning both values and `I32` argmax indices (`aclnnMaxPool2dWithIndices`).
    #[allow(clippy::too_many_arguments)]
    pub fn max_pool2d_with_indices(
        &self,
        x: &TensorView,
        kernel_size: &[i64],
        stride: &[i64],
        padding: &[i64],
        dilation: &[i64],
        ceil_mode: bool,
        out: &TensorView,
        indices: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_max_pool2d_args(x, out, indices, kernel_size, stride, padding, dilation)?;
        ffi_aclnn::max_pool2d_with_indices(
            self.rt.ctx(),
            &x.to_ffi_desc()?,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            &out.to_ffi_desc()?,
            &indices.to_ffi_desc()?,
            ws,
            stream.raw(),
        )
    }

    /// 1D nearest-neighbor upsampling (`aclnnUpsampleNearest1d`).
    pub fn upsample_nearest_1d(
        &self,
        x: &TensorView,
        output_size: &[i64],
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_upsample_args(x, 3, output_size, 1, "upsample_nearest_1d")?;
        ffi_aclnn::upsample_nearest_1d(self.rt.ctx(), &x.to_ffi_desc()?, output_size, &out.to_ffi_desc()?, ws, stream.raw())
    }

    /// 2D nearest-neighbor upsampling (`aclnnUpsampleNearest2d`).
    pub fn upsample_nearest_2d(
        &self,
        x: &TensorView,
        output_size: &[i64],
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_upsample_args(x, 4, output_size, 2, "upsample_nearest_2d")?;
        ffi_aclnn::upsample_nearest_2d(self.rt.ctx(), &x.to_ffi_desc()?, output_size, &out.to_ffi_desc()?, ws, stream.raw())
    }

    /// 2D bilinear upsampling (`aclnnUpsampleBilinear2d`).
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_bilinear_2d(
        &self,
        x: &TensorView,
        output_size: &[i64],
        align_corners: bool,
        scales_h: f64,
        scales_w: f64,
        out: &TensorView,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_upsample_args(x, 4, output_size, 2, "upsample_bilinear_2d")?;
        ffi_aclnn::upsample_bilinear_2d(
            self.rt.ctx(),
            &x.to_ffi_desc()?,
            output_size,
            align_corners,
            scales_h,
            scales_w,
            &out.to_ffi_desc()?,
            ws,
            stream.raw(),
        )
    }

    /// In-place uniform random fill (`aclnnInplaceUniform`).
    #[allow(clippy::too_many_arguments)]
    pub fn inplace_uniform(
        &self,
        self_ref: &TensorView,
        from: f64,
        to: f64,
        seed: u64,
        offset: u64,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::inplace_uniform(self.rt.ctx(), &self_ref.to_ffi_desc()?, from, to, seed, offset, ws, stream.raw())
    }

    /// In-place normal random fill (`aclnnInplaceNormal`).
    #[allow(clippy::too_many_arguments)]
    pub fn inplace_normal(
        &self,
        self_ref: &TensorView,
        mean: f32,
        std: f32,
        seed: i64,
        offset: i64,
        ws: &mut WorkspaceArena,
        stream: &Stream,
    ) -> CannResult<()> {
        ffi_aclnn::inplace_normal(self.rt.ctx(), &self_ref.to_ffi_desc()?, mean, std, seed, offset, ws, stream.raw())
    }
}

pub(crate) fn validate_incre_flash_attention_v4_paged(
    block_table: &TensorView,
    block_size: i64,
    actual_seq_len: i64,
    num_heads: i64,
    num_kv_heads: i64,
) -> CannResult<()> {
    if block_size <= 0 {
        return Err(CannError::InvalidArgument(format!(
            "incre_flash_attention_v4_paged requires block_size > 0, got {block_size}"
        )));
    }
    if actual_seq_len <= 0 {
        return Err(CannError::InvalidArgument(format!(
            "incre_flash_attention_v4_paged requires actual_seq_len > 0, got {actual_seq_len}"
        )));
    }
    if num_heads <= 0 || num_kv_heads <= 0 {
        return Err(CannError::InvalidArgument(format!(
            "incre_flash_attention_v4_paged requires positive num_heads ({num_heads}) and num_kv_heads ({num_kv_heads})"
        )));
    }
    if block_table.dtype != DType::I32 {
        return Err(CannError::InvalidArgument(format!(
            "incre_flash_attention_v4_paged requires block_table dtype I32, got {:?}",
            block_table.dtype
        )));
    }
    if block_table.shape.len() != 2 || block_table.shape[0] != 1 || block_table.shape[1] <= 0 {
        return Err(CannError::InvalidShape(format!(
            "incre_flash_attention_v4_paged requires block_table shape [1, max_blocks_per_seq], got {:?}",
            block_table.shape
        )));
    }
    if !block_table.is_contiguous() {
        return Err(CannError::InvalidShape(format!(
            "incre_flash_attention_v4_paged requires contiguous block_table (shape {:?}, strides {:?})",
            block_table.shape, block_table.strides
        )));
    }
    let _ = block_table.to_ffi_desc()?;
    let max_tokens = block_table.shape[1]
        .checked_mul(block_size)
        .ok_or_else(|| {
            CannError::InvalidArgument(format!(
                "block_table capacity overflow: max_blocks={} * block_size={block_size}",
                block_table.shape[1]
            ))
        })?;
    if actual_seq_len > max_tokens {
        return Err(CannError::OutOfBounds {
            offset: 0,
            len: actual_seq_len as usize,
            capacity: max_tokens as usize,
        });
    }
    Ok(())
}

pub(crate) fn validate_matmul_weight_shape(shape: &[i64]) -> CannResult<()> {
    if shape.len() < 2 {
        return Err(CannError::InvalidShape(format!(
            "matmul weight shape requires rank >= 2, got {shape:?}"
        )));
    }
    if shape.iter().any(|&d| d <= 0) {
        return Err(CannError::InvalidShape(format!(
            "matmul weight dimensions must be strictly positive, got {shape:?}"
        )));
    }
    Ok(())
}

pub(crate) fn require_fractal_nz(
    view: &TensorView,
    op_name: &'static str,
    arg_name: &'static str,
) -> CannResult<()> {
    if view.format != Format::FractalNz {
        return Err(CannError::InvalidShape(format!(
            "{op_name} requires {arg_name} in Format::FractalNz, got {:?}",
            view.format
        )));
    }
    Ok(())
}

pub(crate) fn prepare_trans_matmul_weight_desc(weight_ref: &TensorView) -> CannResult<TensorDesc<'_>> {
    if weight_ref.format != Format::Nd {
        return Err(CannError::InvalidShape(format!(
            "trans_matmul_weight requires input Format::Nd, got {:?}",
            weight_ref.format
        )));
    }
    validate_matmul_weight_shape(&weight_ref.shape)?;
    let base_shape = nz_physical_base_shape(&weight_ref.shape, &weight_ref.strides)?;
    let nz_dims = fractal_nz_storage_dims(&base_shape, weight_ref.dtype)?;
    let nz_elems = checked_num_elems(&nz_dims)?;
    let nz_needed_bytes = weight_ref
        .dtype
        .checked_byte_len(nz_elems)
        .ok_or_else(|| {
            CannError::InvalidShape(format!(
                "NZ byte length overflow for shape {:?} and dtype {:?}",
                weight_ref.shape, weight_ref.dtype
            ))
        })?;
    if weight_ref.buf.byte_len() < nz_needed_bytes {
        return Err(CannError::OutOfBounds {
            offset: 0,
            len: nz_needed_bytes,
            capacity: weight_ref.buf.byte_len(),
        });
    }

    let mut dw = weight_ref.to_ffi_desc()?;
    let buf_capacity_elems = capacity_elems_for_bytes(weight_ref.buf.byte_len(), weight_ref.dtype)?;
    let buf_capacity_i64 = i64::try_from(buf_capacity_elems).map_err(|_| {
        CannError::InvalidShape(format!(
            "buffer element capacity {buf_capacity_elems} exceeds i64"
        ))
    })?;
    dw.storage_dims = vec![buf_capacity_i64];
    Ok(dw)
}

pub(crate) fn validate_moe_gating_args<'a>(
    x: &'a TensorView,
    k: i64,
    y_out: &'a TensorView,
    expert_idx_out: &'a TensorView,
) -> CannResult<(TensorDesc<'a>, TensorDesc<'a>, TensorDesc<'a>)> {
    if k <= 0 {
        return Err(CannError::InvalidArgument(format!(
            "moe_gating_top_k_softmax_v2 requires k > 0, got {k}"
        )));
    }
    Ok((
        x.to_ffi_desc()?,
        y_out.to_ffi_desc()?,
        expert_idx_out.to_ffi_desc()?,
    ))
}

pub(crate) struct GroupedMatmulV4Descs<'a> {
    pub x: Vec<TensorDesc<'a>>,
    pub weight: Vec<TensorDesc<'a>>,
    pub bias: Option<Vec<TensorDesc<'a>>>,
    pub antiquant_scale: Option<Vec<TensorDesc<'a>>>,
    pub antiquant_offset: Option<Vec<TensorDesc<'a>>>,
    pub group_list: Option<TensorDesc<'a>>,
    pub out: Vec<TensorDesc<'a>>,
}

fn views_to_descs(views: &[TensorView]) -> CannResult<Vec<TensorDesc<'_>>> {
    views.iter().map(TensorView::to_ffi_desc).collect()
}

pub(crate) fn validate_grouped_matmul_v4_args<'a>(
    x: &'a [TensorView],
    weight: &'a [TensorView],
    bias: Option<&'a [TensorView]>,
    antiquant_scale: Option<&'a [TensorView]>,
    antiquant_offset: Option<&'a [TensorView]>,
    group_list: Option<&'a TensorView>,
    out: &'a [TensorView],
) -> CannResult<GroupedMatmulV4Descs<'a>> {
    if x.is_empty() {
        return Err(CannError::InvalidArgument(
            "grouped_matmul_v4 requires non-empty x tensor list".into(),
        ));
    }
    if weight.is_empty() {
        return Err(CannError::InvalidArgument(
            "grouped_matmul_v4 requires non-empty weight tensor list".into(),
        ));
    }
    if out.is_empty() {
        return Err(CannError::InvalidArgument(
            "grouped_matmul_v4 requires non-empty out tensor list".into(),
        ));
    }
    Ok(GroupedMatmulV4Descs {
        x: views_to_descs(x)?,
        weight: views_to_descs(weight)?,
        bias: bias
            .filter(|s| !s.is_empty())
            .map(views_to_descs)
            .transpose()?,
        antiquant_scale: antiquant_scale
            .filter(|s| !s.is_empty())
            .map(views_to_descs)
            .transpose()?,
        antiquant_offset: antiquant_offset
            .filter(|s| !s.is_empty())
            .map(views_to_descs)
            .transpose()?,
        group_list: group_list.map(TensorView::to_ffi_desc).transpose()?,
        out: views_to_descs(out)?,
    })
}

pub(crate) fn validate_swi_glu_args<'a>(
    x: &'a TensorView,
    dim: i64,
    out: &'a TensorView,
) -> CannResult<(TensorDesc<'a>, TensorDesc<'a>)> {
    if x.shape.is_empty() {
        return Err(CannError::InvalidShape(
            "swi_glu requires x rank >= 1".into(),
        ));
    }
    let rank = x.shape.len() as i64;
    let axis_i64 = if dim < 0 { rank + dim } else { dim };
    if axis_i64 < 0 || axis_i64 >= rank {
        return Err(CannError::InvalidArgument(format!(
            "swi_glu dim {dim} out of range for shape {:?}",
            x.shape
        )));
    }
    let axis = axis_i64 as usize;
    let split_dim = x.shape[axis];
    if split_dim <= 0 || split_dim % 2 != 0 {
        return Err(CannError::InvalidShape(format!(
            "swi_glu requires positive even dimension along dim={dim}, got shape {:?}",
            x.shape
        )));
    }
    if x.dtype != out.dtype {
        return Err(CannError::InvalidArgument(format!(
            "swi_glu dtype mismatch: x={:?}, out={:?}",
            x.dtype, out.dtype
        )));
    }
    let mut expected_out = x.shape.clone();
    expected_out[axis] = split_dim / 2;
    if out.shape != expected_out {
        return Err(CannError::InvalidShape(format!(
            "swi_glu out shape {:?} != expected {expected_out:?} for x={:?}, dim={dim}",
            out.shape, x.shape
        )));
    }
    Ok((x.to_ffi_desc()?, out.to_ffi_desc()?))
}

pub(crate) fn validate_grouped_matmul_weight_nz_args<'a>(
    x: &'a [TensorView],
    weight_nz: &'a [TensorView],
    bias: Option<&'a [TensorView]>,
    antiquant_scale: Option<&'a [TensorView]>,
    antiquant_offset: Option<&'a [TensorView]>,
    group_list: Option<&'a TensorView>,
    out: &'a [TensorView],
) -> CannResult<GroupedMatmulV4Descs<'a>> {
    if x.is_empty() {
        return Err(CannError::InvalidArgument(
            "grouped_matmul_weight_nz requires non-empty x tensor list".into(),
        ));
    }
    if weight_nz.len() != x.len() || out.len() != x.len() {
        return Err(CannError::InvalidArgument(format!(
            "grouped_matmul_weight_nz list length mismatch: x={}, weight_nz={}, out={}",
            x.len(),
            weight_nz.len(),
            out.len()
        )));
    }
    for (name, opt_list) in [
        ("bias", bias),
        ("antiquant_scale", antiquant_scale),
        ("antiquant_offset", antiquant_offset),
    ] {
        if let Some(list) = opt_list.filter(|s| !s.is_empty()) {
            if list.len() != x.len() {
                return Err(CannError::InvalidArgument(format!(
                    "grouped_matmul_weight_nz {name} len {} != x len {}",
                    list.len(),
                    x.len()
                )));
            }
        }
    }
    for w in weight_nz {
        require_fractal_nz(w, "grouped_matmul_weight_nz", "weight_nz")?;
    }
    Ok(GroupedMatmulV4Descs {
        x: views_to_descs(x)?,
        weight: views_to_descs(weight_nz)?,
        bias: bias
            .filter(|s| !s.is_empty())
            .map(views_to_descs)
            .transpose()?,
        antiquant_scale: antiquant_scale
            .filter(|s| !s.is_empty())
            .map(views_to_descs)
            .transpose()?,
        antiquant_offset: antiquant_offset
            .filter(|s| !s.is_empty())
            .map(views_to_descs)
            .transpose()?,
        group_list: group_list.map(TensorView::to_ffi_desc).transpose()?,
        out: views_to_descs(out)?,
    })
}

pub(crate) fn validate_convolution_args(
    input: &TensorView,
    weight: &TensorView,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    output_padding: &[i64],
    groups: i64,
) -> CannResult<()> {
    let rank = input.shape.len();
    if !(3..=5).contains(&rank) {
        return Err(CannError::InvalidShape(format!(
            "convolution requires input rank 3..=5 (NCL/NCHW/NCDHW), got {:?}",
            input.shape
        )));
    }
    if weight.shape.len() != rank {
        return Err(CannError::InvalidShape(format!(
            "convolution weight rank {} != input rank {rank}",
            weight.shape.len()
        )));
    }
    let spatial = rank - 2;
    for (name, arr) in [
        ("stride", stride),
        ("padding", padding),
        ("dilation", dilation),
        ("output_padding", output_padding),
    ] {
        if arr.len() != spatial {
            return Err(CannError::InvalidArgument(format!(
                "convolution {name} len {} != spatial rank {spatial}",
                arr.len()
            )));
        }
    }
    if stride.iter().any(|&v| v <= 0) {
        return Err(CannError::InvalidArgument(format!(
            "convolution stride entries must be > 0, got {stride:?}"
        )));
    }
    if dilation.iter().any(|&v| v <= 0) {
        return Err(CannError::InvalidArgument(format!(
            "convolution dilation entries must be > 0, got {dilation:?}"
        )));
    }
    if padding.iter().any(|&v| v < 0) || output_padding.iter().any(|&v| v < 0) {
        return Err(CannError::InvalidArgument(
            "convolution padding/output_padding must be non-negative".into(),
        ));
    }
    if groups <= 0 {
        return Err(CannError::InvalidArgument(format!(
            "convolution groups must be > 0, got {groups}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_avg_pool2d_args(
    x: &TensorView,
    kernel_size: &[i64],
    strides: &[i64],
    paddings: &[i64],
) -> CannResult<()> {
    if !(3..=4).contains(&x.shape.len()) {
        return Err(CannError::InvalidShape(format!(
            "avg_pool2d requires input rank 3 or 4, got {:?}",
            x.shape
        )));
    }
    if kernel_size.len() != 2 || kernel_size.iter().any(|&v| v <= 0) {
        return Err(CannError::InvalidArgument(format!(
            "avg_pool2d kernel_size must have 2 positive elements, got {kernel_size:?}"
        )));
    }
    if !strides.is_empty() && (strides.len() != 2 || strides.iter().any(|&v| v <= 0)) {
        return Err(CannError::InvalidArgument(format!(
            "avg_pool2d strides must be empty or 2 positive elements, got {strides:?}"
        )));
    }
    if paddings.len() != 2 || paddings.iter().any(|&v| v < 0) {
        return Err(CannError::InvalidArgument(format!(
            "avg_pool2d paddings must have 2 non-negative elements, got {paddings:?}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_max_pool2d_args(
    x: &TensorView,
    out: &TensorView,
    indices: &TensorView,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
) -> CannResult<()> {
    if x.shape.len() != 4 {
        return Err(CannError::InvalidShape(format!(
            "max_pool2d_with_indices requires input rank 4, got {:?}",
            x.shape
        )));
    }
    if out.shape.len() != 4 {
        return Err(CannError::InvalidShape(format!(
            "max_pool2d_with_indices requires output rank 4, got {:?}",
            out.shape
        )));
    }
    if indices.shape != out.shape {
        return Err(CannError::InvalidShape(format!(
            "max_pool2d_with_indices requires indices shape {:?} == out shape {:?}",
            indices.shape, out.shape
        )));
    }
    if indices.dtype != DType::I32 {
        return Err(CannError::InvalidArgument(format!(
            "max_pool2d_with_indices requires indices dtype I32, got {:?}",
            indices.dtype
        )));
    }
    if kernel_size.len() != 2 || kernel_size.iter().any(|&v| v <= 0) {
        return Err(CannError::InvalidArgument(format!(
            "max_pool2d_with_indices kernel_size must have 2 positive elements, got {kernel_size:?}"
        )));
    }
    if !stride.is_empty() && (stride.len() != 2 || stride.iter().any(|&v| v <= 0)) {
        return Err(CannError::InvalidArgument(format!(
            "max_pool2d_with_indices stride must be empty or 2 positive elements, got {stride:?}"
        )));
    }
    if padding.len() != 2 || padding.iter().any(|&v| v < 0) {
        return Err(CannError::InvalidArgument(format!(
            "max_pool2d_with_indices padding must have 2 non-negative elements, got {padding:?}"
        )));
    }
    if dilation.len() != 2 || dilation.iter().any(|&v| v <= 0) {
        return Err(CannError::InvalidArgument(format!(
            "max_pool2d_with_indices dilation must have 2 positive elements, got {dilation:?}"
        )));
    }
    Ok(())
}

pub(crate) fn validate_upsample_args(
    x: &TensorView,
    expected_rank: usize,
    output_size: &[i64],
    expected_spatial: usize,
    op_name: &'static str,
) -> CannResult<()> {
    if x.shape.len() != expected_rank {
        return Err(CannError::InvalidShape(format!(
            "{op_name} requires input rank {expected_rank}, got {:?}",
            x.shape
        )));
    }
    if output_size.len() != expected_spatial || output_size.iter().any(|&v| v <= 0) {
        return Err(CannError::InvalidArgument(format!(
            "{op_name} output_size must have {expected_spatial} positive elements, got {output_size:?}"
        )));
    }
    Ok(())
}
