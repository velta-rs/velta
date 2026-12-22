//! Tensor primitives, metadata helpers, dtype mappings, and host <-> device transfers.

use std::sync::Arc;

use burn_backend::quantization::QuantScheme;
use burn_backend::{
    BoolDType, BoolStore, DType, FloatDType, IntDType, Scalar, Shape, TensorData, TensorMetadata,
};
use velta_cann::{
    CannError, CannResult, CannRuntime, DType as CannDType, DeviceBuffer, Format,
    Scalar as CannScalar, TensorView,
};

use crate::device::{get_or_init_context, CannContext, CannDevice};

/// Unified device tensor backing Burn's float, int, and bool tensor primitives.
#[derive(Clone, Debug)]
pub struct CannTensor {
    pub buf: DeviceBuffer,
    pub shape: Shape,
    pub strides: Vec<usize>,
    pub dtype: DType,
    pub format: Format,
    pub device: CannDevice,
    pub runtime: Arc<CannRuntime>,
}

/// Minimal quantized tensor container (quantized execution is not enabled in phase 1).
#[derive(Clone, Debug)]
pub struct CannQTensor {
    pub codes: CannTensor,
    pub scheme: QuantScheme,
    pub scales: Vec<f32>,
    pub coarser: Option<Vec<f32>>,
}

impl TensorMetadata for CannTensor {
    type Device = CannDevice;

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> Shape {
        self.shape.clone()
    }

    fn device(&self) -> Self::Device {
        self.device
    }

    fn can_mut(&self) -> bool {
        self.buf.is_unique() && is_contiguous_strides(&self.shape, &self.strides)
    }
}

impl TensorMetadata for CannQTensor {
    type Device = CannDevice;

    fn dtype(&self) -> DType {
        DType::QFloat(self.scheme)
    }

    fn shape(&self) -> Shape {
        self.codes.shape.clone()
    }

    fn device(&self) -> Self::Device {
        self.codes.device
    }

    fn can_mut(&self) -> bool {
        false
    }
}

impl CannTensor {
    /// Returns the total logical element count (`0` if any dimension is `0`, `1` for 0-D scalar).
    pub fn num_elements(&self) -> usize {
        self.shape.num_elements()
    }

    /// Returns `true` if logical element count is zero.
    pub fn is_empty(&self) -> bool {
        self.num_elements() == 0
    }

    /// Returns `true` if the tensor uses row-major contiguous layout and `Format::Nd`.
    pub fn is_contiguous(&self) -> bool {
        self.format == Format::Nd && is_contiguous_strides(&self.shape, &self.strides)
    }

    /// Returns the matching [`velta_cann::DType`] for this tensor.
    pub fn cann_dtype(&self) -> CannResult<CannDType> {
        burn_to_cann_dtype(self.dtype)
    }

    /// Builds a validated [`TensorView`] over this tensor's device buffer.
    pub fn to_view(&self) -> CannResult<TensorView> {
        let shape_i64 = shape_to_i64(&self.shape);
        let strides_i64: Vec<i64> = self
            .strides
            .iter()
            .map(|&s| i64::try_from(s).map_err(|_| CannError::InvalidShape("stride overflow".into())))
            .collect::<CannResult<_>>()?;
        let cdtype = self.cann_dtype()?;
        let view = TensorView::with_strides(self.buf.clone(), shape_i64, strides_i64, cdtype)?;
        Ok(view.with_format(self.format))
    }

    /// Returns the owning device [`CannContext`].
    pub fn context(&self) -> CannResult<Arc<CannContext>> {
        get_or_init_context(self.device.index)
    }
}

/// Computes row-major contiguous logical element strides for `shape`.
pub fn contiguous_strides(shape: &Shape) -> Vec<usize> {
    let mut strides = vec![0usize; shape.num_dims()];
    let mut acc = 1usize;
    for i in (0..shape.num_dims()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i].max(1));
    }
    strides
}

/// Returns `true` if `strides` represents a row-major contiguous layout for `shape`.
pub fn is_contiguous_strides(shape: &Shape, strides: &[usize]) -> bool {
    if shape.num_dims() != strides.len() {
        return false;
    }
    if shape.iter().any(|&d| d == 0) {
        return true;
    }
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().zip(strides.iter()).rev() {
        if dim != 1 {
            if stride != expected {
                return false;
            }
            match expected.checked_mul(dim) {
                Some(next) => expected = next,
                None => return false,
            }
        }
    }
    true
}

/// Converts a Burn [`Shape`] to `Vec<i64>` for `velta-cann`.
pub fn shape_to_i64(shape: &Shape) -> Vec<i64> {
    shape.iter().map(|&d| d as i64).collect()
}

/// Computes the NumPy-style broadcast output shape for two shapes, or returns an error.
pub fn broadcast_shape(lhs: &Shape, rhs: &Shape) -> CannResult<Shape> {
    let max_rank = lhs.num_dims().max(rhs.num_dims());
    let mut dims = vec![0usize; max_rank];
    for i in 0..max_rank {
        let l = if i < max_rank - lhs.num_dims() {
            1
        } else {
            lhs[i - (max_rank - lhs.num_dims())]
        };
        let r = if i < max_rank - rhs.num_dims() {
            1
        } else {
            rhs[i - (max_rank - rhs.num_dims())]
        };
        if l == r {
            dims[i] = l;
        } else if l == 1 {
            dims[i] = r;
        } else if r == 1 {
            dims[i] = l;
        } else {
            return Err(CannError::InvalidShape(format!(
                "cannot broadcast shapes {:?} and {:?}",
                lhs.as_slice(),
                rhs.as_slice()
            )));
        }
    }
    Ok(Shape::from(dims))
}

/// Maps a Burn [`DType`] to the corresponding [`velta_cann::DType`].
pub fn burn_to_cann_dtype(dtype: DType) -> CannResult<CannDType> {
    match dtype {
        DType::F32 => Ok(CannDType::F32),
        DType::F16 => Ok(CannDType::F16),
        DType::BF16 => Ok(CannDType::BF16),
        DType::F64 => Ok(CannDType::F64),
        DType::I8 => Ok(CannDType::I8),
        DType::I16 => Ok(CannDType::I16),
        DType::I32 => Ok(CannDType::I32),
        DType::I64 => Ok(CannDType::I64),
        DType::U8 => Ok(CannDType::U8),
        DType::U32 => Ok(CannDType::U32),
        DType::Bool(BoolStore::Native | BoolStore::U8) => Ok(CannDType::Bool),
        other => Err(CannError::InvalidArgument(format!(
            "unsupported Burn dtype on burn-cann: {other:?}"
        ))),
    }
}

/// Maps a [`FloatDType`] to its Burn [`DType`].
pub fn float_dtype_to_burn(dtype: FloatDType) -> DType {
    DType::from(dtype)
}

/// Maps an [`IntDType`] to its Burn [`DType`].
pub fn int_dtype_to_burn(dtype: IntDType) -> DType {
    DType::from(dtype)
}

/// Maps a [`BoolDType`] to its Burn [`DType`].
pub fn bool_dtype_to_burn(dtype: BoolDType) -> DType {
    DType::from(dtype)
}

/// Converts a Burn [`Scalar`] to a [`velta_cann::Scalar`] matching `dtype`.
pub fn scalar_to_cann(value: Scalar, dtype: DType) -> CannResult<CannScalar> {
    match dtype {
        DType::F32 => Ok(CannScalar::F32(value.elem::<f32>())),
        DType::F64 => Ok(CannScalar::F64(value.elem::<f64>())),
        DType::F16 => Ok(CannScalar::F16Bits(value.elem::<burn_backend::f16>().to_bits())),
        DType::BF16 => Ok(CannScalar::BF16Bits(
            value.elem::<burn_backend::bf16>().to_bits(),
        )),
        DType::I8 => Ok(CannScalar::I8(value.elem::<i8>())),
        DType::I16 => Ok(CannScalar::I16(value.elem::<i16>())),
        DType::I32 => Ok(CannScalar::I32(value.elem::<i32>())),
        DType::I64 => Ok(CannScalar::I64(value.elem::<i64>())),
        DType::U8 => Ok(CannScalar::U8(value.elem::<u8>())),
        DType::U32 => Ok(CannScalar::U32(value.elem::<u32>())),
        DType::Bool(BoolStore::Native | BoolStore::U8) => Ok(CannScalar::Bool(value.elem::<bool>())),
        other => Err(CannError::InvalidArgument(format!(
            "unsupported scalar dtype on burn-cann: {other:?}"
        ))),
    }
}

/// Byte size of one element for a supported Burn [`DType`].
pub fn dtype_byte_len(dtype: DType, num_elems: usize) -> CannResult<usize> {
    let cdtype = burn_to_cann_dtype(dtype)?;
    cdtype.checked_byte_len(num_elems).ok_or_else(|| {
        CannError::InvalidShape(format!(
            "byte length overflow for {num_elems} elements of {dtype:?}"
        ))
    })
}

/// Allocates an uninitialized contiguous tensor (zero `aclrtMalloc` for 0-element shapes).
pub fn alloc_tensor(shape: Shape, dtype: DType, device: &CannDevice) -> CannResult<CannTensor> {
    let ctx = get_or_init_context(device.index)?;
    let _ = burn_to_cann_dtype(dtype)?;
    let num_elems = shape.num_elements();
    let bytes = dtype_byte_len(dtype, num_elems)?;
    let buf = ctx.alloc_tracked(bytes)?;
    let strides = contiguous_strides(&shape);
    Ok(CannTensor {
        buf,
        shape,
        strides,
        dtype,
        format: Format::Nd,
        device: *device,
        runtime: Arc::clone(&ctx.runtime),
    })
}

/// Allocates a tensor from host [`TensorData`] via synchronous H2D copy.
pub fn tensor_from_data(data: TensorData, device: &CannDevice) -> CannTensor {
    let dtype = data.dtype();
    let shape = data.shape().clone();
    let tensor = alloc_tensor(shape, dtype, device).expect("burn-cann alloc_tensor failed");
    if !tensor.is_empty() {
        let ctx = get_or_init_context(device.index).expect("burn-cann context");
        let bytes = data.as_bytes();
        ctx.h2d_sync(&tensor.buf, bytes)
            .expect("burn-cann h2d failed");
    }
    tensor
}

/// Reads a tensor back to host [`TensorData`], ensuring contiguity and stream synchronization.
pub fn tensor_into_data(tensor: CannTensor) -> CannResult<TensorData> {
    let dtype = tensor.dtype;
    let shape = tensor.shape.clone();
    let num_elems = shape.num_elements();
    if num_elems == 0 {
        return TensorData::try_from_bytes_vec(Vec::new(), shape, dtype)
            .map_err(|e| CannError::InvalidArgument(e.to_string()));
    }
    let contig = ensure_contiguous(&tensor)?;
    let ctx = get_or_init_context(contig.device.index)?;
    let byte_len = dtype_byte_len(dtype, num_elems)?;
    let mut host = vec![0u8; byte_len];
    ctx.d2h_sync(&mut host, &contig.buf)?;
    TensorData::try_from_bytes_vec(host, shape, dtype)
        .map_err(|e| CannError::InvalidArgument(e.to_string()))
}

/// Ensures `tensor` is row-major contiguous `Format::Nd`, materializing via `aclnnInplaceCopy` if needed.
pub fn ensure_contiguous(tensor: &CannTensor) -> CannResult<CannTensor> {
    if tensor.is_contiguous() || tensor.is_empty() {
        if tensor.is_empty() && !tensor.is_contiguous() {
            return alloc_tensor(tensor.shape.clone(), tensor.dtype, &tensor.device);
        }
        return Ok(tensor.clone());
    }
    let out = alloc_tensor(tensor.shape.clone(), tensor.dtype, &tensor.device)?;
    let src_view = tensor.to_view()?;
    let dst_view = out.to_view()?;
    let ctx = get_or_init_context(tensor.device.index)?;
    ctx.with_workspace(|rt, ws| rt.ops().inplace_copy(&dst_view, &src_view, ws, rt.default_stream()))?;
    Ok(out)
}

/// Clones `tensor` to a fresh contiguous buffer on its device.
pub fn clone_contiguous(tensor: &CannTensor) -> CannResult<CannTensor> {
    let out = alloc_tensor(tensor.shape.clone(), tensor.dtype, &tensor.device)?;
    if tensor.is_empty() {
        return Ok(out);
    }
    let src_view = tensor.to_view()?;
    let dst_view = out.to_view()?;
    let ctx = get_or_init_context(tensor.device.index)?;
    ctx.with_workspace(|rt, ws| rt.ops().inplace_copy(&dst_view, &src_view, ws, rt.default_stream()))?;
    Ok(out)
}

/// Moves `tensor` to `device` (zero-copy clone on same device).
pub fn to_device(tensor: CannTensor, device: &CannDevice) -> CannTensor {
    if tensor.device == *device {
        return tensor;
    }
    let data = tensor_into_data(tensor).expect("burn-cann cross-device d2h failed");
    tensor_from_data(data, device)
}

/// Creates a contiguous tensor filled with `value` via `aclnnInplaceFillScalar`.
pub fn full_tensor(shape: Shape, dtype: DType, value: Scalar, device: &CannDevice) -> CannResult<CannTensor> {
    let out = alloc_tensor(shape, dtype, device)?;
    if out.is_empty() {
        return Ok(out);
    }
    let cscalar = scalar_to_cann(value, dtype)?;
    let view = out.to_view()?;
    let ctx = get_or_init_context(device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops()
            .inplace_fill_scalar(&view, cscalar, ws, rt.default_stream())
    })?;
    Ok(out)
}

/// Casts `tensor` to `target_dtype` using `aclnnCast`.
pub fn cast_tensor(tensor: &CannTensor, target_dtype: DType) -> CannResult<CannTensor> {
    if tensor.dtype == target_dtype {
        return Ok(tensor.clone());
    }
    let out = alloc_tensor(tensor.shape.clone(), target_dtype, &tensor.device)?;
    if tensor.is_empty() {
        return Ok(out);
    }
    let src = ensure_contiguous(tensor)?;
    let cdst = burn_to_cann_dtype(target_dtype)?;
    let ctx = get_or_init_context(tensor.device.index)?;
    ctx.with_workspace(|rt, ws| {
        rt.ops()
            .cast(&src.to_view()?, cdst, &out.to_view()?, ws, rt.default_stream())
    })?;
    Ok(out)
}

/// Normalizes a Burn [`TensorMetadata`] index tensor into `DType::I64` for ACLNN indexing ops.
pub fn indices_to_i64(indices: &CannTensor) -> CannResult<CannTensor> {
    cast_tensor(indices, DType::I64)
}

/// Reshapes a tensor (zero-copy when contiguous, otherwise materializes first).
pub fn reshape_tensor(tensor: CannTensor, shape: Shape) -> CannResult<CannTensor> {
    let old_elems = tensor.num_elements();
    let new_elems = shape.num_elements();
    if old_elems != new_elems {
        return Err(CannError::InvalidShape(format!(
            "cannot reshape {} elements ({:?}) to {} elements ({:?})",
            old_elems,
            tensor.shape.as_slice(),
            new_elems,
            shape.as_slice()
        )));
    }
    let base = if tensor.is_contiguous() || tensor.is_empty() {
        tensor
    } else {
        ensure_contiguous(&tensor)?
    };
    let strides = contiguous_strides(&shape);
    Ok(CannTensor {
        buf: base.buf,
        shape,
        strides,
        dtype: base.dtype,
        format: Format::Nd,
        device: base.device,
        runtime: base.runtime,
    })
}

/// Swaps two dimensions via metadata strides and materializes contiguously.
pub fn swap_dims_tensor(tensor: CannTensor, dim1: usize, dim2: usize) -> CannResult<CannTensor> {
    let rank = tensor.shape.num_dims();
    if dim1 >= rank || dim2 >= rank {
        return Err(CannError::InvalidShape(format!(
            "swap_dims ({dim1}, {dim2}) out of range for rank {rank}"
        )));
    }
    if dim1 == dim2 || tensor.is_empty() {
        let mut dims = tensor.shape.to_vec();
        dims.swap(dim1, dim2);
        let new_shape = Shape::from(dims);
        if tensor.is_empty() {
            return alloc_tensor(new_shape, tensor.dtype, &tensor.device);
        }
        return Ok(tensor);
    }
    let mut dims = tensor.shape.to_vec();
    let mut strides = tensor.strides.clone();
    dims.swap(dim1, dim2);
    strides.swap(dim1, dim2);
    let view = CannTensor {
        buf: tensor.buf,
        shape: Shape::from(dims),
        strides,
        dtype: tensor.dtype,
        format: Format::Nd,
        device: tensor.device,
        runtime: tensor.runtime,
    };
    ensure_contiguous(&view)
}

/// Permutes dimensions via metadata strides and materializes contiguously.
pub fn permute_tensor(tensor: CannTensor, axes: &[usize]) -> CannResult<CannTensor> {
    let rank = tensor.shape.num_dims();
    if axes.len() != rank {
        return Err(CannError::InvalidShape(format!(
            "permute axes len {} != rank {rank}",
            axes.len()
        )));
    }
    let dims: Vec<usize> = axes.iter().map(|&a| tensor.shape[a]).collect();
    let strides: Vec<usize> = axes.iter().map(|&a| tensor.strides[a]).collect();
    let new_shape = Shape::from(dims);
    if tensor.is_empty() {
        return alloc_tensor(new_shape, tensor.dtype, &tensor.device);
    }
    let view = CannTensor {
        buf: tensor.buf,
        shape: new_shape,
        strides,
        dtype: tensor.dtype,
        format: Format::Nd,
        device: tensor.device,
        runtime: tensor.runtime,
    };
    ensure_contiguous(&view)
}

/// Computes the byte offset and new strided shape for a positive-step slice.
/// Returns `None` if any slice uses a negative step.
pub fn plan_positive_slice(
    shape: &Shape,
    strides: &[usize],
    slices: &[burn_backend::Slice],
    elem_bytes: usize,
) -> Option<(usize, Shape, Vec<usize>)> {
    let rank = shape.num_dims();
    let mut out_dims = shape.to_vec();
    let mut out_strides = strides.to_vec();
    let mut elem_offset = 0usize;
    for (dim, sl) in slices.iter().enumerate().take(rank) {
        if sl.step < 0 {
            return None;
        }
        let range = sl.to_range(shape[dim]);
        let step = sl.step as usize;
        out_dims[dim] = sl.output_size(shape[dim]);
        elem_offset += range.start * strides[dim];
        out_strides[dim] = strides[dim] * step;
    }
    Some((elem_offset * elem_bytes, Shape::from(out_dims), out_strides))
}
