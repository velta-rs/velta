//! Safe `pub(crate)` two-stage ACLNN operator dispatch with RAII descriptor guards.

use std::ffi::{c_void, CString};
use std::ptr;
use std::sync::Arc;

use crate::arena::WorkspaceArena;
use crate::error::{CannError, CannResult};
use crate::ffi::abi::{self, AclnnExecFn};
use crate::ffi::handles::{check_status_with_libs, DeviceContext, RawDeviceSlab, RawStream};
use crate::ffi::loader::{AclnnOpPair, CannLibraries};
use crate::runtime::{DType, Scalar};

const LIB_OPAPI: &str = "libopapi.so";

/// Validated tensor descriptor handed from safe `TensorView` into `ffi::aclnn`.
pub(crate) struct TensorDesc<'a> {
    pub slab: &'a RawDeviceSlab,
    pub byte_offset: usize,
    pub shape: &'a [i64],
    pub strides: &'a [i64],
    pub dtype_acl: i32,
    pub format_acl: i32,
    pub storage_dims: Vec<i64>,
}

// ---------------------------------------------------------------------------
// RAII Guards for `libnnopbase.so` host-side descriptors
// ---------------------------------------------------------------------------

struct AclTensorGuard {
    libs: Arc<CannLibraries>,
    raw: *mut c_void,
}

impl AclTensorGuard {
    fn as_const_ptr(&self) -> *const c_void {
        self.raw.cast_const()
    }

    fn as_mut_ptr(&self) -> *mut c_void {
        self.raw
    }

    fn disarm(&mut self) {
        self.raw = ptr::null_mut();
    }
}

impl Drop for AclTensorGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Created via `aclCreateTensor` and destroyed at most once.
            let _ = unsafe { (self.libs.meta.acl_destroy_tensor)(self.raw.cast_const()) };
            self.raw = ptr::null_mut();
        }
    }
}

struct AclScalarGuard {
    libs: Arc<CannLibraries>,
    raw: *mut c_void,
}

impl AclScalarGuard {
    fn as_const_ptr(&self) -> *const c_void {
        self.raw.cast_const()
    }
}

impl Drop for AclScalarGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Created via `aclCreateScalar` and destroyed once.
            let _ = unsafe { (self.libs.meta.acl_destroy_scalar)(self.raw.cast_const()) };
            self.raw = ptr::null_mut();
        }
    }
}

struct AclIntArrayGuard {
    libs: Arc<CannLibraries>,
    raw: *mut c_void,
}

impl AclIntArrayGuard {
    fn as_const_ptr(&self) -> *const c_void {
        self.raw.cast_const()
    }
}

impl Drop for AclIntArrayGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Created via `aclCreateIntArray` and destroyed once.
            let _ = unsafe { (self.libs.meta.acl_destroy_int_array)(self.raw.cast_const()) };
            self.raw = ptr::null_mut();
        }
    }
}

struct AclTensorListGuard {
    libs: Arc<CannLibraries>,
    raw: *mut c_void,
}

impl AclTensorListGuard {
    fn as_const_ptr(&self) -> *const c_void {
        self.raw.cast_const()
    }

    fn as_mut_ptr(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for AclTensorListGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Created via `aclCreateTensorList`; CANN destroys inner tensors too.
            let _ = unsafe { (self.libs.meta.acl_destroy_tensor_list)(self.raw.cast_const()) };
            self.raw = ptr::null_mut();
        }
    }
}

struct AclOpExecutorGuard {
    libs: Arc<CannLibraries>,
    raw: *mut c_void,
}

impl AclOpExecutorGuard {
    fn into_raw(mut self) -> *mut c_void {
        let ptr = self.raw;
        self.raw = ptr::null_mut();
        ptr
    }
}

impl Drop for AclOpExecutorGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Some(destroy) = self.libs.meta.acl_destroy_op_executor {
                // SAFETY: Stage-2 execute was not invoked, so we still own `self.raw`.
                let _ = unsafe { destroy(self.raw.cast_const()) };
            }
            self.raw = ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Descriptor constructors & two-stage executor helper
// ---------------------------------------------------------------------------

fn create_tensor(
    libs: &Arc<CannLibraries>,
    desc: &TensorDesc<'_>,
    api: &'static str,
) -> CannResult<AclTensorGuard> {
    let data_ptr = desc.slab.device_ptr_at(desc.byte_offset, api)?;
    // SAFETY: All slices are valid for the duration of `aclCreateTensor`; CANN copies metadata.
    let raw = unsafe {
        (libs.meta.acl_create_tensor)(
            desc.shape.as_ptr(),
            desc.shape.len() as u64,
            desc.dtype_acl,
            desc.strides.as_ptr(),
            0,
            desc.format_acl,
            desc.storage_dims.as_ptr(),
            desc.storage_dims.len() as u64,
            data_ptr,
        )
    };
    if raw.is_null() {
        return Err(CannError::NullHandle {
            api: "aclCreateTensor",
        });
    }
    Ok(AclTensorGuard {
        libs: Arc::clone(libs),
        raw,
    })
}

fn create_opt_tensor(
    libs: &Arc<CannLibraries>,
    desc: Option<&TensorDesc<'_>>,
    api: &'static str,
) -> CannResult<Option<AclTensorGuard>> {
    desc.map(|d| create_tensor(libs, d, api)).transpose()
}

fn opt_tensor_ptr(t: &Option<AclTensorGuard>) -> *const c_void {
    t.as_ref().map_or(ptr::null(), AclTensorGuard::as_const_ptr)
}

fn create_scalar(libs: &Arc<CannLibraries>, value: Scalar) -> CannResult<AclScalarGuard> {
    let dtype_acl = value.dtype().to_acl();
    // SAFETY: Pointer targets a live stack local whose type matches `dtype_acl`; CANN copies the value.
    let raw = unsafe {
        match value {
            Scalar::F32(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut f32).cast::<c_void>(), dtype_acl)
            }
            Scalar::F64(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut f64).cast::<c_void>(), dtype_acl)
            }
            Scalar::F16Bits(mut v) | Scalar::BF16Bits(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut u16).cast::<c_void>(), dtype_acl)
            }
            Scalar::I8(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut i8).cast::<c_void>(), dtype_acl)
            }
            Scalar::I16(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut i16).cast::<c_void>(), dtype_acl)
            }
            Scalar::I32(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut i32).cast::<c_void>(), dtype_acl)
            }
            Scalar::I64(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut i64).cast::<c_void>(), dtype_acl)
            }
            Scalar::U8(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut u8).cast::<c_void>(), dtype_acl)
            }
            Scalar::U32(mut v) => {
                (libs.meta.acl_create_scalar)((&mut v as *mut u32).cast::<c_void>(), dtype_acl)
            }
            Scalar::Bool(b) => {
                let mut v = u8::from(b);
                (libs.meta.acl_create_scalar)((&mut v as *mut u8).cast::<c_void>(), dtype_acl)
            }
        }
    };
    if raw.is_null() {
        return Err(CannError::NullHandle {
            api: "aclCreateScalar",
        });
    }
    Ok(AclScalarGuard {
        libs: Arc::clone(libs),
        raw,
    })
}

fn create_scalar_f32(libs: &Arc<CannLibraries>, value: f32) -> CannResult<AclScalarGuard> {
    create_scalar(libs, Scalar::F32(value))
}

fn create_alpha_scalar(
    libs: &Arc<CannLibraries>,
    alpha: f32,
    dtype_acl: i32,
) -> CannResult<AclScalarGuard> {
    let scalar = match dtype_acl {
        abi::ACL_INT8 => Scalar::I8(alpha as i8),
        abi::ACL_INT16 => Scalar::I16(alpha as i16),
        abi::ACL_INT32 => Scalar::I32(alpha as i32),
        abi::ACL_INT64 => Scalar::I64(alpha as i64),
        abi::ACL_UINT8 => Scalar::U8(alpha as u8),
        abi::ACL_UINT32 => Scalar::U32(alpha as u32),
        abi::ACL_DOUBLE => Scalar::F64(f64::from(alpha)),
        _ => Scalar::F32(alpha),
    };
    create_scalar(libs, scalar)
}

fn create_int_array(libs: &Arc<CannLibraries>, values: &[i64]) -> CannResult<AclIntArrayGuard> {
    // SAFETY: `values` slice is valid for `values.len()` elements; CANN copies the array.
    let raw = unsafe { (libs.meta.acl_create_int_array)(values.as_ptr(), values.len() as u64) };
    if raw.is_null() {
        return Err(CannError::NullHandle {
            api: "aclCreateIntArray",
        });
    }
    Ok(AclIntArrayGuard {
        libs: Arc::clone(libs),
        raw,
    })
}

fn create_opt_int_array(
    libs: &Arc<CannLibraries>,
    values: Option<&[i64]>,
) -> CannResult<Option<AclIntArrayGuard>> {
    values.map(|v| create_int_array(libs, v)).transpose()
}

fn opt_int_array_ptr(a: &Option<AclIntArrayGuard>) -> *const c_void {
    a.as_ref()
        .map_or(ptr::null(), AclIntArrayGuard::as_const_ptr)
}

fn create_tensor_list(
    libs: &Arc<CannLibraries>,
    mut tensors: Vec<AclTensorGuard>,
) -> CannResult<AclTensorListGuard> {
    let ptrs: Vec<*const c_void> = tensors.iter().map(AclTensorGuard::as_const_ptr).collect();
    // SAFETY: `ptrs` holds valid `aclTensor*` handles.
    let raw = unsafe { (libs.meta.acl_create_tensor_list)(ptrs.as_ptr(), ptrs.len() as u64) };
    if raw.is_null() {
        // On failure, `tensors` drops normally and frees every individual `aclTensor`.
        return Err(CannError::NullHandle {
            api: "aclCreateTensorList",
        });
    }
    // Per CANN spec, `aclDestroyTensorList` also destroys member tensors — disarm individual
    // guards to prevent double-free while guaranteeing zero leaks.
    for t in &mut tensors {
        t.disarm();
    }
    Ok(AclTensorListGuard {
        libs: Arc::clone(libs),
        raw,
    })
}

fn create_tensor_list_from_descs(
    libs: &Arc<CannLibraries>,
    descs: &[TensorDesc<'_>],
    api: &'static str,
) -> CannResult<AclTensorListGuard> {
    if descs.is_empty() {
        return Err(CannError::InvalidArgument(format!(
            "{api} tensor list cannot be empty"
        )));
    }
    let mut guards = Vec::with_capacity(descs.len());
    for desc in descs {
        guards.push(create_tensor(libs, desc, api)?);
    }
    create_tensor_list(libs, guards)
}

fn create_opt_tensor_list_from_descs(
    libs: &Arc<CannLibraries>,
    descs: Option<&[TensorDesc<'_>]>,
    api: &'static str,
) -> CannResult<Option<AclTensorListGuard>> {
    match descs {
        Some(slice) if !slice.is_empty() => {
            Ok(Some(create_tensor_list_from_descs(libs, slice, api)?))
        }
        _ => Ok(None),
    }
}

fn opt_tensor_list_ptr(list: &Option<AclTensorListGuard>) -> *const c_void {
    list.as_ref()
        .map_or(ptr::null(), AclTensorListGuard::as_const_ptr)
}

fn make_cstring(name: &str, value: &str) -> CannResult<CString> {
    CString::new(value)
        .map_err(|_| CannError::InvalidArgument(format!("{name} contains interior NUL byte")))
}

fn require_op<W: Copy>(
    pair: Option<AclnnOpPair<W>>,
    symbol: &'static str,
) -> CannResult<AclnnOpPair<W>> {
    pair.ok_or(CannError::MissingSymbol {
        lib: LIB_OPAPI,
        symbol,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_two_stage<F>(
    libs: &Arc<CannLibraries>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
    ws_api: &'static str,
    exec_api: &'static str,
    exec_fn: AclnnExecFn,
    stage1: F,
) -> CannResult<()>
where
    F: FnOnce(*mut u64, *mut *mut c_void) -> i32,
{
    let mut ws_size: u64 = 0;
    let mut executor: *mut c_void = ptr::null_mut();
    let st1 = stage1(&mut ws_size, &mut executor);
    check_status_with_libs(libs, ws_api, st1)?;
    if executor.is_null() {
        return Err(CannError::NullHandle { api: ws_api });
    }
    let exec_guard = AclOpExecutorGuard {
        libs: Arc::clone(libs),
        raw: executor,
    };

    let ws_ptr = if ws_size > 0 {
        let needed = usize::try_from(ws_size).map_err(|_| {
            CannError::InvalidArgument(format!(
                "{ws_api} requested workspace size {ws_size} exceeding usize"
            ))
        })?;
        if needed > ws.capacity_bytes() {
            if ws.is_frozen() || stream.is_capturing() {
                return Err(CannError::InvalidArgument(format!(
                    "{ws_api} requires {needed} bytes workspace exceeding capacity {} while workspace is frozen or stream is capturing",
                    ws.capacity_bytes()
                )));
            }
            if ws.capacity_bytes() > 0 {
                // Ensure prior async kernels on `stream` finish reading/writing the old workspace
                // slab before `ws.ensure` frees it (prevents async HBM use-after-free).
                stream.synchronize()?;
            }
        }
        ws.ensure(needed)?;
        let ws_buf = ws.buffer();
        ws_buf.slab().device_ptr_at(ws_buf.byte_offset(), exec_api)?
    } else {
        ptr::null_mut()
    };

    // Disarm guard: CANN assumes ownership of `executor` once Stage-2 execute is called.
    let exec_ptr = exec_guard.into_raw();
    // SAFETY: `exec_ptr` was created by matching `GetWorkspaceSize`, `ws_ptr` has at least
    // `ws_size` bytes when `ws_size > 0` (or null when 0), and `stream` is live.
    let st2 = unsafe { exec_fn(ws_ptr, ws_size, exec_ptr, stream.as_raw()) };
    check_status_with_libs(libs, exec_api, st2)
}

// ---------------------------------------------------------------------------
// All 30 Verified ACLNN Operator Dispatchers
// ---------------------------------------------------------------------------

pub(crate) fn mm(
    ctx: &DeviceContext,
    a: &TensorDesc<'_>,
    b: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    cube_math_type: i8,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.mm, "aclnnMm")?;
    let ta = create_tensor(libs, a, "aclnnMm")?;
    let tb = create_tensor(libs, b, "aclnnMm")?;
    let tout = create_tensor(libs, out, "aclnnMm")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnMmGetWorkspaceSize",
        "aclnnMm",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                ta.as_const_ptr(),
                tb.as_const_ptr(),
                tout.as_mut_ptr(),
                cube_math_type,
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn matmul(
    ctx: &DeviceContext,
    a: &TensorDesc<'_>,
    b: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    cube_math_type: i8,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.matmul, "aclnnMatmul")?;
    let ta = create_tensor(libs, a, "aclnnMatmul")?;
    let tb = create_tensor(libs, b, "aclnnMatmul")?;
    let tout = create_tensor(libs, out, "aclnnMatmul")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnMatmulGetWorkspaceSize",
        "aclnnMatmul",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                ta.as_const_ptr(),
                tb.as_const_ptr(),
                tout.as_mut_ptr(),
                cube_math_type,
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn bmm(
    ctx: &DeviceContext,
    a: &TensorDesc<'_>,
    b: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    cube_math_type: i8,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.bmm, "aclnnBatchMatMul")?;
    let ta = create_tensor(libs, a, "aclnnBatchMatMul")?;
    let tb = create_tensor(libs, b, "aclnnBatchMatMul")?;
    let tout = create_tensor(libs, out, "aclnnBatchMatMul")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnBatchMatMulGetWorkspaceSize",
        "aclnnBatchMatMul",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                ta.as_const_ptr(),
                tb.as_const_ptr(),
                tout.as_mut_ptr(),
                cube_math_type,
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rms_norm(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    gamma: &TensorDesc<'_>,
    epsilon: f64,
    y_out: &TensorDesc<'_>,
    rstd_out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.rms_norm, "aclnnRmsNorm")?;
    let tx = create_tensor(libs, x, "aclnnRmsNorm")?;
    let tg = create_tensor(libs, gamma, "aclnnRmsNorm")?;
    let ty = create_tensor(libs, y_out, "aclnnRmsNorm")?;
    let tr = create_tensor(libs, rstd_out, "aclnnRmsNorm")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnRmsNormGetWorkspaceSize",
        "aclnnRmsNorm",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tg.as_const_ptr(),
                epsilon,
                ty.as_mut_ptr(),
                tr.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_rms_norm(
    ctx: &DeviceContext,
    x1: &TensorDesc<'_>,
    x2: &TensorDesc<'_>,
    gamma: &TensorDesc<'_>,
    epsilon: f64,
    y_out: &TensorDesc<'_>,
    rstd_out: &TensorDesc<'_>,
    x_out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.add_rms_norm, "aclnnAddRmsNorm")?;
    let tx1 = create_tensor(libs, x1, "aclnnAddRmsNorm")?;
    let tx2 = create_tensor(libs, x2, "aclnnAddRmsNorm")?;
    let tg = create_tensor(libs, gamma, "aclnnAddRmsNorm")?;
    let ty = create_tensor(libs, y_out, "aclnnAddRmsNorm")?;
    let tr = create_tensor(libs, rstd_out, "aclnnAddRmsNorm")?;
    let txo = create_tensor(libs, x_out, "aclnnAddRmsNorm")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnAddRmsNormGetWorkspaceSize",
        "aclnnAddRmsNorm",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx1.as_const_ptr(),
                tx2.as_const_ptr(),
                tg.as_const_ptr(),
                epsilon,
                ty.as_mut_ptr(),
                tr.as_mut_ptr(),
                txo.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rotary_pos_emb(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    cos: &TensorDesc<'_>,
    sin: &TensorDesc<'_>,
    mode: i64,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.rotary_pos_emb, "aclnnRotaryPositionEmbedding")?;
    let tx = create_tensor(libs, x, "aclnnRotaryPositionEmbedding")?;
    let tcos = create_tensor(libs, cos, "aclnnRotaryPositionEmbedding")?;
    let tsin = create_tensor(libs, sin, "aclnnRotaryPositionEmbedding")?;
    let tout = create_tensor(libs, out, "aclnnRotaryPositionEmbedding")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnRotaryPositionEmbeddingGetWorkspaceSize",
        "aclnnRotaryPositionEmbedding",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tcos.as_const_ptr(),
                tsin.as_const_ptr(),
                mode,
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn unary_op(
    ctx: &DeviceContext,
    pair: Option<AclnnOpPair<abi::AclnnUnaryWsFn>>,
    ws_api: &'static str,
    exec_api: &'static str,
    x: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(pair, exec_api)?;
    let tx = create_tensor(libs, x, exec_api)?;
    let tout = create_tensor(libs, out, exec_api)?;
    execute_two_stage(libs, ws, stream, ws_api, exec_api, op.exec, |ws_sz, exec| unsafe {
        (op.get_ws)(tx.as_const_ptr(), tout.as_mut_ptr(), ws_sz, exec)
    })
}

#[allow(clippy::too_many_arguments)]
fn binary_op(
    ctx: &DeviceContext,
    pair: Option<AclnnOpPair<abi::AclnnBinaryWsFn>>,
    ws_api: &'static str,
    exec_api: &'static str,
    a: &TensorDesc<'_>,
    b: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(pair, exec_api)?;
    let ta = create_tensor(libs, a, exec_api)?;
    let tb = create_tensor(libs, b, exec_api)?;
    let tout = create_tensor(libs, out, exec_api)?;
    execute_two_stage(libs, ws, stream, ws_api, exec_api, op.exec, |ws_sz, exec| unsafe {
        (op.get_ws)(
            ta.as_const_ptr(),
            tb.as_const_ptr(),
            tout.as_mut_ptr(),
            ws_sz,
            exec,
        )
    })
}

pub(crate) fn silu(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    unary_op(
        ctx,
        ctx.libs().aclnn.silu,
        "aclnnSiluGetWorkspaceSize",
        "aclnnSilu",
        x,
        out,
        ws,
        stream,
    )
}

pub(crate) fn mul(
    ctx: &DeviceContext,
    a: &TensorDesc<'_>,
    b: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    binary_op(
        ctx,
        ctx.libs().aclnn.mul,
        "aclnnMulGetWorkspaceSize",
        "aclnnMul",
        a,
        b,
        out,
        ws,
        stream,
    )
}

pub(crate) fn muls(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    other: f32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.muls, "aclnnMuls")?;
    let tx = create_tensor(libs, x, "aclnnMuls")?;
    let ts = create_alpha_scalar(libs, other, out.dtype_acl)?;
    let tout = create_tensor(libs, out, "aclnnMuls")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnMulsGetWorkspaceSize",
        "aclnnMuls",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                ts.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn add(
    ctx: &DeviceContext,
    a: &TensorDesc<'_>,
    b: &TensorDesc<'_>,
    alpha: f32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.add, "aclnnAdd")?;
    let ta = create_tensor(libs, a, "aclnnAdd")?;
    let tb = create_tensor(libs, b, "aclnnAdd")?;
    let talpha = create_alpha_scalar(libs, alpha, out.dtype_acl)?;
    let tout = create_tensor(libs, out, "aclnnAdd")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnAddGetWorkspaceSize",
        "aclnnAdd",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                ta.as_const_ptr(),
                tb.as_const_ptr(),
                talpha.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn inplace_add(
    ctx: &DeviceContext,
    self_ref: &TensorDesc<'_>,
    other: &TensorDesc<'_>,
    alpha: f32,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.inplace_add, "aclnnInplaceAdd")?;
    let tref = create_tensor(libs, self_ref, "aclnnInplaceAdd")?;
    let tother = create_tensor(libs, other, "aclnnInplaceAdd")?;
    let talpha = create_alpha_scalar(libs, alpha, self_ref.dtype_acl)?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnInplaceAddGetWorkspaceSize",
        "aclnnInplaceAdd",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tref.as_mut_ptr(),
                tother.as_const_ptr(),
                talpha.as_const_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn sub(
    ctx: &DeviceContext,
    a: &TensorDesc<'_>,
    b: &TensorDesc<'_>,
    alpha: f32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.sub, "aclnnSub")?;
    let ta = create_tensor(libs, a, "aclnnSub")?;
    let tb = create_tensor(libs, b, "aclnnSub")?;
    let talpha = create_alpha_scalar(libs, alpha, out.dtype_acl)?;
    let tout = create_tensor(libs, out, "aclnnSub")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnSubGetWorkspaceSize",
        "aclnnSub",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                ta.as_const_ptr(),
                tb.as_const_ptr(),
                talpha.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn div(
    ctx: &DeviceContext,
    a: &TensorDesc<'_>,
    b: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    binary_op(
        ctx,
        ctx.libs().aclnn.div,
        "aclnnDivGetWorkspaceSize",
        "aclnnDiv",
        a,
        b,
        out,
        ws,
        stream,
    )
}

pub(crate) fn softmax(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.softmax, "aclnnSoftmax")?;
    let tx = create_tensor(libs, x, "aclnnSoftmax")?;
    let tout = create_tensor(libs, out, "aclnnSoftmax")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnSoftmaxGetWorkspaceSize",
        "aclnnSoftmax",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(tx.as_const_ptr(), dim, tout.as_mut_ptr(), ws_sz, exec)
        },
    )
}

pub(crate) fn cast(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dtype_acl: i32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.cast, "aclnnCast")?;
    let tx = create_tensor(libs, x, "aclnnCast")?;
    let tout = create_tensor(libs, out, "aclnnCast")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnCastGetWorkspaceSize",
        "aclnnCast",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(tx.as_const_ptr(), dtype_acl, tout.as_mut_ptr(), ws_sz, exec)
        },
    )
}

pub(crate) fn embedding(
    ctx: &DeviceContext,
    weight: &TensorDesc<'_>,
    indices: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    binary_op(
        ctx,
        ctx.libs().aclnn.embedding,
        "aclnnEmbeddingGetWorkspaceSize",
        "aclnnEmbedding",
        weight,
        indices,
        out,
        ws,
        stream,
    )
}

pub(crate) fn inplace_copy(
    ctx: &DeviceContext,
    self_ref: &TensorDesc<'_>,
    src: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.inplace_copy, "aclnnInplaceCopy")?;
    let tref = create_tensor(libs, self_ref, "aclnnInplaceCopy")?;
    let tsrc = create_tensor(libs, src, "aclnnInplaceCopy")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnInplaceCopyGetWorkspaceSize",
        "aclnnInplaceCopy",
        op.exec,
        |ws_sz, exec| unsafe { (op.get_ws)(tref.as_mut_ptr(), tsrc.as_const_ptr(), ws_sz, exec) },
    )
}

pub(crate) fn sigmoid(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    unary_op(
        ctx,
        ctx.libs().aclnn.sigmoid,
        "aclnnSigmoidGetWorkspaceSize",
        "aclnnSigmoid",
        x,
        out,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn softplus(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    beta: f32,
    threshold: f32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.softplus, "aclnnSoftplus")?;
    let tx = create_tensor(libs, x, "aclnnSoftplus")?;
    let tbeta = create_scalar_f32(libs, beta)?;
    let tthresh = create_scalar_f32(libs, threshold)?;
    let tout = create_tensor(libs, out, "aclnnSoftplus")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnSoftplusGetWorkspaceSize",
        "aclnnSoftplus",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tbeta.as_const_ptr(),
                tthresh.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn exp(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    unary_op(
        ctx,
        ctx.libs().aclnn.exp,
        "aclnnExpGetWorkspaceSize",
        "aclnnExp",
        x,
        out,
        ws,
        stream,
    )
}

pub(crate) fn rsqrt(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    unary_op(
        ctx,
        ctx.libs().aclnn.rsqrt,
        "aclnnRsqrtGetWorkspaceSize",
        "aclnnRsqrt",
        x,
        out,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn argmax(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    keepdim: bool,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.argmax, "aclnnArgMax")?;
    let tx = create_tensor(libs, x, "aclnnArgMax")?;
    let tout = create_tensor(libs, out, "aclnnArgMax")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnArgMaxGetWorkspaceSize",
        "aclnnArgMax",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                dim,
                keepdim,
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prompt_flash_attention_v3(
    ctx: &DeviceContext,
    q: &TensorDesc<'_>,
    k: &TensorDesc<'_>,
    v: &TensorDesc<'_>,
    atten_mask: Option<&TensorDesc<'_>>,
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
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.prompt_flash_attention_v3,
        "aclnnPromptFlashAttentionV3",
    )?;
    let layout_c = make_cstring("input_layout", input_layout)?;
    let tq = create_tensor(libs, q, "aclnnPromptFlashAttentionV3")?;
    let tk = create_tensor(libs, k, "aclnnPromptFlashAttentionV3")?;
    let tv = create_tensor(libs, v, "aclnnPromptFlashAttentionV3")?;
    let tmask = create_opt_tensor(libs, atten_mask, "aclnnPromptFlashAttentionV3")?;
    let a_seq = create_opt_int_array(libs, actual_seq_len)?;
    let a_seq_kv = create_opt_int_array(libs, actual_seq_len_kv)?;
    let tout = create_tensor(libs, out, "aclnnPromptFlashAttentionV3")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnPromptFlashAttentionV3GetWorkspaceSize",
        "aclnnPromptFlashAttentionV3",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tq.as_const_ptr(),
                tk.as_const_ptr(),
                tv.as_const_ptr(),
                ptr::null(), // pseShift
                opt_tensor_ptr(&tmask),
                opt_int_array_ptr(&a_seq),
                opt_int_array_ptr(&a_seq_kv),
                ptr::null(), // deq1
                ptr::null(), // q1
                ptr::null(), // deq2
                ptr::null(), // q2
                ptr::null(), // qoff2
                num_heads,
                scale,
                pre_tokens,
                next_tokens,
                layout_c.as_ptr(),
                num_kv_heads,
                sparse_mode,
                inner_precise,
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn incre_flash_attention_v4(
    ctx: &DeviceContext,
    q: &TensorDesc<'_>,
    k: &TensorDesc<'_>,
    v: &TensorDesc<'_>,
    atten_mask: Option<&TensorDesc<'_>>,
    actual_seq_len: &[i64],
    block_table: Option<&TensorDesc<'_>>,
    num_heads: i64,
    num_kv_heads: i64,
    scale: f64,
    input_layout: &str,
    block_size: i64,
    inner_precise: i64,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.incre_flash_attention_v4,
        "aclnnIncreFlashAttentionV4",
    )?;
    let layout_c = make_cstring("input_layout", input_layout)?;
    let tq = create_tensor(libs, q, "aclnnIncreFlashAttentionV4")?;
    // Key and Value are 1-element `aclTensorList`s (ownership transfers into `AclTensorListGuard`).
    let tk = create_tensor(libs, k, "aclnnIncreFlashAttentionV4")?;
    let k_list = create_tensor_list(libs, vec![tk])?;
    let tv = create_tensor(libs, v, "aclnnIncreFlashAttentionV4")?;
    let v_list = create_tensor_list(libs, vec![tv])?;
    let tmask = create_opt_tensor(libs, atten_mask, "aclnnIncreFlashAttentionV4")?;
    let a_seq = create_int_array(libs, actual_seq_len)?;
    let tblk = create_opt_tensor(libs, block_table, "aclnnIncreFlashAttentionV4")?;
    let tout = create_tensor(libs, out, "aclnnIncreFlashAttentionV4")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnIncreFlashAttentionV4GetWorkspaceSize",
        "aclnnIncreFlashAttentionV4",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tq.as_const_ptr(),
                k_list.as_const_ptr(),
                v_list.as_const_ptr(),
                ptr::null(), // pseShift
                opt_tensor_ptr(&tmask),
                a_seq.as_const_ptr(),
                ptr::null(), // deq1
                ptr::null(), // q1
                ptr::null(), // deq2
                ptr::null(), // q2
                ptr::null(), // qoff2
                ptr::null(), // antiScale
                ptr::null(), // antiOff
                opt_tensor_ptr(&tblk),
                ptr::null(), // kvPad
                num_heads,
                scale,
                layout_c.as_ptr(),
                num_kv_heads,
                block_size,
                inner_precise,
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn weight_quant_batch_matmul_v2(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    weight: &TensorDesc<'_>,
    antiquant_scale: &TensorDesc<'_>,
    antiquant_offset: Option<&TensorDesc<'_>>,
    quant_scale: Option<&TensorDesc<'_>>,
    quant_offset: Option<&TensorDesc<'_>>,
    bias: Option<&TensorDesc<'_>>,
    antiquant_group_size: i32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.weight_quant_batch_matmul_v2,
        "aclnnWeightQuantBatchMatmulV2",
    )?;
    let tx = create_tensor(libs, x, "aclnnWeightQuantBatchMatmulV2")?;
    let tw = create_tensor(libs, weight, "aclnnWeightQuantBatchMatmulV2")?;
    let tas = create_tensor(libs, antiquant_scale, "aclnnWeightQuantBatchMatmulV2")?;
    let tao = create_opt_tensor(libs, antiquant_offset, "aclnnWeightQuantBatchMatmulV2")?;
    let tqs = create_opt_tensor(libs, quant_scale, "aclnnWeightQuantBatchMatmulV2")?;
    let tqo = create_opt_tensor(libs, quant_offset, "aclnnWeightQuantBatchMatmulV2")?;
    let tb = create_opt_tensor(libs, bias, "aclnnWeightQuantBatchMatmulV2")?;
    let ty = create_tensor(libs, out, "aclnnWeightQuantBatchMatmulV2")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnWeightQuantBatchMatmulV2GetWorkspaceSize",
        "aclnnWeightQuantBatchMatmulV2",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tw.as_const_ptr(),
                tas.as_const_ptr(),
                opt_tensor_ptr(&tao),
                opt_tensor_ptr(&tqs),
                opt_tensor_ptr(&tqo),
                opt_tensor_ptr(&tb),
                antiquant_group_size,
                ty.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn weight_quant_batch_matmul_v3(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    weight: &TensorDesc<'_>,
    antiquant_scale: &TensorDesc<'_>,
    antiquant_offset: Option<&TensorDesc<'_>>,
    quant_scale: Option<&TensorDesc<'_>>,
    quant_offset: Option<&TensorDesc<'_>>,
    bias: Option<&TensorDesc<'_>>,
    antiquant_group_size: i32,
    inner_precise: i32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.weight_quant_batch_matmul_v3,
        "aclnnWeightQuantBatchMatmulV3",
    )?;
    let tx = create_tensor(libs, x, "aclnnWeightQuantBatchMatmulV3")?;
    let tw = create_tensor(libs, weight, "aclnnWeightQuantBatchMatmulV3")?;
    let tas = create_tensor(libs, antiquant_scale, "aclnnWeightQuantBatchMatmulV3")?;
    let tao = create_opt_tensor(libs, antiquant_offset, "aclnnWeightQuantBatchMatmulV3")?;
    let tqs = create_opt_tensor(libs, quant_scale, "aclnnWeightQuantBatchMatmulV3")?;
    let tqo = create_opt_tensor(libs, quant_offset, "aclnnWeightQuantBatchMatmulV3")?;
    let tb = create_opt_tensor(libs, bias, "aclnnWeightQuantBatchMatmulV3")?;
    let ty = create_tensor(libs, out, "aclnnWeightQuantBatchMatmulV3")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnWeightQuantBatchMatmulV3GetWorkspaceSize",
        "aclnnWeightQuantBatchMatmulV3",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tw.as_const_ptr(),
                tas.as_const_ptr(),
                opt_tensor_ptr(&tao),
                opt_tensor_ptr(&tqs),
                opt_tensor_ptr(&tqo),
                opt_tensor_ptr(&tb),
                antiquant_group_size,
                inner_precise,
                ty.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_conv1d_fn(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    weight: &TensorDesc<'_>,
    conv_states_ref: &TensorDesc<'_>,
    bias: Option<&TensorDesc<'_>>,
    query_start_loc: Option<&TensorDesc<'_>>,
    cache_indices: Option<&TensorDesc<'_>>,
    initial_state_mode: Option<&TensorDesc<'_>>,
    block_idx_first_scheduled_token: Option<&TensorDesc<'_>>,
    block_idx_last_scheduled_token: Option<&TensorDesc<'_>>,
    initial_state_idx: Option<&TensorDesc<'_>>,
    num_computed_tokens: Option<&TensorDesc<'_>>,
    activation: &str,
    null_block_id: i64,
    block_size_to_align: i64,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.causal_conv1d_fn, "aclnnCausalConv1dFn")?;
    let act_c = make_cstring("activation", activation)?;
    let tx = create_tensor(libs, x, "aclnnCausalConv1dFn")?;
    let tw = create_tensor(libs, weight, "aclnnCausalConv1dFn")?;
    let tstates = create_tensor(libs, conv_states_ref, "aclnnCausalConv1dFn")?;
    let tbias = create_opt_tensor(libs, bias, "aclnnCausalConv1dFn")?;
    let tqstart = create_opt_tensor(libs, query_start_loc, "aclnnCausalConv1dFn")?;
    let tcache = create_opt_tensor(libs, cache_indices, "aclnnCausalConv1dFn")?;
    let tinit_mode = create_opt_tensor(libs, initial_state_mode, "aclnnCausalConv1dFn")?;
    let tblk_first = create_opt_tensor(
        libs,
        block_idx_first_scheduled_token,
        "aclnnCausalConv1dFn",
    )?;
    let tblk_last =
        create_opt_tensor(libs, block_idx_last_scheduled_token, "aclnnCausalConv1dFn")?;
    let tinit_idx = create_opt_tensor(libs, initial_state_idx, "aclnnCausalConv1dFn")?;
    let tnum_comp = create_opt_tensor(libs, num_computed_tokens, "aclnnCausalConv1dFn")?;
    let ty = create_tensor(libs, out, "aclnnCausalConv1dFn")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnCausalConv1dFnGetWorkspaceSize",
        "aclnnCausalConv1dFn",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tw.as_const_ptr(),
                tstates.as_mut_ptr(),
                opt_tensor_ptr(&tbias),
                opt_tensor_ptr(&tqstart),
                opt_tensor_ptr(&tcache),
                opt_tensor_ptr(&tinit_mode),
                opt_tensor_ptr(&tblk_first),
                opt_tensor_ptr(&tblk_last),
                opt_tensor_ptr(&tinit_idx),
                opt_tensor_ptr(&tnum_comp),
                act_c.as_ptr(),
                null_block_id,
                block_size_to_align,
                ty.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_conv1d_update(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    weight: &TensorDesc<'_>,
    conv_states_ref: &TensorDesc<'_>,
    bias: Option<&TensorDesc<'_>>,
    query_start_loc: Option<&TensorDesc<'_>>,
    cache_indices: Option<&TensorDesc<'_>>,
    num_accepted_tokens: Option<&TensorDesc<'_>>,
    block_idx_last_scheduled_token: Option<&TensorDesc<'_>>,
    initial_state_idx: Option<&TensorDesc<'_>>,
    activation: &str,
    null_block_id: i64,
    max_query_len: i64,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.causal_conv1d_update, "aclnnCausalConv1dUpdate")?;
    let act_c = make_cstring("activation", activation)?;
    let tx = create_tensor(libs, x, "aclnnCausalConv1dUpdate")?;
    let tw = create_tensor(libs, weight, "aclnnCausalConv1dUpdate")?;
    let tstates = create_tensor(libs, conv_states_ref, "aclnnCausalConv1dUpdate")?;
    let tbias = create_opt_tensor(libs, bias, "aclnnCausalConv1dUpdate")?;
    let tqstart = create_opt_tensor(libs, query_start_loc, "aclnnCausalConv1dUpdate")?;
    let tcache = create_opt_tensor(libs, cache_indices, "aclnnCausalConv1dUpdate")?;
    let tnum_acc = create_opt_tensor(libs, num_accepted_tokens, "aclnnCausalConv1dUpdate")?;
    let tblk_last = create_opt_tensor(
        libs,
        block_idx_last_scheduled_token,
        "aclnnCausalConv1dUpdate",
    )?;
    let tinit_idx = create_opt_tensor(libs, initial_state_idx, "aclnnCausalConv1dUpdate")?;
    let ty = create_tensor(libs, out, "aclnnCausalConv1dUpdate")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnCausalConv1dUpdateGetWorkspaceSize",
        "aclnnCausalConv1dUpdate",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tw.as_const_ptr(),
                tstates.as_mut_ptr(),
                opt_tensor_ptr(&tbias),
                opt_tensor_ptr(&tqstart),
                opt_tensor_ptr(&tcache),
                opt_tensor_ptr(&tnum_acc),
                opt_tensor_ptr(&tblk_last),
                opt_tensor_ptr(&tinit_idx),
                act_c.as_ptr(),
                null_block_id,
                max_query_len,
                ty.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_gated_delta_rule(
    ctx: &DeviceContext,
    q: &TensorDesc<'_>,
    k: &TensorDesc<'_>,
    v: &TensorDesc<'_>,
    beta: &TensorDesc<'_>,
    initial_state: Option<&TensorDesc<'_>>,
    actual_seq_lengths: &TensorDesc<'_>,
    g: Option<&TensorDesc<'_>>,
    scale_value: f32,
    out: &TensorDesc<'_>,
    final_state: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.chunk_gated_delta_rule,
        "aclnnChunkGatedDeltaRule",
    )?;
    let tq = create_tensor(libs, q, "aclnnChunkGatedDeltaRule")?;
    let tk = create_tensor(libs, k, "aclnnChunkGatedDeltaRule")?;
    let tv = create_tensor(libs, v, "aclnnChunkGatedDeltaRule")?;
    let tbeta = create_tensor(libs, beta, "aclnnChunkGatedDeltaRule")?;
    let tinit = create_opt_tensor(libs, initial_state, "aclnnChunkGatedDeltaRule")?;
    let tseq = create_tensor(libs, actual_seq_lengths, "aclnnChunkGatedDeltaRule")?;
    let tg = create_opt_tensor(libs, g, "aclnnChunkGatedDeltaRule")?;
    let tout = create_tensor(libs, out, "aclnnChunkGatedDeltaRule")?;
    let tfinal = create_tensor(libs, final_state, "aclnnChunkGatedDeltaRule")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnChunkGatedDeltaRuleGetWorkspaceSize",
        "aclnnChunkGatedDeltaRule",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tq.as_const_ptr(),
                tk.as_const_ptr(),
                tv.as_const_ptr(),
                tbeta.as_const_ptr(),
                opt_tensor_ptr(&tinit),
                tseq.as_const_ptr(),
                opt_tensor_ptr(&tg),
                scale_value,
                tout.as_mut_ptr(),
                tfinal.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn recurrent_gated_delta_rule(
    ctx: &DeviceContext,
    q: &TensorDesc<'_>,
    k: &TensorDesc<'_>,
    v: &TensorDesc<'_>,
    beta: &TensorDesc<'_>,
    state_ref: &TensorDesc<'_>,
    actual_seq_lengths: Option<&TensorDesc<'_>>,
    ssm_state_indices: Option<&TensorDesc<'_>>,
    g: Option<&TensorDesc<'_>>,
    gk: Option<&TensorDesc<'_>>,
    num_accepted_tokens: Option<&TensorDesc<'_>>,
    scale_value: f32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.recurrent_gated_delta_rule,
        "aclnnRecurrentGatedDeltaRule",
    )?;
    let tq = create_tensor(libs, q, "aclnnRecurrentGatedDeltaRule")?;
    let tk = create_tensor(libs, k, "aclnnRecurrentGatedDeltaRule")?;
    let tv = create_tensor(libs, v, "aclnnRecurrentGatedDeltaRule")?;
    let tbeta = create_tensor(libs, beta, "aclnnRecurrentGatedDeltaRule")?;
    let tstate = create_tensor(libs, state_ref, "aclnnRecurrentGatedDeltaRule")?;
    let tseq = create_opt_tensor(libs, actual_seq_lengths, "aclnnRecurrentGatedDeltaRule")?;
    let tssm = create_opt_tensor(libs, ssm_state_indices, "aclnnRecurrentGatedDeltaRule")?;
    let tg = create_opt_tensor(libs, g, "aclnnRecurrentGatedDeltaRule")?;
    let tgk = create_opt_tensor(libs, gk, "aclnnRecurrentGatedDeltaRule")?;
    let tacc = create_opt_tensor(libs, num_accepted_tokens, "aclnnRecurrentGatedDeltaRule")?;
    let tout = create_tensor(libs, out, "aclnnRecurrentGatedDeltaRule")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnRecurrentGatedDeltaRuleGetWorkspaceSize",
        "aclnnRecurrentGatedDeltaRule",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tq.as_const_ptr(),
                tk.as_const_ptr(),
                tv.as_const_ptr(),
                tbeta.as_const_ptr(),
                tstate.as_mut_ptr(),
                opt_tensor_ptr(&tseq),
                opt_tensor_ptr(&tssm),
                opt_tensor_ptr(&tg),
                opt_tensor_ptr(&tgk),
                opt_tensor_ptr(&tacc),
                scale_value,
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

// ---------------------------------------------------------------------------
// Stage 1-3 Extended ACLNN Operator Dispatchers
// ---------------------------------------------------------------------------

pub(crate) fn calculate_matmul_weight_size_v2(
    ctx: &DeviceContext,
    shape: &[i64],
    dtype_acl: i32,
) -> CannResult<u64> {
    let libs = ctx.libs();
    let func = libs
        .aclnn
        .calculate_matmul_weight_size_v2
        .ok_or(CannError::MissingSymbol {
            lib: LIB_OPAPI,
            symbol: "aclnnCalculateMatmulWeightSizeV2",
        })?;
    let shape_arr = create_int_array(libs, shape)?;
    let mut weight_size: u64 = 0;
    // SAFETY: `shape_arr` is a valid `aclIntArray*`, `dtype_acl` is a verified `aclDataType`,
    // and `weight_size` is a valid stack out pointer. `shape_arr` drops via RAII afterward.
    let ret = unsafe { func(shape_arr.as_const_ptr(), dtype_acl, &mut weight_size) };
    check_status_with_libs(libs, "aclnnCalculateMatmulWeightSizeV2", ret)?;
    Ok(weight_size)
}

pub(crate) fn trans_matmul_weight(
    ctx: &DeviceContext,
    weight_ref: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.trans_matmul_weight, "aclnnTransMatmulWeight")?;
    let tw = create_tensor(libs, weight_ref, "aclnnTransMatmulWeight")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnTransMatmulWeightGetWorkspaceSize",
        "aclnnTransMatmulWeight",
        op.exec,
        |ws_sz, exec| unsafe { (op.get_ws)(tw.as_mut_ptr(), ws_sz, exec) },
    )
}

pub(crate) fn matmul_weight_nz(
    ctx: &DeviceContext,
    a: &TensorDesc<'_>,
    b_nz: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    cube_math_type: i8,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.matmul_weight_nz, "aclnnMatmulWeightNz")?;
    let ta = create_tensor(libs, a, "aclnnMatmulWeightNz")?;
    let tb = create_tensor(libs, b_nz, "aclnnMatmulWeightNz")?;
    let tout = create_tensor(libs, out, "aclnnMatmulWeightNz")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnMatmulWeightNzGetWorkspaceSize",
        "aclnnMatmulWeightNz",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                ta.as_const_ptr(),
                tb.as_const_ptr(),
                tout.as_mut_ptr(),
                cube_math_type,
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn weight_quant_batch_matmul_nz(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    weight_nz: &TensorDesc<'_>,
    antiquant_scale: &TensorDesc<'_>,
    antiquant_offset: Option<&TensorDesc<'_>>,
    bias: Option<&TensorDesc<'_>>,
    group_size: i32,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.weight_quant_batch_matmul_nz,
        "aclnnWeightQuantBatchMatmulNz",
    )?;
    let tx = create_tensor(libs, x, "aclnnWeightQuantBatchMatmulNz")?;
    let tw = create_tensor(libs, weight_nz, "aclnnWeightQuantBatchMatmulNz")?;
    let tas = create_tensor(libs, antiquant_scale, "aclnnWeightQuantBatchMatmulNz")?;
    let tao = create_opt_tensor(libs, antiquant_offset, "aclnnWeightQuantBatchMatmulNz")?;
    let tb = create_opt_tensor(libs, bias, "aclnnWeightQuantBatchMatmulNz")?;
    let ty = create_tensor(libs, out, "aclnnWeightQuantBatchMatmulNz")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnWeightQuantBatchMatmulNzGetWorkspaceSize",
        "aclnnWeightQuantBatchMatmulNz",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tw.as_const_ptr(),
                tas.as_const_ptr(),
                opt_tensor_ptr(&tao),
                ptr::null(), // quantScaleOpt
                ptr::null(), // quantOffsetOpt
                opt_tensor_ptr(&tb),
                group_size,
                ty.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gating_top_k_softmax_v2(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    k: i64,
    renorm: i64,
    y_out: &TensorDesc<'_>,
    expert_idx_out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.moe_gating_top_k_softmax_v2,
        "aclnnMoeGatingTopKSoftmaxV2",
    )?;
    let tx = create_tensor(libs, x, "aclnnMoeGatingTopKSoftmaxV2")?;
    let ty = create_tensor(libs, y_out, "aclnnMoeGatingTopKSoftmaxV2")?;
    let tidx = create_tensor(libs, expert_idx_out, "aclnnMoeGatingTopKSoftmaxV2")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize",
        "aclnnMoeGatingTopKSoftmaxV2",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                ptr::null(), // finishedOpt
                k,
                renorm,
                false, // outputSoftmaxResultFlag
                ty.as_mut_ptr(),
                tidx.as_mut_ptr(),
                ptr::null_mut(), // softmaxResultOutOpt
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn grouped_matmul_v4(
    ctx: &DeviceContext,
    x: &[TensorDesc<'_>],
    weight: &[TensorDesc<'_>],
    bias: Option<&[TensorDesc<'_>]>,
    antiquant_scale: Option<&[TensorDesc<'_>]>,
    antiquant_offset: Option<&[TensorDesc<'_>]>,
    group_list: Option<&TensorDesc<'_>>,
    split_item: i64,
    group_type: i64,
    group_list_type: i64,
    act_type: i64,
    out: &[TensorDesc<'_>],
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.grouped_matmul_v4, "aclnnGroupedMatmulV4")?;
    let lx = create_tensor_list_from_descs(libs, x, "aclnnGroupedMatmulV4")?;
    let lw = create_tensor_list_from_descs(libs, weight, "aclnnGroupedMatmulV4")?;
    let lbias = create_opt_tensor_list_from_descs(libs, bias, "aclnnGroupedMatmulV4")?;
    let las = create_opt_tensor_list_from_descs(libs, antiquant_scale, "aclnnGroupedMatmulV4")?;
    let lao = create_opt_tensor_list_from_descs(libs, antiquant_offset, "aclnnGroupedMatmulV4")?;
    let tgroup = create_opt_tensor(libs, group_list, "aclnnGroupedMatmulV4")?;
    let lout = create_tensor_list_from_descs(libs, out, "aclnnGroupedMatmulV4")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnGroupedMatmulV4GetWorkspaceSize",
        "aclnnGroupedMatmulV4",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                lx.as_const_ptr(),
                lw.as_const_ptr(),
                opt_tensor_list_ptr(&lbias),
                ptr::null(), // scaleOpt
                ptr::null(), // offsetOpt
                opt_tensor_list_ptr(&las),
                opt_tensor_list_ptr(&lao),
                ptr::null(), // perTokenScaleOpt
                opt_tensor_ptr(&tgroup),
                ptr::null(), // actInOpt
                ptr::null(), // actQScaleOpt
                ptr::null(), // actQOffOpt
                split_item,
                group_type,
                group_list_type,
                act_type,
                lout.as_mut_ptr(),
                ptr::null_mut(), // actFeatOutOpt
                ptr::null_mut(), // dynQScaleOutOpt
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn swi_glu(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.swi_glu, "aclnnSwiGlu")?;
    let tx = create_tensor(libs, x, "aclnnSwiGlu")?;
    let tout = create_tensor(libs, out, "aclnnSwiGlu")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnSwiGluGetWorkspaceSize",
        "aclnnSwiGlu",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(tx.as_const_ptr(), dim, tout.as_mut_ptr(), ws_sz, exec)
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn grouped_matmul_weight_nz(
    ctx: &DeviceContext,
    x: &[TensorDesc<'_>],
    weight_nz: &[TensorDesc<'_>],
    bias: Option<&[TensorDesc<'_>]>,
    antiquant_scale: Option<&[TensorDesc<'_>]>,
    antiquant_offset: Option<&[TensorDesc<'_>]>,
    group_list: Option<&TensorDesc<'_>>,
    split_item: i64,
    group_type: i64,
    group_list_type: i64,
    act_type: i64,
    quant_group_size: i64,
    out: &[TensorDesc<'_>],
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.grouped_matmul_weight_nz,
        "aclnnGroupedMatmulWeightNz",
    )?;
    let lx = create_tensor_list_from_descs(libs, x, "aclnnGroupedMatmulWeightNz")?;
    let lw = create_tensor_list_from_descs(libs, weight_nz, "aclnnGroupedMatmulWeightNz")?;
    let lbias = create_opt_tensor_list_from_descs(libs, bias, "aclnnGroupedMatmulWeightNz")?;
    let las =
        create_opt_tensor_list_from_descs(libs, antiquant_scale, "aclnnGroupedMatmulWeightNz")?;
    let lao =
        create_opt_tensor_list_from_descs(libs, antiquant_offset, "aclnnGroupedMatmulWeightNz")?;
    let tgroup = create_opt_tensor(libs, group_list, "aclnnGroupedMatmulWeightNz")?;
    let lout = create_tensor_list_from_descs(libs, out, "aclnnGroupedMatmulWeightNz")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnGroupedMatmulWeightNzGetWorkspaceSize",
        "aclnnGroupedMatmulWeightNz",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                lx.as_const_ptr(),
                lw.as_const_ptr(),
                opt_tensor_list_ptr(&lbias),
                ptr::null(), // scaleOptional
                ptr::null(), // offsetOptional
                opt_tensor_list_ptr(&las),
                opt_tensor_list_ptr(&lao),
                ptr::null(), // perTokenScaleOptional
                opt_tensor_ptr(&tgroup),
                ptr::null(), // activationInputOptional
                ptr::null(), // activationQuantScaleOptional
                ptr::null(), // activationQuantOffsetOptional
                split_item,
                group_type,
                group_list_type,
                act_type,
                ptr::null_mut(), // tuningConfigOptional
                quant_group_size,
                lout.as_mut_ptr(),
                ptr::null_mut(), // activationFeatureOutOptional
                ptr::null_mut(), // dynQuantScaleOutOptional
                ws_sz,
                exec,
            )
        },
    )
}

// ---------------------------------------------------------------------------
// Phase 1B Verified Tier-1 ACLNN Dispatchers (49 ops)
// ---------------------------------------------------------------------------

macro_rules! impl_tier1_unary {
    ($fn_name:ident, $field:ident, $ws_api:literal, $exec_api:literal) => {
        pub(crate) fn $fn_name(
            ctx: &DeviceContext,
            x: &TensorDesc<'_>,
            out: &TensorDesc<'_>,
            ws: &mut WorkspaceArena,
            stream: &RawStream,
        ) -> CannResult<()> {
            unary_op(ctx, ctx.libs().aclnn.$field, $ws_api, $exec_api, x, out, ws, stream)
        }
    };
}

impl_tier1_unary!(log, log, "aclnnLogGetWorkspaceSize", "aclnnLog");
impl_tier1_unary!(sin, sin, "aclnnSinGetWorkspaceSize", "aclnnSin");
impl_tier1_unary!(cos, cos, "aclnnCosGetWorkspaceSize", "aclnnCos");
impl_tier1_unary!(abs, abs, "aclnnAbsGetWorkspaceSize", "aclnnAbs");
impl_tier1_unary!(neg, neg, "aclnnNegGetWorkspaceSize", "aclnnNeg");
impl_tier1_unary!(reciprocal, reciprocal, "aclnnReciprocalGetWorkspaceSize", "aclnnReciprocal");
impl_tier1_unary!(sqrt, sqrt, "aclnnSqrtGetWorkspaceSize", "aclnnSqrt");
impl_tier1_unary!(gelu, gelu, "aclnnGeluGetWorkspaceSize", "aclnnGelu");
impl_tier1_unary!(erf, erf, "aclnnErfGetWorkspaceSize", "aclnnErf");
impl_tier1_unary!(relu, relu, "aclnnReluGetWorkspaceSize", "aclnnRelu");
impl_tier1_unary!(tanh, tanh, "aclnnTanhGetWorkspaceSize", "aclnnTanh");
impl_tier1_unary!(floor, floor, "aclnnFloorGetWorkspaceSize", "aclnnFloor");
impl_tier1_unary!(ceil, ceil, "aclnnCeilGetWorkspaceSize", "aclnnCeil");
impl_tier1_unary!(round, round, "aclnnRoundGetWorkspaceSize", "aclnnRound");
impl_tier1_unary!(sign, sign, "aclnnSignGetWorkspaceSize", "aclnnSign");
impl_tier1_unary!(min_all, min_all, "aclnnMinGetWorkspaceSize", "aclnnMin");
impl_tier1_unary!(max_all, max_all, "aclnnMaxGetWorkspaceSize", "aclnnMax");

macro_rules! impl_tier1_binary {
    ($fn_name:ident, $field:ident, $ws_api:literal, $exec_api:literal) => {
        pub(crate) fn $fn_name(
            ctx: &DeviceContext,
            a: &TensorDesc<'_>,
            b: &TensorDesc<'_>,
            out: &TensorDesc<'_>,
            ws: &mut WorkspaceArena,
            stream: &RawStream,
        ) -> CannResult<()> {
            binary_op(ctx, ctx.libs().aclnn.$field, $ws_api, $exec_api, a, b, out, ws, stream)
        }
    };
}

impl_tier1_binary!(maximum, maximum, "aclnnMaximumGetWorkspaceSize", "aclnnMaximum");
impl_tier1_binary!(minimum, minimum, "aclnnMinimumGetWorkspaceSize", "aclnnMinimum");
impl_tier1_binary!(eq_tensor, eq_tensor, "aclnnEqTensorGetWorkspaceSize", "aclnnEqTensor");
impl_tier1_binary!(ne_tensor, ne_tensor, "aclnnNeTensorGetWorkspaceSize", "aclnnNeTensor");
impl_tier1_binary!(le_tensor, le_tensor, "aclnnLeTensorGetWorkspaceSize", "aclnnLeTensor");
impl_tier1_binary!(ge_tensor, ge_tensor, "aclnnGeTensorGetWorkspaceSize", "aclnnGeTensor");
impl_tier1_binary!(lt_tensor, lt_tensor, "aclnnLtTensorGetWorkspaceSize", "aclnnLtTensor");
impl_tier1_binary!(gt_tensor, gt_tensor, "aclnnGtTensorGetWorkspaceSize", "aclnnGtTensor");

#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_sum(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dims: &[i64],
    keep_dims: bool,
    dtype: DType,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.reduce_sum, "aclnnReduceSum")?;
    let tx = create_tensor(libs, x, "aclnnReduceSum")?;
    let tdims = create_int_array(libs, dims)?;
    let tout = create_tensor(libs, out, "aclnnReduceSum")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnReduceSumGetWorkspaceSize",
        "aclnnReduceSum",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tdims.as_const_ptr(),
                keep_dims,
                dtype.to_acl(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn amin_amax_op(
    ctx: &DeviceContext,
    pair: Option<AclnnOpPair<abi::AclnnAminAmaxWsFn>>,
    ws_api: &'static str,
    exec_api: &'static str,
    x: &TensorDesc<'_>,
    dims: &[i64],
    keep_dim: bool,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(pair, exec_api)?;
    let tx = create_tensor(libs, x, exec_api)?;
    let tdims = create_int_array(libs, dims)?;
    let tout = create_tensor(libs, out, exec_api)?;
    execute_two_stage(libs, ws, stream, ws_api, exec_api, op.exec, |ws_sz, exec| unsafe {
        (op.get_ws)(
            tx.as_const_ptr(),
            tdims.as_const_ptr(),
            keep_dim,
            tout.as_mut_ptr(),
            ws_sz,
            exec,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn amin(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dims: &[i64],
    keep_dim: bool,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    amin_amax_op(
        ctx,
        ctx.libs().aclnn.amin,
        "aclnnAminGetWorkspaceSize",
        "aclnnAmin",
        x,
        dims,
        keep_dim,
        out,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn amax(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dims: &[i64],
    keep_dim: bool,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    amin_amax_op(
        ctx,
        ctx.libs().aclnn.amax,
        "aclnnAmaxGetWorkspaceSize",
        "aclnnAmax",
        x,
        dims,
        keep_dim,
        out,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn min_max_dim_op(
    ctx: &DeviceContext,
    pair: Option<AclnnOpPair<abi::AclnnMinMaxDimWsFn>>,
    ws_api: &'static str,
    exec_api: &'static str,
    x: &TensorDesc<'_>,
    dim: i64,
    keepdim: bool,
    out: &TensorDesc<'_>,
    indices: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(pair, exec_api)?;
    let tx = create_tensor(libs, x, exec_api)?;
    let tout = create_tensor(libs, out, exec_api)?;
    let tidx = create_tensor(libs, indices, exec_api)?;
    execute_two_stage(libs, ws, stream, ws_api, exec_api, op.exec, |ws_sz, exec| unsafe {
        (op.get_ws)(
            tx.as_const_ptr(),
            dim,
            keepdim,
            tout.as_mut_ptr(),
            tidx.as_mut_ptr(),
            ws_sz,
            exec,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn min_dim(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    keepdim: bool,
    out: &TensorDesc<'_>,
    indices: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    min_max_dim_op(
        ctx,
        ctx.libs().aclnn.min_dim,
        "aclnnMinDimGetWorkspaceSize",
        "aclnnMinDim",
        x,
        dim,
        keepdim,
        out,
        indices,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn max_dim(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    keepdim: bool,
    out: &TensorDesc<'_>,
    indices: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    min_max_dim_op(
        ctx,
        ctx.libs().aclnn.max_dim,
        "aclnnMaxDimGetWorkspaceSize",
        "aclnnMaxDim",
        x,
        dim,
        keepdim,
        out,
        indices,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn argmin(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    keepdim: bool,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.argmin, "aclnnArgMin")?;
    let tx = create_tensor(libs, x, "aclnnArgMin")?;
    let tout = create_tensor(libs, out, "aclnnArgMin")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnArgMinGetWorkspaceSize",
        "aclnnArgMin",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(tx.as_const_ptr(), dim, keepdim, tout.as_mut_ptr(), ws_sz, exec)
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn s_where(
    ctx: &DeviceContext,
    condition: &TensorDesc<'_>,
    x: &TensorDesc<'_>,
    other: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.s_where, "aclnnSWhere")?;
    let tcond = create_tensor(libs, condition, "aclnnSWhere")?;
    let tx = create_tensor(libs, x, "aclnnSWhere")?;
    let tother = create_tensor(libs, other, "aclnnSWhere")?;
    let tout = create_tensor(libs, out, "aclnnSWhere")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnSWhereGetWorkspaceSize",
        "aclnnSWhere",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tcond.as_const_ptr(),
                tx.as_const_ptr(),
                tother.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn adds(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    other: Scalar,
    alpha: Scalar,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.adds, "aclnnAdds")?;
    let tx = create_tensor(libs, x, "aclnnAdds")?;
    let tother = create_scalar(libs, other)?;
    let talpha = create_scalar(libs, alpha)?;
    let tout = create_tensor(libs, out, "aclnnAdds")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnAddsGetWorkspaceSize",
        "aclnnAdds",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tother.as_const_ptr(),
                talpha.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn pow_tensor_scalar(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    exponent: Scalar,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.pow_tensor_scalar, "aclnnPowTensorScalar")?;
    let tx = create_tensor(libs, x, "aclnnPowTensorScalar")?;
    let texp = create_scalar(libs, exponent)?;
    let tout = create_tensor(libs, out, "aclnnPowTensorScalar")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnPowTensorScalarGetWorkspaceSize",
        "aclnnPowTensorScalar",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                texp.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn elu(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    alpha: Scalar,
    scale: Scalar,
    input_scale: Scalar,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.elu, "aclnnElu")?;
    let tx = create_tensor(libs, x, "aclnnElu")?;
    let talpha = create_scalar(libs, alpha)?;
    let tscale = create_scalar(libs, scale)?;
    let tiscale = create_scalar(libs, input_scale)?;
    let tout = create_tensor(libs, out, "aclnnElu")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnEluGetWorkspaceSize",
        "aclnnElu",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                talpha.as_const_ptr(),
                tscale.as_const_ptr(),
                tiscale.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

pub(crate) fn inplace_fill_scalar(
    ctx: &DeviceContext,
    self_ref: &TensorDesc<'_>,
    value: Scalar,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.inplace_fill_scalar, "aclnnInplaceFillScalar")?;
    let tref = create_tensor(libs, self_ref, "aclnnInplaceFillScalar")?;
    let tval = create_scalar(libs, value)?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnInplaceFillScalarGetWorkspaceSize",
        "aclnnInplaceFillScalar",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(tref.as_mut_ptr(), tval.as_const_ptr(), ws_sz, exec)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn index_dim_op(
    ctx: &DeviceContext,
    pair: Option<AclnnOpPair<abi::AclnnIndexDimWsFn>>,
    ws_api: &'static str,
    exec_api: &'static str,
    x: &TensorDesc<'_>,
    dim: i64,
    index: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(pair, exec_api)?;
    let tx = create_tensor(libs, x, exec_api)?;
    let tidx = create_tensor(libs, index, exec_api)?;
    let tout = create_tensor(libs, out, exec_api)?;
    execute_two_stage(libs, ws, stream, ws_api, exec_api, op.exec, |ws_sz, exec| unsafe {
        (op.get_ws)(
            tx.as_const_ptr(),
            dim,
            tidx.as_const_ptr(),
            tout.as_mut_ptr(),
            ws_sz,
            exec,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn index_select(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    index: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    index_dim_op(
        ctx,
        ctx.libs().aclnn.index_select,
        "aclnnIndexSelectGetWorkspaceSize",
        "aclnnIndexSelect",
        x,
        dim,
        index,
        out,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gather(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    index: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    index_dim_op(
        ctx,
        ctx.libs().aclnn.gather,
        "aclnnGatherGetWorkspaceSize",
        "aclnnGather",
        x,
        dim,
        index,
        out,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inplace_scatter(
    ctx: &DeviceContext,
    self_ref: &TensorDesc<'_>,
    dim: i64,
    index: &TensorDesc<'_>,
    src: &TensorDesc<'_>,
    reduce: i64,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.inplace_scatter, "aclnnInplaceScatter")?;
    let tref = create_tensor(libs, self_ref, "aclnnInplaceScatter")?;
    let tidx = create_tensor(libs, index, "aclnnInplaceScatter")?;
    let tsrc = create_tensor(libs, src, "aclnnInplaceScatter")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnInplaceScatterGetWorkspaceSize",
        "aclnnInplaceScatter",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tref.as_mut_ptr(),
                dim,
                tidx.as_const_ptr(),
                tsrc.as_const_ptr(),
                reduce,
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn scatter(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    index: &TensorDesc<'_>,
    src: &TensorDesc<'_>,
    reduce: i64,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.scatter, "aclnnScatter")?;
    let tx = create_tensor(libs, x, "aclnnScatter")?;
    let tidx = create_tensor(libs, index, "aclnnScatter")?;
    let tsrc = create_tensor(libs, src, "aclnnScatter")?;
    let tout = create_tensor(libs, out, "aclnnScatter")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnScatterGetWorkspaceSize",
        "aclnnScatter",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                dim,
                tidx.as_const_ptr(),
                tsrc.as_const_ptr(),
                reduce,
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn scatter_add(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    index: &TensorDesc<'_>,
    src: &TensorDesc<'_>,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.scatter_add, "aclnnScatterAdd")?;
    let tx = create_tensor(libs, x, "aclnnScatterAdd")?;
    let tidx = create_tensor(libs, index, "aclnnScatterAdd")?;
    let tsrc = create_tensor(libs, src, "aclnnScatterAdd")?;
    let tout = create_tensor(libs, out, "aclnnScatterAdd")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnScatterAddGetWorkspaceSize",
        "aclnnScatterAdd",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                dim,
                tidx.as_const_ptr(),
                tsrc.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn index_add(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    dim: i64,
    index: &TensorDesc<'_>,
    source: &TensorDesc<'_>,
    alpha: Scalar,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.index_add, "aclnnIndexAdd")?;
    let tx = create_tensor(libs, x, "aclnnIndexAdd")?;
    let tidx = create_tensor(libs, index, "aclnnIndexAdd")?;
    let tsrc = create_tensor(libs, source, "aclnnIndexAdd")?;
    let talpha = create_scalar(libs, alpha)?;
    let tout = create_tensor(libs, out, "aclnnIndexAdd")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnIndexAddGetWorkspaceSize",
        "aclnnIndexAdd",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                dim,
                tidx.as_const_ptr(),
                tsrc.as_const_ptr(),
                talpha.as_const_ptr(),
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

fn with_spatial_format<'a>(desc: &'a TensorDesc<'a>) -> TensorDesc<'a> {
    let format_acl = if desc.format_acl == abi::ACL_FORMAT_ND {
        match desc.shape.len() {
            3 => abi::ACL_FORMAT_NCL,
            4 => abi::ACL_FORMAT_NCHW,
            _ => desc.format_acl,
        }
    } else {
        desc.format_acl
    };
    TensorDesc {
        slab: desc.slab,
        byte_offset: desc.byte_offset,
        shape: desc.shape,
        strides: desc.strides,
        dtype_acl: desc.dtype_acl,
        format_acl,
        storage_dims: desc.storage_dims.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn convolution(
    ctx: &DeviceContext,
    input: &TensorDesc<'_>,
    weight: &TensorDesc<'_>,
    bias: Option<&TensorDesc<'_>>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
    output: &TensorDesc<'_>,
    cube_math_type: i8,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.convolution, "aclnnConvolution")?;
    let input_fmt = with_spatial_format(input);
    let weight_fmt = with_spatial_format(weight);
    let output_fmt = with_spatial_format(output);
    let tin = create_tensor(libs, &input_fmt, "aclnnConvolution")?;
    let tw = create_tensor(libs, &weight_fmt, "aclnnConvolution")?;
    let tbias = create_opt_tensor(libs, bias, "aclnnConvolution")?;
    let tstride = create_int_array(libs, stride)?;
    let tpad = create_int_array(libs, padding)?;
    let tdil = create_int_array(libs, dilation)?;
    let topad = create_int_array(libs, output_padding)?;
    let tout = create_tensor(libs, &output_fmt, "aclnnConvolution")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnConvolutionGetWorkspaceSize",
        "aclnnConvolution",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tin.as_const_ptr(),
                tw.as_const_ptr(),
                opt_tensor_ptr(&tbias),
                tstride.as_const_ptr(),
                tpad.as_const_ptr(),
                tdil.as_const_ptr(),
                transposed,
                topad.as_const_ptr(),
                groups,
                tout.as_mut_ptr(),
                cube_math_type,
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn avg_pool2d(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    kernel_size: &[i64],
    strides: &[i64],
    paddings: &[i64],
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: i64,
    cube_math_type: i8,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.avg_pool2d, "aclnnAvgPool2d")?;
    let x_fmt = with_spatial_format(x);
    let out_fmt = with_spatial_format(out);
    let tx = create_tensor(libs, &x_fmt, "aclnnAvgPool2d")?;
    let tk = create_int_array(libs, kernel_size)?;
    let ts = create_int_array(libs, strides)?;
    let tp = create_int_array(libs, paddings)?;
    let tout = create_tensor(libs, &out_fmt, "aclnnAvgPool2d")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnAvgPool2dGetWorkspaceSize",
        "aclnnAvgPool2d",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tk.as_const_ptr(),
                ts.as_const_ptr(),
                tp.as_const_ptr(),
                ceil_mode,
                count_include_pad,
                divisor_override,
                cube_math_type,
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn max_pool2d_with_indices(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    kernel_size: &[i64],
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    ceil_mode: bool,
    out: &TensorDesc<'_>,
    indices: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(
        libs.aclnn.max_pool2d_with_indices,
        "aclnnMaxPool2dWithIndices",
    )?;
    let x_fmt = with_spatial_format(x);
    let out_fmt = with_spatial_format(out);
    let idx_fmt = with_spatial_format(indices);
    let tx = create_tensor(libs, &x_fmt, "aclnnMaxPool2dWithIndices")?;
    let tk = create_int_array(libs, kernel_size)?;
    let ts = create_int_array(libs, stride)?;
    let tp = create_int_array(libs, padding)?;
    let td = create_int_array(libs, dilation)?;
    let tout = create_tensor(libs, &out_fmt, "aclnnMaxPool2dWithIndices")?;
    let tidx = create_tensor(libs, &idx_fmt, "aclnnMaxPool2dWithIndices")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnMaxPool2dWithIndicesGetWorkspaceSize",
        "aclnnMaxPool2dWithIndices",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tk.as_const_ptr(),
                ts.as_const_ptr(),
                tp.as_const_ptr(),
                td.as_const_ptr(),
                ceil_mode,
                tout.as_mut_ptr(),
                tidx.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn upsample_nearest_op(
    ctx: &DeviceContext,
    pair: Option<AclnnOpPair<abi::AclnnUpsampleNearestWsFn>>,
    ws_api: &'static str,
    exec_api: &'static str,
    x: &TensorDesc<'_>,
    output_size: &[i64],
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(pair, exec_api)?;
    let x_fmt = with_spatial_format(x);
    let out_fmt = with_spatial_format(out);
    let tx = create_tensor(libs, &x_fmt, exec_api)?;
    let tosz = create_int_array(libs, output_size)?;
    let tout = create_tensor(libs, &out_fmt, exec_api)?;
    execute_two_stage(libs, ws, stream, ws_api, exec_api, op.exec, |ws_sz, exec| unsafe {
        (op.get_ws)(
            tx.as_const_ptr(),
            tosz.as_const_ptr(),
            tout.as_mut_ptr(),
            ws_sz,
            exec,
        )
    })
}

pub(crate) fn upsample_nearest_1d(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    output_size: &[i64],
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    upsample_nearest_op(
        ctx,
        ctx.libs().aclnn.upsample_nearest_1d,
        "aclnnUpsampleNearest1dGetWorkspaceSize",
        "aclnnUpsampleNearest1d",
        x,
        output_size,
        out,
        ws,
        stream,
    )
}

pub(crate) fn upsample_nearest_2d(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    output_size: &[i64],
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    upsample_nearest_op(
        ctx,
        ctx.libs().aclnn.upsample_nearest_2d,
        "aclnnUpsampleNearest2dGetWorkspaceSize",
        "aclnnUpsampleNearest2d",
        x,
        output_size,
        out,
        ws,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn upsample_bilinear_2d(
    ctx: &DeviceContext,
    x: &TensorDesc<'_>,
    output_size: &[i64],
    align_corners: bool,
    scales_h: f64,
    scales_w: f64,
    out: &TensorDesc<'_>,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.upsample_bilinear_2d, "aclnnUpsampleBilinear2d")?;
    let x_fmt = with_spatial_format(x);
    let out_fmt = with_spatial_format(out);
    let tx = create_tensor(libs, &x_fmt, "aclnnUpsampleBilinear2d")?;
    let tosz = create_int_array(libs, output_size)?;
    let tout = create_tensor(libs, &out_fmt, "aclnnUpsampleBilinear2d")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnUpsampleBilinear2dGetWorkspaceSize",
        "aclnnUpsampleBilinear2d",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(
                tx.as_const_ptr(),
                tosz.as_const_ptr(),
                align_corners,
                scales_h,
                scales_w,
                tout.as_mut_ptr(),
                ws_sz,
                exec,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inplace_uniform(
    ctx: &DeviceContext,
    self_ref: &TensorDesc<'_>,
    from: f64,
    to: f64,
    seed: u64,
    offset: u64,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.inplace_uniform, "aclnnInplaceUniform")?;
    let tref = create_tensor(libs, self_ref, "aclnnInplaceUniform")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnInplaceUniformGetWorkspaceSize",
        "aclnnInplaceUniform",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(tref.as_const_ptr(), from, to, seed, offset, ws_sz, exec)
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inplace_normal(
    ctx: &DeviceContext,
    self_ref: &TensorDesc<'_>,
    mean: f32,
    std: f32,
    seed: i64,
    offset: i64,
    ws: &mut WorkspaceArena,
    stream: &RawStream,
) -> CannResult<()> {
    let libs = ctx.libs();
    let op = require_op(libs.aclnn.inplace_normal, "aclnnInplaceNormal")?;
    let tref = create_tensor(libs, self_ref, "aclnnInplaceNormal")?;
    execute_two_stage(
        libs,
        ws,
        stream,
        "aclnnInplaceNormalGetWorkspaceSize",
        "aclnnInplaceNormal",
        op.exec,
        |ws_sz, exec| unsafe {
            (op.get_ws)(tref.as_const_ptr(), mean, std, seed, offset, ws_sz, exec)
        },
    )
}
