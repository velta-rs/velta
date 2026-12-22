//! Safe `pub(crate)` RAII wrappers over raw CANN runtime, memory, stream, event, and AclGraph handles.

use std::ffi::{c_void, CStr};
use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{CannError, CannResult};
use crate::ffi::abi;
use crate::ffi::loader::{CannLibraries, GraphFns};
use crate::runtime::{LoadedLibraries, SymbolReport};

pub(crate) fn recent_err_msg(libs: &CannLibraries) -> Option<String> {
    let func = libs.runtime.acl_get_recent_err_msg?;
    // SAFETY: `aclGetRecentErrMsg` returns either NULL or a NUL-terminated C string.
    let ptr = unsafe { func() };
    if ptr.is_null() {
        return None;
    }
    let raw = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    let joined = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .join(" | ");
    if joined.is_empty() {
        return None;
    }
    const MAX_LEN: usize = 512;
    let truncated = if joined.chars().count() > MAX_LEN {
        let mut s: String = joined.chars().take(MAX_LEN - 3).collect();
        s.push_str("...");
        s
    } else {
        joined
    };
    Some(truncated)
}

pub(crate) fn check_status(api: &'static str, code: i32) -> CannResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(CannError::AclStatus {
            api,
            code,
            detail: None,
        })
    }
}

pub(crate) fn check_status_with_libs(
    libs: &CannLibraries,
    api: &'static str,
    code: i32,
) -> CannResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(CannError::AclStatus {
            api,
            code,
            detail: recent_err_msg(libs),
        })
    }
}

struct AclProcessState {
    libs: Option<Arc<CannLibraries>>,
    acl_initialized: bool,
    #[allow(dead_code)]
    owned_acl_init: bool,
}

/// Process-wide CANN library and `aclInit` state.
///
/// CANN cannot be reliably re-initialized after `aclFinalize()` in the same OS process, so
/// `CannLibraries` and `aclInit` are initialized at most once per process and kept alive until
/// process exit, while per-context `aclrtSetDevice` / `aclrtResetDevice` pairs remain exact.
static ACL_PROCESS_LOCK: Mutex<AclProcessState> = Mutex::new(AclProcessState {
    libs: None,
    acl_initialized: false,
    owned_acl_init: false,
});

/// Per-runtime Ascend device context owner.
///
/// Every device allocation, stream, event, and graph holds an `Arc<DeviceContext>`, guaranteeing
/// all resources are destroyed BEFORE `aclrtResetDevice`.
pub(crate) struct DeviceContext {
    device_id: i32,
    set_device_count: AtomicUsize,
    libs: Arc<CannLibraries>,
}

impl fmt::Debug for DeviceContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceContext")
            .field("device_id", &self.device_id)
            .finish()
    }
}

impl DeviceContext {
    pub(crate) fn init(device_id: i32) -> CannResult<Arc<Self>> {
        if device_id < 0 {
            return Err(CannError::InvalidArgument(format!(
                "device_id must be non-negative, got {device_id}"
            )));
        }

        // Serialize `ASCEND_COREDUMP_SIGNAL` env guard, `dlopen`, and one-time `aclInit`.
        let mut state = ACL_PROCESS_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let libs = match &state.libs {
            Some(existing) => Arc::clone(existing),
            None => {
                let loaded = CannLibraries::load()?;
                state.libs = Some(Arc::clone(&loaded));
                loaded
            }
        };

        if !state.acl_initialized {
            // SAFETY: `aclInit(NULL)` uses default configuration as verified on CANN 9.2.1.
            let ret = unsafe { (libs.runtime.acl_init)(ptr::null()) };
            if ret == 0 {
                state.acl_initialized = true;
                state.owned_acl_init = true;
            } else if ret == abi::ACL_ERROR_REPEAT_INITIALIZE {
                state.acl_initialized = true;
                state.owned_acl_init = false;
            } else {
                return Err(CannError::AclStatus {
                    api: "aclInit",
                    code: ret,
                    detail: recent_err_msg(&libs),
                });
            }
        }

        // SAFETY: `aclInit` succeeded and `device_id >= 0`.
        let set_ret = unsafe { (libs.runtime.aclrt_set_device)(device_id) };
        if set_ret != 0 {
            return Err(CannError::AclStatus {
                api: "aclrtSetDevice",
                code: set_ret,
                detail: recent_err_msg(&libs),
            });
        }
        drop(state);

        Ok(Arc::new(Self {
            device_id,
            set_device_count: AtomicUsize::new(1),
            libs,
        }))
    }

    pub(crate) fn device_id(&self) -> i32 {
        self.device_id
    }

    pub(crate) fn libs(&self) -> &Arc<CannLibraries> {
        &self.libs
    }

    pub(crate) fn bind_current_thread(&self) -> CannResult<()> {
        // SAFETY: `self.device_id` is a valid active device owned by this context.
        let ret = unsafe { (self.libs.runtime.aclrt_set_device)(self.device_id) };
        check_status("aclrtSetDevice", ret)?;
        self.set_device_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn device_count(&self) -> CannResult<u32> {
        let mut count = 0u32;
        // SAFETY: `count` is a valid out pointer.
        let ret = unsafe { (self.libs.runtime.aclrt_get_device_count)(&mut count) };
        check_status("aclrtGetDeviceCount", ret)?;
        Ok(count)
    }

    pub(crate) fn mem_info(&self) -> CannResult<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: Querying HBM (`ACL_HBM_MEM = 1`) into valid stack out pointers.
        let ret = unsafe {
            (self.libs.runtime.aclrt_get_mem_info)(abi::ACL_HBM_MEM, &mut free, &mut total)
        };
        check_status("aclrtGetMemInfo", ret)?;
        Ok((free, total))
    }

    pub(crate) fn probe_symbols(&self) -> SymbolReport {
        self.libs.probe_symbols()
    }

    pub(crate) fn loaded_libraries(&self) -> LoadedLibraries {
        self.libs.loaded_libraries.clone()
    }

    pub(crate) fn soc_name(&self) -> Option<String> {
        let func = self.libs.runtime.aclrt_get_soc_name?;
        // SAFETY: `aclrtGetSocName()` takes no parameters and returns a static NUL-terminated
        // C string owned by `libascendcl.so`, or null if unavailable.
        let ptr = unsafe { func() };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` is a non-null NUL-terminated static C string from AscendCL.
        let name = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .trim()
            .to_string();
        (!name.is_empty()).then_some(name)
    }

    pub(crate) fn create_stream(self: &Arc<Self>) -> CannResult<RawStream> {
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer; `ctx` keeps CANN device active.
        let ret = unsafe { (self.libs.runtime.aclrt_create_stream)(&mut raw) };
        check_status("aclrtCreateStream", ret)?;
        if raw.is_null() {
            return Err(CannError::NullHandle {
                api: "aclrtCreateStream",
            });
        }
        Ok(RawStream {
            raw,
            capturing: AtomicBool::new(false),
            ctx: Arc::clone(self),
        })
    }

    pub(crate) fn create_event(self: &Arc<Self>) -> CannResult<RawEvent> {
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer; `ctx` keeps CANN device active.
        let ret = unsafe { (self.libs.runtime.aclrt_create_event)(&mut raw) };
        check_status("aclrtCreateEvent", ret)?;
        if raw.is_null() {
            return Err(CannError::NullHandle {
                api: "aclrtCreateEvent",
            });
        }
        Ok(RawEvent {
            raw,
            ctx: Arc::clone(self),
        })
    }

    pub(crate) fn alloc_device_slab(
        self: &Arc<Self>,
        bytes: usize,
    ) -> CannResult<Arc<RawDeviceSlab>> {
        if bytes > isize::MAX as usize {
            return Err(CannError::InvalidArgument(format!(
                "device allocation size {bytes} exceeds isize::MAX"
            )));
        }
        if bytes == 0 {
            return Ok(Arc::new(RawDeviceSlab {
                kind: SlabKind::Device {
                    _ctx: Arc::clone(self),
                    ptr: ptr::null_mut(),
                    len: 0,
                },
            }));
        }

        let mut ptr = ptr::null_mut();
        // SAFETY: `0 < bytes <= isize::MAX`, `ACL_MEM_MALLOC_HUGE_FIRST = 0`.
        let ret = unsafe {
            (self.libs.runtime.aclrt_malloc)(&mut ptr, bytes, abi::ACL_MEM_MALLOC_HUGE_FIRST)
        };
        check_status("aclrtMalloc", ret)?;
        if ptr.is_null() {
            return Err(CannError::NullHandle { api: "aclrtMalloc" });
        }

        Ok(Arc::new(RawDeviceSlab {
            kind: SlabKind::Device {
                _ctx: Arc::clone(self),
                ptr,
                len: bytes,
            },
        }))
    }

    pub(crate) fn alloc_host_pinned(self: &Arc<Self>, bytes: usize) -> CannResult<RawHostPinned> {
        if bytes > isize::MAX as usize {
            return Err(CannError::InvalidArgument(format!(
                "pinned host allocation size {bytes} exceeds isize::MAX"
            )));
        }
        if bytes == 0 {
            return Ok(RawHostPinned {
                ptr: NonNull::dangling(),
                len: 0,
                allocated: false,
                ctx: Arc::clone(self),
            });
        }

        let mut raw = ptr::null_mut();
        // SAFETY: `0 < bytes <= isize::MAX`; `raw` receives pinned host memory owned by `RawHostPinned`.
        let ret = unsafe { (self.libs.runtime.aclrt_malloc_host)(&mut raw, bytes) };
        check_status("aclrtMallocHost", ret)?;
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or(CannError::NullHandle {
            api: "aclrtMallocHost",
        })?;
        // SAFETY: `ptr` is uniquely owned, valid for `bytes` writable bytes (`<= isize::MAX`).
        // Zero-initializing ensures `as_slice()` never observes uninitialized bytes (UB in Rust).
        unsafe { ptr::write_bytes(ptr.as_ptr(), 0, bytes) };
        Ok(RawHostPinned {
            ptr,
            len: bytes,
            allocated: true,
            ctx: Arc::clone(self),
        })
    }

    pub(crate) fn h2d(
        &self,
        dst: &RawDeviceSlab,
        dst_offset: usize,
        dst_max: usize,
        src: &[u8],
    ) -> CannResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        let dst_ptr = dst.device_ptr_at(dst_offset, "aclrtMemcpy")?;
        // SAFETY: Bounds validated by caller (`src.len() <= dst_max` within slab); synchronous H2D.
        let ret = unsafe {
            (self.libs.runtime.aclrt_memcpy)(
                dst_ptr,
                dst_max,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                abi::ACL_MEMCPY_HOST_TO_DEVICE,
            )
        };
        check_status("aclrtMemcpy", ret)
    }

    pub(crate) fn d2h(
        &self,
        dst: &mut [u8],
        src: &RawDeviceSlab,
        src_offset: usize,
    ) -> CannResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let src_ptr = src.device_ptr_at(src_offset, "aclrtMemcpy")?;
        // SAFETY: Bounds validated by caller (`dst.len()` within `src` slab); synchronous D2H.
        let ret = unsafe {
            (self.libs.runtime.aclrt_memcpy)(
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                src_ptr.cast_const(),
                dst.len(),
                abi::ACL_MEMCPY_DEVICE_TO_HOST,
            )
        };
        check_status("aclrtMemcpy", ret)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn h2d_pinned_at_async(
        &self,
        dst: &RawDeviceSlab,
        dst_offset: usize,
        dst_max: usize,
        src: &RawHostPinned,
        src_offset: usize,
        byte_len: usize,
        stream: &RawStream,
    ) -> CannResult<()> {
        if byte_len == 0 {
            return Ok(());
        }
        let dst_ptr = dst.device_ptr_at(dst_offset, "aclrtMemcpyAsync")?;
        let src_ptr = src.ptr_at(src_offset, byte_len)?;
        // SAFETY: Both `dst_ptr` and `src_ptr` are validated within bounds and same context;
        // `src` is page-locked host memory transferred asynchronously onto `stream`.
        let ret = unsafe {
            (self.libs.runtime.aclrt_memcpy_async)(
                dst_ptr,
                dst_max,
                src_ptr,
                byte_len,
                abi::ACL_MEMCPY_HOST_TO_DEVICE,
                stream.as_raw(),
            )
        };
        check_status("aclrtMemcpyAsync", ret)
    }

    pub(crate) fn d2h_pinned_async(
        &self,
        dst: &mut RawHostPinned,
        src: &RawDeviceSlab,
        src_offset: usize,
        byte_len: usize,
        stream: &RawStream,
    ) -> CannResult<()> {
        if byte_len == 0 {
            return Ok(());
        }
        let dst_max = dst.len();
        let dst_ptr = dst.mut_ptr_at(0, byte_len)?;
        let src_ptr = src.device_ptr_at(src_offset, "aclrtMemcpyAsync")?;
        // SAFETY: Both `dst_ptr` (page-locked host memory) and `src_ptr` (device HBM) are
        // validated within bounds and belong to this context; async D2H queued on `stream`.
        let ret = unsafe {
            (self.libs.runtime.aclrt_memcpy_async)(
                dst_ptr,
                dst_max,
                src_ptr.cast_const(),
                byte_len,
                abi::ACL_MEMCPY_DEVICE_TO_HOST,
                stream.as_raw(),
            )
        };
        check_status("aclrtMemcpyAsync", ret)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn d2d_async(
        &self,
        dst: &RawDeviceSlab,
        dst_offset: usize,
        dst_max: usize,
        src: &RawDeviceSlab,
        src_offset: usize,
        count: usize,
        stream: &RawStream,
    ) -> CannResult<()> {
        if count == 0 {
            return Ok(());
        }
        let dst_ptr = dst.device_ptr_at(dst_offset, "aclrtMemcpyAsync")?;
        let src_ptr = src.device_ptr_at(src_offset, "aclrtMemcpyAsync")?;
        // SAFETY: Both pointers are valid device addresses within validated bounds on `stream`.
        let ret = unsafe {
            (self.libs.runtime.aclrt_memcpy_async)(
                dst_ptr,
                dst_max,
                src_ptr.cast_const(),
                count,
                abi::ACL_MEMCPY_DEVICE_TO_DEVICE,
                stream.as_raw(),
            )
        };
        check_status("aclrtMemcpyAsync", ret)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn d2d_2d_async(
        &self,
        dst: &RawDeviceSlab,
        dst_offset: usize,
        dst_pitch: usize,
        src: &RawDeviceSlab,
        src_offset: usize,
        src_pitch: usize,
        width: usize,
        height: usize,
        stream: &RawStream,
    ) -> CannResult<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let f = self
            .libs
            .runtime
            .aclrt_memcpy_2d_async
            .ok_or(CannError::MissingSymbol {
                lib: "libascendcl.so",
                symbol: "aclrtMemcpy2dAsync",
            })?;
        let dst_ptr = dst.device_ptr_at(dst_offset, "aclrtMemcpy2dAsync")?;
        let src_ptr = src.device_ptr_at(src_offset, "aclrtMemcpy2dAsync")?;
        // SAFETY: Both buffers, pitches, width, and height are bounds-validated by caller.
        let ret = unsafe {
            f(
                dst_ptr,
                dst_pitch,
                src_ptr.cast_const(),
                src_pitch,
                width,
                height,
                abi::ACL_MEMCPY_DEVICE_TO_DEVICE,
                stream.as_raw(),
            )
        };
        check_status("aclrtMemcpy2dAsync", ret)
    }

    pub(crate) fn memset_zero_async(
        &self,
        dst: &RawDeviceSlab,
        dst_offset: usize,
        count: usize,
        stream: &RawStream,
    ) -> CannResult<()> {
        if count == 0 {
            return Ok(());
        }
        let dst_ptr = dst.device_ptr_at(dst_offset, "aclrtMemsetAsync")?;
        // SAFETY: `dst_ptr..dst_ptr+count` is validated within `dst` slab.
        let ret = unsafe {
            (self.libs.runtime.aclrt_memset_async)(dst_ptr, count, 0, count, stream.as_raw())
        };
        check_status("aclrtMemsetAsync", ret)
    }

    fn require_graph_fns(&self, symbol: &'static str) -> CannResult<GraphFns> {
        self.libs.graph.ok_or(CannError::MissingSymbol {
            lib: "libascendcl.so",
            symbol,
        })
    }

    pub(crate) fn capture_begin<'a>(
        self: &Arc<Self>,
        stream: &'a RawStream,
        mode: i32,
    ) -> CannResult<RawCaptureGuard<'a>> {
        let fns = self.require_graph_fns("aclmdlRICaptureBegin")?;
        // SAFETY: Valid stream and verified `aclmdlRICaptureMode` enum value.
        let ret = unsafe { (fns.capture_begin)(stream.as_raw(), mode) };
        check_status("aclmdlRICaptureBegin", ret)?;
        stream.set_capturing(true);
        Ok(RawCaptureGuard {
            ctx: Arc::clone(self),
            stream,
            fns,
            active: true,
        })
    }
}

impl Drop for DeviceContext {
    fn drop(&mut self) {
        let count = self.set_device_count.swap(0, Ordering::AcqRel);
        for _ in 0..count {
            // SAFETY: All child handles holding `Arc<DeviceContext>` have already dropped;
            // each `aclrtSetDevice` call is paired with a matching `aclrtResetDevice`.
            let _ = unsafe { (self.libs.runtime.aclrt_reset_device)(self.device_id) };
        }
    }
}

enum SlabKind {
    Device {
        _ctx: Arc<DeviceContext>,
        ptr: *mut c_void,
        len: usize,
    },
    Mock {
        len: usize,
    },
}

/// Owned HBM allocation (or host-only mock slab for unit testing without NPU hardware).
pub(crate) struct RawDeviceSlab {
    kind: SlabKind,
}

impl fmt::Debug for RawDeviceSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            SlabKind::Device { ptr, len, .. } => f
                .debug_struct("RawDeviceSlab::Device")
                .field("ptr", ptr)
                .field("len", len)
                .finish(),
            SlabKind::Mock { len } => f
                .debug_struct("RawDeviceSlab::Mock")
                .field("len", len)
                .finish(),
        }
    }
}

// SAFETY: Device memory pointers are immutable handles shared via `Arc` and freed once on Drop.
unsafe impl Send for RawDeviceSlab {}
unsafe impl Sync for RawDeviceSlab {}

impl RawDeviceSlab {
    pub(crate) fn mock(len: usize) -> Arc<Self> {
        Arc::new(Self {
            kind: SlabKind::Mock { len },
        })
    }

    pub(crate) fn same_context(&self, ctx: &Arc<DeviceContext>) -> bool {
        match &self.kind {
            SlabKind::Device { _ctx, .. } => Arc::ptr_eq(_ctx, ctx),
            SlabKind::Mock { .. } => false,
        }
    }

    pub(crate) fn device_ptr_at(
        &self,
        byte_offset: usize,
        api: &'static str,
    ) -> CannResult<*mut c_void> {
        match &self.kind {
            SlabKind::Mock { .. } => Err(CannError::MockBufferUnsupported { api }),
            SlabKind::Device { ptr, len, .. } => {
                if byte_offset > *len {
                    return Err(CannError::OutOfBounds {
                        offset: byte_offset,
                        len: 0,
                        capacity: *len,
                    });
                }
                if *len == 0 || ptr.is_null() {
                    return Ok(ptr::null_mut());
                }
                // Use `wrapping_add` rather than `add` (GEP inbounds) because NPU HBM virtual
                // addresses live outside Rust's host object address space.
                Ok(ptr.cast::<u8>().wrapping_add(byte_offset).cast::<c_void>())
            }
        }
    }
}

impl Drop for RawDeviceSlab {
    fn drop(&mut self) {
        if let SlabKind::Device { _ctx, ptr, len } = &mut self.kind {
            if !ptr.is_null() && *len > 0 {
                // SAFETY: `ptr` was allocated via `aclrtMalloc` and is freed exactly once here.
                let _ = unsafe { (_ctx.libs.runtime.aclrt_free)(*ptr) };
                *ptr = ptr::null_mut();
            }
        }
    }
}

/// Owned host pinned memory buffer allocated via `aclrtMallocHost` and freed via `aclrtFreeHost`.
pub(crate) struct RawHostPinned {
    ptr: NonNull<u8>,
    len: usize,
    allocated: bool,
    ctx: Arc<DeviceContext>,
}

impl fmt::Debug for RawHostPinned {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawHostPinned")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .finish()
    }
}

// SAFETY: Unique ownership of zero-initialized host pinned memory; `&mut self` prevents aliasing.
unsafe impl Send for RawHostPinned {}
unsafe impl Sync for RawHostPinned {}

impl RawHostPinned {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn same_context(&self, ctx: &Arc<DeviceContext>) -> bool {
        Arc::ptr_eq(&self.ctx, ctx)
    }

    pub(crate) fn ptr_at(&self, byte_offset: usize, byte_len: usize) -> CannResult<*const c_void> {
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or(CannError::OutOfBounds {
                offset: byte_offset,
                len: byte_len,
                capacity: self.len,
            })?;
        if end > self.len {
            return Err(CannError::OutOfBounds {
                offset: byte_offset,
                len: byte_len,
                capacity: self.len,
            });
        }
        Ok(self
            .ptr
            .as_ptr()
            .wrapping_add(byte_offset)
            .cast::<c_void>()
            .cast_const())
    }

    pub(crate) fn mut_ptr_at(
        &mut self,
        byte_offset: usize,
        byte_len: usize,
    ) -> CannResult<*mut c_void> {
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or(CannError::OutOfBounds {
                offset: byte_offset,
                len: byte_len,
                capacity: self.len,
            })?;
        if end > self.len {
            return Err(CannError::OutOfBounds {
                offset: byte_offset,
                len: byte_len,
                capacity: self.len,
            });
        }
        Ok(self.ptr.as_ptr().wrapping_add(byte_offset).cast::<c_void>())
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is non-null, initialized, and valid for `self.len <= isize::MAX` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Exclusive `&mut self` guarantees no aliasing; valid & initialized for `self.len`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for RawHostPinned {
    fn drop(&mut self) {
        if self.allocated {
            // SAFETY: Allocated via `aclrtMallocHost`; freed exactly once while `self.ctx` is alive.
            let _ = unsafe {
                (self.ctx.libs.runtime.aclrt_free_host)(self.ptr.as_ptr().cast::<c_void>())
            };
            self.allocated = false;
        }
    }
}

/// Owned Ascend execution stream (`aclrtStream`).
pub(crate) struct RawStream {
    raw: *mut c_void,
    capturing: AtomicBool,
    ctx: Arc<DeviceContext>,
}

impl fmt::Debug for RawStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawStream")
            .field("raw", &self.raw)
            .field("capturing", &self.capturing.load(Ordering::Relaxed))
            .finish()
    }
}

// SAFETY: `aclrtStream` handles are thread-safe opaque handles in CANN runtime.
unsafe impl Send for RawStream {}
unsafe impl Sync for RawStream {}

impl RawStream {
    pub(crate) fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    pub(crate) fn same_context(&self, ctx: &Arc<DeviceContext>) -> bool {
        Arc::ptr_eq(&self.ctx, ctx)
    }

    pub(crate) fn is_capturing(&self) -> bool {
        self.capturing.load(Ordering::Acquire)
    }

    fn set_capturing(&self, active: bool) {
        self.capturing.store(active, Ordering::Release);
    }

    pub(crate) fn synchronize(&self) -> CannResult<()> {
        // SAFETY: `self.raw` is a live `aclrtStream` handle.
        let ret = unsafe { (self.ctx.libs.runtime.aclrt_synchronize_stream)(self.raw) };
        check_status("aclrtSynchronizeStream", ret)
    }

    pub(crate) fn wait_event(&self, ev: &RawEvent) -> CannResult<()> {
        // SAFETY: Both handles are live CANN objects.
        let ret = unsafe { (self.ctx.libs.runtime.aclrt_stream_wait_event)(self.raw, ev.raw) };
        check_status("aclrtStreamWaitEvent", ret)
    }
}

impl Drop for RawStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Freed exactly once while `self.ctx` keeps CANN device active.
            let _ = unsafe { (self.ctx.libs.runtime.aclrt_destroy_stream)(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Owned Ascend synchronization/timing event (`aclrtEvent`).
pub(crate) struct RawEvent {
    raw: *mut c_void,
    ctx: Arc<DeviceContext>,
}

impl fmt::Debug for RawEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawEvent").field("raw", &self.raw).finish()
    }
}

// SAFETY: `aclrtEvent` handles are opaque runtime handles safe to send/share across threads.
unsafe impl Send for RawEvent {}
unsafe impl Sync for RawEvent {}

impl RawEvent {
    pub(crate) fn record(&self, stream: &RawStream) -> CannResult<()> {
        // SAFETY: Both event and stream are live handles.
        let ret = unsafe { (self.ctx.libs.runtime.aclrt_record_event)(self.raw, stream.as_raw()) };
        check_status("aclrtRecordEvent", ret)
    }

    pub(crate) fn synchronize(&self) -> CannResult<()> {
        // SAFETY: `self.raw` is a live event handle.
        let ret = unsafe { (self.ctx.libs.runtime.aclrt_synchronize_event)(self.raw) };
        check_status("aclrtSynchronizeEvent", ret)
    }

    pub(crate) fn elapsed_ms(&self, end: &RawEvent) -> CannResult<f32> {
        let mut ms = 0.0f32;
        // SAFETY: Both events are live handles; `ms` is a valid out pointer.
        let ret = unsafe {
            (self.ctx.libs.runtime.aclrt_event_elapsed_time)(&mut ms, self.raw, end.raw)
        };
        check_status("aclrtEventElapsedTime", ret)?;
        Ok(ms)
    }
}

impl Drop for RawEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Destroyed once while `self.ctx` keeps CANN device active.
            let _ = unsafe { (self.ctx.libs.runtime.aclrt_destroy_event)(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// RAII guard ensuring an active stream capture always exits cleanly on error or panic.
pub(crate) struct RawCaptureGuard<'a> {
    ctx: Arc<DeviceContext>,
    stream: &'a RawStream,
    fns: GraphFns,
    active: bool,
}

impl RawCaptureGuard<'_> {
    pub(crate) fn finish(mut self) -> CannResult<RawGraph> {
        self.active = false;
        self.stream.set_capturing(false);
        let mut model_ri = ptr::null_mut();
        // SAFETY: Capture was started on `self.stream`; ending it produces an owned `aclmdlRI`.
        let ret = unsafe { (self.fns.capture_end)(self.stream.as_raw(), &mut model_ri) };
        if ret != 0 {
            if !model_ri.is_null() {
                // SAFETY: Destroy any partial `aclmdlRI` written on error before returning `Err`.
                let _ = unsafe { (self.fns.destroy)(model_ri) };
            }
            return Err(CannError::AclStatus {
                api: "aclmdlRICaptureEnd",
                code: ret,
                detail: recent_err_msg(&self.ctx.libs),
            });
        }
        if model_ri.is_null() {
            return Err(CannError::NullHandle {
                api: "aclmdlRICaptureEnd",
            });
        }
        Ok(RawGraph {
            raw: model_ri,
            fns: self.fns,
            exec_lock: Mutex::new(()),
            _ctx: Arc::clone(&self.ctx),
        })
    }
}

impl Drop for RawCaptureGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.stream.set_capturing(false);
            let mut model_ri = ptr::null_mut();
            // SAFETY: Aborting capture on error/panic; destroy any partial `aclmdlRI` returned.
            let _ = unsafe { (self.fns.capture_end)(self.stream.as_raw(), &mut model_ri) };
            if !model_ri.is_null() {
                let _ = unsafe { (self.fns.destroy)(model_ri) };
            }
            self.active = false;
        }
    }
}

/// Owned captured Ascend `aclmdlRI` graph handle.
pub(crate) struct RawGraph {
    raw: *mut c_void,
    fns: GraphFns,
    exec_lock: Mutex<()>,
    _ctx: Arc<DeviceContext>,
}

impl fmt::Debug for RawGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawGraph").field("raw", &self.raw).finish()
    }
}

// SAFETY: `aclmdlRI` handle is owned by `RawGraph` and concurrent replay is serialized via `exec_lock`.
unsafe impl Send for RawGraph {}
unsafe impl Sync for RawGraph {}

impl RawGraph {
    pub(crate) fn execute_async(&self, stream: &RawStream) -> CannResult<()> {
        let _guard = self
            .exec_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: Both graph and stream handles are live; `exec_lock` serializes concurrent replay.
        let ret = unsafe { (self.fns.execute_async)(self.raw, stream.as_raw()) };
        check_status("aclmdlRIExecuteAsync", ret)
    }

    pub(crate) fn execute_sync(&self, timeout_ms: i32) -> CannResult<()> {
        let _guard = self
            .exec_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: `self.raw` is a live `aclmdlRI` handle; `exec_lock` serializes concurrent replay.
        let ret = unsafe { (self.fns.execute)(self.raw, timeout_ms) };
        check_status("aclmdlRIExecute", ret)
    }
}

impl Drop for RawGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Destroyed once via `aclmdlRIDestroy` while `_ctx` keeps CANN device active.
            let _ = unsafe { (self.fns.destroy)(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}
