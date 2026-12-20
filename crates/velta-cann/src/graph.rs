//! Safe RAII wrapper over Ascend CANN 9.x `AclGraph` (`aclmdlRI*` stream capture & replay).

use crate::error::CannResult;
use crate::ffi::abi;
use crate::ffi::handles::RawGraph;
use crate::runtime::{CannRuntime, Stream};

/// Stream capture mode verified against CANN 9.2.1 `aclmdlRICaptureMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum CaptureMode {
    Global = abi::ACL_MODEL_RI_CAPTURE_MODE_GLOBAL,
    ThreadLocal = abi::ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL,
    Relaxed = abi::ACL_MODEL_RI_CAPTURE_MODE_RELAXED,
}

impl CaptureMode {
    /// Converts to the verified CANN 9.2.1 `aclmdlRICaptureMode` integer enum value.
    pub fn to_acl(self) -> i32 {
        self as i32
    }
}

/// Captured Ascend NPU execution graph (`aclmdlRI`) automatically destroyed on [`Drop`].
///
/// Pre-warm `WorkspaceArena` before calling [`AclGraph::capture`] so zero dynamic `aclrtMalloc`
/// occurs during graph capture.
#[derive(Debug)]
pub struct AclGraph {
    raw: RawGraph,
}

impl AclGraph {
    /// Captures all NPU tasks enqueued on `stream` during `f()` into a replayable `AclGraph`.
    ///
    /// If `f()` returns an error or panics, the stream capture is automatically aborted and any
    /// partial `aclmdlRI` handle is destroyed before propagating the failure.
    pub fn capture<F: FnOnce() -> CannResult<()>>(
        rt: &CannRuntime,
        stream: &Stream,
        mode: CaptureMode,
        f: F,
    ) -> CannResult<Self> {
        let guard = rt.ctx().capture_begin(stream.raw(), mode.to_acl())?;
        f()?;
        let raw = guard.finish()?;
        Ok(Self { raw })
    }

    /// Asynchronously replays the captured graph onto `stream`.
    pub fn execute_async(&self, stream: &Stream) -> CannResult<()> {
        self.raw.execute_async(stream.raw())
    }

    /// Synchronously executes the captured graph with the given timeout in milliseconds.
    pub fn execute_sync(&self, timeout_ms: i32) -> CannResult<()> {
        self.raw.execute_sync(timeout_ms)
    }
}
