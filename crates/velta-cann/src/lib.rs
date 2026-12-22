//! Safe Rust runtime, dual-arena allocator, verified ACLNN operator bindings, and `AclGraph`
//! wrapper for Huawei Ascend CANN 9.2.1 via runtime `dlopen`.
//!
//! All `unsafe` FFI code is strictly isolated inside the private `ffi` module; every public
//! module (`error`, `runtime`, `arena`, `aclnn`, `graph`) compiles under `#[forbid(unsafe_code)]`.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod ffi;

#[forbid(unsafe_code)]
pub mod aclnn;
#[forbid(unsafe_code)]
pub mod arena;
#[forbid(unsafe_code)]
pub mod error;
#[forbid(unsafe_code)]
pub mod graph;
#[forbid(unsafe_code)]
pub mod runtime;

pub use aclnn::{AclnnOps, TensorView};
pub use arena::{WeightArena, WorkspaceArena};
pub use error::{CannError, CannResult};
pub use graph::{AclGraph, CaptureMode};
pub use runtime::{
    classify_soc_family, create_mock_buffer_for_test, CannRuntime, DType, DeviceBuffer, Event,
    Format, HardwareProfile, HostPinnedBuf, LoadedLibraries, MemInfo, Scalar, SocFamily, Stream,
    SymbolReport,
};

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests;
