//! Burn backend crate for Huawei Ascend CANN 9.x powered by [`velta_cann`] via runtime `dlopen`.
//!
//! This crate compiles without the Ascend CANN SDK installed and keeps all code strictly safe
//! under `#![forbid(unsafe_code)]`. All low-level FFI stays isolated inside `velta-cann`'s private
//! module.
//!
//! # Key semantics
//! - Single-stream execution per device serialized by a `Mutex<WorkspaceArena>` (default 16 MiB).
//! - Temporary `DeviceBuffer` handles are tracked in an `inflight` queue and dropped only after
//!   `stream.synchronize()` completes, preventing premature `aclrtFree` (Ascend error `507035`).
//! - `ActivationOps::gelu` keeps Burn's exact `erf`-based default implementation because
//!   `aclnnGelu` on Ascend 910B4 uses `tanh` approximation.
//! - `FloatTensorOps::float_round` calls `aclnnRound` directly (verified round-half-to-even).

#![forbid(unsafe_code)]

mod device;
mod ops_bool;
mod ops_float;
mod ops_helpers;
mod ops_host;
mod ops_int;
mod ops_module;
mod tensor;

pub use device::{
    CannContext, CannDevice, RngState, CANN_DEVICE_TYPE_ID, DEFAULT_WORKSPACE_BYTES,
};
pub use tensor::{CannQTensor, CannTensor};
pub use velta_cann;

/// Burn backend backed by Huawei Ascend NPU via `velta-cann`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CannBackend;

#[cfg(test)]
mod tests;
