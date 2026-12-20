//! Isolated `unsafe` FFI boundary for Huawei Ascend CANN 9.2.1.
//!
//! This module (and its private submodules) is the ONLY place in the entire workspace permitted to
//! contain `unsafe` code. Every other module in `velta-cann` is compiled under `#[forbid(unsafe_code)]`.

pub(crate) mod abi;
pub(crate) mod aclnn;
pub(crate) mod handles;
pub(crate) mod loader;
