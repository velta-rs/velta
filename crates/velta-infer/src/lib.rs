#![forbid(unsafe_code)]

//! `velta-infer`: Pure-Rust, zero-unsafe, single-binary multi-architecture LLM inference engine
//! for Huawei Ascend NPUs (CANN 9.2.1+) and deterministic CPU reference execution.
//!
//! Strictly organized into 5 internal layers plus serving:
//! - `core`: Tensor metadata, `OpBackend` abstraction, `CpuMockBackend`, `CannBackend`
//! - `weights`: Zero-unsafe streaming Safetensors, sensitive-layer AWQ/GPTQ/W4A16 quantization & atomic cache
//! - `state`: Polymorphic `KvCache` + `RecurrentState` (`ModelState`)
//! - `primitives`: Composable `RmsNorm`, `RopeTable`, `GqaAttention`, `GatedDeltaNet`, `SwiGluMlp`, `SparseMoe`, `DepthSchedule`
//! - `archs`: Unified `ModelConfig`, `Qwen3Model`, hybrid `Qwen35Model`, `LoadedModel`
//! - `serve`: Pure-Rust ByteLevel BPE tokenizer, sampler, OpenAI HTTP/SSE server, CLI

pub mod archs;
pub mod core;
pub mod error;
pub mod golden;
pub mod primitives;
pub mod serve;
pub mod state;
pub mod vision;
pub mod weights;

pub use error::{InferError, InferResult};
