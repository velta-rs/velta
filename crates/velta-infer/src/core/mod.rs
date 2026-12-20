pub mod backend;
pub mod cann_backend;
pub mod cpu_mock;
pub mod offload;
pub mod tensor;

pub use backend::{BackendTensor, CapturedGraph, LinearWeight, OpBackend};
pub use cann_backend::CannBackend;
pub use cpu_mock::CpuMockBackend;
pub use offload::{
    align_up_256, OffloadStats, OffloadTelemetry, PackedExpertDesc, PackedLinearDesc,
    PackedTensorSlice, PinnedBuffer, PinnedExpertWeights, StagedExpertWeights,
};
pub use tensor::{
    cosine_similarity, max_abs_err, mean_abs_err, topk_indices, DType, DeviceLocation, HostTensor,
    Layout, TensorMeta,
};
