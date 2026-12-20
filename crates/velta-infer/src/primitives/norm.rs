use crate::core::backend::{BackendTensor, OpBackend};
use crate::core::tensor::HostTensor;
use crate::error::InferResult;

/// RMSNorm primitive (`y = x / sqrt(mean(x^2) + eps) * weight`).
///
/// For architectures like Qwen3.5 / Gemma whose `RMSNorm` defines `scale = 1 + weight`,
/// pass `add_one_offset = true` at load time so the `+1.0` shift is folded into the
/// uploaded weight tensor with zero runtime overhead.
#[derive(Clone)]
pub struct RmsNorm {
    pub weight: BackendTensor,
    pub eps: f64,
}

impl RmsNorm {
    pub fn from_host(
        backend: &dyn OpBackend,
        host_weight: &HostTensor,
        eps: f64,
        add_one_offset: bool,
    ) -> InferResult<Self> {
        let compute_dtype = backend.compute_dtype();
        let prepared = if add_one_offset {
            let shifted: Vec<f32> = host_weight
                .to_f32_vec()?
                .into_iter()
                .map(|v| v + 1.0)
                .collect();
            HostTensor::from_f32(host_weight.shape.clone(), &shifted, compute_dtype)?
        } else {
            host_weight.cast_to(compute_dtype)?
        };
        let weight = backend.upload_weight(&prepared)?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        backend.rms_norm(x, &self.weight, self.eps)
    }

    pub fn forward_add(
        &self,
        backend: &dyn OpBackend,
        x1: &BackendTensor,
        x2: &BackendTensor,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        backend.add_rms_norm(x1, x2, &self.weight, self.eps)
    }
}
