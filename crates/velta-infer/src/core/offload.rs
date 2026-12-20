use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::core::backend::{
    BackendTensor, CpuBuffer, DenseLinearData, Fp8BlockLinearData, LinearWeight, Mxfp4LinearData,
    QuantLinearData,
};
use crate::core::tensor::{DType, Layout};
use crate::error::{InferError, InferResult};

/// 256-byte alignment required by Ascend CANN HBM device buffers and DMA transfers.
pub const OFFLOAD_ALIGN_BYTES: usize = 256;

#[inline]
pub fn align_up_256(bytes: usize) -> usize {
    let rem = bytes % OFFLOAD_ALIGN_BYTES;
    if rem == 0 {
        bytes
    } else {
        bytes + (OFFLOAD_ALIGN_BYTES - rem)
    }
}

/// Byte-offset slice descriptor inside a single contiguous packed expert buffer.
#[derive(Debug, Clone)]
pub struct PackedTensorSlice {
    pub byte_offset: usize,
    pub byte_len: usize,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// Layout descriptor for a single linear projection stored inside a packed expert buffer.
#[derive(Debug, Clone)]
pub enum PackedLinearDesc {
    Dense {
        weight_kn: PackedTensorSlice,
        bias: Option<PackedTensorSlice>,
        in_features: usize,
        out_features: usize,
    },
    QuantW4A16 {
        weight_kn: PackedTensorSlice,
        scale: PackedTensorSlice,
        offset: Option<PackedTensorSlice>,
        bias: Option<PackedTensorSlice>,
        group_size: usize,
        in_features: usize,
        out_features: usize,
    },
    Fp8Block {
        weight_kn: PackedTensorSlice,
        scale_kn: PackedTensorSlice,
        bias: Option<PackedTensorSlice>,
        block_k: usize,
        block_n: usize,
        in_features: usize,
        out_features: usize,
    },
    Mxfp4 {
        weight_kn: PackedTensorSlice,
        scale_kn: PackedTensorSlice,
        bias: Option<PackedTensorSlice>,
        group_size: usize,
        in_features: usize,
        out_features: usize,
    },
}

/// Complete layout metadata for one offloaded SwiGLU expert (`gate + up + down`)
/// packed into a single contiguous 256-byte-aligned buffer for one-shot PCIe DMA transfer.
#[derive(Debug, Clone)]
pub struct PackedExpertDesc {
    pub gate_proj: PackedLinearDesc,
    pub up_proj: PackedLinearDesc,
    pub down_proj: PackedLinearDesc,
    pub total_bytes: usize,
}

/// Backend-managed page-locked host memory buffer holding a packed offloaded expert.
#[derive(Clone)]
pub enum PinnedBuffer {
    Cpu(Arc<Vec<u8>>),
    Cann(Arc<velta_cann::HostPinnedBuf>),
}

impl PinnedBuffer {
    pub fn len(&self) -> usize {
        match self {
            PinnedBuffer::Cpu(v) => v.len(),
            PinnedBuffer::Cann(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_cpu(&self) -> InferResult<&Arc<Vec<u8>>> {
        match self {
            PinnedBuffer::Cpu(v) => Ok(v),
            PinnedBuffer::Cann(_) => Err(InferError::Runtime(
                "expected CPU PinnedBuffer, got CANN HostPinnedBuf".into(),
            )),
        }
    }

    pub fn as_cann(&self) -> InferResult<&Arc<velta_cann::HostPinnedBuf>> {
        match self {
            PinnedBuffer::Cann(b) => Ok(b),
            PinnedBuffer::Cpu(_) => Err(InferError::Runtime(
                "expected CANN HostPinnedBuf, got CPU PinnedBuffer".into(),
            )),
        }
    }
}

/// One cold MoE expert stored in page-locked Host RAM for dual-stream async H2D prefetching.
#[derive(Clone)]
pub struct PinnedExpertWeights {
    pub buffer: PinnedBuffer,
    pub desc: PackedExpertDesc,
}

impl PinnedExpertWeights {
    pub fn total_bytes(&self) -> usize {
        self.desc.total_bytes
    }
}

/// Zero-copy `LinearWeight` views reconstructed on top of an HBM (or CPU mock) staging slot.
pub struct StagedExpertWeights {
    pub gate_proj: LinearWeight,
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

/// Atomic runtime counters shared across all MoE layers of a model.
#[derive(Debug, Default)]
pub struct OffloadTelemetry {
    pub offload_hits: AtomicU64,
    pub async_prefetch_bytes: AtomicU64,
}

impl OffloadTelemetry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_offload_transfer(&self, bytes: usize) {
        self.offload_hits.fetch_add(1, Ordering::Relaxed);
        self.async_prefetch_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> (u64, u64) {
        (
            self.offload_hits.load(Ordering::Relaxed),
            self.async_prefetch_bytes.load(Ordering::Relaxed),
        )
    }
}

/// Summary telemetry for MoE expert placement and dual-stream pinned offloading.
#[derive(Debug, Clone, Default)]
pub struct OffloadStats {
    pub total_experts: usize,
    pub hbm_resident_experts: usize,
    pub offloaded_experts: usize,
    pub hbm_budget_bytes: Option<usize>,
    pub pinned_ram_bytes: usize,
    pub sync_offload: bool,
    pub offload_hits: u64,
    pub async_prefetch_bytes: u64,
}

impl fmt::Display for OffloadStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.offloaded_experts == 0 {
            write!(
                f,
                "resident={}/{} | offloaded=0",
                self.hbm_resident_experts, self.total_experts
            )
        } else {
            let pinned_gib = (self.pinned_ram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            let prefetched_mib = (self.async_prefetch_bytes as f64) / (1024.0 * 1024.0);
            let mode = if self.sync_offload {
                "sync-baseline"
            } else {
                "async-double-buf"
            };
            write!(
                f,
                "resident={}/{} | offloaded={} ({pinned_gib:.2} GiB pinned) | mode={mode} | hits={} | prefetched={prefetched_mib:.1} MiB",
                self.hbm_resident_experts,
                self.total_experts,
                self.offloaded_experts,
                self.offload_hits,
            )
        }
    }
}

fn slice_cpu_tensor(slot: &CpuBuffer, s: &PackedTensorSlice) -> InferResult<BackendTensor> {
    let sub = slot.subslice(s.byte_offset, s.byte_len)?;
    BackendTensor::from_cpu(sub, s.shape.clone(), s.dtype)
}

fn reconstruct_cpu_linear(
    slot: &CpuBuffer,
    desc: &PackedLinearDesc,
) -> InferResult<LinearWeight> {
    match desc {
        PackedLinearDesc::Dense {
            weight_kn,
            bias,
            in_features,
            out_features,
        } => {
            let w = slice_cpu_tensor(slot, weight_kn)?;
            let b = bias
                .as_ref()
                .map(|bs| slice_cpu_tensor(slot, bs))
                .transpose()?;
            Ok(LinearWeight::Dense(Box::new(DenseLinearData {
                weight_kn: w,
                in_features: *in_features,
                out_features: *out_features,
                bias: b,
            })))
        }
        PackedLinearDesc::QuantW4A16 {
            weight_kn,
            scale,
            offset,
            bias,
            group_size,
            in_features,
            out_features,
        } => {
            let w = slice_cpu_tensor(slot, weight_kn)?;
            let sc = slice_cpu_tensor(slot, scale)?;
            let off = offset
                .as_ref()
                .map(|os| slice_cpu_tensor(slot, os))
                .transpose()?;
            let b = bias
                .as_ref()
                .map(|bs| slice_cpu_tensor(slot, bs))
                .transpose()?;
            Ok(LinearWeight::QuantW4A16(Box::new(QuantLinearData {
                weight_kn: w,
                scale: sc,
                offset: off,
                group_size: *group_size,
                in_features: *in_features,
                out_features: *out_features,
                bias: b,
            })))
        }
        PackedLinearDesc::Fp8Block {
            weight_kn,
            scale_kn,
            bias,
            block_k,
            block_n,
            in_features,
            out_features,
        } => {
            let w = slice_cpu_tensor(slot, weight_kn)?;
            let sc = slice_cpu_tensor(slot, scale_kn)?;
            let b = bias
                .as_ref()
                .map(|bs| slice_cpu_tensor(slot, bs))
                .transpose()?;
            Ok(LinearWeight::Fp8Block(Box::new(Fp8BlockLinearData {
                weight_kn: w,
                scale_kn: sc,
                block_k: *block_k,
                block_n: *block_n,
                in_features: *in_features,
                out_features: *out_features,
                bias: b,
            })))
        }
        PackedLinearDesc::Mxfp4 {
            weight_kn,
            scale_kn,
            bias,
            group_size,
            in_features,
            out_features,
        } => {
            let w = slice_cpu_tensor(slot, weight_kn)?;
            let sc = slice_cpu_tensor(slot, scale_kn)?;
            let b = bias
                .as_ref()
                .map(|bs| slice_cpu_tensor(slot, bs))
                .transpose()?;
            Ok(LinearWeight::Mxfp4(Box::new(Mxfp4LinearData {
                weight_kn: w,
                scale_kn: sc,
                group_size: *group_size,
                in_features: *in_features,
                out_features: *out_features,
                bias: b,
            })))
        }
    }
}

/// Zero-copy reconstruction of an offloaded expert's 3 linear projections on a CPU staging slot.
pub fn reconstruct_cpu_expert(
    slot: &CpuBuffer,
    desc: &PackedExpertDesc,
) -> InferResult<StagedExpertWeights> {
    Ok(StagedExpertWeights {
        gate_proj: reconstruct_cpu_linear(slot, &desc.gate_proj)?,
        up_proj: reconstruct_cpu_linear(slot, &desc.up_proj)?,
        down_proj: reconstruct_cpu_linear(slot, &desc.down_proj)?,
    })
}

fn slice_cann_tensor(
    slot: &velta_cann::DeviceBuffer,
    s: &PackedTensorSlice,
) -> InferResult<BackendTensor> {
    let sub = slot.subslice(s.byte_offset, s.byte_len)?;
    let shape_i64: Vec<i64> = s.shape.iter().map(|&d| d as i64).collect();
    let view = velta_cann::TensorView::contiguous(sub, shape_i64, s.dtype.to_cann())?;
    Ok(BackendTensor::from_cann(
        view,
        s.shape.clone(),
        s.dtype,
        Layout::Dense,
    ))
}

fn reconstruct_cann_linear(
    slot: &velta_cann::DeviceBuffer,
    desc: &PackedLinearDesc,
) -> InferResult<LinearWeight> {
    match desc {
        PackedLinearDesc::Dense {
            weight_kn,
            bias,
            in_features,
            out_features,
        } => {
            let w = slice_cann_tensor(slot, weight_kn)?;
            let b = bias
                .as_ref()
                .map(|bs| slice_cann_tensor(slot, bs))
                .transpose()?;
            Ok(LinearWeight::Dense(Box::new(DenseLinearData {
                weight_kn: w,
                in_features: *in_features,
                out_features: *out_features,
                bias: b,
            })))
        }
        PackedLinearDesc::QuantW4A16 {
            weight_kn,
            scale,
            offset,
            bias,
            group_size,
            in_features,
            out_features,
        } => {
            let w = slice_cann_tensor(slot, weight_kn)?;
            let sc = slice_cann_tensor(slot, scale)?;
            let off = offset
                .as_ref()
                .map(|os| slice_cann_tensor(slot, os))
                .transpose()?;
            let b = bias
                .as_ref()
                .map(|bs| slice_cann_tensor(slot, bs))
                .transpose()?;
            Ok(LinearWeight::QuantW4A16(Box::new(QuantLinearData {
                weight_kn: w,
                scale: sc,
                offset: off,
                group_size: *group_size,
                in_features: *in_features,
                out_features: *out_features,
                bias: b,
            })))
        }
        PackedLinearDesc::Fp8Block {
            weight_kn,
            scale_kn,
            bias,
            block_k,
            block_n,
            in_features,
            out_features,
        } => {
            let w = slice_cann_tensor(slot, weight_kn)?;
            let sc = slice_cann_tensor(slot, scale_kn)?;
            let b = bias
                .as_ref()
                .map(|bs| slice_cann_tensor(slot, bs))
                .transpose()?;
            Ok(LinearWeight::Fp8Block(Box::new(Fp8BlockLinearData {
                weight_kn: w,
                scale_kn: sc,
                block_k: *block_k,
                block_n: *block_n,
                in_features: *in_features,
                out_features: *out_features,
                bias: b,
            })))
        }
        PackedLinearDesc::Mxfp4 {
            weight_kn,
            scale_kn,
            bias,
            group_size,
            in_features,
            out_features,
        } => {
            let w = slice_cann_tensor(slot, weight_kn)?;
            let sc = slice_cann_tensor(slot, scale_kn)?;
            let b = bias
                .as_ref()
                .map(|bs| slice_cann_tensor(slot, bs))
                .transpose()?;
            Ok(LinearWeight::Mxfp4(Box::new(Mxfp4LinearData {
                weight_kn: w,
                scale_kn: sc,
                group_size: *group_size,
                in_features: *in_features,
                out_features: *out_features,
                bias: b,
            })))
        }
    }
}

/// Zero-copy reconstruction of an offloaded expert's 3 linear projections on an HBM staging slot.
pub fn reconstruct_cann_expert(
    slot: &velta_cann::DeviceBuffer,
    desc: &PackedExpertDesc,
) -> InferResult<StagedExpertWeights> {
    Ok(StagedExpertWeights {
        gate_proj: reconstruct_cann_linear(slot, &desc.gate_proj)?,
        up_proj: reconstruct_cann_linear(slot, &desc.up_proj)?,
        down_proj: reconstruct_cann_linear(slot, &desc.down_proj)?,
    })
}
