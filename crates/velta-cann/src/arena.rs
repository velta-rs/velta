//! Dual-arena device memory management:
//! - [`WeightArena`]: 256-byte aligned bump allocator over a single HBM slab for resident weights.
//! - [`WorkspaceArena`]: Reusable scratch buffer that eliminates dynamic `aclrtMalloc` during inference.

use std::sync::Arc;

use crate::error::{CannError, CannResult};
use crate::ffi::handles::DeviceContext;
use crate::runtime::{CannRuntime, DeviceBuffer};

/// Required HBM alignment (in bytes) for Ascend Cube/Vector weight buffers.
pub const WEIGHT_ALIGN_BYTES: usize = 256;

/// Rounds `value` up to the nearest multiple of `align` (must be a power of two).
pub(crate) fn align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

/// 256-byte aligned bump allocator over a single pre-allocated HBM slab.
///
/// Every allocation returns a cheaply cloneable [`DeviceBuffer`] sharing the same underlying
/// `Arc<RawDeviceSlab>` with absolute `byte_offset() % 256 == 0`, keeping `aclrtMalloc` count
/// at 1 for all model weights.
#[derive(Debug)]
pub struct WeightArena {
    slab: DeviceBuffer,
    cursor: usize,
}

impl WeightArena {
    /// Allocates a single HBM slab of `capacity_bytes` for subsequent bump allocations.
    pub fn new(rt: &CannRuntime, capacity_bytes: usize) -> CannResult<Self> {
        let slab = rt.alloc_device(capacity_bytes)?;
        Ok(Self { slab, cursor: 0 })
    }

    /// Wraps an existing [`DeviceBuffer`] (including mock test buffers or subslices) as a bump arena.
    ///
    /// Subsequent [`WeightArena::alloc`] calls align absolute `slab.byte_offset() + cursor` to
    /// 256 bytes so every returned buffer satisfies Ascend's 256-byte alignment requirement.
    pub fn from_buffer(slab: DeviceBuffer) -> Self {
        Self { slab, cursor: 0 }
    }

    /// Allocates a 256-byte aligned sub-buffer of `bytes` bytes from the arena.
    pub fn alloc(&mut self, bytes: usize) -> CannResult<DeviceBuffer> {
        let cap = self.slab.byte_len();
        let base_abs = self.slab.byte_offset();

        if bytes == 0 {
            let aligned_base = align_up(base_abs, WEIGHT_ALIGN_BYTES).ok_or(CannError::ArenaOom {
                requested: 0,
                remaining: cap.saturating_sub(self.cursor),
                capacity: cap,
            })?;
            let rel = aligned_base - base_abs;
            if rel > cap {
                return Err(CannError::ArenaOom {
                    requested: 0,
                    remaining: 0,
                    capacity: cap,
                });
            }
            return self.slab.subslice(rel, 0);
        }

        let cur_abs = base_abs
            .checked_add(self.cursor)
            .ok_or(CannError::ArenaOom {
                requested: bytes,
                remaining: cap.saturating_sub(self.cursor),
                capacity: cap,
            })?;
        let aligned_abs = align_up(cur_abs, WEIGHT_ALIGN_BYTES).ok_or(CannError::ArenaOom {
            requested: bytes,
            remaining: cap.saturating_sub(self.cursor),
            capacity: cap,
        })?;
        let rel_start = aligned_abs - base_abs;

        let rel_end = rel_start.checked_add(bytes).ok_or(CannError::ArenaOom {
            requested: bytes,
            remaining: cap.saturating_sub(rel_start),
            capacity: cap,
        })?;

        if rel_end > cap {
            return Err(CannError::ArenaOom {
                requested: bytes,
                remaining: cap.saturating_sub(rel_start),
                capacity: cap,
            });
        }

        let buf = self.slab.subslice(rel_start, bytes)?;
        self.cursor = rel_end;
        Ok(buf)
    }

    /// Bytes consumed so far relative to the start of the backing slab (including alignment padding).
    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    /// Total capacity of the backing slab in bytes.
    pub fn capacity_bytes(&self) -> usize {
        self.slab.byte_len()
    }
}

#[derive(Debug)]
enum WorkspaceBacking {
    Real(Arc<DeviceContext>),
    Mock { max_bytes: Option<usize> },
}

impl WorkspaceBacking {
    fn alloc(&self, bytes: usize) -> CannResult<DeviceBuffer> {
        match self {
            WorkspaceBacking::Real(ctx) => {
                let slab = ctx.alloc_device_slab(bytes)?;
                Ok(DeviceBuffer::from_slab(slab, bytes))
            }
            WorkspaceBacking::Mock { max_bytes } => {
                if let Some(limit) = *max_bytes {
                    if bytes > limit {
                        return Err(CannError::AclStatus {
                            api: "aclrtMalloc",
                            code: 207001,
                            detail: None,
                        });
                    }
                }
                Ok(DeviceBuffer::mock_for_test(bytes))
            }
        }
    }
}

/// Reusable HBM scratchpad for two-stage ACLNN operators.
///
/// Once pre-warmed to cover the peak operator workspace requirement, [`WorkspaceArena::ensure`]
/// performs ZERO `aclrtMalloc` calls during steady-state inference and `AclGraph` capture.
#[derive(Debug)]
pub struct WorkspaceArena {
    backing: WorkspaceBacking,
    buf: DeviceBuffer,
    peak_bytes: usize,
    alloc_count: usize,
    frozen: bool,
}

impl WorkspaceArena {
    /// Creates a new workspace arena, pre-allocating `initial_bytes` if non-zero.
    pub fn new(rt: &CannRuntime, initial_bytes: usize) -> CannResult<Self> {
        let backing = WorkspaceBacking::Real(Arc::clone(rt.ctx()));
        let buf = backing.alloc(initial_bytes)?;
        let alloc_count = usize::from(initial_bytes > 0);
        Ok(Self {
            backing,
            buf,
            peak_bytes: initial_bytes,
            alloc_count,
            frozen: false,
        })
    }

    /// Creates a host-only mock workspace arena for unit testing without NPU hardware.
    pub fn mock_for_test(initial_bytes: usize) -> CannResult<Self> {
        let backing = WorkspaceBacking::Mock { max_bytes: None };
        let buf = backing.alloc(initial_bytes)?;
        let alloc_count = usize::from(initial_bytes > 0);
        Ok(Self {
            backing,
            buf,
            peak_bytes: initial_bytes,
            alloc_count,
            frozen: false,
        })
    }

    #[cfg(test)]
    pub(crate) fn mock_with_limit(initial_bytes: usize, max_bytes: usize) -> CannResult<Self> {
        let backing = WorkspaceBacking::Mock {
            max_bytes: Some(max_bytes),
        };
        let buf = backing.alloc(initial_bytes)?;
        let alloc_count = usize::from(initial_bytes > 0);
        Ok(Self {
            backing,
            buf,
            peak_bytes: initial_bytes,
            alloc_count,
            frozen: false,
        })
    }

    /// Marks the arena frozen (e.g. during `AclGraph` capture) so any call to [`WorkspaceArena::ensure`]
    /// requiring reallocation fails with [`CannError::InvalidArgument`] instead of allocating.
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    /// Returns `true` if dynamic workspace growth is currently forbidden.
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Ensures the scratch buffer has at least `needed_bytes` capacity.
    ///
    /// Never allocates when `needed_bytes <= self.capacity_bytes()`. If growth is needed and fails
    /// (OOM or frozen), leaves `capacity_bytes`, `peak_bytes`, and `alloc_count` unchanged.
    pub fn ensure(&mut self, needed_bytes: usize) -> CannResult<()> {
        if needed_bytes <= self.buf.byte_len() {
            if needed_bytes > self.peak_bytes {
                self.peak_bytes = needed_bytes;
            }
            return Ok(());
        }

        if self.frozen {
            return Err(CannError::InvalidArgument(format!(
                "workspace growth from {} to {needed_bytes} bytes is forbidden while frozen",
                self.buf.byte_len()
            )));
        }

        let target_bytes = align_up(needed_bytes, WEIGHT_ALIGN_BYTES).ok_or_else(|| {
            CannError::InvalidArgument(format!(
                "workspace size {needed_bytes} overflows 256-byte alignment"
            ))
        })?;

        // Allocate replacement slab BEFORE mutating state so OOM preserves existing buffer & metrics.
        let new_buf = self.backing.alloc(target_bytes)?;
        self.buf = new_buf;
        self.alloc_count += 1;
        if needed_bytes > self.peak_bytes {
            self.peak_bytes = needed_bytes;
        }
        Ok(())
    }

    /// Current allocated workspace capacity in bytes.
    pub fn capacity_bytes(&self) -> usize {
        self.buf.byte_len()
    }

    /// High-water mark of `needed_bytes` successfully ensured across the arena's lifetime.
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Number of backing device allocations performed so far.
    pub fn alloc_count(&self) -> usize {
        self.alloc_count
    }

    pub(crate) fn buffer(&self) -> &DeviceBuffer {
        &self.buf
    }
}
