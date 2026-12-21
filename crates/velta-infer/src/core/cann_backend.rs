use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use velta_cann::{
    AclGraph, CannError, CannResult, CannRuntime, CaptureMode, DeviceBuffer, Event, Format,
    HardwareProfile, HostPinnedBuf, SocFamily, Stream, TensorView, WeightArena, WorkspaceArena,
};

use crate::core::backend::{
    moe_topk_gating_f32_rows, BackendTensor, CapturedGraph, LinearWeight, OpBackend,
};
use crate::core::cpu_mock::CpuMockBackend;
use crate::core::offload::{
    reconstruct_cann_expert, PackedExpertDesc, PinnedBuffer, PinnedExpertWeights,
    StagedExpertWeights,
};
use crate::core::tensor::{num_elems_of, DType, HostTensor, Layout};
use crate::error::{InferError, InferResult};

const INITIAL_WORKSPACE_BYTES: usize = 64 * 1024 * 1024; // 64 MiB reusable eager workspace
const WEIGHT_SLAB_BYTES: usize = 512 * 1024 * 1024; // 512 MiB chunked weight arenas
const MAX_INFLIGHT_TEMP_BYTES: usize = 512 * 1024 * 1024; // 512 MiB auto-drain cap
const CAPTURE_SLAB_BYTES: usize = 16 * 1024 * 1024; // 16 MiB pre-allocated graph activation pool
const CAPTURE_SLAB_MIN_FREE: usize = 2 * 1024 * 1024; // Ensure >= 2 MiB free before entering capture
const GRAPH_WORKSPACE_MIN_BYTES: usize = 32 * 1024 * 1024; // 32 MiB frozen graph workspace (covers 248K lm_head + NZ)
const GRAPH_WORKSPACE_MAX_BYTES: usize = 64 * 1024 * 1024; // 64 MiB ceiling so prefill/NZ peaks don't bloat graph HBM
const GRAPH_RSTD_BYTES: usize = 1024 * 1024; // 1 MiB permanent frozen rstd buffer for AclGraph
const CAUSAL_MASK_DIM: usize = 2048;
const GROUPED_MATMUL_MAX_LIST: usize = 128; // CANN 9.2.1 aclTensorList max length per call

static WARNED_CONV_UPDATE_FALLBACK: AtomicBool = AtomicBool::new(false);
static WARNED_GDN_FALLBACK: AtomicBool = AtomicBool::new(false);
static WARNED_GRAPH_FALLBACK: AtomicBool = AtomicBool::new(false);
static WARNED_NZ_DENSE_FALLBACK: AtomicBool = AtomicBool::new(false);
static WARNED_NZ_QUANT_FALLBACK: AtomicBool = AtomicBool::new(false);
static WARNED_MOE_GATING_FALLBACK: AtomicBool = AtomicBool::new(false);
static WARNED_PAGED_FALLBACK: AtomicBool = AtomicBool::new(false);
static WARNED_FP8_FALLBACK: AtomicBool = AtomicBool::new(false);
static WARNED_MXFP4_FALLBACK: AtomicBool = AtomicBool::new(false);
/// Cached CANN 9.2.1 PagedAttention mode: 0 = unprobed, 1 = BSND, 2 = BSH, 3 = gather fallback.
static PAGED_ATTN_MODE: AtomicU8 = AtomicU8::new(0);
/// Cached CANN 9.2.1 bidirectional ViT attention mode: 0 = unprobed, 1 = PFAv3, 2 = Cube mm+softmax+mm.
static BIDIR_ATTN_MODE: AtomicU8 = AtomicU8::new(0);
/// Cached CANN 9.2.1 partial-RoPE strided destination write-back mode:
/// 0 = unprobed, 1 = single-kernel strided `aclnnInplaceCopy`, 2 = `copy_slice` loop fallback.
static PARTIAL_ROPE_STRIDED_DST: AtomicU8 = AtomicU8::new(0);
/// Cached CANN 9.2.1 fused `aclnnSwiGlu` mode: 0 = unprobed, 1 = native, 2 = split+silu+mul fallback.
static SWIGLU_MODE: AtomicU8 = AtomicU8::new(0);
/// Cached CANN 9.2.1 `aclnnGroupedMatmulWeightNz` W4A16/W8A16 NZ mode: 0 = unprobed, 1 = native, 2 = fallback.
static GROUPED_W4A16_NZ_MODE: AtomicU8 = AtomicU8::new(0);
/// Cached CANN 9.2.1 `aclnnGroupedMatmulV4` W4A16/W8A16 ND mode: 0 = unprobed, 1 = native, 2 = fallback.
static GROUPED_W4A16_ND_MODE: AtomicU8 = AtomicU8::new(0);
/// Cached CANN 9.2.1 `aclnnGroupedMatmulWeightNz` dense NZ mode: 0 = unprobed, 1 = native, 2 = fallback.
static GROUPED_DENSE_NZ_MODE: AtomicU8 = AtomicU8::new(0);
/// Cached CANN 9.2.1 `aclnnGroupedMatmulV4` dense ND mode: 0 = unprobed, 1 = native, 2 = fallback.
static GROUPED_DENSE_ND_MODE: AtomicU8 = AtomicU8::new(0);

struct CapturePool {
    arena: WeightArena,
    slab: DeviceBuffer,
}

/// One double-buffered HBM staging slot for dual-stream async MoE expert offloading.
struct ExpertStagingSlot {
    buf: Option<DeviceBuffer>,
    /// Recorded on `transfer_stream` right after `h2d_pinned_async` completes.
    h2d_done: Event,
    /// Recorded on `default_stream` right after AI Core finishes reading this slot.
    compute_done: Event,
    compute_pending: bool,
}

/// Tracks eager temporary `DeviceBuffer` slabs so no buffer is freed (`aclrtFree`) while
/// an asynchronous NPU kernel may still be reading or writing it.
///
/// Safety invariant:
/// On `drain_after_sync()`, ONLY slabs where `is_unique() == true` (all caller handles
/// already dropped) are released. Still-referenced caller tensors (`!is_unique()`) remain
/// pinned across intermediate `sync()` calls (e.g. auto-drain, `PagedKvCache` growth,
/// `rstd` growth, `download`), guaranteeing that subsequent async ops launched on those
/// live tensors cannot trigger an early host-side `aclrtFree` SMMU fault (Ascend `507035`)
/// when the caller drops its handle right after dispatch.
#[derive(Default)]
struct InflightTracker {
    bufs: Vec<DeviceBuffer>,
    /// Newly retained bytes since the last `drain_after_sync()`. Tracking the delta rather
    /// than total resident bytes avoids sync-thrashing when live long-context activations
    /// legitimately exceed `MAX_INFLIGHT_TEMP_BYTES`.
    bytes_since_sync: usize,
}

impl InflightTracker {
    fn should_drain(&self, incoming_bytes: usize, cap_bytes: usize) -> bool {
        !self.bufs.is_empty() && self.bytes_since_sync.saturating_add(incoming_bytes) > cap_bytes
    }

    fn push(&mut self, buf: DeviceBuffer) {
        self.bytes_since_sync = self.bytes_since_sync.saturating_add(buf.byte_len());
        self.bufs.push(buf);
    }

    fn drain_after_sync(&mut self) {
        self.bufs.retain(|b| !b.is_unique());
        self.bytes_since_sync = 0;
    }

    fn clear_all(&mut self) {
        self.bufs.clear();
        self.bytes_since_sync = 0;
    }
}

/// Ascend NPU implementation of `OpBackend` backed by `velta-cann` (CANN 9.2.1+ ACLNN).
///
/// Memory & stream safety invariants:
/// - Permanent model weights are bump-allocated (256-byte aligned) across `WeightArena` slabs.
/// - Transient eager operator workspaces reuse `WorkspaceArena` (64 MiB initial).
/// - Every temporary eager `DeviceBuffer` is retained in `inflight_bufs` (`InflightTracker`)
///   and freed ONLY inside `sync()` after `aclrtSynchronizeStream` AND only once all caller
///   handles are dropped (`is_unique()`), eliminating in-flight `aclrtFree` SMMU faults.
/// - `AclGraph` capture uses completely isolated, pre-allocated, frozen HBM pools:
///   - `capture_pool`: pre-allocated `WeightArena` bump pool for intermediate activations (**ZERO**
///     `aclrtMalloc` inside `aclmdlRICaptureBegin`, backing slab pinned in `CapturedGraph`),
///   - `graph_workspace`: permanently frozen `WorkspaceArena` isolated from eager `workspace` growth,
///   - `graph_rstd`: permanently frozen `1 MiB` F32 `rstd` slab pinned in `CapturedGraph`, isolated
///     from eager `rstd_scratch` growth.
pub struct CannBackend {
    rt: CannRuntime,
    compute_dtype: DType,
    weight_arenas: Mutex<Vec<WeightArena>>,
    workspace: Mutex<WorkspaceArena>,
    rstd_scratch: Mutex<Option<DeviceBuffer>>,
    /// Retained eager temporary buffers kept alive until `sync()` finishes stream execution
    /// and all caller handles are dropped (`is_unique()`).
    inflight_bufs: Mutex<InflightTracker>,
    /// Retained page-locked host expert buffers kept alive until `sync()` finishes `transfer_stream`.
    inflight_pinned: Mutex<Vec<Arc<HostPinnedBuf>>>,
    /// Dedicated H2D DMA transfer stream overlapping cold-expert PCIe prefetch with compute.
    transfer_stream: Stream,
    /// Double-buffered HBM staging slots (`[0]`, `[1]`) synchronized via `h2d_done` / `compute_done` events.
    staging_pool: Mutex<[ExpertStagingSlot; 2]>,
    /// True while inside `AclGraph::capture`: forbids any `aclrtMalloc` and routes allocations
    /// to pre-allocated frozen capture pools.
    capturing: AtomicBool,
    capture_pool: Mutex<Option<CapturePool>>,
    graph_workspace: Mutex<Option<WorkspaceArena>>,
    graph_rstd: Mutex<Option<DeviceBuffer>>,
    /// Pre-allocated `[2048, 2048]` `U8` upper-triangular causal mask for `PromptFlashAttentionV3` (`sparse_mode = 3`).
    causal_mask_2048: TensorView,
    /// Cached invariant `[1]` `I32` tensors `[0]` and `[1]` for conv/GDN indices.
    i32_zero_1: TensorView,
    i32_one_1: TensorView,
    /// Cached L2-norm weight vectors `[1/sqrt(D); D]` keyed by `(D, DType)`.
    l2_norm_weights: Mutex<HashMap<(usize, DType), BackendTensor>>,
    /// Cached zero-filled antiquant offset tensors keyed by `(shape, DType)` for CANN 9.2.1
    /// `CheckGroupedMatmulAntiQuant` (which requires non-null `antiquantOffset` for A16W4).
    zero_antiquant_offsets: Mutex<HashMap<(Vec<i64>, DType), TensorView>>,
    enable_nz: bool,
    has_trans_matmul_weight: bool,
    has_matmul_weight_nz: bool,
    has_wqbm_nz: bool,
    has_wqbm_v3: bool,
    has_acl_graph: bool,
    has_causal_conv_update: bool,
    has_gdn: bool,
    has_moe_gating_top_k_softmax_v2: bool,
    has_swi_glu: bool,
    has_grouped_matmul_v4: bool,
    has_grouped_matmul_weight_nz: bool,
    hardware_profile: HardwareProfile,
}

impl Drop for CannBackend {
    fn drop(&mut self) {
        // Always drain BOTH transfer and compute streams before any DeviceBuffer or
        // HostPinnedBuf drops and invokes `aclrtFree` / `aclrtFreeHost`.
        let _ = self.transfer_stream.synchronize();
        let _ = self.rt.default_stream().synchronize();
        if let Ok(mut guard) = self.inflight_pinned.lock() {
            guard.clear();
        }
        if let Ok(mut guard) = self.inflight_bufs.lock() {
            guard.clear_all();
        }
    }
}

impl CannBackend {
    pub fn new(device_id: i32, compute_dtype: DType) -> InferResult<Self> {
        Self::new_with_options(device_id, compute_dtype, false)
    }

    pub fn new_with_options(
        device_id: i32,
        compute_dtype: DType,
        enable_nz: bool,
    ) -> InferResult<Self> {
        let rt = CannRuntime::init(device_id)?;
        let mem = rt.mem_info().ok();
        let ws_init = match mem {
            Some(m) if m.free_bytes > INITIAL_WORKSPACE_BYTES * 4 => INITIAL_WORKSPACE_BYTES,
            Some(m) => (m.free_bytes / 8).max(4 * 1024 * 1024),
            None => 16 * 1024 * 1024,
        };
        let workspace = WorkspaceArena::new(&rt, ws_init)?;
        let report = rt.probe_symbols();
        let hardware_profile = rt.hardware_profile();
        let has_trans_matmul_weight = report.has_trans_matmul_weight;
        let has_matmul_weight_nz = report.has_matmul_weight_nz;
        let has_wqbm_nz = report.has_weight_quant_batch_matmul_nz;
        let has_wqbm_v3 = report.has_op("aclnnWeightQuantBatchMatmulV3");
        let has_acl_graph = report.acl_graph;
        let has_causal_conv_update = report.has_op("aclnnCausalConv1dUpdate");
        let has_gdn = report.has_op("aclnnChunkGatedDeltaRule")
            && report.has_op("aclnnRecurrentGatedDeltaRule");
        let has_moe_gating_top_k_softmax_v2 = report.has_moe_gating_top_k_softmax_v2;
        let has_swi_glu = report.has_swi_glu;
        let has_grouped_matmul_v4 = report.has_grouped_matmul_v4;
        let has_grouped_matmul_weight_nz = report.has_grouped_matmul_weight_nz;

        let transfer_stream = rt.create_stream()?;
        let staging_slot_0 = ExpertStagingSlot {
            buf: None,
            h2d_done: rt.create_event()?,
            compute_done: rt.create_event()?,
            compute_pending: false,
        };
        let staging_slot_1 = ExpertStagingSlot {
            buf: None,
            h2d_done: rt.create_event()?,
            compute_done: rt.create_event()?,
            compute_pending: false,
        };

        // Pre-allocate reusable [2048, 2048] U8 upper-triangular causal mask (1 = masked, 0 = kept).
        let mut mask_bytes = vec![0u8; CAUSAL_MASK_DIM * CAUSAL_MASK_DIM];
        for r in 0..CAUSAL_MASK_DIM {
            let row_start = r * CAUSAL_MASK_DIM;
            for c in (r + 1)..CAUSAL_MASK_DIM {
                mask_bytes[row_start + c] = 1u8;
            }
        }
        let mask_buf = rt.alloc_device(mask_bytes.len())?;
        rt.h2d(&mask_buf, &mask_bytes)?;
        let causal_mask_2048 = TensorView::contiguous(
            mask_buf,
            vec![CAUSAL_MASK_DIM as i64, CAUSAL_MASK_DIM as i64],
            velta_cann::DType::U8,
        )?;

        let zero_buf = rt.alloc_device(4)?;
        rt.h2d(&zero_buf, &0i32.to_le_bytes())?;
        let i32_zero_1 = TensorView::contiguous(zero_buf, vec![1], velta_cann::DType::I32)?;

        let one_buf = rt.alloc_device(4)?;
        rt.h2d(&one_buf, &1i32.to_le_bytes())?;
        let i32_one_1 = TensorView::contiguous(one_buf, vec![1], velta_cann::DType::I32)?;

        Ok(Self {
            rt,
            compute_dtype,
            weight_arenas: Mutex::new(Vec::new()),
            workspace: Mutex::new(workspace),
            rstd_scratch: Mutex::new(None),
            inflight_bufs: Mutex::new(InflightTracker::default()),
            inflight_pinned: Mutex::new(Vec::new()),
            transfer_stream,
            staging_pool: Mutex::new([staging_slot_0, staging_slot_1]),
            capturing: AtomicBool::new(false),
            capture_pool: Mutex::new(None),
            graph_workspace: Mutex::new(None),
            graph_rstd: Mutex::new(None),
            causal_mask_2048,
            i32_zero_1,
            i32_one_1,
            l2_norm_weights: Mutex::new(HashMap::new()),
            zero_antiquant_offsets: Mutex::new(HashMap::new()),
            enable_nz,
            has_trans_matmul_weight,
            has_matmul_weight_nz,
            has_wqbm_nz,
            has_wqbm_v3,
            has_acl_graph,
            has_causal_conv_update,
            has_gdn,
            has_moe_gating_top_k_softmax_v2,
            has_swi_glu,
            has_grouped_matmul_v4,
            has_grouped_matmul_weight_nz,
            hardware_profile,
        })
    }

    fn get_zero_antiquant_offset(&self, shape: &[i64], dtype: DType) -> InferResult<TensorView> {
        let key = (shape.to_vec(), dtype);
        let mut cache = self
            .zero_antiquant_offsets
            .lock()
            .expect("zero_antiquant_offsets mutex poisoned");
        if let Some(view) = cache.get(&key) {
            return Ok(view.clone());
        }
        let num_elems: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| {
                usize::try_from(d)
                    .ok()
                    .and_then(|u| acc.checked_mul(u))
            })
            .ok_or_else(|| {
                InferError::Shape(format!(
                    "get_zero_antiquant_offset shape overflow: {shape:?}"
                ))
            })?;
        let bytes = dtype.byte_len(num_elems).max(1);
        let buf = self.rt.alloc_device(bytes)?;
        self.rt.memset_zero_async(&buf, self.rt.default_stream())?;
        let view = TensorView::contiguous(buf, shape.to_vec(), dtype.to_cann())?;
        cache.insert(key, view.clone());
        Ok(view)
    }

    fn should_pack_nz_shape(&self, shape: &[usize], dtype: DType) -> bool {
        // CANN 9.2.1 `CheckWeightNzShapeValid` rejects `FRACTAL_NZ` when `n == 1` or `k == 1`
        // (errno 161002, e.g. Qwen4 `shared_expert_gate [2048, 1]`), and 16x16 Cube NZ tiles
        // provide no benefit for tiny dims `< 16` (e.g. `block_inject_weight [8192, 4]`).
        if shape.len() != 2 || shape[0] < 16 || shape[1] < 16 {
            return false;
        }
        self.should_pack_nz(dtype)
    }

    fn should_pack_nz(&self, dtype: DType) -> bool {
        if !self.enable_nz || !self.has_trans_matmul_weight {
            return false;
        }
        // CANN 9.2.1 `aclnnTransMatmulWeight` supports BF16/F16 (dense NZ) and I8 (W8A16 NZ);
        // keep I4 on ND `aclnnWeightQuantBatchMatmulV3` and F32 on ND to avoid unsupported retries.
        match dtype {
            DType::BF16 | DType::F16 => self.has_matmul_weight_nz,
            DType::I8 => self.has_wqbm_nz,
            _ => false,
        }
    }

    fn compute_nz_bytes(&self, shape: &[usize], dtype: DType) -> usize {
        let nd_bytes = dtype.byte_len(num_elems_of(shape));
        if shape.len() != 2 {
            return nd_bytes;
        }
        let (k, n) = (shape[0], shape[1]);
        let c0: usize = match dtype {
            DType::I4 | DType::F4E2M1 => 64,
            DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 | DType::F8E4M3FN => 32,
            DType::F16 | DType::BF16 => 16,
            DType::F32 | DType::I32 => 8,
            DType::I64 => 4,
        };
        let calc_elems = k.div_ceil(16) * 16 * n.div_ceil(c0) * c0;
        let shape_i64 = [k as i64, n as i64];
        let api_elems = self
            .rt
            .ops()
            .calculate_matmul_weight_size_v2(&shape_i64, dtype.to_cann())
            .map(|v| v as usize)
            .unwrap_or(calc_elems);
        dtype.byte_len(api_elems.max(calc_elems)).max(nd_bytes)
    }

    pub fn runtime(&self) -> &CannRuntime {
        &self.rt
    }

    /// Returns the probed Ascend SoC family & operator capability profile (`910B4` vs `950PR`).
    pub fn hardware_profile(&self) -> &HardwareProfile {
        &self.hardware_profile
    }

    pub fn workspace_stats(&self) -> (usize, usize, usize) {
        let ws = self.workspace.lock().expect("workspace mutex poisoned");
        (ws.capacity_bytes(), ws.peak_bytes(), ws.alloc_count())
    }

    /// Probe native hardware MXFP4 (`ACL_FLOAT4_E2M1=40` weight + `ACL_FLOAT8_E8M0=37` scale,
    /// `group_size=32`) via `aclnnWeightQuantBatchMatmulV2` for `velta doctor --mxfp4`.
    pub fn probe_mxfp4(&self) -> Result<(), String> {
        let (m, k, n, gs) = (16usize, 32usize, 32usize, 32usize);
        let x_host = HostTensor::from_f32(vec![m, k], &vec![0.25f32; m * k], DType::BF16)
            .map_err(|e| e.to_string())?;
        let x_dev = self.upload(&x_host).map_err(|e| e.to_string())?;

        // Packed F4E2M1 [K, N]: 512 bytes (all 0x22 -> valid small FP4 values)
        let w_buf = self
            .rt
            .alloc_device(DType::F4E2M1.byte_len(k * n))
            .map_err(|e| e.to_string())?;
        self.rt
            .h2d(&w_buf, &vec![0x22u8; DType::F4E2M1.byte_len(k * n)])
            .map_err(|e| e.to_string())?;
        let w_view = TensorView::contiguous(
            w_buf,
            vec![k as i64, n as i64],
            velta_cann::DType::F4E2M1,
        )
        .map_err(|e| e.to_string())?;

        // E8M0 scale [K/gs, N] = [1, 32]: exponent bias 127 => 2^0 = 1.0
        let sc_buf = self
            .rt
            .alloc_device(DType::F8E8M0.byte_len((k / gs) * n))
            .map_err(|e| e.to_string())?;
        self.rt
            .h2d(&sc_buf, &vec![127u8; (k / gs) * n])
            .map_err(|e| e.to_string())?;
        let sc_view = TensorView::contiguous(
            sc_buf,
            vec![(k / gs) as i64, n as i64],
            velta_cann::DType::F8E8M0,
        )
        .map_err(|e| e.to_string())?;

        let out_dev = self
            .alloc_view(&[m, n], DType::BF16)
            .map_err(|e| e.to_string())?;
        let xv = x_dev.as_cann().map_err(|e| e.to_string())?;
        let ov = out_dev.as_cann().map_err(|e| e.to_string())?;

        let res = self.with_ws(|ws| {
            self.rt.ops().weight_quant_batch_matmul_v2(
                xv,
                &w_view,
                &sc_view,
                None,
                None,
                None,
                None,
                gs as i32,
                ov,
                ws,
                self.rt.default_stream(),
            )
        });
        let sync_res = self.sync();
        match (res, sync_res) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(e), _) => Err(e.to_string()),
            (_, Err(e)) => Err(e.to_string()),
        }
    }

    /// Execute an ACLNN op closure with the active workspace arena:
    /// - During `AclGraph` capture: uses the permanently-frozen `graph_workspace` (never grows,
    ///   completely isolated from later eager prefill reallocations).
    /// - During eager execution: uses the reusable growable `workspace`.
    fn with_ws<T>(&self, f: impl FnOnce(&mut WorkspaceArena) -> CannResult<T>) -> InferResult<T> {
        if self.capturing.load(Ordering::Acquire) {
            let mut guard = self
                .graph_workspace
                .lock()
                .expect("graph_workspace mutex poisoned");
            let ws = guard.as_mut().ok_or_else(|| {
                InferError::Runtime("graph_workspace not initialized before AclGraph capture".into())
            })?;
            Ok(f(ws)?)
        } else {
            let mut ws = self.workspace.lock().expect("workspace mutex poisoned");
            Ok(f(&mut ws)?)
        }
    }

    fn alloc_temp_device(&self, bytes: usize) -> InferResult<DeviceBuffer> {
        let need_flush = {
            let guard = self
                .inflight_bufs
                .lock()
                .expect("inflight_bufs mutex poisoned");
            guard.should_drain(bytes, MAX_INFLIGHT_TEMP_BYTES)
        };
        if need_flush {
            self.sync()?;
        }
        let buf = match self.rt.alloc_device(bytes) {
            Ok(b) => b,
            Err(first_err) => {
                // Reclaim any dead temporary buffers after stream sync and retry once.
                self.sync()?;
                self.rt.alloc_device(bytes).map_err(|_| first_err)?
            }
        };
        {
            let mut guard = self
                .inflight_bufs
                .lock()
                .expect("inflight_bufs mutex poisoned");
            guard.push(buf.clone());
        }
        Ok(buf)
    }

    fn alloc_from_weight_arena(&self, bytes: usize) -> InferResult<DeviceBuffer> {
        if bytes == 0 {
            return Ok(self.rt.alloc_device(0)?);
        }
        let mut arenas = self
            .weight_arenas
            .lock()
            .expect("weight_arenas mutex poisoned");
        for arena in arenas.iter_mut() {
            if let Ok(buf) = arena.alloc(bytes) {
                return Ok(buf);
            }
        }
        let free_cap = self
            .rt
            .mem_info()
            .map(|m| m.free_bytes.saturating_sub(256 * 1024 * 1024))
            .unwrap_or(WEIGHT_SLAB_BYTES);
        let slab_cap = bytes
            .saturating_add(512)
            .max(WEIGHT_SLAB_BYTES.min(free_cap.max(bytes.saturating_add(512))));
        match WeightArena::new(&self.rt, slab_cap) {
            Ok(mut arena) => {
                let buf = arena.alloc(bytes)?;
                arenas.push(arena);
                Ok(buf)
            }
            Err(_) => Ok(self.rt.alloc_device(bytes)?),
        }
    }

    fn alloc_view(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        let bytes = dtype.byte_len(num_elems_of(shape));
        let buf = if self.capturing.load(Ordering::Acquire) {
            // Strictly ZERO `aclrtMalloc` inside active AclGraph stream capture:
            // bump-allocate 256-byte aligned sub-buffers from pre-allocated `capture_pool`.
            let mut guard = self
                .capture_pool
                .lock()
                .expect("capture_pool mutex poisoned");
            let pool = guard.as_mut().ok_or_else(|| {
                InferError::Runtime("capture_pool unavailable during AclGraph capture".into())
            })?;
            pool.arena.alloc(bytes)?
        } else {
            self.alloc_temp_device(bytes)?
        };
        let shape_i64 = Self::shape_to_i64(shape);
        let view = TensorView::contiguous(buf, shape_i64, dtype.to_cann())?;
        Ok(BackendTensor::from_cann(
            view,
            shape.to_vec(),
            dtype,
            Layout::Dense,
        ))
    }

    fn get_rstd_view(&self, x_shape: &[usize]) -> InferResult<TensorView> {
        let mut rstd_shape: Vec<i64> = x_shape[..x_shape.len().saturating_sub(1)]
            .iter()
            .map(|&d| d as i64)
            .collect();
        rstd_shape.push(1);
        let elems: usize = rstd_shape.iter().map(|&d| d as usize).product();
        let needed_bytes = elems * 4;

        if self.capturing.load(Ordering::Acquire) {
            // Never allocate inside capture; use the pre-allocated frozen `graph_rstd` slab.
            let guard = self.graph_rstd.lock().expect("graph_rstd mutex poisoned");
            let buf = guard.as_ref().ok_or_else(|| {
                InferError::Runtime("graph_rstd not initialized before AclGraph capture".into())
            })?;
            if needed_bytes > buf.byte_len() {
                return Err(InferError::Runtime(format!(
                    "rstd size {needed_bytes} exceeds frozen graph_rstd capacity {}",
                    buf.byte_len()
                )));
            }
            let sub = buf.subslice(0, needed_bytes)?;
            return Ok(TensorView::contiguous(
                sub,
                rstd_shape,
                velta_cann::DType::F32,
            )?);
        }

        let need_realloc = {
            let guard = self.rstd_scratch.lock().expect("rstd mutex poisoned");
            match guard.as_ref() {
                Some(buf) => buf.byte_len() < needed_bytes,
                None => true,
            }
        };
        if need_realloc {
            self.sync()?;
            let mut guard = self.rstd_scratch.lock().expect("rstd mutex poisoned");
            let cap = needed_bytes.max(GRAPH_RSTD_BYTES);
            *guard = Some(self.rt.alloc_device(cap)?);
        }
        let guard = self.rstd_scratch.lock().expect("rstd mutex poisoned");
        let sub = guard
            .as_ref()
            .expect("allocated above")
            .subslice(0, needed_bytes)?;
        Ok(TensorView::contiguous(
            sub,
            rstd_shape,
            velta_cann::DType::F32,
        )?)
    }

    fn shape_to_i64(shape: &[usize]) -> Vec<i64> {
        shape.iter().map(|&d| d as i64).collect()
    }
}

impl OpBackend for CannBackend {
    fn device_name(&self) -> String {
        format!("AscendNPU:{} ({:?})", self.rt.device_id(), self.compute_dtype)
    }

    fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    fn bind_thread(&self) -> InferResult<()> {
        self.rt.bind_current_thread()?;
        Ok(())
    }

    fn mem_info(&self) -> InferResult<(usize, usize)> {
        let info = self.rt.mem_info()?;
        Ok((info.free_bytes, info.total_bytes))
    }

    fn upload(&self, host: &HostTensor) -> InferResult<BackendTensor> {
        if self.capturing.load(Ordering::Acquire) {
            return Err(InferError::Runtime(
                "host-to-device upload is forbidden inside active AclGraph capture".into(),
            ));
        }
        let buf = self.alloc_temp_device(host.data.len())?;
        if !host.data.is_empty() {
            self.rt.h2d(&buf, &host.data)?;
        }
        let view =
            TensorView::contiguous(buf, Self::shape_to_i64(&host.shape), host.dtype.to_cann())?;
        Ok(BackendTensor::from_cann(
            view,
            host.shape.clone(),
            host.dtype,
            Layout::Dense,
        ))
    }

    fn prefer_nz_weights(&self) -> bool {
        self.enable_nz
            && self.has_trans_matmul_weight
            && (self.has_matmul_weight_nz || self.has_wqbm_nz)
    }

    fn supports_fp32_gdn(&self) -> bool {
        self.hardware_profile.supports_fp32_gdn_default
    }

    fn supports_native_fp8_block(&self) -> bool {
        // TODO(Stage B 950PR Day-1): wire native aclnnQuantMatmul/FP8 once 950 ABI headers are harvested.
        false
    }

    fn supports_native_mxfp4(&self) -> bool {
        matches!(self.hardware_profile.soc_family, SocFamily::Ascend950)
            && self.hardware_profile.has_mxfp4_quant_ops
    }

    fn upload_weight(&self, host: &HostTensor) -> InferResult<BackendTensor> {
        let buf = self.alloc_from_weight_arena(host.data.len())?;
        if !host.data.is_empty() {
            self.rt.h2d(&buf, &host.data)?;
        }
        let view =
            TensorView::contiguous(buf, Self::shape_to_i64(&host.shape), host.dtype.to_cann())?;
        Ok(BackendTensor::from_cann(
            view,
            host.shape.clone(),
            host.dtype,
            Layout::Dense,
        ))
    }

    fn upload_matmul_weight(&self, host_kn: &HostTensor) -> InferResult<BackendTensor> {
        if !self.should_pack_nz_shape(&host_kn.shape, host_kn.dtype) {
            return self.upload_weight(host_kn);
        }
        let nz_bytes = self.compute_nz_bytes(&host_kn.shape, host_kn.dtype);
        let buf = self.alloc_from_weight_arena(nz_bytes)?;
        if !host_kn.data.is_empty() {
            self.rt.h2d_at(&buf, 0, &host_kn.data)?;
        }
        let nd_view = TensorView::contiguous(
            buf.clone(),
            Self::shape_to_i64(&host_kn.shape),
            host_kn.dtype.to_cann(),
        )?;
        let res = self.with_ws(|ws| {
            self.rt
                .ops()
                .trans_matmul_weight(&nd_view, ws, self.rt.default_stream())
        });
        match res {
            Ok(()) => {
                self.sync()?;
                let nz_view = nd_view.with_format(Format::FractalNz);
                Ok(BackendTensor::from_cann(
                    nz_view,
                    host_kn.shape.clone(),
                    host_kn.dtype,
                    Layout::FractalNz,
                ))
            }
            Err(e) => {
                let flag = if matches!(host_kn.dtype, DType::I4 | DType::I8) {
                    &WARNED_NZ_QUANT_FALLBACK
                } else {
                    &WARNED_NZ_DENSE_FALLBACK
                };
                if !flag.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "[velta WARN] aclnnTransMatmulWeight failed for {:?} {:?} ({e}); keeping ND layout",
                        host_kn.dtype, host_kn.shape
                    );
                }
                // Re-upload clean ND bytes in case buffer was touched, keeping Layout::Dense.
                let _ = self.sync();
                if !host_kn.data.is_empty() {
                    self.rt.h2d_at(&buf, 0, &host_kn.data)?;
                }
                Ok(BackendTensor::from_cann(
                    nd_view,
                    host_kn.shape.clone(),
                    host_kn.dtype,
                    Layout::Dense,
                ))
            }
        }
    }

    fn alloc_weight(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        let bytes = dtype.byte_len(num_elems_of(shape));
        let buf = self.alloc_from_weight_arena(bytes)?;
        let view = TensorView::contiguous(buf, Self::shape_to_i64(shape), dtype.to_cann())?;
        Ok(BackendTensor::from_cann(
            view,
            shape.to_vec(),
            dtype,
            Layout::Dense,
        ))
    }

    fn alloc_matmul_weight(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        if !self.should_pack_nz_shape(shape, dtype) {
            return self.alloc_weight(shape, dtype);
        }
        let nz_bytes = self.compute_nz_bytes(shape, dtype);
        let buf = self.alloc_from_weight_arena(nz_bytes)?;
        let view = TensorView::contiguous(buf, Self::shape_to_i64(shape), dtype.to_cann())?;
        Ok(BackendTensor::from_cann(
            view,
            shape.to_vec(),
            dtype,
            Layout::Dense,
        ))
    }

    fn finalize_matmul_weight(&self, weight: BackendTensor) -> InferResult<BackendTensor> {
        if !self.should_pack_nz_shape(weight.shape(), weight.dtype()) {
            return Ok(weight);
        }
        let nd_view = weight.as_cann()?.clone();
        let res = self.with_ws(|ws| {
            self.rt
                .ops()
                .trans_matmul_weight(&nd_view, ws, self.rt.default_stream())
        });
        match res {
            Ok(()) => {
                self.sync()?;
                let nz_view = nd_view.with_format(Format::FractalNz);
                Ok(BackendTensor::from_cann(
                    nz_view,
                    weight.shape().to_vec(),
                    weight.dtype(),
                    Layout::FractalNz,
                ))
            }
            Err(e) => {
                let flag = if matches!(weight.dtype(), DType::I4 | DType::I8) {
                    &WARNED_NZ_QUANT_FALLBACK
                } else {
                    &WARNED_NZ_DENSE_FALLBACK
                };
                if !flag.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "[velta WARN] aclnnTransMatmulWeight failed for streamed {:?} {:?} ({e}); keeping ND layout",
                        weight.dtype(),
                        weight.shape()
                    );
                }
                let _ = self.sync();
                Ok(weight)
            }
        }
    }

    fn upload_into_slice(
        &self,
        dst: &BackendTensor,
        dst_offset_elems: usize,
        src: &HostTensor,
    ) -> InferResult<()> {
        if self.capturing.load(Ordering::Acquire) {
            return Err(InferError::Runtime(
                "upload_into_slice is forbidden inside active AclGraph capture".into(),
            ));
        }
        if dst.dtype() != src.dtype {
            return Err(InferError::DType(format!(
                "upload_into_slice dtype mismatch: {:?} vs {:?}",
                dst.dtype(),
                src.dtype
            )));
        }
        let elem_bytes = dst.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("upload_into_slice unsupported for packed I4".into())
        })?;
        self.rt
            .h2d_at(&dst.as_cann()?.buf, dst_offset_elems * elem_bytes, &src.data)?;
        Ok(())
    }

    fn download(&self, tensor: &BackendTensor) -> InferResult<HostTensor> {
        self.sync()?;
        let view = tensor.as_cann()?;
        let bytes = tensor.dtype().byte_len(tensor.num_elems());
        let mut host = vec![0u8; bytes];
        if bytes > 0 {
            self.rt.d2h(&mut host, &view.buf)?;
        }
        HostTensor::from_raw(tensor.shape().to_vec(), tensor.dtype(), host)
    }

    fn alloc(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        self.alloc_view(shape, dtype)
    }

    fn zeros(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        let out = self.alloc_view(shape, dtype)?;
        let view = out.as_cann()?;
        if view.buf.byte_len() > 0 {
            self.rt
                .memset_zero_async(&view.buf, self.rt.default_stream())?;
        }
        Ok(out)
    }

    fn copy_slice(
        &self,
        dst: &BackendTensor,
        dst_offset_elems: usize,
        src: &BackendTensor,
        src_offset_elems: usize,
        count_elems: usize,
    ) -> InferResult<()> {
        if count_elems == 0 {
            return Ok(());
        }
        let elem_bytes = dst.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("copy_slice unsupported for packed I4".into())
        })?;
        let byte_len = count_elems * elem_bytes;
        let dst_sub = dst
            .as_cann()?
            .buf
            .subslice(dst_offset_elems * elem_bytes, byte_len)?;
        let src_sub = src
            .as_cann()?
            .buf
            .subslice(src_offset_elems * elem_bytes, byte_len)?;
        self.rt
            .d2d_async(&dst_sub, &src_sub, self.rt.default_stream())?;
        Ok(())
    }

    fn copy_kv_cache_slot(
        &self,
        cache_bnsd: &BackendTensor,
        new_kv_bnsd: &BackendTensor,
        pos: usize,
    ) -> InferResult<()> {
        let cs = cache_bnsd.shape();
        let ns = new_kv_bnsd.shape();
        if cs.len() != 4 || ns.len() != 4 {
            return Err(InferError::Shape("copy_kv_cache_slot expects 4D BNSD".into()));
        }
        let (_b, n_kv, max_seq, head_dim) = (cs[0], cs[1], cs[2], cs[3]);
        let new_len = ns[2];
        if pos + new_len > max_seq || ns[1] != n_kv || ns[3] != head_dim {
            return Err(InferError::Shape(format!(
                "copy_kv_cache_slot out of bounds: cache={cs:?}, new={ns:?}, pos={pos}"
            )));
        }
        for h in 0..n_kv {
            let dst_off = (h * max_seq + pos) * head_dim;
            let src_off = h * new_len * head_dim;
            self.copy_slice(cache_bnsd, dst_off, new_kv_bnsd, src_off, new_len * head_dim)?;
        }
        Ok(())
    }

    fn reshape(&self, tensor: &BackendTensor, new_shape: &[usize]) -> InferResult<BackendTensor> {
        let reshaped = tensor.as_cann()?.reshape(Self::shape_to_i64(new_shape))?;
        Ok(BackendTensor::from_cann(
            reshaped,
            new_shape.to_vec(),
            tensor.dtype(),
            tensor.layout(),
        ))
    }

    fn slice_dim0(
        &self,
        tensor: &BackendTensor,
        start: usize,
        len: usize,
    ) -> InferResult<BackendTensor> {
        let sh = tensor.shape();
        if sh.is_empty() || start + len > sh[0] {
            return Err(InferError::Shape(format!(
                "slice_dim0 [{start}..+{len}] out of bounds for {sh:?}"
            )));
        }
        let elem_bytes = tensor.dtype().elem_size_bytes().ok_or_else(|| {
            InferError::DType("slice_dim0 unsupported for packed I4".into())
        })?;
        let inner: usize = sh[1..].iter().copied().product();
        let row_bytes = inner * elem_bytes;
        let sub_buf = tensor
            .as_cann()?
            .buf
            .subslice(start * row_bytes, len * row_bytes)?;
        let mut new_shape = sh.to_vec();
        new_shape[0] = len;
        let view = TensorView::contiguous(
            sub_buf,
            Self::shape_to_i64(&new_shape),
            tensor.dtype().to_cann(),
        )?;
        Ok(BackendTensor::from_cann(
            view,
            new_shape,
            tensor.dtype(),
            Layout::Dense,
        ))
    }

    fn transpose_bsnd_to_bnsd(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 4 {
            return Err(InferError::Shape(format!(
                "transpose_bsnd_to_bnsd expects 4D tensor, got {sh:?}"
            )));
        }
        let (b, s, n, d) = (sh[0], sh[1], sh[2], sh[3]);
        if s == 1 {
            return self.reshape(x, &[b, n, s, d]);
        }
        let dst = self.alloc_view(&[b, n, s, d], x.dtype())?;
        let src_view = x.as_cann()?;
        let strided = TensorView::with_strides(
            src_view.buf.clone(),
            vec![b as i64, n as i64, s as i64, d as i64],
            vec![(s * n * d) as i64, d as i64, (n * d) as i64, 1],
            x.dtype().to_cann(),
        )?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .inplace_copy(dst.as_cann().unwrap(), &strided, ws, self.rt.default_stream())
        })?;
        Ok(dst)
    }

    fn transpose_bnsd_to_bsnd(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 4 {
            return Err(InferError::Shape(format!(
                "transpose_bnsd_to_bsnd expects 4D tensor, got {sh:?}"
            )));
        }
        let (b, n, s, d) = (sh[0], sh[1], sh[2], sh[3]);
        if s == 1 {
            return self.reshape(x, &[b, s, n, d]);
        }
        let dst = self.alloc_view(&[b, s, n, d], x.dtype())?;
        let src_view = x.as_cann()?;
        let strided = TensorView::with_strides(
            src_view.buf.clone(),
            vec![b as i64, s as i64, n as i64, d as i64],
            vec![(n * s * d) as i64, d as i64, (s * d) as i64, 1],
            x.dtype().to_cann(),
        )?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .inplace_copy(dst.as_cann().unwrap(), &strided, ws, self.rt.default_stream())
        })?;
        Ok(dst)
    }

    fn split_interleaved_halves(
        &self,
        src: &BackendTensor,
        rows: usize,
        half_dim: usize,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let dtype = src.dtype();
        let elem_bytes = dtype.elem_size_bytes().ok_or_else(|| {
            InferError::DType("split_interleaved_halves unsupported for packed I4".into())
        })?;
        let needed_elems = rows
            .checked_mul(2)
            .and_then(|v| v.checked_mul(half_dim))
            .ok_or_else(|| InferError::Shape("split_interleaved_halves size overflow".into()))?;
        if src.num_elems() < needed_elems {
            return Err(InferError::Shape(format!(
                "split_interleaved_halves src has {} elems, need at least {needed_elems} (rows={rows}, half_dim={half_dim})",
                src.num_elems()
            )));
        }

        let src_view = src.as_cann()?;
        let src_buf = &src_view.buf;
        if rows == 1 && src_view.is_contiguous() {
            // Decode hot path (`rows == 1`): both halves are already contiguous in HBM —
            // return zero-copy `DeviceBuffer::subslice` views with ZERO `alloc_view` / `inplace_copy`!
            let half_bytes = half_dim * elem_bytes;
            let left_buf = src_buf.subslice(0, half_bytes)?;
            let right_buf = src_buf.subslice(half_bytes, half_bytes)?;
            let cann_dt = dtype.to_cann();
            let shape_i64 = vec![1i64, half_dim as i64];
            let left_view = TensorView::contiguous(left_buf, shape_i64.clone(), cann_dt)?;
            let right_view = TensorView::contiguous(right_buf, shape_i64, cann_dt)?;
            return Ok((
                BackendTensor::from_cann(left_view, vec![1, half_dim], dtype, Layout::Dense),
                BackendTensor::from_cann(right_view, vec![1, half_dim], dtype, Layout::Dense),
            ));
        }

        let left = self.alloc_view(&[rows, half_dim], dtype)?;
        let right = self.alloc_view(&[rows, half_dim], dtype)?;
        if rows == 0 || half_dim == 0 {
            return Ok((left, right));
        }
        let stride = (2 * half_dim) as i64;

        let left_src = TensorView::with_strides(
            src_buf.clone(),
            vec![rows as i64, half_dim as i64],
            vec![stride, 1],
            dtype.to_cann(),
        )?;
        let right_off_bytes = half_dim * elem_bytes;
        let right_sub = src_buf.subslice(right_off_bytes, src_buf.byte_len() - right_off_bytes)?;
        let right_src = TensorView::with_strides(
            right_sub,
            vec![rows as i64, half_dim as i64],
            vec![stride, 1],
            dtype.to_cann(),
        )?;

        let lv = left.as_cann()?;
        let rv = right.as_cann()?;
        self.with_ws(|ws| {
            let stream = self.rt.default_stream();
            self.rt.ops().inplace_copy(lv, &left_src, ws, stream)?;
            self.rt.ops().inplace_copy(rv, &right_src, ws, stream)
        })?;
        Ok((left, right))
    }

    fn split_qkv_columns(
        &self,
        src: &BackendTensor,
        seq_len: usize,
        key_dim: usize,
        value_dim: usize,
    ) -> InferResult<(BackendTensor, BackendTensor, BackendTensor)> {
        let dtype = src.dtype();
        let elem_bytes = dtype.elem_size_bytes().ok_or_else(|| {
            InferError::DType("split_qkv_columns unsupported for packed I4".into())
        })?;
        let total = 2usize
            .checked_mul(key_dim)
            .and_then(|v| v.checked_add(value_dim))
            .ok_or_else(|| InferError::Shape("split_qkv_columns dim overflow".into()))?;
        let needed_elems = seq_len
            .checked_mul(total)
            .ok_or_else(|| InferError::Shape("split_qkv_columns size overflow".into()))?;
        if src.num_elems() < needed_elems {
            return Err(InferError::Shape(format!(
                "split_qkv_columns src has {} elems, need at least {needed_elems} (seq_len={seq_len}, key_dim={key_dim}, value_dim={value_dim})",
                src.num_elems()
            )));
        }

        let src_view = src.as_cann()?;
        let src_buf = &src_view.buf;
        if seq_len == 1 && src_view.is_contiguous() {
            // Decode hot path (`seq_len == 1`): Q, K, V are contiguous slices of the single row —
            // return zero-copy `DeviceBuffer::subslice` views with ZERO `alloc_view` / `inplace_copy`!
            let key_bytes = key_dim * elem_bytes;
            let val_bytes = value_dim * elem_bytes;
            let q_buf = src_buf.subslice(0, key_bytes)?;
            let k_buf = src_buf.subslice(key_bytes, key_bytes)?;
            let v_buf = src_buf.subslice(2 * key_bytes, val_bytes)?;
            let cann_dt = dtype.to_cann();
            let q_view = TensorView::contiguous(q_buf, vec![1, key_dim as i64], cann_dt)?;
            let k_view = TensorView::contiguous(k_buf, vec![1, key_dim as i64], cann_dt)?;
            let v_view = TensorView::contiguous(v_buf, vec![1, value_dim as i64], cann_dt)?;
            return Ok((
                BackendTensor::from_cann(q_view, vec![1, key_dim], dtype, Layout::Dense),
                BackendTensor::from_cann(k_view, vec![1, key_dim], dtype, Layout::Dense),
                BackendTensor::from_cann(v_view, vec![1, value_dim], dtype, Layout::Dense),
            ));
        }

        let q = self.alloc_view(&[seq_len, key_dim], dtype)?;
        let k = self.alloc_view(&[seq_len, key_dim], dtype)?;
        let v = self.alloc_view(&[seq_len, value_dim], dtype)?;
        if seq_len == 0 {
            return Ok((q, k, v));
        }

        let q_view = TensorView::with_strides(
            src_buf.clone(),
            vec![seq_len as i64, key_dim as i64],
            vec![total as i64, 1],
            dtype.to_cann(),
        )?;
        let k_off = key_dim * elem_bytes;
        let k_view = TensorView::with_strides(
            src_buf.subslice(k_off, src_buf.byte_len() - k_off)?,
            vec![seq_len as i64, key_dim as i64],
            vec![total as i64, 1],
            dtype.to_cann(),
        )?;
        let v_off = 2 * key_dim * elem_bytes;
        let v_view = TensorView::with_strides(
            src_buf.subslice(v_off, src_buf.byte_len() - v_off)?,
            vec![seq_len as i64, value_dim as i64],
            vec![total as i64, 1],
            dtype.to_cann(),
        )?;

        let qv = q.as_cann()?;
        let kv = k.as_cann()?;
        let vv = v.as_cann()?;
        self.with_ws(|ws| {
            let stream = self.rt.default_stream();
            self.rt.ops().inplace_copy(qv, &q_view, ws, stream)?;
            self.rt.ops().inplace_copy(kv, &k_view, ws, stream)?;
            self.rt.ops().inplace_copy(vv, &v_view, ws, stream)
        })?;
        Ok((q, k, v))
    }

    fn sync(&self) -> InferResult<()> {
        self.transfer_stream.synchronize()?;
        self.rt.default_stream().synchronize()?;
        if !self.capturing.load(Ordering::Acquire) {
            {
                let mut guard = self
                    .inflight_bufs
                    .lock()
                    .expect("inflight_bufs mutex poisoned");
                guard.drain_after_sync();
            }
            {
                let mut pguard = self
                    .inflight_pinned
                    .lock()
                    .expect("inflight_pinned mutex poisoned");
                pguard.clear();
            }
            if let Ok(mut slots) = self.staging_pool.lock() {
                for slot in slots.iter_mut() {
                    slot.compute_pending = false;
                }
            }
        }
        Ok(())
    }

    fn embedding(
        &self,
        weight: &BackendTensor,
        indices: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let hidden = weight.shape()[1];
        let mut out_shape = indices.shape().to_vec();
        out_shape.push(hidden);
        let out = self.alloc_view(&out_shape, weight.dtype())?;
        let wv = weight.as_cann()?;
        let iv = indices.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| self.rt.ops().embedding(wv, iv, ov, ws, self.rt.default_stream()))?;
        Ok(out)
    }

    fn rms_norm(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        eps: f64,
    ) -> InferResult<BackendTensor> {
        let out = self.alloc_view(x.shape(), x.dtype())?;
        let rstd = self.get_rstd_view(x.shape())?;
        let xv = x.as_cann()?;
        let wv = weight.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .rms_norm(xv, wv, eps, ov, &rstd, ws, self.rt.default_stream())
        })?;
        Ok(out)
    }

    fn add_rms_norm(
        &self,
        x1: &BackendTensor,
        x2: &BackendTensor,
        weight: &BackendTensor,
        eps: f64,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let y_out = self.alloc_view(x1.shape(), x1.dtype())?;
        let x_out = self.alloc_view(x1.shape(), x1.dtype())?;
        let rstd = self.get_rstd_view(x1.shape())?;
        let x1v = x1.as_cann()?;
        let x2v = x2.as_cann()?;
        let wv = weight.as_cann()?;
        let yv = y_out.as_cann()?;
        let xov = x_out.as_cann()?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .add_rms_norm(x1v, x2v, wv, eps, yv, &rstd, xov, ws, self.rt.default_stream())
        })?;
        Ok((y_out, x_out))
    }

    fn rope(
        &self,
        x_bsnd: &BackendTensor,
        cos: &BackendTensor,
        sin: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        let xsh = x_bsnd.shape();
        let rotary_dim = cos.shape()[3];
        let (b, s, n, d) = (xsh[0], xsh[1], xsh[2], xsh[3]);
        if rotary_dim == d {
            let out = self.alloc_view(xsh, x_bsnd.dtype())?;
            let xv = x_bsnd.as_cann()?;
            let cv = cos.as_cann()?;
            let sv = sin.as_cann()?;
            let ov = out.as_cann()?;
            self.with_ws(|ws| {
                self.rt
                    .ops()
                    .rotary_pos_emb(xv, cv, sv, 0, ov, ws, self.rt.default_stream())
            })?;
            return Ok(out);
        }

        let out = self.alloc_view(xsh, x_bsnd.dtype())?;
        self.rt
            .d2d_async(&out.as_cann()?.buf, &x_bsnd.as_cann()?.buf, self.rt.default_stream())?;

        let rot_shape = [b, s, n, rotary_dim];
        let x_rot = self.alloc_view(&rot_shape, x_bsnd.dtype())?;
        let y_rot = self.alloc_view(&rot_shape, x_bsnd.dtype())?;
        let strided_in = TensorView::with_strides(
            x_bsnd.as_cann()?.buf.clone(),
            Self::shape_to_i64(&rot_shape),
            vec![(s * n * d) as i64, (n * d) as i64, d as i64, 1],
            x_bsnd.dtype().to_cann(),
        )?;

        let xrv = x_rot.as_cann()?;
        let yrv = y_rot.as_cann()?;
        let cv = cos.as_cann()?;
        let sv = sin.as_cann()?;
        self.with_ws(|ws| {
            let stream = self.rt.default_stream();
            self.rt.ops().inplace_copy(xrv, &strided_in, ws, stream)?;
            self.rt
                .ops()
                .rotary_pos_emb(xrv, cv, sv, 0, yrv, ws, stream)
        })?;

        let mode = PARTIAL_ROPE_STRIDED_DST.load(Ordering::Relaxed);
        let capturing = self.capturing.load(Ordering::Acquire);
        // Never probe an unverified strided destination (`mode == 0`) inside active AclGraph capture;
        // only use strided inplace_copy inside capture after eager verification cached `mode == 1`.
        if mode == 1 || (mode == 0 && !capturing) {
            let strided_out = TensorView::with_strides(
                out.as_cann()?.buf.clone(),
                Self::shape_to_i64(&rot_shape),
                vec![(s * n * d) as i64, (n * d) as i64, d as i64, 1],
                x_bsnd.dtype().to_cann(),
            )?;
            let copy_res = self.with_ws(|ws| {
                self.rt
                    .ops()
                    .inplace_copy(&strided_out, yrv, ws, self.rt.default_stream())
            });
            // On the one-time unprobed eager call (`mode == 0 && !capturing`), sync once to catch
            // asynchronous AI Core errors on strided destinations before caching `mode = 1`.
            // Subsequent calls (`mode == 1`) stay 100% async with zero stream sync.
            let probe_res = if mode == 0 && !capturing {
                copy_res.and_then(|()| self.sync())
            } else {
                copy_res
            };
            match probe_res {
                Ok(()) => {
                    if mode == 0 && !capturing {
                        PARTIAL_ROPE_STRIDED_DST.store(1, Ordering::Relaxed);
                    }
                    return Ok(out);
                }
                Err(e) if mode == 0 && !capturing => {
                    PARTIAL_ROPE_STRIDED_DST.store(2, Ordering::Relaxed);
                    eprintln!(
                        "[velta INFO] partial RoPE strided aclnnInplaceCopy dst unsupported ({e}); falling back to d2d_async loop"
                    );
                    // Refresh `out` from `x_bsnd` in case the failed strided probe partially touched it.
                    self.rt.d2d_async(
                        &out.as_cann()?.buf,
                        &x_bsnd.as_cann()?.buf,
                        self.rt.default_stream(),
                    )?;
                }
                Err(e) => return Err(e),
            }
        }

        let total_heads = b * s * n;
        for h_idx in 0..total_heads {
            self.copy_slice(&out, h_idx * d, &y_rot, h_idx * rotary_dim, rotary_dim)?;
        }
        Ok(out)
    }

    fn linear(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let xsh = x.shape();
        let wsh = weight_kn.shape();
        let k = *xsh.last().unwrap();
        let n = wsh[1];
        let m = x.num_elems() / k;

        let x2d = x.as_cann()?.reshape(vec![m as i64, k as i64])?;
        let out2d = self.alloc_view(&[m, n], x.dtype())?;
        let wv = weight_kn.as_cann()?;
        let ov = out2d.as_cann()?;
        let bv = bias.map(|b| b.as_cann()).transpose()?;

        let use_nz = weight_kn.layout() == Layout::FractalNz && self.has_matmul_weight_nz;
        self.with_ws(|ws| {
            let stream = self.rt.default_stream();
            if use_nz {
                self.rt.ops().matmul_weight_nz(&x2d, wv, ov, 0, ws, stream)?;
            } else {
                self.rt.ops().mm(&x2d, wv, ov, 0, ws, stream)?;
            }
            if let Some(b) = bv {
                self.rt.ops().inplace_add(ov, b, 1.0, ws, stream)?;
            }
            Ok(())
        })?;

        let mut out_shape = xsh[..xsh.len() - 1].to_vec();
        out_shape.push(n);
        self.reshape(&out2d, &out_shape)
    }

    fn linear_nt(&self, a: &BackendTensor, b_nk: &BackendTensor) -> InferResult<BackendTensor> {
        let ash = a.shape();
        let bsh = b_nk.shape();
        if ash.len() != 2 || bsh.len() != 2 {
            return Err(InferError::Shape(format!(
                "linear_nt requires 2D tensors a=[M, K] and b_nk=[N, K], got a={ash:?}, b_nk={bsh:?}"
            )));
        }
        let (m, k) = (ash[0], ash[1]);
        let (n, bk) = (bsh[0], bsh[1]);
        if k != bk {
            return Err(InferError::Shape(format!(
                "linear_nt K mismatch: a={ash:?}, b_nk={bsh:?}"
            )));
        }
        if a.dtype() != b_nk.dtype() {
            return Err(InferError::DType(format!(
                "linear_nt dtype mismatch: a={:?} vs b_nk={:?}",
                a.dtype(),
                b_nk.dtype()
            )));
        }
        if !matches!(a.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            return Err(InferError::DType(format!(
                "linear_nt requires floating-point dtype (F32/F16/BF16), got {:?}",
                a.dtype()
            )));
        }
        if a.layout() != Layout::Dense {
            return Err(InferError::Shape(format!(
                "linear_nt requires ND Layout::Dense a, got {:?}",
                a.layout()
            )));
        }
        if b_nk.layout() != Layout::Dense {
            return Err(InferError::Shape(format!(
                "linear_nt requires ND Layout::Dense b_nk, got {:?}",
                b_nk.layout()
            )));
        }

        let av = a.as_cann()?;
        let bv = b_nk.as_cann()?;
        if !av.is_contiguous() {
            return Err(InferError::Shape(format!(
                "linear_nt requires contiguous a, got shape={:?}, strides={:?}",
                av.shape, av.strides
            )));
        }
        if !bv.is_contiguous() {
            return Err(InferError::Shape(format!(
                "linear_nt requires contiguous b_nk, got shape={:?}, strides={:?}",
                bv.shape, bv.strides
            )));
        }
        if m == 0 || k == 0 || n == 0 {
            return self.zeros(&[m, n], a.dtype());
        }

        // Zero-copy 2D transpose view: `[N, K]` strides `[K, 1]` -> `[K, N]` strides `[1, K]`.
        let bt = bv.transpose_2d()?;
        let out = self.alloc_view(&[m, n], a.dtype())?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| self.rt.ops().mm(av, &bt, ov, 0, ws, self.rt.default_stream()))?;
        Ok(out)
    }

    fn linear_w4a16(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale: &BackendTensor,
        offset: Option<&BackendTensor>,
        group_size: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let xsh = x.shape();
        let wsh = weight_kn.shape();
        let k = *xsh.last().unwrap();
        let n = wsh[1];
        let m = x.num_elems() / k;

        let x2d = x.as_cann()?.reshape(vec![m as i64, k as i64])?;
        let out2d = self.alloc_view(&[m, n], x.dtype())?;
        let wv = weight_kn.as_cann()?;
        // CANN 9.2.1 `CheckAntiquantGroupSize` requires `antiquantGroupSize <= k - 1`;
        // when a single group spans the full `k` dim (`group_size >= k`), use per-channel (`0`)
        // with 1D `[n]` scale/offset descriptors.
        let eff_group_size: i32 = if group_size == 0 || group_size >= k {
            0
        } else {
            group_size as i32
        };
        let sv_owned;
        let sv = if eff_group_size == 0 && scale.shape().len() == 2 && scale.shape()[0] == 1 {
            sv_owned = scale.as_cann()?.reshape(vec![n as i64])?;
            &sv_owned
        } else {
            scale.as_cann()?
        };
        let ov_owned;
        let ov = match offset {
            Some(o) if eff_group_size == 0 && o.shape().len() == 2 && o.shape()[0] == 1 => {
                ov_owned = o.as_cann()?.reshape(vec![n as i64])?;
                Some(&ov_owned)
            }
            Some(o) => Some(o.as_cann()?),
            None => None,
        };
        let bv = bias.map(|b| b.as_cann()).transpose()?;
        let outv = out2d.as_cann()?;

        let use_nz = weight_kn.layout() == Layout::FractalNz && self.has_wqbm_nz;
        self.with_ws(|ws| {
            let stream = self.rt.default_stream();
            if use_nz {
                self.rt.ops().weight_quant_batch_matmul_nz(
                    &x2d,
                    wv,
                    sv,
                    ov,
                    bv,
                    eff_group_size,
                    outv,
                    ws,
                    stream,
                )
            } else if self.has_wqbm_v3 {
                self.rt.ops().weight_quant_batch_matmul_v3(
                    &x2d,
                    wv,
                    sv,
                    ov,
                    None,
                    None,
                    bv,
                    eff_group_size,
                    0,
                    outv,
                    ws,
                    stream,
                )
            } else {
                self.rt.ops().weight_quant_batch_matmul_v2(
                    &x2d,
                    wv,
                    sv,
                    ov,
                    None,
                    None,
                    bv,
                    eff_group_size,
                    outv,
                    ws,
                    stream,
                )
            }
        })?;

        let mut out_shape = xsh[..xsh.len() - 1].to_vec();
        out_shape.push(n);
        self.reshape(&out2d, &out_shape)
    }

    fn linear_fp8_block(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale_kn: &BackendTensor,
        block_k: usize,
        block_n: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        // Safe dual-generation dispatch: dequantize FP8 block weights into compute dtype on
        // Ascend 910B4 (or until 950PR native block-FP8 kernel ABI is verified on silicon).
        if !WARNED_FP8_FALLBACK.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[velta INFO] linear_fp8_block using safe dequant->dense fallback on {} (soc_family={})",
                self.device_name(),
                self.hardware_profile.soc_family
            );
        }
        let xsh = x.shape();
        let wsh = weight_kn.shape();
        let ssh = scale_kn.shape();
        if xsh.is_empty() || wsh.len() != 2 || ssh.len() != 2 || block_k == 0 || block_n == 0 {
            return Err(InferError::Shape(format!(
                "linear_fp8_block invalid shapes x={xsh:?}, w={wsh:?}, scale={ssh:?}, block=({block_k},{block_n})"
            )));
        }
        if weight_kn.dtype() != DType::F8E4M3FN {
            return Err(InferError::DType(format!(
                "linear_fp8_block requires F8E4M3FN weight, got {:?}",
                weight_kn.dtype()
            )));
        }
        let (k, n) = (wsh[0], wsh[1]);
        if *xsh.last().unwrap() != k {
            return Err(InferError::Shape(format!(
                "linear_fp8_block x last dim != K ({xsh:?} vs {wsh:?})"
            )));
        }
        let expected_scale = [k.div_ceil(block_k), n.div_ceil(block_n)];
        if ssh != expected_scale {
            return Err(InferError::Shape(format!(
                "linear_fp8_block scale shape {ssh:?} != expected {expected_scale:?}"
            )));
        }
        let w_host = self.download(weight_kn)?;
        let s_host = self.download(scale_kn)?;
        let deq = crate::weights::quant::dequantize_fp8_block_kn(&w_host, &s_host, block_k, block_n)?;
        let w_dense = self.upload(&HostTensor::from_f32(vec![k, n], &deq, x.dtype())?)?;
        self.linear(x, &w_dense, bias)
    }

    fn linear_mxfp4(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale_kn: &BackendTensor,
        group_size: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let xsh = x.shape();
        let wsh = weight_kn.shape();
        let ssh = scale_kn.shape();
        if xsh.is_empty() || wsh.len() != 2 || ssh.len() != 2 || group_size == 0 {
            return Err(InferError::Shape(format!(
                "linear_mxfp4 invalid shapes x={xsh:?}, w={wsh:?}, scale={ssh:?}, group_size={group_size}"
            )));
        }
        if weight_kn.dtype() != DType::F4E2M1 {
            return Err(InferError::DType(format!(
                "linear_mxfp4 requires F4E2M1 weight, got {:?}",
                weight_kn.dtype()
            )));
        }
        if !matches!(scale_kn.dtype(), DType::F8E8M0 | DType::U8) {
            return Err(InferError::DType(format!(
                "linear_mxfp4 requires F8E8M0 or U8 scale, got {:?}",
                scale_kn.dtype()
            )));
        }
        let (k, n) = (wsh[0], wsh[1]);
        if *xsh.last().unwrap() != k || !k.is_multiple_of(group_size) || !(k * n).is_multiple_of(2) {
            return Err(InferError::Shape(format!(
                "linear_mxfp4 mismatched dims x={xsh:?}, w={wsh:?}, group_size={group_size}"
            )));
        }
        let expected_scale = [k / group_size, n];
        if ssh != expected_scale {
            return Err(InferError::Shape(format!(
                "linear_mxfp4 scale shape {ssh:?} != expected {expected_scale:?}"
            )));
        }
        let m = x.num_elems() / k;

        // On Ascend 950PR, try native CANN `aclnnWeightQuantBatchMatmulV2` with F4E2M1 + F8E8M0 first!
        if matches!(self.hardware_profile.soc_family, SocFamily::Ascend950) {
            let x2d = self.reshape(x, &[m, k])?;
            let out2d = self.alloc_view(&[m, n], x.dtype())?;
            let xv = x2d.as_cann()?;
            let wv = weight_kn.as_cann()?;
            let sv = scale_kn.as_cann()?;
            let bv = bias.map(|b| b.as_cann()).transpose()?;
            let outv = out2d.as_cann()?;
            let native_res = self.with_ws(|ws| {
                self.rt.ops().weight_quant_batch_matmul_v2(
                    xv,
                    wv,
                    sv,
                    None,
                    None,
                    None,
                    bv,
                    group_size as i32,
                    outv,
                    ws,
                    self.rt.default_stream(),
                )
            });
            if native_res.is_ok() {
                let mut out_shape = xsh[..xsh.len() - 1].to_vec();
                out_shape.push(n);
                return self.reshape(&out2d, &out_shape);
            }
        }

        if !WARNED_MXFP4_FALLBACK.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[velta INFO] linear_mxfp4 using safe dequant->dense fallback on {} (soc_family={})",
                self.device_name(),
                self.hardware_profile.soc_family
            );
        }
        let w_host = self.download(weight_kn)?;
        let s_host = self.download(scale_kn)?;
        let deq = crate::weights::quant::dequantize_mxfp4_kn(&w_host, &s_host, group_size)?;
        let w_dense = self.upload(&HostTensor::from_f32(vec![k, n], &deq, x.dtype())?)?;
        self.linear(x, &w_dense, bias)
    }

    fn silu(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let out = self.alloc_view(x.shape(), x.dtype())?;
        let xv = x.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| self.rt.ops().silu(xv, ov, ws, self.rt.default_stream()))?;
        Ok(out)
    }

    fn swiglu(&self, gate_up: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = gate_up.shape();
        if sh.len() < 2 {
            return Err(InferError::Shape(format!(
                "swiglu requires rank >= 2, got {sh:?}"
            )));
        }
        let last = *sh.last().unwrap();
        if last == 0 || !last.is_multiple_of(2) {
            return Err(InferError::Shape(format!(
                "swiglu requires positive even last dim, got {sh:?}"
            )));
        }
        let xv = gate_up.as_cann()?;
        if !xv.is_contiguous() {
            return Err(InferError::Shape(format!(
                "swiglu requires contiguous gate_up, got shape={:?}, strides={:?}",
                xv.shape, xv.strides
            )));
        }
        let inter = last / 2;
        let mut out_shape = sh[..sh.len() - 1].to_vec();
        out_shape.push(inter);
        if gate_up.num_elems() == 0 {
            return self.alloc_view(&out_shape, gate_up.dtype());
        }

        let mode = SWIGLU_MODE.load(Ordering::Relaxed);
        let capturing = self.capturing.load(Ordering::Acquire);
        if self.has_swi_glu && (mode == 1 || (mode == 0 && !capturing)) {
            let out = self.alloc_view(&out_shape, gate_up.dtype())?;
            let ov = out.as_cann()?;
            let call_res = self.with_ws(|ws| {
                self.rt
                    .ops()
                    .swi_glu(xv, -1, ov, ws, self.rt.default_stream())
            });
            let probe_res = if mode == 0 && !capturing {
                call_res.and_then(|()| self.sync())
            } else {
                call_res
            };
            match probe_res {
                Ok(()) => {
                    if mode == 0 && !capturing {
                        SWIGLU_MODE.store(1, Ordering::Relaxed);
                    }
                    return Ok(out);
                }
                Err(e) if mode == 0 && !capturing => {
                    SWIGLU_MODE.store(2, Ordering::Relaxed);
                    eprintln!(
                        "[velta INFO] aclnnSwiGlu unsupported ({e}); falling back to split+silu+mul"
                    );
                }
                Err(e) => return Err(e),
            }
        }

        let rows = gate_up.num_elems() / last;
        let x2d = self.reshape(gate_up, &[rows, last])?;
        let (gate, up) = self.split_interleaved_halves(&x2d, rows, inter)?;
        let act = self.silu(&gate)?;
        let prod = self.mul(&act, &up)?;
        self.reshape(&prod, &out_shape)
    }

    fn grouped_linear_into(
        &self,
        xs: &[BackendTensor],
        weights: &[&LinearWeight],
        outs: &[BackendTensor],
    ) -> InferResult<bool> {
        if xs.len() != weights.len() || xs.len() != outs.len() {
            return Err(InferError::Shape(format!(
                "grouped_linear_into list length mismatch: xs={}, weights={}, outs={}",
                xs.len(),
                weights.len(),
                outs.len()
            )));
        }
        if xs.is_empty() || self.capturing.load(Ordering::Acquire) {
            return Ok(false);
        }

        match weights[0] {
            LinearWeight::QuantW4A16(first_q) => {
                let layout = first_q.weight_kn.layout();
                let (use_nz, mode_atomic, op_label) = match layout {
                    Layout::FractalNz if self.has_grouped_matmul_weight_nz => (
                        true,
                        &GROUPED_W4A16_NZ_MODE,
                        "aclnnGroupedMatmulWeightNz (W4A16 NZ)",
                    ),
                    Layout::Dense if self.has_grouped_matmul_v4 => (
                        false,
                        &GROUPED_W4A16_ND_MODE,
                        "aclnnGroupedMatmulV4 (W4A16 ND)",
                    ),
                    _ => return Ok(false),
                };
                let mode = mode_atomic.load(Ordering::Relaxed);
                if mode == 2 {
                    return Ok(false);
                }
                let k = first_q.in_features;
                let group_size = first_q.group_size;
                let has_offset = first_q.offset.is_some();
                let has_bias = first_q.bias.is_some();
                let w_dtype = first_q.weight_kn.dtype();
                let s_dtype = first_q.scale.dtype();

                for ((x, w), out) in xs.iter().zip(weights.iter()).zip(outs.iter()) {
                    let LinearWeight::QuantW4A16(q) = w else {
                        return Ok(false);
                    };
                    if q.weight_kn.layout() != layout
                        || q.group_size != group_size
                        || q.offset.is_some() != has_offset
                        || q.bias.is_some() != has_bias
                        || q.in_features != k
                        || q.weight_kn.dtype() != w_dtype
                        || q.scale.dtype() != s_dtype
                    {
                        return Ok(false);
                    }
                    let xsh = x.shape();
                    let osh = out.shape();
                    if xsh.len() != 2
                        || osh.len() != 2
                        || xsh[0] == 0
                        || xsh[1] != k
                        || osh[0] != xsh[0]
                        || osh[1] != q.out_features
                        || x.dtype() != self.compute_dtype
                        || out.dtype() != self.compute_dtype
                    {
                        return Ok(false);
                    }
                    if !x.as_cann()?.is_contiguous() || !out.as_cann()?.is_contiguous() {
                        return Ok(false);
                    }
                }

                let eff_group_size: i64 = if group_size == 0 || group_size >= k {
                    0
                } else {
                    group_size as i64
                };
                // CANN 9.2.1 `CheckGroupedMatmulAntiQuant` requires non-null `antiquantOffset`
                // for A16W4 (`DType::I4`) even when quantization is symmetric (`offset == None`).
                // Reuse a single cached zero-filled tensor per `(scale_shape, scale_dtype)` (~192 KiB total).
                let synth_zero_offset = !has_offset && w_dtype == DType::I4;

                for start in (0..xs.len()).step_by(GROUPED_MATMUL_MAX_LIST) {
                    let end = (start + GROUPED_MATMUL_MAX_LIST).min(xs.len());
                    let chunk_len = end - start;
                    let mut x_views = Vec::with_capacity(chunk_len);
                    let mut w_views = Vec::with_capacity(chunk_len);
                    let mut out_views = Vec::with_capacity(chunk_len);
                    let mut scale_views = Vec::with_capacity(chunk_len);
                    let mut offset_views =
                        (has_offset || synth_zero_offset).then(|| Vec::with_capacity(chunk_len));
                    let mut bias_views = has_bias.then(|| Vec::with_capacity(chunk_len));

                    for idx in start..end {
                        let LinearWeight::QuantW4A16(q) = weights[idx] else {
                            unreachable!("homogeneity pre-checked");
                        };
                        x_views.push(xs[idx].as_cann()?.clone());
                        w_views.push(q.weight_kn.as_cann()?.clone());
                        out_views.push(outs[idx].as_cann()?.clone());

                        let sv = if eff_group_size == 0
                            && q.scale.shape().len() == 2
                            && q.scale.shape()[0] == 1
                        {
                            q.scale.as_cann()?.reshape(vec![q.out_features as i64])?
                        } else {
                            q.scale.as_cann()?.clone()
                        };
                        let sv_shape = sv.shape.clone();
                        scale_views.push(sv);

                        if let Some(ref mut ovs) = offset_views {
                            if has_offset {
                                let o = q.offset.as_ref().expect("has_offset pre-checked");
                                let ov = if eff_group_size == 0
                                    && o.shape().len() == 2
                                    && o.shape()[0] == 1
                                {
                                    o.as_cann()?.reshape(vec![q.out_features as i64])?
                                } else {
                                    o.as_cann()?.clone()
                                };
                                ovs.push(ov);
                            } else {
                                ovs.push(self.get_zero_antiquant_offset(&sv_shape, s_dtype)?);
                            }
                        }
                        if let Some(ref mut bvs) = bias_views {
                            let b = q.bias.as_ref().expect("has_bias pre-checked");
                            bvs.push(b.as_cann()?.clone());
                        }
                    }

                    let call_res = self.with_ws(|ws| {
                        let stream = self.rt.default_stream();
                        if use_nz {
                            self.rt.ops().grouped_matmul_weight_nz(
                                &x_views,
                                &w_views,
                                bias_views.as_deref(),
                                Some(&scale_views),
                                offset_views.as_deref(),
                                None,
                                0,
                                -1,
                                0,
                                0,
                                eff_group_size,
                                &out_views,
                                ws,
                                stream,
                            )
                        } else {
                            self.rt.ops().grouped_matmul_v4(
                                &x_views,
                                &w_views,
                                bias_views.as_deref(),
                                Some(&scale_views),
                                offset_views.as_deref(),
                                None,
                                0,
                                -1,
                                0,
                                0,
                                &out_views,
                                ws,
                                stream,
                            )
                        }
                    });
                    let probe_res = if mode == 0 {
                        call_res.and_then(|()| self.sync())
                    } else {
                        call_res
                    };
                    match probe_res {
                        Ok(()) => {}
                        Err(e) if mode == 0 => {
                            mode_atomic.store(2, Ordering::Relaxed);
                            eprintln!(
                                "[velta INFO] {op_label} unsupported ({e}); falling back to per-expert path"
                            );
                            return Ok(false);
                        }
                        Err(e) => return Err(e),
                    }
                }

                if mode == 0 && mode_atomic.swap(1, Ordering::Relaxed) == 0 {
                    eprintln!("[velta] {op_label} active for MoE experts!");
                }
                Ok(true)
            }
            LinearWeight::Dense(first_d) => {
                let layout = first_d.weight_kn.layout();
                let (use_nz, mode_atomic, op_label) = match layout {
                    Layout::FractalNz if self.has_grouped_matmul_weight_nz => (
                        true,
                        &GROUPED_DENSE_NZ_MODE,
                        "aclnnGroupedMatmulWeightNz (Dense NZ)",
                    ),
                    Layout::Dense if self.has_grouped_matmul_v4 => (
                        false,
                        &GROUPED_DENSE_ND_MODE,
                        "aclnnGroupedMatmulV4 (Dense ND)",
                    ),
                    _ => return Ok(false),
                };
                let mode = mode_atomic.load(Ordering::Relaxed);
                if mode == 2 {
                    return Ok(false);
                }
                let has_bias = first_d.bias.is_some();

                for ((x, w), out) in xs.iter().zip(weights.iter()).zip(outs.iter()) {
                    let LinearWeight::Dense(d) = w else {
                        return Ok(false);
                    };
                    if d.weight_kn.layout() != layout
                        || d.bias.is_some() != has_bias
                        || d.weight_kn.dtype() != self.compute_dtype
                    {
                        return Ok(false);
                    }
                    let xsh = x.shape();
                    let osh = out.shape();
                    if xsh.len() != 2
                        || osh.len() != 2
                        || xsh[0] == 0
                        || xsh[1] != d.in_features
                        || osh[0] != xsh[0]
                        || osh[1] != d.out_features
                        || x.dtype() != self.compute_dtype
                        || out.dtype() != self.compute_dtype
                    {
                        return Ok(false);
                    }
                    if !x.as_cann()?.is_contiguous() || !out.as_cann()?.is_contiguous() {
                        return Ok(false);
                    }
                }

                for start in (0..xs.len()).step_by(GROUPED_MATMUL_MAX_LIST) {
                    let end = (start + GROUPED_MATMUL_MAX_LIST).min(xs.len());
                    let chunk_len = end - start;
                    let mut x_views = Vec::with_capacity(chunk_len);
                    let mut w_views = Vec::with_capacity(chunk_len);
                    let mut out_views = Vec::with_capacity(chunk_len);
                    let mut bias_views = has_bias.then(|| Vec::with_capacity(chunk_len));

                    for idx in start..end {
                        let LinearWeight::Dense(d) = weights[idx] else {
                            unreachable!("homogeneity pre-checked");
                        };
                        x_views.push(xs[idx].as_cann()?.clone());
                        w_views.push(d.weight_kn.as_cann()?.clone());
                        out_views.push(outs[idx].as_cann()?.clone());
                        if let Some(ref mut bvs) = bias_views {
                            let b = d.bias.as_ref().expect("has_bias pre-checked");
                            bvs.push(b.as_cann()?.clone());
                        }
                    }

                    let call_res = self.with_ws(|ws| {
                        let stream = self.rt.default_stream();
                        if use_nz {
                            self.rt.ops().grouped_matmul_weight_nz(
                                &x_views,
                                &w_views,
                                bias_views.as_deref(),
                                None,
                                None,
                                None,
                                0,
                                -1,
                                0,
                                0,
                                0,
                                &out_views,
                                ws,
                                stream,
                            )
                        } else {
                            self.rt.ops().grouped_matmul_v4(
                                &x_views,
                                &w_views,
                                bias_views.as_deref(),
                                None,
                                None,
                                None,
                                0,
                                -1,
                                0,
                                0,
                                &out_views,
                                ws,
                                stream,
                            )
                        }
                    });
                    let probe_res = if mode == 0 {
                        call_res.and_then(|()| self.sync())
                    } else {
                        call_res
                    };
                    match probe_res {
                        Ok(()) => {}
                        Err(e) if mode == 0 => {
                            mode_atomic.store(2, Ordering::Relaxed);
                            eprintln!(
                                "[velta INFO] {op_label} unsupported ({e}); falling back to per-expert path"
                            );
                            return Ok(false);
                        }
                        Err(e) => return Err(e),
                    }
                }

                if mode == 0 && mode_atomic.swap(1, Ordering::Relaxed) == 0 {
                    eprintln!("[velta] {op_label} active for MoE experts!");
                }
                Ok(true)
            }
            LinearWeight::Fp8Block(_) | LinearWeight::Mxfp4(_) => Ok(false),
        }
    }

    fn sigmoid(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let out = self.alloc_view(x.shape(), x.dtype())?;
        let xv = x.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| self.rt.ops().sigmoid(xv, ov, ws, self.rt.default_stream()))?;
        Ok(out)
    }

    fn softplus(&self, x: &BackendTensor, beta: f32, threshold: f32) -> InferResult<BackendTensor> {
        let out = self.alloc_view(x.shape(), x.dtype())?;
        let xv = x.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .softplus(xv, beta, threshold, ov, ws, self.rt.default_stream())
        })?;
        Ok(out)
    }

    fn exp(&self, x: &BackendTensor) -> InferResult<BackendTensor> {
        let out = self.alloc_view(x.shape(), x.dtype())?;
        let xv = x.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| self.rt.ops().exp(xv, ov, ws, self.rt.default_stream()))?;
        Ok(out)
    }

    fn mul(&self, a: &BackendTensor, b: &BackendTensor) -> InferResult<BackendTensor> {
        let out_shape = broadcast_shape_simple(a.shape(), b.shape())?;
        let out = self.alloc_view(&out_shape, a.dtype())?;
        let av = a.as_cann()?;
        let bv = b.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| self.rt.ops().mul(av, bv, ov, ws, self.rt.default_stream()))?;
        Ok(out)
    }

    fn muls(&self, a: &BackendTensor, scalar: f32) -> InferResult<BackendTensor> {
        let out = self.alloc_view(a.shape(), a.dtype())?;
        let av = a.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .muls(av, scalar, ov, ws, self.rt.default_stream())
        })?;
        Ok(out)
    }

    fn add(&self, a: &BackendTensor, b: &BackendTensor) -> InferResult<BackendTensor> {
        let out_shape = broadcast_shape_simple(a.shape(), b.shape())?;
        let out = self.alloc_view(&out_shape, a.dtype())?;
        let av = a.as_cann()?;
        let bv = b.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .add(av, bv, 1.0, ov, ws, self.rt.default_stream())
        })?;
        Ok(out)
    }

    fn inplace_add(&self, dst: &BackendTensor, other: &BackendTensor) -> InferResult<()> {
        self.inplace_add_scaled(dst, other, 1.0)
    }

    fn inplace_add_scaled(
        &self,
        dst: &BackendTensor,
        other: &BackendTensor,
        alpha: f32,
    ) -> InferResult<()> {
        let dv = dst.as_cann()?;
        let ov = other.as_cann()?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .inplace_add(dv, ov, alpha, ws, self.rt.default_stream())
        })
    }

    fn cast(&self, x: &BackendTensor, target: DType) -> InferResult<BackendTensor> {
        if x.dtype() == target {
            return Ok(x.clone());
        }
        let out = self.alloc_view(x.shape(), target)?;
        let xv = x.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| {
            self.rt
                .ops()
                .cast(xv, target.to_cann(), ov, ws, self.rt.default_stream())
        })?;
        Ok(out)
    }

    fn l2_norm_last_dim(&self, x: &BackendTensor, eps: f64) -> InferResult<BackendTensor> {
        let d = *x
            .shape()
            .last()
            .ok_or_else(|| InferError::Shape("l2_norm_last_dim requires >= 1D".into()))?;
        let dt = x.dtype();
        let cached = {
            let guard = self
                .l2_norm_weights
                .lock()
                .expect("l2_norm_weights mutex poisoned");
            guard.get(&(d, dt)).cloned()
        };
        let w_dev = match cached {
            Some(w) => w,
            None => {
                let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
                let w_host = HostTensor::from_f32(vec![d], &vec![inv_sqrt_d; d], dt)?;
                let uploaded = self.upload_weight(&w_host)?;
                self.l2_norm_weights
                    .lock()
                    .expect("l2_norm_weights mutex poisoned")
                    .insert((d, dt), uploaded.clone());
                uploaded
            }
        };
        self.rms_norm(x, &w_dev, eps / (d as f64))
    }

    fn gqa_attention_prefill(
        &self,
        q_bnsd: &BackendTensor,
        k_bnsd: &BackendTensor,
        v_bnsd: &BackendTensor,
        num_heads: usize,
        num_kv_heads: usize,
        scale: f64,
    ) -> InferResult<BackendTensor> {
        let q_len = q_bnsd.shape()[2] as i64;
        let kv_len = k_bnsd.shape()[2] as i64;
        let out = self.alloc_view(q_bnsd.shape(), q_bnsd.dtype())?;
        let actual_q = [q_len];
        let actual_kv = [kv_len];
        let qv = q_bnsd.as_cann()?;
        let kv = k_bnsd.as_cann()?;
        let vv = v_bnsd.as_cann()?;
        let ov = out.as_cann()?;

        self.with_ws(|ws| {
            self.rt.ops().prompt_flash_attention_v3(
                qv,
                kv,
                vv,
                Some(&self.causal_mask_2048),
                Some(&actual_q),
                Some(&actual_kv),
                num_heads as i64,
                num_kv_heads as i64,
                scale,
                2_147_483_647,
                0,
                "BNSD",
                3,
                0,
                ov,
                ws,
                self.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn gqa_attention_bidirectional(
        &self,
        q_bnsd: &BackendTensor,
        k_bnsd: &BackendTensor,
        v_bnsd: &BackendTensor,
        num_heads: usize,
        scale: f64,
    ) -> InferResult<BackendTensor> {
        let qsh = q_bnsd.shape();
        if qsh.len() != 4
            || qsh[0] != 1
            || qsh[1] != num_heads
            || k_bnsd.shape() != qsh
            || v_bnsd.shape() != qsh
        {
            return Err(InferError::Shape(format!(
                "gqa_attention_bidirectional expects matching [1, {num_heads}, S, D], got q={qsh:?}, k={:?}, v={:?}",
                k_bnsd.shape(),
                v_bnsd.shape()
            )));
        }
        let s = qsh[2];
        let d = qsh[3];
        let dt = q_bnsd.dtype();
        let out = self.alloc_view(qsh, dt)?;
        let qv = q_bnsd.as_cann()?;
        let kv = k_bnsd.as_cann()?;
        let vv = v_bnsd.as_cann()?;
        let ov = out.as_cann()?;

        let mode = BIDIR_ATTN_MODE.load(Ordering::Relaxed);
        if mode == 0 || mode == 1 {
            let actual_q = [s as i64];
            let actual_kv = [s as i64];
            let res = self.with_ws(|ws| {
                self.rt.ops().prompt_flash_attention_v3(
                    qv,
                    kv,
                    vv,
                    None,
                    Some(&actual_q),
                    Some(&actual_kv),
                    num_heads as i64,
                    num_heads as i64,
                    scale,
                    2_147_483_647,
                    2_147_483_647,
                    "BNSD",
                    0,
                    0,
                    ov,
                    ws,
                    self.rt.default_stream(),
                )
            });
            if res.is_ok() {
                if mode == 0 {
                    BIDIR_ATTN_MODE.store(1, Ordering::Relaxed);
                }
                return Ok(out);
            }
            if mode == 0 {
                BIDIR_ATTN_MODE.store(2, Ordering::Relaxed);
            }
        }

        // Fallback (e.g. non-16-aligned head_dim such as Qwen4 ViT `d = 72`):
        // 100% On-NPU Cube `mm(Q_h, K_h^T)` -> `muls(scale)` -> `softmax(-1)` -> `mm(P_h, V_h)` per head.
        let elem_bytes = dt.elem_size_bytes().ok_or_else(|| {
            InferError::DType(format!("gqa_attention_bidirectional unsupported dtype {dt:?}"))
        })?;
        let head_elems = s * d;
        let head_bytes = head_elems * elem_bytes;
        let cann_dt = dt.to_cann();

        for h in 0..num_heads {
            let byte_off = h * head_bytes;
            let q_buf = qv.buf.subslice(byte_off, head_bytes)?;
            let k_buf = kv.buf.subslice(byte_off, head_bytes)?;
            let v_buf = vv.buf.subslice(byte_off, head_bytes)?;
            let o_buf = ov.buf.subslice(byte_off, head_bytes)?;

            let q_h = TensorView::contiguous(q_buf, vec![s as i64, d as i64], cann_dt)?;
            let k_h = TensorView::contiguous(k_buf, vec![s as i64, d as i64], cann_dt)?;
            let k_h_t = k_h.transpose_2d()?;
            let v_h = TensorView::contiguous(v_buf, vec![s as i64, d as i64], cann_dt)?;
            let o_h = TensorView::contiguous(o_buf, vec![s as i64, d as i64], cann_dt)?;

            let scores = self.alloc_view(&[s, s], dt)?;
            let scaled = self.alloc_view(&[s, s], dt)?;
            let probs = self.alloc_view(&[s, s], dt)?;
            let sv = scores.as_cann()?;
            let scv = scaled.as_cann()?;
            let pv = probs.as_cann()?;

            self.with_ws(|ws| {
                let stream = self.rt.default_stream();
                self.rt.ops().mm(&q_h, &k_h_t, sv, 0, ws, stream)?;
                self.rt.ops().muls(sv, scale as f32, scv, ws, stream)?;
                self.rt.ops().softmax(scv, -1, pv, ws, stream)?;
                self.rt.ops().mm(pv, &v_h, &o_h, 0, ws, stream)
            })?;

            // Keep temporary `[S, S]` HBM bounded for high-res images (`3072x3072` = 18 MiB/buf).
            if (h + 1).is_multiple_of(4) || h + 1 == num_heads {
                self.sync()?;
            }
        }
        Ok(out)
    }

    fn gqa_attention_decode(
        &self,
        q_bnsd: &BackendTensor,
        k_cache_bnsd: &BackendTensor,
        v_cache_bnsd: &BackendTensor,
        num_heads: usize,
        num_kv_heads: usize,
        kv_len: usize,
        scale: f64,
    ) -> InferResult<BackendTensor> {
        let out = self.alloc_view(q_bnsd.shape(), q_bnsd.dtype())?;
        let actual_seq = [kv_len as i64];
        let qv = q_bnsd.as_cann()?;
        let kv = k_cache_bnsd.as_cann()?;
        let vv = v_cache_bnsd.as_cann()?;
        let ov = out.as_cann()?;
        self.with_ws(|ws| {
            self.rt.ops().incre_flash_attention_v4(
                qv,
                kv,
                vv,
                None,
                &actual_seq,
                None,
                num_heads as i64,
                num_kv_heads as i64,
                scale,
                "BNSD",
                0,
                0,
                ov,
                ws,
                self.rt.default_stream(),
            )
        })?;
        Ok(out)
    }

    fn gqa_attention_decode_paged(
        &self,
        q_bsnd: &BackendTensor,
        k_pool: &BackendTensor,
        v_pool: &BackendTensor,
        block_table: &[i32],
        block_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        kv_len: usize,
        scale: f64,
    ) -> InferResult<BackendTensor> {
        let qsh = q_bsnd.shape();
        let ksh = k_pool.shape();
        if qsh.len() != 4 || ksh.len() != 4 {
            return Err(InferError::Shape(
                "gqa_attention_decode_paged expects 4D q [1,1,H,D] and 4D pools [B,BS,Hkv,D]".into(),
            ));
        }
        let d = qsh[3];
        let pool_blocks = ksh[0];
        let mode = PAGED_ATTN_MODE.load(Ordering::Relaxed);

        if mode != 3 {
            let bt_host = HostTensor::from_i32(vec![1, block_table.len()], block_table)?;
            let bt_dev = self.upload(&bt_host)?;
            let btv = bt_dev.as_cann()?;

            // Path 1: Native CANN 9.2.1 PagedAttention `BSND` (`q [1,1,H,D]`, `pool [B,BS,Hkv,D]`)
            if mode == 0 || mode == 1 {
                let out = self.alloc_view(qsh, q_bsnd.dtype())?;
                let qv = q_bsnd.as_cann()?;
                let kv = k_pool.as_cann()?;
                let vv = v_pool.as_cann()?;
                let ov = out.as_cann()?;
                let res = self.with_ws(|ws| {
                    self.rt.ops().incre_flash_attention_v4_paged(
                        qv,
                        kv,
                        vv,
                        btv,
                        block_size as i64,
                        kv_len as i64,
                        num_heads as i64,
                        num_kv_heads as i64,
                        scale,
                        "BSND",
                        ov,
                        ws,
                        self.rt.default_stream(),
                    )
                });
                if res.is_ok() {
                    if mode == 0 {
                        PAGED_ATTN_MODE.store(1, Ordering::Relaxed);
                    }
                    return Ok(out);
                }
            }

            // Path 2: Native CANN 9.2.1 PagedAttention `BSH` (`q [1,1,H*D]`, `pool [B,BS,Hkv*D]` zero-copy views)
            if mode == 0 || mode == 2 {
                let q_bsh = self.reshape(q_bsnd, &[1, 1, num_heads * d])?;
                let k_bsh = self.reshape(k_pool, &[pool_blocks, block_size, num_kv_heads * d])?;
                let v_bsh = self.reshape(v_pool, &[pool_blocks, block_size, num_kv_heads * d])?;
                let out_bsh = self.alloc_view(&[1, 1, num_heads * d], q_bsnd.dtype())?;
                let qv = q_bsh.as_cann()?;
                let kv = k_bsh.as_cann()?;
                let vv = v_bsh.as_cann()?;
                let ov = out_bsh.as_cann()?;
                let res = self.with_ws(|ws| {
                    self.rt.ops().incre_flash_attention_v4_paged(
                        qv,
                        kv,
                        vv,
                        btv,
                        block_size as i64,
                        kv_len as i64,
                        num_heads as i64,
                        num_kv_heads as i64,
                        scale,
                        "BSH",
                        ov,
                        ws,
                        self.rt.default_stream(),
                    )
                });
                if res.is_ok() {
                    if mode == 0 {
                        PAGED_ATTN_MODE.store(2, Ordering::Relaxed);
                    }
                    return self.reshape(&out_bsh, qsh);
                }
            }

            // Both native layouts rejected by CANN build/shape: cache mode=3 and log once.
            PAGED_ATTN_MODE.store(3, Ordering::Relaxed);
            if !WARNED_PAGED_FALLBACK.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "[velta INFO] aclnnIncreFlashAttentionV4 paged layout unsupported for this shape; using on-NPU block-gather fallback (lazy block HBM preserved)"
                );
            }
        }

        // Clean on-NPU fallback: gather valid paged blocks into contiguous `[1, kv_len, Hkv, D]` -> BNSD -> IncreFlashAttentionV4.
        let tok_elems = num_kv_heads * d;
        let k_lin = self.alloc_view(&[1, kv_len, num_kv_heads, d], k_pool.dtype())?;
        let v_lin = self.alloc_view(&[1, kv_len, num_kv_heads, d], v_pool.dtype())?;
        let mut copied = 0usize;
        for (blk_idx, &phys_i32) in block_table.iter().enumerate() {
            if copied >= kv_len {
                break;
            }
            let take = (kv_len - copied).min(block_size);
            let phys = phys_i32 as usize;
            let src_off = phys * block_size * tok_elems;
            let dst_off = blk_idx * block_size * tok_elems;
            self.copy_slice(&k_lin, dst_off, k_pool, src_off, take * tok_elems)?;
            self.copy_slice(&v_lin, dst_off, v_pool, src_off, take * tok_elems)?;
            copied += take;
        }
        let q_bnsd = self.reshape(q_bsnd, &[1, num_heads, 1, d])?;
        let k_bnsd = self.transpose_bsnd_to_bnsd(&k_lin)?;
        let v_bnsd = self.transpose_bsnd_to_bnsd(&v_lin)?;
        let out_bnsd = self.gqa_attention_decode(
            &q_bnsd,
            &k_bnsd,
            &v_bnsd,
            num_heads,
            num_kv_heads,
            kv_len,
            scale,
        )?;
        self.reshape(&out_bnsd, qsh)
    }

    fn causal_conv1d_prefill(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        bias: Option<&BackendTensor>,
        conv_state: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        // CANN 9.2.1 on Ascend 910B4 ships no precompiled binary for `aclnnCausalConv1dFn`
        // (status 561112/561002); execute 100% On-NPU Vector-Core depthwise causal conv1d
        // using `aclnnMul` + `aclnnInplaceAdd` + `aclnnSilu` + `d2d_async` with ZERO CPU transfer.
        causal_conv1d_via_vector_ops(self, x, weight, bias, conv_state)
    }

    fn causal_conv1d_update(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        bias: Option<&BackendTensor>,
        conv_state: &BackendTensor,
    ) -> InferResult<BackendTensor> {
        if self.has_causal_conv_update {
            // Pass 3D `[B=1, L=1, D=C]` to satisfy CANN 9.2.1 `aclnnCausalConv1dUpdate`
            // (2D varlen requires `numAcceptedTokensOptional`).
            let c = x.shape()[1];
            let x_3d = self.reshape(x, &[1, 1, c])?;
            let out_3d = self.alloc_view(&[1, 1, c], x.dtype())?;
            let xv = x_3d.as_cann()?;
            let wv = weight.as_cann()?;
            let sv = conv_state.as_cann()?;
            let bv = bias.map(|b| b.as_cann()).transpose()?;
            let ov = out_3d.as_cann()?;
            let res = self.with_ws(|ws| {
                self.rt.ops().causal_conv1d_update(
                    xv,
                    wv,
                    sv,
                    bv,
                    None,
                    Some(&self.i32_zero_1),
                    None,
                    None,
                    None,
                    "silu",
                    -1,
                    1,
                    ov,
                    ws,
                    self.rt.default_stream(),
                )
            });
            match res {
                Ok(()) => return self.reshape(&out_3d, &[1, c]),
                Err(e) => {
                    if !WARNED_CONV_UPDATE_FALLBACK.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "[velta INFO] aclnnCausalConv1dUpdate unavailable on 910B4 ({e}); using 100% On-NPU Vector-Core conv1d"
                        );
                    }
                }
            }
        }
        causal_conv1d_via_vector_ops(self, x, weight, bias, conv_state)
    }

    fn gated_delta_rule_prefill(
        &self,
        q: &BackendTensor,
        k: &BackendTensor,
        v: &BackendTensor,
        g: &BackendTensor,
        beta: &BackendTensor,
        ssm_state: &BackendTensor,
        scale: f32,
    ) -> InferResult<BackendTensor> {
        if self.has_gdn {
            // Auto-dispatch GDN state dtype by SoC capability:
            // - Ascend 950PR (`supports_fp32_gdn_default == true`): native FP32 `ssm_state`!
            // - Ascend 910B4 (`supports_fp32_gdn_default == false`): cast on-NPU to/from BF16!
            let state_dt = if self.hardware_profile.supports_fp32_gdn_default {
                ssm_state.dtype()
            } else {
                q.dtype()
            };
            let init_st = self.cast(ssm_state, state_dt)?;
            let seq_len = q.shape()[0] as i32;
            let seq_t = self.upload(&HostTensor::from_i32(vec![1], &[seq_len])?)?;
            let out = self.alloc_view(v.shape(), v.dtype())?;
            let final_st = self.alloc_view(ssm_state.shape(), state_dt)?;
            let qv = q.as_cann()?;
            let kv = k.as_cann()?;
            let vv = v.as_cann()?;
            let bv = beta.as_cann()?;
            let initv = init_st.as_cann()?;
            let seqv = seq_t.as_cann()?;
            let gv = g.as_cann()?;
            let ov = out.as_cann()?;
            let fsv = final_st.as_cann()?;
            let res = self.with_ws(|ws| {
                self.rt.ops().chunk_gated_delta_rule(
                    qv,
                    kv,
                    vv,
                    bv,
                    Some(initv),
                    seqv,
                    Some(gv),
                    scale,
                    ov,
                    fsv,
                    ws,
                    self.rt.default_stream(),
                )
            });
            match res {
                Ok(()) => {
                    let stv = ssm_state.as_cann()?;
                    if ssm_state.dtype() == state_dt {
                        self.rt
                            .d2d_async(&stv.buf, &fsv.buf, self.rt.default_stream())?;
                    } else {
                        self.with_ws(|ws| {
                            self.rt.ops().cast(
                                fsv,
                                ssm_state.dtype().to_cann(),
                                stv,
                                ws,
                                self.rt.default_stream(),
                            )
                        })?;
                    }
                    return Ok(out);
                }
                Err(e) => {
                    if !WARNED_GDN_FALLBACK.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "[velta WARN] native aclnnChunkGatedDeltaRule failed ({e}); falling back to CPU parity path"
                        );
                    }
                }
            }
        }
        gdn_cpu_fallback(self, q, k, v, g, beta, ssm_state, scale, false)
    }

    fn gated_delta_rule_decode(
        &self,
        q: &BackendTensor,
        k: &BackendTensor,
        v: &BackendTensor,
        g: &BackendTensor,
        beta: &BackendTensor,
        ssm_state: &BackendTensor,
        scale: f32,
    ) -> InferResult<BackendTensor> {
        if self.has_gdn {
            // Auto-dispatch GDN decode state dtype by SoC capability (FP32 on Ascend 950PR,
            // BF16 on Ascend 910B4 via on-NPU `aclnnCast`).
            let state_dt = if self.hardware_profile.supports_fp32_gdn_default {
                ssm_state.dtype()
            } else {
                q.dtype()
            };
            let state_work = if ssm_state.dtype() == state_dt {
                let copy = self.alloc_view(ssm_state.shape(), state_dt)?;
                self.rt.d2d_async(
                    &copy.as_cann()?.buf,
                    &ssm_state.as_cann()?.buf,
                    self.rt.default_stream(),
                )?;
                copy
            } else {
                self.cast(ssm_state, state_dt)?
            };
            let out = self.alloc_view(v.shape(), v.dtype())?;
            let qv = q.as_cann()?;
            let kv = k.as_cann()?;
            let vv = v.as_cann()?;
            let bv = beta.as_cann()?;
            let swv = state_work.as_cann()?;
            let gv = g.as_cann()?;
            let ov = out.as_cann()?;
            let res = self.with_ws(|ws| {
                self.rt.ops().recurrent_gated_delta_rule(
                    qv,
                    kv,
                    vv,
                    bv,
                    swv,
                    Some(&self.i32_one_1),
                    Some(&self.i32_zero_1),
                    Some(gv),
                    None,
                    None,
                    scale,
                    ov,
                    ws,
                    self.rt.default_stream(),
                )
            });
            match res {
                Ok(()) => {
                    let stv = ssm_state.as_cann()?;
                    if ssm_state.dtype() == state_dt {
                        self.rt
                            .d2d_async(&stv.buf, &swv.buf, self.rt.default_stream())?;
                    } else {
                        self.with_ws(|ws| {
                            self.rt.ops().cast(
                                swv,
                                ssm_state.dtype().to_cann(),
                                stv,
                                ws,
                                self.rt.default_stream(),
                            )
                        })?;
                    }
                    return Ok(out);
                }
                Err(e) => {
                    if !WARNED_GDN_FALLBACK.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "[velta WARN] native aclnnRecurrentGatedDeltaRule failed ({e}); falling back to CPU parity path"
                        );
                    }
                }
            }
        }
        gdn_cpu_fallback(self, q, k, v, g, beta, ssm_state, scale, true)
    }

    fn argmax_last_token(&self, logits: &BackendTensor) -> InferResult<u32> {
        let sh = logits.shape();
        let vocab = *sh
            .last()
            .ok_or_else(|| InferError::Shape("argmax_last_token on 0D tensor".into()))?;
        let rows = logits.num_elems() / vocab;
        let last_row = if rows > 1 {
            self.slice_dim0(logits, rows - 1, 1)?
        } else {
            logits.clone()
        };
        let last_2d = self.reshape(&last_row, &[1, vocab])?;
        let out_idx = self.alloc_view(&[1], DType::I64)?;
        let lv = last_2d.as_cann()?;
        let ov = out_idx.as_cann()?;
        let res = self.with_ws(|ws| {
            self.rt
                .ops()
                .argmax(lv, 1, false, ov, ws, self.rt.default_stream())
        });
        if res.is_ok() {
            let host = self.download(&out_idx)?;
            let ids = host.to_i64_vec()?;
            return Ok(ids[0] as u32);
        }
        let vals = self.download(&last_row)?.to_f32_vec()?;
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        Ok(best_i as u32)
    }

    fn moe_topk_gating(
        &self,
        router_logits: &BackendTensor,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> InferResult<Vec<Vec<(usize, f32)>>> {
        let sh = router_logits.shape();
        if sh.len() != 2 {
            return Err(InferError::Shape(format!(
                "moe_topk_gating expects 2D [S, E], got {sh:?}"
            )));
        }
        let (seq_len, num_experts) = (sh[0], sh[1]);
        let k = top_k.min(num_experts);
        if seq_len == 0 || num_experts == 0 || k == 0 {
            return Err(InferError::Shape(format!(
                "moe_topk_gating invalid dims seq_len={seq_len}, num_experts={num_experts}, top_k={top_k}"
            )));
        }

        if self.has_moe_gating_top_k_softmax_v2 && !self.capturing.load(Ordering::Acquire) {
            // Cast router logits to FP32 on NPU (matching HF `F.softmax(..., dtype=torch.float)`)
            // and download ONLY the tiny `[S, K]` top-k weights & expert indices!
            let x_f32 = if router_logits.dtype() == DType::F32 {
                router_logits.clone()
            } else {
                self.cast(router_logits, DType::F32)?
            };
            let y_out = self.alloc_view(&[seq_len, k], DType::F32)?;
            let idx_out = self.alloc_view(&[seq_len, k], DType::I32)?;
            let xv = x_f32.as_cann()?;
            let yv = y_out.as_cann()?;
            let iv = idx_out.as_cann()?;
            let res = self.with_ws(|ws| {
                self.rt.ops().moe_gating_top_k_softmax_v2(
                    xv,
                    k as i64,
                    0, // softmax over all E experts, then top-k; renorm handled cleanly in FP32 below
                    yv,
                    iv,
                    ws,
                    self.rt.default_stream(),
                )
            });
            match res {
                Ok(()) => {
                    let y_vals = self.download(&y_out)?.to_f32_vec()?;
                    let idx_vals = self.download(&idx_out)?.to_i64_vec()?;
                    let mut routing = Vec::with_capacity(seq_len);
                    let mut valid = true;
                    for t in 0..seq_len {
                        let mut row = Vec::with_capacity(k);
                        let mut sum = 0.0f32;
                        for j in 0..k {
                            let idx = idx_vals[t * k + j];
                            if idx < 0 || (idx as usize) >= num_experts {
                                valid = false;
                                break;
                            }
                            let w = y_vals[t * k + j];
                            sum += w;
                            row.push((idx as usize, w));
                        }
                        if !valid {
                            break;
                        }
                        if norm_topk_prob && sum > 0.0 && sum.is_finite() {
                            for (_, w) in &mut row {
                                *w /= sum;
                            }
                        }
                        routing.push(row);
                    }
                    if valid {
                        return Ok(routing);
                    }
                }
                Err(e) => {
                    if !WARNED_MOE_GATING_FALLBACK.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "[velta WARN] aclnnMoeGatingTopKSoftmaxV2 failed ({e}); falling back to host FP32 routing"
                        );
                    }
                }
            }
        }

        let logits_f32 = self.download(router_logits)?.to_f32_vec()?;
        moe_topk_gating_f32_rows(&logits_f32, seq_len, num_experts, top_k, norm_topk_prob)
    }

    fn gather_rows(
        &self,
        x: &BackendTensor,
        row_indices: &[usize],
    ) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 2 {
            return Err(InferError::Shape(format!(
                "gather_rows expects 2D [S, D], got {sh:?}"
            )));
        }
        let (s, d) = (sh[0], sh[1]);
        for &r in row_indices {
            if r >= s {
                return Err(InferError::Shape(format!(
                    "gather_rows index {r} out of bounds for S={s}"
                )));
            }
        }
        if row_indices.is_empty() {
            return self.alloc_view(&[0, d], x.dtype());
        }
        // For > 4 rows, use a single on-NPU `aclnnEmbedding` gather kernel instead of per-row D2D copies.
        if row_indices.len() > 4 {
            let ids_i64: Vec<i64> = row_indices.iter().map(|&r| r as i64).collect();
            let ids_host = HostTensor::from_i64(vec![row_indices.len()], &ids_i64)?;
            let ids_dev = self.upload(&ids_host)?;
            return self.embedding(x, &ids_dev);
        }
        let out = self.alloc_view(&[row_indices.len(), d], x.dtype())?;
        for (dst_row, &src_row) in row_indices.iter().enumerate() {
            self.copy_slice(&out, dst_row * d, x, src_row * d, d)?;
        }
        Ok(out)
    }

    fn alloc_pinned_buffer(
        &self,
        byte_len: usize,
        fill: &mut dyn FnMut(&mut [u8]) -> InferResult<()>,
    ) -> InferResult<PinnedBuffer> {
        let mut pinned = self.rt.alloc_host_pinned(byte_len).map_err(|e| {
            InferError::Runtime(format!(
                "failed to allocate {byte_len} bytes of page-locked HostPinnedBuf ({e}); \
                 consider increasing --max-hbm-gib or checking Host RAM / ulimit -l"
            ))
        })?;
        fill(pinned.as_mut_slice())?;
        Ok(PinnedBuffer::Cann(Arc::new(pinned)))
    }

    fn prefetch_expert_async(
        &self,
        slot_idx: usize,
        expert: &PinnedExpertWeights,
    ) -> InferResult<()> {
        if slot_idx >= 2 {
            return Err(InferError::Runtime(format!(
                "staging slot_idx {slot_idx} out of range (expected 0 or 1)"
            )));
        }
        let pinned = expert.buffer.as_cann()?;
        let bytes = expert.total_bytes();
        if pinned.len() < bytes {
            return Err(InferError::Shape(format!(
                "HostPinnedBuf len {} < expert total_bytes {bytes}",
                pinned.len()
            )));
        }

        // Check if staging slot buffer needs initial allocation or growth WITHOUT holding
        // `staging_pool` across `self.sync()`!
        let need_alloc = {
            let slots = self
                .staging_pool
                .lock()
                .expect("staging_pool mutex poisoned");
            match slots[slot_idx].buf.as_ref() {
                Some(b) => b.byte_len() < bytes,
                None => true,
            }
        };
        if need_alloc {
            self.sync()?;
            let mut slots = self
                .staging_pool
                .lock()
                .expect("staging_pool mutex poisoned");
            let recheck = match slots[slot_idx].buf.as_ref() {
                Some(b) => b.byte_len() < bytes,
                None => true,
            };
            if recheck {
                slots[slot_idx].buf = Some(self.rt.alloc_device(bytes)?);
                slots[slot_idx].compute_pending = false;
            }
        }

        // Retain `HostPinnedBuf` Arc until `sync()` / `Drop` guarantees DMA completion.
        {
            let mut pguard = self
                .inflight_pinned
                .lock()
                .expect("inflight_pinned mutex poisoned");
            pguard.push(Arc::clone(pinned));
        }

        let slots = self
            .staging_pool
            .lock()
            .expect("staging_pool mutex poisoned");
        let slot = &slots[slot_idx];
        if slot.compute_pending {
            // Device-side cross-stream barrier: transfer stream waits until AI Core finishes
            // reading this slot before overwriting it with the next cold expert.
            self.transfer_stream.wait_event(&slot.compute_done)?;
        }
        let dst_buf = slot.buf.as_ref().expect("allocated above");
        self.rt
            .h2d_pinned_async(dst_buf, pinned, bytes, &self.transfer_stream)?;
        slot.h2d_done.record(&self.transfer_stream)?;
        Ok(())
    }

    fn acquire_staged_expert(
        &self,
        slot_idx: usize,
        desc: &PackedExpertDesc,
        sync_transfer: bool,
    ) -> InferResult<StagedExpertWeights> {
        if slot_idx >= 2 {
            return Err(InferError::Runtime(format!(
                "staging slot_idx {slot_idx} out of range (expected 0 or 1)"
            )));
        }
        let slots = self
            .staging_pool
            .lock()
            .expect("staging_pool mutex poisoned");
        let slot = &slots[slot_idx];
        let buf = slot.buf.as_ref().ok_or_else(|| {
            InferError::Runtime(format!(
                "staging slot {slot_idx} acquired before prefetch_expert_async"
            ))
        })?;
        if sync_transfer {
            // Baseline synchronous mode: block host until H2D finishes before launching compute.
            slot.h2d_done.synchronize()?;
        } else {
            // Async double-buffered mode: zero-CPU-stall device event wait on compute stream.
            self.rt.default_stream().wait_event(&slot.h2d_done)?;
        }
        reconstruct_cann_expert(buf, desc)
    }

    fn release_staged_expert(
        &self,
        slot_idx: usize,
        sync_transfer: bool,
    ) -> InferResult<()> {
        if slot_idx >= 2 {
            return Err(InferError::Runtime(format!(
                "staging slot_idx {slot_idx} out of range (expected 0 or 1)"
            )));
        }
        let mut slots = self
            .staging_pool
            .lock()
            .expect("staging_pool mutex poisoned");
        let slot = &mut slots[slot_idx];
        slot.compute_done.record(self.rt.default_stream())?;
        slot.compute_pending = true;
        if sync_transfer {
            slot.compute_done.synchronize()?;
            slot.compute_pending = false;
        }
        Ok(())
    }

    fn supports_graph_capture(&self) -> bool {
        self.has_acl_graph
    }

    fn capture_graph(
        &self,
        f: &mut dyn FnMut() -> InferResult<()>,
    ) -> InferResult<Option<CapturedGraph>> {
        if !self.has_acl_graph {
            return Ok(None);
        }

        // 1. Synchronize and drain prior eager inflight allocations BEFORE capture begins.
        self.sync()?;

        // 2. Ensure permanently-frozen `graph_workspace` (isolated from eager `workspace` growth)
        //    is pre-allocated within `[32 MiB, 64 MiB]` so large `trans_matmul_weight` or long
        //    prefill workspace peaks never bloat permanent HBM on tight 32 GB cards.
        {
            let eager_peak = self
                .workspace
                .lock()
                .expect("workspace mutex poisoned")
                .peak_bytes();
            let mut gws_guard = self
                .graph_workspace
                .lock()
                .expect("graph_workspace mutex poisoned");
            if gws_guard.is_none() {
                let cap = eager_peak.clamp(GRAPH_WORKSPACE_MIN_BYTES, GRAPH_WORKSPACE_MAX_BYTES);
                let gws_res = WorkspaceArena::new(&self.rt, cap).or_else(|e| {
                    if cap > GRAPH_WORKSPACE_MIN_BYTES {
                        WorkspaceArena::new(&self.rt, GRAPH_WORKSPACE_MIN_BYTES)
                    } else {
                        Err(e)
                    }
                });
                match gws_res {
                    Ok(mut gws) => {
                        gws.set_frozen(true);
                        *gws_guard = Some(gws);
                    }
                    Err(e) => {
                        if !WARNED_GRAPH_FALLBACK.swap(true, Ordering::Relaxed) {
                            eprintln!(
                                "[velta WARN] AclGraph graph_workspace allocation failed (falling back to Eager): {e}"
                            );
                        }
                        return Ok(None);
                    }
                }
            }
        }

        // 3. Ensure permanently-frozen `graph_rstd` slab is pre-allocated & clone it for pinning.
        let rstd_pin = {
            let mut gr_guard = self.graph_rstd.lock().expect("graph_rstd mutex poisoned");
            if gr_guard.is_none() {
                match self.rt.alloc_device(GRAPH_RSTD_BYTES) {
                    Ok(buf) => *gr_guard = Some(buf),
                    Err(e) => {
                        if !WARNED_GRAPH_FALLBACK.swap(true, Ordering::Relaxed) {
                            eprintln!(
                                "[velta WARN] AclGraph graph_rstd allocation failed (falling back to Eager): {e}"
                            );
                        }
                        return Ok(None);
                    }
                }
            }
            gr_guard.as_ref().expect("allocated above").clone()
        };

        // 4. Ensure `capture_pool` has >= 2 MiB (`CAPTURE_SLAB_MIN_FREE`) remaining BEFORE
        //    entering stream capture so ZERO `aclrtMalloc` calls ever occur inside `aclmdlRICaptureBegin`.
        let slab_pin = {
            let mut cp_guard = self
                .capture_pool
                .lock()
                .expect("capture_pool mutex poisoned");
            let need_new = match cp_guard.as_ref() {
                Some(pool) => {
                    pool.arena
                        .capacity_bytes()
                        .saturating_sub(pool.arena.used_bytes())
                        < CAPTURE_SLAB_MIN_FREE
                }
                None => true,
            };
            if need_new {
                match self.rt.alloc_device(CAPTURE_SLAB_BYTES) {
                    Ok(slab) => {
                        let arena = WeightArena::from_buffer(slab.clone());
                        *cp_guard = Some(CapturePool { arena, slab });
                    }
                    Err(e) => {
                        if !WARNED_GRAPH_FALLBACK.swap(true, Ordering::Relaxed) {
                            eprintln!(
                                "[velta WARN] AclGraph capture_pool slab allocation failed (falling back to Eager): {e}"
                            );
                        }
                        return Ok(None);
                    }
                }
            }
            cp_guard.as_ref().expect("allocated above").slab.clone()
        };

        // 5. Freeze eager workspace as a second line of defense, enter capture mode, and run!
        self.workspace
            .lock()
            .expect("workspace mutex poisoned")
            .set_frozen(true);
        self.capturing.store(true, Ordering::Release);

        let captured = AclGraph::capture(
            &self.rt,
            self.rt.default_stream(),
            CaptureMode::ThreadLocal,
            || {
                f().map_err(|e| {
                    CannError::InvalidArgument(format!("graph capture body failed: {e}"))
                })
            },
        );

        self.capturing.store(false, Ordering::Release);
        self.workspace
            .lock()
            .expect("workspace mutex poisoned")
            .set_frozen(false);

        match captured {
            Ok(graph) => Ok(Some(CapturedGraph::Cann {
                graph,
                _pinned_bufs: vec![slab_pin, rstd_pin],
            })),
            Err(e) => {
                if !WARNED_GRAPH_FALLBACK.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "[velta WARN] AclGraph capture failed (falling back to Eager): {e}"
                    );
                }
                let _ = self.rt.default_stream().synchronize();
                Ok(None)
            }
        }
    }

    fn execute_graph(&self, graph: &CapturedGraph) -> InferResult<()> {
        match graph {
            CapturedGraph::Cann { graph, .. } => {
                graph.execute_async(self.rt.default_stream())?;
                Ok(())
            }
        }
    }
}

fn broadcast_shape_simple(a: &[usize], b: &[usize]) -> InferResult<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1usize; rank];
    for (i, out_dim) in out.iter_mut().enumerate() {
        let da = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let db = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        if da != db && da != 1 && db != 1 {
            return Err(InferError::Shape(format!(
                "cannot broadcast shapes {a:?} and {b:?}"
            )));
        }
        *out_dim = da.max(db);
    }
    Ok(out)
}

/// 100% On-Device Vector-Core depthwise CausalConv1d + SiLU using ONLY `mul`, `inplace_add`,
/// `silu`, `slice_dim0`, and `copy_slice` (`d2d_async`) — ZERO CPU D2H/H2D transfers!
///
/// Canonical shapes: `x [S, C]`, `weight [K, C]`, optional `bias [C]`, `conv_state [1, K-1, C]`.
pub(crate) fn causal_conv1d_via_vector_ops(
    backend: &dyn OpBackend,
    x: &BackendTensor,
    weight: &BackendTensor,
    bias: Option<&BackendTensor>,
    conv_state: &BackendTensor,
) -> InferResult<BackendTensor> {
    let xsh = x.shape();
    let wsh = weight.shape();
    let ssh = conv_state.shape();
    if xsh.len() != 2 || wsh.len() != 2 || ssh.len() != 3 {
        return Err(InferError::Shape(format!(
            "causal_conv1d_via_vector_ops invalid shapes x={xsh:?}, w={wsh:?}, state={ssh:?}"
        )));
    }
    let (s, c) = (xsh[0], xsh[1]);
    let (k, wc) = (wsh[0], wsh[1]);
    let state_w = k.saturating_sub(1);
    if wc != c || k == 0 || ssh != [1, state_w, c] {
        return Err(InferError::Shape(format!(
            "causal_conv1d_via_vector_ops mismatched dims x={xsh:?}, w={wsh:?}, state={ssh:?}"
        )));
    }

    // 1. Current tap j = K - 1 (lag = 0): y = x * w[K-1]
    let w_cur = backend.slice_dim0(weight, k - 1, 1)?;
    let y = backend.mul(x, &w_cur)?;

    // 2. Historical taps j = 0 .. K-1 (lag = (K-1) - j)
    let st_2d = backend.reshape(conv_state, &[state_w, c])?;
    for j in 0..state_w {
        let lag = state_w - j;
        let w_j = backend.slice_dim0(weight, j, 1)?;

        // Contribution from prior sequence tokens inside `x` (`t in lag..s`)
        if s > lag {
            let x_shifted = backend.slice_dim0(x, 0, s - lag)?;
            let prod = backend.mul(&x_shifted, &w_j)?;
            let y_dst = backend.slice_dim0(&y, lag, s - lag)?;
            backend.inplace_add(&y_dst, &prod)?;
        }

        // Contribution from initial `conv_state` (`t in 0..min(lag, s)` -> `st[j..j+n_init]`)
        let n_init = lag.min(s);
        if n_init > 0 {
            let st_slice = backend.slice_dim0(&st_2d, j, n_init)?;
            let prod_init = backend.mul(&st_slice, &w_j)?;
            let y_init = backend.slice_dim0(&y, 0, n_init)?;
            backend.inplace_add(&y_init, &prod_init)?;
        }
    }

    // 3. Optional bias + SiLU activation
    if let Some(b) = bias {
        backend.inplace_add(&y, b)?;
    }
    let out = backend.silu(&y)?;

    // 4. Update `conv_state` [state_w, C] in-place on device with zero overlapping D2D copy
    if state_w > 0 {
        if s >= state_w {
            backend.copy_slice(&st_2d, 0, x, (s - state_w) * c, state_w * c)?;
        } else {
            let keep = state_w - s;
            let tmp = backend.alloc(&[keep, c], x.dtype())?;
            backend.copy_slice(&tmp, 0, &st_2d, s * c, keep * c)?;
            backend.copy_slice(&st_2d, 0, &tmp, 0, keep * c)?;
            backend.copy_slice(&st_2d, keep * c, x, 0, s * c)?;
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn gdn_cpu_fallback(
    cann: &CannBackend,
    q: &BackendTensor,
    k: &BackendTensor,
    v: &BackendTensor,
    g: &BackendTensor,
    beta: &BackendTensor,
    ssm_state: &BackendTensor,
    scale: f32,
    is_decode: bool,
) -> InferResult<BackendTensor> {
    let cpu = CpuMockBackend::new(v.dtype());
    let cq = cpu.upload(&cann.download(q)?)?;
    let ck = cpu.upload(&cann.download(k)?)?;
    let cv = cpu.upload(&cann.download(v)?)?;
    let cg = cpu.upload(&cann.download(g)?)?;
    let cb = cpu.upload(&cann.download(beta)?)?;
    let cs = cpu.upload(&cann.download(ssm_state)?)?;
    let cy = if is_decode {
        cpu.gated_delta_rule_decode(&cq, &ck, &cv, &cg, &cb, &cs, scale)?
    } else {
        cpu.gated_delta_rule_prefill(&cq, &ck, &cv, &cg, &cb, &cs, scale)?
    };
    let updated_state = cpu.download(&cs)?;
    cann.rt.h2d(&ssm_state.as_cann()?.buf, &updated_state.data)?;
    let out_host = cpu.download(&cy)?;
    cann.upload(&out_host)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::max_abs_err;

    #[test]
    fn on_npu_vector_causal_conv1d_exact_parity_all_lengths() {
        let b = CpuMockBackend::new(DType::F32);
        let c = 8usize;
        let k = 4usize;
        let w_vals: Vec<f32> = (0..k * c).map(|i| ((i as f32) * 0.23).cos() * 0.4).collect();
        let bias_vals: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.37).sin() * 0.1).collect();
        let w_t = b
            .upload(&HostTensor::from_f32(vec![k, c], &w_vals, DType::F32).unwrap())
            .unwrap();
        let bias_t = b
            .upload(&HostTensor::from_f32(vec![c], &bias_vals, DType::F32).unwrap())
            .unwrap();

        // Test S = 1 (< K-1), S = 2 (< K-1), S = 3 (== K-1), S = 6 (> K-1) sequentially
        // accumulating state across calls, verifying bit-exact match vs reference!
        let st_ref = b.zeros(&[1, k - 1, c], DType::F32).unwrap();
        let st_vec = b.zeros(&[1, k - 1, c], DType::F32).unwrap();

        for (step_idx, &seq_len) in [1usize, 2, 3, 6, 1].iter().enumerate() {
            let x_vals: Vec<f32> = (0..seq_len * c)
                .map(|i| (((step_idx * 100 + i) as f32) * 0.19).sin() * 0.6)
                .collect();
            let x_t = b
                .upload(&HostTensor::from_f32(vec![seq_len, c], &x_vals, DType::F32).unwrap())
                .unwrap();

            let y_ref = b
                .causal_conv1d_prefill(&x_t, &w_t, Some(&bias_t), &st_ref)
                .unwrap();
            let y_vec =
                causal_conv1d_via_vector_ops(&b, &x_t, &w_t, Some(&bias_t), &st_vec).unwrap();

            let y_ref_v = b.download(&y_ref).unwrap().to_f32_vec().unwrap();
            let y_vec_v = b.download(&y_vec).unwrap().to_f32_vec().unwrap();
            assert!(
                max_abs_err(&y_ref_v, &y_vec_v) < 1e-6,
                "step {step_idx} (S={seq_len}) output mismatch: {}",
                max_abs_err(&y_ref_v, &y_vec_v)
            );

            let s_ref_v = b.download(&st_ref).unwrap().to_f32_vec().unwrap();
            let s_vec_v = b.download(&st_vec).unwrap().to_f32_vec().unwrap();
            assert!(
                max_abs_err(&s_ref_v, &s_vec_v) < 1e-6,
                "step {step_idx} (S={seq_len}) state mismatch: {}",
                max_abs_err(&s_ref_v, &s_vec_v)
            );
        }
    }

    #[test]
    fn inflight_tracker_preserves_live_caller_buffers_across_sync() {
        let cap = 1024usize;
        let mut tracker = InflightTracker::default();

        // Simulate S=4096 causal_conv1d_via_vector_ops:
        // 1. Allocate `dead_prev` (caller drops it before sync) and `live_acc` (caller still holds it).
        let dead_prev = DeviceBuffer::mock_for_test(600);
        tracker.push(dead_prev.clone());
        drop(dead_prev);

        let live_acc = DeviceBuffer::mock_for_test(600);
        tracker.push(live_acc.clone());
        assert!(!live_acc.is_unique());

        // 2. Next op (`silu(&live_acc)`) triggers auto-drain because 1200 + 600 > 1024.
        assert!(tracker.should_drain(600, cap));
        tracker.drain_after_sync();

        // `dead_prev` was unique and freed, while `live_acc` MUST stay pinned in tracker!
        assert_eq!(tracker.bufs.len(), 1);
        assert!(!live_acc.is_unique());
        // Delta counter reset to 0 so a large live buffer alone does not cause sync-thrashing.
        assert!(!tracker.should_drain(600, cap));

        // 3. `silu(&live_acc, &out)` dispatches async, then caller drops `live_acc` immediately.
        let out = DeviceBuffer::mock_for_test(600);
        tracker.push(out.clone());
        drop(live_acc);
        // `live_acc` is still kept alive by tracker (now unique inside tracker, not yet freed!).
        assert_eq!(tracker.bufs.len(), 2);
        assert!(tracker.bufs[0].is_unique());
        assert!(!tracker.bufs[1].is_unique());

        // 4. Subsequent sync frees `live_acc` safely while keeping `out` pinned.
        tracker.drain_after_sync();
        assert_eq!(tracker.bufs.len(), 1);
        assert!(!out.is_unique());

        drop(out);
        tracker.drain_after_sync();
        assert!(tracker.bufs.is_empty());
    }

    #[test]
    fn zero_copy_subslice_splits_keep_parent_slab_pinned_in_inflight_tracker() {
        let mut tracker = InflightTracker::default();
        // Simulate `seq_len == 1` `split_qkv_columns` / `rows == 1` `split_interleaved_halves`
        // returning `DeviceBuffer::subslice` views sharing the parent `Arc<RawDeviceSlab>`.
        let parent = DeviceBuffer::mock_for_test(4096);
        tracker.push(parent.clone());

        let q = parent.subslice(0, 1024).unwrap();
        let k = parent.subslice(1024, 1024).unwrap();
        let v = parent.subslice(2048, 2048).unwrap();
        drop(parent);

        // Even after caller drops `parent`, subslices keep `is_unique() == false` across sync!
        tracker.drain_after_sync();
        assert_eq!(tracker.bufs.len(), 1);
        assert!(!tracker.bufs[0].is_unique());

        drop(q);
        drop(k);
        tracker.drain_after_sync();
        assert_eq!(tracker.bufs.len(), 1);

        // Only after the last subslice drops does the next sync release the parent slab.
        drop(v);
        tracker.drain_after_sync();
        assert!(tracker.bufs.is_empty());
    }
}
