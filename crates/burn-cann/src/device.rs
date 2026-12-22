//! Device handle, lazy per-device runtime context, workspace locking, and inflight tracking.

use std::cell::Cell;
use std::collections::HashMap;
use std::mem;
use std::sync::{Arc, Mutex, OnceLock};

use burn_backend::{
    BoolStore, DType, DTypeUsage, DTypeUsageSet, Device, DeviceId, DeviceOps, DeviceSettings,
    ExecutionError, FloatDType, IntDType,
};
use velta_cann::{CannError, CannResult, CannRuntime, DeviceBuffer, MemInfo, WorkspaceArena};

/// External Burn `DeviceId::type_id` assigned to Ascend CANN devices.
///
/// Chosen outside `burn_backend::RouterDeviceType` (`254..=255`, reserving `252..=255`) and
/// distinct from built-in CPU/GPU type ids (`0` for `NdArray`).
pub const CANN_DEVICE_TYPE_ID: u16 = 200;

/// Default reusable ACLNN workspace scratchpad size per device (16 MiB).
pub const DEFAULT_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum tracked temporary buffers before triggering an automatic sync and reclaim.
const INFLIGHT_RECLAIM_THRESHOLD: usize = 256;

/// Default PRNG seed matching deterministic CPU fallback behavior.
const DEFAULT_RNG_SEED: u64 = 0x5EED_CAFE_BABE_1234;

/// Handle identifying a logical Huawei Ascend NPU device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CannDevice {
    /// Zero-based Ascend device index.
    pub index: u16,
}

impl CannDevice {
    /// Creates a [`CannDevice`] for the given zero-based Ascend device index.
    pub const fn new(index: u16) -> Self {
        Self { index }
    }

    /// Queries HBM memory availability on this device via the initialized runtime.
    ///
    /// Lazily initializes the device context if needed.
    pub fn mem_info(&self) -> CannResult<MemInfo> {
        let ctx = get_or_init_context(self.index)?;
        ctx.bind_thread()?;
        ctx.runtime.mem_info()
    }

    /// Synchronizes the default execution stream and releases dead temporary device buffers.
    pub fn sync_and_reclaim(&self) -> CannResult<()> {
        if let Some(ctx) = get_context_if_initialized(self.index) {
            ctx.sync_and_reclaim()?;
        }
        Ok(())
    }

    /// Returns the number of currently tracked inflight temporary buffers (0 if uninitialized).
    pub fn inflight_count(&self) -> usize {
        get_context_if_initialized(self.index)
            .map(|ctx| ctx.inflight.lock().expect("inflight lock").len())
            .unwrap_or(0)
    }

    /// Returns the workspace capacity in bytes (0 if uninitialized).
    pub fn workspace_bytes(&self) -> usize {
        get_context_if_initialized(self.index)
            .map(|ctx| ctx.workspace.lock().expect("workspace lock").capacity_bytes())
            .unwrap_or(0)
    }
}

impl Device for CannDevice {
    fn from_id(device_id: DeviceId) -> Self {
        Self {
            index: device_id.index_id,
        }
    }

    fn to_id(&self) -> DeviceId {
        DeviceId {
            type_id: CANN_DEVICE_TYPE_ID,
            index_id: self.index,
        }
    }
}

impl DeviceOps for CannDevice {
    fn defaults(&self) -> DeviceSettings {
        DeviceSettings::with_dtypes(FloatDType::F32, IntDType::I32, BoolStore::Native)
    }
}

/// Deterministic RNG state shared per device for NPU Philox offsets and host fallbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RngState {
    pub seed: u64,
    pub offset: u64,
    host_state: u64,
}

impl Default for RngState {
    fn default() -> Self {
        Self::new(DEFAULT_RNG_SEED)
    }
}

impl RngState {
    /// Creates a new RNG state from `seed`.
    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            offset: 0,
            host_state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Resets seed and offset cleanly.
    pub fn reseed(&mut self, seed: u64) {
        *self = Self::new(seed);
    }

    /// Returns `(seed, offset)` for `aclnnInplaceUniform` and advances `offset`.
    pub fn next_uniform_args(&mut self, num_elems: usize) -> (u64, u64) {
        let offset = self.offset;
        self.offset = self.offset.wrapping_add((num_elems as u64).max(1));
        (self.seed, offset)
    }

    /// Returns `(seed, offset)` for `aclnnInplaceNormal` (`i64` parameters) and advances `offset`.
    pub fn next_normal_args(&mut self, num_elems: usize) -> (i64, i64) {
        let (seed, offset) = self.next_uniform_args(num_elems);
        (seed as i64, offset as i64)
    }

    /// Generates the next deterministic `u64` via SplitMix64 for host RNG fallbacks.
    pub fn next_u64(&mut self) -> u64 {
        self.host_state = self.host_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.host_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a uniform float in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Shared per-device Ascend runtime, workspace arena, inflight queue, and RNG state.
pub struct CannContext {
    pub device_index: u16,
    pub runtime: Arc<CannRuntime>,
    pub workspace: Mutex<WorkspaceArena>,
    pub inflight: Mutex<Vec<DeviceBuffer>>,
    pub rng_state: Mutex<RngState>,
}

impl CannContext {
    fn init(device_index: u16) -> CannResult<Self> {
        let runtime = Arc::new(CannRuntime::init(i32::from(device_index))?);
        let workspace = WorkspaceArena::new(&runtime, DEFAULT_WORKSPACE_BYTES)?;
        BOUND_DEVICE.with(|cell| cell.set(Some(device_index)));
        Ok(Self {
            device_index,
            runtime,
            workspace: Mutex::new(workspace),
            inflight: Mutex::new(Vec::new()),
            rng_state: Mutex::new(RngState::default()),
        })
    }

    /// Binds this device's CANN context to the calling OS thread if not already bound.
    pub fn bind_thread(&self) -> CannResult<()> {
        let already_bound = BOUND_DEVICE.with(|cell| cell.get() == Some(self.device_index));
        if !already_bound {
            self.runtime.bind_current_thread()?;
            BOUND_DEVICE.with(|cell| cell.set(Some(self.device_index)));
        }
        Ok(())
    }

    /// Tracks a `DeviceBuffer` so it cannot be freed before the stream completes.
    pub fn track(&self, buf: &DeviceBuffer) {
        if buf.is_empty() {
            return;
        }
        let mut inflight = self.inflight.lock().expect("inflight lock");
        inflight.push(buf.clone());
    }

    /// Allocates `bytes` on HBM and tracks the allocation in the inflight queue.
    pub fn alloc_tracked(&self, bytes: usize) -> CannResult<DeviceBuffer> {
        if bytes == 0 {
            return self.runtime.alloc_device(0);
        }
        let maybe_sync = {
            let inflight = self.inflight.lock().expect("inflight lock");
            inflight.len() >= INFLIGHT_RECLAIM_THRESHOLD
        };
        if maybe_sync {
            self.sync_and_reclaim()?;
        }
        self.bind_thread()?;
        let buf = self.runtime.alloc_device(bytes)?;
        self.track(&buf);
        Ok(buf)
    }

    /// Executes a closure holding the serialized workspace lock on the default stream.
    ///
    /// Lock ordering invariant: always acquire `workspace` before `inflight`.
    pub fn with_workspace<T>(
        &self,
        f: impl FnOnce(&CannRuntime, &mut WorkspaceArena) -> CannResult<T>,
    ) -> CannResult<T> {
        self.bind_thread()?;
        let mut ws = self.workspace.lock().expect("workspace lock");
        f(&self.runtime, &mut ws)
    }

    /// Synchronizes the default stream and drops all previously tracked buffer clones.
    ///
    /// Buffers still held by live `CannTensor` handles retain `strong_count >= 1` and stay valid;
    /// dead temporary allocations drop cleanly only after NPU execution completes.
    pub fn sync_and_reclaim(&self) -> CannResult<()> {
        self.bind_thread()?;
        let drained = {
            let _ws = self.workspace.lock().expect("workspace lock");
            let drained = {
                let mut inflight = self.inflight.lock().expect("inflight lock");
                mem::take(&mut *inflight)
            };
            self.runtime.default_stream().synchronize()?;
            drained
        };
        drop(drained);
        Ok(())
    }

    /// Copies bytes synchronously from device to host after synchronizing the default stream.
    pub fn d2h_sync(&self, dst: &mut [u8], src: &DeviceBuffer) -> CannResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.sync_and_reclaim()?;
        self.runtime.d2h(dst, src)
    }

    /// Copies bytes synchronously from host to device.
    pub fn h2d_sync(&self, dst: &DeviceBuffer, src: &[u8]) -> CannResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.bind_thread()?;
        self.runtime.h2d(dst, src)
    }

    /// Sets the per-device RNG seed.
    pub fn set_seed(&self, seed: u64) {
        let mut rng = self.rng_state.lock().expect("rng lock");
        rng.reseed(seed);
    }
}

thread_local! {
    static BOUND_DEVICE: Cell<Option<u16>> = const { Cell::new(None) };
}

static CONTEXTS: OnceLock<Mutex<HashMap<u16, Arc<CannContext>>>> = OnceLock::new();

fn context_map() -> &'static Mutex<HashMap<u16, Arc<CannContext>>> {
    CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns the already-initialized [`CannContext`] for `device_index`, if present.
pub fn get_context_if_initialized(device_index: u16) -> Option<Arc<CannContext>> {
    let map = context_map().lock().expect("contexts lock");
    map.get(&device_index).cloned()
}

/// Lazily initializes and returns the shared [`CannContext`] for `device_index`.
pub fn get_or_init_context(device_index: u16) -> CannResult<Arc<CannContext>> {
    if let Some(ctx) = get_context_if_initialized(device_index) {
        return Ok(ctx);
    }
    let mut map = context_map().lock().expect("contexts lock");
    if let Some(ctx) = map.get(&device_index) {
        return Ok(Arc::clone(ctx));
    }
    let ctx = Arc::new(CannContext::init(device_index)?);
    map.insert(device_index, Arc::clone(&ctx));
    Ok(ctx)
}

/// Converts a [`CannError`] into Burn's [`ExecutionError`].
pub(crate) fn cann_err_to_exec(err: CannError) -> ExecutionError {
    ExecutionError::with_context(err.to_string())
}

/// Reports supported Burn [`DType`] capabilities for `CannBackend`.
pub fn cann_dtype_usage(dtype: DType) -> DTypeUsageSet {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => {
            DTypeUsage::Storage | DTypeUsage::Arithmetic | DTypeUsage::Accelerated
        }
        DType::F64 => DTypeUsage::Storage.into(),
        DType::I8
        | DType::I16
        | DType::I32
        | DType::I64
        | DType::U8
        | DType::U32
        | DType::Bool(BoolStore::Native | BoolStore::U8) => DTypeUsage::general(),
        DType::Flex32 | DType::U16 | DType::U64 | DType::Bool(BoolStore::U32) | DType::QFloat(_) => {
            DTypeUsageSet::empty()
        }
    }
}

/// Queries visible Ascend device count; returns `0` if CANN libraries or devices are unavailable.
pub fn cann_device_count() -> usize {
    if let Some(ctx) = get_context_if_initialized(0) {
        return ctx.runtime.device_count().unwrap_or(0) as usize;
    }
    match get_or_init_context(0) {
        Ok(ctx) => ctx.runtime.device_count().unwrap_or(0) as usize,
        Err(_) => 0,
    }
}
