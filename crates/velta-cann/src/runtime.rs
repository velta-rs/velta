//! Safe RAII runtime types: `CannRuntime`, `DeviceBuffer`, `HostPinnedBuf`, `Stream`, `Event`,
//! `DType`, `Format`, `MemInfo`, and `SymbolReport`.

use std::fmt;
use std::sync::Arc;

use crate::aclnn::AclnnOps;
use crate::error::{CannError, CannResult};
use crate::ffi::abi;
use crate::ffi::handles::{
    DeviceContext, RawDeviceSlab, RawEvent, RawHostPinned, RawStream,
};

/// Element data types verified against CANN 9.2.1 `aclDataType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    I16,
    I32,
    I64,
    U8,
    U32,
    Bool,
    I4,
    /// Microscaling (MX) 8-bit unsigned exponent scale (`ACL_FLOAT8_E8M0 = 37`).
    F8E8M0,
    /// Native packed 4-bit MXFP4 float (`ACL_FLOAT4_E2M1 = 40`, 2 elements per byte).
    F4E2M1,
    /// IEEE/OCP 8-bit floating point E4M3FN (`ACL_FLOAT8_E4M3FN = 36`, 1 byte per element).
    F8E4M3FN,
    F64,
}

impl DType {
    /// Returns the number of bytes required to store `num_elems` elements of this dtype.
    ///
    /// For packed 4-bit types (`DType::I4`, `DType::F4E2M1`), two elements share one byte (`div_ceil(2)`).
    pub fn byte_len(self, num_elems: usize) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => num_elems * 4,
            DType::F16 | DType::BF16 | DType::I16 => num_elems * 2,
            DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 | DType::F8E4M3FN => num_elems,
            DType::I64 | DType::F64 => num_elems * 8,
            DType::I4 | DType::F4E2M1 => num_elems.div_ceil(2),
        }
    }

    /// Overflow-checked variant of [`DType::byte_len`].
    pub fn checked_byte_len(self, num_elems: usize) -> Option<usize> {
        match self {
            DType::F32 | DType::I32 | DType::U32 => num_elems.checked_mul(4),
            DType::F16 | DType::BF16 | DType::I16 => num_elems.checked_mul(2),
            DType::I8 | DType::U8 | DType::Bool | DType::F8E8M0 | DType::F8E4M3FN => {
                Some(num_elems)
            }
            DType::I64 | DType::F64 => num_elems.checked_mul(8),
            DType::I4 | DType::F4E2M1 => Some(num_elems.div_ceil(2)),
        }
    }

    /// Converts to the verified CANN 9.2.1 `aclDataType` integer enum value.
    pub fn to_acl(self) -> i32 {
        match self {
            DType::F32 => abi::ACL_FLOAT,
            DType::F16 => abi::ACL_FLOAT16,
            DType::BF16 => abi::ACL_BF16,
            DType::I8 => abi::ACL_INT8,
            DType::I16 => abi::ACL_INT16,
            DType::I32 => abi::ACL_INT32,
            DType::I64 => abi::ACL_INT64,
            DType::U8 => abi::ACL_UINT8,
            DType::U32 => abi::ACL_UINT32,
            DType::Bool => abi::ACL_BOOL,
            DType::I4 => abi::ACL_INT4,
            DType::F8E8M0 => abi::ACL_FLOAT8_E8M0,
            DType::F4E2M1 => abi::ACL_FLOAT4_E2M1,
            DType::F8E4M3FN => abi::ACL_FLOAT8_E4M3FN,
            DType::F64 => abi::ACL_DOUBLE,
        }
    }
}

/// Typed host scalar value accepted by `aclCreateScalar` in ACLNN operators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    F32(f32),
    F64(f64),
    F16Bits(u16),
    BF16Bits(u16),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U32(u32),
    Bool(bool),
}

impl Scalar {
    /// Returns the matching [`DType`] for this scalar value.
    pub fn dtype(self) -> DType {
        match self {
            Scalar::F32(_) => DType::F32,
            Scalar::F64(_) => DType::F64,
            Scalar::F16Bits(_) => DType::F16,
            Scalar::BF16Bits(_) => DType::BF16,
            Scalar::I8(_) => DType::I8,
            Scalar::I16(_) => DType::I16,
            Scalar::I32(_) => DType::I32,
            Scalar::I64(_) => DType::I64,
            Scalar::U8(_) => DType::U8,
            Scalar::U32(_) => DType::U32,
            Scalar::Bool(_) => DType::Bool,
        }
    }
}

macro_rules! impl_scalar_from {
    ($ty:ty, $variant:ident) => {
        impl From<$ty> for Scalar {
            fn from(value: $ty) -> Self {
                Scalar::$variant(value)
            }
        }
    };
}

impl_scalar_from!(f32, F32);
impl_scalar_from!(f64, F64);
impl_scalar_from!(i8, I8);
impl_scalar_from!(i16, I16);
impl_scalar_from!(i32, I32);
impl_scalar_from!(i64, I64);
impl_scalar_from!(u8, U8);
impl_scalar_from!(u32, U32);
impl_scalar_from!(bool, Bool);

/// Resolved shared library paths and inferred CANN installation root used at runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedLibraries {
    pub ascendcl: String,
    pub nnopbase: String,
    pub opapi: String,
    pub cann_root: Option<String>,
}

impl fmt::Display for LoadedLibraries {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "root={} ascendcl={} nnopbase={} opapi={}",
            self.cann_root.as_deref().unwrap_or("unknown"),
            self.ascendcl,
            self.nnopbase,
            self.opapi
        )
    }
}

/// Tensor memory layout formats verified against CANN 9.2.1 `aclFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    Nchw,
    Nd,
    FractalNz,
    Ncl,
}

impl Format {
    /// Converts to the verified CANN 9.2.1 `aclFormat` integer enum value.
    pub fn to_acl(self) -> i32 {
        match self {
            Format::Nchw => abi::ACL_FORMAT_NCHW,
            Format::Nd => abi::ACL_FORMAT_ND,
            Format::FractalNz => abi::ACL_FORMAT_FRACTAL_NZ,
            Format::Ncl => abi::ACL_FORMAT_NCL,
        }
    }
}

/// Device HBM memory availability snapshot returned by [`CannRuntime::mem_info`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

/// Availability report of optional AclGraph and ACLNN symbols in the loaded CANN libraries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolReport {
    pub acl_graph: bool,
    pub has_trans_matmul_weight: bool,
    pub has_matmul_weight_nz: bool,
    pub has_weight_quant_batch_matmul_nz: bool,
    pub has_moe_gating_top_k_softmax_v2: bool,
    pub has_grouped_matmul_v4: bool,
    pub has_swi_glu: bool,
    pub has_grouped_matmul_weight_nz: bool,
    pub has_dynamic_quant: bool,
    pub has_quant_batch_matmul_v3: bool,
    pub has_quant_matmul_v4: bool,
    pub has_add_rms_norm_dynamic_mx_quant: bool,
    pub has_swiglu_mx_quant: bool,
    pub has_grouped_matmul_mx_quant: bool,
    pub ops: Vec<(&'static str, bool)>,
}

impl SymbolReport {
    /// Returns `true` if the named ACLNN operator symbol pair is present.
    pub fn has_op(&self, name: &str) -> bool {
        self.ops
            .iter()
            .find(|(op, _)| *op == name)
            .is_some_and(|(_, ok)| *ok)
    }

    /// Returns the list of unavailable baseline ACLNN operator names.
    pub fn missing_ops(&self) -> Vec<&'static str> {
        self.ops
            .iter()
            .filter_map(|&(name, ok)| (!ok).then_some(name))
            .collect()
    }

    /// Number of available baseline CANN 9.2.1 ACLNN operators.
    pub fn available_count(&self) -> usize {
        self.ops.iter().filter(|(_, ok)| *ok).count()
    }

    /// Alias for [`SymbolReport::available_count`].
    pub fn count_available(&self) -> usize {
        self.available_count()
    }

    /// Total number of probed baseline CANN 9.2.1 ACLNN operators.
    pub fn total_count(&self) -> usize {
        self.ops.len()
    }

    /// Alias for [`SymbolReport::total_count`].
    pub fn total_ops(&self) -> usize {
        self.total_count()
    }

    /// Returns the optional Ascend 950PR quantization operator probe results (`dlsym` probe only).
    pub fn probe_950_ops(&self) -> Vec<(&'static str, bool)> {
        vec![
            ("aclnnDynamicQuant", self.has_dynamic_quant),
            ("aclnnQuantBatchMatmulV3", self.has_quant_batch_matmul_v3),
            ("aclnnQuantMatmulV4", self.has_quant_matmul_v4),
            (
                "aclnnAddRmsNormDynamicMxQuant",
                self.has_add_rms_norm_dynamic_mx_quant,
            ),
            ("aclnnSwigluMxQuant", self.has_swiglu_mx_quant),
            ("aclnnGroupedMatmulMxQuant", self.has_grouped_matmul_mx_quant),
        ]
    }
}

impl fmt::Display for SymbolReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "CANN Symbols: AclGraph={}, ACLNN ops={}/{}",
            self.acl_graph,
            self.available_count(),
            self.total_count()
        )?;
        let missing = self.missing_ops();
        if !missing.is_empty() {
            writeln!(f, "  Missing ops: {}", missing.join(", "))?;
        }
        let ops_950 = self.probe_950_ops();
        let avail_950 = ops_950.iter().filter(|(_, ok)| *ok).count();
        writeln!(f, "  950PR optional quant ops: {avail_950}/{}", ops_950.len())?;
        Ok(())
    }
}

/// Ascend NPU SoC generation family detected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SocFamily {
    Ascend910B,
    Ascend950,
    Ascend310P,
    Unknown,
}

impl fmt::Display for SocFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SocFamily::Ascend910B => f.write_str("Ascend910B"),
            SocFamily::Ascend950 => f.write_str("Ascend950"),
            SocFamily::Ascend310P => f.write_str("Ascend310P"),
            SocFamily::Unknown => f.write_str("Unknown"),
        }
    }
}

/// Classifies an Ascend SoC family from optional `aclrtGetSocName()` output and HBM capacity.
///
/// Matches known SoC name prefixes first (case-insensitive) and falls back to HBM capacity
/// (`>= 96 GiB` -> `SocFamily::Ascend950`) when the SoC name is unavailable.
pub fn classify_soc_family(soc_name: Option<&str>, hbm_total_bytes: usize) -> SocFamily {
    if let Some(raw) = soc_name {
        let upper = raw.trim().to_ascii_uppercase();
        if !upper.is_empty() {
            if upper.contains("950") {
                return SocFamily::Ascend950;
            }
            if upper.contains("910B") || upper.contains("910C") || upper.contains("910_93") {
                return SocFamily::Ascend910B;
            }
            if upper.contains("310P") {
                return SocFamily::Ascend310P;
            }
        }
    }

    const GIB_96: usize = 96 * 1024 * 1024 * 1024;
    if hbm_total_bytes >= GIB_96 {
        SocFamily::Ascend950
    } else {
        SocFamily::Unknown
    }
}

/// Hardware and operator capability snapshot returned by [`CannRuntime::hardware_profile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub soc_name: Option<String>,
    pub soc_family: SocFamily,
    pub device_id: i32,
    pub hbm_free_bytes: usize,
    pub hbm_total_bytes: usize,
    pub has_acl_graph: bool,
    pub has_fractal_nz: bool,
    pub has_moe_ops: bool,
    pub has_gdn_ops: bool,
    pub has_fp8_quant_ops: bool,
    pub has_mxfp4_quant_ops: bool,
    pub supports_fp32_gdn_default: bool,
}

impl HardwareProfile {
    /// Builds a [`HardwareProfile`] from probed SoC name, HBM info, and symbol report.
    pub fn from_probe(
        device_id: i32,
        soc_name: Option<String>,
        mem: MemInfo,
        report: &SymbolReport,
    ) -> Self {
        let soc_family = classify_soc_family(soc_name.as_deref(), mem.total_bytes);
        let has_fractal_nz = report.has_trans_matmul_weight && report.has_matmul_weight_nz;
        let has_moe_ops = report.has_moe_gating_top_k_softmax_v2 && report.has_grouped_matmul_v4;
        let has_gdn_ops = report.has_op("aclnnChunkGatedDeltaRule")
            && report.has_op("aclnnRecurrentGatedDeltaRule");
        let is_950 = matches!(soc_family, SocFamily::Ascend950);
        // `aclnnDynamicQuant`/`aclnnQuantBatchMatmulV3` also exist on 910B4 for INT8 W8A8;
        // native FP8 & MXFP4 quant paths require Ascend 950 hardware (raw SymbolReport stays unfiltered).
        let has_fp8_quant_ops = is_950
            && report.has_dynamic_quant
            && (report.has_quant_batch_matmul_v3 || report.has_quant_matmul_v4);
        let has_mxfp4_quant_ops = is_950
            && (report.has_add_rms_norm_dynamic_mx_quant
                || report.has_swiglu_mx_quant
                || report.has_grouped_matmul_mx_quant);
        let supports_fp32_gdn_default = is_950;

        Self {
            soc_name,
            soc_family,
            device_id,
            hbm_free_bytes: mem.free_bytes,
            hbm_total_bytes: mem.total_bytes,
            has_acl_graph: report.acl_graph,
            has_fractal_nz,
            has_moe_ops,
            has_gdn_ops,
            has_fp8_quant_ops,
            has_mxfp4_quant_ops,
            supports_fp32_gdn_default,
        }
    }
}

impl fmt::Display for HardwareProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.soc_name.as_deref().unwrap_or("unknown");
        write!(
            f,
            "Ascend dev={} soc={} family={} HBM={:.1}/{:.1}GiB graph={} nz={} moe={} gdn={} fp8={} mxfp4={} fp32_gdn={}",
            self.device_id,
            name,
            self.soc_family,
            self.hbm_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.hbm_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.has_acl_graph,
            self.has_fractal_nz,
            self.has_moe_ops,
            self.has_gdn_ops,
            self.has_fp8_quant_ops,
            self.has_mxfp4_quant_ops,
            self.supports_fp32_gdn_default
        )
    }
}

/// Cheaply cloneable (`Arc`-backed) view into a device HBM allocation slab.
#[derive(Debug, Clone)]
pub struct DeviceBuffer {
    slab: Arc<RawDeviceSlab>,
    byte_offset: usize,
    byte_len: usize,
}

impl DeviceBuffer {
    pub(crate) fn from_slab(slab: Arc<RawDeviceSlab>, byte_len: usize) -> Self {
        Self {
            slab,
            byte_offset: 0,
            byte_len,
        }
    }

    pub(crate) fn slab(&self) -> &RawDeviceSlab {
        &self.slab
    }

    pub(crate) fn same_context(&self, ctx: &Arc<DeviceContext>) -> bool {
        self.slab.same_context(ctx)
    }

    /// Returns a host-only mock buffer of `byte_len` bytes for unit testing without NPU hardware.
    pub fn mock_for_test(byte_len: usize) -> Self {
        Self {
            slab: RawDeviceSlab::mock(byte_len),
            byte_offset: 0,
            byte_len,
        }
    }

    /// Byte length of this buffer slice.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Byte offset of this slice relative to the underlying HBM slab.
    pub fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    /// Returns `true` if `byte_len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Returns `true` if no other [`DeviceBuffer`] (or `TensorView` / subslice) shares
    /// ownership of the underlying HBM slab.
    ///
    /// Used by higher-level async lifetime trackers to release dead temporary slabs after
    /// stream synchronization while keeping still-referenced caller tensors pinned.
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.slab) == 1
    }

    /// Returns a bounds-checked zero-copy sub-buffer sharing the same underlying HBM slab.
    pub fn subslice(&self, offset: usize, len: usize) -> CannResult<Self> {
        let end = offset.checked_add(len).ok_or(CannError::OutOfBounds {
            offset,
            len,
            capacity: self.byte_len,
        })?;
        if end > self.byte_len {
            return Err(CannError::OutOfBounds {
                offset,
                len,
                capacity: self.byte_len,
            });
        }
        let new_offset = self
            .byte_offset
            .checked_add(offset)
            .ok_or(CannError::OutOfBounds {
                offset,
                len,
                capacity: self.byte_len,
            })?;
        Ok(Self {
            slab: Arc::clone(&self.slab),
            byte_offset: new_offset,
            byte_len: len,
        })
    }
}

/// Convenience helper creating a host-only mock [`DeviceBuffer`] for unit tests without NPU hardware.
pub fn create_mock_buffer_for_test(byte_len: usize) -> DeviceBuffer {
    DeviceBuffer::mock_for_test(byte_len)
}

/// RAII host page-locked (pinned) memory buffer allocated via `aclrtMallocHost`.
#[derive(Debug)]
pub struct HostPinnedBuf {
    raw: RawHostPinned,
}

impl HostPinnedBuf {
    pub(crate) fn raw(&self) -> &RawHostPinned {
        &self.raw
    }

    pub(crate) fn raw_mut(&mut self) -> &mut RawHostPinned {
        &mut self.raw
    }

    pub(crate) fn same_context(&self, ctx: &Arc<DeviceContext>) -> bool {
        self.raw.same_context(ctx)
    }

    pub fn len(&self) -> usize {
        self.raw.len()
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    pub fn as_slice(&self) -> &[u8] {
        self.raw.as_slice()
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.raw.as_mut_slice()
    }
}

/// RAII Ascend NPU execution stream (`aclrtStream`).
#[derive(Debug)]
pub struct Stream {
    raw: RawStream,
}

impl Stream {
    pub(crate) fn raw(&self) -> &RawStream {
        &self.raw
    }

    pub(crate) fn same_context(&self, ctx: &Arc<DeviceContext>) -> bool {
        self.raw.same_context(ctx)
    }

    /// Blocks the host thread until all queued tasks on this stream finish.
    pub fn synchronize(&self) -> CannResult<()> {
        self.raw.synchronize()
    }

    /// Makes all future tasks on this stream wait until `ev` has been signaled.
    pub fn wait_event(&self, ev: &Event) -> CannResult<()> {
        self.raw.wait_event(&ev.raw)
    }
}

/// RAII Ascend NPU event (`aclrtEvent`) for cross-stream synchronization and timing.
#[derive(Debug)]
pub struct Event {
    raw: RawEvent,
}

impl Event {
    /// Records this event onto `stream`.
    pub fn record(&self, stream: &Stream) -> CannResult<()> {
        self.raw.record(stream.raw())
    }

    /// Blocks the host thread until this event completes.
    pub fn synchronize(&self) -> CannResult<()> {
        self.raw.synchronize()
    }

    /// Returns elapsed device time in milliseconds between `self` (start) and `end`.
    pub fn elapsed_ms(&self, end: &Event) -> CannResult<f32> {
        self.raw.elapsed_ms(&end.raw)
    }
}

/// Safe RAII owner of an initialized Ascend CANN device runtime and default execution stream.
#[derive(Debug)]
pub struct CannRuntime {
    // Drop order is critical: `default_stream` MUST drop before `ctx`!
    default_stream: Stream,
    ctx: Arc<DeviceContext>,
}

impl CannRuntime {
    /// Initializes CANN via runtime `dlopen`, binds `device_id`, and creates the default stream.
    pub fn init(device_id: i32) -> CannResult<Self> {
        let ctx = DeviceContext::init(device_id)?;
        let default_stream = Stream {
            raw: ctx.create_stream()?,
        };
        Ok(Self {
            default_stream,
            ctx,
        })
    }

    pub(crate) fn ctx(&self) -> &Arc<DeviceContext> {
        &self.ctx
    }

    /// Returns the logical Ascend device ID bound to this runtime.
    pub fn device_id(&self) -> i32 {
        self.ctx.device_id()
    }

    /// Binds this runtime's device context to the calling OS thread (for multi-threaded workers).
    pub fn bind_current_thread(&self) -> CannResult<()> {
        self.ctx.bind_current_thread()
    }

    /// Queries the number of Ascend devices visible in this environment.
    pub fn device_count(&self) -> CannResult<u32> {
        self.ctx.device_count()
    }

    /// Queries free and total HBM memory on the active Ascend device.
    pub fn mem_info(&self) -> CannResult<MemInfo> {
        let (free_bytes, total_bytes) = self.ctx.mem_info()?;
        Ok(MemInfo {
            free_bytes,
            total_bytes,
        })
    }

    /// Returns a reference to the runtime's default execution stream.
    pub fn default_stream(&self) -> &Stream {
        &self.default_stream
    }

    /// Creates a new independent NPU execution stream.
    pub fn create_stream(&self) -> CannResult<Stream> {
        Ok(Stream {
            raw: self.ctx.create_stream()?,
        })
    }

    /// Creates a new NPU synchronization/timing event.
    pub fn create_event(&self) -> CannResult<Event> {
        Ok(Event {
            raw: self.ctx.create_event()?,
        })
    }

    /// Allocates `bytes` of HBM device memory managed by an RAII `DeviceBuffer`.
    pub fn alloc_device(&self, bytes: usize) -> CannResult<DeviceBuffer> {
        let slab = self.ctx.alloc_device_slab(bytes)?;
        Ok(DeviceBuffer::from_slab(slab, bytes))
    }

    /// Allocates `bytes` of page-locked host memory for high-throughput H2D/D2H transfers.
    pub fn alloc_host_pinned(&self, bytes: usize) -> CannResult<HostPinnedBuf> {
        Ok(HostPinnedBuf {
            raw: self.ctx.alloc_host_pinned(bytes)?,
        })
    }

    /// Synchronously copies `src` host bytes to the start of `dst` device buffer.
    pub fn h2d(&self, dst: &DeviceBuffer, src: &[u8]) -> CannResult<()> {
        self.h2d_at(dst, 0, src)
    }

    /// Synchronously copies `src` host bytes into `dst` starting at `dst_offset`.
    pub fn h2d_at(&self, dst: &DeviceBuffer, dst_offset: usize, src: &[u8]) -> CannResult<()> {
        let end = dst_offset
            .checked_add(src.len())
            .ok_or(CannError::OutOfBounds {
                offset: dst_offset,
                len: src.len(),
                capacity: dst.byte_len(),
            })?;
        if end > dst.byte_len() {
            return Err(CannError::OutOfBounds {
                offset: dst_offset,
                len: src.len(),
                capacity: dst.byte_len(),
            });
        }
        let abs_offset = dst
            .byte_offset()
            .checked_add(dst_offset)
            .ok_or(CannError::OutOfBounds {
                offset: dst_offset,
                len: src.len(),
                capacity: dst.byte_len(),
            })?;
        self.ctx
            .h2d(dst.slab(), abs_offset, dst.byte_len() - dst_offset, src)
    }

    /// Synchronously copies `dst.len()` bytes from `src` device buffer into `dst` host slice.
    pub fn d2h(&self, dst: &mut [u8], src: &DeviceBuffer) -> CannResult<()> {
        if dst.len() > src.byte_len() {
            return Err(CannError::OutOfBounds {
                offset: 0,
                len: dst.len(),
                capacity: src.byte_len(),
            });
        }
        self.ctx.d2h(dst, src.slab(), src.byte_offset())
    }

    /// Asynchronously copies `byte_len` bytes from page-locked `src` host buffer to `dst` device
    /// buffer on `stream`.
    ///
    /// Callers must keep `src` alive and unmodified until `stream` completes this copy.
    pub fn h2d_pinned_async(
        &self,
        dst: &DeviceBuffer,
        src: &HostPinnedBuf,
        byte_len: usize,
        stream: &Stream,
    ) -> CannResult<()> {
        self.h2d_pinned_at_async(dst, 0, src, 0, byte_len, stream)
    }

    /// Asynchronously copies `byte_len` bytes from `src[src_offset..src_offset + byte_len]`
    /// (page-locked host memory) into `dst[dst_offset..dst_offset + byte_len]` (device HBM)
    /// on `stream`.
    ///
    /// Callers must keep `src` alive and unmodified until `stream` completes this copy.
    pub fn h2d_pinned_at_async(
        &self,
        dst: &DeviceBuffer,
        dst_offset: usize,
        src: &HostPinnedBuf,
        src_offset: usize,
        byte_len: usize,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_pinned_copy_bounds(dst_offset, dst.byte_len(), src_offset, src.len(), byte_len)?;
        if !dst.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "h2d_pinned_at_async: dst DeviceBuffer does not belong to this CannRuntime".into(),
            ));
        }
        if !src.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "h2d_pinned_at_async: src HostPinnedBuf does not belong to this CannRuntime".into(),
            ));
        }
        if !stream.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "h2d_pinned_at_async: stream does not belong to this CannRuntime".into(),
            ));
        }
        if byte_len == 0 {
            return Ok(());
        }
        let abs_dst_offset = dst
            .byte_offset()
            .checked_add(dst_offset)
            .ok_or(CannError::OutOfBounds {
                offset: dst_offset,
                len: byte_len,
                capacity: dst.byte_len(),
            })?;
        self.ctx.h2d_pinned_at_async(
            dst.slab(),
            abs_dst_offset,
            dst.byte_len() - dst_offset,
            src.raw(),
            src_offset,
            byte_len,
            stream.raw(),
        )
    }

    /// Asynchronously copies `byte_len` bytes from `src` device buffer into page-locked `dst`
    /// host buffer on `stream`.
    ///
    /// Callers must keep `dst` alive and unread/unmodified until `stream` completes this copy.
    pub fn d2h_pinned_async(
        &self,
        dst: &mut HostPinnedBuf,
        src: &DeviceBuffer,
        byte_len: usize,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_pinned_copy_bounds(0, dst.len(), 0, src.byte_len(), byte_len)?;
        if !dst.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "d2h_pinned_async: dst HostPinnedBuf does not belong to this CannRuntime".into(),
            ));
        }
        if !src.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "d2h_pinned_async: src DeviceBuffer does not belong to this CannRuntime".into(),
            ));
        }
        if !stream.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "d2h_pinned_async: stream does not belong to this CannRuntime".into(),
            ));
        }
        if byte_len == 0 {
            return Ok(());
        }
        self.ctx
            .d2h_pinned_async(dst.raw_mut(), src.slab(), src.byte_offset(), byte_len, stream.raw())
    }

    /// Asynchronously copies all bytes of `src` into `dst` on `stream`.
    pub fn d2d_async(
        &self,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        stream: &Stream,
    ) -> CannResult<()> {
        if src.byte_len() > dst.byte_len() {
            return Err(CannError::OutOfBounds {
                offset: 0,
                len: src.byte_len(),
                capacity: dst.byte_len(),
            });
        }
        self.ctx.d2d_async(
            dst.slab(),
            dst.byte_offset(),
            dst.byte_len(),
            src.slab(),
            src.byte_offset(),
            src.byte_len(),
            stream.raw(),
        )
    }

    /// Asynchronously copies a 2D pitched region from `src` to `dst` on `stream`
    /// (`aclrtMemcpy2dAsync`).
    #[allow(clippy::too_many_arguments)]
    pub fn d2d_2d_async(
        &self,
        dst: &DeviceBuffer,
        dst_pitch: usize,
        src: &DeviceBuffer,
        src_pitch: usize,
        width: usize,
        height: usize,
        stream: &Stream,
    ) -> CannResult<()> {
        validate_2d_copy_bounds(dst.byte_len(), dst_pitch, src.byte_len(), src_pitch, width, height)?;
        if !dst.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "d2d_2d_async: dst DeviceBuffer does not belong to this CannRuntime".into(),
            ));
        }
        if !src.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "d2d_2d_async: src DeviceBuffer does not belong to this CannRuntime".into(),
            ));
        }
        if !stream.same_context(&self.ctx) {
            return Err(CannError::InvalidArgument(
                "d2d_2d_async: stream does not belong to this CannRuntime".into(),
            ));
        }
        if width == 0 || height == 0 {
            return Ok(());
        }
        self.ctx.d2d_2d_async(
            dst.slab(),
            dst.byte_offset(),
            dst_pitch,
            src.slab(),
            src.byte_offset(),
            src_pitch,
            width,
            height,
            stream.raw(),
        )
    }

    /// Asynchronously zeroes all bytes of `dst` on `stream`.
    pub fn memset_zero_async(&self, dst: &DeviceBuffer, stream: &Stream) -> CannResult<()> {
        self.ctx
            .memset_zero_async(dst.slab(), dst.byte_offset(), dst.byte_len(), stream.raw())
    }

    /// Returns a lightweight operator dispatcher bound to this runtime.
    pub fn ops(&self) -> AclnnOps<'_> {
        AclnnOps::new(self)
    }

    /// Reports which optional AclGraph and ACLNN symbols are available in the loaded libraries.
    pub fn probe_symbols(&self) -> SymbolReport {
        self.ctx.probe_symbols()
    }

    /// Returns the resolved paths of the dynamically loaded CANN shared libraries.
    pub fn loaded_libraries(&self) -> LoadedLibraries {
        self.ctx.loaded_libraries()
    }

    /// Queries the SoC model name via optional `aclrtGetSocName()` if exported by `libascendcl.so`.
    pub fn soc_name(&self) -> Option<String> {
        self.ctx.soc_name()
    }

    /// Probes SoC family, HBM memory, and operator availability into a [`HardwareProfile`].
    pub fn hardware_profile(&self) -> HardwareProfile {
        let soc_name = self.soc_name();
        let mem = self.mem_info().unwrap_or(MemInfo {
            free_bytes: 0,
            total_bytes: 0,
        });
        let report = self.probe_symbols();
        HardwareProfile::from_probe(self.device_id(), soc_name, mem, &report)
    }
}

/// Validates byte offsets and copy length for asynchronous pinned host <-> device transfers.
pub(crate) fn validate_pinned_copy_bounds(
    dst_offset: usize,
    dst_len: usize,
    src_offset: usize,
    src_len: usize,
    byte_len: usize,
) -> CannResult<()> {
    let dst_end = dst_offset
        .checked_add(byte_len)
        .ok_or(CannError::OutOfBounds {
            offset: dst_offset,
            len: byte_len,
            capacity: dst_len,
        })?;
    if dst_end > dst_len {
        return Err(CannError::OutOfBounds {
            offset: dst_offset,
            len: byte_len,
            capacity: dst_len,
        });
    }
    let src_end = src_offset
        .checked_add(byte_len)
        .ok_or(CannError::OutOfBounds {
            offset: src_offset,
            len: byte_len,
            capacity: src_len,
        })?;
    if src_end > src_len {
        return Err(CannError::OutOfBounds {
            offset: src_offset,
            len: byte_len,
            capacity: src_len,
        });
    }
    Ok(())
}

/// Validates pitch and extent bounds for 2D asynchronous device-to-device memory copies.
pub(crate) fn validate_2d_copy_bounds(
    dst_len: usize,
    dst_pitch: usize,
    src_len: usize,
    src_pitch: usize,
    width: usize,
    height: usize,
) -> CannResult<()> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    if width > dst_pitch {
        return Err(CannError::InvalidArgument(format!(
            "d2d_2d_async width {width} exceeds dst_pitch {dst_pitch}"
        )));
    }
    if width > src_pitch {
        return Err(CannError::InvalidArgument(format!(
            "d2d_2d_async width {width} exceeds src_pitch {src_pitch}"
        )));
    }
    let dst_needed = (height - 1)
        .checked_mul(dst_pitch)
        .and_then(|v| v.checked_add(width))
        .ok_or(CannError::OutOfBounds {
            offset: 0,
            len: usize::MAX,
            capacity: dst_len,
        })?;
    if dst_needed > dst_len {
        return Err(CannError::OutOfBounds {
            offset: 0,
            len: dst_needed,
            capacity: dst_len,
        });
    }
    let src_needed = (height - 1)
        .checked_mul(src_pitch)
        .and_then(|v| v.checked_add(width))
        .ok_or(CannError::OutOfBounds {
            offset: 0,
            len: usize::MAX,
            capacity: src_len,
        })?;
    if src_needed > src_len {
        return Err(CannError::OutOfBounds {
            offset: 0,
            len: src_needed,
            capacity: src_len,
        });
    }
    Ok(())
}
