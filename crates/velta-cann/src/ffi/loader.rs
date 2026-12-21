//! Runtime `dlopen` loader for `libascendcl.so`, `libnnopbase.so`, and `libopapi.so`.

use std::ffi::{c_void, OsStr};
use std::fmt;
use std::sync::Arc;

use libloading::Library;

use crate::error::{CannError, CannResult};
use crate::ffi::abi::*;
use crate::runtime::SymbolReport;

const LIB_ASCENDCL: &str = "libascendcl.so";
const LIB_NNOPBASE: &str = "libnnopbase.so";
const LIB_OPAPI: &str = "libopapi.so";

#[derive(Clone, Copy)]
pub(crate) struct AclnnOpPair<W: Copy> {
    pub get_ws: W,
    pub exec: AclnnExecFn,
}

#[derive(Clone, Copy)]
pub(crate) struct RuntimeFns {
    pub acl_init: AclInitFn,
    #[allow(dead_code)]
    pub acl_finalize: AclFinalizeFn,
    pub aclrt_get_device_count: AclrtGetDeviceCountFn,
    pub aclrt_set_device: AclrtSetDeviceFn,
    pub aclrt_reset_device: AclrtResetDeviceFn,
    pub aclrt_create_stream: AclrtCreateStreamFn,
    pub aclrt_destroy_stream: AclrtDestroyStreamFn,
    pub aclrt_synchronize_stream: AclrtSynchronizeStreamFn,
    pub aclrt_create_event: AclrtCreateEventFn,
    pub aclrt_destroy_event: AclrtDestroyEventFn,
    pub aclrt_record_event: AclrtRecordEventFn,
    pub aclrt_synchronize_event: AclrtSynchronizeEventFn,
    pub aclrt_stream_wait_event: AclrtStreamWaitEventFn,
    pub aclrt_event_elapsed_time: AclrtEventElapsedTimeFn,
    pub aclrt_malloc: AclrtMallocFn,
    pub aclrt_free: AclrtFreeFn,
    pub aclrt_malloc_host: AclrtMallocHostFn,
    pub aclrt_free_host: AclrtFreeHostFn,
    pub aclrt_memcpy: AclrtMemcpyFn,
    pub aclrt_memcpy_async: AclrtMemcpyAsyncFn,
    #[allow(dead_code)]
    pub aclrt_memset: AclrtMemsetFn,
    pub aclrt_memset_async: AclrtMemsetAsyncFn,
    pub aclrt_get_mem_info: AclrtGetMemInfoFn,
    pub aclrt_get_soc_name: Option<AclrtGetSocNameFn>,
}

/// Optional Ascend 950PR quant operator availability probed via `dlsym` only.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Probe950Flags {
    pub has_dynamic_quant: bool,
    pub has_quant_batch_matmul_v3: bool,
    pub has_quant_matmul_v4: bool,
    pub has_add_rms_norm_dynamic_mx_quant: bool,
    pub has_swiglu_mx_quant: bool,
    pub has_grouped_matmul_mx_quant: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct GraphFns {
    pub capture_begin: AclmdlRICaptureBeginFn,
    pub capture_end: AclmdlRICaptureEndFn,
    pub execute_async: AclmdlRIExecuteAsyncFn,
    pub execute: AclmdlRIExecuteFn,
    pub destroy: AclmdlRIDestroyFn,
}

#[derive(Clone, Copy)]
pub(crate) struct MetaFns {
    pub acl_create_tensor: AclCreateTensorFn,
    pub acl_destroy_tensor: AclDestroyTensorFn,
    pub acl_create_scalar: AclCreateScalarFn,
    pub acl_destroy_scalar: AclDestroyScalarFn,
    pub acl_create_int_array: AclCreateIntArrayFn,
    pub acl_destroy_int_array: AclDestroyIntArrayFn,
    pub acl_create_tensor_list: AclCreateTensorListFn,
    pub acl_destroy_tensor_list: AclDestroyTensorListFn,
    pub acl_destroy_op_executor: Option<AclDestroyAclOpExecutorFn>,
}

#[derive(Clone, Copy)]
pub(crate) struct AclnnFns {
    pub mm: Option<AclnnOpPair<AclnnMatmulWsFn>>,
    pub matmul: Option<AclnnOpPair<AclnnMatmulWsFn>>,
    pub bmm: Option<AclnnOpPair<AclnnMatmulWsFn>>,
    pub rms_norm: Option<AclnnOpPair<AclnnRmsNormWsFn>>,
    pub add_rms_norm: Option<AclnnOpPair<AclnnAddRmsNormWsFn>>,
    pub rotary_pos_emb: Option<AclnnOpPair<AclnnRotaryPosEmbWsFn>>,
    pub silu: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub mul: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub muls: Option<AclnnOpPair<AclnnMulsWsFn>>,
    pub add: Option<AclnnOpPair<AclnnAddSubWsFn>>,
    pub inplace_add: Option<AclnnOpPair<AclnnInplaceAddWsFn>>,
    pub sub: Option<AclnnOpPair<AclnnAddSubWsFn>>,
    pub div: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub softmax: Option<AclnnOpPair<AclnnSoftmaxWsFn>>,
    pub cast: Option<AclnnOpPair<AclnnCastWsFn>>,
    pub embedding: Option<AclnnOpPair<AclnnBinaryWsFn>>,
    pub inplace_copy: Option<AclnnOpPair<AclnnInplaceCopyWsFn>>,
    pub sigmoid: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub softplus: Option<AclnnOpPair<AclnnSoftplusWsFn>>,
    pub exp: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub rsqrt: Option<AclnnOpPair<AclnnUnaryWsFn>>,
    pub argmax: Option<AclnnOpPair<AclnnArgMaxWsFn>>,
    pub prompt_flash_attention_v3: Option<AclnnOpPair<AclnnPromptFlashAttentionV3WsFn>>,
    pub incre_flash_attention_v4: Option<AclnnOpPair<AclnnIncreFlashAttentionV4WsFn>>,
    pub weight_quant_batch_matmul_v2: Option<AclnnOpPair<AclnnWeightQuantBatchMatmulV2WsFn>>,
    pub weight_quant_batch_matmul_v3: Option<AclnnOpPair<AclnnWeightQuantBatchMatmulV3WsFn>>,
    pub causal_conv1d_fn: Option<AclnnOpPair<AclnnCausalConv1dFnWsFn>>,
    pub causal_conv1d_update: Option<AclnnOpPair<AclnnCausalConv1dUpdateWsFn>>,
    pub chunk_gated_delta_rule: Option<AclnnOpPair<AclnnChunkGatedDeltaRuleWsFn>>,
    pub recurrent_gated_delta_rule: Option<AclnnOpPair<AclnnRecurrentGatedDeltaRuleWsFn>>,
    pub calculate_matmul_weight_size_v2: Option<AclnnCalculateMatmulWeightSizeV2Fn>,
    pub trans_matmul_weight: Option<AclnnOpPair<AclnnTransMatmulWeightWsFn>>,
    pub matmul_weight_nz: Option<AclnnOpPair<AclnnMatmulWsFn>>,
    pub weight_quant_batch_matmul_nz: Option<AclnnOpPair<AclnnWeightQuantBatchMatmulV2WsFn>>,
    pub moe_gating_top_k_softmax_v2: Option<AclnnOpPair<AclnnMoeGatingTopKSoftmaxV2WsFn>>,
    pub grouped_matmul_v4: Option<AclnnOpPair<AclnnGroupedMatmulV4WsFn>>,
    pub swi_glu: Option<AclnnOpPair<AclnnSwiGluWsFn>>,
    pub grouped_matmul_weight_nz: Option<AclnnOpPair<AclnnGroupedMatmulWeightNzWsFn>>,
}

/// Owns the dynamically loaded CANN shared libraries and resolved symbol tables.
///
/// Field drop order ensures libraries unload in reverse dependency order (`libopapi` ->
/// `libnnopbase` -> `libascendcl`) only after every handle holding `Arc<CannLibraries>` drops.
pub(crate) struct CannLibraries {
    pub runtime: RuntimeFns,
    pub graph: Option<GraphFns>,
    pub meta: MetaFns,
    pub aclnn: AclnnFns,
    pub probe_950: Probe950Flags,
    _opapi: Library,
    _nnopbase: Library,
    _ascendcl: Library,
}

impl fmt::Debug for CannLibraries {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CannLibraries")
            .field("acl_graph", &self.graph.is_some())
            .finish_non_exhaustive()
    }
}

// SAFETY: Resolved C function pointers and `libloading::Library` handles are immutable after load
// and safe to share across threads.
unsafe impl Send for CannLibraries {}
unsafe impl Sync for CannLibraries {}

#[cfg(unix)]
unsafe fn open_library_raw(path: &str) -> Result<Library, libloading::Error> {
    let flags = libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_GLOBAL;
    libloading::os::unix::Library::open(Some(path), flags).map(Into::into)
}

#[cfg(not(unix))]
unsafe fn open_library_raw(path: &str) -> Result<Library, libloading::Error> {
    Library::new(path)
}

pub(crate) fn candidate_library_paths(soname: &str) -> Vec<String> {
    let mut paths = vec![soname.to_string()];
    let arch_dir = if cfg!(target_arch = "x86_64") {
        "x86_64-linux"
    } else {
        "aarch64-linux"
    };

    if let Ok(home) = std::env::var("ASCEND_HOME_PATH") {
        let trimmed = home.trim_end_matches('/');
        if !trimmed.is_empty() {
            paths.push(format!("{trimmed}/{arch_dir}/lib64/{soname}"));
            if arch_dir != "aarch64-linux" {
                paths.push(format!("{trimmed}/aarch64-linux/lib64/{soname}"));
            }
            paths.push(format!("{trimmed}/lib64/{soname}"));
        }
    }

    paths.push(format!(
        "/usr/local/Ascend/cann-9.2.1/{arch_dir}/lib64/{soname}"
    ));
    if arch_dir != "aarch64-linux" {
        paths.push(format!(
            "/usr/local/Ascend/cann-9.2.1/aarch64-linux/lib64/{soname}"
        ));
    }

    if soname == LIB_OPAPI {
        let opp_arch = if cfg!(target_arch = "x86_64") {
            "x86_64"
        } else {
            "aarch64"
        };
        paths.push(format!(
            "/usr/local/Ascend/cann-9.2.1/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/{opp_arch}/{soname}"
        ));
    }

    paths.push(format!(
        "/usr/local/Ascend/ascend-toolkit/latest/{arch_dir}/lib64/{soname}"
    ));

    paths
}

unsafe fn load_library(soname: &str) -> CannResult<Library> {
    let candidates = candidate_library_paths(soname);
    let mut last_err = String::new();
    for path in &candidates {
        match open_library_raw(path) {
            Ok(lib) => return Ok(lib),
            Err(err) => last_err = err.to_string(),
        }
    }
    Err(CannError::LibraryLoad {
        lib: soname.to_string(),
        message: format!("{last_err} (tried: {})", candidates.join(", ")),
    })
}

unsafe fn load_required<T: Copy>(
    lib: &Library,
    lib_name: &'static str,
    symbol_cstr: &'static [u8],
    symbol_name: &'static str,
) -> CannResult<T> {
    lib.get::<T>(symbol_cstr)
        .map(|sym| *sym)
        .map_err(|_| CannError::MissingSymbol {
            lib: lib_name,
            symbol: symbol_name,
        })
}

unsafe fn load_optional<T: Copy>(lib: &Library, symbol_cstr: &'static [u8]) -> Option<T> {
    lib.get::<T>(symbol_cstr).ok().map(|sym| *sym)
}

unsafe fn has_symbol(lib: &Library, symbol_cstr: &'static [u8]) -> bool {
    lib.get::<*const c_void>(symbol_cstr).is_ok()
}

unsafe fn load_op_pair<W: Copy>(
    lib: &Library,
    ws_sym: &'static [u8],
    exec_sym: &'static [u8],
) -> Option<AclnnOpPair<W>> {
    let get_ws = load_optional::<W>(lib, ws_sym)?;
    let exec = load_optional::<AclnnExecFn>(lib, exec_sym)?;
    Some(AclnnOpPair { get_ws, exec })
}

impl CannLibraries {
    /// Sets `ASCEND_COREDUMP_SIGNAL=none` (if not already set) and dynamically loads the CANN 9.2.1
    /// shared libraries. Must be called under `ACL_PROCESS_LOCK` to avoid concurrent env mutation.
    pub(crate) fn load() -> CannResult<Arc<Self>> {
        // Mandatory signal safety guard BEFORE dlopen so Ascend driver never hijacks Rust signals.
        if std::env::var_os("ASCEND_COREDUMP_SIGNAL").as_deref() != Some(OsStr::new("none")) {
            std::env::set_var("ASCEND_COREDUMP_SIGNAL", "none");
        }

        // SAFETY: Libraries are loaded in exact dependency order (`libascendcl` -> `libnnopbase` ->
        // `libopapi`) with `RTLD_NOW | RTLD_GLOBAL` on Unix, and kept alive for the entire lifetime
        // of all extracted function pointers inside `Self`.
        unsafe {
            let ascendcl = load_library(LIB_ASCENDCL)?;
            let nnopbase = load_library(LIB_NNOPBASE)?;
            let opapi = load_library(LIB_OPAPI)?;

            let runtime = RuntimeFns {
                acl_init: load_required(&ascendcl, LIB_ASCENDCL, b"aclInit\0", "aclInit")?,
                acl_finalize: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclFinalize\0",
                    "aclFinalize",
                )?,
                aclrt_get_device_count: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtGetDeviceCount\0",
                    "aclrtGetDeviceCount",
                )?,
                aclrt_set_device: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtSetDevice\0",
                    "aclrtSetDevice",
                )?,
                aclrt_reset_device: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtResetDevice\0",
                    "aclrtResetDevice",
                )?,
                aclrt_create_stream: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtCreateStream\0",
                    "aclrtCreateStream",
                )?,
                aclrt_destroy_stream: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtDestroyStream\0",
                    "aclrtDestroyStream",
                )?,
                aclrt_synchronize_stream: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtSynchronizeStream\0",
                    "aclrtSynchronizeStream",
                )?,
                aclrt_create_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtCreateEvent\0",
                    "aclrtCreateEvent",
                )?,
                aclrt_destroy_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtDestroyEvent\0",
                    "aclrtDestroyEvent",
                )?,
                aclrt_record_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtRecordEvent\0",
                    "aclrtRecordEvent",
                )?,
                aclrt_synchronize_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtSynchronizeEvent\0",
                    "aclrtSynchronizeEvent",
                )?,
                aclrt_stream_wait_event: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtStreamWaitEvent\0",
                    "aclrtStreamWaitEvent",
                )?,
                aclrt_event_elapsed_time: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtEventElapsedTime\0",
                    "aclrtEventElapsedTime",
                )?,
                aclrt_malloc: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMalloc\0",
                    "aclrtMalloc",
                )?,
                aclrt_free: load_required(&ascendcl, LIB_ASCENDCL, b"aclrtFree\0", "aclrtFree")?,
                aclrt_malloc_host: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMallocHost\0",
                    "aclrtMallocHost",
                )?,
                aclrt_free_host: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtFreeHost\0",
                    "aclrtFreeHost",
                )?,
                aclrt_memcpy: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMemcpy\0",
                    "aclrtMemcpy",
                )?,
                aclrt_memcpy_async: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMemcpyAsync\0",
                    "aclrtMemcpyAsync",
                )?,
                aclrt_memset: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMemset\0",
                    "aclrtMemset",
                )?,
                aclrt_memset_async: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtMemsetAsync\0",
                    "aclrtMemsetAsync",
                )?,
                aclrt_get_mem_info: load_required(
                    &ascendcl,
                    LIB_ASCENDCL,
                    b"aclrtGetMemInfo\0",
                    "aclrtGetMemInfo",
                )?,
                aclrt_get_soc_name: load_optional(&ascendcl, b"aclrtGetSocName\0"),
            };

            let graph = (|| {
                Some(GraphFns {
                    capture_begin: load_optional(&ascendcl, b"aclmdlRICaptureBegin\0")?,
                    capture_end: load_optional(&ascendcl, b"aclmdlRICaptureEnd\0")?,
                    execute_async: load_optional(&ascendcl, b"aclmdlRIExecuteAsync\0")?,
                    execute: load_optional(&ascendcl, b"aclmdlRIExecute\0")?,
                    destroy: load_optional(&ascendcl, b"aclmdlRIDestroy\0")?,
                })
            })();

            let meta = MetaFns {
                acl_create_tensor: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclCreateTensor\0",
                    "aclCreateTensor",
                )?,
                acl_destroy_tensor: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclDestroyTensor\0",
                    "aclDestroyTensor",
                )?,
                acl_create_scalar: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclCreateScalar\0",
                    "aclCreateScalar",
                )?,
                acl_destroy_scalar: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclDestroyScalar\0",
                    "aclDestroyScalar",
                )?,
                acl_create_int_array: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclCreateIntArray\0",
                    "aclCreateIntArray",
                )?,
                acl_destroy_int_array: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclDestroyIntArray\0",
                    "aclDestroyIntArray",
                )?,
                acl_create_tensor_list: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclCreateTensorList\0",
                    "aclCreateTensorList",
                )?,
                acl_destroy_tensor_list: load_required(
                    &nnopbase,
                    LIB_NNOPBASE,
                    b"aclDestroyTensorList\0",
                    "aclDestroyTensorList",
                )?,
                acl_destroy_op_executor: load_optional(&opapi, b"aclDestroyAclOpExecutor\0")
                    .or_else(|| load_optional(&nnopbase, b"aclDestroyAclOpExecutor\0")),
            };

            let aclnn = AclnnFns {
                mm: load_op_pair(&opapi, b"aclnnMmGetWorkspaceSize\0", b"aclnnMm\0"),
                matmul: load_op_pair(&opapi, b"aclnnMatmulGetWorkspaceSize\0", b"aclnnMatmul\0"),
                bmm: load_op_pair(
                    &opapi,
                    b"aclnnBatchMatMulGetWorkspaceSize\0",
                    b"aclnnBatchMatMul\0",
                ),
                rms_norm: load_op_pair(
                    &opapi,
                    b"aclnnRmsNormGetWorkspaceSize\0",
                    b"aclnnRmsNorm\0",
                ),
                add_rms_norm: load_op_pair(
                    &opapi,
                    b"aclnnAddRmsNormGetWorkspaceSize\0",
                    b"aclnnAddRmsNorm\0",
                ),
                rotary_pos_emb: load_op_pair(
                    &opapi,
                    b"aclnnRotaryPositionEmbeddingGetWorkspaceSize\0",
                    b"aclnnRotaryPositionEmbedding\0",
                ),
                silu: load_op_pair(&opapi, b"aclnnSiluGetWorkspaceSize\0", b"aclnnSilu\0"),
                mul: load_op_pair(&opapi, b"aclnnMulGetWorkspaceSize\0", b"aclnnMul\0"),
                muls: load_op_pair(&opapi, b"aclnnMulsGetWorkspaceSize\0", b"aclnnMuls\0"),
                add: load_op_pair(&opapi, b"aclnnAddGetWorkspaceSize\0", b"aclnnAdd\0"),
                inplace_add: load_op_pair(
                    &opapi,
                    b"aclnnInplaceAddGetWorkspaceSize\0",
                    b"aclnnInplaceAdd\0",
                ),
                sub: load_op_pair(&opapi, b"aclnnSubGetWorkspaceSize\0", b"aclnnSub\0"),
                div: load_op_pair(&opapi, b"aclnnDivGetWorkspaceSize\0", b"aclnnDiv\0"),
                softmax: load_op_pair(&opapi, b"aclnnSoftmaxGetWorkspaceSize\0", b"aclnnSoftmax\0"),
                cast: load_op_pair(&opapi, b"aclnnCastGetWorkspaceSize\0", b"aclnnCast\0"),
                embedding: load_op_pair(
                    &opapi,
                    b"aclnnEmbeddingGetWorkspaceSize\0",
                    b"aclnnEmbedding\0",
                ),
                inplace_copy: load_op_pair(
                    &opapi,
                    b"aclnnInplaceCopyGetWorkspaceSize\0",
                    b"aclnnInplaceCopy\0",
                ),
                sigmoid: load_op_pair(&opapi, b"aclnnSigmoidGetWorkspaceSize\0", b"aclnnSigmoid\0"),
                softplus: load_op_pair(
                    &opapi,
                    b"aclnnSoftplusGetWorkspaceSize\0",
                    b"aclnnSoftplus\0",
                ),
                exp: load_op_pair(&opapi, b"aclnnExpGetWorkspaceSize\0", b"aclnnExp\0"),
                rsqrt: load_op_pair(&opapi, b"aclnnRsqrtGetWorkspaceSize\0", b"aclnnRsqrt\0"),
                argmax: load_op_pair(&opapi, b"aclnnArgMaxGetWorkspaceSize\0", b"aclnnArgMax\0"),
                prompt_flash_attention_v3: load_op_pair(
                    &opapi,
                    b"aclnnPromptFlashAttentionV3GetWorkspaceSize\0",
                    b"aclnnPromptFlashAttentionV3\0",
                ),
                incre_flash_attention_v4: load_op_pair(
                    &opapi,
                    b"aclnnIncreFlashAttentionV4GetWorkspaceSize\0",
                    b"aclnnIncreFlashAttentionV4\0",
                ),
                weight_quant_batch_matmul_v2: load_op_pair(
                    &opapi,
                    b"aclnnWeightQuantBatchMatmulV2GetWorkspaceSize\0",
                    b"aclnnWeightQuantBatchMatmulV2\0",
                ),
                weight_quant_batch_matmul_v3: load_op_pair(
                    &opapi,
                    b"aclnnWeightQuantBatchMatmulV3GetWorkspaceSize\0",
                    b"aclnnWeightQuantBatchMatmulV3\0",
                ),
                causal_conv1d_fn: load_op_pair(
                    &opapi,
                    b"aclnnCausalConv1dFnGetWorkspaceSize\0",
                    b"aclnnCausalConv1dFn\0",
                ),
                causal_conv1d_update: load_op_pair(
                    &opapi,
                    b"aclnnCausalConv1dUpdateGetWorkspaceSize\0",
                    b"aclnnCausalConv1dUpdate\0",
                ),
                chunk_gated_delta_rule: load_op_pair(
                    &opapi,
                    b"aclnnChunkGatedDeltaRuleGetWorkspaceSize\0",
                    b"aclnnChunkGatedDeltaRule\0",
                ),
                recurrent_gated_delta_rule: load_op_pair(
                    &opapi,
                    b"aclnnRecurrentGatedDeltaRuleGetWorkspaceSize\0",
                    b"aclnnRecurrentGatedDeltaRule\0",
                ),
                calculate_matmul_weight_size_v2: load_optional(
                    &opapi,
                    b"aclnnCalculateMatmulWeightSizeV2\0",
                ),
                trans_matmul_weight: load_op_pair(
                    &opapi,
                    b"aclnnTransMatmulWeightGetWorkspaceSize\0",
                    b"aclnnTransMatmulWeight\0",
                ),
                matmul_weight_nz: load_op_pair(
                    &opapi,
                    b"aclnnMatmulWeightNzGetWorkspaceSize\0",
                    b"aclnnMatmulWeightNz\0",
                ),
                weight_quant_batch_matmul_nz: load_op_pair(
                    &opapi,
                    b"aclnnWeightQuantBatchMatmulNzGetWorkspaceSize\0",
                    b"aclnnWeightQuantBatchMatmulNz\0",
                ),
                moe_gating_top_k_softmax_v2: load_op_pair(
                    &opapi,
                    b"aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize\0",
                    b"aclnnMoeGatingTopKSoftmaxV2\0",
                ),
                grouped_matmul_v4: load_op_pair(
                    &opapi,
                    b"aclnnGroupedMatmulV4GetWorkspaceSize\0",
                    b"aclnnGroupedMatmulV4\0",
                ),
                swi_glu: load_op_pair(&opapi, b"aclnnSwiGluGetWorkspaceSize\0", b"aclnnSwiGlu\0"),
                grouped_matmul_weight_nz: load_op_pair(
                    &opapi,
                    b"aclnnGroupedMatmulWeightNzGetWorkspaceSize\0",
                    b"aclnnGroupedMatmulWeightNz\0",
                ),
            };

            let probe_950 = Probe950Flags {
                has_dynamic_quant: has_symbol(&opapi, b"aclnnDynamicQuantGetWorkspaceSize\0"),
                has_quant_batch_matmul_v3: has_symbol(
                    &opapi,
                    b"aclnnQuantBatchMatmulV3GetWorkspaceSize\0",
                ),
                has_quant_matmul_v4: has_symbol(&opapi, b"aclnnQuantMatmulV4GetWorkspaceSize\0"),
                has_add_rms_norm_dynamic_mx_quant: has_symbol(
                    &opapi,
                    b"aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize\0",
                ),
                has_swiglu_mx_quant: has_symbol(&opapi, b"aclnnSwigluMxQuantGetWorkspaceSize\0"),
                has_grouped_matmul_mx_quant: has_symbol(
                    &opapi,
                    b"aclnnGroupedMatmulActivationQuantWeightNzGetWorkspaceSize\0",
                ) || has_symbol(
                    &opapi,
                    b"aclnnGroupedMatmulSwigluQuantV2GetWorkspaceSize\0",
                ),
            };

            Ok(Arc::new(Self {
                runtime,
                graph,
                meta,
                aclnn,
                probe_950,
                _opapi: opapi,
                _nnopbase: nnopbase,
                _ascendcl: ascendcl,
            }))
        }
    }

    pub(crate) fn probe_symbols(&self) -> SymbolReport {
        let has_calc_weight_size_v2 = self.aclnn.calculate_matmul_weight_size_v2.is_some();
        let has_trans_weight_op = self.aclnn.trans_matmul_weight.is_some();
        let has_trans_matmul_weight = has_calc_weight_size_v2 && has_trans_weight_op;
        let has_matmul_weight_nz = self.aclnn.matmul_weight_nz.is_some();
        let has_weight_quant_batch_matmul_nz = self.aclnn.weight_quant_batch_matmul_nz.is_some();
        let has_moe_gating_top_k_softmax_v2 = self.aclnn.moe_gating_top_k_softmax_v2.is_some();
        let has_grouped_matmul_v4 = self.aclnn.grouped_matmul_v4.is_some();
        let has_swi_glu = self.aclnn.swi_glu.is_some();
        let has_grouped_matmul_weight_nz = self.aclnn.grouped_matmul_weight_nz.is_some();

        SymbolReport {
            acl_graph: self.graph.is_some(),
            has_trans_matmul_weight,
            has_matmul_weight_nz,
            has_weight_quant_batch_matmul_nz,
            has_moe_gating_top_k_softmax_v2,
            has_grouped_matmul_v4,
            has_swi_glu,
            has_grouped_matmul_weight_nz,
            has_dynamic_quant: self.probe_950.has_dynamic_quant,
            has_quant_batch_matmul_v3: self.probe_950.has_quant_batch_matmul_v3,
            has_quant_matmul_v4: self.probe_950.has_quant_matmul_v4,
            has_add_rms_norm_dynamic_mx_quant: self.probe_950.has_add_rms_norm_dynamic_mx_quant,
            has_swiglu_mx_quant: self.probe_950.has_swiglu_mx_quant,
            has_grouped_matmul_mx_quant: self.probe_950.has_grouped_matmul_mx_quant,
            ops: vec![
                ("aclnnMm", self.aclnn.mm.is_some()),
                ("aclnnMatmul", self.aclnn.matmul.is_some()),
                ("aclnnBatchMatMul", self.aclnn.bmm.is_some()),
                ("aclnnRmsNorm", self.aclnn.rms_norm.is_some()),
                ("aclnnAddRmsNorm", self.aclnn.add_rms_norm.is_some()),
                (
                    "aclnnRotaryPositionEmbedding",
                    self.aclnn.rotary_pos_emb.is_some(),
                ),
                ("aclnnSilu", self.aclnn.silu.is_some()),
                ("aclnnMul", self.aclnn.mul.is_some()),
                ("aclnnMuls", self.aclnn.muls.is_some()),
                ("aclnnAdd", self.aclnn.add.is_some()),
                ("aclnnInplaceAdd", self.aclnn.inplace_add.is_some()),
                ("aclnnSub", self.aclnn.sub.is_some()),
                ("aclnnDiv", self.aclnn.div.is_some()),
                ("aclnnSoftmax", self.aclnn.softmax.is_some()),
                ("aclnnCast", self.aclnn.cast.is_some()),
                ("aclnnEmbedding", self.aclnn.embedding.is_some()),
                ("aclnnInplaceCopy", self.aclnn.inplace_copy.is_some()),
                ("aclnnSigmoid", self.aclnn.sigmoid.is_some()),
                ("aclnnSoftplus", self.aclnn.softplus.is_some()),
                ("aclnnExp", self.aclnn.exp.is_some()),
                ("aclnnRsqrt", self.aclnn.rsqrt.is_some()),
                ("aclnnArgMax", self.aclnn.argmax.is_some()),
                (
                    "aclnnPromptFlashAttentionV3",
                    self.aclnn.prompt_flash_attention_v3.is_some(),
                ),
                (
                    "aclnnIncreFlashAttentionV4",
                    self.aclnn.incre_flash_attention_v4.is_some(),
                ),
                (
                    "aclnnWeightQuantBatchMatmulV2",
                    self.aclnn.weight_quant_batch_matmul_v2.is_some(),
                ),
                (
                    "aclnnWeightQuantBatchMatmulV3",
                    self.aclnn.weight_quant_batch_matmul_v3.is_some(),
                ),
                ("aclnnCausalConv1dFn", self.aclnn.causal_conv1d_fn.is_some()),
                (
                    "aclnnCausalConv1dUpdate",
                    self.aclnn.causal_conv1d_update.is_some(),
                ),
                (
                    "aclnnChunkGatedDeltaRule",
                    self.aclnn.chunk_gated_delta_rule.is_some(),
                ),
                (
                    "aclnnRecurrentGatedDeltaRule",
                    self.aclnn.recurrent_gated_delta_rule.is_some(),
                ),
                (
                    "aclnnCalculateMatmulWeightSizeV2",
                    has_calc_weight_size_v2,
                ),
                ("aclnnTransMatmulWeight", has_trans_weight_op),
                ("aclnnMatmulWeightNz", has_matmul_weight_nz),
                (
                    "aclnnWeightQuantBatchMatmulNz",
                    has_weight_quant_batch_matmul_nz,
                ),
                (
                    "aclnnMoeGatingTopKSoftmaxV2",
                    has_moe_gating_top_k_softmax_v2,
                ),
                ("aclnnGroupedMatmulV4", has_grouped_matmul_v4),
                ("aclnnSwiGlu", has_swi_glu),
                ("aclnnGroupedMatmulWeightNz", has_grouped_matmul_weight_nz),
            ],
        }
    }
}
