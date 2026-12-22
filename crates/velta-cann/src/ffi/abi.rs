//! Exact verified Huawei Ascend CANN 9.2.1 C ABI constants and function pointer signatures.
//!
//! Every enum integer value and C prototype below matches `docs/CANN_921_ABI.md` verbatim.

#![allow(dead_code)]

use std::ffi::{c_char, c_void};

// ---------------------------------------------------------------------------
// Section 2: Verified C Enum Values
// ---------------------------------------------------------------------------

// aclDataType (i32)
pub const ACL_FLOAT: i32 = 0;
pub const ACL_FLOAT16: i32 = 1;
pub const ACL_INT8: i32 = 2;
pub const ACL_INT32: i32 = 3;
pub const ACL_UINT8: i32 = 4;
pub const ACL_INT16: i32 = 6;
pub const ACL_UINT16: i32 = 7;
pub const ACL_UINT32: i32 = 8;
pub const ACL_INT64: i32 = 9;
pub const ACL_UINT64: i32 = 10;
pub const ACL_DOUBLE: i32 = 11;
pub const ACL_BOOL: i32 = 12;
pub const ACL_BF16: i32 = 27;
pub const ACL_INT4: i32 = 29;
pub const ACL_FLOAT8_E4M3FN: i32 = 36;
pub const ACL_FLOAT8_E8M0: i32 = 37;
pub const ACL_FLOAT4_E2M1: i32 = 40;

// aclFormat (i32)
pub const ACL_FORMAT_NCHW: i32 = 0;
pub const ACL_FORMAT_ND: i32 = 2;
pub const ACL_FORMAT_FRACTAL_NZ: i32 = 29;
pub const ACL_FORMAT_NCL: i32 = 47;

// aclrtMemcpyKind (i32)
pub const ACL_MEMCPY_HOST_TO_HOST: i32 = 0;
pub const ACL_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const ACL_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const ACL_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
pub const ACL_MEMCPY_DEFAULT: i32 = 4;

// aclrtMemMallocPolicy (i32)
pub const ACL_MEM_MALLOC_HUGE_FIRST: i32 = 0;
pub const ACL_MEM_MALLOC_HUGE_ONLY: i32 = 1;
pub const ACL_MEM_MALLOC_NORMAL_ONLY: i32 = 2;

// aclrtMemAttr (i32)
pub const ACL_DDR_MEM: i32 = 0;
pub const ACL_HBM_MEM: i32 = 1;

// aclmdlRICaptureMode (i32)
pub const ACL_MODEL_RI_CAPTURE_MODE_GLOBAL: i32 = 0;
pub const ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;
pub const ACL_MODEL_RI_CAPTURE_MODE_RELAXED: i32 = 2;

// aclmdlRICaptureStatus (i32)
pub const ACL_MODEL_RI_CAPTURE_STATUS_NONE: i32 = 0;
pub const ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE: i32 = 1;
pub const ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED: i32 = 2;

// Known CANN status code for repeated aclInit in the same process.
pub const ACL_ERROR_REPEAT_INITIALIZE: i32 = 100002;

// ---------------------------------------------------------------------------
// Section 3: Verified Runtime & AclGraph C Prototypes (`libascendcl.so`)
// ---------------------------------------------------------------------------

pub type AclInitFn = unsafe extern "C" fn(*const c_char) -> i32;
pub type AclFinalizeFn = unsafe extern "C" fn() -> i32;
pub type AclrtGetDeviceCountFn = unsafe extern "C" fn(*mut u32) -> i32;
pub type AclrtSetDeviceFn = unsafe extern "C" fn(i32) -> i32;
pub type AclrtResetDeviceFn = unsafe extern "C" fn(i32) -> i32;
pub type AclrtCreateStreamFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
pub type AclrtDestroyStreamFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type AclrtSynchronizeStreamFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type AclrtCreateEventFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
pub type AclrtDestroyEventFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type AclrtRecordEventFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
pub type AclrtSynchronizeEventFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type AclrtStreamWaitEventFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
pub type AclrtEventElapsedTimeFn = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> i32;
pub type AclrtMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize, i32) -> i32;
pub type AclrtFreeFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type AclrtMallocHostFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
pub type AclrtFreeHostFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type AclrtMemcpyFn = unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, i32) -> i32;
pub type AclrtMemcpyAsyncFn =
    unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, i32, *mut c_void) -> i32;
pub type AclrtMemcpy2dAsyncFn = unsafe extern "C" fn(
    *mut c_void,   // dst
    usize,         // dpitch
    *const c_void, // src
    usize,         // spitch
    usize,         // width
    usize,         // height
    i32,           // kind
    *mut c_void,   // stream
) -> i32;
pub type AclrtMemsetFn = unsafe extern "C" fn(*mut c_void, usize, i32, usize) -> i32;
pub type AclrtMemsetAsyncFn =
    unsafe extern "C" fn(*mut c_void, usize, i32, usize, *mut c_void) -> i32;
pub type AclrtGetMemInfoFn = unsafe extern "C" fn(i32, *mut usize, *mut usize) -> i32;
pub type AclrtGetSocNameFn = unsafe extern "C" fn() -> *const c_char;
pub type AclGetRecentErrMsgFn = unsafe extern "C" fn() -> *const c_char;

// AclGraph (`aclmdlRI*` in `libascendcl.so`)
pub type AclmdlRICaptureBeginFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
pub type AclmdlRICaptureEndFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
pub type AclmdlRIExecuteAsyncFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
pub type AclmdlRIExecuteFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
pub type AclmdlRIDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;

// ---------------------------------------------------------------------------
// Section 4: Verified Meta C Prototypes (`libnnopbase.so`)
// ---------------------------------------------------------------------------

pub type AclCreateTensorFn = unsafe extern "C" fn(
    *const i64, // viewDims
    u64,        // viewDimsNum
    i32,        // dataType
    *const i64, // stride
    i64,        // offset
    i32,        // format
    *const i64, // storageDims
    u64,        // storageDimsNum
    *mut c_void,
) -> *mut c_void;
pub type AclDestroyTensorFn = unsafe extern "C" fn(*const c_void) -> i32;
pub type AclCreateScalarFn = unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void;
pub type AclDestroyScalarFn = unsafe extern "C" fn(*const c_void) -> i32;
pub type AclCreateIntArrayFn = unsafe extern "C" fn(*const i64, u64) -> *mut c_void;
pub type AclDestroyIntArrayFn = unsafe extern "C" fn(*const c_void) -> i32;
pub type AclCreateTensorListFn = unsafe extern "C" fn(*const *const c_void, u64) -> *mut c_void;
pub type AclDestroyTensorListFn = unsafe extern "C" fn(*const c_void) -> i32;
pub type AclDestroyAclOpExecutorFn = unsafe extern "C" fn(*const c_void) -> i32;

// ---------------------------------------------------------------------------
// Section 5: Verified ACLNN Operator Prototypes (`libopapi.so`)
// ---------------------------------------------------------------------------

/// Common Stage-2 execute signature shared by every ACLNN operator.
pub type AclnnExecFn = unsafe extern "C" fn(*mut c_void, u64, *mut c_void, *mut c_void) -> i32;

// 1-3: Mm / Matmul / BatchMatMul
pub type AclnnMatmulWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    i8,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// 4: RmsNorm
pub type AclnnRmsNormWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    f64,
    *mut c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// 5: AddRmsNorm
pub type AclnnAddRmsNormWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    f64,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// 6: RotaryPositionEmbedding
pub type AclnnRotaryPosEmbWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    i64,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// Unary (self, out, wsSize, exec): Silu, Sigmoid, Exp, Rsqrt
pub type AclnnUnaryWsFn =
    unsafe extern "C" fn(*const c_void, *mut c_void, *mut u64, *mut *mut c_void) -> i32;

// Binary (self, other, out, wsSize, exec): Mul, Div, Embedding
pub type AclnnBinaryWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// Muls (self, other: *const aclScalar, out, wsSize, exec)
pub type AclnnMulsWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// Add / Sub (self, other, alpha: *const aclScalar, out, wsSize, exec)
pub type AclnnAddSubWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// InplaceAdd (selfRef, other, alpha: *const aclScalar, wsSize, exec)
pub type AclnnInplaceAddWsFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// Softmax (self, dim: i64, out, wsSize, exec)
pub type AclnnSoftmaxWsFn =
    unsafe extern "C" fn(*const c_void, i64, *mut c_void, *mut u64, *mut *mut c_void) -> i32;

// Cast (self, dtype: i32, out, wsSize, exec)
pub type AclnnCastWsFn =
    unsafe extern "C" fn(*const c_void, i32, *mut c_void, *mut u64, *mut *mut c_void) -> i32;

// InplaceCopy (selfRef, src, wsSize, exec)
pub type AclnnInplaceCopyWsFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, *mut u64, *mut *mut c_void) -> i32;

// Softplus (self, beta: *const aclScalar, threshold: *const aclScalar, out, wsSize, exec)
pub type AclnnSoftplusWsFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut u64,
    *mut *mut c_void,
) -> i32;

// ArgMax (self, dim: i64, keepdim: bool, out, wsSize, exec)
pub type AclnnArgMaxWsFn =
    unsafe extern "C" fn(*const c_void, i64, bool, *mut c_void, *mut u64, *mut *mut c_void) -> i32;

// PromptFlashAttentionV3 (23 args)
pub type AclnnPromptFlashAttentionV3WsFn = unsafe extern "C" fn(
    *const c_void, // q
    *const c_void, // k
    *const c_void, // v
    *const c_void, // pseShift
    *const c_void, // attenMask
    *const c_void, // actualSeqLen (aclIntArray*)
    *const c_void, // actualSeqLenKv (aclIntArray*)
    *const c_void, // deq1
    *const c_void, // q1
    *const c_void, // deq2
    *const c_void, // q2
    *const c_void, // qoff2
    i64,           // numHeads
    f64,           // scale
    i64,           // preTokens
    i64,           // nextTokens
    *const c_char, // inputLayout
    i64,           // numKvHeads
    i64,           // sparseMode
    i64,           // innerPrecise
    *mut c_void,   // out
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// IncreFlashAttentionV4 (24 args)
pub type AclnnIncreFlashAttentionV4WsFn = unsafe extern "C" fn(
    *const c_void, // q
    *const c_void, // kList (aclTensorList*)
    *const c_void, // vList (aclTensorList*)
    *const c_void, // pseShift
    *const c_void, // attenMask
    *const c_void, // actualSeqLen (aclIntArray*)
    *const c_void, // deq1
    *const c_void, // q1
    *const c_void, // deq2
    *const c_void, // q2
    *const c_void, // qoff2
    *const c_void, // antiScale
    *const c_void, // antiOff
    *const c_void, // blockTable
    *const c_void, // kvPad
    i64,           // numHeads
    f64,           // scale
    *const c_char, // inputLayout
    i64,           // numKvHeads
    i64,           // blockSize
    i64,           // innerPrecise
    *mut c_void,   // out
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// WeightQuantBatchMatmulV2 (11 args)
pub type AclnnWeightQuantBatchMatmulV2WsFn = unsafe extern "C" fn(
    *const c_void, // x
    *const c_void, // weight
    *const c_void, // antiquantScale
    *const c_void, // antiquantOffsetOpt
    *const c_void, // quantScaleOpt
    *const c_void, // quantOffsetOpt
    *const c_void, // biasOpt
    i32,           // antiquantGroupSize
    *mut c_void,   // y
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// WeightQuantBatchMatmulV3 (12 args)
pub type AclnnWeightQuantBatchMatmulV3WsFn = unsafe extern "C" fn(
    *const c_void, // x
    *const c_void, // weight
    *const c_void, // antiquantScale
    *const c_void, // antiquantOffsetOpt
    *const c_void, // quantScaleOpt
    *const c_void, // quantOffsetOpt
    *const c_void, // biasOpt
    i32,           // antiquantGroupSize
    i32,           // innerPrecise
    *mut c_void,   // y
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// CausalConv1dFn (17 args)
pub type AclnnCausalConv1dFnWsFn = unsafe extern "C" fn(
    *const c_void, // x
    *const c_void, // weight
    *mut c_void,   // convStatesRef
    *const c_void, // biasOpt
    *const c_void, // qStartLocOpt
    *const c_void, // cacheIdxOpt
    *const c_void, // initStateModeOpt
    *const c_void, // blkFirstOpt
    *const c_void, // blkLastOpt
    *const c_void, // initStateIdxOpt
    *const c_void, // numCompOpt
    *const c_char, // activation
    i64,           // nullBlockId
    i64,           // blockSizeToAlign
    *mut c_void,   // y
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// CausalConv1dUpdate (15 args)
pub type AclnnCausalConv1dUpdateWsFn = unsafe extern "C" fn(
    *const c_void, // x
    *const c_void, // weight
    *mut c_void,   // convStatesRef
    *const c_void, // biasOpt
    *const c_void, // qStartLocOpt
    *const c_void, // cacheIdxOpt
    *const c_void, // numAccOpt
    *const c_void, // blkLastOpt
    *const c_void, // initStateIdxOpt
    *const c_char, // activation
    i64,           // nullBlockId
    i64,           // maxQueryLen
    *mut c_void,   // y
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// ChunkGatedDeltaRule (12 args)
pub type AclnnChunkGatedDeltaRuleWsFn = unsafe extern "C" fn(
    *const c_void, // q
    *const c_void, // k
    *const c_void, // v
    *const c_void, // beta
    *const c_void, // initialState
    *const c_void, // actualSeqLengths
    *const c_void, // gOpt
    f32,           // scaleValue
    *mut c_void,   // out
    *mut c_void,   // finalState
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// RecurrentGatedDeltaRule (14 args)
pub type AclnnRecurrentGatedDeltaRuleWsFn = unsafe extern "C" fn(
    *const c_void, // q
    *const c_void, // k
    *const c_void, // v
    *const c_void, // beta
    *mut c_void,   // stateRef
    *const c_void, // actualSeqLengths
    *const c_void, // ssmStateIndices
    *const c_void, // g
    *const c_void, // gk
    *const c_void, // numAcceptedTokens
    f32,           // scaleValue
    *mut c_void,   // out
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// ---------------------------------------------------------------------------
// Section 7: Stage 1-3 Extended ACLNN Operator Prototypes (`libopapi.so`)
// ---------------------------------------------------------------------------

// CalculateMatmulWeightSizeV2 (single-stage, 3 args)
pub type AclnnCalculateMatmulWeightSizeV2Fn = unsafe extern "C" fn(
    *const c_void, // tensorShape (const aclIntArray*)
    i32,           // dataType (aclDataType)
    *mut u64,      // weightTensorSize
) -> i32;

// TransMatmulWeight (3 args)
pub type AclnnTransMatmulWeightWsFn = unsafe extern "C" fn(
    *mut c_void, // mmWeightRef (aclTensor*)
    *mut u64,    // wsSize
    *mut *mut c_void,
) -> i32;

// MoeGatingTopKSoftmaxV2 (10 args)
pub type AclnnMoeGatingTopKSoftmaxV2WsFn = unsafe extern "C" fn(
    *const c_void, // x
    *const c_void, // finishedOpt
    i64,           // k
    i64,           // renorm
    bool,          // outputSoftmaxResultFlag
    *mut c_void,   // yOut
    *mut c_void,   // expertIdxOut
    *mut c_void,   // softmaxResultOutOpt
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// GroupedMatmulV4 (21 args)
pub type AclnnGroupedMatmulV4WsFn = unsafe extern "C" fn(
    *const c_void, // xList (aclTensorList*)
    *const c_void, // weightList (aclTensorList*)
    *const c_void, // biasOpt (aclTensorList*)
    *const c_void, // scaleOpt (aclTensorList*)
    *const c_void, // offsetOpt (aclTensorList*)
    *const c_void, // antiquantScaleOpt (aclTensorList*)
    *const c_void, // antiquantOffsetOpt (aclTensorList*)
    *const c_void, // perTokenScaleOpt (aclTensorList*)
    *const c_void, // groupListOpt (aclTensor*)
    *const c_void, // actInOpt (aclTensorList*)
    *const c_void, // actQScaleOpt (aclTensorList*)
    *const c_void, // actQOffOpt (aclTensorList*)
    i64,           // splitItem
    i64,           // groupType
    i64,           // groupListType
    i64,           // actType
    *mut c_void,   // outList (aclTensorList*)
    *mut c_void,   // actFeatOutOpt (aclTensorList*)
    *mut c_void,   // dynQScaleOutOpt (aclTensorList*)
    *mut u64,      // wsSize
    *mut *mut c_void,
) -> i32;

// SwiGlu (5 args, verified CANN 9.2.1 `aclnn_swi_glu.h`)
pub type AclnnSwiGluWsFn = unsafe extern "C" fn(
    *const c_void, // x
    i64,           // dim
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// GroupedMatmulWeightNz (23 args, verified CANN 9.2.1 `aclnn_grouped_matmul_weight_nz.h`)
pub type AclnnGroupedMatmulWeightNzWsFn = unsafe extern "C" fn(
    *const c_void, // x (aclTensorList*)
    *const c_void, // weight (aclTensorList*)
    *const c_void, // biasOptional (aclTensorList*)
    *const c_void, // scaleOptional (aclTensorList*)
    *const c_void, // offsetOptional (aclTensorList*)
    *const c_void, // antiquantScaleOptional (aclTensorList*)
    *const c_void, // antiquantOffsetOptional (aclTensorList*)
    *const c_void, // perTokenScaleOptional (aclTensorList*)
    *const c_void, // groupListOptional (aclTensor*)
    *const c_void, // activationInputOptional (aclTensorList*)
    *const c_void, // activationQuantScaleOptional (aclTensorList*)
    *const c_void, // activationQuantOffsetOptional (aclTensorList*)
    i64,           // splitItem
    i64,           // groupType
    i64,           // groupListType
    i64,           // actType
    *mut c_void,   // tuningConfigOptional (aclIntArray*)
    i64,           // quantGroupSize
    *mut c_void,   // out (aclTensorList*)
    *mut c_void,   // activationFeatureOutOptional (aclTensorList*)
    *mut c_void,   // dynQuantScaleOutOptional (aclTensorList*)
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// ---------------------------------------------------------------------------
// Section 10: Route C Phase 1B Verified Tier-1 ACLNN Prototypes (`libopapi.so`)
// ---------------------------------------------------------------------------

// ReduceSum (7 args, `aclnn_reduce_sum.h`)
pub type AclnnReduceSumWsFn = unsafe extern "C" fn(
    *const c_void, // self
    *const c_void, // dims (aclIntArray*)
    bool,          // keepDims
    i32,           // dtype (aclDataType)
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// Amin / Amax (6 args, `aclnn_amin.h` / `aclnn_amax.h`)
pub type AclnnAminAmaxWsFn = unsafe extern "C" fn(
    *const c_void, // self
    *const c_void, // dim (aclIntArray*)
    bool,          // keepDim
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// MinDim / MaxDim (7 args, `aclnn_min_dim.h` / `aclnn_max_dim.h`)
pub type AclnnMinMaxDimWsFn = unsafe extern "C" fn(
    *const c_void, // self
    i64,           // dim
    bool,          // keepdim
    *mut c_void,   // out
    *mut c_void,   // indices
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// SWhere (6 args, `aclnn_s_where.h`)
pub type AclnnSWhereWsFn = unsafe extern "C" fn(
    *const c_void, // condition
    *const c_void, // self
    *const c_void, // other
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// Adds (6 args, `aclnn_add.h`)
pub type AclnnAddsWsFn = unsafe extern "C" fn(
    *const c_void, // self
    *const c_void, // other (aclScalar*)
    *const c_void, // alpha (aclScalar*)
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// Elu (7 args, `aclnn_elu.h`)
pub type AclnnEluWsFn = unsafe extern "C" fn(
    *const c_void, // self
    *const c_void, // alpha (aclScalar*)
    *const c_void, // scale (aclScalar*)
    *const c_void, // inputScale (aclScalar*)
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// InplaceFillScalar (4 args, `aclnn_fill_scalar.h`)
pub type AclnnInplaceFillScalarWsFn = unsafe extern "C" fn(
    *mut c_void,   // selfRef
    *const c_void, // value (aclScalar*)
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// IndexSelect / Gather (6 args, `aclnn_index_select.h` / `aclnn_gather.h`)
pub type AclnnIndexDimWsFn = unsafe extern "C" fn(
    *const c_void, // self
    i64,           // dim
    *const c_void, // index
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// InplaceScatter (7 args, `aclnn_scatter.h`)
pub type AclnnInplaceScatterWsFn = unsafe extern "C" fn(
    *mut c_void,   // selfRef
    i64,           // dim
    *const c_void, // index
    *const c_void, // src
    i64,           // reduce
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// Scatter (8 args, `aclnn_scatter.h`)
pub type AclnnScatterWsFn = unsafe extern "C" fn(
    *const c_void, // self
    i64,           // dim
    *const c_void, // index
    *const c_void, // src
    i64,           // reduce
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// ScatterAdd (7 args, `aclnn_scatter_add.h`)
pub type AclnnScatterAddWsFn = unsafe extern "C" fn(
    *const c_void, // self
    i64,           // dim
    *const c_void, // index
    *const c_void, // src
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// IndexAdd (8 args, `aclnn_index_add.h`)
pub type AclnnIndexAddWsFn = unsafe extern "C" fn(
    *const c_void, // self
    i64,           // dim
    *const c_void, // index
    *const c_void, // source
    *const c_void, // alpha (aclScalar*)
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// Convolution (13 args, `aclnn_convolution.h`)
pub type AclnnConvolutionWsFn = unsafe extern "C" fn(
    *const c_void, // input
    *const c_void, // weight
    *const c_void, // bias (nullable)
    *const c_void, // stride (aclIntArray*)
    *const c_void, // padding (aclIntArray*)
    *const c_void, // dilation (aclIntArray*)
    bool,          // transposed
    *const c_void, // outputPadding (aclIntArray*)
    i64,           // groups
    *mut c_void,   // output
    i8,            // cubeMathType
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// AvgPool2d (11 args, `aclnn_avgpool2d.h`)
pub type AclnnAvgPool2dWsFn = unsafe extern "C" fn(
    *const c_void, // self
    *const c_void, // kernelSize (aclIntArray*)
    *const c_void, // strides (aclIntArray*)
    *const c_void, // paddings (aclIntArray*)
    bool,          // ceilMode
    bool,          // countIncludePad
    i64,           // divisorOverride
    i8,            // cubeMathType
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// MaxPool2dWithIndices (10 args, `aclnn_max_pool2d_with_indices.h`)
pub type AclnnMaxPool2dWithIndicesWsFn = unsafe extern "C" fn(
    *const c_void, // self
    *const c_void, // kernelSize (aclIntArray*)
    *const c_void, // stride (aclIntArray*)
    *const c_void, // padding (aclIntArray*)
    *const c_void, // dilation (aclIntArray*)
    bool,          // ceilMode
    *mut c_void,   // out
    *mut c_void,   // indices
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// UpsampleNearest1d / UpsampleNearest2d (5 args)
pub type AclnnUpsampleNearestWsFn = unsafe extern "C" fn(
    *const c_void, // self
    *const c_void, // outputSize (aclIntArray*)
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// UpsampleBilinear2d (8 args, `aclnn_upsample_bilinear_2d.h`)
pub type AclnnUpsampleBilinear2dWsFn = unsafe extern "C" fn(
    *const c_void, // self
    *const c_void, // outputSize (aclIntArray*)
    bool,          // alignCorners
    f64,           // scalesH
    f64,           // scalesW
    *mut c_void,   // out
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// InplaceUniform (7 args, `aclnn_uniform.h` — f64/u64!)
pub type AclnnInplaceUniformWsFn = unsafe extern "C" fn(
    *const c_void, // selfRef (header uses const aclTensor*)
    f64,           // from
    f64,           // to
    u64,           // seed
    u64,           // offset
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;

// InplaceNormal (7 args, `aclnn_normal.h` — f32/i64!)
pub type AclnnInplaceNormalWsFn = unsafe extern "C" fn(
    *const c_void, // selfRef (header uses const aclTensor*)
    f32,           // mean
    f32,           // std
    i64,           // seed
    i64,           // offset
    *mut u64,      // workspaceSize
    *mut *mut c_void,
) -> i32;
