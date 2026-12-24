# CANN 9.2.1 Verified ABI & `velta-cann` Public Contract

> Harvested directly from live Ascend 910B4 (`aarch64`, Ubuntu 22.04.5, GLIBC 2.35, `/usr/local/Ascend/cann-9.2.1`).
> Every FFI signature and enum value below is verified from real headers — **never guess unverified ABI**.

## 1. Shared Libraries & Loading Rules
- Set `ASCEND_COREDUMP_SIGNAL=none` BEFORE `dlopen`.
- On Unix, load with `RTLD_NOW | RTLD_GLOBAL` in order:
  1. `libascendcl.so` (runtime, device, stream, event, memory, AclGraph `aclmdlRI*`)
  2. `libnnopbase.so` (`aclCreateTensor`, `aclDestroyTensor`, `aclCreateScalar`, `aclDestroyScalar`, `aclCreateIntArray`, `aclDestroyIntArray`, `aclCreateTensorList`, `aclDestroyTensorList`)
  3. `libopapi.so` (all `aclnn*GetWorkspaceSize` & `aclnn*` execution entrypoints)
- Default paths on 910B4 CANN 9.2.1: `/usr/local/Ascend/cann-9.2.1/aarch64-linux/lib64/{libascendcl.so,libnnopbase.so,libopapi.so}` (try bare soname via `LD_LIBRARY_PATH` first, then `$ASCEND_HOME_PATH/aarch64-linux/lib64/...` and `/usr/local/Ascend/cann-9.2.1/aarch64-linux/lib64/...`).

## 2. Verified C Enum Values
- `aclDataType` (`i32`): `ACL_FLOAT=0`, `ACL_FLOAT16=1`, `ACL_INT8=2`, `ACL_INT32=3`, `ACL_UINT8=4`, `ACL_INT16=6`, `ACL_UINT16=7`, `ACL_UINT32=8`, `ACL_INT64=9`, `ACL_UINT64=10`, `ACL_DOUBLE=11`, `ACL_BOOL=12`, `ACL_BF16=27`, `ACL_INT4=29`, `ACL_FLOAT8_E4M3FN=36`, `ACL_FLOAT8_E8M0=37`, `ACL_FLOAT4_E2M1=40`
- `aclFormat` (`i32`): `ACL_FORMAT_NCHW=0`, `ACL_FORMAT_ND=2`, `ACL_FORMAT_FRACTAL_NZ=29`, `ACL_FORMAT_NCL=47`
- `aclrtMemcpyKind` (`i32`): `H2H=0`, `H2D=1`, `D2H=2`, `D2D=3`, `DEFAULT=4`
- `aclrtMemMallocPolicy` (`i32`): `HUGE_FIRST=0`, `HUGE_ONLY=1`, `NORMAL_ONLY=2`
- `aclrtMemAttr` (`i32`): `ACL_DDR_MEM=0`, `ACL_HBM_MEM=1`
- `aclmdlRICaptureMode` (`i32`): `GLOBAL=0`, `THREAD_LOCAL=1`, `RELAXED=2`
- `aclmdlRICaptureStatus` (`i32`): `NONE=0`, `ACTIVE=1`, `INVALIDATED=2`

## 3. Verified Runtime & AclGraph C Prototypes (`libascendcl.so`)
- `aclInit(const char* configPath) -> i32`
- `aclFinalize() -> i32`
- `aclrtGetDeviceCount(uint32_t* count) -> i32`
- `aclrtSetDevice(int32_t deviceId) -> i32`
- `aclrtResetDevice(int32_t deviceId) -> i32`
- `aclrtCreateStream(aclrtStream* stream) -> i32`
- `aclrtDestroyStream(aclrtStream stream) -> i32`
- `aclrtSynchronizeStream(aclrtStream stream) -> i32`
- `aclrtCreateEvent(aclrtEvent* event) -> i32`
- `aclrtDestroyEvent(aclrtEvent event) -> i32`
- `aclrtRecordEvent(aclrtEvent event, aclrtStream stream) -> i32`
- `aclrtSynchronizeEvent(aclrtEvent event) -> i32`
- `aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event) -> i32`
- `aclrtEventElapsedTime(float* ms, aclrtEvent start, aclrtEvent end) -> i32`
- `aclrtMalloc(void** devPtr, size_t size, aclrtMemMallocPolicy policy) -> i32`
- `aclrtFree(void* devPtr) -> i32`
- `aclrtMallocHost(void** hostPtr, size_t size) -> i32`
- `aclrtFreeHost(void* hostPtr) -> i32`
- `aclrtMemcpy(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind kind) -> i32`
- `aclrtMemcpyAsync(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind kind, aclrtStream stream) -> i32`
- `aclrtMemcpy2dAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, aclrtMemcpyKind kind, aclrtStream stream) -> i32`
- `aclrtMemset(void* devPtr, size_t maxCount, int32_t value, size_t count) -> i32`
- `aclrtMemsetAsync(void* devPtr, size_t maxCount, int32_t value, size_t count, aclrtStream stream) -> i32`
- `aclrtGetMemInfo(aclrtMemAttr attr, size_t* free, size_t* total) -> i32`
- `aclGetRecentErrMsg() -> const char*` (optional diagnostic detail attached to `CannError::AclStatus`)
- `aclmdlRICaptureBegin(aclrtStream stream, aclmdlRICaptureMode mode) -> i32`
- `aclmdlRICaptureEnd(aclrtStream stream, aclmdlRI* modelRI) -> i32`
- `aclmdlRIExecuteAsync(aclmdlRI modelRI, aclrtStream stream) -> i32`
- `aclmdlRIExecute(aclmdlRI modelRI, int32_t timeout) -> i32`
- `aclmdlRIDestroy(aclmdlRI modelRI) -> i32`

## 4. Verified Meta C Prototypes (`libnnopbase.so`)
- `aclCreateTensor(const i64* viewDims, u64 viewDimsNum, i32 dataType, const i64* stride, i64 offset, i32 format, const i64* storageDims, u64 storageDimsNum, void* tensorData) -> *mut c_void`
- `aclDestroyTensor(const void* tensor) -> i32`
- `aclCreateScalar(void* value, i32 dataType) -> *mut c_void`
- `aclDestroyScalar(const void* scalar) -> i32`
- `aclCreateIntArray(const i64* value, u64 size) -> *mut c_void`
- `aclDestroyIntArray(const void* arr) -> i32`
- `aclCreateTensorList(const *const c_void* value, u64 size) -> *mut c_void`
- `aclDestroyTensorList(const void* list) -> i32`

## 5. Verified ACLNN Operator Prototypes (`libopapi.so`)
All execute functions follow: `(workspace: *mut c_void, workspaceSize: u64, executor: *mut c_void, stream: *mut c_void) -> i32`.
- `aclnnMmGetWorkspaceSize(self, mat2, out, cubeMathType: i8, wsSize, exec)`
- `aclnnMatmulGetWorkspaceSize(self, mat2, out, cubeMathType: i8, wsSize, exec)`
- `aclnnBatchMatMulGetWorkspaceSize(self, mat2, out, cubeMathType: i8, wsSize, exec)`
- `aclnnRmsNormGetWorkspaceSize(x, gamma, epsilon: f64, yOut, rstdOut, wsSize, exec)` (note: `rstdOut` required, F32, shape `[..., 1]`)
- `aclnnAddRmsNormGetWorkspaceSize(x1, x2, gamma, epsilon: f64, yOut, rstdOut, xOut, wsSize, exec)`
- `aclnnRotaryPositionEmbeddingGetWorkspaceSize(x, cos, sin, mode: i64, out, wsSize, exec)` (`mode`: `0=half`, `2=interleave`)
- `aclnnSiluGetWorkspaceSize(self, out, wsSize, exec)`
- `aclnnMulGetWorkspaceSize(self, other, out, wsSize, exec)`
- `aclnnMulsGetWorkspaceSize(self, other: *const aclScalar, out, wsSize, exec)`
- `aclnnAddGetWorkspaceSize(self, other, alpha: *const aclScalar, out, wsSize, exec)`
- `aclnnInplaceAddGetWorkspaceSize(selfRef, other, alpha: *const aclScalar, wsSize, exec)`
- `aclnnSubGetWorkspaceSize(self, other, alpha: *const aclScalar, out, wsSize, exec)`
- `aclnnDivGetWorkspaceSize(self, other, out, wsSize, exec)`
- `aclnnSoftmaxGetWorkspaceSize(self, dim: i64, out, wsSize, exec)`
- `aclnnCastGetWorkspaceSize(self, dtype: i32, out, wsSize, exec)`
- `aclnnEmbeddingGetWorkspaceSize(weight, indices, out, wsSize, exec)`
- `aclnnInplaceCopyGetWorkspaceSize(selfRef, src, wsSize, exec)`
- `aclnnSigmoidGetWorkspaceSize(self, out, wsSize, exec)`
- `aclnnSoftplusGetWorkspaceSize(self, beta: *const aclScalar, threshold: *const aclScalar, out, wsSize, exec)`
- `aclnnExpGetWorkspaceSize(self, out, wsSize, exec)`
- `aclnnRsqrtGetWorkspaceSize(self, out, wsSize, exec)`
- `aclnnArgMaxGetWorkspaceSize(self, dim: i64, keepdim: bool, out, wsSize, exec)`
- `aclnnPromptFlashAttentionV3GetWorkspaceSize(q, k, v, pseShift, attenMask, actualSeqLen, actualSeqLenKv, deq1, q1, deq2, q2, qoff2, numHeads: i64, scale: f64, preTokens: i64, nextTokens: i64, inputLayout: *const c_char, numKvHeads: i64, sparseMode: i64, innerPrecise: i64, out, wsSize, exec)`
- `aclnnIncreFlashAttentionV4GetWorkspaceSize(q, kList, vList, pseShift, attenMask, actualSeqLen, deq1, q1, deq2, q2, qoff2, antiScale, antiOff, blockTable, kvPad, numHeads: i64, scale: f64, inputLayout: *const c_char, numKvHeads: i64, blockSize: i64, innerPrecise: i64, out, wsSize, exec)`
- `aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(x, weight, antiquantScale, antiquantOffsetOpt, quantScaleOpt, quantOffsetOpt, biasOpt, antiquantGroupSize: i32, y, wsSize, exec)`
- `aclnnWeightQuantBatchMatmulV3GetWorkspaceSize(x, weight, antiquantScale, antiquantOffsetOpt, quantScaleOpt, quantOffsetOpt, biasOpt, antiquantGroupSize: i32, innerPrecise: i32, y, wsSize, exec)`
- `aclnnCausalConv1dFnGetWorkspaceSize(x, weight, convStatesRef, biasOpt, qStartLocOpt, cacheIdxOpt, initStateModeOpt, blkFirstOpt, blkLastOpt, initStateIdxOpt, numCompOpt, activation: *const c_char, nullBlockId: i64, blockSizeToAlign: i64, y, wsSize, exec)`
- `aclnnCausalConv1dUpdateGetWorkspaceSize(x, weight, convStatesRef, biasOpt, qStartLocOpt, cacheIdxOpt, numAccOpt, blkLastOpt, initStateIdxOpt, activation: *const c_char, nullBlockId: i64, maxQueryLen: i64, y, wsSize, exec)`
- `aclnnChunkGatedDeltaRuleGetWorkspaceSize(q, k, v, beta, initialState, actualSeqLengths, gOpt, scaleValue: f32, out, finalState, wsSize, exec)`
- `aclnnRecurrentGatedDeltaRuleGetWorkspaceSize(q, k, v, beta, stateRef, actualSeqLengths, ssmStateIndices, g, gk, numAcceptedTokens, scaleValue: f32, out, wsSize, exec)`

## 6. Locked Rust API Contract (`velta-cann` -> `velta-infer`)

`crates/velta-cann/src/lib.rs` exports:
- `pub use error::{CannError, CannResult};`
- `pub use runtime::{CannRuntime, DeviceBuffer, DType, Event, Format, HostPinnedBuf, MemInfo, Stream, SymbolReport};`
- `pub use arena::{WeightArena, WorkspaceArena};`
- `pub use aclnn::{AclnnOps, TensorView};`
- `pub use graph::{AclGraph, CaptureMode};`

### Exact Signatures Required by `velta-infer`:
- `DType`: `F32, F16, BF16, I8, I32, I64, U8, Bool, I4` with `fn byte_len(self, num_elems: usize) -> usize`, `fn to_acl(self) -> i32`.
- `Format`: `Nd, FractalNz` with `fn to_acl(self) -> i32`.
- `DeviceBuffer`: `Clone` (cheap `Arc` handle to HBM slab + `byte_offset` + `byte_len`); `pub fn byte_len(&self) -> usize`, `pub fn subslice(&self, offset: usize, len: usize) -> CannResult<Self>`.
- `TensorView`: `{ buf: DeviceBuffer, shape: Vec<i64>, strides: Vec<i64>, dtype: DType, format: Format }` with:
  - `pub fn contiguous(buf: DeviceBuffer, shape: Vec<i64>, dtype: DType) -> CannResult<Self>`
  - `pub fn with_strides(buf: DeviceBuffer, shape: Vec<i64>, strides: Vec<i64>, dtype: DType) -> CannResult<Self>`
  - `pub fn with_format(self, format: Format) -> Self`
  - `pub fn transpose_2d(&self) -> CannResult<Self>` (zero-copy 2D swap of shape & strides)
  - `pub fn reshape(&self, new_shape: Vec<i64>) -> CannResult<Self>` (requires contiguous)
  - `pub fn num_elems(&self) -> usize`
- `CannRuntime`:
  - `pub fn init(device_id: i32) -> CannResult<Self>`
  - `pub fn device_id(&self) -> i32`
  - `pub fn device_count(&self) -> CannResult<u32>`
  - `pub fn mem_info(&self) -> CannResult<MemInfo>` (`free_bytes: usize, total_bytes: usize`)
  - `pub fn default_stream(&self) -> &Stream`
  - `pub fn create_stream(&self) -> CannResult<Stream>`
  - `pub fn create_event(&self) -> CannResult<Event>`
  - `pub fn alloc_device(&self, bytes: usize) -> CannResult<DeviceBuffer>`
  - `pub fn alloc_host_pinned(&self, bytes: usize) -> CannResult<HostPinnedBuf>`
  - `pub fn h2d(&self, dst: &DeviceBuffer, src: &[u8]) -> CannResult<()>`
  - `pub fn h2d_at(&self, dst: &DeviceBuffer, dst_offset: usize, src: &[u8]) -> CannResult<()>`
  - `pub fn d2h(&self, dst: &mut [u8], src: &DeviceBuffer) -> CannResult<()>`
  - `pub fn d2d_async(&self, dst: &DeviceBuffer, src: &DeviceBuffer, stream: &Stream) -> CannResult<()>`
  - `pub fn memset_zero_async(&self, dst: &DeviceBuffer, stream: &Stream) -> CannResult<()>`
  - `pub fn ops(&self) -> AclnnOps<'_>`
  - `pub fn probe_symbols(&self) -> SymbolReport`
- `Stream`: `pub fn synchronize(&self) -> CannResult<()>`, `pub fn wait_event(&self, ev: &Event) -> CannResult<()>`.
- `Event`: `pub fn record(&self, stream: &Stream) -> CannResult<()>`, `pub fn synchronize(&self) -> CannResult<()>`, `pub fn elapsed_ms(&self, end: &Event) -> CannResult<f32>`.
- `WeightArena`:
  - `pub fn new(rt: &CannRuntime, capacity_bytes: usize) -> CannResult<Self>`
  - `pub fn alloc(&mut self, bytes: usize) -> CannResult<DeviceBuffer>` (256-byte aligned)
  - `pub fn used_bytes(&self) -> usize`
  - `pub fn capacity_bytes(&self) -> usize`
- `WorkspaceArena`:
  - `pub fn new(rt: &CannRuntime, initial_bytes: usize) -> CannResult<Self>`
  - `pub fn ensure(&mut self, needed_bytes: usize) -> CannResult<()>`
  - `pub fn capacity_bytes(&self) -> usize`
  - `pub fn peak_bytes(&self) -> usize`
  - `pub fn alloc_count(&self) -> usize`
- `AclGraph`:
  - `pub fn capture<F: FnOnce() -> CannResult<()>>(rt: &CannRuntime, stream: &Stream, mode: CaptureMode, f: F) -> CannResult<Self>`
  - `pub fn execute_async(&self, stream: &Stream) -> CannResult<()>`
  - `pub fn execute_sync(&self, timeout_ms: i32) -> CannResult<()>`
- `AclnnOps<'_>`: implements all ops listed in Section 5 above taking `(&TensorView, ..., &mut WorkspaceArena, &Stream) -> CannResult<()>`.

## 7. Stage 1–3 Extended Contract (`velta-cann` -> `velta-infer`)

### Additional Verified CANN 9.2.1 Prototypes (`libopapi.so`)
- `aclnnCalculateMatmulWeightSizeV2(const aclIntArray* tensorShape, aclDataType dataType, uint64_t* weightTensorSize) -> i32`
- `aclnnTransMatmulWeightGetWorkspaceSize(aclTensor* mmWeightRef, uint64_t* wsSize, aclOpExecutor** exec) -> i32` + `aclnnTransMatmulWeight(...)`
- `aclnnMatmulWeightNzGetWorkspaceSize(self, mat2, out, cubeMathType: i8, wsSize, exec) -> i32` + `aclnnMatmulWeightNz(...)`
- `aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(x, weight, antiquantScale, antiquantOffsetOpt, quantScaleOpt, quantOffsetOpt, biasOpt, antiquantGroupSize: i32, y, wsSize, exec) -> i32` + `aclnnWeightQuantBatchMatmulNz(...)`
- `aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize(x, finishedOpt, k: i64, renorm: i64, outputSoftmaxResultFlag: bool, yOut, expertIdxOut, softmaxResultOutOpt, wsSize, exec) -> i32` + `aclnnMoeGatingTopKSoftmaxV2(...)`
- `aclnnGroupedMatmulV4GetWorkspaceSize(xList, weightList, biasOpt, scaleOpt, offsetOpt, antiquantScaleOpt, antiquantOffsetOpt, perTokenScaleOpt, groupListOpt, actInOpt, actQScaleOpt, actQOffOpt, splitItem: i64, groupType: i64, groupListType: i64, actType: i64, outList, actFeatOutOpt, dynQScaleOutOpt, wsSize, exec) -> i32` + `aclnnGroupedMatmulV4(...)`

### Locked Rust Methods Added on `velta-cann`
- On `DType`: added `F8E4M3FN` (`ACL_FLOAT8_E4M3FN = 36`), `F8E8M0` (`ACL_FLOAT8_E8M0 = 37`), and `F4E2M1` (`ACL_FLOAT4_E2M1 = 40`, packed 2 values/byte) for FP8/MXFP4 hardware probing & Ascend 950+ readiness.
- On `runtime`: added `SocFamily { Ascend910B, Ascend950, Ascend310P, Unknown }`, `classify_soc_family`, `HardwareProfile`, optional `aclrtGetSocName` lookup, and `CannRuntime::hardware_profile(&self) -> HardwareProfile` (gating `has_fp8_quant_ops` / `has_mxfp4_quant_ops` / `supports_fp32_gdn_default` strictly on `SocFamily::Ascend950`).
- On `DeviceBuffer`: added `pub fn is_unique(&self) -> bool` (`Arc::strong_count(&self.slab) == 1`) enabling safe async buffer lifetime tracking across intermediate stream synchronizations.
- On `SymbolReport`: `38/38` verified CANN 9.2.1 baseline ops + `probe_950_ops(&self)` informational `dlsym`-only probes (`aclnnDynamicQuant`, `aclnnQuantBatchMatmulV3`, `aclnnQuantMatmulV4`, `aclnnAddRmsNormDynamicMxQuant`, `aclnnSwigluMxQuant`, `aclnnGroupedMatmulMxQuant` — zero unverified execution prototypes).
- On `CannRuntime`:
  - `pub fn h2d_pinned_async(&self, dst: &DeviceBuffer, src: &HostPinnedBuf, byte_len: usize, stream: &Stream) -> CannResult<()>`
  - `pub fn h2d_pinned_at_async(&self, dst: &DeviceBuffer, dst_offset: usize, src: &HostPinnedBuf, src_offset: usize, byte_len: usize, stream: &Stream) -> CannResult<()>`
  - `pub fn d2h_pinned_async(&self, dst: &mut HostPinnedBuf, src: &DeviceBuffer, byte_len: usize, stream: &Stream) -> CannResult<()>`
- On `AclnnOps<'_>`:
  - `pub fn calculate_matmul_weight_size_v2(&self, shape: &[i64], dtype: DType) -> CannResult<u64>`
  - `pub fn trans_matmul_weight(&self, weight_ref: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()>`
  - `pub fn matmul_weight_nz(&self, a: &TensorView, b_nz: &TensorView, out: &TensorView, cube_math_type: i8, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()>`
  - `pub fn weight_quant_batch_matmul_nz(&self, x: &TensorView, weight_nz: &TensorView, antiquant_scale: &TensorView, antiquant_offset: Option<&TensorView>, bias: Option<&TensorView>, group_size: i32, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()>`
  - `pub fn moe_gating_top_k_softmax_v2(&self, x: &TensorView, k: i64, renorm: i64, y_out: &TensorView, expert_idx_out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()>`
  - `pub fn grouped_matmul_v4(&self, x: &[TensorView], weight: &[TensorView], bias: Option<&[TensorView]>, antiquant_scale: Option<&[TensorView]>, antiquant_offset: Option<&[TensorView]>, group_list: Option<&TensorView>, split_item: i64, group_type: i64, group_list_type: i64, act_type: i64, out: &[TensorView], ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()>`
  - `pub fn incre_flash_attention_v4_paged(&self, q: &TensorView, k_pool: &TensorView, v_pool: &TensorView, block_table: &TensorView, block_size: i64, kv_len: i64, num_heads: i64, num_kv_heads: i64, scale: f64, input_layout: &str, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()>`
- On `SymbolReport`: `38/38` verified CANN 9.2.1 ops including `has_trans_matmul_weight`, `has_matmul_weight_nz`, `has_weight_quant_batch_matmul_nz`, `has_moe_gating_top_k_softmax_v2`, `has_grouped_matmul_v4`, `has_swi_glu`, `has_grouped_matmul_weight_nz`.

## 8. Limit-Push MoE & Fused Activation Contract (`dbd7297`, verified on 910B4 CANN 9.2.1)

### Additional Verified CANN 9.2.1 Prototypes (`aclnn_swi_glu.h`, `aclnn_grouped_matmul_weight_nz.h`)
- `aclnnSwiGluGetWorkspaceSize(const aclTensor* x, int64_t dim, aclTensor* out, uint64_t* wsSize, aclOpExecutor** exec) -> i32` + `aclnnSwiGlu(...)` (`silu(left) * right` along `dim = -1`, active natively on 910B4).
- `aclnnGroupedMatmulWeightNzGetWorkspaceSize(xList, weightNzList, biasOpt, scaleOpt, offsetOpt, antiquantScaleOpt, antiquantOffsetOpt, perTokenScaleOpt, groupListOpt, actInOpt, actQScaleOpt, actQOffOpt, splitItem: i64, groupType: i64, groupListType: i64, actType: i64, tuningConfigOpt, quantGroupSize: i64, outList, actFeatOutOpt, dynQScaleOutOpt, wsSize, exec) -> i32` + `aclnnGroupedMatmulWeightNz(...)`.

### Verified CANN 9.2.1 Real-Silicon Constraints
- **`aclnnGroupedMatmulV4` A16W4 (`DType::I4`, `Layout::Dense` ND, `splitItem = 0, groupType = -1`)**: CANN 9.2.1 `CheckGroupedMatmulAntiQuant` requires **non-null `antiquantOffset`** even for symmetric `I4` weights (`offset == None`); passing a shared zero-filled `[num_groups, N]` `BF16` tensor (`~192 KiB` total cached in `CannBackend`) satisfies the check and activates native multi-expert Cube execution (`128` max `aclTensorList` length per call).
- **Partial RoPE (`rotary_dim < head_dim`)**: Single-kernel strided-destination `aclnnInplaceCopy` verified natively on 910B4 (replacing per-head `d2d_async` copy loops).
- **Locked `AclnnOps<'_>` methods added**:
  - `pub fn swi_glu(&self, x: &TensorView, dim: i64, out: &TensorView, ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()>`
  - `pub fn grouped_matmul_weight_nz(&self, x: &[TensorView], weight_nz: &[TensorView], bias: Option<&[TensorView]>, antiquant_scale: Option<&[TensorView]>, antiquant_offset: Option<&[TensorView]>, group_list: Option<&TensorView>, split_item: i64, group_type: i64, group_list_type: i64, act_type: i64, quant_group_size: i64, out: &[TensorView], ws: &mut WorkspaceArena, stream: &Stream) -> CannResult<()>`

## 9. Route C Phase 1A Additions (Offline Verified, Pending 910B4 Clean-Env Probe)
- On `DType`: extended with `I16` (`ACL_INT16 = 6`), `U32` (`ACL_UINT32 = 8`), and `F64` (`ACL_DOUBLE = 11`) — total 15 variants (910B4 per-operator dtype support pending Phase 1B probe).
- Added `pub enum Scalar` (`F32`, `F64`, `F16Bits`, `BF16Bits`, `I8`, `I16`, `I32`, `I64`, `U8`, `U32`, `Bool`) with typed `aclCreateScalar` helper in `ffi/aclnn.rs` (zero new unverified ACLNN operator prototypes).
- Added `pub struct LoadedLibraries { ascendcl, nnopbase, opapi, cann_root }` and `CannRuntime::loaded_libraries(&self)` backed by zero-`set_env.sh` root/library auto-discovery in `ffi/loader.rs` (excludes `stub/`, populates unset `ASCEND_HOME_PATH` / `ASCEND_OPP_PATH` / `ASCEND_AICPU_PATH`).
- Added standalone `#[forbid(unsafe_code)]` CLI binary `velta-doctor` (`crates/velta-cann/src/bin/velta-doctor.rs`, zero extra runtime dependencies, `475.4 KiB` ARM64).

## 10. Route C Phase 1B Verified Tier-1 Prototypes (Harvested 910B4 CANN 9.2.1, `2026-12-22`)

Harvested directly from live Ascend 910B4 (`libopapi.so` `2,705` exported `aclnn*` symbols, `/usr/local/Ascend/cann-9.2.1/include/aclnnop/*.h`). Total verified symbols in `SymbolReport::ops`: **`88/88`** (`38` baseline + `50` Tier-1).

### Runtime (`libascendcl.so`)
- `aclrtMemcpy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, aclrtMemcpyKind kind) -> i32`
- `aclrtMemcpy2dAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, aclrtMemcpyKind kind, aclrtStream stream) -> i32`

### Absent on 910B4 CANN 9.2.1 (`NO/NO` — NOT Bound)
- `aclnnInplaceScatterAdd` (use out-of-place `aclnnScatterAdd`)
- `aclnnInplaceIndexAdd` (use out-of-place `aclnnIndexAdd`)
- `aclnnMaxPool2d` (use `aclnnMaxPool2dWithIndices`)

### Bound Tier-1 ACLNN Prototypes (`50` ops in `libopapi.so`)
- **Unary `(self, out, wsSize, exec)` (`17`)**: `aclnnLog`, `aclnnSin`, `aclnnCos`, `aclnnAbs`, `aclnnNeg`, `aclnnReciprocal`, `aclnnSqrt`, `aclnnGelu`, `aclnnErf`, `aclnnRelu`, `aclnnTanh`, `aclnnFloor`, `aclnnCeil`, `aclnnRound`, `aclnnSign`, `aclnnMin`, `aclnnMax`.
- **Binary / Cmp `(self, other, out, wsSize, exec)` (`8`)**: `aclnnMaximum`, `aclnnMinimum`, `aclnnEqTensor`, `aclnnNeTensor`, `aclnnLeTensor`, `aclnnGeTensor`, `aclnnLtTensor`, `aclnnGtTensor`.
- **Reductions (`6`)**:
  - `aclnnReduceSumGetWorkspaceSize(self, dims: aclIntArray*, keepDims: bool, dtype: aclDataType, out, wsSize, exec)`
  - `aclnnAminGetWorkspaceSize(self, dim: aclIntArray*, keepDim: bool, out, wsSize, exec)`
  - `aclnnAmaxGetWorkspaceSize(self, dim: aclIntArray*, keepDim: bool, out, wsSize, exec)`
  - `aclnnMinDimGetWorkspaceSize(self, dim: i64, keepdim: bool, out, indices, wsSize, exec)`
  - `aclnnMaxDimGetWorkspaceSize(self, dim: i64, keepdim: bool, out, indices, wsSize, exec)`
  - `aclnnArgMinGetWorkspaceSize(self, dim: i64, keepdim: bool, out, wsSize, exec)`
- **Condition / Scalar / Fill (`5`)**:
  - `aclnnSWhereGetWorkspaceSize(condition, self, other, out, wsSize, exec)`
  - `aclnnAddsGetWorkspaceSize(self, other: aclScalar*, alpha: aclScalar*, out, wsSize, exec)`
  - `aclnnPowTensorScalarGetWorkspaceSize(self, exponent: aclScalar*, out, wsSize, exec)`
  - `aclnnEluGetWorkspaceSize(self, alpha: aclScalar*, scale: aclScalar*, inputScale: aclScalar*, out, wsSize, exec)`
  - `aclnnInplaceFillScalarGetWorkspaceSize(selfRef, value: aclScalar*, wsSize, exec)`
- **Indexing / Scatter (`6`)**:
  - `aclnnIndexSelectGetWorkspaceSize(self, dim: i64, index, out, wsSize, exec)`
  - `aclnnGatherGetWorkspaceSize(self, dim: i64, index, out, wsSize, exec)`
  - `aclnnInplaceScatterGetWorkspaceSize(selfRef, dim: i64, index, src, reduce: i64, wsSize, exec)`
  - `aclnnScatterGetWorkspaceSize(self, dim: i64, index, src, reduce: i64, out, wsSize, exec)`
  - `aclnnScatterAddGetWorkspaceSize(self, dim: i64, index, src, out, wsSize, exec)`
  - `aclnnIndexAddGetWorkspaceSize(self, dim: i64, index, source, alpha: aclScalar*, out, wsSize, exec)`
- **Conv / Pool / Upsample (`6`)**:
  - `aclnnConvolutionGetWorkspaceSize(input, weight, biasOpt, stride, padding, dilation, transposed: bool, outputPadding, groups: i64, output, cubeMathType: i8, wsSize, exec)`
  - `aclnnAvgPool2dGetWorkspaceSize(self, kernelSize, strides, paddings, ceilMode: bool, countIncludePad: bool, divisorOverride: i64, cubeMathType: i8, out, wsSize, exec)`
  - `aclnnMaxPool2dWithIndicesGetWorkspaceSize(self, kernelSize, stride, padding, dilation, ceilMode: bool, out, indices, wsSize, exec)`
  - `aclnnUpsampleNearest1dGetWorkspaceSize(self, outputSize, out, wsSize, exec)`
  - `aclnnUpsampleNearest2dGetWorkspaceSize(self, outputSize, out, wsSize, exec)`
  - `aclnnUpsampleBilinear2dGetWorkspaceSize(self, outputSize, alignCorners: bool, scalesH: f64, scalesW: f64, out, wsSize, exec)`
- **RNG (`2` — note parameter type difference)**:
  - `aclnnInplaceUniformGetWorkspaceSize(selfRef, from: f64, to: f64, seed: u64, offset: u64, wsSize, exec)`
  - `aclnnInplaceNormalGetWorkspaceSize(selfRef, mean: f32, std: f32, seed: i64, offset: i64, wsSize, exec)`

### Live 910B4 Verification Record (`2026-12-22`)
- **Standard container env** (`velta-doctor --probe-950 --selftest-tier1 --json`): `status=PASS`, `soc_name=Ascend910B4`, `acl_graph=true`, **`88/88`** symbols loaded, `bf16_mm_selftest` PASS (`cosine=0.999999`, `max_abs_err=0.000488`, `996.60 ms`), `tier1_selftest` **`52/52` PASS** (all 50 new Tier-1 ops including `max_pool2d_with_indices` values + exact `I32` indices `[5, 7, 13, 15]`, plus `d2d_2d_async` and `argmax`/`argmin` `I64 -> U32` checks).
- **Observed `aclnnGelu` mode**: `tanh` (`err_tanh=2.38e-7` vs `err_erf=4.66e-4`).
- **Observed spatial format constraint**: `convolution_1d` and `upsample_nearest_1d` require `ACL_FORMAT_NCL` (`47`); `avg_pool2d`, `max_pool2d_with_indices`, `upsample_nearest_2d`, and `upsample_bilinear_2d` require `ACL_FORMAT_NCHW` (`0`). `velta-cann` promotes `Format::Nd` descriptors automatically inside `ffi::aclnn` (leaving 1D `bias` as `ND`).
- **Observed MXFP4 probe on 910B4**: `supported=false` (`161002` `EZ1001`: `DT_FLOAT4_E2M1` not in `[DT_INT8, DT_INT4]`), expected since native MXFP4 requires Ascend 950+.
- **Clean-env / zero-`LD_LIBRARY_PATH` verification (`2026-12-22`, round 2)**:
  - Root cause of the initial `env -i` `aclrtSetDevice(0)` `507033` failure (captured via `ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3`): `libruntime_v100.so` dynamically `dlopen`s `libtsdclient.so` (not listed in `DT_NEEDED`).
  - Adding `"libruntime_common.so"` and `"libtsdclient.so"` to `preload_named_sonames` in `crates/velta-cann/src/ffi/loader.rs` resolves it completely.
  - Verified live on 910B4 with all 5 Ascend path/loader vars unset: `env -u LD_LIBRARY_PATH -u ASCEND_HOME_PATH -u ASCEND_OPP_PATH -u ASCEND_AICPU_PATH -u ASCEND_TOOLKIT_HOME ./velta-doctor --probe-950 --selftest-tier1 --json` -> exit `0`, `status=PASS`, `soc_name=Ascend910B4`, `cann_root=/usr/local/Ascend/ascend-toolkit/latest`, `acl_graph=true`, **`88/88`** symbols (`missing_ops=0`), `bf16_mm_selftest` PASS (`elapsed_ms=863.431`, `cosine=0.999999`, `max_abs_err=0.000488`), `tier1_selftest` **`52/52` PASS** (`failed=0`, `notes=1`), `mxfp4_probe` `supported=false` (`161002` `EZ1001`: `DT_FLOAT4_E2M1` not in `[DT_INT8, DT_INT4]`).
  - Note: fully empty `env -i` also strips container NPU visibility vars (e.g. `ASCEND_VISIBLE_DEVICES`), so unsetting only the 5 Ascend path/loader variables validates true zero-`set_env.sh` discovery on shared container hosts.

## 11. V0 Verified ABI — Version, VMM, Native MemPool & Repeatable `aclOpExecutor` (`2026-12-24`, Ascend 910B4 CANN 9.2.1)

Harvested directly from live Ascend 910B4 (`/usr/local/Ascend/cann-9.2.1/aarch64-linux/include/{acl/acl_rt.h,acl/acl_rt_memory_soma.h,aclnn/acl_meta.h}` + `nm -D` + live `g++` execution).

### 11.1 Version & Context Prototypes (`libascendcl.so`, `acl/acl_rt.h`)
- `aclrtGetVersion(int32_t* majorVersion, int32_t* minorVersion, int32_t* patchVersion) -> i32` (live 910B4 CANN 9.2.1 returns `ret = 0`, `version = 1.17.0`; header notes deprecated in favor of `aclSysGetVersion`, keep optional fallback).
- Context APIs present in `libascendcl.so`: `aclrtCreateContext`, `aclrtDestroyContext`, `aclrtSetCurrentContext`, `aclrtGetCurrentContext`, `aclrtGetDevice`.

### 11.2 CANN VMM Prototypes & Struct Layouts (`libascendcl.so`, `acl/acl_rt.h`)
- **Enums**:
  - `aclrtMemLocationType`: `ACL_MEM_LOCATION_TYPE_HOST = 0`, `ACL_MEM_LOCATION_TYPE_DEVICE = 1`, `ACL_MEM_LOCATION_TYPE_UNREGISTERED = 2`, `ACL_MEM_LOCATION_TYPE_MANAGED = 3`, `ACL_MEM_LOCATION_TYPE_HOST_NUMA = 4`
  - `aclrtMemAllocationType`: `ACL_MEM_ALLOCATION_TYPE_PINNED = 0`
  - `aclrtMemHandleType`: `ACL_MEM_HANDLE_TYPE_NONE = 0`, `ACL_MEM_HANDLE_TYPE_POSIX = 2`
  - `aclrtMemAttr`: `ACL_DDR_MEM = 0`, `ACL_HBM_MEM = 1`, `ACL_DDR_MEM_HUGE = 2`, `ACL_DDR_MEM_NORMAL = 3`, `ACL_HBM_MEM_HUGE = 4`, `ACL_HBM_MEM_NORMAL = 5`, ..., `ACL_HBM_MEM_HUGE1G = 10`
  - `aclrtMemGranularityOptions`: `ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM = 0`, `ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1`, `ACL_RT_MEM_ALLOC_GRANULARITY_UNDEF = 0xFFFF`
- **Structs (`#[repr(C)]`)**:
  - `aclrtMemLocation { id: u32, r#type: i32 }` (note field order: `id` FIRST, `type` SECOND!)
  - `aclrtPhysicalMemProp { handle_type: i32, allocation_type: i32, mem_attr: i32, location: aclrtMemLocation, reserve: u64 }`
  - `aclrtDrvMemHandle = *mut c_void`
- **Functions (`libascendcl.so`)**:
  - `aclrtMemGetAllocationGranularity(aclrtPhysicalMemProp* prop, aclrtMemGranularityOptions option, size_t* granularity) -> i32`
  - `aclrtReserveMemAddress(void** virPtr, size_t size, size_t alignment, void* expectPtr, uint64_t flags) -> i32`
  - `aclrtReleaseMemAddress(void* virPtr) -> i32`
  - `aclrtMallocPhysical(aclrtDrvMemHandle* handle, size_t size, const aclrtPhysicalMemProp* prop, uint64_t flags) -> i32`
  - `aclrtFreePhysical(aclrtDrvMemHandle handle) -> i32`
  - `aclrtMapMem(void* virPtr, size_t size, size_t offset, aclrtDrvMemHandle handle, uint64_t flags) -> i32`
  - `aclrtUnmapMem(void* virPtr) -> i32`
- **Live 910B4 verification**: `granularity(ACL_HBM_MEM_HUGE) = 2,097,152` (2 MiB), `aclrtReserveMemAddress(4 MiB)` -> `0`, `aclrtMallocPhysical(2 MiB)` -> `0`, `aclrtMapMem` -> `0`, H2D/D2H roundtrip **`match = 1`**, `aclrtUnmapMem` / `aclrtFreePhysical` / `aclrtReleaseMemAddress` all `0`.

### 11.3 Native `aclrtMemPool*` (`acl/acl_rt_memory_soma.h`) — NOT Supported on 910B4
- Symbols (`aclrtMemPoolCreate`, `aclrtMemPoolDestroy`, `aclrtMemPoolMallocAsync`, `aclrtMemPoolFreeAsync`, `aclrtMemPoolTrimTo`) are exported in `libascendcl.so`, **but `aclrtMemPoolCreate` returns `207000` (`ACL_ERROR_RT_FEATURE_NOT_SUPPORT`) on Ascend 910B4 CANN 9.2.1**.
- Therefore `velta-cann` uses our own `offset-allocator` + CANN VMM (with `aclrtMalloc` slab fallback) rather than `aclrtMemPool*`.

### 11.4 Repeatable `aclOpExecutor` & TensorAddr (`libnnopbase.so`, `aclnn/acl_meta.h`)
- **Symbol ownership**: ALL exported in **`libnnopbase.so`** (NOT `libopapi.so`).
- **Exact C Prototypes**:
  - `aclInitTensor(aclTensor* tensor, const int64_t* viewDims, uint64_t viewDimsNum, aclDataType dataType, const int64_t* stride, int64_t offset, aclFormat format, const int64_t* storageDims, uint64_t storageDimsNum, void* tensorDataAddr) -> i32`
  - `aclSetAclOpExecutorRepeatable(aclOpExecutor* executor) -> i32`
  - `aclDestroyAclOpExecutor(aclOpExecutor* executor) -> i32`
  - `aclSetInputTensorAddr(aclOpExecutor* executor, const size_t index, aclTensor* tensor, void* addr) -> i32`
  - `aclSetOutputTensorAddr(aclOpExecutor* executor, const size_t index, aclTensor* tensor, void* addr) -> i32`
  - `aclSetDynamicInputTensorAddr(aclOpExecutor* executor, size_t irIndex, const size_t relativeIndex, aclTensorList* tensors, void* addr) -> i32`
  - `aclSetDynamicOutputTensorAddr(aclOpExecutor* executor, size_t irIndex, const size_t relativeIndex, aclTensorList* tensors, void* addr) -> i32`
  - `aclSetTensorAddr(aclOpExecutor* executor, const size_t index, aclTensor* tensor, void* addr) -> i32`
  - `aclSetRawTensorAddr(aclTensor* tensor, void* addr) -> i32`
  - `aclGetRawTensorAddr(const aclTensor* tensor, void** addr) -> i32`
- **Live 910B4 verification (`aclnnAdd`, `1024 x F32`, 2,000 iterations)**:
  - Functional parity: `aclSetAclOpExecutorRepeatable` -> `0`; Run 1 `out1[0] = 3.00` (expected `3.00`); `aclSetInputTensorAddr(0,1)` + `aclSetOutputTensorAddr(0)` -> `0, 0, 0`; Run 2 `out2[0] = 30.00` (expected `30.00`).
  - Host dispatch latency: **L2 Repeatable = `3.94 µs/op`** (`total_with_sync = 3.95 µs/op`) vs **Standard 2-stage = `7.09 µs/op`** (`1.80x` faster on simple elementwise `aclnnAdd`; complex ops save even more CPU tiling time).
