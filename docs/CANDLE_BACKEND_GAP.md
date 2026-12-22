# Candle CANN 后端算子缺口与 CANN 9.2.1 符号核验清单

> **核验基线（零猜测，全部源自一手源码）**：
> - 上游 `huggingface/candle`：`e3e84bdddd7166561f862054a54a82fa49bde1b8`（2026-12-12，`#4067`），逐行核对 `candle-core/src/{backend.rs,device.rs,op.rs,dtype.rs,scalar.rs,storage.rs,layout.rs,conv.rs,custom_op.rs,tensor.rs,cpu_backend/mod.rs}`。
> - 本仓库 `velta` `main`：`2d401c2`，逐行核对 `crates/velta-cann/src/{lib.rs,runtime.rs,aclnn.rs,ffi/abi.rs,ffi/loader.rs,ffi/aclnn.rs}` 与 [CANN_921_ABI.md](CANN_921_ABI.md)。
> - **红线（MISTAKE-014）**：所有标注“**待 910B4 核验**”的 `aclnn*` 算子均为候选符号名，**未在 910B4 真机头文件与 `libopapi.so` 中核对参数签名与预编译算子包前，严禁编写 FFI 函数原型或宣称可用**。Phase 0 期间 GitCode 910B4 保持关机，真机核验在 Phase 1 开工后统一执行。

---

## 1. `velta-cann` 现有 38 个 ACLNN 算子基线（`2d401c2`）

以 `crates/velta-cann/src/ffi/loader.rs` 中 `SymbolReport::ops`（`37` 对两阶段 `GetWorkspaceSize` + 执行符号 + `1` 个单阶段尺寸查询函数 = **`38`** 个）为准：

| 分类 | 数量 | 已登记符号 | 910B4 CANN 9.2.1 实测说明 |
| :--- | :---: | :--- | :--- |
| **Tier-1 通用计算** | 16 | `aclnnMm`、`aclnnMatmul`、`aclnnBatchMatMul`、`aclnnSilu`、`aclnnMul`、`aclnnMuls`、`aclnnAdd`、`aclnnInplaceAdd`、`aclnnSub`、`aclnnDiv`、`aclnnSoftmax`、`aclnnCast`、`aclnnEmbedding`、`aclnnInplaceCopy`、`aclnnExp`、`aclnnArgMax` | 已封装在 `AclnnOps<'_>`；其中 `aclnnArgMax` 当前在 `velta-infer` 中按 `I64` 输出调用 |
| **Tier-1 激活/数学辅助** | 3 | `aclnnSigmoid`、`aclnnSoftplus`、`aclnnRsqrt` | 可复用为归一化或组合算子积木 |
| **Tier-2 大模型融合与量化** | 14 | `aclnnRmsNorm`、`aclnnAddRmsNorm`、`aclnnRotaryPositionEmbedding`、`aclnnPromptFlashAttentionV3`、`aclnnIncreFlashAttentionV4`（含 `_paged` 包装）、`aclnnWeightQuantBatchMatmulV2`、`aclnnWeightQuantBatchMatmulV3`、`aclnnWeightQuantBatchMatmulNz`、`aclnnChunkGatedDeltaRule`、`aclnnRecurrentGatedDeltaRule`、`aclnnMoeGatingTopKSoftmaxV2`、`aclnnGroupedMatmulV4`、`aclnnSwiGlu`、`aclnnGroupedMatmulWeightNz` | 910B4 上 `GatedDeltaRule` 仅支持 `BF16` 状态；`GroupedMatmulV4` A16W4 须传非空全零 `antiquantOffset` |
| **布局与尺寸查询** | 3 | `aclnnCalculateMatmulWeightSizeV2`（单阶段）、`aclnnTransMatmulWeight`、`aclnnMatmulWeightNz` | `TransMatmulWeight` 支持 `BF16/F16/I8`，不支持 `I4/F32` |
| **仅符号存在（910B4 无内核）** | 2 | `aclnnCausalConv1dFn`、`aclnnCausalConv1dUpdate` | 910B4 CANN 9.2.1 返回 `561112/561002`，**不可作为通用 `conv1d` 后端** |

另：`probe_950_ops()` 对 `aclnnDynamicQuant`、`aclnnQuantBatchMatmulV3`、`aclnnQuantMatmulV4`、`aclnnAddRmsNormDynamicMxQuant`、`aclnnSwigluMxQuant`、`aclnnGroupedMatmulMxQuant`（探测 `aclnnGroupedMatmulActivationQuantWeightNz` 或 `aclnnGroupedMatmulSwigluQuantV2`）仅做 `dlsym` 存在性探测，不含未核验执行原型。

---

## 2. `DType` 与 `Scalar` 精确对照与缺口

### 2.1 `candle_core::DType`（14 项，`#[non_exhaustive]`）vs `velta_cann::DType`（Phase 0 基线 12 项 → Phase 1A 已补至 15 项）

| `candle_core::DType` | 字节数 | `velta_cann::DType` | `abi.rs` 常量（源自 `CANN_921_ABI.md`） | 缺口与语义差异 |
| :--- | :---: | :--- | :--- | :--- |
| `U8` | 1 | `DType::U8` | `ACL_UINT8 = 4` | 已有；Candle 中 `cmp` 输出为 `U8` |
| `U32` | 4 | **Phase 1A 已补 `DType::U32`** | `ACL_UINT32 = 8` | `ArgMin`/`ArgMax` 输出为 `U32`；910B4 各 ACLNN 算子支持度待 Phase 1B 实机核验 |
| `I16` | 2 | **Phase 1A 已补 `DType::I16`** | `ACL_INT16 = 6` | 枚举已齐；910B4 各 ACLNN 算子支持度待 Phase 1B 实机核验 |
| `I32` | 4 | `DType::I32` | `ACL_INT32 = 3` | 已有 |
| `I64` | 8 | `DType::I64` | `ACL_INT64 = 9` | 已有 |
| `BF16` | 2 | `DType::BF16` | `ACL_BF16 = 27` | 已有 |
| `F16` | 2 | `DType::F16` | `ACL_FLOAT16 = 1` | 已有 |
| `F32` | 4 | `DType::F32` | `ACL_FLOAT = 0` | 已有 |
| `F64` | 8 | **Phase 1A 已补 `DType::F64`** | `ACL_DOUBLE = 11` | 枚举已齐；910B4 各 ACLNN 算子对 `DOUBLE` 支持度待 Phase 1B 实机核验 |
| `F8E4M3` | 1 | `DType::F8E4M3FN` | `ACL_FLOAT8_E4M3FN = 36` | 枚举已齐；通用算子在 910B4 支持度待核验（原生 FP8 量化主要面向 Ascend 950+） |
| `F8E8M0` | 1 | `DType::F8E8M0` | `ACL_FLOAT8_E8M0 = 37` | Candle 中为占位类型（无 `WithDType`）；910B4 返回 `161002`，仅 Ascend 950+ |
| `F4` | 0（4-bit） | `DType::F4E2M1` | `ACL_FLOAT4_E2M1 = 40` | Candle 中为占位类型（无 `WithDType`）；910B4 返回 `161002`，仅 Ascend 950+ |
| `F6E2M3` | 0（6-bit） | **无** | 未登记 | Candle 占位类型，返回 `UnsupportedDType` |
| `F6E3M2` | 0（6-bit） | **无** | 未登记 | Candle 占位类型，返回 `UnsupportedDType` |

备注：`velta-cann` 另有 `I8`（`2`）、`Bool`（`12`）、`I4`（`29`），不在 `candle_core::DType` 中。由于 Candle `cmp` 要求返回 `U8`、`where_cond` 接受 `U8/U32/I16/I32/I64`，后端胶水层需在 `ACL_BOOL` 与 `U8`/整型之间做类型转换（或真机验证对应算子是否直收 `U8`/`I32`/`I64`）。

### 2.2 `candle_core::Scalar`（10 项）vs `ffi/aclnn.rs`

- Candle `Scalar` 包含：`U8`, `U32`, `I16`, `I32`, `I64`, `BF16`, `F16`, `F32`, `F64`, `F8E4M3`。
- **Phase 1A 状态**：`velta-cann` 已新增 `pub enum Scalar` 与 `ffi/aclnn.rs` 多类型 `create_scalar`（覆盖 `F32/F64/F16Bits/BF16Bits/I8/I16/I32/I64/U8/U32/Bool`）；各标量类型在 910B4 真机与 `aclnn*` 算子组合兼容性待 Phase 1B 核验（`F8E4M3` 标量待 950+）。

---

## 3. `BackendDevice` 逐方法核对（13/13）

来源：`candle-core/src/backend.rs:141-174`。

| # | 精确签名 | `velta-cann` 对应能力 | 状态 | 缺口 / 实施备注 |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `fn new(ordinal: usize) -> Result<Self>` | `CannRuntime::init(ordinal as i32)` + `WorkspaceArena::new` | 已有 | 需在 `CannDevice` 内用 `Mutex<WorkspaceArena>` 满足 `&self` 不可变接口；多线程须按需调用 `bind_current_thread()` |
| 2 | `fn location(&self) -> DeviceLocation` | `self.rt.device_id()` | 需改 Candle | 在 `device.rs` 新增 `DeviceLocation::Cann { npu_id: usize }`（或上游协商命名） |
| 3 | `fn same_device(&self, rhs: &Self) -> bool` | `self.rt.device_id() == rhs.rt.device_id()` | 已有 | 同时需在 `storage.rs:57` 对齐同卡判定规则（建议按 `location` 或 `Arc::ptr_eq` 确认流安全） |
| 4 | `fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>` | `alloc_device` + `memset_zero_async` | 已有 | 空张量（0 元素）需直接返回空缓冲，不调用 `aclrtMalloc(0)` |
| 5 | `unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>` | `alloc_device(byte_len)` | 已有 | `DeviceBuffer` 已按字节分配，0 元素保护同上 |
| 6 | `fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<Self::Storage>` | `alloc_device` + `h2d` | 已有 | 按字节切片上传；需确认 `h2d` 空切片行为 |
| 7 | `fn storage_from_cpu_storage(&self, src: &CpuStorage) -> Result<Self::Storage>` | `alloc_device` + `h2d` | 已有 | 对 `F64/I16/U32` 依赖 2.1 节 `DType` 补齐 |
| 8 | `fn storage_from_cpu_storage_owned(&self, src: CpuStorage) -> Result<Self::Storage>` | 同上 | 已有 | 同上 |
| 9 | `fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<Self::Storage>` | 无现成算子 | **待补** | 候选：先核验 910B4 上 `aclnnInplaceUniform` 头文件/符号；Phase 1/2 也可先用设备绑定种子在主机端生成并 H2D（后续再换 NPU 原生） |
| 10 | `fn rand_normal(&self, shape: &Shape, dtype: DType, mean: f64, std: f64) -> Result<Self::Storage>` | 无现成算子 | **待补** | 同上，候选：`aclnnInplaceNormal`（待 910B4 核验）或主机端种子生成 + H2D |
| 11 | `fn set_seed(&self, seed: u64) -> Result<()>` | 无 | **待补** | 保存在 `CannDevice` 内部 `Mutex<u64>`（若接入 NPU 随机核则同步传 seed） |
| 12 | `fn get_current_seed(&self) -> Result<u64>` | 无 | **待补** | 读取 `CannDevice` 内部种子状态 |
| 13 | `fn synchronize(&self) -> Result<()>` | `self.rt.default_stream().synchronize()` | 已有 | 若未来支持多流，需同步设备关联流 |

---

## 4. `BackendStorage` 逐方法核对（31/31）

来源：`candle-core/src/backend.rs:6-139`。

> **关键契约差异**：Candle `Layout::start_offset()` 与 `copy2d` 的偏移/步长均以**元素数**计；`velta-cann::TensorView` 无 `start_offset` 字段，必须在构造 `TensorView` 前用 `buf.subslice(start_offset_bytes, remaining_bytes)` 偏移（`ffi/aclnn.rs:168` 传给 `aclCreateTensor` 的 `offset` 固定为 `0`）。

| # | 精确签名（参数简写保留精确类型） | 对应 `velta-cann` 算子 | 分类 | 备注 / 候选符号（未核验者禁编原型） |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `fn try_clone(&self, _: &Layout) -> Result<Self>` | `DeviceBuffer::clone` 或 `d2d_async` | 已有 | 需确认 Candle 对别名写安全要求（推荐按底层缓冲新分配 + `d2d_async`，避免 `scatter_set`/`const_set` 误改共享缓冲） |
| 2 | `fn dtype(&self) -> DType` | 元数据字段 | 已有 | 存在 `CannStorage` 内 |
| 3 | `fn device(&self) -> &Self::Device` | 元数据字段 | 已有 | 存在 `CannStorage` 内 |
| 4 | `fn to_cpu_storage(&self) -> Result<CpuStorage>` | `stream.synchronize()` + `d2h` | 已有 | 异步算子发射后必须先同步再 D2H |
| 5 | `fn affine(&self, _: &Layout, mul: f64, add: f64) -> Result<Self>` | `aclnnMuls` + `aclnnAdd`（需支持标量） | **部分/组合** | 现有 `muls` 仅支持 `f32`；如需 `adds` 标量加，候选 `aclnnAdds`（**待 910B4 核验**），或用 `fill + add` / `sub` 组合 |
| 6 | `fn powf(&self, _: &Layout, alpha: f64) -> Result<Self>` | 无 | **待补** | 候选：`aclnnPowTensorScalar`（**待 910B4 核验**） |
| 7 | `fn elu(&self, _: &Layout, alpha: f64) -> Result<Self>` | 无 | **待补** | 候选：`aclnnElu`（**待 910B4 核验**） |
| 8 | `fn reduce_op(&self, op: ReduceOp, _: &Layout, dims: &[usize]) -> Result<Self>` | 仅 `aclnnArgMax` | **部分缺口** | 逐项见第 5.4 节；注意 `ArgMin/ArgMax` 需返回 **`U32`**，`Sum` 支持多维 `&[usize]` |
| 9 | `fn cmp(&self, op: CmpOp, rhs: &Self, _: &Layout, _: &Layout) -> Result<Self>` | 无 | **待补** | 逐项见第 5.3 节；Candle 要求输出 **`U8`**（0/1） |
| 10 | `fn to_dtype(&self, _: &Layout, dst: DType) -> Result<Self>` | `aclnnCast` | 已有 | 非连续视图需先连续化或真机验证 `aclnnCast` 步长支持；覆盖 `U32/I16/F64` 须真机验证 |
| 11 | `fn unary_impl<B: UnaryOpT>(&self, _: &Layout) -> Result<Self>` | 仅 `aclnnExp`、`aclnnSilu` | **部分缺口** | 逐项见第 5.1 节（19 个算子） |
| 12 | `fn binary_impl<B: BinaryOpT>(&self, rhs: &Self, _: &Layout, _: &Layout) -> Result<Self>` | `aclnnAdd/Mul/Sub/Div` | **部分缺口** | 逐项见第 5.2 节（6 个算子）；需核验零步长广播输入是否被 `aclnn*` 接受 |
| 13 | `fn where_cond(&self, _: &Layout, t: &Self, _: &Layout, f: &Self, _: &Layout) -> Result<Self>` | 无 | **待补** | 候选：`aclnnSWhere`（**待 910B4 核验**；须核验条件张量 `ACL_BOOL` vs `U8/U32/I16/I32/I64`） |
| 14 | `fn conv1d(&self, _: &Layout, k: &Self, _: &Layout, p: &ParamsConv1D) -> Result<Self>` | 无（`CausalConv1d*` 非通用且 910B4 返回 `561112`） | **待补（P0/Whisper）** | 候选：`aclnnConvolution`（**待 910B4 核验**，Whisper 必需） |
| 15 | `fn conv_transpose1d(&self, _: &Layout, k: &Self, _: &Layout, p: &ParamsConvTranspose1D) -> Result<Self>` | 无 | **待补** | 候选：`aclnnConvolution`（`transposed=true`，**待 910B4 核验**） |
| 16 | `fn conv2d(&self, _: &Layout, k: &Self, _: &Layout, p: &ParamsConv2D) -> Result<Self>` | 无 | **待补** | 候选：`aclnnConvolution`（**待 910B4 核验**） |
| 17 | `fn conv_transpose2d(&self, _: &Layout, k: &Self, _: &Layout, p: &ParamsConvTranspose2D) -> Result<Self>` | 无 | **待补** | 候选：`aclnnConvolution`（`transposed=true`，**待 910B4 核验**） |
| 18 | `fn avg_pool2d(&self, _: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self>` | 无 | **待补** | 候选：`aclnnAvgPool2d`（**待 910B4 核验**） |
| 19 | `fn max_pool2d(&self, _: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self>` | 无 | **待补** | 候选：`aclnnMaxPool2d`（**待 910B4 核验**） |
| 20 | `fn upsample_nearest1d(&self, _: &Layout, sz: usize) -> Result<Self>` | 无 | **待补** | 候选：`aclnnUpsampleNearest1d`（**待 910B4 核验**） |
| 21 | `fn upsample_nearest2d(&self, _: &Layout, h: usize, w: usize) -> Result<Self>` | 无 | **待补** | 候选：`aclnnUpsampleNearest2d`（**待 910B4 核验**） |
| 22 | `fn upsample_bilinear2d(&self, _: &Layout, h: usize, w: usize, align_corners: bool, scale_h: Option<f64>, scale_w: Option<f64>) -> Result<Self>` | 无 | **待补** | 候选：`aclnnUpsampleBilinear2d`（**待 910B4 核验**） |
| 23 | `fn gather(&self, _: &Layout, ids: &Self, _: &Layout, dim: usize) -> Result<Self>` | 无 | **待补** | 候选：`aclnnGather`（**待 910B4 核验**，索引含 `U8/U32/I64`） |
| 24 | `fn scatter_set(&mut self, _: &Layout, ids: &Self, _: &Layout, src: &Self, _: &Layout, dim: usize) -> Result<()>` | 无 | **待补** | 候选：`aclnnInplaceScatter` / `aclnnScatter`（**待 910B4 核验**） |
| 25 | `fn scatter_add_set(&mut self, _: &Layout, ids: &Self, _: &Layout, src: &Self, _: &Layout, dim: usize) -> Result<()>` | 无 | **待补** | 候选：`aclnnInplaceScatterAdd` / `aclnnScatterAdd`（**待 910B4 核验**） |
| 26 | `fn index_select(&self, ids: &Self, _: &Layout, _: &Layout, dim: usize) -> Result<Self>` | 仅 `aclnnEmbedding`（限 `dim=0`、rank-2 权重） | **部分缺口** | 通用 `dim != 0` 与高维张量需候选 `aclnnIndexSelect`（**待 910B4 核验**；索引含 `U8/U32/I64`） |
| 27 | `fn index_add(&self, _: &Layout, ids: &Self, _: &Layout, src: &Self, _: &Layout, dim: usize) -> Result<Self>` | 无 | **待补** | 候选：`aclnnIndexAdd` / `aclnnInplaceIndexAdd`（**待 910B4 核验**） |
| 28 | `fn matmul(&self, rhs: &Self, bmnk: (usize, usize, usize, usize), l: &Layout, r: &Layout) -> Result<Self>` | `aclnnMm` / `aclnnBatchMatMul` / `aclnnMatmul` | 已有 | 需按 `(b, m, n, k)` 与 `l/r` 步长/偏移构造 2D/3D `TensorView`；若带非标准广播或跨步，先 `contiguous` 或核验 `aclnnBatchMatMul` 广播支持 |
| 29 | `fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()>` | `aclnnInplaceCopy` | 已有（需核验边界） | `dst_offset` 按元素换算字节 `subslice`；须在 910B4 核验**零步长广播**及高维转置视图是否被 `aclnnInplaceCopy` 直接接受 |
| 30 | `fn copy2d(&self, dst: &mut Self, d1: usize, d2: usize, src_s1: usize, dst_s1: usize, src_o: usize, dst_o: usize) -> Result<()>` | `aclnnInplaceCopy`（2D 步长视图） | 已有（需核验边界） | 构造 `[d1, d2]` 步长 `[src_s1, 1]` / `[dst_s1, 1]` + `subslice`；亦可在 910B4 核验 `aclrtMemcpy2dAsync` 性能与语义 |
| 31 | `fn const_set(&mut self, val: Scalar, l: &Layout) -> Result<()>` | 无 | **待补** | 候选：`aclnnInplaceFillScalar`（**待 910B4 核验**；依赖 2.2 节多类型 `aclCreateScalar`） |

---

## 5. 操作枚举逐项对照（19 Unary + 6 Binary + 6 Cmp + 5 Reduce = 36 项）

来源：`candle-core/src/op.rs:9-73`。

### 5.1 `UnaryOp`（19/19）

| # | 枚举值 | `velta-cann` 现状 | 分类 | 候选 ACLNN 符号（未核验者须 910B4 确认） |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `Exp` | `aclnnExp` | **已有** | — |
| 2 | `Log` | 无 | 待补 | `aclnnLog`（待 910B4 核验） |
| 3 | `Sin` | 无 | 待补 | `aclnnSin`（待 910B4 核验） |
| 4 | `Cos` | 无 | 待补 | `aclnnCos`（待 910B4 核验） |
| 5 | `Abs` | 无 | 待补 | `aclnnAbs`（待 910B4 核验） |
| 6 | `Neg` | 可用 `aclnnMuls(-1.0)` | 可组合 / 建议原生 | `aclnnNeg`（待 910B4 核验；浮点外整数型不可靠 `Muls(-1.0f32)`） |
| 7 | `Recip` | 无 | 待补 | `aclnnReciprocal`（待 910B4 核验） |
| 8 | `Sqr` | 可用 `aclnnMul(x, x)` | 可组合 | 复用已有 `aclnnMul`，零新符号 |
| 9 | `Sqrt` | 无 | 待补 | `aclnnSqrt`（待 910B4 核验；注意现有为 `aclnnRsqrt`） |
| 10 | `Gelu` | 无（tanh 近似） | 待补 | `aclnnGelu`（待 910B4 核验并确认 `approximate` 参数差异） |
| 11 | `GeluErf` | 无（精确 erf 版） | 待补 | `aclnnGelu` / `aclnnErf`（待 910B4 核验模式枚举） |
| 12 | `Erf` | 无 | 待补 | `aclnnErf`（待 910B4 核验） |
| 13 | `Relu` | 无 | 待补 | `aclnnRelu`（待 910B4 核验） |
| 14 | `Silu` | `aclnnSilu` | **已有** | — |
| 15 | `Tanh` | 无 | 待补 | `aclnnTanh`（待 910B4 核验） |
| 16 | `Floor` | 无 | 待补 | `aclnnFloor`（待 910B4 核验） |
| 17 | `Ceil` | 无 | 待补 | `aclnnCeil`（待 910B4 核验） |
| 18 | `Round` | 无 | 待补 | `aclnnRound`（待 910B4 核验） |
| 19 | `Sign` | 无 | 待补 | `aclnnSign`（待 910B4 核验） |

汇总：**已有 2**（`Exp`, `Silu`）· **可组合 2**（`Neg` 浮点、`Sqr`）· **待补 15**（若为整数型 `Neg` 补原生则为 16）。

### 5.2 `BinaryOp`（6/6）

| # | 枚举值 | `velta-cann` 现状 | 分类 | 候选 ACLNN 符号（待 910B4 核验） |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `Add` | `aclnnAdd`（`alpha=1.0`） | **已有** | 注意核验整数型 `alpha` 标量类型 |
| 2 | `Mul` | `aclnnMul` | **已有** | — |
| 3 | `Sub` | `aclnnSub`（`alpha=1.0`） | **已有** | 注意核验整数型 `alpha` 标量类型 |
| 4 | `Div` | `aclnnDiv` | **已有** | — |
| 5 | `Maximum` | 无 | 待补 | `aclnnMaximum`（待 910B4 核验） |
| 6 | `Minimum` | 无 | 待补 | `aclnnMinimum`（待 910B4 核验） |

汇总：**已有 4** · **待补 2**。

### 5.3 `CmpOp`（6/6，Candle 要求输出 `DType::U8`，值为 `0/1`）

| # | 枚举值 | `velta-cann` 现状 | 分类 | 候选 ACLNN 符号（待 910B4 核验） |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `Eq` | 无 | 待补 | `aclnnEqTensor`（待 910B4 核验） |
| 2 | `Ne` | 无 | 待补 | `aclnnNeTensor`（待 910B4 核验） |
| 3 | `Le` | 无 | 待补 | `aclnnLeTensor`（待 910B4 核验） |
| 4 | `Ge` | 无 | 待补 | `aclnnGeTensor`（待 910B4 核验） |
| 5 | `Lt` | 无 | 待补 | `aclnnLtTensor`（待 910B4 核验） |
| 6 | `Gt` | 无 | 待补 | `aclnnGtTensor`（待 910B4 核验） |

汇总：**已有 0** · **待补 6**（须一并核验输出 `ACL_BOOL` 后 `aclnnCast` 至 `U8` 或直接输出 `U8`）。

### 5.4 `ReduceOp`（5/5）

来源：`candle-core/src/cpu_backend/mod.rs:2362-2415` 与 `cpu_backend/mod.rs:290-300`。

| # | 枚举值 | 归约维度与输出类型（Candle 语义） | `velta-cann` 现状 | 分类 | 候选 ACLNN 符号（待 910B4 核验） |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `Sum` | 多维 `&[usize]`，输出同输入类型，`keepdim=true` | 无 | 待补 | `aclnnReduceSum`（待 910B4 核验） |
| 2 | `Min` | 单维，输出同输入类型，`keepdim=true` | 无 | 待补 | `aclnnMinDim` 或 `aclnnAmin`（待 910B4 核验） |
| 3 | `Max` | 单维，输出同输入类型，`keepdim=true` | 无 | 待补 | `aclnnMaxDim` 或 `aclnnAmax`（待 910B4 核验） |
| 4 | `ArgMin` | 单维，输出 **`U32`**，`keepdim=true` | 无 | 待补 | `aclnnArgMin`（待 910B4 核验 + `I64`→`U32` 转换） |
| 5 | `ArgMax` | 单维，输出 **`U32`**，`keepdim=true` | `aclnnArgMax`（当前输出 `I64`） | **已有（需改类型桥接）** | 核验 `aclnnArgMax` 输出 `U32` 支持或追加 `aclnnCast(I64 -> U32)` |

汇总：**已有 1**（`ArgMax`，须补 `U32` 转换）· **待补 4**。

---

## 6. `candle-core` 改动面与 `velta-cann` 基础设施缺口

### 6.1 `huggingface/candle` 上游极薄胶水层触点
- `candle-core/Cargo.toml`：新增可选 `cann = ["dep:velta-cann"]` 特性（零编译期 Ascend SDK 依赖）。
- `candle-core/src/device.rs`：`DeviceLocation::Cann { npu_id }`、`Device::Cann(CannDevice)`、`new_cann`、`as_cann_device`、`is_cann`、`cann_if_available`、`supports_bf16() == true` 及全部方法分支。
- `candle-core/src/storage.rs`：`Storage::Cann(CannStorage)` 及全部转发分支。
- `candle-core/src/lib.rs`：导出 `CannDevice`/`CannStorage`（无 `cann` 特性时提供 `dummy_cann_backend.rs` 占位模块，保持与 `cuda`/`metal` 一致）。
- `candle-core/src/custom_op.rs`（Phase 3 为 `mistral.rs` 预留）：可选在 `CustomOp1/2/3`、`InplaceOp1/2/3`、`InplaceOpN` 增加默认报错的 `cann_fwd`，供 `mistral.rs` 直通 `velta-cann` Tier-2 算子（W4A16、`GroupedMatmulV4`、Paged FlashAttention、`AclGraph`）。

### 6.2 `velta-cann` Phase 1 基础设施状态
1. **免 `set_env.sh` 自动寻库**（`crates/velta-cann/src/ffi/loader.rs`）：**Phase 1A 已离线落地**（覆盖环境变量、`latest`、数字降序 `cann-*` / `ascend-toolkit/*` 扫描、跳过 `stub/` 及按加载根自动补设未定义 `ASCEND_HOME_PATH`/`ASCEND_OPP_PATH`/`ASCEND_AICPU_PATH`），待 910B4 clean `env -i` 实机验证。
2. **独立诊断 CLI `velta-doctor`**：**Phase 1A 已离线落地**（`crates/velta-cann/src/bin/velta-doctor.rs`，零额外运行依赖，`475.4 KiB` ARM64，支持 `--device`/`--probe-950`/`--mxfp4`/`--json`/`--skip-selftest`）。
3. **公共 `DType` 与 `aclCreateScalar` 扩展**：**Phase 1A 已离线落地**（补齐 `U32/I16/F64` 与多类型 `Scalar` 构造），待 910B4 核验算子级兼容性。
4. **发布合规**：`crates/velta-cann/README.md` 与 `docs/CANN_921_ABI.md` 已统一为 **`38`** 个实测算子；`cargo package -p velta-cann --list --allow-dirty` 通过。

### 6.3 Phase 2 三类验证模型最小算子切片
- **文本生成（Llama / Qwen）**：`matmul`、`Add/Sub/Mul/Div`、`Exp/Silu/Sqrt/Neg/Sqr/Cos/Sin`、`ReduceSum/Max`、`ArgMax(U32)`、`Cmp`、`WhereCond`、`IndexSelect`、`CopyStridedSrc`、`ConstSet`、`Cast`。
- **Embedding（BERT / BGE / MiniLM）**：在上述基础上新增 **`Gelu` / `GeluErf` / `Erf` / `Tanh`**（用于激活与 `pooler`）、`ReduceSum`（mean pooling）、`Sqrt`（LayerNorm 与 L2 归一化）。
- **Whisper（语音识别）**：在上述基础上强制新增 **`conv1d`**（Mel 频谱前端 2 层 1D 卷积，含 `padding/stride/dilation/groups`）。

---

## 7. Phase 1 上机待核验 `aclnn*` 头文件与符号探针清单

开机后在 910B4 上统一用 `grep` + `nm`/`dlsym` 读取 `/usr/local/Ascend/cann-9.2.1/aarch64-linux/include/aclnnop/*.h` 与 `libopapi.so`，逐条确认精确 C 原型、`aclDataType` 支持矩阵与返回码后再写入 `docs/CANN_921_ABI.md` 和 `crates/velta-cann`：

| 优先级 | 用途 | 候选符号（均待 910B4 核验） | 额外核验点 |
| :---: | :--- | :--- | :--- |
| **P0** | 数学与激活（文本 + Embedding） | `aclnnLog`, `aclnnSin`, `aclnnCos`, `aclnnAbs`, `aclnnNeg`, `aclnnReciprocal`, `aclnnSqrt`, `aclnnGelu`, `aclnnErf`, `aclnnRelu`, `aclnnTanh`, `aclnnFloor`, `aclnnCeil`, `aclnnRound`, `aclnnSign` | `aclnnGelu` 是否区分 tanh 近似与精确 erf 模式；整数型 `Neg/Abs` |
| **P0** | 二元极值与比较 | `aclnnMaximum`, `aclnnMinimum`, `aclnnEqTensor`, `aclnnNeTensor`, `aclnnLeTensor`, `aclnnGeTensor`, `aclnnLtTensor`, `aclnnGtTensor` | 比较输出 `ACL_BOOL` → `U8` 转换；零步长广播支持 |
| **P0** | 归约与条件选择 | `aclnnReduceSum`, `aclnnMin`/`aclnnMinDim`/`aclnnAmin`, `aclnnMax`/`aclnnMaxDim`/`aclnnAmax`, `aclnnArgMin`, `aclnnArgMax`(核验 `U32`), `aclnnSWhere` | `Sum` 多维；`Where` 谓词类型；`ArgMin/ArgMax` 输出类型 |
| **P0** | 标量、填充与索引 | `aclnnAdds`, `aclnnPowTensorScalar`, `aclnnElu`, `aclnnInplaceFillScalar`, `aclnnIndexSelect`, `aclnnGather`, `aclnnInplaceScatter`/`aclnnScatter`, `aclnnInplaceScatterAdd`/`aclnnScatterAdd`, `aclnnIndexAdd`/`aclnnInplaceIndexAdd` | 索引张量对 `U8/U32/I64` 支持度；`aclCreateScalar` 多类型兼容 |
| **P0** | Whisper 必需卷积 | `aclnnConvolution` | 覆盖 `conv1d`/`conv2d`/`conv_transpose*` 的 `stride/padding/dilation/groups` |
| **P1** | 视觉池化与插值（Candle 全量） | `aclnnAvgPool2d`, `aclnnMaxPool2d`, `aclnnUpsampleNearest1d`, `aclnnUpsampleNearest2d`, `aclnnUpsampleBilinear2d` | `align_corners` 与 `scale_h/scale_w` 语义对齐 |
| **P1** | 随机数与 2D 拷贝 | `aclnnInplaceUniform`, `aclnnInplaceNormal`, `aclrtMemcpy2dAsync` | 是否支持 `BF16/F16/F32` 及 seed 控制 |
| **P2** | `burn-cann` 反向与训练核验（Phase 4） | 核验上述基础算子反向组合、`aclnnLayerNorm`/`aclnnLayerNormBackward`、`aclnnBatchNorm*`（按 Phase 4 实测需求补齐） | `F32`/`BF16` 梯度精度核对 |

---

## 8. 统计汇总

| 统计维度 | 已有（可直接用或已有积木） | 可用现有算子组合 | 待补（须 910B4 核验后编码） | 合计 |
| :--- | :---: | :---: | :---: | :---: |
| `UnaryOp` | 2 (`Exp`, `Silu`) | 2 (`Sqr`, 浮点 `Neg`) | 15（整数 `Neg` 另计） | **19** |
| `BinaryOp` | 4 (`Add`, `Mul`, `Sub`, `Div`) | 0 | 2 (`Maximum`, `Minimum`) | **6** |
| `CmpOp` | 0 | 0 | 6 (`Eq/Ne/Le/Ge/Lt/Gt`) | **6** |
| `ReduceOp` | 1 (`ArgMax`，需补 `U32` 桥接) | 0 | 4 (`Sum`, `Min`, `Max`, `ArgMin`) | **5** |
| `BackendStorage` 其它方法 | 9（含 `try_clone`, `dtype`, `device`, `to_cpu_storage`, `to_dtype`, `matmul`, `copy_strided_src`, `copy2d`, 及仅 `dim=0` 的 `index_select`） | 1 (`affine` 缺标量加) | 17（`powf`, `elu`, `where_cond`, 4 卷积, 2 池化, 3 插值, `gather`, `scatter_set`, `scatter_add_set`, `index_add`, `const_set`） | **27**（加 4 枚举方法 = **31**） |
| `BackendDevice` 方法 | 9（含 `new`, `location`*, `same_device`, `zeros_impl`, `alloc_uninit`, 3 个 `storage_from_*`, `synchronize`） | 0 | 4（`rand_uniform`, `rand_normal`, `set_seed`, `get_current_seed`） | **13** |

*\*注：`location` 在 `velta-cann` 侧已有 `device_id()`，只需在 `candle-core/src/device.rs` 新增枚举变体。*
