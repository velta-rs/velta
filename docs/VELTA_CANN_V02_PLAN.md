# `velta-cann 0.2.0` 底层架构打磨与多代真机验证完整执行计划

> **创建日期**：`2026-12-24` | **基线提交**：`f5d4665`（已双推 GitCode `origin` 与 GitHub `github`）  
> **前置依据**：[CANN_921_ABI.md](CANN_921_ABI.md)（含第 11 节 V0 真机活体实测）、[SPEC.md](SPEC.md)、[ROADMAP.md](ROADMAP.md)  
> **文档用途**：供后续执行 Agent 在零历史对话上下文下直接按阶段推进（V1 本机 `0` 卡时重构 → V2 免费 910B4 回归压测 → V3 950PR 双代拉通 → V4 发布与上游 PR 更新）。

---

## 1. 执行约束与硬红线（必读）

1. **安全与合规**：严禁在代码、注释、测试夹具或文档中写入密码、Token、私钥或本机绝对路径（`secret_audit.py` 提交前硬检查）。
2. **用词与事实纪律**：
   - 文档采用标准工程中文，不使用空泛造词、英文直译俚语或比喻词。
   - **只引用真实实测数据**：未完成真机运行的目标一律标注“待实测”，禁止用合成测试或 Mock 冒充真机验收通过。
   - 适配或调用任何新 CANN API 前，必须先核对 [CANN_921_ABI.md](CANN_921_ABI.md) 或目标机真实头文件与 `nm -D` 符号；严禁凭记忆猜函数签名。
3. **代码与产物硬指标**：
   - `crates/velta-cann`：仅 `src/ffi/` 允许 `unsafe`，其余模块必须保持 `#[forbid(unsafe_code)]`；
   - `crates/velta-infer` 与 `crates/burn-cann`：全 Crate 保持 `#![forbid(unsafe_code)]`；
   - 单文件行数上限：新增或重构后的每个 `.rs` 文件严格 **`< 500` 行**；
   - 产物体积红线：`velta` ARM64 单二进制 `< 5 MiB`（当前 `4.8 MiB`）、`libvelta_capi.so` `< 4 MiB`（当前 `3.4 MiB`）、`velta-doctor` `< 1 MiB`（当前 `694.6 KiB`）；
   - 不修改 `AGENTS.md`；不顺手扩展 `velta-infer` 新模型。
4. **外部发布暂停点**：
   - 在执行以下操作前必须暂停并等待用户确认：① 向 `crates.io` 发布新版本；② 向第三方 GitHub 仓库（`tracel-ai/burn`、`huggingface/candle`、`EricLBuehler/mistral.rs`）提交新 PR / Comment / 更新已开 PR；③ 启动付费或限量 950PR 云机（预期预算 `2~4` 卡时 / `100` 卡时额度）。
   - 免费云卡（GitCode 910B4）或 HiDevLab 950PR 每次运行结束后必须停机释放额度。
5. **当前外部生态状态（截至 `2026-12-24`）**：
   - 已发布 crates.io：`velta-cann 0.1.0`、`burn-cann 0.1.0`（注意 `crates/burn-cann` 位于根 `Cargo.toml` 的 `exclude` 列表，声明独立 `[workspace]`）。
   - 已提交上游（均为 `OPEN`，尚无评论/审查）：
     - `tracel-ai/burn`：Discussion `#7015`、PR `#7016`（`velta-rs/burn` `docs/burn-cann-community-backend` `d98c1ca`）
     - `huggingface/candle`：Discussion `#4336`、PR `#4337`（`velta-rs/candle` `feat/cann-backend-pr` `58f1d96`；验收分支 `feat/cann-verify` `6546205`）
     - `EricLBuehler/mistral.rs`：Issue `#2604`（`HARMONY_ALTERNATE_EOS`）、Issue `#2605`（`HybridRecurrentMetadata`）、Discussion `#2606`（`velta-rs/mistral.rs` `feat/cann-backend` `e6d9ecf`）

---

## 2. 战略定位与第一性原理目标

### 2.1 优先级排序

1. **核心 1（底层公共运行时 `velta-cann`）** 与 **核心 2（多代真机兼容实测体系）** 为第一优先级，二者稳固后，上层差异化组件（`velta-infer` 密文加载、`velta-capi` 嵌入式 `.so`）自然成立。
2. 端到端性能与可靠性拆解为 5 个物理项：

$$T_{\text{total}} = T_{\text{host}} + T_{\text{mem}} + T_{\text{io}} + T_{\text{compute}} + T_{\text{compat}}$$

| 物理项 | 瓶颈本质 | `0.1.0` 现状 | `0.2.0` 超越目标（可实测证伪） |
| :--- | :--- | :--- | :--- |
| **`T_host`** | 包装层堆分配 + `aclCreateTensor` + Stage-1 `GetWorkspaceSize` | 每操作数 3 个 `Vec<i64>` + 4~12 次 `Arc::clone`；每次重跑 Stage-1 | 零堆分配 + 借用守卫 + L2 可复用执行器缓存（`aclnnAdd` 已实测 `7.09 → 3.94 µs/op`）+ 静态图 `AclGraph` (`~8.5 µs`/图) |
| **`T_mem`** | 驱动层 `aclrtMalloc`/`aclrtFree` + 外部碎片 + 同步停顿 | 上层 3 框架各写一套 `inflight` 队列；每 256 块强制 `stream.synchronize()` | `offset-allocator` $O(1)$ 子分配 + CANN VMM 2 MiB 物理页按需映射 + 同流零停顿复用（安全 API 永不触发 `507035`） |
| **`T_io`** | 无所有权保护的异步 DMA + 串行搬运 | 借用 `&HostPinnedBuf` 存在同步前被修改/释放的未定义行为风险 | `PinnedTransfer` 持有 `Arc<HostPinnedBuf>` 与 `Event`，编译期禁止悬垂 DMA；保留双流重叠原语 |
| **`T_compute`** | 算力利用率与芯片专属低比特路径 | 910B4 已验通 W4A16/MoE/FA；950PR NZ/FP8/MXFP4 未实测 | 910B4 与 950PR 均走各自最高算力原生核（950PR `nz_active=true`、`FP8`、`MXFP4`、`FP32-GDN`） |
| **`T_compat`** | 环境变量、卡型差异、CANN 版本与语义差异 | 仅测 `910B4 × 9.2.1`；特判散落 4 个仓库；无 `wasm32` 编译支持 | 免 `set_env.sh` + `wasm32` 可编译 + 单一 `DeviceCapabilities` 能力层 + `--compat-report` 标准报告 |

---

## 3. V0 真机已核验事实（`2026-12-24`，Ascend 910B4 · CANN 9.2.1）

所有签名与结果来自 [tools/probe_910b4_v0_vmm_l2.sh](../tools/probe_910b4_v0_vmm_l2.sh) 实跑与 [CANN_921_ABI.md](CANN_921_ABI.md#11-v0-verified-abi--version-vmm-native-mempool--repeatable-aclopexecutor-2026-12-24-ascend-910b4-cann-921)：

| 项目 | 归属动态库 | 实测结果 | 架构决策 |
| :--- | :--- | :--- | :--- |
| `aclrtGetVersion` | `libascendcl.so` | 返回 `0`、`1.17.0`（头文件标注已弃用，推荐 `aclSysGetVersion`；保留可选探测） | 结合磁盘 `version.cfg` / `ascend_toolkit_install.info` 双重解析版本 |
| `aclrtGetSocName` | `libascendcl.so` | 返回 `Ascend910B4` | 并入 `DeviceCapabilities` |
| **CANN VMM API** | `libascendcl.so` | `ACL_HBM_MEM_HUGE` 粒度 `2,097,152` B（`2 MiB`）；`Reserve(4 MiB) → MallocPhysical(2 MiB) → MapMem → H2D/D2H match=1 → Unmap/FreePhysical/Release` 全返回 `0` | **启用**（VMM 可扩展虚拟段 + 不支持芯片自动回退大页 Slab） |
| **`aclrtMemLocation`** | `acl/acl_rt.h` | **字段顺序：`{ id: u32, r#type: i32 }`**（`id` 在前，`type` 在后） | `#[repr(C)]` 严格对齐，禁止凭经验写反 |
| **`aclrtMemPool*`** | `libascendcl.so` | 符号存在，但 **`aclrtMemPoolCreate` 返回 `207000`**（`ACL_ERROR_RT_FEATURE_NOT_SUPPORT`） | **禁用**，不依赖原生 `aclrtMemPool*` |
| **可复用 `aclOpExecutor` & `TensorAddr`** | **`libnnopbase.so`**（不在 `libopapi.so`） | `aclSetAclOpExecutorRepeatable`、`aclSetInputTensorAddr`、`aclSetOutputTensorAddr`、`aclSetDynamicInputTensorAddr`、`aclSetDynamicOutputTensorAddr`、`aclSetTensorAddr`、`aclSetRawTensorAddr`、`aclGetRawTensorAddr`、`aclInitTensor`、`aclDestroyAclOpExecutor` 全部导出；`aclnnAdd` `1024×F32` Run1=`3.00`、改址后 Run2=`30.00`；2,000 次均耗 **L2 `3.94 µs/op` vs 标准两阶段 `7.09 µs/op`（`1.80x`）** | **启用** LRU L2 可复用执行器缓存（遇到不可复用算子平滑回退标准两阶段） |
| 已知 910B4 语义差异 | `libopapi.so` | `aclnnGelu` 为 `tanh` 近似；`aclnnRound` 为偶数舍入；`U32` 二元/比较/条件选择缺核；`aclnnCausalConv1d*` 返回 `561112/561002`；`aclnnWeightQuantBatchMatmulNz` 返回 `361001 EZ9903`；`W4A16` bias 要求 `DT_FLOAT`；`GroupedMatmulV4` I4 要求非空全零 `BF16` `antiquantOffset`（`aclTensorList <= 128`） | 全部收敛进 `DeviceCapabilities` 常量与探测逻辑 |

---

## 4. `velta-cann 0.1.0` 现存 6 项缺陷清单（执行依据）

| 编号 | 级别 | 问题 | 源码位置 |
| :---: | :---: | :--- | :--- |
| **D1** | `P0` | `DeviceBuffer::drop` 直调 `aclrtFree`，安全 API 下会触发 `507035`；`velta-infer`/`burn-cann`/`candle` 三处重复手写 `inflight` 队列且每 256 块停顿同步 | `crates/velta-cann/src/ffi/handles.rs` (`RawDeviceSlab::drop`) |
| **D2** | `P0` | `h2d_pinned_async` / `d2h_pinned_async` 借用 `&HostPinnedBuf` / `&mut HostPinnedBuf`，同步前若被释放或改写会造成 DMA 悬垂读写 | `crates/velta-cann/src/runtime.rs` |
| **D3** | `P0` | `bind_current_thread` 无内部 TLS 缓存且每次累加 `set_device_count`；`same_context` 仅覆盖 3 个拷贝接口，全部 `AclnnOps` 与 `AclGraph` 均未校验；`std::env::set_var` 在多线程下存在数据竞争；大多数运行时调用使用 `check_status` 丢弃了 `aclGetRecentErrMsg()` | `crates/velta-cann/src/ffi/handles.rs`、`crates/velta-cann/src/ffi/loader.rs` |
| **D4** | `P1` | `TensorView`/`TensorDesc` 每次堆分配 `Vec<i64>`；栈内 RAII 守卫每次 `Arc::clone(&CannLibraries)`；`WorkspaceArena` 未绑定 `Stream`；`muls`/`add`/`sub`/`inplace_add` 参数类型为 `f32` 而非 `Scalar` | `crates/velta-cann/src/aclnn.rs`、`crates/velta-cann/src/ffi/aclnn.rs` |
| **D5** | `P1` | `HardwareProfile` 仅依赖 `dlsym`，未读取 CANN 版本，未扫描 `nnrt/*`、`nnae/latest` 与 `LD_LIBRARY_PATH` 祖先目录，未收敛 910B4/950PR 语义差异 | `crates/velta-cann/src/runtime.rs`、`crates/velta-cann/src/ffi/loader.rs` |
| **D6** | `P1` | 超大文件膨胀（`ffi/aclnn.rs` `2,984` 行、`aclnn.rs` `2,435` 行、`ffi/loader.rs` `1,596` 行、`velta-doctor.rs` `1,236` 行、`runtime.rs` `1,017` 行）；`libloading` 无条件引入导致无法编译 `wasm32-unknown-unknown`；仓库尚无 `.github/` 与 Fake-CANN 动态库 CI | `crates/velta-cann/Cargo.toml`、`crates/velta-cann/src/` |

---

## 5. 核心手写 vs 成熟开源复用矩阵

| 组件 | 策略 | 选型 / 协议 | 约束说明 |
| :--- | :---: | :--- | :--- |
| $O(1)$ 显存偏移子分配 | **复用** | `offset-allocator`（MIT，零外部依赖） | 以 `256 B` 为最小粒度（`u32` 偏移可寻址 `1 TiB`）；接入前用 `cargo search` / `cargo add` 确认 crates.io 最新稳定版本 |
| 栈内联维度数组 | **复用** | `smallvec`（MIT/Apache-2.0） | `SmallVec<[i64; 8]>`，超过 8 维自动溢出到堆 |
| L2 缓存哈希 | **复用** | `rustc-hash`（MIT/Apache-2.0，零依赖） | `FxHashMap` 用于 `(op, shape, stride, dtype, format, attrs)` 缓存键 |
| 同步锁 | **复用** | `parking_lot`（MIT/Apache-2.0） | 替代热路径 `std::sync::Mutex` |
| 动态库加载 | **复用** | `libloading = "0.8"` | 迁入 `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]` |
| JSON 诊断输出 | **复用** | `serde` / `serde_json`（已在根 `Cargo.lock`） | 设为可选特性（供 `velta-doctor` 开启），避免核心库默认增加序列化依赖 |
| 上层框架与模型 | **复用** | `candle` / `mistral.rs` / `burn` | 不在 `velta-infer` 重复建设模型与训练能力 |
| 多版本 FFI 与免脚本加载器 | **手写** | 声明式 `define_aclnn_ops!` + ELF64 `DT_NEEDED`（保留现有零依赖实现） | 补齐 `nnrt/*`、`nnae/latest`、`LD_LIBRARY_PATH` 祖先扫描与版本读取 |
| 流序显存引擎（`StreamPool` + VMM） | **手写** | 基于 `offset-allocator` + CANN VMM（不可用时自动回退大页 Slab）+ 纪元回收 + 池化 `Event` | 禁止为每个释放张量单独创建 `aclrtEvent` |
| L2 `aclOpExecutor` 复用缓存 | **手写** | 基于 `libnnopbase.so` 已核验符号 + `FxHashMap` LRU + `aclDestroyAclOpExecutor` | 注意不可复用算子与动态形状的显式退回逻辑 |
| `ExecutionQueue` + `PinnedTransfer` | **手写** | 流绑定专属 `WorkspaceArena` + 内部 TLS 线程绑定 + DMA 所有权租约 | 消除 D2/D3/D4，供三框架直接复用 |
| `DeviceCapabilities` + `velta-doctor v2` + Fake-CANN CI | **手写** | 统一能力画像、标准化兼容 JSON、Linux 假库 `dlopen` 回归测试 | 沉淀跨卡型与跨 CANN 版本长期壁垒 |

---

## 6. 目标文件结构（全 crate 每 `.rs` 文件 `< 500` 行）

```text
crates/velta-cann/
├── Cargo.toml                  # 0.2.0；libloading 非 wasm32；serde/serde_json 可选供 cli
├── src/
│   ├── lib.rs                  # 公开导出与模块边界（#![deny(unsafe_code)]，仅 ffi 允许 unsafe）
│   ├── error.rs                # CannError（补 UnsupportedPlatform、CrossContext 等变体）
│   ├── types.rs                # DType、Format、Scalar、SmallDims、MemInfo、LoadedLibraries
│   ├── caps.rs                 # SocFamily、CannVersion、DeviceCapabilities、SymbolReport
│   ├── allocator/
│   │   ├── mod.rs              # StreamPool（offset-allocator + epoch + 池化 Event）
│   │   ├── vmm.rs              # CANN VMM 可扩展虚拟段管理（2 MiB 粒度，按需映射/解绑）
│   │   └── slab.rs             # aclrtMalloc 大页 Slab 回退后端
│   ├── arena.rs                # WeightArena（256B 对齐）+ WorkspaceArena（绑流）
│   ├── runtime.rs              # CannRuntime、DeviceBuffer、HostPinnedBuf、PinnedTransfer、Stream、Event
│   ├── exec_queue.rs           # ExecutionQueue（Stream + WorkspaceArena + StreamPool + L2Cache）
│   ├── graph.rs                # AclGraph 与 CaptureMode（捕获期冻结池与异常回滚）
│   ├── l2_cache.rs             # Repeatable aclOpExecutor LRU 缓存（FxHashMap + 命中率统计）
│   ├── ops/
│   │   ├── mod.rs              # AclnnOps、TensorView（SmallVec 栈内联维度）
│   │   ├── elem.rs             # 一元/二元/标量（支持 Scalar 全精度）/比较/条件选择
│   │   ├── reduce.rs           # 归约、argmax/argmin、amin/amax、min_dim/max_dim
│   │   ├── index.rs            # index_select、gather、scatter*、index_add、embedding
│   │   ├── spatial.rs          # convolution、avg_pool2d、max_pool2d_with_indices、upsample*
│   │   ├── matmul.rs           # mm、matmul、bmm、NZ 转换与矩阵乘、W4A16/W8A16
│   │   ├── llm.rs              # rms_norm、add_rms_norm、rope、swi_glu、flash/paged attn、GDN
│   │   └── quant.rs            # MoE gating、grouped_matmul_v4/nz、950PR 预留入口（按真实原型补齐）
│   ├── ffi/
│   │   ├── mod.rs
│   │   ├── abi.rs              # 核心常量与 runtime/VMM/mem_location（id 在前）/graph/meta 原型
│   │   ├── abi_ops.rs          # define_aclnn_ops! 声明式算子签名表
│   │   ├── elf.rs              # 零依赖 ELF64 DT_NEEDED 解析与插件预加载
│   │   ├── loader.rs           # 多版本目录发现（cann/toolkit/nnrt/nnae）+ 版本读取 + 条件加载
│   │   ├── handles.rs          # DeviceContext（引用计数 + 内部 TLS）+ 全量 check_status_with_libs
│   │   ├── guards.rs           # 借用 &'a CannLibraries 的 Tensor/Scalar/IntArray/List/Executor 守卫
│   │   ├── vmm.rs              # VMM FFI 安全封装
│   │   ├── executor_cache.rs   # libnnopbase.so Repeatable/TensorAddr/InitTensor FFI 封装
│   │   ├── wasm_stub.rs        # wasm32-unknown-unknown 轻量占位实现
│   │   └── ops/                # 按 elem/reduce/index/spatial/matmul/llm/quant 拆分（各 < 450 行）
│   └── bin/velta_doctor/
│       ├── main.rs             # CLI 入口（serde_json 序列化，移除手写拼接）
│       ├── selftest.rs         # BF16 MM + Tier-1 52 项自检
│       ├── dtype_matrix.rs     # dtype × op 自动活体矩阵扫描
│       ├── stress.rs           # 万次池化分配压测、L2 缓存对比基准、多线程并发、AclGraph 自检
│       └── compat_report.rs    # 标准化 --compat-report JSON 输出
└── tests/
    └── fake_cann/              # 可编译假 libascendcl/libnnopbase/libopapi 共享库桩与全链路测试
```

---

## 7. 分阶段详细任务与可证伪验收条件

### Phase V1：`velta-cann 0.2.0` 本机内核重构（`0` 卡时）

建议采用串行构建单元推进（共享 Cargo `target/` 目录避免构建锁冲突），每个单元按“前置核查 → 实现并清理旧代码 → 独立审查（确认零违规、零死代码、单测真实有效）”推进；若连续 `2` 轮未通过则停止上报。

| 单元 | 核心改造内容 | 退出验收判据 |
| :---: | :--- | :--- |
| **V1.1 依赖、版本与模块骨架** | `Cargo.toml` 升 `0.2.0`，接入 `offset-allocator`/`smallvec`/`rustc-hash`/`parking_lot`，`libloading` 限非 `wasm32`，`serde`/`serde_json` 设可选 `cli` 特性；落地 `types.rs`（`SmallDims`）、`ffi/abi_ops.rs`（`define_aclnn_ops!`）、`ffi/wasm_stub.rs` 与 `ffi/loader.rs`（补 `nnrt/*`、`nnae/latest`、`LD_LIBRARY_PATH` 祖先扫描、`aclrtGetVersion`/`version.cfg`、单线程 `prepare_process_env()` 替代多线程 `set_var`） | `cargo check --target wasm32-unknown-unknown -p velta-cann --no-default-features`（本机无 target 时须先记录或通过 CI 验证）零报错；`cargo test -p velta-cann` 全绿 |
| **V1.2 上下文、守卫与安全 DMA** | 重构 `ffi/handles.rs`（内部 TLS `bind_current_thread`、精确配对 `set/reset`、全量 `check_status_with_libs`）；`ffi/guards.rs` 全改借用 `&'a CannLibraries`；`runtime.rs` 与全部 `AclnnOps` 补 `same_context`；新增 `PinnedTransfer` 持有 `Arc<HostPinnedBuf>` + `Event`；`muls`/`add`/`sub`/`inplace_add` 增 `Scalar` 接口 | 单测覆盖：跨卡混用返回 `CrossContext`；`PinnedTransfer` 在同步完成前编译期不可可变借用或释放底层缓冲；`SmallDims` 8 维以内零堆分配 |
| **V1.3 显存引擎（`StreamPool` + VMM）** | 按 `CANN_921_ABI.md` 第 11.2 节真实布局（`aclrtMemLocation { id: u32, r#type: i32 }`）封装 `ffi/vmm.rs` 与 `allocator/vmm.rs`；实现 `allocator/slab.rs` 回退后端；`allocator/mod.rs` 基于 `offset-allocator`（`256 B` 单位）实现流纪元回收 + 池化 `Event` 跨流同步；`DeviceBuffer::drop` 归还至所属流池 | Mock 单测 + 属性测试（`proptest`）验证：256B 对齐、无重叠分配、同流复用 `malloc_count == 1`、跨流复用插入事件同步、VMM 失败自动回退 Slab |
| **V1.4 L2 执行器缓存与 `ExecutionQueue`** | 按 `CANN_921_ABI.md` 第 11.4 节 `libnnopbase.so` 真实原型封装 `ffi/executor_cache.rs` 与 `l2_cache.rs`（`FxHashMap` LRU、按算子白名单/开关控制、不可复用自动回退标准两阶段、驱逐与 `Drop` 必调 `aclDestroyAclOpExecutor`）；新增 `exec_queue.rs` 绑定 `Stream + WorkspaceArena + StreamPool + L2Cache`；清理旧超长文件 | 所有 `.rs` 文件严格 **`< 500` 行**；`cargo clippy -p velta-cann --all-targets -- -D warnings` 零警告；`cargo test -p velta-cann` 全绿 |
| **V1.5 `velta-doctor v2` 与 `DeviceCapabilities`** | 实现 `caps.rs`（统一封装版本、SoC、已知核可用性、舍入/激活语义、NZ/FP8/MXFP4 位及可选活体探测）；拆分 `bin/velta_doctor/`，新增 `--dtype-matrix`、`--stress-alloc`、`--stress-threads`、`--bench-l2`、`--test-graph`、`--compat-report`（JSON 使用 `serde_json`） | `cargo zigbuild --release -p velta-cann --bin velta-doctor --target aarch64-unknown-linux-gnu.2.28` 体积 `< 1 MiB`；`--help` 与离线单测通过 |
| **V1.6 Fake-CANN 动态库桩与 GitHub Actions CI** | 新增 `crates/velta-cann/tests/fake_cann/`（编译出假 `libascendcl.so` / `libnnopbase.so` / `libopapi.so`，追踪每次分配/释放、VMM 映射/解绑、流同步、事件、`aclCreateTensor`/`aclDestroyTensor`、Repeatable executor 创建/改址/销毁、`AclGraph` 异常中止）；新建 `.github/workflows/ci.yml`（Linux 跑 Fake-CANN 测试 + `wasm32` 检查 + `clippy` + `secret_audit`） | 在 Linux（或 WSL/Docker）实跑 Fake-CANN 集成测试断言：**0 显存泄漏、0 提前释放、0 描述符泄漏、0 executor 泄漏、`AclGraph` panic 回滚安全**（本机若无 Linux 运行环境则明确标注待 CI 实测） |
| **V1.7 根工作区与三框架瘦身适配** | 同步更新 `crates/velta-infer` 与 `crates/burn-cann` 接入 `velta-cann 0.2.0`（删除各自手写的 `inflight` 队列与 TLS `bind_thread`）；同步更新本地 `scratch/candle`（`feat/cann-backend-pr` / `feat/cann-verify`）与 `scratch/mistral.rs`（暂不推送第三方 PR 更新，待 V2 真机验证与用户确认） | `cargo clippy --workspace --all-targets -- -D warnings` 零警告；`cargo test --workspace` 全绿；`crates/burn-cann` `clippy` + `test` 全绿；`velta` `< 5 MiB`、`libvelta_capi.so` `< 4 MiB` |

> **API 兼容提示**：`velta-cann` 仍处于 `0.x`，允许在 `0.2.0` 做干净接口升级，但必须在同一批提交内同步适配 `velta-infer` 与 `burn-cann`，并在 `crates/velta-cann/CHANGELOG.md` 写明迁移对照表。

---

### Phase V2：GitCode 免费 910B4 全量回归压测（`0` 消耗 950PR 卡时）

全部 ARM64 二进制在本机 `cargo zigbuild` 编好后再同步至 910B4 执行，跑完即停机：

1. **标准环境 & 清除 5 个环境变量双跑 `velta-doctor v2`**：
   - `--probe-950 --selftest-tier1 --dtype-matrix --stress-alloc --stress-threads --bench-l2 --test-graph --compat-report --json`
   - 核验指标：
     - `88/88` 符号、`52/52` Tier-1 全绿；
     - 万次连续分配释放 **`0` 次 `507035`、`0` 字节稳态漂移**；
     - 实测记录 **`StreamPool` (VMM) vs `aclrtMalloc` 耗时对比**、`L2 Repeatable` vs `标准两阶段` 多算子加速比、`AclGraph` 捕获/重放精度与延迟；
     - 多线程并发压测 `0` 错误。
2. **三框架回归对比（`0.1.0` vs `0.2.0`）**：
   - `burn-cann`：标准与免脚本双跑 `11/11` PASS（`0` 漂移），记录耗时变化；
   - `candle`（`feat/cann-verify`）：`67/67` + `Qwen3-0.6B` / `Qwen3-4B-Instruct-2507` / `Qwen3-Embedding-0.6B` / `whisper-large-v3-turbo` 全绿，记录 prefill/decode 与稳态 HBM 漂移对比；
   - `mistral.rs`（`16C/64GB` 档位）：补跑 `openai/gpt-oss-20b` **`600s` 并发长稳压测**（红线：`0` 报错、稳态 HBM 漂移 `<= 1.0%`）；若 `mistral.rs#2605` 已有进展或提交修复分支，复测 `Qwen3.5-4B` `imatrix` 校准目标 `< 1.5%`。
3. **保留差异化底线验证**：`velta` 单二进制 `< 5 MiB`、`libvelta_capi.so` `< 4 MiB`、910B4 关键基线无退化。

---

### Phase V3：HiDevLab 950PR 双代拉通（严控 `2~4` 卡时 / `100` 卡时额度）

**开工前先确认卡时预算，上机只跑提前编译好的脚本与二进制，跑完立刻停机。**

1. **Day-1 ABI 采集（约 `0.5` 卡时）**：
   - 运行 [tools/probe_950_abi.sh](../tools/probe_950_abi.sh)、[tools/probe_910b4_v0_vmm_l2.sh](../tools/probe_910b4_v0_vmm_l2.sh) 与 `velta-doctor v2 --probe-950 --dtype-matrix --compat-report --json`；
   - 产出 `docs/CANN_950_ABI.md`（核验 950PR 真实 `aclrtGetVersion`、SoC、VMM 粒度、`aclrtMemPool*` 是否可用、L2 复用行为、`FP8`/`MXFP4`/`FP32-GDN` 真实头文件 C 原型）。
2. **本机离线编码（`0` 卡时）**：
   - 严格按 `docs/CANN_950_ABI.md` 真实原型补齐 `ops/quant.rs` 与 `caps.rs`（原生 `FP8` `F8E4M3FN` 动态量化矩阵乘、原生 `MXFP4` `F4E2M1 + F8E8M0`、`FP32` GDN 状态），交叉编译 ARM64 产物。
3. **950PR 单次集中回归（约 `1.5~3` 卡时）**：
   - 同一份二进制免 `set_env.sh` 跑通 `velta-doctor v2`、`burn-cann`、`candle`（含 `Qwen3-4B`）与 `mistral.rs`（验证 `gpt-oss-20b` 原生 **`nz_active=true`** 与原生 MXFP4）；
   - 汇总 **910B4 vs 950PR 双代实测对照表**，立即停机释放额度。

---

### Phase V4：发布 `0.2.0`、公开兼容矩阵与上游 PR 收口（需用户确认）

1. 发布 `velta-cann 0.2.0` 与 `burn-cann 0.2.0` 至 crates.io（同步提醒用户吊销旧明文 Token 并用新环境变量发布）。
2. 新增 `docs/COMPATIBILITY.md`：按 `SoC × CANN 版本 × 架构 × 关键能力位 × 实测链接` 建表，附 1 行命令指引社区贡献 310P / 910B2 / 910C / CANN 8.x 的 `--compat-report` JSON。
3. 经用户审阅确认后，更新已开上游 PR：`huggingface/candle#4337` 升级至 `velta-cann 0.2.0`（删除冗余 `inflight` 代码、补 `wasm32` 绿灯与新性能数据），跟进 `tracel-ai/burn#7016` 与 `EricLBuehler/mistral.rs#2604/#2605/#2606`。

---

## 8. 下游 Agent 开工第一条指令参考

执行 Agent 接手时，按以下顺序启动：
1. 读取 `AGENTS.md`、本文件、[CANN_921_ABI.md](CANN_921_ABI.md) 第 10–11 节；
2. 核对 `git status` 干净，运行 `cargo test -p velta-cann` 确认基线全绿；
3. 按 `V1.1 → V1.2 → V1.3 → V1.4 → V1.5 → V1.6 → V1.7` 顺序推进，每完成一个单元跑通对应检查并记录真实退出码与指标；
4. 在 V1 全部完成并通过本机检查后，向用户汇报 V1 改动汇总、单测/Fake-CANN/`wasm32` 结果，再进入 V2（启动免费 910B4）。
