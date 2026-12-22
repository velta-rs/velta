# Velta — 路线 C 演进路线图与书面验收标准

> **战略总目标（路线 C）**：把 `crates/velta-cann` 建设为 Rust AI 生态的华为昇腾 CANN 公共基础库（独立发 Crates.io + 独立 `velta-doctor` CLI），按顺序接入 `huggingface/candle`、`EricLBuehler/mistral.rs`、`tracel-ai/burn`（外置 `burn-cann`）三大上游框架；同时将 `crates/velta-infer` 与 `crates/velta-capi` 收敛为“政企断网密态权重加载 + `< 4 MiB` 嵌入式 C-ABI `.so`”差异化交付组件。
> **当前基线（Phase 0 + Phase 1A/1B + Phase 2A/2B 910B4 实测通过）**：`clippy` `0` 警告、`167/167` 单测通过、`velta-infer` 全 Crate `#![forbid(unsafe_code)]`、`velta-cann` 含 `88` 个实测 ACLNN 算子（`88/88` 符号、`52/52` Tier-1 与 BF16 MM `cosine=0.999999` 在 `env -u` 清除全部 5 个昇腾路径/加载器变量下于 910B4 实测通过）、`Format::{Nchw, Ncl, Nd, FractalNz}`、`aclGetRecentErrMsg()`、ELF64 `DT_NEEDED` 与 `libruntime_common.so`/`libtsdclient.so` 等运行时插件预加载、独立 `velta-doctor`（`694.6 KiB` ARM64）与 [CANN_921_ABI.md](CANN_921_ABI.md)；`candle-core` `cann` 后端（`4.20 MiB` ARM64）在 910B4 实测 `63/63` 通过（含 Llama/BERT/Whisper 模块级校验与 0 字节显存漂移）。

---

## 1. 算力池分工与模块收敛边界

| 资源节点 | 规格与预算原则 | 路线 C 分工 |
| :--- | :--- | :--- |
| **本机开发主机** | Windows 原生 Rust + Zig 交叉编译（~6s 出 `aarch64` 产物） | 全部代码编写、Mock 单测、静态检查与文档校验，**0 卡时消耗** |
| **GitCode 910B4** | 32GB HBM（可用 `29.49 GiB`），日常 `4C/8GB` 250h/月，按需切 `16C/64GB` + 100G 盘 | **Phase 1–4 主力真机验证卡**：算子头文件核验、免 `set_env.sh` 寻库、三大框架真机精度与服务验证 |
| **HiDevLab 950PR** | 128GB HBM（~1.5 TB/s），约 100 卡时免费（关机即停） | 预留用于 `docs/CANN_950_ABI.md` 采集、原生 FP8/MXFP4 验证、`Qwen4`/百亿模型高并发复测 |

| 仓库模块 | 路线 C 长期定位 | 变更边界 |
| :--- | :--- | :--- |
| **`crates/velta-cann`** + `velta-doctor` | 对外独立开源主干（目标 Crates.io） | 持续补齐 Tier-1 通用张量算子、Tier-2 融合算子、免 `set_env.sh` 寻库、`AclGraph`/`FractalNZ`/硬件画像 |
| **`crates/velta-infer`** | 差异化参考引擎与政企交付二进制 | **不再追逐冷门新模型**；保留已验通 6 套模型，聚焦磁盘密文 + 仅内存解密（`ChaCha20-Poly1305`） |
| **`crates/velta-capi`** | 嵌入式 C99/C++ 动态库 | 保持 `< 4 MiB`（当前 `3.4 MiB`），全入口 `catch_unwind`，稳固现有跨语言嵌入契约 |

---

## 2. 路线 C 分阶段里程碑与书面真机验收标准（Phase 0–4）

```mermaid
flowchart LR
    P0["Phase 0\n锁契约与缺口表"] --> P1["Phase 1\nvelta-cann + doctor\n发 crates.io"]
    P1 --> P2["Phase 2\nhuggingface/candle\n原生 CANN 后端"]
    P2 --> P3["Phase 3\nmistral.rs\n融合与服务 PR"]
    P3 --> P4["Phase 4\nburn-cann\n外置推理与训练"]
```

### Phase 0：锁契约与上游真源核对（**已完成** · 0 卡时）
- **交付物**：
  1. [CANDLE_BACKEND_GAP.md](CANDLE_BACKEND_GAP.md)：逐行对照上游 `huggingface/candle`（`e3e84bdddd71`）与 `velta-cann` 现有 `38` 个算子，列出全部 `BackendDevice`（13）、`BackendStorage`（31）、`UnaryOp`（19）、`BinaryOp`（6）、`CmpOp`（6）、`ReduceOp`（5）、`DType`（14）映射与待 910B4 核验的候选符号。
  2. 更新 [SPEC.md](SPEC.md)、本文件与 [README.md](../README.md)，锁定路线 C 边界。
- **验收标准**：
  - [x] Phase 0 阶段不改 `crates/` 主代码，不开机消耗云机额度。
  - [x] 待补算子全部标注“待 910B4 核验头文件/符号”，零猜测未核验 C 函数原型。
  - [x] 文档零禁词、零本机绝对路径、零明文凭据。

### Phase 1：`velta-cann` 通用张量层补齐 + 免 `set_env.sh` 寻库 + `velta-doctor` 独立化（**910B4 全项实测通过，待发 Crates.io**）
- **核心任务**：
  1. **Phase 1A（已完成）**：补齐 `DType::{I16, U32, F64}`、`Scalar`、`LoadedLibraries`、免 `set_env.sh` 自动寻库、独立 `velta-doctor` 与 `tools/probe_910b4_tier1_abi.sh`。
  2. **Phase 1B（910B4 实测完成）**：已完成 `aclnnop/*.h` 与 `libopapi.so` 符号采集、补齐 `50` 个 Tier-1 算子（含 `aclnnMaxPool2dWithIndices`，总计 **`88/88`**）、`Format::{Nchw, Ncl}` 自动升格、`aclGetRecentErrMsg()` 详情透出与 ELF64 `DT_NEEDED` / `libruntime_common.so` / `libtsdclient.so` 等运行时插件预加载，结果已归档至 [CANN_921_ABI.md](CANN_921_ABI.md)。
- **书面真机验收结果（2026-12-22，Ascend 910B4 CANN 9.2.1）**：
  - [x] **离线构建**：`cargo clippy --workspace --all-targets -- -D warnings` `0` 警告；`cargo test --workspace` `167/167` 全绿；`cargo package -p velta-cann --list` 通过；除 `src/ffi/` 外全 crate `#![forbid(unsafe_code)]`。
  - [x] **精度对齐**：标准容器环境及免环境脚本下执行 `./velta-doctor --probe-950 --selftest-tier1 --json` 均退出码 `0`（`status=PASS`），`88/88` 符号齐全、BF16 MM `cosine=0.999999`（`max_abs_err=0.000488`，`elapsed_ms=863.431`）、`tier1_selftest` **`52/52` PASS**（含 6 个空间算子与 `max_pool2d_with_indices` 精确 `I32` 索引 `[5, 7, 13, 15]`，实测确认 `aclnnGelu` 为 `tanh` 近似模式）。
  - [x] **免环境脚本实测（910B4 实测通过）**：补加 `libruntime_common.so` 与 `libtsdclient.so` 预加载后，在 `env -u LD_LIBRARY_PATH -u ASCEND_HOME_PATH -u ASCEND_OPP_PATH -u ASCEND_AICPU_PATH -u ASCEND_TOOLKIT_HOME` 下执行 `./velta-doctor --probe-950 --selftest-tier1 --json` 退出码 `0`（`status=PASS`，自动定位 `/usr/local/Ascend/ascend-toolkit/latest`，`88/88` 符号，`52/52` Tier-1 通过）。
  - [ ] **发布 Crates.io**：离线打包清单已通过，待用户确认时机后执行 `cargo publish`。

### Phase 2：`huggingface/candle` 原生 Ascend/CANN 后端（**910B4 后端自检与 3 类模块验证 `63/63` 通过；待准备 `[patch.crates-io]` 与上游 PR**）
- **核心任务**：
  1. 在 `huggingface/candle` fork（`feat/cann-backend`，基线 `e3e84bdddd7166561f862054a54a82fa49bde1b8`）的 `candle-core` 新增可选 `cann` 特性（依赖 `velta-cann`，零编译期 SDK 依赖）与极薄 `cann_backend`（`CannDevice` / `CannStorage` / `dummy_cann_backend` + `Mutex<WorkspaceArena>`）。
  2. 同步提供 `[patch.crates-io]` 使用样例，便于社区在 PR 合并前直接使用。
  3. 向上游提交结构精简的 PR。
- **书面真机验收结果与剩余项（910B4，4C/8GB）**：
  - [x] **默认特性零回归与无 SDK 编译**：未启用 `cann` 时 `cargo test -p candle-core --lib`（`24/24`）通过；Windows 启用 `--features cann --all-targets` `cargo check` `0` 错误 `0` 警告；`cargo zigbuild` 交叉编译 `cann_verify` ARM64 产物 `4,406,760` 字节（`4.20 MiB`）。
  - [x] **算子与三类代表模型模块校验（`cann_verify` `63/63` PASS）**：首轮实测 `62/63`，唯一差异为 `unary_round`（`aclnnRound` 采用银行家舍入，与 Candle CPU/CUDA 远离零半值舍入语义不同）；改为 `sign(x) * floor(abs(x) + 0.5)` 组合后，二轮在 Ascend 910B4 退出码 `0`、**`63/63` PASS**（`failed=[]`），涵盖全部一元/二元/比较/归约/索引/卷积/池化/上采样/矩阵乘/RNG 以及 Llama（logits 与贪心 token）、BERT Embedding、Whisper 双 `conv1d` 编码器三类代表模型模块校验。
  - [x] **资源红线**：连续 10 轮 HBM 泄漏检查 `free_before=31136083968 free_after=31136083968 drift_pct=0.0000`（`0` 字节漂移）。
  - [ ] **完整端到端权重与上游提交**：三类真实预训练权重端到端对比（含 Whisper 真实短音频转录）、`[patch.crates-io]` 使用样例与上游 PR 待后续推进。

### Phase 3：`EricLBuehler/mistral.rs` Ascend/CANN 集成
- **核心任务**：
  1. 复用 Phase 2 的 `candle` CANN 后端作为基础执行层。
  2. 通过 `CustomOp` / 后端扩展挂接 `velta-cann` Tier-2 融合算子：原生 W4A16（`WeightQuantBatchMatmulV3/Nz`）、稀疏 MoE（`MoeGatingTopKSoftmaxV2` + `GroupedMatmulV4` + `SwiGlu`）、Paged FlashAttention（`PromptFlashAttentionV3` + `IncreFlashAttentionV4`）与 `AclGraph`。
  3. 验证单二进制 OpenAI 兼容服务并向上游提 PR。
- **书面真机验收标准（910B4）**：
  - **服务功能**：单二进制启动 OpenAI `/v1/chat/completions`（含流式 SSE），实测稠密量化模型与至少 1 个 MoE 模型完成连续请求且 `0` 报错。
  - **精度对照**：`temperature=0` 下输出相对同模型参考实现（`velta-infer` 或 CPU/PyTorch）核心测试集无退化，W4A16 相对 BF16 困惑度增幅 `< 1.5%`。
  - **性能与长稳**：开启 `AclGraph` / `FractalNZ` 相比未开启路径具备可复现吞吐提升（报告 TTFT、TPOT、tok/s 与 HBM 峰值）；10 分钟并发压测 `0` Panic / `0` 显存持续上涨。

### Phase 4：`tracel-ai/burn` 独立外置后端 `burn-cann`
- **核心任务**：
  1. 独立创建外置 crate `burn-cann`（零 Fork 上游 `burn`，依赖 `velta-cann` 与对应 `burn-tensor` 版本），实现 `Backend` 与必要 `TensorOps`（推理路径优先，结合 `burn-autodiff` 跑通反向训练）。
  2. 达标后直接发布 `burn-cann` 至 Crates.io。
- **书面真机验收标准（910B4）**：
  - **前向推理**：基于 `burn-cann` 跑通标准 MLP / Transformer（或 CNN）前向推理，输出相对 `burn-ndarray` 余弦 `>= 0.9995`。
  - **Autodiff 反向训练**：配合 `burn-autodiff` 完成端到端小模型训练（如多步 SGD/Adam），损失函数单调下降，关键梯度相对 `burn-ndarray`（`F32`）余弦 `>= 0.999`（或最大绝对误差符合 `F32` 容差）。
  - **发布达标**：`cargo package` 与示例运行记录完整归档，零编译期 Ascend SDK 依赖。

---

## 3. 已完成历史基线归档（Stage A–F 在 910B4 实测 · 不返工）

前期单卡极限验证成果已完整留存，直接作为 `velta-cann` Tier-2 算子质量与 `velta-infer`/`velta-capi` 差异化交付能力的基线：

| 基线维度 | 实测结论（GitCode 910B4 · CANN 9.2.1） | 详报入口 |
| :--- | :--- | :--- |
| **硬件峰值标定** | HBM `650.02 GB/s` · BF16 `240.83 TFLOPS` · W4A16 Decode `287.81 GB/s` · `AclGraph` `8.54 us/graph` | [BENCHMARK_910B4.md](BENCHMARK_910B4.md) |
| **多模型主干** | 6 套跨家族架构（`Qwen3`、`Qwen3.5`、`Qwen3-MoE`、`Qwen4-MoE`、`Nemotron-H`、`Llama`），含 `Qwen3-32B-AWQ`（`129/129` Graph）、`Qwen3-30B-A3B` 异步卸载（`+6.5%`）、`Qwen3.5-0.8B` `64K` 上下文 | [BENCHMARK_910B4.md](BENCHMARK_910B4.md) |
| **旗舰 `Qwen4-35B-A3B` T1–T5** | 45.72 GB W4A16-FP8PLE 全量验收（20/21 PASS，T1.3 PARTIAL）：GSM8K `96.0%`、MMLU-Pro `67.0%`、BFCL `100.0%`、4K–64K NIAH `12/12`、OCRBench `86.7%`、600s 混沌 `0` 错误；`dbd7297` 融合优化后 Decode `17.03 tok/s`、16 路并发 `25.97 tok/s` | [BENCHMARK_QWEN4_910B4.md](BENCHMARK_QWEN4_910B4.md) / [ACCEPTANCE_QWEN4.md](ACCEPTANCE_QWEN4.md) |
| **政企加密与 C-ABI** | `ChaCha20-Poly1305` 全量磁盘密文流式内存解密实测通过；`libvelta_capi.so` `3.4 MiB` 真机 `ctypes` 并发与取消实测通过 | [BENCHMARK_QWEN4_910B4.md](BENCHMARK_QWEN4_910B4.md) |

---

## 4. HiDevLab 950PR 预算与待卡项（非 Phase 0–4 阻塞）

100 卡时免费额度坚持“本机编码、910B4 优先验证、950PR 跑完即关机”原则：
- **Phase 0–4 首轮验证**：全部在 GitCode 免费 910B4 完成，**`0` 消耗 950PR 卡时**。
- **950PR 到卡专项**：执行 `tools/probe_950_abi.sh` 产出 `docs/CANN_950_ABI.md`、接入原生 FP8/MXFP4/FP32-GDN 算子、复验 `velta-cann` 在 Ascend 950 上的兼容性与 `Qwen4` 高并发长文极限（沿用 T1–T5 公共评测标准）。

---

## 5. 物理边界（明确不做）

1. **多卡分布式并行（TP / EP / HCCL）**：无免费多卡互联环境，仅保留抽象扩展口，不写无真机验证的分布式代码。
2. **冷门新模型逐个追新（`velta-infer`）**：新模型适配统一引导至上游 `candle` / `mistral.rs` / `burn-cann` 生态。
3. **GGUF `Q4_K_M` 昇腾片上定制反量化核**：维持规整按组 INT4/FP4 直通硬件策略。
