# Velta — 路线 C 演进路线图与书面验收标准

> **战略总目标（路线 C）**：把 `crates/velta-cann` 建设为 Rust AI 生态的华为昇腾 CANN 公共基础库（独立发 Crates.io + 独立 `velta-doctor` CLI），按顺序接入 `huggingface/candle`、`EricLBuehler/mistral.rs`、`tracel-ai/burn`（外置 `burn-cann`）三大上游框架；同时将 `crates/velta-infer` 与 `crates/velta-capi` 收敛为“政企断网密态权重加载 + `< 4 MiB` 嵌入式 C-ABI `.so`”差异化交付组件。
> **当前基线（2026-12-23，Ascend 910B4 · CANN 9.2.1）**：`velta` 根工作区 `clippy` `0` 警告、`167/167` 单测通过、`velta-infer` 全 Crate `#![forbid(unsafe_code)]`、`velta-cann` 含 `88` 个实测 ACLNN 算子（`88/88` 符号、`52/52` Tier-1 与 BF16 MM `cosine=0.999999` 在清除全部 5 个昇腾路径/加载器变量下于 910B4 实测通过，并已补齐整数 `alpha` 标量适配）、`Format::{Nchw, Ncl, Nd, FractalNz}`、`aclGetRecentErrMsg()`、ELF64 `DT_NEEDED` 与 `libruntime_common.so`/`libtsdclient.so` 运行时插件预加载、独立 `velta-doctor`（`694.6 KiB` ARM64）与 [CANN_921_ABI.md](CANN_921_ABI.md)。上游接入进度：Phase 2 `candle-core` `cann` 后端（提交 `78cdb82`）免 `set_env.sh` `cann_verify` **`67/67` PASS**（含多数据类型矩阵）、四组真实权重（含 `Qwen/Qwen3-4B-Instruct-2507`）与稳态 HBM 全项 **`PASS`**（补丁包 `206,564` 字节）；Phase 3 `mistral.rs`（提交 `a449e36`）内核与合成路由 **`13/13` PASS**、`mistralrs-cli` ARM64 冒烟通过、真实 `Qwen/Qwen3.5-4B` 多方案 HTTP/SSE 通过（最佳 `Q4K` R1 `+2.28%`，待达标 `< 1.5%`）、`openai/gpt-oss-20b`（`1,536` 专家）确定性与 `120s` 并发压测 **`28/28` PASS**（`0.000194%` HBM 漂移；`600s` 待补）；Phase 4 `crates/burn-cann` 已完成 `< 500` 行拆分并在标准与免 `set_env.sh` 环境下双跑 **`11/11` PASS**（退出码 `0`，`10/10` 单测通过，CNN/MLP/Transformer/20 步 SGD·Adam/`0` HBM 漂移）。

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

### Phase 1：`velta-cann` 通用张量层补齐 + 免 `set_env.sh` 寻库 + `velta-doctor` 独立化（**910B4 全项实测通过，已发布 [crates.io `velta-cann 0.1.0`](https://crates.io/crates/velta-cann)**）
- **核心任务**：
  1. **Phase 1A（已完成）**：补齐 `DType::{I16, U32, F64}`、`Scalar`、`LoadedLibraries`、免 `set_env.sh` 自动寻库、独立 `velta-doctor` 与 `tools/probe_910b4_tier1_abi.sh`。
  2. **Phase 1B（910B4 实测完成）**：已完成 `aclnnop/*.h` 与 `libopapi.so` 符号采集、补齐 `50` 个 Tier-1 算子（含 `aclnnMaxPool2dWithIndices`，总计 **`88/88`**）、`Format::{Nchw, Ncl}` 自动升格、`aclGetRecentErrMsg()` 详情透出与 ELF64 `DT_NEEDED` / `libruntime_common.so` / `libtsdclient.so` 等运行时插件预加载，结果已归档至 [CANN_921_ABI.md](CANN_921_ABI.md)。
- **书面真机验收结果（2026-12-22，Ascend 910B4 CANN 9.2.1）**：
  - [x] **离线构建**：`cargo clippy --workspace --all-targets -- -D warnings` `0` 警告；`cargo test --workspace` `167/167` 全绿；`cargo package -p velta-cann --list` 通过；除 `src/ffi/` 外全 crate `#![forbid(unsafe_code)]`。
  - [x] **精度对齐**：标准容器环境及免环境脚本下执行 `./velta-doctor --probe-950 --selftest-tier1 --json` 均退出码 `0`（`status=PASS`），`88/88` 符号齐全、BF16 MM `cosine=0.999999`（`max_abs_err=0.000488`，`elapsed_ms=863.431`）、`tier1_selftest` **`52/52` PASS**（含 6 个空间算子与 `max_pool2d_with_indices` 精确 `I32` 索引 `[5, 7, 13, 15]`，实测确认 `aclnnGelu` 为 `tanh` 近似模式）。
  - [x] **免环境脚本实测（910B4 实测通过）**：补加 `libruntime_common.so` 与 `libtsdclient.so` 预加载后，在 `env -u LD_LIBRARY_PATH -u ASCEND_HOME_PATH -u ASCEND_OPP_PATH -u ASCEND_AICPU_PATH -u ASCEND_TOOLKIT_HOME` 下执行 `./velta-doctor --probe-950 --selftest-tier1 --json` 退出码 `0`（`status=PASS`，自动定位 `/usr/local/Ascend/ascend-toolkit/latest`，`88/88` 符号，`52/52` Tier-1 通过）。
  - [x] **发布 Crates.io**：已于 `2026-12-23` 发布 [`velta-cann v0.1.0`](https://crates.io/crates/velta-cann)（`18` 文件，`82.4 KiB` 压缩包，接口返回 `HTTP 200` / `max_version=0.1.0`）。

### Phase 2：`huggingface/candle` 原生 Ascend/CANN 后端（**910B4 全项实测通过：`67/67` 多类型矩阵 + 四组真实权重 PASS；待切换依赖版本与提上游 PR**）
- **核心任务**：
  1. 在 `huggingface/candle` fork（`feat/cann-backend`，基线 `e3e84bdddd7166561f862054a54a82fa49bde1b8`，最新本地提交 `78cdb823f69c9cb1370d1330689c8b2362e35b48`，未推送）的 `candle-core` 新增可选 `cann` 特性（依赖 `velta-cann`，零编译期 SDK 依赖）与极薄 `cann_backend`（`CannDevice` / `CannStorage` / `dummy_cann_backend` + `Mutex<WorkspaceArena>` + `inflight` 延迟释放队列 + `bind_thread` TLS 快速路径 + `U32 -> I64` 无损升宽），并补充 `ArgSort::cann_fwd`、`candle-nn` 分发与 `candle_real_verify` 示例。
  2. 同步提供 `[patch.crates-io]` 使用样例与 `git format-patch` 补丁包，便于社区在 PR 合并前直接使用。
  3. 向上游提交结构精简的 PR。
- **书面真机验收结果与剩余项（910B4，4C/8GB 及 16C/64GB）**：
  - [x] **默认特性零回归与无 SDK 编译**：未启用 `cann` 时 `cargo test -p candle-core --lib`（`24/24`）通过；Windows 启用 `--features cann --all-targets` `cargo check` `0` 错误 `0` 警告；`cargo zigbuild` 交叉编译 `cann_verify` ARM64 产物 `4,406,760` 字节（`4.20 MiB`）。
  - [x] **算子与三类代表模型模块校验（`cann_verify` `63/63` PASS）**：首轮实测 `62/63`，唯一差异为 `unary_round`（`aclnnRound` 采用银行家舍入，与 Candle CPU/CUDA 远离零半值舍入语义不同）；改为 `sign(x) * floor(abs(x) + 0.5)` 组合后，二轮在 Ascend 910B4 退出码 `0`、**`63/63` PASS**（`failed=[]`），涵盖全部一元/二元/比较/归约/索引/卷积/池化/上采样/矩阵乘/RNG 以及 Llama（logits 与贪心 token）、BERT Embedding、Whisper 双 `conv1d` 编码器三类代表模型模块校验。
  - [x] **三大真实权重与稳态 HBM 全项通过（2026-12-23，提交 `7fab673`，退出码 `0`，`4/4` PASS）**：补齐 `inflight` 延迟释放（`256` 块 / `512 MiB`）、`bind_thread`、`ArgSort::cann_fwd`、`copy2d` 改写与 Whisper 全序列解码后，在 910B4 实测全绿：`Qwen/Qwen3-0.6B`（`logits_cosine=0.9999999999975063`，`top1_match=true`，8-token 解码 `" Paris. The capital of Italy is Rome"`）、`Qwen/Qwen3-Embedding-0.6B`（`min_cosine=0.9999999999943101`，`max_abs_err=3.77e-7`）、`openai/whisper-large-v3-turbo`（`encoder_cosine=0.9999998412130338`，`26/26` 全文一致 `"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."`，编码器 `18.3s` → `0.5s`，解码 `9.2s` → `0.5s`）、稳态 HBM 漂移 **`0.2312%`**（`<= 1.0%`，`inflight_count=0`，`workspace_bytes=253.25 MiB`）。详报见 [ACCEPTANCE_ROUTE_C_MODELS.md](ACCEPTANCE_ROUTE_C_MODELS.md)。
  - [x] **稳态 HBM 核验（`cann_verify`）**：连续 10 轮 HBM 泄漏检查 `free_before=31136083968 free_after=31136083968 drift_pct=0.0000`（`0` 字节漂移）。
  - [x] **`[patch.crates-io]` 使用说明与补丁包导出**：已编写 [CANDLE_CANN_USAGE.md](CANDLE_CANN_USAGE.md)，并通过 `git format-patch --stdout e3e84bd..HEAD` 导出本地补丁包（`206,564` 字节，`git apply --reverse --check` 退出码 `0`；位于本地未入仓工作目录）。
  - [x] **多数据类型矩阵与 `Qwen/Qwen3-4B-Instruct-2507` 实测通过（2026-12-23，提交 `78cdb82`）**：修复 `velta-cann` 整数 `alpha` 标量（`create_alpha_scalar`）与 `candle` `U32 -> I64` 升宽后，免 `set_env.sh` `cann_verify` 达成 **`67/67` PASS**（`BF16`/`F16`/`F64`/`I16`/`I64`/`U32`/`U8`，`drift_pct=0.0000`）；`Qwen/Qwen3-4B-Instruct-2507`（`8.04 GB`，3 分片）`F32` `cosine=0.9999999999985543`、`BF16` `cosine=0.9999860830047341`（双模式 Top-1 匹配且 8-token 输出 `" Paris. The capital of Germany is Berlin"`），第 2 轮预热稳态 HBM 漂移 **`0.0015%`**（`<= 1.0%`）。
  - [ ] **上游提交**：`velta-cann v0.1.0` 已上线 crates.io；待将 `candle-core/Cargo.toml` 中相对路径改为正式版本号并向 `huggingface/candle` 提交上游 PR。

### Phase 3：`EricLBuehler/mistral.rs` Ascend/CANN 集成（**910B4 内核 `13/13` PASS + `gpt-oss-20b` `120s` 并发 `28/28` PASS；`Qwen3.5-4B` 最佳 `+2.28%` 待达标 `< 1.5%`**）
- **核心任务**：
  1. 复用 Phase 2 的 `candle` CANN 后端作为基础执行层（上游基线 `3de766de0d2742f8362eef532d76f2be354bf9aa`，`v0.10.0`；本地分支 `feat/cann-backend`，提交 **`a449e36`**，含前序 `0abc539`），设计契约见 [MISTRALRS_CANN_DESIGN.md](MISTRALRS_CANN_DESIGN.md)。
  2. 通过 `CustomOp` / 后端扩展挂接 `velta-cann` Tier-2 融合算子：原生 W4A16/W8A16（`WeightQuantBatchMatmulV3/Nz`，910B4 因 CANN `9.2.1` `EZ9903` 自动回退至 ND `V3`；已修复 `biasOptional` `DT_FLOAT`）、GPTQ/AWQ 与 GPT-OSS MXFP4→I4 专家转换、稀疏 MoE（`MoeGatingTopKSoftmaxV2` + `GroupedMatmulV4` + `SwiGlu`）、Paged FlashAttention（`PromptFlashAttentionV3` + `IncreFlashAttentionV4`）与 `AclGraph`。
  3. 验证单二进制 OpenAI 兼容服务并向上游提 PR。
- **书面真机验收结果与剩余项（2026-12-22 ~ 2026-12-23，Ascend 910B4 · `CANN 9.2.1`）**：
  - [x] **上游契约核对与设计定稿**：完成 [MISTRALRS_CANN_DESIGN.md](MISTRALRS_CANN_DESIGN.md)（确认 `mistral.rs` 直引 crates.io `candle-core = "0.11.1"` 无自定义 Fork）。
  - [x] **精简特性 ARM64 交叉编译与 CLI 冒烟**：`mistralrs_cann_verify` ARM64 产物 `8,608,784` 字节；`mistralrs-cli` ARM64 二进制 `83,409,888` 字节（910B4 `./mistralrs --version` 返回 `mistralrs 0.10.0`，退出码 `0`）；`mistralrs-quant` `cann::` 单测 `5/5` 通过。
  - [x] **内核、图捕获与合成 SSE 路由实测（二轮 `status="PASS"`、`13/13`、退出码 `0`）**：
    - 首轮实测 `12/13`（`w8a16_nz` 在 910B4 返回 `361001 EZ9903: aclnn nz support for Ascend910B is not implemented`）。
    - 在 `CannW8a16NzLinear` 中针对 `SocFamily::Ascend910B` 回退至 ND `WeightQuantBatchMatmulV3`（或 `V2`）并在 JSON 中显式输出 `nz_active=false` 后，二轮 **`13/13` PASS**（`failed=[]`）：`w8a16_nz`（`op="WeightQuantBatchMatmulV3(ND_fallback_on_910B)"`，`nz_active=false`，`cosine=0.999999`，`max_abs_err=0.006673`），`acl_graph_speedup=3.583`（首轮 `3.707`），10 轮 HBM `free_before=31026556928`、`free_after=31026556928`、`total_bytes=31662800896`、`drop_bytes=0`、`drift_pct=0.0`。
    - 其余子项全绿：W4A16 V3 per-channel `0.999998` / per-group `0.999997`、`SwiGlu` `0.999999`、`MoeGatingTopKSoftmaxV2` `1.49e-8`、`GroupedMatmulV4+SwiGlu` `0.999989`、`PromptFlashAttentionV3` `0.999999`、`IncreFlashAttentionV4` 与 paged `BSH` `0.999998`、Candle CustomOps `0.999992`、OpenAI `POST /v1/chat/completions` 合成 SSE 路由（`3` 分片 + `[DONE]`）。
  - [x] **真实 `Qwen/Qwen3.5-4B` OpenAI HTTP/SSE 多方案实测（`0abc539` → `a449e36`，`16C/64GB`）**：BF16（`10,988.3 MiB`，`PPL=10.4136`）及 5 组量化方案全部 `3/3` HTTP `200`（`Q4_0` RTN `248` 层 `+4.07%`；保护 `in_proj_{a,b}` `200` 层 `+3.74%`；`Vishva007` AutoRound-GPTQ `G=32` `248` 层 `+2.99%`；`Q4K` R1 `94 I4 G=128 + 154 I8` **`+2.28%`** 最佳；`Q4K` v2 `62 I4 G=32 + 186 I8` `+3.27%`）。详报见 [ACCEPTANCE_ROUTE_C_MODELS.md](ACCEPTANCE_ROUTE_C_MODELS.md)。
  - [x] **真实稀疏 MoE `openai/gpt-oss-20b` 确定性与 `120s` 并发压测（`a449e36`，`status="PASS"`，退出码 `0`）**：修复 `biasOptional` `DT_FLOAT` 后加载 **`1,536`** 个 MXFP4→I4 专家（`49.25s`，`15,419.8 MiB`）；3 题 × 2 次 `temperature=0` 确定性全一致（`"Paris."`、`"1, 2, 3, 4, 5"`、Rust 内存安全首句）；2 路并发 HTTP/SSE `126.42s` 完成 **`28/28`** 请求、`0` 报错、`918` token（`7.26 tok/s`，`avg_ttft_ms=1181.90`，`avg_tpot_ms=279.59`），稳态 HBM 漂移 **`61,440` B（`0.000194%`）**；并记录上游 `v0.10.0` `HARMONY_ALTERNATE_EOS` 须传 `reasoning_max_tokens`。
  - [ ] **W4A16 困惑度红线（`< 1.5%`）**：当前最佳 `Q4K` R1 困惑度 `10.6509`（相对 BF16 **`+2.28%`**），未达 `< 1.5%`；上游 `MultimodalCalibrationDrive` 暂缺混合线性注意力 `HybridRecurrentMetadata` 传入，待校准驱动补齐后复测。
  - [ ] **`gpt-oss-20b` `600s` 长稳压测**：因 GitCode 会话到期仅剩 `00:00:24`，本轮仅完成 `120s` 压测，`600s` 待新会话补齐。
  - [ ] **NZ 原生算子真机复测（950PR 待卡）**：910B4 CANN `9.2.1` 未实现 `aclnnWeightQuantBatchMatmulNz`（`361001 EZ9903`），需在支持 NZ 的硬件（如 950PR）上复测原生 `nz_active=true` 路径。
  - [ ] **上游 PR 与其余可选组件**：`swagger-ui`、`mistralrs-pyo3` 未交叉编译；向 `EricLBuehler/mistral.rs` 提交上游 PR 尚未执行。

### Phase 4：`tracel-ai/burn` 独立外置后端 `burn-cann`（**910B4 标准与免环境双跑 `11/11` PASS · 退出码 `0`；已发布 [crates.io `burn-cann 0.1.0`](https://crates.io/crates/burn-cann)**）
- **核心任务**：
  1. 独立创建外置 crate `crates/burn-cann`（零 Fork 上游 `burn`，锁定 `burn-* = "=0.22.1"`，依赖 `velta-cann`，独立 `[workspace]` 并在根 `Cargo.toml` 加入 `exclude`），设计契约见 [BURN_CANN_DESIGN.md](BURN_CANN_DESIGN.md)。
  2. 达标后协同 `velta-cann` 发布 `burn-cann` 至 Crates.io。
- **书面真机验收结果与剩余项（2026-12-23，Ascend 910B4 · `CANN 9.2.1`）**：
  - [x] **零 Fork 契约与独立 crate**：完成 [BURN_CANN_DESIGN.md](BURN_CANN_DESIGN.md) 与 `crates/burn-cann`（全库 `#![forbid(unsafe_code)]`，零编译期 Ascend SDK 依赖），`src/` 与 `examples/` 下全部 `.rs` 文件均 `< 500` 行（最长 `src/tensor.rs` `497` 行）。
  - [x] **离线检查与 ARM64 交叉编译**：`cargo clippy --all-targets -- -D warnings` `0` 警告、`cargo test` **`10/10`** 通过、`RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` `0` 警告、`cargo package --list --allow-dirty` 退出码 `0`；ARM64 产物 `5,647,920` 字节（远端 `sha256sum` 校验通过：`eaa0ef9bd3f85accc7ced3d4492b117fe9b9e5194237fbc39e7f8c184247f3be`）。
  - [x] **扩展验收全绿（标准与免 `set_env.sh` 双跑 `11/11` PASS，退出码 `0`）**：清除 5 个昇腾路径/加载器变量后同样自动寻库通过（`status="pass"`、`failed=[]`、零 stderr）；基础算子及广播矩阵乘全通过。
  - [x] **前向推理精度（MLP / CNN / Transformer 实测通过）**：`forward_mlp_cosine=0.9999999999999911`、`forward_cnn_cosine=0.9999999999999873`、`forward_transformer_cosine=0.9999999999999973`（均 `>= 0.9995`）。
  - [x] **Autodiff 20 步 SGD / Adam 与显存漂移（实测通过）**：SGD `grad_cosine=0.9999999999999932`、`monotonic=true`、`final_loss_diff=0.0`（`0.144388` → `0.107478`）；Adam（`lr=0.01`）`grad_cosine=0.9999999999999957`、`decreasing=true`、`max_loss_diff=7.45e-9`、`final_param_cosine=0.9999999999999877`（`0.109044` → `0.025135`）；标准与免环境 10 轮 HBM 均为 **`drift_bytes=0`（`drift_pct=0.0`）**。
  - [x] **发布 Crates.io**：已于 `2026-12-23` 依赖已发布的 `velta-cann v0.1.0` 发布 [`burn-cann v0.1.0`](https://crates.io/crates/burn-cann)（`24` 文件，`77.4 KiB` 压缩包，接口返回 `HTTP 200` / `max_version=0.1.0`）。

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
