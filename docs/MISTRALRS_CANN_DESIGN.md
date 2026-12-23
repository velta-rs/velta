# `mistral.rs` 接入 Ascend CANN (`velta-cann`) 契约与最小改动设计

> **状态**：本文保留 Stage 1 契约与设计基线；最新 910B4 实测结果（本地分支 `feat/cann-backend`，提交 **`a449e36`**，含前序 `0abc539`：内核与合成 SSE 路由 **`13/13` PASS**、`mistralrs-cli` ARM64 `83.4 MB` `--version` → `mistralrs 0.10.0`、真实 `Qwen/Qwen3.5-4B` 多方案 HTTP/SSE 通过且最佳 `Q4K` R1 困惑度 `+2.28%` 待达标 `< 1.5%`、`openai/gpt-oss-20b` `1,536` 专家确定性与 `120s` 并发压测 `28/28` PASS / `0.000194%` HBM 漂移，`600s` 长稳压测与 950PR NZ 待补）统一记录于 [ROADMAP.md](ROADMAP.md) 与 [ACCEPTANCE_ROUTE_C_MODELS.md](ACCEPTANCE_ROUTE_C_MODELS.md)。  
> **核验基线（一手源码）**：
> - 上游 `EricLBuehler/mistral.rs`：`3de766de0d2742f8362eef532d76f2be354bf9aa`（`v0.10.0`，`2026-12-03`，`feat(models): Support Inkling 2 mini (#2582)`）
> - 本地 `candle` 基线：`scratch/candle`（分支 `feat/cann-backend`，基线 `e3e84bdddd7166561f862054a54a82fa49bde1b8`，版本 `0.11.1`）
> - 运行时库：`crates/velta-cann`（零额外运行时依赖，除内部 `src/ffi/` 外全模块 `#![forbid(unsafe_code)]`，Ascend 910B4 CANN 9.2.1 实测 `88/88` 符号通过，详见 [CANN_921_ABI.md](CANN_921_ABI.md)）

---

## 1. 上游仓库结构与 `candle` 依赖核对

### 1.1 工作区布局（`15` 个成员，`899` 个 `.rs` 文件 / 约 `533,031` 行）

上游已无独立的 `mistralrs-server` crate，HTTP 服务拆分为 `mistralrs-server-core` 与 `mistralrs-cli`：

| Crate | 职责 | 关键依赖 / 特性 |
| :--- | :--- | :--- |
| `mistralrs-core` | 引擎调度、`Pipeline`、模型实现、`DeviceMapper`、`MoEExperts`、`PagedAttention`、`cuda_graph` | `candle-core`、`candle-nn`、`mistralrs-quant`、可选 `mistralrs-paged-attn` |
| `mistralrs-quant` | `QuantMethod`、`IsqType`/`IsqBits`、GPTQ/AWQ、GGUF、FP8、MXFP4、MoE 算子与 `FusedGlu` | `candle-core`、`candle-nn` |
| `mistralrs-paged-attn` | 分页 KV 缓存写入与注意力内核（当前仅含 `cuda/`、`metal/`） | `candle-core` |
| `mistralrs-server-core` | Axum 路由与 OpenAI SSE（`/v1/chat/completions` 等） | `mistralrs-core`、`axum`、`utoipa`（默认开 `swagger-ui`） |
| `mistralrs-cli` | 统一命令行与服务入口 `mistralrs`（`src/commands/{serve,quant,tune}.rs`） | `mistralrs-core`、`mistralrs-server-core`、`mistralrs` |
| `mistralrs` | Rust SDK、`best_device()`、构建器 API | `mistralrs-core`、`candle-core`、`candle-nn` |
| 其余 9 个成员 | `mistralrs-{vision,audio,mcp,macros,code-exec,sandbox,pyo3,flash-attn,metal-compile}` | `mistralrs-pyo3` 不在 `default-members` 内 |

- 工具链要求：`rust-version = "1.95"`（本机 `rustc 1.99.1` 满足）。

### 1.2 `candle` 依赖来源与 `e3e84bd` 兼容性差距

- **真实依赖源**：`mistral.rs` **未使用自定义 `candle` Fork**。根 `Cargo.toml:51-54` 与 `Cargo.lock:693-769` 均直接引用 crates.io 正式版 `0.11.1`：
  - `candle-core = "0.11.1"`
  - `candle-nn = "0.11.1"`
  - `candle-flash-attn-v3 = "0.11.1"`
  - `candle-metal-kernels = "0.11.1"`
  - 注：根 `Cargo.toml:55-62` 留有已注释的历史条目（`0.11.0`，`rev = "9515d410e3af803fd45efebfef8137f47d85a63d"`），当前构建不生效。
- **与 `scratch/candle`（`e3e84bd`）核对结果**：`scratch/candle/Cargo.toml:24` 版本号同为 **`0.11.1`**，版本完全对齐，可通过 `[patch.crates-io]` 覆写 `candle-core` 与 `candle-nn`。实际存在的 3 处差距如下：

| 差距项 | `mistral.rs` (`3de766d`) | `scratch/candle` (`e3e84bd` + `feat/cann-backend`) | 处理方案 |
| :--- | :--- | :--- | :--- |
| `candle-nn` 的 `cann` 特性 | `mistralrs-core`/`quant` 按 `cuda`/`metal` 模式同步透传至 `candle-nn/*` | `candle-nn/Cargo.toml:34-42` 尚未声明 `cann` 特性 | 在 `candle-nn/Cargo.toml` 增补 `cann = ["candle/cann"]`（1 行） |
| `CannDevice` 工作区访问权限 | `CustomOp` 的 `cann_fwd` 须取得 `&mut WorkspaceArena` 调用 `AclnnOps` | `candle-core/src/cann_backend/mod.rs:87` 的 `fn with_ws` 为私有方法 | 将其开放为 `pub fn with_workspace`，共享单一 HBM 工作区避免双倍峰值 |
| 传递依赖次版本差异 | `tokenizers = "0.21.4"`、`half = "2.7.1"`、`rand = "0.9.3"` | `tokenizers = "0.23.1"`、`half = "2.5.0"`、`rand = "0.9.0"` | `half`/`rand`/`float8`/`safetensors`/`thiserror` 均语义兼容；`candle-core/src` 未在公开 API 导出 `tokenizers`（仅文档注释提及），Cargo 可共存编译，但会增加一次重复依赖编译 |

> 另注：`candle-core/src/custom_op.rs` 在 `scratch/candle` 中已具备 `CustomOp1/2/3` 与 `InplaceOp1/2/3/N` 的 `cann_fwd` 默认方法，`device.rs` 已提供 `DeviceLocation::Cann { npu_id: usize }`、`Device::Cann(CannDevice)`、`Device::new_cann` 与 `Device::cann_if_available`。

---

## 2. `cann` 特性传播与全仓关键接入点

### 2.1 特性传播链

```text
mistralrs-cli/cann  ──► mistralrs-core/cann, mistralrs-server-core/cann
mistralrs/cann      ──► mistralrs-core/cann
mistralrs-server-core/cann ──► mistralrs-core/cann
mistralrs-core/cann ──► candle-core/cann, candle-nn/cann, mistralrs-quant/cann,
                        dep:mistralrs-paged-attn, mistralrs-paged-attn/cann
mistralrs-quant/cann ──► candle-core/cann, candle-nn/cann, dep:velta-cann
mistralrs-paged-attn/cann ──► candle-core/cann, dep:velta-cann
```

### 2.2 全仓改动面统计与精确位置

在 7 个核心源码目录（`core`/`quant`/`paged-attn`/`server-core`/`cli`/`sdk`/`vision`）静态检索结果如下：

- `Device::Cuda/Metal(`：224 处
- `DeviceLocation::`：68 处（分布在 **21 个文件**）
- `Storage::Cuda/Metal`：902 处（分布在 100 个文件；剔除 `cuda/`、`metal/`、`cutile/` 目录后仍有 58 个文件）
- `.is_cuda()`：240 处；`.is_metal()`：104 处

其中绝大多数 `Storage::Cuda/Metal` 位于 `#[cfg(feature = "cuda")]` / `#[cfg(feature = "metal")]` 专属算子内，无需改动；**必须处理的非条件编译穷举分支与核心入口**如下：

| 类别 | 文件与行号 | 说明 |
| :--- | :--- | :--- |
| 设备选择 | `mistralrs/src/model.rs:17-29` | `best_device(force_cpu)` 在 `#[cfg(feature = "cann")]` 分支调用 `Device::cann_if_available(0)`；`mistralrs-cli/src/commands/{serve,quant,tune}.rs` 复用该链路 |
| 显存查询（穷举 `Device`） | `mistralrs-core/src/utils/memory_usage.rs:194-243` | 新增 `Device::Cann(dev)` 调用 `dev.runtime().mem_info()` 返回 `DeviceMemory::Discrete { total, free }` |
| 设备映射（穷举 `DeviceLocation` / `Device`） | `mistralrs-core/src/device_map/mod.rs:276-298,338-391` | 补齐 `DeviceLocation::Cann { npu_id }` 与 `Device::Cann(_)` 分支（单卡返回当前卡，多卡按 `device_count()` 枚举） |
| 日志显示（穷举 `DeviceLocation`） | `mistralrs-core/src/utils/debug.rs:76-80` | `DeviceRepr` 输出 `format!("cann[{npu_id}]")` |
| 其余 `DeviceLocation::` 文件 | 共 17 个文件（`memory_budget.rs`、`resource_plan.rs`、`device_map/peer.rs`、`attention/backends/sinks.rs`、`flashinfer/mod.rs`、`paged_attention/{mask_cache,plan,layers/paged_attention}.rs`、`pipeline/inputs_processor.rs`、`pipeline/cuda_graph/metadata.rs`、`mistralrs-quant/src/{f8q8,unquantized,lora/dynamic/cuda}.rs`、`mistralrs/src/model_builder_trait.rs` 及若干测试文件） | 在 Step 3A 编译检查时逐个补全 `DeviceLocation::Cann` 分支 |
| PagedAttention 能力开关 | `mistralrs-core/src/utils/mod.rs:297-306` | `paged_attn_supported()` 在 Step 3C 完成 `cann` 模块后纳入 `feature = "cann"` |
| 量化并发保护 | `mistralrs-quant/src/lib.rs:490-510` | `QuantizeOntoGuard::acquire` 在 `cann` 下同步流并持锁，或按 `cuda` 策略加锁保护 |
| OpenAI SSE 服务 | `mistralrs-server-core/src/route_registry.rs:27-28,133`、`mistralrs_server_router_builder.rs:378`、`chat_completion.rs:1177-1346` | 路由 `POST /v1/chat/completions` 经 `chatcompletions` 调 `Sse::new(streamer)`，完全设备无关，可直接复用 |

---

## 3. Tier-2 `velta-cann` 算子映射契约

```mermaid
flowchart LR
    A["mistral.rs 模型与服务"] --> B["candle-core (cann)"]
    A --> C["CustomOp / QuantMethod"]
    C --> D["velta-cann AclnnOps"]
    B --> D
    D --> E["Ascend 910B4 CANN 9.2.1"]
```

下表每一项 `velta-cann` 方法均核对自 `crates/velta-cann/src/lib.rs`、`crates/velta-cann/src/aclnn.rs` 与 [CANN_921_ABI.md](CANN_921_ABI.md)（`88/88` 实测符号）：

| 上游模块与接口 | `velta-cann` 映射方法 / 类型 | 真实契约差异与注意事项 |
| :--- | :--- | :--- |
| W4A16 量化线性层（`mistralrs-quant/src/gptq/gptq_cpu.rs:83-159`、`QuantMethodConfig::GptqAwq`） | `weight_quant_batch_matmul_v3`（ND）、`weight_quant_batch_matmul_nz`（`Format::FractalNz`）、`calculate_matmul_weight_size_v2`、`trans_matmul_weight` | 上游 GPTQ `qweight` 为 `(k/pack, n)`、AWQ 为 `(k, n/pack)` 的 `I32` 打包加 `qzeros`/`scales`（`F16`）与 `g_idx`；`velta-cann` 要求 `I4` 紧致存储与 `antiquant_scale`/`antiquant_offset`，须在加载期一次性解包重排。`TransMatmulWeight` 仅支持 `BF16/F16/I8`，不支持 `I4/F32`。 |
| 稠密线性层（`mistralrs-quant/src/unquantized`） | `matmul_weight_nz` + `trans_matmul_weight` | 仅对常驻 `BF16/F16` 权重执行一次 NZ 预转换 |
| ISQ 量化路径（`mistralrs-quant/src/isq_type.rs:5-68`） | 无直接 GGUF `Q*K` 硬件核 | 维持仓库既定边界（不做 GGUF `Q4_K_M` 片上反量化核）；ISQ 面向昇腾优先挂接规整按组 `I4` / W4A16 路径 |
| MoE 路由（`mistralrs-core/src/ops/moe_router.rs:52` `moe_router_topk`） | `moe_gating_top_k_softmax_v2` | 仅加速 `Softmax` + `Score` + 无 `selection_bias` + 无 `logit_clip` 子集；`Sigmoid` 或带偏置路由沿用 `candle-core` `cann` 基础张量组合 |
| MoE 专家前向（`mistralrs-core/src/moe/experts/backends.rs` `MoEExperts`） | `grouped_matmul_v4` / `grouped_matmul_weight_nz` | **910B4 实测约束**：A16W4（`DType::I4`、`split_item=0`、`group_type=-1`）即使对称量化也须传非空全零 `BF16` `antiquant_offset`；单次 `aclTensorList` 上限 `128`（专家数超限时分段调用） |
| 融合激活（`mistralrs-quant/src/utils/ops.rs:2566,2969` `FusedGlu`/`FusedSplitGlu`） | `swi_glu` | 沿最后一维 `dim = -1` 执行 `silu(left) * right` |
| PagedAttention（`mistralrs-core/src/paged_attention/layers/paged_attention.rs:2843,2871` `write_cache`/`forward`） | Prefill：`prompt_flash_attention_v3`；Decode：`incre_flash_attention_v4` / `incre_flash_attention_v4_paged`；缓存写入：`inplace_copy` 或 `d2d_async` | `incre_flash_attention_v4_paged` 当前校验单序列 `block_table` 为连续 `I32` 形状 `[1, max_blocks_per_seq]`；上游多并发批处理需扩展块表批维适配，或先在 `batch=1` 下验证再放开并发 |
| 整图捕获（`mistralrs-core/src/pipeline/cuda_graph/mod.rs`、`lib.rs:420-422`） | `AclGraph::capture`、`execute_async`、`execute_sync` | 仅捕获固定地址与固定形状分桶的 Decode 阶段；捕获期间禁止触发 `aclrtMalloc`，与 `EngineInstance::drop` 生命周期对齐释放 |
| 归一化与 RoPE（`mistralrs-core/src/layers.rs:281` `RmsNorm`、`mistralrs-quant/src/rotary/mod.rs:54` `RotaryEmb`） | `rms_norm` / `add_rms_norm`、`rotary_pos_emb` | `rms_norm` 须传入 `F32` `[..., 1]` 的 `rstd_out`；`rotary_pos_emb` `mode=0`（half）/ `2`（interleave） |

> **说明**：`aclnnCausalConv1dFn` 与 `aclnnCausalConv1dUpdate` 在 910B4 CANN 9.2.1 无内核（返回 `561112/561002`），不可用于 `mistral.rs` 中的 `gdn`/`ssm` 卷积路径。

---

## 4. 910B4 资源可行性与分步最小改动方案

### 4.1 宿主资源账与编译风险（GitCode 910B4：`4C / 8GB RAM / 32GB HBM / 50GB 盘`）

- **原生编译不可行（高 OOM / 爆盘风险）**：`mistral.rs` 含 `899` 个 `.rs` 文件（约 `533k` 行），默认依赖树带 `utoipa-swagger-ui`（`vendored`）、`axum`、`tokio`、`symphonia`、`llguidance`、`image` 等重型 crate。在 `4C / 8GB RAM / 50GB` 盘容器上直接编译 `mistralrs-cli` 极易触发内存耗尽或写满磁盘，并消耗大量卡时。
- **推荐构建方式**：在本机 Windows 通过 `cargo zigbuild --target aarch64-unknown-linux-gnu --release` 交叉编译精简单二进制（关闭 `swagger-ui` 与 `code-execution`，按需开启 `ring` 规避部分 C 依赖构建问题），再同步产物至 910B4 运行验证（免 `set_env.sh` 寻库已在 `velta-cann` 实测通过）。
- **单卡 32GB HBM 预算**（实测可用约 `29.49 GiB`）：Phase 3 真实模型已锁定为 `Qwen/Qwen3.5-4B`（稠密量化）与稀疏 MoE（首选 `Qwen/Qwen4-35B-A3B` 预量化，备选 `google/gemma-4-26B-A4B-it` / `openai/gpt-oss-20b`），详见 [ACCEPTANCE_ROUTE_C_MODELS.md](ACCEPTANCE_ROUTE_C_MODELS.md)。免费 `4C/8GB + 50GB` 盘装不下完整 BF16 MoE，真实 MoE 压测须切档 `16C/64GB + 100G` 或采用预量化权重；`50GB` 磁盘不叠加存放多份大型权重。

### 4.2 三步最小改动实施顺序

1. **Step 3A — 最小编译与 SSE 跑通（不改分页注意力内核）**
   - 在 `candle-nn/Cargo.toml` 补 `cann = ["candle/cann"]`，在 `candle-core/src/cann_backend/mod.rs` 开放 `pub fn with_workspace`。
   - 在 `mistral.rs` 根 `Cargo.toml` 配置 `[patch.crates-io]` 指向 `candle` fork，添加 `cann` 特性链，补齐 `best_device`、`memory_usage.rs`、`device_map/mod.rs`、`utils/debug.rs` 与编译报出的 17 个 `DeviceLocation::` 分支。
   - **验收点**：`cargo zigbuild` 零错误产出 ARM64 单二进制；在 910B4 启动 `POST /v1/chat/completions`（含流式 SSE）跑通 1 个稠密小模型并对照参考输出。
2. **Step 3B — Tier-2 融合与 W4A16/MoE 直通**
   - 通过 `CustomOp` 的 `cann_fwd` 挂载 `rms_norm`、`rotary_pos_emb`、`swi_glu`、`weight_quant_batch_matmul_v3/nz`（含 GPTQ/AWQ 加载期 `I4` 重排）、`moe_gating_top_k_softmax_v2` 与 `grouped_matmul_v4`（含全零 `BF16` `antiquant_offset`）。
   - **验收点**：`temperature=0` 对照无退化，W4A16 相对 BF16 困惑度增幅 `< 1.5%`，至少 1 个 MoE 模型完成连续请求且 `0` 报错。
3. **Step 3C — PagedAttention 与 `AclGraph` 加速**
   - 新增 `mistralrs-paged-attn/src/cann/` 挂接 `prompt_flash_attention_v3` 与 `incre_flash_attention_v4_paged`（先验证单序列再扩展批维块表），打开 `paged_attn_supported()`。
   - 接入 `AclGraph` 分桶捕获并在 `EngineInstance::drop` 释放图资源。
   - **验收点**：开启 `AclGraph` / `FractalNz` 相比未开启路径具备可复现吞吐提升（记录 TTFT、TPOT、tok/s 与 HBM 峰值），10 分钟并发压测 `0` Panic、`0` 显存持续上涨。

### 4.3 已知风险与待实测项

- **交叉编译依赖风险**：`mistral.rs` 依赖 `llguidance`、`symphonia`、`openssl`/`aws-lc-rs`/`ring` 等 crate，`cargo zigbuild` 对 `ring` 与 `mistralrs-cli` 全量依赖链的兼容性尚未实测；若某非核心组件阻塞编译，须评估精简特性组合或独立 `server` 入口。
- **量化布局重排开销**：上游 `GptqAwq` 与 `velta-cann` `I4` 存储布局不同，加载期 CPU 重排耗时与峰值主机内存（8GB 容器上限）须在 Step 3B 实测核算。
- **硬件验证状态**：Ascend 910B4（CANN `9.2.1`）已完成内核与合成 SSE 路由 **`13/13` PASS**（`w8a16_nz` 自动回退至 ND `V3`）、`mistralrs-cli` ARM64（`83,409,888` B）`--version` → `mistralrs 0.10.0`、`Qwen/Qwen3.5-4B` BF16 及 5 组量化方案（`Q4_0`/GPTQ/`Q4K` R1 最佳 `+2.28%`、`Q4K` v2 `+3.27%`）HTTP/SSE 全通过、以及 `openai/gpt-oss-20b`（修复 `biasOptional` `DT_FLOAT` 后转换 `1,536` 专家，确定性 `3/3` 一致，`120s` 并发 `28/28`、`0` 报错、`0.000194%` HBM 漂移）。未达/待补项：困惑度 `< 1.5%`（上游 `MultimodalCalibrationDrive` 暂缺混合线性注意力元数据）、`gpt-oss-20b` `600s` 长稳压测、950PR 原生 NZ（`nz_active=true`）与上游 PR，详见 [ACCEPTANCE_ROUTE_C_MODELS.md](ACCEPTANCE_ROUTE_C_MODELS.md) 与 [ROADMAP.md](ROADMAP.md)。
