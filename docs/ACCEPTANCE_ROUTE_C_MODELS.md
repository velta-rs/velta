# 路线 C 真实预训练模型验收单（2026 热门模型基线）

> **更新日期**：`2026-12-23`（模型清单依据 HuggingFace `/api/models` 近 30 天实时排行与本地源码核对生成，零猜测）。  
> **替代说明**：本文正式替代 Phase 2 与 Phase 3 中原有的旧占位模型（旧 `Llama`、`BERT`、`MiniLM`、`whisper-tiny` 及泛称稠密/MoE 占位）。`docs/BENCHMARK_910B4.md` 与 `docs/ROADMAP.md` 第 3 节中已实测完成的 Stage A–F 历史归档保持不变。

---

## 1. 锁定模型清单（真实发布日期、30 天下载与权重体积）

| 阶段 / 槽位 | 模型仓库 | 发布日期 (`createdAt`) | 近 30 天下载 (`dl30d`) | 原生权重体积 (`safetensors`) | 框架原生模块 | 状态 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Phase 2 文本生成（默认档）** | `Qwen/Qwen3-0.6B` | `2025-04-27` | `1,037.0 万` | `1.50 GB`（1 文件，BF16） | `candle_transformers::models::qwen3` | 已实测通过 |
| **Phase 2 文本生成（大内存可选档）** | `Qwen/Qwen3-4B-Instruct-2507` | `2025-08-05` | `1,247.0 万` | `8.04 GB`（3 文件，BF16） | `candle_transformers::models::qwen3` | 已实测通过 |
| **Phase 2 Embedding** | `Qwen/Qwen3-Embedding-0.6B` | `2025-06-03` | `465.9 万` | `1.19 GB`（1 文件，BF16） | `candle_transformers::models::qwen3` | 已实测通过 |
| **Phase 2 短音频 ASR** | `openai/whisper-large-v3-turbo` | `2024-10-01` | `446.4 万` | `1.62 GB`（1 文件，FP16） | `candle_transformers::models::whisper` | 已实测通过 |
| **Phase 3 稠密量化** | `Qwen/Qwen3.5-4B` | `2026-02-27` | `347.0 万` | `9.32 GB`（2 文件，BF16） | `mistralrs_core::vision_models::qwen3_5` | BF16 通过 / W4A16 运行通过·困惑度待达标 |
| **Phase 3 稀疏 MoE（首选）** | `Qwen/Qwen4-35B-A3B` | `2026-12-03` | `45.6 万`（GGUF `4,003 万`） | `113.65 GB`（33 文件，BF16） | `mistralrs_core::vision_models::qwen4_exp` | 待切档实测 |
| **Phase 3 稀疏 MoE（备选）** | `google/gemma-4-26B-A4B-it` / `openai/gpt-oss-20b` | `2026-03-11` / `2025-08-04` | `284.9 万` / `510.3 万` | `51.61 GB` / `27.52 GB` | `vision_models::gemma4` / `models::gpt_oss` | 待切档实测 |

> 注：以上 7 个仓库 `gated` 字段均为 `false`，无需申请额外访问授权。

---

## 2. 宿主资源账（显存 / 主机内存 / 磁盘）

| 运行批次 | 云机档位 | 模型磁盘合计 | 主机内存峰值估算 | 910B4 HBM 峰值估算（可用 `29.49 GiB`） | 可行性结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 2 三模型真实权重** | 免费默认档 **`4C / 8GB RAM / 50G 盘`** | **`4.31 GB`**（`1.50 + 1.19 + 1.62`） | 顺序加载并释放单模型，CPU `F32` 对照峰值 `< 4.5 GB` | `Whisper F32` 约 `3.4 GB`、`Qwen3-0.6B F32` 约 `2.5~3.2 GB` | **免费档可完整跑通** |
| **Phase 3 `Qwen3.5-4B` 稠密** | 实测 `16C / 64GB`（`4C/8GB` 仅预量化可行） | `9.32 GB`（BF16） | `BF16` 权重加载/量化重排约 `10~14 GB` | BF16 实测 `10.73 GiB`（`10,988.3 MiB`） / W4A16 `4.40 GiB`（`4,505.3 MiB`） | **`16C/64GB` 档已完整跑通** |
| **Phase 3 真实稀疏 MoE** | **`16C / 64GB RAM / 100G+ 盘`** | `Qwen4` BF16 `113.65 GB`（超 100G 盘）；`gpt-oss-20b` `27.52 GB`；`Qwen3-30B-A3B-Instruct-2507-FP8` `31.18 GB` | `8GB` 容器必然 OOM | 需 W4A16/INT4 或卸载策略控制在 `29.49 GiB` 内 | **免费 `4C/8GB+50G` 装不下完整 BF16 MoE**，须另行确认切档与预量化来源 |

---

## 3. 书面验收标准与合格红线

### 3.1 Phase 2（`candle-transformers` `candle_real_verify`）
1. **`Qwen/Qwen3-0.6B` 文本生成**：
   - 加载真实 `model.safetensors`、`config.json` 与 `tokenizer.json`；
   - 对比 prompt `"The capital of France is"` 在 Ascend 910B4 与 CPU `F32` 的末位 logits：**余弦 `>= 0.9995`** 且 **贪心 Top-1 token 完全一致**；
   - 在 NPU 上继续贪心生成 `8` 个 token 并输出解码文本。
2. **`Qwen/Qwen3-Embedding-0.6B` 句向量**：
   - 复用 `qwen3::Model` 加载真实权重，计算 2 条测试句的末位 L2 归一化句向量；
   - NPU 与 CPU `F32` 输出：**余弦 `>= 0.9995`**。
3. **`openai/whisper-large-v3-turbo` 短音频 ASR**：
   - 使用 `16 kHz` 单声道真实英语短音频 WAV 与 `128` 通道 mel 滤波器计算对数梅尔谱；
   - 编码器输出相对 CPU `F32`：**余弦 `>= 0.999`**；
   - 贪心解码输出转录文本并与 CPU `F32` 基线核对一致。
4. **资源与显存红线**：
   - 三个模型顺序加载释放，结束时 910B4 HBM 回落误差 `<= 1.0%`；
   - 宿主 `4C / 8GB RAM` 无 OOM。

### 3.2 Phase 3（`mistral.rs` 真实稠密量化与稀疏 MoE — 待切档确认）
1. `Qwen/Qwen3.5-4B` OpenAI `/v1/chat/completions`（含流式 SSE）连续请求 `0` 报错，W4A16 相对 BF16 困惑度增幅 `< 1.5%`。
2. 至少 1 个真实最新稀疏 MoE 模型（`Qwen/Qwen4-35B-A3B` 预量化、`google/gemma-4-26B-A4B-it` 或 `openai/gpt-oss-20b`）完成连续请求、`temperature=0` 参考对比与 10 分钟并发压测（`0` Panic、`0` 显存持续上涨）。

---

## 4. Phase 2 实测结果归档（2026-12-23，Ascend 910B4 · CANN 9.2.1 · 16C/64GB）

本轮使用 `candle_real_verify`（提交 `7fab673`，退出码 `0`，总计 **`4/4` PASS**，`failed=[]`）：三组真实权重数值对比与预热后稳态 HBM 漂移全部达标。

> **前置修复说明**：此前版本中 `CannDevice` / `CannStorage` 未做异步释放延迟回收，链式算子临时显存会在 ACLNN 核函数尚未执行完时被 `aclrt_free` 释放并复用。前序提交 `f7dbd5f` 引入 `inflight` 延迟释放队列（阈值 `256` 块或 `512 MiB`）并覆盖 `ensure_bool_tensor` 与 `cmp` 临时缓冲；本轮 `7fab673` 补充线程绑定快速路径（`bind_thread`）、`ArgSort::cann_fwd`、`copy2d` 改写以及 Whisper 全序列解码与稳态 HBM 双轮复测。

| 检查项 | 关键实测指标 | 耗时（CPU → NPU） | 状态 |
| :--- | :--- | :--- | :---: |
| **`Qwen/Qwen3-0.6B`** | `logits_cosine=0.9999999999975063`，`logits_max_abs_err=0.00004625`，`top1_match=true`（`12095` `" Paris"`）；8-token 解码：`" Paris. The capital of Italy is Rome"` | Prefill `3.9s`、8-token 解码 `0.4s` | **PASS** |
| **`Qwen/Qwen3-Embedding-0.6B`** | `dim=1024`，`cosines=[0.9999999999943101, 0.9999999999966608]`，`min_cosine=0.9999999999943101`，`max_abs_err=3.77e-7` | `5.2s` → `5.1s` | **PASS** |
| **`openai/whisper-large-v3-turbo`** | `mel_shape=[1, 128, 3000]`，`encoder_cosine=0.9999998412130338`，`encoder_max_abs_err=0.02752`，`cpu_tokens=26`，`npu_tokens=26`，`transcript_match=true`（全文一致：`"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."`） | 编码器 `18.3s` → **`0.5s`**；26-token 解码 `9.2s` → **`0.5s`** | **PASS** |
| **稳态 HBM 漂移（红线 `<= 1.0%`）** | `inflight_count=0`，`inflight_bytes=0`，`workspace_bytes=265555968`（`253.25 MiB`），`steady_free_before=30790766592`，`steady_free_after=30717566976`，`total_bytes=31662800896`，`steady_drift_bytes=73199616`（`69.81 MiB`），**`steady_drift_pct=0.2312%`** | — | **PASS** |

- **冷启动差值说明**：首轮冷启动 `cold_free_before=31218184192` → `cold_free_after=30790766592`，差值 `427417600` 字节（`407.62 MiB`，`1.3499%`），系 `WorkspaceArena` 扩展至 `253.25 MiB` 峰值常驻及 CANN 首次调用算子缓存所致；第二轮稳态复测漂移降至 `0.2312%`，且队列残留 `inflight_count=0`、`inflight_bytes=0`。

### 4.1 扩展验证：多数据类型矩阵（免 `set_env.sh`）与 `Qwen/Qwen3-4B-Instruct-2507`（2026-12-23，提交 `78cdb82`）

- **底层整数标量修复**：在 `crates/velta-cann/src/ffi/aclnn.rs` 新增 `create_alpha_scalar`，为 `add` / `inplace_add` / `sub` / `muls` 按张量类型生成匹配 `Scalar`（修复 CANN `9.2.1` 报错 `161002 EZ1001: Alpha dtype DT_FLOAT can't be cast to DT_INT64`），`velta-cann`（含 `velta-doctor`）单测 `32/32` 通过。
- **`U32` 算子兼容修复**：在 `candle-core/src/cann_backend/mod.rs` 对 `DType::U32` 执行无损升宽至 `I64` 后调用二元、比较与 `where_cond` 算子（规避 CANN `9.2.1` 缺失 `DT_UINT32` 核函数）。
- **免 `set_env.sh` 多数据类型矩阵（`cann_verify`）**：清除 5 个昇腾环境变量后实测 **`67/67` PASS**（退出码 `0`，`failed=[]`，覆盖 `BF16` / `F16` / `F64` / `I16` / `I64` / `U32` / `U8`），10 轮 HBM `free_before=31119306752`、`free_after=31119306752`、`drift_pct=0.0000`。
- **`Qwen/Qwen3-4B-Instruct-2507`（`8.04 GB`，3 分片，`candle_real_verify --qwen3-4b-only`）**：退出码 `0`，**`status="PASS"`**（`passed=1`、`total=1`、`failed=[]`）：

| 精度模式 | 末位 logits 余弦 | 最大绝对误差 | Top-1 匹配（CPU `12095` `" Paris"`） | 8-token 贪心解码 | 稳态 HBM 漂移（第 2 轮预热后，红线 `<= 1.0%`） | 状态 |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| **`F32`** | `0.9999999999985543` | `0.00005364418029785156` | `true`（`12095`） | `" Paris. The capital of Germany is Berlin"` | — | **PASS** |
| **`BF16`** | `0.9999860830047341` | `0.1667013168334961` | `true`（`12095`） | `" Paris. The capital of Germany is Berlin"` | `487,424` B（**`0.0015%`**，`30295465984` → `30294978560`） | **PASS** |

> 注：BF16 首轮冷启动差值 `742,158,336` B（`2.3439%`），系 `WorkspaceArena` 扩至 `workspace_bytes=782,857,728`（`746.6 MiB`）所致；第 2 轮预热复测漂移降至 `0.0015%`（`inflight_count=2`、`inflight_bytes=607,764`）。

---

## 5. Phase 3 实测结果归档：`Qwen/Qwen3.5-4B`（2026-12-23，Ascend 910B4 · CANN 9.2.1 · 16C/64GB）

本轮使用 `mistralrs_qwen35_verify`（基于 `scratch/mistral.rs` 分支 `feat/cann-backend`，提交 `0abc539`），在 GitCode `16v CPU · 64GB · 100G` 免费 910B4 容器上实测真实 `Qwen/Qwen3.5-4B` 权重的 Axum OpenAI `/v1/chat/completions` 接口（1 条非流式 + 2 条流式 SSE）与困惑度（`63` token），并对照 Run 4 与 Run 5 两组原生 `CannW4a16`（`aclnnWeightQuantBatchMatmulV3`）量化方案：

| 运行批次 / 方案 | 加载耗时 | 量化层数 | HBM 占用（压缩比） | 释放后漂移 | HTTP / SSE（`3` 请求） | SSE 首字 / 总耗时（req#2） | 困惑度 `PPL`（相对 BF16） | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 基线（Run 4）** | `24.95s` | `0` | `10,988.3 MiB`（`11,522,019,328` B） | — | `3/3` `200`（`64` 分片 + `[DONE]`） | `379.63 ms` / `17,938.0 ms` | **`10.4136`** | **PASS** |
| **原生 `CannW4a16` `G=128` 未裁剪 RTN（Run 4，当前保留）** | **`14.58s`** | **`248`** | **`4,505.3 MiB`**（`4,724,187,136` B，**`2.44x`**） | `9.79 MiB`（`0.032%`） | `3/3` `200`（`64` 分片 + `[DONE]`，3 条 64-token 推理前缀与 BF16 逐字一致） | **`307.11 ms`**（`1.24x`）/ **`12,891.4 ms`**（`1.39x`） | `10.8374`（**`+4.07%`**） | **运行与服务通过，困惑度待达标** |
| **`G=32` 纯权重 MSE 裁剪（Run 5 实验，已回退）** | `20.08s` | `200`（`n>=64`） | `4,991.9 MiB`（`5,234,397,184` B，`2.20x`） | `6.19 MiB`（`0.021%`） | `3/3` `200`（非流式 `12,959.7 ms`） | `312.29 ms` / `12,831.0 ms` | `11.6983`（**`+12.34%`**） | **已回退** |

- **Run 4 其余请求耗时**：BF16 非流式 req#1 `23,262.9 ms`、SSE req#3 首字 `379.96 ms` / 总耗时 `18,347.6 ms`；`CannW4a16`（`G=128`）非流式 req#1 `18,964.8 ms`、SSE req#3 首字 `309.78 ms` / 总耗时 `13,236.3 ms`。Run 4 释放前 HBM `29,690,294,272` B，释放后 `29,680,029,696` B。
- **Run 5 经验结论**：不带激活缩放的纯权重 MSE 裁剪（`alpha < 1.0`）会削平关键大权重离群值，导致 4B 稠密模型困惑度增幅由 `+4.07%` 恶化至 `+12.34%`（约 3 倍）。因此已将 `quantize_weight_i4_kn_host` 与 `UnquantLinear::apply_isq` 回退至 Run 4 的 `G=128` 未裁剪 RTN（`n >= 16`、`248` 层）。
- **未达标项说明（遵循不放宽红线原则）**：当前无校准 `G=128` RTN 困惑度增幅 `+4.07%` 高于书面红线 `< 1.5%`，本文如实维持该项为“待达标”，不放宽阈值。要在 `Qwen/Qwen3.5-4B` 上达到 `< 1.5%`，需引入激活感知校准（AWQ / GPTQ / imatrix）或直接加载官方/社区预量化权重。
- **算力与 MoE 状态**：GitCode 910B4 Notebook 已关机停止；HiDevLab `100` 卡时未动用（`0` 消耗）；真实稀疏 MoE（`Qwen/Qwen4-35B-A3B` 预量化、`google/gemma-4-26B-A4B-it` 或 `openai/gpt-oss-20b`）仍维持“待切档实测”。
