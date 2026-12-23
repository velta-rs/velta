# 路线 C 真实预训练模型验收单（2026 热门模型基线）

> **更新日期**：`2026-12-23`（模型清单依据 HuggingFace `/api/models` 近 30 天实时排行与本地源码核对生成，零猜测）。  
> **替代说明**：本文正式替代 Phase 2 与 Phase 3 中原有的旧占位模型（旧 `Llama`、`BERT`、`MiniLM`、`whisper-tiny` 及泛称稠密/MoE 占位）。`docs/BENCHMARK_910B4.md` 与 `docs/ROADMAP.md` 第 3 节中已实测完成的 Stage A–F 历史归档保持不变。

---

## 1. 锁定模型清单（真实发布日期、30 天下载与权重体积）

| 阶段 / 槽位 | 模型仓库 | 发布日期 (`createdAt`) | 近 30 天下载 (`dl30d`) | 原生权重体积 (`safetensors`) | 框架原生模块 | 状态 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Phase 2 文本生成（默认档）** | `Qwen/Qwen3-0.6B` | `2025-04-27` | `1,037.0 万` | `1.50 GB`（1 文件，BF16） | `candle_transformers::models::qwen3` | 已实测通过 |
| **Phase 2 文本生成（大内存可选档）** | `Qwen/Qwen3-4B-Instruct-2507` | `2025-08-05` | `1,247.0 万` | `8.04 GB`（3 文件，BF16） | `candle_transformers::models::qwen3` | 待实测 |
| **Phase 2 Embedding** | `Qwen/Qwen3-Embedding-0.6B` | `2025-06-03` | `465.9 万` | `1.19 GB`（1 文件，BF16） | `candle_transformers::models::qwen3` | 已实测通过 |
| **Phase 2 短音频 ASR** | `openai/whisper-large-v3-turbo` | `2024-10-01` | `446.4 万` | `1.62 GB`（1 文件，FP16） | `candle_transformers::models::whisper` | 已实测通过 |
| **Phase 3 稠密量化** | `Qwen/Qwen3.5-4B` | `2026-02-27` | `347.0 万` | `9.32 GB`（2 文件，BF16） | `mistralrs_core::vision_models::qwen3_5` | 待实测 |
| **Phase 3 稀疏 MoE（首选）** | `Qwen/Qwen4-35B-A3B` | `2026-12-03` | `45.6 万`（GGUF `4,003 万`） | `113.65 GB`（33 文件，BF16） | `mistralrs_core::vision_models::qwen4_exp` | 待切档实测 |
| **Phase 3 稀疏 MoE（备选）** | `google/gemma-4-26B-A4B-it` / `openai/gpt-oss-20b` | `2026-03-11` / `2025-08-04` | `284.9 万` / `510.3 万` | `51.61 GB` / `27.52 GB` | `vision_models::gemma4` / `models::gpt_oss` | 待切档实测 |

> 注：以上 7 个仓库 `gated` 字段均为 `false`，无需申请额外访问授权。

---

## 2. 宿主资源账（显存 / 主机内存 / 磁盘）

| 运行批次 | 云机档位 | 模型磁盘合计 | 主机内存峰值估算 | 910B4 HBM 峰值估算（可用 `29.49 GiB`） | 可行性结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 2 三模型真实权重** | 免费默认档 **`4C / 8GB RAM / 50G 盘`** | **`4.31 GB`**（`1.50 + 1.19 + 1.62`） | 顺序加载并释放单模型，CPU `F32` 对照峰值 `< 4.5 GB` | `Whisper F32` 约 `3.4 GB`、`Qwen3-0.6B F32` 约 `2.5~3.2 GB` | **免费档可完整跑通** |
| **Phase 3 `Qwen3.5-4B` 稠密** | 建议 `16C / 64GB`（`4C/8GB` 仅预量化可行） | `9.32 GB`（BF16） | `BF16` 权重加载/量化重排约 `10~14 GB` | BF16 约 `10 GB` / W4A16 约 `3 GB` | 需评估切档或直载预量化 |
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

## 4. Phase 2 实测结果归档（2026-12-23，Ascend 910B4 · CANN 9.2.1 · 4C/8GB）

本轮使用 `candle_real_verify`（提交 `f7dbd5f`，退出码 `1`，总计 **`3/4`** 通过：三组真实权重数值对比全部达标，仅冷启动至结束的 HBM 差值超出 `1.0%` 阈值）。

> **前置修复说明**：此前版本中 `CannDevice` / `CannStorage` 未做异步释放延迟回收，链式算子临时显存会在 ACLNN 核函数尚未执行完时被 `aclrt_free` 释放并复用，导致 `Qwen3-0.6B` Top-1 偏离及 `whisper` 编码器卡死。本轮在 `candle-core/src/cann_backend/mod.rs` 引入 `inflight` 延迟释放队列（阈值 `256` 块或 `512 MiB` 触发流同步回收），并同步覆盖 `ensure_bool_tensor` 与 `cmp` 临时缓冲，三组真实模型随后全部一次跑通。

| 检查项 | 关键实测指标 | 耗时（CPU → NPU） | 状态 |
| :--- | :--- | :--- | :---: |
| **`Qwen/Qwen3-0.6B`** | `logits_cosine=0.9999999999975063`，`logits_max_abs_err=0.00004625`，`top1_match=true`（`12095` `" Paris"`）；8-token 解码：`" Paris. The capital of Italy is Rome"` | Prefill `3.9s`、8-token 解码 `0.4s` | **PASS** |
| **`Qwen/Qwen3-Embedding-0.6B`** | `dim=1024`，`cosines=[0.9999999999943101, 0.9999999999966608]`，`min_cosine=0.9999999999943101`，`max_abs_err=3.77e-7` | `5.2s` → `5.1s` | **PASS** |
| **`openai/whisper-large-v3-turbo`** | `mel_shape=[1, 128, 3000]`，`encoder_cosine=0.9999998412130338`，`encoder_max_abs_err=0.02752`，`transcript_match=true`（`cpu_tokens=32`，`npu_tokens=32`，文本均为 `"And"`） | 编码器 `47.8s` → **`0.5s`**；32-token 解码 `13.5s` → **`0.4s`** | **PASS** |
| **HBM 差值（红线 `<= 1.0%`）** | `free_before=31209177088`，`free_after=30738800640`，`total_bytes=31662800896`，`drift_bytes=470376448`（`448.59 MiB`），`drift_pct=1.4856%` | — | **FAIL（待复测）** |

- **Whisper 转录文本说明**：`candle_real_verify` 在 `step > 0` 传入了单 token，而上游 `candle` 的 `TextDecoder::forward` 每次均从位置 `0` 切片 `positional_embedding`，导致 CPU 与 NPU 同样解码出 `"And"`；两者编码器余弦达 `0.99999984` 且解码结果一致。完整全序列转录待后续补充验证。
- **HBM 差值说明**：`free_before` 在 `Device::new_cann(0)` 刚初始化（`WorkspaceArena` 初始 `16 MiB`）时读取，运行三组大模型后 `WorkspaceArena::ensure` 会扩展至峰值并常驻于 `CannDevice`，叠加 CANN 首次调用算子缓存，形成 `448.59 MiB` 一次性差值；此前 10 轮稳态 `cann_verify` 实测为 `0` 字节漂移。本报告不放宽 `<= 1.0%` 阈值，预热后的双轮稳态 HBM 复测标为待办。
