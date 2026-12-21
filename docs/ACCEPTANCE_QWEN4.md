# Velta — Qwen4-35B-A3B 最终完整验收方案

> **适用范围**：本方案仅针对 **`Qwen4-35B-A3B`** 真实开源权重执行最终端到端验收，覆盖当前可用单卡 **`Ascend 910B4 (32GB)`** 与后续到卡单卡 **`Ascend 950PR (128GB)`**。
> **当前验收状态（2026-12-21）**：**`Ascend 910B4 (32GB)` 全量离线准入（G0–G2）与真机 T1–T5 共 21 项已全部实机跑完**（`20` 项 **`[PASS]`**，`1` 项 **`[PARTIAL]`** 即 T1.3 MTP 在 BF16 NPU 上存在轻微措辞分叉，完整原始命令与数据见 [BENCHMARK_QWEN4_910B4.md](BENCHMARK_QWEN4_910B4.md)）；**`Ascend 950PR (128GB)`** 全部子项保持 **`[待到卡实测]`**。
> **执行纪律（`MISTAKE-014`）**：先完成本文档评审与真实架构对齐校准，再进入真机实测；全部验收项必须基于真实权重逐条给出原始命令、实测数据与通过判定，严禁用合成权重或替代小模型冒充通过。

---

## 1. 验收目标权重与真实架构基线（已核验官方一手源头）

全部架构与张量格式均已直接核对官方 `transformers` 源码（`modeling_qwen4_moe.py` / `configuration_qwen4_moe.py`）与 HuggingFace 镜像站真实分片头部，零猜测项：

### 1.1 目标权重选型

| 硬件平台 | 验收权重仓库 | 精度与打包格式 | 磁盘体积 | 用途 |
| :--- | :--- | :--- | :---: | :--- |
| **Ascend 910B4 (32GB)** *(本次主验收)* | **`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`** | 路由专家为 `compressed-tensors` `pack-quantized` 4-bit 对称按组量化（`group_size=32`，`u4-8`）；128 分片 PLE 为官方 `F8_E4M3` + 标量 `weight_scale`；其余主干/注意力/共享专家/超连接/视觉/MTP 保持 **BF16** | **`45.72 GB`** (`42.58 GiB`, 34 分片) | 单卡 910B4 完整验收主权重 |
| **Ascend 950PR (128GB)** *(到卡一键续跑)* | **`Qwen/Qwen4-35B-A3B-FP8`** / **`Qwen/Qwen4-35B-A3B`** | 官方 128×128 块缩放 FP8 / 官方全量 BF16（3D 融合专家张量 `gate_up_proj`、`down_proj`） | `60.17 GB` / `113.65 GB` | 单卡 950PR 全常驻与原生 FP8/BF16 对照 |

### 1.2 实机前必须补齐的 6 项真实架构差异（对比当前 `archs/qwen4.rs`）

当前仓库的 `archs/qwen4.rs` 为概念原型，无法加载真实权重。进入真机测试前，必须先按官方源码完成以下 6 处改造并通过 PyTorch 数值校准：

| 序号 | 模块 | 官方真实 `Qwen4-35B-A3B` 规范 | 工程改造要点 |
| :---: | :--- | :--- | :--- |
| **1** | **4 路 Hyper-Connections** | `hc_count=4, hc_lowrank=256`；输入复制为 `[S, 4*2048]`；每层 `attn_hyper_connection` / `mlp_hyper_connection` 做分组 RMSNorm（`1+weight`）+ 低秩混合输入 + `2*sigmoid` 注入回写；末端由 `hyper_connection_mixer` 汇总输出（无独立 `model.norm`） | 实现 `Qwen4HyperConnection` 原语并接入执行主干，保留单流模型零额外开销 |
| **2** | **128 分片 PLE 层（`layer_idx=1`）** | 128 分片 `F8_E4M3` 表（共 `160,003,584 × 128`，`19.07 GiB`）× 单标量 `weight_scale`（`0.005126953125`）；`ngram_size=3, heads_per_ngram=8`（16 头）；带 EOS 截断的 64 位异或乘法素数哈希；`key/value_proj` + `norm_key/query` + `sqrt(\|g\|)*sign(g)` 缩放门 + `norm_conv` + `dilation=3, kernel=4` 扩张因果卷积（状态长 `9`） | 实现 100% 精确哈希与扩张卷积；支持 **三级放置**：`HbmResident` / `PinnedHost` / **`DiskMapped`**（单 token 仅读 `16×128B = 2 KB`） |
| **3** | **线性注意力输出门修正** | 30 层 `GatedDeltaNet` 的 `config.json` 明确配置 **`"output_gate_type": "sigmoid"`**（区别于 Qwen3.5 的 `silu`） | `GatedDeltaNet` 支持按配置切换 `sigmoid` / `silu` 输出门，覆盖 Eager 与 `AclGraph` 路径 |
| **4** | **QSA 压缩组索引器** | 10 层 FullAttn（`3,7,...,39`）含 `self_attn.indexer.index_qk_proj`（`2048 -> 640`）、`q/k_layernorm`、`compress_ratio=4` 均值池化 + 组首位置 MRoPE、`ReLU` 求和评分与 `indexer_budget=2048` 选块 | 对齐官方 `Qwen4MoeTextQSAIndexer` 与增量尾块缓存；`kv_len <= 2048` 走稠密 FlashAttention，超长序列按精确 Top-K 选块 |
| **5** | **前缀、分词器与视觉 ViT** | 权重前缀 `model.language_model.`；BPE 分词器位于 `tokenizer-compat/tokenizer.json`；停机 token `[248046, 248044]`；视觉预处理 `image_mean/std = [0.5, 0.5, 0.5]`、`pos_embed` 采用 `align_corners=True` 双线性插值、ViT 27 层含 2D 轴向 RoPE（`theta=10000`） | 补齐前缀探测、`tokenizer-compat/` 回退加载、读取 `preprocessor_config.json` 归一化参数与 2D 轴向视觉 RoPE |
| **6** | **原生 MTP 投机层（可选开关）** | `mtp.fc_embedding` / `mtp.fc_hidden` + 1 层含 4 路超连接、QSA 与 256 专家 MoE 的 `mtp.layers.0` + `mtp.hyper_connection_mixer` | 支持 `--mtp` 开启真实 `Qwen4` MTP 草稿头与无损贪心验证；默认关闭以核验主干纯吞吐 |

---

## 2. 宿主物理资源账与硬件准入条件（实测前必核）

按真实张量形状精确核算 `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` 占用（与官方 index `45.72 GB` 吻合度 `99.96%`）：

| 组件 | 精度 | 体积（GiB） | 910B4 放置位置 | 950PR 放置位置 |
| :--- | :---: | :---: | :--- | :--- |
| `embed_tokens` + `lm_head` | BF16 | `1.89` | HBM 常驻 | HBM 常驻 |
| 40 层路由专家（`40×256 = 10,240` 个） | W4A16 (`g=32`) | `16.88` | HBM 常驻 | HBM 常驻 |
| 30 层 GDN + 10 层 QSA + 40 层共享专家 + 81 组超连接 + PLE 投影 | BF16 | `3.36` | HBM 常驻 | HBM 常驻 |
| 视觉编码器 ViT（27 层 + Merger） | BF16 | `0.83` | HBM 常驻 | HBM 常驻 |
| **主干 + 视觉合计（不含 MTP）** | — | **`22.97`** | **全量装入 29.49 GiB HBM** | HBM 常驻 |
| 原生 MTP 投机层（可选） | W4A16 + BF16 | `0.52` | HBM 常驻（总计 `23.49 GiB`） | HBM 常驻 |
| 10 层 KV 缓存（`2 KV heads × 256`）@ `64K` | BF16 / FP8 | `1.25` / `0.63` | HBM（PagedKV） | HBM（256K~512K） |
| **128 分片 PLE 词表** | `F8_E4M3` | **`19.07`** | **`DiskMapped`（0 HBM / 0 RAM）** 或 **`PinnedHost`（19.07 GiB RAM）** | **HBM 常驻** |
| **总磁盘需求** | — | **`42.58 GiB` (`45.72 GB`)** | **需要 `>= 60 GB` 可用盘** | 持久化盘 |

### 硬件准入硬条件

1. **GitCode 910B4 档位要求**：日常 `4C / 8GB RAM / 50GB 盘` 可用磁盘不足 `45.72 GB`，**无法存放完整权重**。本次真机验收必须使用 **`16C / 64GB RAM / 100GB 盘`** 档位（既满足磁盘空间，又可同时验收 `DiskMapped` 与 `PinnedHost` 两种 PLE 模式）。
2. **显存安全余量**：全模型（含视觉与 MTP）常驻 HBM `23.49 GiB`，叠加 30 层 GDN 状态（`0.06 GiB`）、64K BF16 KV 缓存（`1.25 GiB`）及工作区（`~1.2 GiB`），峰值约 **`26.0 GiB < 29.49 GiB`**，单卡 910B4 无需卸载路由专家即可满载运行至 64K 上下文。

---

## 3. 验收测试流程总览

```mermaid
flowchart LR
    G0["G0 架构对齐与单测"] --> G1["G1 PyTorch逐层校准"]
    G1 --> G2["G2 独立双审0P0P1"]
    G2 --> G3["G3 910B4真机T1-T5"]
    G3 --> G4["G4 归档与停机清理"]
```

- **熔断规则**：前序阶段未达合格线，禁止跳过进入下一阶段。若 `G1` 逐层余弦 `< 0.9995` 或 Top-1 不一致，直接定位数学公式根因修复，禁止带病上卡。

---

## 4. 完整验收矩阵（G0–G2 离线准入 + T1–T5 真机全量验收）

### 4.1 离线准入阶段（本机零卡时完成）

| 编号 | 验收项 | 验证方法 | 强制合格线 | 实测结论 |
| :---: | :--- | :--- | :--- | :--- |
| **G0** | **静态检查与全量单测** | `cargo clippy --workspace --all-targets -- -D warnings`；`cargo test --workspace`；ARM64 发布交叉编译 | `0` 警告；全部单测 100% 通过；ARM64 `velta` `< 5 MiB`、`libvelta_capi.so` `< 4 MiB` | **`[PASS]`** `0` 警告，`142/142` 通过；ARM64 `velta` `4.6 MiB`、`libvelta_capi.so` `3.2 MiB` |
| **G1** | **PyTorch 官方源码逐层数值校准（核心）** | 使用官方 `modeling_qwen4_moe.py` 构造迷你 `Qwen4` 权重（含 4 路超连接、分片 FP8 PLE + `weight_scale`、3:1 GDN `sigmoid` + QSA 索引器、256→8 专家 W4A16 对称量化、2D 轴向 ViT），导出 `.vgold` 与 Rust 前向逐层比对；同时覆盖 Prefill vs 单步 Decode 逐位一致 | 逐层（含 PLE/GDN/QSA/MoE/ViT/Logits）余弦相似度 **`>= 0.9999`**（FP32）/`>= 0.9995`（BF16），**Top-1 100% 一致**；Prefill 与逐 token Decode 最大误差 `< 1e-4` | **`[PASS]`** CPU FP32 全 7 层 `1.000000`（`MaxAbsErr <= 1e-6`）；910B4 CANN BF16 `0.999552–0.999999`，Top-1 `28 == 28` |
| **G2** | **双视角独立审查** | 独立只读审稿人对照官方 `modeling_qwen4_moe.py`、真实权重头与本文档逐条核查 | **`0 P0 / 0 P1`**；`crates/velta-infer` 保持 `#![forbid(unsafe_code)]`；`secret_audit.py` `0` 命中 | **`[PASS]`** 双审两轮 `0 P0 / 0 P1`；`secret_audit` 通过 |

### 4.2 真实昇腾 910B4 真机验收矩阵（仅测 `Qwen4-35B-A3B`）

所有 T1–T4 精度测试统一锁定 `temperature=0`、`top_p=1.0` 与官方 Chat Template，严禁删题、改提示词或用小模型替代。详细原始日志与命令归档于 [BENCHMARK_QWEN4_910B4.md](BENCHMARK_QWEN4_910B4.md)。

#### T1：数值正确性、多模式一致性与困惑度

| 子项 | 测试内容与命令 | 强制合格线 | 910B4 实测结论（950PR `[待到卡实测]`） |
| :--- | :--- | :--- | :--- |
| **T1.1 加载与核验** | 真机加载 `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`，验证 `model.language_model.`、`tokenizer-compat/tokenizer.json`、`10,240` W4A16 专家、128 分片 FP8 PLE 与 ViT 全部完整载入 | 启动零报错；加载耗时与 HBM/RSS 实测归档；HBM `< 26.5 GiB` | **`[PASS]`** `40/40` 层、`10,240/10,240` 专家全常驻（`offloaded=0`）、128 分片 `160,003,584` 行 FP8 PLE；加载 `256.5s`，HBM `26.23 / 29.49 GiB`，RSS `1.44 GiB` |
| **T1.2 PLE 三模式逐位一致** | 同一组中英文与代码提示词，分别在 **`--ple-mode disk`**（`DiskMapped`）与 **`--ple-mode pinned`**（`PinnedHost`）下贪心生成 128 tokens（950PR 追加 `--ple-mode hbm`） | 生成 token 序列 **100% 逐 token 完全一致**；记录两种模式单步延迟与 Host RSS 差异 | **`[PASS]`** 3 题 × 128 tok（384/384）**100% 逐 token 一致**；RSS `1.44 GiB` (`disk`) vs `20.51 GiB` (`pinned`)，省 `19.07 GiB` 内存，延迟差 `< 1%` |
| **T1.3 Prefill/Decode 与 MTP 无损一致** | 校验首轮 Prefill 与逐 token Decode 贪心一致性；开启 `--mtp` 与关闭 `--mtp` 在同一组样本下对比生成序列 | MTP 开关输出 **100% 逐 token 完全一致**；记录 MTP 平均接受率与实际 Decode 加速比 | **`[PARTIAL]`** CPU FP32 逐位一致；910B4 真机 MTP 接受率 `67.3%–67.6%`、Decode `6.76 -> 7.09 tok/s (+4.9%)`、均答对 `75 km/h`，但 BF16 `M=1` vs `M=3` Cube 舍入导致 `<think>` 内轻微措辞分叉 |
| **T1.4 困惑度与黄金输出** | `velta eval-ppl` 实测公开 `WikiText-2` 测试集困惑度；`velta verify` 与真机 PyTorch/CPU 参考对齐 | `WikiText-2` PPL 处于 `Qwen4-35B-A3B W4A16` 正常区间（无乱码、无 NaN/Inf，输出语义连贯） | **`[PASS]`** `WikiText-2`（`4,562` tok，8 窗）：`mean_nll = 1.962851`，**`ppl = 7.1196`**；910B4 CANN BF16 `velta verify` 全层 `>= 0.999552`、Top-1 匹配 |

#### T2：公开权威能力、思考模式与工具调用（经 `velta serve` OpenAI 接口黑盒测试）

| 子项 | 数据集与工具 | 评测规模（910B4 / 950PR） | 强制合格线 | 910B4 实测结论 |
| :--- | :--- | :--- | :--- | :--- |
| **T2.1 数学推理** | `GSM8K`（`tools/eval/run_qwen4_910b4.py` 公开题集） | 910B4 `100` 题 / 950PR 全集 | 准确提取最终数值答案，910B4 得分 `>= 85%`（无复读截断或格式崩坏） | **`[PASS]`** **`96 / 100` (`96.0%`)** |
| **T2.2 综合学科** | `MMLU-Pro`（公开多选子集） | 910B4 `100` 题 / 950PR 全集 | 覆盖数学/代码/物理/常识多学科，记录真实准确率并归档原始逐题 JSON | **`[PASS]`** **`67 / 100` (`67.0%`)**（十选一直答） |
| **T2.3 函数调用** | `BFCL`（OpenAI `tools` + `tool_choice`） | 910B4 `50` 题 / 950PR 全集 | 合法 `tool_calls` JSON/Schema 语法通过率 **`>= 99%`**，参数名与类型准确 | **`[PASS]`** **`50 / 50` (`100.0%`)** JSON & Schema 全通过 |
| **T2.4 思考预算控制** | OpenAI `reasoning_effort` 四档（`none` / `low` / `medium` / `high`） | 每档 `5` 条数学与代码题 | `none` 档零 `<think>` 泄漏直接给答案；`low -> high` 思考 token 长度单调合理且正确闭合 `</think>` | **`[PASS]`** 平均思考字符 `0.0 -> 588.0 -> 2,312.8 -> 3,066.0`；`none` 零泄漏，其余三档 100% 闭合 |

#### T3：长上下文扩展、QSA 稀疏激活与全深度召回

| 子项 | 测试内容 | 评测梯度（910B4 / 950PR） | 强制合格线 | 910B4 实测结论 |
| :--- | :--- | :--- | :--- | :--- |
| **T3.1 分块 Prefill 吞吐与显存曲线** | `velta bench --paged-kv --prefill-chunk-size 2048 --nz --prompt-lens 4096,16384,32768,65536` 实测各长度 Prefill/Decode tok/s 与 `npu-smi` 峰值 HBM | 910B4：**`4K` / `16K` / `32K` / `64K`**；950PR：`128K` / `256K` / `512K` | 全梯度零 OOM、零 `507035` 异常；HBM 随长度近似线性增长；明确验证 **`> 2048` token 时 QSA 稀疏选块真实触发** | **`[PASS]`** Prefill `306.0 / 287.0 / 238.0 / 171.2 tok/s`，Decode `6.29 / 5.01 / 3.95 / 2.77 tok/s`，HBM `25.78 / 25.93 / 26.11 / 26.74 GiB`；日志确认 `kv_len=4096, budget=2048` 稀疏选块触发 |
| **T3.2 多深度 NIAH 大海捞针矩阵** | 在 `10%` / `50%` / `90%` 三个文档深度埋入唯一随机密码，测试精确召回 | 910B4：`4K` / `16K` / `32K` / `64K`（每档 3 深度，共 12 针）；950PR 扩至 `256K` | 针召回率 **`>= 99%`**（910B4 12/12 全中） | **`[PASS]`** **`12 / 12` (`100.0%`)**，实测覆盖至 `65,101` prompt tokens |
| **T3.3 真实长文问答** | `LongBench` HotpotQA 公开多跳追踪与跨段汇总样本 | 910B4 `20` 题 / 950PR 全集 | 跨段信息定位准确，记录完整得分与延迟 | **`[PASS]`** 子串命中 **`13 / 20` (`65.0%`)**，平均 `F1 = 0.475` |

#### T4：多模态视觉理解（纯 Rust 零 Python ViT 全链路）

| 子项 | 测试内容 | 强制合格线 | 910B4 实测结论 |
| :--- | :--- | :--- | :--- |
| **T4.1 多格式与多分辨率图像** | 通过 `velta serve` 发送真实 PNG 与 JPEG Base64 `data:image/...`（涵盖 `224×224`、`800×400`、`1024×768`），测试视觉描述、文字 OCR 与多图对比 | HTTP `200`，正确识别图像颜色、物体、版面文字与跨图差异；MRoPE 位置延续无错位 | **`[PASS]`** 4/4 全通过（`blue` / `Left: red. Right: green.` / `VELTA910B4` / 双图对比）；ViT 双向注意力 100% NPU 执行 |
| **T4.2 公开图文基准抽测** | 使用 `OCRBench` 公开图文样本（910B4 `30` 题，950PR 全集）经 OpenAI 多模态接口黑盒评测 | 实测得分与原始逐题记录归档；零解码崩溃、零显存泄漏 | **`[PASS]`** **`26 / 30` (`86.7%`)**，30/30 HTTP 200 |
| **T4.3 恶意图像防护** | 发送超大尺寸、损坏 PNG/JPEG 头与非白名单 URL | 服务端在像素分配前直接拒绝返回 `400`，进程存活且显存不变 | **`[PASS]`** 损坏 PNG / 非图 / `17 MiB` 超大载荷全返 `400`，恢复探测 `200 OK` |

#### T5：服务吞吐、前缀缓存、长稳混沌压测、加密加载与 C-ABI

| 子项 | 测试内容 | 强制合格线 | 910B4 实测结论 |
| :--- | :--- | :--- | :--- |
| **T5.1 PrefixCache 冷热 A/B** | 同一共享系统提示词连续发送冷启动与热命中请求，记录流式 TTFT 与 `GET /metrics` 命中计数 | 热命中 TTFT 较冷启动显著下降（目标 `>= 50%` 降幅），生成输出 100% 语义一致 | **`[PASS]`** TTFT `150.13s -> 1.73s (-98.85%, 86.8×)`（同问 100% 逐字一致）；换新提问 `1.66s (-98.90%, 90.6×)`，`reused_tokens = 11,694` |
| **T5.2 并发 SLA Goodput** | 运行 `tools/eval/run_t1_t5_suite.py t5-serve` 施加 `1 / 4 / 8` 并发（950PR 扩至 `16 / 32 / 64`）真实长短混合负载 | 完整输出 **TTFT（P50/P99）**、**TPOT**、**ITL（P99）**、**Output tok/s** 与 **Goodput**；请求成功率 `100%` | **`[PASS]`** `24/24` 成功（`0` 错误），`conc=1` TTFT P50 `1.44s` / `6.07 tok/s`，HBM `-0.77%` / VmRSS `+0.59%`，6/6 检查通过 |
| **T5.3 随机断连混沌压测 + `/metrics`** | 持续 `>= 10 分钟`（950PR 3 小时）多并发请求 + 25% 比例中途强断 TCP，每 30 秒采样 `npu-smi` HBM、进程 RSS 与 `GET /metrics` | **`0` 服务端错误 / `0` Panic / `0` 卡死**；压测结束后 HBM 与 Host RSS 回落至基线（漂移 **`< 2%`**）；Prometheus 指标计数与实际请求严格对齐 | **`[PASS]`** 连续 3 轮 600s（`> 30 min`，`121` 请求 `0` 错误）；稳态 600s 轮（`664.96s`，`32/9/0`）HBM 空闲漂移 `-0.25%`、VmRSS 漂移 `+0.08%`（`passed: true`）；`/metrics` 计数严格对齐 |
| **T5.4 加密权重与 C-ABI 嵌入** | ① 验证 `ChaCha20-Poly1305` 流式解密加载 `Qwen4`；② 用 ARM64 `libvelta_capi.so` 通过 Python `ctypes` 加载真实 `Qwen4-35B-A3B` 完成同步生成、流式输出与中途取消（`VELTA_ERR_CANCELLED = 9`） | 错密钥安全拒载；C-ABI 同步/流式/取消全通过且无内存泄漏 | **`[PASS]`** 全量 34 分片加密 `290.78s`，错密钥 `8.36s` 拒载，正确密钥纯内存解密输出 `391`；C-ABI 同步生成 `42`、流式取消返 `9`、释放后 HBM 归位 `2,917 MB` |

---

## 5. 验收交付物与收尾纪律

1. **原始证据落盘**：所有实测命令、权重仓库 commit/SHA、硬件与 CANN 版本、`npu-smi` 显存截图/日志、评测 JSON 摘要汇总写入 **`docs/BENCHMARK_QWEN4_910B4.md`**，并在本文档逐项回填 `[PASS]` / `[FAIL]` 及实测值。
2. **禁止隐瞒未达标项**：若任何子项未达合格线或因免费卡时限制中断，必须原样标为 `[FAIL]` 或 `[PARTIAL]` 并注明根因，严禁模糊表述为“已完成”。
3. **清理与停机**：验收完成后立即停止 GitCode 910B4 Notebook、清理 `scratch/` 临时文件、运行 `secret_audit.py` 确认零凭据残留，再提交 Git。
