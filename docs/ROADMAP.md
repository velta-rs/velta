# Velta — 单卡极限演进计划与权威评测验收标准

> **总目标**：在当前零硬件采购条件下，将 Velta 推进至**昇腾单卡物理能力极限（v1.0 完全体）**——以 `< 5 MiB` 纯 Rust、零 Python 单二进制，在免费 `Ascend 950PR (128GB)` 上满血运行 `Qwen4-35B-A3B`（全模态 + 原生 FP8/MXFP4 + MTP + 256K~1M 上下文 + 高并发）并突破单卡 `95B` 级大模型；同时在免费 `Ascend 910B4 (32GB)` 上实现单卡跑 `Qwen4`，并以统一模块架构支持新开源模型发布当天适配。
> **已达成基线（Phase-0 + Phase-1 + Stage A 910B4 实机验证完成）**：`velta-cann`（`36/36` CANN 9.2.1 算子）+ `velta-infer`（`3.64 MiB`，65/65 测试通过，全 Crate `#![forbid(unsafe_code)]`）+ `include/velta.h`。单卡 910B4 已实机跑通 `Qwen3.5-9B`（BF16 + 65/65 Graph + NZ 达 `525.1 / 34.3 tok/s`）、`Qwen3-8B-AWQ`（`610.2 / 56.0 tok/s`）、**`Qwen3-32B-AWQ`**（HBM `22.30 GiB`，RSS `2.32 GiB`，`20.3 tok/s`，10/10 精度，4 路并发 SSE + Tool Calling）、**`Qwen3-30B-A3B-GPTQ-Int4`**（6,144 专家 MoE，10/10 精度，双流锁页异步卸载较同步提速 `+6.5%`）、`Qwen3.5-0.8B` **32K 上下文 + 16K/32K NIAH 全召回**、120 秒 5 并发随机强断 0 错误零泄漏以及 `ChaCha20-Poly1305` 流式加密权重（详见 [BENCHMARK_910B4.md](BENCHMARK_910B4.md) 与 [SPEC.md](SPEC.md)）。

---

## 1. 当前免费算力池与极限终态

### 1.1 双卡免费资源分工

| 资源节点 | 规格与免费额度 | 核心分工 |
| :--- | :--- | :--- |
| **本机开发主机** | Windows 原生 Rust + Zig 交叉编译（6s 出 ARM64 单二进制） | 全部代码开发、Mock 单测、静态检查，**0 卡时消耗** |
| **GitCode 910B4** | 32GB HBM（可用 `29.49 GiB`），日常 `4C/8GB` 250h/月 + 按需切 `16C/64GB` + 100G 盘（2h 重置） | 老卡兼容、通用底座开发、日常回归、32GB 极限压缩与 64GB 锁页内存卸载验证 |
| **HiDevLab 950PR** | **128GB HBM**（~1.5 TB/s）、原生 FP8 1 PFLOPS / MXFP4 2 PFLOPS、**~100 卡时免费**（关机即停）、持久化盘、SSH 直连 | 950 原生算子摸底、`Qwen4` 全模态满血、百亿级单卡极限、256K~1M 上下文、高并发吞吐对比与连续拷机 |

### 1.2 单卡极限终态（v1.0 硬目标）

1. **模型规模极限**：950PR 单卡全常驻 `Qwen4-35B-A3B`（总参 ~56B，含视觉编码器与 20.5B PLE，支持 BF16 / 原生 FP8 / 原生 MXFP4）并跑通 `95B` 级大模型（如 `NemoChonk-Nano-95B-A7B` MXFP4/FP8）；910B4 单卡（32GB HBM + 64GB 锁页内存）流畅运行 `Qwen4-35B-A3B` W4A16。
2. **未来适配极限**：不改引擎调度核心，单靠 `< 300` 行模型装配代码实机跑通 **5 类跨代/跨厂架构**（稠密、混合线性、非千问 MoE、`Qwen4` 全模态大满贯、95B 超大 MoE）。
3. **性能与长文极限**：950PR 上靠原生 MXFP4/FP8 + 整网 `AclGraph` + 原生 MTP + 16~64 路真批量动态组批，单流目标冲击 `250~500+ tok/s`，高并发有效吞吐目标冲击 `2,000~5,000+ tok/s`，单卡上下文稳定支持 `256K~512K` 并实测冲击 `1M`。
4. **评测与交付极限**：全量通过社区公共权威评测套件（精度、多模态、长文、工具调用、SLA 吞吐与 3 小时拷机），交付 `< 5 MiB` 单二进制、流式加密权重、`libvelta.so` C-ABI，并公开发布 `velta-cann v0.1`。

---

## 2. 面向未来的 7 模块通用推理底座

大模型架构半年一迭代，引擎必须将“模型结构差异”彻底隔离为 **7 类可自由拼装的独立模块**，保证未来新模型发布当天只需编写极薄的配置与组装层：

```mermaid
flowchart LR
    In["文本/图像输入"] --> Emb["ExternalLookup"]
    Emb --> Mix["TokenMixer"]
    Mix --> Ch["ChannelMixer"]
    Ch --> State["LayerState池"]
    Ch --> Draft["DraftHead MTP"]
    Mix -.-> Pos["PosEmb"]
    Ch -.-> Op["OpBackend硬件层"]
```

| 模块 | 职责与当前已规划实现 | 面向未来的扩展价值 |
| :--- | :--- | :--- |
| **`TokenMixer`** | GQA / MLA / QSA 稀疏注意力 / Gated DeltaNet 按层混排 | 新型线性注意力、稀疏注意力按层插件化接入 |
| **`ChannelMixer`** | 稠密 FFN / MoE + 共享专家（`GroupedMatmul`） | 覆盖细粒度 256+ 专家路由与混合 FFN |
| **`ExternalLookup`** | PLE / Engram 外置大词表，自动按显存选 HBM 常驻或锁页内存查表 | 适配未来更大规模条件记忆表与检索增强层 |
| **`PosEmb`** | RoPE / Partial RoPE / mRoPE（多模态二维位置编码） | 统一纯文本长文外推与图像/视频空间编码 |
| **`LayerState`** | 统一池化管理 Paged KV（含 FP8 量化）、循环隐状态、QSA 块索引与前缀缓存 | 混合架构与长文并发共用一套显存调度器 |
| **`DraftHead`** | 原生 MTP 多步草稿生成与并行验证 | 无需外挂草稿模型即可让单流延迟倍增提速 |
| **`LinearWeight` + `OpBackend`** | 一套模型定义通吃 BF16 / W4A16 / 原生 FP8 / MXFP4 + `FractalNZ` | 昇腾 910B/950 单二进制自适应，预留 CUDA/Metal 后端接入点 |

---

## 3. 标准公共权威评测与验收体系（全文唯一定义）

所有阶段严禁靠主观问答样本自评，统一采用社区公认开源评测工具与公开数据集，通过 `velta serve` 标准 OpenAI 兼容接口（或离线校验工具）黑盒执行。各阶段只需引用编号 `T1`~`T5` 及阶段门槛。

### 3.1 五大权威评测矩阵

| 编号 | 评测维度 | 标准工具 | 权威公开数据集 / 方法 | 核心指标与通用合格红线 |
| :--- | :--- | :--- | :--- | :--- |
| **T1** | **数值与算子校准** | `tools/golden-diff` + 离线 PPL 脚本 | PyTorch 官方参考导出 `.vgold`；**`WikiText-2`** 困惑度（PPL）；Logits KL 散度 | BF16 逐层余弦 `>= 0.9995`、Top-1 **100%** 一致；4-bit/FP8 相对同模型 BF16 的 `WikiText-2` PPL 增幅 `< 1.5%`（FP8 `< 0.5%`） |
| **T2** | **综合能力、推理、代码与工具调用** | **`EvalScope`**（主） + **`lm-evaluation-harness`**（复核） | **`MMLU-Pro`**（综合学科）、**`GSM8K`** & **`AIME 2025`**（数学与长链推理）、**`GPQA-Diamond`**（博士级科学）、**`LiveCodeBench`**（防背题编程）、**`BFCL`**（伯克利函数调用榜） | BF16 得分与官方报告或同卡 `vLLM-Ascend` 差值在统计误差内（`<= 1.0%`）；量化版（W4A16 / FP8 / MXFP4）相对同引擎 BF16 掉点 **`< 1.0%`**（`BFCL` 语法合法率 `>= 99%`） |
| **T3** | **超长上下文真实理解** | **`RULER`** + **`LongBench`** + 标准 **NIAH** | **`RULER`**（多跳追踪、变量聚合、跨文档检索）；**`LongBench`**（中英双语真实长文）；**NIAH**（大海捞针全深度矩阵） | 目标长度（910B4 `32K~64K` / 950PR `128K~512K`）下 NIAH 召回 **`>= 99%`**；`RULER` 与 `LongBench` 得分相对官方/参考引擎偏差 `< 1.5%`；显存随上下文线性增长无突增 |
| **T4** | **多模态视觉理解（VLM）** | **`EvalScope`**（`ms-vlmeval` / **`VLMEvalKit`** 后端） | **`MMMU`**（多学科图文难题）、**`OCRBench`**（文字与版式识别）、**`DocVQA`**（文档图像问答）、**`MathVista`**（视觉数学推理） | 图像预处理 + ViT + 文本主干整体得分相对官方参考基线偏差 **`< 1.0%`**，支持多分辨率与多图输入零崩溃 |
| **T5** | **服务性能、SLA 吞吐与长稳混沌** | **`EvalScope perf`** / **`vLLM benchmark_serving.py`** / **`GenAI-Perf`** | **`ShareGPT`** 真实长尾多轮对话流量分布；参照 **`MLPerf Inference` Server 场景规则**施加泊松到达率与延迟红线；高并发随机断连混沌脚本 | 必须同时报告 **TTFT（P50/P99）**、**TPOT**、**ITL（P99）**、**Output tok/s** 与 **SLA 有效吞吐（Goodput，如 TTFT `< 2s` 且 TPOT `< 50ms`）**；长稳拷机期间 `npu-smi` HBM 与主机 RSS 曲线水平、**0 Panic / 0 显存泄漏** |

### 3.2 防作弊与可复现纪律

1. **确定性优先**：所有 T1/T2/T3/T4 精度评测统一锁死 `temperature=0`、`top_p=1.0` 与标准官方 Chat Template，禁止私改提示词、删题或手工筛选子集。
2. **同源对照**：每次量化或算子优化（`FractalNZ`、`AclGraph`、MTP、MXFP4）必须与同机器 BF16 或同卡 `vLLM-Ascend` 在同一版本权重、同一评测命令下正面对比。
3. **证据全归档**：每轮正式验收必须将权重 SHA256/版本号、硬件与 CANN 版本、完整执行命令与原始 JSON/CSV 成绩单写入 `docs/BENCHMARK_*.md`。

---

## 4. 六大阶段推进路线与严格逐阶段验收

### Stage A：910B4 老卡基座收口（GitCode 免费卡 · 0 消耗 950 卡时）— **工程交付与真机验证已完成**

- **已完成建设与 910B4 真机实证**（完整数据见 [BENCHMARK_910B4.md](BENCHMARK_910B4.md)）：
  1. [x] `FractalNZ` 预排布（`--nz`）+ 扩大 `AclGraph` 静态子图至 `AttnPre` + `GdnPre` + `MLP` + `Head`（最高 `129/129`）：`Qwen3.5-0.8B` Decode 提速至 `77.19 tok/s`（`+44.3%`），`Qwen3.5-9B` BF16 提速至 `525.06 / 34.28 tok/s`（Prefill `3.7x` / Decode `+31.8%`）。
  2. [x] 原生 AWQ / GPTQ / ModelSlim Safetensors 零二次量化直载：单卡 910B4 跑通 `Qwen3-8B-AWQ`（`56.02 tok/s`）与 **`Qwen3-32B-AWQ`**（HBM `22.30 GiB`，RSS `2.32 GiB`，`20.31 tok/s`，10/10 精度校验）。
  3. [x] 原生 `SparseMoe`（`aclnnMoeGatingTopKSoftmaxV2`）与双流锁页内存异步卸载：单卡跑通 **`Qwen3-30B-A3B-GPTQ-Int4`**（48 层 × 128 专家 = 6,144 专家，HBM `17.60 GiB`，10/10 精度；`--max-hbm-gib 16` 异步卸载 `9.88 tok/s` 较同步基线 `+6.5%`）。
  4. [x] 按需分配 `PagedKvCache`（`--paged-kv`）、`InflightTracker` 异步显存防释放修复（彻底消除 `S>=4096` `507035` 错误）、2~8 路交错 Continuous Batching、OpenAI Tool Calling、`ChaCha20-Poly1305` 流式加密权重（`velta encrypt` + `--key-env`）、`velta doctor --mxfp4` 及 `include/velta.h` C-ABI：实测 `Qwen3.5-0.8B` **32K 上下文（`4,562 tok/s` Prefill）+ 16K/32K NIAH 精准召回**，120 秒 5 并发随机强断 286 请求 `0` 错误且显存回落至基线。
- **留待自动化大榜补测（无代码阻塞，视机时安排）**：
  - [ ] 使用 `EvalScope` 在 `velta serve` 上跑全量公共基准（`GSM8K >= 300` 题、`MMLU-Pro >= 300` 题、`BFCL` 全集、`WikiText-2` PPL 及 60 分钟 `ShareGPT` 长稳压测，与 Stage B/F 统筹锁榜）。

---

### Stage B：HiDevLab 950PR 硬件与原生低精度摸底（预算：15 卡时）

- **建设内容**：
  1. 开通 HiDevLab 950PR，实机运行 `velta doctor` 与符号探测，确认 CANN 版本、128GB HBM 可用容量、SSH 与持久化存储路径，输出 `docs/CANN_950_ABI.md`。
  2. 在 `velta-cann` 中打通并实测 950 原生算子：`FP8 (E4M3/E5M2/HiFloat8)`、`MXFP4 (F4E2M1 + F8E8M0)` 动态量化融合算子（`AddRmsNormDynamicMxQuant`、`SwigluMxQuant`、`GroupedMatmulActivationQuantWeightNz`）、`FP32` 状态 `GatedDeltaRule` 与原生 `CausalConv1d`。
  3. 编写微基准标定 950PR 实测 HBM 带宽、BF16/FP8/MXFP4 GEMM 算力上限与整网 `AclGraph` 派发开销。
- **严格阶段验收**：
  - **T1**：全部新增 950 原生算子独立单测对齐 PyTorch/CPU 参考（BF16/FP32 余弦 `>= 0.9999`，FP8 `>= 0.999`，MXFP4 在块缩放容差内对齐），单算子零段错误、无隐藏精度回退。
  - **T5（硬件标定）**：产出 950PR 真实带宽/算力天花板基准表（作为后续所有阶段吞吐效率的分母），确认同一份 ARM64 `velta` 二进制在 `910B4` 与 `950PR` 上自动选路无须重编。

---

### Stage C：7 模块未来底座重构（GitCode 910B4 为主 + 950PR 10 卡时）

- **建设内容**：
  1. 按第 2 节完成 `TokenMixer / ChannelMixer / ExternalLookup / PosEmb / LayerState / DraftHead / LinearWeight+OpBackend` 七模块解耦。
  2. 统一 `LayerState` 支持 Paged KV（含 FP8 KV 压缩）、循环隐状态、QSA 稀疏块索引与前缀缓存（Prefix Caching）。
  3. 落地 `ExternalLookup` 双模式（950PR HBM 常驻 / 910B4 锁页内存按需查表）与原生 MTP 投机草稿调度器框架。
- **严格阶段验收**：
  - **架构约束**：现有 `Qwen3` / `Qwen3.5` / `Qwen3-MoE` 全部迁移至 7 模块组装，单模型定义文件严格 `< 300` 行；引擎核心调度层零模型名硬编码分支。
  - **T1 零回归**：迁移后 `Qwen3` / `Qwen3.5` / `Qwen3-MoE` 在 910B4 与 950PR 上 `golden-diff` 全部 `>= 0.9995` 且 Top-1 完全一致。
  - **T5 零退化**：迁移前后 `Qwen3.5-9B` Prefill/Decode 吞吐波动 `<= 2%`，Mock 单元测试覆盖全部 7 模块组合边界。

---

### Stage D：旗舰 `Qwen4-35B-A3B` 全模态满血 + 老卡单卡运行（预算：950PR 35 卡时 + 910B4 免费）

- **建设内容**：
  1. **核心推理**：实现 `Qwen4-35B-A3B` 全特性——Gated DeltaNet（950PR 用原生 FP32 状态，910B4 用 BF16）+ QSA 稀疏注意力 + 256 专家 MoE + 20.5B PLE + `reasoning_effort` + 原生 MTP 投机解码。
  2. **双卡形态**：
     - **950PR (128GB)**：全常驻运行 **BF16 / 原生 FP8 / 原生 MXFP4** 三档精度 + 整网 `AclGraph` + 原生视觉 ViT 编码器（多模态 VLM）+ KV 缓存 FP8 压缩。
     - **910B4 (32GB + 64GB RAM)**：35B MoE W4A16 常驻 32GB HBM（~20 GiB），20.5B PLE 驻留 64GB 锁页内存按 token 查表运行。
  3. **超长上下文冲顶**：结合 QSA 稀疏索引 + DeltaNet 恒定显存 + FP8 PagedKV，在 950PR 上将单卡实测上下文推至 `256K~512K` 并冲击 `1M`。
- **严格阶段验收**：
  - **T1**：`Qwen4-35B-A3B` 文本与视觉编码器逐层 `golden-diff` 余弦 `>= 0.9995`、Top-1 100% 一致；FP8 相对 BF16 `WikiText-2` PPL 增幅 `< 0.5%`，MXFP4 / W4A16 增幅 `< 1.5%`；MTP 开启后与关闭 MTP 在 `temperature=0` 下输出 **100% 逐 token 严格一致**（数学无损投机）。
  - **T2**：`EvalScope` 完整评测 `MMLU-Pro`、`GSM8K`、`AIME 2025`、`GPQA-Diamond`、`LiveCodeBench`、`BFCL`（含 `reasoning_effort` 不同档位），950PR BF16 与官方基线偏差 `<= 1.0%`，FP8/MXFP4/910B4-W4A16 相对 BF16 掉点 `< 1.0%`。
  - **T3**：950PR 上跑通 **`RULER`（64K/128K/256K）** + **`LongBench`** + **NIAH（256K~512K，冲击 1M）**，NIAH 召回 `>= 99%`，`RULER` 得分相对官方参考偏差 `< 1.5%`。
  - **T4**：`EvalScope (VLMEvalKit)` 跑通 **`MMMU`、`OCRBench`、`DocVQA`、`MathVista`**，得分相对官方基线偏差 `< 1.0%`。
  - **T5**：950PR 单流 MXFP4 + MTP 目标 `250~500+ tok/s`（MTP 实测加速比 `>= 1.6x`）；910B4 单卡 32GB 跑通 `Qwen4` 无 OOM 且可用速度流畅输出。

---

### Stage E：跨家族 1 天适配验证 + 百亿单卡极限 + 高并发同卡对测（预算：25 卡时）

- **建设内容**：
  1. **非千问跨厂实证**：在不改引擎核心调度代码的前提下，以 `< 300` 行胶水代码快速适配当前热门非千问 MoE 模型（如 `Nemotron-Cascade-3-30B-A3B`），验证底座通用性。
  2. **百亿单卡尺寸天花板**：在 950PR 128GB 上以原生 MXFP4（及 FP8）单卡跑通 `95B` 级大模型（如 `NemoChonk-Nano-95B-A7B`）。
  3. **高并发吞吐冲顶与正面对比**：完善 16~64 路真批量 Decode + Prefix Caching + Chunked Prefill，在同张 950PR 上与官方 **`vLLM-Ascend`** 运行完全相同的压测脚本，正面对比冷启动耗时、显存占用、单流速度与 SLA 有效吞吐。
- **严格阶段验收**：
  - **通用性**：新增跨厂模型代码 `< 300` 行，引擎核心 0 修改。
  - **T1 + T2**：跨厂 30B MoE 与单卡 95B 模型均通过 T1 数值校准与 T2 核心公开集（`GSM8K` + `MMLU-Pro`）验证，相对官方掉点 `< 1.0%`。
  - **T5（MLPerf 规范同卡对测）**：用 `vLLM benchmark_serving.py` / `EvalScope perf` 载入 **`ShareGPT`** 数据集，在 `1 / 4 / 16 / 32 / 64` 并发梯度下测出完整 **TTFT P50/P99、TPOT、ITL P99 与 SLA Goodput 曲线**；950PR 单卡 `Qwen4` 聚合吞吐目标达 `2,000~5,000+ tok/s`，并形成客观的 Velta vs `vLLM-Ascend` 对比表（含优劣势实话实说）。

---

### Stage F：权威总验、3 小时高并发拷机、真实 Agent 实战与开源发版（预算：15 卡时）

- **建设内容**：
  1. **商用安全与嵌入式终验**：全流程压测 `ChaCha20-Poly1305` 流式加密权重（验证磁盘与主机内存无明文落留、加载开销 `< 5%`）与 `libvelta.so` + `velta.h` C/C++/Python 进程内嵌入调用。
  2. **3 小时持久化长稳拷机**：在 HiDevLab 950PR 上运行连续 **3 小时**混合负载压测（`ShareGPT` 长短并发 + 多模态图片请求 + Tool Calling + 定时随机强断 TCP 连接）。
  3. **真实编程 Agent 端到端实战**：将 `velta serve`（承载 `Qwen4-35B-A3B`）直接接入主流开源编程 Agent（OpenCode / Cline），自动完成真实代码库多轮检索、定位 Bug、改代码并跑通单测。
  4. **开源与报告发布**：冻结全部基准数据，公开发布 **`velta-cann v0.1`**（Crates.io / GitCode / GitHub）与双卡（`910B4` + `950PR`）完整可复现技术白皮书及评测报告。
- **严格阶段验收**：
  - **T2/T3/T4 终版锁榜**：全部公开评测原始结果归档入库，任意第三方可按文档命令 100% 复现。
  - **T5 长稳终验**：连续 3 小时混合混沌压测 0 Panic、0 请求挂死、HBM 与主机 RSS 曲线水平波动 `< 2%`；Prometheus `/metrics` 指标完备。
  - **实战与交付验收**：二进制体积 `< 5 MiB`、冷启动加载 `< 15s`（FP8/MXFP4 预排布缓存）、编程 Agent 独立完成端到端任务通过验证。

---

## 5. HiDevLab 950PR 100 卡时精确预算账

严守**本机写码编译、910B4 磨逻辑、950PR 跑完即关机**原则，100 卡时分配如下：

| 阶段 | 950PR 预算 | 关键产出 |
| :--- | :---: | :--- |
| Stage A（910B4 基座收口） | **0 卡时** | 全部在 GitCode 免费 910B4 完成 |
| Stage B（950PR 摸底） | **15 卡时** | 950 原生 FP8/MXFP4/FP32-DeltaNet 算子验证与带宽基线 |
| Stage C（7 模块底座复验） | **10 卡时** | 950PR 回归验证（主体重构在 910B4 完成） |
| Stage D（Qwen4 全模态满血） | **35 卡时** | FP8/MXFP4 + MTP + 视觉 + 256K~1M 上下文 + T1~T4 验收 |
| Stage E（跨厂 + 95B + 并发对测） | **25 卡时** | 30B 跨厂 + 95B 单卡 + `ShareGPT` 对比 `vLLM-Ascend` |
| Stage F（拷机 + Agent + 发版） | **15 卡时** | 3 小时混沌拷机 + 加密/C-ABI + Agent 实战 + 锁榜归档 |
| **合计** | **100 卡时** | **零浪费打满免费算力上限** |

---

## 6. 当前零采购条件的物理硬边界（明确不做）

1. **多卡分布式并行（TP / EP / HCCL / UB 超节点）**：无免费多卡互联机时，单卡装不下 `700B+` 巨型模型（如 `DeepSeek-V4.1-Flash`）；仅在后端接口保留通信抽象口，不写无真机验证的分布式代码。
2. **`950DT`（4.0 TB/s）真机跑分**：HiDevLab 免费档提供 `950PR`（~1.5 TB/s），无法直接测 950DT 峰值；但同一份二进制与原生 MXFP4/FP8 路径可直接迁移至 950DT 吃满带宽。
3. **7×24 小时周级线上高可用压测**：100 卡时上限覆盖 3 小时高强度混沌拷机，周级连续挂机留待未来包月算力或客户现场机房执行。
4. **CUDA / Metal 真机适配**：保持 `OpBackend` 硬件无关设计，但现阶段集中全部精力把昇腾单卡做到业界一流，不分散战线。
