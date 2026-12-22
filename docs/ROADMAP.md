# Velta — 单卡极限演进计划与权威评测验收标准

> **总目标**：在当前零硬件采购条件下，将 Velta 推进至**昇腾单卡物理能力极限（v1.0 完全体）**——以 `< 5 MiB` 纯 Rust、零 Python 单二进制，在免费 `Ascend 950PR (128GB)` 上满血运行 `Qwen4-35B-A3B`（全模态 + 原生 FP8/MXFP4 + MTP + 256K~1M 上下文 + 高并发）并突破单卡 `95B` 级大模型；同时在免费 `Ascend 910B4 (32GB)` 上实现单卡跑 `Qwen4`，并以统一模块架构支持新开源模型发布当天适配。
> **当前基线（Stage A–F 在 910B4 上已全面完成真机验证，含 `Qwen4-35B-A3B` 全量 T1–T5 完整验收；950PR 待卡）**：
> `velta-cann`（`36/36` 算子 + 950PR 自动探测）+ `velta-infer`（**`4.6 MiB`**，**142/142** 测试通过，全 Crate `#![forbid(unsafe_code)]`）+ `velta-capi`（**`3.2 MiB`** `libvelta_capi.so` + `include/velta.h`）。910B4 真机已完成 **`Qwen4-35B-A3B-W4A16-FP8PLE`**（45.72 GB，10,240 专家全常驻 + 128 分片 `DiskMapped` FP8 PLE 仅 `1.44 GiB` RSS）全量 T1–T5 验收（GSM8K **`96.0%`**、MMLU-Pro **`67.0%`**、BFCL **`100.0%`**、4K–64K NIAH **`12/12`**、OCRBench **`86.7%`**、PrefixCache TTFT **`-98.9%`**、3 轮 600s 混沌压测 `0` 错误且稳态 HBM `-0.25%` / RSS `+0.08%`、全量 AEAD 加密与 ARM64 C-ABI 实测通过，详见 [BENCHMARK_QWEN4_910B4.md](BENCHMARK_QWEN4_910B4.md) 与 [ACCEPTANCE_QWEN4.md](ACCEPTANCE_QWEN4.md)），以及前期多模型基座验证（见 [BENCHMARK_910B4.md](BENCHMARK_910B4.md)）。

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

### Stage B：HiDevLab 950PR 硬件与原生低精度摸底（预算：15 卡时）— **代码与探测脚本已预置（950PR 待卡实测）**

- **已完成代码与 910B4 实测验证**：
  1. [x] `velta-cann` 新增 `DType::F8E4M3FN`、`SocFamily` / `HardwareProfile` 自动探测、6 项 950PR 可选 `dlsym` 探针（零臆造未核验 C 签名）及 Crates.io 发布元信息；`velta doctor --probe-950` 在 910B4 实测零误报。
  2. [x] `velta-infer` 完成精确 FP8 E4M3FN（128×128 块缩放）与 OCP MXFP4（E2M1 + E8M0 向上取整缩放）编解码、零二次量化直载与双代自动选路（`950PR` 自动走 `FP32` DeltaNet、`910B4` 自动走 `BF16`）。
  3. [x] 落地 `velta microbench`（910B4 实测 HBM `650.02 GB/s` / BF16 `240.83 TFLOPS` / W4A16 Decode `287.81 GB/s` / AclGraph `8.54 us`）、`velta eval-ppl`（实测 BF16 `3.4036` vs W4A16 `3.6592`）、`tools/probe_950_abi.sh` 与 `tools/verify_950pr.sh`。
- **待 950PR 到卡执行**：
  - [ ] 在 HiDevLab 950PR 上一键运行 `tools/probe_950_abi.sh` 产出 `docs/CANN_950_ABI.md`，根据实机头文件接入原生 FP8 / MXFP4 动态融合算子并跑 `velta microbench` 标定 950PR 带宽上限。

---

### Stage C：7 模块未来底座重构（GitCode 910B4 为主 + 950PR 10 卡时）— **代码、审查与 910B4 验证全部完成**

- **已完成建设与验证**：
  1. [x] 完整落地 7 模块解耦：`TokenMixer`（GQA / GatedDeltaNet / QSA / Mamba-2 / MLA）、`ChannelMixer`（SwiGLU / ReLU² / SparseMoe + Shared Expert + 共享专家缩放门 + 无辅助损失路由偏置）、`ExternalLookup`（PLE HBM / 锁页内存双模式逐位一致）、`PosEmb`（RoPE / Linear / YaRN / Llama3 / 交错 3D MRoPE）、`LayerState`（Contiguous / Paged / FP8 & I8 QuantizedPaged / Recurrent / Mamba2 / QSA）、`MtpDraftHead`（无损贪心与拒绝采样投机验证，100% 逐 token 一致）、`UnifiedModel`。
  2. [x] 现有 `qwen3.rs`（`137` 行）、`qwen3_5.rs`（`175` 行）、`qwen3_moe.rs`（`244` 行）全部迁移至 `UnifiedModel`，严格 `< 300` 行，引擎核心 0 模型硬编码分支。
  3. [x] 落地 `PrefixCache`（块哈希 + 共享系统/历史前缀缓存）、分块 Prefill（910B4 实测 **`64K` 上下文 `4,172 tok/s`，HBM 仅 `5.04 GiB`**）与 `--kv-dtype fp8|i8` 量化 PagedKV。
- **待 950PR 到卡执行**：
  - [ ] 在 950PR 上跑 Stage C 回归验证并补齐原生 NPU FP8 KV 反量化核。

---

### Stage D：旗舰 `Qwen4-35B-A3B` 全模态满血 + 老卡单卡运行（预算：950PR 35 卡时 + 910B4 免费）— **910B4 全量 T1–T5 实机验收已完成（20/21 PASS，T1.3 PARTIAL，详见 [BENCHMARK_QWEN4_910B4.md](BENCHMARK_QWEN4_910B4.md)）；950PR 待卡**

- **已完成建设与 910B4 真机全量验收**：
  1. [x] 纯 Rust 零 Python 多模态视觉管线 `vision/mod.rs`（PNG/JPEG/Base64 防炸弹解码、`LayerNorm` + 二维 `align_corners=True` 双线性 `pos_embed` 插值 + 2D 轴向 RoPE + 100% NPU 双向注意力 + `PatchMerger` + 3D `MRoPE` + `ModelState::rope_delta`）。
  2. [x] 服务端完整对齐官方 `Qwen4` `chat_template.jinja`（OpenAI `reasoning_effort` 四档与 `max_tokens` 留白保护、原生 XML/JSON `<tool_call>` 解析与 `tool_choice` 强制引导、多模态 `content` 数组）。
  3. [x] 按官方 `modeling_qwen4_moe.py` 与 `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` 真实权重落地 4 路 Hyper-Connections、128 分片 FP8 PLE（`DiskMapped` / `PinnedHost` / `HbmResident`）、GDN `sigmoid` 输出门、QSA 压缩组索引器、K-major 批量 MoE 归约（Prefill 提速 `5.5×–7.3×`）与 4 路 MoE MTP，通过 CPU FP32（`1.000000`）与 910B4 BF16（`>= 0.999552`）逐层黄金校准及双审 `0 P0 / 0 P1`。
  4. [x] 在 GitCode 910B4（`16C / 64GB RAM / 100GB 盘`）上完成 `Qwen4-35B-A3B` 全量 T1–T5 实机验收（GSM8K `96.0%`、MMLU-Pro `67.0%`、BFCL `100.0%`、4K–64K NIAH `12/12`、LongBench `65.0%`、OCRBench `86.7%`、PrefixCache `-98.9%`、600s 混沌压测 `passed: true`、全量 AEAD 加密与 ARM64 C-ABI 实测通过）。
- **待 950PR 到卡执行**：
  - [ ] 在 950PR 128GB 上复测官方 `Qwen/Qwen4-35B-A3B-FP8` / `BF16` 全常驻（含 `--ple-mode hbm`）与 `128K~512K` 上下文。

---

### Stage E：跨家族 1 天适配验证 + 百亿单卡极限 + 高并发同卡对测（预算：25 卡时）— **代码、910B4 跨家族实测与 T1–T5 套件已完成（95B & vLLM 对测待 950PR 卡）**

- **已完成代码与 910B4 实测**：
  1. [x] **非千问跨家族 `< 250` 行适配（引擎核心 0 修改）**：新增 `archs/nemotron_h.rs`（`219` 行，解析 `hybrid_override_pattern` `M/* /E/-` + Mamba-2 + ReLU² + 复数 `shared_experts`）与 `archs/llama.rs`（`139` 行，支持 `Llama-3.1/3.2` 波长 RoPE 与 `Llama/Mistral`）。
  2. [x] **910B4 跨家族真机验证**：直接加载真实 HuggingFace `SmolLM2-360M-Instruct`（`LlamaForCausalLM`），首次即达 `65/65` AclGraph + FractalNZ，Prefill **`725.20 tok/s`** / Decode **`142.39 tok/s`**，HBM 仅 `1.67 GiB`。
  3. [x] 服务端并发上限提升至 **`64` 路**，接入跨请求 `PrefixCache`、`stream_options.include_usage`、优雅停机及零依赖 T1–T5 评测脚本 `tools/eval/run_t1_t5_suite.py`（9/9 自测 + 910B4 `t5-serve` 实测 `55` 成功 / `17` 强断 / `0` 错误）。
- **待 950PR 到卡执行**：
  - [ ] 在 950PR 128GB 上实测 `Nemotron-Cascade-3-30B-A3B` 与 `95B` 级模型，并与同卡 `vLLM-Ascend` 跑完 `ShareGPT` `1/4/16/32/64` 并发 SLA Goodput 正面对测。

---

### Stage F：权威总验、3 小时高并发拷机、真实 Agent 实战与开源发版（预算：15 卡时）— **C-ABI / Prometheus / 打包就绪（3h 拷机与发版待 950PR 锁榜）**

- **已完成代码与 910B4 真机验证**：
  1. [x] 独立 C-ABI 动态库 `crates/velta-capi`（**`3.10 MiB` `libvelta_capi.so`**，100% 实现 `include/velta.h`），910B4 真机实测 Python `ctypes` 直连 NPU 加载 `SmolLM2` 完成同步生成、流式回调及提前取消（`VELTA_ERR_CANCELLED = 9`）。
  2. [x] `GET /metrics` 完整输出 Prometheus `0.0.4` 指标（请求计数、TTFT/TPOT 直方图、前缀缓存命中、实时 HBM 字节），且零未绑定线程 CANN 调用风险；二进制体积 **`4.8 MiB`**（满足 `< 5 MiB`）；`velta-cann v0.1` 通过 `cargo package --list` 打包清单检查。
  3. [x] **910B4 单卡极限性能推进实测通过（`dbd7297`）**：融合 `gate_up_proj` + 单核 `aclnnSwiGlu` + 四流超连接 `81/81` `AclGraph` + NPU 端 `linear_nt` QSA 打分 + 单核带步长 Partial RoPE + 真 `B > 1` 连续批解码 + `aclnnGroupedMatmulV4 (W4A16 ND)` 三核 MoE，使 `Qwen4-35B-A3B` 单路 Decode 升至 **`17.03 tok/s`**（`2.52×`）、64K Decode 升至 **`9.05 tok/s`**（`3.27×`）、4K Prefill 升至 **`767.65 tok/s`**（`2.51×`）、16 路并发总吞吐升至 **`25.97 tok/s`**（`4.29×`，`16/16` 数学一致、`GSM8K 19/20`、`BFCL 20/20`、`0` 报错，详情见 [docs/BENCHMARK_QWEN4_910B4.md](BENCHMARK_QWEN4_910B4.md) 第 4 节）。
- **待 950PR 到卡执行**：
  - [ ] 在 HiDevLab 950PR 上运行 `tools/verify_950pr.sh` 完成 3 小时持久化混沌拷机、编程 Agent（OpenCode / Cline）端到端实战与最终公开榜数据冻结发版。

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
