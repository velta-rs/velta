# Velta — 架构基线与真机演进规格

> **定位**：面向华为昇腾单卡（910B / 950PR / 310P）优先、兼容多架构多模型的纯 Rust、零 Python、单二进制推理引擎与安全 CANN 运行时库。
> **原则**：接口面向多模型与硬件演进，实现保持克制；硬件与算子边界以实机验证为准，不堆未验证的代码与重资产定制核。

---

## 1. 核心目标与工程边界

### 1.1 解决的真实痛点
1. **单卡跑超显存大模型降本**：采用敏感层高精度保护的规整按组 4-bit 量化（**AWQ / GPTQ / ModelSlim W4A16 与 CANN 原生 MXFP4 Safetensors**，1:1 直通昇腾 `aclnnWeightQuantBatchMatmulV3 / Nz`）+ CPU/NPU 异步流水线卸载（如外部大词表与冷专家），把原本需要双卡 64GB 的主流大模型压进单张 32GB/64GB 昇腾 910B。
2. **多模型统一架构**：避免单模型硬编码或 C++/Python 拼凑维护债务，用 Rust 强类型 Trait 组合统一支持标准 Transformer、混合线性注意力（Gated DeltaNet）、稀疏 MoE、外部词表卸载与循环深度模型（Looped Transformer）。
3. **纯 Rust 生产交付能力**：3～5 MB 单二进制、零 Python 依赖、秒级冷启动、预留流式内存解密 Hook 保护私有微调权重，并支持 C-ABI 嵌入式集成。
4. **独立开源生态底座**：底层安全封装 `velta-cann` 保持零重依赖，可独立发布至 Crates.io 供昇腾 Rust 生态复用。

### 1.2 明确不做什么
- **不做训练**（无 Autograd / 反向传播），只做推理。
- **不造通用 YAML 图编译器或自定义 DSL**，用 Rust 强类型 Trait 组合模型。
- **前期不做多机多卡集群并行**（不做 HCCL / TP8），专注单机单卡；仅在后端接口保留扩展口。
- **不把 GGUF `Q4_K_M` 作为主量化格式，也不为其手写昇腾片上反量化核**：GGUF `Q4_K` 为面向 CPU/CUDA 的嵌套超块结构，与昇腾 DaVinci Cube 和 CANN 9.2.1 规整按组 INT4/FP4 硬件不匹配；加载期二次转码既叠加精度损失又拖慢冷启动，手写 Ascend C 定制核则维护成本高。4-bit 主路径统一采用 **AWQ / GPTQ / ModelSlim / MXFP4 Safetensors**（零转码直通硬件、校准精度高、体积同样紧凑），辅以 BF16 权重按需本地量化缓存 `.velta-w4`。
- **不从零手写已有官方算子覆盖的计算核**：实测 CANN 9.2.1 已内置 `aclnnChunkGatedDeltaRule`、`aclnnRecurrentGatedDeltaRule`、`aclnnWeightQuantBatchMatmulV2/V3/Nz` 与 `aclnnGroupedMatmul(V1~V5/Nz)`，优先直调官方 ACLNN，仅在实测定位明确瓶颈时再写针对性定制核。

---

## 2. 模块架构（3 Crate + 工具集 + C 头文件，引擎内部 7 模块解耦）

保持极简 Crate 边界（`velta-cann` 独占底层 CANN FFI、`velta-infer` 全 Crate `#![forbid(unsafe_code)]`、`velta-capi` 独占 C-ABI 动态库导出），当前已完成 **6 套跨家族架构**（`Qwen3` / `Qwen3.5` / `Qwen3-MoE` / `Qwen4-MoE` / `Nemotron-H` / `Llama`）与 Stage A–F 全量架构落地：

```text
velta/
├── Cargo.toml
├── include/
│   └── velta.h                  # C99/C++ 嵌入式接口头文件（匹配 libvelta_capi.so）
├── crates/
│   ├── velta-cann/              # [底层 CANN 运行时，unsafe 严格隔离在 ffi/，其余 #[forbid(unsafe_code)]]
│   │   └── src/
│   │       ├── ffi/             # libloading 动态加载三库 + aclrtGetSocName + 950PR 可选符号探测
│   │       ├── runtime.rs       # RAII 设备/流/事件、DeviceBuffer::is_unique、HardwareProfile/SocFamily、异步锁页 DMA
│   │       ├── arena.rs         # WeightArena（256B 对齐）与 WorkspaceArena（推理期零分配）
│   │       ├── aclnn.rs         # 两阶段调用封装与 36 个实测算子（含 FractalNZ / MoE / PagedAttention / F8E4M3FN）
│   │       └── graph.rs         # 静态子图 AclGraph（aclmdlRI*）捕获、重放与隔离冻结池
│   ├── velta-infer/             # [全 Crate #![forbid(unsafe_code)]，7 模块解耦]
│   │   └── src/
│   │       ├── core/            # Tensor(BF16/F8E4M3FN/MXFP4)、OpBackend、InflightTracker、双流异步卸载 offload.rs
│   │       ├── weights/         # 流式 Safetensors、原生 AWQ/GPTQ/ModelSlim/FP8/MXFP4、W4A16 缓存、ChaCha20-Poly1305
│   │       ├── state/           # 统一 LayerState(Paged/QuantizedPaged/Recurrent/Mamba2/QSA) + PrefixCache
│   │       ├── primitives/      # TokenMixer / ChannelMixer / ExternalLookup(PLE) / PosEmb(YaRN/Llama3/MRoPE) / DraftHead(MTP) / Norm / Depth
│   │       ├── vision/          # 纯 Rust PNG/JPEG/Base64 防炸弹解码、LayerNorm ViT、PatchMerger、3D MRoPE
│   │       ├── archs/           # 通用 UnifiedModel + 6 个 <250 行装配器（qwen3 / qwen3_5 / qwen3_moe / qwen4 / nemotron_h / llama）
│   │       └── serve/           # BPE 分词、64 路并发/PrefixCache/reasoning_effort/多模态、Prometheus /metrics、microbench、eval-ppl
│   └── velta-capi/              # [独立 C-ABI 动态库，产出 libvelta_capi.so / velta_capi.dll，全入口 catch_unwind]
└── tools/
    ├── golden-diff/             # PyTorch 逐层黄金张量导出（.vgold）
    ├── eval/run_t1_t5_suite.py  # T1–T5 零依赖权威评测与 SLA/混沌压测脚本
    ├── probe_950_abi.sh         # HiDevLab 950PR 到卡一键 ABI 采集脚本
    ├── verify_950pr.sh          # 950PR Stage B–F 一键回归编排脚本
    └── test_capi.py             # Python ctypes 跨线程/流式取消 C-ABI 验证脚本
```

### 经 910B4 真机验证的 5 条底层红线（已固化至代码）
1. **信号安全与三库动态加载**：`dlopen` 前必须先设 `ASCEND_COREDUMP_SIGNAL=none`，并在 Unix 上以 `RTLD_NOW | RTLD_GLOBAL` 按序加载 `libascendcl.so` → `libnnopbase.so`（`aclCreateTensor` 实际导出在此库）→ `libopapi.so`；`aclInit` 按进程仅执行一次，避免 `aclFinalize` 后无法重入。
2. **原生规整按组量化直通（AWQ / GPTQ / ModelSlim / MXFP4）**：线性层权重要求 `group_size = 0` 或 `32` 的正整数倍、`N` 为偶数（`I4`），敏感层（`embed_tokens`、`lm_head`、`norm`、`q_norm`、`k_norm`、`conv1d`、`gate`、`A_log`、`dt_bias`）默认保持高精度；直通 `aclnnWeightQuantBatchMatmulV3 / Nz`，彻底避开 GGUF 二次量化。
3. **8GB 宿主机防 OOM 流式加载**：低内存容器（如 4vCPU / 8GB RAM）严禁整文件读入或不受控 `mmap` 撑爆页缓存；按张量 `File::seek + read_exact` 流式读取并按 16 MiB 分条转置 H2D，实测 19.33 GB `Qwen3.5-9B` 峰值宿主机 RSS 仅 `2.56 GiB`。
4. **异步显存安全与 `AclGraph` 隔离池**：所有推理期临时显存挂入 `InflightTracker`，仅在 `stream.synchronize()` 后释放调用方已释放（`DeviceBuffer::is_unique()`）的缓冲，仍在调用栈上的张量持续保活，彻底根治长上下文（`S >= 4096`）SMMU 提前释放错误（Ascend `507035`）；`AclGraph` 覆盖全层静态 Decode 子图（`AttnPre` + `GdnPre` + `MLP` + `Head`，最高 `129/129`），捕获前预分配独立 `CapturePool` 并永久冻结 `graph_workspace` 与 `graph_rstd`，捕获期零 `aclrtMalloc`。
5. **CANN 9.2.1 在 910B4 上的真实算子边界**（详见 [docs/CANN_921_ABI.md](CANN_921_ABI.md)）：
   - `aclnnPromptFlashAttentionV3`：常驻 `[2048, 2048]` 上三角 `U8` 因果掩码并配 `sparseMode=3`，实测直通 `S = 32,768`。
   - `aclnnChunkGatedDeltaRule` / `aclnnRecurrentGatedDeltaRule`：910B4 要求状态为 `BF16`（`FP32` 状态仅 Ascend 950 支持），序列长/索引须为 `I32`，`beta` 为 `BF16`，`g` 为 `F32`。
   - `aclnnCausalConv1dFn` / `aclnnCausalConv1dUpdate`：CANN 9.2.1 在 910B4 未内置预编译二进制（`561112/561002`），由纯 NPU Vector 核 4-tap 算子链替代，零 CPU 往返。
   - `aclnnTransMatmulWeight` 与 `MXFP4`：`TransMatmulWeight` 支持 `BF16/F16/I8`（不接受 `I4/F32`）；`MXFP4`（`F4E2M1`/`F8E8M0`）在 910B4 返回 `161002`（需 Ascend 950+）。

---

## 3. Phase-0 真机验证归档（6/6 PASS）

| 核验项 | 目标标准 | 实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| **本机交叉编译工具链** | 免云端重编，本机直出目标 Linux 单二进制 | Windows 原生 `rustc 1.99.1` + `zig 0.17.1` + `cargo-zigbuild 0.25.1`（指定 `glibc 2.28`），跳过 WSL2 Ubuntu 零内存开销 | [x] |
| **云端硬件与架构** | 明确架构与真实可用 HBM | GitCode 4 核免费档：`aarch64` 鲲鹏 / `Ubuntu 22.04.5` / `GLIBC 2.35`；`Ascend 910B4` HBM `32768 MB`（可用 `29.49 GiB`） | [x] |
| **实际 CANN 版本与库路径** | 确认版本及动态库路径 | `CANN 9.2.1`（`/usr/local/Ascend/cann-9.2.1/aarch64-linux/lib64/{libascendcl.so,libnnopbase.so,libopapi.so}`） | [x] |
| **核心 ACLNN 符号审计** | 确认主干推理算子齐全 | `30/30` 实测可用，涵盖 `Mm`、`RmsNorm`、`RoPE`、`FlashAttention`、`WeightQuantBatchMatmulV2/V3/Nz`、`Chunk/RecurrentGatedDeltaRule`、`GroupedMatmul` 与 `aclmdlRI*` | [x] |
| **动态加载与首算子对齐** | 零段错误且 `aclnnMm` 余弦 `>= 0.9995` | 设 `ASCEND_COREDUMP_SIGNAL=none` 完整跑通并正常退出；BF16 `aclnnMm` `cosine=0.999999` | [x] |
| **快速验证回路** | 单轮编译→上传→运行 `< 2` 分钟 | 本地 `cargo zigbuild` `~6s` + 拉取与运行 `< 25s`，单轮约 `27 秒` | [x] |

---

## 4. 分阶段路线与验收入口

- **Phase 0 + Phase 1 + Stage A–F（全部代码架构与 910B4 真机验收完成；950PR 实测待卡到位一键执行）**
  - [x] `velta-cann` + `velta-infer` + `velta-capi` + T1–T5 评测工具全量通过双人独立审查（0 P0 / 0 P1），**128/128** 测试全绿 + 0 Clippy 警告，`velta` 单二进制 **`4.33 MiB`**，`libvelta_capi.so` **`3.10 MiB`**。
  - [x] **7 模块底座 + 6 套 `< 250` 行模型装配**：`Qwen3`、`Qwen3.5`（含 VLM）、`Qwen3-MoE`、`Qwen4-MoE`（QSA + PLE + MTP + VLM）、`Nemotron-H`（Mamba-2 + ReLU² MoE）、`Llama`（实机 910B4 跑通 `SmolLM2-360M` `142.39 tok/s`）。
  - [x] **910B4 极限实测**：`velta microbench` 标定 `650 GB/s` HBM / `240.8 TFLOPS` BF16 / `8.54 us` Graph；单卡跑通 `Qwen3-32B-AWQ`（10/10）、`Qwen3-30B-A3B` 6,144 专家 MoE + 异步卸载（10/10、`+6.5%`）、**64K 分块 Prefill**（`5.04 GiB`）、16K/32K NIAH 全召回、120s 混沌压测 0 错误、`ChaCha20-Poly1305` 加密、Prometheus `/metrics` 及 ARM64 `libvelta_capi.so` 真机 NPU `ctypes` 调用。详细报表见 [BENCHMARK_910B4.md](BENCHMARK_910B4.md)。
- **后续单卡极限演进计划（Stage A ~ Stage F）与标准公共权威评测体系（T1 ~ T5）**：统一维护于 [ROADMAP.md](ROADMAP.md)，涵盖 `910B4 (32GB)` + `950PR (128GB)` 双免费算力池分工、7 模块未来底座、`Qwen4-35B-A3B` 全模态满血、百亿级单卡运行及 `EvalScope` / `lm-evaluation-harness` / `RULER` / `VLMEvalKit` / `ShareGPT` + `MLPerf` 规范验收标准。
