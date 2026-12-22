# Velta — 路线 C 架构基线与模块边界规格

> **战略定位（路线 C）**：将 `crates/velta-cann` 打造成面向 Rust AI 生态的华为昇腾 CANN 公共基础库（独立发布 Crates.io + 独立诊断 CLI `velta-doctor`），按 **Phase 1 `velta-cann` → Phase 2 `huggingface/candle` → Phase 3 `EricLBuehler/mistral.rs` → Phase 4 `tracel-ai/burn`（`burn-cann`）** 顺序接入三大上游 Rust AI 框架。
> **收敛边界**：`crates/velta-infer` 与 `crates/velta-capi` 不再追逐冷门新模型，保留已验通的 6 套跨家族主干，聚焦“政企断网密态权重加载（磁盘密文、仅内存解密）+ `< 4 MiB` 嵌入式 C-ABI `.so`”差异化能力。

---

## 1. 核心目标与工程边界

### 1.1 路线 C 四项核心目标
1. **独立开源昇腾公共库（`crates/velta-cann` + `velta-doctor`）**：运行时 `dlopen`（编译期零 Ascend SDK 依赖）、免 `set_env.sh` 自动寻库、Tier-1 通用张量 ACLNN 算子、Tier-2 大模型融合 ACLNN 算子（W4A16 / MoE `GroupedMatmulV4` / Paged FlashAttention / `SwiGlu`）、`AclGraph`、`FractalNZ` 及 `910B · 310P · 950PR` 硬件画像。
2. **三大上游 Rust AI 框架逐阶段接入**：
   - `huggingface/candle`：极薄 `cann_backend` 胶水层（真机跑通文本生成 + Embedding + Whisper，提上游 PR + `[patch.crates-io]`）；
   - `EricLBuehler/mistral.rs`：复用 `candle` 昇腾后端 + 直通 `velta-cann` Tier-2 算子，真机验证单二进制 OpenAI 服务并提 PR；
   - `tracel-ai/burn`：独立外置 crate `burn-cann`（不改上游仓库源码，直发 Crates.io），真机验证推理与 Autodiff 反向训练精度。
3. **单卡高性价比量化与卸载能力保留**：敏感层高精度保护的规整按组 4-bit 量化（**AWQ / GPTQ / ModelSlim W4A16 与 CANN 原生 MXFP4 Safetensors**，直通 `aclnnWeightQuantBatchMatmulV3 / Nz` 与 `aclnnGroupedMatmulV4`）+ CPU/NPU 双流异步卸载与磁盘分片直读，把超大模型压进单张 32GB/64GB 昇腾 910B。
4. **政企与嵌入式差异化交付**：`velta-infer` 与 `velta-capi` 保留现有主干，主打 `ChaCha20-Poly1305` 磁盘密文流式内存解密与 `< 4 MiB` 零 Python C-ABI 动态库。

### 1.2 明确不做什么
- **不在 `velta-infer` 内追逐冷门新模型或实现训练**：`velta-infer` 专注推理与差异化交付；训练/反向传播能力统一由 Phase 4 的外置 `burn-cann` 复用 `velta-cann` Tier-1 算子承接。
- **不造通用 YAML 图编译器或自定义 DSL**。
- **前期不做多机多卡集群并行**（不做 HCCL / TP8），专注单机单卡；仅保留接口扩展点。
- **不把 GGUF `Q4_K_M` 作为主量化格式，也不为其手写昇腾片上反量化核**：4-bit 主路径统一采用 **AWQ / GPTQ / ModelSlim / MXFP4 Safetensors**（零转码直通硬件）。
- **不从零手写已有官方算子覆盖的计算核**：优先直调官方 ACLNN，且所有新增算子须先在真机头文件与 `libopapi.so` 核验签名后再编码（详见 [CANDLE_BACKEND_GAP.md](CANDLE_BACKEND_GAP.md)）。

---

## 2. 模块架构与分工边界

保持极简 Crate 边界：`velta-cann` 独占底层 CANN FFI（`unsafe` 严格隔离在 `src/ffi/`，其余 `#[forbid(unsafe_code)]`），`velta-infer` 全 Crate `#![forbid(unsafe_code)]`，`velta-capi` 独占 C-ABI 动态库导出（全入口 `catch_unwind`）：

```text
velta/
├── Cargo.toml
├── include/
│   └── velta.h                  # C99/C++ 嵌入式接口头文件（匹配 libvelta_capi.so）
├── crates/
│   ├── velta-cann/              # [对外独立开源主干，目标 Crates.io + 独立 velta-doctor CLI]
│   │   └── src/
│   │       ├── ffi/             # libloading 动态加载三库 + aclrtGetSocName + 950PR 可选符号探测
│   │       ├── runtime.rs       # RAII 设备/流/事件、DeviceBuffer::is_unique、HardwareProfile/SocFamily、异步锁页 DMA
│   │       ├── arena.rs         # WeightArena（256B 对齐）与 WorkspaceArena（稳态零分配）
│   │       ├── aclnn.rs         # 两阶段调用封装与 38 个实测算子（Phase 1 补齐 Tier-1 通用张量层）
│   │       ├── graph.rs         # 静态子图 AclGraph（aclmdlRI*）捕获、重放与隔离冻结池
│   │       └── bin/             # [Phase 1 新增] 独立诊断工具 velta-doctor
│   ├── velta-infer/             # [收敛边界：政企断网密态权重加载 + 已验通 6 套模型主干]
│   │   └── src/
│   │       ├── core/            # Tensor(BF16/F8E4M3FN/MXFP4)、OpBackend、InflightTracker、双流异步卸载
│   │       ├── weights/         # 流式 Safetensors、原生 AWQ/GPTQ/ModelSlim/FP8/MXFP4、ChaCha20-Poly1305
│   │       ├── state/           # 统一 LayerState(Paged/QuantizedPaged/Recurrent/Mamba2/QSA) + PrefixCache
│   │       ├── primitives/      # TokenMixer / ChannelMixer / ExternalLookup(PLE) / PosEmb / DraftHead / Norm
│   │       ├── vision/          # 纯 Rust PNG/JPEG/Base64 防炸弹解码、LayerNorm ViT、PatchMerger、3D MRoPE
│   │       ├── archs/           # 通用 UnifiedModel + 6 套已验通装配器（qwen3 / qwen3_5 / qwen3_moe / qwen4 / nemotron_h / llama）
│   │       └── serve/           # BPE 分词、64 路并发/PrefixCache/多模态、Prometheus /metrics、microbench、eval-ppl
│   └── velta-capi/              # [收敛边界：< 4 MiB 嵌入式 C-ABI 动态库 libvelta_capi.so / velta_capi.dll]
└── tools/
    ├── golden-diff/             # PyTorch 逐层黄金张量导出（.vgold）
    ├── eval/run_t1_t5_suite.py  # T1–T5 零依赖权威评测与 SLA/混沌压测脚本
    ├── probe_950_abi.sh         # HiDevLab 950PR 到卡一键 ABI 采集脚本
    ├── verify_950pr.sh          # 950PR Stage B–F 一键回归编排脚本
    └── test_capi.py             # Python ctypes 跨线程/流式取消 C-ABI 验证脚本
```

### 经 910B4 真机验证的 5 条底层红线（已固化至代码）
1. **信号安全与三库动态加载**：`dlopen` 前必须先设 `ASCEND_COREDUMP_SIGNAL=none`，并在 Unix 上以 `RTLD_NOW | RTLD_GLOBAL` 按序加载 `libascendcl.so` → `libnnopbase.so`（`aclCreateTensor` 实际导出在此库）→ `libopapi.so`；`aclInit` 按进程仅执行一次，避免 `aclFinalize` 后无法重入。
2. **原生规整按组量化直通（AWQ / GPTQ / ModelSlim / MXFP4）**：线性层权重要求 `group_size = 0` 或 `32` 的正整数倍、`N` 为偶数（`I4`），敏感层保持高精度；直通 `aclnnWeightQuantBatchMatmulV3 / Nz` 与 `aclnnGroupedMatmulV4`。
3. **8GB 宿主机防 OOM 流式加载**：低内存容器严禁整文件读入或不受控 `mmap` 撑爆页缓存；按张量 `File::seek + read_exact` 流式读取并按 16 MiB 分条转置 H2D，实测 19.33 GB `Qwen3.5-9B` 峰值宿主机 RSS 仅 `2.56 GiB`。
4. **异步显存安全与 `AclGraph` 隔离池**：所有推理期临时显存挂入 `InflightTracker`，仅在 `stream.synchronize()` 后释放调用方已释放（`DeviceBuffer::is_unique()`）的缓冲，彻底消除长上下文（`S >= 4096`）SMMU 提前释放错误（Ascend `507035`）；`AclGraph` 覆盖全层静态 Decode 子图，捕获前预分配独立 `CapturePool` 并冻结 `graph_workspace` 与 `graph_rstd`，捕获期零 `aclrtMalloc`。
5. **CANN 9.2.1 在 910B4 上的真实算子边界**（详见 [docs/CANN_921_ABI.md](CANN_921_ABI.md)）：
   - `aclnnPromptFlashAttentionV3`：常驻 `[2048, 2048]` 上三角 `U8` 因果掩码并配 `sparseMode=3`，实测直通 `S = 32,768`。
   - `aclnnChunkGatedDeltaRule` / `aclnnRecurrentGatedDeltaRule`：910B4 要求状态为 `BF16`（`FP32` 状态仅 Ascend 950 支持），序列长/索引须为 `I32`，`beta` 为 `BF16`，`g` 为 `F32`。
   - `aclnnCausalConv1dFn` / `aclnnCausalConv1dUpdate`：CANN 9.2.1 在 910B4 未内置预编译二进制（`561112/561002`），不可用于通用 `conv1d`；Candle Whisper 所需 1D 卷积须在 Phase 1 核验通用 `aclnnConvolution`。
   - `aclnnTransMatmulWeight` 与 `MXFP4`：`TransMatmulWeight` 支持 `BF16/F16/I8`（不接受 `I4/F32`）；`MXFP4`（`F4E2M1`/`F8E8M0`）在 910B4 返回 `161002`（需 Ascend 950+）。
   - `aclnnGroupedMatmulV4` A16W4：即使对称量化（`offset == None`），仍须传入非空全零 `BF16` `antiquantOffset` 张量（单次 `aclTensorList` 上限 `128`）。

---

## 3. 历史基线归档（`2d401c2` · 无需返工）

| 核验项 | 实测基线 | 状态 |
| :--- | :--- | :---: |
| **本机交叉编译与离线门检** | Windows 原生 `rustc` + `zig` + `cargo-zigbuild`（`glibc 2.28`）；`cargo clippy` `0` 警告、`159/159` 单测通过、`velta-infer` 全 Crate `#![forbid(unsafe_code)]` | [x] |
| **云端硬件与 CANN 版本** | GitCode 910B4：`aarch64` / `Ubuntu 22.04.5` / `GLIBC 2.35` / HBM `32768 MB`（可用 `29.49 GiB`）/ `CANN 9.2.1` | [x] |
| **`velta-cann` 现有算子** | **`38`** 个已登记符号（早期首验为 `30/30`，后续扩展 `FractalNZ`、`MoE`、`SwiGlu`、`GroupedMatmulWeightNz` 至 `38` 个），`docs/CANN_921_ABI.md` 已归档 | [x] |
| **已验通模型与体积** | 6 套跨家族模型实测通过；`velta` 单二进制 `4.8 MiB`、`libvelta_capi.so` **`3.4 MiB`**（满足 `< 4 MiB`），详见 [BENCHMARK_QWEN4_910B4.md](BENCHMARK_QWEN4_910B4.md) 与 [BENCHMARK_910B4.md](BENCHMARK_910B4.md) | [x] |

---

## 4. 路线 C 分阶段演进与验收文档入口

- **Phase 0（已完成）**：上游 `huggingface/candle`（`e3e84bdddd71`）源码逐行核对与算子缺口表 [CANDLE_BACKEND_GAP.md](CANDLE_BACKEND_GAP.md)，零云机消耗。
- **Phase 1A（离线已完成，待 910B4 探针）**：已落地 `DType::{I16, U32, F64}`、`Scalar`、`LoadedLibraries`、免 `set_env.sh` 自动寻库、独立 `velta-doctor`（`475.4 KiB` ARM64）与 `tools/probe_910b4_tier1_abi.sh`；`164/164` 离线单测与 `clippy` 0 警告通过。
- **Phase 1B–4 里程碑、上游集成顺序与书面真机验收标准**：统一维护于 [ROADMAP.md](ROADMAP.md)。
