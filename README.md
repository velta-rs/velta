# Velta

> **路线 C 战略定位**：以 **`crates/velta-cann`**（运行时 `dlopen`、编译期零 Ascend SDK 依赖 + 独立诊断 CLI `velta-doctor`）作为 Rust AI 生态的华为昇腾 CANN 公共基础库（独立发 Crates.io），按顺序接入 **`huggingface/candle` → `EricLBuehler/mistral.rs` → `tracel-ai/burn`（外置 `burn-cann`）** 三大上游框架；仓库内 **`crates/velta-infer`** 与 **`crates/velta-capi`** 收敛为“政企断网密态权重加载（磁盘密文、仅内存解密）+ `< 4 MiB` 嵌入式 C-ABI `.so`”差异化交付组件。

## 架构概览与模块边界

- **`crates/velta-cann`（对外开源主干，目标 Crates.io）**：独立可复用的安全昇腾 CANN 9.2.1 运行时封装，运行时动态加载 `libascendcl.so` / `libnnopbase.so` / `libopapi.so`（编译期零 NPU 依赖），`unsafe` 严格隔离在 `src/ffi/` 内，提供 RAII 设备/流/事件、异步锁页 DMA、双代硬件能力探测（`910B` / `310P` / `950PR`）、256B 对齐 `WeightArena`、稳态零分配 `WorkspaceArena`、`38` 个实测 ACLNN 算子（含 `aclnnSwiGlu` 与 `aclnnGroupedMatmulV4/WeightNz`）与 `AclGraph`。Phase 1 将补齐 Tier-1 通用张量算子、免 `set_env.sh` 自动寻库与独立 `velta-doctor` CLI。
- **`crates/velta-infer`（收敛边界：差异化参考引擎）**：全 Crate `#![forbid(unsafe_code)]`，不再追逐冷门新模型，保留已验通 6 套跨家族主干（`qwen3`、`llama`、`qwen3_5`、`nemotron_h`、`qwen3_moe`、`qwen4`）与 64 路并发 OpenAI HTTP/SSE、`velta microbench`、`velta eval-ppl`，聚焦 **`ChaCha20-Poly1305` 磁盘密文流式内存解密**。
- **`crates/velta-capi` & `include/velta.h`（收敛边界：嵌入式 C-ABI）**：严格隔离的 C99/C++ 动态库（ARM64 `libvelta_capi.so` **`3.4 MiB`** `< 4 MiB`），全入口 `catch_unwind`，支持 C / C++ / Go / Python `ctypes` 进程内多线程嵌入调用。
- **`tools/`**：PyTorch 黄金张量导出（`golden-diff/`）、零依赖 T1–T5 权威评测与 SLA 压测套件（`eval/run_t1_t5_suite.py`、`eval/run_qwen4_910b4.py`）、C-ABI `ctypes` 测试（`test_capi.py`）与 950PR 到卡一键采集/回归脚本（`probe_950_abi.sh`、`verify_950pr.sh`）。

## 上游生态接入路线（路线 C）

| 阶段 | 目标 | 当前状态 |
| :--- | :--- | :---: |
| **Phase 0** | 核对上游 `huggingface/candle` 源码契约，锁定算子缺口表与文档边界（零云机消耗） | 已完成 |
| **Phase 1** | `velta-cann` 通用张量层补齐 + 免 `set_env.sh` 自动寻库 + 独立 `velta-doctor`，910B4 精度对齐并发 Crates.io | Phase 1A 离线完成（待 910B4 探针） |
| **Phase 2** | `huggingface/candle` 原生 Ascend/CANN 后端（文本生成 + Embedding + Whisper，上游 PR + `[patch.crates-io]`） | 规划中 |
| **Phase 3** | `EricLBuehler/mistral.rs` 集成（复用 candle 底座 + Tier-2 W4A16/MoE/Paged FA/`AclGraph` + OpenAI 服务 PR） | 规划中 |
| **Phase 4** | `tracel-ai/burn` 独立外置 `burn-cann`（直发 Crates.io，推理 + Autodiff 反向训练精度对齐） | 规划中 |

## 昇腾 910B4 基线实测亮点（`2d401c2` · CANN 9.2.1）

离线检查：`clippy` `0` 警告、`164/164` 单测通过（含 Phase 1A `velta-doctor` `475.4 KiB` ARM64 独立诊断工具）。单二进制 `velta` 体积 **`4.8 MiB`**，`libvelta_capi.so` **`3.4 MiB`**（`aarch64`），单卡 `Ascend 910B4`（`29.49 GiB` 可用 HBM）全量基线实测通过：

- **硬件天花板标定（`velta microbench`）**：HBM D2D **`650.02 GB/s`** · BF16 GEMM **`240.83 TFLOPS`** · W4A16 Decode **`287.81 GB/s`** · AclGraph 重放 **`8.54 us/graph`**。

| 模型 | 架构与配置 | AclGraph | Prefill | Decode | HBM / 29.49 GiB | 实测亮点 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen4-35B-A3B-W4A16-FP8PLE`** (45.72 GB) | 4 路超连接 + 128 分片 `DiskMapped` FP8 PLE + 3:1 GDN/QSA + 10,240 融合 W4A16 专家 (`aclnnGroupedMatmulV4` + `aclnnSwiGlu`) + 27 层 ViT + MTP | **`81/81`** | **`767.7 tok/s`** (@4K) / **`195.7`** (@64K) | **`17.03 tok/s`** (`9.05` @64K) · **`25.97 tok/s`** (@16并发) | **`25.34~27.02 GiB`** | **RSS `1.44~2.34 GiB`**（省 `19 GiB`）；GSM8K **`96.0%`** · MMLU-Pro **`67.0%`** · BFCL **`100.0%`** · 4K–64K NIAH **`12/12`** · OCRBench **`86.7%`** · PrefixCache **`-98.9%`** · 600s 混沌 `0` 错误 · 16 路并发数学 **`16/16`** · 全量 AEAD & C-ABI 通过 |
| **`SmolLM2-360M-Instruct`** | **跨家族 `LlamaForCausalLM`** BF16 + Graph + NZ + PagedKV | `65/65` | **`725.20 tok/s`** | **`142.39 tok/s`** | **`1.67 GiB`** | 142 行适配 0 改引擎核心；ARM64 `libvelta_capi.so` 真机 NPU `ctypes` 实测通过 |
| **`Qwen3-0.6B`** | `Qwen3` BF16 + AclGraph | `28/28` | `147.07 tok/s` | `96.60 tok/s` | `2.44 GiB` | Golden `0.999889`（Top-1 匹配） |
| **`Qwen3.5-0.8B`** | 混合 DeltaNet + Graph + NZ + 分块 Prefill + VLM | `49/49` | **`5,004 tok/s`** (@32K) / **`4,172`** (@64K) | **`77.19 tok/s`** (`45.0` @64K) | `3.93~5.04 GiB` | **64K 上下文**；16K/32K NIAH 全召回；120s 混沌压测 286 请求 0 错误；PNG VLM HTTP 200 |
| **`Qwen3.5-9B`** (19.33 GB) | BF16 + Graph + NZ（另支持 W4A16） | `65/65` | **`525.06 tok/s`** | **`34.28 tok/s`** | `21.87 GiB`（W4A16 `10.28`） | 主机峰值 RSS `2.56 GiB` |
| **`Qwen3-8B-AWQ`** (6.10 GB) | 原生 AWQ + Graph + NZ | `73/73` | **`610.19 tok/s`** | **`56.02 tok/s`** | `9.10 GiB` | 零二次量化直载，RSS `2.31 GiB` |
| **`Qwen3-32B-AWQ`** (19.33 GB) | 原生 AWQ + Graph + NZ + PagedKV | `129/129` | **`314.82 tok/s`** (`1,369` @1.7K) | **`20.31 tok/s`** | **`22.30 GiB`** | RSS `2.32 GiB`；10/10 精度；4 路并发 + Tool Calling + 2K NIAH |
| **`Qwen3-30B-A3B-GPTQ-Int4`** (16.93 GB) | 原生 GPTQ MoE (6,144 专家) + 双流异步卸载 | `49/49` | `27.80 tok/s` | `9.72 tok/s`（卸载 `9.88`） | **`17.60 GiB`** | 10/10 精度；异步卸载较同步基线 **`+6.5%`** |

完整实测报表、加密权重与硬件避坑记录见 [docs/BENCHMARK_QWEN4_910B4.md](docs/BENCHMARK_QWEN4_910B4.md) 与 [docs/BENCHMARK_910B4.md](docs/BENCHMARK_910B4.md)。

## 编译与运行

```bash
# 本机全量测试与静态检查（无需 NPU，自动使用 CpuMockBackend）
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python tools/test_capi.py
python tools/eval/run_t1_t5_suite.py --self-test

# 交叉编译昇腾 910B/950（aarch64 鲲鹏）单二进制与 C-ABI 动态库
cargo zigbuild --release --workspace --target aarch64-unknown-linux-gnu.2.28

# 昇腾真机运行
./velta doctor --probe-950
./velta microbench --backend cann --iters 16 --size-mb 64
./velta eval-ppl --model /path/to/model --text-file corpus.txt --backend cann --nz
./velta bench    --model /path/to/Qwen4-35B-A3B --prompt-lens 4096,16384,32768,65536 --gen-len 32 --ple-mode disk --paged-kv --prefill-chunk-size 2048 --nz
./velta serve    --model /path/to/Qwen4-35B-A3B --host 0.0.0.0 --port 8080 --max-concurrency 4 --ple-mode disk --paged-kv --acl-graph --nz
./velta encrypt  --model /path/to/model --out /path/to/model-enc --key-env VELTA_KEY
```

## 文档索引

- 路线 C 架构基线与模块边界：[docs/SPEC.md](docs/SPEC.md)
- 路线 C 演进路线图与书面验收标准（Phase 0–4）：[docs/ROADMAP.md](docs/ROADMAP.md)
- Candle CANN 后端算子缺口与符号核验清单：[docs/CANDLE_BACKEND_GAP.md](docs/CANDLE_BACKEND_GAP.md)
- CANN 9.2.1 实测 ABI 与 Crate 契约：[docs/CANN_921_ABI.md](docs/CANN_921_ABI.md)
- `Qwen4-35B-A3B` 最终完整验收方案：[docs/ACCEPTANCE_QWEN4.md](docs/ACCEPTANCE_QWEN4.md)
- `Qwen4-35B-A3B` 昇腾 910B4 真机验收报告：[docs/BENCHMARK_QWEN4_910B4.md](docs/BENCHMARK_QWEN4_910B4.md)
- 昇腾 910B4 多模型基座验收报告：[docs/BENCHMARK_910B4.md](docs/BENCHMARK_910B4.md)
- 开源协议：[LICENSE](LICENSE)（Apache-2.0）
