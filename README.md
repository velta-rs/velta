# Velta

> 面向华为昇腾单卡优先、兼容多架构多模型的纯 Rust、零 Python、单二进制推理引擎与安全 CANN 运行时库（`velta-cann` + `velta-infer`，原生支持 BF16、AWQ/GPTQ/ModelSlim/W4A16 规整按组量化、`FractalNZ` + 扩展 `AclGraph`、稀疏 MoE 双流锁页异步卸载、Paged KV、OpenAI Tool Calling 与 `ChaCha20-Poly1305` 流式加密权重）。

## 架构概览

- **`crates/velta-cann`**：独立可复用的安全昇腾 CANN 9.2.1 运行时封装，运行时 `libloading` 动态加载 `libascendcl.so` / `libnnopbase.so` / `libopapi.so`（编译期零 NPU 依赖），严格将 `unsafe` 隔离在 `src/ffi/` 内，提供 RAII 设备/流/事件、异步锁页 DMA、256B 对齐 `WeightArena`、零分配 `WorkspaceArena`、`36` 个实测 ACLNN 算子（含 `FractalNZ` / MoE / PagedAttention）与 `AclGraph`。
- **`crates/velta-infer`**：全 Crate `#![forbid(unsafe_code)]`，内部严格分为 5 层（`core` / `weights` / `state` / `primitives` / `archs`）+ `serve`，统一支持稠密 Transformer（`Qwen3`）、混合线性注意力（`Qwen3.5` Gated DeltaNet + Full Attention）与稀疏 MoE（`Qwen3-MoE` 6,144 专家 + 双流异步卸载）；内置零二次量化 AWQ/GPTQ/ModelSlim 直载、W4A16 缓存、按需 `PagedKvCache`、2~8 路交错 Continuous Batching、OpenAI Tool Calling 与 RFC 8439 `ChaCha20-Poly1305` 流式加密权重。
- **`include/velta.h` & `tools/golden-diff`**：最小 C99/C++ 嵌入式头文件，以及 PyTorch 逐层黄金张量导出（`.vgold`）与 `velta verify` 自动精度校验。

## 昇腾 910B4 真机实测亮点（CANN 9.2.1）

单二进制 `velta` 体积 **`3.64 MiB`**（`aarch64-unknown-linux-gnu.2.28`），全部实测在免费单卡 `Ascend 910B4`（`29.49 GiB` 可用 HBM / `8GB` 主机内存）完成：

| 模型 | 配置 | AclGraph | Prefill | Decode | HBM / 29.49 GiB | 精度与亮点 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3-0.6B`** | BF16 + AclGraph | `28/28` | `147.07 tok/s` | `96.60 tok/s` | `2.44 GiB` | Golden `0.999889`（Top-1 匹配） |
| **`Qwen3.5-0.8B`** | BF16 100% NPU + Graph + NZ + PagedKV | `49/49` | **`450.95 tok/s`** (`4,562` @32K) | **`77.19 tok/s`** (`64.2` @32K) | `3.93~4.28 GiB` | Golden `0.999971`；16K/32K NIAH 全召回；120s 混沌压测 286 请求 0 错误 |
| **`Qwen3.5-9B`** (19.33 GB) | BF16 + Graph + NZ（另支持 W4A16） | `65/65` | **`525.06 tok/s`** | **`34.28 tok/s`** | `21.87 GiB`（W4A16 `10.28`） | 主机峰值 RSS `2.56 GiB` |
| **`Qwen3-8B-AWQ`** (6.10 GB) | 原生 AWQ + Graph + NZ | `73/73` | **`610.19 tok/s`** | **`56.02 tok/s`** | `9.10 GiB` | 零二次量化直载，RSS `2.31 GiB` |
| **`Qwen3-32B-AWQ`** (19.33 GB) | 原生 AWQ + Graph + NZ + PagedKV | `129/129` | **`314.82 tok/s`** (`1,369` @1.7K) | **`20.31 tok/s`** | **`22.30 GiB`** | RSS `2.32 GiB`；10/10 精度；4 路并发 + Tool Calling + 2K NIAH |
| **`Qwen3-30B-A3B-GPTQ-Int4`** (16.93 GB) | 原生 GPTQ MoE + Graph + NZ + 双流卸载 | `49/49` | `27.80 tok/s` | `9.72 tok/s`（卸载 `9.88`） | **`17.60 GiB`** | 6,144 专家直载；10/10 精度；异步卸载较同步 **`+6.5%`** |

完整实测报表、加密权重与硬件避坑记录见 [docs/BENCHMARK_910B4.md](docs/BENCHMARK_910B4.md)。

## 编译与运行

```bash
# 本机全量测试与静态检查（无需 NPU，自动使用 CpuMockBackend）
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# 交叉编译昇腾 910B（aarch64 鲲鹏）单二进制
cargo zigbuild --release --bin velta --target aarch64-unknown-linux-gnu.2.28

# 昇腾 910B 真机运行
./velta doctor --mxfp4
./velta verify  --model /path/to/Qwen3-0.6B --golden golden.vgold --min-cosine 0.9995 --backend cann
./velta bench   --model /path/to/Qwen3-32B-AWQ --prompt-len 128 --gen-len 64 --paged-kv --acl-graph --nz
./velta serve   --model /path/to/Qwen3-32B-AWQ --host 0.0.0.0 --port 8080 --max-concurrency 4 --paged-kv --acl-graph --nz
./velta run     --model /path/to/Qwen3-30B-A3B-GPTQ-Int4 --max-hbm-gib 16 --acl-graph --nz --prompt "Explain Rust."
./velta encrypt --input /path/to/model --output /path/to/model-enc --key-env VELTA_KEY
./velta run     --model /path/to/model-enc --key-env VELTA_KEY --acl-graph --nz --prompt "Hello"
```

## 文档索引

- 架构基线与演进规格：[docs/SPEC.md](docs/SPEC.md)
- 单卡极限演进计划与权威评测标准：[docs/ROADMAP.md](docs/ROADMAP.md)
- CANN 9.2.1 实测 ABI 与 Crate 契约：[docs/CANN_921_ABI.md](docs/CANN_921_ABI.md)
- 昇腾 910B4 真机验收与压测报告：[docs/BENCHMARK_910B4.md](docs/BENCHMARK_910B4.md)
- 开源协议：[LICENSE](LICENSE)（Apache-2.0）
