# Velta

> 面向华为昇腾单卡优先、兼容多架构多模型的纯 Rust、零 Python、单二进制推理引擎与安全 CANN 运行时库（`velta-cann` + `velta-infer`，原生支持 BF16、AWQ/GPTQ/W4A16 规整按组量化、AclGraph 静态子图加速与异构超显存卸载）。

## 架构概览

- **`crates/velta-cann`**：独立可复用的安全昇腾 CANN 9.2.1 运行时封装，运行时 `libloading` 动态加载 `libascendcl.so` / `libnnopbase.so` / `libopapi.so`（编译期零 NPU 依赖），严格将 `unsafe` 隔离在 `src/ffi/` 内，提供 RAII 设备/流/事件、256B 对齐 `WeightArena`、零分配 `WorkspaceArena`、30 个实测 ACLNN 算子与 `AclGraph`。
- **`crates/velta-infer`**：全 Crate `#![forbid(unsafe_code)]`，内部严格分为 5 层（`core` / `weights` / `state` / `primitives` / `archs`）+ `serve`，支持标准 Transformer（`Qwen3`）与混合线性注意力（`Qwen3.5` Gated DeltaNet + Full Attention）、流式低内存 Safetensors 加载、W4A16 敏感层保护量化与原子 `.velta-w4` 缓存、纯 Rust BPE 分词及 OpenAI 兼容 HTTP/SSE 服务。
- **`tools/golden-diff`**：PyTorch 逐层黄金张量导出脚本（`.vgold`），配合 `velta verify` 自动核验逐层余弦精度与 Top-1 Token。

## 昇腾 910B4 真机实测亮点（CANN 9.2.1）

单二进制 `velta` 体积约 **`3.3 MiB`**（`aarch64-unknown-linux-gnu.2.28`）：

| 模型 | 模式 | 黄金对齐 `logits_last` | AclGraph | Prefill (128 tok) | Decode (64 tok) | HBM 占用 / 29.49 GiB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B` | BF16 + AclGraph | `0.999889`（Top-1 匹配） | `28/28` | `147.07 tok/s` | `96.60 tok/s` | `2.44 GiB` |
| `Qwen3.5-0.8B` | BF16 100% NPU + AclGraph | `0.999971`（Top-1 匹配） | `24/24` | `133.19 tok/s` | `53.48 tok/s` | `3.31 GiB` |
| `Qwen3.5-9B` (19.33 GB) | BF16 + AclGraph | — | `32/32` | `141.78 tok/s` | `26.01 tok/s` | `19.82 GiB`（RSS `2.56 GiB`） |
| `Qwen3.5-9B` (19.33 GB) | W4A16 缓存 + AclGraph | — | `32/32` | `116.38 tok/s` | `31.30 tok/s` | `10.28 GiB`（省 48.1%） |

完整实测数据与硬件踩坑记录见 [docs/BENCHMARK_910B4.md](docs/BENCHMARK_910B4.md)。

## 编译与运行

```bash
# 本机测试与静态检查（无需 NPU，自动使用 CpuMockBackend）
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# 交叉编译昇腾 910B（aarch64 鲲鹏）单二进制
cargo zigbuild --release --bin velta --target aarch64-unknown-linux-gnu.2.28

# 昇腾 910B 真机运行
./velta doctor
./velta verify --model /path/to/Qwen3-0.6B --golden golden.vgold --min-cosine 0.9995 --backend cann
./velta run    --model /path/to/Qwen3.5-9B --prompt "The capital of France is" --max-tokens 64 --backend cann --acl-graph
./velta bench  --model /path/to/Qwen3.5-9B --prompt-len 128 --gen-len 64 --quant w4a16 --backend cann --acl-graph
./velta serve  --model /path/to/Qwen3.5-9B --host 0.0.0.0 --port 8080 --backend cann --acl-graph
```

## 文档索引

- 架构基线与演进规格：[docs/SPEC.md](docs/SPEC.md)
- 当前硬件最远实操路线：[docs/ROADMAP.md](docs/ROADMAP.md)
- CANN 9.2.1 实测 ABI 与 Crate 契约：[docs/CANN_921_ABI.md](docs/CANN_921_ABI.md)
- 昇腾 910B4 真机验收与压测报告：[docs/BENCHMARK_910B4.md](docs/BENCHMARK_910B4.md)
- 开源协议：[LICENSE](LICENSE)（Apache-2.0）
