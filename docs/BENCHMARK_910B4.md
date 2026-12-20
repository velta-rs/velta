# Velta — 华为昇腾 910B4（CANN 9.2.1）真机验收与性能报告

> **实测日期**：2026-12-20
> **硬件环境**：GitCode Notebook 单卡 `Ascend 910B4`（`32768 MB` HBM，可用 `29.49 GiB`）· `aarch64` 鲲鹏 `4vCPU / 8GB RAM` · `Ubuntu 22.04.5 LTS`（`GLIBC 2.35`）· `CANN 9.2.1`（`npu-smi 25.5.1`）
> **交付产物**：
> - 纯 Rust 零 Python 单二进制 `velta`：**`4.33 MiB`**（`4,541,720` 字节，`aarch64-unknown-linux-gnu.2.28`），`velta-infer` 全 Crate `#![forbid(unsafe_code)]`；
> - C-ABI 动态库 `libvelta_capi.so`：**`3.10 MiB`**（`3,251,128` 字节，匹配 [include/velta.h](../include/velta.h)）。

---

## 1. 工程质量、独立审查与硬件天花板标定

| 验收项 | 实测结果 | 结论 |
| :--- | :--- | :---: |
| **`velta-cann` 独立安全/ABI 审查** | `36/36` CANN 9.2.1 基线算子 + `DType::F8E4M3FN` + `SocFamily`/`HardwareProfile` + 950PR 符号探针，仅 `src/ffi/` 含 `unsafe`，0 P0 / 0 P1 | PASS |
| **`velta-infer` 独立引擎/数值审查** | Stage A–F 全量（7 模块重构、FP8/MXFP4 算术、多模态 ViT + Qwen4、NemotronH/Llama 适配、64 路并发/前缀缓存/Prometheus）多轮独立审查 0 P0 / 0 P1，全 Crate `#![forbid(unsafe_code)]` | PASS |
| **`velta-capi` 独立 FFI 审查** | 全部 8 个 `extern "C"` 入口 `catch_unwind` 保护、原始 C `bool`/`enum` 零 UB 读取、主调线程回调安全，0 P0 / 0 P1 | PASS |
| **本地测试与静态检查** | `cargo test --workspace` **128/128 PASS**（`23` CANN + `3` C-ABI + `93` 引擎单测 + `9` 集成测试）；`cargo clippy --workspace --all-targets -- -D warnings` **0 警告**；`tools/eval/run_t1_t5_suite.py --self-test` **9/9 PASS** | PASS |
| **模型适配行数约束（`< 300` 行）** | `qwen3.rs` `137` 行 · `llama.rs` `139` 行 · `qwen3_5.rs` `175` 行 · `nemotron_h.rs` `219` 行 · `qwen3_moe.rs` `244` 行 · `qwen4.rs` `245` 行（引擎核心 0 修改） | PASS |
| **安全与密钥扫描（`MISTAKE-004`）** | `secret_audit.py` 0 明文密码/密钥/令牌 | PASS |

### 1.1 910B4 硬件自检（`velta doctor --probe-950`）与微基准标定（`velta microbench`）

- **`velta doctor --probe-950`**：`soc=Ascend910B4`（`family=Ascend910B`），可用 HBM `29.02 / 29.49 GiB`，`AclGraph=true`，`ACLNN ops=36/36`，`aclnnMm` `cosine=0.999999`；准确识别 `supports_fp32_gdn=false`、`has_fp8_quant_ops=false`、`has_mxfp4_quant_ops=false`（无 910B4 误报）；`950PR` 可选符号已探测到 `5/6` 存在；`MXFP4` 探针如实返回 `161002`（需 Ascend 950+）。
- **`velta microbench --backend cann --iters 16 --size-mb 64`**（实测 910B4 物理上限分母）：

| 微基准项目 | 规格 | 实测耗时 | 实测吞吐 / 算力 |
| :--- | :--- | :---: | :---: |
| **HBM D2D Copy** | `64 MiB × 16` | `3.30 ms` | **`650.02 GB/s`** |
| **BF16 GEMM (Cube)** | `4096 × 4096 × 4096` | `9.13 ms` | **`240.83 TFLOPS`** |
| **W4A16 Decode** | `1 × 4096 × 4096` (`g=128`) | `0.48 ms` | **`287.81 GB/s`** 有效带宽 |
| **W4A16 Prefill** | `128 × 4096 × 4096` (`g=128`) | `1.09 ms` | **`63.11 TFLOPS`** |
| **`AclGraph` 捕获与重放** | `160 iters` | 捕获 `3.06 ms` | **`8.54 us/graph`** |

---

## 2. 双架构逐层黄金对齐（Golden-Diff vs PyTorch BF16）

| 模型 | 架构特征 | `embed` | `layer_0` | `final_norm` | `logits_last` | Top-1 Token |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-0.6B`** | 标准 Transformer + QK-Norm + GQA | `1.000000` | `0.999986` | `0.999876` | **`0.999889`** | `12095` (`' Paris'`) **MATCH** |
| **`Qwen3.5-0.8B`** | 混合 Gated DeltaNet + Full Attn（100% NPU） | `1.000000` | `0.999973` | `0.999887` | **`0.999971`** | `11751` (`' Paris'`) **MATCH** |

---

## 3. 全型号单卡 910B4 真机吞吐与显存总表（含跨家族 Llama）

均在单张 32GB 910B4 + 8GB 宿主机内存容器内实测完成：

| 模型（权重体积） | 架构 / 精度与加速 | AclGraph | Prefill | Decode | HBM / 29.49 GiB | 关键结果 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM2-360M-Instruct`** (`694 MB`) | **非千问 `LlamaForCausalLM`**（`139` 行适配）BF16 + Graph + NZ + PagedKV | **`65/65`** | **`725.20 tok/s`** | **`142.39 tok/s`** (`7.02 ms`) | **`1.67 GiB`** | 引擎核心 0 修改；生成 `"Tokyo, which is located..."` 准确连贯 |
| **`Qwen3-0.6B`** | `Qwen3` BF16 + AclGraph | `28/28` | `147.07 tok/s` | `96.60 tok/s` | `2.44 GiB` | 贪心 20 tok 与 PyTorch 100% 一致 |
| **`Qwen3.5-0.8B`** (`1.7 GB`) | `Qwen3.5` BF16 100% NPU + Graph + NZ | **`49/49`** | **`450.95 tok/s`** | **`77.19 tok/s`** | `3.93 GiB` | `eval-ppl` BF16 `3.4036` vs W4A16 `3.6592`；Decode **`+44.3%`** |
| **`Qwen3.5-9B`** (`19.33 GB`) | `Qwen3.5` BF16 + Graph + NZ（另支持 W4A16） | **`65/65`** | **`525.06 tok/s`** | **`34.28 tok/s`** | `21.87 GiB`（W4A16 `10.28`） | RSS `2.56 GiB`；W4A16 HBM 省 **48.1%**，加载快 `7.1x` |
| **`Qwen3-8B-AWQ`** (`6.10 GB`) | 原生 AWQ + Graph + NZ | **`73/73`** | **`610.19 tok/s`** | **`56.02 tok/s`** | `9.10 GiB` | 零二次量化直载；RSS `2.31 GiB` |
| **`Qwen3-32B-AWQ`** (`19.33 GB`) | **原生 AWQ + Graph + NZ + PagedKV** | **`129/129`** | **`314.82 tok/s`** (`1,369` @1.7K) | **`20.31 tok/s`** (`18.67` Paged) | **`22.30 GiB`** | RSS **`2.32 GiB`**；10/10 精度；4 路并发 + Tool Calling + 2K NIAH |
| **`Qwen3-30B-A3B-GPTQ-Int4`** (`16.93 GB`) | **原生 GPTQ MoE (6,144 专家) + 双流异步卸载** | **`49/49`** | `27.80 tok/s` | **`9.72 tok/s`**（卸载 `9.88`） | **`17.60 GiB`** | RSS `2.75 GiB`；10/10 精度；`--max-hbm-gib 16` 异步卸载较同步 **`+6.5%`** |

---

## 4. 长上下文（4K → 64K）、量化 KV、多模态、服务压测与 C-ABI 真机实测

### 4.1 `Qwen3.5-0.8B` 长上下文线性扩展与 NIAH 实测（`--paged-kv --acl-graph --nz`）

| 上下文长度 / 模式 | Prefill 耗时与吞吐 | Decode | HBM / 29.49 GiB | 备注 / NIAH |
| :--- | :---: | :---: | :---: | :--- |
| **`4,096 tok`** | `811.92 ms` (**`5,044.85 tok/s`**) | `72.23 tok/s` | `4.17 GiB` | RSS `1.58 GiB` |
| **`16,384 tok`** | `3.41 s` (**`4,799.22 tok/s`**) | `69.97 tok/s` | `4.28 GiB` | 16K NIAH (`15,266 tok`) 精准召回 `OMEGA-9481` (**PASS**) |
| **`32,768 tok`**（分块 `2048`） | `6.55 s` (**`5,003.87 tok/s`**) | `55.98 tok/s` | `5.26 GiB` | 32K NIAH (`30,064 tok`) 精准召回 `VELTA-5279` (**PASS**) |
| **`65,536 tok (64K)`**（分块 `2048`） | `15.71 s` (**`4,171.66 tok/s`**) | `44.99 tok/s` | **`5.04 GiB`** | **单卡 910B4 跑通 64K，HBM 仅 5.04 GiB** |
| **量化 PagedKV (`--kv-dtype fp8` / `i8`, `1K`)** | `2,706` / `2,918 tok/s` | `14.41` / `20.73 tok/s` | `4.22` / `4.23 GiB` | CPU 参考反量化通路验证通过（原生 NPU 反量化留待 950PR 加速） |

### 4.2 并发混沌压测、Prometheus `/metrics`、多模态 VLM 与流式加密

- **120 秒 5 并发随机强断混沌压测**（`--max-concurrency 4 --paged-kv --acl-graph --nz`）：累计 **`286` 次请求**（`172` SSE 共 `5,862` tok + `37` Tool Calling + `77` 中途强断），**`0` HTTP 错误 / `0` 崩溃**；空闲 HBM 压测前 `6,470 MiB` → 压测后回落 `6,498 MiB`（`< 0.1%`），宿主机 RSS 平稳 `1,456.9 → 1,457.1 MiB`。
- **`tools/eval/run_t1_t5_suite.py t5-serve` 实测**（4 并发 30s + 20% 强断）：`55` 成功 / `17` 强断 / **`0` 错误**，TTFT P50 **`0.155 s`** / P99 **`0.505 s`**，Output `43.13 tok/s`；`GET /metrics` 实时输出精确匹配（`velta_requests_total{status="ok"} 55`、`cancelled 17`、`error 0`、`velta_hbm_used_bytes = 4.13 GiB`）。
- **OpenAI 高级协议**：`reasoning_effort: "none"` + `stream_options: {"include_usage": true}` 正常输出尾包 `usage` 及 `[DONE]`；`Qwen3-32B-AWQ` OpenAI Tool Calling 输出合法 `get_weather({"city":"Tokyo"})`；`Qwen3.5-0.8B` 接收真实 PNG `data:image/png;base64,...` 经 `VisionEncoder` + `PatchMerger` + `MRoPE` 返回 `HTTP 200`（`519.5 ms`）。
- **RFC 8439 `ChaCha20-Poly1305` 流式加密**：`12.57s` 加密 `488` 张量（`1.66 GiB`），错/缺密钥拒绝、正确密钥零落盘解密推理。

### 4.3 ARM64 `libvelta_capi.so` C-ABI 真机 NPU 实测（Stage F）

在真实 `aarch64` 昇腾 910B4 上通过 Python `ctypes.CDLL("/opt/atomgit/libvelta_capi.so")` 直接调用：
- `tools/test_capi.py --lib /opt/atomgit/libvelta_capi.so`：**PASS**；
- 实机 NPU 模式（`force_cpu=False`, `enable_acl_graph=True`, `enable_fractal_nz=True`, `enable_paged_kv=True`）加载 `SmolLM2-360M-Instruct`（`65/65` AclGraph）：
  - `velta_engine_load` → `status=0` (`VELTA_OK`)；
  - `velta_generate("The capital of France is")` → `status=0`, `' Paris.\n\nParis is the capital of France...'`；
  - `velta_generate_stream` 回调第 3 块返回 `false` → 立即取消并返回 `status=9` (`VELTA_ERR_CANCELLED`)；
  - `velta_engine_free` → 干净同步流并退出。

---

## 5. 910B4 + CANN 9.2.1 一手硬件踩坑记录（均已固化至代码）

1. **长上下文异步 SMMU 访存错误（`507035`）**：通过 `DeviceBuffer::is_unique()` + `InflightTracker::drain_after_sync()` 仅释放调用方已释放的临时显存，`4K / 16K / 32K / 64K` 全程零报错。
2. **`aclnnChunkGatedDeltaRule` / `aclnnRecurrentGatedDeltaRule`**：910B4 要求状态为 `BF16`（`FP32` 仅 Ascend 950 支持，代码按 `HardwareProfile::supports_fp32_gdn_default` 自动选路）。
3. **`aclnnCausalConv1dFn` / `aclnnCausalConv1dUpdate`**：910B4 无预编译核（`561112 / 561002`），以纯 NPU Vector 核 4-tap 算子链替代，零 CPU 往返。
4. **`aclnnPromptFlashAttentionV3`**：常驻 `[2048, 2048]` 上三角 `U8` 因果掩码 + `sparseMode=3`，实测直通 `64K` 分块 Prefill。
5. **`aclnnTransMatmulWeight` 与 `MXFP4`**：`TransMatmulWeight` 仅支持 `BF16/F16/I8`；`MXFP4` 在 910B4 返回 `161002`（`HardwareProfile` 严格按 `SocFamily::Ascend950` 过滤避免误报）。
6. **`GET /metrics` 线程安全**：禁止在未绑定 CANN 上下文的 Tokio 线程直调 `aclrtGetMemInfo`，由绑定 NPU 的工作线程刷新原子缓存供 `/metrics` 零锁读取。
7. **三库动态加载**：先设 `ASCEND_COREDUMP_SIGNAL=none`，按 `RTLD_NOW | RTLD_GLOBAL` 依次加载 `libascendcl.so` → `libnnopbase.so` → `libopapi.so`。
