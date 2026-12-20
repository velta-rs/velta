# Velta — 华为昇腾 910B4（CANN 9.2.1）真机验收与性能报告

> **实测日期**：2026-12-20
> **硬件环境**：GitCode Notebook 单卡 `Ascend 910B4`（`32768 MB` HBM，可用 `29.49 GiB`）· `aarch64` 鲲鹏 `4vCPU` · `Ubuntu 22.04.5 LTS`（`GLIBC 2.35`）· `CANN 9.2.1`（`npu-smi 25.5.1`）
> **交付产物**：纯 Rust 零 Python 单二进制 `velta`（`3.29 MiB`，`aarch64-unknown-linux-gnu.2.28`），`velta-infer` 全程 `#![forbid(unsafe_code)]`，`velta-cann` 仅 `ffi/` 隔离 `unsafe`。

---

## 1. 工程质量与审查结论

| 验收项 | 实测结果 | 结论 |
| :--- | :--- | :---: |
| **`velta-cann` 独立安全/ABI 审查** | 两轮审查清零 4 P0 + 6 P1，30/30 CANN 9.2.1 算子原型核对一致，仅 `ffi/` 含 `unsafe` | PASS |
| **`velta-infer` 独立引擎/数值审查** | 三轮 + 增量终审清零全部 P0/P1，全 Crate `#![forbid(unsafe_code)]`，0 回归 | PASS |
| **本地测试与静态检查** | `cargo test --workspace` **43/43 PASS**；`cargo clippy --workspace --all-targets -- -D warnings` **0 警告** | PASS |
| **安全与密钥扫描（`MISTAKE-004`）** | `secret_audit.py` 0 明文密钥/令牌/凭据 | PASS |
| **真机自检（`velta doctor`）** | `AscendNPU:0 (BF16)`，`29695.9 MiB` 可用 HBM，`AclGraph=true`，`ACLNN ops=30/30`，`aclnnMm` `cosine=0.999999` | PASS |

---

## 2. 双架构逐层黄金对齐（Golden-Diff vs PyTorch BF16）

所有对比均在真实 910B4 上通过 `velta verify --min-cosine 0.9995 --backend cann` 实测（含强制非空表、严格 EOF 与 Top-1 Token 一致性校验）：

### 2.1 `Qwen3-0.6B`（标准 Transformer + QK-Norm + GQA）
| 节点 | Shape | Cosine | MaxAbsErr | MeanAbsErr | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `embed` | `[5, 1024]` | `1.000000` | `0.000000` | `0.000000` | PASS |
| `layer_0` | `[5, 1024]` | `0.999986` | `0.031250` | `0.000956` | PASS |
| `layer_13` | `[5, 1024]` | `1.000000` | `0.375000` | `0.014729` | PASS |
| `final_norm` | `[5, 1024]` | `0.999876` | `1.000000` | `0.034408` | PASS |
| `logits_last` | `[151936]` | **`0.999889`** | `0.250000` | `0.047231` | PASS |
| **Top-1 Token** | — | `actual=12095` vs `golden=12095` (`' Paris'`) | — | — | **MATCH** |

### 2.2 `Qwen3.5-0.8B`（混合 Gated DeltaNet + Full Attention + `attn_output_gate` + `partial_rotary_factor=0.25`，100% NPU 原生无 CPU 回退）
| 节点 | Shape | Cosine | MaxAbsErr | MeanAbsErr | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `embed` | `[5, 1024]` | `1.000000` | `0.000000` | `0.000000` | PASS |
| `layer_0_linear` | `[5, 1024]` | `0.999973` | `0.003906` | `0.000203` | PASS |
| `layer_3_full` | `[5, 1024]` | `0.999943` | `0.005859` | `0.000511` | PASS |
| `final_norm` | `[5, 1024]` | `0.999887` | `0.375000` | `0.044484` | PASS |
| `logits_last` | `[248320]` | **`0.999971`** | `0.171875` | `0.023586` | PASS |
| **Top-1 Token** | — | `actual=11751` vs `golden=11751` (`' Paris'`) | — | — | **MATCH** |

---

## 3. 真机吞吐、显存与冷启动实测（128 Prefill + 64 Decode）

| 模型 | 精度 / 模式 | AclGraph 捕获 | 加载耗时 | Prefill (128 tok) | Decode (64 tok) | HBM 占用 / 29.49 GiB | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3-0.6B`** | BF16 Eager | `0/28` | `5.45 s` | `67.48 tok/s` | `77.72 tok/s` (`12.87 ms`) | `2.35 GiB` | 贪心 20 tok 与 PyTorch 100% 一致 |
| **`Qwen3-0.6B`** | BF16 + AclGraph | **`28/28`** | `6.56 s` | **`147.07 tok/s`** | **`96.60 tok/s`** (`10.35 ms`) | `2.44 GiB` | Decode 实测 **+24.3%** |
| **`Qwen3-0.6B`** | W4A16 + AclGraph（缓存二次加载） | **`28/28`** | **`3.46 s`** | `128.35 tok/s` | `93.56 tok/s` (`10.69 ms`) | **`1.94 GiB`** | 首次量化 `15.31s` → 缓存加载快 **4.4x** |
| **`Qwen3.5-0.8B`** | BF16（早期 CPU 回退对照） | `0/24` | `8.19 s` | `21.85 tok/s` | `35.62 tok/s` (`28.08 ms`) | `3.00 GiB` | 修复前基线 |
| **`Qwen3.5-0.8B`** | BF16 100% NPU Eager | `0/24` | `8.32 s` | `64.63 tok/s` | `48.85 tok/s` (`20.47 ms`) | `3.22 GiB` | 原生 `BF16` DeltaRule + NPU Conv1d |
| **`Qwen3.5-0.8B`** | BF16 100% NPU + AclGraph | **`24/24`** | `7.86 s` | **`133.19 tok/s`** | **`53.48 tok/s`** (`18.70 ms`) | `3.31 GiB` | Prefill **6.1x**，Decode **+50.1%** |
| **`Qwen3.5-9B`**（19.33 GB） | BF16 Eager | `0/32` | `103.39 s` | `60.27 tok/s` | `26.18 tok/s` (`38.19 ms`) | `19.70 GiB` | 单卡 910B4 满血跑通 |
| **`Qwen3.5-9B`**（19.33 GB） | BF16 + AclGraph | **`32/32`** | `104.90 s` | **`141.78 tok/s`** | `26.01 tok/s` (`38.44 ms`) | `19.82 GiB` | 峰值宿主机 RSS 仅 **`2.56 GiB`** |
| **`Qwen3.5-9B`**（19.33 GB） | **W4A16 INT4 + AclGraph（缓存二次加载）** | **`32/32`** | **`38.96 s`** | `116.38 tok/s` | **`31.30 tok/s`** (`31.95 ms`) | **`10.28 GiB`** | HBM 省 **48.1%**，Decode **+20.3%**，缓存比首量化快 **7.1x** |

---

## 4. 在线服务与容错验证（`velta serve`）

在 910B4 上以 `velta serve --model Qwen3-0.6B --backend cann --acl-graph` 启动独立 NPU 工作线程服务实测：
- `GET /health`：毫秒响应 `{"device":"AscendNPU:0 (BF16)","model":"Qwen3-0.6B","status":"ok"}`（推理期不阻塞）。
- `GET /v1/models`：返回合规 OpenAI 模型列表。
- `POST /v1/chat/completions`：非流式 JSON 与 `stream: true` SSE 逐 Token 推流均正常输出。
- **中途断链容错**：生成 64 Token 途中 `0.3s` 强断 TCP，服务端立即取消生成、执行 `stream.synchronize()` 安全释放状态，随后 `/health` 立即返回 `200 OK`，零崩溃零泄漏。

---

## 5. 910B4 + CANN 9.2.1 一手硬件踩坑记录（已固化至代码）

1. **`aclnnChunkGatedDeltaRule` / `aclnnRecurrentGatedDeltaRule`**：910B4 上状态张量必须为 `BF16`（SLOG 明确提示 `FP32 initial_state is only supported on Ascend950`），`actualSeqLengths` / `ssmStateIndices` 必须为 `I32`，`beta` 为 `BF16`，`g` 为 `F32`。
2. **`aclnnCausalConv1dFn` / `aclnnCausalConv1dUpdate`**：CANN 9.2.1 在 910B4 未预置 `CausalConv1d` AI Core 算子二进制（`errno 561112 / 561002`）；通过纯 NPU Vector 核 4-tap `aclnnMul + aclnnInplaceAdd + aclnnSilu + d2d_async` 彻底消除 CPU 往返，精度 `0.999973` 且 Prefill 提速 `6.1x`。
3. **`aclnnPromptFlashAttentionV3`**：`sparseMode=0` + `attenMask=NULL` 会忽略 `nextTokens=0` 退化为双向注意力，必须常驻 `[2048, 2048]` 上三角 `U8` 因果掩码并配 `sparseMode=3`。
4. **`AclGraph` 零分配与指针隔离**：捕获前预分配独立 `CapturePool`、永久冻结 `graph_workspace` 与 `graph_rstd`，确保捕获期零 `aclrtMalloc` 且不受后续长上下文 Prefill 扩容释放影响。
5. **三库动态加载**：`aclCreateTensor` / `aclDestroyTensor` 位于 `libnnopbase.so`（非 `libopapi.so`），须先设 `ASCEND_COREDUMP_SIGNAL=none` 再按 `RTLD_NOW | RTLD_GLOBAL` 依次加载 `libascendcl.so` → `libnnopbase.so` → `libopapi.so`。
