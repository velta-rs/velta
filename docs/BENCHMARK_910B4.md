# Velta — 华为昇腾 910B4（CANN 9.2.1）真机验收与性能报告

> **实测日期**：2026-12-20
> **硬件环境**：GitCode Notebook 单卡 `Ascend 910B4`（`32768 MB` HBM，可用 `29.49 GiB`）· `aarch64` 鲲鹏 `4vCPU / 8GB RAM` · `Ubuntu 22.04.5 LTS`（`GLIBC 2.35`）· `CANN 9.2.1`（`npu-smi 25.5.1`）
> **交付产物**：纯 Rust 零 Python 单二进制 `velta`（`3.64 MiB`，`3,818,576` 字节，`aarch64-unknown-linux-gnu.2.28`，SHA256 `787a412cb410a5af3758c9940350db0ce1cfb83caa50e0c68007c77798ef97fc`），`velta-infer` 全程 `#![forbid(unsafe_code)]`，`velta-cann` 仅 `src/ffi/` 隔离 `unsafe`。

---

## 1. 工程质量与独立审查结论

| 验收项 | 实测结果 | 结论 |
| :--- | :--- | :---: |
| **`velta-cann` 独立安全/ABI 审查** | 全量 `36/36` CANN 9.2.1 算子原型与异步锁页 DMA / FractalNZ / MoE / PagedAttention 边界核对一致，0 P0 / 0 P1 | PASS |
| **`velta-infer` 独立引擎/数值审查** | Stage A 全量（含 `InflightTracker` 异步显存修复与空闲 KV 立即回收）多轮审查 0 P0 / 0 P1，全 Crate `#![forbid(unsafe_code)]` | PASS |
| **本地测试与静态检查** | `cargo test --workspace` **65/65 PASS**（`22` CANN + `34` 引擎单测 + `9` 集成/属性测试）；`cargo clippy --workspace --all-targets -- -D warnings` **0 警告** | PASS |
| **安全与密钥扫描（`MISTAKE-004`）** | `secret_audit.py` 0 明文密码/密钥/令牌 | PASS |
| **真机自检（`velta doctor --mxfp4`）** | `AscendNPU:0 (BF16)`，`29.49 GiB` 可用 HBM，`AclGraph=true`，`ACLNN ops=36/36`，`aclnnMm` `cosine=0.999999`；如实探测 `MXFP4`（`F4E2M1`/`F8E8M0`）在 910B4 返回 `161002`（需 Ascend 950+） | PASS |

---

## 2. 双架构逐层黄金对齐（Golden-Diff vs PyTorch BF16）

通过 `velta verify --min-cosine 0.9995 --backend cann` 在真实 910B4 上逐层比对（强制校验非空表、严格 EOF 与 Top-1 Token 一致）：

| 模型 | 关键节点 | `embed` | `layer_0` | `final_norm` | `logits_last` | Top-1 Token |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-0.6B`** | 标准 Transformer + QK-Norm + GQA | `1.000000` | `0.999986` | `0.999876` | **`0.999889`** | `12095` (`' Paris'`) **MATCH** |
| **`Qwen3.5-0.8B`** | 混合 Gated DeltaNet + Full Attn（100% NPU） | `1.000000` | `0.999973` | `0.999887` | **`0.999971`** | `11751` (`' Paris'`) **MATCH** |

---

## 3. 全型号单卡 910B4 真机吞吐与显存总表

覆盖稠密、混合线性注意力、原生 AWQ 32B、原生 GPTQ 30B-A3B 稀疏 MoE（`48` 层 × `128` 专家 = `6,144` 专家）全谱系，均在单张 32GB 910B4 + 8GB 主机内存容器内实测完成：

| 模型（权重体积） | 精度与加速配置 | AclGraph | Prefill | Decode | HBM / 29.49 GiB | 主机峰值 RSS / 关键结果 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3-0.6B`** | BF16 + AclGraph | `28/28` | `147.07 tok/s` | `96.60 tok/s` | `2.44 GiB` | 贪心 20 tok 与 PyTorch 100% 一致 |
| **`Qwen3.5-0.8B`** | BF16 100% NPU + 扩展 Graph + `FractalNZ` | **`49/49`** | **`450.95 tok/s`** | **`77.19 tok/s`** | `3.93 GiB` | Decode 较初期 `53.48` 提升 **`+44.3%`** |
| **`Qwen3.5-9B`** (19.33 GB) | BF16 + 扩展 Graph + `FractalNZ` | **`65/65`** | **`525.06 tok/s`** | **`34.28 tok/s`** | `21.87 GiB` | RSS `2.56 GiB`；Prefill 提速 `3.7x`，Decode **`+31.8%`** |
| **`Qwen3.5-9B`** (19.33 GB) | W4A16 缓存 + AclGraph | `32/32` | `116.38 tok/s` | `31.30 tok/s` | **`10.28 GiB`** | HBM 省 **48.1%**，缓存加载 `38.96 s`（快 `7.1x`） |
| **`Qwen3-8B-AWQ`** (6.10 GB) | 原生 AWQ + 扩展 Graph + `FractalNZ` | **`73/73`** | **`610.19 tok/s`** | **`56.02 tok/s`** | `9.10 GiB` | 零二次量化直载；RSS `2.31 GiB` |
| **`Qwen3-32B-AWQ`** (19.33 GB) | **原生 AWQ + Graph + NZ + PagedKV** | **`129/129`** | **`314.82 tok/s`** (`1,369` @1.7K) | **`20.31 tok/s`** (`18.67` PagedKV) | **`22.30 GiB`** | RSS **`2.32 GiB`**；10 题评测 **10/10**；4 路并发 + Tool Calling + 2K NIAH 全过 |
| **`Qwen3-30B-A3B-GPTQ-Int4`** (16.93 GB) | **原生 GPTQ MoE + Graph + NZ + PagedKV** | **`49/49`** | `27.80 tok/s` | `9.72 tok/s` | **`17.60 GiB`** | RSS `2.75 GiB`；6,144 专家直载；10 题评测 **10/10** |
| **`Qwen3-30B-A3B-GPTQ-Int4`** | **双流锁页异步卸载 (`--max-hbm-gib 16`)** | `49/49` | — | **`9.88 tok/s`** vs 同步 `9.28` | `<= 16 GiB` | 卸载 `1.15 GiB` 冷专家至锁页内存；异步双缓冲完全掩盖 PCIe 传输，较同步基线 **`+6.5%`** |

---

## 4. 长上下文（4K → 32K）、NIAH、并发混沌压测与商用加密验证

### 4.1 `Qwen3.5-0.8B` 长上下文线性扩展与 16K/32K NIAH 实测（`--paged-kv --acl-graph --nz`）

| 上下文长度 | Prefill 耗时与吞吐 | Decode (32 tok) | HBM 占用 / 29.49 GiB | 主机峰值 RSS | NIAH 精准召回 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`4,096 tok`** | `811.92 ms` (**`5,044.85 tok/s`**) | `72.23 tok/s` (`13.84 ms`) | `4.17 GiB` | `1.58 GiB` | — |
| **`16,384 tok`** | `3.41 s` (**`4,799.22 tok/s`**) | `69.97 tok/s` (`14.29 ms`) | `4.28 GiB` | `1.58 GiB` | `15,266 tok` 精准召回 `OMEGA-9481`（`8.7s`，**PASS**） |
| **`32,768 tok`** | `7.18 s` (**`4,562.08 tok/s`**) | `64.17 tok/s` (`15.58 ms`) | `4.19 GiB` | `1.58 GiB` | `30,064 tok` 精准召回 `VELTA-5279`（`11.8s`，**PASS**） |

> 另：`Qwen3-32B-AWQ` 在 `1,725 tok` NIAH 下 100% 精准召回 `ALPHA-7392`（Prefill `1,369 tok/s`）。

### 4.2 120 秒 5 并发随机强断混沌压测（`velta serve --max-concurrency 4 --paged-kv --acl-graph --nz`）

- **压测负载**：5 个并发客户端持续 120 秒混合发送流式 SSE、OpenAI Tool Calling、4K 提示词，并有 25% 概率在首包到达后立即暴力断开 TCP 连接。
- **吞吐与稳定性**：累计完成 **`286` 次请求**（`172` 次 SSE 流式共 `5,862` tok + `37` 次 Tool Calling + `77` 次主动中途断连），**`0` 次 HTTP 错误**、**`0` 次 Panic**，服务进程全程存活。
- **显存与内存无泄漏证据**：
  - 压测前预热空闲基线：HBM **`6,470 MiB`**，主机 RSS **`1,448.1 MiB`**。
  - 压测期间（30s / 60s / 90s / 120s）：HBM 稳定在 `6,906 ~ 7,189 MiB`，RSS 保持水平 **`1,456.9 → 1,456.9 → 1,457.0 → 1,457.1 MiB`**（`+0.2 MiB`）。
  - 压测结束空闲 2 秒后：HBM 立即回落至 **`6,498 MiB`**（相对基线仅 `+28 MiB` / `< 0.1%`），证实请求完成及异常中断后的 KV 显存即时回收有效。

### 4.3 `Qwen3-32B-AWQ` 服务能力与 `ChaCha20-Poly1305` 流式加密实测

- **OpenAI Tool Calling**：`Qwen3-32B-AWQ` 正确输出 `finish_reason="tool_calls"` 及合法 JSON 参数 `get_weather({"city":"Tokyo"})`；流式解析器遇到 `<think>` 或数学 `<` 符号时不会误拦截普通文本。
- **4 路并发 SSE + 中途强断**：`Qwen3-32B-AWQ` 4 路并发交错推流 + 中途断开单路后其余 3 路完整收尾、无崩溃。
- **RFC 8439 `ChaCha20-Poly1305` 权重加密**：`velta encrypt` 在 `12.57s` 内完成 `Qwen3.5-0.8B`（`488` 张量 / `1.66 GiB`）流式加密；缺密钥与错误密钥均被立即拒绝；通过 `--key-env` 注入正确密钥可流式解密加载至 HBM 并正常推理（Prefill `63.2 tok/s` / Decode `66.4 tok/s`），磁盘全程零明文落盘且自动禁用明文 `.velta-w4` 缓存。

---

## 5. 910B4 + CANN 9.2.1 一手硬件踩坑记录（均已固化至代码）

1. **长上下文异步 SMMU 访存错误（Ascend `507035` / `CheckSmmuFault = 1`）**：原先 `sync()` 在流同步后无条件清空 `inflight_bufs`，当 `S >= 4096` 触发 `512 MiB` 自动回收或 `PagedKvCache` 扩容时，仍在 Rust 调用栈上的活跃输入张量被移除引用计数并在随后的异步 `aclnnSilu` 执行期间被主机提前 `aclrtFree`。通过在 `DeviceBuffer` 新增 `is_unique()` 与 `InflightTracker::drain_after_sync()`（仅释放已无调用方引用的张量）彻底根治，`S=4096 / 16384 / 32768` 全程零报错。
2. **`aclnnChunkGatedDeltaRule` / `aclnnRecurrentGatedDeltaRule`**：910B4 要求状态张量为 `BF16`（`FP32` 状态仅 Ascend 950 支持），`actualSeqLengths` / `ssmStateIndices` 须为 `I32`，`beta` 为 `BF16`，`g` 为 `F32`。
3. **`aclnnCausalConv1dFn` / `aclnnCausalConv1dUpdate`**：CANN 9.2.1 在 910B4 未预置预编译核（`561112 / 561002`）；以纯 NPU Vector 核 4-tap 算子链替代，零 CPU 往返且精度 `0.999973`。
4. **`aclnnPromptFlashAttentionV3`**：必须常驻 `[2048, 2048]` 上三角 `U8` 因果掩码并配 `sparseMode=3`（`rightDownCausal`），硬件自动平铺支持 `S=32768`。
5. **`aclnnTransMatmulWeight` 与 `MXFP4` 边界**：`TransMatmulWeight` 支持 `BF16/F16/I8`（不接受 `I4/F32`）；`MXFP4`（`ACL_FLOAT4_E2M1=40` / `ACL_FLOAT8_E8M0=37`）在 910B4 返回 `161002`（留待 950PR Stage B 启用）。
6. **`AclGraph` 零分配与隔离冻结池**：捕获前预分配独立 `CapturePool`、永久冻结 `graph_workspace` 与 `graph_rstd`，确保捕获期零 `aclrtMalloc`，且扩大覆盖至全层 `AttnPre` + `GdnPre` + `MLP` + `Head`（最高 `129/129` 子图）。
7. **三库动态加载**：`dlopen` 前设 `ASCEND_COREDUMP_SIGNAL=none`，按 `RTLD_NOW | RTLD_GLOBAL` 依次加载 `libascendcl.so` → `libnnopbase.so` → `libopapi.so`。
