# Velta — Qwen4-35B-A3B 昇腾 910B4 真机完整验收报告

> **测试范围**：单卡华为昇腾 `Ascend 910B4 (32GB)` + `CANN 9.2.1` 上针对真实开源权重 **`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`**（`45.72 GB` / `42.61 GiB`，34 分片，`10,240` 个 W4A16 路由专家 + `128` 分片 `160,003,584` 行 FP8 PLE + 27 层 ViT + 4 路 MoE MTP）的端到端实测归档。
> **执行纪律（`MISTAKE-014`）**：全部 T1–T5 指标均基于真实权重与公开数据集在 910B4 实机跑出，未达完全一致的子项（如 T1.3 BF16 舍入措辞差异）与预热现象（如 T5.3 冷启动页面换入）均如实标注。

---

## 1. 测试环境、产物与离线准入（G0–G2）

| 项目 | 实测值 |
| :--- | :--- |
| **硬件环境** | GitCode Notebook `NPU basic · 1 * NPU 910B (910B4, 32GB HBM, 可用 29.49 GiB) · 16v CPU (aarch64) · 64GB RAM · 100G 盘` |
| **系统与 CANN** | `ubuntu22-cann9.2.1-python3.11-jupyter:v1.1.0-notebook` · `CANN 9.2.1` · `velta doctor` **`38/38` ACLNN 算子 PASS**（含 `aclnnSwiGlu` 与 `aclnnGroupedMatmulV4/WeightNz`） |
| **验收权重** | `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`（34 `.safetensors` 分片，`42.61 GiB`，40 层 3:1 GDN + QSA，256 路由专家 top-8，128 分片 FP8 PLE） |
| **实测代码基线** | 全量 T1–T5 验收基线 `836a532`（T1–T5 覆盖 `101f9e4..5050c15`）；910B4 极限性能推进实测覆盖 `18049fe`（融合 `gate_up_proj` + `81/81` `AclGraph` + NPU QSA 打分 + 真 `B>1` 批解码）、`caa68ff` / `519df70`（单核 `aclnnSwiGlu` + `S>=2` 批量规约）与 **`dbd7297`**（`aclnnGroupedMatmulV4` W4A16 ND 三核 MoE） |
| **ARM64 发布体积** | `velta` = **`4.8 MiB`**（`< 5 MiB`）；`libvelta_capi.so` = **`3.4 MiB`**（`< 4 MiB`） |
| **G0 静态检查与单测** | `cargo clippy --workspace --all-targets -- -D warnings` **`0` 警告**；`cargo test --workspace` **`159/159` 通过**；`crates/velta-infer` 保持 `#![forbid(unsafe_code)]`；`secret_audit.py` **`[AUDIT PASSED]`** |
| **G1 逐层黄金校准** | 对照官方 `modeling_qwen4_moe.py` 独立导出 `f64` 参考（`S=14 > budget=8`，含段中 EOS 与 3 种 PLE 模式）：CPU FP32 全 7 层余弦 **`1.000000`**（`MaxAbsErr <= 1e-6`，Top-1 `28 == 28`）；**910B4 真机 CANN BF16** `velta verify`：`embed 0.999999`、`layer.0 0.999966`、`layer.1 0.999900`、`layer.2 0.999802`、`layer.3 0.999590`、`final_norm 0.999597`、`logits 0.999552`，Top-1 **`28 == 28` MATCH**（**PASS**） |
| **G2 独立双审** | 2 名独立只读审稿人两轮复核官方源码一致性与边界安全：**`0 P0 / 0 P1` PASS** |

---

## 2. 总览判定表（910B4 全项实测）

| 编号 | 验收项 | 关键实测结果 | 判定 |
| :---: | :--- | :--- | :---: |
| **T1.1** | 全量加载与 HBM/RSS | `40/40` 层、`10,240/10,240` W4A16 专家 100% HBM 常驻（`offloaded=0`）、128 分片 `160,003,584` 行 FP8 PLE（`DiskMapped`）；HBM **`26.23 / 29.49 GiB`**（`< 26.5 GiB`）；主机峰值 RSS **`1.44 GiB`** | **`[PASS]`** |
| **T1.2** | PLE `disk` vs `pinned` 逐位一致 | 英文数学 / 中文问答 / Python 代码 3 题 × 128 tok（384/384 tok）**100% 逐 token 完全一致**；`DiskMapped` 峰值 RSS **`1.44 GiB`** vs `PinnedHost` **`20.51 GiB`**（省 **`19.07 GiB`** 内存，延迟差 `< 1%`） | **`[PASS]`** |
| **T1.3** | 原生 4 路 MoE MTP（`--mtp-steps 2`） | `10,496/10,496` 常驻，HBM `26.81 GiB`；接受率 **`67.3%–67.6%`**；`velta bench` Decode **`6.76 -> 7.09 tok/s`（`+4.9%`）**；两者均算出精确答案 `75 km/h`，但 BF16 NPU `M=1` vs `M=3` Cube 分块舍入导致 `<think>` 内出现轻微措辞分叉（CPU FP32 单测 100% 逐位一致） | **`[PARTIAL]`** |
| **T1.4** | `WikiText-2` 困惑度与真机黄金校验 | `velta eval-ppl`（`4,562` tokens，`max_seq_len=1024, stride=512`，8 窗）：`mean_nll = 1.962851`，**`ppl = 7.1196`**；910B4 CANN BF16 `velta verify` 最低余弦 `0.999552`、Top-1 匹配 | **`[PASS]`** |
| **T2.1** | `GSM8K` 数学推理（100 题） | **`96 / 100`（`96.0%`）**，超过 `>= 85%` 合格线 | **`[PASS]`** |
| **T2.2** | `MMLU-Pro` 综合学科（100 题十选一） | **`67 / 100`（`67.0%`）**（`reasoning_effort=none` 直答模式），覆盖多学科无崩溃 | **`[PASS]`** |
| **T2.3** | `BFCL` 函数调用（50 题） | 对齐官方 `chat_template.jinja` XML `<tool_call>` 与 `tool_choice="required"` 后：**`50 / 50`（`100.0%`）** JSON 与 Schema 全合法（超过 `>= 99%`） | **`[PASS]`** |
| **T2.4** | `reasoning_effort` 四档（4×5 题） | 平均思考字符严格单调：**`none 0.0 -> low 588.0 -> medium 2,312.8 -> high 3,066.0`**；`none` 档零 `<think>` 泄漏，其余三档 `</think>` 100% 闭合且输出完整答案 | **`[PASS]`** |
| **T3.1** | `4K / 16K / 32K / 64K` 分块 Prefill 与显存曲线 | 单次加载全梯度零 OOM、零 `507035`；Prefill **`306.0 -> 287.0 -> 238.0 -> 171.2 tok/s`**，HBM **`25.78 -> 25.93 -> 26.11 -> 26.74 GiB`** 线性增长；日志确认 `kv_len=4096, budget=2048` 触发 QSA 稀疏选块 | **`[PASS]`** |
| **T3.2** | `4K–64K × 10%/50%/90%` 12 针 NIAH | **`12 / 12`（`100.0%` 召回）**，覆盖至 `65,101` 真实 prompt tokens（达到 `>= 99%` 合格线） | **`[PASS]`** |
| **T3.3** | `LongBench` HotpotQA（20 题） | 子串精确命中 **`13 / 20`（`65.0%`）**，平均 **`F1 = 0.475`**，20/20 HTTP 200 | **`[PASS]`** |
| **T4.1** | 多格式 / 多分辨率 / 多图视觉 | 4/4 PASS：`224×224` PNG 辨色、`800×400` JPEG 左右分色、`1024×768` 高清文字 OCR（精准识别 `VELTA910B4`）、双图对比；ViT 双向注意力 100% NPU 执行 | **`[PASS]`** |
| **T4.2** | `OCRBench` 公开图文基准（30 题） | **`26 / 30`（`86.7%`）**，30/30 HTTP 200 零崩溃 | **`[PASS]`** |
| **T4.3** | 恶意图像防护与恢复 | 损坏 PNG `400`、非图像文本 `400`、`17 MiB` 超大包 `400`（`HTTP body exceeds 16 MiB`）；后续恢复探测 `HTTP 200` | **`[PASS]`** |
| **T5.1** | `PrefixCache` 冷热真 TTFT A/B | 流式首 token TTFT：冷启动 `150.13s` -> 同问热命中 **`1.73s`（`-98.85%`、`86.8×` 加速，输出 100% 逐字一致）**；同系统前缀不同提问 **`1.66s`（`-98.90%`、`90.6×` 加速）**，`reused_tokens = 11,694` | **`[PASS]`** |
| **T5.2** | `1 / 4 / 8` 并发 SLA 与遥测 | `24/24` 成功、`0` 错误；`conc=1` TTFT P50 `1.44s` / `6.07 tok/s`；HBM 漂移 `-0.77%`、VmRSS 漂移 `+0.59%`（全 6 项检查 `PASS`） | **`[PASS]`** |
| **T5.3** | `>= 600s` 随机断连混沌压测 + `/metrics` | 连续 3 轮 600s（`> 30 min`，`121` 请求 = `95` 成功 + `26` 强断 + **`0` 错误**）；稳态 600s 轮（`664.96s`，`32/9/0`）：HBM 空闲漂移 **`-0.25%`**、VmRSS 漂移 **`+0.08%`**（空闲漂移 `+0.68%`），`passed: true`；`/metrics` 与实测计数对齐 | **`[PASS]`** |
| **T5.4** | 全量 AEAD 加密 + ARM64 `libvelta_capi.so` | ① `ChaCha20-Poly1305` 加密全量 34 分片 / 95,849 张量（`43,586.56 MiB`，`290.78s`），错密钥 `8.36s` 拒载（`AEAD authentication failed`），正确密钥纯内存解密输出 `391`；② `libvelta_capi.so` 真机加载 `Qwen4-35B-A3B` 完成同步生成（`42`）、流式取消返回 **`VELTA_ERR_CANCELLED (9)`** 并释放 HBM 回落至 `2,917 MB` | **`[PASS]`** |

---

## 3. 分项原始实测数据与复现命令

### 3.1 T1：加载、PLE 放置对照、MTP 与困惑度

- **T1.2 `DiskMapped` vs `PinnedHost` 对照**（3 条确定性提示词 × 128 tok，`temperature=0`）：

| 模式 | 加载耗时 (s) | 峰值 `npu-smi` HBM (MB) | 峰值 Host RSS (MiB) | 3 题延迟 (s) | 384/384 逐字一致 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`--ple-mode disk`** | `258.07` | `29,191 / 32,768` | **`1,473.6` (`1.44 GiB`)** | `21.07 / 19.95 / 20.83` | 基准 |
| **`--ple-mode pinned`** | `274.08` | `29,190 / 32,768` | `21,005.6` (`20.51 GiB`) | `20.85 / 20.21 / 20.56` | **3/3 (100%)** |

- **T1.3 原生 4 路 MoE MTP（`--mtp --mtp-steps 2`）**：
  - `velta bench --prompt-len 256 --gen-len 64 --ple-mode disk --paged-kv --nz --acl-graph`：
    - Base：`6.76 tok/s`（`147.99 ms/tok`），HBM `26.23 GiB / 29.49 GiB`，`resident=10240/10240`
    - MTP (`k=2`)：**`7.09 tok/s`（`141.04 ms/tok`，`+4.9%`）**，接受率 **`37/55`（`67.3%`）**，HBM `26.81 GiB / 29.49 GiB`，`resident=10496/10496`
  - `velta run`（`en_math`, 128 tok）：Base `6.7 tok/s` vs MTP `6.8 tok/s`（接受率 `73/108 = 67.6%`）；两者均给出正确结果 `75 km/h`，因 BF16 NPU `M=1` 与 `M=3` Cube 矩阵乘累加顺序差异，在 `<think>` 内近零差值 logits 处出现轻微措辞分叉（`t1_3_mtp_vs_base_exact = false`，CPU FP32 单测逐位一致）。
- **T1.4 `WikiText-2` 困惑度**：
  - 命令：`velta eval-ppl --model $WORK/qwen4_35b --text-file wikitext2_eval_slice.txt --backend cann --ple-mode disk --paged-kv --nz --max-seq-len 1024 --stride 512`
  - 结果：`4,562` tokens / `8` windows / `257.11s` -> **`mean_nll = 1.962851`**，**`ppl = 7.1196`**。

### 3.2 T2：公开权威能力、工具调用与思考预算（`velta serve` 黑盒）

- 启动命令：`velta serve --model $WORK/qwen4_35b --backend cann --ple-mode disk --paged-kv --prefill-chunk-size 2048 --nz --acl-graph --max-seq-len 65536 --max-concurrency 4 --host 127.0.0.1 --port 8080`
- 评测命令：`python3 tools/eval/run_qwen4_910b4.py t2 --url http://127.0.0.1:8080 --data-dir $WORK/eval_data --results-dir $WORK/results --gsm8k-limit 100 --mmlu-limit 100 --bfcl-limit 50`

| 子项 | 数据集与样本 | 实测得分 | 备注 |
| :--- | :--- | :---: | :--- |
| **T2.1** | `openai/gsm8k` (`test`, `100` 题) | **`96 / 100` (`96.0%`)** | `reasoning_effort=none`，`max_tokens=384` |
| **T2.2** | `TIGER-Lab/MMLU-Pro` (`test`, `100` 题均匀采样) | **`67 / 100` (`67.0%`)** | 十选一多学科，`reasoning_effort=none`，`max_tokens=256` |
| **T2.3** | `BFCL_v3_simple` (`50` 题) | **`50 / 50` (`100.0%`)** | 演进历程：旧 JSON 模板 `30/50` -> 对齐官方 XML `40/50` -> 接入 `tool_choice="required"` **`50/50`** |

- **T2.4 `reasoning_effort` 四档实测（5 道数学/算法题 × 4 档）**：

| 档位 | `max_tokens` | 平均完成 Token | 平均思考字符 | `<think>` 闭合率 | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`none`** (`off`) | `256` | `256.0` | **`0.0`** | 零 `<think>` 泄漏 | 官方模板预填 `<think></think>` 直接给答案（519–770 字符） |
| **`low`** (`low`, 预算 `256`) | `448` | `448.0` | **`588.0`** | `5 / 5` (`100%`) | 思考字符 342–822，答案 372–732 字符 |
| **`medium`** (`high`, 预算 `1024`) | `1280` | `1280.0` | **`2,312.8`** | `5 / 5` (`100%`) | 思考字符 1,101–3,364，答案 608–931 字符 |
| **`high`** (`xhigh`, 留白保护) | `1800` | `1785.2` | **`3,066.0`** | `5 / 5` (`100%`) | 思考字符 1,163–4,721，答案 763–1,649 字符 |

### 3.3 T3：4K–64K 长上下文、QSA 稀疏激活与全深度召回

- **MoE 批量 Prefill 优化收益**：将 `SparseMoe::forward` 中多 token 阶段的 `S × K` 逐行 `aclnnInplaceAdd`（2048 chunk 触发 `655,360` 次启动）改为 K-major `embedding + mul + 7×inplace_add`（降为 `360` 次，减少 **1,820×**），910B4 真实 Prefill 吞吐从 **`~42 tok/s`** 跃升至 **`306 tok/s`（@4K） / `238 tok/s`（@32K） / `171 tok/s`（@64K）**（提速约 **`5.5×–7.3×`**）。
- **T3.1 单次加载全梯度压测**（`velta bench --prompt-lens 4096,16384,32768,65536 --gen-len 32 --ple-mode disk --paged-kv --prefill-chunk-size 2048 --nz`，单次加载 `257.53s`，峰值 `npu-smi` HBM `30,407 / 32,768 MB`，日志确认 `[velta] QSA sparse selection activated (kv_len=4096, budget=2048, compressed_groups=512/1024)`）：

| 上下文长度 | Prefill 耗时 (s) | Prefill 吞吐 (tok/s) | Decode 吞吐 (tok/s) | Decode 单步 (ms/tok) | `velta` HBM (GiB / 29.49) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`4,096`** | `13.38` | **`306.02`** | **`6.29`** | `158.92` | `25.78` |
| **`16,384`** | `57.10` | **`286.95`** | **`5.01`** | `199.80` | `25.93` (`+0.15`) |
| **`32,768`** | `137.69` | **`237.98`** | **`3.95`** | `253.09` | `26.11` (`+0.33`) |
| **`65,536`** | `382.86` | **`171.18`** | **`2.77`** | `360.78` | `26.74` (`+0.96`) |

- **T3.2 多深度 NIAH 矩阵（12 / 12 = 100.0% 召回）**：

| 目标梯度 | 实测 `prompt_tokens` | `10%` 深度 | `50%` 深度 | `90%` 深度 | `npu-smi` HBM (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`4K`** *(优化前 `790a15b`)* | `3,912` | PASS (`98.5s`) | PASS (`99.4s`) | PASS (`98.1s`) | `29,275–29,311` |
| **`16K`** *(优化前 `790a15b`)* | `16,154` | PASS (`386.6s`) | PASS (`393.5s`) | PASS (`387.2s`) | `29,271–29,341` |
| **`32K`** *(优化后 `c5b3651`)* | `32,485` | PASS (`141.1s`) | PASS (`142.3s`) | PASS (`142.4s`) | `29,286–29,298` |
| **`64K`** *(优化后 `c5b3651`)* | `65,101` | PASS (`383.4s`) | PASS (`390.7s`) | PASS (`391.2s`) | `29,220–29,227` |

- **T3.3 `LongBench` HotpotQA（20 题）**：`substring_match = 13 / 20`（`65.0%`），`avg_f1 = 0.475`。

### 3.4 T4：纯 Rust 多模态视觉理解

- 将 ViT 27 层双向自注意力迁至 NPU（`OpBackend::gqa_attention_bidirectional`，`head_dim=72` 走 Cube `mm + muls + softmax + mm`，提交 `1bb7edb`）后，`1024×768` 高清图端到端耗时由 CPU 挂起降至数秒级：
  - **T4.1（4/4 PASS）**：`png_224_blue` -> `blue`；`jpg_800x400_split` -> `Left: red. Right: green.`；`png_1024x768_ocr` -> **`VELTA910B4`**；`multi_image_diff` 准确区分图 1 纯蓝与图 2 左红右绿。
  - **T4.2（`OCRBench` 30 题）**：**`26 / 30`（`86.7%`）**（分阶段 `9/10 -> 18/20 -> 26/30`），零崩溃。
  - **T4.3（恶意输入防护）**：`corrupt_png` `HTTP 400`、`non_image_text` `HTTP 400`、`17 MiB` 超大载荷 `HTTP 400`（`HTTP body exceeds 16 MiB`）、恢复探测 `HTTP 200`（`OK.`）。

### 3.5 T5：前缀缓存、并发吞吐、600s 混沌压测、加密与 C-ABI

- **T5.1 `PrefixCache` 真 TTFT A/B**（流式 SSE 首 token 计时，`~5.8K` 共享系统前缀）：
  - 冷启动：`ttft = 150.129s`（`total = 154.072s`）
  - 热命中（同提示词）：**`ttft = 1.730s`（`-98.85%`、`86.78×` 加速）**，`cold_vs_warm_same_exact = true`
  - 热命中（换新问题共享系统前缀）：**`ttft = 1.658s`（`-98.90%`、`90.55×` 加速）**；`/metrics`：`hits 0 -> 2`，`reused_tokens = 11,694`。
- **T5.2 并发 `1 / 4 / 8` 实测（`t5-serve`，`24/24` 全成功、`0` 错误，`checks` 6/6 PASS）**：

| 并发 | 完成 / 强断 / 错误 | TTFT P50 (s) | TTFT P99 (s) | TPOT Mean (ms) | ITL P99 (ms) | 聚合输出 (tok/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `8 / 0 / 0` | `1.438` | `1.993` | `146.65` | `164.81` | `6.07` |
| **`4`** | `8 / 0 / 0` | `1.840` | `5.422` | `632.29` | `1989.04` | `6.04` |
| **`8`** | `8 / 0 / 0` | `24.774` | `46.894` | `634.20` | `2487.59` | `6.05` |

  - 遥测：HBM `29,176 -> peak 30,015 -> end 29,173 MiB`（漂移 **`-0.77%`**，`stable`）；VmRSS `2,017.6 -> end 2,029.5 MiB`（漂移 **`+0.59%`**，`stable`）。
- **T5.3 `>= 600s` 随机断连混沌压测（4 并发、`25%` 中途强断 TCP）**：
  - 含 `PrefixCache` 冷启动轮（`654.78s`，`31` 完成 / `9` 强断 / `0` 错误）：HBM `29,193 -> peak 30,062 -> end 29,224 MiB`（空闲漂移 `+0.11%`，`stable`）；VmRSS 因冷启动 `PrefixCache` 缓存写入从 `1,994.2` 升至 `2,100.7 MiB`（`+106.5 MiB`，受限于 `512 MiB` 上限后持平）。
  - 无前缀缓存稳态 600s 轮（`--no-prefix-cache`，冷启动 `DiskMapped` `RssFile` 页表预热平顶至 `1,673.86 MiB` 后连续运行 `664.96s`，`32` 完成 / `9` 强断 / **`0` 错误**，`4,096` tok @ `6.16 tok/s`，`TTFT P50 = 1.633s`）：
    - **HBM**：`initial 29,278 -> peak 30,363 -> end 29,204 MiB`（空闲漂移 **`-0.25%`**，`hbm_stable = true`）
    - **VmRSS**：`initial 1,673.86 -> baseline 1,683.86 -> end 1,685.29 MiB`（漂移 **`+0.08%`**，空闲漂移 **`+0.68%`**，`rss_stable = true`）
    - **`passed = true`**；同进程累计 3 轮 600s（`> 30 min`，`121` 请求）：`ok = 95 / error = 0 / cancelled = 26 / active = 0`。
- **T5.4a 全量 `ChaCha20-Poly1305` AEAD 加密**：
  - `velta encrypt` 加密全量 `34` 分片 / `95,849` 张量（`43,586.56 MiB`）耗时 `290.78s`（`rc = 0`）；
  - 错密钥加载 `8.36s` 立即拦截（`rc = 1`，`ChaCha20-Poly1305 AEAD authentication failed for tensor 'model.language_model.embed_tokens.weight'`）；
  - 正确密钥 `--ple-mode pinned` 纯内存流式解密加载并推理（`542.78s`，`rc = 0`），精确输出 `<think>391</think>391`。
- **T5.4b ARM64 `libvelta_capi.so`（`3.2 MiB`）实机 `ctypes`**：
  - `velta_engine_load` `status=0`（`261.75s`）；`velta_generate` `status=0`（精确输出 `42`）；`velta_generate_stream` 第 3 块主动取消返回 **`VELTA_ERR_CANCELLED (9)`**；`velta_engine_free` 后 HBM 完整释放回空闲 `2,917 / 32,768 MB`。

---

## 4. 910B4 单卡极限性能推进实测（`18049fe` -> `caa68ff` / `519df70` -> `dbd7297`）

在完成 T1–T5 完整验收基线（`836a532`）后，针对 910B4 单卡的 5 项核心瓶颈逐项拆解优化并全部通过独立双审（`0 P0 / 0 P1`）与真机实测验证：
1. **融合 `gate_up_proj` + 单核 `aclnnSwiGlu`**：全部 `10,240` 个常驻 W4A16 专家、共享专家与稠密 MLP 在加载期零额外显存横向拼接 `[K, I] + [K, I] -> [K, 2*I]`，并用单核 `aclnnSwiGlu` 替代 `split + silu + mul`；
2. **Qwen4 四流超连接 `81/81` `AclGraph` 全捕获**：将每层 `attn_hc + project_pre`（40 图）、`project_post + attn_hc.combine + mlp_hc + router + shared_expert`（40 图）与 `final_hc + lm_head`（1 图）收拢为 `81/81` 静态解码图；
3. **零拷贝 `S=1` 切分、单核带步长 Partial RoPE 与 NPU 侧 `linear_nt` QSA 索引打分**：消除 64K QSA CPU 端 8,390 万次点积循环与 Prefill 逐头 RoPE 拷贝循环；
4. **真 `B > 1` 连续批解码（`UnifiedModel::decode_batch` -> `velta serve`）**：合并所有并发请求的高权重投影与 `lm_head` 访存，仅对无权重的逐槽位状态核心（GDN / QSA / KV / PLE）做切分；
5. **`aclnnGroupedMatmulV4 (W4A16 ND)` 三核分组 MoE 快路径**：通过缓存 `192 KiB` 全零 `antiquantOffset` 满足 CANN 9.2.1 `CheckGroupedMatmulAntiQuant` 要求，将每层 `8~102` 个激活专家压缩为 `grouped gate_up` + `aclnnSwiGlu` + `grouped down` 3 次 NPU 发射，并配合 `S=1` `[1, K] @ [K, H]` 单 GEMM 规约与 `S>=2` K-major 规约。

### 4.1 单路 Prefill / Decode 与显存演进对照（`velta bench`，`--ple-mode disk --paged-kv --prefill-chunk-size 2048 --nz --acl-graph`）

| 指标 / 上下文 | 验收基线 (`836a532`) | 图捕获 + QSA + 融合 (`18049fe`) | + `aclnnSwiGlu` (`519df70`) | + `GroupedMatmulV4` (`dbd7297`) | 相对基线提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AclGraph` 静态解码图** | `1/1` (`head=1/1`) | **`81/81`** | **`81/81`** | **`81/81`** | 覆盖全 40 层前后半段 |
| **Prefill `256`** | — | `210.17 tok/s` | `219.55 tok/s` | **`457.48 tok/s`** (`559.6 ms`) | **`2.18×`** *(vs `18049fe`)* |
| **Prefill `4K`** | `306.02 tok/s` | `363.48 tok/s` | `331.07` *(同配置 `caa68ff` `462.35`)* | **`767.65 tok/s`** (`5.34 s`) | **`2.51×`** *(较早期 42 tok/s 达 `18.3×`)* |
| **Prefill `16K / 32K / 64K`** | `287.0 / 238.0 / 171.2` | `316.0 / 257.6 / 185.7` | **`320.3 / 277.9 / 195.7`** | *(`dbd7297` 未单独重跑 16K–64K 梯度)* | **`+14.3%`** *(@64K 实测)* |
| **Decode `256`** | `6.76 tok/s` (`148.0 ms`) | `10.17 tok/s` (`98.4 ms`) | `10.40 tok/s` (`96.2 ms`) | **`17.03 tok/s`** (**`58.73 ms/tok`**) | **`2.52×`** |
| **Decode `4K` (QSA 稀疏)** | `6.29 tok/s` (`158.9 ms`) | `9.80 tok/s` (`102.0 ms`) | `9.37 tok/s` (`106.7 ms`) | **`15.60 tok/s`** (**`64.11 ms/tok`**) | **`2.48×`** |
| **Decode `16K / 32K / 64K`** | `5.01 / 3.95 / 2.77` | **`9.71 / 9.35 / 9.05`** | `9.54 / 8.58 / 8.86` | *(`dbd7297` 未单独重跑 16K–64K 梯度)* | **`3.27×`** *(@64K 实测)* |
| **HBM 占用 (`256 / 4K / 64K`)** | `26.23 / 25.78 / 26.74 GiB` | `25.36 / 25.73 / 27.01 GiB` | `25.36 / 25.84 / 27.02 GiB` | **`25.34 / 25.79 GiB`** | 零回归且更省显存 |

### 4.2 并发连续批解码吞吐对照（`velta serve --max-concurrency 16`，`t5-serve` 16 题 × 64 max_tokens）

| 并发数 | 基线 (`836a532`, 串行轮询) | `519df70` (批解码 + SwiGlu) | **`dbd7297`** (+ `GroupedMatmulV4`) | TTFT P50 (`dbd7297`) | TPOT Mean (`dbd7297`) | 相对基线提升 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `6.07 tok/s` | `8.68 tok/s` | **`14.44 tok/s`** | **`0.559 s`** | **`62.09 ms`** | **`2.38×`** |
| **`4`** | `6.04 tok/s` | `14.78 tok/s` | **`16.59 tok/s`** | **`1.229 s`** | `223.73 ms` | **`2.75×`** |
| **`8`** | `6.05 tok/s` | `17.92 tok/s` | **`21.43 tok/s`** | `2.610 s` | `339.32 ms` | **`3.54×`** |
| **`16`** | *(未批处理 ~`6.05`)* | `20.81 tok/s` *(`caa68ff` `21.62`)* | **`25.97 tok/s`** | `4.174 s` | `555.34 ms` | **`4.29×`** |

- **稳定性与零精度退化复核（`dbd7297` 同进程 133 请求 `0` 错误、`0` 取消，累计生成 `9,983` tokens）**：
  - **显存与内存**：HBM 基线 `28,637 -> 峰值 30,754 -> 结束 28,383 MiB`（漂移 **`-0.89%`**，`stable`）；Host `VmRSS` 在 `conc=16` 一次性状态缓冲分配后稳定于 `2,328.9 MiB`（`2.34 GiB`）；
  - **16 路并发确定性数学**：**`16 / 16`（`100.0%`）**（`5.56 s` 全部精确，零跨槽位串扰）；
  - **`GSM8K` 回归抽检**：**`19 / 20`（`95.0%`）**；**`BFCL` 回归抽检**：**`20 / 20`（`100.0%`）**；`tool_choice`（`required` / `none` / 指定函数）**`3 / 3` PASS**；`reasoning_effort`（`none 0.0 -> low 604.4` 思考字符）严格单调；
  - **长上下文 NIAH（`18049fe`）**：`4K / 16K / 32K / 64K` 仍保持 **`12 / 12`（`100.0%`）** 全深度命中（64K 单题由 `383–391s` 降至 `345–351s`）。

---

## 5. 待 `Ascend 950PR (128GB)` 到卡复测项

以下项目依赖尚未到卡的 `Ascend 950PR (128GB)`，当前明确保持 **`[待到卡实测]`**：
- 官方 `Qwen/Qwen4-35B-A3B-FP8`（60.17 GB）与全量 `BF16`（113.65 GB）单卡全常驻（含 `--ple-mode hbm`）与精度对照；
- `128K / 256K / 512K` 上下文扩展与 `16 / 32 / 64` 高并发 `ShareGPT` 3 小时拷机；
- 原生 FP8 / MXFP4 硬件算子与 `FP32` DeltaNet 路径实测。
