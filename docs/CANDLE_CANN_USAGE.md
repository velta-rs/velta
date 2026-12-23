# Candle Ascend CANN 后端接入与使用说明

> **基线信息**：基于上游 `huggingface/candle` 提交 `e3e84bd`（分支 `feat/cann-backend`，最新提交 `f7dbd5f`，补丁包 `scratch/candle-cann-backend.patch`）。依赖 `velta-cann` 通过运行时 `dlopen` 加载昇腾动态库，编译阶段不依赖 CANN SDK 头文件。

---

## 1. 依赖配置与 `[patch.crates-io]`

本地补丁的 `candle-core/Cargo.toml` 当前采用仓库内相对路径以便离线构建：

```toml
[dependencies]
velta-cann = { path = "../../../crates/velta-cann", optional = true }
```

在独立应用或尚未合并上游 PR 的外部工程中使用时，可先将 `candle-core/Cargo.toml` 中的依赖改为版本声明（待 `velta-cann` 发布至 crates.io 后直接生效），再在工程根目录 `Cargo.toml` 使用 `[patch.crates-io]` 指向 Git 仓库或本地目录：

```toml
[dependencies]
candle-core = { git = "https://github.com/huggingface/candle.git", features = ["cann"] }
# 或使用已应用 candle-cann-backend.patch 的本地副本
# velta-cann = "0.1"  # crates.io 发布后占位版本

[patch.crates-io]
# 发布前指向 Git 仓库（crates.io 发布后可移除此段）
velta-cann = { git = "https://gitcode.com/u011089432/velta.git", package = "velta-cann" }
# 若使用已应用补丁的本地 candle 目录，可同时覆盖 candle-core
# candle-core = { path = "./candle/candle-core" }
```

应用补丁方式（在目标 `candle` 仓库 `e3e84bd` 基线上）：

```bash
git am /path/to/candle-cann-backend.patch
# 或仅工作区应用
git apply /path/to/candle-cann-backend.patch
```

---

## 2. 编译与运行命令

### 2.1 无 SDK 主机离线验证

启用或关闭 `cann` 特性均不需要安装 Ascend CANN SDK：

```bash
# 默认特性回归检查
cargo test -p candle-core --lib

# 启用 cann 特性检查全部目标
cargo check -p candle-core --features cann --all-targets
```

### 2.2 交叉编译 ARM64 产物

面向昇腾服务器（`aarch64-unknown-linux-gnu`）交叉编译时，建议显式设置 `RUSTFLAGS="-C target-cpu=generic"`，避免编译参数带入与目标机不兼容的指令集选项：

```bash
# PowerShell
$env:RUSTFLAGS = "-C target-cpu=generic"
cargo zigbuild --release --target aarch64-unknown-linux-gnu `
  -p candle-core --example cann_verify --features cann
```

```bash
# Linux / macOS
RUSTFLAGS="-C target-cpu=generic" cargo zigbuild --release \
  --target aarch64-unknown-linux-gnu -p candle-core --example cann_verify --features cann
```

### 2.3 真机运行

`velta-cann` 会自动按环境变量、`latest` 与版本号降序扫描 `/usr/local/Ascend` 下的动态库，跳过 `stub/` 目录，并自动补设未定义的 `ASCEND_HOME_PATH` / `ASCEND_TOOLKIT_HOME` / `ASCEND_OPP_PATH` / `ASCEND_AICPU_PATH`，同时预加载运行时所需插件库。因此无需先执行 `set_env.sh` 即可运行：

```bash
./cann_verify
```

在代码中使用时，直接通过 `Device::new_cann(0)` 或 `Device::cann_if_available(0)` 创建设备；未开启 `cann` 特性时，`dummy_cann_backend` 占位类型会返回 `Error::NotCompiledWithCannSupport`。

---

## 3. Ascend 910B4 实测结果与语义说明

### 3.1 实测数据（CANN 9.2.1，2026-12-22）

| 验证项 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| 离线单测（默认特性） | `cargo test -p candle-core --lib`：`24/24` 通过 | 0 失败、0 忽略 |
| 离线检查（`--features cann --all-targets`） | 退出码 `0` | 0 错误、0 警告 |
| ARM64 产物大小（`cann_verify`） | `4,406,760` 字节（`4.20 MiB`） | release + `cargo zigbuild` |
| `cann_verify` 算子与模型模块校验 | **`63/63` PASS**（退出码 `0`，`failed=[]`） | `F32`，对照 `Device::Cpu` |
| 连续 10 轮 HBM 泄漏检查 | `free_before=31136083968`、`free_after=31136083968`、`drift_pct=0.0000` | 0 字节显存漂移（阈值 `<= 1.0%`） |
| 底层 `velta-doctor`（清除 5 个昇腾环境变量） | `88/88` 符号、`52/52` Tier-1、BF16 MM `cosine=0.999999` | 自动定位 `/usr/local/Ascend/ascend-toolkit/latest` |

`cann_verify` 覆盖范围：全部 19 项 `UnaryOp`、6 项 `BinaryOp`、6 项 `CmpOp`（精确 `U8`）、5 项 `ReduceOp`（`argmin`/`argmax` 精确 `U32`）、`affine`/`powf`/`elu`/`where_cond`、`gather`/`index_select`/`scatter_set`/`scatter_add_set`/`index_add`、1D/2D 卷积与转置卷积、2D 平均/最大池化、1D/2D 上采样、2D/3D `matmul`、转置连续拷贝、RNG（`rand_uniform`/`rand_normal`），以及 Llama/BERT/Whisper 三类代表模型模块校验。

### 3.2 真实预训练权重端到端实测（2026-12-23，Ascend 910B4 · CANN 9.2.1）

新增 `candle-nn` 的 `Device::Cann` 分发与 `candle-transformers` 的 `candle_real_verify` 示例，并在 `cann_backend/mod.rs` 引入 `inflight` 延迟释放队列（阈值 `256` 块或 `512 MiB`）避免异步核函数执行期间提前 `aclrt_free`。在免费 `4C/8GB` 910B4 容器上实测结果（退出码 `1`，**`3/4`** 通过）：

| 模型 / 检查项 | 实测指标 | 状态 |
| :--- | :--- | :---: |
| `Qwen/Qwen3-0.6B` | `logits_cosine=0.9999999999975063`，`max_abs_err=0.00004625`，`top1_match=true`（`12095` `" Paris"`），8-token：`" Paris. The capital of Italy is Rome"`（prefill `3.9s`，decode `0.4s`） | PASS |
| `Qwen/Qwen3-Embedding-0.6B` | `dim=1024`，`min_cosine=0.9999999999943101`，`max_abs_err=3.77e-7`（CPU `5.2s` → NPU `5.1s`） | PASS |
| `openai/whisper-large-v3-turbo` | `mel_shape=[1, 128, 3000]`，`encoder_cosine=0.9999998412130338`，`max_abs_err=0.02752`，`transcript_match=true`（CPU 与 NPU 均为 `32` token / `"And"`；编码器 `47.8s` → `0.5s`，解码 `13.5s` → `0.4s`） | PASS |
| 冷启动至结束 HBM 差值（红线 `<= 1.0%`） | `drift_bytes=470376448`（`448.59 MiB`），`drift_pct=1.4856%`（`free_before=31209177088`，`free_after=30738800640`） | FAIL（待稳态复测） |

说明：冷启动读取 `free_before` 时 `WorkspaceArena` 仅为初始 `16 MiB`，运行三组大模型后扩展至峰值常驻并叠加 CANN 首次算子缓存；`candle_real_verify` 在 `step > 0` 传入单 token 而 `TextDecoder::forward` 从位置 `0` 切 `positional_embedding`，故 CPU/NPU 一致解码出 `"And"`。详细归档见 [ACCEPTANCE_ROUTE_C_MODELS.md](ACCEPTANCE_ROUTE_C_MODELS.md)。

### 3.3 算子语义差异处理

- **`unary_round`**：首轮真机验证为 `62/63`，唯一差异是 `unary_round`（`cos=0.986258`、`max_err=1.000000`）。原因是 `aclnnRound` 采用 IEEE-754 银行家舍入（round-half-to-even），而 Candle CPU（`f32::round`）与 CUDA（`roundf`）采用远离零半值舍入（half-away-from-zero）。后端已改为组合实现 `sign(x) * floor(abs(x) + 0.5)`，二轮实测 `63/63` 通过。
- **`gelu` 与 `gelu_erf`**：910B4 CANN 9.2.1 上实测确认 `aclnnGelu` 为 `tanh` 近似模式，直接用于 `UnaryOp::Gelu`；`UnaryOp::GeluErf` 使用精确组合式 `0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))` 实现。
- **GGUF 量化存储**：`Device::Cann` 暂不实现 GGUF 量化存储，调用相关接口时显式返回不支持错误。

---

## 4. 上游 PR 检查清单与待完成项

### 4.1 提交上游 PR 前检查清单

- [ ] `velta-cann` 发布至 crates.io，并将 `candle-core/Cargo.toml` 中的本地相对路径替换为正式版本号（`0.1`）。
- [ ] 复核改动面（当前 `22` 个文件，`+3439 / -6` 行），确认未引入多余依赖或无关改动，且不包含任何本机路径或凭据。
- [ ] 确认无 Ascend SDK 的 CI 环境能通过 `cargo test -p candle-core --lib` 与 `cargo check -p candle-core --features cann --all-targets`。
- [ ] 与上游维护者确认新增公共接口命名：`DeviceLocation::Cann { npu_id }`、`Device::Cann`、`Storage::Cann`、`CustomOp*::cann_fwd`。
- [ ] 在 PR 说明中写明 `unary_round` 舍入语义差异、`aclnnGelu` 近似模式、`GGUF` 暂不支持边界及 910B4 实测命令与结果。

### 4.2 尚未完成的验证项（待实测）

- **稳态 HBM 双轮复测与 Whisper 全序列解码**：三大真实权重数值对齐已于 `2026-12-23` 实测通过，但预热后双轮稳态 HBM 漂移复测（排查 `448.59 MiB` 一次性差值）及 Whisper 全序列完整句子转录仍待实机补充。
- **多数据类型算子矩阵复测**：`cann_verify` 当前以 `F32` 对照为主（及离散输出 `U8`/`U32`），`BF16`/`F16`/`F64`/`I16`/`U32` 全算子组合兼容性仍待补充实机测试。
- **crates.io 发布与上游提交**：`velta-cann` 正式发布及向 `huggingface/candle` 提交 PR 尚未执行。
- **Ascend 950PR 复测**：原生 `FP8`/`MXFP4` 能力尚未在 950PR 硬件上实测，当前相关占位类型继续返回不支持错误。
