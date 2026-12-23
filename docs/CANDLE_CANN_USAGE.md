# Candle Ascend CANN 后端接入与使用说明

> **基线信息**：基于上游 `huggingface/candle` 提交 `e3e84bd`，公开 Fork 仓库 [`velta-rs/candle`](https://github.com/velta-rs/candle) 提供两条分支：精简 PR 分支 [`feat/cann-backend-pr`](https://github.com/velta-rs/candle/tree/feat/cann-backend-pr)（`58f1d96`，27 个文件 `+2731/-6`，单模块 `< 475` 行）与含完整验收示例分支 [`feat/cann-verify`](https://github.com/velta-rs/candle/tree/feat/cann-verify)（`6546205`，保留 `cann_verify` 与 `candle_real_verify`）。依赖已发布的 [`velta-cann 0.1.0`](https://crates.io/crates/velta-cann) 通过运行时 `dlopen` 加载昇腾动态库，编译阶段不依赖 CANN SDK 头文件。

---

## 1. 依赖配置与 `[patch.crates-io]`

`velta-rs/candle` 的 `candle-core/Cargo.toml` 已直接引用 crates.io 正式版 `velta-cann`：

```toml
[dependencies]
velta-cann = { version = "0.1.0", optional = true }
```

在独立应用或尚未合并上游 PR 的外部工程中使用时，在工程根目录 `Cargo.toml` 添加 `[patch.crates-io]` 指向公开仓库 [`https://github.com/velta-rs/candle`](https://github.com/velta-rs/candle)（如需同时运行 `cann_verify` / `candle_real_verify`，将 `branch` 改为 `"feat/cann-verify"`）：

```toml
[dependencies]
candle-core = { version = "0.11.1", features = ["cann"] }
candle-nn = { version = "0.11.1", features = ["cann"] }

[patch.crates-io]
candle-core = { git = "https://github.com/velta-rs/candle.git", branch = "feat/cann-backend-pr" }
candle-nn = { git = "https://github.com/velta-rs/candle.git", branch = "feat/cann-backend-pr" }
```

若基于本地上游 `candle` `e3e84bd` 手动合入，也可直接检出分支：

```bash
git clone https://github.com/velta-rs/candle.git
git -C candle checkout feat/cann-backend-pr
```

---

## 2. 编译与运行命令

### 2.1 无 SDK 主机离线验证

启用或关闭 `cann` 特性均不需要安装 Ascend CANN SDK：

```bash
# 默认特性回归检查
cargo test -p candle-core --lib

# 启用 cann 特性检查全部目标与静态检查
cargo check -p candle-core -p candle-nn --features cann --all-targets
cargo clippy -p candle-core -p candle-nn --features cann -- -D warnings
cargo test -p candle-core --features cann --lib cann_backend::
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

新增 `candle-nn` 的 `Device::Cann` 分发与 `candle-transformers` 的 `candle_real_verify` 示例，在 `cann_backend/mod.rs` 引入 `inflight` 延迟释放队列（阈值 `256` 块或 `512 MiB`）与 `bind_thread` TLS 快速路径，并补齐 `ArgSort::cann_fwd`、`copy2d` 改写与 Whisper 全序列解码。在 910B4 容器（`16C/64GB`）实测结果（提交 `7fab673`，退出码 `0`，**`4/4` PASS**）：

| 模型 / 检查项 | 实测指标 | 状态 |
| :--- | :--- | :---: |
| `Qwen/Qwen3-0.6B` | `logits_cosine=0.9999999999975063`，`max_abs_err=0.00004625`，`top1_match=true`（`12095` `" Paris"`），8-token：`" Paris. The capital of Italy is Rome"`（prefill `3.9s`，decode `0.4s`） | PASS |
| `Qwen/Qwen3-Embedding-0.6B` | `dim=1024`，`min_cosine=0.9999999999943101`，`max_abs_err=3.77e-7`（CPU `5.2s` → NPU `5.1s`） | PASS |
| `openai/whisper-large-v3-turbo` | `mel_shape=[1, 128, 3000]`，`encoder_cosine=0.9999998412130338`，`max_abs_err=0.02752`，`transcript_match=true`（`26/26` 全文一致：`"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."`；编码器 `18.3s` → `0.5s`，解码 `9.2s` → `0.5s`） | PASS |
| 稳态 HBM 漂移（红线 `<= 1.0%`） | `inflight_count=0`，`inflight_bytes=0`，`workspace_bytes=253.25 MiB`，`steady_drift_bytes=73199616`（`69.81 MiB`），**`steady_drift_pct=0.2312%`**（冷启动首轮含常驻工作区与算子缓存：`407.62 MiB` / `1.3499%`） | PASS |

详细归档见 [ACCEPTANCE_ROUTE_C_MODELS.md](ACCEPTANCE_ROUTE_C_MODELS.md)。

### 3.3 多数据类型矩阵（免 `set_env.sh`）与 `Qwen/Qwen3-4B-Instruct-2507` 实测（2026-12-23，提交 `78cdb82`）

- 底层修复：`velta-cann::ffi::aclnn::create_alpha_scalar` 按张量类型生成整数标量（`add`/`inplace_add`/`sub`/`muls`），避免 CANN `9.2.1` 报错 `161002 EZ1001`；`candle-core/src/cann_backend/mod.rs` 为 `DType::U32` 提供无损 `U32 -> I64` 升宽。
- 免 `set_env.sh` `./cann_verify`：**`67/67` PASS**（`BF16`/`F16`/`F64`/`I16`/`I64`/`U32`/`U8` 多数据类型矩阵，`free_before=31119306752`、`free_after=31119306752`、`drift_pct=0.0000`）。
- `Qwen/Qwen3-4B-Instruct-2507`（`8.04 GB`，3 分片）：**`PASS`**（`F32` `cosine=0.9999999999985543`、`max_abs_err=0.00005364418029785156`、`top1_match=true`；`BF16` `cosine=0.9999860830047341`、`max_abs_err=0.1667013168334961`、`top1_match=true`；8-token `" Paris. The capital of Germany is Berlin"`；第 2 轮预热稳态 HBM 漂移 `487,424` B / **`0.0015%`**）。

### 3.4 算子语义差异处理

- **`unary_round`**：首轮真机验证为 `62/63`，唯一差异是 `unary_round`（`cos=0.986258`、`max_err=1.000000`）。原因是 `aclnnRound` 采用 IEEE-754 银行家舍入（round-half-to-even），而 Candle CPU（`f32::round`）与 CUDA（`roundf`）采用远离零半值舍入（half-away-from-zero）。后端已改为组合实现 `sign(x) * floor(abs(x) + 0.5)`，二轮实测 `63/63` 通过。
- **`gelu` 与 `gelu_erf`**：910B4 CANN 9.2.1 上实测确认 `aclnnGelu` 为 `tanh` 近似模式，直接用于 `UnaryOp::Gelu`；`UnaryOp::GeluErf` 使用精确组合式 `0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))` 实现。
- **GGUF 量化存储**：`Device::Cann` 暂不实现 GGUF 量化存储，调用相关接口时显式返回不支持错误。

---

## 4. 上游 PR 检查清单与待完成项

### 4.1 提交上游 PR 前检查清单

- [x] `velta-cann 0.1.0` 已发布至 crates.io，`candle-core/Cargo.toml` 已改为 `velta-cann = { version = "0.1.0", optional = true }`。
- [x] `candle-core/src/cann_backend/` 已拆分为 6 个 `< 475` 行子模块，并补充 `candle-nn/benches/benchmarks/mod.rs` 的 `Device::Cann` 分支与 5 项离线单测。
- [x] 干净 PR 分支 [`velta-rs/candle` `feat/cann-backend-pr`](https://github.com/velta-rs/candle/tree/feat/cann-backend-pr)（`58f1d96`）已移除长验收示例（`27` 文件，`+2731 / -6`），确认不含任何本机路径或凭据。
- [x] 无 Ascend SDK 主机实测通过：`cargo test -p candle-core --lib`（`24/24`）、`cargo check -p candle-core -p candle-nn --features cann --all-targets`、`cargo clippy -p candle-core -p candle-nn --features cann -- -D warnings` 与 `cargo test -p candle-core --features cann --lib cann_backend::`（`5/5`）。注：本机未安装 `wasm32-unknown-unknown` target，待上游 CI 核验。
- [ ] 与上游维护者确认新增公共接口命名：`DeviceLocation::Cann { npu_id }`、`Device::Cann`、`Storage::Cann`、`CustomOp*::cann_fwd`。
- [ ] 在 PR 说明中写明 `unary_round` 舍入语义差异、`aclnnGelu` 近似模式、`GGUF` 暂不支持边界及 910B4 实测命令与结果。

### 4.2 尚未完成的验证项（待办）

- **上游 PR 提交**：`huggingface/candle` RFC Discussion 与 PR 文案已备好，待用户审阅确认后公开发布。
- **Ascend 950PR 复测**：原生 `FP8`/`MXFP4` 能力尚未在 950PR 硬件上实测，当前相关占位类型继续返回不支持错误。
