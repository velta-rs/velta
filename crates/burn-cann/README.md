# `burn-cann`

面向华为昇腾 CANN 9.x 的独立 Burn 后端 crate，复用 `velta-cann` 的运行时动态加载接口，零编译期昇腾 SDK 依赖，全库 `#![forbid(unsafe_code)]`。

> **当前状态（2026-12-23）**：已完成代码模块化拆分（`src/` 与 `examples/` 下全部 `.rs` 文件均 `< 500` 行，最长 `src/tensor.rs` 为 `497` 行）、离线检查（`clippy` `0` 警告、`10/10` 单测、`rustdoc` `0` 警告、`cargo package --list --allow-dirty` 退出码 `0`）与 ARM64 交叉编译（产物 `5,647,920` 字节）。在 Ascend 910B4 真机标准环境与清除 5 个昇腾环境变量下双跑 `burn_cann_verify` 均达成 **`11/11` 通过、退出码 `0`（`status="pass"`）**：基础算子与广播矩阵乘、MLP/CNN/Transformer 前向、Autodiff 20 步 SGD 与 Adam 训练及首步梯度对齐、10 轮 HBM 零漂移全部通过。

## 依赖策略

- 锁定 crates.io 稳定版 `burn-backend = "=0.22.1"` 与 `burn-tensor = "=0.22.1"`（零 Fork），不修改上游 Burn 源码。
- 开发测试依赖挂载 `burn-autodiff = "=0.22.1"` 与 `burn-ndarray = "=0.22.1"`，用于 CPU 参考输出与梯度对齐。
- 本 crate 声明独立 `[workspace]` 表，可单独构建、测试和打包；已协同 [`velta-cann 0.1.0`](https://crates.io/crates/velta-cann) 发布至 [`crates.io`](https://crates.io/crates/burn-cann)。

## 设计要点

- **设备与运行时**：`CannDevice` 使用外部设备类型编号 `200`（避开 Burn 保留区 `252..=255`），按设备索引懒加载 `CannContext`（含 `Arc<CannRuntime>`、默认 `16 MiB` 的 `Mutex<WorkspaceArena>`、临时显存跟踪队列与确定性 `RngState`）。
- **单流序列化与显存回收**：算子通过 `workspace` 锁在默认流上顺序提交，临时分配的 `DeviceBuffer` 放入跟踪队列，仅在 `stream.synchronize()` 完成后释放，避免提前释放引发昇腾 `507035` 错误。
- **语义对齐**：
  - `ActivationOps::gelu` 沿用 Burn 默认 `erf` 组合（因 910B4 上 `aclnnGelu` 为 `tanh` 近似）。
  - `FloatTensorOps::float_round` 直调 `aclnnRound`（偶数舍入，与 `burn-ndarray` 一致）。
  - `mask_where` 按 `(mask, value, tensor, out)` 顺序调用 `aclnnSWhere`。
  - `argmax`、`argmin`、`max_dim`、`min_dim` 将输出的 `I64` 索引转换为 Burn 要求的目标整数类型。
  - 空间卷积、池化与上采样由 `velta-cann` 自动完成 `ND -> NCL/NCHW` 布局转换。
  - 全部算子在构造视图前检查零元素形状，空张量直接返回零长度缓冲。

## 离线检查

```text
cargo clippy --all-targets -- -D warnings
cargo test
cargo package --list --allow-dirty
cargo zigbuild --release --example burn_cann_verify --target aarch64-unknown-linux-gnu.2.28
```

## 真机验收程序与实测结果（2026-12-23）

`examples/burn_cann_verify/` 在昇腾 910B4 上输出单对象 JSON，覆盖基础算子对齐、MLP/CNN/Transformer 前向推理（余弦 `>= 0.9995`）、`Autodiff<CannBackend>` 20 步 SGD 与 Adam 训练及首步梯度对齐（余弦 `>= 0.999`）以及 10 轮显存漂移检查。

实测环境：GitCode Notebook · Ascend `910B4`（`32768 MB` HBM）· `CANN 9.2.1` · `aarch64`；ARM64 产物 `5,647,920` 字节，远端 `sha256sum` 校验通过（`eaa0ef9bd3f85accc7ced3d4492b117fe9b9e5194237fbc39e7f8c184247f3be`）。

| 检查项 | 实测结果（标准环境 & 免 `set_env.sh` 环境） | 状态 |
| :--- | :--- | :---: |
| 整程序汇总（标准 / 免环境） | 均为 `passed=11`、`total=11`、`status="pass"`、`failed=[]`、退出码 `0`、零 stderr | 通过 |
| MLP 前向推理（相对 `burn-ndarray`） | `forward_mlp_cosine=0.9999999999999911`（阈值 `>= 0.9995`） | 通过 |
| CNN 前向推理（相对 `burn-ndarray`） | `forward_cnn_cosine=0.9999999999999873`（阈值 `>= 0.9995`） | 通过 |
| Transformer 前向推理（相对 `burn-ndarray`） | `forward_transformer_cosine=0.9999999999999973`（阈值 `>= 0.9995`） | 通过 |
| Autodiff 20 步 SGD 训练 | `grad_cosine=0.9999999999999932`、`monotonic=true`、`final_loss_diff=0.0`（`0.1443883180618286` → `0.10747790336608887`） | 通过 |
| Autodiff 20 步 Adam 训练（`lr=0.01`） | `grad_cosine=0.9999999999999957`、`decreasing=true`、`max_loss_diff=7.450580596923828e-9`、`final_param_cosine=0.9999999999999877`（`0.10904386639595032` → `0.025135155767202377`） | 通过 |
| 10 轮 HBM 泄漏检查（标准 / 免环境） | 标准 `31161143296` → `31161143296`；免环境 `31160827904` → `31160827904`（`total=31662800896`、`drift_bytes=0`、`drift_pct=0.0`） | 通过 |

待完成事项：
- [x] 修复 `float_matmul` 对 `3D × 2D` 广播矩阵乘的处理，并在 Ascend 910B4 验证通过。
- [x] 补充独立 CNN 前向、20 步 SGD / Adam（`lr=0.01`）训练、免 `set_env.sh` 专项真机验收（`11/11` PASS）及 `< 500` 行模块化拆分。
- [x] 已于 `2026-12-23` 协同 [`velta-cann v0.1.0`](https://crates.io/crates/velta-cann) 发布 [`burn-cann v0.1.0`](https://crates.io/crates/burn-cann) 至 crates.io。
