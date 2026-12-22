# `burn-cann`

面向华为昇腾 CANN 9.x 的独立 Burn 后端 crate，复用 `velta-cann` 的运行时动态加载接口，零编译期昇腾 SDK 依赖，全库 `#![forbid(unsafe_code)]`。

> **当前状态（2026-12-22）**：已完成离线检查（`clippy` `0` 警告、`9/9` 单测、`cargo package --list --allow-dirty` 退出码 `0`）与 ARM64 交叉编译（`5,636,216` 字节）。在 Ascend 910B4 真机首轮运行 `burn_cann_verify` 结果为 **`8/9` 通过、退出码 `1`（`status="fail"`）**：MLP/Transformer 前向、Autodiff 10 步训练与首步梯度对齐、10 轮 HBM 零漂移均通过；`reduce_and_matmul_parity` 因 `RankMismatch { left: 3, right: 2 }` panic 失败，待修复并在真机重测至 `9/9`。

## 依赖策略

- 锁定 crates.io 稳定版 `burn-backend = "=0.22.1"` 与 `burn-tensor = "=0.22.1"`（零 Fork），不修改上游 Burn 源码。
- 开发测试依赖挂载 `burn-autodiff = "=0.22.1"` 与 `burn-ndarray = "=0.22.1"`，用于 CPU 参考输出与梯度对齐。
- 本 crate 声明独立 `[workspace]` 表，可单独构建、测试和打包；待 `velta-cann` 发布至 crates.io 后再协同发布。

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

## 真机验收程序与实测结果（2026-12-22）

`examples/burn_cann_verify.rs` 在昇腾 910B4 上输出单对象 JSON，覆盖基础算子对齐、MLP 与 Transformer 前向推理（余弦 `>= 0.9995`）、`Autodiff<CannBackend>` 10 步训练与首步梯度对齐（余弦 `>= 0.999`）以及 10 轮显存漂移检查。

实测环境：GitCode Notebook · `NPU 1 Chip 0` · Ascend `910B4`（`32768 MB` HBM）· `npu-smi 25.5.1` · `CANN 9.2.1`（`V100R001C12SPC002B201`）· `aarch64`；ARM64 产物 `5,636,216` 字节，远端 `sha256sum` 校验通过（`d04cd2d7fe3057e5e498b167cb96645b09e445bfc844844a1d21e1eca40d4656`）。

| 检查项 | 实测结果 | 状态 |
| :--- | :--- | :---: |
| 整程序汇总 | `passed=8`、`total=9`、`status="fail"`、退出码 `1` | 失败 |
| MLP 前向推理（相对 `burn-ndarray`） | `forward_mlp_cosine=0.9999999999999911`（阈值 `>= 0.9995`） | 通过 |
| Transformer 前向推理（相对 `burn-ndarray`） | `forward_transformer_cosine=0.9999999999999973`（阈值 `>= 0.9995`） | 通过 |
| Autodiff 首步梯度对齐 | `autodiff_grad_cosine=0.9999999999999932`（阈值 `>= 0.999`） | 通过 |
| Autodiff 10 步 SGD 训练 | `autodiff_loss_monotonic=true`（`0.1443883180618286` → `0.12126147747039795`） | 通过 |
| 10 轮 HBM 泄漏检查 | `free_before=31153864704`、`free_after=31153864704`、`total=31662800896`、`drift_bytes=0`、`drift_pct=0.0` | 通过 |
| `reduce_and_matmul_parity` | `src\ops_float.rs:142:32` panic：`burn-cann float_matmul failed: InvalidShape("RankMismatch { left: 3, right: 2 }")` | 失败 |

待完成事项：
- [ ] 修复 `float_matmul` 对 3D × 2D 广播矩阵乘的处理，并在 Ascend 910B4 重新运行 `burn_cann_verify` 确认 `9/9` 通过。
- [ ] 补充独立 CNN 前向、Adam 优化器、20+ 步训练与免 `set_env.sh` 专项真机验收。
- [ ] 待上述修复重测通过且 `velta-cann` 发布至 crates.io 后，协同发布 `burn-cann`。
