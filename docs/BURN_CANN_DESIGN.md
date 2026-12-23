# Phase 4 `burn-cann` 架构与接口契约设计

> **状态**：本文保留 Stage 1 设计契约基线；后续 `crates/burn-cann` 实现、`< 500` 行模块化拆分、ARM64 交叉编译及 2026-12-23 Ascend 910B4 实测结果（标准环境与免 `set_env.sh` 均达成 `burn_cann_verify` **`11/11` PASS、退出码 `0`**，含 CNN/MLP/Transformer 前向、20 步 SGD/Adam 训练与 `0` HBM 漂移；`sha256=eaa0ef9bd3f85accc7ced3d4492b117fe9b9e5194237fbc39e7f8c184247f3be`）统一记录于 [ROADMAP.md](ROADMAP.md) 与 [../crates/burn-cann/README.md](../crates/burn-cann/README.md)。
> **目标**：在不修改上游 `tracel-ai/burn` 源码（零 Fork）的前提下，新增独立外置 crate `burn-cann`，复用 `velta-cann`（`88` 个已核验 ACLNN 算子，运行时 `dlopen`、零编译期 Ascend SDK 依赖），支持 MLP / Transformer / CNN 前向推理与 `burn-autodiff` 反向训练。

---

## 1. 上游 Burn 真源核验与依赖策略

### 1.1 上游源码与 Crates.io 发布核验

核验对象为上游 `tracel-ai/burn` 提交 `5b3703338cf036f9cf12c47453638af4d17a6a52`（工作区 `version = "0.23.0-pre.4"`、`edition = "2024"`）及 crates.io 在线元数据：

| Crate | 最新稳定版（2026-10-20） | 最新预发布版（2026-12-21） | 说明 |
| :--- | :---: | :---: | :--- |
| `burn-backend` | `0.22.1` | `0.23.0-pre.4` | 核心后端 Trait 与数据类型（依赖 `burn-std`） |
| `burn-tensor` | `0.22.1` | `0.23.0-pre.4` | 上层 `Tensor` API |
| `burn-autodiff` | `0.22.1` | `0.23.0-pre.4` | 自动微分包装器 `Autodiff<B>` |
| `burn-core` / `burn-nn` / `burn-optim` | `0.22.1` | `0.23.0-pre.4` | 模块定义、SGD / Adam 优化器 |
| `burn-flex` | `0.22.1` | `0.23.0-pre.4` | 纯 Rust CPU 后端，在 `0.23.0-pre.4` 取代 `burn-ndarray` |
| `burn-ndarray` | `0.22.1` | 无（已从主干移除） | 仅存在于 `<= 0.22.1` 发布线 |

> `burn` `0.22.1` 声明 `rust_version = "1.95"`，`0.23.0-pre.4` 声明 `rust_version = "1.96"`；本机工具链为 `rustc 1.99.1`。

### 1.2 零 Fork Crates.io 锁版本策略

- **首期锁定 `=0.22.1`**：直接依赖 crates.io 最新稳定版 `burn-backend = "=0.22.1"`、`burn-tensor = "=0.22.1"`、`burn-autodiff = "=0.22.1"`、`velta-cann`（路径或发布后版本）；`[dev-dependencies]` 同时挂载 `burn-ndarray = "=0.22.1"` 与 `burn-flex = "=0.22.1"`、`burn-nn = "=0.22.1"`、`burn-optim = "=0.22.1"`，满足路线图对 `burn-ndarray` 的数值对齐要求，规避 `-pre.*` 预发布接口变动。
- **`0.22.1` 与上游 HEAD（`0.23.0-pre.4`）的 4 项实测接口差异**（未来升级 `0.23.0` 稳定版时仅需调整以下 4 处）：
  1. `Backend` 超接口：`0.22.1` 不包含 `CollectiveOps<Self>`；`0.23.0-pre.4` 新增 `CollectiveOps<Self>`（13 个方法均带默认实现）。
  2. `*_into_data` 返回值：`0.22.1` 返回 `impl Future<Output = Result<TensorData, ExecutionError>> + Send`；`0.23.0-pre.4` 返回 `impl ReadFuture<TensorData>`（对任意满足 `Send` 的同类 `Future` 有全量实现）。
  3. `*_random` 参数：`0.22.1` 为 4 参数 `(shape, distribution, device, dtype)`；`0.23.0-pre.4` 增加第 5 参数 `key: RandomKey` 及 `Backend::next_random_key`。
  4. `FloatTensorOps` 方法数：`0.22.1` 为 128 个方法（无 `float_fmod` / `float_fmod_scalar`）；`0.23.0-pre.4` 为 131 个方法。
- **边界保持**：`velta-cann` 维持零额外运行时依赖与公共模块 `#![forbid(unsafe_code)]`；`burn-cann` 仅依赖 `velta-cann` 与 Burn 公共接口，不触碰 `crates/velta-infer` 与 `crates/velta-capi`。

---

## 2. 运行时、张量表示与 Trait 设计

```mermaid
flowchart LR
    U["burn-autodiff"] --> B["CannBackend"]
    B --> C["CannContext"]
    C --> R["Arc<CannRuntime>"]
    C --> W["Mutex<WorkspaceArena>"]
    C --> Q["临时显存队列"]
    R --> A["velta-cann AclnnOps"]
```

### 2.1 上游 `burn-backend` 接口覆盖清单

基于 `crates/burn-backend/src/backend/` 实读源码（`0.23.0-pre.4`）：

| Trait | 总方法数 | 必须实现 | 有默认实现 | 首期策略 |
| :--- | :---: | :---: | :---: | :--- |
| `BackendTypes` | 6 类型 | 6 | 0 | 浮点/整数/布尔共用 `CannTensor`；量化用 `CannQTensor`；图原语用 `GraphUnsupported` |
| `Backend` | — | 5 | 其余 | 实现 `name`、`seed`、`flush`、`dtype_usage`、`device_count`（`0.23` 加 `next_random_key`）；`sync` 调流同步与队列回收 |
| `FloatTensorOps<B>` | 131（`0.22.1`: 128） | 81 | 50 | 高频推理/训练算子走原生 ACLNN；缺少原生核的算子做组合或宿主回退 |
| `IntTensorOps<B>` | 107 | 65 | 42 | 基础算术/比较/索引/归约走原生 ACLNN；位运算与累计操作走组合或宿主回退 |
| `BoolTensorOps<B>` | 41 | 29 | 12 | 逻辑运算基于 `s_where` / `eq_tensor`；`bool_argwhere`、`*_nd` 沿用默认或宿主实现 |
| `ModuleOps<B>` | 70 | 23 | 47 | `conv2d`/`conv_transpose2d`/`avg_pool2d`/`max_pool2d_with_indices`/`interpolate` 走原生；`linear`/`embedding`/`layer_norm` 复用组合或直调；`attention` 首期走 `attention_fallback`；3D/形变卷积明确 `unimplemented!` |
| `ActivationOps<B>` | 14 | 0 | 14 | 覆盖 `relu`、`sigmoid`；`gelu` 保持默认 `erf` 路径（详见 3.2） |
| `QTensorOps<B>` | 81 | 9 | 72 | 实现 9 个必需方法（`q_from_data`、`quantize`、`dequantize`、`q_to_device`、`q_reshape`、`q_into_data`、`q_swap_dims`、`q_permute`、`q_flip`），`DTypeUsageSet` 首期返回空集 |
| `TransactionOps<B>` | 1 | 0 | 1 | 复用默认实现 |
| `DistributedOps<B>` | 7 | 0 | 7 | 单卡优先，复用默认实现 |
| `CollectiveOps<B>`（仅 `0.23+`） | 13 | 0 | 13 | 复用默认实现 |

### 2.2 核心数据结构契约

```rust
/// 设备句柄：使用外部设备类型编号（避开 RouterDeviceType 252..=255 保留区）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CannDevice {
    pub index: u16,
}

/// 单卡共享运行时上下文，按 device index 懒加载并常驻。
pub struct CannContext {
    pub runtime: Arc<CannRuntime>,
    pub workspace: Mutex<WorkspaceArena>,
    pub inflight: Mutex<Vec<DeviceBuffer>>,
    pub rng_state: Mutex<RngState>,
}

/// 浮点、整数、布尔张量统一底层表示。
#[derive(Clone, Debug)]
pub struct CannTensor {
    pub buf: DeviceBuffer,        // Arc 持有 HBM 分配块，O(1) clone，支持 is_unique()
    pub shape: Shape,             // 支持含 0 维度的空张量
    pub strides: Vec<usize>,      // 逻辑元素步长
    pub dtype: DType,             // Burn 运行时数据类型
    pub format: Format,           // velta-cann::Format::{Nd, Nchw, Ncl, FractalNz}
    pub device: CannDevice,
    pub runtime: Arc<CannRuntime>,
}

/// 量化张量容器（首期保留最小契约，待推理量化快路径扩展）。
#[derive(Clone, Debug)]
pub struct CannQTensor {
    pub codes: CannTensor,
    pub scheme: QuantScheme,
    pub scales: Vec<f32>,
    pub coarser: Option<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CannBackend;
```

- **线程上下文绑定**：每次下发 ACLNN 前按线程局部标记调用 `runtime.bind_current_thread()`，避免多线程测试或 `burn-autodiff` 跨线程调用时上下文未绑定。
- **单流序列化与临时显存生命周期**：所有提交在同一 `runtime.default_stream()` 上通过 `workspace.lock()` 串行化复用 `WorkspaceArena`；每次调用产生的临时输入/中间 `DeviceBuffer` 推入 `inflight`，仅在 `stream.synchronize()`（由 `*_into_data`、`Backend::sync`、`Backend::flush`、`memory_cleanup` 或阈值触发）成功后剔除 `buf.is_unique()` 为真的缓冲，防止异步流未结束前提前释放触发 Ascend `507035` 错误。
- **可变性判定**：`TensorMetadata::can_mut(&self)` 仅在 `self.buf.is_unique()` 且布局连续时返回 `true`；对共享切片与非连续视图统一按写时复制处理。
- **`Device` 映射**：`CannDevice::defaults()` 返回 `F32` / `I32` / `Bool(BoolStore::Native)`；`device_count` 调用 `CannRuntime::device_count()`（无驱动或失败时返回 `0`）。

### 2.3 数据类型（`DType`）映射边界

对照 `burn_std::DType` 与 `velta_cann::DType`（15 个枚举变体）：

| Burn `DType` | `velta_cann::DType` | `DTypeUsageSet` 声明 | 备注 |
| :--- | :--- | :--- | :--- |
| `F32`, `F16`, `BF16` | `F32`, `F16`, `BF16` | `Storage \| Arithmetic \| Accelerated` | 主计算精度，真机已验证 |
| `F64` | `F64` | `Storage` | 910B4 逐算子支持待全量核验，不作为默认浮点类型 |
| `Flex32` | 无 | `empty` | 避免改变语义精度 |
| `I8`, `I16`, `I32`, `I64`, `U8`, `U32` | 对应同名变体 | `Storage \| Arithmetic` | 默认索引类型 `I32`；`max_pool2d_with_indices` 输出 `I32`，按需 `aclnnCast` 至 `I64` |
| `U16`, `U64` | 无 | `empty` | `velta-cann` 暂未暴露 `ACL_UINT16`/`ACL_UINT64` |
| `Bool(Native \| U8)` | `Bool` | `Storage \| Arithmetic` | 1 字节/元素存储 |
| `Bool(U32)` | 无 | `empty` | 与 1 字节布局不匹配 |
| `QFloat(_)` | `I4`/`F8E4M3FN`/`F8E8M0`/`F4E2M1` 仅作底层保留 | `empty` | `MXFP4` 在 910B4 返回 `161002`（需 Ascend 950+） |

---

## 3. 算子映射表与关键语义防错

> **`velta-cann` 算子计数核对**：`AclnnOps` 共暴露 `89` 个公共方法，对应 `88` 个已核验 CANN 9.2.1 ACLNN 算子符号（`38` 基线 + `50` Tier-1）与 `1` 个便利封装 `incre_flash_attention_v4_paged`。
> **空张量前置规则**：所有算子在构造 `TensorView` 与调用 `aclnn*` 之前统一检查 `num_elements() == 0`；命中时直接返回零长度 `CannTensor`（`alloc_device(0)` 在 `velta-cann` 中零 `aclrtMalloc` 返回空缓冲）。

### 3.1 MLP / Transformer / CNN 前向与反向算子映射

| 类别 | Burn Trait 方法 | 执行策略 | 对应 `velta-cann` 接口或实现说明 |
| :--- | :--- | :--- | :--- |
| **数据搬运** | `*_from_data` / `*_into_data` / `*_empty` / `*_to_device` | 原生 | `alloc_device`、`h2d`、`d2h`（读前先 `stream.synchronize()` 并回收 `inflight`）；同设备 `to_device` 零拷贝克隆 |
| **基础二元** | `float_add/sub/mul/div`、`int_add/sub/mul/div` | 原生 | `add`（`alpha=1.0`）、`sub`（`alpha=1.0`）、`mul`、`div` |
| **标量二元** | `*_add_scalar/sub_scalar/mul_scalar/div_scalar` | 原生 / 组合 | `adds`（`Scalar`）、`muls`（`f32`）；`sub_scalar` 用 `adds(-s)`；`div_scalar` 用 `muls(1.0 / s)`（`I32` 整数标量走同形标量张量 + `div`） |
| **取余** | `float_remainder` / `float_fmod` / `int_remainder` | 组合 | `remainder`: `a - b * floor(a / b)`；`fmod`: `a - b * trunc(a / b)`；整除取余注意符号一致 |
| **幂与开方** | `float_powf_scalar_impl` / `float_sqrt` / `float_recip` | 原生 | `pow_tensor_scalar`、`sqrt`、`reciprocal`（`rsqrt` 可用于范数优化） |
| **双张量幂** | `float_powf` | 组合 / 宿主 | `lhs > 0` 时用 `exp(rhs * log(lhs))`；负底数/零底数边界按宿主逐元素回退 |
| **一元数学** | `abs`/`neg`/`exp`/`log`/`sin`/`cos`/`tanh`/`erf`/`floor`/`ceil`/`round`/`sign` | 原生 | 直接对应 `abs`/`neg`/`exp`/`log`/`sin`/`cos`/`tanh`/`erf`/`floor`/`ceil`/`round`/`sign` |
| **派生一元** | `expm1`/`log1p`/`tan`/`sinh`/`cosh`/`trunc` | 组合 | `exp(x)-1`、`log(1+x)`、`sin/cos`、`(exp(x)∓exp(-x))*0.5`、`sign(x)*floor(abs(x))` |
| **反三角/双曲** | `acos`/`acosh`/`asin`/`asinh`/`atan`/`atanh`/`atan2` | 宿主回退 | `velta-cann` 暂无对应符号，低频算子通过 `d2h -> libm -> h2d` 完成 |
| **比较** | `*_equal`/`not_equal`/`greater`/`greater_equal`/`lower`/`lower_equal` 及 `*_elem` | 原生 | `eq_tensor`/`ne_tensor`/`gt_tensor`/`ge_tensor`/`lt_tensor`/`le_tensor`（标量版本构造广播常量张量） |
| **条件与掩码** | `*_mask_where` / `*_mask_fill` / `clamp_min/max` | 原生 / 组合 | `s_where(mask, value, tensor, out)`（注意参数顺序）；`mask_fill` 配 `inplace_fill_scalar`；极值可用 `maximum`/`minimum` |
| **布尔逻辑** | `bool_not`/`bool_and`/`bool_or`/`bool_equal` | 组合 / 原生 | `s_where` 组合或 `eq_tensor`；`bool_xor` 复用默认 |
| **归约** | `*_sum` / `*_sum_dim` / `*_mean_dim` / `*_argmax` / `*_argmin` / `*_max_dim` / `*_min_dim` | 原生 / 组合 | `reduce_sum`、`argmax`、`argmin`、`max_dim`/`min_dim`、`amin`/`amax`、`min_all`/`max_all`；`mean_dim` 用 `reduce_sum` + `muls(1/len)` |
| **累计与排序** | `*_cumsum`/`cumprod`/`cummin`/`cummax`；`*_sort`/`argsort` | 宿主回退 | 排序沿用 Burn 默认 `try_read_sync` 宿主路径；累计算子走宿主回退 |
| **矩阵乘** | `float_matmul` / `int_matmul` | 原生 / 宿主 | 2D 用 `mm`、3D 用 `bmm`、高维或广播用 `matmul`；`int_matmul` 按需转浮点或宿主回退 |
| **视图与切片** | `reshape`/`swap_dims`/`permute`/`expand`/`slice`/`slice_assign`/`flip`/`unfold` | 原生 / 组合 | 连续 `reshape` 零拷贝改元数据；非连续 `swap_dims`/`permute`/`expand`/`slice` 通过 `TensorView::with_strides` + `inplace_copy` 物化；`slice_assign` 写目标子视图前先做写时复制检查；`flip`/`unfold` 走宿主回退 |
| **索引与散射** | `*_select` / `*_select_assign` / `*_gather` / `*_scatter` | 原生 / 宿主 | `select` 用 `index_select`；`select_assign(Add)` 用 `index_add`；`gather` 用 `gather`；`scatter(Assign/Mul)` 用 `scatter(reduce=0/2)`、`scatter(Add)` 用 `scatter_add`；`Min/Max` 及 `*_nd` 走宿主回退 |
| **类型转换** | `float_cast` / `int_cast` / `*_into_float` / `*_into_int` | 原生 | `cast`（目标为 `I32`/`I64`/`F32`/`F16`/`BF16` 等） |
| **随机数** | `float_random` / `int_random` | 原生 / 宿主 | 均匀/正态浮点分布用 `inplace_uniform`（`u64` 种子/偏移）与 `inplace_normal`（`i64` 种子/偏移）；整数随机或特殊分布走宿主 RNG + `h2d` |
| **激活函数** | `relu`/`sigmoid`/`softmax`/`log_softmax`/`gelu` | 原生 / 默认 | 覆盖 `relu`、`sigmoid`；`gelu` 保持 Burn 默认 `erf` 组合；`softmax`/`log_softmax` 保持默认组合确保 `burn-autodiff` 梯度与 `burn-ndarray` 一致 |
| **Linear / Embedding** | `linear*` / `embedding` / `embedding_backward` | 组合 / 原生 | `linear` 及三项反向复用 Burn 默认（底层为 `matmul`/`swap_dims`/`reduce_sum`/`add`）；`embedding` 可直调原生 `embedding`，反向复用默认 `index_select` + `index_add` |
| **归一化 / 注意力** | `layer_norm` / `batch_norm*` / `attention` | 默认组合 | 全部复用 Burn 默认分解（底层均为原生 ACLNN），`burn-autodiff` 自动求导；`prompt_flash_attention_v3` 留作后续无掩码前向优化项 |
| **CNN 卷积** | `conv2d` / `conv_transpose2d` / `conv1d` 及反向 | 原生 / 组合 | `convolution`（`transposed=false/true`，`velta-cann` 自动把 `Nd` 升格为 `NCHW`/`NCL`）；`conv2d_x_backward`、`conv2d_weight_backward`、`conv2d_bias_backward` 全部复用 Burn 默认组合 |
| **CNN 池化** | `avg_pool2d` / `max_pool2d` / `max_pool2d_with_indices` 及反向 | 原生 / 组合 / 宿主 | `avg_pool2d` 用 `avg_pool2d`；`max_pool2d` 转发 `max_pool2d_with_indices` 并丢弃索引（910B4 无 `aclnnMaxPool2d`）；`max_pool2d_with_indices_backward` 基于 `scatter_add` 在 NPU 上计算；`avg_pool2d_backward` 与 `adaptive_avg_pool2d*` 走宿主回退 |
| **上采样** | `interpolate` / `interpolate_backward` | 原生 / 宿主 | `Nearest`/`Linear` 用 `upsample_nearest_2d`/`upsample_bilinear_2d`；`Cubic` 与反向走宿主回退 |
| **暂不支持** | `deform_conv2d*`、`conv3d`、`conv_transpose3d`、`*_pool3d*` | 明确报错 | 返回 `unimplemented!` 并指明缺失算子 |
| **位运算** | `bitwise_*` | 宿主回退 | 暂无 ACLNN 符号，低频路径走 `d2h -> CPU -> h2d` |

### 3.2 已实测的 CANN 9.2.1 语义陷阱（必须规避）

1. **`aclnnGelu` 模式差异**：910B4 上实测 `aclnnGelu` 为 `tanh` 近似（`err_tanh=2.38e-7`，`err_erf=4.66e-4`），而 Burn `ActivationOps::gelu` 默认实现采用精确 `erf` 公式；因此首期 `burn-cann` 不覆盖 `gelu`，继续走基于原生 `aclnnErf` 的精确实现，确保前向与反向梯度均对齐 `burn-ndarray`。
2. **`aclnnRound` 舍入一致**：910B4 实测 `aclnnRound` 采用偶数舍入，恰好与 Burn `float_round` 接口约定完全一致，可直接直调。
3. **`aclnnSWhere` 参数顺序**：Burn 为 `mask_where(tensor, mask, value)`（`mask` 为真取 `value`），而 `aclnnSWhere(condition, x, other, out)` 为真取 `x`，封装时须传入 `(mask, value, tensor, out)`。
4. **RNG 参数类型差异**：`inplace_uniform` 的 `seed`/`offset` 为 `u64`，`inplace_normal` 的 `seed`/`offset` 为 `i64`，转换时显式截断/映射。
5. **空间算子格式自动升格**：`convolution`（1D）、`upsample_nearest_1d` 需 `ACL_FORMAT_NCL`；2D 池化与上采样需 `ACL_FORMAT_NCHW`；`velta-cann` 已在 FFI 内自动将 `Format::Nd` 升格（1D `bias` 保持 `ND`）。
6. **`aclnnCausalConv1dFn` / `aclnnCausalConv1dUpdate` 不可用**：CANN 9.2.1 在 910B4 未内置对应预编译核，1D 卷积统一走通用 `aclnnConvolution`。

---

## 4. 昇腾 910B4 书面真机验收计划（全部待实测）

| 验收项 | 验证内容 | 合格红线 | 当前状态 |
| :--- | :--- | :--- | :---: |
| **离线编译与打包** | Windows/Linux 无 Ascend SDK 环境下 `cargo check`、`cargo clippy -- -D warnings`、`cargo package -p burn-cann --list` | `0` 错误、`0` 警告、零编译期 SDK 依赖 | 待实施 |
| **基础算子自检** | 一元/二元/比较/归约/索引/视图/矩阵乘/卷积/池化/上采样及 0 元素空张量用例 | 相对 `burn-ndarray`（`F32`）全部通过，无 `507035` / 越界报错 | 待实测 |
| **前向推理精度** | 标准 MLP（含 `Linear` + `ReLU`/`GELU`）、小型 Transformer 块（`LayerNorm` + 多头注意力）、CNN（`Conv2d` + `MaxPool2d` + `Linear`） | 相对 `burn-ndarray`（`F32`）输出余弦 **`>= 0.9995`** | 待实测 |
| **Autodiff 反向训练** | `Autodiff<CannBackend>` 配合 `Sgd` 与 `Adam` 执行多步训练（至少 20 步） | 损失函数单调下降；首步关键权重梯度相对 `Autodiff<NdArray>`（`F32`）余弦 **`>= 0.999`** | 待实测 |
| **显存泄漏检查** | 连续 10 轮前向 + 反向 + `step` + `sync`，读取 `CannRuntime::mem_info()` | 稳态 `free_bytes` 漂移 `0` 字节（或 `< 0.1%` 且不随轮次单调增长） | 待实测 |
| **免脚本环境验证** | 在清除 5 个昇腾路径/加载器环境变量下执行验收二进制 | 自动寻库并退出码 `0` | 待实测 |

---

## 5. 发布与后续扩展边界

1. 首期完成 910B4 全部验收后，将 `burn-cann` 发布至 Crates.io（与 `velta-cann` 协同版本化）。
2. `0.23.0` 正式版发布后，按 1.2 节 4 项差异完成升级，并将参考测试依赖切换至 `burn-flex`。
3. 后续性能优化项（不在首期验收范围）：`PromptFlashAttentionV3` 推理加速、`FractalNZ` 权重缓存、`AclGraph` 静态推理图捕获、补齐 `avg_pool2d_backward` 与 `bitwise_*` 的原生 ACLNN 探针绑定。
