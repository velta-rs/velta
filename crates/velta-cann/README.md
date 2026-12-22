# `velta-cann`

Safe Rust runtime, dual-arena HBM allocator, verified ACLNN operator bindings, and `AclGraph` wrapper for Huawei Ascend CANN 9.x loaded dynamically at runtime via `dlopen`.

## Key Properties

- **Zero compile-time CANN dependency**: Loads `libascendcl.so`, `libnnopbase.so`, and `libopapi.so` at runtime (`RTLD_NOW | RTLD_GLOBAL` on Unix) so crates compile and run host tests on Linux, macOS, or Windows without Ascend SDK headers.
- **Zero-`set_env.sh` library auto-discovery**: Searches `LD_LIBRARY_PATH`, `ASCEND_HOME_PATH`, `ASCEND_TOOLKIT_HOME`, `ASCEND_AICPU_PATH`, `ASCEND_OPP_PATH`, and version-sorted `/usr/local/Ascend/{cann/latest,ascend-toolkit/latest,nnrt/latest,cann-*}` directories (never loading `stub/`), populates unset `ASCEND_HOME_PATH` / `ASCEND_TOOLKIT_HOME` / `ASCEND_OPP_PATH` / `ASCEND_AICPU_PATH`, and preloads ELF64 `DT_NEEDED` dependencies plus runtime plugins (`libruntime_v100.so` etc.) when `LD_LIBRARY_PATH` is unset.
- **Diagnostics with `aclGetRecentErrMsg()`**: Attaches CANN's recent error string (when available) to `CannError::AclStatus` across runtime init, graph capture, and ACLNN dispatch.
- **Signal safety**: Automatically sets `ASCEND_COREDUMP_SIGNAL=none` before `dlopen` so the Ascend driver does not hijack Rust panic/crash signals.
- **Strict `unsafe` isolation**: All `unsafe` FFI code is confined to the private `src/ffi/` module; every public module (`error`, `runtime`, `arena`, `aclnn`, `graph`) and the `velta-doctor` binary compile under `#[forbid(unsafe_code)]`.
- **Zero steady-state `aclrtMalloc`**: `WeightArena` (256-byte aligned bump allocator) and `WorkspaceArena` (reusable scratchpad with capture-freeze guards) prevent dynamic HBM allocation during steady-state inference and `AclGraph` capture.
- **Hardware auto-detection**: `CannRuntime::hardware_profile()` and `probe_symbols()` detect SoC family (`Ascend910B`, `Ascend950`, `Ascend310P`), HBM capacity, `AclGraph`, FractalNZ, MoE, Gated DeltaNet, and optional Ascend 950PR FP8/MXFP4 symbol availability.

## Core Types

- `CannRuntime`, `Stream`, `Event`, `DeviceBuffer`, `HostPinnedBuf`, `LoadedLibraries` — RAII device lifecycle, resolved library metadata, H2D/D2H/D2D sync and async pinned DMA transfers.
- `DType`, `Scalar`, `Format` — verified CANN 9.2.1 data types (`F32`, `F16`, `BF16`, `F64`, `I8`, `I16`, `I32`, `I64`, `U8`, `U32`, `Bool`, `I4`, `F8E8M0`, `F4E2M1`, `F8E4M3FN`), typed `aclCreateScalar` host values, and verified layouts (`Nchw`, `Nd`, `FractalNz`, `Ncl`).
- `WeightArena`, `WorkspaceArena` — 256-byte aligned weight slab and reusable ACLNN scratch arena.
- `TensorView`, `AclnnOps<'_>` — bounds-checked tensor views and 88 verified CANN 9.2.1 ACLNN operators (38 baseline LLM/MoE/NZ/Gated-Delta-Rule/FlashAttention ops + 50 Tier-1 general tensor ops: math/activations, cmp, reductions, `SWhere`, `Adds`/`Pow`/`Elu`/`FillScalar`, `IndexSelect`/`Gather`/`Scatter`/`ScatterAdd`/`IndexAdd`, `Convolution`, `AvgPool2d`, `MaxPool2dWithIndices`, `Upsample*`, `InplaceUniform`/`InplaceNormal`). Automatic `ND -> NCL`/`NCHW` format promotion applies to spatial ops.
- `AclGraph`, `CaptureMode` — panic-safe stream capture (`aclmdlRI*`) and replay.
- `HardwareProfile`, `SocFamily`, `SymbolReport` — runtime capability probing.

## Standalone Diagnostics (`velta-doctor`)

```bash
cargo run -p velta-cann --bin velta-doctor -- --probe-950
./velta-doctor --device 0 --selftest-tier1 --json
```

Reports resolved library paths, SoC/HBM profile, `SymbolReport`, optional 950PR/MXFP4 probes, a BF16 `aclnnMm` (`64x128x64`) self-test (`cosine >= 0.9995`), and `--selftest-tier1` live accuracy verification (`52` checks covering all 50 Tier-1 operators plus `d2d_2d_async` and `argmax`/`argmin` checks).

## Example

```rust,no_run
use velta_cann::{CannRuntime, DType, TensorView, WorkspaceArena};

fn main() -> velta_cann::CannResult<()> {
    let rt = CannRuntime::init(0)?;
    let profile = rt.hardware_profile();
    println!("{profile}");

    let mut ws = WorkspaceArena::new(&rt, 16 * 1024 * 1024)?;
    let a = TensorView::contiguous(rt.alloc_device(64 * 128 * 2)?, vec![64, 128], DType::BF16)?;
    let b = TensorView::contiguous(rt.alloc_device(128 * 64 * 2)?, vec![128, 64], DType::BF16)?;
    let out = TensorView::contiguous(rt.alloc_device(64 * 64 * 2)?, vec![64, 64], DType::BF16)?;

    rt.ops().mm(&a, &b, &out, 0, &mut ws, rt.default_stream())?;
    rt.default_stream().synchronize()?;
    Ok(())
}
```

## License

Apache-2.0
