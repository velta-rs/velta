#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use velta_cann::{
    CannRuntime, DType, HardwareProfile, LoadedLibraries, Scalar, SymbolReport, TensorView,
    WorkspaceArena,
};

const HELP_TEXT: &str = "\
velta-doctor — Standalone Huawei Ascend CANN runtime diagnostics

Usage:
  velta-doctor [options]

Options:
  --device <id>       Ascend NPU device index (default: 0)
  --probe-950         Print Ascend 950PR optional symbol & MXFP4 readiness probes
  --mxfp4             Run native MXFP4 (F4E2M1 + F8E8M0 g=32) probe
  --selftest-tier1    Run live accuracy checks for all 49 Tier-1 ops + d2d_2d_async
  --json              Emit machine-readable JSON output
  --skip-selftest     Skip BF16 aclnnMm numerical self-test
  -h, --help          Show this help message
  -V, --version       Show version information
";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CliOptions {
    device: i32,
    probe_950: bool,
    mxfp4: bool,
    selftest_tier1: bool,
    json: bool,
    skip_selftest: bool,
    show_help: bool,
    show_version: bool,
}

fn parse_args<I, S>(args: I) -> Result<CliOptions, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut opts = CliOptions::default();
    let mut iter = args.into_iter();
    while let Some(raw) = iter.next() {
        let arg = raw.as_ref();
        match arg {
            "--device" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "option '--device' requires a non-negative integer".to_string())?;
                let id = val.as_ref().parse::<i32>().map_err(|_| {
                    format!("invalid '--device' value '{}': expected non-negative integer", val.as_ref())
                })?;
                if id < 0 {
                    return Err(format!("'--device' must be >= 0, got {id}"));
                }
                opts.device = id;
            }
            "--probe-950" => opts.probe_950 = true,
            "--mxfp4" => opts.mxfp4 = true,
            "--selftest-tier1" => opts.selftest_tier1 = true,
            "--json" => opts.json = true,
            "--skip-selftest" => opts.skip_selftest = true,
            "-h" | "--help" => {
                opts.show_help = true;
                return Ok(opts);
            }
            "-V" | "--version" => {
                opts.show_version = true;
                return Ok(opts);
            }
            other => {
                if let Some(rest) = other.strip_prefix("--device=") {
                    let id = rest.parse::<i32>().map_err(|_| {
                        format!("invalid '--device' value '{rest}': expected non-negative integer")
                    })?;
                    if id < 0 {
                        return Err(format!("'--device' must be >= 0, got {id}"));
                    }
                    opts.device = id;
                } else {
                    return Err(format!("unknown option '{other}' (try --help)"));
                }
            }
        }
    }
    Ok(opts)
}

fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = bits & 0x7f80_0000;
    let mant = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 && mant != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    if exp == 0x7f80_0000 {
        return (bits >> 16) as u16;
    }
    let rounding_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn pack_bf16_bytes(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    let mut quantized = Vec::with_capacity(vals.len());
    for &v in vals {
        let q = f32_to_bf16(v);
        bytes.extend_from_slice(&q.to_le_bytes());
        quantized.push(bf16_to_f32(q));
    }
    (bytes, quantized)
}

fn unpack_bf16_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| bf16_to_f32(u16::from_le_bytes(chunk)))
        .collect()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x as f64) - (y as f64)).abs())
        .fold(0.0f64, f64::max)
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn env_presence_summary() -> (bool, bool, bool) {
    let has = |k: &str| std::env::var_os(k).is_some_and(|v| !v.is_empty());
    (
        has("ASCEND_HOME_PATH"),
        has("ASCEND_OPP_PATH"),
        has("LD_LIBRARY_PATH"),
    )
}

struct MmSelftestResult {
    elapsed_ms: f64,
    cosine: f64,
    max_err: f64,
    passed: bool,
    error: Option<String>,
}

fn json_f64(value: f64, decimals: usize) -> String {
    if value.is_finite() {
        format!("{value:.decimals$}")
    } else {
        "null".to_string()
    }
}

fn run_bf16_mm_selftest(rt: &CannRuntime, ws: &mut WorkspaceArena) -> Result<MmSelftestResult, String> {
    let (m, k, n) = (64usize, 128usize, 64usize);
    let a_raw: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect();
    let b_raw: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.029).cos() * 0.5).collect();
    let (a_bytes, a_q) = pack_bf16_bytes(&a_raw);
    let (b_bytes, b_q) = pack_bf16_bytes(&b_raw);

    let a_buf = rt.alloc_device(a_bytes.len()).map_err(|e| e.to_string())?;
    let b_buf = rt.alloc_device(b_bytes.len()).map_err(|e| e.to_string())?;
    let out_buf = rt
        .alloc_device(DType::BF16.byte_len(m * n))
        .map_err(|e| e.to_string())?;

    rt.h2d(&a_buf, &a_bytes).map_err(|e| e.to_string())?;
    rt.h2d(&b_buf, &b_bytes).map_err(|e| e.to_string())?;

    let a_view = TensorView::contiguous(a_buf, vec![m as i64, k as i64], DType::BF16)
        .map_err(|e| e.to_string())?;
    let b_view = TensorView::contiguous(b_buf, vec![k as i64, n as i64], DType::BF16)
        .map_err(|e| e.to_string())?;
    let out_view = TensorView::contiguous(out_buf.clone(), vec![m as i64, n as i64], DType::BF16)
        .map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    rt.ops()
        .mm(&a_view, &b_view, &out_view, 0, ws, rt.default_stream())
        .map_err(|e| e.to_string())?;
    rt.default_stream().synchronize().map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut out_bytes = vec![0u8; out_buf.byte_len()];
    rt.d2h(&mut out_bytes, &out_buf).map_err(|e| e.to_string())?;
    let out_npu = unpack_bf16_bytes(&out_bytes);

    let mut out_cpu = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += (a_q[i * k + p] as f64) * (b_q[p * n + j] as f64);
            }
            out_cpu[i * n + j] = acc as f32;
        }
    }

    let cosine = cosine_similarity(&out_npu, &out_cpu);
    let max_err = max_abs_err(&out_npu, &out_cpu);
    let passed = cosine >= 0.9995;
    Ok(MmSelftestResult {
        elapsed_ms,
        cosine,
        max_err,
        passed,
        error: None,
    })
}

fn probe_mxfp4(rt: &CannRuntime, ws: &mut WorkspaceArena) -> Result<(), String> {
    let (m, k, n, gs) = (16usize, 32usize, 32usize, 32usize);
    let x_raw = vec![0.25f32; m * k];
    let (x_bytes, _) = pack_bf16_bytes(&x_raw);

    let x_buf = rt.alloc_device(x_bytes.len()).map_err(|e| e.to_string())?;
    rt.h2d(&x_buf, &x_bytes).map_err(|e| e.to_string())?;
    let x_view = TensorView::contiguous(x_buf, vec![m as i64, k as i64], DType::BF16)
        .map_err(|e| e.to_string())?;

    let w_bytes = vec![0x22u8; DType::F4E2M1.byte_len(k * n)];
    let w_buf = rt.alloc_device(w_bytes.len()).map_err(|e| e.to_string())?;
    rt.h2d(&w_buf, &w_bytes).map_err(|e| e.to_string())?;
    let w_view = TensorView::contiguous(w_buf, vec![k as i64, n as i64], DType::F4E2M1)
        .map_err(|e| e.to_string())?;

    let sc_bytes = vec![127u8; DType::F8E8M0.byte_len((k / gs) * n)];
    let sc_buf = rt.alloc_device(sc_bytes.len()).map_err(|e| e.to_string())?;
    rt.h2d(&sc_buf, &sc_bytes).map_err(|e| e.to_string())?;
    let sc_view =
        TensorView::contiguous(sc_buf, vec![(k / gs) as i64, n as i64], DType::F8E8M0)
            .map_err(|e| e.to_string())?;

    let out_buf = rt
        .alloc_device(DType::BF16.byte_len(m * n))
        .map_err(|e| e.to_string())?;
    let out_view = TensorView::contiguous(out_buf, vec![m as i64, n as i64], DType::BF16)
        .map_err(|e| e.to_string())?;

    let op_res = rt.ops().weight_quant_batch_matmul_v2(
        &x_view,
        &w_view,
        &sc_view,
        None,
        None,
        None,
        None,
        gs as i32,
        &out_view,
        ws,
        rt.default_stream(),
    );
    let sync_res = rt.default_stream().synchronize();
    match (op_res, sync_res) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(e), _) => Err(e.to_string()),
        (_, Err(e)) => Err(e.to_string()),
    }
}

fn format_json_init_error(device: i32, err: &str) -> String {
    let (has_home, has_opp, has_ld) = env_presence_summary();
    format!(
        "{{\"status\":\"UNAVAILABLE\",\"device\":{device},\"error\":\"{}\",\"env\":{{\"ASCEND_HOME_PATH_set\":{has_home},\"ASCEND_OPP_PATH_set\":{has_opp},\"LD_LIBRARY_PATH_set\":{has_ld}}}}}",
        json_escape(err)
    )
}

struct Tier1Report {
    passed: usize,
    total: usize,
    failed: Vec<String>,
    notes: Vec<String>,
}

impl Tier1Report {
    fn new() -> Self {
        Self {
            passed: 0,
            total: 0,
            failed: Vec::new(),
            notes: Vec::new(),
        }
    }

    fn record(&mut self, name: &str, res: Result<Option<String>, String>) {
        self.total += 1;
        match res {
            Ok(note) => {
                self.passed += 1;
                if let Some(n) = note {
                    self.notes.push(format!("{name}: {n}"));
                }
            }
            Err(err) => {
                self.failed.push(format!("{name}: {err}"));
            }
        }
    }
}

fn erf_f64(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 approximation (|err| <= 1.5e-7).
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-a * a).exp();
    sign * y
}

fn up_bytes(rt: &CannRuntime, shape: Vec<i64>, dtype: DType, bytes: &[u8]) -> Result<TensorView, String> {
    let buf = rt.alloc_device(bytes.len()).map_err(|e| e.to_string())?;
    rt.h2d(&buf, bytes).map_err(|e| e.to_string())?;
    TensorView::contiguous(buf, shape, dtype).map_err(|e| e.to_string())
}

fn up_f32(rt: &CannRuntime, shape: Vec<i64>, vals: &[f32]) -> Result<TensorView, String> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    up_bytes(rt, shape, DType::F32, &b)
}

fn up_i64(rt: &CannRuntime, shape: Vec<i64>, vals: &[i64]) -> Result<TensorView, String> {
    let mut b = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    up_bytes(rt, shape, DType::I64, &b)
}

fn up_u8(rt: &CannRuntime, shape: Vec<i64>, dtype: DType, vals: &[u8]) -> Result<TensorView, String> {
    up_bytes(rt, shape, dtype, vals)
}

fn alloc_view(rt: &CannRuntime, shape: Vec<i64>, dtype: DType) -> Result<TensorView, String> {
    let elems: usize = shape.iter().map(|&d| d as usize).product();
    let buf = rt.alloc_device(dtype.byte_len(elems)).map_err(|e| e.to_string())?;
    TensorView::contiguous(buf, shape, dtype).map_err(|e| e.to_string())
}

fn dl_f32(rt: &CannRuntime, tv: &TensorView) -> Result<Vec<f32>, String> {
    rt.default_stream().synchronize().map_err(|e| e.to_string())?;
    let mut b = vec![0u8; tv.buf.byte_len()];
    rt.d2h(&mut b, &tv.buf).map_err(|e| e.to_string())?;
    Ok(b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

fn dl_i32(rt: &CannRuntime, tv: &TensorView) -> Result<Vec<i32>, String> {
    rt.default_stream().synchronize().map_err(|e| e.to_string())?;
    let mut b = vec![0u8; tv.buf.byte_len()];
    rt.d2h(&mut b, &tv.buf).map_err(|e| e.to_string())?;
    Ok(b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect())
}

fn dl_i64(rt: &CannRuntime, tv: &TensorView) -> Result<Vec<i64>, String> {
    rt.default_stream().synchronize().map_err(|e| e.to_string())?;
    let mut b = vec![0u8; tv.buf.byte_len()];
    rt.d2h(&mut b, &tv.buf).map_err(|e| e.to_string())?;
    Ok(b.as_chunks::<8>().0.iter().map(|&c| i64::from_le_bytes(c)).collect())
}

fn dl_u32(rt: &CannRuntime, tv: &TensorView) -> Result<Vec<u32>, String> {
    rt.default_stream().synchronize().map_err(|e| e.to_string())?;
    let mut b = vec![0u8; tv.buf.byte_len()];
    rt.d2h(&mut b, &tv.buf).map_err(|e| e.to_string())?;
    Ok(b.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
}

fn dl_u8(rt: &CannRuntime, tv: &TensorView) -> Result<Vec<u8>, String> {
    rt.default_stream().synchronize().map_err(|e| e.to_string())?;
    let mut b = vec![0u8; tv.buf.byte_len()];
    rt.d2h(&mut b, &tv.buf).map_err(|e| e.to_string())?;
    Ok(b)
}

fn verify_f32(got: &[f32], expected: &[f32]) -> Result<(), String> {
    if got.len() != expected.len() {
        return Err(format!("len mismatch {} vs {}", got.len(), expected.len()));
    }
    let err = max_abs_err(got, expected);
    let cos = if expected.iter().all(|&v| v == 0.0) && err <= 1e-4 {
        1.0
    } else {
        cosine_similarity(got, expected)
    };
    if err.is_finite() && err <= 1e-3 && cos.is_finite() && cos >= 0.9995 {
        Ok(())
    } else {
        Err(format!("max_err={err:.6} cosine={cos:.6}"))
    }
}

fn run_tier1_selftest(rt: &CannRuntime, ws: &mut WorkspaceArena) -> Tier1Report {
    let mut rep = Tier1Report::new();
    let s = rt.default_stream();
    let ops = rt.ops();

    // 1. Unary ops (17)
    let x_gen: Vec<f32> = vec![-2.3, -1.7, -0.2, 0.3, 1.2, 2.8, 3.1, 4.6];
    let x_pos: Vec<f32> = vec![0.5, 1.0, 2.0, 4.0];
    macro_rules! check_unary {
        ($name:literal, $inp:expr, $f:expr, $call:ident) => {
            rep.record($name, (|| {
                let x = up_f32(rt, vec![$inp.len() as i64], &$inp)?;
                let out = alloc_view(rt, vec![$inp.len() as i64], DType::F32)?;
                ops.$call(&x, &out, ws, s).map_err(|e| e.to_string())?;
                let got = dl_f32(rt, &out)?;
                let exp: Vec<f32> = $inp.iter().map(|&v| ($f)(v as f64) as f32).collect();
                verify_f32(&got, &exp).map(|()| None)
            })());
        };
    }
    check_unary!("log", x_pos, |v: f64| v.ln(), log);
    check_unary!("sin", x_gen, |v: f64| v.sin(), sin);
    check_unary!("cos", x_gen, |v: f64| v.cos(), cos);
    check_unary!("abs", x_gen, |v: f64| v.abs(), abs);
    check_unary!("neg", x_gen, |v: f64| -v, neg);
    check_unary!("reciprocal", x_pos, |v: f64| 1.0 / v, reciprocal);
    check_unary!("sqrt", x_pos, |v: f64| v.sqrt(), sqrt);
    check_unary!("erf", x_gen, erf_f64, erf);
    check_unary!("relu", x_gen, |v: f64| v.max(0.0), relu);
    check_unary!("tanh", x_gen, |v: f64| v.tanh(), tanh);
    check_unary!("floor", x_gen, |v: f64| v.floor(), floor);
    check_unary!("ceil", x_gen, |v: f64| v.ceil(), ceil);
    check_unary!("round", x_gen, |v: f64| v.round(), round);
    check_unary!("sign", x_gen, |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 }, sign);

    rep.record("gelu", (|| {
        let x = up_f32(rt, vec![x_gen.len() as i64], &x_gen)?;
        let out = alloc_view(rt, vec![x_gen.len() as i64], DType::F32)?;
        ops.gelu(&x, &out, ws, s).map_err(|e| e.to_string())?;
        let got = dl_f32(rt, &out)?;
        let exp_erf: Vec<f32> = x_gen.iter().map(|&v| {
            let vf = v as f64;
            (0.5 * vf * (1.0 + erf_f64(vf * std::f64::consts::FRAC_1_SQRT_2))) as f32
        }).collect();
        let c = (2.0f64 / std::f64::consts::PI).sqrt();
        let exp_tanh: Vec<f32> = x_gen.iter().map(|&v| {
            let vf = v as f64;
            (0.5 * vf * (1.0 + (c * (vf + 0.044_715 * vf * vf * vf)).tanh())) as f32
        }).collect();
        let e_erf = max_abs_err(&got, &exp_erf);
        let e_tanh = max_abs_err(&got, &exp_tanh);
        let best = if e_erf <= e_tanh { "erf" } else { "tanh" };
        let best_exp = if e_erf <= e_tanh { &exp_erf } else { &exp_tanh };
        verify_f32(&got, best_exp).map(|()| Some(format!("mode={best} err_erf={e_erf:.2e} err_tanh={e_tanh:.2e}")))
    })());

    rep.record("min_all", (|| {
        let x = up_f32(rt, vec![x_gen.len() as i64], &x_gen)?;
        let out = alloc_view(rt, vec![], DType::F32)?;
        ops.min_all(&x, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[-2.3]).map(|()| None)
    })());
    rep.record("max_all", (|| {
        let x = up_f32(rt, vec![x_gen.len() as i64], &x_gen)?;
        let out = alloc_view(rt, vec![], DType::F32)?;
        ops.max_all(&x, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[4.6]).map(|()| None)
    })());

    // 2. Binary & Cmp ops (8)
    let ba = [(-2.0f32), 0.5, 1.0, 3.0];
    let bb = [(-1.0f32), 0.5, 2.0, 1.0];
    rep.record("maximum", (|| {
        let a = up_f32(rt, vec![4], &ba)?;
        let b = up_f32(rt, vec![4], &bb)?;
        let out = alloc_view(rt, vec![4], DType::F32)?;
        ops.maximum(&a, &b, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[-1.0, 0.5, 2.0, 3.0]).map(|()| None)
    })());
    rep.record("minimum", (|| {
        let a = up_f32(rt, vec![4], &ba)?;
        let b = up_f32(rt, vec![4], &bb)?;
        let out = alloc_view(rt, vec![4], DType::F32)?;
        ops.minimum(&a, &b, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[-2.0, 0.5, 1.0, 1.0]).map(|()| None)
    })());
    macro_rules! check_cmp {
        ($name:literal, $call:ident, $exp:expr) => {
            rep.record($name, (|| {
                let a = up_f32(rt, vec![4], &ba)?;
                let b = up_f32(rt, vec![4], &bb)?;
                let out_b = alloc_view(rt, vec![4], DType::Bool)?;
                ops.$call(&a, &b, &out_b, ws, s).map_err(|e| e.to_string())?;
                let out_u8 = alloc_view(rt, vec![4], DType::U8)?;
                ops.cast(&out_b, DType::U8, &out_u8, ws, s).map_err(|e| e.to_string())?;
                let got = dl_u8(rt, &out_u8)?;
                if got == $exp { Ok(None) } else { Err(format!("got {got:?} != {:?}", $exp)) }
            })());
        };
    }
    check_cmp!("eq_tensor", eq_tensor, [0u8, 1, 0, 0]);
    check_cmp!("ne_tensor", ne_tensor, [1u8, 0, 1, 1]);
    check_cmp!("le_tensor", le_tensor, [1u8, 1, 1, 0]);
    check_cmp!("ge_tensor", ge_tensor, [0u8, 1, 0, 1]);
    check_cmp!("lt_tensor", lt_tensor, [1u8, 0, 1, 0]);
    check_cmp!("gt_tensor", gt_tensor, [0u8, 0, 0, 1]);

    // 3. Reductions (6 + argmax U32 bridge)
    let mat = [1.0f32, 5.0, -2.0, 4.0, 0.0, 3.0, 7.0, 2.0];
    rep.record("reduce_sum", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let out = alloc_view(rt, vec![2, 1], DType::F32)?;
        ops.reduce_sum(&x, &[1], true, DType::F32, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[8.0, 12.0]).map(|()| None)
    })());
    rep.record("amin", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let out = alloc_view(rt, vec![2, 1], DType::F32)?;
        ops.amin(&x, &[1], true, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[-2.0, 0.0]).map(|()| None)
    })());
    rep.record("amax", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let out = alloc_view(rt, vec![2, 1], DType::F32)?;
        ops.amax(&x, &[1], true, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[5.0, 7.0]).map(|()| None)
    })());
    rep.record("min_dim", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let out = alloc_view(rt, vec![2, 1], DType::F32)?;
        let idx = alloc_view(rt, vec![2, 1], DType::I64)?;
        ops.min_dim(&x, 1, true, &out, &idx, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[-2.0, 0.0])?;
        let gi = dl_i64(rt, &idx)?;
        if gi == [2, 0] { Ok(None) } else { Err(format!("idx {gi:?} != [2, 0]")) }
    })());
    rep.record("max_dim", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let out = alloc_view(rt, vec![2, 1], DType::F32)?;
        let idx = alloc_view(rt, vec![2, 1], DType::I64)?;
        ops.max_dim(&x, 1, true, &out, &idx, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[5.0, 7.0])?;
        let gi = dl_i64(rt, &idx)?;
        if gi == [1, 2] { Ok(None) } else { Err(format!("idx {gi:?} != [1, 2]")) }
    })());
    rep.record("argmin_u32_bridge", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let i64_out = alloc_view(rt, vec![2, 1], DType::I64)?;
        ops.argmin(&x, 1, true, &i64_out, ws, s).map_err(|e| e.to_string())?;
        let u32_out = alloc_view(rt, vec![2, 1], DType::U32)?;
        ops.cast(&i64_out, DType::U32, &u32_out, ws, s).map_err(|e| e.to_string())?;
        let got = dl_u32(rt, &u32_out)?;
        if got == [2, 0] { Ok(None) } else { Err(format!("got {got:?} != [2, 0]")) }
    })());
    rep.record("argmax_u32_bridge", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let i64_out = alloc_view(rt, vec![2, 1], DType::I64)?;
        ops.argmax(&x, 1, true, &i64_out, ws, s).map_err(|e| e.to_string())?;
        let u32_out = alloc_view(rt, vec![2, 1], DType::U32)?;
        ops.cast(&i64_out, DType::U32, &u32_out, ws, s).map_err(|e| e.to_string())?;
        let got = dl_u32(rt, &u32_out)?;
        if got == [1, 2] { Ok(None) } else { Err(format!("got {got:?} != [1, 2]")) }
    })());

    // 4. Cond / Scalar / Fill (5)
    rep.record("s_where", (|| {
        let cond = up_u8(rt, vec![4], DType::Bool, &[1, 0, 1, 0])?;
        let t = up_f32(rt, vec![4], &[10.0, 20.0, 30.0, 40.0])?;
        let f = up_f32(rt, vec![4], &[-1.0, -2.0, -3.0, -4.0])?;
        let out = alloc_view(rt, vec![4], DType::F32)?;
        ops.s_where(&cond, &t, &f, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[10.0, -2.0, 30.0, -4.0]).map(|()| None)
    })());
    rep.record("adds", (|| {
        let x = up_f32(rt, vec![4], &[1.0, 2.0, 3.0, 4.0])?;
        let out = alloc_view(rt, vec![4], DType::F32)?;
        ops.adds(&x, Scalar::F32(2.0), Scalar::F32(0.5), &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[2.0, 3.0, 4.0, 5.0]).map(|()| None)
    })());
    rep.record("pow_tensor_scalar", (|| {
        let x = up_f32(rt, vec![4], &x_pos)?;
        let out = alloc_view(rt, vec![4], DType::F32)?;
        ops.pow_tensor_scalar(&x, Scalar::F32(2.0), &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[0.25, 1.0, 4.0, 16.0]).map(|()| None)
    })());
    rep.record("elu", (|| {
        let inp = [-1.0f32, 0.0, 1.0, 2.0];
        let x = up_f32(rt, vec![4], &inp)?;
        let out = alloc_view(rt, vec![4], DType::F32)?;
        ops.elu(&x, Scalar::F32(1.0), Scalar::F32(1.0), Scalar::F32(1.0), &out, ws, s)
            .map_err(|e| e.to_string())?;
        let exp: Vec<f32> = inp.iter().map(|&v| if v > 0.0 { v } else { v.exp() - 1.0 }).collect();
        verify_f32(&dl_f32(rt, &out)?, &exp).map(|()| None)
    })());
    rep.record("inplace_fill_scalar", (|| {
        let x = up_f32(rt, vec![4], &[0.0; 4])?;
        ops.inplace_fill_scalar(&x, Scalar::F32(3.25), ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &x)?, &[3.25; 4]).map(|()| None)
    })());

    // 5. Indexing / Scatter (6)
    rep.record("index_select", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let idx = up_i64(rt, vec![2], &[2, 0])?;
        let out = alloc_view(rt, vec![2, 2], DType::F32)?;
        ops.index_select(&x, 1, &idx, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[-2.0, 1.0, 7.0, 0.0]).map(|()| None)
    })());
    rep.record("gather", (|| {
        let x = up_f32(rt, vec![2, 4], &mat)?;
        let idx = up_i64(rt, vec![2, 2], &[1, 3, 0, 2])?;
        let out = alloc_view(rt, vec![2, 2], DType::F32)?;
        ops.gather(&x, 1, &idx, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[5.0, 4.0, 0.0, 7.0]).map(|()| None)
    })());
    rep.record("inplace_scatter", (|| {
        let dst = up_f32(rt, vec![2, 3], &[0.0; 6])?;
        let idx = up_i64(rt, vec![2, 2], &[2, 0, 1, 2])?;
        let src = up_f32(rt, vec![2, 2], &[1.0, 2.0, 3.0, 4.0])?;
        ops.inplace_scatter(&dst, 1, &idx, &src, 0, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &dst)?, &[2.0, 0.0, 1.0, 0.0, 3.0, 4.0]).map(|()| None)
    })());
    rep.record("scatter", (|| {
        let base = up_f32(rt, vec![2, 3], &[0.0; 6])?;
        let idx = up_i64(rt, vec![2, 2], &[2, 0, 1, 2])?;
        let src = up_f32(rt, vec![2, 2], &[1.0, 2.0, 3.0, 4.0])?;
        let out = alloc_view(rt, vec![2, 3], DType::F32)?;
        ops.scatter(&base, 1, &idx, &src, 0, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[2.0, 0.0, 1.0, 0.0, 3.0, 4.0]).map(|()| None)
    })());
    rep.record("scatter_add", (|| {
        let base = up_f32(rt, vec![2, 3], &[1.0; 6])?;
        let idx = up_i64(rt, vec![2, 2], &[0, 0, 1, 2])?;
        let src = up_f32(rt, vec![2, 2], &[2.0, 3.0, 4.0, 5.0])?;
        let out = alloc_view(rt, vec![2, 3], DType::F32)?;
        ops.scatter_add(&base, 1, &idx, &src, &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[6.0, 1.0, 1.0, 1.0, 5.0, 6.0]).map(|()| None)
    })());
    rep.record("index_add", (|| {
        let base = up_f32(rt, vec![2, 3], &[1.0; 6])?;
        let idx = up_i64(rt, vec![2], &[1, 0])?;
        let src = up_f32(rt, vec![2, 3], &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0])?;
        let out = alloc_view(rt, vec![2, 3], DType::F32)?;
        ops.index_add(&base, 0, &idx, &src, Scalar::F32(1.0), &out, ws, s)
            .map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[6.0, 7.0, 8.0, 3.0, 4.0, 5.0]).map(|()| None)
    })());

    // 6. Conv / Pool / Upsample (5)
    rep.record("convolution_1d", (|| {
        let x = up_f32(rt, vec![1, 1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0])?;
        let w = up_f32(rt, vec![1, 1, 3], &[1.0, 0.0, -1.0])?;
        let b = up_f32(rt, vec![1], &[0.5])?;
        let out = alloc_view(rt, vec![1, 1, 3], DType::F32)?;
        ops.convolution(&x, &w, Some(&b), &[1], &[0], &[1], false, &[0], 1, &out, 0, ws, s)
            .map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[-1.5, -1.5, -1.5]).map(|()| None)
    })());
    rep.record("avg_pool2d", (|| {
        let inp: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let x = up_f32(rt, vec![1, 1, 4, 4], &inp)?;
        let out = alloc_view(rt, vec![1, 1, 2, 2], DType::F32)?;
        ops.avg_pool2d(&x, &[2, 2], &[2, 2], &[0, 0], false, true, 0, 0, &out, ws, s)
            .map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[3.5, 5.5, 11.5, 13.5]).map(|()| None)
    })());
    rep.record("max_pool2d_with_indices", (|| {
        let inp: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let x = up_f32(rt, vec![1, 1, 4, 4], &inp)?;
        let out = alloc_view(rt, vec![1, 1, 2, 2], DType::F32)?;
        let idx = alloc_view(rt, vec![1, 1, 2, 2], DType::I32)?;
        ops.max_pool2d_with_indices(&x, &[2, 2], &[2, 2], &[0, 0], &[1, 1], false, &out, &idx, ws, s)
            .map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[6.0, 8.0, 14.0, 16.0])?;
        let got_idx = dl_i32(rt, &idx)?;
        if got_idx == [5, 7, 13, 15] {
            Ok(None)
        } else {
            Err(format!("indices mismatch: got {got_idx:?}, expected [5, 7, 13, 15]"))
        }
    })());
    rep.record("upsample_nearest_1d", (|| {
        let x = up_f32(rt, vec![1, 1, 2], &[1.0, 3.0])?;
        let out = alloc_view(rt, vec![1, 1, 4], DType::F32)?;
        ops.upsample_nearest_1d(&x, &[4], &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[1.0, 1.0, 3.0, 3.0]).map(|()| None)
    })());
    rep.record("upsample_nearest_2d", (|| {
        let x = up_f32(rt, vec![1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0])?;
        let out = alloc_view(rt, vec![1, 1, 4, 4], DType::F32)?;
        ops.upsample_nearest_2d(&x, &[4, 4], &out, ws, s).map_err(|e| e.to_string())?;
        verify_f32(
            &dl_f32(rt, &out)?,
            &[1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0],
        )
        .map(|()| None)
    })());
    rep.record("upsample_bilinear_2d", (|| {
        let x = up_f32(rt, vec![1, 1, 2, 2], &[0.0, 2.0, 4.0, 6.0])?;
        let out = alloc_view(rt, vec![1, 1, 3, 3], DType::F32)?;
        ops.upsample_bilinear_2d(&x, &[3, 3], true, 0.0, 0.0, &out, ws, s)
            .map_err(|e| e.to_string())?;
        verify_f32(&dl_f32(rt, &out)?, &[0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0])
            .map(|()| None)
    })());

    // 7. RNG (2) & d2d_2d_async (1)
    rep.record("inplace_uniform", (|| {
        let x = alloc_view(rt, vec![4, 4], DType::F32)?;
        ops.inplace_uniform(&x, 0.0, 1.0, 42, 0, ws, s).map_err(|e| e.to_string())?;
        let vals = dl_f32(rt, &x)?;
        if vals.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)) {
            Ok(None)
        } else {
            Err(format!("out of range values: {vals:?}"))
        }
    })());
    rep.record("inplace_normal", (|| {
        let x = alloc_view(rt, vec![4, 4], DType::F32)?;
        ops.inplace_normal(&x, 0.0, 1.0, 42, 0, ws, s).map_err(|e| e.to_string())?;
        let vals = dl_f32(rt, &x)?;
        let non_const = vals.iter().any(|&v| (v - vals[0]).abs() > 1e-6);
        if vals.iter().all(|v| v.is_finite()) && non_const {
            Ok(None)
        } else {
            Err(format!("invalid normal sample: {vals:?}"))
        }
    })());
    rep.record("d2d_2d_async", (|| {
        // 3 rows: src pitch 24 bytes (6 f32), dst pitch 32 bytes (8 f32), copy width 16 bytes (4 f32).
        let src_vals: Vec<f32> = (0..18).map(|i| i as f32).collect();
        let src = up_f32(rt, vec![3, 6], &src_vals)?;
        let dst = up_f32(rt, vec![3, 8], &[-1.0; 24])?;
        rt.d2d_2d_async(&dst.buf, 32, &src.buf, 24, 16, 3, s).map_err(|e| e.to_string())?;
        let got = dl_f32(rt, &dst)?;
        let mut exp = vec![-1.0f32; 24];
        for r in 0..3 {
            for c in 0..4 {
                exp[r * 8 + c] = (r * 6 + c) as f32;
            }
        }
        verify_f32(&got, &exp).map(|()| None)
    })());

    rep
}

#[allow(clippy::too_many_arguments)]
fn format_json_report(
    opts: &CliOptions,
    device_count: u32,
    libs: &LoadedLibraries,
    profile: &HardwareProfile,
    report: &SymbolReport,
    selftest: Option<&MmSelftestResult>,
    mxfp4_res: Option<&Result<(), String>>,
    tier1_res: Option<&Tier1Report>,
    passed: bool,
) -> String {
    let mut s = String::new();
    let status = if passed { "PASS" } else { "FAIL" };
    let soc_name_json = match profile.soc_name.as_deref() {
        Some(n) => format!("\"{}\"", json_escape(n)),
        None => "null".to_string(),
    };
    let root_json = match libs.cann_root.as_deref() {
        Some(r) => format!("\"{}\"", json_escape(r)),
        None => "null".to_string(),
    };
    let missing = report.missing_ops();
    let missing_json: Vec<String> = missing
        .iter()
        .map(|name| format!("\"{}\"", json_escape(name)))
        .collect();
    let probes_950_json: Vec<String> = report
        .probe_950_ops()
        .iter()
        .map(|(name, ok)| format!("\"{}\":{ok}", json_escape(name)))
        .collect();

    let selftest_json = match selftest {
        Some(r) => {
            let err_json = match r.error.as_deref() {
                Some(msg) => format!("\"{}\"", json_escape(msg)),
                None => "null".to_string(),
            };
            format!(
                "{{\"elapsed_ms\":{},\"cosine\":{},\"max_abs_err\":{},\"passed\":{},\"error\":{err_json}}}",
                json_f64(r.elapsed_ms, 3),
                json_f64(r.cosine, 6),
                json_f64(r.max_err, 6),
                r.passed
            )
        }
        None => "null".to_string(),
    };
    let mxfp4_json = match mxfp4_res {
        Some(Ok(())) => "{\"supported\":true,\"error\":null}".to_string(),
        Some(Err(e)) => format!(
            "{{\"supported\":false,\"error\":\"{}\"}}",
            json_escape(e)
        ),
        None => "null".to_string(),
    };

    let tier1_json = match tier1_res {
        Some(t) => {
            let failed_json: Vec<String> = t
                .failed
                .iter()
                .map(|s| format!("\"{}\"", json_escape(s)))
                .collect();
            let notes_json: Vec<String> = t
                .notes
                .iter()
                .map(|s| format!("\"{}\"", json_escape(s)))
                .collect();
            format!(
                "{{\"passed\":{},\"total\":{},\"failed\":[{}],\"notes\":[{}]}}",
                t.passed,
                t.total,
                failed_json.join(","),
                notes_json.join(",")
            )
        }
        None => "null".to_string(),
    };

    let _ = write!(
        s,
        "{{\"status\":\"{status}\",\"device\":{},\"device_count\":{device_count},\"soc_family\":\"{}\",\"soc_name\":{soc_name_json},\"hbm_free_bytes\":{},\"hbm_total_bytes\":{},\"acl_graph\":{},\"ops_available\":{},\"ops_total\":{},\"missing_ops\":[{}],\"loaded_libraries\":{{\"cann_root\":{root_json},\"ascendcl\":\"{}\",\"nnopbase\":\"{}\",\"opapi\":\"{}\"}},\"profile\":{{\"has_fractal_nz\":{},\"has_moe_ops\":{},\"has_gdn_ops\":{},\"has_fp8_quant_ops\":{},\"has_mxfp4_quant_ops\":{},\"supports_fp32_gdn_default\":{}}},\"probes_950\":{{{}}},\"bf16_mm_selftest\":{selftest_json},\"mxfp4_probe\":{mxfp4_json},\"tier1_selftest\":{tier1_json}}}",
        opts.device,
        json_escape(&profile.soc_family.to_string()),
        profile.hbm_free_bytes,
        profile.hbm_total_bytes,
        report.acl_graph,
        report.available_count(),
        report.total_count(),
        missing_json.join(","),
        json_escape(&libs.ascendcl),
        json_escape(&libs.nnopbase),
        json_escape(&libs.opapi),
        profile.has_fractal_nz,
        profile.has_moe_ops,
        profile.has_gdn_ops,
        profile.has_fp8_quant_ops,
        profile.has_mxfp4_quant_ops,
        profile.supports_fp32_gdn_default,
        probes_950_json.join(","),
    );
    s
}

fn run() -> ExitCode {
    let opts = match parse_args(std::env::args().skip(1)) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    if opts.show_help {
        print!("{HELP_TEXT}");
        return ExitCode::SUCCESS;
    }
    if opts.show_version {
        println!("velta-doctor {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    let rt = match CannRuntime::init(opts.device) {
        Ok(rt) => rt,
        Err(err) => {
            let msg = err.to_string();
            if opts.json {
                println!("{}", format_json_init_error(opts.device, &msg));
            } else {
                let (has_home, has_opp, has_ld) = env_presence_summary();
                println!("=== Velta Doctor (Standalone Ascend CANN Diagnostics) ===");
                println!("CANN status : UNAVAILABLE ({msg})");
                println!(
                    "Env status  : ASCEND_HOME_PATH={has_home}, ASCEND_OPP_PATH={has_opp}, LD_LIBRARY_PATH={has_ld}"
                );
                println!("Doctor Result: FAIL");
            }
            return ExitCode::from(1);
        }
    };

    let libs = rt.loaded_libraries();
    let device_count = match rt.device_count() {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("error querying device count: {err}");
            if opts.json {
                println!("{}", format_json_init_error(opts.device, &msg));
            } else {
                eprintln!("{msg}");
            }
            return ExitCode::from(1);
        }
    };
    let profile = rt.hardware_profile();
    let report = rt.probe_symbols();

    let mut ws = match WorkspaceArena::new(&rt, 16 * 1024 * 1024) {
        Ok(w) => w,
        Err(err) => {
            let msg = format!("error allocating workspace arena: {err}");
            if opts.json {
                println!("{}", format_json_init_error(opts.device, &msg));
            } else {
                eprintln!("{msg}");
            }
            return ExitCode::from(1);
        }
    };

    let mut passed = true;
    let selftest = if opts.skip_selftest {
        None
    } else {
        match run_bf16_mm_selftest(&rt, &mut ws) {
            Ok(res) => {
                if !res.passed {
                    passed = false;
                }
                Some(res)
            }
            Err(err) => {
                passed = false;
                if !opts.json {
                    eprintln!("BF16 MM Test error: {err}");
                }
                Some(MmSelftestResult {
                    elapsed_ms: 0.0,
                    cosine: 0.0,
                    max_err: f64::NAN,
                    passed: false,
                    error: Some(err),
                })
            }
        }
    };

    let mxfp4_res = if opts.mxfp4 || opts.probe_950 {
        Some(probe_mxfp4(&rt, &mut ws))
    } else {
        None
    };

    let tier1_res = if opts.selftest_tier1 {
        let rep = run_tier1_selftest(&rt, &mut ws);
        if !rep.failed.is_empty() {
            passed = false;
        }
        Some(rep)
    } else {
        None
    };

    if opts.json {
        println!(
            "{}",
            format_json_report(
                &opts,
                device_count,
                &libs,
                &profile,
                &report,
                selftest.as_ref(),
                mxfp4_res.as_ref(),
                tier1_res.as_ref(),
                passed,
            )
        );
    } else {
        println!("=== Velta Doctor (Standalone Ascend CANN Diagnostics) ===");
        println!("Device      : {} (visible count: {device_count})", opts.device);
        println!("Libraries   : {libs}");
        println!("Profile     : {profile}");
        println!(
            "HBM Memory  : {:.1} MiB free / {:.1} MiB total",
            profile.hbm_free_bytes as f64 / (1024.0 * 1024.0),
            profile.hbm_total_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "AclGraph    : {}",
            if report.acl_graph {
                "SUPPORTED"
            } else {
                "NOT FOUND"
            }
        );
        print!("{report}");

        if opts.probe_950 {
            println!("--- Ascend 950PR Readiness Probe ---");
            println!("SoC Family            : {}", profile.soc_family);
            println!(
                "SoC Name              : {}",
                profile.soc_name.as_deref().unwrap_or("unknown")
            );
            println!("supports_fp32_gdn     : {}", profile.supports_fp32_gdn_default);
            println!("has_fp8_quant_ops     : {}", profile.has_fp8_quant_ops);
            println!("has_mxfp4_quant_ops   : {}", profile.has_mxfp4_quant_ops);
            println!("950PR Symbol Probes   :");
            for (name, found) in report.probe_950_ops() {
                println!(
                    "  {name:<32} : {}",
                    if found { "FOUND" } else { "MISSING" }
                );
            }
        }

        if let Some(ref res) = selftest {
            println!(
                "BF16 MM Test: 64x128x64 in {:.2} ms | cosine={:.6} | max_abs_err={:.6}",
                res.elapsed_ms, res.cosine, res.max_err
            );
        } else {
            println!("BF16 MM Test: SKIPPED");
        }

        if let Some(ref res) = mxfp4_res {
            match res {
                Ok(()) => println!(
                    "MXFP4 Probe : SUPPORTED (aclnnWeightQuantBatchMatmulV2 F4E2M1+F8E8M0 g=32)"
                ),
                Err(reason) => println!(
                    "MXFP4 Probe : UNSUPPORTED ({reason}) — native MXFP4 requires Ascend 950+"
                ),
            }
        }

        if let Some(ref t1) = tier1_res {
            println!("Tier-1 Test : {}/{} PASS", t1.passed, t1.total);
            for note in &t1.notes {
                println!("  [note] {note}");
            }
            for fail in &t1.failed {
                println!("  [FAIL] {fail}");
            }
        }

        println!("Doctor Result: {}", if passed { "PASS" } else { "FAIL" });
    }

    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn main() -> ExitCode {
    run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cli_flags_and_errors() {
        let d = parse_args(Vec::<&str>::new()).unwrap();
        assert_eq!(d, CliOptions::default());

        let o = parse_args([
            "--device",
            "2",
            "--probe-950",
            "--mxfp4",
            "--selftest-tier1",
            "--json",
            "--skip-selftest",
        ])
        .unwrap();
        assert_eq!(o.device, 2);
        assert!(o.probe_950);
        assert!(o.mxfp4);
        assert!(o.selftest_tier1);
        assert!(o.json);
        assert!(o.skip_selftest);

        let eq = parse_args(["--device=1"]).unwrap();
        assert_eq!(eq.device, 1);

        assert!(parse_args(["--help"]).unwrap().show_help);
        assert!(parse_args(["-V"]).unwrap().show_version);
        assert!(parse_args(["--device"]).is_err());
        assert!(parse_args(["--device", "-1"]).is_err());
        assert!(parse_args(["--device", "abc"]).is_err());
        assert!(parse_args(["--bogus"]).is_err());
    }

    #[test]
    fn bf16_conversion_round_to_even_and_specials() {
        // Zeros preserve sign bit.
        assert_eq!(f32_to_bf16(0.0), 0x0000);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
        assert_eq!(bf16_to_f32(f32_to_bf16(-2.5)), -2.5);

        // Exact half-way ties round to even upper 16 bits.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);

        // Infinities and NaNs remain infinities and NaNs.
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xff80);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert_eq!(f32_to_bf16(f32::from_bits(0x7f80_0001)), 0x7fc0);
        assert!(bf16_to_f32(f32_to_bf16(f32::from_bits(0x7f80_0001))).is_nan());
    }

    #[test]
    fn math_helpers_and_json_escape() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [1.0f32, 2.0, 3.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-12);
        assert_eq!(max_abs_err(&a, &b), 0.0);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
        assert!((max_abs_err(&[1.0, -2.0], &[1.25, -1.5]) - 0.5).abs() < 1e-12);

        assert_eq!(
            json_escape("a\"b\\c\nd\re\tf\u{0007}"),
            "a\\\"b\\\\c\\nd\\re\\tf\\u0007"
        );
        assert_eq!(json_f64(f64::NAN, 6), "null");
        assert_eq!(json_f64(f64::INFINITY, 3), "null");
        assert_eq!(json_f64(0.999999, 6), "0.999999");

        let opts = CliOptions::default();
        let libs = LoadedLibraries {
            ascendcl: "libascendcl.so".into(),
            nnopbase: "libnnopbase.so".into(),
            opapi: "libopapi.so".into(),
            cann_root: None,
        };
        let report = SymbolReport {
            acl_graph: false,
            has_trans_matmul_weight: false,
            has_matmul_weight_nz: false,
            has_weight_quant_batch_matmul_nz: false,
            has_moe_gating_top_k_softmax_v2: false,
            has_grouped_matmul_v4: false,
            has_swi_glu: false,
            has_grouped_matmul_weight_nz: false,
            has_dynamic_quant: false,
            has_quant_batch_matmul_v3: false,
            has_quant_matmul_v4: false,
            has_add_rms_norm_dynamic_mx_quant: false,
            has_swiglu_mx_quant: false,
            has_grouped_matmul_mx_quant: false,
            ops: vec![],
        };
        let profile = HardwareProfile::from_probe(
            0,
            None,
            velta_cann::MemInfo {
                free_bytes: 0,
                total_bytes: 0,
            },
            &report,
        );
        let failed = MmSelftestResult {
            elapsed_ms: 0.0,
            cosine: f64::NAN,
            max_err: f64::NAN,
            passed: false,
            error: Some("mock \"err\"".into()),
        };
        let json = format_json_report(
            &opts,
            0,
            &libs,
            &profile,
            &report,
            Some(&failed),
            None,
            None,
            false,
        );
        assert!(json.contains("\"cosine\":null"));
        assert!(json.contains("\"max_abs_err\":null"));
        assert!(json.contains("\"error\":\"mock \\\"err\\\"\""));
        assert!(!json.contains("NaN"));
    }
}
