#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use velta_cann::{CannRuntime, DType, HardwareProfile, LoadedLibraries, SymbolReport, TensorView, WorkspaceArena};

const HELP_TEXT: &str = "\
velta-doctor — Standalone Huawei Ascend CANN runtime diagnostics

Usage:
  velta-doctor [options]

Options:
  --device <id>       Ascend NPU device index (default: 0)
  --probe-950         Print Ascend 950PR optional symbol & MXFP4 readiness probes
  --mxfp4             Run native MXFP4 (F4E2M1 + F8E8M0 g=32) probe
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

#[allow(clippy::too_many_arguments)]
fn format_json_report(
    opts: &CliOptions,
    device_count: u32,
    libs: &LoadedLibraries,
    profile: &HardwareProfile,
    report: &SymbolReport,
    selftest: Option<&MmSelftestResult>,
    mxfp4_res: Option<&Result<(), String>>,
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

    let _ = write!(
        s,
        "{{\"status\":\"{status}\",\"device\":{},\"device_count\":{device_count},\"soc_family\":\"{}\",\"soc_name\":{soc_name_json},\"hbm_free_bytes\":{},\"hbm_total_bytes\":{},\"acl_graph\":{},\"ops_available\":{},\"ops_total\":{},\"missing_ops\":[{}],\"loaded_libraries\":{{\"cann_root\":{root_json},\"ascendcl\":\"{}\",\"nnopbase\":\"{}\",\"opapi\":\"{}\"}},\"profile\":{{\"has_fractal_nz\":{},\"has_moe_ops\":{},\"has_gdn_ops\":{},\"has_fp8_quant_ops\":{},\"has_mxfp4_quant_ops\":{},\"supports_fp32_gdn_default\":{}}},\"probes_950\":{{{}}},\"bf16_mm_selftest\":{selftest_json},\"mxfp4_probe\":{mxfp4_json}}}",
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
            "--json",
            "--skip-selftest",
        ])
        .unwrap();
        assert_eq!(o.device, 2);
        assert!(o.probe_950);
        assert!(o.mxfp4);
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
        let json = format_json_report(&opts, 0, &libs, &profile, &report, Some(&failed), None, false);
        assert!(json.contains("\"cosine\":null"));
        assert!(json.contains("\"max_abs_err\":null"));
        assert!(json.contains("\"error\":\"mock \\\"err\\\"\""));
        assert!(!json.contains("NaN"));
    }
}
