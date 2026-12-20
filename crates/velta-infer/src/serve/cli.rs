use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};

use crate::archs::{LoadOptions, LoadedModel};
use crate::core::backend::OpBackend;
use crate::core::cann_backend::CannBackend;
use crate::core::cpu_mock::CpuMockBackend;
use crate::core::tensor::{cosine_similarity, max_abs_err, DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::golden::{verify_against_golden, GoldenFile};
use crate::serve::sampler::{Sampler, SamplingParams};
use crate::serve::server::{run_http_server, ServeEngine, ServeHandle, DEFAULT_MAX_CONCURRENCY};
use crate::serve::tokenizer::{format_chatml, BpeTokenizer, ChatMessage};
use crate::state::DEFAULT_KV_BLOCK_SIZE;
use crate::weights::{
    encrypt_model_dir, is_encrypted_model_dir, load_key_from_env, ChaCha20WeightDecryptor,
    QuantConfig, QuantScheme, WeightDecryptor,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum BackendArg {
    Auto,
    Cann,
    Cpu,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum QuantArg {
    None,
    W4a16,
    W4a16Asym,
    W8a16,
}

impl QuantArg {
    pub fn to_scheme(self) -> QuantScheme {
        match self {
            QuantArg::None => QuantScheme::None,
            QuantArg::W4a16 => QuantScheme::W4A16Symmetric,
            QuantArg::W4a16Asym => QuantScheme::W4A16Asymmetric,
            QuantArg::W8a16 => QuantScheme::W8A16Symmetric,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "velta",
    version,
    about = "Pure-Rust zero-Python multi-architecture LLM inference engine for Huawei Ascend NPU"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Probe Ascend NPU devices, HBM, CANN symbols, AclGraph, BF16 aclnnMm, and optional MXFP4
    Doctor {
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = false)]
        mxfp4: bool,
    },

    /// Stream-encrypt a safetensors model directory with ChaCha20-Poly1305 AEAD (key read from env)
    Encrypt {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        key_env: String,
    },

    /// Run single-prompt text generation
    Run {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, value_enum, default_value_t = QuantArg::None)]
        quant: QuantArg,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 4096)]
        max_seq_len: usize,
        #[arg(long, default_value_t = false)]
        acl_graph: bool,
        #[arg(long, default_value_t = false)]
        nz: bool,
        #[arg(long, default_value_t = false)]
        paged_kv: bool,
        #[arg(long)]
        max_hbm_gib: Option<f64>,
        #[arg(long, default_value_t = false)]
        sync_offload: bool,
        #[arg(long)]
        key_env: Option<String>,
        #[arg(long, default_value_t = false)]
        chat: bool,
    },

    /// Benchmark prefill (TTFT) and decode throughput (tok/s)
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 128)]
        prompt_len: usize,
        #[arg(long, default_value_t = 64)]
        gen_len: usize,
        #[arg(long, value_enum, default_value_t = QuantArg::None)]
        quant: QuantArg,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = false)]
        acl_graph: bool,
        #[arg(long, default_value_t = false)]
        nz: bool,
        #[arg(long, default_value_t = false)]
        paged_kv: bool,
        #[arg(long)]
        max_hbm_gib: Option<f64>,
        #[arg(long, default_value_t = false)]
        sync_offload: bool,
        #[arg(long)]
        key_env: Option<String>,
    },

    /// Verify layer-by-layer cosine similarity & top-1 token parity against a `.vgold` file
    Verify {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        golden: PathBuf,
        #[arg(long, default_value_t = 0.9995)]
        min_cosine: f64,
        #[arg(long, value_enum, default_value_t = QuantArg::None)]
        quant: QuantArg,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = false)]
        nz: bool,
        #[arg(long, default_value_t = false)]
        paged_kv: bool,
        #[arg(long)]
        max_hbm_gib: Option<f64>,
        #[arg(long, default_value_t = false)]
        sync_offload: bool,
        #[arg(long)]
        key_env: Option<String>,
    },

    /// Serve OpenAI-compatible HTTP/1.1 + SSE API (`/v1/chat/completions`, `/v1/models`, `/health`)
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, value_enum, default_value_t = QuantArg::None)]
        quant: QuantArg,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 4096)]
        max_seq_len: usize,
        #[arg(long, default_value_t = DEFAULT_MAX_CONCURRENCY)]
        max_concurrency: usize,
        #[arg(long, default_value_t = false)]
        acl_graph: bool,
        #[arg(long, default_value_t = false)]
        nz: bool,
        #[arg(long, default_value_t = false)]
        paged_kv: bool,
        #[arg(long)]
        max_hbm_gib: Option<f64>,
        #[arg(long, default_value_t = false)]
        sync_offload: bool,
        #[arg(long)]
        key_env: Option<String>,
    },
}

fn build_quant_config(
    model_dir: &Path,
    quant: QuantArg,
    group_size: usize,
    is_encrypted: bool,
) -> QuantConfig {
    let scheme = quant.to_scheme();
    // NEVER write plaintext `.velta-w4` disk cache for encrypted checkpoints.
    let cache_path = if scheme != QuantScheme::None
        && !is_encrypted
        && !is_encrypted_model_dir(model_dir)
    {
        let suffix = match scheme {
            QuantScheme::W4A16Symmetric => "w4sym",
            QuantScheme::W4A16Asymmetric => "w4asym",
            QuantScheme::W8A16Symmetric => "w8sym",
            QuantScheme::None => unreachable!(),
        };
        Some(model_dir.join(format!("velta_{suffix}_g{group_size}.velta-w4")))
    } else {
        None
    };
    QuantConfig {
        scheme,
        group_size,
        cache_path,
    }
}

fn build_load_options(
    model_dir: &Path,
    use_acl_graph: bool,
    paged_kv: bool,
    max_hbm_gib: Option<f64>,
    sync_offload: bool,
    key_env: Option<&str>,
) -> InferResult<LoadOptions> {
    let max_hbm_bytes = match max_hbm_gib {
        Some(gib) => {
            if !gib.is_finite() || gib <= 0.0 {
                return Err(InferError::Config(format!(
                    "--max-hbm-gib must be a finite positive number, got {gib}"
                )));
            }
            let bytes = (gib * 1024.0 * 1024.0 * 1024.0) as u128;
            Some(usize::try_from(bytes).unwrap_or(usize::MAX))
        }
        None => None,
    };
    let decryptor: Option<Arc<dyn WeightDecryptor>> = match key_env {
        Some(env_var) => Some(Arc::new(ChaCha20WeightDecryptor::from_env_and_dir(
            model_dir, env_var,
        )?)),
        None => None,
    };
    Ok(LoadOptions {
        use_acl_graph,
        max_hbm_bytes,
        sync_offload,
        paged_kv,
        kv_block_size: DEFAULT_KV_BLOCK_SIZE,
        decryptor,
    })
}

fn create_backend(kind: BackendArg, device_id: i32, enable_nz: bool) -> InferResult<Arc<dyn OpBackend>> {
    match kind {
        BackendArg::Cpu => Ok(Arc::new(CpuMockBackend::new(DType::F32))),
        BackendArg::Cann => Ok(Arc::new(CannBackend::new_with_options(
            device_id,
            DType::BF16,
            enable_nz,
        )?)),
        BackendArg::Auto => match CannBackend::new_with_options(device_id, DType::BF16, enable_nz) {
            Ok(cann) => Ok(Arc::new(cann)),
            Err(err) => {
                eprintln!(
                    "[velta] Ascend CANN unavailable ({err}); falling back to CpuMockBackend(F32)"
                );
                Ok(Arc::new(CpuMockBackend::new(DType::F32)))
            }
        },
    }
}

pub fn run_cli(cli: Cli) -> InferResult<()> {
    match cli.command {
        Command::Doctor { device, mxfp4 } => cmd_doctor(device, mxfp4),
        Command::Encrypt {
            model,
            out,
            key_env,
        } => cmd_encrypt(&model, &out, &key_env),
        Command::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            seed,
            quant,
            group_size,
            backend,
            device,
            max_seq_len,
            acl_graph,
            nz,
            paged_kv,
            max_hbm_gib,
            sync_offload,
            key_env,
            chat,
        } => cmd_run(
            &model,
            &prompt,
            max_tokens,
            SamplingParams {
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                seed,
            },
            quant,
            group_size,
            backend,
            device,
            max_seq_len,
            build_load_options(
                &model,
                acl_graph,
                paged_kv,
                max_hbm_gib,
                sync_offload,
                key_env.as_deref(),
            )?,
            nz,
            chat,
        ),
        Command::Bench {
            model,
            prompt_len,
            gen_len,
            quant,
            group_size,
            backend,
            device,
            acl_graph,
            nz,
            paged_kv,
            max_hbm_gib,
            sync_offload,
            key_env,
        } => cmd_bench(
            &model,
            prompt_len,
            gen_len,
            quant,
            group_size,
            backend,
            device,
            build_load_options(
                &model,
                acl_graph,
                paged_kv,
                max_hbm_gib,
                sync_offload,
                key_env.as_deref(),
            )?,
            nz,
        ),
        Command::Verify {
            model,
            golden,
            min_cosine,
            quant,
            group_size,
            backend,
            device,
            nz,
            paged_kv,
            max_hbm_gib,
            sync_offload,
            key_env,
        } => cmd_verify(
            &model,
            &golden,
            min_cosine,
            quant,
            group_size,
            backend,
            device,
            build_load_options(
                &model,
                false,
                paged_kv,
                max_hbm_gib,
                sync_offload,
                key_env.as_deref(),
            )?,
            nz,
        ),
        Command::Serve {
            model,
            host,
            port,
            quant,
            group_size,
            backend,
            device,
            max_seq_len,
            max_concurrency,
            acl_graph,
            nz,
            paged_kv,
            max_hbm_gib,
            sync_offload,
            key_env,
        } => cmd_serve(
            &model,
            &host,
            port,
            quant,
            group_size,
            backend,
            device,
            max_seq_len,
            max_concurrency,
            build_load_options(
                &model,
                acl_graph,
                paged_kv,
                max_hbm_gib,
                sync_offload,
                key_env.as_deref(),
            )?,
            nz,
        ),
    }
}

fn cmd_encrypt(src_dir: &Path, dst_dir: &Path, key_env: &str) -> InferResult<()> {
    let key = load_key_from_env(key_env)?;
    let t0 = Instant::now();
    let rep = encrypt_model_dir(src_dir, dst_dir, key)?;
    let elapsed = t0.elapsed().as_secs_f64();
    println!("=== Velta ChaCha20-Poly1305 Model Encryption ===");
    println!("Source       : {}", src_dir.display());
    println!("Destination  : {}", dst_dir.display());
    println!("Key Source   : env:{key_env} (32-byte AEAD key)");
    println!("Shards       : {}", rep.shards_encrypted);
    println!("Tensors      : {}", rep.tensors_encrypted);
    println!(
        "Weight Bytes : {:.2} MiB",
        rep.total_weight_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("Metadata     : {} files copied + .velta-enc.json", rep.metadata_files_copied);
    println!("Elapsed      : {elapsed:.2} s");
    Ok(())
}

fn cmd_doctor(device_id: i32, probe_mxfp4: bool) -> InferResult<()> {
    println!("=== Velta Doctor (Ascend CANN Diagnostics) ===");
    let cann = match CannBackend::new(device_id, DType::BF16) {
        Ok(b) => b,
        Err(e) => {
            println!("CANN status : UNAVAILABLE ({e})");
            println!("Fallback    : CpuMockBackend ready for local testing.");
            return Err(e);
        }
    };

    let dev_count = cann.runtime().device_count()?;
    let (free_b, total_b) = cann.mem_info()?;
    let report = cann.runtime().probe_symbols();

    println!("Device      : {} (visible count: {dev_count})", cann.device_name());
    println!(
        "HBM Memory  : {:.1} MiB free / {:.1} MiB total",
        free_b as f64 / (1024.0 * 1024.0),
        total_b as f64 / (1024.0 * 1024.0)
    );
    println!("AclGraph    : {}", if report.acl_graph { "SUPPORTED" } else { "NOT FOUND" });
    println!("{report}");

    // BF16 aclnnMm self-test (64x128 @ 128x64) vs CPU f64 reference
    let (m, k, n) = (64usize, 128usize, 64usize);
    let a_vals: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect();
    let b_vals: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.029).cos() * 0.5).collect();
    let a_host = HostTensor::from_f32(vec![m, k], &a_vals, DType::BF16)?;
    let b_host = HostTensor::from_f32(vec![k, n], &b_vals, DType::BF16)?;

    let a_dev = cann.upload(&a_host)?;
    let b_dev = cann.upload(&b_host)?;
    let t0 = Instant::now();
    let out_dev = cann.linear(&a_dev, &b_dev, None)?;
    cann.sync()?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let out_npu = cann.download(&out_dev)?.to_f32_vec()?;

    // Reference CPU f64 matmul using quantized BF16 inputs
    let a_q = a_host.to_f32_vec()?;
    let b_q = b_host.to_f32_vec()?;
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
    let cos = cosine_similarity(&out_npu, &out_cpu);
    let max_e = max_abs_err(&out_npu, &out_cpu);
    println!(
        "BF16 MM Test: 64x128x64 in {elapsed_ms:.2} ms | cosine={cos:.6} | max_abs_err={max_e:.6}"
    );
    if cos < 0.9995 {
        return Err(InferError::Verify(format!(
            "doctor BF16 aclnnMm self-test failed: cosine={cos:.6} < 0.9995"
        )));
    }
    if probe_mxfp4 {
        match cann.probe_mxfp4() {
            Ok(()) => {
                println!(
                    "MXFP4 Probe : SUPPORTED (aclnnWeightQuantBatchMatmulV2 F4E2M1+F8E8M0 g=32 succeeded)"
                );
            }
            Err(reason) => {
                println!(
                    "MXFP4 Probe : UNSUPPORTED on this NPU/CANN build ({reason}) — native MXFP4 typically requires Ascend 950+; 910B4 uses native W4A16 ACL_INT4"
                );
            }
        }
    }
    println!("Doctor Result: PASS");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    model_dir: &Path,
    prompt: &str,
    max_tokens: usize,
    sampling: SamplingParams,
    quant: QuantArg,
    group_size: usize,
    backend_arg: BackendArg,
    device: i32,
    max_seq_len: usize,
    load_opts: LoadOptions,
    nz: bool,
    chat: bool,
) -> InferResult<()> {
    let backend = create_backend(backend_arg, device, nz)?;
    let quant_cfg = build_quant_config(model_dir, quant, group_size, load_opts.decryptor.is_some());
    let t_load = Instant::now();
    let tokenizer = BpeTokenizer::from_model_dir(model_dir)?;
    let model = LoadedModel::load_with_options(
        model_dir,
        backend.as_ref(),
        &quant_cfg,
        max_seq_len,
        &load_opts,
    )?;
    backend.sync()?;
    let load_s = t_load.elapsed().as_secs_f64();

    let formatted = if chat {
        format_chatml(
            &[ChatMessage {
                role: "user".into(),
                content: prompt.into(),
                tool_calls: None,
            }],
            true,
        )
    } else {
        prompt.to_string()
    };
    let prompt_ids = tokenizer.encode(&formatted)?;
    if prompt_ids.is_empty() {
        return Err(InferError::Runtime("prompt encoded to zero tokens".into()));
    }

    let mut state = model.new_state(backend.as_ref(), max_seq_len)?;
    let mut sampler = Sampler::new(sampling);
    let eos_ids = model.config().eos_token_ids.clone();
    let mut history = prompt_ids.clone();

    let t_prefill = Instant::now();
    let mut logits_dev = model.prefill(backend.as_ref(), &prompt_ids, &mut state)?;
    backend.sync()?;
    let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let mut decoder = tokenizer.stream_decoder(true);
    let mut stdout = io::stdout().lock();
    let t_decode = Instant::now();
    let mut gen_count = 0usize;

    for step in 0..max_tokens {
        let logits_f32 = backend.download(&logits_dev)?.to_f32_vec()?;
        let next_tok = sampler.sample(&logits_f32, &history);
        if eos_ids.contains(&next_tok) {
            break;
        }
        history.push(next_tok);
        gen_count += 1;
        let piece = decoder.push(next_tok);
        if !piece.is_empty() {
            write!(stdout, "{piece}")?;
            stdout.flush()?;
        }
        if step + 1 >= max_tokens || state.seq_len() >= max_seq_len {
            break;
        }
        logits_dev = model.decode_step(backend.as_ref(), next_tok, &mut state)?;
    }
    let _ = backend.sync();
    let tail = decoder.flush_lossy();
    if !tail.is_empty() {
        write!(stdout, "{tail}")?;
    }
    writeln!(stdout)?;
    stdout.flush()?;

    let decode_s = t_decode.elapsed().as_secs_f64();
    let prefill_tps = (prompt_ids.len() as f64) / (ttft_ms / 1000.0).max(1e-9);
    let decode_tps = if gen_count > 0 {
        (gen_count as f64) / decode_s.max(1e-9)
    } else {
        0.0
    };
    eprintln!(
        "[velta] device={} | nz={} | acl_graph={} | load={load_s:.2}s | prompt={} tok ({ttft_ms:.1} ms, {prefill_tps:.1} tok/s) | gen={gen_count} tok ({decode_tps:.1} tok/s)",
        backend.device_name(),
        if backend.prefer_nz_weights() { "on" } else { "off" },
        model.acl_graph_stats(),
        prompt_ids.len()
    );
    if let Some(offload) = model.offload_stats() {
        eprintln!("[velta] moe_offload: {offload}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_bench(
    model_dir: &Path,
    prompt_len: usize,
    gen_len: usize,
    quant: QuantArg,
    group_size: usize,
    backend_arg: BackendArg,
    device: i32,
    load_opts: LoadOptions,
    nz: bool,
) -> InferResult<()> {
    let backend = create_backend(backend_arg, device, nz)?;
    let quant_cfg = build_quant_config(model_dir, quant, group_size, load_opts.decryptor.is_some());
    let max_seq_len = (prompt_len + gen_len + 16).max(256);

    let t_load = Instant::now();
    let model = LoadedModel::load_with_options(
        model_dir,
        backend.as_ref(),
        &quant_cfg,
        max_seq_len,
        &load_opts,
    )?;
    backend.sync()?;
    let load_s = t_load.elapsed().as_secs_f64();

    let vocab = model.config().vocab_size.max(16);
    let prompt_ids: Vec<u32> = (0..prompt_len)
        .map(|i| ((i * 131 + 17) % vocab) as u32)
        .collect();
    let mut state = model.new_state(backend.as_ref(), max_seq_len)?;

    let t_pre = Instant::now();
    let mut logits = model.prefill(backend.as_ref(), &prompt_ids, &mut state)?;
    let mut next_tok = backend.argmax_last_token(&logits)?;
    backend.sync()?;
    let prefill_s = t_pre.elapsed().as_secs_f64();

    let t_dec = Instant::now();
    for _ in 0..gen_len {
        logits = model.decode_step(backend.as_ref(), next_tok, &mut state)?;
        next_tok = backend.argmax_last_token(&logits)?;
    }
    backend.sync()?;
    let decode_s = t_dec.elapsed().as_secs_f64();

    let (free_b, total_b) = backend.mem_info().unwrap_or((0, 0));
    let used_gb = total_b.saturating_sub(free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gb = total_b as f64 / (1024.0 * 1024.0 * 1024.0);

    println!("=== Velta Benchmark ===");
    println!("Device       : {}", backend.device_name());
    println!(
        "WeightLayout : {}",
        if backend.prefer_nz_weights() {
            "FractalNZ"
        } else {
            "ND"
        }
    );
    println!("AclGraph     : {}", model.acl_graph_stats());
    println!(
        "KV Cache     : {}",
        if load_opts.paged_kv {
            format!("Paged (block_size={})", load_opts.kv_block_size)
        } else {
            "Contiguous BNSD".into()
        }
    );
    println!("Load time    : {load_s:.2} s");
    println!(
        "Prefill      : {prompt_len} tok in {:.2} ms ({:.2} tok/s)",
        prefill_s * 1000.0,
        (prompt_len as f64) / prefill_s.max(1e-9)
    );
    println!(
        "Decode       : {gen_len} tok in {:.2} ms ({:.2} tok/s, {:.2} ms/tok)",
        decode_s * 1000.0,
        (gen_len as f64) / decode_s.max(1e-9),
        (decode_s * 1000.0) / (gen_len.max(1) as f64)
    );
    println!("HBM Used     : {used_gb:.2} GiB / {total_gb:.2} GiB");
    if let Some(offload) = model.offload_stats() {
        println!("MoE Offload  : {offload}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify(
    model_dir: &Path,
    golden_path: &Path,
    min_cosine: f64,
    quant: QuantArg,
    group_size: usize,
    backend_arg: BackendArg,
    device: i32,
    load_opts: LoadOptions,
    nz: bool,
) -> InferResult<()> {
    let golden = GoldenFile::read(golden_path)?;
    let backend = create_backend(backend_arg, device, nz)?;
    let quant_cfg = build_quant_config(model_dir, quant, group_size, load_opts.decryptor.is_some());
    let max_seq_len = (golden.prompt_ids.len() + 16).max(64);
    let model = LoadedModel::load_with_options(
        model_dir,
        backend.as_ref(),
        &quant_cfg,
        max_seq_len,
        &load_opts,
    )?;
    let mut state = model.new_state(backend.as_ref(), max_seq_len)?;

    let dump = model.forward_with_layer_dumps(backend.as_ref(), &golden.prompt_ids, &mut state)?;
    let report = verify_against_golden(&dump, &golden, min_cosine)?;

    println!(
        "=== Velta Golden Verification ({}) ===",
        backend.device_name()
    );
    println!(
        "{:<16} {:<18} {:>10} {:>12} {:>12} {:>6}",
        "Tensor", "Shape", "Cosine", "MaxAbsErr", "MeanAbsErr", "Status"
    );
    for m in &report.metrics {
        println!(
            "{:<16} {:<18} {:>10.6} {:>12.6} {:>12.6} {:>6}",
            m.name,
            format!("{:?}", m.shape),
            m.cosine,
            m.max_abs_err,
            m.mean_abs_err,
            if m.passed { "PASS" } else { "FAIL" }
        );
    }
    println!(
        "Top-1 Token  : actual={:?} vs golden={:?} ({})",
        report.actual_top1,
        report.golden_top1,
        if report.top1_match { "MATCH" } else { "MISMATCH" }
    );

    if !report.all_passed {
        return Err(InferError::Verify(format!(
            "golden verification failed (min_cosine={min_cosine}, top1_match={})",
            report.top1_match
        )));
    }
    println!("Verify Result: PASS");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_serve(
    model_dir: &Path,
    host: &str,
    port: u16,
    quant: QuantArg,
    group_size: usize,
    backend_arg: BackendArg,
    device: i32,
    max_seq_len: usize,
    max_concurrency: usize,
    load_opts: LoadOptions,
    nz: bool,
) -> InferResult<()> {
    let backend = create_backend(backend_arg, device, nz)?;
    let quant_cfg = build_quant_config(model_dir, quant, group_size, load_opts.decryptor.is_some());
    let tokenizer = BpeTokenizer::from_model_dir(model_dir)?;
    let model = LoadedModel::load_with_options(
        model_dir,
        backend.as_ref(),
        &quant_cfg,
        max_seq_len,
        &load_opts,
    )?;
    backend.sync()?;

    let model_name = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("velta-model")
        .to_string();

    let engine = ServeEngine {
        model_name,
        backend,
        model,
        tokenizer,
        max_seq_len,
    };
    let handle = ServeHandle::spawn_with_concurrency(engine, max_concurrency)?;

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(run_http_server(host, port, handle))
}
