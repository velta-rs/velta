use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};

use crate::archs::{LoadOptions, LoadedModel, DEFAULT_PREFILL_CHUNK_SIZE};
use crate::core::backend::OpBackend;
use crate::core::cann_backend::CannBackend;
use crate::core::cpu_mock::CpuMockBackend;
use crate::core::tensor::{cosine_similarity, max_abs_err, DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::golden::{verify_against_golden, GoldenFile};
use crate::primitives::PlePlacementMode;
use crate::serve::ppl::evaluate_perplexity;
use crate::serve::sampler::{Sampler, SamplingParams};
use crate::serve::server::{
    run_http_server, ServeConfig, ServeEngine, ServeHandle, DEFAULT_MAX_CONCURRENCY,
};
use crate::serve::tokenizer::{format_chatml, BpeTokenizer, ChatMessage};
use crate::state::{KvCacheDType, DEFAULT_KV_BLOCK_SIZE};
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

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum KvDTypeArg {
    Compute,
    Fp8,
    I8,
}

impl KvDTypeArg {
    pub fn to_kv_dtype(self) -> KvCacheDType {
        match self {
            KvDTypeArg::Compute => KvCacheDType::Compute,
            KvDTypeArg::Fp8 => KvCacheDType::F8E4M3,
            KvDTypeArg::I8 => KvCacheDType::I8,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum PleModeArg {
    Auto,
    Hbm,
    Pinned,
    Disk,
}

impl PleModeArg {
    pub fn to_ple_mode(self) -> PlePlacementMode {
        match self {
            PleModeArg::Auto => PlePlacementMode::Auto,
            PleModeArg::Hbm => PlePlacementMode::Hbm,
            PleModeArg::Pinned => PlePlacementMode::Pinned,
            PleModeArg::Disk => PlePlacementMode::Disk,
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
    /// Probe Ascend NPU devices, HBM, CANN symbols, AclGraph, BF16 aclnnMm, MXFP4, and 950PR ops
    Doctor {
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = false)]
        mxfp4: bool,
        #[arg(long, default_value_t = false)]
        probe_950: bool,
    },

    /// Hardware microbenchmarks: HBM D2D bandwidth, BF16 GEMM, W4A16 decode/prefill, AclGraph replay
    Microbench {
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value_t = 64)]
        size_mb: usize,
    },

    /// Evaluate exact sliding-window cross-entropy and perplexity (PPL) on a text file or string
    EvalPpl {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        text_file: Option<PathBuf>,
        #[arg(long)]
        text: Option<String>,
        #[arg(long, default_value_t = 512)]
        stride: usize,
        #[arg(long, default_value_t = 2048)]
        max_seq_len: usize,
        #[arg(long, value_enum, default_value_t = QuantArg::None)]
        quant: QuantArg,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = false)]
        paged_kv: bool,
        #[arg(long, value_enum, default_value_t = KvDTypeArg::Compute)]
        kv_dtype: KvDTypeArg,
        #[arg(long, default_value_t = DEFAULT_PREFILL_CHUNK_SIZE)]
        prefill_chunk_size: usize,
        #[arg(long)]
        max_hbm_gib: Option<f64>,
        #[arg(long, default_value_t = false)]
        acl_graph: bool,
        #[arg(long, default_value_t = false)]
        nz: bool,
        #[arg(long, value_enum, default_value_t = PleModeArg::Auto)]
        ple_mode: PleModeArg,
        #[arg(long)]
        key_env: Option<String>,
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
        #[arg(long, value_enum, default_value_t = KvDTypeArg::Compute)]
        kv_dtype: KvDTypeArg,
        #[arg(long, default_value_t = DEFAULT_PREFILL_CHUNK_SIZE)]
        prefill_chunk_size: usize,
        #[arg(long)]
        max_hbm_gib: Option<f64>,
        #[arg(long, default_value_t = false)]
        sync_offload: bool,
        #[arg(long, value_enum, default_value_t = PleModeArg::Auto)]
        ple_mode: PleModeArg,
        #[arg(long, default_value_t = false)]
        mtp: bool,
        #[arg(long, default_value_t = 1)]
        mtp_steps: usize,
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
        /// Optional comma-separated list of prompt lengths (e.g. `4096,16384,32768,65536`)
        /// benchmarked sequentially on a single model load.
        #[arg(long)]
        prompt_lens: Option<String>,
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
        #[arg(long, value_enum, default_value_t = KvDTypeArg::Compute)]
        kv_dtype: KvDTypeArg,
        #[arg(long, default_value_t = DEFAULT_PREFILL_CHUNK_SIZE)]
        prefill_chunk_size: usize,
        #[arg(long)]
        max_hbm_gib: Option<f64>,
        #[arg(long, default_value_t = false)]
        sync_offload: bool,
        #[arg(long, value_enum, default_value_t = PleModeArg::Auto)]
        ple_mode: PleModeArg,
        #[arg(long, default_value_t = false)]
        mtp: bool,
        #[arg(long, default_value_t = 1)]
        mtp_steps: usize,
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
        #[arg(long, value_enum, default_value_t = PleModeArg::Auto)]
        ple_mode: PleModeArg,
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
        #[arg(long, value_enum, default_value_t = KvDTypeArg::Compute)]
        kv_dtype: KvDTypeArg,
        #[arg(long, default_value_t = DEFAULT_PREFILL_CHUNK_SIZE)]
        prefill_chunk_size: usize,
        #[arg(long)]
        max_hbm_gib: Option<f64>,
        #[arg(long, default_value_t = false)]
        sync_offload: bool,
        #[arg(long, value_enum, default_value_t = PleModeArg::Auto)]
        ple_mode: PleModeArg,
        #[arg(long, default_value_t = false)]
        no_prefix_cache: bool,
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

#[allow(clippy::too_many_arguments)]
fn build_load_options(
    model_dir: &Path,
    use_acl_graph: bool,
    paged_kv: bool,
    kv_dtype: KvCacheDType,
    prefill_chunk_size: usize,
    max_hbm_gib: Option<f64>,
    sync_offload: bool,
    ple_mode: PlePlacementMode,
    enable_mtp: bool,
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
        kv_dtype,
        kv_block_size: DEFAULT_KV_BLOCK_SIZE,
        prefill_chunk_size,
        ple_mode,
        enable_mtp,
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
        Command::Doctor {
            device,
            mxfp4,
            probe_950,
        } => cmd_doctor(device, mxfp4, probe_950),
        Command::Microbench {
            backend,
            device,
            iters,
            size_mb,
        } => cmd_microbench(backend, device, iters, size_mb),
        Command::EvalPpl {
            model,
            text_file,
            text,
            stride,
            max_seq_len,
            quant,
            group_size,
            backend,
            device,
            paged_kv,
            kv_dtype,
            prefill_chunk_size,
            max_hbm_gib,
            acl_graph,
            nz,
            ple_mode,
            key_env,
        } => {
            if acl_graph {
                eprintln!(
                    "[velta INFO] eval-ppl runs prefill windows only; skipping unused S=1 decode AclGraph capture"
                );
            }
            cmd_eval_ppl(
                &model,
                text_file.as_deref(),
                text.as_deref(),
                stride,
                max_seq_len,
                quant,
                group_size,
                backend,
                device,
                build_load_options(
                    &model,
                    false,
                    paged_kv,
                    kv_dtype.to_kv_dtype(),
                    prefill_chunk_size,
                    max_hbm_gib,
                    false,
                    ple_mode.to_ple_mode(),
                    false,
                    key_env.as_deref(),
                )?,
                nz,
            )
        }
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
            kv_dtype,
            prefill_chunk_size,
            max_hbm_gib,
            sync_offload,
            ple_mode,
            mtp,
            mtp_steps,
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
                kv_dtype.to_kv_dtype(),
                prefill_chunk_size,
                max_hbm_gib,
                sync_offload,
                ple_mode.to_ple_mode(),
                mtp,
                key_env.as_deref(),
            )?,
            nz,
            chat,
            mtp_steps,
        ),
        Command::Bench {
            model,
            prompt_len,
            prompt_lens,
            gen_len,
            quant,
            group_size,
            backend,
            device,
            acl_graph,
            nz,
            paged_kv,
            kv_dtype,
            prefill_chunk_size,
            max_hbm_gib,
            sync_offload,
            ple_mode,
            mtp,
            mtp_steps,
            key_env,
        } => {
            let lens = parse_prompt_lens(prompt_len, prompt_lens.as_deref())?;
            cmd_bench(
                &model,
                &lens,
                gen_len,
                quant,
                group_size,
                backend,
                device,
                build_load_options(
                    &model,
                    acl_graph,
                    paged_kv,
                    kv_dtype.to_kv_dtype(),
                    prefill_chunk_size,
                    max_hbm_gib,
                    sync_offload,
                    ple_mode.to_ple_mode(),
                    mtp,
                    key_env.as_deref(),
                )?,
                nz,
                mtp_steps,
            )
        }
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
            ple_mode,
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
                KvCacheDType::Compute,
                DEFAULT_PREFILL_CHUNK_SIZE,
                max_hbm_gib,
                sync_offload,
                ple_mode.to_ple_mode(),
                false,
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
            kv_dtype,
            prefill_chunk_size,
            max_hbm_gib,
            sync_offload,
            ple_mode,
            no_prefix_cache,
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
            !no_prefix_cache,
            build_load_options(
                &model,
                acl_graph,
                paged_kv,
                kv_dtype.to_kv_dtype(),
                prefill_chunk_size,
                max_hbm_gib,
                sync_offload,
                ple_mode.to_ple_mode(),
                false,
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

fn cmd_doctor(device_id: i32, probe_mxfp4: bool, probe_950: bool) -> InferResult<()> {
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
    let profile = cann.hardware_profile();

    println!("Device      : {} (visible count: {dev_count})", cann.device_name());
    println!("Profile     : {profile}");
    println!(
        "HBM Memory  : {:.1} MiB free / {:.1} MiB total",
        free_b as f64 / (1024.0 * 1024.0),
        total_b as f64 / (1024.0 * 1024.0)
    );
    println!("AclGraph    : {}", if report.acl_graph { "SUPPORTED" } else { "NOT FOUND" });
    println!("{report}");

    if probe_950 {
        println!("--- Ascend 950PR Readiness Probe ---");
        println!("SoC Family            : {}", profile.soc_family);
        println!(
            "SoC Name              : {}",
            profile.soc_name.as_deref().unwrap_or("unknown")
        );
        println!(
            "HBM Capacity          : {:.2} GiB free / {:.2} GiB total",
            profile.hbm_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            profile.hbm_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!(
            "CANN 9.2.1 Baseline   : {}/{} ops",
            report.available_count(),
            report.total_count()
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
    if probe_mxfp4 || probe_950 {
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

fn cmd_microbench(
    backend_arg: BackendArg,
    device: i32,
    iters: usize,
    size_mb: usize,
) -> InferResult<()> {
    if iters == 0 {
        return Err(InferError::Config("--iters must be >= 1".into()));
    }
    if size_mb == 0 {
        return Err(InferError::Config("--size-mb must be >= 1".into()));
    }

    let backend = create_backend(backend_arg, device, false)?;
    let dt = backend.compute_dtype();
    let dt_bytes = dt.elem_size_bytes().unwrap_or(2);
    let is_cpu = backend.device_name().contains("CpuMock");

    println!("=== Velta Hardware Microbench ===");
    println!(
        "Device       : {} (dtype={dt:?}, iters={iters})",
        backend.device_name()
    );

    // 1. HBM / Device D2D Bandwidth
    let d2d_bytes = size_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| InferError::Config("--size-mb overflow".into()))?;
    let src = backend.zeros(&[d2d_bytes], DType::U8)?;
    let dst = backend.alloc(&[d2d_bytes], DType::U8)?;
    for _ in 0..2 {
        backend.copy_slice(&dst, 0, &src, 0, d2d_bytes)?;
    }
    backend.sync()?;
    let t0 = Instant::now();
    for _ in 0..iters {
        backend.copy_slice(&dst, 0, &src, 0, d2d_bytes)?;
    }
    backend.sync()?;
    let d2d_s = t0.elapsed().as_secs_f64().max(1e-9);
    // D2D copies read `d2d_bytes` + write `d2d_bytes` => 2x bytes traffic on HBM.
    let d2d_gbps = (2.0 * (d2d_bytes as f64) * (iters as f64)) / d2d_s / 1e9;
    println!(
        "HBM D2D Copy : {size_mb} MiB x {iters} in {:.2} ms | {:.2} GB/s",
        d2d_s * 1000.0,
        d2d_gbps
    );
    drop(src);
    drop(dst);
    backend.sync()?;

    // 2. Dense BF16/compute GEMM (chunked <= 8 iters per sync so peak temp HBM stays <= 256 MiB
    //    and outputs remain live during timed `sync()`, keeping `aclrtFree` outside the timer!)
    let (m_gemm, k_gemm, n_gemm) = if is_cpu {
        (128usize, 256usize, 256usize)
    } else {
        (4096usize, 4096usize, 4096usize)
    };
    let a = backend.zeros(&[m_gemm, k_gemm], dt)?;
    let b_w = backend.zeros(&[k_gemm, n_gemm], dt)?;
    for _ in 0..2 {
        let _ = backend.linear(&a, &b_w, None)?;
    }
    backend.sync()?;
    let mut gemm_s = 0.0f64;
    let mut rem = iters;
    while rem > 0 {
        let batch = rem.min(8);
        let mut outs = Vec::with_capacity(batch);
        let t0 = Instant::now();
        for _ in 0..batch {
            outs.push(backend.linear(&a, &b_w, None)?);
        }
        backend.sync()?;
        gemm_s += t0.elapsed().as_secs_f64();
        drop(outs);
        backend.sync()?;
        rem -= batch;
    }
    let gemm_s = gemm_s.max(1e-9);
    let gemm_tflops = (2.0
        * (m_gemm as f64)
        * (k_gemm as f64)
        * (n_gemm as f64)
        * (iters as f64))
        / gemm_s
        / 1e12;
    println!(
        "{dt:?} GEMM   : {m_gemm}x{k_gemm}x{n_gemm} in {:.2} ms | {:.2} TFLOPS",
        gemm_s * 1000.0,
        gemm_tflops
    );
    drop(a);
    drop(b_w);
    backend.sync()?;

    // 3. W4A16 Decode (1xKxN) & Prefill (MxKxN)
    let (m_pre, k_w4, n_w4, gs) = if is_cpu {
        (32usize, 256usize, 256usize, 64usize)
    } else {
        (128usize, 4096usize, 4096usize, 128usize)
    };
    let groups = k_w4 / gs;
    let w_i4 = backend.zeros(&[k_w4, n_w4], DType::I4)?;
    let scale_host = HostTensor::from_f32(vec![groups, n_w4], &vec![0.05f32; groups * n_w4], dt)?;
    let scale = backend.upload(&scale_host)?;

    let x_dec = backend.zeros(&[1, k_w4], dt)?;
    for _ in 0..2 {
        let _ = backend.linear_w4a16(&x_dec, &w_i4, &scale, None, gs, None)?;
    }
    backend.sync()?;
    let mut w4_dec_s = 0.0f64;
    let mut rem = iters;
    while rem > 0 {
        let batch = rem.min(16);
        let mut outs = Vec::with_capacity(batch);
        let t0 = Instant::now();
        for _ in 0..batch {
            outs.push(backend.linear_w4a16(&x_dec, &w_i4, &scale, None, gs, None)?);
        }
        backend.sync()?;
        w4_dec_s += t0.elapsed().as_secs_f64();
        drop(outs);
        backend.sync()?;
        rem -= batch;
    }
    let w4_dec_s = w4_dec_s.max(1e-9);
    let eff_bytes = (k_w4 * n_w4) / 2 + groups * n_w4 * dt_bytes + (k_w4 + n_w4) * dt_bytes;
    let w4_dec_gbps = ((eff_bytes as f64) * (iters as f64)) / w4_dec_s / 1e9;
    println!(
        "W4A16 Decode : 1x{k_w4}x{n_w4} (g={gs}) in {:.2} ms | {:.2} GB/s effective",
        w4_dec_s * 1000.0,
        w4_dec_gbps
    );

    let x_pre = backend.zeros(&[m_pre, k_w4], dt)?;
    for _ in 0..2 {
        let _ = backend.linear_w4a16(&x_pre, &w_i4, &scale, None, gs, None)?;
    }
    backend.sync()?;
    let mut w4_pre_s = 0.0f64;
    let mut rem = iters;
    while rem > 0 {
        let batch = rem.min(16);
        let mut outs = Vec::with_capacity(batch);
        let t0 = Instant::now();
        for _ in 0..batch {
            outs.push(backend.linear_w4a16(&x_pre, &w_i4, &scale, None, gs, None)?);
        }
        backend.sync()?;
        w4_pre_s += t0.elapsed().as_secs_f64();
        drop(outs);
        backend.sync()?;
        rem -= batch;
    }
    let w4_pre_s = w4_pre_s.max(1e-9);
    let w4_pre_tflops = (2.0
        * (m_pre as f64)
        * (k_w4 as f64)
        * (n_w4 as f64)
        * (iters as f64))
        / w4_pre_s
        / 1e12;
    println!(
        "W4A16 Prefill: {m_pre}x{k_w4}x{n_w4} (g={gs}) in {:.2} ms | {:.2} TFLOPS",
        w4_pre_s * 1000.0,
        w4_pre_tflops
    );
    drop(x_dec);
    drop(x_pre);
    drop(w_i4);
    drop(scale);
    backend.sync()?;

    // 4. AclGraph Capture + Replay Overhead
    if backend.supports_graph_capture() {
        let dim = 1024usize;
        let g_a = backend.zeros(&[1, dim], dt)?;
        let g_b = backend.zeros(&[1, dim], dt)?;
        let g_out = backend.alloc(&[1, dim], dt)?;
        // Warmup 1 eager step before capture
        let sum = backend.add(&g_a, &g_b)?;
        backend.copy_slice(&g_out, 0, &sum, 0, dim)?;
        backend.sync()?;

        let mut body = || -> InferResult<()> {
            let s = backend.add(&g_a, &g_b)?;
            backend.copy_slice(&g_out, 0, &s, 0, dim)?;
            Ok(())
        };
        let t_cap = Instant::now();
        let captured = backend.capture_graph(&mut body)?;
        let cap_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
        if let Some(graph) = captured {
            let replay_iters = (iters * 10).max(100);
            for _ in 0..2 {
                backend.execute_graph(&graph)?;
            }
            backend.sync()?;
            let t_rep = Instant::now();
            for _ in 0..replay_iters {
                backend.execute_graph(&graph)?;
            }
            backend.sync()?;
            let rep_us = (t_rep.elapsed().as_secs_f64() * 1e6) / (replay_iters as f64);
            println!(
                "AclGraph     : capture={cap_ms:.2} ms | replay={rep_us:.2} us/graph ({replay_iters} iters)"
            );
        } else {
            println!("AclGraph     : capture returned None (Eager fallback)");
        }
        backend.sync()?;
    } else {
        println!("AclGraph     : UNSUPPORTED on {}", backend.device_name());
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_eval_ppl(
    model_dir: &Path,
    text_file: Option<&Path>,
    text_inline: Option<&str>,
    stride: usize,
    max_seq_len: usize,
    quant: QuantArg,
    group_size: usize,
    backend_arg: BackendArg,
    device: i32,
    load_opts: LoadOptions,
    nz: bool,
) -> InferResult<()> {
    let input_text = match (text_file, text_inline) {
        (Some(path), None) => std::fs::read_to_string(path).map_err(|e| {
            InferError::Runtime(format!(
                "failed to read --text-file {}: {e}",
                path.display()
            ))
        })?,
        (None, Some(s)) => s.to_string(),
        (Some(_), Some(_)) => {
            return Err(InferError::Config(
                "specify either --text-file or --text, not both".into(),
            ));
        }
        (None, None) => {
            return Err(InferError::Config(
                "eval-ppl requires either --text-file <PATH> or --text <STRING>".into(),
            ));
        }
    };

    let tokenizer = BpeTokenizer::from_model_dir(model_dir)?;
    let tokens = tokenizer.encode(&input_text)?;
    if tokens.len() < 2 {
        return Err(InferError::Runtime(format!(
            "eval-ppl input tokenized to only {} token(s); need >= 2",
            tokens.len()
        )));
    }

    let backend = create_backend(backend_arg, device, nz)?;
    let quant_cfg = build_quant_config(model_dir, quant, group_size, load_opts.decryptor.is_some());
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

    let rep = evaluate_perplexity(&model, backend.as_ref(), &tokens, max_seq_len, stride)?;

    println!("=== Velta Perplexity Evaluation ===");
    println!("Device       : {}", backend.device_name());
    println!("Load time    : {load_s:.2} s");
    println!(
        "Input tokens : {} (max_seq_len={max_seq_len}, stride={stride}, windows={})",
        tokens.len(),
        rep.windows
    );
    println!("tokens       : {}", rep.tokens_evaluated);
    println!("mean_nll     : {:.6}", rep.mean_nll);
    println!("ppl          : {:.4}", rep.ppl);
    println!("elapsed_s    : {:.2}", rep.elapsed_s);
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
    mtp_steps: usize,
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
    let is_greedy =
        sampling.temperature <= 0.0 && (sampling.repetition_penalty - 1.0).abs() < 1e-6;
    let mut sampler = Sampler::new(sampling);
    let eos_ids = model.config().eos_token_ids.clone();
    let mut history = prompt_ids.clone();
    let use_mtp = load_opts.enable_mtp
        && is_greedy
        && mtp_steps > 0
        && model.has_draft_head();

    let t_prefill = Instant::now();
    let (mut logits_dev, mut last_hidden) =
        model.prefill_with_hidden(backend.as_ref(), &prompt_ids, &mut state)?;
    backend.sync()?;
    let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let mut decoder = tokenizer.stream_decoder(true);
    let mut stdout = io::stdout().lock();
    let t_decode = Instant::now();
    let mut gen_count = 0usize;
    let mut mtp_accepted_total = 0usize;
    let mut mtp_proposed_total = 0usize;

    if use_mtp && max_tokens > 0 {
        let mut q4_mtp_state = model.new_mtp_qsa_state(backend.as_ref(), max_seq_len)?;
        let mut std_mtp_kv = model.new_mtp_kv_cache(backend.as_ref(), max_seq_len)?;
        let first_tok = backend.argmax_last_token(&logits_dev)?;
        if !eos_ids.contains(&first_tok) {
            history.push(first_tok);
            gen_count += 1;
            let piece = decoder.push(first_tok);
            if !piece.is_empty() {
                write!(stdout, "{piece}")?;
                stdout.flush()?;
            }
            let mut cur_tok = first_tok;
            while gen_count < max_tokens && state.seq_len() < max_seq_len {
                let k = mtp_steps.min(max_tokens - gen_count);
                let (outcome, next_h) = if let Some(ref mut qs) = q4_mtp_state {
                    model.decode_step_qwen4_mtp(
                        backend.as_ref(),
                        cur_tok,
                        &last_hidden,
                        k,
                        &mut state,
                        qs,
                    )?
                } else if let Some(ref mut kv) = std_mtp_kv {
                    model.decode_step_mtp(
                        backend.as_ref(),
                        cur_tok,
                        &last_hidden,
                        k,
                        &mut state,
                        kv,
                    )?
                } else {
                    break;
                };
                mtp_accepted_total += outcome.num_draft_accepted;
                mtp_proposed_total += outcome.num_draft_proposed;
                last_hidden = next_h;
                let mut hit_eos = false;
                for tok in outcome.accepted_tokens {
                    if eos_ids.contains(&tok) {
                        hit_eos = true;
                        break;
                    }
                    history.push(tok);
                    gen_count += 1;
                    let piece = decoder.push(tok);
                    if !piece.is_empty() {
                        write!(stdout, "{piece}")?;
                        stdout.flush()?;
                    }
                    cur_tok = tok;
                    if gen_count >= max_tokens {
                        break;
                    }
                }
                if hit_eos {
                    break;
                }
            }
        }
    } else {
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
    if use_mtp && mtp_proposed_total > 0 {
        let rate = 100.0 * (mtp_accepted_total as f64) / (mtp_proposed_total as f64);
        eprintln!(
            "[velta] mtp: accepted={mtp_accepted_total}/{mtp_proposed_total} ({rate:.1}%)"
        );
    }
    if let Some(offload) = model.offload_stats() {
        eprintln!("[velta] moe_offload: {offload}");
    }
    Ok(())
}

fn parse_prompt_lens(default_len: usize, raw: Option<&str>) -> InferResult<Vec<usize>> {
    let Some(s) = raw else {
        return Ok(vec![default_len.max(1)]);
    };
    let mut lens = Vec::new();
    for part in s.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: usize = trimmed.parse().map_err(|e| {
            InferError::Config(format!("invalid --prompt-lens entry '{trimmed}': {e}"))
        })?;
        if v == 0 {
            return Err(InferError::Config("--prompt-lens entries must be > 0".into()));
        }
        lens.push(v);
    }
    if lens.is_empty() {
        return Err(InferError::Config("--prompt-lens must contain at least one positive length".into()));
    }
    Ok(lens)
}

#[allow(clippy::too_many_arguments)]
fn cmd_bench(
    model_dir: &Path,
    prompt_lens: &[usize],
    gen_len: usize,
    quant: QuantArg,
    group_size: usize,
    backend_arg: BackendArg,
    device: i32,
    load_opts: LoadOptions,
    nz: bool,
    mtp_steps: usize,
) -> InferResult<()> {
    let backend = create_backend(backend_arg, device, nz)?;
    let quant_cfg = build_quant_config(model_dir, quant, group_size, load_opts.decryptor.is_some());
    let max_prompt = prompt_lens.iter().copied().max().unwrap_or(128);
    let max_seq_len = (max_prompt + gen_len + mtp_steps + 16).max(256);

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
    let use_mtp = load_opts.enable_mtp && mtp_steps > 0 && model.has_draft_head();

    for &prompt_len in prompt_lens {
        let seq_cap = (prompt_len + gen_len + mtp_steps + 16).max(256);
        let prompt_ids: Vec<u32> = (0..prompt_len)
            .map(|i| ((i * 131 + 17) % vocab) as u32)
            .collect();
        let mut state = model.new_state(backend.as_ref(), seq_cap)?;

        let t_pre = Instant::now();
        let (mut logits, mut last_hidden) =
            model.prefill_with_hidden(backend.as_ref(), &prompt_ids, &mut state)?;
        let mut next_tok = backend.argmax_last_token(&logits)?;
        backend.sync()?;
        let prefill_s = t_pre.elapsed().as_secs_f64();

        let t_dec = Instant::now();
        let mut generated = 0usize;
        let mut mtp_acc = 0usize;
        let mut mtp_prop = 0usize;
        if use_mtp {
            let mut q4_mtp_state = model.new_mtp_qsa_state(backend.as_ref(), seq_cap)?;
            let mut std_mtp_kv = model.new_mtp_kv_cache(backend.as_ref(), seq_cap)?;
            while generated < gen_len {
                let k = mtp_steps.min(gen_len - generated);
                let (outcome, next_h) = if let Some(ref mut qs) = q4_mtp_state {
                    model.decode_step_qwen4_mtp(
                        backend.as_ref(),
                        next_tok,
                        &last_hidden,
                        k,
                        &mut state,
                        qs,
                    )?
                } else if let Some(ref mut kv) = std_mtp_kv {
                    model.decode_step_mtp(
                        backend.as_ref(),
                        next_tok,
                        &last_hidden,
                        k,
                        &mut state,
                        kv,
                    )?
                } else {
                    break;
                };
                mtp_acc += outcome.num_draft_accepted;
                mtp_prop += outcome.num_draft_proposed;
                last_hidden = next_h;
                generated += outcome.accepted_tokens.len();
                if let Some(&last_t) = outcome.accepted_tokens.last() {
                    next_tok = last_t;
                }
            }
        } else {
            for _ in 0..gen_len {
                logits = model.decode_step(backend.as_ref(), next_tok, &mut state)?;
                next_tok = backend.argmax_last_token(&logits)?;
                generated += 1;
            }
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
            if load_opts.kv_dtype != KvCacheDType::Compute {
                format!(
                    "QuantizedPaged (dtype={:?}, block_size={})",
                    load_opts.kv_dtype, load_opts.kv_block_size
                )
            } else if load_opts.paged_kv {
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
            "Decode       : {generated} tok in {:.2} ms ({:.2} tok/s, {:.2} ms/tok)",
            decode_s * 1000.0,
            (generated as f64) / decode_s.max(1e-9),
            (decode_s * 1000.0) / (generated.max(1) as f64)
        );
        if use_mtp && mtp_prop > 0 {
            println!(
                "MTP Draft    : accepted={mtp_acc}/{mtp_prop} ({:.1}%)",
                100.0 * (mtp_acc as f64) / (mtp_prop as f64)
            );
        }
        println!("HBM Used     : {used_gb:.2} GiB / {total_gb:.2} GiB");
        if let Some(offload) = model.offload_stats() {
            println!("MoE Offload  : {offload}");
        }
        drop(logits);
        drop(last_hidden);
        drop(state);
        backend.sync()?;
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
    enable_prefix_cache: bool,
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
    let serve_cfg = ServeConfig {
        max_concurrency,
        enable_prefix_cache,
        ..ServeConfig::default()
    };
    let handle = ServeHandle::spawn_with_config(engine, serve_cfg)?;

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(run_http_server(host, port, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_stage_b_subcommands() {
        let doc = Cli::try_parse_from(["velta", "doctor", "--probe-950"]).unwrap();
        assert!(matches!(
            doc.command,
            Command::Doctor {
                probe_950: true,
                ..
            }
        ));

        let mb = Cli::try_parse_from([
            "velta",
            "microbench",
            "--backend",
            "cpu",
            "--iters",
            "3",
            "--size-mb",
            "2",
        ])
        .unwrap();
        assert!(matches!(
            mb.command,
            Command::Microbench {
                iters: 3,
                size_mb: 2,
                ..
            }
        ));

        let ppl = Cli::try_parse_from([
            "velta",
            "eval-ppl",
            "--model",
            "/tmp/m",
            "--text",
            "hello world",
            "--stride",
            "256",
            "--max-seq-len",
            "1024",
            "--paged-kv",
            "--max-hbm-gib",
            "24.5",
            "--acl-graph",
            "--nz",
        ])
        .unwrap();
        assert!(matches!(
            ppl.command,
            Command::EvalPpl {
                stride: 256,
                max_seq_len: 1024,
                paged_kv: true,
                max_hbm_gib: Some(gib),
                acl_graph: true,
                nz: true,
                ..
            } if (gib - 24.5).abs() < 1e-9
        ));

        let run_c = Cli::try_parse_from([
            "velta",
            "run",
            "--model",
            "/tmp/m",
            "--prompt",
            "hi",
            "--kv-dtype",
            "fp8",
            "--prefill-chunk-size",
            "512",
        ])
        .unwrap();
        assert!(matches!(
            run_c.command,
            Command::Run {
                kv_dtype: KvDTypeArg::Fp8,
                prefill_chunk_size: 512,
                ..
            }
        ));
    }

    #[test]
    fn microbench_runs_cleanly_on_cpu_mock() {
        cmd_microbench(BackendArg::Cpu, 0, 2, 1).unwrap();
        assert!(cmd_microbench(BackendArg::Cpu, 0, 0, 1).is_err());
        assert!(cmd_microbench(BackendArg::Cpu, 0, 1, 0).is_err());
    }
}
