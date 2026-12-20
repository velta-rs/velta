//! C99/C++ shared-library FFI (`libvelta.so` / `velta.dll`) implementing `include/velta.h`.
//!
//! All `unsafe` C-ABI code is strictly isolated in this crate so `velta-infer` remains 100%
//! `#![forbid(unsafe_code)]`. Every `extern "C"` entrypoint wraps its body in
//! `std::panic::catch_unwind` so Rust panics never unwind across the C ABI boundary.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;

use velta_infer::archs::{LoadOptions, LoadedModel};
use velta_infer::core::backend::OpBackend;
use velta_infer::core::cann_backend::CannBackend;
use velta_infer::core::cpu_mock::CpuMockBackend;
use velta_infer::core::tensor::DType;
use velta_infer::error::{InferError, InferResult};
use velta_infer::serve::sampler::{Sampler, SamplingParams};
use velta_infer::serve::tokenizer::{format_chatml, BpeTokenizer, ChatMessage, StreamDecoder};
use velta_infer::state::ModelState;
use velta_infer::weights::{
    is_encrypted_model_dir, ChaCha20WeightDecryptor, QuantConfig, QuantScheme, WeightDecryptor,
};

// ---------------------------------------------------------------------------
// Exact `include/velta.h` C-ABI Enums, Structs & Callback Types
// ---------------------------------------------------------------------------

/// Status codes returned by Velta C-ABI functions (`enum VeltaStatus` in `include/velta.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VeltaStatus {
    Ok = 0,
    ErrInvalidArg = 1,
    ErrIo = 2,
    ErrConfig = 3,
    ErrWeight = 4,
    ErrCryptoAuth = 5,
    ErrDevice = 6,
    ErrOom = 7,
    ErrRuntime = 8,
    ErrCancelled = 9,
}

/// Quantization mode for weight loading (`enum VeltaQuantMode` in `include/velta.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VeltaQuantMode {
    None = 0,
    W4a16Sym = 1,
    W4a16Asym = 2,
    W8a16Sym = 3,
}

const _: () = assert!(std::mem::size_of::<VeltaQuantMode>() == std::mem::size_of::<c_int>());
const _: () = assert!(std::mem::size_of::<bool>() == std::mem::size_of::<u8>());

/// Configuration for `velta_engine_load` (`struct VeltaLoadConfig` in `include/velta.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VeltaLoadConfig {
    pub device_id: i32,
    pub max_seq_len: usize,
    pub max_concurrency: usize,
    pub quant_mode: VeltaQuantMode,
    pub group_size: usize,
    pub enable_acl_graph: bool,
    pub enable_fractal_nz: bool,
    pub enable_paged_kv: bool,
    pub max_hbm_gib: f64,
    pub force_cpu: bool,
    pub key_env_var: *const c_char,
}

/// Per-request sampling & generation parameters (`struct VeltaGenConfig` in `include/velta.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VeltaGenConfig {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub apply_chat_template: bool,
}

/// Nullable C streaming callback (`typedef bool (*VeltaStreamCallback)(...)` in `include/velta.h`).
pub type VeltaStreamCallback = Option<
    unsafe extern "C" fn(utf8_delta: *const c_char, byte_len: usize, user_data: *mut c_void) -> bool,
>;

/// Opaque handle to a loaded Velta inference engine backed by a dedicated NPU worker OS thread.
pub struct VeltaEngine {
    tx: Mutex<Option<mpsc::Sender<WorkerMsg>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

// ---------------------------------------------------------------------------
// Thread-Local Last Error & C String Utilities
// ---------------------------------------------------------------------------

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn set_last_error(msg: impl Into<String>) {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(msg.into());
    });
}

fn fail(status: VeltaStatus, msg: impl Into<String>) -> VeltaStatus {
    set_last_error(msg);
    status
}

/// Converts a Rust string to a heap-allocated NUL-terminated C string, replacing any unexpected
/// interior NUL bytes so `CString::new` can never fail on decoded model output.
fn string_to_c_raw(text: &str) -> *mut c_char {
    let cstr = match CString::new(text) {
        Ok(s) => s,
        Err(_) => {
            let sanitized = text.replace('\0', "\u{FFFD}");
            CString::new(sanitized).unwrap_or_else(|_| CString::default())
        }
    };
    cstr.into_raw()
}

/// Safely borrows a non-null NUL-terminated UTF-8 C string.
unsafe fn cstr_to_str<'a>(ptr: *const c_char, arg_name: &str) -> Result<&'a str, (VeltaStatus, String)> {
    if ptr.is_null() {
        return Err((
            VeltaStatus::ErrInvalidArg,
            format!("{arg_name} must not be NULL"),
        ));
    }
    // SAFETY: Caller promises `ptr` points to a valid NUL-terminated C string for the call duration.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str().map_err(|e| {
        (
            VeltaStatus::ErrInvalidArg,
            format!("{arg_name} is not valid UTF-8: {e}"),
        )
    })
}

fn map_infer_error(err: &InferError) -> VeltaStatus {
    match err {
        InferError::Io(_) => VeltaStatus::ErrIo,
        InferError::Json(_) | InferError::Config(_) | InferError::Tokenizer(_) => {
            VeltaStatus::ErrConfig
        }
        InferError::Weight(msg) => {
            if msg.contains("AEAD")
                || msg.contains("ChaCha20-Poly1305")
                || msg.contains("Poly1305")
                || msg.contains("authentication failed")
            {
                VeltaStatus::ErrCryptoAuth
            } else {
                VeltaStatus::ErrWeight
            }
        }
        InferError::Cann(cann_err) => {
            let msg = cann_err.to_string();
            if msg.contains("out of memory") || msg.contains("207001") {
                VeltaStatus::ErrOom
            } else {
                VeltaStatus::ErrDevice
            }
        }
        InferError::Shape(_)
        | InferError::DType(_)
        | InferError::Runtime(_)
        | InferError::Verify(_)
        | InferError::Unsupported(_) => {
            let msg = err.to_string();
            if msg.contains("out of memory") || msg.contains("OOM") {
                VeltaStatus::ErrOom
            } else {
                VeltaStatus::ErrRuntime
            }
        }
    }
}

fn default_load_config() -> VeltaLoadConfig {
    VeltaLoadConfig {
        device_id: 0,
        max_seq_len: 4096,
        max_concurrency: 4,
        quant_mode: VeltaQuantMode::None,
        group_size: 128,
        enable_acl_graph: false,
        enable_fractal_nz: false,
        enable_paged_kv: false,
        max_hbm_gib: 0.0,
        force_cpu: false,
        key_env_var: ptr::null(),
    }
}

fn default_gen_config() -> VeltaGenConfig {
    VeltaGenConfig {
        max_tokens: 128,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        repetition_penalty: 1.0,
        seed: 42,
        apply_chat_template: false,
    }
}

// ---------------------------------------------------------------------------
// Dedicated NPU Worker Thread (Continuous Interleaved Batching)
// ---------------------------------------------------------------------------

struct ParsedLoadConfig {
    model_dir: PathBuf,
    device_id: i32,
    max_seq_len: usize,
    max_concurrency: usize,
    quant_scheme: QuantScheme,
    group_size: usize,
    enable_acl_graph: bool,
    enable_fractal_nz: bool,
    enable_paged_kv: bool,
    max_hbm_bytes: Option<usize>,
    force_cpu: bool,
    key_env_var: Option<String>,
}

enum WorkerEvent {
    Delta(String),
    Done,
    Error { status: VeltaStatus, message: String },
}

struct GenRequest {
    prompt: String,
    max_tokens: usize,
    sampling: SamplingParams,
    apply_chat_template: bool,
    event_tx: mpsc::Sender<WorkerEvent>,
    cancelled: Arc<AtomicBool>,
}

enum WorkerMsg {
    Generate(GenRequest),
    Shutdown,
}

struct WorkerEngine {
    backend: Arc<dyn OpBackend>,
    model: LoadedModel,
    tokenizer: BpeTokenizer,
    max_seq_len: usize,
}

struct ActiveSlot<'a> {
    state: ModelState,
    sampler: Sampler,
    decoder: StreamDecoder<'a>,
    history: Vec<u32>,
    completion_tokens: usize,
    max_tokens: usize,
    next_tok_input: u32,
    event_tx: mpsc::Sender<WorkerEvent>,
    cancelled: Arc<AtomicBool>,
}

impl ActiveSlot<'_> {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

fn build_worker_engine(cfg: &ParsedLoadConfig) -> InferResult<WorkerEngine> {
    let backend: Arc<dyn OpBackend> = if cfg.force_cpu {
        Arc::new(CpuMockBackend::new(DType::F32))
    } else {
        Arc::new(CannBackend::new_with_options(
            cfg.device_id,
            DType::BF16,
            cfg.enable_fractal_nz,
        )?)
    };
    backend.bind_thread()?;

    let decryptor: Option<Arc<dyn WeightDecryptor>> = match cfg.key_env_var.as_deref() {
        Some(env_var) => Some(Arc::new(ChaCha20WeightDecryptor::from_env_and_dir(
            &cfg.model_dir,
            env_var,
        )?)),
        None => None,
    };

    let is_encrypted = decryptor.is_some() || is_encrypted_model_dir(&cfg.model_dir);
    let cache_path = if cfg.quant_scheme != QuantScheme::None && !is_encrypted {
        let suffix = match cfg.quant_scheme {
            QuantScheme::W4A16Symmetric => "w4sym",
            QuantScheme::W4A16Asymmetric => "w4asym",
            QuantScheme::W8A16Symmetric => "w8sym",
            QuantScheme::None => unreachable!(),
        };
        Some(
            cfg.model_dir
                .join(format!("velta_{suffix}_g{}.velta-w4", cfg.group_size)),
        )
    } else {
        None
    };

    let quant_cfg = QuantConfig {
        scheme: cfg.quant_scheme,
        group_size: cfg.group_size,
        cache_path,
    };
    let load_opts = LoadOptions {
        use_acl_graph: cfg.enable_acl_graph,
        max_hbm_bytes: cfg.max_hbm_bytes,
        paged_kv: cfg.enable_paged_kv,
        decryptor,
        ..Default::default()
    };

    let model = LoadedModel::load_with_options(
        &cfg.model_dir,
        backend.as_ref(),
        &quant_cfg,
        cfg.max_seq_len,
        &load_opts,
    )?;
    // Drain temporary weight upload / FractalNZ conversion work before admitting the first request.
    backend.sync()?;
    let tokenizer = BpeTokenizer::from_model_dir(&cfg.model_dir)?;

    Ok(WorkerEngine {
        backend,
        model,
        tokenizer,
        max_seq_len: cfg.max_seq_len,
    })
}

fn release_state_immediately(engine: &WorkerEngine, state: ModelState) {
    let _ = engine.backend.sync();
    drop(state);
    let _ = engine.backend.sync();
}

fn admit_request<'a>(engine: &'a WorkerEngine, req: GenRequest) -> Option<ActiveSlot<'a>> {
    if req.cancelled.load(Ordering::Acquire) {
        return None;
    }

    let prompt_text = if req.apply_chat_template {
        let msgs = [ChatMessage {
            role: "user".to_string(),
            content: req.prompt,
            tool_calls: None,
        }];
        format_chatml(&msgs, true)
    } else {
        req.prompt
    };

    let prompt_ids = match engine.tokenizer.encode(&prompt_text) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => {
            let _ = req.event_tx.send(WorkerEvent::Error {
                status: VeltaStatus::ErrInvalidArg,
                message: "prompt encoded to zero tokens".into(),
            });
            return None;
        }
        Err(e) => {
            let _ = req.event_tx.send(WorkerEvent::Error {
                status: map_infer_error(&e),
                message: e.to_string(),
            });
            return None;
        }
    };

    if prompt_ids.len() >= engine.max_seq_len {
        let _ = req.event_tx.send(WorkerEvent::Error {
            status: VeltaStatus::ErrInvalidArg,
            message: format!(
                "prompt token length ({}) >= max_seq_len ({})",
                prompt_ids.len(),
                engine.max_seq_len
            ),
        });
        return None;
    }

    let remaining = engine.max_seq_len - prompt_ids.len();
    let max_tokens = req.max_tokens.min(remaining);
    if max_tokens == 0 {
        let _ = req.event_tx.send(WorkerEvent::Done);
        return None;
    }

    let mut state = match engine
        .model
        .new_state(engine.backend.as_ref(), engine.max_seq_len)
    {
        Ok(s) => s,
        Err(e) => {
            let _ = engine.backend.sync();
            let _ = req.event_tx.send(WorkerEvent::Error {
                status: map_infer_error(&e),
                message: e.to_string(),
            });
            return None;
        }
    };

    let logits_dev = match engine
        .model
        .prefill(engine.backend.as_ref(), &prompt_ids, &mut state)
    {
        Ok(l) => l,
        Err(e) => {
            release_state_immediately(engine, state);
            let _ = req.event_tx.send(WorkerEvent::Error {
                status: map_infer_error(&e),
                message: e.to_string(),
            });
            return None;
        }
    };

    let logits_f32 = match engine
        .backend
        .download(&logits_dev)
        .and_then(|h| h.to_f32_vec())
    {
        Ok(v) => v,
        Err(e) => {
            drop(logits_dev);
            release_state_immediately(engine, state);
            let _ = req.event_tx.send(WorkerEvent::Error {
                status: map_infer_error(&e),
                message: e.to_string(),
            });
            return None;
        }
    };
    drop(logits_dev);

    if req.cancelled.load(Ordering::Acquire) {
        release_state_immediately(engine, state);
        return None;
    }

    let mut sampler = Sampler::new(req.sampling);
    let eos_ids = &engine.model.config().eos_token_ids;
    let mut history = prompt_ids;
    let mut decoder = engine.tokenizer.stream_decoder(true);

    let first_tok = sampler.sample(&logits_f32, &history);
    if eos_ids.contains(&first_tok) {
        release_state_immediately(engine, state);
        let _ = req.event_tx.send(WorkerEvent::Done);
        return None;
    }

    history.push(first_tok);
    let piece = decoder.push(first_tok);
    if !piece.is_empty() && req.event_tx.send(WorkerEvent::Delta(piece)).is_err() {
        release_state_immediately(engine, state);
        return None;
    }

    if max_tokens <= 1 || state.seq_len() >= engine.max_seq_len {
        let tail = decoder.flush_lossy();
        if !tail.is_empty() && req.event_tx.send(WorkerEvent::Delta(tail)).is_err() {
            release_state_immediately(engine, state);
            return None;
        }
        release_state_immediately(engine, state);
        let _ = req.event_tx.send(WorkerEvent::Done);
        return None;
    }

    Some(ActiveSlot {
        state,
        sampler,
        decoder,
        history,
        completion_tokens: 1,
        max_tokens,
        next_tok_input: first_tok,
        event_tx: req.event_tx,
        cancelled: req.cancelled,
    })
}

fn step_slot(engine: &WorkerEngine, slot: &mut ActiveSlot<'_>) -> bool {
    if slot.is_cancelled() {
        return false;
    }

    let logits_dev = match engine.model.decode_step(
        engine.backend.as_ref(),
        slot.next_tok_input,
        &mut slot.state,
    ) {
        Ok(l) => l,
        Err(e) => {
            let _ = slot.event_tx.send(WorkerEvent::Error {
                status: map_infer_error(&e),
                message: e.to_string(),
            });
            return false;
        }
    };

    let logits_f32 = match engine
        .backend
        .download(&logits_dev)
        .and_then(|h| h.to_f32_vec())
    {
        Ok(v) => v,
        Err(e) => {
            let _ = slot.event_tx.send(WorkerEvent::Error {
                status: map_infer_error(&e),
                message: e.to_string(),
            });
            return false;
        }
    };
    drop(logits_dev);

    if slot.is_cancelled() {
        return false;
    }

    let next_tok = slot.sampler.sample(&logits_f32, &slot.history);
    let eos_ids = &engine.model.config().eos_token_ids;
    if eos_ids.contains(&next_tok) {
        let tail = slot.decoder.flush_lossy();
        if !tail.is_empty() && slot.event_tx.send(WorkerEvent::Delta(tail)).is_err() {
            return false;
        }
        let _ = slot.event_tx.send(WorkerEvent::Done);
        return false;
    }

    slot.history.push(next_tok);
    slot.completion_tokens += 1;
    slot.next_tok_input = next_tok;

    let piece = slot.decoder.push(next_tok);
    if !piece.is_empty() && slot.event_tx.send(WorkerEvent::Delta(piece)).is_err() {
        return false;
    }

    if slot.completion_tokens >= slot.max_tokens || slot.state.seq_len() >= engine.max_seq_len {
        let tail = slot.decoder.flush_lossy();
        if !tail.is_empty() && slot.event_tx.send(WorkerEvent::Delta(tail)).is_err() {
            return false;
        }
        let _ = slot.event_tx.send(WorkerEvent::Done);
        return false;
    }

    true
}

fn run_worker_loop(
    engine: &WorkerEngine,
    rx: &mpsc::Receiver<WorkerMsg>,
    max_concurrency: usize,
) {
    let mut active: Vec<ActiveSlot<'_>> = Vec::with_capacity(max_concurrency);
    let mut shutting_down = false;

    loop {
        if active.is_empty() {
            if shutting_down {
                break;
            }
            match rx.recv() {
                Ok(WorkerMsg::Generate(req)) => {
                    if let Some(slot) = admit_request(engine, req) {
                        active.push(slot);
                    }
                }
                Ok(WorkerMsg::Shutdown) | Err(_) => break,
            }
        }

        while !shutting_down && active.len() < max_concurrency {
            match rx.try_recv() {
                Ok(WorkerMsg::Generate(req)) => {
                    if let Some(slot) = admit_request(engine, req) {
                        active.push(slot);
                    }
                }
                Ok(WorkerMsg::Shutdown) | Err(mpsc::TryRecvError::Disconnected) => {
                    shutting_down = true;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            }
        }

        let mut idx = 0usize;
        while idx < active.len() {
            let keep = step_slot(engine, &mut active[idx]);
            if keep {
                idx += 1;
            } else {
                let removed = active.remove(idx);
                release_state_immediately(engine, removed.state);
            }

            if !shutting_down && active.len() < max_concurrency {
                match rx.try_recv() {
                    Ok(WorkerMsg::Generate(req)) => {
                        if let Some(slot) = admit_request(engine, req) {
                            active.push(slot);
                        }
                    }
                    Ok(WorkerMsg::Shutdown) | Err(mpsc::TryRecvError::Disconnected) => {
                        shutting_down = true;
                    }
                    Err(mpsc::TryRecvError::Empty) => {}
                }
            }
        }
    }

    if !active.is_empty() {
        let _ = engine.backend.sync();
        active.clear();
        let _ = engine.backend.sync();
    }
}

fn parse_load_config(
    model_dir: &Path,
    raw_cfg: *const VeltaLoadConfig,
) -> Result<ParsedLoadConfig, (VeltaStatus, String)> {
    if !model_dir.is_dir() {
        return Err((
            VeltaStatus::ErrIo,
            format!("model directory does not exist: {}", model_dir.display()),
        ));
    }

    if raw_cfg.is_null() {
        let def = default_load_config();
        return Ok(ParsedLoadConfig {
            model_dir: model_dir.to_path_buf(),
            device_id: def.device_id,
            max_seq_len: def.max_seq_len,
            max_concurrency: def.max_concurrency,
            quant_scheme: QuantScheme::None,
            group_size: def.group_size,
            enable_acl_graph: def.enable_acl_graph,
            enable_fractal_nz: def.enable_fractal_nz,
            enable_paged_kv: def.enable_paged_kv,
            max_hbm_bytes: None,
            force_cpu: def.force_cpu,
            key_env_var: None,
        });
    }

    // SAFETY: Caller provided a non-null `VeltaLoadConfig*`. Read `quant_mode` as raw `c_int`
    // and every C `bool` field as raw `u8 != 0` so non-canonical C byte values (e.g. `0x02`, `0xFF`,
    // or out-of-range enum discriminants) never trigger Rust UB.
    let (
        device_id,
        raw_max_seq_len,
        raw_max_concurrency,
        raw_quant_mode,
        raw_group_size,
        enable_acl_graph,
        enable_fractal_nz,
        enable_paged_kv,
        max_hbm_gib,
        force_cpu,
        key_env_ptr,
    ) = unsafe {
        (
            ptr::addr_of!((*raw_cfg).device_id).read(),
            ptr::addr_of!((*raw_cfg).max_seq_len).read(),
            ptr::addr_of!((*raw_cfg).max_concurrency).read(),
            ptr::addr_of!((*raw_cfg).quant_mode).cast::<c_int>().read(),
            ptr::addr_of!((*raw_cfg).group_size).read(),
            ptr::addr_of!((*raw_cfg).enable_acl_graph).cast::<u8>().read() != 0,
            ptr::addr_of!((*raw_cfg).enable_fractal_nz).cast::<u8>().read() != 0,
            ptr::addr_of!((*raw_cfg).enable_paged_kv).cast::<u8>().read() != 0,
            ptr::addr_of!((*raw_cfg).max_hbm_gib).read(),
            ptr::addr_of!((*raw_cfg).force_cpu).cast::<u8>().read() != 0,
            ptr::addr_of!((*raw_cfg).key_env_var).read(),
        )
    };

    if !force_cpu && device_id < 0 {
        return Err((
            VeltaStatus::ErrInvalidArg,
            format!("device_id must be non-negative, got {device_id}"),
        ));
    }

    let quant_scheme = match raw_quant_mode {
        0 => QuantScheme::None,
        1 => QuantScheme::W4A16Symmetric,
        2 => QuantScheme::W4A16Asymmetric,
        3 => QuantScheme::W8A16Symmetric,
        other => {
            return Err((
                VeltaStatus::ErrInvalidArg,
                format!("invalid VeltaQuantMode value: {other} (expected 0..=3)"),
            ));
        }
    };

    let max_seq_len = if raw_max_seq_len == 0 {
        4096
    } else {
        raw_max_seq_len
    };
    let max_concurrency = if raw_max_concurrency == 0 {
        4
    } else {
        raw_max_concurrency.clamp(1, 8)
    };

    let group_size = if quant_scheme == QuantScheme::None && raw_group_size == 0 {
        128
    } else {
        raw_group_size
    };
    if quant_scheme != QuantScheme::None && group_size > 0 && !group_size.is_multiple_of(32) {
        return Err((
            VeltaStatus::ErrInvalidArg,
            format!("group_size must be 0 (per-channel) or a multiple of 32, got {group_size}"),
        ));
    }

    let max_hbm_bytes = if !max_hbm_gib.is_finite() {
        return Err((
            VeltaStatus::ErrInvalidArg,
            format!("max_hbm_gib must be finite, got {max_hbm_gib}"),
        ));
    } else if max_hbm_gib <= 0.0 {
        None
    } else {
        let bytes = (max_hbm_gib * 1024.0 * 1024.0 * 1024.0) as u128;
        Some(usize::try_from(bytes).unwrap_or(usize::MAX))
    };

    let key_env_var = if key_env_ptr.is_null() {
        None
    } else {
        // SAFETY: Validated non-null `const char*` from caller config.
        let s = unsafe { cstr_to_str(key_env_ptr, "config.key_env_var") }?;
        if s.is_empty() {
            None
        } else {
            Some(s.to_string())
        }
    };

    Ok(ParsedLoadConfig {
        model_dir: model_dir.to_path_buf(),
        device_id,
        max_seq_len,
        max_concurrency,
        quant_scheme,
        group_size,
        enable_acl_graph,
        enable_fractal_nz,
        enable_paged_kv,
        max_hbm_bytes,
        force_cpu,
        key_env_var,
    })
}

fn parse_gen_config(
    raw_cfg: *const VeltaGenConfig,
) -> Result<(usize, SamplingParams, bool), (VeltaStatus, String)> {
    let (max_tokens, temperature, top_k, top_p, repetition_penalty, seed, apply_chat_template) =
        if raw_cfg.is_null() {
            let def = default_gen_config();
            (
                def.max_tokens,
                def.temperature,
                def.top_k,
                def.top_p,
                def.repetition_penalty,
                def.seed,
                def.apply_chat_template,
            )
        } else {
            // SAFETY: Caller passed a non-null `VeltaGenConfig*`. Read fields via `addr_of!`
            // and read `apply_chat_template` as raw `u8 != 0` so non-canonical C bool bytes
            // never cause Rust `bool` UB.
            unsafe {
                (
                    ptr::addr_of!((*raw_cfg).max_tokens).read(),
                    ptr::addr_of!((*raw_cfg).temperature).read(),
                    ptr::addr_of!((*raw_cfg).top_k).read(),
                    ptr::addr_of!((*raw_cfg).top_p).read(),
                    ptr::addr_of!((*raw_cfg).repetition_penalty).read(),
                    ptr::addr_of!((*raw_cfg).seed).read(),
                    ptr::addr_of!((*raw_cfg).apply_chat_template)
                        .cast::<u8>()
                        .read()
                        != 0,
                )
            }
        };

    if !temperature.is_finite() {
        return Err((
            VeltaStatus::ErrInvalidArg,
            format!("temperature must be finite, got {temperature}"),
        ));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err((
            VeltaStatus::ErrInvalidArg,
            format!("top_p must be in (0.0, 1.0], got {top_p}"),
        ));
    }
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return Err((
            VeltaStatus::ErrInvalidArg,
            format!("repetition_penalty must be finite and > 0.0, got {repetition_penalty}"),
        ));
    }

    let sampling = SamplingParams {
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        seed,
    };
    Ok((max_tokens, sampling, apply_chat_template))
}

fn submit_request(
    engine: &VeltaEngine,
    prompt: String,
    max_tokens: usize,
    sampling: SamplingParams,
    apply_chat_template: bool,
) -> Result<(mpsc::Receiver<WorkerEvent>, Arc<AtomicBool>), (VeltaStatus, String)> {
    let tx = {
        let guard = engine
            .tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.clone().ok_or_else(|| {
            (
                VeltaStatus::ErrRuntime,
                "VeltaEngine has already been shut down".to_string(),
            )
        })?
    };

    let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
    let cancelled = Arc::new(AtomicBool::new(false));
    let req = GenRequest {
        prompt,
        max_tokens,
        sampling,
        apply_chat_template,
        event_tx,
        cancelled: Arc::clone(&cancelled),
    };

    tx.send(WorkerMsg::Generate(req)).map_err(|_| {
        (
            VeltaStatus::ErrRuntime,
            "VeltaEngine worker thread is no longer running".to_string(),
        )
    })?;

    Ok((event_rx, cancelled))
}

// ---------------------------------------------------------------------------
// Exported C-ABI Functions (8/8 matching `include/velta.h`)
// ---------------------------------------------------------------------------

/// Populate `out_cfg` with safe default load options. NULL is a safe no-op.
///
/// # Safety
/// If `out_cfg` is non-NULL, it must be valid and writable for `size_of::<VeltaLoadConfig>()` bytes.
#[no_mangle]
pub unsafe extern "C" fn velta_load_config_default(out_cfg: *mut VeltaLoadConfig) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !out_cfg.is_null() {
            // SAFETY: Caller passed a valid writable `VeltaLoadConfig*`.
            unsafe {
                out_cfg.write(default_load_config());
            }
        }
    }));
}

/// Populate `out_cfg` with safe default generation options (greedy, 128 tokens). NULL is a safe no-op.
///
/// # Safety
/// If `out_cfg` is non-NULL, it must be valid and writable for `size_of::<VeltaGenConfig>()` bytes.
#[no_mangle]
pub unsafe extern "C" fn velta_gen_config_default(out_cfg: *mut VeltaGenConfig) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !out_cfg.is_null() {
            // SAFETY: Caller passed a valid writable `VeltaGenConfig*`.
            unsafe {
                out_cfg.write(default_gen_config());
            }
        }
    }));
}

/// Load a model directory and spawn the dedicated NPU worker OS thread.
///
/// # Safety
/// `model_dir_utf8` must be a valid NUL-terminated UTF-8 C string; `out_engine` must be a valid
/// writable pointer; if `config` is non-NULL, it must point to a valid [`VeltaLoadConfig`] (and
/// its `key_env_var`, if non-NULL, must be a valid NUL-terminated UTF-8 C string).
#[no_mangle]
pub unsafe extern "C" fn velta_engine_load(
    model_dir_utf8: *const c_char,
    config: *const VeltaLoadConfig,
    out_engine: *mut *mut VeltaEngine,
) -> VeltaStatus {
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();

        if out_engine.is_null() {
            return fail(VeltaStatus::ErrInvalidArg, "out_engine must not be NULL");
        }
        // SAFETY: Caller passed a writable `VeltaEngine**`; initialize to NULL before any error return.
        unsafe {
            out_engine.write(ptr::null_mut());
        }

        let model_dir_str = match unsafe { cstr_to_str(model_dir_utf8, "model_dir_utf8") } {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => {
                return fail(
                    VeltaStatus::ErrInvalidArg,
                    "model_dir_utf8 must not be empty",
                );
            }
            Err((st, msg)) => return fail(st, msg),
        };

        let parsed = match parse_load_config(Path::new(model_dir_str), config) {
            Ok(p) => p,
            Err((st, msg)) => return fail(st, msg),
        };

        let max_concurrency = parsed.max_concurrency;
        let (tx, rx) = mpsc::channel::<WorkerMsg>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(), (VeltaStatus, String)>>(1);

        let join_handle = match std::thread::Builder::new()
            .name("velta-capi-worker".into())
            .spawn(move || {
                let engine = match catch_unwind(AssertUnwindSafe(|| build_worker_engine(&parsed))) {
                    Ok(Ok(eng)) => eng,
                    Ok(Err(e)) => {
                        let _ = init_tx.send(Err((map_infer_error(&e), e.to_string())));
                        return;
                    }
                    Err(_) => {
                        let _ = init_tx.send(Err((
                            VeltaStatus::ErrRuntime,
                            "panic occurred while loading Velta engine".into(),
                        )));
                        return;
                    }
                };
                let _ = init_tx.send(Ok(()));

                let _ = catch_unwind(AssertUnwindSafe(|| {
                    run_worker_loop(&engine, &rx, max_concurrency);
                    let _ = engine.backend.sync();
                }));
            }) {
            Ok(h) => h,
            Err(e) => {
                return fail(
                    VeltaStatus::ErrRuntime,
                    format!("failed to spawn Velta worker thread: {e}"),
                );
            }
        };

        match init_rx.recv() {
            Ok(Ok(())) => {
                let boxed = Box::new(VeltaEngine {
                    tx: Mutex::new(Some(tx)),
                    worker: Mutex::new(Some(join_handle)),
                });
                // SAFETY: `out_engine` was validated non-null above.
                unsafe {
                    out_engine.write(Box::into_raw(boxed));
                }
                VeltaStatus::Ok
            }
            Ok(Err((st, msg))) => {
                let _ = join_handle.join();
                fail(st, msg)
            }
            Err(_) => {
                let _ = join_handle.join();
                fail(
                    VeltaStatus::ErrRuntime,
                    "Velta worker thread terminated unexpectedly during initialization",
                )
            }
        }
    })) {
        Ok(status) => status,
        Err(_) => fail(
            VeltaStatus::ErrRuntime,
            "unexpected Rust panic in velta_engine_load",
        ),
    }
}

/// Run synchronous completion generation for `prompt_utf8`.
///
/// # Safety
/// `engine` must be a live handle returned by [`velta_engine_load`]; `prompt_utf8` must be a valid
/// NUL-terminated UTF-8 C string; if `config` is non-NULL, it must point to a valid
/// [`VeltaGenConfig`]; `out_text_utf8` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn velta_generate(
    engine: *mut VeltaEngine,
    prompt_utf8: *const c_char,
    config: *const VeltaGenConfig,
    out_text_utf8: *mut *mut c_char,
) -> VeltaStatus {
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();

        if out_text_utf8.is_null() {
            return fail(VeltaStatus::ErrInvalidArg, "out_text_utf8 must not be NULL");
        }
        // SAFETY: Validated non-null `char**`; set to NULL before any failure path.
        unsafe {
            out_text_utf8.write(ptr::null_mut());
        }

        if engine.is_null() {
            return fail(VeltaStatus::ErrInvalidArg, "engine must not be NULL");
        }
        let prompt = match unsafe { cstr_to_str(prompt_utf8, "prompt_utf8") } {
            Ok(s) => s.to_string(),
            Err((st, msg)) => return fail(st, msg),
        };
        let (max_tokens, sampling, apply_chat_template) = match parse_gen_config(config) {
            Ok(v) => v,
            Err((st, msg)) => return fail(st, msg),
        };

        // SAFETY: Caller contract guarantees `engine` is live for the duration of this call.
        let engine_ref = unsafe { &*engine };
        let (event_rx, cancelled) = match submit_request(
            engine_ref,
            prompt,
            max_tokens,
            sampling,
            apply_chat_template,
        ) {
            Ok(v) => v,
            Err((st, msg)) => return fail(st, msg),
        };

        let mut full_text = String::new();
        while let Ok(ev) = event_rx.recv() {
            match ev {
                WorkerEvent::Delta(piece) => full_text.push_str(&piece),
                WorkerEvent::Done => {
                    let raw = string_to_c_raw(&full_text);
                    // SAFETY: `out_text_utf8` was validated non-null above.
                    unsafe {
                        out_text_utf8.write(raw);
                    }
                    return VeltaStatus::Ok;
                }
                WorkerEvent::Error { status, message } => {
                    return fail(status, message);
                }
            }
        }

        cancelled.store(true, Ordering::Release);
        fail(
            VeltaStatus::ErrRuntime,
            "Velta worker channel closed before completion",
        )
    })) {
        Ok(status) => status,
        Err(_) => fail(
            VeltaStatus::ErrRuntime,
            "unexpected Rust panic in velta_generate",
        ),
    }
}

/// Run streaming completion generation, invoking `callback` on the calling thread for each UTF-8 delta.
///
/// # Safety
/// `engine` must be a live handle returned by [`velta_engine_load`]; `prompt_utf8` must be a valid
/// NUL-terminated UTF-8 C string; if `config` is non-NULL, it must point to a valid
/// [`VeltaGenConfig`]; `callback` must be a valid C function pointer safe to call with `user_data`.
#[no_mangle]
pub unsafe extern "C" fn velta_generate_stream(
    engine: *mut VeltaEngine,
    prompt_utf8: *const c_char,
    config: *const VeltaGenConfig,
    callback: VeltaStreamCallback,
    user_data: *mut c_void,
) -> VeltaStatus {
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();

        if engine.is_null() {
            return fail(VeltaStatus::ErrInvalidArg, "engine must not be NULL");
        }
        let cb = match callback {
            Some(f) => f,
            None => return fail(VeltaStatus::ErrInvalidArg, "callback must not be NULL"),
        };
        let prompt = match unsafe { cstr_to_str(prompt_utf8, "prompt_utf8") } {
            Ok(s) => s.to_string(),
            Err((st, msg)) => return fail(st, msg),
        };
        let (max_tokens, sampling, apply_chat_template) = match parse_gen_config(config) {
            Ok(v) => v,
            Err((st, msg)) => return fail(st, msg),
        };

        // SAFETY: Caller contract guarantees `engine` is live for the duration of this call.
        let engine_ref = unsafe { &*engine };
        let (event_rx, cancelled) = match submit_request(
            engine_ref,
            prompt,
            max_tokens,
            sampling,
            apply_chat_template,
        ) {
            Ok(v) => v,
            Err((st, msg)) => return fail(st, msg),
        };

        while let Ok(ev) = event_rx.recv() {
            match ev {
                WorkerEvent::Delta(piece) => {
                    // Invoke C/Python callback strictly on the caller thread!
                    let keep_going = unsafe {
                        cb(
                            piece.as_ptr().cast::<c_char>(),
                            piece.len(),
                            user_data,
                        )
                    };
                    if !keep_going {
                        cancelled.store(true, Ordering::Release);
                        drop(event_rx);
                        return fail(
                            VeltaStatus::ErrCancelled,
                            "generation cancelled by stream callback",
                        );
                    }
                }
                WorkerEvent::Done => return VeltaStatus::Ok,
                WorkerEvent::Error { status, message } => {
                    return fail(status, message);
                }
            }
        }

        cancelled.store(true, Ordering::Release);
        fail(
            VeltaStatus::ErrRuntime,
            "Velta worker channel closed before stream completion",
        )
    })) {
        Ok(status) => status,
        Err(_) => fail(
            VeltaStatus::ErrRuntime,
            "unexpected Rust panic in velta_generate_stream",
        ),
    }
}

/// Return a newly allocated UTF-8 copy of the calling thread's last error message, or NULL if none.
///
/// # Safety
/// Any non-NULL pointer returned by this function MUST be freed via [`velta_free_string`].
#[no_mangle]
pub unsafe extern "C" fn velta_last_error() -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR.with(|slot| match slot.borrow().as_deref() {
            Some(msg) => string_to_c_raw(msg),
            None => ptr::null_mut(),
        })
    }))
    .unwrap_or(ptr::null_mut())
}

/// Free a NUL-terminated string returned by `velta_generate` or `velta_last_error`. NULL is a no-op.
///
/// # Safety
/// If `s` is non-NULL, it must have been returned by [`velta_generate`] or [`velta_last_error`]
/// and must not be freed more than once.
#[no_mangle]
pub unsafe extern "C" fn velta_free_string(s: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !s.is_null() {
            // SAFETY: `s` was allocated via `CString::into_raw` by `velta_generate` or `velta_last_error`.
            drop(unsafe { CString::from_raw(s) });
        }
    }));
}

/// Synchronize NPU streams, shut down the worker thread, and free `engine`. NULL is a no-op.
///
/// # Safety
/// If `engine` is non-NULL, it must have been returned by [`velta_engine_load`], must not be freed
/// more than once, and no concurrent calls may still be using it.
#[no_mangle]
pub unsafe extern "C" fn velta_engine_free(engine: *mut VeltaEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return;
        }
        // SAFETY: Caller transfers exclusive ownership of a valid `VeltaEngine*` from `velta_engine_load`.
        let boxed = unsafe { Box::from_raw(engine) };
        let tx = boxed
            .tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(tx) = tx {
            let _ = tx.send(WorkerMsg::Shutdown);
        }
        let handle = boxed
            .worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }));
}

// ---------------------------------------------------------------------------
// Unit & End-to-End C-ABI Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use velta_infer::core::tensor::HostTensor;
    use velta_infer::weights::write_safetensors;

    fn det_tensor(shape: Vec<usize>, seed: u64, scale: f32) -> HostTensor {
        let n: usize = shape.iter().product();
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
                / ((1u64 << 53) as f64);
            vals.push(((u as f32) * 2.0 - 1.0) * scale);
        }
        HostTensor::from_f32(shape, &vals, DType::F32).unwrap()
    }

    fn ones_tensor(shape: Vec<usize>) -> HostTensor {
        let n: usize = shape.iter().product();
        HostTensor::from_f32(shape, &vec![1.0f32; n], DType::F32).unwrap()
    }

    fn create_synthetic_qwen3_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("velta_capi_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 64usize;
        let hidden = 16usize;
        let inter = 32usize;
        let layers = 2usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 4usize;

        let cfg_json = format!(
            r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "eos_token_id": 63
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();

        // Build minimal valid ByteLevel BPE tokenizer covering ASCII letters + space + ChatML tokens
        let mut vocab_map: BTreeMap<String, usize> = BTreeMap::new();
        let base_chars: &[&str] = &[
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q",
            "r", "s", "t", "u", "v", "w", "x", "y", "z", "A", "B", "C", "D", "E", "F", "G", "H",
            "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y",
            "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "Ġ", "Ċ",
        ];
        for (i, tok) in base_chars.iter().enumerate() {
            vocab_map.insert((*tok).to_string(), i);
        }
        let vocab_entries: Vec<String> = vocab_map
            .iter()
            .map(|(k, v)| format!(r#""{k}": {v}"#))
            .collect();
        let tok_json = format!(
            r#"{{
            "model": {{
                "type": "BPE",
                "vocab": {{ {} }},
                "merges": []
            }},
            "added_tokens": [
                {{"id": 60, "content": "<|im_start|>", "special": true}},
                {{"id": 61, "content": "<|im_end|>", "special": true}},
                {{"id": 63, "content": "<|endoftext|>", "special": true}}
            ]
        }}"#,
            vocab_entries.join(", ")
        );
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

        let mut owned: Vec<(String, HostTensor)> = Vec::new();
        owned.push((
            "model.embed_tokens.weight".into(),
            det_tensor(vec![vocab, hidden], 11, 0.3),
        ));
        for i in 0..layers {
            let b = (i as u64 + 1) * 100;
            owned.push((
                format!("model.layers.{i}.input_layernorm.weight"),
                ones_tensor(vec![hidden]),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                det_tensor(vec![heads * head_dim, hidden], b + 1, 0.2),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                det_tensor(vec![kv_heads * head_dim, hidden], b + 2, 0.2),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                det_tensor(vec![kv_heads * head_dim, hidden], b + 3, 0.2),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                det_tensor(vec![hidden, heads * head_dim], b + 4, 0.2),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.q_norm.weight"),
                ones_tensor(vec![head_dim]),
            ));
            owned.push((
                format!("model.layers.{i}.self_attn.k_norm.weight"),
                ones_tensor(vec![head_dim]),
            ));
            owned.push((
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                ones_tensor(vec![hidden]),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.gate_proj.weight"),
                det_tensor(vec![inter, hidden], b + 5, 0.2),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.up_proj.weight"),
                det_tensor(vec![inter, hidden], b + 6, 0.2),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.down_proj.weight"),
                det_tensor(vec![hidden, inter], b + 7, 0.2),
            ));
        }
        owned.push(("model.norm.weight".into(), ones_tensor(vec![hidden])));

        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();
        dir
    }

    unsafe fn take_c_string(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null());
        let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
        unsafe { velta_free_string(ptr) };
        s
    }

    #[test]
    fn null_pointers_invalid_utf8_and_last_error_safety() {
        unsafe {
            // Default config NULL no-ops
            velta_load_config_default(ptr::null_mut());
            velta_gen_config_default(ptr::null_mut());
            velta_free_string(ptr::null_mut());
            velta_engine_free(ptr::null_mut());

            // Check default values
            let mut lcfg = default_load_config();
            lcfg.max_seq_len = 0;
            velta_load_config_default(&mut lcfg);
            assert_eq!(lcfg.device_id, 0);
            assert_eq!(lcfg.max_seq_len, 4096);
            assert_eq!(lcfg.max_concurrency, 4);
            assert_eq!(lcfg.quant_mode, VeltaQuantMode::None);
            assert_eq!(lcfg.group_size, 128);
            assert!(!lcfg.force_cpu);
            assert!(lcfg.key_env_var.is_null());

            let mut gcfg = default_gen_config();
            gcfg.max_tokens = 0;
            velta_gen_config_default(&mut gcfg);
            assert_eq!(gcfg.max_tokens, 128);
            assert_eq!(gcfg.temperature, 0.0);
            assert_eq!(gcfg.top_k, 40);
            assert!((gcfg.top_p - 0.95).abs() < 1e-6);
            assert_eq!(gcfg.repetition_penalty, 1.0);
            assert_eq!(gcfg.seed, 42);
            assert!(!gcfg.apply_chat_template);

            // NULL checks on velta_engine_load
            let mut eng: *mut VeltaEngine = ptr::null_mut();
            assert_eq!(
                velta_engine_load(ptr::null(), ptr::null(), &mut eng),
                VeltaStatus::ErrInvalidArg
            );
            assert!(eng.is_null());
            let err_msg = take_c_string(velta_last_error());
            assert!(err_msg.contains("model_dir_utf8"));

            let dir_c = CString::new("/nonexistent/velta_model_dir_xyz").unwrap();
            assert_eq!(
                velta_engine_load(dir_c.as_ptr(), ptr::null(), ptr::null_mut()),
                VeltaStatus::ErrInvalidArg
            );
            assert_eq!(
                velta_engine_load(dir_c.as_ptr(), ptr::null(), &mut eng),
                VeltaStatus::ErrIo
            );

            // Invalid UTF-8 bytes rejected cleanly
            let bad_utf8: [u8; 3] = [0xFF, 0xFE, 0x00];
            assert_eq!(
                velta_engine_load(bad_utf8.as_ptr().cast(), ptr::null(), &mut eng),
                VeltaStatus::ErrInvalidArg
            );
            let utf8_err = take_c_string(velta_last_error());
            assert!(utf8_err.contains("UTF-8"));

            // NULL checks on velta_generate & velta_generate_stream
            let prompt_c = CString::new("hello").unwrap();
            let mut out_ptr: *mut c_char = ptr::null_mut();
            assert_eq!(
                velta_generate(ptr::null_mut(), prompt_c.as_ptr(), ptr::null(), &mut out_ptr),
                VeltaStatus::ErrInvalidArg
            );
            assert_eq!(
                velta_generate(ptr::null_mut(), prompt_c.as_ptr(), ptr::null(), ptr::null_mut()),
                VeltaStatus::ErrInvalidArg
            );
            assert_eq!(
                velta_generate_stream(
                    ptr::null_mut(),
                    prompt_c.as_ptr(),
                    ptr::null(),
                    None,
                    ptr::null_mut(),
                ),
                VeltaStatus::ErrInvalidArg
            );
        }
    }

    struct StreamCollector {
        buf: String,
        chunks: usize,
        cancel_after: Option<usize>,
    }

    unsafe extern "C" fn test_stream_cb(
        utf8_delta: *const c_char,
        byte_len: usize,
        user_data: *mut c_void,
    ) -> bool {
        let state = unsafe { &mut *(user_data.cast::<StreamCollector>()) };
        let bytes = unsafe { std::slice::from_raw_parts(utf8_delta.cast::<u8>(), byte_len) };
        state.buf.push_str(std::str::from_utf8(bytes).unwrap());
        state.chunks += 1;
        match state.cancel_after {
            Some(limit) => state.chunks < limit,
            None => true,
        }
    }

    #[test]
    fn e2e_qwen3_load_generate_stream_cancel_and_multithread() {
        let dir = create_synthetic_qwen3_dir("e2e");
        let dir_c = CString::new(dir.to_str().unwrap()).unwrap();

        unsafe {
            let mut lcfg = default_load_config();
            velta_load_config_default(&mut lcfg);
            lcfg.force_cpu = true;
            lcfg.max_seq_len = 64;
            lcfg.max_concurrency = 4;

            let mut engine: *mut VeltaEngine = ptr::null_mut();
            let st = velta_engine_load(dir_c.as_ptr(), &lcfg, &mut engine);
            assert_eq!(st, VeltaStatus::Ok, "err={:?}", velta_last_error());
            assert!(!engine.is_null());
            assert!(velta_last_error().is_null());

            // 1. Synchronous generation
            let mut gcfg = default_gen_config();
            velta_gen_config_default(&mut gcfg);
            gcfg.max_tokens = 8;
            gcfg.temperature = 0.0;
            gcfg.seed = 42;

            let prompt_c = CString::new("hello world").unwrap();
            let mut out_ptr: *mut c_char = ptr::null_mut();
            assert_eq!(
                velta_generate(engine, prompt_c.as_ptr(), &gcfg, &mut out_ptr),
                VeltaStatus::Ok
            );
            let sync_text = take_c_string(out_ptr);
            assert!(!sync_text.is_empty(), "expected non-empty generated text");

            // 2. Full streaming generation must match synchronous greedy output identically
            let mut full_col = StreamCollector {
                buf: String::new(),
                chunks: 0,
                cancel_after: None,
            };
            assert_eq!(
                velta_generate_stream(
                    engine,
                    prompt_c.as_ptr(),
                    &gcfg,
                    Some(test_stream_cb),
                    (&mut full_col as *mut StreamCollector).cast::<c_void>(),
                ),
                VeltaStatus::Ok
            );
            assert_eq!(full_col.buf, sync_text);
            assert!(full_col.chunks >= 1);

            // 3. Early cancellation returns VELTA_ERR_CANCELLED immediately
            let mut cancel_col = StreamCollector {
                buf: String::new(),
                chunks: 0,
                cancel_after: Some(1),
            };
            assert_eq!(
                velta_generate_stream(
                    engine,
                    prompt_c.as_ptr(),
                    &gcfg,
                    Some(test_stream_cb),
                    (&mut cancel_col as *mut StreamCollector).cast::<c_void>(),
                ),
                VeltaStatus::ErrCancelled
            );
            assert_eq!(cancel_col.chunks, 1);
            let cancel_err = take_c_string(velta_last_error());
            assert!(cancel_err.contains("cancelled"));

            // 4. Multi-threaded concurrent calls sharing the same VeltaEngine* handle
            let engine_addr = engine as usize;
            let expected = sync_text.clone();
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let expected_copy = expected.clone();
                    std::thread::spawn(move || {
                        let eng_ptr = engine_addr as *mut VeltaEngine;
                        let p = CString::new("hello world").unwrap();
                        let mut cfg = default_gen_config();
                        velta_gen_config_default(&mut cfg);
                        cfg.max_tokens = 8;
                        cfg.temperature = 0.0;
                        let mut out: *mut c_char = ptr::null_mut();
                        let s = velta_generate(eng_ptr, p.as_ptr(), &cfg, &mut out);
                        assert_eq!(s, VeltaStatus::Ok);
                        let got = take_c_string(out);
                        assert_eq!(got, expected_copy);
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }

            // 5. NULL callback & invalid gen config rejected cleanly
            assert_eq!(
                velta_generate_stream(engine, prompt_c.as_ptr(), &gcfg, None, ptr::null_mut()),
                VeltaStatus::ErrInvalidArg
            );
            let mut bad_gcfg = gcfg;
            bad_gcfg.top_p = 1.5;
            let mut bad_out: *mut c_char = ptr::null_mut();
            assert_eq!(
                velta_generate(engine, prompt_c.as_ptr(), &bad_gcfg, &mut bad_out),
                VeltaStatus::ErrInvalidArg
            );
            assert!(bad_out.is_null());

            // 6. Clean engine shutdown & worker thread join
            velta_engine_free(engine);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn raw_non_canonical_c_bool_and_invalid_enum_bytes_avoid_ub() {
        let dir = std::env::temp_dir().join(format!("velta_capi_rawbool_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Populate `VeltaLoadConfig` inside `MaybeUninit` and poke raw byte `0x02` / `0xFF` into
        // every `bool` slot without ever constructing an invalid Rust `bool`.
        let mut raw_load = std::mem::MaybeUninit::<VeltaLoadConfig>::new(default_load_config());
        let load_ptr = raw_load.as_mut_ptr();
        unsafe {
            ptr::addr_of_mut!((*load_ptr).enable_acl_graph)
                .cast::<u8>()
                .write(0x02);
            ptr::addr_of_mut!((*load_ptr).enable_fractal_nz)
                .cast::<u8>()
                .write(0xFF);
            ptr::addr_of_mut!((*load_ptr).enable_paged_kv)
                .cast::<u8>()
                .write(0x02);
            ptr::addr_of_mut!((*load_ptr).force_cpu)
                .cast::<u8>()
                .write(0x02);
        }
        let parsed = parse_load_config(&dir, load_ptr.cast_const()).unwrap();
        assert!(parsed.enable_acl_graph);
        assert!(parsed.enable_fractal_nz);
        assert!(parsed.enable_paged_kv);
        assert!(parsed.force_cpu);

        // Out-of-range raw `quant_mode` integer (99) is cleanly rejected without UB.
        unsafe {
            ptr::addr_of_mut!((*load_ptr).quant_mode)
                .cast::<c_int>()
                .write(99);
        }
        let bad_enum = parse_load_config(&dir, load_ptr.cast_const());
        assert!(matches!(bad_enum, Err((VeltaStatus::ErrInvalidArg, _))));

        // Populate `VeltaGenConfig` inside `MaybeUninit` and poke raw byte `0x02` into `apply_chat_template`.
        let mut raw_gen = std::mem::MaybeUninit::<VeltaGenConfig>::new(default_gen_config());
        let gen_ptr = raw_gen.as_mut_ptr();
        unsafe {
            ptr::addr_of_mut!((*gen_ptr).apply_chat_template)
                .cast::<u8>()
                .write(0x02);
        }
        let (_max_tokens, _sampling, apply_chat) = parse_gen_config(gen_ptr.cast_const()).unwrap();
        assert!(apply_chat);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
