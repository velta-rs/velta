use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

use crate::archs::{LoadedModel, ModelArch};
use crate::core::backend::OpBackend;
use crate::error::{InferError, InferResult};
use crate::serve::metrics::ServeMetrics;
use crate::serve::sampler::{Sampler, SamplingParams};
use crate::serve::tokenizer::{
    format_chatml_qwen4, format_chatml_with_tools, BpeTokenizer, ChatMessage, StreamDecoder,
};
use crate::state::{ModelState, PrefixCache, DEFAULT_KV_BLOCK_SIZE};

const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_MAX_CONCURRENCY: usize = 4;
pub const MAX_SERVE_CONCURRENCY: usize = 64;
pub const DEFAULT_PREFIX_CACHE_MAX_ENTRIES: usize = 16;
pub const DEFAULT_PREFIX_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_IMAGES_PER_REQUEST: usize = 8;
const IMAGE_SENTINEL_PREFIX: &str = "\u{E000}VELTA_IMG_";
const IMAGE_SENTINEL_SUFFIX: &str = "\u{E001}";

fn image_sentinel(index: usize) -> String {
    format!("{IMAGE_SENTINEL_PREFIX}{index}{IMAGE_SENTINEL_SUFFIX}")
}

/// Runtime configuration for `ServeHandle` (concurrency cap and cross-request KV/state prefix cache).
#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub max_concurrency: usize,
    pub enable_prefix_cache: bool,
    pub prefix_cache_max_entries: usize,
    pub prefix_cache_max_bytes: usize,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            enable_prefix_cache: true,
            prefix_cache_max_entries: DEFAULT_PREFIX_CACHE_MAX_ENTRIES,
            prefix_cache_max_bytes: DEFAULT_PREFIX_CACHE_MAX_BYTES,
        }
    }
}

/// Inference engine owned exclusively by the dedicated NPU worker OS thread.
pub struct ServeEngine {
    pub model_name: String,
    pub backend: Arc<dyn OpBackend>,
    pub model: LoadedModel,
    pub tokenizer: BpeTokenizer,
    pub max_seq_len: usize,
}

/// OpenAI `reasoning_effort` tier controlling thinking behavior and `<think>...</think>` budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(ReasoningEffort::None),
            "low" => Ok(ReasoningEffort::Low),
            "medium" => Ok(ReasoningEffort::Medium),
            "high" => Ok(ReasoningEffort::High),
            other => Err(format!(
                "invalid reasoning_effort '{other}': expected one of \"none\", \"low\", \"medium\", \"high\""
            )),
        }
    }

    /// Maximum tokens permitted inside `<think>...</think>` before forcing `</think>\n` closure.
    pub fn thinking_token_budget(self) -> usize {
        match self {
            ReasoningEffort::None => 0,
            ReasoningEffort::Low => 256,
            ReasoningEffort::Medium => 1024,
            ReasoningEffort::High => 4096,
        }
    }

    /// Official Qwen4 `chat_template.jinja` effort label (`off` / `low` / `high` / `xhigh`).
    pub fn qwen4_label(self) -> &'static str {
        match self {
            ReasoningEffort::None => "off",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "high",
            ReasoningEffort::High => "xhigh",
        }
    }
}

/// Action returned by [`ThinkingBudgetTracker`] after observing one decoded token piece.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingBudgetAction {
    Continue,
    ForceCloseThink,
}

/// Streaming `<think>...</think>` token-budget tracker with split-token tag detection and zero
/// output buffering latency.
#[derive(Debug, Clone)]
pub struct ThinkingBudgetTracker {
    budget: usize,
    in_think: bool,
    think_tokens: usize,
    closed_by_budget: bool,
    recent: String,
}

impl ThinkingBudgetTracker {
    const OPEN_TAG: &'static str = "<think>";
    const CLOSE_TAG: &'static str = "</think>";

    pub fn from_effort(effort: ReasoningEffort) -> Self {
        Self::with_budget(effort.thinking_token_budget())
    }

    /// Construct a tracker for `effort` bounded by the request's `max_tokens` so non-`None`
    /// tiers always reserve room to close `</think>\n` and emit a final answer before truncation.
    pub fn from_effort_and_max_tokens(effort: ReasoningEffort, max_tokens: usize) -> Self {
        let base = effort.thinking_token_budget();
        if base == 0 {
            return Self::with_budget(0);
        }
        let answer_reserve = (max_tokens / 5).clamp(64, 384);
        let eff = if max_tokens > answer_reserve + 16 {
            base.min(max_tokens - answer_reserve)
        } else {
            base
        };
        Self::with_budget(eff)
    }

    pub fn with_budget(budget: usize) -> Self {
        Self {
            budget,
            in_think: false,
            think_tokens: 0,
            closed_by_budget: false,
            recent: String::new(),
        }
    }

    pub fn is_in_think(&self) -> bool {
        self.in_think
    }

    pub fn think_tokens(&self) -> usize {
        self.think_tokens
    }

    pub fn closed_by_budget(&self) -> bool {
        self.closed_by_budget
    }

    /// Observe one newly decoded token piece and return whether thinking must be closed now.
    pub fn observe_token(&mut self, piece: &str) -> ThinkingBudgetAction {
        if self.closed_by_budget {
            return ThinkingBudgetAction::Continue;
        }
        self.recent.push_str(piece);

        let mut opened_this_token = false;
        loop {
            if !self.in_think {
                if let Some(pos) = self.recent.find(Self::OPEN_TAG) {
                    self.in_think = true;
                    opened_this_token = true;
                    self.recent.drain(..pos + Self::OPEN_TAG.len());
                    continue;
                }
                break;
            } else if let Some(pos) = self.recent.find(Self::CLOSE_TAG) {
                self.in_think = false;
                self.recent.drain(..pos + Self::CLOSE_TAG.len());
                continue;
            } else {
                break;
            }
        }

        // Keep at most the last ~12 bytes on a valid UTF-8 boundary so split tags (`<` + `think>`)
        // still match across token boundaries without unbounded buffer growth.
        if self.recent.len() > 24 {
            let mut cut = self.recent.len() - 12;
            while cut < self.recent.len() && !self.recent.is_char_boundary(cut) {
                cut += 1;
            }
            self.recent.drain(..cut);
        }

        if self.in_think {
            if self.budget == 0 {
                self.in_think = false;
                self.closed_by_budget = true;
                return ThinkingBudgetAction::ForceCloseThink;
            }
            // Do not charge the `<think>` opener token itself against the thinking budget.
            if !opened_this_token {
                self.think_tokens += 1;
                if self.think_tokens >= self.budget {
                    self.in_think = false;
                    self.closed_by_budget = true;
                    return ThinkingBudgetAction::ForceCloseThink;
                }
            }
        }

        ThinkingBudgetAction::Continue
    }
}

/// Apply `reasoning_effort` prompt adjustments (`"none"` appends ` /no_think` to the last user turn).
pub fn apply_reasoning_effort_to_messages(
    messages: &mut [ChatMessage],
    effort: Option<ReasoningEffort>,
) {
    if effort != Some(ReasoningEffort::None) || messages.is_empty() {
        return;
    }
    let idx = messages
        .iter()
        .rposition(|m| m.role == "user")
        .unwrap_or(messages.len() - 1);
    let msg = &mut messages[idx];
    if !msg.content.contains("/no_think") {
        if !msg.content.is_empty() && !msg.content.ends_with(char::is_whitespace) {
            msg.content.push(' ');
        }
        msg.content.push_str("/no_think");
    }
}

enum GenEvent {
    Delta(String),
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: &'static str,
    },
    Error {
        status: &'static str,
        message: String,
    },
}

struct WorkerJob {
    req: ChatCompletionRequest,
    reasoning_effort: Option<ReasoningEffort>,
    chat_messages: Vec<ChatMessage>,
    image_urls: Vec<String>,
    enqueued_at: Instant,
    event_tx: mpsc::UnboundedSender<GenEvent>,
}

/// Active in-flight generation slot scheduled in round-robin interleaved continuous batching.
struct ActiveRequest<'a> {
    state: ModelState,
    sampler: Sampler,
    decoder: StreamDecoder<'a>,
    history: Vec<u32>,
    prompt_tokens: usize,
    completion_tokens: usize,
    max_tokens: usize,
    next_tok_input: u32,
    first_token_at: Instant,
    thinking_tracker: Option<ThinkingBudgetTracker>,
    event_tx: mpsc::UnboundedSender<GenEvent>,
}

/// Cached device HBM snapshot updated from the NPU worker thread so `/metrics` remains
/// non-blocking and safe even on unbound Tokio HTTP threads under CANN.
#[derive(Default)]
struct HbmSnapshot {
    used_bytes: AtomicU64,
    total_bytes: AtomicU64,
}

impl HbmSnapshot {
    fn update_from_backend(&self, backend: &dyn OpBackend) -> Option<(u64, u64)> {
        let (free, total) = backend.mem_info().ok()?;
        let used = total.saturating_sub(free) as u64;
        let tot = total as u64;
        self.used_bytes.store(used, Ordering::Relaxed);
        self.total_bytes.store(tot, Ordering::Relaxed);
        Some((used, tot))
    }

    fn load(&self) -> (u64, u64) {
        (
            self.used_bytes.load(Ordering::Relaxed),
            self.total_bytes.load(Ordering::Relaxed),
        )
    }
}

/// RAII request lifecycle guard ensuring `active_requests`, `ok`, `error`, and `cancelled`
/// Prometheus counters stay strictly balanced across every exit path (including mid-stream drops).
struct RequestMetricGuard {
    metrics: Arc<ServeMetrics>,
    finished: bool,
}

impl RequestMetricGuard {
    fn new(metrics: Arc<ServeMetrics>) -> Self {
        metrics.record_request_start();
        Self {
            metrics,
            finished: false,
        }
    }

    fn mark_ok(&mut self) {
        if !self.finished {
            self.finished = true;
            self.metrics.record_request_finish_ok();
        }
    }

    fn mark_error(&mut self) {
        if !self.finished {
            self.finished = true;
            self.metrics.record_request_finish_error();
        }
    }
}

impl Drop for RequestMetricGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            self.metrics.record_request_finish_cancelled();
        }
    }
}

/// Non-blocking handle to the dedicated NPU worker thread supporting up to 64-way interleaved
/// continuous batching, cross-request `PrefixCache`, and lock-free Prometheus `/metrics`.
///
/// `/health`, `/v1/models`, and `/metrics` read immutable/atomic state directly without blocking
/// on active generation, while `/v1/chat/completions` dispatches to the single OS thread bound via
/// `OpBackend::bind_thread()` (preventing `ACL_ERROR_RT_CONTEXT_NULL`).
#[derive(Clone)]
pub struct ServeHandle {
    pub model_name: String,
    pub device_name: String,
    pub max_concurrency: usize,
    job_tx: mpsc::Sender<WorkerJob>,
    metrics: Arc<ServeMetrics>,
    hbm_cache: Arc<HbmSnapshot>,
    worker_join: Arc<Mutex<Option<std::thread::JoinHandle<()>>>>,
}

impl ServeHandle {
    /// Spawn a dedicated NPU worker thread with default configuration (`max_concurrency = 4`,
    /// `PrefixCache` enabled).
    pub fn spawn(engine: ServeEngine) -> InferResult<Self> {
        Self::spawn_with_config(engine, ServeConfig::default())
    }

    /// Spawn a dedicated NPU worker thread supporting up to `max_concurrency` (clamped `1..=64`)
    /// interleaved active requests with `PrefixCache` enabled.
    pub fn spawn_with_concurrency(
        engine: ServeEngine,
        max_concurrency: usize,
    ) -> InferResult<Self> {
        Self::spawn_with_config(
            engine,
            ServeConfig {
                max_concurrency,
                ..ServeConfig::default()
            },
        )
    }

    /// Spawn a dedicated NPU worker thread with explicit [`ServeConfig`].
    pub fn spawn_with_config(engine: ServeEngine, config: ServeConfig) -> InferResult<Self> {
        let max_concurrency = config.max_concurrency.clamp(1, MAX_SERVE_CONCURRENCY);
        let model_name = engine.model_name.clone();
        let device_name = engine.backend.device_name();
        let metrics = Arc::new(ServeMetrics::new());
        let hbm_cache = Arc::new(HbmSnapshot::default());
        let queue_cap = max_concurrency.saturating_mul(4).max(64);
        let (job_tx, mut job_rx) = mpsc::channel::<WorkerJob>(queue_cap);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<InferResult<()>>(1);

        let worker_metrics = Arc::clone(&metrics);
        let worker_hbm = Arc::clone(&hbm_cache);
        let worker_cfg = ServeConfig {
            max_concurrency,
            ..config
        };

        let join_handle = std::thread::Builder::new()
            .name("velta-npu-worker".into())
            .spawn(move || {
                if let Err(e) = engine.backend.bind_thread() {
                    let _ = init_tx.send(Err(e));
                    return;
                }
                let _ = worker_hbm.update_from_backend(engine.backend.as_ref());
                let _ = init_tx.send(Ok(()));

                run_continuous_batch_worker(
                    &engine,
                    &mut job_rx,
                    &worker_cfg,
                    &worker_metrics,
                    &worker_hbm,
                );
                let _ = engine.backend.sync();
                let _ = worker_hbm.update_from_backend(engine.backend.as_ref());
            })?;

        init_rx.recv().map_err(|_| {
            InferError::Runtime("NPU worker thread exited unexpectedly during startup".into())
        })??;

        Ok(Self {
            model_name,
            device_name,
            max_concurrency,
            job_tx,
            metrics,
            hbm_cache,
            worker_join: Arc::new(Mutex::new(Some(join_handle))),
        })
    }

    /// Borrow the lock-free Prometheus telemetry registry.
    pub fn metrics(&self) -> &Arc<ServeMetrics> {
        &self.metrics
    }

    /// Return the latest worker-sampled HBM `(used_bytes, total_bytes)` snapshot.
    ///
    /// Reads the lock-free atomic cache updated exclusively on the bound NPU worker thread so
    /// `GET /metrics` never invokes `OpBackend::mem_info()` from an unbound Tokio HTTP thread.
    pub fn sample_hbm_bytes(&self) -> (u64, u64) {
        self.hbm_cache.load()
    }

    fn take_worker_join(&self) -> Option<std::thread::JoinHandle<()>> {
        self.worker_join
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
    }
}

/// Dedicated OS thread continuous-batching scheduler (up to 64 active slots):
/// - Admits up to `max_concurrency` concurrent requests without blocking.
/// - Reuses cached KV/recurrent prefixes across requests via session-local `PrefixCache`.
/// - Runs 1 `decode_step` per active request in round-robin order each tick, streaming tokens
///   immediately and opportunistically admitting new arrivals between ticks for low TTFT.
/// - Synchronizes device streams before dropping any completed or disconnected request's `ModelState`.
fn run_continuous_batch_worker(
    engine: &ServeEngine,
    job_rx: &mut mpsc::Receiver<WorkerJob>,
    config: &ServeConfig,
    metrics: &ServeMetrics,
    hbm_cache: &HbmSnapshot,
) {
    let max_concurrency = config.max_concurrency.clamp(1, MAX_SERVE_CONCURRENCY);
    let mut prefix_cache = if config.enable_prefix_cache
        && config.prefix_cache_max_entries > 0
        && config.prefix_cache_max_bytes > 0
    {
        Some(PrefixCache::new(
            DEFAULT_KV_BLOCK_SIZE,
            config.prefix_cache_max_entries,
            config.prefix_cache_max_bytes,
        ))
    } else {
        None
    };

    let mut active: Vec<ActiveRequest<'_>> = Vec::with_capacity(max_concurrency);
    let mut channel_closed = false;

    loop {
        if active.is_empty() {
            if channel_closed {
                break;
            }
            match job_rx.blocking_recv() {
                Some(job) => {
                    if let Some(slot) =
                        admit_job(engine, job, prefix_cache.as_mut(), metrics, hbm_cache)
                    {
                        active.push(slot);
                    }
                }
                None => break,
            }
        }

        // Non-blocking admission of queued requests while capacity remains.
        while !channel_closed && active.len() < max_concurrency {
            match job_rx.try_recv() {
                Ok(job) => {
                    if let Some(slot) =
                        admit_job(engine, job, prefix_cache.as_mut(), metrics, hbm_cache)
                    {
                        active.push(slot);
                    }
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    channel_closed = true;
                    break;
                }
            }
        }

        // Prune any disconnected clients before executing a batched decode tick.
        let mut prune_idx = 0usize;
        while prune_idx < active.len() {
            if active[prune_idx].event_tx.is_closed() {
                let removed = active.remove(prune_idx);
                release_state_and_refresh_hbm(engine, removed.state, hbm_cache);
            } else {
                prune_idx += 1;
            }
        }
        if active.is_empty() {
            continue;
        }

        // Batched decode tick: single-slot uses `decode_step` (full `AclGraph` fast path),
        // multi-slot (`B >= 2`) runs ONE batched `decode_batch` + single D2H logits transfer!
        if active.len() == 1 {
            let keep = step_active_request(engine, &mut active[0], metrics);
            if !keep {
                let removed = active.remove(0);
                release_state_and_refresh_hbm(engine, removed.state, hbm_cache);
            }
        } else {
            let tokens: Vec<u32> = active.iter().map(|s| s.next_tok_input).collect();
            let mut state_refs: Vec<&mut ModelState> =
                active.iter_mut().map(|s| &mut s.state).collect();
            let batch_res = engine
                .model
                .decode_batch(engine.backend.as_ref(), &tokens, &mut state_refs)
                .and_then(|logits_dev| engine.backend.download(&logits_dev))
                .and_then(|host| host.to_f32_vec());
            drop(state_refs);

            match batch_res {
                Ok(logits_flat) => {
                    let vocab = engine.model.config().vocab_size;
                    if logits_flat.len() != active.len() * vocab {
                        let msg = format!(
                            "decode_batch logits len {} != batch({}) * vocab({vocab})",
                            logits_flat.len(),
                            active.len()
                        );
                        for slot in active.drain(..) {
                            let _ = slot.event_tx.send(GenEvent::Error {
                                status: "500 Internal Server Error",
                                message: msg.clone(),
                            });
                            release_state_and_refresh_hbm(engine, slot.state, hbm_cache);
                        }
                    } else {
                        let mut keep_flags = Vec::with_capacity(active.len());
                        for (b, slot) in active.iter_mut().enumerate() {
                            let row = &logits_flat[b * vocab..(b + 1) * vocab];
                            keep_flags.push(finish_decode_step(engine, slot, row, metrics));
                        }
                        let mut i = 0usize;
                        for keep in keep_flags {
                            if keep {
                                i += 1;
                            } else {
                                let removed = active.remove(i);
                                release_state_and_refresh_hbm(engine, removed.state, hbm_cache);
                            }
                        }
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    for slot in active.drain(..) {
                        let _ = slot.event_tx.send(GenEvent::Error {
                            status: "500 Internal Server Error",
                            message: msg.clone(),
                        });
                        release_state_and_refresh_hbm(engine, slot.state, hbm_cache);
                    }
                }
            }
        }

        // Opportunistically admit newly arrived requests right after each batch tick while capacity remains.
        while !channel_closed && active.len() < max_concurrency {
            match job_rx.try_recv() {
                Ok(job) => {
                    if let Some(slot) =
                        admit_job(engine, job, prefix_cache.as_mut(), metrics, hbm_cache)
                    {
                        active.push(slot);
                    }
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    channel_closed = true;
                    break;
                }
            }
        }
    }

    // Drain & sync cleanly on shutdown
    if !active.is_empty() {
        let _ = engine.backend.sync();
        active.clear();
        let _ = engine.backend.sync();
    }
}

/// Synchronize streams, drop a completed/aborted request's `ModelState`, and immediately
/// drain the now-idle backend so its KV/recurrent HBM slabs return to the allocator right away.
fn release_state_immediately(engine: &ServeEngine, state: ModelState) {
    let _ = engine.backend.sync();
    drop(state);
    let _ = engine.backend.sync();
}

/// Release a request's `ModelState` and refresh the worker-owned HBM snapshot immediately.
fn release_state_and_refresh_hbm(engine: &ServeEngine, state: ModelState, hbm_cache: &HbmSnapshot) {
    release_state_immediately(engine, state);
    let _ = hbm_cache.update_from_backend(engine.backend.as_ref());
}

/// Feed `</think>\n` close tokens into `state` so the model transitions smoothly from reasoning
/// into its final answer once `reasoning_effort`'s thinking budget is exhausted.
///
/// Enforces remaining `max_tokens` and `engine.max_seq_len`, flushes pending multi-byte UTF-8
/// state from `decoder` before emitting close text, and emits `GenEvent::Error` on `decode_step`
/// failure so callers never observe a silent truncated `200 OK`.
#[allow(clippy::too_many_arguments)]
fn force_close_think_block(
    engine: &ServeEngine,
    state: &mut ModelState,
    decoder: &mut StreamDecoder<'_>,
    history: &mut Vec<u32>,
    completion_tokens: &mut usize,
    max_tokens: usize,
    next_tok_input: &mut u32,
    event_tx: &mpsc::UnboundedSender<GenEvent>,
    metrics: &ServeMetrics,
) -> bool {
    const CLOSE_TEXT: &str = "</think>\n";

    if event_tx.is_closed() {
        return false;
    }

    let rem_tokens = max_tokens.saturating_sub(*completion_tokens);
    let rem_seq = engine.max_seq_len.saturating_sub(state.seq_len());
    let allowed_steps = rem_tokens.min(rem_seq);
    if allowed_steps == 0 {
        return true;
    }

    let close_ids = match engine.tokenizer.encode(CLOSE_TEXT) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => return true,
        Err(e) => {
            let _ = event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
                message: format!("failed to encode think close tag: {e}"),
            });
            return false;
        }
    };
    let clamped = &close_ids[..close_ids.len().min(allowed_steps)];

    // Advance `next_tok_input` into `state` first, then feed all clamped close tokens except
    // the last, leaving `next_tok_input` at the last close token for the next decode step.
    let mut prev_tok = *next_tok_input;
    for &cid in clamped {
        if let Err(e) = engine
            .model
            .decode_step(engine.backend.as_ref(), prev_tok, state)
        {
            let _ = event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
                message: e.to_string(),
            });
            return false;
        }
        history.push(cid);
        *completion_tokens += 1;
        metrics.record_generated_tokens(1);
        prev_tok = cid;
    }
    *next_tok_input = prev_tok;

    // Flush any incomplete multi-byte UTF-8 bytes before emitting close text so bytes never
    // bleed across `</think>\n`.
    let pending = decoder.flush_lossy();
    if !pending.is_empty() && event_tx.send(GenEvent::Delta(pending)).is_err() {
        return false;
    }

    let emit_text = if clamped.len() == close_ids.len() {
        CLOSE_TEXT.to_string()
    } else {
        engine.tokenizer.decode(clamped, false).unwrap_or_default()
    };
    if !emit_text.is_empty() && event_tx.send(GenEvent::Delta(emit_text)).is_err() {
        return false;
    }

    true
}

/// Encode a formatted ChatML prompt containing per-image sentinels into token IDs, splicing
/// `image_token_counts[i]` copies of `image_token_id` at each image's exact position inside its
/// message turn and rejecting any unexpected stray `image_token_id` in user text segments.
pub fn splice_multimodal_prompt_ids(
    tokenizer: &BpeTokenizer,
    prompt_text: &str,
    image_token_counts: &[usize],
    image_token_id: u32,
) -> Result<Vec<u32>, String> {
    splice_multimodal_prompt_ids_with_bounds(
        tokenizer,
        prompt_text,
        image_token_counts,
        image_token_id,
        None,
        None,
    )
}

/// Variant of [`splice_multimodal_prompt_ids`] that falls back to explicit config-provided
/// `vision_start_token_id` / `vision_end_token_id` when `<|vision_start|>` / `<|vision_end|>`
/// are absent from the tokenizer vocabulary.
pub fn splice_multimodal_prompt_ids_with_bounds(
    tokenizer: &BpeTokenizer,
    prompt_text: &str,
    image_token_counts: &[usize],
    image_token_id: u32,
    fallback_vision_start_id: Option<u32>,
    fallback_vision_end_id: Option<u32>,
) -> Result<Vec<u32>, String> {
    let vision_start = tokenizer
        .token_to_id("<|vision_start|>")
        .or(fallback_vision_start_id);
    let vision_end = tokenizer
        .token_to_id("<|vision_end|>")
        .or(fallback_vision_end_id);
    let mut out = Vec::new();
    let mut rest = prompt_text;

    for (idx, &count) in image_token_counts.iter().enumerate() {
        let sentinel = image_sentinel(idx);
        let Some(pos) = rest.find(&sentinel) else {
            return Err(format!(
                "missing internal image placeholder sentinel for image {idx}"
            ));
        };
        let text_seg = &rest[..pos];
        if !text_seg.is_empty() {
            let seg_ids = tokenizer.encode(text_seg).map_err(|e| e.to_string())?;
            if seg_ids.contains(&image_token_id) {
                return Err(format!(
                    "unexpected image_token_id ({image_token_id}) found inside text segment"
                ));
            }
            out.extend_from_slice(&seg_ids);
        }
        if let Some(vs) = vision_start {
            out.push(vs);
        }
        out.extend(std::iter::repeat_n(image_token_id, count));
        if let Some(ve) = vision_end {
            out.push(ve);
        }
        rest = &rest[pos + sentinel.len()..];
    }

    if rest.contains(IMAGE_SENTINEL_PREFIX) {
        return Err("unmatched internal image placeholder sentinel in prompt".into());
    }
    if !rest.is_empty() {
        let tail_ids = tokenizer.encode(rest).map_err(|e| e.to_string())?;
        if tail_ids.contains(&image_token_id) {
            return Err(format!(
                "unexpected image_token_id ({image_token_id}) found inside text segment"
            ));
        }
        out.extend_from_slice(&tail_ids);
    }
    if out.is_empty() {
        return Err("prompt encoded to zero tokens".into());
    }
    Ok(out)
}

/// Validate, prefill (with `PrefixCache` when enabled), and emit the first generated token for an
/// incoming job. Returns `Some(ActiveRequest)` if more decode steps remain.
fn admit_job<'a>(
    engine: &'a ServeEngine,
    mut job: WorkerJob,
    prefix_cache: Option<&mut PrefixCache>,
    metrics: &ServeMetrics,
    hbm_cache: &HbmSnapshot,
) -> Option<ActiveRequest<'a>> {
    if job.event_tx.is_closed() {
        return None;
    }

    let mut preprocessed_images = Vec::with_capacity(job.image_urls.len());
    let mut image_token_counts = Vec::with_capacity(job.image_urls.len());
    let mut img_token_id_opt = None;
    let mut vision_bounds: (Option<u32>, Option<u32>) = (None, None);

    if !job.image_urls.is_empty() {
        let Some(vision) = engine.model.vision_encoder() else {
            let _ = job.event_tx.send(GenEvent::Error {
                status: "400 Bad Request",
                message: "loaded model does not include a vision encoder".to_string(),
            });
            return None;
        };
        let Some(img_tok_id) = vision.config.image_token_id else {
            let _ = job.event_tx.send(GenEvent::Error {
                status: "400 Bad Request",
                message: "vision_config missing image_token_id".into(),
            });
            return None;
        };
        img_token_id_opt = Some(img_tok_id);
        vision_bounds = (
            vision.config.vision_start_token_id,
            vision.config.vision_end_token_id,
        );

        for url in &job.image_urls {
            let img = match crate::vision::decode_data_url(url) {
                Ok(img) => img,
                Err(e) => {
                    let _ = job.event_tx.send(GenEvent::Error {
                        status: "400 Bad Request",
                        message: format!("invalid image_url: {e}"),
                    });
                    return None;
                }
            };
            match crate::vision::preprocess_patches_with_norm(
                &img,
                vision.config.patch_size,
                vision.config.spatial_merge_size,
                vision.max_side,
                vision.config.image_mean,
                vision.config.image_std,
            ) {
                Ok(pp) => {
                    let merged = pp.merged_tokens(vision.config.spatial_merge_size);
                    image_token_counts.push(merged);
                    preprocessed_images.push(pp);
                }
                Err(e) => {
                    let _ = job.event_tx.send(GenEvent::Error {
                        status: "400 Bad Request",
                        message: format!("image preprocessing failed: {e}"),
                    });
                    return None;
                }
            }
        }
    }

    let is_qwen4 = engine.model.config().arch() == ModelArch::Qwen4Moe;
    if !is_qwen4 {
        apply_reasoning_effort_to_messages(&mut job.chat_messages, job.reasoning_effort);
    }
    // Parse OpenAI `tool_choice` (`"none"`, `"auto"`, `"required"`, or `{"type":"function","function":{"name":...}}`).
    let tool_choice_mode = parse_tool_choice(job.req.tool_choice.as_ref());
    let effective_tools: Option<&[Value]> = match tool_choice_mode {
        ToolChoiceMode::None => None,
        _ => job.req.tools.as_deref().filter(|t| !t.is_empty()),
    };
    let forced_tool_prefix: Option<String> = if effective_tools.is_some()
        && is_qwen4
        && job.reasoning_effort == Some(ReasoningEffort::None)
    {
        match &tool_choice_mode {
            ToolChoiceMode::Required => Some("<tool_call>\n".to_string()),
            ToolChoiceMode::Named(fname) => Some(format!("<tool_call>\n<function={fname}>\n")),
            ToolChoiceMode::Auto | ToolChoiceMode::None => None,
        }
    } else {
        None
    };

    let format_prompt = |msgs: &[ChatMessage], add_gen: bool| -> String {
        if is_qwen4 {
            let effort_label = job
                .reasoning_effort
                .map_or("high", ReasoningEffort::qwen4_label);
            let prefill_empty_think = job.reasoning_effort == Some(ReasoningEffort::None);
            let mut rendered = format_chatml_qwen4(
                msgs,
                effective_tools,
                effort_label,
                prefill_empty_think,
                add_gen,
            );
            if add_gen {
                if let Some(ref pfx) = forced_tool_prefix {
                    rendered.push_str(pfx);
                }
            }
            rendered
        } else {
            format_chatml_with_tools(msgs, effective_tools, add_gen)
        }
    };
    let prompt_text = format_prompt(&job.chat_messages, true);
    let prompt_ids = if let Some(img_tok_id) = img_token_id_opt {
        match splice_multimodal_prompt_ids_with_bounds(
            &engine.tokenizer,
            &prompt_text,
            &image_token_counts,
            img_tok_id,
            vision_bounds.0,
            vision_bounds.1,
        ) {
            Ok(ids) => ids,
            Err(msg) => {
                let _ = job.event_tx.send(GenEvent::Error {
                    status: "400 Bad Request",
                    message: msg,
                });
                return None;
            }
        }
    } else {
        match engine.tokenizer.encode(&prompt_text) {
            Ok(ids) if !ids.is_empty() => ids,
            Ok(_) => {
                let _ = job.event_tx.send(GenEvent::Error {
                    status: "400 Bad Request",
                    message: "prompt encoded to zero tokens".into(),
                });
                return None;
            }
            Err(e) => {
                let _ = job.event_tx.send(GenEvent::Error {
                    status: "400 Bad Request",
                    message: e.to_string(),
                });
                return None;
            }
        }
    };

    if prompt_ids.len() >= engine.max_seq_len {
        let _ = job.event_tx.send(GenEvent::Error {
            status: "400 Bad Request",
            message: format!(
                "prompt length ({}) >= max_seq_len ({})",
                prompt_ids.len(),
                engine.max_seq_len
            ),
        });
        return None;
    }

    let remaining = engine.max_seq_len - prompt_ids.len();
    let max_tokens = job.req.max_tokens.unwrap_or(128).min(remaining);
    if max_tokens == 0 {
        let _ = job.event_tx.send(GenEvent::Done {
            prompt_tokens: prompt_ids.len(),
            completion_tokens: 0,
            finish_reason: "length",
        });
        return None;
    }

    let sampling = SamplingParams {
        temperature: job.req.temperature.unwrap_or(0.0),
        top_k: job.req.top_k.unwrap_or(40),
        top_p: job.req.top_p.unwrap_or(0.95),
        repetition_penalty: job.req.repetition_penalty.unwrap_or(1.0),
        seed: job.req.seed.unwrap_or(42),
    };
    let mut sampler = Sampler::new(sampling);
    let eos_ids = &engine.model.config().eos_token_ids;

    let mut state = match engine
        .model
        .new_state(engine.backend.as_ref(), engine.max_seq_len)
    {
        Ok(s) => s,
        Err(e) => {
            let _ = engine.backend.sync();
            let _ = hbm_cache.update_from_backend(engine.backend.as_ref());
            let _ = job.event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
                message: e.to_string(),
            });
            return None;
        }
    };

    let logits_dev = if !preprocessed_images.is_empty() {
        match engine.model.prefill_multimodal_preprocessed(
            engine.backend.as_ref(),
            &prompt_ids,
            &preprocessed_images,
            &mut state,
        ) {
            Ok(l) => l,
            Err(e) => {
                release_state_and_refresh_hbm(engine, state, hbm_cache);
                let _ = job.event_tx.send(GenEvent::Error {
                    status: "500 Internal Server Error",
                    message: e.to_string(),
                });
                return None;
            }
        }
    } else if let Some(cache) = prefix_cache {
        // For multi-message prompts (e.g. shared system prompt + varying user turn, or multi-turn
        // chat history), also snapshot the reusable prefix `chat_messages[..len - 1]` on a cold miss
        // so subsequent turns with the same system/history immediately hit `PrefixCache` even on
        // recurrent hybrid models like Qwen3.5!
        let shared_prefix_len = if job.chat_messages.len() >= 2 {
            let prefix_text = format_prompt(&job.chat_messages[..job.chat_messages.len() - 1], false);
            engine
                .tokenizer
                .encode(&prefix_text)
                .ok()
                .filter(|ids| !ids.is_empty() && ids.len() < prompt_ids.len() && prompt_ids.starts_with(ids))
                .map(|ids| ids.len())
        } else {
            None
        };

        let existing_match = cache.match_longest(&prompt_ids).map(|(n, _)| n).unwrap_or(0);
        let prefill_res = if let Some(sp_len) = shared_prefix_len.filter(|&l| existing_match < l) {
            match engine.model.prefill_with_prefix_cache(
                engine.backend.as_ref(),
                &prompt_ids[..sp_len],
                &mut state,
                cache,
            ) {
                Ok((_, reused)) => engine
                    .model
                    .prefill(engine.backend.as_ref(), &prompt_ids[sp_len..], &mut state)
                    .map(|l| (l, reused)),
                Err(e) => Err(e),
            }
        } else {
            engine.model.prefill_with_prefix_cache(
                engine.backend.as_ref(),
                &prompt_ids,
                &mut state,
                cache,
            )
        };

        match prefill_res {
            Ok((logits, reused_tokens)) => {
                metrics.record_prefix_cache(reused_tokens as u64);
                logits
            }
            Err(e) => {
                release_state_and_refresh_hbm(engine, state, hbm_cache);
                let _ = job.event_tx.send(GenEvent::Error {
                    status: "500 Internal Server Error",
                    message: e.to_string(),
                });
                return None;
            }
        }
    } else {
        match engine
            .model
            .prefill(engine.backend.as_ref(), &prompt_ids, &mut state)
        {
            Ok(l) => l,
            Err(e) => {
                release_state_and_refresh_hbm(engine, state, hbm_cache);
                let _ = job.event_tx.send(GenEvent::Error {
                    status: "500 Internal Server Error",
                    message: e.to_string(),
                });
                return None;
            }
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
            release_state_and_refresh_hbm(engine, state, hbm_cache);
            let _ = job.event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
                message: e.to_string(),
            });
            return None;
        }
    };
    drop(logits_dev);
    let _ = hbm_cache.update_from_backend(engine.backend.as_ref());

    let prompt_tokens = prompt_ids.len();
    metrics.record_prompt_tokens(prompt_tokens as u64);
    let first_token_at = Instant::now();
    metrics.observe_ttft(first_token_at.saturating_duration_since(job.enqueued_at));

    let mut history = prompt_ids;
    let mut decoder = engine.tokenizer.stream_decoder(true);
    let mut thinking_tracker = job
        .reasoning_effort
        .map(|eff| ThinkingBudgetTracker::from_effort_and_max_tokens(eff, max_tokens));

    if let Some(ref pfx) = forced_tool_prefix {
        if job.event_tx.send(GenEvent::Delta(pfx.clone())).is_err() {
            release_state_and_refresh_hbm(engine, state, hbm_cache);
            return None;
        }
    }

    let first_tok = sampler.sample(&logits_f32, &history);
    if eos_ids.contains(&first_tok) {
        release_state_and_refresh_hbm(engine, state, hbm_cache);
        let _ = job.event_tx.send(GenEvent::Done {
            prompt_tokens,
            completion_tokens: 0,
            finish_reason: "stop",
        });
        return None;
    }

    history.push(first_tok);
    metrics.record_generated_tokens(1);
    let mut completion_tokens = 1usize;
    let mut next_tok_input = first_tok;

    let piece = decoder.push(first_tok);
    if !piece.is_empty() && job.event_tx.send(GenEvent::Delta(piece.clone())).is_err() {
        release_state_and_refresh_hbm(engine, state, hbm_cache);
        return None;
    }

    if let Some(tracker) = thinking_tracker.as_mut() {
        if tracker.observe_token(&piece) == ThinkingBudgetAction::ForceCloseThink
            && !force_close_think_block(
                engine,
                &mut state,
                &mut decoder,
                &mut history,
                &mut completion_tokens,
                max_tokens,
                &mut next_tok_input,
                &job.event_tx,
                metrics,
            )
        {
            release_state_and_refresh_hbm(engine, state, hbm_cache);
            return None;
        }
    }

    if completion_tokens >= max_tokens || state.seq_len() >= engine.max_seq_len {
        let tail = decoder.flush_lossy();
        if !tail.is_empty() {
            let _ = job.event_tx.send(GenEvent::Delta(tail));
        }
        release_state_and_refresh_hbm(engine, state, hbm_cache);
        let _ = job.event_tx.send(GenEvent::Done {
            prompt_tokens,
            completion_tokens,
            finish_reason: "length",
        });
        return None;
    }

    Some(ActiveRequest {
        state,
        sampler,
        decoder,
        history,
        prompt_tokens,
        completion_tokens,
        max_tokens,
        next_tok_input,
        first_token_at,
        thinking_tracker,
        event_tx: job.event_tx,
    })
}

fn observe_slot_tpot(slot: &ActiveRequest<'_>, metrics: &ServeMetrics) {
    if slot.completion_tokens > 1 {
        let decode_dur = Instant::now().saturating_duration_since(slot.first_token_at);
        let steps = (slot.completion_tokens - 1) as u32;
        metrics.observe_tpot(decode_dur / steps);
    }
}

/// Shared post-logits processing for both single-slot `decode_step` and batched `decode_batch`:
/// samples next token, handles EOS, streams UTF-8 piece, enforces `ThinkingBudgetTracker` &
/// `max_tokens` / `max_seq_len`. Returns `true` if `slot` remains active.
fn finish_decode_step(
    engine: &ServeEngine,
    slot: &mut ActiveRequest<'_>,
    logits_row: &[f32],
    metrics: &ServeMetrics,
) -> bool {
    if slot.event_tx.is_closed() {
        return false;
    }

    let next_tok = slot.sampler.sample(logits_row, &slot.history);
    let eos_ids = &engine.model.config().eos_token_ids;
    if eos_ids.contains(&next_tok) {
        let tail = slot.decoder.flush_lossy();
        if !tail.is_empty() && slot.event_tx.send(GenEvent::Delta(tail)).is_err() {
            return false;
        }
        observe_slot_tpot(slot, metrics);
        let _ = slot.event_tx.send(GenEvent::Done {
            prompt_tokens: slot.prompt_tokens,
            completion_tokens: slot.completion_tokens,
            finish_reason: "stop",
        });
        return false;
    }

    slot.history.push(next_tok);
    slot.completion_tokens += 1;
    slot.next_tok_input = next_tok;
    metrics.record_generated_tokens(1);

    let piece = slot.decoder.push(next_tok);
    if !piece.is_empty() && slot.event_tx.send(GenEvent::Delta(piece.clone())).is_err() {
        return false;
    }

    if let Some(tracker) = slot.thinking_tracker.as_mut() {
        if tracker.observe_token(&piece) == ThinkingBudgetAction::ForceCloseThink
            && !force_close_think_block(
                engine,
                &mut slot.state,
                &mut slot.decoder,
                &mut slot.history,
                &mut slot.completion_tokens,
                slot.max_tokens,
                &mut slot.next_tok_input,
                &slot.event_tx,
                metrics,
            )
        {
            return false;
        }
    }

    if slot.completion_tokens >= slot.max_tokens || slot.state.seq_len() >= engine.max_seq_len {
        let tail = slot.decoder.flush_lossy();
        if !tail.is_empty() && slot.event_tx.send(GenEvent::Delta(tail)).is_err() {
            return false;
        }
        observe_slot_tpot(slot, metrics);
        let _ = slot.event_tx.send(GenEvent::Done {
            prompt_tokens: slot.prompt_tokens,
            completion_tokens: slot.completion_tokens,
            finish_reason: "length",
        });
        return false;
    }

    true
}

/// Execute ONE decode token step for `slot`. Returns `true` if `slot` remains active,
/// or `false` if finished / errored / client disconnected (caller must sync & remove).
fn step_active_request(
    engine: &ServeEngine,
    slot: &mut ActiveRequest<'_>,
    metrics: &ServeMetrics,
) -> bool {
    if slot.event_tx.is_closed() {
        return false;
    }

    let logits_dev = match engine.model.decode_step(
        engine.backend.as_ref(),
        slot.next_tok_input,
        &mut slot.state,
    ) {
        Ok(l) => l,
        Err(e) => {
            let _ = slot.event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
                message: e.to_string(),
            });
            return false;
        }
    };

    // Immediately download & sample before any other active slot runs (safe for `StaticDecodeHeadGraph`).
    let logits_f32 = match engine
        .backend
        .download(&logits_dev)
        .and_then(|h| h.to_f32_vec())
    {
        Ok(v) => v,
        Err(e) => {
            let _ = slot.event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
                message: e.to_string(),
            });
            return false;
        }
    };

    finish_decode_step(engine, slot, &logits_f32, metrics)
}

// ---- OpenAI Request / Response, Multimodal Content & Tool Calling Schemas ----

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

/// Parsed OpenAI `tool_choice` directive (`none` / `auto` / `required` / named function).
#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolChoiceMode {
    Auto,
    None,
    Required,
    Named(String),
}

fn parse_tool_choice(val: Option<&Value>) -> ToolChoiceMode {
    let Some(v) = val else {
        return ToolChoiceMode::Auto;
    };
    match v {
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "none" => ToolChoiceMode::None,
            "required" => ToolChoiceMode::Required,
            _ => ToolChoiceMode::Auto,
        },
        Value::Object(map) => {
            if let Some(fname) = map
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                ToolChoiceMode::Named(fname.to_string())
            } else {
                ToolChoiceMode::Auto
            }
        }
        _ => ToolChoiceMode::Auto,
    }
}

/// Parse Qwen4 native XML `<function=NAME><parameter=KEY>VAL</parameter></function>` blocks
/// inside `<tool_call>...</tool_call>` into OpenAI-compliant [`ToolCall`] entries.
fn parse_qwen4_xml_tool_calls(inner: &str, start_id: usize) -> Vec<ToolCall> {
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const PARAM_OPEN: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";

    let mut parsed = Vec::new();
    let mut cur = 0usize;

    while let Some(rel_fn) = inner[cur..].find(FN_OPEN) {
        let name_start = cur + rel_fn + FN_OPEN.len();
        let Some(rel_gt) = inner[name_start..].find('>') else {
            break;
        };
        let fn_name = inner[name_start..name_start + rel_gt].trim();
        let body_start = name_start + rel_gt + 1;
        let (body_end, next_cur) = if let Some(rel_end) = inner[body_start..].find(FN_CLOSE) {
            (body_start + rel_end, body_start + rel_end + FN_CLOSE.len())
        } else {
            (inner.len(), inner.len())
        };
        let body = &inner[body_start..body_end];

        if !fn_name.is_empty() {
            let mut args_map = serde_json::Map::new();
            let mut pcur = 0usize;
            while let Some(rel_p) = body[pcur..].find(PARAM_OPEN) {
                let pname_start = pcur + rel_p + PARAM_OPEN.len();
                let Some(rel_pgt) = body[pname_start..].find('>') else {
                    break;
                };
                let pname = body[pname_start..pname_start + rel_pgt].trim();
                let pval_start = pname_start + rel_pgt + 1;
                let Some(rel_pend) = body[pval_start..].find(PARAM_CLOSE) else {
                    break;
                };
                let mut raw_val = &body[pval_start..pval_start + rel_pend];
                // Strip one optional leading & trailing newline matching official Qwen4 template.
                raw_val = raw_val
                    .strip_prefix("\r\n")
                    .or_else(|| raw_val.strip_prefix('\n'))
                    .unwrap_or(raw_val);
                raw_val = raw_val
                    .strip_suffix("\r\n")
                    .or_else(|| raw_val.strip_suffix('\n'))
                    .unwrap_or(raw_val);

                if !pname.is_empty() {
                    let trimmed = raw_val.trim();
                    let val = if trimmed.is_empty() {
                        Value::String(String::new())
                    } else {
                        serde_json::from_str::<Value>(trimmed)
                            .unwrap_or_else(|_| Value::String(raw_val.to_string()))
                    };
                    args_map.insert(pname.to_string(), val);
                }
                pcur = pval_start + rel_pend + PARAM_CLOSE.len();
            }

            let arguments =
                serde_json::to_string(&Value::Object(args_map)).unwrap_or_else(|_| "{}".into());
            parsed.push(ToolCall {
                id: format!("call_velta_{}", start_id + parsed.len()),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: fn_name.to_string(),
                    arguments,
                },
            });
        }
        cur = next_cur;
    }

    parsed
}

/// Parse Qwen `<tool_call>...</tool_call>` blocks (both JSON `{"name": ..., "arguments": ...}`
/// and Qwen4 native XML `<function=NAME><parameter=KEY>VAL</parameter></function>`) into
/// OpenAI-compliant `tool_calls`.
pub fn parse_tool_calls(text: &str) -> (Option<String>, Vec<ToolCall>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    let mut calls = Vec::new();
    let mut outside = String::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = text[cursor..].find(OPEN) {
        let start = cursor + rel_start;
        let inner_start = start + OPEN.len();
        let Some(rel_end) = text[inner_start..].find(CLOSE) else {
            break;
        };
        let inner_end = inner_start + rel_end;
        let inner = text[inner_start..inner_end].trim();

        if let Ok(val) = serde_json::from_str::<Value>(inner) {
            if let Some(name) = val.get("name").and_then(|v| v.as_str()) {
                let arguments = match val.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
                    None => "{}".into(),
                };
                outside.push_str(&text[cursor..start]);
                calls.push(ToolCall {
                    id: format!("call_velta_{}", calls.len()),
                    kind: "function".to_string(),
                    function: ToolCallFunction {
                        name: name.to_string(),
                        arguments,
                    },
                });
                cursor = inner_end + CLOSE.len();
                continue;
            }
        }

        let xml_calls = parse_qwen4_xml_tool_calls(inner, calls.len());
        if !xml_calls.is_empty() {
            outside.push_str(&text[cursor..start]);
            calls.extend(xml_calls);
            cursor = inner_end + CLOSE.len();
            continue;
        }

        outside.push_str(&text[cursor..inner_end + CLOSE.len()]);
        cursor = inner_end + CLOSE.len();
    }

    if calls.is_empty() {
        // Fallback: some models occasionally emit a bare JSON array `[{"name":..., "arguments":...}]`
        // or single JSON object `{"name":..., "arguments":...}` without `<tool_call>` tags.
        let trimmed = text.trim();
        if (trimmed.starts_with('[') && trimmed.ends_with(']'))
            || (trimmed.starts_with('{') && trimmed.ends_with('}'))
        {
            if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                let items: Vec<&Value> = match &val {
                    Value::Array(arr) => arr.iter().collect(),
                    Value::Object(_) => vec![&val],
                    _ => Vec::new(),
                };
                for item in items {
                    if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => {
                                serde_json::to_string(other).unwrap_or_else(|_| "{}".into())
                            }
                            None => "{}".into(),
                        };
                        calls.push(ToolCall {
                            id: format!("call_velta_{}", calls.len()),
                            kind: "function".to_string(),
                            function: ToolCallFunction {
                                name: name.to_string(),
                                arguments,
                            },
                        });
                    }
                }
                if !calls.is_empty() {
                    return (None, calls);
                }
            }
        }
        return (Some(text.to_string()), Vec::new());
    }
    outside.push_str(&text[cursor..]);
    let trimmed = outside.trim();
    let content = if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    };
    (content, calls)
}

/// Prefix-matching streaming filter for Qwen `<tool_call>...</tool_call>` blocks.
#[derive(Debug, Default)]
pub struct ToolStreamFilter {
    pending: String,
    in_tool_call: bool,
    parsed_calls: Vec<ToolCall>,
}

impl ToolStreamFilter {
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";

    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, piece: &str) -> Vec<String> {
        self.pending.push_str(piece);
        let mut emitted = Vec::new();

        loop {
            if self.in_tool_call {
                let Some(close_pos) = self.pending.find(Self::CLOSE) else {
                    break;
                };
                let end = close_pos + Self::CLOSE.len();
                let block = self.pending[..end].to_string();
                self.pending.drain(..end);
                self.in_tool_call = false;

                let (_, mut calls) = parse_tool_calls(&block);
                if calls.is_empty() {
                    emitted.push(block);
                } else {
                    for mut tc in calls.drain(..) {
                        tc.id = format!("call_velta_{}", self.parsed_calls.len());
                        self.parsed_calls.push(tc);
                    }
                }
            } else {
                let Some(lt_pos) = self.pending.find('<') else {
                    if !self.pending.is_empty() {
                        emitted.push(std::mem::take(&mut self.pending));
                    }
                    break;
                };
                if lt_pos > 0 {
                    let prefix = self.pending[..lt_pos].to_string();
                    self.pending.drain(..lt_pos);
                    emitted.push(prefix);
                    continue;
                }
                if self.pending.starts_with(Self::OPEN) {
                    self.in_tool_call = true;
                    continue;
                }
                if Self::OPEN.starts_with(&self.pending) {
                    break;
                }
                if let Some(next_rel) = self.pending[1..].find('<') {
                    let flush_end = 1 + next_rel;
                    let chunk = self.pending[..flush_end].to_string();
                    self.pending.drain(..flush_end);
                    emitted.push(chunk);
                } else {
                    emitted.push(std::mem::take(&mut self.pending));
                    break;
                }
            }
        }
        emitted
    }

    pub fn finish(self) -> (Option<String>, Vec<ToolCall>) {
        let rem = if self.pending.is_empty() {
            None
        } else {
            Some(self.pending)
        };
        (rem, self.parsed_calls)
    }
}

/// OpenAI `image_url` payload inside multimodal `content` part arrays.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum ImageUrlField {
    Object {
        url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    Plain(String),
}

impl ImageUrlField {
    pub fn as_url(&self) -> &str {
        match self {
            ImageUrlField::Object { url, .. } => url.as_str(),
            ImageUrlField::Plain(url) => url.as_str(),
        }
    }
}

/// One typed element of an OpenAI multimodal `messages[i].content` array.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrlField },
}

/// OpenAI `messages[i].content`: either a plain string or an array of multimodal [`ContentPart`]s.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

/// OpenAI `/v1/chat/completions` incoming message supporting both text strings and multimodal parts.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ApiChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
}

/// Flatten incoming OpenAI messages into ChatML [`ChatMessage`]s plus extracted `image_url`s
/// (enforcing [`MAX_IMAGES_PER_REQUEST`] = 8, rejecting empty image URLs, and inserting a unique
/// per-image internal sentinel right at each `image_url` part's position inside its message).
pub fn extract_text_and_images(
    messages: &[ApiChatMessage],
) -> Result<(Vec<ChatMessage>, Vec<String>), String> {
    let mut chat_messages = Vec::with_capacity(messages.len());
    let mut image_urls = Vec::new();

    for msg in messages {
        let text = match &msg.content {
            None => String::new(),
            Some(MessageContent::Text(s)) => {
                if s.contains(IMAGE_SENTINEL_PREFIX) {
                    return Err("message content must not contain reserved image sentinel".into());
                }
                s.clone()
            }
            Some(MessageContent::Parts(parts)) => {
                let mut combined = String::new();
                for part in parts {
                    match part {
                        ContentPart::Text { text } => {
                            if text.contains(IMAGE_SENTINEL_PREFIX) {
                                return Err(
                                    "message content must not contain reserved image sentinel"
                                        .into(),
                                );
                            }
                            if !combined.is_empty() && !text.is_empty() {
                                combined.push('\n');
                            }
                            combined.push_str(text);
                        }
                        ContentPart::ImageUrl { image_url } => {
                            let url = image_url.as_url().trim();
                            if url.is_empty() {
                                return Err("image_url must not be empty".into());
                            }
                            if image_urls.len() >= MAX_IMAGES_PER_REQUEST {
                                return Err(format!(
                                    "too many images in request: maximum {MAX_IMAGES_PER_REQUEST} images allowed"
                                ));
                            }
                            let idx = image_urls.len();
                            image_urls.push(url.to_string());
                            if !combined.is_empty() {
                                combined.push('\n');
                            }
                            combined.push_str(&image_sentinel(idx));
                        }
                    }
                }
                combined
            }
        };
        chat_messages.push(ChatMessage {
            role: msg.role.clone(),
            content: text,
            tool_calls: msg.tool_calls.clone(),
        });
    }

    Ok((chat_messages, image_urls))
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ApiChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
}

#[derive(Debug, Serialize)]
struct AssistantResponseMessage {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: UsageStats,
}

#[derive(Debug, Serialize)]
struct ChatChoice {
    index: usize,
    message: AssistantResponseMessage,
    finish_reason: String,
}

#[derive(Debug, Serialize)]
struct UsageStats {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<UsageStats>,
}

#[derive(Debug, Serialize)]
struct ChunkChoice {
    index: usize,
    delta: ChunkDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct StreamToolCallDelta {
    index: usize,
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolCallFunction,
}

#[derive(Debug, Serialize)]
struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<StreamToolCallDelta>>,
}

/// Parsed HTTP/1.1 request.
#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

/// HTTP-level parse error carrying explicit status line (`400 Bad Request` / `501 Not Implemented`).
#[derive(Debug)]
pub struct HttpParseError {
    pub status: &'static str,
    pub message: String,
}

/// Format an SSE `data: <json>\n\n` frame.
pub fn format_sse_data(json_payload: &str) -> String {
    format!("data: {json_payload}\n\n")
}

/// Format a standard HTTP/1.1 JSON response with explicit `Connection: close`.
pub fn format_http_json(status_line: &str, json_body: &str) -> Vec<u8> {
    format_http_text(status_line, "application/json", json_body)
}

/// Format a standard HTTP/1.1 response with an explicit `Content-Type` and `Connection: close`.
pub fn format_http_text(status_line: &str, content_type: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// Parse an HTTP/1.1 request with 30s timeout, `Expect: 100-continue` handling,
/// `Transfer-Encoding: chunked` rejection (`501`), and strict `Content-Length` validation (`400`).
pub async fn read_http_request(
    stream: &mut TcpStream,
) -> Result<Option<HttpRequest>, HttpParseError> {
    match tokio::time::timeout(REQUEST_READ_TIMEOUT, read_http_request_inner(stream)).await {
        Ok(res) => res,
        Err(_) => Err(HttpParseError {
            status: "408 Request Timeout",
            message: "HTTP request read timed out".into(),
        }),
    }
}

async fn read_http_request_inner(
    stream: &mut TcpStream,
) -> Result<Option<HttpRequest>, HttpParseError> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return Err(HttpParseError {
                status: "400 Bad Request",
                message: "HTTP header exceeds 64 KiB".into(),
            });
        }
        let n = stream.read(&mut tmp).await.map_err(|e| HttpParseError {
            status: "400 Bad Request",
            message: format!("socket read error: {e}"),
        })?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(HttpParseError {
                status: "400 Bad Request",
                message: "truncated HTTP headers".into(),
            });
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let header_str = std::str::from_utf8(&buf[..header_end]).map_err(|e| HttpParseError {
        status: "400 Bad Request",
        message: format!("invalid UTF-8 HTTP headers: {e}"),
    })?;
    let mut lines = header_str.split("\r\n");
    let req_line = lines.next().ok_or_else(|| HttpParseError {
        status: "400 Bad Request",
        message: "empty HTTP request line".into(),
    })?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/");
    if method.is_empty() {
        return Err(HttpParseError {
            status: "400 Bad Request",
            message: "malformed HTTP request line".into(),
        });
    }
    let path = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_length: Option<usize> = None;
    let mut expect_continue = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                return Err(HttpParseError {
                    status: "501 Not Implemented",
                    message: "Transfer-Encoding: chunked is not supported".into(),
                });
            }
            if key.eq_ignore_ascii_case("content-length") {
                let parsed = val.parse::<usize>().map_err(|_| HttpParseError {
                    status: "400 Bad Request",
                    message: format!("invalid Content-Length header: '{val}'"),
                })?;
                if parsed > 16 * 1024 * 1024 {
                    return Err(HttpParseError {
                        status: "400 Bad Request",
                        message: "HTTP body exceeds 16 MiB".into(),
                    });
                }
                content_length = Some(parsed);
            }
            if key.eq_ignore_ascii_case("expect") && val.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
        }
    }

    let expected_len = content_length.unwrap_or(0);
    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();

    if expect_continue && body.len() < expected_len {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await;
        let _ = stream.flush().await;
    }

    while body.len() < expected_len {
        let n = stream.read(&mut tmp).await.map_err(|e| HttpParseError {
            status: "400 Bad Request",
            message: format!("socket read error while reading body: {e}"),
        })?;
        if n == 0 {
            return Err(HttpParseError {
                status: "400 Bad Request",
                message: format!(
                    "truncated HTTP body: expected {expected_len} bytes, received {}",
                    body.len()
                ),
            });
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(expected_len);

    Ok(Some(HttpRequest { method, path, body }))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Start the OpenAI-compatible HTTP/1.1 + SSE server with graceful `SIGTERM`/`Ctrl-C` shutdown.
pub async fn run_http_server(host: &str, port: u16, handle: ServeHandle) -> InferResult<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).await?;
    eprintln!(
        "velta serve listening on http://{addr} (max_concurrency={})",
        handle.max_concurrency
    );
    serve_listener_with_shutdown(listener, handle, shutdown_signal()).await
}

/// Serve connections from an already-bound `TcpListener` indefinitely (used directly by tests).
pub async fn serve_listener(listener: TcpListener, handle: ServeHandle) -> InferResult<()> {
    serve_listener_with_shutdown(listener, handle, std::future::pending()).await
}

/// Serve connections from `listener` until `shutdown` resolves, then stop accepting new
/// connections, drain all in-flight requests cleanly, and join the NPU worker thread.
pub async fn serve_listener_with_shutdown<F>(
    listener: TcpListener,
    handle: ServeHandle,
    shutdown: F,
) -> InferResult<()>
where
    F: Future<Output = ()>,
{
    let mut connections = tokio::task::JoinSet::new();
    tokio::pin!(shutdown);

    loop {
        while connections.try_join_next().is_some() {}

        tokio::select! {
            _ = &mut shutdown => {
                break;
            }
            accept_res = listener.accept() => {
                let (stream, _peer) = accept_res?;
                let h = handle.clone();
                connections.spawn(async move {
                    let _ = handle_connection(stream, h).await;
                });
            }
        }
    }

    let worker_join = handle.take_worker_join();
    drop(handle);
    while connections.join_next().await.is_some() {}
    if let Some(join_handle) = worker_join {
        let _ = tokio::task::spawn_blocking(move || {
            let _ = join_handle.join();
        })
        .await;
    }
    Ok(())
}

pub async fn handle_connection(mut stream: TcpStream, handle: ServeHandle) -> InferResult<()> {
    let req = match read_http_request(&mut stream).await {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => {
            let err_json = serde_json::json!({ "error": { "message": e.message } }).to_string();
            let _ = stream
                .write_all(&format_http_json(e.status, &err_json))
                .await;
            let _ = stream.shutdown().await;
            return Ok(());
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let body = serde_json::json!({
                "status": "ok",
                "model": handle.model_name,
                "device": handle.device_name,
                "max_concurrency": handle.max_concurrency,
            })
            .to_string();
            stream
                .write_all(&format_http_json("200 OK", &body))
                .await?;
        }
        ("GET", "/metrics") => {
            let (used, total) = handle.sample_hbm_bytes();
            let body = handle.metrics.render_prometheus(used, total);
            stream
                .write_all(&format_http_text(
                    "200 OK",
                    "text/plain; version=0.0.4; charset=utf-8",
                    &body,
                ))
                .await?;
        }
        ("GET", "/v1/models") => {
            let body = serde_json::json!({
                "object": "list",
                "data": [{
                    "id": handle.model_name,
                    "object": "model",
                    "created": unix_timestamp(),
                    "owned_by": "velta",
                }]
            })
            .to_string();
            stream
                .write_all(&format_http_json("200 OK", &body))
                .await?;
        }
        ("POST", "/v1/chat/completions") => {
            let parsed: ChatCompletionRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(e) => {
                    handle.metrics.record_request_start();
                    handle.metrics.record_request_finish_error();
                    let body = serde_json::json!({
                        "error": { "message": format!("invalid request JSON: {e}") }
                    })
                    .to_string();
                    stream
                        .write_all(&format_http_json("400 Bad Request", &body))
                        .await?;
                    let _ = stream.shutdown().await;
                    return Ok(());
                }
            };
            handle_chat_completions(&mut stream, handle, parsed).await?;
        }
        _ => {
            let body = serde_json::json!({
                "error": { "message": format!("route not found: {} {}", req.method, req.path) }
            })
            .to_string();
            stream
                .write_all(&format_http_json("404 Not Found", &body))
                .await?;
        }
    }
    let _ = stream.shutdown().await;
    Ok(())
}

async fn handle_chat_completions(
    stream: &mut TcpStream,
    handle: ServeHandle,
    req: ChatCompletionRequest,
) -> InferResult<()> {
    let mut req_metric = RequestMetricGuard::new(Arc::clone(&handle.metrics));

    if req.messages.is_empty() {
        req_metric.mark_error();
        let body =
            serde_json::json!({ "error": { "message": "messages list must not be empty" } })
                .to_string();
        stream
            .write_all(&format_http_json("400 Bad Request", &body))
            .await?;
        return Ok(());
    }

    let reasoning_effort = match req.reasoning_effort.as_deref() {
        Some(raw) => match ReasoningEffort::parse(raw) {
            Ok(eff) => Some(eff),
            Err(msg) => {
                req_metric.mark_error();
                let body = serde_json::json!({ "error": { "message": msg } }).to_string();
                stream
                    .write_all(&format_http_json("400 Bad Request", &body))
                    .await?;
                return Ok(());
            }
        },
        None => None,
    };

    let (chat_messages, image_urls) = match extract_text_and_images(&req.messages) {
        Ok(parsed) => parsed,
        Err(msg) => {
            req_metric.mark_error();
            let body = serde_json::json!({ "error": { "message": msg } }).to_string();
            stream
                .write_all(&format_http_json("400 Bad Request", &body))
                .await?;
            return Ok(());
        }
    };

    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let model_id = req.model.clone().unwrap_or_else(|| handle.model_name.clone());
    let created = unix_timestamp();
    let req_id = format!("chatcmpl-velta-{created}");

    let (event_tx, mut event_rx) = mpsc::unbounded_channel();
    if handle
        .job_tx
        .send(WorkerJob {
            req,
            reasoning_effort,
            chat_messages,
            image_urls,
            enqueued_at: Instant::now(),
            event_tx,
        })
        .await
        .is_err()
    {
        req_metric.mark_error();
        let body =
            serde_json::json!({ "error": { "message": "inference worker unavailable" } })
                .to_string();
        stream
            .write_all(&format_http_json("500 Internal Server Error", &body))
            .await?;
        return Ok(());
    }

    if is_stream {
        let first_event = match event_rx.recv().await {
            Some(GenEvent::Error { status, message }) => {
                req_metric.mark_error();
                let body = serde_json::json!({ "error": { "message": message } }).to_string();
                stream
                    .write_all(&format_http_json(status, &body))
                    .await?;
                return Ok(());
            }
            Some(ev) => ev,
            None => {
                req_metric.mark_error();
                let body =
                    serde_json::json!({ "error": { "message": "worker closed unexpectedly" } })
                        .to_string();
                stream
                    .write_all(&format_http_json("500 Internal Server Error", &body))
                    .await?;
                return Ok(());
            }
        };

        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(header.as_bytes()).await.is_err() {
            return Ok(());
        }
        let role_chunk = ChatCompletionChunk {
            id: req_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_id.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant"),
                    content: None,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if stream
            .write_all(format_sse_data(&serde_json::to_string(&role_chunk)?).as_bytes())
            .await
            .is_err()
        {
            return Ok(());
        }
        let _ = stream.flush().await;

        let mut tool_filter = if has_tools {
            Some(ToolStreamFilter::new())
        } else {
            None
        };
        let mut saw_terminal = false;
        let mut next_ev = Some(first_event);
        while let Some(ev) = next_ev {
            match ev {
                GenEvent::Delta(piece) => {
                    let to_emit: Vec<String> = match tool_filter.as_mut() {
                        Some(f) => f.push(&piece),
                        None => vec![piece],
                    };
                    for text in to_emit {
                        let chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model_id.clone(),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta: ChunkDelta {
                                    role: None,
                                    content: Some(text),
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let frame = format_sse_data(&serde_json::to_string(&chunk)?);
                        if stream.write_all(frame.as_bytes()).await.is_err()
                            || stream.flush().await.is_err()
                        {
                            // Dropping `req_metric` records cancellation; dropping `event_rx` cancels worker!
                            return Ok(());
                        }
                    }
                }
                GenEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    mut finish_reason,
                } => {
                    saw_terminal = true;
                    if let Some(filter) = tool_filter.take() {
                        let (rem_content, calls) = filter.finish();
                        if let Some(text) = rem_content {
                            let c = ChatCompletionChunk {
                                id: req_id.clone(),
                                object: "chat.completion.chunk",
                                created,
                                model: model_id.clone(),
                                choices: vec![ChunkChoice {
                                    index: 0,
                                    delta: ChunkDelta {
                                        role: None,
                                        content: Some(text),
                                        tool_calls: None,
                                    },
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            let _ = stream
                                .write_all(format_sse_data(&serde_json::to_string(&c)?).as_bytes())
                                .await;
                        }
                        if !calls.is_empty() {
                            finish_reason = "tool_calls";
                            let tc_deltas: Vec<StreamToolCallDelta> = calls
                                .into_iter()
                                .enumerate()
                                .map(|(index, tc)| StreamToolCallDelta {
                                    index,
                                    id: tc.id,
                                    kind: "function",
                                    function: tc.function,
                                })
                                .collect();
                            let c = ChatCompletionChunk {
                                id: req_id.clone(),
                                object: "chat.completion.chunk",
                                created,
                                model: model_id.clone(),
                                choices: vec![ChunkChoice {
                                    index: 0,
                                    delta: ChunkDelta {
                                        role: None,
                                        content: None,
                                        tool_calls: Some(tc_deltas),
                                    },
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            let _ = stream
                                .write_all(format_sse_data(&serde_json::to_string(&c)?).as_bytes())
                                .await;
                        }
                    }

                    let done_chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_id.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content: None,
                                tool_calls: None,
                            },
                            finish_reason: Some(finish_reason.to_string()),
                        }],
                        usage: None,
                    };
                    if stream
                        .write_all(format_sse_data(&serde_json::to_string(&done_chunk)?).as_bytes())
                        .await
                        .is_err()
                    {
                        return Ok(());
                    }

                    if include_usage {
                        let usage_chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model_id.clone(),
                            choices: Vec::new(),
                            usage: Some(UsageStats {
                                prompt_tokens,
                                completion_tokens,
                                total_tokens: prompt_tokens + completion_tokens,
                            }),
                        };
                        if stream
                            .write_all(
                                format_sse_data(&serde_json::to_string(&usage_chunk)?).as_bytes(),
                            )
                            .await
                            .is_err()
                        {
                            return Ok(());
                        }
                    }

                    if stream.write_all(b"data: [DONE]\n\n").await.is_ok()
                        && stream.flush().await.is_ok()
                    {
                        req_metric.mark_ok();
                    }
                    break;
                }
                GenEvent::Error { message, .. } => {
                    saw_terminal = true;
                    req_metric.mark_error();
                    let err_frame = format_sse_data(
                        &serde_json::json!({ "error": { "message": message } }).to_string(),
                    );
                    let _ = stream.write_all(err_frame.as_bytes()).await;
                    let _ = stream.write_all(b"data: [DONE]\n\n").await;
                    let _ = stream.flush().await;
                    break;
                }
            }
            next_ev = event_rx.recv().await;
        }
        if !saw_terminal {
            req_metric.mark_error();
            let err_frame = format_sse_data(
                &serde_json::json!({
                    "error": { "message": "inference worker terminated before completing stream" }
                })
                .to_string(),
            );
            let _ = stream.write_all(err_frame.as_bytes()).await;
            let _ = stream.write_all(b"data: [DONE]\n\n").await;
            let _ = stream.flush().await;
        }
    } else {
        let mut full_text = String::new();
        let mut usage = UsageStats {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
        };
        let mut finish_reason = "length";
        let mut saw_done = false;

        while let Some(ev) = event_rx.recv().await {
            match ev {
                GenEvent::Delta(piece) => full_text.push_str(&piece),
                GenEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    finish_reason: fr,
                } => {
                    usage = UsageStats {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                    };
                    finish_reason = fr;
                    saw_done = true;
                    break;
                }
                GenEvent::Error { status, message } => {
                    req_metric.mark_error();
                    let body = serde_json::json!({ "error": { "message": message } }).to_string();
                    stream
                        .write_all(&format_http_json(status, &body))
                        .await?;
                    return Ok(());
                }
            }
        }

        if !saw_done {
            req_metric.mark_error();
            let body = serde_json::json!({
                "error": { "message": "inference worker terminated before completing response" }
            })
            .to_string();
            stream
                .write_all(&format_http_json("500 Internal Server Error", &body))
                .await?;
            return Ok(());
        }

        let (content, tool_calls) = if has_tools || full_text.contains("<tool_call>") {
            let (c, calls) = parse_tool_calls(&full_text);
            if !calls.is_empty() {
                finish_reason = "tool_calls";
                (c, Some(calls))
            } else {
                (Some(full_text), None)
            }
        } else {
            (Some(full_text), None)
        };

        let resp = ChatCompletionResponse {
            id: req_id,
            object: "chat.completion",
            created,
            model: model_id,
            choices: vec![ChatChoice {
                index: 0,
                message: AssistantResponseMessage {
                    role: "assistant",
                    content,
                    tool_calls,
                },
                finish_reason: finish_reason.to_string(),
            }],
            usage,
        };
        let body = serde_json::to_string(&resp)?;
        if stream
            .write_all(&format_http_json("200 OK", &body))
            .await
            .is_ok()
        {
            req_metric.mark_ok();
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archs::config::ModelConfig;
    use crate::archs::unified::{UnifiedLayer, UnifiedModel};
    use crate::archs::LoadOptions;
    use crate::core::backend::LinearWeight;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{DType, HostTensor};
    use crate::primitives::{ChannelMixer, GqaAttention, RmsNorm, SwiGluMlp, TokenMixer};

    fn tiny_tokenizer() -> BpeTokenizer {
        let mut vocab = serde_json::Map::new();
        for b in 32u8..=126u8 {
            let s = (b as char).to_string();
            vocab.insert(s, serde_json::json!(b as u32));
        }
        vocab.insert("\u{010A}".into(), serde_json::json!(127));
        vocab.insert("\u{0120}".into(), serde_json::json!(128));
        vocab.insert("\u{00E4}".into(), serde_json::json!(135));
        let tok_json = serde_json::json!({
            "added_tokens": [
                { "id": 129, "content": "<|im_start|>", "special": true },
                { "id": 130, "content": "<|im_end|>", "special": true },
                { "id": 131, "content": "<|endoftext|>", "special": true },
                { "id": 132, "content": "<think>", "special": false },
                { "id": 133, "content": "</think>", "special": false }
            ],
            "model": {
                "vocab": vocab,
                "merges": []
            }
        });
        BpeTokenizer::from_json_str(&tok_json.to_string()).unwrap()
    }

    fn tiny_serve_engine(max_seq_len: usize) -> ServeEngine {
        let backend: Arc<dyn OpBackend> = Arc::new(CpuMockBackend::new(DType::F32));
        let vocab_size = 140usize;
        let hidden = 16usize;
        let intermediate = 32usize;
        let num_heads = 2usize;
        let num_kv_heads = 2usize;
        let head_dim = 8usize;

        let cfg_json = serde_json::json!({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_hidden_layers": 1,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": max_seq_len,
            "tie_word_embeddings": true,
            "eos_token_id": [130, 131]
        });
        let cfg = ModelConfig::from_json_str(&cfg_json.to_string()).unwrap();

        let mk_vals = |n: usize, seed: u64| -> Vec<f32> {
            let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
            (0..n)
                .map(|_| {
                    s ^= s >> 12;
                    s ^= s << 25;
                    s ^= s >> 27;
                    let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
                        / ((1u64 << 53) as f64);
                    ((u as f32) * 2.0 - 1.0) * 0.1
                })
                .collect()
        };
        let mk_lin = |in_f: usize, out_f: usize, seed: u64| {
            let w = backend
                .upload_weight(
                    &HostTensor::from_f32(vec![in_f, out_f], &mk_vals(in_f * out_f, seed), DType::F32)
                        .unwrap(),
                )
                .unwrap();
            LinearWeight::dense(w, in_f, out_f, None)
        };
        let mk_norm = || {
            RmsNorm::from_host(
                backend.as_ref(),
                &HostTensor::from_f32(vec![hidden], &vec![1.0; hidden], DType::F32).unwrap(),
                1e-6,
                false,
            )
            .unwrap()
        };

        let embed_w = backend
            .upload_weight(
                &HostTensor::from_f32(
                    vec![vocab_size, hidden],
                    &mk_vals(vocab_size * hidden, 1),
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let lm_head = mk_lin(hidden, vocab_size, 2);

        let layer = UnifiedLayer {
            input_layernorm: Some(mk_norm()),
            attn_hc: None,
            token_mixer: TokenMixer::Gqa(Box::new(GqaAttention {
                q_proj: mk_lin(hidden, num_heads * head_dim, 3),
                k_proj: mk_lin(hidden, num_kv_heads * head_dim, 4),
                v_proj: mk_lin(hidden, num_kv_heads * head_dim, 5),
                o_proj: mk_lin(num_heads * head_dim, hidden, 6),
                q_norm: None,
                k_norm: None,
                num_heads,
                num_kv_heads,
                head_dim,
                attn_output_gate: false,
                scale: 1.0 / (head_dim as f64).sqrt(),
            })),
            external_lookup: None,
            qwen4_ple: None,
            post_attention_layernorm: Some(mk_norm()),
            mlp_hc: None,
            channel_mixer: ChannelMixer::Dense(Box::new(SwiGluMlp::new(
                mk_lin(hidden, intermediate, 7),
                mk_lin(hidden, intermediate, 8),
                mk_lin(intermediate, hidden, 9),
            ))),
            decode_pre_graph: None,
            decode_mlp_graph: None,
        };

        let opts = LoadOptions {
            paged_kv: true,
            kv_block_size: 4,
            prefill_chunk_size: 0,
            ..Default::default()
        };
        let unified = UnifiedModel::assemble(
            cfg,
            embed_w,
            vec![layer],
            mk_norm(),
            lm_head,
            None,
            None,
            backend.as_ref(),
            max_seq_len,
            &opts,
        )
        .unwrap();

        ServeEngine {
            model_name: "tiny-test-model".into(),
            backend,
            model: LoadedModel::Unified(Box::new(unified)),
            tokenizer: tiny_tokenizer(),
            max_seq_len,
        }
    }

    async fn send_raw_http(addr: std::net::SocketAddr, raw_req: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(raw_req.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn http_and_sse_formatting() {
        let resp = String::from_utf8(format_http_json("200 OK", r#"{"status":"ok"}"#)).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp.contains("Content-Length: 15\r\n"));
        assert!(resp.contains("Connection: close\r\n"));
        assert!(resp.ends_with(r#"{"status":"ok"}"#));

        let sse = format_sse_data(r#"{"id":"1"}"#);
        assert_eq!(sse, "data: {\"id\":\"1\"}\n\n");
    }

    #[test]
    fn openai_tool_call_parsing_and_chatml_injection() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Weather in Shenzhen?".into(),
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_velta_0",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Shenzhen\"}"
                    }
                })]),
            },
            ChatMessage {
                role: "tool".into(),
                content: "{\"temp_c\": 26}".into(),
                tool_calls: None,
            },
        ];
        let prompt = format_chatml_with_tools(&msgs, Some(&tools), true);
        assert!(prompt.contains("<tools>"));
        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains("<tool_call>\n{\"arguments\":{\"city\":\"Shenzhen\"},\"name\":\"get_weather\"}\n</tool_call>"));
        assert!(prompt.contains("<tool_response>\n{\"temp_c\": 26}\n</tool_response>"));

        let raw1 = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Shenzhen\"}}\n</tool_call>";
        let (c1, tc1) = parse_tool_calls(raw1);
        assert!(c1.is_none());
        assert_eq!(tc1.len(), 1);
        assert_eq!(tc1[0].id, "call_velta_0");
        assert_eq!(tc1[0].kind, "function");
        assert_eq!(tc1[0].function.name, "get_weather");
        assert_eq!(tc1[0].function.arguments, r#"{"city":"Shenzhen"}"#);

        let raw2 = "Checking both cities.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Beijing\"}}</tool_call>\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>";
        let (c2, tc2) = parse_tool_calls(raw2);
        assert_eq!(c2.as_deref(), Some("Checking both cities."));
        assert_eq!(tc2.len(), 2);
        assert_eq!(tc2[1].id, "call_velta_1");

        // Qwen4 native XML `<function=...><parameter=...>...</parameter></function>` format
        let raw_xml = "<tool_call>\n<function=calculate_triangle_area>\n<parameter=base>\n10\n</parameter>\n<parameter=height>\n5.5\n</parameter>\n<parameter=unit>\ncm\n</parameter>\n<parameter=tags>\n[\"geo\", \"math\"]\n</parameter>\n</function>\n</tool_call>";
        let (cx, tcx) = parse_tool_calls(raw_xml);
        assert!(cx.is_none());
        assert_eq!(tcx.len(), 1);
        assert_eq!(tcx[0].function.name, "calculate_triangle_area");
        let parsed_args: Value = serde_json::from_str(&tcx[0].function.arguments).unwrap();
        assert_eq!(parsed_args["base"], serde_json::json!(10));
        assert_eq!(parsed_args["height"], serde_json::json!(5.5));
        assert_eq!(parsed_args["unit"], serde_json::json!("cm"));
        assert_eq!(parsed_args["tags"], serde_json::json!(["geo", "math"]));

        let mut sf = ToolStreamFilter::new();
        let mut streamed_out = String::new();
        for ch in raw_xml.as_bytes().chunks(7) {
            for piece in sf.push(std::str::from_utf8(ch).unwrap()) {
                streamed_out.push_str(&piece);
            }
        }
        let (rem, scalls) = sf.finish();
        assert!(streamed_out.is_empty());
        assert!(rem.is_none());
        assert_eq!(scalls.len(), 1);
        assert_eq!(scalls[0].function.name, "calculate_triangle_area");

        // Bare JSON array fallback & OpenAI `tool_choice` parsing
        let raw_bare = r#"[{"name": "calculate_final_temperature", "arguments": {"mass1": 20, "mass2": 15}}]"#;
        let (cb, tcb) = parse_tool_calls(raw_bare);
        assert!(cb.is_none());
        assert_eq!(tcb.len(), 1);
        assert_eq!(tcb[0].function.name, "calculate_final_temperature");
        assert_eq!(parse_tool_choice(Some(&serde_json::json!("none"))), ToolChoiceMode::None);
        assert_eq!(parse_tool_choice(Some(&serde_json::json!("required"))), ToolChoiceMode::Required);
        assert_eq!(
            parse_tool_choice(Some(&serde_json::json!({"type": "function", "function": {"name": "get_weather"}}))),
            ToolChoiceMode::Named("get_weather".into())
        );
        assert_eq!(tc2[1].function.arguments, r#"{"city":"Tokyo"}"#);

        let (c3, tc3) = parse_tool_calls("It is sunny today.");
        assert_eq!(c3.as_deref(), Some("It is sunny today."));
        assert!(tc3.is_empty());
    }

    #[test]
    fn tool_stream_filter_does_not_latch_on_think_tags_or_math_lt() {
        let mut f = ToolStreamFilter::new();
        assert!(f.push("<").is_empty());
        let e1 = f.push("think>");
        assert_eq!(e1, vec!["<think>"]);
        assert_eq!(f.push("hello"), vec!["hello"]);
        assert_eq!(f.push("</think>"), vec!["</think>"]);
        assert_eq!(f.push(" world"), vec![" world"]);
        assert_eq!(f.push(" x < 5"), vec![" x ", "< 5"]);
        let (rem, calls) = f.finish();
        assert!(rem.is_none());
        assert!(calls.is_empty());

        let mut f2 = ToolStreamFilter::new();
        let mut streamed = String::new();
        for tok in [
            "<think>",
            "plan",
            "</think>",
            " ",
            "<tool",
            "_call>",
            "{\"name\":\"calc\",",
            "\"arguments\":{\"x\":1}}",
            "</tool",
            "_call>",
            " ok",
        ] {
            for piece in f2.push(tok) {
                streamed.push_str(&piece);
            }
        }
        let (rem2, calls2) = f2.finish();
        assert!(rem2.is_none());
        assert_eq!(streamed, "<think>plan</think>  ok");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].id, "call_velta_0");
        assert_eq!(calls2[0].function.name, "calc");
        assert_eq!(calls2[0].function.arguments, r#"{"x":1}"#);
    }

    #[test]
    fn reasoning_effort_validation_prompt_and_thinking_budget() {
        assert_eq!(ReasoningEffort::parse("none").unwrap(), ReasoningEffort::None);
        assert_eq!(ReasoningEffort::parse("LOW").unwrap(), ReasoningEffort::Low);
        assert_eq!(ReasoningEffort::parse("medium").unwrap(), ReasoningEffort::Medium);
        assert_eq!(ReasoningEffort::parse("high").unwrap(), ReasoningEffort::High);
        assert!(ReasoningEffort::parse("extreme").is_err());

        assert_eq!(ReasoningEffort::None.thinking_token_budget(), 0);
        assert_eq!(ReasoningEffort::Low.thinking_token_budget(), 256);
        assert_eq!(ReasoningEffort::Medium.thinking_token_budget(), 1024);
        assert_eq!(ReasoningEffort::High.thinking_token_budget(), 4096);

        let mut msgs = vec![ChatMessage {
            role: "user".into(),
            content: "Solve 2+2".into(),
            tool_calls: None,
        }];
        apply_reasoning_effort_to_messages(&mut msgs, Some(ReasoningEffort::None));
        assert_eq!(msgs[0].content, "Solve 2+2 /no_think");

        // Budget enforcement with split `<think>` tag across tokens:
        // opening `<think>` must NOT count against the budget, so budget=3 allows 3 thinking tokens.
        let mut tracker = ThinkingBudgetTracker::with_budget(3);
        assert_eq!(tracker.observe_token("<th"), ThinkingBudgetAction::Continue);
        assert!(!tracker.is_in_think());
        assert_eq!(tracker.think_tokens(), 0);
        assert_eq!(tracker.observe_token("ink>"), ThinkingBudgetAction::Continue);
        assert!(tracker.is_in_think());
        assert_eq!(tracker.think_tokens(), 0);
        assert_eq!(tracker.observe_token("step1"), ThinkingBudgetAction::Continue);
        assert_eq!(tracker.think_tokens(), 1);
        assert_eq!(tracker.observe_token("step2"), ThinkingBudgetAction::Continue);
        assert_eq!(tracker.think_tokens(), 2);
        assert_eq!(
            tracker.observe_token("step3"),
            ThinkingBudgetAction::ForceCloseThink
        );
        assert_eq!(tracker.think_tokens(), 3);
        assert!(tracker.closed_by_budget());
        assert!(!tracker.is_in_think());

        // Single-token `<think>` with budget=1 allows 1 actual thinking token.
        let mut one_tok = ThinkingBudgetTracker::with_budget(1);
        assert_eq!(one_tok.observe_token("<think>"), ThinkingBudgetAction::Continue);
        assert!(one_tok.is_in_think());
        assert_eq!(one_tok.think_tokens(), 0);
        assert_eq!(
            one_tok.observe_token("thought"),
            ThinkingBudgetAction::ForceCloseThink
        );
        assert_eq!(one_tok.think_tokens(), 1);

        // Natural `</think>` close before budget never triggers ForceCloseThink.
        let mut nat = ThinkingBudgetTracker::with_budget(5);
        assert_eq!(nat.observe_token("<think>"), ThinkingBudgetAction::Continue);
        assert_eq!(nat.observe_token("brief"), ThinkingBudgetAction::Continue);
        assert_eq!(nat.observe_token("</think>"), ThinkingBudgetAction::Continue);
        assert!(!nat.is_in_think());
        assert!(!nat.closed_by_budget());

        // `ReasoningEffort::None` (budget=0) forces immediate close if `<think>` ever opens.
        let mut none_t = ThinkingBudgetTracker::from_effort(ReasoningEffort::None);
        assert_eq!(
            none_t.observe_token("<think>"),
            ThinkingBudgetAction::ForceCloseThink
        );
    }

    #[test]
    fn force_close_think_block_respects_max_tokens_flushes_utf8_and_reports_errors() {
        let engine = tiny_serve_engine(64);
        let metrics = ServeMetrics::new();

        // Case 1: Remaining max_tokens == 0 -> must NOT overshoot or advance state.
        let prompt_ids = vec![129u32, 65, 66];
        let mut state = engine
            .model
            .new_state(engine.backend.as_ref(), engine.max_seq_len)
            .unwrap();
        let _ = engine
            .model
            .prefill(engine.backend.as_ref(), &prompt_ids, &mut state)
            .unwrap();
        let mut decoder = engine.tokenizer.stream_decoder(true);
        let mut history = vec![129u32, 65, 66, 132];
        let mut completion_tokens = 1usize;
        let mut next_tok_input = 132u32;
        let (tx, mut rx) = mpsc::unbounded_channel();
        let seq_before = state.seq_len();
        assert!(force_close_think_block(
            &engine,
            &mut state,
            &mut decoder,
            &mut history,
            &mut completion_tokens,
            1, // max_tokens == completion_tokens -> 0 remaining
            &mut next_tok_input,
            &tx,
            &metrics,
        ));
        assert_eq!(completion_tokens, 1);
        assert_eq!(state.seq_len(), seq_before);
        assert!(rx.try_recv().is_err());

        // Case 2: Remaining max_tokens == 1 while `</think>\n` encodes to 2 tokens -> clamped to 1!
        let close_ids = engine.tokenizer.encode("</think>\n").unwrap();
        assert!(close_ids.len() >= 2, "expected `</think>\\n` to span >= 2 tokens");
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        assert!(force_close_think_block(
            &engine,
            &mut state,
            &mut decoder,
            &mut history,
            &mut completion_tokens,
            2, // only 1 token left
            &mut next_tok_input,
            &tx2,
            &metrics,
        ));
        assert_eq!(completion_tokens, 2);
        assert_eq!(state.seq_len(), seq_before + 1);
        assert_eq!(history.len(), state.seq_len() + 1);
        match rx2.try_recv().unwrap() {
            GenEvent::Delta(text) => assert_eq!(text, "</think>"),
            _ => panic!("expected clamped `</think>` Delta"),
        }
        assert!(rx2.try_recv().is_err());

        // Case 3: Pending incomplete UTF-8 byte in `StreamDecoder` must flush BEFORE `</think>\n`.
        assert_eq!(decoder.push(135), ""); // 0xE4 lead byte stays buffered in StreamDecoder
        let (tx_utf8, mut rx_utf8) = mpsc::unbounded_channel();
        assert!(force_close_think_block(
            &engine,
            &mut state,
            &mut decoder,
            &mut history,
            &mut completion_tokens,
            10,
            &mut next_tok_input,
            &tx_utf8,
            &metrics,
        ));
        match rx_utf8.try_recv().unwrap() {
            GenEvent::Delta(flushed) => assert_eq!(flushed, "\u{FFFD}"),
            _ => panic!("expected flushed UTF-8 replacement Delta before `</think>\\n`"),
        }
        match rx_utf8.try_recv().unwrap() {
            GenEvent::Delta(close_txt) => assert_eq!(close_txt, "</think>\n"),
            _ => panic!("expected `</think>\\n` Delta after UTF-8 flush"),
        }
        assert!(rx_utf8.try_recv().is_err());

        // Case 4: `decode_step` failure emits explicit `GenEvent::Error` (500) and NO Delta.
        let (tx3, mut rx3) = mpsc::unbounded_channel();
        let mut bad_next_tok = 999_999u32; // out-of-vocab -> decode_step returns Err
        assert!(!force_close_think_block(
            &engine,
            &mut state,
            &mut decoder,
            &mut history,
            &mut completion_tokens,
            10,
            &mut bad_next_tok,
            &tx3,
            &metrics,
        ));
        match rx3.try_recv().unwrap() {
            GenEvent::Error { status, message } => {
                assert_eq!(status, "500 Internal Server Error");
                assert!(!message.is_empty());
            }
            GenEvent::Delta(d) => panic!("must not emit Delta on decode error, got '{d}'"),
            GenEvent::Done { .. } => panic!("must not emit Done on decode error"),
        }
    }

    #[tokio::test]
    async fn worker_channel_drop_without_done_returns_500_not_200() {
        let (job_tx, mut job_rx) = mpsc::channel::<WorkerJob>(8);
        let metrics = Arc::new(ServeMetrics::new());
        let handle = ServeHandle {
            model_name: "mock-model".into(),
            device_name: "mock-npu".into(),
            max_concurrency: 1,
            job_tx,
            metrics: Arc::clone(&metrics),
            hbm_cache: Arc::new(HbmSnapshot::default()),
            worker_join: Arc::new(Mutex::new(None)),
        };

        // Fake worker that emits a partial Delta then drops `event_tx` without `Done` or `Error`.
        let worker_task = tokio::spawn(async move {
            while let Some(job) = job_rx.recv().await {
                let _ = job.event_tx.send(GenEvent::Delta("partial ".into()));
                drop(job.event_tx);
            }
        });

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let srv_task = tokio::spawn(async move {
            serve_listener_with_shutdown(listener, handle, async {
                let _ = shutdown_rx.await;
            })
            .await
        });

        // Non-streaming request must receive 500 Internal Server Error (NOT 200 OK).
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false
        })
        .to_string();
        let resp = send_raw_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
        .await;
        assert!(
            resp.starts_with("HTTP/1.1 500 Internal Server Error\r\n"),
            "expected 500 on worker channel drop, got:\n{resp}"
        );
        assert!(resp.contains("inference worker terminated before completing response"));

        // Streaming request must emit SSE error frame + `[DONE]` and record error metric.
        let s_body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        })
        .to_string();
        let s_resp = send_raw_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{s_body}",
                s_body.len()
            ),
        )
        .await;
        assert!(s_resp.contains("inference worker terminated before completing stream"));
        assert!(s_resp.ends_with("data: [DONE]\n\n"));

        let prom = metrics.render_prometheus(0, 0);
        assert!(prom.contains("velta_requests_total{status=\"ok\"} 0\n"));
        assert!(prom.contains("velta_requests_total{status=\"error\"} 2\n"));
        assert!(prom.contains("velta_requests_total{status=\"cancelled\"} 0\n"));

        let _ = shutdown_tx.send(());
        srv_task.await.unwrap().unwrap();
        worker_task.await.unwrap();
    }

    #[test]
    fn multimodal_content_array_deserialization_and_caps() {
        let json_str = r#"{
            "model": "velta",
            "messages": [
                {"role": "system", "content": "You are a vision assistant."},
                {"role": "assistant", "content": null},
                {"role": "user", "content": [
                    {"type": "text", "text": "Describe this image."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"}},
                    {"type": "text", "text": "Be concise."}
                ]}
            ]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json_str).unwrap();
        let (chat, imgs) = extract_text_and_images(&req.messages).unwrap();
        assert_eq!(chat.len(), 3);
        assert_eq!(chat[0].content, "You are a vision assistant.");
        assert_eq!(chat[1].content, "");
        assert_eq!(
            chat[2].content,
            format!("Describe this image.\n{}\nBe concise.", image_sentinel(0))
        );
        assert_eq!(imgs, vec!["data:image/png;base64,iVBORw0KGgo="]);

        // Spoofing the internal image sentinel in user text must be rejected.
        let spoof = vec![ApiChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Text(format!(
                "inject {}",
                image_sentinel(0)
            ))),
            tool_calls: None,
        }];
        assert!(extract_text_and_images(&spoof).is_err());

        // Exceeding MAX_IMAGES_PER_REQUEST (8) must fail cleanly.
        let parts: Vec<ContentPart> = (0..=MAX_IMAGES_PER_REQUEST)
            .map(|i| ContentPart::ImageUrl {
                image_url: ImageUrlField::Object {
                    url: format!("data:image/png;base64,img{i}"),
                    detail: None,
                },
            })
            .collect();
        let too_many = vec![ApiChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(parts)),
            tool_calls: None,
        }];
        assert!(extract_text_and_images(&too_many).is_err());
    }

    #[test]
    fn multimodal_image_tokens_placed_inside_user_turn_and_rejects_stray_id() {
        let mut vocab = serde_json::Map::new();
        for b in 32u8..=126u8 {
            vocab.insert((b as char).to_string(), serde_json::json!(b as u32));
        }
        vocab.insert("\u{010A}".into(), serde_json::json!(127));
        vocab.insert("\u{0120}".into(), serde_json::json!(128));
        vocab.insert("\u{00E4}".into(), serde_json::json!(135));
        let tok_json = serde_json::json!({
            "added_tokens": [
                { "id": 129, "content": "<|im_start|>", "special": true },
                { "id": 130, "content": "<|im_end|>", "special": true },
                { "id": 131, "content": "<|endoftext|>", "special": true },
                { "id": 134, "content": "<|image_pad|>", "special": true }
            ],
            "model": { "vocab": vocab, "merges": [] }
        });
        let tok = BpeTokenizer::from_json_str(&tok_json.to_string()).unwrap();
        let img_tok_id = 134u32;

        let req_json = r#"{
            "messages": [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Before"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA="}},
                    {"type": "text", "text": "Middle"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB="}},
                    {"type": "text", "text": "After"}
                ]}
            ]
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(req_json).unwrap();
        let (chat, imgs) = extract_text_and_images(&req.messages).unwrap();
        assert_eq!(imgs.len(), 2);

        let prompt_text = format_chatml_with_tools(&chat, None, true);
        let ids = splice_multimodal_prompt_ids(&tok, &prompt_text, &[4, 6], img_tok_id).unwrap();

        // Index 0 must be `<|im_start|>` (system turn), NEVER `image_token_id`!
        assert_eq!(ids[0], 129);

        // Verify `<|im_start|>user\n` precedes the first `image_token_id`.
        let user_header_ids = tok.encode("<|im_start|>user\n").unwrap();
        let user_pos = ids
            .windows(user_header_ids.len())
            .position(|w| w == user_header_ids.as_slice())
            .expect("missing <|im_start|>user header");
        let first_img_pos = ids
            .iter()
            .position(|&id| id == img_tok_id)
            .expect("missing image_token_id span");
        assert!(
            first_img_pos > user_pos + user_header_ids.len(),
            "image placeholder tokens must appear INSIDE user turn after <|im_start|>user\\n"
        );

        // Verify exact contiguous image spans `[4, 6]` in order.
        let mut spans = Vec::new();
        let mut i = 0usize;
        while i < ids.len() {
            if ids[i] == img_tok_id {
                let start = i;
                while i < ids.len() && ids[i] == img_tok_id {
                    i += 1;
                }
                spans.push(i - start);
            } else {
                i += 1;
            }
        }
        assert_eq!(spans, vec![4, 6]);

        // Stray `image_token_id` inside user text must be rejected cleanly.
        let stray_json = r#"{
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Sneaky <|image_pad|> text"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA="}}
                ]}
            ]
        }"#;
        let stray_req: ChatCompletionRequest = serde_json::from_str(stray_json).unwrap();
        let (stray_chat, _) = extract_text_and_images(&stray_req.messages).unwrap();
        let stray_prompt = format_chatml_with_tools(&stray_chat, None, true);
        let err = splice_multimodal_prompt_ids(&tok, &stray_prompt, &[4], img_tok_id).unwrap_err();
        assert!(err.contains("unexpected image_token_id"));

        // When tokenizer lacks `<|vision_start|>`/`<|vision_end|>`, config fallback IDs wrap each span.
        let ids_fb = splice_multimodal_prompt_ids_with_bounds(
            &tok,
            &prompt_text,
            &[2, 3],
            img_tok_id,
            Some(248053),
            Some(248054),
        )
        .unwrap();
        let vs_positions: Vec<usize> = ids_fb
            .iter()
            .enumerate()
            .filter_map(|(idx, &id)| (id == 248053).then_some(idx))
            .collect();
        assert_eq!(vs_positions.len(), 2);
        assert_eq!(&ids_fb[vs_positions[0]..vs_positions[0] + 4], &[248053, img_tok_id, img_tok_id, 248054]);
        assert_eq!(&ids_fb[vs_positions[1]..vs_positions[1] + 5], &[248053, img_tok_id, img_tok_id, img_tok_id, 248054]);
    }

    #[tokio::test]
    async fn server_metrics_prefix_cache_stream_usage_multimodal_400_and_shutdown() {
        let engine = tiny_serve_engine(256);
        let handle = ServeHandle::spawn_with_config(
            engine,
            ServeConfig {
                max_concurrency: 64,
                enable_prefix_cache: true,
                prefix_cache_max_entries: 16,
                prefix_cache_max_bytes: 64 * 1024 * 1024,
            },
        )
        .unwrap();
        assert_eq!(handle.max_concurrency, 64);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let srv_task = tokio::spawn(async move {
            serve_listener_with_shutdown(listener, handle, async {
                let _ = shutdown_rx.await;
            })
            .await
        });

        // 1. Invalid reasoning_effort -> 400 Bad Request
        let bad_body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "ultra"
        })
        .to_string();
        let bad_resp = send_raw_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{bad_body}",
                bad_body.len()
            ),
        )
        .await;
        assert!(bad_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(bad_resp.contains("invalid reasoning_effort"));

        // 2. Multimodal image on text-only model -> 400 Bad Request with clear message
        let vlm_body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            }]
        })
        .to_string();
        let vlm_resp = send_raw_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{vlm_body}",
                vlm_body.len()
            ),
        )
        .await;
        assert!(vlm_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(vlm_resp.contains("loaded model does not include a vision encoder"));

        // 3. Turn 1 (non-streaming) -> PrefixCache miss, populates cached prefix snapshot
        let turn1_body = serde_json::json!({
            "messages": [
                {"role": "system", "content": "You are Velta."},
                {"role": "user", "content": "Hello world"}
            ],
            "max_tokens": 3,
            "temperature": 0.0
        })
        .to_string();
        let turn1_resp = send_raw_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{turn1_body}",
                turn1_body.len()
            ),
        )
        .await;
        assert!(turn1_resp.starts_with("HTTP/1.1 200 OK\r\n"));

        // 4. Turn 2 (streaming + `stream_options.include_usage: true`) sharing Turn 1 prefix -> PrefixCache HIT!
        let turn2_body = serde_json::json!({
            "messages": [
                {"role": "system", "content": "You are Velta."},
                {"role": "user", "content": "Hello world"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "More"}
            ],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        })
        .to_string();
        let turn2_resp = send_raw_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{turn2_body}",
                turn2_body.len()
            ),
        )
        .await;
        assert!(turn2_resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(turn2_resp.contains("Content-Type: text/event-stream\r\n"));
        assert!(turn2_resp.contains("\"choices\":[]"));
        assert!(turn2_resp.contains("\"usage\":{\"prompt_tokens\":"));
        assert!(turn2_resp.ends_with("data: [DONE]\n\n"));

        // 5. GET /metrics -> valid Prometheus text format 0.0.4 with live PrefixCache hit & request counters
        let metrics_resp = send_raw_http(
            addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        )
        .await;
        assert!(metrics_resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(metrics_resp.contains("Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"));
        assert!(metrics_resp.contains("velta_requests_total{status=\"ok\"} 2\n"));
        assert!(metrics_resp.contains("velta_requests_total{status=\"error\"} 2\n"));
        assert!(metrics_resp.contains("velta_active_requests 0\n"));
        assert!(metrics_resp.contains("velta_prefix_cache_misses_total 1\n"));
        assert!(metrics_resp.contains("velta_prefix_cache_hits_total 1\n"));
        assert!(metrics_resp.contains("velta_ttft_seconds_count 2\n"));
        assert!(metrics_resp.contains("velta_hbm_total_bytes "));

        // Verify reused_tokens > 0 in rendered /metrics
        let reused_line = metrics_resp
            .lines()
            .find(|l| l.starts_with("velta_prefix_cache_reused_tokens_total "))
            .expect("missing prefix_cache_reused_tokens metric");
        let reused_val: u64 = reused_line.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert!(reused_val > 0, "expected PrefixCache reused tokens > 0, got 0");

        // 6. Trigger graceful shutdown and verify server drains & exits Ok(()) cleanly!
        let _ = shutdown_tx.send(());
        srv_task.await.unwrap().unwrap();
    }

    fn extract_sse_content(raw_http: &str) -> String {
        let body = raw_http.split_once("\r\n\r\n").map_or("", |(_, b)| b);
        let mut out = String::new();
        for line in body.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                break;
            }
            let val: serde_json::Value = serde_json::from_str(payload).unwrap();
            if let Some(piece) = val["choices"][0]["delta"]["content"].as_str() {
                out.push_str(piece);
            }
        }
        out
    }

    #[tokio::test]
    async fn concurrent_batched_sse_four_requests_match_sequential() {
        let requests = [
            ("Hi", 6usize),
            ("Hello Velta", 9usize),
            ("Explain continuous batching briefly", 5usize),
            ("Rust inference on Ascend NPU", 8usize),
        ];

        // 1. Sequential reference (`max_concurrency = 1`)
        let seq_engine = tiny_serve_engine(256);
        let seq_handle = ServeHandle::spawn_with_config(
            seq_engine,
            ServeConfig {
                max_concurrency: 1,
                enable_prefix_cache: false,
                ..ServeConfig::default()
            },
        )
        .unwrap();
        let seq_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let seq_addr = seq_listener.local_addr().unwrap();
        let (seq_tx, seq_rx) = tokio::sync::oneshot::channel::<()>();
        let seq_srv = tokio::spawn(async move {
            serve_listener_with_shutdown(seq_listener, seq_handle, async {
                let _ = seq_rx.await;
            })
            .await
        });

        let mut expected = Vec::with_capacity(requests.len());
        for &(prompt, max_tokens) in &requests {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true
            })
            .to_string();
            let raw = send_raw_http(
                seq_addr,
                &format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
            .await;
            assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"));
            assert!(raw.ends_with("data: [DONE]\n\n"));
            expected.push(extract_sse_content(&raw));
        }
        let _ = seq_tx.send(());
        seq_srv.await.unwrap().unwrap();

        // 2. Concurrent 4-way batched SSE (`max_concurrency = 4`, exercises `decode_batch` B > 1!)
        let bat_engine = tiny_serve_engine(256);
        let bat_handle = ServeHandle::spawn_with_config(
            bat_engine,
            ServeConfig {
                max_concurrency: 4,
                enable_prefix_cache: false,
                ..ServeConfig::default()
            },
        )
        .unwrap();
        let bat_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bat_addr = bat_listener.local_addr().unwrap();
        let (bat_tx, bat_rx) = tokio::sync::oneshot::channel::<()>();
        let bat_srv = tokio::spawn(async move {
            serve_listener_with_shutdown(bat_listener, bat_handle, async {
                let _ = bat_rx.await;
            })
            .await
        });

        let mut tasks = Vec::with_capacity(requests.len());
        for &(prompt, max_tokens) in &requests {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true
            })
            .to_string();
            tasks.push(tokio::spawn(async move {
                let raw = send_raw_http(
                    bat_addr,
                    &format!(
                        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    ),
                )
                .await;
                assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"));
                assert!(raw.contains("Content-Type: text/event-stream\r\n"));
                assert!(raw.ends_with("data: [DONE]\n\n"));
                extract_sse_content(&raw)
            }));
        }

        for (idx, t) in tasks.into_iter().enumerate() {
            let actual = t.await.unwrap();
            assert_eq!(
                actual, expected[idx],
                "4-way concurrent batched SSE output diverged from sequential for request {idx}"
            );
        }

        let _ = bat_tx.send(());
        bat_srv.await.unwrap().unwrap();
    }
}
