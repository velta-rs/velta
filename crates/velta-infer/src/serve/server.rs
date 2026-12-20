use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

use crate::archs::LoadedModel;
use crate::core::backend::OpBackend;
use crate::error::{InferError, InferResult};
use crate::serve::sampler::{Sampler, SamplingParams};
use crate::serve::tokenizer::{
    format_chatml_with_tools, BpeTokenizer, ChatMessage, StreamDecoder,
};
use crate::state::ModelState;

const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_MAX_CONCURRENCY: usize = 4;

/// Inference engine owned exclusively by the dedicated NPU worker OS thread.
pub struct ServeEngine {
    pub model_name: String,
    pub backend: Arc<dyn OpBackend>,
    pub model: LoadedModel,
    pub tokenizer: BpeTokenizer,
    pub max_seq_len: usize,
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
    event_tx: mpsc::UnboundedSender<GenEvent>,
}

/// Non-blocking handle to the dedicated NPU worker thread supporting interleaved continuous batching.
///
/// `/health` and `/v1/models` read immutable fields directly without ever blocking on
/// active generation, while `/v1/chat/completions` dispatches to the single OS thread
/// bound via `OpBackend::bind_thread()` (preventing `ACL_ERROR_RT_CONTEXT_NULL`).
#[derive(Clone)]
pub struct ServeHandle {
    pub model_name: String,
    pub device_name: String,
    pub max_concurrency: usize,
    job_tx: mpsc::Sender<WorkerJob>,
}

impl ServeHandle {
    /// Spawn a dedicated NPU worker thread with default concurrency (`4`).
    pub fn spawn(engine: ServeEngine) -> InferResult<Self> {
        Self::spawn_with_concurrency(engine, DEFAULT_MAX_CONCURRENCY)
    }

    /// Spawn a dedicated NPU worker thread bound via `bind_thread()` supporting up to
    /// `max_concurrency` (clamped `1..=8`) interleaved active requests.
    pub fn spawn_with_concurrency(
        engine: ServeEngine,
        max_concurrency: usize,
    ) -> InferResult<Self> {
        let max_concurrency = max_concurrency.clamp(1, 8);
        let model_name = engine.model_name.clone();
        let device_name = engine.backend.device_name();
        let (job_tx, mut job_rx) = mpsc::channel::<WorkerJob>(64);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<InferResult<()>>(1);

        std::thread::Builder::new()
            .name("velta-npu-worker".into())
            .spawn(move || {
                if let Err(e) = engine.backend.bind_thread() {
                    let _ = init_tx.send(Err(e));
                    return;
                }
                let _ = init_tx.send(Ok(()));

                run_continuous_batch_worker(&engine, &mut job_rx, max_concurrency);
                let _ = engine.backend.sync();
            })?;

        init_rx.recv().map_err(|_| {
            InferError::Runtime("NPU worker thread exited unexpectedly during startup".into())
        })??;

        Ok(Self {
            model_name,
            device_name,
            max_concurrency,
            job_tx,
        })
    }
}

/// Dedicated OS thread continuous-batching scheduler:
/// - Admits up to `max_concurrency` concurrent requests without blocking.
/// - Runs 1 `decode_step` per active request in round-robin order each tick, sampling and
///   streaming tokens immediately (preventing head-of-line blocking and preventing any
///   `StaticDecodeHeadGraph::out_logits` aliasing across slots).
/// - Synchronizes device streams before dropping any completed or disconnected request's `ModelState`.
fn run_continuous_batch_worker(
    engine: &ServeEngine,
    job_rx: &mut mpsc::Receiver<WorkerJob>,
    max_concurrency: usize,
) {
    let mut active: Vec<ActiveRequest<'_>> = Vec::with_capacity(max_concurrency);
    let mut channel_closed = false;

    loop {
        if active.is_empty() {
            if channel_closed {
                break;
            }
            match job_rx.blocking_recv() {
                Some(job) => {
                    if let Some(slot) = admit_job(engine, job) {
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
                    if let Some(slot) = admit_job(engine, job) {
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

        // Round-robin tick: step every active request by 1 decode token.
        let mut idx = 0usize;
        while idx < active.len() {
            let keep = step_active_request(engine, &mut active[idx]);
            if keep {
                idx += 1;
            } else {
                // Synchronize device, drop this slot's KV/recurrent `ModelState`, and reclaim HBM immediately!
                let removed = active.remove(idx);
                release_state_immediately(engine, removed.state);
            }

            // Opportunistically admit a newly arrived request right after each token step if a slot is free,
            // keeping TTFT low even when another long generation is active!
            if !channel_closed && active.len() < max_concurrency {
                if let Ok(job) = job_rx.try_recv() {
                    if let Some(slot) = admit_job(engine, job) {
                        active.push(slot);
                    }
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

/// Validate, prefill, and emit the first generated token for an incoming job.
/// Returns `Some(ActiveRequest)` if more decode steps remain, or `None` if already completed/errored.
fn admit_job<'a>(engine: &'a ServeEngine, job: WorkerJob) -> Option<ActiveRequest<'a>> {
    if job.event_tx.is_closed() {
        return None;
    }
    if job.req.messages.is_empty() {
        let _ = job.event_tx.send(GenEvent::Error {
            status: "400 Bad Request",
            message: "messages list must not be empty".into(),
        });
        return None;
    }

    let prompt_text =
        format_chatml_with_tools(&job.req.messages, job.req.tools.as_deref(), true);
    let prompt_ids = match engine.tokenizer.encode(&prompt_text) {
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
            let _ = job.event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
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
            let _ = job.event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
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
            let _ = job.event_tx.send(GenEvent::Error {
                status: "500 Internal Server Error",
                message: e.to_string(),
            });
            return None;
        }
    };
    drop(logits_dev);

    let prompt_tokens = prompt_ids.len();
    let mut history = prompt_ids;
    let mut decoder = engine.tokenizer.stream_decoder(true);

    let first_tok = sampler.sample(&logits_f32, &history);
    if eos_ids.contains(&first_tok) {
        release_state_immediately(engine, state);
        let _ = job.event_tx.send(GenEvent::Done {
            prompt_tokens,
            completion_tokens: 0,
            finish_reason: "stop",
        });
        return None;
    }

    history.push(first_tok);
    let piece = decoder.push(first_tok);
    if !piece.is_empty() && job.event_tx.send(GenEvent::Delta(piece)).is_err() {
        release_state_immediately(engine, state);
        return None;
    }

    if max_tokens <= 1 || state.seq_len() >= engine.max_seq_len {
        let tail = decoder.flush_lossy();
        if !tail.is_empty() {
            let _ = job.event_tx.send(GenEvent::Delta(tail));
        }
        release_state_immediately(engine, state);
        let _ = job.event_tx.send(GenEvent::Done {
            prompt_tokens,
            completion_tokens: 1,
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
        completion_tokens: 1,
        max_tokens,
        next_tok_input: first_tok,
        event_tx: job.event_tx,
    })
}

/// Execute ONE decode token step for `slot`. Returns `true` if `slot` remains active,
/// or `false` if finished / errored / client disconnected (caller must sync & remove).
fn step_active_request(engine: &ServeEngine, slot: &mut ActiveRequest<'_>) -> bool {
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

    let next_tok = slot.sampler.sample(&logits_f32, &slot.history);
    let eos_ids = &engine.model.config().eos_token_ids;
    if eos_ids.contains(&next_tok) {
        let tail = slot.decoder.flush_lossy();
        if !tail.is_empty() && slot.event_tx.send(GenEvent::Delta(tail)).is_err() {
            return false;
        }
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

    let piece = slot.decoder.push(next_tok);
    if !piece.is_empty() && slot.event_tx.send(GenEvent::Delta(piece)).is_err() {
        return false;
    }

    if slot.completion_tokens >= slot.max_tokens || slot.state.seq_len() >= engine.max_seq_len {
        let tail = slot.decoder.flush_lossy();
        if !tail.is_empty() && slot.event_tx.send(GenEvent::Delta(tail)).is_err() {
            return false;
        }
        let _ = slot.event_tx.send(GenEvent::Done {
            prompt_tokens: slot.prompt_tokens,
            completion_tokens: slot.completion_tokens,
            finish_reason: "length",
        });
        return false;
    }

    true
}

// ---- OpenAI Request / Response & Tool Calling Schemas ----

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

/// Parse Qwen `<tool_call>{...}</tool_call>` blocks into OpenAI-compliant `tool_calls`.
///
/// Returns `(remaining_content, parsed_tool_calls)`:
/// - If one or more valid `<tool_call>` blocks are found, returns `(non_empty_preamble, calls)`.
/// - If no valid `<tool_call>` block is found, returns `(Some(text.to_string()), Vec::new())`.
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

        // Malformed JSON inside `<tool_call>`: keep as plain text and advance safely.
        outside.push_str(&text[cursor..inner_end + CLOSE.len()]);
        cursor = inner_end + CLOSE.len();
    }

    if calls.is_empty() {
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
///
/// Only holds characters while the tail is an exact prefix of `"<tool_call>"` (at most 10 bytes)
/// or while inside an open `"<tool_call>"` waiting for `"</tool_call>"`. Any diverging sequence
/// (such as `"<think>"`, `"</think>"`, or `"x < 5"`) is flushed immediately as `delta.content`
/// with zero TTFT penalty!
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

    /// Push a newly decoded text delta; returns any plain-content chunks ready to stream immediately.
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
                // `self.pending` now starts with '<'.
                if self.pending.starts_with(Self::OPEN) {
                    self.in_tool_call = true;
                    continue;
                }
                if Self::OPEN.starts_with(&self.pending) {
                    // Valid partial prefix of "<tool_call>" — hold briefly for next token.
                    break;
                }
                // Diverged (e.g. "<think>", "</think>", "< "): flush immediately up to next '<'!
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

    /// Flush any remaining buffered bytes at stream completion and return `(remaining_text, tool_calls)`.
    pub fn finish(self) -> (Option<String>, Vec<ToolCall>) {
        let rem = if self.pending.is_empty() {
            None
        } else {
            Some(self.pending)
        };
        (rem, self.parsed_calls)
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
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
    format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
        json_body.len()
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

/// Start the OpenAI-compatible HTTP/1.1 + SSE server backed by a dedicated NPU worker thread.
pub async fn run_http_server(host: &str, port: u16, handle: ServeHandle) -> InferResult<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).await?;
    eprintln!(
        "velta serve listening on http://{addr} (max_concurrency={})",
        handle.max_concurrency
    );
    serve_listener(listener, handle).await
}

/// Serve connections from an already-bound `TcpListener` (also used directly by tests).
pub async fn serve_listener(listener: TcpListener, handle: ServeHandle) -> InferResult<()> {
    loop {
        let (stream, _peer) = listener.accept().await?;
        let h = handle.clone();
        tokio::spawn(async move {
            let _ = handle_connection(stream, h).await;
        });
    }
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
    let is_stream = req.stream.unwrap_or(false);
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let model_id = req.model.clone().unwrap_or_else(|| handle.model_name.clone());
    let created = unix_timestamp();
    let req_id = format!("chatcmpl-velta-{created}");

    let (event_tx, mut event_rx) = mpsc::unbounded_channel();
    if handle
        .job_tx
        .send(WorkerJob { req, event_tx })
        .await
        .is_err()
    {
        let body =
            serde_json::json!({ "error": { "message": "inference worker unavailable" } })
                .to_string();
        stream
            .write_all(&format_http_json("500 Internal Server Error", &body))
            .await?;
        return Ok(());
    }

    if is_stream {
        // Wait for the first event so early validation (400) or prefill (500) errors return JSON cleanly!
        let first_event = match event_rx.recv().await {
            Some(GenEvent::Error { status, message }) => {
                let body = serde_json::json!({ "error": { "message": message } }).to_string();
                stream
                    .write_all(&format_http_json(status, &body))
                    .await?;
                return Ok(());
            }
            Some(ev) => ev,
            None => {
                let body =
                    serde_json::json!({ "error": { "message": "worker closed unexpectedly" } })
                        .to_string();
                stream
                    .write_all(&format_http_json("500 Internal Server Error", &body))
                    .await?;
                return Ok(());
            }
        };

        // Connection: close honestly matches socket shutdown after SSE completes.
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
                        };
                        let frame = format_sse_data(&serde_json::to_string(&chunk)?);
                        if stream.write_all(frame.as_bytes()).await.is_err()
                            || stream.flush().await.is_err()
                        {
                            // Dropping `event_rx` signals immediate cancellation to the NPU worker!
                            return Ok(());
                        }
                    }
                }
                GenEvent::Done {
                    mut finish_reason, ..
                } => {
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
                    };
                    let _ = stream
                        .write_all(format_sse_data(&serde_json::to_string(&done_chunk)?).as_bytes())
                        .await;
                    let _ = stream.write_all(b"data: [DONE]\n\n").await;
                    let _ = stream.flush().await;
                    break;
                }
                GenEvent::Error { message, .. } => {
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
    } else {
        let mut full_text = String::new();
        let mut usage = UsageStats {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
        };
        let mut finish_reason = "length";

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
                    break;
                }
                GenEvent::Error { status, message } => {
                    let body = serde_json::json!({ "error": { "message": message } }).to_string();
                    stream
                        .write_all(&format_http_json(status, &body))
                        .await?;
                    return Ok(());
                }
            }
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
        stream
            .write_all(&format_http_json("200 OK", &body))
            .await?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // Single tool call (no extra content)
        let raw1 = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Shenzhen\"}}\n</tool_call>";
        let (c1, tc1) = parse_tool_calls(raw1);
        assert!(c1.is_none());
        assert_eq!(tc1.len(), 1);
        assert_eq!(tc1[0].id, "call_velta_0");
        assert_eq!(tc1[0].kind, "function");
        assert_eq!(tc1[0].function.name, "get_weather");
        assert_eq!(tc1[0].function.arguments, r#"{"city":"Shenzhen"}"#);

        // Preamble + two tool calls
        let raw2 = "Checking both cities.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Beijing\"}}</tool_call>\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>";
        let (c2, tc2) = parse_tool_calls(raw2);
        assert_eq!(c2.as_deref(), Some("Checking both cities."));
        assert_eq!(tc2.len(), 2);
        assert_eq!(tc2[1].id, "call_velta_1");
        assert_eq!(tc2[1].function.arguments, r#"{"city":"Tokyo"}"#);

        // Plain text without tool_call passes through untouched
        let (c3, tc3) = parse_tool_calls("It is sunny today.");
        assert_eq!(c3.as_deref(), Some("It is sunny today."));
        assert!(tc3.is_empty());
    }

    #[test]
    fn tool_stream_filter_does_not_latch_on_think_tags_or_math_lt() {
        // 1. "<think>hello</think> world" streams immediately token-by-token without latching!
        let mut f = ToolStreamFilter::new();
        assert!(f.push("<").is_empty()); // exact 1-char prefix of "<tool_call>"
        let e1 = f.push("think>");
        assert_eq!(e1, vec!["<think>"]); // immediately flushed on divergence!
        assert_eq!(f.push("hello"), vec!["hello"]);
        assert_eq!(f.push("</think>"), vec!["</think>"]);
        assert_eq!(f.push(" world"), vec![" world"]);
        assert_eq!(f.push(" x < 5"), vec![" x ", "< 5"]);
        let (rem, calls) = f.finish();
        assert!(rem.is_none());
        assert!(calls.is_empty());

        // 2. Mixed `<think>` preamble + split `<tool_call>...</tool_call>` + trailing text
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
}
