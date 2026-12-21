use std::collections::{HashMap, HashSet};
use std::path::Path;

use fancy_regex::Regex;
use serde_json::Value;

use crate::error::{InferError, InferResult};

const DEFAULT_QWEN_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pure-Rust HuggingFace `tokenizer.json` ByteLevel BPE encoder & decoder.
///
/// Handles Qwen ChatML special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`,
/// `<think>`, `</think>`), both string (`"a b"`) and array (`["a", "b"]`) merge formats,
/// and exact GPT-2 byte-to-unicode mapping.
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merge_ranks: HashMap<(String, String), usize>,
    added_tokens: Vec<(String, u32, bool)>, // sorted by descending content length
    added_by_id: HashMap<u32, (String, bool)>,
    special_ids: HashSet<u32>,
    pre_regex: Regex,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn deserialize_null_default<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = <Option<String> as serde::Deserialize>::deserialize(deserializer)?;
    Ok(opt.unwrap_or_default())
}

/// OpenAI-style chat message for ChatML prompt rendering (including multi-turn assistant `tool_calls`).
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
}

impl BpeTokenizer {
    pub fn from_model_dir(model_dir: &Path) -> InferResult<Self> {
        let primary = model_dir.join("tokenizer.json");
        let path = if primary.is_file() {
            primary
        } else {
            let compat = model_dir.join("tokenizer-compat").join("tokenizer.json");
            if compat.is_file() {
                compat
            } else {
                primary
            }
        };
        let text = std::fs::read_to_string(&path).map_err(|e| {
            InferError::Tokenizer(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> InferResult<Self> {
        let root: Value = serde_json::from_str(text)?;
        let model = root
            .get("model")
            .ok_or_else(|| InferError::Tokenizer("tokenizer.json missing 'model'".into()))?;

        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| InferError::Tokenizer("tokenizer.json missing 'model.vocab'".into()))?;

        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut max_id = 0usize;
        for (tok, id_val) in vocab_obj {
            let id = id_val.as_u64().ok_or_else(|| {
                InferError::Tokenizer(format!("invalid vocab id for token '{tok}'"))
            })? as u32;
            vocab.insert(tok.clone(), id);
            if (id as usize) > max_id {
                max_id = id as usize;
            }
        }

        let mut added_tokens = Vec::new();
        let mut added_by_id = HashMap::new();
        let mut special_ids = HashSet::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                let content = item
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let id = match item.get("id").and_then(|v| v.as_u64()) {
                    Some(v) => v as u32,
                    None => continue,
                };
                let special = item
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !content.is_empty() {
                    if (id as usize) > max_id {
                        max_id = id as usize;
                    }
                    vocab.entry(content.clone()).or_insert(id);
                    if special {
                        special_ids.insert(id);
                    }
                    added_by_id.insert(id, (content.clone(), special));
                    added_tokens.push((content, id, special));
                }
            }
        }
        // Longest-first matching for added/special tokens.
        added_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = tok.clone();
        }
        for (&id, (content, _)) in &added_by_id {
            id_to_token[id as usize] = content.clone();
        }

        let mut merge_ranks = HashMap::new();
        if let Some(merges) = model.get("merges").and_then(|v| v.as_array()) {
            merge_ranks.reserve(merges.len());
            for (rank, entry) in merges.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merge_ranks.insert((a.to_string(), b.to_string()), rank);
                        }
                    }
                }
            }
        }

        let pattern = root
            .get("pre_tokenizer")
            .and_then(extract_split_regex)
            .unwrap_or_else(|| DEFAULT_QWEN_SPLIT_REGEX.to_string());
        let pre_regex = match Regex::new(&pattern) {
            Ok(re) => re,
            Err(_) => Regex::new(DEFAULT_QWEN_SPLIT_REGEX).map_err(|e| {
                InferError::Tokenizer(format!("failed to compile pre-tokenizer regex: {e}"))
            })?,
        };

        let (byte_to_char, char_to_byte) = build_byte_unicode_tables();

        Ok(Self {
            vocab,
            id_to_token,
            merge_ranks,
            added_tokens,
            added_by_id,
            special_ids,
            pre_regex,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Encode UTF-8 `text` into BPE token ids, matching added/special tokens verbatim first.
    pub fn encode(&self, text: &str) -> InferResult<Vec<u32>> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        let bytes = text.as_bytes();

        while cursor < text.len() {
            // Check whether an added/special token starts at `cursor`.
            let mut matched = None;
            for (tok, id, _) in &self.added_tokens {
                if text[cursor..].starts_with(tok.as_str()) {
                    matched = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                out.push(id);
                cursor += len;
                continue;
            }

            // Advance until the next possible added token start (or end of text).
            let mut next_split = text.len();
            if !self.added_tokens.is_empty() {
                for (tok, _, _) in &self.added_tokens {
                    if let Some(rel) = text[cursor..].find(tok.as_str()) {
                        let abs = cursor + rel;
                        if abs < next_split {
                            next_split = abs;
                        }
                    }
                }
            }
            if next_split == cursor {
                // Guard against zero-length progress.
                let ch_len = text[cursor..].chars().next().map_or(1, char::len_utf8);
                next_split = (cursor + ch_len).min(bytes.len());
            }

            self.encode_plain_segment(&text[cursor..next_split], &mut out)?;
            cursor = next_split;
        }
        Ok(out)
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<u32>) -> InferResult<()> {
        let mut pos = 0usize;
        while pos < segment.len() {
            match self.pre_regex.find_from_pos(segment, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos {
                        self.encode_bpe_piece(&segment[pos..m.start()], out);
                    }
                    if m.end() <= pos {
                        // Guard against zero-length regex matches to guarantee forward progress.
                        let ch_len = segment[pos..].chars().next().map_or(1, char::len_utf8);
                        self.encode_bpe_piece(&segment[pos..pos + ch_len], out);
                        pos += ch_len;
                    } else {
                        self.encode_bpe_piece(m.as_str(), out);
                        pos = m.end();
                    }
                }
                Ok(None) | Err(_) => {
                    self.encode_bpe_piece(&segment[pos..], out);
                    break;
                }
            }
        }
        Ok(())
    }

    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let mut symbols: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if symbols.len() > 1 {
            loop {
                let mut best_rank = usize::MAX;
                let mut best_pair: Option<(String, String)> = None;
                for i in 0..symbols.len() - 1 {
                    let key = (symbols[i].clone(), symbols[i + 1].clone());
                    if let Some(&rank) = self.merge_ranks.get(&key) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pair = Some(key);
                        }
                    }
                }
                let Some((first, second)) = best_pair else {
                    break;
                };
                let mut merged = Vec::with_capacity(symbols.len());
                let mut i = 0;
                while i < symbols.len() {
                    if i + 1 < symbols.len() && symbols[i] == first && symbols[i + 1] == second {
                        let mut comb = String::with_capacity(first.len() + second.len());
                        comb.push_str(&first);
                        comb.push_str(&second);
                        merged.push(comb);
                        i += 2;
                    } else {
                        merged.push(symbols[i].clone());
                        i += 1;
                    }
                }
                symbols = merged;
                if symbols.len() <= 1 {
                    break;
                }
            }
        }

        for sym in symbols {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            } else {
                // Fallback byte-by-byte if an unseen symbol occurs.
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.vocab.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// Decode a sequence of token ids into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> InferResult<String> {
        let mut dec = self.stream_decoder(skip_special_tokens);
        let mut out = String::new();
        for &id in ids {
            out.push_str(&dec.push(id));
        }
        out.push_str(&dec.flush_lossy());
        Ok(out)
    }

    /// Create an incremental UTF-8 stream decoder that never emits garbled split CJK/UTF-8 bytes.
    pub fn stream_decoder(&self, skip_special_tokens: bool) -> StreamDecoder<'_> {
        StreamDecoder {
            tokenizer: self,
            skip_special_tokens,
            pending_bytes: Vec::new(),
        }
    }

    fn decode_token_bytes(&self, id: u32, skip_special_tokens: bool, out: &mut Vec<u8>) {
        if let Some((content, special)) = self.added_by_id.get(&id) {
            if *special && skip_special_tokens && !is_preserved_structural_tag(content) {
                return;
            }
            out.extend_from_slice(content.as_bytes());
            return;
        }
        if let Some(tok) = self.id_to_token.get(id as usize) {
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }
}

/// Structural reasoning and tool-calling XML tags that Qwen4 marks `"special": true` in
/// `tokenizer.json` / `tokenizer_config.json`, yet MUST stay visible under `skip_special_tokens`
/// so reasoning budget tracking and OpenAI tool-call parsers still receive them.
fn is_preserved_structural_tag(content: &str) -> bool {
    matches!(
        content,
        "<think>"
            | "</think>"
            | "<tool_call>"
            | "</tool_call>"
            | "<tool_response>"
            | "</tool_response>"
    )
}

/// Incremental streaming decoder preserving partial multi-byte UTF-8 sequences across tokens.
pub struct StreamDecoder<'a> {
    tokenizer: &'a BpeTokenizer,
    skip_special_tokens: bool,
    pending_bytes: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    pub fn push(&mut self, token_id: u32) -> String {
        self.tokenizer
            .decode_token_bytes(token_id, self.skip_special_tokens, &mut self.pending_bytes);
        let mut emitted = String::new();
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    emitted.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        emitted.push_str(
                            std::str::from_utf8(&self.pending_bytes[..valid_up_to]).unwrap_or(""),
                        );
                        self.pending_bytes.drain(..valid_up_to);
                    }
                    if let Some(err_len) = e.error_len() {
                        emitted.push('\u{FFFD}');
                        let take = err_len.min(self.pending_bytes.len());
                        self.pending_bytes.drain(..take);
                        // Continue looping so any subsequent valid UTF-8 bytes are drained now.
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at tail: keep buffered for next token.
                        break;
                    }
                }
            }
        }
        emitted
    }

    pub fn flush_lossy(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        s
    }
}

/// Format OpenAI chat messages using official Qwen4 ChatML template (`tokenizer-compat/chat_template.jinja`):
/// - Emits `<|im_start|>system\nReasoning effort is set to {effort_label}.` (plus native XML
///   `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` tool spec when `tools` is non-empty).
/// - Renders subsequent messages (`system`/`user`/`assistant`/`tool`) in Qwen4 native format.
/// - When `add_generation_prompt` is true and `prefill_empty_think` is true (`effort == "off"`),
///   appends `<|im_start|>assistant\n<think></think>` so Qwen4 answers directly with zero `<think>` leak.
pub fn format_chatml_qwen4(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    effort_label: &str,
    prefill_empty_think: bool,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort_label);
    out.push('.');
    if let Some(defs) = tools.filter(|t| !t.is_empty()) {
        out.push_str(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in defs {
            if let Ok(line) = serde_json::to_string(t) {
                out.push_str(&line);
                out.push('\n');
            }
        }
        out.push_str(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
             <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
             {parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
    }
    out.push_str("<|im_end|>\n");

    for m in messages {
        if m.role == "tool" {
            out.push_str("<|im_start|>tool\n");
            out.push_str(&m.content);
            out.push_str("\n<|im_end|>\n");
            continue;
        }
        let role = if m.role == "developer" {
            "system"
        } else {
            m.role.as_str()
        };
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        if role == "assistant" {
            if !m.content.is_empty() {
                out.push_str(&m.content);
            }
            if let Some(ref calls) = m.tool_calls {
                for tc in calls {
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    let args_val = match fn_obj.get("arguments") {
                        Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                            .unwrap_or_else(|_| Value::String(s.clone())),
                        Some(other) => other.clone(),
                        None => serde_json::json!({}),
                    };
                    out.push_str("<tool_call>\n<function=");
                    out.push_str(name);
                    out.push_str(">\n");
                    if let Value::Object(map) = args_val {
                        for (k, v) in map {
                            out.push_str("<parameter=");
                            out.push_str(&k);
                            out.push_str(">\n");
                            match v {
                                Value::String(s) => out.push_str(&s),
                                other => {
                                    if let Ok(s) = serde_json::to_string(&other) {
                                        out.push_str(&s);
                                    }
                                }
                            }
                            out.push_str("\n</parameter>\n");
                        }
                    }
                    out.push_str("</function>\n</tool_call>");
                }
            }
        } else if !m.content.is_empty() {
            out.push_str(&m.content);
        }
        out.push_str("<|im_end|>\n");
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if prefill_empty_think {
            out.push_str("<think></think>");
        }
    }
    out
}

/// Format OpenAI chat messages using Qwen ChatML template.
pub fn format_chatml(messages: &[ChatMessage], add_generation_prompt: bool) -> String {
    format_chatml_with_tools(messages, None, add_generation_prompt)
}

/// Format OpenAI chat messages using Qwen ChatML template, injecting standard `<tools>...</tools>`
/// system prompt instructions when `tools` is non-empty and formatting `role == "tool"` messages
/// with `<tool_response>` tags.
pub fn format_chatml_with_tools(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    let tools_block = tools.filter(|t| !t.is_empty()).map(|defs| {
        let mut s = String::from(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in defs {
            if let Ok(line) = serde_json::to_string(t) {
                s.push_str(&line);
                s.push('\n');
            }
        }
        s.push_str(
            "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
             <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        );
        s
    });

    let mut idx = 0usize;
    if let Some(ref tb) = tools_block {
        if let Some(first) = messages.first().filter(|m| m.role == "system") {
            out.push_str("<|im_start|>system\n");
            if !first.content.is_empty() {
                out.push_str(&first.content);
                out.push_str("\n\n");
            }
            out.push_str(tb);
            out.push_str("<|im_end|>\n");
            idx = 1;
        } else {
            out.push_str("<|im_start|>system\n");
            out.push_str(tb);
            out.push_str("<|im_end|>\n");
        }
    }

    for m in &messages[idx..] {
        if m.role == "tool" {
            out.push_str("<|im_start|>user\n<tool_response>\n");
            out.push_str(&m.content);
            out.push_str("\n</tool_response><|im_end|>\n");
        } else {
            out.push_str("<|im_start|>");
            out.push_str(&m.role);
            out.push('\n');
            if !m.content.is_empty() {
                out.push_str(&m.content);
            }
            if m.role == "assistant" {
                if let Some(ref calls) = m.tool_calls {
                    let mut wrote_any = !m.content.is_empty();
                    for tc in calls {
                        let fn_obj = tc.get("function").unwrap_or(tc);
                        let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let args_val = match fn_obj.get("arguments") {
                            Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                                .unwrap_or_else(|_| Value::String(s.clone())),
                            Some(other) => other.clone(),
                            None => serde_json::json!({}),
                        };
                        if wrote_any {
                            out.push('\n');
                        }
                        let payload = serde_json::json!({
                            "name": name,
                            "arguments": args_val,
                        });
                        out.push_str("<tool_call>\n");
                        if let Ok(line) = serde_json::to_string(&payload) {
                            out.push_str(&line);
                        }
                        out.push_str("\n</tool_call>");
                        wrote_any = true;
                    }
                }
            }
            out.push_str("<|im_end|>\n");
        }
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

fn extract_split_regex(pre: &Value) -> Option<String> {
    match pre.get("type").and_then(|v| v.as_str()) {
        Some("Split") => pre
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(|r| r.as_str())
            .map(|s| s.to_string()),
        Some("Sequence") => pre
            .get("pretokenizers")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.iter().find_map(extract_split_regex)),
        _ => None,
    }
}

/// Exact GPT-2 / HuggingFace ByteLevel bijective 256-byte <-> Unicode char table.
fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).expect("valid unicode scalar");
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tokenizer_json() -> String {
        let (b2c, _) = build_byte_unicode_tables();
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255u8 {
            vocab.insert(b2c[b as usize].to_string(), Value::from(b as u64));
        }
        // Add merged tokens: "he", "ll", "hello", "Ġworld"
        vocab.insert("he".into(), Value::from(256u64));
        vocab.insert("ll".into(), Value::from(257u64));
        vocab.insert("hell".into(), Value::from(258u64));
        vocab.insert("hello".into(), Value::from(259u64));
        let space_ch = b2c[b' ' as usize];
        vocab.insert(format!("{space_ch}w"), Value::from(260u64));
        vocab.insert(format!("{space_ch}wo"), Value::from(261u64));
        vocab.insert(format!("{space_ch}wor"), Value::from(262u64));
        vocab.insert(format!("{space_ch}worl"), Value::from(263u64));
        vocab.insert(format!("{space_ch}world"), Value::from(264u64));

        let json = serde_json::json!({
            "added_tokens": [
                { "id": 151644, "content": "<|im_start|>", "special": true },
                { "id": 151645, "content": "<|im_end|>", "special": true },
                { "id": 151643, "content": "<|endoftext|>", "special": true },
                { "id": 151667, "content": "<think>", "special": false },
                { "id": 151668, "content": "</think>", "special": false }
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "Split", "pattern": { "Regex": DEFAULT_QWEN_SPLIT_REGEX } },
                    { "type": "ByteLevel" }
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [
                    ["h", "e"],
                    ["l", "l"],
                    "he ll",
                    ["hell", "o"],
                    [space_ch.to_string(), "w"],
                    [format!("{space_ch}w"), "o"],
                    [format!("{space_ch}wo"), "r"],
                    [format!("{space_ch}wor"), "l"],
                    [format!("{space_ch}worl"), "d"]
                ]
            }
        });
        json.to_string()
    }

    #[test]
    fn bpe_encode_decode_special_tokens_and_utf8_streaming() {
        let tok = BpeTokenizer::from_json_str(&sample_tokenizer_json()).unwrap();

        let text = "<|im_start|>user\nhello world 你好<|im_end|>";
        let ids = tok.encode(text).unwrap();
        assert_eq!(ids[0], 151644);
        assert_eq!(*ids.last().unwrap(), 151645);
        assert!(ids.contains(&259)); // "hello"
        assert!(ids.contains(&264)); // " world"

        let full = tok.decode(&ids, false).unwrap();
        assert_eq!(full, text);

        let clean = tok.decode(&ids, true).unwrap();
        assert_eq!(clean, "user\nhello world 你好");

        // Verify incremental stream decoder handles multi-byte CJK split across single-byte tokens
        let mut stream = tok.stream_decoder(true);
        let mut streamed = String::new();
        for &id in &ids {
            let chunk = stream.push(id);
            assert!(!chunk.contains('\u{FFFD}'));
            streamed.push_str(&chunk);
        }
        streamed.push_str(&stream.flush_lossy());
        assert_eq!(streamed, "user\nhello world 你好");
    }

    #[test]
    fn from_model_dir_falls_back_to_tokenizer_compat() {
        let dir = std::env::temp_dir().join(format!("velta_tok_compat_{}", std::process::id()));
        let compat_dir = dir.join("tokenizer-compat");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&compat_dir).unwrap();
        std::fs::write(compat_dir.join("tokenizer.json"), sample_tokenizer_json()).unwrap();

        let tok = BpeTokenizer::from_model_dir(&dir).unwrap();
        let ids = tok.encode("<|im_start|>hello world<|im_end|>").unwrap();
        assert_eq!(ids[0], 151644);
        assert_eq!(*ids.last().unwrap(), 151645);
        assert_eq!(tok.decode(&ids, true).unwrap(), "hello world");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4_special_reasoning_and_tool_tags_preserved_when_skipping_specials() {
        let (b2c, _) = build_byte_unicode_tables();
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255u8 {
            vocab.insert(b2c[b as usize].to_string(), Value::from(b as u64));
        }
        let qwen4_tok_json = serde_json::json!({
            "added_tokens": [
                { "id": 248044, "content": "<|endoftext|>", "special": true },
                { "id": 248045, "content": "<|im_start|>", "special": true },
                { "id": 248046, "content": "<|im_end|>", "special": true },
                { "id": 248053, "content": "<|vision_start|>", "special": true },
                { "id": 248054, "content": "<|vision_end|>", "special": true },
                { "id": 248056, "content": "<|image_pad|>", "special": true },
                { "id": 248058, "content": "<tool_call>", "special": true },
                { "id": 248059, "content": "</tool_call>", "special": true },
                { "id": 248060, "content": "<tool_response>", "special": true },
                { "id": 248061, "content": "</tool_response>", "special": true },
                { "id": 248068, "content": "<think>", "special": true },
                { "id": 248069, "content": "</think>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        let tok = BpeTokenizer::from_json_str(&qwen4_tok_json.to_string()).unwrap();

        let seq = "<|im_start|><|vision_start|><|image_pad|><|vision_end|><think>plan</think><tool_call>{}</tool_call><tool_response>ok</tool_response><|im_end|><|endoftext|>";
        let ids = tok.encode(seq).unwrap();
        assert!(ids.contains(&248068));
        assert!(ids.contains(&248069));
        assert!(ids.contains(&248058));
        assert!(ids.contains(&248059));
        assert!(ids.contains(&248046));
        assert!(ids.contains(&248044));

        let expected = "<think>plan</think><tool_call>{}</tool_call><tool_response>ok</tool_response>";
        assert_eq!(tok.decode(&ids, true).unwrap(), expected);

        let mut dec = tok.stream_decoder(true);
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&dec.push(id));
        }
        streamed.push_str(&dec.flush_lossy());
        assert_eq!(streamed, expected);
    }

    #[test]
    fn qwen4_chat_template_reasoning_effort_and_xml_tools() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "calc_area",
                "parameters": {"type": "object", "properties": {"base": {"type": "number"}}}
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "Be concise.".into(),
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Area?".into(),
                tool_calls: None,
            },
        ];
        let off_prompt = format_chatml_qwen4(&msgs, Some(&tools), "off", true, true);
        assert!(off_prompt.starts_with("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools"));
        assert!(off_prompt.contains("<function={function-name}>"));
        assert!(off_prompt.contains("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(off_prompt.ends_with("<|im_start|>assistant\n<think></think>"));

        let prefix = format_chatml_qwen4(&msgs[..1], Some(&tools), "off", true, false);
        assert!(off_prompt.starts_with(&prefix));

        let high_prompt = format_chatml_qwen4(&msgs, None, "xhigh", false, true);
        assert!(high_prompt.starts_with("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"));
        assert!(high_prompt.ends_with("<|im_start|>assistant\n"));
    }
}
