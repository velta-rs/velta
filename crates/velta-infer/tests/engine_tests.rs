#![forbid(unsafe_code)]

use std::sync::Arc;

use proptest::prelude::*;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use velta_infer::archs::{LoadOptions, LoadedModel};
use velta_infer::core::backend::OpBackend;
use velta_infer::core::cpu_mock::CpuMockBackend;
use velta_infer::core::tensor::{
    cosine_similarity, pack_signed_i4, unpack_signed_i4, DType, HostTensor,
};
use velta_infer::golden::{verify_against_golden, GoldenFile};
use velta_infer::serve::sampler::{Sampler, SamplingParams};
use velta_infer::serve::server::{serve_listener, ServeEngine, ServeHandle};
use velta_infer::serve::tokenizer::BpeTokenizer;
use velta_infer::weights::{
    dequantize_linear_kn, quantize_linear_kn, write_safetensors, QuantConfig, QuantScheme,
};

fn build_byte_tokenizer_json() -> String {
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
    let mut vocab = serde_json::Map::new();
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        vocab.insert(ch.to_string(), Value::from(b as u64));
    }
    serde_json::json!({
        "added_tokens": [
            { "id": 256, "content": "<|im_start|>", "special": true },
            { "id": 257, "content": "<|im_end|>", "special": true },
            { "id": 258, "content": "<|endoftext|>", "special": true }
        ],
        "pre_tokenizer": { "type": "ByteLevel" },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    })
    .to_string()
}

fn det_tensor(shape: Vec<usize>, seed: u64, scale: f32, dtype: DType) -> HostTensor {
    let n: usize = shape.iter().product();
    let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
        vals.push(((u as f32) * 2.0 - 1.0) * scale);
    }
    HostTensor::from_f32(shape, &vals, dtype).unwrap()
}

fn create_synthetic_qwen3_dir(tag: &str, vocab: usize) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("velta_int_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let hidden = 32usize;
    let inter = 64usize;
    let layers = 2usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 8usize;

    let cfg = format!(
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
        "eos_token_id": [257, 258]
    }}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    std::fs::write(dir.join("tokenizer.json"), build_byte_tokenizer_json()).unwrap();

    let mut tensors: Vec<(String, HostTensor)> = Vec::new();
    let ones = |sh: Vec<usize>| {
        let n: usize = sh.iter().product();
        HostTensor::from_f32(sh, &vec![1.0; n], DType::F32).unwrap()
    };
    tensors.push((
        "model.embed_tokens.weight".into(),
        det_tensor(vec![vocab, hidden], 11, 0.25, DType::F32),
    ));
    for i in 0..layers {
        let b = (i as u64 + 1) * 50;
        tensors.push((
            format!("model.layers.{i}.input_layernorm.weight"),
            ones(vec![hidden]),
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.q_proj.weight"),
            det_tensor(vec![heads * head_dim, hidden], b + 1, 0.2, DType::F32),
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.k_proj.weight"),
            det_tensor(vec![kv_heads * head_dim, hidden], b + 2, 0.2, DType::F32),
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.v_proj.weight"),
            det_tensor(vec![kv_heads * head_dim, hidden], b + 3, 0.2, DType::F32),
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.o_proj.weight"),
            det_tensor(vec![hidden, heads * head_dim], b + 4, 0.2, DType::F32),
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.q_norm.weight"),
            ones(vec![head_dim]),
        ));
        tensors.push((
            format!("model.layers.{i}.self_attn.k_norm.weight"),
            ones(vec![head_dim]),
        ));
        tensors.push((
            format!("model.layers.{i}.post_attention_layernorm.weight"),
            ones(vec![hidden]),
        ));
        tensors.push((
            format!("model.layers.{i}.mlp.gate_proj.weight"),
            det_tensor(vec![inter, hidden], b + 5, 0.2, DType::F32),
        ));
        tensors.push((
            format!("model.layers.{i}.mlp.up_proj.weight"),
            det_tensor(vec![inter, hidden], b + 6, 0.2, DType::F32),
        ));
        tensors.push((
            format!("model.layers.{i}.mlp.down_proj.weight"),
            det_tensor(vec![hidden, inter], b + 7, 0.2, DType::F32),
        ));
    }
    tensors.push(("model.norm.weight".into(), ones(vec![hidden])));

    let refs: Vec<(&str, &HostTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();
    dir
}

proptest! {
    #[test]
    fn prop_i4_pack_unpack(a in -8i8..=7, b in -8i8..=7) {
        let byte = pack_signed_i4(a, b);
        prop_assert_eq!(unpack_signed_i4(byte & 0x0F), a);
        prop_assert_eq!(unpack_signed_i4(byte >> 4), b);
    }

    #[test]
    fn prop_transpose_2d_involution(
        rows in 1usize..12,
        cols in 1usize..12,
    ) {
        let vals: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.25 - 5.0).collect();
        let t = HostTensor::from_f32(vec![rows, cols], &vals, DType::BF16).unwrap();
        let back = t.transpose_2d().unwrap().transpose_2d().unwrap();
        prop_assert_eq!(back.shape, t.shape);
        prop_assert_eq!(back.data, t.data);
    }

    #[test]
    fn prop_w4a16_cosine_above_threshold(
        vals in proptest::collection::vec(-2.0f32..2.0f32, 64 * 8)
    ) {
        let norm: f32 = vals.iter().map(|v| v * v).sum();
        prop_assume!(norm > 1.0);
        let w = HostTensor::from_f32(vec![64, 8], &vals, DType::F32).unwrap();
        let q = quantize_linear_kn(&w, QuantScheme::W4A16Symmetric, 32, DType::F32).unwrap();
        let deq = dequantize_linear_kn(&q).unwrap();
        let cos = cosine_similarity(&vals, &deq);
        prop_assert!(cos >= 0.985, "W4A16 cosine dropped to {}", cos);
    }

    #[test]
    fn prop_bpe_utf8_roundtrip(s in "[a-zA-Z0-9 !?.,\n你好世界🚀]{0,64}") {
        let tok = BpeTokenizer::from_json_str(&build_byte_tokenizer_json()).unwrap();
        let ids = tok.encode(&s).unwrap();
        let decoded = tok.decode(&ids, false).unwrap();
        prop_assert_eq!(decoded, s);
    }

    #[test]
    fn prop_sampler_in_bounds(
        logits in proptest::collection::vec(-10.0f32..10.0f32, 2..64),
        temp in 0.0f32..2.0f32,
        seed in any::<u64>(),
    ) {
        let mut sampler = Sampler::new(SamplingParams {
            temperature: temp,
            top_k: 16,
            top_p: 0.9,
            repetition_penalty: 1.1,
            seed,
        });
        let id = sampler.sample(&logits, &[0]);
        prop_assert!((id as usize) < logits.len());
    }
}

#[test]
fn end_to_end_w4a16_streaming_cache_and_golden_diff() {
    let dir = create_synthetic_qwen3_dir("w4_gold", 260);
    let backend = CpuMockBackend::new(DType::F32);

    let dense = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();
    let prompt_ids = vec![10u32, 25, 42, 7];
    let mut st_dense = dense.new_state(&backend, 64).unwrap();
    let dump_dense = dense
        .forward_with_layer_dumps(&backend, &prompt_ids, &mut st_dense)
        .unwrap();

    let gold_path = dir.join("ref.vgold");
    let gold = GoldenFile {
        prompt_ids: prompt_ids.clone(),
        tensors: dump_dense.tensors.clone(),
    };
    gold.write(&gold_path).unwrap();

    let loaded_gold = GoldenFile::read(&gold_path).unwrap();
    let rep_dense = verify_against_golden(&dump_dense, &loaded_gold, 0.9999).unwrap();
    assert!(rep_dense.all_passed);
    assert!(rep_dense.top1_match);

    // Streaming W4A16 disk cache write + reload
    let cache_path = dir.join("weights.velta-w4");
    let qcfg = QuantConfig {
        scheme: QuantScheme::W4A16Symmetric,
        group_size: 32,
        cache_path: Some(cache_path.clone()),
    };
    let q_model1 = LoadedModel::load(&dir, &backend, &qcfg, 64, false).unwrap();
    assert!(
        cache_path.is_file(),
        ".velta-w4 cache should be created on first load"
    );
    let mut st_q1 = q_model1.new_state(&backend, 64).unwrap();
    let dump_q1 = q_model1
        .forward_with_layer_dumps(&backend, &prompt_ids, &mut st_q1)
        .unwrap();

    let q_model2 = LoadedModel::load(&dir, &backend, &qcfg, 64, false).unwrap();
    let mut st_q2 = q_model2.new_state(&backend, 64).unwrap();
    let dump_q2 = q_model2
        .forward_with_layer_dumps(&backend, &prompt_ids, &mut st_q2)
        .unwrap();
    assert_eq!(dump_q1.logits.data, dump_q2.logits.data);

    let cos = cosine_similarity(
        &dump_dense.logits.to_f32_vec().unwrap(),
        &dump_q1.logits.to_f32_vec().unwrap(),
    );
    assert!(cos > 0.95, "W4A16 end-to-end logits cosine={cos}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn http_sse_worker_error_handling_max_seq_clamp_and_disconnect() {
    let dir = create_synthetic_qwen3_dir("http_sse", 260);
    let backend: Arc<dyn OpBackend> = Arc::new(CpuMockBackend::new(DType::F32));
    let max_seq_len = 32usize;
    let model =
        LoadedModel::load(&dir, backend.as_ref(), &QuantConfig::default(), max_seq_len, false)
            .unwrap();
    let tokenizer = BpeTokenizer::from_model_dir(&dir).unwrap();

    let engine = ServeEngine {
        model_name: "tiny-qwen3".into(),
        backend,
        model,
        tokenizer,
        max_seq_len,
    };
    let handle = ServeHandle::spawn(engine).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = serve_listener(listener, handle).await;
    });

    // 1. GET /health (non-blocking)
    let health_resp = send_raw_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(health_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(health_resp.contains("\"status\":\"ok\""));
    assert!(health_resp.contains("Connection: close"));

    // 2. GET /v1/models
    let models_resp =
        send_raw_http(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(models_resp.contains("\"object\":\"list\""));

    // 3. POST /v1/chat/completions (non-streaming + max_seq_len clamp check)
    let body = r#"{"model":"tiny-qwen3","messages":[{"role":"user","content":"Hi"}],"max_tokens":100,"temperature":0.0,"stream":false}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let comp_resp = send_raw_http(addr, &req).await;
    assert!(comp_resp.starts_with("HTTP/1.1 200 OK"));
    let json_part = comp_resp.split("\r\n\r\n").nth(1).unwrap();
    let parsed: Value = serde_json::from_str(json_part).unwrap();
    let total_tokens = parsed["usage"]["total_tokens"].as_u64().unwrap() as usize;
    assert!(
        total_tokens <= max_seq_len,
        "generation exceeded max_seq_len: {total_tokens} > {max_seq_len}"
    );

    // 4. POST /v1/chat/completions (SSE streaming must include Connection: close)
    let body_s = r#"{"model":"tiny-qwen3","messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
    let req_s = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_s}",
        body_s.len()
    );
    let sse_resp = send_raw_http(addr, &req_s).await;
    assert!(sse_resp.contains("text/event-stream"));
    assert!(sse_resp.contains("Connection: close\r\n"));
    assert!(sse_resp.contains("data: [DONE]\n\n"));

    // 5. Invalid Content-Length -> 400 Bad Request
    let bad_cl = send_raw_http(
        addr,
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n",
    )
    .await;
    assert!(bad_cl.starts_with("HTTP/1.1 400 Bad Request"));

    // 6. Transfer-Encoding: chunked -> 501 Not Implemented
    let chunked = send_raw_http(
        addr,
        "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    )
    .await;
    assert!(chunked.starts_with("HTTP/1.1 501 Not Implemented"));

    // 7. Prompt exceeding max_seq_len -> 400 Bad Request JSON error (client input validation)
    let huge = "a".repeat(64);
    let huge_body = format!(
        r#"{{"messages":[{{"role":"user","content":"{huge}"}}],"max_tokens":4,"stream":false}}"#
    );
    let huge_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{huge_body}",
        huge_body.len()
    );
    let err_resp = send_raw_http(addr, &huge_req).await;
    assert!(err_resp.starts_with("HTTP/1.1 400 Bad Request"));
    assert!(err_resp.contains("max_seq_len"));

    // 7b. Empty messages list -> 400 Bad Request (even when stream=true!)
    let empty_body = r#"{"messages":[],"max_tokens":4,"stream":true}"#;
    let empty_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{empty_body}",
        empty_body.len()
    );
    let empty_resp = send_raw_http(addr, &empty_req).await;
    assert!(empty_resp.starts_with("HTTP/1.1 400 Bad Request"));
    assert!(empty_resp.contains("must not be empty"));

    // 8. Abrupt mid-stream client disconnect followed by healthy request (zero panic)
    {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let body_drop = r#"{"model":"tiny-qwen3","messages":[{"role":"user","content":"Hi"}],"max_tokens":16,"stream":true}"#;
        let req_drop = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body_drop}",
            body_drop.len()
        );
        s.write_all(req_drop.as_bytes()).await.unwrap();
        let mut partial = [0u8; 64];
        let _ = s.read(&mut partial).await;
        drop(s);
    }
    let after_resp = send_raw_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(after_resp.contains("\"status\":\"ok\""));

    server_task.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

async fn send_raw_http(addr: std::net::SocketAddr, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.unwrap();
    String::from_utf8_lossy(&resp).into_owned()
}

#[tokio::test]
async fn concurrent_interleaved_sse_requests_and_paged_kv_parity() {
    let dir = create_synthetic_qwen3_dir("concurrent_paged", 260);
    let backend: Arc<dyn OpBackend> = Arc::new(CpuMockBackend::new(DType::F32));
    let max_seq_len = 64usize;

    // 1. Verify end-to-end Qwen3 PagedKvCache (block_size=4) matches Contiguous KvCache bit-for-bit!
    let m_contig =
        LoadedModel::load(&dir, backend.as_ref(), &QuantConfig::default(), max_seq_len, false)
            .unwrap();
    let m_paged = LoadedModel::load_with_options(
        &dir,
        backend.as_ref(),
        &QuantConfig::default(),
        max_seq_len,
        &LoadOptions {
            paged_kv: true,
            kv_block_size: 4,
            ..Default::default()
        },
    )
    .unwrap();

    let seq: Vec<u32> = (1..=25).collect(); // 25 tokens across 7 blocks (block_size=4)
    let mut st_c = m_contig.new_state(backend.as_ref(), max_seq_len).unwrap();
    let mut st_p = m_paged.new_state(backend.as_ref(), max_seq_len).unwrap();
    let _ = m_contig.prefill(backend.as_ref(), &seq[..9], &mut st_c).unwrap();
    let _ = m_paged.prefill(backend.as_ref(), &seq[..9], &mut st_p).unwrap();
    let mut lc = None;
    let mut lp = None;
    for &tok in &seq[9..] {
        lc = Some(m_contig.decode_step(backend.as_ref(), tok, &mut st_c).unwrap());
        lp = Some(m_paged.decode_step(backend.as_ref(), tok, &mut st_p).unwrap());
    }
    let vc = backend.download(&lc.unwrap()).unwrap().to_f32_vec().unwrap();
    let vp = backend.download(&lp.unwrap()).unwrap().to_f32_vec().unwrap();
    assert!(cosine_similarity(&vc, &vp) > 0.999999);
    assert_eq!(velta_infer::core::tensor::max_abs_err(&vc, &vp), 0.0);

    // 2. Serve with PagedKV + interleaved continuous batching (max_concurrency = 4) and run
    //    2 concurrent SSE requests simultaneously!
    let tokenizer = BpeTokenizer::from_model_dir(&dir).unwrap();
    let engine = ServeEngine {
        model_name: "tiny-qwen3-paged".into(),
        backend,
        model: m_paged,
        tokenizer,
        max_seq_len,
    };
    let handle = ServeHandle::spawn_with_concurrency(engine, 4).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = serve_listener(listener, handle).await;
    });

    // Track interleaved SSE arrival order across both concurrent TCP clients.
    let arrival_log = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let run_sse_client = |client_id: u8, prompt: &'static str, log: Arc<std::sync::Mutex<Vec<u8>>>| async move {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let body = format!(
            r#"{{"model":"tiny-qwen3-paged","messages":[{{"role":"user","content":"{prompt}"}}],"max_tokens":10,"temperature":0.0,"stream":true}}"#
        );
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).await.unwrap();
        let mut full = Vec::new();
        let mut buf = [0u8; 256];
        loop {
            let n = s.read(&mut buf).await.unwrap();
            if n == 0 {
                break;
            }
            full.extend_from_slice(&buf[..n]);
            log.lock().unwrap().push(client_id);
        }
        String::from_utf8_lossy(&full).into_owned()
    };

    let (r1, r2) = tokio::join!(
        run_sse_client(1, "Alpha request", Arc::clone(&arrival_log)),
        run_sse_client(2, "Beta request", Arc::clone(&arrival_log)),
    );
    assert!(r1.starts_with("HTTP/1.1 200 OK"));
    assert!(r2.starts_with("HTTP/1.1 200 OK"));
    assert!(r1.contains("text/event-stream") && r1.contains("data: [DONE]\n\n"));
    assert!(r2.contains("text/event-stream") && r2.contains("data: [DONE]\n\n"));

    let events = arrival_log.lock().unwrap();
    assert!(events.contains(&1) && events.contains(&2));

    server_task.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn live_http_openai_tools_and_tool_calls_response() {
    // Build a synthetic Qwen3 dir whose tokenizer includes a non-special token (id=259)
    // containing `<tool_call>{"name":"get_weather","arguments":{"city":"SZ"}}</tool_call>`
    // and whose `lm_head` deterministically selects token 259 on step 0!
    let dir = std::env::temp_dir().join(format!("velta_int_tools_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let vocab = 260usize;
    let hidden = 16usize;
    let inter = 32usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 4usize;
    let max_seq_len = 1024usize;

    let cfg = format!(
        r#"{{
        "model_type": "qwen3",
        "vocab_size": {vocab},
        "hidden_size": {hidden},
        "intermediate_size": {inter},
        "num_hidden_layers": 1,
        "num_attention_heads": {heads},
        "num_key_value_heads": {kv_heads},
        "head_dim": {head_dim},
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": [257, 258]
    }}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    // Extend byte tokenizer with non-special added token 259 emitting a valid Qwen <tool_call>
    let mut tok_val: Value = serde_json::from_str(&build_byte_tokenizer_json()).unwrap();
    tok_val["added_tokens"].as_array_mut().unwrap().push(serde_json::json!({
        "id": 259,
        "content": "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SZ\"}}</tool_call>",
        "special": false
    }));
    std::fs::write(dir.join("tokenizer.json"), tok_val.to_string()).unwrap();

    let ones = |sh: Vec<usize>| {
        let n: usize = sh.iter().product();
        HostTensor::from_f32(sh, &vec![1.0; n], DType::F32).unwrap()
    };

    // Constant positive embeddings + zero-weight residual projections => final hidden is all +1.0,
    // so setting row 259 of `lm_head` to +10.0 makes greedy argmax deterministically emit token 259!
    let mut lm_head_vals = vec![0.0f32; vocab * hidden];
    for c in 0..hidden {
        lm_head_vals[259 * hidden + c] = 10.0;
    }
    let tensors: Vec<(String, HostTensor)> = vec![
        ("model.embed_tokens.weight".into(), ones(vec![vocab, hidden])),
        (
            "lm_head.weight".into(),
            HostTensor::from_f32(vec![vocab, hidden], &lm_head_vals, DType::F32).unwrap(),
        ),
        ("model.layers.0.input_layernorm.weight".into(), ones(vec![hidden])),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            HostTensor::zeros(vec![heads * head_dim, hidden], DType::F32),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            HostTensor::zeros(vec![kv_heads * head_dim, hidden], DType::F32),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            HostTensor::zeros(vec![kv_heads * head_dim, hidden], DType::F32),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            HostTensor::zeros(vec![hidden, heads * head_dim], DType::F32),
        ),
        ("model.layers.0.self_attn.q_norm.weight".into(), ones(vec![head_dim])),
        ("model.layers.0.self_attn.k_norm.weight".into(), ones(vec![head_dim])),
        ("model.layers.0.post_attention_layernorm.weight".into(), ones(vec![hidden])),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            HostTensor::zeros(vec![inter, hidden], DType::F32),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            HostTensor::zeros(vec![inter, hidden], DType::F32),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            HostTensor::zeros(vec![hidden, inter], DType::F32),
        ),
        ("model.norm.weight".into(), ones(vec![hidden])),
    ];
    let refs: Vec<(&str, &HostTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();

    let backend: Arc<dyn OpBackend> = Arc::new(CpuMockBackend::new(DType::F32));
    let model =
        LoadedModel::load(&dir, backend.as_ref(), &QuantConfig::default(), max_seq_len, false)
            .unwrap();
    let tokenizer = BpeTokenizer::from_model_dir(&dir).unwrap();
    let engine = ServeEngine {
        model_name: "qwen3-tools-test".into(),
        backend,
        model,
        tokenizer,
        max_seq_len,
    };
    let handle = ServeHandle::spawn(engine).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = serve_listener(listener, handle).await;
    });

    // 1. Non-streaming OpenAI `tools` request -> valid `tool_calls` JSON + `finish_reason: "tool_calls"`
    let req_body = serde_json::json!({
        "model": "qwen3-tools-test",
        "messages": [{"role": "user", "content": "Weather in SZ?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        }],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let http_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req_body}",
        req_body.len()
    );
    let resp = send_raw_http(addr, &http_req).await;
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "resp={resp}");
    let json_part = resp.split("\r\n\r\n").nth(1).unwrap();
    let parsed: Value = serde_json::from_str(json_part).unwrap();
    assert_eq!(parsed["choices"][0]["finish_reason"], "tool_calls");
    assert!(parsed["choices"][0]["message"]["content"].is_null());
    assert_eq!(parsed["choices"][0]["message"]["tool_calls"][0]["id"], "call_velta_0");
    assert_eq!(parsed["choices"][0]["message"]["tool_calls"][0]["type"], "function");
    assert_eq!(parsed["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
    assert_eq!(
        parsed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        r#"{"city":"SZ"}"#
    );

    // 2. Streaming SSE `tools` request -> emits delta.tool_calls + finish_reason: "tool_calls" + [DONE]
    let sse_body = serde_json::json!({
        "model": "qwen3-tools-test",
        "messages": [{"role": "user", "content": "Weather in SZ?"}],
        "tools": [{
            "type": "function",
            "function": { "name": "get_weather" }
        }],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let sse_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{sse_body}",
        sse_body.len()
    );
    let sse_resp = send_raw_http(addr, &sse_req).await;
    assert!(sse_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(sse_resp.contains("\"tool_calls\""));
    assert!(sse_resp.contains("\"get_weather\""));
    assert!(sse_resp.contains("\"finish_reason\":\"tool_calls\""));
    assert!(sse_resp.contains("data: [DONE]\n\n"));

    server_task.abort();
    let _ = std::fs::remove_dir_all(&dir);
}
