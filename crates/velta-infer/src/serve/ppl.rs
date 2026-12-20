use std::time::Instant;

use crate::archs::LoadedModel;
use crate::core::backend::OpBackend;
use crate::error::{InferError, InferResult};

/// Maximum number of token positions projected through `lm_head` and downloaded per chunk.
/// Caps Host RAM at `64 * vocab_size * 4` bytes (~63 MiB even for 248K Qwen3.5 vocab).
const LOGIT_CHUNK_ROWS: usize = 64;

/// Summary metrics produced by [`evaluate_perplexity`].
#[derive(Debug, Clone, Copy)]
pub struct PplReport {
    pub tokens_evaluated: usize,
    pub windows: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    pub elapsed_s: f64,
}

/// Exact numerically-stable FP64 cross-entropy negative log-likelihood (`-log softmax(logits)[target]`).
pub fn cross_entropy_nll(logits: &[f32], target: usize) -> InferResult<f64> {
    if logits.is_empty() {
        return Err(InferError::Runtime(
            "cross_entropy_nll received empty logits slice".into(),
        ));
    }
    if target >= logits.len() {
        return Err(InferError::Runtime(format!(
            "target token id {target} out of vocab bounds {}",
            logits.len()
        )));
    }
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xf = x as f64;
        if xf.is_nan() {
            return Err(InferError::Verify(
                "NaN encountered in logits during perplexity evaluation".into(),
            ));
        }
        if xf > max_v {
            max_v = xf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x as f64) - max_v).exp();
    }
    let lse = max_v + sum_exp.ln();
    let nll = lse - (logits[target] as f64);
    if !nll.is_finite() {
        return Err(InferError::Verify(format!(
            "non-finite NLL ({nll}) encountered during perplexity evaluation"
        )));
    }
    Ok(nll)
}

/// Evaluate exact sliding-window token cross-entropy and perplexity (`exp(mean_nll)`) on `tokens`.
///
/// Follows standard causal-LM sliding-window evaluation:
/// - Window `k` runs on `tokens[begin..end]` with `end = min(begin + max_seq_len, tokens.len())`.
/// - Only targets in `[max(prev_end, begin + 1) .. end)` are scored, so every target token is
///   counted at most once with maximum available left context up to `max_seq_len - 1`.
/// - Logits are projected and downloaded in chunks of at most `64` rows so Host RAM remains bounded
///   on 8 GB hosts even with 248K-vocab models.
pub fn evaluate_perplexity(
    model: &LoadedModel,
    backend: &dyn OpBackend,
    tokens: &[u32],
    max_seq_len: usize,
    stride: usize,
) -> InferResult<PplReport> {
    if tokens.len() < 2 {
        return Err(InferError::Runtime(format!(
            "eval-ppl requires at least 2 tokens, got {}",
            tokens.len()
        )));
    }
    if max_seq_len < 2 {
        return Err(InferError::Config(format!(
            "--max-seq-len must be >= 2 for eval-ppl, got {max_seq_len}"
        )));
    }
    if stride == 0 || stride > max_seq_len {
        return Err(InferError::Config(format!(
            "--stride must be in 1..={max_seq_len}, got {stride}"
        )));
    }

    let t0 = Instant::now();
    let vocab_size = model.config().vocab_size;
    let total_len = tokens.len();
    let mut state = model.new_state(backend, max_seq_len)?;

    let mut nll_sum = 0.0f64;
    let mut tokens_evaluated = 0usize;
    let mut windows = 0usize;
    let mut prev_end = 0usize;
    let mut begin = 0usize;

    while begin < total_len {
        let end = (begin + max_seq_len).min(total_len);
        let first_target = prev_end.max(begin + 1);
        if first_target < end {
            if windows > 0 {
                backend.sync()?;
                state.reset(backend)?;
            }
            let win_tokens = &tokens[begin..end];
            let hidden = model.forward_hidden_only(backend, win_tokens, &mut state)?;
            windows += 1;

            // Position `p` in `hidden` predicts global token `tokens[begin + p + 1]`.
            let first_pos = (first_target - 1) - begin;
            let num_rows = end - first_target;
            let mut done = 0usize;
            while done < num_rows {
                let take = (num_rows - done).min(LOGIT_CHUNK_ROWS);
                let h_slice = backend.slice_dim0(&hidden, first_pos + done, take)?;
                let logits_dev = model.project_hidden_logits(backend, &h_slice)?;
                let logits_host = backend.download(&logits_dev)?;
                let logits_f32 = logits_host.to_f32_vec()?;
                if logits_f32.len() != take * vocab_size {
                    return Err(InferError::Shape(format!(
                        "eval-ppl logits len mismatch: got {}, expected {} * {}",
                        logits_f32.len(),
                        take,
                        vocab_size
                    )));
                }
                for r in 0..take {
                    let g_tgt = first_target + done + r;
                    let target_id = tokens[g_tgt] as usize;
                    let row = &logits_f32[r * vocab_size..(r + 1) * vocab_size];
                    nll_sum += cross_entropy_nll(row, target_id)?;
                    tokens_evaluated += 1;
                }
                done += take;
            }
            backend.sync()?;
        }

        prev_end = end;
        if end == total_len {
            break;
        }
        begin += stride;
    }

    if tokens_evaluated == 0 {
        return Err(InferError::Runtime(
            "eval-ppl scored zero target tokens".into(),
        ));
    }

    let mean_nll = nll_sum / (tokens_evaluated as f64);
    let ppl = mean_nll.exp();
    let elapsed_s = t0.elapsed().as_secs_f64();

    Ok(PplReport {
        tokens_evaluated,
        windows,
        mean_nll,
        ppl,
        elapsed_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{DType, HostTensor};
    use crate::weights::{write_safetensors, QuantConfig};

    fn det_tensor(shape: Vec<usize>, seed: u64, scale: f32) -> HostTensor {
        let n: usize = shape.iter().product();
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
            vals.push(((u as f32) * 2.0 - 1.0) * scale);
        }
        HostTensor::from_f32(shape, &vals, DType::F32).unwrap()
    }

    fn ones_tensor(shape: Vec<usize>) -> HostTensor {
        let n: usize = shape.iter().product();
        HostTensor::from_f32(shape, &vec![1.0f32; n], DType::F32).unwrap()
    }

    fn build_tiny_qwen3_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("velta_ppl_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (vocab, hidden, inter, heads, kv_heads, head_dim) = (32, 16, 32, 4, 2, 4);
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
            "tie_word_embeddings": true
        }}"#
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let owned: Vec<(String, HostTensor)> = vec![
            ("model.embed_tokens.weight".into(), det_tensor(vec![vocab, hidden], 11, 0.3)),
            ("model.layers.0.input_layernorm.weight".into(), ones_tensor(vec![hidden])),
            ("model.layers.0.self_attn.q_proj.weight".into(), det_tensor(vec![heads * head_dim, hidden], 12, 0.25)),
            ("model.layers.0.self_attn.k_proj.weight".into(), det_tensor(vec![kv_heads * head_dim, hidden], 13, 0.25)),
            ("model.layers.0.self_attn.v_proj.weight".into(), det_tensor(vec![kv_heads * head_dim, hidden], 14, 0.25)),
            ("model.layers.0.self_attn.o_proj.weight".into(), det_tensor(vec![hidden, heads * head_dim], 15, 0.25)),
            ("model.layers.0.self_attn.q_norm.weight".into(), ones_tensor(vec![head_dim])),
            ("model.layers.0.self_attn.k_norm.weight".into(), ones_tensor(vec![head_dim])),
            ("model.layers.0.post_attention_layernorm.weight".into(), ones_tensor(vec![hidden])),
            ("model.layers.0.mlp.gate_proj.weight".into(), det_tensor(vec![inter, hidden], 16, 0.25)),
            ("model.layers.0.mlp.up_proj.weight".into(), det_tensor(vec![inter, hidden], 17, 0.25)),
            ("model.layers.0.mlp.down_proj.weight".into(), det_tensor(vec![hidden, inter], 18, 0.25)),
            ("model.norm.weight".into(), ones_tensor(vec![hidden])),
        ];
        let refs: Vec<(&str, &HostTensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        write_safetensors(&dir.join("model.safetensors"), &refs).unwrap();
        dir
    }

    #[test]
    fn eval_ppl_matches_manual_log_softmax_single_and_sliding_windows() {
        let dir = build_tiny_qwen3_dir("exact");
        let backend = CpuMockBackend::new(DType::F32);
        let model = LoadedModel::load(&dir, &backend, &QuantConfig::default(), 64, false).unwrap();

        let tokens = vec![1u32, 5, 12, 3, 19, 7, 24, 2, 14, 9];
        let vocab = model.config().vocab_size;

        // 1) Single-window PPL vs independent manual log-softmax over `forward_with_layer_dumps`
        let rep_single = evaluate_perplexity(&model, &backend, &tokens, 32, 16).unwrap();
        assert_eq!(rep_single.tokens_evaluated, tokens.len() - 1);
        assert_eq!(rep_single.windows, 1);
        assert!(rep_single.ppl.is_finite() && rep_single.ppl > 0.0);

        let mut st = model.new_state(&backend, 32).unwrap();
        let dump = model.forward_with_layer_dumps(&backend, &tokens, &mut st).unwrap();
        let full_logits = dump.logits.to_f32_vec().unwrap();
        let mut manual_nll = 0.0f64;
        for pos in 0..(tokens.len() - 1) {
            let row = &full_logits[pos * vocab..(pos + 1) * vocab];
            let target = tokens[pos + 1] as usize;
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_exp: f64 = row.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
            let log_prob = (row[target] as f64) - (max_v + sum_exp.ln());
            manual_nll += -log_prob;
        }
        let manual_mean_nll = manual_nll / ((tokens.len() - 1) as f64);
        let manual_ppl = manual_mean_nll.exp();

        assert!(
            (rep_single.mean_nll - manual_mean_nll).abs() < 1e-6,
            "mean_nll mismatch: got {}, expected {}",
            rep_single.mean_nll,
            manual_mean_nll
        );
        assert!(
            (rep_single.ppl - manual_ppl).abs() < 1e-5,
            "ppl mismatch: got {}, expected {}",
            rep_single.ppl,
            manual_ppl
        );

        // 2) Sliding-window PPL (max_seq_len=5, stride=2) must score every target token 1..N exactly once
        let rep_slide = evaluate_perplexity(&model, &backend, &tokens, 5, 2).unwrap();
        assert_eq!(rep_slide.tokens_evaluated, tokens.len() - 1);
        assert!(rep_slide.windows >= 3);
        assert!(rep_slide.ppl.is_finite() && rep_slide.ppl > 0.0);

        // 3) Invalid inputs rejected cleanly
        assert!(evaluate_perplexity(&model, &backend, &[1], 5, 2).is_err());
        assert!(evaluate_perplexity(&model, &backend, &tokens, 5, 0).is_err());
        assert!(evaluate_perplexity(&model, &backend, &tokens, 5, 6).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
