use std::collections::HashSet;

/// Sampling configuration for autoregressive token generation.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

/// Deterministic token sampler supporting greedy argmax, temperature, top-k, top-p,
/// and deduplicated repetition penalty.
pub struct Sampler {
    params: SamplingParams,
    rng_state: u64,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = if params.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            params.seed
        };
        Self {
            params,
            rng_state: seed,
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (v as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let mut scores = logits.to_vec();

        // Deduplicated repetition penalty (Keskar et al., CTRL): each unique token in
        // history is penalized exactly once regardless of how many times it occurred.
        if (self.params.repetition_penalty - 1.0).abs() > 1e-6 && !history.is_empty() {
            let rp = self.params.repetition_penalty;
            let unique_tokens: HashSet<u32> = history.iter().copied().collect();
            for tok in unique_tokens {
                if let Some(s) = scores.get_mut(tok as usize) {
                    if *s > 0.0 {
                        *s /= rp;
                    } else {
                        *s *= rp;
                    }
                }
            }
        }

        // Greedy fast path
        if self.params.temperature <= 0.0 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in scores.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        let inv_t = 1.0 / self.params.temperature;
        let mut indexed: Vec<(usize, f32)> = scores
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_t))
            .collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        if self.params.top_k > 0 && self.params.top_k < indexed.len() {
            indexed.truncate(self.params.top_k);
        }

        let max_v = indexed[0].1;
        let mut probs: Vec<(usize, f32)> = indexed
            .iter()
            .map(|&(i, v)| (i, (v - max_v).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
        if sum <= 0.0 || !sum.is_finite() {
            return probs[0].0 as u32;
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }

        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &probs {
                cum += p;
                keep += 1;
                if cum >= self.params.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
            let renorm: f32 = probs.iter().map(|&(_, p)| p).sum();
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }

        let r = self.next_f32();
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if r < acc {
                return id as u32;
            }
        }
        probs.last().map_or(0, |&(id, _)| id as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_greedy_dedup_repetition_penalty_and_determinism() {
        let logits = vec![-1.0, 0.5, 4.0, 2.5, 0.1];
        let mut greedy = Sampler::new(SamplingParams::default());
        assert_eq!(greedy.sample(&logits, &[]), 2);

        // With rp=1.5: 4.0 / 1.5 = 2.666 > 2.5, so token 2 STILL wins ONCE penalized —
        // even if token 2 appeared 5 times in history (deduplicated, NOT 4.0 / 1.5^5 = 0.526)!
        let mut rp = Sampler::new(SamplingParams {
            temperature: 0.0,
            repetition_penalty: 1.5,
            ..Default::default()
        });
        assert_eq!(rp.sample(&logits, &[2]), 2);
        assert_eq!(rp.sample(&logits, &[2, 2, 2, 2, 2]), 2);

        // With rp=2.0: 4.0 / 2.0 = 2.0 < 2.5, so token 3 wins
        let mut rp2 = Sampler::new(SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..Default::default()
        });
        assert_eq!(rp2.sample(&logits, &[2, 2, 2]), 3);

        // Determinism with same seed
        let p = SamplingParams {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.9,
            repetition_penalty: 1.0,
            seed: 12345,
        };
        let mut s1 = Sampler::new(p.clone());
        let mut s2 = Sampler::new(p);
        for _ in 0..20 {
            assert_eq!(s1.sample(&logits, &[]), s2.sample(&logits, &[]));
        }
    }
}
