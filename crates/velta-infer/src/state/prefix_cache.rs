use std::collections::{BTreeSet, HashMap};

use crate::core::backend::OpBackend;
use crate::core::tensor::HostTensor;
use crate::error::{InferError, InferResult};
use crate::primitives::ple_qwen4::Qwen4PleState;
use crate::state::{
    LayerKvCache, LayerState, ModelState, QsaIndexerSnapshot, DEFAULT_KV_BLOCK_SIZE,
};

/// Default token block granularity for content-addressed KV prefix hashing.
pub const DEFAULT_PREFIX_BLOCK_SIZE: usize = DEFAULT_KV_BLOCK_SIZE;

const FNV1A_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Compute one deterministic 64-bit FNV-1a chain step over a token slice.
#[inline]
pub fn fnv1a_chain_step(mut hash: u64, block_tokens: &[u32]) -> u64 {
    // Domain-separate block boundaries so `[a, b] | [c]` != `[a] | [b, c]`.
    hash ^= 0xFF;
    hash = hash.wrapping_mul(FNV1A_PRIME);
    for &tok in block_tokens {
        for b in tok.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV1A_PRIME);
        }
    }
    hash
}

/// Compute the deterministic 64-bit FNV-1a block-chain hash of `tokens` at `block_size` granularity.
pub fn fnv1a_block_chain_hash(tokens: &[u32], block_size: usize) -> u64 {
    let step = block_size.max(1);
    let mut hash = FNV1A_OFFSET_BASIS;
    for chunk in tokens.chunks(step) {
        hash = fnv1a_chain_step(hash, chunk);
    }
    hash
}

/// Host-side serializable snapshot of one layer's inference state (zero HBM retained in cache).
#[derive(Debug, Clone)]
pub enum LayerSnapshot {
    Kv {
        k_bnsd: HostTensor,
        v_bnsd: HostTensor,
        seq_len: usize,
    },
    Recurrent {
        conv_state: HostTensor,
        ssm_state: HostTensor,
        seq_len: usize,
    },
    Mamba2 {
        conv_state: HostTensor,
        ssm_state: HostTensor,
        seq_len: usize,
    },
    Qsa {
        k_bnsd: HostTensor,
        v_bnsd: HostTensor,
        seq_len: usize,
        indexer_keys: Vec<Vec<f32>>,
        micro_block_size: usize,
        qwen4_compressed_k: Vec<Vec<f32>>,
        qwen4_tail_k: Vec<Vec<f32>>,
        qwen4_tail_cos0: Option<Vec<f32>>,
        qwen4_tail_sin0: Option<Vec<f32>>,
    },
    Empty,
}

impl LayerSnapshot {
    pub fn byte_len(&self) -> usize {
        match self {
            LayerSnapshot::Kv { k_bnsd, v_bnsd, .. } => k_bnsd.byte_len() + v_bnsd.byte_len(),
            LayerSnapshot::Recurrent {
                conv_state,
                ssm_state,
                ..
            }
            | LayerSnapshot::Mamba2 {
                conv_state,
                ssm_state,
                ..
            } => conv_state.byte_len() + ssm_state.byte_len(),
            LayerSnapshot::Qsa {
                k_bnsd,
                v_bnsd,
                indexer_keys,
                qwen4_compressed_k,
                qwen4_tail_k,
                qwen4_tail_cos0,
                qwen4_tail_sin0,
                ..
            } => {
                let idx_bytes: usize = indexer_keys
                    .iter()
                    .chain(qwen4_compressed_k.iter())
                    .chain(qwen4_tail_k.iter())
                    .map(|k| std::mem::size_of_val(k.as_slice()))
                    .sum();
                let rope_bytes = qwen4_tail_cos0
                    .as_ref()
                    .map_or(0, |v| std::mem::size_of_val(v.as_slice()))
                    + qwen4_tail_sin0
                        .as_ref()
                        .map_or(0, |v| std::mem::size_of_val(v.as_slice()));
                k_bnsd.byte_len() + v_bnsd.byte_len() + idx_bytes + rope_bytes
            }
            LayerSnapshot::Empty => 0,
        }
    }
}

/// Complete host-side prefix snapshot across all layers of a `ModelState`.
///
/// Stores downloadable host copies of KV valid prefixes and/or recurrent/Mamba-2/QSA/PLE states so
/// cached prefixes hold zero device HBM and restore cleanly into any fresh request's `ModelState`.
#[derive(Debug, Clone)]
pub struct PrefixSnapshot {
    pub seq_len: usize,
    pub rope_delta: isize,
    pub layers: Vec<LayerSnapshot>,
    pub ple_states: Vec<Option<Qwen4PleState>>,
}

impl PrefixSnapshot {
    /// Capture a backend-safe host snapshot of `state`'s active prefix across all layers.
    pub fn capture_from_state(backend: &dyn OpBackend, state: &ModelState) -> InferResult<Self> {
        let mut layers = Vec::with_capacity(state.layers.len());
        for layer in &state.layers {
            match layer {
                LayerState::Kv(kv) => {
                    let seq_len = kv.seq_len();
                    let (k_bnsd, v_bnsd) = capture_kv_hosts(backend, kv)?;
                    layers.push(LayerSnapshot::Kv {
                        k_bnsd,
                        v_bnsd,
                        seq_len,
                    });
                }
                LayerState::Recurrent(rec) => {
                    layers.push(LayerSnapshot::Recurrent {
                        conv_state: backend.download(&rec.conv_state)?,
                        ssm_state: backend.download(&rec.ssm_state)?,
                        seq_len: rec.seq_len,
                    });
                }
                LayerState::Mamba2(m2) => {
                    layers.push(LayerSnapshot::Mamba2 {
                        conv_state: backend.download(&m2.conv_state)?,
                        ssm_state: backend.download(&m2.ssm_state)?,
                        seq_len: m2.seq_len,
                    });
                }
                LayerState::Qsa(qsa) => {
                    let seq_len = qsa.kv.seq_len();
                    let (k_bnsd, v_bnsd) = capture_kv_hosts(backend, &qsa.kv)?;
                    layers.push(LayerSnapshot::Qsa {
                        k_bnsd,
                        v_bnsd,
                        seq_len,
                        indexer_keys: qsa.indexer_keys.clone(),
                        micro_block_size: qsa.micro_block_size,
                        qwen4_compressed_k: qsa.qwen4_compressed_k.clone(),
                        qwen4_tail_k: qsa.qwen4_tail_k.clone(),
                        qwen4_tail_cos0: qsa.qwen4_tail_cos0.clone(),
                        qwen4_tail_sin0: qsa.qwen4_tail_sin0.clone(),
                    });
                }
                LayerState::Empty => layers.push(LayerSnapshot::Empty),
            }
        }
        Ok(Self {
            seq_len: state.seq_len(),
            rope_delta: state.rope_delta(),
            layers,
            ple_states: state.ple_states.clone(),
        })
    }

    /// Restore this cached prefix snapshot into `state` on `backend`, resetting any prior contents.
    ///
    /// Pre-validates all layer variants, tensor shapes, `seq_len` bounds, and QSA `micro_block_size`
    /// BEFORE mutating `state` so any validation error leaves `state` completely untouched.
    pub fn restore_into_state(
        &self,
        backend: &dyn OpBackend,
        state: &mut ModelState,
    ) -> InferResult<()> {
        if self.layers.len() != state.layers.len() {
            return Err(InferError::Shape(format!(
                "PrefixSnapshot layer count mismatch: snapshot={}, state={}",
                self.layers.len(),
                state.layers.len()
            )));
        }
        if self.seq_len > state.max_seq_len() {
            return Err(InferError::Runtime(format!(
                "PrefixSnapshot seq_len={} exceeds target ModelState max_seq_len={}",
                self.seq_len,
                state.max_seq_len()
            )));
        }

        // Pre-validation pass: reject any variant, shape, capacity, or QSA micro_block_size mismatch
        // BEFORE calling `state.reset(backend)` so failed restores never corrupt existing state.
        for (idx, (snap, layer)) in self.layers.iter().zip(state.layers.iter()).enumerate() {
            match (snap, layer) {
                (
                    LayerSnapshot::Kv {
                        k_bnsd,
                        v_bnsd,
                        seq_len,
                    },
                    LayerState::Kv(kv),
                ) => {
                    validate_kv_snapshot_shapes(kv, k_bnsd, v_bnsd, *seq_len, idx)?;
                }
                (
                    LayerSnapshot::Recurrent {
                        conv_state,
                        ssm_state,
                        ..
                    },
                    LayerState::Recurrent(rec),
                ) => {
                    if conv_state.shape.as_slice() != rec.conv_state.shape()
                        || ssm_state.shape.as_slice() != rec.ssm_state.shape()
                    {
                        return Err(InferError::Shape(format!(
                            "PrefixSnapshot Recurrent shape mismatch at layer {idx}"
                        )));
                    }
                }
                (
                    LayerSnapshot::Mamba2 {
                        conv_state,
                        ssm_state,
                        ..
                    },
                    LayerState::Mamba2(m2),
                ) => {
                    if conv_state.shape.as_slice() != m2.conv_state.shape()
                        || ssm_state.shape.as_slice() != m2.ssm_state.shape()
                    {
                        return Err(InferError::Shape(format!(
                            "PrefixSnapshot Mamba2 shape mismatch at layer {idx}"
                        )));
                    }
                }
                (
                    LayerSnapshot::Qsa {
                        k_bnsd,
                        v_bnsd,
                        seq_len,
                        micro_block_size,
                        ..
                    },
                    LayerState::Qsa(qsa),
                ) => {
                    if *micro_block_size != qsa.micro_block_size {
                        return Err(InferError::Shape(format!(
                            "PrefixSnapshot Qsa micro_block_size mismatch at layer {idx}: snapshot={micro_block_size}, state={}",
                            qsa.micro_block_size
                        )));
                    }
                    validate_kv_snapshot_shapes(&qsa.kv, k_bnsd, v_bnsd, *seq_len, idx)?;
                }
                (LayerSnapshot::Empty, LayerState::Empty) => {}
                _ => {
                    return Err(InferError::Runtime(format!(
                        "PrefixSnapshot layer variant mismatch at layer {idx}"
                    )));
                }
            }
        }

        if !self.ple_states.is_empty() && self.ple_states.len() != state.ple_states.len() {
            return Err(InferError::Shape(format!(
                "PrefixSnapshot ple_states len mismatch: snapshot={}, state={}",
                self.ple_states.len(),
                state.ple_states.len()
            )));
        }

        // Synchronize stream before overwriting any retained QSA device cache in-place.
        if state.layers.iter().any(|l| {
            matches!(
                l,
                LayerState::Qsa(qsa) if qsa.qwen4_comp_k_dev.is_some()
            )
        }) {
            backend.sync()?;
        }

        for (snap, layer) in self.layers.iter().zip(state.layers.iter_mut()) {
            match (snap, layer) {
                (
                    LayerSnapshot::Kv {
                        k_bnsd,
                        v_bnsd,
                        seq_len,
                    },
                    LayerState::Kv(kv),
                ) => {
                    kv.reset();
                    restore_kv_hosts(backend, kv, k_bnsd, v_bnsd, *seq_len)?;
                }
                (
                    LayerSnapshot::Recurrent {
                        conv_state,
                        ssm_state,
                        seq_len,
                    },
                    LayerState::Recurrent(rec),
                ) => {
                    let conv_cast = conv_state.cast_to(rec.conv_state.dtype())?;
                    let ssm_cast = ssm_state.cast_to(rec.ssm_state.dtype())?;
                    let new_conv = backend.upload(&conv_cast)?;
                    let new_ssm = backend.upload(&ssm_cast)?;
                    rec.conv_state = new_conv;
                    rec.ssm_state = new_ssm;
                    rec.seq_len = *seq_len;
                }
                (
                    LayerSnapshot::Mamba2 {
                        conv_state,
                        ssm_state,
                        seq_len,
                    },
                    LayerState::Mamba2(m2),
                ) => {
                    let conv_cast = conv_state.cast_to(m2.conv_state.dtype())?;
                    let ssm_cast = ssm_state.cast_to(m2.ssm_state.dtype())?;
                    let new_conv = backend.upload(&conv_cast)?;
                    let new_ssm = backend.upload(&ssm_cast)?;
                    m2.conv_state = new_conv;
                    m2.ssm_state = new_ssm;
                    m2.seq_len = *seq_len;
                }
                (
                    LayerSnapshot::Qsa {
                        k_bnsd,
                        v_bnsd,
                        seq_len,
                        indexer_keys,
                        qwen4_compressed_k,
                        qwen4_tail_k,
                        qwen4_tail_cos0,
                        qwen4_tail_sin0,
                        ..
                    },
                    LayerState::Qsa(qsa),
                ) => {
                    qsa.kv.reset();
                    restore_kv_hosts(backend, &mut qsa.kv, k_bnsd, v_bnsd, *seq_len)?;
                    qsa.restore_indexer(&QsaIndexerSnapshot {
                        indexer_keys: indexer_keys.clone(),
                        qwen4_compressed_k: qwen4_compressed_k.clone(),
                        qwen4_tail_k: qwen4_tail_k.clone(),
                        qwen4_tail_cos0: qwen4_tail_cos0.clone(),
                        qwen4_tail_sin0: qwen4_tail_sin0.clone(),
                    });
                }
                (LayerSnapshot::Empty, LayerState::Empty) => {}
                _ => unreachable!("pre-validated all snapshot/layer variants"),
            }
        }
        if !self.ple_states.is_empty() {
            state.ple_states = self.ple_states.clone();
        } else {
            for ple in state.ple_states.iter_mut().flatten() {
                ple.reset();
            }
        }
        state.set_token_history(Vec::new());
        state.set_seq_len(self.seq_len);
        state.set_rope_delta(self.rope_delta);
        Ok(())
    }

    pub fn byte_len(&self) -> usize {
        let layer_bytes: usize = self.layers.iter().map(LayerSnapshot::byte_len).sum();
        let ple_bytes: usize = self
            .ple_states
            .iter()
            .flatten()
            .map(Qwen4PleState::byte_len)
            .sum();
        layer_bytes + ple_bytes
    }
}

fn capture_kv_hosts(
    backend: &dyn OpBackend,
    kv: &LayerKvCache,
) -> InferResult<(HostTensor, HostTensor)> {
    let seq_len = kv.seq_len();
    if seq_len == 0 {
        let dtype = kv.compute_dtype();
        let shape = vec![1, kv.num_kv_heads(), 0, kv.head_dim()];
        return Ok((
            HostTensor::zeros(shape.clone(), dtype),
            HostTensor::zeros(shape, dtype),
        ));
    }
    let (k_dev, v_dev) = kv.slice_valid_prefix_bnsd(backend)?;
    Ok((backend.download(&k_dev)?, backend.download(&v_dev)?))
}

fn validate_kv_snapshot_shapes(
    kv: &LayerKvCache,
    k_bnsd: &HostTensor,
    v_bnsd: &HostTensor,
    seq_len: usize,
    layer_idx: usize,
) -> InferResult<()> {
    if seq_len > kv.max_seq_len() {
        return Err(InferError::Runtime(format!(
            "PrefixSnapshot KV seq_len={seq_len} exceeds layer {layer_idx} max_seq_len={}",
            kv.max_seq_len()
        )));
    }
    let expected = [1, kv.num_kv_heads(), seq_len, kv.head_dim()];
    if k_bnsd.shape.as_slice() != expected || v_bnsd.shape.as_slice() != expected {
        return Err(InferError::Shape(format!(
            "PrefixSnapshot KV shape mismatch at layer {layer_idx}: expected {expected:?}, got K={:?} V={:?}",
            k_bnsd.shape, v_bnsd.shape
        )));
    }
    Ok(())
}

fn restore_kv_hosts(
    backend: &dyn OpBackend,
    kv: &mut LayerKvCache,
    k_bnsd: &HostTensor,
    v_bnsd: &HostTensor,
    seq_len: usize,
) -> InferResult<()> {
    validate_kv_snapshot_shapes(kv, k_bnsd, v_bnsd, seq_len, 0)?;
    if seq_len == 0 {
        kv.reset();
        return Ok(());
    }
    let target_dtype = kv.compute_dtype();
    let k_cast = k_bnsd.cast_to(target_dtype)?;
    let v_cast = v_bnsd.cast_to(target_dtype)?;
    let k_dev = backend.upload(&k_cast)?;
    let v_dev = backend.upload(&v_cast)?;

    match kv {
        LayerKvCache::Contiguous(c) => {
            c.append(backend, &k_dev, &v_dev)?;
        }
        LayerKvCache::Paged(p) => {
            let k_bsnd = backend.transpose_bnsd_to_bsnd(&k_dev)?;
            let v_bsnd = backend.transpose_bnsd_to_bsnd(&v_dev)?;
            p.append_bsnd(backend, &k_bsnd, &v_bsnd)?;
        }
        LayerKvCache::QuantizedPaged(qp) => {
            let k_bsnd = backend.transpose_bnsd_to_bsnd(&k_dev)?;
            let v_bsnd = backend.transpose_bnsd_to_bsnd(&v_dev)?;
            qp.append_bsnd(backend, &k_bsnd, &v_bsnd)?;
        }
    }
    Ok(())
}

/// Runtime telemetry counters for `PrefixCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub cached_bytes: usize,
}

struct CacheEntry {
    id: u64,
    hash: u64,
    tokens: Vec<u32>,
    snapshot: PrefixSnapshot,
    byte_len: usize,
    last_used: u64,
}

/// Content-addressed LRU KV/state prefix cache keyed by deterministic 64-bit FNV-1a block-chain
/// hashes with exact `tokens: Vec<u32>` verification (zero hash-collision risk).
pub struct PrefixCache {
    block_size: usize,
    max_entries: usize,
    max_bytes: usize,
    entries: HashMap<u64, CacheEntry>,
    buckets: HashMap<u64, Vec<u64>>,
    /// Distinct cached prefix lengths for exact descending longest-prefix probes.
    cached_lengths: BTreeSet<usize>,
    cached_bytes: usize,
    next_id: u64,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl PrefixCache {
    pub fn new(block_size: usize, max_entries: usize, max_bytes: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            max_entries,
            max_bytes,
            entries: HashMap::new(),
            buckets: HashMap::new(),
            cached_lengths: BTreeSet::new(),
            cached_bytes: 0,
            next_id: 1,
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(DEFAULT_PREFIX_BLOCK_SIZE, 64, 256 * 1024 * 1024)
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn entry_byte_len(tokens: &[u32], snapshot: &PrefixSnapshot) -> usize {
        snapshot.byte_len() + std::mem::size_of_val(tokens)
    }

    /// Insert a cached prefix snapshot for `tokens`.
    ///
    /// Returns `false` (leaving cache unchanged) if `tokens` is empty, `max_entries == 0`,
    /// or the entry alone exceeds `max_bytes`.
    pub fn insert(&mut self, tokens: Vec<u32>, snapshot: PrefixSnapshot) -> bool {
        let hash = fnv1a_block_chain_hash(&tokens, self.block_size);
        self.insert_with_hash(tokens, snapshot, hash)
    }

    fn insert_with_hash(
        &mut self,
        tokens: Vec<u32>,
        snapshot: PrefixSnapshot,
        hash: u64,
    ) -> bool {
        if tokens.is_empty() || snapshot.seq_len != tokens.len() || self.max_entries == 0 {
            return false;
        }
        let byte_len = Self::entry_byte_len(&tokens, &snapshot);
        if byte_len > self.max_bytes {
            return false;
        }

        // If exact token sequence already exists under this hash bucket, remove old version first.
        if let Some(existing_id) = self.find_exact_id(hash, &tokens) {
            self.remove_entry(existing_id);
        }

        // Evict least-recently-used entries until both `max_entries` and `max_bytes` budgets fit.
        while self.entries.len() >= self.max_entries
            || self.cached_bytes.saturating_add(byte_len) > self.max_bytes
        {
            if !self.evict_lru() {
                return false;
            }
        }

        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let now = self.tick();
        let len = tokens.len();

        self.buckets.entry(hash).or_default().push(id);
        self.cached_lengths.insert(len);
        self.cached_bytes += byte_len;
        self.entries.insert(
            id,
            CacheEntry {
                id,
                hash,
                tokens,
                snapshot,
                byte_len,
                last_used: now,
            },
        );
        true
    }

    fn find_exact_id(&self, hash: u64, prefix: &[u32]) -> Option<u64> {
        let ids = self.buckets.get(&hash)?;
        ids.iter().copied().find(|id| {
            self.entries
                .get(id)
                .is_some_and(|entry| entry.tokens.as_slice() == prefix)
        })
    }

    fn remove_entry(&mut self, id: u64) -> bool {
        let Some(entry) = self.entries.remove(&id) else {
            return false;
        };
        self.cached_bytes = self.cached_bytes.saturating_sub(entry.byte_len);
        if let Some(bucket) = self.buckets.get_mut(&entry.hash) {
            bucket.retain(|&eid| eid != id);
            if bucket.is_empty() {
                self.buckets.remove(&entry.hash);
            }
        }
        let len = entry.tokens.len();
        if !self.entries.values().any(|e| e.tokens.len() == len) {
            self.cached_lengths.remove(&len);
        }
        true
    }

    fn evict_lru(&mut self) -> bool {
        let Some(victim_id) = self
            .entries
            .values()
            .min_by_key(|e| (e.last_used, e.id))
            .map(|e| e.id)
        else {
            return false;
        };
        self.remove_entry(victim_id)
    }

    /// Find the longest cached prefix strictly shorter than `tokens.len()` (guaranteeing at least
    /// 1 token remains for prefill logits), verified by exact token equality.
    pub fn match_longest(&mut self, tokens: &[u32]) -> Option<(usize, &PrefixSnapshot)> {
        if tokens.len() <= 1 || self.entries.is_empty() {
            self.misses += 1;
            return None;
        }

        // Probe distinct cached lengths `< tokens.len()` in descending order.
        let candidate_lens: Vec<usize> = self
            .cached_lengths
            .range(..tokens.len())
            .rev()
            .copied()
            .collect();

        let mut matched_id: Option<(usize, u64)> = None;
        for len in candidate_lens {
            let prefix = &tokens[..len];
            let hash = fnv1a_block_chain_hash(prefix, self.block_size);
            if let Some(id) = self.find_exact_id(hash, prefix) {
                matched_id = Some((len, id));
                break;
            }
        }

        match matched_id {
            Some((len, id)) => {
                self.hits += 1;
                let now = self.tick();
                let entry = self.entries.get_mut(&id)?;
                entry.last_used = now;
                Some((len, &entry.snapshot))
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            hits: self.hits,
            misses: self.misses,
            entries: self.entries.len(),
            cached_bytes: self.cached_bytes,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.buckets.clear();
        self.cached_lengths.clear();
        self.cached_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{cosine_similarity, max_abs_err, DType};
    use crate::state::{
        KvCacheMode, LayerKvCache, LayerState, Mamba2State, ModelState, QsaState, RecurrentState,
    };

    fn det_vals(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64);
            out.push(((u as f32) * 2.0 - 1.0) * 0.5);
        }
        out
    }

    fn dummy_snapshot(seq_len: usize, payload_elems: usize) -> PrefixSnapshot {
        let k = HostTensor::zeros(vec![1, 1, seq_len, payload_elems], DType::F32);
        let v = HostTensor::zeros(vec![1, 1, seq_len, payload_elems], DType::F32);
        PrefixSnapshot {
            seq_len,
            rope_delta: 0,
            layers: vec![LayerSnapshot::Kv {
                k_bnsd: k,
                v_bnsd: v,
                seq_len,
            }],
            ple_states: vec![None],
        }
    }

    #[test]
    fn longest_prefix_match_strictly_shorter_than_query_and_stats() {
        let mut cache = PrefixCache::new(4, 16, 1024 * 1024);
        assert!(cache.insert(vec![1, 2, 3, 4], dummy_snapshot(4, 2)));
        assert!(cache.insert(vec![1, 2, 3, 4, 5, 6, 7, 8], dummy_snapshot(8, 2)));

        // Query of length 10 sharing first 8 tokens hits 8-token snapshot (2 tokens left for prefill).
        let (len, snap) = cache.match_longest(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).unwrap();
        assert_eq!(len, 8);
        assert_eq!(snap.seq_len, 8);

        // Query of length 8 matching exact cached sequence MUST fall back to strictly shorter 4-token prefix
        // so at least 1 token remains for prefill logits!
        let (len2, snap2) = cache.match_longest(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(len2, 4);
        assert_eq!(snap2.seq_len, 4);

        // Disjoint prompt misses.
        assert!(cache.match_longest(&[99, 98, 97, 96, 95]).is_none());

        let st = cache.stats();
        assert_eq!(st.hits, 2);
        assert_eq!(st.misses, 1);
        assert_eq!(st.entries, 2);
        assert!(st.cached_bytes > 0);
    }

    #[test]
    fn lru_eviction_under_byte_cap_keeps_recently_matched_entry() {
        let snap = dummy_snapshot(4, 4); // 2 * 4 * 4 * 4 = 128 bytes + 16 token bytes = 144 bytes
        let single_bytes = PrefixCache::entry_byte_len(&[1, 2, 3, 4], &snap);
        let mut cache = PrefixCache::new(4, 10, single_bytes * 2);

        assert!(cache.insert(vec![1, 2, 3, 4], snap.clone()));
        assert!(cache.insert(vec![10, 20, 30, 40], snap.clone()));
        assert_eq!(cache.stats().entries, 2);

        // Touch `[1,2,3,4]` so `[10,20,30,40]` becomes the LRU victim.
        assert!(cache.match_longest(&[1, 2, 3, 4, 5]).is_some());

        // Inserting a 3rd entry exceeds `max_bytes = 2 * single_bytes` -> evicts `[10,20,30,40]`.
        assert!(cache.insert(vec![50, 60, 70, 80], snap));
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(cache.stats().cached_bytes, single_bytes * 2);
        assert!(cache.match_longest(&[10, 20, 30, 40, 41]).is_none());
        assert!(cache.match_longest(&[1, 2, 3, 4, 9]).is_some());
        assert!(cache.match_longest(&[50, 60, 70, 80, 81]).is_some());
    }

    #[test]
    fn forced_hash_collision_returns_only_exact_token_match() {
        let mut cache = PrefixCache::new(4, 16, 1024 * 1024);
        let tokens_a = vec![1, 2, 3, 4];
        let tokens_b = vec![9, 8, 7, 6];
        let real_hash_a = fnv1a_block_chain_hash(&tokens_a, 4);

        // Force both sequences into the exact same 64-bit hash bucket.
        assert!(cache.insert_with_hash(tokens_a.clone(), dummy_snapshot(4, 2), real_hash_a));
        assert!(cache.insert_with_hash(tokens_b.clone(), dummy_snapshot(4, 3), real_hash_a));

        // Query matching `tokens_a` gets `tokens_a`'s exact snapshot (payload_elems=2).
        let (len, snap) = cache.match_longest(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(len, 4);
        match &snap.layers[0] {
            LayerSnapshot::Kv { k_bnsd, .. } => assert_eq!(k_bnsd.shape[3], 2),
            _ => panic!("expected Kv snapshot"),
        }

        // Unrelated sequence sharing the forced hash bucket must NOT match either entry!
        assert!(cache.find_exact_id(real_hash_a, &[7, 7, 7, 7]).is_none());
    }

    #[test]
    fn restored_cached_prefix_is_bit_exact_vs_cold_full_prefill() {
        let b = CpuMockBackend::new(DType::F32);
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 8usize;
        let max_seq = 32usize;
        let scale = 1.0 / (head_dim as f64).sqrt();

        let make_state = || {
            ModelState::new(
                vec![
                    LayerState::Kv(
                        LayerKvCache::new(
                            &b,
                            num_kv_heads,
                            max_seq,
                            head_dim,
                            DType::F32,
                            KvCacheMode::Paged { block_size: 4 },
                        )
                        .unwrap(),
                    ),
                    LayerState::Recurrent(
                        RecurrentState::new(&b, 8, 4, 2, 4, 4, DType::F32).unwrap(),
                    ),
                    LayerState::Mamba2(Mamba2State::new(&b, 8, 4, 2, 4, 4, DType::F32).unwrap()),
                    LayerState::Qsa(
                        QsaState::new(
                            LayerKvCache::new(
                                &b,
                                num_kv_heads,
                                max_seq,
                                head_dim,
                                DType::F32,
                                KvCacheMode::Contiguous,
                            )
                            .unwrap(),
                            4,
                        )
                        .unwrap(),
                    ),
                    LayerState::Empty,
                ],
                max_seq,
            )
        };

        let prefix_len = 8usize;
        let suffix_len = 3usize;
        let total_len = prefix_len + suffix_len;

        let k_all_vals = det_vals(total_len * num_kv_heads * head_dim, 11);
        let v_all_vals = det_vals(total_len * num_kv_heads * head_dim, 22);
        let q_last_vals = det_vals(num_heads * head_dim, 33);

        let k_pre_bsnd = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, prefix_len, num_kv_heads, head_dim],
                    &k_all_vals[..prefix_len * num_kv_heads * head_dim],
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let v_pre_bsnd = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, prefix_len, num_kv_heads, head_dim],
                    &v_all_vals[..prefix_len * num_kv_heads * head_dim],
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let k_suf_bsnd = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, suffix_len, num_kv_heads, head_dim],
                    &k_all_vals[prefix_len * num_kv_heads * head_dim..],
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let v_suf_bsnd = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, suffix_len, num_kv_heads, head_dim],
                    &v_all_vals[prefix_len * num_kv_heads * head_dim..],
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let k_all_bsnd = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, total_len, num_kv_heads, head_dim],
                    &k_all_vals,
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let v_all_bsnd = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, total_len, num_kv_heads, head_dim],
                    &v_all_vals,
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();

        // Populate prefix state (layer 0 Paged KV, layer 1 Recurrent, layer 2 Mamba2, layer 3 QSA)
        let mut src_state = make_state();
        match src_state.layer_mut(0).unwrap().as_kv_mut().unwrap() {
            LayerKvCache::Paged(pkv) => {
                pkv.append_bsnd(&b, &k_pre_bsnd, &v_pre_bsnd).unwrap();
            }
            _ => unreachable!(),
        }
        {
            let rec = src_state.layer_mut(1).unwrap().as_recurrent_mut().unwrap();
            rec.conv_state = b
                .upload(&HostTensor::from_f32(vec![1, 3, 8], &det_vals(24, 44), DType::F32).unwrap())
                .unwrap();
            rec.ssm_state = b
                .upload(
                    &HostTensor::from_f32(vec![1, 2, 4, 4], &det_vals(32, 55), DType::F32).unwrap(),
                )
                .unwrap();
            rec.seq_len = prefix_len;
        }
        {
            let m2 = src_state.layer_mut(2).unwrap().as_mamba2_mut().unwrap();
            m2.conv_state = b
                .upload(&HostTensor::from_f32(vec![1, 3, 8], &det_vals(24, 66), DType::F32).unwrap())
                .unwrap();
            m2.ssm_state = b
                .upload(
                    &HostTensor::from_f32(vec![1, 2, 4, 4], &det_vals(32, 77), DType::F32).unwrap(),
                )
                .unwrap();
            m2.seq_len = prefix_len;
        }
        {
            let qsa = src_state.layer_mut(3).unwrap().as_qsa_mut().unwrap();
            let k_bnsd = b.transpose_bsnd_to_bnsd(&k_pre_bsnd).unwrap();
            let v_bnsd = b.transpose_bsnd_to_bnsd(&v_pre_bsnd).unwrap();
            match &mut qsa.kv {
                LayerKvCache::Contiguous(c) => {
                    c.append(&b, &k_bnsd, &v_bnsd).unwrap();
                }
                _ => unreachable!(),
            }
            qsa.push_indexer_key(vec![0.1, 0.2, 0.3, 0.4]);
            qsa.push_indexer_key(vec![0.5, 0.6, 0.7, 0.8]);
        }
        src_state.advance_seq_len(prefix_len);

        // Cache snapshot for prefix tokens [10..18]
        let mut cache = PrefixCache::new(4, 8, 1024 * 1024);
        let prefix_tokens: Vec<u32> = (10..18).collect();
        let snap = PrefixSnapshot::capture_from_state(&b, &src_state).unwrap();
        assert!(cache.insert(prefix_tokens, snap));

        // Restore into a fresh ModelState on cache hit for full query [10..21]
        let full_query: Vec<u32> = (10..21).collect();
        let (matched_len, hit_snap) = cache.match_longest(&full_query).unwrap();
        assert_eq!(matched_len, prefix_len);
        let mut warm_state = make_state();
        hit_snap.restore_into_state(&b, &mut warm_state).unwrap();
        assert_eq!(warm_state.seq_len(), prefix_len);

        // Append suffix on warm state vs cold full prefill on cold state
        let mut cold_state = make_state();
        match warm_state.layer_mut(0).unwrap().as_kv_mut().unwrap() {
            LayerKvCache::Paged(pkv) => {
                pkv.append_bsnd(&b, &k_suf_bsnd, &v_suf_bsnd).unwrap();
            }
            _ => unreachable!(),
        }
        match cold_state.layer_mut(0).unwrap().as_kv_mut().unwrap() {
            LayerKvCache::Paged(pkv) => {
                pkv.append_bsnd(&b, &k_all_bsnd, &v_all_bsnd).unwrap();
            }
            _ => unreachable!(),
        }

        let q1_bsnd = b
            .upload(&HostTensor::from_f32(vec![1, 1, num_heads, head_dim], &q_last_vals, DType::F32).unwrap())
            .unwrap();
        let out_warm = match warm_state.layer_mut(0).unwrap().as_kv_mut().unwrap() {
            LayerKvCache::Paged(pkv) => b
                .gqa_attention_decode_paged(
                    &q1_bsnd,
                    &pkv.k_pool,
                    &pkv.v_pool,
                    &pkv.block_table,
                    pkv.block_size,
                    num_heads,
                    num_kv_heads,
                    total_len,
                    scale,
                )
                .unwrap(),
            _ => unreachable!(),
        };
        let out_cold = match cold_state.layer_mut(0).unwrap().as_kv_mut().unwrap() {
            LayerKvCache::Paged(pkv) => b
                .gqa_attention_decode_paged(
                    &q1_bsnd,
                    &pkv.k_pool,
                    &pkv.v_pool,
                    &pkv.block_table,
                    pkv.block_size,
                    num_heads,
                    num_kv_heads,
                    total_len,
                    scale,
                )
                .unwrap(),
            _ => unreachable!(),
        };

        let vw = b.download(&out_warm).unwrap().to_f32_vec().unwrap();
        let vc = b.download(&out_cold).unwrap().to_f32_vec().unwrap();
        assert!(cosine_similarity(&vw, &vc) > 0.999999);
        assert_eq!(max_abs_err(&vw, &vc), 0.0, "restored KV must be bit-exact!");

        // Verify Recurrent, Mamba2, and QSA indexer keys restored bit-exact too
        let src_rec = src_state.layer_mut(1).unwrap().as_recurrent_mut().unwrap();
        let warm_rec = warm_state.layer_mut(1).unwrap().as_recurrent_mut().unwrap();
        assert_eq!(
            b.download(&src_rec.ssm_state).unwrap().data,
            b.download(&warm_rec.ssm_state).unwrap().data
        );
        let src_m2 = src_state.layer_mut(2).unwrap().as_mamba2_mut().unwrap();
        let warm_m2 = warm_state.layer_mut(2).unwrap().as_mamba2_mut().unwrap();
        assert_eq!(
            b.download(&src_m2.ssm_state).unwrap().data,
            b.download(&warm_m2.ssm_state).unwrap().data
        );
        // Verify PrefixSnapshot::restore_into_state preserves any pre-allocated QSA
        // `qwen4_comp_k_dev` slab while resetting `qwen4_comp_k_dev_len == 0` and re-uploading
        // restored rows accurately.
        {
            let src_qsa = src_state.layer_mut(3).unwrap().as_qsa_mut().unwrap();
            src_qsa.qwen4_compressed_k = vec![vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]];
        }
        let qsa_snap = PrefixSnapshot::capture_from_state(&b, &src_state).unwrap();
        {
            let warm_qsa = warm_state.layer_mut(3).unwrap().as_qsa_mut().unwrap();
            warm_qsa.qwen4_compressed_k = vec![vec![9.0, 9.0, 9.0, 9.0]];
            let _ = warm_qsa.sync_qwen4_comp_k_dev(&b, 4, DType::F32).unwrap();
            assert!(warm_qsa.qwen4_comp_k_dev.is_some());
            assert_eq!(warm_qsa.qwen4_comp_k_dev_len, 1);
        }
        qsa_snap.restore_into_state(&b, &mut warm_state).unwrap();
        let warm_qsa = warm_state.layer_mut(3).unwrap().as_qsa_mut().unwrap();
        assert_eq!(warm_qsa.indexer_keys.len(), 2);
        assert_eq!(warm_qsa.indexer_keys[1], vec![0.5, 0.6, 0.7, 0.8]);
        assert!(warm_qsa.qwen4_comp_k_dev.is_some());
        assert_eq!(warm_qsa.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[256, 4]);
        assert_eq!(warm_qsa.qwen4_comp_k_dev_len, 0);
        let synced = warm_qsa
            .sync_qwen4_comp_k_dev(&b, 4, DType::F32)
            .unwrap()
            .unwrap();
        assert_eq!(warm_qsa.qwen4_comp_k_dev_len, 2);
        assert_eq!(
            b.download(&synced).unwrap().to_f32_vec().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }

    #[test]
    fn restore_into_state_prevalidates_and_leaves_target_untouched_on_error() {
        let b = CpuMockBackend::new(DType::F32);
        let max_seq = 16usize;

        let mut qsa = QsaState::new(
            LayerKvCache::new(&b, 2, max_seq, 8, DType::F32, KvCacheMode::Contiguous).unwrap(),
            4,
        )
        .unwrap();
        let k2 = b.zeros(&[1, 2, 2, 8], DType::F32).unwrap();
        let v2 = b.zeros(&[1, 2, 2, 8], DType::F32).unwrap();
        match &mut qsa.kv {
            LayerKvCache::Contiguous(c) => {
                c.append(&b, &k2, &v2).unwrap();
            }
            _ => unreachable!(),
        }
        qsa.push_indexer_key(vec![4.2, 1.3]);

        let mut target = ModelState::new(
            vec![
                LayerState::Kv(
                    LayerKvCache::new(&b, 2, max_seq, 8, DType::F32, KvCacheMode::Contiguous)
                        .unwrap(),
                ),
                LayerState::Qsa(qsa),
            ],
            max_seq,
        );
        match target.layer_mut(0).unwrap().as_kv_mut().unwrap() {
            LayerKvCache::Contiguous(c) => {
                c.append(&b, &k2, &v2).unwrap();
            }
            _ => unreachable!(),
        }
        target.advance_seq_len(2);
        target.record_tokens(&[11, 22]);

        // Mismatched Qsa micro_block_size (8 != 4) at layer 1 must fail BEFORE mutating layer 0 or target!
        let bad_micro_snap = PrefixSnapshot {
            seq_len: 3,
            rope_delta: 0,
            layers: vec![
                LayerSnapshot::Kv {
                    k_bnsd: HostTensor::zeros(vec![1, 2, 3, 8], DType::F32),
                    v_bnsd: HostTensor::zeros(vec![1, 2, 3, 8], DType::F32),
                    seq_len: 3,
                },
                LayerSnapshot::Qsa {
                    k_bnsd: HostTensor::zeros(vec![1, 2, 3, 8], DType::F32),
                    v_bnsd: HostTensor::zeros(vec![1, 2, 3, 8], DType::F32),
                    seq_len: 3,
                    indexer_keys: vec![vec![9.9]],
                    micro_block_size: 8,
                    qwen4_compressed_k: Vec::new(),
                    qwen4_tail_k: Vec::new(),
                    qwen4_tail_cos0: None,
                    qwen4_tail_sin0: None,
                },
            ],
            ple_states: vec![None, None],
        };
        assert!(bad_micro_snap.restore_into_state(&b, &mut target).is_err());

        // Bad KV shape at layer 1 must also fail atomically without touching target!
        let bad_shape_snap = PrefixSnapshot {
            seq_len: 3,
            rope_delta: 0,
            layers: vec![
                LayerSnapshot::Kv {
                    k_bnsd: HostTensor::zeros(vec![1, 2, 3, 8], DType::F32),
                    v_bnsd: HostTensor::zeros(vec![1, 2, 3, 8], DType::F32),
                    seq_len: 3,
                },
                LayerSnapshot::Qsa {
                    k_bnsd: HostTensor::zeros(vec![1, 2, 5, 8], DType::F32), // 5 != seq_len(3)
                    v_bnsd: HostTensor::zeros(vec![1, 2, 3, 8], DType::F32),
                    seq_len: 3,
                    indexer_keys: vec![],
                    micro_block_size: 4,
                    qwen4_compressed_k: Vec::new(),
                    qwen4_tail_k: Vec::new(),
                    qwen4_tail_cos0: None,
                    qwen4_tail_sin0: None,
                },
            ],
            ple_states: vec![None, None],
        };
        assert!(bad_shape_snap.restore_into_state(&b, &mut target).is_err());

        // Target state MUST remain completely intact!
        assert_eq!(target.seq_len(), 2);
        assert_eq!(target.token_history(), &[11, 22]);
        assert_eq!(target.layer_mut(0).unwrap().as_kv_mut().unwrap().seq_len(), 2);
        let qsa_after = target.layer_mut(1).unwrap().as_qsa_mut().unwrap();
        assert_eq!(qsa_after.kv.seq_len(), 2);
        assert_eq!(qsa_after.indexer_keys, vec![vec![4.2, 1.3]]);
    }
}
