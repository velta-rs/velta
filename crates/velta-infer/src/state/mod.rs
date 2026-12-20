use crate::core::backend::{BackendTensor, OpBackend};
use crate::core::tensor::DType;
use crate::error::{InferError, InferResult};

/// Default tokens per KV page block (matches CANN 9.2.1 PagedAttention `blockSize = 64`).
pub const DEFAULT_KV_BLOCK_SIZE: usize = 64;

/// Initial physical blocks allocated per layer for `PagedKvCache` before lazy geometric growth.
const INITIAL_PAGED_POOL_BLOCKS: usize = 2;

/// KV cache allocation policy for full-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheMode {
    #[default]
    Contiguous,
    Paged {
        block_size: usize,
    },
}

/// Pre-allocated BNSD KV cache `[1, num_kv_heads, max_seq_len, head_dim]` for a full-attention layer.
pub struct KvCache {
    pub k: BackendTensor,
    pub v: BackendTensor,
    pub num_kv_heads: usize,
    pub max_seq_len: usize,
    pub head_dim: usize,
    pub seq_len: usize,
}

impl KvCache {
    pub fn new(
        backend: &dyn OpBackend,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        dtype: DType,
    ) -> InferResult<Self> {
        let shape = [1, num_kv_heads, max_seq_len, head_dim];
        let k = backend.zeros(&shape, dtype)?;
        let v = backend.zeros(&shape, dtype)?;
        Ok(Self {
            k,
            v,
            num_kv_heads,
            max_seq_len,
            head_dim,
            seq_len: 0,
        })
    }

    /// Append `[1, num_kv_heads, new_len, head_dim]` K/V projections at current `seq_len`.
    pub fn append(
        &mut self,
        backend: &dyn OpBackend,
        k_new_bnsd: &BackendTensor,
        v_new_bnsd: &BackendTensor,
    ) -> InferResult<usize> {
        let new_len = k_new_bnsd.shape()[2];
        if self.seq_len + new_len > self.max_seq_len {
            return Err(InferError::Runtime(format!(
                "KV cache overflow: seq_len={} + new_len={} > max_seq_len={}",
                self.seq_len, new_len, self.max_seq_len
            )));
        }
        backend.copy_kv_cache_slot(&self.k, k_new_bnsd, self.seq_len)?;
        backend.copy_kv_cache_slot(&self.v, v_new_bnsd, self.seq_len)?;
        self.seq_len += new_len;
        Ok(self.seq_len)
    }

    /// Extract a contiguous `[1, num_kv_heads, seq_len, head_dim]` view/copy for multi-turn prefill.
    pub fn slice_valid_prefix(
        &self,
        backend: &dyn OpBackend,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let len = self.seq_len;
        let out_shape = [1, self.num_kv_heads, len, self.head_dim];
        let k_out = backend.alloc(&out_shape, self.k.dtype())?;
        let v_out = backend.alloc(&out_shape, self.v.dtype())?;
        for h in 0..self.num_kv_heads {
            let src_off = h * self.max_seq_len * self.head_dim;
            let dst_off = h * len * self.head_dim;
            backend.copy_slice(&k_out, dst_off, &self.k, src_off, len * self.head_dim)?;
            backend.copy_slice(&v_out, dst_off, &self.v, src_off, len * self.head_dim)?;
        }
        Ok((k_out, v_out))
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}

/// On-demand block-allocated PagedAttention KV cache storing physical pages in canonical
/// Ascend/vLLM layout `[pool_blocks, block_size, num_kv_heads, head_dim]`.
///
/// Allocates only `<= 2` initial blocks (e.g. 128 tokens -> `< 2 MiB` per layer even for
/// `--max-seq-len 65536`) and grows the physical pool geometrically (`2x`) on demand ONLY as
/// `seq_len` crosses allocated block capacity, calling `backend.sync()` before freeing old pools.
pub struct PagedKvCache {
    pub k_pool: BackendTensor,
    pub v_pool: BackendTensor,
    pub block_table: Vec<i32>,
    pub block_size: usize,
    pub pool_blocks: usize,
    pub num_kv_heads: usize,
    pub max_seq_len: usize,
    pub head_dim: usize,
    pub seq_len: usize,
}

impl PagedKvCache {
    pub fn new(
        backend: &dyn OpBackend,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        block_size: usize,
        dtype: DType,
    ) -> InferResult<Self> {
        if block_size == 0 {
            return Err(InferError::Shape(
                "PagedKvCache block_size must be > 0".into(),
            ));
        }
        let max_blocks = max_seq_len.div_ceil(block_size).max(1);
        let pool_blocks = max_blocks.min(INITIAL_PAGED_POOL_BLOCKS);
        let pool_shape = [pool_blocks, block_size, num_kv_heads, head_dim];
        let k_pool = backend.zeros(&pool_shape, dtype)?;
        let v_pool = backend.zeros(&pool_shape, dtype)?;
        Ok(Self {
            k_pool,
            v_pool,
            block_table: Vec::new(),
            block_size,
            pool_blocks,
            num_kv_heads,
            max_seq_len,
            head_dim,
            seq_len: 0,
        })
    }

    /// Number of physical blocks currently allocated in device memory.
    pub fn pool_blocks(&self) -> usize {
        self.pool_blocks
    }

    /// Number of logical blocks mapped in `block_table` for active tokens.
    pub fn active_blocks(&self) -> usize {
        self.block_table.len()
    }

    fn ensure_blocks_for(
        &mut self,
        backend: &dyn OpBackend,
        target_seq_len: usize,
    ) -> InferResult<()> {
        let needed_blocks = target_seq_len.div_ceil(self.block_size);
        let max_blocks = self.max_seq_len.div_ceil(self.block_size).max(1);
        if needed_blocks > self.pool_blocks {
            let new_pool_blocks = (self.pool_blocks * 2)
                .max(needed_blocks)
                .min(max_blocks);
            let dtype = self.k_pool.dtype();
            let new_shape = [new_pool_blocks, self.block_size, self.num_kv_heads, self.head_dim];
            let new_k = backend.zeros(&new_shape, dtype)?;
            let new_v = backend.zeros(&new_shape, dtype)?;

            let old_elems = self.pool_blocks * self.block_size * self.num_kv_heads * self.head_dim;
            if old_elems > 0 && !self.block_table.is_empty() {
                backend.copy_slice(&new_k, 0, &self.k_pool, 0, old_elems)?;
                backend.copy_slice(&new_v, 0, &self.v_pool, 0, old_elems)?;
            }
            // Synchronize stream BEFORE dropping old `k_pool` / `v_pool` buffers, then drain
            // once more on the now-idle stream so old slabs return to HBM immediately while
            // still-referenced caller tensors remain pinned in `InflightTracker`.
            backend.sync()?;
            let old_k = std::mem::replace(&mut self.k_pool, new_k);
            let old_v = std::mem::replace(&mut self.v_pool, new_v);
            drop(old_k);
            drop(old_v);
            backend.sync()?;
            self.pool_blocks = new_pool_blocks;
        }
        while self.block_table.len() < needed_blocks {
            let phys_id = self.block_table.len() as i32;
            self.block_table.push(phys_id);
        }
        Ok(())
    }

    /// Append `[1, new_len, num_kv_heads, head_dim]` BSND K/V projections into paged blocks.
    pub fn append_bsnd(
        &mut self,
        backend: &dyn OpBackend,
        k_new_bsnd: &BackendTensor,
        v_new_bsnd: &BackendTensor,
    ) -> InferResult<usize> {
        let ksh = k_new_bsnd.shape();
        if ksh.len() != 4 || ksh[0] != 1 || ksh[2] != self.num_kv_heads || ksh[3] != self.head_dim {
            return Err(InferError::Shape(format!(
                "PagedKvCache::append_bsnd expected [1, S, {}, {}], got {ksh:?}",
                self.num_kv_heads, self.head_dim
            )));
        }
        let new_len = ksh[1];
        if self.seq_len + new_len > self.max_seq_len {
            return Err(InferError::Runtime(format!(
                "PagedKvCache overflow: seq_len={} + new_len={} > max_seq_len={}",
                self.seq_len, new_len, self.max_seq_len
            )));
        }
        self.ensure_blocks_for(backend, self.seq_len + new_len)?;

        let tok_elems = self.num_kv_heads * self.head_dim;
        let mut written = 0usize;
        while written < new_len {
            let abs_pos = self.seq_len + written;
            let logical_blk = abs_pos / self.block_size;
            let slot_in_blk = abs_pos % self.block_size;
            let phys_blk = self.block_table[logical_blk] as usize;
            let take = (new_len - written).min(self.block_size - slot_in_blk);
            let dst_off = (phys_blk * self.block_size + slot_in_blk) * tok_elems;
            let src_off = written * tok_elems;
            backend.copy_slice(&self.k_pool, dst_off, k_new_bsnd, src_off, take * tok_elems)?;
            backend.copy_slice(&self.v_pool, dst_off, v_new_bsnd, src_off, take * tok_elems)?;
            written += take;
        }
        self.seq_len += new_len;
        Ok(self.seq_len)
    }

    /// Assemble active prefix into contiguous BNSD `[1, num_kv_heads, seq_len, head_dim]`
    /// (for multi-turn prefill `seq_len > 1 && total_kv_len > seq_len`).
    pub fn slice_valid_prefix_bnsd(
        &self,
        backend: &dyn OpBackend,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let len = self.seq_len;
        let tok_elems = self.num_kv_heads * self.head_dim;
        let k_bsnd = backend.alloc(&[1, len, self.num_kv_heads, self.head_dim], self.k_pool.dtype())?;
        let v_bsnd = backend.alloc(&[1, len, self.num_kv_heads, self.head_dim], self.v_pool.dtype())?;
        let mut copied = 0usize;
        for (blk_idx, &phys_i32) in self.block_table.iter().enumerate() {
            if copied >= len {
                break;
            }
            let take = (len - copied).min(self.block_size);
            let phys = phys_i32 as usize;
            let src_off = phys * self.block_size * tok_elems;
            let dst_off = blk_idx * self.block_size * tok_elems;
            backend.copy_slice(&k_bsnd, dst_off, &self.k_pool, src_off, take * tok_elems)?;
            backend.copy_slice(&v_bsnd, dst_off, &self.v_pool, src_off, take * tok_elems)?;
            copied += take;
        }
        let k_bnsd = backend.transpose_bsnd_to_bnsd(&k_bsnd)?;
        let v_bnsd = backend.transpose_bsnd_to_bnsd(&v_bsnd)?;
        Ok((k_bnsd, v_bnsd))
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.block_table.clear();
    }
}

/// Polymorphic KV cache storage (either classic contiguous BNSD or lazy block-allocated PagedKV).
pub enum LayerKvCache {
    Contiguous(KvCache),
    Paged(PagedKvCache),
}

impl LayerKvCache {
    pub fn new(
        backend: &dyn OpBackend,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        dtype: DType,
        mode: KvCacheMode,
    ) -> InferResult<Self> {
        match mode {
            KvCacheMode::Contiguous => Ok(LayerKvCache::Contiguous(KvCache::new(
                backend,
                num_kv_heads,
                max_seq_len,
                head_dim,
                dtype,
            )?)),
            KvCacheMode::Paged { block_size } => Ok(LayerKvCache::Paged(PagedKvCache::new(
                backend,
                num_kv_heads,
                max_seq_len,
                head_dim,
                block_size,
                dtype,
            )?)),
        }
    }

    pub fn reset(&mut self) {
        match self {
            LayerKvCache::Contiguous(kv) => kv.reset(),
            LayerKvCache::Paged(pkv) => pkv.reset(),
        }
    }
}

/// Constant-memory recurrent state for a linear-attention (Gated DeltaNet) layer.
pub struct RecurrentState {
    /// Depthwise causal conv1d history `[1, kernel_size - 1, conv_dim]` (CANN 9.2.1 canonical).
    pub conv_state: BackendTensor,
    /// Recurrent associative memory `[1, num_v_heads, head_v_dim, head_k_dim]` in `F32` (CANN 9.2.1 canonical).
    pub ssm_state: BackendTensor,
    pub conv_dim: usize,
    pub conv_kernel_size: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub seq_len: usize,
}

impl RecurrentState {
    pub fn new(
        backend: &dyn OpBackend,
        conv_dim: usize,
        conv_kernel_size: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_dtype: DType,
    ) -> InferResult<Self> {
        let state_w = conv_kernel_size.saturating_sub(1);
        let conv_state = backend.zeros(&[1, state_w, conv_dim], conv_dtype)?;
        let ssm_state = backend.zeros(&[1, num_v_heads, head_v_dim, head_k_dim], DType::F32)?;
        Ok(Self {
            conv_state,
            ssm_state,
            conv_dim,
            conv_kernel_size,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            seq_len: 0,
        })
    }

    pub fn reset(&mut self, backend: &dyn OpBackend) -> InferResult<()> {
        let state_w = self.conv_kernel_size.saturating_sub(1);
        let z_conv = backend.zeros(&[1, state_w, self.conv_dim], self.conv_state.dtype())?;
        let z_ssm = backend.zeros(
            &[1, self.num_v_heads, self.head_v_dim, self.head_k_dim],
            DType::F32,
        )?;
        self.conv_state = z_conv;
        self.ssm_state = z_ssm;
        self.seq_len = 0;
        Ok(())
    }
}

/// Polymorphic per-layer inference state supporting hybrid full-attention + linear-attention models.
pub enum LayerState {
    Kv(LayerKvCache),
    Recurrent(RecurrentState),
}

impl LayerState {
    pub fn as_kv_mut(&mut self) -> InferResult<&mut LayerKvCache> {
        match self {
            LayerState::Kv(kv) => Ok(kv),
            LayerState::Recurrent(_) => Err(InferError::Runtime(
                "expected Kv layer state, found Recurrent".into(),
            )),
        }
    }

    pub fn as_recurrent_mut(&mut self) -> InferResult<&mut RecurrentState> {
        match self {
            LayerState::Recurrent(rec) => Ok(rec),
            LayerState::Kv(_) => Err(InferError::Runtime(
                "expected Recurrent layer state, found Kv".into(),
            )),
        }
    }
}

/// Complete model generation state across all layers.
pub struct ModelState {
    pub layers: Vec<LayerState>,
    max_seq_len: usize,
    seq_len: usize,
}

impl ModelState {
    pub fn new(layers: Vec<LayerState>, max_seq_len: usize) -> Self {
        Self {
            layers,
            max_seq_len,
            seq_len: 0,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn advance_seq_len(&mut self, delta: usize) {
        self.seq_len += delta;
    }

    pub fn layer_mut(&mut self, idx: usize) -> InferResult<&mut LayerState> {
        let len = self.layers.len();
        self.layers.get_mut(idx).ok_or_else(|| {
            InferError::Runtime(format!("layer state index {idx} out of bounds ({len})"))
        })
    }

    pub fn reset(&mut self, backend: &dyn OpBackend) -> InferResult<()> {
        for layer in &mut self.layers {
            match layer {
                LayerState::Kv(kv) => kv.reset(),
                LayerState::Recurrent(rec) => rec.reset(backend)?,
            }
        }
        self.seq_len = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{cosine_similarity, max_abs_err, HostTensor};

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

    #[test]
    fn paged_kv_cache_lazy_growth_and_bit_exact_parity_across_6_blocks() {
        let b = CpuMockBackend::new(DType::F32);
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 8usize;
        let max_seq = 64usize;
        let block_size = 4usize;
        let scale = 1.0 / (head_dim as f64).sqrt();

        let mut contig = KvCache::new(&b, num_kv_heads, max_seq, head_dim, DType::F32).unwrap();
        let mut paged =
            PagedKvCache::new(&b, num_kv_heads, max_seq, head_dim, block_size, DType::F32).unwrap();

        // Starts lazy: only 2 blocks allocated (8 tokens), NOT all 16 blocks (64 tokens)!
        assert_eq!(paged.pool_blocks(), 2);
        assert_eq!(paged.active_blocks(), 0);

        // Prefill 9 tokens (spans 3 blocks -> triggers lazy pool growth 2 -> 4 blocks)
        let pre_len = 9usize;
        let k_pre_bsnd = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, pre_len, num_kv_heads, head_dim],
                    &det_vals(pre_len * num_kv_heads * head_dim, 101),
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let v_pre_bsnd = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, pre_len, num_kv_heads, head_dim],
                    &det_vals(pre_len * num_kv_heads * head_dim, 202),
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let k_pre_bnsd = b.transpose_bsnd_to_bnsd(&k_pre_bsnd).unwrap();
        let v_pre_bnsd = b.transpose_bsnd_to_bnsd(&v_pre_bsnd).unwrap();

        assert_eq!(contig.append(&b, &k_pre_bnsd, &v_pre_bnsd).unwrap(), 9);
        assert_eq!(paged.append_bsnd(&b, &k_pre_bsnd, &v_pre_bsnd).unwrap(), 9);
        assert_eq!(paged.active_blocks(), 3);
        assert_eq!(paged.pool_blocks(), 4);

        // Decode 16 more tokens -> total seq_len = 25 across 7 logical blocks (triggers 4 -> 8 growth!)
        for step in 0..16usize {
            let k1_bsnd = b
                .upload(
                    &HostTensor::from_f32(
                        vec![1, 1, num_kv_heads, head_dim],
                        &det_vals(num_kv_heads * head_dim, 300 + step as u64),
                        DType::F32,
                    )
                    .unwrap(),
                )
                .unwrap();
            let v1_bsnd = b
                .upload(
                    &HostTensor::from_f32(
                        vec![1, 1, num_kv_heads, head_dim],
                        &det_vals(num_kv_heads * head_dim, 400 + step as u64),
                        DType::F32,
                    )
                    .unwrap(),
                )
                .unwrap();
            let q1_bsnd = b
                .upload(
                    &HostTensor::from_f32(
                        vec![1, 1, num_heads, head_dim],
                        &det_vals(num_heads * head_dim, 500 + step as u64),
                        DType::F32,
                    )
                    .unwrap(),
                )
                .unwrap();
            let q1_bnsd = b.reshape(&q1_bsnd, &[1, num_heads, 1, head_dim]).unwrap();
            let k1_bnsd = b.reshape(&k1_bsnd, &[1, num_kv_heads, 1, head_dim]).unwrap();
            let v1_bnsd = b.reshape(&v1_bsnd, &[1, num_kv_heads, 1, head_dim]).unwrap();

            let kv_len_c = contig.append(&b, &k1_bnsd, &v1_bnsd).unwrap();
            let kv_len_p = paged.append_bsnd(&b, &k1_bsnd, &v1_bsnd).unwrap();
            assert_eq!(kv_len_c, kv_len_p);

            let out_c = b
                .gqa_attention_decode(
                    &q1_bnsd,
                    &contig.k,
                    &contig.v,
                    num_heads,
                    num_kv_heads,
                    kv_len_c,
                    scale,
                )
                .unwrap();
            let out_p = b
                .gqa_attention_decode_paged(
                    &q1_bsnd,
                    &paged.k_pool,
                    &paged.v_pool,
                    &paged.block_table,
                    block_size,
                    num_heads,
                    num_kv_heads,
                    kv_len_p,
                    scale,
                )
                .unwrap();

            let vc = b.download(&out_c).unwrap().to_f32_vec().unwrap();
            let vp = b.download(&out_p).unwrap().to_f32_vec().unwrap();
            assert!(
                cosine_similarity(&vc, &vp) > 0.999999,
                "step {step} paged vs contig cosine={}",
                cosine_similarity(&vc, &vp)
            );
            assert_eq!(max_abs_err(&vc, &vp), 0.0, "step {step} must be bit-exact!");
        }

        assert_eq!(paged.seq_len, 25);
        assert_eq!(paged.active_blocks(), 7);
        assert_eq!(paged.pool_blocks(), 8);
    }
}
