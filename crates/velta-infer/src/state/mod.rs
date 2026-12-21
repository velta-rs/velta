pub mod prefix_cache;

pub use prefix_cache::{LayerSnapshot, PrefixCache, PrefixCacheStats, PrefixSnapshot};

use crate::core::backend::{BackendTensor, OpBackend};
use crate::core::tensor::{f32_to_f8e4m3fn, f8e4m3fn_to_f32, DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::ple_qwen4::Qwen4PleState;

/// Default tokens per KV page block (matches CANN 9.2.1 PagedAttention `blockSize = 64`).
pub const DEFAULT_KV_BLOCK_SIZE: usize = 64;

/// Default micro-block size for QSA sparse block selection summary keys.
pub const DEFAULT_QSA_MICRO_BLOCK_SIZE: usize = 4;

/// Initial physical blocks allocated per layer for paged KV caches before lazy geometric growth.
const INITIAL_PAGED_POOL_BLOCKS: usize = 2;

/// Element storage precision for paged KV cache compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheDType {
    #[default]
    Compute,
    F8E4M3,
    I8,
}

impl KvCacheDType {
    /// Resolve the underlying tensor `DType` for K/V storage slabs.
    pub fn storage_dtype(self, compute_dtype: DType) -> DType {
        match self {
            KvCacheDType::Compute => compute_dtype,
            KvCacheDType::F8E4M3 => DType::F8E4M3FN,
            KvCacheDType::I8 => DType::I8,
        }
    }
}

/// KV cache allocation policy for full-attention and sparse-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheMode {
    #[default]
    Contiguous,
    Paged {
        block_size: usize,
    },
    QuantizedPaged {
        block_size: usize,
        kv_dtype: KvCacheDType,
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
        let ksh = k_new_bnsd.shape();
        if ksh.len() != 4 || ksh[0] != 1 || ksh[1] != self.num_kv_heads || ksh[3] != self.head_dim {
            return Err(InferError::Shape(format!(
                "KvCache::append expected [1, {}, S, {}], got {ksh:?}",
                self.num_kv_heads, self.head_dim
            )));
        }
        if v_new_bnsd.shape() != ksh {
            return Err(InferError::Shape(format!(
                "KvCache::append V shape {:?} != K shape {ksh:?}",
                v_new_bnsd.shape()
            )));
        }
        let new_len = ksh[2];
        let next_seq_len = self.seq_len.checked_add(new_len).ok_or_else(|| {
            InferError::Runtime(format!(
                "KV cache sequence length overflow: seq_len={} + new_len={new_len}",
                self.seq_len
            ))
        })?;
        if next_seq_len > self.max_seq_len {
            return Err(InferError::Runtime(format!(
                "KV cache overflow: seq_len={} + new_len={} > max_seq_len={}",
                self.seq_len, new_len, self.max_seq_len
            )));
        }
        backend.copy_kv_cache_slot(&self.k, k_new_bnsd, self.seq_len)?;
        backend.copy_kv_cache_slot(&self.v, v_new_bnsd, self.seq_len)?;
        self.seq_len = next_seq_len;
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

    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
        }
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

    /// Total device bytes currently allocated for K and V page pools.
    pub fn byte_len(&self) -> usize {
        self.k_pool.dtype().byte_len(self.k_pool.num_elems())
            + self.v_pool.dtype().byte_len(self.v_pool.num_elems())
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
            let new_shape = [
                new_pool_blocks,
                self.block_size,
                self.num_kv_heads,
                self.head_dim,
            ];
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
        if v_new_bsnd.shape() != ksh {
            return Err(InferError::Shape(format!(
                "PagedKvCache::append_bsnd V shape {:?} != K shape {ksh:?}",
                v_new_bsnd.shape()
            )));
        }
        let new_len = ksh[1];
        let next_seq_len = self.seq_len.checked_add(new_len).ok_or_else(|| {
            InferError::Runtime(format!(
                "PagedKvCache sequence length overflow: seq_len={} + new_len={new_len}",
                self.seq_len
            ))
        })?;
        if next_seq_len > self.max_seq_len {
            return Err(InferError::Runtime(format!(
                "PagedKvCache overflow: seq_len={} + new_len={} > max_seq_len={}",
                self.seq_len, new_len, self.max_seq_len
            )));
        }
        self.ensure_blocks_for(backend, next_seq_len)?;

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

    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
            let keep_blocks = new_seq_len.div_ceil(self.block_size);
            self.block_table.truncate(keep_blocks);
        }
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.block_table.clear();
    }
}

/// 1-byte/element quantized PagedAttention KV cache (`F8E4M3FN` or symmetric `I8`) with
/// per-token-per-head `F32` scales `[pool_blocks, block_size, num_kv_heads, 1]`.
///
/// Cuts KV HBM footprint by ~`2x` vs BF16/F16 while preserving lazy geometric block allocation
/// and stream-synchronized slab reclamation.
pub struct QuantizedPagedKvCache {
    pub k_pool: BackendTensor,
    pub v_pool: BackendTensor,
    pub k_scales: BackendTensor,
    pub v_scales: BackendTensor,
    pub block_table: Vec<i32>,
    pub block_size: usize,
    pub pool_blocks: usize,
    pub num_kv_heads: usize,
    pub max_seq_len: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub kv_dtype: KvCacheDType,
    pub compute_dtype: DType,
}

fn quantize_bsnd_symmetric(
    vals: &[f32],
    num_tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_dtype: KvCacheDType,
) -> InferResult<(Vec<u8>, Vec<f32>)> {
    let total_vecs = num_tokens * num_kv_heads;
    let mut q_bytes = Vec::with_capacity(total_vecs * head_dim);
    let mut scales = Vec::with_capacity(total_vecs);
    let max_q = match kv_dtype {
        KvCacheDType::F8E4M3 => 448.0f32,
        KvCacheDType::I8 => 127.0f32,
        KvCacheDType::Compute => {
            return Err(InferError::DType(
                "QuantizedPagedKvCache requires F8E4M3 or I8 kv_dtype".into(),
            ))
        }
    };

    for vec_idx in 0..total_vecs {
        let start = vec_idx * head_dim;
        let slice = &vals[start..start + head_dim];
        let amax = slice
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        let (scale, inv_scale) = if amax > 0.0 && amax.is_finite() {
            let s = amax / max_q;
            let inv_s = max_q / amax;
            if s > 0.0 && inv_s.is_finite() {
                (s, inv_s)
            } else {
                (1.0f32, 0.0f32)
            }
        } else {
            (1.0f32, 0.0f32)
        };
        scales.push(scale);
        match kv_dtype {
            KvCacheDType::F8E4M3 => {
                for &v in slice {
                    q_bytes.push(f32_to_f8e4m3fn(v * inv_scale));
                }
            }
            KvCacheDType::I8 => {
                for &v in slice {
                    let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                    q_bytes.push(q as u8);
                }
            }
            KvCacheDType::Compute => unreachable!(),
        }
    }
    Ok((q_bytes, scales))
}

impl QuantizedPagedKvCache {
    pub fn new(
        backend: &dyn OpBackend,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        block_size: usize,
        kv_dtype: KvCacheDType,
        compute_dtype: DType,
    ) -> InferResult<Self> {
        if block_size == 0 {
            return Err(InferError::Shape(
                "QuantizedPagedKvCache block_size must be > 0".into(),
            ));
        }
        let storage_dtype = match kv_dtype {
            KvCacheDType::F8E4M3 => DType::F8E4M3FN,
            KvCacheDType::I8 => DType::I8,
            KvCacheDType::Compute => {
                return Err(InferError::DType(
                    "QuantizedPagedKvCache requires KvCacheDType::F8E4M3 or KvCacheDType::I8"
                        .into(),
                ))
            }
        };
        let max_blocks = max_seq_len.div_ceil(block_size).max(1);
        let pool_blocks = max_blocks.min(INITIAL_PAGED_POOL_BLOCKS);
        let pool_shape = [pool_blocks, block_size, num_kv_heads, head_dim];
        let scale_shape = [pool_blocks, block_size, num_kv_heads, 1];
        let k_pool = backend.zeros(&pool_shape, storage_dtype)?;
        let v_pool = backend.zeros(&pool_shape, storage_dtype)?;
        let k_scales = backend.zeros(&scale_shape, DType::F32)?;
        let v_scales = backend.zeros(&scale_shape, DType::F32)?;
        Ok(Self {
            k_pool,
            v_pool,
            k_scales,
            v_scales,
            block_table: Vec::new(),
            block_size,
            pool_blocks,
            num_kv_heads,
            max_seq_len,
            head_dim,
            seq_len: 0,
            kv_dtype,
            compute_dtype,
        })
    }

    pub fn pool_blocks(&self) -> usize {
        self.pool_blocks
    }

    pub fn active_blocks(&self) -> usize {
        self.block_table.len()
    }

    /// Total device bytes currently allocated for quantized K/V pools plus F32 per-head scales.
    pub fn byte_len(&self) -> usize {
        self.k_pool.dtype().byte_len(self.k_pool.num_elems())
            + self.v_pool.dtype().byte_len(self.v_pool.num_elems())
            + self.k_scales.dtype().byte_len(self.k_scales.num_elems())
            + self.v_scales.dtype().byte_len(self.v_scales.num_elems())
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
            let storage_dtype = self.k_pool.dtype();
            let new_pool_shape = [
                new_pool_blocks,
                self.block_size,
                self.num_kv_heads,
                self.head_dim,
            ];
            let new_scale_shape = [new_pool_blocks, self.block_size, self.num_kv_heads, 1];
            let new_k = backend.zeros(&new_pool_shape, storage_dtype)?;
            let new_v = backend.zeros(&new_pool_shape, storage_dtype)?;
            let new_ks = backend.zeros(&new_scale_shape, DType::F32)?;
            let new_vs = backend.zeros(&new_scale_shape, DType::F32)?;

            let old_elems = self.pool_blocks * self.block_size * self.num_kv_heads * self.head_dim;
            let old_scale_elems = self.pool_blocks * self.block_size * self.num_kv_heads;
            if old_elems > 0 && !self.block_table.is_empty() {
                backend.copy_slice(&new_k, 0, &self.k_pool, 0, old_elems)?;
                backend.copy_slice(&new_v, 0, &self.v_pool, 0, old_elems)?;
                backend.copy_slice(&new_ks, 0, &self.k_scales, 0, old_scale_elems)?;
                backend.copy_slice(&new_vs, 0, &self.v_scales, 0, old_scale_elems)?;
            }

            // Synchronize BEFORE and AFTER dropping old pools so freed slabs return to HBM safely.
            backend.sync()?;
            let old_k = std::mem::replace(&mut self.k_pool, new_k);
            let old_v = std::mem::replace(&mut self.v_pool, new_v);
            let old_ks = std::mem::replace(&mut self.k_scales, new_ks);
            let old_vs = std::mem::replace(&mut self.v_scales, new_vs);
            drop(old_k);
            drop(old_v);
            drop(old_ks);
            drop(old_vs);
            backend.sync()?;
            self.pool_blocks = new_pool_blocks;
        }
        while self.block_table.len() < needed_blocks {
            let phys_id = self.block_table.len() as i32;
            self.block_table.push(phys_id);
        }
        Ok(())
    }

    /// Symmetrically quantize `[1, new_len, num_kv_heads, head_dim]` BSND K/V tensors into
    /// `F8E4M3FN` or `I8` paged pools with per-token-per-head `F32` scales.
    pub fn append_bsnd(
        &mut self,
        backend: &dyn OpBackend,
        k_new_bsnd: &BackendTensor,
        v_new_bsnd: &BackendTensor,
    ) -> InferResult<usize> {
        let ksh = k_new_bsnd.shape();
        if ksh.len() != 4 || ksh[0] != 1 || ksh[2] != self.num_kv_heads || ksh[3] != self.head_dim {
            return Err(InferError::Shape(format!(
                "QuantizedPagedKvCache::append_bsnd expected [1, S, {}, {}], got {ksh:?}",
                self.num_kv_heads, self.head_dim
            )));
        }
        if v_new_bsnd.shape() != ksh {
            return Err(InferError::Shape(format!(
                "QuantizedPagedKvCache::append_bsnd V shape {:?} != K shape {ksh:?}",
                v_new_bsnd.shape()
            )));
        }
        let new_len = ksh[1];
        let next_seq_len = self.seq_len.checked_add(new_len).ok_or_else(|| {
            InferError::Runtime(format!(
                "QuantizedPagedKvCache sequence length overflow: seq_len={} + new_len={new_len}",
                self.seq_len
            ))
        })?;
        if next_seq_len > self.max_seq_len {
            return Err(InferError::Runtime(format!(
                "QuantizedPagedKvCache overflow: seq_len={} + new_len={} > max_seq_len={}",
                self.seq_len, new_len, self.max_seq_len
            )));
        }
        self.ensure_blocks_for(backend, next_seq_len)?;

        let k_vals = backend.download(k_new_bsnd)?.to_f32_vec()?;
        let v_vals = backend.download(v_new_bsnd)?.to_f32_vec()?;
        let (k_q, k_sc) = quantize_bsnd_symmetric(
            &k_vals,
            new_len,
            self.num_kv_heads,
            self.head_dim,
            self.kv_dtype,
        )?;
        let (v_q, v_sc) = quantize_bsnd_symmetric(
            &v_vals,
            new_len,
            self.num_kv_heads,
            self.head_dim,
            self.kv_dtype,
        )?;

        let storage_dtype = self.k_pool.dtype();
        let tok_elems = self.num_kv_heads * self.head_dim;
        let tok_scales = self.num_kv_heads;
        let mut written = 0usize;
        while written < new_len {
            let abs_pos = self.seq_len + written;
            let logical_blk = abs_pos / self.block_size;
            let slot_in_blk = abs_pos % self.block_size;
            let phys_blk = self.block_table[logical_blk] as usize;
            let take = (new_len - written).min(self.block_size - slot_in_blk);

            let dst_off = (phys_blk * self.block_size + slot_in_blk) * tok_elems;
            let src_off = written * tok_elems;
            let count_elems = take * tok_elems;
            let k_chunk = HostTensor::from_raw(
                vec![take, self.num_kv_heads, self.head_dim],
                storage_dtype,
                k_q[src_off..src_off + count_elems].to_vec(),
            )?;
            let v_chunk = HostTensor::from_raw(
                vec![take, self.num_kv_heads, self.head_dim],
                storage_dtype,
                v_q[src_off..src_off + count_elems].to_vec(),
            )?;
            backend.upload_into_slice(&self.k_pool, dst_off, &k_chunk)?;
            backend.upload_into_slice(&self.v_pool, dst_off, &v_chunk)?;

            let s_dst_off = (phys_blk * self.block_size + slot_in_blk) * tok_scales;
            let s_src_off = written * tok_scales;
            let s_count = take * tok_scales;
            let ks_chunk = HostTensor::from_f32(
                vec![take, self.num_kv_heads, 1],
                &k_sc[s_src_off..s_src_off + s_count],
                DType::F32,
            )?;
            let vs_chunk = HostTensor::from_f32(
                vec![take, self.num_kv_heads, 1],
                &v_sc[s_src_off..s_src_off + s_count],
                DType::F32,
            )?;
            backend.upload_into_slice(&self.k_scales, s_dst_off, &ks_chunk)?;
            backend.upload_into_slice(&self.v_scales, s_dst_off, &vs_chunk)?;

            written += take;
        }
        self.seq_len += new_len;
        Ok(self.seq_len)
    }

    /// Dequantize active paged KV blocks into contiguous BNSD `[1, num_kv_heads, seq_len, head_dim]`
    /// in `compute_dtype` ready for attention kernels.
    pub fn dequantize_valid_bnsd(
        &self,
        backend: &dyn OpBackend,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let len = self.seq_len;
        if len == 0 {
            return Err(InferError::Shape(
                "QuantizedPagedKvCache::dequantize_valid_bnsd called on empty cache".into(),
            ));
        }

        let active_blocks = len.div_ceil(self.block_size);
        let max_phys_blk = self
            .block_table
            .iter()
            .take(active_blocks)
            .copied()
            .max()
            .unwrap_or(0) as usize;
        let slice_blocks = (max_phys_blk + 1).min(self.pool_blocks);
        let k_active = backend.slice_dim0(&self.k_pool, 0, slice_blocks)?;
        let v_active = backend.slice_dim0(&self.v_pool, 0, slice_blocks)?;
        let ks_active = backend.slice_dim0(&self.k_scales, 0, slice_blocks)?;
        let vs_active = backend.slice_dim0(&self.v_scales, 0, slice_blocks)?;

        let k_raw = backend.download(&k_active)?.data;
        let v_raw = backend.download(&v_active)?.data;
        let ks_vals = backend.download(&ks_active)?.to_f32_vec()?;
        let vs_vals = backend.download(&vs_active)?.to_f32_vec()?;

        let mut k_bnsd = vec![0.0f32; self.num_kv_heads * len * self.head_dim];
        let mut v_bnsd = vec![0.0f32; self.num_kv_heads * len * self.head_dim];
        let tok_elems = self.num_kv_heads * self.head_dim;

        for pos in 0..len {
            let logical_blk = pos / self.block_size;
            let slot = pos % self.block_size;
            let phys_blk = self.block_table[logical_blk] as usize;
            let base_slot = phys_blk * self.block_size + slot;
            let pool_tok_off = base_slot * tok_elems;
            let scale_tok_off = base_slot * self.num_kv_heads;

            for h in 0..self.num_kv_heads {
                let ks = ks_vals[scale_tok_off + h];
                let vs = vs_vals[scale_tok_off + h];
                let src_h = pool_tok_off + h * self.head_dim;
                let dst_h = (h * len + pos) * self.head_dim;
                match self.kv_dtype {
                    KvCacheDType::F8E4M3 => {
                        for d in 0..self.head_dim {
                            k_bnsd[dst_h + d] = f8e4m3fn_to_f32(k_raw[src_h + d]) * ks;
                            v_bnsd[dst_h + d] = f8e4m3fn_to_f32(v_raw[src_h + d]) * vs;
                        }
                    }
                    KvCacheDType::I8 => {
                        for d in 0..self.head_dim {
                            k_bnsd[dst_h + d] = ((k_raw[src_h + d] as i8) as f32) * ks;
                            v_bnsd[dst_h + d] = ((v_raw[src_h + d] as i8) as f32) * vs;
                        }
                    }
                    KvCacheDType::Compute => unreachable!(),
                }
            }
        }

        let out_shape = vec![1, self.num_kv_heads, len, self.head_dim];
        let k_host = HostTensor::from_f32(out_shape.clone(), &k_bnsd, self.compute_dtype)?;
        let v_host = HostTensor::from_f32(out_shape, &v_bnsd, self.compute_dtype)?;
        Ok((backend.upload(&k_host)?, backend.upload(&v_host)?))
    }

    pub fn truncate(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
            let keep_blocks = new_seq_len.div_ceil(self.block_size);
            self.block_table.truncate(keep_blocks);
        }
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.block_table.clear();
    }
}

/// Polymorphic KV cache storage (classic contiguous BNSD, lazy PagedKV, or 1-byte QuantizedPagedKV).
pub enum LayerKvCache {
    Contiguous(KvCache),
    Paged(PagedKvCache),
    QuantizedPaged(Box<QuantizedPagedKvCache>),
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
            KvCacheMode::QuantizedPaged {
                block_size,
                kv_dtype: KvCacheDType::Compute,
            } => Ok(LayerKvCache::Paged(PagedKvCache::new(
                backend,
                num_kv_heads,
                max_seq_len,
                head_dim,
                block_size,
                dtype,
            )?)),
            KvCacheMode::QuantizedPaged {
                block_size,
                kv_dtype,
            } => Ok(LayerKvCache::QuantizedPaged(Box::new(
                QuantizedPagedKvCache::new(
                    backend,
                    num_kv_heads,
                    max_seq_len,
                    head_dim,
                    block_size,
                    kv_dtype,
                    dtype,
                )?,
            ))),
        }
    }

    pub fn seq_len(&self) -> usize {
        match self {
            LayerKvCache::Contiguous(kv) => kv.seq_len,
            LayerKvCache::Paged(pkv) => pkv.seq_len,
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.seq_len,
        }
    }

    pub fn max_seq_len(&self) -> usize {
        match self {
            LayerKvCache::Contiguous(kv) => kv.max_seq_len,
            LayerKvCache::Paged(pkv) => pkv.max_seq_len,
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.max_seq_len,
        }
    }

    pub fn num_kv_heads(&self) -> usize {
        match self {
            LayerKvCache::Contiguous(kv) => kv.num_kv_heads,
            LayerKvCache::Paged(pkv) => pkv.num_kv_heads,
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.num_kv_heads,
        }
    }

    pub fn head_dim(&self) -> usize {
        match self {
            LayerKvCache::Contiguous(kv) => kv.head_dim,
            LayerKvCache::Paged(pkv) => pkv.head_dim,
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.head_dim,
        }
    }

    pub fn compute_dtype(&self) -> DType {
        match self {
            LayerKvCache::Contiguous(kv) => kv.k.dtype(),
            LayerKvCache::Paged(pkv) => pkv.k_pool.dtype(),
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.compute_dtype,
        }
    }

    /// Extract active prefix as contiguous BNSD `[1, num_kv_heads, seq_len, head_dim]` in compute dtype.
    pub fn slice_valid_prefix_bnsd(
        &self,
        backend: &dyn OpBackend,
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        match self {
            LayerKvCache::Contiguous(kv) => kv.slice_valid_prefix(backend),
            LayerKvCache::Paged(pkv) => pkv.slice_valid_prefix_bnsd(backend),
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.dequantize_valid_bnsd(backend),
        }
    }

    /// Gather an arbitrary list of token positions `tok_positions` into contiguous BNSD
    /// `[1, num_kv_heads, tok_positions.len(), head_dim]` in compute dtype without copying the
    /// full KV prefix (O(sel_len) for 64K QSA sparse attention on Ascend 910B4).
    pub fn gather_tokens_bnsd(
        &self,
        backend: &dyn OpBackend,
        tok_positions: &[usize],
    ) -> InferResult<(BackendTensor, BackendTensor)> {
        let sel_len = tok_positions.len();
        if sel_len == 0 {
            return Err(InferError::Shape(
                "LayerKvCache::gather_tokens_bnsd called with empty tok_positions".into(),
            ));
        }
        match self {
            LayerKvCache::Contiguous(kv) => {
                for &p in tok_positions {
                    if p >= kv.seq_len {
                        return Err(InferError::Shape(format!(
                            "Contiguous KvCache::gather_tokens_bnsd pos {p} >= seq_len ({})",
                            kv.seq_len
                        )));
                    }
                }
                let n_kv = kv.num_kv_heads;
                let max_s = kv.max_seq_len;
                let d = kv.head_dim;
                let k_table = backend.reshape(&kv.k, &[n_kv * max_s, d])?;
                let v_table = backend.reshape(&kv.v, &[n_kv * max_s, d])?;
                let mut gather_ids = Vec::with_capacity(n_kv * sel_len);
                for h in 0..n_kv {
                    let head_base = h * max_s;
                    for &p in tok_positions {
                        gather_ids.push((head_base + p) as i64);
                    }
                }
                let ids_dev =
                    backend.upload(&HostTensor::from_i64(vec![n_kv * sel_len], &gather_ids)?)?;
                let k_sel =
                    backend.reshape(&backend.embedding(&k_table, &ids_dev)?, &[1, n_kv, sel_len, d])?;
                let v_sel =
                    backend.reshape(&backend.embedding(&v_table, &ids_dev)?, &[1, n_kv, sel_len, d])?;
                Ok((k_sel, v_sel))
            }
            LayerKvCache::Paged(pkv) => {
                let n_kv = pkv.num_kv_heads;
                let d = pkv.head_dim;
                let bs = pkv.block_size;
                let mut slot_ids = Vec::with_capacity(sel_len);
                for &p in tok_positions {
                    if p >= pkv.seq_len {
                        return Err(InferError::Shape(format!(
                            "PagedKvCache::gather_tokens_bnsd pos {p} >= seq_len ({})",
                            pkv.seq_len
                        )));
                    }
                    let logical_blk = p / bs;
                    let phys_i32 = *pkv.block_table.get(logical_blk).ok_or_else(|| {
                        InferError::Shape(format!(
                            "PagedKvCache::gather_tokens_bnsd logical block {logical_blk} out of block_table ({})",
                            pkv.block_table.len()
                        ))
                    })?;
                    if phys_i32 < 0 || (phys_i32 as usize) >= pkv.pool_blocks {
                        return Err(InferError::Shape(format!(
                            "PagedKvCache::gather_tokens_bnsd invalid physical block {phys_i32} (pool_blocks={})",
                            pkv.pool_blocks
                        )));
                    }
                    slot_ids.push(((phys_i32 as usize) * bs + (p % bs)) as i64);
                }
                let total_slots = pkv.pool_blocks * bs;
                let tok_dim = n_kv * d;
                let k_table = backend.reshape(&pkv.k_pool, &[total_slots, tok_dim])?;
                let v_table = backend.reshape(&pkv.v_pool, &[total_slots, tok_dim])?;
                let ids_dev = backend.upload(&HostTensor::from_i64(vec![sel_len], &slot_ids)?)?;
                let k_bsnd = backend.reshape(
                    &backend.embedding(&k_table, &ids_dev)?,
                    &[1, sel_len, n_kv, d],
                )?;
                let v_bsnd = backend.reshape(
                    &backend.embedding(&v_table, &ids_dev)?,
                    &[1, sel_len, n_kv, d],
                )?;
                Ok((
                    backend.transpose_bsnd_to_bnsd(&k_bsnd)?,
                    backend.transpose_bsnd_to_bnsd(&v_bsnd)?,
                ))
            }
            LayerKvCache::QuantizedPaged(qpkv) => {
                let n_kv = qpkv.num_kv_heads;
                let d = qpkv.head_dim;
                let bs = qpkv.block_size;
                let mut resolved = Vec::with_capacity(sel_len);
                let mut min_phys = usize::MAX;
                let mut max_phys = 0usize;
                for &p in tok_positions {
                    if p >= qpkv.seq_len {
                        return Err(InferError::Shape(format!(
                            "QuantizedPagedKvCache::gather_tokens_bnsd pos {p} >= seq_len ({})",
                            qpkv.seq_len
                        )));
                    }
                    let logical_blk = p / bs;
                    let phys_i32 = *qpkv.block_table.get(logical_blk).ok_or_else(|| {
                        InferError::Shape(format!(
                            "QuantizedPagedKvCache::gather_tokens_bnsd logical block {logical_blk} out of block_table ({})",
                            qpkv.block_table.len()
                        ))
                    })?;
                    if phys_i32 < 0 || (phys_i32 as usize) >= qpkv.pool_blocks {
                        return Err(InferError::Shape(format!(
                            "QuantizedPagedKvCache::gather_tokens_bnsd invalid physical block {phys_i32} (pool_blocks={})",
                            qpkv.pool_blocks
                        )));
                    }
                    let phys = phys_i32 as usize;
                    min_phys = min_phys.min(phys);
                    max_phys = max_phys.max(phys);
                    resolved.push((phys, p % bs));
                }
                let span_blocks = max_phys - min_phys + 1;
                let k_slice = backend.slice_dim0(&qpkv.k_pool, min_phys, span_blocks)?;
                let v_slice = backend.slice_dim0(&qpkv.v_pool, min_phys, span_blocks)?;
                let ks_slice = backend.slice_dim0(&qpkv.k_scales, min_phys, span_blocks)?;
                let vs_slice = backend.slice_dim0(&qpkv.v_scales, min_phys, span_blocks)?;
                let k_raw = backend.download(&k_slice)?.data;
                let v_raw = backend.download(&v_slice)?.data;
                let ks_vals = backend.download(&ks_slice)?.to_f32_vec()?;
                let vs_vals = backend.download(&vs_slice)?.to_f32_vec()?;

                let mut k_bnsd = vec![0.0f32; n_kv * sel_len * d];
                let mut v_bnsd = vec![0.0f32; n_kv * sel_len * d];
                let tok_elems = n_kv * d;
                for (out_idx, &(phys, slot)) in resolved.iter().enumerate() {
                    let base_slot = (phys - min_phys) * bs + slot;
                    let pool_tok_off = base_slot * tok_elems;
                    let scale_tok_off = base_slot * n_kv;
                    for h in 0..n_kv {
                        let ks = ks_vals[scale_tok_off + h];
                        let vs = vs_vals[scale_tok_off + h];
                        let src_h = pool_tok_off + h * d;
                        let dst_h = (h * sel_len + out_idx) * d;
                        match qpkv.kv_dtype {
                            KvCacheDType::F8E4M3 => {
                                for j in 0..d {
                                    k_bnsd[dst_h + j] = f8e4m3fn_to_f32(k_raw[src_h + j]) * ks;
                                    v_bnsd[dst_h + j] = f8e4m3fn_to_f32(v_raw[src_h + j]) * vs;
                                }
                            }
                            KvCacheDType::I8 => {
                                for j in 0..d {
                                    k_bnsd[dst_h + j] = ((k_raw[src_h + j] as i8) as f32) * ks;
                                    v_bnsd[dst_h + j] = ((v_raw[src_h + j] as i8) as f32) * vs;
                                }
                            }
                            KvCacheDType::Compute => unreachable!(),
                        }
                    }
                }
                let out_shape = vec![1, n_kv, sel_len, d];
                let k_host = HostTensor::from_f32(out_shape.clone(), &k_bnsd, qpkv.compute_dtype)?;
                let v_host = HostTensor::from_f32(out_shape, &v_bnsd, qpkv.compute_dtype)?;
                Ok((backend.upload(&k_host)?, backend.upload(&v_host)?))
            }
        }
    }

    pub fn truncate(&mut self, new_seq_len: usize) {
        match self {
            LayerKvCache::Contiguous(kv) => kv.truncate(new_seq_len),
            LayerKvCache::Paged(pkv) => pkv.truncate(new_seq_len),
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.truncate(new_seq_len),
        }
    }

    pub fn reset(&mut self) {
        match self {
            LayerKvCache::Contiguous(kv) => kv.reset(),
            LayerKvCache::Paged(pkv) => pkv.reset(),
            LayerKvCache::QuantizedPaged(qpkv) => qpkv.reset(),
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

/// Constant-memory state for a Mamba-2 SSM token mixer layer.
pub struct Mamba2State {
    /// Depthwise causal conv1d history `[1, d_conv - 1, conv_dim]`.
    pub conv_state: BackendTensor,
    /// SSM state tensor `[1, num_heads, head_dim, d_state]` in `F32`.
    pub ssm_state: BackendTensor,
    pub conv_dim: usize,
    pub d_conv: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub d_state: usize,
    pub seq_len: usize,
}

impl Mamba2State {
    pub fn new(
        backend: &dyn OpBackend,
        conv_dim: usize,
        d_conv: usize,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        dtype: DType,
    ) -> InferResult<Self> {
        let state_w = d_conv.saturating_sub(1);
        let conv_state = backend.zeros(&[1, state_w, conv_dim], dtype)?;
        let ssm_state = backend.zeros(&[1, num_heads, head_dim, d_state], DType::F32)?;
        Ok(Self {
            conv_state,
            ssm_state,
            conv_dim,
            d_conv,
            num_heads,
            head_dim,
            d_state,
            seq_len: 0,
        })
    }

    pub fn reset(&mut self, backend: &dyn OpBackend) -> InferResult<()> {
        let state_w = self.d_conv.saturating_sub(1);
        let z_conv = backend.zeros(&[1, state_w, self.conv_dim], self.conv_state.dtype())?;
        let z_ssm = backend.zeros(
            &[1, self.num_heads, self.head_dim, self.d_state],
            DType::F32,
        )?;
        self.conv_state = z_conv;
        self.ssm_state = z_ssm;
        self.seq_len = 0;
        Ok(())
    }
}

/// Lightweight host snapshot of a [`QsaState`]'s indexer state (excluding the backing KV cache)
/// for exact O(1) rollback across `micro_block_size` group boundaries during speculative MTP decode.
#[derive(Debug, Clone)]
pub struct QsaIndexerSnapshot {
    pub indexer_keys: Vec<Vec<f32>>,
    pub qwen4_compressed_k: Vec<Vec<f32>>,
    pub qwen4_tail_k: Vec<Vec<f32>>,
    pub qwen4_tail_cos0: Option<Vec<f32>>,
    pub qwen4_tail_sin0: Option<Vec<f32>>,
}

/// State for Qwen Sparse Attention (QSA): backing KV cache plus lightweight micro-block summary
/// keys (both legacy mean-key mode and Qwen4 `Qwen4MoeTextQSAIndexer` compressed-key + tail state).
pub struct QsaState {
    pub kv: LayerKvCache,
    /// Legacy micro-block (`micro_block_size`, default `4`) summary key vectors.
    pub indexer_keys: Vec<Vec<f32>>,
    pub micro_block_size: usize,
    /// Qwen4 QSA completed compressed key groups (post-`k_layernorm` + group-start partial RoPE, each `[idx_head_dim]`).
    pub qwen4_compressed_k: Vec<Vec<f32>>,
    /// Qwen4 QSA incomplete group tail (`0..compress_ratio-1` raw unnormalized `k` vectors).
    pub qwen4_tail_k: Vec<Vec<f32>>,
    /// Group-start partial RoPE `cos` saved from the first token of `qwen4_tail_k`.
    pub qwen4_tail_cos0: Option<Vec<f32>>,
    /// Group-start partial RoPE `sin` saved from the first token of `qwen4_tail_k`.
    pub qwen4_tail_sin0: Option<Vec<f32>>,
    /// Lazily populated host cache of `k_layernorm.weight` (`[idx_head_dim]`) avoiding per-token D2H.
    pub qwen4_k_norm_w: Option<Vec<f32>>,
    /// Lazily allocated device cache `[cap_groups, idx_d]` mirroring `qwen4_compressed_k` in
    /// compute dtype for zero-transpose on-NPU `linear_nt` scoring (grows geometrically 2x from 256).
    pub qwen4_comp_k_dev: Option<BackendTensor>,
    /// Number of valid leading rows already uploaded into `qwen4_comp_k_dev`.
    pub qwen4_comp_k_dev_len: usize,
    /// True after `restore_indexer` or `truncate` invalidated previously uploaded rows in
    /// `qwen4_comp_k_dev`, requiring a stream `sync()` before host-synchronous `upload_into_slice`
    /// overwrites them in-place.
    qwen4_comp_k_dev_dirty: bool,
}

impl QsaState {
    pub fn new(kv: LayerKvCache, micro_block_size: usize) -> InferResult<Self> {
        if micro_block_size == 0 {
            return Err(InferError::Shape(
                "QsaState micro_block_size must be > 0".into(),
            ));
        }
        Ok(Self {
            kv,
            indexer_keys: Vec::new(),
            micro_block_size,
            qwen4_compressed_k: Vec::new(),
            qwen4_tail_k: Vec::new(),
            qwen4_tail_cos0: None,
            qwen4_tail_sin0: None,
            qwen4_k_norm_w: None,
            qwen4_comp_k_dev: None,
            qwen4_comp_k_dev_len: 0,
            qwen4_comp_k_dev_dirty: false,
        })
    }

    pub fn push_indexer_key(&mut self, summary_key: Vec<f32>) {
        self.indexer_keys.push(summary_key);
    }

    /// Capture lightweight host snapshot of all QSA indexer keys/tails without touching KV HBM.
    pub fn snapshot_indexer(&self) -> QsaIndexerSnapshot {
        QsaIndexerSnapshot {
            indexer_keys: self.indexer_keys.clone(),
            qwen4_compressed_k: self.qwen4_compressed_k.clone(),
            qwen4_tail_k: self.qwen4_tail_k.clone(),
            qwen4_tail_cos0: self.qwen4_tail_cos0.clone(),
            qwen4_tail_sin0: self.qwen4_tail_sin0.clone(),
        }
    }

    /// Restore QSA indexer keys/tails verbatim from a prior [`QsaIndexerSnapshot`].
    ///
    /// Retains any already-allocated `qwen4_comp_k_dev` HBM slab (avoiding per-rollback
    /// allocation churn during speculative MTP decode) and resets `qwen4_comp_k_dev_len = 0`
    /// so the next [`QsaState::sync_qwen4_comp_k_dev`] cleanly overwrites valid rows in-place.
    pub fn restore_indexer(&mut self, snap: &QsaIndexerSnapshot) {
        self.indexer_keys = snap.indexer_keys.clone();
        self.qwen4_compressed_k = snap.qwen4_compressed_k.clone();
        self.qwen4_tail_k = snap.qwen4_tail_k.clone();
        self.qwen4_tail_cos0 = snap.qwen4_tail_cos0.clone();
        self.qwen4_tail_sin0 = snap.qwen4_tail_sin0.clone();
        self.qwen4_comp_k_dev_len = 0;
        if self.qwen4_comp_k_dev.is_some() {
            self.qwen4_comp_k_dev_dirty = true;
        }
    }

    /// Incrementally synchronize `self.qwen4_compressed_k` into `self.qwen4_comp_k_dev`
    /// (`[cap_groups, idx_d]` in `dtype`) and return a zero-copy `[total, idx_d]` view.
    ///
    /// Lazily allocates capacity `total.max(256).next_power_of_two()`, grows geometrically `2x`
    /// (calling `backend.sync()?` before retiring the previous device buffer), and uploads only
    /// newly appended rows `[qwen4_comp_k_dev_len..total]` via `upload_into_slice`.
    pub fn sync_qwen4_comp_k_dev(
        &mut self,
        backend: &dyn OpBackend,
        idx_d: usize,
        dtype: DType,
    ) -> InferResult<Option<BackendTensor>> {
        let total = self.qwen4_compressed_k.len();
        if total == 0 {
            return Ok(None);
        }
        if idx_d == 0 {
            return Err(InferError::Shape(
                "QsaState::sync_qwen4_comp_k_dev idx_d must be > 0".into(),
            ));
        }

        let mismatch = match &self.qwen4_comp_k_dev {
            Some(buf) => buf.dtype() != dtype || buf.shape().len() != 2 || buf.shape()[1] != idx_d,
            None => false,
        };
        if mismatch {
            backend.sync()?;
            self.qwen4_comp_k_dev = None;
            self.qwen4_comp_k_dev_len = 0;
            self.qwen4_comp_k_dev_dirty = false;
        }

        if self.qwen4_comp_k_dev_len > total {
            self.qwen4_comp_k_dev_len = 0;
            if self.qwen4_comp_k_dev.is_some() {
                self.qwen4_comp_k_dev_dirty = true;
            }
        }

        let cur_cap = self
            .qwen4_comp_k_dev
            .as_ref()
            .map(|b| b.shape()[0])
            .unwrap_or(0);
        if self.qwen4_comp_k_dev.is_none() || cur_cap < total {
            let new_cap = total.max(256).checked_next_power_of_two().ok_or_else(|| {
                InferError::Shape(format!(
                    "QsaState::sync_qwen4_comp_k_dev capacity overflow for total={total}"
                ))
            })?;
            let new_buf = backend.alloc(&[new_cap, idx_d], dtype)?;
            let old_len = self.qwen4_comp_k_dev_len;
            if let Some(ref old_buf) = self.qwen4_comp_k_dev {
                if old_len > 0 {
                    let copy_elems = old_len.checked_mul(idx_d).ok_or_else(|| {
                        InferError::Shape(
                            "QsaState::sync_qwen4_comp_k_dev copy_elems overflow".into(),
                        )
                    })?;
                    backend.copy_slice(&new_buf, 0, old_buf, 0, copy_elems)?;
                }
                // Sync stream BEFORE dropping `old_buf` so no in-flight NPU kernel reads freed HBM.
                backend.sync()?;
            }
            self.qwen4_comp_k_dev = Some(new_buf);
            self.qwen4_comp_k_dev_dirty = false;
        }

        let uploaded = self.qwen4_comp_k_dev_len;
        if uploaded < total && self.qwen4_comp_k_dev_dirty {
            // Ensure any prior asynchronous device read of `qwen4_comp_k_dev` completes before
            // host-synchronous `upload_into_slice` overwrites previously invalidated rows.
            backend.sync()?;
            self.qwen4_comp_k_dev_dirty = false;
        }
        let buf = self
            .qwen4_comp_k_dev
            .as_ref()
            .expect("qwen4_comp_k_dev initialized above");
        if uploaded < total {
            let new_rows = total - uploaded;
            let new_elems = new_rows.checked_mul(idx_d).ok_or_else(|| {
                InferError::Shape("QsaState::sync_qwen4_comp_k_dev new_elems overflow".into())
            })?;
            let mut flat = Vec::with_capacity(new_elems);
            for (row_idx, row) in self.qwen4_compressed_k[uploaded..total].iter().enumerate() {
                if row.len() != idx_d {
                    return Err(InferError::Shape(format!(
                        "QsaState::sync_qwen4_comp_k_dev row {} len {} != idx_d ({idx_d})",
                        uploaded + row_idx,
                        row.len()
                    )));
                }
                flat.extend_from_slice(row);
            }
            let new_host = HostTensor::from_f32(vec![new_rows, idx_d], &flat, dtype)?;
            let dst_off = uploaded.checked_mul(idx_d).ok_or_else(|| {
                InferError::Shape("QsaState::sync_qwen4_comp_k_dev dst_off overflow".into())
            })?;
            backend.upload_into_slice(buf, dst_off, &new_host)?;
            self.qwen4_comp_k_dev_len = total;
        }

        let view = backend.slice_dim0(buf, 0, total)?;
        Ok(Some(view))
    }

    /// Truncate backing KV cache and indexer state to `new_seq_len`.
    ///
    /// Note: rolling back across a `micro_block_size` group boundary cannot reconstruct an earlier
    /// incomplete group's raw `qwen4_tail_k` vectors after that group was already compressed and
    /// cleared; callers rolling back across group boundaries MUST restore via
    /// [`QsaState::snapshot_indexer`] / [`QsaState::restore_indexer`].
    pub fn truncate(&mut self, new_seq_len: usize) {
        self.kv.truncate(new_seq_len);
        let keep_blocks = new_seq_len.div_ceil(self.micro_block_size);
        self.indexer_keys.truncate(keep_blocks);
        let keep_qwen4_groups = new_seq_len / self.micro_block_size;
        self.qwen4_compressed_k.truncate(keep_qwen4_groups);
        let prev_dev_len = self.qwen4_comp_k_dev_len;
        self.qwen4_comp_k_dev_len = self.qwen4_comp_k_dev_len.min(self.qwen4_compressed_k.len());
        if self.qwen4_comp_k_dev.is_some() && self.qwen4_comp_k_dev_len < prev_dev_len {
            self.qwen4_comp_k_dev_dirty = true;
        }
        let keep_tail = new_seq_len % self.micro_block_size;
        if keep_tail == 0 || self.qwen4_tail_k.len() < keep_tail {
            self.qwen4_tail_k.clear();
            self.qwen4_tail_cos0 = None;
            self.qwen4_tail_sin0 = None;
        } else if self.qwen4_tail_k.len() > keep_tail {
            self.qwen4_tail_k.truncate(keep_tail);
        }
    }

    pub fn reset(&mut self, backend: &dyn OpBackend) -> InferResult<()> {
        self.kv.reset();
        self.indexer_keys.clear();
        self.qwen4_compressed_k.clear();
        self.qwen4_tail_k.clear();
        self.qwen4_tail_cos0 = None;
        self.qwen4_tail_sin0 = None;
        if self.qwen4_comp_k_dev.is_some() {
            backend.sync()?;
            self.qwen4_comp_k_dev = None;
        }
        self.qwen4_comp_k_dev_len = 0;
        self.qwen4_comp_k_dev_dirty = false;
        Ok(())
    }
}

/// Polymorphic per-layer inference state supporting hybrid full-attention, linear-attention,
/// Mamba-2 SSM, QSA sparse attention, and token-mixer-free MLP/MoE layers.
#[allow(clippy::large_enum_variant)]
pub enum LayerState {
    Kv(LayerKvCache),
    Recurrent(RecurrentState),
    Mamba2(Mamba2State),
    Qsa(QsaState),
    Empty,
}

impl LayerState {
    fn variant_name(&self) -> &'static str {
        match self {
            LayerState::Kv(_) => "Kv",
            LayerState::Recurrent(_) => "Recurrent",
            LayerState::Mamba2(_) => "Mamba2",
            LayerState::Qsa(_) => "Qsa",
            LayerState::Empty => "Empty",
        }
    }

    pub fn as_kv_mut(&mut self) -> InferResult<&mut LayerKvCache> {
        match self {
            LayerState::Kv(kv) => Ok(kv),
            other => Err(InferError::Runtime(format!(
                "expected Kv layer state, found {}",
                other.variant_name()
            ))),
        }
    }

    pub fn as_recurrent_mut(&mut self) -> InferResult<&mut RecurrentState> {
        match self {
            LayerState::Recurrent(rec) => Ok(rec),
            other => Err(InferError::Runtime(format!(
                "expected Recurrent layer state, found {}",
                other.variant_name()
            ))),
        }
    }

    pub fn as_mamba2_mut(&mut self) -> InferResult<&mut Mamba2State> {
        match self {
            LayerState::Mamba2(m2) => Ok(m2),
            other => Err(InferError::Runtime(format!(
                "expected Mamba2 layer state, found {}",
                other.variant_name()
            ))),
        }
    }

    pub fn as_qsa_mut(&mut self) -> InferResult<&mut QsaState> {
        match self {
            LayerState::Qsa(qsa) => Ok(qsa),
            other => Err(InferError::Runtime(format!(
                "expected Qsa layer state, found {}",
                other.variant_name()
            ))),
        }
    }

    pub fn reset(&mut self, backend: &dyn OpBackend) -> InferResult<()> {
        match self {
            LayerState::Kv(kv) => {
                kv.reset();
                Ok(())
            }
            LayerState::Recurrent(rec) => rec.reset(backend),
            LayerState::Mamba2(m2) => m2.reset(backend),
            LayerState::Qsa(qsa) => qsa.reset(backend),
            LayerState::Empty => Ok(()),
        }
    }
}

/// Complete model generation state across all layers.
pub struct ModelState {
    pub layers: Vec<LayerState>,
    /// Optional per-layer Qwen4 PLE recurrent N-gram & dilated-conv state (`len == layers.len()`).
    pub ple_states: Vec<Option<Qwen4PleState>>,
    max_seq_len: usize,
    seq_len: usize,
    /// Multimodal MRoPE position offset (`next_rope_pos = seq_len + rope_delta`):
    /// zero for text-only sequences; negative after 2D/3D image spans where `T*H*W` visual tokens
    /// occupy fewer 1D RoPE steps (`max(T, H, W)`) than KV slots.
    rope_delta: isize,
    /// Full token history seen by this state (enables bit-exact N-gram `ExternalLookup` across
    /// chunked prefill, decode, and speculative MTP rollbacks).
    token_history: Vec<u32>,
}

impl ModelState {
    pub fn new(layers: Vec<LayerState>, max_seq_len: usize) -> Self {
        let num_layers = layers.len();
        Self {
            layers,
            ple_states: vec![None; num_layers],
            max_seq_len,
            seq_len: 0,
            rope_delta: 0,
            token_history: Vec::new(),
        }
    }

    /// Attach a [`Qwen4PleState`] to layer `layer_idx`.
    pub fn set_ple_state(&mut self, layer_idx: usize, ple_state: Qwen4PleState) -> InferResult<()> {
        let len = self.ple_states.len();
        let slot = self.ple_states.get_mut(layer_idx).ok_or_else(|| {
            InferError::Runtime(format!("ple_state index {layer_idx} out of bounds ({len})"))
        })?;
        *slot = Some(ple_state);
        Ok(())
    }

    /// Borrow mutable [`Qwen4PleState`] for layer `layer_idx` if present.
    pub fn ple_state_mut(&mut self, layer_idx: usize) -> Option<&mut Qwen4PleState> {
        self.ple_states.get_mut(layer_idx).and_then(Option::as_mut)
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn rope_delta(&self) -> isize {
        self.rope_delta
    }

    pub fn set_rope_delta(&mut self, delta: isize) {
        self.rope_delta = delta;
    }

    /// Continuous 1D RoPE position for the next token (`(seq_len as isize + rope_delta).max(0)`).
    pub fn next_rope_pos(&self) -> usize {
        (self.seq_len as isize + self.rope_delta).max(0) as usize
    }

    pub fn advance_seq_len(&mut self, delta: usize) {
        self.seq_len += delta;
    }

    pub fn set_seq_len(&mut self, seq_len: usize) {
        self.seq_len = seq_len;
    }

    pub fn token_history(&self) -> &[u32] {
        &self.token_history
    }

    pub fn record_tokens(&mut self, tokens: &[u32]) {
        self.token_history.extend_from_slice(tokens);
    }

    pub fn set_token_history(&mut self, tokens: Vec<u32>) {
        self.token_history = tokens;
    }

    /// Returns `true` if every layer supports O(1) rollback (`Kv` or `Empty`) and no layer holds
    /// stateful `Qwen4PleState`.
    ///
    /// `Qsa` and `Qwen4PleState` return `false` so speculative MTP rollback falls back to exact
    /// `PrefixSnapshot` restoration, preserving partial micro-block keys and PLE conv state verbatim.
    pub fn supports_fast_rollback(&self) -> bool {
        self.layers
            .iter()
            .all(|l| matches!(l, LayerState::Kv(_) | LayerState::Empty))
            && self.ple_states.iter().all(Option::is_none)
    }

    /// O(1) rollback for pure KV / Empty states (used by lossless speculative MTP decode).
    /// Returns `false` without mutating if any layer holds irreversible recurrent/Mamba2/QSA state.
    pub fn truncate_kv_only(&mut self, new_seq_len: usize) -> bool {
        if !self.supports_fast_rollback() {
            return false;
        }
        for layer in &mut self.layers {
            match layer {
                LayerState::Kv(kv) => kv.truncate(new_seq_len),
                LayerState::Empty => {}
                LayerState::Recurrent(_) | LayerState::Mamba2(_) | LayerState::Qsa(_) => {
                    unreachable!()
                }
            }
        }
        if new_seq_len < self.seq_len {
            self.seq_len = new_seq_len;
        }
        self.token_history.truncate(new_seq_len);
        true
    }

    pub fn layer_mut(&mut self, idx: usize) -> InferResult<&mut LayerState> {
        let len = self.layers.len();
        self.layers.get_mut(idx).ok_or_else(|| {
            InferError::Runtime(format!("layer state index {idx} out of bounds ({len})"))
        })
    }

    pub fn reset(&mut self, backend: &dyn OpBackend) -> InferResult<()> {
        for layer in &mut self.layers {
            layer.reset(backend)?;
        }
        for ple in self.ple_states.iter_mut().flatten() {
            ple.reset();
        }
        self.seq_len = 0;
        self.rope_delta = 0;
        self.token_history.clear();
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

    #[test]
    fn quantized_paged_kv_f8e4m3_and_i8_halve_hbm_and_preserve_accuracy() {
        let b = CpuMockBackend::new(DType::F32);
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let max_seq = 64usize;
        let block_size = 4usize;

        for kv_dtype in [KvCacheDType::F8E4M3, KvCacheDType::I8] {
            let mut ref_paged =
                PagedKvCache::new(&b, num_kv_heads, max_seq, head_dim, block_size, DType::BF16)
                    .unwrap();
            let mut q_paged = QuantizedPagedKvCache::new(
                &b,
                num_kv_heads,
                max_seq,
                head_dim,
                block_size,
                kv_dtype,
                DType::F32,
            )
            .unwrap();

            assert_eq!(q_paged.pool_blocks(), 2);
            // ~2x HBM compression vs BF16 (132B vs 256B per head per token at head_dim=128).
            assert!(
                q_paged.byte_len() * 19 < ref_paged.byte_len() * 10,
                "expected ~2x HBM reduction for {kv_dtype:?}: q={} vs bf16={}",
                q_paged.byte_len(),
                ref_paged.byte_len()
            );

            // Prefill 9 tokens (triggers 2 -> 4 block growth) + append 5 more tokens (14 total).
            let k_pre = b
                .upload(
                    &HostTensor::from_f32(
                        vec![1, 9, num_kv_heads, head_dim],
                        &det_vals(9 * num_kv_heads * head_dim, 701),
                        DType::F32,
                    )
                    .unwrap(),
                )
                .unwrap();
            let v_pre = b
                .upload(
                    &HostTensor::from_f32(
                        vec![1, 9, num_kv_heads, head_dim],
                        &det_vals(9 * num_kv_heads * head_dim, 702),
                        DType::F32,
                    )
                    .unwrap(),
                )
                .unwrap();
            let k_pre_bf16 = b.cast(&k_pre, DType::BF16).unwrap();
            let v_pre_bf16 = b.cast(&v_pre, DType::BF16).unwrap();

            assert_eq!(ref_paged.append_bsnd(&b, &k_pre_bf16, &v_pre_bf16).unwrap(), 9);
            assert_eq!(q_paged.append_bsnd(&b, &k_pre, &v_pre).unwrap(), 9);
            assert_eq!(q_paged.pool_blocks(), 4);

            for step in 0..5usize {
                let k1 = b
                    .upload(
                        &HostTensor::from_f32(
                            vec![1, 1, num_kv_heads, head_dim],
                            &det_vals(num_kv_heads * head_dim, 800 + step as u64),
                            DType::F32,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                let v1 = b
                    .upload(
                        &HostTensor::from_f32(
                            vec![1, 1, num_kv_heads, head_dim],
                            &det_vals(num_kv_heads * head_dim, 900 + step as u64),
                            DType::F32,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                ref_paged
                    .append_bsnd(&b, &b.cast(&k1, DType::BF16).unwrap(), &b.cast(&v1, DType::BF16).unwrap())
                    .unwrap();
                q_paged.append_bsnd(&b, &k1, &v1).unwrap();
            }

            assert_eq!(q_paged.seq_len, 14);
            assert_eq!(q_paged.active_blocks(), 4);

            let (ref_k, ref_v) = ref_paged.slice_valid_prefix_bnsd(&b).unwrap();
            let (dq_k, dq_v) = q_paged.dequantize_valid_bnsd(&b).unwrap();
            assert_eq!(dq_k.shape(), &[1, num_kv_heads, 14, head_dim]);
            assert_eq!(dq_v.shape(), &[1, num_kv_heads, 14, head_dim]);

            let rk = b.download(&ref_k).unwrap().to_f32_vec().unwrap();
            let rv = b.download(&ref_v).unwrap().to_f32_vec().unwrap();
            let qk = b.download(&dq_k).unwrap().to_f32_vec().unwrap();
            let qv = b.download(&dq_v).unwrap().to_f32_vec().unwrap();

            assert!(
                cosine_similarity(&rk, &qk) > 0.998,
                "{kv_dtype:?} K cosine={}",
                cosine_similarity(&rk, &qk)
            );
            assert!(
                cosine_similarity(&rv, &qv) > 0.998,
                "{kv_dtype:?} V cosine={}",
                cosine_similarity(&rv, &qv)
            );

            q_paged.reset();
            assert_eq!(q_paged.seq_len, 0);
            assert_eq!(q_paged.active_blocks(), 0);
        }
    }

    #[test]
    fn unified_layer_state_variants_accessors_and_reset() {
        let b = CpuMockBackend::new(DType::F32);
        let qkv = LayerKvCache::new(
            &b,
            2,
            32,
            8,
            DType::F32,
            KvCacheMode::QuantizedPaged {
                block_size: 4,
                kv_dtype: KvCacheDType::F8E4M3,
            },
        )
        .unwrap();
        let mut qsa = QsaState::new(
            LayerKvCache::new(&b, 2, 32, 8, DType::F32, KvCacheMode::Contiguous).unwrap(),
            DEFAULT_QSA_MICRO_BLOCK_SIZE,
        )
        .unwrap();
        qsa.push_indexer_key(vec![1.0, 2.0, 3.0, 4.0]);

        let mut m2 = Mamba2State::new(&b, 16, 4, 2, 8, 16, DType::F32).unwrap();
        m2.seq_len = 7;

        let mut model_state = ModelState::new(
            vec![
                LayerState::Kv(qkv),
                LayerState::Mamba2(m2),
                LayerState::Qsa(qsa),
                LayerState::Empty,
            ],
            32,
        );
        model_state.advance_seq_len(7);

        assert!(model_state.layer_mut(0).unwrap().as_kv_mut().is_ok());
        assert!(model_state.layer_mut(0).unwrap().as_mamba2_mut().is_err());
        assert!(model_state.layer_mut(1).unwrap().as_mamba2_mut().is_ok());
        assert!(model_state.layer_mut(2).unwrap().as_qsa_mut().is_ok());
        assert!(model_state.layer_mut(3).unwrap().as_kv_mut().is_err());

        model_state.reset(&b).unwrap();
        assert_eq!(model_state.seq_len(), 0);
        assert_eq!(model_state.layer_mut(1).unwrap().as_mamba2_mut().unwrap().seq_len, 0);
        assert!(model_state
            .layer_mut(2)
            .unwrap()
            .as_qsa_mut()
            .unwrap()
            .indexer_keys
            .is_empty());
    }

    #[test]
    fn gqa_attention_quantized_paged_matches_contiguous_decode() {
        use crate::core::backend::LinearWeight;
        use crate::primitives::pos_emb::RopeTable;
        use crate::primitives::token_mixer::GqaAttention;

        let b = CpuMockBackend::new(DType::F32);
        let hidden = 16usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 8usize;
        let max_seq = 32usize;

        let mk_lin = |in_f: usize, out_f: usize, seed: u64| {
            let w = b
                .upload_weight(
                    &HostTensor::from_f32(vec![in_f, out_f], &det_vals(in_f * out_f, seed), DType::F32)
                        .unwrap(),
                )
                .unwrap();
            LinearWeight::dense(w, in_f, out_f, None)
        };

        let attn = GqaAttention {
            q_proj: mk_lin(hidden, num_heads * head_dim, 11),
            k_proj: mk_lin(hidden, num_kv_heads * head_dim, 12),
            v_proj: mk_lin(hidden, num_kv_heads * head_dim, 13),
            o_proj: mk_lin(num_heads * head_dim, hidden, 14),
            q_norm: None,
            k_norm: None,
            num_heads,
            num_kv_heads,
            head_dim,
            attn_output_gate: false,
            scale: 1.0 / (head_dim as f64).sqrt(),
        };
        let rope = RopeTable::new(&b, max_seq, head_dim, 10_000.0, 1.0).unwrap();

        let mut kv_ref =
            LayerKvCache::new(&b, num_kv_heads, max_seq, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap();
        let mut kv_fp8 = LayerKvCache::new(
            &b,
            num_kv_heads,
            max_seq,
            head_dim,
            DType::F32,
            KvCacheMode::QuantizedPaged {
                block_size: 4,
                kv_dtype: KvCacheDType::F8E4M3,
            },
        )
        .unwrap();

        // Prefill 6 tokens
        let x_pre = b
            .upload(&HostTensor::from_f32(vec![6, hidden], &det_vals(6 * hidden, 21), DType::F32).unwrap())
            .unwrap();
        let y_pre_ref = attn.forward(&b, &x_pre, &rope, 0, &mut kv_ref).unwrap();
        let y_pre_fp8 = attn.forward(&b, &x_pre, &rope, 0, &mut kv_fp8).unwrap();
        assert_eq!(
            max_abs_err(
                &b.download(&y_pre_ref).unwrap().to_f32_vec().unwrap(),
                &b.download(&y_pre_fp8).unwrap().to_f32_vec().unwrap(),
            ),
            0.0
        );

        // Decode 1 token at pos 6 against QuantizedPaged FP8 KV cache
        let x_dec = b
            .upload(&HostTensor::from_f32(vec![1, hidden], &det_vals(hidden, 22), DType::F32).unwrap())
            .unwrap();
        let y_dec_ref = attn.forward(&b, &x_dec, &rope, 6, &mut kv_ref).unwrap();
        let y_dec_fp8 = attn.forward(&b, &x_dec, &rope, 6, &mut kv_fp8).unwrap();
        let v_ref = b.download(&y_dec_ref).unwrap().to_f32_vec().unwrap();
        let v_fp8 = b.download(&y_dec_fp8).unwrap().to_f32_vec().unwrap();
        assert!(
            cosine_similarity(&v_ref, &v_fp8) > 0.999,
            "GQA FP8 QuantizedPaged decode cosine={}",
            cosine_similarity(&v_ref, &v_fp8)
        );
    }

    #[test]
    fn qsa_disables_fast_rollback_and_snapshot_preserves_exact_indexer_keys() {
        let b = CpuMockBackend::new(DType::F32);
        let num_kv_heads = 2usize;
        let head_dim = 8usize;
        let max_seq = 32usize;

        let mut qsa = QsaState::new(
            LayerKvCache::new(&b, num_kv_heads, max_seq, head_dim, DType::F32, KvCacheMode::Contiguous)
                .unwrap(),
            DEFAULT_QSA_MICRO_BLOCK_SIZE,
        )
        .unwrap();
        let k5 = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, num_kv_heads, 5, head_dim],
                    &det_vals(5 * num_kv_heads * head_dim, 31),
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let v5 = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, num_kv_heads, 5, head_dim],
                    &det_vals(5 * num_kv_heads * head_dim, 32),
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        match &mut qsa.kv {
            LayerKvCache::Contiguous(c) => {
                c.append(&b, &k5, &v5).unwrap();
            }
            _ => unreachable!(),
        }
        // Micro-block 0 (tokens 0..4) complete, micro-block 1 (token 4) partial summary key.
        let orig_keys = vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.9, -0.5, 0.25, 0.75]];
        for key in &orig_keys {
            qsa.push_indexer_key(key.clone());
        }

        let mut state = ModelState::new(vec![LayerState::Qsa(qsa)], max_seq);
        state.advance_seq_len(5);

        // P0-1: QSA MUST NOT use fast O(1) rollback because partial micro-block summaries would corrupt.
        assert!(!state.supports_fast_rollback());
        assert!(!state.truncate_kv_only(5));

        let snap = PrefixSnapshot::capture_from_state(&b, &state).unwrap();

        // Simulate 2 speculative draft tokens mutating KV and overwriting partial micro-block 1 key!
        let k2 = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, num_kv_heads, 2, head_dim],
                    &det_vals(2 * num_kv_heads * head_dim, 33),
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        let v2 = b
            .upload(
                &HostTensor::from_f32(
                    vec![1, num_kv_heads, 2, head_dim],
                    &det_vals(2 * num_kv_heads * head_dim, 34),
                    DType::F32,
                )
                .unwrap(),
            )
            .unwrap();
        {
            let qsa_mut = state.layer_mut(0).unwrap().as_qsa_mut().unwrap();
            match &mut qsa_mut.kv {
                LayerKvCache::Contiguous(c) => {
                    c.append(&b, &k2, &v2).unwrap();
                }
                _ => unreachable!(),
            }
            qsa_mut.indexer_keys[1] = vec![99.0, 99.0, 99.0, 99.0];
        }
        state.advance_seq_len(2);

        // Exact snapshot rollback restores seq_len and exact partial micro-block indexer_keys.
        snap.restore_into_state(&b, &mut state).unwrap();
        assert_eq!(state.seq_len(), 5);
        let qsa_restored = state.layer_mut(0).unwrap().as_qsa_mut().unwrap();
        assert_eq!(qsa_restored.kv.seq_len(), 5);
        assert_eq!(qsa_restored.indexer_keys, orig_keys);
    }

    #[test]
    fn quantized_paged_kv_subnormal_amax_produces_zero_nans() {
        let b = CpuMockBackend::new(DType::F32);
        let num_kv_heads = 2usize;
        let head_dim = 8usize;
        // Mix exact zeros with subnormal 1e-38 so `max_q / amax` overflows f32 to +Inf if unguarded.
        let mut tiny = vec![0.0f32; num_kv_heads * head_dim];
        tiny[0] = 1e-38f32;
        tiny[3] = -1e-38f32;
        tiny[head_dim + 1] = 1e-38f32;

        let k_tiny = b
            .upload(&HostTensor::from_f32(vec![1, 1, num_kv_heads, head_dim], &tiny, DType::F32).unwrap())
            .unwrap();
        let v_tiny = b
            .upload(&HostTensor::from_f32(vec![1, 1, num_kv_heads, head_dim], &tiny, DType::F32).unwrap())
            .unwrap();

        for kv_dtype in [KvCacheDType::F8E4M3, KvCacheDType::I8] {
            let mut qkv = QuantizedPagedKvCache::new(
                &b,
                num_kv_heads,
                16,
                head_dim,
                4,
                kv_dtype,
                DType::F32,
            )
            .unwrap();
            qkv.append_bsnd(&b, &k_tiny, &v_tiny).unwrap();
            // Verify active-block-only dequantization (`active_blocks=1 < pool_blocks=2`).
            assert_eq!(qkv.active_blocks(), 1);
            assert_eq!(qkv.pool_blocks(), 2);
            let (dk, dv) = qkv.dequantize_valid_bnsd(&b).unwrap();
            let kv_k = b.download(&dk).unwrap().to_f32_vec().unwrap();
            let kv_v = b.download(&dv).unwrap().to_f32_vec().unwrap();
            assert!(
                kv_k.iter().all(|v| v.is_finite()),
                "{kv_dtype:?} subnormal K contained NaN/Inf: {kv_k:?}"
            );
            assert!(
                kv_v.iter().all(|v| v.is_finite()),
                "{kv_dtype:?} subnormal V contained NaN/Inf: {kv_v:?}"
            );
        }
    }

    #[test]
    fn kv_cache_append_validates_shape_and_checked_overflow() {
        let b = CpuMockBackend::new(DType::F32);
        let mut kv = KvCache::new(&b, 2, 8, 4, DType::F32).unwrap();
        let bad_rank = b.zeros(&[2, 1, 4], DType::F32).unwrap();
        assert!(kv.append(&b, &bad_rank, &bad_rank).is_err());

        let k_ok = b.zeros(&[1, 2, 2, 4], DType::F32).unwrap();
        let v_mismatch = b.zeros(&[1, 2, 3, 4], DType::F32).unwrap();
        assert!(kv.append(&b, &k_ok, &v_mismatch).is_err());

        let bad_heads = b.zeros(&[1, 3, 2, 4], DType::F32).unwrap();
        assert!(kv.append(&b, &bad_heads, &bad_heads).is_err());
    }

    #[test]
    fn gather_tokens_bnsd_exact_across_all_kv_modes_and_qsa_snapshot_rollback() {
        let b = CpuMockBackend::new(DType::F32);
        let (n_kv, seq_len, d) = (2usize, 15usize, 4usize);
        let k_vals: Vec<f32> = (0..seq_len * n_kv * d)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let v_vals: Vec<f32> = (0..seq_len * n_kv * d)
            .map(|i| ((i as f32) * 0.19).cos())
            .collect();
        let k_bsnd = b
            .upload(&HostTensor::from_f32(vec![1, seq_len, n_kv, d], &k_vals, DType::F32).unwrap())
            .unwrap();
        let v_bsnd = b
            .upload(&HostTensor::from_f32(vec![1, seq_len, n_kv, d], &v_vals, DType::F32).unwrap())
            .unwrap();
        let k_bnsd = b.transpose_bsnd_to_bnsd(&k_bsnd).unwrap();
        let v_bnsd = b.transpose_bsnd_to_bnsd(&v_bsnd).unwrap();

        let mut kv_c = LayerKvCache::new(&b, n_kv, 32, d, DType::F32, KvCacheMode::Contiguous).unwrap();
        let mut kv_p = LayerKvCache::new(&b, n_kv, 32, d, DType::F32, KvCacheMode::Paged { block_size: 4 }).unwrap();
        let mut kv_q = LayerKvCache::new(
            &b,
            n_kv,
            32,
            d,
            DType::F32,
            KvCacheMode::QuantizedPaged {
                block_size: 4,
                kv_dtype: KvCacheDType::F8E4M3,
            },
        )
        .unwrap();

        if let LayerKvCache::Contiguous(ref mut c) = kv_c {
            c.append(&b, &k_bnsd, &v_bnsd).unwrap();
        }
        if let LayerKvCache::Paged(ref mut p) = kv_p {
            p.append_bsnd(&b, &k_bsnd, &v_bsnd).unwrap();
        }
        if let LayerKvCache::QuantizedPaged(ref mut q) = kv_q {
            q.append_bsnd(&b, &k_bsnd, &v_bsnd).unwrap();
        }

        let sel = [0usize, 3, 4, 7, 11, 14];
        let (kc, vc) = kv_c.gather_tokens_bnsd(&b, &sel).unwrap();
        let (kp, vp) = kv_p.gather_tokens_bnsd(&b, &sel).unwrap();
        let (kq, vq) = kv_q.gather_tokens_bnsd(&b, &sel).unwrap();
        assert_eq!(kc.shape(), &[1, n_kv, sel.len(), d]);
        assert_eq!(kp.shape(), &[1, n_kv, sel.len(), d]);
        assert_eq!(kq.shape(), &[1, n_kv, sel.len(), d]);

        let kc_v = b.download(&kc).unwrap().to_f32_vec().unwrap();
        let kp_v = b.download(&kp).unwrap().to_f32_vec().unwrap();
        let vc_v = b.download(&vc).unwrap().to_f32_vec().unwrap();
        let vp_v = b.download(&vp).unwrap().to_f32_vec().unwrap();
        let kq_v = b.download(&kq).unwrap().to_f32_vec().unwrap();
        let vq_v = b.download(&vq).unwrap().to_f32_vec().unwrap();

        assert_eq!(kc_v, kp_v, "Contiguous vs Paged gather K must be bit-exact");
        assert_eq!(vc_v, vp_v, "Contiguous vs Paged gather V must be bit-exact");
        assert!(
            kc_v.iter().zip(kq_v.iter()).all(|(a, b)| (a - b).abs() < 0.08),
            "QuantizedPaged FP8 gather K diverged"
        );
        assert!(
            vc_v.iter().zip(vq_v.iter()).all(|(a, b)| (a - b).abs() < 0.08),
            "QuantizedPaged FP8 gather V diverged"
        );
        // Out-of-bounds & empty positions must cleanly error.
        assert!(kv_c.gather_tokens_bnsd(&b, &[]).is_err());
        assert!(kv_p.gather_tokens_bnsd(&b, &[seq_len]).is_err());
        assert!(kv_q.gather_tokens_bnsd(&b, &[seq_len]).is_err());

        // Verify QsaState snapshot/restore & crossing-boundary truncate safety.
        let mut qsa = QsaState::new(kv_p, 4).unwrap();
        qsa.qwen4_tail_k = vec![vec![1.0; 4], vec![2.0; 4], vec![3.0; 4]];
        qsa.qwen4_tail_cos0 = Some(vec![1.0; 2]);
        qsa.qwen4_tail_sin0 = Some(vec![0.0; 2]);
        let snap = qsa.snapshot_indexer();
        // Simulate crossing compress_ratio=4 boundary (group 0 compressed, tail cleared).
        qsa.qwen4_compressed_k.push(vec![0.5; 4]);
        qsa.qwen4_tail_k.clear();
        qsa.qwen4_tail_cos0 = None;
        qsa.qwen4_tail_sin0 = None;
        // Truncate back to 3 without snapshot clears mismatched tail safely; restore_indexer recovers exact 3-elem tail.
        qsa.truncate(3);
        assert!(qsa.qwen4_compressed_k.is_empty());
        assert!(qsa.qwen4_tail_k.is_empty());
        assert!(qsa.qwen4_tail_cos0.is_none());
        qsa.restore_indexer(&snap);
        assert_eq!(qsa.qwen4_tail_k.len(), 3);
        assert_eq!(qsa.qwen4_tail_cos0.as_deref(), Some(&[1.0f32, 1.0][..]));
    }

    #[test]
    fn qsa_state_sync_qwen4_comp_k_dev_growth_truncate_and_reset() {
        let b = CpuMockBackend::new(DType::F32);
        let kv = LayerKvCache::new(&b, 2, 16, 4, DType::F32, KvCacheMode::Contiguous).unwrap();
        let mut qsa = QsaState::new(kv, 4).unwrap();
        let idx_d = 8usize;

        // Empty returns Ok(None) without allocating device memory.
        assert!(qsa.sync_qwen4_comp_k_dev(&b, idx_d, DType::F32).unwrap().is_none());
        assert!(qsa.qwen4_comp_k_dev.is_none());

        // Push 10 rows -> allocates initial capacity 256, uploads 10 rows.
        for g in 0..10usize {
            qsa.qwen4_compressed_k.push(det_vals(idx_d, 1000 + g as u64));
        }
        let v10 = qsa.sync_qwen4_comp_k_dev(&b, idx_d, DType::F32).unwrap().unwrap();
        assert_eq!(v10.shape(), &[10, idx_d]);
        assert_eq!(qsa.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[256, idx_d]);
        assert_eq!(qsa.qwen4_comp_k_dev_len, 10);

        // Push 250 more rows (total 260 > 256) -> grows 256 -> 512 preserving leading rows bit-exact.
        for g in 10..260usize {
            qsa.qwen4_compressed_k.push(det_vals(idx_d, 1000 + g as u64));
        }
        let v260 = qsa.sync_qwen4_comp_k_dev(&b, idx_d, DType::F32).unwrap().unwrap();
        assert_eq!(v260.shape(), &[260, idx_d]);
        assert_eq!(qsa.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[512, idx_d]);
        assert_eq!(qsa.qwen4_comp_k_dev_len, 260);
        let got = b.download(&v260).unwrap().to_f32_vec().unwrap();
        let expected: Vec<f32> = qsa.qwen4_compressed_k.iter().flatten().copied().collect();
        assert_eq!(got, expected);

        // Truncate back to 100 groups (400 tokens) and overwrite groups 100..102 -> exact match.
        qsa.truncate(400);
        assert_eq!(qsa.qwen4_compressed_k.len(), 100);
        assert_eq!(qsa.qwen4_comp_k_dev_len, 100);
        qsa.qwen4_compressed_k.push(det_vals(idx_d, 9001));
        qsa.qwen4_compressed_k.push(det_vals(idx_d, 9002));
        let v102 = qsa.sync_qwen4_comp_k_dev(&b, idx_d, DType::F32).unwrap().unwrap();
        assert_eq!(v102.shape(), &[102, idx_d]);
        assert_eq!(qsa.qwen4_comp_k_dev_len, 102);
        let got2 = b.download(&v102).unwrap().to_f32_vec().unwrap();
        let exp2: Vec<f32> = qsa.qwen4_compressed_k.iter().flatten().copied().collect();
        assert_eq!(got2, exp2);

        // Snapshot before speculative divergence, mutate rows, then `restore_indexer`:
        // MUST retain `qwen4_comp_k_dev` allocated (zero HBM realloc churn) while resetting
        // `qwen4_comp_k_dev_len == 0` so the next `sync_qwen4_comp_k_dev` cleanly overwrites rows!
        let snap102 = qsa.snapshot_indexer();
        qsa.qwen4_compressed_k[100] = det_vals(idx_d, 9999);
        qsa.qwen4_compressed_k.push(det_vals(idx_d, 9998));
        let _ = qsa.sync_qwen4_comp_k_dev(&b, idx_d, DType::F32).unwrap();
        assert_eq!(qsa.qwen4_comp_k_dev_len, 103);

        qsa.restore_indexer(&snap102);
        assert!(qsa.qwen4_comp_k_dev.is_some());
        assert_eq!(qsa.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[512, idx_d]);
        assert_eq!(qsa.qwen4_comp_k_dev_len, 0);

        let v_restored = qsa.sync_qwen4_comp_k_dev(&b, idx_d, DType::F32).unwrap().unwrap();
        assert_eq!(v_restored.shape(), &[102, idx_d]);
        assert_eq!(qsa.qwen4_comp_k_dev.as_ref().unwrap().shape(), &[512, idx_d]);
        assert_eq!(qsa.qwen4_comp_k_dev_len, 102);
        let got_restored = b.download(&v_restored).unwrap().to_f32_vec().unwrap();
        assert_eq!(got_restored, exp2);

        // Reset releases device cache cleanly.
        qsa.reset(&b).unwrap();
        assert!(qsa.qwen4_comp_k_dev.is_none());
        assert_eq!(qsa.qwen4_comp_k_dev_len, 0);
    }
}
