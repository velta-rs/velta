use std::sync::{Arc, Mutex};

use crate::core::offload::{PackedExpertDesc, PinnedBuffer, PinnedExpertWeights, StagedExpertWeights};
use crate::core::tensor::{num_elems_of, topk_indices, DType, HostTensor, Layout};
use crate::error::{InferError, InferResult};

/// CPU-resident mutable shared buffer slice backing `BackendStorage::Cpu`.
#[derive(Clone)]
pub struct CpuBuffer {
    pub(crate) data: Arc<Mutex<Vec<u8>>>,
    pub(crate) byte_offset: usize,
    pub(crate) byte_len: usize,
}

impl CpuBuffer {
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        let byte_len = bytes.len();
        Self {
            data: Arc::new(Mutex::new(bytes)),
            byte_offset: 0,
            byte_len,
        }
    }

    pub fn subslice(&self, offset: usize, len: usize) -> InferResult<Self> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.byte_len)
        {
            return Err(InferError::Shape(format!(
                "CpuBuffer subslice [{offset}..+{len}] out of bounds ({})",
                self.byte_len
            )));
        }
        Ok(Self {
            data: Arc::clone(&self.data),
            byte_offset: self.byte_offset + offset,
            byte_len: len,
        })
    }

    pub fn read_bytes(&self) -> Vec<u8> {
        let guard = self.data.lock().expect("CpuBuffer mutex poisoned");
        guard[self.byte_offset..self.byte_offset + self.byte_len].to_vec()
    }

    pub fn write_bytes(&self, src: &[u8]) -> InferResult<()> {
        if src.len() != self.byte_len {
            return Err(InferError::Shape(format!(
                "CpuBuffer write length mismatch: expected {}, got {}",
                self.byte_len,
                src.len()
            )));
        }
        let mut guard = self.data.lock().expect("CpuBuffer mutex poisoned");
        guard[self.byte_offset..self.byte_offset + self.byte_len].copy_from_slice(src);
        Ok(())
    }

    pub fn write_bytes_at(&self, byte_offset: usize, src: &[u8]) -> InferResult<()> {
        if byte_offset
            .checked_add(src.len())
            .is_none_or(|end| end > self.byte_len)
        {
            return Err(InferError::Shape(format!(
                "CpuBuffer write_bytes_at [{byte_offset}..+{}) out of bounds ({})",
                src.len(),
                self.byte_len
            )));
        }
        let mut guard = self.data.lock().expect("CpuBuffer mutex poisoned");
        let abs = self.byte_offset + byte_offset;
        guard[abs..abs + src.len()].copy_from_slice(src);
        Ok(())
    }
}

/// Physical storage backing a `BackendTensor`.
#[derive(Clone)]
pub enum BackendStorage {
    Cpu(CpuBuffer),
    Cann(velta_cann::TensorView),
}

/// Handle to a tensor managed by an `OpBackend` (CPU mock or Ascend CANN NPU).
#[derive(Clone)]
pub struct BackendTensor {
    pub(crate) storage: BackendStorage,
    shape: Vec<usize>,
    dtype: DType,
    layout: Layout,
}

impl std::fmt::Debug for BackendTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self.storage {
            BackendStorage::Cpu(_) => "Cpu",
            BackendStorage::Cann(_) => "Cann",
        };
        f.debug_struct("BackendTensor")
            .field("backend", &kind)
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("layout", &self.layout)
            .finish()
    }
}

impl BackendTensor {
    pub fn from_cpu(buf: CpuBuffer, shape: Vec<usize>, dtype: DType) -> InferResult<Self> {
        let expected = dtype.byte_len(num_elems_of(&shape));
        if buf.byte_len != expected {
            return Err(InferError::Shape(format!(
                "CPU tensor byte length mismatch for {shape:?} ({dtype:?}): expected {expected}, got {}",
                buf.byte_len
            )));
        }
        Ok(Self {
            storage: BackendStorage::Cpu(buf),
            shape,
            dtype,
            layout: Layout::Dense,
        })
    }

    pub fn from_cann(
        view: velta_cann::TensorView,
        shape: Vec<usize>,
        dtype: DType,
        layout: Layout,
    ) -> Self {
        Self {
            storage: BackendStorage::Cann(view),
            shape,
            dtype,
            layout,
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    pub fn num_elems(&self) -> usize {
        num_elems_of(&self.shape)
    }

    pub fn as_cpu(&self) -> InferResult<&CpuBuffer> {
        match &self.storage {
            BackendStorage::Cpu(buf) => Ok(buf),
            BackendStorage::Cann(_) => Err(InferError::Runtime(
                "expected CPU BackendTensor, got CANN tensor".into(),
            )),
        }
    }

    pub fn as_cann(&self) -> InferResult<&velta_cann::TensorView> {
        match &self.storage {
            BackendStorage::Cann(view) => Ok(view),
            BackendStorage::Cpu(_) => Err(InferError::Runtime(
                "expected CANN BackendTensor, got CPU tensor".into(),
            )),
        }
    }
}

/// Opaque handle to a captured static execution graph (CANN `AclGraph`) together with all
/// intermediate device buffers pinned alive for the graph's replay lifetime.
pub enum CapturedGraph {
    Cann {
        graph: velta_cann::AclGraph,
        _pinned_bufs: Vec<velta_cann::DeviceBuffer>,
    },
}

/// Boxed payload for dense `[K, N]` linear projections.
#[derive(Clone)]
pub struct DenseLinearData {
    /// Contiguous `[K, N]` weight matrix.
    pub weight_kn: BackendTensor,
    pub in_features: usize,
    pub out_features: usize,
    pub bias: Option<BackendTensor>,
}

/// Boxed payload for per-group W4A16/W8A16 quantized linear projections.
#[derive(Clone)]
pub struct QuantLinearData {
    /// Contiguous `[K, N]` weight matrix in `I4` (packed 2-per-byte) or `I8`.
    pub weight_kn: BackendTensor,
    /// Per-group scale `[num_groups, N]` in compute dtype.
    pub scale: BackendTensor,
    /// Optional per-group offset `[num_groups, N]` matching `(w + offset) * scale`.
    pub offset: Option<BackendTensor>,
    /// Group size (`0` = per-channel, or positive multiple of 32).
    pub group_size: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub bias: Option<BackendTensor>,
}

/// Boxed payload for block-wise FP8 E4M3FN linear projections (`[K, N]` `F8E4M3FN` + `[Gk, Gn]` `F32`).
#[derive(Clone)]
pub struct Fp8BlockLinearData {
    /// Contiguous `[K, N]` weight matrix in `DType::F8E4M3FN`.
    pub weight_kn: BackendTensor,
    /// Contiguous `[ceil(K / block_k), ceil(N / block_n)]` `DType::F32` block scales (`w_hat = fp8 * scale`).
    pub scale_kn: BackendTensor,
    pub block_k: usize,
    pub block_n: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub bias: Option<BackendTensor>,
}

/// Boxed payload for OCP MXFP4 linear projections (`[K, N]` `F4E2M1` + `[K / group_size, N]` `F8E8M0`).
#[derive(Clone)]
pub struct Mxfp4LinearData {
    /// Contiguous `[K, N]` packed 2-per-byte weight matrix in `DType::F4E2M1`.
    pub weight_kn: BackendTensor,
    /// Contiguous `[K / group_size, N]` exponent scale matrix in `DType::F8E8M0`.
    pub scale_kn: BackendTensor,
    /// Microscaling block size (OCP standard `32`).
    pub group_size: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub bias: Option<BackendTensor>,
}

/// Linear projection weight supporting dense `[K, N]`, per-group W4A16/W8A16, block FP8 E4M3FN,
/// and OCP MXFP4 (`F4E2M1 + F8E8M0`).
///
/// NOTE: All 2D weights are pre-transposed from PyTorch/HF `[N, K]` into contiguous `[K, N]`
/// during streaming weight load so `aclnnMm` and quantized matmul kernels execute with peak
/// Cube utilization and zero non-contiguous stride pitfalls.
#[derive(Clone)]
pub enum LinearWeight {
    Dense(Box<DenseLinearData>),
    QuantW4A16(Box<QuantLinearData>),
    Fp8Block(Box<Fp8BlockLinearData>),
    Mxfp4(Box<Mxfp4LinearData>),
}

impl LinearWeight {
    pub fn dense(
        weight_kn: BackendTensor,
        in_features: usize,
        out_features: usize,
        bias: Option<BackendTensor>,
    ) -> Self {
        Self::Dense(Box::new(DenseLinearData {
            weight_kn,
            in_features,
            out_features,
            bias,
        }))
    }

    pub fn in_features(&self) -> usize {
        match self {
            LinearWeight::Dense(d) => d.in_features,
            LinearWeight::QuantW4A16(q) => q.in_features,
            LinearWeight::Fp8Block(f) => f.in_features,
            LinearWeight::Mxfp4(m) => m.in_features,
        }
    }

    pub fn out_features(&self) -> usize {
        match self {
            LinearWeight::Dense(d) => d.out_features,
            LinearWeight::QuantW4A16(q) => q.out_features,
            LinearWeight::Fp8Block(f) => f.out_features,
            LinearWeight::Mxfp4(m) => m.out_features,
        }
    }

    /// Execute `x [..., K] @ W [K, N] (+ bias)` on `backend`.
    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        match self {
            LinearWeight::Dense(d) => backend.linear(x, &d.weight_kn, d.bias.as_ref()),
            LinearWeight::QuantW4A16(q) => backend.linear_w4a16(
                x,
                &q.weight_kn,
                &q.scale,
                q.offset.as_ref(),
                q.group_size,
                q.bias.as_ref(),
            ),
            LinearWeight::Fp8Block(f) => backend.linear_fp8_block(
                x,
                &f.weight_kn,
                &f.scale_kn,
                f.block_k,
                f.block_n,
                f.bias.as_ref(),
            ),
            LinearWeight::Mxfp4(m) => backend.linear_mxfp4(
                x,
                &m.weight_kn,
                &m.scale_kn,
                m.group_size,
                m.bias.as_ref(),
            ),
        }
    }
}

/// Object-safe backend abstraction implemented by `CpuMockBackend` and `CannBackend`.
pub trait OpBackend: Send + Sync {
    fn device_name(&self) -> String;
    fn compute_dtype(&self) -> DType;

    /// Bind the active NPU context to the calling OS thread (required for dedicated worker threads).
    fn bind_thread(&self) -> InferResult<()> {
        Ok(())
    }

    /// Returns `(free_bytes, total_bytes)`.
    fn mem_info(&self) -> InferResult<(usize, usize)>;

    /// Upload a transient or activation tensor to device memory.
    fn upload(&self, host: &HostTensor) -> InferResult<BackendTensor>;

    /// Returns `true` when 2D matmul weights should be pre-packed into Ascend `FractalNZ` layout.
    fn prefer_nz_weights(&self) -> bool {
        false
    }

    /// Returns `true` when this hardware natively supports FP32 GatedDeltaRule recurrent state
    /// (true on CPU & Ascend 950PR; false on Ascend 910B4 which requires BF16 GDN state).
    fn supports_fp32_gdn(&self) -> bool {
        true
    }

    /// Returns `true` when this backend executes `LinearWeight::Fp8Block` natively without
    /// load-time BF16 dequantization (true on CPU mock & Ascend 950PR; false on Ascend 910B4).
    fn supports_native_fp8_block(&self) -> bool {
        false
    }

    /// Returns `true` when this backend executes `LinearWeight::Mxfp4` natively without
    /// load-time BF16 dequantization (true on CPU mock & Ascend 950PR; false on Ascend 910B4).
    fn supports_native_mxfp4(&self) -> bool {
        false
    }

    /// Upload a permanent model weight (uses `WeightArena` on CANN).
    fn upload_weight(&self, host: &HostTensor) -> InferResult<BackendTensor> {
        self.upload(host)
    }

    /// Upload a 2D `[K, N]` matmul weight (dense or INT4/INT8), pre-packing into `FractalNZ`
    /// when `prefer_nz_weights()` is enabled on CANN (with clean fallback to `Dense`/`ND`).
    fn upload_matmul_weight(&self, host_kn: &HostTensor) -> InferResult<BackendTensor> {
        self.upload_weight(host_kn)
    }

    /// Allocate a permanent weight buffer (uses `WeightArena` on CANN) for streaming strip uploads.
    fn alloc_weight(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        self.alloc(shape, dtype)
    }

    /// Allocate a permanent 2D `[K, N]` matmul weight buffer (sized for `FractalNZ` when enabled).
    fn alloc_matmul_weight(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor> {
        self.alloc_weight(shape, dtype)
    }

    /// Finalize a streamed 2D `[K, N]` matmul weight (runs in-place `trans_matmul_weight` when
    /// `prefer_nz_weights()` is enabled on CANN, falling back cleanly to `Dense`/`ND` on error).
    fn finalize_matmul_weight(&self, weight: BackendTensor) -> InferResult<BackendTensor> {
        Ok(weight)
    }

    /// Upload a contiguous `HostTensor` directly into `dst` at `dst_offset_elems` (`h2d_at` on CANN).
    fn upload_into_slice(
        &self,
        dst: &BackendTensor,
        dst_offset_elems: usize,
        src: &HostTensor,
    ) -> InferResult<()>;

    fn download(&self, tensor: &BackendTensor) -> InferResult<HostTensor>;
    fn alloc(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor>;
    fn zeros(&self, shape: &[usize], dtype: DType) -> InferResult<BackendTensor>;

    /// Copy `count_elems` elements between byte-aligned tensors.
    fn copy_slice(
        &self,
        dst: &BackendTensor,
        dst_offset_elems: usize,
        src: &BackendTensor,
        src_offset_elems: usize,
        count_elems: usize,
    ) -> InferResult<()>;

    /// Append `new_kv_bnsd` (`[1, num_kv_heads, new_len, head_dim]`) into `cache_bnsd`
    /// (`[1, num_kv_heads, max_seq_len, head_dim]`) starting at position `pos`.
    fn copy_kv_cache_slot(
        &self,
        cache_bnsd: &BackendTensor,
        new_kv_bnsd: &BackendTensor,
        pos: usize,
    ) -> InferResult<()>;

    /// Zero-copy view reshape for contiguous tensors.
    fn reshape(&self, tensor: &BackendTensor, new_shape: &[usize]) -> InferResult<BackendTensor>;

    /// Zero-copy contiguous slice along dimension 0 (`tensor[start..start+len, ...]`).
    fn slice_dim0(
        &self,
        tensor: &BackendTensor,
        start: usize,
        len: usize,
    ) -> InferResult<BackendTensor>;

    /// Transpose `[B, S, N, D]` -> `[B, N, S, D]` (zero-copy when `S == 1`).
    fn transpose_bsnd_to_bnsd(&self, x: &BackendTensor) -> InferResult<BackendTensor>;

    /// Transpose `[B, N, S, D]` -> `[B, S, N, D]` (zero-copy when `S == 1`).
    fn transpose_bnsd_to_bsnd(&self, x: &BackendTensor) -> InferResult<BackendTensor>;

    /// Split `[rows, 2 * half_dim]` into `(left [rows, half_dim], right [rows, half_dim])`.
    fn split_interleaved_halves(
        &self,
        src: &BackendTensor,
        rows: usize,
        half_dim: usize,
    ) -> InferResult<(BackendTensor, BackendTensor)>;

    /// Split `[seq_len, 2 * key_dim + value_dim]` into `(q [S, Kd], k [S, Kd], v [S, Vd])`.
    fn split_qkv_columns(
        &self,
        src: &BackendTensor,
        seq_len: usize,
        key_dim: usize,
        value_dim: usize,
    ) -> InferResult<(BackendTensor, BackendTensor, BackendTensor)>;

    /// Synchronize the active execution stream and safely retire completed temporary buffers.
    fn sync(&self) -> InferResult<()>;

    // ---- Core compute operators ----

    /// Embedding gather: `weight [vocab, hidden]`, `indices [seq_len]` -> `[seq_len, hidden]`.
    fn embedding(
        &self,
        weight: &BackendTensor,
        indices: &BackendTensor,
    ) -> InferResult<BackendTensor>;

    /// RMSNorm over the last dimension: `x [..., D]`, `weight [D]` -> `[..., D]`.
    fn rms_norm(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        eps: f64,
    ) -> InferResult<BackendTensor>;

    /// Fused residual add + RMSNorm: returns `(rms_norm(x1 + x2, weight, eps), x1 + x2)`.
    fn add_rms_norm(
        &self,
        x1: &BackendTensor,
        x2: &BackendTensor,
        weight: &BackendTensor,
        eps: f64,
    ) -> InferResult<(BackendTensor, BackendTensor)>;

    /// Half-rotation RoPE (`mode=0`): `x_bsnd [1, S, N, D]`, `cos/sin [1, S, 1, rotary_dim]`.
    /// Supports both full (`rotary_dim == D`) and partial (`rotary_dim < D`) RoPE.
    fn rope(
        &self,
        x_bsnd: &BackendTensor,
        cos: &BackendTensor,
        sin: &BackendTensor,
    ) -> InferResult<BackendTensor>;

    /// Dense linear projection: `x [..., K]`, `weight_kn [K, N]` (+ optional `bias [N]`).
    fn linear(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor>;

    /// Compute 2D matrix multiply `a [M, K] @ b_nk^T [K, N] -> [M, N]` without transposing `b_nk` in memory.
    fn linear_nt(&self, a: &BackendTensor, b_nk: &BackendTensor) -> InferResult<BackendTensor>;

    /// Per-group W4A16/W8A16 weight-quantized matmul:
    /// `x [..., K]`, `weight_kn [K, N]` (`I4` or `I8`), `scale [num_groups, N]`,
    /// optional `offset [num_groups, N]` (`w_hat = (w + offset) * scale`), optional `bias [N]`.
    /// `group_size == 0` denotes per-channel quantization (`num_groups == 1`).
    fn linear_w4a16(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale: &BackendTensor,
        offset: Option<&BackendTensor>,
        group_size: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor>;

    /// Block-wise FP8 E4M3FN matmul: `x [..., K]`, `weight_kn [K, N]` (`F8E4M3FN`),
    /// `scale_kn [ceil(K/block_k), ceil(N/block_n)]` (`F32`, `w_hat = fp8 * scale`), optional `bias [N]`.
    #[allow(clippy::too_many_arguments)]
    fn linear_fp8_block(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale_kn: &BackendTensor,
        block_k: usize,
        block_n: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor>;

    /// OCP MXFP4 matmul: `x [..., K]`, `weight_kn [K, N]` (`F4E2M1`), `scale_kn [K/group_size, N]`
    /// (`F8E8M0`, `w_hat = f4e2m1 * e8m0`), optional `bias [N]`.
    #[allow(clippy::too_many_arguments)]
    fn linear_mxfp4(
        &self,
        x: &BackendTensor,
        weight_kn: &BackendTensor,
        scale_kn: &BackendTensor,
        group_size: usize,
        bias: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor>;

    fn silu(&self, x: &BackendTensor) -> InferResult<BackendTensor>;
    /// Fused SwiGLU activation along last dim: `x [..., 2*I] -> silu(x[..., :I]) * x[..., I:] [..., I]`.
    fn swiglu(&self, gate_up: &BackendTensor) -> InferResult<BackendTensor>;
    /// Execute a homogeneous batch of independent 2D linear projections `outs[i] = xs[i] @ weights[i]`
    /// using a single native grouped NPU kernel (e.g. `aclnnGroupedMatmulWeightNz`).
    /// Returns `Ok(true)` if executed natively into `outs`, or `Ok(false)` to fall back to per-expert loop.
    fn grouped_linear_into(
        &self,
        xs: &[BackendTensor],
        weights: &[&LinearWeight],
        outs: &[BackendTensor],
    ) -> InferResult<bool>;
    fn sigmoid(&self, x: &BackendTensor) -> InferResult<BackendTensor>;
    fn softplus(&self, x: &BackendTensor, beta: f32, threshold: f32) -> InferResult<BackendTensor>;
    fn exp(&self, x: &BackendTensor) -> InferResult<BackendTensor>;
    fn mul(&self, a: &BackendTensor, b: &BackendTensor) -> InferResult<BackendTensor>;
    fn muls(&self, a: &BackendTensor, scalar: f32) -> InferResult<BackendTensor>;
    fn add(&self, a: &BackendTensor, b: &BackendTensor) -> InferResult<BackendTensor>;
    fn inplace_add(&self, dst: &BackendTensor, other: &BackendTensor) -> InferResult<()>;
    /// Fused scaled in-place add: `dst += alpha * other` (maps directly to `aclnnInplaceAdd(alpha)`).
    fn inplace_add_scaled(
        &self,
        dst: &BackendTensor,
        other: &BackendTensor,
        alpha: f32,
    ) -> InferResult<()>;
    fn cast(&self, x: &BackendTensor, target: DType) -> InferResult<BackendTensor>;

    /// L2 normalization over the last dimension (`x / sqrt(sum(x^2) + eps)`).
    fn l2_norm_last_dim(&self, x: &BackendTensor, eps: f64) -> InferResult<BackendTensor>;

    /// Causal GQA attention for prefill:
    /// `q_bnsd [1, H, q_len, D]`, `k_bnsd [1, H_kv, kv_len, D]`, `v_bnsd [1, H_kv, kv_len, D]`.
    /// Always applies right-down causal masking (`q[i]` attends to `0..=kv_len-q_len+i`).
    fn gqa_attention_prefill(
        &self,
        q_bnsd: &BackendTensor,
        k_bnsd: &BackendTensor,
        v_bnsd: &BackendTensor,
        num_heads: usize,
        num_kv_heads: usize,
        scale: f64,
    ) -> InferResult<BackendTensor>;

    /// Non-causal (bidirectional) multi-head self-attention for ViT blocks:
    /// `q_bnsd`, `k_bnsd`, `v_bnsd` all have shape `[1, H, S, D]` -> `[1, H, S, D]`.
    fn gqa_attention_bidirectional(
        &self,
        q_bnsd: &BackendTensor,
        k_bnsd: &BackendTensor,
        v_bnsd: &BackendTensor,
        num_heads: usize,
        scale: f64,
    ) -> InferResult<BackendTensor>;

    /// Single-token GQA attention for decode against pre-allocated BNSD KV cache:
    /// `q_bnsd [1, H, 1, D]`, `k_cache/v_cache [1, H_kv, max_seq, D]`, valid length `kv_len`.
    #[allow(clippy::too_many_arguments)]
    fn gqa_attention_decode(
        &self,
        q_bnsd: &BackendTensor,
        k_cache_bnsd: &BackendTensor,
        v_cache_bnsd: &BackendTensor,
        num_heads: usize,
        num_kv_heads: usize,
        kv_len: usize,
        scale: f64,
    ) -> InferResult<BackendTensor>;

    /// Single-token GQA attention for decode against block-allocated PagedAttention KV pools:
    /// `q_bsnd [1, 1, H, D]`, `k_pool/v_pool [pool_blocks, block_size, H_kv, D]`,
    /// `block_table` (physical block ids), `block_size`, valid length `kv_len` -> `[1, 1, H, D]`.
    #[allow(clippy::too_many_arguments)]
    fn gqa_attention_decode_paged(
        &self,
        q_bsnd: &BackendTensor,
        k_pool: &BackendTensor,
        v_pool: &BackendTensor,
        block_table: &[i32],
        block_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        kv_len: usize,
        scale: f64,
    ) -> InferResult<BackendTensor>;

    /// Depthwise CausalConv1d + SiLU prefill (CANN 9.2.1 canonical layout):
    /// `x [S, C]`, `weight [K, C]`, optional `bias [C]`, `conv_state [1, K-1, C]` (mutated in place).
    fn causal_conv1d_prefill(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        bias: Option<&BackendTensor>,
        conv_state: &BackendTensor,
    ) -> InferResult<BackendTensor>;

    /// Single-step Depthwise CausalConv1d + SiLU update (CANN 9.2.1 canonical layout):
    /// `x [1, C]`, `weight [K, C]`, optional `bias [C]`, `conv_state [1, K-1, C]` (mutated in place).
    fn causal_conv1d_update(
        &self,
        x: &BackendTensor,
        weight: &BackendTensor,
        bias: Option<&BackendTensor>,
        conv_state: &BackendTensor,
    ) -> InferResult<BackendTensor>;

    /// Gated Delta Rule prefill (CANN 9.2.1 canonical layout):
    /// `q/k [T, Nk, Dk]`, `v [T, Nv, Dv]` (`Nv % Nk == 0`), `g [T, Nv]` (`F32` log-decay <= 0),
    /// `beta [T, Nv]` (compute dtype), `ssm_state [1, Nv, Dv, Dk]` (`F32`, mutated in place) -> `[T, Nv, Dv]`.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_rule_prefill(
        &self,
        q: &BackendTensor,
        k: &BackendTensor,
        v: &BackendTensor,
        g: &BackendTensor,
        beta: &BackendTensor,
        ssm_state: &BackendTensor,
        scale: f32,
    ) -> InferResult<BackendTensor>;

    /// Single-step Gated Delta Rule decode (`T == 1`, mutates `ssm_state [1, Nv, Dv, Dk]` in place).
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_rule_decode(
        &self,
        q: &BackendTensor,
        k: &BackendTensor,
        v: &BackendTensor,
        g: &BackendTensor,
        beta: &BackendTensor,
        ssm_state: &BackendTensor,
        scale: f32,
    ) -> InferResult<BackendTensor>;

    /// Return the argmax token id of the last row of `logits` (`[S, vocab]` or `[vocab]`).
    fn argmax_last_token(&self, logits: &BackendTensor) -> InferResult<u32>;

    // ---- Stage 3: Sparse MoE routing, row gathering & dual-stream pinned expert offloading ----

    /// Compute MoE top-k routing from `router_logits [S, num_experts]`.
    /// Returns per-token `Vec<(expert_id, weight)>` of length `top_k.min(num_experts)`.
    fn moe_topk_gating(
        &self,
        router_logits: &BackendTensor,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> InferResult<Vec<Vec<(usize, f32)>>>;

    /// Gather rows indexed by `row_indices` from 2D `x [S, D]` into contiguous `[row_indices.len(), D]`.
    fn gather_rows(
        &self,
        x: &BackendTensor,
        row_indices: &[usize],
    ) -> InferResult<BackendTensor>;

    /// Allocate a page-locked host buffer (`velta_cann::HostPinnedBuf` on CANN, `Vec<u8>` on CPU)
    /// and populate it via `fill`.
    fn alloc_pinned_buffer(
        &self,
        byte_len: usize,
        fill: &mut dyn FnMut(&mut [u8]) -> InferResult<()>,
    ) -> InferResult<PinnedBuffer>;

    /// Enqueue an async H2D transfer of an offloaded expert into double-buffered HBM staging
    /// `slot_idx` (`0` or `1`) on the dedicated transfer stream.
    fn prefetch_expert_async(
        &self,
        slot_idx: usize,
        expert: &PinnedExpertWeights,
    ) -> InferResult<()>;

    /// Wait for `slot_idx`'s H2D transfer (`default_stream.wait_event` when `sync_transfer == false`,
    /// host `event.synchronize` when `sync_transfer == true`) and return zero-copy `StagedExpertWeights`.
    fn acquire_staged_expert(
        &self,
        slot_idx: usize,
        desc: &PackedExpertDesc,
        sync_transfer: bool,
    ) -> InferResult<StagedExpertWeights>;

    /// Record compute completion on `slot_idx` (`compute_done.record(default_stream)`), allowing
    /// the transfer stream to safely reuse `slot_idx` for a subsequent prefetch.
    fn release_staged_expert(
        &self,
        slot_idx: usize,
        sync_transfer: bool,
    ) -> InferResult<()>;

    // ---- Optional static graph capture (AclGraph) ----

    fn supports_graph_capture(&self) -> bool {
        false
    }

    /// Capture a static subgraph into an `AclGraph`, pinning all intermediate device buffers
    /// allocated during `f` inside the returned `CapturedGraph` for safe replay.
    fn capture_graph(
        &self,
        _f: &mut dyn FnMut() -> InferResult<()>,
    ) -> InferResult<Option<CapturedGraph>> {
        Ok(None)
    }

    fn execute_graph(&self, _graph: &CapturedGraph) -> InferResult<()> {
        Err(InferError::Unsupported(
            "graph capture execution is not supported on this backend".into(),
        ))
    }
}

/// Exact FP32 reference MoE top-k softmax routing matching HuggingFace `Qwen3MoeSparseMoeBlock`:
/// `probs = softmax(logits.float(), dim=-1)` -> `topk(probs, k)` -> optional sum renormalization.
pub(crate) fn moe_topk_gating_f32_rows(
    logits_f32: &[f32],
    seq_len: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> InferResult<Vec<Vec<(usize, f32)>>> {
    if seq_len == 0 || num_experts == 0 || top_k == 0 {
        return Err(InferError::Shape(format!(
            "moe_topk_gating invalid dims seq_len={seq_len}, num_experts={num_experts}, top_k={top_k}"
        )));
    }
    if logits_f32.len() != seq_len * num_experts {
        return Err(InferError::Shape(format!(
            "moe_topk_gating logits len {} != {seq_len} * {num_experts}",
            logits_f32.len()
        )));
    }
    let k = top_k.min(num_experts);
    let mut out = Vec::with_capacity(seq_len);
    for t in 0..seq_len {
        let row = &logits_f32[t * num_experts..(t + 1) * num_experts];
        let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = row.iter().map(|&v| (v - max_l).exp()).collect();
        let sum_p: f32 = probs.iter().sum();
        if sum_p > 0.0 && sum_p.is_finite() {
            for p in &mut probs {
                *p /= sum_p;
            }
        }
        let mut top = topk_indices(&probs, k);
        if norm_topk_prob {
            let top_sum: f32 = top.iter().map(|&(_, p)| p).sum();
            if top_sum > 0.0 && top_sum.is_finite() {
                for (_, p) in &mut top {
                    *p /= top_sum;
                }
            }
        }
        out.push(top);
    }
    Ok(out)
}
