use std::sync::Arc;

use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::offload::{OffloadTelemetry, PinnedExpertWeights, StagedExpertWeights};
use crate::core::tensor::HostTensor;
use crate::error::{InferError, InferResult};

/// Gate and up projections of a SwiGLU FFN: either two separate `[K, I]` matrices or one
/// horizontally fused `[K, 2*I]` matrix (halving kernel launches and input reads on NPU).
#[derive(Clone)]
pub enum SwiGluGateUp {
    Split {
        gate_proj: LinearWeight,
        up_proj: LinearWeight,
    },
    Fused {
        gate_up_proj: LinearWeight,
        inter_size: usize,
    },
}

/// Dense SwiGLU feed-forward channel mixer: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
#[derive(Clone)]
pub struct SwiGluMlp {
    pub gate_up: SwiGluGateUp,
    pub down_proj: LinearWeight,
}

impl SwiGluMlp {
    pub fn new(gate_proj: LinearWeight, up_proj: LinearWeight, down_proj: LinearWeight) -> Self {
        Self {
            gate_up: SwiGluGateUp::Split { gate_proj, up_proj },
            down_proj,
        }
    }

    pub fn new_fused(gate_up_proj: LinearWeight, down_proj: LinearWeight) -> InferResult<Self> {
        let inter_size = down_proj.in_features();
        if inter_size == 0 || gate_up_proj.out_features() != 2 * inter_size {
            return Err(InferError::Shape(format!(
                "SwiGluMlp::new_fused shape mismatch: gate_up_proj.out_features()={} != 2 * down_proj.in_features() ({inter_size})",
                gate_up_proj.out_features()
            )));
        }
        Ok(Self {
            gate_up: SwiGluGateUp::Fused {
                gate_up_proj,
                inter_size,
            },
            down_proj,
        })
    }

    pub fn from_staged(staged: StagedExpertWeights) -> Self {
        Self::new(staged.gate_proj, staged.up_proj, staged.down_proj)
    }

    pub fn is_fused(&self) -> bool {
        matches!(self.gate_up, SwiGluGateUp::Fused { .. })
    }

    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        match &self.gate_up {
            SwiGluGateUp::Split { gate_proj, up_proj } => {
                let gate = gate_proj.forward(backend, x)?;
                let up = up_proj.forward(backend, x)?;
                let act = backend.silu(&gate)?;
                let prod = backend.mul(&act, &up)?;
                self.down_proj.forward(backend, &prod)
            }
            SwiGluGateUp::Fused {
                gate_up_proj,
                inter_size,
            } => {
                let gu = gate_up_proj.forward(backend, x)?;
                let gu_shape = gu.shape();
                let two_inter = 2 * *inter_size;
                if *inter_size == 0 || gu_shape.is_empty() || *gu_shape.last().unwrap() != two_inter
                {
                    return Err(InferError::Shape(format!(
                        "SwiGluMlp fused gate_up output shape {gu_shape:?} incompatible with 2*inter_size={two_inter}"
                    )));
                }
                let prod = backend.swiglu(&gu)?;
                self.down_proj.forward(backend, &prod)
            }
        }
    }
}

/// 2-matrix ReLU² feed-forward channel mixer (Nemotron-H standard): `down_proj(relu(up_proj(x))^2)`.
#[derive(Clone)]
pub struct Relu2Mlp {
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

impl Relu2Mlp {
    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        let up = self.up_proj.forward(backend, x)?;
        let vals = backend.download(&up)?.to_f32_vec()?;
        let act_vals: Vec<f32> = vals
            .into_iter()
            .map(|v| {
                let r = v.max(0.0);
                r * r
            })
            .collect();
        let act = backend.upload(&HostTensor::from_f32(
            up.shape().to_vec(),
            &act_vals,
            x.dtype(),
        )?)?;
        self.down_proj.forward(backend, &act)
    }
}

/// Physical placement of a single MoE expert: either HBM-resident (`SwiGlu` or 2-matrix `Relu2`)
/// or offloaded to page-locked Host RAM.
#[derive(Clone)]
pub enum ExpertPlacement {
    Resident(SwiGluMlp),
    ResidentRelu2(Relu2Mlp),
    Offloaded(Box<PinnedExpertWeights>),
}

impl ExpertPlacement {
    pub fn is_resident(&self) -> bool {
        matches!(
            self,
            ExpertPlacement::Resident(_) | ExpertPlacement::ResidentRelu2(_)
        )
    }

    pub fn as_offloaded(&self) -> Option<&PinnedExpertWeights> {
        match self {
            ExpertPlacement::Offloaded(p) => Some(p),
            ExpertPlacement::Resident(_) | ExpertPlacement::ResidentRelu2(_) => None,
        }
    }
}

/// Unified channel mixer abstraction across dense Transformers, Sparse MoE models,
/// and interleaved Mamba-2 / Attention / MoE blocks (e.g., Nemotron-H where some layers
/// use 2-matrix ReLU² MLP or have no FFN at all).
#[derive(Clone)]
pub enum ChannelMixer {
    /// No channel mixer on this layer (returns zeros so residual `h + 0 = h` is an exact identity).
    None,
    /// Dense SwiGLU feed-forward network.
    Dense(Box<SwiGluMlp>),
    /// Dense 2-matrix ReLU² feed-forward network (`down_proj(relu(up_proj(x))^2)`).
    Relu2(Box<Relu2Mlp>),
    /// Sparse Mixture-of-Experts with optional shared expert, sigmoid gate, aux-loss-free bias, and offloading.
    SparseMoe(Box<SparseMoe>),
}

impl ChannelMixer {
    pub fn is_none(&self) -> bool {
        matches!(self, ChannelMixer::None)
    }

    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        match self {
            ChannelMixer::None => backend.zeros(x.shape(), x.dtype()),
            ChannelMixer::Dense(mlp) => mlp.forward(backend, x),
            ChannelMixer::Relu2(mlp) => mlp.forward(backend, x),
            ChannelMixer::SparseMoe(moe) => moe.forward(backend, x),
        }
    }
}

/// Sparse Mixture-of-Experts (MoE) channel mixer supporting:
/// - On-NPU `aclnnMoeGatingTopKSoftmaxV2` routing (downloading ONLY tiny `[S, top_k]` routing table),
/// - Aux-loss-free score correction bias (`router_bias`, DeepSeek-V3 / Nemotron-H standard),
/// - Always-active `shared_expert` (SwiGLU or 2-matrix ReLU²) with optional scalar `shared_expert_gate`,
/// - Per-expert token batching during Prefill (each active expert runs at most once per prefill),
/// - Dual-stream double-buffered async PCIe prefetching for cold experts in page-locked Host RAM.
#[derive(Clone)]
pub struct SparseMoe {
    pub router: LinearWeight,
    pub experts: Vec<ExpertPlacement>,
    pub shared_expert: Option<Box<SwiGluMlp>>,
    pub shared_expert_relu2: Option<Box<Relu2Mlp>>,
    pub shared_expert_gate: Option<LinearWeight>,
    /// Aux-loss-free score correction bias (`len == experts.len()`): added to routing probabilities
    /// strictly for top-K expert selection while retaining original unbiased probabilities for weighting.
    pub router_bias: Option<Vec<f32>>,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    /// When `true`, forces synchronous H2D transfer baseline (zero overlap) for A/B benchmarking.
    pub sync_offload: bool,
    pub telemetry: Arc<OffloadTelemetry>,
}

/// Aux-loss-free top-K routing (DeepSeek-V3 / Nemotron-H standard):
/// 1. Computes unbiased softmax probabilities `p = softmax(logits)` in `f64`.
/// 2. Selects top-`k` experts by descending biased score `p[e] + bias[e]` (tie-breaking by smaller `e`).
/// 3. Weights selected experts strictly by their original unbiased probabilities `p[e]`
///    (optionally renormalized to sum to `1.0` when `norm_topk_prob == true`).
pub fn route_with_score_bias(
    logits: &[f32],
    seq_len: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    bias: &[f32],
) -> InferResult<Vec<Vec<(usize, f32)>>> {
    if logits.len() != seq_len * num_experts {
        return Err(InferError::Shape(format!(
            "route_with_score_bias logits len {} != {seq_len} * {num_experts}",
            logits.len()
        )));
    }
    if bias.len() != num_experts {
        return Err(InferError::Shape(format!(
            "route_with_score_bias bias len {} != num_experts {num_experts}",
            bias.len()
        )));
    }
    let k = top_k.min(num_experts);
    let mut out = Vec::with_capacity(seq_len);
    for r in 0..seq_len {
        let row = &logits[r * num_experts..(r + 1) * num_experts];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut probs = vec![0.0f64; num_experts];
        let mut sum_exp = 0.0f64;
        for (e, &v) in row.iter().enumerate() {
            let p = ((v as f64) - max_v).exp();
            probs[e] = p;
            sum_exp += p;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        for p in &mut probs {
            *p *= inv_sum;
        }

        // Rank by biased score `probs[e] + bias[e]` while preserving original `probs[e]` for weighting.
        let mut ranked: Vec<(usize, f64)> = probs
            .iter()
            .enumerate()
            .map(|(e, &p)| (e, p + (bias[e] as f64)))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut selected: Vec<(usize, f32)> = Vec::with_capacity(k);
        let mut sel_sum = 0.0f64;
        for &(e, _) in ranked.iter().take(k) {
            sel_sum += probs[e];
            selected.push((e, probs[e] as f32));
        }
        if norm_topk_prob && sel_sum > 0.0 {
            for (_, w) in &mut selected {
                *w = ((*w as f64) / sel_sum) as f32;
            }
        }
        out.push(selected);
    }
    Ok(out)
}

impl SparseMoe {
    /// Run ONLY the optional always-active shared expert (SwiGLU or 2-matrix ReLU²) plus its
    /// optional scalar sigmoid `shared_expert_gate`. Returns `Ok(None)` if no shared expert exists.
    pub fn forward_shared_only(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
    ) -> InferResult<Option<BackendTensor>> {
        let shared_y_opt = if let Some(ref shared) = self.shared_expert {
            Some(shared.forward(backend, x)?)
        } else if let Some(ref shared_r2) = self.shared_expert_relu2 {
            Some(shared_r2.forward(backend, x)?)
        } else {
            None
        };
        match shared_y_opt {
            Some(mut shared_y) => {
                if let Some(ref gate_lin) = self.shared_expert_gate {
                    let gate_logits = gate_lin.forward(backend, x)?;
                    let gate_sig = backend.sigmoid(&gate_logits)?;
                    shared_y = backend.mul(&shared_y, &gate_sig)?;
                }
                Ok(Some(shared_y))
            }
            None => Ok(None),
        }
    }

    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 2 {
            return Err(InferError::Shape(format!(
                "SparseMoe::forward expects 2D [S, H], got {sh:?}"
            )));
        }
        if self.experts.is_empty() {
            return Err(InferError::Runtime("SparseMoe has zero experts".into()));
        }
        let router_logits = self.router.forward(backend, x)?;
        self.forward_from_pre(backend, x, &router_logits, None)
    }

    /// Execute sparse MoE routing and routed experts from precomputed `router_logits` (`[S, E]`)
    /// and optional precomputed shared-expert output `precomputed_shared_y` (`[S, H]`).
    ///
    /// On the non-batched path (`S == 1`), seeds `out` directly with `precomputed_shared_y` so
    /// routed experts accumulate onto it in-place (saving both `zeros` and a final `inplace_add`).
    pub fn forward_from_pre(
        &self,
        backend: &dyn OpBackend,
        x: &BackendTensor,
        router_logits: &BackendTensor,
        precomputed_shared_y: Option<&BackendTensor>,
    ) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 2 {
            return Err(InferError::Shape(format!(
                "SparseMoe::forward_from_pre expects 2D [S, H], got {sh:?}"
            )));
        }
        let seq_len = sh[0];
        let hidden = sh[1];
        let num_experts = self.experts.len();
        if num_experts == 0 {
            return Err(InferError::Runtime("SparseMoe has zero experts".into()));
        }
        if router_logits.shape() != [seq_len, num_experts] {
            return Err(InferError::Shape(format!(
                "SparseMoe::forward_from_pre router_logits shape {:?} != [{seq_len}, {num_experts}]",
                router_logits.shape()
            )));
        }
        if let Some(shared_y) = precomputed_shared_y {
            if shared_y.shape() != [seq_len, hidden] || shared_y.dtype() != x.dtype() {
                return Err(InferError::Shape(format!(
                    "SparseMoe::forward_from_pre precomputed_shared_y shape/dtype ({:?}, {:?}) != ([{seq_len}, {hidden}], {:?})",
                    shared_y.shape(),
                    shared_y.dtype(),
                    x.dtype()
                )));
            }
        }

        let eff_top_k = self.top_k.min(num_experts);
        let routing = if let Some(ref bias) = self.router_bias {
            let logits_f32 = backend.download(router_logits)?.to_f32_vec()?;
            route_with_score_bias(
                &logits_f32,
                seq_len,
                num_experts,
                eff_top_k,
                self.norm_topk_prob,
                bias,
            )?
        } else {
            backend.moe_topk_gating(router_logits, eff_top_k, self.norm_topk_prob)?
        };

        // Group token assignments per expert as `(tok_idx, slot_k, weight)` so each active expert
        // executes at most once (batched across all tokens routed to it during prefill; single-token
        // during decode).
        let mut expert_assignments: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); num_experts];
        for (tok_idx, pairs) in routing.iter().enumerate() {
            for (slot_k, &(exp_id, weight)) in pairs.iter().enumerate() {
                if exp_id >= num_experts {
                    return Err(InferError::Runtime(format!(
                        "MoE router selected expert_id={exp_id} >= num_experts={num_experts}"
                    )));
                }
                expert_assignments[exp_id].push((tok_idx, slot_k, weight));
            }
        }

        let mut resident_active: Vec<usize> = Vec::new();
        let mut offloaded_active: Vec<usize> = Vec::new();
        for (exp_id, assigns) in expert_assignments.iter().enumerate() {
            if assigns.is_empty() {
                continue;
            }
            if self.experts[exp_id].is_resident() {
                resident_active.push(exp_id);
            } else {
                offloaded_active.push(exp_id);
            }
        }

        // Batched scatter-reduce (`seq_len >= 2`, covering MTP verify, continuous batching, and
        // prefill): write each active expert's batched output into ONE flat `[S*K, H]` buffer,
        // then perform ONE `embedding` (K-major reorder) + ONE `mul` (routing weights) + `K-1`
        // `inplace_add` reductions instead of per-token `aclnnInplaceAdd` loops!
        let use_batched_scatter = seq_len >= 2
            && eff_top_k > 0
            && routing.len() == seq_len
            && routing.iter().all(|r| r.len() == eff_top_k);

        let (out, flat_scatter) = if use_batched_scatter {
            let total_rows = seq_len * eff_top_k;
            let mut expert_offsets = vec![0usize; num_experts];
            let mut gather_ids = vec![0i64; total_rows];
            let mut weights_k_major = vec![0.0f32; total_rows];
            let mut next_row = 0usize;
            for &exp_id in resident_active.iter().chain(offloaded_active.iter()) {
                let start_row = next_row;
                expert_offsets[exp_id] = start_row;
                for (local_i, &(tok_idx, slot_k, weight)) in
                    expert_assignments[exp_id].iter().enumerate()
                {
                    let dst_idx = slot_k * seq_len + tok_idx;
                    gather_ids[dst_idx] = (start_row + local_i) as i64;
                    weights_k_major[dst_idx] = weight;
                }
                next_row += expert_assignments[exp_id].len();
            }
            let flat_y = backend.alloc(&[total_rows, hidden], x.dtype())?;
            (
                None,
                Some((flat_y, expert_offsets, gather_ids, weights_k_major)),
            )
        } else if let Some(shared_y) = precomputed_shared_y {
            let seeded = backend.alloc(&[seq_len, hidden], x.dtype())?;
            backend.copy_slice(&seeded, 0, shared_y, 0, seq_len * hidden)?;
            (Some(seeded), None)
        } else {
            (Some(backend.zeros(&[seq_len, hidden], x.dtype())?), None)
        };

        // Overlap the FIRST cold expert's PCIe H2D transfer with resident expert AI Core compute!
        if !offloaded_active.is_empty() && !self.sync_offload {
            let first_pinned = self.experts[offloaded_active[0]]
                .as_offloaded()
                .expect("verified offloaded");
            backend.prefetch_expert_async(0, first_pinned)?;
        }

        // 1. Execute all HBM-resident active experts on compute stream.
        //    Fast path: 3-kernel grouped execution (`grouped_linear(gate_up) -> swiglu -> grouped_linear(down)`)
        //    when every active resident expert is a fused SwiGLU with identical `inter_size`.
        let resident_done = try_run_grouped_resident_experts(
            backend,
            &self.experts,
            &resident_active,
            &expert_assignments,
            x,
            out.as_ref(),
            flat_scatter
                .as_ref()
                .map(|(flat_y, offsets, _, _)| (flat_y, offsets.as_slice())),
        )?;
        if !resident_done {
            for &exp_id in &resident_active {
                match &self.experts[exp_id] {
                    ExpertPlacement::Resident(mlp) => {
                        if let Some((ref flat_y, ref offsets, _, _)) = flat_scatter {
                            run_expert_fn_into_flat(
                                backend,
                                |b, inp| mlp.forward(b, inp),
                                x,
                                flat_y,
                                offsets[exp_id],
                                &expert_assignments[exp_id],
                            )?;
                        } else {
                            run_expert_fn_and_accumulate(
                                backend,
                                |b, inp| mlp.forward(b, inp),
                                x,
                                out.as_ref().expect("allocated"),
                                &expert_assignments[exp_id],
                            )?;
                        }
                    }
                    ExpertPlacement::ResidentRelu2(mlp) => {
                        if let Some((ref flat_y, ref offsets, _, _)) = flat_scatter {
                            run_expert_fn_into_flat(
                                backend,
                                |b, inp| mlp.forward(b, inp),
                                x,
                                flat_y,
                                offsets[exp_id],
                                &expert_assignments[exp_id],
                            )?;
                        } else {
                            run_expert_fn_and_accumulate(
                                backend,
                                |b, inp| mlp.forward(b, inp),
                                x,
                                out.as_ref().expect("allocated"),
                                &expert_assignments[exp_id],
                            )?;
                        }
                    }
                    ExpertPlacement::Offloaded(_) => {}
                }
            }
        }

        // 2. Execute offloaded active experts using double-buffered dual-stream pipeline (`slot 0` / `slot 1`).
        if !offloaded_active.is_empty() {
            if self.sync_offload {
                let first_pinned = self.experts[offloaded_active[0]]
                    .as_offloaded()
                    .expect("verified offloaded");
                backend.prefetch_expert_async(0, first_pinned)?;
            }

            for (idx, &exp_id) in offloaded_active.iter().enumerate() {
                let cur_slot = idx % 2;
                let next_slot = 1 - cur_slot;
                let cur_pinned = self.experts[exp_id]
                    .as_offloaded()
                    .expect("verified offloaded");

                // Async double-buffer overlap: kick off H2D for expert `idx + 1` on `transfer_stream`
                // into `slot[next]` BEFORE waiting/computing expert `idx` from `slot[cur]`!
                if !self.sync_offload && idx + 1 < offloaded_active.len() {
                    let next_pinned = self.experts[offloaded_active[idx + 1]]
                        .as_offloaded()
                        .expect("verified offloaded");
                    backend.prefetch_expert_async(next_slot, next_pinned)?;
                }

                let staged =
                    backend.acquire_staged_expert(cur_slot, &cur_pinned.desc, self.sync_offload)?;
                self.telemetry
                    .record_offload_transfer(cur_pinned.total_bytes());
                let mlp = SwiGluMlp::from_staged(staged);
                let run_res = if let Some((ref flat_y, ref offsets, _, _)) = flat_scatter {
                    run_expert_fn_into_flat(
                        backend,
                        |b, inp| mlp.forward(b, inp),
                        x,
                        flat_y,
                        offsets[exp_id],
                        &expert_assignments[exp_id],
                    )
                } else {
                    run_expert_fn_and_accumulate(
                        backend,
                        |b, inp| mlp.forward(b, inp),
                        x,
                        out.as_ref().expect("allocated"),
                        &expert_assignments[exp_id],
                    )
                };
                // Always signal compute_done on `cur_slot` before propagating any error so
                // slot state remains consistent.
                let rel_res = backend.release_staged_expert(cur_slot, self.sync_offload);
                run_res?;
                rel_res?;

                // Sync baseline mode: enqueue next expert transfer ONLY after compute finished.
                if self.sync_offload && idx + 1 < offloaded_active.len() {
                    let next_pinned = self.experts[offloaded_active[idx + 1]]
                        .as_offloaded()
                        .expect("verified offloaded");
                    backend.prefetch_expert_async(next_slot, next_pinned)?;
                }
            }
        }

        // Finalize routed output: K-major batched gather + weight multiply + (K-1) slice adds.
        let out = if let Some((flat_y, _, gather_ids, weights_k_major)) = flat_scatter {
            let total_rows = seq_len * eff_top_k;
            let ids_dev = backend.upload(&HostTensor::from_i64(vec![total_rows], &gather_ids)?)?;
            let w_dev = backend.upload(&HostTensor::from_f32(
                vec![total_rows, 1],
                &weights_k_major,
                x.dtype(),
            )?)?;
            let ordered_y = backend.embedding(&flat_y, &ids_dev)?;
            drop(flat_y);
            let weighted_y = backend.mul(&ordered_y, &w_dev)?;
            drop(ordered_y);
            let reduced = backend.alloc(&[seq_len, hidden], x.dtype())?;
            backend.copy_slice(&reduced, 0, &weighted_y, 0, seq_len * hidden)?;
            for k in 1..eff_top_k {
                let slot_k = backend.slice_dim0(&weighted_y, k * seq_len, seq_len)?;
                backend.inplace_add(&reduced, &slot_k)?;
            }
            reduced
        } else {
            out.expect("allocated")
        };

        // 3. Optional always-active shared expert (SwiGLU or 2-matrix ReLU², with optional sigmoid gate).
        if let Some(shared_y) = precomputed_shared_y {
            if use_batched_scatter {
                backend.inplace_add(&out, shared_y)?;
            }
        } else if let Some(shared_y) = self.forward_shared_only(backend, x)? {
            backend.inplace_add(&out, &shared_y)?;
        }

        Ok(out)
    }
}

/// Attempt 3-kernel grouped execution for all active HBM-resident experts:
/// `grouped_linear_into(gate_up) -> swiglu -> grouped_linear_into(down)`.
///
/// Returns `Ok(true)` if all active resident experts were computed and written into `flat_y`
/// (batched scatter mode) or accumulated into `out` (`S=1` via one `[1, K] @ [K, H]` GEMM or
/// per-row fallback), or `Ok(false)` to fall back cleanly to the per-expert loop.
#[allow(clippy::too_many_arguments)]
fn try_run_grouped_resident_experts(
    backend: &dyn OpBackend,
    experts: &[ExpertPlacement],
    resident_active: &[usize],
    expert_assignments: &[Vec<(usize, usize, f32)>],
    x: &BackendTensor,
    out: Option<&BackendTensor>,
    flat_scatter: Option<(&BackendTensor, &[usize])>,
) -> InferResult<bool> {
    if resident_active.is_empty() {
        return Ok(false);
    }

    let mut gu_weights: Vec<&LinearWeight> = Vec::with_capacity(resident_active.len());
    let mut dn_weights: Vec<&LinearWeight> = Vec::with_capacity(resident_active.len());
    let mut common_inter: Option<usize> = None;
    let mut total_res_rows = 0usize;

    for &exp_id in resident_active {
        match &experts[exp_id] {
            ExpertPlacement::Resident(mlp) => match &mlp.gate_up {
                SwiGluGateUp::Fused {
                    gate_up_proj,
                    inter_size,
                } if *inter_size > 0 => {
                    if let Some(prev_inter) = common_inter {
                        if prev_inter != *inter_size {
                            return Ok(false);
                        }
                    } else {
                        common_inter = Some(*inter_size);
                    }
                    gu_weights.push(gate_up_proj);
                    dn_weights.push(&mlp.down_proj);
                    total_res_rows += expert_assignments[exp_id].len();
                }
                _ => return Ok(false),
            },
            _ => return Ok(false),
        }
    }

    let inter_size = match common_inter {
        Some(v) if total_res_rows > 0 => v,
        _ => return Ok(false),
    };
    let seq_len = x.shape()[0];
    let hidden = x.shape()[1];
    let is_single_tok_uniform = seq_len == 1
        && total_res_rows == resident_active.len()
        && resident_active
            .iter()
            .all(|&e| expert_assignments[e].len() == 1 && expert_assignments[e][0].0 == 0);

    let x_slices: Vec<BackendTensor> = if is_single_tok_uniform {
        vec![x.clone(); resident_active.len()]
    } else {
        let mut tok_indices = Vec::with_capacity(total_res_rows);
        for &exp_id in resident_active {
            for &(tok_idx, _, _) in &expert_assignments[exp_id] {
                tok_indices.push(tok_idx);
            }
        }
        let x_packed = backend.gather_rows(x, &tok_indices)?;
        let mut slices = Vec::with_capacity(resident_active.len());
        let mut off = 0usize;
        for &exp_id in resident_active {
            let cnt = expert_assignments[exp_id].len();
            slices.push(backend.slice_dim0(&x_packed, off, cnt)?);
            off += cnt;
        }
        slices
    };

    let gu_flat = backend.alloc(&[total_res_rows, 2 * inter_size], x.dtype())?;
    let mut gu_outs = Vec::with_capacity(resident_active.len());
    let mut off = 0usize;
    for &exp_id in resident_active {
        let cnt = expert_assignments[exp_id].len();
        gu_outs.push(backend.slice_dim0(&gu_flat, off, cnt)?);
        off += cnt;
    }

    if !backend.grouped_linear_into(&x_slices, &gu_weights, &gu_outs)? {
        return Ok(false);
    }

    // Single fused SwiGLU kernel across all active resident expert rows.
    let act_flat = backend.swiglu(&gu_flat)?;
    drop(gu_outs);
    drop(gu_flat);
    drop(x_slices);

    let mut act_slices = Vec::with_capacity(resident_active.len());
    let mut off = 0usize;
    for &exp_id in resident_active {
        let cnt = expert_assignments[exp_id].len();
        act_slices.push(backend.slice_dim0(&act_flat, off, cnt)?);
        off += cnt;
    }

    if let Some((flat_y, offsets)) = flat_scatter {
        let mut dn_outs = Vec::with_capacity(resident_active.len());
        for &exp_id in resident_active {
            let cnt = expert_assignments[exp_id].len();
            dn_outs.push(backend.slice_dim0(flat_y, offsets[exp_id], cnt)?);
        }
        let dn_ok = backend.grouped_linear_into(&act_slices, &dn_weights, &dn_outs)?;
        return Ok(dn_ok);
    }

    let res_flat_y = backend.alloc(&[total_res_rows, hidden], x.dtype())?;
    let mut dn_outs = Vec::with_capacity(resident_active.len());
    let mut off = 0usize;
    for &exp_id in resident_active {
        let cnt = expert_assignments[exp_id].len();
        dn_outs.push(backend.slice_dim0(&res_flat_y, off, cnt)?);
        off += cnt;
    }
    let dn_ok = backend.grouped_linear_into(&act_slices, &dn_weights, &dn_outs)?;
    drop(dn_outs);
    drop(act_slices);
    drop(act_flat);
    if !dn_ok {
        return Ok(false);
    }

    let out_dst = out.expect("allocated");
    if is_single_tok_uniform && total_res_rows > 1 {
        let weights_1k: Vec<f32> = resident_active
            .iter()
            .map(|&e| expert_assignments[e][0].2)
            .collect();
        let w_dev = backend.upload(&HostTensor::from_f32(
            vec![1, total_res_rows],
            &weights_1k,
            x.dtype(),
        )?)?;
        let routed_y = backend.linear(&w_dev, &res_flat_y, None)?;
        backend.inplace_add(out_dst, &routed_y)?;
    } else {
        let mut row_off = 0usize;
        for &exp_id in resident_active {
            for (local_i, &(tok_idx, _, weight)) in expert_assignments[exp_id].iter().enumerate() {
                let y_row = backend.slice_dim0(&res_flat_y, row_off + local_i, 1)?;
                let dst_row = backend.slice_dim0(out_dst, tok_idx, 1)?;
                backend.inplace_add_scaled(&dst_row, &y_row, weight)?;
            }
            row_off += expert_assignments[exp_id].len();
        }
    }

    Ok(true)
}

/// Run one expert forward closure on all tokens assigned to it and write the contiguous
/// `[M, H]` result directly into `flat_y[start_row..start_row + M]` with ONE D2D copy.
fn run_expert_fn_into_flat<F>(
    backend: &dyn OpBackend,
    eval_fn: F,
    x: &BackendTensor,
    flat_y: &BackendTensor,
    start_row: usize,
    assignments: &[(usize, usize, f32)],
) -> InferResult<()>
where
    F: Fn(&dyn OpBackend, &BackendTensor) -> InferResult<BackendTensor>,
{
    let hidden = x.shape()[1];
    let batch_y = if assignments.len() == 1 {
        let tok_in = backend.slice_dim0(x, assignments[0].0, 1)?;
        eval_fn(backend, &tok_in)?
    } else {
        let tok_indices: Vec<usize> = assignments.iter().map(|&(t, _, _)| t).collect();
        let batch_in = backend.gather_rows(x, &tok_indices)?;
        eval_fn(backend, &batch_in)?
    };
    backend.copy_slice(
        flat_y,
        start_row * hidden,
        &batch_y,
        0,
        assignments.len() * hidden,
    )
}

/// Run one expert forward closure on all tokens assigned to it and accumulate weighted rows into `out`.
fn run_expert_fn_and_accumulate<F>(
    backend: &dyn OpBackend,
    eval_fn: F,
    x: &BackendTensor,
    out: &BackendTensor,
    assignments: &[(usize, usize, f32)],
) -> InferResult<()>
where
    F: Fn(&dyn OpBackend, &BackendTensor) -> InferResult<BackendTensor>,
{
    let seq_len = x.shape()[0];

    // Fast Decode path (`S == 1`): zero gather, zero slice, fused scaled add!
    if seq_len == 1 && assignments.len() == 1 {
        let weight = assignments[0].2;
        let exp_y = eval_fn(backend, x)?;
        backend.inplace_add_scaled(out, &exp_y, weight)?;
        return Ok(());
    }

    // Single-token assignment inside a small-batch prefill (`seq_len < 8`): zero-copy `slice_dim0`, fused scaled add.
    if assignments.len() == 1 {
        let (tok_idx, _, weight) = assignments[0];
        let tok_in = backend.slice_dim0(x, tok_idx, 1)?;
        let exp_y = eval_fn(backend, &tok_in)?;
        let tok_out = backend.slice_dim0(out, tok_idx, 1)?;
        backend.inplace_add_scaled(&tok_out, &exp_y, weight)?;
        return Ok(());
    }

    let tok_indices: Vec<usize> = assignments.iter().map(|&(t, _, _)| t).collect();
    let batch_in = backend.gather_rows(x, &tok_indices)?;
    let batch_y = eval_fn(backend, &batch_in)?;
    for (row_i, &(tok_idx, _, weight)) in assignments.iter().enumerate() {
        let y_row = backend.slice_dim0(&batch_y, row_i, 1)?;
        let dst_row = backend.slice_dim0(out, tok_idx, 1)?;
        backend.inplace_add_scaled(&dst_row, &y_row, weight)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_mock::CpuMockBackend;
    use crate::core::tensor::{cosine_similarity, max_abs_err, DType, HostTensor};
    use crate::weights::{pack_expert_to_pinned, HostLinearWeight};

    fn det_host(shape: Vec<usize>, seed: u64, scale: f32) -> HostTensor {
        let n: usize = shape.iter().product();
        let mut s = seed ^ 0xA24B_AED4_963E_E407;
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

    #[test]
    fn moe_router_topk_softmax_norm_true_and_false() {
        let b = CpuMockBackend::new(DType::F32);
        // 2 tokens, 4 experts
        let logits = HostTensor::from_f32(
            vec![2, 4],
            &[1.0, 3.0, 2.0, -1.0, 0.5, 0.5, 2.5, 1.5],
            DType::F32,
        )
        .unwrap();
        let logits_dev = b.upload(&logits).unwrap();

        // norm_topk_prob = false -> raw softmax probabilities for top-2
        let r_raw = b.moe_topk_gating(&logits_dev, 2, false).unwrap();
        assert_eq!(r_raw.len(), 2);
        assert_eq!(r_raw[0][0].0, 1);
        assert_eq!(r_raw[0][1].0, 2);
        assert_eq!(r_raw[1][0].0, 2);
        assert_eq!(r_raw[1][1].0, 3);
        let raw_sum_0 = r_raw[0][0].1 + r_raw[0][1].1;
        assert!(raw_sum_0 > 0.8 && raw_sum_0 < 0.99);

        // norm_topk_prob = true -> renormalized top-2 sum == 1.0 exactly
        let r_norm = b.moe_topk_gating(&logits_dev, 2, true).unwrap();
        for row in &r_norm {
            let s: f32 = row.iter().map(|&(_, w)| w).sum();
            assert!((s - 1.0).abs() < 1e-6, "renorm sum={s}");
        }
        // Ratio preserved exactly
        assert!(
            ((r_norm[0][0].1 / r_norm[0][1].1) - (r_raw[0][0].1 / r_raw[0][1].1)).abs() < 1e-6
        );
    }

    #[test]
    fn sparse_moe_resident_vs_offloaded_bit_exact_prefill_and_decode() {
        let b = CpuMockBackend::new(DType::F32);
        let hidden = 16usize;
        let inter = 24usize;
        let num_experts = 6usize;

        let router_w = det_host(vec![hidden, num_experts], 1, 0.4);
        let router = LinearWeight::dense(b.upload_weight(&router_w).unwrap(), hidden, num_experts, None);

        let mut res_experts = Vec::new();
        let mut mix_experts = Vec::new();
        for e in 0..num_experts {
            let base = (e as u64 + 1) * 31;
            let g = det_host(vec![hidden, inter], base + 1, 0.25);
            let u = det_host(vec![hidden, inter], base + 2, 0.25);
            let d = det_host(vec![inter, hidden], base + 3, 0.25);

            let res_mlp = SwiGluMlp::new(
                LinearWeight::dense(b.upload_weight(&g).unwrap(), hidden, inter, None),
                LinearWeight::dense(b.upload_weight(&u).unwrap(), hidden, inter, None),
                LinearWeight::dense(b.upload_weight(&d).unwrap(), inter, hidden, None),
            );
            res_experts.push(ExpertPlacement::Resident(res_mlp.clone()));

            if e < num_experts / 2 {
                mix_experts.push(ExpertPlacement::Resident(res_mlp));
            } else {
                let pinned = pack_expert_to_pinned(
                    &b,
                    HostLinearWeight::Dense {
                        weight_kn: g,
                        bias: None,
                        in_features: hidden,
                        out_features: inter,
                    },
                    HostLinearWeight::Dense {
                        weight_kn: u,
                        bias: None,
                        in_features: hidden,
                        out_features: inter,
                    },
                    HostLinearWeight::Dense {
                        weight_kn: d,
                        bias: None,
                        in_features: inter,
                        out_features: hidden,
                    },
                )
                .unwrap();
                mix_experts.push(ExpertPlacement::Offloaded(Box::new(pinned)));
            }
        }

        let moe_res = SparseMoe {
            router: router.clone(),
            experts: res_experts,
            shared_expert: None,
            shared_expert_relu2: None,
            shared_expert_gate: None,
            router_bias: None,
            top_k: 3,
            norm_topk_prob: true,
            sync_offload: false,
            telemetry: Arc::new(OffloadTelemetry::new()),
        };
        let tel_async = Arc::new(OffloadTelemetry::new());
        let moe_async = SparseMoe {
            router: router.clone(),
            experts: mix_experts.clone(),
            shared_expert: None,
            shared_expert_relu2: None,
            shared_expert_gate: None,
            router_bias: None,
            top_k: 3,
            norm_topk_prob: true,
            sync_offload: false,
            telemetry: Arc::clone(&tel_async),
        };
        let tel_sync = Arc::new(OffloadTelemetry::new());
        let moe_sync = SparseMoe {
            router,
            experts: mix_experts,
            shared_expert: None,
            shared_expert_relu2: None,
            shared_expert_gate: None,
            router_bias: None,
            top_k: 3,
            norm_topk_prob: true,
            sync_offload: true,
            telemetry: Arc::clone(&tel_sync),
        };

        // Test both batched prefill (S=5) and single-token decode (S=1)
        for &s in &[5usize, 1usize] {
            let x = b.upload(&det_host(vec![s, hidden], 99 + s as u64, 0.5)).unwrap();
            let y_res = b.download(&moe_res.forward(&b, &x).unwrap()).unwrap().to_f32_vec().unwrap();
            let y_async = b.download(&moe_async.forward(&b, &x).unwrap()).unwrap().to_f32_vec().unwrap();
            let y_sync = b.download(&moe_sync.forward(&b, &x).unwrap()).unwrap().to_f32_vec().unwrap();

            assert_eq!(max_abs_err(&y_res, &y_async), 0.0, "S={s} async offload mismatch");
            assert_eq!(max_abs_err(&y_res, &y_sync), 0.0, "S={s} sync offload mismatch");
            assert!((cosine_similarity(&y_res, &y_async) - 1.0).abs() < 1e-12);
        }

        let (hits_a, bytes_a) = tel_async.snapshot();
        let (hits_s, bytes_s) = tel_sync.snapshot();
        assert!(hits_a > 0 && bytes_a > 0);
        assert_eq!(hits_a, hits_s);
        assert_eq!(bytes_a, bytes_s);
    }

    #[test]
    fn sparse_moe_shared_expert_gate_router_bias_and_channel_mixer_exact_parity() {
        let b = CpuMockBackend::new(DType::F32);
        let hidden = 8usize;
        let inter = 12usize;
        let shared_inter = 10usize;
        let num_experts = 4usize;
        let seq_len = 3usize;

        let router_w = det_host(vec![hidden, num_experts], 101, 0.5);
        let router = LinearWeight::dense(
            b.upload_weight(&router_w).unwrap(),
            hidden,
            num_experts,
            None,
        );

        let mut expert_mlps = Vec::new();
        let mut placements = Vec::new();
        for e in 0..num_experts {
            let seed = 200 + (e as u64) * 17;
            let mlp = SwiGluMlp::new(
                LinearWeight::dense(
                    b.upload_weight(&det_host(vec![hidden, inter], seed + 1, 0.3))
                        .unwrap(),
                    hidden,
                    inter,
                    None,
                ),
                LinearWeight::dense(
                    b.upload_weight(&det_host(vec![hidden, inter], seed + 2, 0.3))
                        .unwrap(),
                    hidden,
                    inter,
                    None,
                ),
                LinearWeight::dense(
                    b.upload_weight(&det_host(vec![inter, hidden], seed + 3, 0.3))
                        .unwrap(),
                    inter,
                    hidden,
                    None,
                ),
            );
            placements.push(ExpertPlacement::Resident(mlp.clone()));
            expert_mlps.push(mlp);
        }

        let shared_mlp = SwiGluMlp::new(
            LinearWeight::dense(
                b.upload_weight(&det_host(vec![hidden, shared_inter], 501, 0.3))
                    .unwrap(),
                hidden,
                shared_inter,
                None,
            ),
            LinearWeight::dense(
                b.upload_weight(&det_host(vec![hidden, shared_inter], 502, 0.3))
                    .unwrap(),
                hidden,
                shared_inter,
                None,
            ),
            LinearWeight::dense(
                b.upload_weight(&det_host(vec![shared_inter, hidden], 503, 0.3))
                    .unwrap(),
                shared_inter,
                hidden,
                None,
            ),
        );
        let shared_gate_w = det_host(vec![hidden, 1], 504, 0.6);
        let shared_gate =
            LinearWeight::dense(b.upload_weight(&shared_gate_w).unwrap(), hidden, 1, None);

        // Strong bias on expert 3 forces expert 3 into top-2 selection, while weighting still uses
        // the original unbiased softmax probability `probs[3]`!
        let router_bias = vec![0.0f32, 0.0, 0.0, 2.0];

        let moe = SparseMoe {
            router: router.clone(),
            experts: placements,
            shared_expert: Some(Box::new(shared_mlp.clone())),
            shared_expert_relu2: None,
            shared_expert_gate: Some(shared_gate.clone()),
            router_bias: Some(router_bias.clone()),
            top_k: 2,
            norm_topk_prob: true,
            sync_offload: false,
            telemetry: Arc::new(OffloadTelemetry::new()),
        };

        let x_host = det_host(vec![seq_len, hidden], 777, 0.6);
        let x = b.upload(&x_host).unwrap();

        // Execute via unified ChannelMixer::SparseMoe
        let mixer_moe = ChannelMixer::SparseMoe(Box::new(moe));
        let y_actual = b
            .download(&mixer_moe.forward(&b, &x).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        // Independent manual FP32/FP64 reference:
        let logits = b
            .download(&router.forward(&b, &x).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let routing = route_with_score_bias(&logits, seq_len, num_experts, 2, true, &router_bias).unwrap();
        // Verify expert 3 was indeed promoted to rank 0 for every token by router_bias
        for tok_routes in &routing {
            assert_eq!(tok_routes[0].0, 3);
            let sum_w: f32 = tok_routes.iter().map(|&(_, w)| w).sum();
            assert!((sum_w - 1.0).abs() < 1e-6);
        }

        let mut expert_outs = Vec::new();
        for mlp in &expert_mlps {
            expert_outs.push(
                b.download(&mlp.forward(&b, &x).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap(),
            );
        }
        let shared_raw = b
            .download(&shared_mlp.forward(&b, &x).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let gate_raw = b
            .download(&shared_gate.forward(&b, &x).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        let mut y_ref = vec![0.0f32; seq_len * hidden];
        for t in 0..seq_len {
            let gate_sig = 1.0f32 / (1.0f32 + (-gate_raw[t]).exp());
            for h in 0..hidden {
                let mut acc = 0.0f32;
                for &(e_id, w) in &routing[t] {
                    acc += w * expert_outs[e_id][t * hidden + h];
                }
                acc += gate_sig * shared_raw[t * hidden + h];
                y_ref[t * hidden + h] = acc;
            }
        }

        assert!(
            max_abs_err(&y_actual, &y_ref) < 1e-5,
            "shared+gate+bias max_abs_err={}",
            max_abs_err(&y_actual, &y_ref)
        );
        assert!(cosine_similarity(&y_actual, &y_ref) > 0.999999);

        // Verify ChannelMixer::None returns exact zeros and ChannelMixer::Dense matches SwiGluMlp
        let mixer_none = ChannelMixer::None;
        assert!(mixer_none.is_none());
        let y_none = b
            .download(&mixer_none.forward(&b, &x).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(y_none.iter().all(|&v| v == 0.0));

        let mixer_dense = ChannelMixer::Dense(Box::new(shared_mlp));
        assert!(!mixer_dense.is_none());
        let y_dense = b
            .download(&mixer_dense.forward(&b, &x).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(max_abs_err(&y_dense, &shared_raw), 0.0);
    }

    #[test]
    fn sparse_moe_batched_scatter_reduce_matches_per_row_exact() {
        let b = CpuMockBackend::new(DType::F32);
        let hidden = 16usize;
        let inter = 24usize;
        let num_experts = 8usize;
        let seq_len = 16usize; // >= 8 triggers K-major batched scatter-reduce!

        let router_w = det_host(vec![hidden, num_experts], 99, 0.45);
        let router = LinearWeight::dense(
            b.upload_weight(&router_w).unwrap(),
            hidden,
            num_experts,
            None,
        );
        let mut experts = Vec::new();
        for e in 0..num_experts {
            let base = (e as u64 + 1) * 53;
            let g = det_host(vec![hidden, inter], base + 1, 0.25);
            let u = det_host(vec![hidden, inter], base + 2, 0.25);
            let d = det_host(vec![inter, hidden], base + 3, 0.25);
            if e < 5 {
                experts.push(ExpertPlacement::Resident(SwiGluMlp::new(
                    LinearWeight::dense(b.upload_weight(&g).unwrap(), hidden, inter, None),
                    LinearWeight::dense(b.upload_weight(&u).unwrap(), hidden, inter, None),
                    LinearWeight::dense(b.upload_weight(&d).unwrap(), inter, hidden, None),
                )));
            } else {
                let pinned = pack_expert_to_pinned(
                    &b,
                    HostLinearWeight::Dense {
                        weight_kn: g,
                        bias: None,
                        in_features: hidden,
                        out_features: inter,
                    },
                    HostLinearWeight::Dense {
                        weight_kn: u,
                        bias: None,
                        in_features: hidden,
                        out_features: inter,
                    },
                    HostLinearWeight::Dense {
                        weight_kn: d,
                        bias: None,
                        in_features: inter,
                        out_features: hidden,
                    },
                )
                .unwrap();
                experts.push(ExpertPlacement::Offloaded(Box::new(pinned)));
            }
        }
        let moe = SparseMoe {
            router,
            router_bias: None,
            experts,
            top_k: 3,
            norm_topk_prob: true,
            shared_expert: None,
            shared_expert_relu2: None,
            shared_expert_gate: None,
            sync_offload: false,
            telemetry: Arc::new(OffloadTelemetry::new()),
        };

        let x_host = det_host(vec![seq_len, hidden], 777, 0.8);
        let x_full = b.upload(&x_host).unwrap();
        let y_batched = b
            .download(&moe.forward(&b, &x_full).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();

        // Compare row-by-row against `seq_len == 1` direct per-row path!
        let mut y_single = Vec::with_capacity(seq_len * hidden);
        for t in 0..seq_len {
            let x_row = b.slice_dim0(&x_full, t, 1).unwrap();
            let y_row = b
                .download(&moe.forward(&b, &x_row).unwrap())
                .unwrap()
                .to_f32_vec()
                .unwrap();
            y_single.extend_from_slice(&y_row);
        }

        let err = max_abs_err(&y_batched, &y_single);
        assert!(err < 1e-5, "batched scatter-reduce max_abs_err={err}");
        assert!(cosine_similarity(&y_batched, &y_single) > 0.999999);
    }

    #[test]
    fn swiglu_mlp_fused_vs_split_bit_exact_dense_and_w4a16() {
        use crate::weights::{quantize_linear_kn, QuantScheme};

        let hidden = 64usize;
        let inter = 32usize;
        let g_f32 = det_host(vec![hidden, inter], 1001, 0.3);
        let u_f32 = det_host(vec![hidden, inter], 1002, 0.3);
        let d_f32 = det_host(vec![inter, hidden], 1003, 0.3);

        // 1. Dense F32 & BF16
        for dt in [DType::F32, DType::BF16] {
            let b = CpuMockBackend::new(dt);
            let gate_h = HostLinearWeight::Dense {
                weight_kn: g_f32.cast_to(dt).unwrap(),
                bias: None,
                in_features: hidden,
                out_features: inter,
            };
            let up_h = HostLinearWeight::Dense {
                weight_kn: u_f32.cast_to(dt).unwrap(),
                bias: None,
                in_features: hidden,
                out_features: inter,
            };
            let down_h = HostLinearWeight::Dense {
                weight_kn: d_f32.cast_to(dt).unwrap(),
                bias: None,
                in_features: inter,
                out_features: hidden,
            };
            let fused_h = gate_h.try_fuse_pair_kn(&up_h).unwrap().unwrap();
            let split_mlp = SwiGluMlp::new(
                gate_h.upload_to_hbm(&b).unwrap(),
                up_h.upload_to_hbm(&b).unwrap(),
                down_h.clone().upload_to_hbm(&b).unwrap(),
            );
            let fused_mlp = SwiGluMlp::new_fused(
                fused_h.upload_to_hbm(&b).unwrap(),
                down_h.upload_to_hbm(&b).unwrap(),
            )
            .unwrap();
            assert!(!split_mlp.is_fused());
            assert!(fused_mlp.is_fused());

            for &s in &[1usize, 5usize] {
                let x = b
                    .upload(&det_host(vec![s, hidden], 2000 + s as u64, 0.5).cast_to(dt).unwrap())
                    .unwrap();
                let y_split = b
                    .download(&split_mlp.forward(&b, &x).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let y_fused = b
                    .download(&fused_mlp.forward(&b, &x).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                assert_eq!(y_split, y_fused, "Dense {dt:?} S={s} fused vs split mismatch");
            }
        }

        // 2. W4A16 Symmetric & Asymmetric (I4)
        let b_bf16 = CpuMockBackend::new(DType::BF16);
        for scheme in [QuantScheme::W4A16Symmetric, QuantScheme::W4A16Asymmetric] {
            let gate_h = HostLinearWeight::QuantW4A16 {
                quant: quantize_linear_kn(&g_f32, scheme, 32, DType::BF16).unwrap(),
                bias: None,
            };
            let up_h = HostLinearWeight::QuantW4A16 {
                quant: quantize_linear_kn(&u_f32, scheme, 32, DType::BF16).unwrap(),
                bias: None,
            };
            let down_h = HostLinearWeight::QuantW4A16 {
                quant: quantize_linear_kn(&d_f32, scheme, 32, DType::BF16).unwrap(),
                bias: None,
            };
            let fused_h = gate_h.try_fuse_pair_kn(&up_h).unwrap().unwrap();
            let split_mlp = SwiGluMlp::new(
                gate_h.upload_to_hbm(&b_bf16).unwrap(),
                up_h.upload_to_hbm(&b_bf16).unwrap(),
                down_h.clone().upload_to_hbm(&b_bf16).unwrap(),
            );
            let fused_mlp = SwiGluMlp::new_fused(
                fused_h.upload_to_hbm(&b_bf16).unwrap(),
                down_h.upload_to_hbm(&b_bf16).unwrap(),
            )
            .unwrap();

            for &s in &[1usize, 5usize] {
                let x = b_bf16
                    .upload(
                        &det_host(vec![s, hidden], 3000 + s as u64, 0.5)
                            .cast_to(DType::BF16)
                            .unwrap(),
                    )
                    .unwrap();
                let y_split = b_bf16
                    .download(&split_mlp.forward(&b_bf16, &x).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let y_fused = b_bf16
                    .download(&fused_mlp.forward(&b_bf16, &x).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                assert_eq!(y_split, y_fused, "{scheme:?} S={s} fused vs split mismatch");
            }
        }
    }

    #[test]
    fn sparse_moe_forward_vs_forward_from_pre_exact_parity() {
        let b = CpuMockBackend::new(DType::F32);
        let hidden = 16usize;
        let inter = 24usize;
        let shared_inter = 16usize;
        let num_experts = 6usize;

        let router = LinearWeight::dense(
            b.upload_weight(&det_host(vec![hidden, num_experts], 401, 0.5))
                .unwrap(),
            hidden,
            num_experts,
            None,
        );
        let mut experts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let base = 500 + (e as u64) * 19;
            let gh = HostLinearWeight::Dense {
                weight_kn: det_host(vec![hidden, inter], base + 1, 0.25),
                bias: None,
                in_features: hidden,
                out_features: inter,
            };
            let uh = HostLinearWeight::Dense {
                weight_kn: det_host(vec![hidden, inter], base + 2, 0.25),
                bias: None,
                in_features: hidden,
                out_features: inter,
            };
            let dh = HostLinearWeight::Dense {
                weight_kn: det_host(vec![inter, hidden], base + 3, 0.25),
                bias: None,
                in_features: inter,
                out_features: hidden,
            };
            let gu = gh.try_fuse_pair_kn(&uh).unwrap().unwrap();
            let mlp = SwiGluMlp::new_fused(
                gu.upload_to_hbm(&b).unwrap(),
                dh.upload_to_hbm(&b).unwrap(),
            )
            .unwrap();
            experts.push(ExpertPlacement::Resident(mlp));
        }

        let shared_mlp = SwiGluMlp::new(
            LinearWeight::dense(
                b.upload_weight(&det_host(vec![hidden, shared_inter], 701, 0.3))
                    .unwrap(),
                hidden,
                shared_inter,
                None,
            ),
            LinearWeight::dense(
                b.upload_weight(&det_host(vec![hidden, shared_inter], 702, 0.3))
                    .unwrap(),
                hidden,
                shared_inter,
                None,
            ),
            LinearWeight::dense(
                b.upload_weight(&det_host(vec![shared_inter, hidden], 703, 0.3))
                    .unwrap(),
                shared_inter,
                hidden,
                None,
            ),
        );
        let shared_gate = LinearWeight::dense(
            b.upload_weight(&det_host(vec![hidden, 1], 704, 0.6))
                .unwrap(),
            hidden,
            1,
            None,
        );

        for with_gate in [false, true] {
            let moe = SparseMoe {
                router: router.clone(),
                experts: experts.clone(),
                shared_expert: Some(Box::new(shared_mlp.clone())),
                shared_expert_relu2: None,
                shared_expert_gate: with_gate.then(|| shared_gate.clone()),
                router_bias: None,
                top_k: 3,
                norm_topk_prob: true,
                sync_offload: false,
                telemetry: Arc::new(OffloadTelemetry::new()),
            };

            for &s in &[1usize, 10usize] {
                let x = b
                    .upload(&det_host(vec![s, hidden], 800 + s as u64, 0.5))
                    .unwrap();
                let y_direct = b
                    .download(&moe.forward(&b, &x).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();

                let router_logits = moe.router.forward(&b, &x).unwrap();
                let shared_y = moe.forward_shared_only(&b, &x).unwrap();
                let y_from_pre = b
                    .download(
                        &moe.forward_from_pre(&b, &x, &router_logits, shared_y.as_ref())
                            .unwrap(),
                    )
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();

                let err = max_abs_err(&y_direct, &y_from_pre);
                assert!(
                    err < 1e-6,
                    "forward_from_pre mismatch (with_gate={with_gate}, S={s}): max_abs_err={err}"
                );
            }
        }
    }

    #[test]
    fn sparse_moe_grouped_fast_path_vs_fallback_bit_exact() {
        use crate::weights::{quantize_linear_kn, QuantScheme};

        let hidden = 64usize;
        let inter = 32usize;
        let shared_inter = 32usize;
        let num_experts = 8usize;
        let top_k = 4usize;

        let b_grouped = CpuMockBackend::new(DType::F32).with_grouped_linear(true);
        let b_fallback = CpuMockBackend::new(DType::F32).with_grouped_linear(false);

        for is_w4a16 in [false, true] {
            let build_moe = |b: &CpuMockBackend| -> SparseMoe {
                let router = LinearWeight::dense(
                    b.upload_weight(&det_host(vec![hidden, num_experts], 910, 0.5))
                        .unwrap(),
                    hidden,
                    num_experts,
                    None,
                );
                let mut experts = Vec::with_capacity(num_experts);
                for e in 0..num_experts {
                    let base = 1100 + (e as u64) * 29;
                    let g_f32 = det_host(vec![hidden, inter], base + 1, 0.25);
                    let u_f32 = det_host(vec![hidden, inter], base + 2, 0.25);
                    let d_f32 = det_host(vec![inter, hidden], base + 3, 0.25);
                    let (gh, uh, dh) = if is_w4a16 {
                        (
                            HostLinearWeight::QuantW4A16 {
                                quant: quantize_linear_kn(
                                    &g_f32,
                                    QuantScheme::W4A16Symmetric,
                                    32,
                                    DType::F32,
                                )
                                .unwrap(),
                                bias: None,
                            },
                            HostLinearWeight::QuantW4A16 {
                                quant: quantize_linear_kn(
                                    &u_f32,
                                    QuantScheme::W4A16Symmetric,
                                    32,
                                    DType::F32,
                                )
                                .unwrap(),
                                bias: None,
                            },
                            HostLinearWeight::QuantW4A16 {
                                quant: quantize_linear_kn(
                                    &d_f32,
                                    QuantScheme::W4A16Symmetric,
                                    32,
                                    DType::F32,
                                )
                                .unwrap(),
                                bias: None,
                            },
                        )
                    } else {
                        (
                            HostLinearWeight::Dense {
                                weight_kn: g_f32,
                                bias: None,
                                in_features: hidden,
                                out_features: inter,
                            },
                            HostLinearWeight::Dense {
                                weight_kn: u_f32,
                                bias: None,
                                in_features: hidden,
                                out_features: inter,
                            },
                            HostLinearWeight::Dense {
                                weight_kn: d_f32,
                                bias: None,
                                in_features: inter,
                                out_features: hidden,
                            },
                        )
                    };
                    let gu_h = gh.try_fuse_pair_kn(&uh).unwrap().unwrap();
                    let mlp = SwiGluMlp::new_fused(
                        gu_h.upload_to_hbm(b).unwrap(),
                        dh.upload_to_hbm(b).unwrap(),
                    )
                    .unwrap();
                    experts.push(ExpertPlacement::Resident(mlp));
                }

                let sg_h = HostLinearWeight::Dense {
                    weight_kn: det_host(vec![hidden, shared_inter], 1501, 0.25),
                    bias: None,
                    in_features: hidden,
                    out_features: shared_inter,
                };
                let su_h = HostLinearWeight::Dense {
                    weight_kn: det_host(vec![hidden, shared_inter], 1502, 0.25),
                    bias: None,
                    in_features: hidden,
                    out_features: shared_inter,
                };
                let sd_h = HostLinearWeight::Dense {
                    weight_kn: det_host(vec![shared_inter, hidden], 1503, 0.25),
                    bias: None,
                    in_features: shared_inter,
                    out_features: hidden,
                };
                let sgu_h = sg_h.try_fuse_pair_kn(&su_h).unwrap().unwrap();
                let shared_mlp = SwiGluMlp::new_fused(
                    sgu_h.upload_to_hbm(b).unwrap(),
                    sd_h.upload_to_hbm(b).unwrap(),
                )
                .unwrap();
                let shared_gate = LinearWeight::dense(
                    b.upload_weight(&det_host(vec![hidden, 1], 1504, 0.6))
                        .unwrap(),
                    hidden,
                    1,
                    None,
                );

                SparseMoe {
                    router,
                    experts,
                    shared_expert: Some(Box::new(shared_mlp)),
                    shared_expert_relu2: None,
                    shared_expert_gate: Some(shared_gate),
                    router_bias: None,
                    top_k,
                    norm_topk_prob: true,
                    sync_offload: false,
                    telemetry: Arc::new(OffloadTelemetry::new()),
                }
            };

            let moe_g = build_moe(&b_grouped);
            let moe_f = build_moe(&b_fallback);

            for &seq_len in &[1usize, 3, 4, 10] {
                let x_host = det_host(vec![seq_len, hidden], 1700 + seq_len as u64, 0.5);
                let x_g = b_grouped.upload(&x_host).unwrap();
                let x_f = b_fallback.upload(&x_host).unwrap();

                // 1. Direct `forward`
                let yg = b_grouped
                    .download(&moe_g.forward(&b_grouped, &x_g).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let yf = b_fallback
                    .download(&moe_f.forward(&b_fallback, &x_f).unwrap())
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();
                let err_fwd = max_abs_err(&yg, &yf);
                assert!(
                    err_fwd < 1e-5,
                    "grouped vs fallback forward mismatch (w4a16={is_w4a16}, S={seq_len}): err={err_fwd}"
                );

                // 2. `forward_from_pre` with precomputed `router_logits` + `shared_y`
                let rl_g = moe_g.router.forward(&b_grouped, &x_g).unwrap();
                let sy_g = moe_g.forward_shared_only(&b_grouped, &x_g).unwrap();
                let ygp = b_grouped
                    .download(
                        &moe_g
                            .forward_from_pre(&b_grouped, &x_g, &rl_g, sy_g.as_ref())
                            .unwrap(),
                    )
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();

                let rl_f = moe_f.router.forward(&b_fallback, &x_f).unwrap();
                let sy_f = moe_f.forward_shared_only(&b_fallback, &x_f).unwrap();
                let yfp = b_fallback
                    .download(
                        &moe_f
                            .forward_from_pre(&b_fallback, &x_f, &rl_f, sy_f.as_ref())
                            .unwrap(),
                    )
                    .unwrap()
                    .to_f32_vec()
                    .unwrap();

                let err_pre = max_abs_err(&ygp, &yfp);
                assert!(
                    err_pre < 1e-5,
                    "grouped vs fallback forward_from_pre mismatch (w4a16={is_w4a16}, S={seq_len}): err={err_pre}"
                );
                let err_self = max_abs_err(&yg, &ygp);
                assert!(
                    err_self < 1e-5,
                    "grouped forward vs forward_from_pre mismatch (w4a16={is_w4a16}, S={seq_len}): err={err_self}"
                );
            }
        }
    }
}
