use std::sync::Arc;

use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::offload::{OffloadTelemetry, PinnedExpertWeights, StagedExpertWeights};
use crate::error::{InferError, InferResult};

/// Dense SwiGLU feed-forward channel mixer: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
#[derive(Clone)]
pub struct SwiGluMlp {
    pub gate_proj: LinearWeight,
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

impl SwiGluMlp {
    pub fn from_staged(staged: StagedExpertWeights) -> Self {
        Self {
            gate_proj: staged.gate_proj,
            up_proj: staged.up_proj,
            down_proj: staged.down_proj,
        }
    }

    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        let gate = self.gate_proj.forward(backend, x)?;
        let up = self.up_proj.forward(backend, x)?;
        let act = backend.silu(&gate)?;
        let prod = backend.mul(&act, &up)?;
        self.down_proj.forward(backend, &prod)
    }
}

/// Physical placement of a single MoE expert: either HBM-resident or offloaded to page-locked Host RAM.
#[derive(Clone)]
pub enum ExpertPlacement {
    Resident(SwiGluMlp),
    Offloaded(Box<PinnedExpertWeights>),
}

impl ExpertPlacement {
    pub fn is_resident(&self) -> bool {
        matches!(self, ExpertPlacement::Resident(_))
    }

    pub fn as_offloaded(&self) -> Option<&PinnedExpertWeights> {
        match self {
            ExpertPlacement::Offloaded(p) => Some(p),
            ExpertPlacement::Resident(_) => None,
        }
    }
}

/// Sparse Mixture-of-Experts (MoE) channel mixer supporting:
/// - On-NPU `aclnnMoeGatingTopKSoftmaxV2` routing (downloading ONLY tiny `[S, top_k]` routing table),
/// - Per-expert token batching during Prefill (each active expert runs at most once per prefill),
/// - Dual-stream double-buffered async PCIe prefetching for cold experts in page-locked Host RAM.
#[derive(Clone)]
pub struct SparseMoe {
    pub router: LinearWeight,
    pub experts: Vec<ExpertPlacement>,
    pub shared_expert: Option<SwiGluMlp>,
    pub shared_expert_gate: Option<LinearWeight>,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    /// When `true`, forces synchronous H2D transfer baseline (zero overlap) for A/B benchmarking.
    pub sync_offload: bool,
    pub telemetry: Arc<OffloadTelemetry>,
}

impl SparseMoe {
    pub fn forward(&self, backend: &dyn OpBackend, x: &BackendTensor) -> InferResult<BackendTensor> {
        let sh = x.shape();
        if sh.len() != 2 {
            return Err(InferError::Shape(format!(
                "SparseMoe::forward expects 2D [S, H], got {sh:?}"
            )));
        }
        let seq_len = sh[0];
        let hidden = sh[1];
        let num_experts = self.experts.len();
        if num_experts == 0 {
            return Err(InferError::Runtime("SparseMoe has zero experts".into()));
        }

        let router_logits = self.router.forward(backend, x)?;
        let routing = backend.moe_topk_gating(
            &router_logits,
            self.top_k.min(num_experts),
            self.norm_topk_prob,
        )?;

        // Group token assignments per expert so each active expert executes at most once
        // (batched across all tokens routed to it during prefill; single-token during decode).
        let mut expert_assignments: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];
        for (tok_idx, pairs) in routing.iter().enumerate() {
            for &(exp_id, weight) in pairs {
                if exp_id >= num_experts {
                    return Err(InferError::Runtime(format!(
                        "MoE router selected expert_id={exp_id} >= num_experts={num_experts}"
                    )));
                }
                expert_assignments[exp_id].push((tok_idx, weight));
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

        let out = backend.zeros(&[seq_len, hidden], x.dtype())?;

        // Overlap the FIRST cold expert's PCIe H2D transfer with resident expert AI Core compute!
        if !offloaded_active.is_empty() && !self.sync_offload {
            let first_pinned = self.experts[offloaded_active[0]]
                .as_offloaded()
                .expect("verified offloaded");
            backend.prefetch_expert_async(0, first_pinned)?;
        }

        // 1. Execute all HBM-resident active experts on compute stream.
        for &exp_id in &resident_active {
            if let ExpertPlacement::Resident(ref mlp) = self.experts[exp_id] {
                run_expert_and_accumulate(backend, mlp, x, &out, &expert_assignments[exp_id])?;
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
                let run_res = run_expert_and_accumulate(
                    backend,
                    &mlp,
                    x,
                    &out,
                    &expert_assignments[exp_id],
                );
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

        // 3. Optional always-active shared expert (with optional sigmoid gate).
        if let Some(ref shared) = self.shared_expert {
            let mut shared_y = shared.forward(backend, x)?;
            if let Some(ref gate_lin) = self.shared_expert_gate {
                let gate_logits = gate_lin.forward(backend, x)?;
                let gate_sig = backend.sigmoid(&gate_logits)?;
                shared_y = backend.mul(&shared_y, &gate_sig)?;
            }
            backend.inplace_add(&out, &shared_y)?;
        }

        Ok(out)
    }
}

/// Run one SwiGLU expert on all tokens assigned to it and accumulate weighted rows into `out`.
fn run_expert_and_accumulate(
    backend: &dyn OpBackend,
    mlp: &SwiGluMlp,
    x: &BackendTensor,
    out: &BackendTensor,
    assignments: &[(usize, f32)],
) -> InferResult<()> {
    let seq_len = x.shape()[0];

    // Fast Decode path (`S == 1`): zero gather, zero slice, fused scaled add!
    if seq_len == 1 && assignments.len() == 1 {
        let weight = assignments[0].1;
        let exp_y = mlp.forward(backend, x)?;
        backend.inplace_add_scaled(out, &exp_y, weight)?;
        return Ok(());
    }

    // Single-token assignment inside a multi-token prefill: zero-copy `slice_dim0`, fused scaled add.
    if assignments.len() == 1 {
        let (tok_idx, weight) = assignments[0];
        let tok_in = backend.slice_dim0(x, tok_idx, 1)?;
        let exp_y = mlp.forward(backend, &tok_in)?;
        let tok_out = backend.slice_dim0(out, tok_idx, 1)?;
        backend.inplace_add_scaled(&tok_out, &exp_y, weight)?;
        return Ok(());
    }

    // Batched multi-token prefill path: gather all tokens routed to this expert into ONE
    // contiguous `[M, H]` matrix so gate/up/down execute as single batched GEMMs, then
    // fuse weight scaling directly into `aclnnInplaceAdd(alpha=weight)` (zero `muls` launches!).
    let tok_indices: Vec<usize> = assignments.iter().map(|&(t, _)| t).collect();
    let batch_in = backend.gather_rows(x, &tok_indices)?;
    let batch_y = mlp.forward(backend, &batch_in)?;
    for (row_i, &(tok_idx, weight)) in assignments.iter().enumerate() {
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

            let res_mlp = SwiGluMlp {
                gate_proj: LinearWeight::dense(b.upload_weight(&g).unwrap(), hidden, inter, None),
                up_proj: LinearWeight::dense(b.upload_weight(&u).unwrap(), hidden, inter, None),
                down_proj: LinearWeight::dense(b.upload_weight(&d).unwrap(), inter, hidden, None),
            };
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
            shared_expert_gate: None,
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
            shared_expert_gate: None,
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
            shared_expert_gate: None,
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
}
