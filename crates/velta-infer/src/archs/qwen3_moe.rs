use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::archs::config::{ModelConfig, PreQuantFormat};
use crate::archs::qwen3::{
    capture_decode_head_graph, capture_layer_decode_attn_pre_graph, capture_layer_decode_mlp_graph,
    detect_model_prefix, load_linear, open_quant_cache_checked, open_safetensors_checked,
    AclGraphStats, StaticDecodeAttnPreGraph, StaticDecodeHeadGraph, StaticDecodeMlpGraph,
};
use crate::archs::{ForwardDump, LoadOptions};
use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::offload::{align_up_256, OffloadStats, OffloadTelemetry};
use crate::core::tensor::{DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::{
    DepthSchedule, ExpertPlacement, GqaAttention, RmsNorm, RopeTable, SparseMoe, SwiGluMlp,
};
use crate::state::{KvCacheMode, LayerKvCache, LayerState, ModelState};
use crate::weights::{
    pack_expert_to_pinned, prepare_linear_weight_host, try_load_prequant_linear,
    try_load_prequant_linear_host, upload_linear_weight, upload_transposed_2d_streaming,
    HostLinearWeight, QuantCacheSession, QuantConfig, SafetensorsLoader,
};

/// Feed-forward block inside a Qwen3-MoE decoder layer (either sparse MoE or dense SwiGLU).
pub enum Qwen3MoeFfn {
    Dense(SwiGluMlp),
    Moe(SparseMoe),
}

/// Single decoder layer for `Qwen3MoeForCausalLM` (GQA + QK-Norm + Sparse MoE / Dense MLP).
pub struct Qwen3MoeLayer {
    pub input_layernorm: RmsNorm,
    pub self_attn: GqaAttention,
    pub post_attention_layernorm: RmsNorm,
    pub ffn: Qwen3MoeFfn,
    pub decode_pre_graph: Option<StaticDecodeAttnPreGraph>,
    pub decode_mlp_graph: Option<StaticDecodeMlpGraph>,
}

/// Complete Sparse MoE `Qwen3MoeForCausalLM` model (e.g., `Qwen3-30B-A3B-GPTQ-Int4`)
/// with optional dual-stream pinned-RAM heterogeneous expert offloading and `AclGraph` decode capture.
pub struct Qwen3MoeModel {
    pub config: ModelConfig,
    pub embed_tokens: BackendTensor,
    pub layers: Vec<Qwen3MoeLayer>,
    pub norm: RmsNorm,
    pub lm_head: LinearWeight,
    pub rope: RopeTable,
    pub schedule: DepthSchedule,
    pub use_acl_graph: bool,
    pub decode_head_graph: Option<StaticDecodeHeadGraph>,
    pub graph_stats: AclGraphStats,
    pub kv_mode: KvCacheMode,
    pub telemetry: Arc<OffloadTelemetry>,
    total_experts: usize,
    hbm_resident_experts: usize,
    offloaded_experts: usize,
    hbm_budget_bytes: Option<usize>,
    pinned_ram_bytes: usize,
    sync_offload: bool,
}

impl Qwen3MoeModel {
    /// Stream weights tensor-by-tensor (and expert-by-expert) from `model_dir` directly onto
    /// `backend` (HBM `WeightArena` for resident weights, `HostPinnedBuf` for cold offloaded experts).
    pub fn load(
        model_dir: &Path,
        config: ModelConfig,
        backend: &dyn OpBackend,
        quant_cfg: &QuantConfig,
        max_seq_len: usize,
        opts: &LoadOptions,
    ) -> InferResult<Self> {
        let t_start = Instant::now();
        let mut loader = open_safetensors_checked(model_dir, opts)?;
        let prefix = detect_model_prefix(&loader)?;
        let mut cache = open_quant_cache_checked(model_dir, quant_cfg, opts)?;
        let pre_quant = config.pre_quant.as_ref();
        let compute_dtype = backend.compute_dtype();
        let effective_max_seq = max_seq_len.min(config.max_position_embeddings);
        let num_moe_layers = (0..config.num_hidden_layers)
            .filter(|&i| config.is_moe_layer(i))
            .count()
            .max(1);

        if let Some(pq) = pre_quant {
            eprintln!(
                "[velta] detected pre-quantized MoE checkpoint: {} (group_size={}, experts={}, top_k={}) — zero-requantization direct load",
                pq.label(),
                pq.group_size(),
                config.num_experts,
                config.num_experts_per_tok
            );
        }

        // Compute upfront expert HBM budget so ALL non-expert weights (embed, lm_head, norms,
        // attention, routers, dense layers) + KV cache + workspace ALWAYS remain HBM-resident,
        // and balance expert residency evenly across all MoE layers so resident experts hide the
        // first offloaded expert's PCIe DMA on every layer!
        let expert_hbm_budget = match opts.max_hbm_bytes {
            Some(limit) => {
                let dt_bytes = compute_dtype.elem_size_bytes().unwrap_or(2);
                let non_expert_bytes = estimate_non_expert_hbm_bytes(
                    &loader,
                    &config,
                    prefix,
                    dt_bytes,
                    pre_quant,
                );
                let kv_reserve = config.num_hidden_layers
                    * 2
                    * config.num_key_value_heads
                    * effective_max_seq
                    * config.head_dim
                    * dt_bytes;
                // On real NPU budgets (>= 2 GiB), reserve 1024 MiB for WeightArena slab slack +
                // WorkspaceArena + activations + double-buffered staging slots.
                let ws_reserve = if limit >= 2 * 1024 * 1024 * 1024 {
                    1024 * 1024 * 1024
                } else {
                    0
                };
                let reserved = non_expert_bytes
                    .saturating_add(kv_reserve)
                    .saturating_add(ws_reserve);
                let budget = limit.saturating_sub(reserved);
                eprintln!(
                    "[velta] MoE HBM budget: limit={:.2} MiB | reserved(non-expert+KV+ws)={:.2} MiB | expert_hbm_budget={:.2} MiB ({:.2} MiB/layer) | offload_mode={}",
                    limit as f64 / (1024.0 * 1024.0),
                    reserved as f64 / (1024.0 * 1024.0),
                    budget as f64 / (1024.0 * 1024.0),
                    (budget as f64 / num_moe_layers as f64) / (1024.0 * 1024.0),
                    if opts.sync_offload { "sync-baseline" } else { "async-double-buf" }
                );
                budget
            }
            None => usize::MAX,
        };

        let embed_key = format!("{prefix}embed_tokens.weight");
        let embed_host = loader
            .read_tensor_owned(&embed_key)?
            .into_dtype(compute_dtype)?;
        let embed_tokens = backend.upload_weight(&embed_host)?;

        let lm_head = if let Some(pq_lm) =
            try_load_prequant_linear(&mut loader, "lm_head", pre_quant, backend)?
        {
            drop(embed_host);
            pq_lm
        } else if loader.contains("lm_head.weight") {
            drop(embed_host);
            let w = loader.read_tensor_owned("lm_head.weight")?;
            upload_linear_weight(
                "lm_head.weight",
                &w,
                None,
                backend,
                quant_cfg,
                cache.as_mut(),
            )?
        } else if config.tie_word_embeddings {
            let w_dev = upload_transposed_2d_streaming(backend, &embed_host, compute_dtype)?;
            drop(embed_host);
            LinearWeight::dense(w_dev, config.hidden_size, config.vocab_size, None)
        } else {
            return Err(InferError::Weight(
                "lm_head.weight not found and tie_word_embeddings=false".into(),
            ));
        };

        let telemetry = Arc::new(OffloadTelemetry::new());
        let mut total_experts = 0usize;
        let mut hbm_resident_experts = 0usize;
        let mut offloaded_experts = 0usize;
        let mut used_expert_hbm_bytes = 0usize;
        let mut pinned_ram_bytes = 0usize;
        let mut dense_layer_count = 0usize;
        let mut moe_layer_seen = 0usize;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let log_progress = config.num_hidden_layers >= 8 || config.num_experts >= 16;

        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}layers.{i}.");

            let in_norm_host = loader.read_tensor_owned(&format!("{lp}input_layernorm.weight"))?;
            let input_layernorm = RmsNorm::from_host(
                backend,
                &in_norm_host,
                config.rms_norm_eps,
                config.rms_norm_add_one,
            )?;

            let q_proj = load_linear(
                &mut loader,
                &format!("{lp}self_attn.q_proj"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_mut(),
            )?;
            let k_proj = load_linear(
                &mut loader,
                &format!("{lp}self_attn.k_proj"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_mut(),
            )?;
            let v_proj = load_linear(
                &mut loader,
                &format!("{lp}self_attn.v_proj"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_mut(),
            )?;
            let o_proj = load_linear(
                &mut loader,
                &format!("{lp}self_attn.o_proj"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_mut(),
            )?;

            let q_norm_key = format!("{lp}self_attn.q_norm.weight");
            let q_norm = if loader.contains(&q_norm_key) {
                let h = loader.read_tensor_owned(&q_norm_key)?;
                Some(RmsNorm::from_host(
                    backend,
                    &h,
                    config.rms_norm_eps,
                    config.rms_norm_add_one,
                )?)
            } else {
                None
            };
            let k_norm_key = format!("{lp}self_attn.k_norm.weight");
            let k_norm = if loader.contains(&k_norm_key) {
                let h = loader.read_tensor_owned(&k_norm_key)?;
                Some(RmsNorm::from_host(
                    backend,
                    &h,
                    config.rms_norm_eps,
                    config.rms_norm_add_one,
                )?)
            } else {
                None
            };

            let attn_output_gate =
                q_proj.out_features() == 2 * config.num_attention_heads * config.head_dim;

            let self_attn = GqaAttention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                num_heads: config.num_attention_heads,
                num_kv_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                attn_output_gate,
                scale: 1.0 / (config.head_dim as f64).sqrt(),
            };

            let post_norm_host =
                loader.read_tensor_owned(&format!("{lp}post_attention_layernorm.weight"))?;
            let post_attention_layernorm = RmsNorm::from_host(
                backend,
                &post_norm_host,
                config.rms_norm_eps,
                config.rms_norm_add_one,
            )?;

            let ffn = if config.is_moe_layer(i) {
                moe_layer_seen += 1;
                // Balanced cumulative cap per MoE layer so EVERY layer keeps a fair share of
                // resident experts to overlap and hide cold-expert PCIe DMA!
                let layer_cum_budget = if opts.max_hbm_bytes.is_some() {
                    ((expert_hbm_budget as u128) * (moe_layer_seen as u128)
                        / (num_moe_layers as u128)) as usize
                } else {
                    usize::MAX
                };

                // Router is ALWAYS HBM-resident and protected in BF16/F32 (`should_quantize_tensor` returns false for `.gate.`).
                let router = load_linear(
                    &mut loader,
                    &format!("{lp}mlp.gate"),
                    backend,
                    quant_cfg,
                    pre_quant,
                    cache.as_mut(),
                )?;

                let mut experts = Vec::with_capacity(config.num_experts);
                for e in 0..config.num_experts {
                    let ep = format!("{lp}mlp.experts.{e}.");
                    let gate_h = load_linear_host(
                        &mut loader,
                        &format!("{ep}gate_proj"),
                        compute_dtype,
                        quant_cfg,
                        pre_quant,
                        cache.as_mut(),
                    )?;
                    let up_h = load_linear_host(
                        &mut loader,
                        &format!("{ep}up_proj"),
                        compute_dtype,
                        quant_cfg,
                        pre_quant,
                        cache.as_mut(),
                    )?;
                    let down_h = load_linear_host(
                        &mut loader,
                        &format!("{ep}down_proj"),
                        compute_dtype,
                        quant_cfg,
                        pre_quant,
                        cache.as_mut(),
                    )?;

                    let expert_bytes = gate_h
                        .aligned_byte_len()
                        .saturating_add(up_h.aligned_byte_len())
                        .saturating_add(down_h.aligned_byte_len());
                    total_experts += 1;

                    if used_expert_hbm_bytes.saturating_add(expert_bytes) <= layer_cum_budget {
                        let mlp = SwiGluMlp {
                            gate_proj: gate_h.upload_to_hbm(backend)?,
                            up_proj: up_h.upload_to_hbm(backend)?,
                            down_proj: down_h.upload_to_hbm(backend)?,
                        };
                        used_expert_hbm_bytes = used_expert_hbm_bytes.saturating_add(expert_bytes);
                        hbm_resident_experts += 1;
                        experts.push(ExpertPlacement::Resident(mlp));
                    } else {
                        let pinned = pack_expert_to_pinned(backend, gate_h, up_h, down_h)?;
                        pinned_ram_bytes = pinned_ram_bytes.saturating_add(pinned.total_bytes());
                        offloaded_experts += 1;
                        experts.push(ExpertPlacement::Offloaded(Box::new(pinned)));
                    }
                }

                // Optional shared expert (+ sigmoid gate) if present in checkpoint
                let shared_base = format!("{lp}mlp.shared_expert");
                let has_shared = loader.contains(&format!("{shared_base}.gate_proj.weight"))
                    || loader.contains(&format!("{shared_base}.gate_proj.qweight"))
                    || loader.contains(&format!("{shared_base}.gate_proj.weight_packed"));
                let shared_expert = if has_shared {
                    Some(SwiGluMlp {
                        gate_proj: load_linear(
                            &mut loader,
                            &format!("{shared_base}.gate_proj"),
                            backend,
                            quant_cfg,
                            pre_quant,
                            cache.as_mut(),
                        )?,
                        up_proj: load_linear(
                            &mut loader,
                            &format!("{shared_base}.up_proj"),
                            backend,
                            quant_cfg,
                            pre_quant,
                            cache.as_mut(),
                        )?,
                        down_proj: load_linear(
                            &mut loader,
                            &format!("{shared_base}.down_proj"),
                            backend,
                            quant_cfg,
                            pre_quant,
                            cache.as_mut(),
                        )?,
                    })
                } else {
                    None
                };
                let shared_gate_base = format!("{lp}mlp.shared_expert_gate");
                let shared_expert_gate = if loader.contains(&format!("{shared_gate_base}.weight")) {
                    Some(load_linear(
                        &mut loader,
                        &shared_gate_base,
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_mut(),
                    )?)
                } else {
                    None
                };

                Qwen3MoeFfn::Moe(SparseMoe {
                    router,
                    experts,
                    shared_expert,
                    shared_expert_gate,
                    top_k: config.num_experts_per_tok,
                    norm_topk_prob: config.norm_topk_prob,
                    sync_offload: opts.sync_offload,
                    telemetry: Arc::clone(&telemetry),
                })
            } else {
                dense_layer_count += 1;
                let gate_proj = load_linear(
                    &mut loader,
                    &format!("{lp}mlp.gate_proj"),
                    backend,
                    quant_cfg,
                    pre_quant,
                    cache.as_mut(),
                )?;
                let up_proj = load_linear(
                    &mut loader,
                    &format!("{lp}mlp.up_proj"),
                    backend,
                    quant_cfg,
                    pre_quant,
                    cache.as_mut(),
                )?;
                let down_proj = load_linear(
                    &mut loader,
                    &format!("{lp}mlp.down_proj"),
                    backend,
                    quant_cfg,
                    pre_quant,
                    cache.as_mut(),
                )?;
                Qwen3MoeFfn::Dense(SwiGluMlp {
                    gate_proj,
                    up_proj,
                    down_proj,
                })
            };

            layers.push(Qwen3MoeLayer {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                ffn,
                decode_pre_graph: None,
                decode_mlp_graph: None,
            });

            if log_progress && ((i + 1) % 8 == 0 || i + 1 == config.num_hidden_layers) {
                eprintln!(
                    "[velta] Qwen3-MoE loaded layer {}/{} (resident_experts={}, offloaded={}, elapsed={:.1}s)",
                    i + 1,
                    config.num_hidden_layers,
                    hbm_resident_experts,
                    offloaded_experts,
                    t_start.elapsed().as_secs_f64()
                );
            }
        }

        let norm_host = loader.read_tensor_owned(&format!("{prefix}norm.weight"))?;
        let norm = RmsNorm::from_host(
            backend,
            &norm_host,
            config.rms_norm_eps,
            config.rms_norm_add_one,
        )?;

        loader.release_scratch();
        if let Some(c) = cache {
            c.finish()?;
        }

        let rope = RopeTable::new(
            backend,
            effective_max_seq,
            config.head_dim,
            config.rope_theta,
            config.partial_rotary_factor,
        )?;
        let schedule = DepthSchedule::standard(config.num_hidden_layers);

        // Static S=1 Decode AclGraph capture: Head (first!) + AttnPre (all layers) + MLP (dense layers only)
        let mut graph_stats = AclGraphStats {
            pre_total: layers.len(),
            mlp_total: dense_layer_count,
            head_total: 1,
            ..Default::default()
        };
        let mut decode_head_graph = None;
        if opts.use_acl_graph {
            if backend.supports_graph_capture() {
                if let Some(hg) = capture_decode_head_graph(
                    backend,
                    &norm,
                    &lm_head,
                    config.hidden_size,
                    config.vocab_size,
                )? {
                    decode_head_graph = Some(hg);
                    graph_stats.head_captured = 1;
                }
                for layer in &mut layers {
                    if let Some(pg) = capture_layer_decode_attn_pre_graph(
                        backend,
                        &layer.input_layernorm,
                        &layer.self_attn,
                        config.hidden_size,
                    )? {
                        layer.decode_pre_graph = Some(pg);
                        graph_stats.pre_captured += 1;
                    }
                    if let Qwen3MoeFfn::Dense(ref mlp) = layer.ffn {
                        if let Some(mg) = capture_layer_decode_mlp_graph(
                            backend,
                            &layer.post_attention_layernorm,
                            mlp,
                            config.hidden_size,
                        )? {
                            layer.decode_mlp_graph = Some(mg);
                            graph_stats.mlp_captured += 1;
                        }
                    }
                }
                eprintln!(
                    "[velta] Qwen3-MoE AclGraph static decode capture: {graph_stats} (RoPE+KV+IncreFlashAttention+SparseMoE stay Eager)"
                );
            } else {
                eprintln!(
                    "[velta] AclGraph requested but backend {} does not support graph capture; using Eager mode",
                    backend.device_name()
                );
            }
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            schedule,
            use_acl_graph: opts.use_acl_graph,
            decode_head_graph,
            graph_stats,
            kv_mode: opts.kv_mode(),
            telemetry,
            total_experts,
            hbm_resident_experts,
            offloaded_experts,
            hbm_budget_bytes: opts.max_hbm_bytes,
            pinned_ram_bytes,
            sync_offload: opts.sync_offload,
        })
    }

    pub fn offload_stats(&self) -> OffloadStats {
        let (offload_hits, async_prefetch_bytes) = self.telemetry.snapshot();
        OffloadStats {
            total_experts: self.total_experts,
            hbm_resident_experts: self.hbm_resident_experts,
            offloaded_experts: self.offloaded_experts,
            hbm_budget_bytes: self.hbm_budget_bytes,
            pinned_ram_bytes: self.pinned_ram_bytes,
            sync_offload: self.sync_offload,
            offload_hits,
            async_prefetch_bytes,
        }
    }

    pub fn new_state(&self, backend: &dyn OpBackend, max_seq_len: usize) -> InferResult<ModelState> {
        let dtype = backend.compute_dtype();
        let mut layer_states = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            layer_states.push(LayerState::Kv(LayerKvCache::new(
                backend,
                self.config.num_key_value_heads,
                max_seq_len,
                self.config.head_dim,
                dtype,
                self.kv_mode,
            )?));
        }
        Ok(ModelState::new(layer_states, max_seq_len))
    }

    pub fn prefill(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        if token_ids.is_empty() {
            return Err(InferError::Runtime("prefill received empty token_ids".into()));
        }
        let hidden = self.forward_hidden(backend, token_ids, state, None)?;
        let seq_len = token_ids.len();
        let last_hidden = backend.slice_dim0(&hidden, seq_len - 1, 1)?;
        let normed = self.norm.forward(backend, &last_hidden)?;
        self.lm_head.forward(backend, &normed)
    }

    pub fn decode_step(
        &self,
        backend: &dyn OpBackend,
        token_id: u32,
        state: &mut ModelState,
    ) -> InferResult<BackendTensor> {
        let hidden = self.forward_hidden(backend, &[token_id], state, None)?;
        if let Some(ref hg) = self.decode_head_graph {
            return hg.replay(backend, &hidden, self.config.hidden_size);
        }
        let normed = self.norm.forward(backend, &hidden)?;
        self.lm_head.forward(backend, &normed)
    }

    pub fn forward_with_layer_dumps(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
    ) -> InferResult<ForwardDump> {
        let mut dumps: Vec<(String, HostTensor)> = Vec::with_capacity(self.layers.len() + 3);
        let hidden = self.forward_hidden(backend, token_ids, state, Some(&mut dumps))?;
        let normed = self.norm.forward(backend, &hidden)?;
        let normed_f32 = backend.download(&normed)?.into_dtype(DType::F32)?;
        dumps.push(("final_norm".to_string(), normed_f32));

        let logits_dev = self.lm_head.forward(backend, &normed)?;
        let logits_f32 = backend.download(&logits_dev)?.into_dtype(DType::F32)?;
        dumps.push(("logits".to_string(), logits_f32.clone()));

        Ok(ForwardDump {
            tensors: dumps,
            logits: logits_f32,
        })
    }

    fn forward_hidden(
        &self,
        backend: &dyn OpBackend,
        token_ids: &[u32],
        state: &mut ModelState,
        mut dumps: Option<&mut Vec<(String, HostTensor)>>,
    ) -> InferResult<BackendTensor> {
        let start_pos = state.seq_len();
        let seq_len = token_ids.len();
        let ids_i64: Vec<i64> = token_ids.iter().map(|&id| id as i64).collect();
        let ids_host = HostTensor::from_i64(vec![seq_len], &ids_i64)?;
        let ids_dev = backend.upload(&ids_host)?;

        let mut hidden = backend.embedding(&self.embed_tokens, &ids_dev)?;
        if let Some(ref mut d) = dumps {
            d.push((
                "embed".to_string(),
                backend.download(&hidden)?.into_dtype(DType::F32)?,
            ));
        }

        let hidden_size = self.config.hidden_size;
        let allow_graph = seq_len == 1 && dumps.is_none();

        for layer_idx in self.schedule.execution_order() {
            let layer = &self.layers[layer_idx];
            let kv = state.layer_mut(layer_idx)?.as_kv_mut()?;

            let attn_out = if allow_graph {
                if let Some(ref pg) = layer.decode_pre_graph {
                    pg.replay(backend, &hidden, hidden_size)?;
                    layer.self_attn.forward_from_qkv(
                        backend,
                        &pg.out_q,
                        &pg.out_k,
                        &pg.out_v,
                        pg.out_gate.as_ref(),
                        &self.rope,
                        start_pos,
                        kv,
                    )?
                } else {
                    let normed_in = layer.input_layernorm.forward(backend, &hidden)?;
                    layer
                        .self_attn
                        .forward(backend, &normed_in, &self.rope, start_pos, kv)?
                }
            } else {
                let normed_in = layer.input_layernorm.forward(backend, &hidden)?;
                layer
                    .self_attn
                    .forward(backend, &normed_in, &self.rope, start_pos, kv)?
            };

            if allow_graph {
                if let Some(ref g) = layer.decode_mlp_graph {
                    hidden = g.replay(backend, &hidden, &attn_out, hidden_size)?;
                    continue;
                }
            }

            let (normed_post, residual_mid) = layer
                .post_attention_layernorm
                .forward_add(backend, &hidden, &attn_out)?;
            let ffn_out = match &layer.ffn {
                Qwen3MoeFfn::Dense(mlp) => mlp.forward(backend, &normed_post)?,
                Qwen3MoeFfn::Moe(moe) => moe.forward(backend, &normed_post)?,
            };
            hidden = backend.add(&residual_mid, &ffn_out)?;

            if let Some(ref mut d) = dumps {
                d.push((
                    format!("layer.{layer_idx}"),
                    backend.download(&hidden)?.into_dtype(DType::F32)?,
                ));
            }
        }

        state.advance_seq_len(seq_len);
        Ok(hidden)
    }
}

/// Load a linear projection (pre-quantized or dense/on-the-fly quantized) into host memory
/// WITHOUT uploading to HBM yet — used to decide Resident vs Offloaded placement cleanly.
fn load_linear_host(
    loader: &mut SafetensorsLoader,
    base_name: &str,
    compute_dtype: DType,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    cache: Option<&mut QuantCacheSession>,
) -> InferResult<HostLinearWeight> {
    if let Some(pq_host) =
        try_load_prequant_linear_host(loader, base_name, pre_quant, compute_dtype)?
    {
        return Ok(pq_host);
    }
    let w_key = format!("{base_name}.weight");
    let b_key = format!("{base_name}.bias");
    let w = loader.read_tensor_owned(&w_key)?;
    let b = if loader.contains(&b_key) {
        Some(loader.read_tensor_owned(&b_key)?)
    } else {
        None
    };
    prepare_linear_weight_host(&w_key, &w, b.as_ref(), compute_dtype, quant_cfg, cache)
}

/// Upfront estimate of HBM bytes occupied by all non-expert tensors (embeddings, lm_head, norms,
/// attention projections, routers, shared experts, and dense layers) from safetensors metadata alone.
fn estimate_non_expert_hbm_bytes(
    loader: &SafetensorsLoader,
    config: &ModelConfig,
    prefix: &str,
    compute_dtype_bytes: usize,
    pre_quant: Option<&PreQuantFormat>,
) -> usize {
    let mut total = 0usize;
    let is_sym_gptq = matches!(pre_quant, Some(PreQuantFormat::Gptq { sym: true, .. }));

    for name in loader.tensor_names() {
        if name.contains(".mlp.experts.") {
            continue;
        }
        let Some(info) = loader.tensor_info(name) else {
            continue;
        };
        let bytes = if name.ends_with(".g_idx") {
            0
        } else if name.ends_with(".qweight") || name.ends_with(".weight_packed") {
            // I32 [K/8, N] or [K, N/8] has exact same byte length as packed I4 [K, N].
            align_up_256(info.byte_len)
        } else if name.ends_with(".qzeros") {
            if is_sym_gptq {
                0
            } else {
                // Unpacked offset has 8x more elements than packed I32 qzeros.
                let elems = info.shape.iter().product::<usize>().saturating_mul(8);
                align_up_256(elems.saturating_mul(compute_dtype_bytes))
            }
        } else {
            let elems: usize = info.shape.iter().product();
            align_up_256(elems.saturating_mul(compute_dtype_bytes))
        };
        total = total.saturating_add(bytes);
    }

    // Account for tied lm_head copy uploaded separately in transposed [H, V] layout
    if config.tie_word_embeddings && !loader.contains("lm_head.weight") && !loader.contains("lm_head.qweight") {
        let embed_key = format!("{prefix}embed_tokens.weight");
        if let Some(info) = loader.tensor_info(&embed_key) {
            let elems: usize = info.shape.iter().product();
            total = total.saturating_add(align_up_256(elems.saturating_mul(compute_dtype_bytes)));
        }
    }
    total
}
