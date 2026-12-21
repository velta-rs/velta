use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::archs::config::ModelConfig;
use crate::archs::unified::{
    detect_model_prefix, estimate_non_expert_hbm_bytes, load_embed_and_lm_head,
    load_gqa_attention, load_rms_norm, load_sparse_moe, load_swiglu_mlp, open_quant_cache_checked,
    open_safetensors_checked, MoeLoadAccounting, MoeOffloadTracker, UnifiedLayer, UnifiedModel,
};
use crate::archs::LoadOptions;
use crate::core::backend::OpBackend;
use crate::core::offload::OffloadTelemetry;
use crate::error::InferResult;
use crate::primitives::{ChannelMixer, TokenMixer};
use crate::weights::QuantConfig;

/// Sparse MoE Qwen3 model (`Qwen3MoeForCausalLM`) supporting dual-stream pinned-RAM async
/// expert offloading (`--max-hbm-gib`), assembled onto [`UnifiedModel`].
pub struct Qwen3MoeModel(pub UnifiedModel);

impl Deref for Qwen3MoeModel {
    type Target = UnifiedModel;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Qwen3MoeModel {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Qwen3MoeModel {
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

        if let Some(pq) = pre_quant {
            eprintln!(
                "[velta] detected pre-quantized MoE checkpoint: {} (group_size={}, experts={}, top_k={})",
                pq.label(),
                pq.group_size(),
                config.num_experts,
                config.num_experts_per_tok
            );
        }

        let compute_dtype = backend.compute_dtype();
        let dt_bytes = compute_dtype.elem_size_bytes().unwrap_or(2);
        let effective_max_seq = max_seq_len.min(config.max_position_embeddings).max(64);
        let num_moe_layers = (0..config.num_hidden_layers)
            .filter(|&i| config.is_moe_layer(i))
            .count()
            .max(1);

        let expert_hbm_budget = match opts.max_hbm_bytes {
            Some(limit) => {
                let non_expert = estimate_non_expert_hbm_bytes(
                    &loader,
                    &config,
                    prefix,
                    dt_bytes,
                    pre_quant,
                    backend.supports_native_fp8_block(),
                    backend.supports_native_mxfp4(),
                );
                let kv_res = config.num_hidden_layers
                    * 2
                    * config.num_key_value_heads
                    * effective_max_seq
                    * config.head_dim
                    * dt_bytes;
                let ws_res = if limit >= 2 * 1024 * 1024 * 1024 {
                    1024 * 1024 * 1024
                } else {
                    0
                };
                let reserved = non_expert.saturating_add(kv_res).saturating_add(ws_res);
                let budget = limit.saturating_sub(reserved);
                eprintln!(
                    "[velta] MoE HBM budget: limit={:.2} MiB | reserved={:.2} MiB | expert_budget={:.2} MiB ({:.2} MiB/layer) | offload={}",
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

        let (embed_tokens, lm_head) = load_embed_and_lm_head(
            &mut loader,
            prefix,
            &config,
            backend,
            quant_cfg,
            pre_quant,
            cache.as_mut(),
        )?;

        let mut acct = MoeLoadAccounting {
            total_experts: 0,
            hbm_resident_experts: 0,
            offloaded_experts: 0,
            used_expert_hbm_bytes: 0,
            pinned_ram_bytes: 0,
            telemetry: Arc::new(OffloadTelemetry::new()),
        };
        let mut moe_layer_seen = 0usize;
        let log_progress = config.num_hidden_layers >= 8 || config.num_experts >= 16;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}layers.{i}.");
            let input_layernorm = load_rms_norm(
                &mut loader,
                &format!("{lp}input_layernorm.weight"),
                backend,
                config.rms_norm_eps,
                config.rms_norm_add_one,
            )?;
            let attn = load_gqa_attention(
                &mut loader,
                &format!("{lp}self_attn"),
                &config,
                backend,
                quant_cfg,
                pre_quant,
                cache.as_mut(),
            )?;
            let post_attention_layernorm = load_rms_norm(
                &mut loader,
                &format!("{lp}post_attention_layernorm.weight"),
                backend,
                config.rms_norm_eps,
                config.rms_norm_add_one,
            )?;

            let channel_mixer = if config.is_moe_layer(i) {
                moe_layer_seen += 1;
                let layer_cum_budget = if opts.max_hbm_bytes.is_some() {
                    ((expert_hbm_budget as u128) * (moe_layer_seen as u128)
                        / (num_moe_layers as u128)) as usize
                } else {
                    usize::MAX
                };
                let moe = load_sparse_moe(
                    &mut loader,
                    &format!("{lp}mlp"),
                    &config,
                    backend,
                    quant_cfg,
                    pre_quant,
                    cache.as_mut(),
                    layer_cum_budget,
                    opts.sync_offload,
                    &mut acct,
                )?;
                ChannelMixer::SparseMoe(Box::new(moe))
            } else {
                let mlp = load_swiglu_mlp(
                    &mut loader,
                    &format!("{lp}mlp"),
                    backend,
                    quant_cfg,
                    pre_quant,
                    cache.as_mut(),
                )?;
                ChannelMixer::Dense(Box::new(mlp))
            };

            layers.push(UnifiedLayer {
                input_layernorm: Some(input_layernorm),
                attn_hc: None,
                qwen4_ple: None,
                token_mixer: TokenMixer::Gqa(Box::new(attn)),
                external_lookup: None,
                post_attention_layernorm: Some(post_attention_layernorm),
                mlp_hc: None,
                channel_mixer,
                decode_pre_graph: None,
                decode_mlp_graph: None,
            });

            if log_progress && ((i + 1) % 8 == 0 || i + 1 == config.num_hidden_layers) {
                eprintln!(
                    "[velta] Qwen3-MoE loaded layer {}/{} (resident={}, offloaded={}, elapsed={:.1}s)",
                    i + 1,
                    config.num_hidden_layers,
                    acct.hbm_resident_experts,
                    acct.offloaded_experts,
                    t_start.elapsed().as_secs_f64()
                );
            }
        }

        let norm = load_rms_norm(
            &mut loader,
            &format!("{prefix}norm.weight"),
            backend,
            config.rms_norm_eps,
            config.rms_norm_add_one,
        )?;
        loader.release_scratch();
        if let Some(c) = cache {
            c.finish()?;
        }

        let tracker = MoeOffloadTracker {
            telemetry: acct.telemetry,
            total_experts: acct.total_experts,
            hbm_resident_experts: acct.hbm_resident_experts,
            offloaded_experts: acct.offloaded_experts,
            hbm_budget_bytes: opts.max_hbm_bytes,
            pinned_ram_bytes: acct.pinned_ram_bytes,
            sync_offload: opts.sync_offload,
        };
        let unified = UnifiedModel::assemble(
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            None,
            Some(tracker),
            backend,
            max_seq_len,
            opts,
        )?;
        Ok(Self(unified))
    }
}
