use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::archs::config::{LayerKind, ModelConfig, PreQuantFormat};
use crate::archs::unified::{
    detect_model_prefix, estimate_non_expert_hbm_bytes, load_embed_and_lm_head,
    load_gated_delta_net, load_gqa_attention, load_linear, load_rms_norm, load_sparse_moe,
    load_swiglu_mlp, open_quant_cache_checked, open_safetensors_checked, MoeLoadAccounting,
    MoeOffloadTracker, UnifiedLayer, UnifiedModel,
};
use crate::archs::LoadOptions;
use crate::core::backend::OpBackend;
use crate::core::offload::OffloadTelemetry;
use crate::error::InferResult;
use crate::primitives::{
    ChannelMixer, ExternalLookup, MtpDraftHead, QsaSparseAttention, TokenMixer,
};
use crate::vision::VisionEncoder;
use crate::weights::{QuantCacheSession, QuantConfig, SafetensorsLoader};

/// Flagship `Qwen4-MoE` multimodal model assembled onto [`UnifiedModel`] + optional [`VisionEncoder`]:
/// 3:1 `GatedDeltaNet` + `QsaSparseAttention`, `SparseMoe` (routed + shared expert + offload),
/// Layer-`ple_layer_index` `ExternalLookup` (auto HBM vs PinnedHost), and optional `MtpDraftHead`.
pub struct Qwen4MoeModel {
    pub inner: UnifiedModel,
    pub vision: Option<VisionEncoder>,
}

impl Deref for Qwen4MoeModel {
    type Target = UnifiedModel;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for Qwen4MoeModel {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl Qwen4MoeModel {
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

        let dt_bytes = backend.compute_dtype().elem_size_bytes().unwrap_or(2);
        let eff_max_seq = max_seq_len.min(config.max_position_embeddings).max(64);
        let num_moe = (0..config.num_hidden_layers).filter(|&i| config.is_moe_layer(i)).count().max(1);
        let expert_budget = match opts.max_hbm_bytes {
            Some(limit) => {
                let non_exp = estimate_non_expert_hbm_bytes(
                    &loader, &config, prefix, dt_bytes, pre_quant,
                    backend.supports_native_fp8_block(), backend.supports_native_mxfp4(),
                );
                let kv_layers = (0..config.num_hidden_layers)
                    .filter(|&i| matches!(
                        config.layer_types.get(i).copied().unwrap_or(LayerKind::FullAttention),
                        LayerKind::FullAttention | LayerKind::QsaSparseAttention
                    ))
                    .count();
                let kv_res = kv_layers * 2 * config.num_key_value_heads * eff_max_seq * config.head_dim * dt_bytes;
                let ws_res = if limit >= 2 * 1024 * 1024 * 1024 { 1024 * 1024 * 1024 } else { 0 };
                limit.saturating_sub(non_exp.saturating_add(kv_res).saturating_add(ws_res))
            }
            None => usize::MAX,
        };

        let (embed_tokens, lm_head) = load_embed_and_lm_head(
            &mut loader, prefix, &config, backend, quant_cfg, pre_quant, cache.as_mut(),
        )?;
        let mut acct = MoeLoadAccounting {
            total_experts: 0, hbm_resident_experts: 0, offloaded_experts: 0,
            used_expert_hbm_bytes: 0, pinned_ram_bytes: 0, telemetry: Arc::new(OffloadTelemetry::new()),
        };
        let mut moe_seen = 0usize;
        let log_progress = config.num_hidden_layers >= 8 || config.num_experts >= 16;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}layers.{i}.");
            let eps = config.rms_norm_eps;
            let add_one = config.rms_norm_add_one;
            let input_layernorm = load_rms_norm(&mut loader, &format!("{lp}input_layernorm.weight"), backend, eps, add_one)?;
            let kind = config.layer_types.get(i).copied().unwrap_or(LayerKind::FullAttention);
            let token_mixer = match kind {
                LayerKind::LinearAttention => TokenMixer::GatedDeltaNet(Box::new(load_gated_delta_net(
                    &mut loader, &format!("{lp}linear_attn"), &config, backend, quant_cfg, pre_quant, cache.as_mut(),
                )?)),
                LayerKind::QsaSparseAttention => {
                    let attn = load_gqa_attention(&mut loader, &format!("{lp}self_attn"), &config, backend, quant_cfg, pre_quant, cache.as_mut())?;
                    let idx_base = [format!("{lp}self_attn.indexer_proj"), format!("{lp}self_attn.qsa_indexer")]
                        .into_iter().find(|b| has_key(&loader, b));
                    let indexer_proj = match idx_base {
                        Some(b) => Some(load_linear(&mut loader, &b, backend, quant_cfg, pre_quant, cache.as_mut())?),
                        None => None,
                    };
                    TokenMixer::Qsa(Box::new(QsaSparseAttention {
                        attn, indexer_proj,
                        micro_block_size: if config.qsa_micro_block_size > 0 { config.qsa_micro_block_size } else { 4 },
                        max_selected_blocks: if config.qsa_max_selected_blocks > 0 { config.qsa_max_selected_blocks } else { 16 },
                        local_window_blocks: 2,
                    }))
                }
                _ => TokenMixer::Gqa(Box::new(load_gqa_attention(
                    &mut loader, &format!("{lp}self_attn"), &config, backend, quant_cfg, pre_quant, cache.as_mut(),
                )?)),
            };

            let ple_budget = if opts.max_hbm_bytes.is_some() {
                expert_budget.saturating_sub(acct.used_expert_hbm_bytes)
            } else {
                usize::MAX
            };
            let external_lookup = if config.ple_enabled && i == config.ple_layer_index {
                try_load_ple(&mut loader, &lp, prefix, &config, backend, quant_cfg, pre_quant, cache.as_mut(), ple_budget)?
            } else {
                None
            };

            let post_norm = load_rms_norm(&mut loader, &format!("{lp}post_attention_layernorm.weight"), backend, eps, add_one)?;
            let channel_mixer = if config.is_moe_layer(i) {
                moe_seen += 1;
                let cum_budget = if opts.max_hbm_bytes.is_some() {
                    ((expert_budget as u128) * (moe_seen as u128) / (num_moe as u128)) as usize
                } else {
                    usize::MAX
                };
                ChannelMixer::SparseMoe(Box::new(load_sparse_moe(
                    &mut loader, &format!("{lp}mlp"), &config, backend, quant_cfg, pre_quant,
                    cache.as_mut(), cum_budget, opts.sync_offload, &mut acct,
                )?))
            } else {
                ChannelMixer::Dense(Box::new(load_swiglu_mlp(
                    &mut loader, &format!("{lp}mlp"), backend, quant_cfg, pre_quant, cache.as_mut(),
                )?))
            };

            layers.push(UnifiedLayer {
                input_layernorm, token_mixer, external_lookup,
                post_attention_layernorm: Some(post_norm), channel_mixer,
                decode_pre_graph: None, decode_mlp_graph: None,
            });
            if log_progress && ((i + 1) % 8 == 0 || i + 1 == config.num_hidden_layers) {
                eprintln!(
                    "[velta] Qwen4-MoE layer {}/{} (resident={}, offloaded={}, {:.1}s)",
                    i + 1, config.num_hidden_layers, acct.hbm_resident_experts, acct.offloaded_experts, t_start.elapsed().as_secs_f64()
                );
            }
        }

        let norm = load_rms_norm(&mut loader, &format!("{prefix}norm.weight"), backend, config.rms_norm_eps, config.rms_norm_add_one)?;
        let draft_head = try_load_mtp(&mut loader, prefix, &config, backend, quant_cfg, pre_quant, cache.as_mut())?;
        let vision = VisionEncoder::try_load(&mut loader, &config, backend, quant_cfg, pre_quant, cache.as_mut())?;
        loader.release_scratch();
        if let Some(c) = cache {
            c.finish()?;
        }

        let tracker = (acct.total_experts > 0).then_some(MoeOffloadTracker {
            telemetry: acct.telemetry, total_experts: acct.total_experts,
            hbm_resident_experts: acct.hbm_resident_experts, offloaded_experts: acct.offloaded_experts,
            hbm_budget_bytes: opts.max_hbm_bytes, pinned_ram_bytes: acct.pinned_ram_bytes, sync_offload: opts.sync_offload,
        });
        let inner = UnifiedModel::assemble(
            config, embed_tokens, layers, norm, lm_head, draft_head, tracker, backend, max_seq_len, opts,
        )?;
        Ok(Self { inner, vision })
    }
}

fn has_key(loader: &SafetensorsLoader, base: &str) -> bool {
    loader.contains(&format!("{base}.weight"))
        || loader.contains(&format!("{base}.qweight"))
        || loader.contains(&format!("{base}.weight_packed"))
        || loader.contains(&format!("{base}.blocks"))
}

#[allow(clippy::too_many_arguments)]
fn try_load_ple(
    loader: &mut SafetensorsLoader, lp: &str, prefix: &str, config: &ModelConfig,
    backend: &dyn OpBackend, quant_cfg: &QuantConfig, pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>, ple_hbm_budget: usize,
) -> InferResult<Option<ExternalLookup>> {
    let candidates = [
        (format!("{lp}ple.table.weight"), format!("{lp}ple")),
        (format!("{lp}ple.weight"), format!("{lp}ple")),
        (format!("{prefix}ple.table.weight"), format!("{prefix}ple")),
        (format!("{prefix}ple.weight"), format!("{prefix}ple")),
    ];
    let Some((table_key, base)) = candidates.into_iter().find(|(k, _)| loader.contains(k)) else {
        return Ok(None);
    };
    let table = loader.read_tensor_owned(&table_key)?;
    let norm = loader.contains(&format!("{base}.norm.weight"))
        .then(|| load_rms_norm(loader, &format!("{base}.norm.weight"), backend, config.rms_norm_eps, config.rms_norm_add_one))
        .transpose()?;
    let gate_proj = has_key(loader, &format!("{base}.gate_proj"))
        .then(|| load_linear(loader, &format!("{base}.gate_proj"), backend, quant_cfg, pre_quant, cache.as_deref_mut()))
        .transpose()?;
    let out_proj = has_key(loader, &format!("{base}.out_proj"))
        .then(|| load_linear(loader, &format!("{base}.out_proj"), backend, quant_cfg, pre_quant, cache))
        .transpose()?;
    Ok(Some(ExternalLookup::from_host(
        backend, &table, config.ple_ngram_n.clamp(1, 3), ple_hbm_budget, gate_proj, out_proj, norm,
    )?))
}

#[allow(clippy::too_many_arguments)]
fn try_load_mtp(
    loader: &mut SafetensorsLoader, prefix: &str, config: &ModelConfig,
    backend: &dyn OpBackend, quant_cfg: &QuantConfig, pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<Option<MtpDraftHead>> {
    let mp = if has_key(loader, "mtp.fc") {
        "mtp.".to_string()
    } else if has_key(loader, &format!("{prefix}mtp.fc")) {
        format!("{prefix}mtp.")
    } else {
        return Ok(None);
    };
    let (eps, add_one) = (config.rms_norm_eps, config.rms_norm_add_one);
    Ok(Some(MtpDraftHead {
        pre_fc_norm_embedding: load_rms_norm(loader, &format!("{mp}pre_fc_norm_embedding.weight"), backend, eps, add_one)?,
        pre_fc_norm_hidden: load_rms_norm(loader, &format!("{mp}pre_fc_norm_hidden.weight"), backend, eps, add_one)?,
        eh_proj: load_linear(loader, &format!("{mp}fc"), backend, quant_cfg, pre_quant, cache.as_deref_mut())?,
        layer_norm1: load_rms_norm(loader, &format!("{mp}layers.0.input_layernorm.weight"), backend, eps, add_one)?,
        attn: load_gqa_attention(loader, &format!("{mp}layers.0.self_attn"), config, backend, quant_cfg, pre_quant, cache.as_deref_mut())?,
        layer_norm2: load_rms_norm(loader, &format!("{mp}layers.0.post_attention_layernorm.weight"), backend, eps, add_one)?,
        mlp: load_swiglu_mlp(loader, &format!("{mp}layers.0.mlp"), backend, quant_cfg, pre_quant, cache)?,
        final_norm: load_rms_norm(loader, &format!("{mp}norm.weight"), backend, eps, add_one)?,
    }))
}
