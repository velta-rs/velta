use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::archs::config::{LayerKind, ModelConfig, PreQuantFormat};
use crate::archs::unified::{
    detect_model_prefix, estimate_non_expert_hbm_bytes, load_embed_and_lm_head,
    load_gated_delta_net, load_gqa_attention, load_hyper_connection, load_linear, load_rms_norm,
    load_sparse_moe, load_swiglu_mlp, open_quant_cache_checked, open_safetensors_checked,
    MoeLoadAccounting, MoeOffloadTracker, UnifiedLayer, UnifiedModel,
};
use crate::archs::LoadOptions;
use crate::core::backend::OpBackend;
use crate::core::offload::{align_up_256, OffloadTelemetry};
use crate::core::tensor::DType;
use crate::error::InferResult;
use crate::primitives::{
    ChannelMixer, ExternalLookup, MtpDraftHead, QsaSparseAttention, Qwen4MtpDraftHead,
    Qwen4PleConfig, Qwen4PleLayer, Qwen4QsaIndexer, TokenMixer,
};
use crate::vision::VisionEncoder;
use crate::weights::{QuantCacheSession, QuantConfig, SafetensorsLoader};

/// Real `Qwen4-35B-A3B` multimodal model assembled onto [`UnifiedModel`] + optional [`VisionEncoder`]:
/// 4-stream `HyperConnection`, Layer-2 128-shard FP8 `Qwen4PleLayer` (HBM / PinnedHost / DiskMapped),
/// 3:1 `GatedDeltaNet` (`sigmoid` gate) + `QsaSparseAttention` (`Qwen4QsaIndexer`), `SparseMoe`
/// (256 routed + shared expert), `hyper_connection_mixer`, and optional 4-stream MoE `MTP`.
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
        let use_hc = config.hc_count > 1
            && loader.contains(&format!("{prefix}layers.0.attn_hyper_connection.hc_norm.weight"));

        let dt_bytes = backend.compute_dtype().elem_size_bytes().unwrap_or(2);
        let eff_max_seq = max_seq_len.min(config.max_position_embeddings).max(64);
        let will_load_mtp = use_hc
            && opts.enable_mtp
            && has_key(&loader, "mtp.fc_embedding")
            && has_key(&loader, "mtp.fc_hidden");
        let mtp_has_moe = will_load_mtp
            && config.num_experts > 0
            && has_key(&loader, "mtp.layers.0.mlp.gate");
        let backbone_moe = (0..config.num_hidden_layers)
            .filter(|&i| config.is_moe_layer(i))
            .count();
        let num_moe = (backbone_moe + usize::from(mtp_has_moe)).max(1);
        let kv_layers = (0..config.num_hidden_layers)
            .filter(|&i| {
                matches!(
                    config
                        .layer_types
                        .get(i)
                        .copied()
                        .unwrap_or(LayerKind::FullAttention),
                    LayerKind::FullAttention | LayerKind::QsaSparseAttention
                )
            })
            .count()
            + usize::from(will_load_mtp);
        let kv_res =
            kv_layers * 2 * config.num_key_value_heads * eff_max_seq * config.head_dim * dt_bytes;
        let backbone_non_exp = estimate_non_expert_hbm_bytes(
            &loader,
            &config,
            prefix,
            dt_bytes,
            pre_quant,
            backend.supports_native_fp8_block(),
            backend.supports_native_mxfp4(),
        );
        let (mtp_non_exp, routed_experts_est) = estimate_mtp_and_expert_hbm_bytes(
            &loader,
            dt_bytes,
            pre_quant,
            backend.supports_native_fp8_block(),
            backend.supports_native_mxfp4(),
            will_load_mtp,
        );
        let non_exp = backbone_non_exp.saturating_add(mtp_non_exp);
        let ws_res_for = |cap: usize| {
            if cap >= 2 * 1024 * 1024 * 1024 {
                1024 * 1024 * 1024
            } else {
                0
            }
        };
        let mut expert_budget = match opts.max_hbm_bytes {
            Some(limit) => {
                let ws_res = ws_res_for(limit);
                limit.saturating_sub(non_exp.saturating_add(kv_res).saturating_add(ws_res))
            }
            None => usize::MAX,
        };
        let is_cpu_mock = backend.device_name().starts_with("CpuMockBackend");
        let auto_device_ple_cap: Option<usize> = if opts.max_hbm_bytes.is_none() && !is_cpu_mock {
            backend.mem_info().ok().and_then(|(free, total)| {
                if total == 0 {
                    None
                } else {
                    let ws_res = ws_res_for(free);
                    let reserve = non_exp
                        .saturating_add(routed_experts_est)
                        .saturating_add(kv_res)
                        .saturating_add(ws_res);
                    Some(free.saturating_sub(reserve))
                }
            })
        } else {
            None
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
            let (eps, add_one) = (config.rms_norm_eps, config.rms_norm_add_one);
            let (input_layernorm, attn_hc, post_norm, mlp_hc) = if use_hc {
                let ahc = load_hyper_connection(&mut loader, &format!("{lp}attn_hyper_connection"), &config, true, backend, quant_cfg, pre_quant, cache.as_mut())?;
                let mhc = load_hyper_connection(&mut loader, &format!("{lp}mlp_hyper_connection"), &config, true, backend, quant_cfg, pre_quant, cache.as_mut())?;
                (None, Some(ahc), None, Some(mhc))
            } else {
                let iln = load_rms_norm(&mut loader, &format!("{lp}input_layernorm.weight"), backend, eps, add_one)?;
                let pln = load_rms_norm(&mut loader, &format!("{lp}post_attention_layernorm.weight"), backend, eps, add_one)?;
                (Some(iln), None, Some(pln), None)
            };

            let kind = config.layer_types.get(i).copied().unwrap_or(LayerKind::FullAttention);
            let token_mixer = match kind {
                LayerKind::LinearAttention => TokenMixer::GatedDeltaNet(Box::new(load_gated_delta_net(
                    &mut loader, &format!("{lp}linear_attn"), &config, backend, quant_cfg, pre_quant, cache.as_mut(),
                )?)),
                LayerKind::QsaSparseAttention => TokenMixer::Qsa(Box::new(load_qsa_attention(
                    &mut loader, &format!("{lp}self_attn"), &config, backend, quant_cfg, pre_quant, cache.as_mut(),
                )?)),
                _ => TokenMixer::Gqa(Box::new(load_gqa_attention(
                    &mut loader, &format!("{lp}self_attn"), &config, backend, quant_cfg, pre_quant, cache.as_mut(),
                )?)),
            };

            let ple_pos = config.ple_layer_ids.iter().position(|&id| id == i + 1);
            let (qwen4_ple, external_lookup) = if use_hc {
                if let Some(ple_idx) = ple_pos {
                    let ple_cfg = Qwen4PleConfig {
                        vocab_size: config.vocab_size, hidden_size: config.hidden_size,
                        hc_count: config.hc_count, ple_embed_dim: config.ple_embed_dim,
                        ngram_size: config.ple_ngram_n.max(2), heads_per_ngram: config.heads_per_ngram,
                        ngram_vocab_size_base: config.ngram_vocab_size_base,
                        make_ngram_vocab_size_divisible_by: config.make_ngram_vocab_size_divisible_by,
                        ple_conv_kernel_size: config.ple_conv_kernel_size, seed: config.ple_seed,
                        ple_layer_index: ple_idx, eos_token_id: config.ple_eos_token_id,
                        rms_norm_eps: config.rms_norm_eps,
                    };
                    let rem_for_ple = if opts.max_hbm_bytes.is_some() {
                        Some(expert_budget.saturating_sub(acct.used_expert_hbm_bytes))
                    } else {
                        auto_device_ple_cap
                    };
                    let ple = Qwen4PleLayer::load_from_loader(
                        &mut loader, &format!("{lp}ple"), &ple_cfg, backend, quant_cfg, pre_quant,
                        cache.as_mut(), opts.ple_mode, rem_for_ple, opts.decryptor.is_some(),
                    )?;
                    let ple_hbm = ple.storage.hbm_bytes();
                    if opts.max_hbm_bytes.is_some() && ple_hbm > 0 {
                        expert_budget = expert_budget.saturating_sub(ple_hbm);
                    }
                    eprintln!("[velta] Qwen4 PLE layer {} loaded (mode={}, rows={})", i + 1, ple.storage.placement_label(), ple.storage.num_rows());
                    (Some(ple), None)
                } else {
                    (None, None)
                }
            } else if config.ple_enabled && i == config.ple_layer_index {
                let ple_budget = opts.max_hbm_bytes.map_or(usize::MAX, |_| expert_budget.saturating_sub(acct.used_expert_hbm_bytes));
                (None, try_load_legacy_ple(&mut loader, &lp, prefix, &config, backend, quant_cfg, pre_quant, cache.as_mut(), ple_budget)?)
            } else {
                (None, None)
            };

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
                input_layernorm, attn_hc, qwen4_ple, token_mixer, external_lookup,
                post_attention_layernorm: post_norm, mlp_hc, channel_mixer,
                decode_pre_graph: None, decode_mlp_graph: None,
            });
            if log_progress && ((i + 1) % 8 == 0 || i + 1 == config.num_hidden_layers) {
                eprintln!(
                    "[velta] Qwen4-MoE layer {}/{} (resident={}, offloaded={}, {:.1}s)",
                    i + 1, config.num_hidden_layers, acct.hbm_resident_experts, acct.offloaded_experts, t_start.elapsed().as_secs_f64()
                );
            }
        }

        let vision = VisionEncoder::try_load(&mut loader, &config, backend, quant_cfg, pre_quant, cache.as_mut())?;
        let inner = if use_hc {
            let final_hc = load_hyper_connection(&mut loader, &format!("{prefix}hyper_connection_mixer"), &config, false, backend, quant_cfg, pre_quant, cache.as_mut())?;
            let mtp_cum_budget = if opts.max_hbm_bytes.is_some() {
                expert_budget
            } else {
                usize::MAX
            };
            let q4_mtp = if opts.enable_mtp {
                try_load_qwen4_mtp(&mut loader, &config, backend, quant_cfg, pre_quant, cache.as_mut(), mtp_cum_budget, opts.sync_offload, &mut acct)?
            } else {
                None
            };
            loader.release_scratch();
            if let Some(c) = cache { c.finish()?; }
            let tracker = make_tracker(&acct, opts);
            UnifiedModel::assemble_with_hc(config, embed_tokens, layers, final_hc, lm_head, q4_mtp, tracker, backend, max_seq_len, opts)?
        } else {
            let norm = load_rms_norm(&mut loader, &format!("{prefix}norm.weight"), backend, config.rms_norm_eps, config.rms_norm_add_one)?;
            let draft_head = try_load_legacy_mtp(&mut loader, prefix, &config, backend, quant_cfg, pre_quant, cache.as_mut())?;
            loader.release_scratch();
            if let Some(c) = cache { c.finish()?; }
            let tracker = make_tracker(&acct, opts);
            UnifiedModel::assemble(config, embed_tokens, layers, norm, lm_head, draft_head, tracker, backend, max_seq_len, opts)?
        };
        Ok(Self { inner, vision })
    }
}

fn make_tracker(acct: &MoeLoadAccounting, opts: &LoadOptions) -> Option<MoeOffloadTracker> {
    (acct.total_experts > 0).then_some(MoeOffloadTracker {
        telemetry: Arc::clone(&acct.telemetry), total_experts: acct.total_experts,
        hbm_resident_experts: acct.hbm_resident_experts, offloaded_experts: acct.offloaded_experts,
        hbm_budget_bytes: opts.max_hbm_bytes, pinned_ram_bytes: acct.pinned_ram_bytes, sync_offload: opts.sync_offload,
    })
}

fn has_key(loader: &SafetensorsLoader, base: &str) -> bool {
    loader.contains(&format!("{base}.weight"))
        || loader.contains(&format!("{base}.qweight"))
        || loader.contains(&format!("{base}.weight_packed"))
        || loader.contains(&format!("{base}.blocks"))
}

#[allow(clippy::too_many_arguments)]
fn load_qsa_attention(
    loader: &mut SafetensorsLoader, attn_base: &str, config: &ModelConfig, backend: &dyn OpBackend,
    quant_cfg: &QuantConfig, pre_quant: Option<&PreQuantFormat>, mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<QsaSparseAttention> {
    let attn = load_gqa_attention(loader, attn_base, config, backend, quant_cfg, pre_quant, cache.as_deref_mut())?;
    let q4_idx_base = format!("{attn_base}.indexer.index_qk_proj");
    let qwen4_indexer = if has_key(loader, &q4_idx_base) {
        let index_qk_proj = load_linear(loader, &q4_idx_base, backend, quant_cfg, pre_quant, cache.as_deref_mut())?;
        let q_layernorm = load_rms_norm(loader, &format!("{attn_base}.indexer.q_layernorm.weight"), backend, config.rms_norm_eps, true)?;
        let k_layernorm = load_rms_norm(loader, &format!("{attn_base}.indexer.k_layernorm.weight"), backend, config.rms_norm_eps, true)?;
        Some(Qwen4QsaIndexer {
            index_qk_proj, q_layernorm, k_layernorm,
            n_heads: config.indexer_n_heads.max(1), kv_heads: config.indexer_kv_heads.max(1),
            head_dim: config.indexer_head_dim.max(1),
            compress_ratio: config.indexer_compress_ratio.max(1), budget: config.indexer_budget.max(4),
        })
    } else {
        None
    };
    let indexer_proj = if qwen4_indexer.is_none() {
        [format!("{attn_base}.indexer_proj"), format!("{attn_base}.qsa_indexer")]
            .into_iter().find(|b| has_key(loader, b))
            .map(|b| load_linear(loader, &b, backend, quant_cfg, pre_quant, cache)).transpose()?
    } else {
        None
    };
    Ok(QsaSparseAttention {
        attn, indexer_proj, qwen4_indexer,
        micro_block_size: config.qsa_micro_block_size.max(config.indexer_compress_ratio).max(4),
        max_selected_blocks: if config.qsa_max_selected_blocks > 0 { config.qsa_max_selected_blocks } else { 16 },
        local_window_blocks: 2,
    })
}

fn estimate_mtp_and_expert_hbm_bytes(
    loader: &SafetensorsLoader,
    compute_dtype_bytes: usize,
    pre_quant: Option<&PreQuantFormat>,
    native_fp8: bool,
    native_mxfp4: bool,
    include_mtp: bool,
) -> (usize, usize) {
    let is_sym_gptq = matches!(pre_quant, Some(PreQuantFormat::Gptq { sym: true, .. }));
    let is_mxfp4 = matches!(pre_quant, Some(PreQuantFormat::Mxfp4 { .. }));
    let mut mtp_non_exp = 0usize;
    let mut routed_experts = 0usize;
    for name in loader.tensor_names() {
        if name.ends_with(".weight_shape") || name.ends_with(".g_idx") {
            continue;
        }
        let is_mtp = name.starts_with("mtp.");
        if is_mtp && !include_mtp {
            continue;
        }
        let is_expert = name.contains(".mlp.experts.") || name.contains(".mixer.experts.");
        if !is_mtp && !is_expert {
            continue;
        }
        let Some(info) = loader.tensor_info(name) else {
            continue;
        };
        let bytes = if name.ends_with(".scales") && is_mxfp4 && !native_mxfp4 {
            0
        } else if name.ends_with(".blocks") {
            if native_mxfp4 {
                align_up_256(info.byte_len)
            } else {
                let elems = if info.dtype == DType::F4E2M1 {
                    info.shape.iter().product()
                } else {
                    info.byte_len.saturating_mul(2)
                };
                align_up_256(elems.saturating_mul(compute_dtype_bytes))
            }
        } else if name.ends_with(".qweight") || name.ends_with(".weight_packed") {
            if is_mxfp4 && !native_mxfp4 {
                align_up_256(
                    info.byte_len
                        .saturating_mul(2)
                        .saturating_mul(compute_dtype_bytes),
                )
            } else {
                align_up_256(info.byte_len)
            }
        } else if name.ends_with(".weight_scale_inv") {
            if native_fp8 {
                align_up_256(info.shape.iter().product::<usize>().saturating_mul(4))
            } else {
                0
            }
        } else if info.dtype == DType::F8E4M3FN && native_fp8 {
            align_up_256(info.byte_len)
        } else if name.ends_with(".qzeros") {
            if is_sym_gptq {
                0
            } else {
                align_up_256(
                    info.shape
                        .iter()
                        .product::<usize>()
                        .saturating_mul(8)
                        .saturating_mul(compute_dtype_bytes),
                )
            }
        } else {
            align_up_256(
                info.shape
                    .iter()
                    .product::<usize>()
                    .saturating_mul(compute_dtype_bytes),
            )
        };
        if is_expert {
            routed_experts = routed_experts.saturating_add(bytes);
        } else {
            mtp_non_exp = mtp_non_exp.saturating_add(bytes);
        }
    }
    (mtp_non_exp, routed_experts)
}

#[allow(clippy::too_many_arguments)]
fn try_load_qwen4_mtp(
    loader: &mut SafetensorsLoader, config: &ModelConfig, backend: &dyn OpBackend,
    quant_cfg: &QuantConfig, pre_quant: Option<&PreQuantFormat>, mut cache: Option<&mut QuantCacheSession>,
    mtp_cum_budget: usize, sync_offload: bool, acct: &mut MoeLoadAccounting,
) -> InferResult<Option<Qwen4MtpDraftHead>> {
    if !has_key(loader, "mtp.fc_embedding") || !has_key(loader, "mtp.fc_hidden") {
        return Ok(None);
    }
    let eps = config.rms_norm_eps;
    let pre_fc_norm_embedding = load_rms_norm(loader, "mtp.pre_fc_norm_embedding.weight", backend, eps, true)?;
    let pre_fc_norm_hidden = load_rms_norm(loader, "mtp.pre_fc_norm_hidden.weight", backend, eps, true)?;
    let fc_embedding = load_linear(loader, "mtp.fc_embedding", backend, quant_cfg, pre_quant, cache.as_deref_mut())?;
    let fc_hidden = load_linear(loader, "mtp.fc_hidden", backend, quant_cfg, pre_quant, cache.as_deref_mut())?;
    let attn_hc = load_hyper_connection(loader, "mtp.layers.0.attn_hyper_connection", config, true, backend, quant_cfg, pre_quant, cache.as_deref_mut())?;
    let attn = load_qsa_attention(loader, "mtp.layers.0.self_attn", config, backend, quant_cfg, pre_quant, cache.as_deref_mut())?;
    let mlp_hc = load_hyper_connection(loader, "mtp.layers.0.mlp_hyper_connection", config, true, backend, quant_cfg, pre_quant, cache.as_deref_mut())?;
    let mlp = if config.num_experts > 0 && has_key(loader, "mtp.layers.0.mlp.gate") {
        ChannelMixer::SparseMoe(Box::new(load_sparse_moe(
            loader, "mtp.layers.0.mlp", config, backend, quant_cfg, pre_quant, cache.as_deref_mut(), mtp_cum_budget, sync_offload, acct,
        )?))
    } else {
        ChannelMixer::Dense(Box::new(load_swiglu_mlp(loader, "mtp.layers.0.mlp", backend, quant_cfg, pre_quant, cache.as_deref_mut())?))
    };
    let hyper_connection_mixer = load_hyper_connection(loader, "mtp.hyper_connection_mixer", config, false, backend, quant_cfg, pre_quant, cache)?;
    Ok(Some(Qwen4MtpDraftHead {
        pre_fc_norm_embedding, pre_fc_norm_hidden, fc_embedding, fc_hidden,
        attn_hc, attn, mlp_hc, mlp, hyper_connection_mixer,
        hc_count: config.hc_count, hidden_size: config.hidden_size,
    }))
}

#[allow(clippy::too_many_arguments)]
fn try_load_legacy_ple(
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
    let Some((table_key, base)) = candidates.into_iter().find(|(k, _)| loader.contains(k)) else { return Ok(None); };
    let table = loader.read_tensor_owned(&table_key)?;
    let norm = loader.contains(&format!("{base}.norm.weight"))
        .then(|| load_rms_norm(loader, &format!("{base}.norm.weight"), backend, config.rms_norm_eps, config.rms_norm_add_one)).transpose()?;
    let gate_proj = has_key(loader, &format!("{base}.gate_proj"))
        .then(|| load_linear(loader, &format!("{base}.gate_proj"), backend, quant_cfg, pre_quant, cache.as_deref_mut())).transpose()?;
    let out_proj = has_key(loader, &format!("{base}.out_proj"))
        .then(|| load_linear(loader, &format!("{base}.out_proj"), backend, quant_cfg, pre_quant, cache)).transpose()?;
    Ok(Some(ExternalLookup::from_host(backend, &table, config.ple_ngram_n.clamp(1, 3), ple_hbm_budget, gate_proj, out_proj, norm)?))
}

#[allow(clippy::too_many_arguments)]
fn try_load_legacy_mtp(
    loader: &mut SafetensorsLoader, prefix: &str, config: &ModelConfig, backend: &dyn OpBackend,
    quant_cfg: &QuantConfig, pre_quant: Option<&PreQuantFormat>, mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<Option<MtpDraftHead>> {
    let mp = if has_key(loader, "mtp.fc") { "mtp.".to_string() }
        else if has_key(loader, &format!("{prefix}mtp.fc")) { format!("{prefix}mtp.") }
        else { return Ok(None); };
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
