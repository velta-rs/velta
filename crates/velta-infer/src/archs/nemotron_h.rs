use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;

use crate::archs::config::{LayerKind, ModelConfig, PreQuantFormat};
use crate::archs::unified::{
    detect_model_prefix, estimate_non_expert_hbm_bytes, load_dense_mlp, load_embed_and_lm_head,
    load_gqa_attention, load_linear, load_rms_norm, load_sparse_moe, open_quant_cache_checked,
    open_safetensors_checked, MoeLoadAccounting, MoeOffloadTracker, UnifiedLayer, UnifiedModel,
};
use crate::archs::LoadOptions;
use crate::core::backend::{LinearWeight, OpBackend};
use crate::core::offload::OffloadTelemetry;
use crate::core::tensor::DType;
use crate::error::{InferError, InferResult};
use crate::primitives::{ChannelMixer, Mamba2Mixer, TokenMixer};
use crate::weights::{
    try_load_prequant_linear, upload_linear_weight, upload_transposed_2d_streaming,
    QuantCacheSession, QuantConfig, SafetensorsLoader,
};

/// Hybrid `NemotronHForCausalLM` adapter assembled onto [`UnifiedModel`]:
/// maps `hybrid_override_pattern` (`M` -> `Mamba2`, `*` -> `Gqa`, `E` -> `SparseMoe`, `-` -> `Dense`)
/// directly into [`UnifiedLayer`]s with zero changes to the generic execution core.
pub struct NemotronHModel(pub UnifiedModel);

impl Deref for NemotronHModel {
    type Target = UnifiedModel;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for NemotronHModel {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl NemotronHModel {
    pub fn load(
        model_dir: &Path,
        config: ModelConfig,
        backend: &dyn OpBackend,
        quant_cfg: &QuantConfig,
        max_seq_len: usize,
        opts: &LoadOptions,
    ) -> InferResult<Self> {
        let mut loader = open_safetensors_checked(model_dir, opts)?;
        let mut cache = open_quant_cache_checked(model_dir, quant_cfg, opts)?;
        let pre_quant = config.pre_quant.as_ref();
        let dt = backend.compute_dtype();

        let (prefix, norm_key, embed_tokens, lm_head) = if loader.contains("backbone.embeddings.weight") {
            let emb_host = loader.read_tensor_owned("backbone.embeddings.weight")?.into_dtype(dt)?;
            let emb_dev = backend.upload_weight(&emb_host)?;
            let lm = if let Some(pq) = try_load_prequant_linear(&mut loader, "lm_head", pre_quant, backend)? {
                drop(emb_host);
                pq
            } else if loader.contains("lm_head.weight") {
                drop(emb_host);
                let w = loader.read_tensor_owned("lm_head.weight")?;
                upload_linear_weight("lm_head.weight", &w, None, backend, quant_cfg, cache.as_mut())?
            } else if config.tie_word_embeddings {
                let w_dev = upload_transposed_2d_streaming(backend, &emb_host, dt)?;
                drop(emb_host);
                LinearWeight::dense(w_dev, config.hidden_size, config.vocab_size, None)
            } else {
                return Err(InferError::Weight("lm_head.weight not found and tie_word_embeddings=false".into()));
            };
            ("backbone.", "backbone.norm_f.weight".to_string(), emb_dev, lm)
        } else {
            let p = detect_model_prefix(&loader)?;
            let (emb, lm) = load_embed_and_lm_head(&mut loader, p, &config, backend, quant_cfg, pre_quant, cache.as_mut())?;
            let nk = if loader.contains(&format!("{p}norm_f.weight")) {
                format!("{p}norm_f.weight")
            } else {
                format!("{p}norm.weight")
            };
            (p, nk, emb, lm)
        };

        let dt_bytes = dt.elem_size_bytes().unwrap_or(2);
        let eff_max_seq = max_seq_len.min(config.max_position_embeddings).max(64);
        let num_moe = (0..config.num_hidden_layers)
            .filter(|&i| matches!(config.layer_types.get(i), Some(LayerKind::MoeOnly)))
            .count().max(1);
        let expert_budget = match opts.max_hbm_bytes {
            Some(limit) => {
                let non_exp = estimate_non_expert_hbm_bytes(
                    &loader, &config, prefix, dt_bytes, pre_quant,
                    backend.supports_native_fp8_block(), backend.supports_native_mxfp4(),
                );
                let attn_layers = config.layer_types.iter().filter(|&&k| k == LayerKind::FullAttention).count();
                let kv_res = attn_layers * 2 * config.num_key_value_heads * eff_max_seq * config.head_dim * dt_bytes;
                let ws_res = if limit >= 2 * 1024 * 1024 * 1024 { 1024 * 1024 * 1024 } else { 0 };
                limit.saturating_sub(non_exp.saturating_add(kv_res).saturating_add(ws_res))
            }
            None => usize::MAX,
        };

        let mut acct = MoeLoadAccounting {
            total_experts: 0, hbm_resident_experts: 0, offloaded_experts: 0,
            used_expert_hbm_bytes: 0, pinned_ram_bytes: 0, telemetry: Arc::new(OffloadTelemetry::new()),
        };
        let mut moe_seen = 0usize;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);

        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}layers.{i}.");
            let nk = if loader.contains(&format!("{lp}norm.weight")) { format!("{lp}norm.weight") } else { format!("{lp}input_layernorm.weight") };
            let input_layernorm = load_rms_norm(&mut loader, &nk, backend, config.rms_norm_eps, config.rms_norm_add_one)?;
            let kind = config.layer_types.get(i).copied().unwrap_or(LayerKind::FullAttention);

            let (token_mixer, channel_mixer) = match kind {
                LayerKind::Mamba2 => {
                    let mb = pick_base(&loader, &format!("{lp}mixer"), &format!("{lp}mamba"), "in_proj");
                    let m2 = load_mamba2_mixer(&mut loader, &mb, &config, backend, quant_cfg, pre_quant, cache.as_mut())?;
                    (TokenMixer::Mamba2(Box::new(m2)), ChannelMixer::None)
                }
                LayerKind::FullAttention => {
                    let ab = pick_base(&loader, &format!("{lp}mixer"), &format!("{lp}self_attn"), "q_proj");
                    let attn = load_gqa_attention(&mut loader, &ab, &config, backend, quant_cfg, pre_quant, cache.as_mut())?;
                    (TokenMixer::Gqa(Box::new(attn)), ChannelMixer::None)
                }
                LayerKind::MoeOnly => {
                    moe_seen += 1;
                    let cum_budget = if opts.max_hbm_bytes.is_some() {
                        ((expert_budget as u128) * (moe_seen as u128) / (num_moe as u128)) as usize
                    } else {
                        usize::MAX
                    };
                    let eb = pick_base(&loader, &format!("{lp}mixer"), &format!("{lp}mlp"), "gate");
                    let moe = load_sparse_moe(
                        &mut loader, &eb, &config, backend, quant_cfg, pre_quant,
                        cache.as_mut(), cum_budget, opts.sync_offload, &mut acct,
                    )?;
                    (TokenMixer::None, ChannelMixer::SparseMoe(Box::new(moe)))
                }
                LayerKind::MlpOnly => {
                    let fb = pick_base(&loader, &format!("{lp}mixer"), &format!("{lp}mlp"), "up_proj");
                    let mixer = load_dense_mlp(&mut loader, &fb, backend, quant_cfg, pre_quant, cache.as_mut())?;
                    (TokenMixer::None, mixer)
                }
                other => return Err(InferError::Config(format!("NemotronH layer {i} unsupported LayerKind {other:?}"))),
            };

            layers.push(UnifiedLayer {
                input_layernorm: Some(input_layernorm), attn_hc: None, qwen4_ple: None,
                token_mixer, external_lookup: None, post_attention_layernorm: None,
                mlp_hc: None, channel_mixer, decode_pre_graph: None, decode_mlp_graph: None,
            });
        }

        let final_nk = if loader.contains(&norm_key) { norm_key } else { format!("{prefix}norm.weight") };
        let norm = load_rms_norm(&mut loader, &final_nk, backend, config.rms_norm_eps, config.rms_norm_add_one)?;
        loader.release_scratch();
        if let Some(c) = cache {
            c.finish()?;
        }

        let tracker = (acct.total_experts > 0).then_some(MoeOffloadTracker {
            telemetry: acct.telemetry, total_experts: acct.total_experts,
            hbm_resident_experts: acct.hbm_resident_experts, offloaded_experts: acct.offloaded_experts,
            hbm_budget_bytes: opts.max_hbm_bytes, pinned_ram_bytes: acct.pinned_ram_bytes, sync_offload: opts.sync_offload,
        });
        let unified = UnifiedModel::assemble(
            config, embed_tokens, layers, norm, lm_head, None, tracker, backend, max_seq_len, opts,
        )?;
        Ok(Self(unified))
    }
}

fn pick_base(loader: &SafetensorsLoader, primary: &str, fallback: &str, probe: &str) -> String {
    if loader.contains(&format!("{primary}.{probe}.weight"))
        || loader.contains(&format!("{primary}.{probe}.qweight"))
        || loader.contains(&format!("{primary}.{probe}.weight_packed"))
        || loader.contains(&format!("{primary}.{probe}.blocks"))
    {
        primary.to_string()
    } else {
        fallback.to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn load_mamba2_mixer(
    loader: &mut SafetensorsLoader, base: &str, config: &ModelConfig, backend: &dyn OpBackend,
    quant_cfg: &QuantConfig, pre_quant: Option<&PreQuantFormat>, mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<Mamba2Mixer> {
    let dt = backend.compute_dtype();
    let in_proj = load_linear(loader, &format!("{base}.in_proj"), backend, quant_cfg, pre_quant, cache.as_deref_mut())?;
    let mut conv_w = loader.read_tensor_owned(&format!("{base}.conv1d.weight"))?.into_dtype(dt)?;
    if conv_w.shape.len() == 3 && conv_w.shape[1] == 1 {
        conv_w.shape = vec![conv_w.shape[0], conv_w.shape[2]];
    }
    let conv1d_weight = backend.upload_weight(&conv_w.transpose_2d()?)?;
    let conv1d_bias = loader.contains(&format!("{base}.conv1d.bias"))
        .then(|| -> InferResult<_> {
            backend.upload_weight(&loader.read_tensor_owned(&format!("{base}.conv1d.bias"))?.into_dtype(dt)?)
        })
        .transpose()?;

    let a_key = if loader.contains(&format!("{base}.A_log")) { format!("{base}.A_log") } else { format!("{base}.a_log") };
    let d_key = if loader.contains(&format!("{base}.D")) { format!("{base}.D") } else { format!("{base}.d_skip") };
    let a_host = loader.read_tensor_owned(&a_key)?.into_dtype(DType::F32)?;
    let d_host = loader.read_tensor_owned(&d_key)?.into_dtype(DType::F32)?;
    let (neg_exp_a_log_host, d_skip_host) = Mamba2Mixer::build_host_params(&a_host.to_f32_vec()?, &d_host.to_f32_vec()?);
    let a_log = backend.upload_weight(&a_host)?;
    let d_skip = backend.upload_weight(&d_host)?;
    let dt_bias = backend.upload_weight(&loader.read_tensor_owned(&format!("{base}.dt_bias"))?.into_dtype(DType::F32)?)?;
    let norm = load_rms_norm(loader, &format!("{base}.norm.weight"), backend, config.rms_norm_eps, false)?;
    let out_proj = load_linear(loader, &format!("{base}.out_proj"), backend, quant_cfg, pre_quant, cache)?;

    Ok(Mamba2Mixer {
        in_proj, conv1d_weight, conv1d_bias, a_log, d_skip, neg_exp_a_log_host, d_skip_host, dt_bias, norm, out_proj,
        num_heads: config.mamba_num_heads.max(1), head_dim: config.mamba_head_dim.max(1),
        d_state: config.ssm_state_size.max(1), n_groups: config.n_groups.max(1), d_conv: config.conv_kernel.max(2),
    })
}
