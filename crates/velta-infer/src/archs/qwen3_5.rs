use std::ops::{Deref, DerefMut};
use std::path::Path;

use crate::archs::config::{LayerKind, ModelConfig};
use crate::archs::unified::{
    detect_model_prefix, load_embed_and_lm_head, load_gated_delta_net, load_gqa_attention,
    load_rms_norm, load_swiglu_mlp, open_quant_cache_checked, open_safetensors_checked,
    UnifiedLayer, UnifiedModel,
};
use crate::archs::LoadOptions;
use crate::core::backend::OpBackend;
use crate::error::{InferError, InferResult};
use crate::primitives::{ChannelMixer, TokenMixer};
use crate::vision::VisionEncoder;
use crate::weights::QuantConfig;

/// Hybrid Qwen3.5 model combining `GatedDeltaNet` linear-attention layers, `GqaAttention`
/// full-attention layers, and optional multimodal [`VisionEncoder`], assembled onto [`UnifiedModel`].
pub struct Qwen35Model {
    pub inner: UnifiedModel,
    pub vision: Option<VisionEncoder>,
}

impl Deref for Qwen35Model {
    type Target = UnifiedModel;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for Qwen35Model {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl Qwen35Model {
    pub fn load(
        model_dir: &Path,
        config: ModelConfig,
        backend: &dyn OpBackend,
        quant_cfg: &QuantConfig,
        max_seq_len: usize,
        opts: &LoadOptions,
    ) -> InferResult<Self> {
        let mut loader = open_safetensors_checked(model_dir, opts)?;
        let prefix = detect_model_prefix(&loader)?;
        let mut cache = open_quant_cache_checked(model_dir, quant_cfg, opts)?;
        let pre_quant = config.pre_quant.as_ref();

        if let Some(pq) = pre_quant {
            eprintln!(
                "[velta] detected pre-quantized checkpoint: {} (group_size={}) — zero-requantization direct load",
                pq.label(),
                pq.group_size()
            );
        }

        let (embed_tokens, lm_head) = load_embed_and_lm_head(
            &mut loader,
            prefix,
            &config,
            backend,
            quant_cfg,
            pre_quant,
            cache.as_mut(),
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}layers.{i}.");
            let kind = config
                .layer_types
                .get(i)
                .copied()
                .unwrap_or(LayerKind::FullAttention);

            let input_layernorm = load_rms_norm(
                &mut loader,
                &format!("{lp}input_layernorm.weight"),
                backend,
                config.rms_norm_eps,
                config.rms_norm_add_one,
            )?;

            let token_mixer = match kind {
                LayerKind::FullAttention => TokenMixer::Gqa(Box::new(load_gqa_attention(
                    &mut loader,
                    &format!("{lp}self_attn"),
                    &config,
                    backend,
                    quant_cfg,
                    pre_quant,
                    cache.as_mut(),
                )?)),
                LayerKind::LinearAttention => {
                    TokenMixer::GatedDeltaNet(Box::new(load_gated_delta_net(
                        &mut loader,
                        &format!("{lp}linear_attn"),
                        &config,
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_mut(),
                    )?))
                }
                other => {
                    return Err(InferError::Config(format!(
                        "Qwen35Model layer {i} does not support LayerKind::{other:?}"
                    )));
                }
            };

            let post_attention_layernorm = load_rms_norm(
                &mut loader,
                &format!("{lp}post_attention_layernorm.weight"),
                backend,
                config.rms_norm_eps,
                config.rms_norm_add_one,
            )?;
            let mlp = load_swiglu_mlp(
                &mut loader,
                &format!("{lp}mlp"),
                backend,
                quant_cfg,
                pre_quant,
                cache.as_mut(),
            )?;

            layers.push(UnifiedLayer {
                input_layernorm: Some(input_layernorm),
                attn_hc: None,
                qwen4_ple: None,
                token_mixer,
                external_lookup: None,
                post_attention_layernorm: Some(post_attention_layernorm),
                mlp_hc: None,
                channel_mixer: ChannelMixer::Dense(Box::new(mlp)),
                decode_pre_graph: None,
                decode_mlp_graph: None,
            });
        }

        let norm = load_rms_norm(
            &mut loader,
            &format!("{prefix}norm.weight"),
            backend,
            config.rms_norm_eps,
            config.rms_norm_add_one,
        )?;
        let vision = VisionEncoder::try_load(
            &mut loader,
            &config,
            backend,
            quant_cfg,
            pre_quant,
            cache.as_mut(),
        )?;
        loader.release_scratch();
        if let Some(c) = cache {
            c.finish()?;
        }

        let inner = UnifiedModel::assemble(
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            None,
            None,
            backend,
            max_seq_len,
            opts,
        )?;
        Ok(Self { inner, vision })
    }
}
