use std::ops::{Deref, DerefMut};
use std::path::Path;

use crate::archs::config::ModelConfig;
use crate::archs::unified::{
    detect_model_prefix, load_embed_and_lm_head, load_gqa_attention, load_rms_norm,
    load_swiglu_mlp, open_quant_cache_checked, open_safetensors_checked, UnifiedLayer,
    UnifiedModel,
};
use crate::archs::LoadOptions;
use crate::core::backend::OpBackend;
use crate::error::InferResult;
use crate::primitives::{ChannelMixer, TokenMixer};
use crate::weights::QuantConfig;

/// Standard HuggingFace `LlamaForCausalLM` / `MistralForCausalLM` adapter assembled onto
/// [`UnifiedModel`] (`rms_norm_add_one = false`, GQA, optional attention bias, RoPE / YaRN scaling,
/// `tie_word_embeddings`, and zero changes to the generic execution core).
pub struct LlamaModel(pub UnifiedModel);

impl Deref for LlamaModel {
    type Target = UnifiedModel;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for LlamaModel {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl LlamaModel {
    pub fn load(
        model_dir: &Path,
        mut config: ModelConfig,
        backend: &dyn OpBackend,
        quant_cfg: &QuantConfig,
        max_seq_len: usize,
        opts: &LoadOptions,
    ) -> InferResult<Self> {
        config.rms_norm_add_one = false;
        let mut loader = open_safetensors_checked(model_dir, opts)?;
        let prefix = detect_model_prefix(&loader)?;
        let mut cache = open_quant_cache_checked(model_dir, quant_cfg, opts)?;
        let pre_quant = config.pre_quant.as_ref();

        if let Some(pq) = pre_quant {
            eprintln!(
                "[velta] detected pre-quantized Llama/Mistral checkpoint: {} (group_size={}) — zero-requantization direct load",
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
            let input_layernorm = load_rms_norm(
                &mut loader,
                &format!("{lp}input_layernorm.weight"),
                backend,
                config.rms_norm_eps,
                false,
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
                false,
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
                token_mixer: TokenMixer::Gqa(Box::new(attn)),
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
            false,
        )?;
        loader.release_scratch();
        if let Some(c) = cache {
            c.finish()?;
        }

        let unified = UnifiedModel::assemble(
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
        Ok(Self(unified))
    }
}
