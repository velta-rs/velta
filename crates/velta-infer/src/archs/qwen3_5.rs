use std::path::Path;

use crate::archs::config::{LayerKind, ModelConfig, PreQuantFormat};
use crate::archs::qwen3::{
    capture_decode_head_graph, capture_layer_decode_attn_pre_graph,
    capture_layer_decode_gdn_pre_graph, capture_layer_decode_mlp_graph, detect_model_prefix,
    load_linear, open_quant_cache_checked, open_safetensors_checked, AclGraphStats,
    StaticDecodeAttnPreGraph, StaticDecodeGdnPreGraph, StaticDecodeHeadGraph, StaticDecodeMlpGraph,
};
use crate::archs::{ForwardDump, LoadOptions};
use crate::core::backend::{BackendTensor, LinearWeight, OpBackend};
use crate::core::tensor::{DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::{DepthSchedule, GatedDeltaNet, GqaAttention, RmsNorm, RopeTable, SwiGluMlp};
use crate::state::{KvCacheMode, LayerKvCache, LayerState, ModelState, RecurrentState};
use crate::weights::{
    try_load_prequant_linear, upload_linear_weight, upload_transposed_2d_streaming,
    QuantCacheSession, QuantConfig, SafetensorsLoader,
};

/// Hybrid token mixer selecting between Gated DeltaNet linear attention and full GQA attention.
pub enum Qwen35TokenMixer {
    FullAttn(Box<GqaAttention>),
    LinearAttn(Box<GatedDeltaNet>),
}

/// Captured static front-half `AclGraph` matching the layer's token mixer kind.
pub enum Qwen35DecodePreGraph {
    FullAttn(Box<StaticDecodeAttnPreGraph>),
    LinearAttn(Box<StaticDecodeGdnPreGraph>),
}

pub struct Qwen35Layer {
    pub input_layernorm: RmsNorm,
    pub mixer: Qwen35TokenMixer,
    pub post_attention_layernorm: RmsNorm,
    pub mlp: SwiGluMlp,
    pub decode_pre_graph: Option<Qwen35DecodePreGraph>,
    pub decode_mlp_graph: Option<StaticDecodeMlpGraph>,
}

/// Complete hybrid Qwen3.5 model combining Gated DeltaNet layers and Full GQA layers.
pub struct Qwen35Model {
    pub config: ModelConfig,
    pub embed_tokens: BackendTensor,
    pub layers: Vec<Qwen35Layer>,
    pub norm: RmsNorm,
    pub lm_head: LinearWeight,
    pub rope: RopeTable,
    pub schedule: DepthSchedule,
    pub use_acl_graph: bool,
    pub decode_head_graph: Option<StaticDecodeHeadGraph>,
    pub graph_stats: AclGraphStats,
    pub kv_mode: KvCacheMode,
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
        let use_acl_graph = opts.use_acl_graph;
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

        let compute_dtype = backend.compute_dtype();
        let embed_host = loader
            .read_tensor_owned(&format!("{prefix}embed_tokens.weight"))?
            .into_dtype(compute_dtype)?;
        let embed_tokens = backend.upload_weight(&embed_host)?;

        let lm_head = if let Some(pq_lm) =
            try_load_prequant_linear(&mut loader, "lm_head", pre_quant, backend)?
        {
            drop(embed_host);
            pq_lm
        } else {
            let lm_head_key = if loader.contains("lm_head.weight") {
                Some("lm_head.weight".to_string())
            } else if loader.contains(&format!("{prefix}lm_head.weight")) {
                Some(format!("{prefix}lm_head.weight"))
            } else {
                None
            };

            if let Some(key) = lm_head_key {
                drop(embed_host);
                let w = loader.read_tensor_owned(&key)?;
                upload_linear_weight(&key, &w, None, backend, quant_cfg, cache.as_mut())?
            } else if config.tie_word_embeddings {
                let w_dev = upload_transposed_2d_streaming(backend, &embed_host, compute_dtype)?;
                drop(embed_host);
                LinearWeight::dense(w_dev, config.hidden_size, config.vocab_size, None)
            } else {
                return Err(InferError::Weight(
                    "Qwen3.5 lm_head.weight not found and tie_word_embeddings=false".into(),
                ));
            }
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}layers.{i}.");
            let kind = config
                .layer_types
                .get(i)
                .copied()
                .unwrap_or(LayerKind::FullAttention);

            let in_norm_host = loader.read_tensor_owned(&format!("{lp}input_layernorm.weight"))?;
            let input_layernorm = RmsNorm::from_host(
                backend,
                &in_norm_host,
                config.rms_norm_eps,
                config.rms_norm_add_one,
            )?;

            let mixer = match kind {
                LayerKind::FullAttention => {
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

                    Qwen35TokenMixer::FullAttn(Box::new(GqaAttention {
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
                    }))
                }
                LayerKind::LinearAttention => {
                    let gdn = load_gated_delta_net(
                        &mut loader,
                        &format!("{lp}linear_attn"),
                        &config,
                        backend,
                        quant_cfg,
                        pre_quant,
                        cache.as_mut(),
                    )?;
                    Qwen35TokenMixer::LinearAttn(Box::new(gdn))
                }
            };

            let post_norm_host =
                loader.read_tensor_owned(&format!("{lp}post_attention_layernorm.weight"))?;
            let post_attention_layernorm = RmsNorm::from_host(
                backend,
                &post_norm_host,
                config.rms_norm_eps,
                config.rms_norm_add_one,
            )?;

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

            layers.push(Qwen35Layer {
                input_layernorm,
                mixer,
                post_attention_layernorm,
                mlp: SwiGluMlp {
                    gate_proj,
                    up_proj,
                    down_proj,
                },
                decode_pre_graph: None,
                decode_mlp_graph: None,
            });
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

        let effective_max_seq = max_seq_len.min(config.max_position_embeddings);
        let rope = RopeTable::new(
            backend,
            effective_max_seq,
            config.head_dim,
            config.rope_theta,
            config.partial_rotary_factor,
        )?;
        let schedule = DepthSchedule::standard(config.num_hidden_layers);

        // Expanded static-subgraph AclGraph capture (GDN-pre + Attn-pre + MLP + Head) for S=1 Decode
        let mut graph_stats = AclGraphStats {
            pre_total: layers.len(),
            mlp_total: layers.len(),
            head_total: 1,
            ..Default::default()
        };
        let mut decode_head_graph = None;
        if use_acl_graph {
            if backend.supports_graph_capture() {
                // Capture head FIRST so eager warmup sizes WorkspaceArena peak for huge `[1, H] x [H, V]` lm_head!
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
                    match &layer.mixer {
                        Qwen35TokenMixer::FullAttn(attn) => {
                            if let Some(pg) = capture_layer_decode_attn_pre_graph(
                                backend,
                                &layer.input_layernorm,
                                attn,
                                config.hidden_size,
                            )? {
                                layer.decode_pre_graph =
                                    Some(Qwen35DecodePreGraph::FullAttn(Box::new(pg)));
                                graph_stats.pre_captured += 1;
                            }
                        }
                        Qwen35TokenMixer::LinearAttn(gdn) => {
                            if let Some(pg) = capture_layer_decode_gdn_pre_graph(
                                backend,
                                &layer.input_layernorm,
                                gdn,
                                config.hidden_size,
                            )? {
                                layer.decode_pre_graph =
                                    Some(Qwen35DecodePreGraph::LinearAttn(Box::new(pg)));
                                graph_stats.pre_captured += 1;
                            }
                        }
                    }
                    if let Some(mg) = capture_layer_decode_mlp_graph(
                        backend,
                        &layer.post_attention_layernorm,
                        &layer.mlp,
                        config.hidden_size,
                    )? {
                        layer.decode_mlp_graph = Some(mg);
                        graph_stats.mlp_captured += 1;
                    }
                }
                eprintln!(
                    "[velta] AclGraph static decode capture: {graph_stats} (recurrent/attention cores stay Eager)"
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
            use_acl_graph,
            decode_head_graph,
            graph_stats,
            kv_mode: opts.kv_mode(),
        })
    }

    pub fn new_state(&self, backend: &dyn OpBackend, max_seq_len: usize) -> InferResult<ModelState> {
        let dtype = backend.compute_dtype();
        let conv_dim = 2 * self.config.linear_num_key_heads * self.config.linear_key_head_dim
            + self.config.linear_num_value_heads * self.config.linear_value_head_dim;

        let mut layer_states = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match layer.mixer {
                Qwen35TokenMixer::FullAttn(_) => {
                    layer_states.push(LayerState::Kv(LayerKvCache::new(
                        backend,
                        self.config.num_key_value_heads,
                        max_seq_len,
                        self.config.head_dim,
                        dtype,
                        self.kv_mode,
                    )?));
                }
                Qwen35TokenMixer::LinearAttn(_) => {
                    layer_states.push(LayerState::Recurrent(RecurrentState::new(
                        backend,
                        conv_dim,
                        self.config.linear_conv_kernel_dim,
                        self.config.linear_num_value_heads,
                        self.config.linear_key_head_dim,
                        self.config.linear_value_head_dim,
                        dtype,
                    )?));
                }
            }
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
        let mut dumps = Vec::with_capacity(self.layers.len() + 3);
        let hidden = self.forward_hidden(backend, token_ids, state, Some(&mut dumps))?;
        let normed = self.norm.forward(backend, &hidden)?;
        dumps.push((
            "final_norm".to_string(),
            backend.download(&normed)?.into_dtype(DType::F32)?,
        ));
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
        let ids_dev = backend.upload(&HostTensor::from_i64(vec![seq_len], &ids_i64)?)?;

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

            let mixer_out = match (&layer.mixer, &layer.decode_pre_graph) {
                (Qwen35TokenMixer::FullAttn(attn), Some(Qwen35DecodePreGraph::FullAttn(pg)))
                    if allow_graph =>
                {
                    let kv = state.layer_mut(layer_idx)?.as_kv_mut()?;
                    pg.replay(backend, &hidden, hidden_size)?;
                    attn.forward_from_qkv(
                        backend,
                        &pg.out_q,
                        &pg.out_k,
                        &pg.out_v,
                        pg.out_gate.as_ref(),
                        &self.rope,
                        start_pos,
                        kv,
                    )?
                }
                (Qwen35TokenMixer::LinearAttn(gdn), Some(Qwen35DecodePreGraph::LinearAttn(pg)))
                    if allow_graph =>
                {
                    let rec = state.layer_mut(layer_idx)?.as_recurrent_mut()?;
                    pg.replay(backend, &hidden, hidden_size)?;
                    gdn.forward_from_pre(
                        backend,
                        &pg.out_qkv,
                        &pg.out_z_silu,
                        &pg.out_beta,
                        &pg.out_g,
                        rec,
                    )?
                }
                (Qwen35TokenMixer::FullAttn(attn), _) => {
                    let normed_in = layer.input_layernorm.forward(backend, &hidden)?;
                    let kv = state.layer_mut(layer_idx)?.as_kv_mut()?;
                    attn.forward(backend, &normed_in, &self.rope, start_pos, kv)?
                }
                (Qwen35TokenMixer::LinearAttn(gdn), _) => {
                    let normed_in = layer.input_layernorm.forward(backend, &hidden)?;
                    let rec = state.layer_mut(layer_idx)?.as_recurrent_mut()?;
                    gdn.forward(backend, &normed_in, rec)?
                }
            };

            if allow_graph {
                if let Some(ref g) = layer.decode_mlp_graph {
                    hidden = g.replay(backend, &hidden, &mixer_out, hidden_size)?;
                    continue;
                }
            }

            let (normed_post, residual_mid) = layer
                .post_attention_layernorm
                .forward_add(backend, &hidden, &mixer_out)?;
            let mlp_out = layer.mlp.forward(backend, &normed_post)?;
            hidden = backend.add(&residual_mid, &mlp_out)?;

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

#[allow(clippy::too_many_arguments)]
fn load_gated_delta_net(
    loader: &mut SafetensorsLoader,
    base: &str,
    config: &ModelConfig,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    mut cache: Option<&mut QuantCacheSession>,
) -> InferResult<GatedDeltaNet> {
    let key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
    let value_dim = config.linear_num_value_heads * config.linear_value_head_dim;
    let conv_dim = 2 * key_dim + value_dim;

    let has_split_qkv = loader.contains(&format!("{base}.in_proj_qkv.weight"))
        || loader.contains(&format!("{base}.in_proj_qkv.qweight"))
        || loader.contains(&format!("{base}.in_proj_qkv.weight_packed"));

    let (in_proj_qkv, in_proj_z) = if has_split_qkv {
        let qkv = load_linear(
            loader,
            &format!("{base}.in_proj_qkv"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        let z = load_linear(
            loader,
            &format!("{base}.in_proj_z"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        (qkv, z)
    } else if loader.contains(&format!("{base}.in_proj_qkvz.weight")) {
        let fused = loader.read_tensor_owned(&format!("{base}.in_proj_qkvz.weight"))?;
        let qkv_h = fused.slice_dim0(0, conv_dim)?;
        let z_h = fused.slice_dim0(conv_dim, value_dim)?;
        let qkv = upload_linear_weight(
            &format!("{base}.in_proj_qkv.weight"),
            &qkv_h,
            None,
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;
        let z = upload_linear_weight(
            &format!("{base}.in_proj_z.weight"),
            &z_h,
            None,
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;
        (qkv, z)
    } else {
        return Err(InferError::Weight(format!(
            "missing {base}.in_proj_qkv.weight (or fused in_proj_qkvz.weight)"
        )));
    };

    let has_split_ba = loader.contains(&format!("{base}.in_proj_b.weight"))
        || loader.contains(&format!("{base}.in_proj_b.qweight"))
        || loader.contains(&format!("{base}.in_proj_b.weight_packed"));

    let (in_proj_b, in_proj_a) = if has_split_ba {
        let b = load_linear(
            loader,
            &format!("{base}.in_proj_b"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        let a = load_linear(
            loader,
            &format!("{base}.in_proj_a"),
            backend,
            quant_cfg,
            pre_quant,
            cache.as_deref_mut(),
        )?;
        (b, a)
    } else if loader.contains(&format!("{base}.in_proj_ba.weight")) {
        let fused = loader.read_tensor_owned(&format!("{base}.in_proj_ba.weight"))?;
        let nh = config.linear_num_value_heads;
        let b_h = fused.slice_dim0(0, nh)?;
        let a_h = fused.slice_dim0(nh, nh)?;
        let b = upload_linear_weight(
            &format!("{base}.in_proj_b.weight"),
            &b_h,
            None,
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;
        let a = upload_linear_weight(
            &format!("{base}.in_proj_a.weight"),
            &a_h,
            None,
            backend,
            quant_cfg,
            cache.as_deref_mut(),
        )?;
        (b, a)
    } else {
        return Err(InferError::Weight(format!(
            "missing {base}.in_proj_b.weight (or fused in_proj_ba.weight)"
        )));
    };

    let compute_dtype = backend.compute_dtype();
    let mut conv_w = loader
        .read_tensor_owned(&format!("{base}.conv1d.weight"))?
        .into_dtype(compute_dtype)?;
    if conv_w.shape.len() == 3 && conv_w.shape[1] == 1 {
        conv_w.shape = vec![conv_w.shape[0], conv_w.shape[2]];
    }
    let conv_w_kc = conv_w.transpose_2d()?;
    let conv1d_weight = backend.upload_weight(&conv_w_kc)?;

    let conv_bias_key = format!("{base}.conv1d.bias");
    let conv1d_bias = if loader.contains(&conv_bias_key) {
        let b = loader
            .read_tensor_owned(&conv_bias_key)?
            .into_dtype(compute_dtype)?;
        Some(backend.upload_weight(&b)?)
    } else {
        None
    };

    let a_log_key = if loader.contains(&format!("{base}.A_log")) {
        format!("{base}.A_log")
    } else {
        format!("{base}.a_log")
    };
    let a_log_host = loader.read_tensor_owned(&a_log_key)?;
    let neg_exp_a_log = GatedDeltaNet::build_neg_exp_a_log(backend, &a_log_host)?;

    let dt_bias_host = loader
        .read_tensor_owned(&format!("{base}.dt_bias"))?
        .into_dtype(DType::F32)?;
    let dt_bias = backend.upload_weight(&dt_bias_host)?;

    let norm_host = loader.read_tensor_owned(&format!("{base}.norm.weight"))?;
    let norm = RmsNorm::from_host(backend, &norm_host, config.rms_norm_eps, false)?;

    let out_proj = load_linear(
        loader,
        &format!("{base}.out_proj"),
        backend,
        quant_cfg,
        pre_quant,
        cache,
    )?;

    Ok(GatedDeltaNet {
        in_proj_qkv,
        in_proj_z,
        in_proj_b,
        in_proj_a,
        conv1d_weight,
        conv1d_bias,
        neg_exp_a_log,
        dt_bias,
        norm,
        out_proj,
        num_k_heads: config.linear_num_key_heads,
        num_v_heads: config.linear_num_value_heads,
        head_k_dim: config.linear_key_head_dim,
        head_v_dim: config.linear_value_head_dim,
        conv_kernel_size: config.linear_conv_kernel_dim,
    })
}
