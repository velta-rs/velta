use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::archs::config::{ModelConfig, PreQuantFormat};
use crate::archs::{ForwardDump, LoadOptions};
use crate::core::backend::{BackendTensor, CapturedGraph, LinearWeight, OpBackend};
use crate::core::tensor::{DType, HostTensor};
use crate::error::{InferError, InferResult};
use crate::primitives::{DepthSchedule, GatedDeltaNet, GqaAttention, RmsNorm, RopeTable, SwiGluMlp};
use crate::state::{KvCacheMode, LayerKvCache, LayerState, ModelState};
use crate::weights::{
    is_encrypted_model_dir, try_load_prequant_linear, upload_linear_weight,
    upload_transposed_2d_streaming, QuantCacheSession, QuantConfig, SafetensorsLoader,
};

/// Detailed breakdown of captured static `S=1` Decode `AclGraph` subgraphs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AclGraphStats {
    pub pre_captured: usize,
    pub pre_total: usize,
    pub mlp_captured: usize,
    pub mlp_total: usize,
    pub head_captured: usize,
    pub head_total: usize,
}

impl AclGraphStats {
    pub fn total_captured(&self) -> usize {
        self.pre_captured + self.mlp_captured + self.head_captured
    }

    pub fn total_possible(&self) -> usize {
        self.pre_total + self.mlp_total + self.head_total
    }
}

impl fmt::Display for AclGraphStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{} (pre={}/{}, mlp={}/{}, head={}/{})",
            self.total_captured(),
            self.total_possible(),
            self.pre_captured,
            self.pre_total,
            self.mlp_captured,
            self.mlp_total,
            self.head_captured,
            self.head_total,
        )
    }
}

/// Static `AclGraph` capturing a Full-Attention layer's `S=1` decode front half:
/// `in_hidden [1, H] -> input_layernorm -> q/k/v_proj -> optional gate split -> q_norm/k_norm`.
pub struct StaticDecodeAttnPreGraph {
    in_hidden: BackendTensor,
    pub(crate) out_q: BackendTensor,
    pub(crate) out_k: BackendTensor,
    pub(crate) out_v: BackendTensor,
    pub(crate) out_gate: Option<BackendTensor>,
    graph: CapturedGraph,
}

impl StaticDecodeAttnPreGraph {
    pub(crate) fn replay(
        &self,
        backend: &dyn OpBackend,
        hidden: &BackendTensor,
        hidden_size: usize,
    ) -> InferResult<()> {
        backend.copy_slice(&self.in_hidden, 0, hidden, 0, hidden_size)?;
        backend.execute_graph(&self.graph)
    }
}

/// Static `AclGraph` capturing a Qwen3.5 GatedDeltaNet layer's `S=1` decode front half (11 ops):
/// `in_hidden [1, H] -> input_layernorm -> in_proj_{qkv,z,b,a} -> silu(z), sigmoid(b), g(F32)`.
pub struct StaticDecodeGdnPreGraph {
    in_hidden: BackendTensor,
    pub(crate) out_qkv: BackendTensor,
    pub(crate) out_z_silu: BackendTensor,
    pub(crate) out_beta: BackendTensor,
    pub(crate) out_g: BackendTensor,
    graph: CapturedGraph,
}

impl StaticDecodeGdnPreGraph {
    pub(crate) fn replay(
        &self,
        backend: &dyn OpBackend,
        hidden: &BackendTensor,
        hidden_size: usize,
    ) -> InferResult<()> {
        backend.copy_slice(&self.in_hidden, 0, hidden, 0, hidden_size)?;
        backend.execute_graph(&self.graph)
    }
}

/// Static `AclGraph` capturing a single layer's `S=1` decode MLP + residual block
/// (`post_attention_layernorm + SwiGLU MLP + residual add`) while dynamic attention / GDN
/// executes Eager (动静分区执行).
pub struct StaticDecodeMlpGraph {
    in_hidden: BackendTensor,
    in_attn: BackendTensor,
    out_hidden: BackendTensor,
    graph: CapturedGraph,
}

impl StaticDecodeMlpGraph {
    pub(crate) fn replay(
        &self,
        backend: &dyn OpBackend,
        hidden: &BackendTensor,
        mixer_out: &BackendTensor,
        hidden_size: usize,
    ) -> InferResult<BackendTensor> {
        backend.copy_slice(&self.in_hidden, 0, hidden, 0, hidden_size)?;
        backend.copy_slice(&self.in_attn, 0, mixer_out, 0, hidden_size)?;
        backend.execute_graph(&self.graph)?;
        let next_hidden = backend.alloc(&[1, hidden_size], hidden.dtype())?;
        backend.copy_slice(&next_hidden, 0, &self.out_hidden, 0, hidden_size)?;
        Ok(next_hidden)
    }
}

/// Static `AclGraph` capturing `S=1` decode output head: `final_norm -> lm_head -> out_logits [1, V]`.
pub struct StaticDecodeHeadGraph {
    in_hidden: BackendTensor,
    out_logits: BackendTensor,
    graph: CapturedGraph,
}

impl StaticDecodeHeadGraph {
    /// Replay the captured head graph (`final_norm -> lm_head`) into the persistent `out_logits` slot.
    ///
    /// NOTE: The returned `BackendTensor` aliases `self.out_logits` (overwritten on the next
    /// `decode_step`); callers must download/sample logits before invoking another decode step.
    pub(crate) fn replay(
        &self,
        backend: &dyn OpBackend,
        hidden: &BackendTensor,
        hidden_size: usize,
    ) -> InferResult<BackendTensor> {
        backend.copy_slice(&self.in_hidden, 0, hidden, 0, hidden_size)?;
        backend.execute_graph(&self.graph)?;
        Ok(self.out_logits.clone())
    }
}

/// Single decoder layer for Qwen3 / Qwen2 standard GQA Transformer models.
pub struct Qwen3Layer {
    pub input_layernorm: RmsNorm,
    pub self_attn: GqaAttention,
    pub post_attention_layernorm: RmsNorm,
    pub mlp: SwiGluMlp,
    pub decode_pre_graph: Option<StaticDecodeAttnPreGraph>,
    pub decode_mlp_graph: Option<StaticDecodeMlpGraph>,
}

/// Complete Qwen3 / Qwen2 model assembled from reusable Velta primitives.
pub struct Qwen3Model {
    pub config: ModelConfig,
    pub embed_tokens: BackendTensor,
    pub layers: Vec<Qwen3Layer>,
    pub norm: RmsNorm,
    pub lm_head: LinearWeight,
    pub rope: RopeTable,
    pub schedule: DepthSchedule,
    pub use_acl_graph: bool,
    pub decode_head_graph: Option<StaticDecodeHeadGraph>,
    pub graph_stats: AclGraphStats,
    pub kv_mode: KvCacheMode,
}

impl Qwen3Model {
    /// Stream weights tensor-by-tensor from `model_dir` directly onto `backend`.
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

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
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

            layers.push(Qwen3Layer {
                input_layernorm,
                self_attn,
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

        // Expanded static-subgraph AclGraph capture (pre + mlp + head) for S=1 Decode
        let mut graph_stats = AclGraphStats {
            pre_total: layers.len(),
            mlp_total: layers.len(),
            head_total: 1,
            ..Default::default()
        };
        let mut decode_head_graph = None;
        if use_acl_graph {
            if backend.supports_graph_capture() {
                // Capture head FIRST so eager warmup peaks WorkspaceArena for large `[1, H] x [H, V]` lm_head
                // before `graph_workspace` is allocated and frozen!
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
                    "[velta] AclGraph static decode capture: {graph_stats} (RoPE+KV+IncreFlashAttention stay Eager)"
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

    /// Prefill prompt tokens and return logits `[1, vocab_size]` for the last prompt token.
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

    /// Decode a single token and return logits `[1, vocab_size]`.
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

    /// Full sequence forward pass capturing F32 per-layer hidden states & full logits for golden-diff.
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

/// Pre-warm and capture one Full-Attention layer's `S=1` Decode front half
/// (`input_layernorm -> q/k/v_proj -> optional gate split -> q_norm/k_norm`) into an `AclGraph`.
pub(crate) fn capture_layer_decode_attn_pre_graph(
    backend: &dyn OpBackend,
    input_norm: &RmsNorm,
    attn: &GqaAttention,
    hidden_size: usize,
) -> InferResult<Option<StaticDecodeAttnPreGraph>> {
    let dt = backend.compute_dtype();
    let q_elems = attn.num_heads * attn.head_dim;
    let kv_elems = attn.num_kv_heads * attn.head_dim;

    let in_hidden = backend.zeros(&[1, hidden_size], dt)?;
    let out_q = backend.alloc(&[1, 1, attn.num_heads, attn.head_dim], dt)?;
    let out_k = backend.alloc(&[1, 1, attn.num_kv_heads, attn.head_dim], dt)?;
    let out_v = backend.alloc(&[1, 1, attn.num_kv_heads, attn.head_dim], dt)?;
    let out_gate = if attn.attn_output_gate {
        Some(backend.alloc(&[1, q_elems], dt)?)
    } else {
        None
    };

    // Warm up 1 eager step so WorkspaceArena & rstd_scratch cover peak requirement.
    {
        let normed = input_norm.forward(backend, &in_hidden)?;
        let (q, k, v, gate) = attn.project_qkv_norm(backend, &normed)?;
        backend.copy_slice(&out_q, 0, &q, 0, q_elems)?;
        backend.copy_slice(&out_k, 0, &k, 0, kv_elems)?;
        backend.copy_slice(&out_v, 0, &v, 0, kv_elems)?;
        if let (Some(ref dst_g), Some(ref src_g)) = (&out_gate, &gate) {
            backend.copy_slice(dst_g, 0, src_g, 0, q_elems)?;
        }
        backend.sync()?;
    }

    let mut body = || -> InferResult<()> {
        let normed = input_norm.forward(backend, &in_hidden)?;
        let (q, k, v, gate) = attn.project_qkv_norm(backend, &normed)?;
        backend.copy_slice(&out_q, 0, &q, 0, q_elems)?;
        backend.copy_slice(&out_k, 0, &k, 0, kv_elems)?;
        backend.copy_slice(&out_v, 0, &v, 0, kv_elems)?;
        if let (Some(ref dst_g), Some(ref src_g)) = (&out_gate, &gate) {
            backend.copy_slice(dst_g, 0, src_g, 0, q_elems)?;
        }
        Ok(())
    };

    let Some(graph) = backend.capture_graph(&mut body)? else {
        backend.sync()?;
        return Ok(None);
    };
    Ok(Some(StaticDecodeAttnPreGraph {
        in_hidden,
        out_q,
        out_k,
        out_v,
        out_gate,
        graph,
    }))
}

/// Pre-warm and capture one Qwen3.5 GatedDeltaNet layer's `S=1` Decode front half (11 ops)
/// into an `AclGraph`.
pub(crate) fn capture_layer_decode_gdn_pre_graph(
    backend: &dyn OpBackend,
    input_norm: &RmsNorm,
    gdn: &GatedDeltaNet,
    hidden_size: usize,
) -> InferResult<Option<StaticDecodeGdnPreGraph>> {
    let dt = backend.compute_dtype();
    let key_dim = gdn.num_k_heads * gdn.head_k_dim;
    let value_dim = gdn.num_v_heads * gdn.head_v_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let nv = gdn.num_v_heads;

    let in_hidden = backend.zeros(&[1, hidden_size], dt)?;
    let out_qkv = backend.alloc(&[1, conv_dim], dt)?;
    let out_z_silu = backend.alloc(&[1, value_dim], dt)?;
    let out_beta = backend.alloc(&[1, nv], dt)?;
    let out_g = backend.alloc(&[1, nv], DType::F32)?;

    // Warm up 1 eager step
    {
        let normed = input_norm.forward(backend, &in_hidden)?;
        let (qkv, z_silu, beta, g) = gdn.project_pre(backend, &normed)?;
        backend.copy_slice(&out_qkv, 0, &qkv, 0, conv_dim)?;
        backend.copy_slice(&out_z_silu, 0, &z_silu, 0, value_dim)?;
        backend.copy_slice(&out_beta, 0, &beta, 0, nv)?;
        backend.copy_slice(&out_g, 0, &g, 0, nv)?;
        backend.sync()?;
    }

    let mut body = || -> InferResult<()> {
        let normed = input_norm.forward(backend, &in_hidden)?;
        let (qkv, z_silu, beta, g) = gdn.project_pre(backend, &normed)?;
        backend.copy_slice(&out_qkv, 0, &qkv, 0, conv_dim)?;
        backend.copy_slice(&out_z_silu, 0, &z_silu, 0, value_dim)?;
        backend.copy_slice(&out_beta, 0, &beta, 0, nv)?;
        backend.copy_slice(&out_g, 0, &g, 0, nv)?;
        Ok(())
    };

    let Some(graph) = backend.capture_graph(&mut body)? else {
        backend.sync()?;
        return Ok(None);
    };
    Ok(Some(StaticDecodeGdnPreGraph {
        in_hidden,
        out_qkv,
        out_z_silu,
        out_beta,
        out_g,
        graph,
    }))
}

/// Pre-warm and capture one layer's static `S=1` Decode MLP + Residual block into an `AclGraph`.
pub(crate) fn capture_layer_decode_mlp_graph(
    backend: &dyn OpBackend,
    post_norm: &RmsNorm,
    mlp: &SwiGluMlp,
    hidden_size: usize,
) -> InferResult<Option<StaticDecodeMlpGraph>> {
    let dt = backend.compute_dtype();
    let in_hidden = backend.zeros(&[1, hidden_size], dt)?;
    let in_attn = backend.zeros(&[1, hidden_size], dt)?;
    let out_hidden = backend.alloc(&[1, hidden_size], dt)?;

    {
        let (normed, residual) = post_norm.forward_add(backend, &in_hidden, &in_attn)?;
        let mlp_out = mlp.forward(backend, &normed)?;
        let sum = backend.add(&residual, &mlp_out)?;
        backend.copy_slice(&out_hidden, 0, &sum, 0, hidden_size)?;
        backend.sync()?;
    }

    let mut body = || -> InferResult<()> {
        let (normed, residual) = post_norm.forward_add(backend, &in_hidden, &in_attn)?;
        let mlp_out = mlp.forward(backend, &normed)?;
        let sum = backend.add(&residual, &mlp_out)?;
        backend.copy_slice(&out_hidden, 0, &sum, 0, hidden_size)?;
        Ok(())
    };

    let Some(graph) = backend.capture_graph(&mut body)? else {
        backend.sync()?;
        return Ok(None);
    };
    Ok(Some(StaticDecodeMlpGraph {
        in_hidden,
        in_attn,
        out_hidden,
        graph,
    }))
}

/// Pre-warm and capture the `S=1` Decode output head (`final_norm -> lm_head`) into an `AclGraph`.
pub(crate) fn capture_decode_head_graph(
    backend: &dyn OpBackend,
    final_norm: &RmsNorm,
    lm_head: &LinearWeight,
    hidden_size: usize,
    vocab_size: usize,
) -> InferResult<Option<StaticDecodeHeadGraph>> {
    let dt = backend.compute_dtype();
    let in_hidden = backend.zeros(&[1, hidden_size], dt)?;
    let out_logits = backend.alloc(&[1, vocab_size], dt)?;

    // Warm up 1 eager step first so WorkspaceArena captures large lm_head peak size.
    {
        let normed = final_norm.forward(backend, &in_hidden)?;
        let logits = lm_head.forward(backend, &normed)?;
        backend.copy_slice(&out_logits, 0, &logits, 0, vocab_size)?;
        backend.sync()?;
    }

    let mut body = || -> InferResult<()> {
        let normed = final_norm.forward(backend, &in_hidden)?;
        let logits = lm_head.forward(backend, &normed)?;
        backend.copy_slice(&out_logits, 0, &logits, 0, vocab_size)?;
        Ok(())
    };

    let Some(graph) = backend.capture_graph(&mut body)? else {
        backend.sync()?;
        return Ok(None);
    };
    Ok(Some(StaticDecodeHeadGraph {
        in_hidden,
        out_logits,
        graph,
    }))
}

pub(crate) fn open_safetensors_checked(
    model_dir: &Path,
    opts: &LoadOptions,
) -> InferResult<SafetensorsLoader> {
    if is_encrypted_model_dir(model_dir) && opts.decryptor.is_none() {
        return Err(InferError::Weight(
            "model directory contains AEAD-encrypted weights (.velta-enc.json); pass --key-env <ENV_VAR> to decrypt in RAM"
                .into(),
        ));
    }
    let mut loader = SafetensorsLoader::open(model_dir)?;
    if let Some(ref dec) = opts.decryptor {
        loader = loader.with_decryptor(Arc::clone(dec));
    }
    Ok(loader)
}

/// Defensively disable plaintext `.velta-w4` disk caching whenever loading an encrypted model
/// (`opts.decryptor.is_some()` or `.velta-enc.json` present) so decrypted weights NEVER touch disk.
pub(crate) fn open_quant_cache_checked(
    model_dir: &Path,
    quant_cfg: &QuantConfig,
    opts: &LoadOptions,
) -> InferResult<Option<QuantCacheSession>> {
    if opts.decryptor.is_some() || is_encrypted_model_dir(model_dir) {
        return Ok(None);
    }
    QuantCacheSession::open_for_config(quant_cfg)
}

pub(crate) fn detect_model_prefix(loader: &SafetensorsLoader) -> InferResult<&'static str> {
    if loader.contains("model.embed_tokens.weight") {
        Ok("model.")
    } else if loader.contains("model.language_model.embed_tokens.weight") {
        Ok("model.language_model.")
    } else if loader.contains("language_model.model.embed_tokens.weight") {
        Ok("language_model.model.")
    } else {
        Err(InferError::Weight(
            "could not locate embed_tokens.weight under model.*, model.language_model.*, or language_model.model.*"
                .into(),
        ))
    }
}

pub(crate) fn load_linear(
    loader: &mut SafetensorsLoader,
    base_name: &str,
    backend: &dyn OpBackend,
    quant_cfg: &QuantConfig,
    pre_quant: Option<&PreQuantFormat>,
    cache: Option<&mut QuantCacheSession>,
) -> InferResult<LinearWeight> {
    // Stage 2: Zero-requantization direct path for pre-quantized AWQ / GPTQ / ModelSlim projections.
    if let Some(pq_weight) = try_load_prequant_linear(loader, base_name, pre_quant, backend)? {
        return Ok(pq_weight);
    }

    let w_key = format!("{base_name}.weight");
    let b_key = format!("{base_name}.bias");
    let w = loader.read_tensor_owned(&w_key)?;
    let b = if loader.contains(&b_key) {
        Some(loader.read_tensor_owned(&b_key)?)
    } else {
        None
    };
    upload_linear_weight(&w_key, &w, b.as_ref(), backend, quant_cfg, cache)
}
