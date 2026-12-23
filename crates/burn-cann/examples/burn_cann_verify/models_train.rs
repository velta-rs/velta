//! Forward models (MLP, standalone CNN, Transformer block) and 20-step SGD/Adam autodiff checks.

use burn_backend::ops::{AttentionModuleOptions, ConvOptions};
use burn_backend::{AutodiffBackend, Backend, Scalar, Shape};

use crate::ops_suite::{cosine, det_vec, f32_tensor, read_f32};

pub(crate) fn run_mlp<B: Backend>(dev: &B::Device) -> Vec<f32> {
    let x = f32_tensor::<B>(det_vec(4 * 16, 1, 0.8), [4, 16], dev);
    let w1 = f32_tensor::<B>(det_vec(16 * 32, 2, 0.3), [16, 32], dev);
    let b1 = f32_tensor::<B>(det_vec(32, 3, 0.1), [32], dev);
    let w2 = f32_tensor::<B>(det_vec(32 * 8, 4, 0.3), [32, 8], dev);
    let b2 = f32_tensor::<B>(det_vec(8, 5, 0.1), [8], dev);
    let h = B::relu(B::linear(x, w1, Some(b1)));
    let y = B::linear(h, w2, Some(b2));
    read_f32::<B>(y)
}

/// Standalone 2-layer CNN: `conv2d -> relu -> max_pool2d -> conv2d -> relu -> avg_pool2d -> flatten -> linear`.
pub(crate) fn run_cnn<B: Backend>(dev: &B::Device) -> Vec<f32> {
    let x = f32_tensor::<B>(det_vec(2 * 3 * 12 * 12, 61, 0.5), [2, 3, 12, 12], dev);
    let w1 = f32_tensor::<B>(det_vec(4 * 3 * 3 * 3, 62, 0.35), [4, 3, 3, 3], dev);
    let b1 = f32_tensor::<B>(det_vec(4, 63, 0.05), [4], dev);
    let w2 = f32_tensor::<B>(det_vec(6 * 4 * 3 * 3, 64, 0.35), [6, 4, 3, 3], dev);
    let b2 = f32_tensor::<B>(det_vec(6, 65, 0.05), [6], dev);
    let wf = f32_tensor::<B>(det_vec(54 * 10, 66, 0.25), [54, 10], dev);
    let bf = f32_tensor::<B>(det_vec(10, 67, 0.05), [10], dev);

    let opts = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
    let h1 = B::relu(B::conv2d(x, w1, Some(b1), opts.clone()));
    let p1 = B::max_pool2d(h1, [2, 2], [2, 2], [0, 0], [1, 1], false);
    let h2 = B::relu(B::conv2d(p1, w2, Some(b2), opts));
    let p2 = B::avg_pool2d(h2, [2, 2], [2, 2], [0, 0], true, false);
    let flat = B::float_reshape(p2, Shape::from([2, 54]));
    let out = B::linear(flat, wf, Some(bf));
    read_f32::<B>(out)
}

pub(crate) fn run_transformer_block<B: Backend>(dev: &B::Device) -> Vec<f32> {
    let (bsz, seq, d_model, n_heads, head_dim) = (2, 4, 8, 2, 4);
    let x = f32_tensor::<B>(det_vec(bsz * seq * d_model, 11, 0.7), [bsz, seq, d_model], dev);
    let g1 = f32_tensor::<B>(vec![1.0; d_model], [d_model], dev);
    let bt1 = f32_tensor::<B>(vec![0.0; d_model], [d_model], dev);
    let wq = f32_tensor::<B>(det_vec(d_model * d_model, 12, 0.3), [d_model, d_model], dev);
    let wk = f32_tensor::<B>(det_vec(d_model * d_model, 13, 0.3), [d_model, d_model], dev);
    let wv = f32_tensor::<B>(det_vec(d_model * d_model, 14, 0.3), [d_model, d_model], dev);
    let wo = f32_tensor::<B>(det_vec(d_model * d_model, 15, 0.3), [d_model, d_model], dev);
    let g2 = f32_tensor::<B>(vec![1.0; d_model], [d_model], dev);
    let bt2 = f32_tensor::<B>(vec![0.0; d_model], [d_model], dev);
    let w_up = f32_tensor::<B>(det_vec(d_model * 16, 16, 0.25), [d_model, 16], dev);
    let w_dn = f32_tensor::<B>(det_vec(16 * d_model, 17, 0.25), [16, d_model], dev);

    let h = B::layer_norm(x.clone(), g1, Some(bt1), 1e-5);
    let q = B::float_permute(
        B::float_reshape(B::linear(h.clone(), wq, None), Shape::from([bsz, seq, n_heads, head_dim])),
        &[0, 2, 1, 3],
    );
    let k = B::float_permute(
        B::float_reshape(B::linear(h.clone(), wk, None), Shape::from([bsz, seq, n_heads, head_dim])),
        &[0, 2, 1, 3],
    );
    let v = B::float_permute(
        B::float_reshape(B::linear(h, wv, None), Shape::from([bsz, seq, n_heads, head_dim])),
        &[0, 2, 1, 3],
    );
    let attn = B::attention(q, k, v, None, None, AttentionModuleOptions::default());
    let attn = B::float_reshape(
        B::float_permute(attn, &[0, 2, 1, 3]),
        Shape::from([bsz, seq, d_model]),
    );
    let x = B::float_add(x, B::linear(attn, wo, None));

    // Exercise RMSNorm decomposition alongside LayerNorm.
    let h2 = B::layer_norm(x.clone(), g2.clone(), Some(bt2), 1e-5);
    let sq = B::float_mean_dim(B::float_mul(h2.clone(), h2.clone()), 2);
    let rms = B::float_mul(
        B::float_div(h2, B::float_sqrt(B::float_add_scalar(sq, Scalar::Float(1e-5)))),
        B::float_reshape(g2, Shape::from([1, 1, d_model])),
    );
    let ff = B::linear(B::gelu(B::linear(rms, w_up, None)), w_dn, None);
    read_f32::<B>(B::float_add(x, ff))
}

pub(crate) fn mlp_step_loss_and_grads<AB: AutodiffBackend>(
    params: &[Vec<f32>],
    x_data: &[f32],
    y_data: &[f32],
    dev: &AB::Device,
) -> (f32, Vec<Vec<f32>>) {
    let w1 = AB::float_set_require_grad(f32_tensor::<AB>(params[0].clone(), [6, 12], dev), true);
    let b1 = AB::float_set_require_grad(f32_tensor::<AB>(params[1].clone(), [12], dev), true);
    let w2 = AB::float_set_require_grad(f32_tensor::<AB>(params[2].clone(), [12, 3], dev), true);
    let b2 = AB::float_set_require_grad(f32_tensor::<AB>(params[3].clone(), [3], dev), true);
    let x = f32_tensor::<AB>(x_data.to_vec(), [8, 6], dev);
    let y = f32_tensor::<AB>(y_data.to_vec(), [8, 3], dev);

    let h = AB::relu(AB::linear(x, w1.clone(), Some(b1.clone())));
    let pred = AB::linear(h, w2.clone(), Some(b2.clone()));
    let diff = AB::float_sub(pred, y);
    let loss = AB::float_mean(AB::float_mul(diff.clone(), diff));
    let loss_val = read_f32::<AB>(loss.clone())[0];

    let grads = AB::backward(loss);
    let g_vals = [w1, b1, w2, b2]
        .iter()
        .map(|p| read_f32::<AB::InnerBackend>(AB::grad(p, &grads).expect("missing grad")))
        .collect();
    (loss_val, g_vals)
}

pub(crate) fn sgd_update(params: &mut [Vec<f32>], grads: &[Vec<f32>], lr: f32) {
    for (p, g) in params.iter_mut().zip(grads.iter()) {
        for (pv, gv) in p.iter_mut().zip(g.iter()) {
            *pv -= lr * *gv;
        }
    }
}

pub(crate) struct AdamState {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    t: u32,
}

impl AdamState {
    pub(crate) fn new(params: &[Vec<f32>]) -> Self {
        Self {
            m: params.iter().map(|p| vec![0.0; p.len()]).collect(),
            v: params.iter().map(|p| vec![0.0; p.len()]).collect(),
            t: 0,
        }
    }

    pub(crate) fn step(
        &mut self,
        params: &mut [Vec<f32>],
        grads: &[Vec<f32>],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
    ) {
        self.t += 1;
        let bc1 = 1.0 - beta1.powi(self.t as i32);
        let bc2 = 1.0 - beta2.powi(self.t as i32);
        for i in 0..params.len() {
            for j in 0..params[i].len() {
                let g = grads[i][j];
                self.m[i][j] = beta1 * self.m[i][j] + (1.0 - beta1) * g;
                self.v[i][j] = beta2 * self.v[i][j] + (1.0 - beta2) * g * g;
                let m_hat = self.m[i][j] / bc1;
                let v_hat = self.v[i][j] / bc2;
                params[i][j] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
    }
}

pub(crate) fn initial_mlp_params(seed_base: u64) -> Vec<Vec<f32>> {
    vec![
        det_vec(6 * 12, seed_base, 0.4),
        det_vec(12, seed_base + 1, 0.05),
        det_vec(12 * 3, seed_base + 2, 0.4),
        det_vec(3, seed_base + 3, 0.05),
    ]
}

pub(crate) fn min_param_cosine(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| cosine(x, y)).fold(1.0f64, f64::min)
}
