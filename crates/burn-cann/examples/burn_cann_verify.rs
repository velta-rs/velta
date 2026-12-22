//! Live Ascend 910B4 parity, forward, autodiff training, and HBM leak verification binary.
//!
//! Emits a single JSON object to stdout with keys:
//! `status`, `passed`, `total`, `failed`, `forward_mlp_cosine`, `forward_transformer_cosine`,
//! `autodiff_losses`, `autodiff_loss_monotonic`, `autodiff_grad_cosine`, `hbm`.

#![allow(deprecated)]

use std::panic::{catch_unwind, AssertUnwindSafe};

use burn_autodiff::Autodiff;
use burn_backend::ops::{
    ActivationOps, AttentionModuleOptions, ConvOptions, FloatTensorOps, InterpolateMode,
    InterpolateOptions, ModuleOps,
};
use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::{
    read_sync, AutodiffBackend, Backend, BoolDType, IntDType, Scalar, Shape, Slice, TensorData,
};
use burn_cann::{CannBackend, CannDevice};
use burn_ndarray::{NdArray, NdArrayDevice};
use serde_json::json;

type AdCann = Autodiff<CannBackend>;
type AdNd = Autodiff<NdArray>;

fn read_f32<B: Backend>(t: B::FloatTensorPrimitive) -> Vec<f32> {
    read_sync(B::float_into_data(t))
        .expect("read float")
        .convert_dtype(burn_backend::DType::F32)
        .try_to_vec::<f32>()
        .expect("f32 vec")
}

fn read_i64<B: Backend>(t: B::IntTensorPrimitive) -> Vec<i64> {
    read_sync(B::int_into_data(t))
        .expect("read int")
        .convert_dtype(burn_backend::DType::I64)
        .try_to_vec::<i64>()
        .expect("i64 vec")
}

fn read_bool<B: Backend>(t: B::BoolTensorPrimitive) -> Vec<bool> {
    read_sync(B::bool_into_data(t))
        .expect("read bool")
        .into_bytes()
        .to_vec()
        .into_iter()
        .map(|b| b != 0)
        .collect()
}

fn f32_tensor<B: Backend>(vals: Vec<f32>, shape: impl Into<Shape>, dev: &B::Device) -> B::FloatTensorPrimitive {
    B::float_from_data(TensorData::new(vals, shape), dev)
}

fn i32_tensor<B: Backend>(vals: Vec<i32>, shape: impl Into<Shape>, dev: &B::Device) -> B::IntTensorPrimitive {
    B::int_from_data(TensorData::new(vals, shape), dev)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine len mismatch: {} vs {}", a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "diff len mismatch: {} vs {}", a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

struct Suite {
    passed: usize,
    total: usize,
    failed: Vec<String>,
}

impl Suite {
    fn new() -> Self {
        Self {
            passed: 0,
            total: 0,
            failed: Vec::new(),
        }
    }

    fn run(&mut self, name: &str, f: impl FnOnce() -> Result<(), String>) {
        self.total += 1;
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(())) => self.passed += 1,
            Ok(Err(msg)) => self.failed.push(format!("{name}: {msg}")),
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("panic");
                self.failed.push(format!("{name}: panic: {msg}"));
            }
        }
    }
}

fn run_mlp<B: Backend>(dev: &B::Device) -> Vec<f32> {
    let x = f32_tensor::<B>(det_vec(4 * 16, 1, 0.8), [4, 16], dev);
    let w1 = f32_tensor::<B>(det_vec(16 * 32, 2, 0.3), [16, 32], dev);
    let b1 = f32_tensor::<B>(det_vec(32, 3, 0.1), [32], dev);
    let w2 = f32_tensor::<B>(det_vec(32 * 8, 4, 0.3), [32, 8], dev);
    let b2 = f32_tensor::<B>(det_vec(8, 5, 0.1), [8], dev);
    let h = B::relu(B::linear(x, w1, Some(b1)));
    let y = B::linear(h, w2, Some(b2));
    read_f32::<B>(y)
}

fn run_transformer_block<B: Backend>(dev: &B::Device) -> Vec<f32> {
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
    let out = B::float_add(x, ff);
    read_f32::<B>(out)
}

fn mlp_step_loss_and_grads<AB: AutodiffBackend>(
    w1_data: &[f32],
    b1_data: &[f32],
    w2_data: &[f32],
    b2_data: &[f32],
    x_data: &[f32],
    y_data: &[f32],
    dev: &AB::Device,
) -> (f32, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let w1 = AB::float_set_require_grad(f32_tensor::<AB>(w1_data.to_vec(), [6, 12], dev), true);
    let b1 = AB::float_set_require_grad(f32_tensor::<AB>(b1_data.to_vec(), [12], dev), true);
    let w2 = AB::float_set_require_grad(f32_tensor::<AB>(w2_data.to_vec(), [12, 3], dev), true);
    let b2 = AB::float_set_require_grad(f32_tensor::<AB>(b2_data.to_vec(), [3], dev), true);
    let x = f32_tensor::<AB>(x_data.to_vec(), [8, 6], dev);
    let y = f32_tensor::<AB>(y_data.to_vec(), [8, 3], dev);

    let h = AB::relu(AB::linear(x, w1.clone(), Some(b1.clone())));
    let pred = AB::linear(h, w2.clone(), Some(b2.clone()));
    let diff = AB::float_sub(pred, y);
    let loss = AB::float_mean(AB::float_mul(diff.clone(), diff));
    let loss_val = read_f32::<AB>(loss.clone())[0];

    let grads = AB::backward(loss);
    let params = [w1, b1, w2, b2];
    let p_vals = params.iter().map(|p| read_f32::<AB>(p.clone())).collect();
    let g_vals = params
        .iter()
        .map(|p| {
            let g = AB::grad(p, &grads).expect("missing grad");
            read_f32::<AB::InnerBackend>(g)
        })
        .collect();
    (loss_val, p_vals, g_vals)
}

fn sgd_update(params: &mut [Vec<f32>], grads: &[Vec<f32>], lr: f32) {
    for (p, g) in params.iter_mut().zip(grads.iter()) {
        for (pv, gv) in p.iter_mut().zip(g.iter()) {
            *pv -= lr * *gv;
        }
    }
}

fn check_core_ops(suite: &mut Suite, cdev: &CannDevice, ndev: &NdArrayDevice) {
    suite.run("unary_parity", || {
        let vals = vec![-2.5f32, -1.5, -0.5, 0.25, 0.5, 1.5, 2.5, 3.2];
        let tc = f32_tensor::<CannBackend>(vals.clone(), [8], cdev);
        let tn = f32_tensor::<NdArray>(vals, [8], ndev);
        let checks: Vec<(&str, Vec<f32>, Vec<f32>, f32)> = vec![
            ("abs", read_f32::<CannBackend>(CannBackend::float_abs(tc.clone())), read_f32::<NdArray>(NdArray::float_abs(tn.clone())), 1e-5),
            ("neg", read_f32::<CannBackend>(CannBackend::float_neg(tc.clone())), read_f32::<NdArray>(NdArray::float_neg(tn.clone())), 1e-5),
            ("tanh", read_f32::<CannBackend>(CannBackend::float_tanh(tc.clone())), read_f32::<NdArray>(NdArray::float_tanh(tn.clone())), 1e-5),
            ("erf", read_f32::<CannBackend>(CannBackend::float_erf(tc.clone())), read_f32::<NdArray>(NdArray::float_erf(tn.clone())), 1e-5),
            ("floor", read_f32::<CannBackend>(CannBackend::float_floor(tc.clone())), read_f32::<NdArray>(NdArray::float_floor(tn.clone())), 1e-6),
            ("ceil", read_f32::<CannBackend>(CannBackend::float_ceil(tc.clone())), read_f32::<NdArray>(NdArray::float_ceil(tn.clone())), 1e-6),
            ("round", read_f32::<CannBackend>(CannBackend::float_round(tc.clone())), read_f32::<NdArray>(NdArray::float_round(tn.clone())), 1e-6),
            ("relu", read_f32::<CannBackend>(CannBackend::relu(tc.clone())), read_f32::<NdArray>(NdArray::relu(tn.clone())), 1e-6),
            ("sigmoid", read_f32::<CannBackend>(CannBackend::sigmoid(tc.clone())), read_f32::<NdArray>(NdArray::sigmoid(tn.clone())), 1e-5),
            ("gelu", read_f32::<CannBackend>(CannBackend::gelu(tc)), read_f32::<NdArray>(NdArray::gelu(tn)), 1e-4),
        ];
        for (op, a, b, tol) in checks {
            let d = max_abs_diff(&a, &b);
            if d > tol {
                return Err(format!("{op} max_abs_diff={d} > {tol} (cann={a:?}, nd={b:?})"));
            }
        }
        let pos = vec![0.25f32, 0.5, 1.0, 2.0, 4.0];
        let pc = f32_tensor::<CannBackend>(pos.clone(), [5], cdev);
        let pn = f32_tensor::<NdArray>(pos, [5], ndev);
        for (op, a, b, tol) in [
            ("exp", read_f32::<CannBackend>(CannBackend::float_exp(pc.clone())), read_f32::<NdArray>(NdArray::float_exp(pn.clone())), 1e-4),
            ("log", read_f32::<CannBackend>(CannBackend::float_log(pc.clone())), read_f32::<NdArray>(NdArray::float_log(pn.clone())), 1e-4),
            ("sqrt", read_f32::<CannBackend>(CannBackend::float_sqrt(pc.clone())), read_f32::<NdArray>(NdArray::float_sqrt(pn.clone())), 1e-5),
            ("recip", read_f32::<CannBackend>(CannBackend::float_recip(pc.clone())), read_f32::<NdArray>(NdArray::float_recip(pn.clone())), 1e-5),
            ("sin", read_f32::<CannBackend>(CannBackend::float_sin(pc.clone())), read_f32::<NdArray>(NdArray::float_sin(pn.clone())), 1e-5),
            ("cos", read_f32::<CannBackend>(CannBackend::float_cos(pc)), read_f32::<NdArray>(NdArray::float_cos(pn)), 1e-5),
        ] {
            let d = max_abs_diff(&a, &b);
            if d > tol {
                return Err(format!("{op} max_abs_diff={d} > {tol}"));
            }
        }
        Ok(())
    });

    suite.run("binary_cmp_mask_parity", || {
        let av = vec![1.0f32, -2.0, 3.0, 4.5, -5.0, 6.0];
        let bv = vec![2.0f32, 1.5, -1.0];
        let ac = f32_tensor::<CannBackend>(av.clone(), [2, 3], cdev);
        let bc = f32_tensor::<CannBackend>(bv.clone(), [1, 3], cdev);
        let an = f32_tensor::<NdArray>(av, [2, 3], ndev);
        let bn = f32_tensor::<NdArray>(bv, [1, 3], ndev);
        let add_d = max_abs_diff(
            &read_f32::<CannBackend>(CannBackend::float_add(ac.clone(), bc.clone())),
            &read_f32::<NdArray>(NdArray::float_add(an.clone(), bn.clone())),
        );
        let mul_d = max_abs_diff(
            &read_f32::<CannBackend>(CannBackend::float_mul(ac.clone(), bc.clone())),
            &read_f32::<NdArray>(NdArray::float_mul(an.clone(), bn.clone())),
        );
        let sub_d = max_abs_diff(
            &read_f32::<CannBackend>(CannBackend::float_sub(ac.clone(), bc.clone())),
            &read_f32::<NdArray>(NdArray::float_sub(an.clone(), bn.clone())),
        );
        let div_d = max_abs_diff(
            &read_f32::<CannBackend>(CannBackend::float_div(ac.clone(), bc.clone())),
            &read_f32::<NdArray>(NdArray::float_div(an.clone(), bn.clone())),
        );
        if add_d.max(mul_d).max(sub_d).max(div_d) > 1e-5 {
            return Err(format!("binary diffs add={add_d} sub={sub_d} mul={mul_d} div={div_d}"));
        }
        let mc = CannBackend::float_greater_elem(ac.clone(), Scalar::Float(0.0), BoolDType::Native);
        let mn = NdArray::float_greater_elem(an.clone(), Scalar::Float(0.0), BoolDType::Native);
        if read_bool::<CannBackend>(mc.clone()) != read_bool::<NdArray>(mn.clone()) {
            return Err("mask mismatch".into());
        }
        let wc = read_f32::<CannBackend>(CannBackend::float_mask_where(ac.clone(), mc.clone(), CannBackend::float_neg(ac.clone())));
        let wn = read_f32::<NdArray>(NdArray::float_mask_where(an.clone(), mn.clone(), NdArray::float_neg(an.clone())));
        let fc = read_f32::<CannBackend>(CannBackend::float_mask_fill(ac, mc, Scalar::Float(9.0)));
        let fn_ = read_f32::<NdArray>(NdArray::float_mask_fill(an, mn, Scalar::Float(9.0)));
        if max_abs_diff(&wc, &wn) > 1e-5 || max_abs_diff(&fc, &fn_) > 1e-5 {
            return Err("mask_where/mask_fill mismatch".into());
        }
        Ok(())
    });

    suite.run("reduce_and_matmul_parity", || {
        let av = det_vec(24, 21, 1.0);
        let bv = det_vec(12, 22, 1.0);
        let ac = f32_tensor::<CannBackend>(av.clone(), [2, 3, 4], cdev);
        let an = f32_tensor::<NdArray>(av, [2, 3, 4], ndev);
        if max_abs_diff(&read_f32::<CannBackend>(CannBackend::float_sum(ac.clone())), &read_f32::<NdArray>(NdArray::float_sum(an.clone()))) > 1e-4 {
            return Err("sum mismatch".into());
        }
        if max_abs_diff(&read_f32::<CannBackend>(CannBackend::float_mean_dim(ac.clone(), 2)), &read_f32::<NdArray>(NdArray::float_mean_dim(an.clone(), 2))) > 1e-5 {
            return Err("mean_dim mismatch".into());
        }
        if read_i64::<CannBackend>(CannBackend::float_argmax(ac.clone(), 2, IntDType::I32)) != read_i64::<NdArray>(NdArray::float_argmax(an.clone(), 2, IntDType::I64)) {
            return Err("argmax mismatch".into());
        }
        if read_i64::<CannBackend>(CannBackend::float_argmin(ac.clone(), 2, IntDType::I32)) != read_i64::<NdArray>(NdArray::float_argmin(an.clone(), 2, IntDType::I64)) {
            return Err("argmin mismatch".into());
        }
        let b2c = f32_tensor::<CannBackend>(bv.clone(), [4, 3], cdev);
        // burn-ndarray 0.22.1 low-level FloatTensorOps::float_matmul expects equal ranks.
        let b2n = f32_tensor::<NdArray>(bv, [1, 4, 3], ndev);
        let mc = read_f32::<CannBackend>(CannBackend::float_matmul(ac.clone(), b2c));
        let mn = read_f32::<NdArray>(NdArray::float_matmul(an.clone(), b2n));
        if cosine(&mc, &mn) < 0.9999 {
            return Err(format!("matmul 3dx2d cosine {}", cosine(&mc, &mn)));
        }
        let b3v = det_vec(24, 23, 1.0);
        let b3c = f32_tensor::<CannBackend>(b3v.clone(), [2, 4, 3], cdev);
        let b3n = f32_tensor::<NdArray>(b3v, [2, 4, 3], ndev);
        let mc3 = read_f32::<CannBackend>(CannBackend::float_matmul(ac, b3c));
        let mn3 = read_f32::<NdArray>(NdArray::float_matmul(an, b3n));
        if cosine(&mc3, &mn3) < 0.9999 {
            return Err(format!("matmul 3dx3d cosine {}", cosine(&mc3, &mn3)));
        }
        Ok(())
    });

    suite.run("view_index_scatter_parity", || {
        let av: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let ac = f32_tensor::<CannBackend>(av.clone(), [3, 4], cdev);
        let an = f32_tensor::<NdArray>(av, [3, 4], ndev);
        let tc = read_f32::<CannBackend>(CannBackend::float_swap_dims(ac.clone(), 0, 1));
        let tn = read_f32::<NdArray>(NdArray::float_swap_dims(an.clone(), 0, 1));
        if max_abs_diff(&tc, &tn) > 1e-6 {
            return Err("swap_dims mismatch".into());
        }
        let slices = [Slice::new(0, Some(2), 1), Slice::new(1, Some(4), 1)];
        let sc = read_f32::<CannBackend>(CannBackend::float_slice(ac.clone(), &slices));
        let sn = read_f32::<NdArray>(NdArray::float_slice(an.clone(), &slices));
        if max_abs_diff(&sc, &sn) > 1e-6 {
            return Err("slice mismatch".into());
        }
        let cc = read_f32::<CannBackend>(CannBackend::float_cat(vec![ac.clone(), ac.clone()], 0));
        let cn = read_f32::<NdArray>(NdArray::float_cat(vec![an.clone(), an.clone()], 0));
        if max_abs_diff(&cc, &cn) > 1e-6 {
            return Err("cat mismatch".into());
        }
        let idx_c = i32_tensor::<CannBackend>(vec![0, 2, 1, 3, 2, 0], [3, 2], cdev);
        let idx_n = i32_tensor::<NdArray>(vec![0, 2, 1, 3, 2, 0], [3, 2], ndev);
        let gc = read_f32::<CannBackend>(CannBackend::float_gather(1, ac.clone(), idx_c.clone()));
        let gn = read_f32::<NdArray>(NdArray::float_gather(1, an.clone(), idx_n.clone()));
        if max_abs_diff(&gc, &gn) > 1e-6 {
            return Err("gather mismatch".into());
        }
        let val_c = f32_tensor::<CannBackend>(vec![1.0; 6], [3, 2], cdev);
        let val_n = f32_tensor::<NdArray>(vec![1.0; 6], [3, 2], ndev);
        let scc = read_f32::<CannBackend>(CannBackend::float_scatter(1, ac, idx_c, val_c, IndexingUpdateOp::Add));
        let scn = read_f32::<NdArray>(NdArray::float_scatter(1, an, idx_n, val_n, IndexingUpdateOp::Add));
        if max_abs_diff(&scc, &scn) > 1e-5 {
            return Err("scatter_add mismatch".into());
        }
        Ok(())
    });

    suite.run("cnn_and_empty_guard", || {
        let e = CannBackend::float_empty(Shape::from([0, 3]), cdev, burn_backend::FloatDType::F32);
        let e_sum = read_f32::<CannBackend>(CannBackend::float_sum(e));
        if e_sum != [0.0] {
            return Err(format!("empty sum expected [0.0], got {e_sum:?}"));
        }
        let xv = det_vec(2 * 6 * 6, 31, 0.5);
        let wv = det_vec(3 * 2 * 3 * 3, 32, 0.5);
        let xc = f32_tensor::<CannBackend>(xv.clone(), [1, 2, 6, 6], cdev);
        let wc = f32_tensor::<CannBackend>(wv.clone(), [3, 2, 3, 3], cdev);
        let xn = f32_tensor::<NdArray>(xv, [1, 2, 6, 6], ndev);
        let wn = f32_tensor::<NdArray>(wv, [3, 2, 3, 3], ndev);
        let opts = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
        let yc = read_f32::<CannBackend>(CannBackend::conv2d(xc.clone(), wc, None, opts.clone()));
        let yn = read_f32::<NdArray>(NdArray::conv2d(xn.clone(), wn, None, opts));
        if cosine(&yc, &yn) < 0.9995 {
            return Err(format!("conv2d cosine {}", cosine(&yc, &yn)));
        }
        let pc = read_f32::<CannBackend>(CannBackend::avg_pool2d(xc.clone(), [2, 2], [2, 2], [0, 0], true, false));
        let pn = read_f32::<NdArray>(NdArray::avg_pool2d(xn.clone(), [2, 2], [2, 2], [0, 0], true, false));
        if max_abs_diff(&pc, &pn) > 1e-4 {
            return Err(format!("avg_pool2d diff {}", max_abs_diff(&pc, &pn)));
        }
        let mpc = read_f32::<CannBackend>(CannBackend::max_pool2d(xc.clone(), [2, 2], [2, 2], [0, 0], [1, 1], false));
        let mpn = read_f32::<NdArray>(NdArray::max_pool2d(xn.clone(), [2, 2], [2, 2], [0, 0], [1, 1], false));
        if max_abs_diff(&mpc, &mpn) > 1e-5 {
            return Err(format!("max_pool2d diff {}", max_abs_diff(&mpc, &mpn)));
        }
        let iopts = InterpolateOptions::new(InterpolateMode::Nearest);
        let ic = read_f32::<CannBackend>(CannBackend::interpolate(xc, [8, 8], iopts.clone()));
        let in_ = read_f32::<NdArray>(NdArray::interpolate(xn, [8, 8], iopts));
        if max_abs_diff(&ic, &in_) > 1e-5 {
            return Err("interpolate nearest mismatch".into());
        }
        Ok(())
    });
}

fn main() {
    let cdev = CannDevice::new(0);
    let ndev = NdArrayDevice::Cpu;
    let mut suite = Suite::new();

    check_core_ops(&mut suite, &cdev, &ndev);

    let mut mlp_cos = 0.0f64;
    suite.run("forward_mlp", || {
        let a = run_mlp::<CannBackend>(&cdev);
        let b = run_mlp::<NdArray>(&ndev);
        mlp_cos = cosine(&a, &b);
        if mlp_cos < 0.9995 {
            return Err(format!("forward_mlp_cosine={mlp_cos} < 0.9995"));
        }
        Ok(())
    });

    let mut tf_cos = 0.0f64;
    suite.run("forward_transformer", || {
        let a = run_transformer_block::<CannBackend>(&cdev);
        let b = run_transformer_block::<NdArray>(&ndev);
        tf_cos = cosine(&a, &b);
        if tf_cos < 0.9995 {
            return Err(format!("forward_transformer_cosine={tf_cos} < 0.9995"));
        }
        Ok(())
    });

    let mut losses = Vec::new();
    let mut monotonic = false;
    let mut grad_cos = 0.0f64;
    suite.run("autodiff_training", || {
        let w1 = det_vec(6 * 12, 41, 0.4);
        let b1 = det_vec(12, 42, 0.05);
        let w2 = det_vec(12 * 3, 43, 0.4);
        let b2 = det_vec(3, 44, 0.05);
        let x = det_vec(8 * 6, 45, 0.8);
        let y = det_vec(8 * 3, 46, 0.5);

        let (_, mut params, gc) = mlp_step_loss_and_grads::<AdCann>(&w1, &b1, &w2, &b2, &x, &y, &cdev);
        let (_, _, gn) = mlp_step_loss_and_grads::<AdNd>(&w1, &b1, &w2, &b2, &x, &y, &ndev);
        grad_cos = gc.iter().zip(gn.iter()).map(|(a, b)| cosine(a, b)).fold(1.0f64, f64::min);
        if grad_cos < 0.999 {
            return Err(format!("autodiff_grad_cosine={grad_cos} < 0.999"));
        }

        let lr = 0.1f32;
        for _ in 0..10 {
            let (loss, _, g) = mlp_step_loss_and_grads::<AdCann>(
                &params[0], &params[1], &params[2], &params[3], &x, &y, &cdev,
            );
            losses.push(f64::from(loss));
            sgd_update(&mut params, &g, lr);
        }
        monotonic = losses.windows(2).all(|w| w[1] <= w[0] + 1e-6)
            && losses.first().zip(losses.last()).is_some_and(|(f, l)| l < f);
        if !monotonic {
            return Err(format!("losses not monotonic decreasing: {losses:?}"));
        }
        Ok(())
    });

    let mut hbm = json!({
        "free_before": 0u64,
        "free_after": 0u64,
        "total": 0u64,
        "drift_bytes": 0i64,
        "drift_pct": 0.0f64,
    });
    suite.run("hbm_leak_10_rounds", || {
        let x = det_vec(8 * 6, 51, 0.7);
        let y = det_vec(8 * 3, 52, 0.5);
        let mut params = vec![
            det_vec(6 * 12, 53, 0.4),
            det_vec(12, 54, 0.05),
            det_vec(12 * 3, 55, 0.4),
            det_vec(3, 56, 0.05),
        ];
        // Warmup round to stabilize workspace and driver pools.
        let (_, _, wg) = mlp_step_loss_and_grads::<AdCann>(
            &params[0], &params[1], &params[2], &params[3], &x, &y, &cdev,
        );
        sgd_update(&mut params, &wg, 0.05);
        cdev.sync_and_reclaim().map_err(|e| e.to_string())?;
        let before = cdev.mem_info().map_err(|e| e.to_string())?;

        for _ in 0..10 {
            let (_, _, g) = mlp_step_loss_and_grads::<AdCann>(
                &params[0], &params[1], &params[2], &params[3], &x, &y, &cdev,
            );
            sgd_update(&mut params, &g, 0.05);
            cdev.sync_and_reclaim().map_err(|e| e.to_string())?;
        }
        let after = cdev.mem_info().map_err(|e| e.to_string())?;
        let drift_bytes = before.free_bytes as i64 - after.free_bytes as i64;
        let drift_pct = if before.total_bytes > 0 {
            (drift_bytes.unsigned_abs() as f64 / before.total_bytes as f64) * 100.0
        } else {
            0.0
        };
        hbm = json!({
            "free_before": before.free_bytes,
            "free_after": after.free_bytes,
            "total": after.total_bytes,
            "drift_bytes": drift_bytes,
            "drift_pct": drift_pct,
        });
        if drift_pct >= 0.1 {
            return Err(format!("HBM drift_pct={drift_pct} >= 0.1%"));
        }
        Ok(())
    });

    let ok = suite.failed.is_empty();
    let out = json!({
        "status": if ok { "pass" } else { "fail" },
        "passed": suite.passed,
        "total": suite.total,
        "failed": suite.failed,
        "forward_mlp_cosine": mlp_cos,
        "forward_transformer_cosine": tf_cos,
        "autodiff_losses": losses,
        "autodiff_loss_monotonic": monotonic,
        "autodiff_grad_cosine": grad_cos,
        "hbm": hbm,
    });
    println!("{out}");
    if !ok {
        std::process::exit(1);
    }
}
