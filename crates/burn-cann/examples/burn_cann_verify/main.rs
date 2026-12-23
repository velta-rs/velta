//! Live Ascend 910B4 parity, MLP/CNN/Transformer forward, 20-step SGD/Adam autodiff,
//! and 10-round HBM leak verification binary.

#![allow(deprecated)]

mod models_train;
mod ops_suite;

use std::panic::{catch_unwind, AssertUnwindSafe};

use burn_autodiff::Autodiff;
use burn_cann::{CannBackend, CannDevice};
use burn_ndarray::{NdArray, NdArrayDevice};
use models_train::{
    initial_mlp_params, min_param_cosine, mlp_step_loss_and_grads, run_cnn, run_mlp,
    run_transformer_block, sgd_update, AdamState,
};
use ops_suite::{check_core_ops, cosine, det_vec};
use serde_json::json;

type AdCann = Autodiff<CannBackend>;
type AdNd = Autodiff<NdArray>;

pub(crate) struct Suite {
    pub(crate) passed: usize,
    pub(crate) total: usize,
    pub(crate) failed: Vec<String>,
}

impl Suite {
    fn new() -> Self {
        Self {
            passed: 0,
            total: 0,
            failed: Vec::new(),
        }
    }

    pub(crate) fn run(&mut self, name: &str, f: impl FnOnce() -> Result<(), String>) {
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

fn main() {
    let cdev = CannDevice::new(0);
    let ndev = NdArrayDevice::Cpu;
    let mut suite = Suite::new();

    check_core_ops(&mut suite, &cdev, &ndev);

    let mut mlp_cos = 0.0f64;
    suite.run("forward_mlp", || {
        mlp_cos = cosine(&run_mlp::<CannBackend>(&cdev), &run_mlp::<NdArray>(&ndev));
        if mlp_cos < 0.9995 {
            return Err(format!("forward_mlp_cosine={mlp_cos} < 0.9995"));
        }
        Ok(())
    });

    let mut cnn_cos = 0.0f64;
    suite.run("forward_cnn", || {
        cnn_cos = cosine(&run_cnn::<CannBackend>(&cdev), &run_cnn::<NdArray>(&ndev));
        if cnn_cos < 0.9995 {
            return Err(format!("forward_cnn_cosine={cnn_cos} < 0.9995"));
        }
        Ok(())
    });

    let mut tf_cos = 0.0f64;
    suite.run("forward_transformer", || {
        tf_cos = cosine(
            &run_transformer_block::<CannBackend>(&cdev),
            &run_transformer_block::<NdArray>(&ndev),
        );
        if tf_cos < 0.9995 {
            return Err(format!("forward_transformer_cosine={tf_cos} < 0.9995"));
        }
        Ok(())
    });

    let mut sgd_losses = Vec::new();
    let mut sgd_mono = false;
    let mut sgd_grad_cos = 0.0f64;
    let mut sgd_final_diff = 0.0f32;
    suite.run("autodiff_sgd_20_steps", || {
        let x = det_vec(8 * 6, 45, 0.8);
        let y = det_vec(8 * 3, 46, 0.5);
        let mut p_cann = initial_mlp_params(41);
        let mut p_nd = p_cann.clone();
        let (_, gc0) = mlp_step_loss_and_grads::<AdCann>(&p_cann, &x, &y, &cdev);
        let (_, gn0) = mlp_step_loss_and_grads::<AdNd>(&p_nd, &x, &y, &ndev);
        sgd_grad_cos = min_param_cosine(&gc0, &gn0);
        if sgd_grad_cos < 0.999 {
            return Err(format!("sgd_grad_cosine={sgd_grad_cos} < 0.999"));
        }
        let lr = 0.1f32;
        let mut nd_last = 0.0f32;
        for _ in 0..20 {
            let (lc, gc) = mlp_step_loss_and_grads::<AdCann>(&p_cann, &x, &y, &cdev);
            let (ln, gn) = mlp_step_loss_and_grads::<AdNd>(&p_nd, &x, &y, &ndev);
            sgd_losses.push(f64::from(lc));
            nd_last = ln;
            sgd_update(&mut p_cann, &gc, lr);
            sgd_update(&mut p_nd, &gn, lr);
        }
        sgd_mono = sgd_losses.windows(2).all(|w| w[1] <= w[0] + 1e-6)
            && sgd_losses.first().zip(sgd_losses.last()).is_some_and(|(f, l)| l < f);
        sgd_final_diff = (sgd_losses[19] as f32 - nd_last).abs();
        if !sgd_mono {
            return Err(format!("sgd losses not monotonic decreasing: {sgd_losses:?}"));
        }
        if sgd_final_diff >= 1e-3 {
            return Err(format!("sgd_final_loss_diff={sgd_final_diff} >= 1e-3"));
        }
        Ok(())
    });

    let mut adam_losses = Vec::new();
    let mut adam_grad_cos = 0.0f64;
    let mut adam_max_diff = 0.0f32;
    let mut adam_param_cos = 0.0f64;
    let mut adam_decreasing = false;
    suite.run("autodiff_adam_20_steps", || {
        let x = det_vec(8 * 6, 75, 0.8);
        let y = det_vec(8 * 3, 76, 0.5);
        let mut p_cann = initial_mlp_params(71);
        let mut p_nd = p_cann.clone();
        let mut st_cann = AdamState::new(&p_cann);
        let mut st_nd = AdamState::new(&p_nd);
        let (_, gc0) = mlp_step_loss_and_grads::<AdCann>(&p_cann, &x, &y, &cdev);
        let (_, gn0) = mlp_step_loss_and_grads::<AdNd>(&p_nd, &x, &y, &ndev);
        adam_grad_cos = min_param_cosine(&gc0, &gn0);
        if adam_grad_cos < 0.999 {
            return Err(format!("adam_grad_cosine={adam_grad_cos} < 0.999"));
        }
        for _ in 0..20 {
            let (lc, gc) = mlp_step_loss_and_grads::<AdCann>(&p_cann, &x, &y, &cdev);
            let (ln, gn) = mlp_step_loss_and_grads::<AdNd>(&p_nd, &x, &y, &ndev);
            adam_losses.push(f64::from(lc));
            adam_max_diff = adam_max_diff.max((lc - ln).abs());
            st_cann.step(&mut p_cann, &gc, 0.01, 0.9, 0.999, 1e-8);
            st_nd.step(&mut p_nd, &gn, 0.01, 0.9, 0.999, 1e-8);
        }
        adam_decreasing = adam_losses.windows(2).all(|w| w[1] <= w[0] + 1e-4)
            && adam_losses.first().zip(adam_losses.last()).is_some_and(|(f, l)| l < f);
        adam_param_cos = min_param_cosine(&p_cann, &p_nd);
        if !adam_decreasing {
            return Err(format!("adam losses not decreasing: {adam_losses:?}"));
        }
        if adam_max_diff >= 1e-3 {
            return Err(format!("adam_max_loss_diff={adam_max_diff} >= 1e-3"));
        }
        if adam_param_cos < 0.999 {
            return Err(format!("adam_final_param_cos={adam_param_cos} < 0.999"));
        }
        Ok(())
    });

    let mut hbm = json!({});
    suite.run("hbm_leak_10_rounds", || {
        let x = det_vec(8 * 6, 51, 0.7);
        let y = det_vec(8 * 3, 52, 0.5);
        let mut params = initial_mlp_params(53);
        let (_, wg) = mlp_step_loss_and_grads::<AdCann>(&params, &x, &y, &cdev);
        sgd_update(&mut params, &wg, 0.05);
        cdev.sync_and_reclaim().map_err(|e| e.to_string())?;
        let before = cdev.mem_info().map_err(|e| e.to_string())?;
        for _ in 0..10 {
            let (_, g) = mlp_step_loss_and_grads::<AdCann>(&params, &x, &y, &cdev);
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
    println!(
        "{}",
        json!({
            "status": if ok { "pass" } else { "fail" },
            "passed": suite.passed,
            "total": suite.total,
            "failed": suite.failed,
            "forward_mlp_cosine": mlp_cos,
            "forward_cnn_cosine": cnn_cos,
            "forward_transformer_cosine": tf_cos,
            "sgd_20_steps": {
                "grad_cosine": sgd_grad_cos,
                "monotonic": sgd_mono,
                "final_loss_diff": sgd_final_diff,
                "losses": sgd_losses,
            },
            "adam_20_steps": {
                "grad_cosine": adam_grad_cos,
                "decreasing": adam_decreasing,
                "max_loss_diff": adam_max_diff,
                "final_param_cosine": adam_param_cos,
                "losses": adam_losses,
            },
            "hbm": hbm,
        })
    );
    if !ok {
        std::process::exit(1);
    }
}
