//! Timing probe: `DeviceAccelerate::new(1)` confines top-level matmul to one thread; the multi
//! model does not. Also demonstrates (printed, not asserted) that a user-level
//! `with_blas_num_threads(1, ..)` around a top-level matmul does *not* confine it — the
//! internal pool-width wrapper wins on every rstsr BLAS backend.
//!
//! Ignored by default (wall-time assertions are meaningless on shared CI runners):
//! `cargo test -p rstsr-accelerate --release --test tests_issues -- --ignored --nocapture`

use rstsr::prelude::*;
use rstsr_blas_traits::threading::BlasThreadAPI;

fn gemm_ms(device: &DeviceAccelerate, n: usize, rounds: usize) -> f64 {
    let a = rt::linspace((0.0, 1.0, n * n, device)).into_shape([n, n]);
    let b = rt::linspace((1.0, 2.0, n * n, device)).into_shape([n, n]);
    let _ = &a % &b; // warm up the pool and Accelerate's own threading heuristic
    let t = std::time::Instant::now();
    for _ in 0..rounds {
        let _ = &a % &b;
    }
    t.elapsed().as_secs_f64() * 1000.0 / rounds as f64
}

fn gemm_ms_wrapped(device: &DeviceAccelerate, n: usize, rounds: usize, blas_width: usize) -> f64 {
    let a = rt::linspace((0.0, 1.0, n * n, device)).into_shape([n, n]);
    let b = rt::linspace((1.0, 2.0, n * n, device)).into_shape([n, n]);
    let _ = &a % &b;
    let t = std::time::Instant::now();
    for _ in 0..rounds {
        device.with_blas_num_threads(blas_width, || {
            let _ = &a % &b;
        });
    }
    t.elapsed().as_secs_f64() * 1000.0 / rounds as f64
}

#[test]
#[ignore = "timing probe; run with --ignored --nocapture on a quiet machine"]
fn accelerate_width_probe() {
    let n = 4096;
    let rounds = 3;

    let single = DeviceAccelerate::new(1);
    let multi = DeviceAccelerate::new(0);

    let t_single = gemm_ms(&single, n, rounds);
    let t_multi = gemm_ms(&multi, n, rounds);
    println!("4096x4096 f64 matmul: new(1) {t_single:.1} ms, new(0) {t_multi:.1} ms");
    assert!(
        t_single > t_multi * 1.1,
        "new(1) ({t_single:.1} ms) should be clearly slower than new(0) ({t_multi:.1} ms)"
    );

    // a user-level with_blas_num_threads(1) around a top-level matmul does not confine it:
    // the internal wrapper sets the pool width first (pre-existing on every backend).
    let t_wrapped = gemm_ms_wrapped(&multi, n, rounds, 1);
    println!(
        "with_blas_num_threads(1) around top-level matmul on new(0): {t_wrapped:.1} ms \
         (expected close to {t_multi:.1} ms, not {t_single:.1} ms)"
    );
}
