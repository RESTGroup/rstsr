//! Explicit `with_blas_num_threads` pins are honored by BLAS `ref_impl` team sizing.

use rstsr::prelude::*;
use rstsr_blas_traits::prelude::*;
use rstsr_blas_traits::threading::get_blas_thread_pin;
use rstsr_linalg_traits::ref_impl_blas::ref_blas_num_threads;

#[test]
fn explicit_pin_controls_ref_blas_num_threads() {
    let device = DeviceOpenBLAS::default();
    let pool_width = device.get_pool().current_num_threads();

    // no pin: pool width on the calling thread
    assert_eq!(get_blas_thread_pin(), None);
    assert_eq!(ref_blas_num_threads(&device), pool_width);

    // explicit trait-method pin overrides pool width on the calling thread
    device.with_blas_num_threads(1, || {
        assert_eq!(get_blas_thread_pin(), Some(1));
        assert_eq!(device.get_blas_num_threads(), 1);
        assert_eq!(ref_blas_num_threads(&device), 1);
    });
    assert_eq!(get_blas_thread_pin(), None);
    assert_eq!(ref_blas_num_threads(&device), pool_width);

    // crate-level with_num_threads records the same pin, including inside a rayon worker
    rstsr_openblas::threading::with_num_threads(2, || {
        assert_eq!(get_blas_thread_pin(), Some(2));
        assert_eq!(ref_blas_num_threads(&device), 2);
    });
    let in_worker_pin = device.get_pool().install(|| {
        assert_eq!(get_blas_thread_pin(), None);
        assert_eq!(ref_blas_num_threads(&device), 1);
        device.with_blas_num_threads(3, || ref_blas_num_threads(&device))
    });
    assert_eq!(in_worker_pin, 3);
}

#[test]
#[ignore = "wall-time team probe: run explicitly with --ignored --nocapture --test-threads=1"]
fn pin_wall_time_solve_triangular() {
    let device = DeviceOpenBLAS::default();
    let pool_width = device.get_pool().current_num_threads();
    let n = 2048usize;
    let k = 4096usize;
    let mut a_data = vec![0.0f64; n * n];
    for i in 0..n {
        a_data[i * n + i] = 4.0;
        for j in 0..i {
            a_data[i * n + j] = 0.01 * ((i + j) % 7) as f64;
        }
    }
    let a = rt::asarray((a_data, [n, n].f(), &device)).into_dim::<Ix2>();
    let b = rt::asarray(((0..n * k).map(|i| (i % 13) as f64 * 0.1).collect::<Vec<_>>(), [n, k].f(), &device))
        .into_dim::<Ix2>();

    // reference: direct TRSM explicitly pinned to 1 thread
    let mut b1 = b.clone();
    let t0 = std::time::Instant::now();
    device.with_blas_num_threads(1, || {
        TRSM::default().a(a.view()).b(b1.view_mut()).build().unwrap().run().unwrap();
    });
    let t_direct_1 = t0.elapsed().as_secs_f64();

    // linalg solve_triangular under an outer pin of 1
    let mut b2 = b.clone();
    let t0 = std::time::Instant::now();
    device.with_blas_num_threads(1, || {
        rt::linalg::solve_triangular((a.view(), b2.view_mut(), Lower));
    });
    let t_solve_pin1 = t0.elapsed().as_secs_f64();

    // unpinned linalg solve_triangular (uses device pool width)
    let mut b3 = b.clone();
    let t0 = std::time::Instant::now();
    rt::linalg::solve_triangular((a.view(), b3.view_mut(), Lower));
    let t_solve_pool = t0.elapsed().as_secs_f64();

    println!(
        "pool width = {pool_width}: direct TRSM pin=1: {t_direct_1:.3} s | solve_triangular outer pin=1: {t_solve_pin1:.3} s | solve_triangular unpinned: {t_solve_pool:.3} s"
    );
    assert!(rt::allclose(&b1, &b2, Some(1e-10)));
    assert!(rt::allclose(&b1, &b3, Some(1e-10)));
}
