//! RSS and pointer probes: batched / off-order in-place solve must not duplicate `b`.
//!
//! Each test allocates `b` = 2 slices x (1024 x 262144) f64 = 4 GiB, snapshots
//! one slice for result verification, then solves in place and reports RSS /
//! peak (VmHWM) growth from `/proc/self/status`.
//!
//! Minimal expected results (64 GiB host, OpenBLAS):
//!
//! | test                        | layout   | peak growth | expected behavior                                          |
//! |-----------------------------|----------|-------------|------------------------------------------------------------|
//! | ..._solve_triangular        | row-major | ~60 MiB    | fully in place (TRSM, level-3 BLAS, no copies)             |
//! | ..._solve_general           | row-major | ~1 slice   | in place, but driver_gesv RowMajor transposes b into b_t   |
//! | ..._solve_general_col_major | col-major | < 1 GiB    | no b_t copy; residual growth is OpenBLAS-internal workspace |
//! | ..._solve_general_2d        | col-major | -          | control: same growth without any batching, for comparison  |
//!
//! Peak growth is a report, not an assert: thresholds are unreliable because
//! the backend may allocate workspace of unpredictable size.
//!
//! Run: `RSTSR_DEV=1 cargo test -p rstsr-openblas --test mem_probe_solve -- --ignored --nocapture
//! --test-threads=1`
#![allow(clippy::items_after_test_module)]

use rstsr::prelude::*;
use rstsr_blas_traits::prelude::*;
use std::fs;

fn status_kib(tag: &str) -> i64 {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let field = format!("{tag}:");
    for line in status.lines() {
        if let Some(v) = line.strip_prefix(&field) {
            return v.split_whitespace().next().unwrap().parse().unwrap();
        }
    }
    panic!("{tag} not found");
}

fn gib(kib: f64) -> f64 {
    kib / (1 << 20) as f64
}

fn report(msg: &str) {
    let rss = status_kib("VmRSS") as f64;
    let hwm = status_kib("VmHWM") as f64;
    println!("{msg:<58} RSS = {:7.3} GiB | peak = {:7.3} GiB", gib(rss), gib(hwm));
}

const M: usize = 1024;
const K_RHS: usize = 262144; // columns of RHS per slice; slice = (M, K) = 2 GiB
const BATCH: usize = 2;
// one slice of b: N_RHS * M * 8 bytes = 2 GiB
const SLACK_KIB: f64 = 256.0 * 1024.0; // 256 MiB allowance for workspace/allocator noise

fn fill_b(b: &mut Tensor<f64, DeviceOpenBLAS, IxD>) {
    for (i, v) in b.raw_mut().iter_mut().enumerate() {
        *v = ((i * 2654435761) % 1000) as f64 / 1000.0 + 1.0;
    }
}

#[test]
#[ignore = "RSS probe: needs 8 GiB headroom and explicit run; see module docstring"]
fn probe_rss_inplace_solve_triangular() {
    let mut device = DeviceOpenBLAS::default();
    device.set_default_order(RowMajor);

    // lower-triangular well-conditioned A
    let mut a_data = vec![0.0f64; M * M];
    for i in 0..M {
        a_data[i * M + i] = 4.0 + (i % 7) as f64 * 0.1;
        for j in 0..i {
            a_data[i * M + j] = ((i * 31 + j) % 17) as f64 / 100.0;
        }
    }
    let a = rt::asarray((a_data, [1, M, M].c(), &device));

    report("start");
    let mut b = rt::zeros(([BATCH, M, K_RHS].c(), &device));
    fill_b(&mut b);
    report(&format!("after b ({BATCH} x {K_RHS} x {M} f64 = 4 GiB)"));

    // keep slice 0 for result verification (a 2 GiB copy)
    let keep = b.view().i((0, .., ..)).to_dim::<Ix2>().into_owned();
    let baseline = status_kib("VmRSS");
    report("after verification snapshot (baseline)");

    // in-place batched triangular solve; drop the returned mut handle
    let handle = rt::linalg::solve_triangular((a.view(), b.view_mut(), Lower));
    drop(handle);
    let after = status_kib("VmRSS");
    report("after in-place batched solve_triangular");

    let growth = (after - baseline) as f64;
    assert!(growth < SLACK_KIB, "in-place solve_triangular duplicated b: RSS grew by {:.3} GiB", gib(growth));
    assert!((status_kib("VmHWM") as f64) - (baseline as f64) < SLACK_KIB, "peak memory grew during solve");

    // correctness on slice 0 against the un-batched in-place solve
    let mut expect = keep;
    let a2 = a.i((0, .., ..)).into_dim::<Ix2>();
    drop(rt::linalg::solve_triangular((a2.view(), expect.view_mut(), Lower)));
    let got = b.view().i((0, .., ..)).to_dim::<Ix2>().into_owned();
    assert!(rt::allclose(&expect, &got, Some(1e-10)), "slice 0 result mismatch");
    println!("slice 0 correctness: OK");
    let _ = device;
}

#[test]
#[ignore = "RSS probe: needs 12 GiB headroom and explicit run; see module docstring"]
fn probe_rss_inplace_solve_general() {
    let mut device = DeviceOpenBLAS::default();
    device.set_default_order(RowMajor);

    let mut a_data = vec![0.0f64; M * M];
    for i in 0..M {
        for j in 0..M {
            a_data[i * M + j] = ((i * 7 + j * 13) % 29) as f64 / 50.0;
        }
        a_data[i * M + i] += 8.0;
    }
    let a = rt::asarray((a_data, [1, M, M].c(), &device));

    report("start");
    let mut b = rt::zeros(([BATCH, M, K_RHS].c(), &device));
    fill_b(&mut b);
    let keep = b.view().i((0, .., ..)).to_dim::<Ix2>().into_owned();
    let baseline = status_kib("VmRSS");
    report("after b + verification snapshot (baseline)");

    let handle = rt::linalg::solve_general((a.view(), b.view_mut()));
    drop(handle);
    let after = status_kib("VmRSS");
    report("after in-place batched solve");

    let growth = (after - baseline) as f64;
    // known: LAPACK row-major driver transposes b into a column-major copy
    // (one transient full slice); report instead of assert
    println!("[general] RSS growth: {:.3} GiB (transient copy in driver_gesv RowMajor branch)", gib(growth));

    let mut expect = keep;
    let a2 = a.i((0, .., ..)).into_dim::<Ix2>();
    drop(rt::linalg::solve_general((a2.view(), expect.view_mut())));
    let got = b.view().i((0, .., ..)).to_dim::<Ix2>().into_owned();
    assert!(rt::allclose(&expect, &got, Some(1e-8)), "slice 0 result mismatch");
    println!("slice 0 correctness: OK");
    let _ = device;
}

#[test]
#[ignore = "RSS probe: needs 12 GiB headroom and explicit run; see module docstring"]
fn probe_rss_inplace_solve_general_col_major() {
    let mut device = DeviceOpenBLAS::default();
    device.set_default_order(ColMajor);

    let mut a_data = vec![0.0f64; M * M];
    for i in 0..M {
        for j in 0..M {
            a_data[i * M + j] = ((i * 7 + j * 13) % 29) as f64 / 50.0;
        }
        a_data[i * M + i] += 8.0;
    }
    // col-major convention: inner (matrix) axes are the first two
    let a = rt::asarray((a_data, [M, M, 1].f(), &device));

    report("[colmajor] start");
    let mut b = rt::zeros(([M, K_RHS, BATCH].f(), &device));
    // fill by index math; f-layout: element (i, j, k) at i + j*M + k*M*K
    {
        let raw = b.raw_mut();
        for i in 0..M {
            for j in 0..K_RHS {
                for k in 0..BATCH {
                    raw[i + j * M + k * M * K_RHS] = ((i + j * 7 + k * 13) % 1000) as f64 / 1000.0 + 1.0;
                }
            }
        }
    }
    report("[colmajor] after b (4 GiB)");
    // snapshot slice 0, shape (M, K), f-prefer
    let keep = b.view().i((.., .., 0)).to_dim::<Ix2>().into_owned();
    let baseline = status_kib("VmRSS");
    report("[colmajor] after verification snapshot (baseline)");

    let handle = rt::linalg::solve_general((a.view(), b.view_mut()));
    drop(handle);
    let after = status_kib("VmRSS");
    report("[colmajor] after in-place batched solve_general (col-major b)");

    // peak == RSS here (no row-major b_t copy); residual growth attributed to
    // OpenBLAS-internal workspace (see notes on GESV fallback paths)
    let growth = (after - baseline) as f64;
    println!("[colmajor] RSS growth: {:.3} GiB", gib(growth));

    let mut expect = keep;
    let a2 = a.i((.., .., 0)).into_dim::<Ix2>();
    drop(rt::linalg::solve_general((a2.view(), expect.view_mut())));
    let got = b.view().i((.., .., 0)).to_dim::<Ix2>().into_owned();
    assert!(rt::allclose(&expect, &got, Some(1e-8)), "[colmajor] slice 0 result mismatch");
    println!("[colmajor] slice 0 correctness: OK");
}

#[test]
#[ignore = "RSS probe: needs 4 GiB headroom and explicit run; see module docstring"]
fn probe_rss_solve_general_2d() {
    let device = DeviceOpenBLAS::default();
    let k = K_RHS / 4; // 0.5 GiB b
    let mut a_data = vec![0.0f64; M * M];
    for i in 0..M {
        for j in 0..M {
            a_data[i * M + j] = ((i * 7 + j * 13) % 29) as f64 / 50.0;
        }
        a_data[i * M + i] += 8.0;
    }
    let a = rt::asarray((a_data, [M, M].f(), &device));
    let mut b = rt::zeros(([M, k].f(), &device));
    {
        let raw = b.raw_mut();
        for (i, v) in raw.iter_mut().enumerate().take(M * k) {
            *v = ((i * 7) % 1000) as f64 / 1000.0 + 1.0;
        }
    }
    report("[2d] baseline (b = 2 GiB, f-layout)");
    drop(rt::linalg::solve_general((a.view(), b.view_mut())));
    report("[2d] after in-place 2-D solve_general");
    println!("[2d] fingerprint = {:?}", b.sum());
}

// in-place off-order probes (the stack wrapper and TRSM must not materialize
// an off-device-order mutable operand in the device default order)

#[test]
fn trsm_f64_reversed_rhs_pointer_no_copy() {
    let mut device = DeviceOpenBLAS::default();
    device.set_default_order(ColMajor);
    let (nrow, naux) = (4096usize, 96usize);
    // u_upper is upper triangular in u_t; build upper directly
    // column-major flat sequence: element (i, j) at index j * naux + i
    let u_data: Vec<f64> = (0..naux * naux)
        .map(|k| {
            let (i, j) = (k % naux, k / naux);
            if j > i {
                0.2 + ((i + 2 * j) % 7) as f64 * 0.05
            } else if i == j {
                3.0 + (i % 4) as f64 * 0.1
            } else {
                0.0
            }
        })
        .collect();
    let u = rt::asarray((u_data, [naux, naux].f(), &device)).into_dim::<Ix2>();
    let mut b = rt::asarray((
        (0..nrow * naux).map(|i| ((i * 37) % 101) as f64 / 50.0 - 1.0).collect::<Vec<_>>(),
        [nrow, naux].f(),
        &device,
    ))
    .into_dim::<Ix2>();
    let b0 = b.clone();
    let base_ptr = b.view().as_ptr() as usize;

    // 1. direct f64 TRSM on reversed views: b_t is c_prefer while device is ColMajor
    {
        let res =
            TRSM::default().a(u.t()).b(b.view_mut().into_reverse_axes()).uplo(Lower).build().unwrap().run().unwrap();
        assert!(matches!(res, TensorMutable::Mut(_)), "TRSM must return Mut for c_prefer b_t");
        assert_eq!(res.view().as_ptr() as usize, base_ptr, "TRSM wrote into a different buffer");
    }
    // verify X U = B: b (original [nrow, naux]) now holds X
    assert!(rt::allclose(&(&b % &u), &b0, Some(1e-10)), "direct TRSM residual mismatch");

    // 2. stack-layer blas_impl_solve_triangular_f on the same reversed views
    let mut b2 = b0.clone();
    let b2_ptr = b2.view().as_ptr() as usize;
    let b_t_ref = b2.view_mut().into_reverse_axes().into_dim::<IxD>();
    let out = rstsr_openblas::linalg_auto_impl::solve_triangular::blas_impl_solve_triangular_f(
        u.t().view().to_dyn(),
        TensorReference::from(b_t_ref),
        Some(Lower),
    )
    .unwrap();
    assert!(matches!(out, TensorMutable::Mut(_)), "solve_triangular stack wrapper must return Mut");
    assert_eq!(out.view().as_ptr() as usize, b2_ptr, "solve_triangular stack wrapper allocated a work buffer");
    drop(out);
    assert!(rt::allclose(&(&b2 % &u), &b0, Some(1e-10)), "solve_triangular residual mismatch");
}

#[test]
fn group_ab_blas_impl_off_order_mut_returns_mut_view() {
    use rstsr_openblas::linalg_auto_impl as la;
    let mut device = DeviceOpenBLAS::default();
    device.set_default_order(ColMajor);
    let n = 12usize;
    // symmetric diagonally dominant a in c_prefer layout on a ColMajor device
    let mut a_data = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a_data[i * n + j] = if i == j { 6.0 + i as f64 } else { 0.1 * ((i + j) % 5) as f64 };
        }
    }
    let a_c = rt::asarray((a_data.clone(), [n, n].c(), &device)).into_dim::<Ix2>();
    assert!(a_c.c_prefer() && !a_c.f_prefer());

    let mut m1 = a_c.clone();
    let ptr1 = m1.view().as_ptr() as usize;
    let mv1 = m1.view_mut().into_dim::<IxD>();
    let r1 = la::inv::blas_impl_inv_f(mv1.into()).unwrap();
    assert!(matches!(r1, TensorMutable::Mut(_)) && r1.view().as_ptr() as usize == ptr1, "inv copied off-order a");
    drop(r1);

    let mut m2 = a_c.clone();
    let ptr2 = m2.view().as_ptr() as usize;
    let mv2 = m2.view_mut().into_dim::<IxD>();
    let r2 = la::cholesky::blas_impl_cholesky_f(mv2.into(), Some(Lower)).unwrap();
    assert!(matches!(r2, TensorMutable::Mut(_)) && r2.view().as_ptr() as usize == ptr2, "cholesky copied off-order a");
    drop(r2);

    let mut m3 = a_c.clone();
    let ptr3 = m3.view().as_ptr() as usize;
    let mv3 = m3.view_mut().into_dim::<IxD>();
    let (r3, _) = la::cho_factor::blas_impl_cho_factor_f(mv3.into(), Some(Lower)).unwrap();
    assert!(
        matches!(r3, TensorMutable::Mut(_)) && r3.view().as_ptr() as usize == ptr3,
        "cho_factor copied off-order a"
    );
    drop(r3);

    let mut m4 = a_c.clone();
    let ptr4 = m4.view().as_ptr() as usize;
    let mv4 = m4.view_mut().into_dim::<IxD>();
    let (r4, _piv) = la::lu_factor::blas_impl_lu_factor_f(mv4.into()).unwrap();
    assert!(matches!(r4, TensorMutable::Mut(_)) && r4.view().as_ptr() as usize == ptr4, "lu_factor copied off-order a");
    drop(r4);

    let mut m5 = a_c.clone();
    let ptr5 = m5.view().as_ptr() as usize;
    let mv5 = m5.view_mut().into_dim::<IxD>();
    let (_w, r5) = la::eigh::blas_impl_eigh_f(mv5.into(), Lower).unwrap();
    assert!(matches!(r5, TensorMutable::Mut(_)) && r5.view().as_ptr() as usize == ptr5, "eigh copied off-order a");
    drop(r5);
}

#[test]
#[ignore = "RSS measurement probe (manual): run with --ignored --nocapture --test-threads=1"]
fn probe_rss_solve_triangular_off_order_rhs() {
    if !std::path::Path::new("/proc/self/status").exists() {
        return; // Linux-only VmRSS/VmHWM probe
    }
    let mut device = DeviceOpenBLAS::default();
    device.set_default_order(ColMajor);
    let (nrow, naux) = (32768usize, 512usize); // b = 128 MiB f64
    let u_data: Vec<f64> = (0..naux * naux)
        .map(|k| {
            let (i, j) = (k % naux, k / naux);
            if j > i {
                0.02 * ((i + j) % 5) as f64
            } else if i == j {
                5.0 + (i % 7) as f64 * 0.1
            } else {
                0.0
            }
        })
        .collect();
    let u = rt::asarray((u_data, [naux, naux].f(), &device)).into_dim::<Ix2>();

    let mut b = rt::zeros(([nrow, naux].f(), &device)).into_dim::<Ix2>();
    for (i, v) in b.raw_mut().iter_mut().enumerate() {
        *v = ((i * 13) % 97) as f64 * 0.01;
    }
    // keep first 8 rows of b for post-solve X U = B verification (tiny)
    let b_rows0 = b.view().i((0..8, ..)).into_dim::<Ix2>().into_owned();

    let baseline_rss = status_kib("VmRSS");
    let baseline_hwm = status_kib("VmHWM");
    {
        let b_t = b.view_mut().into_reverse_axes(); // c_prefer [naux, nrow]
        rt::linalg::solve_triangular((u.t(), b_t, Lower));
    }
    let hwm_growth = status_kib("VmHWM") - baseline_hwm;
    let rss_growth = status_kib("VmRSS") - baseline_rss;
    println!(
        "off-order RHS (b = 128 MiB): RSS growth = {:.1} MiB, peak HWM growth = {:.1} MiB",
        rss_growth as f64 / 1024.0,
        hwm_growth as f64 / 1024.0
    );
    assert!(hwm_growth < 64 * 1024, "peak RSS grew by {:.1} MiB (whole-b copy suspected)", hwm_growth as f64 / 1024.0);

    let got_rows = b.view().i((0..8, ..)).into_dim::<Ix2>().into_owned();
    assert!(rt::allclose(&(&got_rows % &u), &b_rows0, Some(1e-10)), "first rows of b failed X U = B");
}

#[test]
fn mutable_stride_zero_batch_group_bc_a_rejected_read_only_ok() {
    let device = DeviceOpenBLAS::default(); // RowMajor
    let m = 16usize;
    let base: Tensor<f64, _, IxD> = rt::asarray((
        (0..m * m)
            .map(|idx| {
                let (i, j) = (idx / m, idx % m);
                if i == j {
                    3.0
                } else if i > j {
                    0.1
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>(),
        [1usize, m, m].c(),
        &device,
    ))
    .into_dim::<IxD>();
    let mut a_bcast = base.clone().into_dim::<Ix3>().into_broadcast([4, m, m]);
    assert!(a_bcast.view().stride()[0] == 0);

    // Group C (stack_for_each_ref) and Group B (converted_stack) mutable paths reject stride-0
    // batch
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rt::linalg::det(a_bcast.view_mut());
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rt::linalg::inv(a_bcast.view_mut());
    }))
    .is_err());

    // read-only slices of the same layout still solve correctly
    let dets = rt::linalg::det(a_bcast.view());
    let d0 = rt::linalg::det(base.i((0, .., ..)));
    for b in 0..4 {
        assert!((dets.i(b).to_scalar() - d0.to_scalar()).abs() < 1e-12);
    }
}

#[test]
#[ignore = "RSS measurement probe (manual): run with --ignored --nocapture --test-threads=1"]
fn probe_rss_group_c_det_off_order_stack() {
    if !cfg!(target_os = "linux") {
        return; // Linux-only VmRSS/VmHWM probe
    }
    let device = DeviceOpenBLAS::default(); // RowMajor default order
    let (n, batch) = (512usize, 128usize); // a = 256 MiB, 2-D slices f_prefer (off-order)
    let layout = Layout::new([batch, n, n], [(n * n) as isize, 1, n as isize], 0).unwrap();
    let mut data = vec![0.0f64; batch * n * n];
    for b in 0..batch {
        for j in 0..n {
            for i in 0..n {
                let off = b * n * n + j * n + i;
                data[off] =
                    if i == j { 1.0 + (i % 5) as f64 * 0.01 } else { ((b * 7 + i * 13 + j * 31) % 97) as f64 * 0.0002 };
            }
        }
    }
    let a = rt::asarray((data, layout, &device));
    let slice0 = a.view().i((0, .., ..)).into_dim::<Ix2>().into_owned();
    assert!(slice0.f_contig() && !slice0.c_contig(), "probe slices must be off-order on a RowMajor device");

    let baseline_hwm = status_kib("VmHWM");
    let dets = rt::linalg::det(a.view());
    let hwm_growth = status_kib("VmHWM") - baseline_hwm;
    println!("group C off-order stack det (a = 256 MiB): peak HWM growth = {:.1} MiB", hwm_growth as f64 / 1024.0);
    assert!(
        hwm_growth < 64 * 1024,
        "peak RSS grew by {:.1} MiB (whole-stack copy suspected)",
        hwm_growth as f64 / 1024.0
    );

    for b in [0usize, 37, 127] {
        let m = a.view().i((b, .., ..)).into_dim::<Ix2>().into_owned();
        let d_ref: f64 = rt::linalg::det(m.view()).to_scalar();
        let d_got: f64 = dets.i(b).to_scalar();
        assert!((d_got - d_ref).abs() <= d_ref.abs().max(1.0) * 1e-12, "det mismatch at slice {b}: {d_got} vs {d_ref}");
    }
}

#[test]
#[ignore = "large RSS probe: issue-scale 0.78 GiB RHS; run explicitly with --ignored --nocapture --test-threads=1"]
fn probe_rss_solve_triangular_issue_scale() {
    let mut device = DeviceOpenBLAS::default();
    device.set_default_order(ColMajor);
    let (nrow, naux) = (92665usize, 1130usize);
    let u_data: Vec<f64> = (0..naux * naux)
        .map(|k| {
            let (i, j) = (k % naux, k / naux);
            if j > i {
                0.01 * ((i + j) % 7) as f64
            } else if i == j {
                8.0 + (i % 13) as f64 * 0.05
            } else {
                0.0
            }
        })
        .collect();
    let u = rt::asarray((u_data, [naux, naux].f(), &device)).into_dim::<Ix2>();

    report("[issue-scale] start");
    let mut b = rt::zeros(([nrow, naux].f(), &device)).into_dim::<Ix2>();
    for (i, v) in b.raw_mut().iter_mut().enumerate() {
        *v = ((i * 13) % 97) as f64 * 0.01;
    }
    let b_rows0 = b.view().i((0..4, ..)).into_dim::<Ix2>().into_owned();
    report("[issue-scale] after b allocated (0.78 GiB)");
    let baseline_hwm = status_kib("VmHWM");
    let baseline_rss = status_kib("VmRSS");
    let t0 = std::time::Instant::now();
    {
        let b_t = b.view_mut().into_reverse_axes();
        rt::linalg::solve_triangular((u.t(), b_t, Lower));
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let hwm_growth = status_kib("VmHWM") - baseline_hwm;
    let rss_growth = status_kib("VmRSS") - baseline_rss;
    println!(
        "[issue-scale] solve wall = {:.3} s | RSS delta = {:+.1} MiB | VmHWM growth = {:+.1} MiB",
        elapsed,
        rss_growth as f64 / 1024.0,
        hwm_growth as f64 / 1024.0
    );
    let got_rows = b.view().i((0..4, ..)).into_dim::<Ix2>().into_owned();
    assert!(rt::allclose(&(&got_rows % &u), &b_rows0, Some(1e-8)), "issue-scale first rows failed X U = B");
}
