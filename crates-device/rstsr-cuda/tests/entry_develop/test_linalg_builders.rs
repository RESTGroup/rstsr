//! The linalg builder twins on hardware, validated by construction (the
//! LAPACK test-suite model): the factor must reproduce `A` in the factored
//! triangle, the solve must recover a chosen `X` from `B = op(A)·X`, and the
//! eigensolvers must meet the residual and normalization oracles. Both
//! storage orders, both triangles/sides, every `itype`, and the info contract
//! (NaN poison by default, an error under `linalg_check_info`).

use crate::backend::dtype::CudaDType;
use crate::backend::linalg::blas3::trsm::{TRSM, ZTRSM};
use crate::backend::linalg::lapack_eig::geev::GEEV;
use crate::backend::linalg::lapack_qr::geqrf::{DGEQRF, ZGEQRF};
use crate::backend::linalg::lapack_qr::orgqr::{DORGQR, ZORGQR};
use crate::backend::linalg::lapack_solve::potrf::POTRF;
use crate::backend::linalg::lapack_svd::gesvd::{DGESVD, ZGESVD};
use crate::backend::linalg::{poisoned_f, LinalgPoison};
use crate::backend::prelude_dev::*;
use num::{Complex, One, Zero};
use rstsr::prelude::*;

use crate::host_nd;

/// A logical matrix (nested rows) uploaded in the asked storage order.
fn upload<T: CudaDType>(logical: &[Vec<T>], order: FlagOrder, dev: &DeviceCuda) -> Tensor<T, DeviceCuda, Ix2> {
    let (rows, cols) = (logical.len(), logical[0].len());
    let layout = match order {
        RowMajor => [rows, cols].c(),
        ColMajor => [rows, cols].f(),
    };
    let data: Vec<T> = (0..rows * cols)
        .map(|p| match order {
            RowMajor => logical[p / cols][p % cols],
            ColMajor => logical[p % rows][p / rows],
        })
        .collect();
    rt::asarray((data, layout, dev)).into_dim::<Ix2>()
}

/// The identity matrix in the asked storage order.
fn eye<T: CudaDType + Zero + One>(n: usize, order: FlagOrder, dev: &DeviceCuda) -> Tensor<T, DeviceCuda, Ix2> {
    let rows: Vec<Vec<T>> =
        (0..n).map(|i| (0..n).map(|j| if i == j { T::one() } else { T::zero() }).collect()).collect();
    upload(&rows, order, dev)
}

/// An SPD matrix on the device in the asked order: `A = Mᵀ·M + n·I`.
fn spd_f64(dev: &DeviceCuda, n: usize, order: FlagOrder) -> Tensor<f64, DeviceCuda, Ix2> {
    let m: Vec<f64> = (0..n * n).map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.5).collect();
    let m = rt::asarray((m, [n, n].c(), dev)).into_dim::<Ix2>();
    let a = rt::matmul(m.view().into_reverse_axes(), m.view()) + eye(n, order, dev) * (n as f64);
    a.into_contig(order).into_dim::<Ix2>()
}

/// An indefinite matrix `diag(1, …, 1, -1)`: the leading minor of order `n`
/// is negative, so `potrf` fails with `info = n`.
fn indefinite_f64(dev: &DeviceCuda, n: usize) -> Tensor<f64, DeviceCuda, Ix2> {
    let d: Vec<f64> = (0..n * n)
        .map(|i| match i % (n + 1) {
            0 if i / (n + 1) + 1 == n => -1.0,
            0 => 1.0,
            _ => 0.0,
        })
        .collect();
    rt::asarray((d, [n, n].c(), dev)).into_dim::<Ix2>()
}

/// The `trsm` oracles' lower, well-conditioned matrix `A`.
fn trsm_a(i: usize, j: usize) -> f64 {
    if i < j {
        0.0
    } else if i == j {
        3.0
    } else {
        ((i * 5 + j * 3) % 7) as f64 / 20.0
    }
}

/// The `trsm` oracles' chosen solution `X`.
fn trsm_x(i: usize, j: usize) -> f64 {
    1.0 + ((i * 3 + j) % 5) as f64 / 2.0
}

/// `A` and `B = A·X` (`k` columns) as nested rows: the left-sided system.
fn lower_system(n: usize, k: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let a_mat = (0..n).map(|i| (0..n).map(|j| trsm_a(i, j)).collect()).collect();
    let b_mat = (0..n).map(|i| (0..k).map(|j| (0..n).map(|p| trsm_a(i, p) * trsm_x(p, j)).sum()).collect()).collect();
    (a_mat, b_mat)
}

#[test]
fn potrf_reconstructs_both_orders_and_triangles() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 12;
    for order in [RowMajor, ColMajor] {
        for uplo in [Lower, Upper] {
            let a = spd_f64(&dev, n, order);
            let a_host = host_nd(&a);
            // immutable input: factored from a copy
            let f = POTRF::default().a(a.view()).uplo(uplo).build().unwrap().run().unwrap();
            let f_host = host_nd(&f.view());
            // reconstruction in the factored triangle only (the other is garbage)
            let mut max_err = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let v = match (uplo, i >= j) {
                        (Lower, true) => (0..=j).map(|k| f_host[i * n + k] * f_host[j * n + k]).sum::<f64>(),
                        (Upper, false) => (0..=i).map(|k| f_host[k * n + i] * f_host[k * n + j]).sum::<f64>(),
                        _ => continue,
                    };
                    max_err = max_err.max((v - a_host[i * n + j]).abs());
                }
            }
            assert!(max_err < 1e-10, "potrf {order:?} {uplo:?}: reconstruction error {max_err}");
        }
    }
}

#[test]
fn trsm_solves_both_orders_and_sides() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 10;
    let k = 4;
    // construction oracle: the lower A and the chosen X of `trsm_a` / `trsm_x`
    let a_mat: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| trsm_a(i, j)).collect()).collect();
    for order_a in [RowMajor, ColMajor] {
        for order_b in [RowMajor, ColMajor] {
            for trans in [NoTrans, Trans] {
                for side in [Left, Right] {
                    let (rows_b, cols_b) = match side {
                        Left => (n, k),
                        Right => (k, n),
                    };
                    // B = op(A) · X (left) or X · op(A) (right)
                    let b_mat: Vec<Vec<f64>> = (0..rows_b)
                        .map(|i| {
                            (0..cols_b)
                                .map(|j| match (side, trans) {
                                    (Left, NoTrans) => (0..n).map(|p| trsm_a(i, p) * trsm_x(p, j)).sum(),
                                    (Left, Trans) => (0..n).map(|p| trsm_a(p, i) * trsm_x(p, j)).sum(),
                                    (Right, NoTrans) => (0..n).map(|p| trsm_x(i, p) * trsm_a(p, j)).sum(),
                                    (Right, Trans) => (0..n).map(|p| trsm_x(i, p) * trsm_a(j, p)).sum(),
                                    _ => unreachable!(),
                                })
                                .collect()
                        })
                        .collect();
                    let a_dev = upload(&a_mat, order_a, &dev);
                    let b_dev = upload(&b_mat, order_b, &dev);
                    let x_got = TRSM::default()
                        .a(a_dev.view())
                        .b(b_dev.view())
                        .transa(trans)
                        .side(side)
                        .uplo(Lower)
                        .build()
                        .unwrap()
                        .run()
                        .unwrap();
                    let x_host = host_nd(&x_got.view());
                    let mut max_err = 0.0f64;
                    for i in 0..rows_b {
                        for j in 0..cols_b {
                            max_err = max_err.max((x_host[i * cols_b + j] - trsm_x(i, j)).abs());
                        }
                    }
                    assert!(max_err < 1e-10, "trsm a={order_a:?} b={order_b:?} {trans:?} {side:?}: residual {max_err}");
                }
            }
        }
    }
}

#[test]
fn trsm_conj_trans_complex_both_orders() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 8;
    let k = 3;
    let c = |re: f64, im: f64| Complex::new(re, im);
    // construction oracle: B = Aᴴ · X with a lower complex A
    let a = |i: usize, j: usize| {
        if i < j {
            Complex::zero()
        } else if i == j {
            c(3.0, 0.0)
        } else {
            c(((i * 5 + j * 3) % 7) as f64 / 20.0, ((i * 3 + j) % 5) as f64 / 25.0)
        }
    };
    let x = |i: usize, j: usize| c(1.0 + ((i * 3 + j) % 5) as f64 / 2.0, ((i + j) % 3) as f64 / 3.0);
    let a_mat: Vec<Vec<Complex<f64>>> = (0..n).map(|i| (0..n).map(|j| a(i, j)).collect()).collect();
    let b_mat: Vec<Vec<Complex<f64>>> =
        (0..n).map(|i| (0..k).map(|j| (0..n).map(|p| a(p, i).conj() * x(p, j)).sum()).collect()).collect();
    for order_a in [RowMajor, ColMajor] {
        for order_b in [RowMajor, ColMajor] {
            let a_dev = upload(&a_mat, order_a, &dev);
            let b_dev = upload(&b_mat, order_b, &dev);
            let x_got = ZTRSM::default()
                .a(a_dev.view())
                .b(b_dev.view())
                .transa(ConjTrans)
                .uplo(Lower)
                .build()
                .unwrap()
                .run()
                .unwrap();
            let x_host = host_nd(&x_got.view());
            let mut max_err = 0.0f64;
            for i in 0..n {
                for j in 0..k {
                    max_err = max_err.max((x_host[i * k + j] - x(i, j)).norm());
                }
            }
            assert!(max_err < 1e-10, "trsm ConjTrans a={order_a:?} b={order_b:?}: residual {max_err}");
        }
    }
}

#[test]
fn potrf_info_contract_poison_then_check() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 6;
    assert!(poisoned_f(&dev).unwrap().is_none(), "a clean stream reports no failure");
    // default policy: no sync; the failed slice is NaN-poisoned, the failure recorded
    let a = indefinite_f64(&dev, n);
    let f = POTRF::default().a(a.view()).uplo(Lower).build().unwrap().run().unwrap();
    assert!(host_nd(&f.view()).iter().all(|v| v.is_nan()), "the failed slice must be NaN-poisoned");
    let poison: LinalgPoison = poisoned_f(&dev).unwrap().expect("the failure must be recorded");
    assert_eq!((poison.routine, poison.slice), ("Lapack POTRF", 0));
    assert!(poison.info > 0, "a non-PD leading minor reports info > 0, got {}", poison.info);
    assert!(poisoned_f(&dev).unwrap().is_none(), "the query clears the record");
    // check-info policy: the same failure is raised instead
    let mut flags = dev.flags();
    flags.linalg_check_info = true;
    let dev_ci = dev.clone().with_flags(flags);
    let a = indefinite_f64(&dev_ci, n);
    let err =
        POTRF::default().a(a.view()).uplo(Lower).build().unwrap().run().err().expect("the failure must be raised");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "expected InvalidValue: {err:?}");
    let a = spd_f64(&dev_ci, 8, RowMajor);
    POTRF::default().a(a.view()).uplo(Lower).build().unwrap().run().unwrap();
    assert!(poisoned_f(&dev_ci).unwrap().is_none(), "the check-info path leaves the slot clean");
}

#[test]
fn potrf_f32_and_complex() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 8;
    // f32
    let m: Vec<f32> = (0..n * n).map(|i| ((i * 7 + 3) % 11) as f32 / 11.0 - 0.5).collect();
    let m = rt::asarray((m, [n, n].c(), &dev)).into_dim::<Ix2>();
    let a = rt::matmul(m.view().into_reverse_axes(), m.view()) + eye(n, RowMajor, &dev) * (n as f32);
    let f = POTRF::default().a(a.view()).uplo(Lower).build().unwrap().run().unwrap();
    let (f_host, a_host) = (host_nd(&f.view()), host_nd(&a));
    let mut max_err = 0.0f32;
    for i in 0..n {
        for j in 0..=i {
            let v = (0..=j).map(|k| f_host[i * n + k] * f_host[j * n + k]).sum::<f32>();
            max_err = max_err.max((v - a_host[i * n + j]).abs());
        }
    }
    assert!(max_err < 1e-4, "potrf f32: {max_err}");
    // c64 (Hermitian): A = Mᴴ·M + n·I with a complex M
    let mc: Vec<Complex<f64>> =
        (0..n * n).map(|i| Complex::new(((i * 7) % 11) as f64 / 11.0 - 0.5, ((i * 3) % 7) as f64 / 7.0)).collect();
    let mc = rt::asarray((mc, [n, n].c(), &dev)).into_dim::<Ix2>();
    let ac = rt::matmul(mc.view().into_reverse_axes().conj(), mc.view());
    let ac = ac + eye::<Complex<f64>>(n, RowMajor, &dev) * Complex::from(n as f64);
    let fc = POTRF::default().a(ac.view()).uplo(Lower).build().unwrap().run().unwrap();
    let (fc_host, ac_host) = (host_nd(&fc.view()), host_nd(&ac));
    let mut max_err = 0.0f64;
    for i in 0..n {
        for j in 0..=i {
            // (L · Lᴴ)_ij = sum_k L_ik conj(L_jk)
            let v = (0..=j).map(|k| fc_host[i * n + k] * fc_host[j * n + k].conj()).sum::<Complex<f64>>();
            max_err = max_err.max((v - ac_host[i * n + j]).norm());
        }
    }
    assert!(max_err < 1e-10, "potrf c64: {max_err}");
}

/// A mutable input takes the CPU's write-back path: in place when already in
/// the branch order (a strided input would go through a work buffer copied
/// back, as on the CPU).
#[test]
fn builders_write_back_mutable_inputs() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 10;
    let k = 4;
    let (a_mat, b_mat) = lower_system(n, k);
    for order in [RowMajor, ColMajor] {
        let mut af = spd_f64(&dev, n, order);
        let a_host = host_nd(&af);
        POTRF::default().a(af.view_mut()).uplo(Lower).build().unwrap().run().unwrap();
        let f_host = host_nd(&af.view());
        let mut max_err = 0.0f64;
        for i in 0..n {
            for j in 0..=i {
                let v = (0..=j).map(|q| f_host[i * n + q] * f_host[j * n + q]).sum::<f64>();
                max_err = max_err.max((v - a_host[i * n + j]).abs());
            }
        }
        assert!(max_err < 1e-10, "potrf into a mutable {order:?} input: {max_err}");

        let a_dev = upload(&a_mat, order, &dev);
        let mut b = upload(&b_mat, order, &dev);
        TRSM::default().a(a_dev.view()).b(b.view_mut()).uplo(Lower).build().unwrap().run().unwrap();
        let x_host = host_nd(&b.view());
        let mut max_err = 0.0f64;
        for i in 0..n {
            for j in 0..k {
                max_err = max_err.max((x_host[i * k + j] - trsm_x(i, j)).abs());
            }
        }
        assert!(max_err < 1e-10, "trsm into a mutable {order:?} b: {max_err}");
    }
}

/// The allocation witness: a result owns what the CPU's result owns —
/// nothing for a zero-copy cell (0), one buffer for a clone cell (1). The
/// counter is the live-buffer count, so results are read alive; the per-call
/// driver workspace and info slot do not survive `run` and are outside the
/// claim. The counter is process-global: run with `--test-threads=1`.
#[cfg(feature = "alloc_trace")]
#[test]
fn builders_own_what_the_cpu_result_owns() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 10;
    let k = 4;
    let (a_mat, b_mat) = lower_system(n, k);
    let a_dev = upload(&a_mat, ColMajor, &dev);
    // trsm: the result borrows a mutable b in the branch order, owns one copy otherwise
    let mut b_dev = upload(&b_mat, ColMajor, &dev);
    witness!(
        0,
        "trsm, mutable col-major b: zero copy",
        TRSM::default().a(a_dev.view()).b(b_dev.view_mut()).uplo(Lower).build().unwrap().run().unwrap()
    );
    let b_dev = upload(&b_mat, ColMajor, &dev);
    witness!(
        1,
        "trsm, immutable b: one copy",
        TRSM::default().a(a_dev.view()).b(b_dev.view()).uplo(Lower).build().unwrap().run().unwrap()
    );
    // warm-up: the first poison-mode call creates the stream's poison slot
    // (one per stream, it lives with the stream — outside the per-call claim)
    drop(POTRF::default().a(spd_f64(&dev, n, ColMajor).view()).uplo(Lower).build().unwrap().run().unwrap());
    // potrf: the same two cells
    let mut af = spd_f64(&dev, n, ColMajor);
    witness!(
        0,
        "potrf, mutable col-major a: zero copy",
        POTRF::default().a(af.view_mut()).uplo(Lower).build().unwrap().run().unwrap()
    );
    let a_im = spd_f64(&dev, n, ColMajor);
    witness!(
        1,
        "potrf, immutable a: one copy",
        POTRF::default().a(a_im.view()).uplo(Lower).build().unwrap().run().unwrap()
    );
}

/// A failed allocation counts nothing: the witness is the live-buffer count.
#[cfg(feature = "alloc_trace")]
#[test]
fn failed_allocation_leaves_the_witness_unchanged() {
    require_device!();
    let dev = DeviceCuda::default();
    let before = crate::backend::buffer::alloc_trace_delta();
    let refused = crate::backend::buffer::CudaBuffer::<f64>::new_f(dev.stream(), usize::MAX);
    assert!(refused.is_err(), "a length past the address space is refused");
    assert_eq!(crate::backend::buffer::alloc_trace_delta(), before, "a refused allocation leaves no live buffer");
}

/* #region the svd builder (gesvd) */

/// `A = U diag(S) Vt` with orthonormal factors: a tall, a wide and a square
/// operand, both storage orders, both device orders, both `full_matrices`
/// settings. The wide operand is the arm the device's `Xgesvd` cannot take on
/// its own (it refuses `m < n`), so the driver factors its conjugate transpose.
#[test]
fn gesvd_reconstructs_every_shape_and_order() {
    require_device!();
    let mut dev = DeviceCuda::new(0);
    for order in [RowMajor, ColMajor] {
        dev.set_default_order(order);
        for (m, n) in [(7usize, 4usize), (4, 7), (5, 5)] {
            let k = m.min(n);
            let rows: Vec<Vec<f64>> =
                (0..m).map(|i| (0..n).map(|j| ((i * 7 + j * 3 + i * j) % 11) as f64 - 5.0).collect()).collect();
            for storage in [RowMajor, ColMajor] {
                let a = upload(&rows, storage, &dev);
                let a_ref = a.clone();
                for full in [false, true] {
                    let at = format!("{m}x{n}, {order:?}/{storage:?}, full={full}");
                    let (s, u, vt, superb) =
                        DGESVD::default().a(a.view()).full_matrices(full).build().unwrap().run().unwrap();
                    let (u, vt) = (u.expect("compute_uv"), vt.expect("compute_uv"));
                    assert_eq!(s.shape(), &[k], "s shape, {at}");
                    assert_eq!(superb.shape(), &[k.saturating_sub(1)], "superb shape, {at}");
                    let s_host = host_nd(&s.view());
                    assert!(s_host.windows(2).all(|w| w[0] >= w[1]), "s descending, {at}: {s_host:?}");
                    assert!(s_host.iter().all(|&x| x >= 0.0), "s nonnegative, {at}");
                    let (ucols, vtrows) = if full { (m, n) } else { (k, k) };
                    assert_eq!(u.view().shape(), &[m, ucols], "U shape, {at}");
                    assert_eq!(vt.view().shape(), &[vtrows, n], "Vt shape, {at}");
                    let rebuild = rt::matmul(rt::matmul(u.view().i((.., ..k)), rt::diag(&s)), vt.view().i((..k, ..)));
                    assert!(rt::allclose(rebuild, a_ref.view(), Some(1e-11)), "A = U S Vt, {at}");
                    let gram_u = rt::matmul(u.view().t(), u.view());
                    let eye_u: Tensor<f64, DeviceCuda, Ix2> = eye(ucols, order, &dev);
                    assert!(rt::allclose(gram_u, eye_u.view(), Some(1e-11)), "U^T U = I, {at}");
                    let gram_v = rt::matmul(vt.view(), vt.view().t());
                    let eye_v: Tensor<f64, DeviceCuda, Ix2> = eye(vtrows, order, &dev);
                    assert!(rt::allclose(gram_v, eye_v.view(), Some(1e-11)), "Vt Vt^T = I, {at}");
                }
                // the factor call copies an immutable operand
                assert_eq!(host_nd(&a.view()), host_nd(&a_ref.view()), "immutable a untouched, {order:?}/{storage:?}");
            }
        }
    }
    dev.set_default_order(RowMajor);
}

/// The complex pair: `A = U diag(S) V^H`, checked on the conjugate transpose
/// (the one a wide operand's factors are relayed through).
#[test]
fn gesvd_complex_reconstructs() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let (m, n) = (3usize, 5usize);
    let k = m.min(n);
    let rows: Vec<Vec<Complex<f64>>> = (0..m)
        .map(|i| (0..n).map(|j| Complex::new(((i * 5 + j) % 7) as f64 - 3.0, ((i + j * 3) % 5) as f64 - 2.0)).collect())
        .collect();
    for storage in [RowMajor, ColMajor] {
        let a = upload(&rows, storage, &dev);
        let a_ref = a.clone();
        let (s, u, vt, _) = ZGESVD::default().a(a.view()).full_matrices(false).build().unwrap().run().unwrap();
        let (u, vt) = (u.expect("compute_uv"), vt.expect("compute_uv"));
        let at = format!("complex {m}x{n}, {storage:?}");
        assert_eq!(u.view().shape(), &[m, k], "U shape, {at}");
        assert_eq!(vt.view().shape(), &[k, n], "Vt shape, {at}");
        let rebuild = rt::matmul(rt::matmul(u.view(), rt::diag(&s)), vt.view());
        assert!(rt::allclose(rebuild, a_ref.view(), Some(1e-11)), "A = U S V^H, {at}");
        let gram_u = rt::matmul(u.view().t().conj(), u.view());
        let eye_k: Tensor<Complex<f64>, DeviceCuda, Ix2> = eye(k, RowMajor, &dev);
        assert!(rt::allclose(gram_u, eye_k.view(), Some(1e-11)), "U^H U = I, {at}");
        let gram_v = rt::matmul(vt.view(), vt.view().t().conj());
        assert!(rt::allclose(gram_v, eye_k.view(), Some(1e-11)), "Vt Vt^H = I, {at}");
    }
}

/// `compute_uv = false` returns the values only, and they agree with the
/// factorized call's.
#[test]
fn gesvd_values_only_agrees_with_the_factors() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let rows: Vec<Vec<f64>> = (0..6).map(|i| (0..4).map(|j| ((i * 3 + j * 5) % 13) as f64 - 6.0).collect()).collect();
    let a = upload(&rows, ColMajor, &dev);
    let (s, u, vt, superb) = DGESVD::default().a(a.view()).compute_uv(false).build().unwrap().run().unwrap();
    assert!(u.is_none() && vt.is_none(), "no factors without compute_uv");
    assert_eq!(s.shape(), &[4], "one value per column");
    assert_eq!(superb.shape(), &[3], "minmn - 1");
    let (s2, ..) = DGESVD::default().a(a.view()).build().unwrap().run().unwrap();
    assert!(
        rt::allclose(s.view(), s2.view(), Some(1e-14)),
        "the same values either way: {:?} vs {:?}",
        host_nd(&s.view()),
        host_nd(&s2.view())
    );
}

/// What the builder's result owns: `s`, the factors and the zero-filled
/// `superb` slot.
#[cfg(feature = "alloc_trace")]
#[test]
fn gesvd_owns_what_the_cpu_result_owns() {
    require_device!();
    let dev = DeviceCuda::default();
    let rows: Vec<Vec<f64>> = (0..6).map(|i| (0..4).map(|j| ((i * 5 + j * 2) % 9) as f64 - 4.0).collect()).collect();
    // warm-up: the first poison-mode call creates the stream's poison slot
    drop(DGESVD::default().a(upload(&rows, ColMajor, &dev).view()).build().unwrap().run().unwrap());
    let a = upload(&rows, ColMajor, &dev);
    witness!(
        4,
        "gesvd, immutable a: s + u + vt + superb",
        DGESVD::default().a(a.view()).build().unwrap().run().unwrap()
    );
    let a = upload(&rows, ColMajor, &dev);
    witness!(
        2,
        "gesvd, values only: s + superb",
        DGESVD::default().a(a.view()).compute_uv(false).build().unwrap().run().unwrap()
    );
}

/* #region the eigh builders (syevd / sygvd) */

use crate::backend::linalg::lapack_eigh::syevd::{SSYEVD, SYEVD, ZHEEVD};
use crate::backend::linalg::lapack_eigh::sygvd::{SYGVD, ZHEGVD};

/// The host residual checks are written once in `Complex<f64>`: a real result
/// embeds with a zero imaginary part.
trait ToC64 {
    fn to_c64(self) -> Complex<f64>;
}
impl ToC64 for f64 {
    fn to_c64(self) -> Complex<f64> {
        Complex::new(self, 0.0)
    }
}
impl ToC64 for f32 {
    fn to_c64(self) -> Complex<f64> {
        Complex::new(self as f64, 0.0)
    }
}
impl ToC64 for Complex<f64> {
    fn to_c64(self) -> Complex<f64> {
        self
    }
}
impl ToC64 for Complex<f32> {
    fn to_c64(self) -> Complex<f64> {
        Complex::new(self.re as f64, self.im as f64)
    }
}

/// A symmetric (real) or Hermitian (complex) matrix in the asked order.
fn sym_f64(dev: &DeviceCuda, n: usize, order: FlagOrder) -> Tensor<f64, DeviceCuda, Ix2> {
    let m: Vec<f64> = (0..n * n).map(|k| ((k * 7 + 3) % 13) as f64 / 13.0 - 0.5).collect();
    let m = rt::asarray((m, [n, n].c(), dev)).into_dim::<Ix2>();
    let a = rt::matmul(m.view().into_reverse_axes(), m.view());
    a.into_contig(order).into_dim::<Ix2>()
}

fn herm_c64(dev: &DeviceCuda, n: usize, order: FlagOrder) -> Tensor<Complex<f64>, DeviceCuda, Ix2> {
    let m: Vec<Complex<f64>> = (0..n * n)
        .map(|k| Complex::new(((k * 7 + 3) % 13) as f64 / 13.0 - 0.5, ((k * 5 + 1) % 11) as f64 / 11.0 - 0.5))
        .collect();
    let m = rt::asarray((m, [n, n].c(), dev)).into_dim::<Ix2>();
    let a = rt::matmul(m.view().into_reverse_axes().conj(), m.view())
        + eye::<Complex<f64>>(n, order, dev) * Complex::from(n as f64);
    a.into_contig(order).into_dim::<Ix2>()
}

/// `x·y` of two row-major logical `n × n` matrices.
fn mm(n: usize, x: &[Complex<f64>], y: &[Complex<f64>]) -> Vec<Complex<f64>> {
    let mut out = vec![Complex::new(0.0, 0.0); n * n];
    for (i, row) in out.chunks_mut(n).enumerate() {
        for (j, e) in row.iter_mut().enumerate() {
            *e = (0..n).map(|k| x[i * n + k] * y[k * n + j]).sum();
        }
    }
    out
}

/// `max |A V − V Λ| / max |A|` for a standard problem.
fn resid_standard(n: usize, a: &[Complex<f64>], v: &[Complex<f64>], w: &[f64]) -> f64 {
    let av = mm(n, a, v);
    let (mut err, mut anorm) = (0.0f64, 0.0f64);
    for i in 0..n {
        for j in 0..n {
            err = err.max((av[i * n + j] - v[i * n + j] * w[j]).norm());
            anorm = anorm.max(a[i * n + j].norm());
        }
    }
    err / anorm.max(1.0)
}

/// `max |Vᴴ V − I|`: the columns are orthonormal.
fn orth_standard(n: usize, v: &[Complex<f64>]) -> f64 {
    let mut orth = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let vhv: Complex<f64> = (0..n).map(|k| v[k * n + i].conj() * v[k * n + j]).sum();
            let unit = if i == j { 1.0 } else { 0.0 };
            orth = orth.max((vhv - Complex::from(unit)).norm());
        }
    }
    orth
}

/// The generalized residual per itype: `A V = B V Λ` (1), `A B V = V Λ` (2),
/// `B A V = V Λ` (3).
fn resid_generalized(
    n: usize,
    itype: i32,
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    v: &[Complex<f64>],
    w: &[f64],
) -> f64 {
    let av = mm(n, a, v);
    let bv = mm(n, b, v);
    // itype 1: A V = (B V) Λ; itype 2/3: (A B V | B A V) = V Λ
    let (lhs, rhs) = match itype {
        1 => (av, bv),
        2 => (mm(n, a, &bv), v.to_vec()),
        _ => (mm(n, b, &av), v.to_vec()),
    };
    let (mut err, mut anorm) = (0.0f64, 0.0f64);
    for i in 0..n {
        for j in 0..n {
            err = err.max((lhs[i * n + j] - rhs[i * n + j] * w[j]).norm());
            anorm = anorm.max(a[i * n + j].norm());
        }
    }
    err / anorm.max(1.0)
}

/// The LAPACK normalization: `Vᴴ B V = I` for itype 1/2, `V Vᴴ = B` for itype 3
/// (confirmed against LAPACK on the device).
fn norm_generalized(n: usize, itype: i32, b: &[Complex<f64>], v: &[Complex<f64>]) -> f64 {
    let mut err = 0.0f64;
    if itype == 3 {
        let mut bn = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let vvh: Complex<f64> = (0..n).map(|k| v[i * n + k] * v[j * n + k].conj()).sum();
                err = err.max((vvh - b[i * n + j]).norm());
                bn = bn.max(b[i * n + j].norm());
            }
        }
        return err / bn.max(1.0);
    }
    let bv = mm(n, b, v);
    for i in 0..n {
        for j in 0..n {
            let vhbv: Complex<f64> = (0..n).map(|k| v[k * n + i].conj() * bv[k * n + j]).sum();
            let unit = if i == j { 1.0 } else { 0.0 };
            err = err.max((vhbv - Complex::from(unit)).norm());
        }
    }
    err
}

fn ascending(w: &[f64]) -> bool {
    w.windows(2).all(|p| p[0] <= p[1])
}

/// The standard problem in both orders and both triangles: the residual
/// `A V = V Λ`, orthonormal columns and an ascending spectrum.
#[test]
fn syevd_reconstructs_both_orders_and_triangles() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 10;
    for order in [RowMajor, ColMajor] {
        for uplo in [Lower, Upper] {
            let a = sym_f64(&dev, n, order);
            let a_host: Vec<Complex<f64>> = host_nd(&a).into_iter().map(ToC64::to_c64).collect();
            let (w, v) = SYEVD::default().a(a.view()).uplo(uplo).build().unwrap().run().unwrap();
            let w_host = host_nd(&w);
            let v_host: Vec<Complex<f64>> = host_nd(&v.view()).into_iter().map(ToC64::to_c64).collect();
            assert!(ascending(&w_host), "syevd {order:?} {uplo:?}: w not ascending");
            let res = resid_standard(n, &a_host, &v_host, &w_host);
            let orth = orth_standard(n, &v_host);
            assert!(res < 1e-10 && orth < 1e-10, "syevd {order:?} {uplo:?}: residual {res}, orth {orth}");
        }
    }
}

/// The four dtypes: f32 and the complex path, whose row-major eigenvectors must
/// come back as `V` and not `Vᴴ` (the in-place conjugate transpose).
#[test]
fn syevd_f32_and_complex() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 8;
    // f32
    let m: Vec<f32> = (0..n * n).map(|k| ((k * 7 + 3) % 13) as f32 / 13.0 - 0.5).collect();
    let m = rt::asarray((m, [n, n].c(), &dev)).into_dim::<Ix2>();
    for order in [RowMajor, ColMajor] {
        let a = rt::matmul(m.view().into_reverse_axes(), m.view()).into_contig(order).into_dim::<Ix2>();
        let a_host: Vec<Complex<f64>> = host_nd(&a).into_iter().map(ToC64::to_c64).collect();
        let (w, v) = SSYEVD::default().a(a.view()).uplo(Lower).build().unwrap().run().unwrap();
        let w_host: Vec<f64> = host_nd(&w).into_iter().map(|x| x as f64).collect();
        let v_host: Vec<Complex<f64>> = host_nd(&v.view()).into_iter().map(ToC64::to_c64).collect();
        let res = resid_standard(n, &a_host, &v_host, &w_host);
        let orth = orth_standard(n, &v_host);
        assert!(res < 1e-3 && orth < 1e-3, "syevd f32 {order:?}: residual {res}, orth {orth}");
    }
    // c64 Hermitian
    for order in [RowMajor, ColMajor] {
        let a = herm_c64(&dev, n, order);
        let a_host: Vec<Complex<f64>> = host_nd(&a).into_iter().map(ToC64::to_c64).collect();
        let (w, v) = ZHEEVD::default().a(a.view()).uplo(Upper).build().unwrap().run().unwrap();
        let w_host = host_nd(&w);
        let v_host: Vec<Complex<f64>> = host_nd(&v.view()).into_iter().map(ToC64::to_c64).collect();
        assert!(ascending(&w_host), "syevd c64 {order:?}: w not ascending");
        let res = resid_standard(n, &a_host, &v_host, &w_host);
        let orth = orth_standard(n, &v_host);
        assert!(res < 1e-10 && orth < 1e-10, "syevd c64 {order:?}: residual {res}, orth {orth}");
    }
}

/// The layout cells: f-contig, c-contig, the padded branches (`ld = n + 3`,
/// served in place through a mutable view and the transpose fix-up) and a
/// doubly-strided view — all must agree on the spectrum with the f-contig run.
#[test]
fn syevd_serves_padded_and_strided_layouts() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 9;
    let f_contig = sym_f64(&dev, n, ColMajor);
    let (w_ref, _) = SYEVD::default().a(f_contig.view()).uplo(Lower).build().unwrap().run().unwrap();
    let w_ref = host_nd(&w_ref);
    let base = sym_f64(&dev, n, RowMajor);
    let base_host = host_nd(&base);
    let agree = |label: &str, w: &Tensor<f64, DeviceCuda, Ix1>| {
        let w = host_nd(w);
        let err = w.iter().zip(&w_ref).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-12, "syevd layout {label}: w differs by {err}");
    };
    let (w_c, _) = SYEVD::default().a(base.view()).uplo(Lower).build().unwrap().run().unwrap();
    agree("c-contig", &w_c);
    // c-prefer padded: rows are n + 3 long and the input is written through in place
    let mut rows = Vec::with_capacity(n * (n + 3));
    for i in 0..n {
        for j in 0..n + 3 {
            rows.push(if j < n { base_host[i * n + j] } else { 7.0 });
        }
    }
    let mut pad_c = rt::asarray((rows, [n, n + 3].c(), &dev)).into_dim::<Ix2>();
    let (w, v) =
        SYEVD::default().a(pad_c.i_mut((..n, ..n)).into_dim::<Ix2>()).uplo(Lower).build().unwrap().run().unwrap();
    agree("c-prefer ld = n + 3", &w);
    // the eigenvectors were restored in place, inside the padded block
    let v_host = host_nd(&v.view());
    let orth = orth_standard(n, &v_host.iter().map(|x| ToC64::to_c64(*x)).collect::<Vec<_>>());
    assert!(orth < 1e-10, "syevd c-prefer: orthogonality {orth}");
    drop(v);
    // f-prefer padded: columns are n + 3 long
    let mut cols = Vec::with_capacity(n * (n + 3));
    for j in 0..n + 3 {
        for i in 0..n + 3 {
            cols.push(if j < n && i < n { base_host[i * n + j] } else { 7.0 });
        }
    }
    let mut pad_f = rt::asarray((cols, [n + 3, n].f(), &dev)).into_dim::<Ix2>();
    let (w, _v) =
        SYEVD::default().a(pad_f.i_mut((..n, ..n)).into_dim::<Ix2>()).uplo(Upper).build().unwrap().run().unwrap();
    agree("f-prefer ld = n + 3", &w);
    // doubly strided: the matrix is the slot 0 of an [n, n, 2] buffer
    let mut inter = Vec::with_capacity(2 * n * n);
    for i in 0..n {
        for j in 0..n {
            inter.push(base_host[i * n + j]);
            inter.push(3.0);
        }
    }
    let inter = rt::asarray((inter, [n, n, 2].c(), &dev)).into_dim::<IxD>();
    let (w, _) = SYEVD::default().a(inter.i((.., .., 0)).into_dim::<Ix2>()).uplo(Lower).build().unwrap().run().unwrap();
    agree("doubly strided", &w);
}

/// A 0 × 0 input is the CPU's early return: an empty spectrum, no call.
#[test]
fn syevd_zero_size_needs_no_call() {
    require_device!();
    let dev = DeviceCuda::default();
    let a: Tensor<f64, DeviceCuda, Ix2> = zeros_f(([0, 0].c(), &dev)).unwrap().into_dim::<Ix2>();
    let (w, _v) = SYEVD::default().a(a.view()).build().unwrap().run().unwrap();
    assert_eq!(host_nd(&w).len(), 0, "a 0 x 0 solve returns an empty spectrum");
    assert!(poisoned_f(&dev).unwrap().is_none(), "a 0 x 0 solve records nothing");
}

/// The generalized problem: itypes 1/2/3, both orders and triangles, with the
/// residual and the LAPACK normalization of each type.
#[test]
fn sygvd_itypes_both_orders() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 8;
    for order in [RowMajor, ColMajor] {
        let a = sym_f64(&dev, n, order);
        let b = spd_f64(&dev, n, order);
        let a_host: Vec<Complex<f64>> = host_nd(&a).into_iter().map(ToC64::to_c64).collect();
        let b_host: Vec<Complex<f64>> = host_nd(&b).into_iter().map(ToC64::to_c64).collect();
        for itype in [1, 2, 3] {
            for uplo in [Lower, Upper] {
                let (w, v) =
                    SYGVD::default().a(a.view()).b(b.view()).itype(itype).uplo(uplo).build().unwrap().run().unwrap();
                let w_host = host_nd(&w);
                let v_host: Vec<Complex<f64>> = host_nd(&v.view()).into_iter().map(ToC64::to_c64).collect();
                assert!(ascending(&w_host), "sygvd itype {itype} {order:?} {uplo:?}: w not ascending");
                let res = resid_generalized(n, itype, &a_host, &b_host, &v_host, &w_host);
                let norm = norm_generalized(n, itype, &b_host, &v_host);
                assert!(
                    res < 1e-10 && norm < 1e-10,
                    "sygvd itype {itype} {order:?} {uplo:?}: residual {res}, normalization {norm}"
                );
            }
        }
    }
    // the complex pair, one layout family
    let n = 6;
    let a = herm_c64(&dev, n, RowMajor);
    let b = herm_c64(&dev, n, RowMajor);
    let a_host: Vec<Complex<f64>> = host_nd(&a).into_iter().map(ToC64::to_c64).collect();
    let b_host: Vec<Complex<f64>> = host_nd(&b).into_iter().map(ToC64::to_c64).collect();
    for itype in [1, 2, 3] {
        let (w, v) = ZHEGVD::default().a(a.view()).b(b.view()).itype(itype).build().unwrap().run().unwrap();
        let w_host = host_nd(&w);
        let v_host: Vec<Complex<f64>> = host_nd(&v.view()).into_iter().map(ToC64::to_c64).collect();
        let res = resid_generalized(n, itype, &a_host, &b_host, &v_host, &w_host);
        let norm = norm_generalized(n, itype, &b_host, &v_host);
        assert!(res < 1e-10 && norm < 1e-10, "sygvd c64 itype {itype}: residual {res}, normalization {norm}");
    }
}

/// A non-positive-definite `b` is the generalized failure: both outputs are
/// NaN-poisoned by default, the check flag raises what the CPU raises.
#[test]
fn sygvd_info_contract_poison_then_check() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 6;
    assert!(poisoned_f(&dev).unwrap().is_none(), "a clean stream reports no failure");
    let a = sym_f64(&dev, n, RowMajor);
    let b = indefinite_f64(&dev, n);
    let (w, v) = SYGVD::default().a(a.view()).b(b.view()).uplo(Lower).build().unwrap().run().unwrap();
    assert!(host_nd(&w).iter().all(|x| x.is_nan()), "the failed spectrum must be NaN-poisoned");
    assert!(host_nd(&v.view()).iter().all(|x| x.is_nan()), "the failed eigenvectors must be NaN-poisoned");
    let poison: LinalgPoison = poisoned_f(&dev).unwrap().expect("the failure must be recorded");
    assert_eq!((poison.routine, poison.slice), ("Lapack SYGVD", 0));
    assert!(poison.info > 0, "a non-PD b reports info > 0, got {}", poison.info);
    assert!(poisoned_f(&dev).unwrap().is_none(), "the query clears the record");
    // check-info policy: the same failure is raised instead
    let mut flags = dev.flags();
    flags.linalg_check_info = true;
    let dev_ci = dev.clone().with_flags(flags);
    let a = sym_f64(&dev_ci, n, RowMajor);
    let b = indefinite_f64(&dev_ci, n);
    let err = SYGVD::default()
        .a(a.view())
        .b(b.view())
        .uplo(Lower)
        .build()
        .unwrap()
        .run()
        .err()
        .expect("the failure must be raised");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "expected InvalidValue: {err:?}");
    // a clean call under the flag leaves the slot clean
    let a = sym_f64(&dev_ci, 8, RowMajor);
    let b = spd_f64(&dev_ci, 8, RowMajor);
    SYGVD::default().a(a.view()).b(b.view()).build().unwrap().run().unwrap();
    assert!(poisoned_f(&dev_ci).unwrap().is_none(), "the check-info path leaves the slot clean");
}

/// A mutable input takes the CPU's write-back path: the eigenvectors land in
/// the caller's buffer.
#[test]
fn eigh_builders_write_back_mutable_inputs() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 9;
    for order in [RowMajor, ColMajor] {
        let a = sym_f64(&dev, n, order);
        let a_host: Vec<Complex<f64>> = host_nd(&a).into_iter().map(ToC64::to_c64).collect();
        let mut a_mut = a;
        let (w, v) = SYEVD::default().a(a_mut.view_mut()).uplo(Lower).build().unwrap().run().unwrap();
        let w_host = host_nd(&w);
        let v_host: Vec<Complex<f64>> = host_nd(&v.view()).into_iter().map(ToC64::to_c64).collect();
        drop(v);
        let res = resid_standard(n, &a_host, &v_host, &w_host);
        let orth = orth_standard(n, &v_host);
        assert!(res < 1e-10 && orth < 1e-10, "syevd into a mutable {order:?} input: {res}, {orth}");
        // the caller's buffer itself now holds the eigenvectors
        let a_after: Vec<Complex<f64>> = host_nd(&a_mut).into_iter().map(ToC64::to_c64).collect();
        let mut err = 0.0f64;
        for (x, y) in a_after.iter().zip(&v_host) {
            err = err.max((x - y).norm());
        }
        assert!(err < 1e-12, "syevd write-back {order:?}: the input buffer does not hold V ({err})");
    }
}

/// The allocation witness: `w` is the only result buffer for a consumed input,
/// beside `a`'s copy for a read-only one; the workspace and the info slot do
/// not survive `run` and are outside the claim (the potrf witness's model).
#[cfg(feature = "alloc_trace")]
#[test]
fn eigh_builders_own_what_the_cpu_result_owns() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 8;
    // warm-up: the first poison-mode call creates the stream's poison slot
    // (one per stream, it lives with the stream — outside the per-call claim)
    drop(SYEVD::default().a(sym_f64(&dev, n, ColMajor).view()).build().unwrap().run().unwrap());
    let mut a = sym_f64(&dev, n, ColMajor);
    witness!(1, "syevd, mutable col-major a: w only", SYEVD::default().a(a.view_mut()).build().unwrap().run().unwrap());
    let a = sym_f64(&dev, n, ColMajor);
    witness!(2, "syevd, immutable a: w + the copy", SYEVD::default().a(a.view()).build().unwrap().run().unwrap());
    let mut a = sym_f64(&dev, n, ColMajor);
    let mut b = spd_f64(&dev, n, ColMajor);
    witness!(
        1,
        "sygvd, mutable col-major a and b: w only",
        SYGVD::default().a(a.view_mut()).b(b.view_mut()).build().unwrap().run().unwrap()
    );
}

/// A failed row-major call under the check-info flag raises and leaves the
/// caller's mutable operand as it was (no poison fill follows the raise).
/// The rule behind it — the write-back runs only on `info == 0` — is pinned
/// at the tier boundary in the crate (`lapack_eigh::syevd`'s test), where a
/// failing call's scratch can be made to differ from the input; here the
/// routine fails on `b` before touching `a`'s scratch, so the buffer would
/// read as untouched either way — the cell pins the user-visible contract,
/// not the guard.
#[test]
fn sygvd_failed_row_major_call_leaves_the_operand_untouched() {
    require_device!();
    let mut flags = DeviceCuda::default().flags();
    flags.linalg_check_info = true;
    let dev = DeviceCuda::default().with_flags(flags);
    let n = 6;
    // a non-symmetric `a` as an owned row-major tensor (the leading
    // [n, n] block of a padded source, so its values are not a pattern)
    let ld = n + 2;
    let data: Vec<f64> = (0..n * ld).map(|k| ((k * 11 + 5) % 17) as f64 - 8.0).collect();
    let mut block = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            block.push(data[i * ld + j]);
        }
    }
    let mut a =
        rt::asarray((block, [n, n].c(), &dev)).into_dim::<Ix2>().to_contig(RowMajor).into_owned().into_dim::<Ix2>();
    let before = host_nd(&a.view());
    // non-symmetric: some (i, j) differs from (j, i)
    assert!((0..n * n).any(|k| before[k] != before[(k % n) * n + k / n]));
    let b = indefinite_f64(&dev, n).into_contig(RowMajor).into_dim::<Ix2>();
    let err = SYGVD::default()
        .a(a.view_mut())
        .b(b.view())
        .uplo(Lower)
        .build()
        .unwrap()
        .run()
        .map(|_| ())
        .expect_err("a non-PD b must be raised under the flag");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
    let after = host_nd(&a.view());
    assert_eq!(after, before, "the failed row-major operand must be left as it was");
}

/// QR through the two builders: `A = Q R` with an orthonormal `Q`, for both
/// device orders and both storage orders; the row-major operand runs the pack
/// bridge, the column-major one the direct call.
#[test]
fn geqrf_orgqr_reconstruct_both_orders() {
    if !crate::backend::registry::is_available() {
        return;
    }
    let mut dev = DeviceCuda::new(0);
    let rows: Vec<Vec<f64>> = (0..7).map(|i| (0..5).map(|j| ((i * 5 + j * 3) % 11) as f64 - 5.0).collect()).collect();
    for order in [RowMajor, ColMajor] {
        dev.set_default_order(order);
        for storage in [RowMajor, ColMajor] {
            let a = upload(&rows, storage, &dev);
            let a_ref = a.clone();
            let (h, tau) = DGEQRF::default().a(a.view()).build().rstsr_unwrap().run().rstsr_unwrap();
            assert_eq!(tau.shape(), &[5], "one reflector per column, {order:?}/{storage:?}");
            let q = DORGQR::default().a(h.view()).tau(tau.view()).build().rstsr_unwrap().run().rstsr_unwrap();
            assert_eq!(q.view().shape(), &[7, 5], "Q is m x n, {order:?}/{storage:?}");
            let r = rt::triu(h.view().i((0..5, ..)));
            assert!(
                rt::allclose(rt::matmul(q.view(), r.view()), a_ref.view(), Some(1e-12)),
                "A = Q R, {order:?}/{storage:?}"
            );
            let qtq = rt::matmul(q.view().t(), q.view());
            let eye_k: Tensor<f64, DeviceCuda, Ix2> = eye(5, order, &dev);
            assert!(rt::allclose(qtq, eye_k.view(), Some(1e-12)), "Q^T Q = I, {order:?}/{storage:?}");
        }
    }
    dev.set_default_order(RowMajor);
}

/// The complex pair: `?ungqr` reflects the columns of a Hermitian `Q`.
#[test]
fn geqrf_orgqr_complex_reconstruct() {
    if !crate::backend::registry::is_available() {
        return;
    }
    let dev = DeviceCuda::new(0);
    let data: Vec<Complex<f64>> = (0..4 * 3)
        .map(|k| Complex::new(((k * 7 + 1) % 9) as f64 / 3.0 - 1.0, ((k * 5 + 2) % 7) as f64 / 4.0 - 0.5))
        .collect();
    let a = rt::asarray((data, [4, 3].c(), &dev)).into_dim::<Ix2>();
    let a_ref = a.clone();
    let (h, tau) = ZGEQRF::default().a(a.view()).build().rstsr_unwrap().run().rstsr_unwrap();
    let q = ZORGQR::default().a(h.view()).tau(tau.view()).build().rstsr_unwrap().run().rstsr_unwrap();
    let r = rt::triu(h.view().i((0..3, ..)));
    assert!(rt::allclose(rt::matmul(q.view(), r.view()), a_ref.view(), Some(1e-12)), "A = Q R");
    let qhq = rt::matmul(q.view().t().conj(), q.view());
    let eye_k: Tensor<Complex<f64>, DeviceCuda, Ix2> = eye(3, RowMajor, &dev);
    assert!(rt::allclose(qhq, eye_k.view(), Some(1e-12)), "Q^H Q = I");
}

/// `orgqr`'s shape contract: `m >= n >= k`, and `tau` long enough.
#[test]
fn orgqr_checks_its_shape_contract() {
    if !crate::backend::registry::is_available() {
        return;
    }
    let dev = DeviceCuda::new(0);
    let wide = rt::ones(([3, 5], &dev)).into_dim::<Ix2>();
    let tau: Tensor<f64, DeviceCuda, Ix1> = rt::zeros(([5], &dev)).into_dim::<Ix1>();
    let err =
        DORGQR::default().a(wide.view()).tau(tau.view()).build().unwrap().run().err().expect("m < n must be refused");
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");

    let square = rt::ones(([5, 5], &dev)).into_dim::<Ix2>();
    let short: Tensor<f64, DeviceCuda, Ix1> = rt::zeros(([2], &dev)).into_dim::<Ix1>();
    let err = DORGQR::default()
        .a(square.view())
        .tau(short.view())
        .k(3usize)
        .build()
        .unwrap()
        .run()
        .err()
        .expect("a short tau must be refused");
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");

    // k = 0 leaves the operand alone
    let a = rt::asarray((vec![1.0f64, 2.0, 3.0, 4.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
    let out = DORGQR::default().a(a.view()).tau(short.view()).k(0usize).build().unwrap().run();
    assert!(out.is_ok(), "k = 0 is not a call");
}

/// `geqrf` on an empty operand returns no reflectors and an untouched buffer.
#[test]
fn geqrf_zero_size_has_no_reflectors() {
    if !crate::backend::registry::is_available() {
        return;
    }
    let dev = DeviceCuda::new(0);
    for (m, n) in [(0usize, 4usize), (4, 0), (0, 0)] {
        let a: Tensor<f64, DeviceCuda, Ix2> = rt::zeros(([m, n], &dev)).into_dim::<Ix2>();
        let (h, tau) = DGEQRF::default().a(a.view()).build().rstsr_unwrap().run().rstsr_unwrap();
        assert_eq!(h.view().shape(), &[m, n]);
        assert_eq!(tau.shape(), &[m.min(n)]);
    }
}

fn rotation_f64(order: FlagOrder, dev: &DeviceCuda, padded: bool) -> Tensor<f64, DeviceCuda, Ix2> {
    if !padded {
        return upload(&[vec![0.0, -1.0], vec![1.0, 0.0]], order, dev);
    }
    let rows: Vec<Vec<f64>> = (0..4)
        .map(|i| {
            (0..4)
                .map(|j| {
                    if (i, j) == (1, 2) {
                        -1.0
                    } else if (i, j) == (2, 1) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    upload(&rows, order, dev)
}

fn check_rotation_eig<R: num::Float + core::fmt::Debug>(w: &[Complex<R>], v: &[Complex<R>]) {
    let tol = R::epsilon() * R::from(256.0).unwrap();
    assert!(w.iter().any(|z| (z.im.abs() - R::one()).abs() < tol), "{w:?}");
    for j in 0..2 {
        let av0 = -v[2 + j];
        let av1 = v[j];
        assert!((av0 - w[j] * v[j]).norm() < tol);
        assert!((av1 - w[j] * v[2 + j]).norm() < tol);
    }
}

#[test]
fn geev_builders_padded_layouts_and_ownership() {
    require_geev!();
    let dev = DeviceCuda::default();
    for order in [RowMajor, ColMajor] {
        for padded in [false, true] {
            let base = rotation_f64(order, &dev, padded);
            let a = if padded { base.i((1..3, 1..3)).into_dim::<Ix2>() } else { base.view() };
            assert_eq!(a.layout().offset() > 0, padded);
            if padded {
                assert!(a.layout().stride()[0] > 2 || a.layout().stride()[1] > 2);
            }
            let before = host_nd(&a);
            let (w, vr) = GEEV::default().a(a.view()).build().unwrap().run().unwrap();
            assert_eq!(host_nd(&a), before, "read-only A is preserved: {order:?}, padded={padded}");
            check_rotation_eig(&host_nd(&w), &host_nd(vr.as_ref().unwrap()));

            let mut base = rotation_f64(order, &dev, padded);
            let mut a = if padded { base.slice_mut((1..3, 1..3)).into_dim::<Ix2>() } else { base.view_mut() };
            let ptr = a.as_ptr() as usize;
            let (w, vr) = GEEV::default().a(a.view_mut()).build().unwrap().run().unwrap();
            assert_eq!(a.as_ptr() as usize, ptr, "mutable A is consumed in place");
            check_rotation_eig(&host_nd(&w), &host_nd(vr.as_ref().unwrap()));
        }
    }
}

#[test]
fn geev_complex_row_major_output_scratch_and_values_only() {
    require_geev!();
    let dev = DeviceCuda::default();
    let c = |re: f64, im: f64| Complex::new(re, im);
    let a =
        rt::asarray((vec![c(0.0, 0.0), c(-1.0, 0.0), c(1.0, 0.0), c(0.0, 0.0)], [2, 2].c(), &dev)).into_dim::<Ix2>();
    let before = host_nd(&a);
    let (w, vr) = GEEV::default().a(a.view()).build().unwrap().run().unwrap();
    check_rotation_eig(&host_nd(&w), &host_nd(vr.as_ref().unwrap()));
    assert_eq!(host_nd(&a), before);
    let values = GEEV::default().a(a.view()).right(false).build().unwrap().run().unwrap();
    assert!(values.1.is_none());
    assert_eq!(host_nd(&values.0), host_nd(&w));
}
