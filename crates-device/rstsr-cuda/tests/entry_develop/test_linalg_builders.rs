//! The `POTRF_`/`TRSM_` builder twins on hardware, validated by construction
//! (the LAPACK test-suite model): the factor must reproduce `A` in the
//! factored triangle, the solve must recover a chosen `X` from `B = op(A)·X`.
//! Both storage orders, both triangles/sides, and the info contract (NaN
//! poison by default, an error under `linalg_check_info`).

use num::{Complex, One, Zero};
use rstsr::prelude::*;
use rstsr_cuda::dtype::CudaDType;
use rstsr_cuda::linalg::blas3::trsm::{TRSM, ZTRSM};
use rstsr_cuda::linalg::lapack_solve::potrf::POTRF;
use rstsr_cuda::linalg::{poisoned_f, LinalgPoison};
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;

/// Row-major host values of a tensor (the house D2H gather): position
/// `i * ncol + j` is the logical element `(i, j)`.
fn host_nd<'a, T, Tr, B, D>(t: &TensorAny<Tr, T, B, D>) -> Vec<T>
where
    T: Clone + Send + Sync + 'static,
    Tr: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let contig = t.to_contig(RowMajor);
    DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap()
}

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

/// An SPD matrix on the device in the asked order: `A = Mᵀ·M + n·I`.
fn spd_f64(dev: &DeviceCuda, n: usize, order: FlagOrder) -> Tensor<f64, DeviceCuda, Ix2> {
    let m: Vec<f64> = (0..n * n).map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.5).collect();
    let m = rt::asarray((m, [n, n].c(), dev)).into_dim::<Ix2>();
    let eye: Vec<f64> = (0..n * n).map(|i| if i / n == i % n { 1.0 } else { 0.0 }).collect();
    let eye = upload(&eye.chunks(n).map(|r| r.to_vec()).collect::<Vec<_>>(), order, dev);
    let a = rt::matmul(m.view().into_reverse_axes(), m.view()) + eye * (n as f64);
    a.to_contig(order).into_owned().into_dim::<Ix2>()
}

/// An indefinite matrix `diag(1, …, 1, -1)`: the leading minor of order `n`
/// is negative, so `potrf` fails with `info = n`.
fn indefinite_f64(dev: &DeviceCuda, n: usize) -> Tensor<f64, DeviceCuda, Ix2> {
    let d: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i != j {
                        0.0
                    } else if i + 1 < n {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect()
        })
        .collect();
    upload(&d, RowMajor, dev)
}

#[test]
fn potrf_reconstructs_both_orders_and_triangles() {
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let dev = DeviceCuda::default();
    let n = 10;
    let k = 4;
    // construction oracle: a lower, well-conditioned A and a chosen X
    let a = |i: usize, j: usize| {
        if i < j {
            0.0
        } else if i == j {
            3.0
        } else {
            ((i * 5 + j * 3) % 7) as f64 / 20.0
        }
    };
    let x = |i: usize, j: usize| 1.0 + ((i * 3 + j) % 5) as f64 / 2.0;
    let a_mat: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| a(i, j)).collect()).collect();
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
                                    (Left, NoTrans) => (0..n).map(|p| a(i, p) * x(p, j)).sum(),
                                    (Left, Trans) => (0..n).map(|p| a(p, i) * x(p, j)).sum(),
                                    (Right, NoTrans) => (0..n).map(|p| x(i, p) * a(p, j)).sum(),
                                    (Right, Trans) => (0..n).map(|p| x(i, p) * a(j, p)).sum(),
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
                            max_err = max_err.max((x_host[i * cols_b + j] - x(i, j)).abs());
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let dev = DeviceCuda::default();
    let n = 8;
    // f32
    let m: Vec<f32> = (0..n * n).map(|i| ((i * 7 + 3) % 11) as f32 / 11.0 - 0.5).collect();
    let m = rt::asarray((m, [n, n].c(), &dev)).into_dim::<Ix2>();
    let eye: Vec<Vec<f32>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    let eye = upload(&eye, RowMajor, &dev);
    let a = rt::matmul(m.view().into_reverse_axes(), m.view()) + eye * (n as f32);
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
    let eye: Vec<Vec<Complex<f64>>> =
        (0..n).map(|i| (0..n).map(|j| if i == j { Complex::one() } else { Complex::zero() }).collect()).collect();
    let eye = upload(&eye, RowMajor, &dev);
    let ac = ac + eye * Complex::from(n as f64);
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
/// the branch order, otherwise through a work buffer copied back.
#[test]
fn builders_write_back_mutable_inputs() {
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let dev = DeviceCuda::default();
    let n = 10;
    let k = 4;
    let a = |i: usize, j: usize| {
        if i < j {
            0.0
        } else if i == j {
            3.0
        } else {
            ((i * 5 + j * 3) % 7) as f64 / 20.0
        }
    };
    let x = |i: usize, j: usize| 1.0 + ((i * 3 + j) % 5) as f64 / 2.0;
    let a_mat: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| a(i, j)).collect()).collect();
    let b_mat: Vec<Vec<f64>> =
        (0..n).map(|i| (0..k).map(|j| (0..n).map(|p| a(i, p) * x(p, j)).sum()).collect()).collect();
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
                max_err = max_err.max((x_host[i * k + j] - x(i, j)).abs());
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let live = rstsr_cuda::buffer::alloc_trace_delta;
    let dev = DeviceCuda::default();
    let n = 10;
    let k = 4;
    let a = |i: usize, j: usize| {
        if i < j {
            0.0
        } else if i == j {
            3.0
        } else {
            ((i * 5 + j * 3) % 7) as f64 / 20.0
        }
    };
    let x = |i: usize, j: usize| 1.0 + ((i * 3 + j) % 5) as f64 / 2.0;
    let a_mat: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| a(i, j)).collect()).collect();
    let b_mat: Vec<Vec<f64>> =
        (0..n).map(|i| (0..k).map(|j| (0..n).map(|p| a(i, p) * x(p, j)).sum()).collect()).collect();
    let a_dev = upload(&a_mat, ColMajor, &dev);
    // trsm: the result borrows a mutable b in the branch order, owns one copy otherwise
    {
        let mut b_dev = upload(&b_mat, ColMajor, &dev);
        let before = live();
        let _x = TRSM::default().a(a_dev.view()).b(b_dev.view_mut()).uplo(Lower).build().unwrap().run().unwrap();
        assert_eq!(live() - before, 0, "trsm, mutable col-major b: zero copy");
    }
    {
        let b_dev = upload(&b_mat, ColMajor, &dev);
        let before = live();
        let _x = TRSM::default().a(a_dev.view()).b(b_dev.view()).uplo(Lower).build().unwrap().run().unwrap();
        assert_eq!(live() - before, 1, "trsm, immutable b: one copy");
    }
    // warm-up: the first poison-mode call creates the stream's poison slot
    // (one per stream, it lives with the stream — outside the per-call claim)
    drop(POTRF::default().a(spd_f64(&dev, n, ColMajor).view()).uplo(Lower).build().unwrap().run().unwrap());
    // potrf: the same two cells
    {
        let mut af = spd_f64(&dev, n, ColMajor);
        let before = live();
        let _f = POTRF::default().a(af.view_mut()).uplo(Lower).build().unwrap().run().unwrap();
        assert_eq!(live() - before, 0, "potrf, mutable col-major a: zero copy");
    }
    {
        let a_im = spd_f64(&dev, n, ColMajor);
        let before = live();
        let _f = POTRF::default().a(a_im.view()).uplo(Lower).build().unwrap().run().unwrap();
        assert_eq!(live() - before, 1, "potrf, immutable a: one copy");
    }
}
