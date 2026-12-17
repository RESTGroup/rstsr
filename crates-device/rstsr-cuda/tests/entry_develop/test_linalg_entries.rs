//! The `rt::linalg` entries on hardware, beyond the shared conformance body
//! (`tests/linalg_func`): the failure contract through the entries (the first
//! failed slice of a stack by its index, the NaN fill, the opt-in error), the
//! entry-level residuals and argument-form refusals of the eigensolvers, the
//! silence of the solve entries on a singular factor, and what the results own
//! (allocation witness).

use crate::backend::dtype::CudaDType;
use crate::backend::linalg::ref_impl_blas::{ref_impl_eigh_generalized_f, ref_impl_eigh_simple_f};
use crate::backend::prelude_dev::*;
use num::Complex;
use rstsr::prelude::linalg::{LuFactorResult, LuResult, QrMode};
use rstsr::prelude::*;

use crate::host_nd;

/// A strictly diagonally dominant test matrix (SPD), or one with a negative
/// second pivot: `potrf` stops there with `info = 2`.
fn matrix(ok: bool, k: usize, n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            if i == j {
                match (ok, i) {
                    (true, _) => 3.0 + k as f64,
                    (false, 1) => -1.0,
                    (false, _) => 3.0,
                }
            } else {
                ((i * 5 + j * 3 + k) % 7) as f64 / 50.0
            }
        })
        .collect()
}

/// A stack of the `n x n` matrices `slots`, batch axis first under `RowMajor`
/// and last under `ColMajor` (the device order).
fn stack(dev: &DeviceCuda, slots: &[Vec<f64>], n: usize) -> Tensor<f64, DeviceCuda, IxD> {
    let batch = slots.len();
    let mut flat = vec![0.0; batch * n * n];
    for (k, m) in slots.iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                let idx = match dev.default_order() {
                    RowMajor => k * n * n + i * n + j,
                    ColMajor => i * n * batch + j * batch + k,
                };
                flat[idx] = m[i * n + j];
            }
        }
    }
    let shape = match dev.default_order() {
        RowMajor => vec![batch, n, n],
        ColMajor => vec![n, n, batch],
    };
    rt::asarray((flat, shape.c(), dev))
}

/// Slot `k` of a stack of the device order `order`, as a 2-D tensor.
fn slot(t: &Tensor<f64, DeviceCuda, IxD>, k: usize, order: FlagOrder) -> Tensor<f64, DeviceCuda, Ix2> {
    match order {
        RowMajor => t.i((k, .., ..)),
        ColMajor => t.i((.., .., k)),
    }
    .into_owned()
    .into_dim::<Ix2>()
}

/// The first failed slice of a stack is the one recorded, under both device orders.
#[test]
fn entries_record_the_first_failed_slice() {
    require_device!();
    let (n, batch) = (4usize, 4usize);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default().new_stream();
        dev.set_default_order(order);
        let slots: Vec<Vec<f64>> = (0..batch).map(|k| matrix(k != 1 && k != 3, k, n)).collect();
        let a = stack(&dev, &slots, n);

        let factors = rt::linalg::cho_factor_f(a.view()).expect("the default policy returns the factors");
        assert_eq!(factors.uplo, match order {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("the failure is recorded");
        assert_eq!((poison.routine, poison.slice, poison.info), ("Lapack POTRF", 1, 2), "{order:?}");
        assert!(
            crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(),
            "the query clears the record, {order:?}"
        );

        // the failed slices are NaN in the factored triangle only; the others are factored
        for k in 0..batch {
            let c = host_nd(&slot(&factors.c, k, order));
            for i in 0..n {
                for j in 0..n {
                    let factored = match factors.uplo {
                        Lower => i >= j,
                        Upper => i <= j,
                    };
                    let v = c[i * n + j];
                    if !factored {
                        assert_eq!(v, 0.0, "cleaned ({i}, {j}), slot {k}, {order:?}");
                    } else if k == 1 || k == 3 {
                        assert!(v.is_nan(), "NaN ({i}, {j}), slot {k}, {order:?}");
                    } else {
                        assert!(v.is_finite(), "finite ({i}, {j}), slot {k}, {order:?}");
                    }
                }
            }
        }

        // a clean call leaves no record, and the mutable form poisons its caller's buffer
        let good = stack(&dev, &(0..batch).map(|k| matrix(true, k, n)).collect::<Vec<_>>(), n);
        rt::linalg::cho_factor_f(good.view()).unwrap();
        assert!(crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(), "a clean stack, {order:?}");
        let mut bad = stack(&dev, &slots, n);
        rt::linalg::cholesky(bad.view_mut());
        let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("recorded through cholesky");
        assert_eq!(poison.slice, 1, "{order:?}");
        let c = host_nd(&slot(&bad, 1, order));
        assert!(c[0].is_nan() && c[n + 1].is_nan(), "the diagonal of the failed slice, {order:?}");
    }
}

/// `linalg_check_info` raises what the CPU raises, naming the slice, and
/// leaves the stream's record clean.
#[test]
fn check_info_flag_raises_through_the_entries() {
    require_device!();
    let (n, batch) = (4usize, 3usize);
    let mut dev = DeviceCuda::default().new_stream();
    dev.set_default_order(RowMajor);
    let mut flags = CudaRuntimeFlags::default();
    flags.linalg_check_info = true;
    let dev_ci = dev.clone().with_flags(flags);
    let slots: Vec<Vec<f64>> = (0..batch).map(|k| matrix(k != 2, k, n)).collect();

    let a = stack(&dev_ci, &slots, n);
    let err = rt::linalg::cho_factor_f(a.view()).err().expect("the failure is raised");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
    let msg = format!("{err}");
    assert!(msg.contains("slice 2") && msg.contains("info = 2"), "{msg}");
    let err = rt::linalg::cholesky_f(a.view()).expect_err("raised through cholesky");
    assert!(format!("{err}").contains("info = 2"), "{err}");
    assert!(crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(), "the check path records nothing");

    // the flag is the device's: the same stream under the default policy poisons
    let a = stack(&dev, &slots, n);
    rt::linalg::cho_factor_f(a.view()).expect("no error under the default policy");
    assert_eq!(crate::rt_backend::linalg::poisoned_f(&dev).unwrap().unwrap().slice, 2);

    // a good stack raises nothing under the flag
    let good = stack(&dev_ci, &(0..batch).map(|k| matrix(true, k, n)).collect::<Vec<_>>(), n);
    rt::linalg::cho_factor_f(good.view()).unwrap();
    assert!(crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none());
}

/// `f32` and `c32` go through the same entries (the shared body is f64/c64).
#[test]
fn entries_serve_f32_and_c32() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 4usize;
    // `matrix` is read by its lower triangle; the residual needs it symmetric
    let sym = |k: usize| -> Vec<f64> {
        let m = matrix(true, k, n);
        (0..n * n).map(|idx| m[(idx / n).max(idx % n) * n + (idx / n).min(idx % n)]).collect()
    };

    let a_data: Vec<f32> = sym(0).iter().map(|&v| v as f32).collect();
    let a = rt::asarray((a_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((vec![1.0f32; n], [n].c(), &dev)).into_dim::<Ix1>();
    let x = rt::linalg::cho_solve((&rt::linalg::cho_factor(a.view()), &b));
    let residual = (&a % x.view() - b.view()).abs().max_f().unwrap();
    assert!(residual < 1e-5, "f32 cho_solve residual {residual}");
    let l = rt::linalg::cholesky(a.view());
    let y = rt::linalg::solve_triangular((l.view(), b.view(), Lower));
    let residual = (&l % y.view() - b.view()).abs().max_f().unwrap();
    assert!(residual < 1e-5, "f32 solve_triangular residual {residual}");

    let a_data: Vec<Complex<f32>> = sym(1).iter().map(|&v| Complex::new(v as f32, 0.0)).collect();
    let a = rt::asarray((a_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((vec![Complex::new(1.0f32, 0.0); n], [n].c(), &dev)).into_dim::<Ix1>();
    let x = rt::linalg::cho_solve((&rt::linalg::cho_factor(a.view()), &b));
    let residual = (&a % x.view() - b.view()).abs().max_f().unwrap();
    assert!(residual < 1e-5, "c32 cho_solve residual {residual}");
    let l = rt::linalg::cholesky(a.view());
    let y = rt::linalg::solve_triangular((l.view(), b.view(), Lower));
    let residual = (&l % y.view() - b.view()).abs().max_f().unwrap();
    assert!(residual < 1e-5, "c32 solve_triangular residual {residual}");
}

/// A failed f32 or c32 slice is NaN in every real component: the fill
/// pattern follows the width of the real type, not the size of the element
/// (`Complex<f32>` is two f32 NaNs). `cho_factor` zeroes the other triangle
/// after the fill, so the factored one is inspected.
#[test]
fn failed_f32_and_c32_slices_are_nan_in_both_components() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 4usize;
    // the identity with one negative pivot: `potrf` stops there (info = 3)
    let pivot = |idx: usize| match (idx / (n + 1), idx % (n + 1)) {
        (2, 0) => -1.0,
        (k, 0) if k < n => 1.0,
        _ => 0.0,
    };
    // the values of the triangle `uplo` names, row-major host order
    let factored = |uplo: FlagUpLo, n: usize| -> Vec<usize> {
        (0..n * n)
            .filter(|&idx| {
                let (i, j) = (idx / n, idx % n);
                matches!(uplo, Lower if i >= j) || matches!(uplo, Upper if i <= j)
            })
            .collect()
    };

    let a_data: Vec<f32> = (0..n * n).map(|idx| pivot(idx) as f32).collect();
    let a = rt::asarray((a_data, [n, n].c(), &dev)).into_dim::<Ix2>();
    let c = rt::linalg::cho_factor(a.view());
    let got: Vec<f32> = factored(c.uplo, n).into_iter().map(|idx| host_nd(&c.c)[idx]).collect();
    assert!(got.iter().all(|v| v.is_nan()), "f32: a failed factor is NaN, got {got:?}");

    let a_data: Vec<Complex<f32>> = (0..n * n).map(|idx| Complex::new(pivot(idx) as f32, 0.0)).collect();
    let a = rt::asarray((a_data, [n, n].c(), &dev)).into_dim::<Ix2>();
    let c = rt::linalg::cho_factor(a.view());
    let got: Vec<Complex<f32>> = factored(c.uplo, n).into_iter().map(|idx| host_nd(&c.c)[idx]).collect();
    assert!(
        got.iter().all(|v| v.re.is_nan() && v.im.is_nan()),
        "c32: a failed factor is NaN in both components, got {got:?}"
    );
    let record = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("the failures are recorded");
    assert_eq!((record.slice, record.info), (0, 3));
}

/// The default failure policy on a complex matrix: the 2 x 2 non-PD input
/// is NaN-filled in the factored triangle (the other one cleaned), the
/// failure is recorded with its info, and the flag raises the CPU's error.
#[test]
fn non_pd_c64_default_policy_and_flag() {
    require_device!();
    let n = 2usize;
    let not_pd =
        || vec![Complex::new(1.0, 0.0), Complex::new(2.0, 0.0), Complex::new(2.0, 0.0), Complex::new(1.0, 0.0)];
    let dev = DeviceCuda::default().new_stream();
    let a = rt::asarray((not_pd(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let c = host_nd(&rt::linalg::cho_factor(a.view()).c);
    let zero = Complex::new(0.0, 0.0);
    // (1, 0) lies in the factored triangle, (0, 1) in the cleaned one
    assert!(c[n].is_nan() && c[1] == zero, "non-PD is NaN-filled in the factored triangle: {c:?}");
    let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("non-PD is recorded");
    assert_eq!((poison.routine, poison.slice, poison.info), ("Lapack POTRF", 0, 2));
    assert!(crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(), "the query clears the record");

    let mut flags = CudaRuntimeFlags::default();
    flags.linalg_check_info = true;
    let dev_ci = dev.clone().with_flags(flags);
    let a = rt::asarray((not_pd(), [n, n].c(), &dev_ci)).into_dim::<Ix2>();
    let msg = format!("{}", rt::linalg::cho_factor_f(a.view()).err().expect("non-PD must fail under the flag"));
    assert!(msg.contains("info = 2"), "{msg}");
}

/// A triangular solve reports nothing to `info` (the library documents a
/// singular factor as unchecked): the solve entries return a value and record
/// no failure.
#[test]
fn solve_entries_are_silent_on_a_singular_factor() {
    require_device!();
    let dev = DeviceCuda::default().new_stream();
    let n = 3usize;
    let a = rt::asarray((vec![2.0f64, 0.0, 0.0, 0.5, 0.0, 0.0, 0.25, 0.5, 1.5], [n, n].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((vec![1.0f64; n], [n].c(), &dev)).into_dim::<Ix1>();
    let x = rt::linalg::solve_triangular_f((a.view(), b.view(), Lower));
    assert!(x.is_ok(), "{x:?}");
    assert!(crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(), "no record from the solve entries");
}

/// `vector_norm` through the entry: the orders, the axes, the argument forms
/// and the refusals. The shared `norm` corpus body covers both `vector_norm`
/// and `matrix_norm`, so it arrives with the matrix half (a declared gap);
/// this test is the vector half's coverage until then.
#[test]
fn vector_norm_entry_serves_the_orders_and_axes() {
    require_device!();
    let dev = DeviceCuda::default().new_stream();
    let near = |got: f64, want: f64| (got - want).abs() < 1e-12;
    let val = |t: &Tensor<f64, DeviceCuda, IxD>| host_nd(t)[0];
    let x = rt::asarray((vec![3.0f64, -4.0, 0.0], [3usize].c(), &dev)).into_dim::<Ix1>();

    // the default is the 2-norm, and every argument form reaches it
    for t in [
        rt::linalg::vector_norm(&x),
        rt::linalg::vector_norm(x.view()),
        rt::linalg::vector_norm(x.clone()),
        rt::linalg::vector_norm((x.view(), None)),
    ] {
        assert!(near(val(&t), 5.0), "2-norm, every argument form");
    }

    // the orders: 1, 0 (a count of nonzeros), inf, -inf and a general p
    assert!(near(val(&rt::linalg::vector_norm((x.view(), 1))), 7.0), "1-norm");
    assert!(near(val(&rt::linalg::vector_norm((x.view(), 0))), 2.0), "0-norm");
    assert!(near(val(&rt::linalg::vector_norm((x.view(), f64::INFINITY))), 4.0), "inf-norm");
    assert!(near(val(&rt::linalg::vector_norm((x.view(), f64::NEG_INFINITY))), 0.0), "-inf-norm");
    assert!(near(val(&rt::linalg::vector_norm((x.view(), 3))), 91.0f64.powf(1.0 / 3.0)), "p = 3");

    // axes and keepdims on a matrix: the row sums and the column sums
    let m = rt::asarray((vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3].c(), &dev)).into_dim::<Ix2>();
    let rows = rt::linalg::vector_norm((m.view(), (1, AxesIndex::Val(1))));
    assert_eq!(rows.shape(), &[2], "row norms, shape");
    assert_eq!(host_nd(&rows), vec![6.0, 15.0], "row sums of |x|");
    let cols = rt::linalg::vector_norm((m.view(), (1, AxesIndex::Val(0), true)));
    assert_eq!(cols.shape(), &[1, 3], "column norms, keepdims");
    assert_eq!(host_nd(&cols), vec![5.0, 7.0, 9.0], "column sums of |x|");
    assert!(near(val(&rt::linalg::vector_norm(m.view())), 91.0f64.sqrt()), "all axes");
    // a single axis of a 2-D input keeps the other one
    let inf_each = rt::linalg::vector_norm((m.view(), (f64::INFINITY, AxesIndex::Val(1))));
    assert_eq!(host_nd(&inf_each), vec![3.0, 6.0], "row maxima");

    // the refusals: the matrix-only orders and a bad axis (even when empty)
    let fro = format!("{}", rt::linalg::vector_norm_f((x.view(), "fro")).expect_err("'fro' must fail"));
    assert!(fro.contains("InvalidValue"), "'fro' message: {fro}");
    let nuc = format!("{}", rt::linalg::vector_norm_f((x.view(), "nuc")).expect_err("'nuc' must fail"));
    assert!(nuc.contains("InvalidValue"), "'nuc' message: {nuc}");
    let empty = rt::asarray((Vec::<f64>::new(), [0usize, 3].c(), &dev)).into_dim::<Ix2>();
    let bad_axis = rt::linalg::vector_norm_f((empty.view(), (2, AxesIndex::Val(9))))
        .expect_err("axis 9 must fail on an empty input");
    assert!(format!("{bad_axis}").contains("AxisError"), "bad axis message: {bad_axis}");
    // a normed region with a zero-size dimension is 0, not an error
    let zero_size = rt::linalg::vector_norm((empty.view(), (2, AxesIndex::Val(1))));
    assert_eq!(zero_size.shape(), &[0], "empty batch, shape");
}

/// `qr` under both device orders: the matrix axes follow the device order, so a
/// stack's batch sits at opposite ends; every slice still factorizes into
/// `A = Q R` with an orthonormal `Q`, in both modes.
#[test]
fn qr_entry_serves_both_device_orders() {
    require_device!();
    let mut dev = DeviceCuda::default().new_stream();
    let (m, n, batch) = (4usize, 2usize, 3usize);
    let data: Vec<f64> = (0..m * n * batch).map(|j| ((j * 7 + 3) % 11) as f64 - 5.0).collect();
    for order in [RowMajor, ColMajor] {
        dev.set_default_order(order);
        let shape = match order {
            RowMajor => vec![batch, m, n],
            _ => vec![m, n, batch],
        };
        let a = rt::asarray((data.clone(), shape.clone(), &dev)).into_dim::<Ix3>();
        for mode in [QrMode::Reduced, QrMode::Complete] {
            let q_cols = match mode {
                QrMode::Reduced => n,
                _ => m,
            };
            let result = rt::linalg::qr((a.view(), mode));
            let expected = match order {
                RowMajor => (vec![batch, m, q_cols], vec![batch, q_cols, n]),
                _ => (vec![m, q_cols, batch], vec![q_cols, n, batch]),
            };
            assert_eq!(result.q.shape(), &expected.0[..], "Q shape, {order:?}/{mode:?}");
            assert_eq!(result.r.shape(), &expected.1[..], "R shape, {order:?}/{mode:?}");
            for kk in 0..batch {
                let (q_k, r_k, a_k) = match order {
                    RowMajor => (result.q.i((kk, .., ..)), result.r.i((kk, .., ..)), a.i((kk, .., ..))),
                    _ => (result.q.i((.., .., kk)), result.r.i((.., .., kk)), a.i((.., .., kk))),
                };
                assert!(
                    rt::allclose(rt::matmul(&q_k, &r_k), &a_k, Some(1e-12)),
                    "A = Q R, slice {kk}, {order:?}/{mode:?}"
                );
                let gram = rt::matmul(q_k.t().into_owned(), q_k);
                let eye_k: Tensor<f64, DeviceCuda, Ix2> = rt::eye((q_cols, &dev)).into_dim::<Ix2>();
                assert!(rt::allclose(gram, eye_k.view(), Some(1e-12)), "Q^T Q = I, slice {kk}, {order:?}/{mode:?}");
            }
        }
    }
    dev.set_default_order(RowMajor);
}

/// `svd`, `svdvals`, `pinv` and `matrix_rank` under both device orders: the
/// matrix axes follow the order, so a stack's batch sits at opposite ends, and
/// every slice meets its identity (`svdvals` the values of `svd`, `A A^+ A = A`
/// for the pseudo-inverse, the value count for the rank).
#[test]
fn svd_family_entries_serve_both_device_orders() {
    require_device!();
    let mut dev = DeviceCuda::default().new_stream();
    // a wide stack: the arm the device's `Xgesvd` reaches through the
    // conjugate transpose
    let (m, n, batch) = (3usize, 4usize, 2usize);
    let k = m.min(n);
    let data: Vec<f64> = (0..m * n * batch).map(|j| ((j * 7 + 3) % 11) as f64 - 5.0).collect();
    for order in [RowMajor, ColMajor] {
        dev.set_default_order(order);
        let shape = match order {
            RowMajor => vec![batch, m, n],
            _ => vec![m, n, batch],
        };
        let a = rt::asarray((data.clone(), shape, &dev)).into_dim::<Ix3>();
        let svd = rt::linalg::svd((a.view(), false));
        let expected = match order {
            RowMajor => (vec![batch, k], vec![batch, m, k], vec![batch, k, n]),
            _ => (vec![k, batch], vec![m, k, batch], vec![k, n, batch]),
        };
        assert_eq!(svd.s.shape(), &expected.0[..], "s shape, {order:?}");
        assert_eq!(svd.u.shape(), &expected.1[..], "u shape, {order:?}");
        assert_eq!(svd.vt.shape(), &expected.2[..], "vt shape, {order:?}");
        let values = rt::linalg::svdvals(a.view());
        assert_eq!(values.shape(), svd.s.shape(), "svdvals shape, {order:?}");
        let pinv = rt::linalg::pinv(a.view());
        let pinv_shape = match order {
            RowMajor => vec![batch, n, m],
            _ => vec![n, m, batch],
        };
        assert_eq!(pinv.pinv.shape(), &pinv_shape[..], "pinv shape, {order:?}");
        let rank = rt::linalg::matrix_rank((a.view(), None));
        assert_eq!(rank.shape(), &[batch][..], "matrix_rank shape, {order:?}");
        let mut max_rank = 0;
        for kk in 0..batch {
            let (s_k, vals_k, a_k, u_k, vt_k, pinv_k) = match order {
                RowMajor => (
                    svd.s.i((kk, ..)),
                    values.i((kk, ..)),
                    a.i((kk, .., ..)),
                    svd.u.i((kk, .., ..)),
                    svd.vt.i((kk, .., ..)),
                    pinv.pinv.i((kk, .., ..)),
                ),
                _ => (
                    svd.s.i((.., kk)),
                    values.i((.., kk)),
                    a.i((.., .., kk)),
                    svd.u.i((.., .., kk)),
                    svd.vt.i((.., .., kk)),
                    pinv.pinv.i((.., .., kk)),
                ),
            };
            assert!(rt::allclose(&vals_k, &s_k, Some(1e-14)), "svdvals meets svd, slice {kk}, {order:?}");
            let rebuild = rt::matmul(rt::matmul(&u_k, rt::diag(&s_k)), &vt_k);
            assert!(rt::allclose(&rebuild, &a_k, Some(1e-11)), "A = U S Vt, slice {kk}, {order:?}");
            let apa = rt::matmul(rt::matmul(&a_k, &pinv_k), &a_k);
            assert!(rt::allclose(&apa, &a_k, Some(1e-10)), "A A^+ A = A, slice {kk}, {order:?}");
            let r = rank.i(kk).to_scalar();
            assert!(r <= k, "rank at most {k}, slice {kk}, {order:?}: {r}");
            max_rank = max_rank.max(r);
        }
        assert_eq!(pinv.rank, max_rank, "the pseudo-inverse reports the largest slice rank, {order:?}");
    }
    dev.set_default_order(RowMajor);
}

/// What the results own, the CPU's cells: an input consumed in place borrows
/// its buffer, a read-only input is solved into one fresh buffer.
#[cfg(feature = "alloc_trace")]
#[test]
fn entries_own_what_the_cpu_result_owns() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 6usize;
    let a_data = matrix(true, 0, n);
    let b_data: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 / 4.0).collect();
    let a = || rt::asarray((a_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let b = || rt::asarray((b_data.clone(), [n].c(), &dev)).into_dim::<Ix1>();

    // warm-up: the first poisons-mode call creates the stream's record slot
    drop(rt::linalg::cho_factor(a().view()));
    drop(rt::linalg::cho_solve((&rt::linalg::cho_factor(a().view()), &b())));
    drop(rt::linalg::solve_triangular((a().view(), b().view(), Lower)));

    witness!(1, "cholesky, immutable a: one buffer", rt::linalg::cholesky(a().view()));
    let mut am = a();
    witness!(0, "cholesky, mutable a: in place", rt::linalg::cholesky(am.view_mut()));
    let factors = rt::linalg::cho_factor(a().view());
    witness!(1, "cho_solve, read-only b: one fresh solution", rt::linalg::cho_solve((&factors, &b())));
    let mut bm = b();
    witness!(0, "cho_solve, mutable b: in place", rt::linalg::cho_solve((&factors, bm.view_mut())));
    witness!(
        1,
        "solve_triangular, read-only b: one fresh solution",
        rt::linalg::solve_triangular((a().view(), b().view(), Lower))
    );
    let mut bm = b();
    witness!(
        0,
        "solve_triangular, mutable b: in place",
        rt::linalg::solve_triangular((a().view(), bm.view_mut(), Lower))
    );

    // qr never writes a result back: the factorized buffer is scratch either
    // way, so both cells own the two fresh outputs
    witness!(2, "qr, immutable a: Q and R fresh", rt::linalg::qr(a().view()));
    let mut am = a();
    witness!(2, "qr, mutable a: Q and R fresh", rt::linalg::qr(am.view_mut()));
}

/* #region the eigh entries */

/// A symmetric stack slot (the lower triangle of `matrix`, mirrored) so the
/// residual `A V = V Λ` holds for the whole matrix.
fn sym(ok: bool, k: usize, n: usize) -> Vec<f64> {
    let m = matrix(ok, k, n);
    (0..n * n).map(|idx| m[(idx / n).max(idx % n) * n + (idx / n).min(idx % n)]).collect()
}

/// A Hermitian `c32` slot of the `sym` family: the real part symmetric, the
/// imaginary part antisymmetric (diagonal real), so the conjugation path is
/// exercised.
fn herm_c32(ok: bool, k: usize, n: usize) -> Vec<Complex<f32>> {
    let s = sym(ok, k, n);
    let g = |i: usize, j: usize| ((k + i + 2 * j) % 5) as f32 / 5.0;
    (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            Complex::new(s[idx] as f32, if i == j { 0.0 } else { g(i, j) - g(j, i) })
        })
        .collect()
}

/// `max |A V − V Λ|` over every slot of a stack, in the device order.
fn eigh_residual(a: &[Vec<f64>], w: &[f64], v: &[f64], n: usize, batch: usize, order: FlagOrder) -> f64 {
    let mut worst = 0.0f64;
    for k in 0..batch {
        for i in 0..n {
            for j in 0..n {
                let wk = match order {
                    RowMajor => w[k * n + j],
                    ColMajor => w[j * batch + k],
                };
                let vk = |r: usize, c: usize| match order {
                    RowMajor => v[k * n * n + r * n + c],
                    ColMajor => v[r * n * batch + c * batch + k],
                };
                let avj: f64 = (0..n).map(|t| a[k][i * n + t] * vk(t, j)).sum();
                worst = worst.max((avj - vk(i, j) * wk).abs());
            }
        }
    }
    worst
}

/// The stack entries under both device orders: `eigenvalues` carries the batch
/// shape, every slot satisfies `A V = V Λ`, `eigvalsh` returns the same
/// spectrum, and the in-place form writes `V` into the caller's buffer.
#[test]
fn eigh_entries_stack_both_orders() {
    require_device!();
    let (n, batch) = (5usize, 3usize);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default().new_stream();
        dev.set_default_order(order);
        let slots: Vec<Vec<f64>> = (0..batch).map(|k| sym(true, k, n)).collect();
        let a = stack(&dev, &slots, n);

        let res = rt::linalg::eigh_f(a.view()).expect("eigh");
        let w_shape = match order {
            RowMajor => vec![batch, n],
            ColMajor => vec![n, batch],
        };
        assert_eq!(res.eigenvalues.shape().as_slice(), w_shape.as_slice(), "eigenvalues shape, {order:?}");
        assert_eq!(res.eigenvectors.shape().as_slice(), a.shape().as_slice(), "eigenvectors shape, {order:?}");
        let w: Vec<f64> = host_nd(&res.eigenvalues);
        let v: Vec<f64> = host_nd(&res.eigenvectors);
        let resid = eigh_residual(&slots, &w, &v, n, batch, order);
        assert!(resid < 1e-11, "eigh residual {resid}, {order:?}");
        for k in 0..batch {
            let slot_w: Vec<f64> = match order {
                RowMajor => w[k * n..(k + 1) * n].to_vec(),
                ColMajor => (0..n).map(|j| w[j * batch + k]).collect(),
            };
            assert!(slot_w.windows(2).all(|p| p[0] <= p[1]), "ascending spectrum, slot {k}, {order:?}");
        }

        // eigvalsh: the same spectrum, no eigenvectors
        let w2: Vec<f64> = host_nd(&rt::linalg::eigvalsh_f(a.view()).expect("eigvalsh"));
        let err = w.iter().zip(&w2).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-11, "eigvalsh disagrees with eigh by {err}, {order:?}");

        // the input is intact after the read-only forms
        let a_after: Vec<f64> = host_nd(&a);
        let a_before: Vec<f64> = host_nd(&stack(&dev, &slots, n));
        assert_eq!(a_after, a_before, "a read-only input is not overwritten, {order:?}");

        // the in-place form: the caller's buffer holds V afterwards
        let mut a_in = stack(&dev, &slots, n);
        let res = rt::linalg::eigh_f((a_in.view_mut(), Lower)).expect("in-place eigh");
        drop(res);
        let v_in: Vec<f64> = host_nd(&a_in);
        // eigenvector signs are not unique: the in-place form may negate a column
        // against the allocating form, so compare per column up to a sign
        let idx = |k: usize, i: usize, j: usize| match order {
            RowMajor => k * n * n + i * n + j,
            ColMajor => i * n * batch + j * batch + k,
        };
        let mut err = 0.0f64;
        for k in 0..batch {
            for j in 0..n {
                for i in 0..n {
                    let (x, y) = (v[idx(k, i, j)], v_in[idx(k, i, j)]);
                    err = err.max((x - y).abs().min((x + y).abs()));
                }
            }
        }
        assert!(err < 1e-12, "the mutable form must write V into its buffer ({err}), {order:?}");
        assert!(
            crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(),
            "a clean stack records nothing, {order:?}"
        );
    }
}

/// `f32` and `c32` go through the eigh entries (the shared body is f64/c64):
/// the residual of each result, `eigvalsh` agreeing with `eigh`, and the
/// ascending order.
#[test]
fn eigh_entries_serve_f32_and_c32() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 4usize;

    // f32: the real symmetric slot, the residual taken in f64
    let a_data: Vec<f32> = sym(true, 0, n).iter().map(|&v| v as f32).collect();
    let a = rt::asarray((a_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let res = rt::linalg::eigh_f(a.view()).expect("f32 eigh");
    let w: Vec<f32> = host_nd(&res.eigenvalues);
    assert!(w.iter().all(|x| x.is_finite()), "f32 w = {w:?}");
    assert!(w.windows(2).all(|p| p[0] <= p[1]), "f32: w not ascending, {w:?}");
    let v: Vec<f32> = host_nd(&res.eigenvectors);
    let mut worst = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let av: f64 = (0..n).map(|t| a_data[i * n + t] as f64 * v[t * n + j] as f64).sum();
            worst = worst.max((av - v[i * n + j] as f64 * w[j] as f64).abs());
        }
    }
    assert!(worst < 1e-4, "f32 eigh residual {worst}");
    let w2: Vec<f32> = host_nd(&rt::linalg::eigvalsh_f(a.view()).expect("f32 eigvalsh"));
    let err = w.iter().zip(&w2).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(err < 1e-4, "f32 eigvalsh disagrees with eigh by {err}");

    // c32: the Hermitian slot, so the residual is complex
    let a_data = herm_c32(true, 0, n);
    let a = rt::asarray((a_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let res = rt::linalg::eigh_f(a.view()).expect("c32 eigh");
    let w: Vec<f32> = host_nd(&res.eigenvalues);
    assert!(w.iter().all(|x| x.is_finite()), "c32 w = {w:?}");
    assert!(w.windows(2).all(|p| p[0] <= p[1]), "c32: w not ascending, {w:?}");
    let v: Vec<Complex<f32>> = host_nd(&res.eigenvectors);
    let mut worst = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let av: Complex<f32> = (0..n).map(|t| a_data[i * n + t] * v[t * n + j]).sum();
            worst = worst.max((av - v[i * n + j] * Complex::new(w[j], 0.0)).norm() as f64);
        }
    }
    assert!(worst < 1e-4, "c32 eigh residual {worst}");
    let w2: Vec<f32> = host_nd(&rt::linalg::eigvalsh_f(a.view()).expect("c32 eigvalsh"));
    let err = w.iter().zip(&w2).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(err < 1e-4, "c32 eigvalsh disagrees with eigh by {err}");
}

/// The generalized entries: `a v = λ b v` with the batch of `b` broadcast
/// against `a`'s (a `(1)` batch), for the three pencils; the residual is
/// checked per itype.
#[test]
fn generalized_eigh_entries_broadcast_b() {
    require_device!();
    let (n, batch) = (5usize, 3usize);
    let mut dev = DeviceCuda::default().new_stream();
    dev.set_default_order(RowMajor);
    let a_slots: Vec<Vec<f64>> = (0..batch).map(|k| sym(true, k, n)).collect();
    // a positive-definite b: Aᵀ A + n I on the slot-0 matrix
    let m = sym(true, 0, n);
    let b_slot: Vec<f64> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            (0..n).map(|t| m[t * n + i] * m[t * n + j]).sum::<f64>() + if i == j { n as f64 } else { 0.0 }
        })
        .collect();
    let a = stack(&dev, &a_slots, n);
    let b = stack(&dev, std::slice::from_ref(&b_slot), n);
    assert_eq!(b.shape().as_slice(), &[1, n, n]);

    for itype in [1, 2, 3] {
        let res = rt::linalg::eigh_f((a.view(), b.view(), Lower, itype)).expect("generalized eigh");
        assert_eq!(res.eigenvalues.shape().as_slice(), &[batch, n], "itype {itype}");
        assert_eq!(res.eigenvectors.shape().as_slice(), &[batch, n, n], "itype {itype}");
        let w: Vec<f64> = host_nd(&res.eigenvalues);
        let v: Vec<f64> = host_nd(&res.eigenvectors);
        let mut worst = 0.0f64;
        for k in 0..batch {
            let vk = |r: usize, c: usize| v[k * n * n + r * n + c];
            for i in 0..n {
                for j in 0..n {
                    let bv = |r: usize| (0..n).map(|t| b_slot[r * n + t] * vk(t, j)).sum::<f64>();
                    let lhs = match itype {
                        1 => (0..n).map(|t| a_slots[k][i * n + t] * vk(t, j)).sum::<f64>(),
                        2 => (0..n).map(|t| a_slots[k][i * n + t] * bv(t)).sum::<f64>(),
                        _ => (0..n)
                            .map(|t| b_slot[i * n + t] * (0..n).map(|u| a_slots[k][t * n + u] * vk(u, j)).sum::<f64>())
                            .sum::<f64>(),
                    };
                    let rhs = if itype == 1 { bv(i) } else { vk(i, j) };
                    worst = worst.max((lhs - rhs * w[k * n + j]).abs());
                }
            }
        }
        assert!(worst < 1e-9, "generalized eigh itype {itype}: residual {worst}");
        let w2: Vec<f64> =
            host_nd(&rt::linalg::eigvalsh_f((a.view(), b.view(), Lower, itype)).expect("generalized eigvalsh"));
        let err = w.iter().zip(&w2).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-9, "generalized eigvalsh disagrees with eigh ({err}), itype {itype}");
    }
    // itype outside 1..=3 is refused before any call
    let err = rt::linalg::eigh_f((a.view(), b.view(), Lower, 0)).err().expect("itype 0 refused");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
    let err = rt::linalg::eigvalsh_f((a.view(), b.view(), Lower, 4)).expect_err("itype 4 refused");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
}

/// A non-positive-definite `b` fails the generalized eigensolver: the first
/// failed slice is recorded by index, its eigenvalues AND eigenvectors are
/// NaN, the earlier slots are intact; under `linalg_check_info` the call
/// raises naming the slice.
#[test]
fn generalized_eigh_info_contract_through_the_entries() {
    require_device!();
    let (n, batch) = (4usize, 4usize);
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default().new_stream();
        dev.set_default_order(order);
        let a = stack(&dev, &(0..batch).map(|k| sym(true, k, n)).collect::<Vec<_>>(), n);
        // slots 1 and 3 of b are not positive definite (a negative second pivot)
        let b = stack(&dev, &(0..batch).map(|k| sym(k != 1 && k != 3, k, n)).collect::<Vec<_>>(), n);

        let res = rt::linalg::eigh_f((a.view(), b.view(), Lower, 1)).expect("the default policy returns");
        let w: Vec<f64> = host_nd(&res.eigenvalues);
        let v: Vec<f64> = host_nd(&res.eigenvectors);
        let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("the failure is recorded");
        assert_eq!((poison.routine, poison.slice), ("Lapack SYGVD", 1), "{order:?}");
        assert!(poison.info > 0, "{order:?}");
        assert!(
            crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(),
            "the query clears the record, {order:?}"
        );
        for k in 0..batch {
            // the eigenvalues are a 1-D slot (batch axis first under RowMajor,
            // last under ColMajor), the eigenvectors a 2-D one
            let w_k: Vec<f64> = (0..n)
                .map(|j| match order {
                    RowMajor => w[k * n + j],
                    ColMajor => w[j * batch + k],
                })
                .collect();
            let v_k: Vec<f64> = host_nd(&slot(&res.eigenvectors, k, order));
            if k == 1 || k == 3 {
                assert!(w_k.iter().all(|x| x.is_nan()), "NaN eigenvalues, slot {k}, {order:?}");
                assert!(v_k.iter().all(|x| x.is_nan()), "NaN eigenvectors, slot {k}, {order:?}");
            } else {
                assert!(w_k.iter().all(|x| x.is_finite()), "finite eigenvalues, slot {k}, {order:?}");
            }
        }
        drop((w, v));

        // the flag raises instead, naming the slice
        let mut flags = CudaRuntimeFlags::default();
        flags.linalg_check_info = true;
        let dev_ci = dev.clone().with_flags(flags);
        let a = stack(&dev_ci, &(0..batch).map(|k| sym(true, k, n)).collect::<Vec<_>>(), n);
        let b = stack(&dev_ci, &(0..batch).map(|k| sym(k != 1 && k != 3, k, n)).collect::<Vec<_>>(), n);
        let err = rt::linalg::eigh_f((a.view(), b.view(), Lower, 1)).err().expect("raised");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
        let msg = format!("{err}");
        assert!(msg.contains("Lapack SYGVD") && msg.contains("slice 1"), "{msg}");
        assert!(
            crate::rt_backend::linalg::poisoned_f(&dev_ci).unwrap().is_none(),
            "the check path records nothing, {order:?}"
        );
        // eigvalsh through the same failing pencil
        let err = rt::linalg::eigvalsh_f((a.view(), b.view(), Lower, 1)).expect_err("raised through eigvalsh");
        assert!(format!("{err}").contains("slice 1"), "{err}");
    }
}

/// A failed complex pencil is NaN in both components of the eigenvectors and
/// in the real eigenvalues; the failure is recorded with its info.
#[test]
fn failed_c32_pencil_is_nan_in_both_components() {
    require_device!();
    let dev = DeviceCuda::default().new_stream();
    let n = 4usize;
    let a_data = herm_c32(true, 0, n);
    // the identity with a negative pivot at (1, 1): `b` is not positive definite
    let b_data: Vec<Complex<f32>> = (0..n * n)
        .map(|idx| {
            let v = if idx / n != idx % n {
                0.0
            } else if idx == n + 1 {
                -1.0
            } else {
                1.0
            };
            Complex::new(v, 0.0)
        })
        .collect();
    let a = rt::asarray((a_data, [n, n].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((b_data, [n, n].c(), &dev)).into_dim::<Ix2>();

    let res = rt::linalg::eigh_f((a.view(), b.view(), Lower, 1)).expect("the default policy returns");
    let w: Vec<f32> = host_nd(&res.eigenvalues);
    assert!(w.iter().all(|x| x.is_nan()), "c32: w is NaN, got {w:?}");
    let v: Vec<Complex<f32>> = host_nd(&res.eigenvectors);
    assert!(
        v.iter().all(|z| z.re.is_nan() && z.im.is_nan()),
        "c32: a failed pencil is NaN in both components, got {:?}",
        &v[..4]
    );
    let record = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("the failure is recorded");
    assert_eq!((record.routine, record.slice), ("Lapack SYGVD", 0));
    assert!(record.info > 0);
}

/// The argument forms: a set subset is refused, `"ev"`/`"gv"` (drivers the
/// device does not have) are `InvalidValue`, the `eigvals_only` mismatch of
/// each form is `InvalidValue`.
#[test]
fn eigh_argument_forms_refuse_what_the_cpu_refuses() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 4usize;
    let a_data = sym(true, 0, n);
    let b_data = sym(true, 1, n);
    let a = || rt::asarray((a_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let b = || rt::asarray((b_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();

    let err =
        rt::linalg::eigh_f(rt::linalg::EighArgs::default().a(a().view()).subset_by_index((0, 1)).build().unwrap())
            .err()
            .expect("subset refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    let err = rt::linalg::eigvalsh_f(
        rt::linalg::EighArgs::default().a(a().view()).eigvals_only(true).subset_by_value((-1.0, 1.0)).build().unwrap(),
    )
    .map(|_| ())
    .expect_err("subset refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    // the generalized branch carries the same refusal
    let a0 = a();
    let b0 = b();
    let err = rt::linalg::eigh_f(
        rt::linalg::EighArgs::default().a(a0.view()).b(b0.view()).subset_by_index((0, 1)).build().unwrap(),
    )
    .err()
    .expect("generalized subset refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");

    for driver in ["ev", "syev", ""] {
        let err = rt::linalg::eigh_f(rt::linalg::EighArgs::default().a(a().view()).driver(driver).build().unwrap())
            .err()
            .expect("driver refused");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{driver:?}: {err:?}");
    }
    for driver in ["gv", "sygv", "x"] {
        let err = rt::linalg::eigh_f(
            rt::linalg::EighArgs::default().a(a().view()).b(b().view()).driver(driver).build().unwrap(),
        )
        .err()
        .expect("driver refused");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{driver:?}: {err:?}");
    }

    // the eigvals_only mismatch of each form
    let err = rt::linalg::eigh_f(rt::linalg::EighArgs::default().a(a().view()).eigvals_only(true).build().unwrap())
        .err()
        .expect("eigh refuses eigvals_only");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
    let err =
        rt::linalg::eigvalsh_f(rt::linalg::EighArgs::default().a(a().view()).eigvals_only(false).build().unwrap())
            .expect_err("eigvalsh refuses eigvals_only = false");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");

    // the ref impls refuse the form of the other branch (no silently ignored `b`)
    let a0 = a();
    let b0 = b();
    let err = ref_impl_eigh_simple_f(rt::linalg::EighArgs::default().a(a0.view()).b(b0.view()).build().unwrap())
        .err()
        .expect("the standard ref impl refuses `b`");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
    let err = ref_impl_eigh_generalized_f(rt::linalg::EighArgs::default().a(a0.view()).build().unwrap())
        .err()
        .expect("the generalized ref impl needs `b`");
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");

    // the defaults go through: driver unset, eigvals_only false for eigh;
    // the returned eigenvectors borrow `a`, so it outlives them
    let a0 = a();
    let res = rt::linalg::eigh_f(rt::linalg::EighArgs::default().a(a0.view()).build().unwrap())
        .expect("eigh through EighArgs");
    assert_eq!(res.eigenvalues.shape().as_slice(), &[n]);
    let v: Vec<f64> = host_nd(&res.eigenvectors.view());
    let resid = eigh_residual(std::slice::from_ref(&a_data), &host_nd(&res.eigenvalues), &v, n, 1, RowMajor);
    assert!(resid < 1e-11, "EighArgs eigh residual {resid}");
    drop(res);
    let a0 = a();
    let res = rt::linalg::eigvalsh_f(rt::linalg::EighArgs::default().a(a0.view()).eigvals_only(true).build().unwrap())
        .expect("eigvalsh through EighArgs");
    assert_eq!(res.shape().as_slice(), &[n]);
    // the EighArgs_ form (the built struct)
    let a0 = a();
    let args = rt::linalg::EighArgs::default().a(a0.view()).build().unwrap();
    let res = rt::linalg::eigh_f(args).expect("eigh through EighArgs_");
    assert_eq!(res.eigenvalues.shape().as_slice(), &[n]);
}

/// The ownership witness (live buffers with the result alive): `eigh` returns
/// `w` and (for a read-only input) the copy that became `V`; a consumed
/// mutable input is `V` itself, so `w` is the only new buffer. `eigvalsh`
/// returns `w` only either way — its scratch copy is released inside the call.
#[cfg(feature = "alloc_trace")]
#[test]
fn eigh_entries_own_what_the_cpu_result_owns() {
    require_device!();
    let dev = DeviceCuda::default();
    let n = 5usize;
    let a_data = sym(true, 0, n);
    let b_data = sym(true, 1, n);
    let a = || rt::asarray((a_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let b = || rt::asarray((b_data.clone(), [n, n].c(), &dev)).into_dim::<Ix2>();
    // warm-up: the first poisons-mode call creates the stream's record slot
    drop(rt::linalg::eigh_f(a().view()));

    witness!(2, "eigh, immutable a: w + the copy that is V", rt::linalg::eigh_f(a().view()));
    let mut am = a();
    witness!(1, "eigh, mutable a: w only", rt::linalg::eigh_f((am.view_mut(), Lower)));
    // the scratch copy of a read-only `a` does not survive the call: only `w` is returned
    witness!(1, "eigvalsh, immutable a: w only (the scratch copy is released)", rt::linalg::eigvalsh_f(a().view()));
    let mut am = a();
    witness!(1, "eigvalsh, mutable a: w only", rt::linalg::eigvalsh_f((am.view_mut(), Lower)));
    // the generalized form allocates both stacks; b is read-only
    witness!(2, "generalized eigh: the w and v stacks", rt::linalg::eigh_f((a().view(), b().view(), Lower, 1)));
    witness!(1, "generalized eigvalsh: the w stack", rt::linalg::eigvalsh_f((a().view(), b().view(), Lower, 1)));
}
/* #endregion */

/* #region lu family */

type CuMat = Tensor<f64, DeviceCuda, Ix2>;
type CuPiv = Tensor<usize, DeviceCuda, Ix1>;
type CuMatD = Tensor<f64, DeviceCuda, IxD>;
type CuPivD = Tensor<usize, DeviceCuda, IxD>;

/// `inv` of [`lu_matrix`] (SciPy).
const INV_REF: [f64; 9] = [1.5, -0.5, 0.0, -3.0, 2.5, -0.5, 1.0, -1.5, 0.5];

/// The `n x n` identity on the device.
fn eye(dev: &DeviceCuda, n: usize) -> Tensor<f64, DeviceCuda, Ix2> {
    let mut flat = vec![0.0; n * n];
    for i in 0..n {
        flat[i * n + i] = 1.0;
    }
    rt::asarray((flat, [n, n].c(), dev)).into_dim::<Ix2>()
}

/// `[[2, 1, 1], [4, 3, 3], [8, 7, 9]]`, whose `?getrf` swaps rows (0, 2) and
/// then (1, 2): the LAPACK (SciPy) reference factors are `A = L[P] @ U`.
const LU_P: [usize; 3] = [1, 2, 0];
const LU_L: [f64; 9] = [1.0, 0.0, 0.0, 0.25, 1.0, 0.0, 0.5, 2.0 / 3.0, 1.0];
const LU_U: [f64; 9] = [8.0, 7.0, 9.0, 0.0, -0.75, -1.25, 0.0, 0.0, -2.0 / 3.0];
/// The 0-based `?getrf` pivots of the same matrix, `piv[i] >= i`.
const LU_PIV: [usize; 3] = [2, 2, 2];

fn lu_matrix(dev: &DeviceCuda) -> Tensor<f64, DeviceCuda, Ix2> {
    rt::asarray((vec![2.0, 1.0, 1.0, 4.0, 3.0, 3.0, 8.0, 7.0, 9.0], [3, 3].c(), dev)).into_dim::<Ix2>()
}

fn assert_close(got: &[f64], want: &[f64], at: &str) {
    assert_eq!(got.len(), want.len(), "length, {at}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-13, "{at}[{k}]: {g} vs {w}");
    }
}

/// `lu` and `lu_factor` reproduce the LAPACK factors and the 0-based pivots
/// (`?getrf` on the device), and the packed form carries `L`'s multipliers
/// below the diagonal of `U`.
#[test]
fn lu_family_returns_the_lapack_factors() {
    require_device!();
    let dev = DeviceCuda::default();
    let a = lu_matrix(&dev);
    let (p, l, u): (CuPiv, CuMat, CuMat) = rt::linalg::lu(a.view()).into();
    assert_eq!(host_nd(&p), LU_P);
    assert_close(&host_nd(&l), &LU_L, "l");
    assert_close(&host_nd(&u), &LU_U, "u");

    // permute_l: the permuted unit-lower factor and the same u
    let (pl, u2): (CuMat, CuMat) = rt::linalg::lu((a.view(), true)).into();
    let pl_host = host_nd(&pl);
    for i in 0..3 {
        for j in 0..3 {
            assert!((pl_host[i * 3 + j] - LU_L[LU_P[i] * 3 + j]).abs() < 1e-13, "pl ({i}, {j})");
        }
    }
    assert_close(&host_nd(&u2), &LU_U, "u (permute_l)");

    let packed: LuFactorResult<CuMat, CuPiv> = rt::linalg::lu_factor(a.view());
    assert_eq!(host_nd(&packed.piv), LU_PIV);
    let lu = host_nd(&packed.lu);
    for i in 0..3 {
        for j in 0..3 {
            let want = if i > j { LU_L[i * 3 + j] } else { LU_U[i * 3 + j] };
            assert!((lu[i * 3 + j] - want).abs() < 1e-13, "packed lu ({i}, {j})");
        }
    }
}

/// Both factor forms of `lu_solve` give the same solution: the packed
/// `(lu, piv)` and the explicit `(&LuResult, b)`, where the row-index
/// permutation is turned back into a swap sequence on the device.
#[test]
fn lu_solve_serves_both_factor_forms() {
    require_device!();
    let dev = DeviceCuda::default();
    let a = lu_matrix(&dev);
    let b = rt::asarray((vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2].c(), &dev)).into_dim::<Ix2>();
    let packed: LuFactorResult<CuMat, CuPiv> = rt::linalg::lu_factor(a.view());
    let x = rt::linalg::lu_solve((&packed.lu, &packed.piv, &b));
    assert_close(&host_nd(&x), &[1.5, -0.5, -3.5, 2.0, 1.5, -1.0], "x");
    let xt = rt::linalg::lu_solve((&packed.lu, &packed.piv, &b, FlagTrans::T));
    assert_close(&host_nd(&xt), &[2.5, -2.0, -2.0, 1.0, 0.5, 0.0], "x (transposed)");

    let factors: LuResult<Option<CuPiv>, CuMat, CuMat> = rt::linalg::lu(a.view());
    let xf = rt::linalg::lu_solve((&factors, &b));
    assert_close(&host_nd(&xf), &host_nd(&x), "factor form");
    let xft = rt::linalg::lu_solve((&factors, &b, FlagTrans::T));
    assert_close(&host_nd(&xft), &host_nd(&xt), "factor form (transposed)");
    // the solution really solves A x = b
    let residual = (rt::matmul(a.view(), x.view()) - b.view()).abs().max_f().unwrap();
    assert!(residual < 1e-13, "residual {residual}");
}

/// The stacked forms follow the device order: every slice is the 2-D result,
/// and `lu_solve` broadcasts a shared `b` over the factors' batch.
#[test]
fn lu_family_stack_matches_the_slices() {
    require_device!();
    let dev = DeviceCuda::default();
    let order = dev.default_order();
    let a0 = vec![2.0, 1.0, 1.0, 4.0, 3.0, 3.0, 8.0, 7.0, 9.0];
    // the second slice has one swap only
    let a1 = vec![0.0, 1.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 4.0];
    let stack = stack(&dev, &[a0.clone(), a1.clone()], 3);
    let packed: LuFactorResult<CuMatD, CuPivD> = rt::linalg::lu_factor(stack.view());
    let piv_shape: Vec<usize> = match order {
        RowMajor => vec![2, 3],
        ColMajor => vec![3, 2],
    };
    assert_eq!(packed.piv.shape(), piv_shape.as_slice());
    for (k, data) in [a0, a1].into_iter().enumerate() {
        let slice = rt::asarray((data, [3, 3].c(), &dev)).into_dim::<Ix2>();
        let single: LuFactorResult<CuMat, CuPiv> = rt::linalg::lu_factor(slice.view());
        let piv2 = packed.piv.view().into_dim::<Ix2>();
        let piv: Vec<usize> = match order {
            RowMajor => host_nd(&piv2.i((k, ..))),
            ColMajor => host_nd(&piv2.i((.., k))),
        };
        assert_eq!(piv, host_nd(&single.piv), "piv slot {k}");
        assert_close(&host_nd(&slot(&packed.lu, k, order)), &host_nd(&single.lu), &format!("lu slot {k}"));
    }

    // a shared b over the batch: the explicit factor form of the stack
    let b = rt::asarray((vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2].c(), &dev)).into_dim::<Ix2>();
    let factors: LuResult<Option<CuPivD>, CuMatD, _> = rt::linalg::lu(stack.view());
    let x = rt::linalg::lu_solve((&factors, b.view().i((None, .., ..)), FlagTrans::N));
    let want: Vec<usize> = match order {
        RowMajor => vec![2, 3, 2],
        ColMajor => vec![3, 2, 2],
    };
    assert_eq!(x.shape(), want.as_slice());
}
/* #endregion */

/* #region det family */

/// `[[1 + i, 2], [3, 4]]`'s inverse (NumPy), the complex case.
const INV_C64: [(f64, f64); 4] = [(-0.4, -0.8), (0.2, 0.4), (0.3, 0.6), (0.1, -0.3)];

/// `det`, `slogdet` and `inv` agree with the dense reference: three values of
/// the same matrix, the four factor-entry points of `inv` checked through
/// `A A^-1 = I`, and the complex sign.
#[test]
fn det_slogdet_and_inv_match_the_reference() {
    require_device!();
    let dev = DeviceCuda::default();
    let a = lu_matrix(&dev);

    let det = host_nd(&rt::linalg::det(a.view()));
    assert!((det[0] - 4.0).abs() < 1e-13, "det {}", det[0]);

    let res = rt::linalg::slogdet(a.view());
    let sign = host_nd(&res.sign);
    let logabs = host_nd(&res.logabsdet);
    assert!((sign[0] - 1.0).abs() < 1e-13, "sign {}", sign[0]);
    assert!((logabs[0] - 4.0f64.ln()).abs() < 1e-13, "logabsdet {}", logabs[0]);

    let inv: Vec<f64> = host_nd(&rt::linalg::inv(a.view()));
    assert_close(&inv, &INV_REF, "inv");
    let inv_t = rt::asarray((inv, [3, 3].c(), &dev)).into_dim::<Ix2>();
    let resid = (rt::matmul(a.view(), inv_t.view()) - eye(&dev, 3)).abs().max_f().unwrap();
    assert!(resid < 1e-13, "A A^-1 residual {resid}");

    // the complex sign: det = -2 + 4i of [[1 + i, 2], [3, 4]]
    let z = rt::asarray((
        vec![Complex::new(1.0, 1.0), Complex::new(2.0, 0.0), Complex::new(3.0, 0.0), Complex::new(4.0, 0.0)],
        [2, 2].c(),
        &dev,
    ))
    .into_dim::<Ix2>();
    let zres = rt::linalg::slogdet(z.view());
    let zsign: Vec<Complex<f64>> = host_nd(&zres.sign);
    let zlog: Vec<f64> = host_nd(&zres.logabsdet);
    let want_sign = Complex::new(-2.0, 4.0) / 20.0f64.sqrt();
    let (ds, dl) = ((zsign[0] - want_sign).norm(), (zlog[0] - 20.0f64.sqrt().ln()).abs());
    assert!(ds < 1e-13 && dl < 1e-13, "complex slogdet {ds} {dl}");
    let zdet: Vec<Complex<f64>> = host_nd(&rt::linalg::det(z.view()));
    assert!((zdet[0] - Complex::new(-2.0, 4.0)).norm() < 1e-13, "complex det {}", zdet[0]);
    let zinv: Vec<Complex<f64>> = host_nd(&rt::linalg::inv(z.view()));
    for (k, (re, im)) in INV_C64.into_iter().enumerate() {
        let got = zinv[k];
        assert!((got - Complex::new(re, im)).norm() < 1e-13, "complex inv [{k}] {got}");
    }

    // a singular slice is `?getrf`'s `info = 2`; under the default policy the
    // poison kernel records it instead of syncing, and the entry still returns
    let sdev = DeviceCuda::default().new_stream();
    let sing = rt::asarray((vec![1.0, 2.0, 2.0, 4.0], [2, 2].c(), &sdev)).into_dim::<Ix2>();
    let _ = rt::linalg::det_f(sing.view());
    let record = crate::rt_backend::linalg::poisoned_f(&sdev).unwrap();
    assert!(record.is_some(), "the singular factor is recorded");
    let msg = format!("{record:?}");
    assert!(msg.contains("Lapack GETRF") && msg.contains("info: 2"), "{msg}");

    // a non-square input is refused before any driver call
    let rect = rt::asarray((vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &dev)).into_dim::<Ix2>();
    assert!(rt::linalg::det_f(rect.view()).is_err(), "det of a 2x3 matrix");
    assert!(rt::linalg::inv_f(rect.view()).is_err(), "inv of a 2x3 matrix");
}

/// A mutable input is inverted in place; a read-only one leaves the input
/// untouched.
#[test]
fn inv_consumes_an_owned_input_and_spares_a_view() {
    require_device!();
    let dev = DeviceCuda::default();
    let a = lu_matrix(&dev);
    let before: Vec<f64> = host_nd(&a);
    let mut owned = lu_matrix(&dev);
    let out = rt::linalg::inv(owned.view_mut());
    assert_close(&host_nd(&out), &INV_REF, "in place");
    assert_close(&host_nd(&owned), &INV_REF, "the buffer");
    // the view overload only reads
    let inv = rt::linalg::inv(a.view());
    assert_close(&host_nd(&inv), &INV_REF, "view");
    assert_close(&host_nd(&a), &before, "input untouched");
}

/// The stacked entries follow the device order: every slice is the 2-D result,
/// and the batch output keeps the batch shape.
#[test]
fn det_family_stack_matches_the_slices() {
    require_device!();
    let slots =
        vec![vec![2.0, 1.0, 1.0, 4.0, 3.0, 3.0, 8.0, 7.0, 9.0], vec![0.0, 1.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 4.0]];
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default().new_stream();
        dev.set_default_order(order);
        let a = stack(&dev, &slots, 3);

        let det: Vec<f64> = host_nd(&rt::linalg::det(a.view()));
        let res = rt::linalg::slogdet(a.view());
        let (sign, logabs): (Vec<f64>, Vec<f64>) = (host_nd(&res.sign), host_nd(&res.logabsdet));
        let inv = rt::linalg::inv(a.view());
        assert_eq!(det.len(), 2, "det batch shape, {order:?}");
        assert_eq!((sign.len(), logabs.len()), (2, 2), "slogdet batch shape, {order:?}");
        assert_eq!(inv.shape().as_slice(), a.shape().as_slice(), "inv shape, {order:?}");

        for (k, data) in slots.iter().enumerate() {
            let slice = rt::asarray((data.clone(), [3, 3].c(), &dev)).into_dim::<Ix2>();
            let det_k: Vec<f64> = host_nd(&rt::linalg::det(slice.view()));
            assert!((det[k] - det_k[0]).abs() < 1e-13, "det slot {k}, {order:?}");
            let res_k = rt::linalg::slogdet(slice.view());
            let (s_k, l_k): (Vec<f64>, Vec<f64>) = (host_nd(&res_k.sign), host_nd(&res_k.logabsdet));
            assert!((sign[k] - s_k[0]).abs() < 1e-13, "sign slot {k}, {order:?}");
            assert!((logabs[k] - l_k[0]).abs() < 1e-13, "logabsdet slot {k}, {order:?}");
            let inv_k: Vec<f64> = host_nd(&rt::linalg::inv(slice.view()));
            assert_close(&host_nd(&slot(&inv, k, order)), &inv_k, &format!("inv slot {k}, {order:?}"));
        }
    }
}
/// A stack with one singular slot: the failed `?getrf` names that slot, not
/// slice 0, and the three entries fill only the failed slot.
#[test]
fn stacked_singular_getrf_reports_its_slot() {
    require_device!();
    let n = 4usize;
    let singular_row = 3usize;
    let slots: Vec<Vec<f64>> = (0..4)
        .map(|k| {
            let mut m = vec![0.0; n * n];
            for i in 0..n {
                m[i * n + i] = 2.0 + k as f64;
            }
            if k == 2 {
                for j in 0..n {
                    m[singular_row * n + j] = 0.0;
                }
            }
            m
        })
        .collect();

    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default().new_stream();
        dev.set_default_order(order);
        let a = stack(&dev, &slots, n);

        let det = rt::linalg::det_f(a.view()).expect("det");
        let d = host_nd(&det);
        let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("det record");
        assert_eq!(poison.routine, "Lapack GETRF", "{order:?}");
        assert_eq!(poison.slice, 2, "det records the failed slot, {order:?}");
        assert!(poison.info > 0);
        assert!(d[2].is_nan(), "det of the failed slot, {order:?}");
        assert!(d.iter().enumerate().all(|(k, v)| k == 2 || v.is_finite()), "det neighbors, {order:?}");

        let res = rt::linalg::slogdet_f(a.view()).expect("slogdet");
        let (sign, logabs): (Vec<f64>, Vec<f64>) = (host_nd(&res.sign), host_nd(&res.logabsdet));
        let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("slogdet record");
        assert_eq!((poison.routine, poison.slice), ("Lapack GETRF", 2), "{order:?}");
        assert!(sign[2].is_nan() && logabs[2].is_nan(), "slogdet of the failed slot, {order:?}");

        let inv = rt::linalg::inv_f(a.view()).expect("inv");
        let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("inv record");
        assert_eq!((poison.routine, poison.slice), ("Lapack GETRF", 2), "{order:?}");
        let failed = host_nd(&slot(&inv, 2, order));
        assert!(failed.iter().all(|v| v.is_nan()), "inv of the failed slot, {order:?}");
        for k in [0usize, 1, 3] {
            let good = host_nd(&slot(&inv, k, order));
            assert!(good.iter().all(|v| v.is_finite()), "inv neighbor {k}, {order:?}");
        }
    }
}

/// The same failure through `linalg_check_info`: the raised message names the
/// failing slot.
#[test]
fn stacked_singular_getrf_check_info_names_its_slot() {
    require_device!();
    let n = 4usize;
    let slots: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            let mut m = vec![0.0; n * n];
            for i in 0..n {
                m[i * n + i] = 2.0 + k as f64;
            }
            if k == 2 {
                for j in 0..n {
                    m[3 * n + j] = 0.0;
                }
            }
            m
        })
        .collect();
    let mut dev = DeviceCuda::default().new_stream();
    dev.set_default_order(RowMajor);
    let mut flags = CudaRuntimeFlags::default();
    flags.linalg_check_info = true;
    let dev = dev.with_flags(flags);
    let a = stack(&dev, &slots, n);

    let err = rt::linalg::det_f(a.view()).expect_err("det raises");
    let msg = format!("{err}");
    assert!(msg.contains("slice 2") && msg.contains("info = 4"), "{msg}");
    let err = rt::linalg::inv_f(a.view()).expect_err("inv raises");
    assert!(format!("{err}").contains("slice 2"), "{err}");
    assert!(crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(), "the check path records nothing");
}

/// A stacked RHS helper: batch axis first under `RowMajor`, last under
/// `ColMajor`.
fn rhs_stack(dev: &DeviceCuda, slots: &[Vec<f64>], n: usize, nrhs: usize) -> Tensor<f64, DeviceCuda, IxD> {
    let batch = slots.len();
    let mut flat = vec![0.0; batch * n * nrhs];
    for (k, m) in slots.iter().enumerate() {
        for i in 0..n {
            for j in 0..nrhs {
                let idx = match dev.default_order() {
                    RowMajor => (k * n + i) * nrhs + j,
                    ColMajor => i * nrhs * batch + j * batch + k,
                };
                flat[idx] = m[i * nrhs + j];
            }
        }
    }
    let shape = match dev.default_order() {
        RowMajor => vec![batch, n, nrhs],
        ColMajor => vec![n, nrhs, batch],
    };
    rt::asarray((flat, shape.c(), dev))
}

/// A singular `?gesv` names its slot and NaN-fills the failed solution (the
/// RowMajor path used to return the RHS).
#[test]
fn stacked_singular_gesv_reports_its_slot() {
    require_device!();
    let (n, nrhs) = (4usize, 1usize);
    let a_slots: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            let mut m = vec![0.0; n * n];
            for i in 0..n {
                m[i * n + i] = 2.0 + k as f64;
            }
            if k == 1 {
                for j in 0..n {
                    m[3 * n + j] = 0.0;
                }
            }
            m
        })
        .collect();
    let b_slots: Vec<Vec<f64>> = (0..3).map(|_| vec![1.0, 2.0, 3.0, 4.0]).collect();
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default().new_stream();
        dev.set_default_order(order);
        let a = stack(&dev, &a_slots, n);
        let b = rhs_stack(&dev, &b_slots, n, nrhs);
        let x = rt::linalg::solve_general_f((a.view(), b.view())).expect("solve");
        let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("gesv record");
        assert_eq!((poison.routine, poison.slice), ("Lapack GESV", 1), "{order:?}");
        let failed = host_nd(&slot(&x, 1, order));
        assert!(failed.iter().all(|v| v.is_nan()), "the failed solution, {order:?}");
        for k in [0usize, 2] {
            let good = host_nd(&slot(&x, k, order));
            let diag = 2.0 + k as f64;
            for (got, want) in good.iter().zip(&b_slots[k]) {
                assert!((got - want / diag).abs() < 1e-12, "solution slot {k}, {order:?}");
            }
        }
    }
}

/// A singular `?sysv` names its slot; `sysv` already reports both outputs.
#[test]
fn stacked_singular_sysv_reports_its_slot() {
    require_device!();
    let n = 4usize;
    let a_slots: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            let mut m = vec![0.0; n * n];
            for i in 0..n {
                m[i * n + i] = 2.0 + k as f64;
            }
            if k == 1 {
                for i in 0..n {
                    for j in 0..n {
                        if i == 3 || j == 3 {
                            m[i * n + j] = 0.0;
                        }
                    }
                }
            }
            m
        })
        .collect();
    let b_slots: Vec<Vec<f64>> = (0..3).map(|_| vec![1.0, 2.0, 3.0, 4.0]).collect();
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default().new_stream();
        dev.set_default_order(order);
        let a = stack(&dev, &a_slots, n);
        let b = rhs_stack(&dev, &b_slots, n, 1);
        if !crate::F64_SYSV_SOLVE_SUPPORTED {
            // this backend refuses the f64 SYSV solve with a right-hand side before any
            // slice runs (the documented `Xsytrs` NaN refusal); the factor-only control
            // and the input-preservation check live in the crate's refusal tests
            let err = rt::linalg::solve_symmetric_f((a.view(), b.view())).expect_err("f64 sysv solve refused");
            assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}, {order:?}");
            continue;
        }
        let x = rt::linalg::solve_symmetric((a.view(), b.view()));
        let poison = crate::rt_backend::linalg::poisoned_f(&dev).unwrap().expect("sysv record");
        assert_eq!((poison.routine, poison.slice), ("Lapack SYSV", 1), "{order:?}");
        let failed = host_nd(&slot(&x, 1, order));
        assert!(failed.iter().all(|v| v.is_nan()), "the failed solution, {order:?}");
    }
}

/// Shape of a stack of `inner`-shaped slices: the batch axes lead under
/// `RowMajor` and trail under `ColMajor`.
fn stacked_shape(order: FlagOrder, batch: &[usize], inner: &[usize]) -> Vec<usize> {
    match order {
        RowMajor => batch.iter().chain(inner).copied().collect(),
        ColMajor => inner.iter().chain(batch).copied().collect(),
    }
}

/// A zero-filled stack of `inner`-shaped slices in the device order.
fn zeros_stack(dev: &DeviceCuda, batch: &[usize], inner: &[usize]) -> Tensor<f64, DeviceCuda, IxD> {
    rt::zeros_f((stacked_shape(dev.default_order(), batch, inner).c(), dev)).unwrap()
}

/// Empty and zero-size systems: the per-slice `n == 0` returns and the
/// zero-iteration stack loops, under both device orders. Shapes follow the
/// order-dependent stack, `det`/`slogdet` fill their identities, an empty RHS
/// returns an empty solution, and no failure record is left behind.
#[test]
fn empty_systems_take_the_early_returns() {
    require_device!();
    let dev = DeviceCuda::default().new_stream();

    let a: Tensor<f64, DeviceCuda, Ix2> = rt::zeros_f(([0usize, 0], &dev)).unwrap().into_dim::<Ix2>();
    let det = rt::linalg::det_f(a.view()).expect("det 0x0");
    assert_eq!(host_nd(&det), vec![1.0], "det of the empty matrix");
    let res = rt::linalg::slogdet_f(a.view()).expect("slogdet 0x0");
    assert_eq!(host_nd(&res.sign), vec![1.0], "sign of the empty matrix");
    assert_eq!(host_nd(&res.logabsdet), vec![0.0], "log|det| of the empty matrix");
    let inv = rt::linalg::inv_f(a.view()).expect("inv 0x0");
    assert_eq!(inv.shape(), &[0, 0]);
    let ldl = rt::linalg::ldl_f(a.view()).expect("ldl 0x0");
    assert_eq!(ldl.lu.shape(), &[0, 0]);
    let b: Tensor<f64, DeviceCuda, Ix2> = rt::zeros_f(([0usize, 0], &dev)).unwrap().into_dim::<Ix2>();
    let x = rt::linalg::solve_general_f((a.view(), b.view())).expect("solve 0x0");
    assert_eq!(x.shape(), &[0, 0]);
    let x = rt::linalg::solve_symmetric_f((a.view(), b.view())).expect("symmetric solve 0x0");
    assert_eq!(x.shape(), &[0, 0]);

    let batch: Tensor<f64, DeviceCuda, Ix3> = rt::zeros_f(([0usize, 3, 3], &dev)).unwrap().into_dim::<Ix3>();
    let det = rt::linalg::det_f(batch.view()).expect("det empty batch");
    assert_eq!(det.shape(), &[0]);
    let res = rt::linalg::slogdet_f(batch.view()).expect("slogdet empty batch");
    assert_eq!(res.sign.shape(), &[0]);
    let inv = rt::linalg::inv_f(batch.view()).expect("inv empty batch");
    assert_eq!(inv.shape(), &[0, 3, 3]);
    let rhs: Tensor<f64, DeviceCuda, Ix3> = rt::zeros_f(([0usize, 3, 1], &dev)).unwrap().into_dim::<Ix3>();
    let x = rt::linalg::solve_general_f((batch.view(), rhs.view())).expect("solve empty batch");
    assert_eq!(x.shape(), &[0, 3, 1]);

    // Both device orders: the matrix axes are the last two shape axes under
    // RowMajor and the first two under ColMajor, so each logical empty stack
    // has an order-dependent shape.
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default().new_stream();
        dev.set_default_order(order);

        // an empty 2x0 batch: no stack slice is visited
        let batch = [2usize, 0];
        let a = zeros_stack(&dev, &batch, &[3, 3]);
        let det = rt::linalg::det_f(a.view()).expect("det empty batch");
        assert_eq!(det.shape(), &batch, "det shape, {order:?}");
        let res = rt::linalg::slogdet_f(a.view()).expect("slogdet empty batch");
        assert_eq!(res.sign.shape(), &batch, "slogdet sign shape, {order:?}");
        assert_eq!(res.logabsdet.shape(), &batch, "slogdet logabsdet shape, {order:?}");
        let inv = rt::linalg::inv_f(a.view()).expect("inv empty batch");
        assert_eq!(inv.shape(), a.shape(), "inv shape, {order:?}");
        let ldl = rt::linalg::ldl_f(a.view()).expect("ldl empty batch");
        assert_eq!(ldl.lu.shape(), a.shape(), "ldl lu shape, {order:?}");
        assert_eq!(ldl.d.shape(), a.shape(), "ldl d shape, {order:?}");
        assert_eq!(ldl.perm.shape(), stacked_shape(order, &batch, &[3]).as_slice(), "ldl perm, {order:?}");
        let lu = rt::linalg::lu_f(a.view()).expect("lu empty batch");
        assert_eq!(lu.l.shape(), a.shape(), "lu l shape, {order:?}");
        assert_eq!(lu.u.shape(), a.shape(), "lu u shape, {order:?}");
        assert_eq!(lu.p.unwrap().shape(), stacked_shape(order, &batch, &[3]).as_slice(), "lu p, {order:?}");
        let packed = rt::linalg::lu_factor_f(a.view()).expect("lu_factor empty batch");
        assert_eq!(packed.lu.shape(), a.shape(), "lu_factor lu shape, {order:?}");
        assert_eq!(packed.piv.shape(), stacked_shape(order, &batch, &[3]).as_slice(), "lu_factor piv, {order:?}");
        let power = rt::linalg::matrix_power_f((a.view(), -1)).expect("matrix_power empty batch");
        assert_eq!(power.shape(), a.shape(), "matrix_power shape, {order:?}");
        let chol = rt::linalg::cholesky_f(a.view()).expect("cholesky empty batch");
        assert_eq!(chol.shape(), a.shape(), "cholesky shape, {order:?}");
        let factors = rt::linalg::cho_factor_f(a.view()).expect("cho_factor empty batch");
        assert_eq!(factors.c.shape(), a.shape(), "cho_factor shape, {order:?}");
        let eigh = rt::linalg::eigh_f(a.view()).expect("eigh empty batch");
        assert_eq!(eigh.eigenvalues.shape(), stacked_shape(order, &batch, &[3]).as_slice(), "eigh w, {order:?}");
        assert_eq!(eigh.eigenvectors.shape(), a.shape(), "eigh v shape, {order:?}");
        let w = rt::linalg::eigvalsh_f(a.view()).expect("eigvalsh empty batch");
        assert_eq!(w.shape(), stacked_shape(order, &batch, &[3]).as_slice(), "eigvalsh shape, {order:?}");
        let qr = rt::linalg::qr_f((a.view(), QrMode::Reduced)).expect("qr empty batch");
        assert_eq!(qr.q.shape(), a.shape(), "qr q shape, {order:?}");
        assert_eq!(qr.r.shape(), a.shape(), "qr r shape, {order:?}");
        let svd = rt::linalg::svd_f((a.view(), false)).expect("svd empty batch");
        assert_eq!(svd.s.shape(), stacked_shape(order, &batch, &[3]).as_slice(), "svd s, {order:?}");
        assert_eq!(svd.u.shape(), a.shape(), "svd u shape, {order:?}");
        assert_eq!(svd.vt.shape(), a.shape(), "svd vt shape, {order:?}");
        let vals = rt::linalg::svdvals_f(a.view()).expect("svdvals empty batch");
        assert_eq!(vals.shape(), stacked_shape(order, &batch, &[3]).as_slice(), "svdvals shape, {order:?}");
        let pinv = rt::linalg::pinv_f(a.view()).expect("pinv empty batch");
        assert_eq!(pinv.pinv.shape(), a.shape(), "pinv shape, {order:?}");
        let rank = rt::linalg::matrix_rank_f((a.view(), None)).expect("matrix_rank empty batch");
        assert_eq!(rank.shape(), &batch, "matrix_rank shape, {order:?}");
        let norm = rt::linalg::matrix_norm_f((a.view(), 2)).expect("matrix_norm empty batch");
        assert_eq!(norm.shape(), &batch, "matrix_norm shape, {order:?}");

        // a 2x3 batch of 0x0 slices: the stack loop runs and each slice takes n == 0
        let batch = [2usize, 3];
        let a = zeros_stack(&dev, &batch, &[0, 0]);
        let det = rt::linalg::det_f(a.view()).expect("det 0x0 slices");
        assert_eq!(det.shape(), &batch, "det shape, {order:?}");
        assert!(host_nd(&det).iter().all(|v| *v == 1.0), "det identity, {order:?}");
        let res = rt::linalg::slogdet_f(a.view()).expect("slogdet 0x0 slices");
        assert_eq!(res.sign.shape(), &batch, "slogdet sign shape, {order:?}");
        assert!(host_nd(&res.sign).iter().all(|v| *v == 1.0), "slogdet sign identity, {order:?}");
        assert!(host_nd(&res.logabsdet).iter().all(|v| *v == 0.0), "slogdet log|det| identity, {order:?}");
        let inv = rt::linalg::inv_f(a.view()).expect("inv 0x0 slices");
        assert_eq!(inv.shape(), a.shape(), "inv shape, {order:?}");
        let ldl = rt::linalg::ldl_f(a.view()).expect("ldl 0x0 slices");
        assert_eq!(ldl.lu.shape(), a.shape(), "ldl lu shape, {order:?}");
        assert_eq!(ldl.perm.shape(), stacked_shape(order, &batch, &[0]).as_slice(), "ldl perm, {order:?}");
        let lu = rt::linalg::lu_f(a.view()).expect("lu 0x0 slices");
        assert_eq!(lu.l.shape(), a.shape(), "lu l shape, {order:?}");
        assert_eq!(lu.u.shape(), a.shape(), "lu u shape, {order:?}");
        assert_eq!(lu.p.unwrap().shape(), stacked_shape(order, &batch, &[0]).as_slice(), "lu p, {order:?}");
        let packed = rt::linalg::lu_factor_f(a.view()).expect("lu_factor 0x0 slices");
        assert_eq!(packed.lu.shape(), a.shape(), "lu_factor lu shape, {order:?}");
        assert_eq!(packed.piv.shape(), stacked_shape(order, &batch, &[0]).as_slice(), "lu_factor piv, {order:?}");
        let power = rt::linalg::matrix_power_f((a.view(), 2)).expect("matrix_power 0x0 slices");
        assert_eq!(power.shape(), a.shape(), "matrix_power shape, {order:?}");
        let chol = rt::linalg::cholesky_f(a.view()).expect("cholesky 0x0 slices");
        assert_eq!(chol.shape(), a.shape(), "cholesky shape, {order:?}");
        let factors = rt::linalg::cho_factor_f(a.view()).expect("cho_factor 0x0 slices");
        assert_eq!(factors.c.shape(), a.shape(), "cho_factor shape, {order:?}");
        let eigh = rt::linalg::eigh_f(a.view()).expect("eigh 0x0 slices");
        assert_eq!(eigh.eigenvalues.shape(), stacked_shape(order, &batch, &[0]).as_slice(), "eigh w, {order:?}");
        assert_eq!(eigh.eigenvectors.shape(), a.shape(), "eigh v shape, {order:?}");
        let w = rt::linalg::eigvalsh_f(a.view()).expect("eigvalsh 0x0 slices");
        assert_eq!(w.shape(), stacked_shape(order, &batch, &[0]).as_slice(), "eigvalsh shape, {order:?}");
        let rank = rt::linalg::matrix_rank_f((a.view(), None)).expect("matrix_rank 0x0 slices");
        assert_eq!(rank.shape(), &batch, "matrix_rank shape, {order:?}");
        assert!(host_nd(&rank).iter().all(|v| *v == 0), "matrix_rank zeros, {order:?}");

        // an empty batch through the solve entries
        let batch = [2usize, 0];
        let a = zeros_stack(&dev, &batch, &[3, 3]);
        let b = zeros_stack(&dev, &batch, &[3, 1]);
        let packed = rt::linalg::lu_factor_f(a.view()).expect("lu_factor empty batch");
        let factors = rt::linalg::cho_factor_f(a.view()).expect("cho_factor empty batch");
        for x in [
            rt::linalg::solve_general_f((a.view(), b.view())).expect("solve_general empty batch"),
            rt::linalg::solve_symmetric_f((a.view(), b.view())).expect("solve_symmetric empty batch"),
            rt::linalg::solve_triangular_f((a.view(), b.view(), Lower)).expect("solve_triangular empty batch"),
            rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b)).expect("lu_solve empty batch"),
            rt::linalg::cho_solve_f((&factors.c, factors.uplo, &b)).expect("cho_solve empty batch"),
        ] {
            assert_eq!(x.shape(), b.shape(), "solve shape, empty batch, {order:?}");
        }

        // an empty RHS over valid factors: no right-hand side is solved
        let a = stack(&dev, &[matrix(true, 0, 3), matrix(true, 1, 3), matrix(true, 2, 3)], 3);
        let b = zeros_stack(&dev, &[3], &[3, 0]);
        let packed = rt::linalg::lu_factor_f(a.view()).expect("lu_factor empty RHS");
        let factors = rt::linalg::cho_factor_f(a.view()).expect("cho_factor empty RHS");
        for x in [
            rt::linalg::solve_general_f((a.view(), b.view())).expect("solve_general empty RHS"),
            rt::linalg::solve_symmetric_f((a.view(), b.view())).expect("solve_symmetric empty RHS"),
            rt::linalg::solve_triangular_f((a.view(), b.view(), Lower)).expect("solve_triangular empty RHS"),
            rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b)).expect("lu_solve empty RHS"),
            rt::linalg::cho_solve_f((&factors.c, factors.uplo, &b)).expect("cho_solve empty RHS"),
        ] {
            assert_eq!(x.shape(), b.shape(), "solve shape, empty RHS, {order:?}");
        }

        let record = crate::rt_backend::linalg::poisoned_f(&dev).unwrap();
        assert!(record.is_none(), "no failure record, {order:?}: {record:?}");
    }

    // a 2-D zero-size matrix: the shape follows the order-independent 2-D rule
    for (m, n) in [(0usize, 3usize), (3, 0), (0, 0)] {
        let a: Tensor<f64, DeviceCuda, IxD> = rt::zeros_f((vec![m, n].c(), &dev)).expect("zero-size matrix");
        let k = m.min(n);
        let qr = rt::linalg::qr_f((a.view(), QrMode::Reduced)).expect("qr zero size");
        assert_eq!(qr.q.shape(), &[m, k], "qr q {m}x{n}");
        assert_eq!(qr.r.shape(), &[k, n], "qr r {m}x{n}");
        let svd = rt::linalg::svd_f((a.view(), false)).expect("svd zero size");
        assert_eq!(svd.s.shape(), &[k], "svd s {m}x{n}");
        assert_eq!(svd.u.shape(), &[m, k], "svd u {m}x{n}");
        assert_eq!(svd.vt.shape(), &[k, n], "svd vt {m}x{n}");
        let vals = rt::linalg::svdvals_f(a.view()).expect("svdvals zero size");
        assert_eq!(vals.shape(), &[k], "svdvals {m}x{n}");
        let pinv = rt::linalg::pinv_f(a.view()).expect("pinv zero size");
        assert_eq!(pinv.pinv.shape(), &[n, m], "pinv {m}x{n}");
        let rank = rt::linalg::matrix_rank_f((a.view(), None)).expect("matrix_rank zero size");
        assert_eq!(rank.to_scalar(), 0, "matrix_rank {m}x{n}");
        let norm = rt::linalg::matrix_norm_f((a.view(), 2)).expect("matrix_norm zero size");
        assert_eq!(norm.to_scalar(), 0.0, "matrix_norm {m}x{n}");
    }

    assert!(crate::rt_backend::linalg::poisoned_f(&dev).unwrap().is_none(), "empty systems leave no failure record");
}

/// `matrix_power` over a non-affine rank-17 stack reaches the runtime-rank naive fallback and
/// matches CPU exponentiation-by-squaring for f64 and c64.
#[test]
fn matrix_power_rank17_nonaffine_stack() {
    require_device!();
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(RowMajor);
    let dcpu = DeviceCpuSerial::default();
    let (m, batch) = (2usize, 16usize);
    // 17 batch axes `[2, 2, 1×13, 2, 2]`; swapping the first two batch axes makes the batch
    // strides non-affine, so the accelerated matmul drivers decline and the naive fallback serves.
    let mut shape = vec![2usize, 2];
    shape.extend(std::iter::repeat_n(1usize, 13));
    shape.extend([2usize, 2]);
    shape.extend([m, m]);
    let mut perm: Vec<isize> = (0..shape.len() as isize).collect();
    perm.swap(0, 1);

    // Exact integer-valued entries: every product and sum is exact, so equality is bit-for-bit.
    let ints = |count: usize, seed: usize| -> Vec<f64> {
        (0..count).map(|i| (((i * 7 + seed * 5 + 3) % 5) as f64) - 2.0).collect()
    };
    let fbase: Tensor<f64, DeviceCpuSerial, IxD> =
        rt::asarray((ints(batch * m * m, 1), &dcpu)).into_shape(shape.clone());
    let a_cpu = fbase.transpose(perm.clone());
    let a_gpu = a_cpu.to_device(&dev);
    let got = rt::linalg::matrix_power_f((a_gpu.view(), 3)).expect("matrix_power rank-17 non-affine f64");
    let sq = rt::matmul(&a_cpu, &a_cpu);
    let want = rt::matmul(&sq, &a_cpu);
    assert_eq!(host_nd(&got), host_nd(&want), "f64 matrix_power(3), rank-17 non-affine");
    let got2 = rt::linalg::matrix_power_f((a_gpu.view(), 2)).expect("matrix_power(2) rank-17 f64");
    assert_eq!(host_nd(&got2), host_nd(&sq), "f64 matrix_power(2), rank-17 non-affine");

    let cdata: Vec<Complex<f64>> = (0..batch * m * m)
        .map(|i| {
            let re = (((i * 3 + 1) % 5) as f64) - 2.0;
            let im = (((i * 5 + 2) % 5) as f64) - 2.0;
            Complex::new(re, im)
        })
        .collect();
    let cbase: Tensor<Complex<f64>, DeviceCpuSerial, IxD> = rt::asarray((cdata, &dcpu)).into_shape(shape);
    let c_cpu = cbase.transpose(perm);
    let c_gpu = c_cpu.to_device(&dev);
    let cgot = rt::linalg::matrix_power_f((c_gpu.view(), 3)).expect("matrix_power rank-17 non-affine c64");
    let csq = rt::matmul(&c_cpu, &c_cpu);
    let cwant = rt::matmul(&csq, &c_cpu);
    assert_eq!(host_nd(&cgot), host_nd(&cwant), "c64 matrix_power(3), rank-17 non-affine");
}

/* #region lstsq (normal-range shared contract) */

/// Analytic complex arithmetic on host `(re, im)` pairs for the shared `lstsq` fixtures.
type LsC = (f64, f64);
fn ls_cadd(a: LsC, b: LsC) -> LsC {
    (a.0 + b.0, a.1 + b.1)
}
fn ls_cmul(a: LsC, b: LsC) -> LsC {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn ls_cconj(a: LsC) -> LsC {
    (a.0, -a.1)
}
fn ls_cscale(a: LsC, s: f64) -> LsC {
    (a.0 * s, a.1 * s)
}
fn ls_cnorm2(a: LsC) -> f64 {
    a.0 * a.0 + a.1 * a.1
}

/// Unnormalized `8 x 8` Hadamard entry.
fn ls_hadamard(i: usize, j: usize) -> f64 {
    let p = (i & j).count_ones() & 1;
    if p == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Deterministic unit phase used to make the complex fixtures genuinely complex.
fn ls_phase(j: usize) -> LsC {
    let angle = 0.35 + 0.61 * j as f64;
    (angle.cos(), angle.sin())
}

/// A device upload from C-order host data under the device order: RowMajor keeps
/// the layout, ColMajor re-lays it out; zero-size shapes become zero-filled tensors.
fn ls_upload<T: CudaDType + num::Num>(
    data: &[T],
    shape: &[usize],
    order: FlagOrder,
    dev: &DeviceCuda,
) -> Tensor<T, DeviceCuda, IxD> {
    if data.is_empty() || shape.iter().product::<usize>() == 0 {
        let t = rt::zeros_f((shape.to_vec(), dev)).rstsr_unwrap();
        return match order {
            RowMajor => t,
            ColMajor => t.into_contig(ColMajor),
        };
    }
    let t = rt::asarray((data.to_vec(), shape.to_vec().c(), dev)).into_dim::<IxD>();
    match order {
        RowMajor => t,
        ColMajor => t.into_contig(ColMajor),
    }
}

/// A padded `m x n` tensor with leading dimension `ld` in `order`; the non-logical
/// cells hold `sentinel`.
fn ls_padded<T: CudaDType>(
    data: &[T],
    m: usize,
    n: usize,
    order: FlagOrder,
    ld: usize,
    sentinel: T,
    dev: &DeviceCuda,
) -> Tensor<T, DeviceCuda, Ix2> {
    let (strides, len): (Vec<isize>, usize) = match order {
        RowMajor => (vec![ld as isize, 1], (m - 1) * ld + n),
        ColMajor => (vec![1, ld as isize], (n - 1) * ld + m),
    };
    let mut raw = vec![sentinel; len];
    for i in 0..m {
        for j in 0..n {
            let off = match order {
                RowMajor => i * ld + j,
                ColMajor => j * ld + i,
            };
            raw[off] = data[i * n + j];
        }
    }
    let layout = Layout::<IxD>::new(vec![m, n], strides, 0).rstsr_unwrap();
    rt::asarray((raw, layout, dev)).into_dim::<Ix2>()
}

/// The full raw allocation (padding included) of a device tensor.
fn ls_raw<T: CudaDType, D: DimAPI>(t: &Tensor<T, DeviceCuda, D>) -> Vec<T> {
    DeviceToCpuAPI::<T>::to_cpu_vec(t.storage()).rstsr_unwrap()
}

/// The device-order batch-agnostic fixture suite for one scalar type. For a real
/// type the imaginary components are zero; for a complex type the orthonormal
/// columns carry deterministic unit phases.
macro_rules! shared_lstsq_cases {
    ($fn_name:ident, $t:ty, $real:ty, $mk:expr, $ex:expr, $complex:expr, $xtol:expr, $stol:expr) => {
        fn $fn_name() {
            let mk = $mk;
            let ex = $ex;
            let nan_r: $real = <$real>::NAN;
            let mk_r = |v: f64| mk(v, 0.0);
            let ph = |j: usize| if $complex { ls_phase(j) } else { (1.0, 0.0) };

            // ---- tall full-rank: A = Q diag(s), Q columns orthonormal (m=8, n=4) ----
            let (m, n, k) = (8usize, 4usize, 2usize);
            let s_tall = [1.0, 0.4, 0.1, 0.02];
            let q_tall =
                |i: usize, j: usize| ls_cmul(ls_cscale((ls_hadamard(i, j), 0.0), 1.0 / (m as f64).sqrt()), ph(j));
            let a_tall: Vec<LsC> = (0..m * n)
                .map(|idx| {
                    let (i, j) = (idx / n, idx % n);
                    ls_cscale(q_tall(i, j), s_tall[j])
                })
                .collect();
            let b_tall: Vec<LsC> = (0..m * k)
                .map(|idx| {
                    let re = (((idx * 7 + 3) % 11) as f64 - 5.0) / 4.0;
                    let im = if $complex { (((idx * 5 + 1) % 7) as f64 - 3.0) / 5.0 } else { 0.0 };
                    (re, im)
                })
                .collect();
            let ub: Vec<LsC> = (0..n * k)
                .map(|jq| {
                    let (j, q) = (jq / k, jq % k);
                    let mut acc = (0.0, 0.0);
                    for i in 0..m {
                        acc = ls_cadd(acc, ls_cmul(ls_cconj(q_tall(i, j)), b_tall[i * k + q]));
                    }
                    acc
                })
                .collect();
            let x_tall: Vec<LsC> = (0..n * k)
                .map(|jq| {
                    let (j, q) = (jq / k, jq % k);
                    ls_cscale(ub[j * k + q], 1.0 / s_tall[j])
                })
                .collect();
            let res_tall: Vec<f64> = (0..k)
                .map(|q| {
                    let bn: f64 = (0..m).map(|i| ls_cnorm2(b_tall[i * k + q])).sum();
                    let un: f64 = (0..n).map(|j| ls_cnorm2(ub[j * k + q])).sum();
                    (bn - un).max(0.0)
                })
                .collect();

            // ---- wide full-rank: A = diag(s) Q^H, Q columns orthonormal (m=4, n=8) ----
            let (mw, nw) = (4usize, 8usize);
            let s_wide = [1.0, 0.5, 0.2, 0.05];
            let q_wide =
                |j: usize, i: usize| ls_cmul(ls_cscale((ls_hadamard(j, i), 0.0), 1.0 / (nw as f64).sqrt()), ph(i));
            let a_wide: Vec<LsC> = (0..mw * nw)
                .map(|idx| {
                    let (i, j) = (idx / nw, idx % nw);
                    ls_cscale(ls_cconj(q_wide(j, i)), s_wide[i])
                })
                .collect();
            let b_wide: Vec<LsC> = (0..mw * k)
                .map(|idx| {
                    let re = (((idx * 3 + 5) % 9) as f64 - 4.0) / 3.0;
                    let im = if $complex { (((idx * 7 + 2) % 5) as f64 - 2.0) / 4.0 } else { 0.0 };
                    (re, im)
                })
                .collect();
            let x_wide: Vec<LsC> = (0..nw * k)
                .map(|jq| {
                    let (j, q) = (jq / k, jq % k);
                    let mut acc = (0.0, 0.0);
                    for i in 0..mw {
                        acc = ls_cadd(acc, ls_cmul(q_wide(j, i), ls_cscale(b_wide[i * k + q], 1.0 / s_wide[i])));
                    }
                    acc
                })
                .collect();

            let rel = |got: &[LsC], want: &[LsC]| -> f64 {
                let num: f64 = got.iter().zip(want).map(|(g, w)| ls_cnorm2((g.0 - w.0, g.1 - w.1))).sum::<f64>().sqrt();
                let den: f64 = want.iter().map(|w| ls_cnorm2(*w)).sum::<f64>().sqrt().max(1e-300);
                num / den
            };

            for order in [RowMajor, ColMajor] {
                let mut dev = DeviceCuda::new(0);
                dev.set_default_order(order);

                // ---- tall matrix RHS (8x4, k=2) ----
                let a_host: Vec<$t> = a_tall.iter().map(|v| mk(v.0, v.1)).collect();
                let b_host: Vec<$t> = b_tall.iter().map(|v| mk(v.0, v.1)).collect();
                let a = ls_upload::<$t>(&a_host, &[m, n], order, &dev).into_dim::<Ix2>();
                let b = ls_upload::<$t>(&b_host, &[m, k], order, &dev).into_dim::<Ix2>();
                let out = rt::linalg::lstsq_f((a.view(), b.view())).expect("tall lstsq");
                assert_eq!(out.x.shape(), &[n, k], "tall x shape {order:?}");
                assert_eq!(out.s.shape(), &[n], "tall s shape {order:?}");
                assert_eq!(out.rank.shape(), &[] as &[usize], "tall rank shape {order:?}");
                assert_eq!(out.residuals.shape(), &[k], "tall residual shape {order:?}");
                assert_eq!(crate::host_nd(&out.rank), vec![n], "tall rank {order:?}");
                let xf: Vec<LsC> = crate::host_nd(&out.x).into_iter().map(ex).collect();
                let xr = rel(&xf, &x_tall);
                assert!(xr <= $xtol, "tall x rel={xr:.3e} > {:.1e} {order:?}", $xtol);
                let sf: Vec<f64> = crate::host_nd(&out.s).into_iter().map(|v| v as f64).collect();
                let s0 = s_tall[0];
                let sr = sf.iter().zip(&s_tall).map(|(g, w)| (g - w).abs() / s0).fold(0.0f64, f64::max);
                assert!(sr <= $stol, "tall s rel={sr:.3e} > {:.1e} {order:?}", $stol);
                let rf: Vec<f64> = crate::host_nd(&out.residuals).into_iter().map(|v| v as f64).collect();
                for q in 0..k {
                    let bn: f64 = (0..m).map(|i| ls_cnorm2(b_tall[i * k + q])).sum();
                    let want = res_tall[q];
                    let bound = 8.0 * (<$real>::EPSILON as f64) * (m as f64).sqrt() * bn.sqrt() * want.sqrt()
                        + 64.0 * m as f64 * (<$real>::EPSILON as f64).powi(2) * bn;
                    assert!(
                        (rf[q] - want).abs() <= bound,
                        "tall residual q={q}: got={} want={want} bound={bound} {order:?}",
                        rf[q]
                    );
                }

                // ---- wide matrix RHS (4x8, k=2) ----
                let aw_host: Vec<$t> = a_wide.iter().map(|v| mk(v.0, v.1)).collect();
                let bw_host: Vec<$t> = b_wide.iter().map(|v| mk(v.0, v.1)).collect();
                let aw = ls_upload::<$t>(&aw_host, &[mw, nw], order, &dev).into_dim::<Ix2>();
                let bw = ls_upload::<$t>(&bw_host, &[mw, k], order, &dev).into_dim::<Ix2>();
                let outw = rt::linalg::lstsq_f((aw.view(), bw.view())).expect("wide lstsq");
                assert_eq!(outw.x.shape(), &[nw, k], "wide x shape {order:?}");
                assert_eq!(outw.s.shape(), &[mw], "wide s shape {order:?}");
                assert_eq!(outw.rank.shape(), &[] as &[usize], "wide rank shape {order:?}");
                assert_eq!(outw.residuals.shape(), &[0], "wide residual shape {order:?}");
                assert_eq!(crate::host_nd(&outw.rank), vec![mw], "wide rank {order:?}");
                let xwf: Vec<LsC> = crate::host_nd(&outw.x).into_iter().map(ex).collect();
                let xwr = rel(&xwf, &x_wide);
                assert!(xwr <= $xtol, "wide x rel={xwr:.3e} > {:.1e} {order:?}", $xtol);
                let swf: Vec<f64> = crate::host_nd(&outw.s).into_iter().map(|v| v as f64).collect();
                let swr = swf.iter().zip(&s_wide).map(|(g, w)| (g - w).abs() / s_wide[0]).fold(0.0f64, f64::max);
                assert!(swr <= $stol, "wide s rel={swr:.3e} > {:.1e} {order:?}", $stol);

                // ---- tall vector RHS: residual is a 0-D scalar tensor ----
                let bv_host: Vec<$t> = (0..m).map(|i| mk(b_tall[i * k].0, b_tall[i * k].1)).collect();
                let bv = ls_upload::<$t>(&bv_host, &[m], order, &dev).into_dim::<Ix1>();
                let av = ls_upload::<$t>(&a_host, &[m, n], order, &dev).into_dim::<Ix2>();
                let outv = rt::linalg::lstsq_f((av.view(), bv.view())).expect("vector lstsq");
                assert_eq!(outv.x.shape(), &[n], "vector x shape {order:?}");
                assert_eq!(outv.residuals.shape(), &[] as &[usize], "vector residual scalar {order:?}");
                let xvf: Vec<LsC> = crate::host_nd(&outv.x).into_iter().map(ex).collect();
                let xv_want: Vec<LsC> = (0..n).map(|j| ls_cscale(ub[j * k], 1.0 / s_tall[j])).collect();
                let xvr = rel(&xvf, &xv_want);
                assert!(xvr <= $xtol, "vector x rel={xvr:.3e} {order:?}");
                let bn: f64 = (0..m).map(|i| ls_cnorm2(b_tall[i * k])).sum();
                let un: f64 = (0..n).map(|j| ls_cnorm2(ub[j * k])).sum();
                let want = (bn - un).max(0.0);
                let got = crate::host_nd(&outv.residuals)[0] as f64;
                let bound = 8.0 * (<$real>::EPSILON as f64) * (m as f64).sqrt() * bn.sqrt() * want.sqrt()
                    + 64.0 * m as f64 * (<$real>::EPSILON as f64).powi(2) * bn;
                assert!((got - want).abs() <= bound, "vector residual got={got} want={want} bound={bound}");

                // ---- ownership: padded tall mutable a is consumed; wide/off-order/
                // immutable inputs and b stay untouched ----
                let sentinel = mk(-98765.4321, 12345.6789);
                let ld = match order {
                    RowMajor => n + 4,
                    ColMajor => m + 4,
                };
                let mut ap = ls_padded(&a_host, m, n, order, ld, sentinel, &dev);
                let raw_before = ls_raw(&ap);
                let b_before = crate::host_nd(&b);
                let out_p = rt::linalg::lstsq_f((ap.view_mut(), b.view())).expect("padded tall lstsq");
                assert_eq!(crate::host_nd(&out_p.rank), vec![n], "padded rank {order:?}");
                assert_eq!(crate::host_nd(&b), b_before, "padded b untouched {order:?}");
                let raw_after = ls_raw(&ap);
                let mut logical = vec![false; raw_before.len()];
                let mut changed = 0usize;
                for i in 0..m {
                    for j in 0..n {
                        let off = match order {
                            RowMajor => i * ld + j,
                            ColMajor => j * ld + i,
                        };
                        logical[off] = true;
                        if raw_after[off] != raw_before[off] {
                            changed += 1;
                        }
                    }
                }
                assert!(changed > 0, "tall mutable in-order a destroyed {order:?}");
                for (idx, val) in raw_after.iter().enumerate() {
                    if !logical[idx] {
                        assert!(*val == sentinel, "padding cell {idx} untouched {order:?}");
                    }
                }

                let other = match order {
                    RowMajor => ColMajor,
                    ColMajor => RowMajor,
                };
                let a_off = ls_upload::<$t>(&a_host, &[m, n], other, &dev).into_dim::<Ix2>();
                let a_off_raw = ls_raw(&a_off);
                let _ = rt::linalg::lstsq_f((a_off.view(), b.view())).expect("off-order lstsq");
                assert_eq!(ls_raw(&a_off), a_off_raw, "off-order a untouched {order:?}");
                let a_imm = ls_upload::<$t>(&a_host, &[m, n], order, &dev).into_dim::<Ix2>();
                let a_imm_raw = ls_raw(&a_imm);
                let _ = rt::linalg::lstsq_f((a_imm.view(), b.view())).expect("immutable lstsq");
                assert_eq!(ls_raw(&a_imm), a_imm_raw, "immutable a untouched {order:?}");

                let mut awm = ls_upload::<$t>(&aw_host, &[mw, nw], order, &dev).into_dim::<Ix2>();
                let awm_raw = ls_raw(&awm);
                let bw_before = crate::host_nd(&bw);
                let out_wm = rt::linalg::lstsq_f((awm.view_mut(), bw.view())).expect("wide mutable lstsq");
                assert_eq!(crate::host_nd(&out_wm.rank), vec![mw], "wide mutable rank {order:?}");
                assert_eq!(ls_raw(&awm), awm_raw, "wide mutable a untouched {order:?}");
                assert_eq!(crate::host_nd(&bw), bw_before, "wide b untouched {order:?}");

                // ---- NaN rcond refusal is backend-neutral: the message names the
                // argument and leaves both operands untouched ----
                let mut a_nan = ls_upload::<$t>(&a_host, &[m, n], order, &dev).into_dim::<Ix2>();
                let a_nan_before = ls_raw(&a_nan);
                let b_nan_before = crate::host_nd(&b);
                let msg = match rt::linalg::lstsq_f((a_nan.view_mut(), b.view(), nan_r)) {
                    Ok(_) => panic!("NaN rcond must fail {order:?}"),
                    Err(e) => format!("{e:?}").replace('\n', " "),
                };
                assert!(msg.contains("rcond must not be NaN"), "NaN rcond message: {msg}");
                assert_eq!(ls_raw(&a_nan), a_nan_before, "NaN rcond leaves a untouched {order:?}");
                assert_eq!(crate::host_nd(&b), b_nan_before, "NaN rcond leaves b untouched {order:?}");

                // ---- zero-size and empty-batch slices ----
                let zx: Tensor<$t, DeviceCuda, IxD> = ls_upload(&[], &[0, n], order, &dev);
                let zb: Tensor<$t, DeviceCuda, IxD> = ls_upload(&[], &[0, k], order, &dev);
                let zout = rt::linalg::lstsq_f((zx.view(), zb.view())).expect("m=0 lstsq");
                assert_eq!(zout.x.shape(), &[n, k], "m=0 x shape {order:?}");
                assert_eq!(zout.s.shape(), &[0], "m=0 s shape {order:?}");
                assert_eq!(zout.residuals.shape(), &[0], "m=0 residual shape {order:?}");
                assert!(crate::host_nd(&zout.x).iter().all(|v| *v == mk_r(0.0)), "m=0 x zero");
                assert_eq!(crate::host_nd(&zout.rank), vec![0], "m=0 rank");

                let zn: Tensor<$t, DeviceCuda, IxD> = ls_upload(&[], &[m, 0], order, &dev);
                let zb2_host: Vec<LsC> = (0..m * k).map(|idx| (((idx + 1) as f64), 0.0)).collect();
                let zb2_h: Vec<$t> = zb2_host.iter().map(|v| mk(v.0, v.1)).collect();
                let zb2 = ls_upload::<$t>(&zb2_h, &[m, k], order, &dev).into_dim::<Ix2>();
                let zn_out = rt::linalg::lstsq_f((zn.view(), zb2.view())).expect("n=0 lstsq");
                assert_eq!(zn_out.x.shape(), &[0, k], "n=0 x shape {order:?}");
                assert_eq!(zn_out.s.shape(), &[0], "n=0 s shape {order:?}");
                assert_eq!(zn_out.residuals.shape(), &[k], "n=0 residual shape {order:?}");
                let rn: Vec<f64> = crate::host_nd(&zn_out.residuals).into_iter().map(|v| v as f64).collect();
                for q in 0..k {
                    let want: f64 = (0..m).map(|i| ls_cnorm2(zb2_host[i * k + q])).sum();
                    assert!((rn[q] - want).abs() <= 1e-3 * want, "n=0 residual q={q}: got={} want={want}", rn[q]);
                }

                let (eb_a_shape, eb_b_shape) = match order {
                    RowMajor => (vec![0, m, n], vec![0, m, k]),
                    ColMajor => (vec![m, n, 0], vec![m, k, 0]),
                };
                let eba: Tensor<$t, DeviceCuda, IxD> = ls_upload(&[], &eb_a_shape, order, &dev);
                let ebb: Tensor<$t, DeviceCuda, IxD> = ls_upload(&[], &eb_b_shape, order, &dev);
                let eb = rt::linalg::lstsq_f((eba.view(), ebb.view())).expect("empty batch lstsq");
                assert!(crate::host_nd(&eb.x).is_empty(), "empty batch x {order:?}");
                assert!(crate::host_nd(&eb.s).is_empty(), "empty batch s {order:?}");
                assert!(crate::host_nd(&eb.rank).is_empty(), "empty batch rank {order:?}");
                assert!(crate::host_nd(&eb.residuals).is_empty(), "empty batch residual {order:?}");

                // k = 0 on a non-zero slice (GESVD runs; no RHS columns)
                let a_k0 = ls_upload::<$t>(&a_host, &[m, n], order, &dev).into_dim::<Ix2>();
                let b_k0: Tensor<$t, DeviceCuda, Ix2> = ls_upload(&[], &[m, 0], order, &dev).into_dim::<Ix2>();
                let k0 = rt::linalg::lstsq_f((a_k0.view(), b_k0.view())).expect("k=0 lstsq");
                assert_eq!(k0.x.shape(), &[n, 0], "k=0 x shape {order:?}");
                assert_eq!(k0.s.shape(), &[n], "k=0 s shape {order:?}");
                assert_eq!(k0.residuals.shape(), &[0], "k=0 residual shape {order:?}");
                assert_eq!(crate::host_nd(&k0.rank), vec![n], "k=0 rank {order:?}");

                // ---- rank-deficient tall: unique min-norm solution, NaN residual ----
                let (rd_m, rd_n) = (4usize, 2usize);
                let mut rd_a = vec![mk_r(0.0); rd_m * rd_n];
                rd_a[0] = mk_r(1.0);
                let rd_a = ls_upload::<$t>(&rd_a, &[rd_m, rd_n], order, &dev).into_dim::<Ix2>();
                let rd_b_host = [2.0, 3.0, 4.0, 5.0];
                let rd_b_host: Vec<$t> = rd_b_host.iter().map(|v| mk_r(*v)).collect();
                let rd_b = ls_upload::<$t>(&rd_b_host, &[rd_m], order, &dev).into_dim::<Ix1>();
                let rd = rt::linalg::lstsq_f((rd_a.view(), rd_b.view())).expect("rank-def tall lstsq");
                assert_eq!(crate::host_nd(&rd.rank), vec![1], "rank-def rank {order:?}");
                assert_eq!(rd.x.shape(), &[rd_n], "rank-def x shape {order:?}");
                let rdx: Vec<LsC> = crate::host_nd(&rd.x).into_iter().map(ex).collect();
                assert!(ls_cnorm2(rdx[0]) > 0.0, "rank-def x0 nonzero");
                assert_eq!(rdx[1], (0.0, 0.0), "rank-def x1 zero");
                assert!(crate::host_nd(&rd.residuals)[0].is_nan(), "rank-def residual NaN {order:?}");
            }
        }
    };
}

shared_lstsq_cases!(
    shared_lstsq_f32_cases,
    f32,
    f32,
    |re: f64, _im: f64| re as f32,
    |v: f32| (v as f64, 0.0),
    false,
    2e-4,
    2e-6
);
shared_lstsq_cases!(
    shared_lstsq_c32_cases,
    Complex<f32>,
    f32,
    |re: f64, im: f64| Complex::new(re as f32, im as f32),
    |v: Complex<f32>| (v.re as f64, v.im as f64),
    true,
    2e-4,
    2e-6
);

/// Normal-range `f32` and `c32` `lstsq` through the shared entry contract: analytic
/// orthonormal-column tall/wide fixtures in both device orders (matrix and vector
/// RHS), the near-consistent residual bound, ownership and padding, NaN-`rcond`
/// refusal, zero-size/empty-batch/k=0 shapes, and a rank-deficient minimum-norm cell.
#[test]
fn lstsq_normal_range_and_ownership_f32_c32() {
    require_device!();
    shared_lstsq_f32_cases();
    shared_lstsq_c32_cases();
}

/* #endregion */

/* #endregion */
