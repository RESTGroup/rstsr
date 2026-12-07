//! The `rt::linalg` entries on hardware, beyond the shared conformance body
//! (`tests/linalg_func`): the failure contract through the entries (the first
//! failed slice of a stack by its index, the NaN fill, the opt-in error), the
//! silence of the solve entries on a singular factor, and what the results own
//! (allocation witness).

use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;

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
    require_cuda!();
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
        let poison = rt::cuda::poisoned_f(&dev).unwrap().expect("the failure is recorded");
        assert_eq!((poison.routine, poison.slice, poison.info), ("Lapack POTRF", 1, 2), "{order:?}");
        assert!(rt::cuda::poisoned_f(&dev).unwrap().is_none(), "the query clears the record, {order:?}");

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
        assert!(rt::cuda::poisoned_f(&dev).unwrap().is_none(), "a clean stack, {order:?}");
        let mut bad = stack(&dev, &slots, n);
        rt::linalg::cholesky(bad.view_mut());
        let poison = rt::cuda::poisoned_f(&dev).unwrap().expect("recorded through cholesky");
        assert_eq!(poison.slice, 1, "{order:?}");
        let c = host_nd(&slot(&bad, 1, order));
        assert!(c[0].is_nan() && c[n + 1].is_nan(), "the diagonal of the failed slice, {order:?}");
    }
}

/// `linalg_check_info` raises what the CPU raises, naming the slice, and
/// leaves the stream's record clean.
#[test]
fn check_info_flag_raises_through_the_entries() {
    require_cuda!();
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
    assert!(rt::cuda::poisoned_f(&dev).unwrap().is_none(), "the check path records nothing");

    // the flag is the device's: the same stream under the default policy poisons
    let a = stack(&dev, &slots, n);
    rt::linalg::cho_factor_f(a.view()).expect("no error under the default policy");
    assert_eq!(rt::cuda::poisoned_f(&dev).unwrap().unwrap().slice, 2);

    // a good stack raises nothing under the flag
    let good = stack(&dev_ci, &(0..batch).map(|k| matrix(true, k, n)).collect::<Vec<_>>(), n);
    rt::linalg::cho_factor_f(good.view()).unwrap();
    assert!(rt::cuda::poisoned_f(&dev).unwrap().is_none());
}

/// `f32` and `c32` go through the same entries (the shared body is f64/c64).
#[test]
fn entries_serve_f32_and_c32() {
    require_cuda!();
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
    require_cuda!();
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
    let record = rt::cuda::poisoned_f(&dev).unwrap().expect("the failures are recorded");
    assert_eq!((record.slice, record.info), (0, 3));
}

/// The default failure policy on a complex matrix: the 2 x 2 non-PD input
/// is NaN-filled in the factored triangle (the other one cleaned), the
/// failure is recorded with its info, and the flag raises the CPU's error.
#[test]
fn non_pd_c64_default_policy_and_flag() {
    require_cuda!();
    let n = 2usize;
    let not_pd =
        || vec![Complex::new(1.0, 0.0), Complex::new(2.0, 0.0), Complex::new(2.0, 0.0), Complex::new(1.0, 0.0)];
    let dev = DeviceCuda::default().new_stream();
    let a = rt::asarray((not_pd(), [n, n].c(), &dev)).into_dim::<Ix2>();
    let c = host_nd(&rt::linalg::cho_factor(a.view()).c);
    let zero = Complex::new(0.0, 0.0);
    // (1, 0) lies in the factored triangle, (0, 1) in the cleaned one
    assert!(c[n].is_nan() && c[1] == zero, "non-PD is NaN-filled in the factored triangle: {c:?}");
    let poison = rt::cuda::poisoned_f(&dev).unwrap().expect("non-PD is recorded");
    assert_eq!((poison.routine, poison.slice, poison.info), ("Lapack POTRF", 0, 2));
    assert!(rt::cuda::poisoned_f(&dev).unwrap().is_none(), "the query clears the record");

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
    require_cuda!();
    let dev = DeviceCuda::default().new_stream();
    let n = 3usize;
    let a = rt::asarray((vec![2.0f64, 0.0, 0.0, 0.5, 0.0, 0.0, 0.25, 0.5, 1.5], [n, n].c(), &dev)).into_dim::<Ix2>();
    let b = rt::asarray((vec![1.0f64; n], [n].c(), &dev)).into_dim::<Ix1>();
    let x = rt::linalg::solve_triangular_f((a.view(), b.view(), Lower));
    assert!(x.is_ok(), "{x:?}");
    assert!(rt::cuda::poisoned_f(&dev).unwrap().is_none(), "no record from the solve entries");
}

/// What the results own, the CPU's cells: an input consumed in place borrows
/// its buffer, a read-only input is solved into one fresh buffer.
#[cfg(feature = "alloc_trace")]
#[test]
fn entries_own_what_the_cpu_result_owns() {
    require_cuda!();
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
}

/* #region the eigh entries */

/// A symmetric stack slot (the lower triangle of `matrix`, mirrored) so the
/// residual `A V = V Λ` holds for the whole matrix.
fn sym(ok: bool, k: usize, n: usize) -> Vec<f64> {
    let m = matrix(ok, k, n);
    (0..n * n).map(|idx| m[(idx / n).max(idx % n) * n + (idx / n).min(idx % n)]).collect()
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
    require_cuda!();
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
        let err = v_in.iter().zip(&v).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-12, "the mutable form must write V into its buffer ({err}), {order:?}");
        assert!(rt::cuda::poisoned_f(&dev).unwrap().is_none(), "a clean stack records nothing, {order:?}");
    }
}

/// The generalized entries: `a v = λ b v` with the batch of `b` broadcast
/// against `a`'s (a `(1)` batch), for the three pencils; the residual is
/// checked per itype.
#[test]
fn generalized_eigh_entries_broadcast_b() {
    require_cuda!();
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
    require_cuda!();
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
        let poison = rt::cuda::poisoned_f(&dev).unwrap().expect("the failure is recorded");
        assert_eq!((poison.routine, poison.slice), ("Lapack SYGVD", 1), "{order:?}");
        assert!(poison.info > 0, "{order:?}");
        assert!(rt::cuda::poisoned_f(&dev).unwrap().is_none(), "the query clears the record, {order:?}");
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
        assert!(rt::cuda::poisoned_f(&dev_ci).unwrap().is_none(), "the check path records nothing, {order:?}");
        // eigvalsh through the same failing pencil
        let err = rt::linalg::eigvalsh_f((a.view(), b.view(), Lower, 1)).expect_err("raised through eigvalsh");
        assert!(format!("{err}").contains("slice 1"), "{err}");
    }
}

/// The argument forms: a set subset is refused, `"ev"`/`"gv"` (drivers the
/// device does not have) are `InvalidValue`, the `eigvals_only` mismatch of
/// each form is `InvalidValue`.
#[test]
fn eigh_argument_forms_refuse_what_the_cpu_refuses() {
    require_cuda!();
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
    require_cuda!();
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
