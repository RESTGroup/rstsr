//! The `rt::linalg` entries on hardware, beyond the shared conformance body
//! (`tests/linalg_func`): the failure contract through the entries (the first
//! failed slice of a stack by its index, the NaN fill, the opt-in error), the
//! silence of the solve entries on a singular factor, and what the results own
//! (allocation witness).

use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;

/// Row-major host values of a tensor (the house D2H gather).
fn host_nd<'a, T, Tr, D>(t: &TensorAny<Tr, T, DeviceCuda, D>) -> Vec<T>
where
    T: rstsr_cuda::dtype::CudaDType + Copy + Send + Sync + 'static,
    Tr: DataAPI<Data = CudaBuffer<T>> + DataIntoCowAPI<'a>,
    D: DimAPI,
{
    DeviceToCpuAPI::<T>::to_cpu_vec(t.to_contig(RowMajor).storage()).rstsr_unwrap()
}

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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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

/// A triangular solve reports nothing to `info` (the library documents a
/// singular factor as unchecked): the solve entries return a value and record
/// no failure.
#[test]
fn solve_entries_are_silent_on_a_singular_factor() {
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let live = rstsr_cuda::buffer::alloc_trace_delta;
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

    {
        let before = live();
        let x = rt::linalg::cholesky(a().view());
        assert_eq!(live() - before, 1, "cholesky, immutable a: one buffer");
        drop(x);
    }
    {
        let mut am = a();
        let before = live();
        let x = rt::linalg::cholesky(am.view_mut());
        assert_eq!(live() - before, 0, "cholesky, mutable a: in place");
        drop(x);
    }
    {
        let factors = rt::linalg::cho_factor(a().view());
        let before = live();
        let x = rt::linalg::cho_solve((&factors, &b()));
        assert_eq!(live() - before, 1, "cho_solve, read-only b: one fresh solution");
        drop(x);
    }
    {
        let factors = rt::linalg::cho_factor(a().view());
        let mut bm = b();
        let before = live();
        let x = rt::linalg::cho_solve((&factors, bm.view_mut()));
        assert_eq!(live() - before, 0, "cho_solve, mutable b: in place");
        drop(x);
    }
    {
        let before = live();
        let x = rt::linalg::solve_triangular((a().view(), b().view(), Lower));
        assert_eq!(live() - before, 1, "solve_triangular, read-only b: one fresh solution");
        drop(x);
    }
    {
        let mut bm = b();
        let before = live();
        let x = rt::linalg::solve_triangular((a().view(), bm.view_mut(), Lower));
        assert_eq!(live() - before, 0, "solve_triangular, mutable b: in place");
        drop(x);
    }
}
