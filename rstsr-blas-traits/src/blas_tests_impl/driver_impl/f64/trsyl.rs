//! Driver tests of `?TRSYL` (the Sylvester equation solver): layouts, the
//! in-place solution identity, the transposition / sign flags, zero-size, the
//! singular-pair `info`, the raw driver's leading-dimension checks, and the
//! Sylvester residual at 128 (the solution itself is not portable across
//! LAPACK builds — it is fed by build-dependent Schur forms, like the `?GEES`
//! factors it is built on).

use super::geev::{assert_destroyed_in_place, data_c64, data_f64, make_case};
use super::*;
use duplicate::duplicate_item;
use num::complex::ComplexFloat;
use rstsr_blas_traits::blas_int;
use rstsr_blas_traits::lapack_eig::*;

#[allow(non_camel_case_types)]
type c64 = num::Complex<f64>;

const ATOL: f64 = 1e-10;

/// Zero the strictly-lower triangle of `a` in place: `?TRSYL` reads its
/// operands as (quasi-)triangular and ignores everything below the first
/// subdiagonal, so the fixtures must be triangular for the residual checks.
fn make_triangular<T>(a: &mut Tensor<T, DeviceBLAS, Ix2>)
where
    T: num::Zero + Clone,
{
    let (m, n) = (a.nrow(), a.ncol());
    let zero = <T as num::Zero>::zero();
    for i in 0..m {
        for j in 0..i.min(n) {
            a[[i, j]] = zero.clone();
        }
    }
}

/// The 128 Sylvester residual: `A` and `B` are the Schur forms of the two
/// manifest matrices (the standard `?TRSYL` operands), `C` is built from
/// both. `X` solves `A X + X B = scale C` with `scale = 1`; the residual is
/// asserted relative to `max |C|` (the validator pins the same quantity
/// through SciPy's `solve_sylvester`).
#[test]
fn test_dtrsyl() {
    let device = DeviceBLAS::default();
    let a_vec = leading_block(&get_vec::<f64>('a'), 128, 1024);
    let b_vec = leading_block(&get_vec::<f64>('b'), 128, 1024);
    let a = rt::asarray((a_vec.clone(), [128, 128].c(), &device)).into_dim::<Ix2>().into_owned();
    let b = rt::asarray((b_vec.clone(), [128, 128].c(), &device)).into_dim::<Ix2>().into_owned();
    // two Schur forms: the quasi-triangular operands of the equation
    let (t1_buf, _, _) = DGEES::default().a(a.view()).vectors(false).build().unwrap().run().unwrap();
    let (t2_buf, _, _) = DGEES::default().a(b.view()).vectors(false).build().unwrap().run().unwrap();
    let t1 = t1_buf.into_owned();
    let t2 = t2_buf.into_owned();
    let c_vec: Vec<f64> = a_vec.iter().zip(b_vec.iter()).map(|(&x, &y)| 0.5 * x + 0.25 * y).collect();
    let c0 = rt::asarray((c_vec, [128, 128].c(), &device)).into_dim::<Ix2>().into_owned();
    let c_absmax = c0.raw().iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));

    let mut c = c0.clone();
    let (x_buf, scale, info) =
        DTRSYL::default().a(t1.view()).b(t2.view()).c(c.view_mut()).build().unwrap().run_with_info().unwrap();
    let x = x_buf.into_owned();
    assert_eq!(info, 0);
    assert_eq!(scale, 1.0);

    // the residual of `A X + X B - C` (scale = 1)
    let p = rt::matmul(t1.view(), x.view()).into_owned();
    let q = rt::matmul(x.view(), t2.view()).into_owned();
    let mut max_resid = 0.0f64;
    for ((&pv, &qv), &cv) in p.raw().iter().zip(q.raw()).zip(c0.raw().iter()) {
        max_resid = max_resid.max((pv + qv - cv).abs());
    }
    assert!(
        max_resid <= 1e-10 * c_absmax,
        "the Sylvester residual {max_resid:.3e} exceeds 1e-10 x max|C| = {:.3e}",
        1e-10 * c_absmax
    );
}

/// The closed-form `1 x 1` complex case: `A = [i]`, `B = [2i]`, `C = [1]`
/// gives `x = 1 / (i + 2i) = -i/3`.
#[test]
fn test_ztrsyl_1x1_closed_form() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((vec![c64::new(0.0, 1.0)], [1usize, 1], &device)).into_dim::<Ix2>().into_owned();
    let b = rt::asarray((vec![c64::new(0.0, 2.0)], [1usize, 1], &device)).into_dim::<Ix2>().into_owned();
    let mut c = rt::asarray((vec![c64::new(1.0, 0.0)], [1usize, 1], &device)).into_dim::<Ix2>().into_owned();
    let (x, scale, info) =
        ZTRSYL::default().a(a.view()).b(b.view()).c(c.view_mut()).build().unwrap().run_with_info().unwrap();
    let x = x.into_owned();
    assert_eq!(info, 0);
    assert_eq!(scale, 1.0);
    let expected = c64::new(0.0, -1.0 / 3.0);
    assert!((x[[0, 0]] - expected).norm() < ATOL, "x = {:?}, expected {:?}", x[[0, 0]], expected);
}

/// A small complex residual: the Schur forms of two complex operands,
/// `6 x 6` and `5 x 5` — the standard `?TRSYL` input. `C` is snapshot before
/// the in-place call, so the residual compares against the original RHS.
#[test]
fn test_ztrsyl_residual() {
    let device = DeviceBLAS::default();
    let a = make_case(&data_c64(6, 6), "c-contig", 6, 6, &device);
    let b = make_case(&data_c64(5, 5), "c-contig", 5, 5, &device);
    // the Schur forms of the two operands (the standard `?TRSYL` input)
    let (ta_buf, _, _) = ZGEES::default().a(a.view()).vectors(false).build().unwrap().run().unwrap();
    let (tb_buf, _, _) = ZGEES::default().a(b.view()).vectors(false).build().unwrap().run().unwrap();
    let ta = ta_buf.into_owned();
    let tb = tb_buf.into_owned();
    let mut c = make_case(&data_c64(6, 5), "c-contig", 6, 5, &device);
    let c0 = c.raw().clone();
    let c_absmax = c0.iter().fold(0.0f64, |acc, &v| acc.max(v.norm()));

    let (x_buf, scale, info) =
        ZTRSYL::default().a(ta.view()).b(tb.view()).c(c.view_mut()).build().unwrap().run_with_info().unwrap();
    let x = x_buf.into_owned();
    assert_eq!(info, 0);
    assert_eq!(scale, 1.0);

    let p = rt::matmul(ta.view(), x.view()).into_owned();
    let q = rt::matmul(x.view(), tb.view()).into_owned();
    let mut max_resid = 0.0f64;
    for ((&pv, &qv), &cv) in p.raw().iter().zip(q.raw()).zip(c0.iter()) {
        max_resid = max_resid.max((pv + qv - cv).norm());
    }
    assert!(
        max_resid <= 1e-10 * c_absmax,
        "the complex Sylvester residual {max_resid:.3e} exceeds 1e-10 x max|C| = {:.3e}",
        1e-10 * c_absmax
    );
}

/// The transposition forms exercised by the flag test: `T` for the real
/// driver (`C` coincides with it); `C` for the complex driver, whose LAPACK
/// routine accepts no `T` (`illegal argument 1`).
const TRANS_REAL: [FlagTrans; 1] = [FlagTrans::T];
const TRANS_COMPLEX: [FlagTrans; 1] = [FlagTrans::C];

/// The `trana` / `tranb` / `isgn` knobs: `op(A) X + isgn X op(B) = scale C`
/// for every transposition form and both signs, the residual relative to
/// the largest term; an unsupported `FlagTrans` is rejected before any call.
#[duplicate_item(
    name                 driver  data_fn  trans_flags   elem  ;
    [test_dtrsyl_flags ] [DTRSYL] [data_f64] [TRANS_REAL  ] [f64];
    [test_ztrsyl_flags ] [ZTRSYL] [data_c64] [TRANS_COMPLEX] [c64];
)]
// the real row's `elem::from` is the identity
#[allow(clippy::useless_conversion)]
#[test]
fn name() {
    let device = DeviceBLAS::default();
    let (m, n) = (4usize, 3usize);
    let mut a = rt::asarray((data_fn(m, m), [m, m].c(), &device)).into_dim::<Ix2>().into_owned();
    let mut b = rt::asarray((data_fn(n, n), [n, n].c(), &device)).into_dim::<Ix2>().into_owned();
    make_triangular(&mut a);
    make_triangular(&mut b);
    // both operands come from the same data pool: shift the spectrum of `B`
    // (its diagonal) so no eigenvalue pair `(a, b)` coincides, which would
    // make the `isgn = -1` equation singular
    for i in 0..n {
        b[[i, i]] += elem::from(7.0);
    }
    // the dense `op(t)` for the residual
    let op = |t: &Tensor<elem, DeviceBLAS, Ix2>, f: FlagTrans| {
        let (r, c) = (t.nrow(), t.ncol());
        let v: Vec<_> = (0..r)
            .flat_map(|i| (0..c).map(move |j| (i, j)))
            .map(|(i, j)| match f {
                FlagTrans::N => t[[i, j]],
                FlagTrans::T => t[[j, i]],
                _ => t[[j, i]].conj(),
            })
            .collect();
        rt::asarray((v, [r, c].c(), &device)).into_dim::<Ix2>().into_owned()
    };

    for &trana in &trans_flags {
        for &tranb in &trans_flags {
            for &isgn in &[1 as blas_int, -1] {
                let what = format!("trana {trana:?}, tranb {tranb:?}, isgn {isgn}");
                let mut c = rt::asarray((data_fn(m, n), [m, n].c(), &device)).into_dim::<Ix2>().into_owned();
                let c0 = c.raw().clone();
                let (x_buf, scale, info) = driver::default()
                    .a(a.view())
                    .b(b.view())
                    .c(c.view_mut())
                    .trana(trana)
                    .tranb(tranb)
                    .isgn(isgn)
                    .build()
                    .unwrap()
                    .run_with_info()
                    .unwrap();
                let x = x_buf.into_owned();
                assert_eq!(info, 0, "{what}");

                let (oa, ob) = (op(&a, trana), op(&b, tranb));
                let p = rt::matmul(oa.view(), x.view()).into_owned();
                let q = rt::matmul(x.view(), ob.view()).into_owned();
                let (mut max_resid, mut terms) = (0.0f64, 0.0f64);
                for i in 0..m {
                    for j in 0..n {
                        let rhs = c0[i * n + j] * elem::from(scale);
                        let (pv, qv) = (p[[i, j]], q[[i, j]]);
                        let sgn = if isgn > 0 { <elem as num::One>::one() } else { -<elem as num::One>::one() };
                        max_resid = max_resid.max((pv + sgn * qv - rhs).abs());
                        terms = terms.max(pv.abs()).max(qv.abs()).max(rhs.abs());
                    }
                }
                assert!(max_resid <= 1e-10 * terms, "{what}: residual {max_resid:.3e} vs terms {terms:.3e}");
            }
        }
    }

    // an unsupported flag is rejected before any driver call
    let mut c = rt::asarray((data_fn(m, n), [m, n].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = match driver::default()
        .a(a.view())
        .b(b.view())
        .c(c.view_mut())
        .trana(FlagTrans::CN)
        .build()
        .unwrap()
        .run_with_info()
    {
        Err(err) => err,
        Ok(_) => panic!("FlagTrans::CN must be rejected"),
    };
    assert!(format!("{err}").contains("trana must be"), "error: {err}");
}

/// The layout matrix (skill `lapacke-translation` §4): every layout case ×
/// both device orders × rectangular sizes. Each case carries its own logical
/// operands (extracted element-wise, made triangular, then rebuilt tight for
/// the reference run); `A` and `B` go in as read-only views (copied by the
/// builder), `C` as a mutable view — written in place for an in-order
/// layout, from a work buffer written back otherwise (the visible block
/// destroyed, the padding intact); `C` and `scale` at parity with the
/// reference run of the same logical operands.
#[duplicate_item(
    name                         driver  data_fn  ;
    [test_dtrsyl_layout_matrix ] [DTRSYL] [data_f64];
    [test_ztrsyl_layout_matrix ] [ZTRSYL] [data_c64];
)]
#[test]
fn name() {
    let mut device = DeviceBLAS::default();
    let prev_order = device.default_order();
    for order in [RowMajor, ColMajor] {
        device.set_default_order(order);
        for (m, n) in [(1usize, 1usize), (2, 3), (3, 2), (5, 6), (6, 5)] {
            // one data pool sized for the largest layout case of any operand
            let k = m.max(n);
            let data = data_fn(k, k);
            let what = format!("({m}, {n}) {order:?}");

            // per case: the logical operands of the case's own layout, made
            // triangular, rebuilt tight (column-major, the direct FFI path)
            // for the reference run
            for case in ["f-contig", "f-padded", "c-contig", "c-padded", "non-contig"] {
                let mut a = make_case(&data, case, m, m, &device);
                let mut b = make_case(&data, case, n, n, &device);
                let mut c = make_case(&data, case, m, n, &device);
                make_triangular(&mut a);
                make_triangular(&mut b);
                let logical = |t: &Tensor<_, DeviceBLAS, Ix2>| {
                    (0..t.nrow())
                        .flat_map(|i| (0..t.ncol()).map(move |j| (i, j)))
                        .map(|(i, j)| t[[i, j]])
                        .collect::<Vec<_>>()
                };
                let (a_l, b_l, c_l) = (logical(&a), logical(&b), logical(&c));

                let a_ref = rt::asarray((a_l, [m, m].c(), &device)).into_dim::<Ix2>().into_owned();
                let b_ref = rt::asarray((b_l, [n, n].c(), &device)).into_dim::<Ix2>().into_owned();
                let c_ref = rt::asarray((c_l, [m, n].c(), &device)).into_dim::<Ix2>().into_owned();
                let mut c_ref = c_ref;
                let (x0_buf, scale0, info0) = driver::default()
                    .a(a_ref.view())
                    .b(b_ref.view())
                    .c(c_ref.view_mut())
                    .build()
                    .unwrap()
                    .run_with_info()
                    .unwrap();
                let x0 = x0_buf.into_owned();
                assert_eq!(info0, 0, "{what} {case}: reference run");

                let what = format!("{what} {case}");
                let before = c.raw().clone();
                let (x_buf, scale, info) =
                    driver::default().a(a.view()).b(b.view()).c(c.view_mut()).build().unwrap().run_with_info().unwrap();
                let x = x_buf.into_owned();
                assert_eq!(info, 0, "{what}");
                assert!((scale - scale0).abs() < ATOL, "{what}: scale {scale} vs {scale0}");
                for i in 0..m {
                    for j in 0..n {
                        let (xij, x0ij) = (x[[i, j]], x0[[i, j]]);
                        assert!((xij - x0ij).abs() < ATOL, "{what}: X[{i}, {j}]: {xij:?} vs {x0ij:?}");
                    }
                }
                assert_destroyed_in_place(&what, &before, &c);
            }
        }
    }
    device.set_default_order(prev_order);
}

#[test]
fn test_trsyl_zero_size() {
    let device = DeviceBLAS::default();
    // m == 0: A is 0 x 0, C is 0 x n; no driver call
    let a: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0].f(), &device)).into_dim::<Ix2>();
    let b: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([3usize, 3].f(), &device)).into_dim::<Ix2>();
    let mut c: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 3].f(), &device)).into_dim::<Ix2>();
    let (x, scale, info) =
        DTRSYL::default().a(a.view()).b(b.view()).c(c.view_mut()).build().unwrap().run_with_info().unwrap();
    assert_eq!(x.into_owned().shape(), &[0, 3]);
    assert_eq!(scale, 1.0);
    assert_eq!(info, 0);

    // n == 0: B is 0 x 0, C is m x 0
    let b: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0].f(), &device)).into_dim::<Ix2>();
    let mut c: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([3usize, 0].f(), &device)).into_dim::<Ix2>();
    let (x, scale, info) = {
        let a: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([3usize, 3].f(), &device)).into_dim::<Ix2>();
        DTRSYL::default().a(a.view()).b(b.view()).c(c.view_mut()).build().unwrap().run_with_info().unwrap()
    };
    assert_eq!(x.into_owned().shape(), &[3, 0]);
    assert_eq!(scale, 1.0);
    assert_eq!(info, 0);
}

/// The exactly singular pair `A = B = [[0]]`: `?TRSYL` reports `info = 1`
/// ("the equation is singular") while still writing a scaled result;
/// `run_with_info` returns it, `run` maps it to `InvalidValue`.
#[test]
fn test_dtrsyl_singular_info() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((vec![0.0f64], [1usize, 1], &device)).into_dim::<Ix2>().into_owned();
    let b = rt::asarray((vec![0.0f64], [1usize, 1], &device)).into_dim::<Ix2>().into_owned();
    let mut c = rt::asarray((vec![1.0f64], [1usize, 1], &device)).into_dim::<Ix2>().into_owned();
    let (_, _, info) =
        DTRSYL::default().a(a.view()).b(b.view()).c(c.view_mut()).build().unwrap().run_with_info().unwrap();
    assert_eq!(info, 1, "the singular pair must report info = 1");

    let err = match DTRSYL::default().a(a.view()).b(b.view()).c(c.view_mut()).build().unwrap().run() {
        Err(err) => err,
        Ok(_) => panic!("a singular pair must error through `run`"),
    };
    assert!(format!("{err}").contains("TRSYL"), "error: {err}");
}

/// The user-side leading-dimension checks of the RowMajor path (`lda < m`,
/// `ldb < n`, `ldc < n`), called on the raw driver: the builder tightens
/// every operand before `testify_ld`, so these are unreachable through it.
/// The translation layer reports the Fortran argument indices (`-7` / `-9` /
/// `-11`), the LAPACKE passthrough its own 1-based positions (`-8` / `-10` /
/// `-12`).
// devices without the `lapacke` feature still compile this `cfg`
#[allow(unexpected_cfgs)]
#[test]
fn test_dtrsyl_driver_ld_checks() {
    let device = DeviceBLAS::default();
    let (m, n) = (3usize, 2usize);
    let a = rt::asarray((data_f64(m, m), [m, m].c(), &device)).into_dim::<Ix2>().into_owned();
    let b = rt::asarray((data_f64(n, n), [n, n].c(), &device)).into_dim::<Ix2>().into_owned();
    let mut c = rt::asarray((data_f64(m, n), [m, n].c(), &device)).into_dim::<Ix2>().into_owned();
    let mut scale = 0.0f64;
    // safe: a bad leading dimension is rejected before any operand is read
    let mut run = |lda: usize, ldb: usize, ldc: usize| unsafe {
        DeviceBLAS::driver_trsyl(
            RowMajor,
            'N',
            'N',
            1,
            m,
            n,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            c.as_mut_ptr(),
            ldc,
            &mut scale,
        )
    };
    #[cfg(not(feature = "lapacke"))]
    let (bad_a, bad_b, bad_c) = (-7, -9, -11);
    #[cfg(feature = "lapacke")]
    let (bad_a, bad_b, bad_c) = (-8, -10, -12);
    assert_eq!(run(m - 1, n, n), bad_a, "lda < m");
    assert_eq!(run(m, n - 1, n), bad_b, "ldb < n");
    assert_eq!(run(m, n, n - 1), bad_c, "ldc < n");
    assert_eq!(run(m, n, n), 0, "the tight leading dimensions pass the checks");
}

#[test]
fn test_dtrsyl_rejects_bad_shapes() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((data_f64(3, 4), [3usize, 4], &device)).into_dim::<Ix2>().into_owned();
    let b = rt::asarray((data_f64(3, 3), [3usize, 3], &device)).into_dim::<Ix2>().into_owned();
    let mut c = rt::asarray((data_f64(3, 3), [3usize, 3], &device)).into_dim::<Ix2>().into_owned();
    let err = match DTRSYL::default().a(a.view()).b(b.view()).c(c.view_mut()).build().unwrap().run_with_info() {
        Err(err) => err,
        Ok(_) => panic!("a non-square A must fail"),
    };
    assert!(format!("{err}").contains("square"), "error: {err}");

    // a C of the wrong shape
    let a = rt::asarray((data_f64(3, 3), [3usize, 3], &device)).into_dim::<Ix2>().into_owned();
    let b = rt::asarray((data_f64(3, 3), [3usize, 3], &device)).into_dim::<Ix2>().into_owned();
    let mut c = rt::asarray((data_f64(3, 4), [3usize, 4], &device)).into_dim::<Ix2>().into_owned();
    let err = match DTRSYL::default().a(a.view()).b(b.view()).c(c.view_mut()).build().unwrap().run_with_info() {
        Err(err) => err,
        Ok(_) => panic!("a mismatched C must fail"),
    };
    assert!(format!("{err}").contains("C must be"), "error: {err}");
}
