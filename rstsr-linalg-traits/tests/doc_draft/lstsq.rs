//! `doc_draft` twins for the [`lstsq`](rstsr_linalg_traits::traits_def::lstsq)
//! anchor docstring (`src/docs/lstsq.md`) and the [`LstsqResult`] result type.
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, and numerical
//! results are checked with shape-checked `rt::allclose` and the residual
//! identity `residuals[j] = sum_i (b - a x)[i, j]^2`.
//!
//! `lstsq` exists only on the BLAS devices; `DeviceFaer` has no `LstsqAPI` impl
//! and is exercised only in the refusal notes of the report.

use rstsr::prelude::linalg::LstsqResult;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `rt::allclose`.
macro_rules! assert_allclose {
    ($a:expr, $b:expr, $tol:expr) => {{
        let (a, b) = (&$a, &$b);
        let (av, bv) = (a.view(), b.view());
        assert_eq!(
            av.shape().as_slice(),
            bv.shape().as_slice(),
            "shape mismatch: {:?} vs {:?}",
            av.shape(),
            bv.shape()
        );
        assert!(rt::allclose(&av, &bv, Some($tol)), "element mismatch, shapes {:?} vs {:?}", av.shape(), bv.shape());
    }};
}

/// `residuals[j] == sum_i (b - a x)[i, j]^2` for a tall full-rank slice with matrix `b`.
macro_rules! assert_residual_matrix {
    ($a:expr, $b:expr, $x:expr, $res:expr, $tol:expr) => {{
        let d = (&$b) - (&$a % &$x);
        let m = $b.shape()[0];
        let k = $b.shape()[1];
        assert_eq!(d.shape().as_slice(), [m, k].as_slice());
        for j in 0..k {
            let sum: f64 = (0..m)
                .map(|i| {
                    let v = d[[i, j]] as f64;
                    v * v
                })
                .sum();
            let got = $res[[j]] as f64;
            assert!((sum - got).abs() <= $tol, "residual column {j}: {sum} vs {got}");
        }
    }};
}

/// `residuals == sum_i (b - a x)[i]^2` for a tall full-rank slice with vector `b` (0-d residual).
macro_rules! assert_residual_vector {
    ($a:expr, $b:expr, $x:expr, $res:expr, $tol:expr) => {{
        let d = (&$b) - (&$a % &$x);
        let m = $a.shape()[0];
        assert_eq!(d.shape().as_slice(), [m].as_slice());
        let sum: f64 = (0..m)
            .map(|i| {
                let v = d[[i]] as f64;
                v * v
            })
            .sum();
        let got = $res.to_scalar() as f64;
        assert!((sum - got).abs() <= $tol, "residual: {sum} vs {got}");
    }};
}

/// Tall full-rank diagonal `[[2, 0], [0, 1], [0, 0]]`, singular values `[2, 1]`.
const TALL: [f64; 6] = [2.0, 0.0, 0.0, 1.0, 0.0, 0.0];
/// Matrix right-hand side for `TALL`: `x = [[2, -1], [3, 1]]`, residuals `[25, 1]`.
const TALL_B: [f64; 6] = [4.0, -2.0, 3.0, 1.0, 5.0, 1.0];
/// Vector right-hand side for `TALL`: `x = [2, 3]`, residual `25`.
const TALL_BV: [f64; 3] = [4.0, 3.0, 5.0];

type LstsqF64 = LstsqResult<
    Tensor<f64, DeviceOpenBLAS, IxD>,
    Tensor<f64, DeviceOpenBLAS, IxD>,
    Tensor<usize, DeviceOpenBLAS, IxD>,
    Tensor<f64, DeviceOpenBLAS, IxD>,
>;
type LstsqF32 = LstsqResult<
    Tensor<f32, DeviceOpenBLAS, IxD>,
    Tensor<f32, DeviceOpenBLAS, IxD>,
    Tensor<usize, DeviceOpenBLAS, IxD>,
    Tensor<f32, DeviceOpenBLAS, IxD>,
>;
type LstsqC64 = LstsqResult<
    Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD>,
    Tensor<f64, DeviceOpenBLAS, IxD>,
    Tensor<usize, DeviceOpenBLAS, IxD>,
    Tensor<f64, DeviceOpenBLAS, IxD>,
>;

mod doc_lstsq {
    use super::*;

    #[test]
    fn doc_lstsq_tall_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TALL.to_vec(), [3, 2].c(), &device));
        let b = rt::asarray((TALL_B.to_vec(), [3, 2].c(), &device));

        // matrix right-hand side `(3, 2)`: the solution is `(N, K) = (2, 2)`
        let result: LstsqF64 = rt::linalg::lstsq((&a, &b));
        println!("x:\n{}", result.x);
        assert_eq!(format!("{}", result.x), "[[ 2 -1]\n [ 3 1]]");
        println!("residuals:\n{}", result.residuals);
        assert_eq!(format!("{}", result.residuals), "[ 25 1]");
        println!("singular values:\n{}", result.s);
        assert_eq!(format!("{}", result.s), "[ 2 1]");
        println!("rank:\n{}", result.rank);
        assert_eq!(format!("{}", result.rank), "2");
        println!(
            "shapes x={:?} residuals={:?} s={:?} rank={:?}",
            result.x.shape(),
            result.residuals.shape(),
            result.s.shape(),
            result.rank.shape()
        );
        assert_eq!(format!("{:?}", result.x.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", result.residuals.shape()), "[2]");
        assert_eq!(format!("{:?}", result.s.shape()), "[2]");
        assert_eq!(format!("{:?}", result.rank.shape()), "[]");

        // dtypes: `x: T`, `residuals: T::Real`, `rank: usize`, `s: T::Real`
        let rank: usize = result.rank.to_scalar();
        assert_eq!(rank, 2);
        assert_residual_matrix!(a, b, result.x, result.residuals, 1e-9);

        let expected_x = rt::asarray((vec![2.0_f64, -1.0, 3.0, 1.0], [2, 2].c(), &device));
        assert_allclose!(result.x, expected_x, 0.0);
        assert_allclose!(result.s, rt::asarray((vec![2.0_f64, 1.0], [2].c(), &device)), 0.0);
        assert_allclose!(result.residuals, rt::asarray((vec![25.0_f64, 1.0], [2].c(), &device)), 0.0);

        // the read-only inputs stay untouched and the outputs are fresh buffers
        assert_allclose!(&a, rt::asarray((TALL.to_vec(), [3, 2].c(), &device)), 0.0);
        assert_allclose!(&b, rt::asarray((TALL_B.to_vec(), [3, 2].c(), &device)), 0.0);
        assert_ne!(result.x.storage().as_ptr(), a.storage().as_ptr());

        // fallible spelling agrees
        let fallible = rt::linalg::lstsq_f((&a, &b)).unwrap();
        assert_allclose!(fallible.x, result.x, 0.0);
        assert_eq!(fallible.rank.to_scalar(), 2);

        // `LstsqResult` field access and the tuple conversions
        let (x, residuals, rank, s) = result.into();
        let rebuilt: LstsqF64 = (x, residuals, rank, s).into();
        println!("rebuilt x:\n{}", rebuilt.x);
        assert_eq!(format!("{}", rebuilt.x), "[[ 2 -1]\n [ 3 1]]");
        assert_eq!(rebuilt.rank.to_scalar(), 2);

        // vector right-hand side `(3,)`: the last axis of `x` is squeezed away
        let bv = rt::asarray((TALL_BV.to_vec(), [3].c(), &device));
        let rv = rt::linalg::lstsq((&a, &bv));
        println!("vector x:\n{}", rv.x);
        assert_eq!(format!("{}", rv.x), "[ 2 3]");
        println!("vector residuals:\n{}", rv.residuals);
        assert_eq!(format!("{}", rv.residuals), "25");
        println!("vector s:\n{}", rv.s);
        assert_eq!(format!("{}", rv.s), "[ 2 1]");
        println!("vector rank:\n{}", rv.rank);
        assert_eq!(format!("{}", rv.rank), "2");
        println!(
            "vector shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rv.x.shape(),
            rv.residuals.shape(),
            rv.s.shape(),
            rv.rank.shape()
        );
        assert_eq!(format!("{:?}", rv.x.shape()), "[2]");
        assert_eq!(format!("{:?}", rv.residuals.shape()), "[]");
        assert_eq!(format!("{:?}", rv.s.shape()), "[2]");
        assert_eq!(format!("{:?}", rv.rank.shape()), "[]");
        assert_residual_vector!(a, bv, rv.x, rv.residuals, 1e-9);
    }

    #[test]
    fn doc_lstsq_wide_square_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // wide `2 x 3`: every right-hand side is in range, so the residual is empty
        let a_wide = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0], [2, 3].c(), &device));
        let b_wide = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
        let r_wide = rt::linalg::lstsq((&a_wide, &b_wide));
        println!("wide x:\n{}", r_wide.x);
        assert_eq!(format!("{}", r_wide.x), "[ 2 3 0]");
        println!("wide residuals:\n{}", r_wide.residuals);
        assert_eq!(format!("{}", r_wide.residuals), "[]");
        println!("wide s:\n{}", r_wide.s);
        assert_eq!(format!("{}", r_wide.s), "[ 2 1]");
        println!("wide rank:\n{}", r_wide.rank);
        assert_eq!(format!("{}", r_wide.rank), "2");
        println!(
            "wide shapes x={:?} residuals={:?} s={:?} rank={:?}",
            r_wide.x.shape(),
            r_wide.residuals.shape(),
            r_wide.s.shape(),
            r_wide.rank.shape()
        );
        assert_eq!(format!("{:?}", r_wide.x.shape()), "[3]");
        assert_eq!(format!("{:?}", r_wide.residuals.shape()), "[0]");
        assert_eq!(format!("{:?}", r_wide.s.shape()), "[2]");
        assert_eq!(format!("{:?}", r_wide.rank.shape()), "[]");
        // minimum-norm solution: `a x == b` and the null-space component is zero
        let projected = &a_wide % &r_wide.x;
        assert_eq!(projected.shape().as_slice(), b_wide.shape().as_slice());
        assert_allclose!(projected, b_wide, 0.0);
        assert_eq!(r_wide.x[[2]], 0.0, "the minimum-norm solution has no null-space component");

        // square `2 x 2`: `m <= n`, so the residual is empty as well
        let a_sq = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let b_sq = rt::asarray((vec![2.0_f64, 8.0], [2].c(), &device));
        let r_sq = rt::linalg::lstsq((&a_sq, &b_sq));
        println!("square x:\n{}", r_sq.x);
        assert_eq!(format!("{}", r_sq.x), "[ 1 2]");
        println!("square residuals:\n{}", r_sq.residuals);
        assert_eq!(format!("{}", r_sq.residuals), "[]");
        println!("square s:\n{}", r_sq.s);
        assert_eq!(format!("{}", r_sq.s), "[ 4 2]");
        println!("square rank:\n{}", r_sq.rank);
        assert_eq!(format!("{}", r_sq.rank), "2");
        println!(
            "square shapes x={:?} residuals={:?} s={:?} rank={:?}",
            r_sq.x.shape(),
            r_sq.residuals.shape(),
            r_sq.s.shape(),
            r_sq.rank.shape()
        );
        assert_eq!(format!("{:?}", r_sq.x.shape()), "[2]");
        assert_eq!(format!("{:?}", r_sq.residuals.shape()), "[0]");
        let projected = &a_sq % &r_sq.x;
        assert_eq!(projected.shape().as_slice(), b_sq.shape().as_slice());
        assert_allclose!(projected, b_sq, 0.0);
    }

    #[test]
    fn doc_lstsq_rank_deficient_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // diagonal `3 x 2` of rank 1: `s = [1, 0]`
        let a = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0], [3, 2].c(), &device));
        let b = rt::asarray((TALL_B.to_vec(), [3, 2].c(), &device));
        let r = rt::linalg::lstsq((&a, &b));
        println!("rank-deficient x:\n{}", r.x);
        assert_eq!(format!("{}", r.x), "[[ 4 -2]\n [ 0 0]]");
        println!("rank-deficient residuals:\n{}", r.residuals);
        assert_eq!(format!("{}", r.residuals), "[ NaN NaN]");
        println!("rank-deficient s:\n{}", r.s);
        assert_eq!(format!("{}", r.s), "[ 1 0]");
        println!("rank-deficient rank:\n{}", r.rank);
        assert_eq!(format!("{}", r.rank), "1");
        println!(
            "rank-deficient shapes x={:?} residuals={:?} s={:?} rank={:?}",
            r.x.shape(),
            r.residuals.shape(),
            r.s.shape(),
            r.rank.shape()
        );
        assert_eq!(format!("{:?}", r.x.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", r.residuals.shape()), "[2]");
        assert_eq!(format!("{:?}", r.s.shape()), "[2]");
        assert_eq!(format!("{:?}", r.rank.shape()), "[]");
        // rank 1 < N = 2: every residual column is NaN
        assert!(r.residuals.raw().iter().all(|v| v.is_nan()));

        // the same rank-deficient matrix with a vector right-hand side
        let bv = rt::asarray((vec![4.0_f64, 3.0, 5.0], [3].c(), &device));
        let rv = rt::linalg::lstsq((&a, &bv));
        println!("rank-deficient vector x:\n{}", rv.x);
        assert_eq!(format!("{}", rv.x), "[ 4 0]");
        println!("rank-deficient vector residuals:\n{}", rv.residuals);
        assert_eq!(format!("{}", rv.residuals), "NaN");
        println!("rank-deficient vector s:\n{}", rv.s);
        assert_eq!(format!("{}", rv.s), "[ 1 0]");
        println!("rank-deficient vector rank:\n{}", rv.rank);
        assert_eq!(format!("{}", rv.rank), "1");
        println!(
            "rank-deficient vector shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rv.x.shape(),
            rv.residuals.shape(),
            rv.s.shape(),
            rv.rank.shape()
        );
        assert_eq!(format!("{:?}", rv.x.shape()), "[2]");
        assert_eq!(format!("{:?}", rv.residuals.shape()), "[]");
        assert!(rv.residuals.to_scalar().is_nan());
    }

    #[test]
    fn doc_lstsq_rcond_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // graded diagonal `4 x 3`: singular values `[1, 1e-2, 1e-4]`
        let a =
            rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0, 1e-2, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0], [4, 3].c(), &device));
        let b = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [4].c(), &device));

        // default cutoff `max(M, N) * eps = 4 * eps`: all three singular values survive
        let r_def = rt::linalg::lstsq((&a, &b));
        println!("default s:\n{}", r_def.s);
        assert_eq!(format!("{}", r_def.s), "[ 1 0.01 0.0001]");
        println!("default x:\n{}", r_def.x);
        assert_eq!(format!("{}", r_def.x), "[ 1 200 30000]");
        println!("default residuals:\n{}", r_def.residuals);
        assert_eq!(format!("{}", r_def.residuals), "16");
        println!("default rank:\n{}", r_def.rank);
        assert_eq!(format!("{}", r_def.rank), "3");
        assert_residual_vector!(a, b, r_def.x, r_def.residuals, 1e-9);
        let default_cutoff = 4.0 * f64::EPSILON;
        assert!(default_cutoff < 1e-4, "the default cutoff keeps 1e-4");

        // explicit cutoffs: `s <= rcond * s_max` is dropped and residuals become NaN
        let r_1e3 = rt::linalg::lstsq((&a, &b, 1e-3));
        println!("rcond 1e-3 x:\n{}", r_1e3.x);
        assert_eq!(format!("{}", r_1e3.x), "[ 1 200 0]");
        println!("rcond 1e-3 residuals:\n{}", r_1e3.residuals);
        assert_eq!(format!("{}", r_1e3.residuals), "NaN");
        println!("rcond 1e-3 rank:\n{}", r_1e3.rank);
        assert_eq!(format!("{}", r_1e3.rank), "2");

        let r_1e1 = rt::linalg::lstsq((&a, &b, 1e-1));
        println!("rcond 1e-1 x:\n{}", r_1e1.x);
        assert_eq!(format!("{}", r_1e1.x), "[ 1 0 0]");
        println!("rcond 1e-1 residuals:\n{}", r_1e1.residuals);
        assert_eq!(format!("{}", r_1e1.residuals), "NaN");
        println!("rcond 1e-1 rank:\n{}", r_1e1.rank);
        assert_eq!(format!("{}", r_1e1.rank), "1");

        let r_1e5 = rt::linalg::lstsq((&a, &b, 1e-5));
        println!("rcond 1e-5 x:\n{}", r_1e5.x);
        assert_eq!(format!("{}", r_1e5.x), "[ 1 200 30000]");
        println!("rcond 1e-5 residuals:\n{}", r_1e5.residuals);
        assert_eq!(format!("{}", r_1e5.residuals), "16");
        println!("rcond 1e-5 rank:\n{}", r_1e5.rank);
        assert_eq!(format!("{}", r_1e5.rank), "3");

        // degenerate cutoffs: reference LAPACK clamps `rcond <= 0` and `rcond >= 1`
        // to `eps`; every nonzero singular value here exceeds `eps`, so the clamped
        // and non-clamped conventions agree on this diagonal matrix
        for rc in [0.0_f64, -1.0, 1.0, 2.0] {
            let r = rt::linalg::lstsq((&a, &b, rc));
            println!("rcond {rc} rank:\n{}", r.rank);
            assert_eq!(format!("{}", r.rank), "3");
            assert_allclose!(r.x, r_def.x, 0.0);
            assert_allclose!(r.residuals, r_def.residuals, 0.0);
        }
        // an infinite cutoff is not rejected (only NaN is); it clamps like `rcond >= 1`
        let r_inf = rt::linalg::lstsq((&a, &b, f64::INFINITY));
        println!("rcond inf x:\n{}", r_inf.x);
        assert_eq!(format!("{}", r_inf.x), "[ 1 200 30000]");
        println!("rcond inf rank:\n{}", r_inf.rank);
        assert_eq!(format!("{}", r_inf.rank), "3");

        // NaN is refused through the fallible form
        let err = rt::linalg::lstsq_f((&a, &b, f64::NAN)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(format!("{err}").contains("lstsq: rcond must not be NaN"), "{err}");
    }

    #[test]
    fn doc_lstsq_stack_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // batch `[2]`: `[[2, 0], [0, 1], [0, 0]]` and its double `[[4, 0], [0, 2], [0, 0]]`
        let a_stack =
            rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0], [2, 3, 2].c(), &device));
        let b_stack =
            rt::asarray((vec![4.0_f64, 0.0, 3.0, 0.0, 5.0, 2.0, 4.0, 0.0, 3.0, 0.0, 5.0, 2.0], [2, 3, 2].c(), &device));
        let r = rt::linalg::lstsq((&a_stack, &b_stack));
        println!("stack x:\n{}", r.x);
        assert_eq!(format!("{}", r.x), "[[[ 2 0]\n  [ 3 0]]\n\n [[ 1 0]\n  [ 1.5 0]]]");
        println!("stack residuals:\n{}", r.residuals);
        assert_eq!(format!("{}", r.residuals), "[[ 25 4]\n [ 25 4]]");
        println!("stack s:\n{}", r.s);
        assert_eq!(format!("{}", r.s), "[[ 2 1]\n [ 4 2]]");
        println!("stack rank:\n{}", r.rank);
        assert_eq!(format!("{}", r.rank), "[ 2 2]");
        println!(
            "stack shapes x={:?} residuals={:?} s={:?} rank={:?}",
            r.x.shape(),
            r.residuals.shape(),
            r.s.shape(),
            r.rank.shape()
        );
        assert_eq!(format!("{:?}", r.x.shape()), "[2, 2, 2]");
        assert_eq!(format!("{:?}", r.residuals.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", r.s.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", r.rank.shape()), "[2]");
        println!("stack x[0]:\n{}", r.x.i((0, .., ..)));
        assert_eq!(format!("{}", r.x.i((0, .., ..))), "[[ 2 0]\n [ 3 0]]");
        println!("stack x[1]:\n{}", r.x.i((1, .., ..)));
        assert_eq!(format!("{}", r.x.i((1, .., ..))), "[[ 1 0]\n [ 1.5 0]]");
        println!("stack residuals[1]:\n{}", r.residuals.i((1, ..)));
        assert_eq!(format!("{}", r.residuals.i((1, ..))), "[ 25 4]");
        println!("stack s[1]:\n{}", r.s.i((1, ..)));
        assert_eq!(format!("{}", r.s.i((1, ..))), "[ 4 2]");
        assert_residual_matrix!(
            a_stack.i((0, .., ..)),
            b_stack.i((0, .., ..)),
            r.x.i((0, .., ..)),
            r.residuals.i((0, ..)),
            1e-9
        );
        assert_residual_matrix!(
            a_stack.i((1, .., ..)),
            b_stack.i((1, .., ..)),
            r.x.i((1, .., ..)),
            r.residuals.i((1, ..)),
            1e-9
        );

        // a single right-hand side stack of batch `[1]` broadcasts over a's batch `[2]`
        let b1 = rt::asarray((vec![4.0_f64, 0.0, 3.0, 0.0, 5.0, 2.0], [1, 3, 2].c(), &device));
        let rb = rt::linalg::lstsq((&a_stack, &b1));
        println!("broadcast-b x[0]:\n{}", rb.x.i((0, .., ..)));
        assert_eq!(format!("{}", rb.x.i((0, .., ..))), "[[ 2 0]\n [ 3 0]]");
        println!("broadcast-b x[1]:\n{}", rb.x.i((1, .., ..)));
        assert_eq!(format!("{}", rb.x.i((1, .., ..))), "[[ 1 0]\n [ 1.5 0]]");
        println!("broadcast-b residuals:\n{}", rb.residuals);
        assert_eq!(format!("{}", rb.residuals), "[[ 25 4]\n [ 25 4]]");
        println!("broadcast-b s:\n{}", rb.s);
        assert_eq!(format!("{}", rb.s), "[[ 2 1]\n [ 4 2]]");
        println!("broadcast-b rank:\n{}", rb.rank);
        assert_eq!(format!("{}", rb.rank), "[ 2 2]");
        println!(
            "broadcast-b shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rb.x.shape(),
            rb.residuals.shape(),
            rb.s.shape(),
            rb.rank.shape()
        );
        assert_eq!(format!("{:?}", rb.x.shape()), "[2, 2, 2]");
        assert_eq!(format!("{:?}", rb.residuals.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", rb.s.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", rb.rank.shape()), "[2]");

        // a single `a` of batch `[1]` broadcasts over b's batch `[2]`
        let a1 = rt::asarray((TALL.to_vec(), [1, 3, 2].c(), &device));
        let b_alt =
            rt::asarray((vec![4.0_f64, 0.0, 3.0, 0.0, 5.0, 2.0, 0.0, 4.0, 0.0, 3.0, 2.0, 5.0], [2, 3, 2].c(), &device));
        let ra = rt::linalg::lstsq((&a1, &b_alt));
        println!("broadcast-a x:\n{}", ra.x);
        assert_eq!(format!("{}", ra.x), "[[[ 2 0]\n  [ 3 0]]\n\n [[ 0 2]\n  [ 0 3]]]");
        println!("broadcast-a residuals:\n{}", ra.residuals);
        assert_eq!(format!("{}", ra.residuals), "[[ 25 4]\n [ 4 25]]");
        println!("broadcast-a s:\n{}", ra.s);
        assert_eq!(format!("{}", ra.s), "[[ 2 1]\n [ 2 1]]");
        println!("broadcast-a rank:\n{}", ra.rank);
        assert_eq!(format!("{}", ra.rank), "[ 2 2]");
        println!("broadcast-a x[1]:\n{}", ra.x.i((1, .., ..)));
        assert_eq!(format!("{}", ra.x.i((1, .., ..))), "[[ 0 2]\n [ 0 3]]");
        println!("broadcast-a residuals[1]:\n{}", ra.residuals.i((1, ..)));
        assert_eq!(format!("{}", ra.residuals.i((1, ..))), "[ 4 25]");
        assert_residual_matrix!(
            a1.i((0, .., ..)),
            b_alt.i((0, .., ..)),
            ra.x.i((0, .., ..)),
            ra.residuals.i((0, ..)),
            1e-9
        );
        assert_residual_matrix!(
            a1.i((0, .., ..)),
            b_alt.i((1, .., ..)),
            ra.x.i((1, .., ..)),
            ra.residuals.i((1, ..)),
            1e-9
        );

        // batched vector right-hand sides `(batch, M)`: the last axis of `x` is squeezed
        let b_vec_stack = rt::asarray((vec![4.0_f64, 3.0, 5.0, 0.0, 4.0, 2.0], [2, 3].c(), &device));
        let rv = rt::linalg::lstsq((&a_stack, &b_vec_stack));
        println!("stack vector x:\n{}", rv.x);
        assert_eq!(format!("{}", rv.x), "[[ 2 3]\n [ 0 2]]");
        println!("stack vector residuals:\n{}", rv.residuals);
        assert_eq!(format!("{}", rv.residuals), "[ 25 4]");
        println!("stack vector s:\n{}", rv.s);
        assert_eq!(format!("{}", rv.s), "[[ 2 1]\n [ 4 2]]");
        println!("stack vector rank:\n{}", rv.rank);
        assert_eq!(format!("{}", rv.rank), "[ 2 2]");
        println!(
            "stack vector shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rv.x.shape(),
            rv.residuals.shape(),
            rv.s.shape(),
            rv.rank.shape()
        );
        assert_eq!(format!("{:?}", rv.x.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", rv.residuals.shape()), "[2]");
        assert_eq!(format!("{:?}", rv.s.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", rv.rank.shape()), "[2]");
    }

    #[test]
    fn doc_lstsq_stack_orders_openblas() {
        // the same two systems under RowMajor (matrix axes last) and ColMajor (matrix axes first)
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_row =
            rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0], [2, 3, 2].c(), &row));
        let b_row =
            rt::asarray((vec![4.0_f64, 0.0, 3.0, 0.0, 5.0, 2.0, 4.0, 0.0, 3.0, 0.0, 5.0, 2.0], [2, 3, 2].c(), &row));
        let rr = rt::linalg::lstsq((&a_row, &b_row));
        println!(
            "row-major shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rr.x.shape(),
            rr.residuals.shape(),
            rr.s.shape(),
            rr.rank.shape()
        );
        assert_eq!(format!("{:?}", rr.x.shape()), "[2, 2, 2]");
        assert_eq!(format!("{:?}", rr.residuals.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", rr.s.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", rr.rank.shape()), "[2]");

        // F-order flat data for the matrix axes first: `(M, N, batch)` layout
        let a_col =
            rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 2.0, 0.0], [3, 2, 2].f(), &col));
        let b_col =
            rt::asarray((vec![4.0_f64, 3.0, 5.0, 0.0, 0.0, 2.0, 4.0, 3.0, 5.0, 0.0, 0.0, 2.0], [3, 2, 2].f(), &col));
        let rc = rt::linalg::lstsq((&a_col, &b_col));
        println!(
            "col-major shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rc.x.shape(),
            rc.residuals.shape(),
            rc.s.shape(),
            rc.rank.shape()
        );
        assert_eq!(format!("{:?}", rc.x.shape()), "[2, 2, 2]");
        assert_eq!(format!("{:?}", rc.residuals.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", rc.s.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", rc.rank.shape()), "[2]");

        println!("row-major x[0]:\n{}", rr.x.i((0, .., ..)));
        assert_eq!(format!("{}", rr.x.i((0, .., ..))), "[[ 2 0]\n [ 3 0]]");
        println!("col-major x[0]:\n{}", rc.x.i((.., .., 0)));
        assert_eq!(format!("{}", rc.x.i((.., .., 0))), "[[ 2 0]\n [ 3 0]]");
        println!("row-major x[1]:\n{}", rr.x.i((1, .., ..)));
        assert_eq!(format!("{}", rr.x.i((1, .., ..))), "[[ 1 0]\n [ 1.5 0]]");
        println!("col-major x[1]:\n{}", rc.x.i((.., .., 1)));
        assert_eq!(format!("{}", rc.x.i((.., .., 1))), "[[ 1 0]\n [ 1.5 0]]");
        println!("row-major residuals:\n{}", rr.residuals);
        assert_eq!(format!("{}", rr.residuals), "[[ 25 4]\n [ 25 4]]");
        println!("col-major residuals:\n{}", rc.residuals);
        assert_eq!(format!("{}", rc.residuals), "[[ 25 25]\n [ 4 4]]");
        println!("row-major s:\n{}", rr.s);
        assert_eq!(format!("{}", rr.s), "[[ 2 1]\n [ 4 2]]");
        println!("col-major s:\n{}", rc.s);
        assert_eq!(format!("{}", rc.s), "[[ 2 4]\n [ 1 2]]");
        println!("row-major rank:\n{}", rr.rank);
        assert_eq!(format!("{}", rr.rank), "[ 2 2]");
        println!("col-major rank:\n{}", rc.rank);
        assert_eq!(format!("{}", rc.rank), "[ 2 2]");

        // the same logical matrix gives the same logical result under both orders
        // (`rt::allclose` would refuse the two device instances, so compare scalars)
        for k in 0..2 {
            for i in 0..2 {
                for j in 0..2 {
                    assert_eq!(rr.x.i((k, i, j)).to_scalar(), rc.x.i((i, j, k)).to_scalar());
                }
            }
            for j in 0..2 {
                assert_eq!(rr.residuals.i((k, j)).to_scalar(), rc.residuals.i((j, k)).to_scalar());
                assert_eq!(rr.s.i((k, j)).to_scalar(), rc.s.i((j, k)).to_scalar());
            }
            assert_eq!(rr.rank.i(k).to_scalar(), rc.rank.i(k).to_scalar());
        }

        // a single matrix under both orders: F-order flat data is column-major
        let a_s = rt::asarray((TALL.to_vec(), [3, 2].c(), &row));
        let b_s = rt::asarray((TALL_BV.to_vec(), [3].c(), &row));
        let r_s = rt::linalg::lstsq((&a_s, &b_s));
        println!(
            "single row-major: x={} residual={} s={} rank={} shapes {:?} {:?} {:?} {:?}",
            r_s.x,
            r_s.residuals,
            r_s.s,
            r_s.rank,
            r_s.x.shape(),
            r_s.residuals.shape(),
            r_s.s.shape(),
            r_s.rank.shape()
        );
        assert_eq!(
            format!(
                "{}|{}|{}|{}|{:?}|{:?}|{:?}|{:?}",
                r_s.x,
                r_s.residuals,
                r_s.s,
                r_s.rank,
                r_s.x.shape(),
                r_s.residuals.shape(),
                r_s.s.shape(),
                r_s.rank.shape()
            ),
            "[ 2 3]|25|[ 2 1]|2|[2]|[]|[2]|[]"
        );
        let a_sf = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0], [3, 2].f(), &col));
        let b_sf = rt::asarray((TALL_BV.to_vec(), [3].f(), &col));
        let r_sf = rt::linalg::lstsq((&a_sf, &b_sf));
        println!(
            "single col-major: x={} residual={} s={} rank={} shapes {:?} {:?} {:?} {:?}",
            r_sf.x,
            r_sf.residuals,
            r_sf.s,
            r_sf.rank,
            r_sf.x.shape(),
            r_sf.residuals.shape(),
            r_sf.s.shape(),
            r_sf.rank.shape()
        );
        assert_eq!(
            format!(
                "{}|{}|{}|{}|{:?}|{:?}|{:?}|{:?}",
                r_sf.x,
                r_sf.residuals,
                r_sf.s,
                r_sf.rank,
                r_sf.x.shape(),
                r_sf.residuals.shape(),
                r_sf.s.shape(),
                r_sf.rank.shape()
            ),
            "[ 2 3]|25|[ 2 1]|2|[2]|[]|[2]|[]"
        );
    }

    #[test]
    fn doc_lstsq_stack_nonsquare_orders_openblas() {
        // Non-square matrix axes make the per-order shape convention visible:
        // RowMajor `x: (batch, N, K)` and `residuals: (batch, K)`; ColMajor
        // `x: (N, K, batch)` and `residuals: (K, batch)`.
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);

        // two stacked `3 x 2` systems: a = diag(2, 1) tall, b = rows [1, 2, 3], [4, 5, 6], [7, 8,
        // 9]
        let a_row =
            rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0], [2, 3, 2].c(), &row));
        let b_row = rt::asarray((
            vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            [2, 3, 3].c(),
            &row,
        ));
        let rr = rt::linalg::lstsq((&a_row, &b_row));
        println!(
            "nonsquare row shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rr.x.shape(),
            rr.residuals.shape(),
            rr.s.shape(),
            rr.rank.shape()
        );
        assert_eq!(
            format!(
                "nonsquare row shapes x={:?} residuals={:?} s={:?} rank={:?}",
                rr.x.shape(),
                rr.residuals.shape(),
                rr.s.shape(),
                rr.rank.shape()
            ),
            "nonsquare row shapes x=[2, 2, 3] residuals=[2, 3] s=[2, 2] rank=[2]"
        );
        println!("nonsquare row x[0]:\n{}", rr.x.i((0, .., ..)));
        assert_eq!(format!("{}", rr.x.i((0, .., ..))), "[[ 0.5 1 1.5]\n [ 4 5 6]]");
        println!("nonsquare row residuals[0]:\n{}", rr.residuals.i((0, ..)));
        assert_eq!(format!("{}", rr.residuals.i((0, ..))), "[ 49 64 81]");
        println!("nonsquare row s[0]:\n{}", rr.s.i((0, ..)));
        assert_eq!(format!("{}", rr.s.i((0, ..))), "[ 2 1]");

        // F-order flat data for the matrix axes first: a per batch `[2, 0, 0, 0, 1, 0]`,
        // b per batch the columns `[1, 4, 7, 2, 5, 8, 3, 6, 9]` of the same rows
        let a_col =
            rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0], [3, 2, 2].f(), &col));
        let b_col = rt::asarray((
            vec![1.0_f64, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0],
            [3, 3, 2].f(),
            &col,
        ));
        let rc = rt::linalg::lstsq((&a_col, &b_col));
        println!(
            "nonsquare col shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rc.x.shape(),
            rc.residuals.shape(),
            rc.s.shape(),
            rc.rank.shape()
        );
        assert_eq!(
            format!(
                "nonsquare col shapes x={:?} residuals={:?} s={:?} rank={:?}",
                rc.x.shape(),
                rc.residuals.shape(),
                rc.s.shape(),
                rc.rank.shape()
            ),
            "nonsquare col shapes x=[2, 3, 2] residuals=[3, 2] s=[2, 2] rank=[2]"
        );
        println!("nonsquare col x[0]:\n{}", rc.x.i((.., .., 0)));
        assert_eq!(format!("{}", rc.x.i((.., .., 0))), "[[ 0.5 1 1.5]\n [ 4 5 6]]");
        println!("nonsquare col residuals[0]:\n{}", rc.residuals.i((.., 0)));
        assert_eq!(format!("{}", rc.residuals.i((.., 0))), "[ 49 64 81]");
        println!("nonsquare col s[0]:\n{}", rc.s.i((.., 0)));
        assert_eq!(format!("{}", rc.s.i((.., 0))), "[ 2 1]");

        // the same logical stack gives the same logical outputs under both orders
        for k in 0..2 {
            for i in 0..2 {
                for j in 0..3 {
                    assert_eq!(rr.x.i((k, i, j)).to_scalar(), rc.x.i((i, j, k)).to_scalar());
                }
            }
            for j in 0..3 {
                assert_eq!(rr.residuals.i((k, j)).to_scalar(), rc.residuals.i((j, k)).to_scalar());
            }
            for j in 0..2 {
                assert_eq!(rr.s.i((k, j)).to_scalar(), rc.s.i((j, k)).to_scalar());
            }
            assert_eq!(rr.rank.i(k).to_scalar(), rc.rank.i(k).to_scalar());
        }

        // batched vector right-hand sides: batch `[3]`, `M = 3`, `N = 2`
        let a_rv = rt::asarray((
            vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [3, 3, 2].c(),
            &row,
        ));
        let b_rv = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [3, 3].c(), &row));
        let rrv = rt::linalg::lstsq((&a_rv, &b_rv));
        println!(
            "nonsquare row-vec shapes x={:?} residuals={:?} s={:?} rank={:?}; x[0]={}",
            rrv.x.shape(),
            rrv.residuals.shape(),
            rrv.s.shape(),
            rrv.rank.shape(),
            rrv.x.i((0, ..))
        );
        assert_eq!(
            format!(
                "nonsquare row-vec shapes x={:?} residuals={:?} s={:?} rank={:?}; x[0]={}",
                rrv.x.shape(),
                rrv.residuals.shape(),
                rrv.s.shape(),
                rrv.rank.shape(),
                rrv.x.i((0, ..))
            ),
            "nonsquare row-vec shapes x=[3, 2] residuals=[3] s=[3, 2] rank=[3]; x[0]=[ 0.5 2]"
        );
        let a_cv = rt::asarray((
            vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [3, 2, 3].f(),
            &col,
        ));
        let b_cv = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [3, 3].f(), &col));
        let rcv = rt::linalg::lstsq((&a_cv, &b_cv));
        println!(
            "nonsquare col-vec shapes x={:?} residuals={:?} s={:?} rank={:?}; x[0]={}",
            rcv.x.shape(),
            rcv.residuals.shape(),
            rcv.s.shape(),
            rcv.rank.shape(),
            rcv.x.i((.., 0))
        );
        assert_eq!(
            format!(
                "nonsquare col-vec shapes x={:?} residuals={:?} s={:?} rank={:?}; x[0]={}",
                rcv.x.shape(),
                rcv.residuals.shape(),
                rcv.s.shape(),
                rcv.rank.shape(),
                rcv.x.i((.., 0))
            ),
            "nonsquare col-vec shapes x=[2, 3] residuals=[3] s=[2, 3] rank=[3]; x[0]=[ 0.5 2]"
        );
    }

    #[test]
    fn doc_lstsq_ownership_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // a non-diagonal tall matrix that the factorization actually reduces
        let a = rt::asarray((vec![3.0_f64, 0.0, 4.0, 0.0, 0.0, 1.0], [3, 2].c(), &device));
        let b = rt::asarray((TALL_B.to_vec(), [3, 2].c(), &device));
        let b_before = b.raw().clone();
        let reference = rt::linalg::lstsq((&a, &b));

        // read-only `a`: left untouched, `x` is a fresh buffer
        let a_before = a.raw().clone();
        assert_allclose!(&a, rt::asarray((a_before.clone(), [3, 2].c(), &device)), 0.0);
        assert_ne!(reference.x.storage().as_ptr(), a.storage().as_ptr());

        // in-order mutable `a`: consumed in place by the factorization
        let mut a_mut = a.to_owned();
        let before = a_mut.raw().clone();
        let r_mut = rt::linalg::lstsq((a_mut.view_mut(), &b));
        let changed = a_mut.raw().as_slice() != before.as_slice();
        println!("in-order mutable a changed in place: {changed}");
        assert_eq!(format!("{changed}"), "true");
        assert_allclose!(r_mut.x, reference.x, 1e-12);
        assert_allclose!(r_mut.residuals, reference.residuals, 1e-12);
        assert_allclose!(r_mut.s, reference.s, 1e-12);
        assert_eq!(r_mut.rank.to_scalar(), reference.rank.to_scalar());
        assert_ne!(r_mut.x.storage().as_ptr(), a_mut.storage().as_ptr());

        // off-order mutable `a`: factored from a work buffer, the caller's `a` stays intact
        let mut a_off = rt::asarray((vec![3.0_f64, 4.0, 0.0, 0.0, 0.0, 1.0], [3, 2].f(), &device))
            .into_contig_f(ColMajor)
            .unwrap()
            .into_owned()
            .into_dim::<Ix2>();
        let before_off = a_off.raw().clone();
        let r_off = rt::linalg::lstsq((a_off.view_mut(), &b));
        let changed_off = a_off.raw().as_slice() != before_off.as_slice();
        println!("off-order mutable a changed in place: {changed_off}");
        assert_eq!(format!("{changed_off}"), "false");
        assert_allclose!(r_off.x, reference.x, 1e-12);
        assert_allclose!(r_off.residuals, reference.residuals, 1e-12);

        // owned `a`: consumed; the result holds fresh buffers
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let r_owned = rt::linalg::lstsq((owned, &b));
        let fresh = r_owned.x.storage().as_ptr() != owned_ptr;
        println!("owned a: x is a fresh buffer: {fresh}");
        assert_eq!(format!("{fresh}"), "true");
        assert_allclose!(r_owned.x, reference.x, 1e-12);
        assert_allclose!(r_owned.residuals, reference.residuals, 1e-12);

        // wide non-diagonal `a` (m < n): in-place reduction applies under RowMajor as well
        let a_wide = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let b_wide = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let wide_ref = rt::linalg::lstsq((&a_wide, &b_wide));
        let mut a_wide_mut = a_wide.to_owned();
        let before_wide = a_wide_mut.raw().clone();
        let r_wide_mut = rt::linalg::lstsq((a_wide_mut.view_mut(), &b_wide));
        let changed_wide = a_wide_mut.raw().as_slice() != before_wide.as_slice();
        println!("wide in-order mutable a changed in place: {changed_wide}");
        assert_eq!(format!("{changed_wide}"), "true");
        assert_allclose!(r_wide_mut.x, wide_ref.x, 1e-12);
        assert_allclose!(r_wide_mut.s, wide_ref.s, 1e-12);
        assert_eq!(r_wide_mut.residuals.shape().as_slice(), [0].as_slice());

        // stacked non-diagonal `a` (no broadcast): in-place reduction still applies
        let a_stack =
            rt::asarray((vec![3.0_f64, 0.0, 4.0, 0.0, 0.0, 1.0, 6.0, 0.0, 8.0, 0.0, 0.0, 2.0], [2, 3, 2].c(), &device));
        let b_stack = rt::asarray((
            vec![4.0_f64, -2.0, 3.0, 1.0, 5.0, 1.0, 4.0, -2.0, 3.0, 1.0, 5.0, 1.0],
            [2, 3, 2].c(),
            &device,
        ));
        let stack_ref = rt::linalg::lstsq((&a_stack, &b_stack));
        let mut a_stack_mut = a_stack.to_owned();
        let before_stack = a_stack_mut.raw().clone();
        let r_stack = rt::linalg::lstsq((a_stack_mut.view_mut(), &b_stack));
        let changed_stack = a_stack_mut.raw().as_slice() != before_stack.as_slice();
        println!("stacked in-order mutable a changed in place: {changed_stack}");
        assert_eq!(format!("{changed_stack}"), "true");
        assert_allclose!(r_stack.x, stack_ref.x, 1e-12);

        // a mutable `a` that must be broadcast cannot be consumed
        let a_b1 = rt::asarray((vec![3.0_f64, 0.0, 4.0, 0.0, 0.0, 1.0], [1, 3, 2].c(), &device));
        let b_alt =
            rt::asarray((vec![4.0_f64, 0.0, 3.0, 0.0, 5.0, 2.0, 0.0, 4.0, 0.0, 3.0, 2.0, 5.0], [2, 3, 2].c(), &device));
        let bcast_ref = rt::linalg::lstsq((&a_b1, &b_alt));
        let mut a_b1_mut = a_b1.to_owned();
        let before_bcast = a_b1_mut.raw().clone();
        let r_bcast = rt::linalg::lstsq((a_b1_mut.view_mut(), &b_alt));
        let changed_bcast = a_b1_mut.raw().as_slice() != before_bcast.as_slice();
        println!("broadcast-batch mutable a changed in place: {changed_bcast}");
        assert_eq!(format!("{changed_bcast}"), "false");
        assert_allclose!(r_bcast.x, bcast_ref.x, 1e-12);

        // `b` is only read on every route
        assert_eq!(b.raw().as_slice(), b_before.as_slice());
    }

    #[test]
    fn doc_lstsq_zero_size_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // `m == 0`: a zero solution of shape `(N, K)` (vector form: `(N,)`)
        let a_m0: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros_f(([0usize, 5], &device)).unwrap().into_dim::<Ix2>();
        let b_m0: Tensor<f64, DeviceOpenBLAS, Ix1> = rt::zeros_f(([0usize], &device)).unwrap().into_dim::<Ix1>();
        let r_m0 = rt::linalg::lstsq((&a_m0, &b_m0));
        println!("m=0 x:\n{}", r_m0.x);
        assert_eq!(format!("{}", r_m0.x), "[ 0 0 0 0 0]");
        println!("m=0 residuals:\n{}", r_m0.residuals);
        assert_eq!(format!("{}", r_m0.residuals), "[]");
        println!("m=0 rank:\n{}", r_m0.rank);
        assert_eq!(format!("{}", r_m0.rank), "0");
        println!(
            "m=0 shapes x={:?} residuals={:?} s={:?} rank={:?}",
            r_m0.x.shape(),
            r_m0.residuals.shape(),
            r_m0.s.shape(),
            r_m0.rank.shape()
        );
        assert_eq!(format!("{:?}", r_m0.x.shape()), "[5]");
        assert_eq!(format!("{:?}", r_m0.residuals.shape()), "[0]");
        assert_eq!(format!("{:?}", r_m0.s.shape()), "[0]");
        assert_eq!(format!("{:?}", r_m0.rank.shape()), "[]");

        // `n == 0 < m`: empty solution and singular values; residuals are `sum_i b_i^2`
        let a_n0: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros_f(([5usize, 0], &device)).unwrap().into_dim::<Ix2>();
        let b_n0 = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0], [5].c(), &device)).into_dim::<Ix1>();
        let r_n0 = rt::linalg::lstsq((&a_n0, &b_n0));
        println!("n=0 x:\n{}", r_n0.x);
        assert_eq!(format!("{}", r_n0.x), "[]");
        println!("n=0 residuals:\n{}", r_n0.residuals);
        assert_eq!(format!("{}", r_n0.residuals), "55");
        println!("n=0 rank:\n{}", r_n0.rank);
        assert_eq!(format!("{}", r_n0.rank), "0");
        println!(
            "n=0 shapes x={:?} residuals={:?} s={:?} rank={:?}",
            r_n0.x.shape(),
            r_n0.residuals.shape(),
            r_n0.s.shape(),
            r_n0.rank.shape()
        );
        assert_eq!(format!("{:?}", r_n0.x.shape()), "[0]");
        assert_eq!(format!("{:?}", r_n0.residuals.shape()), "[]");
        assert_eq!(format!("{:?}", r_n0.s.shape()), "[0]");
        assert_eq!(format!("{:?}", r_n0.rank.shape()), "[]");

        // `n == 0` with a matrix right-hand side: column sums of squares of `b`
        let b_n0m =
            rt::asarray(((1..=10).map(|v| v as f64).collect::<Vec<_>>(), [5usize, 2].c(), &device)).into_dim::<Ix2>();
        let r_n0m = rt::linalg::lstsq((&a_n0, &b_n0m));
        println!("n=0 matrix-b x:\n{}", r_n0m.x);
        assert_eq!(format!("{}", r_n0m.x), "[]");
        println!("n=0 matrix-b residuals:\n{}", r_n0m.residuals);
        assert_eq!(format!("{}", r_n0m.residuals), "[ 165 220]");
        println!("n=0 matrix-b rank:\n{}", r_n0m.rank);
        assert_eq!(format!("{}", r_n0m.rank), "0");
        println!(
            "n=0 matrix-b shapes x={:?} residuals={:?} s={:?}",
            r_n0m.x.shape(),
            r_n0m.residuals.shape(),
            r_n0m.s.shape()
        );
        assert_eq!(format!("{:?}", r_n0m.x.shape()), "[0, 2]");
        assert_eq!(format!("{:?}", r_n0m.residuals.shape()), "[2]");
        assert_eq!(format!("{:?}", r_n0m.s.shape()), "[0]");

        // an empty batch stays empty at the leading batch axes
        let a_eb: Tensor<f64, DeviceOpenBLAS, Ix3> = rt::zeros_f(([0usize, 3, 2], &device)).unwrap().into_dim::<Ix3>();
        let b_eb: Tensor<f64, DeviceOpenBLAS, Ix3> = rt::zeros_f(([0usize, 3, 2], &device)).unwrap().into_dim::<Ix3>();
        let r_eb = rt::linalg::lstsq((&a_eb, &b_eb));
        println!("empty batch x:\n{}", r_eb.x);
        assert_eq!(format!("{}", r_eb.x), "[]");
        println!("empty batch residuals:\n{}", r_eb.residuals);
        assert_eq!(format!("{}", r_eb.residuals), "[]");
        println!("empty batch rank:\n{}", r_eb.rank);
        assert_eq!(format!("{}", r_eb.rank), "[]");
        println!(
            "empty batch shapes x={:?} residuals={:?} s={:?} rank={:?}",
            r_eb.x.shape(),
            r_eb.residuals.shape(),
            r_eb.s.shape(),
            r_eb.rank.shape()
        );
        assert_eq!(format!("{:?}", r_eb.x.shape()), "[0, 2, 2]");
        assert_eq!(format!("{:?}", r_eb.residuals.shape()), "[0, 2]");
        assert_eq!(format!("{:?}", r_eb.s.shape()), "[0, 2]");
        assert_eq!(format!("{:?}", r_eb.rank.shape()), "[0]");
    }

    #[test]
    fn doc_lstsq_dtypes_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // f32: `x`, `residuals` and `s` are f32, `rank` is still usize
        let a32 = rt::asarray((vec![2.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0], [3, 2].c(), &device));
        let b32 = rt::asarray((vec![4.0_f32, -2.0, 3.0, 1.0, 5.0, 1.0], [3, 2].c(), &device));
        let r32: LstsqF32 = rt::linalg::lstsq((&a32, &b32));
        println!("f32 x:\n{}", r32.x);
        assert_eq!(format!("{}", r32.x), "[[ 2 -1]\n [ 3 1]]");
        println!("f32 residuals:\n{}", r32.residuals);
        assert_eq!(format!("{}", r32.residuals), "[ 25 1]");
        println!("f32 s:\n{}", r32.s);
        assert_eq!(format!("{}", r32.s), "[ 2 1]");
        println!("f32 rank:\n{}", r32.rank);
        assert_eq!(format!("{}", r32.rank), "2");
        assert_residual_matrix!(a32, b32, r32.x, r32.residuals, 1e-4);

        let a32_rd = rt::asarray((vec![1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0], [3, 2].c(), &device));
        let r32_rd = rt::linalg::lstsq((&a32_rd, &b32));
        println!("f32 rank-deficient x:\n{}", r32_rd.x);
        assert_eq!(format!("{}", r32_rd.x), "[[ 4 -2]\n [ 0 0]]");
        println!("f32 rank-deficient residuals:\n{}", r32_rd.residuals);
        assert_eq!(format!("{}", r32_rd.residuals), "[ NaN NaN]");
        println!("f32 rank-deficient s:\n{}", r32_rd.s);
        assert_eq!(format!("{}", r32_rd.s), "[ 1 0]");
        println!("f32 rank-deficient rank:\n{}", r32_rd.rank);
        assert_eq!(format!("{}", r32_rd.rank), "1");

        // f32 rcond: diagonal `4 x 3` with singular values `[2, 1, 1e-4]`
        let a32_g =
            rt::asarray((vec![2.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0], [4, 3].c(), &device));
        let b32_g = rt::asarray((vec![1.0_f32, 2.0, 3.0, 4.0], [4].c(), &device));
        let r32_g = rt::linalg::lstsq((&a32_g, &b32_g, 1e-3_f32));
        println!("f32 rcond 1e-3 x:\n{}", r32_g.x);
        assert_eq!(format!("{}", r32_g.x), "[ 0.5 2 0]");
        println!("f32 rcond 1e-3 residuals:\n{}", r32_g.residuals);
        assert_eq!(format!("{}", r32_g.residuals), "NaN");
        println!("f32 rcond 1e-3 s:\n{}", r32_g.s);
        assert_eq!(format!("{}", r32_g.s), "[ 2 1 0.0001]");
        println!("f32 rcond 1e-3 rank:\n{}", r32_g.rank);
        assert_eq!(format!("{}", r32_g.rank), "2");

        // f32 vector right-hand side: `x` is 1-D, `residuals` is 0-D
        let b32v = rt::asarray((vec![4.0_f32, 3.0, 5.0], [3].c(), &device));
        let r32v = rt::linalg::lstsq((&a32, &b32v));
        println!("f32 vector x:\n{}", r32v.x);
        assert_eq!(format!("{}", r32v.x), "[ 2 3]");
        println!("f32 vector residuals:\n{}", r32v.residuals);
        assert_eq!(format!("{}", r32v.residuals), "25");
        println!("f32 vector s:\n{}", r32v.s);
        assert_eq!(format!("{}", r32v.s), "[ 2 1]");
        println!("f32 vector shapes x={:?} residuals={:?}", r32v.x.shape(), r32v.residuals.shape());
        assert_eq!(format!("{:?}", r32v.x.shape()), "[2]");
        assert_eq!(format!("{:?}", r32v.residuals.shape()), "[]");

        // c64: the solution is complex, residuals and singular values are real f64
        let a_c = rt::asarray((
            vec![
                num::Complex::new(2.0_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(1.0_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
            ],
            [3, 2].c(),
            &device,
        ));
        let b_c = rt::asarray((
            vec![
                num::Complex::new(4.0_f64, 0.0),
                num::Complex::new(-2.0, 0.0),
                num::Complex::new(3.0, 0.0),
                num::Complex::new(1.0, 0.0),
                num::Complex::new(5.0, 0.0),
                num::Complex::new(1.0, 0.0),
            ],
            [3, 2].c(),
            &device,
        ));
        let r_c: LstsqC64 = rt::linalg::lstsq((&a_c, &b_c));
        println!("c64 residuals:\n{}", r_c.residuals);
        assert_eq!(format!("{}", r_c.residuals), "[ 25 1]");
        println!("c64 s:\n{}", r_c.s);
        assert_eq!(format!("{}", r_c.s), "[ 2 1]");
        println!("c64 rank:\n{}", r_c.rank);
        assert_eq!(format!("{}", r_c.rank), "2");
        println!(
            "c64 shapes x={:?} residuals={:?} s={:?} rank={:?}",
            r_c.x.shape(),
            r_c.residuals.shape(),
            r_c.s.shape(),
            r_c.rank.shape()
        );
        assert_eq!(format!("{:?}", r_c.x.shape()), "[2, 2]");
        assert_eq!(format!("{:?}", r_c.residuals.shape()), "[2]");
        assert_eq!(format!("{:?}", r_c.s.shape()), "[2]");
        assert_eq!(format!("{:?}", r_c.rank.shape()), "[]");

        // genuinely complex system: `A = diag(2i, 1)` tall, `b = [4i, 3, 5]`
        let a_ci = rt::asarray((
            vec![
                num::Complex::new(0.0_f64, 2.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(1.0_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
            ],
            [3, 2].c(),
            &device,
        ));
        let b_ci = rt::asarray((
            vec![num::Complex::new(0.0_f64, 4.0), num::Complex::new(3.0, 0.0), num::Complex::new(5.0, 0.0)],
            [3].c(),
            &device,
        ));
        let r_ci = rt::linalg::lstsq((&a_ci, &b_ci));
        println!("complex x:\n{}", r_ci.x);
        assert_eq!(format!("{}", r_ci.x), "[ 2+0i 3+0i]");
        println!("complex residuals:\n{}", r_ci.residuals);
        assert_eq!(format!("{}", r_ci.residuals), "25");
        println!("complex s:\n{}", r_ci.s);
        assert_eq!(format!("{}", r_ci.s), "[ 2 1]");
        println!("complex rank:\n{}", r_ci.rank);
        assert_eq!(format!("{}", r_ci.rank), "2");
        let d_ci = &b_ci - &a_ci % &r_ci.x;
        let expected_d = rt::asarray((
            vec![num::Complex::new(0.0_f64, 0.0), num::Complex::new(0.0, 0.0), num::Complex::new(5.0, 0.0)],
            [3].c(),
            &device,
        ));
        assert_allclose!(d_ci, expected_d, 0.0);
    }

    #[test]
    fn doc_lstsq_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TALL.to_vec(), [3, 2].c(), &device));
        let b = rt::asarray((TALL_B.to_vec(), [3, 2].c(), &device));

        // `a` with fewer than two dimensions
        let a1d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let b1d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::lstsq_f((a1d.view(), b1d.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("lstsq: a must be at least 2-D, got 1"), "{err}");

        // the infallible spelling unwraps the error and panics; `_f` is the
        // error-reporting form
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = rt::linalg::lstsq((a1d.view(), b1d.view()));
        }))
        .is_err();
        std::panic::set_hook(prev_hook);
        println!("infallible lstsq panicked on 1-D a: {panicked}");
        assert_eq!(format!("{panicked}"), "true");

        // `b`'s row dimension does not match `a`
        let b_short = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::lstsq_f((&a, b_short.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("lstsq: b's row dimension must match a"), "{err}");

        // `b` rank is neither `a`'s rank (matrix form) nor one less (vector form)
        let b3 = rt::asarray((vec![1.0_f64; 36], [3, 4, 3].c(), &device));
        let err = rt::linalg::lstsq_f((&a, b3.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("lstsq: b must be (..., M, K) or (..., M) for a's rank"), "{err}");

        // batch shapes that do not broadcast
        let a_b3 = rt::asarray((vec![1.0_f64; 36], [3, 3, 4].c(), &device));
        let b_b2 = rt::asarray((vec![1.0_f64; 12], [2, 3, 2].c(), &device));
        let err = rt::linalg::lstsq_f((&a_b3, &b_b2)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("Broadcasting failed"), "{err}");

        // `rcond = NaN` is refused; `+inf` is accepted and clamps like `rcond >= 1`
        let err = rt::linalg::lstsq_f((&a, &b, f64::NAN)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(format!("{err}").contains("lstsq: rcond must not be NaN"), "{err}");
        let r_inf = rt::linalg::lstsq((&a, &b, f64::INFINITY));
        assert_eq!(format!("{}", r_inf.x), "[[ 2 -1]\n [ 3 1]]");
        assert_eq!(format!("{}", r_inf.residuals), "[ 25 1]");
        assert_eq!(format!("{}", r_inf.rank), "2");
    }

    #[test]
    fn doc_lstsq_docstring_lines_openblas() {
        // the composed lines displayed in `src/docs/lstsq.md`
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_row =
            rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0], [2, 3, 2].c(), &row));
        let b_row =
            rt::asarray((vec![4.0_f64, 0.0, 3.0, 0.0, 5.0, 2.0, 4.0, 0.0, 3.0, 0.0, 5.0, 2.0], [2, 3, 2].c(), &row));
        let rr = rt::linalg::lstsq((&a_row, &b_row));
        let l1 = format!(
            "row-major shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rr.x.shape(),
            rr.residuals.shape(),
            rr.s.shape(),
            rr.rank.shape()
        );
        println!("{l1}");
        assert_eq!(l1, "row-major shapes x=[2, 2, 2] residuals=[2, 2] s=[2, 2] rank=[2]");
        let l2 = format!("row-major s:\n{}", rr.s);
        println!("{l2}");
        assert_eq!(l2, "row-major s:\n[[ 2 1]\n [ 4 2]]");

        let a_col =
            rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 2.0, 0.0], [3, 2, 2].f(), &col));
        let b_col =
            rt::asarray((vec![4.0_f64, 3.0, 5.0, 0.0, 0.0, 2.0, 4.0, 3.0, 5.0, 0.0, 0.0, 2.0], [3, 2, 2].f(), &col));
        let rc = rt::linalg::lstsq((&a_col, &b_col));
        let l3 = format!(
            "col-major shapes x={:?} residuals={:?} s={:?} rank={:?}",
            rc.x.shape(),
            rc.residuals.shape(),
            rc.s.shape(),
            rc.rank.shape()
        );
        println!("{l3}");
        assert_eq!(l3, "col-major shapes x=[2, 2, 2] residuals=[2, 2] s=[2, 2] rank=[2]");
        let l4 = format!("col-major s:\n{}", rc.s);
        println!("{l4}");
        assert_eq!(l4, "col-major s:\n[[ 2 4]\n [ 1 2]]");
    }
}
