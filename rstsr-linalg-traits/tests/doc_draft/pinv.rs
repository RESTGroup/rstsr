//! `doc_draft` twins for the [`pinv`](rstsr_linalg_traits::traits_def::pinv)
//! anchor docstring (`src/docs/pinv.md`), the [`PinvResult`] result type and the
//! [`PinvRtol`] tolerance type.
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, and numerical
//! results are checked with shape-checked `rt::allclose` and the Moore-Penrose
//! identities `A A^+ A = A` and `A^+ A A^+ = A^+`.
//!
//! `pinv` exists on both `DeviceFaer` and `DeviceOpenBLAS`. The two-argument
//! `pinv((a, rtol))` with a [`PinvRtol`] tolerance exists only on `DeviceFaer`;
//! the CPU BLAS device takes `pinv(&a)` or `pinv((a, atol, rtol))`. `PinvResult`
//! is not re-exported through `rstsr::prelude::linalg`, so it is imported from
//! `rstsr_linalg_traits::traits_def` here.

use rstsr::prelude::linalg::PinvRtol;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;
use rstsr_linalg_traits::traits_def::PinvResult;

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

/// Moore-Penrose identities `A A^+ A == A` and `A^+ A A^+ == A^+`, shape-checked.
macro_rules! assert_pinv_identities {
    ($a:expr, $p:expr, $tol:expr) => {{
        assert_allclose!($a % $p % $a, $a, $tol);
        assert_allclose!($p % $a % $p, $p, $tol);
    }};
}

/// Tall `3 x 2` matrix `[[0, 0], [2, 0], [0, 4]]` with full column rank.
const TALL: [f64; 6] = [0.0, 0.0, 2.0, 0.0, 0.0, 4.0];
/// `diag(2, 1, 1e-4)`: singular values `[2, 1, 1e-4]`, inverse diagonal `[0.5, 1, 10000]`.
const GRADED: [f64; 9] = [2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-4];
/// Row-major stack `[diag(2, 1), I, diag(4, 2)]`.
const STACK: [f64; 12] = [2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0, 2.0];
/// Row-major stack `[diag(2, 4), [[1, 2], [2, 4]], diag(1, 0)]`: per-matrix ranks `(2, 1, 1)`.
const STACK_MIXED: [f64; 12] = [2.0, 0.0, 0.0, 4.0, 1.0, 2.0, 2.0, 4.0, 1.0, 0.0, 0.0, 0.0];

mod doc_pinv {
    use super::*;

    #[test]
    fn doc_pinv_basic_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TALL.to_vec(), [3, 2].c(), &device));
        let result: PinvResult<Tensor<f64, DeviceFaer, IxD>> = rt::linalg::pinv(&a);
        println!("pinv:\n{}", result.pinv);
        assert_eq!(format!("{}", result.pinv), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
        println!("pinv shape: {:?}", result.pinv.shape());
        assert_eq!(format!("{:?}", result.pinv.shape()), "[2, 3]");
        println!("rank: {}", result.rank);
        assert_eq!(format!("{}", result.rank), "2");
        let rank: usize = result.rank;
        assert_eq!(rank, 2);

        // Moore-Penrose identities and `A^+ A == I` for full column rank
        assert_pinv_identities!(&a, &result.pinv, 1e-12);
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_allclose!(&result.pinv % &a, eye, 1e-12);

        // read-only input stays untouched; the output is a fresh buffer
        assert_allclose!(&a, rt::asarray((TALL.to_vec(), [3, 2].c(), &device)), 0.0);
        assert_ne!(result.pinv.storage().as_ptr(), a.storage().as_ptr());

        // accepted input forms: read-only, view, owned, fallible
        let r_view = rt::linalg::pinv(a.view());
        let r_owned = rt::linalg::pinv(a.to_owned());
        let r_fallible = rt::linalg::pinv_f(&a).unwrap();
        println!("forms ranks: {} {} {} {}", result.rank, r_view.rank, r_owned.rank, r_fallible.rank);
        assert_eq!(format!("{} {} {} {}", result.rank, r_view.rank, r_owned.rank, r_fallible.rank), "2 2 2 2");
        assert_allclose!(r_view.pinv, result.pinv, 0.0);
        assert_allclose!(r_owned.pinv, result.pinv, 0.0);
        assert_allclose!(r_fallible.pinv, result.pinv, 0.0);

        // `PinvResult` field access and the `(pinv, rank)` conversions
        let (pinv, rank) = result.into();
        let rebuilt: PinvResult<Tensor<f64, DeviceFaer, IxD>> = (pinv, rank).into();
        println!("rebuilt pinv:\n{}", rebuilt.pinv);
        assert_eq!(format!("{}", rebuilt.pinv), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
        assert_eq!(rebuilt.rank, 2);
    }

    #[test]
    fn doc_pinv_basic_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TALL.to_vec(), [3, 2].c(), &device));
        let result: PinvResult<Tensor<f64, DeviceOpenBLAS, IxD>> = rt::linalg::pinv(&a);
        println!("pinv:\n{}", result.pinv);
        assert_eq!(format!("{}", result.pinv), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
        println!("pinv shape: {:?}", result.pinv.shape());
        assert_eq!(format!("{:?}", result.pinv.shape()), "[2, 3]");
        println!("rank: {}", result.rank);
        assert_eq!(format!("{}", result.rank), "2");
        let rank: usize = result.rank;
        assert_eq!(rank, 2);

        assert_pinv_identities!(&a, &result.pinv, 1e-12);
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_allclose!(&result.pinv % &a, eye, 1e-12);
        assert_allclose!(&a, rt::asarray((TALL.to_vec(), [3, 2].c(), &device)), 0.0);
        assert_ne!(result.pinv.storage().as_ptr(), a.storage().as_ptr());

        // the explicit `(a, atol, rtol)` form with both zero reproduces the default here
        let r_zero = rt::linalg::pinv((&a, 0.0_f64, 0.0_f64));
        println!("(a, 0, 0):\n{}", r_zero.pinv);
        assert_eq!(format!("{}", r_zero.pinv), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
        println!("(a, 0, 0) rank: {}", r_zero.rank);
        assert_eq!(format!("{}", r_zero.rank), "2");

        let r_view = rt::linalg::pinv(a.view());
        let r_owned = rt::linalg::pinv(a.to_owned());
        let r_fallible = rt::linalg::pinv_f(&a).unwrap();
        println!("forms ranks: {} {} {} {}", result.rank, r_view.rank, r_owned.rank, r_fallible.rank);
        assert_eq!(format!("{} {} {} {}", result.rank, r_view.rank, r_owned.rank, r_fallible.rank), "2 2 2 2");
        assert_allclose!(r_view.pinv, result.pinv, 0.0);
        assert_allclose!(r_owned.pinv, result.pinv, 0.0);
        assert_allclose!(r_fallible.pinv, result.pinv, 0.0);

        let (pinv, rank) = result.into();
        let rebuilt: PinvResult<Tensor<f64, DeviceOpenBLAS, IxD>> = (pinv, rank).into();
        println!("rebuilt pinv:\n{}", rebuilt.pinv);
        assert_eq!(format!("{}", rebuilt.pinv), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
        assert_eq!(rebuilt.rank, 2);
    }

    #[test]
    fn doc_pinv_rtol_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((GRADED.to_vec(), [3, 3].c(), &device));

        // default cutoff `max(M, N) * eps = 3 * eps` keeps `s = 1e-4`
        let r_default = rt::linalg::pinv(&a);
        println!("default pinv:\n{}", r_default.pinv);
        assert_eq!(format!("{}", r_default.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 10000]]");
        println!("default rank: {}", r_default.rank);
        assert_eq!(format!("{}", r_default.rank), "3");
        let default_cutoff = 3.0 * f64::EPSILON;
        assert!(default_cutoff < 1e-4);

        // scalar relative tolerance: `1e-3` drops `s = 1e-4`; `1e-5` keeps it
        let r_1e3 = rt::linalg::pinv((&a, 1e-3_f64));
        println!("rtol 1e-3 pinv:\n{}", r_1e3.pinv);
        assert_eq!(format!("{}", r_1e3.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 0]]");
        println!("rtol 1e-3 rank: {}", r_1e3.rank);
        assert_eq!(format!("{}", r_1e3.rank), "2");
        let r_1e5 = rt::linalg::pinv((&a, 1e-5_f64));
        println!("rtol 1e-5 rank: {}", r_1e5.rank);
        assert_eq!(format!("{}", r_1e5.rank), "3");
        assert_allclose!(r_1e5.pinv, r_default.pinv, 0.0);
        // `rtol == 1.0` drops every singular value (cutoff is strict `>`)
        let r_one = rt::linalg::pinv((&a, 1.0_f64));
        println!("rtol 1.0 pinv:\n{}", r_one.pinv);
        assert_eq!(format!("{}", r_one.pinv), "[[ 0 0 0]\n [ 0 0 0]\n [ 0 0 0]]");
        println!("rtol 1.0 rank: {}", r_one.rank);
        assert_eq!(format!("{}", r_one.rank), "0");
        // non-finite tolerances are accepted: NaN and +inf keep nothing, -inf keeps all
        let zeros3: Tensor<f64, DeviceFaer, Ix2> = rt::zeros_f(([3usize, 3], &device)).unwrap().into_dim::<Ix2>();
        let r_nan = rt::linalg::pinv((&a, f64::NAN));
        println!("rtol NaN rank: {}", r_nan.rank);
        assert_eq!(format!("{}", r_nan.rank), "0");
        assert_allclose!(r_nan.pinv, zeros3, 0.0);
        let r_inf = rt::linalg::pinv((&a, f64::INFINITY));
        println!("rtol +inf rank: {}", r_inf.rank);
        assert_eq!(format!("{}", r_inf.rank), "0");
        let r_ninf = rt::linalg::pinv((&a, f64::NEG_INFINITY));
        println!("rtol -inf rank: {}", r_ninf.rank);
        assert_eq!(format!("{}", r_ninf.rank), "3");
        assert_allclose!(r_ninf.pinv, r_default.pinv, 0.0);

        // accepted tolerance spellings: `()`, `None`, enum `None`, enum `Float`,
        // a 0-d tensor, and enum `Array`
        let r_parens = rt::linalg::pinv((&a, ()));
        let r_none = rt::linalg::pinv((&a, None));
        let r_enum_none = rt::linalg::pinv((&a, PinvRtol::<f64, DeviceFaer>::default()));
        let r_enum_float = rt::linalg::pinv((&a, PinvRtol::<f64, DeviceFaer>::Float(1e-3)));
        let r_0d = rt::linalg::pinv((&a, rt::from_scalar(1e-3_f64, &device)));
        let r_enum_array =
            rt::linalg::pinv((&a, PinvRtol::<f64, DeviceFaer>::Array(rt::from_scalar(1e-3_f64, &device))));
        println!(
            "spellings ranks: {} {} {} {} {} {}",
            r_parens.rank, r_none.rank, r_enum_none.rank, r_enum_float.rank, r_0d.rank, r_enum_array.rank
        );
        assert_eq!(
            format!(
                "{} {} {} {} {} {}",
                r_parens.rank, r_none.rank, r_enum_none.rank, r_enum_float.rank, r_0d.rank, r_enum_array.rank
            ),
            "3 3 3 2 2 2"
        );
        assert_allclose!(r_parens.pinv, r_default.pinv, 0.0);
        assert_allclose!(r_enum_float.pinv, r_1e3.pinv, 0.0);
        assert_allclose!(r_0d.pinv, r_1e3.pinv, 0.0);
        assert_allclose!(r_enum_array.pinv, r_1e3.pinv, 0.0);

        // `(a, atol, rtol)`: cutoff is `atol + rtol * s_max`
        let r_atol = rt::linalg::pinv((&a, 0.0_f64, 1e-3_f64));
        println!("(a, 0, 1e-3) pinv:\n{}", r_atol.pinv);
        assert_eq!(format!("{}", r_atol.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 0]]");
        println!("(a, 0, 1e-3) rank: {}", r_atol.rank);
        assert_eq!(format!("{}", r_atol.rank), "2");
        let r_atol1 = rt::linalg::pinv((&a, 1.0_f64, 0.0_f64));
        println!("(a, 1, 0) pinv:\n{}", r_atol1.pinv);
        assert_eq!(format!("{}", r_atol1.pinv), "[[ 0.5 0 0]\n [ 0 0 0]\n [ 0 0 0]]");
        println!("(a, 1, 0) rank: {}", r_atol1.rank);
        assert_eq!(format!("{}", r_atol1.rank), "1");
        let r_atol0 = rt::linalg::pinv((&a, 0.0_f64, 1.0_f64));
        println!("(a, 0, 1.0) pinv:\n{}", r_atol0.pinv);
        assert_eq!(format!("{}", r_atol0.pinv), "[[ 0 0 0]\n [ 0 0 0]\n [ 0 0 0]]");
        println!("(a, 0, 1.0) rank: {}", r_atol0.rank);
        assert_eq!(format!("{}", r_atol0.rank), "0");

        // `atol + rtol * s_max` boundary: `atol = 1.5` drops `s = 1` and keeps `s = 2`
        let r_mixed = rt::linalg::pinv((&a, 1.5_f64, 0.0_f64));
        println!("(a, 1.5, 0) rank: {}", r_mixed.rank);
        assert_eq!(format!("{}", r_mixed.rank), "1");
    }

    #[test]
    fn doc_pinv_cutoff_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((GRADED.to_vec(), [3, 3].c(), &device));

        let r_default = rt::linalg::pinv(&a);
        println!("default pinv:\n{}", r_default.pinv);
        assert_eq!(format!("{}", r_default.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 10000]]");
        println!("default rank: {}", r_default.rank);
        assert_eq!(format!("{}", r_default.rank), "3");

        // `(a, atol, rtol)`: cutoff is `atol + rtol * s_max`
        let r_1e3 = rt::linalg::pinv((&a, 0.0_f64, 1e-3_f64));
        println!("(a, 0, 1e-3) pinv:\n{}", r_1e3.pinv);
        assert_eq!(format!("{}", r_1e3.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 0]]");
        println!("(a, 0, 1e-3) rank: {}", r_1e3.rank);
        assert_eq!(format!("{}", r_1e3.rank), "2");
        let r_1e5 = rt::linalg::pinv((&a, 0.0_f64, 1e-5_f64));
        println!("(a, 0, 1e-5) rank: {}", r_1e5.rank);
        assert_eq!(format!("{}", r_1e5.rank), "3");
        assert_allclose!(r_1e5.pinv, r_default.pinv, 0.0);
        let r_zero = rt::linalg::pinv((&a, 0.0_f64, 0.0_f64));
        println!("(a, 0, 0) rank: {}", r_zero.rank);
        assert_eq!(format!("{}", r_zero.rank), "3");
        assert_allclose!(r_zero.pinv, r_default.pinv, 0.0);
        let r_one = rt::linalg::pinv((&a, 0.0_f64, 1.0_f64));
        println!("(a, 0, 1.0) pinv:\n{}", r_one.pinv);
        assert_eq!(format!("{}", r_one.pinv), "[[ 0 0 0]\n [ 0 0 0]\n [ 0 0 0]]");
        println!("(a, 0, 1.0) rank: {}", r_one.rank);
        assert_eq!(format!("{}", r_one.rank), "0");
        let r_atol1 = rt::linalg::pinv((&a, 1.0_f64, 0.0_f64));
        println!("(a, 1, 0) pinv:\n{}", r_atol1.pinv);
        assert_eq!(format!("{}", r_atol1.pinv), "[[ 0.5 0 0]\n [ 0 0 0]\n [ 0 0 0]]");
        println!("(a, 1, 0) rank: {}", r_atol1.rank);
        assert_eq!(format!("{}", r_atol1.rank), "1");
        let r_mixed = rt::linalg::pinv((&a, 1.5_f64, 0.0_f64));
        println!("(a, 1.5, 0) rank: {}", r_mixed.rank);
        assert_eq!(format!("{}", r_mixed.rank), "1");
        // non-finite tolerances are accepted: NaN and +inf keep nothing, -inf keeps all
        let zeros3: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros_f(([3usize, 3], &device)).unwrap().into_dim::<Ix2>();
        let r_nan = rt::linalg::pinv((&a, 0.0_f64, f64::NAN));
        println!("(a, 0, NaN) rank: {}", r_nan.rank);
        assert_eq!(format!("{}", r_nan.rank), "0");
        assert_allclose!(r_nan.pinv, zeros3, 0.0);
        let r_inf = rt::linalg::pinv((&a, 0.0_f64, f64::INFINITY));
        println!("(a, 0, +inf) rank: {}", r_inf.rank);
        assert_eq!(format!("{}", r_inf.rank), "0");
        let r_ninf = rt::linalg::pinv((&a, 0.0_f64, f64::NEG_INFINITY));
        println!("(a, 0, -inf) rank: {}", r_ninf.rank);
        assert_eq!(format!("{}", r_ninf.rank), "3");
        assert_allclose!(r_ninf.pinv, r_default.pinv, 0.0);

        // rank-1 `[[1, 2], [2, 4]]`: the default tolerance keeps rank 1, and the
        // pseudoinverse is `A^T / 25`
        let rank1 = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &device));
        let r1 = rt::linalg::pinv(&rank1);
        println!("rank-1 default rank: {}", r1.rank);
        assert_eq!(format!("{}", r1.rank), "1");
        let r1_tol = rt::linalg::pinv((&rank1, 0.0_f64, 1e-3_f64));
        println!("rank-1 (a, 0, 1e-3) rank: {}", r1_tol.rank);
        assert_eq!(format!("{}", r1_tol.rank), "1");
        let expected = rt::asarray((vec![0.04_f64, 0.08, 0.08, 0.16], [2, 2].c(), &device));
        assert_allclose!(r1.pinv, expected, 1e-12);
        assert_allclose!(r1_tol.pinv, expected, 1e-12);
        assert_pinv_identities!(&rank1, &r1.pinv, 1e-12);
        assert_pinv_identities!(&rank1, &r1_tol.pinv, 1e-12);
    }

    #[test]
    fn doc_pinv_stack_faer() {
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);

        // batch `[3]` under RowMajor: `[diag(2, 1), I, diag(4, 2)]`
        let a_row = rt::asarray((STACK.to_vec(), [3, 2, 2].c(), &row));
        let r = rt::linalg::pinv(&a_row);
        println!("stack rank: {}", r.rank);
        assert_eq!(format!("{}", r.rank), "2");
        println!("stack pinv shape: {:?}", r.pinv.shape());
        assert_eq!(format!("{:?}", r.pinv.shape()), "[3, 2, 2]");
        println!("stack pinv[0]:\n{}", r.pinv.i((0, .., ..)));
        assert_eq!(format!("{}", r.pinv.i((0, .., ..))), "[[ 0.5 0]\n [ 0 1]]");
        println!("stack pinv[1]:\n{}", r.pinv.i((1, .., ..)));
        assert_eq!(format!("{}", r.pinv.i((1, .., ..))), "[[ 1 0]\n [ 0 1]]");
        println!("stack pinv[2]:\n{}", r.pinv.i((2, .., ..)));
        assert_eq!(format!("{}", r.pinv.i((2, .., ..))), "[[ 0.25 0]\n [ 0 0.5]]");

        // an array tolerance `[0, 1, 0]` zeroes the middle matrix only
        let arr = rt::asarray((vec![0.0_f64, 1.0, 0.0], [3].c(), &row));
        let r_arr = rt::linalg::pinv((&a_row, arr));
        println!("array-rtol rank: {}", r_arr.rank);
        assert_eq!(format!("{}", r_arr.rank), "2");
        println!("array-rtol pinv[0]:\n{}", r_arr.pinv.i((0, .., ..)));
        assert_eq!(format!("{}", r_arr.pinv.i((0, .., ..))), "[[ 0.5 0]\n [ 0 1]]");
        println!("array-rtol pinv[1]:\n{}", r_arr.pinv.i((1, .., ..)));
        assert_eq!(format!("{}", r_arr.pinv.i((1, .., ..))), "[[ 0 0]\n [ 0 0]]");
        println!("array-rtol pinv[2]:\n{}", r_arr.pinv.i((2, .., ..)));
        assert_eq!(format!("{}", r_arr.pinv.i((2, .., ..))), "[[ 0.25 0]\n [ 0 0.5]]");

        // a length-1 array broadcasts over the batch: `[1.0]` has cutoff
        // `1.0 * s_max`, which drops every singular value (strict `>`)
        let bcast_loose = rt::asarray((vec![1.0_f64], [1].c(), &row));
        let r_loose = rt::linalg::pinv((&a_row, bcast_loose));
        println!("broadcast rtol 1.0 rank: {}", r_loose.rank);
        assert_eq!(format!("{}", r_loose.rank), "0");
        let zeros: Tensor<f64, DeviceFaer, Ix3> = rt::zeros_f(([3usize, 2, 2], &row)).unwrap().into_dim::<Ix3>();
        assert_allclose!(r_loose.pinv, zeros, 0.0);
        assert!(r_loose.pinv.raw().iter().all(|v| *v == 0.0));

        // the same logical stack under ColMajor: F-order flat data, matrix axes first
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        let a_col = rt::asarray((STACK.to_vec(), [2, 2, 3].f(), &col));
        let rc = rt::linalg::pinv(&a_col);
        println!("col stack rank: {}", rc.rank);
        assert_eq!(format!("{}", rc.rank), "2");
        println!("col stack pinv shape: {:?}", rc.pinv.shape());
        assert_eq!(format!("{:?}", rc.pinv.shape()), "[2, 2, 3]");
        println!("col stack pinv[0]:\n{}", rc.pinv.i((.., .., 0)));
        assert_eq!(format!("{}", rc.pinv.i((.., .., 0))), "[[ 0.5 0]\n [ 0 1]]");
        println!("col stack pinv[1]:\n{}", rc.pinv.i((.., .., 1)));
        assert_eq!(format!("{}", rc.pinv.i((.., .., 1))), "[[ 1 0]\n [ 0 1]]");
        println!("col stack pinv[2]:\n{}", rc.pinv.i((.., .., 2)));
        assert_eq!(format!("{}", rc.pinv.i((.., .., 2))), "[[ 0.25 0]\n [ 0 0.5]]");
        let arr_col = rt::asarray((vec![0.0_f64, 1.0, 0.0], [3].c(), &col));
        let r_arr_col = rt::linalg::pinv((&a_col, arr_col));
        println!("col array-rtol rank: {}", r_arr_col.rank);
        assert_eq!(format!("{}", r_arr_col.rank), "2");
        // compare on the col-major device (`rt::allclose` refuses mixed devices)
        let z2_col = rt::asarray((vec![0.0_f64; 4], [2, 2].c(), &col));
        assert_allclose!(r_arr_col.pinv.i((.., .., 0)), rc.pinv.i((.., .., 0)), 0.0);
        assert_allclose!(r_arr_col.pinv.i((.., .., 1)), z2_col, 0.0);
        assert_allclose!(r_arr_col.pinv.i((.., .., 2)), rc.pinv.i((.., .., 2)), 0.0);

        // `rank` is the largest per-matrix rank of the stack: (2, 1, 1) -> 2
        let a_mixed = rt::asarray((STACK_MIXED.to_vec(), [3, 2, 2].c(), &row));
        let rm = rt::linalg::pinv(&a_mixed);
        let singles = [
            rt::linalg::pinv(&a_mixed.i((0, .., ..)).to_owned()).rank,
            rt::linalg::pinv(&a_mixed.i((1, .., ..)).to_owned()).rank,
            rt::linalg::pinv(&a_mixed.i((2, .., ..)).to_owned()).rank,
        ];
        println!("mixed stack rank: {}; single ranks: {:?}", rm.rank, singles);
        assert_eq!(
            format!("mixed stack rank: {}; single ranks: {:?}", rm.rank, singles),
            "mixed stack rank: 2; single ranks: [2, 1, 1]"
        );
        println!("mixed stack pinv[0]:\n{}", rm.pinv.i((0, .., ..)));
        assert_eq!(format!("{}", rm.pinv.i((0, .., ..))), "[[ 0.5 0]\n [ 0 0.25]]");
        println!("mixed stack pinv[2]:\n{}", rm.pinv.i((2, .., ..)));
        assert_eq!(format!("{}", rm.pinv.i((2, .., ..))), "[[ 1 0]\n [ 0 0]]");
        let expected_rank1 = rt::asarray((vec![0.04_f64, 0.08, 0.08, 0.16], [2, 2].c(), &row));
        assert_allclose!(rm.pinv.i((1, .., ..)), expected_rank1, 1e-12);
        assert_pinv_identities!(&a_mixed, &rm.pinv, 1e-12);

        // non-square matrix axes `3 x 2`: pinv shape is `(batch, N, M)` under RowMajor
        // and `(N, M, batch)` under ColMajor
        let tall_row =
            rt::asarray((vec![0.0_f64, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0], [2, 3, 2].c(), &row));
        let r_tall = rt::linalg::pinv(&tall_row);
        println!("tall stack row shape={:?} rank={}", r_tall.pinv.shape(), r_tall.rank);
        assert_eq!(
            format!("tall stack row shape={:?} rank={}", r_tall.pinv.shape(), r_tall.rank),
            "tall stack row shape=[2, 2, 3] rank=2"
        );
        println!("tall stack row pinv[0]:\n{}", r_tall.pinv.i((0, .., ..)));
        assert_eq!(format!("{}", r_tall.pinv.i((0, .., ..))), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
        // F-order flat data `[0, 2, 0, 0, 0, 4]` per batch for `[[0, 0], [2, 0], [0, 4]]`
        let tall_col =
            rt::asarray((vec![0.0_f64, 2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0], [3, 2, 2].f(), &col));
        let c_tall = rt::linalg::pinv(&tall_col);
        println!("tall stack col shape={:?} rank={}", c_tall.pinv.shape(), c_tall.rank);
        assert_eq!(
            format!("tall stack col shape={:?} rank={}", c_tall.pinv.shape(), c_tall.rank),
            "tall stack col shape=[2, 3, 2] rank=2"
        );
        println!("tall stack col pinv[0]:\n{}", c_tall.pinv.i((.., .., 0)));
        assert_eq!(format!("{}", c_tall.pinv.i((.., .., 0))), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
    }

    #[test]
    fn doc_pinv_stack_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);

        // `rank` is the largest per-matrix rank of the stack: (2, 1, 1) -> 2
        let a_row = rt::asarray((STACK_MIXED.to_vec(), [3, 2, 2].c(), &row));
        let r = rt::linalg::pinv(&a_row);
        let singles = [
            rt::linalg::pinv(&a_row.i((0, .., ..)).to_owned()).rank,
            rt::linalg::pinv(&a_row.i((1, .., ..)).to_owned()).rank,
            rt::linalg::pinv(&a_row.i((2, .., ..)).to_owned()).rank,
        ];
        println!("mixed stack rank: {}; single ranks: {:?}", r.rank, singles);
        assert_eq!(
            format!("mixed stack rank: {}; single ranks: {:?}", r.rank, singles),
            "mixed stack rank: 2; single ranks: [2, 1, 1]"
        );
        println!("mixed stack pinv shape: {:?}", r.pinv.shape());
        assert_eq!(format!("{:?}", r.pinv.shape()), "[3, 2, 2]");
        println!("mixed stack pinv[0]:\n{}", r.pinv.i((0, .., ..)));
        assert_eq!(format!("{}", r.pinv.i((0, .., ..))), "[[ 0.5 0]\n [ 0 0.25]]");
        println!("mixed stack pinv[2]:\n{}", r.pinv.i((2, .., ..)));
        assert_eq!(format!("{}", r.pinv.i((2, .., ..))), "[[ 1 0]\n [ 0 0]]");
        // the rank-1 slice's pinv carries SVD noise, so compare numerically only
        let expected_rank1 = rt::asarray((vec![0.04_f64, 0.08, 0.08, 0.16], [2, 2].c(), &row));
        assert_allclose!(r.pinv.i((1, .., ..)), expected_rank1, 1e-12);
        assert_pinv_identities!(&a_row, &r.pinv, 1e-12);

        // the same logical stack under ColMajor: F-order flat data, matrix axes first
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_col = rt::asarray((STACK_MIXED.to_vec(), [2, 2, 3].f(), &col));
        let rc = rt::linalg::pinv(&a_col);
        println!("col mixed stack rank: {}", rc.rank);
        assert_eq!(format!("{}", rc.rank), "2");
        println!("col mixed stack pinv shape: {:?}", rc.pinv.shape());
        assert_eq!(format!("{:?}", rc.pinv.shape()), "[2, 2, 3]");
        println!("col mixed stack pinv[0]:\n{}", rc.pinv.i((.., .., 0)));
        assert_eq!(format!("{}", rc.pinv.i((.., .., 0))), "[[ 0.5 0]\n [ 0 0.25]]");
        println!("col mixed stack pinv[2]:\n{}", rc.pinv.i((.., .., 2)));
        assert_eq!(format!("{}", rc.pinv.i((.., .., 2))), "[[ 1 0]\n [ 0 0]]");
        // compare on the col-major device (`rt::allclose` refuses mixed devices)
        let e0_col = rt::asarray((vec![0.5_f64, 0.0, 0.0, 0.25], [2, 2].c(), &col));
        let e1_col = rt::asarray((vec![0.04_f64, 0.08, 0.08, 0.16], [2, 2].c(), &col));
        let e2_col = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &col));
        assert_allclose!(rc.pinv.i((.., .., 0)), e0_col, 1e-12);
        assert_allclose!(rc.pinv.i((.., .., 1)), e1_col, 1e-12);
        assert_allclose!(rc.pinv.i((.., .., 2)), e2_col, 1e-12);
        assert_pinv_identities!(&a_col, &rc.pinv, 1e-12);

        // non-square matrix axes `3 x 2`: pinv shape is `(batch, N, M)` under RowMajor
        // and `(N, M, batch)` under ColMajor
        let tall_row =
            rt::asarray((vec![0.0_f64, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0], [2, 3, 2].c(), &row));
        let r_tall = rt::linalg::pinv(&tall_row);
        println!("tall stack row shape={:?} rank={}", r_tall.pinv.shape(), r_tall.rank);
        assert_eq!(
            format!("tall stack row shape={:?} rank={}", r_tall.pinv.shape(), r_tall.rank),
            "tall stack row shape=[2, 2, 3] rank=2"
        );
        println!("tall stack row pinv[0]:\n{}", r_tall.pinv.i((0, .., ..)));
        assert_eq!(format!("{}", r_tall.pinv.i((0, .., ..))), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
        let tall_col =
            rt::asarray((vec![0.0_f64, 2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0], [3, 2, 2].f(), &col));
        let c_tall = rt::linalg::pinv(&tall_col);
        println!("tall stack col shape={:?} rank={}", c_tall.pinv.shape(), c_tall.rank);
        assert_eq!(
            format!("tall stack col shape={:?} rank={}", c_tall.pinv.shape(), c_tall.rank),
            "tall stack col shape=[2, 3, 2] rank=2"
        );
        println!("tall stack col pinv[0]:\n{}", c_tall.pinv.i((.., .., 0)));
        assert_eq!(format!("{}", c_tall.pinv.i((.., .., 0))), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
        assert_pinv_identities!(&tall_row, &r_tall.pinv, 1e-12);
        assert_pinv_identities!(&tall_col, &c_tall.pinv, 1e-12);
    }

    #[test]
    fn doc_pinv_dtypes_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);

        // f32: the output keeps the input dtype; `rank` is still usize
        let a32 = rt::asarray((vec![2.0_f32, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let r32: PinvResult<Tensor<f32, DeviceFaer, IxD>> = rt::linalg::pinv(&a32);
        println!("f32 pinv:\n{}", r32.pinv);
        assert_eq!(format!("{}", r32.pinv), "[[ 0.5 0]\n [ 0 0.25]]");
        println!("f32 rank: {}", r32.rank);
        assert_eq!(format!("{}", r32.rank), "2");
        let rank: usize = r32.rank;
        assert_eq!(rank, 2);
        assert_pinv_identities!(&a32, &r32.pinv, 1e-5);

        // f32 cutoff: `diag(2, 1, 1e-4)` with `rtol = 1e-3` drops the last value
        let a32_g = rt::asarray((vec![2.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-4], [3, 3].c(), &device));
        let r32_1e3 = rt::linalg::pinv((&a32_g, 1e-3));
        println!("f32 rtol 1e-3 pinv:\n{}", r32_1e3.pinv);
        assert_eq!(format!("{}", r32_1e3.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 0]]");
        println!("f32 rtol 1e-3 rank: {}", r32_1e3.rank);
        assert_eq!(format!("{}", r32_1e3.rank), "2");

        // c64 `diag(2, 4i)`: `A^+ = diag(1/2, -i/4)`
        let a_c = rt::asarray((
            vec![
                num::Complex::new(2.0_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 4.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let rc: PinvResult<Tensor<num::Complex<f64>, DeviceFaer, IxD>> = rt::linalg::pinv(&a_c);
        println!("c64 pinv:\n{}", rc.pinv);
        assert_eq!(format!("{}", rc.pinv), "[[ 0.5+0i 0+0i]\n [ 0+0i 0-0.25i]]");
        println!("c64 rank: {}", rc.rank);
        assert_eq!(format!("{}", rc.rank), "2");
        let expected_c = rt::asarray((
            vec![
                num::Complex::new(0.5_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, -0.25),
            ],
            [2, 2].c(),
            &device,
        ));
        assert_allclose!(rc.pinv, expected_c, 1e-12);
        assert_pinv_identities!(&a_c, &rc.pinv, 1e-12);
    }

    #[test]
    fn doc_pinv_dtypes_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        let a32 = rt::asarray((vec![2.0_f32, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let r32: PinvResult<Tensor<f32, DeviceOpenBLAS, IxD>> = rt::linalg::pinv((&a32, 0.0_f32, 0.0_f32));
        println!("f32 pinv:\n{}", r32.pinv);
        assert_eq!(format!("{}", r32.pinv), "[[ 0.5 0]\n [ 0 0.25]]");
        println!("f32 rank: {}", r32.rank);
        assert_eq!(format!("{}", r32.rank), "2");
        let rank: usize = r32.rank;
        assert_eq!(rank, 2);
        assert_pinv_identities!(&a32, &r32.pinv, 1e-5);

        let a32_g = rt::asarray((vec![2.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-4], [3, 3].c(), &device));
        let r32_1e3 = rt::linalg::pinv((&a32_g, 0.0_f32, 1e-3_f32));
        println!("f32 (a, 0, 1e-3) pinv:\n{}", r32_1e3.pinv);
        assert_eq!(format!("{}", r32_1e3.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 0]]");
        println!("f32 (a, 0, 1e-3) rank: {}", r32_1e3.rank);
        assert_eq!(format!("{}", r32_1e3.rank), "2");

        let a_c = rt::asarray((
            vec![
                num::Complex::new(2.0_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 4.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let rc: PinvResult<Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD>> = rt::linalg::pinv(&a_c);
        println!("c64 pinv:\n{}", rc.pinv);
        // the BLAS device prints negative-zero imaginary parts as `+-0i`, unlike faer
        assert_eq!(format!("{}", rc.pinv), "[[ 0.5+-0i 0+-0i]\n [ 0+-0i 0-0.25i]]");
        println!("c64 rank: {}", rc.rank);
        assert_eq!(format!("{}", rc.rank), "2");
        let expected_c = rt::asarray((
            vec![
                num::Complex::new(0.5_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, -0.25),
            ],
            [2, 2].c(),
            &device,
        ));
        assert_allclose!(rc.pinv, expected_c, 1e-12);
        assert_pinv_identities!(&a_c, &rc.pinv, 1e-12);
    }

    #[test]
    fn doc_pinv_zero_size_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);

        // zero-size matrix axes: pinv is `(N, M)` with rank 0
        let a_0x5: Tensor<f64, DeviceFaer, Ix2> = rt::zeros_f(([0usize, 5], &device)).unwrap().into_dim::<Ix2>();
        let r_0x5 = rt::linalg::pinv(&a_0x5);
        println!("0x5 pinv:\n{}", r_0x5.pinv);
        assert_eq!(format!("{}", r_0x5.pinv), "[]");
        println!("0x5 shapes: pinv={:?} rank={}", r_0x5.pinv.shape(), r_0x5.rank);
        assert_eq!(format!("{:?}", r_0x5.pinv.shape()), "[5, 0]");
        assert_eq!(format!("{}", r_0x5.rank), "0");

        let a_3x0: Tensor<f64, DeviceFaer, Ix2> = rt::zeros_f(([3usize, 0], &device)).unwrap().into_dim::<Ix2>();
        let r_3x0 = rt::linalg::pinv(&a_3x0);
        println!("3x0 pinv:\n{}", r_3x0.pinv);
        assert_eq!(format!("{}", r_3x0.pinv), "[]");
        println!("3x0 shapes: pinv={:?} rank={}", r_3x0.pinv.shape(), r_3x0.rank);
        assert_eq!(format!("{:?}", r_3x0.pinv.shape()), "[0, 3]");
        assert_eq!(format!("{}", r_3x0.rank), "0");

        // batch `[2]` with a zero second matrix axis: `(N, M) = (0, 3)` per matrix
        let a_b: Tensor<f64, DeviceFaer, Ix3> = rt::zeros_f(([2usize, 3, 0], &device)).unwrap().into_dim::<Ix3>();
        let r_b = rt::linalg::pinv(&a_b);
        println!("(2, 3, 0) pinv shape: {:?}", r_b.pinv.shape());
        assert_eq!(format!("{:?}", r_b.pinv.shape()), "[2, 0, 3]");
        println!("(2, 3, 0) rank: {}", r_b.rank);
        assert_eq!(format!("{}", r_b.rank), "0");

        // empty batch stays empty; an empty per-matrix array tolerance is accepted
        let a_eb: Tensor<f64, DeviceFaer, Ix3> = rt::zeros_f(([0usize, 2, 2], &device)).unwrap().into_dim::<Ix3>();
        let r_eb = rt::linalg::pinv(&a_eb);
        println!("empty batch pinv:\n{}", r_eb.pinv);
        assert_eq!(format!("{}", r_eb.pinv), "[]");
        println!("empty batch shapes: pinv={:?} rank={}", r_eb.pinv.shape(), r_eb.rank);
        assert_eq!(format!("{:?}", r_eb.pinv.shape()), "[0, 2, 2]");
        assert_eq!(format!("{}", r_eb.rank), "0");
        let rtol_empty = rt::asarray((Vec::<f64>::new(), [0usize].c(), &device));
        let r_eb2 = rt::linalg::pinv((&a_eb, rtol_empty));
        println!("empty batch + empty rtol: pinv shape={:?} rank={}", r_eb2.pinv.shape(), r_eb2.rank);
        assert_eq!(format!("{:?}", r_eb2.pinv.shape()), "[0, 2, 2]");
        assert_eq!(format!("{}", r_eb2.rank), "0");
    }

    #[test]
    fn doc_pinv_zero_size_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        let a_0x5: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros_f(([0usize, 5], &device)).unwrap().into_dim::<Ix2>();
        let r_0x5 = rt::linalg::pinv(&a_0x5);
        println!("0x5 pinv:\n{}", r_0x5.pinv);
        assert_eq!(format!("{}", r_0x5.pinv), "[]");
        println!("0x5 shapes: pinv={:?} rank={}", r_0x5.pinv.shape(), r_0x5.rank);
        assert_eq!(format!("{:?}", r_0x5.pinv.shape()), "[5, 0]");
        assert_eq!(format!("{}", r_0x5.rank), "0");

        let a_3x0: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros_f(([3usize, 0], &device)).unwrap().into_dim::<Ix2>();
        let r_3x0 = rt::linalg::pinv(&a_3x0);
        println!("3x0 pinv:\n{}", r_3x0.pinv);
        assert_eq!(format!("{}", r_3x0.pinv), "[]");
        println!("3x0 shapes: pinv={:?} rank={}", r_3x0.pinv.shape(), r_3x0.rank);
        assert_eq!(format!("{:?}", r_3x0.pinv.shape()), "[0, 3]");
        assert_eq!(format!("{}", r_3x0.rank), "0");

        let a_b: Tensor<f64, DeviceOpenBLAS, Ix3> = rt::zeros_f(([2usize, 3, 0], &device)).unwrap().into_dim::<Ix3>();
        let r_b = rt::linalg::pinv(&a_b);
        println!("(2, 3, 0) pinv shape: {:?}", r_b.pinv.shape());
        assert_eq!(format!("{:?}", r_b.pinv.shape()), "[2, 0, 3]");
        println!("(2, 3, 0) rank: {}", r_b.rank);
        assert_eq!(format!("{}", r_b.rank), "0");

        let a_eb: Tensor<f64, DeviceOpenBLAS, Ix3> = rt::zeros_f(([0usize, 2, 2], &device)).unwrap().into_dim::<Ix3>();
        let r_eb = rt::linalg::pinv(&a_eb);
        println!("empty batch pinv:\n{}", r_eb.pinv);
        assert_eq!(format!("{}", r_eb.pinv), "[]");
        println!("empty batch shapes: pinv={:?} rank={}", r_eb.pinv.shape(), r_eb.rank);
        assert_eq!(format!("{:?}", r_eb.pinv.shape()), "[0, 2, 2]");
        assert_eq!(format!("{}", r_eb.rank), "0");
    }

    #[test]
    fn doc_pinv_refusals_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let mut other = DeviceFaer::default();
        other.set_default_order(ColMajor);

        // fewer than two dimensions
        let v = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::pinv_f(&v).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("expected at least 2 dimensions"), "{err}");

        // an array tolerance on another device is refused, even for an empty input
        let a = rt::asarray((STACK.to_vec(), [3, 2, 2].c(), &device));
        let bad = rt::from_scalar(1e-7_f64, &other);
        let err = rt::linalg::pinv_f((&a, bad.clone())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "{err}");
        assert!(format!("{err}").contains("pinv: rtol is on a different device"), "{err}");
        let empty: Tensor<f64, DeviceFaer, Ix3> = rt::zeros_f(([0usize, 2, 2], &device)).unwrap().into_dim::<Ix3>();
        let err = rt::linalg::pinv_f((&empty, bad)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "{err}");

        // a per-matrix tolerance that does not broadcast to the batch
        let bad_shape = rt::asarray((vec![1e-7_f64, 1e-7], [2].c(), &device));
        let err = rt::linalg::pinv_f((&a, bad_shape)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("Broadcasting failed"), "{err}");

        // a single matrix accepts only a 0-d array tolerance; a shape `[1]` array
        // fails in the generic `broadcast_to` step
        let single = rt::asarray((GRADED.to_vec(), [3, 3].c(), &device));
        let bad_single = rt::asarray((vec![1e-7_f64], [1].c(), &device));
        let err = rt::linalg::pinv_f((&single, bad_single.clone())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("Cannot broadcast to a shape with fewer dimensions"), "{err}");

        // the infallible spelling unwraps the error and panics; `_f` is the
        // error-reporting form
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = rt::linalg::pinv((&single, bad_single));
        }))
        .is_err();
        std::panic::set_hook(prev_hook);
        println!("infallible pinv panicked on bad rtol: {panicked}");
        assert_eq!(format!("{panicked}"), "true");
    }

    #[test]
    fn doc_pinv_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // fewer than two dimensions
        let v = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::pinv_f(&v).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(format!("{err}").contains("expected at least 2 dimensions"), "{err}");

        // NaN and +inf tolerances are not rejected: the cutoff `atol + rtol * s_max`
        // becomes NaN/inf, and the strict `>` comparison then keeps no singular value
        let a = rt::asarray((GRADED.to_vec(), [3, 3].c(), &device));
        let r_nan = rt::linalg::pinv((&a, 0.0_f64, f64::NAN));
        println!("rtol NaN pinv:\n{}", r_nan.pinv);
        assert_eq!(format!("{}", r_nan.pinv), "[[ 0 0 0]\n [ 0 0 0]\n [ 0 0 0]]");
        println!("rtol NaN rank: {}", r_nan.rank);
        assert_eq!(format!("{}", r_nan.rank), "0");
        let r_inf = rt::linalg::pinv((&a, 0.0_f64, f64::INFINITY));
        println!("rtol inf pinv:\n{}", r_inf.pinv);
        assert_eq!(format!("{}", r_inf.pinv), "[[ 0 0 0]\n [ 0 0 0]\n [ 0 0 0]]");
        println!("rtol inf rank: {}", r_inf.rank);
        assert_eq!(format!("{}", r_inf.rank), "0");
        let r_atol_inf = rt::linalg::pinv((&a, f64::INFINITY, 0.0_f64));
        println!("atol inf rank: {}", r_atol_inf.rank);
        assert_eq!(format!("{}", r_atol_inf.rank), "0");

        // the infallible spelling unwraps the error and panics; `_f` is the
        // error-reporting form
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = rt::linalg::pinv(&v);
        }))
        .is_err();
        std::panic::set_hook(prev_hook);
        println!("infallible pinv panicked on 1-D input: {panicked}");
        assert_eq!(format!("{panicked}"), "true");
    }

    #[test]
    fn doc_pinv_docstring_lines_faer() {
        // the composed lines displayed in `src/docs/pinv.md`
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        let a_row = rt::asarray((STACK.to_vec(), [3, 2, 2].c(), &row));
        let r_row = rt::linalg::pinv(&a_row);
        let l1 = format!("row-major pinv shape: {:?}", r_row.pinv.shape());
        println!("{l1}");
        assert_eq!(l1, "row-major pinv shape: [3, 2, 2]");
        let l2 = format!("row-major pinv[0]:\n{}", r_row.pinv.i((0, .., ..)));
        println!("{l2}");
        assert_eq!(l2, "row-major pinv[0]:\n[[ 0.5 0]\n [ 0 1]]");
        let a_col = rt::asarray((STACK.to_vec(), [2, 2, 3].f(), &col));
        let r_col = rt::linalg::pinv(&a_col);
        let l3 = format!("column-major pinv shape: {:?}", r_col.pinv.shape());
        println!("{l3}");
        assert_eq!(l3, "column-major pinv shape: [2, 2, 3]");
        let l4 = format!("column-major pinv[0]:\n{}", r_col.pinv.i((.., .., 0)));
        println!("{l4}");
        assert_eq!(l4, "column-major pinv[0]:\n[[ 0.5 0]\n [ 0 1]]");

        // the composed lines of the tall and cutoff examples
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TALL.to_vec(), [3, 2].c(), &device));
        let result = rt::linalg::pinv(&a);
        let l5 = format!("pinv shape: {:?}", result.pinv.shape());
        println!("{l5}");
        assert_eq!(l5, "pinv shape: [2, 3]");

        let mut device2 = DeviceOpenBLAS::default();
        device2.set_default_order(RowMajor);
        let a2 = rt::asarray((GRADED.to_vec(), [3, 3].c(), &device2));
        let r_default = rt::linalg::pinv(&a2);
        let l6 = format!("default rank: {}", r_default.rank);
        println!("{l6}");
        assert_eq!(l6, "default rank: 3");
        let r_1e3 = rt::linalg::pinv((&a2, 0.0_f64, 1e-3_f64));
        let l7 = format!("(a, 0, 1e-3) rank: {}", r_1e3.rank);
        println!("{l7}");
        assert_eq!(l7, "(a, 0, 1e-3) rank: 2");
    }
}
