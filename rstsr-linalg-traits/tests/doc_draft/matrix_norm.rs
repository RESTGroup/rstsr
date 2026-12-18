//! `doc_draft` twins for the `matrix_norm` anchor docstring (`src/docs/matrix_norm.md`).
//!
//! Every displayed output of the docstring originates here: the tests print the
//! value and assert the exact `Display`/`Debug` string, so a pasted docstring
//! line cannot drift from a real run.
//!
//! The crate dev-dependencies enable the `faer` and `openblas` features of
//! `rstsr`, so both backends are exercised by the same binary:
//! `cargo test -p rstsr-linalg-traits --test doc_draft --release --features faer --
//! --test-threads=1 --nocapture`.

use num::Complex;
use rstsr::prelude::linalg::{MatrixNormArgs, NormOrd};
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `allclose` within `1e-12`.
macro_rules! assert_close {
    ($a:expr, $b:expr) => {{
        let a = &$a;
        let b = &$b;
        assert_eq!(a.shape().as_slice(), b.shape().as_slice(), "shape mismatch");
        assert!(rt::allclose(a, b, Some(1e-12)), "not close:\n{a}\nvs\n{b}");
    }};
}

/// Assert an exact `Display` string and an exact `Debug` shape string; prints
/// both so the captured output is the source for the docstring lines.
macro_rules! check {
    ($expr:expr, $text:expr, $shape:expr) => {{
        let n = $expr;
        println!("{n}");
        assert_eq!(format!("{n}"), $text, "display: {}", stringify!($expr));
        assert_eq!(format!("{:?}", n.shape()), $shape, "shape: {}", stringify!($expr));
    }};
}

mod doc_matrix_norm {
    use super::*;

    #[test]
    fn doc_matrix_norm_orders_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // diag(3, 4): singular values 4 and 3, so every order is an exact integer
        let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let before = a.clone();

        // bare form: default order (Frobenius), scalar result
        let default = rt::linalg::matrix_norm(&a);
        println!("default matrix_norm:\n{default}");
        assert_eq!(format!("{default}"), "5");
        println!("default matrix_norm shape: {:?}", default.shape());
        assert_eq!(format!("{:?}", default.shape()), "[]");
        assert!((default.to_scalar() - 5.0).abs() < 1e-12);

        // Frobenius via a view; the view is not consumed
        let fro = rt::linalg::matrix_norm((a.view(), "fro"));
        println!("Frobenius norm:\n{fro}");
        assert_eq!(format!("{fro}"), "5");
        assert_eq!(format!("{:?}", fro.shape()), "[]");

        // nuclear norm: sum of the singular values; SVD-backed yet exact here
        let nuc = rt::linalg::matrix_norm((a.view(), "nuc"));
        println!("nuclear norm:\n{nuc}");
        assert_eq!(format!("{nuc}"), "7");
        assert_eq!(format!("{:?}", nuc.shape()), "[]");

        // numeric ±1 / ±2 orders
        let n1 = rt::linalg::matrix_norm((a.view(), 1));
        println!("1-norm:\n{n1}");
        assert_eq!(format!("{n1}"), "4");
        let n1_neg = rt::linalg::matrix_norm((a.view(), -1));
        println!("-1-norm:\n{n1_neg}");
        assert_eq!(format!("{n1_neg}"), "3");
        let n2 = rt::linalg::matrix_norm((a.view(), 2));
        println!("2-norm:\n{n2}");
        assert_eq!(format!("{n2}"), "4");
        let n2_neg = rt::linalg::matrix_norm((a.view(), -2));
        println!("-2-norm:\n{n2_neg}");
        assert_eq!(format!("{n2_neg}"), "3");

        // ±inf orders
        let ninf = rt::linalg::matrix_norm((a.view(), f64::INFINITY));
        println!("inf-norm:\n{ninf}");
        assert_eq!(format!("{ninf}"), "4");
        let ninf_neg = rt::linalg::matrix_norm((a.view(), f64::NEG_INFINITY));
        println!("-inf-norm:\n{ninf_neg}");
        assert_eq!(format!("{ninf_neg}"), "3");

        // an owned input is consumed and still produces a fresh scalar result
        let owned = rt::linalg::matrix_norm((a.to_owned(), "nuc"));
        println!("owned nuclear norm:\n{owned}");
        assert_eq!(format!("{owned}"), "7");
        assert_eq!(format!("{:?}", owned.shape()), "[]");

        // the read-only and view forms never modify the input
        assert_close!(a, before);
    }

    #[test]
    fn doc_matrix_norm_spellings_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        // --- no argument / default arguments: default order is `'fro'` ---
        println!("-- default arguments --");
        check!(rt::linalg::matrix_norm(&a), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), ())), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), None)), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), MatrixNormArgs::default())), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::None)), "5", "[]");

        // --- every `NormOrd` variant ---
        println!("-- NormOrd variants --");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::Fro)), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::Nuc)), "7", "[]");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::P(1.0))), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::P(-1.0))), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::P(2.0))), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::P(-2.0))), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::Inf)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), NormOrd::NegInf)), "3", "[]");

        // --- string, integer and float order arguments ---
        println!("-- order argument types --");
        check!(rt::linalg::matrix_norm((a.view(), "fro")), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), "nuc")), "7", "[]");
        check!(rt::linalg::matrix_norm((a.view(), 1)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), -1)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), 2)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), -2)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), 1.0_f64)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), -1.0_f64)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), 2.0_f64)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), -2.0_f64)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), f64::INFINITY)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), f64::NEG_INFINITY)), "3", "[]");

        // --- keepdims: a bare bool, an `(ord, keepdims)` pair, and a struct ---
        println!("-- keepdims --");
        check!(rt::linalg::matrix_norm((a.view(), true)), "[[ 5]]", "[1, 1]");
        check!(rt::linalg::matrix_norm((a.view(), ("fro", true))), "[[ 5]]", "[1, 1]");
        check!(rt::linalg::matrix_norm((a.view(), ("nuc", true))), "[[ 7]]", "[1, 1]");
        check!(rt::linalg::matrix_norm((a.view(), (1, true))), "[[ 4]]", "[1, 1]");
        check!(rt::linalg::matrix_norm((a.view(), (NormOrd::P(-1.0), true))), "[[ 3]]", "[1, 1]");
        check!(rt::linalg::matrix_norm((a.view(), (f64::NEG_INFINITY, true))), "[[ 3]]", "[1, 1]");
        check!(rt::linalg::matrix_norm((a.view(), (NormOrd::Nuc, false))), "7", "[]");
        check!(
            rt::linalg::matrix_norm((a.view(), MatrixNormArgs { ord: NormOrd::P(1.0), keepdims: true })),
            "[[ 4]]",
            "[1, 1]"
        );
        check!(rt::linalg::matrix_norm((a.view(), MatrixNormArgs { ord: NormOrd::Nuc, keepdims: false })), "7", "[]");

        // --- `FromStr` arguments for `MatrixNormArgs` and `NormOrd` ---
        println!("-- FromStr --");
        check!(rt::linalg::matrix_norm((a.view(), "fro".parse::<MatrixNormArgs>().unwrap())), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), "nuc".parse::<MatrixNormArgs>().unwrap())), "7", "[]");
        check!(rt::linalg::matrix_norm((a.view(), "nuc".parse::<NormOrd>().unwrap())), "7", "[]");
    }

    #[test]
    fn doc_matrix_norm_stacked_orders_faer() {
        // two diagonal matrices: diag(3, 4) and diag(6, 8), norms 5/10 and 7/14
        let data = vec![3.0_f64, 0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 8.0];

        // --- RowMajor: the matrix axes are the trailing two, batch is leading ---
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row));
        println!("-- RowMajor stack --");
        check!(rt::linalg::matrix_norm((a_row.view(), "fro")), "[ 5 10]", "[2]");
        check!(rt::linalg::matrix_norm((a_row.view(), "nuc")), "[ 7 14]", "[2]");
        check!(rt::linalg::matrix_norm((a_row.view(), 1)), "[ 4 8]", "[2]");
        check!(rt::linalg::matrix_norm((a_row.view(), -1)), "[ 3 6]", "[2]");
        check!(rt::linalg::matrix_norm((a_row.view(), f64::INFINITY)), "[ 4 8]", "[2]");
        check!(rt::linalg::matrix_norm((a_row.view(), f64::NEG_INFINITY)), "[ 3 6]", "[2]");
        check!(rt::linalg::matrix_norm((a_row.view(), ("fro", true))), "[[[ 5]]\n\n [[ 10]]]", "[2, 1, 1]");
        check!(rt::linalg::matrix_norm((a_row.view(), ("nuc", true))), "[[[ 7]]\n\n [[ 14]]]", "[2, 1, 1]");

        // --- ColMajor: the matrix axes are the leading two, batch is trailing ---
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        // `[2, 2, 2]` without a flag fills in the device's column-major order,
        // so the same eight numbers describe diag(3, 4) and diag(6, 8) as the two slices
        let a_col = rt::asarray((data.clone(), [2, 2, 2], &col));
        println!("-- ColMajor stack --");
        check!(rt::linalg::matrix_norm((a_col.view(), "fro")), "[ 5 10]", "[2]");
        check!(rt::linalg::matrix_norm((a_col.view(), "nuc")), "[ 7 14]", "[2]");
        check!(rt::linalg::matrix_norm((a_col.view(), 1)), "[ 4 8]", "[2]");
        check!(rt::linalg::matrix_norm((a_col.view(), f64::INFINITY)), "[ 4 8]", "[2]");
        // under ColMajor the re-inserted matrix singleton axes are leading
        check!(rt::linalg::matrix_norm((a_col.view(), ("fro", true))), "[[[ 5 10]]]", "[1, 1, 2]");
        check!(rt::linalg::matrix_norm((a_col.view(), ("nuc", true))), "[[[ 7 14]]]", "[1, 1, 2]");

        // --- rectangular 2x3 matrix: only the 1/inf orders are exact integers ---
        println!("-- rectangular --");
        let rect_row = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &row));
        check!(rt::linalg::matrix_norm((rect_row.view(), 1)), "9", "[]");
        check!(rt::linalg::matrix_norm((rect_row.view(), -1)), "5", "[]");
        check!(rt::linalg::matrix_norm((rect_row.view(), f64::INFINITY)), "15", "[]");
        check!(rt::linalg::matrix_norm((rect_row.view(), f64::NEG_INFINITY)), "6", "[]");
        // Frobenius is sqrt(1 + 4 + 9 + 16 + 25 + 36) = sqrt(91), not a clean display
        let fro_rect = rt::linalg::matrix_norm((rect_row.view(), "fro"));
        assert!((fro_rect.to_scalar() - 91.0_f64.sqrt()).abs() < 1e-12);

        // the same logical matrix in F-order on a row-major device, and in the
        // native order of a column-major device: layout does not change the norm
        let rect_off = rt::asarray((vec![1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0], [2, 3].f(), &row));
        check!(rt::linalg::matrix_norm((rect_off.view(), 1)), "9", "[]");
        check!(rt::linalg::matrix_norm((rect_off.view(), f64::INFINITY)), "15", "[]");
        let rect_col = rt::asarray((vec![1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0], [2, 3], &col));
        check!(rt::linalg::matrix_norm((rect_col.view(), 1)), "9", "[]");
        check!(rt::linalg::matrix_norm((rect_col.view(), -1)), "5", "[]");
        check!(rt::linalg::matrix_norm((rect_col.view(), f64::INFINITY)), "15", "[]");
        check!(rt::linalg::matrix_norm((rect_col.view(), f64::NEG_INFINITY)), "6", "[]");
    }

    #[test]
    fn doc_matrix_norm_ownership_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // deliberately non-symmetric: 1/-1/inf/-inf are 6/4/7/3, distinct integers
        let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let before = a.clone();

        // read-only reference, view, owned tensor and a mutable view passed
        // read-only all produce the same result and never touch the input
        println!("-- ownership forms --");
        check!(rt::linalg::matrix_norm((&a, 1)), "6", "[]");
        check!(rt::linalg::matrix_norm((a.view(), 1)), "6", "[]");
        check!(rt::linalg::matrix_norm((a.to_owned(), 1)), "6", "[]");
        let mut a_mut = a.clone();
        {
            let a_view_mut = a_mut.view_mut();
            check!(rt::linalg::matrix_norm((&a_view_mut, 1)), "6", "[]");
        }
        check!(rt::linalg::matrix_norm((&a_mut, 1)), "6", "[]");
        check!(rt::linalg::matrix_norm((a.view(), f64::INFINITY)), "7", "[]");
        check!(rt::linalg::matrix_norm((a.view(), f64::NEG_INFINITY)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), -1)), "4", "[]");
        assert_close!(a, before);
        assert_close!(a_mut, before);

        // a norm returns a fresh tensor; it does not reuse the input buffer
        let n = rt::linalg::matrix_norm((&a, 1));
        assert!(n.as_ptr() != a.as_ptr());
        println!("fresh output buffer:\n{n}");

        // a transposed (non-contiguous) view is read as its logical transpose
        println!("-- transposed view --");
        check!(rt::linalg::matrix_norm((a.t(), 1)), "7", "[]");
        check!(rt::linalg::matrix_norm((a.t(), f64::INFINITY)), "6", "[]");
        check!(rt::linalg::matrix_norm((a.t(), -1)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.t(), f64::NEG_INFINITY)), "4", "[]");
        assert_close!(a, before);

        // a strided view of [[1, 2, 3], [4, 5, 6]] selects the even columns
        let wide =
            rt::asarray((vec![1.0_f64, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0, 0.0], [2, 6].c(), &device));
        let sv = wide.i((.., slice!(None, None, 2)));
        println!("strided view:\n{sv}");
        check!(rt::linalg::matrix_norm((sv.view(), 1)), "9", "[]");
        check!(rt::linalg::matrix_norm((sv.view(), f64::INFINITY)), "15", "[]");
    }

    #[test]
    fn doc_matrix_norm_complex_and_f32_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);

        // diag(3 + 4i, 12): the entrywise moduli are diag(5, 12), so the
        // real-valued norms are integers 13/17/12/5
        let ac = rt::asarray((
            vec![Complex::new(3.0_f64, 4.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(12.0, 0.0)],
            [2, 2].c(),
            &device,
        ));
        println!("-- complex input, real output --");
        let fre: f64 = rt::linalg::matrix_norm((ac.view(), "fro")).to_scalar();
        assert_eq!(fre, 13.0);
        check!(rt::linalg::matrix_norm((ac.view(), "fro")), "13", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), "nuc")), "17", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), 1)), "12", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), -1)), "5", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), 2)), "12", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), -2)), "5", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), f64::INFINITY)), "12", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), f64::NEG_INFINITY)), "5", "[]");

        // f32 input: the real scalar is f32 and the default order still prints "5"
        let a32 = rt::asarray((vec![3.0_f32, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let n32: f32 = rt::linalg::matrix_norm((a32.view(), "fro")).to_scalar();
        assert_eq!(n32, 5.0_f32);
        println!("-- f32 input --");
        check!(rt::linalg::matrix_norm((a32.view(), "fro")), "5", "[]");
    }

    #[test]
    fn doc_matrix_norm_openblas() {
        // OpenBLAS: row-major default, same values as the faer device
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &row));
        let before = a.clone();

        println!("-- OpenBLAS RowMajor, diag(3, 4) --");
        check!(rt::linalg::matrix_norm(&a), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), "fro")), "5", "[]");
        check!(rt::linalg::matrix_norm((a.view(), "nuc")), "7", "[]");
        check!(rt::linalg::matrix_norm((a.view(), 1)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), -1)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), 2)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), -2)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), f64::INFINITY)), "4", "[]");
        check!(rt::linalg::matrix_norm((a.view(), f64::NEG_INFINITY)), "3", "[]");
        check!(rt::linalg::matrix_norm((a.view(), ("nuc", true))), "[[ 7]]", "[1, 1]");

        // ownership: read-only, owned, fresh output, untouched input
        let owned = rt::linalg::matrix_norm((a.to_owned(), "fro"));
        check!(owned, "5", "[]");
        let fresh = rt::linalg::matrix_norm((&a, 1));
        assert!(fresh.as_ptr() != a.as_ptr());
        assert_close!(a, before);

        // stacked RowMajor and ColMajor
        let data = vec![3.0_f64, 0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 8.0];
        let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row));
        println!("-- OpenBLAS RowMajor stack --");
        check!(rt::linalg::matrix_norm((a_row.view(), "fro")), "[ 5 10]", "[2]");
        check!(rt::linalg::matrix_norm((a_row.view(), "nuc")), "[ 7 14]", "[2]");
        check!(rt::linalg::matrix_norm((a_row.view(), ("fro", true))), "[[[ 5]]\n\n [[ 10]]]", "[2, 1, 1]");

        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_col = rt::asarray((data, [2, 2, 2], &col));
        println!("-- OpenBLAS ColMajor stack --");
        check!(rt::linalg::matrix_norm((a_col.view(), "fro")), "[ 5 10]", "[2]");
        check!(rt::linalg::matrix_norm((a_col.view(), "nuc")), "[ 7 14]", "[2]");
        check!(rt::linalg::matrix_norm((a_col.view(), ("fro", true))), "[[[ 5 10]]]", "[1, 1, 2]");

        // rectangular and complex on OpenBLAS
        let rect = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &row));
        check!(rt::linalg::matrix_norm((rect.view(), 1)), "9", "[]");
        check!(rt::linalg::matrix_norm((rect.view(), -1)), "5", "[]");
        check!(rt::linalg::matrix_norm((rect.view(), f64::INFINITY)), "15", "[]");
        check!(rt::linalg::matrix_norm((rect.view(), f64::NEG_INFINITY)), "6", "[]");
        check!(rt::linalg::matrix_norm((a.t(), 1)), "4", "[]");

        let ac = rt::asarray((
            vec![Complex::new(3.0_f64, 4.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(12.0, 0.0)],
            [2, 2].c(),
            &row,
        ));
        println!("-- OpenBLAS complex --");
        check!(rt::linalg::matrix_norm((ac.view(), "fro")), "13", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), "nuc")), "17", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), 1)), "12", "[]");
        check!(rt::linalg::matrix_norm((ac.view(), -1)), "5", "[]");
    }

    #[test]
    fn doc_matrix_norm_refusals_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        // rank < 2: the matrix axes are missing
        let one_d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::matrix_norm_f(one_d.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("expected at least 2 dimensions"), "{msg}"),
            _ => unreachable!(),
        }
        let zero_d = rt::from_scalar(-3.0_f64, &device);
        let err = rt::linalg::matrix_norm_f(zero_d.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("expected at least 2 dimensions"), "{msg}"),
            _ => unreachable!(),
        }

        // a matrix has a norm only for `fro`, `nuc`, ±1, ±2, ±inf
        for ord in [0isize, 3, -3] {
            let err = rt::linalg::matrix_norm_f((a.view(), ord)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
            match &err.inner {
                RSTSRError::InvalidValue(msg) => assert!(msg.contains("matrix_norm: invalid norm order"), "{msg}"),
                _ => unreachable!(),
            }
        }
        let err = rt::linalg::matrix_norm_f((a.view(), 0.5_f64)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let err = rt::linalg::matrix_norm_f((a.view(), NormOrd::P(0.0))).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidValue(msg) => assert!(msg.contains("invalid norm order 0 for a matrix"), "{msg}"),
            _ => unreachable!(),
        }

        // unknown order strings are rejected by the argument conversion
        for s in ["nofro", "inf", "Fro", "FRO"] {
            let err = rt::linalg::matrix_norm_f((a.view(), s)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
            match &err.inner {
                RSTSRError::InvalidValue(msg) => assert!(msg.contains("invalid norm order"), "{msg}"),
                _ => unreachable!(),
            }
        }
        let parsed = "nofro".parse::<MatrixNormArgs>();
        assert!(parsed.is_err(), "unknown norm order string must not parse");

        // empty inputs yield 0 under every valid order, but an invalid order is
        // still rejected (order resolution precedes the empty short-circuit)
        let empty = rt::asarray((Vec::<f64>::new(), [0, 3].c(), &device));
        for (label, n) in [
            ("default", rt::linalg::matrix_norm(&empty)),
            ("fro", rt::linalg::matrix_norm((empty.view(), "fro"))),
            ("nuc", rt::linalg::matrix_norm((empty.view(), "nuc"))),
            ("1", rt::linalg::matrix_norm((empty.view(), 1))),
            ("-1", rt::linalg::matrix_norm((empty.view(), -1))),
            ("2", rt::linalg::matrix_norm((empty.view(), 2))),
            ("-2", rt::linalg::matrix_norm((empty.view(), -2))),
            ("inf", rt::linalg::matrix_norm((empty.view(), f64::INFINITY))),
            ("-inf", rt::linalg::matrix_norm((empty.view(), f64::NEG_INFINITY))),
        ] {
            println!("empty {label}: {n}");
            assert_eq!(format!("{n}"), "0", "empty {label}");
            assert_eq!(format!("{:?}", n.shape()), "[]", "empty {label} shape");
        }
        let err = rt::linalg::matrix_norm_f((empty.view(), 0isize)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // a zero-size batch keeps its batch shape and propagates keepdims
        let empty_batch = rt::asarray((Vec::<f64>::new(), [0, 2, 2].c(), &device));
        check!(rt::linalg::matrix_norm((empty_batch.view(), "fro")), "[]", "[0]");
        check!(rt::linalg::matrix_norm((empty_batch.view(), ("fro", true))), "[]", "[0, 1, 1]");
    }

    #[test]
    fn doc_matrix_norm_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        let one_d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::matrix_norm_f(one_d.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        for ord in [0isize, 3, -3] {
            let err = rt::linalg::matrix_norm_f((a.view(), ord)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        }
        for s in ["nofro", "inf"] {
            let err = rt::linalg::matrix_norm_f((a.view(), s)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        }

        // empty inputs are 0, invalid order still errors
        let empty = rt::asarray((Vec::<f64>::new(), [0, 3].c(), &device));
        for (label, n) in [
            ("fro", rt::linalg::matrix_norm((empty.view(), "fro"))),
            ("nuc", rt::linalg::matrix_norm((empty.view(), "nuc"))),
            ("-1", rt::linalg::matrix_norm((empty.view(), -1))),
            ("-2", rt::linalg::matrix_norm((empty.view(), -2))),
            ("-inf", rt::linalg::matrix_norm((empty.view(), f64::NEG_INFINITY))),
        ] {
            println!("empty {label}: {n}");
            assert_eq!(format!("{n}"), "0", "empty {label}");
        }
        let err = rt::linalg::matrix_norm_f((empty.view(), 0isize)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let empty_batch = rt::asarray((Vec::<f64>::new(), [0, 2, 2].c(), &device));
        check!(rt::linalg::matrix_norm((empty_batch.view(), "fro")), "[]", "[0]");
        check!(rt::linalg::matrix_norm((empty_batch.view(), ("fro", true))), "[]", "[0, 1, 1]");
    }
}
