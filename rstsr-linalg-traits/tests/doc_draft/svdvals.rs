//! `doc_draft` twins for the [`svdvals`](rstsr_linalg_traits::traits_def::svdvals)
//! anchor docstring (`src/docs/svdvals.md`), the `svdvals_f`/`SVDvalsAPI`
//! docstrings, and the `svdvals` usage of the [`SVDArgs`] builder and the built
//! [`SVDArgs_`] record.
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string. `svdvals` returns a
//! plain tensor of the real counterpart of the input dtype (no request for
//! `U`/`Vt`); the singular-value axis is the last axis under `RowMajor` and the
//! first axis under `ColMajor` (the matrix axes keep the same rule).
//!
//! `DeviceFaer` and `DeviceOpenBLAS` both implement the bare forms; only CPU
//! BLAS devices implement the builder form. The builder default
//! (`full_matrices = Some(true)`) is refused by `svdvals`: it must be set to
//! `None`, as the tests show.

use num::Complex;
use rstsr::prelude::linalg::SVDArgs;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::{Error, RSTSRError};

/// Shape-checked `rt::allclose` (it checks shapes first because it broadcasts).
macro_rules! assert_allclose {
    ($a:expr, $b:expr, $tol:expr) => {{
        let a = $a;
        let b = $b;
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

/// The `RSTSRError` variant name of a failure, for stable labels.
fn error_kind(err: &RSTSRError) -> &'static str {
    match err {
        RSTSRError::InvalidLayout(_) => "InvalidLayout",
        RSTSRError::InvalidValue(_) => "InvalidValue",
        RSTSRError::BuilderError(_) => "BuilderError",
        RSTSRError::UnImplemented(_) => "UnImplemented",
        _ => "Other",
    }
}

/// The message payload of a shape/value/layout failure.
fn error_message(err: &Error) -> &str {
    match &err.inner {
        RSTSRError::InvalidLayout(msg) | RSTSRError::InvalidValue(msg) | RSTSRError::UnImplemented(msg) => msg,
        _ => "",
    }
}

/// The standard 2-step diagonal example on one device: `A = diag(3, 1)`.
macro_rules! check_primary {
    ($device:expr, $tag:expr) => {{
        let device = $device;
        let a: Tensor<f64, _, Ix2> =
            rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
        let a_data = || rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device));
        let a_ptr = a.storage().as_ptr();

        let s = rt::linalg::svdvals(&a);
        let line = format!("s = {s}");
        println!("{line}");
        assert_eq!(line, "s = [ 3 1]");
        let line = format!("s shape {:?}", s.shape());
        println!("{line}");
        assert_eq!(line, "s shape [2]");
        let _: &Tensor<f64, _, Ix1> = &s;
        assert!(s.storage().as_ptr() != a_ptr);
        assert!(rt::allclose(&a, &a_data(), None));

        // every bare ownership form and the fallible entry point
        assert_eq!(format!("{}", rt::linalg::svdvals(a.view())), "[ 3 1]");
        assert_eq!(format!("{}", rt::linalg::svdvals(a.to_owned())), "[ 3 1]");
        assert_eq!(format!("{}", rt::linalg::svdvals_f(&a).unwrap()), "[ 3 1]");
        assert_eq!(format!("{}", rt::linalg::svdvals_f(a.view()).unwrap()), "[ 3 1]");
        assert_eq!(format!("{}", rt::linalg::svdvals_f(a.to_owned()).unwrap()), "[ 3 1]");
        assert!(rt::allclose(&a, &a_data(), None));
        let _ = $tag;
    }};
}

mod doc_svdvals {
    use super::*;

    #[test]
    fn doc_svdvals_primary_faer() {
        check_primary!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svdvals_primary_openblas() {
        check_primary!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Shapes of the bare singular-value result for square, tall, wide and
    /// vector-like (1xN, Nx1) inputs.
    macro_rules! check_shapes {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            // tall 3x2: diag(2, 1) padded with a zero row
            let a_tall: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3usize, 2].c(), &device)).into_dim::<Ix2>();
            // wide 2x3: diag(2, 1) padded with a zero column
            let a_wide: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0], [2usize, 3].c(), &device)).into_dim::<Ix2>();
            // square 2x2: diag(3, 1)
            let a_sq: Tensor<f64, _, Ix2> =
                rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            // 1x1: [[2]]
            let a_11: Tensor<f64, _, Ix2> = rt::asarray((vec![2.0_f64], [1usize, 1].c(), &device)).into_dim::<Ix2>();
            // 1x3 and 3x1 filled with 2.0: s = sqrt(12), computed differently by
            // the two backends, so the display is checked only by tolerance
            let a_13: Tensor<f64, _, Ix2> =
                rt::asarray((vec![2.0_f64, 2.0, 2.0], [1usize, 3].c(), &device)).into_dim::<Ix2>();
            let a_31: Tensor<f64, _, Ix2> =
                rt::asarray((vec![2.0_f64, 2.0, 2.0], [3usize, 1].c(), &device)).into_dim::<Ix2>();

            for (a, name, expected_shape, expected_s) in [
                (&a_tall, "tall 3x2", "[2]", "[ 2 1]"),
                (&a_wide, "wide 2x3", "[2]", "[ 2 1]"),
                (&a_sq, "square 2x2", "[2]", "[ 3 1]"),
                (&a_11, "1x1", "[1]", "[ 2]"),
            ] {
                let s = rt::linalg::svdvals(a);
                let line = format!("{name}: s shape {:?}, s = {s}", s.shape());
                println!("{line}");
                assert_eq!(line, format!("{name}: s shape {expected_shape}, s = {expected_s}"));
            }
            for (a, name) in [(&a_13, "1x3"), (&a_31, "3x1")] {
                let s = rt::linalg::svdvals(a);
                let line = format!("{name}: s shape {:?}", s.shape());
                println!("{line}");
                assert_eq!(line, format!("{name}: s shape [1]"));
                assert!((s.to_vec()[0] - 12.0_f64.sqrt()).abs() < 1e-12, "{name} singular value: {}", s.to_vec()[0]);
            }
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svdvals_shapes_faer() {
        check_shapes!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svdvals_shapes_openblas() {
        check_shapes!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Stacked input in both device orders: the matrix axes move from the last
    /// two (RowMajor) to the first two (ColMajor) and the singular-value axis
    /// moves with them, including a 4-D batch (`s` drops one axis, `D::SmallerOne`).
    macro_rules! check_stack_orders {
        ($device:expr, $tag:expr) => {{
            // three 2x2 matrices: diag(3, 1), diag(2, 1), I
            let data = vec![3.0_f64, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
            let mut row_dev = $device;
            row_dev.set_default_order(RowMajor);
            let mut col_dev = $device;
            col_dev.set_default_order(ColMajor);
            let a_row: Tensor<f64, _, Ix3> =
                rt::asarray((data.clone(), [3usize, 2, 2].c(), &row_dev)).into_dim::<Ix3>();
            let a_col: Tensor<f64, _, Ix3> = rt::asarray((data, [2usize, 2, 3].f(), &col_dev)).into_dim::<Ix3>();

            let sv_row = rt::linalg::svdvals(&a_row);
            let line = format!("row square: s shape {:?}; s =\n{}", sv_row.shape(), sv_row);
            println!("{line}");
            assert_eq!(line, "row square: s shape [3, 2]; s =\n[[ 3 1]\n [ 2 1]\n [ 1 1]]");
            let sv_col = rt::linalg::svdvals(&a_col);
            let line = format!("col square: s shape {:?}; s =\n{}", sv_col.shape(), sv_col);
            println!("{line}");
            assert_eq!(line, "col square: s shape [2, 3]; s =\n[[ 3 2 1]\n [ 1 1 1]]");
            // per-slice agreement with the 2-D result and with `svd`'s `s`
            let r_row = rt::linalg::svd(&a_row);
            let r_col = rt::linalg::svd(&a_col);
            for i in 0..3 {
                let a_i = a_row.i((i, .., ..)).to_owned();
                let sv_i = sv_row.i((i, ..)).to_owned();
                let svd_s_i = r_row.s.i((i, ..)).to_owned();
                assert_eq!(format!("{sv_i}"), format!("{}", rt::linalg::svdvals(&a_i)));
                assert_eq!(format!("{sv_i}"), format!("{svd_s_i}"));
                let a_i = a_col.i((.., .., i)).to_owned();
                let sv_i = sv_col.i((.., i)).to_owned();
                let svd_s_i = r_col.s.i((.., i)).to_owned();
                assert_eq!(format!("{sv_i}"), format!("{}", rt::linalg::svdvals(&a_i)));
                assert_eq!(format!("{sv_i}"), format!("{svd_s_i}"));
            }
            // the two devices are distinct instances: compare host values
            for i in 0..3 {
                assert_eq!(sv_row.i((i, ..)).to_vec(), sv_col.i((.., i)).to_vec());
            }

            // two 2x3 matrices: [[1,0,0],[0,2,0]] and [[0,0,3],[0,4,0]]
            let row_data = vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0];
            let col_data = vec![1.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 3.0, 0.0];
            let a_wide_row: Tensor<f64, _, Ix3> =
                rt::asarray((row_data, [2usize, 2, 3].c(), &row_dev)).into_dim::<Ix3>();
            let a_wide_col: Tensor<f64, _, Ix3> =
                rt::asarray((col_data, [2usize, 3, 2].f(), &col_dev)).into_dim::<Ix3>();
            let sv_row = rt::linalg::svdvals(&a_wide_row);
            let line = format!("row wide: s shape {:?}; s =\n{}", sv_row.shape(), sv_row);
            println!("{line}");
            assert_eq!(line, "row wide: s shape [2, 2]; s =\n[[ 2 1]\n [ 4 3]]");
            let sv_col = rt::linalg::svdvals(&a_wide_col);
            let line = format!("col wide: s shape {:?}; s =\n{}", sv_col.shape(), sv_col);
            println!("{line}");
            assert_eq!(line, "col wide: s shape [2, 2]; s =\n[[ 2 4]\n [ 1 3]]");
            for i in 0..2 {
                let a_i = a_wide_row.i((i, .., ..)).to_owned();
                let sv_i = sv_row.i((i, ..)).to_owned();
                assert_eq!(format!("{sv_i}"), format!("{}", rt::linalg::svdvals(&a_i)));
                let a_i = a_wide_col.i((.., .., i)).to_owned();
                let sv_i = sv_col.i((.., i)).to_owned();
                assert_eq!(format!("{sv_i}"), format!("{}", rt::linalg::svdvals(&a_i)));
                assert_eq!(sv_row.i((i, ..)).to_vec(), sv_col.i((.., i)).to_vec());
            }

            // 4-D batch: batch [2, 3] of diag(2, 1) matrices
            let mut ar: Tensor<f64, _, Ix4> = rt::zeros(([2usize, 3, 2, 2], &row_dev)).into_dim::<Ix4>();
            for b0 in 0..2 {
                for b1 in 0..3 {
                    let mut sl = ar.i_mut((b0, b1, .., ..));
                    sl[[0, 0]] = 2.0;
                    sl[[1, 1]] = 1.0;
                }
            }
            let sv_row = rt::linalg::svdvals(&ar);
            let line = format!("row 4-D: s shape {:?}", sv_row.shape());
            println!("{line}");
            assert_eq!(line, "row 4-D: s shape [2, 3, 2]");
            for b0 in 0..2 {
                for b1 in 0..3 {
                    assert_eq!(sv_row[[b0, b1, 0]], 2.0);
                    assert_eq!(sv_row[[b0, b1, 1]], 1.0);
                }
            }
            let mut ac: Tensor<f64, _, Ix4> = rt::zeros(([2usize, 2, 2, 3], &col_dev)).into_dim::<Ix4>();
            for b0 in 0..2 {
                for b1 in 0..3 {
                    let mut sl = ac.i_mut((.., .., b0, b1));
                    sl[[0, 0]] = 2.0;
                    sl[[1, 1]] = 1.0;
                }
            }
            let sv_col = rt::linalg::svdvals(&ac);
            let line = format!("col 4-D: s shape {:?}", sv_col.shape());
            println!("{line}");
            assert_eq!(line, "col 4-D: s shape [2, 2, 3]");
            for b0 in 0..2 {
                for b1 in 0..3 {
                    assert_eq!(sv_col[[0, b0, b1]], 2.0);
                    assert_eq!(sv_col[[1, b0, b1]], 1.0);
                }
            }
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svdvals_stack_orders_faer() {
        check_stack_orders!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svdvals_stack_orders_openblas() {
        check_stack_orders!(DeviceOpenBLAS::default(), "openblas");
    }

    /// `svdvals` agrees with the `s` field of `svd` and returns the values in
    /// non-increasing order, for real and complex inputs.
    macro_rules! check_agreement {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            // exact integer spectrum: `[[6, 4], [8, -3]]` has s = [10, 5]
            let a: Tensor<f64, _, Ix2> =
                rt::asarray((vec![6.0_f64, 4.0, 8.0, -3.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let sv = rt::linalg::svdvals(&a);
            let line = format!("integer s = {sv}");
            println!("{line}");
            assert_eq!(line, "integer s = [ 10 5]");
            assert_allclose!(&sv, &rt::linalg::svd(&a).s, 0.0);
            let vals = sv.to_vec();
            let descending = vals.windows(2).all(|w| w[0] >= w[1]);
            let line = format!("descending: {descending}");
            println!("{line}");
            assert_eq!(line, "descending: true");

            // non-diagonal matrix: the two backends differ in the last bit of
            // the spectrum, so compare within tolerance instead of printing it
            let b: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let sv_b = rt::linalg::svdvals(&b);
            let s_b = rt::linalg::svd(&b).s;
            let agrees = rt::allclose(&sv_b, &s_b, Some(1e-12));
            let line = format!("non-diagonal agrees with svd s: {agrees}");
            println!("{line}");
            assert_eq!(line, "non-diagonal agrees with svd s: true");
            let vals = sv_b.to_vec();
            let descending = vals.windows(2).all(|w| w[0] >= w[1]);
            assert!(descending, "non-diagonal singular values must be non-increasing: {vals:?}");

            // complex input: the singular values are the real counterpart dtype
            let cdata = vec![
                Complex::new(1.0_f64, 1.0),
                Complex::new(2.0, 0.0),
                Complex::new(0.0, 3.0),
                Complex::new(4.0, -2.0),
                Complex::new(1.0, 0.0),
                Complex::new(0.0, -1.0),
            ];
            let c: Tensor<Complex<f64>, _, Ix2> = rt::asarray((cdata, [3usize, 2].c(), &device)).into_dim::<Ix2>();
            let sv_c = rt::linalg::svdvals(&c);
            let _: &Tensor<f64, _, Ix1> = &sv_c;
            let s_is_f64 = std::any::type_name_of_val(&sv_c).contains("f64");
            let line = format!("complex svdvals is real f64: {s_is_f64}");
            println!("{line}");
            assert_eq!(line, "complex svdvals is real f64: true");
            let agrees = rt::allclose(&sv_c, &rt::linalg::svd(&c).s, Some(1e-12));
            let line = format!("complex agrees with svd s: {agrees}");
            println!("{line}");
            assert_eq!(line, "complex agrees with svd s: true");
            let vals = sv_c.to_vec();
            let descending = vals.windows(2).all(|w| w[0] >= w[1]);
            assert!(descending, "complex singular values must be non-increasing: {vals:?}");
            // `svdvals_f` returns the same spectrum
            assert_allclose!(&rt::linalg::svdvals_f(&c).unwrap(), &sv_c, 0.0);
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svdvals_agreement_faer() {
        check_agreement!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svdvals_agreement_openblas() {
        check_agreement!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Rank-deficient and all-zero inputs: singular values are not an error and
    /// the trailing values are zero within tolerance (the exact residue depends
    /// on the backend, so it is not printed).
    macro_rules! check_rank_deficient {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            // rank-1 2x2: `[[1, 2], [2, 4]]`
            let rank1: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let s = rt::linalg::svdvals_f(&rank1).expect("rank-deficient input is not an error");
            let vals = s.to_vec();
            assert!((vals[0] - 5.0).abs() < 1e-12, "rank-1 leading value: {}", vals[0]);
            let trailing = vals[1].abs() < 1e-12;
            let line = format!("rank-1 2x2 trailing < 1e-12: {trailing}");
            println!("{line}");
            assert_eq!(line, "rank-1 2x2 trailing < 1e-12: true");

            // rank-2 3x3: `1..=9`
            let rank2: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [3usize, 3].c(), &device))
                    .into_dim::<Ix2>();
            let s = rt::linalg::svdvals_f(&rank2).expect("rank-deficient input is not an error");
            let vals = s.to_vec();
            let decreasing = vals.windows(2).all(|w| w[0] >= w[1]);
            let trailing = vals[2].abs() < 1e-12;
            let line = format!("1..=9 decreasing: {decreasing}; last < 1e-12: {trailing}");
            println!("{line}");
            assert_eq!(line, "1..=9 decreasing: true; last < 1e-12: true");

            // all-zero matrix: both singular values are exactly zero
            let z: Tensor<f64, _, Ix2> = rt::zeros(([2usize, 2], &device)).into_dim::<Ix2>();
            let s = rt::linalg::svdvals(&z);
            let line = format!("zero 2x2 s = {s}");
            println!("{line}");
            assert_eq!(line, "zero 2x2 s = [ 0 0]");
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svdvals_rank_deficient_faer() {
        check_rank_deficient!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svdvals_rank_deficient_openblas() {
        check_rank_deficient!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Builder contract for `svdvals` on CPU BLAS devices. The builder default is
    /// `full_matrices = Some(true)`, which `svdvals` refuses; `None` selects the
    /// singular-values-only path.
    #[test]
    fn doc_svdvals_builder_openblas() {
        let device = DeviceOpenBLAS::default();
        // tall 3x2: diag(2, 1) padded with a zero row
        let a: Tensor<f64, _, Ix2> =
            rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3usize, 2].c(), &device)).into_dim::<Ix2>();

        // defaults of the built record
        let args = SVDArgs::default().a(a.view()).build().unwrap();
        assert_eq!(args.full_matrices, Some(true));
        assert!(args.driver.is_none());
        let line = format!("defaults: full_matrices {:?}, driver {:?}", args.full_matrices, args.driver);
        println!("{line}");
        assert_eq!(line, "defaults: full_matrices Some(true), driver None");

        // `a` is required
        let empty: SVDArgs<'_, DeviceOpenBLAS, f64> = SVDArgs::default();
        let err = empty.build().err().unwrap();
        assert!(matches!(err.inner, RSTSRError::BuilderError(_)), "{err}");
        let line = format!("missing a: {:?}", err.inner);
        println!("{line}");
        assert_eq!(line, "missing a: BuilderError(UninitializedFieldError(\"a\"))");

        // the default `Some(true)` asks for U and Vt, which `svdvals` refuses
        let record = SVDArgs::default().a(a.view()).build().unwrap();
        let err = rt::linalg::svdvals_f(record).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(error_message(&err).contains("`svdvals` must not compute UV"), "{err}");
        let line = format!("default builder: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "default builder: InvalidValue");
        let record = SVDArgs::default().a(a.view()).full_matrices(Some(false)).build().unwrap();
        let err = rt::linalg::svdvals_f(record).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(error_message(&err).contains("`svdvals` must not compute UV"), "{err}");
        let line = format!("builder Some(false): {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "builder Some(false): InvalidValue");

        // a built record with `full_matrices = None` is accepted directly
        let record = SVDArgs::default().a(a.view()).full_matrices(None).build().unwrap();
        let s = rt::linalg::svdvals(record);
        let line = format!("builder None: s = {s}; shape {:?}", s.shape());
        println!("{line}");
        assert_eq!(line, "builder None: s = [ 2 1]; shape [2]");
        let record = SVDArgs::default().a(a.view()).full_matrices(None).build().unwrap();
        assert_eq!(format!("{}", rt::linalg::svdvals_f(record).unwrap()), "[ 2 1]");

        // the un-built builder builds with its fields: `None` works, the default fails
        let s = rt::linalg::svdvals(SVDArgs::default().a(a.view()).full_matrices(None));
        let line = format!("un-built builder (None): {s}");
        println!("{line}");
        assert_eq!(line, "un-built builder (None): [ 2 1]");
        let err = rt::linalg::svdvals_f(SVDArgs::default().a(a.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let line = format!("un-built default: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "un-built default: InvalidValue");

        // accepted drivers
        for driver in [None, Some("gesvd"), Some("gesdd")] {
            let args = SVDArgs::default().a(a.view()).full_matrices(None).driver(driver).build().unwrap();
            let s = rt::linalg::svdvals(args);
            let name = driver.unwrap_or("none");
            let line = format!("driver {name}: {s}");
            println!("{line}");
            assert_eq!(line, format!("driver {name}: [ 2 1]"));
        }
        // an unknown driver is refused at run time
        let args = SVDArgs::default().a(a.view()).full_matrices(None).driver("nope").build().unwrap();
        let err = rt::linalg::svdvals_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(error_message(&err).contains("\"driver\" = \"nope\""), "{err}");
        let line = format!("driver nope: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "driver nope: InvalidValue");

        // a mutable view is accepted by the builder and left untouched; the
        // result is a fresh buffer
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let record = SVDArgs::default().a(m.view_mut()).full_matrices(None).build().unwrap();
        let s = rt::linalg::svdvals(record);
        let unchanged = rt::allclose(&m, &a, None);
        let aliases = s.storage().as_ptr() == m_ptr;
        let line = format!("mutable view unchanged: {unchanged}; output aliases input: {aliases}");
        println!("{line}");
        assert_eq!(line, "mutable view unchanged: true; output aliases input: false");
        assert_eq!(format!("{s}"), "[ 2 1]");

        // the builder also works on a ColMajor device
        let mut col_dev = DeviceOpenBLAS::default();
        col_dev.set_default_order(ColMajor);
        let ac: Tensor<f64, _, Ix2> =
            rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &col_dev)).into_dim::<Ix2>();
        let s = rt::linalg::svdvals(SVDArgs::default().a(ac.view()).full_matrices(None).build().unwrap());
        println!("col builder: s = {s}");
        assert_eq!(format!("col builder: s = {s}"), "col builder: s = [ 3 1]");
    }

    /// Refusals of the `svdvals` entry points: fewer than two dimensions on both
    /// devices; the builder refusals live in `doc_svdvals_builder_openblas`.
    #[test]
    fn doc_svdvals_refusals() {
        // Faer
        let fdev = DeviceFaer::default();
        let vf: Tensor<f64, _, Ix1> = rt::asarray((vec![1.0_f64, 2.0], [2usize], &fdev)).into_dim::<Ix1>();
        let err = rt::linalg::svdvals_f(&vf).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(error_message(&err).contains("expected at least 2 dimensions, got 1"), "{err}");
        let line = format!("faer 1-D: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "faer 1-D: InvalidLayout");
        let zf: Tensor<f64, _, IxD> = rt::zeros(([], &fdev));
        let err = rt::linalg::svdvals_f(&zf).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(error_message(&err).contains("expected at least 2 dimensions, got 0"), "{err}");
        let line = format!("faer 0-D: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "faer 0-D: InvalidLayout");

        // OpenBLAS
        let device = DeviceOpenBLAS::default();
        let v: Tensor<f64, _, Ix1> = rt::asarray((vec![1.0_f64, 2.0], [2usize], &device)).into_dim::<Ix1>();
        let err = rt::linalg::svdvals_f(&v).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(error_message(&err).contains("expected at least 2 dimensions, got 1"), "{err}");
        let line = format!("openblas 1-D: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "openblas 1-D: InvalidLayout");
        let z: Tensor<f64, _, IxD> = rt::zeros(([], &device));
        let err = rt::linalg::svdvals_f(&z).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(error_message(&err).contains("expected at least 2 dimensions, got 0"), "{err}");
        let line = format!("openblas 0-D: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "openblas 0-D: InvalidLayout");
        // an empty 1-D tensor is still fewer than two dimensions
        let v0: Tensor<f64, _, IxD> = rt::zeros(([0usize], &device));
        let err = rt::linalg::svdvals_f(&v0).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }

    /// Zero-size slices and empty batches on both devices and both orders.
    macro_rules! check_zero_size {
        ($device:expr, $tag:expr) => {{
            let mut row_dev = $device;
            row_dev.set_default_order(RowMajor);
            for (m, n) in [(0usize, 3usize), (3, 0), (0, 0)] {
                let z: Tensor<f64, _, Ix2> = rt::zeros(([m, n], &row_dev)).into_dim::<Ix2>();
                let s = rt::linalg::svdvals_f(&z).expect("zero-size svdvals must not fail");
                let line = format!("zero {m}x{n}: s shape {:?}", s.shape());
                println!("{line}");
                assert_eq!(line, format!("zero {m}x{n}: s shape [0]"));
                assert_eq!(s.size(), 0);
            }
            let eb_row: Tensor<f64, _, Ix3> = rt::zeros(([0usize, 2, 2], &row_dev)).into_dim::<Ix3>();
            let s = rt::linalg::svdvals(&eb_row);
            let line = format!("empty row batch: s shape {:?}", s.shape());
            println!("{line}");
            assert_eq!(line, "empty row batch: s shape [0, 2]");
            let mut col_dev = $device;
            col_dev.set_default_order(ColMajor);
            let eb_col: Tensor<f64, _, Ix3> = rt::zeros(([2usize, 2, 0], &col_dev)).into_dim::<Ix3>();
            let s = rt::linalg::svdvals(&eb_col);
            let line = format!("empty col batch: s shape {:?}", s.shape());
            println!("{line}");
            assert_eq!(line, "empty col batch: s shape [2, 0]");
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svdvals_zero_size_orders_faer() {
        check_zero_size!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svdvals_zero_size_orders_openblas() {
        check_zero_size!(DeviceOpenBLAS::default(), "openblas");
        // the shared BLAS helper still dispatches for a zero-size 2-D slice:
        // the builder path rejects an unknown driver, and `None` returns [0]
        let device = DeviceOpenBLAS::default();
        let z: Tensor<f64, _, Ix2> = rt::zeros(([0usize, 3], &device)).into_dim::<Ix2>();
        let s = rt::linalg::svdvals(SVDArgs::default().a(z.view()).full_matrices(None).build().unwrap());
        let line = format!("zero 0x3 builder: s shape {:?}", s.shape());
        println!("{line}");
        assert_eq!(line, "zero 0x3 builder: s shape [0]");
        let args = SVDArgs::default().a(z.view()).full_matrices(None).driver("nope").build().unwrap();
        let err = rt::linalg::svdvals_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(error_message(&err).contains("\"driver\" = \"nope\""), "{err}");
        let line = format!("zero 0x3 builder nope driver: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "zero 0x3 builder nope driver: InvalidValue");
    }

    /// `s` holds the real counterpart of the input dtype.
    macro_rules! check_dtypes {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            // f32
            let af: Tensor<f32, _, Ix2> =
                rt::asarray((vec![3.0_f32, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let sf = rt::linalg::svdvals(&af);
            let _: &Tensor<f32, _, Ix1> = &sf;
            let line = format!("f32 s = {sf}");
            println!("{line}");
            assert_eq!(line, "f32 s = [ 3 1]");
            // c64 -> f64
            let ac64: Tensor<Complex<f64>, _, Ix2> = rt::asarray((
                vec![
                    Complex::new(3.0_f64, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(1.0, 0.0),
                ],
                [2usize, 2].c(),
                &device,
            ))
            .into_dim::<Ix2>();
            let sc64 = rt::linalg::svdvals(&ac64);
            let _: &Tensor<f64, _, Ix1> = &sc64;
            let line = format!("c64 s = {sc64}");
            println!("{line}");
            assert_eq!(line, "c64 s = [ 3 1]");
            // c32 -> f32
            let ac32: Tensor<Complex<f32>, _, Ix2> = rt::asarray((
                vec![
                    Complex::new(3.0_f32, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(1.0, 0.0),
                ],
                [2usize, 2].c(),
                &device,
            ))
            .into_dim::<Ix2>();
            let sc32 = rt::linalg::svdvals(&ac32);
            let _: &Tensor<f32, _, Ix1> = &sc32;
            let line = format!("c32 s = {sc32}");
            println!("{line}");
            assert_eq!(line, "c32 s = [ 3 1]");
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svdvals_dtypes_faer() {
        check_dtypes!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svdvals_dtypes_openblas() {
        check_dtypes!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Ownership: read-only inputs are untouched and the result is a fresh
    /// buffer; an owned input is consumed without being reused.
    macro_rules! check_ownership {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            let a: Tensor<f64, _, Ix2> =
                rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let a_data = || rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device));
            let a_ptr = a.storage().as_ptr();

            let s = rt::linalg::svdvals(&a);
            let unchanged = rt::allclose(&a, &a_data(), None);
            let aliases = s.storage().as_ptr() == a_ptr;
            let line = format!("read-only input unchanged: {unchanged}; output aliases input: {aliases}");
            println!("{line}");
            assert_eq!(line, "read-only input unchanged: true; output aliases input: false");

            let s = rt::linalg::svdvals(a.view());
            let aliases = s.storage().as_ptr() == a_ptr;
            let line = format!("view output aliases input: {aliases}");
            println!("{line}");
            assert_eq!(line, "view output aliases input: false");
            assert!(rt::allclose(&a, &a_data(), None));

            let owned = a.to_owned();
            let owned_ptr = owned.storage().as_ptr();
            let s = rt::linalg::svdvals(owned);
            let aliases = s.storage().as_ptr() == owned_ptr;
            let line = format!("owned output aliases input: {aliases}");
            println!("{line}");
            assert_eq!(line, "owned output aliases input: false");
            assert_eq!(format!("{s}"), "[ 3 1]");
            assert!(rt::allclose(&a, &a_data(), None));
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svdvals_ownership_faer() {
        check_ownership!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svdvals_ownership_openblas() {
        check_ownership!(DeviceOpenBLAS::default(), "openblas");
    }
}
