//! `doc_draft` twins for the [`det`](rstsr_linalg_traits::traits_def::det) anchor
//! docstring (`src/docs/det.md`).
//!
//! Every displayed output of that docstring originates here: the tests print
//! the value and assert the exact `Display` string, and numerical results are
//! checked with shape-checked `rt::allclose` and determinant identities.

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

mod doc_det {
    use super::*;

    /// `[[1, 2], [3, 4]]`, determinant `1 * 4 - 2 * 3 = -2`.
    const MAT2: [f64; 4] = [1.0, 2.0, 3.0, 4.0];

    #[test]
    fn doc_det_basic_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((MAT2.to_vec(), [2, 2].c(), &device));

        let d = rt::linalg::det(&a);
        println!("{d}");
        assert_eq!(format!("{d}"), "-2");
        println!("{:?}", d.shape());
        assert_eq!(format!("{:?}", d.shape()), "[]");
        assert_eq!(d.ndim(), 0);
        assert_eq!(d.to_scalar(), -2.0);
        assert_eq!(d.to_scalar(), 1.0 * 4.0 - 2.0 * 3.0);

        // read-only and fallible spellings; the input stays untouched
        assert_allclose!(a.view(), rt::asarray((MAT2.to_vec(), [2, 2].c(), &device)), 0.0);
        let d_view = rt::linalg::det(a.view());
        assert_eq!(format!("{d_view}"), "-2");
        let d_f = rt::linalg::det_f(&a).unwrap();
        println!("fallible:\n{d_f}");
        assert_eq!(format!("{d_f}"), "-2");

        // 1x1 input: still a 0-d tensor, not a Rust scalar
        let one = rt::asarray((vec![4.0_f64], [1, 1].c(), &device));
        let d1 = rt::linalg::det(&one);
        println!("1x1:\n{d1}");
        assert_eq!(format!("{d1}"), "4");
        assert_eq!(format!("{:?}", d1.shape()), "[]");

        // upper triangular: the determinant is the product of the diagonal
        let tri = rt::asarray((vec![2.0_f64, 1.0, 5.0, 0.0, 3.0, 7.0, 0.0, 0.0, 4.0], [3, 3].c(), &device));
        let d3 = rt::linalg::det(&tri);
        println!("triangular:\n{d3}");
        assert_eq!(format!("{d3}"), "24");
        assert_eq!(d3.to_scalar(), 2.0 * 3.0 * 4.0);

        // an owned input is consumed and the result is freshly allocated
        let a_ref = a.to_owned();
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let d_owned = rt::linalg::det(owned);
        println!("owned:\n{d_owned}");
        assert_eq!(format!("{d_owned}"), "-2");
        assert_ne!(d_owned.storage().as_ptr(), owned_ptr);
        assert_allclose!(a.view(), &a_ref, 0.0);
        assert_ne!(d_owned.storage().as_ptr(), a.storage().as_ptr());
    }

    #[test]
    fn doc_det_complex_both() {
        let ci = num::Complex::new;
        // diagonal `[[i, 0], [0, 2]]`, determinant `2i`
        let data = vec![ci(0.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(2.0, 0.0)];

        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((data.clone(), [2, 2].c(), &device));
        let d = rt::linalg::det(&a);
        println!("complex Faer:\n{d}");
        assert_eq!(format!("{d}"), "0+2i");
        assert_eq!(format!("{:?}", d.shape()), "[]");
        assert_eq!(d.to_scalar(), ci(0.0, 2.0));

        // a real-valued complex matrix keeps the complex dtype in the display
        let real_c = rt::asarray((vec![ci(2.0, 0.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(3.0, 0.0)], [2, 2].c(), &device));
        let d_real = rt::linalg::det(&real_c);
        println!("real-valued complex:\n{d_real}");
        assert_eq!(format!("{d_real}"), "6+0i");

        let od = DeviceOpenBLAS::default();
        let a_o = rt::asarray((data, [2, 2].c(), &od));
        let d_o = rt::linalg::det(&a_o);
        println!("complex OpenBLAS:\n{d_o}");
        assert_eq!(format!("{d_o}"), "0+2i");
        assert_eq!(format!("{:?}", d_o.shape()), "[]");
        assert!((d_o.to_scalar() - ci(0.0, 2.0)).norm() < 1e-12);
    }

    #[test]
    fn doc_det_singular_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);

        // Faer does not report an error for an exactly singular input; its
        // determinant is a signed zero here (the display prints `-0`).
        let sing = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &device));
        let d = rt::linalg::det(&sing);
        println!("singular [[1, 2], [2, 4]]:\n{d}");
        assert_eq!(format!("{d}"), "-0");
        assert_eq!(d.to_scalar(), 0.0);
        assert!(rt::linalg::det_f(sing.view()).is_ok());

        // The singular value is not a uniform zero contract on Faer: an
        // all-zero matrix yields NaN.
        let zero = rt::asarray((vec![0.0_f64; 4], [2, 2].c(), &device));
        let dz = rt::linalg::det(&zero);
        println!("zero matrix:\n{dz}");
        assert_eq!(format!("{dz}"), "NaN");
        assert!(dz.to_scalar().is_nan());
    }

    #[test]
    fn doc_det_orders_faer() {
        // RowMajor: the matrix axes are the trailing two, the batch leads.
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        // matrices `[[1, 2], [0, -2]]` (det -2) and `[[2, 0], [0, 2]]` (det 4)
        let row_data = vec![1.0_f64, 2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        let stack_row = rt::asarray((row_data, [2, 2, 2].c(), &row_device));
        let d_row = rt::linalg::det(&stack_row);
        println!("row-major stack:\n{d_row}");
        assert_eq!(format!("{d_row}"), "[ -2 4]");
        println!("{:?}", d_row.shape());
        assert_eq!(format!("{:?}", d_row.shape()), "[2]");
        for k in 0..2 {
            let dk = rt::linalg::det(&stack_row.i((k, .., ..)));
            assert_eq!(dk.to_scalar(), d_row.i(k).to_scalar());
        }

        // ColMajor: the matrix axes are the leading two, the batch trails.
        // The same two matrices therefore live in shape [2, 2, 2] in F order.
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let col_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        let stack_col = rt::asarray((col_data, [2, 2, 2].f(), &col_device));
        let d_col = rt::linalg::det(&stack_col);
        println!("column-major stack:\n{d_col}");
        assert_eq!(format!("{d_col}"), "[ -2 4]");
        assert_eq!(format!("{:?}", d_col.shape()), "[2]");
        for k in 0..2 {
            let dk = rt::linalg::det(&stack_col.i((.., .., k)));
            assert_eq!(dk.to_scalar(), d_col.i(k).to_scalar());
        }

        // Shape [2, 2, 3] is three 2x2 matrices under ColMajor (batch shape
        // [3]), while under RowMajor the matrix axes are non-square (2x3).
        let col3_data = vec![
            1.0_f64, 0.0, 2.0, -2.0, // [[1, 2], [0, -2]], det -2
            2.0, 0.0, 0.0, 2.0, // [[2, 0], [0, 2]], det 4
            1.0, 0.0, 0.0, 4.0, // [[1, 0], [0, 4]], det 4
        ];
        let col3 = rt::asarray((col3_data, [2, 2, 3].f(), &col_device));
        let d_col3 = rt::linalg::det(&col3);
        println!("column-major [2, 2, 3]:\n{d_col3}");
        assert_eq!(format!("{d_col3}"), "[ -2 4 4]");
        println!("{:?}", d_col3.shape());
        assert_eq!(format!("{:?}", d_col3.shape()), "[3]");
        for k in 0..3 {
            let dk = rt::linalg::det(&col3.i((.., .., k)));
            assert_eq!(dk.to_scalar(), d_col3.i(k).to_scalar());
        }

        let row3 = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
        let err = rt::linalg::det_f(row3.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }

    #[test]
    fn doc_det_ownership_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((MAT2.to_vec(), [2, 2].c(), &device));
        let a_ref = a.to_owned();

        // read-only `&a` and a strided view are untouched; outputs are fresh
        let d_ref = rt::linalg::det(&a);
        let d_view = rt::linalg::det(a.view());
        assert_eq!(format!("{d_ref}"), "-2");
        assert_eq!(format!("{d_view}"), "-2");
        assert_ne!(d_ref.storage().as_ptr(), a.storage().as_ptr());
        assert_ne!(d_view.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(a.view(), &a_ref, 0.0);

        let parent = rt::asarray((vec![1.0_f64, 2.0, 9.0, 3.0, 4.0, 9.0], [2, 3].c(), &device));
        let parent_ref = parent.to_owned();
        let strided = parent.i((.., ..2));
        assert_eq!(format!("{:?}", strided.shape()), "[2, 2]");
        let d_strided = rt::linalg::det(strided);
        println!("strided view:\n{d_strided}");
        assert_eq!(format!("{d_strided}"), "-2");
        assert_allclose!(parent.view(), &parent_ref, 0.0);

        // Faer has no mutable-input impl for `det`.
    }

    #[test]
    fn doc_det_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((MAT2.to_vec(), [2, 2].c(), &device));
        let expected = rt::asarray((vec![-2.0_f64], [].c(), &device));
        let before = a.to_owned();

        // read-only input: fresh 0-d output, input untouched
        let d = rt::linalg::det(&a);
        assert_allclose!(d, &expected, 1e-12);
        assert_eq!(format!("{:?}", d.shape()), "[]");
        assert_ne!(d.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(a.view(), &before, 0.0);

        // immutable strided view: input untouched
        let parent = rt::asarray((vec![1.0_f64, 2.0, 9.0, 3.0, 4.0, 9.0], [2, 3].c(), &device));
        let parent_ref = parent.to_owned();
        let d_strided = rt::linalg::det(parent.i((.., ..2)));
        assert_allclose!(d_strided, &expected, 1e-12);
        assert_allclose!(parent.view(), &parent_ref, 0.0);

        // mutable input whose layout matches the device order: used as scratch,
        // its contents are destroyed by the per-slice LU factorization.
        let mut b = a.to_owned();
        let d_mut = rt::linalg::det(b.view_mut());
        assert_allclose!(d_mut, &expected, 1e-12);
        assert!(!rt::allclose(&b, &before, Some(1e-12)), "mutable det input should be scratch");

        // mutable input of the other layout: factored in a work buffer that is
        // not written back, so the caller's input stays unchanged.
        let mut b_off = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].f(), &device));
        let b_off_ref = b_off.to_owned();
        let d_off = rt::linalg::det(b_off.view_mut());
        println!("off-order mutable input after the call:\n{b_off}");
        assert_eq!(format!("{b_off}"), "[[ 1 2]\n [ 3 4]]");
        assert_allclose!(d_off, &expected, 1e-12);
        assert_allclose!(b_off.view(), &b_off_ref, 0.0);

        // strided mutable view with a leading-dimension gap: factored in place;
        // the gap entries are not touched.
        let mut parent_mut = rt::asarray((vec![1.0_f64, 2.0, 9.0, 3.0, 4.0, 9.0], [2, 3].c(), &device));
        let before_view = parent_mut.i((.., ..2)).to_owned();
        let d_smut = rt::linalg::det(parent_mut.i_mut((.., ..2)));
        assert_allclose!(d_smut, &expected, 1e-12);
        let view_after = parent_mut.i((.., ..2)).to_owned();
        assert!(!rt::allclose(&view_after, &before_view, Some(1e-12)), "strided mutable det input should be scratch");
        assert_eq!(parent_mut.i((0, 2)).to_scalar(), 9.0);
        assert_eq!(parent_mut.i((1, 2)).to_scalar(), 9.0);

        // owned input: consumed; the result is a fresh 0-d tensor
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let d_owned = rt::linalg::det(owned);
        assert_allclose!(d_owned, &expected, 1e-12);
        assert_ne!(d_owned.storage().as_ptr(), owned_ptr);
    }

    #[test]
    fn doc_det_orders_openblas() {
        // RowMajor: matrix axes are the trailing two, batch leads. OpenBLAS
        // computes `det` as `sign * exp(logabsdet)`, so the values are checked
        // with a tolerance rather than exact display strings.
        let device = DeviceOpenBLAS::default();
        let row_data = vec![1.0_f64, 2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        let stack_row = rt::asarray((row_data, [2, 2, 2].c(), &device));
        let d_row = rt::linalg::det(&stack_row);
        let expected2 = rt::asarray((vec![-2.0_f64, 4.0], [2].c(), &device));
        assert_allclose!(d_row, &expected2, 1e-12);
        assert_eq!(format!("{:?}", d_row.shape()), "[2]");
        for k in 0..2 {
            let dk = rt::linalg::det(&stack_row.i((k, .., ..)));
            assert_allclose!(dk, d_row.i(k), 1e-12);
        }

        // ColMajor: matrix axes are the leading two, batch trails.
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let col_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        let stack_col = rt::asarray((col_data, [2, 2, 2].f(), &col_device));
        let d_col = rt::linalg::det(&stack_col);
        let expected2_col = rt::asarray((vec![-2.0_f64, 4.0], [2].c(), &col_device));
        assert_allclose!(d_col, &expected2_col, 1e-12);
        assert_eq!(format!("{:?}", d_col.shape()), "[2]");
        for k in 0..2 {
            let dk = rt::linalg::det(&stack_col.i((.., .., k)));
            assert_allclose!(dk, d_col.i(k), 1e-12);
        }

        // Shape [2, 2, 3] is three 2x2 matrices under ColMajor (batch shape
        // [3]), while under RowMajor the matrix axes are non-square (2x3).
        let col3_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
        let col3 = rt::asarray((col3_data, [2, 2, 3].f(), &col_device));
        let d_col3 = rt::linalg::det(&col3);
        let expected3 = rt::asarray((vec![-2.0_f64, 4.0, 4.0], [3].c(), &col_device));
        assert_allclose!(d_col3, &expected3, 1e-12);
        assert_eq!(format!("{:?}", d_col3.shape()), "[3]");
        let row3 = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let err = rt::linalg::det_f(row3.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }

    #[test]
    fn doc_det_refusals() {
        let mut fdevice = DeviceFaer::default();
        fdevice.set_default_order(RowMajor);
        let ns = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &fdevice));
        let err = rt::linalg::det_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &fdevice));
        let err = rt::linalg::det_f(vector.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &fdevice));
        let err = rt::linalg::det_f(scalar.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let ns_stack = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &fdevice));
        let err = rt::linalg::det_f(ns_stack.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        let odevice = DeviceOpenBLAS::default();
        let ns = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &odevice));
        let err = rt::linalg::det_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &odevice));
        let err = rt::linalg::det_f(vector.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &odevice));
        let err = rt::linalg::det_f(scalar.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let ns_stack = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &odevice));
        let err = rt::linalg::det_f(ns_stack.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // An exactly singular matrix is an InvalidValue error on OpenBLAS
        // (the GETRF factorization reports a zero pivot), unlike Faer.
        let sing = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &odevice));
        let err = rt::linalg::det_f(sing.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let zero = rt::asarray((vec![0.0_f64; 4], [2, 2].c(), &odevice));
        let err = rt::linalg::det_f(zero.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let sing2 = rt::asarray((vec![2.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &odevice));
        let err = rt::linalg::det_f(sing2.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
    }

    #[test]
    fn doc_det_paired_orders_faer() {
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        // two 2x2 matrices `[[1, 2], [0, -2]]` (det -2) and `diag(2, 2)` (det 4)
        let row_data = vec![1.0_f64, 2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        // the same two matrices plus `diag(1, 4)`, column-major in shape [2, 2, 3]
        let col_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
        let a_row = rt::asarray((row_data, [2, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let d_row = rt::linalg::det(&a_row);
        let d_col = rt::linalg::det(&a_col);
        let text = format!("{:?} {:?}", d_row.shape(), d_col.shape());
        println!("{text}");
        assert_eq!(text, "[2] [3]");
        assert_eq!(format!("{:?}", d_col.shape()), "[3]");
        assert_eq!(format!("{d_row}"), "[ -2 4]");
        assert_eq!(format!("{d_col}"), "[ -2 4 4]");
        // the same shape under RowMajor is one 2x3 matrix, which is not square
        let ns = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
        let err = rt::linalg::det_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }
}
