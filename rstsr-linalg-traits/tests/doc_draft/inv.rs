//! `doc_draft` twins for the [`inv`](rstsr_linalg_traits::traits_def::inv) anchor
//! docstring (`src/docs/inv.md`).
//!
//! Every displayed output of that docstring originates here: the tests print
//! the value and assert the exact `Display` string, and numerical results are
//! checked with shape-checked `rt::allclose` and `a % inv(a) == I`.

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

mod doc_inv {
    use super::*;

    /// Upper unitriangular `[[1, 1], [0, 1]]`; its inverse is `[[1, -1], [0, 1]]`,
    /// exact on both Faer and OpenBLAS.
    const UNIT: [f64; 4] = [1.0, 1.0, 0.0, 1.0];
    const UNIT_INV: [f64; 4] = [1.0, -1.0, 0.0, 1.0];
    const EYE: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

    #[test]
    fn doc_inv_basic_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((UNIT.to_vec(), [2, 2].c(), &device));

        let inv = rt::linalg::inv(&a);
        println!("{inv}");
        assert_eq!(format!("{inv}"), "[[ 1 -1]\n [ 0 1]]");
        println!("{:?}", inv.shape());
        assert_eq!(format!("{:?}", inv.shape()), "[2, 2]");
        assert_eq!(inv.i((0, 1)).to_scalar(), -1.0);

        // invariant: `a % inv(a) == I == inv(a) % a`, and `inv(inv(a)) == a`
        let eye = rt::asarray((EYE.to_vec(), [2, 2].c(), &device));
        let expected = rt::asarray((UNIT_INV.to_vec(), [2, 2].c(), &device));
        assert_allclose!(inv, &expected, 0.0);
        assert_allclose!(&a % &inv, &eye, 1e-12);
        assert_allclose!(&inv % &a, &eye, 1e-12);
        let inv_inv = rt::linalg::inv(&inv);
        assert_allclose!(inv_inv, &a, 1e-12);

        // read-only and fallible spellings; the input is untouched
        let a_ref = a.to_owned();
        let a_ptr = a.storage().as_ptr();
        let inv_view = rt::linalg::inv(a.view());
        assert_eq!(format!("{inv_view}"), "[[ 1 -1]\n [ 0 1]]");
        let inv_f = rt::linalg::inv_f(&a).unwrap();
        assert_eq!(format!("{inv_f}"), "[[ 1 -1]\n [ 0 1]]");
        assert_ne!(inv.storage().as_ptr(), a_ptr);
        assert_allclose!(a.view(), &a_ref, 0.0);

        // 1x1 input: still a 2-D tensor
        let one = rt::asarray((vec![4.0_f64], [1, 1].c(), &device));
        let inv_one = rt::linalg::inv(&one);
        println!("1x1 inverse:\n{inv_one}");
        assert_eq!(format!("{inv_one}"), "[[ 0.25]]");
        assert_eq!(format!("{:?}", inv_one.shape()), "[1, 1]");

        // a non-unitriangular matrix: no exact display, but the invariants hold
        let b = rt::asarray((vec![2.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &device));
        let b_inv = rt::linalg::inv(&b);
        let b_exact = rt::asarray((vec![1.0_f64, -1.0, -1.0, 2.0], [2, 2].c(), &device));
        assert_allclose!(b_inv, &b_exact, 1e-12);
        assert_allclose!(&b % &b_inv, &eye, 1e-12);

        // a rotation matrix: its inverse is exact on both devices
        let rot = rt::asarray((vec![0.0_f64, 1.0, -1.0, 0.0], [2, 2].c(), &device));
        let inv_rot = rt::linalg::inv(&rot);
        println!("orthogonal inverse:\n{inv_rot}");
        assert_eq!(format!("{inv_rot}"), "[[ 0 -1]\n [ 1 0]]");
        assert_allclose!(&rot % &inv_rot, &eye, 1e-12);

        // owned input on Faer: consumed, output freshly allocated
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let inv_owned = rt::linalg::inv(owned);
        println!("Faer owned inverse:\n{inv_owned}");
        assert_eq!(format!("{inv_owned}"), "[[ 1 -1]\n [ 0 1]]");
        assert_ne!(inv_owned.storage().as_ptr(), owned_ptr);

        // a strided view is accepted; the parent stays untouched
        let parent = rt::asarray((vec![1.0_f64, 1.0, 9.0, 0.0, 1.0, 9.0], [2, 3].c(), &device));
        let parent_ref = parent.to_owned();
        let inv_strided = rt::linalg::inv(parent.i((.., ..2)));
        assert_eq!(format!("{inv_strided}"), "[[ 1 -1]\n [ 0 1]]");
        assert_allclose!(parent.view(), &parent_ref, 0.0);
    }

    #[test]
    fn doc_inv_rounding_devices() {
        // `[[2, 1], [1, 1]]` has the exact integer inverse `[[1, -1], [-1, 2]]`.
        // Faer computes `inv` through an SVD-based solver and rounds it;
        // OpenBLAS (LAPACK GETRF/GETRI) returns the exact integer entries.
        let mut fdev = DeviceFaer::default();
        fdev.set_default_order(RowMajor);
        let a_f = rt::asarray((vec![2.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &fdev));
        let inv_f = rt::linalg::inv(&a_f);
        println!("Faer inv([[2, 1], [1, 1]]):\n{inv_f}");
        assert_eq!(
            format!("{inv_f}"),
            "[[ 1.0000000000000004 -1.0000000000000004]\n [ -1.0000000000000004 2.000000000000001]]"
        );
        let expected_f = rt::asarray((vec![1.0_f64, -1.0, -1.0, 2.0], [2, 2].c(), &fdev));
        let eye_f = rt::asarray((EYE.to_vec(), [2, 2].c(), &fdev));
        assert_allclose!(inv_f, &expected_f, 1e-12);
        assert_allclose!(&a_f % &inv_f, &eye_f, 1e-12);

        let odev = DeviceOpenBLAS::default();
        let a_o = rt::asarray((vec![2.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &odev));
        let inv_o = rt::linalg::inv(&a_o);
        println!("OpenBLAS inv([[2, 1], [1, 1]]):\n{inv_o}");
        assert_eq!(format!("{inv_o}"), "[[ 1 -1]\n [ -1 2]]");
        let expected_o = rt::asarray((vec![1.0_f64, -1.0, -1.0, 2.0], [2, 2].c(), &odev));
        let eye_o = rt::asarray((EYE.to_vec(), [2, 2].c(), &odev));
        assert_allclose!(inv_o, &expected_o, 0.0);
        assert_allclose!(&a_o % &inv_o, &eye_o, 1e-12);
    }

    #[test]
    fn doc_inv_orders_faer() {
        // RowMajor: matrix axes are the trailing two, batch leads. The stack is
        // `[[1, 1], [0, 1]]` (inverse exact) and `diag(2, 2)` (inverse 0.5 I).
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let row_data = vec![1.0_f64, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let stack = rt::asarray((row_data, [2, 2, 2].c(), &row_device));
        let invs = rt::linalg::inv(&stack);
        println!("row-major inverse:\n{invs}");
        assert_eq!(format!("{invs}"), "[[[ 1 -1]\n  [ 0 1]]\n\n [[ 0.5 0]\n  [ 0 0.5]]]");
        println!("{:?}", invs.shape());
        assert_eq!(format!("{:?}", invs.shape()), "[2, 2, 2]");
        let eye_row = rt::asarray((EYE.to_vec(), [2, 2].c(), &row_device));
        for k in 0..2 {
            let s = stack.i((k, .., ..));
            let inv_s = invs.i((k, .., ..));
            assert_eq!(format!("{:?}", s.shape()), "[2, 2]");
            assert_allclose!(&s % &inv_s, &eye_row, 1e-12);
            assert_allclose!(inv_s, rt::linalg::inv(&s), 1e-12);
        }

        // ColMajor: matrix axes are the leading two, batch trails. The same
        // two matrices are stored in shape [2, 2, 2] in F order.
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let col_data = vec![1.0_f64, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let stack_col = rt::asarray((col_data, [2, 2, 2].f(), &col_device));
        let invs_col = rt::linalg::inv(&stack_col);
        println!("column-major inverse:\n{invs_col}");
        assert_eq!(format!("{invs_col}"), "[[[ 1 0.5]\n  [ -1 0]]\n\n [[ 0 0]\n  [ 1 0.5]]]");
        println!("{:?}", invs_col.shape());
        assert_eq!(format!("{:?}", invs_col.shape()), "[2, 2, 2]");
        let eye_col = rt::asarray((EYE.to_vec(), [2, 2].f(), &col_device));
        for k in 0..2 {
            let s = stack_col.i((.., .., k));
            let inv_s = invs_col.i((.., .., k));
            assert_eq!(format!("{:?}", s.shape()), "[2, 2]");
            assert_allclose!(&s % &inv_s, &eye_col, 1e-12);
            assert_allclose!(inv_s, rt::linalg::inv(&s), 1e-12);
        }

        // 2-D inputs: the result keeps the input shape under either order.
        let m_row = rt::asarray((UNIT.to_vec(), [2, 2].c(), &row_device));
        let m_col = rt::asarray((vec![1.0_f64, 0.0, 1.0, 1.0], [2, 2].f(), &col_device));
        println!("row-major 2-D inverse:\n{}", rt::linalg::inv(&m_row));
        assert_eq!(format!("{}", rt::linalg::inv(&m_row)), "[[ 1 -1]\n [ 0 1]]");
        assert_eq!(format!("{}", rt::linalg::inv(&m_col)), "[[ 1 -1]\n [ 0 1]]");
    }

    #[test]
    fn doc_inv_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((UNIT.to_vec(), [2, 2].c(), &device));
        let expected = rt::asarray((UNIT_INV.to_vec(), [2, 2].c(), &device));
        let eye = rt::asarray((EYE.to_vec(), [2, 2].c(), &device));
        let before = a.to_owned();

        // read-only input: fresh output, input untouched
        let out = rt::linalg::inv(&a);
        println!("read-only:\n{out}");
        assert_eq!(format!("{out}"), "[[ 1 -1]\n [ 0 1]]");
        assert_ne!(out.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(a.view(), &before, 0.0);
        assert_allclose!(&a % &out, &eye, 1e-12);

        let out_v = rt::linalg::inv(a.view());
        assert_ne!(out_v.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(out_v, &expected, 0.0);

        // mutable input whose layout matches the device order: inverted in
        // place; the returned tensor aliases the input storage.
        let mut b = a.to_owned();
        let b_ptr = b.storage().as_ptr();
        let out_mut = rt::linalg::inv(b.view_mut());
        assert_eq!(out_mut.storage().as_ptr(), b_ptr);
        println!("mutable in-place:\n{out_mut}");
        assert_eq!(format!("{out_mut}"), "[[ 1 -1]\n [ 0 1]]");
        drop(out_mut);
        assert_eq!(format!("{b}"), "[[ 1 -1]\n [ 0 1]]");

        // mutable input of the other layout: inverted in a work buffer that is
        // written back; the returned view aliases the input storage.
        let mut b_off = rt::asarray((vec![1.0_f64, 0.0, 1.0, 1.0], [2, 2].f(), &device));
        println!("off-order before:\n{b_off}");
        assert_eq!(format!("{b_off}"), "[[ 1 1]\n [ 0 1]]");
        let b_off_ptr = b_off.storage().as_ptr();
        let out_off = rt::linalg::inv(b_off.view_mut());
        assert_eq!(out_off.storage().as_ptr(), b_off_ptr);
        assert_allclose!(out_off, &expected, 0.0);
        drop(out_off);
        println!("off-order after:\n{b_off}");
        assert_eq!(format!("{b_off}"), "[[ 1 -1]\n [ 0 1]]");

        // strided mutable view: inverted in place (the leading dimension covers
        // the gap); the padding column is untouched.
        let mut parent = rt::asarray((vec![1.0_f64, 1.0, 9.0, 0.0, 1.0, 9.0], [2, 3].c(), &device));
        let parent_ptr = parent.storage().as_ptr();
        let out_s = rt::linalg::inv(parent.i_mut((.., ..2)));
        assert_eq!(out_s.storage().as_ptr(), parent_ptr);
        assert_allclose!(out_s, &expected, 0.0);
        drop(out_s);
        println!("strided parent after:\n{parent}");
        assert_eq!(format!("{parent}"), "[[ 1 -1 9]\n [ 0 1 9]]");

        // immutable strided view: fresh output, parent untouched
        let parent2 = rt::asarray((vec![1.0_f64, 1.0, 9.0, 0.0, 1.0, 9.0], [2, 3].c(), &device));
        let parent2_ref = parent2.to_owned();
        let out_sv = rt::linalg::inv(parent2.i((.., ..2)));
        assert_eq!(format!("{out_sv}"), "[[ 1 -1]\n [ 0 1]]");
        assert_ne!(out_sv.storage().as_ptr(), parent2.storage().as_ptr());
        assert_allclose!(parent2.view(), &parent2_ref, 0.0);

        // owned input: consumed and inverted in place (same storage)
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let out_owned = rt::linalg::inv(owned);
        assert_eq!(out_owned.storage().as_ptr(), owned_ptr);
        println!("owned:\n{out_owned}");
        assert_eq!(format!("{out_owned}"), "[[ 1 -1]\n [ 0 1]]");
    }

    #[test]
    fn doc_inv_signed_zero_openblas() {
        // OpenBLAS (GETRI) can return signed zeros in the off-diagonal entries
        // of a diagonal inverse; Faer prints plain zeros.
        let device = DeviceOpenBLAS::default();
        let d = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let inv_d = rt::linalg::inv(&d);
        println!("OpenBLAS inv(diag(2, 4)):\n{inv_d}");
        assert_eq!(format!("{inv_d}"), "[[ 0.5 -0]\n [ 0 0.25]]");

        let mut fdev = DeviceFaer::default();
        fdev.set_default_order(RowMajor);
        let d_f = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &fdev));
        let inv_df = rt::linalg::inv(&d_f);
        println!("Faer inv(diag(2, 4)):\n{inv_df}");
        assert_eq!(format!("{inv_df}"), "[[ 0.5 0]\n [ 0 0.25]]");
    }

    #[test]
    fn doc_inv_orders_openblas() {
        // RowMajor stack: `[[1, 1], [0, 1]]` and `diag(2, 2)`. OpenBLAS may
        // produce signed zeros in the off-diagonal entries of the diagonal
        // inverse, so the values are checked with `allclose` (not display
        // strings).
        let row_device = DeviceOpenBLAS::default();
        let row_data = vec![1.0_f64, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let stack_row = rt::asarray((row_data, [2, 2, 2].c(), &row_device));
        let inv_row = rt::linalg::inv(&stack_row);
        let expected_row = rt::asarray((vec![1.0_f64, -1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5], [2, 2, 2].c(), &row_device));
        assert_allclose!(inv_row, &expected_row, 1e-12);
        println!("OpenBLAS row-major inverse shape: {:?}", inv_row.shape());
        assert_eq!(format!("{:?}", inv_row.shape()), "[2, 2, 2]");
        let eye_row = rt::asarray((EYE.to_vec(), [2, 2].c(), &row_device));
        for k in 0..2 {
            let s = stack_row.i((k, .., ..));
            let inv_s = inv_row.i((k, .., ..));
            assert_allclose!(&s % &inv_s, &eye_row, 1e-12);
            assert_allclose!(inv_s, rt::linalg::inv(&s), 1e-12);
        }

        // ColMajor stack: the same two matrices in shape [2, 2, 2] F order.
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let col_data = vec![1.0_f64, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let stack_col = rt::asarray((col_data, [2, 2, 2].f(), &col_device));
        let inv_col = rt::linalg::inv(&stack_col);
        let expected_col_data = vec![
            1.0_f64, 0.0, -1.0, 1.0, // [[1, 1], [0, 1]]^-1 in F order
            0.5, 0.0, 0.0, 0.5, // diag(2, 2)^-1 in F order
        ];
        let expected_col = rt::asarray((expected_col_data, [2, 2, 2].f(), &col_device));
        assert_allclose!(inv_col, &expected_col, 1e-12);
        println!("OpenBLAS column-major inverse shape: {:?}", inv_col.shape());
        assert_eq!(format!("{:?}", inv_col.shape()), "[2, 2, 2]");
        let eye_col = rt::asarray((EYE.to_vec(), [2, 2].f(), &col_device));
        for k in 0..2 {
            let s = stack_col.i((.., .., k));
            let inv_s = inv_col.i((.., .., k));
            assert_allclose!(&s % &inv_s, &eye_col, 1e-12);
            assert_allclose!(inv_s, rt::linalg::inv(&s), 1e-12);
        }
    }

    #[test]
    fn doc_inv_singular_devices() {
        // Faer uses an SVD-based solver, which does not reject a singular
        // matrix: `inv_f` returns Ok with non-finite entries.
        let mut fdev = DeviceFaer::default();
        fdev.set_default_order(RowMajor);
        for (label, data) in [
            ("[[1, 2], [2, 4]]", vec![1.0_f64, 2.0, 2.0, 4.0]),
            ("zero", vec![0.0_f64; 4]),
            ("[[2, 1], [0, 0]]", vec![2.0_f64, 1.0, 0.0, 0.0]),
        ] {
            let a = rt::asarray((data, [2, 2].c(), &fdev));
            let result = rt::linalg::inv_f(a.view());
            println!("Faer singular {label}: is_ok={}", result.is_ok());
            let x = result.expect("Faer inv_f returns Ok for a singular input");
            let vals =
                [x.i((0, 0)).to_scalar(), x.i((0, 1)).to_scalar(), x.i((1, 0)).to_scalar(), x.i((1, 1)).to_scalar()];
            assert!(
                vals.iter().all(|v| !v.is_finite()),
                "Faer singular {label}: expected non-finite inverse entries, got {vals:?}"
            );
        }

        // OpenBLAS: the GETRF factorization reports the zero pivot as
        // `InvalidValue`.
        let odev = DeviceOpenBLAS::default();
        for (label, data) in [
            ("[[1, 2], [2, 4]]", vec![1.0_f64, 2.0, 2.0, 4.0]),
            ("zero", vec![0.0_f64; 4]),
            ("[[2, 1], [0, 0]]", vec![2.0_f64, 1.0, 0.0, 0.0]),
        ] {
            let a = rt::asarray((data, [2, 2].c(), &odev));
            let err = rt::linalg::inv_f(a.view()).map(|_| ()).unwrap_err();
            println!("OpenBLAS singular {label}: {err}");
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        }
    }

    #[test]
    fn doc_inv_refusals() {
        let mut fdev = DeviceFaer::default();
        fdev.set_default_order(RowMajor);
        let ns = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &fdev));
        let err = rt::linalg::inv_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &fdev));
        let err = rt::linalg::inv_f(vector.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &fdev));
        let err = rt::linalg::inv_f(scalar.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let ns_stack = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &fdev));
        let err = rt::linalg::inv_f(ns_stack.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        let odev = DeviceOpenBLAS::default();
        let ns = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &odev));
        let err = rt::linalg::inv_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &odev));
        let err = rt::linalg::inv_f(vector.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &odev));
        let err = rt::linalg::inv_f(scalar.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let ns_stack = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &odev));
        let err = rt::linalg::inv_f(ns_stack.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }

    #[test]
    fn doc_inv_paired_orders_faer() {
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        // three invertible 2x2 matrices, column-major in shape [2, 2, 3]
        let data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
        let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
        let inv = rt::linalg::inv(&a_col);
        let text = format!("{:?} {:?}", inv.shape(), inv.i((.., .., 0)).shape());
        println!("{text}");
        assert_eq!(text, "[2, 2, 3] [2, 2]");
        // the same shape under RowMajor is one 2x3 matrix, which is not square
        let ns = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
        let err = rt::linalg::inv_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }
}
