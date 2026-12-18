//! `doc_draft` twins for the [`matrix_power`](rstsr_linalg_traits::traits_def::matrix_power)
//! anchor docstring (`src/docs/matrix_power.md`).
//!
//! Every displayed output of that docstring originates here: the tests print
//! the value and assert the exact `Display` string, and numerical results are
//! checked with shape-checked `rt::allclose` and repeated products.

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

/// Upper unitriangular `[[1, 1], [0, 1]]`; `a^n = [[1, n], [0, 1]]` for every
/// integer `n`, exact on both Faer and OpenBLAS.
const UNIT: [f64; 4] = [1.0, 1.0, 0.0, 1.0];
const EYE: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

/// `A^n` for nonnegative `n` by repeated multiplication (2x2 only).
macro_rules! repeated_product {
    ($a:expr, $n:expr, $device:expr) => {{
        let a = &$a;
        let mut p = rt::asarray((EYE.to_vec(), [2, 2].c(), $device));
        for _ in 0..$n {
            p = &p % a;
        }
        p
    }};
}

mod doc_matrix_power {
    use super::*;

    #[test]
    fn doc_matrix_power_basic_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((UNIT.to_vec(), [2, 2].c(), &device));

        // n = 0: identity in the input dtype
        let p0 = rt::linalg::matrix_power((&a, 0));
        println!("n = 0:\n{p0}");
        assert_eq!(format!("{p0}"), "[[ 1 0]\n [ 0 1]]");

        // n = 10: binary exponentiation; the exponent is `isize`
        let n: isize = 10;
        let p10 = rt::linalg::matrix_power((&a, n));
        println!("n = 10:\n{p10}");
        assert_eq!(format!("{p10}"), "[[ 1 10]\n [ 0 1]]");
        println!("{:?}", p10.shape());
        assert_eq!(format!("{:?}", p10.shape()), "[2, 2]");

        // n = -2: invert once, then raise to |n|
        let p_neg2 = rt::linalg::matrix_power((&a, -2));
        println!("n = -2:\n{p_neg2}");
        assert_eq!(format!("{p_neg2}"), "[[ 1 -2]\n [ 0 1]]");

        // every exponent on this matrix has the closed form `[[1, n], [0, 1]]`;
        // nonnegative powers are also checked against a repeated product, and
        // negative powers against the matching positive power.
        let eye = rt::asarray((EYE.to_vec(), [2, 2].c(), &device));
        for n in [-10isize, -5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 10] {
            let p = rt::linalg::matrix_power((&a, n));
            let expected = rt::asarray((vec![1.0_f64, n as f64, 0.0, 1.0], [2, 2].c(), &device));
            assert_allclose!(p, &expected, 1e-12);
            if n >= 0 {
                let repeated = repeated_product!(a, n as usize, &device);
                assert_allclose!(p, repeated, 1e-12);
            } else {
                let pos = rt::linalg::matrix_power((&a, -n));
                assert_allclose!(&p % &pos, &eye, 1e-12);
            }
        }

        // view and fallible spellings
        let p_view = rt::linalg::matrix_power((a.view(), 2));
        assert_eq!(format!("{p_view}"), "[[ 1 2]\n [ 0 1]]");
        let p_f = rt::linalg::matrix_power_f((&a, 10)).unwrap();
        println!("fallible n = 10:\n{p_f}");
        assert_eq!(format!("{p_f}"), "[[ 1 10]\n [ 0 1]]");
    }

    #[test]
    fn doc_matrix_power_large_exponent_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // `[[1, 1], [1, 2]]` has Fibonacci powers.
        let fib = rt::asarray((vec![1.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        let n: isize = 10;
        let p10 = rt::linalg::matrix_power((&fib, n));
        println!("Fibonacci matrix^10:\n{p10}");
        assert_eq!(format!("{p10}"), "[[ 4181 6765]\n [ 6765 10946]]");
        let repeated10 = repeated_product!(fib, 10, &device);
        assert_allclose!(p10, &repeated10, 1e-12);

        for (n, expected) in [
            (0isize, [1.0, 0.0, 0.0, 1.0]),
            (1, [1.0, 1.0, 1.0, 2.0]),
            (2, [2.0, 3.0, 3.0, 5.0]),
            (3, [5.0, 8.0, 8.0, 13.0]),
            (4, [13.0, 21.0, 21.0, 34.0]),
            (5, [34.0, 55.0, 55.0, 89.0]),
            (10, [4181.0, 6765.0, 6765.0, 10946.0]),
        ] {
            let p = rt::linalg::matrix_power((&fib, n));
            let expected = rt::asarray((expected.to_vec(), [2, 2].c(), &device));
            assert_allclose!(p, &expected, 1e-12);
            let repeated = repeated_product!(fib, n as usize, &device);
            assert_allclose!(&p, &repeated, 1e-12);
        }

        // Negative exponents on Faer go through the SVD-based inverse and may
        // round: the inverse powers of `fib` are exact integers mathematically,
        // but the displayed output carries last-bit noise.
        let eye = rt::asarray((EYE.to_vec(), [2, 2].c(), &device));
        let p_neg1 = rt::linalg::matrix_power((&fib, -1));
        let p_neg2 = rt::linalg::matrix_power((&fib, -2));
        let e_neg1 = rt::asarray((vec![2.0_f64, -1.0, -1.0, 1.0], [2, 2].c(), &device));
        let e_neg2 = rt::asarray((vec![5.0_f64, -3.0, -3.0, 2.0], [2, 2].c(), &device));
        assert_allclose!(p_neg1, &e_neg1, 1e-11);
        assert_allclose!(p_neg2, &e_neg2, 1e-11);
        let p2 = rt::linalg::matrix_power((&fib, 2));
        assert_allclose!(&p_neg2 % &p2, &eye, 1e-12);
        assert_ne!(
            format!("{p_neg2}"),
            "[[ 5 -3]\n [ -3 2]]",
            "Faer's negative power became exact; re-check the docstring note"
        );

        // A diagonal matrix has an exact inverse on Faer.
        let diag = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let p_diag_neg = rt::linalg::matrix_power((&diag, -1));
        println!("diag(2, 4)^-1:\n{p_diag_neg}");
        assert_eq!(format!("{p_diag_neg}"), "[[ 0.5 0]\n [ 0 0.25]]");
    }

    #[test]
    fn doc_matrix_power_negative_openblas() {
        // OpenBLAS (LAPACK GETRF/GETRI) returns the integer inverse powers of
        // the Fibonacci matrix exactly, unlike Faer's SVD-based inverse.
        let device = DeviceOpenBLAS::default();
        let fib = rt::asarray((vec![1.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let p_neg1 = rt::linalg::matrix_power((&fib, -1));
        println!("OpenBLAS Fibonacci matrix^-1:\n{p_neg1}");
        assert_eq!(format!("{p_neg1}"), "[[ 2 -1]\n [ -1 1]]");
        let p_neg2 = rt::linalg::matrix_power((&fib, -2));
        println!("OpenBLAS Fibonacci matrix^-2:\n{p_neg2}");
        assert_eq!(format!("{p_neg2}"), "[[ 5 -3]\n [ -3 2]]");

        let eye = rt::asarray((EYE.to_vec(), [2, 2].c(), &device));
        let p2 = rt::linalg::matrix_power((&fib, 2));
        assert_allclose!(&p_neg1 % &fib, &eye, 1e-12);
        assert_allclose!(&p_neg2 % &p2, &eye, 1e-12);

        // Diagonal negative powers may carry signed zeros in the off-diagonal
        // entries; compare numerically, and record the display separately.
        let diag = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let p_diag_neg = rt::linalg::matrix_power((&diag, -1));
        println!("OpenBLAS diag(2, 4)^-1:\n{p_diag_neg}");
        assert_eq!(format!("{p_diag_neg}"), "[[ 0.5 -0]\n [ 0 0.25]]");
        let expected = rt::asarray((vec![0.5_f64, 0.0, 0.0, 0.25], [2, 2].c(), &device));
        assert_allclose!(p_diag_neg, &expected, 1e-12);
    }

    #[test]
    fn doc_matrix_power_orders_faer() {
        // RowMajor: matrix axes are the trailing two, the batch leads. The two
        // matrices are `[[1, 1], [0, 1]]` and `diag(2, 2)`.
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let row_data = vec![1.0_f64, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let stack_row = rt::asarray((row_data, [2, 2, 2].c(), &row_device));

        let p2_row = rt::linalg::matrix_power((&stack_row, 2));
        println!("row-major stack n = 2:\n{p2_row}");
        assert_eq!(format!("{p2_row}"), "[[[ 1 2]\n  [ 0 1]]\n\n [[ 4 0]\n  [ 0 4]]]");
        println!("{:?}", p2_row.shape());
        assert_eq!(format!("{:?}", p2_row.shape()), "[2, 2, 2]");
        let p0_row = rt::linalg::matrix_power((&stack_row, 0));
        println!("row-major stack n = 0:\n{p0_row}");
        assert_eq!(format!("{p0_row}"), "[[[ 1 0]\n  [ 0 1]]\n\n [[ 1 0]\n  [ 0 1]]]");
        let pn_row = rt::linalg::matrix_power((&stack_row, -1));
        println!("row-major stack n = -1:\n{pn_row}");
        assert_eq!(format!("{pn_row}"), "[[[ 1 -1]\n  [ 0 1]]\n\n [[ 0.5 0]\n  [ 0 0.5]]]");
        for k in 0..2 {
            let s = stack_row.i((k, .., ..));
            let p = rt::linalg::matrix_power((&s, 2));
            assert_allclose!(p2_row.i((k, .., ..)), p, 1e-12);
            assert_allclose!(p0_row.i((k, .., ..)), rt::asarray((EYE.to_vec(), [2, 2].c(), &row_device)), 1e-12);
            assert_allclose!(
                &stack_row.i((k, .., ..)) % &pn_row.i((k, .., ..)),
                rt::asarray((EYE.to_vec(), [2, 2].c(), &row_device)),
                1e-12
            );
        }

        // ColMajor: matrix axes are the leading two, the batch trails. The same
        // two matrices are stored in shape [2, 2, 2] in F order.
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let col_data = vec![1.0_f64, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let stack_col = rt::asarray((col_data, [2, 2, 2].f(), &col_device));
        let p2_col = rt::linalg::matrix_power((&stack_col, 2));
        println!("column-major stack n = 2:\n{p2_col}");
        assert_eq!(format!("{p2_col}"), "[[[ 1 4]\n  [ 2 0]]\n\n [[ 0 0]\n  [ 1 4]]]");
        println!("{:?}", p2_col.shape());
        assert_eq!(format!("{:?}", p2_col.shape()), "[2, 2, 2]");
        let p0_col = rt::linalg::matrix_power((&stack_col, 0));
        println!("column-major stack n = 0:\n{p0_col}");
        assert_eq!(format!("{p0_col}"), "[[[ 1 1]\n  [ 0 0]]\n\n [[ 0 0]\n  [ 1 1]]]");
        let pn_col = rt::linalg::matrix_power((&stack_col, -1));
        println!("column-major stack n = -1:\n{pn_col}");
        assert_eq!(format!("{pn_col}"), "[[[ 1 0.5]\n  [ -1 0]]\n\n [[ 0 0]\n  [ 1 0.5]]]");
        for k in 0..2 {
            let s = stack_col.i((.., .., k));
            let p = rt::linalg::matrix_power((&s, 2));
            assert_allclose!(p2_col.i((.., .., k)), p, 1e-12);
            assert_allclose!(p0_col.i((.., .., k)), rt::asarray((EYE.to_vec(), [2, 2].f(), &col_device)), 1e-12);
            assert_allclose!(
                &stack_col.i((.., .., k)) % &pn_col.i((.., .., k)),
                rt::asarray((EYE.to_vec(), [2, 2].f(), &col_device)),
                1e-12
            );
        }
    }

    #[test]
    fn doc_matrix_power_ownership_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((UNIT.to_vec(), [2, 2].c(), &device));
        let a_ref = a.to_owned();
        let a_ptr = a.storage().as_ptr();
        let eye = rt::asarray((EYE.to_vec(), [2, 2].c(), &device));

        // read-only `&a` and a view: inputs untouched, outputs fresh
        let p_ref = rt::linalg::matrix_power((&a, 2));
        let p_view = rt::linalg::matrix_power((a.view(), 2));
        assert_eq!(format!("{p_ref}"), "[[ 1 2]\n [ 0 1]]");
        assert_eq!(format!("{p_view}"), "[[ 1 2]\n [ 0 1]]");
        assert_ne!(p_ref.storage().as_ptr(), a_ptr);
        assert_ne!(p_view.storage().as_ptr(), a_ptr);
        assert_allclose!(a.view(), &a_ref, 0.0);

        // owned input: consumed, output freshly allocated for every exponent
        // (including n = 1, which returns a copy rather than the input)
        for (n, expected) in [
            (0isize, "[[ 1 0]\n [ 0 1]]"),
            (1, "[[ 1 1]\n [ 0 1]]"),
            (2, "[[ 1 2]\n [ 0 1]]"),
            (-2, "[[ 1 -2]\n [ 0 1]]"),
        ] {
            let owned = a.to_owned();
            let owned_ptr = owned.storage().as_ptr();
            let p = rt::linalg::matrix_power((owned, n));
            println!("Faer owned n = {n}:\n{p}");
            assert_eq!(format!("{p}"), expected);
            assert_ne!(p.storage().as_ptr(), owned_ptr, "Faer owned n = {n} should allocate a fresh result");
            let inverse_power = rt::linalg::matrix_power((&a, -n));
            assert_allclose!(&p % &inverse_power, &eye, 1e-12);
        }

        // a strided view is accepted; the parent stays untouched
        let parent = rt::asarray((vec![1.0_f64, 1.0, 9.0, 0.0, 1.0, 9.0], [2, 3].c(), &device));
        let parent_ref = parent.to_owned();
        let p_strided = rt::linalg::matrix_power((parent.i((.., ..2)), 2));
        println!("Faer strided view:\n{p_strided}");
        assert_eq!(format!("{p_strided}"), "[[ 1 2]\n [ 0 1]]");
        assert_allclose!(parent.view(), &parent_ref, 0.0);

        // Faer has no mutable-input impl for `matrix_power`.
    }

    #[test]
    fn doc_matrix_power_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((UNIT.to_vec(), [2, 2].c(), &device));
        let before = a.to_owned();
        let a_ptr = a.storage().as_ptr();

        // read-only input: fresh output, input untouched
        let out = rt::linalg::matrix_power((&a, 10));
        println!("read-only n = 10:\n{out}");
        assert_eq!(format!("{out}"), "[[ 1 10]\n [ 0 1]]");
        assert_ne!(out.storage().as_ptr(), a_ptr);
        assert_allclose!(a.view(), &before, 0.0);
        let out_v = rt::linalg::matrix_power((a.view(), 2));
        assert_ne!(out_v.storage().as_ptr(), a_ptr);
        assert_eq!(format!("{out_v}"), "[[ 1 2]\n [ 0 1]]");

        // mutable input whose layout matches the device order: raised in place;
        // the returned view aliases the input storage.
        let mut b = a.to_owned();
        let b_ptr = b.storage().as_ptr();
        let out_mut = rt::linalg::matrix_power((b.view_mut(), 10));
        assert_eq!(out_mut.storage().as_ptr(), b_ptr);
        println!("mutable in-place n = 10:\n{out_mut}");
        assert_eq!(format!("{out_mut}"), "[[ 1 10]\n [ 0 1]]");
        drop(out_mut);
        assert_eq!(format!("{b}"), "[[ 1 10]\n [ 0 1]]");

        // a mutable input with a negative exponent: inverted in place, then
        // raised; still the input storage.
        let mut b_neg = a.to_owned();
        let b_neg_ptr = b_neg.storage().as_ptr();
        let out_neg = rt::linalg::matrix_power((b_neg.view_mut(), -2));
        assert_eq!(out_neg.storage().as_ptr(), b_neg_ptr);
        println!("mutable in-place n = -2:\n{out_neg}");
        assert_eq!(format!("{out_neg}"), "[[ 1 -2]\n [ 0 1]]");
        drop(out_neg);
        assert_eq!(format!("{b_neg}"), "[[ 1 -2]\n [ 0 1]]");

        // mutable input of the other layout: raised in a work buffer that is
        // written back; the returned view aliases the input storage.
        let mut b_off = rt::asarray((vec![1.0_f64, 0.0, 1.0, 1.0], [2, 2].f(), &device));
        println!("off-order before:\n{b_off}");
        assert_eq!(format!("{b_off}"), "[[ 1 1]\n [ 0 1]]");
        let b_off_ptr = b_off.storage().as_ptr();
        let out_off = rt::linalg::matrix_power((b_off.view_mut(), 2));
        assert_eq!(out_off.storage().as_ptr(), b_off_ptr);
        let unit_sq = rt::asarray((vec![1.0_f64, 2.0, 0.0, 1.0], [2, 2].c(), &device));
        assert_allclose!(out_off, &unit_sq, 0.0);
        drop(out_off);
        println!("off-order after:\n{b_off}");
        assert_eq!(format!("{b_off}"), "[[ 1 2]\n [ 0 1]]");

        // strided mutable view: raised in place, padding untouched
        let mut parent = rt::asarray((vec![1.0_f64, 1.0, 9.0, 0.0, 1.0, 9.0], [2, 3].c(), &device));
        let parent_ptr = parent.storage().as_ptr();
        let out_s = rt::linalg::matrix_power((parent.i_mut((.., ..2)), 2));
        assert_eq!(out_s.storage().as_ptr(), parent_ptr);
        assert_allclose!(out_s, &unit_sq, 0.0);
        drop(out_s);
        println!("strided parent after:\n{parent}");
        assert_eq!(format!("{parent}"), "[[ 1 2 9]\n [ 0 1 9]]");

        // immutable strided view: fresh output, parent untouched
        let parent2 = rt::asarray((vec![1.0_f64, 1.0, 9.0, 0.0, 1.0, 9.0], [2, 3].c(), &device));
        let parent2_ref = parent2.to_owned();
        let out_sv = rt::linalg::matrix_power((parent2.i((.., ..2)), 2));
        assert_eq!(format!("{out_sv}"), "[[ 1 2]\n [ 0 1]]");
        assert_ne!(out_sv.storage().as_ptr(), parent2.storage().as_ptr());
        assert_allclose!(parent2.view(), &parent2_ref, 0.0);

        // owned input: raised in place and returned (same storage)
        for (n, expected) in [
            (0isize, "[[ 1 0]\n [ 0 1]]"),
            (1, "[[ 1 1]\n [ 0 1]]"),
            (2, "[[ 1 2]\n [ 0 1]]"),
            (-2, "[[ 1 -2]\n [ 0 1]]"),
        ] {
            let owned = a.to_owned();
            let owned_ptr = owned.storage().as_ptr();
            let p = rt::linalg::matrix_power((owned, n));
            assert_eq!(p.storage().as_ptr(), owned_ptr, "OpenBLAS owned n = {n} should reuse the input storage");
            println!("OpenBLAS owned n = {n}:\n{p}");
            assert_eq!(format!("{p}"), expected);
        }
    }

    #[test]
    fn doc_matrix_power_orders_openblas() {
        // RowMajor stack: `[[1, 1], [0, 1]]` and `diag(2, 2)`. All values are
        // checked with `allclose` so signed zeros in the diagonal inverse do
        // not make the test layout-dependent.
        let row_device = DeviceOpenBLAS::default();
        let row_data = vec![1.0_f64, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let stack_row = rt::asarray((row_data, [2, 2, 2].c(), &row_device));
        let p2_row = rt::linalg::matrix_power((&stack_row, 2));
        let expected2_row = rt::asarray((vec![1.0_f64, 2.0, 0.0, 1.0, 4.0, 0.0, 0.0, 4.0], [2, 2, 2].c(), &row_device));
        assert_allclose!(p2_row, &expected2_row, 1e-12);
        println!("OpenBLAS row-major n = 2 shape: {:?}", p2_row.shape());
        assert_eq!(format!("{:?}", p2_row.shape()), "[2, 2, 2]");
        let eye_row = rt::asarray((EYE.to_vec(), [2, 2].c(), &row_device));
        let pn_row = rt::linalg::matrix_power((&stack_row, -1));
        let expected_neg_row =
            rt::asarray((vec![1.0_f64, -1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5], [2, 2, 2].c(), &row_device));
        assert_allclose!(pn_row, &expected_neg_row, 1e-12);
        for k in 0..2 {
            let s = stack_row.i((k, .., ..));
            let p0_s = rt::linalg::matrix_power((&s, 0));
            let p2_s = rt::linalg::matrix_power((&s, 2));
            let pn_s = rt::linalg::matrix_power((&s, -1));
            assert_allclose!(p0_s, &eye_row, 1e-12);
            assert_allclose!(p2_row.i((k, .., ..)), p2_s, 1e-12);
            assert_allclose!(pn_row.i((k, .., ..)), pn_s, 1e-12);
            assert_allclose!(&pn_s % &s, &eye_row, 1e-12);
            assert_allclose!(&p2_s % &pn_s, &s, 1e-12);
        }

        // ColMajor stack: the same two matrices in shape [2, 2, 2] F order.
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let col_data = vec![1.0_f64, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let stack_col = rt::asarray((col_data, [2, 2, 2].f(), &col_device));
        let p2_col = rt::linalg::matrix_power((&stack_col, 2));
        // M0^2 = [[1, 2], [0, 1]] (F: 1, 0, 2, 1); M1^2 = 4 I (F: 4, 0, 0, 4)
        let expected2_col = rt::asarray((vec![1.0_f64, 0.0, 2.0, 1.0, 4.0, 0.0, 0.0, 4.0], [2, 2, 2].f(), &col_device));
        assert_allclose!(p2_col, &expected2_col, 1e-12);
        println!("OpenBLAS column-major n = 2 shape: {:?}", p2_col.shape());
        assert_eq!(format!("{:?}", p2_col.shape()), "[2, 2, 2]");
        let eye_col = rt::asarray((EYE.to_vec(), [2, 2].f(), &col_device));
        let pn_col = rt::linalg::matrix_power((&stack_col, -1));
        // M0^-1 = [[1, -1], [0, 1]] (F: 1, 0, -1, 1); M1^-1 = 0.5 I (F: .5, 0, 0, .5)
        let expected_neg_col =
            rt::asarray((vec![1.0_f64, 0.0, -1.0, 1.0, 0.5, 0.0, 0.0, 0.5], [2, 2, 2].f(), &col_device));
        assert_allclose!(pn_col, &expected_neg_col, 1e-12);
        for k in 0..2 {
            let s = stack_col.i((.., .., k));
            let p0_s = rt::linalg::matrix_power((&s, 0));
            let p2_s = rt::linalg::matrix_power((&s, 2));
            let pn_s = rt::linalg::matrix_power((&s, -1));
            assert_allclose!(p0_s, &eye_col, 1e-12);
            assert_allclose!(p2_col.i((.., .., k)), p2_s, 1e-12);
            assert_allclose!(pn_col.i((.., .., k)), pn_s, 1e-12);
            assert_allclose!(&pn_s % &s, &eye_col, 1e-12);
            assert_allclose!(&p2_s % &pn_s, &s, 1e-12);
        }
    }

    #[test]
    fn doc_matrix_power_singular_devices() {
        // The singular matrix `[[1, 2], [2, 4]]`: nonnegative powers succeed on
        // both devices; negative powers fail on OpenBLAS and return non-finite
        // entries on Faer.
        let sing = [1.0_f64, 2.0, 2.0, 4.0];

        let mut fdev = DeviceFaer::default();
        fdev.set_default_order(RowMajor);
        let a_f = rt::asarray((sing.to_vec(), [2, 2].c(), &fdev));
        let p0_f = rt::linalg::matrix_power((&a_f, 0));
        println!("Faer singular n = 0:\n{p0_f}");
        assert_eq!(format!("{p0_f}"), "[[ 1 0]\n [ 0 1]]");
        assert_allclose!(rt::linalg::matrix_power((&a_f, 1)), &a_f, 0.0);
        let p2_f = rt::linalg::matrix_power((&a_f, 2));
        println!("Faer singular n = 2:\n{p2_f}");
        assert_eq!(format!("{p2_f}"), "[[ 5 10]\n [ 10 20]]");
        for n in [-1isize, -2] {
            let result = rt::linalg::matrix_power_f((a_f.view(), n));
            println!("Faer singular n = {n}: is_ok={}", result.is_ok());
            let x = result.expect("Faer matrix_power_f returns Ok for a negative power of a singular matrix");
            let vals =
                [x.i((0, 0)).to_scalar(), x.i((0, 1)).to_scalar(), x.i((1, 0)).to_scalar(), x.i((1, 1)).to_scalar()];
            assert!(
                vals.iter().all(|v| !v.is_finite()),
                "Faer singular n = {n}: expected non-finite entries, got {vals:?}"
            );
        }

        let odev = DeviceOpenBLAS::default();
        let a_o = rt::asarray((sing.to_vec(), [2, 2].c(), &odev));
        let p0_o = rt::linalg::matrix_power((&a_o, 0));
        println!("OpenBLAS singular n = 0:\n{p0_o}");
        assert_eq!(format!("{p0_o}"), "[[ 1 0]\n [ 0 1]]");
        assert_allclose!(rt::linalg::matrix_power((&a_o, 1)), &a_o, 0.0);
        let p2_o = rt::linalg::matrix_power((&a_o, 2));
        println!("OpenBLAS singular n = 2:\n{p2_o}");
        assert_eq!(format!("{p2_o}"), "[[ 5 10]\n [ 10 20]]");
        for n in [-1isize, -2] {
            let err = rt::linalg::matrix_power_f((a_o.view(), n)).map(|_| ()).unwrap_err();
            println!("OpenBLAS singular n = {n}: {err}");
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        }
    }

    #[test]
    fn doc_matrix_power_complex_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let ci = num::Complex::new;
        let a = rt::asarray((vec![ci(0.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(2.0, 0.0)], [2, 2].c(), &device));
        let p = rt::linalg::matrix_power((&a, 2));
        println!("complex diag(i, 2)^2:\n{p}");
        assert_eq!(format!("{p}"), "[[ -1+0i 0+0i]\n [ 0+0i 4+0i]]");
        assert_eq!(format!("{:?}", p.shape()), "[2, 2]");
        let expected =
            rt::asarray((vec![ci(-1.0, 0.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(4.0, 0.0)], [2, 2].c(), &device));
        assert_allclose!(p, &expected, 0.0);
        assert_allclose!(p, &a % &a, 0.0);
    }

    #[test]
    fn doc_matrix_power_refusals() {
        let mut fdev = DeviceFaer::default();
        fdev.set_default_order(RowMajor);
        let ns = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &fdev));
        for n in [0isize, 2] {
            let err = rt::linalg::matrix_power_f((ns.view(), n)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        }
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &fdev));
        let err = rt::linalg::matrix_power_f((vector.view(), 0)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &fdev));
        let err = rt::linalg::matrix_power_f((scalar.view(), 0)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let ns_stack = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &fdev));
        let err = rt::linalg::matrix_power_f((ns_stack.view(), 2)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        let odev = DeviceOpenBLAS::default();
        let ns = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &odev));
        for n in [0isize, 2] {
            let err = rt::linalg::matrix_power_f((ns.view(), n)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        }
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &odev));
        let err = rt::linalg::matrix_power_f((vector.view(), 0)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &odev));
        let err = rt::linalg::matrix_power_f((scalar.view(), 0)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let ns_stack = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &odev));
        let err = rt::linalg::matrix_power_f((ns_stack.view(), 2)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }

    #[test]
    fn doc_matrix_power_paired_orders_faer() {
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        // three 2x2 matrices, column-major in shape [2, 2, 3]
        let data = vec![1.0_f64, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 1.0];
        let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
        let p_col = rt::linalg::matrix_power((&a_col, 0));
        let shape_text = format!("{:?}", p_col.shape());
        println!("{shape_text}");
        assert_eq!(shape_text, "[2, 2, 3]");
        let slice = p_col.i((.., .., 0));
        println!("{slice}");
        assert_eq!(format!("{slice}"), "[[ 1 0]\n [ 0 1]]");
        // the same shape under RowMajor is one 2x3 matrix, which is not square
        let ns = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
        let err = rt::linalg::matrix_power_f((ns.view(), 0)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }
}
