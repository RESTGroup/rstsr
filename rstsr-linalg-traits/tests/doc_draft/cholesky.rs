//! `doc_draft` twins for the [`cholesky`](rstsr_linalg_traits::traits_def::cholesky)
//! anchor docstring.
//!
//! Every displayed output of the docstring originates here: the tests print
//! the value and assert the exact `Display` string, and numerical results are
//! checked with shape-checked `rt::allclose` and factor reconstruction.

use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `rt::allclose`.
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

/// `A = [[4, 2, 0], [2, 5, 2], [0, 2, 5]] = L Lᵀ` with integer `L`.
const SPD3: [f64; 9] = [4.0, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0];
const L3: [f64; 9] = [2.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0];
const U3: [f64; 9] = [2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0];
/// A second exact SPD matrix: `diag(9, 4, 1)` with factor `diag(3, 2, 1)`.
const SPD3B: [f64; 9] = [9.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0];
const L3B: [f64; 9] = [3.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0];

/// Column-major flattening of one 3x3 matrix.
fn col_flat3(m: &[f64; 9]) -> Vec<f64> {
    (0..3).flat_map(|j| (0..3).map(move |i| m[i * 3 + j])).collect()
}

mod doc_cholesky {
    use super::*;

    #[test]
    fn doc_cholesky_standard_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((SPD3.to_vec(), [3, 3].c(), &device));

        // default (Lower under RowMajor): the integer factor `L`
        let l = rt::linalg::cholesky(&a);
        println!("lower factor:\n{l}");
        assert_eq!(format!("{l}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        println!("lower factor shape: {:?}", l.shape());
        assert_eq!(format!("{:?}", l.shape()), "[3, 3]");

        let u = rt::linalg::cholesky((&a, Upper));
        println!("upper factor:\n{u}");
        assert_eq!(format!("{u}"), "[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2]]");

        // invariants: `L Lᵀ = A` and `Uᵀ U = A`
        assert_allclose!(&l % &l.t(), &a, 1e-12);
        assert_allclose!(&u.t() % &u, &a, 1e-12);
        assert_allclose!(&l.t(), &u, 0.0);

        // a read-only Faer input is untouched and the output is fresh
        let a_ref = a.to_owned();
        assert_allclose!(&a, &a_ref, 0.0);
        assert_ne!(l.storage().as_ptr(), a.storage().as_ptr());

        // view, owned, and explicit-`None` spellings
        let l_view = rt::linalg::cholesky(a.view());
        assert_eq!(format!("{l_view}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        let l_none = rt::linalg::cholesky((&a, None));
        assert_eq!(format!("{l_none}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        let l_f = rt::linalg::cholesky_f(&a).unwrap();
        assert_eq!(format!("{l_f}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");

        // an owned Faer input is consumed and the output is freshly allocated
        let a_owned = a.to_owned();
        let owned_ptr = a_owned.storage().as_ptr();
        let l_owned = rt::linalg::cholesky(a_owned);
        assert_eq!(format!("{l_owned}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        assert_ne!(l_owned.storage().as_ptr(), owned_ptr);

        let u_owned = rt::linalg::cholesky((a.to_owned(), Upper));
        assert_eq!(format!("{u_owned}"), "[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2]]");
    }

    #[test]
    fn doc_cholesky_uplo_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // deliberately not symmetric: the two triangles define different matrices
        let a = rt::asarray((vec![4.0_f64, 6.0, 0.0, 25.0], [2, 2].c(), &device));

        // Lower reads `[[4, 0], [0, 25]]`; Upper reads `[[4, 6], [6, 25]]`
        let lower = rt::linalg::cholesky(&a);
        println!("lower factor:\n{lower}");
        assert_eq!(format!("{lower}"), "[[ 2 0]\n [ 0 5]]");
        let lower_explicit = rt::linalg::cholesky((&a, Lower));
        assert_eq!(format!("{lower_explicit}"), "[[ 2 0]\n [ 0 5]]");

        let upper = rt::linalg::cholesky((&a, Upper));
        println!("upper factor:\n{upper}");
        assert_eq!(format!("{upper}"), "[[ 2 3]\n [ 0 4]]");
        let upper_some = rt::linalg::cholesky((&a, Some(Upper)));
        assert_eq!(format!("{upper_some}"), "[[ 2 3]\n [ 0 4]]");

        let lower_def = rt::asarray((vec![4.0_f64, 0.0, 0.0, 25.0], [2, 2].c(), &device));
        let upper_def = rt::asarray((vec![4.0_f64, 6.0, 6.0, 25.0], [2, 2].c(), &device));
        assert_allclose!(&lower % &lower.t(), &lower_def, 1e-12);
        assert_allclose!(&upper.t() % &upper, &upper_def, 1e-12);
        // the full input is read-only and keeps its mixed triangles
        assert_allclose!(&a, &rt::asarray((vec![4.0_f64, 6.0, 0.0, 25.0], [2, 2].c(), &device)), 0.0);
    }

    #[test]
    fn doc_cholesky_default_uplo_faer() {
        // the default triangle follows the device order, not a fixed `Lower`
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let a_row = rt::asarray((SPD3.to_vec(), [3, 3].c(), &row_device));
        let row_default = rt::linalg::cholesky(&a_row);
        println!("row-major default factor:\n{row_default}");
        assert_eq!(format!("{row_default}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");

        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let a_col = rt::asarray((SPD3.to_vec(), [3, 3].c(), &col_device));
        let col_default = rt::linalg::cholesky(&a_col);
        println!("column-major default factor:\n{col_default}");
        assert_eq!(format!("{col_default}"), "[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2]]");
        let col_lower = rt::linalg::cholesky((&a_col, Lower));
        assert_eq!(format!("{col_lower}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
    }

    #[test]
    fn doc_cholesky_stack_orders_faer() {
        // row-major stack: shape `[batch, 3, 3]`, slot 0 is `SPD3`, slot 1 `SPD3B`
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut data_row = SPD3.to_vec();
        data_row.extend_from_slice(&SPD3B);
        let a_row = rt::asarray((data_row, [2, 3, 3].c(), &row_device));

        let c_row = rt::linalg::cholesky((&a_row, Lower));
        println!("row-major factor shape: {:?}", c_row.shape());
        assert_eq!(format!("{:?}", c_row.shape()), "[2, 3, 3]");
        println!("row-major slot 0:\n{}", c_row.i((0, .., ..)));
        assert_eq!(format!("{}", c_row.i((0, .., ..))), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        println!("row-major slot 1:\n{}", c_row.i((1, .., ..)));
        assert_eq!(format!("{}", c_row.i((1, .., ..))), "[[ 3 0 0]\n [ 0 2 0]\n [ 0 0 1]]");
        let l0 = rt::asarray((L3.to_vec(), [3, 3].c(), &row_device));
        let l1 = rt::asarray((L3B.to_vec(), [3, 3].c(), &row_device));
        let a0 = rt::asarray((SPD3.to_vec(), [3, 3].c(), &row_device));
        let a1 = rt::asarray((SPD3B.to_vec(), [3, 3].c(), &row_device));
        assert_allclose!(c_row.i((0, .., ..)), &l0, 0.0);
        assert_allclose!(c_row.i((1, .., ..)), &l1, 0.0);
        let l0_t = c_row.i((0, .., ..)).to_owned();
        let l1_t = c_row.i((1, .., ..)).to_owned();
        assert_allclose!(&l0_t % &l0_t.t(), &a0, 1e-12);
        assert_allclose!(&l1_t % &l1_t.t(), &a1, 1e-12);

        // column-major stack: shape `[3, 3, batch]`, matrix axes first
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let mut data_col = col_flat3(&SPD3);
        data_col.extend(col_flat3(&SPD3B));
        let a_col = rt::asarray((data_col, [3, 3, 2].f(), &col_device));

        let c_col = rt::linalg::cholesky((&a_col, Lower));
        println!("column-major factor shape: {:?}", c_col.shape());
        assert_eq!(format!("{:?}", c_col.shape()), "[3, 3, 2]");
        println!("column-major slot 0:\n{}", c_col.i((.., .., 0)));
        assert_eq!(format!("{}", c_col.i((.., .., 0))), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        println!("column-major slot 1:\n{}", c_col.i((.., .., 1)));
        assert_eq!(format!("{}", c_col.i((.., .., 1))), "[[ 3 0 0]\n [ 0 2 0]\n [ 0 0 1]]");
        let l0_col = rt::asarray((L3.to_vec(), [3, 3].c(), &col_device));
        let l1_col = rt::asarray((L3B.to_vec(), [3, 3].c(), &col_device));
        assert_allclose!(c_col.i((.., .., 0)), &l0_col, 0.0);
        assert_allclose!(c_col.i((.., .., 1)), &l1_col, 0.0);
        let l0_c = c_col.i((.., .., 0)).to_owned();
        let l1_c = c_col.i((.., .., 1)).to_owned();
        assert_allclose!(&l0_c % &l0_c.t(), &rt::asarray((SPD3.to_vec(), [3, 3].c(), &col_device)), 1e-12);
        assert_allclose!(&l1_c % &l1_c.t(), &rt::asarray((SPD3B.to_vec(), [3, 3].c(), &col_device)), 1e-12);
    }

    #[test]
    fn doc_cholesky_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SPD3.to_vec(), [3, 3].c(), &device));

        // read-only input: fresh result, input untouched, other triangle zeroed
        let l = rt::linalg::cholesky(&a);
        println!("read-only lower factor:\n{l}");
        assert_eq!(format!("{l}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        assert_ne!(l.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(&a, &rt::asarray((SPD3.to_vec(), [3, 3].c(), &device)), 0.0);

        // view, explicit flag, explicit None, fallible
        let l_view = rt::linalg::cholesky(a.view());
        assert_eq!(format!("{l_view}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        let l_none = rt::linalg::cholesky((&a, None));
        assert_eq!(format!("{l_none}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        let u = rt::linalg::cholesky((&a, Upper));
        println!("read-only upper factor:\n{u}");
        assert_eq!(format!("{u}"), "[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2]]");
        let l_f = rt::linalg::cholesky_f(&a).unwrap();
        assert_eq!(format!("{l_f}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");

        // mutable view: factored in place; the returned tensor aliases the input
        let mut m = a.to_owned();
        let ptr = m.storage().as_ptr();
        let r = rt::linalg::cholesky(m.view_mut());
        assert_eq!(r.storage().as_ptr(), ptr);
        assert_eq!(format!("{r}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        let r_copy = r.to_owned();
        drop(r);
        assert_allclose!(&m, &r_copy, 0.0);
        assert_eq!(m[[0, 1]], 0.0, "the other triangle is zeroed for a mutable input");
        assert_eq!(m[[0, 2]], 0.0);
        assert_eq!(m[[1, 2]], 0.0);

        // mutable view with an explicit flag: in place, other triangle zeroed
        let mut mu = a.to_owned();
        let ptr_u = mu.storage().as_ptr();
        let ru = rt::linalg::cholesky((mu.view_mut(), Upper));
        assert_eq!(ru.storage().as_ptr(), ptr_u);
        assert_eq!(format!("{ru}"), "[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2]]");
        let ru_copy = ru.to_owned();
        drop(ru);
        assert_allclose!(&mu, &ru_copy, 0.0);
        assert_eq!(mu[[1, 0]], 0.0);
        assert_eq!(mu[[2, 0]], 0.0);
        assert_eq!(mu[[2, 1]], 0.0);

        // off-order mutable view: factored in a work buffer, written back, other triangle zeroed
        let mut off = a.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();
        let off_ptr = off.storage().as_ptr();
        let r_off = rt::linalg::cholesky(off.view_mut());
        assert_eq!(r_off.storage().as_ptr(), off_ptr);
        assert_eq!(format!("{r_off}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        let r_off_copy = r_off.to_owned();
        drop(r_off);
        assert_allclose!(&off, &r_off_copy, 0.0);

        // owned input: consumed in place; the output is the same buffer
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let l_owned = rt::linalg::cholesky(owned);
        assert_eq!(l_owned.storage().as_ptr(), owned_ptr);
        assert_eq!(format!("{l_owned}"), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");

        // owned tuple with an explicit flag
        let u_owned = rt::linalg::cholesky((a.to_owned(), Upper));
        assert_eq!(format!("{u_owned}"), "[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2]]");
    }

    #[test]
    fn doc_cholesky_stack_openblas() {
        // stacked mutable in-place on a row-major OpenBLAS device
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut data_row = SPD3.to_vec();
        data_row.extend_from_slice(&SPD3B);
        let mut stack = rt::asarray((data_row, [2, 3, 3].c(), &row_device));
        let ptr = stack.storage().as_ptr();
        let out = rt::linalg::cholesky(stack.view_mut());
        assert_eq!(out.storage().as_ptr(), ptr);
        println!("row-major stacked slot 0:\n{}", out.i((0, .., ..)));
        assert_eq!(format!("{}", out.i((0, .., ..))), "[[ 2 0 0]\n [ 1 2 0]\n [ 0 1 2]]");
        assert_eq!(format!("{}", out.i((1, .., ..))), "[[ 3 0 0]\n [ 0 2 0]\n [ 0 0 1]]");
        let p0 = stack.i((0, .., ..)).to_owned();
        let p1 = stack.i((1, .., ..)).to_owned();
        assert_allclose!(&p0 % &p0.t(), &rt::asarray((SPD3.to_vec(), [3, 3].c(), &row_device)), 1e-12);
        assert_allclose!(&p1 % &p1.t(), &rt::asarray((SPD3B.to_vec(), [3, 3].c(), &row_device)), 1e-12);

        // stacked column-major: default triangle is Upper on a ColMajor device
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let mut data_col = col_flat3(&SPD3);
        data_col.extend(col_flat3(&SPD3B));
        let a_stack_col = rt::asarray((data_col, [3, 3, 2].f(), &col_device));
        let c_stack_col = rt::linalg::cholesky(&a_stack_col);
        println!("column-major stacked factor shape: {:?}", c_stack_col.shape());
        assert_eq!(format!("{:?}", c_stack_col.shape()), "[3, 3, 2]");
        assert_eq!(format!("{}", c_stack_col.i((.., .., 0))), "[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2]]");
        assert_eq!(format!("{}", c_stack_col.i((.., .., 1))), "[[ 3 0 0]\n [ 0 2 0]\n [ 0 0 1]]");
        let u0 = rt::asarray((U3.to_vec(), [3, 3].c(), &col_device));
        assert_allclose!(c_stack_col.i((.., .., 0)), &u0, 0.0);
        let u0_t = c_stack_col.i((.., .., 0)).to_owned();
        assert_allclose!(&u0_t.t() % &u0_t, &rt::asarray((SPD3.to_vec(), [3, 3].c(), &col_device)), 1e-12);
    }

    #[test]
    fn doc_cholesky_complex() {
        // Hermitian `[[4, 2i], [-2i, 5]] = L Lᴴ` with `L = [[2, 0], [-i, 2]]`
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let herm = rt::asarray((
            vec![
                num::Complex::new(4.0_f64, 0.0),
                num::Complex::new(0.0, 2.0),
                num::Complex::new(0.0, -2.0),
                num::Complex::new(5.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let l = rt::linalg::cholesky(&herm);
        let l_expected = rt::asarray((
            vec![
                num::Complex::new(2.0_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, -1.0),
                num::Complex::new(2.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        println!("complex lower factor:\n{l}");
        assert_eq!(format!("{l}"), "[[ 2+0i 0+0i]\n [ 0-1i 2+0i]]");
        assert_allclose!(&l, &l_expected, 0.0);
        assert_allclose!(&l % &rt::conj(l.t()), &herm, 1e-12);

        let u = rt::linalg::cholesky((&herm, Upper));
        println!("complex upper factor:\n{u}");
        assert_eq!(format!("{u}"), "[[ 2+0i 0+1i]\n [ 0+-0i 2+-0i]]");
        assert_allclose!(&rt::conj(u.t()) % &u, &herm, 1e-12);

        // the same factor on the CPU BLAS device
        let blas = DeviceOpenBLAS::default();
        let herm_blas = rt::asarray((
            vec![
                num::Complex::new(4.0_f64, 0.0),
                num::Complex::new(0.0, 2.0),
                num::Complex::new(0.0, -2.0),
                num::Complex::new(5.0, 0.0),
            ],
            [2, 2].c(),
            &blas,
        ));
        let l_blas = rt::linalg::cholesky(&herm_blas);
        let l_expected_blas = rt::asarray((
            vec![
                num::Complex::new(2.0_f64, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, -1.0),
                num::Complex::new(2.0, 0.0),
            ],
            [2, 2].c(),
            &blas,
        ));
        println!("complex lower factor (OpenBLAS):\n{l_blas}");
        assert_eq!(format!("{l_blas}"), "[[ 2+0i 0+0i]\n [ 0-1i 2+0i]]");
        assert_allclose!(&l_blas, &l_expected_blas, 0.0);
        assert_allclose!(&l_blas % &rt::conj(l_blas.t()), &herm_blas, 1e-12);
    }

    #[test]
    fn doc_cholesky_refusals_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);

        // not square
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::cholesky_f(&nonsquare).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // fewer than two dimensions
        let vector = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::cholesky_f(&vector).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // not positive definite
        let indef = rt::asarray((vec![1.0_f64, 2.0, 2.0, 1.0], [2, 2].c(), &device));
        let err = rt::linalg::cholesky_f(&indef).map(|_| ()).unwrap_err();
        println!("Faer non-PD error: {err}");
        assert!(matches!(err.inner, RSTSRError::FaerError(_)), "{err}");

        // zero-size matrix and empty batch: empty result, no panic
        let empty = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let l = rt::linalg::cholesky(&empty);
        assert_eq!(format!("{:?}", l.shape()), "[0, 0]");
        let empty_batch = rt::full_f(([0usize, 3, 3], 0.0_f64, &device)).unwrap();
        let l = rt::linalg::cholesky(&empty_batch);
        assert_eq!(format!("{:?}", l.shape()), "[0, 3, 3]");
    }

    #[test]
    fn doc_cholesky_refusals_openblas() {
        let device = DeviceOpenBLAS::default();

        // not square
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::cholesky_f(&nonsquare).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // fewer than two dimensions
        let vector = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::cholesky_f(&vector).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // not positive definite: POTRF reports `info > 0`, mapped to InvalidValue
        let indef = rt::asarray((vec![1.0_f64, 2.0, 2.0, 1.0], [2, 2].c(), &device));
        let err = rt::linalg::cholesky_f(&indef).map(|_| ()).unwrap_err();
        println!("OpenBLAS non-PD error: {err}");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // zero-size matrix and empty batch
        let empty = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let l = rt::linalg::cholesky(&empty);
        assert_eq!(format!("{:?}", l.shape()), "[0, 0]");
        let empty_batch = rt::full_f(([0usize, 3, 3], 0.0_f64, &device)).unwrap();
        let l = rt::linalg::cholesky(&empty_batch);
        assert_eq!(format!("{:?}", l.shape()), "[0, 3, 3]");
    }
}
