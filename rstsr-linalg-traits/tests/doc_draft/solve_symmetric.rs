//! `doc_draft` twins for the [`solve_symmetric`](rstsr_linalg_traits::traits_def::solve_symmetric)
//! anchor docstring.
//!
//! Every displayed output of the docstring originates here: the tests print
//! the value and assert the exact `Display` string, and solutions are checked
//! by the shape-checked residual `A x - b`.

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

/// Shape-checked residual `a @ x == b` (matrix `b` or vector `b`).
macro_rules! assert_residual {
    ($a:expr, $x:expr, $b:expr, $tol:expr) => {{
        let a = $a;
        let x = $x;
        let b = $b;
        let (av, xv, bv) = (a.view(), x.view(), b.view());
        let ax = &av % &xv;
        let (axv, bv) = (ax.view(), bv);
        assert_eq!(
            axv.shape().as_slice(),
            bv.shape().as_slice(),
            "residual shape: {:?} vs {:?}",
            axv.shape(),
            bv.shape()
        );
        assert!(
            rt::allclose(&axv, &bv, Some($tol)),
            "residual too large, shapes {:?} vs {:?}",
            axv.shape(),
            bv.shape()
        );
    }};
}

/// `A = [[2, 1], [1, 2]]`; the solution of `A x = [3, 3]` is `[1, 1]`.
const SYM2: [f64; 4] = [2.0, 1.0, 1.0, 2.0];
/// `B = [[3, 4], [3, 2]]`; the solution of `A X = B` is `X = [[1, 2], [1, 0]]`.
const B2: [f64; 4] = [3.0, 4.0, 3.0, 2.0];
/// `[[2, 1], [0, 2]]`: Lower reads `diag(2, 2)`, Upper reads `SYM2`.
const MIXED2: [f64; 4] = [2.0, 1.0, 0.0, 2.0];

/// Column-major flattening of one 2x2 matrix.
fn col_flat2(m: &[f64; 4]) -> Vec<f64> {
    vec![m[0], m[2], m[1], m[3]]
}

mod doc_solve_symmetric {
    use super::*;

    #[test]
    fn doc_solve_symmetric_standard_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SYM2.to_vec(), [2, 2].c(), &device));

        // vector right-hand side: `A x = [3, 3]`, `x = [1, 1]`
        let b = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &device));
        let x = rt::linalg::solve_symmetric((&a, &b));
        println!("vector solution:\n{x}");
        assert_eq!(format!("{x}"), "[ 1 1]");
        println!("vector solution shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2]");
        assert_residual!(&a, &x, &b, 1e-12);

        // matrix right-hand side: `A X = B`, `X = [[1, 2], [1, 0]]`
        let b_mat = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let x_mat = rt::linalg::solve_symmetric((&a, &b_mat));
        println!("matrix solution:\n{x_mat}");
        assert_eq!(format!("{x_mat}"), "[[ 1 2]\n [ 1 0]]");
        assert_eq!(format!("{:?}", x_mat.shape()), "[2, 2]");
        assert_residual!(&a, &x_mat, &b_mat, 1e-12);

        // every accepted tuple spelling of the default problem
        for (at, r) in [
            ("(a, b)", rt::linalg::solve_symmetric((&a, &b))),
            ("(a, b, true)", rt::linalg::solve_symmetric((&a, &b, true))),
            ("(a, b, false)", rt::linalg::solve_symmetric((&a, &b, false))),
            ("(a, b, Lower)", rt::linalg::solve_symmetric((&a, &b, Lower))),
            ("(a, b, Upper)", rt::linalg::solve_symmetric((&a, &b, Upper))),
            ("(a, b, true, Lower)", rt::linalg::solve_symmetric((&a, &b, true, Lower))),
            ("(a, b, true, Upper)", rt::linalg::solve_symmetric((&a, &b, true, Upper))),
            ("(a, b, false, Lower)", rt::linalg::solve_symmetric((&a, &b, false, Lower))),
            ("(a, b, true, Some(Lower))", rt::linalg::solve_symmetric((&a, &b, true, Some(Lower)))),
            ("(a, b, false, Some(Upper))", rt::linalg::solve_symmetric((&a, &b, false, Some(Upper)))),
        ] {
            assert_eq!(r.shape().as_slice(), &[2], "{at}");
            assert_allclose!(&r, &x, 1e-14);
        }

        // a symmetric indefinite matrix is accepted (positive definiteness is not required)
        let indef = rt::asarray((vec![0.0_f64, 1.0, 1.0, 0.0], [2, 2].c(), &device));
        let b_indef = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let x_indef = rt::linalg::solve_symmetric((&indef, &b_indef));
        println!("indefinite solution:\n{x_indef}");
        assert_eq!(format!("{x_indef}"), "[ 2 1]");
        assert_residual!(&indef, &x_indef, &b_indef, 1e-12);

        // read-only inputs are untouched, the output is fresh
        assert_allclose!(&a, &rt::asarray((SYM2.to_vec(), [2, 2].c(), &device)), 0.0);
        assert_allclose!(&b, &rt::asarray((vec![3.0_f64, 3.0], [2].c(), &device)), 0.0);
        assert_ne!(x.storage().as_ptr(), b.storage().as_ptr());

        // fallible variant
        let x_f = rt::linalg::solve_symmetric_f((&a, &b)).unwrap();
        assert_eq!(format!("{x_f}"), "[ 1 1]");
    }

    #[test]
    fn doc_solve_symmetric_uplo_orders_openblas() {
        // RowMajor: default `Lower` reads `[[2, 0], [0, 2]]`; solution `[1.5, 1.5]`
        let row_device = DeviceOpenBLAS::default();
        let b_row = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &row_device));
        let a_row = rt::asarray((MIXED2.to_vec(), [2, 2].c(), &row_device));
        let x_default = rt::linalg::solve_symmetric((&a_row, &b_row));
        println!("row-major default solution:\n{x_default}");
        assert_eq!(format!("{x_default}"), "[ 1.5 1.5]");
        let lower_def = rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &row_device));
        assert_residual!(&lower_def, &x_default, &b_row, 1e-12);
        let x_lower = rt::linalg::solve_symmetric((&a_row, &b_row, Lower));
        assert_eq!(format!("{x_lower}"), "[ 1.5 1.5]");

        // explicit Upper reads `SYM2`; solution `[1, 1]`
        let x_upper = rt::linalg::solve_symmetric((&a_row, &b_row, Upper));
        println!("row-major explicit Upper solution:\n{x_upper}");
        assert_eq!(format!("{x_upper}"), "[ 1 1]");
        assert_residual!(&rt::asarray((SYM2.to_vec(), [2, 2].c(), &row_device)), &x_upper, &b_row, 1e-12);

        // ColMajor: the default triangle flips to `Upper`; explicit Lower still works
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let b_col = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &col_device));
        let a_col = rt::asarray((MIXED2.to_vec(), [2, 2].c(), &col_device));
        let x_col_default = rt::linalg::solve_symmetric((&a_col, &b_col));
        println!("column-major default solution:\n{x_col_default}");
        assert_eq!(format!("{x_col_default}"), "[ 1 1]");
        let x_col_lower = rt::linalg::solve_symmetric((&a_col, &b_col, Lower));
        println!("column-major explicit Lower solution:\n{x_col_lower}");
        assert_eq!(format!("{x_col_lower}"), "[ 1.5 1.5]");
        assert_residual!(
            &rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &col_device)),
            &x_col_lower,
            &b_col,
            1e-12
        );
    }

    #[test]
    fn doc_solve_symmetric_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SYM2.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &device));
        let b_mat = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let x_ref = rt::linalg::solve_symmetric((&a, &b));

        // read-only a and b: both untouched, fresh output
        let x = rt::linalg::solve_symmetric((&a, &b));
        assert_ne!(x.storage().as_ptr(), b.storage().as_ptr());
        assert_allclose!(&a, &rt::asarray((SYM2.to_vec(), [2, 2].c(), &device)), 0.0);
        assert_allclose!(&b, &rt::asarray((vec![3.0_f64, 3.0], [2].c(), &device)), 0.0);

        // mutable b: solved in place, result aliases b's buffer
        let mut b_mut = b.to_owned();
        let b_ptr = b_mut.storage().as_ptr();
        let x_v = rt::linalg::solve_symmetric((&a, b_mut.view_mut()));
        assert_eq!(x_v.storage().as_ptr(), b_ptr);
        assert_eq!(format!("{x_v}"), "[ 1 1]");
        let x_v_copy = x_v.to_owned();
        drop(x_v);
        assert_allclose!(&b_mut, &x_v_copy, 0.0);

        // owned b: consumed; result is b's buffer
        let owned_b = b.to_owned();
        let owned_ptr = owned_b.storage().as_ptr();
        let x_owned = rt::linalg::solve_symmetric((&a, owned_b));
        assert_eq!(x_owned.storage().as_ptr(), owned_ptr);
        assert_eq!(format!("{x_owned}"), "[ 1 1]");

        // mutable a (in device order): a is not written through and stays untouched
        let mut a_mut = a.to_owned();
        let a_before = a_mut.to_owned();
        let x_am = rt::linalg::solve_symmetric((a_mut.view_mut(), &b));
        assert_eq!(format!("{x_am}"), "[ 1 1]");
        assert_allclose!(&a_mut, &a_before, 0.0);
        let x_am_owned_b = rt::linalg::solve_symmetric((a_mut.view_mut(), b.to_owned()));
        assert_eq!(format!("{x_am_owned_b}"), "[ 1 1]");
        assert_allclose!(&a_mut, &a_before, 0.0);

        // mutable a of the other order: a is also untouched
        let mut a_off = a.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();
        let a_off_before = a_off.to_owned();
        let x_off = rt::linalg::solve_symmetric((a_off.view_mut(), &b));
        assert_eq!(format!("{x_off}"), "[ 1 1]");
        assert_allclose!(&a_off, &a_off_before, 0.0);

        // owned a and owned b: both consumed, solution is b's buffer
        let owned_a = a.to_owned();
        let owned_b2 = b.to_owned();
        let owned_b2_ptr = owned_b2.storage().as_ptr();
        let x_both = rt::linalg::solve_symmetric((owned_a, owned_b2));
        assert_eq!(x_both.storage().as_ptr(), owned_b2_ptr);
        assert_allclose!(&x_both, &x_ref, 0.0);

        // off-order mutable matrix b: solved in a work buffer and written back
        let mut b_off = b_mat.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();
        let b_off_ptr = b_off.storage().as_ptr();
        let x_bm = rt::linalg::solve_symmetric((&a, b_off.view_mut()));
        assert_eq!(x_bm.storage().as_ptr(), b_off_ptr);
        assert_eq!(format!("{x_bm}"), "[[ 1 2]\n [ 1 0]]");
        let x_bm_copy = x_bm.to_owned();
        drop(x_bm);
        assert_allclose!(&b_off, &x_bm_copy, 0.0);

        // mutable matrix b in place
        let mut b_mat_mut = b_mat.to_owned();
        let bm_ptr = b_mat_mut.storage().as_ptr();
        let x_m = rt::linalg::solve_symmetric((&a, b_mat_mut.view_mut()));
        assert_eq!(x_m.storage().as_ptr(), bm_ptr);
        assert_eq!(format!("{x_m}"), "[[ 1 2]\n [ 1 0]]");
        let x_m_copy = x_m.to_owned();
        drop(x_m);
        assert_allclose!(&b_mat_mut, &x_m_copy, 0.0);

        // padded mutable matrix b: solved in place, the padding is untouched
        let mut padded = rt::asarray((vec![7.0_f64; 16], [4, 4].c(), &device));
        padded.i_mut((0..2, 0..2)).assign_f(b_mat.view()).unwrap();
        let x_pad = rt::linalg::solve_symmetric((&a, padded.i_mut((0..2, 0..2))));
        assert_eq!(format!("{x_pad}"), "[[ 1 2]\n [ 1 0]]");
        drop(x_pad);
        for i in 0..4 {
            for j in 0..4 {
                if i >= 2 || j >= 2 {
                    assert_eq!(padded[[i, j]], 7.0, "padding ({i}, {j}) is untouched");
                }
            }
        }

        // remaining ownership combinations
        let mut a_owned = a.to_owned();
        let r = rt::linalg::solve_symmetric((&a_owned, &b));
        assert_eq!(format!("{r}"), "[ 1 1]");
        let r = rt::linalg::solve_symmetric((a_owned.view_mut(), &b_mat));
        assert_eq!(format!("{r}"), "[[ 1 2]\n [ 1 0]]");
        let r = rt::linalg::solve_symmetric((a_owned, b_mat.clone()));
        assert_eq!(format!("{r}"), "[[ 1 2]\n [ 1 0]]");
        let r = rt::linalg::solve_symmetric((a.to_owned(), &b));
        assert_ne!(r.storage().as_ptr(), b.storage().as_ptr());
        assert_eq!(format!("{r}"), "[ 1 1]");
        let mut b_for_owned_a = b_mat.clone();
        let b_for_owned_a_ptr = b_for_owned_a.storage().as_ptr();
        let r = rt::linalg::solve_symmetric((a.to_owned(), b_for_owned_a.view_mut()));
        assert_eq!(r.storage().as_ptr(), b_for_owned_a_ptr);
        assert_eq!(format!("{r}"), "[[ 1 2]\n [ 1 0]]");

        // mutable a with mutable b: `a` stays untouched, the solution aliases b's buffer
        let mut a_mut2 = a.to_owned();
        let a_mut2_before = a_mut2.to_owned();
        let mut b_mut2 = b_mat.clone();
        let b_mut2_ptr = b_mut2.storage().as_ptr();
        let r = rt::linalg::solve_symmetric((a_mut2.view_mut(), b_mut2.view_mut()));
        assert_eq!(r.storage().as_ptr(), b_mut2_ptr);
        assert_eq!(format!("{r}"), "[[ 1 2]\n [ 1 0]]");
        let r_copy = r.to_owned();
        drop(r);
        assert_allclose!(&b_mut2, &r_copy, 0.0);
        assert_allclose!(&a_mut2, &a_mut2_before, 0.0);
    }

    #[test]
    fn doc_solve_symmetric_stack_orders_openblas() {
        // slot 0 is `SYM2`, slot 1 is `diag(2, 2)`, slot 2 is `SYM2`
        let a_data = vec![2.0_f64, 1.0, 1.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0, 1.0, 1.0, 2.0];
        // batched vectors `[3, 3]`, `[3, 3]`, `[4, 2]`; solutions `[1, 1]`, `[1.5, 1.5]`, `[2, 0]`
        let b_vec_data = vec![3.0_f64, 3.0, 3.0, 3.0, 4.0, 2.0];

        // row-major: a `[3, 2, 2]`, b `[3, 2]`, x `[3, 2]`
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let a_row = rt::asarray((a_data.clone(), [3, 2, 2].c(), &row_device));
        let b_row = rt::asarray((b_vec_data.clone(), [3, 2].c(), &row_device));
        let x_row = rt::linalg::solve_symmetric((&a_row, &b_row));
        println!("row-major batched-vector solution:\n{x_row}");
        assert_eq!(format!("{x_row}"), "[[ 1 1]\n [ 1.5 1.5]\n [ 2 0]]");
        println!("row-major solution shape: {:?}", x_row.shape());
        assert_eq!(format!("{:?}", x_row.shape()), "[3, 2]");
        for k in 0..3 {
            let a_k = a_row.i((k, .., ..)).to_owned();
            let b_k = b_row.i((k, ..)).to_owned();
            let x_k = x_row.i((k, ..)).to_owned();
            assert_residual!(&a_k, &x_k, &b_k, 1e-12);
        }

        // a read-only matrix b of batch 1 broadcasts over the factor batch of 3
        let b_one = rt::asarray((B2.to_vec(), [1, 2, 2].c(), &row_device));
        let x_one = rt::linalg::solve_symmetric((&a_row, &b_one));
        println!("row-major broadcast solution shape: {:?}", x_one.shape());
        assert_eq!(format!("{:?}", x_one.shape()), "[3, 2, 2]");
        println!("row-major broadcast slot 0:\n{}", x_one.i((0, .., ..)));
        assert_eq!(format!("{}", x_one.i((0, .., ..))), "[[ 1 2]\n [ 1 0]]");
        for k in 0..3 {
            let a_k = a_row.i((k, .., ..)).to_owned();
            let b_k = b_one.i((0, .., ..)).to_owned();
            let x_k = x_one.i((k, .., ..)).to_owned();
            assert_residual!(&a_k, &x_k, &b_k, 1e-12);
        }

        // a factor of batch 1 broadcasts over a matrix b of batch 3
        let a_one = rt::asarray((SYM2.to_vec(), [1, 2, 2].c(), &row_device));
        let b_three = rt::asarray((
            vec![3.0_f64, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 2.0, 0.0, 0.0, 2.0],
            [3, 2, 2].c(),
            &row_device,
        ));
        let x_f1 = rt::linalg::solve_symmetric((&a_one, &b_three));
        println!("factor-broadcast solution shape: {:?}", x_f1.shape());
        assert_eq!(format!("{:?}", x_f1.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let b_k = b_three.i((k, .., ..)).to_owned();
            let x_k = x_f1.i((k, .., ..)).to_owned();
            assert_residual!(&a_one.i((0, .., ..)).to_owned(), &x_k, &b_k, 1e-12);
        }

        // column-major: a `[2, 2, 3]`, b `[2, 3]`, x `[2, 3]`
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let a_col = rt::asarray((a_data, [2, 2, 3].f(), &col_device));
        let b_col = rt::asarray((b_vec_data, [2, 3].f(), &col_device));
        let x_col = rt::linalg::solve_symmetric((&a_col, &b_col));
        println!("column-major batched-vector solution:\n{x_col}");
        assert_eq!(format!("{x_col}"), "[[ 1 1.5 2]\n [ 1 1.5 0]]");
        println!("column-major solution shape: {:?}", x_col.shape());
        assert_eq!(format!("{:?}", x_col.shape()), "[2, 3]");
        for k in 0..3 {
            let a_k = a_col.i((.., .., k)).to_owned();
            let b_k = b_col.i((.., k)).to_owned();
            let x_k = x_col.i((.., k)).to_owned();
            assert_residual!(&a_k, &x_k, &b_k, 1e-12);
        }

        // column-major matrix-b broadcast: b `[2, 2, 1]` against a `[2, 2, 3]`
        let b_one_col = rt::asarray((col_flat2(&B2), [2, 2, 1].f(), &col_device));
        let x_c1 = rt::linalg::solve_symmetric((&a_col, &b_one_col));
        println!("column-major broadcast solution shape: {:?}", x_c1.shape());
        assert_eq!(format!("{:?}", x_c1.shape()), "[2, 2, 3]");
        let b2_col = rt::asarray((B2.to_vec(), [2, 2].c(), &col_device));
        for k in 0..3 {
            let a_k = a_col.i((.., .., k)).to_owned();
            let x_k = x_c1.i((.., .., k)).to_owned();
            assert_residual!(&a_k, &x_k, &b2_col, 1e-12);
        }
    }

    #[test]
    fn doc_solve_symmetric_refusals_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SYM2.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &device));

        // a fewer than two dimensions
        let a1 = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::solve_symmetric_f((&a1, &b)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // a not square
        let a_rect = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::solve_symmetric_f((&a_rect, &b)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // b's row dimension does not match a
        let b_short = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::solve_symmetric_f((&a, &b_short)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // b of rank three next to a 2-D a
        let b_3d = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 2, 2].c(), &device));
        let err = rt::linalg::solve_symmetric_f((&a, &b_3d)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // non-broadcastable batches: a batch 3 against b batch 2
        let a3 =
            rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0], [3, 2, 2].c(), &device));
        let b_bad = rt::asarray((vec![3.0_f64, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0], [2, 2, 2].c(), &device));
        let err = rt::linalg::solve_symmetric_f((&a3, &b_bad)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // a 2-D `b` next to a 3-D factor is a batch of vectors, not a shared matrix
        let b_as_vec_batch = rt::asarray((vec![3.0_f64, 3.0, 3.0, 3.0, 4.0, 2.0], [3, 2].c(), &device));
        let x = rt::linalg::solve_symmetric((&a3, &b_as_vec_batch));
        assert_eq!(format!("{:?}", x.shape()), "[3, 2]");
        let b_shared_wrong = rt::asarray((vec![3.0_f64, 3.0, 4.0, 2.0], [2, 2].c(), &device));
        let err = rt::linalg::solve_symmetric_f((&a3, &b_shared_wrong)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // an in-place solve cannot grow b's batch to the broadcast batch
        let mut b_small = rt::asarray((vec![3.0_f64, 4.0, 3.0, 2.0], [1, 2, 2].c(), &device));
        let err = rt::linalg::solve_symmetric_f((&a3, b_small.view_mut())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        // a read-only b of batch 1 is broadcast instead
        let x = rt::linalg::solve_symmetric((&a3, &b_small));
        assert_eq!(format!("{:?}", x.shape()), "[3, 2, 2]");

        // a mutable `a` cannot grow to the broadcast batch of `b`
        let mut a_one_mut = rt::asarray((SYM2.to_vec(), [1, 2, 2].c(), &device));
        let b_three =
            rt::asarray((vec![3.0_f64, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0, 3.0, 4.0, 3.0, 2.0], [3, 2, 2].c(), &device));
        let err = rt::linalg::solve_symmetric_f((a_one_mut.view_mut(), &b_three)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        // a read-only `a` of batch 1 broadcasts fine
        let x = rt::linalg::solve_symmetric((&a_one_mut, &b_three));
        assert_eq!(format!("{:?}", x.shape()), "[3, 2, 2]");

        // a singular matrix: SYSV reports `info > 0`, mapped to InvalidValue
        let zeros = rt::full_f(([2usize, 2], 0.0_f64, &device)).unwrap();
        let err = rt::linalg::solve_symmetric_f((&zeros, &b)).map(|_| ()).unwrap_err();
        println!("singular error: {err}");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // 1-D b next to a 3-D a
        let b_1d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::solve_symmetric_f((&a3, &b_1d)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // zero size: N == 0, K == 0, empty batch
        for order in [RowMajor, ColMajor] {
            let mut dev = DeviceOpenBLAS::default();
            dev.set_default_order(order);
            let empty = rt::full_f(([0usize, 0], 0.0_f64, &dev)).unwrap();
            let b0 = rt::full_f(([0usize, 3], 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::solve_symmetric((&empty, &b0));
            assert_eq!(format!("{:?}", x.shape()), "[0, 3]", "N == 0, {order:?}");
            let b0v = rt::full_f(([0usize], 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::solve_symmetric((&empty, &b0v));
            assert_eq!(format!("{:?}", x.shape()), "[0]", "N == 0 vector, {order:?}");
            let a2 = rt::asarray((SYM2.to_vec(), [2, 2].c(), &dev));
            let b_k0 = rt::full_f(([2usize, 0], 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::solve_symmetric((&a2, &b_k0));
            assert_eq!(format!("{:?}", x.shape()), "[2, 0]", "K == 0, {order:?}");

            // empty batch: no slice, no driver call
            let (a_shape, bv_shape, bm_shape) = match order {
                RowMajor => ([0usize, 2, 2], [0usize, 2], [0usize, 2, 2]),
                ColMajor => ([2usize, 2, 0], [2usize, 0], [2usize, 2, 0]),
            };
            let a_eb = rt::full_f((a_shape, 0.0_f64, &dev)).unwrap();
            let bv_eb = rt::full_f((bv_shape, 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::solve_symmetric((&a_eb, &bv_eb));
            assert_eq!(
                format!("{:?}", x.shape()),
                match order {
                    RowMajor => "[0, 2]",
                    ColMajor => "[2, 0]",
                },
                "empty batch vector, {order:?}"
            );
            let bm_eb = rt::full_f((bm_shape, 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::solve_symmetric((&a_eb, &bm_eb));
            assert_eq!(
                format!("{:?}", x.shape()),
                match order {
                    RowMajor => "[0, 2, 2]",
                    ColMajor => "[2, 2, 0]",
                },
                "empty batch matrix, {order:?}"
            );
        }
    }

    #[test]
    fn doc_solve_symmetric_complex_openblas() {
        let device = DeviceOpenBLAS::default();

        // Hermitian `[[2, i], [-i, 2]]`; `A [1, 0]ᵀ = [2, -i]ᵀ`
        let a_herm = rt::asarray((
            vec![
                num::Complex::new(2.0_f64, 0.0),
                num::Complex::new(0.0, 1.0),
                num::Complex::new(0.0, -1.0),
                num::Complex::new(2.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let b_herm =
            rt::asarray((vec![num::Complex::new(2.0_f64, 0.0), num::Complex::new(0.0, -1.0)], [2].c(), &device));
        let x_expected =
            rt::asarray((vec![num::Complex::new(1.0_f64, 0.0), num::Complex::new(0.0, 0.0)], [2].c(), &device));
        let x_h = rt::linalg::solve_symmetric((&a_herm, &b_herm));
        println!("complex Hermitian solution:\n{x_h}");
        assert_eq!(format!("{x_h}"), "[ 1+0i 0+0i]");
        assert_allclose!(&x_h, &x_expected, 1e-12);
        assert_residual!(&a_herm, &x_h, &b_herm, 1e-12);
        let x_hu = rt::linalg::solve_symmetric((&a_herm, &b_herm, true, Upper));
        assert_allclose!(&x_hu, &x_expected, 1e-12);

        // complex symmetric `[[2, i], [i, 2]]` needs `hermi = false`; `A [1, 0]ᵀ = [2, i]ᵀ`
        let a_sym = rt::asarray((
            vec![
                num::Complex::new(2.0_f64, 0.0),
                num::Complex::new(0.0, 1.0),
                num::Complex::new(0.0, 1.0),
                num::Complex::new(2.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let b_sym = rt::asarray((vec![num::Complex::new(2.0_f64, 0.0), num::Complex::new(0.0, 1.0)], [2].c(), &device));
        let x_s = rt::linalg::solve_symmetric((&a_sym, &b_sym, false, Lower));
        println!("complex symmetric solution:\n{x_s}");
        assert_eq!(format!("{x_s}"), "[ 1+0i 0+0i]");
        assert_allclose!(&x_s, &x_expected, 1e-12);
        assert_residual!(&a_sym, &x_s, &b_sym, 1e-12);

        // the flag matters with the same lower triangle: `hermi = true` treats
        // `[[2, i], [i, 2]]` as Hermitian `[[2, -i], [i, 2]]`, `false` as symmetric
        let b2 = rt::asarray((vec![num::Complex::new(0.0_f64, 0.0), num::Complex::new(1.0, 0.0)], [2].c(), &device));
        let x_s2 = rt::linalg::solve_symmetric((&a_sym, &b2, false, Lower));
        assert_residual!(&a_sym, &x_s2, &b2, 1e-12);
        let x_h2 = rt::linalg::solve_symmetric((&a_sym, &b2, true, Lower));
        let herm_from_lower = rt::asarray((
            vec![
                num::Complex::new(2.0_f64, 0.0),
                num::Complex::new(0.0, -1.0),
                num::Complex::new(0.0, 1.0),
                num::Complex::new(2.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        assert_residual!(&herm_from_lower, &x_h2, &b2, 1e-12);
        assert!(!rt::allclose(&x_s2, &x_h2, Some(1e-9)));
    }
}
