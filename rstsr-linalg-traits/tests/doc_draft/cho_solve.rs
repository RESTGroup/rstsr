//! `doc_draft` twins for the [`cho_solve`](rstsr_linalg_traits::traits_def::cho_solve)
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

/// Shape-checked residual `a @ x == b`.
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

/// `A = [[4, 2], [2, 5]] = L Lᵀ` with `L = [[2, 0], [1, 2]]`.
const SPD2: [f64; 4] = [4.0, 2.0, 2.0, 5.0];
/// `b` matrix whose solution is the integer `X = [[1, 1], [2, 0]]`.
const B2: [f64; 4] = [8.0, 4.0, 12.0, 2.0];

mod doc_cho_solve {
    use super::*;

    #[test]
    fn doc_cho_solve_standard_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SPD2.to_vec(), [2, 2].c(), &device));
        let factors = rt::linalg::cho_factor(&a);
        assert_eq!(factors.uplo, Lower);

        // vector right-hand side: `A x = b` with `b = [8, 12]`, `x = [1, 2]`
        let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
        let x = rt::linalg::cho_solve((&factors, &b));
        println!("vector solution:\n{x}");
        assert_eq!(format!("{x}"), "[ 1 2]");
        println!("vector solution shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2]");
        assert_residual!(&a, &x, &b, 1e-12);

        // matrix right-hand side: `A X = B` with `X = [[1, 1], [2, 0]]`
        let b_mat = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let x_mat = rt::linalg::cho_solve((&factors, &b_mat));
        println!("matrix solution:\n{x_mat}");
        assert_eq!(format!("{x_mat}"), "[[ 1 1]\n [ 2 0]]");
        assert_eq!(format!("{:?}", x_mat.shape()), "[2, 2]");
        assert_residual!(&a, &x_mat, &b_mat, 1e-12);

        // the flat `(c, uplo, b)` spelling and the nested SciPy `((c, uplo), b)` spelling
        let flat = rt::linalg::cho_solve((factors.c.view(), Lower, &b));
        println!("flat-form solution:\n{flat}");
        assert_eq!(format!("{flat}"), "[ 1 2]");
        let nested = rt::linalg::cho_solve(((factors.c.view(), factors.uplo), &b));
        println!("nested-form solution:\n{nested}");
        assert_eq!(format!("{nested}"), "[ 1 2]");

        // the Cholesky factor of `cholesky` with an explicit flag
        let l = rt::linalg::cholesky(&a);
        let from_chol = rt::linalg::cho_solve(((&l, Lower), &b));
        println!("solution from a cholesky factor:\n{from_chol}");
        assert_eq!(format!("{from_chol}"), "[ 1 2]");

        // upper factor: same solution
        let factors_u = rt::linalg::cho_factor((&a, Upper));
        assert_eq!(factors_u.uplo, Upper);
        let x_u = rt::linalg::cho_solve((&factors_u, &b));
        println!("upper-factor solution:\n{x_u}");
        assert_eq!(format!("{x_u}"), "[ 1 2]");
        assert_residual!(&a, &x_u, &b, 1e-12);

        // the factor is only read
        assert_allclose!(&factors.c, &l, 0.0);
        let factors_f = rt::linalg::cho_factor_f(&a).unwrap();
        let x_f = rt::linalg::cho_solve_f((&factors_f, &b)).unwrap();
        assert_eq!(format!("{x_f}"), "[ 1 2]");
    }

    #[test]
    fn doc_cho_solve_triangle_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SPD2.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));

        // garbage in the triangle that `uplo` does not name is never read
        let dirty_lower = rt::asarray((vec![2.0_f64, 99.0, 1.0, 2.0], [2, 2].c(), &device));
        let x_lower = rt::linalg::cho_solve((&dirty_lower, Lower, &b));
        println!("solution from a dirty lower factor:\n{x_lower}");
        assert_eq!(format!("{x_lower}"), "[ 1 2]");
        assert_residual!(&a, &x_lower, &b, 1e-12);

        let dirty_upper = rt::asarray((vec![2.0_f64, 1.0, -99.0, 2.0], [2, 2].c(), &device));
        let x_upper = rt::linalg::cho_solve((&dirty_upper, Upper, &b));
        println!("solution from a dirty upper factor:\n{x_upper}");
        assert_eq!(format!("{x_upper}"), "[ 1 2]");
        assert_residual!(&a, &x_upper, &b, 1e-12);

        // an off-order (column-major) factor is solved without copying it
        let factors = rt::linalg::cho_factor(&a);
        let c_off = factors.c.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();
        let x_off_factor = rt::linalg::cho_solve((c_off.view(), Lower, &b));
        println!("solution from a column-major factor:\n{x_off_factor}");
        assert_eq!(format!("{x_off_factor}"), "[ 1 2]");
        assert_residual!(&a, &x_off_factor, &b, 1e-12);

        // the same holds for the packed result of `cho_factor` on a mixed input
        let mixed = rt::asarray((vec![4.0_f64, 6.0, 0.0, 25.0], [2, 2].c(), &device));
        let factors_u = rt::linalg::cho_factor((&mixed, Upper));
        let b_m = rt::asarray((vec![4.0_f64, 6.0], [2].c(), &device));
        let x_m = rt::linalg::cho_solve((&factors_u, &b_m));
        println!("mixed-input solution:\n{x_m}");
        assert_eq!(format!("{x_m}"), "[ 1 0]");
        let upper_def = rt::asarray((vec![4.0_f64, 6.0, 6.0, 25.0], [2, 2].c(), &device));
        assert_residual!(&upper_def, &x_m, &b_m, 1e-12);
    }

    #[test]
    fn doc_cho_solve_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SPD2.to_vec(), [2, 2].c(), &device));
        let factors = rt::linalg::cho_factor(&a);
        let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
        let reference = rt::linalg::cho_solve((&factors, &b));

        // read-only b: fresh output, input untouched
        let x_ro = rt::linalg::cho_solve((&factors, &b));
        assert_ne!(x_ro.storage().as_ptr(), b.storage().as_ptr());
        assert_allclose!(&b, &rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device)), 0.0);
        assert_allclose!(&x_ro, &reference, 0.0);

        // mutable vector b: solved in place; the result aliases the caller's buffer
        let mut b_mut = b.to_owned();
        let b_ptr = b_mut.storage().as_ptr();
        let x_v = rt::linalg::cho_solve((&factors, b_mut.view_mut()));
        assert_eq!(x_v.storage().as_ptr(), b_ptr);
        assert_eq!(format!("{x_v}"), "[ 1 2]");
        let x_v_copy = x_v.to_owned();
        drop(x_v);
        assert_allclose!(&b_mut, &x_v_copy, 0.0);

        // owned vector b: consumed; the result is b's buffer
        let owned_b = b.to_owned();
        let owned_ptr = owned_b.storage().as_ptr();
        let x_owned = rt::linalg::cho_solve((&factors, owned_b));
        assert_eq!(x_owned.storage().as_ptr(), owned_ptr);
        assert_eq!(format!("{x_owned}"), "[ 1 2]");

        // mutable matrix b in place
        let b_mat = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let mut b_mat_mut = b_mat.to_owned();
        let bm_ptr = b_mat_mut.storage().as_ptr();
        let x_m = rt::linalg::cho_solve((&factors, b_mat_mut.view_mut()));
        assert_eq!(x_m.storage().as_ptr(), bm_ptr);
        assert_eq!(format!("{x_m}"), "[[ 1 1]\n [ 2 0]]");
        let x_m_copy = x_m.to_owned();
        drop(x_m);
        assert_allclose!(&b_mat_mut, &x_m_copy, 0.0);

        // off-order mutable matrix b: solved in a work buffer and written back
        let mut b_off = b_mat.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();
        let off_ptr = b_off.storage().as_ptr();
        let x_off = rt::linalg::cho_solve((&factors, b_off.view_mut()));
        assert_eq!(x_off.storage().as_ptr(), off_ptr);
        assert_eq!(format!("{x_off}"), "[[ 1 1]\n [ 2 0]]");
        let x_off_copy = x_off.to_owned();
        drop(x_off);
        assert_allclose!(&b_off, &x_off_copy, 0.0);

        // a mutable factor is only read
        let mut c_mut = factors.c.to_owned();
        let c_before = c_mut.to_owned();
        let x_from_mut_factor = rt::linalg::cho_solve((c_mut.view_mut(), Lower, b.to_owned()));
        assert_eq!(format!("{x_from_mut_factor}"), "[ 1 2]");
        assert_allclose!(&c_mut, &c_before, 0.0);

        // padded mutable b: the padding is untouched
        let mut padded = rt::asarray((vec![7.0_f64; 16], [4, 4].c(), &device));
        padded.i_mut((0..2, 0..2)).assign_f(b_mat.view()).unwrap();
        let x_pad = rt::linalg::cho_solve((&factors, padded.i_mut((0..2, 0..2))));
        assert_eq!(format!("{x_pad}"), "[[ 1 1]\n [ 2 0]]");
        drop(x_pad);
        for i in 0..4 {
            for j in 0..4 {
                if i >= 2 || j >= 2 {
                    assert_eq!(padded[[i, j]], 7.0, "padding ({i}, {j}) is untouched");
                }
            }
        }
    }

    #[test]
    fn doc_cho_solve_forms_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SPD2.to_vec(), [2, 2].c(), &device));
        let b_mat = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let b_vec = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
        let factors = rt::linalg::cho_factor(&a);
        let reference = rt::linalg::cho_solve((&factors, &b_mat));
        assert_eq!(format!("{reference}"), "[[ 1 1]\n [ 2 0]]");

        // flat form, read-only b, every factor kind
        for (at, r) in [
            ("view, flag, &b", rt::linalg::cho_solve((factors.c.view(), Lower, &b_mat))),
            ("&, flag, &b", rt::linalg::cho_solve((&factors.c, Lower, &b_mat))),
            ("owned, flag, &b", rt::linalg::cho_solve((factors.c.clone(), Lower, &b_mat))),
            ("view, flag, view", rt::linalg::cho_solve((factors.c.view(), Lower, b_mat.view()))),
        ] {
            assert_eq!(r.shape().as_slice(), &[2, 2], "{at}");
            assert_allclose!(&r, &reference, 1e-14);
        }

        // flat form, consumed b, every factor and b kind
        for (at, r) in [
            ("&, flag, owned", rt::linalg::cho_solve((&factors.c, Lower, b_mat.clone()))),
            ("view, flag, owned", rt::linalg::cho_solve((factors.c.view(), Lower, b_mat.clone()))),
            ("owned, flag, owned", rt::linalg::cho_solve((factors.c.clone(), Lower, b_mat.clone()))),
            ("&ChoFactorResult, owned", rt::linalg::cho_solve((&factors, b_mat.clone()))),
            ("&ChoFactorResult, view", rt::linalg::cho_solve((&factors, b_mat.view()))),
            ("ChoFactorResult, &b", rt::linalg::cho_solve((rt::linalg::cho_factor(&a), &b_mat))),
            ("ChoFactorResult, owned", rt::linalg::cho_solve((rt::linalg::cho_factor(&a), b_mat.clone()))),
        ] {
            assert_eq!(r.shape().as_slice(), &[2, 2], "{at}");
            assert_allclose!(&r, &reference, 1e-14);
        }
        let mut c_mut = factors.c.clone();
        let r = rt::linalg::cho_solve((c_mut.view_mut(), Lower, b_mat.clone()));
        assert_allclose!(&r, &reference, 1e-14);
        let mut b_mut = b_mat.clone();
        let ptr = b_mut.storage().as_ptr();
        let r = rt::linalg::cho_solve((&factors, b_mut.view_mut()));
        assert_eq!(r.storage().as_ptr(), ptr);
        assert_allclose!(&r, &reference, 1e-14);

        // nested SciPy form
        for (at, r) in [
            ("((view, flag), &b)", rt::linalg::cho_solve(((factors.c.view(), Lower), &b_mat))),
            ("((owned, flag), owned)", rt::linalg::cho_solve(((factors.c.clone(), Lower), b_mat.clone()))),
            ("((&, flag), &b)", rt::linalg::cho_solve(((&factors.c, Lower), &b_mat))),
        ] {
            assert_eq!(r.shape().as_slice(), &[2, 2], "{at}");
            assert_allclose!(&r, &reference, 1e-14);
        }

        // vector form through the result struct and the nested form
        let ref_vec = rt::linalg::cho_solve((&factors, &b_vec));
        assert_eq!(format!("{ref_vec}"), "[ 1 2]");
        for (at, r) in [
            ("(&ChoFactorResult, &vec)", rt::linalg::cho_solve((&factors, &b_vec))),
            ("(&ChoFactorResult, owned vec)", rt::linalg::cho_solve((&factors, b_vec.clone()))),
            ("((view, flag), &vec)", rt::linalg::cho_solve(((factors.c.view(), Lower), &b_vec))),
            ("flat (view, flag, &vec)", rt::linalg::cho_solve((factors.c.view(), Lower, &b_vec))),
        ] {
            assert_eq!(r.shape().as_slice(), &[2], "{at}");
            assert_allclose!(&r, &ref_vec, 1e-14);
        }

        // fallible forms
        let r = rt::linalg::cho_solve_f((&factors, &b_mat)).unwrap();
        assert_allclose!(&r, &reference, 1e-14);
        let r = rt::linalg::cho_solve_f((factors.c.view(), Lower, &b_vec)).unwrap();
        assert_allclose!(&r, &ref_vec, 1e-14);
    }

    #[test]
    fn doc_cho_solve_stack_orders_openblas() {
        // three 2x2 SPD slots: `SPD2`, `diag(9, 4)`, `I`
        let row_a_data = vec![4.0_f64, 2.0, 2.0, 5.0, 9.0, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0];
        // batched vector RHS: solutions are `[1, 2]`, `[1, 2]`, `[3, 4]`
        let vec_b_data = vec![8.0_f64, 12.0, 9.0, 8.0, 3.0, 4.0];

        // row-major: factor stack `[3, 2, 2]`, batched vector `[3, 2]`
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let a_row = rt::asarray((row_a_data.clone(), [3, 2, 2].c(), &row_device));
        let b_row = rt::asarray((vec_b_data.clone(), [3, 2].c(), &row_device));
        let factors_row = rt::linalg::cho_factor(&a_row);
        let x_row = rt::linalg::cho_solve((&factors_row, &b_row));
        println!("row-major batched-vector solution:\n{x_row}");
        assert_eq!(format!("{x_row}"), "[[ 1 2]\n [ 1 2]\n [ 3 4]]");
        println!("row-major solution shape: {:?}", x_row.shape());
        assert_eq!(format!("{:?}", x_row.shape()), "[3, 2]");
        for k in 0..3 {
            let a_k = a_row.i((k, .., ..)).to_owned();
            let b_k = b_row.i((k, ..)).to_owned();
            let x_k = x_row.i((k, ..)).to_owned();
            assert_residual!(&a_k, &x_k, &b_k, 1e-12);
        }

        // a read-only matrix `b` of batch 1 broadcasts over the factor batch of 3
        let b_one = rt::asarray((B2.to_vec(), [1, 2, 2].c(), &row_device));
        let x_bcast = rt::linalg::cho_solve((&factors_row, &b_one));
        println!("broadcast solution shape: {:?}", x_bcast.shape());
        assert_eq!(format!("{:?}", x_bcast.shape()), "[3, 2, 2]");
        println!("broadcast slot 0:\n{}", x_bcast.i((0, .., ..)));
        assert_eq!(format!("{}", x_bcast.i((0, .., ..))), "[[ 1 1]\n [ 2 0]]");
        for k in 0..3 {
            let a_k = a_row.i((k, .., ..)).to_owned();
            let b_k = b_one.i((0, .., ..)).to_owned();
            let x_k = x_bcast.i((k, .., ..)).to_owned();
            assert_residual!(&a_k, &x_k, &b_k, 1e-12);
        }

        // a factor of batch 1 broadcasts over a matrix `b` of batch 3
        let a_one = rt::asarray((SPD2.to_vec(), [1, 2, 2].c(), &row_device));
        let factors_one = rt::linalg::cho_factor(&a_one);
        let b_three = rt::asarray((
            vec![8.0_f64, 4.0, 12.0, 2.0, 8.0, 4.0, 12.0, 2.0, 8.0, 4.0, 12.0, 2.0],
            [3, 2, 2].c(),
            &row_device,
        ));
        let x_f1 = rt::linalg::cho_solve((&factors_one, &b_three));
        println!("factor-broadcast solution shape: {:?}", x_f1.shape());
        assert_eq!(format!("{:?}", x_f1.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let b_k = b_three.i((k, .., ..)).to_owned();
            let x_k = x_f1.i((k, .., ..)).to_owned();
            assert_residual!(&a_one.i((0, .., ..)).to_owned(), &x_k, &b_k, 1e-12);
        }

        // column-major: factor stack `[2, 2, 3]`, batched vector `[2, 3]`
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let a_col = rt::asarray((row_a_data, [2, 2, 3].f(), &col_device));
        let b_col = rt::asarray((vec_b_data, [2, 3].f(), &col_device));
        let factors_col = rt::linalg::cho_factor(&a_col);
        assert_eq!(factors_col.uplo, Upper);
        let x_col = rt::linalg::cho_solve((&factors_col, &b_col));
        println!("column-major batched-vector solution:\n{x_col}");
        assert_eq!(format!("{x_col}"), "[[ 1 1 3]\n [ 2 2 4]]");
        println!("column-major solution shape: {:?}", x_col.shape());
        assert_eq!(format!("{:?}", x_col.shape()), "[2, 3]");
        for k in 0..3 {
            let a_k = a_col.i((.., .., k)).to_owned();
            let b_k = b_col.i((.., k)).to_owned();
            let x_k = x_col.i((.., k)).to_owned();
            assert_residual!(&a_k, &x_k, &b_k, 1e-12);
        }
    }

    #[test]
    fn doc_cho_solve_refusals_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SPD2.to_vec(), [2, 2].c(), &device));
        let factors = rt::linalg::cho_factor(&a);
        let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));

        // factor fewer than two dimensions
        let f1 = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [4].c(), &device));
        let err = rt::linalg::cho_solve_f((&f1, Lower, &b)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // non-square factor
        let f_rect = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::cho_solve_f((&f_rect, Lower, &b)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // b with a row dimension that does not match the factor
        let b_short = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::cho_solve_f((&factors, &b_short)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // b of rank three next to a 2-D factor
        let b_3d = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 2, 2].c(), &device));
        let err = rt::linalg::cho_solve_f((&factors, &b_3d)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // b of rank zero next to a 2-D factor
        let b_0d: Tensor<f64, DeviceOpenBLAS, [usize; 0]> =
            rt::asarray((vec![1.0_f64], &device)).into_shape([] as [usize; 0]).into_dim::<[usize; 0]>();
        let err = rt::linalg::cho_solve_f((&factors, &b_0d)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // non-broadcastable batches: factor batch 3 against b batch 2
        let a3 =
            rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0, 4.0, 2.0, 2.0, 5.0, 4.0, 2.0, 2.0, 5.0], [3, 2, 2].c(), &device));
        let factors3 = rt::linalg::cho_factor(&a3);
        let b_bad = rt::asarray((vec![8.0_f64, 4.0, 12.0, 2.0, 8.0, 4.0, 12.0, 2.0], [2, 2, 2].c(), &device));
        let err = rt::linalg::cho_solve_f((&factors3, &b_bad)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // a 2-D `b` next to a 3-D factor is a batch of vectors, not a shared matrix
        let b_as_vec_batch = rt::asarray((vec![8.0_f64, 12.0, 9.0, 8.0, 3.0, 4.0], [3, 2].c(), &device));
        let x = rt::linalg::cho_solve((&factors3, &b_as_vec_batch));
        assert_eq!(format!("{:?}", x.shape()), "[3, 2]");
        let b_shared_wrong = rt::asarray((vec![8.0_f64, 4.0, 12.0, 2.0], [2, 2].c(), &device));
        let err = rt::linalg::cho_solve_f((&factors3, &b_shared_wrong)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // an in-place solve cannot grow b's batch to the broadcast batch
        let mut b_small = rt::asarray((vec![8.0_f64, 4.0, 12.0, 2.0], [1, 2, 2].c(), &device));
        let err = rt::linalg::cho_solve_f((&factors3, b_small.view_mut())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        // a read-only b of batch 1 is broadcast instead
        let x = rt::linalg::cho_solve((&factors3, &b_small));
        assert_eq!(format!("{:?}", x.shape()), "[3, 2, 2]");

        // b of a rank that the factor's rank cannot match: a 1-D b next to a 3-D factor
        let b_1d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::cho_solve_f((&factors3, &b_1d)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // zero size: N == 0, K == 0, empty batch
        for order in [RowMajor, ColMajor] {
            let mut dev = DeviceOpenBLAS::default();
            dev.set_default_order(order);
            let empty = rt::full_f(([0usize, 0], 0.0_f64, &dev)).unwrap();
            let fe = rt::linalg::cho_factor(&empty);
            let b0 = rt::full_f(([0usize, 3], 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::cho_solve((&fe, &b0));
            assert_eq!(format!("{:?}", x.shape()), "[0, 3]", "N == 0, {order:?}");
            let b0v = rt::full_f(([0usize], 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::cho_solve((&fe, &b0v));
            assert_eq!(format!("{:?}", x.shape()), "[0]", "N == 0 vector, {order:?}");
            let a2 = rt::asarray((SPD2.to_vec(), [2, 2].c(), &dev));
            let f2 = rt::linalg::cho_factor(&a2);
            let b_k0 = rt::full_f(([2usize, 0], 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::cho_solve((&f2, &b_k0));
            assert_eq!(format!("{:?}", x.shape()), "[2, 0]", "K == 0, {order:?}");

            // empty batch: no slice, no driver call
            let (a_shape, bv_shape, bm_shape) = match order {
                RowMajor => ([0usize, 2, 2], [0usize, 2], [0usize, 2, 2]),
                ColMajor => ([2usize, 2, 0], [2usize, 0], [2usize, 2, 0]),
            };
            let a_eb = rt::full_f((a_shape, 0.0_f64, &dev)).unwrap();
            let f_eb = rt::linalg::cho_factor(&a_eb);
            let bv_eb = rt::full_f((bv_shape, 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::cho_solve((&f_eb, &bv_eb));
            assert_eq!(
                format!("{:?}", x.shape()),
                match order {
                    RowMajor => "[0, 2]",
                    ColMajor => "[2, 0]",
                },
                "empty batch vector, {order:?}"
            );
            let bm_eb = rt::full_f((bm_shape, 0.0_f64, &dev)).unwrap();
            let x = rt::linalg::cho_solve((&f_eb, &bm_eb));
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
    fn doc_cho_solve_complex_openblas() {
        // Hermitian `[[4, 2i], [-2i, 5]]`; `A [1, 0]ᵀ = [4, -2i]ᵀ`
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((
            vec![
                num::Complex::new(4.0_f64, 0.0),
                num::Complex::new(0.0, 2.0),
                num::Complex::new(0.0, -2.0),
                num::Complex::new(5.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let b = rt::asarray((vec![num::Complex::new(4.0_f64, 0.0), num::Complex::new(0.0, -2.0)], [2].c(), &device));
        let factors = rt::linalg::cho_factor(&a);
        assert_eq!(factors.uplo, Lower);
        println!("complex factor:\n{}", factors.c);
        assert_eq!(format!("{}", factors.c), "[[ 2+0i 0+0i]\n [ 0-1i 2+0i]]");
        let x = rt::linalg::cho_solve((&factors, &b));
        println!("complex solution:\n{x}");
        assert_eq!(format!("{x}"), "[ 1+0i 0+0i]");
        let x_expected =
            rt::asarray((vec![num::Complex::new(1.0_f64, 0.0), num::Complex::new(0.0, 0.0)], [2].c(), &device));
        assert_allclose!(&x, &x_expected, 1e-12);
        assert_residual!(&a, &x, &b, 1e-12);

        let factors_u = rt::linalg::cho_factor((&a, Upper));
        let x_u = rt::linalg::cho_solve((&factors_u, &b));
        assert_allclose!(&x_u, &x_expected, 1e-12);
    }

    #[test]
    fn doc_cho_solve_paired_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        // three 2x2 matrices: `[[4, 2], [2, 5]]`, `diag(9, 4)` and `I`
        let data = vec![4.0_f64, 2.0, 2.0, 5.0, 9.0, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0];
        // one vector right-hand side per matrix
        let b_data = vec![8.0_f64, 12.0, 9.0, 8.0, 3.0, 4.0];
        let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row_device));
        let b_row = rt::asarray((b_data.clone(), [3, 2].c(), &row_device));
        let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
        let b_col = rt::asarray((b_data, [2, 3].f(), &col_device));
        let x_row = rt::linalg::cho_solve((&rt::linalg::cho_factor(&a_row), &b_row));
        let x_col = rt::linalg::cho_solve((&rt::linalg::cho_factor(&a_col), &b_col));
        let text = format!("{:?} {:?}", x_row.shape(), x_col.shape());
        println!("{text}");
        assert_eq!(text, "[3, 2] [2, 3]");
        assert_eq!(format!("{x_row}"), "[[ 1 2]\n [ 1 2]\n [ 3 4]]");
        assert_eq!(format!("{x_col}"), "[[ 1 1 3]\n [ 2 2 4]]");
    }
}
