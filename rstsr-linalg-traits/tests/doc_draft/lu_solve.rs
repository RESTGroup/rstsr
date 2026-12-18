//! `doc_draft` twins for the `lu_solve` anchor docstring (`src/docs/lu_solve.md`).
//!
//! `lu_solve` is implemented for the CPU BLAS devices (`DeviceBLAS`, e.g.
//! `DeviceOpenBLAS`) and for CUDA/HIP; `DeviceFaer` has no `lu_solve`
//! implementation, so calling it on the Faer device is a compile error rather
//! than a runtime error. The tests below use row-major and column-major
//! `DeviceOpenBLAS`.
//!
//! Every displayed output of the docstring originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run.

use rstsr::prelude::linalg::LuResult;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::{DimAPI, RSTSRError};

/// Residual `op(A) x == b` for a 2-D factor slice and a vector right-hand side:
/// `x` and `b` must be 1-D of length `N`; `trans` is `N` (no transpose), `T`
/// (transpose) or `C` (conjugate transpose; identical to `T` for real data).
fn check_vec_residual<DA, DX, DB>(
    a: TensorView<'_, f64, DeviceOpenBLAS, DA>,
    x: TensorView<'_, f64, DeviceOpenBLAS, DX>,
    b: TensorView<'_, f64, DeviceOpenBLAS, DB>,
    trans: FlagTrans,
    tag: &str,
) where
    DA: DimAPI,
    DX: DimAPI,
    DB: DimAPI,
{
    let a = a.into_dim::<Ix2>();
    let x = x.into_dim::<Ix1>();
    let b = b.into_dim::<Ix1>();
    let lhs = match trans {
        FlagTrans::N => rt::matmul(a, x.view()),
        FlagTrans::T | FlagTrans::C => {
            let at = a.t();
            rt::matmul(at, x.view())
        },
        _ => panic!("residual helper: unsupported trans {trans:?}"),
    };
    assert_eq!(lhs.shape().as_slice(), b.shape().as_slice(), "{tag}: residual shape");
    assert!(rt::allclose(&lhs, &b, Some(1e-12)), "{tag}: residual mismatch\nlhs:\n{lhs}\nb:\n{b}");
}

/// Residual `op(A) X == B` for a 2-D factor slice and a matrix right-hand side.
fn check_mat_residual<DA, DX, DB>(
    a: TensorView<'_, f64, DeviceOpenBLAS, DA>,
    x: TensorView<'_, f64, DeviceOpenBLAS, DX>,
    b: TensorView<'_, f64, DeviceOpenBLAS, DB>,
    trans: FlagTrans,
    tag: &str,
) where
    DA: DimAPI,
    DX: DimAPI,
    DB: DimAPI,
{
    let a = a.into_dim::<Ix2>();
    let x = x.into_dim::<Ix2>();
    let b = b.into_dim::<Ix2>();
    let lhs = match trans {
        FlagTrans::N => rt::matmul(a, x.view()),
        FlagTrans::T | FlagTrans::C => {
            let at = a.t();
            rt::matmul(at, x.view())
        },
        _ => panic!("residual helper: unsupported trans {trans:?}"),
    };
    assert_eq!(lhs.shape().as_slice(), b.shape().as_slice(), "{tag}: residual shape");
    assert!(rt::allclose(&lhs, &b, Some(1e-12)), "{tag}: residual mismatch\nlhs:\n{lhs}\nb:\n{b}");
}

macro_rules! assert_invalid_layout {
    ($err:expr, $tag:expr) => {{
        let err = $err;
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{}: expected InvalidLayout, got {err}", $tag);
        println!("{}: {err}", $tag);
    }};
}

macro_rules! assert_invalid_value {
    ($err:expr, $tag:expr) => {{
        let err = $err;
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{}: expected InvalidValue, got {err}", $tag);
        println!("{}: {err}", $tag);
    }};
}

macro_rules! check_out {
    ($x:expr, $expected:expr, $tag:expr) => {{
        let x = $x;
        assert_eq!(format!("{x}"), $expected, "{}", $tag);
    }};
}

mod doc_lu_solve {
    use super::*;

    const VEC_X: &str = "[ 2 0.5]";
    const MAT_X: &str = "[[ 2 1]\n [ 0.5 1.5]]";
    const MAT_XT: &str = "[[ 1.25 0]\n [ 1.5 2]]";

    #[test]
    fn doc_lu_solve_primary_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // A = [[2, 0], [1, 2]], b = [4, 3]: exact solution x = [2, 0.5]
        let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
        let packed = rt::linalg::lu_factor(&a);

        let x = rt::linalg::lu_solve((&packed.lu, &packed.piv, &b));
        let x_text = format!("x = {x}");
        println!("{x_text}");
        assert_eq!(x_text, "x = [ 2 0.5]");
        assert_eq!(format!("{:?}", x.shape()), "[2]");
        check_vec_residual(a.view(), x.view(), b.view(), NoTrans, "primary");
        // the read-only right-hand side is untouched and the solution is fresh
        assert_eq!(format!("{b}"), "[ 4 3]");
        assert_ne!(x.storage().as_ptr(), b.storage().as_ptr());

        // explicit `NoTrans` is the same as the omitted flag
        let x_n = rt::linalg::lu_solve((&packed.lu, &packed.piv, &b, NoTrans));
        assert_eq!(format!("{x_n}"), VEC_X);

        // the fallible anchor agrees
        let x_f = rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b)).unwrap();
        assert_eq!(format!("{x_f}"), VEC_X);
    }

    #[test]
    fn doc_lu_solve_matrix_and_trans_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
        // B = [[4, 2], [3, 4]]
        let bm = rt::asarray((vec![4.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let packed = rt::linalg::lu_factor(&a);

        // matrix right-hand side: A X = B
        let xm = rt::linalg::lu_solve((&packed.lu, &packed.piv, &bm));
        let xm_text = format!("X (A x = B) =\n{xm}");
        println!("{xm_text}");
        assert_eq!(xm_text, "X (A x = B) =\n[[ 2 1]\n [ 0.5 1.5]]");
        check_mat_residual(a.view(), xm.view(), bm.view(), NoTrans, "matrix rhs");

        // transposed system: A^T X = B
        let xt = rt::linalg::lu_solve((&packed.lu, &packed.piv, &bm, Trans));
        let xt_text = format!("X (A^T x = B) =\n{xt}");
        println!("{xt_text}");
        assert_eq!(xt_text, "X (A^T x = B) =\n[[ 1.25 0]\n [ 1.5 2]]");
        check_mat_residual(a.view(), xt.view(), bm.view(), Trans, "matrix trans");

        // vector right-hand side, transposed and conjugate-transposed (real data)
        let xtv = rt::linalg::lu_solve((&packed.lu, &packed.piv, &b, Trans));
        assert_eq!(format!("{xtv}"), "[ 1.25 1.5]");
        check_vec_residual(a.view(), xtv.view(), b.view(), Trans, "vector trans");
        let xcv = rt::linalg::lu_solve((&packed.lu, &packed.piv, &b, ConjTrans));
        assert_eq!(format!("{xcv}"), "[ 1.25 1.5]");
        check_vec_residual(a.view(), xcv.view(), b.view(), ConjTrans, "vector conjtrans");
        let xmt = rt::linalg::lu_solve((&packed.lu, &packed.piv, &bm, ConjTrans));
        assert!(rt::allclose(&xmt, &xt, Some(1e-15)), "conjtrans differs from trans for real data");

        // explicit `NoTrans` matches the omitted flag; input is untouched
        let xm_n = rt::linalg::lu_solve((&packed.lu, &packed.piv, &bm, NoTrans));
        assert_eq!(format!("{xm_n}"), format!("{xm}"));
        assert_eq!(format!("{bm}"), "[[ 4 2]\n [ 3 4]]");

        // the factor form of `lu` gives the same solutions as the packed form
        let factors = rt::linalg::lu(&a);
        let xm_f = rt::linalg::lu_solve((&factors, &bm));
        let xt_f = rt::linalg::lu_solve((&factors, &bm, Trans));
        assert_eq!(format!("{xm_f}"), MAT_X);
        assert_eq!(format!("{xt_f}"), MAT_XT);
        check_mat_residual(a.view(), xm_f.view(), bm.view(), NoTrans, "factor form matrix");
        check_mat_residual(a.view(), xt_f.view(), bm.view(), Trans, "factor form trans");
    }

    #[test]
    fn doc_lu_solve_forms_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
        let bm = rt::asarray((vec![4.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let packed = rt::linalg::lu_factor(&a);
        let factors = rt::linalg::lu(&a);

        // --- flat packed factors, read-only b, every ownership spelling ---
        check_out!(rt::linalg::lu_solve((&packed.lu, &packed.piv, &b)), VEC_X, "(&lu, &piv, &b)");
        check_out!(rt::linalg::lu_solve((&packed.lu, packed.piv.view(), &b)), VEC_X, "(&lu, piv.view(), &b)");
        check_out!(rt::linalg::lu_solve((packed.lu.view(), &packed.piv, &b)), VEC_X, "(lu.view(), &piv, &b)");
        check_out!(
            rt::linalg::lu_solve((packed.lu.view(), packed.piv.view(), b.view())),
            VEC_X,
            "(lu.view(), piv.view(), b.view())"
        );
        check_out!(rt::linalg::lu_solve((packed.lu.clone(), packed.piv.clone(), &b)), VEC_X, "(lu, piv, &b)");
        check_out!(rt::linalg::lu_solve((packed.lu.clone(), packed.piv.view(), &b)), VEC_X, "(lu, piv.view(), &b)");
        check_out!(rt::linalg::lu_solve((packed.lu.view(), packed.piv.clone(), &b)), VEC_X, "(lu.view(), piv, &b)");
        check_out!(
            rt::linalg::lu_solve((packed.lu.clone(), packed.piv.clone(), b.view())),
            VEC_X,
            "(lu, piv, b.view())"
        );
        check_out!(rt::linalg::lu_solve((&packed.lu, &packed.piv, &bm)), MAT_X, "(&lu, &piv, &bm)");
        check_out!(rt::linalg::lu_solve((&packed.lu, &packed.piv, &bm, Trans)), MAT_XT, "(&lu, &piv, &bm, Trans)");

        // --- flat packed factors, consumed b (mutable view and owned) ---
        let mut b_mut = b.to_owned();
        check_out!(rt::linalg::lu_solve((&packed.lu, &packed.piv, b_mut.view_mut())), VEC_X, "mut b, &lu, &piv");
        assert_eq!(format!("{b_mut}"), VEC_X);
        let mut b_mut = b.to_owned();
        check_out!(
            rt::linalg::lu_solve((&packed.lu, packed.piv.view(), b_mut.view_mut())),
            VEC_X,
            "mut b, &lu, piv.view()"
        );
        let mut b_mut = b.to_owned();
        check_out!(
            rt::linalg::lu_solve((packed.lu.view(), packed.piv.view(), b_mut.view_mut())),
            VEC_X,
            "mut b, lu.view(), piv.view()"
        );
        let mut b_mut = b.to_owned();
        check_out!(
            rt::linalg::lu_solve((packed.lu.clone(), packed.piv.clone(), b_mut.view_mut())),
            VEC_X,
            "mut b, lu, piv"
        );
        check_out!(rt::linalg::lu_solve((&packed.lu, &packed.piv, b.to_owned())), VEC_X, "owned b, &lu, &piv");
        check_out!(
            rt::linalg::lu_solve((&packed.lu, packed.piv.view(), b.to_owned())),
            VEC_X,
            "owned b, &lu, piv.view()"
        );
        check_out!(
            rt::linalg::lu_solve((packed.lu.view(), &packed.piv, b.to_owned())),
            VEC_X,
            "owned b, lu.view(), &piv"
        );
        check_out!(rt::linalg::lu_solve((packed.lu.clone(), &packed.piv, b.to_owned())), VEC_X, "owned b, lu, &piv");
        check_out!(
            rt::linalg::lu_solve((packed.lu.clone(), packed.piv.view(), b.to_owned())),
            VEC_X,
            "owned b, lu, piv.view()"
        );
        check_out!(
            rt::linalg::lu_solve((packed.lu.clone(), packed.piv.clone(), b.to_owned())),
            VEC_X,
            "owned b, lu, piv"
        );
        check_out!(rt::linalg::lu_solve((&packed.lu, &packed.piv, bm.to_owned(), Trans)), MAT_XT, "owned bm, Trans");

        // mutable views of the factors with a consumed b are accepted; the
        // factors themselves are only read
        let mut lu_m = packed.lu.to_owned();
        let mut piv_m = packed.piv.to_owned();
        let mut bm_m = bm.to_owned();
        {
            let x = rt::linalg::lu_solve((lu_m.view_mut(), piv_m.view_mut(), bm_m.view_mut()));
            assert_eq!(format!("{x}"), MAT_X);
        }
        assert_eq!(format!("{lu_m}"), format!("{}", packed.lu), "factors must be read-only");
        assert_eq!(piv_m.to_vec(), packed.piv.to_vec(), "factors must be read-only");
        assert_eq!(format!("{bm_m}"), MAT_X, "consumed b must be solved in place");

        // --- nested SciPy form ((lu, piv), b[, trans]) ---
        check_out!(rt::linalg::lu_solve(((&packed.lu, &packed.piv), &b)), VEC_X, "((&lu, &piv), &b)");
        check_out!(rt::linalg::lu_solve(((&packed.lu, &packed.piv), &b, NoTrans)), VEC_X, "((&lu, &piv), &b, NoTrans)");
        check_out!(
            rt::linalg::lu_solve(((packed.lu.view(), packed.piv.view()), &bm)),
            MAT_X,
            "((lu.view(), piv.view()), &bm)"
        );
        check_out!(rt::linalg::lu_solve(((&packed.lu, &packed.piv), &bm, Trans)), MAT_XT, "((&lu, &piv), &bm, Trans)");
        check_out!(rt::linalg::lu_solve(((&packed.lu, &packed.piv), b.to_owned())), VEC_X, "((&lu, &piv), owned b)");
        let mut bm_m = bm.to_owned();
        {
            let x = rt::linalg::lu_solve(((&packed.lu, &packed.piv), bm_m.view_mut(), Trans));
            assert_eq!(format!("{x}"), MAT_XT);
        }
        assert_eq!(format!("{bm_m}"), MAT_XT, "nested consumed b must be solved in place");

        // --- `LuFactorResult` by reference and by value ---
        check_out!(rt::linalg::lu_solve((&packed, &b)), VEC_X, "(&factors, &b)");
        check_out!(rt::linalg::lu_solve((&packed, &b, NoTrans)), VEC_X, "(&factors, &b, NoTrans)");
        check_out!(rt::linalg::lu_solve((&packed, b.view())), VEC_X, "(&factors, b.view())");
        check_out!(rt::linalg::lu_solve((&packed, b.to_owned())), VEC_X, "(&factors, owned b)");
        check_out!(rt::linalg::lu_solve((&packed, &bm)), MAT_X, "(&factors, &bm)");
        check_out!(rt::linalg::lu_solve((&packed, &bm, Trans)), MAT_XT, "(&factors, &bm, Trans)");
        let mut bm_m = bm.to_owned();
        {
            let x = rt::linalg::lu_solve((&packed, bm_m.view_mut()));
            assert_eq!(format!("{x}"), MAT_X);
        }
        assert_eq!(format!("{bm_m}"), MAT_X);
        check_out!(rt::linalg::lu_solve((rt::linalg::lu_factor(&a), &b)), VEC_X, "(owned factors, &b)");
        check_out!(
            rt::linalg::lu_solve((rt::linalg::lu_factor(&a), b.to_owned(), Trans)),
            "[ 1.25 1.5]",
            "(owned factors, owned b, Trans)"
        );
        check_out!(
            rt::linalg::lu_solve((rt::linalg::lu_factor(&a), &bm, Trans)),
            MAT_XT,
            "(owned factors, &bm, Trans)"
        );
        check_out!(
            rt::linalg::lu_solve((rt::linalg::lu_factor(&a), bm.to_owned())),
            MAT_X,
            "(owned factors, owned bm)"
        );

        // --- factor form of `lu`: `&LuResult` only, requires unpermuted factors ---
        check_out!(rt::linalg::lu_solve((&factors, &b)), VEC_X, "(&LuResult, &b)");
        check_out!(rt::linalg::lu_solve((&factors, &b, NoTrans)), VEC_X, "(&LuResult, &b, NoTrans)");
        check_out!(rt::linalg::lu_solve((&factors, &b, Trans)), "[ 1.25 1.5]", "(&LuResult, &b, Trans)");
        check_out!(rt::linalg::lu_solve((&factors, b.view())), VEC_X, "(&LuResult, b.view())");
        check_out!(rt::linalg::lu_solve((&factors, b.to_owned())), VEC_X, "(&LuResult, owned b)");
        check_out!(rt::linalg::lu_solve((&factors, &bm)), MAT_X, "(&LuResult, &bm)");
        check_out!(rt::linalg::lu_solve((&factors, &bm, Trans)), MAT_XT, "(&LuResult, &bm, Trans)");
        check_out!(rt::linalg::lu_solve((&factors, bm.to_owned(), Trans)), MAT_XT, "(&LuResult, owned bm, Trans)");
        let mut bm_m = bm.to_owned();
        {
            let x = rt::linalg::lu_solve((&factors, bm_m.view_mut()));
            assert_eq!(format!("{x}"), MAT_X);
        }
        assert_eq!(format!("{bm_m}"), MAT_X);

        // --- value forms of the fallible anchor ---
        check_out!(rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b)).unwrap(), VEC_X, "lu_solve_f packed");
        check_out!(rt::linalg::lu_solve_f((&packed, b.to_owned())).unwrap(), VEC_X, "lu_solve_f factors");
        check_out!(rt::linalg::lu_solve_f((&factors, &bm, Trans)).unwrap(), MAT_XT, "lu_solve_f factor form, Trans");

        // everything read-only is untouched
        assert_eq!(format!("{a}"), "[[ 2 0]\n [ 1 2]]");
        assert_eq!(format!("{}", packed.lu), "[[ 2 0]\n [ 0.5 2]]");
        assert_eq!(format!("{}", packed.piv), "[ 0 1]");
        assert_eq!(format!("{bm}"), "[[ 4 2]\n [ 3 4]]");
    }

    #[test]
    fn doc_lu_solve_stack_openblas() {
        // A0 = [[2, 0], [1, 2]] and A1 = [[2, 1], [4, 3]]
        let data = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];

        // ---------- row-major stack: batch axes lead ----------
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row));
        let packed_row = rt::linalg::lu_factor(&a_row);

        // with 3-D factors, a 2-D b is a batch of vectors: b = [[4, 3], [1, 1]]
        let b_row = rt::asarray((vec![4.0_f64, 3.0, 1.0, 1.0], [2, 2].c(), &row));
        let x_row = rt::linalg::lu_solve((&packed_row.lu, &packed_row.piv, &b_row));
        let x_text = format!("x =\n{x_row}");
        println!("{x_text}");
        assert_eq!(x_text, "x =\n[[ 2 0.5]\n [ 1 -1]]");
        assert_eq!(format!("{:?}", x_row.shape()), "[2, 2]");
        for kk in 0..2 {
            check_vec_residual(
                a_row.i((kk, .., ..)),
                x_row.i((kk, ..)),
                b_row.i((kk, ..)),
                NoTrans,
                &format!("row stack vector, batch {kk}"),
            );
        }

        // a 3-D b is a batch of matrices: B0 = [[4, 2], [3, 4]], B1 = [[1, 0], [1, 1]]
        let bm_row = rt::asarray((vec![4.0_f64, 2.0, 3.0, 4.0, 1.0, 0.0, 1.0, 1.0], [2, 2, 2].c(), &row));
        let xm_row = rt::linalg::lu_solve((&packed_row.lu, &packed_row.piv, &bm_row));
        let xm_text = format!("X =\n{xm_row}");
        println!("{xm_text}");
        assert_eq!(xm_text, "X =\n[[[ 2 1]\n  [ 0.5 1.5]]\n\n [[ 1 -0.5]\n  [ -1 1]]]");
        assert_eq!(format!("{:?}", xm_row.shape()), "[2, 2, 2]");
        for kk in 0..2 {
            check_mat_residual(
                a_row.i((kk, .., ..)),
                xm_row.i((kk, .., ..)),
                bm_row.i((kk, .., ..)),
                NoTrans,
                &format!("row stack matrix, batch {kk}"),
            );
        }

        // stacked transposed solves
        let xt_row = rt::linalg::lu_solve((&packed_row.lu, &packed_row.piv, &b_row, Trans));
        assert_eq!(format!("{xt_row}"), "[[ 1.25 1.5]\n [ -0.5 0.5]]");
        for kk in 0..2 {
            check_vec_residual(
                a_row.i((kk, .., ..)),
                xt_row.i((kk, ..)),
                b_row.i((kk, ..)),
                Trans,
                &format!("row stack vector trans, batch {kk}"),
            );
        }
        let xtm_row = rt::linalg::lu_solve((&packed_row.lu, &packed_row.piv, &bm_row, Trans));
        assert_eq!(format!("{xtm_row}"), "[[[ 1.25 0]\n  [ 1.5 2]]\n\n [[ -0.5 -2]\n  [ 0.5 1]]]");
        for kk in 0..2 {
            check_mat_residual(
                a_row.i((kk, .., ..)),
                xtm_row.i((kk, .., ..)),
                bm_row.i((kk, .., ..)),
                Trans,
                &format!("row stack matrix trans, batch {kk}"),
            );
        }

        // a batch axis of size 1 broadcasts against the factors; read-only b
        // is required when the solution needs a larger batch
        let b_b1 = rt::asarray((vec![4.0_f64, 3.0], [1, 2].c(), &row));
        let x_b1 = rt::linalg::lu_solve((&packed_row.lu, &packed_row.piv, &b_b1));
        let xb1_text = format!("broadcast x =\n{x_b1}");
        println!("{xb1_text}");
        assert_eq!(xb1_text, "broadcast x =\n[[ 2 0.5]\n [ 4.5 -5]]");
        for kk in 0..2 {
            check_vec_residual(
                a_row.i((kk, .., ..)),
                x_b1.i((kk, ..)),
                b_b1.i((0, ..)),
                NoTrans,
                &format!("row stack b broadcast, batch {kk}"),
            );
        }
        assert_eq!(format!("{b_b1}"), "[[ 4 3]]");

        // sharing one matrix across the stack needs a size-1 batch axis:
        // a 2-D b would be read as a batch of vectors, not a shared matrix
        // B = [[2, 1], [3, 4]] (chosen so both solutions have no zero entries)
        let bm_shared = rt::asarray((vec![2.0_f64, 1.0, 3.0, 4.0], [1, 2, 2].c(), &row));
        let xm_shared = rt::linalg::lu_solve((&packed_row.lu, &packed_row.piv, &bm_shared));
        let xms_text = format!("shared matrix x =\n{xm_shared}");
        println!("{xms_text}");
        assert_eq!(xms_text, "shared matrix x =\n[[[ 1 0.5]\n  [ 1 1.75]]\n\n [[ 1.5 -0.5]\n  [ -1 2]]]");
        assert_eq!(format!("{:?}", xm_shared.shape()), "[2, 2, 2]");
        for kk in 0..2 {
            check_mat_residual(
                a_row.i((kk, .., ..)),
                xm_shared.i((kk, .., ..)),
                bm_shared.i((0, .., ..)),
                NoTrans,
                &format!("row stack shared matrix, batch {kk}"),
            );
        }
        assert_eq!(format!("{bm_shared}"), "[[[ 2 1]\n  [ 3 4]]]");

        // ---------- column-major stack: matrix axes lead ----------
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        // F-order data: A0 column-major [2, 1, 0, 2], A1 column-major [2, 4, 1, 3]
        let cdata = vec![2.0_f64, 1.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0];
        let a_col = rt::asarray((cdata, [2, 2, 2].f(), &col));
        let packed_col = rt::linalg::lu_factor(&a_col);

        // vector b of shape (N, batch), F-order: batch0 [4, 3], batch1 [1, 1]
        let b_col = rt::asarray((vec![4.0_f64, 3.0, 1.0, 1.0], [2, 2].f(), &col));
        let x_col = rt::linalg::lu_solve((&packed_col.lu, &packed_col.piv, &b_col));
        let x_text = format!("x =\n{x_col}");
        println!("{x_text}");
        assert_eq!(x_text, "x =\n[[ 2 1]\n [ 0.5 -1]]");
        assert_eq!(format!("{:?}", x_col.shape()), "[2, 2]");
        for kk in 0..2 {
            check_vec_residual(
                a_col.i((.., .., kk)),
                x_col.i((.., kk)),
                b_col.i((.., kk)),
                NoTrans,
                &format!("col stack vector, batch {kk}"),
            );
        }

        // matrix b of shape (N, K, batch): B0 = [[4, 2], [3, 4]], B1 = [[1, 0], [1, 1]]
        let bm_col = rt::asarray((vec![4.0_f64, 3.0, 2.0, 4.0, 1.0, 1.0, 0.0, 1.0], [2, 2, 2].f(), &col));
        let xm_col = rt::linalg::lu_solve((&packed_col.lu, &packed_col.piv, &bm_col));
        let xm_text = format!("X =\n{xm_col}");
        println!("{xm_text}");
        assert_eq!(format!("{:?}", xm_col.shape()), "[2, 2, 2]");
        for kk in 0..2 {
            check_mat_residual(
                a_col.i((.., .., kk)),
                xm_col.i((.., .., kk)),
                bm_col.i((.., .., kk)),
                NoTrans,
                &format!("col stack matrix, batch {kk}"),
            );
        }
        assert_eq!(format!("{xm_col}"), "[[[ 2 1]\n  [ 1 -0.5]]\n\n [[ 0.5 -1]\n  [ 1.5 1]]]");

        // stacked transposed solves in column-major layout
        let xt_col = rt::linalg::lu_solve((&packed_col.lu, &packed_col.piv, &b_col, Trans));
        assert_eq!(format!("{xt_col}"), "[[ 1.25 -0.5]\n [ 1.5 0.5]]");
        for kk in 0..2 {
            check_vec_residual(
                a_col.i((.., .., kk)),
                xt_col.i((.., kk)),
                b_col.i((.., kk)),
                Trans,
                &format!("col stack vector trans, batch {kk}"),
            );
        }
        let xtm_col = rt::linalg::lu_solve((&packed_col.lu, &packed_col.piv, &bm_col, Trans));
        assert_eq!(format!("{xtm_col}"), "[[[ 1.25 -0.5]\n  [ 0 -2]]\n\n [[ 1.5 0.5]\n  [ 2 1]]]");
        for kk in 0..2 {
            check_mat_residual(
                a_col.i((.., .., kk)),
                xtm_col.i((.., .., kk)),
                bm_col.i((.., .., kk)),
                Trans,
                &format!("col stack matrix trans, batch {kk}"),
            );
        }
    }

    #[test]
    fn doc_lu_solve_singular_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // singular factor [[1, 2], [2, 4]] with b = [1, 2]: no error, non-finite x
        let s = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let packed = rt::linalg::lu_factor(&s);
        println!("singular lu =\n{}\npiv = {}", packed.lu, packed.piv);
        let x = rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b)).expect("singular solve is not an error");
        println!("singular x = {x}");
        assert_eq!(format!("{:?}", x.shape()), "[2]");
        assert!(!x[[0]].is_finite() && !x[[1]].is_finite(), "singular solution must be non-finite");
        // the factor form behaves the same
        let factors = rt::linalg::lu(&s);
        let x_f = rt::linalg::lu_solve((&factors, &b));
        assert!(!x_f[[0]].is_finite() && !x_f[[1]].is_finite());

        // diagonal zero pivot: [[1, 0], [0, 0]] with b = [4, 3]
        let d = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let bd = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
        let packed_d = rt::linalg::lu_factor(&d);
        println!("diagonal singular lu =\n{}\npiv = {}", packed_d.lu, packed_d.piv);
        let xd = rt::linalg::lu_solve((&packed_d.lu, &packed_d.piv, &bd));
        println!("diagonal singular x = {xd}");
        assert!(!xd[[0]].is_finite() && !xd[[1]].is_finite(), "singular solution must be non-finite");

        // tied singular matrix [[1, 1], [1, 1]]: no error, non-finite x
        let t = rt::asarray((vec![1.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &device));
        let bt = rt::asarray((vec![1.0_f64, 1.0], [2].c(), &device));
        let packed_t = rt::linalg::lu_factor(&t);
        let xt = rt::linalg::lu_solve((&packed_t.lu, &packed_t.piv, &bt));
        println!("tied singular x = {xt}");
        assert!(!xt[[0]].is_finite() && !xt[[1]].is_finite(), "singular solution must be non-finite");
    }

    #[test]
    fn doc_lu_solve_ownership_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
        // B = [[4, 2], [3, 4]]
        let bm = rt::asarray((vec![4.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let packed = rt::linalg::lu_factor(&a);
        let packed_lu_text = format!("{}", packed.lu);
        let packed_piv_vec = packed.piv.to_vec();

        // read-only factors and read-only b: b untouched, x fresh
        let x_ro = rt::linalg::lu_solve((&packed.lu, &packed.piv, &bm));
        assert_eq!(format!("{x_ro}"), MAT_X);
        assert_ne!(x_ro.storage().as_ptr(), bm.storage().as_ptr(), "read-only b must not be aliased");
        assert_eq!(format!("{bm}"), "[[ 4 2]\n [ 3 4]]");
        assert_eq!(format!("{}", packed.lu), packed_lu_text);
        assert_eq!(packed.piv.to_vec(), packed_piv_vec);

        // read-only b via view
        let x_view = rt::linalg::lu_solve((packed.lu.view(), packed.piv.view(), bm.view()));
        assert_eq!(format!("{x_view}"), MAT_X);
        assert_ne!(x_view.storage().as_ptr(), bm.storage().as_ptr());

        // owned factors with read-only b: factors consumed, b untouched, x fresh
        let x_of = rt::linalg::lu_solve((packed.lu.to_owned(), packed.piv.to_owned(), &b));
        assert_eq!(format!("{x_of}"), VEC_X);
        assert_ne!(x_of.storage().as_ptr(), b.storage().as_ptr());

        // mutable b in device order: solved in place, x aliases b
        let mut b_mut = b.to_owned();
        let ptr_b = b_mut.storage().as_ptr();
        {
            let x = rt::linalg::lu_solve((&packed.lu, &packed.piv, b_mut.view_mut()));
            assert_eq!(x.storage().as_ptr(), ptr_b, "in-place vector solve must alias b");
            assert_eq!(format!("{x}"), VEC_X);
        }
        assert_eq!(format!("{b_mut}"), VEC_X);
        println!("mutable vector b after solve: {b_mut}");

        let mut bm_mut = bm.to_owned();
        let ptr_bm = bm_mut.storage().as_ptr();
        {
            let x = rt::linalg::lu_solve((&packed.lu, &packed.piv, bm_mut.view_mut()));
            assert_eq!(x.storage().as_ptr(), ptr_bm, "in-place matrix solve must alias b");
            assert_eq!(format!("{x}"), MAT_X);
        }
        println!("mutable matrix b after solve:\n{bm_mut}");
        assert_eq!(format!("{bm_mut}"), MAT_X);

        // off-order mutable matrix b: solved in a work buffer and written back
        // F-order data for B = [[4, 2], [3, 4]] is [4, 3, 2, 4]
        let mut off = rt::asarray((vec![4.0_f64, 3.0, 2.0, 4.0], [2, 2].f(), &device));
        let ptr_off = off.storage().as_ptr();
        {
            let x = rt::linalg::lu_solve((&packed.lu, &packed.piv, off.view_mut()));
            assert_eq!(x.storage().as_ptr(), ptr_off, "off-order mutable solve must alias b");
            assert_eq!(format!("{x}"), MAT_X);
        }
        println!("off-order mutable b after solve:\n{off}");
        assert_eq!(format!("{off}"), MAT_X, "off-order mutable b must be written back");

        // owned b in device order: consumed, x aliases its buffer
        let b_owned = b.to_owned();
        let ptr_owned = b_owned.storage().as_ptr();
        let x_owned = rt::linalg::lu_solve((&packed.lu, &packed.piv, b_owned));
        assert_eq!(x_owned.storage().as_ptr(), ptr_owned, "owned b solve must alias b");
        assert_eq!(format!("{x_owned}"), VEC_X);

        // owned off-order b: consumed, x aliases its buffer and returns the solution
        let bm_owned = rt::asarray((vec![4.0_f64, 3.0, 2.0, 4.0], [2, 2].f(), &device));
        let ptr_bm_owned = bm_owned.storage().as_ptr();
        let x_bm_owned = rt::linalg::lu_solve((&packed.lu, &packed.piv, bm_owned));
        assert_eq!(x_bm_owned.storage().as_ptr(), ptr_bm_owned, "owned off-order b solve must alias b");
        assert_eq!(format!("{x_bm_owned}"), MAT_X);

        // mutable views of the factors are accepted with a consumed b and are
        // only read (they stay unchanged)
        let mut lu_m = packed.lu.to_owned();
        let mut piv_m = packed.piv.to_owned();
        let mut bm_m = bm.to_owned();
        {
            let x = rt::linalg::lu_solve((lu_m.view_mut(), piv_m.view_mut(), bm_m.view_mut()));
            assert_eq!(format!("{x}"), MAT_X);
        }
        assert_eq!(format!("{lu_m}"), packed_lu_text, "mutable factor view must stay unchanged");
        assert_eq!(piv_m.to_vec(), packed_piv_vec, "mutable pivot view must stay unchanged");
        assert_eq!(format!("{bm_m}"), MAT_X);

        // owned factors with owned b: consumed, both output values and alias follow b
        let b_owned2 = b.to_owned();
        let ptr_b2 = b_owned2.storage().as_ptr();
        let x_both = rt::linalg::lu_solve((packed.lu.to_owned(), packed.piv.to_owned(), b_owned2));
        assert_eq!(x_both.storage().as_ptr(), ptr_b2);
        assert_eq!(format!("{x_both}"), VEC_X);

        // factor form with owned b also solves in place and aliases b
        let factors = rt::linalg::lu(&a);
        let bm_owned2 = bm.to_owned();
        let ptr_bm2 = bm_owned2.storage().as_ptr();
        let x_factor = rt::linalg::lu_solve((&factors, bm_owned2));
        assert_eq!(x_factor.storage().as_ptr(), ptr_bm2, "factor form owned b must alias b");
        assert_eq!(format!("{x_factor}"), MAT_X);
    }

    #[test]
    fn doc_lu_solve_failures_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
        let bm = rt::asarray((vec![4.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let packed = rt::linalg::lu_factor(&a);

        // fewer than two axes in the factorization: InvalidLayout
        let v = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let piv1 = rt::asarray((vec![0usize, 1], [2].c(), &device));
        let err = rt::linalg::lu_solve_f((&v, &piv1, &b)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "packed 1-D factors");
        let bad = LuResult { p: Some(packed.piv.clone()), l: v.clone(), u: v.clone() };
        let err = rt::linalg::lu_solve_f((&bad, &b)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "factor form 1-D factors");

        // non-square packed factors: InvalidLayout
        let rect = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let rect_p = rt::linalg::lu_factor(&rect);
        let err = rt::linalg::lu_solve_f((&rect_p.lu, &rect_p.piv, &b)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "non-square packed factors");

        // non-square explicit factors (l and u both 2x3): InvalidLayout
        let bad = LuResult { p: Some(rect_p.piv.clone()), l: rect.clone(), u: rect.clone() };
        let err = rt::linalg::lu_solve_f((&bad, &b)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "non-square explicit factors");

        // l and u with different shapes: InvalidLayout
        let bad = LuResult { p: Some(packed.piv.clone()), l: packed.lu.clone(), u: packed.lu.i((..1, ..)).to_owned() };
        let err = rt::linalg::lu_solve_f((&bad, &b)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "l/u shape mismatch");

        // pivot / permutation sequence of the wrong length: InvalidLayout
        let short_piv = packed.piv.i(..1).to_owned();
        let err = rt::linalg::lu_solve_f((&packed.lu, &short_piv, &b)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "short packed piv");
        let bad = LuResult { p: Some(short_piv), l: packed.lu.clone(), u: packed.lu.clone() };
        let err = rt::linalg::lu_solve_f((&bad, &b)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "short explicit p");

        // right-hand side shape errors: InvalidLayout
        let b_short = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b_short)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "b row mismatch (vector)");
        let bm_short = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2].c(), &device));
        let err = rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &bm_short)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "b row mismatch (matrix)");
        let b_3d = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [1, 2, 2].c(), &device));
        let err = rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b_3d)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "b rank mismatch");

        // stacked batch errors: InvalidLayout
        let adata = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];
        let a_stack = rt::asarray((adata, [2, 2, 2].c(), &device));
        let packed_stack = rt::linalg::lu_factor(&a_stack);
        let b_bad_batch = rt::asarray((vec![4.0_f64, 3.0, 0.0, 0.0, 0.0, 0.0], [3, 2].c(), &device));
        let err = rt::linalg::lu_solve_f((&packed_stack.lu, &packed_stack.piv, &b_bad_batch)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "stack batch broadcast mismatch");
        let b_bad_row = rt::asarray((
            vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            [2, 3, 2].c(),
            &device,
        ));
        let err = rt::linalg::lu_solve_f((&packed_stack.lu, &packed_stack.piv, &b_bad_row)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "stack matrix row mismatch");

        // in-place solves cannot grow the batch of b: InvalidLayout
        let b_one = rt::asarray((vec![4.0_f64, 3.0], [1, 2].c(), &device));
        let mut b_one_mut = b_one.to_owned();
        let err = rt::linalg::lu_solve_f((&packed_stack.lu, &packed_stack.piv, b_one_mut.view_mut()))
            .map(|_| ())
            .unwrap_err();
        assert_invalid_layout!(err, "in-place batch grow (mutable vector b)");
        let err = rt::linalg::lu_solve_f((&packed_stack.lu, &packed_stack.piv, b_one.clone())).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "in-place batch grow (owned vector b)");

        // permuted `lu` factors have no `p` and cannot be solved from: InvalidValue
        let permuted = rt::linalg::lu((&a, true));
        let err = rt::linalg::lu_solve_f((&permuted, &b)).map(|_| ()).unwrap_err();
        assert_invalid_value!(err, "permuted factor form");
        let err = rt::linalg::lu_solve_f((&permuted, &bm, Trans)).map(|_| ()).unwrap_err();
        assert_invalid_value!(err, "permuted factor form, Trans");

        // conjugate-only `FlagTrans::CN` is not a solve transposition: InvalidValue
        let err = rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b, FlagTrans::CN)).map(|_| ()).unwrap_err();
        assert_invalid_value!(err, "FlagTrans::CN packed form");
        let factors = rt::linalg::lu(&a);
        let err = rt::linalg::lu_solve_f((&factors, &b, FlagTrans::CN)).map(|_| ()).unwrap_err();
        assert_invalid_value!(err, "FlagTrans::CN factor form");

        // success paths of the fallible anchor
        let ok_packed = rt::linalg::lu_solve_f((&packed.lu, &packed.piv, &b)).unwrap();
        assert_eq!(format!("{ok_packed}"), VEC_X);
        let ok_factor = rt::linalg::lu_solve_f((&factors, &bm, Trans)).unwrap();
        assert_eq!(format!("{ok_factor}"), MAT_XT);
    }

    #[test]
    fn doc_lu_solve_typed_dims_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);

        // 2-D static factors (`Ix2` / `Ix1` pivots) and static b
        let a: Tensor<f64, DeviceOpenBLAS, Ix2> =
            rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &row)).into_dim::<Ix2>();
        let b: Tensor<f64, DeviceOpenBLAS, Ix1> = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &row)).into_dim::<Ix1>();
        let bm: Tensor<f64, DeviceOpenBLAS, Ix2> =
            rt::asarray((vec![4.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &row)).into_dim::<Ix2>();
        let packed = rt::linalg::lu_factor(&a);

        // read-only b: the output is dynamic (`IxD`) even for static inputs
        let x_ro: Tensor<f64, DeviceOpenBLAS, IxD> = rt::linalg::lu_solve((&packed.lu, &packed.piv, &b));
        assert_eq!(format!("{x_ro}"), VEC_X);
        assert_eq!(format!("{:?}", x_ro.shape()), "[2]");
        let xm_ro: Tensor<f64, DeviceOpenBLAS, IxD> = rt::linalg::lu_solve((&packed.lu, &packed.piv, &bm));
        assert_eq!(format!("{xm_ro}"), MAT_X);

        // consumed b keeps b's static dimension type and aliases its buffer
        let b_owned = b.to_owned();
        let ptr_b = b_owned.storage().as_ptr();
        let x_owned: Tensor<f64, DeviceOpenBLAS, Ix1> = rt::linalg::lu_solve((&packed.lu, &packed.piv, b_owned));
        assert_eq!(x_owned.storage().as_ptr(), ptr_b);
        assert_eq!(format!("{x_owned}"), VEC_X);

        let bm_owned = bm.to_owned();
        let ptr_bm = bm_owned.storage().as_ptr();
        let xm_owned: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::linalg::lu_solve((&packed.lu, &packed.piv, bm_owned));
        assert_eq!(xm_owned.storage().as_ptr(), ptr_bm);
        assert_eq!(format!("{xm_owned}"), MAT_X);

        // `LuFactorResult` by value and the factor form preserve the same typing
        let x_val: Tensor<f64, DeviceOpenBLAS, Ix1> = rt::linalg::lu_solve((packed, b.to_owned()));
        assert_eq!(format!("{x_val}"), VEC_X);
        let packed = rt::linalg::lu_factor(&a);
        let x_val_ro: Tensor<f64, DeviceOpenBLAS, IxD> = rt::linalg::lu_solve((&packed, &bm));
        assert_eq!(format!("{x_val_ro}"), MAT_X);
        let factors = rt::linalg::lu(&a);
        let x_factor: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::linalg::lu_solve((&factors, bm.to_owned()));
        assert_eq!(format!("{x_factor}"), MAT_X);

        // 3-D static stack: factors `Ix3` + `Ix2` pivots; b vector form `Ix2`
        // (read-only -> `IxD`, owned -> `Ix2`) and b matrix form `Ix3`
        let a3: Tensor<f64, DeviceOpenBLAS, Ix3> =
            rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0], [2, 2, 2].c(), &row)).into_dim::<Ix3>();
        let b3: Tensor<f64, DeviceOpenBLAS, Ix2> =
            rt::asarray((vec![4.0_f64, 3.0, 1.0, 1.0], [2, 2].c(), &row)).into_dim::<Ix2>();
        let packed3 = rt::linalg::lu_factor(&a3);
        let x3_ro: Tensor<f64, DeviceOpenBLAS, IxD> = rt::linalg::lu_solve((&packed3.lu, &packed3.piv, &b3));
        assert_eq!(format!("{x3_ro}"), "[[ 2 0.5]\n [ 1 -1]]");
        let x3_owned: Tensor<f64, DeviceOpenBLAS, Ix2> =
            rt::linalg::lu_solve((&packed3.lu, &packed3.piv, b3.to_owned()));
        assert_eq!(format!("{x3_owned}"), "[[ 2 0.5]\n [ 1 -1]]");
        let bm3: Tensor<f64, DeviceOpenBLAS, Ix3> =
            rt::asarray((vec![4.0_f64, 2.0, 3.0, 4.0, 1.0, 0.0, 1.0, 1.0], [2, 2, 2].c(), &row)).into_dim::<Ix3>();
        let xm3_owned: Tensor<f64, DeviceOpenBLAS, Ix3> =
            rt::linalg::lu_solve((&packed3.lu, &packed3.piv, bm3.to_owned()));
        assert_eq!(format!("{:?}", xm3_owned.shape()), "[2, 2, 2]");
        let xm3_ro: Tensor<f64, DeviceOpenBLAS, IxD> = rt::linalg::lu_solve((&packed3.lu, &packed3.piv, &bm3));
        assert_eq!(format!("{:?}", xm3_ro.shape()), "[2, 2, 2]");
        check_mat_residual(
            a3.i((0, .., ..)),
            xm3_owned.i((0, .., ..)),
            bm3.i((0, .., ..)),
            NoTrans,
            "typed stack batch 0",
        );
        check_mat_residual(
            a3.i((1, .., ..)),
            xm3_owned.i((1, .., ..)),
            bm3.i((1, .., ..)),
            NoTrans,
            "typed stack batch 1",
        );
    }

    #[test]
    fn doc_lu_solve_edge_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // 1x1 system, vector and matrix right-hand side
        let a1 = rt::asarray((vec![4.0_f64], [1, 1].c(), &device));
        let p1 = rt::linalg::lu_factor(&a1);
        let x1 = rt::linalg::lu_solve((&p1.lu, &p1.piv, &rt::asarray((vec![8.0_f64], [1].c(), &device))));
        let x1_text = format!("1x1 x = {x1}");
        println!("{x1_text}");
        assert_eq!(x1_text, "1x1 x = [ 2]");
        let x1m = rt::linalg::lu_solve((&p1.lu, &p1.piv, &rt::asarray((vec![8.0_f64, 4.0], [1, 2].c(), &device))));
        assert_eq!(format!("{x1m}"), "[[ 2 1]]");
        let x1t = rt::linalg::lu_solve((&p1.lu, &p1.piv, &rt::asarray((vec![8.0_f64], [1].c(), &device)), Trans));
        assert_eq!(format!("{x1t}"), "[ 2]");

        // 3x3 with pivots: solution satisfies the residual and agrees with the
        // factor form; the values themselves are not exact binary fractions
        let a3 = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
        let b3 = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let p3 = rt::linalg::lu_factor(&a3);
        let x3 = rt::linalg::lu_solve((&p3.lu, &p3.piv, &b3));
        check_vec_residual(a3.view(), x3.view(), b3.view(), NoTrans, "3x3 vector");
        let factors3 = rt::linalg::lu(&a3);
        let x3_f = rt::linalg::lu_solve((&factors3, &b3));
        assert!(rt::allclose(&x3, &x3_f, Some(1e-13)), "packed and factor forms differ");
        let bm3 = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0, 1.0, 0.0], [3, 2].c(), &device));
        let xm3 = rt::linalg::lu_solve((&p3.lu, &p3.piv, &bm3));
        check_mat_residual(a3.view(), xm3.view(), bm3.view(), NoTrans, "3x3 matrix");
        let xtm3 = rt::linalg::lu_solve((&p3.lu, &p3.piv, &bm3, Trans));
        check_mat_residual(a3.view(), xtm3.view(), bm3.view(), Trans, "3x3 matrix trans");

        // broadcasting the factors: one factor against two right-hand sides
        let a_one = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [1, 2, 2].c(), &device));
        let p_one = rt::linalg::lu_factor(&a_one);
        let b_two = rt::asarray((vec![4.0_f64, 3.0, 2.0, 4.0], [2, 2].c(), &device));
        let x_two = rt::linalg::lu_solve((&p_one.lu, &p_one.piv, &b_two));
        let x_two_text = format!("factor broadcast x =\n{x_two}");
        println!("{x_two_text}");
        assert_eq!(x_two_text, "factor broadcast x =\n[[ 2 0.5]\n [ 1 1.5]]");
        for kk in 0..2 {
            check_vec_residual(
                a_one.i((0, .., ..)),
                x_two.i((kk, ..)),
                b_two.i((kk, ..)),
                NoTrans,
                &format!("factor broadcast, batch {kk}"),
            );
        }

        // zero-size square factors (0x0) and empty batches
        let z: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([0, 0], &device));
        let pz = rt::linalg::lu_factor(&z);
        let bz: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([0], &device));
        let xz = rt::linalg::lu_solve((&pz.lu, &pz.piv, &bz));
        let xz_text = format!("zero vector solve = {xz}");
        println!("{xz_text}");
        assert_eq!(xz_text, "zero vector solve = []");
        assert_eq!(format!("{:?}", xz.shape()), "[0]");
        let bz_m: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([0, 3], &device));
        let xz_m = rt::linalg::lu_solve((&pz.lu, &pz.piv, &bz_m));
        assert_eq!(format!("{:?}", xz_m.shape()), "[0, 3]");

        let az: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([0, 2, 2], &device));
        let pz_stack = rt::linalg::lu_factor(&az);
        let bz_stack: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([0, 2, 2], &device));
        let xz_stack = rt::linalg::lu_solve((&pz_stack.lu, &pz_stack.piv, &bz_stack));
        let xz_stack_text = format!("empty batch solve shape = {:?}", xz_stack.shape());
        println!("{xz_stack_text}");
        assert_eq!(xz_stack_text, "empty batch solve shape = [0, 2, 2]");
    }

    #[test]
    fn doc_lu_solve_paired_orders_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let data = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];
        let cdata = vec![2.0_f64, 1.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0];
        let a_row = rt::asarray((data, [2, 2, 2].c(), &row));
        let a_col = rt::asarray((cdata, [2, 2, 2].f(), &col));
        // one vector right-hand side per factor slice
        let b_row = rt::asarray((vec![4.0_f64, 3.0, 1.0, 1.0], [2, 2].c(), &row));
        let b_col = rt::asarray((vec![4.0_f64, 3.0, 1.0, 1.0], [2, 2].f(), &col));
        let f_row = rt::linalg::lu_factor(&a_row);
        let f_col = rt::linalg::lu_factor(&a_col);
        let x_row = rt::linalg::lu_solve((&f_row.lu, &f_row.piv, &b_row));
        let x_col = rt::linalg::lu_solve((&f_col.lu, &f_col.piv, &b_col));
        println!("{x_row}");
        assert_eq!(format!("{x_row}"), "[[ 2 0.5]\n [ 1 -1]]");
        println!("{x_col}");
        assert_eq!(format!("{x_col}"), "[[ 2 1]\n [ 0.5 -1]]");
    }
}
