//! `doc_draft` twins for the `solve_triangular` anchor docstring (`src/docs/solve_triangular.md`).
//!
//! Every displayed output of the docstring originates here: the tests print the
//! value and assert the exact `Display` string, and solutions are checked by
//! the shape-checked residual `T x == b` within `1e-12`, where `T` is the
//! selected triangle of the input matrix.
//!
//! Both backends are exercised in one binary (the crate dev-dependencies enable
//! the `faer` and `openblas` features of `rstsr`):
//! `cargo test -p rstsr-linalg-traits --test doc_draft --release --features faer --
//! --test-threads=1 --nocapture`.
//!
//! The primary example uses the deliberately non-triangular
//! `A = [[2, 100], [1, 4]]` so that the default `uplo` and the ignored triangle
//! are visible in the numeric output: under a row-major device the default
//! reads the lower triangle `[[2, 0], [1, 4]]` (solution `[1, 1.25]` for
//! `b = [2, 6]`), under a column-major device the default reads the upper
//! triangle `[[2, 100], [0, 4]]` (solution `[-74, 1.5]`).

use num::Complex;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `allclose` within `1e-12`.
macro_rules! assert_allclose {
    ($a:expr, $b:expr) => {{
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
        assert!(rt::allclose(&av, &bv, Some(1e-12)), "element mismatch, shapes {:?} vs {:?}", av.shape(), bv.shape());
    }};
}

/// Shape-checked residual `a @ x == b` within `1e-12` (matrix or vector `b`).
macro_rules! assert_residual {
    ($a:expr, $x:expr, $b:expr) => {{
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
        assert!(rt::allclose(&axv, &bv, Some(1e-12)), "residual too large:\n{axv}\nvs\n{bv}");
    }};
}

/// `MIXED = [[2, 100], [1, 4]]`; only the selected triangle is read.
const MIXED: [f64; 4] = [2.0, 100.0, 1.0, 4.0];
/// `2 * MIXED`.
const MIXED2: [f64; 4] = [4.0, 200.0, 2.0, 8.0];
/// `4 * MIXED`.
const MIXED4: [f64; 4] = [8.0, 400.0, 4.0, 16.0];

/// Lower triangle read from `MIXED`: `[[2, 0], [1, 4]]`; solution of `L x = [2, 6]` is `[1, 1.25]`.
const LOWER: [f64; 4] = [2.0, 0.0, 1.0, 4.0];
/// `2 L`.
const LOWER2: [f64; 4] = [4.0, 0.0, 2.0, 8.0];
/// `4 L`.
const LOWER4: [f64; 4] = [8.0, 0.0, 4.0, 16.0];
/// Upper triangle read from `MIXED`: `[[2, 100], [0, 4]]`; solution of `U x = [2, 6]` is `[-74,
/// 1.5]`.
const UPPER: [f64; 4] = [2.0, 100.0, 0.0, 4.0];
/// `2 U`.
const UPPER2: [f64; 4] = [4.0, 200.0, 0.0, 8.0];
/// `4 U`.
const UPPER4: [f64; 4] = [8.0, 400.0, 0.0, 16.0];

/// `B = [[2, 4], [6, 8]]`; `L X = B` gives `[[1, 2], [1.25, 1.5]]`.
const B: [f64; 4] = [2.0, 4.0, 6.0, 8.0];
/// `b = [2, 6]`; `L x = b` gives `[1, 1.25]`, `U x = b` gives `[-74, 1.5]`.
const BV: [f64; 2] = [2.0, 6.0];

/// Row-major flattening of a stack of 2x2 matrices.
fn row_flat(mats: &[[f64; 4]]) -> Vec<f64> {
    mats.iter().flatten().copied().collect()
}

/// Column-major flattening of a stack of 2x2 matrices.
fn col_flat(mats: &[[f64; 4]]) -> Vec<f64> {
    mats.iter().flat_map(|m| [m[0], m[2], m[1], m[3]]).collect()
}

mod doc_solve_triangular {
    use super::*;

    #[test]
    fn doc_solve_triangular_basic_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((MIXED.to_vec(), [2, 2].c(), &device));
        let lower = rt::asarray((LOWER.to_vec(), [2, 2].c(), &device));
        let upper = rt::asarray((UPPER.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &device));
        let (a_before, b_before, bv_before) = (a.clone(), b.clone(), bv.clone());

        // RowMajor default uplo is Lower: the upper entry 100 is never read
        let x = rt::linalg::solve_triangular((&a, &bv));
        println!("default (Lower under RowMajor) vector solution:\n{x}");
        assert_eq!(format!("{x}"), "[ 1 1.25]");
        println!("vector solution shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2]");
        assert_residual!(&lower, &x, &bv);

        // explicit Lower and Upper on the same mixed matrix
        let x_l = rt::linalg::solve_triangular((a.view(), bv.view(), Lower));
        println!("explicit Lower vector solution:\n{x_l}");
        assert_eq!(format!("{x_l}"), "[ 1 1.25]");
        assert_residual!(&lower, &x_l, &bv);

        let x_u = rt::linalg::solve_triangular((a.view(), bv.view(), Upper));
        println!("explicit Upper vector solution:\n{x_u}");
        assert_eq!(format!("{x_u}"), "[ -74 1.5]");
        assert_residual!(&upper, &x_u, &bv);

        // matrix right-hand side: `A X = B`
        let xm = rt::linalg::solve_triangular((&a, &b));
        println!("default (Lower) matrix solution:\n{xm}");
        assert_eq!(format!("{xm}"), "[[ 1 2]\n [ 1.25 1.5]]");
        println!("matrix solution shape: {:?}", xm.shape());
        assert_eq!(format!("{:?}", xm.shape()), "[2, 2]");
        assert_residual!(&lower, &xm, &b);

        let xm_u = rt::linalg::solve_triangular((a.view(), b.view(), Upper));
        println!("explicit Upper matrix solution:\n{xm_u}");
        assert_eq!(format!("{xm_u}"), "[[ -74 -98]\n [ 1.5 2]]");
        assert_residual!(&upper, &xm_u, &b);

        // owned inputs: both consumed, solution is the owned b buffer
        let b_owned = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_owned_ptr = b_owned.as_ptr();
        let x_owned = rt::linalg::solve_triangular((a.to_owned(), b_owned, Lower));
        assert!(core::ptr::eq(x_owned.as_ptr(), b_owned_ptr));
        assert_eq!(format!("{x_owned}"), "[[ 1 2]\n [ 1.25 1.5]]");
        assert_residual!(&lower, &x_owned, &b);

        // the full-args spelling `(a, b, Option<FlagUpLo>)` selects the same triangles
        let x_none = rt::linalg::solve_triangular((a.view(), bv.view(), None::<FlagUpLo>));
        assert_eq!(format!("{x_none}"), "[ 1 1.25]");
        let x_some = rt::linalg::solve_triangular((a.view(), bv.view(), Some(Upper)));
        assert_eq!(format!("{x_some}"), "[ -74 1.5]");
        let xm_some = rt::linalg::solve_triangular((a.view(), b.view(), Some(Lower)));
        assert_eq!(format!("{xm_some}"), "[[ 1 2]\n [ 1.25 1.5]]");

        // the mixed coefficient matrix and the right-hand sides are untouched
        assert_allclose!(&a, &a_before);
        assert_allclose!(&b, &b_before);
        assert_allclose!(&bv, &bv_before);
    }

    #[test]
    fn doc_solve_triangular_default_uplo_by_order_faer() {
        // the default uplo follows the device order: RowMajor -> Lower,
        // ColMajor -> Upper; explicit flags select the same triangle regardless
        // of order.
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);

        let lower = rt::asarray((LOWER.to_vec(), [2, 2].c(), &row));
        let upper = rt::asarray((UPPER.to_vec(), [2, 2].c(), &row));
        let a_row = rt::asarray((MIXED.to_vec(), [2, 2].c(), &row));
        let bv_row = rt::asarray((BV.to_vec(), [2].c(), &row));
        let a_col = rt::asarray((col_flat(&[MIXED]), [2, 2].f(), &col));
        let bv_col = rt::asarray((BV.to_vec(), [2].c(), &col));
        let lower_c = rt::asarray((col_flat(&[LOWER]), [2, 2].f(), &col));
        let upper_c = rt::asarray((col_flat(&[UPPER]), [2, 2].f(), &col));

        let d_row = rt::linalg::solve_triangular((a_row.view(), bv_row.view()));
        println!("RowMajor default uplo solution:\n{d_row}");
        assert_eq!(format!("{d_row}"), "[ 1 1.25]");
        assert_residual!(&lower, &d_row, &bv_row);

        let d_col = rt::linalg::solve_triangular((a_col.view(), bv_col.view()));
        println!("ColMajor default uplo solution:\n{d_col}");
        assert_eq!(format!("{d_col}"), "[ -74 1.5]");
        assert_residual!(&upper_c, &d_col, &bv_col);

        let l_row = rt::linalg::solve_triangular((a_row.view(), bv_row.view(), Lower));
        let l_col = rt::linalg::solve_triangular((a_col.view(), bv_col.view(), Lower));
        println!("explicit Lower, RowMajor:\n{l_row}");
        println!("explicit Lower, ColMajor:\n{l_col}");
        assert_eq!(format!("{l_row}"), "[ 1 1.25]");
        assert_eq!(format!("{l_col}"), "[ 1 1.25]");
        assert_residual!(&lower, &l_row, &bv_row);
        assert_residual!(&lower_c, &l_col, &bv_col);

        let u_row = rt::linalg::solve_triangular((a_row.view(), bv_row.view(), Upper));
        let u_col = rt::linalg::solve_triangular((a_col.view(), bv_col.view(), Upper));
        println!("explicit Upper, RowMajor:\n{u_row}");
        println!("explicit Upper, ColMajor:\n{u_col}");
        assert_eq!(format!("{u_row}"), "[ -74 1.5]");
        assert_eq!(format!("{u_col}"), "[ -74 1.5]");
        assert_residual!(&upper, &u_row, &bv_row);
        assert_residual!(&upper_c, &u_col, &bv_col);
    }

    #[test]
    fn doc_solve_triangular_ownership_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((MIXED.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let lower = rt::asarray((LOWER.to_vec(), [2, 2].c(), &device));
        let a_before = a.clone();

        // read-only a and b: fresh output, distinct from both inputs
        let fresh = rt::linalg::solve_triangular((&a, &b));
        assert!(fresh.as_ptr() != a.as_ptr());
        assert!(fresh.as_ptr() != b.as_ptr());
        println!("read-only/read-only solution:\n{fresh}");
        assert_eq!(format!("{fresh}"), "[[ 1 2]\n [ 1.25 1.5]]");

        // owned b: consumed and returned as the solution buffer
        let b_owned = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_owned_ptr = b_owned.as_ptr();
        let x = rt::linalg::solve_triangular((&a, b_owned));
        assert!(core::ptr::eq(x.as_ptr(), b_owned_ptr), "owned b is the solution buffer");
        println!("owned b solution:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        assert_residual!(&lower, &x, &b);

        // mutable b: solved in place; the returned view aliases b's buffer
        let mut b_mut = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_mut_ptr = b_mut.as_ptr();
        {
            let x = rt::linalg::solve_triangular((&a, b_mut.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_mut_ptr));
            println!("mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
            assert_residual!(&lower, &x, &b);
        }
        println!("mutable b (after):\n{b_mut}");
        assert_eq!(format!("{b_mut}"), "[[ 1 2]\n [ 1.25 1.5]]");

        // off-order mutable b (f layout on a row-major device): faer follows
        // b's own preferred order and solves in place
        let mut b_off = rt::asarray((col_flat(&[B]), [2, 2].f(), &device));
        println!("off-order mutable b (before):\n{b_off}");
        let b_off_ptr = b_off.as_ptr();
        {
            let x = rt::linalg::solve_triangular((&a, b_off.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_off_ptr));
            println!("off-order mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        }
        println!("off-order mutable b (after):\n{b_off}");
        assert_eq!(format!("{b_off}"), "[[ 1 2]\n [ 1.25 1.5]]");

        // strided mutable b: work buffer solved and written back into the view
        let mut wide = rt::asarray((vec![2.0_f64, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0, 0.0], [2, 4].c(), &device));
        let wide_ptr = wide.as_ptr();
        println!("strided mutable b (view before):\n{}", wide.i((.., slice!(None, None, 2))).to_owned());
        {
            let mut b_view = wide.i_mut((.., slice!(None, None, 2)));
            let x = rt::linalg::solve_triangular((&a, b_view.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), wide_ptr));
            println!("strided mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        }
        println!("strided mutable b (wide after):\n{wide}");
        assert_eq!(format!("{wide}"), "[[ 1 0 2 0]\n [ 1.25 0 1.5 0]]");

        // owned/mutable a with a read-only b: accepted on faer, a untouched,
        // fresh output (this combination does not exist on the BLAS devices)
        let mut a_mut = rt::asarray((MIXED.to_vec(), [2, 2].c(), &device));
        let x = rt::linalg::solve_triangular((a_mut.view_mut(), b.view()));
        println!("mutable a + read-only b:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        assert_residual!(&lower, &x, &b);
        assert_allclose!(&a_mut, &a_before);
        let x = rt::linalg::solve_triangular((a.to_owned(), b.view()));
        println!("owned a + read-only b:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        assert!(x.as_ptr() != b.as_ptr());
        assert_residual!(&lower, &x, &b);

        // mutable a + mutable b / owned a + mutable b / mutable a + owned b
        let mut a_mut2 = rt::asarray((MIXED.to_vec(), [2, 2].c(), &device));
        let mut b_mut2 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_mut2_ptr = b_mut2.as_ptr();
        {
            let x = rt::linalg::solve_triangular((a_mut2.view_mut(), b_mut2.view_mut(), Lower));
            assert!(core::ptr::eq(x.as_ptr(), b_mut2_ptr));
            assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        }
        assert_allclose!(&a_mut2, &a_before);
        assert_eq!(format!("{b_mut2}"), "[[ 1 2]\n [ 1.25 1.5]]");
        let mut b_mut3 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_mut3_ptr = b_mut3.as_ptr();
        let x = rt::linalg::solve_triangular((a.to_owned(), b_mut3.view_mut(), Lower));
        assert!(core::ptr::eq(x.as_ptr(), b_mut3_ptr));
        assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        let mut a_mut3 = rt::asarray((MIXED.to_vec(), [2, 2].c(), &device));
        let b_owned2 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_owned2_ptr = b_owned2.as_ptr();
        let x = rt::linalg::solve_triangular((a_mut3.view_mut(), b_owned2));
        assert!(core::ptr::eq(x.as_ptr(), b_owned2_ptr));
        assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        assert_allclose!(&a_mut3, &a_before);

        // owned a + owned b: both consumed, solution is b's buffer
        let b_owned3 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_owned3_ptr = b_owned3.as_ptr();
        let x = rt::linalg::solve_triangular((a.to_owned(), b_owned3));
        assert!(core::ptr::eq(x.as_ptr(), b_owned3_ptr));
        println!("owned a + owned b:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        assert_residual!(&lower, &x, &b);
    }

    #[test]
    fn doc_solve_triangular_stacked_faer() {
        // --- RowMajor 3-slot stack: a slots MIXED, 2 MIXED, 4 MIXED ---
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let a3 = rt::asarray((row_flat(&[MIXED, MIXED2, MIXED4]), [3, 2, 2].c(), &row));
        let b3 = rt::asarray((row_flat(&[B, B, B]), [3, 2, 2].c(), &row));
        let lower3 = rt::asarray((row_flat(&[LOWER, LOWER2, LOWER4]), [3, 2, 2].c(), &row));
        let upper3 = rt::asarray((row_flat(&[UPPER, UPPER2, UPPER4]), [3, 2, 2].c(), &row));

        let x3 = rt::linalg::solve_triangular((a3.view(), b3.view()));
        println!("RowMajor stacked matrix solution (default Lower):\n{x3}");
        assert_eq!(
            format!("{x3}"),
            "[[[ 1 2]\n  [ 1.25 1.5]]\n\n [[ 0.5 1]\n  [ 0.625 0.75]]\n\n [[ 0.25 0.5]\n  [ 0.3125 0.375]]]"
        );
        println!("RowMajor stacked matrix shape: {:?}", x3.shape());
        assert_eq!(format!("{:?}", x3.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let (l_k, x_k, b_k) = (lower3.i(k).into_dim::<Ix2>(), x3.i(k).into_dim::<Ix2>(), b3.i(k).into_dim::<Ix2>());
            assert_residual!(&l_k, &x_k, &b_k);
        }

        let x3u = rt::linalg::solve_triangular((a3.view(), b3.view(), Upper));
        println!("RowMajor stacked matrix solution (explicit Upper):\n{x3u}");
        assert_eq!(
            format!("{x3u}"),
            "[[[ -74 -98]\n  [ 1.5 2]]\n\n [[ -37 -49]\n  [ 0.75 1]]\n\n [[ -18.5 -24.5]\n  [ 0.375 0.5]]]"
        );
        assert_eq!(format!("{:?}", x3u.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let (u_k, x_k, b_k) =
                (upper3.i(k).into_dim::<Ix2>(), x3u.i(k).into_dim::<Ix2>(), b3.i(k).into_dim::<Ix2>());
            assert_residual!(&u_k, &x_k, &b_k);
        }

        // a 1-D b broadcasts over the stack: output shape [3, 2]
        let bv = rt::asarray((BV.to_vec(), [2].c(), &row));
        let xv = rt::linalg::solve_triangular((a3.view(), bv.view()));
        println!("RowMajor stacked vector solution (default Lower):\n{xv}");
        assert_eq!(format!("{xv}"), "[[ 1 1.25]\n [ 0.5 0.625]\n [ 0.25 0.3125]]");
        println!("RowMajor stacked vector shape: {:?}", xv.shape());
        assert_eq!(format!("{:?}", xv.shape()), "[3, 2]");
        for k in 0..3 {
            let l_k = lower3.i(k).into_dim::<Ix2>();
            assert_residual!(&l_k, &xv.i(k), &bv);
        }
        let xvu = rt::linalg::solve_triangular((a3.view(), bv.view(), Upper));
        println!("RowMajor stacked vector solution (explicit Upper):\n{xvu}");
        assert_eq!(format!("{xvu}"), "[[ -74 1.5]\n [ -37 0.75]\n [ -18.5 0.375]]");
        for k in 0..3 {
            let u_k = upper3.i(k).into_dim::<Ix2>();
            assert_residual!(&u_k, &xvu.i(k), &bv);
        }

        // a rank-2 b against a rank-3 a is a matrix right-hand side on faer
        // (broadcast, shape [3, 2, 2]), not a batch of vectors
        let b1 = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let xm = rt::linalg::solve_triangular((a3.view(), b1.view()));
        assert_eq!(format!("{xm}"), format!("{x3}"));
        assert_eq!(format!("{:?}", xm.shape()), "[3, 2, 2]");

        // --- ColMajor 3-slot stack: matrix axes leading, batch trailing ---
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        let a_c = rt::asarray((col_flat(&[MIXED, MIXED2, MIXED4]), [2, 2, 3].f(), &col));
        let b_c = rt::asarray((col_flat(&[B, B, B]), [2, 2, 3].f(), &col));
        let lower_c = rt::asarray((col_flat(&[LOWER, LOWER2, LOWER4]), [2, 2, 3].f(), &col));
        let upper_c = rt::asarray((col_flat(&[UPPER, UPPER2, UPPER4]), [2, 2, 3].f(), &col));

        // ColMajor default uplo is Upper
        let x_c = rt::linalg::solve_triangular((a_c.view(), b_c.view()));
        println!("ColMajor stacked matrix solution (default Upper):\n{x_c}");
        assert_eq!(format!("{x_c}"), "[[[ -74 -37 -18.5]\n  [ -98 -49 -24.5]]\n\n [[ 1.5 0.75 0.375]\n  [ 2 1 0.5]]]");
        println!("ColMajor stacked matrix shape: {:?}", x_c.shape());
        assert_eq!(format!("{:?}", x_c.shape()), "[2, 2, 3]");
        for k in 0..3 {
            let u_k = upper_c.i((.., .., k)).into_dim::<Ix2>();
            let x_k = x_c.i((.., .., k)).into_dim::<Ix2>();
            let b_k = b_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&u_k, &x_k, &b_k);
        }

        let x_cl = rt::linalg::solve_triangular((a_c.view(), b_c.view(), Lower));
        println!("ColMajor stacked matrix solution (explicit Lower):\n{x_cl}");
        assert_eq!(
            format!("{x_cl}"),
            "[[[ 1 0.5 0.25]\n  [ 2 1 0.5]]\n\n [[ 1.25 0.625 0.3125]\n  [ 1.5 0.75 0.375]]]"
        );
        assert_eq!(format!("{:?}", x_cl.shape()), "[2, 2, 3]");
        for k in 0..3 {
            let l_k = lower_c.i((.., .., k)).into_dim::<Ix2>();
            let x_k = x_cl.i((.., .., k)).into_dim::<Ix2>();
            let b_k = b_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&l_k, &x_k, &b_k);
        }

        // 1-D b broadcast on ColMajor: output shape [M, batch] = [2, 3]
        let bv_c = rt::asarray((BV.to_vec(), [2].c(), &col));
        let xv_c = rt::linalg::solve_triangular((a_c.view(), bv_c.view()));
        println!("ColMajor stacked vector solution (default Upper):\n{xv_c}");
        assert_eq!(format!("{xv_c}"), "[[ -74 -37 -18.5]\n [ 1.5 0.75 0.375]]");
        println!("ColMajor stacked vector shape: {:?}", xv_c.shape());
        assert_eq!(format!("{:?}", xv_c.shape()), "[2, 3]");
        for k in 0..3 {
            let u_k = upper_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&u_k, &xv_c.i((.., k)), &bv_c);
        }
        let xv_cl = rt::linalg::solve_triangular((a_c.view(), bv_c.view(), Lower));
        println!("ColMajor stacked vector solution (explicit Lower):\n{xv_cl}");
        assert_eq!(format!("{xv_cl}"), "[[ 1 0.5 0.25]\n [ 1.25 0.625 0.3125]]");
        assert_eq!(format!("{:?}", xv_cl.shape()), "[2, 3]");
        for k in 0..3 {
            let l_k = lower_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&l_k, &xv_cl.i((.., k)), &bv_c);
        }
    }

    #[test]
    fn doc_solve_triangular_backend_rhs_rank_rules() {
        // the same `a` stack [MIXED, 2 MIXED] and `b` matrix [2, 2] mean
        // different problems on the two backends (same rank rule as
        // `solve_general`): faer reads a rank-2 b as a matrix right-hand side
        // and broadcasts it; the BLAS devices read it as two batch vectors
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        let a_st_r = rt::asarray((row_flat(&[MIXED, MIXED2]), [2, 2, 2].c(), &row));
        let b22_r = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let bv_r = rt::asarray((BV.to_vec(), [2].c(), &row));
        let a_st_b = rt::asarray((row_flat(&[MIXED, MIXED2]), [2, 2, 2].c(), &blas));
        let b22_b = rt::asarray((B.to_vec(), [2, 2].c(), &blas));
        let bv_b = rt::asarray((BV.to_vec(), [2].c(), &blas));
        let lower_r = rt::asarray((row_flat(&[LOWER, LOWER2]), [2, 2, 2].c(), &row));
        let lower_b = rt::asarray((row_flat(&[LOWER, LOWER2]), [2, 2, 2].c(), &blas));

        // faer: matrix right-hand side broadcast, output shape [2, 2, 2]
        let xf = rt::linalg::solve_triangular((a_st_r.view(), b22_r.view()));
        println!("faer a[2,2,2] + b[2,2]:\n{xf}");
        assert_eq!(format!("{xf}"), "[[[ 1 2]\n  [ 1.25 1.5]]\n\n [[ 0.5 1]\n  [ 0.625 0.75]]]");
        assert_eq!(format!("{:?}", xf.shape()), "[2, 2, 2]");
        for k in 0..2 {
            let (l_k, x_k) = (lower_r.i(k).into_dim::<Ix2>(), xf.i(k).into_dim::<Ix2>());
            assert_residual!(&l_k, &x_k, &b22_r);
        }

        // OpenBLAS: batched-vector form, output shape [2, 2]; the rows of b
        // are the right-hand sides of the two upper/lower solves
        let xb = rt::linalg::solve_triangular((a_st_b.view(), b22_b.view()));
        println!("OpenBLAS a[2,2,2] + b[2,2]:\n{xb}");
        assert_eq!(format!("{xb}"), "[[ 1 0.75]\n [ 1.5 0.625]]");
        assert_eq!(format!("{:?}", xb.shape()), "[2, 2]");
        assert_residual!(&lower_b.i(0).into_dim::<Ix2>(), &xb.i(0), &b22_b.i(0));
        assert_residual!(&lower_b.i(1).into_dim::<Ix2>(), &xb.i(1), &b22_b.i(1));

        // portable broadcast: a rank-3 b with a leading singleton batch is the
        // matrix form on both backends and broadcasts over `a`'s batch
        let b1_r = rt::asarray((row_flat(&[B]), [1, 2, 2].c(), &row));
        let b1_b = rt::asarray((row_flat(&[B]), [1, 2, 2].c(), &blas));
        let x1f = rt::linalg::solve_triangular((a_st_r.view(), b1_r.view()));
        let x1b = rt::linalg::solve_triangular((a_st_b.view(), b1_b.view()));
        println!("singleton-batch b (faer):\n{x1f}");
        println!("singleton-batch b (OpenBLAS):\n{x1b}");
        assert_eq!(format!("{x1f}"), format!("{xf}"));
        assert_eq!(format!("{x1b}"), format!("{xf}"));
        assert_eq!(format!("{:?}", x1b.shape()), "[2, 2, 2]");

        // faer accepts a 1-D b with a stacked a; OpenBLAS rejects it
        let xvf = rt::linalg::solve_triangular((a_st_r.view(), bv_r.view()));
        println!("faer a[2,2,2] + b[2] vector:\n{xvf}");
        assert_eq!(format!("{xvf}"), "[[ 1 1.25]\n [ 0.5 0.625]]");
        assert_eq!(format!("{:?}", xvf.shape()), "[2, 2]");
        for k in 0..2 {
            let l_k = lower_r.i(k).into_dim::<Ix2>();
            assert_residual!(&l_k, &xvf.i(k), &bv_r);
        }
        let err = rt::linalg::solve_triangular_f((a_st_b.view(), bv_b.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b must be (..., M, K) or (..., M) for a's rank"), "{msg}")
            },
            _ => unreachable!(),
        }

        // a stack of three with a 2x2 b: faer broadcasts, OpenBLAS fails on the
        // batch mismatch (two batch vectors against three matrices)
        let a_st3_r = rt::asarray((row_flat(&[MIXED, MIXED2, MIXED4]), [3, 2, 2].c(), &row));
        let a_st3_b = rt::asarray((row_flat(&[MIXED, MIXED2, MIXED4]), [3, 2, 2].c(), &blas));
        let xf3 = rt::linalg::solve_triangular((a_st3_r.view(), b22_r.view()));
        println!("faer a[3,2,2] + b[2,2]: shape {:?}", xf3.shape());
        assert_eq!(format!("{:?}", xf3.shape()), "[3, 2, 2]");
        let err = rt::linalg::solve_triangular_f((a_st3_b.view(), b22_b.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("Broadcasting failed"), "{msg}"),
            _ => unreachable!(),
        }
    }

    #[test]
    fn doc_solve_triangular_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let a = rt::asarray((MIXED.to_vec(), [2, 2].c(), &row));
        let lower = rt::asarray((LOWER.to_vec(), [2, 2].c(), &row));
        let upper = rt::asarray((UPPER.to_vec(), [2, 2].c(), &row));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &row));
        let a_before = a.clone();

        // basic vector and matrix solves
        let x = rt::linalg::solve_triangular((&a, &bv));
        println!("OpenBLAS default (Lower) vector solution:\n{x}");
        assert_eq!(format!("{x}"), "[ 1 1.25]");
        assert_residual!(&lower, &x, &bv);
        let x_u = rt::linalg::solve_triangular((a.view(), bv.view(), Upper));
        println!("OpenBLAS explicit Upper vector solution:\n{x_u}");
        assert_eq!(format!("{x_u}"), "[ -74 1.5]");
        assert_residual!(&upper, &x_u, &bv);
        let xm = rt::linalg::solve_triangular((&a, &b));
        println!("OpenBLAS default (Lower) matrix solution:\n{xm}");
        assert_eq!(format!("{xm}"), "[[ 1 2]\n [ 1.25 1.5]]");
        assert_residual!(&lower, &xm, &b);
        let xm_u = rt::linalg::solve_triangular((a.view(), b.view(), Upper));
        println!("OpenBLAS explicit Upper matrix solution:\n{xm_u}");
        assert_eq!(format!("{xm_u}"), "[[ -74 -98]\n [ 1.5 2]]");
        assert_residual!(&upper, &xm_u, &b);
        assert_allclose!(&a, &a_before);

        // off-order a input is read as its logical matrix
        let a_off = rt::asarray((col_flat(&[MIXED]), [2, 2].f(), &row));
        let x_off = rt::linalg::solve_triangular((a_off.view(), bv.view()));
        assert_eq!(format!("{x_off}"), "[ 1 1.25]");
        assert_residual!(&lower, &x_off, &bv);

        // ownership: owned b, mutable b, off-order write-back, strided write-back
        let b_owned = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let b_owned_ptr = b_owned.as_ptr();
        let x = rt::linalg::solve_triangular((&a, b_owned));
        assert!(core::ptr::eq(x.as_ptr(), b_owned_ptr));
        assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");

        let mut b_mut = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let b_mut_ptr = b_mut.as_ptr();
        {
            let x = rt::linalg::solve_triangular((&a, b_mut.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_mut_ptr));
            println!("OpenBLAS mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        }
        assert_eq!(format!("{b_mut}"), "[[ 1 2]\n [ 1.25 1.5]]");

        let mut b_off = rt::asarray((col_flat(&[B]), [2, 2].f(), &row));
        println!("OpenBLAS off-order mutable b (before):\n{b_off}");
        let b_off_ptr = b_off.as_ptr();
        {
            let x = rt::linalg::solve_triangular((&a, b_off.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_off_ptr));
            println!("OpenBLAS off-order mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        }
        println!("OpenBLAS off-order mutable b (after):\n{b_off}");
        assert_eq!(format!("{b_off}"), "[[ 1 2]\n [ 1.25 1.5]]");

        let mut wide = rt::asarray((vec![2.0_f64, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0, 0.0], [2, 4].c(), &row));
        {
            let mut b_view = wide.i_mut((.., slice!(None, None, 2)));
            let x = rt::linalg::solve_triangular((&a, b_view.view_mut()));
            println!("OpenBLAS strided mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        }
        println!("OpenBLAS strided mutable b (wide after):\n{wide}");
        assert_eq!(format!("{wide}"), "[[ 1 0 2 0]\n [ 1.25 0 1.5 0]]");

        // mutable a + mutable b, owned a + mutable b, mutable a + owned b,
        // owned a + owned b; a is never modified even in the mutable forms
        let mut a_mut = rt::asarray((MIXED.to_vec(), [2, 2].c(), &row));
        let mut b_mut2 = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        {
            let x = rt::linalg::solve_triangular((a_mut.view_mut(), b_mut2.view_mut()));
            assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");
        }
        assert_allclose!(&a_mut, &a_before);
        assert_eq!(format!("{b_mut2}"), "[[ 1 2]\n [ 1.25 1.5]]");
        let b_owned2 = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let b_owned2_ptr = b_owned2.as_ptr();
        let x = rt::linalg::solve_triangular((a.to_owned(), b_owned2));
        assert!(core::ptr::eq(x.as_ptr(), b_owned2_ptr));
        assert_eq!(format!("{x}"), "[[ 1 2]\n [ 1.25 1.5]]");

        // 3-slot RowMajor stack: default Lower and explicit Upper
        let a3 = rt::asarray((row_flat(&[MIXED, MIXED2, MIXED4]), [3, 2, 2].c(), &row));
        let b3 = rt::asarray((row_flat(&[B, B, B]), [3, 2, 2].c(), &row));
        let lower3 = rt::asarray((row_flat(&[LOWER, LOWER2, LOWER4]), [3, 2, 2].c(), &row));
        let upper3 = rt::asarray((row_flat(&[UPPER, UPPER2, UPPER4]), [3, 2, 2].c(), &row));
        let x3 = rt::linalg::solve_triangular((a3.view(), b3.view()));
        println!("OpenBLAS stacked matrix solution (default Lower):\n{x3}");
        assert_eq!(
            format!("{x3}"),
            "[[[ 1 2]\n  [ 1.25 1.5]]\n\n [[ 0.5 1]\n  [ 0.625 0.75]]\n\n [[ 0.25 0.5]\n  [ 0.3125 0.375]]]"
        );
        assert_eq!(format!("{:?}", x3.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let (l_k, x_k, b_k) = (lower3.i(k).into_dim::<Ix2>(), x3.i(k).into_dim::<Ix2>(), b3.i(k).into_dim::<Ix2>());
            assert_residual!(&l_k, &x_k, &b_k);
        }
        let x3u = rt::linalg::solve_triangular((a3.view(), b3.view(), Upper));
        println!("OpenBLAS stacked matrix solution (explicit Upper):\n{x3u}");
        assert_eq!(
            format!("{x3u}"),
            "[[[ -74 -98]\n  [ 1.5 2]]\n\n [[ -37 -49]\n  [ 0.75 1]]\n\n [[ -18.5 -24.5]\n  [ 0.375 0.5]]]"
        );
        for k in 0..3 {
            let (u_k, x_k, b_k) =
                (upper3.i(k).into_dim::<Ix2>(), x3u.i(k).into_dim::<Ix2>(), b3.i(k).into_dim::<Ix2>());
            assert_residual!(&u_k, &x_k, &b_k);
        }
        // batched-vector form for OpenBLAS needs `(batch, M)` = [3, 2]
        let bv3 = rt::asarray((vec![2.0_f64, 6.0, 2.0, 6.0, 2.0, 6.0], [3, 2].c(), &row));
        let xv3 = rt::linalg::solve_triangular((a3.view(), bv3.view()));
        println!("OpenBLAS stacked vector solution:\n{xv3}");
        assert_eq!(format!("{xv3}"), "[[ 1 1.25]\n [ 0.5 0.625]\n [ 0.25 0.3125]]");
        assert_eq!(format!("{:?}", xv3.shape()), "[3, 2]");
        for k in 0..3 {
            let l_k = lower3.i(k).into_dim::<Ix2>();
            assert_residual!(&l_k, &xv3.i(k), &bv3.i(k));
        }

        // 3-slot ColMajor stack: default Upper, explicit Lower, vector form
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_c = rt::asarray((col_flat(&[MIXED, MIXED2, MIXED4]), [2, 2, 3].f(), &col));
        let b_c = rt::asarray((col_flat(&[B, B, B]), [2, 2, 3].f(), &col));
        let lower_c = rt::asarray((col_flat(&[LOWER, LOWER2, LOWER4]), [2, 2, 3].f(), &col));
        let upper_c = rt::asarray((col_flat(&[UPPER, UPPER2, UPPER4]), [2, 2, 3].f(), &col));
        let x_c = rt::linalg::solve_triangular((a_c.view(), b_c.view()));
        println!("OpenBLAS ColMajor stacked matrix solution (default Upper):\n{x_c}");
        assert_eq!(format!("{x_c}"), "[[[ -74 -37 -18.5]\n  [ -98 -49 -24.5]]\n\n [[ 1.5 0.75 0.375]\n  [ 2 1 0.5]]]");
        assert_eq!(format!("{:?}", x_c.shape()), "[2, 2, 3]");
        for k in 0..3 {
            let u_k = upper_c.i((.., .., k)).into_dim::<Ix2>();
            let x_k = x_c.i((.., .., k)).into_dim::<Ix2>();
            let b_k = b_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&u_k, &x_k, &b_k);
        }
        let x_cl = rt::linalg::solve_triangular((a_c.view(), b_c.view(), Lower));
        println!("OpenBLAS ColMajor stacked matrix solution (explicit Lower):\n{x_cl}");
        assert_eq!(
            format!("{x_cl}"),
            "[[[ 1 0.5 0.25]\n  [ 2 1 0.5]]\n\n [[ 1.25 0.625 0.3125]\n  [ 1.5 0.75 0.375]]]"
        );
        for k in 0..3 {
            let l_k = lower_c.i((.., .., k)).into_dim::<Ix2>();
            let x_k = x_cl.i((.., .., k)).into_dim::<Ix2>();
            let b_k = b_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&l_k, &x_k, &b_k);
        }
        let bv_c = rt::asarray((vec![2.0_f64, 6.0, 2.0, 6.0, 2.0, 6.0], [2, 3].f(), &col));
        let xv_c = rt::linalg::solve_triangular((a_c.view(), bv_c.view()));
        println!("OpenBLAS ColMajor stacked vector solution (default Upper):\n{xv_c}");
        assert_eq!(format!("{xv_c}"), "[[ -74 -37 -18.5]\n [ 1.5 0.75 0.375]]");
        assert_eq!(format!("{:?}", xv_c.shape()), "[2, 3]");
        for k in 0..3 {
            let u_k = upper_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&u_k, &xv_c.i((.., k)), &bv_c.i((.., k)));
        }
    }

    #[test]
    fn doc_solve_triangular_refusals_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((MIXED.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &device));
        let _ = &b;

        // a must be at least 2-D and square
        let a1d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a1d.view(), bv.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("a must be at least 2-D, got 1"), "{msg}"),
            _ => unreachable!(),
        }
        let a_rect = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::solve_triangular_f((a_rect.view(), bv.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("a must be square, got 2x3"), "{msg}"),
            _ => unreachable!(),
        }

        // b must have at least 1 dimension, and its inner dimension must match
        let b0d = rt::from_scalar(1.0_f64, &device);
        let err = rt::linalg::solve_triangular_f((a.view(), b0d.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("b must have at least 1 dimension"), "{msg}"),
            _ => unreachable!(),
        }
        let b_vec3 = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::solve_triangular_f((a.view(), b_vec3.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("vector b length must match a"), "{msg}"),
            _ => unreachable!(),
        }
        let b_mat_3x2 = rt::asarray((vec![1.0_f64; 6], [3, 2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a.view(), b_mat_3x2.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b's row dimension must match a, got 3 vs 2"), "{msg}")
            },
            _ => unreachable!(),
        }

        // batch broadcast mismatch and in-place growth
        let a3 = rt::asarray((row_flat(&[MIXED, MIXED2, MIXED4]), [3, 2, 2].c(), &device));
        let b_stack2 = rt::asarray((row_flat(&[B, B]), [2, 2, 2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a3.view(), b_stack2.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("Broadcasting failed"), "{msg}"),
            _ => unreachable!(),
        }
        let mut b_small = rt::asarray((vec![2.0_f64, 4.0, 6.0, 8.0], [1, 2, 2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a3.view(), b_small.view_mut(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("an in-place solve needs the solution shape to equal b's shape"), "{msg}")
            },
            _ => unreachable!(),
        }
        let a2 = rt::asarray((row_flat(&[MIXED, MIXED2]), [2, 2, 2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a2.view(), bv.to_owned(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("an in-place solve needs the solution shape to equal b's shape"), "{msg}")
            },
            _ => unreachable!(),
        }

        // a zero diagonal is NOT diagnosed here: TRSM has no info channel, and
        // the faer triangular solve reciprocates the diagonal, so a 1x1 zero
        // matrix solves to `+inf` without an error
        let zero = rt::asarray((vec![0.0_f64], [1, 1].c(), &device));
        let b1 = rt::asarray((vec![2.0_f64], [1].c(), &device));
        let x = rt::linalg::solve_triangular((zero.view(), b1.view(), Lower));
        println!("singular triangular solution (faer):\n{x}");
        assert_eq!(format!("{x}"), "[ inf]");
        assert_eq!(format!("{:?}", x.shape()), "[1]");
        assert!(x[[0]].is_infinite());
        let x = rt::linalg::solve_triangular((zero.view(), b1.view(), Upper));
        println!("singular triangular solution, Upper (faer):\n{x}");
        assert_eq!(format!("{x}"), "[ inf]");
        assert!(x[[0]].is_infinite());
    }

    #[test]
    fn doc_solve_triangular_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((MIXED.to_vec(), [2, 2].c(), &device));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &device));

        let a1d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a1d.view(), bv.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("a must be at least 2-D, got 1"), "{msg}"),
            _ => unreachable!(),
        }
        let a_rect = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::solve_triangular_f((a_rect.view(), bv.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("a must be square, got 2x3"), "{msg}"),
            _ => unreachable!(),
        }

        let b0d = rt::from_scalar(1.0_f64, &device);
        let err = rt::linalg::solve_triangular_f((a.view(), b0d.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("b must have at least 1 dimension"), "{msg}"),
            _ => unreachable!(),
        }
        let b_vec3 = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::solve_triangular_f((a.view(), b_vec3.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b's row dimension must match a, got 3 vs 2"), "{msg}")
            },
            _ => unreachable!(),
        }
        let b_mat_3x2 = rt::asarray((vec![1.0_f64; 6], [3, 2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a.view(), b_mat_3x2.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // rank rule: a 1-D b is too short for a stacked a on the BLAS devices
        let a2 = rt::asarray((row_flat(&[MIXED, MIXED2]), [2, 2, 2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a2.view(), bv.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b must be (..., M, K) or (..., M) for a's rank"), "{msg}")
            },
            _ => unreachable!(),
        }

        // batch mismatch: a stack of three with a 2x2 b (two batch vectors)
        let a3 = rt::asarray((row_flat(&[MIXED, MIXED2, MIXED4]), [3, 2, 2].c(), &device));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a3.view(), b.view(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("Broadcasting failed"), "{msg}"),
            _ => unreachable!(),
        }

        // in-place solve cannot grow b's batch
        let mut b_small = rt::asarray((vec![2.0_f64, 4.0, 6.0, 8.0], [1, 2, 2].c(), &device));
        let err = rt::linalg::solve_triangular_f((a3.view(), b_small.view_mut(), Lower)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("in-place solve cannot grow b's batch"), "{msg}")
            },
            _ => unreachable!(),
        }

        // a zero diagonal is NOT diagnosed: TRSM has no info channel, and a 1x1
        // zero matrix solves to `+inf` without an error on the BLAS devices too
        let zero = rt::asarray((vec![0.0_f64], [1, 1].c(), &device));
        let b1 = rt::asarray((vec![2.0_f64], [1].c(), &device));
        let x = rt::linalg::solve_triangular((zero.view(), b1.view(), Lower));
        println!("singular triangular solution (OpenBLAS):\n{x}");
        assert_eq!(format!("{x}"), "[ inf]");
        assert_eq!(format!("{:?}", x.shape()), "[1]");
        assert!(x[[0]].is_infinite());
    }

    #[test]
    fn doc_solve_triangular_complex() {
        // the real mixed matrix carried in complex dtype; both backends solve
        // the same triangular system
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        let a_f = rt::asarray((
            vec![Complex::new(2.0_f64, 0.0), Complex::new(100.0, 0.0), Complex::new(1.0, 0.0), Complex::new(4.0, 0.0)],
            [2, 2].c(),
            &row,
        ));
        let bv_f = rt::asarray((vec![Complex::new(2.0_f64, 0.0), Complex::new(6.0, 0.0)], [2].c(), &row));
        let lower_f = rt::asarray((
            vec![Complex::new(2.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(1.0, 0.0), Complex::new(4.0, 0.0)],
            [2, 2].c(),
            &row,
        ));
        let upper_f = rt::asarray((
            vec![Complex::new(2.0_f64, 0.0), Complex::new(100.0, 0.0), Complex::new(0.0, 0.0), Complex::new(4.0, 0.0)],
            [2, 2].c(),
            &row,
        ));

        let xf = rt::linalg::solve_triangular((a_f.view(), bv_f.view(), Lower));
        println!("faer complex Lower solution:\n{xf}");
        assert_eq!(format!("{xf}"), "[ 1+0i 1.25+0i]");
        assert_residual!(&lower_f, &xf, &bv_f);
        let xfu = rt::linalg::solve_triangular((a_f.view(), bv_f.view(), Upper));
        println!("faer complex Upper solution:\n{xfu}");
        assert_eq!(format!("{xfu}"), "[ -74+0i 1.5+0i]");
        assert_residual!(&upper_f, &xfu, &bv_f);

        let a_b = rt::asarray((
            vec![Complex::new(2.0_f64, 0.0), Complex::new(100.0, 0.0), Complex::new(1.0, 0.0), Complex::new(4.0, 0.0)],
            [2, 2].c(),
            &blas,
        ));
        let bv_b = rt::asarray((vec![Complex::new(2.0_f64, 0.0), Complex::new(6.0, 0.0)], [2].c(), &blas));
        let lower_b = rt::asarray((
            vec![Complex::new(2.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(1.0, 0.0), Complex::new(4.0, 0.0)],
            [2, 2].c(),
            &blas,
        ));
        let upper_b = rt::asarray((
            vec![Complex::new(2.0_f64, 0.0), Complex::new(100.0, 0.0), Complex::new(0.0, 0.0), Complex::new(4.0, 0.0)],
            [2, 2].c(),
            &blas,
        ));

        let xb = rt::linalg::solve_triangular((a_b.view(), bv_b.view(), Lower));
        println!("OpenBLAS complex Lower solution:\n{xb}");
        assert_eq!(format!("{xb}"), "[ 1+0i 1.25+0i]");
        assert_residual!(&lower_b, &xb, &bv_b);
        let xbu = rt::linalg::solve_triangular((a_b.view(), bv_b.view(), Upper));
        println!("OpenBLAS complex Upper solution:\n{xbu}");
        assert_eq!(format!("{xbu}"), "[ -74+0i 1.5+0i]");
        assert_residual!(&upper_b, &xbu, &bv_b);
    }
}
