//! `doc_draft` twins for the `solve_general` anchor docstring (`src/docs/solve_general.md`).
//!
//! Every displayed output of the docstring originates here: the tests print the
//! value and assert the exact `Display` string, and solutions are checked by
//! the shape-checked residual `A x == b` within `1e-12`.
//!
//! Both backends are exercised in one binary (the crate dev-dependencies enable
//! the `faer` and `openblas` features of `rstsr`):
//! `cargo test -p rstsr-linalg-traits --test doc_draft --release --features faer --
//! --test-threads=1 --nocapture`.
//!
//! The primary example uses `A = [[0, 2], [4, 0]]` and `B = [[5, 6], [7, 8]]`,
//! whose solution `[[1.75, 2], [2.5, 3]]` is exact on both backends (faer solves
//! through an SVD and OpenBLAS through `GESV`; see the singular-matrix tests
//! for where they diverge).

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

/// `A = [[0, 2], [4, 0]]`; its inverse is `[[0, 0.25], [0.5, 0]]`.
const A: [f64; 4] = [0.0, 2.0, 4.0, 0.0];
/// `2 A = [[0, 4], [8, 0]]`.
const A2: [f64; 4] = [0.0, 4.0, 8.0, 0.0];
/// `4 A = [[0, 8], [16, 0]]`.
const A4: [f64; 4] = [0.0, 8.0, 16.0, 0.0];
/// `B = [[5, 6], [7, 8]]`; `A^{-1} B = [[1.75, 2], [2.5, 3]]`.
const B: [f64; 4] = [5.0, 6.0, 7.0, 8.0];
/// `B1 = [[2, 0], [0, 4]]`; `A^{-1} B1 = [[0, 1], [1, 0]]`.
const B1: [f64; 4] = [2.0, 0.0, 0.0, 4.0];
/// `2 B = [[10, 12], [14, 16]]`.
const B2: [f64; 4] = [10.0, 12.0, 14.0, 16.0];
/// `b = [4, 6]`; `A^{-1} b = [1.5, 2]`.
const BV: [f64; 2] = [4.0, 6.0];

/// Row-major flattening of a stack of 2x2 matrices.
fn row_flat(mats: &[[f64; 4]]) -> Vec<f64> {
    mats.iter().flatten().copied().collect()
}

/// Column-major flattening of a stack of 2x2 matrices.
fn col_flat(mats: &[[f64; 4]]) -> Vec<f64> {
    mats.iter().flat_map(|m| [m[0], m[2], m[1], m[3]]).collect()
}

mod doc_solve_general {
    use super::*;

    #[test]
    fn doc_solve_general_basic_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((A.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &device));
        let (a_before, b_before, bv_before) = (a.clone(), b.clone(), bv.clone());

        // matrix right-hand side: `A X = B`
        let x = rt::linalg::solve_general((&a, &b));
        println!("matrix solution:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        println!("matrix solution shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2, 2]");
        assert_residual!(&a, &x, &b);

        // read-only view spellings give the same result
        let x_view = rt::linalg::solve_general((a.view(), b.view()));
        assert_eq!(format!("{x_view}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert_residual!(&a, &x_view, &b);

        // vector right-hand side: `A x = b`
        let xv = rt::linalg::solve_general((&a, &bv));
        println!("vector solution:\n{xv}");
        assert_eq!(format!("{xv}"), "[ 1.5 2]");
        println!("vector solution shape: {:?}", xv.shape());
        assert_eq!(format!("{:?}", xv.shape()), "[2]");
        assert_residual!(&a, &xv, &bv);

        // an off-order (column-major) input is read as its logical matrix
        let a_off = rt::asarray((col_flat(&[A]), [2, 2].f(), &device));
        let x_off = rt::linalg::solve_general((a_off.view(), b.view()));
        println!("off-order A solution:\n{x_off}");
        assert_eq!(format!("{x_off}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert_residual!(&a_off, &x_off, &b);

        // neither right-hand side nor coefficient matrix is modified
        assert_allclose!(&a, &a_before);
        assert_allclose!(&b, &b_before);
        assert_allclose!(&bv, &bv_before);
    }

    #[test]
    fn doc_solve_general_ownership_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((A.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let a_before = a.clone();
        let expected = rt::asarray((vec![1.75_f64, 2.0, 2.5, 3.0], [2, 2].c(), &device));

        // read-only a and b: fresh output, distinct from both inputs
        let fresh = rt::linalg::solve_general((&a, &b));
        assert!(fresh.as_ptr() != a.as_ptr());
        assert!(fresh.as_ptr() != b.as_ptr());
        println!("read-only/read-only solution:\n{fresh}");
        assert_eq!(format!("{fresh}"), "[[ 1.75 2]\n [ 2.5 3]]");

        // owned b: consumed and returned as the solution buffer
        let b_owned = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_owned_ptr = b_owned.as_ptr();
        let x = rt::linalg::solve_general((&a, b_owned));
        assert!(core::ptr::eq(x.as_ptr(), b_owned_ptr), "owned b is the solution buffer");
        println!("owned b solution:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert_residual!(&a, &x, &b);

        // mutable b: solved in place; the returned view aliases b's buffer
        let mut b_mut = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_mut_ptr = b_mut.as_ptr();
        {
            let x = rt::linalg::solve_general((&a, b_mut.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_mut_ptr), "mutable b is the solution buffer");
            println!("mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
            assert_residual!(&a, &x, &b);
        }
        println!("mutable b (after):\n{b_mut}");
        assert_eq!(format!("{b_mut}"), "[[ 1.75 2]\n [ 2.5 3]]");

        // off-order mutable b (f layout on a row-major device): solved in place
        // in faer because the faer entry chooses b's own preferred order
        let mut b_off = rt::asarray((col_flat(&[B]), [2, 2].f(), &device));
        println!("off-order mutable b (before):\n{b_off}");
        let b_off_ptr = b_off.as_ptr();
        {
            let x = rt::linalg::solve_general((&a, b_off.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_off_ptr));
            println!("off-order mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        }
        println!("off-order mutable b (after):\n{b_off}");
        assert_allclose!(&b_off, &expected);

        // strided mutable b: solved in a contiguous work buffer, written back
        let mut wide = rt::asarray((vec![5.0_f64, 0.0, 6.0, 0.0, 7.0, 0.0, 8.0, 0.0], [2, 4].c(), &device));
        let wide_ptr = wide.as_ptr();
        println!("strided mutable b (view before):\n{}", wide.i((.., slice!(None, None, 2))).to_owned());
        {
            let mut b_view = wide.i_mut((.., slice!(None, None, 2)));
            let x = rt::linalg::solve_general((&a, b_view.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), wide_ptr));
            println!("strided mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        }
        println!("strided mutable b (wide after):\n{wide}");
        assert_eq!(format!("{wide}"), "[[ 1.75 0 2 0]\n [ 2.5 0 3 0]]");

        // owned/mutable a with a read-only b: accepted on faer, a untouched,
        // fresh output (this combination does not exist on the BLAS devices)
        let mut a_mut = rt::asarray((A.to_vec(), [2, 2].c(), &device));
        let x = rt::linalg::solve_general((a_mut.view_mut(), &b));
        println!("mutable a + read-only b:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert_residual!(&a, &x, &b);
        assert_allclose!(&a_mut, &a_before);
        let x = rt::linalg::solve_general((a.to_owned(), &b));
        println!("owned a + read-only b:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert!(x.as_ptr() != b.as_ptr());
        assert_residual!(&a, &x, &b);

        // mutable a + mutable b: b is solved in place, a untouched
        let mut a_mut2 = rt::asarray((A.to_vec(), [2, 2].c(), &device));
        let mut b_mut2 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_mut2_ptr = b_mut2.as_ptr();
        {
            let x = rt::linalg::solve_general((a_mut2.view_mut(), b_mut2.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_mut2_ptr));
            println!("mutable a + mutable b:\n{x}");
            assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
            assert_residual!(&a, &x, &b);
        }
        assert_allclose!(&a_mut2, &a_before);
        assert_eq!(format!("{b_mut2}"), "[[ 1.75 2]\n [ 2.5 3]]");

        // owned a + mutable b: solution is b's buffer
        let mut b_mut3 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_mut3_ptr = b_mut3.as_ptr();
        let x = rt::linalg::solve_general((a.to_owned(), b_mut3.view_mut()));
        assert!(core::ptr::eq(x.as_ptr(), b_mut3_ptr));
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");

        // mutable a + owned b: solution is b's buffer
        let mut a_mut3 = rt::asarray((A.to_vec(), [2, 2].c(), &device));
        let b_owned2 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_owned2_ptr = b_owned2.as_ptr();
        let x = rt::linalg::solve_general((a_mut3.view_mut(), b_owned2));
        assert!(core::ptr::eq(x.as_ptr(), b_owned2_ptr));
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert_allclose!(&a_mut3, &a_before);

        // owned a + owned b: both consumed, solution is b's buffer
        let b_owned3 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let b_owned3_ptr = b_owned3.as_ptr();
        let x = rt::linalg::solve_general((a.to_owned(), b_owned3));
        assert!(core::ptr::eq(x.as_ptr(), b_owned3_ptr));
        println!("owned a + owned b:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert_residual!(&a, &x, &b);
    }

    #[test]
    fn doc_solve_general_stacked_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a3 = rt::asarray((row_flat(&[A, A2, A4]), [3, 2, 2].c(), &device));
        let b3 = rt::asarray((row_flat(&[B, B1, B2]), [3, 2, 2].c(), &device));
        let b1 = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &device));

        // matched batches: slots `B`, `B1`, `2 B` solve to `X0`, `X1`, `0.5 X0`
        let x3 = rt::linalg::solve_general((a3.view(), b3.view()));
        println!("stacked matrix solution:\n{x3}");
        assert_eq!(
            format!("{x3}"),
            "[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0 0.5]\n  [ 0.5 0]]\n\n [[ 0.875 1]\n  [ 1.25 1.5]]]"
        );
        println!("stacked matrix solution shape: {:?}", x3.shape());
        assert_eq!(format!("{:?}", x3.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let (a_k, x_k, b_k) = (a3.i(k).into_dim::<Ix2>(), x3.i(k).into_dim::<Ix2>(), b3.i(k).into_dim::<Ix2>());
            assert_residual!(&a_k, &x_k, &b_k);
        }

        // broadcast a stack against a single matrix right-hand side
        let xb = rt::linalg::solve_general((a3.view(), b1.view()));
        println!("stack a + single matrix b:\n{xb}");
        assert_eq!(
            format!("{xb}"),
            "[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0.875 1]\n  [ 1.25 1.5]]\n\n [[ 0.4375 0.5]\n  [ 0.625 0.75]]]"
        );
        assert_eq!(format!("{:?}", xb.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let (a_k, x_k) = (a3.i(k).into_dim::<Ix2>(), xb.i(k).into_dim::<Ix2>());
            assert_residual!(&a_k, &x_k, &b1);
        }

        // broadcast a single matrix against the b stack
        let a1 = rt::asarray((A.to_vec(), [2, 2].c(), &device));
        let xa = rt::linalg::solve_general((a1.view(), b3.view()));
        println!("single a + stack b:\n{xa}");
        assert_eq!(format!("{xa}"), "[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0 1]\n  [ 1 0]]\n\n [[ 3.5 4]\n  [ 5 6]]]");
        assert_eq!(format!("{:?}", xa.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let x_k = xa.i(k).into_dim::<Ix2>();
            assert_residual!(&a1, &x_k, &b3.i(k).into_dim::<Ix2>());
        }

        // batched vector right-hand side (faer broadcasts a 1-D b): shape [3, 2]
        let xv = rt::linalg::solve_general((a3.view(), bv.view()));
        println!("stacked vector solution:\n{xv}");
        assert_eq!(format!("{xv}"), "[[ 1.5 2]\n [ 0.75 1]\n [ 0.375 0.5]]");
        println!("stacked vector solution shape: {:?}", xv.shape());
        assert_eq!(format!("{:?}", xv.shape()), "[3, 2]");
        for k in 0..3 {
            let a_k = a3.i(k).into_dim::<Ix2>();
            let x_k = xv.i(k);
            assert_residual!(&a_k, &x_k, &bv);
        }

        // a rank-2 b against a rank-3 a is a matrix right-hand side on faer:
        // the single 2x2 matrix broadcasts over the batch, shape [3, 2, 2]
        let xm = rt::linalg::solve_general((a3.view(), b1.view()));
        assert_eq!(format!("{xm}"), format!("{xb}"));
        assert_eq!(format!("{:?}", xm.shape()), "[3, 2, 2]");
    }

    #[test]
    fn doc_solve_general_colmajor_faer() {
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        let a_c = rt::asarray((col_flat(&[A, A2, A4]), [2, 2, 3].f(), &col));
        let b_c = rt::asarray((col_flat(&[B, B1, B2]), [2, 2, 3].f(), &col));
        let b1_c = rt::asarray((col_flat(&[B]), [2, 2].f(), &col));

        // under ColMajor the matrix axes are leading and the batch axis trails
        let x_c = rt::linalg::solve_general((a_c.view(), b_c.view()));
        println!("column-major stacked solution:\n{x_c}");
        assert_eq!(format!("{x_c}"), "[[[ 1.75 0 0.875]\n  [ 2 0.5 1]]\n\n [[ 2.5 0.5 1.25]\n  [ 3 0 1.5]]]");
        println!("column-major stacked solution shape: {:?}", x_c.shape());
        assert_eq!(format!("{:?}", x_c.shape()), "[2, 2, 3]");
        for k in 0..3 {
            let a_k = a_c.i((.., .., k)).into_dim::<Ix2>();
            let x_k = x_c.i((.., .., k)).into_dim::<Ix2>();
            let b_k = b_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&a_k, &x_k, &b_k);
        }

        // a 1-D b broadcasts as a vector; the batch axis trails: shape [2, 3]
        let bv_c = rt::asarray((BV.to_vec(), [2].c(), &col));
        let xv_c = rt::linalg::solve_general((a_c.view(), bv_c.view()));
        println!("column-major stacked vector solution:\n{xv_c}");
        assert_eq!(format!("{xv_c}"), "[[ 1.5 0.75 0.375]\n [ 2 1 0.5]]");
        println!("column-major stacked vector shape: {:?}", xv_c.shape());
        assert_eq!(format!("{:?}", xv_c.shape()), "[2, 3]");
        for k in 0..3 {
            let a_k = a_c.i((.., .., k)).into_dim::<Ix2>();
            let x_k = xv_c.i((.., k));
            assert_residual!(&a_k, &x_k, &bv_c);
        }

        // a single rank-2 matrix b broadcasts over the batch under ColMajor too
        let xm_c = rt::linalg::solve_general((a_c.view(), b1_c.view()));
        println!("column-major stack a + single matrix b:\n{xm_c}");
        assert_eq!(
            format!("{xm_c}"),
            "[[[ 1.75 0.875 0.4375]\n  [ 2 1 0.5]]\n\n [[ 2.5 1.25 0.625]\n  [ 3 1.5 0.75]]]"
        );
        assert_eq!(format!("{:?}", xm_c.shape()), "[2, 2, 3]");
        for k in 0..3 {
            let a_k = a_c.i((.., .., k)).into_dim::<Ix2>();
            let x_k = xm_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&a_k, &x_k, &b1_c);
        }
    }

    #[test]
    fn doc_solve_general_backend_rhs_rank_rules() {
        // the same `a` stack [A, 2A] and `b` matrix [2, 2] mean different
        // problems on the two backends:
        // - faer reads a rank-2 b as a matrix right-hand side (broadcast)
        // - the BLAS devices read b relative to a's rank, so a rank-2 b with a rank-3 a is the
        //   batched-vector form (`(batch, M)`)
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        let a_st_r = rt::asarray((row_flat(&[A, A2]), [2, 2, 2].c(), &row));
        let b22_r = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let bv_r = rt::asarray((BV.to_vec(), [2].c(), &row));
        let a_st_b = rt::asarray((row_flat(&[A, A2]), [2, 2, 2].c(), &blas));
        let b22_b = rt::asarray((B.to_vec(), [2, 2].c(), &blas));
        let bv_b = rt::asarray((BV.to_vec(), [2].c(), &blas));

        // faer: matrix right-hand side broadcast, output shape [2, 2, 2]
        let xf = rt::linalg::solve_general((a_st_r.view(), b22_r.view()));
        println!("faer a[2,2,2] + b[2,2]:\n{xf}");
        assert_eq!(format!("{xf}"), "[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0.875 1]\n  [ 1.25 1.5]]]");
        assert_eq!(format!("{:?}", xf.shape()), "[2, 2, 2]");
        for k in 0..2 {
            let (a_k, x_k) = (a_st_r.i(k).into_dim::<Ix2>(), xf.i(k).into_dim::<Ix2>());
            assert_residual!(&a_k, &x_k, &b22_r);
        }

        // OpenBLAS: batched-vector form, output shape [2, 2]
        let xb = rt::linalg::solve_general((a_st_b.view(), b22_b.view()));
        println!("OpenBLAS a[2,2,2] + b[2,2]:\n{xb}");
        assert_eq!(format!("{xb}"), "[[ 1.5 2.5]\n [ 1 1.75]]");
        assert_eq!(format!("{:?}", xb.shape()), "[2, 2]");
        assert_residual!(&a_st_b.i(0).into_dim::<Ix2>(), &xb.i(0), &b22_b.i(0));
        assert_residual!(&a_st_b.i(1).into_dim::<Ix2>(), &xb.i(1), &b22_b.i(1));

        // portable broadcast: a rank-3 b with a leading singleton batch is the
        // matrix form on both backends and broadcasts over `a`'s batch
        let b1_r = rt::asarray((row_flat(&[B]), [1, 2, 2].c(), &row));
        let b1_b = rt::asarray((row_flat(&[B]), [1, 2, 2].c(), &blas));
        let x1f = rt::linalg::solve_general((a_st_r.view(), b1_r.view()));
        let x1b = rt::linalg::solve_general((a_st_b.view(), b1_b.view()));
        println!("singleton-batch b (faer):\n{x1f}");
        println!("singleton-batch b (OpenBLAS):\n{x1b}");
        assert_eq!(format!("{x1f}"), format!("{xf}"));
        assert_eq!(format!("{x1b}"), format!("{xf}"));
        assert_eq!(format!("{:?}", x1b.shape()), "[2, 2, 2]");

        // faer also accepts a 1-D b with a stacked a (broadcast vector):
        // output shape [2, 2]
        let xvf = rt::linalg::solve_general((a_st_r.view(), bv_r.view()));
        println!("faer a[2,2,2] + b[2] vector:\n{xvf}");
        assert_eq!(format!("{xvf}"), "[[ 1.5 2]\n [ 0.75 1]]");
        assert_eq!(format!("{:?}", xvf.shape()), "[2, 2]");
        for k in 0..2 {
            let a_k = a_st_r.i(k).into_dim::<Ix2>();
            assert_residual!(&a_k, &xvf.i(k), &bv_r);
        }

        // OpenBLAS rejects the same 1-D b: it lacks the two inner axes
        let err = rt::linalg::solve_general_f((a_st_b.view(), bv_b.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b must be (..., M, K) or (..., M) for a's rank"), "{msg}")
            },
            _ => unreachable!(),
        }

        // a stack of three with a 2x2 b: faer broadcasts the matrix, OpenBLAS
        // sees two batch vectors and rejects the batch mismatch
        let a_st3_r = rt::asarray((row_flat(&[A, A2, A4]), [3, 2, 2].c(), &row));
        let a_st3_b = rt::asarray((row_flat(&[A, A2, A4]), [3, 2, 2].c(), &blas));
        let xf3 = rt::linalg::solve_general((a_st3_r.view(), b22_r.view()));
        println!("faer a[3,2,2] + b[2,2]: shape {:?}", xf3.shape());
        assert_eq!(format!("{:?}", xf3.shape()), "[3, 2, 2]");
        let err = rt::linalg::solve_general_f((a_st3_b.view(), b22_b.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("Broadcasting failed"), "{msg}"),
            _ => unreachable!(),
        }
    }

    #[test]
    fn doc_solve_general_singular_divergence() {
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        // faer solves through a dense SVD and does not report a singular
        // matrix: it returns `Ok` with NaN entries
        let s_diag = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &row));
        let b_diag = rt::asarray((vec![4.0_f64, 0.0], [2].c(), &row));
        let x = rt::linalg::solve_general((s_diag.view(), b_diag.view()));
        println!("faer singular diag solution:\n{x}");
        assert_eq!(format!("{x}"), "[ NaN NaN]");
        assert_eq!(format!("{:?}", x.shape()), "[2]");
        assert!(x[[0]].is_nan() && x[[1]].is_nan());

        let s_rank1 = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &row));
        let b_rank1 = rt::asarray((vec![5.0_f64, 10.0], [2].c(), &row));
        let x = rt::linalg::solve_general((s_rank1.view(), b_rank1.view()));
        println!("faer singular rank-1 solution:\n{x}");
        assert_eq!(format!("{x}"), "[ NaN NaN]");
        assert!(x[[0]].is_nan() && x[[1]].is_nan());

        // OpenBLAS reports the singular factor through `GESV`'s info channel
        let s_diag_b = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &blas));
        let b_diag_b = rt::asarray((vec![4.0_f64, 0.0], [2].c(), &blas));
        let err = rt::linalg::solve_general_f((s_diag_b.view(), b_diag_b.view())).map(|_| ()).unwrap_err();
        println!("OpenBLAS singular error: {err}");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidValue(msg) => assert!(msg.contains("GESV") && msg.contains("info = 2"), "{msg}"),
            _ => unreachable!(),
        }
        let s_rank1_b = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &blas));
        let b_rank1_b = rt::asarray((vec![5.0_f64, 10.0], [2].c(), &blas));
        let err = rt::linalg::solve_general_f((s_rank1_b.view(), b_rank1_b.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
    }

    #[test]
    fn doc_solve_general_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let a = rt::asarray((A.to_vec(), [2, 2].c(), &row));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &row));
        let a_before = a.clone();

        // basic matrix and vector solves
        let x = rt::linalg::solve_general((&a, &b));
        println!("OpenBLAS matrix solution:\n{x}");
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert_eq!(format!("{:?}", x.shape()), "[2, 2]");
        assert_residual!(&a, &x, &b);
        let xv = rt::linalg::solve_general((&a, &bv));
        println!("OpenBLAS vector solution:\n{xv}");
        assert_eq!(format!("{xv}"), "[ 1.5 2]");
        assert_residual!(&a, &xv, &bv);

        // read-only input is not modified; on the BLAS devices a mutable/owned
        // `a` is only accepted together with a mutable/owned `b`
        assert_allclose!(&a, &a_before);

        // mutable b: solved in place, returned view aliases b's buffer
        let mut b_mut = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let b_mut_ptr = b_mut.as_ptr();
        {
            let x = rt::linalg::solve_general((&a, b_mut.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_mut_ptr));
            println!("OpenBLAS mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        }
        assert_eq!(format!("{b_mut}"), "[[ 1.75 2]\n [ 2.5 3]]");

        // owned b: consumed and returned as the solution buffer
        let b_owned = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let b_owned_ptr = b_owned.as_ptr();
        let x = rt::linalg::solve_general((&a, b_owned));
        assert!(core::ptr::eq(x.as_ptr(), b_owned_ptr));
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");

        // off-order mutable b (f layout on a row-major device): solved in a
        // contiguous work buffer and written back; the returned view is b
        let mut b_off = rt::asarray((col_flat(&[B]), [2, 2].f(), &row));
        println!("OpenBLAS off-order mutable b (before):\n{b_off}");
        let b_off_ptr = b_off.as_ptr();
        {
            let x = rt::linalg::solve_general((&a, b_off.view_mut()));
            assert!(core::ptr::eq(x.as_ptr(), b_off_ptr));
            println!("OpenBLAS off-order mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        }
        println!("OpenBLAS off-order mutable b (after):\n{b_off}");
        assert_eq!(format!("{b_off}"), "[[ 1.75 2]\n [ 2.5 3]]");

        // strided mutable b: work buffer plus write-back into the strided view
        let mut wide = rt::asarray((vec![5.0_f64, 0.0, 6.0, 0.0, 7.0, 0.0, 8.0, 0.0], [2, 4].c(), &row));
        {
            let mut b_view = wide.i_mut((.., slice!(None, None, 2)));
            let x = rt::linalg::solve_general((&a, b_view.view_mut()));
            println!("OpenBLAS strided mutable b (during):\n{x}");
            assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        }
        println!("OpenBLAS strided mutable b (wide after):\n{wide}");
        assert_eq!(format!("{wide}"), "[[ 1.75 0 2 0]\n [ 2.5 0 3 0]]");

        // mutable a + mutable b, and owned a + owned b
        let mut a_mut = rt::asarray((A.to_vec(), [2, 2].c(), &row));
        let mut b_mut2 = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        {
            let x = rt::linalg::solve_general((a_mut.view_mut(), b_mut2.view_mut()));
            assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
        }
        assert_allclose!(&a_mut, &a_before);
        assert_eq!(format!("{b_mut2}"), "[[ 1.75 2]\n [ 2.5 3]]");
        let b_owned2 = rt::asarray((B.to_vec(), [2, 2].c(), &row));
        let b_owned2_ptr = b_owned2.as_ptr();
        let x = rt::linalg::solve_general((a.to_owned(), b_owned2));
        assert!(core::ptr::eq(x.as_ptr(), b_owned2_ptr));
        assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");

        // 3-slot RowMajor stack: matrix RHS and batched-vector RHS
        let a3 = rt::asarray((row_flat(&[A, A2, A4]), [3, 2, 2].c(), &row));
        let b3 = rt::asarray((row_flat(&[B, B1, B2]), [3, 2, 2].c(), &row));
        let x3 = rt::linalg::solve_general((a3.view(), b3.view()));
        println!("OpenBLAS stacked matrix solution:\n{x3}");
        assert_eq!(
            format!("{x3}"),
            "[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0 0.5]\n  [ 0.5 0]]\n\n [[ 0.875 1]\n  [ 1.25 1.5]]]"
        );
        assert_eq!(format!("{:?}", x3.shape()), "[3, 2, 2]");
        for k in 0..3 {
            let (a_k, x_k, b_k) = (a3.i(k).into_dim::<Ix2>(), x3.i(k).into_dim::<Ix2>(), b3.i(k).into_dim::<Ix2>());
            assert_residual!(&a_k, &x_k, &b_k);
        }
        let bv3 = rt::asarray((vec![4.0_f64, 6.0, 4.0, 6.0, 4.0, 6.0], [3, 2].c(), &row));
        let xv3 = rt::linalg::solve_general((a3.view(), bv3.view()));
        println!("OpenBLAS stacked vector solution:\n{xv3}");
        assert_eq!(format!("{xv3}"), "[[ 1.5 2]\n [ 0.75 1]\n [ 0.375 0.5]]");
        assert_eq!(format!("{:?}", xv3.shape()), "[3, 2]");
        for k in 0..3 {
            let a_k = a3.i(k).into_dim::<Ix2>();
            assert_residual!(&a_k, &xv3.i(k), &bv3.i(k));
        }

        // 3-slot ColMajor stack
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_c = rt::asarray((col_flat(&[A, A2, A4]), [2, 2, 3].f(), &col));
        let b_c = rt::asarray((col_flat(&[B, B1, B2]), [2, 2, 3].f(), &col));
        let x_c = rt::linalg::solve_general((a_c.view(), b_c.view()));
        println!("OpenBLAS column-major stacked solution:\n{x_c}");
        assert_eq!(format!("{x_c}"), "[[[ 1.75 0 0.875]\n  [ 2 0.5 1]]\n\n [[ 2.5 0.5 1.25]\n  [ 3 0 1.5]]]");
        assert_eq!(format!("{:?}", x_c.shape()), "[2, 2, 3]");
        for k in 0..3 {
            let a_k = a_c.i((.., .., k)).into_dim::<Ix2>();
            let x_k = x_c.i((.., .., k)).into_dim::<Ix2>();
            let b_k = b_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&a_k, &x_k, &b_k);
        }
        // the batched-vector form needs `(M, batch)` = `[2, 3]` on ColMajor
        let bv_c = rt::asarray((vec![4.0_f64, 6.0, 4.0, 6.0, 4.0, 6.0], [2, 3].f(), &col));
        let xv_c = rt::linalg::solve_general((a_c.view(), bv_c.view()));
        println!("OpenBLAS column-major stacked vector solution:\n{xv_c}");
        assert_eq!(format!("{xv_c}"), "[[ 1.5 0.75 0.375]\n [ 2 1 0.5]]");
        assert_eq!(format!("{:?}", xv_c.shape()), "[2, 3]");
        for k in 0..3 {
            let a_k = a_c.i((.., .., k)).into_dim::<Ix2>();
            assert_residual!(&a_k, &xv_c.i((.., k)), &bv_c.i((.., k)));
        }

        // off-order a input is read as its logical matrix
        let a_off = rt::asarray((col_flat(&[A]), [2, 2].f(), &row));
        let x_off = rt::linalg::solve_general((a_off.view(), b.view()));
        assert_eq!(format!("{x_off}"), "[[ 1.75 2]\n [ 2.5 3]]");
        assert_residual!(&a_off, &x_off, &b);
    }

    #[test]
    fn doc_solve_general_refusals_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((A.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &device));

        // a must be at least 2-D and square
        let a1d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::solve_general_f((a1d.view(), bv.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("a must be at least 2-D, got 1"), "{msg}"),
            _ => unreachable!(),
        }
        let a_rect = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::solve_general_f((a_rect.view(), bv.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("a must be square, got 2x3"), "{msg}"),
            _ => unreachable!(),
        }

        // b must have at least 1 dimension
        let b0d = rt::from_scalar(1.0_f64, &device);
        let err = rt::linalg::solve_general_f((a.view(), b0d.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("b must have at least 1 dimension"), "{msg}"),
            _ => unreachable!(),
        }

        // vector length / matrix row mismatch
        let b_vec3 = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::solve_general_f((a.view(), b_vec3.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("vector b length must match a"), "{msg}"),
            _ => unreachable!(),
        }
        let b_mat_3x2 = rt::asarray((vec![1.0_f64; 6], [3, 2].c(), &device));
        let err = rt::linalg::solve_general_f((a.view(), b_mat_3x2.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b's row dimension must match a, got 3 vs 2"), "{msg}")
            },
            _ => unreachable!(),
        }

        // batch broadcast mismatch
        let a3 = rt::asarray((row_flat(&[A, A2, A4]), [3, 2, 2].c(), &device));
        let b_stack2 = rt::asarray((row_flat(&[B, B1]), [2, 2, 2].c(), &device));
        let err = rt::linalg::solve_general_f((a3.view(), b_stack2.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("Broadcasting failed"), "{msg}"),
            _ => unreachable!(),
        }

        // an in-place solve cannot grow b's batch
        let mut b_small = rt::asarray((vec![5.0_f64, 6.0, 7.0, 8.0], [1, 2, 2].c(), &device));
        let err = rt::linalg::solve_general_f((a3.view(), b_small.view_mut())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("an in-place solve needs the solution shape to equal b's shape"), "{msg}")
            },
            _ => unreachable!(),
        }
        // even an owned 1-D b cannot be grown in place when a is stacked
        let a2 = rt::asarray((row_flat(&[A, A2]), [2, 2, 2].c(), &device));
        let err = rt::linalg::solve_general_f((a2.view(), bv.to_owned())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("an in-place solve needs the solution shape to equal b's shape"), "{msg}")
            },
            _ => unreachable!(),
        }

        // a stack of three with a single 2x2 b is fine for faer (matrix broadcast)
        let ok = rt::linalg::solve_general((a3.view(), b.view()));
        assert_eq!(format!("{:?}", ok.shape()), "[3, 2, 2]");
    }

    #[test]
    fn doc_solve_general_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((A.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B.to_vec(), [2, 2].c(), &device));
        let bv = rt::asarray((BV.to_vec(), [2].c(), &device));

        let a1d = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::solve_general_f((a1d.view(), bv.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("a must be at least 2-D, got 1"), "{msg}"),
            _ => unreachable!(),
        }
        let a_rect = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::solve_general_f((a_rect.view(), bv.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("a must be square, got 2x3"), "{msg}")
            },
            _ => unreachable!(),
        }

        let b0d = rt::from_scalar(1.0_f64, &device);
        let err = rt::linalg::solve_general_f((a.view(), b0d.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("b must have at least 1 dimension"), "{msg}"),
            _ => unreachable!(),
        }

        let b_vec3 = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::solve_general_f((a.view(), b_vec3.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b's row dimension must match a, got 3 vs 2"), "{msg}")
            },
            _ => unreachable!(),
        }
        let b_mat_3x2 = rt::asarray((vec![1.0_f64; 6], [3, 2].c(), &device));
        let err = rt::linalg::solve_general_f((a.view(), b_mat_3x2.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b's row dimension must match a, got 3 vs 2"), "{msg}")
            },
            _ => unreachable!(),
        }

        // rank rule: a 1-D b is too short for a stacked a on the BLAS devices
        let a2 = rt::asarray((row_flat(&[A, A2]), [2, 2, 2].c(), &device));
        let err = rt::linalg::solve_general_f((a2.view(), bv.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("b must be (..., M, K) or (..., M) for a's rank"), "{msg}")
            },
            _ => unreachable!(),
        }

        // batch mismatch: a stack of three with a 2x2 b (two batch vectors)
        let a3 = rt::asarray((row_flat(&[A, A2, A4]), [3, 2, 2].c(), &device));
        let err = rt::linalg::solve_general_f((a3.view(), b.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => assert!(msg.contains("Broadcasting failed"), "{msg}"),
            _ => unreachable!(),
        }

        // in-place solve cannot grow b's batch
        let mut b_small = rt::asarray((vec![5.0_f64, 6.0, 7.0, 8.0], [1, 2, 2].c(), &device));
        let err = rt::linalg::solve_general_f((a3.view(), b_small.view_mut())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidLayout(msg) => {
                assert!(msg.contains("in-place solve cannot grow b's batch"), "{msg}")
            },
            _ => unreachable!(),
        }
    }

    #[test]
    fn doc_solve_general_complex() {
        // real-valued problem carried in complex dtype; both backends give the
        // same complex solution with the same real parts
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        let a_f = rt::asarray((
            vec![Complex::new(0.0_f64, 0.0), Complex::new(2.0, 0.0), Complex::new(4.0, 0.0), Complex::new(0.0, 0.0)],
            [2, 2].c(),
            &row,
        ));
        let b_f = rt::asarray((
            vec![Complex::new(5.0_f64, 0.0), Complex::new(6.0, 0.0), Complex::new(7.0, 0.0), Complex::new(8.0, 0.0)],
            [2, 2].c(),
            &row,
        ));
        let bv_f = rt::asarray((vec![Complex::new(4.0_f64, 0.0), Complex::new(6.0, 0.0)], [2].c(), &row));

        let xf = rt::linalg::solve_general((a_f.view(), b_f.view()));
        println!("faer complex matrix solution:\n{xf}");
        assert_eq!(format!("{xf}"), "[[ 1.75+0i 2+0i]\n [ 2.5+0i 3+0i]]");
        assert_eq!(format!("{:?}", xf.shape()), "[2, 2]");
        assert_residual!(&a_f, &xf, &b_f);
        let xvf = rt::linalg::solve_general((a_f.view(), bv_f.view()));
        println!("faer complex vector solution:\n{xvf}");
        assert_eq!(format!("{xvf}"), "[ 1.5+0i 2+0i]");
        assert_residual!(&a_f, &xvf, &bv_f);

        let a_b = rt::asarray((
            vec![Complex::new(0.0_f64, 0.0), Complex::new(2.0, 0.0), Complex::new(4.0, 0.0), Complex::new(0.0, 0.0)],
            [2, 2].c(),
            &blas,
        ));
        let b_b = rt::asarray((
            vec![Complex::new(5.0_f64, 0.0), Complex::new(6.0, 0.0), Complex::new(7.0, 0.0), Complex::new(8.0, 0.0)],
            [2, 2].c(),
            &blas,
        ));
        let bv_b = rt::asarray((vec![Complex::new(4.0_f64, 0.0), Complex::new(6.0, 0.0)], [2].c(), &blas));

        let xb = rt::linalg::solve_general((a_b.view(), b_b.view()));
        println!("OpenBLAS complex matrix solution:\n{xb}");
        assert_eq!(format!("{xb}"), "[[ 1.75+0i 2+0i]\n [ 2.5+0i 3+0i]]");
        assert_residual!(&a_b, &xb, &b_b);
        let xvb = rt::linalg::solve_general((a_b.view(), bv_b.view()));
        println!("OpenBLAS complex vector solution:\n{xvb}");
        assert_eq!(format!("{xvb}"), "[ 1.5+0i 2+0i]");
        assert_residual!(&a_b, &xvb, &bv_b);
    }

    #[test]
    fn doc_solve_general_paired_orders_faer() {
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        // three systems `A x = B`, `2 A x = B1` and `4 A x = 2 B`, row-major in [3, 2, 2]
        let row_a = vec![0.0_f64, 2.0, 4.0, 0.0, 0.0, 4.0, 8.0, 0.0, 0.0, 8.0, 16.0, 0.0];
        let row_b = vec![5.0_f64, 6.0, 7.0, 8.0, 2.0, 0.0, 0.0, 4.0, 10.0, 12.0, 14.0, 16.0];
        // the same three systems, column-major in [2, 2, 3]
        let col_a = vec![0.0_f64, 4.0, 2.0, 0.0, 0.0, 8.0, 4.0, 0.0, 0.0, 16.0, 8.0, 0.0];
        let col_b = vec![5.0_f64, 7.0, 6.0, 8.0, 2.0, 0.0, 0.0, 4.0, 10.0, 14.0, 12.0, 16.0];
        let a_row = rt::asarray((row_a, [3, 2, 2].c(), &row_device));
        let b_row = rt::asarray((row_b, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_a, [2, 2, 3].f(), &col_device));
        let b_col = rt::asarray((col_b, [2, 2, 3].f(), &col_device));
        let x_row = rt::linalg::solve_general((a_row.view(), b_row.view()));
        let x_col = rt::linalg::solve_general((a_col.view(), b_col.view()));
        let text = format!("{:?} {:?}", x_row.shape(), x_col.shape());
        println!("{text}");
        assert_eq!(text, "[3, 2, 2] [2, 2, 3]");
        assert_eq!(
            format!("{x_row}"),
            "[[[ 1.75 2]\n  [ 2.5 3]]\n\n [[ 0 0.5]\n  [ 0.5 0]]\n\n [[ 0.875 1]\n  [ 1.25 1.5]]]"
        );
        assert_eq!(format!("{x_col}"), "[[[ 1.75 0 0.875]\n  [ 2 0.5 1]]\n\n [[ 2.5 0.5 1.25]\n  [ 3 0 1.5]]]");
    }
}
