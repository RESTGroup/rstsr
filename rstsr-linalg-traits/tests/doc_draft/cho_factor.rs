//! `doc_draft` twins for the [`cho_factor`](rstsr_linalg_traits::traits_def::cho_factor)
//! anchor docstring and the [`ChoFactorResult`] result type.
//!
//! Every displayed output of the docstring originates here: the tests print
//! the value and assert the exact `Display` string, and numerical results are
//! checked with shape-checked `rt::allclose` and factor reconstruction.

use rstsr::prelude::linalg::ChoFactorResult;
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

/// `A = [[4, 2], [2, 5]] = L Lᵀ = Uᵀ U` with `L = [[2, 0], [1, 2]]`, `U = [[2, 1], [0, 2]]`.
const SPD2: [f64; 4] = [4.0, 2.0, 2.0, 5.0];
/// `A = [[4, 6], [0, 25]]`: the two triangles define different matrices.
const MIXED2: [f64; 4] = [4.0, 6.0, 0.0, 25.0];

mod doc_cho_factor {
    use super::*;

    #[test]
    fn doc_cho_factor_standard_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SPD2.to_vec(), [2, 2].c(), &device));

        // default (`Lower` under RowMajor): the packed SciPy factor, other triangle zeroed
        let factors = rt::linalg::cho_factor(&a);
        println!("factor flag: {:?}", factors.uplo);
        assert_eq!(factors.uplo, Lower);
        println!("factor:\n{}", factors.c);
        assert_eq!(format!("{}", factors.c), "[[ 2 0]\n [ 1 2]]");
        println!("factor shape: {:?}", factors.c.shape());
        assert_eq!(format!("{:?}", factors.c.shape()), "[2, 2]");
        assert_allclose!(&factors.c % &factors.c.t(), &a, 1e-12);

        // `cholesky` and `cho_factor` agree on the selected triangle
        let l = rt::linalg::cholesky(&a);
        assert_allclose!(&factors.c, &l, 0.0);

        // explicit Upper
        let factors_u = rt::linalg::cho_factor((&a, Upper));
        assert_eq!(factors_u.uplo, Upper);
        println!("upper factor:\n{}", factors_u.c);
        assert_eq!(format!("{}", factors_u.c), "[[ 2 1]\n [ 0 2]]");
        assert_allclose!(&factors_u.c.t() % &factors_u.c, &a, 1e-12);

        // explicit `Some` / `None`, view, fallible variant
        let factors_some = rt::linalg::cho_factor((&a, Some(Upper)));
        assert_eq!(factors_some.uplo, Upper);
        assert_eq!(format!("{}", factors_some.c), "[[ 2 1]\n [ 0 2]]");
        let factors_none = rt::linalg::cho_factor((&a, None));
        assert_eq!(factors_none.uplo, Lower);
        assert_eq!(format!("{}", factors_none.c), "[[ 2 0]\n [ 1 2]]");
        let factors_view = rt::linalg::cho_factor(a.view());
        assert_eq!(factors_view.uplo, Lower);
        assert_eq!(format!("{}", factors_view.c), "[[ 2 0]\n [ 1 2]]");
        let factors_f = rt::linalg::cho_factor_f(&a).unwrap();
        assert_eq!(factors_f.uplo, Lower);
        assert_eq!(format!("{}", factors_f.c), "[[ 2 0]\n [ 1 2]]");

        // read-only input is untouched, the output is fresh and cleaned
        assert_allclose!(&a, &rt::asarray((SPD2.to_vec(), [2, 2].c(), &device)), 0.0);
        assert_ne!(factors.c.storage().as_ptr(), a.storage().as_ptr());
        for (i, j) in [(0usize, 1usize)] {
            assert_eq!(factors.c[[i, j]], 0.0, "the other triangle is cleaned");
        }
        assert_eq!(factors_u.c[[1, 0]], 0.0, "the other triangle is cleaned (Upper)");

        // the result converts to and from `(c, uplo)` in both directions
        let (c, uplo): (Tensor<f64, DeviceOpenBLAS, IxD>, FlagUpLo) = factors.into();
        assert_eq!(uplo, Lower);
        println!("tuple-converted factor:\n{c}");
        assert_eq!(format!("{c}"), "[[ 2 0]\n [ 1 2]]");
        let rebuilt = ChoFactorResult::from((c, uplo));
        assert_eq!(rebuilt.uplo, Lower);
        assert_eq!(format!("{}", rebuilt.c), "[[ 2 0]\n [ 1 2]]");
    }

    #[test]
    fn doc_cho_factor_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SPD2.to_vec(), [2, 2].c(), &device));

        // owned input: factored in place, and the other triangle keeps the input's values
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let factors = rt::linalg::cho_factor(owned);
        println!("owned-input factor:\n{}", factors.c);
        assert_eq!(factors.uplo, Lower);
        assert_eq!(factors.c.storage().as_ptr(), owned_ptr, "the owned buffer is consumed in place");
        assert_eq!(format!("{}", factors.c), "[[ 2 2]\n [ 1 2]]");
        // only the Lower triangle is read by `cho_solve`
        let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
        let x = rt::linalg::cho_solve((&factors, &b));
        println!("solution from the dirty factor:\n{x}");
        assert_eq!(format!("{x}"), "[ 1 2]");

        // mutable view: factored in place, the result aliases the input buffer
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let factors = rt::linalg::cho_factor(m.view_mut());
        assert_eq!(factors.c.storage().as_ptr(), m_ptr);
        assert_eq!(format!("{}", factors.c), "[[ 2 2]\n [ 1 2]]");
        let c_copy = factors.c.to_owned();
        drop(factors);
        assert_allclose!(&m, &c_copy, 0.0);

        // owned Upper: the lower triangle keeps the input's values
        let factors_u = rt::linalg::cho_factor((a.to_owned(), Upper));
        println!("owned-input upper factor:\n{}", factors_u.c);
        assert_eq!(factors_u.uplo, Upper);
        assert_eq!(format!("{}", factors_u.c), "[[ 2 1]\n [ 2 2]]");

        // owned tuple with `None`: same as the bare owned form
        let factors_none = rt::linalg::cho_factor((a.to_owned(), None));
        assert_eq!(factors_none.uplo, Lower);
        assert_eq!(format!("{}", factors_none.c), "[[ 2 2]\n [ 1 2]]");

        // off-order mutable view (F-contiguous under a RowMajor device): factored in a
        // work buffer, written back into the caller's buffer, not cleaned
        let mut off = a.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();
        let off_ptr = off.storage().as_ptr();
        let factors_off = rt::linalg::cho_factor(off.view_mut());
        assert_eq!(factors_off.c.storage().as_ptr(), off_ptr);
        assert_eq!(format!("{}", factors_off.c), "[[ 2 2]\n [ 1 2]]");
        let c_off = factors_off.c.to_owned();
        drop(factors_off);
        assert_allclose!(&off, &c_off, 0.0);

        // read-only input: fresh buffer, cleaned other triangle
        let factors_ro = rt::linalg::cho_factor(&a);
        assert_ne!(factors_ro.c.storage().as_ptr(), a.storage().as_ptr());
        assert_eq!(format!("{}", factors_ro.c), "[[ 2 0]\n [ 1 2]]");
        assert_eq!(factors_ro.c[[0, 1]], 0.0);
    }

    #[test]
    fn doc_cho_factor_stack_orders_openblas() {
        // three 2x2 slots: `SPD2`, `diag(9, 4)`, `I`; row-major stack `[3, 2, 2]`
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let row_data = vec![4.0_f64, 2.0, 2.0, 5.0, 9.0, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0];
        let a_row = rt::asarray((row_data.clone(), [3, 2, 2].c(), &row_device));

        let f_row = rt::linalg::cho_factor(&a_row);
        println!("row-major factor shape: {:?}", f_row.c.shape());
        assert_eq!(format!("{:?}", f_row.c.shape()), "[3, 2, 2]");
        assert_eq!(f_row.uplo, Lower);
        println!("row-major slot 0:\n{}", f_row.c.i((0, .., ..)));
        assert_eq!(format!("{}", f_row.c.i((0, .., ..))), "[[ 2 0]\n [ 1 2]]");
        println!("row-major slot 1:\n{}", f_row.c.i((1, .., ..)));
        assert_eq!(format!("{}", f_row.c.i((1, .., ..))), "[[ 3 0]\n [ 0 2]]");
        println!("row-major slot 2:\n{}", f_row.c.i((2, .., ..)));
        assert_eq!(format!("{}", f_row.c.i((2, .., ..))), "[[ 1 0]\n [ 0 1]]");
        // per-slot reconstruction
        for k in 0..3 {
            let c_k = f_row.c.i((k, .., ..)).to_owned();
            let a_k = a_row.i((k, .., ..)).to_owned();
            assert_allclose!(&c_k % &c_k.t(), &a_k, 1e-12);
        }
        // an owned stack is not cleaned: slot 0 keeps its upper entry 2
        let f_owned = rt::linalg::cho_factor(a_row.to_owned());
        println!("owned-stack slot 0:\n{}", f_owned.c.i((0, .., ..)));
        assert_eq!(format!("{}", f_owned.c.i((0, .., ..))), "[[ 2 2]\n [ 1 2]]");

        // column-major stack `[2, 2, 3]`: matrix axes first, default triangle Upper
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let a_col = rt::asarray((row_data, [2, 2, 3].f(), &col_device));
        let f_col = rt::linalg::cho_factor(&a_col);
        println!("column-major factor shape: {:?}", f_col.c.shape());
        assert_eq!(format!("{:?}", f_col.c.shape()), "[2, 2, 3]");
        assert_eq!(f_col.uplo, Upper);
        println!("column-major slot 0:\n{}", f_col.c.i((.., .., 0)));
        assert_eq!(format!("{}", f_col.c.i((.., .., 0))), "[[ 2 1]\n [ 0 2]]");
        println!("column-major slot 1:\n{}", f_col.c.i((.., .., 1)));
        assert_eq!(format!("{}", f_col.c.i((.., .., 1))), "[[ 3 0]\n [ 0 2]]");
        for k in 0..3 {
            let c_k = f_col.c.i((.., .., k)).to_owned();
            let a_k = a_col.i((.., .., k)).to_owned();
            assert_allclose!(&c_k.t() % &c_k, &a_k, 1e-12);
        }
    }

    #[test]
    fn doc_cho_factor_uplo_openblas() {
        let device = DeviceOpenBLAS::default();
        // the triangles define different matrices
        let a = rt::asarray((MIXED2.to_vec(), [2, 2].c(), &device));

        // Lower reads `[[4, 0], [0, 25]]`
        let lower = rt::linalg::cho_factor((&a, Lower));
        println!("lower factor:\n{}", lower.c);
        assert_eq!(format!("{}", lower.c), "[[ 2 0]\n [ 0 5]]");
        let lower_def = rt::asarray((vec![4.0_f64, 0.0, 0.0, 25.0], [2, 2].c(), &device));
        assert_allclose!(&lower.c % &lower.c.t(), &lower_def, 1e-12);

        // Upper reads `[[4, 6], [6, 25]]`
        let upper = rt::linalg::cho_factor((&a, Upper));
        println!("upper factor:\n{}", upper.c);
        assert_eq!(format!("{}", upper.c), "[[ 2 3]\n [ 0 4]]");
        let upper_def = rt::asarray((vec![4.0_f64, 6.0, 6.0, 25.0], [2, 2].c(), &device));
        assert_allclose!(&upper.c.t() % &upper.c, &upper_def, 1e-12);

        // owned Lower: the unreferenced upper entry 6 is retained
        let owned = rt::linalg::cho_factor((a.to_owned(), Lower));
        println!("owned lower factor:\n{}", owned.c);
        assert_eq!(format!("{}", owned.c), "[[ 2 6]\n [ 0 5]]");
        // the own-input values are never read by `cho_solve`
        let b = rt::asarray((vec![4.0_f64, 0.0], [2].c(), &device));
        let x = rt::linalg::cho_solve((&owned, &b));
        println!("solution:\n{x}");
        assert_eq!(format!("{x}"), "[ 1 0]");
    }

    #[test]
    fn doc_cho_factor_refusals_openblas() {
        let device = DeviceOpenBLAS::default();

        // fewer than two dimensions
        let vector = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::cho_factor_f(&vector).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // not square
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::cho_factor_f(&nonsquare).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // not positive definite: POTRF reports `info = 2`, mapped to InvalidValue
        let indef = rt::asarray((vec![1.0_f64, 2.0, 2.0, 1.0], [2, 2].c(), &device));
        let err = rt::linalg::cho_factor_f(&indef).map(|_| ()).unwrap_err();
        println!("non-PD error: {err}");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // a stack with one non-PD slice fails the same way
        let bad_stack = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0, 1.0, 2.0, 2.0, 1.0], [2, 2, 2].c(), &device));
        let err = rt::linalg::cho_factor_f(&bad_stack).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // zero-size matrix and empty batch: the flag is still reported, no driver call
        for order in [RowMajor, ColMajor] {
            let mut dev = DeviceOpenBLAS::default();
            dev.set_default_order(order);
            let empty = rt::full_f(([0usize, 0], 0.0_f64, &dev)).unwrap();
            let factors = rt::linalg::cho_factor(&empty);
            assert_eq!(format!("{:?}", factors.c.shape()), "[0, 0]");
            assert_eq!(
                factors.uplo,
                match order {
                    RowMajor => Lower,
                    ColMajor => Upper,
                },
                "resolved flag for zero size, {order:?}"
            );
            let empty_batch = rt::full_f((
                match order {
                    RowMajor => vec![0usize, 2, 2],
                    ColMajor => vec![2usize, 2, 0],
                },
                0.0_f64,
                &dev,
            ))
            .unwrap();
            let factors = rt::linalg::cho_factor(&empty_batch);
            assert_eq!(
                factors.c.shape().as_slice(),
                match order {
                    RowMajor => &[0usize, 2, 2],
                    ColMajor => &[2usize, 2, 0],
                },
                "empty batch, {order:?}"
            );
        }
    }

    #[test]
    fn doc_cho_factor_paired_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        // three 2x2 matrices: `[[4, 2], [2, 5]]`, `diag(9, 4)` and `I`
        let data = vec![4.0_f64, 2.0, 2.0, 5.0, 9.0, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0];
        let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
        let f_row = rt::linalg::cho_factor(&a_row);
        let f_col = rt::linalg::cho_factor(&a_col);
        let row_text = format!("{:?} {:?}", f_row.uplo, f_row.c.shape());
        println!("{row_text}");
        assert_eq!(row_text, "L [3, 2, 2]");
        let col_text = format!("{:?} {:?}", f_col.uplo, f_col.c.shape());
        println!("{col_text}");
        assert_eq!(col_text, "U [2, 2, 3]");
        // the same matrices factor into the same triangle under both orders
        assert_eq!(format!("{}", f_row.c.i((0, .., ..))), "[[ 2 0]\n [ 1 2]]");
        assert_eq!(format!("{}", f_col.c.i((.., .., 0))), "[[ 2 1]\n [ 0 2]]");
    }
}
