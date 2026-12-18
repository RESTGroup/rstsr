//! `doc_draft` twins for the [`eigvalsh`](rstsr_linalg_traits::traits_def::eigvalsh)
//! anchor docstring (`src/docs/eigvalsh.md`).
//!
//! Every displayed output of the docstring originates here: the tests print the
//! value and assert the exact `Display`/`Debug` string, so a pasted docstring
//! line cannot drift from a real run.

use rstsr::prelude::linalg::EighArgs;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

mod doc_eigvalsh {
    use super::*;

    #[test]
    fn doc_eigvalsh_standard_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // symmetric matrix `[[2, 1], [1, 2]]`, eigenvalues `1` and `3`
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        let w = rt::linalg::eigvalsh(&a);
        println!("eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 1 3]");
        println!("eigenvalues shape: {:?}", w.shape());
        assert_eq!(format!("{:?}", w.shape()), "[2]");

        // same spectrum as `eigh`, no eigenvectors
        let full = rt::linalg::eigh(&a);
        assert!(rt::allclose(&w, &full.eigenvalues, None));
        assert!(rt::allclose(&a, &rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)), None));

        // an owned Faer input is consumed and the eigenvalues are fresh
        let owned = rt::linalg::eigvalsh(a.to_owned());
        assert!(rt::allclose(&owned, &w, None));

        // only the triangle named by `uplo` is read
        let asym = rt::asarray((vec![2.0_f64, 5.0, 1.0, 2.0], [2, 2].c(), &device));
        let lower = rt::linalg::eigvalsh((&asym, Lower));
        println!("explicit Lower:\n{lower}");
        assert_eq!(format!("{lower}"), "[ 1 3]");
        let upper = rt::linalg::eigvalsh((&asym, Upper));
        println!("explicit Upper:\n{upper}");
        assert_eq!(format!("{upper}"), "[ -3 7]");
    }

    #[test]
    fn doc_eigvalsh_stack_orders_faer() {
        // two diagonal matrices per stack element, eigenvalues `2, 5` and `3, 6`
        let data = vec![2.0_f64, 0.0, 0.0, 5.0, 3.0, 0.0, 0.0, 6.0];

        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row_device));
        let row = rt::linalg::eigvalsh(&a_row);
        println!("row-major eigenvalues:\n{row}");
        assert_eq!(format!("{row}"), "[[ 2 5]\n [ 3 6]]");
        println!("row-major eigenvalues shape: {:?}", row.shape());
        assert_eq!(format!("{:?}", row.shape()), "[2, 2]");

        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let a_col = rt::asarray((data, [2, 2, 2].f(), &col_device));
        let col = rt::linalg::eigvalsh(&a_col);
        println!("column-major eigenvalues:\n{col}");
        assert_eq!(format!("{col}"), "[[ 2 3]\n [ 5 6]]");
        println!("column-major eigenvalues shape: {:?}", col.shape());
        assert_eq!(format!("{:?}", col.shape()), "[2, 2]");
    }

    #[test]
    fn doc_eigvalsh_generalized_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        let default = rt::linalg::eigvalsh((&a, &b));
        println!("generalized default:\n{default}");
        assert_eq!(format!("{default}"), "[ 0.25 0.75]");
        let explicit = rt::linalg::eigvalsh((&a, &b, Lower));
        println!("generalized explicit uplo:\n{explicit}");
        assert_eq!(format!("{explicit}"), "[ 0.25 0.75]");
        let type2 = rt::linalg::eigvalsh((&a, &b, Lower, 2));
        println!("generalized eig_type 2:\n{type2}");
        assert_eq!(format!("{type2}"), "[ 4 12]");
        let type3 = rt::linalg::eigvalsh((&a, &b, Lower, 3));
        println!("generalized eig_type 3:\n{type3}");
        assert_eq!(format!("{type3}"), "[ 4 12]");

        // both generalized inputs are read-only
        assert!(rt::allclose(&a, &rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)), None));
        assert!(rt::allclose(&b, &rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)), None));
    }

    #[test]
    fn doc_eigvalsh_builder_openblas() {
        let device = DeviceOpenBLAS::default();
        // the builder takes 2-D operands
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        // `eigvalsh` requires `eigvals_only = true`, which is not the builder default
        let args = EighArgs::default().a(a.view()).build().unwrap();
        let err = rt::linalg::eigvalsh_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        let standard = rt::linalg::eigvalsh(EighArgs::default().a(a.view()).eigvals_only(true).build().unwrap());
        println!("builder standard eigenvalues:\n{standard}");
        assert_eq!(format!("{standard}"), "[ 1 3]");
        println!("builder standard eigenvalues shape: {:?}", standard.shape());
        assert_eq!(format!("{:?}", standard.shape()), "[2]");
        assert!(rt::allclose(
            &a,
            &rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>(),
            None
        ));

        let general =
            rt::linalg::eigvalsh(EighArgs::default().a(a.view()).b(b.view()).eigvals_only(true).build().unwrap());
        println!("builder generalized eigenvalues:\n{general}");
        assert_eq!(format!("{general}"), "[ 0.25 0.75]");

        // accepted drivers
        for driver in ["ev", "evd"] {
            let args = EighArgs::default().a(a.view()).eigvals_only(true).driver(driver).build().unwrap();
            let result = rt::linalg::eigvalsh(args);
            assert_eq!(format!("{result}"), "[ 1 3]");
        }
        for driver in ["gv", "gvd"] {
            let args = EighArgs::default().a(a.view()).b(b.view()).eigvals_only(true).driver(driver).build().unwrap();
            let result = rt::linalg::eigvalsh(args);
            assert_eq!(format!("{result}"), "[ 0.25 0.75]");
        }

        // accepted by the builder, refused at run time
        let args = EighArgs::default().a(a.view()).eigvals_only(true).driver("evr").build().unwrap();
        let err = rt::linalg::eigvalsh_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        let args = EighArgs::default().a(a.view()).eigvals_only(true).subset_by_index((0, 1)).build().unwrap();
        let err = rt::linalg::eigvalsh_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err}");
    }

    #[test]
    fn doc_eigvalsh_scratch_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        // an immutable input is untouched
        let immutable = rt::linalg::eigvalsh(&a);
        assert_eq!(format!("{immutable}"), "[ 1 3]");
        assert!(rt::allclose(&a, &rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)), None));

        // a mutable input is scratch: its contents after the call are unspecified
        let mut mutable = a.to_owned();
        let vals = rt::linalg::eigvalsh(mutable.view_mut());
        println!("mutable-input eigenvalues:\n{vals}");
        assert_eq!(format!("{vals}"), "[ 1 3]");

        // an owned input is scratch as well
        let owned = a.to_owned();
        let vals = rt::linalg::eigvalsh(owned);
        println!("owned-input eigenvalues:\n{vals}");
        assert_eq!(format!("{vals}"), "[ 1 3]");
    }

    #[test]
    fn doc_eigvalsh_refusals_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        // not square
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::eigvalsh_f(nonsquare.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // generalized problem type outside 1..=3 (tuple forms validate)
        let err = rt::linalg::eigvalsh_f((&a, &b, Lower, 4)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // `b` that is not positive definite
        let bad_b = rt::asarray((vec![1.0_f64, 0.0, 0.0, -1.0], [2, 2].c(), &device));
        let err = rt::linalg::eigvalsh_f((&a, &bad_b)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
    }
}
