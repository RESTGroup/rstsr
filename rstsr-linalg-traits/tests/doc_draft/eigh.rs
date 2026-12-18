//! `doc_draft` twins for the [`eigh`](rstsr_linalg_traits::traits_def::eigh)
//! anchor docstring (`src/docs/eigh.md`) and for the builder example of the
//! [`EighArgs`](rstsr_linalg_traits::traits_def::EighArgs) docstring
//! (`src/traits_def.rs`).
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run.

use rstsr::prelude::linalg::{EighArgs, EighResult};
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// `A v == v diag(w)` within `1e-12` (shape-checked).
macro_rules! assert_eigen_residual {
    ($a:expr, $v:expr, $w:expr) => {{
        let lhs = $a % $v;
        let rhs = $v % rt::diag($w);
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice());
        assert!(rt::allclose(&lhs, &rhs, Some(1e-12)), "residual too large:\n{}", &lhs - &rhs);
    }};
}

/// `v^T v == I` within `1e-12` (shape-checked).
macro_rules! assert_orthonormal {
    ($device:expr, $v:expr) => {{
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), $device));
        let vtv = $v.t() % $v;
        assert_eq!(vtv.shape().as_slice(), eye.shape().as_slice());
        assert!(rt::allclose(&vtv, &eye, Some(1e-12)), "not orthonormal:\n{vtv}");
    }};
}

mod doc_eigh {
    use super::*;

    #[test]
    fn doc_eigh_standard_default_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // symmetric matrix `[[2, 1], [1, 2]]`, eigenvalues `1` and `3`
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        let result = rt::linalg::eigh(&a);
        let w = &result.eigenvalues;
        let v = &result.eigenvectors;

        println!("eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 1 3]");
        println!("eigenvalues shape: {:?}", w.shape());
        assert_eq!(format!("{:?}", w.shape()), "[2]");
        println!("eigenvectors shape: {:?}", v.shape());
        assert_eq!(format!("{:?}", v.shape()), "[2, 2]");

        // invariants: `A v = v diag(w)`, orthonormal columns, input untouched
        assert_eigen_residual!(&a, v, w);
        assert_orthonormal!(&device, v);
        assert!(rt::allclose(&a, &rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)), None));

        // an owned Faer input is consumed and produces fresh outputs
        let owned = rt::linalg::eigh(a.to_owned());
        assert_eigen_residual!(&a, &owned.eigenvectors, &owned.eigenvalues);
        assert_orthonormal!(&device, &owned.eigenvectors);
    }

    #[test]
    fn doc_eigh_uplo_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // deliberately not symmetric: only the triangle named by `uplo` is read
        let a = rt::asarray((vec![2.0_f64, 5.0, 1.0, 2.0], [2, 2].c(), &device));

        let default = rt::linalg::eigh(&a);
        println!("default (Lower under RowMajor):\n{}", default.eigenvalues);
        assert_eq!(format!("{}", default.eigenvalues), "[ 1 3]");

        let lower = rt::linalg::eigh((&a, Lower));
        println!("explicit Lower:\n{}", lower.eigenvalues);
        assert_eq!(format!("{}", lower.eigenvalues), "[ 1 3]");

        let upper = rt::linalg::eigh((&a, Upper));
        println!("explicit Upper:\n{}", upper.eigenvalues);
        assert_eq!(format!("{}", upper.eigenvalues), "[ -3 7]");
        // the eigenpairs belong to the symmetrized matrix the triangle defines
        let sym_upper = rt::asarray((vec![2.0_f64, 5.0, 5.0, 2.0], [2, 2].c(), &device));
        assert_eigen_residual!(&sym_upper, &upper.eigenvectors, &upper.eigenvalues);
    }

    #[test]
    fn doc_eigh_stack_orders_faer() {
        // two diagonal matrices per stack element, eigenvalues `2, 5` and `3, 6`
        let data = vec![2.0_f64, 0.0, 0.0, 5.0, 3.0, 0.0, 0.0, 6.0];

        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row_device));
        let row = rt::linalg::eigh(&a_row);
        println!("row-major eigenvalues:\n{}", row.eigenvalues);
        assert_eq!(format!("{}", row.eigenvalues), "[[ 2 5]\n [ 3 6]]");
        println!("row-major eigenvalues shape: {:?}", row.eigenvalues.shape());
        assert_eq!(format!("{:?}", row.eigenvalues.shape()), "[2, 2]");
        println!("row-major eigenvectors shape: {:?}", row.eigenvectors.shape());
        assert_eq!(format!("{:?}", row.eigenvectors.shape()), "[2, 2, 2]");

        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let a_col = rt::asarray((data, [2, 2, 2].f(), &col_device));
        let col = rt::linalg::eigh(&a_col);
        println!("column-major eigenvalues:\n{}", col.eigenvalues);
        assert_eq!(format!("{}", col.eigenvalues), "[[ 2 3]\n [ 5 6]]");
        println!("column-major eigenvalues shape: {:?}", col.eigenvalues.shape());
        assert_eq!(format!("{:?}", col.eigenvalues.shape()), "[2, 2]");
        println!("column-major eigenvectors shape: {:?}", col.eigenvectors.shape());
        assert_eq!(format!("{:?}", col.eigenvectors.shape()), "[2, 2, 2]");
    }

    #[test]
    fn doc_eigh_generalized_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        let default = rt::linalg::eigh((&a, &b));
        println!("generalized default:\n{}", default.eigenvalues);
        assert_eq!(format!("{}", default.eigenvalues), "[ 0.25 0.75]");
        let explicit = rt::linalg::eigh((&a, &b, Lower));
        println!("generalized explicit uplo:\n{}", explicit.eigenvalues);
        assert_eq!(format!("{}", explicit.eigenvalues), "[ 0.25 0.75]");

        // eig_type 1: `A v = lambda B v` with `B`-orthonormal columns
        let v = &default.eigenvectors;
        let w = &default.eigenvalues;
        let lhs = &a % v;
        let rhs = &b % v % rt::diag(w);
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice());
        assert!(rt::allclose(&lhs, &rhs, Some(1e-12)));
        let btb = v.t() % &b % v;
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert!(rt::allclose(&btb, &eye, Some(1e-12)));

        // eig_type 2: `A B v = lambda v`; eig_type 3: `B A v = lambda v`
        let type2 = rt::linalg::eigh((&a, &b, Lower, 2));
        println!("generalized eig_type 2:\n{}", type2.eigenvalues);
        assert_eq!(format!("{}", type2.eigenvalues), "[ 4 12]");
        let ab = &a % &b;
        assert_eigen_residual!(&ab, &type2.eigenvectors, &type2.eigenvalues);
        let btb2 = type2.eigenvectors.t() % &b % &type2.eigenvectors;
        assert_eq!(btb2.shape().as_slice(), eye.shape().as_slice());
        assert!(rt::allclose(&btb2, &eye, Some(1e-12)), "type 2 is not B-orthonormal:\n{btb2}");

        let type3 = rt::linalg::eigh((&a, &b, Lower, 3));
        println!("generalized eig_type 3:\n{}", type3.eigenvalues);
        assert_eq!(format!("{}", type3.eigenvalues), "[ 4 12]");
        let ba = &b % &a;
        assert_eigen_residual!(&ba, &type3.eigenvectors, &type3.eigenvalues);
        let b_inv = rt::linalg::inv(&b);
        let binv3 = type3.eigenvectors.t() % &b_inv % &type3.eigenvectors;
        assert_eq!(binv3.shape().as_slice(), eye.shape().as_slice());
        assert!(rt::allclose(&binv3, &eye, Some(1e-12)), "type 3 is not inv(B)-orthonormal:\n{binv3}");

        // both generalized inputs are read-only
        assert!(rt::allclose(&a, &rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)), None));
        assert!(rt::allclose(&b, &rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)), None));
    }

    #[test]
    fn doc_eigh_generalized_complex_diagonal_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // Lower defines [[2, 1], [1, 2]]; the upper entry and diagonal
        // imaginary parts do not belong to that Hermitian matrix.
        let a = rt::asarray((
            vec![
                num::Complex::new(2.0, 5.0),
                num::Complex::new(50.0, 50.0),
                num::Complex::new(1.0, 0.0),
                num::Complex::new(2.0, -3.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let b = rt::asarray((
            vec![
                num::Complex::new(4.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(0.0, 0.0),
                num::Complex::new(4.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));

        let result = rt::linalg::eigh((&a, &b, Lower, 1));
        println!("complex generalized eigenvalues:\n{}", result.eigenvalues);
        assert_eq!(format!("{}", result.eigenvalues), "[ 0.25 0.75]");

        let hermitian_a = rt::asarray((
            vec![
                num::Complex::new(2.0, 0.0),
                num::Complex::new(1.0, 0.0),
                num::Complex::new(1.0, 0.0),
                num::Complex::new(2.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let lhs = &hermitian_a % &result.eigenvectors;
        let rhs = &b % &result.eigenvectors % rt::diag(&result.eigenvalues);
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice());
        assert!(rt::allclose(&lhs, &rhs, Some(1e-12)));
    }

    #[test]
    fn doc_eigh_generalized_batch_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // a stack of two matrices against a single 2-D `b`
        let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 8.0], [2, 2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        let result = rt::linalg::eigh((&a, &b));
        println!("batched generalized eigenvalues:\n{}", result.eigenvalues);
        assert_eq!(format!("{}", result.eigenvalues), "[[ 0.5 1]\n [ 1.5 2]]");
        println!("batched generalized eigenvalues shape: {:?}", result.eigenvalues.shape());
        assert_eq!(format!("{:?}", result.eigenvalues.shape()), "[2, 2]");
        println!("batched generalized eigenvectors shape: {:?}", result.eigenvectors.shape());
        assert_eq!(format!("{:?}", result.eigenvectors.shape()), "[2, 2, 2]");

        // a batch shape that does not broadcast against `b` is an error
        let b_stack =
            rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0], [3, 2, 2].c(), &device));
        let err = rt::linalg::eigh_f((a.view(), b_stack.view())).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }

    #[test]
    fn doc_eigh_builder_openblas() {
        let device = DeviceOpenBLAS::default();
        // the builder takes 2-D operands
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        // defaults of the built record
        let args = EighArgs::default().a(a.view()).build().unwrap();
        assert!(args.uplo.is_none());
        assert!(!args.eigvals_only);
        assert_eq!(args.eig_type, 1);
        assert!(args.subset_by_index.is_none());
        assert!(args.subset_by_value.is_none());
        assert!(args.driver.is_none());

        // `a` is required: building without it fails at build time
        let empty: EighArgs<'_, '_, DeviceOpenBLAS, f64> = EighArgs::default();
        let err = empty.build().err().unwrap();
        assert!(matches!(err.inner, RSTSRError::BuilderError(_)), "{err}");

        let standard = rt::linalg::eigh(EighArgs::default().a(a.view()).build().unwrap());
        println!("builder standard eigenvalues:\n{}", standard.eigenvalues);
        assert_eq!(format!("{}", standard.eigenvalues), "[ 1 3]");
        println!("builder standard eigenvalues shape: {:?}", standard.eigenvalues.shape());
        assert_eq!(format!("{:?}", standard.eigenvalues.shape()), "[2]");
        // an immutable `a` leaves the input untouched and returns a fresh buffer
        assert!(rt::allclose(
            &a,
            &rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>(),
            None
        ));
        let v = standard.eigenvectors.into_owned();
        assert_eigen_residual!(&a, &v, &standard.eigenvalues);
        assert_orthonormal!(&device, &v);

        // the built record is accepted directly as well
        let record = EighArgs::default().a(a.view()).build().unwrap();
        let from_record = rt::linalg::eigh(record);
        assert_eq!(format!("{}", from_record.eigenvalues), "[ 1 3]");

        let general = rt::linalg::eigh(EighArgs::default().a(a.view()).b(b.view()).build().unwrap());
        println!("builder generalized eigenvalues:\n{}", general.eigenvalues);
        assert_eq!(format!("{}", general.eigenvalues), "[ 0.25 0.75]");
        // `eig_type = 1` on a BLAS device: `A v = lambda B v` with `B`-orthonormal columns
        let gv = general.eigenvectors.to_owned();
        let lhs = &a % &gv;
        let rhs = &b % &gv % rt::diag(&general.eigenvalues);
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice());
        assert!(rt::allclose(&lhs, &rhs, Some(1e-12)));
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let btb = gv.t() % &b % &gv;
        assert!(rt::allclose(&btb, &eye, Some(1e-12)));

        // LAPACK normalization for generalized problem types 2 and 3
        let b_inv = rt::linalg::inv(&b);
        for eig_type in [2, 3] {
            let args = EighArgs::default().a(a.view()).b(b.view()).eig_type(eig_type).build().unwrap();
            let result = rt::linalg::eigh(args);
            assert_eq!(format!("{}", result.eigenvalues), "[ 4 12]");
            let v = result.eigenvectors.to_owned();
            let lhs = if eig_type == 2 { &a % &b % &v } else { &b % &a % &v };
            let rhs = &v % rt::diag(&result.eigenvalues);
            assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice());
            assert!(rt::allclose(&lhs, &rhs, Some(1e-12)));
            let normalization = if eig_type == 2 { v.t() % &b % &v } else { v.t() % &b_inv % &v };
            assert_eq!(normalization.shape().as_slice(), eye.shape().as_slice());
            assert!(
                rt::allclose(&normalization, &eye, Some(1e-12)),
                "eig_type {eig_type} normalization:\n{normalization}"
            );
        }

        // accepted drivers
        for driver in ["ev", "evd"] {
            let args = EighArgs::default().a(a.view()).driver(driver).build().unwrap();
            let result = rt::linalg::eigh(args);
            assert_eq!(format!("{}", result.eigenvalues), "[ 1 3]");
        }
        for driver in ["gv", "gvd"] {
            let args = EighArgs::default().a(a.view()).b(b.view()).driver(driver).build().unwrap();
            let result = rt::linalg::eigh(args);
            assert_eq!(format!("{}", result.eigenvalues), "[ 0.25 0.75]");
        }

        // accepted by the builder, refused at run time
        let args = EighArgs::default().a(a.view()).driver("evr").build().unwrap();
        let err = rt::linalg::eigh_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        let args = EighArgs::default().a(a.view()).subset_by_index((0, 1)).build().unwrap();
        let err = rt::linalg::eigh_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err}");

        let args = EighArgs::default().a(a.view()).eigvals_only(true).build().unwrap();
        let err = rt::linalg::eigh_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // the builder forwards `eig_type` to the driver without an RSTSR-side
        // range check; the driver reports the illegal value
        let args = EighArgs::default().a(a.view()).b(b.view()).eig_type(4).build().unwrap();
        let err = rt::linalg::eigh_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
    }

    #[test]
    fn doc_eigh_builder_scratch_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();

        // a mutable `a` receives the eigenvectors
        let mut a_mut = a.to_owned();
        let result = rt::linalg::eigh(EighArgs::default().a(a_mut.view_mut()).build().unwrap());
        let v = result.eigenvectors.to_owned();
        println!("builder in-place eigenvalues:\n{}", result.eigenvalues);
        assert_eq!(format!("{}", result.eigenvalues), "[ 1 3]");
        assert!(rt::allclose(&a_mut, &v, Some(1e-12)));

        // a mutable `b` is scratch: LAPACK overwrites it with its Cholesky factor
        let a_ref = a.to_owned();
        let mut b_mut = b.to_owned();
        let result = rt::linalg::eigh(EighArgs::default().a(a_ref.view()).b(b_mut.view_mut()).build().unwrap());
        assert_eq!(format!("{}", result.eigenvalues), "[ 0.25 0.75]");
        println!("builder b after the call:\n{b_mut}");
        assert_eq!(format!("{b_mut}"), "[[ 2 0]\n [ 0 2]]");
        assert!(rt::allclose(&a_ref, &a, None));

        // off-order mutable `b` uses a work copy and remains untouched
        let a_ref = a.to_owned();
        let mut b_off_order = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].f(), &device)).into_dim::<Ix2>();
        let result = rt::linalg::eigh(EighArgs::default().a(a_ref.view()).b(b_off_order.view_mut()).build().unwrap());
        assert_eq!(format!("{}", result.eigenvalues), "[ 0.25 0.75]");
        assert!(rt::allclose(&b_off_order, &b, None));
    }

    #[test]
    fn doc_eigh_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));

        // immutable input: copied into a fresh buffer, input untouched
        let immutable = rt::linalg::eigh(&a);
        assert!(rt::allclose(&a, &rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)), None));
        assert_eigen_residual!(&a, &immutable.eigenvectors, &immutable.eigenvalues);

        // tuple conversion, both directions
        let (w, v) = rt::linalg::eigh(&a).into();
        println!("tuple-converted eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 1 3]");
        let rebuilt: EighResult<_, _> = (w, v).into();
        assert_eq!(format!("{}", rebuilt.eigenvalues), "[ 1 3]");

        // mutable input whose layout matches the device order: overwritten in place
        let mut mutable = a.to_owned();
        let result = rt::linalg::eigh(mutable.view_mut());
        let EighResult { eigenvalues: w, eigenvectors: v } = result;
        println!("in-place eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 1 3]");
        let v_copy = v.to_owned();
        drop(v);
        assert!(rt::allclose(&mutable, &v_copy, Some(1e-12)));

        // mutable input of the other layout: a work buffer is written back
        let mut off_order = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].f(), &device));
        let off_result = rt::linalg::eigh(off_order.view_mut());
        let off_copy = off_result.eigenvectors.to_owned();
        drop(off_result);
        assert!(rt::allclose(&off_order, &off_copy, Some(1e-12)));

        // owned input: the owned tensor becomes the eigenvector output
        let owned = a.to_owned();
        let owned_result = rt::linalg::eigh(owned);
        assert_eigen_residual!(&a, &owned_result.eigenvectors, &owned_result.eigenvalues);
    }

    #[test]
    fn doc_eigh_refusals_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));

        // not square
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::eigh_f(nonsquare.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // fewer than two dimensions
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::eigh_f(vector.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // generalized problem type outside 1..=3 (tuple forms validate)
        let err = rt::linalg::eigh_f((&a, &b, Lower, 4)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // `b` that is not positive definite
        let bad_b = rt::asarray((vec![1.0_f64, 0.0, 0.0, -1.0], [2, 2].c(), &device));
        let err = rt::linalg::eigh_f((&a, &bad_b)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // mismatched matrix shapes in the generalized form
        let b_3 = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 4.0], [3, 3].c(), &device));
        let err = rt::linalg::eigh_f((&a, &b_3)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }
}
