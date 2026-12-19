//! `doc_draft` twins for the [`tanm`](rstsr_linalg_traits::traits_def::tanm) anchor
//! docstring (`src/docs/tanm.md`).
//!
//! Every displayed output of that docstring originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. The family is implemented on
//! CPU BLAS devices only (`src/blas_impl/tanm.rs`), so the tests run on
//! `DeviceOpenBLAS` under both default orders. The dtype never changes (real
//! in, real out; complex in, complex out); a real input never produces a
//! complex result.
//!
//! `N = [[0, 1], [0, 0]]` is nilpotent, so `tanm(N) = N` is exact; `R = [[0, -1], [1, 0]]` has
//! eigenvalues `±i`, so `tanm(R) = tanh(1) R` (trigonometric and hyperbolic functions swap on an
//! imaginary-eigenvalue input).

use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// `N = [[0, 1], [0, 0]]` (nilpotent); every family has an exact closed form here.
const NILPOTENT: [f64; 4] = [0.0, 1.0, 0.0, 0.0];
/// `G = [[1, 2], [3, 4]]` (general real 2x2).
const GENERAL: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
/// `R = [[0, -1], [1, 0]]` (rotation; eigenvalues `±i`).
const ROTATION: [f64; 4] = [0.0, -1.0, 1.0, 0.0];
/// The identity `I`.
const EYE: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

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

/// Extract the primary message of an error (source path/line prefix stripped).
macro_rules! error_body {
    ($err:expr, $variant:ident) => {{
        let err = $err;
        let msg = match &err.inner {
            RSTSRError::$variant(msg) => msg,
            _ => panic!("expected RSTSRError::{}, got {err}", stringify!($variant)),
        };
        let tag = concat!("Error::", stringify!($variant), " : ");
        msg.split(tag).nth(1).unwrap_or(msg.as_str()).to_owned()
    }};
}

/// Assert an error variant's primary message (source path/line prefix stripped)
/// against the real captured text and print it.
macro_rules! assert_error_body {
    ($err:expr, $variant:ident, $expected:expr) => {{
        let body = error_body!($err, $variant);
        println!("{body}");
        assert_eq!(body, $expected);
    }};
}

/// Print a fact line and assert its exact text.
macro_rules! assert_fact {
    ($actual:expr, $expected:expr) => {{
        let fact = $actual;
        println!("{fact}");
        assert_eq!(fact, $expected);
    }};
}

/// Maximum absolute difference of two real 2x2 tensors on `DeviceOpenBLAS`.
fn max_abs_diff(a: &Tensor<f64, DeviceOpenBLAS, IxD>, b: &Tensor<f64, DeviceOpenBLAS, IxD>) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..2 {
        for j in 0..2 {
            m = m.max((a[[i, j]] - b[[i, j]]).abs());
        }
    }
    m
}

/// Maximum absolute difference of two complex 2x2 tensors on `DeviceOpenBLAS`.
fn max_abs_diff_c(
    a: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD>,
    b: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD>,
) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..2 {
        for j in 0..2 {
            m = m.max((a[[i, j]] - b[[i, j]]).norm());
        }
    }
    m
}

mod doc_tanm {
    use super::*;

    #[test]
    fn doc_tanm_real_openblas() {
        let device = DeviceOpenBLAS::default();
        // `N = [[0, 1], [0, 0]]`: nilpotent, so the printed values are exact
        let n = rt::asarray((NILPOTENT.to_vec(), [2, 2].c(), &device));
        let result = rt::linalg::tanm(&n);
        println!("{result}");
        assert_eq!(format!("{result}"), "[[ 0 1]\n [ 0 0]]");
        assert_eq!(format!("{:?}", result.shape()), "[2, 2]");
        let expected = rt::asarray((vec![0.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &device));
        assert_eq!(max_abs_diff(&result, &expected), 0.0);
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = &result;

        // `R = [[0, -1], [1, 0]]` has eigenvalues ±i, so `tanm(R) = tanh(1) R`
        let r = rt::asarray((ROTATION.to_vec(), [2, 2].c(), &device));
        let r_result = rt::linalg::tanm(&r);
        println!("{r_result}");
        assert_eq!(format!("{r_result}"), "[[ 0 -0.761594155955765]\n [ 0.7615941559557651 0]]");
        let analytic = rt::asarray((vec![0.0, -1.0_f64.tanh(), 1.0_f64.tanh(), 0.0], [2, 2].c(), &device));
        assert_allclose!(&r_result, &analytic, 1e-14);
        let residual = max_abs_diff(&r_result, &analytic);
        assert!(residual <= 1e-14, "rotation residual {residual:.3e}");
        assert_fact!(
            format!("max |tanm(R) - (tanh(1) R)| = {residual:.3e}"),
            "max |tanm(R) - (tanh(1) R)| = 2.220e-16"
        );
    }

    #[test]
    fn doc_tanm_complex_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = num::Complex::<f64>::new;
        // complex nilpotent `[[0, 1+1i], [0, 0]]`: the closed form is exact
        let a = rt::asarray((vec![ci(0.0, 0.0), ci(1.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0)], [2, 2].c(), &device));
        let a_before = a.to_owned();
        let a_ptr = a.storage().as_ptr();
        let result = rt::linalg::tanm(&a);
        println!("{result}");
        assert_eq!(format!("{result}"), "[[ 0+0i 1+1i]\n [ 0+0i 0+0i]]");
        // the complex dtype is preserved
        let _: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> = &result;
        let expected = rt::asarray((vec![ci(0.0, 0.0), ci(1.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0)], [2, 2].c(), &device));
        assert_allclose!(&result, &expected, 0.0);
        assert_eq!(max_abs_diff_c(&result, &expected), 0.0);
        // the read-only input is unchanged and the output is fresh
        assert_allclose!(&a, &a_before, 0.0);
        assert_eq!(a.raw(), a_before.raw());
        assert_ne!(result.storage().as_ptr(), a_ptr);
    }

    #[test]
    fn doc_tanm_scalar_openblas() {
        let device = DeviceOpenBLAS::default();
        // a 1 x 1 matrix slice is the scalar function of its single entry
        let zero = rt::asarray((vec![0.0_f64], [1, 1].c(), &device));
        let z_result = rt::linalg::tanm(&zero);
        println!("{z_result}");
        assert_eq!(format!("{z_result}"), "[[ 0]]");
        assert_eq!(format!("{:?}", z_result.shape()), "[1, 1]");
        assert_eq!(z_result[[0, 0]], 0.0);
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = &z_result;

        let half = rt::asarray((vec![0.5_f64], [1, 1].c(), &device));
        let h_result = rt::linalg::tanm(&half);
        println!("{h_result}");
        assert_eq!(format!("{h_result}"), "[[ 0.5463024898437905]]");
        let scalar = 0.5_f64.tan();
        let residual = (h_result[[0, 0]] - scalar).abs();
        assert!(residual <= 1e-14, "1 x 1 residual {residual:.3e}");
        assert_fact!(
            format!("max |1 x 1 result - scalar tanm(0.5)| = {residual:.3e}"),
            "max |1 x 1 result - scalar tanm(0.5)| = 0.000e0"
        );
    }

    #[test]
    fn doc_tanm_stack_orders_openblas() {
        // three matrices N, 0, 2N: a RowMajor stack [3, 2, 2] and the same
        // matrices in the ColMajor layout [2, 2, 3]
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let row_data = vec![0.0_f64, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let col_data = vec![0.0_f64, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));

        let row = rt::linalg::tanm(&a_row);
        let col = rt::linalg::tanm(&a_col);
        println!("row-major shape: {:?}", row.shape());
        assert_eq!(format!("{:?}", row.shape()), "[3, 2, 2]");
        println!("column-major shape: {:?}", col.shape());
        assert_eq!(format!("{:?}", col.shape()), "[2, 2, 3]");
        println!("row-major stack:\n{row}");
        assert_eq!(format!("{row}"), "[[[ 0 1]\n  [ 0 0]]\n\n [[ 0 0]\n  [ 0 0]]\n\n [[ 0 2]\n  [ 0 0]]]");
        println!("column-major stack:\n{col}");
        assert_eq!(format!("{col}"), "[[[ 0 0 0]\n  [ 1 0 2]]\n\n [[ 0 0 0]\n  [ 0 0 0]]]");

        // the same three per-slice matrices in both orders
        let expected_slices = ["[[ 0 1]\n [ 0 0]]", "[[ 0 0]\n [ 0 0]]", "[[ 0 2]\n [ 0 0]]"];
        for (k, expected) in expected_slices.into_iter().enumerate() {
            let rs = row.i((k, .., ..));
            let cs = col.i((.., .., k));
            assert_eq!(format!("{rs}"), expected);
            assert_eq!(format!("{cs}"), expected);
            assert_eq!(format!("{:?}", rs.shape()), "[2, 2]");
            assert_eq!(format!("{:?}", cs.shape()), "[2, 2]");
        }
    }

    #[test]
    fn doc_tanm_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        // G = [[1, 2], [3, 4]]: general real input, so any scratch write would show
        let a = rt::asarray((GENERAL.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();
        let a_ptr = a.storage().as_ptr();
        let pure = rt::linalg::tanm(&a);

        // read-only `&TensorAny` input: only read, fresh output
        let read_only_unchanged = a.raw() == a_before.raw();
        assert!(read_only_unchanged);
        assert_ne!(pure.storage().as_ptr(), a_ptr);
        assert_fact!(
            format!("read-only &TensorAny input unchanged: {read_only_unchanged}"),
            "read-only &TensorAny input unchanged: true"
        );
        assert_fact!(
            format!("read-only output is fresh: {}", pure.storage().as_ptr() != a_ptr),
            "read-only output is fresh: true"
        );
        // read-only view: the same treatment
        let out_view = rt::linalg::tanm(a.view());
        assert_eq!(format!("{out_view}"), format!("{pure}"));
        assert_ne!(out_view.storage().as_ptr(), a_ptr);
        assert_eq!(a.raw(), a_before.raw());

        // in-order `TensorMut`: the caller's buffer keeps its address and values,
        // and the result is a fresh allocation
        let mut m = a.to_owned();
        let m_before = m.to_owned();
        let m_ptr = m.storage().as_ptr();
        let out_mut = rt::linalg::tanm(m.view_mut());
        assert_eq!(format!("{m}"), "[[ 1 2]\n [ 3 4]]");
        let mut_unchanged = m.raw() == m_before.raw();
        assert!(mut_unchanged);
        assert_eq!(m.storage().as_ptr(), m_ptr);
        assert_ne!(out_mut.storage().as_ptr(), m_ptr);
        assert_eq!(format!("{out_mut}"), format!("{pure}"));
        assert_fact!(
            format!("in-order TensorMut input unchanged: {mut_unchanged}"),
            "in-order TensorMut input unchanged: true"
        );
        assert_fact!(
            format!("in-order TensorMut input pointer stable: {}", m.storage().as_ptr() == m_ptr),
            "in-order TensorMut input pointer stable: true"
        );
        assert_fact!(
            format!("in-order TensorMut output is fresh: {}", out_mut.storage().as_ptr() != m_ptr),
            "in-order TensorMut output is fresh: true"
        );

        // off-order `TensorMut` (F-contiguous under the RowMajor device): copied
        // into a work buffer and not written back
        let mut off = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].f(), &device));
        let off_before = off.to_owned();
        let off_ptr = off.storage().as_ptr();
        let out_off = rt::linalg::tanm(off.view_mut());
        let off_unchanged = off.raw() == off_before.raw();
        assert!(off_unchanged);
        assert_eq!(off.storage().as_ptr(), off_ptr);
        assert_ne!(out_off.storage().as_ptr(), off_ptr);
        assert_eq!(format!("{out_off}"), format!("{pure}"));
        assert_fact!(
            format!("off-order TensorMut input unchanged: {off_unchanged}"),
            "off-order TensorMut input unchanged: true"
        );
        assert_fact!(
            format!("off-order TensorMut output is fresh: {}", out_off.storage().as_ptr() != off_ptr),
            "off-order TensorMut output is fresh: true"
        );

        // owned `Tensor`: consumed; the result is a fresh allocation and matches
        // the pure function of a copy taken before the call. The moved input
        // buffer cannot be inspected after the call; the observed ownership
        // facts are that the old allocation is not returned and the values agree
        // with the before-copy.
        let owned = a.to_owned();
        let owned_before = owned.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let out_owned = rt::linalg::tanm(owned);
        let expected = rt::linalg::tanm(&owned_before);
        let owned_fresh = out_owned.storage().as_ptr() != owned_ptr;
        let owned_matches = format!("{out_owned}") == format!("{expected}");
        assert!(owned_fresh);
        assert!(owned_matches);
        assert_fact!(format!("owned Tensor output is fresh: {owned_fresh}"), "owned Tensor output is fresh: true");
        assert_fact!(
            format!("owned Tensor result matches the before-copy: {owned_matches}"),
            "owned Tensor result matches the before-copy: true"
        );
    }

    #[test]
    fn doc_tanm_zero_size_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);

        // zero-size matrix axis [0, 0]: empty result, no error
        let empty = rt::full_f(([0usize, 0], 0.0_f64, &row_device)).unwrap();
        let result = rt::linalg::tanm(&empty);
        println!("zero-size shape: {:?}", result.shape());
        assert_eq!(format!("{:?}", result.shape()), "[0, 0]");
        // empty batch of 2x2 matrices [0, 2, 2]: empty result, no error
        let empty_batch = rt::full_f(([0usize, 2, 2], 0.0_f64, &row_device)).unwrap();
        let bresult = rt::linalg::tanm(&empty_batch);
        println!("empty-batch shape: {:?}", bresult.shape());
        assert_eq!(format!("{:?}", bresult.shape()), "[0, 2, 2]");

        // column-major: the same empty cases with the matrix axes leading
        let empty_col = rt::full_f(([0usize, 0], 0.0_f64, &col_device)).unwrap();
        let result_col = rt::linalg::tanm(&empty_col);
        println!("column-major zero-size shape: {:?}", result_col.shape());
        assert_eq!(format!("{:?}", result_col.shape()), "[0, 0]");
        let empty_batch_col = rt::full_f(([2usize, 2, 0], 0.0_f64, &col_device)).unwrap();
        let bresult_col = rt::linalg::tanm(&empty_batch_col);
        println!("column-major empty-batch shape: {:?}", bresult_col.shape());
        assert_eq!(format!("{:?}", bresult_col.shape()), "[2, 2, 0]");

        let ok = rt::linalg::tanm_f(&empty).is_ok()
            && rt::linalg::tanm_f(&empty_batch).is_ok()
            && rt::linalg::tanm_f(&empty_col).is_ok()
            && rt::linalg::tanm_f(&empty_batch_col).is_ok();
        assert!(ok);
        assert_fact!(format!("zero-size and empty batch return Ok: {ok}"), "zero-size and empty batch return Ok: true");
    }

    #[test]
    fn doc_tanm_refusals_openblas() {
        let device = DeviceOpenBLAS::default();

        // non-square 2x3 slice
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::tanm_f(&nonsquare).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "tanm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );

        // fewer than two dimensions: a 1-D tensor and a 0-D scalar
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::tanm_f(&vector).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &device));
        let err = rt::linalg::tanm_f(&scalar).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim");

        // a stack of non-square 2x3 slices fails with the same square error
        let batch = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let err = rt::linalg::tanm_f(&batch).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "tanm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
    }

    #[test]
    fn doc_tanm_identities_openblas() {
        let device = DeviceOpenBLAS::default();
        let g = rt::asarray((GENERAL.to_vec(), [2, 2].c(), &device));
        let eye = rt::asarray((EYE.to_vec(), [2, 2].c(), &device));
        let s = rt::linalg::sinm(&g);
        let c = rt::linalg::cosm(&g);
        let t = rt::linalg::tanm(&g);

        // real input -> real f64 output (never complex)
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = &s;
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = &c;
        let _: &Tensor<f64, DeviceOpenBLAS, IxD> = &t;
        let real_ok = !format!("{s}").contains('i') && !format!("{c}").contains('i') && !format!("{t}").contains('i');
        assert!(real_ok);
        assert_fact!(
            format!("real input yields a real f64 result: {real_ok}"),
            "real input yields a real f64 result: true"
        );

        // sinm(A)^2 + cosm(A)^2 == I
        let s2c2 = &(&s % &s) + &(&c % &c);
        assert_allclose!(&s2c2, &eye, 1e-12);
        let r_sum = max_abs_diff(&s2c2, &eye);
        assert!(r_sum <= 1e-12);
        assert_fact!(
            format!("max |sinm(A)^2 + cosm(A)^2 - I| = {r_sum:.3e}"),
            "max |sinm(A)^2 + cosm(A)^2 - I| = 3.331e-16"
        );

        // implemented composition: tanm solves cosm % X == sinm
        let comp = &c % &t;
        assert_allclose!(&comp, &s, 1e-12);
        let r_comp = max_abs_diff(&comp, &s);
        assert!(r_comp <= 1e-12);
        assert_fact!(
            format!("max |cosm(A) % tanm(A) - sinm(A)| = {r_comp:.3e}"),
            "max |cosm(A) % tanm(A) - sinm(A)| = 2.776e-17"
        );
        // the other product agrees (sinm, cosm, tanm are functions of A)
        let comp_rev = &t % &c;
        assert_allclose!(&comp_rev, &s, 1e-12);
        let r_comp_rev = max_abs_diff(&comp_rev, &s);
        assert!(r_comp_rev <= 1e-12);
        assert_fact!(
            format!("max |tanm(A) % cosm(A) - sinm(A)| = {r_comp_rev:.3e}"),
            "max |tanm(A) % cosm(A) - sinm(A)| = 1.110e-16"
        );
        // tanm == sinm % inv(cosm)
        let inv_c = rt::linalg::inv(&c);
        let via_inv = &s % &inv_c;
        assert_allclose!(&t, &via_inv, 1e-12);
        let r_inv = max_abs_diff(&t, &via_inv);
        assert!(r_inv <= 1e-12);
        assert_fact!(
            format!("max |tanm(A) - sinm(A) % inv(cosm(A))| = {r_inv:.3e}"),
            "max |tanm(A) - sinm(A) % inv(cosm(A))| = 1.110e-16"
        );

        // implemented composition: expm(i A) == cosm(A) + i sinm(A) for real A
        let ci = num::Complex::<f64>::new;
        let ig = rt::asarray((vec![ci(0.0, 1.0), ci(0.0, 2.0), ci(0.0, 3.0), ci(0.0, 4.0)], [2, 2].c(), &device));
        let eia = rt::linalg::expm(&ig);
        let mut expected_vec = Vec::new();
        for i in 0..2 {
            for j in 0..2 {
                expected_vec.push(ci(c[[i, j]], s[[i, j]]));
            }
        }
        let expected = rt::asarray((expected_vec, [2, 2].c(), &device));
        assert_allclose!(&eia, &expected, 1e-12);
        let r_eia = max_abs_diff_c(&eia, &expected);
        assert!(r_eia <= 1e-12);
        assert_fact!(
            format!("max |expm(i A) - (cosm(A) + i sinm(A))| = {r_eia:.3e}"),
            "max |expm(i A) - (cosm(A) + i sinm(A))| = 0.000e0"
        );

        // complex input: complex dtype and the same identity
        let cg = rt::asarray((vec![ci(0.0, 1.0), ci(1.0, 0.0), ci(0.0, 0.0), ci(0.0, 2.0)], [2, 2].c(), &device));
        let cs = rt::linalg::sinm(&cg);
        let cc = rt::linalg::cosm(&cg);
        let ct = rt::linalg::tanm(&cg);
        let _: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> = &cs;
        let _: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> = &cc;
        let _: &Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD> = &ct;
        let complex_ok =
            format!("{cs}").contains('i') && format!("{cc}").contains('i') && format!("{ct}").contains('i');
        assert!(complex_ok);
        assert_fact!(
            format!("complex input yields a complex result: {complex_ok}"),
            "complex input yields a complex result: true"
        );
        let ccomp = &cc % &ct;
        assert_allclose!(&ccomp, &cs, 1e-12);
        let r_ccomp = max_abs_diff_c(&ccomp, &cs);
        assert!(r_ccomp <= 1e-12);
        assert_fact!(
            format!("max |cosm(A) % tanm(A) - sinm(A)| (complex A) = {r_ccomp:.3e}"),
            "max |cosm(A) % tanm(A) - sinm(A)| (complex A) = 0.000e0"
        );
    }

    #[test]
    fn doc_tanm_docstring_lines_openblas() {
        use num::Complex;
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;
        let mut lines: Vec<String> = Vec::new();

        // real exact example
        let n = rt::asarray((NILPOTENT.to_vec(), [2, 2].c(), &device));
        lines.push(format!("tanm([[0, 1], [0, 0]]):\n{}", rt::linalg::tanm(&n)));

        // rotation example
        let r = rt::asarray((ROTATION.to_vec(), [2, 2].c(), &device));
        lines.push(format!("tanm([[0, -1], [1, 0]]):\n{}", rt::linalg::tanm(&r)));

        // complex example
        let ac = rt::asarray((vec![ci(0.0, 0.0), ci(1.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0)], [2, 2].c(), &device));
        lines.push(format!("tanm([[0, 1+1i], [0, 0]]):\n{}", rt::linalg::tanm(&ac)));

        // 1 x 1 scalar cases
        let z = rt::asarray((vec![0.0_f64], [1, 1].c(), &device));
        lines.push(format!("tanm([[0]]):\n{}", rt::linalg::tanm(&z)));
        let h = rt::asarray((vec![0.5_f64], [1, 1].c(), &device));
        lines.push(format!("tanm([[0.5]]):\n{}", rt::linalg::tanm(&h)));

        // stack orders
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let row_data = vec![0.0_f64, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let col_data = vec![0.0_f64, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let row = rt::linalg::tanm(&a_row);
        let col = rt::linalg::tanm(&a_col);
        lines.push(format!("row-major shape: {:?}", row.shape()));
        lines.push(format!("column-major shape: {:?}", col.shape()));
        lines.push(format!("row-major stack:\n{row}"));
        lines.push(format!("column-major stack:\n{col}"));

        // zero-size
        let empty = rt::full_f(([0usize, 0], 0.0_f64, &row_device)).unwrap();
        lines.push(format!("zero-size shape: {:?}", rt::linalg::tanm(&empty).shape()));
        let empty_batch = rt::full_f(([0usize, 2, 2], 0.0_f64, &row_device)).unwrap();
        lines.push(format!("empty-batch shape: {:?}", rt::linalg::tanm(&empty_batch).shape()));
        let empty_col = rt::full_f(([0usize, 0], 0.0_f64, &col_device)).unwrap();
        lines.push(format!("column-major zero-size shape: {:?}", rt::linalg::tanm(&empty_col).shape()));
        let empty_batch_col = rt::full_f(([2usize, 2, 0], 0.0_f64, &col_device)).unwrap();
        lines.push(format!("column-major empty-batch shape: {:?}", rt::linalg::tanm(&empty_batch_col).shape()));
        let ok = rt::linalg::tanm_f(&empty).is_ok()
            && rt::linalg::tanm_f(&empty_batch).is_ok()
            && rt::linalg::tanm_f(&empty_col).is_ok()
            && rt::linalg::tanm_f(&empty_batch_col).is_ok();
        assert!(ok);
        lines.push(format!("zero-size and empty batch return Ok: {ok}"));

        // refusals
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let nonsquare_body = error_body!(rt::linalg::tanm_f(&nonsquare).map(|_| ()).unwrap_err(), InvalidLayout);
        lines.push(format!("non-square error: {nonsquare_body}"));
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let vector_body = error_body!(rt::linalg::tanm_f(&vector).map(|_| ()).unwrap_err(), InvalidLayout);
        lines.push(format!("1-D error: {vector_body}"));
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &device));
        let scalar_body = error_body!(rt::linalg::tanm_f(&scalar).map(|_| ()).unwrap_err(), InvalidLayout);
        lines.push(format!("0-D error: {scalar_body}"));
        let batch = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let batch_body = error_body!(rt::linalg::tanm_f(&batch).map(|_| ()).unwrap_err(), InvalidLayout);
        lines.push(format!("non-square batch error: {batch_body}"));

        let block = lines.join("\n");
        println!("{block}");
        assert_eq!(block, "tanm([[0, 1], [0, 0]]):\n[[ 0 1]\n [ 0 0]]\ntanm([[0, -1], [1, 0]]):\n[[ 0 -0.761594155955765]\n [ 0.7615941559557651 0]]\ntanm([[0, 1+1i], [0, 0]]):\n[[ 0+0i 1+1i]\n [ 0+0i 0+0i]]\ntanm([[0]]):\n[[ 0]]\ntanm([[0.5]]):\n[[ 0.5463024898437905]]\nrow-major shape: [3, 2, 2]\ncolumn-major shape: [2, 2, 3]\nrow-major stack:\n[[[ 0 1]\n  [ 0 0]]\n\n [[ 0 0]\n  [ 0 0]]\n\n [[ 0 2]\n  [ 0 0]]]\ncolumn-major stack:\n[[[ 0 0 0]\n  [ 1 0 2]]\n\n [[ 0 0 0]\n  [ 0 0 0]]]\nzero-size shape: [0, 0]\nempty-batch shape: [0, 2, 2]\ncolumn-major zero-size shape: [0, 0]\ncolumn-major empty-batch shape: [2, 2, 0]\nzero-size and empty batch return Ok: true\nnon-square error: tanm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3\n1-D error: linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim\n0-D error: linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim\nnon-square batch error: tanm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3");
    }
}
