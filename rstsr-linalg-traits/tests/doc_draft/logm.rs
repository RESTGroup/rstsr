//! `doc_draft` twins for the [`logm`](rstsr_linalg_traits::traits_def::logm)
//! anchor docstring (`src/docs/logm.md`) and for the [`MatrixFunctionResult`]
//! docstring in `src/traits_def.rs` (region `matfun`).
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. `logm` is a CPU-BLAS-device
//! family (`DeviceOpenBLAS` here; there is no `DeviceFaer` entry). For a real
//! input the real kernel runs on a strictly triangular real Schur form with no
//! negative real eigenvalue; a 2x2 block or a negative real eigenvalue sends it
//! to the complex kernel, and the result is reported `Real` only when its
//! imaginary part is everywhere negligible (SciPy's `_maybe_real`).

use num::Complex;
use rstsr::prelude::linalg::MatrixFunctionResult;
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

/// Assert an error variant's primary message (source path/line prefix stripped)
/// against the real captured text and print it.
macro_rules! assert_error_body {
    ($err:expr, $variant:ident, $expected:expr) => {{
        let err = $err;
        let msg = match &err.inner {
            RSTSRError::$variant(msg) => msg,
            _ => panic!("expected RSTSRError::{}, got {err}", stringify!($variant)),
        };
        let tag = concat!("Error::", stringify!($variant), " : ");
        let body = msg.split(tag).nth(1).unwrap_or(msg.as_str()).to_owned();
        println!("{body}");
        assert_eq!(body, $expected);
    }};
}

/// The arm of a result as a plain label; the wildcard is required by
/// `#[non_exhaustive]`.
macro_rules! arm_name {
    ($r:expr) => {{
        match &$r {
            MatrixFunctionResult::Real(_) => "Real",
            MatrixFunctionResult::Complex(_) => "Complex",
            _ => "unknown",
        }
    }};
}

/// Extract the `Real` arm or panic (the wildcard is required by
/// `#[non_exhaustive]`).
macro_rules! expect_real {
    ($r:expr) => {{
        match $r {
            MatrixFunctionResult::Real(x) => x,
            _ => panic!("expected MatrixFunctionResult::Real"),
        }
    }};
}

/// Extract the `Complex` arm or panic (the wildcard is required by
/// `#[non_exhaustive]`).
macro_rules! expect_complex {
    ($r:expr) => {{
        match $r {
            MatrixFunctionResult::Complex(z) => z,
            _ => panic!("expected MatrixFunctionResult::Complex"),
        }
    }};
}

mod doc_logm {
    use super::*;

    #[test]
    fn doc_logm_real_triangular_openblas() {
        let device = DeviceOpenBLAS::default();

        // upper triangular, distinct positive eigenvalues 2 and 3: strictly
        // triangular real Schur form, real kernel
        let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
        let r = rt::linalg::logm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("arm: {arm}");
        let x = expect_real!(r);
        println!("logm([[2, 1], [0, 3]]):\n{x}");
        assert_eq!(format!("{x}"), "[[ 0.6931471805599453 0.4054651081081643]\n [ 0 1.0986122886681098]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2, 2]");
        println!("layout: {:?}", x.layout());
        assert_eq!(
            format!("{:?}", x.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0"
        );
        let e = rt::linalg::expm(&x);
        println!("expm(logm(a)):\n{e}");
        assert_eq!(format!("{e}"), "[[ 2 0.9999999999999997]\n [ 0 3.000000000000001]]");
        let line = format!("round-trip expm(logm(a)) allclose a: {}", rt::allclose(&e, &a, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "round-trip expm(logm(a)) allclose a: true");
        assert!(rt::allclose(&e, &a, Some(1e-12)));

        // upper triangular with eigenvalues 1 and 3
        let b = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0], [2, 2].c(), &device));
        let rb = rt::linalg::logm(&b);
        assert_eq!(arm_name!(rb), "Real");
        let xb = expect_real!(rb);
        println!("logm([[1, 2], [0, 3]]):\n{xb}");
        assert_eq!(format!("{xb}"), "[[ 0 1.0986122886681096]\n [ 0 1.0986122886681098]]");
        let eb = rt::linalg::expm(&xb);
        println!("expm(logm(b)):\n{eb}");
        assert_eq!(format!("{eb}"), "[[ 1 2.0000000000000004]\n [ 0 3.000000000000001]]");
        let line = format!("round-trip expm(logm(b)) allclose b: {}", rt::allclose(&eb, &b, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "round-trip expm(logm(b)) allclose b: true");
        assert!(rt::allclose(&eb, &b, Some(1e-12)));

        // diagonal input: the clean printed example
        let d = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let rd = rt::linalg::logm(&d);
        assert_eq!(arm_name!(rd), "Real");
        let xd = expect_real!(rd);
        println!("logm([[1, 0], [0, 2]]):\n{xd}");
        assert_eq!(format!("{xd}"), "[[ 0 0]\n [ 0 0.6931471805599453]]");
        let ed = rt::linalg::expm(&xd);
        println!("expm(logm(d)):\n{ed}");
        assert_eq!(format!("{ed}"), "[[ 1 0]\n [ 0 2]]");
        assert_allclose!(&ed, &d, 1e-12);
    }

    #[test]
    fn doc_logm_2x2_block_openblas() {
        let device = DeviceOpenBLAS::default();

        // rotation by 90 degrees: the real Schur form carries a 2x2 block, so
        // the complex kernel runs; the back-transformed result is real to
        // rounding (imaginary part everywhere <= 1e6 eps), so the Real arm wins
        let a = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
        let r = rt::linalg::logm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("rotation arm: {arm}");
        let x = expect_real!(r);
        println!("logm([[0, -1], [1, 0]]):\n{x}");
        assert_eq!(
            format!("{x}"),
            "[[ -0.0000000000000002220446049250313 -1.5707963267948963]\n [ 1.5707963267948963 -0.0000000000000002220446049250313]]"
        );
        let expected: Tensor<f64, DeviceOpenBLAS, IxD> = rt::asarray((
            vec![0.0_f64, -std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2, 0.0],
            [2, 2].c(),
            &device,
        ));
        assert_allclose!(&x, &expected, 1e-12);
        let e = rt::linalg::expm(&x);
        println!("expm(logm(a)):\n{e}");
        assert_eq!(
            format!("{e}"),
            "[[ 0.0000000000000004440892098500626 -0.9999999999999997]\n [ 0.9999999999999997 0.00000000000000033306690738754696]]"
        );
        let line = format!("rotation round-trip expm(logm(a)) allclose a: {}", rt::allclose(&e, &a, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "rotation round-trip expm(logm(a)) allclose a: true");
        assert!(rt::allclose(&e, &a, Some(1e-12)));

        // rotation scaled by 2: `ln(2) I + (pi/2) J`, still the Real arm
        let b = rt::asarray((vec![0.0_f64, -2.0, 2.0, 0.0], [2, 2].c(), &device));
        let rb = rt::linalg::logm(&b);
        assert_eq!(arm_name!(rb), "Real");
        let xb = expect_real!(rb);
        println!("logm([[0, -2], [2, 0]]):\n{xb}");
        assert_eq!(
            format!("{xb}"),
            "[[ 0.693147180559945 -1.5707963267948963]\n [ 1.5707963267948963 0.693147180559945]]"
        );
        let expected_b: Tensor<f64, DeviceOpenBLAS, IxD> = rt::asarray((
            vec![
                std::f64::consts::LN_2,
                -std::f64::consts::FRAC_PI_2,
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::LN_2,
            ],
            [2, 2].c(),
            &device,
        ));
        assert_allclose!(&xb, &expected_b, 1e-12);
        let eb = rt::linalg::expm(&xb);
        let line =
            format!("scaled-rotation round-trip expm(logm(b)) allclose b: {}", rt::allclose(&eb, &b, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "scaled-rotation round-trip expm(logm(b)) allclose b: true");
        assert!(rt::allclose(&eb, &b, Some(1e-12)));
    }

    #[test]
    fn doc_logm_complex_branch_openblas() {
        let device = DeviceOpenBLAS::default();

        // negative real eigenvalue: log(-1) has imaginary part pi, so the
        // complex kernel result is not real-valued and the Complex arm is kept
        let a = rt::asarray((vec![-1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let r = rt::linalg::logm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("arm: {arm}");
        let z = expect_complex!(r);
        println!("logm([[-1, 0], [0, 2]]):\n{z}");
        assert_eq!(
            format!("{z}"),
            "[[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]\n [ 0+0i 0.6931471805599442+0i]]"
        );
        let e = rt::linalg::expm(&z);
        println!("expm(logm(a)):\n{e}");
        assert_eq!(
            format!("{e}"),
            "[[ -0.9999999999999998+0.0000000000000001224646799147353i 0+0i]\n [ 0+0i 1.9999999999999978+0i]]"
        );
        let line = format!("round-trip expm(logm(a)) allclose a: {}", rt::allclose(&e, &a, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "round-trip expm(logm(a)) allclose a: true");
        assert!(rt::allclose(&e, &a, Some(1e-12)));

        // a 2x2 block plus a negative real eigenvalue in a 3 x 3 matrix
        let b = rt::asarray((vec![-1.0_f64, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0], [3, 3].c(), &device));
        let rb = rt::linalg::logm(&b);
        let arm_b = arm_name!(rb);
        assert_eq!(arm_b, "Complex");
        println!("3x3 arm: {arm_b}");
        let zb = expect_complex!(rb);
        println!("3x3 shape: {:?}", zb.shape());
        assert_eq!(format!("{:?}", zb.shape()), "[3, 3]");
        let eb = rt::linalg::expm(&zb);
        let line = format!("3x3 round-trip expm(logm(b)) allclose b: {}", rt::allclose(&eb, &b, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "3x3 round-trip expm(logm(b)) allclose b: true");
        assert!(rt::allclose(&eb, &b, Some(1e-12)));

        // general real matrix with a negative real eigenvalue (-0.372...)
        let c = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rc = rt::linalg::logm(&c);
        let arm_c = arm_name!(rc);
        assert_eq!(arm_c, "Complex");
        println!("general negative-eigenvalue arm: {arm_c}");
        let zc = expect_complex!(rc);
        let ec = rt::linalg::expm(&zc);
        let line = format!("general round-trip expm(logm(c)) allclose c: {}", rt::allclose(&ec, &c, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "general round-trip expm(logm(c)) allclose c: true");
        assert!(rt::allclose(&ec, &c, Some(1e-12)));
    }

    #[test]
    fn doc_logm_complex_input_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        // complex diagonal input: the Complex arm is the only reachable arm
        let a = rt::asarray((vec![ci(2.0, 0.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(3.0, 0.0)], [2, 2].c(), &device));
        let r = rt::linalg::logm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("complex input arm: {arm}");
        let z = expect_complex!(r);
        println!("logm([[2+0i, 0+0i], [0+0i, 3+0i]]):\n{z}");
        assert_eq!(format!("{z}"), "[[ 0.6931471805599453+0i 0+0i]\n [ 0+0i 1.0986122886681098+0i]]");
        let e = rt::linalg::expm(&z);
        println!("expm(logm(a)):\n{e}");
        assert_eq!(format!("{e}"), "[[ 2+0i 0+0i]\n [ 0+0i 3.0000000000000004+0i]]");
        let line = format!("round-trip expm(logm(a)) allclose a: {}", rt::allclose(&e, &a, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "round-trip expm(logm(a)) allclose a: true");
        assert!(rt::allclose(&e, &a, Some(1e-12)));

        // complex upper triangular input with clean values
        let b = rt::asarray((vec![ci(1.0, 1.0), ci(1.0, 0.0), ci(0.0, 0.0), ci(1.0, -1.0)], [2, 2].c(), &device));
        let rb = rt::linalg::logm(&b);
        assert_eq!(arm_name!(rb), "Complex");
        let zb = expect_complex!(rb);
        println!("logm([[1+1i, 1], [0, 1-1i]]):\n{zb}");
        assert_eq!(
            format!("{zb}"),
            "[[ 0.3465735902799727+0.7853981633974483i 0.7853981633974483+0i]\n [ 0+0i 0.3465735902799727-0.7853981633974483i]]"
        );
        let eb = rt::linalg::expm(&zb);
        let line = format!("round-trip expm(logm(b)) allclose b: {}", rt::allclose(&eb, &b, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "round-trip expm(logm(b)) allclose b: true");
        assert!(rt::allclose(&eb, &b, Some(1e-12)));

        // general complex triangular input
        let c = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
        let rc = rt::linalg::logm(&c);
        assert_eq!(arm_name!(rc), "Complex");
        let zc = expect_complex!(rc);
        println!("logm([[1+1i, 2], [0, 3-1i]]):\n{zc}");
        assert_eq!(
            format!("{zc}"),
            "[[ 0.3465735902799727+0.7853981633974483i 0.9559338370055703-0.15121488078852008i]\n [ 0+0i 1.151292546497023-0.3217505543966422i]]"
        );
        let ec = rt::linalg::expm(&zc);
        let line = format!("round-trip expm(logm(c)) allclose c: {}", rt::allclose(&ec, &c, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "round-trip expm(logm(c)) allclose c: true");
        assert!(rt::allclose(&ec, &c, Some(1e-12)));
    }

    #[test]
    fn doc_logm_singular_openblas() {
        let device = DeviceOpenBLAS::default();
        let expected = "\"\\\"logm: the matrix is singular; no logarithm exists\\\"\" = \"logm: the matrix is singular; no logarithm exists\"";

        // real kernel path: singular triangular and general positive-semidefinite
        let s1 = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let err = rt::linalg::logm_f(&s1).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, expected);

        let s2 = rt::asarray((vec![1.0_f64, 2.0, 0.0, 0.0], [2, 2].c(), &device));
        let err = rt::linalg::logm_f(&s2).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, expected);

        let s3 = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &device));
        let err = rt::linalg::logm_f(&s3).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, expected);

        // complex kernel path: negative real eigenvalue plus a zero eigenvalue
        let s4 = rt::asarray((vec![-1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let err = rt::linalg::logm_f(&s4).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, expected);

        // 1 x 1 zero
        let s5 = rt::asarray((vec![0.0_f64], [1, 1].c(), &device));
        let err = rt::linalg::logm_f(&s5).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, expected);

        // the error path leaves an in-order mutable input untouched
        let mut m = s1.to_owned();
        let m_before = m.to_owned();
        let m_ptr = m.storage().as_ptr();
        let err = rt::linalg::logm_f(m.view_mut()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, expected);
        println!("singular mutable input same address: {}", m.storage().as_ptr() == m_ptr);
        assert_eq!(m.storage().as_ptr(), m_ptr);
        println!("singular mutable input after the error:\n{m}");
        assert_eq!(format!("{m}"), "[[ 1 0]\n [ 0 0]]");
        println!("singular mutable input unchanged: {}", rt::allclose(&m, &m_before, Some(0.0)));
        assert!(rt::allclose(&m, &m_before, Some(0.0)));
    }

    #[test]
    fn doc_logm_zero_size_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        // 1 x 1 slices
        let a = rt::asarray((vec![2.0_f64], [1, 1].c(), &device));
        let r = rt::linalg::logm(&a);
        assert_eq!(arm_name!(r), "Real");
        let x = expect_real!(r);
        println!("logm([[2]]):\n{x}");
        assert_eq!(format!("{x}"), "[[ 0.6931471805599453]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[1, 1]");

        let a1 = rt::asarray((vec![1.0_f64], [1, 1].c(), &device));
        let r1 = rt::linalg::logm(&a1);
        assert_eq!(arm_name!(r1), "Real");
        let x1 = expect_real!(r1);
        println!("logm([[1]]):\n{x1}");
        assert_eq!(format!("{x1}"), "[[ 0]]");

        // zero-size: no driver call, Real follows a real input
        let z = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let rz = rt::linalg::logm(&z);
        let arm_z = arm_name!(rz);
        assert_eq!(arm_z, "Real");
        println!("zero-size arm: {arm_z}");
        let xz = expect_real!(rz);
        println!("zero-size shape: {:?}", xz.shape());
        assert_eq!(format!("{:?}", xz.shape()), "[0, 0]");
        println!("zero-size value:\n{xz}");
        assert_eq!(format!("{xz}"), "[]");

        // non-empty batch of zero-size slices
        let zb = rt::full_f(([2usize, 0, 0], 0.0_f64, &device)).unwrap();
        let rzb = rt::linalg::logm(&zb);
        assert_eq!(arm_name!(rzb), "Real");
        let xzb = expect_real!(rzb);
        println!("zero-slice batch shape: {:?}", xzb.shape());
        assert_eq!(format!("{:?}", xzb.shape()), "[2, 0, 0]");
        println!("zero-slice batch value:\n{xzb}");
        assert_eq!(format!("{xzb}"), "[]");

        // empty batch of non-zero 2 x 2 slices
        let eb = rt::full_f(([0usize, 2, 2], 0.0_f64, &device)).unwrap();
        let reb = rt::linalg::logm(&eb);
        let arm_b = arm_name!(reb);
        assert_eq!(arm_b, "Real");
        println!("empty-batch arm: {arm_b}");
        let xeb = expect_real!(reb);
        println!("empty-batch shape: {:?}", xeb.shape());
        assert_eq!(format!("{:?}", xeb.shape()), "[0, 2, 2]");
        println!("empty-batch value:\n{xeb}");
        assert_eq!(format!("{xeb}"), "[]");

        // complex zero-size keeps the Complex arm
        let zc = rt::full_f(([0usize, 0], ci(0.0, 0.0), &device)).unwrap();
        let rzc = rt::linalg::logm(&zc);
        let arm_c = arm_name!(rzc);
        assert_eq!(arm_c, "Complex");
        println!("complex zero-size arm: {arm_c}");
        let xzc = expect_complex!(rzc);
        println!("complex zero-size shape: {:?}", xzc.shape());
        assert_eq!(format!("{:?}", xzc.shape()), "[0, 0]");
        println!("complex zero-size value:\n{xzc}");
        assert_eq!(format!("{xzc}"), "[]");
    }

    #[test]
    fn doc_logm_refusals_openblas() {
        let device = DeviceOpenBLAS::default();

        // not square: 2 x 3
        let nonsquare = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let err = rt::linalg::logm_f(&nonsquare).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "logm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );

        // fewer than two dimensions: 1-D tensor
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::logm_f(&vector).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        // a batch of non-square slices fails with the same layout error
        let batch = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let err = rt::linalg::logm_f(&batch).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "logm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
    }

    #[test]
    fn doc_logm_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        // general positive-spectrum matrix: the Schur path runs
        let a = rt::asarray((vec![2.0_f64, 1.0, 3.0, 2.0], [2, 2].c(), &device));
        let a_before = a.to_owned();

        // read-only input: unchanged, fresh output buffer
        let r = rt::linalg::logm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("read-only arm: {arm}");
        let x = expect_real!(r);
        println!("read-only input unchanged: {}", rt::allclose(&a, &a_before, Some(0.0)));
        assert!(rt::allclose(&a, &a_before, Some(0.0)));
        println!("read-only output fresh: {}", x.storage().as_ptr() != a.storage().as_ptr());
        assert_ne!(x.storage().as_ptr(), a.storage().as_ptr());
        let e = rt::linalg::expm(&x);
        let line = format!("round-trip expm(logm(a)) allclose a: {}", rt::allclose(&e, &a, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "round-trip expm(logm(a)) allclose a: true");
        assert!(rt::allclose(&e, &a, Some(1e-12)));

        // in-order mutable view: same address, same contents, fresh output
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let rm = rt::linalg::logm(m.view_mut());
        assert_eq!(arm_name!(rm), "Real");
        let xm = expect_real!(rm);
        println!("mutable input same address: {}", m.storage().as_ptr() == m_ptr);
        assert_eq!(m.storage().as_ptr(), m_ptr);
        println!("mutable input after the call:\n{m}");
        assert_eq!(format!("{m}"), "[[ 2 1]\n [ 3 2]]");
        println!("mutable input unchanged: {}", rt::allclose(&m, &a_before, Some(0.0)));
        assert!(rt::allclose(&m, &a_before, Some(0.0)));
        println!("mutable output fresh: {}", xm.storage().as_ptr() != m_ptr);
        assert_ne!(xm.storage().as_ptr(), m_ptr);
        let em = rt::linalg::expm(&xm);
        assert!(rt::allclose(&em, &a, Some(1e-12)));

        // owned input: the output does not reuse the input allocation
        let owned = a.to_owned();
        let old_ptr = owned.storage().as_ptr();
        let ro = rt::linalg::logm(owned);
        assert_eq!(arm_name!(ro), "Real");
        let xo = expect_real!(ro);
        println!("owned output fresh: {}", xo.storage().as_ptr() != old_ptr);
        assert_ne!(xo.storage().as_ptr(), old_ptr);
        assert!(rt::allclose(&rt::linalg::expm(&xo), &a, Some(1e-12)));

        // column-major device in-order `.f()` mutable view: only read
        let mut dev_col = DeviceOpenBLAS::default();
        dev_col.set_default_order(ColMajor);
        let acol = rt::asarray((vec![2.0_f64, 3.0, 1.0, 2.0], [2, 2].f(), &dev_col));
        let acol_before = acol.to_owned();
        let mut mc = acol.to_owned();
        let mc_ptr = mc.storage().as_ptr();
        let rmc = rt::linalg::logm(mc.view_mut());
        assert_eq!(arm_name!(rmc), "Real");
        let xmc = expect_real!(rmc);
        println!("col in-order mutable input after the call:\n{mc}");
        assert_eq!(format!("{mc}"), "[[ 2 1]\n [ 3 2]]");
        println!("col mutable same address: {}", mc.storage().as_ptr() == mc_ptr);
        assert_eq!(mc.storage().as_ptr(), mc_ptr);
        println!("col mutable unchanged: {}", rt::allclose(&mc, &acol_before, Some(0.0)));
        assert!(rt::allclose(&mc, &acol_before, Some(0.0)));
        println!("col mutable output fresh: {}", xmc.storage().as_ptr() != mc_ptr);
        assert_ne!(xmc.storage().as_ptr(), mc_ptr);
        assert!(rt::allclose(&rt::linalg::expm(&xmc), &acol, Some(1e-12)));

        // error path: a singular in-order mutable view is rejected without a write
        let mut sm = rt::asarray((vec![1.0_f64, 2.0, 0.0, 0.0], [2, 2].c(), &device));
        let sm_before = sm.to_owned();
        let sm_ptr = sm.storage().as_ptr();
        let err = rt::linalg::logm_f(sm.view_mut()).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"logm: the matrix is singular; no logarithm exists\\\"\" = \"logm: the matrix is singular; no logarithm exists\""
        );
        println!("singular mutable input after the error:\n{sm}");
        assert_eq!(format!("{sm}"), "[[ 1 2]\n [ 0 0]]");
        println!("singular mutable same address: {}", sm.storage().as_ptr() == sm_ptr);
        assert_eq!(sm.storage().as_ptr(), sm_ptr);
        println!("singular mutable unchanged: {}", rt::allclose(&sm, &sm_before, Some(0.0)));
        assert!(rt::allclose(&sm, &sm_before, Some(0.0)));
    }

    #[test]
    fn doc_logm_docstring_lines_openblas() {
        // the exact lines displayed in `src/docs/logm.md`
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
        let r = rt::linalg::logm(&a);
        let arm = arm_name!(r);
        let x = expect_real!(r);
        let l1 = format!("a:\n{a}");
        println!("{l1}");
        assert_eq!(l1, "a:\n[[ 2 1]\n [ 0 3]]");
        let l2 = format!("logm(a):\n{x}");
        println!("{l2}");
        assert_eq!(l2, "logm(a):\n[[ 0.6931471805599453 0.4054651081081643]\n [ 0 1.0986122886681098]]");
        let l3 = format!("arm: {arm}");
        println!("{l3}");
        assert_eq!(l3, "arm: Real");
        let e = rt::linalg::expm(&x);
        let l4 = format!("expm(logm(a)):\n{e}");
        println!("{l4}");
        assert_eq!(l4, "expm(logm(a)):\n[[ 2 0.9999999999999997]\n [ 0 3.000000000000001]]");
        let l5 = format!("expm(logm(a)) allclose a: {}", rt::allclose(&e, &a, Some(1e-12)));
        println!("{l5}");
        assert_eq!(l5, "expm(logm(a)) allclose a: true");
        let l6 = format!("layout:\n{:?}", x.layout());
        println!("{l6}");
        assert_eq!(l6, "layout:\n2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0");

        // real diagonal
        let d = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let rd = rt::linalg::logm(&d);
        let xd = expect_real!(rd);
        let l7 = format!("logm([[1, 0], [0, 2]]):\n{xd}");
        println!("{l7}");
        assert_eq!(l7, "logm([[1, 0], [0, 2]]):\n[[ 0 0]\n [ 0 0.6931471805599453]]");

        // a 2x2 block (rotation): complex kernel, Real arm via `_maybe_real`
        let rot = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
        let rrot = rt::linalg::logm(&rot);
        let ar = arm_name!(rrot);
        let zr = expect_real!(rrot);
        let l8 = format!("logm([[0, -1], [1, 0]]):\n{zr}");
        println!("{l8}");
        assert_eq!(
            l8,
            "logm([[0, -1], [1, 0]]):\n[[ -0.0000000000000002220446049250313 -1.5707963267948963]\n [ 1.5707963267948963 -0.0000000000000002220446049250313]]"
        );
        let l9 = format!("rotation arm: {ar}");
        println!("{l9}");
        assert_eq!(l9, "rotation arm: Real");

        // scaled rotation: clean printed values
        let rot2 = rt::asarray((vec![0.0_f64, -2.0, 2.0, 0.0], [2, 2].c(), &device));
        let rr2 = rt::linalg::logm(&rot2);
        let xr2 = expect_real!(rr2);
        let l10 = format!("logm([[0, -2], [2, 0]]):\n{xr2}");
        println!("{l10}");
        assert_eq!(
            l10,
            "logm([[0, -2], [2, 0]]):\n[[ 0.693147180559945 -1.5707963267948963]\n [ 1.5707963267948963 0.693147180559945]]"
        );

        // negative real eigenvalue: Complex arm
        let neg = rt::asarray((vec![-1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let rneg = rt::linalg::logm(&neg);
        let arm_neg = arm_name!(rneg);
        let zneg = expect_complex!(rneg);
        let l11 = format!("logm([[-1, 0], [0, 2]]):\n{zneg}");
        println!("{l11}");
        assert_eq!(
            l11,
            "logm([[-1, 0], [0, 2]]):\n[[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]\n [ 0+0i 0.6931471805599442+0i]]"
        );
        let l12 = format!("arm: {arm_neg}");
        println!("{l12}");
        assert_eq!(l12, "arm: Complex");

        // complex input
        let c1 = rt::asarray((vec![ci(2.0, 0.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(3.0, 0.0)], [2, 2].c(), &device));
        let rc1 = rt::linalg::logm(&c1);
        let zc1 = expect_complex!(rc1);
        let l13 = format!("logm([[2+0i, 0+0i], [0+0i, 3+0i]]):\n{zc1}");
        println!("{l13}");
        assert_eq!(
            l13,
            "logm([[2+0i, 0+0i], [0+0i, 3+0i]]):\n[[ 0.6931471805599453+0i 0+0i]\n [ 0+0i 1.0986122886681098+0i]]"
        );
        let c2 = rt::asarray((vec![ci(1.0, 1.0), ci(1.0, 0.0), ci(0.0, 0.0), ci(1.0, -1.0)], [2, 2].c(), &device));
        let rc2 = rt::linalg::logm(&c2);
        let zc2 = expect_complex!(rc2);
        let l14 = format!("logm([[1+1i, 1], [0, 1-1i]]):\n{zc2}");
        println!("{l14}");
        assert_eq!(
            l14,
            "logm([[1+1i, 1], [0, 1-1i]]):\n[[ 0.3465735902799727+0.7853981633974483i 0.7853981633974483+0i]\n [ 0+0i 0.3465735902799727-0.7853981633974483i]]"
        );

        // stack where one slice needs the complex branch: the whole stack is Complex
        let stack = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0, -1.0, 0.0, 0.0, 2.0], [2, 2, 2].c(), &device));
        let rs = rt::linalg::logm(&stack);
        let arm_s = arm_name!(rs);
        let zs = expect_complex!(rs);
        let l15 = format!("stack arm: {arm_s}");
        println!("{l15}");
        assert_eq!(l15, "stack arm: Complex");
        let l16 = format!("logm(stack):\n{zs}");
        println!("{l16}");
        assert_eq!(
            l16,
            "logm(stack):\n[[[ 0+0i 1.0986122886681096+0i]\n  [ 0+0i 1.0986122886681098+0i]]\n\n [[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]\n  [ 0+0i 0.6931471805599442+0i]]]"
        );
        let l17 = format!("slice 0:\n{}", zs.i((0, .., ..)));
        println!("{l17}");
        assert_eq!(l17, "slice 0:\n[[ 0+0i 1.0986122886681096+0i]\n [ 0+0i 1.0986122886681098+0i]]");
        let l18 = format!("slice 1:\n{}", zs.i((1, .., ..)));
        println!("{l18}");
        assert_eq!(
            l18,
            "slice 1:\n[[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]\n [ 0+0i 0.6931471805599442+0i]]"
        );

        // 1 x 1 and empty shapes
        let one = rt::asarray((vec![2.0_f64], [1, 1].c(), &device));
        let rone = rt::linalg::logm(&one);
        let xone = expect_real!(rone);
        let l19 = format!("logm([[2]]):\n{xone}");
        println!("{l19}");
        assert_eq!(l19, "logm([[2]]):\n[[ 0.6931471805599453]]");
        let zero = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let rzero = rt::linalg::logm(&zero);
        let xzero = expect_real!(rzero);
        let l20 = format!("logm([[]]): shape {:?}, value:\n{xzero}", xzero.shape());
        println!("{l20}");
        assert_eq!(l20, "logm([[]]): shape [0, 0], value:\n[]");

        // ownership: the input is only read
        let own = rt::asarray((vec![2.0_f64, 1.0, 3.0, 2.0], [2, 2].c(), &device));
        let before = own.to_owned();
        let mut m = own.to_owned();
        let m_ptr = m.storage().as_ptr();
        let rm = rt::linalg::logm(m.view_mut());
        assert_eq!(arm_name!(rm), "Real");
        let _ = expect_real!(rm);
        let l21 = format!("in-order mutable input after the call:\n{m}");
        println!("{l21}");
        assert_eq!(l21, "in-order mutable input after the call:\n[[ 2 1]\n [ 3 2]]");
        let l22 = format!("mutable input unchanged: {}", rt::allclose(&m, &before, Some(0.0)));
        println!("{l22}");
        assert_eq!(l22, "mutable input unchanged: true");
        println!("mutable input same address: {}", m.storage().as_ptr() == m_ptr);
        assert_eq!(m.storage().as_ptr(), m_ptr);

        // refusals
        let nonsquare = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let err = rt::linalg::logm_f(&nonsquare).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "logm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::logm_f(&vector).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        // singular
        let s1 = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let err = rt::linalg::logm_f(&s1).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"logm: the matrix is singular; no logarithm exists\\\"\" = \"logm: the matrix is singular; no logarithm exists\""
        );
    }

    #[test]
    fn doc_logm_stack_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let row_data = vec![2.0_f64, 1.0, 0.0, 3.0, 1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 2.0];
        let col_data = vec![2.0_f64, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 2.0];
        let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let row = expect_real!(rt::linalg::logm(&a_row));
        let col = expect_real!(rt::linalg::logm(&a_col));
        let l1 = format!("row-major shape: {:?}", row.shape());
        println!("{l1}");
        assert_eq!(l1, "row-major shape: [3, 2, 2]");
        let l2 = format!("column-major shape: {:?}", col.shape());
        println!("{l2}");
        assert_eq!(l2, "column-major shape: [2, 2, 3]");
        let l3 = format!("row-major slice 0:\n{}", row.i((0, .., ..)));
        println!("{l3}");
        assert_eq!(l3, "row-major slice 0:\n[[ 0.6931471805599453 0.4054651081081643]\n [ 0 1.0986122886681098]]");
        let l4 = format!("column-major slice 0:\n{}", col.i((.., .., 0)));
        println!("{l4}");
        assert_eq!(l4, "column-major slice 0:\n[[ 0.6931471805599453 0.4054651081081643]\n [ 0 1.0986122886681098]]");
        for k in 0..3 {
            let xr = row.i((k, .., ..)).to_owned();
            let ar = a_row.i((k, .., ..)).to_owned();
            assert_allclose!(rt::linalg::expm(&xr), &ar, 1e-12);
            let xc = col.i((.., .., k)).to_owned();
            let ac = a_col.i((.., .., k)).to_owned();
            assert_allclose!(rt::linalg::expm(&xc), &ac, 1e-12);
        }
    }
}
