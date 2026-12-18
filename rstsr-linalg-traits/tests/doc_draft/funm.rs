//! `doc_draft` twins for the [`funm`](rstsr_linalg_traits::traits_def::funm)
//! anchor docstring (`src/docs/funm.md`) and for the [`MatrixFunctionResult`]
//! docstring in `src/traits_def.rs` (region `matfun`).
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. `funm` is a CPU-BLAS-device
//! family (`DeviceOpenBLAS` here; there is no `DeviceFaer` entry). The closure
//! sees complex scalars in both dtype branches; a real input is reported `Real`
//! only when the imaginary part of the result is everywhere negligible
//! (`_maybe_real`), and a complex input always gives `Complex`. A defective
//! matrix is not an error: the recurrence skips the division on a vanishing
//! denominator and keeps the pre-division entry (SciPy's silent inaccuracy).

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

mod doc_funm {
    use super::*;

    #[test]
    fn doc_funm_exp_real_openblas() {
        let device = DeviceOpenBLAS::default();
        let f = |z: &Complex<f64>| z.exp();

        // diagonal real input: the closure sees `1` and `2`, the result is real
        let a = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let r = rt::linalg::funm((&a, f));
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("arm: {arm}");
        let x = expect_real!(r);
        println!("funm((a, exp)):\n{x}");
        assert_eq!(format!("{x}"), "[[ 2.718281828459045 0]\n [ 0 7.38905609893065]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2, 2]");
        println!("layout: {:?}", x.layout());
        assert_eq!(
            format!("{:?}", x.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0"
        );
        let e = rt::linalg::expm(&a);
        println!("expm(a):\n{e}");
        assert_eq!(format!("{e}"), "[[ 2.718281828459045 0]\n [ 0 7.38905609893065]]");
        assert_allclose!(&x, &e, 1e-14);
        let line = format!("funm == expm: {}", rt::allclose(&x, &e, Some(1e-14)));
        println!("{line}");
        assert_eq!(line, "funm == expm: true");

        // upper triangular real input
        let b = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0], [2, 2].c(), &device));
        let rb = rt::linalg::funm((&b, f));
        assert_eq!(arm_name!(rb), "Real");
        let xb = expect_real!(rb);
        println!("funm((b, exp)):\n{xb}");
        assert_eq!(format!("{xb}"), "[[ 2.718281828459045 17.367255094728623]\n [ 0 20.085536923187668]]");
        let eb = rt::linalg::expm(&b);
        println!("expm(b):\n{eb}");
        assert_eq!(format!("{eb}"), "[[ 2.7182818284590455 17.367255094728648]\n [ 0 20.08553692318771]]");
        assert_allclose!(&xb, &eb, 1e-12);
        let line = format!("funm vs expm allclose b (tol 1e-12): {}", rt::allclose(&xb, &eb, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "funm vs expm allclose b (tol 1e-12): true");

        // general real input (Schur path)
        let c = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rc = rt::linalg::funm((&c, f));
        assert_eq!(arm_name!(rc), "Real");
        let xc = expect_real!(rc);
        println!("funm((c, exp)):\n{xc}");
        assert_eq!(
            format!("{xc}"),
            "[[ 51.96895619870501 74.73656456700321]\n [ 112.10484685050483 164.07380304920983]]"
        );
        let ec = rt::linalg::expm(&c);
        println!("expm(c):\n{ec}");
        assert_eq!(
            format!("{ec}"),
            "[[ 51.96895619870506 74.73656456700327]\n [ 112.10484685050493 164.07380304920994]]"
        );
        assert_allclose!(&xc, &ec, 1e-12);
        let line = format!("funm vs expm allclose c (tol 1e-12): {}", rt::allclose(&xc, &ec, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "funm vs expm allclose c (tol 1e-12): true");
    }

    #[test]
    fn doc_funm_genuinely_complex_openblas() {
        let device = DeviceOpenBLAS::default();
        let f_ln = |z: &Complex<f64>| z.ln();
        let f_cis = |z: &Complex<f64>| Complex::new(z.re.cos(), z.re.sin());

        // ln of a negative real eigenvalue is `ln|1| + i pi`: genuinely complex
        let a = rt::asarray((vec![-1.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let r = rt::linalg::funm((&a, f_ln));
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("ln arm: {arm}");
        let z = expect_complex!(r);
        println!("funm(([[-1, 0], [0, 4]], ln)):\n{z}");
        assert_eq!(format!("{z}"), "[[ 0+3.141592653589793i 0+0i]\n [ 0+0i 1.3862943611198906+0i]]");

        // ln of a general real matrix with a negative real eigenvalue
        let b = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rb = rt::linalg::funm((&b, f_ln));
        assert_eq!(arm_name!(rb), "Complex");
        let zb = expect_complex!(rb);
        println!("funm(([[1, 2], [3, 4]], ln)):\n{zb}");
        assert_eq!(
            format!("{zb}"),
            "[[ -0.3504398139985536+2.3911179544517247i 0.9293512057047018-1.0937621702091038i]\n [ 1.3940268085570526-1.6406432553136556i 1.043586994558499+0.7504746991380689i]]"
        );

        // a closure that is complex-valued on real scalars: `cos(x) + i sin(x)`
        let d = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let rd = rt::linalg::funm((&d, f_cis));
        assert_eq!(arm_name!(rd), "Complex");
        let zd = expect_complex!(rd);
        println!("funm(([[1, 0], [0, 2]], cis)):\n{zd}");
        assert_eq!(
            format!("{zd}"),
            "[[ 0.5403023058681398+0.8414709848078965i 0+0i]\n [ 0+0i -0.4161468365471424+0.9092974268256817i]]"
        );

        // the same closure on the zero matrix returns `1 + 0i`: the arm follows
        // the values (`_maybe_real`), not the closure
        let z0 = rt::asarray((vec![0.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let r0 = rt::linalg::funm((&z0, f_cis));
        let arm0 = arm_name!(r0);
        assert_eq!(arm0, "Real");
        println!("cis on zero matrix arm: {arm0}");
        let x0 = expect_real!(r0);
        println!("funm(([[0, 0], [0, 0]], cis)):\n{x0}");
        assert_eq!(format!("{x0}"), "[[ 1 0]\n [ 0 1]]");
    }

    #[test]
    fn doc_funm_defective_openblas() {
        let device = DeviceOpenBLAS::default();
        let f = |z: &Complex<f64>| z.exp();

        // SciPy's defective example: `[[1, 1], [0, 1]]` with `exp`. The Schur
        // form has a repeated eigenvalue, the recurrence skips the division on
        // the vanishing denominator and the superdiagonal entry keeps `0`.
        let a = rt::asarray((vec![1.0_f64, 1.0, 0.0, 1.0], [2, 2].c(), &device));
        let r = rt::linalg::funm((&a, f));
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("defective arm: {arm}");
        let x = expect_real!(r);
        println!("funm(([[1, 1], [0, 1]], exp)):\n{x}");
        assert_eq!(format!("{x}"), "[[ 2.718281828459045 0]\n [ 0 2.718281828459045]]");

        // what comes back is exactly `[[e, 0], [0, e]]`, not the exact `[[e, e], [0, e]]`
        let e = std::f64::consts::E;
        let wrong = rt::asarray((vec![e, 0.0, 0.0, e], [2, 2].c(), &device));
        let exact = rt::asarray((vec![e, e, 0.0, e], [2, 2].c(), &device));
        let line = format!("matches [[e, 0], [0, e]]: {}", rt::allclose(&x, &wrong, Some(1e-14)));
        println!("{line}");
        assert_eq!(line, "matches [[e, 0], [0, e]]: true");
        assert_allclose!(&x, &wrong, 1e-14);
        let line = format!("matches exact [[e, e], [0, e]]: {}", rt::allclose(&x, &exact, Some(1e-14)));
        println!("{line}");
        assert_eq!(line, "matches exact [[e, e], [0, e]]: false");
        assert!(!rt::allclose(&x, &exact, Some(1e-14)));

        // the caller's residual check sees the inaccuracy
        let sq = &x % &x;
        println!("funm(a) % funm(a):\n{sq}");
        assert_eq!(format!("{sq}"), "[[ 7.3890560989306495 0]\n [ 0 7.3890560989306495]]");

        // `expm` gets the exact value: contrast with the `funm` result
        let ep = rt::linalg::expm(&a);
        println!("expm([[1, 1], [0, 1]]):\n{ep}");
        assert_eq!(format!("{ep}"), "[[ 2.7182818284590455 2.718281828459045]\n [ 0 2.7182818284590455]]");
        let line = format!("funm vs expm allclose (tol 1e-6): {}", rt::allclose(&x, &ep, Some(1e-6)));
        println!("{line}");
        assert_eq!(line, "funm vs expm allclose (tol 1e-6): false");
    }

    #[test]
    fn doc_funm_complex_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;
        let f_exp = |z: &Complex<f64>| z.exp();
        let f_sq = |z: &Complex<f64>| *z * *z;

        // complex input with exp: Complex arm, compare with `expm`
        let a = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
        let r = rt::linalg::funm((&a, f_exp));
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("complex exp arm: {arm}");
        let z = expect_complex!(r);
        println!("funm((complex [[1+1i, 2], [0, 3-1i]], exp)):\n{z}");
        assert_eq!(
            format!("{z}"),
            "[[ 1.4686939399158851+2.2873552871788423i 14.286159898305506-4.902591924023433i]\n [ 0+0i 10.852261914197959-16.901396535150095i]]"
        );
        let e = rt::linalg::expm(&a);
        println!("expm(complex a):\n{e}");
        assert_eq!(
            format!("{e}"),
            "[[ 1.4686939399158851+2.2873552871788423i 14.286159898305504-4.902591924023432i]\n [ 0+0i 10.852261914197959-16.901396535150095i]]"
        );
        assert_allclose!(&z, &e, 1e-12);
        let line = format!("funm vs expm allclose (tol 1e-12): {}", rt::allclose(&z, &e, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "funm vs expm allclose (tol 1e-12): true");

        // complex input with z^2: exact, and equals `matrix_power(a, 2)`
        let r2 = rt::linalg::funm((&a, f_sq));
        assert_eq!(arm_name!(r2), "Complex");
        let z2 = expect_complex!(r2);
        println!("funm((complex a, z^2)):\n{z2}");
        assert_eq!(format!("{z2}"), "[[ 0+2i 8+0i]\n [ 0+0i 8-6i]]");
        let mp = rt::linalg::matrix_power((&a, 2isize));
        println!("matrix_power((complex a, 2)):\n{mp}");
        assert_eq!(format!("{mp}"), "[[ 0+2i 8+0i]\n [ 0+0i 8-6i]]");
        assert_allclose!(&z2, &mp, 0.0);

        // complex input whose values are real: still the Complex arm
        let d = rt::asarray((vec![ci(1.0, 0.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(2.0, 0.0)], [2, 2].c(), &device));
        let rd = rt::linalg::funm((&d, f_exp));
        let arm_d = arm_name!(rd);
        assert_eq!(arm_d, "Complex");
        println!("complex real-valued arm: {arm_d}");
        let zd = expect_complex!(rd);
        println!("funm((complex diag(1, 2), exp)):\n{zd}");
        assert_eq!(format!("{zd}"), "[[ 2.718281828459045+0i 0+0i]\n [ 0+0i 7.38905609893065+0i]]");
    }

    #[test]
    fn doc_funm_stack_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;
        let f_exp = |z: &Complex<f64>| z.exp();
        let f_ln = |z: &Complex<f64>| z.ln();

        // mixed stack with ln: the second slice is genuinely complex, so the
        // whole stack is Complex and the first slice carries `im = 0`
        let a = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0, -1.0, 0.0, 0.0, 4.0], [2, 2, 2].c(), &device));
        let r = rt::linalg::funm((&a, f_ln));
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("ln stack arm: {arm}");
        let z = expect_complex!(r);
        println!("shape: {:?}", z.shape());
        assert_eq!(format!("{:?}", z.shape()), "[2, 2, 2]");
        println!("layout: {:?}", z.layout());
        assert_eq!(
            format!("{:?}", z.layout()),
            "3-Dim (dyn), contiguous: Cc\nshape: [2, 2, 2], stride: [4, 2, 1], offset: 0"
        );
        println!("funm((stack, ln)):\n{z}");
        assert_eq!(
            format!("{z}"),
            "[[[ 0+0i 1.0986122886681098+0i]\n  [ 0+0i 1.0986122886681098+0i]]\n\n [[ 0+3.141592653589793i 0+0i]\n  [ 0+0i 1.3862943611198906+0i]]]"
        );
        println!("slice 0:\n{}", z.i((0, .., ..)));
        assert_eq!(format!("{}", z.i((0, .., ..))), "[[ 0+0i 1.0986122886681098+0i]\n [ 0+0i 1.0986122886681098+0i]]");
        println!("slice 1:\n{}", z.i((1, .., ..)));
        assert_eq!(format!("{}", z.i((1, .., ..))), "[[ 0+3.141592653589793i 0+0i]\n [ 0+0i 1.3862943611198906+0i]]");

        // real stack with exp: both slices real, so the stack stays Real
        let b = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0, 1.0, 0.0, 0.0, 2.0], [2, 2, 2].c(), &device));
        let rb = rt::linalg::funm((&b, f_exp));
        let arm_b = arm_name!(rb);
        assert_eq!(arm_b, "Real");
        println!("exp stack arm: {arm_b}");
        let xb = expect_real!(rb);
        println!("funm((stack, exp)):\n{xb}");
        assert_eq!(
            format!("{xb}"),
            "[[[ 2.718281828459045 17.367255094728623]\n  [ 0 20.085536923187668]]\n\n [[ 2.718281828459045 0]\n  [ 0 7.38905609893065]]]"
        );

        // a complex stack is Complex even where the values are real
        let c = rt::asarray((
            vec![
                ci(1.0, 0.0),
                ci(0.0, 0.0),
                ci(0.0, 0.0),
                ci(2.0, 0.0),
                ci(1.0, 0.0),
                ci(0.0, 0.0),
                ci(0.0, 0.0),
                ci(2.0, 0.0),
            ],
            [2, 2, 2].c(),
            &device,
        ));
        let rc = rt::linalg::funm((&c, f_exp));
        let arm_c = arm_name!(rc);
        assert_eq!(arm_c, "Complex");
        println!("complex stack arm: {arm_c}");
        let zc = expect_complex!(rc);
        println!("funm((complex stack, exp)):\n{zc}");
        assert_eq!(
            format!("{zc}"),
            "[[[ 2.718281828459045+0i 0+0i]\n  [ 0+0i 7.38905609893065+0i]]\n\n [[ 2.718281828459045+0i 0+0i]\n  [ 0+0i 7.38905609893065+0i]]]"
        );
    }

    #[test]
    fn doc_funm_closure_capture_openblas() {
        let device = DeviceOpenBLAS::default();

        // a capturing closure (`move`, Copy capture) still satisfies
        // `Fn(&Complex<f64>) -> Complex<f64> + Send + Sync`
        let scale = 2.0_f64;
        let f_scaled = move |z: &Complex<f64>| *z * scale;
        let a = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let r = rt::linalg::funm((&a, f_scaled));
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("capturing closure arm: {arm}");
        let x = expect_real!(r);
        println!("funm(([[1, 0], [0, 2]], 2*z)):\n{x}");
        assert_eq!(format!("{x}"), "[[ 2 0]\n [ 0 4]]");

        // z^2 on a triangular input: exact and equal to `matrix_power`
        let f_sq = |z: &Complex<f64>| *z * *z;
        let b = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0], [2, 2].c(), &device));
        let rb = rt::linalg::funm((&b, f_sq));
        assert_eq!(arm_name!(rb), "Real");
        let xb = expect_real!(rb);
        println!("funm(([[1, 2], [0, 3]], z^2)):\n{xb}");
        assert_eq!(format!("{xb}"), "[[ 1 8]\n [ 0 9]]");
        let mp = rt::linalg::matrix_power((&b, 2isize));
        println!("matrix_power((b, 2)):\n{mp}");
        assert_eq!(format!("{mp}"), "[[ 1 8]\n [ 0 9]]");
        assert_allclose!(&xb, &mp, 0.0);

        // z^2 on a general real input: the Schur path carries last-bit rounding
        let c = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rc = rt::linalg::funm((&c, f_sq));
        assert_eq!(arm_name!(rc), "Real");
        let xc = expect_real!(rc);
        println!("funm(([[1, 2], [3, 4]], z^2)):\n{xc}");
        assert_eq!(
            format!("{xc}"),
            "[[ 7.000000000000001 10.000000000000002]\n [ 15.000000000000004 22.000000000000004]]"
        );
    }

    #[test]
    fn doc_funm_zero_size_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;
        let f_exp = |z: &Complex<f64>| z.exp();
        let f_ln = |z: &Complex<f64>| z.ln();

        // 1 x 1 slices
        let a = rt::asarray((vec![1.0_f64], [1, 1].c(), &device));
        let r = rt::linalg::funm((&a, f_exp));
        assert_eq!(arm_name!(r), "Real");
        let x = expect_real!(r);
        println!("funm(([[1]], exp)):\n{x}");
        assert_eq!(format!("{x}"), "[[ 2.718281828459045]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[1, 1]");

        let b = rt::asarray((vec![-1.0_f64], [1, 1].c(), &device));
        let rb = rt::linalg::funm((&b, f_ln));
        assert_eq!(arm_name!(rb), "Complex");
        let zb = expect_complex!(rb);
        println!("funm(([[-1]], ln)):\n{zb}");
        assert_eq!(format!("{zb}"), "[[ 0+3.141592653589793i]]");

        // funm does not reject a singular matrix: ln(0) is `-inf`, and its
        // imaginary part is zero, so the arm is Real (contrast with logm)
        let c = rt::asarray((vec![0.0_f64], [1, 1].c(), &device));
        let rc = rt::linalg::funm((&c, f_ln));
        let arm_c = arm_name!(rc);
        assert_eq!(arm_c, "Real");
        println!("ln([[0]]) arm: {arm_c}");
        let xc = expect_real!(rc);
        println!("funm(([[0]], ln)):\n{xc}");
        assert_eq!(format!("{xc}"), "[[ -inf]]");

        // zero-size: no driver call, Real follows a real input
        let z = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let rz = rt::linalg::funm((&z, f_exp));
        let arm_z = arm_name!(rz);
        assert_eq!(arm_z, "Real");
        println!("zero-size arm: {arm_z}");
        let xz = expect_real!(rz);
        println!("zero-size shape: {:?}", xz.shape());
        assert_eq!(format!("{:?}", xz.shape()), "[0, 0]");
        println!("zero-size value:\n{xz}");
        assert_eq!(format!("{xz}"), "[]");

        // non-empty batch of zero-size slices
        let zb2 = rt::full_f(([2usize, 0, 0], 0.0_f64, &device)).unwrap();
        let rzb = rt::linalg::funm((&zb2, f_exp));
        assert_eq!(arm_name!(rzb), "Real");
        let xzb = expect_real!(rzb);
        println!("zero-slice batch shape: {:?}", xzb.shape());
        assert_eq!(format!("{:?}", xzb.shape()), "[2, 0, 0]");
        println!("zero-slice batch value:\n{xzb}");
        assert_eq!(format!("{xzb}"), "[]");

        // empty batch of non-zero 2 x 2 slices
        let eb = rt::full_f(([0usize, 2, 2], 0.0_f64, &device)).unwrap();
        let reb = rt::linalg::funm((&eb, f_exp));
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
        let rzc = rt::linalg::funm((&zc, f_exp));
        let arm_cm = arm_name!(rzc);
        assert_eq!(arm_cm, "Complex");
        println!("complex zero-size arm: {arm_cm}");
        let xzc = expect_complex!(rzc);
        println!("complex zero-size shape: {:?}", xzc.shape());
        assert_eq!(format!("{:?}", xzc.shape()), "[0, 0]");
        println!("complex zero-size value:\n{xzc}");
        assert_eq!(format!("{xzc}"), "[]");
    }

    #[test]
    fn doc_funm_refusals_openblas() {
        let device = DeviceOpenBLAS::default();
        let f = |z: &Complex<f64>| z.exp();

        // not square: 2 x 3
        let nonsquare = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let err = rt::linalg::funm_f((&nonsquare, f)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "funm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );

        // fewer than two dimensions: 1-D tensor
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::funm_f((&vector, f)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        // a batch of non-square slices fails with the same layout error
        let batch = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let err = rt::linalg::funm_f((&batch, f)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "funm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
    }

    #[test]
    fn doc_funm_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let f = |z: &Complex<f64>| z.exp();
        // general real matrix: the Schur path runs
        let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let a_before = a.to_owned();

        // read-only input: unchanged, fresh output buffer
        let r = rt::linalg::funm((&a, f));
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("read-only arm: {arm}");
        let x = expect_real!(r);
        println!("read-only input unchanged: {}", rt::allclose(&a, &a_before, Some(0.0)));
        assert!(rt::allclose(&a, &a_before, Some(0.0)));
        println!("read-only output fresh: {}", x.storage().as_ptr() != a.storage().as_ptr());
        assert_ne!(x.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(&x, &rt::linalg::expm(&a), 1e-12);

        // in-order mutable view: same address, same contents, fresh output
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let rm = rt::linalg::funm((m.view_mut(), f));
        assert_eq!(arm_name!(rm), "Real");
        let xm = expect_real!(rm);
        println!("mutable input same address: {}", m.storage().as_ptr() == m_ptr);
        assert_eq!(m.storage().as_ptr(), m_ptr);
        println!("mutable input after the call:\n{m}");
        assert_eq!(format!("{m}"), "[[ 1 2]\n [ 3 4]]");
        println!("mutable input unchanged: {}", rt::allclose(&m, &a_before, Some(0.0)));
        assert!(rt::allclose(&m, &a_before, Some(0.0)));
        println!("mutable output fresh: {}", xm.storage().as_ptr() != m_ptr);
        assert_ne!(xm.storage().as_ptr(), m_ptr);
        assert_allclose!(&xm, &rt::linalg::expm(&a), 1e-12);

        // owned input: the output does not reuse the input allocation
        let owned = a.to_owned();
        let old_ptr = owned.storage().as_ptr();
        let ro = rt::linalg::funm((owned, f));
        assert_eq!(arm_name!(ro), "Real");
        let xo = expect_real!(ro);
        println!("owned output fresh: {}", xo.storage().as_ptr() != old_ptr);
        assert_ne!(xo.storage().as_ptr(), old_ptr);
        assert_allclose!(&xo, &rt::linalg::expm(&a), 1e-12);

        // column-major device in-order `.f()` mutable view: only read
        let mut dev_col = DeviceOpenBLAS::default();
        dev_col.set_default_order(ColMajor);
        let acol = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].f(), &dev_col));
        let acol_before = acol.to_owned();
        let mut mc = acol.to_owned();
        let mc_ptr = mc.storage().as_ptr();
        let rmc = rt::linalg::funm((mc.view_mut(), f));
        assert_eq!(arm_name!(rmc), "Real");
        let xmc = expect_real!(rmc);
        println!("col in-order mutable input after the call:\n{mc}");
        assert_eq!(format!("{mc}"), "[[ 1 2]\n [ 3 4]]");
        println!("col mutable same address: {}", mc.storage().as_ptr() == mc_ptr);
        assert_eq!(mc.storage().as_ptr(), mc_ptr);
        println!("col mutable unchanged: {}", rt::allclose(&mc, &acol_before, Some(0.0)));
        assert!(rt::allclose(&mc, &acol_before, Some(0.0)));
        println!("col mutable output fresh: {}", xmc.storage().as_ptr() != mc_ptr);
        assert_ne!(xmc.storage().as_ptr(), mc_ptr);
        assert_allclose!(&xmc, &rt::linalg::expm(&acol), 1e-12);

        // error path: a non-square mutable view is rejected before any write
        let mut nsm = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let nsm_before = nsm.to_owned();
        let nsm_ptr = nsm.storage().as_ptr();
        let err = rt::linalg::funm_f((nsm.view_mut(), f)).map(|_| ()).unwrap_err();
        let kind = match &err.inner {
            RSTSRError::InvalidLayout(_) => "InvalidLayout",
            _ => "other",
        };
        println!("non-square error kind: {kind}");
        assert_eq!(kind, "InvalidLayout");
        println!("non-square mutable input unchanged after the error: {}", rt::allclose(&nsm, &nsm_before, Some(0.0)));
        assert!(rt::allclose(&nsm, &nsm_before, Some(0.0)));
        println!("non-square mutable same address: {}", nsm.storage().as_ptr() == nsm_ptr);
        assert_eq!(nsm.storage().as_ptr(), nsm_ptr);
    }

    #[test]
    fn doc_funm_docstring_lines_openblas() {
        // the exact lines displayed in `src/docs/funm.md`
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;
        let f_exp = |z: &Complex<f64>| z.exp();
        let f_ln = |z: &Complex<f64>| z.ln();
        let f_cis = |z: &Complex<f64>| Complex::new(z.re.cos(), z.re.sin());

        // exp on a real diagonal input: equals `expm`
        let a = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let r = rt::linalg::funm((&a, f_exp));
        let arm = arm_name!(r);
        let x = expect_real!(r);
        let l1 = format!("funm(([[1, 0], [0, 2]], exp)):\n{x}");
        println!("{l1}");
        assert_eq!(l1, "funm(([[1, 0], [0, 2]], exp)):\n[[ 2.718281828459045 0]\n [ 0 7.38905609893065]]");
        let l2 = format!("arm: {arm}");
        println!("{l2}");
        assert_eq!(l2, "arm: Real");
        let l3 = format!("layout:\n{:?}", x.layout());
        println!("{l3}");
        assert_eq!(l3, "layout:\n2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0");

        // exp on a real triangular input, with the `expm` comparison
        let b = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0], [2, 2].c(), &device));
        let rb = rt::linalg::funm((&b, f_exp));
        let xb = expect_real!(rb);
        let l4 = format!("funm(([[1, 2], [0, 3]], exp)):\n{xb}");
        println!("{l4}");
        assert_eq!(
            l4,
            "funm(([[1, 2], [0, 3]], exp)):\n[[ 2.718281828459045 17.367255094728623]\n [ 0 20.085536923187668]]"
        );
        let eb = rt::linalg::expm(&b);
        let l5 = format!("expm([[1, 2], [0, 3]]):\n{eb}");
        println!("{l5}");
        assert_eq!(l5, "expm([[1, 2], [0, 3]]):\n[[ 2.7182818284590455 17.367255094728648]\n [ 0 20.08553692318771]]");
        let l6 = format!("funm vs expm allclose (tol 1e-12): {}", rt::allclose(&xb, &eb, Some(1e-12)));
        println!("{l6}");
        assert_eq!(l6, "funm vs expm allclose (tol 1e-12): true");

        // exp on a general real input, with the `expm` comparison
        let c = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rc = rt::linalg::funm((&c, f_exp));
        let xc = expect_real!(rc);
        let l7 = format!("funm(([[1, 2], [3, 4]], exp)):\n{xc}");
        println!("{l7}");
        assert_eq!(
            l7,
            "funm(([[1, 2], [3, 4]], exp)):\n[[ 51.96895619870501 74.73656456700321]\n [ 112.10484685050483 164.07380304920983]]"
        );
        let ec = rt::linalg::expm(&c);
        let l8 = format!("expm([[1, 2], [3, 4]]):\n{ec}");
        println!("{l8}");
        assert_eq!(
            l8,
            "expm([[1, 2], [3, 4]]):\n[[ 51.96895619870506 74.73656456700327]\n [ 112.10484685050493 164.07380304920994]]"
        );
        let l9 = format!("funm vs expm allclose (tol 1e-12): {}", rt::allclose(&xc, &ec, Some(1e-12)));
        println!("{l9}");
        assert_eq!(l9, "funm vs expm allclose (tol 1e-12): true");

        // exact z^2 on a triangular input
        let f_sq = |z: &Complex<f64>| *z * *z;
        let rsq = rt::linalg::funm((&b, f_sq));
        let arm_sq = arm_name!(rsq);
        let xsq = expect_real!(rsq);
        let l10 = format!("funm(([[1, 2], [0, 3]], z^2)):\n{xsq}");
        println!("{l10}");
        assert_eq!(l10, "funm(([[1, 2], [0, 3]], z^2)):\n[[ 1 8]\n [ 0 9]]");
        let l11 = format!("arm: {arm_sq}");
        println!("{l11}");
        assert_eq!(l11, "arm: Real");

        // the defective matrix: silent inaccuracy, not an error
        let def = rt::asarray((vec![1.0_f64, 1.0, 0.0, 1.0], [2, 2].c(), &device));
        let rdef = rt::linalg::funm((&def, f_exp));
        let arm_def = arm_name!(rdef);
        let xdef = expect_real!(rdef);
        let l12 = format!("funm(([[1, 1], [0, 1]], exp)):\n{xdef}");
        println!("{l12}");
        assert_eq!(l12, "funm(([[1, 1], [0, 1]], exp)):\n[[ 2.718281828459045 0]\n [ 0 2.718281828459045]]");
        let l13 = format!("arm: {arm_def}");
        println!("{l13}");
        assert_eq!(l13, "arm: Real");
        let e = std::f64::consts::E;
        let wrong = rt::asarray((vec![e, 0.0, 0.0, e], [2, 2].c(), &device));
        let l14 = format!("matches [[e, 0], [0, e]]: {}", rt::allclose(&xdef, &wrong, Some(1e-14)));
        println!("{l14}");
        assert_eq!(l14, "matches [[e, 0], [0, e]]: true");
        let l15 = format!("funm(a) % funm(a):\n{}", &xdef % &xdef);
        println!("{l15}");
        assert_eq!(l15, "funm(a) % funm(a):\n[[ 7.3890560989306495 0]\n [ 0 7.3890560989306495]]");
        let ep = rt::linalg::expm(&def);
        let l16 = format!("expm([[1, 1], [0, 1]]):\n{ep}");
        println!("{l16}");
        assert_eq!(l16, "expm([[1, 1], [0, 1]]):\n[[ 2.7182818284590455 2.718281828459045]\n [ 0 2.7182818284590455]]");
        let l17 = format!("funm vs expm allclose (tol 1e-6): {}", rt::allclose(&xdef, &ep, Some(1e-6)));
        println!("{l17}");
        assert_eq!(l17, "funm vs expm allclose (tol 1e-6): false");

        // genuinely complex on a real input
        let neg = rt::asarray((vec![-1.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let rneg = rt::linalg::funm((&neg, f_ln));
        let arm_neg = arm_name!(rneg);
        let zneg = expect_complex!(rneg);
        let l18 = format!("funm(([[-1, 0], [0, 4]], ln)):\n{zneg}");
        println!("{l18}");
        assert_eq!(
            l18,
            "funm(([[-1, 0], [0, 4]], ln)):\n[[ 0+3.141592653589793i 0+0i]\n [ 0+0i 1.3862943611198906+0i]]"
        );
        let l19 = format!("arm: {arm_neg}");
        println!("{l19}");
        assert_eq!(l19, "arm: Complex");

        let cis = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let rcis = rt::linalg::funm((&cis, f_cis));
        let zcis = expect_complex!(rcis);
        let l20 = format!("funm(([[1, 0], [0, 2]], cis)):\n{zcis}");
        println!("{l20}");
        assert_eq!(
            l20,
            "funm(([[1, 0], [0, 2]], cis)):\n[[ 0.5403023058681398+0.8414709848078965i 0+0i]\n [ 0+0i -0.4161468365471424+0.9092974268256817i]]"
        );
        let zero = rt::asarray((vec![0.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let rzero = rt::linalg::funm((&zero, f_cis));
        let arm_zero = arm_name!(rzero);
        let xzero = expect_real!(rzero);
        let l21 = format!("funm(([[0, 0], [0, 0]], cis)):\n{xzero}");
        println!("{l21}");
        assert_eq!(l21, "funm(([[0, 0], [0, 0]], cis)):\n[[ 1 0]\n [ 0 1]]");
        let l22 = format!("arm: {arm_zero}");
        println!("{l22}");
        assert_eq!(l22, "arm: Real");

        // complex input
        let cplx = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
        let rcplx = rt::linalg::funm((&cplx, f_exp));
        let arm_cplx = arm_name!(rcplx);
        let zcplx = expect_complex!(rcplx);
        let l23 = format!("funm((complex [[1+1i, 2], [0, 3-1i]], exp)):\n{zcplx}");
        println!("{l23}");
        assert_eq!(
            l23,
            "funm((complex [[1+1i, 2], [0, 3-1i]], exp)):\n[[ 1.4686939399158851+2.2873552871788423i 14.286159898305506-4.902591924023433i]\n [ 0+0i 10.852261914197959-16.901396535150095i]]"
        );
        let l24 = format!("arm: {arm_cplx}");
        println!("{l24}");
        assert_eq!(l24, "arm: Complex");
        let ecp = rt::linalg::expm(&cplx);
        let l25 = format!("expm(complex a):\n{ecp}");
        println!("{l25}");
        assert_eq!(
            l25,
            "expm(complex a):\n[[ 1.4686939399158851+2.2873552871788423i 14.286159898305504-4.902591924023432i]\n [ 0+0i 10.852261914197959-16.901396535150095i]]"
        );
        let l26 = format!("funm vs expm allclose (tol 1e-12): {}", rt::allclose(&zcplx, &ecp, Some(1e-12)));
        println!("{l26}");
        assert_eq!(l26, "funm vs expm allclose (tol 1e-12): true");

        // mixed stack: one complex slice makes the whole stack Complex
        let stack = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0, -1.0, 0.0, 0.0, 4.0], [2, 2, 2].c(), &device));
        let rstack = rt::linalg::funm((&stack, f_ln));
        let arm_stack = arm_name!(rstack);
        let zstack = expect_complex!(rstack);
        let l27 = format!("stack arm: {arm_stack}");
        println!("{l27}");
        assert_eq!(l27, "stack arm: Complex");
        let l28 = format!("funm((stack, ln)):\n{zstack}");
        println!("{l28}");
        assert_eq!(
            l28,
            "funm((stack, ln)):\n[[[ 0+0i 1.0986122886681098+0i]\n  [ 0+0i 1.0986122886681098+0i]]\n\n [[ 0+3.141592653589793i 0+0i]\n  [ 0+0i 1.3862943611198906+0i]]]"
        );
        let l29 = format!("slice 0:\n{}", zstack.i((0, .., ..)));
        println!("{l29}");
        assert_eq!(l29, "slice 0:\n[[ 0+0i 1.0986122886681098+0i]\n [ 0+0i 1.0986122886681098+0i]]");
        let l30 = format!("slice 1:\n{}", zstack.i((1, .., ..)));
        println!("{l30}");
        assert_eq!(l30, "slice 1:\n[[ 0+3.141592653589793i 0+0i]\n [ 0+0i 1.3862943611198906+0i]]");

        // real stack with exp stays Real
        let rstack2 = rt::linalg::funm((
            &rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0, 1.0, 0.0, 0.0, 2.0], [2, 2, 2].c(), &device)),
            f_exp,
        ));
        let arm_s2 = arm_name!(rstack2);
        let xstack2 = expect_real!(rstack2);
        let l31 = format!("funm((stack, exp)):\n{xstack2}");
        println!("{l31}");
        assert_eq!(
            l31,
            "funm((stack, exp)):\n[[[ 2.718281828459045 17.367255094728623]\n  [ 0 20.085536923187668]]\n\n [[ 2.718281828459045 0]\n  [ 0 7.38905609893065]]]"
        );
        let l32 = format!("arm: {arm_s2}");
        println!("{l32}");
        assert_eq!(l32, "arm: Real");

        // 1 x 1 and empty shapes
        let one = rt::asarray((vec![1.0_f64], [1, 1].c(), &device));
        let rone = rt::linalg::funm((&one, f_exp));
        let xone = expect_real!(rone);
        let l33 = format!("funm(([[1]], exp)):\n{xone}");
        println!("{l33}");
        assert_eq!(l33, "funm(([[1]], exp)):\n[[ 2.718281828459045]]");
        let one_n = rt::asarray((vec![-1.0_f64], [1, 1].c(), &device));
        let rone_n = rt::linalg::funm((&one_n, f_ln));
        let zone_n = expect_complex!(rone_n);
        let l34 = format!("funm(([[-1]], ln)):\n{zone_n}");
        println!("{l34}");
        assert_eq!(l34, "funm(([[-1]], ln)):\n[[ 0+3.141592653589793i]]");
        let one_z = rt::asarray((vec![0.0_f64], [1, 1].c(), &device));
        let rone_z = rt::linalg::funm((&one_z, f_ln));
        let arm_one_z = arm_name!(rone_z);
        let xone_z = expect_real!(rone_z);
        let l35 = format!("funm(([[0]], ln)):\n{xone_z}");
        println!("{l35}");
        assert_eq!(l35, "funm(([[0]], ln)):\n[[ -inf]]");
        let l36 = format!("ln([[0]]) arm: {arm_one_z}");
        println!("{l36}");
        assert_eq!(l36, "ln([[0]]) arm: Real");
        let empty = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let rempty = rt::linalg::funm((&empty, f_exp));
        let xempty = expect_real!(rempty);
        let l37 = format!("funm([[]], exp): shape {:?}, value:\n{xempty}", xempty.shape());
        println!("{l37}");
        assert_eq!(l37, "funm([[]], exp): shape [0, 0], value:\n[]");

        // ownership: the input is only read
        let own = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let before = own.to_owned();
        let mut m = own.to_owned();
        let m_ptr = m.storage().as_ptr();
        let rm = rt::linalg::funm((m.view_mut(), f_exp));
        assert_eq!(arm_name!(rm), "Real");
        let _ = expect_real!(rm);
        let l38 = format!("in-order mutable input after the call:\n{m}");
        println!("{l38}");
        assert_eq!(l38, "in-order mutable input after the call:\n[[ 1 2]\n [ 3 4]]");
        let l39 = format!("mutable input unchanged: {}", rt::allclose(&m, &before, Some(0.0)));
        println!("{l39}");
        assert_eq!(l39, "mutable input unchanged: true");
        println!("mutable input same address: {}", m.storage().as_ptr() == m_ptr);
        assert_eq!(m.storage().as_ptr(), m_ptr);

        // refusals
        let nonsquare = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let err = rt::linalg::funm_f((&nonsquare, f_exp)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "funm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::funm_f((&vector, f_exp)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");
    }

    #[test]
    fn doc_funm_stack_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let row_data = vec![1.0_f64, 2.0, 0.0, 3.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0];
        let col_data = vec![1.0_f64, 0.0, 2.0, 3.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0];
        let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let f = |z: &Complex<f64>| z.exp();
        let row = expect_real!(rt::linalg::funm((&a_row, f)));
        let col = expect_real!(rt::linalg::funm((&a_col, f)));
        let l1 = format!("row-major shape: {:?}", row.shape());
        println!("{l1}");
        assert_eq!(l1, "row-major shape: [3, 2, 2]");
        let l2 = format!("column-major shape: {:?}", col.shape());
        println!("{l2}");
        assert_eq!(l2, "column-major shape: [2, 2, 3]");
        let l3 = format!("row-major slice 0:\n{}", row.i((0, .., ..)));
        println!("{l3}");
        assert_eq!(l3, "row-major slice 0:\n[[ 2.718281828459045 17.367255094728623]\n [ 0 20.085536923187668]]");
        let l4 = format!("column-major slice 0:\n{}", col.i((.., .., 0)));
        println!("{l4}");
        assert_eq!(l4, "column-major slice 0:\n[[ 2.718281828459045 17.367255094728623]\n [ 0 20.085536923187668]]");
        for k in 0..3 {
            let xr = row.i((k, .., ..)).to_owned();
            let ar = a_row.i((k, .., ..)).to_owned();
            assert_allclose!(&xr, &rt::linalg::expm(&ar), 1e-12);
            let xc = col.i((.., .., k)).to_owned();
            let ac = a_col.i((.., .., k)).to_owned();
            assert_allclose!(&xc, &rt::linalg::expm(&ac), 1e-12);
        }
    }
}
