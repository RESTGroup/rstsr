//! `doc_draft` twins for the [`sqrtm`](rstsr_linalg_traits::traits_def::sqrtm)
//! anchor docstring (`src/docs/sqrtm.md`) and for the [`MatrixFunctionResult`]
//! docstring in `src/traits_def.rs` (region `matfun`).
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. `sqrtm` is a CPU-BLAS-device
//! family (`DeviceOpenBLAS` here; there is no `DeviceFaer` entry), and the arm
//! is decided per slice from the spectrum: a real input keeps `Real` unless it
//! has a negative real eigenvalue, and a complex input always gives `Complex`.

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

mod doc_sqrtm {
    use super::*;

    #[test]
    fn doc_sqrtm_real_positive_openblas() {
        let device = DeviceOpenBLAS::default();

        // upper triangular with positive eigenvalues 4 and 9: already in Schur form
        let a = rt::asarray((vec![4.0_f64, 1.0, 0.0, 9.0], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("arm: {arm}");
        let x = expect_real!(r);
        println!("sqrtm(a):\n{x}");
        assert_eq!(format!("{x}"), "[[ 2 0.2]\n [ 0 3]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2, 2]");
        println!("layout: {:?}", x.layout());
        assert_eq!(
            format!("{:?}", x.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0"
        );

        // `sqrtm(a) % sqrtm(a) == a`, exactly here
        let sq = &x % &x;
        println!("sqrtm(a) % sqrtm(a):\n{sq}");
        assert_eq!(format!("{sq}"), "[[ 4 1]\n [ 0 9]]");
        assert_allclose!(&sq, &a, 0.0);

        // diagonal positive input
        let ad = rt::asarray((vec![4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rd = rt::linalg::sqrtm(&ad);
        assert_eq!(arm_name!(rd), "Real");
        let xd = expect_real!(rd);
        println!("sqrtm([[4, 0], [0, 9]]):\n{xd}");
        assert_eq!(format!("{xd}"), "[[ 2 0]\n [ 0 3]]");
        assert_allclose!(&(&xd % &xd), &ad, 0.0);
    }

    #[test]
    fn doc_sqrtm_general_positive_openblas() {
        let device = DeviceOpenBLAS::default();
        // general (non-triangular) matrix with positive eigenvalues 3 and 1:
        // the Schur path runs, and the values carry last-bit rounding
        let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        assert_eq!(arm_name!(r), "Real");
        let x = expect_real!(r);

        println!("sqrtm([[2, 1], [1, 2]]):\n{x}");
        assert_eq!(
            format!("{x}"),
            "[[ 1.3660254037844384 0.3660254037844386]\n [ 0.3660254037844386 1.3660254037844384]]"
        );
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2, 2]");
        assert_allclose!(&(&x % &x), &a, 1e-12);
        println!("sqrtm(a) % sqrtm(a) allclose a: {}", rt::allclose(&(&x % &x), &a, Some(1e-12)));
        assert!(rt::allclose(&(&x % &x), &a, Some(1e-12)));
    }

    #[test]
    fn doc_sqrtm_2x2_block_openblas() {
        let device = DeviceOpenBLAS::default();
        // a real 2x2 block is handled by the real recursive kernel: the arm
        // rule for `sqrtm` is "no negative real eigenvalue", not "no 2x2 block"
        let rot = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&rot);
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("rotation arm: {arm}");
        let x = expect_real!(r);
        println!("sqrtm([[0, -1], [1, 0]]):\n{x}");
        assert_eq!(
            format!("{x}"),
            "[[ 0.7071067811865476 -0.7071067811865475]\n [ 0.7071067811865475 0.7071067811865476]]"
        );
        assert_allclose!(&(&x % &x), &rot, 1e-12);
        let line = format!(
            "sqrtm(rotation) % sqrtm(rotation) allclose rotation: {}",
            rt::allclose(&(&x % &x), &rot, Some(1e-12))
        );
        println!("{line}");
        assert_eq!(line, "sqrtm(rotation) % sqrtm(rotation) allclose rotation: true");

        // scaled rotation: exact integer entries
        let rot2 = rt::asarray((vec![0.0_f64, -2.0, 2.0, 0.0], [2, 2].c(), &device));
        let r2 = rt::linalg::sqrtm(&rot2);
        assert_eq!(arm_name!(r2), "Real");
        let x2 = expect_real!(r2);
        println!("sqrtm([[0, -2], [2, 0]]):\n{x2}");
        assert_eq!(format!("{x2}"), "[[ 1 -1]\n [ 1 1]]");
        let sq = &x2 % &x2;
        println!("x % x:\n{sq}");
        assert_eq!(format!("{sq}"), "[[ 0 -2]\n [ 2 0]]");
        assert_allclose!(&sq, &rot2, 0.0);
    }

    #[test]
    fn doc_sqrtm_complex_branch_openblas() {
        let device = DeviceOpenBLAS::default();

        // negative real eigenvalue -4: the principal root is `2i`
        let a = rt::asarray((vec![-4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("arm: {arm}");
        let z = expect_complex!(r);
        println!("sqrtm([[-4, 0], [0, 9]]):\n{z}");
        assert_eq!(format!("{z}"), "[[ 0+2i 0+0i]\n [ 0+0i 3+0i]]");
        println!("shape: {:?}", z.shape());
        assert_eq!(format!("{:?}", z.shape()), "[2, 2]");
        assert_allclose!(&(&z % &z), &a, 1e-12);
        println!("sqrtm(a) % sqrtm(a) allclose a: {}", rt::allclose(&(&z % &z), &a, Some(1e-12)));
        assert!(rt::allclose(&(&z % &z), &a, Some(1e-12)));

        // general matrix with a negative real eigenvalue (-0.372...): complex branch
        let b = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rb = rt::linalg::sqrtm(&b);
        assert_eq!(arm_name!(rb), "Complex");
        let zb = expect_complex!(rb);
        println!("sqrtm([[1, 2], [3, 4]]):\n{zb}");
        assert_eq!(
            format!("{zb}"),
            "[[ 0.5536885671459113+0.4643941628390708i 0.8069607270132165-0.21242647876640208i]\n [ 1.2104410905198248-0.31863971814960307i 1.7641296576657364+0.1457544446894677i]]"
        );
        assert_allclose!(&(&zb % &zb), &b, 1e-12);
    }

    #[test]
    fn doc_sqrtm_complex_input_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        // complex input: the complex branch runs in the input dtype and the
        // enum's `Real` arm is unreachable
        let a = rt::asarray((vec![ci(1.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(3.0, 0.0)], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("arm: {arm}");
        let z = expect_complex!(r);
        println!("sqrtm([[1+1i, 0], [0, 3]]):\n{z}");
        assert_eq!(format!("{z}"), "[[ 1.0986841134678098+0.45508986056222733i 0+0i]\n [ 0+0i 1.7320508075688772+0i]]");
        let sq = &z % &z;
        println!("sqrtm(a) % sqrtm(a):\n{sq}");
        assert_eq!(format!("{sq}"), "[[ 0.9999999999999997+0.9999999999999999i 0+0i]\n [ 0+0i 2.9999999999999996+0i]]");
        assert_allclose!(&sq, &a, 1e-12);

        // general complex triangular input
        let b = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
        let rb = rt::linalg::sqrtm(&b);
        assert_eq!(arm_name!(rb), "Complex");
        let zb = expect_complex!(rb);
        println!("sqrtm([[1+1i, 2], [0, 3-1i]]):\n{zb}");
        assert_eq!(
            format!("{zb}"),
            "[[ 1.0986841134678098+0.45508986056222733i 0.6982859167559932-0.04165272839937524i]\n [ 0+0i 1.755317301824428-0.284848784593141i]]"
        );
        assert_allclose!(&(&zb % &zb), &b, 1e-12);
    }

    #[test]
    fn doc_sqrtm_stack_complex_openblas() {
        let device = DeviceOpenBLAS::default();

        // a stack where only the second slice needs the complex branch: the
        // whole stack becomes `Complex`, and the first slice carries `im = 0`
        let a = rt::asarray((vec![4.0_f64, 1.0, 0.0, 9.0, -4.0, 0.0, 0.0, 9.0], [2, 2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("arm: {arm}");
        let z = expect_complex!(r);
        println!("shape: {:?}", z.shape());
        assert_eq!(format!("{:?}", z.shape()), "[2, 2, 2]");
        println!("layout: {:?}", z.layout());
        assert_eq!(
            format!("{:?}", z.layout()),
            "3-Dim (dyn), contiguous: Cc\nshape: [2, 2, 2], stride: [4, 2, 1], offset: 0"
        );
        println!("sqrtm(stack):\n{z}");
        assert_eq!(format!("{z}"), "[[[ 2+0i 0.2+0i]\n  [ 0+0i 3+0i]]\n\n [[ 0+2i 0+0i]\n  [ 0+0i 3+0i]]]");
        println!("slice 0:\n{}", z.i((0, .., ..)));
        assert_eq!(format!("{}", z.i((0, .., ..))), "[[ 2+0i 0.2+0i]\n [ 0+0i 3+0i]]");
        println!("slice 1:\n{}", z.i((1, .., ..)));
        assert_eq!(format!("{}", z.i((1, .., ..))), "[[ 0+2i 0+0i]\n [ 0+0i 3+0i]]");

        // general matrices, first slice real (Schur path) and second slice complex
        let b = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0], [2, 2, 2].c(), &device));
        let rb = rt::linalg::sqrtm(&b);
        assert_eq!(arm_name!(rb), "Complex");
        let zb = expect_complex!(rb);
        println!("sqrtm(general stack):\n{zb}");
        assert_eq!(
            format!("{zb}"),
            "[[[ 1.3660254037844384+0i 0.3660254037844386+0i]\n  [ 0.3660254037844386+0i 1.3660254037844384+0i]]\n\n [[ 0.5536885671459113+0.4643941628390708i 0.8069607270132165-0.21242647876640208i]\n  [ 1.2104410905198248-0.31863971814960307i 1.7641296576657364+0.1457544446894677i]]]"
        );
        println!("general slice 0:\n{}", zb.i((0, .., ..)));
        assert_eq!(
            format!("{}", zb.i((0, .., ..))),
            "[[ 1.3660254037844384+0i 0.3660254037844386+0i]\n [ 0.3660254037844386+0i 1.3660254037844384+0i]]"
        );
    }

    #[test]
    fn doc_sqrtm_conversions_openblas() {
        let device = DeviceOpenBLAS::default();

        // `into_complex` on the `Real` arm: fresh complex buffer, same shape/layout
        let a = rt::asarray((vec![4.0_f64, 1.0, 0.0, 9.0], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        assert_eq!(arm_name!(r), "Real");
        let real_layout = match &r {
            MatrixFunctionResult::Real(x) => format!("{:?}", x.layout()),
            MatrixFunctionResult::Complex(z) => format!("{:?}", z.layout()),
            _ => panic!("unexpected arm"),
        };
        println!("real layout: {real_layout}");
        assert_eq!(real_layout, "2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0");
        let real_ptr = match &r {
            MatrixFunctionResult::Real(x) => x.storage().as_ptr() as usize,
            MatrixFunctionResult::Complex(z) => z.storage().as_ptr() as usize,
            _ => panic!("unexpected arm"),
        };
        let z = r.into_complex();
        println!("into_complex():\n{z}");
        assert_eq!(format!("{z}"), "[[ 2+0i 0.2+0i]\n [ 0+0i 3+0i]]");
        println!("shape: {:?}", z.shape());
        assert_eq!(format!("{:?}", z.shape()), "[2, 2]");
        let complex_layout = format!("{:?}", z.layout());
        println!("complex layout: {complex_layout}");
        assert_eq!(complex_layout, real_layout);
        assert_ne!(z.storage().as_ptr() as usize, real_ptr);
        assert_eq!(z.raw()[0].im, 0.0);
        assert_eq!(z.raw()[1].im, 0.0);
        assert_eq!(z.raw()[2].im, 0.0);
        assert_eq!(z.raw()[3].im, 0.0);
        assert_eq!(z.raw()[1].re, 0.2);

        // column-major device: the `F` layout survives `into_complex`
        let mut dev_col = DeviceOpenBLAS::default();
        dev_col.set_default_order(ColMajor);
        let ac = rt::asarray((vec![4.0_f64, 0.0, 1.0, 9.0], [2, 2].f(), &dev_col));
        let rc = rt::linalg::sqrtm(&ac);
        assert_eq!(arm_name!(rc), "Real");
        let col_real_layout = match &rc {
            MatrixFunctionResult::Real(x) => format!("{:?}", x.layout()),
            MatrixFunctionResult::Complex(z) => format!("{:?}", z.layout()),
            _ => panic!("unexpected arm"),
        };
        println!("col real output:\n{}", match &rc {
            MatrixFunctionResult::Real(x) => format!("{x}"),
            MatrixFunctionResult::Complex(z) => format!("{z}"),
            _ => panic!("unexpected arm"),
        });
        assert_eq!(
            match &rc {
                MatrixFunctionResult::Real(x) => format!("{x}"),
                MatrixFunctionResult::Complex(z) => format!("{z}"),
                _ => panic!("unexpected arm"),
            },
            "[[ 2 0.2]\n [ 0 3]]"
        );
        println!("col real layout: {col_real_layout}");
        assert_eq!(col_real_layout, "2-Dim (dyn), contiguous: Ff\nshape: [2, 2], stride: [1, 2], offset: 0");
        let zc = rc.into_complex();
        let col_complex_layout = format!("{:?}", zc.layout());
        println!("col complex layout: {col_complex_layout}");
        assert_eq!(col_complex_layout, col_real_layout);
        println!("col into_complex():\n{zc}");
        assert_eq!(format!("{zc}"), "[[ 2+0i 0.2+0i]\n [ 0+0i 3+0i]]");

        // `into_real` on the `Real` arm passes through
        let rd = rt::linalg::sqrtm(&a);
        assert_eq!(arm_name!(rd), "Real");
        let rd_ptr = match &rd {
            MatrixFunctionResult::Real(x) => x.storage().as_ptr() as usize,
            MatrixFunctionResult::Complex(z) => z.storage().as_ptr() as usize,
            _ => panic!("unexpected arm"),
        };
        let real_ok = rd.into_real().unwrap();
        println!("into_real() on Real ptr same: {}", real_ok.storage().as_ptr() as usize == rd_ptr);
        assert_eq!(real_ok.storage().as_ptr() as usize, rd_ptr);
        println!("into_real() on Real:\n{real_ok}");
        assert_eq!(format!("{real_ok}"), "[[ 2 0.2]\n [ 0 3]]");

        // `into_real` on the `Complex` arm is an `InvalidValue` error
        let b = rt::asarray((vec![-4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rb = rt::linalg::sqrtm(&b);
        assert_eq!(arm_name!(rb), "Complex");
        let err = rb.into_real().map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"the matrix function is complex for this input; no real form exists\\\"\" = \"the matrix function is complex for this input; no real form exists\""
        );

        // `into_complex` on the `Complex` arm is a pass-through (same buffer)
        let rc2 = rt::linalg::sqrtm(&b);
        let z2 = expect_complex!(rc2);
        let z2_ptr = z2.storage().as_ptr();
        let z2c = MatrixFunctionResult::Complex(z2).into_complex();
        println!("Complex -> Complex ptr same: {}", z2c.storage().as_ptr() == z2_ptr);
        assert_eq!(z2c.storage().as_ptr(), z2_ptr);
        println!("Complex -> Complex:\n{z2c}");
        assert_eq!(format!("{z2c}"), "[[ 0+2i 0+0i]\n [ 0+0i 3+0i]]");
    }

    #[test]
    fn doc_sqrtm_non_exhaustive_openblas() {
        let device = DeviceOpenBLAS::default();

        // `MatrixFunctionResult` is `#[non_exhaustive]`: a match outside the
        // defining crate must carry a wildcard arm (without `_` this match fails
        // to compile with E0004, "non-exhaustive patterns: `_` not covered")
        let a = rt::asarray((vec![4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        let arm = match &r {
            MatrixFunctionResult::Real(_) => "Real",
            MatrixFunctionResult::Complex(_) => "Complex",
            _ => "unknown",
        };
        println!("wildcard match arm: {arm}");
        assert_eq!(arm, "Real");

        let b = rt::asarray((vec![-4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rb = rt::linalg::sqrtm(&b);
        let arm_b = match &rb {
            MatrixFunctionResult::Real(_) => "Real",
            MatrixFunctionResult::Complex(_) => "Complex",
            _ => "unknown",
        };
        println!("wildcard match arm: {arm_b}");
        assert_eq!(arm_b, "Complex");
    }

    #[test]
    fn doc_sqrtm_zero_size_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        // 1 x 1 slice
        let a = rt::asarray((vec![4.0_f64], [1, 1].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        assert_eq!(arm_name!(r), "Real");
        let x = expect_real!(r);
        println!("sqrtm([[4]]):\n{x}");
        assert_eq!(format!("{x}"), "[[ 2]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[1, 1]");

        // zero-size matrix: no driver call, Real follows a real input
        let z = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let rz = rt::linalg::sqrtm(&z);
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
        let rzb = rt::linalg::sqrtm(&zb);
        assert_eq!(arm_name!(rzb), "Real");
        let xzb = expect_real!(rzb);
        println!("zero-slice batch shape: {:?}", xzb.shape());
        assert_eq!(format!("{:?}", xzb.shape()), "[2, 0, 0]");
        println!("zero-slice batch value:\n{xzb}");
        assert_eq!(format!("{xzb}"), "[]");

        // empty batch of non-zero 2 x 2 slices
        let eb = rt::full_f(([0usize, 2, 2], 0.0_f64, &device)).unwrap();
        let reb = rt::linalg::sqrtm(&eb);
        let arm_b = arm_name!(reb);
        assert_eq!(arm_b, "Real");
        println!("empty-batch arm: {arm_b}");
        let xeb = expect_real!(reb);
        println!("empty-batch shape: {:?}", xeb.shape());
        assert_eq!(format!("{:?}", xeb.shape()), "[0, 2, 2]");
        println!("empty-batch value:\n{xeb}");
        assert_eq!(format!("{xeb}"), "[]");

        // complex zero-size input keeps the Complex arm
        let zc = rt::full_f(([0usize, 0], ci(0.0, 0.0), &device)).unwrap();
        let rzc = rt::linalg::sqrtm(&zc);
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
    fn doc_sqrtm_refusals_openblas() {
        let device = DeviceOpenBLAS::default();

        // not square: 2 x 3
        let nonsquare = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let err = rt::linalg::sqrtm_f(&nonsquare).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "sqrtm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );

        // fewer than two dimensions: 1-D tensor
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::sqrtm_f(&vector).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        // a batch of non-square slices fails with the same layout error
        let batch = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let err = rt::linalg::sqrtm_f(&batch).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "sqrtm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
    }

    #[test]
    fn doc_sqrtm_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        // general positive-spectrum matrix: the Schur path runs, so an
        // in-place consumer would be observable if one existed
        let a = rt::asarray((vec![2.0_f64, 1.0, 3.0, 2.0], [2, 2].c(), &device));
        let a_before = a.to_owned();

        // read-only input: unchanged, fresh output buffer
        let r = rt::linalg::sqrtm(&a);
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("read-only arm: {arm}");
        let x = expect_real!(r);
        println!("read-only input unchanged: {}", rt::allclose(&a, &a_before, Some(0.0)));
        assert!(rt::allclose(&a, &a_before, Some(0.0)));
        println!("read-only output fresh: {}", x.storage().as_ptr() != a.storage().as_ptr());
        assert_ne!(x.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(&(&x % &x), &a, 1e-12);

        // `a.view()`: the same read-only treatment
        let rv = rt::linalg::sqrtm(a.view());
        assert_eq!(arm_name!(rv), "Real");
        assert!(rt::allclose(&a, &a_before, Some(0.0)));
        let xv = expect_real!(rv);
        assert_ne!(xv.storage().as_ptr(), a.storage().as_ptr());

        // in-order mutable view: same address, same contents, fresh output
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let rm = rt::linalg::sqrtm(m.view_mut());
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
        assert_allclose!(&(&xm % &xm), &a, 1e-12);

        // owned input: the output does not reuse the input allocation
        let owned = a.to_owned();
        let old_ptr = owned.storage().as_ptr();
        let ro = rt::linalg::sqrtm(owned);
        assert_eq!(arm_name!(ro), "Real");
        let xo = expect_real!(ro);
        println!("owned output fresh: {}", xo.storage().as_ptr() != old_ptr);
        assert_ne!(xo.storage().as_ptr(), old_ptr);
        assert_allclose!(&(&xo % &xo), &a, 1e-12);

        // column-major device: an in-order `.f()` mutable view is still only read
        let mut dev_col = DeviceOpenBLAS::default();
        dev_col.set_default_order(ColMajor);
        let acol = rt::asarray((vec![2.0_f64, 3.0, 1.0, 2.0], [2, 2].f(), &dev_col));
        let acol_before = acol.to_owned();
        let mut mc = acol.to_owned();
        let mc_ptr = mc.storage().as_ptr();
        let rmc = rt::linalg::sqrtm(mc.view_mut());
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
        assert_allclose!(&(&xmc % &xmc), &acol, 1e-12);

        // off-order mutable view under a column-major device: copied as scratch
        let mut off = rt::asarray((vec![2.0_f64, 1.0, 3.0, 2.0], [2, 2].c(), &dev_col));
        let off_before = off.to_owned();
        let off_ptr = off.storage().as_ptr();
        let roff = rt::linalg::sqrtm(off.view_mut());
        assert_eq!(arm_name!(roff), "Real");
        let xoff = expect_real!(roff);
        println!("off-order mutable input unchanged: {}", rt::allclose(&off, &off_before, Some(0.0)));
        assert!(rt::allclose(&off, &off_before, Some(0.0)));
        println!("off-order mutable same address: {}", off.storage().as_ptr() == off_ptr);
        assert_eq!(off.storage().as_ptr(), off_ptr);
        println!("off-order output fresh: {}", xoff.storage().as_ptr() != off_ptr);
        assert_ne!(xoff.storage().as_ptr(), off_ptr);
        assert_allclose!(&(&xoff % &xoff), &off, 1e-12);

        // error path: a non-square mutable view is rejected before any write
        let mut nsm = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let nsm_before = nsm.to_owned();
        let nsm_ptr = nsm.storage().as_ptr();
        let err = rt::linalg::sqrtm_f(nsm.view_mut()).map(|_| ()).unwrap_err();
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
    fn doc_sqrtm_singular_openblas() {
        let device = DeviceOpenBLAS::default();

        // a singular positive semidefinite matrix keeps its root
        let psd = rt::asarray((vec![4.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&psd);
        assert_eq!(arm_name!(r), "Real");
        let x = expect_real!(r);
        println!("sqrtm([[4, 0], [0, 0]]):\n{x}");
        assert_eq!(format!("{x}"), "[[ 2 0]\n [ 0 0]]");
        assert_allclose!(&(&x % &x), &psd, 0.0);

        // nilpotent 2 x 2: the diagonal entry without a root becomes `inf`
        let nilp = rt::asarray((vec![0.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &device));
        let rn = rt::linalg::sqrtm(&nilp);
        let arm_n = arm_name!(rn);
        assert_eq!(arm_n, "Real");
        let xn = expect_real!(rn);
        println!("sqrtm([[0, 1], [0, 0]]):\n{xn}");
        assert_eq!(format!("{xn}"), "[[ 0 inf]\n [ 0 0]]");
        println!("nilpotent arm: {arm_n}");
    }

    #[test]
    fn doc_sqrtm_docstring_lines_openblas() {
        // the exact lines displayed in `src/docs/sqrtm.md`
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        let a = rt::asarray((vec![4.0_f64, 1.0, 0.0, 9.0], [2, 2].c(), &device));
        let r = rt::linalg::sqrtm(&a);
        let arm = arm_name!(r);
        let x = expect_real!(r);
        let l1 = format!("a:\n{a}");
        println!("{l1}");
        assert_eq!(l1, "a:\n[[ 4 1]\n [ 0 9]]");
        let l2 = format!("sqrtm(a):\n{x}");
        println!("{l2}");
        assert_eq!(l2, "sqrtm(a):\n[[ 2 0.2]\n [ 0 3]]");
        let l3 = format!("sqrtm(a) % sqrtm(a):\n{}", &x % &x);
        println!("{l3}");
        assert_eq!(l3, "sqrtm(a) % sqrtm(a):\n[[ 4 1]\n [ 0 9]]");
        let l4 = format!("layout:\n{:?}", x.layout());
        println!("{l4}");
        assert_eq!(l4, "layout:\n2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0");
        let l5 = format!("arm: {arm}");
        println!("{l5}");
        assert_eq!(l5, "arm: Real");

        // negative real eigenvalue -> Complex arm, clean diagonal root
        let b = rt::asarray((vec![-4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rb = rt::linalg::sqrtm(&b);
        let arm_b = arm_name!(rb);
        let zb = expect_complex!(rb);
        let l6 = format!("sqrtm([[-4, 0], [0, 9]]):\n{zb}");
        println!("{l6}");
        assert_eq!(l6, "sqrtm([[-4, 0], [0, 9]]):\n[[ 0+2i 0+0i]\n [ 0+0i 3+0i]]");
        let l7 = format!("arm: {arm_b}");
        println!("{l7}");
        assert_eq!(l7, "arm: Complex");

        // a real 2x2 block without a negative real eigenvalue stays Real
        let rot2 = rt::asarray((vec![0.0_f64, -2.0, 2.0, 0.0], [2, 2].c(), &device));
        let rrot = rt::linalg::sqrtm(&rot2);
        let arm_rot = arm_name!(rrot);
        let xrot = expect_real!(rrot);
        let l_rot = format!("sqrtm([[0, -2], [2, 0]]):\n{xrot}");
        println!("{l_rot}");
        assert_eq!(l_rot, "sqrtm([[0, -2], [2, 0]]):\n[[ 1 -1]\n [ 1 1]]");
        let l_rot_arm = format!("arm: {arm_rot}");
        println!("{l_rot_arm}");
        assert_eq!(l_rot_arm, "arm: Real");
        let l_rot_sq = format!("x % x:\n{}", &xrot % &xrot);
        println!("{l_rot_sq}");
        assert_eq!(l_rot_sq, "x % x:\n[[ 0 -2]\n [ 2 0]]");

        // a stack where one slice needs the complex branch becomes Complex as a whole
        let stack = rt::asarray((vec![4.0_f64, 1.0, 0.0, 9.0, -4.0, 0.0, 0.0, 9.0], [2, 2, 2].c(), &device));
        let rs = rt::linalg::sqrtm(&stack);
        let zs = expect_complex!(rs);
        let l8 = format!("sqrtm(stack):\n{zs}");
        println!("{l8}");
        assert_eq!(l8, "sqrtm(stack):\n[[[ 2+0i 0.2+0i]\n  [ 0+0i 3+0i]]\n\n [[ 0+2i 0+0i]\n  [ 0+0i 3+0i]]]");
        let l9 = format!("slice 0:\n{}", zs.i((0, .., ..)));
        println!("{l9}");
        assert_eq!(l9, "slice 0:\n[[ 2+0i 0.2+0i]\n [ 0+0i 3+0i]]");
        let l10 = format!("slice 1:\n{}", zs.i((1, .., ..)));
        println!("{l10}");
        assert_eq!(l10, "slice 1:\n[[ 0+2i 0+0i]\n [ 0+0i 3+0i]]");

        // into_complex on the Real arm
        let r2 = rt::linalg::sqrtm(&a);
        assert_eq!(arm_name!(r2), "Real");
        let zc = r2.into_complex();
        let l11 = format!("into_complex():\n{zc}");
        println!("{l11}");
        assert_eq!(l11, "into_complex():\n[[ 2+0i 0.2+0i]\n [ 0+0i 3+0i]]");
        let l12 = format!("into_complex() layout:\n{:?}", zc.layout());
        println!("{l12}");
        assert_eq!(
            l12,
            "into_complex() layout:\n2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0"
        );

        // complex input
        let ac = rt::asarray((vec![ci(1.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(3.0, 0.0)], [2, 2].c(), &device));
        let rc = rt::linalg::sqrtm(&ac);
        let zcc = expect_complex!(rc);
        let l13 = format!("sqrtm([[1+1i, 0], [0, 3]]):\n{zcc}");
        println!("{l13}");
        assert_eq!(l13, "sqrtm([[1+1i, 0], [0, 3]]):\n[[ 1.0986841134678098+0.45508986056222733i 0+0i]\n [ 0+0i 1.7320508075688772+0i]]");

        // singular inputs keep their value
        let psd = rt::asarray((vec![4.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let rpsd = rt::linalg::sqrtm(&psd);
        let xpsd = expect_real!(rpsd);
        let l14 = format!("sqrtm([[4, 0], [0, 0]]):\n{xpsd}");
        println!("{l14}");
        assert_eq!(l14, "sqrtm([[4, 0], [0, 0]]):\n[[ 2 0]\n [ 0 0]]");
        let nilp = rt::asarray((vec![0.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &device));
        let rnilp = rt::linalg::sqrtm(&nilp);
        let xnilp = expect_real!(rnilp);
        let l15 = format!("sqrtm([[0, 1], [0, 0]]):\n{xnilp}");
        println!("{l15}");
        assert_eq!(l15, "sqrtm([[0, 1], [0, 0]]):\n[[ 0 inf]\n [ 0 0]]");

        // 1 x 1 and empty shapes
        let one = rt::asarray((vec![4.0_f64], [1, 1].c(), &device));
        let rone = rt::linalg::sqrtm(&one);
        let xone = expect_real!(rone);
        let l16 = format!("sqrtm([[4]]):\n{xone}");
        println!("{l16}");
        assert_eq!(l16, "sqrtm([[4]]):\n[[ 2]]");
        let zero = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let rzero = rt::linalg::sqrtm(&zero);
        let xzero = expect_real!(rzero);
        let l17 = format!("sqrtm([[]]): shape {:?}, value:\n{xzero}", xzero.shape());
        println!("{l17}");
        assert_eq!(l17, "sqrtm([[]]): shape [0, 0], value:\n[]");

        // refusals: non-square and rank < 2
        let nonsquare = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let err = rt::linalg::sqrtm_f(&nonsquare).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "sqrtm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::sqrtm_f(&vector).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        // `into_real` on the Complex arm
        let rneg = rt::linalg::sqrtm(&b);
        let err = rneg.into_real().map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"the matrix function is complex for this input; no real form exists\\\"\" = \"the matrix function is complex for this input; no real form exists\""
        );
    }

    #[test]
    fn doc_sqrtm_stack_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let row_data = vec![4.0_f64, 1.0, 0.0, 9.0, 4.0, 0.0, 0.0, 9.0, 9.0, 0.0, 0.0, 4.0];
        let col_data = vec![4.0_f64, 0.0, 1.0, 9.0, 4.0, 0.0, 0.0, 9.0, 9.0, 0.0, 0.0, 4.0];
        let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let row = expect_real!(rt::linalg::sqrtm(&a_row));
        let col = expect_real!(rt::linalg::sqrtm(&a_col));
        let l1 = format!("row-major shape: {:?}", row.shape());
        println!("{l1}");
        assert_eq!(l1, "row-major shape: [3, 2, 2]");
        let l2 = format!("column-major shape: {:?}", col.shape());
        println!("{l2}");
        assert_eq!(l2, "column-major shape: [2, 2, 3]");
        let l3 = format!("row-major slice 0:\n{}", row.i((0, .., ..)));
        println!("{l3}");
        assert_eq!(l3, "row-major slice 0:\n[[ 2 0.2]\n [ 0 3]]");
        let l4 = format!("column-major slice 0:\n{}", col.i((.., .., 0)));
        println!("{l4}");
        assert_eq!(l4, "column-major slice 0:\n[[ 2 0.2]\n [ 0 3]]");
        for k in 0..3 {
            let xr = row.i((k, .., ..)).to_owned();
            let ar = a_row.i((k, .., ..)).to_owned();
            assert_allclose!(&xr % &xr, &ar, 1e-12);
            let xc = col.i((.., .., k)).to_owned();
            let ac = a_col.i((.., .., k)).to_owned();
            assert_allclose!(&xc % &xc, &ac, 1e-12);
        }
    }
}
