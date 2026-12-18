//! `doc_draft` twins for the
//! [`fractional_matrix_power`](rstsr_linalg_traits::traits_def::fractional_matrix_power)
//! anchor docstring (`src/docs/fractional_matrix_power.md`) and for the
//! [`MatrixFunctionResult`] docstring in `src/traits_def.rs` (region `matfun`).
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. `fractional_matrix_power` is a
//! CPU-BLAS-device family (`DeviceOpenBLAS` here; there is no `DeviceFaer`
//! entry). An integer-valued `p` dispatches to [`matrix_power`] and preserves
//! the input dtype; a fractional `p` runs the Schur-Pade remainder path, whose
//! real branch requires no 2x2 block and no negative real eigenvalue (the
//! complex branch has no `_maybe_real` projection back to real).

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

mod doc_fmp {
    use super::*;

    #[test]
    fn doc_fmp_integer_openblas() {
        let device = DeviceOpenBLAS::default();

        // p = 2.0 is an integer: it dispatches to `matrix_power` (same value)
        let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let r = rt::linalg::fractional_matrix_power((&a, 2.0_f64));
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("p = 2.0 arm: {arm}");
        let x = expect_real!(r);
        println!("fractional_matrix_power((a, 2.0)):\n{x}");
        assert_eq!(format!("{x}"), "[[ 7 10]\n [ 15 22]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2, 2]");
        println!("layout: {:?}", x.layout());
        assert_eq!(
            format!("{:?}", x.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0"
        );
        let mp = rt::linalg::matrix_power((&a, 2isize));
        println!("matrix_power((a, 2)):\n{mp}");
        assert_eq!(format!("{mp}"), "[[ 7 10]\n [ 15 22]]");
        assert_allclose!(&x, &mp, 0.0);

        // p = -1.0: invert, then raise to |p|
        let b = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
        let rb = rt::linalg::fractional_matrix_power((&b, -1.0_f64));
        assert_eq!(arm_name!(rb), "Real");
        let xb = expect_real!(rb);
        println!("fractional_matrix_power((b, -1.0)):\n{xb}");
        assert_eq!(format!("{xb}"), "[[ 0.5 -0.16666666666666666]\n [ 0 0.3333333333333333]]");
        let prod = &b % &xb;
        println!("b % b^-1:\n{prod}");
        assert_eq!(format!("{prod}"), "[[ 1 0]\n [ 0 1]]");
        let eye: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::eye((2, &device)).into_dim::<Ix2>();
        assert_allclose!(&prod, &eye, 1e-14);

        // p = 2.0 and p = 0.0 on a triangular input
        let rb2 = rt::linalg::fractional_matrix_power((&b, 2.0_f64));
        assert_eq!(arm_name!(rb2), "Real");
        let xb2 = expect_real!(rb2);
        println!("fractional_matrix_power((b, 2.0)):\n{xb2}");
        assert_eq!(format!("{xb2}"), "[[ 4 5]\n [ 0 9]]");
        let r0 = rt::linalg::fractional_matrix_power((&b, 0.0_f64));
        assert_eq!(arm_name!(r0), "Real");
        let x0 = expect_real!(r0);
        println!("fractional_matrix_power((b, 0.0)):\n{x0}");
        assert_eq!(format!("{x0}"), "[[ 1 0]\n [ 0 1]]");

        // diagonal negative integer power: the (0, 1) entry prints `-0`
        let d = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let rd = rt::linalg::fractional_matrix_power((&d, -1.0_f64));
        assert_eq!(arm_name!(rd), "Real");
        let xd = expect_real!(rd);
        println!("fractional_matrix_power((diag(2, 4), -1.0)):\n{xd}");
        assert_eq!(format!("{xd}"), "[[ 0.5 -0]\n [ 0 0.25]]");

        // integer p preserves the dtype (and so the Real arm) even when the
        // matrix has a negative real eigenvalue; the same matrix with p = 0.5
        // takes the complex branch (see `doc_fmp_complex_branch_openblas`)
        let neg = rt::asarray((vec![-4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rneg = rt::linalg::fractional_matrix_power((&neg, 2.0_f64));
        let arm_neg = arm_name!(rneg);
        assert_eq!(arm_neg, "Real");
        println!("p = 2.0 on [[-4, 0], [0, 9]] arm: {arm_neg}");
        let xneg = expect_real!(rneg);
        println!("fractional_matrix_power(([[-4, 0], [0, 9]], 2.0)):\n{xneg}");
        assert_eq!(format!("{xneg}"), "[[ 16 0]\n [ 0 81]]");
    }

    #[test]
    fn doc_fmp_fractional_openblas() {
        let device = DeviceOpenBLAS::default();

        // p = 0.5 on a triangular input: the Schur-Pade remainder path, so the
        // entries carry last-bit rounding (it is not the `sqrtm` algorithm)
        let a = rt::asarray((vec![4.0_f64, 1.0, 0.0, 9.0], [2, 2].c(), &device));
        let r = rt::linalg::fractional_matrix_power((&a, 0.5_f64));
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("p = 0.5 arm: {arm}");
        let x = expect_real!(r);
        println!("fractional_matrix_power((a, 0.5)):\n{x}");
        assert_eq!(format!("{x}"), "[[ 1.9999999999999964 0.20000000000000004]\n [ 0 3.000000000000005]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[2, 2]");
        println!("layout: {:?}", x.layout());
        assert_eq!(
            format!("{:?}", x.layout()),
            "2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0"
        );
        let sq = &x % &x;
        println!("x % x:\n{sq}");
        assert_eq!(format!("{sq}"), "[[ 3.999999999999986 1.0000000000000004]\n [ 0 9.00000000000003]]");
        let line = format!("x % x allclose a: {}", rt::allclose(&sq, &a, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "x % x allclose a: true");
        assert!(rt::allclose(&sq, &a, Some(1e-12)));

        // diagonal input: exact clean values
        let d = rt::asarray((vec![4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rd = rt::linalg::fractional_matrix_power((&d, 0.5_f64));
        assert_eq!(arm_name!(rd), "Real");
        let xd = expect_real!(rd);
        println!("fractional_matrix_power((diag(4, 9), 0.5)):\n{xd}");
        assert_eq!(format!("{xd}"), "[[ 2 0]\n [ 0 3]]");
        let sqd = &xd % &xd;
        println!("x % x:\n{sqd}");
        assert_eq!(format!("{sqd}"), "[[ 4 0]\n [ 0 9]]");
        assert_allclose!(&sqd, &d, 0.0);

        // general positive-spectrum input
        let g = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let rg = rt::linalg::fractional_matrix_power((&g, 0.5_f64));
        assert_eq!(arm_name!(rg), "Real");
        let xg = expect_real!(rg);
        println!("fractional_matrix_power(([[2, 1], [1, 2]], 0.5)):\n{xg}");
        assert_eq!(
            format!("{xg}"),
            "[[ 1.3660254037844384 0.3660254037844386]\n [ 0.3660254037844386 1.3660254037844384]]"
        );
        let line = format!("x % x allclose g: {}", rt::allclose(&(&xg % &xg), &g, Some(1e-12)));
        println!("{line}");
        assert_eq!(line, "x % x allclose g: true");
        assert_allclose!(&(&xg % &xg), &g, 1e-12);

        // negative fractional power on an invertible diagonal matrix
        let rn = rt::linalg::fractional_matrix_power((&d, -0.5_f64));
        assert_eq!(arm_name!(rn), "Real");
        let xn = expect_real!(rn);
        println!("fractional_matrix_power((diag(4, 9), -0.5)):\n{xn}");
        assert_eq!(format!("{xn}"), "[[ 0.5 0]\n [ 0 0.3333333333333333]]");

        // a singular matrix with p > 0: the remainder path is skipped and the
        // `funm` fallback `A^floor(p) * funm(A, x^(p - floor(p)))` runs
        let s = rt::asarray((vec![4.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let rs = rt::linalg::fractional_matrix_power((&s, 0.5_f64));
        assert_eq!(arm_name!(rs), "Real");
        let xs = expect_real!(rs);
        println!("fractional_matrix_power(([[4, 0], [0, 0]], 0.5)):\n{xs}");
        assert_eq!(format!("{xs}"), "[[ 2 0]\n [ 0 0]]");
        assert_allclose!(&(&xs % &xs), &s, 0.0);
    }

    #[test]
    fn doc_fmp_complex_branch_openblas() {
        let device = DeviceOpenBLAS::default();

        // negative real eigenvalue: the real branch is rejected, and the
        // complex branch keeps the Complex arm (no `_maybe_real` projection)
        let a = rt::asarray((vec![-4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let r = rt::linalg::fractional_matrix_power((&a, 0.5_f64));
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("negative-eigenvalue arm: {arm}");
        let z = expect_complex!(r);
        println!("fractional_matrix_power(([[-4, 0], [0, 9]], 0.5)):\n{z}");
        assert_eq!(format!("{z}"), "[[ 0.00000000000000012246467991473532+2i 0+0i]\n [ 0+0i 3+0i]]");
        assert_allclose!(&(&z % &z), &a, 1e-12);

        // general matrix with a negative real eigenvalue
        let b = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let rb = rt::linalg::fractional_matrix_power((&b, 0.5_f64));
        assert_eq!(arm_name!(rb), "Complex");
        let zb = expect_complex!(rb);
        println!("fractional_matrix_power(([[1, 2], [3, 4]], 0.5)):\n{zb}");
        assert_eq!(
            format!("{zb}"),
            "[[ 0.5536885671459122+0.4643941628390708i 0.8069607270132179-0.21242647876640192i]\n [ 1.2104410905198266-0.3186397181496031i 1.7641296576657388+0.14575444468946758i]]"
        );

        // rotation: the values are the real 45-degree rotation to rounding, but
        // the 2x2 block forces the complex branch and the arm stays Complex
        let rot = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
        let rrot = rt::linalg::fractional_matrix_power((&rot, 0.5_f64));
        let arm_rot = arm_name!(rrot);
        assert_eq!(arm_rot, "Complex");
        println!("rotation arm: {arm_rot}");
        let zrot = expect_complex!(rrot);
        println!("fractional_matrix_power((rotation, 0.5)):\n{zrot}");
        assert_eq!(
            format!("{zrot}"),
            "[[ 0.7071067811865474+0.000000000000000006734631938767465i -0.7071067811865472+0.00000000000000002299347170293092i]\n [ 0.7071067811865472-0.00000000000000002299347170293092i 0.7071067811865474+0.000000000000000006734631938767465i]]"
        );
        assert_allclose!(&(&zrot % &zrot), &rot, 1e-12);
    }

    #[test]
    fn doc_fmp_complex_input_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        // complex input, fractional path: Complex arm
        let a = rt::asarray((vec![ci(4.0, 0.0), ci(1.0, 0.0), ci(0.0, 0.0), ci(9.0, 0.0)], [2, 2].c(), &device));
        let r = rt::linalg::fractional_matrix_power((&a, 0.5_f64));
        let arm = arm_name!(r);
        assert_eq!(arm, "Complex");
        println!("complex fractional arm: {arm}");
        let z = expect_complex!(r);
        println!("fractional_matrix_power((complex [[4, 1], [0, 9]], 0.5)):\n{z}");
        assert_eq!(format!("{z}"), "[[ 1.9999999999999964+0i 0.20000000000000004+0i]\n [ 0+0i 3.000000000000005+0i]]");

        // complex input, integer path: the dtype is preserved and the arm is Complex
        let b = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
        let rb = rt::linalg::fractional_matrix_power((&b, 2.0_f64));
        assert_eq!(arm_name!(rb), "Complex");
        let zb = expect_complex!(rb);
        println!("fractional_matrix_power((complex [[1+1i, 2], [0, 3-1i]], 2.0)):\n{zb}");
        assert_eq!(format!("{zb}"), "[[ 0+2i 8+0i]\n [ 0+0i 8-6i]]");
        let mp = rt::linalg::matrix_power((&b, 2isize));
        println!("matrix_power((complex b, 2)):\n{mp}");
        assert_eq!(format!("{mp}"), "[[ 0+2i 8+0i]\n [ 0+0i 8-6i]]");
        assert_allclose!(&zb, &mp, 0.0);
    }

    #[test]
    fn doc_fmp_errors_openblas() {
        let device = DeviceOpenBLAS::default();

        // a negative fractional power of a singular matrix
        let s1 = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&s1, -0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\\\"\" = \"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\""
        );
        let s2 = rt::asarray((vec![1.0_f64, 2.0, 0.0, 0.0], [2, 2].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&s2, -0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\\\"\" = \"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\""
        );

        // a negative integer power of a singular matrix goes through the
        // `matrix_power` -> `inv` path and reports the LAPACK failure instead
        let err = rt::linalg::fractional_matrix_power_f((&s1, -2.0_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, "Lapack GETRF (info = 2)");

        // non-finite powers
        let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&a, f64::NAN)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the power is not finite\\\"\" = \"fractional_matrix_power: the power is not finite\""
        );
        let err = rt::linalg::fractional_matrix_power_f((&a, f64::INFINITY)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the power is not a finite integer\\\"\" = \"fractional_matrix_power: the power is not a finite integer\""
        );
        let err = rt::linalg::fractional_matrix_power_f((&a, f64::NEG_INFINITY)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the power is not a finite integer\\\"\" = \"fractional_matrix_power: the power is not a finite integer\""
        );
    }

    #[test]
    fn doc_fmp_zero_size_openblas() {
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        // 1 x 1 slice
        let a = rt::asarray((vec![4.0_f64], [1, 1].c(), &device));
        let r = rt::linalg::fractional_matrix_power((&a, 0.5_f64));
        assert_eq!(arm_name!(r), "Real");
        let x = expect_real!(r);
        println!("fractional_matrix_power(([[4]], 0.5)):\n{x}");
        assert_eq!(format!("{x}"), "[[ 2]]");
        println!("shape: {:?}", x.shape());
        assert_eq!(format!("{:?}", x.shape()), "[1, 1]");
        let r2 = rt::linalg::fractional_matrix_power((&a, 2.0_f64));
        assert_eq!(arm_name!(r2), "Real");
        let x2 = expect_real!(r2);
        println!("fractional_matrix_power(([[4]], 2.0)):\n{x2}");
        assert_eq!(format!("{x2}"), "[[ 16]]");

        // zero-size: no driver call, Real follows a real input
        let z = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let rz = rt::linalg::fractional_matrix_power((&z, 0.5_f64));
        let arm_z = arm_name!(rz);
        assert_eq!(arm_z, "Real");
        println!("zero-size arm: {arm_z}");
        let xz = expect_real!(rz);
        println!("zero-size shape: {:?}", xz.shape());
        assert_eq!(format!("{:?}", xz.shape()), "[0, 0]");
        println!("zero-size value:\n{xz}");
        assert_eq!(format!("{xz}"), "[]");
        let rz2 = rt::linalg::fractional_matrix_power((&z, 2.0_f64));
        assert_eq!(arm_name!(rz2), "Real");
        let xz2 = expect_real!(rz2);
        println!("zero-size p=2.0 shape: {:?}", xz2.shape());
        assert_eq!(format!("{:?}", xz2.shape()), "[0, 0]");
        println!("zero-size p=2.0 value:\n{xz2}");
        assert_eq!(format!("{xz2}"), "[]");

        // non-empty batch of zero-size slices
        let zb = rt::full_f(([2usize, 0, 0], 0.0_f64, &device)).unwrap();
        let rzb = rt::linalg::fractional_matrix_power((&zb, 0.5_f64));
        assert_eq!(arm_name!(rzb), "Real");
        let xzb = expect_real!(rzb);
        println!("zero-slice batch shape: {:?}", xzb.shape());
        assert_eq!(format!("{:?}", xzb.shape()), "[2, 0, 0]");
        println!("zero-slice batch value:\n{xzb}");
        assert_eq!(format!("{xzb}"), "[]");

        // empty batch of non-zero 2 x 2 slices
        let eb = rt::full_f(([0usize, 2, 2], 0.0_f64, &device)).unwrap();
        let reb = rt::linalg::fractional_matrix_power((&eb, 0.5_f64));
        let arm_b = arm_name!(reb);
        assert_eq!(arm_b, "Real");
        println!("empty-batch arm: {arm_b}");
        let xeb = expect_real!(reb);
        println!("empty-batch shape: {:?}", xeb.shape());
        assert_eq!(format!("{:?}", xeb.shape()), "[0, 2, 2]");
        println!("empty-batch value:\n{xeb}");
        assert_eq!(format!("{xeb}"), "[]");

        // complex zero-size input keeps the Complex arm (both p kinds)
        let zc = rt::full_f(([0usize, 0], ci(0.0, 0.0), &device)).unwrap();
        let rzc = rt::linalg::fractional_matrix_power((&zc, 0.5_f64));
        let arm_c = arm_name!(rzc);
        assert_eq!(arm_c, "Complex");
        println!("complex zero-size p=0.5 arm: {arm_c}");
        let xzc = expect_complex!(rzc);
        println!("complex zero-size shape: {:?}", xzc.shape());
        assert_eq!(format!("{:?}", xzc.shape()), "[0, 0]");
        println!("complex zero-size value:\n{xzc}");
        assert_eq!(format!("{xzc}"), "[]");
        let rzc2 = rt::linalg::fractional_matrix_power((&zc, 2.0_f64));
        let arm_c2 = arm_name!(rzc2);
        assert_eq!(arm_c2, "Complex");
        println!("complex zero-size p=2.0 arm: {arm_c2}");
        let xzc2 = expect_complex!(rzc2);
        println!("complex zero-size p=2.0 value:\n{xzc2}");
        assert_eq!(format!("{xzc2}"), "[]");
    }

    #[test]
    fn doc_fmp_refusals_openblas() {
        let device = DeviceOpenBLAS::default();

        // not square: the fractional path reports the matrix-function entry name
        let nonsquare = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&nonsquare, 0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );

        // an integer power dispatches to `matrix_power`, whose message differs
        let err = rt::linalg::fractional_matrix_power_f((&nonsquare, 2.0_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "matrix_power: the matrix must be square, got 2x3 : inner_shape[0] = 2 not equal to inner_shape[1] = 3"
        );

        // fewer than two dimensions: both paths share the layout message
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&vector, 0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");
        let err = rt::linalg::fractional_matrix_power_f((&vector, 2.0_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        // a batch of non-square slices fails with the same fractional message
        let batch = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&batch, 0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
    }

    #[test]
    fn doc_fmp_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![2.0_f64, 1.0, 3.0, 2.0], [2, 2].c(), &device));
        let a_before = a.to_owned();

        // fractional path: read-only input unchanged, fresh output
        let r = rt::linalg::fractional_matrix_power((&a, 0.5_f64));
        let arm = arm_name!(r);
        assert_eq!(arm, "Real");
        println!("fractional read-only arm: {arm}");
        let x = expect_real!(r);
        println!("fractional read-only input unchanged: {}", rt::allclose(&a, &a_before, Some(0.0)));
        assert!(rt::allclose(&a, &a_before, Some(0.0)));
        println!("fractional read-only output fresh: {}", x.storage().as_ptr() != a.storage().as_ptr());
        assert_ne!(x.storage().as_ptr(), a.storage().as_ptr());
        assert_allclose!(&(&x % &x), &a, 1e-12);

        // fractional path: in-order mutable view leaves the buffer untouched
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let rm = rt::linalg::fractional_matrix_power((m.view_mut(), 0.5_f64));
        assert_eq!(arm_name!(rm), "Real");
        let xm = expect_real!(rm);
        println!("fractional mutable same address: {}", m.storage().as_ptr() == m_ptr);
        assert_eq!(m.storage().as_ptr(), m_ptr);
        println!("fractional mutable input after the call:\n{m}");
        assert_eq!(format!("{m}"), "[[ 2 1]\n [ 3 2]]");
        println!("fractional mutable input unchanged: {}", rt::allclose(&m, &a_before, Some(0.0)));
        assert!(rt::allclose(&m, &a_before, Some(0.0)));
        println!("fractional mutable output fresh: {}", xm.storage().as_ptr() != m_ptr);
        assert_ne!(xm.storage().as_ptr(), m_ptr);
        assert_allclose!(&(&xm % &xm), &a, 1e-12);

        // fractional path: owned input, fresh output allocation
        let owned = a.to_owned();
        let old_ptr = owned.storage().as_ptr();
        let ro = rt::linalg::fractional_matrix_power((owned, 0.5_f64));
        assert_eq!(arm_name!(ro), "Real");
        let xo = expect_real!(ro);
        println!("fractional owned output fresh: {}", xo.storage().as_ptr() != old_ptr);
        assert_ne!(xo.storage().as_ptr(), old_ptr);
        assert_allclose!(&(&xo % &xo), &a, 1e-12);

        // integer path: read-only, in-order mutable and owned inputs are untouched
        let r2 = rt::linalg::fractional_matrix_power((&a, 2.0_f64));
        assert_eq!(arm_name!(r2), "Real");
        let x2 = expect_real!(r2);
        println!("integer read-only input unchanged: {}", rt::allclose(&a, &a_before, Some(0.0)));
        assert!(rt::allclose(&a, &a_before, Some(0.0)));
        println!("integer read-only output fresh: {}", x2.storage().as_ptr() != a.storage().as_ptr());
        assert_ne!(x2.storage().as_ptr(), a.storage().as_ptr());

        let mut m2 = a.to_owned();
        let m2_ptr = m2.storage().as_ptr();
        let rm2 = rt::linalg::fractional_matrix_power((m2.view_mut(), 2.0_f64));
        assert_eq!(arm_name!(rm2), "Real");
        let xm2 = expect_real!(rm2);
        println!("integer mutable same address: {}", m2.storage().as_ptr() == m2_ptr);
        assert_eq!(m2.storage().as_ptr(), m2_ptr);
        println!("integer mutable input after the call:\n{m2}");
        assert_eq!(format!("{m2}"), "[[ 2 1]\n [ 3 2]]");
        println!("integer mutable input unchanged: {}", rt::allclose(&m2, &a_before, Some(0.0)));
        assert!(rt::allclose(&m2, &a_before, Some(0.0)));
        println!("integer mutable output fresh: {}", xm2.storage().as_ptr() != m2_ptr);
        assert_ne!(xm2.storage().as_ptr(), m2_ptr);

        let owned2 = a.to_owned();
        let old_ptr2 = owned2.storage().as_ptr();
        let ro2 = rt::linalg::fractional_matrix_power((owned2, 2.0_f64));
        assert_eq!(arm_name!(ro2), "Real");
        let xo2 = expect_real!(ro2);
        println!("integer owned output fresh: {}", xo2.storage().as_ptr() != old_ptr2);
        assert_ne!(xo2.storage().as_ptr(), old_ptr2);

        // column-major device in-order `.f()` mutable view: only read
        let mut dev_col = DeviceOpenBLAS::default();
        dev_col.set_default_order(ColMajor);
        let acol = rt::asarray((vec![2.0_f64, 3.0, 1.0, 2.0], [2, 2].f(), &dev_col));
        let acol_before = acol.to_owned();
        let mut mc = acol.to_owned();
        let mc_ptr = mc.storage().as_ptr();
        let rmc = rt::linalg::fractional_matrix_power((mc.view_mut(), 0.5_f64));
        assert_eq!(arm_name!(rmc), "Real");
        let xmc = expect_real!(rmc);
        println!("col fractional mutable input after the call:\n{mc}");
        assert_eq!(format!("{mc}"), "[[ 2 1]\n [ 3 2]]");
        println!("col fractional mutable same address: {}", mc.storage().as_ptr() == mc_ptr);
        assert_eq!(mc.storage().as_ptr(), mc_ptr);
        println!("col fractional mutable unchanged: {}", rt::allclose(&mc, &acol_before, Some(0.0)));
        assert!(rt::allclose(&mc, &acol_before, Some(0.0)));
        println!("col fractional mutable output fresh: {}", xmc.storage().as_ptr() != mc_ptr);
        assert_ne!(xmc.storage().as_ptr(), mc_ptr);
        assert_allclose!(&(&xmc % &xmc), &acol, 1e-12);

        // error paths: no write on the rejected layout or the singular negative power
        let mut nsm = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let nsm_before = nsm.to_owned();
        let nsm_ptr = nsm.storage().as_ptr();
        let err = rt::linalg::fractional_matrix_power_f((nsm.view_mut(), 0.5_f64)).map(|_| ()).unwrap_err();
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

        let mut sm = rt::asarray((vec![1.0_f64, 2.0, 0.0, 0.0], [2, 2].c(), &device));
        let sm_before = sm.to_owned();
        let sm_ptr = sm.storage().as_ptr();
        let err = rt::linalg::fractional_matrix_power_f((sm.view_mut(), -0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\\\"\" = \"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\""
        );
        println!("singular mutable input after the error:\n{sm}");
        assert_eq!(format!("{sm}"), "[[ 1 2]\n [ 0 0]]");
        println!("singular mutable same address: {}", sm.storage().as_ptr() == sm_ptr);
        assert_eq!(sm.storage().as_ptr(), sm_ptr);
        println!("singular mutable unchanged: {}", rt::allclose(&sm, &sm_before, Some(0.0)));
        assert!(rt::allclose(&sm, &sm_before, Some(0.0)));
    }

    #[test]
    fn doc_fmp_docstring_lines_openblas() {
        // the exact lines displayed in `src/docs/fractional_matrix_power.md`
        let device = DeviceOpenBLAS::default();
        let ci = Complex::<f64>::new;

        // integer powers
        let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
        let r = rt::linalg::fractional_matrix_power((&a, 2.0_f64));
        let arm_r = arm_name!(r);
        let x = expect_real!(r);
        let l1 = format!("fractional_matrix_power((a, 2.0)):\n{x}");
        println!("{l1}");
        assert_eq!(l1, "fractional_matrix_power((a, 2.0)):\n[[ 7 10]\n [ 15 22]]");
        let l2 = format!("arm: {arm_r}");
        println!("{l2}");
        assert_eq!(l2, "arm: Real");
        let l3 = format!("layout:\n{:?}", x.layout());
        println!("{l3}");
        assert_eq!(l3, "layout:\n2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0");

        let b = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
        let rb = rt::linalg::fractional_matrix_power((&b, -1.0_f64));
        let xb = expect_real!(rb);
        let l4 = format!("fractional_matrix_power((b, -1.0)):\n{xb}");
        println!("{l4}");
        assert_eq!(l4, "fractional_matrix_power((b, -1.0)):\n[[ 0.5 -0.16666666666666666]\n [ 0 0.3333333333333333]]");
        let l5 = format!("b % b^-1:\n{}", &b % &xb);
        println!("{l5}");
        assert_eq!(l5, "b % b^-1:\n[[ 1 0]\n [ 0 1]]");
        let rb2 = rt::linalg::fractional_matrix_power((&b, 2.0_f64));
        let xb2 = expect_real!(rb2);
        let l6 = format!("fractional_matrix_power((b, 2.0)):\n{xb2}");
        println!("{l6}");
        assert_eq!(l6, "fractional_matrix_power((b, 2.0)):\n[[ 4 5]\n [ 0 9]]");
        let d = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
        let rd = rt::linalg::fractional_matrix_power((&d, -1.0_f64));
        let xd = expect_real!(rd);
        let l7 = format!("fractional_matrix_power((diag(2, 4), -1.0)):\n{xd}");
        println!("{l7}");
        assert_eq!(l7, "fractional_matrix_power((diag(2, 4), -1.0)):\n[[ 0.5 -0]\n [ 0 0.25]]");

        // integer power on a negative-eigenvalue matrix: dtype/arm preserved
        let neg_i = rt::asarray((vec![-4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rneg_i = rt::linalg::fractional_matrix_power((&neg_i, 2.0_f64));
        let arm_neg_i = arm_name!(rneg_i);
        let xneg_i = expect_real!(rneg_i);
        let l_int_neg = format!("fractional_matrix_power(([[-4, 0], [0, 9]], 2.0)):\n{xneg_i}");
        println!("{l_int_neg}");
        assert_eq!(l_int_neg, "fractional_matrix_power(([[-4, 0], [0, 9]], 2.0)):\n[[ 16 0]\n [ 0 81]]");
        let l_int_neg_arm = format!("integer p arm: {arm_neg_i}");
        println!("{l_int_neg_arm}");
        assert_eq!(l_int_neg_arm, "integer p arm: Real");

        // fractional powers: clean diagonal and noisy triangular
        let df = rt::asarray((vec![4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rdf = rt::linalg::fractional_matrix_power((&df, 0.5_f64));
        let xdf = expect_real!(rdf);
        let l8 = format!("fractional_matrix_power((diag(4, 9), 0.5)):\n{xdf}");
        println!("{l8}");
        assert_eq!(l8, "fractional_matrix_power((diag(4, 9), 0.5)):\n[[ 2 0]\n [ 0 3]]");
        let l9 = format!("x % x:\n{}", &xdf % &xdf);
        println!("{l9}");
        assert_eq!(l9, "x % x:\n[[ 4 0]\n [ 0 9]]");
        let rn = rt::linalg::fractional_matrix_power((&df, -0.5_f64));
        let xn = expect_real!(rn);
        let l10 = format!("fractional_matrix_power((diag(4, 9), -0.5)):\n{xn}");
        println!("{l10}");
        assert_eq!(l10, "fractional_matrix_power((diag(4, 9), -0.5)):\n[[ 0.5 0]\n [ 0 0.3333333333333333]]");

        let af = rt::asarray((vec![4.0_f64, 1.0, 0.0, 9.0], [2, 2].c(), &device));
        let raf = rt::linalg::fractional_matrix_power((&af, 0.5_f64));
        let xaf = expect_real!(raf);
        let l11 = format!("fractional_matrix_power(([[4, 1], [0, 9]], 0.5)):\n{xaf}");
        println!("{l11}");
        assert_eq!(
            l11,
            "fractional_matrix_power(([[4, 1], [0, 9]], 0.5)):\n[[ 1.9999999999999964 0.20000000000000004]\n [ 0 3.000000000000005]]"
        );
        let l12 = format!("x % x:\n{}", &xaf % &xaf);
        println!("{l12}");
        assert_eq!(l12, "x % x:\n[[ 3.999999999999986 1.0000000000000004]\n [ 0 9.00000000000003]]");
        let l13 = format!("x % x allclose a: {}", rt::allclose(&(&xaf % &xaf), &af, Some(1e-12)));
        println!("{l13}");
        assert_eq!(l13, "x % x allclose a: true");

        let gf = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
        let rgf = rt::linalg::fractional_matrix_power((&gf, 0.5_f64));
        let xgf = expect_real!(rgf);
        let l14 = format!("fractional_matrix_power(([[2, 1], [1, 2]], 0.5)):\n{xgf}");
        println!("{l14}");
        assert_eq!(
            l14,
            "fractional_matrix_power(([[2, 1], [1, 2]], 0.5)):\n[[ 1.3660254037844384 0.3660254037844386]\n [ 0.3660254037844386 1.3660254037844384]]"
        );

        // singular with p > 0: `funm` fallback
        let sf = rt::asarray((vec![4.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let rsf = rt::linalg::fractional_matrix_power((&sf, 0.5_f64));
        let arm_sf = arm_name!(rsf);
        let xsf = expect_real!(rsf);
        let l15 = format!("fractional_matrix_power(([[4, 0], [0, 0]], 0.5)):\n{xsf}");
        println!("{l15}");
        assert_eq!(l15, "fractional_matrix_power(([[4, 0], [0, 0]], 0.5)):\n[[ 2 0]\n [ 0 0]]");
        let l16 = format!("singular p > 0 arm: {arm_sf}");
        println!("{l16}");
        assert_eq!(l16, "singular p > 0 arm: Real");

        // real input with a negative real eigenvalue -> Complex arm
        let neg = rt::asarray((vec![-4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
        let rneg = rt::linalg::fractional_matrix_power((&neg, 0.5_f64));
        let arm_neg = arm_name!(rneg);
        let zneg = expect_complex!(rneg);
        let l17 = format!("fractional_matrix_power(([[-4, 0], [0, 9]], 0.5)):\n{zneg}");
        println!("{l17}");
        assert_eq!(
            l17,
            "fractional_matrix_power(([[-4, 0], [0, 9]], 0.5)):\n[[ 0.00000000000000012246467991473532+2i 0+0i]\n [ 0+0i 3+0i]]"
        );
        let l18 = format!("fractional p arm: {arm_neg}");
        println!("{l18}");
        assert_eq!(l18, "fractional p arm: Complex");

        // rotation: the 2x2 block forces the Complex arm
        let rot = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
        let rrot = rt::linalg::fractional_matrix_power((&rot, 0.5_f64));
        let arm_rot = arm_name!(rrot);
        let zrot = expect_complex!(rrot);
        let l19 = format!("fractional_matrix_power((rotation, 0.5)):\n{zrot}");
        println!("{l19}");
        assert_eq!(
            l19,
            "fractional_matrix_power((rotation, 0.5)):\n[[ 0.7071067811865474+0.000000000000000006734631938767465i -0.7071067811865472+0.00000000000000002299347170293092i]\n [ 0.7071067811865472-0.00000000000000002299347170293092i 0.7071067811865474+0.000000000000000006734631938767465i]]"
        );
        let l20 = format!("rotation arm: {arm_rot}");
        println!("{l20}");
        assert_eq!(l20, "rotation arm: Complex");

        // complex input, integer path
        let cplx = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
        let rcplx = rt::linalg::fractional_matrix_power((&cplx, 2.0_f64));
        let zcplx = expect_complex!(rcplx);
        let l21 = format!("fractional_matrix_power((complex [[1+1i, 2], [0, 3-1i]], 2.0)):\n{zcplx}");
        println!("{l21}");
        assert_eq!(
            l21,
            "fractional_matrix_power((complex [[1+1i, 2], [0, 3-1i]], 2.0)):\n[[ 0+2i 8+0i]\n [ 0+0i 8-6i]]"
        );

        // stack where one slice needs the complex branch
        let stack = rt::asarray((vec![4.0_f64, 1.0, 0.0, 9.0, -4.0, 0.0, 0.0, 9.0], [2, 2, 2].c(), &device));
        let rstack = rt::linalg::fractional_matrix_power((&stack, 0.5_f64));
        let arm_stack = arm_name!(rstack);
        let zstack = expect_complex!(rstack);
        let l22 = format!("stack arm: {arm_stack}");
        println!("{l22}");
        assert_eq!(l22, "stack arm: Complex");
        let l23 = format!("fractional_matrix_power((stack, 0.5)):\n{zstack}");
        println!("{l23}");
        assert_eq!(
            l23,
            "fractional_matrix_power((stack, 0.5)):\n[[[ 1.9999999999999964+0i 0.20000000000000004+0i]\n  [ 0+0i 3.000000000000005+0i]]\n\n [[ 0.00000000000000012246467991473532+2i 0+0i]\n  [ 0+0i 3+0i]]]"
        );
        let l24 = format!("slice 0:\n{}", zstack.i((0, .., ..)));
        println!("{l24}");
        assert_eq!(l24, "slice 0:\n[[ 1.9999999999999964+0i 0.20000000000000004+0i]\n [ 0+0i 3.000000000000005+0i]]");
        let l25 = format!("slice 1:\n{}", zstack.i((1, .., ..)));
        println!("{l25}");
        assert_eq!(l25, "slice 1:\n[[ 0.00000000000000012246467991473532+2i 0+0i]\n [ 0+0i 3+0i]]");

        // 1 x 1 and empty shapes
        let one = rt::asarray((vec![4.0_f64], [1, 1].c(), &device));
        let rone = rt::linalg::fractional_matrix_power((&one, 0.5_f64));
        let xone = expect_real!(rone);
        let l26 = format!("fractional_matrix_power(([[4]], 0.5)):\n{xone}");
        println!("{l26}");
        assert_eq!(l26, "fractional_matrix_power(([[4]], 0.5)):\n[[ 2]]");
        let rone2 = rt::linalg::fractional_matrix_power((&one, 2.0_f64));
        let xone2 = expect_real!(rone2);
        let l27 = format!("fractional_matrix_power(([[4]], 2.0)):\n{xone2}");
        println!("{l27}");
        assert_eq!(l27, "fractional_matrix_power(([[4]], 2.0)):\n[[ 16]]");
        let zero = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let rzero = rt::linalg::fractional_matrix_power((&zero, 0.5_f64));
        let xzero = expect_real!(rzero);
        let l28 = format!("fractional_matrix_power([[]], 0.5): shape {:?}, value:\n{xzero}", xzero.shape());
        println!("{l28}");
        assert_eq!(l28, "fractional_matrix_power([[]], 0.5): shape [0, 0], value:\n[]");

        // ownership: the input is only read
        let own = rt::asarray((vec![2.0_f64, 1.0, 3.0, 2.0], [2, 2].c(), &device));
        let before = own.to_owned();
        let mut m = own.to_owned();
        let m_ptr = m.storage().as_ptr();
        let rm = rt::linalg::fractional_matrix_power((m.view_mut(), 0.5_f64));
        assert_eq!(arm_name!(rm), "Real");
        let _ = expect_real!(rm);
        let l29 = format!("in-order mutable input after the call:\n{m}");
        println!("{l29}");
        assert_eq!(l29, "in-order mutable input after the call:\n[[ 2 1]\n [ 3 2]]");
        let l30 = format!("mutable input unchanged: {}", rt::allclose(&m, &before, Some(0.0)));
        println!("{l30}");
        assert_eq!(l30, "mutable input unchanged: true");
        println!("mutable input same address: {}", m.storage().as_ptr() == m_ptr);
        assert_eq!(m.storage().as_ptr(), m_ptr);

        // refusals and errors
        let nonsquare = rt::asarray((vec![1.0_f64; 6], [2, 3].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&nonsquare, 0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"
        );
        let err = rt::linalg::fractional_matrix_power_f((&nonsquare, 2.0_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "matrix_power: the matrix must be square, got 2x3 : inner_shape[0] = 2 not equal to inner_shape[1] = 3"
        );
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&vector, 0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        let s1 = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let err = rt::linalg::fractional_matrix_power_f((&s1, -0.5_f64)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\\\"\" = \"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\""
        );
        let err = rt::linalg::fractional_matrix_power_f((&df, f64::NAN)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the power is not finite\\\"\" = \"fractional_matrix_power: the power is not finite\""
        );
        let err = rt::linalg::fractional_matrix_power_f((&df, f64::INFINITY)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidValue,
            "\"\\\"fractional_matrix_power: the power is not a finite integer\\\"\" = \"fractional_matrix_power: the power is not a finite integer\""
        );
    }

    #[test]
    fn doc_fmp_stack_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let row_data = vec![4.0_f64, 0.0, 0.0, 9.0, 9.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0];
        let col_data = vec![4.0_f64, 0.0, 0.0, 9.0, 9.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0];
        let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let row = expect_real!(rt::linalg::fractional_matrix_power((&a_row, 0.5_f64)));
        let col = expect_real!(rt::linalg::fractional_matrix_power((&a_col, 0.5_f64)));
        let l1 = format!("row-major shape: {:?}", row.shape());
        println!("{l1}");
        assert_eq!(l1, "row-major shape: [3, 2, 2]");
        let l2 = format!("column-major shape: {:?}", col.shape());
        println!("{l2}");
        assert_eq!(l2, "column-major shape: [2, 2, 3]");
        let l3 = format!("row-major slice 0:\n{}", row.i((0, .., ..)));
        println!("{l3}");
        assert_eq!(l3, "row-major slice 0:\n[[ 2 0]\n [ 0 3]]");
        let l4 = format!("column-major slice 0:\n{}", col.i((.., .., 0)));
        println!("{l4}");
        assert_eq!(l4, "column-major slice 0:\n[[ 2 0]\n [ 0 3]]");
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
