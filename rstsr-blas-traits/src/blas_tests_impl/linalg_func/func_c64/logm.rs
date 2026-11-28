//! n-dim `logm` conformance on the BLAS device for the complex dtype
//! (D19-D21): the 1024 fingerprint + identity, the small fixtures against
//! SciPy 1.18.1, the singular error, the batch promotion, the layout
//! parity, the owned-input rule, the zero-size cells, the D10 error cells
//! and the result conversions.

use super::*;
use rstsr_core::prelude_dev::RSTSRError;

use rstsr::prelude::linalg::*;

#[test]
fn test_logm() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((get_vec::<c64>('a'), [1024, 1024].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        MatrixFunctionResult::Real(_) => panic!("a complex input stays complex"),
        _ => panic!("non-exhaustive"),
    };
    let fp = fingerprint(&x);
    assert!((fp.re - 80.04527596449307).abs() < 1e-8, "fp logm re = {}", fp.re);
    assert!((fp.im - -213.45771536075338).abs() < 1e-8, "fp logm im = {}", fp.im);
    // a well-conditioned round trip: the docstring fixture (well-separated
    // eigenvalues); the 1024 spectrum is clustered, so a Parlett-based exp
    // round trip there would be meaningless (scipy's expm uses the Pade
    // algorithm instead)
    let small = rt::asarray((
        vec![c64::new(1.0, 1.0), c64::new(3.0, 2.0), c64::new(1.0, -1.0), c64::new(4.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let l: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(small.view());
    let l = match l {
        MatrixFunctionResult::Complex(l) => l,
        _ => panic!("non-exhaustive"),
    };
    let e: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((l.view(), |x: &c64| x.exp()));
    let e = match e {
        MatrixFunctionResult::Complex(e) => e,
        _ => panic!("non-exhaustive"),
    };
    assert!(rt::allclose(e.view(), small.view(), Some(1e-9)), "exp(logm(A)) != A");
}

#[test]
fn test_logm_docstring() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(1.0, 1.0), c64::new(3.0, 2.0), c64::new(1.0, -1.0), c64::new(4.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let expected = [
        [c64::new(0.27777099267130246, 1.5630194807002796), c64::new(1.7551287294254353, 0.1686780989413166)],
        [c64::new(0.19988610184655456, -0.6620742724336311), c64::new(1.1085233700444788, 0.007776854104744475)],
    ];
    for i in 0..2 {
        for j in 0..2 {
            let v: c64 = x[[i, j]];
            assert!((v - expected[i][j]).norm() < 1e-8, "[{i},{j}] = {v}");
        }
    }
}

#[test]
fn test_logm_scalar_and_singular() {
    let device = DeviceBLAS::default();
    // the principal log of a negative scalar
    let a = rt::asarray((vec![c64::new(-1.0, 0.0)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let v: c64 = x[[0, 0]];
    assert!((v - c64::new(0.0, core::f64::consts::PI)).norm() < 1e-12, "log(-1) = i*pi");

    // a zero eigenvalue: logm errors (D10 InvalidValue)
    let a = rt::asarray((
        vec![c64::new(1.0, 0.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let err = rt::linalg::logm_f(a.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "logm of a singular matrix errors");
}

#[test]
fn test_logm_batch() {
    let device = DeviceBLAS::default();
    let stack = rt::asarray((
        vec![
            c64::new(4.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(9.0, 0.0),
            c64::new(-1.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(2.0, 1.0),
        ],
        [2, 2, 2].c(),
        &device,
    ))
    .into_dim::<Ix3>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(stack.view());
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[2, 2, 2]);
    let v00: c64 = z[[0, 0, 0]];
    assert!((v00 - c64::new(4.0_f64.ln(), 0.0)).norm() < 1e-12, "v00 = {v00}");
    let v11: c64 = z[[0, 1, 1]];
    assert!((v11 - c64::new(9.0_f64.ln(), 0.0)).norm() < 1e-12, "v11 = {v11}");
    // the negative scalar slice carries i*pi on the diagonal
    let v: c64 = z[[1, 0, 0]];
    assert!((v - c64::new(0.0, core::f64::consts::PI)).norm() < 1e-12);
}

#[test]
fn test_logm_layout() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, 0.0), c64::new(0.0, 2.0), c64::new(9.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let af = a.view().to_contig_f(ColMajor).unwrap().into_owned();
    let xf: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(af.view());
    let xc: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let (xf, xc) = match (xf, xc) {
        (MatrixFunctionResult::Complex(a), MatrixFunctionResult::Complex(b)) => (a, b),
        _ => panic!("non-exhaustive"),
    };
    assert!(rt::allclose(xf.view(), xc.view(), Some(1e-12)), "the f/c layout parity");
}

#[test]
fn test_logm_owned() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, 0.0), c64::new(0.0, 2.0), c64::new(9.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let before = a.raw().clone();
    let _result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    assert_eq!(a.raw(), &before, "the input must be untouched");
}

#[test]
fn test_logm_zero_size() {
    let device = DeviceBLAS::default();
    let a: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(x.shape(), &[0, 0]);

    let a: Tensor<c64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(x.shape(), &[2, 0, 0]);
}

#[test]
fn test_logm_errors() {
    let device = DeviceBLAS::default();
    let bad = rt::asarray((vec![c64::new(1.0, 0.0); 12], [2, 2, 3].c(), &device)).into_dim::<Ix3>().into_owned();
    let err = rt::linalg::logm_f(bad.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "the stack layout must be square");
}

#[test]
fn test_logm_conversions() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((vec![c64::new(4.0, 1.0)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    // the complex dtype has no real arm: the variant matches directly
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        MatrixFunctionResult::Real(_) => panic!("a complex input never returns the real arm"),
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[1, 1]);
}
