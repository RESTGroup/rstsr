//! n-dim `sqrtm` conformance on the BLAS device for the complex dtype
//!: the 128 fingerprint + identity, the small fixtures against
//! SciPy 1.18.1, the batch promotion, the layout parity, the owned-input
//! rule, the zero-size cells, the error cells and the result
//! conversions.

use super::*;
use rstsr_core::prelude_dev::RSTSRError;

use rstsr::prelude::linalg::*;

/// `X @ X == a` for one slice (the self-validation identity).
fn assert_sqrt_identity(a: &Tensor<c64, DeviceBLAS, Ix2>, x: &Tensor<c64, DeviceBLAS, Ix2>, at: &str) {
    let xx = rt::matmul(x.view(), x.view());
    assert!(rt::allclose(xx.view(), a.view(), Some(1e-8)), "{at}: X @ X != A");
}

#[test]
fn test_sqrtm() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((leading_block(&get_vec::<c64>('a'), 128, 1024), [128, 128].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        MatrixFunctionResult::Real(_) => panic!("a complex input stays complex"),
        _ => panic!("non-exhaustive"),
    };
    let fp = fingerprint(&x);
    assert!((fp.re - -4.104299356940596).abs() < 1e-8, "fp sqrtm re = {}", fp.re);
    assert!((fp.im - -20.226182462015252).abs() < 1e-8, "fp sqrtm im = {}", fp.im);
    // the identity X @ X = A
    assert_sqrt_identity(&a, &x, "a-c64");
}

#[test]
fn test_sqrtm_docstring() {
    let device = DeviceBLAS::default();
    // the complex docstring fixture
    let a = rt::asarray((
        vec![c64::new(1.0, 1.0), c64::new(3.0, 2.0), c64::new(1.0, -1.0), c64::new(4.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let expected = [
        [c64::new(0.968584594534873, 0.679913520469875), c64::new(1.143816884414559, 0.503473070210957)],
        [c64::new(0.2816294032140336, -0.4012008686821076), c64::new(1.8732585215430642, -0.1822739558896496)],
    ];
    for i in 0..2 {
        for j in 0..2 {
            let v: c64 = x[[i, j]];
            assert!((v - expected[i][j]).norm() < 1e-8, "[{i},{j}] = {v}");
        }
    }
    assert_sqrt_identity(&a, &x, "docstring");
}

#[test]
fn test_sqrtm_singular_and_scalar() {
    let device = DeviceBLAS::default();
    // the principal root of a scalar negative entry
    let a = rt::asarray((vec![c64::new(-1.0, 0.0)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let v: c64 = x[[0, 0]];
    assert!((v - c64::new(0.0, 1.0)).norm() < 1e-12, "sqrt(-1) = i");

    // a zero eigenvalue stays singular-PSD-diagonal (no error for sqrtm)
    let a = rt::asarray((
        vec![c64::new(1.0, 0.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let v: c64 = x[[1, 1]];
    assert!(v.norm() < 1e-15, "the singular-PSD diagonal stays zero");
}

#[test]
fn test_sqrtm_inf() {
    let device = DeviceBLAS::default();
    // a nilpotent block: the off-diagonal root entry is infinite
    let a = rt::asarray((
        vec![c64::new(0.0, 0.0), c64::new(1.0, 0.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let v: c64 = x[[0, 1]];
    assert!(v.re.is_infinite() || v.im.is_infinite(), "[0,1] = {v}");
}

#[test]
fn test_sqrtm_batch() {
    let device = DeviceBLAS::default();
    // a batch stack: every slice goes through the complex branch
    let stack = rt::asarray((
        vec![
            c64::new(4.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(9.0, 0.0),
            c64::new(1.0, 0.0),
            c64::new(3.0, 1.0),
            c64::new(0.0, 0.0),
            c64::new(1.0, 0.0),
        ],
        [2, 2, 2].c(),
        &device,
    ))
    .into_dim::<Ix3>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(stack.view());
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[2, 2, 2]);
    let v00: c64 = z[[0, 0, 0]];
    assert!((v00 - c64::new(2.0, 0.0)).norm() < 1e-12);
    let v11: c64 = z[[0, 1, 1]];
    assert!((v11 - c64::new(3.0, 0.0)).norm() < 1e-12);
}

#[test]
fn test_sqrtm_layout() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, 0.0), c64::new(0.0, 2.0), c64::new(9.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let af = a.view().to_contig_f(ColMajor).unwrap().into_owned();
    let xf: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(af.view());
    let xc: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let (xf, xc) = match (xf, xc) {
        (MatrixFunctionResult::Complex(a), MatrixFunctionResult::Complex(b)) => (a, b),
        _ => panic!("non-exhaustive"),
    };
    assert!(rt::allclose(xf.view(), xc.view(), Some(1e-12)), "the f/c layout parity");
}

#[test]
fn test_sqrtm_owned() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, 0.0), c64::new(0.0, 2.0), c64::new(9.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let before = a.raw().clone();
    let _result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    assert_eq!(a.raw(), &before, "the input must be untouched");
}

#[test]
fn test_sqrtm_zero_size() {
    let device = DeviceBLAS::default();
    let a: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(x.shape(), &[0, 0]);

    let a: Tensor<c64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(x.shape(), &[2, 0, 0]);
}

#[test]
fn test_sqrtm_errors() {
    let device = DeviceBLAS::default();
    // a stack with mismatched inner dimensions is rejected by the layout
    // rules before any computation (InvalidLayout)
    let bad = rt::asarray((vec![c64::new(1.0, 0.0); 12], [2, 2, 3].c(), &device)).into_dim::<Ix3>().into_owned();
    let err = rt::linalg::sqrtm_f(bad.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "the stack layout must be square");
    let _ = device;
}

#[test]
fn test_sqrtm_conversions() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((vec![c64::new(4.0, 1.0)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    // the complex arm converts into itself; into_real fails
    // the complex dtype has no real arm: the variant matches directly
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        MatrixFunctionResult::Real(_) => panic!("a complex input never returns the real arm"),
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[1, 1]);
}
