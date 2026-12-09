//! n-dim `funm` conformance on the BLAS device for the complex dtype
//!: the 128 fingerprint + identity, the small fixtures against
//! SciPy 1.18.1, the batch promotion, the layout parity, the owned-input
//! rule, the zero-size cells, the error cells and the result
//! conversions.

use super::*;
use rstsr_core::prelude_dev::RSTSRError;

use rstsr::prelude::linalg::*;

#[test]
fn test_funm() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((leading_block(&get_vec::<c64>('a'), 128, 1024), [128, 128].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| x.exp()));
    let e = match result {
        MatrixFunctionResult::Complex(e) => e,
        MatrixFunctionResult::Real(_) => panic!("a complex input stays complex"),
        _ => panic!("non-exhaustive"),
    };
    let fp = fingerprint(&e);
    // the fp magnitudes are ~1e6: the assert is relative (the absolute
    // round-off floor of the cos-sum at this scale is ~1e-7)
    assert!((fp.re - -4.238684459998137e6).abs() / 4.238684459998137e6 < 1e-10, "fp exp re = {}", fp.re);
    assert!((fp.im - 3.1480988386425916e6).abs() / 3.1480988386425916e6 < 1e-10, "fp exp im = {}", fp.im);
    // the identity exp(log(A)) = A through the Parlett recurrence
    let l: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let l = match l {
        MatrixFunctionResult::Complex(l) => l,
        _ => panic!("non-exhaustive"),
    };
    let back: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((l.view(), |x: &c64| x.exp()));
    let back = match back {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert!(rt::allclose(back.view(), a.view(), Some(1e-8)), "exp(log(A)) != A");
}

#[test]
fn test_funm_docstring() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(1.0, 1.0), c64::new(3.0, 2.0), c64::new(1.0, -1.0), c64::new(4.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| *x * *x));
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let expected = [[c64::new(5.0, 1.0), c64::new(15.0, 10.0)], [c64::new(5.0, -5.0), c64::new(20.0, -9.0)]];
    for i in 0..2 {
        for j in 0..2 {
            let v: c64 = x[[i, j]];
            assert!((v - expected[i][j]).norm() < 1e-10, "[{i},{j}] = {v}");
        }
    }
    // the sin/cos relations: sin(A)^2 + cos(A)^2 = I
    let sin: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| x.sin()));
    let sin = match sin {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let cos: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| x.cos()));
    let cos = match cos {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let s2 = rt::matmul(sin.view(), sin.view());
    let c2 = rt::matmul(cos.view(), cos.view());
    let sum = s2 + c2;
    let ident = rt::asarray((
        vec![c64::new(1.0, 0.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0), c64::new(1.0, 0.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    assert!(rt::allclose(sum.view(), ident.view(), Some(1e-10)), "sin^2 + cos^2 != I");
}

#[test]
fn test_funm_batch() {
    let device = DeviceBLAS::default();
    let stack = rt::asarray((
        vec![
            c64::new(1.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(2.0, 0.0),
            c64::new(-1.0, 0.5),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(3.0, 0.0),
        ],
        [2, 2, 2].c(),
        &device,
    ))
    .into_dim::<Ix3>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((stack.view(), |x: &c64| x.exp()));
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[2, 2, 2]);
    let v00: c64 = z[[0, 0, 0]];
    assert!((v00 - c64::new(1.0_f64.exp(), 0.0)).norm() < 1e-12);
    let v11: c64 = z[[0, 1, 1]];
    assert!((v11 - c64::new(2.0_f64.exp(), 0.0)).norm() < 1e-12);
    let v: c64 = z[[1, 0, 0]];
    assert!((v - c64::new(-1.0, 0.5).exp()).norm() < 1e-12);
}

#[test]
fn test_funm_layout() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, 0.0), c64::new(0.0, 2.0), c64::new(9.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let af = a.view().to_contig_f(ColMajor).unwrap().into_owned();
    let xf: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((af.view(), |x: &c64| x.exp()));
    let xc: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| x.exp()));
    let (xf, xc) = match (xf, xc) {
        (MatrixFunctionResult::Complex(a), MatrixFunctionResult::Complex(b)) => (a, b),
        _ => panic!("non-exhaustive"),
    };
    assert!(rt::allclose(xf.view(), xc.view(), Some(1e-12)), "the f/c layout parity");
}

#[test]
fn test_funm_owned() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, 0.0), c64::new(0.0, 2.0), c64::new(9.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let before = a.raw().clone();
    let _result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| x.exp()));
    assert_eq!(a.raw(), &before, "the input must be untouched");
}

#[test]
fn test_funm_zero_size() {
    let device = DeviceBLAS::default();
    let a: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| x.exp()));
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(x.shape(), &[0, 0]);

    let a: Tensor<c64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| x.exp()));
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(x.shape(), &[2, 0, 0]);
}

#[test]
fn test_funm_errors() {
    let device = DeviceBLAS::default();
    let bad = rt::asarray((vec![c64::new(1.0, 0.0); 12], [2, 2, 3].c(), &device)).into_dim::<Ix3>().into_owned();
    let err = rt::linalg::funm_f((bad.view(), |x: &c64| x.exp())).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "the stack layout must be square");
}

#[test]
fn test_funm_conversions() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((vec![c64::new(4.0, 1.0)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &c64| x.exp()));
    // the complex dtype has no real arm: the variant matches directly
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        MatrixFunctionResult::Real(_) => panic!("a complex input never returns the real arm"),
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[1, 1]);
}
