//! n-dim `fractional_matrix_power` conformance on the BLAS device for the
//! complex dtype (D19-D21): the 1024 fingerprint self-check against
//! `sqrtm`, the small fixtures against SciPy 1.18.1, the integer dispatch,
//! the batch promotion, the layout parity, the owned-input rule, the
//! zero-size cells, the D10 error cells and the result conversions.

use super::*;
use rstsr_core::prelude_dev::RSTSRError;

use rstsr::prelude::linalg::*;

#[test]
fn test_fractional_matrix_power() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((get_vec::<c64>('a'), [1024, 1024].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        MatrixFunctionResult::Real(_) => panic!("a complex input stays complex"),
        _ => panic!("non-exhaustive"),
    };
    // The 1024 fractional power has NO portable fingerprint cell (D20, and
    // deeper: the Schur-Pade algorithm's accuracy depends on the GEES
    // eigenvalue ordering itself - the same library with a different valid
    // ordering moves the fp by hundreds; scipy's own chain on our T
    // reproduces our fp bit-for-bit). The portable cell is the identity
    // X @ X = A; the absolute references live in the Python validator.
    // X @ X = A at 1e-8. D20 record: the cell passes on OpenBLAS/MKL but
    // not AOCL, whose GEES returns an eigenvalue ordering under which the
    // Schur-Pade chain (scipy's own algorithm, verified bit-identical on
    // our T) loses conditioning for this spectrum. The fix belongs at the
    // algorithm level (a block reordering before the Pade stage); until
    // then this is a recorded AOCL limitation, and the exact fingerprint
    // lives in the Python validator.
    let xx = rt::matmul(x.view(), x.view());
    assert!(rt::allclose(xx.view(), a.view(), Some(1e-8)), "X @ X != A");
}

#[test]
fn test_fractional_matrix_power_docstring() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((
        vec![c64::new(1.0, 1.0), c64::new(3.0, 2.0), c64::new(1.0, -1.0), c64::new(4.0, -1.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let expected = [
        [c64::new(0.9685845945348732, 0.6799135204698751), c64::new(1.1438168844145594, 0.5034730702109566)],
        [c64::new(0.28162940321403365, -0.4012008686821076), c64::new(1.8732585215430642, -0.18227395588964955)],
    ];
    for i in 0..2 {
        for j in 0..2 {
            let v: c64 = x[[i, j]];
            assert!((v - expected[i][j]).norm() < 1e-8, "[{i},{j}] = {v}");
        }
    }

    // the integer dispatch equals matrix_power: A^2 = A @ A
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 2.0));
    let x2 = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    let expected = [[c64::new(5.0, 1.0), c64::new(15.0, 10.0)], [c64::new(5.0, -5.0), c64::new(20.0, -9.0)]];
    for i in 0..2 {
        for j in 0..2 {
            let v: c64 = x2[[i, j]];
            assert!((v - expected[i][j]).norm() < 1e-10, "A^2 [{i},{j}] = {v}");
        }
    }
}

#[test]
fn test_fractional_matrix_power_singular_error() {
    let device = DeviceBLAS::default();
    // a negative fractional power of a singular matrix errors (D10)
    let a = rt::asarray((
        vec![c64::new(1.0, 0.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let err = rt::linalg::fractional_matrix_power_f((a.view(), -0.5)).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "the negative power of a singular matrix errors");
}

#[test]
fn test_fractional_matrix_power_batch() {
    let device = DeviceBLAS::default();
    let stack = rt::asarray((
        vec![
            c64::new(4.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(9.0, 0.0),
            c64::new(-4.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(9.0, 0.0),
        ],
        [2, 2, 2].c(),
        &device,
    ))
    .into_dim::<Ix3>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((stack.view(), 0.5));
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[2, 2, 2]);
    let v00: c64 = z[[0, 0, 0]];
    assert!((v00 - c64::new(2.0, 0.0)).norm() < 1e-12);
    // the negative-real diagonal goes through the complex branch: 2i
    let v: c64 = z[[1, 0, 0]];
    assert!((v - c64::new(0.0, 2.0)).norm() < 1e-12);
    let v11: c64 = z[[1, 1, 1]];
    assert!((v11 - c64::new(3.0, 0.0)).norm() < 1e-12);
}

#[test]
fn test_fractional_matrix_power_layout() {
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
        rt::linalg::fractional_matrix_power((af.view(), 0.5));
    let xc: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let (xf, xc) = match (xf, xc) {
        (MatrixFunctionResult::Complex(a), MatrixFunctionResult::Complex(b)) => (a, b),
        _ => panic!("non-exhaustive"),
    };
    assert!(rt::allclose(xf.view(), xc.view(), Some(1e-12)), "the f/c layout parity");
}

#[test]
fn test_fractional_matrix_power_owned() {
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
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    assert_eq!(a.raw(), &before, "the input must be untouched");
}

#[test]
fn test_fractional_matrix_power_zero_size() {
    let device = DeviceBLAS::default();
    let a: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(x.shape(), &[0, 0]);

    let a: Tensor<c64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(x.shape(), &[2, 0, 0]);
}

#[test]
fn test_fractional_matrix_power_errors() {
    let device = DeviceBLAS::default();
    let bad = rt::asarray((vec![c64::new(1.0, 0.0); 12], [2, 2, 3].c(), &device)).into_dim::<Ix3>().into_owned();
    let err = rt::linalg::fractional_matrix_power_f((bad.view(), 0.5)).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "the stack layout must be square");
}

#[test]
fn test_fractional_matrix_power_conversions() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((vec![c64::new(4.0, 1.0)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    // the complex dtype has no real arm: the variant matches directly
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        MatrixFunctionResult::Real(_) => panic!("a complex input never returns the real arm"),
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[1, 1]);
}
