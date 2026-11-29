//! n-dim `fractional_matrix_power` conformance on the BLAS device.

use super::*;
use num::Complex;
use rstsr::prelude::linalg::*;
use rstsr_core::prelude_dev::RSTSRError;

/// The result of a real-input matrix function on this device.
type MatFunResultF64 = MatrixFunctionResult<Tensor<f64, DeviceBLAS, Ix2>, Tensor<Complex<f64>, DeviceBLAS, Ix2>>;

fn fp_real(result: MatFunResultF64) -> f64 {
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        MatrixFunctionResult::Complex(_) => panic!("expected the real branch"),
        _ => panic!("non-exhaustive"),
    };
    // the fingerprint formula ravels row-major; the kernel results are
    // column-major tensors, so make the order explicit
    let x_row = x.to_contig_f(RowMajor).unwrap().into_owned();
    fingerprint(&x_row)
}

#[test]
fn test_fractional_matrix_power() {
    let device = DeviceBLAS::default();
    // b-f64 made SPD: the 0.5 power matches sqrtm; the 0.3 power self-checks
    let b: Vec<f64> = get_vec::<f64>('b')[..1024 * 1024].to_vec();
    let mut buf = b.clone();
    for j in 0..1024 {
        buf[j * 1024 + j] = b[j * 1024 + j].abs();
        for i in 0..j {
            let v = b[i * 1024 + j];
            buf[i * 1024 + j] = v;
            buf[j * 1024 + i] = v;
        }
    }
    let a = rt::asarray((buf, [1024, 1024].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let fp05 = fp_real(result);
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let fp_sqrt = fp_real(result);
    assert!((fp05 - -4.45963544823039).abs() < 1e-8, "fp fmp(b-spd, 0.5) = {fp05:.17}");
    assert!((fp05 - fp_sqrt).abs() < 1e-8, "A^0.5 vs sqrtm(A): {fp05:.17} vs {fp_sqrt:.17}");

    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.3));
    let fp03 = fp_real(result);
    assert!((fp03 - -1.4424924621186839).abs() < 1e-8, "fp fmp(b-spd, 0.3) = {fp03:.17}");
}

#[test]
fn test_fractional_matrix_power_relations() {
    let device = DeviceBLAS::default();
    // the docstring fixture: A^0.5 = sqrtm(A) entry-wise; A^2.0 = the integer
    // power (the matrix_power dispatch)
    let a = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let expected = [[0.7559289460184545, 1.133893419027682], [0.3779644730092272, 1.889822365046136]];
    for i in 0..2 {
        for j in 0..2 {
            let v: f64 = x[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-10, "[{i},{j}] = {v}");
        }
    }

    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 2.0));
    let x2 = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let expected = [[4.0, 15.0], [5.0, 19.0]];
    for i in 0..2 {
        for j in 0..2 {
            let v: f64 = x2[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-10, "[{i},{j}] = {v}");
        }
    }
}

#[test]
fn test_fractional_matrix_power_branches() {
    let device = DeviceBLAS::default();
    // the rotation [[0, 1], [-1, 0]]: the 0.5 power goes through rsf2csf and
    // is complex, with the same fp as sqrtm's
    let j_mat = rt::asarray((vec![0.0, 1.0, -1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((j_mat.view(), 0.5));
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("the rotation power must go complex"),
    };
    let fp = fingerprint(&z);
    assert!((fp.re - 0.6833880479784764_f64).abs() < 1e-8, "fp fmp(J, 0.5) = {}", fp.re);

    // the singular diag(1, 0, 2) with p = 0.5: the funm fallback keeps the
    // value diag(1, 0, sqrt(2))
    let a = rt::asarray((vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let x00: f64 = x[[0, 0]];
    let x11: f64 = x[[1, 1]];
    let x22: f64 = x[[2, 2]];
    assert!((x00 - 1.0).abs() < 1e-12 && x11.abs() < 1e-12);
    assert!((x22 - 2.0_f64.sqrt()).abs() < 1e-12, "the funm fallback: {x22}");

    // the fallback on a NON-symmetric singular matrix (SciPy 1.18.1):
    // fmp([[1, 2], [1, 2]], 0.5) = [[1, 2], [1, 2]] / sqrt(3)
    let a2 = rt::asarray((vec![1.0, 2.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a2.view(), 0.5));
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let s = 1.0 / 3.0_f64.sqrt();
    for i in 0..2 {
        for j in 0..2 {
            let v: f64 = x[[i, j]];
            let e = [1.0, 2.0][j] * s;
            assert!((v - e).abs() < 1e-10, "the fallback on [[1, 2], [1, 2]]: [{i},{j}] = {v}, exp {e}");
        }
    }

    // p = 2.0 on the singular base: the integer dispatch is exact
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 2.0));
    let x2 = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let p22: f64 = x2[[2, 2]];
    let p11: f64 = x2[[1, 1]];
    assert!((p22 - 4.0).abs() < 1e-12 && p11.abs() < 1e-12);
}

#[test]
fn test_fractional_matrix_power_layout_and_stack() {
    let device = DeviceBLAS::default();
    let a_f = rt::asarray((vec![4.0, 0.0, 1.0, 9.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let a_c = rt::asarray((vec![4.0, 1.0, 0.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result_f: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a_f.view(), 0.5));
    let result_c: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a_c.view(), 0.5));
    let (lf, lc) = (result_f.into_real().unwrap(), result_c.into_real().unwrap());
    assert!(rt::allclose(lf.view(), lc.view(), Some(1e-13)), "the f/c layout parity");

    // the batch
    let stack = rt::asarray((vec![4.0, 0.0, 0.0, 9.0, 1.0, 0.0, 0.0, 4.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((stack.view(), 0.5));
    let xb = result.into_real().unwrap();
    assert_eq!(xb.shape(), &[2, 2, 2]);
    let b00: f64 = xb[[0, 0, 0]];
    let b11: f64 = xb[[1, 1, 1]];
    assert!((b00 - 2.0).abs() < 1e-12 && (b11 - 2.0).abs() < 1e-12);

    // a NON-symmetric real slice next to a complex one: the promoted slice 0
    // keeps its own entries (fmp 0.5 of [[1, 3], [1, 4]] is its sqrtm)
    let stack = rt::asarray((vec![1.0, 3.0, 1.0, 4.0, -4.0, 0.0, 0.0, 9.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((stack.view(), 0.5));
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("the batch must promote to complex"),
    };
    let expected = [[0.755928946018455, 1.133893419027682], [0.377964473009227, 1.889822365046138]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((z[[0, i, j]] - expected[i][j]).norm() < 1e-10, "promoted slice 0 [{i},{j}] = {}", z[[0, i, j]]);
        }
    }
}

#[test]
fn test_fractional_matrix_power_shortcut() {
    let device = DeviceBLAS::default();
    // a strictly triangular input skips ?GEES (T = A, no back transform);
    // SciPy 1.18.1: fmp([[4, 2], [0, 9]], 0.5) = [[2, 0.4], [0, 3]]
    let a = rt::asarray((vec![4.0, 2.0, 0.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let (x00, x11): (f64, f64) = (x[[0, 0]], x[[1, 1]]);
    assert!((x00 - 2.0).abs() < 1e-10 && (x11 - 3.0).abs() < 1e-10);
    let x01: f64 = x[[0, 1]];
    assert!((x01 - 0.4).abs() < 1e-10, "fmp shortcut [0,1] = {x01}");
    let x10: f64 = x[[1, 0]];
    assert!(x10.abs() < 1e-14);
}

#[test]
fn test_fractional_matrix_power_owned_inputs() {
    let device = DeviceBLAS::default();
    let mut a = rt::asarray((vec![4.0, 1.0, 1.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let a_snapshot = a.raw().clone();
    let result_view: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let _ = result_view.into_real().unwrap();
    assert_eq!(*a.raw(), a_snapshot, "a view input is not touched");

    let result_owned: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let l_owned = result_owned.into_real().unwrap();
    let result_mut: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view_mut(), 0.5));
    let l_mut = result_mut.into_real().unwrap();
    assert!(rt::allclose(l_owned.view(), l_mut.view(), Some(1e-13)), "owned vs mutable parity");
}

#[test]
fn test_fractional_matrix_power_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((empty.view(), 0.5));
    let x = result.into_real().unwrap();
    assert_eq!(x.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((empty_batch.view(), 0.5));
    let x = result.into_real().unwrap();
    assert_eq!(x.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}

#[test]
fn test_fractional_matrix_power_errors() {
    let device = DeviceBLAS::default();
    // the singular base with a negative power: no value exists
    let a = rt::asarray((vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let err = rt::linalg::fractional_matrix_power_f((a.view(), -0.5)).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

    // a non-square slice
    let a = rt::asarray((vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = rt::linalg::fractional_matrix_power_f((a.view(), 0.5)).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

    // a NaN power: an error, not a panic (SciPy raises too)
    let a = rt::asarray((vec![4.0, 1.0, 1.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = rt::linalg::fractional_matrix_power_f((a.view(), f64::NAN)).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
    let err = rt::linalg::fractional_matrix_power_f((a.view(), 1e300)).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
}

#[test]
fn test_fractional_matrix_power_result_conversions() {
    let device = DeviceBLAS::default();
    // the real branch
    let a = rt::asarray((vec![4.0, 0.0, 0.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((a.view(), 0.5));
    let x = result.clone().into_real().unwrap();
    let x00: f64 = x[[0, 0]];
    assert!((x00 - 2.0).abs() < 1e-12);
    let z = result.into_complex();
    let z00_re = z[[0, 0]].re;
    let z00_im = z[[0, 0]].im;
    assert!((z00_re - 2.0).abs() < 1e-12 && z00_im.abs() < 1e-12);

    // the complex branch
    let j_mat = rt::asarray((vec![0.0, 1.0, -1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::fractional_matrix_power((j_mat.view(), 0.5));
    assert!(result.clone().into_real().is_err(), "the complex arm has no real form");
    let _ = result.into_complex();
}
