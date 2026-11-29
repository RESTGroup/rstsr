//! n-dim `logm` conformance on the BLAS device.

use super::*;
use num::Complex;
use rstsr::prelude::linalg::*;
use rstsr_core::prelude_dev::RSTSRError;

/// The fingerprint of a real result; the variant must be `Real`.
/// The result of a real-input matrix function on this device.
type MatFunResultF64 = MatrixFunctionResult<Tensor<f64, DeviceBLAS, Ix2>, Tensor<Complex<f64>, DeviceBLAS, Ix2>>;

fn fp_real(result: MatFunResultF64) -> f64 {
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        MatrixFunctionResult::Complex(_) => panic!("expected the real branch"),
        _ => panic!("non-exhaustive"),
    };
    fingerprint(&x)
}

#[test]
fn test_logm() {
    let device = DeviceBLAS::default();
    // b-f64 made SPD (the schur-family fixture): diag|diag| + triu + triu.T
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
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let fp = fp_real(result);
    // the SciPy 1.18.1 reference on the same construction
    assert!((fp - -3.1371817220739686).abs() < 1e-8, "fp logm b-spd = {fp:.17}");
}

#[test]
fn test_logm_relations() {
    let device = DeviceBLAS::default();
    // the SciPy docstring fixture [[1, 3], [1, 4]]
    let a = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let fp = fp_real(result);
    assert!((fp - -1.217333263132545).abs() < 1e-8, "fp logm docstring = {fp:.17}");

    // the entry-wise SciPy values
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let expected = [[-1.02571087, 2.05142174], [0.68380725, 1.02571087]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((x[[i, j]] - expected[i][j]).abs() < 1e-7, "[{i},{j}] = {}", x[[i, j]]);
        }
    }

    // logm of the rotation [[0, 1], [-1, 0]]: complex pairs, all real -> real
    let j_mat = rt::asarray((vec![0.0, 1.0, -1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm_f(j_mat.view()).unwrap();
    println!("logm(J) variant is_real = {}", matches!(result, MatrixFunctionResult::Real(_)));
    let fp = fp_real(result);
    assert!((fp - 1.502386799672054).abs() < 1e-8, "fp logm(J) = {fp:.17}");

    // a quasi-triangular 3x3 with a 2x2 block (SciPy 1.18.1): real through
    // the complex kernel, the imaginary part collapses
    let a3 = rt::asarray((vec![1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a3.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    // log of the rotation block [[0, 1], [-1, 0]] is (pi / 2) * itself
    let (q, h) = (core::f64::consts::FRAC_PI_4, core::f64::consts::FRAC_PI_2);
    let expected = [[0.0, q, -q], [0.0, 0.0, h], [0.0, -h, 0.0]];
    for i in 0..3 {
        for j in 0..3 {
            let v: f64 = x[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-9, "logm A3 [{i},{j}] = {v}");
        }
    }

    // a general 4x4 with two complex-pair blocks: the block diagonal is
    // non-zero here, so the block entries must come from the complex kernel
    let g = rt::asarray((
        vec![
            0.3,
            0.5414430421965029,
            -0.8379676178272085,
            0.0681887346266898,
            -0.5414430421965027,
            0.3,
            -0.0681887346266899,
            -0.8379676178272086,
            0.8379676178272085,
            0.0681887346266901,
            0.3,
            -0.541443042196503,
            -0.0681887346266898,
            0.8379676178272086,
            0.5414430421965031,
            0.3,
        ],
        [4, 4].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(g.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let expected = [
        [0.043088848121, 0.69268948838, -1.072045100288, 0.087236543867],
        [-0.69268948838, 0.043088848121, -0.087236543867, -1.072045100288],
        [1.072045100288, 0.087236543867, 0.043088848121, -0.69268948838],
        [-0.087236543867, 1.072045100288, 0.69268948838, 0.043088848121],
    ];
    for i in 0..4 {
        for j in 0..4 {
            let v: f64 = x[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-8, "logm G [{i},{j}] = {v}");
        }
    }
}

#[test]
fn test_logm_branches() {
    let device = DeviceBLAS::default();
    // a negative real eigenvalue -> complex: logm(diag(1, -2, 3))
    let a = rt::asarray((vec![1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 3.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("diag(1, -2, 3) must go complex"),
    };
    let ln2 = 2.0_f64.ln();
    let ln3 = 3.0_f64.ln();
    assert!((z[[1, 1]] - Complex::new(ln2, core::f64::consts::PI)).norm() < 1e-12, "log(-2) = ln2 + i pi");
    let z00_re = z[[0, 0]].re;
    let z00_im = z[[0, 0]].im;
    assert!(z00_re.abs() < 1e-12 && z00_im.abs() < 1e-12);
    assert!((z[[2, 2]] - Complex::new(ln3, 0.0)).norm() < 1e-12);

    // the batch promotion: a real slice next to a complex one
    // a NON-symmetric real slice next to a complex one: the promoted slice 0
    // keeps its own entries: logm([[1, 3], [1, 4]])
    let stack = rt::asarray((vec![1.0, 3.0, 1.0, 4.0, -1.0, 0.0, 0.0, 1.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(stack.view());
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("the batch must promote to complex"),
    };
    let expected = [[-1.02571087, 2.05142174], [0.68380725, 1.02571087]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((z[[0, i, j]] - expected[i][j]).norm() < 1e-7, "promoted slice 0 [{i},{j}] = {}", z[[0, i, j]]);
        }
    }

    // the batch promotion: a real slice next to a complex one
    let stack = rt::asarray((vec![4.0, 0.0, 0.0, 9.0, 1.0, 0.0, 0.0, -2.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(stack.view());
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("the batch must promote to complex"),
    };
    assert_eq!(z.shape(), &[2, 2, 2]);
    assert!((z[[0, 0, 0]] - Complex::new(4.0_f64.ln(), 0.0)).norm() < 1e-12);
    assert!((z[[0, 1, 1]] - Complex::new(9.0_f64.ln(), 0.0)).norm() < 1e-12);
}

#[test]
fn test_logm_shortcut() {
    let device = DeviceBLAS::default();
    // the triangular shortcut: logm([[1, 1], [0, -1]]) is complex
    let a = rt::asarray((vec![1.0, 0.0, 1.0, -1.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let l = result.into_complex();
    let expect = rt::asarray((
        vec![
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, -core::f64::consts::PI / 2.0),
            Complex::new(0.0, core::f64::consts::PI),
        ],
        [2, 2].f(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    assert!(rt::allclose(l.view(), expect.view(), Some(1e-12)), "logm triangular negative: {l:?}");

    // a strictly triangular positive input stays real
    let a = rt::asarray((vec![1.0, 0.0, 2.0, 4.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let l = result.into_real().unwrap();
    let l00: f64 = l[[0, 0]];
    let l11: f64 = l[[1, 1]];
    let l01: f64 = l[[0, 1]];
    assert!(l00.abs() < 1e-12 && (l11 - 4.0_f64.ln()).abs() < 1e-12);
    // t12 (log l2 - log l1) / (l2 - l1) = 2 ln4 / 3
    assert!((l01 - 2.0_f64 * 4.0_f64.ln() / 3.0).abs() < 1e-12, "the superdiagonal divided difference");
}

#[test]
fn test_logm_layout_and_stack() {
    let device = DeviceBLAS::default();
    let a_f = rt::asarray((vec![4.0, 0.0, 1.0, 9.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let a_c = rt::asarray((vec![4.0, 1.0, 0.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result_f: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(a_f.view());
    let result_c: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(a_c.view());
    let (lf, lc) = (result_f.into_real().unwrap(), result_c.into_real().unwrap());
    assert!(rt::allclose(lf.view(), lc.view(), Some(1e-13)), "the f/c layout parity");
}

#[test]
fn test_logm_owned_inputs() {
    let device = DeviceBLAS::default();
    let mut a = rt::asarray((vec![4.0, 1.0, 1.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let a_snapshot = a.raw().clone();
    let result_view: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(a.view());
    let _ = result_view.into_real().unwrap();
    assert_eq!(*a.raw(), a_snapshot, "a view input is not touched");

    let result_owned: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(a.view());
    let l_owned = result_owned.into_real().unwrap();
    let result_mut: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(a.view_mut());
    let l_mut = result_mut.into_real().unwrap();
    assert!(rt::allclose(l_owned.view(), l_mut.view(), Some(1e-13)), "owned vs mutable parity");
}

#[test]
fn test_logm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(empty.view());
    let x = result.into_real().unwrap();
    assert_eq!(x.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::logm(empty_batch.view());
    let x = result.into_real().unwrap();
    assert_eq!(x.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}

#[test]
fn test_logm_errors() {
    let device = DeviceBLAS::default();
    // a singular matrix: no logarithm exists
    let a = rt::asarray((vec![1.0, 0.0, 1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = rt::linalg::logm_f(a.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

    // a non-square slice
    let a = rt::asarray((vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = rt::linalg::logm_f(a.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
}

#[test]
fn test_logm_result_conversions() {
    let device = DeviceBLAS::default();
    // the real branch
    let a = rt::asarray((vec![4.0, 0.0, 0.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    let x = result.clone().into_real().unwrap();
    let x00 = x[[0, 0]];
    let x11 = x[[1, 1]];
    assert!((x00 - 4.0_f64.ln()).abs() < 1e-12 && (x11 - 9.0_f64.ln()).abs() < 1e-12);
    let z = result.into_complex();
    assert!((z[[0, 0]].re - 4.0_f64.ln()).abs() < 1e-12 && z[[0, 0]].im.abs() < 1e-12);

    // the complex branch: into_real is an error
    let a = rt::asarray((vec![-1.0], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a.view());
    assert!(result.clone().into_real().is_err(), "the complex arm has no real form");
    let z = result.into_complex();
    assert!((z[[0, 0]] - Complex::new(0.0, core::f64::consts::PI)).norm() < 1e-12);
}
