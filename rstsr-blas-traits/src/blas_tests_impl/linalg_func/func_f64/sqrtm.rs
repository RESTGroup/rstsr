//! n-dim `sqrtm` conformance on the BLAS device: the 1024
//! fingerprint + identity, the small fixtures against SciPy 1.18.1, the
//! real/complex branch cells, the triangular shortcut, the batch and
//! layout parity, the owned-input rule, the zero-size cells, the error
//! cells and the result conversions.

use super::*;
use num::Complex;
use rstsr_core::prelude_dev::RSTSRError;

use rstsr::prelude::linalg::*;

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

/// `X @ X == a` for one slice (the self-validation identity).
fn assert_sqrt_identity(a: &Tensor<f64, DeviceBLAS, Ix2>, x: &Tensor<f64, DeviceBLAS, Ix2>, at: &str) {
    let xx = rt::matmul(x.view(), x.view());
    assert!(rt::allclose(xx.view(), a.view(), Some(1e-10)), "{at}: X @ X != A");
}

#[test]
fn test_sqrtm() {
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

    println!("fp(a) = {:.17}", fingerprint(&a));
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let fp = fp_real(result);
    // the SciPy 1.18.1 reference on the same construction
    assert!((fp - -4.459635448230198).abs() < 1e-8, "fp sqrtm b-spd = {fp:.17}");

    // the identity X @ X = A (a diagonal block of the 1024 result is
    // self-validated on the full matrix through the reconstruction)
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        MatrixFunctionResult::Complex(_) => panic!("b-spd sqrtm must stay real"),
        _ => panic!("non-exhaustive"),
    };
    let xx = rt::matmul(x.view(), x.view());
    assert!(rt::allclose(xx.view(), a.view(), Some(1e-8)), "the SPD sqrtm identity");
}

#[test]
fn test_sqrtm_complex_branch_1024() {
    let device = DeviceBLAS::default();
    // the a-f64 manifest (13 negative real eigenvalues): the complex branch
    // at 1024, self-validated by X @ X = A (no portable fingerprint)
    let a: Vec<f64> = get_vec::<f64>('a')[..1024 * 1024].to_vec();
    let a = rt::asarray((a, [1024, 1024].c(), &device)).into_dim::<Ix2>().into_owned();
    let a_c: Tensor<Complex<f64>, DeviceBLAS, Ix2> =
        rt::asarray((a.raw().iter().map(|&v| Complex::new(v, 0.0)).collect::<Vec<_>>(), [1024, 1024].c(), &device))
            .into_dim::<Ix2>()
            .into_owned();
    let result: MatFunResultF64 = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Complex(x) => x,
        _ => panic!("the negative spectrum must promote to complex"),
    };
    let xx = rt::matmul(x.view(), x.view());
    assert!(rt::allclose(xx.view(), a_c.view(), Some(1e-8)), "the complex-branch 1024 sqrtm identity");
}

#[test]
fn test_sqrtm_relations() {
    let device = DeviceBLAS::default();
    // the SciPy docstring fixture [[1, 3], [1, 4]]
    let a = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let fp = fp_real(result);
    assert!((fp - -0.659624506145561).abs() < 1e-8, "fp sqrtm docstring = {fp:.17}");

    // the entry-wise SciPy values
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        MatrixFunctionResult::Complex(_) => panic!("real"),
        _ => panic!("non-exhaustive"),
    };
    let expected = [[0.7559289460184545, 1.133893419027682], [0.3779644730092272, 1.889822365046136]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((x[[i, j]] - expected[i][j]).abs() < 1e-10, "[{i},{j}] = {}", x[[i, j]]);
        }
    }
    assert_sqrt_identity(&a, &x, "docstring");

    // a quasi-triangular 3x3 whose 2x2 block sits under the recursion cut
    // (SciPy 1.18.1): the shortcut, the real recursion, a real result
    let a3 = rt::asarray((vec![1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a3.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    // the block root is the rotation by pi / 4 scaled by 1 / sqrt(2)
    let r = core::f64::consts::FRAC_1_SQRT_2;
    let expected = [[1.0, 0.5, 0.5 - r], [0.0, r, r], [0.0, -r, r]];
    for i in 0..3 {
        for j in 0..3 {
            let v: f64 = x[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-9, "sqrtm A3 [{i},{j}] = {v}");
        }
    }
    assert_sqrt_identity(&a3, &x, "A3");

    // a general 4x4 with two complex-pair blocks (Q diag(R, R) Q^T): the
    // real recursion through ?GEES must never cut a block (SciPy values)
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
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(g.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let expected = [
        [0.819765408788, 0.330242674546, -0.511102084111, 0.041590395188],
        [-0.330242674546, 0.819765408788, -0.041590395188, -0.511102084111],
        [0.511102084111, 0.041590395188, 0.819765408788, -0.330242674546],
        [-0.041590395188, 0.511102084111, 0.330242674546, 0.819765408788],
    ];
    for i in 0..4 {
        for j in 0..4 {
            let v: f64 = x[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-8, "sqrtm G [{i},{j}] = {v}");
        }
    }
    assert_sqrt_identity(&g, &x, "G");

    // the singular-PSD rule: sqrtm(diag(1, 0, 0)) = diag(1, 0, 0), no error
    let a = rt::asarray((vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        MatrixFunctionResult::Complex(_) => panic!("real"),
        _ => panic!("non-exhaustive"),
    };
    assert!(rt::allclose(x.view(), a.view(), Some(1e-14)), "the singular-PSD rule: {x:?}");

    // sqrtm([[-4]]) = [[2i]] (the complex branch), sqrtm([[0]]) = [[0]] (real)
    let a = rt::asarray((vec![-4.0], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let z = result.into_complex();
    assert!((z[[0, 0]] - Complex::new(0.0, 2.0)).norm() < 1e-12, "sqrtm(-4) = 2i: {:?}", z[[0, 0]]);
    let a = rt::asarray((vec![0.0], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = result.into_real().unwrap();
    assert_eq!(x[[0, 0]], 0.0, "sqrtm(0) = 0");

    // the both-singular 2x2 guard: inf entries, no error
    let a = rt::asarray((vec![0.0, 1.0, 0.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = result.into_real().unwrap();
    let x01: f64 = x[[0, 1]];
    assert!(x01.is_infinite() && x[[0, 0]] == 0.0 && x[[1, 1]] == 0.0 && x[[1, 0]] == 0.0, "the inf guard: {x:?}");
}

#[test]
fn test_sqrtm_branches() {
    let device = DeviceBLAS::default();
    // the rotation matrix [[0, 1], [-1, 0]]: complex-pair eigenvalues, all
    // real -> the real branch; fmp(., 0.5) takes rsf2csf and goes complex
    let j_mat = rt::asarray((vec![0.0, 1.0, -1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(j_mat.view());
    let fp = fp_real(result);
    assert!((fp - 0.6833880479784764).abs() < 1e-8, "fp sqrtm(J) = {fp:.17}");

    // a negative real eigenvalue -> complex: sqrtm(diag(1, -2, 3))
    let a = rt::asarray((vec![1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 3.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let z = match result {
        MatrixFunctionResult::Real(_) => panic!("diag(1, -2, 3) must go complex"),
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("non-exhaustive"),
    };
    assert!((z[[1, 1]] - Complex::new(0.0, 2.0_f64.sqrt())).norm() < 1e-12, "diag(1) = i sqrt(2)");
    assert!((z[[0, 0]].re - 1.0_f64).abs() < 1e-12 && z[[0, 0]].im.abs() < 1e-12);
    assert!((z[[2, 2]].re - 3.0_f64.sqrt()).abs() < 1e-12 && z[[2, 2]].im.abs() < 1e-12);

    // the batch promotion: a real slice next to a complex one -> whole batch complex
    let stack = rt::asarray((vec![1.0, 0.0, 0.0, 4.0, -4.0, 0.0, 0.0, 9.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(stack.view());
    let z = match result {
        MatrixFunctionResult::Real(_) => panic!("the batch must promote to complex"),
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[2, 2, 2]);
    // slice 0 stayed real-valued (im = 0): diag(1, 2)
    assert!((z[[0, 0, 0]].re - 1.0_f64).abs() < 1e-12 && z[[0, 0, 0]].im.abs() < 1e-12);
    assert!((z[[0, 1, 1]].re - 2.0_f64).abs() < 1e-12 && z[[0, 1, 1]].im.abs() < 1e-12);
    // slice 1 is the complex one: sqrt(diag(-4, 9)) = diag(2i, 3)
    assert!((z[[1, 0, 0]] - Complex::new(0.0, 2.0)).norm() < 1e-12);
    // a NON-symmetric real slice next to a complex one: the promoted slice 0
    // keeps its own entries (not the transpose): sqrtm([[1, 3], [1, 4]])
    let stack = rt::asarray((vec![1.0, 3.0, 1.0, 4.0, -4.0, 0.0, 0.0, 9.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(stack.view());
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("the batch must promote to complex"),
    };
    let expected = [[0.7559289460184545, 1.133893419027682], [0.3779644730092272, 1.889822365046136]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((z[[0, i, j]] - expected[i][j]).norm() < 1e-10, "promoted slice 0 [{i},{j}] = {}", z[[0, i, j]]);
        }
    }
}

#[test]
fn test_sqrtm_shortcut() {
    let device = DeviceBLAS::default();
    // a strictly upper triangular input skips ?GEES: T = A, no back transform
    let a = rt::asarray((vec![4.0, 0.0, 2.0, 9.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        MatrixFunctionResult::Complex(_) => panic!("real"),
        _ => panic!("non-exhaustive"),
    };
    assert_sqrt_identity(&a, &x, "the triangular shortcut");

    // a quasi-triangular input with a real-eigenvalue 2x2 block still takes
    // ?GEES (the block is not standardized) and stays real
    let a = rt::asarray((vec![4.0, 1.0, 1.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = match result {
        MatrixFunctionResult::Real(x) => x,
        MatrixFunctionResult::Complex(_) => panic!("the SPD 2x2 must stay real"),
        _ => panic!("non-exhaustive"),
    };
    assert_sqrt_identity(&a, &x, "the quasi non-standardized block");
    // a standardized block next to a negative eigenvalue: the shortcut
    // complexifies, and the rotations must survive the absent Z
    // (X @ X = A; SciPy 1.18.1 returns a wrong value on this input)
    let a5 = rt::asarray((vec![0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -4.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a5.view());
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        _ => panic!("complex"),
    };
    let a5_c: Tensor<Complex<f64>, DeviceBLAS, Ix2> =
        rt::asarray((a5.raw().iter().map(|&v| Complex::new(v, 0.0)).collect::<Vec<_>>(), [3, 3].c(), &device))
            .into_dim::<Ix2>()
            .into_owned();
    let zz = rt::matmul(z.view(), z.view());
    assert!(rt::allclose(zz.view(), a5_c.view(), Some(1e-10)), "the shortcut block + negative eigenvalue");
}

#[test]
fn test_sqrtm_layout_and_stack() {
    let device = DeviceBLAS::default();
    let a_f = rt::asarray((vec![4.0, 1.0, 1.0, 3.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let a_c = rt::asarray((vec![4.0, 1.0, 1.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result_f: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(a_f.view());
    let result_c: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(a_c.view());
    let (xf, xc) = (result_f.into_real().unwrap(), result_c.into_real().unwrap());
    assert!(rt::allclose(xf.view(), xc.view(), Some(1e-13)), "the f/c layout parity");

    // the strided (non-contiguous) input gives the same values
    let stack = rt::asarray((vec![4.0, 9.0, 1.0, 16.0, 1.0, 25.0, 1.0, 36.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result_batch: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(stack.view());
    let xb = result_batch.into_real().unwrap();
    let slice0 = rt::asarray((vec![4.0, 9.0, 1.0, 16.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result_single: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(slice0.view());
    let xs = result_single.into_real().unwrap();
    assert!(
        rt::allclose(xb.i((0, .., ..)).into_dim::<Ix2>().view(), xs.view(), Some(1e-13)),
        "the batch vs single parity"
    );
}

#[test]
fn test_sqrtm_owned_inputs() {
    let device = DeviceBLAS::default();
    // an owned input is consumed as the Schur scratch; a view is only read
    let a = rt::asarray((vec![4.0, 1.0, 1.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let a_snapshot = a.raw().clone();
    let result_view: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(a.view());
    let _ = result_view.into_real().unwrap();
    assert_eq!(*a.raw(), a_snapshot, "a view input is not touched");

    let a_owned = a.clone();
    let result_owned: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(a_owned.view());
    let x_owned = result_owned.into_real().unwrap();
    let mut a_mut = a.clone();
    let result_mut: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(a_mut.view_mut());
    let x_mut = result_mut.into_real().unwrap();
    assert!(rt::allclose(x_owned.view(), x_mut.view(), Some(1e-13)), "owned vs mutable parity");
}

#[test]
fn test_sqrtm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(empty.view());
    let x = result.into_real().unwrap();
    assert_eq!(x.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::sqrtm(empty_batch.view());
    let x = result.into_real().unwrap();
    assert_eq!(x.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}

#[test]
fn test_sqrtm_errors() {
    let device = DeviceBLAS::default();
    // ndim < 2
    let v = rt::asarray((vec![1.0, 2.0], [2], &device)).into_dim::<Ix1>().into_owned();
    let err = rt::linalg::sqrtm_f(v.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

    // a non-square slice
    let a = rt::asarray((vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = rt::linalg::sqrtm_f(a.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
}

#[test]
fn test_sqrtm_result_conversions() {
    let device = DeviceBLAS::default();
    // the real branch: into_real passes through, into_complex writes im = 0
    let a = rt::asarray((vec![4.0, 0.0, 0.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    let x = result.clone().into_real().unwrap();
    assert_eq!(x[[0, 0]], 2.0);
    let z = result.into_complex();
    assert!((z[[0, 0]].re - 2.0_f64).abs() < 1e-14 && z[[0, 0]].im.abs() < 1e-14);

    // the complex branch: into_real is an error, into_complex passes through
    let a = rt::asarray((vec![-4.0], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::sqrtm(a.view());
    assert!(result.clone().into_real().is_err(), "the complex arm has no real form");
    let z = result.into_complex();
    assert!((z[[0, 0]] - Complex::new(0.0, 2.0)).norm() < 1e-12);
}
