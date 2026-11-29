//! n-dim `funm` conformance on the BLAS device.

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
fn test_funm() {
    let device = DeviceBLAS::default();
    // sym(a-f64[..25]) + 10 I: a positive-spectrum 5x5, exp is real
    let a25: Vec<f64> = get_vec::<f64>('a')[..25].to_vec();
    let mut buf = vec![0.0_f64; 25];
    for i in 0..5 {
        for j in 0..5 {
            buf[i * 5 + j] = (a25[i * 5 + j] + a25[j * 5 + i]) / 2.0;
        }
        buf[i * 5 + i] += 10.0;
    }
    let a = rt::asarray((buf, [5, 5].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &Complex<f64>| x.exp()));
    let fp = fp_real(result);
    // the SciPy 1.18.1 reference on the same construction
    assert!((fp - 242475.25420343573).abs() < 1e-6, "fp funm(M5, exp) = {fp:.17}");

    // the x^2 identity: the Parlett recurrence reproduces A @ A
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &Complex<f64>| x * x));
    let f = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let aa = rt::matmul(a.view(), a.view());
    assert!(rt::allclose(f.view(), aa.view(), Some(1e-9)), "funm x^2 = a@a");
}

#[test]
fn test_funm_relations() {
    let device = DeviceBLAS::default();
    // the docstring fixture: x^2 gives the exact square [[4, 15], [5, 19]]
    let a = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &Complex<f64>| x * x));
    let fp = fp_real(result.clone());
    if let MatrixFunctionResult::Real(x) = &result {
        println!("funm(A2, x^2) = {:?}", x.raw());
    }
    assert!((fp - -8.786057030122084).abs() < 1e-8, "fp funm(A2, x^2) = {fp:.17}");
    let f = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let expected = [[4.0, 15.0], [5.0, 19.0]];
    for i in 0..2 {
        for j in 0..2 {
            let v: f64 = f[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-10, "[{i},{j}] = {v}");
        }
    }

    // the exp of the triangular [[1, 3], [0, 4]]: [[e, e^4 - e], [0, e^4]]
    let t_mat = rt::asarray((vec![1.0, 3.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((t_mat.view(), |x: &Complex<f64>| x.exp()));
    let f = match &result {
        MatrixFunctionResult::Real(x) => x,
        other => {
            println!("DBG tri exp not-real: {other:?}");
            panic!("real");
        },
    };
    let e1 = 1.0_f64.exp();
    let e4 = 4.0_f64.exp();
    let expected = [[e1, e4 - e1], [0.0, e4]];
    for i in 0..2 {
        for j in 0..2 {
            let v: f64 = f[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-10, "[{i},{j}] = {v}");
        }
    }

    // the documented Parlett inaccuracy: funm([[1, 1], [0, 1]], exp) keeps
    // the diagonal value on the superdiagonal (SciPy's own wrong value)
    let defective = rt::asarray((vec![1.0, 1.0, 0.0, 1.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((defective.view(), |x: &Complex<f64>| x.exp()));
    let f = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("real"),
    };
    let e = 1.0_f64.exp();
    let f00: f64 = f[[0, 0]];
    let f11: f64 = f[[1, 1]];
    let f01: f64 = f[[0, 1]];
    assert!((f00 - e).abs() < 1e-12 && (f11 - e).abs() < 1e-12);
    assert!(f01.abs() < 1e-8, "the documented wrong value: {f01}");
}

#[test]
fn test_funm_branches() {
    let device = DeviceBLAS::default();
    // a real input with a real-valued function stays real; x^2 of the
    // rotation J (J^2 = -I) is real, and so is the odd function sin(J)
    let j_mat = rt::asarray((vec![0.0, 1.0, -1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((j_mat.view(), |x: &Complex<f64>| x.sin()));
    let f = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("sin(J) is real: the odd function of the 90-degree rotation"),
    };
    // J^2 = -I, so sin(J) = J * sum(1 / (2k + 1)!) = sinh(1) * J (SciPy agrees)
    let s1 = 1.0_f64.sinh();
    let expected = [[0.0, s1], [-s1, 0.0]];
    for i in 0..2 {
        for j in 0..2 {
            let v: f64 = f[[i, j]];
            assert!((v - expected[i][j]).abs() < 1e-12, "[{i},{j}] = {v}");
        }
    }

    // cos(J) = cosh(1) I: the even function again real
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((j_mat.view(), |x: &Complex<f64>| x.cos()));
    let f = match result {
        MatrixFunctionResult::Real(x) => x,
        _ => panic!("cos(J) is real"),
    };
    let c1 = 1.0_f64.cosh();
    let f00: f64 = f[[0, 0]];
    let f11: f64 = f[[1, 1]];
    assert!((f00 - c1).abs() < 1e-12 && (f11 - c1).abs() < 1e-12);
}

#[test]
fn test_funm_shortcut() {
    let device = DeviceBLAS::default();
    // a strictly triangular input skips ?GEES (T = A, no back transform);
    // SciPy 1.18.1: funm([[4, 2], [0, 9]], exp)
    let a = rt::asarray((vec![4.0, 2.0, 0.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &Complex<f64>| x.exp()));
    let f = match result {
        MatrixFunctionResult::Real(f) => f,
        _ => panic!("real"),
    };
    let f00: f64 = f[[0, 0]];
    let f01: f64 = f[[0, 1]];
    let f11: f64 = f[[1, 1]];
    assert!((f00 - 54.598150033144236).abs() < 1e-9, "f00 = {f00}");
    assert!((f01 - 3219.3943110168957).abs() < 1e-7, "f01 = {f01}");
    assert!((f11 - 8103.083927575384).abs() < 1e-8, "f11 = {f11}");
    let f10: f64 = f[[1, 0]];
    assert!(f10.abs() < 1e-9, "f10 = {f10}");
}

#[test]
fn test_funm_layout_and_stack() {
    let device = DeviceBLAS::default();
    let a_f = rt::asarray((vec![1.0, 0.0, 2.0, 4.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let a_c = rt::asarray((vec![1.0, 2.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result_f: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a_f.view(), |x: &Complex<f64>| x.exp()));
    let result_c: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a_c.view(), |x: &Complex<f64>| x.exp()));
    let (ff, fc) = (result_f.into_real().unwrap(), result_c.into_real().unwrap());
    assert!(rt::allclose(ff.view(), fc.view(), Some(1e-13)), "the f/c layout parity");

    // the batch with one slice whose function is genuinely complex-valued
    // promotes the whole stack: sqrt of diag(-4, 9) = diag(2i, 3)
    let stack = rt::asarray((vec![1.0, 0.0, 0.0, 2.0, -4.0, 0.0, 0.0, 9.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((stack.view(), |x: &Complex<f64>| x.sqrt()));
    let z = match result {
        MatrixFunctionResult::Complex(z) => z,
        MatrixFunctionResult::Real(_) => panic!("the batch must promote to complex"),
        _ => panic!("non-exhaustive"),
    };
    assert_eq!(z.shape(), &[2, 2, 2]);
    // slice 0 carries its real answer with im = 0
    assert!((z[[0, 0, 0]] - Complex::new(1.0, 0.0)).norm() < 1e-12);
    assert!((z[[0, 1, 1]] - Complex::new(2.0_f64.sqrt(), 0.0)).norm() < 1e-12);
    // slice 1 is the complex one: sqrt(diag(-4, 9)) = diag(2i, 3)
    assert!((z[[1, 0, 0]] - Complex::new(0.0, 2.0)).norm() < 1e-12);
    assert!((z[[1, 1, 1]] - Complex::new(3.0, 0.0)).norm() < 1e-12);

    // a NON-symmetric real slice next to a complex one: slice 0 keeps its
    // own entries (sqrt of [[1, 3], [1, 4]] = sqrtm of it)
    let stack = rt::asarray((vec![1.0, 3.0, 1.0, 4.0, -4.0, 0.0, 0.0, 9.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((stack.view(), |x: &Complex<f64>| x.sqrt()));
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
fn test_funm_owned_inputs() {
    let device = DeviceBLAS::default();
    let mut a = rt::asarray((vec![4.0, 1.0, 1.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let a_snapshot = a.raw().clone();
    let result_view: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &Complex<f64>| x.exp()));
    let _ = result_view.into_real().unwrap();
    assert_eq!(*a.raw(), a_snapshot, "a view input is not touched");

    let result_owned: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &Complex<f64>| x.exp()));
    let f_owned = result_owned.into_real().unwrap();
    let result_mut: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view_mut(), |x: &Complex<f64>| x.exp()));
    let f_mut = result_mut.into_real().unwrap();
    assert!(rt::allclose(f_owned.view(), f_mut.view(), Some(1e-13)), "owned vs mutable parity");
}

#[test]
fn test_funm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((empty.view(), |x: &Complex<f64>| x.exp()));
    let x = result.into_real().unwrap();
    assert_eq!(x.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((empty_batch.view(), |x: &Complex<f64>| x.exp()));
    let x = result.into_real().unwrap();
    assert_eq!(x.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}

#[test]
fn test_funm_errors() {
    let device = DeviceBLAS::default();
    // ndim < 2
    let v = rt::asarray((vec![1.0, 2.0], [2], &device)).into_dim::<Ix1>().into_owned();
    let err = rt::linalg::funm_f((v.view(), |x: &Complex<f64>| *x)).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

    // a non-square slice
    let a = rt::asarray((vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = rt::linalg::funm_f((a.view(), |x: &Complex<f64>| *x)).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
}

#[test]
fn test_funm_result_conversions() {
    let device = DeviceBLAS::default();
    // the real branch
    let a = rt::asarray((vec![1.0, 0.0, 2.0, 4.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a.view(), |x: &Complex<f64>| x.exp()));
    let x = result.clone().into_real().unwrap();
    let x00: f64 = x[[0, 0]];
    assert!((x00 - 1.0_f64.exp()).abs() < 1e-12);
    let z = result.into_complex();
    let z00_re = z[[0, 0]].re;
    let z00_im = z[[0, 0]].im;
    assert!((z00_re - 1.0_f64.exp()).abs() < 1e-12 && z00_im.abs() < 1e-12);

    // a genuinely complex-valued result: a function with complex
    // coefficients breaks the conjugate symmetry of the eigenpairs
    // f(J) = (1 + i) J
    let j_mat = rt::asarray((vec![0.0, 1.0, -1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((j_mat.view(), |x: &Complex<f64>| x * Complex::new(1.0, 1.0)));
    assert!(result.clone().into_real().is_err(), "the complex-coefficient funm stays complex");
    let z = result.into_complex();
    let s1 = 1.0_f64.sinh();
    // (1 + i) J = [[(1+i)*0, (1+i)*1], [(1+i)*(-1), (1+i)*0]]
    assert!((z[[0, 1]] - Complex::new(1.0, 1.0)).norm() < 1e-12);
    assert!((z[[1, 0]] - Complex::new(-1.0, -1.0)).norm() < 1e-12);
    assert!(z[[0, 0]].norm() < 1e-12 && z[[1, 1]].norm() < 1e-12);
    let _ = s1;

    // exp(J) is real-valued ((cos 1) I + (sin 1) J): the funm collapses it
    let result: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((j_mat.view(), |x: &Complex<f64>| x.exp()));
    let f = result.into_real().unwrap();
    let c1 = 1.0_f64.cos();
    let s1 = 1.0_f64.sin();
    let f00: f64 = f[[0, 0]];
    let f01: f64 = f[[0, 1]];
    let f10: f64 = f[[1, 0]];
    let f11: f64 = f[[1, 1]];
    assert!((f00 - c1).abs() < 1e-12 && (f11 - c1).abs() < 1e-12);
    assert!((f01 - s1).abs() < 1e-12 && (f10 + s1).abs() < 1e-12);
}
