//! n-dim `cosm` conformance on the BLAS device: the SciPy 1.18.1 fixtures
//! (the docstring 2x2, the rotation), the 1024 fingerprint, the closed forms and
//! identities, the batch / layout parity and the zero-size cells.

use super::*;
use rstsr_core::prelude_dev::RSTSRError;

/// The fingerprint of a row-major ravel of the result (the validator's
/// formula; the device tensors are built in the device order).
fn fp_cosm(x: &Tensor<f64, DeviceBLAS, Ix2>) -> f64 {
    fingerprint(&x.to_contig_f(RowMajor).unwrap().into_owned())
}

/// The general 5x5 fixture (the manifest `a` entries) and the identity.
fn fixture_5x5(device: &DeviceBLAS) -> (Tensor<f64, DeviceBLAS, Ix2>, Tensor<f64, DeviceBLAS, Ix2>) {
    let a = rt::asarray((get_vec::<f64>('a')[..25].to_vec(), [5, 5].c(), device)).into_dim::<Ix2>().into_owned();
    let mut eye = rt::zeros(([5, 5], device)).into_dim::<Ix2>().into_owned();
    {
        let mut e = eye.view_mut();
        for i in 0..5 {
            e[[i, i]] = 1.0;
        }
    }
    (a, eye)
}

#[test]
fn test_cosm() {
    let device = DeviceBLAS::default();
    // the SciPy docstring fixture [[1, 3], [1, 4]] (the matrix cosine (SciPy `cosm`: the real part
    // of one `expm(i A)` call))
    let a2 = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let got = rt::linalg::cosm(a2.view());
    let expected: [f64; 4] = [0.8229822452075919, -0.5888488876833866, -0.1962829625611288, 0.23413335752420542];
    for (k, &v) in expected.iter().enumerate() {
        let (i, j) = (k / 2, k % 2);
        assert!(
            (got[[i, j]] - v).abs() < 1e-9 * v.abs().max(1.0),
            "docstring [{},{}] = {} (want {})",
            i,
            j,
            got[[i, j]],
            v
        );
    }

    // the rotation by 0.7 (the re/im extraction on a non-trivial real result)
    let (c7, s7) = (0.7_f64.cos(), 0.7_f64.sin());
    let rot = rt::asarray((vec![c7, -s7, s7, c7], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let got = rt::linalg::cosm(rot.view());
    let expected: [f64; 4] = [0.8764571085989388, 0.4775723391725123, -0.4775723391725122, 0.8764571085989388];
    for (k, &v) in expected.iter().enumerate() {
        let (i, j) = (k / 2, k % 2);
        assert!((got[[i, j]] - v).abs() < 1e-12, "rotation [{},{}] = {} (want {})", i, j, got[[i, j]], v);
    }

    // the a-f64 manifest at 1024 (the assert is relative)
    let a = rt::asarray((get_vec::<f64>('a')[..1024 * 1024].to_vec(), [1024, 1024].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::cosm(a.view());
    let fp = fp_cosm(&got);
    let ref_fp = 97770753711322.94;
    assert!((fp - ref_fp).abs() < 1e-10 * ref_fp.abs(), "fp cosm a-f64 = {fp:.10e}");
}

#[test]
fn test_cosm_relations() {
    let device = DeviceBLAS::default();
    let (a5, eye5) = fixture_5x5(&device);
    // nilpotent 3-chain: the finite series cos(N) = I - N^2 / 2,
    // sin(N) = tan(N) = N
    let n3 = rt::asarray((vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let c = rt::linalg::cosm(n3.view());
    let mut want: Vec<f64> = vec![0.0; 9];
    for i in 0..3 {
        want[i * 3 + i] = 1.0;
    }
    want[2] = -0.5;
    let want = rt::asarray((want, [3, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    assert!(rt::allclose(c.view(), want.view(), Some(1e-13)), "cos(N) = I - N^2/2");

    // cos^2 + sin^2 = I on a general 5x5
    let c = rt::linalg::cosm(a5.view()).into_owned();
    let s = rt::linalg::sinm(a5.view()).into_owned();
    let cc = rt::matmul(c.view(), c.view()).into_owned();
    let ss = rt::matmul(s.view(), s.view()).into_owned();
    let resid = (&cc + &ss - &eye5).abs().max_all();
    assert!(resid < 1e-12, "cos^2 + sin^2 - I = {resid}");
}

#[test]
fn test_cosm_batch_and_layout() {
    let device = DeviceBLAS::default();
    // the logical matrix [[4, 1], [1.5, 3]] in both memory orders
    let a_f = rt::asarray((vec![4.0, 1.5, 1.0, 3.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let a_c = rt::asarray((vec![4.0, 1.0, 1.5, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let af = rt::linalg::cosm(a_f.view());
    let ac = rt::linalg::cosm(a_c.view());
    assert!(rt::allclose(af.view(), ac.view(), Some(1e-13)), "the f/c layout parity");

    // a batch of two against the single-slice values
    let stack = rt::asarray((vec![4.0, 9.0, 1.0, 16.0, 1.0, 25.0, 1.0, 36.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let eb = rt::linalg::cosm(stack.view()).into_owned();
    let slice0 = rt::asarray((vec![4.0, 9.0, 1.0, 16.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let es = rt::linalg::cosm(slice0.view());
    assert!(
        rt::allclose(eb.i((0, .., ..)).into_dim::<Ix2>().view(), es.view(), Some(1e-13)),
        "the batch vs single parity"
    );

    // a batch of three 1 x 1 slices against the scalar values (every slice:
    // a size-1 slice at a batch offset is trivially f-contiguous, so the
    // raw buffer must still be gathered from its offset)
    let s111 = rt::asarray((vec![2.0, 5.0, 9.0], [3, 1, 1].c(), &device)).into_dim::<Ix3>().into_owned();
    let e111 = rt::linalg::cosm(s111.view()).into_owned();
    for (k, v) in [2.0_f64, 5.0, 9.0].into_iter().enumerate() {
        let got = e111.i((k, .., ..)).into_dim::<Ix2>().into_owned();
        assert!((got[[0, 0]] - v.cos()).abs() < 1e-13, "cosm 1x1 batch[{k}] = {}", got[[0, 0]]);
    }
}

#[test]
fn test_cosm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::cosm(empty.view());
    assert_eq!(e.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let e = rt::linalg::cosm(empty_batch.view()).into_owned();
    assert_eq!(e.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}

#[test]
fn test_cosm_errors() {
    let device = DeviceBLAS::default();
    // ndim < 2
    let v = rt::asarray((vec![1.0, 2.0], [2], &device)).into_dim::<Ix1>().into_owned();
    let err = rt::linalg::cosm_f(v.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

    // a non-square slice
    let a = rt::asarray((vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = rt::linalg::cosm_f(a.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
}
