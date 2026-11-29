//! n-dim `sinm` conformance on the BLAS device: the SciPy 1.18.1 fixtures
//! (the docstring 2x2, the rotation), the 1024 fingerprint, the closed forms and
//! identities, the batch / layout parity and the zero-size cells.

use super::*;


/// The fingerprint of a row-major ravel of the result (the validator's
/// formula; the device tensors are built in the device order).
fn fp_sinm(x: &Tensor<f64, DeviceBLAS, Ix2>) -> f64 {
    fingerprint(&x.to_contig_f(RowMajor).unwrap().into_owned())
}



/// The general 5x5 fixture (the manifest `a` entries) and the identity.
fn fixture_5x5(device: &DeviceBLAS) -> (Tensor<f64, DeviceBLAS, Ix2>, Tensor<f64, DeviceBLAS, Ix2>) {
    let a = rt::asarray((get_vec::<f64>('a')[..25].to_vec(), [5, 5].c(), device))
        .into_dim::<Ix2>()
        .into_owned();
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
fn test_sinm() {
    let device = DeviceBLAS::default();
    // the SciPy docstring fixture [[1, 3], [1, 4]] (the matrix sine (SciPy `sinm`: the imaginary part of one `expm(i A)` call))
    let a2 = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::sinm(a2.view());
    let expected: [f64; 4] = [-0.0007137323240958162, -0.7882614613513468, -0.26275382045044887, -0.7889751936754424];
    for (k, &v) in expected.iter().enumerate() {
        let (i, j) = (k / 2, k % 2);
        assert!(
            (got[[i, j]] - v).abs() < 1e-9 * v.abs().max(1.0),
            "docstring [{},{}] = {} (want {})",
            i, j, got[[i, j]], v
        );
    }

    // the rotation by 0.7 (the re/im extraction on a non-trivial real result)
    let (c7, s7) = (0.7_f64.cos(), 0.7_f64.sin());
    let rot = rt::asarray((vec![c7, -s7, s7, c7], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::sinm(rot.view());
    let expected: [f64; 4] = [0.8411451439160644, -0.4976212186035516, 0.4976212186035515, 0.8411451439160644];
    for (k, &v) in expected.iter().enumerate() {
        let (i, j) = (k / 2, k % 2);
        assert!((got[[i, j]] - v).abs() < 1e-12, "rotation [{},{}] = {} (want {})", i, j, got[[i, j]], v);
    }

    // the a-f64 manifest at 1024 (the assert is relative)
    let a = rt::asarray((get_vec::<f64>('a')[..1024 * 1024].to_vec(), [1024, 1024].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::sinm(a.view());
    let fp = fp_sinm(&got);
    let ref_fp = 167867125092951.2;
    assert!((fp - ref_fp).abs() < 1e-10 * ref_fp.abs(), "fp sinm a-f64 = {fp:.10e}");

}

#[test]
fn test_sinm_relations() {
    let device = DeviceBLAS::default();
    let (a5, _eye5) = fixture_5x5(&device);
        // nilpotent 3-chain: sin(N) = N
        let n3 = rt::asarray((vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [3, 3].c(), &device))
            .into_dim::<Ix2>()
            .into_owned();
        let s = rt::linalg::sinm(n3.view());
        assert!(rt::allclose(s.view(), n3.view(), Some(1e-13)), "sin(N) = N");

        // the odd identity sin(-A) = -sin(A)
        let s1 = rt::linalg::sinm(a5.view()).into_owned();
        let s2 = rt::linalg::sinm((-&a5).view()).into_owned();
        let resid = (&s1 + &s2).abs().max_all();
        assert!(resid < 1e-12, "sin(-A) + sin(A) = {resid}");
}

#[test]
fn test_sinm_batch_and_layout() {
    let device = DeviceBLAS::default();
    // the logical matrix [[4, 1], [1.5, 3]] in both memory orders
    let a_f = rt::asarray((vec![4.0, 1.5, 1.0, 3.0], [2, 2].f(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let a_c = rt::asarray((vec![4.0, 1.0, 1.5, 3.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let af = rt::linalg::sinm(a_f.view());
    let ac = rt::linalg::sinm(a_c.view());
    assert!(rt::allclose(af.view(), ac.view(), Some(1e-13)), "the f/c layout parity");

    // a batch of two against the single-slice values
    let stack = rt::asarray((vec![4.0, 9.0, 1.0, 16.0, 1.0, 25.0, 1.0, 36.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let eb = rt::linalg::sinm(stack.view()).into_owned();
    let slice0 = rt::asarray((vec![4.0, 9.0, 1.0, 16.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let es = rt::linalg::sinm(slice0.view());
    assert!(
        rt::allclose(eb.i((0, .., ..)).into_dim::<Ix2>().view(), es.view(), Some(1e-13)),
        "the batch vs single parity"
    );
}

#[test]
fn test_sinm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::sinm(empty.view());
    assert_eq!(e.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> =
        rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let e = rt::linalg::sinm(empty_batch.view()).into_owned();
    assert_eq!(e.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}
