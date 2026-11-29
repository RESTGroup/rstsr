//! n-dim `sinhm` conformance on the BLAS device: the SciPy 1.18.1 fixtures
//! (the docstring 2x2, the rotation), the 1024 fingerprint, the closed forms and
//! identities, the batch / layout parity and the zero-size cells.

use super::*;


/// The fingerprint of a row-major ravel of the result (the validator's
/// formula; the device tensors are built in the device order).
fn fp_sinhm(x: &Tensor<f64, DeviceBLAS, Ix2>) -> f64 {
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
fn test_sinhm() {
    let device = DeviceBLAS::default();
    // the SciPy docstring fixture [[1, 3], [1, 4]] (the hyperbolic matrix sine (`0.5 (expm(A) - expm(-A))`))
    let a2 = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::sinhm(a2.view());
    let expected: [f64; 4] = [10.573006528262576, 39.288265938593526, 13.09608864619784, 49.861272466856114];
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
    let got = rt::linalg::sinhm(rot.view());
    let expected: [f64; 4] = [0.6729371295784043, -0.7849678615153595, 0.7849678615153595, 0.6729371295784043];
    for (k, &v) in expected.iter().enumerate() {
        let (i, j) = (k / 2, k % 2);
        assert!((got[[i, j]] - v).abs() < 1e-12, "rotation [{},{}] = {} (want {})", i, j, got[[i, j]], v);
    }

    // the a-f64 manifest at 1024 (the assert is relative)
    let a = rt::asarray((get_vec::<f64>('a')[..1024 * 1024].to_vec(), [1024, 1024].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::sinhm(a.view());
    let fp = fp_sinhm(&got);
    let ref_fp = -133207676670794.84;
    assert!((fp - ref_fp).abs() < 1e-10 * ref_fp.abs(), "fp sinhm a-f64 = {fp:.10e}");

}

#[test]
fn test_sinhm_relations() {
    let device = DeviceBLAS::default();
    let (a5, _eye5) = fixture_5x5(&device);
        // nilpotent 3-chain: sinh(N) = N
        let n3 = rt::asarray((vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [3, 3].c(), &device))
            .into_dim::<Ix2>()
            .into_owned();
        let s = rt::linalg::sinhm(n3.view());
        assert!(rt::allclose(s.view(), n3.view(), Some(1e-13)), "sinh(N) = N");

        // the odd identity sinh(-A) = -sinh(A)
        let s1 = rt::linalg::sinhm(a5.view()).into_owned();
        let s2 = rt::linalg::sinhm((-&a5).view()).into_owned();
        let resid = (&s1 + &s2).abs().max_all();
        assert!(resid < 1e-10, "sinh(-A) + sinh(A) = {resid}");
}

#[test]
fn test_sinhm_batch_and_layout() {
    let device = DeviceBLAS::default();
    // the logical matrix [[4, 1], [1.5, 3]] in both memory orders
    let a_f = rt::asarray((vec![4.0, 1.5, 1.0, 3.0], [2, 2].f(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let a_c = rt::asarray((vec![4.0, 1.0, 1.5, 3.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let af = rt::linalg::sinhm(a_f.view());
    let ac = rt::linalg::sinhm(a_c.view());
    assert!(rt::allclose(af.view(), ac.view(), Some(1e-13)), "the f/c layout parity");

    // a batch of two against the single-slice values
    let stack = rt::asarray((vec![4.0, 9.0, 1.0, 16.0, 1.0, 25.0, 1.0, 36.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let eb = rt::linalg::sinhm(stack.view()).into_owned();
    let slice0 = rt::asarray((vec![4.0, 9.0, 1.0, 16.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let es = rt::linalg::sinhm(slice0.view());
    assert!(
        rt::allclose(eb.i((0, .., ..)).into_dim::<Ix2>().view(), es.view(), Some(1e-13)),
        "the batch vs single parity"
    );
}

#[test]
fn test_sinhm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::sinhm(empty.view());
    assert_eq!(e.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> =
        rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let e = rt::linalg::sinhm(empty_batch.view()).into_owned();
    assert_eq!(e.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}
