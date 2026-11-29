//! n-dim `tanhm` conformance on the BLAS device: the SciPy 1.18.1 fixtures
//! (the docstring 2x2, the rotation), the closed forms and
//! identities, the batch / layout parity and the zero-size cells.

use super::*;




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
fn test_tanhm() {
    let device = DeviceBLAS::default();
    // the SciPy docstring fixture [[1, 3], [1, 4]] (the hyperbolic matrix tangent (`solve(coshm, sinhm)`))
    let a2 = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::tanhm(a2.view());
    let expected: [f64; 4] = [0.3428582020052009, 0.5198792564822895, 0.17329308549409497, 0.8627374584874848];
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
    let got = rt::linalg::tanhm(rot.view());
    let expected: [f64; 4] = [0.8162614372802152, -0.3563259839414074, 0.35632598394140763, 0.8162614372802152];
    for (k, &v) in expected.iter().enumerate() {
        let (i, j) = (k / 2, k % 2);
        assert!((got[[i, j]] - v).abs() < 1e-12, "rotation [{},{}] = {} (want {})", i, j, got[[i, j]], v);
    }

    // no 1024 cell: tanhm(A) at this norm is pole-ill-conditioned (SciPy
    // warns rcond ~ 1e-19; a 1e-15 input perturbation moves the value by
    // ~100%), so the 1024 value is not portable; the identities carry the
    // correctness here

}

#[test]
fn test_tanhm_relations() {
    let device = DeviceBLAS::default();
    let (a5, _eye5) = fixture_5x5(&device);
        // nilpotent 3-chain: tanh(N) = N
        let n3 = rt::asarray((vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [3, 3].c(), &device))
            .into_dim::<Ix2>()
            .into_owned();
        let t = rt::linalg::tanhm(n3.view());
        assert!(rt::allclose(t.view(), n3.view(), Some(1e-12)), "tanh(N) = N");

        // tanh = sinh * inv(cosh) on a general 5x5
        let ch = rt::linalg::coshm(a5.view()).into_owned();
        let sh = rt::linalg::sinhm(a5.view()).into_owned();
        let t = rt::linalg::tanhm(a5.view()).into_owned();
        let chi = rt::linalg::inv(ch.view()).into_owned();
        let t2 = rt::matmul(sh.view(), chi.view()).into_owned();
        let resid = (&t - &t2).abs().max_all();
        assert!(resid < 1e-11, "tanh - sinh/cosh = {resid}");
}

#[test]
fn test_tanhm_batch_and_layout() {
    let device = DeviceBLAS::default();
    // the logical matrix [[4, 1], [1.5, 3]] in both memory orders
    let a_f = rt::asarray((vec![4.0, 1.5, 1.0, 3.0], [2, 2].f(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let a_c = rt::asarray((vec![4.0, 1.0, 1.5, 3.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let af = rt::linalg::tanhm(a_f.view());
    let ac = rt::linalg::tanhm(a_c.view());
    assert!(rt::allclose(af.view(), ac.view(), Some(1e-13)), "the f/c layout parity");

    // a batch of two against the single-slice values
    let stack = rt::asarray((vec![4.0, 9.0, 1.0, 16.0, 1.0, 25.0, 1.0, 36.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let eb = rt::linalg::tanhm(stack.view()).into_owned();
    let slice0 = rt::asarray((vec![4.0, 9.0, 1.0, 16.0], [2, 2].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let es = rt::linalg::tanhm(slice0.view());
    assert!(
        rt::allclose(eb.i((0, .., ..)).into_dim::<Ix2>().view(), es.view(), Some(1e-13)),
        "the batch vs single parity"
    );
}

#[test]
fn test_tanhm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::tanhm(empty.view());
    assert_eq!(e.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> =
        rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let e = rt::linalg::tanhm(empty_batch.view()).into_owned();
    assert_eq!(e.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}
