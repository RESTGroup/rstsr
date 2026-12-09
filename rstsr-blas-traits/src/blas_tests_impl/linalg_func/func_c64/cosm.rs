//! n-dim `cosm` conformance on the BLAS device for the complex dtype: the
//! SciPy 1.18.1 fixtures (the 1x1 entry-wise table, the Hermitian 3x3), the
//! 128 fingerprint, the closed forms and identities, the batch / layout
//! parity and the zero-size cells. A complex input stays complex, as in SciPy.

use super::*;

/// The fingerprint of a row-major ravel of the result.
fn fp_cosm(x: &Tensor<c64, DeviceBLAS, Ix2>) -> c64 {
    fingerprint(&x.to_contig_f(RowMajor).unwrap().into_owned())
}

/// The general 5x5 fixture (the manifest `a` entries) and the identity.
fn fixture_5x5(device: &DeviceBLAS) -> (Tensor<c64, DeviceBLAS, Ix2>, Tensor<c64, DeviceBLAS, Ix2>) {
    let a = rt::asarray((get_vec::<c64>('a')[..25].to_vec(), [5, 5].c(), device)).into_dim::<Ix2>().into_owned();
    let mut eye = rt::zeros(([5, 5], device)).into_dim::<Ix2>().into_owned();
    {
        let mut e = eye.view_mut();
        for i in 0..5 {
            e[[i, i]] = c64::new(1.0, 0.0);
        }
    }
    (a, eye)
}

#[test]
fn test_cosm() {
    let device = DeviceBLAS::default();
    // the 1 x 1 entry-wise table (the scalar branch)
    let z = rt::asarray((vec![c64::new(2.0, 1.0)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let got = rt::linalg::cosm(z.view());
    let want = c64::new(-0.64214812471552, -1.0686074213827783);
    assert!((got[[0, 0]] - want).norm() < 1e-13, "1x1 = {}", got[[0, 0]]);

    // the Hermitian + 3I fixture from the manifest `a` entries
    let av = get_vec::<c64>('a')[..9].to_vec();
    let mut sym3 = vec![c64::new(0.0, 0.0); 9];
    for j in 0..3 {
        for i in 0..3 {
            sym3[i * 3 + j] = av[i * 3 + j] + av[j * 3 + i].conj();
        }
    }
    for k in 0..3 {
        sym3[k * 3 + k] += c64::new(3.0, 0.0);
    }
    let sym3 = rt::asarray((sym3, [3, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    let got = rt::linalg::cosm(sym3.view());
    let fp = fp_cosm(&got);
    let ref_fp = c64::new(1.2328158344765785, -0.0006069762511756605);
    assert!((fp - ref_fp).norm() < 1e-6 * ref_fp.norm(), "fp cosm sym3 = {fp:?}");

    // the a-c64 manifest at 128 (the assert is relative)
    let a = rt::asarray((leading_block(&get_vec::<c64>('a'), 128, 1024), [128, 128].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::cosm(a.view());
    let fp = fp_cosm(&got);
    let ref_fp = c64::new(-2.555511322985538e6, -7.021960927576802e6);
    assert!((fp - ref_fp).norm() < 1e-10 * ref_fp.norm(), "fp cosm a-c64 = {fp:?}");
}

#[test]
fn test_cosm_relations() {
    let device = DeviceBLAS::default();
    let (a5, eye5) = fixture_5x5(&device);
    // nilpotent 3-chain: cos(N) = I - N^2 / 2
    let mut nv = vec![c64::new(0.0, 0.0); 9];
    nv[1] = c64::new(1.0, 0.0);
    nv[5] = c64::new(1.0, 0.0);
    let n3 = rt::asarray((nv, [3, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    let c = rt::linalg::cosm(n3.view());
    let mut want = vec![c64::new(0.0, 0.0); 9];
    for i in 0..3 {
        want[i * 3 + i] = c64::new(1.0, 0.0);
    }
    want[2] = c64::new(-0.5, 0.0);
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
    // the logical matrix [[4+i, 1-i], [1+0.5i, 3+2i]] in both memory orders
    let a_f = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, 0.5), c64::new(1.0, -1.0), c64::new(3.0, 2.0)],
        [2, 2].f(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let a_c = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, -1.0), c64::new(1.0, 0.5), c64::new(3.0, 2.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let af = rt::linalg::cosm(a_f.view());
    let ac = rt::linalg::cosm(a_c.view());
    assert!(rt::allclose(af.view(), ac.view(), Some(1e-13)), "the f/c layout parity");

    // a batch of two against the single-slice values
    let stack = rt::asarray((
        vec![
            c64::new(4.0, 1.0),
            c64::new(9.0, 0.0),
            c64::new(1.0, 0.0),
            c64::new(16.0, -2.0),
            c64::new(1.0, 0.0),
            c64::new(25.0, 1.0),
            c64::new(1.0, 1.0),
            c64::new(36.0, 0.0),
        ],
        [2, 2, 2].c(),
        &device,
    ))
    .into_dim::<Ix3>()
    .into_owned();
    let eb = rt::linalg::cosm(stack.view()).into_owned();
    let slice0 = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(9.0, 0.0), c64::new(1.0, 0.0), c64::new(16.0, -2.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let es = rt::linalg::cosm(slice0.view());
    assert!(
        rt::allclose(eb.i((0, .., ..)).into_dim::<Ix2>().view(), es.view(), Some(1e-13)),
        "the batch vs single parity"
    );

    // a batch of three 1 x 1 slices against the scalar values (every slice:
    // a size-1 slice at a batch offset is trivially f-contiguous, so the
    // raw buffer must still be gathered from its offset)
    let s111 = rt::asarray((vec![c64::new(2.0, 1.0), c64::new(5.0, 0.0), c64::new(9.0, -2.0)], [3, 1, 1].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let e111 = rt::linalg::cosm(s111.view()).into_owned();
    for (k, v) in [c64::new(2.0, 1.0), c64::new(5.0, 0.0), c64::new(9.0, -2.0)].into_iter().enumerate() {
        let got = e111.i((k, .., ..)).into_dim::<Ix2>().into_owned();
        assert!((got[[0, 0]] - v.cos()).norm() < 1e-13, "cosm 1x1 batch[{k}] = {}", got[[0, 0]]);
    }
}

#[test]
fn test_cosm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::cosm(empty.view());
    assert_eq!(e.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<c64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let e = rt::linalg::cosm(empty_batch.view()).into_owned();
    assert_eq!(e.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}
