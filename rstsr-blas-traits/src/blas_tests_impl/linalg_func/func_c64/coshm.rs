//! n-dim `coshm` conformance on the BLAS device for the complex dtype: the
//! SciPy 1.18.1 fixtures (the 1x1 entry-wise table, the Hermitian 3x3), the
//! 128 fingerprint, the closed forms and identities, the batch / layout
//! parity and the zero-size cells. A complex input stays complex, as in SciPy.

use super::*;

/// The fingerprint of a row-major ravel of the result.
fn fp_coshm(x: &Tensor<c64, DeviceBLAS, Ix2>) -> c64 {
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
fn test_coshm() {
    let device = DeviceBLAS::default();
    // the 1 x 1 entry-wise table (the scalar branch)
    let z = rt::asarray((vec![c64::new(2.0, 1.0)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let got = rt::linalg::coshm(z.view());
    let want = c64::new(2.0327230070196656, 3.0518977991517997);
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
    let got = rt::linalg::coshm(sym3.view());
    let fp = fp_coshm(&got);
    let ref_fp = c64::new(240.3486013551706, 4.278686675822071);
    assert!((fp - ref_fp).norm() < 1e-6 * ref_fp.norm(), "fp coshm sym3 = {fp:?}");

    // the a-c64 manifest at 128 (the assert is relative)
    let a = rt::asarray((leading_block(&get_vec::<c64>('a'), 128, 1024), [128, 128].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let got = rt::linalg::coshm(a.view());
    let fp = fp_coshm(&got);
    let ref_fp = c64::new(-5.132273601728007e6, 6.460112908631815e6);
    assert!((fp - ref_fp).norm() < 1e-10 * ref_fp.norm(), "fp coshm a-c64 = {fp:?}");
}

#[test]
fn test_coshm_relations() {
    let device = DeviceBLAS::default();
    let (a5, eye5) = fixture_5x5(&device);
    // diagonal: the scalar branch (num's closed forms)
    let d = rt::asarray((
        vec![c64::new(0.7, 0.2), c64::new(0.0, 0.0), c64::new(0.0, 0.0), c64::new(-0.3, -1.1)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let ch = rt::linalg::coshm(d.view());
    let want0 = c64::new(0.7, 0.2).cosh();
    let want1 = c64::new(-0.3, -1.1).cosh();
    assert!((ch[[0, 0]] - want0).norm() < 1e-13, "cosh = {}", ch[[0, 0]]);
    assert!((ch[[1, 1]] - want1).norm() < 1e-13, "cosh = {}", ch[[1, 1]]);
    assert!(ch[[0, 1]].norm() < 1e-30 && ch[[1, 0]].norm() < 1e-30);

    // cosh^2 - sinh^2 = I on a general 5x5
    let ch = rt::linalg::coshm(a5.view()).into_owned();
    let sh = rt::linalg::sinhm(a5.view()).into_owned();
    let chc = rt::matmul(ch.view(), ch.view()).into_owned();
    let shs = rt::matmul(sh.view(), sh.view()).into_owned();
    let resid = (&chc - &shs - &eye5).abs().max_all();
    assert!(resid < 1e-10, "cosh^2 - sinh^2 - I = {resid}");
}

#[test]
fn test_coshm_batch_and_layout() {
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
    let af = rt::linalg::coshm(a_f.view());
    let ac = rt::linalg::coshm(a_c.view());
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
    let eb = rt::linalg::coshm(stack.view()).into_owned();
    let slice0 = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(9.0, 0.0), c64::new(1.0, 0.0), c64::new(16.0, -2.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let es = rt::linalg::coshm(slice0.view());
    assert!(
        rt::allclose(eb.i((0, .., ..)).into_dim::<Ix2>().view(), es.view(), Some(1e-13)),
        "the batch vs single parity"
    );
}

#[test]
fn test_coshm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::coshm(empty.view());
    assert_eq!(e.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<c64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let e = rt::linalg::coshm(empty_batch.view()).into_owned();
    assert_eq!(e.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}
