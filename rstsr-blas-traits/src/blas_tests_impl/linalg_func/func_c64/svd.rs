use super::*;

#[test]
fn test_svd() {
    let device = DeviceBLAS::default();
    let a_vec = get_vec::<c64>('a')[..1024 * 512].to_vec();
    let a = rt::asarray((a_vec, [1024, 512].c(), &device)).into_dim::<Ix2>();

    // default
    let (u, s, vt) = rt::linalg::svd(a.view()).into();
    assert!((fingerprint(&s) - 46.60343405921802).abs() < 1e-8);
    // Columns beyond K of a full U are an arbitrary orthonormal completion;
    // fingerprint only the K columns determined by the matrix.
    let k = s.shape()[0];
    assert!((fingerprint(&u.i((.., ..k)).abs()) - -1.9516528722381659).abs() < 1e-8);
    assert!((fingerprint(&vt.abs()) - 2.1605324161714172).abs() < 1e-8);

    // full_matrices = false
    let (u, s, vt) = rt::linalg::svd((a.view(), false)).into();
    assert!((fingerprint(&s) - 46.60343405921802).abs() < 1e-8);
    assert!((fingerprint(&u.abs()) - -1.9516528722381659).abs() < 1e-8);
    assert!((fingerprint(&vt.abs()) - 2.1605324161714172).abs() < 1e-8);

    // m < n, full_matrices = false
    let a_vec = get_vec::<c64>('a')[..1024 * 512].to_vec();
    let a = rt::asarray((a_vec, [512, 1024].c(), &device)).into_dim::<Ix2>();
    let (u, s, vt) = rt::linalg::svd((a.view(), false)).into();
    assert!((fingerprint(&s) - 47.599274835886646).abs() < 1e-8);
    assert!((fingerprint(&u.abs()) - 4.636614351700778).abs() < 1e-8);
    assert!((fingerprint(&vt.abs()) - 1.4497879458575658).abs() < 1e-8);
}

#[test]
fn test_svd_full_completion() {
    let device = DeviceBLAS::default();
    let m = 4;
    let n = 5;
    let a_vec = get_vec::<c64>('a')[..m * n].to_vec();
    let a = rt::asarray((a_vec, [m, n].c(), &device)).into_dim::<Ix2>();
    let (u, s, vt) = rt::linalg::svd((a.view(), true)).into();
    assert_eq!(u.shape(), &[m, m]);
    assert_eq!(s.shape(), &[m]);
    assert_eq!(vt.shape(), &[n, n]);
    let eye_u: Tensor<c64, DeviceBLAS, IxD> = rt::eye((m, &device));
    let eye_v: Tensor<c64, DeviceBLAS, IxD> = rt::eye((n, &device));
    let uhu = rt::matmul(u.view().conj().t(), u.view());
    assert!(rt::allclose(&uhu, &eye_u, Some(1e-10)), "full U is orthonormal");
    let vvh = rt::matmul(vt.view(), vt.view().conj().t());
    assert!(rt::allclose(&vvh, &eye_v, Some(1e-10)), "full Vt is orthonormal");
}
