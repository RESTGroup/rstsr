use super::*;
use rstsr_blas_traits::lapack_eigh::*;

#[test]
fn test_dsygv() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((leading_block(&get_vec::<f64>('a'), 128, 1024), [128, 128].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((leading_block(&get_vec::<f64>('b'), 128, 1024), [128, 128].c(), &device)).into_dim::<Ix2>();

    // default
    let driver = DSYGV::default().a(a.view()).b(b.view()).build().unwrap();
    let (w, v) = driver.run().unwrap();
    let v = v.into_owned();
    assert!((fingerprint(&w) - 0.41813321641622125).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -1.2784048526909415).abs() < 1e-8);

    // upper for c-contiguous
    let driver = DSYGV::default().a(a.view()).b(b.view()).uplo(Upper).build().unwrap();
    let (w, v) = driver.run().unwrap();
    let v = v.into_owned();
    assert!((fingerprint(&w) - 0.44686123482949547).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - 0.9945554572884631).abs() < 1e-8);

    // transpose upper for c-contiguous
    let driver = DSYGV::default().a(a.t()).b(b.t()).uplo(Upper).build().unwrap();
    let (w, v) = driver.run().unwrap();
    let v = v.into_owned();
    assert!((fingerprint(&w) - 0.41813321641622125).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -1.2784048526909415).abs() < 1e-8);

    // itype 2
    let driver = DSYGV::default().a(a.view()).b(b.view()).itype(2).build().unwrap();
    let (w, v) = driver.run().unwrap();
    let v = v.into_owned();
    assert!((fingerprint(&w) - 295.52074295162356).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -0.41016493600592974).abs() < 1e-8);

    // itype 3
    let driver = DSYGV::default().a(a.view()).b(b.view()).itype(3).build().unwrap();
    let (w, v) = driver.run().unwrap();
    let v = v.into_owned();
    assert!((fingerprint(&w) - 295.52074295162356).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -6.979571885408188).abs() < 1e-8);
}
