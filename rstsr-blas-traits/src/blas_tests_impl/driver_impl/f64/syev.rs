use super::*;
use rstsr_blas_traits::lapack_eigh::*;

#[test]
fn test_dsyev() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((leading_block(&get_vec::<f64>('a'), 128, 1024), [128, 128].c(), &device)).into_dim::<Ix2>();

    // default
    let driver = DSYEV::default().a(a.view()).build().unwrap();
    let (w, v) = driver.run().unwrap();
    let v = v.into_owned();
    assert!((fingerprint(&w) - 12.86498753393692).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -0.5886799106626028).abs() < 1e-8);

    // upper for c-contiguous
    let driver = DSYEV::default().a(a.view()).uplo(Upper).build().unwrap();
    let (w, v) = driver.run().unwrap();
    let v = v.into_owned();
    assert!((fingerprint(&w) - 10.227052325015304).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - 4.560611093903164).abs() < 1e-8);

    // transpose upper for c-contiguous
    let driver = DSYEV::default().a(a.t()).uplo(Upper).build().unwrap();
    let (w, v) = driver.run().unwrap();
    let v = v.into_owned();
    assert!((fingerprint(&w) - 12.86498753393692).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -0.5886799106626028).abs() < 1e-8);
}
