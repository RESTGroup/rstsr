use super::*;

#[test]
fn test_generalized_eigh() {
    let device = DeviceBLAS::default();
    // the default generalized driver is zhegvd (divide-and-conquer), not zhegv
    let a_vec = leading_block(&get_vec::<c64>('a'), 128, 1024);
    let b_vec = leading_block(&get_vec::<c64>('b'), 128, 1024);
    let a = rt::asarray((a_vec, [128, 128].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((b_vec, [128, 128].c(), &device)).into_dim::<Ix2>();

    // 1, lower
    let (w, v) = rt::linalg::eigh((a.view(), b.view(), Lower, 1)).into();
    println!("w: {:?}, v: {:?}", fingerprint(&w), fingerprint(&v.abs()));
    assert!((fingerprint(&w) - 0.44559845728378444).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - 0.46117976421370516).abs() < 1e-8);

    // 1, upper
    let (w, v) = rt::linalg::eigh((a.view(), b.view(), Upper, 1)).into();
    println!("w: {:?}, v: {:?}", fingerprint(&w), fingerprint(&v.abs()));
    assert!((fingerprint(&w) - 0.47549133960465095).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - 0.8277832670328191).abs() < 1e-8);

    // 2, lower
    let (w, v) = rt::linalg::eigh((a.view(), b.view(), Lower, 2)).into();
    println!("w: {:?}, v: {:?}", fingerprint(&w), fingerprint(&v.abs()));
    assert!((fingerprint(&w) - 503.6175306776663).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - 0.2458138309309002).abs() < 1e-8);

    // 2, upper
    let (w, v) = rt::linalg::eigh((a.view(), b.view(), Upper, 2)).into();
    println!("w: {:?}, v: {:?}", fingerprint(&w), fingerprint(&v.abs()));
    assert!((fingerprint(&w) - 605.6818694835073).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -0.5159720668225359).abs() < 1e-8);

    // 3, lower
    let (w, v) = rt::linalg::eigh((a.view(), b.view(), Lower, 3)).into();
    println!("w: {:?}, v: {:?}", fingerprint(&w), fingerprint(&v.abs()));
    assert!((fingerprint(&w) - 503.6175306776663).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - 4.6420707558612335).abs() < 1e-8);

    // 3, upper
    let (w, v) = rt::linalg::eigh((a.view(), b.view(), Upper, 3)).into();
    println!("w: {:?}, v: {:?}", fingerprint(&w), fingerprint(&v.abs()));
    assert!((fingerprint(&w) - 605.6818694835073).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -21.39883513683179).abs() < 1e-8);
}
