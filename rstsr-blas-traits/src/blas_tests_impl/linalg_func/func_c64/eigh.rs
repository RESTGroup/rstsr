use super::*;

#[test]
fn test_eigh() {
    let device = DeviceBLAS::default();
    let mut a = rt::asarray((get_vec::<c64>('a'), [1024, 1024].c(), &device));
    // the standard cells stay at 1024 (zheevd, divide-and-conquer); the
    // generalized cells run at 128 on the leading blocks with zhegvd, not zhegv
    let a128 = rt::asarray((leading_block(&get_vec::<c64>('a'), 128, 1024), [128, 128].c(), &device));
    let b128 = rt::asarray((leading_block(&get_vec::<c64>('b'), 128, 1024), [128, 128].c(), &device));

    // default, a
    let (w, v) = rt::linalg::eigh(a.view()).into();
    assert!((fingerprint(&w) - -100.79793355894122).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -7.450761195788254).abs() < 1e-8);

    // upper, a
    let (w, v) = rt::linalg::eigh((a.view(), Upper)).into();
    assert!((fingerprint(&w) - -103.99103522434956).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -12.184946930165328).abs() < 1e-8);

    // default, a b (128 leading blocks)
    let (w, v) = rt::linalg::eigh((a128.view(), b128.view())).into();
    assert!((fingerprint(&w) - 0.44559845728378444).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - 0.46117976421370516).abs() < 1e-8);

    // upper, a b, itype=3 (128 leading blocks)
    let (w, v) = rt::linalg::eigh((a128.view(), b128.view(), Upper, 3)).into();
    assert!((fingerprint(&w) - 605.6818694835073).abs() < 1e-8);
    assert!((fingerprint(&v.abs()) - -21.39883513683179).abs() < 1e-8);

    // mutable changes a
    let (w, _) = rt::linalg::eigh(a.view_mut()).into();
    assert!((fingerprint(&w) - -100.79793355894122).abs() < 1e-8);
    assert!((fingerprint(&a.abs()) - -7.450761195788254).abs() < 1e-8);
}
