use super::*;

#[test]
fn test_eigvalsh() {
    let device = DeviceBLAS::default();
    let mut a = rt::asarray((get_vec::<c64>('a'), [1024, 1024].c(), &device));
    // the standard cells stay at 1024 (zheevd, divide-and-conquer); the
    // generalized cells run at 128 with the default zhegvd, not zhegv
    let a128 = rt::asarray((leading_block(&get_vec::<c64>('a'), 128, 1024), [128, 128].c(), &device));
    let b128 = rt::asarray((leading_block(&get_vec::<c64>('b'), 128, 1024), [128, 128].c(), &device));

    // default, a
    let w = rt::linalg::eigvalsh(a.view());
    assert!((fingerprint(&w) - -100.79793355894122).abs() < 1e-8);

    // upper, a
    let w = rt::linalg::eigvalsh((a.view(), Upper));
    assert!((fingerprint(&w) - -103.99103522434956).abs() < 1e-8);

    // default, a b (128 leading blocks)
    let w = rt::linalg::eigvalsh((a128.view(), b128.view()));
    assert!((fingerprint(&w) - 0.44559845728378444).abs() < 1e-8);

    // upper, a b, itype=3 (128 leading blocks)
    let w = rt::linalg::eigvalsh((a128.view(), b128.view(), Upper, 3));
    assert!((fingerprint(&w) - 605.6818694835073).abs() < 1e-8);

    // mutable changes a
    let w = rt::linalg::eigvalsh(a.view_mut());
    assert!((fingerprint(&w) - -100.79793355894122).abs() < 1e-8);
}
