use super::*;

#[test]
fn test_slogdet() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((get_vec::<f64>('a'), [1024, 1024].c(), &device));

    let (sign, logabsdet) = rt::linalg::slogdet(a.view()).into();
    assert!(sign.to_scalar() - -1.0 < 1e-8);
    assert!(logabsdet.to_scalar() - 3031.1259211802403 < 1e-8);
}

#[test]
fn test_slogdet_nd() {
    let mut device = DeviceBLAS::default();
    device.set_default_order(RowMajor);
    let n = 5;
    let slot_data = |k: usize| -> Vec<f64> {
        (0..n * n)
            .map(|j| {
                let (i, jj) = (j / n, j % n);
                if i == jj {
                    (k as f64) - 1.5 // slot 0: negative det, slots 1-2: positive
                } else if i > jj {
                    1.0 + ((i * n + jj) % 3) as f64 * 0.5 // lower-triangular: det = product of
                                                          // diagonal
                } else {
                    0.0
                }
            })
            .collect()
    };
    let stack: Vec<f64> = (0..3).flat_map(slot_data).collect();
    let a = rt::asarray((stack, [3, n, n].c(), &device));

    let (sign, logabsdet) = rt::linalg::slogdet(a.view()).into();
    assert_eq!(sign.shape(), &[3]);
    assert_eq!(logabsdet.shape(), &[3]);
    for k in 0..3 {
        let slot = rt::asarray((slot_data(k), [n, n].c(), &device));
        let (s_ref, l_ref) = rt::linalg::slogdet(&slot).into();
        assert!((sign.i(k).to_scalar() - s_ref.to_scalar()).abs() < 1e-10);
        assert!((logabsdet.i(k).to_scalar() - l_ref.to_scalar()).abs() < 1e-10);
    }
    // triangular slots: sign = sign(diagonal product) = (-1)^n for slots 0-1
    assert!(sign.i(0).to_scalar() < 0.0);
    assert!(sign.i(1).to_scalar() < 0.0);
    assert!(sign.i(2).to_scalar() > 0.0);
}

#[test]
fn test_slogdet_nd_col_major() {
    let mut device = DeviceBLAS::default();
    device.set_default_order(ColMajor);
    let n = 5;
    let slot_data = |k: usize| -> Vec<f64> {
        (0..n * n)
            .map(|j| {
                let (i, jj) = (j / n, j % n);
                if i == jj {
                    2.0 + k as f64
                } else {
                    ((i * 2 + jj) % 5) as f64 * 0.25
                }
            })
            .collect()
    };
    let stack: Vec<f64> = (0..3).flat_map(slot_data).collect();
    let a = rt::asarray((stack, [n, n, 3].f(), &device));

    let (sign, logabsdet) = rt::linalg::slogdet(a.view()).into();
    assert_eq!(sign.shape(), &[3]);
    for k in 0..3 {
        let slot = a.i((.., .., k)).into_dim::<Ix2>();
        let (s_ref, l_ref) = rt::linalg::slogdet(&slot).into();
        assert!((sign.i(k).to_scalar() - s_ref.to_scalar()).abs() < 1e-10);
        assert!((logabsdet.i(k).to_scalar() - l_ref.to_scalar()).abs() < 1e-10);
    }
}

#[test]
fn test_slogdet_nd_batch_axes() {
    let n = 3;
    let batch = [2usize, 3usize];
    let mut device = DeviceBLAS::default();
    for order in [RowMajor, ColMajor] {
        device.set_default_order(order);
        let mut flat = vec![0.0f64; batch[0] * batch[1] * n * n];
        for k in 0..batch[0] * batch[1] {
            let d = 1.0 + 10.0 * k as f64;
            let (i, j) = (k / batch[1], k % batch[1]);
            for r in 0..n {
                for c in 0..n {
                    let v = if r == c {
                        if r == 0 {
                            d
                        } else {
                            1.0
                        }
                    } else {
                        0.0
                    };
                    let idx = match order {
                        RowMajor => ((i * batch[1] + j) * n + r) * n + c,
                        ColMajor => r + c * n + i * n * n + j * n * n * batch[0],
                    };
                    flat[idx] = v;
                }
            }
        }
        let shape = match order {
            RowMajor => [batch[0], batch[1], n, n].to_vec(),
            ColMajor => [n, n, batch[0], batch[1]].to_vec(),
        };
        let a = match order {
            RowMajor => rt::asarray((flat, shape.c(), &device)),
            ColMajor => rt::asarray((flat, shape.f(), &device)),
        };
        let (sign, logabsdet) = rt::linalg::slogdet(a.view()).into();
        assert_eq!(sign.shape(), &[2, 3]);
        assert_eq!(logabsdet.shape(), &[2, 3]);
        for i in 0..batch[0] {
            for j in 0..batch[1] {
                let d = 1.0 + 10.0 * (i * batch[1] + j) as f64;
                assert!((sign.i((i, j)).to_scalar() - 1.0).abs() < 1e-12);
                assert!((logabsdet.i((i, j)).to_scalar() - d.ln()).abs() < 1e-12);
            }
        }
    }
}
