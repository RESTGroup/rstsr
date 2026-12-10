use super::*;

#[test]
fn test_slogdet() {
    let device = DeviceBLAS::default();
    let a = rt::asarray((get_vec::<c64>('a'), [1024, 1024].c(), &device));

    let (sign, logabsdet) = rt::linalg::slogdet(a.view()).into();
    assert!((sign.to_scalar() - c64!(-0.44606842323663365, 0.8949988613351316)).norm() < 1e-8);
    assert!(logabsdet.to_scalar() - 3393.6720579594585 < 1e-8);
}

#[test]
fn test_slogdet_nd_batch_axes() {
    let n = 3;
    let batch = [2usize, 3usize];
    let mut device = DeviceBLAS::default();
    for order in [RowMajor, ColMajor] {
        device.set_default_order(order);
        let mut flat = vec![c64!(0.0, 0.0); batch[0] * batch[1] * n * n];
        for k in 0..batch[0] * batch[1] {
            let d = c64!(1.0 + 10.0 * k as f64, 0.0);
            let (i, j) = (k / batch[1], k % batch[1]);
            for r in 0..n {
                for c in 0..n {
                    let v = if r == c {
                        if r == 0 {
                            d
                        } else {
                            c64!(1.0, 0.0)
                        }
                    } else {
                        c64!(0.0, 0.0)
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
                assert!((sign.i((i, j)).to_scalar() - c64!(1.0, 0.0)).norm() < 1e-12);
                assert!((logabsdet.i((i, j)).to_scalar() - d.ln()).abs() < 1e-12);
            }
        }
    }
}
