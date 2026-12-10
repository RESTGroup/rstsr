use super::*;

#[test]
fn test_det() {
    let device = DeviceBLAS::default();
    let a_vec = get_vec::<c64>('a')[..5 * 5].to_vec();
    let mut a = rt::asarray((a_vec, [5, 5].c(), &device));

    let det = rt::linalg::det(a.view_mut());
    assert!((det.to_scalar() - c64!(-24.808965756481086, 11.800248863799464)).norm() < 1e-8);
}

#[test]
fn test_det_nd_batch_axes() {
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
        for dets in [rt::linalg::det(a.view()), rt::linalg::det(a)] {
            assert_eq!(dets.shape(), &[2, 3]);
            for i in 0..batch[0] {
                for j in 0..batch[1] {
                    let expected = c64!(1.0 + 10.0 * (i * batch[1] + j) as f64, 0.0);
                    assert!((dets.i((i, j)).to_scalar() - expected).norm() < 1e-10);
                }
            }
        }
    }
}
