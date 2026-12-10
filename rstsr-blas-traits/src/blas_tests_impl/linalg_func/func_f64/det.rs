use super::*;

#[test]
fn test_det() {
    let device = DeviceBLAS::default();
    let a_vec = get_vec::<f64>('a')[..5 * 5].to_vec();
    let mut a = rt::asarray((a_vec, [5, 5].c(), &device));

    let det = rt::linalg::det(a.view_mut());
    assert!((det.to_scalar() - 3.9699917597338046).abs() < 1e-8);
}

#[test]
fn test_det_nd() {
    let mut device = DeviceBLAS::default();
    device.set_default_order(RowMajor);
    let n = 5;
    let a0 = get_vec::<f64>('a')[..n * n].to_vec();
    // slot k is (A + k I); det scales with the diagonal shift
    let slot_data = |k: usize| -> Vec<f64> {
        (0..n * n).map(|j| a0[j] + if j / n == j % n { 3.0 * k as f64 } else { 0.0 }).collect()
    };
    let stack: Vec<f64> = (0..3).flat_map(slot_data).collect();
    let a = rt::asarray((stack, [3, n, n].c(), &device));

    // det of a stack is batch-shaped; per-slot parity with the 2-D call
    let dets = rt::linalg::det(a.view());
    assert_eq!(dets.shape(), &[3]);
    for k in 0..3 {
        let slot = rt::asarray((slot_data(k), [n, n].c(), &device));
        let d2 = rt::linalg::det(&slot);
        assert!((dets.i(k).to_scalar() - d2.to_scalar()).abs() < 1e-8);
    }

    // the mutable form may destroy the input but still yields the same dets
    let mut a = a;
    let dets = rt::linalg::det(a.view_mut());
    for k in 0..3 {
        let slot = rt::asarray((slot_data(k), [n, n].c(), &device));
        let d2 = rt::linalg::det(&slot);
        assert!((dets.i(k).to_scalar() - d2.to_scalar()).abs() < 1e-8);
    }
}

#[test]
fn test_det_nd_col_major() {
    // on a col-major device the matrix axes are the first two shape axes,
    // so a stack of 3 (n, n) matrices is shaped [n, n, 3] with batch trailing
    let mut device = DeviceBLAS::default();
    device.set_default_order(ColMajor);
    let n = 5;
    let a0 = get_vec::<f64>('a')[..n * n].to_vec();
    let slot_data = |k: usize| -> Vec<f64> {
        (0..n * n).map(|j| a0[j] + if j / n == j % n { 3.0 * k as f64 } else { 0.0 }).collect()
    };
    let stack: Vec<f64> = (0..3).flat_map(slot_data).collect();
    let a = rt::asarray((stack, [n, n, 3].f(), &device));

    let dets = rt::linalg::det(a.view());
    assert_eq!(dets.shape(), &[3]);
    for k in 0..3 {
        let slot = a.i((.., .., k)).into_dim::<Ix2>();
        let d2 = rt::linalg::det(&slot);
        assert!((dets.i(k).to_scalar() - d2.to_scalar()).abs() < 1e-8);
    }
}

#[test]
fn test_det_nd_batch_axes() {
    // The batch is 2-D so a wrong storage-order mapping of the result is
    // visible; both device orders must place slot (i, j) at (i, j).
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
        for dets in [rt::linalg::det(a.view()), rt::linalg::det(a)] {
            assert_eq!(dets.shape(), &[2, 3]);
            for i in 0..batch[0] {
                for j in 0..batch[1] {
                    let expected = 1.0 + 10.0 * (i * batch[1] + j) as f64;
                    assert!((dets.i((i, j)).to_scalar() - expected).abs() < 1e-10);
                }
            }
        }
    }
}
