use super::*;

#[test]
fn test_solve_triangular() {
    let device = DeviceBLAS::default();
    let a_vec = get_vec::<f64>('a')[..1024 * 512].to_vec();
    let mut a = rt::asarray((a_vec, [1024, 512].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((get_vec::<f64>('b'), [1024, 1024].c(), &device)).into_dim::<Ix2>();

    // default
    let x = rt::linalg::solve_triangular((b.view(), a.view()));
    assert!((fingerprint(&x) - -2.6133848012216587).abs() < 1e-8);

    // upper, mutable changes a
    rt::linalg::solve_triangular((b.view(), a.view_mut(), Upper));
    assert!((fingerprint(&a) - 5.112256818100785).abs() < 1e-8);
}

#[test]
fn test_solve_triangular_nd() {
    let mut device = DeviceBLAS::default();
    device.set_default_order(RowMajor);
    let n = 5;
    // lower-triangular slots: slot k is L + k I with unit-free diagonal
    let slot_data = |k: usize| -> Vec<f64> {
        (0..n)
            .flat_map(|i| {
                (0..n).map(move |j| {
                    if j < i {
                        1.0 + ((i * n + j) % 5) as f64
                    } else if i == j {
                        3.0 + k as f64
                    } else {
                        0.0
                    }
                })
            })
            .collect()
    };
    let stack_a: Vec<f64> = (0..2).flat_map(slot_data).collect();
    let b0 = get_vec::<f64>('b')[..n * 2].to_vec();
    let stack_b: Vec<f64> = (0..2).flat_map(|_| b0.iter().copied()).collect();
    let a = rt::asarray((stack_a, [2, n, n].c(), &device));
    let b = rt::asarray((stack_b, [2, n, 2].c(), &device));

    // allocating: x [2, 5, 2]; A x = b per slot
    let x = rt::linalg::solve_triangular((a.view(), b.view()));
    assert_eq!(x.shape(), &[2, n, 2]);
    for k in 0..2 {
        let slot = a.i(k).into_dim::<Ix2>();
        let slot_b = b.i(k).into_dim::<Ix2>();
        let ax = &slot % x.i(k).into_dim::<Ix2>();
        assert!(rt::allclose(&ax, &slot_b, Some(1e-8)));
    }

    // in-place: b is overwritten with the solution
    let mut b = b;
    rt::linalg::solve_triangular((a.view(), b.view_mut()));
    for k in 0..2 {
        let slot = a.i(k).into_dim::<Ix2>();
        let ax = &slot % b.i(k).into_dim::<Ix2>();
        assert!(rt::allclose(&ax, rt::asarray((b0.clone(), [n, 2].c(), &device)), Some(1e-8)));
    }
}

#[test]
fn test_solve_triangular_nd_col_major() {
    // col-major device: matrix axes leading, batch trailing
    let mut device = DeviceBLAS::default();
    device.set_default_order(ColMajor);
    let n = 5;
    let slot_data = |k: usize| -> Vec<f64> {
        (0..n)
            .flat_map(|i| {
                (0..n).map(move |j| {
                    if j < i {
                        1.0 + ((i * n + j) % 5) as f64
                    } else if i == j {
                        3.0 + k as f64
                    } else {
                        0.0
                    }
                })
            })
            .collect()
    };
    let stack_a: Vec<f64> = (0..2).flat_map(slot_data).collect();
    let b0 = get_vec::<f64>('b')[..n * 2].to_vec();
    let stack_b: Vec<f64> = (0..2).flat_map(|_| b0.iter().copied()).collect();
    let a = rt::asarray((stack_a, [n, n, 2].f(), &device));
    let b = rt::asarray((stack_b, [n, 2, 2].f(), &device));

    let x = rt::linalg::solve_triangular((a.view(), b.view()));
    assert_eq!(x.shape(), &[n, 2, 2]);
    for k in 0..2 {
        let slot = a.i((.., .., k)).into_dim::<Ix2>();
        let ax = &slot % x.i((.., .., k)).into_dim::<Ix2>();
        assert!(rt::allclose(&ax, b.i((.., .., k)).into_dim::<Ix2>(), Some(1e-8)));
    }
}

#[test]
fn test_solve_triangular_off_order_mutable_rhs() {
    // Right-side system X U = B through transposed views U^T X^T = B^T on a
    // ColMajor device: b is f_prefer [nrow, naux], b^T is c_prefer [naux, nrow].
    let mut device = DeviceBLAS::default();
    device.set_default_order(ColMajor);
    let (nrow, naux) = (7, 4);
    let u_data: Vec<f64> = (0..naux)
        .flat_map(|i| {
            (0..naux).map(move |j| {
                if j > i {
                    0.5 + (i + j) as f64
                } else if i == j {
                    3.0 + i as f64
                } else {
                    0.0
                }
            })
        })
        .collect();
    let u: Tensor<f64, _, Ix2> = rt::asarray((u_data.clone(), [naux, naux].c(), &device)).into_dim::<Ix2>();
    let b: Tensor<f64, _, Ix2> = rt::asarray((
        (0..nrow * naux).map(|i| (i % 11) as f64 * 0.25 + 1.0).collect::<Vec<_>>(),
        [nrow, naux].f(),
        &device,
    ))
    .into_dim::<Ix2>();
    let b0 = b.clone();

    // reference from read-only b: freshly allocated X^T in [naux, nrow]
    let u_t = u.t();
    let x_ref = rt::linalg::solve_triangular((u_t.view(), b.view().into_reverse_axes(), Lower));

    // mutable b^T view: solved into b's own storage
    let mut b_mut = b;
    {
        let b_t_mut = b_mut.view_mut().into_reverse_axes();
        rt::linalg::solve_triangular((u_t.view(), b_t_mut, Lower));
    }
    let got_t = host_row_major(&b_mut.view().into_reverse_axes());
    assert_eq!(got_t.shape(), &[naux, nrow]);
    assert!(rt::allclose(&got_t, host_row_major(&x_ref), Some(1e-10)), "off-order mutable RHS mismatch");

    // right-side residual: X @ U = B in b's original [nrow, naux] orientation
    let x_h = host_row_major(&b_mut);
    let u_h = host_row_major(&u);
    let b0_h = host_row_major(&b0);
    assert!(rt::allclose(&(&x_h % &u_h), &b0_h, Some(1e-10)), "X U != B");

    // mirror case: f_prefer mutable b on a RowMajor device default
    let mut row_dev = device.clone();
    row_dev.set_default_order(RowMajor);
    let l_data: Vec<f64> = (0..naux)
        .flat_map(|i| {
            (0..naux).map(move |j| {
                if j < i {
                    0.5 + (i + j) as f64
                } else if i == j {
                    3.0 + i as f64
                } else {
                    0.0
                }
            })
        })
        .collect();
    let l: Tensor<f64, _, Ix2> = rt::asarray((l_data, [naux, naux].c(), &row_dev)).into_dim::<Ix2>();
    let b_row: Tensor<f64, _, Ix2> = rt::asarray((
        (0..naux * nrow).map(|i| (i % 7) as f64 * 0.5 + 2.0).collect::<Vec<_>>(),
        [naux, nrow].f(),
        &row_dev,
    ))
    .into_dim::<Ix2>();
    let b_row0 = b_row.clone();
    let x_row_ref = rt::linalg::solve_triangular((l.view(), b_row.view(), Lower));
    let mut b_row_mut = b_row;
    rt::linalg::solve_triangular((l.view(), b_row_mut.view_mut(), Lower));
    let got_r = host_row_major(&b_row_mut);
    assert!(rt::allclose(&got_r, host_row_major(&x_row_ref), Some(1e-10)));
    assert!(rt::allclose(&(&host_row_major(&l) % &got_r), host_row_major(&b_row0), Some(1e-10)));
}
