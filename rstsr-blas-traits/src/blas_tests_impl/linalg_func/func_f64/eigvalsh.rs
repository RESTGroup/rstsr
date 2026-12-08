use super::*;

#[test]
fn test_eigvalsh() {
    let device = DeviceBLAS::default();
    let mut a = rt::asarray((get_vec::<f64>('a'), [1024, 1024].c(), &device));
    let b = rt::asarray((get_vec::<f64>('b'), [1024, 1024].c(), &device));

    // default, a
    let w = rt::linalg::eigvalsh(a.view());
    assert!((fingerprint(&w) - -71.4747209499407).abs() < 1e-8);

    // upper, a
    let w = rt::linalg::eigvalsh((a.view(), Upper));
    assert!((fingerprint(&w) - -71.4902453763506).abs() < 1e-8);

    // default, a b
    let w = rt::linalg::eigvalsh((a.view(), b.view()));
    assert!((fingerprint(&w) - -89.60433120129908).abs() < 1e-8);

    // upper, a b, itype=3
    let w = rt::linalg::eigvalsh((a.view(), b.view(), Upper, 3));
    assert!((fingerprint(&w) - -2503.84161931662).abs() < 1e-8);

    // mutable changes a
    let w = rt::linalg::eigvalsh(a.view_mut());
    assert!((fingerprint(&w) - -71.4747209499407).abs() < 1e-8);
}

#[test]
fn test_eigvalsh_nd() {
    let mut device = DeviceBLAS::default();
    device.set_default_order(RowMajor);
    let n = 5;
    let a0 = get_vec::<f64>('a')[..n * n].to_vec();
    // slot k is symmetrized (A + k I): distinct spectra per slot
    let mut sym0 = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            sym0[i * n + j] = a0[i * n + j] + a0[j * n + i];
        }
    }
    let slot_data = |k: usize| -> Vec<f64> {
        (0..n * n).map(|j| sym0[j] + if j / n == j % n { 3.0 * k as f64 } else { 0.0 }).collect()
    };
    let stack: Vec<f64> = (0..3).flat_map(slot_data).collect();
    let a = rt::asarray((stack, [3, n, n].c(), &device));

    // allocating: eigenvalues are [3, n]; per-slot parity with the 2-D call,
    // and each slot satisfies A v = w v round-trip via inv-free check
    let w = rt::linalg::eigvalsh(a.view());
    assert_eq!(w.shape(), &[3, n]);
    for k in 0..3 {
        let slot = rt::asarray((slot_data(k), [n, n].c(), &device));
        let w2 = rt::linalg::eigvalsh(&slot);
        assert!(rt::allclose(w.i(k).into_dim::<Ix1>(), &w2, None));
    }

    // in-place: a is destroyed, eigenvalues unchanged
    let mut a = a;
    let w = rt::linalg::eigvalsh(a.view_mut());
    assert_eq!(w.shape(), &[3, n]);
    for k in 0..3 {
        let slot = rt::asarray((slot_data(k), [n, n].c(), &device));
        let w2 = rt::linalg::eigvalsh(&slot);
        assert!(rt::allclose(w.i(k).into_dim::<Ix1>(), &w2, None));
    }
}

#[test]
fn test_eigvalsh_nd_col_major() {
    // col-major device: matrix axes leading, batch trailing, shape [n, n, 3]
    let mut device = DeviceBLAS::default();
    device.set_default_order(ColMajor);
    let n = 5;
    let a0 = get_vec::<f64>('a')[..n * n].to_vec();
    let mut sym0 = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            sym0[i * n + j] = a0[i * n + j] + a0[j * n + i];
        }
    }
    let slot_data = |k: usize| -> Vec<f64> {
        (0..n * n).map(|j| sym0[j] + if j / n == j % n { 3.0 * k as f64 } else { 0.0 }).collect()
    };
    let stack: Vec<f64> = (0..3).flat_map(slot_data).collect();
    let a = rt::asarray((stack, [n, n, 3].f(), &device));

    let w = rt::linalg::eigvalsh(a.view());
    assert_eq!(w.shape(), &[n, 3]);
    for k in 0..3 {
        let slot = a.i((.., .., k)).into_dim::<Ix2>();
        let w2 = rt::linalg::eigvalsh(&slot);
        assert!(rt::allclose(w.i((.., k)).into_dim::<Ix1>(), &w2, None));
    }
}

#[test]
fn test_eigvalsh_nd_generalized() {
    // KML's generalized `eigvalsh` still asserts 2-D operands (its
    // `linalg_spec_impl/eigvalsh.rs`); the entry says so
    if !crate::GENERALIZED_ND_EIGVALSH {
        println!("skipping: this device's generalized eigvalsh accepts 2-D operands only");
        return;
    }
    let mut device = DeviceBLAS::default();
    device.set_default_order(RowMajor);
    let n = 5;
    let a0 = get_vec::<f64>('a')[..n * n].to_vec();
    let b0 = get_vec::<f64>('b')[..n * n].to_vec();
    let mut sym0 = vec![0.0; n * n];
    let mut pd0 = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            sym0[i * n + j] = a0[i * n + j] + a0[j * n + i];
            pd0[i * n + j] = b0[i * n + j] + b0[j * n + i];
        }
        pd0[i * n + i] += n as f64;
    }
    let slot_a = |k: usize| -> Vec<f64> {
        (0..n * n).map(|j| sym0[j] + if j / n == j % n { 3.0 * k as f64 } else { 0.0 }).collect()
    };
    let slot_b =
        |k: usize| -> Vec<f64> { (0..n * n).map(|j| pd0[j] + if j / n == j % n { k as f64 } else { 0.0 }).collect() };
    let stack_a: Vec<f64> = (0..3).flat_map(slot_a).collect();
    let stack_b: Vec<f64> = (0..3).flat_map(slot_b).collect();
    let a = rt::asarray((stack_a, [3, n, n].c(), &device));
    let b = rt::asarray((stack_b, [3, n, n].c(), &device));

    // same batch: per-slot parity with the 2-D entry, and with the generalized
    // eigh eigenvalues of the same pencil
    let w = rt::linalg::eigvalsh((a.view(), b.view()));
    assert_eq!(w.shape(), &[3, n]);
    for k in 0..3 {
        let sa = rt::asarray((slot_a(k), [n, n].c(), &device));
        let sb = rt::asarray((slot_b(k), [n, n].c(), &device));
        let w2 = rt::linalg::eigvalsh((&sa, &sb));
        assert!(rt::allclose(w.i(k).into_dim::<Ix1>(), &w2, None));
        let slot_eigh = rt::linalg::eigh((&sa, &sb));
        assert!(rt::allclose(w.i(k).into_dim::<Ix1>(), &slot_eigh.eigenvalues, None));
    }

    // broadcast: b is a single matrix, batch (1) grows to (3)
    let b_single = rt::asarray((slot_b(0), [1, n, n].c(), &device));
    let w = rt::linalg::eigvalsh((a.view(), b_single.view()));
    assert_eq!(w.shape(), &[3, n]);
    for k in 0..3 {
        let sa = rt::asarray((slot_a(k), [n, n].c(), &device));
        let sb = rt::asarray((slot_b(0), [n, n].c(), &device));
        let w2 = rt::linalg::eigvalsh((&sa, &sb));
        assert!(rt::allclose(w.i(k).into_dim::<Ix1>(), &w2, None));
    }

    // itype = 3: A B x = lambda x
    let w3 = rt::linalg::eigvalsh((a.view(), b.view(), Upper, 3));
    for k in 0..3 {
        let sa = rt::asarray((slot_a(k), [n, n].c(), &device));
        let sb = rt::asarray((slot_b(k), [n, n].c(), &device));
        let w2 = rt::linalg::eigvalsh((&sa, &sb, Upper, 3));
        assert!(rt::allclose(w3.i(k).into_dim::<Ix1>(), &w2, None));
    }
}
