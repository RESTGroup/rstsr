//! n-dim `expm` conformance on the BLAS device for the complex dtype: the
//! 128 fingerprint, the small fixtures against SciPy 1.18.1, the complex
//! triangular refresh closed forms, the nilpotent series cell, the carried
//! identities (`expm(logm(A))`, `funm(A, exp)`), the degree arms (`(m, s)`
//! against SciPy's `pick_pade_structure`), the batch and layout parity, the
//! owned-input rule, the zero-size cells and the error cells.

use super::*;
use rstsr::prelude::linalg::*;
use rstsr_core::prelude_dev::RSTSRError;

/// The fingerprint of a row-major ravel of the result.
fn fp_expm(x: &Tensor<c64, DeviceBLAS, Ix2>) -> c64 {
    fingerprint(&x.to_contig_f(RowMajor).unwrap().into_owned())
}

#[test]
fn test_expm() {
    let device = DeviceBLAS::default();
    // the a-c64 manifest at 128 (a large-norm Gaussian); the assert is
    // relative
    let a = rt::asarray((leading_block(&get_vec::<c64>('a'), 128, 1024), [128, 128].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let e = rt::linalg::expm(a.view());
    let fp = fp_expm(&e);
    let ref_fp = c64::new(-4.238684459998137e6_f64, 3.1480988386425916e6_f64);
    assert!((fp - ref_fp).norm() < 1e-10 * ref_fp.norm(), "fp expm a-c64 = {fp:?}");

    // a small dense complex fixture (Hermitian + 3I)
    let av: Vec<c64> = get_vec::<c64>('a')[..25].to_vec();
    let mut sym5 = vec![c64::new(0.0, 0.0); 25];
    for j in 0..5 {
        for i in 0..5 {
            let v = av[i * 5 + j] + av[j * 5 + i].conj();
            sym5[i * 5 + j] = v;
        }
    }
    for k in 0..5 {
        sym5[k * 5 + k] += c64::new(3.0, 0.0);
    }
    let sym5 = rt::asarray((sym5, [5, 5].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(sym5.view());
    let fp = fp_expm(&e);
    let ref_fp = c64::new(1664.32199229723_f64, -141.29882571826863_f64);
    assert!((fp - ref_fp).norm() < 1e-6 * ref_fp.norm(), "fp expm c5 = {fp:?}");
}

#[test]
fn test_expm_relations() {
    let device = DeviceBLAS::default();
    // 1 x 1: the scalar branch
    let one = rt::asarray((vec![c64::new(0.3, 0.7)], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(one.view());
    let want = c64::new(0.3, 0.7).exp();
    assert!((e[[0, 0]] - want).norm() < 1e-14, "1x1 = {}", e[[0, 0]]);

    // diagonal: the scalar branch of every diagonal entry
    let d = rt::asarray((
        vec![c64::new(1.0, 1.0), c64::new(0.0, 0.0), c64::new(0.0, 0.0), c64::new(-0.5, -0.25)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let e = rt::linalg::expm(d.view());
    assert!((e[[0, 0]] - c64::new(1.0, 1.0).exp()).norm() < 1e-13);
    assert!(e[[0, 1]].norm() < 1e-30 && e[[1, 0]].norm() < 1e-30);
    assert!((e[[1, 1]] - c64::new(-0.5, -0.25).exp()).norm() < 1e-13);

    // the complex triangular refresh: a repeated diagonal (the limit
    // branch) and a distinct pair (the divided difference)
    let t3c = rt::asarray((
        vec![
            c64::new(0.5, 0.2),
            c64::new(1.0, 0.5),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.5, 0.2),
            c64::new(2.0, -1.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(1.2, -0.3),
        ],
        [3, 3].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let e = rt::linalg::expm(t3c.view());
    let d0 = c64::new(0.5, 0.2).exp();
    assert!((e[[0, 0]] - d0).norm() < 1e-12, "diag [0] = {}", e[[0, 0]]);
    assert!((e[[1, 1]] - d0).norm() < 1e-12);
    assert!((e[[0, 1]] - d0 * c64::new(1.0, 0.5)).norm() < 1e-12, "super [0] = {}", e[[0, 1]]);
    let fp = fp_expm(&e);
    let ref_fp = c64::new(1.0764963134313217, 0.08113327525066294);
    assert!((fp - ref_fp).norm() < 1e-9, "fp expm T3c = {fp:?}");

    // the Parlett plan fixture (rng(8), rng(9), +3I): expm and the Schur
    // path `funm(A, exp)` agree
    let t4c = rt::asarray((
        vec![
            c64::new(1.261733601503118, -0.8028369359828766),
            c64::new(-1.3366427931811324, 0.2428499070790021),
            c64::new(-1.361106708564987, -1.656345427042233),
            c64::new(-0.3516171312784098, 0.656104877556666),
            c64::new(0.0, 0.0),
            c64::new(2.811102803915392, -0.452611003007899),
            c64::new(-0.957229228096346, 0.4304857455543092),
            c64::new(0.8936001849299788, 0.250932569084182),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(3.7674701130947077, -2.032552427456725),
            c64::new(-0.0530297787572677, 1.4104234840116703),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(3.610351145830187, 0.2777805269753827),
        ],
        [4, 4].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let e = rt::linalg::expm(t4c.view());
    let fp = fp_expm(&e);
    let ref_fp = c64::new(17.382277430213634, 56.94643920863096);
    assert!((fp - ref_fp).norm() < 1e-9, "fp expm T4c = {fp:?}");
    let f: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((t4c.view(), |x: &c64| x.exp()));
    let f = match f {
        MatrixFunctionResult::Complex(f) => f,
        _ => panic!("non-exhaustive"),
    };
    assert!(rt::allclose(f.view(), e.view(), Some(1e-9)), "funm(T4c, exp) != expm(T4c)");
}

#[test]
fn test_expm_degree_arms() {
    // `(m, s)` of a row-major buffer, SciPy 1.18.1 `pick_pade_structure_z`
    let device = DeviceBLAS::default();
    let pick = |a: &[c64], n: usize| {
        let col: Vec<c64> = (0..n).flat_map(|j| (0..n).map(move |i| a[i * n + j])).collect();
        let prep = rstsr_blas_traits::matfun::expm::pick_pade_structure(&col, n, &device).unwrap();
        (prep.m, prep.s)
    };
    // the f64 `BIG` fixture made complex (imaginary part = re / 10)
    let big_re: [f64; 25] = [
        3.3815658597972735,
        -17.677888585365597,
        -30.47872223423775,
        13.173099919547399,
        17.29043007620337,
        -17.677888585365597,
        8.26566527786484,
        -1.3455760939833836,
        0.5715785950270913,
        10.014931368959994,
        -30.47872223423775,
        -1.3455760939833836,
        -14.77376990671183,
        2.8357522837360736,
        -1.4210138283182907,
        13.173099919547399,
        0.5715785950270912,
        2.8357522837360736,
        46.14575384464797,
        20.004826439607903,
        17.29043007620337,
        10.014931368959994,
        -1.4210138283182898,
        20.004826439607903,
        -7.019215075598275,
    ];
    let big: Vec<c64> = big_re.iter().map(|&v| c64::new(v, v / 10.0)).collect();
    let scaled = |f: f64| big.iter().map(|v| v * f).collect::<Vec<_>>();
    assert_eq!(pick(&scaled(1e-5), 5), (3, 0));
    assert_eq!(pick(&scaled(1e-3), 5), (5, 0));
    assert_eq!(pick(&scaled(1e-2), 5), (7, 0));
    assert_eq!(pick(&scaled(2.5e-2), 5), (9, 0));
    assert_eq!(pick(&big, 5), (13, 4));
    // the l-chain drive on the complex nilpotent block
    let mut chain = vec![c64::new(0.0, 0.0); 32 * 32];
    for i in 0..26 {
        chain[i * 32 + i + 1] = c64::new(2.0_f64.powi(20), 0.0);
    }
    assert_eq!(pick(&chain, 32), (13, 18));
}

#[test]
fn test_expm_nilpotent_scaling() {
    let device = DeviceBLAS::default();
    // the complex 26-chain nilpotent block at 32 against the exact series
    let n = 32usize;
    let mut buf = vec![c64::new(0.0, 0.0); n * n];
    for i in 0..26 {
        buf[i * n + i + 1] = c64::new(2.0_f64.powi(20), 2.0_f64.powi(19));
    }
    let a = rt::asarray((buf, [n, n].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(a.view());
    let one = c64::new(1.0, 0.0);
    let mut t_raw = vec![c64::new(0.0, 0.0); n * n];
    let mut r_raw = vec![c64::new(0.0, 0.0); n * n];
    for k in 0..n {
        t_raw[k * n + k] = one;
        r_raw[k * n + k] = one;
    }
    for k in 1..=26 {
        let t = rt::asarray((t_raw.clone(), [n, n].c(), &device)).into_dim::<Ix2>().into_owned();
        let next = rt::matmul(t.view(), a.view()).into_owned();
        let scale = 1.0 / k as f64;
        t_raw = next.raw().iter().map(|v| v * scale).collect();
        for (r_v, t_v) in r_raw.iter_mut().zip(t_raw.iter()) {
            *r_v += *t_v;
        }
    }
    let scale = r_raw.iter().fold(0.0_f64, |m, v| m.max(v.norm()));
    let err = e.raw().iter().zip(r_raw.iter()).fold(0.0_f64, |m, (x, y)| m.max((x - y).norm()));
    assert!(err / scale < 1e-13, "rel err = {}", err / scale);
}

#[test]
fn test_expm_identities() {
    let device = DeviceBLAS::default();
    // expm(logm(A)) == A on the complex triangular fixture
    let t3c = rt::asarray((
        vec![
            c64::new(0.5, 0.2),
            c64::new(1.0, 0.5),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.5, 0.2),
            c64::new(2.0, -1.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(1.2, -0.3),
        ],
        [3, 3].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let l: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(t3c.view());
    let l = match l {
        MatrixFunctionResult::Complex(l) => l,
        _ => panic!("non-exhaustive"),
    };
    let e = rt::linalg::expm(l.view());
    assert!(rt::allclose(e.view(), t3c.view(), Some(1e-12)), "expm(logm(T3c)) != T3c");
}

#[test]
fn test_expm_layout_and_stack() {
    let device = DeviceBLAS::default();
    // the f-order creation of row-major data is the transpose: feed the
    // transposed memory order so both tensors hold the same logical matrix
    let a_f = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, 0.5), c64::new(1.0, -1.0), c64::new(3.0, 2.0)],
        [2, 2].f(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let a_c = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, -1.0), c64::new(1.0, 0.5), c64::new(3.0, 2.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let ef = rt::linalg::expm(a_f.view());
    let ec = rt::linalg::expm(a_c.view());
    assert!(rt::allclose(ef.view(), ec.view(), Some(1e-13)), "the f/c layout parity");

    // a batch of two against the single-slice values
    let stack = rt::asarray((
        vec![
            c64::new(4.0, 9.0),
            c64::new(1.0, 16.0),
            c64::new(1.0, 25.0),
            c64::new(1.0, 36.0),
            c64::new(0.3, 0.7),
            c64::new(0.0, 0.0),
            c64::new(-0.2, 0.1),
            c64::new(0.5, -0.3),
        ],
        [2, 2, 2].c(),
        &device,
    ))
    .into_dim::<Ix3>()
    .into_owned();
    let eb = rt::linalg::expm(stack.view()).into_owned();
    let slice0 = rt::asarray((
        vec![c64::new(4.0, 9.0), c64::new(1.0, 16.0), c64::new(1.0, 25.0), c64::new(1.0, 36.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let es = rt::linalg::expm(slice0.view());
    assert!(
        rt::allclose(eb.i((0, .., ..)).into_dim::<Ix2>().view(), es.view(), Some(1e-13)),
        "the batch vs single parity"
    );
}

#[test]
fn test_expm_owned_inputs() {
    let device = DeviceBLAS::default();
    // a view input is only read
    let a = rt::asarray((
        vec![c64::new(4.0, 1.0), c64::new(1.0, -1.0), c64::new(1.0, 0.5), c64::new(9.0, 2.0)],
        [2, 2].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let a_snapshot = a.raw().clone();
    let e_view = rt::linalg::expm(a.view());
    assert_eq!(*a.raw(), a_snapshot, "a view input is not touched");

    // an owned input is consumed as the conversion scratch; the value is the same
    let a_owned = a.clone();
    let e_owned = rt::linalg::expm(a_owned);
    assert!(rt::allclose(e_view.view(), e_owned.view(), Some(1e-13)), "the owned vs view parity");
}

#[test]
fn test_expm_zero_size() {
    let device = DeviceBLAS::default();
    let empty: Tensor<c64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(empty.view());
    assert_eq!(e.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<c64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let e = rt::linalg::expm(empty_batch.view()).into_owned();
    assert_eq!(e.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}

#[test]
fn test_expm_errors() {
    let device = DeviceBLAS::default();
    // ndim < 2
    let v = rt::asarray((vec![c64::new(1.0, 2.0), c64::new(3.0, 4.0)], [2], &device)).into_dim::<Ix1>().into_owned();
    let err = rt::linalg::expm_f(v.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

    // a non-square slice
    let a = rt::asarray((
        vec![
            c64::new(1.0, 0.0),
            c64::new(2.0, 0.0),
            c64::new(3.0, 0.0),
            c64::new(4.0, 0.0),
            c64::new(5.0, 0.0),
            c64::new(6.0, 0.0),
        ],
        [2, 3].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let err = rt::linalg::expm_f(a.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
}
