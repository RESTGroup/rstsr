//! n-dim `expm` conformance on the BLAS device: the 1024 fingerprints, the
//! small fixtures against SciPy 1.18.1, the triangular refresh closed
//! forms, the nilpotent series cells (the estimator boundary at `n = 400`),
//! the carried identities (`expm(logm(A))`, `funm(A, exp)`), the degree
//! arms (`(m, s)` against SciPy's `pick_pade_structure`), the batch and
//! layout parity, the owned-input rule, the zero-size cells and the error
//! cells.

use super::*;
use rstsr::prelude::linalg::*;
use rstsr_core::prelude_dev::RSTSRError;

/// The fingerprint of a row-major ravel of the result (the validator's
/// formula; the device tensors are built in the device order).
fn fp_expm(x: &Tensor<f64, DeviceBLAS, Ix2>) -> f64 {
    fingerprint(&x.to_contig_f(RowMajor).unwrap().into_owned())
}

/// A dense symmetric 5x5 with eigenvalues near +-60 (the degree-arm and
/// the theta-driven scaling fixture; row-major).
const BIG: [f64; 25] = [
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

#[test]
fn test_expm() {
    let device = DeviceBLAS::default();
    // b-f64 made SPD (the schur-family fixture); the result is huge, the
    // assert is relative
    let b: Vec<f64> = get_vec::<f64>('b')[..1024 * 1024].to_vec();
    let mut buf = b.clone();
    for j in 0..1024 {
        buf[j * 1024 + j] = b[j * 1024 + j].abs();
        for i in 0..j {
            let v = b[i * 1024 + j];
            buf[i * 1024 + j] = v;
            buf[j * 1024 + i] = v;
        }
    }
    let spd = rt::asarray((buf, [1024, 1024].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(spd.view());
    let fp = fp_expm(&e);
    let ref_fp = -1.5974377075178114e+27_f64;
    assert!((fp - ref_fp).abs() < 1e-10 * ref_fp.abs(), "fp expm b-spd = {fp:.10e}");

    // the a-f64 manifest at 1024 (a large-norm Gaussian)
    let a: Vec<f64> = get_vec::<f64>('a')[..1024 * 1024].to_vec();
    let a = rt::asarray((a, [1024, 1024].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(a.view());
    let fp = fp_expm(&e);
    let ref_fp = 19826484069161.39_f64;
    assert!((fp - ref_fp).abs() < 1e-10 * ref_fp.abs(), "fp expm a-f64 = {fp:.10e}");

    // the SciPy docstring fixture [[1, 3], [1, 4]]
    let a2 = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(a2.view());
    let expected: [[f64; 2]; 2] = [[21.818928856739998, 78.05063086318573], [26.01687695439524, 99.86955971992576]];
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (e[[i, j]] - expected[i][j]).abs() < 1e-9 * expected[i][j].abs().max(1.0),
                "[{i},{j}] = {}",
                e[[i, j]]
            );
        }
    }
    let fp = fp_expm(&e);
    assert!((fp - -45.70709111634217).abs() < 1e-8, "fp expm docstring = {fp:.17}");
}

#[test]
fn test_expm_relations() {
    let device = DeviceBLAS::default();
    // 1 x 1: the scalar branch
    let one = rt::asarray((vec![2.0], [1, 1].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(one.view());
    assert!((e[[0, 0]] - 2.0_f64.exp()).abs() < 1e-12, "1x1 = {}", e[[0, 0]]);

    // diagonal: the scalar branch of every diagonal entry
    let d = rt::asarray((vec![2.0, 0.0, 0.0, -1.5], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(d.view());
    assert!((e[[0, 0]] - 2.0_f64.exp()).abs() < 1e-12);
    assert!(e[[0, 1]].abs() < 1e-30 && e[[1, 0]].abs() < 1e-30);
    assert!((e[[1, 1]] - (-1.5_f64).exp()).abs() < 1e-12);

    // the nilpotent 3-chain: the exact finite series
    let n3 = rt::asarray((vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [3, 3].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let e = rt::linalg::expm(n3.view());
    let expected: [[f64; 3]; 3] = [[1.0, 1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((e[[i, j]] - expected[i][j]).abs() < 1e-12, "[{i},{j}] = {}", e[[i, j]]);
        }
    }

    // the funm fixture at the full and a small norm (the degree arms)
    let av: Vec<f64> = get_vec::<f64>('a')[..25].to_vec();
    let mut sym5 = vec![0.0_f64; 25];
    for j in 0..5 {
        for i in 0..5 {
            sym5[i * 5 + j] = av[i * 5 + j] + av[j * 5 + i];
        }
    }
    for k in 0..5 {
        sym5[k * 5 + k] += 10.0;
    }
    let sym5 = rt::asarray((sym5.clone(), [5, 5].c(), &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(sym5.view());
    let fp = fp_expm(&e);
    assert!((fp - 1276399.0449210564).abs() < 1e-3, "fp expm sym5 = {fp:.10}");
    let small = rt::asarray((sym5.raw().iter().map(|v| v * 1e-3).collect::<Vec<_>>(), [5, 5].c(), &device))
        .into_dim::<Ix2>()
        .into_owned();
    let e = rt::linalg::expm(small.view());
    let fp = fp_expm(&e);
    assert!((fp - 3.92841459921127).abs() < 1e-8, "fp expm small5 = {fp:.17}");

    // the theta-driven scaling on a dense 5x5 with +-60 eigenvalues
    let big = rt::asarray((BIG.to_vec(), [5, 5].c(), &device)).into_dim::<Ix2>().into_owned();

    let e = rt::linalg::expm(big.view());
    let fp = fp_expm(&e);
    let ref_fp = 3.568781449300351e+25_f64;
    assert!((fp - ref_fp).abs() < 1e-10 * ref_fp.abs(), "fp expm big-norm = {fp:.17e}");
}

#[test]
fn test_expm_degree_arms() {
    // `(m, s)` of a row-major buffer, SciPy 1.18.1 `pick_pade_structure`
    let pick = |a: &[f64], n: usize| {
        let device = DeviceBLAS::default();
        let col: Vec<f64> = (0..n).flat_map(|j| (0..n).map(move |i| a[i * n + j])).collect();
        let prep = rstsr_blas_traits::matfun::expm::pick_pade_structure(&col, n, &device).unwrap();
        (prep.m, prep.s)
    };
    let scaled = |f: f64| BIG.iter().map(|v| v * f).collect::<Vec<_>>();
    // the five degrees on `BIG` and its scalings
    assert_eq!(pick(&scaled(1e-5), 5), (3, 0));
    assert_eq!(pick(&scaled(1e-3), 5), (5, 0));
    assert_eq!(pick(&scaled(1e-2), 5), (7, 0));
    assert_eq!(pick(&scaled(2.5e-2), 5), (9, 0));
    // the theta-driven scaling (eta4 / theta13 = 2^3.9)
    assert_eq!(pick(&BIG, 5), (13, 4));
    // the nilpotent 26-chain at 2^20: eta4 = 2^20 drives s = 18, the
    // |A|^27 estimate vanishes (n = 400 crosses SciPy's estimator boundary;
    // the exact norms give the same choice)
    for n in [32usize, 400] {
        let mut chain = vec![0.0_f64; n * n];
        for i in 0..26 {
            chain[i * n + i + 1] = 2.0_f64.powi(20);
        }
        assert_eq!(pick(&chain, n), (13, 18), "n = {n}");
    }
}

#[test]
fn test_expm_triangular_refresh() {
    let device = DeviceBLAS::default();
    // the exact diagonal and first off-diagonal (Fragment 2.1), upper and
    // lower; the repeated diagonal takes the limit branch
    let t4 = rt::asarray((
        vec![1.0, 2.0, 0.5, 0.0, 0.0, 1.0, 3.0, 0.25, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, -2.0],
        [4, 4].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let e = rt::linalg::expm(t4.view());
    let e_const = core::f64::consts::E;
    for i in 0..3 {
        assert!((e[[i, i]] - e_const).abs() < 1e-13, "diag [{i},{i}] = {}", e[[i, i]]);
    }
    assert!((e[[3, 3]] - (-2.0_f64).exp()).abs() < 1e-14);
    let want = [2.0 * e_const, 3.0 * e_const, 4.0 * ((-2.0_f64).exp() - e_const) / -3.0];
    for (k, w) in want.iter().enumerate() {
        assert!((e[[k, k + 1]] - w).abs() < 1e-11, "super [{k}] = {} vs {w}", e[[k, k + 1]]);
    }
    let fp = fp_expm(&e);
    assert!((fp - 6.298987294522673).abs() < 1e-8, "fp expm T4 = {fp:.17}");

    let l4 = rt::asarray((
        vec![1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.5, 3.0, 1.0, 0.0, 0.0, 0.25, 4.0, -2.0],
        [4, 4].c(),
        &device,
    ))
    .into_dim::<Ix2>()
    .into_owned();
    let e = rt::linalg::expm(l4.view());
    let fp = fp_expm(&e);
    assert!((fp - 2.4475297338399136).abs() < 1e-8, "fp expm L4 = {fp:.17}");
    assert!((e[[1, 0]] - 2.0 * e_const).abs() < 1e-11);
}

#[test]
fn test_expm_nilpotent_scaling() {
    let device = DeviceBLAS::default();
    // the 26-chain nilpotent block at 32 and 400 against the exact finite
    // series (n = 400 crosses SciPy's estimator boundary; the l-chain
    // scaling must reproduce it)
    for n in [32usize, 400] {
        let mut buf = vec![0.0_f64; n * n];
        for i in 0..26 {
            buf[i * n + i + 1] = 2.0_f64.powi(20);
        }
        let a = rt::asarray((buf, [n, n].c(), &device)).into_dim::<Ix2>().into_owned();
        let e = rt::linalg::expm(a.view());
        // the series r = sum_k a^k / k!, k <= 26; each term through the
        // device matmul, the accumulation on the raw buffers
        let mut t_raw = vec![0.0_f64; n * n];
        let mut r_raw = vec![0.0_f64; n * n];
        for k in 0..n {
            t_raw[k * n + k] = 1.0;
            r_raw[k * n + k] = 1.0;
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
        let scale = r_raw.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let err = e.raw().iter().zip(r_raw.iter()).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(err / scale < 1e-13, "n = {n}: rel err = {}", err / scale);
    }
}

#[test]
fn test_expm_identities() {
    let device = DeviceBLAS::default();
    // expm(logm(A)) == A on the docstring fixture and the positive-spectrum
    // sym5; funm(A, exp) == expm(A)
    let a2 = rt::asarray((vec![1.0, 3.0, 1.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let l: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(a2.view());
    let l = match l {
        MatrixFunctionResult::Real(l) => l,
        _ => panic!("the docstring logm stays real"),
    };
    let e = rt::linalg::expm(l.view());
    assert!(rt::allclose(e.view(), a2.view(), Some(1e-10)), "expm(logm(A2)) != A2");

    let av: Vec<f64> = get_vec::<f64>('a')[..25].to_vec();
    let mut sym5 = vec![0.0_f64; 25];
    for j in 0..5 {
        for i in 0..5 {
            sym5[i * 5 + j] = av[i * 5 + j] + av[j * 5 + i];
        }
    }
    for k in 0..5 {
        sym5[k * 5 + k] += 10.0;
    }
    let sym5 = rt::asarray((sym5, [5, 5].c(), &device)).into_dim::<Ix2>().into_owned();
    let l: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> = rt::linalg::logm(sym5.view());
    let l = match l {
        MatrixFunctionResult::Real(l) => l,
        _ => panic!("the sym5 logm stays real"),
    };
    let e = rt::linalg::expm(l.view());
    assert!(rt::allclose(e.view(), sym5.view(), Some(1e-9)), "expm(logm(sym5)) != sym5");

    let e_ref = rt::linalg::expm(a2.view());
    let f: MatrixFunctionResult<Tensor<_, DeviceBLAS, _>, Tensor<_, DeviceBLAS, _>> =
        rt::linalg::funm((a2.view(), |x: &num::Complex<f64>| x.exp()));
    let f = match f {
        MatrixFunctionResult::Real(f) => f,
        _ => panic!("exp of A2 stays real"),
    };
    assert!(rt::allclose(f.view(), e_ref.view(), Some(1e-9)), "funm(A2, exp) != expm(A2)");
}

#[test]
fn test_expm_layout_and_stack() {
    let device = DeviceBLAS::default();
    // the logical matrix [[4, 1], [1.5, 3]] in both memory orders (the
    // f-order creation of row-major data is the transpose)
    let a_f = rt::asarray((vec![4.0, 1.5, 1.0, 3.0], [2, 2].f(), &device)).into_dim::<Ix2>().into_owned();
    let a_c = rt::asarray((vec![4.0, 1.0, 1.5, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let ef = rt::linalg::expm(a_f.view());
    let ec = rt::linalg::expm(a_c.view());
    assert!(rt::allclose(ef.view(), ec.view(), Some(1e-13)), "the f/c layout parity");

    // a batch of two against the single-slice values
    let stack = rt::asarray((vec![4.0, 9.0, 1.0, 16.0, 1.0, 25.0, 1.0, 36.0], [2, 2, 2].c(), &device))
        .into_dim::<Ix3>()
        .into_owned();
    let eb = rt::linalg::expm(stack.view()).into_owned();
    let slice0 = rt::asarray((vec![4.0, 9.0, 1.0, 16.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
    let es = rt::linalg::expm(slice0.view());
    assert!(
        rt::allclose(eb.i((0, .., ..)).into_dim::<Ix2>().view(), es.view(), Some(1e-13)),
        "the batch vs single parity"
    );

    // a batch of three 1 x 1 slices against the scalar values (every slice:
    // a size-1 slice at a batch offset is trivially f-contiguous, so the
    // raw buffer must still be gathered from its offset)
    let s111 = rt::asarray((vec![2.0, 5.0, 9.0], [3, 1, 1].c(), &device)).into_dim::<Ix3>().into_owned();
    let e111 = rt::linalg::expm(s111.view()).into_owned();
    for (k, v) in [2.0_f64, 5.0, 9.0].into_iter().enumerate() {
        let got = e111.i((k, .., ..)).into_dim::<Ix2>().into_owned();
        assert!((got[[0, 0]] - v.exp()).abs() < 1e-12 * v.exp(), "expm 1x1 batch[{k}] = {}", got[[0, 0]]);
    }
}

#[test]
fn test_expm_owned_inputs() {
    let device = DeviceBLAS::default();
    // a view input is only read
    let a = rt::asarray((vec![4.0, 1.0, 1.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_owned();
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
    let empty: Tensor<f64, DeviceBLAS, Ix2> = rt::zeros(([0usize, 0], &device)).into_dim::<Ix2>().into_owned();
    let e = rt::linalg::expm(empty.view());
    assert_eq!(e.shape(), &[0, 0], "the (0, 0) cell");

    let empty_batch: Tensor<f64, DeviceBLAS, Ix3> = rt::zeros(([2usize, 0, 0], &device)).into_dim::<Ix3>().into_owned();
    let e = rt::linalg::expm(empty_batch.view()).into_owned();
    assert_eq!(e.shape(), &[2, 0, 0], "the (2, 0, 0) cell");
}

#[test]
fn test_expm_errors() {
    let device = DeviceBLAS::default();
    // ndim < 2
    let v = rt::asarray((vec![1.0, 2.0], [2], &device)).into_dim::<Ix1>().into_owned();
    let err = rt::linalg::expm_f(v.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

    // a non-square slice
    let a = rt::asarray((vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device)).into_dim::<Ix2>().into_owned();
    let err = rt::linalg::expm_f(a.view()).unwrap_err();
    assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
}
