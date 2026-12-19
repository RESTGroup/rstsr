//! `doc_draft` twins for the [`slogdet`](rstsr_linalg_traits::traits_def::slogdet)
//! anchor docstring (`src/docs/slogdet.md`) and for
//! [`SLogDetResult`](rstsr_linalg_traits::traits_def::SLogDetResult).
//!
//! Every displayed output of that docstring originates here: the tests print
//! the value and assert the exact `Display` string, and numerical results are
//! checked with shape-checked `rt::allclose` and `sign * exp(logabsdet) == det`.

use rstsr::prelude::linalg::SLogDetResult;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `rt::allclose`.
macro_rules! assert_allclose {
    ($a:expr, $b:expr, $tol:expr) => {{
        let (a, b) = (&$a, &$b);
        let (av, bv) = (a.view(), b.view());
        assert_eq!(
            av.shape().as_slice(),
            bv.shape().as_slice(),
            "shape mismatch: {:?} vs {:?}",
            av.shape(),
            bv.shape()
        );
        assert!(rt::allclose(&av, &bv, Some($tol)), "element mismatch, shapes {:?} vs {:?}", av.shape(), bv.shape());
    }};
}

/// One complex `slogdet` case: `(name, data, sign, logabsdet, expected sign, expected logabsdet)`.
type SLogDetCase = (&'static str, Vec<num::Complex<f64>>, &'static str, &'static str, num::Complex<f64>, f64);

mod doc_slogdet {
    use super::*;

    #[test]
    fn doc_slogdet_basic_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // upper triangular `[[1, 2], [0, -2]]`, determinant `-2`:
        // `sign = -1`, `logabsdet = ln(2)`.
        let a = rt::asarray((vec![1.0_f64, 2.0, 0.0, -2.0], [2, 2].c(), &device));

        let result: SLogDetResult<_, _> = rt::linalg::slogdet(&a);
        let sign = &result.sign;
        let logabsdet = &result.logabsdet;

        println!("sign:\n{sign}");
        assert_eq!(format!("{sign}"), "-1");
        println!("logabsdet:\n{logabsdet}");
        assert_eq!(format!("{logabsdet}"), "0.6931471805599453");
        println!("sign shape: {:?}", sign.shape());
        assert_eq!(format!("{:?}", sign.shape()), "[]");
        println!("logabsdet shape: {:?}", logabsdet.shape());
        assert_eq!(format!("{:?}", logabsdet.shape()), "[]");
        assert_eq!(sign.ndim(), 0);
        assert_eq!(logabsdet.ndim(), 0);
        assert_eq!(sign.to_scalar(), -1.0);
        assert_eq!(logabsdet.to_scalar(), 2.0_f64.ln());
        assert_eq!(logabsdet.to_scalar(), std::f64::consts::LN_2);

        // invariants: `sign * exp(logabsdet) == det(a)` and `det` is the
        // product of the diagonal for a triangular input
        let exp_log = rt::exp(&result.logabsdet);
        let recon = &result.sign * &exp_log;
        assert_allclose!(recon, rt::linalg::det(&a), 1e-12);
        assert_eq!(rt::linalg::det(&a).to_scalar(), 1.0 * (-2.0));

        // tuple conversion, both directions
        let (sign_t, log_t) = rt::linalg::slogdet(&a).into();
        println!("tuple sign:\n{sign_t}");
        assert_eq!(format!("{sign_t}"), "-1");
        let rebuilt: SLogDetResult<_, _> = (sign_t, log_t).into();
        println!("rebuilt logabsdet:\n{}", rebuilt.logabsdet);
        assert_eq!(format!("{}", rebuilt.logabsdet), "0.6931471805599453");

        // fallible spelling and a 1x1 input
        let r_f = rt::linalg::slogdet_f(&a).unwrap();
        println!("fallible sign: {}", r_f.sign);
        assert_eq!(format!("{}", r_f.sign), "-1");
        let one = rt::asarray((vec![4.0_f64], [1, 1].c(), &device));
        let r1 = rt::linalg::slogdet(&one);
        println!("1x1 sign: {}", r1.sign);
        assert_eq!(format!("{}", r1.sign), "1");
        println!("1x1 logabsdet: {}", r1.logabsdet);
        assert_eq!(format!("{}", r1.logabsdet), "1.3862943611198906");
        assert_eq!(format!("{:?}", r1.sign.shape()), "[]");
        assert_eq!(format!("{:?}", r1.logabsdet.shape()), "[]");
    }

    #[test]
    fn doc_slogdet_complex_both() {
        let ci = num::Complex::new;
        let cases: Vec<SLogDetCase> = vec![
            // diagonal `[[i, 0], [0, 2]]`: det `2i`, sign `i`, log|det| `ln 2`
            (
                "diag(i,2)",
                vec![ci(0.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(2.0, 0.0)],
                "0+1i",
                "0.6931471805599453",
                ci(0.0, 1.0),
                std::f64::consts::LN_2,
            ),
            // upper triangular `[[i, 1], [0, i]]`: det `-1`, sign `-1`, log 0
            (
                "upper [[i,1],[0,i]]",
                vec![ci(0.0, 1.0), ci(1.0, 0.0), ci(0.0, 0.0), ci(0.0, 1.0)],
                "-1+0i",
                "0",
                ci(-1.0, 0.0),
                0.0,
            ),
            // real-valued complex `diag(2, -3)`: det `-6`, sign `-1+0i`
            (
                "diag(2,-3)",
                vec![ci(2.0, 0.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(-3.0, 0.0)],
                "-1+0i",
                "1.791759469228055",
                ci(-1.0, 0.0),
                1.791759469228055,
            ),
        ];

        macro_rules! run_cases {
            ($device:expr, $label:expr) => {{
                let device = $device;
                for (name, data, exp_sign_str, exp_log_str, exp_sign, exp_log) in cases.clone() {
                    let a = rt::asarray((data, [2, 2].c(), &device));
                    let r: SLogDetResult<_, _> = rt::linalg::slogdet(&a);
                    println!("{} {name}: sign={} logabsdet={}", $label, r.sign, r.logabsdet);
                    assert_eq!(format!("{}", r.sign), exp_sign_str, "{name} sign");
                    assert_eq!(format!("{}", r.logabsdet), exp_log_str, "{name} logabsdet");
                    assert_eq!(format!("{:?}", r.sign.shape()), "[]");
                    assert_eq!(format!("{:?}", r.logabsdet.shape()), "[]");
                    // the sign is complex for complex input; logabsdet is real
                    let s: num::Complex<f64> = r.sign.to_scalar();
                    let l: f64 = r.logabsdet.to_scalar();
                    assert!((s - exp_sign).norm() < 1e-12, "{name} sign value");
                    assert!((l - exp_log).abs() < 1e-12, "{name} logabsdet value");
                    // invariant: sign * exp(logabsdet) == det(a)
                    let det = rt::linalg::det(&a);
                    let recon = s * l.exp();
                    assert!((recon - det.to_scalar()).norm() < 1e-12, "{name} reconstruction");
                }
            }};
        }

        run_cases!(DeviceFaer::default(), "Faer");
        run_cases!(DeviceOpenBLAS::default(), "OpenBLAS");
    }

    #[test]
    fn doc_slogdet_singular_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);

        // Rank-deficient input whose elimination reaches a zero pivot: Faer
        // returns `sign = 0` and `logabsdet = -inf` without an error.
        let sing = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &device));
        let r = rt::linalg::slogdet(&sing);
        println!("singular sign: {}", r.sign);
        println!("singular logabsdet: {}", r.logabsdet);
        assert_eq!(format!("{}", r.sign), "0");
        assert_eq!(format!("{}", r.logabsdet), "-inf");
        assert_eq!(r.sign.to_scalar(), 0.0);
        assert!(!r.sign.to_scalar().is_sign_negative());
        assert!(r.logabsdet.to_scalar() == f64::NEG_INFINITY);
        assert!(rt::linalg::slogdet_f(sing.view()).is_ok());

        let sing2 = rt::asarray((vec![2.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &device));
        let r2 = rt::linalg::slogdet(&sing2);
        println!("singular 2 sign: {}", r2.sign);
        assert_eq!(format!("{}", r2.sign), "0");
        assert_eq!(format!("{}", r2.logabsdet), "-inf");
        assert!(rt::linalg::slogdet_f(sing2.view()).is_ok());

        // Not a uniform contract on Faer: an all-zero matrix yields NaN for
        // both outputs.
        let zero = rt::asarray((vec![0.0_f64; 4], [2, 2].c(), &device));
        let rz = rt::linalg::slogdet(&zero);
        println!("zero matrix sign: {}", rz.sign);
        println!("zero matrix logabsdet: {}", rz.logabsdet);
        assert_eq!(format!("{}", rz.sign), "NaN");
        assert_eq!(format!("{}", rz.logabsdet), "NaN");
        assert!(rz.sign.to_scalar().is_nan());
        assert!(rz.logabsdet.to_scalar().is_nan());
        assert!(rt::linalg::slogdet_f(zero.view()).is_ok());

        // Complex rank-deficient input: complex zero sign, real -inf log.
        let ci = num::Complex::new;
        let csing = rt::asarray((vec![ci(1.0, 0.0), ci(2.0, 0.0), ci(2.0, 0.0), ci(4.0, 0.0)], [2, 2].c(), &device));
        let rc = rt::linalg::slogdet(&csing);
        println!("complex singular sign: {}", rc.sign);
        println!("complex singular logabsdet: {}", rc.logabsdet);
        assert_eq!(format!("{}", rc.sign), "0+0i");
        assert_eq!(format!("{}", rc.logabsdet), "-inf");
        assert!(rc.sign.to_scalar() == ci(0.0, 0.0));
        assert!(rc.logabsdet.to_scalar() == f64::NEG_INFINITY);
    }

    #[test]
    fn doc_slogdet_orders_faer() {
        // RowMajor: matrix axes are the trailing two, batch leads. The two
        // matrices are `[[1, 2], [0, -2]]` (sign -1, log ln 2) and
        // `[[2, 0], [0, 2]]` (sign 1, log 2 ln 2).
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let row_data = vec![1.0_f64, 2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        let stack_row = rt::asarray((row_data, [2, 2, 2].c(), &row_device));
        let r_row = rt::linalg::slogdet(&stack_row);
        println!("row-major sign:\n{}", r_row.sign);
        assert_eq!(format!("{}", r_row.sign), "[ -1 1]");
        println!("row-major logabsdet:\n{}", r_row.logabsdet);
        assert_eq!(format!("{}", r_row.logabsdet), "[ 0.6931471805599453 1.3862943611198906]");
        println!("row-major sign shape: {:?}", r_row.sign.shape());
        assert_eq!(format!("{:?}", r_row.sign.shape()), "[2]");
        println!("row-major logabsdet shape: {:?}", r_row.logabsdet.shape());
        assert_eq!(format!("{:?}", r_row.logabsdet.shape()), "[2]");
        for k in 0..2 {
            let rk = rt::linalg::slogdet(&stack_row.i((k, .., ..)));
            assert_eq!(format!("{}", rk.sign), format!("{}", r_row.sign.i(k)));
            assert_eq!(format!("{}", rk.logabsdet), format!("{}", r_row.logabsdet.i(k)));
        }
        let recon_row = &r_row.sign * &rt::exp(&r_row.logabsdet);
        assert_allclose!(recon_row, rt::linalg::det(&stack_row), 1e-12);

        // ColMajor: matrix axes are the leading two, batch trails.
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let col_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        let stack_col = rt::asarray((col_data, [2, 2, 2].f(), &col_device));
        let r_col = rt::linalg::slogdet(&stack_col);
        println!("column-major sign:\n{}", r_col.sign);
        assert_eq!(format!("{}", r_col.sign), "[ -1 1]");
        println!("column-major logabsdet:\n{}", r_col.logabsdet);
        assert_eq!(format!("{}", r_col.logabsdet), "[ 0.6931471805599453 1.3862943611198906]");
        println!("column-major sign shape: {:?}", r_col.sign.shape());
        assert_eq!(format!("{:?}", r_col.sign.shape()), "[2]");
        println!("column-major logabsdet shape: {:?}", r_col.logabsdet.shape());
        assert_eq!(format!("{:?}", r_col.logabsdet.shape()), "[2]");
        for k in 0..2 {
            let rk = rt::linalg::slogdet(&stack_col.i((.., .., k)));
            assert_eq!(format!("{}", rk.sign), format!("{}", r_col.sign.i(k)));
            assert_eq!(format!("{}", rk.logabsdet), format!("{}", r_col.logabsdet.i(k)));
        }
        let recon_col = &r_col.sign * &rt::exp(&r_col.logabsdet);
        assert_allclose!(recon_col, rt::linalg::det(&stack_col), 1e-12);

        // Shape [2, 2, 3] is three 2x2 matrices under ColMajor (batch shape
        // [3]); under RowMajor the matrix axes are non-square (2x3).
        let col3_data = vec![
            1.0_f64, 0.0, 2.0, -2.0, // [[1, 2], [0, -2]], det -2
            2.0, 0.0, 0.0, 2.0, // [[2, 0], [0, 2]], det 4
            1.0, 0.0, 0.0, 4.0, // [[1, 0], [0, 4]], det 4
        ];
        let col3 = rt::asarray((col3_data, [2, 2, 3].f(), &col_device));
        let r_col3 = rt::linalg::slogdet(&col3);
        println!("column-major [2, 2, 3] sign:\n{}", r_col3.sign);
        assert_eq!(format!("{}", r_col3.sign), "[ -1 1 1]");
        println!("column-major [2, 2, 3] logabsdet:\n{}", r_col3.logabsdet);
        assert_eq!(format!("{}", r_col3.logabsdet), "[ 0.6931471805599453 1.3862943611198906 1.3862943611198906]");
        println!("column-major [2, 2, 3] sign shape: {:?}", r_col3.sign.shape());
        assert_eq!(format!("{:?}", r_col3.sign.shape()), "[3]");
        println!("column-major [2, 2, 3] logabsdet shape: {:?}", r_col3.logabsdet.shape());
        assert_eq!(format!("{:?}", r_col3.logabsdet.shape()), "[3]");
        for k in 0..3 {
            let rk = rt::linalg::slogdet(&col3.i((.., .., k)));
            assert_eq!(format!("{}", rk.sign), format!("{}", r_col3.sign.i(k)));
            assert_eq!(format!("{}", rk.logabsdet), format!("{}", r_col3.logabsdet.i(k)));
        }

        let row3 = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
        let err = rt::linalg::slogdet_f(row3.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }

    #[test]
    fn doc_slogdet_ownership() {
        // Faer: read-only, mutable view, and owned inputs all leave the input
        // untouched and return freshly allocated `sign` and `logabsdet`.
        let mut fdev = DeviceFaer::default();
        fdev.set_default_order(RowMajor);
        let af = rt::asarray((vec![1.0_f64, 2.0, 0.0, -2.0], [2, 2].c(), &fdev));
        let af_ref = af.to_owned();
        let af_ptr = af.storage().as_ptr();
        let rf = rt::linalg::slogdet(&af);
        assert_eq!(format!("{}", rf.sign), "-1");
        assert_eq!(format!("{}", rf.logabsdet), "0.6931471805599453");
        assert_ne!(rf.sign.storage().as_ptr(), af_ptr);
        assert_ne!(rf.logabsdet.storage().as_ptr(), af_ptr);
        assert_ne!(rf.sign.storage().as_ptr(), rf.logabsdet.storage().as_ptr());
        assert_allclose!(af.view(), &af_ref, 0.0);

        let mut bf = af.to_owned();
        let bf_ptr = bf.storage().as_ptr();
        let r_mut = rt::linalg::slogdet(bf.view_mut());
        println!("Faer mutable-view result: sign={} logabsdet={}", r_mut.sign, r_mut.logabsdet);
        assert_eq!(format!("{}", r_mut.sign), "-1");
        assert_eq!(format!("{}", r_mut.logabsdet), "0.6931471805599453");
        assert_ne!(r_mut.sign.storage().as_ptr(), bf_ptr);
        assert_ne!(r_mut.logabsdet.storage().as_ptr(), bf_ptr);
        // a mutable view is read-only in practice
        assert_allclose!(bf.view(), &af_ref, 0.0);
        drop(r_mut);

        let owned_f = af.to_owned();
        let owned_f_ptr = owned_f.storage().as_ptr();
        let r_owned = rt::linalg::slogdet(owned_f);
        println!("Faer owned result: sign={} logabsdet={}", r_owned.sign, r_owned.logabsdet);
        assert_eq!(format!("{}", r_owned.sign), "-1");
        assert_eq!(format!("{}", r_owned.logabsdet), "0.6931471805599453");
        assert_ne!(r_owned.sign.storage().as_ptr(), owned_f_ptr);
        assert_ne!(r_owned.logabsdet.storage().as_ptr(), owned_f_ptr);

        // OpenBLAS: the same observations.
        let odev = DeviceOpenBLAS::default();
        let a = rt::asarray((vec![1.0_f64, 2.0, 0.0, -2.0], [2, 2].c(), &odev));
        let a_ref = a.to_owned();
        let a_ptr = a.storage().as_ptr();
        let r = rt::linalg::slogdet(&a);
        println!("OpenBLAS read-only: sign={} logabsdet={}", r.sign, r.logabsdet);
        assert_eq!(format!("{}", r.sign), "-1");
        assert_eq!(format!("{}", r.logabsdet), "0.6931471805599453");
        assert_ne!(r.sign.storage().as_ptr(), a_ptr);
        assert_ne!(r.logabsdet.storage().as_ptr(), a_ptr);
        assert_allclose!(a.view(), &a_ref, 0.0);

        let mut b = a.to_owned();
        let b_ptr = b.storage().as_ptr();
        let r_mut = rt::linalg::slogdet(b.view_mut());
        println!("OpenBLAS mutable-view result: sign={} logabsdet={}", r_mut.sign, r_mut.logabsdet);
        assert_eq!(format!("{}", r_mut.sign), "-1");
        assert_eq!(format!("{}", r_mut.logabsdet), "0.6931471805599453");
        assert_ne!(r_mut.sign.storage().as_ptr(), b_ptr);
        assert_ne!(r_mut.logabsdet.storage().as_ptr(), b_ptr);
        assert_allclose!(b.view(), &a_ref, 0.0);
        drop(r_mut);

        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let r_owned = rt::linalg::slogdet(owned);
        println!("OpenBLAS owned result: sign={} logabsdet={}", r_owned.sign, r_owned.logabsdet);
        assert_eq!(format!("{}", r_owned.sign), "-1");
        assert_eq!(format!("{}", r_owned.logabsdet), "0.6931471805599453");
        assert_ne!(r_owned.sign.storage().as_ptr(), owned_ptr);
        assert_ne!(r_owned.logabsdet.storage().as_ptr(), owned_ptr);

        // a strided read-only view is accepted and leaves the parent untouched
        let parent = rt::asarray((vec![1.0_f64, 2.0, 9.0, 0.0, -2.0, 9.0], [2, 3].c(), &odev));
        let parent_ref = parent.to_owned();
        let r_view = rt::linalg::slogdet(parent.i((.., ..2)));
        println!("OpenBLAS strided view: sign={} logabsdet={}", r_view.sign, r_view.logabsdet);
        assert_eq!(format!("{}", r_view.sign), "-1");
        assert_eq!(format!("{}", r_view.logabsdet), "0.6931471805599453");
        assert_allclose!(parent.view(), &parent_ref, 0.0);
    }

    #[test]
    fn doc_slogdet_orders_openblas() {
        let device = DeviceOpenBLAS::default();
        let row_data = vec![1.0_f64, 2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        let stack_row = rt::asarray((row_data, [2, 2, 2].c(), &device));
        let r_row = rt::linalg::slogdet(&stack_row);
        println!("OpenBLAS row-major sign:\n{}", r_row.sign);
        assert_eq!(format!("{}", r_row.sign), "[ -1 1]");
        println!("OpenBLAS row-major logabsdet:\n{}", r_row.logabsdet);
        assert_eq!(format!("{}", r_row.logabsdet), "[ 0.6931471805599453 1.3862943611198906]");
        assert_eq!(format!("{:?}", r_row.sign.shape()), "[2]");
        assert_eq!(format!("{:?}", r_row.logabsdet.shape()), "[2]");
        for k in 0..2 {
            let rk = rt::linalg::slogdet(&stack_row.i((k, .., ..)));
            assert_eq!(format!("{}", rk.sign), format!("{}", r_row.sign.i(k)));
            assert_eq!(format!("{}", rk.logabsdet), format!("{}", r_row.logabsdet.i(k)));
        }
        let recon_row = &r_row.sign * &rt::exp(&r_row.logabsdet);
        assert_allclose!(recon_row, rt::linalg::det(&stack_row), 1e-12);

        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let col_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        let stack_col = rt::asarray((col_data, [2, 2, 2].f(), &col_device));
        let r_col = rt::linalg::slogdet(&stack_col);
        println!("OpenBLAS column-major sign:\n{}", r_col.sign);
        assert_eq!(format!("{}", r_col.sign), "[ -1 1]");
        println!("OpenBLAS column-major logabsdet:\n{}", r_col.logabsdet);
        assert_eq!(format!("{}", r_col.logabsdet), "[ 0.6931471805599453 1.3862943611198906]");
        assert_eq!(format!("{:?}", r_col.sign.shape()), "[2]");
        assert_eq!(format!("{:?}", r_col.logabsdet.shape()), "[2]");
        for k in 0..2 {
            let rk = rt::linalg::slogdet(&stack_col.i((.., .., k)));
            assert_eq!(format!("{}", rk.sign), format!("{}", r_col.sign.i(k)));
            assert_eq!(format!("{}", rk.logabsdet), format!("{}", r_col.logabsdet.i(k)));
        }
        let recon_col = &r_col.sign * &rt::exp(&r_col.logabsdet);
        assert_allclose!(recon_col, rt::linalg::det(&stack_col), 1e-12);

        let col3_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
        let col3 = rt::asarray((col3_data, [2, 2, 3].f(), &col_device));
        let r_col3 = rt::linalg::slogdet(&col3);
        println!("OpenBLAS column-major [2, 2, 3] sign:\n{}", r_col3.sign);
        assert_eq!(format!("{}", r_col3.sign), "[ -1 1 1]");
        println!("OpenBLAS column-major [2, 2, 3] logabsdet:\n{}", r_col3.logabsdet);
        assert_eq!(format!("{}", r_col3.logabsdet), "[ 0.6931471805599453 1.3862943611198906 1.3862943611198906]");
        assert_eq!(format!("{:?}", r_col3.sign.shape()), "[3]");
        assert_eq!(format!("{:?}", r_col3.logabsdet.shape()), "[3]");
        let row3 = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &device));
        let err = rt::linalg::slogdet_f(row3.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }

    #[test]
    fn doc_slogdet_refusals() {
        let mut fdev = DeviceFaer::default();
        fdev.set_default_order(RowMajor);
        let ns = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &fdev));
        let err = rt::linalg::slogdet_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &fdev));
        let err = rt::linalg::slogdet_f(vector.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &fdev));
        let err = rt::linalg::slogdet_f(scalar.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let ns_stack = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &fdev));
        let err = rt::linalg::slogdet_f(ns_stack.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        let odev = DeviceOpenBLAS::default();
        let ns = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &odev));
        let err = rt::linalg::slogdet_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let vector = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &odev));
        let err = rt::linalg::slogdet_f(vector.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let scalar = rt::asarray((vec![1.0_f64], [].c(), &odev));
        let err = rt::linalg::slogdet_f(scalar.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let ns_stack = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &odev));
        let err = rt::linalg::slogdet_f(ns_stack.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // An exactly singular matrix is an InvalidValue error on OpenBLAS
        // (GETRF reports a zero pivot), unlike Faer.
        let sing = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), &odev));
        let err = rt::linalg::slogdet_f(sing.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let sing2 = rt::asarray((vec![2.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &odev));
        let err = rt::linalg::slogdet_f(sing2.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let zero = rt::asarray((vec![0.0_f64; 4], [2, 2].c(), &odev));
        let err = rt::linalg::slogdet_f(zero.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let ci = num::Complex::new;
        let csing = rt::asarray((vec![ci(1.0, 0.0), ci(2.0, 0.0), ci(2.0, 0.0), ci(4.0, 0.0)], [2, 2].c(), &odev));
        let err = rt::linalg::slogdet_f(csing.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
    }

    #[test]
    fn doc_slogdet_paired_orders_faer() {
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        // two 2x2 matrices `[[1, 2], [0, -2]]` and `diag(2, 2)`
        let row_data = vec![1.0_f64, 2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 2.0];
        // the same two matrices plus `diag(1, 4)`, column-major in shape [2, 2, 3]
        let col_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
        let a_row = rt::asarray((row_data, [2, 2, 2].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let r_row = rt::linalg::slogdet(&a_row);
        let r_col = rt::linalg::slogdet(&a_col);
        let text = format!("{:?} {:?}", r_row.sign.shape(), r_col.logabsdet.shape());
        println!("{text}");
        assert_eq!(text, "[2] [3]");
        assert_eq!(format!("{:?}", r_col.sign.shape()), "[3]");
        assert_eq!(format!("{}", r_row.sign), "[ -1 1]");
        assert_eq!(format!("{}", r_col.sign), "[ -1 1 1]");
        // the same shape under RowMajor is one 2x3 matrix, which is not square
        let ns = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
        let err = rt::linalg::slogdet_f(ns.view()).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
    }
}
