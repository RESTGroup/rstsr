//! `doc_draft` twins for the `qr` anchor docstring (`src/docs/qr.md`).
//!
//! `qr` is implemented for `DeviceFaer` and for the CPU BLAS devices
//! (`DeviceBLAS`, e.g. `DeviceOpenBLAS`) and CUDA/HIP. Unlike `lu`,
//! `lu_factor` and `lu_solve`, Faer implements `qr`, so the tests run the same
//! cases on both devices. Both `reduced` and `complete` modes are exercised.
//!
//! Every displayed output of the docstring originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. QR factors are unique only up
//! to the sign of each column, so a displayed `Q` and `R` are first
//! canonicalized to a positive diagonal of `R`; raw signs are backend-chosen
//! and are never asserted.

use rstsr::prelude::linalg::{QrMode, QrResult};
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Canonicalize a 2-D QR pair by making the diagonal of `R` non-negative:
/// row `i` of `R` and column `i` of `Q` are negated when `R[i, i] < 0`.
/// Adding `0.0` also turns `-0.0` into `0.0`, and trailing normalization
/// clears any `-0.0` that a backend produced directly.
macro_rules! canonicalize_2d {
    ($q:expr, $r:expr) => {{
        let (qrows, qcols) = ($q.shape()[0], $q.shape()[1]);
        let (rrows, rcols) = ($r.shape()[0], $r.shape()[1]);
        let k = rrows.min(rcols);
        for i in 0..k {
            if $r[[i, i]] < 0.0 {
                for j in 0..rcols {
                    $r[[i, j]] = -$r[[i, j]] + 0.0;
                }
                for row in 0..qrows {
                    $q[[row, i]] = -$q[[row, i]] + 0.0;
                }
            }
        }
        for i in 0..qrows {
            for j in 0..qcols {
                if $q[[i, j]] == 0.0 {
                    $q[[i, j]] = 0.0;
                }
            }
        }
        for i in 0..rrows {
            for j in 0..rcols {
                if $r[[i, j]] == 0.0 {
                    $r[[i, j]] = 0.0;
                }
            }
        }
    }};
}

/// Check the sign-invariant QR identities for one 2-D slice: `A == Q @ R`
/// within `1e-12`, `Q^T Q == I` with `$q_cols` columns, and `R` upper
/// triangular. Raw factors pass this; canonical factors pass it too.
macro_rules! check_qr {
    ($device:expr, $a:expr, $q:expr, $r:expr, $q_cols:expr, $tag:expr) => {{
        let prod = rt::matmul($q.view(), $r.view());
        assert_eq!(prod.shape().as_slice(), $a.view().shape().as_slice(), "prod shape, {}", $tag);
        assert!(rt::allclose(&prod, $a.view(), Some(1e-12)), "A=QR mismatch, {}\ndiff:\n{}", $tag, &prod - $a.view());
        let qtq = rt::matmul($q.view().t(), $q.view());
        let eye: Tensor<f64, _, Ix2> = rt::eye(($q_cols, $device)).into_dim::<Ix2>();
        assert_eq!(qtq.shape().as_slice(), eye.shape().as_slice(), "qtq shape, {}", $tag);
        assert!(rt::allclose(&qtq, &eye, Some(1e-12)), "Q not orthonormal, {}\n{}", $tag, qtq);
        let lower = rt::tril(($r.view(), -1));
        assert_eq!(lower.shape().as_slice(), $r.view().shape().as_slice(), "tril shape, {}", $tag);
        let lower_sum = lower.view().abs().sum_all();
        assert!(lower_sum == 0.0, "R not upper triangular, {}\n{}", $tag, lower);
    }};
}

/// For a tall complete pair `(Q, R)` and its reduced version: canonicalize
/// both and require the thin part of the complete pair to equal the reduced
/// pair, with the bottom rows of the complete `R` exactly zero. The extra
/// columns of the complete `Q` are a backend completion choice and are not
/// asserted here (only orthonormality, checked by [`check_qr!`]).
macro_rules! check_complete_thin {
    ($qr:expr, $rr:expr, $qc:expr, $rc:expr, $m:expr, $k:expr, $tag:expr) => {{
        let (mut q1, mut r1) = ($qr.to_owned(), $rr.to_owned());
        let (mut q2, mut r2) = ($qc.to_owned(), $rc.to_owned());
        canonicalize_2d!(q1, r1);
        canonicalize_2d!(q2, r2);
        assert!(
            rt::allclose(&q2.i((.., 0..$k)), &q1.i((.., 0..$k)), Some(1e-12)),
            "{}: complete Q's first {} columns differ from reduced Q",
            $tag,
            $k
        );
        assert!(
            rt::allclose(&r2.i((0..$k, ..)), &r1.i((0..$k, ..)), Some(1e-12)),
            "{}: complete R's first {} rows differ from reduced R",
            $tag,
            $k
        );
        let bottom = r2.i(($k..$m, ..));
        assert!(bottom.view().abs().sum_all() == 0.0, "{}: complete R's bottom rows must be zero", $tag);
    }};
}

macro_rules! assert_invalid_layout {
    ($err:expr, $tag:expr) => {{
        let err = $err;
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{}: expected InvalidLayout, got {err}", $tag);
        println!("{}: {err}", $tag);
    }};
}

macro_rules! assert_invalid_value {
    ($err:expr, $tag:expr) => {{
        let err = $err;
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{}: expected InvalidValue, got {err}", $tag);
        println!("{}: {err}", $tag);
    }};
}

/// Exact 3x3 and wide 2x3 examples on one device.
macro_rules! check_exact {
    ($device:expr, $tag:expr, $print:expr) => {{
        // 3x3: A = [[0, 0, 6], [1, 2, 3], [0, 4, 5]]
        let a3 = rt::asarray((vec![0.0_f64, 0.0, 6.0, 1.0, 2.0, 3.0, 0.0, 4.0, 5.0], [3, 3].c(), $device));
        let r3 = rt::linalg::qr(&a3);
        check_qr!($device, &a3, &r3.q, &r3.r, 3, &format!("{} 3x3 raw", $tag));
        let (mut q3, mut r3m) = (r3.q, r3.r);
        canonicalize_2d!(q3, r3m);
        assert_eq!(format!("{q3}"), "[[ 0 0 1]\n [ 1 0 0]\n [ 0 1 0]]", "{}: 3x3 canonical Q", $tag);
        assert_eq!(format!("{r3m}"), "[[ 1 2 3]\n [ 0 4 5]\n [ 0 0 6]]", "{}: 3x3 canonical R", $tag);
        check_qr!($device, &a3, &q3, &r3m, 3, &format!("{} 3x3 canonical", $tag));
        if $print {
            let text = format!("3x3 Q =\n{q3}\n3x3 R =\n{r3m}");
            println!("{text}");
        }

        // wide 2x3: A = [[2, 0, 0], [0, 2, 0]]; M <= N, so complete == reduced
        let aw = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0], [2, 3].c(), $device));
        let rw = rt::linalg::qr(&aw);
        let rc = rt::linalg::qr((&aw, QrMode::Complete));
        assert_eq!(format!("{:?} {:?}", rw.q.shape(), rw.r.shape()), "[2, 2] [2, 3]");
        assert_eq!(format!("{:?} {:?}", rc.q.shape(), rc.r.shape()), "[2, 2] [2, 3]");
        let (mut qw, mut rwm) = (rw.q, rw.r);
        canonicalize_2d!(qw, rwm);
        let (mut qwc, mut rwcm) = (rc.q, rc.r);
        canonicalize_2d!(qwc, rwcm);
        assert_eq!(format!("{qw}"), "[[ 1 0]\n [ 0 1]]", "{}: wide canonical Q", $tag);
        assert_eq!(format!("{rwm}"), "[[ 2 0 0]\n [ 0 2 0]]", "{}: wide canonical R", $tag);
        assert_eq!(format!("{qwc}"), format!("{qw}"), "{}: wide complete Q", $tag);
        assert_eq!(format!("{rwcm}"), format!("{rwm}"), "{}: wide complete R", $tag);
        check_qr!($device, &aw, &qw, &rwm, 2, &format!("{} wide reduced canonical", $tag));
        check_qr!($device, &aw, &qwc, &rwcm, 2, &format!("{} wide complete canonical", $tag));
        if $print {
            let text = format!("wide Q =\n{qw}\nwide R =\n{rwm}");
            println!("{text}");
        }
        assert_eq!(format!("{a3}"), "[[ 0 0 6]\n [ 1 2 3]\n [ 0 4 5]]");
        assert_eq!(format!("{aw}"), "[[ 2 0 0]\n [ 0 2 0]]");
    }};
}

/// Tall 3x2 reduced vs complete modes on one device.
macro_rules! check_tall_modes {
    ($device:expr, $tag:expr, $print:expr) => {{
        // A = [[2, 0], [0, 2], [0, 0]]
        let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3, 2].c(), $device));
        let reduced = rt::linalg::qr(&a);
        let complete = rt::linalg::qr((&a, "complete"));
        let reduced_q = rt::linalg::qr((&a, QrMode::Reduced));
        let reduced_s = rt::linalg::qr((&a, "reduced"));
        let complete_q = rt::linalg::qr((&a, QrMode::Complete));

        let shapes_text = format!(
            "shapes: reduced {:?} {:?}, complete {:?} {:?}",
            reduced.q.shape(),
            reduced.r.shape(),
            complete.q.shape(),
            complete.r.shape()
        );
        assert_eq!(shapes_text, "shapes: reduced [3, 2] [2, 2], complete [3, 3] [3, 2]");
        assert_eq!(format!("{:?} {:?}", reduced_q.q.shape(), reduced_q.r.shape()), "[3, 2] [2, 2]");
        assert_eq!(format!("{:?} {:?}", reduced_s.q.shape(), reduced_s.r.shape()), "[3, 2] [2, 2]");
        assert_eq!(format!("{:?} {:?}", complete_q.q.shape(), complete_q.r.shape()), "[3, 3] [3, 2]");
        if $print {
            println!("{shapes_text}");
        }

        // canonical reduced factors
        let (mut q, mut r) = (reduced.q, reduced.r);
        canonicalize_2d!(q, r);
        let q_text = format!("reduced Q =\n{q}");
        let r_text = format!("reduced R =\n{r}");
        assert_eq!(q_text, "reduced Q =\n[[ 1 0]\n [ 0 1]\n [ 0 0]]");
        assert_eq!(r_text, "reduced R =\n[[ 2 0]\n [ 0 2]]");
        if $print {
            println!("{q_text}");
            println!("{r_text}");
        }
        check_qr!($device, &a, &q, &r, 2, &format!("{} tall reduced canonical", $tag));

        // canonical complete factors; complete R is the thin canonical R with
        // zero rows appended, while the extra Q columns are backend-dependent
        let (mut cq, mut cr) = (complete.q, complete.r);
        canonicalize_2d!(cq, cr);
        check_qr!($device, &a, &cq, &cr, 3, &format!("{} tall complete canonical", $tag));
        assert_eq!(format!("{cr}"), "[[ 2 0]\n [ 0 2]\n [ 0 0]]", "{}: complete canonical R", $tag);
        check_complete_thin!(q.view(), r.view(), cq.view(), cr.view(), 3, 2, &format!("{} tall", $tag));

        // the other mode spellings give the same canonical thin factors
        let (mut q_red_q, mut r_red_q) = (reduced_q.q, reduced_q.r);
        canonicalize_2d!(q_red_q, r_red_q);
        let (mut q_red_s, mut r_red_s) = (reduced_s.q, reduced_s.r);
        canonicalize_2d!(q_red_s, r_red_s);
        let (mut q_comp_q, mut r_comp_q) = (complete_q.q, complete_q.r);
        canonicalize_2d!(q_comp_q, r_comp_q);
        assert_eq!(format!("{q_red_q}"), format!("{q}"), "{}: QrMode::Reduced", $tag);
        assert_eq!(format!("{r_red_q}"), format!("{r}"), "{}: QrMode::Reduced", $tag);
        assert_eq!(format!("{q_red_s}"), format!("{q}"), "{}: \"reduced\"", $tag);
        assert_eq!(format!("{r_red_s}"), format!("{r}"), "{}: \"reduced\"", $tag);
        assert_eq!(format!("{r_comp_q}"), format!("{cr}"), "{}: QrMode::Complete", $tag);
        check_complete_thin!(
            q.view(),
            r.view(),
            q_comp_q.view(),
            r_comp_q.view(),
            3,
            2,
            &format!("{} tall QrMode::Complete", $tag)
        );

        // read-only input untouched
        assert_eq!(format!("{a}"), "[[ 2 0]\n [ 0 2]\n [ 0 0]]", "{}: input modified", $tag);
    }};
}

/// Square stacks (row-major and column-major) canonicalized per slice.
macro_rules! check_stack_square {
    ($row_dev:expr, $col_dev:expr, $tag:expr, $print:expr) => {{
        // row-major stack: A0 = [[0, 2], [1, 3]], A2 = [[1, 2], [0, 2]]
        let data = vec![0.0_f64, 2.0, 1.0, 3.0, 1.0, 2.0, 0.0, 2.0];
        let a = rt::asarray((data.clone(), [2, 2, 2].c(), $row_dev));
        let result = rt::linalg::qr(&a);
        assert_eq!(format!("{:?} {:?}", result.q.shape(), result.r.shape()), "[2, 2, 2] [2, 2, 2]");
        for kk in 0..2 {
            check_qr!(
                $row_dev,
                a.i((kk, .., ..)),
                result.q.i((kk, .., ..)),
                result.r.i((kk, .., ..)),
                2,
                &format!("{} row stack raw batch {kk}", $tag)
            );
        }
        let (mut q, mut r) = (result.q, result.r);
        for kk in 0..2 {
            let mut qk = q.i_mut((kk, .., ..)).into_dim::<Ix2>();
            let mut rk = r.i_mut((kk, .., ..)).into_dim::<Ix2>();
            canonicalize_2d!(qk, rk);
        }
        assert_eq!(format!("{q}"), "[[[ 0 1]\n  [ 1 0]]\n\n [[ 1 0]\n  [ 0 1]]]", "{}: row stack Q", $tag);
        assert_eq!(format!("{r}"), "[[[ 1 3]\n  [ 0 2]]\n\n [[ 1 2]\n  [ 0 2]]]", "{}: row stack R", $tag);
        let shapes_text = format!("shapes: {:?} {:?}", q.shape(), r.shape());
        assert_eq!(shapes_text, "shapes: [2, 2, 2] [2, 2, 2]");
        for kk in 0..2 {
            check_qr!(
                $row_dev,
                a.i((kk, .., ..)),
                q.i((kk, .., ..)),
                r.i((kk, .., ..)),
                2,
                &format!("{} row stack canonical batch {kk}", $tag)
            );
        }
        let text = format!("{shapes_text}\nQ =\n{q}\nR =\n{r}");
        assert_eq!(
            text,
            "shapes: [2, 2, 2] [2, 2, 2]\nQ =\n[[[ 0 1]\n  [ 1 0]]\n\n [[ 1 0]\n  [ 0 1]]]\nR =\n[[[ 1 3]\n  [ 0 2]]\n\n [[ 1 2]\n  [ 0 2]]]",
            "{}: row stack output text",
            $tag
        );
        if $print {
            println!("{text}");
        }

        // column-major stack: matrix axes lead, batch last
        // F-order data: A0 column-major [0, 1, 2, 3], A2 column-major [1, 0, 2, 2]
        let cdata = vec![0.0_f64, 1.0, 2.0, 3.0, 1.0, 0.0, 2.0, 2.0];
        let ac = rt::asarray((cdata, [2, 2, 2].f(), $col_dev));
        let rc = rt::linalg::qr(&ac);
        assert_eq!(format!("{:?} {:?}", rc.q.shape(), rc.r.shape()), "[2, 2, 2] [2, 2, 2]");
        let (mut qc, mut rc_r) = (rc.q, rc.r);
        for kk in 0..2 {
            let mut qk = qc.i_mut((.., .., kk)).into_dim::<Ix2>();
            let mut rk = rc_r.i_mut((.., .., kk)).into_dim::<Ix2>();
            let ak = ac.i((.., .., kk)).into_dim::<Ix2>();
            check_qr!($col_dev, ak, qk, rk, 2, &format!("{} col stack raw batch {kk}", $tag));
            canonicalize_2d!(qk, rk);
        }
        assert_eq!(format!("{qc}"), "[[[ 0 1]\n  [ 1 0]]\n\n [[ 1 0]\n  [ 0 1]]]", "{}: col stack Q", $tag);
        assert_eq!(format!("{rc_r}"), "[[[ 1 1]\n  [ 3 2]]\n\n [[ 0 0]\n  [ 2 2]]]", "{}: col stack R", $tag);
        for kk in 0..2 {
            check_qr!(
                $col_dev,
                ac.i((.., .., kk)),
                qc.i((.., .., kk)),
                rc_r.i((.., .., kk)),
                2,
                &format!("{} col stack canonical batch {kk}", $tag)
            );
        }
        let ctext = format!("Q =\n{qc}\nR =\n{rc_r}");
        assert_eq!(
            ctext,
            "Q =\n[[[ 0 1]\n  [ 1 0]]\n\n [[ 1 0]\n  [ 0 1]]]\nR =\n[[[ 1 1]\n  [ 3 2]]\n\n [[ 0 0]\n  [ 2 2]]]",
            "{}: col stack output text",
            $tag
        );
        if $print {
            println!("column-major stack: {ctext}");
        }
    }};
}

/// Rectangular stacks: wide 2x3 (complete == reduced) and tall 3x2 (complete
/// adds Q columns and R rows), in both device orders.
macro_rules! check_stack_rect {
    ($row_dev:expr, $col_dev:expr, $tag:expr, $print:expr) => {{
        // wide 2x3 stack, row-major: (2, 2, 3)
        let wdata = vec![2.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let awr = rt::asarray((wdata.clone(), [2, 2, 3].c(), $row_dev));
        let wr = rt::linalg::qr(&awr);
        let wrc = rt::linalg::qr((&awr, QrMode::Complete));
        let shapes_text = format!(
            "wide row: reduced {:?} {:?}, complete {:?} {:?}",
            wr.q.shape(),
            wr.r.shape(),
            wrc.q.shape(),
            wrc.r.shape()
        );
        assert_eq!(shapes_text, "wide row: reduced [2, 2, 2] [2, 2, 3], complete [2, 2, 2] [2, 2, 3]");
        if $print {
            println!("{shapes_text}");
        }
        for kk in 0..2 {
            check_qr!(
                $row_dev,
                awr.i((kk, .., ..)),
                wr.q.i((kk, .., ..)),
                wr.r.i((kk, .., ..)),
                2,
                &format!("{} wide row reduced batch {kk}", $tag)
            );
            check_qr!(
                $row_dev,
                awr.i((kk, .., ..)),
                wrc.q.i((kk, .., ..)),
                wrc.r.i((kk, .., ..)),
                2,
                &format!("{} wide row complete batch {kk}", $tag)
            );
            let (mut q1, mut r1) = (wr.q.i((kk, .., ..)).to_owned(), wr.r.i((kk, .., ..)).to_owned());
            canonicalize_2d!(q1, r1);
            let (mut q2, mut r2) = (wrc.q.i((kk, .., ..)).to_owned(), wrc.r.i((kk, .., ..)).to_owned());
            canonicalize_2d!(q2, r2);
            assert_eq!(format!("{q1}"), "[[ 1 0]\n [ 0 1]]", "{}: wide row Q", $tag);
            assert_eq!(format!("{r1}"), "[[ 2 0 0]\n [ 0 2 0]]", "{}: wide row R", $tag);
            assert_eq!(format!("{q2}"), format!("{q1}"), "{}: wide row complete Q", $tag);
            assert_eq!(format!("{r2}"), format!("{r1}"), "{}: wide row complete R", $tag);
        }

        // wide 2x3 stack, column-major: (2, 3, 2)
        // F-order data per slice: A = [[2, 0, 0], [0, 2, 0]] as columns [2, 0], [0, 2], [0, 0]
        let wdata_f = vec![2.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let awc = rt::asarray((wdata_f, [2, 3, 2].f(), $col_dev));
        let wc = rt::linalg::qr(&awc);
        let wcc = rt::linalg::qr((&awc, QrMode::Complete));
        let shapes_text = format!(
            "wide col: reduced {:?} {:?}, complete {:?} {:?}",
            wc.q.shape(),
            wc.r.shape(),
            wcc.q.shape(),
            wcc.r.shape()
        );
        assert_eq!(shapes_text, "wide col: reduced [2, 2, 2] [2, 3, 2], complete [2, 2, 2] [2, 3, 2]");
        if $print {
            println!("{shapes_text}");
        }
        for kk in 0..2 {
            check_qr!(
                $col_dev,
                awc.i((.., .., kk)),
                wc.q.i((.., .., kk)),
                wc.r.i((.., .., kk)),
                2,
                &format!("{} wide col reduced batch {kk}", $tag)
            );
            check_qr!(
                $col_dev,
                awc.i((.., .., kk)),
                wcc.q.i((.., .., kk)),
                wcc.r.i((.., .., kk)),
                2,
                &format!("{} wide col complete batch {kk}", $tag)
            );
            for (q, r, is_complete) in [(&wc.q, &wc.r, false), (&wcc.q, &wcc.r, true)] {
                let (mut qq, mut rr) = (q.i((.., .., kk)).to_owned(), r.i((.., .., kk)).to_owned());
                canonicalize_2d!(qq, rr);
                assert_eq!(format!("{qq}"), "[[ 1 0]\n [ 0 1]]", "{}: wide col Q (complete={is_complete})", $tag);
                assert_eq!(format!("{rr}"), "[[ 2 0 0]\n [ 0 2 0]]", "{}: wide col R (complete={is_complete})", $tag);
            }
        }

        // tall 3x2 stack, row-major: (2, 3, 2)
        let tdata = vec![2.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let atr = rt::asarray((tdata.clone(), [2, 3, 2].c(), $row_dev));
        let tr = rt::linalg::qr(&atr);
        let trc = rt::linalg::qr((&atr, QrMode::Complete));
        let shapes_text = format!(
            "tall row: reduced {:?} {:?}, complete {:?} {:?}",
            tr.q.shape(),
            tr.r.shape(),
            trc.q.shape(),
            trc.r.shape()
        );
        assert_eq!(shapes_text, "tall row: reduced [2, 3, 2] [2, 2, 2], complete [2, 3, 3] [2, 3, 2]");
        if $print {
            println!("{shapes_text}");
        }
        for kk in 0..2 {
            check_qr!(
                $row_dev,
                atr.i((kk, .., ..)),
                tr.q.i((kk, .., ..)),
                tr.r.i((kk, .., ..)),
                2,
                &format!("{} tall row reduced batch {kk}", $tag)
            );
            check_qr!(
                $row_dev,
                atr.i((kk, .., ..)),
                trc.q.i((kk, .., ..)),
                trc.r.i((kk, .., ..)),
                3,
                &format!("{} tall row complete batch {kk}", $tag)
            );
            check_complete_thin!(
                tr.q.i((kk, .., ..)),
                tr.r.i((kk, .., ..)),
                trc.q.i((kk, .., ..)),
                trc.r.i((kk, .., ..)),
                3,
                2,
                &format!("{} tall row complete thin batch {kk}", $tag)
            );
        }

        // tall 3x2 stack, column-major: (3, 2, 2)
        // F-order data per slice: A = [[2, 0], [0, 2], [0, 0]] as columns [2, 0, 0], [0, 2, 0]
        let tdata_f = vec![2.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let atc = rt::asarray((tdata_f, [3, 2, 2].f(), $col_dev));
        let tc = rt::linalg::qr(&atc);
        let tcc = rt::linalg::qr((&atc, QrMode::Complete));
        let shapes_text = format!(
            "tall col: reduced {:?} {:?}, complete {:?} {:?}",
            tc.q.shape(),
            tc.r.shape(),
            tcc.q.shape(),
            tcc.r.shape()
        );
        assert_eq!(shapes_text, "tall col: reduced [3, 2, 2] [2, 2, 2], complete [3, 3, 2] [3, 2, 2]");
        if $print {
            println!("{shapes_text}");
        }
        for kk in 0..2 {
            check_qr!(
                $col_dev,
                atc.i((.., .., kk)),
                tc.q.i((.., .., kk)),
                tc.r.i((.., .., kk)),
                2,
                &format!("{} tall col reduced batch {kk}", $tag)
            );
            check_qr!(
                $col_dev,
                atc.i((.., .., kk)),
                tcc.q.i((.., .., kk)),
                tcc.r.i((.., .., kk)),
                3,
                &format!("{} tall col complete batch {kk}", $tag)
            );
            check_complete_thin!(
                tc.q.i((.., .., kk)),
                tc.r.i((.., .., kk)),
                tcc.q.i((.., .., kk)),
                tcc.r.i((.., .., kk)),
                3,
                2,
                &format!("{} tall col complete thin batch {kk}", $tag)
            );
        }
    }};
}

/// Degenerate shapes: 1x1, 1x3, zero-size slices and empty batches, in both
/// device orders.
macro_rules! check_degenerate {
    ($row_dev:expr, $col_dev:expr, $tag:expr) => {{
        // 1x1: A = [[-2]]; the canonical form is Q = [[-1]], R = [[2]]
        let a11 = rt::asarray((vec![-2.0_f64], [1, 1].c(), $row_dev));
        let r11 = rt::linalg::qr(&a11);
        check_qr!($row_dev, &a11, &r11.q, &r11.r, 1, &format!("{} 1x1 raw", $tag));
        let (mut q11, mut r11m) = (r11.q, r11.r);
        canonicalize_2d!(q11, r11m);
        let q11_text = format!("1x1 Q = {q11}, R = {r11m}");
        println!("{q11_text}");
        assert_eq!(q11_text, "1x1 Q = [[ -1]], R = [[ 2]]");
        check_qr!($row_dev, &a11, &q11, &r11m, 1, &format!("{} 1x1 canonical", $tag));
        let r11c = rt::linalg::qr((&a11, QrMode::Complete));
        assert_eq!(format!("{:?} {:?}", r11c.q.shape(), r11c.r.shape()), "[1, 1] [1, 1]");
        check_qr!($row_dev, &a11, &r11c.q, &r11c.r, 1, &format!("{} 1x1 complete raw", $tag));

        // 1x3: A = [[2, 0, 0]]; M <= N so complete and reduced have the same shapes
        let a13 = rt::asarray((vec![2.0_f64, 0.0, 0.0], [1, 3].c(), $row_dev));
        let r13 = rt::linalg::qr(&a13);
        let r13c = rt::linalg::qr((&a13, "complete"));
        assert_eq!(format!("{:?} {:?}", r13.q.shape(), r13.r.shape()), "[1, 1] [1, 3]");
        assert_eq!(format!("{:?} {:?}", r13c.q.shape(), r13c.r.shape()), "[1, 1] [1, 3]");
        let (mut q13, mut r13m) = (r13.q, r13.r);
        canonicalize_2d!(q13, r13m);
        assert_eq!(format!("{q13}"), "[[ 1]]");
        assert_eq!(format!("{r13m}"), "[[ 2 0 0]]");
        check_qr!($row_dev, &a13, &q13, &r13m, 1, &format!("{} 1x3 canonical", $tag));
        check_qr!($row_dev, &a13, &r13c.q, &r13c.r, 1, &format!("{} 1x3 complete raw", $tag));

        // singular slices are not errors: all-zero and rank-deficient 2x2 factor fine
        let z2: Tensor<f64, _, IxD> = rt::zeros(([2, 2], $row_dev));
        let rd = rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2, 2].c(), $row_dev));
        for (label, a) in [("all-zero 2x2", z2), ("rank-deficient 2x2", rd)] {
            let r = rt::linalg::qr_f(&a).expect("QR does not fail on singular matrices");
            assert_eq!(format!("{:?} {:?}", r.q.shape(), r.r.shape()), "[2, 2] [2, 2]");
            println!("{} {label}: R =\n{}", $tag, r.r);
            assert!(
                (0..2).any(|i| r.r[[i, i]].abs() < 1e-12),
                "{}: {label} must expose a zero (within 1e-12) diagonal entry in R",
                $tag
            );
            if label == "all-zero 2x2" {
                let zr: Tensor<f64, _, IxD> = rt::zeros(([2, 2], $row_dev));
                assert!(rt::allclose(&r.r, &zr, Some(0.0)), "{}: all-zero R", $tag);
            } else {
                assert!(r.r[[0, 0]].abs() > 1.0, "{}: rank-deficient R[0, 0] must be nonzero", $tag);
                assert!(r.r[[1, 1]].abs() < 1e-12, "{}: rank-deficient R[1, 1] must be zero within 1e-12", $tag);
            }
            check_qr!($row_dev, &a, &r.q, &r.r, 2, &format!("{} {label} raw", $tag));
            println!("{} {label}: factored without error", $tag);
        }

        // zero-size slices: (3, 0), (0, 3), (0, 0)
        for (m, n) in [(3usize, 0usize), (0, 3), (0, 0)] {
            let z: Tensor<f64, _, IxD> = rt::zeros(([m, n], $row_dev));
            let rr = rt::linalg::qr(&z);
            let rc = rt::linalg::qr((&z, "complete"));
            let shapes_text = format!(
                "zero {m}x{n}: reduced {:?} {:?}, complete {:?} {:?}",
                rr.q.shape(),
                rr.r.shape(),
                rc.q.shape(),
                rc.r.shape()
            );
            println!("{shapes_text}");
            let expected = match (m, n) {
                (3, 0) => "zero 3x0: reduced [3, 0] [0, 0], complete [3, 3] [3, 0]",
                (0, 3) => "zero 0x3: reduced [0, 0] [0, 3], complete [0, 0] [0, 3]",
                _ => "zero 0x0: reduced [0, 0] [0, 0], complete [0, 0] [0, 0]",
            };
            assert_eq!(shapes_text, expected, "{}: zero {m}x{n}", $tag);
            if m > 0 {
                // complete Q of a 3x0 slice is the 3x3 identity; reduced is empty
                let eye: Tensor<f64, _, Ix2> = rt::eye((3, $row_dev)).into_dim::<Ix2>();
                assert!(rt::allclose(&rc.q, &eye, Some(1e-12)), "{}: 3x0 complete Q must be I3", $tag);
                assert_eq!(rr.q.size(), 0);
                assert_eq!(rr.r.size(), 0);
                assert_eq!(rc.r.size(), 0);
                assert_eq!(rc.q.size(), 9);
            } else {
                assert_eq!(rr.q.size() + rr.r.size() + rc.q.size() + rc.r.size(), 0);
            }
        }

        // empty batches: row-major batch leads, column-major batch trails
        let ebr: Tensor<f64, _, IxD> = rt::zeros(([0usize, 2, 2], $row_dev));
        let ebr_r = rt::linalg::qr(&ebr);
        let ebr_c = rt::linalg::qr((&ebr, QrMode::Complete));
        let shapes_text = format!(
            "empty row batch: reduced {:?} {:?}, complete {:?} {:?}",
            ebr_r.q.shape(),
            ebr_r.r.shape(),
            ebr_c.q.shape(),
            ebr_c.r.shape()
        );
        println!("{shapes_text}");
        assert_eq!(shapes_text, "empty row batch: reduced [0, 2, 2] [0, 2, 2], complete [0, 2, 2] [0, 2, 2]");
        let ebc: Tensor<f64, _, IxD> = rt::zeros(([2usize, 2, 0], $col_dev));
        let ebc_r = rt::linalg::qr(&ebc);
        let ebc_c = rt::linalg::qr((&ebc, "complete"));
        let shapes_text = format!(
            "empty col batch: reduced {:?} {:?}, complete {:?} {:?}",
            ebc_r.q.shape(),
            ebc_r.r.shape(),
            ebc_c.q.shape(),
            ebc_c.r.shape()
        );
        println!("{shapes_text}");
        assert_eq!(shapes_text, "empty col batch: reduced [2, 2, 0] [2, 2, 0], complete [2, 2, 0] [2, 2, 0]");
    }};
}

/// `QrResult` tuple conversions and square complete mode on one device.
macro_rules! check_qr_conversions {
    ($device:expr, $tag:expr) => {{
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), $device));
        let result = rt::linalg::qr(&a);

        // dynamic tuple conversion in both directions
        let (q, r): (Tensor<f64, _, IxD>, Tensor<f64, _, IxD>) = result.into();
        assert_eq!(format!("{:?} {:?}", q.shape(), r.shape()), "[2, 2] [2, 2]");
        let rebuilt = QrResult::from((q, r));
        assert_eq!(format!("{:?} {:?}", rebuilt.q.shape(), rebuilt.r.shape()), "[2, 2] [2, 2]");
        let literal = QrResult { q: rebuilt.q.clone(), r: rebuilt.r.clone() };
        assert_eq!(format!("{}", literal.q), format!("{}", rebuilt.q));
        assert_eq!(format!("{}", literal.r), format!("{}", rebuilt.r));

        // static-dimension tuple conversion: `Ix2` / `Ix2`
        let at: Tensor<f64, _, Ix2> =
            rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), $device)).into_dim::<Ix2>();
        let result_t = rt::linalg::qr(&at);
        let (q_t, r_t): (Tensor<f64, _, Ix2>, Tensor<f64, _, Ix2>) = result_t.into();
        assert_eq!(format!("{:?} {:?}", q_t.shape(), r_t.shape()), "[2, 2] [2, 2]");
        let rebuilt_t = QrResult::from((q_t, r_t));
        assert_eq!(format!("{:?} {:?}", rebuilt_t.q.shape(), rebuilt_t.r.shape()), "[2, 2] [2, 2]");

        // stack conversion: `Ix3` / `Ix3`
        let a3: Tensor<f64, _, Ix3> =
            rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0, 1.0, 2.0, 0.0, 2.0], [2, 2, 2].c(), $device)).into_dim::<Ix3>();
        let result3 = rt::linalg::qr(&a3);
        let (q3, r3): (Tensor<f64, _, Ix3>, Tensor<f64, _, Ix3>) = result3.into();
        assert_eq!(format!("{:?} {:?}", q3.shape(), r3.shape()), "[2, 2, 2] [2, 2, 2]");
        let rebuilt3 = QrResult::from((q3, r3));
        assert_eq!(format!("{:?} {:?}", rebuilt3.q.shape(), rebuilt3.r.shape()), "[2, 2, 2] [2, 2, 2]");

        // square complete mode: same shapes as reduced, same canonical factors
        let complete = rt::linalg::qr((&a, QrMode::Complete));
        assert_eq!(format!("{:?} {:?}", complete.q.shape(), complete.r.shape()), "[2, 2] [2, 2]");
        check_qr!($device, &a, &complete.q, &complete.r, 2, &format!("{} square complete raw", $tag));
        let (mut qc, mut rc) = (complete.q, complete.r);
        canonicalize_2d!(qc, rc);
        assert_eq!(format!("{qc}"), "[[ 0 1]\n [ 1 0]]", "{}: square complete canonical Q", $tag);
        assert_eq!(format!("{rc}"), "[[ 1 3]\n [ 0 2]]", "{}: square complete canonical R", $tag);
        check_qr!($device, &a, &qc, &rc, 2, &format!("{} square complete canonical", $tag));
        let complete_s = rt::linalg::qr((&a, "complete"));
        assert_eq!(format!("{:?} {:?}", complete_s.q.shape(), complete_s.r.shape()), "[2, 2] [2, 2]");
        let (mut qcs, mut rcs) = (complete_s.q, complete_s.r);
        canonicalize_2d!(qcs, rcs);
        assert_eq!(format!("{qcs}"), format!("{qc}"));
        assert_eq!(format!("{rcs}"), format!("{rc}"));
        assert_eq!(format!("{a}"), "[[ 0 2]\n [ 1 3]]", "{}: read-only input modified", $tag);
    }};
}

/// Static-dimension outputs on one device.
macro_rules! check_typed_qr {
    ($device:expr, $tag:expr) => {{
        let a: Tensor<f64, _, Ix2> = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), $device)).into_dim::<Ix2>();
        let result = rt::linalg::qr(&a);
        let (mut q, mut r): (Tensor<f64, _, Ix2>, Tensor<f64, _, Ix2>) = result.into();
        canonicalize_2d!(q, r);
        assert_eq!(format!("{q}"), "[[ 0 1]\n [ 1 0]]");
        assert_eq!(format!("{r}"), "[[ 1 3]\n [ 0 2]]");

        // tall typed: `Q` and `R` keep the input's `Ix2` type even when their
        // shapes differ, in both modes
        let at: Tensor<f64, _, Ix2> =
            rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3, 2].c(), $device)).into_dim::<Ix2>();
        let r_red: QrResult<Tensor<f64, _, Ix2>, Tensor<f64, _, Ix2>> = rt::linalg::qr(&at);
        assert_eq!(format!("{:?} {:?}", r_red.q.shape(), r_red.r.shape()), "[3, 2] [2, 2]");
        let r_complete: QrResult<Tensor<f64, _, Ix2>, Tensor<f64, _, Ix2>> = rt::linalg::qr((&at, QrMode::Complete));
        assert_eq!(format!("{:?} {:?}", r_complete.q.shape(), r_complete.r.shape()), "[3, 3] [3, 2]");

        // typed stack: `Q` and `R` are `Ix3`
        let a3: Tensor<f64, _, Ix3> =
            rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0, 1.0, 2.0, 0.0, 2.0], [2, 2, 2].c(), $device)).into_dim::<Ix3>();
        let r3: QrResult<Tensor<f64, _, Ix3>, Tensor<f64, _, Ix3>> = rt::linalg::qr(&a3);
        assert_eq!(format!("{:?} {:?}", r3.q.shape(), r3.r.shape()), "[2, 2, 2] [2, 2, 2]");
        let (mut q3, mut r3m) = (r3.q, r3.r);
        for kk in 0..2 {
            let mut qk = q3.i_mut((kk, .., ..)).into_dim::<Ix2>();
            let mut rk = r3m.i_mut((kk, .., ..)).into_dim::<Ix2>();
            canonicalize_2d!(qk, rk);
        }
        assert_eq!(format!("{q3}"), "[[[ 0 1]\n  [ 1 0]]\n\n [[ 1 0]\n  [ 0 1]]]", "{}: typed stack Q", $tag);
        assert_eq!(format!("{r3m}"), "[[[ 1 3]\n  [ 0 2]]\n\n [[ 1 2]\n  [ 0 2]]]", "{}: typed stack R", $tag);
    }};
}

/// Rank and invalid-mode failures on one device.
macro_rules! check_qr_failures {
    ($device:expr, $tag:expr) => {{
        // fewer than two axes: InvalidLayout, independent of ownership and mode
        let vd: Tensor<f64, _, IxD> = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), $device));
        let err = rt::linalg::qr_f(&vd).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, format!("{}: 1-D dynamic read-only", $tag));
        let err = rt::linalg::qr_f(vd.view()).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, format!("{}: 1-D dynamic view", $tag));
        let err = rt::linalg::qr_f((&vd, "complete")).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, format!("{}: 1-D dynamic complete", $tag));
        let v1: Tensor<f64, _, Ix1> = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), $device)).into_dim::<Ix1>();
        let err = rt::linalg::qr_f(v1.to_owned()).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, format!("{}: 1-D static owned", $tag));

        // invalid mode strings: InvalidValue; accepted strings are lower-case only
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), $device));
        let err = rt::linalg::qr_f((&a, "full")).map(|_| ()).unwrap_err();
        assert_invalid_value!(err, format!("{}: invalid mode 'full'", $tag));
        let err = rt::linalg::qr_f((&a, "Reduced")).map(|_| ()).unwrap_err();
        assert_invalid_value!(err, format!("{}: invalid mode 'Reduced'", $tag));
        let err = rt::linalg::qr_f((&a, "r")).map(|_| ()).unwrap_err();
        assert_invalid_value!(err, format!("{}: invalid mode 'r'", $tag));
        let err = rt::linalg::qr_f((&a, "")).map(|_| ()).unwrap_err();
        assert_invalid_value!(err, format!("{}: invalid mode ''", $tag));

        // success paths of the fallible anchor
        let ok = rt::linalg::qr_f(&a).unwrap();
        check_qr!($device, &a, &ok.q, &ok.r, 2, format!("{} fallible default", $tag));
        let ok = rt::linalg::qr_f((&a, "complete")).unwrap();
        assert_eq!(format!("{:?} {:?}", ok.q.shape(), ok.r.shape()), "[2, 2] [2, 2]");
        check_qr!($device, &a, &ok.q, &ok.r, 2, format!("{} fallible complete", $tag));
    }};
}

mod doc_qr {
    use super::*;

    #[test]
    fn doc_qr_primary_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // A = [[0, 2], [1, 3]]
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &device));

        let result = rt::linalg::qr(&a);
        // raw signs are a backend choice: only the identities are asserted
        check_qr!(&device, &a, &result.q, &result.r, 2, "faer raw");

        // canonicalize to a positive diagonal of R before displaying
        let (mut q, mut r) = (result.q, result.r);
        canonicalize_2d!(q, r);
        let q_text = format!("Q =\n{q}");
        println!("{q_text}");
        assert_eq!(q_text, "Q =\n[[ 0 1]\n [ 1 0]]");
        let r_text = format!("R =\n{r}");
        println!("{r_text}");
        assert_eq!(r_text, "R =\n[[ 1 3]\n [ 0 2]]");
        let shapes_text = format!("shapes: {:?} {:?}", q.shape(), r.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "shapes: [2, 2] [2, 2]");
        check_qr!(&device, &a, &q, &r, 2, "faer canonical");
        assert_eq!(format!("{a}"), "[[ 0 2]\n [ 1 3]]");

        // fallible anchor parity
        let result_f = rt::linalg::qr_f(&a).unwrap();
        let (mut qf, mut rf) = (result_f.q, result_f.r);
        canonicalize_2d!(qf, rf);
        assert_eq!(format!("{qf}"), format!("{q}"));
        assert_eq!(format!("{rf}"), format!("{r}"));
    }

    #[test]
    fn doc_qr_primary_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &device));

        let result = rt::linalg::qr(&a);
        check_qr!(&device, &a, &result.q, &result.r, 2, "blas raw");
        let (mut q, mut r) = (result.q, result.r);
        canonicalize_2d!(q, r);
        let q_text = format!("Q =\n{q}");
        println!("{q_text}");
        assert_eq!(q_text, "Q =\n[[ 0 1]\n [ 1 0]]");
        let r_text = format!("R =\n{r}");
        println!("{r_text}");
        assert_eq!(r_text, "R =\n[[ 1 3]\n [ 0 2]]");
        let shapes_text = format!("shapes: {:?} {:?}", q.shape(), r.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "shapes: [2, 2] [2, 2]");
        check_qr!(&device, &a, &q, &r, 2, "blas canonical");
        assert_eq!(format!("{a}"), "[[ 0 2]\n [ 1 3]]");

        // Faer and the BLAS device agree on the canonical factors
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let af = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &faer));
        let (mut qf, mut rf) = rt::linalg::qr(&af).into();
        canonicalize_2d!(qf, rf);
        assert_eq!(format!("{q}"), format!("{qf}"), "canonical Q differs between devices");
        assert_eq!(format!("{r}"), format!("{rf}"), "canonical R differs between devices");
    }

    #[test]
    fn doc_qr_exact_3x3_wide() {
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);
        check_exact!(&faer, "faer", true);
        check_exact!(&blas, "blas", false);
    }

    #[test]
    fn doc_qr_tall_modes_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        check_tall_modes!(&device, "faer", true);
    }

    #[test]
    fn doc_qr_tall_modes_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        check_tall_modes!(&device, "blas", false);
    }

    #[test]
    fn doc_qr_stack_faer() {
        let mut row = DeviceFaer::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        check_stack_square!(&row, &col, "faer", true);
        check_stack_rect!(&row, &col, "faer", true);
    }

    #[test]
    fn doc_qr_stack_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        check_stack_square!(&row, &col, "blas", false);
        check_stack_rect!(&row, &col, "blas", false);
    }

    #[test]
    fn doc_qr_modes_and_conversions() {
        // `QrMode`: default, `TryFrom<&str>`, `FromStr`, equality and Debug
        assert_eq!(QrMode::default(), QrMode::Reduced);
        assert_ne!(QrMode::default(), QrMode::Complete);
        let mode_text = format!("default mode: {:?}", QrMode::default());
        println!("{mode_text}");
        assert_eq!(mode_text, "default mode: Reduced");
        assert_eq!(QrMode::try_from("reduced").unwrap(), QrMode::Reduced);
        assert_eq!(QrMode::try_from("complete").unwrap(), QrMode::Complete);
        assert_eq!("reduced".parse::<QrMode>().unwrap(), QrMode::Reduced);
        assert_eq!("complete".parse::<QrMode>().unwrap(), QrMode::Complete);

        // invalid mode strings are InvalidValue at conversion time; matching is
        // case-sensitive and only the two array-API spellings exist
        for bad in ["Reduced", "COMPLETE", "full", "raw", "r", ""] {
            let err = QrMode::try_from(bad).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "QrMode::try_from({bad:?}): {err}");
            println!("QrMode::try_from({bad:?}): {err}");
        }
        let err = "full".parse::<QrMode>().unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);
        check_qr_conversions!(&faer, "faer");
        check_qr_conversions!(&blas, "blas");
    }

    #[test]
    fn doc_qr_ownership_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &device));

        // canonical (Q, R) strings for a result
        let canonical =
            |res: QrResult<Tensor<f64, DeviceFaer, IxD>, Tensor<f64, DeviceFaer, IxD>>| -> (String, String) {
                let (mut q, mut r) = (res.q, res.r);
                canonicalize_2d!(q, r);
                (format!("{q}"), format!("{r}"))
            };
        let expected = ("[[ 0 1]\n [ 1 0]]".to_owned(), "[[ 1 3]\n [ 0 2]]".to_owned());

        // read-only borrow, read-only view and owned input all produce fresh
        // outputs; read-only inputs are untouched, the owned input is consumed
        let r_ro = rt::linalg::qr(&a);
        let ptr_a = a.storage().as_ptr();
        assert_ne!(r_ro.q.storage().as_ptr(), ptr_a, "read-only `qr` output must not alias the input");
        assert_ne!(r_ro.r.storage().as_ptr(), ptr_a, "read-only `qr` output must not alias the input");
        check_qr!(&device, &a, &r_ro.q, &r_ro.r, 2, "faer read-only raw");
        assert_eq!(canonical(r_ro), expected);
        assert_eq!(format!("{a}"), "[[ 0 2]\n [ 1 3]]");

        let r_view = rt::linalg::qr(a.view());
        assert_ne!(r_view.q.storage().as_ptr(), ptr_a);
        assert_eq!(canonical(r_view), expected);

        let a_owned = a.to_owned();
        let ptr_owned = a_owned.storage().as_ptr();
        let r_owned = rt::linalg::qr(a_owned);
        assert_ne!(r_owned.q.storage().as_ptr(), ptr_owned, "owned `qr` must return fresh Q");
        assert_ne!(r_owned.r.storage().as_ptr(), ptr_owned, "owned `qr` must return fresh R");
        assert_eq!(canonical(r_owned), expected);

        // mode-tuple call forms and both mode spellings
        for res in [
            rt::linalg::qr((&a, QrMode::Reduced)),
            rt::linalg::qr((&a, "reduced")),
            rt::linalg::qr((&a, QrMode::Complete)),
            rt::linalg::qr((&a, "complete")),
        ] {
            assert_eq!(format!("{:?} {:?}", res.q.shape(), res.r.shape()), "[2, 2] [2, 2]");
            assert_eq!(canonical(res), expected);
        }
        assert_eq!(format!("{a}"), "[[ 0 2]\n [ 1 3]]");

        // fallible anchor parity
        let r_f = rt::linalg::qr_f(&a).unwrap();
        assert_eq!(canonical(r_f), expected);
    }

    #[test]
    fn doc_qr_ownership_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &device));
        let expected = ("[[ 0 1]\n [ 1 0]]".to_owned(), "[[ 1 3]\n [ 0 2]]".to_owned());
        let canonical =
            |res: QrResult<Tensor<f64, DeviceOpenBLAS, IxD>, Tensor<f64, DeviceOpenBLAS, IxD>>| -> (String, String) {
                let (mut q, mut r) = (res.q, res.r);
                canonicalize_2d!(q, r);
                (format!("{q}"), format!("{r}"))
            };

        // read-only borrow and view: input untouched, outputs fresh
        let r_ro = rt::linalg::qr(&a);
        let ptr_a = a.storage().as_ptr();
        assert_ne!(r_ro.q.storage().as_ptr(), ptr_a, "read-only `qr` output must not alias the input");
        assert_ne!(r_ro.r.storage().as_ptr(), ptr_a, "read-only `qr` output must not alias the input");
        check_qr!(&device, &a, &r_ro.q, &r_ro.r, 2, "blas read-only raw");
        assert_eq!(canonical(r_ro), expected);
        assert_eq!(format!("{a}"), "[[ 0 2]\n [ 1 3]]");
        let r_view = rt::linalg::qr(a.view());
        assert_eq!(canonical(r_view), expected);
        assert_eq!(format!("{a}"), "[[ 0 2]\n [ 1 3]]");

        // owned input: consumed, outputs are fresh (QR never writes a result
        // back into an owned input)
        let a_owned = a.to_owned();
        let ptr_owned = a_owned.storage().as_ptr();
        let r_owned = rt::linalg::qr(a_owned);
        assert_ne!(r_owned.q.storage().as_ptr(), ptr_owned, "owned `qr` must return fresh Q");
        assert_ne!(r_owned.r.storage().as_ptr(), ptr_owned, "owned `qr` must return fresh R");
        assert_eq!(canonical(r_owned), expected);

        // mutable input in device order: used as scratch (destroyed), outputs fresh
        let mut a_mut = a.to_owned();
        let ptr_mut = a_mut.storage().as_ptr();
        let r_mut = rt::linalg::qr(a_mut.view_mut());
        assert_ne!(r_mut.q.storage().as_ptr(), ptr_mut, "mutable `qr` must return fresh Q");
        assert_ne!(r_mut.r.storage().as_ptr(), ptr_mut, "mutable `qr` must return fresh R");
        assert_eq!(canonical(r_mut), expected);
        let mutable_after = format!("{a_mut}");
        println!("mutable input after reduced `qr`:\n{mutable_after}");
        assert_ne!(mutable_after, "[[ 0 2]\n [ 1 3]]", "mutable in-order input is scratch in the BLAS path");

        // mutable input of the other order: left untouched, outputs fresh
        let mut off = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].f(), &device));
        let ptr_off = off.storage().as_ptr();
        let r_off = rt::linalg::qr(off.view_mut());
        assert_ne!(r_off.q.storage().as_ptr(), ptr_off);
        assert_ne!(r_off.r.storage().as_ptr(), ptr_off);
        let off_text = format!("{off}");
        println!("off-order mutable input after `qr`:\n{off_text}");
        assert_eq!(off_text, "[[ 0 1]\n [ 2 3]]", "off-order mutable input must be left untouched");
        assert_eq!(format!("{:?} {:?}", r_off.q.shape(), r_off.r.shape()), "[2, 2] [2, 2]");
        check_qr!(
            &device,
            rt::asarray((vec![0.0_f64, 1.0, 2.0, 3.0], [2, 2].c(), &device)),
            r_off.q,
            r_off.r,
            2,
            "blas off-order mutable raw"
        );

        // mode-tuple call forms, including a mutable input, in both modes
        for res in [
            rt::linalg::qr((&a, QrMode::Reduced)),
            rt::linalg::qr((&a, "reduced")),
            rt::linalg::qr((&a, QrMode::Complete)),
            rt::linalg::qr((&a, "complete")),
        ] {
            assert_eq!(format!("{:?} {:?}", res.q.shape(), res.r.shape()), "[2, 2] [2, 2]");
            assert_eq!(canonical(res), expected);
        }
        let mut a_mut_c = a.to_owned();
        let r_mut_c = rt::linalg::qr((a_mut_c.view_mut(), QrMode::Complete));
        assert_eq!(canonical(r_mut_c), expected);
        let mut a_mut_s = a.to_owned();
        let r_mut_s = rt::linalg::qr((a_mut_s.view_mut(), "complete"));
        assert_eq!(canonical(r_mut_s), expected);

        // mutable tall input: reduced and complete both give correct fresh outputs
        let tall = rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3, 2].c(), &device));
        let mut tall_red = tall.to_owned();
        let r_tall_red = rt::linalg::qr(tall_red.view_mut());
        assert_eq!(format!("{:?} {:?}", r_tall_red.q.shape(), r_tall_red.r.shape()), "[3, 2] [2, 2]");
        check_qr!(&device, &tall, r_tall_red.q, r_tall_red.r, 2, "blas tall mutable reduced");
        let mut tall_comp = tall.to_owned();
        let r_tall_comp = rt::linalg::qr((tall_comp.view_mut(), "complete"));
        assert_eq!(format!("{:?} {:?}", r_tall_comp.q.shape(), r_tall_comp.r.shape()), "[3, 3] [3, 2]");
        check_qr!(&device, &tall, r_tall_comp.q, r_tall_comp.r, 3, "blas tall mutable complete");

        // owned off-order input: consumed, outputs fresh and correct
        let off_owned = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].f(), &device));
        let ptr_off_owned = off_owned.storage().as_ptr();
        let r_off_owned = rt::linalg::qr(off_owned);
        assert_ne!(r_off_owned.q.storage().as_ptr(), ptr_off_owned);
        assert_ne!(r_off_owned.r.storage().as_ptr(), ptr_off_owned);
        check_qr!(
            &device,
            rt::asarray((vec![0.0_f64, 1.0, 2.0, 3.0], [2, 2].c(), &device)),
            r_off_owned.q,
            r_off_owned.r,
            2,
            "blas owned off-order raw"
        );

        // fallible anchor parity
        let r_f = rt::linalg::qr_f(&a).unwrap();
        assert_eq!(canonical(r_f), expected);
    }

    #[test]
    fn doc_qr_failures() {
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);
        check_qr_failures!(&faer, "faer");
        check_qr_failures!(&blas, "blas");
    }

    #[test]
    fn doc_qr_typed_dims() {
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);
        check_typed_qr!(&faer, "faer");
        check_typed_qr!(&blas, "blas");
    }

    #[test]
    fn doc_qr_degenerate() {
        let mut f_row = DeviceFaer::default();
        f_row.set_default_order(RowMajor);
        let mut f_col = DeviceFaer::default();
        f_col.set_default_order(ColMajor);
        let mut b_row = DeviceOpenBLAS::default();
        b_row.set_default_order(RowMajor);
        let mut b_col = DeviceOpenBLAS::default();
        b_col.set_default_order(ColMajor);
        check_degenerate!(&f_row, &f_col, "faer");
        check_degenerate!(&b_row, &b_col, "blas");
    }

    #[test]
    fn doc_qr_common_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &device));
        let result = rt::linalg::qr(&a);
        let text = format!("{:?} {:?}", result.q.shape(), result.r.shape());
        println!("{text}");
        assert_eq!(text, "[2, 2] [2, 2]");
        // `A = Q R`, and `Q` has orthonormal columns
        assert!(rt::allclose(&rt::matmul(result.q.view(), result.r.view()), &a, Some(1e-12)));
        let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        assert!(rt::allclose(&(&result.q.t() % &result.q), &eye, Some(1e-12)));
    }

    #[test]
    fn doc_qr_paired_orders_faer() {
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        // shape [2, 2, 3] is two 2x3 matrices under RowMajor ...
        let row_data = vec![2.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0];
        // ... and three 2x2 matrices under ColMajor
        let col_data = vec![2.0_f64, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
        let a_row = rt::asarray((row_data, [2, 2, 3].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let q_row = rt::linalg::qr(&a_row);
        let q_col = rt::linalg::qr(&a_col);
        let text = format!("{:?} {:?} {:?} {:?}", q_row.q.shape(), q_row.r.shape(), q_col.q.shape(), q_col.r.shape());
        println!("{text}");
        assert_eq!(text, "[2, 2, 2] [2, 2, 3] [2, 2, 3] [2, 2, 3]");
    }
}
