//! `doc_draft` twins for the `vector_norm` anchor docstring (`src/docs/vector_norm.md`).
//!
//! Every displayed output of the docstring originates here: the tests print the
//! value and assert the exact `Display`/`Debug` string, so a pasted docstring
//! line cannot drift from a real run.
//!
//! The crate dev-dependencies enable the `faer` and `openblas` features of
//! `rstsr`, so both backends are exercised by the same binary:
//! `cargo test -p rstsr-linalg-traits --test doc_draft --release --features faer --
//! --test-threads=1 --nocapture`.

use num::Complex;
use rstsr::prelude::linalg::{NormOrd, VectorNormArgs};
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `allclose` within `1e-12`.
macro_rules! assert_close {
    ($a:expr, $b:expr) => {{
        let a = &$a;
        let b = &$b;
        assert_eq!(a.shape().as_slice(), b.shape().as_slice(), "shape mismatch");
        assert!(rt::allclose(a, b, Some(1e-12)), "not close:\n{a}\nvs\n{b}");
    }};
}

/// Assert an exact `Display` string and an exact `Debug` shape string; prints
/// both so the captured output is the source for the docstring lines.
macro_rules! check {
    ($expr:expr, $text:expr, $shape:expr) => {{
        let n = $expr;
        println!("{n}");
        assert_eq!(format!("{n}"), $text, "display: {}", stringify!($expr));
        assert_eq!(format!("{:?}", n.shape()), $shape, "shape: {}", stringify!($expr));
    }};
}

mod doc_vector_norm {
    use super::*;

    #[test]
    fn doc_vector_norm_orders_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // the 3-4-5 vector: every default order is an exact integer
        let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &device));
        let before = v.clone();

        let default = rt::linalg::vector_norm(&v);
        println!("default vector_norm:\n{default}");
        assert_eq!(format!("{default}"), "5");
        println!("default vector_norm shape: {:?}", default.shape());
        assert_eq!(format!("{:?}", default.shape()), "[]");
        assert!((default.to_scalar() - 5.0).abs() < 1e-12);

        // the exact orders of the 3-4-5 vector
        let n2 = rt::linalg::vector_norm((v.view(), 2));
        println!("2-norm:\n{n2}");
        assert_eq!(format!("{n2}"), "5");
        let n1 = rt::linalg::vector_norm((v.view(), 1));
        println!("1-norm:\n{n1}");
        assert_eq!(format!("{n1}"), "7");
        let n0 = rt::linalg::vector_norm((v.view(), 0));
        println!("0-norm (count of nonzeros):\n{n0}");
        assert_eq!(format!("{n0}"), "2");
        let ninf = rt::linalg::vector_norm((v.view(), f64::INFINITY));
        println!("inf-norm:\n{ninf}");
        assert_eq!(format!("{ninf}"), "4");
        let ninf_neg = rt::linalg::vector_norm((v.view(), f64::NEG_INFINITY));
        println!("-inf-norm:\n{ninf_neg}");
        assert_eq!(format!("{ninf_neg}"), "0");
        for n in [&n2, &n1, &n0, &ninf, &ninf_neg] {
            assert_eq!(format!("{:?}", n.shape()), "[]");
        }

        // a general real `p` is accepted; p = 3 of `[3, 0, 4]` is 91^(1/3)
        let n3 = rt::linalg::vector_norm((v.view(), 3));
        println!("3-norm:\n{n3}");
        assert!((n3.to_scalar() - 91.0_f64.powf(1.0 / 3.0)).abs() < 1e-12);

        // keepdims retains the reduced axis as a singleton
        let keep = rt::linalg::vector_norm((v.view(), true));
        println!("default keepdims:\n{keep}");
        assert_eq!(format!("{keep}"), "[ 5]");
        assert_eq!(format!("{:?}", keep.shape()), "[1]");

        // read-only, view and owned forms all agree and leave the input alone
        let owned = rt::linalg::vector_norm((v.to_owned(), 1));
        assert_eq!(format!("{owned}"), "7");
        assert_close!(v, before);
    }

    #[test]
    fn doc_vector_norm_spellings_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &device));

        // --- default arguments: the default order is the 2-norm, all axes ---
        println!("-- default arguments --");
        check!(rt::linalg::vector_norm(&v), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), ())), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), None)), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), VectorNormArgs::default())), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), NormOrd::None)), "5", "[]");

        // --- every accepted `NormOrd` variant ---
        println!("-- NormOrd variants --");
        check!(rt::linalg::vector_norm((v.view(), NormOrd::P(2.0))), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), NormOrd::P(1.0))), "7", "[]");
        check!(rt::linalg::vector_norm((v.view(), NormOrd::P(0.0))), "2", "[]");
        check!(rt::linalg::vector_norm((v.view(), NormOrd::Inf)), "4", "[]");
        check!(rt::linalg::vector_norm((v.view(), NormOrd::NegInf)), "0", "[]");

        // --- integer and float order arguments ---
        println!("-- order argument types --");
        check!(rt::linalg::vector_norm((v.view(), 1)), "7", "[]");
        check!(rt::linalg::vector_norm((v.view(), 2)), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), 0)), "2", "[]");
        check!(rt::linalg::vector_norm((v.view(), 1.0_f64)), "7", "[]");
        check!(rt::linalg::vector_norm((v.view(), 2.0_f64)), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), 0.0_f64)), "2", "[]");
        check!(rt::linalg::vector_norm((v.view(), f64::INFINITY)), "4", "[]");
        check!(rt::linalg::vector_norm((v.view(), f64::NEG_INFINITY)), "0", "[]");

        // --- keepdims: bare bool, `(ord, keepdims)` pairs, and structs ---
        println!("-- keepdims --");
        check!(rt::linalg::vector_norm((v.view(), true)), "[ 5]", "[1]");
        check!(rt::linalg::vector_norm((v.view(), (1, true))), "[ 7]", "[1]");
        check!(rt::linalg::vector_norm((v.view(), (NormOrd::P(0.0), true))), "[ 2]", "[1]");
        check!(rt::linalg::vector_norm((v.view(), (f64::INFINITY, true))), "[ 4]", "[1]");
        check!(
            rt::linalg::vector_norm((v.view(), VectorNormArgs {
                ord: NormOrd::P(1.0),
                axes: AxesIndex::None,
                keepdims: true
            })),
            "[ 7]",
            "[1]"
        );

        // --- axes forms: `AxesIndex::None`, an integer axis, and a list axis ---
        // (the axes slot of a tuple argument must already be an `AxesIndex`)
        println!("-- axes --");
        check!(rt::linalg::vector_norm((v.view(), (2, AxesIndex::None))), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), (2, AxesIndex::Val(0)))), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), (2, AxesIndex::from(0isize)))), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), (2, AxesIndex::from([0isize])))), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), (2, AxesIndex::None, true))), "[ 5]", "[1]");
        check!(rt::linalg::vector_norm((v.view(), (2, AxesIndex::Val(0), true))), "[ 5]", "[1]");
        check!(rt::linalg::vector_norm((v.view(), (1, AxesIndex::from(0isize)))), "7", "[]");
        check!(rt::linalg::vector_norm((v.view(), (NormOrd::P(1.0), AxesIndex::Val(0)))), "7", "[]");
        check!(rt::linalg::vector_norm((v.view(), (NormOrd::P(1.0), AxesIndex::Val(0), false))), "7", "[]");
        check!(rt::linalg::vector_norm((v.view(), (2.0_f64, AxesIndex::None, true))), "[ 5]", "[1]");
        check!(
            rt::linalg::vector_norm((v.view(), VectorNormArgs {
                ord: NormOrd::P(1.0),
                axes: AxesIndex::Val(0),
                keepdims: false
            })),
            "7",
            "[]"
        );

        // `AxesIndex::from(())` is the empty axis list (reduce nothing), not `None`:
        // per element, orders 1/2/±inf/negative-p give `|x|`, order 0 gives the
        // nonzero indicator
        println!("-- empty axis list reduces nothing --");
        let m = rt::asarray((vec![3.0_f64, 4.0, 0.0, 0.0], [2, 2].c(), &device));
        check!(rt::linalg::vector_norm((m.view(), (1, AxesIndex::from(())))), "[[ 3 4]\n [ 0 0]]", "[2, 2]");
        let b = rt::asarray((vec![-3.0_f64, 4.0, 0.0, -2.0], [2, 2].c(), &device));
        for (label, n) in [
            ("2", rt::linalg::vector_norm((b.view(), (2, AxesIndex::from(()))))),
            ("1", rt::linalg::vector_norm((b.view(), (1, AxesIndex::from(()))))),
            ("inf", rt::linalg::vector_norm((b.view(), (f64::INFINITY, AxesIndex::from(()))))),
            ("-inf", rt::linalg::vector_norm((b.view(), (f64::NEG_INFINITY, AxesIndex::from(()))))),
            ("-1", rt::linalg::vector_norm((b.view(), (-1, AxesIndex::from(()))))),
        ] {
            println!("empty axis list, order {label}:\n{n}");
            assert_eq!(format!("{n}"), "[[ 3 4]\n [ 0 2]]", "empty axis list, order {label}");
            assert_eq!(format!("{:?}", n.shape()), "[2, 2]", "empty axis list, order {label}");
        }
        let n0 = rt::linalg::vector_norm((b.view(), (0, AxesIndex::from(()))));
        println!("empty axis list, order 0:\n{n0}");
        assert_eq!(format!("{n0}"), "[[ 1 1]\n [ 0 1]]");
        assert_eq!(format!("{:?}", n0.shape()), "[2, 2]");
    }

    #[test]
    fn doc_vector_norm_general_p_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);

        // p = 3 and p = 4 on [0, 2] both evaluate to 2; 8^(1/3) and 16^(1/4) are exact
        let v02 = rt::asarray((vec![0.0_f64, 2.0], [2].c(), &device));
        println!("-- p = 3, 4 on [0, 2] --");
        check!(rt::linalg::vector_norm((v02.view(), 3)), "2", "[]");
        check!(rt::linalg::vector_norm((v02.view(), 4)), "2", "[]");
        check!(rt::linalg::vector_norm((v02.view(), 2)), "2", "[]");
        check!(rt::linalg::vector_norm((v02.view(), 1)), "2", "[]");
        check!(rt::linalg::vector_norm((v02.view(), f64::INFINITY)), "2", "[]");
        check!(rt::linalg::vector_norm((v02.view(), f64::NEG_INFINITY)), "0", "[]");
        check!(rt::linalg::vector_norm((v02.view(), 0)), "1", "[]");

        // p = 0.5 on [0, 4]: (sqrt(4))^2 = 4
        let v04 = rt::asarray((vec![0.0_f64, 4.0], [2].c(), &device));
        println!("-- p = 0.5 on [0, 4] --");
        check!(rt::linalg::vector_norm((v04.view(), 0.5_f64)), "4", "[]");

        // negative p: [1, 1] with p = -1 gives 1 / (1 + 1) = 0.5
        let v11 = rt::asarray((vec![1.0_f64, 1.0], [2].c(), &device));
        println!("-- negative p --");
        check!(rt::linalg::vector_norm((v11.view(), -1)), "0.5", "[]");
        let pm2 = rt::linalg::vector_norm((v11.view(), -2));
        println!("-2-norm of [1, 1]: {pm2}");
        assert!((pm2.to_scalar() - 2.0_f64.powf(-0.5)).abs() < 1e-12);

        // a zero entry contributes `0^p = +inf` for negative p, so its -1-norm
        // is `inf^(-1) = 0` (IEEE arithmetic, not an error)
        let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &device));
        println!("-- zero entry with negative p --");
        check!(rt::linalg::vector_norm((v.view(), -1)), "0", "[]");
        let n3 = rt::linalg::vector_norm((v.view(), 3));
        assert!((n3.to_scalar() - 91.0_f64.powf(1.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn doc_vector_norm_axes_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // [[3, 4], [0, 0]]: axis 0 sees columns (2-norm [3, 4]), axis 1 sees rows ([5, 0])
        let a = rt::asarray((vec![3.0_f64, 4.0, 0.0, 0.0], [2, 2].c(), &device));

        println!("-- 2-D matrix, literal shape axes --");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(0)))), "[ 3 4]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(1)))), "[ 5 0]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::from(-1isize)))), "[ 5 0]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (1, AxesIndex::Val(0)))), "[ 3 4]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (1, AxesIndex::Val(1)))), "[ 7 0]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (0, AxesIndex::Val(0)))), "[ 1 1]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (0, AxesIndex::Val(1)))), "[ 2 0]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (f64::INFINITY, AxesIndex::Val(0)))), "[ 3 4]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (f64::INFINITY, AxesIndex::Val(1)))), "[ 4 0]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (f64::NEG_INFINITY, AxesIndex::Val(1)))), "[ 3 0]", "[2]");

        // keepdims retains the reduced axis as a singleton
        println!("-- keepdims --");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(1), true))), "[[ 5]\n [ 0]]", "[2, 1]");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(0), true))), "[[ 3 4]]", "[1, 2]");

        // `AxesIndex::None` reduces every axis; a list reduces the listed axes
        println!("-- all axes vs list of axes --");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::None))), "5", "[]");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::None, true))), "[[ 5]]", "[1, 1]");
        check!(rt::linalg::vector_norm((a.view(), (NormOrd::None, AxesIndex::None))), "5", "[]");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::from([0isize, 1])))), "5", "[]");

        // 3-D tensor: shape [2, 2, 2], row-major data [3, 0, 0, 4, 0, 0, 0, 0]
        // (only (0, 0, 0) = 3 and (0, 1, 1) = 4 are nonzero)
        let t = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0], [2, 2, 2].c(), &device));
        println!("-- 3-D tensor, list axes --");
        check!(rt::linalg::vector_norm((t.view(), (2, AxesIndex::from([0isize, 2])))), "[ 3 4]", "[2]");
        check!(rt::linalg::vector_norm((t.view(), (2, AxesIndex::from(vec![0isize, 2])))), "[ 3 4]", "[2]");
        check!(
            rt::linalg::vector_norm((t.view(), (2, AxesIndex::from([0isize, 2]), true))),
            "[[[ 3]\n  [ 4]]]",
            "[1, 2, 1]"
        );
        check!(rt::linalg::vector_norm((t.view(), (2, AxesIndex::from([0isize, 1])))), "[ 3 4]", "[2]");
        check!(rt::linalg::vector_norm((t.view(), (2, AxesIndex::from(1isize)))), "[[ 3 4]\n [ 0 0]]", "[2, 2]");
        check!(rt::linalg::vector_norm((t.view(), (2, AxesIndex::None))), "5", "[]");
        check!(rt::linalg::vector_norm((t.view(), (2, AxesIndex::None, true))), "[[[ 5]]]", "[1, 1, 1]");

        // 0-D input: a single element, norm is its absolute value
        println!("-- 0-D input --");
        let x0 = rt::from_scalar(-3.0_f64, &device);
        check!(rt::linalg::vector_norm(x0.view()), "3", "[]");
        check!(rt::linalg::vector_norm((x0.view(), (2, AxesIndex::None, true))), "3", "[]");

        // On a column-major device `vector_norm` axes are still literal shape
        // axes, unlike `matrix_norm`'s device-order matrix-axis pair.
        println!("-- ColMajor device, same literal axes --");
        let mut col = DeviceFaer::default();
        col.set_default_order(ColMajor);
        let a_col = rt::asarray((vec![3.0_f64, 0.0, 4.0, 0.0], [2, 2].f(), &col));
        check!(rt::linalg::vector_norm((a_col.view(), (2, AxesIndex::Val(0)))), "[ 3 4]", "[2]");
        check!(rt::linalg::vector_norm((a_col.view(), (2, AxesIndex::Val(1)))), "[ 5 0]", "[2]");
        check!(rt::linalg::vector_norm((a_col.view(), (1, AxesIndex::Val(1)))), "[ 7 0]", "[2]");
    }

    #[test]
    fn doc_vector_norm_ownership_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &device));
        let before = v.clone();

        // read-only reference, view, owned tensor, and a mutable view passed
        // read-only all agree and never modify the input
        println!("-- ownership forms --");
        check!(rt::linalg::vector_norm((&v, 1)), "7", "[]");
        check!(rt::linalg::vector_norm((v.view(), 1)), "7", "[]");
        check!(rt::linalg::vector_norm((v.to_owned(), 1)), "7", "[]");
        let mut v_mut = v.clone();
        {
            let v_view_mut = v_mut.view_mut();
            check!(rt::linalg::vector_norm((&v_view_mut, 2)), "5", "[]");
        }
        check!(rt::linalg::vector_norm((&v_mut, 2)), "5", "[]");
        assert_close!(v, before);
        assert_close!(v_mut, before);

        // fresh output buffer; the input is not reused
        let n = rt::linalg::vector_norm((&v, 2));
        assert!(n.as_ptr() != v.as_ptr());
        println!("fresh output buffer:\n{n}");

        // complex vector: output is the real scalar type (here f64)
        let vc = rt::asarray((vec![Complex::new(3.0_f64, 4.0), Complex::new(12.0, 0.0)], [2].c(), &device));
        println!("-- complex input, real output --");
        let n2: f64 = rt::linalg::vector_norm((vc.view(), 2)).to_scalar();
        assert_eq!(n2, 13.0);
        check!(rt::linalg::vector_norm((vc.view(), 2)), "13", "[]");
        check!(rt::linalg::vector_norm((vc.view(), 1)), "17", "[]");
        check!(rt::linalg::vector_norm((vc.view(), f64::INFINITY)), "12", "[]");
        check!(rt::linalg::vector_norm((vc.view(), f64::NEG_INFINITY)), "5", "[]");
        check!(rt::linalg::vector_norm((vc.view(), 0)), "2", "[]");

        // f32 vector: the real scalar is f32 and the display is still "5"
        let v32 = rt::asarray((vec![3.0_f32, 0.0, 4.0], [3].c(), &device));
        let n32: f32 = rt::linalg::vector_norm((v32.view(), 2)).to_scalar();
        assert_eq!(n32, 5.0_f32);
        println!("-- f32 input --");
        check!(rt::linalg::vector_norm((v32.view(), 2)), "5", "[]");

        // transposed and strided views are reduced by their logical values
        let m = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        println!("-- views --");
        check!(rt::linalg::vector_norm((m.view(), 1)), "21", "[]");
        check!(rt::linalg::vector_norm((m.t(), 1)), "21", "[]");
        check!(rt::linalg::vector_norm((m.view(), (1, AxesIndex::Val(1)))), "[ 6 15]", "[2]");
        check!(rt::linalg::vector_norm((m.t(), (1, AxesIndex::Val(0)))), "[ 6 15]", "[2]");
        let wide =
            rt::asarray((vec![1.0_f64, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0, 0.0], [2, 6].c(), &device));
        let sv = wide.i((.., slice!(None, None, 2)));
        println!("strided view:\n{sv}");
        check!(rt::linalg::vector_norm((sv.view(), 1)), "21", "[]");
        check!(rt::linalg::vector_norm((sv.view(), (1, AxesIndex::Val(0)))), "[ 5 7 9]", "[3]");
        check!(rt::linalg::vector_norm((sv.view(), (1, AxesIndex::Val(1)))), "[ 6 15]", "[2]");
    }

    #[test]
    fn doc_vector_norm_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &row));
        let before = v.clone();

        println!("-- OpenBLAS RowMajor, vector [3, 0, 4] --");
        check!(rt::linalg::vector_norm(&v), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), 2)), "5", "[]");
        check!(rt::linalg::vector_norm((v.view(), 1)), "7", "[]");
        check!(rt::linalg::vector_norm((v.view(), 0)), "2", "[]");
        check!(rt::linalg::vector_norm((v.view(), f64::INFINITY)), "4", "[]");
        check!(rt::linalg::vector_norm((v.view(), f64::NEG_INFINITY)), "0", "[]");
        check!(rt::linalg::vector_norm((v.view(), true)), "[ 5]", "[1]");
        check!(rt::linalg::vector_norm((v.view(), (1, true))), "[ 7]", "[1]");
        let p3 = rt::linalg::vector_norm((v.view(), 3));
        assert!((p3.to_scalar() - 91.0_f64.powf(1.0 / 3.0)).abs() < 1e-12);

        // ownership: read-only and owned forms, untouched input, fresh output
        let owned = rt::linalg::vector_norm((v.to_owned(), 2));
        assert_eq!(format!("{owned}"), "5");
        let fresh = rt::linalg::vector_norm((&v, 1));
        assert!(fresh.as_ptr() != v.as_ptr());
        assert_close!(v, before);

        // matrix with literal axis reduction
        let a = rt::asarray((vec![3.0_f64, 4.0, 0.0, 0.0], [2, 2].c(), &row));
        println!("-- OpenBLAS matrix axes --");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(0)))), "[ 3 4]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(1)))), "[ 5 0]", "[2]");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(1), true))), "[[ 5]\n [ 0]]", "[2, 1]");
        check!(rt::linalg::vector_norm((a.view(), (2, AxesIndex::None))), "5", "[]");
        check!(rt::linalg::vector_norm((a.view(), (1, AxesIndex::Val(1)))), "[ 7 0]", "[2]");

        // 3-D list axes
        let t = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0], [2, 2, 2].c(), &row));
        check!(rt::linalg::vector_norm((t.view(), (2, AxesIndex::from([0isize, 2])))), "[ 3 4]", "[2]");
        check!(
            rt::linalg::vector_norm((t.view(), (2, AxesIndex::from([0isize, 2]), true))),
            "[[[ 3]\n  [ 4]]]",
            "[1, 2, 1]"
        );

        // complex and 0-D
        let vc = rt::asarray((vec![Complex::new(3.0_f64, 4.0), Complex::new(12.0, 0.0)], [2].c(), &row));
        println!("-- OpenBLAS complex and 0-D --");
        check!(rt::linalg::vector_norm((vc.view(), 2)), "13", "[]");
        check!(rt::linalg::vector_norm((vc.view(), 1)), "17", "[]");
        check!(rt::linalg::vector_norm((vc.view(), f64::INFINITY)), "12", "[]");
        let x0 = rt::from_scalar(-3.0_f64, &row);
        check!(rt::linalg::vector_norm(x0.view()), "3", "[]");

        // ColMajor device: literal shape axes still reduce the same logical axes
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_col = rt::asarray((vec![3.0_f64, 0.0, 4.0, 0.0], [2, 2].f(), &col));
        println!("-- OpenBLAS ColMajor device, literal axes --");
        check!(rt::linalg::vector_norm((a_col.view(), (2, AxesIndex::Val(0)))), "[ 3 4]", "[2]");
        check!(rt::linalg::vector_norm((a_col.view(), (2, AxesIndex::Val(1)))), "[ 5 0]", "[2]");
        check!(rt::linalg::vector_norm((a_col.view(), (1, AxesIndex::Val(1)))), "[ 7 0]", "[2]");
    }

    #[test]
    fn doc_vector_norm_refusals_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &device));
        let a = rt::asarray((vec![3.0_f64, 4.0, 0.0, 0.0], [2, 2].c(), &device));

        // `'fro'` and `'nuc'` exist as order strings but are matrix-only orders
        for s in ["fro", "nuc"] {
            let err = rt::linalg::vector_norm_f((v.view(), s)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
            match &err.inner {
                RSTSRError::InvalidValue(msg) => {
                    assert!(msg.contains(&format!("'{s}' is not a vector norm order")), "{msg}")
                },
                _ => unreachable!(),
            }
        }
        let err = rt::linalg::vector_norm_f((v.view(), NormOrd::Fro)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let err = rt::linalg::vector_norm_f((v.view(), NormOrd::Nuc)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let err = rt::linalg::vector_norm_f((a.view(), (NormOrd::Fro, AxesIndex::None))).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // any other order string fails during argument conversion
        for s in ["nofro", "inf", "Fro"] {
            let err = rt::linalg::vector_norm_f((v.view(), s)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
            match &err.inner {
                RSTSRError::InvalidValue(msg) => assert!(msg.contains("invalid norm order"), "{msg}"),
                _ => unreachable!(),
            }
        }
        let parsed = "nofro".parse::<VectorNormArgs>();
        assert!(matches!(parsed, Err(ref e) if matches!(e.inner, RSTSRError::InvalidValue(_))), "{parsed:?}");
        // `"fro"` parses into args, but the call still rejects the matrix order
        let parsed = "fro".parse::<VectorNormArgs>().unwrap();
        let err = rt::linalg::vector_norm_f((v.view(), parsed)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // out-of-range axes report the original (possibly negative) axis and ndim
        for (axis, ndim) in [(5isize, 2usize), (-5, 2)] {
            let err = rt::linalg::vector_norm_f((a.view(), (2, AxesIndex::Val(axis)))).map(|_| ()).unwrap_err();
            match &err.inner {
                RSTSRError::AxisError { axis: got_axis, ndim: got_ndim } => {
                    assert_eq!((*got_axis, *got_ndim), (axis, ndim), "{err}");
                },
                other => panic!("expected AxisError, got {other:?}"),
            }
        }

        // duplicate axes are rejected
        let err = rt::linalg::vector_norm_f((a.view(), (2, AxesIndex::from([0isize, 0])))).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        match &err.inner {
            RSTSRError::InvalidValue(msg) => assert!(msg.contains("Duplicate axes"), "{msg}"),
            _ => unreachable!(),
        }

        // invalid axes are rejected even when the input is empty
        let empty2 = rt::asarray((Vec::<f64>::new(), [0, 3].c(), &device));
        let err = rt::linalg::vector_norm_f((empty2.view(), (2, AxesIndex::Val(9)))).map(|_| ()).unwrap_err();
        match &err.inner {
            RSTSRError::AxisError { axis, ndim } => assert_eq!((*axis, *ndim), (9, 2), "{err}"),
            other => panic!("expected AxisError, got {other:?}"),
        }

        // empty inputs with valid axes: reducing the zero-length axis leaves
        // an empty result, reducing the length-3 axis gives three zeros
        let n = rt::linalg::vector_norm((empty2.view(), (2, AxesIndex::Val(1))));
        println!("empty [0, 3] axis 1: {n}");
        assert_eq!(format!("{n}"), "[]");
        assert_eq!(format!("{:?}", n.shape()), "[0]");
        let n = rt::linalg::vector_norm((empty2.view(), (2, AxesIndex::Val(0))));
        println!("empty [0, 3] axis 0: {n}");
        assert_eq!(format!("{n}"), "[ 0 0 0]");
        assert_eq!(format!("{:?}", n.shape()), "[3]");
        let empty1 = rt::asarray((Vec::<f64>::new(), [0].c(), &device));
        for (label, n) in [
            ("2", rt::linalg::vector_norm((empty1.view(), 2))),
            ("-inf", rt::linalg::vector_norm((empty1.view(), f64::NEG_INFINITY))),
        ] {
            println!("empty [0] {label}: {n}");
            assert_eq!(format!("{n}"), "0", "empty {label}");
            assert_eq!(format!("{:?}", n.shape()), "[]", "empty {label} shape");
        }
    }

    #[test]
    fn doc_vector_norm_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &device));
        let a = rt::asarray((vec![3.0_f64, 4.0, 0.0, 0.0], [2, 2].c(), &device));

        for s in ["fro", "nuc", "nofro", "inf"] {
            let err = rt::linalg::vector_norm_f((v.view(), s)).map(|_| ()).unwrap_err();
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        }
        let err = rt::linalg::vector_norm_f((v.view(), NormOrd::Fro)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        let err = rt::linalg::vector_norm_f((v.view(), NormOrd::Nuc)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        let err = rt::linalg::vector_norm_f((a.view(), (2, AxesIndex::Val(5)))).map(|_| ()).unwrap_err();
        match &err.inner {
            RSTSRError::AxisError { axis, ndim } => assert_eq!((*axis, *ndim), (5, 2), "{err}"),
            other => panic!("expected AxisError, got {other:?}"),
        }
        let err = rt::linalg::vector_norm_f((a.view(), (2, AxesIndex::from([0isize, 0])))).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");

        // empty input behavior matches the faer device
        let empty2 = rt::asarray((Vec::<f64>::new(), [0, 3].c(), &device));
        check!(rt::linalg::vector_norm((empty2.view(), (2, AxesIndex::Val(1)))), "[]", "[0]");
        let err = rt::linalg::vector_norm_f((empty2.view(), (2, AxesIndex::Val(9)))).map(|_| ()).unwrap_err();
        match &err.inner {
            RSTSRError::AxisError { axis, ndim } => assert_eq!((*axis, *ndim), (9, 2), "{err}"),
            other => panic!("expected AxisError, got {other:?}"),
        }
        let empty1 = rt::asarray((Vec::<f64>::new(), [0].c(), &device));
        check!(rt::linalg::vector_norm((empty1.view(), 2)), "0", "[]");
        check!(rt::linalg::vector_norm((empty1.view(), f64::NEG_INFINITY)), "0", "[]");
    }
}
