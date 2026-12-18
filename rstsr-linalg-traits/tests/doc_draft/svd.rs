//! `doc_draft` twins for the [`svd`](rstsr_linalg_traits::traits_def::svd) anchor
//! docstring (`src/docs/svd.md`), the `svd_f`/`SVDAPI` docstrings, the
//! [`SVDResult`] result docstring, and the builder docstrings of [`SVDArgs`]
//! (`SVDArgs_Builder`) and the built record [`SVDArgs_`].
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. `u` and `vt` are not unique
//! (column signs/phases, repeated singular values), so they are never printed or
//! asserted; the tests check `A = U diag(s) Vt` and the orthonormality of `u` and
//! `vt` instead. The singular values and every shape are printed and asserted.
//!
//! `DeviceFaer` and `DeviceOpenBLAS` implement the same forms except that Faer
//! has no builder form (it is a compile error; the `doc_svd_builder_openblas`
//! test covers the builder contract) and neither device accepts a mutable view
//! through the bare or tuple forms (`a.view_mut()` does not compile; the builder
//! does accept one and still leaves it untouched).
//!
//! The complex tests pin a cross-device difference: on `DeviceFaer` the returned
//! `vt` is the unconjugated transpose `V^T`, while CPU BLAS devices return
//! `V^H`. On `DeviceFaer`, `A = U diag(s) conj(vt)` holds instead of
//! `A = U diag(s) vt`. See `doc_svd_complex_faer` and `doc_svd_complex_openblas`.

use num::Complex;
use rstsr::prelude::linalg::{SVDArgs, SVDResult};
use rstsr::prelude::*;
use rstsr_core::prelude_dev::{Error, RSTSRError};

/// Shape-checked `rt::allclose` (it checks shapes first because it broadcasts).
macro_rules! assert_allclose {
    ($a:expr, $b:expr, $tol:expr) => {{
        let a = $a;
        let b = $b;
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

/// `A == U diag(s) Vt` for a 2-D real slice; the leading `k x k` diagonal block
/// (`k = min(M, N)`) is used, so both thin and full factors pass.
macro_rules! assert_recon_2d {
    ($a:expr, $u:expr, $s:expr, $vt:expr, $tag:expr) => {{
        let a = $a;
        let u = $u;
        let s = $s;
        let vt = $vt;
        let av = a.view();
        let k = s.shape()[0];
        let rec = u.i((.., ..k)) % rt::diag(s) % vt.i((..k, ..));
        assert_eq!(rec.shape().as_slice(), av.shape().as_slice(), "reconstruction shape, {}", $tag);
        assert!(rt::allclose(&rec, &av, Some(1e-12)), "A = U diag(s) Vt failed, {}\nrec:\n{}\na:\n{}", $tag, rec, av);
    }};
}

/// `U^T U == I` and `Vt Vt^T == I` for a 2-D real factor pair (shape-checked);
/// the identity size follows the number of columns of `U` and rows of `Vt`.
macro_rules! assert_orthonormal_2d {
    ($device:expr, $u:expr, $vt:expr, $tag:expr) => {{
        let u = $u;
        let vt = $vt;
        let (ku, kv) = (u.shape()[1], vt.shape()[0]);
        let eye_u: Tensor<f64, _, Ix2> = rt::eye((ku, $device)).into_dim::<Ix2>();
        let eye_v: Tensor<f64, _, Ix2> = rt::eye((kv, $device)).into_dim::<Ix2>();
        let utu = u.t() % u;
        assert_eq!(utu.shape().as_slice(), eye_u.shape().as_slice(), "u^T u shape, {}", $tag);
        assert!(rt::allclose(&utu, &eye_u, Some(1e-12)), "u not orthonormal, {}\n{}", $tag, utu);
        let vtv = vt % vt.t();
        assert_eq!(vtv.shape().as_slice(), eye_v.shape().as_slice(), "vt vt^T shape, {}", $tag);
        assert!(rt::allclose(&vtv, &eye_v, Some(1e-12)), "vt not orthonormal, {}\n{}", $tag, vtv);
    }};
}

/// `U^H U == I`, `Vt^H Vt == I` and `Vt Vt^H == I` for a 2-D complex factor pair
/// (shape-checked). Note that both `Vt = V^H` and `Vt = V^T` are unitary, so
/// these checks do not distinguish the two; the reconstruction tests do.
macro_rules! assert_orthonormal_2d_complex {
    ($device:expr, $u:expr, $vt:expr, $tag:expr) => {{
        let u = $u;
        let vt = $vt;
        let (ku, kv) = (u.shape()[1], vt.shape()[0]);
        let eye_u: Tensor<Complex<f64>, _, Ix2> = rt::eye((ku, $device)).into_dim::<Ix2>();
        let eye_v: Tensor<Complex<f64>, _, Ix2> = rt::eye((kv, $device)).into_dim::<Ix2>();
        let uhu = rt::conj(u.t()) % u;
        assert_eq!(uhu.shape().as_slice(), eye_u.shape().as_slice(), "u^H u shape, {}", $tag);
        assert!(rt::allclose(&uhu, &eye_u, Some(1e-12)), "u not unitary, {}\n{}", $tag, uhu);
        let vhv = rt::conj(vt.t()) % vt;
        assert_eq!(vhv.shape().as_slice(), eye_v.shape().as_slice(), "vt^H vt shape, {}", $tag);
        assert!(rt::allclose(&vhv, &eye_v, Some(1e-12)), "vt not unitary, {}\n{}", $tag, vhv);
        let vvh = vt % rt::conj(vt.t());
        assert_eq!(vvh.shape().as_slice(), eye_v.shape().as_slice(), "vt vt^H shape, {}", $tag);
        assert!(rt::allclose(&vvh, &eye_v, Some(1e-12)), "vt vt^H not identity, {}\n{}", $tag, vvh);
    }};
}

/// The `RSTSRError` variant name of a failure, for stable labels.
fn error_kind(err: &RSTSRError) -> &'static str {
    match err {
        RSTSRError::InvalidLayout(_) => "InvalidLayout",
        RSTSRError::InvalidValue(_) => "InvalidValue",
        RSTSRError::BuilderError(_) => "BuilderError",
        RSTSRError::UnImplemented(_) => "UnImplemented",
        _ => "Other",
    }
}

/// The message payload of a shape/value/layout failure.
fn error_message(err: &Error) -> &str {
    match &err.inner {
        RSTSRError::InvalidLayout(msg) | RSTSRError::InvalidValue(msg) | RSTSRError::UnImplemented(msg) => msg,
        _ => "",
    }
}

/// The standard 2-step diagonal example on one device: `A = diag(3, 1)`.
macro_rules! check_primary {
    ($device:expr, $tag:expr) => {{
        let device = $device;
        let a: Tensor<f64, _, Ix2> =
            rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
        let a_data = || rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device));

        // bare call: full SVD by default
        let r = rt::linalg::svd(&a);
        let line = format!("s = {}", r.s);
        println!("{line}");
        assert_eq!(line, "s = [ 3 1]");
        let line = format!("u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
        println!("{line}");
        assert_eq!(line, "u [2, 2], s [2], vt [2, 2]");
        let _: &Tensor<f64, _, Ix1> = &r.s;
        assert_recon_2d!(&a, &r.u, &r.s, &r.vt, "primary full");
        assert_orthonormal_2d!(&device, &r.u, &r.vt, "primary full");
        assert_allclose!(&a, &a_data(), 0.0);

        // tuple forms: explicit `true`, explicit `false`, read-only and owned
        let r_true = rt::linalg::svd((&a, true));
        assert_eq!(format!("{}", r_true.s), "[ 3 1]");
        let r_thin = rt::linalg::svd((&a, false));
        let line = format!("thin: u {:?}, s {:?}, vt {:?}", r_thin.u.shape(), r_thin.s.shape(), r_thin.vt.shape());
        println!("{line}");
        assert_eq!(line, "thin: u [2, 2], s [2], vt [2, 2]");
        assert_recon_2d!(&a, &r_thin.u, &r_thin.s, &r_thin.vt, "primary thin");
        assert_orthonormal_2d!(&device, &r_thin.u, &r_thin.vt, "primary thin");
        let r_view = rt::linalg::svd((a.view(), false));
        let r_owned = rt::linalg::svd((a.to_owned(), false));
        assert_eq!(format!("{}", r_view.s), "[ 3 1]");
        assert_eq!(format!("{}", r_owned.s), "[ 3 1]");

        // the fallible entry points accept the same forms
        assert_eq!(format!("{}", rt::linalg::svd_f(&a).unwrap().s), "[ 3 1]");
        assert_eq!(format!("{}", rt::linalg::svd_f((&a, true)).unwrap().s), "[ 3 1]");
        assert_eq!(format!("{}", rt::linalg::svd_f((a.view(), false)).unwrap().s), "[ 3 1]");
        assert_eq!(format!("{}", rt::linalg::svd_f(a.to_owned()).unwrap().s), "[ 3 1]");
        assert_allclose!(&a, &a_data(), 0.0);
        let _ = $tag;
    }};
}

mod doc_svd {
    use super::*;

    #[test]
    fn doc_svd_primary_faer() {
        check_primary!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svd_primary_openblas() {
        check_primary!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Tall, wide and square matrices in both complete (`full_matrices = true`)
    /// and reduced (`false`) modes: shapes, singular values, reconstruction and
    /// orthonormality.
    macro_rules! check_shapes {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            // tall 3x2: diag(2, 1) padded with a zero row
            let a_tall: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3usize, 2].c(), &device)).into_dim::<Ix2>();
            // wide 2x3: diag(2, 1) padded with a zero column
            let a_wide: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0], [2usize, 3].c(), &device)).into_dim::<Ix2>();
            for (a, name, full, shapes, s_text) in [
                (&a_tall, "tall", true, "tall full: u [3, 3], s [2], vt [2, 2]; s = [ 2 1]", "[ 2 1]"),
                (&a_tall, "tall", false, "tall thin: u [3, 2], s [2], vt [2, 2]; s = [ 2 1]", "[ 2 1]"),
                (&a_wide, "wide", true, "wide full: u [2, 2], s [2], vt [3, 3]; s = [ 2 1]", "[ 2 1]"),
                (&a_wide, "wide", false, "wide thin: u [2, 2], s [2], vt [2, 3]; s = [ 2 1]", "[ 2 1]"),
            ] {
                let r = rt::linalg::svd((a, full));
                let mode = if full { "full" } else { "thin" };
                let line = format!(
                    "{name} {mode}: u {:?}, s {:?}, vt {:?}; s = {}",
                    r.u.shape(),
                    r.s.shape(),
                    r.vt.shape(),
                    r.s
                );
                println!("{line}");
                assert_eq!(line, shapes);
                assert_eq!(format!("{}", r.s), s_text);
                let _: &Tensor<f64, _, Ix1> = &r.s;
                assert_recon_2d!(a, &r.u, &r.s, &r.vt, format!("{name} full={full}"));
                assert_orthonormal_2d!(&device, &r.u, &r.vt, format!("{name} full={full}"));
            }
            // square: complete and reduced modes have identical shapes
            for full in [true, false] {
                let a: Tensor<f64, _, Ix2> =
                    rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
                let r = rt::linalg::svd((&a, full));
                let mode = if full { "full" } else { "thin" };
                let line = format!(
                    "square {mode}: u {:?}, s {:?}, vt {:?}; s = {}",
                    r.u.shape(),
                    r.s.shape(),
                    r.vt.shape(),
                    r.s
                );
                println!("{line}");
                let expected = format!("square {mode}: u [2, 2], s [2], vt [2, 2]; s = [ 3 1]");
                assert_eq!(line, expected);
                assert_recon_2d!(&a, &r.u, &r.s, &r.vt, format!("square {mode}"));
                assert_orthonormal_2d!(&device, &r.u, &r.vt, format!("square {mode}"));
            }
            // vector-like 1x3 and 3x1: s has shape [1] and equals sqrt(12)
            let a_13: Tensor<f64, _, Ix2> =
                rt::asarray((vec![2.0_f64, 2.0, 2.0], [1usize, 3].c(), &device)).into_dim::<Ix2>();
            let a_31: Tensor<f64, _, Ix2> =
                rt::asarray((vec![2.0_f64, 2.0, 2.0], [3usize, 1].c(), &device)).into_dim::<Ix2>();
            for (a, name, full, expected) in [
                (&a_13, "1x3", true, "1x3 full: u [1, 1], s [1], vt [3, 3]"),
                (&a_13, "1x3", false, "1x3 thin: u [1, 1], s [1], vt [1, 3]"),
                (&a_31, "3x1", true, "3x1 full: u [3, 3], s [1], vt [1, 1]"),
                (&a_31, "3x1", false, "3x1 thin: u [3, 1], s [1], vt [1, 1]"),
            ] {
                let r = rt::linalg::svd((a, full));
                let mode = if full { "full" } else { "thin" };
                let line = format!("{name} {mode}: u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
                println!("{line}");
                assert_eq!(line, expected);
                assert!((r.s.to_vec()[0] - 12.0_f64.sqrt()).abs() < 1e-12, "{name} s: {}", r.s);
                assert_recon_2d!(a, &r.u, &r.s, &r.vt, format!("{name} full={full}"));
                assert_orthonormal_2d!(&device, &r.u, &r.vt, format!("{name} full={full}"));
            }
            // 1x1: single exact singular value
            let a_11: Tensor<f64, _, Ix2> = rt::asarray((vec![2.0_f64], [1usize, 1].c(), &device)).into_dim::<Ix2>();
            for full in [true, false] {
                let r = rt::linalg::svd((&a_11, full));
                let mode = if full { "full" } else { "thin" };
                let line =
                    format!("1x1 {mode}: u {:?}, s {:?}, vt {:?}; s = {}", r.u.shape(), r.s.shape(), r.vt.shape(), r.s);
                println!("{line}");
                assert_eq!(line, format!("1x1 {mode}: u [1, 1], s [1], vt [1, 1]; s = [ 2]"));
                assert_recon_2d!(&a_11, &r.u, &r.s, &r.vt, format!("1x1 {mode}"));
                assert_orthonormal_2d!(&device, &r.u, &r.vt, format!("1x1 {mode}"));
            }
            // tall full: the extra `U` columns are orthonormal and `Vt` stays 2x2
            let r = rt::linalg::svd((&a_tall, true));
            let _: &Tensor<f64, _, Ix2> = &r.u;
            let _: &Tensor<f64, _, Ix2> = &r.vt;
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svd_shapes_faer() {
        check_shapes!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svd_shapes_openblas() {
        check_shapes!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Stacked input in both device orders: the matrix axes move from the last
    /// two (RowMajor) to the first two (ColMajor) and the singular-value axis
    /// moves with them. Uses three 2x2 diagonal matrices and two 2x3 matrices.
    macro_rules! check_stack_orders {
        ($device:expr, $tag:expr) => {{
            // three 2x2 matrices: diag(3, 1), diag(2, 1), I
            let data = vec![3.0_f64, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
            let mut row_dev = $device;
            row_dev.set_default_order(RowMajor);
            let a_row: Tensor<f64, _, Ix3> =
                rt::asarray((data.clone(), [3usize, 2, 2].c(), &row_dev)).into_dim::<Ix3>();
            let mut col_dev = $device;
            col_dev.set_default_order(ColMajor);
            let a_col: Tensor<f64, _, Ix3> = rt::asarray((data, [2usize, 2, 3].f(), &col_dev)).into_dim::<Ix3>();

            // RowMajor: batch leads, matrix axes are the last two; s has shape (batch, k)
            for full in [true, false] {
                let r = rt::linalg::svd((&a_row, full));
                let mode = if full { "full" } else { "thin" };
                let line =
                    format!("row square {mode}: u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
                println!("{line}");
                assert_eq!(line, format!("row square {mode}: u [3, 2, 2], s [3, 2], vt [3, 2, 2]"));
                let line = format!("row square {mode} s =\n{}", r.s);
                println!("{line}");
                assert_eq!(line, format!("row square {mode} s =\n[[ 3 1]\n [ 2 1]\n [ 1 1]]"));
                for i in 0..3 {
                    let a_i = a_row.i((i, .., ..)).to_owned();
                    let u_i = r.u.i((i, .., ..)).to_owned();
                    let s_i = r.s.i((i, ..)).to_owned();
                    let vt_i = r.vt.i((i, .., ..)).to_owned();
                    assert_recon_2d!(&a_i, &u_i, &s_i, &vt_i, format!("row square {mode} slice {i}"));
                    assert_orthonormal_2d!(&row_dev, &u_i, &vt_i, format!("row square {mode} slice {i}"));
                }
            }
            // ColumnMajor: matrix axes are the first two; s has shape (k, batch)
            for full in [true, false] {
                let r = rt::linalg::svd((&a_col, full));
                let mode = if full { "full" } else { "thin" };
                let line =
                    format!("col square {mode}: u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
                println!("{line}");
                assert_eq!(line, format!("col square {mode}: u [2, 2, 3], s [2, 3], vt [2, 2, 3]"));
                let line = format!("col square {mode} s =\n{}", r.s);
                println!("{line}");
                assert_eq!(line, format!("col square {mode} s =\n[[ 3 2 1]\n [ 1 1 1]]"));
                for i in 0..3 {
                    let a_i = a_col.i((.., .., i)).to_owned();
                    let u_i = r.u.i((.., .., i)).to_owned();
                    let s_i = r.s.i((.., i)).to_owned();
                    let vt_i = r.vt.i((.., .., i)).to_owned();
                    assert_recon_2d!(&a_i, &u_i, &s_i, &vt_i, format!("col square {mode} slice {i}"));
                    assert_orthonormal_2d!(&col_dev, &u_i, &vt_i, format!("col square {mode} slice {i}"));
                }
            }

            // two 2x3 matrices: [[1,0,0],[0,2,0]] and [[0,0,3],[0,4,0]]
            let row_data = vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0];
            let col_data = vec![1.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 3.0, 0.0];
            let a_wide_row: Tensor<f64, _, Ix3> =
                rt::asarray((row_data, [2usize, 2, 3].c(), &row_dev)).into_dim::<Ix3>();
            let a_wide_col: Tensor<f64, _, Ix3> =
                rt::asarray((col_data, [2usize, 3, 2].f(), &col_dev)).into_dim::<Ix3>();
            for (a, dev, name, full, shapes, s_text) in [
                (
                    &a_wide_row,
                    &row_dev,
                    "row wide",
                    true,
                    "row wide full: u [2, 2, 2], s [2, 2], vt [2, 3, 3]",
                    "row wide full s =\n[[ 2 1]\n [ 4 3]]",
                ),
                (
                    &a_wide_row,
                    &row_dev,
                    "row wide",
                    false,
                    "row wide thin: u [2, 2, 2], s [2, 2], vt [2, 2, 3]",
                    "row wide thin s =\n[[ 2 1]\n [ 4 3]]",
                ),
                (
                    &a_wide_col,
                    &col_dev,
                    "col wide",
                    true,
                    "col wide full: u [2, 2, 2], s [2, 2], vt [3, 3, 2]",
                    "col wide full s =\n[[ 2 4]\n [ 1 3]]",
                ),
                (
                    &a_wide_col,
                    &col_dev,
                    "col wide",
                    false,
                    "col wide thin: u [2, 2, 2], s [2, 2], vt [2, 3, 2]",
                    "col wide thin s =\n[[ 2 4]\n [ 1 3]]",
                ),
            ] {
                let r = rt::linalg::svd((a, full));
                let mode = if full { "full" } else { "thin" };
                let line = format!("{name} {mode}: u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
                println!("{line}");
                assert_eq!(line, shapes);
                let line = format!("{name} {mode} s =\n{}", r.s);
                println!("{line}");
                assert_eq!(line, s_text);
                let _ = dev;
            }
            // the two orders hold the same two matrices, so their per-slice
            // singular values agree (only the axis order differs)
            let r_row = rt::linalg::svd((&a_wide_row, false));
            let r_col = rt::linalg::svd((&a_wide_col, false));
            for i in 0..2 {
                // the two devices are distinct instances, so compare the
                // displayed values instead of calling cross-device `allclose`
                let s_row_i = r_row.s.i((i, ..)).to_owned();
                let s_col_i = r_col.s.i((.., i)).to_owned();
                assert_eq!(format!("{s_row_i}"), format!("{s_col_i}"), "per-slice singular values across orders");
                let a_row_i = a_wide_row.i((i, .., ..)).to_owned();
                let a_col_i = a_wide_col.i((.., .., i)).to_owned();
                assert_eq!(format!("{a_row_i}"), format!("{a_col_i}"), "the two orders hold the same matrices");
            }
            // per-slice reconstruction and orthonormality for the wide pair
            for full in [true, false] {
                let r_row = rt::linalg::svd((&a_wide_row, full));
                let r_col = rt::linalg::svd((&a_wide_col, full));
                for i in 0..2 {
                    let a_i = a_wide_row.i((i, .., ..)).to_owned();
                    let u_i = r_row.u.i((i, .., ..)).to_owned();
                    let s_i = r_row.s.i((i, ..)).to_owned();
                    let vt_i = r_row.vt.i((i, .., ..)).to_owned();
                    assert_recon_2d!(&a_i, &u_i, &s_i, &vt_i, format!("row wide full={full} slice {i}"));
                    assert_orthonormal_2d!(&row_dev, &u_i, &vt_i, format!("row wide full={full} slice {i}"));
                    let a_i = a_wide_col.i((.., .., i)).to_owned();
                    let u_i = r_col.u.i((.., .., i)).to_owned();
                    let s_i = r_col.s.i((.., i)).to_owned();
                    let vt_i = r_col.vt.i((.., .., i)).to_owned();
                    assert_recon_2d!(&a_i, &u_i, &s_i, &vt_i, format!("col wide full={full} slice {i}"));
                    assert_orthonormal_2d!(&col_dev, &u_i, &vt_i, format!("col wide full={full} slice {i}"));
                }
            }
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svd_stack_orders_faer() {
        check_stack_orders!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svd_stack_orders_openblas() {
        check_stack_orders!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Complex input on one device. `A = U diag(s) Vt` holds on CPU BLAS
    /// (`Vt = V^H`) but not on Faer, where `Vt = V^T` and the conjugate of `Vt`
    /// gives `V^H`. The real matrix reconstructs with either spelling.
    macro_rules! check_complex {
        ($device:expr, $vt_reconstructs:expr, $conj_vt_reconstructs:expr) => {{
            let device = $device;
            let data = vec![
                Complex::new(1.0_f64, 1.0),
                Complex::new(2.0, 0.0),
                Complex::new(0.0, 3.0),
                Complex::new(4.0, -2.0),
                Complex::new(1.0, 0.0),
                Complex::new(0.0, -1.0),
            ];
            let a: Tensor<Complex<f64>, _, Ix2> = rt::asarray((data, [3usize, 2].c(), &device)).into_dim::<Ix2>();
            let k = 2usize;
            for full in [true, false] {
                let r = rt::linalg::svd((&a, full));
                let mode = if full { "full" } else { "thin" };
                let line = format!("complex {mode}: u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
                println!("{line}");
                assert_eq!(line, format!("complex {mode}: u [3, {}], s [2], vt [2, 2]", if full { 3 } else { 2 }));
                let _: &Tensor<f64, _, Ix1> = &r.s;
                let s_is_f64 = std::any::type_name_of_val(&r.s).contains("f64");
                let line = format!("complex {mode} s is real f64: {s_is_f64}");
                println!("{line}");
                assert_eq!(line, format!("complex {mode} s is real f64: true"));
                let s_vals = r.s.to_vec();
                let descending = s_vals.windows(2).all(|w| w[0] >= w[1]);
                let line = format!("complex {mode} s sorted descending: {descending}");
                println!("{line}");
                assert_eq!(line, format!("complex {mode} s sorted descending: true"));
                // both `vt` and `conj(vt)` are unitary; only reconstruction
                // distinguishes `V^T` from `V^H`
                assert_orthonormal_2d_complex!(&device, &r.u, &r.vt, format!("complex {mode}"));
                let recon_vt = r.u.i((.., ..k)) % rt::diag(&r.s) % r.vt.i((..k, ..));
                let recon_conj = r.u.i((.., ..k)) % rt::diag(&r.s) % rt::conj(r.vt.view()).i((..k, ..));
                let ok_vt = rt::allclose(&recon_vt, &a, Some(1e-12));
                let ok_conj = rt::allclose(&recon_conj, &a, Some(1e-12));
                assert_eq!(ok_vt, $vt_reconstructs, "complex {mode} A = U diag(s) vt, device correctness");
                assert_eq!(ok_conj, $conj_vt_reconstructs, "complex {mode} A = U diag(s) conj(vt), device correctness");
                let line = format!("complex {mode} A = U diag(s) vt: {ok_vt}");
                println!("{line}");
                assert_eq!(line, format!("complex {mode} A = U diag(s) vt: {}", $vt_reconstructs));
                let line = format!("complex {mode} A = U diag(s) conj(vt): {ok_conj}");
                println!("{line}");
                assert_eq!(line, format!("complex {mode} A = U diag(s) conj(vt): {}", $conj_vt_reconstructs));
                // `svdvals` returns the same real spectrum
                let sv = rt::linalg::svdvals(&a);
                let agrees = rt::allclose(&sv, &r.s, Some(1e-12));
                let line = format!("complex {mode} svdvals agrees with s: {agrees}");
                println!("{line}");
                assert_eq!(line, format!("complex {mode} svdvals agrees with s: true"));
                let _ = &sv;
            }
            // real matrix: conj is the identity, so both spellings reconstruct
            let ar: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let rr = rt::linalg::svd(&ar);
            let recon_vt = &rr.u % rt::diag(&rr.s) % &rr.vt;
            let recon_conj = &rr.u % rt::diag(&rr.s) % &rt::conj(rr.vt.view());
            let ok_vt = rt::allclose(&recon_vt, &ar, Some(1e-12));
            let ok_conj = rt::allclose(&recon_conj, &ar, Some(1e-12));
            assert!(ok_vt && ok_conj);
            let line = format!("real A = U diag(s) vt: {ok_vt}; A = U diag(s) conj(vt): {ok_conj}");
            println!("{line}");
            assert_eq!(line, "real A = U diag(s) vt: true; A = U diag(s) conj(vt): true");
        }};
    }

    #[test]
    fn doc_svd_complex_faer() {
        check_complex!(DeviceFaer::default(), false, true);
    }

    #[test]
    fn doc_svd_complex_openblas() {
        check_complex!(DeviceOpenBLAS::default(), true, false);
    }

    /// Ownership: read-only inputs are untouched, every result field is a fresh
    /// buffer, and an owned input is consumed without being reused. On OpenBLAS
    /// the builder accepts a mutable view and still leaves it untouched.
    macro_rules! check_ownership {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            let a: Tensor<f64, _, Ix2> =
                rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let a_data = || rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device));
            let a_ptr = a.storage().as_ptr();

            let r = rt::linalg::svd(&a);
            let unchanged = rt::allclose(&a, &a_data(), None);
            let aliases =
                r.u.storage().as_ptr() == a_ptr || r.s.storage().as_ptr() == a_ptr || r.vt.storage().as_ptr() == a_ptr;
            println!("read-only input unchanged: {unchanged}");
            assert_eq!(format!("read-only input unchanged: {unchanged}"), "read-only input unchanged: true");
            println!("read-only outputs alias input: {aliases}");
            assert_eq!(format!("read-only outputs alias input: {aliases}"), "read-only outputs alias input: false");

            let r = rt::linalg::svd(a.view());
            let aliases =
                r.u.storage().as_ptr() == a_ptr || r.s.storage().as_ptr() == a_ptr || r.vt.storage().as_ptr() == a_ptr;
            println!("view outputs alias input: {aliases}");
            assert_eq!(format!("view outputs alias input: {aliases}"), "view outputs alias input: false");
            assert!(rt::allclose(&a, &a_data(), None));

            let owned = a.to_owned();
            let owned_ptr = owned.storage().as_ptr();
            let r = rt::linalg::svd(owned);
            let aliases = r.u.storage().as_ptr() == owned_ptr
                || r.s.storage().as_ptr() == owned_ptr
                || r.vt.storage().as_ptr() == owned_ptr;
            println!("owned outputs alias input: {aliases}");
            assert_eq!(format!("owned outputs alias input: {aliases}"), "owned outputs alias input: false");
            assert_recon_2d!(&a, &r.u, &r.s, &r.vt, "owned");

            // the tuple forms keep the same ownership contract
            let mut forms_ok = true;
            for full in [true, false] {
                let r1 = rt::linalg::svd((&a, full));
                let r2 = rt::linalg::svd((a.view(), full));
                let r3 = rt::linalg::svd((a.to_owned(), full));
                forms_ok &= format!("{}", r1.s) == "[ 3 1]"
                    && format!("{}", r2.s) == "[ 3 1]"
                    && format!("{}", r3.s) == "[ 3 1]";
            }
            assert!(forms_ok);
            assert!(rt::allclose(&a, &a_data(), None));

            // `SVDResult`: public fields, tuple conversion in both directions
            let result = rt::linalg::svd(&a);
            let SVDResult { u, s, vt } = result;
            let rebuilt = SVDResult::from((u, s, vt));
            let line = format!("converted s = {}", rebuilt.s);
            println!("{line}");
            assert_eq!(line, "converted s = [ 3 1]");
            println!(
                "rebuilt fields: u {:?}, s {:?}, vt {:?}",
                rebuilt.u.shape(),
                rebuilt.s.shape(),
                rebuilt.vt.shape()
            );
            assert_eq!(
                format!(
                    "rebuilt fields: u {:?}, s {:?}, vt {:?}",
                    rebuilt.u.shape(),
                    rebuilt.s.shape(),
                    rebuilt.vt.shape()
                ),
                "rebuilt fields: u [2, 2], s [2], vt [2, 2]"
            );
            assert_recon_2d!(&a, &rebuilt.u, &rebuilt.s, &rebuilt.vt, "converted");

            // the owned input of the tuple form is not reused as an output
            let owned = a.to_owned();
            let owned_ptr = owned.storage().as_ptr();
            let r = rt::linalg::svd((owned, false));
            assert_ne!(r.u.storage().as_ptr(), owned_ptr);
            assert_ne!(r.vt.storage().as_ptr(), owned_ptr);
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svd_ownership_faer() {
        check_ownership!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svd_ownership_openblas() {
        check_ownership!(DeviceOpenBLAS::default(), "openblas");
        // the builder accepts a mutable view, but the input is still never
        // written: `SVDArgs_` hands a read-only view to the driver
        let device = DeviceOpenBLAS::default();
        let a: Tensor<f64, _, Ix2> =
            rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let record = SVDArgs::default().a(m.view_mut()).build().unwrap();
        let r = rt::linalg::svd(record);
        let unchanged = rt::allclose(&m, &a, None);
        let aliases =
            r.u.storage().as_ptr() == m_ptr || r.s.storage().as_ptr() == m_ptr || r.vt.storage().as_ptr() == m_ptr;
        println!("builder mutable view unchanged: {unchanged}");
        assert_eq!(format!("builder mutable view unchanged: {unchanged}"), "builder mutable view unchanged: true");
        println!("builder mutable view outputs alias input: {aliases}");
        assert_eq!(
            format!("builder mutable view outputs alias input: {aliases}"),
            "builder mutable view outputs alias input: false"
        );
        assert_eq!(format!("{}", r.s), "[ 3 1]");
        assert!(m.storage().as_ptr() == m_ptr);
    }

    /// Builder contract on CPU BLAS devices: defaults, required `a`, accepted
    /// drivers, `full_matrices = None`, and the built record / un-built builder.
    #[test]
    fn doc_svd_builder_openblas() {
        let device = DeviceOpenBLAS::default();
        // tall 3x2: diag(2, 1) padded with a zero row; s = [2, 1]
        let a: Tensor<f64, _, Ix2> =
            rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3usize, 2].c(), &device)).into_dim::<Ix2>();

        // defaults of the built record
        let args = SVDArgs::default().a(a.view()).build().unwrap();
        assert_eq!(args.a.shape().as_slice(), [3usize, 2].as_slice());
        assert_eq!(args.full_matrices, Some(true));
        assert!(args.driver.is_none());
        let line = format!("defaults: full_matrices {:?}, driver {:?}", args.full_matrices, args.driver);
        println!("{line}");
        assert_eq!(line, "defaults: full_matrices Some(true), driver None");

        // `a` is required: building without it fails at build time
        let empty: SVDArgs<'_, DeviceOpenBLAS, f64> = SVDArgs::default();
        let err = empty.build().err().unwrap();
        assert!(matches!(err.inner, RSTSRError::BuilderError(_)), "{err}");
        let line = format!("missing a: {:?}", err.inner);
        println!("{line}");
        assert_eq!(line, "missing a: BuilderError(UninitializedFieldError(\"a\"))");

        // the built record is accepted directly; default is the complete SVD
        let record = SVDArgs::default().a(a.view()).build().unwrap();
        let r = rt::linalg::svd(record);
        let line =
            format!("builder default: u {:?}, s {:?}, vt {:?}; s = {}", r.u.shape(), r.s.shape(), r.vt.shape(), r.s);
        println!("{line}");
        assert_eq!(line, "builder default: u [3, 3], s [2], vt [2, 2]; s = [ 2 1]");
        assert_recon_2d!(&a, &r.u, &r.s, &r.vt, "builder default");

        // the un-built builder is also accepted and builds with the defaults
        let r = rt::linalg::svd(SVDArgs::default().a(a.view()));
        let line =
            format!("un-built builder: u {:?}, s {:?}, vt {:?}; s = {}", r.u.shape(), r.s.shape(), r.vt.shape(), r.s);
        println!("{line}");
        assert_eq!(line, "un-built builder: u [3, 3], s [2], vt [2, 2]; s = [ 2 1]");

        // full_matrices = false gives the reduced factors
        let record = SVDArgs::default().a(a.view()).full_matrices(false).build().unwrap();
        let r = rt::linalg::svd(record);
        let line =
            format!("builder thin: u {:?}, s {:?}, vt {:?}; s = {}", r.u.shape(), r.s.shape(), r.vt.shape(), r.s);
        println!("{line}");
        assert_eq!(line, "builder thin: u [3, 2], s [2], vt [2, 2]; s = [ 2 1]");
        assert_recon_2d!(&a, &r.u, &r.s, &r.vt, "builder thin");
        let r = rt::linalg::svd(SVDArgs::default().a(a.view()).full_matrices(Some(false)).build().unwrap());
        assert_eq!(format!("{:?} {:?} {:?}", r.u.shape(), r.s.shape(), r.vt.shape()), "[3, 2] [2] [2, 2]");
        assert_eq!(format!("{}", r.s), "[ 2 1]");
        assert_recon_2d!(&a, &r.u, &r.s, &r.vt, "full_matrices Some(false)");
        let r = rt::linalg::svd(SVDArgs::default().a(a.view()).full_matrices(Some(true)).build().unwrap());
        assert_eq!(format!("{:?}", r.u.shape()), "[3, 3]");

        // `full_matrices = None` asks for singular values only, which `svd` refuses
        let args = SVDArgs::default().a(a.view()).full_matrices(None).build().unwrap();
        let err = rt::linalg::svd_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(error_message(&err).contains("`svd` must compute UV"), "{err}");
        let line = format!("full_matrices None: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "full_matrices None: InvalidValue");

        // accepted drivers: the default is GESDD; GESVD is also accepted
        for driver in [None, Some("gesvd"), Some("gesdd")] {
            let args = SVDArgs::default().a(a.view()).driver(driver).build().unwrap();
            let r = rt::linalg::svd_f(args).unwrap();
            let name = driver.unwrap_or("default");
            let line = format!("driver {name}: s = {}", r.s);
            println!("{line}");
            assert_eq!(line, format!("driver {name}: s = [ 2 1]"));
            assert_recon_2d!(&a, &r.u, &r.s, &r.vt, format!("driver {name}"));
        }
        // an unknown driver is refused at run time by the shared BLAS helper
        let args = SVDArgs::default().a(a.view()).driver("nope").build().unwrap();
        let err = rt::linalg::svd_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(error_message(&err).contains("\"driver\" = \"nope\""), "{err}");
        let line = format!("driver nope: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "driver nope: InvalidValue");

        // the fallible path accepts the built record too
        let record = SVDArgs::default().a(a.view()).full_matrices(false).build().unwrap();
        assert_eq!(format!("{}", rt::linalg::svd_f(record).unwrap().s), "[ 2 1]");
    }

    /// Refusals of the `svd` entry points on both devices.
    #[test]
    fn doc_svd_refusals() {
        // Faer: fewer than two dimensions
        let fdev = DeviceFaer::default();
        let vf: Tensor<f64, _, Ix1> = rt::asarray((vec![1.0_f64, 2.0], [2usize], &fdev)).into_dim::<Ix1>();
        let err = rt::linalg::svd_f(&vf).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(error_message(&err).contains("expected at least 2 dimensions, got 1"), "{err}");
        let line = format!("faer 1-D: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "faer 1-D: InvalidLayout");
        let zf: Tensor<f64, _, IxD> = rt::zeros(([], &fdev));
        let err = rt::linalg::svd_f(&zf).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(error_message(&err).contains("expected at least 2 dimensions, got 0"), "{err}");
        let line = format!("faer 0-D: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "faer 0-D: InvalidLayout");
        // Faer has no builder form and no invalid-driver path: the builder call
        // is a compile error (see the L2 doc-code report).

        // OpenBLAS: fewer than two dimensions
        let device = DeviceOpenBLAS::default();
        let v: Tensor<f64, _, Ix1> = rt::asarray((vec![1.0_f64, 2.0], [2usize], &device)).into_dim::<Ix1>();
        let err = rt::linalg::svd_f(&v).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(error_message(&err).contains("expected at least 2 dimensions, got 1"), "{err}");
        let line = format!("openblas 1-D: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "openblas 1-D: InvalidLayout");
        let z: Tensor<f64, _, IxD> = rt::zeros(([], &device));
        let err = rt::linalg::svd_f(&z).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        assert!(error_message(&err).contains("expected at least 2 dimensions, got 0"), "{err}");
        let line = format!("openblas 0-D: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "openblas 0-D: InvalidLayout");

        // an empty 1-D tensor is still fewer than two dimensions
        let v0: Tensor<f64, _, IxD> = rt::zeros(([0usize], &device));
        let err = rt::linalg::svd_f(&v0).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // the shared BLAS helper still dispatches for a zero-size 2-D slice, so
        // an unknown driver is refused even for a 0x3 matrix
        let a0: Tensor<f64, _, Ix2> = rt::zeros(([0usize, 3], &device)).into_dim::<Ix2>();
        let args = SVDArgs::default().a(a0.view()).driver("nope").build().unwrap();
        let err = rt::linalg::svd_f(args).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err}");
        assert!(error_message(&err).contains("\"driver\" = \"nope\""), "{err}");
        let line = format!("openblas zero-size invalid driver: {}", error_kind(&err.inner));
        println!("{line}");
        assert_eq!(line, "openblas zero-size invalid driver: InvalidValue");
    }

    /// Degenerate shapes: zero-size slices and empty batches, in both device
    /// orders and both modes.
    macro_rules! check_zero_size {
        ($device:expr, $tag:expr) => {{
            // 2-D zero-size slices on a row-major device
            let mut row_dev = $device;
            row_dev.set_default_order(RowMajor);
            for (m, n) in [(0usize, 3usize), (3, 0), (0, 0)] {
                for full in [true, false] {
                    let z: Tensor<f64, _, Ix2> = rt::zeros(([m, n], &row_dev)).into_dim::<Ix2>();
                    let r = rt::linalg::svd_f((&z, full)).expect("zero-size SVD must not fail");
                    let mode = if full { "full" } else { "thin" };
                    let line =
                        format!("zero {m}x{n} {mode}: u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
                    println!("{line}");
                    let expected = match (m, n, full) {
                        (0, 3, true) => "u [0, 0], s [0], vt [3, 3]",
                        (0, 3, false) => "u [0, 0], s [0], vt [0, 3]",
                        (3, 0, true) => "u [3, 3], s [0], vt [0, 0]",
                        (3, 0, false) => "u [3, 0], s [0], vt [0, 0]",
                        _ => "u [0, 0], s [0], vt [0, 0]",
                    };
                    assert_eq!(line, format!("zero {m}x{n} {mode}: {expected}"));
                    assert_eq!(r.s.size(), 0);
                    // full mode: the non-empty square factor is the identity
                    if full && m == 0 && n == 3 {
                        let eye3: Tensor<f64, _, Ix2> = rt::eye((3usize, &row_dev)).into_dim::<Ix2>();
                        let is_eye = rt::allclose(&r.vt, &eye3, Some(0.0));
                        let line = format!("zero 0x3 full: vt is I3: {is_eye}");
                        println!("{line}");
                        assert_eq!(line, "zero 0x3 full: vt is I3: true");
                    }
                    if full && m == 3 && n == 0 {
                        let eye3: Tensor<f64, _, Ix2> = rt::eye((3usize, &row_dev)).into_dim::<Ix2>();
                        let is_eye = rt::allclose(&r.u, &eye3, Some(0.0));
                        let line = format!("zero 3x0 full: u is I3: {is_eye}");
                        println!("{line}");
                        assert_eq!(line, "zero 3x0 full: u is I3: true");
                    }
                }
            }
            // empty batch under RowMajor: batch leads, matrix axes stay last
            let eb_row: Tensor<f64, _, Ix3> = rt::zeros(([0usize, 2, 2], &row_dev)).into_dim::<Ix3>();
            for full in [true, false] {
                let r = rt::linalg::svd((&eb_row, full));
                let mode = if full { "full" } else { "thin" };
                let line =
                    format!("empty row batch {mode}: u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
                println!("{line}");
                assert_eq!(line, format!("empty row batch {mode}: u [0, 2, 2], s [0, 2], vt [0, 2, 2]"));
            }
            // empty batch under ColMajor: matrix axes lead, batch trails
            let mut col_dev = $device;
            col_dev.set_default_order(ColMajor);
            let eb_col: Tensor<f64, _, Ix3> = rt::zeros(([2usize, 2, 0], &col_dev)).into_dim::<Ix3>();
            for full in [true, false] {
                let r = rt::linalg::svd((&eb_col, full));
                let mode = if full { "full" } else { "thin" };
                let line =
                    format!("empty col batch {mode}: u {:?}, s {:?}, vt {:?}", r.u.shape(), r.s.shape(), r.vt.shape());
                println!("{line}");
                assert_eq!(line, format!("empty col batch {mode}: u [2, 2, 0], s [2, 0], vt [2, 2, 0]"));
            }
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svd_zero_size_orders_faer() {
        check_zero_size!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svd_zero_size_orders_openblas() {
        check_zero_size!(DeviceOpenBLAS::default(), "openblas");
    }

    /// Singular values: descending order, exact integer spectra, repeated
    /// singular values, and rank-deficient inputs (never an error).
    macro_rules! check_singular_values {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            // `[[6, 4], [8, -3]]` has orthogonal columns of norms 10 and 5
            let a: Tensor<f64, _, Ix2> =
                rt::asarray((vec![6.0_f64, 4.0, 8.0, -3.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let r = rt::linalg::svd(&a);
            let line = format!("integer s = {}", r.s);
            println!("{line}");
            assert_eq!(line, "integer s = [ 10 5]");
            assert_recon_2d!(&a, &r.u, &r.s, &r.vt, "integer");
            assert_orthonormal_2d!(&device, &r.u, &r.vt, "integer");
            let s_vals = r.s.to_vec();
            let descending = s_vals.windows(2).all(|w| w[0] >= w[1]);
            let line = format!("descending: {descending}");
            println!("{line}");
            assert_eq!(line, "descending: true");
            // `svdvals` returns the same spectrum
            assert_allclose!(&rt::linalg::svdvals(&a), &r.s, 0.0);

            // repeated singular values: `[[3, 4], [4, -3]]` is 5 times an
            // orthogonal matrix; the factors are not unique
            let rep: Tensor<f64, _, Ix2> =
                rt::asarray((vec![3.0_f64, 4.0, 4.0, -3.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let r_rep = rt::linalg::svd(&rep);
            let line = format!("repeated s = {}", r_rep.s);
            println!("{line}");
            assert_eq!(line, "repeated s = [ 5 5]");
            assert_recon_2d!(&rep, &r_rep.u, &r_rep.s, &r_rep.vt, "repeated");
            assert_orthonormal_2d!(&device, &r_rep.u, &r_rep.vt, "repeated");
            assert_allclose!(&rt::linalg::svdvals(&rep), &r_rep.s, 0.0);

            // rank-deficient 2x2: `[[1, 2], [2, 4]]` has one nonzero singular value
            let rank1: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 2.0, 2.0, 4.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let r = rt::linalg::svd_f(&rank1).expect("rank-deficient input is not an error");
            let s_vals = r.s.to_vec();
            assert!((s_vals[0] - 5.0).abs() < 1e-12, "rank-1 leading s: {}", s_vals[0]);
            let trailing_zero = s_vals[1].abs() < 1e-12;
            let line = format!("rank-1 trailing singular value < 1e-12: {trailing_zero}");
            println!("{line}");
            assert_eq!(line, "rank-1 trailing singular value < 1e-12: true");
            assert_recon_2d!(&rank1, &r.u, &r.s, &r.vt, "rank-1");
            assert_orthonormal_2d!(&device, &r.u, &r.vt, "rank-1");

            // rank-deficient 3x3: `1..=9` has rank 2
            let rank2: Tensor<f64, _, Ix2> =
                rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [3usize, 3].c(), &device))
                    .into_dim::<Ix2>();
            let r = rt::linalg::svd_f(&rank2).expect("rank-deficient input is not an error");
            let s_vals = r.s.to_vec();
            let decreasing = s_vals.windows(2).all(|w| w[0] >= w[1]);
            let trailing_zero = s_vals[2].abs() < 1e-12;
            let line = format!("1..=9 decreasing: {decreasing}; last < 1e-12: {trailing_zero}");
            println!("{line}");
            assert_eq!(line, "1..=9 decreasing: true; last < 1e-12: true");
            assert!((s_vals[0] - 16.84810335261421).abs() < 1e-12);
            assert_recon_2d!(&rank2, &r.u, &r.s, &r.vt, "1..=9");
            assert_orthonormal_2d!(&device, &r.u, &r.vt, "1..=9");
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svd_singular_values_faer() {
        check_singular_values!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svd_singular_values_openblas() {
        check_singular_values!(DeviceOpenBLAS::default(), "openblas");
    }

    /// `s` holds the real counterpart of the input dtype (`f64` for `f64` and
    /// `Complex<f64>`, `f32` for `f32` and `Complex<f32>`).
    macro_rules! check_dtypes {
        ($device:expr, $tag:expr) => {{
            let device = $device;
            // f32
            let af: Tensor<f32, _, Ix2> =
                rt::asarray((vec![3.0_f32, 0.0, 0.0, 1.0], [2usize, 2].c(), &device)).into_dim::<Ix2>();
            let rf = rt::linalg::svd(&af);
            let _: &Tensor<f32, _, Ix1> = &rf.s;
            let line = format!("f32 s = {}; shape {:?}", rf.s, rf.s.shape());
            println!("{line}");
            assert_eq!(line, "f32 s = [ 3 1]; shape [2]");
            assert_eq!(format!("{}", rt::linalg::svdvals(&af)), "[ 3 1]");
            // c64 -> f64
            let ac64: Tensor<Complex<f64>, _, Ix2> = rt::asarray((
                vec![
                    Complex::new(3.0_f64, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(1.0, 0.0),
                ],
                [2usize, 2].c(),
                &device,
            ))
            .into_dim::<Ix2>();
            let rc64 = rt::linalg::svd(&ac64);
            let _: &Tensor<f64, _, Ix1> = &rc64.s;
            let line = format!("c64 s = {}", rc64.s);
            println!("{line}");
            assert_eq!(line, "c64 s = [ 3 1]");
            assert_eq!(format!("{}", rt::linalg::svdvals(&ac64)), "[ 3 1]");
            // c32 -> f32
            let ac32: Tensor<Complex<f32>, _, Ix2> = rt::asarray((
                vec![
                    Complex::new(3.0_f32, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(1.0, 0.0),
                ],
                [2usize, 2].c(),
                &device,
            ))
            .into_dim::<Ix2>();
            let rc32 = rt::linalg::svd(&ac32);
            let _: &Tensor<f32, _, Ix1> = &rc32.s;
            let line = format!("c32 s = {}", rc32.s);
            println!("{line}");
            assert_eq!(line, "c32 s = [ 3 1]");
            assert_eq!(format!("{}", rt::linalg::svdvals(&ac32)), "[ 3 1]");
            let _ = $tag;
        }};
    }

    #[test]
    fn doc_svd_dtypes_faer() {
        check_dtypes!(DeviceFaer::default(), "faer");
    }

    #[test]
    fn doc_svd_dtypes_openblas() {
        check_dtypes!(DeviceOpenBLAS::default(), "openblas");
    }

    #[test]
    fn doc_svd_docstring_lines_faer() {
        // the composed lines displayed in `src/docs/svd.md`
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let data = vec![3.0_f64, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row_device)).into_dim::<Ix3>();
        let row = rt::linalg::svd(&a_row);
        let l1 = format!("row square full: u {:?}, s {:?}, vt {:?}", row.u.shape(), row.s.shape(), row.vt.shape());
        println!("{l1}");
        assert_eq!(l1, "row square full: u [3, 2, 2], s [3, 2], vt [3, 2, 2]");
        let l2 = format!("row square full s =\n{}", row.s);
        println!("{l2}");
        assert_eq!(l2, "row square full s =\n[[ 3 1]\n [ 2 1]\n [ 1 1]]");

        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);
        let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device)).into_dim::<Ix3>();
        let col = rt::linalg::svd(&a_col);
        let l3 = format!("col square full: u {:?}, s {:?}, vt {:?}", col.u.shape(), col.s.shape(), col.vt.shape());
        println!("{l3}");
        assert_eq!(l3, "col square full: u [2, 2, 3], s [2, 3], vt [2, 2, 3]");
        let l4 = format!("col square full s =\n{}", col.s);
        println!("{l4}");
        assert_eq!(l4, "col square full s =\n[[ 3 2 1]\n [ 1 1 1]]");
    }
}
