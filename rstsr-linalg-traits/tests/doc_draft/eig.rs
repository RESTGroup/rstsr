//! `doc_draft` twins for the [`eig`](rstsr_linalg_traits::traits_def::eig) anchor
//! docstring (`src/docs/eig.md`) and for the `EigResult`, `EigSide` and
//! `Homogeneous` docstrings (`src/traits_def.rs`).
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run. Eigenvector entries are only
//! pinned where the matrix fixes them (diagonal inputs); for general inputs the
//! blocks are checked by their residuals and unit-norm columns, because signs
//! and phases are not part of the contract.

use num::Complex;
use rstsr::prelude::linalg::{EigResult, EigSide, Homogeneous};
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `rt::allclose` within `$tol`.
macro_rules! assert_allclose {
    ($a:expr, $b:expr, $tol:expr) => {{
        let (a, b) = ($a, $b);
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

/// `A V == V diag(w)` within `1e-12` (shape-checked); `A` may be real or complex.
macro_rules! assert_right_residual {
    ($a:expr, $v:expr, $w:expr) => {{
        let (a, v, w) = ($a, $v, $w);
        let a_c = a.astype::<Complex<f64>>().into_owned();
        let lhs = &a_c % v;
        let rhs = v % rt::diag(w);
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice(), "right-residual shape");
        assert!(rt::allclose(&lhs, &rhs, Some(1e-12)), "A V != V diag(w):\n{lhs}\nvs\n{rhs}");
    }};
}

/// `U^H A == diag(w) U^H` within `1e-12` (shape-checked).
macro_rules! assert_left_residual {
    ($a:expr, $u:expr, $w:expr) => {{
        let (a, u, w) = ($a, $u, $w);
        let a_c = a.astype::<Complex<f64>>().into_owned();
        let uh = rt::conj(u.t());
        let lhs = &uh % &a_c;
        let rhs = rt::diag(w) % &uh;
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice(), "left-residual shape");
        assert!(rt::allclose(&lhs, &rhs, Some(1e-12)), "U^H A != diag(w) U^H:\n{lhs}\nvs\n{rhs}");
    }};
}

/// `A V == B V diag(w)` within `1e-12` (shape-checked).
macro_rules! assert_gen_right_residual {
    ($a:expr, $b:expr, $v:expr, $w:expr) => {{
        let (a, b, v, w) = ($a, $b, $v, $w);
        let a_c = a.astype::<Complex<f64>>().into_owned();
        let b_c = b.astype::<Complex<f64>>().into_owned();
        let lhs = &a_c % v;
        let rhs = &b_c % v % rt::diag(w);
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice(), "generalized-right-residual shape");
        assert!(rt::allclose(&lhs, &rhs, Some(1e-12)), "A V != B V diag(w):\n{lhs}\nvs\n{rhs}");
    }};
}

/// `U^H A == diag(w) U^H B` within `1e-12` (shape-checked).
macro_rules! assert_gen_left_residual {
    ($a:expr, $b:expr, $u:expr, $w:expr) => {{
        let (a, b, u, w) = ($a, $b, $u, $w);
        let a_c = a.astype::<Complex<f64>>().into_owned();
        let b_c = b.astype::<Complex<f64>>().into_owned();
        let uh = rt::conj(u.t());
        let lhs = &uh % &a_c;
        let rhs = rt::diag(w) % &uh % &b_c;
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice(), "generalized-left-residual shape");
        assert!(rt::allclose(&lhs, &rhs, Some(1e-12)), "U^H A != diag(w) U^H B:\n{lhs}\nvs\n{rhs}");
    }};
}

/// Every column of a 2-D eigenvector block has unit 2-norm within `1e-12`.
macro_rules! assert_unit_columns {
    ($v:expr) => {{
        let v = $v;
        assert_eq!(v.shape().len(), 2, "eigenvector block must be 2-D");
        let (m, n) = (v.shape()[0], v.shape()[1]);
        assert_eq!(m, n, "eigenvector block must be square");
        let gram = rt::conj(v.t()) % v;
        assert_eq!(gram.shape().as_slice(), &[n, n][..], "gram shape");
        for j in 0..n {
            let diag = gram[[j, j]];
            assert!(
                (diag.re - 1.0).abs() < 1e-12 && diag.im.abs() < 1e-12,
                "column {j} is not unit norm: V^H V[{j}, {j}] = {diag}"
            );
        }
    }};
}

/// Assert an error variant's primary message (source path/line prefix stripped)
/// against the real captured text and print it.
macro_rules! assert_error_body {
    ($err:expr, $variant:ident, $expected:expr) => {{
        let err = $err;
        let msg = match &err.inner {
            RSTSRError::$variant(msg) => msg,
            _ => panic!("expected RSTSRError::{}, got {err}", stringify!($variant)),
        };
        let tag = concat!("Error::", stringify!($variant), " : ");
        let body = msg.split(tag).nth(1).unwrap_or(msg.as_str()).to_owned();
        let line = format!("{body}");
        println!("{line}");
        assert_eq!(line, $expected);
    }};
}

/// Run a closure and return its panic message without printing the default
/// panic report (tests run single-threaded; the hook is restored afterwards).
fn panic_message<F: FnOnce()>(f: F) -> String {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(prev);
    let payload = caught.err().expect("the call must panic");
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "<non-string panic payload>".to_owned()
    }
}

/// `[[2, 1], [0, 3]]`: upper triangular, real eigenvalues `2` and `3`.
const TRI2: [f64; 4] = [2.0, 1.0, 0.0, 3.0];
/// `diag(2, 5)`.
const DIAG2: [f64; 4] = [2.0, 0.0, 0.0, 5.0];
/// `[[0, -1], [1, 0]]`: real input with the imaginary spectrum `±i`.
const ROT2: [f64; 4] = [0.0, -1.0, 1.0, 0.0];
/// `[[1, 2], [3, 4]]`: a general matrix with an irrational real spectrum.
const GEN2: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
/// `diag(1, 2)`: the right-hand side of a generalized problem.
const B2: [f64; 4] = [1.0, 0.0, 0.0, 2.0];
/// Row-major stack `[2, 3, 3]`: `[[2, 1, 0], [0, 3, 1], [0, 0, 4]]` and `diag(5, 6, 7)`.
const STACK_ROW: [f64; 18] = [2.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0];
/// Column-major stack `[3, 3, 2]` holding the same two matrices.
const STACK_COL: [f64; 18] = [2.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0, 4.0, 5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0];

/// Complex spectrum tensor on OpenBLAS with dynamic dims.
type BlasC = Tensor<Complex<f64>, DeviceOpenBLAS, IxD>;
/// `eig` result on OpenBLAS with dynamic dims.
type BlasEig = EigResult<BlasC, Option<BlasC>, Option<BlasC>>;

/// Check the eigenvector blocks of a standard-problem result against `lambda`:
/// presence flags, shapes, residuals and unit-norm columns.
fn check_standard_blocks(
    a: &Tensor<f64, DeviceOpenBLAS, IxD>,
    result: &BlasEig,
    lambda: &BlasC,
    expected_left: bool,
    expected_right: bool,
) {
    assert_eq!(result.left.is_some(), expected_left);
    assert_eq!(result.right.is_some(), expected_right);
    if let Some(vl) = result.left.as_ref() {
        assert_eq!(format!("{:?}", vl.shape()), "[2, 2]");
        assert_left_residual!(a, vl, lambda);
        assert_unit_columns!(vl);
    }
    if let Some(vr) = result.right.as_ref() {
        assert_eq!(format!("{:?}", vr.shape()), "[2, 2]");
        assert_right_residual!(a, vr, lambda);
        assert_unit_columns!(vr);
    }
    if let (Some(vl), Some(vr)) = (result.left.as_ref(), result.right.as_ref()) {
        assert_ne!(vl.storage().as_ptr() as usize, vr.storage().as_ptr() as usize);
    }
}

/// Check a standard-problem result of `a` (`TRI2`, spectrum `[ 2+0i 3+0i]`).
fn check_tri2(a: &Tensor<f64, DeviceOpenBLAS, IxD>, result: &BlasEig, expected_left: bool, expected_right: bool) {
    assert_eq!(format!("{}", result.eigenvalues), "[ 2+0i 3+0i]");
    assert_eq!(format!("{:?}", result.eigenvalues.shape()), "[2]");
    check_standard_blocks(a, result, &result.eigenvalues, expected_left, expected_right);
}

/// Check a generalized-problem result of `(&a, &b)` (`TRI2` against `B2`,
/// spectrum `[ 2+0i 1.5+0i]`): presence flags, shapes, residuals and unit norms.
fn check_gen_pair(
    a: &Tensor<f64, DeviceOpenBLAS, IxD>,
    b: &Tensor<f64, DeviceOpenBLAS, IxD>,
    result: &BlasEig,
    expected_left: bool,
    expected_right: bool,
) {
    assert_eq!(format!("{}", result.eigenvalues), "[ 2+0i 1.5+0i]");
    assert_eq!(format!("{:?}", result.eigenvalues.shape()), "[2]");
    assert_eq!(result.left.is_some(), expected_left);
    assert_eq!(result.right.is_some(), expected_right);
    if let Some(vl) = result.left.as_ref() {
        assert_eq!(format!("{:?}", vl.shape()), "[2, 2]");
        assert_gen_left_residual!(a, b, vl, &result.eigenvalues);
        assert_unit_columns!(vl);
    }
    if let Some(vr) = result.right.as_ref() {
        assert_eq!(format!("{:?}", vr.shape()), "[2, 2]");
        assert_gen_right_residual!(a, b, vr, &result.eigenvalues);
        assert_unit_columns!(vr);
    }
    if let (Some(vl), Some(vr)) = (result.left.as_ref(), result.right.as_ref()) {
        assert_ne!(vl.storage().as_ptr() as usize, vr.storage().as_ptr() as usize);
    }
}

mod doc_eig {
    use super::*;

    #[test]
    fn doc_eig_standard_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // upper triangular `[[2, 1], [0, 3]]`: eigenvalues 2 and 3
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();

        let result = rt::linalg::eig(&a);
        // faer always returns complex eigenvalues and the right block only
        let w: &Tensor<Complex<f64>, DeviceFaer, IxD> = &result.eigenvalues;
        println!("eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");
        println!("eigenvalues shape: {:?}", w.shape());
        assert_eq!(format!("{:?}", w.shape()), "[2]");
        let dtype = format!("eigenvalue dtype: {}", std::any::type_name::<Complex<f64>>());
        println!("{dtype}");
        assert_eq!(dtype, "eigenvalue dtype: num_complex::Complex<f64>");
        let flags = format!("left present: {}, right present: {}", result.left.is_some(), result.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "left present: false, right present: true");
        let v = result.right.as_ref().expect("faer eig returns the right block");
        println!("eigenvectors shape: {:?}", v.shape());
        assert_eq!(format!("{:?}", v.shape()), "[2, 2]");

        // invariants: `A V = V diag(w)`, unit-norm columns, read-only input untouched
        assert_right_residual!(&a, v, w);
        assert_unit_columns!(v);
        assert_allclose!(&a, &a_before, 0.0);

        // `a.view()` is read-only too
        let from_view = rt::linalg::eig(a.view());
        assert_eq!(format!("{}", from_view.eigenvalues), "[ 2+0i 3+0i]");
        assert_allclose!(&a, &a_before, 0.0);

        // an owned input is consumed; the outputs are fresh buffers
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr() as usize;
        let owned_result = rt::linalg::eig(owned);
        assert_ne!(owned_result.eigenvalues.storage().as_ptr() as usize, owned_ptr);
        assert_ne!(owned_result.right.as_ref().unwrap().storage().as_ptr() as usize, owned_ptr);
        assert_right_residual!(&a_before, owned_result.right.as_ref().unwrap(), &owned_result.eigenvalues);
        assert_unit_columns!(owned_result.right.as_ref().unwrap());
        assert_eq!(format!("{}", owned_result.eigenvalues), "[ 2+0i 3+0i]");

        // fallible twin agrees
        let fallible = rt::linalg::eig_f(&a).unwrap();
        assert_eq!(format!("{}", fallible.eigenvalues), "[ 2+0i 3+0i]");
        assert!(fallible.left.is_none());
        assert!(fallible.right.is_some());
    }

    #[test]
    fn doc_eig_diagonal_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // diagonal input: the right block comes out as the canonical basis
        let d = rt::asarray((DIAG2.to_vec(), [2, 2].c(), &device));
        let (w, v): (Tensor<Complex<f64>, DeviceFaer, IxD>, Tensor<Complex<f64>, DeviceFaer, IxD>) =
            rt::linalg::eig(&d).into();
        println!("eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 2+0i 5+0i]");
        println!("eigenvectors:\n{v}");
        assert_eq!(format!("{v}"), "[[ 1+0i 0+0i]\n [ 0+0i 1+0i]]");
        println!("eigenvalues shape: {:?}, eigenvectors shape: {:?}", w.shape(), v.shape());
        assert_eq!(
            format!("eigenvalues shape: {:?}, eigenvectors shape: {:?}", w.shape(), v.shape()),
            "eigenvalues shape: [2], eigenvectors shape: [2, 2]"
        );
        assert_right_residual!(&d, &v, &w);
        assert_unit_columns!(&v);

        // the spectrum is not sorted: a diagonal input keeps its input order
        let d3 = rt::asarray((vec![3.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0], [3, 3].c(), &device));
        let r3 = rt::linalg::eig(&d3);
        println!("unsorted diagonal eigenvalues:\n{}", r3.eigenvalues);
        assert_eq!(format!("{}", r3.eigenvalues), "[ 3+0i 1+0i 2+0i]");
        assert_eq!(format!("{:?}", r3.eigenvalues.shape()), "[3]");
        assert_right_residual!(&d3, r3.right.as_ref().unwrap(), &r3.eigenvalues);
        assert_unit_columns!(r3.right.as_ref().unwrap());
    }

    #[test]
    fn doc_eig_complex_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);

        // a real `f64` matrix can have a complex spectrum: `±i`
        let rot = rt::asarray((ROT2.to_vec(), [2, 2].c(), &device));
        let rr = rt::linalg::eig(&rot);
        println!("real rotation eigenvalues:\n{}", rr.eigenvalues);
        assert_eq!(format!("{}", rr.eigenvalues), "[ 0+1i 0-1i]");
        assert_eq!(format!("{:?}", rr.eigenvalues.shape()), "[2]");
        assert_right_residual!(&rot, rr.right.as_ref().unwrap(), &rr.eigenvalues);
        assert_unit_columns!(rr.right.as_ref().unwrap());

        // complex input: upper triangular `[[1+i, 1], [0, 2-i]]`
        let c = rt::asarray((
            vec![Complex::new(1.0_f64, 1.0), Complex::new(1.0, 0.0), Complex::new(0.0, 0.0), Complex::new(2.0, -1.0)],
            [2, 2].c(),
            &device,
        ));
        let rc = rt::linalg::eig(&c);
        let wc = &rc.eigenvalues;
        println!("complex eigenvalues:\n{wc}");
        assert_eq!(format!("{wc}"), "[ 1+1i 2-1i]");
        let c_ty = format!("complex-input eigenvalue dtype: {}", std::any::type_name::<Complex<f64>>());
        println!("{c_ty}");
        assert_eq!(c_ty, "complex-input eigenvalue dtype: num_complex::Complex<f64>");
        assert_right_residual!(&c, rc.right.as_ref().unwrap(), wc);
        assert_unit_columns!(rc.right.as_ref().unwrap());
    }

    #[test]
    fn doc_eig_complex_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // complex standard problem: upper triangular `[[1+i, 1], [0, 2-i]]`
        let c = rt::asarray((
            vec![Complex::new(1.0_f64, 1.0), Complex::new(1.0, 0.0), Complex::new(0.0, 0.0), Complex::new(2.0, -1.0)],
            [2, 2].c(),
            &device,
        ));
        let c_before = c.to_owned();
        let rc = rt::linalg::eig((&c, EigSide::Both));
        let wc = &rc.eigenvalues;
        println!("complex standard eigenvalues:\n{wc}");
        assert_eq!(format!("{wc}"), "[ 1+1i 2-1i]");
        let flags = format!("complex standard: left={} right={}", rc.left.is_some(), rc.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "complex standard: left=true right=true");
        assert_right_residual!(&c, rc.right.as_ref().unwrap(), wc);
        assert_left_residual!(&c, rc.left.as_ref().unwrap(), wc);
        assert_unit_columns!(rc.right.as_ref().unwrap());
        assert_unit_columns!(rc.left.as_ref().unwrap());
        assert_allclose!(&c, &c_before, 0.0);

        // complex generalized problem: same `A` against `B = diag(1, 2)`
        let b = rt::asarray((
            vec![Complex::new(1.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(2.0, 0.0)],
            [2, 2].c(),
            &device,
        ));
        let rg = rt::linalg::eig((&c, &b, EigSide::Both));
        let wg = &rg.eigenvalues;
        println!("complex generalized eigenvalues:\n{wg}");
        assert_eq!(format!("{wg}"), "[ 1+1i 1-0.5i]");
        let flags = format!("complex generalized: left={} right={}", rg.left.is_some(), rg.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "complex generalized: left=true right=true");
        assert_gen_left_residual!(&c, &b, rg.left.as_ref().unwrap(), wg);
        assert_gen_right_residual!(&c, &b, rg.right.as_ref().unwrap(), wg);
        assert_unit_columns!(rg.left.as_ref().unwrap());
        assert_unit_columns!(rg.right.as_ref().unwrap());
        assert_eq!(format!("{}", wg), format!("{}", rt::linalg::eigvals((&c, &b))));
    }

    #[test]
    fn doc_eig_complex_nan_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // a slice with a non-real alpha: the zero alpha's zero beta becomes `NaN+NaNi`
        let a1 = rt::asarray((
            vec![Complex::new(1.0_f64, 1.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0)],
            [2, 2].c(),
            &device,
        ));
        let b1 = rt::asarray((
            vec![Complex::new(1.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0)],
            [2, 2].c(),
            &device,
        ));
        let r = rt::linalg::eig((&a1, &b1));
        println!("complex singular-B eigenvalues (diag(1+i, 0) / diag(1, 0)):\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ 1+1i NaN+NaNi]");
        let h = rt::linalg::eig((&a1, &b1, Homogeneous));
        println!("homogeneous:\n{}", h.eigenvalues);
        assert_eq!(format!("{}", h.eigenvalues), "[[ 1+1i 0+0i]\n [ 1+0i 0+0i]]");
        assert_eq!(format!("{}", h.eigenvalues), format!("{}", rt::linalg::eigvals((&a1, &b1, Homogeneous))));

        // all-zero `B` with a mixed (real-zero and non-real) alpha row
        let a2 = rt::asarray((
            vec![Complex::new(0.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(1.0, 1.0)],
            [2, 2].c(),
            &device,
        ));
        let b0 = rt::asarray((vec![Complex::new(0.0_f64, 0.0); 4], [2, 2].c(), &device));
        let r = rt::linalg::eig((&a2, &b0));
        println!("zero-B eigenvalues (diag(0, 1+i) / 0):\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ NaN+NaNi inf+0i]");
        let h = rt::linalg::eig((&a2, &b0, Homogeneous));
        println!("homogeneous:\n{}", h.eigenvalues);
        assert_eq!(format!("{}", h.eigenvalues), "[[ 0+0i 1+1i]\n [ 0+0i 0+0i]]");

        // non-real alpha over a zero beta: `inf+0i` (not `inf+inf i`)
        let b3 = rt::asarray((
            vec![Complex::new(1.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0)],
            [2, 2].c(),
            &device,
        ));
        let r = rt::linalg::eig((&a2, &b3));
        println!("complex singular-B eigenvalues (diag(0, 1+i) / diag(1, 0)):\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ 0+0i inf+0i]");
        let h = rt::linalg::eig((&a2, &b3, Homogeneous));
        println!("homogeneous:\n{}", h.eigenvalues);
        assert_eq!(format!("{}", h.eigenvalues), "[[ 0+0i 1+1i]\n [ 1+0i 0+0i]]");
    }

    #[test]
    fn doc_eig_f32_both() {
        // `f32` works on both devices; the eigenvalues are `Complex<f32>`
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);
        let df = rt::asarray((vec![2.0_f32, 0.0, 0.0, 5.0], [2, 2].c(), &faer));
        let db = rt::asarray((vec![2.0_f32, 0.0, 0.0, 5.0], [2, 2].c(), &blas));

        let rf = rt::linalg::eig(&df);
        let rb = rt::linalg::eig(&db);
        let wf: &Tensor<Complex<f32>, DeviceFaer, IxD> = &rf.eigenvalues;
        let wb: &Tensor<Complex<f32>, DeviceOpenBLAS, IxD> = &rb.eigenvalues;
        println!("faer f32 eigenvalues:\n{wf}");
        assert_eq!(format!("{wf}"), "[ 2+0i 5+0i]");
        println!("openblas f32 eigenvalues:\n{wb}");
        assert_eq!(format!("{wb}"), "[ 2+0i 5+0i]");
        let ty = format!("f32 eigenvalue dtype: {}", std::any::type_name::<Complex<f32>>());
        println!("{ty}");
        assert_eq!(ty, "f32 eigenvalue dtype: num_complex::Complex<f32>");
        assert_eq!(format!("{:?} {:?}", wf.shape(), wb.shape()), "[2] [2]");

        // f32 residual: cast the input to the matching complex dtype, tolerance 1e-5
        let df_c = df.astype::<Complex<f32>>().into_owned();
        let lhs = &df_c % rf.right.as_ref().unwrap();
        let rhs = rf.right.as_ref().unwrap() % rt::diag(&rf.eigenvalues);
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice());
        assert!(rt::allclose(&lhs, &rhs, Some(1e-5)), "faer f32 residual:\n{lhs}\nvs\n{rhs}");
        let db_c = db.astype::<Complex<f32>>().into_owned();
        let lhs = &db_c % rb.right.as_ref().unwrap();
        let rhs = rb.right.as_ref().unwrap() % rt::diag(&rb.eigenvalues);
        assert_eq!(lhs.shape().as_slice(), rhs.shape().as_slice());
        assert!(rt::allclose(&lhs, &rhs, Some(1e-5)), "openblas f32 residual:\n{lhs}\nvs\n{rhs}");
    }

    #[test]
    fn doc_eig_stack_orders_faer() {
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);

        // RowMajor: batch axis first -> `[2, 3, 3]`, eigenvalues `[2, 3]`
        let a_row = rt::asarray((STACK_ROW.to_vec(), [2, 3, 3].c(), &row_device));
        let r_row = rt::linalg::eig(&a_row);
        let w_row = &r_row.eigenvalues;
        let v_row = r_row.right.as_ref().unwrap();
        println!("row-major slot 0 matrix:\n{}", a_row.i((0, .., ..)));
        assert_eq!(format!("{}", a_row.i((0, .., ..))), "[[ 2 1 0]\n [ 0 3 1]\n [ 0 0 4]]");
        println!("row-major eigenvalues:\n{w_row}");
        assert_eq!(format!("{w_row}"), "[[ 2+0i 3+0i 4+0i]\n [ 5+0i 6+0i 7+0i]]");
        println!("row-major eigenvalues shape: {:?}", w_row.shape());
        assert_eq!(format!("{:?}", w_row.shape()), "[2, 3]");
        println!("row-major eigenvectors shape: {:?}", v_row.shape());
        assert_eq!(format!("{:?}", v_row.shape()), "[2, 3, 3]");
        println!("row-major slot 0 eigenvalues:\n{}", w_row.i((0, ..)));
        assert_eq!(format!("{}", w_row.i((0, ..))), "[ 2+0i 3+0i 4+0i]");
        println!("row-major slot 1 eigenvalues:\n{}", w_row.i((1, ..)));
        assert_eq!(format!("{}", w_row.i((1, ..))), "[ 5+0i 6+0i 7+0i]");
        for k in 0..2 {
            let a_k = a_row.i((k, .., ..)).to_owned();
            let v_k = v_row.i((k, .., ..)).to_owned();
            let w_k = w_row.i((k, ..)).to_owned();
            assert_right_residual!(&a_k, &v_k, &w_k);
            assert_unit_columns!(&v_k);
        }

        // ColMajor: matrix axes first -> `[3, 3, 2]`, eigenvalues `[3, 2]`
        let a_col = rt::asarray((STACK_COL.to_vec(), [3, 3, 2].f(), &col_device));
        let r_col = rt::linalg::eig(&a_col);
        let w_col = &r_col.eigenvalues;
        let v_col = r_col.right.as_ref().unwrap();
        println!("column-major slot 0 matrix:\n{}", a_col.i((.., .., 0)));
        assert_eq!(format!("{}", a_col.i((.., .., 0))), "[[ 2 1 0]\n [ 0 3 1]\n [ 0 0 4]]");
        println!("column-major eigenvalues:\n{w_col}");
        assert_eq!(format!("{w_col}"), "[[ 2+0i 5+0i]\n [ 3+0i 6+0i]\n [ 4+0i 7+0i]]");
        println!("column-major eigenvalues shape: {:?}", w_col.shape());
        assert_eq!(format!("{:?}", w_col.shape()), "[3, 2]");
        println!("column-major eigenvectors shape: {:?}", v_col.shape());
        assert_eq!(format!("{:?}", v_col.shape()), "[3, 3, 2]");
        println!("column-major batch 0 eigenvalues:\n{}", w_col.i((.., 0)));
        assert_eq!(format!("{}", w_col.i((.., 0))), "[ 2+0i 3+0i 4+0i]");
        println!("column-major batch 1 eigenvalues:\n{}", w_col.i((.., 1)));
        assert_eq!(format!("{}", w_col.i((.., 1))), "[ 5+0i 6+0i 7+0i]");
        for k in 0..2 {
            let a_k = a_col.i((.., .., k)).to_owned();
            let v_k = v_col.i((.., .., k)).to_owned();
            let w_k = w_col.i((.., k)).to_owned();
            assert_right_residual!(&a_k, &v_k, &w_k);
            assert_unit_columns!(&v_k);
        }
    }

    #[test]
    fn doc_eig_side_forms_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();

        // bare form: right eigenvectors only (the default side)
        let bare = rt::linalg::eig(&a);
        let flags = format!("bare: left={} right={}", bare.left.is_some(), bare.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "bare: left=false right=true");
        check_tri2(&a, &bare, false, true);
        let explicit_right = rt::linalg::eig((&a, EigSide::Right));
        assert_eq!(format!("{}", bare.right.as_ref().unwrap()), format!("{}", explicit_right.right.as_ref().unwrap()));

        // enum side forms
        for side in [EigSide::None, EigSide::Left, EigSide::Right, EigSide::Both] {
            let result = rt::linalg::eig((&a, side));
            let flags = format!("{side:?}: left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            let (l, r) = match side {
                EigSide::None => (false, false),
                EigSide::Left => (true, false),
                EigSide::Right => (false, true),
                EigSide::Both => (true, true),
                _ => unreachable!(),
            };
            assert_eq!(flags, format!("{side:?}: left={l} right={r}"));
            check_tri2(&a, &result, l, r);
        }

        // string spellings
        for side in ["none", "left", "right", "both"] {
            let (l, r) = match side {
                "none" => (false, false),
                "left" => (true, false),
                "right" => (false, true),
                "both" => (true, true),
                _ => unreachable!(),
            };
            let result = rt::linalg::eig((&a, side));
            let flags = format!("str '{side}': left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            assert_eq!(flags, format!("str '{side}': left={l} right={r}"));
            check_tri2(&a, &result, l, r);
        }

        // `FlagSide` spellings (`L` requests left, `R` right)
        for (side, l, r) in [(FlagSide::L, true, false), (FlagSide::R, false, true)] {
            let result = rt::linalg::eig((&a, side));
            let flags = format!("flag {side:?}: left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            assert_eq!(flags, format!("flag {side:?}: left={l} right={r}"));
            check_tri2(&a, &result, l, r);
        }

        // the inputs are read-only here and stay intact
        assert_allclose!(&a, &a_before, 0.0);
    }

    #[test]
    fn doc_eig_homogeneous_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();
        let plain = rt::linalg::eig(&a);

        // `(a, Homogeneous)` keeps the default `Right` side and stacks
        // `(alpha, beta)` on the new second-to-last axis
        let r = rt::linalg::eig((&a, Homogeneous));
        let flags = format!("(a, Homogeneous): left={} right={}", r.left.is_some(), r.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "(a, Homogeneous): left=false right=true");
        println!("homogeneous spectrum:\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
        println!("homogeneous spectrum shape: {:?}", r.eigenvalues.shape());
        assert_eq!(format!("{:?}", r.eigenvalues.shape()), "[2, 2]");
        let alpha = r.eigenvalues.i((0, ..)).to_owned();
        let beta = r.eigenvalues.i((1, ..)).to_owned();
        println!("alpha row:\n{alpha}");
        assert_eq!(format!("{alpha}"), "[ 2+0i 3+0i]");
        println!("beta row:\n{beta}");
        assert_eq!(format!("{beta}"), "[ 1+0i 1+0i]");
        let lambda = &alpha / &beta;
        println!("lambda = alpha / beta:\n{lambda}");
        assert_eq!(format!("{lambda}"), "[ 2+0i 3+0i]");
        // for the standard problem beta is identically one and alpha is the spectrum
        assert_allclose!(&alpha, &plain.eigenvalues, 0.0);
        assert_allclose!(&lambda, &plain.eigenvalues, 0.0);
        check_standard_blocks(&a, &r, &lambda, false, true);

        // enum sides in the homogeneous form
        for side in [EigSide::None, EigSide::Left, EigSide::Right, EigSide::Both] {
            let (l, r_exp) = match side {
                EigSide::None => (false, false),
                EigSide::Left => (true, false),
                EigSide::Right => (false, true),
                EigSide::Both => (true, true),
                _ => unreachable!(),
            };
            let result = rt::linalg::eig((&a, side, Homogeneous));
            let flags =
                format!("homogeneous {side:?}: left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            assert_eq!(flags, format!("homogeneous {side:?}: left={l} right={r_exp}"));
            assert_eq!(format!("{}", result.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
            assert_eq!(format!("{:?}", result.eigenvalues.shape()), "[2, 2]");
            let lambda = result.eigenvalues.i((0, ..)).to_owned() / result.eigenvalues.i((1, ..)).to_owned();
            check_standard_blocks(&a, &result, &lambda, l, r_exp);
        }

        // string and flag spellings in the homogeneous form
        for side in ["none", "left", "right", "both"] {
            let (l, r_exp) = match side {
                "none" => (false, false),
                "left" => (true, false),
                "right" => (false, true),
                "both" => (true, true),
                _ => unreachable!(),
            };
            let result = rt::linalg::eig((&a, side, Homogeneous));
            let flags =
                format!("homogeneous str '{side}': left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            assert_eq!(flags, format!("homogeneous str '{side}': left={l} right={r_exp}"));
            assert_eq!(format!("{}", result.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
            assert_eq!(format!("{:?}", result.eigenvalues.shape()), "[2, 2]");
            let lambda = result.eigenvalues.i((0, ..)).to_owned() / result.eigenvalues.i((1, ..)).to_owned();
            check_standard_blocks(&a, &result, &lambda, l, r_exp);
        }
        for (side, l, r_exp) in [(FlagSide::L, true, false), (FlagSide::R, false, true)] {
            let result = rt::linalg::eig((&a, side, Homogeneous));
            let flags =
                format!("homogeneous flag {side:?}: left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            assert_eq!(flags, format!("homogeneous flag {side:?}: left={l} right={r_exp}"));
            assert_eq!(format!("{}", result.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
            assert_eq!(format!("{:?}", result.eigenvalues.shape()), "[2, 2]");
            let lambda = result.eigenvalues.i((0, ..)).to_owned() / result.eigenvalues.i((1, ..)).to_owned();
            check_standard_blocks(&a, &result, &lambda, l, r_exp);
        }
        assert_allclose!(&a, &a_before, 0.0);
    }

    #[test]
    fn doc_eig_homogeneous_stacks_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);

        // RowMajor standard stack `[2, 3, 3]`: the homogeneous spectrum is
        // `[2, 2, 3]` (batch, pair, N) and the right block keeps `[2, 3, 3]`
        let a_row = rt::asarray((STACK_ROW.to_vec(), [2, 3, 3].c(), &row_device));
        let r_row = rt::linalg::eig((&a_row, Homogeneous));
        println!("row-major homogeneous spectrum:\n{}", r_row.eigenvalues);
        assert_eq!(
            format!("{}", r_row.eigenvalues),
            "[[[ 2+0i 3+0i 4+0i]\n  [ 1+0i 1+0i 1+0i]]\n\n [[ 5+0i 6+0i 7+0i]\n  [ 1+0i 1+0i 1+0i]]]"
        );
        let shapes = format!(
            "row-major homogeneous: eigenvalues {:?}, right {:?}",
            r_row.eigenvalues.shape(),
            r_row.right.as_ref().unwrap().shape()
        );
        println!("{shapes}");
        assert_eq!(shapes, "row-major homogeneous: eigenvalues [2, 2, 3], right [2, 3, 3]");
        for k in 0..2 {
            let alpha = r_row.eigenvalues.i((k, 0, ..)).to_owned();
            let beta = r_row.eigenvalues.i((k, 1, ..)).to_owned();
            let lambda = &alpha / &beta;
            let a_k = a_row.i((k, .., ..)).to_owned();
            let v_k = r_row.right.as_ref().unwrap().i((k, .., ..)).to_owned();
            assert_right_residual!(&a_k, &v_k, &lambda);
            assert_unit_columns!(&v_k);
            assert_eq!(format!("{beta}"), "[ 1+0i 1+0i 1+0i]");
        }

        // ColMajor standard stack `[3, 3, 2]`: the pair axes move to the front,
        // so the homogeneous spectrum is `[2, 3, 2]` (pair, N, batch)
        let a_col = rt::asarray((STACK_COL.to_vec(), [3, 3, 2].f(), &col_device));
        let r_col = rt::linalg::eig((&a_col, Homogeneous));
        println!("column-major homogeneous spectrum:\n{}", r_col.eigenvalues);
        assert_eq!(
            format!("{}", r_col.eigenvalues),
            "[[[ 2+0i 5+0i]\n  [ 3+0i 6+0i]\n  [ 4+0i 7+0i]]\n\n [[ 1+0i 1+0i]\n  [ 1+0i 1+0i]\n  [ 1+0i 1+0i]]]"
        );
        let shapes = format!(
            "column-major homogeneous: eigenvalues {:?}, right {:?}",
            r_col.eigenvalues.shape(),
            r_col.right.as_ref().unwrap().shape()
        );
        println!("{shapes}");
        assert_eq!(shapes, "column-major homogeneous: eigenvalues [2, 3, 2], right [3, 3, 2]");
        for k in 0..2 {
            let alpha = r_col.eigenvalues.i((0, .., k)).to_owned();
            let beta = r_col.eigenvalues.i((1, .., k)).to_owned();
            let lambda = &alpha / &beta;
            let a_k = a_col.i((.., .., k)).to_owned();
            let v_k = r_col.right.as_ref().unwrap().i((.., .., k)).to_owned();
            assert_right_residual!(&a_k, &v_k, &lambda);
            assert_unit_columns!(&v_k);
        }

        // generalized RowMajor stack `a = [2, 2, 2]` with a single `b`:
        // homogeneous spectrum `[2, 2, 2]` (batch, pair, N)
        let a_stack = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 6.0], [2, 2, 2].c(), &row_device));
        let b = rt::asarray((B2.to_vec(), [2, 2].c(), &row_device));
        let r_gen = rt::linalg::eig((&a_stack, &b, Homogeneous));
        println!("generalized row-major homogeneous spectrum:\n{}", r_gen.eigenvalues);
        assert_eq!(
            format!("{}", r_gen.eigenvalues),
            "[[[ 2+0i 3+0i]\n  [ 1+0i 2+0i]]\n\n [[ 4+0i 6+0i]\n  [ 1+0i 2+0i]]]"
        );
        let shapes = format!(
            "generalized row-major homogeneous: eigenvalues {:?}, right {:?}",
            r_gen.eigenvalues.shape(),
            r_gen.right.as_ref().unwrap().shape()
        );
        println!("{shapes}");
        assert_eq!(shapes, "generalized row-major homogeneous: eigenvalues [2, 2, 2], right [2, 2, 2]");
        for k in 0..2 {
            let alpha = r_gen.eigenvalues.i((k, 0, ..)).to_owned();
            let beta = r_gen.eigenvalues.i((k, 1, ..)).to_owned();
            let lambda = &alpha / &beta;
            let a_k = a_stack.i((k, .., ..)).to_owned();
            let v_k = r_gen.right.as_ref().unwrap().i((k, .., ..)).to_owned();
            assert_gen_right_residual!(&a_k, &b, &v_k, &lambda);
            assert_unit_columns!(&v_k);
        }
    }

    #[test]
    fn doc_eig_generalized_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();
        let b_before = b.to_owned();

        // `A v = lambda B v` with `A = [[2, 1], [0, 3]]`, `B = diag(1, 2)`:
        // lambda = 2 and 3 / 2 = 1.5
        let r = rt::linalg::eig((&a, &b));
        println!("generalized eigenvalues:\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ 2+0i 1.5+0i]");
        let flags = format!("(a, b): left={} right={}", r.left.is_some(), r.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "(a, b): left=false right=true");
        check_gen_pair(&a, &b, &r, false, true);
        assert_allclose!(&a, &a_before, 0.0);
        assert_allclose!(&b, &b_before, 0.0);

        // diagonal pair gives exact rational eigenvalues and canonical right vectors
        let ad = rt::asarray((vec![2.0_f64, 0.0, 0.0, 6.0], [2, 2].c(), &device));
        let bd = rt::asarray((vec![4.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let rd = rt::linalg::eig((&ad, &bd));
        println!("diagonal generalized eigenvalues:\n{}", rd.eigenvalues);
        assert_eq!(format!("{}", rd.eigenvalues), "[ 0.5+0i 3+0i]");
        println!("diagonal generalized right eigenvectors:\n{}", rd.right.as_ref().unwrap());
        assert_eq!(format!("{}", rd.right.as_ref().unwrap()), "[[ 1+0i 0+0i]\n [ 0+0i 1+0i]]");
        assert_gen_right_residual!(&ad, &bd, rd.right.as_ref().unwrap(), &rd.eigenvalues);
        assert_unit_columns!(rd.right.as_ref().unwrap());

        // both sides at once
        let rb = rt::linalg::eig((&a, &b, EigSide::Both));
        let flags = format!("(a, b, Both): left={} right={}", rb.left.is_some(), rb.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "(a, b, Both): left=true right=true");
        check_gen_pair(&a, &b, &rb, true, true);
        let shapes = format!(
            "left shape: {:?}, right shape: {:?}",
            rb.left.as_ref().unwrap().shape(),
            rb.right.as_ref().unwrap().shape()
        );
        println!("{shapes}");
        assert_eq!(shapes, "left shape: [2, 2], right shape: [2, 2]");

        // enum sides
        for side in [EigSide::None, EigSide::Left, EigSide::Right, EigSide::Both] {
            let (l, r_exp) = match side {
                EigSide::None => (false, false),
                EigSide::Left => (true, false),
                EigSide::Right => (false, true),
                EigSide::Both => (true, true),
                _ => unreachable!(),
            };
            let result = rt::linalg::eig((&a, &b, side));
            let flags =
                format!("generalized {side:?}: left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            assert_eq!(flags, format!("generalized {side:?}: left={l} right={r_exp}"));
            check_gen_pair(&a, &b, &result, l, r_exp);
        }

        // string spellings
        for side in ["none", "left", "right", "both"] {
            let (l, r_exp) = match side {
                "none" => (false, false),
                "left" => (true, false),
                "right" => (false, true),
                "both" => (true, true),
                _ => unreachable!(),
            };
            let result = rt::linalg::eig((&a, &b, side));
            let flags =
                format!("generalized str '{side}': left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            assert_eq!(flags, format!("generalized str '{side}': left={l} right={r_exp}"));
            check_gen_pair(&a, &b, &result, l, r_exp);
        }

        // flag spellings
        for (side, l, r_exp) in [(FlagSide::L, true, false), (FlagSide::R, false, true)] {
            let result = rt::linalg::eig((&a, &b, side));
            let flags =
                format!("generalized flag {side:?}: left={} right={}", result.left.is_some(), result.right.is_some());
            println!("{flags}");
            assert_eq!(flags, format!("generalized flag {side:?}: left={l} right={r_exp}"));
            check_gen_pair(&a, &b, &result, l, r_exp);
        }

        // broadcast: an `a` stack `[2, 2, 2]` against a single `b`
        let a_stack = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 6.0], [2, 2, 2].c(), &device));
        let rs = rt::linalg::eig((&a_stack, &b));
        println!("generalized stack eigenvalues (a stack, b single):\n{}", rs.eigenvalues);
        assert_eq!(format!("{}", rs.eigenvalues), "[[ 2+0i 1.5+0i]\n [ 4+0i 3+0i]]");
        let shapes = format!(
            "generalized stack: eigenvalues {:?}, right {:?}",
            rs.eigenvalues.shape(),
            rs.right.as_ref().unwrap().shape()
        );
        println!("{shapes}");
        assert_eq!(shapes, "generalized stack: eigenvalues [2, 2], right [2, 2, 2]");
        for k in 0..2 {
            let a_k = a_stack.i((k, .., ..)).to_owned();
            let v_k = rs.right.as_ref().unwrap().i((k, .., ..)).to_owned();
            let w_k = rs.eigenvalues.i((k, ..)).to_owned();
            assert_gen_right_residual!(&a_k, &b, &v_k, &w_k);
            assert_unit_columns!(&v_k);
        }

        // broadcast: a single `a` against a `b` stack `[2, 2, 2]`
        let b_stack = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 4.0], [2, 2, 2].c(), &device));
        let rb = rt::linalg::eig((&a, &b_stack));
        println!("generalized stack eigenvalues (a single, b stack):\n{}", rb.eigenvalues);
        assert_eq!(format!("{}", rb.eigenvalues), "[[ 2+0i 1.5+0i]\n [ 1+0i 0.75+0i]]");
        let shapes = format!(
            "generalized stack: eigenvalues {:?}, right {:?}",
            rb.eigenvalues.shape(),
            rb.right.as_ref().unwrap().shape()
        );
        println!("{shapes}");
        assert_eq!(shapes, "generalized stack: eigenvalues [2, 2], right [2, 2, 2]");
        for k in 0..2 {
            let b_k = b_stack.i((k, .., ..)).to_owned();
            let v_k = rb.right.as_ref().unwrap().i((k, .., ..)).to_owned();
            let w_k = rb.eigenvalues.i((k, ..)).to_owned();
            assert_gen_right_residual!(&a, &b_k, &v_k, &w_k);
            assert_unit_columns!(&v_k);
        }

        // ColMajor generalized stack: matrix axes first -> `[2, 2, 2]` with batch last
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let a_stack_col = rt::asarray((vec![2.0_f64, 0.0, 1.0, 3.0, 4.0, 0.0, 1.0, 6.0], [2, 2, 2].f(), &col_device));
        let b_col = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &col_device));
        let rcol = rt::linalg::eig((&a_stack_col, &b_col));
        println!("generalized column-major stack eigenvalues:\n{}", rcol.eigenvalues);
        assert_eq!(format!("{}", rcol.eigenvalues), "[[ 2+0i 4+0i]\n [ 1.5+0i 3+0i]]");
        let shapes = format!(
            "generalized column-major stack: eigenvalues {:?}, right {:?}",
            rcol.eigenvalues.shape(),
            rcol.right.as_ref().unwrap().shape()
        );
        println!("{shapes}");
        assert_eq!(shapes, "generalized column-major stack: eigenvalues [2, 2], right [2, 2, 2]");
        for k in 0..2 {
            let a_k = a_stack_col.i((.., .., k)).to_owned();
            let v_k = rcol.right.as_ref().unwrap().i((.., .., k)).to_owned();
            let w_k = rcol.eigenvalues.i((.., k)).to_owned();
            assert_gen_right_residual!(&a_k, &b_col, &v_k, &w_k);
            assert_unit_columns!(&v_k);
        }

        // fallible twin agrees
        let fallible = rt::linalg::eig_f((&a, &b)).unwrap();
        assert_eq!(format!("{}", fallible.eigenvalues), "[ 2+0i 1.5+0i]");
    }

    #[test]
    fn doc_eig_generalized_homogeneous_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let ad = rt::asarray((vec![2.0_f64, 0.0, 0.0, 6.0], [2, 2].c(), &device));
        let bd = rt::asarray((vec![4.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));

        // diagonal pair: alpha = (2, 6), beta = (4, 2), lambda = alpha / beta = (0.5, 3)
        let rd = rt::linalg::eig((&ad, &bd, Homogeneous));
        println!("generalized homogeneous spectrum (diagonal pair):\n{}", rd.eigenvalues);
        assert_eq!(format!("{}", rd.eigenvalues), "[[ 2+0i 6+0i]\n [ 4+0i 2+0i]]");
        assert_eq!(format!("{:?}", rd.eigenvalues.shape()), "[2, 2]");
        let alpha = rd.eigenvalues.i((0, ..)).to_owned();
        let beta = rd.eigenvalues.i((1, ..)).to_owned();
        let lambda = &alpha / &beta;
        println!("alpha:\n{alpha}");
        assert_eq!(format!("{alpha}"), "[ 2+0i 6+0i]");
        println!("beta:\n{beta}");
        assert_eq!(format!("{beta}"), "[ 4+0i 2+0i]");
        println!("lambda = alpha / beta:\n{lambda}");
        assert_eq!(format!("{lambda}"), "[ 0.5+0i 3+0i]");
        let plain = rt::linalg::eig((&ad, &bd));
        assert_allclose!(&lambda, &plain.eigenvalues, 0.0);
        assert_gen_right_residual!(&ad, &bd, plain.right.as_ref().unwrap(), &lambda);
        assert_unit_columns!(plain.right.as_ref().unwrap());

        // non-diagonal pair: alpha = (2, 3), beta = (1, 2), lambda = (2, 1.5)
        let rh = rt::linalg::eig((&a, &b, Homogeneous));
        println!("generalized homogeneous spectrum:\n{}", rh.eigenvalues);
        assert_eq!(format!("{}", rh.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]");
        let alpha = rh.eigenvalues.i((0, ..)).to_owned();
        let beta = rh.eigenvalues.i((1, ..)).to_owned();
        let lambda = &alpha / &beta;
        println!("alpha:\n{alpha}");
        assert_eq!(format!("{alpha}"), "[ 2+0i 3+0i]");
        println!("beta:\n{beta}");
        assert_eq!(format!("{beta}"), "[ 1+0i 2+0i]");
        println!("lambda = alpha / beta:\n{lambda}");
        assert_eq!(format!("{lambda}"), "[ 2+0i 1.5+0i]");
        let plain = rt::linalg::eig((&a, &b));
        assert_allclose!(&lambda, &plain.eigenvalues, 0.0);
        assert_gen_right_residual!(&a, &b, plain.right.as_ref().unwrap(), &lambda);
        assert_unit_columns!(plain.right.as_ref().unwrap());

        // homogeneous side spellings: `(a, b, side, Homogeneous)`
        for side in [EigSide::None, EigSide::Left, EigSide::Right, EigSide::Both] {
            let (l, r_exp) = match side {
                EigSide::None => (false, false),
                EigSide::Left => (true, false),
                EigSide::Right => (false, true),
                EigSide::Both => (true, true),
                _ => unreachable!(),
            };
            let result = rt::linalg::eig((&a, &b, side, Homogeneous));
            let flags = format!(
                "generalized homogeneous {side:?}: left={} right={}",
                result.left.is_some(),
                result.right.is_some()
            );
            println!("{flags}");
            assert_eq!(flags, format!("generalized homogeneous {side:?}: left={l} right={r_exp}"));
            assert_eq!(format!("{}", result.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]");
            assert_eq!(format!("{:?}", result.eigenvalues.shape()), "[2, 2]");
            let lambda = result.eigenvalues.i((0, ..)).to_owned() / result.eigenvalues.i((1, ..)).to_owned();
            if let Some(vl) = result.left.as_ref() {
                assert_eq!(format!("{:?}", vl.shape()), "[2, 2]");
                assert_gen_left_residual!(&a, &b, vl, &lambda);
                assert_unit_columns!(vl);
            }
            if let Some(vr) = result.right.as_ref() {
                assert_eq!(format!("{:?}", vr.shape()), "[2, 2]");
                assert_gen_right_residual!(&a, &b, vr, &lambda);
                assert_unit_columns!(vr);
            }
        }
        for side in ["none", "left", "right", "both"] {
            let (l, r_exp) = match side {
                "none" => (false, false),
                "left" => (true, false),
                "right" => (false, true),
                "both" => (true, true),
                _ => unreachable!(),
            };
            let result = rt::linalg::eig((&a, &b, side, Homogeneous));
            let flags = format!(
                "generalized homogeneous str '{side}': left={} right={}",
                result.left.is_some(),
                result.right.is_some()
            );
            println!("{flags}");
            assert_eq!(flags, format!("generalized homogeneous str '{side}': left={l} right={r_exp}"));
            assert_eq!(format!("{}", result.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]");
        }
        for (side, l, r_exp) in [(FlagSide::L, true, false), (FlagSide::R, false, true)] {
            let result = rt::linalg::eig((&a, &b, side, Homogeneous));
            let flags = format!(
                "generalized homogeneous flag {side:?}: left={} right={}",
                result.left.is_some(),
                result.right.is_some()
            );
            println!("{flags}");
            assert_eq!(flags, format!("generalized homogeneous flag {side:?}: left={l} right={r_exp}"));
            assert_eq!(format!("{}", result.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]");
        }
        // `(a, b, Homogeneous)` keeps the default `Right` side
        let bare = rt::linalg::eig((&a, &b, Homogeneous));
        let flags = format!("(a, b, Homogeneous): left={} right={}", bare.left.is_some(), bare.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "(a, b, Homogeneous): left=false right=true");

        // a singular `B` gives a zero `beta` in the homogeneous form and `inf`
        // in the divided spectrum
        let bsing = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let rsing = rt::linalg::eig((&ad, &bsing));
        println!("singular-B eigenvalues:\n{}", rsing.eigenvalues);
        assert_eq!(format!("{}", rsing.eigenvalues), "[ 2+0i inf+0i]");
        let wsing = rt::linalg::eig((&ad, &bsing, Homogeneous));
        println!("singular-B homogeneous spectrum:\n{}", wsing.eigenvalues);
        assert_eq!(format!("{}", wsing.eigenvalues), "[[ 2+0i 6+0i]\n [ 1+0i 0+0i]]");
        assert_eq!(format!("{}", wsing.eigenvalues.i((1, ..))), "[ 1+0i 0+0i]");

        // alpha = beta = 0 gives `NaN` in the divided spectrum
        let azero = rt::asarray((vec![0.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let rzero = rt::linalg::eig((&azero, &bsing));
        println!("zero-A singular-B eigenvalues:\n{}", rzero.eigenvalues);
        assert_eq!(format!("{}", rzero.eigenvalues), "[ 0+0i NaN+0i]");
        let wzero = rt::linalg::eig((&azero, &bsing, Homogeneous));
        println!("zero-A singular-B homogeneous spectrum:\n{}", wzero.eigenvalues);
        assert_eq!(format!("{}", wzero.eigenvalues), "[[ 0+0i 0+0i]\n [ 1+0i 0+0i]]");
    }

    #[test]
    fn doc_eig_generalized_ownership_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a0 = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let b0 = rt::asarray((B2.to_vec(), [2, 2].c(), &device));

        // every matrix slot accepts `&`, `view()`, owned `Tensor` and `view_mut()`
        let r = rt::linalg::eig((&a0, &b0));
        check_gen_pair(&a0, &b0, &r, false, true);
        let r = rt::linalg::eig((&a0, b0.view()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let r = rt::linalg::eig((&a0, b0.to_owned()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let mut bm = b0.to_owned();
        let r = rt::linalg::eig((&a0, bm.view_mut()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let r = rt::linalg::eig((a0.view(), &b0));
        check_gen_pair(&a0, &b0, &r, false, true);
        let r = rt::linalg::eig((a0.view(), b0.view()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let r = rt::linalg::eig((a0.view(), b0.to_owned()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let mut bm = b0.to_owned();
        let r = rt::linalg::eig((a0.view(), bm.view_mut()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let r = rt::linalg::eig((a0.to_owned(), &b0));
        check_gen_pair(&a0, &b0, &r, false, true);
        let r = rt::linalg::eig((a0.to_owned(), b0.view()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let r = rt::linalg::eig((a0.to_owned(), b0.to_owned()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let mut bm = b0.to_owned();
        let r = rt::linalg::eig((a0.to_owned(), bm.view_mut()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let mut am = a0.to_owned();
        let r = rt::linalg::eig((am.view_mut(), &b0));
        check_gen_pair(&a0, &b0, &r, false, true);
        let mut am = a0.to_owned();
        let r = rt::linalg::eig((am.view_mut(), b0.view()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let mut am = a0.to_owned();
        let r = rt::linalg::eig((am.view_mut(), b0.to_owned()));
        check_gen_pair(&a0, &b0, &r, false, true);
        let mut am = a0.to_owned();
        let mut bm = b0.to_owned();
        let r = rt::linalg::eig((am.view_mut(), bm.view_mut()));
        check_gen_pair(&a0, &b0, &r, false, true);

        // in-order mutable inputs are consumed as scratch; the result is fresh
        let ag = rt::asarray((GEN2.to_vec(), [2, 2].c(), &device));
        let bg = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        let mut am = ag.to_owned();
        let mut bm = bg.to_owned();
        let (am_ptr, bm_ptr) = (am.storage().as_ptr() as usize, bm.storage().as_ptr() as usize);
        let r = rt::linalg::eig((am.view_mut(), bm.view_mut()));
        println!("generalized mutable eigenvalues:\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ -0.2122144504490262+0i 4.712214450449024+0i]");
        assert_eq!(format!("{:?}", r.eigenvalues.shape()), "[2]");
        assert_gen_right_residual!(&ag, &bg, r.right.as_ref().unwrap(), &r.eigenvalues);
        assert_unit_columns!(r.right.as_ref().unwrap());
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, am_ptr);
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, bm_ptr);
        assert_ne!(r.right.as_ref().unwrap().storage().as_ptr() as usize, am_ptr);
        let a_changed = format!("{}", &am) != format!("{}", &ag);
        let b_changed = format!("{}", &bm) != format!("{}", &bg);
        let changed = format!("generalized mutable inputs overwritten: a={a_changed} b={b_changed}");
        println!("{changed}");
        assert_eq!(changed, "generalized mutable inputs overwritten: a=true b=true");

        // off-order mutable `b` is decomposed from a work copy and left intact
        let mut bg_off = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0], [2, 2].f(), &device));
        let bg_off_before = bg_off.to_owned();
        let r = rt::linalg::eig((&ag, bg_off.view_mut()));
        assert_eq!(format!("{}", r.eigenvalues), "[ -0.2122144504490262+0i 4.712214450449024+0i]");
        assert_gen_right_residual!(&ag, &bg, r.right.as_ref().unwrap(), &r.eigenvalues);
        println!("off-order mutable b after:\n{bg_off}");
        assert_eq!(format!("{bg_off}"), "[[ 2 0]\n [ 0 1]]");
        assert_allclose!(&bg_off, &bg_off_before, 0.0);

        // owned inputs are consumed; the result buffers are fresh
        let ao = ag.to_owned();
        let bo = bg.to_owned();
        let (ao_ptr, bo_ptr) = (ao.storage().as_ptr() as usize, bo.storage().as_ptr() as usize);
        let r = rt::linalg::eig((ao, bo));
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, ao_ptr);
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, bo_ptr);
        assert_ne!(r.right.as_ref().unwrap().storage().as_ptr() as usize, ao_ptr);
        assert_gen_right_residual!(&ag, &bg, r.right.as_ref().unwrap(), &r.eigenvalues);

        // homogeneous forms accept owned/mutable inputs too
        let rh = rt::linalg::eig((a0.to_owned(), b0.to_owned(), Homogeneous));
        assert_eq!(format!("{}", rh.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]");
        assert_eq!(format!("{:?}", rh.eigenvalues.shape()), "[2, 2]");
        let mut am = a0.to_owned();
        let mut bm = b0.to_owned();
        let rh = rt::linalg::eig((am.view_mut(), bm.view_mut(), Homogeneous));
        assert_eq!(format!("{}", rh.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]");
        assert_eq!(format!("{:?}", rh.eigenvalues.shape()), "[2, 2]");
    }

    #[test]
    fn doc_eig_stack_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);

        // RowMajor: `[2, 3, 3]` stack -> eigenvalues `[2, 3]`
        let a_row = rt::asarray((STACK_ROW.to_vec(), [2, 3, 3].c(), &row_device));
        let a_row_before = a_row.to_owned();
        let r_row = rt::linalg::eig(&a_row);
        let w_row = &r_row.eigenvalues;
        let v_row = r_row.right.as_ref().unwrap();
        println!("row-major eigenvalues:\n{w_row}");
        assert_eq!(format!("{w_row}"), "[[ 2+0i 3+0i 4+0i]\n [ 5+0i 6+0i 7+0i]]");
        let shapes =
            format!("row-major eigenvalues shape: {:?}, eigenvectors shape: {:?}", w_row.shape(), v_row.shape());
        println!("{shapes}");
        assert_eq!(shapes, "row-major eigenvalues shape: [2, 3], eigenvectors shape: [2, 3, 3]");
        for k in 0..2 {
            let a_k = a_row.i((k, .., ..)).to_owned();
            let v_k = v_row.i((k, .., ..)).to_owned();
            let w_k = w_row.i((k, ..)).to_owned();
            assert_right_residual!(&a_k, &v_k, &w_k);
            assert_unit_columns!(&v_k);
        }
        assert_allclose!(&a_row, &a_row_before, 0.0);

        // ColMajor: `[3, 3, 2]` stack -> eigenvalues `[3, 2]`
        let a_col = rt::asarray((STACK_COL.to_vec(), [3, 3, 2].f(), &col_device));
        let a_col_before = a_col.to_owned();
        let r_col = rt::linalg::eig(&a_col);
        let w_col = &r_col.eigenvalues;
        let v_col = r_col.right.as_ref().unwrap();
        println!("column-major eigenvalues:\n{w_col}");
        assert_eq!(format!("{w_col}"), "[[ 2+0i 5+0i]\n [ 3+0i 6+0i]\n [ 4+0i 7+0i]]");
        let shapes =
            format!("column-major eigenvalues shape: {:?}, eigenvectors shape: {:?}", w_col.shape(), v_col.shape());
        println!("{shapes}");
        assert_eq!(shapes, "column-major eigenvalues shape: [3, 2], eigenvectors shape: [3, 3, 2]");
        for k in 0..2 {
            let a_k = a_col.i((.., .., k)).to_owned();
            let v_k = v_col.i((.., .., k)).to_owned();
            let w_k = w_col.i((.., k)).to_owned();
            assert_right_residual!(&a_k, &v_k, &w_k);
            assert_unit_columns!(&v_k);
        }
        assert_allclose!(&a_col, &a_col_before, 0.0);
    }

    #[test]
    fn doc_eig_ownership_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((GEN2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();
        let a_ptr = a.storage().as_ptr() as usize;

        // read-only input: untouched, fresh outputs (`w` and `right` do not alias it)
        let r = rt::linalg::eig(&a);
        println!("read-only eigenvalues:\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_right_residual!(&a_before, r.right.as_ref().unwrap(), &r.eigenvalues);
        assert_unit_columns!(r.right.as_ref().unwrap());
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, a_ptr);
        assert_ne!(r.right.as_ref().unwrap().storage().as_ptr() as usize, a_ptr);
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, r.right.as_ref().unwrap().storage().as_ptr() as usize);
        println!("read-only input after:\n{a}");
        assert_eq!(format!("{a}"), "[[ 1 2]\n [ 3 4]]");
        assert_allclose!(&a, &a_before, 0.0);

        // immutable view: untouched, fresh output
        let r = rt::linalg::eig(a.view());
        assert_eq!(format!("{}", r.eigenvalues), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, a_ptr);
        assert_allclose!(&a, &a_before, 0.0);

        // transposed (non-contiguous) read-only view: copied, untouched, same spectrum
        let at = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].c(), &device));
        let at_before = at.to_owned();
        let r = rt::linalg::eig(at.t());
        println!("transposed-view eigenvalues:\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_allclose!(&at, &at_before, 0.0);

        // in-order mutable view: used as GEEV scratch and overwritten in place;
        // the post-call contents are unspecified, so only the fact that it changed
        // is recorded here. The result buffers are fresh.
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr() as usize;
        let r = rt::linalg::eig(m.view_mut());
        println!("mutable in-order eigenvalues:\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, m_ptr);
        assert_ne!(r.right.as_ref().unwrap().storage().as_ptr() as usize, m_ptr);
        assert_right_residual!(&a_before, r.right.as_ref().unwrap(), &r.eigenvalues);
        assert_unit_columns!(r.right.as_ref().unwrap());
        let changed = format!("{}", &m) != format!("{}", &a_before);
        let line = format!("mutable in-order input changed: {changed}");
        println!("{line}");
        assert_eq!(line, "mutable in-order input changed: true");

        // off-order mutable view (F-contiguous under a RowMajor device): the input
        // is copied into call order and is not written back, so it stays intact.
        let mut off = rt::asarray((GEN2.to_vec(), [2, 2].f(), &device));
        let off_ptr = off.storage().as_ptr() as usize;
        println!("off-order mutable input before:\n{off}");
        assert_eq!(format!("{off}"), "[[ 1 3]\n [ 2 4]]");
        let r = rt::linalg::eig(off.view_mut());
        println!("off-order mutable eigenvalues:\n{}", r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, off_ptr);
        assert_right_residual!(&off, r.right.as_ref().unwrap(), &r.eigenvalues);
        assert_unit_columns!(r.right.as_ref().unwrap());
        println!("off-order mutable input after:\n{off}");
        assert_eq!(format!("{off}"), "[[ 1 3]\n [ 2 4]]");

        // owned input: consumed (copied); fresh outputs
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr() as usize;
        let r = rt::linalg::eig(owned);
        assert_ne!(r.eigenvalues.storage().as_ptr() as usize, owned_ptr);
        assert_ne!(r.right.as_ref().unwrap().storage().as_ptr() as usize, owned_ptr);
        assert_right_residual!(&a_before, r.right.as_ref().unwrap(), &r.eigenvalues);
        assert_eq!(format!("{}", r.eigenvalues), "[ -0.3722813232690143+0i 5.372281323269014+0i]");

        // side and homogeneous forms accept mutable/owned inputs as well
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr() as usize;
        let r = rt::linalg::eig((m.view_mut(), EigSide::Both));
        let flags = format!("mutable Both: left={} right={}", r.left.is_some(), r.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "mutable Both: left=true right=true");
        assert_left_residual!(&a_before, r.left.as_ref().unwrap(), &r.eigenvalues);
        assert_right_residual!(&a_before, r.right.as_ref().unwrap(), &r.eigenvalues);
        assert_ne!(r.left.as_ref().unwrap().storage().as_ptr() as usize, m_ptr);
        assert_ne!(r.right.as_ref().unwrap().storage().as_ptr() as usize, m_ptr);

        let r = rt::linalg::eig((a.to_owned(), "left"));
        assert!(r.left.is_some() && r.right.is_none());
        assert_left_residual!(&a_before, r.left.as_ref().unwrap(), &r.eigenvalues);

        let r = rt::linalg::eig((a.to_owned(), EigSide::Right, Homogeneous));
        assert!(r.left.is_none() && r.right.is_some());
        assert_eq!(format!("{}", r.eigenvalues), "[[ -0.3722813232690143+0i 5.372281323269014+0i]\n [ 1+0i 1+0i]]");
        let lambda = r.eigenvalues.i((0, ..)).to_owned() / r.eigenvalues.i((1, ..)).to_owned();
        assert_right_residual!(&a_before, r.right.as_ref().unwrap(), &lambda);
    }

    #[test]
    fn doc_eig_static_dims_both() {
        // static-dimension inputs give statically typed outputs
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        let af: Tensor<f64, DeviceFaer, Ix2> = rt::asarray((TRI2.to_vec(), [2, 2].c(), &faer)).into_dim::<Ix2>();
        let rf = rt::linalg::eig(af.view());
        let wf: Tensor<Complex<f64>, DeviceFaer, Ix1> = rf.eigenvalues;
        let vf: Tensor<Complex<f64>, DeviceFaer, Ix2> = rf.right.unwrap();
        println!("faer static eigenvalues:\n{wf}");
        assert_eq!(format!("{wf}"), "[ 2+0i 3+0i]");
        assert_eq!(format!("{:?} {:?}", wf.shape(), vf.shape()), "[2] [2, 2]");
        assert_right_residual!(&af, &vf, &wf);
        assert_unit_columns!(&vf);

        let ab: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::asarray((TRI2.to_vec(), [2, 2].c(), &blas)).into_dim::<Ix2>();
        let bb: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::asarray((B2.to_vec(), [2, 2].c(), &blas)).into_dim::<Ix2>();
        let rb = rt::linalg::eig(ab.view());
        let wb: Tensor<Complex<f64>, DeviceOpenBLAS, Ix1> = rb.eigenvalues;
        let vb: Tensor<Complex<f64>, DeviceOpenBLAS, Ix2> = rb.right.unwrap();
        println!("openblas static eigenvalues:\n{wb}");
        assert_eq!(format!("{wb}"), "[ 2+0i 3+0i]");
        assert_eq!(format!("{:?} {:?}", wb.shape(), vb.shape()), "[2] [2, 2]");
        assert_right_residual!(&ab, &vb, &wb);

        // static-dim generalized forms type the result by `a`
        let rg = rt::linalg::eig((ab.view(), bb.view()));
        let wg: Tensor<Complex<f64>, DeviceOpenBLAS, Ix1> = rg.eigenvalues;
        println!("openblas static generalized eigenvalues:\n{wg}");
        assert_eq!(format!("{wg}"), "[ 2+0i 1.5+0i]");
        assert_eq!(format!("{:?}", wg.shape()), "[2]");
        let rgb = rt::linalg::eig((ab.view(), bb.view(), EigSide::Both));
        let flags = format!("static generalized Both: left={} right={}", rgb.left.is_some(), rgb.right.is_some());
        println!("{flags}");
        assert_eq!(flags, "static generalized Both: left=true right=true");
        assert_gen_left_residual!(&ab, &bb, rgb.left.as_ref().unwrap(), &rgb.eigenvalues);
        assert_gen_right_residual!(&ab, &bb, rgb.right.as_ref().unwrap(), &rgb.eigenvalues);

        // a static stack (`Ix3`) paired with a 2-D `b` (`Ix2`): allowed (ndim_a >= ndim_b)
        let a3: Tensor<f64, DeviceOpenBLAS, Ix3> =
            rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 6.0], [2, 2, 2].c(), &blas)).into_dim::<Ix3>();
        let r3 = rt::linalg::eig((a3.view(), bb.view()));
        let w3: Tensor<Complex<f64>, DeviceOpenBLAS, Ix2> = r3.eigenvalues;
        println!("openblas static stack generalized eigenvalues:\n{w3}");
        assert_eq!(format!("{w3}"), "[[ 2+0i 1.5+0i]\n [ 4+0i 3+0i]]");
        assert_eq!(format!("{:?}", w3.shape()), "[2, 2]");
    }

    #[test]
    fn doc_eig_zero_size_both() {
        // zero-size matrices and empty batches yield empty outputs, not errors
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        let e_f = rt::full_f(([0usize, 0], 0.0_f64, &faer)).unwrap();
        let r = rt::linalg::eig(&e_f);
        let line =
            format!("faer 0x0: eigenvalues {:?}, right {:?}", r.eigenvalues.shape(), r.right.as_ref().unwrap().shape());
        println!("{line}");
        assert_eq!(line, "faer 0x0: eigenvalues [0], right [0, 0]");

        let e_b = rt::full_f(([0usize, 0], 0.0_f64, &blas)).unwrap();
        let r = rt::linalg::eig(&e_b);
        let line = format!(
            "openblas 0x0: eigenvalues {:?}, right {:?}",
            r.eigenvalues.shape(),
            r.right.as_ref().unwrap().shape()
        );
        println!("{line}");
        assert_eq!(line, "openblas 0x0: eigenvalues [0], right [0, 0]");

        // RowMajor empty batch `[0, 2, 2]`
        let eb_f_row = rt::full_f((vec![0usize, 2, 2], 0.0_f64, &faer)).unwrap();
        let r = rt::linalg::eig(&eb_f_row);
        let line = format!(
            "faer empty batch [0, 2, 2]: eigenvalues {:?}, right {:?}",
            r.eigenvalues.shape(),
            r.right.as_ref().unwrap().shape()
        );
        println!("{line}");
        assert_eq!(line, "faer empty batch [0, 2, 2]: eigenvalues [0, 2], right [0, 2, 2]");
        let eb_b_row = rt::full_f((vec![0usize, 2, 2], 0.0_f64, &blas)).unwrap();
        let r = rt::linalg::eig(&eb_b_row);
        let line = format!(
            "openblas empty batch [0, 2, 2]: eigenvalues {:?}, right {:?}",
            r.eigenvalues.shape(),
            r.right.as_ref().unwrap().shape()
        );
        println!("{line}");
        assert_eq!(line, "openblas empty batch [0, 2, 2]: eigenvalues [0, 2], right [0, 2, 2]");

        // ColMajor empty batch `[2, 2, 0]`
        let mut faer_col = DeviceFaer::default();
        faer_col.set_default_order(ColMajor);
        let mut blas_col = DeviceOpenBLAS::default();
        blas_col.set_default_order(ColMajor);
        let eb_f_col = rt::full_f((vec![2usize, 2, 0], 0.0_f64, &faer_col)).unwrap();
        let r = rt::linalg::eig(&eb_f_col);
        let line = format!(
            "faer empty batch [2, 2, 0]: eigenvalues {:?}, right {:?}",
            r.eigenvalues.shape(),
            r.right.as_ref().unwrap().shape()
        );
        println!("{line}");
        assert_eq!(line, "faer empty batch [2, 2, 0]: eigenvalues [2, 0], right [2, 2, 0]");
        let eb_b_col = rt::full_f((vec![2usize, 2, 0], 0.0_f64, &blas_col)).unwrap();
        let r = rt::linalg::eig(&eb_b_col);
        let line = format!(
            "openblas empty batch [2, 2, 0]: eigenvalues {:?}, right {:?}",
            r.eigenvalues.shape(),
            r.right.as_ref().unwrap().shape()
        );
        println!("{line}");
        assert_eq!(line, "openblas empty batch [2, 2, 0]: eigenvalues [2, 0], right [2, 2, 0]");
    }

    #[test]
    fn doc_eig_refusals_faer() {
        let device = DeviceFaer::default();
        let nonsq = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let v1 = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let v0 = rt::asarray((1.0_f64, &device));

        // not square
        let err = rt::linalg::eig_f(nonsq.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "eig: the matrix must be square, got 2x3 : m = 2 not equal to n = 3");
        let err = rt::linalg::eigvals_f(nonsq.view()).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eigvals: the matrix must be square, got 2x3 : m = 2 not equal to n = 3"
        );

        // fewer than two dimensions
        let err = rt::linalg::eig_f(v1.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= 2");
        let err = rt::linalg::eig_f(v0.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 0 : ndim >= 2");
        let err = rt::linalg::eigvals_f(v1.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= 2");
        let err = rt::linalg::eigvals_f(v0.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 0 : ndim >= 2");
    }

    #[test]
    fn doc_eig_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let nonsq = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let v1 = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let v0 = rt::asarray((1.0_f64, &device));

        // not square
        let err = rt::linalg::eig_f(nonsq.view()).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eig: matrix a must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3"
        );

        // fewer than two dimensions
        let err = rt::linalg::eig_f(v1.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");
        let err = rt::linalg::eig_f(v0.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim");

        // invalid side strings (accepted by the builder-free tuple overloads, refused at run time)
        let err = rt::linalg::eig_f((&a, "up")).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, "invalid eig side 'up'");
        let err = rt::linalg::eig_f((&a, "Right")).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, "invalid eig side 'Right'");
        let err = rt::linalg::eig_f((&a, "up", Homogeneous)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, "invalid eig side 'up'");
        let err = rt::linalg::eig_f((&a, &b, "up")).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, "invalid eig side 'up'");
        let err = rt::linalg::eig_f((&a, &b, "up", Homogeneous)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidValue, "invalid eig side 'up'");

        // generalized matrix-shape mismatches and a 1-D `b`
        let b3 = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0], [3, 3].c(), &device));
        let err = rt::linalg::eig_f((&a, &b3)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eig: a and b must share the matrix shape, got [2, 2] vs [3, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [3, 3]"
        );
        let b23 = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::eig_f((&a, &b23)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eig: a and b must share the matrix shape, got [2, 2] vs [2, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [2, 3]"
        );
        let err = rt::linalg::eig_f((&a, &v1)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");

        // batch broadcasting failure (a batch 2 vs b batch 3)
        let a_stack = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 6.0], [2, 2, 2].c(), &device));
        let b_stack =
            rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0], [3, 2, 2].c(), &device));
        let err = rt::linalg::eig_f((&a_stack, &b_stack)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "Broadcasting failed. : d1 = 3 not equal to d2 = 2");

        // static-dim overloads type the result by `a`; `b` cannot have more batch axes
        let a_s: Tensor<f64, DeviceOpenBLAS, Ix2> = a.to_owned().into_dim::<Ix2>();
        let b_s: Tensor<f64, DeviceOpenBLAS, Ix3> = b_stack.to_owned().into_dim::<Ix3>();
        let err = rt::linalg::eig_f((a_s.view(), b_s.view())).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eig: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() || ndim_a >= ndim_b"
        );
        let err = rt::linalg::eig_f((a_s.view(), b_s.view(), Homogeneous)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eig: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() || ndim_a >= ndim_b"
        );
    }

    #[test]
    fn doc_eig_side_type() {
        // `EigSide` methods, string parsing and `FlagSide` conversion
        let default = EigSide::default();
        let line = format!("default side: {default:?} (is Right: {})", default == EigSide::Right);
        println!("{line}");
        assert_eq!(line, "default side: Right (is Right: true)");
        for side in [EigSide::None, EigSide::Left, EigSide::Right, EigSide::Both] {
            let line = format!("{side:?}: wants_left={} wants_right={}", side.wants_left(), side.wants_right());
            println!("{line}");
            let expected = match side {
                EigSide::None => "None: wants_left=false wants_right=false",
                EigSide::Left => "Left: wants_left=true wants_right=false",
                EigSide::Right => "Right: wants_left=false wants_right=true",
                EigSide::Both => "Both: wants_left=true wants_right=true",
                _ => unreachable!(),
            };
            assert_eq!(line, expected);
        }
        for s in ["none", "left", "right", "both"] {
            let from_try: EigSide = EigSide::try_from(s).unwrap();
            let from_parse: EigSide = s.parse().unwrap();
            let line = format!("parse '{s}': {from_try:?} / {from_parse:?}");
            println!("{line}");
            let expected = match s {
                "none" => "parse 'none': None / None",
                "left" => "parse 'left': Left / Left",
                "right" => "parse 'right': Right / Right",
                "both" => "parse 'both': Both / Both",
                _ => unreachable!(),
            };
            assert_eq!(line, expected);
        }
        let err = EigSide::try_from("up").unwrap_err();
        assert_error_body!(err, InvalidValue, "invalid eig side 'up'");
        let err = "up".parse::<EigSide>().unwrap_err();
        assert_error_body!(err, InvalidValue, "invalid eig side 'up'");
        for flag in [FlagSide::L, FlagSide::R] {
            let side: EigSide = flag.into();
            let line = format!("flag {flag:?} -> {side:?}");
            println!("{line}");
            assert_eq!(line, format!("flag {flag:?} -> {}", if flag == FlagSide::L { "Left" } else { "Right" }));
        }
        let h = Homogeneous;
        let line = format!("Homogeneous debug: {h:?}, default equals: {}", Homogeneous::default() == h);
        println!("{line}");
        assert_eq!(line, "Homogeneous debug: Homogeneous, default equals: true");
    }

    #[test]
    fn doc_eig_result_conversions_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));

        // `(W, VL, VR)` is always available and keeps the field order
        let both = rt::linalg::eig((&a, EigSide::Both));
        let w0 = format!("{}", both.eigenvalues);
        let l0 = format!("{}", both.left.as_ref().unwrap());
        let r0 = format!("{}", both.right.as_ref().unwrap());
        assert_ne!(l0, r0, "the two blocks must differ for this matrix");
        let (w, vl, vr): (BlasC, BlasC, BlasC) = both.into();
        assert_eq!(format!("{w}"), w0);
        assert_eq!(format!("{vl}"), l0);
        assert_eq!(format!("{vr}"), r0);
        println!("(W, VL, VR) eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");
        let shapes = format!("(W, VL, VR) shapes: {:?} {:?} {:?}", w.shape(), vl.shape(), vr.shape());
        println!("{shapes}");
        assert_eq!(shapes, "(W, VL, VR) shapes: [2] [2, 2] [2, 2]");

        // `(W, T)` from a one-sided result: the present block, left or right
        let right = rt::linalg::eig(&a);
        let right_block = format!("{}", right.right.as_ref().unwrap());
        let (w, vr): (BlasC, BlasC) = right.into();
        assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");
        assert_eq!(format!("{vr}"), right_block);
        println!("(W, T) from right-only eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");

        let left = rt::linalg::eig((&a, EigSide::Left));
        let left_block = format!("{}", left.left.as_ref().unwrap());
        let (w, vl): (BlasC, BlasC) = left.into();
        assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");
        assert_eq!(format!("{vl}"), left_block);
        println!("(W, T) from left-only eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");
        println!("(W, T) from left-only block shape: {:?}", vl.shape());
        assert_eq!(
            format!("(W, T) from left-only block shape: {:?}", vl.shape()),
            "(W, T) from left-only block shape: [2, 2]"
        );

        // `(W, T, T)` from a two-sided result: `(w, left, right)`
        let both = rt::linalg::eig((&a, EigSide::Both));
        let l0 = format!("{}", both.left.as_ref().unwrap());
        let r0 = format!("{}", both.right.as_ref().unwrap());
        let (w, vl, vr): (BlasC, BlasC, BlasC) = both.into();
        assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");
        assert_eq!(format!("{vl}"), l0);
        assert_eq!(format!("{vr}"), r0);
        println!("(W, T, T) eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");

        // rebuilding from `(W, VL, VR)` keeps every field
        let both = rt::linalg::eig((&a, EigSide::Both));
        let l0 = format!("{}", both.left.as_ref().unwrap());
        let r0 = format!("{}", both.right.as_ref().unwrap());
        let rebuilt: BlasEig = EigResult::from((both.eigenvalues, both.left, both.right));
        assert_eq!(format!("{}", rebuilt.eigenvalues), "[ 2+0i 3+0i]");
        assert_eq!(format!("{}", rebuilt.left.as_ref().unwrap()), l0);
        assert_eq!(format!("{}", rebuilt.right.as_ref().unwrap()), r0);
        let none = rt::linalg::eig((&a, EigSide::None));
        let none_rebuilt: BlasEig = EigResult::from((none.eigenvalues, None::<BlasC>, None::<BlasC>));
        assert!(none_rebuilt.left.is_none());
        assert!(none_rebuilt.right.is_none());
        println!("rebuilt from (W, VL, VR): left={} right={}", rebuilt.left.is_some(), rebuilt.right.is_some());
        assert_eq!(
            format!("rebuilt from (W, VL, VR): left={} right={}", rebuilt.left.is_some(), rebuilt.right.is_some()),
            "rebuilt from (W, VL, VR): left=true right=true"
        );

        // panicking specialized conversions
        let both = rt::linalg::eig((&a, EigSide::Both));
        let msg = panic_message(move || {
            let _: (BlasC, BlasC) = both.into();
        });
        println!("(W, T) from both sides panics: {msg}");
        assert_eq!(msg, "EigResult: both eigenvector sides are present; convert to (W, T, T) instead");

        let none = rt::linalg::eig((&a, EigSide::None));
        let msg = panic_message(move || {
            let _: (BlasC, BlasC) = none.into();
        });
        println!("(W, T) from no side panics: {msg}");
        assert_eq!(msg, "EigResult: no eigenvector side is present; read `eigenvalues` directly");

        let left = rt::linalg::eig((&a, EigSide::Left));
        let msg = panic_message(move || {
            let _: (BlasC, BlasC, BlasC) = left.into();
        });
        println!("(W, T, T) from left-only panics: {msg}");
        assert_eq!(msg, "EigResult: only the left eigenvectors are present; convert to (W, T) instead");

        let right = rt::linalg::eig(&a);
        let msg = panic_message(move || {
            let _: (BlasC, BlasC, BlasC) = right.into();
        });
        println!("(W, T, T) from right-only panics: {msg}");
        assert_eq!(msg, "EigResult: only the right eigenvectors are present; convert to (W, T) instead");

        let none = rt::linalg::eig((&a, EigSide::None));
        let msg = panic_message(move || {
            let _: (BlasC, BlasC, BlasC) = none.into();
        });
        println!("(W, T, T) from no side panics: {msg}");
        assert_eq!(msg, "EigResult: no eigenvector side is present; read `eigenvalues` directly");

        // faer returns a right-only result: `(W, T)` works, `(W, T, T)` panics
        let fdev = DeviceFaer::default();
        let fa = rt::asarray((TRI2.to_vec(), [2, 2].c(), &fdev));
        let fr = rt::linalg::eig(&fa);
        let fr_right = format!("{}", fr.right.as_ref().unwrap());
        let (fw, fv): (Tensor<Complex<f64>, DeviceFaer, IxD>, Tensor<Complex<f64>, DeviceFaer, IxD>) = fr.into();
        assert_eq!(format!("{fw}"), "[ 2+0i 3+0i]");
        assert_eq!(format!("{fv}"), fr_right);
        println!("faer (W, T) eigenvalues:\n{fw}");
        assert_eq!(format!("{fw}"), "[ 2+0i 3+0i]");
        let fr = rt::linalg::eig(&fa);
        let msg = panic_message(move || {
            let _: (
                Tensor<Complex<f64>, DeviceFaer, IxD>,
                Tensor<Complex<f64>, DeviceFaer, IxD>,
                Tensor<Complex<f64>, DeviceFaer, IxD>,
            ) = fr.into();
        });
        println!("(W, T, T) from faer right-only panics: {msg}");
        assert_eq!(msg, "EigResult: only the right eigenvectors are present; convert to (W, T) instead");
    }
}
