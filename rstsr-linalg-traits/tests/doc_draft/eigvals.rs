//! `doc_draft` twins for the [`eigvals`](rstsr_linalg_traits::traits_def::eigvals)
//! anchor docstring (`src/docs/eigvals.md`), for the eigenvalue-only forms of
//! [`eig`](rstsr_linalg_traits::traits_def::eig) (`EigSide::None`) and for the
//! [`Homogeneous`] marker (`src/traits_def.rs`) on the `eigvals` family.
//!
//! Every displayed output of those docstrings originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run.

use num::Complex;
use rstsr::prelude::linalg::{EigSide, Homogeneous};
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

/// `[[2, 1], [0, 3]]`: upper triangular, real eigenvalues `2` and `3`.
const TRI2: [f64; 4] = [2.0, 1.0, 0.0, 3.0];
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

/// Check a generalized-problem spectrum of `(&a, &b)` (`TRI2` against `B2`).
fn check_gen_spectrum(a: &Tensor<f64, DeviceOpenBLAS, IxD>, b: &Tensor<f64, DeviceOpenBLAS, IxD>, result: &BlasC) {
    assert_eq!(format!("{result}"), "[ 2+0i 1.5+0i]");
    assert_eq!(format!("{:?}", result.shape()), "[2]");
    let full = rt::linalg::eig((a, b));
    assert_eq!(format!("{result}"), format!("{}", full.eigenvalues));
    assert_allclose!(result, &full.eigenvalues, 0.0);
}

mod doc_eigvals {
    use super::*;

    #[test]
    fn doc_eigvals_standard_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // upper triangular `[[2, 1], [0, 3]]`: eigenvalues 2 and 3
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();

        let w = rt::linalg::eigvals(&a);
        let w_typed: &Tensor<Complex<f64>, DeviceFaer, IxD> = &w;
        println!("eigenvalues:\n{w_typed}");
        assert_eq!(format!("{w_typed}"), "[ 2+0i 3+0i]");
        println!("eigenvalues shape: {:?}", w.shape());
        assert_eq!(format!("{:?}", w.shape()), "[2]");
        let dtype = format!("eigenvalue dtype: {}", std::any::type_name::<Complex<f64>>());
        println!("{dtype}");
        assert_eq!(dtype, "eigenvalue dtype: num_complex::Complex<f64>");
        let full = rt::linalg::eig(&a);
        let same = format!("eigvals == eig eigenvalues: {}", format!("{}", w) == format!("{}", full.eigenvalues));
        println!("{same}");
        assert_eq!(same, "eigvals == eig eigenvalues: true");
        assert_allclose!(&w, &full.eigenvalues, 0.0);

        // a real `f64` matrix can have a complex spectrum
        let rot = rt::asarray((ROT2.to_vec(), [2, 2].c(), &device));
        let wr = rt::linalg::eigvals(&rot);
        println!("real rotation eigenvalues:\n{wr}");
        assert_eq!(format!("{wr}"), "[ 0+1i 0-1i]");
        assert_eq!(format!("{wr}"), format!("{}", rt::linalg::eig(&rot).eigenvalues));

        // general matrix: no rounding difference against `eig` on this input
        let g = rt::asarray((GEN2.to_vec(), [2, 2].c(), &device));
        let wg = rt::linalg::eigvals(&g);
        println!("general eigenvalues:\n{wg}");
        assert_eq!(format!("{wg}"), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        let fullg = rt::linalg::eig(&g);
        let same =
            format!("eigvals == eig eigenvalues (general): {}", format!("{}", wg) == format!("{}", fullg.eigenvalues));
        println!("{same}");
        assert_eq!(same, "eigvals == eig eigenvalues (general): true");
        assert_allclose!(&wg, &fullg.eigenvalues, 0.0);

        // the spectrum is not sorted: a diagonal input keeps its input order
        let d3 = rt::asarray((vec![3.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0], [3, 3].c(), &device));
        let w3 = rt::linalg::eigvals(&d3);
        println!("unsorted diagonal eigenvalues:\n{w3}");
        assert_eq!(format!("{w3}"), "[ 3+0i 1+0i 2+0i]");
        assert_eq!(format!("{:?}", w3.shape()), "[3]");

        // read-only input untouched; view, owned and fallible forms agree
        assert_allclose!(&a, &a_before, 0.0);
        assert_eq!(format!("{}", rt::linalg::eigvals(a.view())), format!("{}", w));
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr() as usize;
        let w_owned = rt::linalg::eigvals(owned);
        assert_eq!(format!("{}", w_owned), format!("{}", w));
        assert_ne!(w_owned.storage().as_ptr() as usize, owned_ptr);
        assert_eq!(format!("{}", rt::linalg::eigvals_f(&a).unwrap()), format!("{}", w));
    }

    #[test]
    fn doc_eigvals_standard_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();

        let w = rt::linalg::eigvals(&a);
        let w_typed: &BlasC = &w;
        println!("eigenvalues:\n{w_typed}");
        assert_eq!(format!("{w_typed}"), "[ 2+0i 3+0i]");
        println!("eigenvalues shape: {:?}", w.shape());
        assert_eq!(format!("{:?}", w.shape()), "[2]");
        let dtype = format!("eigenvalue dtype: {}", std::any::type_name::<Complex<f64>>());
        println!("{dtype}");
        assert_eq!(dtype, "eigenvalue dtype: num_complex::Complex<f64>");
        let full = rt::linalg::eig(&a);
        let same = format!("eigvals == eig eigenvalues: {}", format!("{}", w) == format!("{}", full.eigenvalues));
        println!("{same}");
        assert_eq!(same, "eigvals == eig eigenvalues: true");
        assert_allclose!(&w, &full.eigenvalues, 0.0);
        let none = rt::linalg::eig((&a, EigSide::None));
        assert!(none.left.is_none() && none.right.is_none());
        assert_eq!(format!("{}", none.eigenvalues), format!("{}", w));

        // real input, complex spectrum
        let rot = rt::asarray((ROT2.to_vec(), [2, 2].c(), &device));
        let wr = rt::linalg::eigvals(&rot);
        println!("real rotation eigenvalues:\n{wr}");
        assert_eq!(format!("{wr}"), "[ 0+1i 0-1i]");

        // general matrix: no rounding difference against `eig` on this input
        let g = rt::asarray((GEN2.to_vec(), [2, 2].c(), &device));
        let wg = rt::linalg::eigvals(&g);
        println!("general eigenvalues:\n{wg}");
        assert_eq!(format!("{wg}"), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        let fullg = rt::linalg::eig(&g);
        let same =
            format!("eigvals == eig eigenvalues (general): {}", format!("{}", wg) == format!("{}", fullg.eigenvalues));
        println!("{same}");
        assert_eq!(same, "eigvals == eig eigenvalues (general): true");
        assert_allclose!(&wg, &fullg.eigenvalues, 0.0);

        // the spectrum is not sorted: a diagonal input keeps its input order
        let d3 = rt::asarray((vec![3.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0], [3, 3].c(), &device));
        let w3 = rt::linalg::eigvals(&d3);
        println!("unsorted diagonal eigenvalues:\n{w3}");
        assert_eq!(format!("{w3}"), "[ 3+0i 1+0i 2+0i]");
        assert_eq!(format!("{:?}", w3.shape()), "[3]");
        assert_allclose!(&a, &a_before, 0.0);
    }

    #[test]
    fn doc_eigvals_ownership_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((GEN2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();
        let a_ptr = a.storage().as_ptr() as usize;

        // read-only input: untouched, fresh spectrum
        let w = rt::linalg::eigvals(&a);
        println!("read-only eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_ne!(w.storage().as_ptr() as usize, a_ptr);
        println!("read-only input after:\n{a}");
        assert_eq!(format!("{a}"), "[[ 1 2]\n [ 3 4]]");
        assert_allclose!(&a, &a_before, 0.0);

        // immutable view: untouched, fresh output
        let w = rt::linalg::eigvals(a.view());
        assert_eq!(format!("{w}"), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_ne!(w.storage().as_ptr() as usize, a_ptr);
        assert_allclose!(&a, &a_before, 0.0);

        // transposed (non-contiguous) read-only view: copied, untouched
        let at = rt::asarray((vec![1.0_f64, 3.0, 2.0, 4.0], [2, 2].c(), &device));
        let at_before = at.to_owned();
        let w = rt::linalg::eigvals(at.t());
        println!("transposed-view eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_allclose!(&at, &at_before, 0.0);

        // in-order mutable view: used as GEEV scratch and overwritten in place;
        // the post-call contents are unspecified, so only the fact that it changed
        // is recorded here. The spectrum is a fresh buffer.
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr() as usize;
        let w = rt::linalg::eigvals(m.view_mut());
        println!("mutable in-order eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_ne!(w.storage().as_ptr() as usize, m_ptr);
        let changed = format!("{}", &m) != format!("{}", &a_before);
        let line = format!("mutable in-order input changed: {changed}");
        println!("{line}");
        assert_eq!(line, "mutable in-order input changed: true");

        // off-order mutable view: copied into call order and not written back
        let mut off = rt::asarray((GEN2.to_vec(), [2, 2].f(), &device));
        let off_ptr = off.storage().as_ptr() as usize;
        println!("off-order mutable input before:\n{off}");
        assert_eq!(format!("{off}"), "[[ 1 3]\n [ 2 4]]");
        let w = rt::linalg::eigvals(off.view_mut());
        println!("off-order mutable eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
        assert_ne!(w.storage().as_ptr() as usize, off_ptr);
        println!("off-order mutable input after:\n{off}");
        assert_eq!(format!("{off}"), "[[ 1 3]\n [ 2 4]]");

        // owned input: consumed (copied); fresh spectrum
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr() as usize;
        let w = rt::linalg::eigvals(owned);
        assert_ne!(w.storage().as_ptr() as usize, owned_ptr);
        assert_eq!(format!("{w}"), "[ -0.3722813232690143+0i 5.372281323269014+0i]");
    }

    #[test]
    fn doc_eigvals_complex_faer() {
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        // real `f64` matrix, complex spectrum
        let rot = rt::asarray((ROT2.to_vec(), [2, 2].c(), &device));
        let wr = rt::linalg::eigvals(&rot);
        println!("real rotation eigenvalues:\n{wr}");
        assert_eq!(format!("{wr}"), "[ 0+1i 0-1i]");
        assert_eq!(format!("{wr}"), format!("{}", rt::linalg::eig(&rot).eigenvalues));

        // complex input: upper triangular `[[1+i, 1], [0, 2-i]]`
        let c = rt::asarray((
            vec![Complex::new(1.0_f64, 1.0), Complex::new(1.0, 0.0), Complex::new(0.0, 0.0), Complex::new(2.0, -1.0)],
            [2, 2].c(),
            &device,
        ));
        let wc = rt::linalg::eigvals(&c);
        println!("complex eigenvalues:\n{wc}");
        assert_eq!(format!("{wc}"), "[ 1+1i 2-1i]");
        assert_eq!(format!("{wc}"), format!("{}", rt::linalg::eig(&c).eigenvalues));
    }

    #[test]
    fn doc_eigvals_complex_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let c = rt::asarray((
            vec![Complex::new(1.0_f64, 1.0), Complex::new(1.0, 0.0), Complex::new(0.0, 0.0), Complex::new(2.0, -1.0)],
            [2, 2].c(),
            &device,
        ));
        let wc = rt::linalg::eigvals(&c);
        println!("complex eigenvalues:\n{wc}");
        assert_eq!(format!("{wc}"), "[ 1+1i 2-1i]");
        assert_eq!(format!("{wc}"), format!("{}", rt::linalg::eig(&c).eigenvalues));

        // complex generalized problem: `A = [[1+i, 1], [0, 2-i]]`, `B = diag(1, 2)`
        let b = rt::asarray((
            vec![Complex::new(1.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(2.0, 0.0)],
            [2, 2].c(),
            &device,
        ));
        let wg = rt::linalg::eigvals((&c, &b));
        println!("complex generalized eigenvalues:\n{wg}");
        assert_eq!(format!("{wg}"), "[ 1+1i 1-0.5i]");
        assert_eq!(format!("{wg}"), format!("{}", rt::linalg::eig((&c, &b)).eigenvalues));
    }

    #[test]
    fn doc_eigvals_complex_nan_openblas() {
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
        let w = rt::linalg::eigvals((&a1, &b1));
        println!("complex singular-B eigenvalues (diag(1+i, 0) / diag(1, 0)):\n{w}");
        assert_eq!(format!("{w}"), "[ 1+1i NaN+NaNi]");
        assert_eq!(format!("{w}"), format!("{}", rt::linalg::eig((&a1, &b1)).eigenvalues));
        let h = rt::linalg::eigvals((&a1, &b1, Homogeneous));
        println!("homogeneous:\n{h}");
        assert_eq!(format!("{h}"), "[[ 1+1i 0+0i]\n [ 1+0i 0+0i]]");

        // all-zero `B` with a mixed (real-zero and non-real) alpha row
        let a2 = rt::asarray((
            vec![Complex::new(0.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(1.0, 1.0)],
            [2, 2].c(),
            &device,
        ));
        let b0 = rt::asarray((vec![Complex::new(0.0_f64, 0.0); 4], [2, 2].c(), &device));
        let w = rt::linalg::eigvals((&a2, &b0));
        println!("zero-B eigenvalues (diag(0, 1+i) / 0):\n{w}");
        assert_eq!(format!("{w}"), "[ NaN+NaNi inf+0i]");
        assert_eq!(format!("{w}"), format!("{}", rt::linalg::eig((&a2, &b0)).eigenvalues));
        let h = rt::linalg::eigvals((&a2, &b0, Homogeneous));
        println!("homogeneous:\n{h}");
        assert_eq!(format!("{h}"), "[[ 0+0i 1+1i]\n [ 0+0i 0+0i]]");

        // non-real alpha over a zero beta: `inf+0i` (not `inf+inf i`)
        let b3 = rt::asarray((
            vec![Complex::new(1.0_f64, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0)],
            [2, 2].c(),
            &device,
        ));
        let w = rt::linalg::eigvals((&a2, &b3));
        println!("complex singular-B eigenvalues (diag(0, 1+i) / diag(1, 0)):\n{w}");
        assert_eq!(format!("{w}"), "[ 0+0i inf+0i]");
        assert_eq!(format!("{w}"), format!("{}", rt::linalg::eig((&a2, &b3)).eigenvalues));
        let h = rt::linalg::eigvals((&a2, &b3, Homogeneous));
        println!("homogeneous:\n{h}");
        assert_eq!(format!("{h}"), "[[ 0+0i 1+1i]\n [ 1+0i 0+0i]]");
    }

    #[test]
    fn doc_eigvals_f32_both() {
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);
        let df = rt::asarray((vec![2.0_f32, 0.0, 0.0, 5.0], [2, 2].c(), &faer));
        let db = rt::asarray((vec![2.0_f32, 0.0, 0.0, 5.0], [2, 2].c(), &blas));
        let wf = rt::linalg::eigvals(&df);
        let wb = rt::linalg::eigvals(&db);
        let wf_typed: &Tensor<Complex<f32>, DeviceFaer, IxD> = &wf;
        let wb_typed: &Tensor<Complex<f32>, DeviceOpenBLAS, IxD> = &wb;
        println!("faer f32 eigenvalues:\n{wf_typed}");
        assert_eq!(format!("{wf_typed}"), "[ 2+0i 5+0i]");
        println!("openblas f32 eigenvalues:\n{wb_typed}");
        assert_eq!(format!("{wb_typed}"), "[ 2+0i 5+0i]");
        let ty = format!("f32 eigenvalue dtype: {}", std::any::type_name::<Complex<f32>>());
        println!("{ty}");
        assert_eq!(ty, "f32 eigenvalue dtype: num_complex::Complex<f32>");
        assert_eq!(format!("{:?} {:?}", wf.shape(), wb.shape()), "[2] [2]");
        // parity with `eig` on the same f32 input
        assert_eq!(format!("{wf}"), format!("{}", rt::linalg::eig(&df).eigenvalues));
        assert_eq!(format!("{wb}"), format!("{}", rt::linalg::eig(&db).eigenvalues));
    }

    #[test]
    fn doc_eigvals_stack_orders_faer() {
        let mut row_device = DeviceFaer::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceFaer::default();
        col_device.set_default_order(ColMajor);

        // RowMajor: batch axis first -> `[2, 3, 3]`, eigenvalues `[2, 3]`
        let a_row = rt::asarray((STACK_ROW.to_vec(), [2, 3, 3].c(), &row_device));
        let a_row_before = a_row.to_owned();
        let w_row = rt::linalg::eigvals(&a_row);
        println!("row-major eigenvalues:\n{w_row}");
        assert_eq!(format!("{w_row}"), "[[ 2+0i 3+0i 4+0i]\n [ 5+0i 6+0i 7+0i]]");
        println!("row-major eigenvalues shape: {:?}", w_row.shape());
        assert_eq!(format!("{:?}", w_row.shape()), "[2, 3]");
        let full_row = rt::linalg::eig(&a_row);
        assert_eq!(format!("{w_row}"), format!("{}", full_row.eigenvalues));
        assert_allclose!(&w_row, &full_row.eigenvalues, 0.0);
        assert_allclose!(&a_row, &a_row_before, 0.0);

        // ColMajor: matrix axes first -> `[3, 3, 2]`, eigenvalues `[3, 2]`
        let a_col = rt::asarray((STACK_COL.to_vec(), [3, 3, 2].f(), &col_device));
        let a_col_before = a_col.to_owned();
        let w_col = rt::linalg::eigvals(&a_col);
        println!("column-major eigenvalues:\n{w_col}");
        assert_eq!(format!("{w_col}"), "[[ 2+0i 5+0i]\n [ 3+0i 6+0i]\n [ 4+0i 7+0i]]");
        println!("column-major eigenvalues shape: {:?}", w_col.shape());
        assert_eq!(format!("{:?}", w_col.shape()), "[3, 2]");
        let full_col = rt::linalg::eig(&a_col);
        assert_eq!(format!("{w_col}"), format!("{}", full_col.eigenvalues));
        assert_allclose!(&w_col, &full_col.eigenvalues, 0.0);
        assert_allclose!(&a_col, &a_col_before, 0.0);
    }

    #[test]
    fn doc_eigvals_stack_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);

        let a_row = rt::asarray((STACK_ROW.to_vec(), [2, 3, 3].c(), &row_device));
        let a_row_before = a_row.to_owned();
        let w_row = rt::linalg::eigvals(&a_row);
        println!("row-major eigenvalues:\n{w_row}");
        assert_eq!(format!("{w_row}"), "[[ 2+0i 3+0i 4+0i]\n [ 5+0i 6+0i 7+0i]]");
        println!("row-major eigenvalues shape: {:?}", w_row.shape());
        assert_eq!(format!("{:?}", w_row.shape()), "[2, 3]");
        let full_row = rt::linalg::eig(&a_row);
        assert_eq!(format!("{w_row}"), format!("{}", full_row.eigenvalues));
        assert_allclose!(&a_row, &a_row_before, 0.0);

        let a_col = rt::asarray((STACK_COL.to_vec(), [3, 3, 2].f(), &col_device));
        let a_col_before = a_col.to_owned();
        let w_col = rt::linalg::eigvals(&a_col);
        println!("column-major eigenvalues:\n{w_col}");
        assert_eq!(format!("{w_col}"), "[[ 2+0i 5+0i]\n [ 3+0i 6+0i]\n [ 4+0i 7+0i]]");
        println!("column-major eigenvalues shape: {:?}", w_col.shape());
        assert_eq!(format!("{:?}", w_col.shape()), "[3, 2]");
        let full_col = rt::linalg::eig(&a_col);
        assert_eq!(format!("{w_col}"), format!("{}", full_col.eigenvalues));
        assert_allclose!(&a_col, &a_col_before, 0.0);
    }

    #[test]
    fn doc_eigvals_generalized_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let a_before = a.to_owned();
        let b_before = b.to_owned();

        // `A v = lambda B v` with `A = [[2, 1], [0, 3]]`, `B = diag(1, 2)`
        let w = rt::linalg::eigvals((&a, &b));
        println!("generalized eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ 2+0i 1.5+0i]");
        println!("generalized eigenvalues shape: {:?}", w.shape());
        assert_eq!(format!("{:?}", w.shape()), "[2]");
        let full = rt::linalg::eig((&a, &b));
        assert_eq!(format!("{w}"), format!("{}", full.eigenvalues));
        assert_allclose!(&w, &full.eigenvalues, 0.0);

        // diagonal pair: exact rational spectrum
        let ad = rt::asarray((vec![2.0_f64, 0.0, 0.0, 6.0], [2, 2].c(), &device));
        let bd = rt::asarray((vec![4.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
        let wd = rt::linalg::eigvals((&ad, &bd));
        println!("diagonal generalized eigenvalues:\n{wd}");
        assert_eq!(format!("{wd}"), "[ 0.5+0i 3+0i]");
        assert_eq!(format!("{wd}"), format!("{}", rt::linalg::eig((&ad, &bd)).eigenvalues));

        // broadcast: `a` stack `[2, 2, 2]` against a single `b`
        let a_stack = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 6.0], [2, 2, 2].c(), &device));
        let ws = rt::linalg::eigvals((&a_stack, &b));
        println!("generalized stack (a stack, b single):\n{ws}");
        assert_eq!(format!("{ws}"), "[[ 2+0i 1.5+0i]\n [ 4+0i 3+0i]]");
        println!("generalized stack eigenvalues shape: {:?}", ws.shape());
        assert_eq!(format!("{:?}", ws.shape()), "[2, 2]");
        assert_eq!(format!("{ws}"), format!("{}", rt::linalg::eig((&a_stack, &b)).eigenvalues));

        // broadcast: a single `a` against a `b` stack `[2, 2, 2]`
        let b_stack = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 4.0], [2, 2, 2].c(), &device));
        let wbs = rt::linalg::eigvals((&a, &b_stack));
        println!("generalized stack (a single, b stack):\n{wbs}");
        assert_eq!(format!("{wbs}"), "[[ 2+0i 1.5+0i]\n [ 1+0i 0.75+0i]]");
        assert_eq!(format!("{:?}", wbs.shape()), "[2, 2]");
        assert_eq!(format!("{wbs}"), format!("{}", rt::linalg::eig((&a, &b_stack)).eigenvalues));

        // ColMajor generalized stack: the eigen axis is leading, then the batch axis
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let a_stack_col = rt::asarray((vec![2.0_f64, 0.0, 1.0, 3.0, 4.0, 0.0, 1.0, 6.0], [2, 2, 2].f(), &col_device));
        let b_col = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &col_device));
        let wsc = rt::linalg::eigvals((&a_stack_col, &b_col));
        println!("generalized column-major stack:\n{wsc}");
        assert_eq!(format!("{wsc}"), "[[ 2+0i 4+0i]\n [ 1.5+0i 3+0i]]");
        println!("generalized column-major stack shape: {:?}", wsc.shape());
        assert_eq!(format!("{:?}", wsc.shape()), "[2, 2]");

        // read-only inputs untouched; fallible twin agrees
        assert_allclose!(&a, &a_before, 0.0);
        assert_allclose!(&b, &b_before, 0.0);
        assert_eq!(format!("{}", rt::linalg::eigvals_f((&a, &b)).unwrap()), format!("{w}"));
    }

    #[test]
    fn doc_eigvals_generalized_ownership_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a0 = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let b0 = rt::asarray((B2.to_vec(), [2, 2].c(), &device));

        // every matrix slot accepts `&`, `view()`, owned `Tensor` and `view_mut()`
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((&a0, &b0)));
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((&a0, b0.view())));
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((&a0, b0.to_owned())));
        let mut bm = b0.to_owned();
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((&a0, bm.view_mut())));
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((a0.view(), &b0)));
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((a0.view(), b0.view())));
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((a0.view(), b0.to_owned())));
        let mut bm = b0.to_owned();
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((a0.view(), bm.view_mut())));
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((a0.to_owned(), &b0)));
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((a0.to_owned(), b0.view())));
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((a0.to_owned(), b0.to_owned())));
        let mut bm = b0.to_owned();
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((a0.to_owned(), bm.view_mut())));
        let mut am = a0.to_owned();
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((am.view_mut(), &b0)));
        let mut am = a0.to_owned();
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((am.view_mut(), b0.view())));
        let mut am = a0.to_owned();
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((am.view_mut(), b0.to_owned())));
        let mut am = a0.to_owned();
        let mut bm = b0.to_owned();
        check_gen_spectrum(&a0, &b0, &rt::linalg::eigvals((am.view_mut(), bm.view_mut())));

        // in-order mutable inputs are consumed as scratch; the spectrum is fresh
        let ag = rt::asarray((GEN2.to_vec(), [2, 2].c(), &device));
        let bg = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
        let mut am = ag.to_owned();
        let mut bm = bg.to_owned();
        let (am_ptr, bm_ptr) = (am.storage().as_ptr() as usize, bm.storage().as_ptr() as usize);
        let w = rt::linalg::eigvals((am.view_mut(), bm.view_mut()));
        println!("generalized mutable eigenvalues:\n{w}");
        assert_eq!(format!("{w}"), "[ -0.2122144504490262+0i 4.712214450449024+0i]");
        assert_ne!(w.storage().as_ptr() as usize, am_ptr);
        assert_ne!(w.storage().as_ptr() as usize, bm_ptr);
        let a_changed = format!("{}", &am) != format!("{}", &ag);
        let b_changed = format!("{}", &bm) != format!("{}", &bg);
        let changed = format!("generalized mutable inputs overwritten: a={a_changed} b={b_changed}");
        println!("{changed}");
        assert_eq!(changed, "generalized mutable inputs overwritten: a=true b=true");

        // off-order mutable `b` is copied and not written back
        let mut bg_off = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0], [2, 2].f(), &device));
        let bg_off_before = bg_off.to_owned();
        let w = rt::linalg::eigvals((&ag, bg_off.view_mut()));
        assert_eq!(format!("{w}"), "[ -0.2122144504490262+0i 4.712214450449024+0i]");
        println!("off-order mutable b after:\n{bg_off}");
        assert_eq!(format!("{bg_off}"), "[[ 2 0]\n [ 0 1]]");
        assert_allclose!(&bg_off, &bg_off_before, 0.0);

        // owned inputs are consumed; the spectrum is fresh
        let ao = ag.to_owned();
        let bo = bg.to_owned();
        let (ao_ptr, bo_ptr) = (ao.storage().as_ptr() as usize, bo.storage().as_ptr() as usize);
        let w = rt::linalg::eigvals((ao, bo));
        assert_ne!(w.storage().as_ptr() as usize, ao_ptr);
        assert_ne!(w.storage().as_ptr() as usize, bo_ptr);
        assert_eq!(format!("{w}"), "[ -0.2122144504490262+0i 4.712214450449024+0i]");
    }

    #[test]
    fn doc_eigvals_homogeneous_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let b = rt::asarray((B2.to_vec(), [2, 2].c(), &device));
        let ad = rt::asarray((vec![2.0_f64, 0.0, 0.0, 6.0], [2, 2].c(), &device));
        let bd = rt::asarray((vec![4.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));

        // standard problem: alpha = eigenvalues, beta = ones
        let wh = rt::linalg::eigvals((&a, Homogeneous));
        println!("homogeneous eigenvalues:\n{wh}");
        assert_eq!(format!("{wh}"), "[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
        println!("homogeneous eigenvalues shape: {:?}", wh.shape());
        assert_eq!(format!("{:?}", wh.shape()), "[2, 2]");
        let alpha = wh.i((0, ..)).to_owned();
        let beta = wh.i((1, ..)).to_owned();
        let lambda = &alpha / &beta;
        println!("alpha:\n{alpha}");
        assert_eq!(format!("{alpha}"), "[ 2+0i 3+0i]");
        println!("beta:\n{beta}");
        assert_eq!(format!("{beta}"), "[ 1+0i 1+0i]");
        println!("lambda = alpha / beta:\n{lambda}");
        assert_eq!(format!("{lambda}"), "[ 2+0i 3+0i]");
        let plain = rt::linalg::eigvals(&a);
        assert_allclose!(&alpha, &plain, 0.0);
        assert_allclose!(&lambda, &plain, 0.0);

        // generalized diagonal pair: alpha = (2, 6), beta = (4, 2), lambda = (0.5, 3)
        let wd = rt::linalg::eigvals((&ad, &bd, Homogeneous));
        println!("generalized homogeneous eigenvalues (diagonal pair):\n{wd}");
        assert_eq!(format!("{wd}"), "[[ 2+0i 6+0i]\n [ 4+0i 2+0i]]");
        let alpha = wd.i((0, ..)).to_owned();
        let beta = wd.i((1, ..)).to_owned();
        let lambda = &alpha / &beta;
        println!("alpha:\n{alpha}");
        assert_eq!(format!("{alpha}"), "[ 2+0i 6+0i]");
        println!("beta:\n{beta}");
        assert_eq!(format!("{beta}"), "[ 4+0i 2+0i]");
        println!("lambda = alpha / beta:\n{lambda}");
        assert_eq!(format!("{lambda}"), "[ 0.5+0i 3+0i]");
        let plain = rt::linalg::eigvals((&ad, &bd));
        assert_allclose!(&lambda, &plain, 0.0);
        assert_eq!(format!("{lambda}"), format!("{}", rt::linalg::eig((&ad, &bd)).eigenvalues));

        // generalized non-diagonal pair: alpha = (2, 3), beta = (1, 2), lambda = (2, 1.5)
        let whg = rt::linalg::eigvals((&a, &b, Homogeneous));
        println!("generalized homogeneous eigenvalues:\n{whg}");
        assert_eq!(format!("{whg}"), "[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]");
        let alpha = whg.i((0, ..)).to_owned();
        let beta = whg.i((1, ..)).to_owned();
        let lambda = &alpha / &beta;
        println!("alpha:\n{alpha}");
        assert_eq!(format!("{alpha}"), "[ 2+0i 3+0i]");
        println!("beta:\n{beta}");
        assert_eq!(format!("{beta}"), "[ 1+0i 2+0i]");
        println!("lambda = alpha / beta:\n{lambda}");
        assert_eq!(format!("{lambda}"), "[ 2+0i 1.5+0i]");
        let plain = rt::linalg::eigvals((&a, &b));
        assert_allclose!(&lambda, &plain, 0.0);

        // a singular `B` gives a zero `beta`; alpha = beta = 0 gives `NaN`
        let bsing = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let ws = rt::linalg::eigvals((&ad, &bsing));
        println!("singular-B eigenvalues:\n{ws}");
        assert_eq!(format!("{ws}"), "[ 2+0i inf+0i]");
        let whs = rt::linalg::eigvals((&ad, &bsing, Homogeneous));
        println!("singular-B homogeneous eigenvalues:\n{whs}");
        assert_eq!(format!("{whs}"), "[[ 2+0i 6+0i]\n [ 1+0i 0+0i]]");
        let azero = rt::asarray((vec![0.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &device));
        let wz = rt::linalg::eigvals((&azero, &bsing));
        println!("zero-A singular-B eigenvalues:\n{wz}");
        assert_eq!(format!("{wz}"), "[ 0+0i NaN+0i]");
        let whz = rt::linalg::eigvals((&azero, &bsing, Homogeneous));
        println!("zero-A singular-B homogeneous eigenvalues:\n{whz}");
        assert_eq!(format!("{whz}"), "[[ 0+0i 0+0i]\n [ 1+0i 0+0i]]");

        // ownership forms of the homogeneous spectrum agree
        let mut am = a.to_owned();
        let w_view = rt::linalg::eigvals((a.view(), Homogeneous));
        let w_owned = rt::linalg::eigvals((a.to_owned(), Homogeneous));
        let w_mut = rt::linalg::eigvals((am.view_mut(), Homogeneous));
        let same = format!(
            "homogeneous view/owned/mut agree: {}",
            format!("{w_view}") == format!("{wh}")
                && format!("{w_owned}") == format!("{wh}")
                && format!("{w_mut}") == format!("{wh}")
        );
        println!("{same}");
        assert_eq!(same, "homogeneous view/owned/mut agree: true");
        let mut am = a.to_owned();
        let mut bm = b.to_owned();
        let w_gen_owned = rt::linalg::eigvals((a.to_owned(), b.to_owned(), Homogeneous));
        let w_gen_mut = rt::linalg::eigvals((am.view_mut(), bm.view_mut(), Homogeneous));
        let same = format!(
            "generalized homogeneous owned/mut agree: {}",
            format!("{w_gen_owned}") == format!("{whg}") && format!("{w_gen_mut}") == format!("{whg}")
        );
        println!("{same}");
        assert_eq!(same, "generalized homogeneous owned/mut agree: true");
    }

    #[test]
    fn doc_eigvals_homogeneous_stacks_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);

        // RowMajor standard stack `[2, 3, 3]` -> homogeneous spectrum `[2, 2, 3]`
        let a_row = rt::asarray((STACK_ROW.to_vec(), [2, 3, 3].c(), &row_device));
        let w_row = rt::linalg::eigvals((&a_row, Homogeneous));
        println!("row-major homogeneous eigenvalues:\n{w_row}");
        assert_eq!(
            format!("{w_row}"),
            "[[[ 2+0i 3+0i 4+0i]\n  [ 1+0i 1+0i 1+0i]]\n\n [[ 5+0i 6+0i 7+0i]\n  [ 1+0i 1+0i 1+0i]]]"
        );
        println!("row-major homogeneous eigenvalues shape: {:?}", w_row.shape());
        assert_eq!(format!("{:?}", w_row.shape()), "[2, 2, 3]");
        // alpha is the non-homogeneous spectrum, beta is all ones
        let plain_row = rt::linalg::eigvals(&a_row);
        assert_allclose!(&w_row.i((.., 0, ..)), &plain_row, 0.0);
        assert_eq!(format!("{}", w_row.i((.., 1, ..))), "[[ 1+0i 1+0i 1+0i]\n [ 1+0i 1+0i 1+0i]]");

        // ColMajor standard stack `[3, 3, 2]` -> homogeneous spectrum `[2, 3, 2]`
        let a_col = rt::asarray((STACK_COL.to_vec(), [3, 3, 2].f(), &col_device));
        let w_col = rt::linalg::eigvals((&a_col, Homogeneous));
        println!("column-major homogeneous eigenvalues:\n{w_col}");
        assert_eq!(
            format!("{w_col}"),
            "[[[ 2+0i 5+0i]\n  [ 3+0i 6+0i]\n  [ 4+0i 7+0i]]\n\n [[ 1+0i 1+0i]\n  [ 1+0i 1+0i]\n  [ 1+0i 1+0i]]]"
        );
        println!("column-major homogeneous eigenvalues shape: {:?}", w_col.shape());
        assert_eq!(format!("{:?}", w_col.shape()), "[2, 3, 2]");
        let plain_col = rt::linalg::eigvals(&a_col);
        assert_allclose!(&w_col.i((0, .., ..)), &plain_col, 0.0);
        assert_eq!(format!("{}", w_col.i((1, .., ..))), "[[ 1+0i 1+0i]\n [ 1+0i 1+0i]\n [ 1+0i 1+0i]]");

        // generalized RowMajor stack with a single `b` -> homogeneous spectrum `[2, 2, 2]`
        let a_stack = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 6.0], [2, 2, 2].c(), &row_device));
        let b = rt::asarray((B2.to_vec(), [2, 2].c(), &row_device));
        let w_gen = rt::linalg::eigvals((&a_stack, &b, Homogeneous));
        println!("generalized row-major homogeneous eigenvalues:\n{w_gen}");
        assert_eq!(format!("{w_gen}"), "[[[ 2+0i 3+0i]\n  [ 1+0i 2+0i]]\n\n [[ 4+0i 6+0i]\n  [ 1+0i 2+0i]]]");
        println!("generalized row-major homogeneous eigenvalues shape: {:?}", w_gen.shape());
        assert_eq!(format!("{:?}", w_gen.shape()), "[2, 2, 2]");
        let alpha_gen = w_gen.i((.., 0, ..)).to_owned();
        let beta_gen = w_gen.i((.., 1, ..)).to_owned();
        assert_eq!(format!("{alpha_gen}"), "[[ 2+0i 3+0i]\n [ 4+0i 6+0i]]");
        assert_eq!(format!("{beta_gen}"), "[[ 1+0i 2+0i]\n [ 1+0i 2+0i]]");
        assert_allclose!(&(&alpha_gen / &beta_gen), &rt::linalg::eigvals((&a_stack, &b)), 0.0);
    }

    #[test]
    fn doc_eigvals_static_dims_both() {
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        // faer static input -> static `Ix1` output
        let af: Tensor<f64, DeviceFaer, Ix2> = rt::asarray((TRI2.to_vec(), [2, 2].c(), &faer)).into_dim::<Ix2>();
        let wf = rt::linalg::eigvals(af.view());
        let wf_typed: Tensor<Complex<f64>, DeviceFaer, Ix1> = wf;
        println!("faer static eigenvalues:\n{wf_typed}");
        assert_eq!(format!("{wf_typed}"), "[ 2+0i 3+0i]");
        assert_eq!(format!("{:?}", wf_typed.shape()), "[2]");
        assert_eq!(format!("{wf_typed}"), format!("{}", rt::linalg::eig(af.view()).eigenvalues));

        // openblas static input -> static `Ix1` output
        let ab: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::asarray((TRI2.to_vec(), [2, 2].c(), &blas)).into_dim::<Ix2>();
        let bb: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::asarray((B2.to_vec(), [2, 2].c(), &blas)).into_dim::<Ix2>();
        let wb = rt::linalg::eigvals(ab.view());
        let wb_typed: Tensor<Complex<f64>, DeviceOpenBLAS, Ix1> = wb;
        println!("openblas static eigenvalues:\n{wb_typed}");
        assert_eq!(format!("{wb_typed}"), "[ 2+0i 3+0i]");
        assert_eq!(format!("{:?}", wb_typed.shape()), "[2]");

        // static generalized: the result is typed by `a`
        let wg = rt::linalg::eigvals((ab.view(), bb.view()));
        let wg_typed: Tensor<Complex<f64>, DeviceOpenBLAS, Ix1> = wg;
        println!("openblas static generalized eigenvalues:\n{wg_typed}");
        assert_eq!(format!("{wg_typed}"), "[ 2+0i 1.5+0i]");
        assert_eq!(format!("{:?}", wg_typed.shape()), "[2]");

        // static stack (`Ix3`) with a 2-D `b` (`Ix2`): result is `Ix2`
        let a3: Tensor<f64, DeviceOpenBLAS, Ix3> =
            rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 6.0], [2, 2, 2].c(), &blas)).into_dim::<Ix3>();
        let w3 = rt::linalg::eigvals((a3.view(), bb.view()));
        let w3_typed: Tensor<Complex<f64>, DeviceOpenBLAS, Ix2> = w3;
        println!("openblas static stack generalized eigenvalues:\n{w3_typed}");
        assert_eq!(format!("{w3_typed}"), "[[ 2+0i 1.5+0i]\n [ 4+0i 3+0i]]");
        assert_eq!(format!("{:?}", w3_typed.shape()), "[2, 2]");
    }

    #[test]
    fn doc_eigvals_refusals_faer() {
        let device = DeviceFaer::default();
        let nonsq = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let v1 = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let v0 = rt::asarray((1.0_f64, &device));

        let err = rt::linalg::eigvals_f(nonsq.view()).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eigvals: the matrix must be square, got 2x3 : m = 2 not equal to n = 3"
        );
        let err = rt::linalg::eigvals_f(v1.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= 2");
        let err = rt::linalg::eigvals_f(v0.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 0 : ndim >= 2");
    }

    #[test]
    fn doc_eigvals_refusals_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let nonsq = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let v1 = rt::asarray((vec![1.0_f64, 2.0], [2].c(), &device));
        let v0 = rt::asarray((1.0_f64, &device));

        let err = rt::linalg::eigvals_f(nonsq.view()).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eigvals: matrix a must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3"
        );
        let err = rt::linalg::eigvals_f(v1.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");
        let err = rt::linalg::eigvals_f(v0.view()).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim");

        // generalized mismatches
        let b3 = rt::asarray((vec![1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0], [3, 3].c(), &device));
        let err = rt::linalg::eigvals_f((&a, &b3)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eigvals: a and b must share the matrix shape, got [2, 2] vs [3, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [3, 3]"
        );
        let err = rt::linalg::eigvals_f((&a, &v1)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim");
        let a_stack = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 6.0], [2, 2, 2].c(), &device));
        let b_stack =
            rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0], [3, 2, 2].c(), &device));
        let err = rt::linalg::eigvals_f((&a_stack, &b_stack)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "Broadcasting failed. : d1 = 3 not equal to d2 = 2");
        let err = rt::linalg::eigvals_f((&a_stack, &b_stack, Homogeneous)).map(|_| ()).unwrap_err();
        assert_error_body!(err, InvalidLayout, "Broadcasting failed. : d1 = 3 not equal to d2 = 2");

        // static-dim overloads type the result by `a`
        let a_s: Tensor<f64, DeviceOpenBLAS, Ix2> = a.to_owned().into_dim::<Ix2>();
        let b_s: Tensor<f64, DeviceOpenBLAS, Ix3> = b_stack.to_owned().into_dim::<Ix3>();
        let err = rt::linalg::eigvals_f((a_s.view(), b_s.view())).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eigvals: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() || ndim_a >= ndim_b"
        );
        let err = rt::linalg::eigvals_f((a_s.view(), b_s.view(), Homogeneous)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eigvals: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() || ndim_a >= ndim_b"
        );
        // `b` with a square matrix shape but non-square inner matrix is also refused
        let b_nsq = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::eigvals_f((&a, &b_nsq)).map(|_| ()).unwrap_err();
        assert_error_body!(
            err,
            InvalidLayout,
            "eigvals: a and b must share the matrix shape, got [2, 2] vs [2, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [2, 3]"
        );
    }

    #[test]
    fn doc_eigvals_zero_size_both() {
        let mut faer = DeviceFaer::default();
        faer.set_default_order(RowMajor);
        let mut blas = DeviceOpenBLAS::default();
        blas.set_default_order(RowMajor);

        let e_f = rt::full_f(([0usize, 0], 0.0_f64, &faer)).unwrap();
        let w = rt::linalg::eigvals(&e_f);
        let line = format!("faer 0x0: eigenvalues {:?}", w.shape());
        println!("{line}");
        assert_eq!(line, "faer 0x0: eigenvalues [0]");
        let e_b = rt::full_f(([0usize, 0], 0.0_f64, &blas)).unwrap();
        let w = rt::linalg::eigvals(&e_b);
        let line = format!("openblas 0x0: eigenvalues {:?}", w.shape());
        println!("{line}");
        assert_eq!(line, "openblas 0x0: eigenvalues [0]");

        // RowMajor empty batch `[0, 2, 2]`
        let eb_f_row = rt::full_f((vec![0usize, 2, 2], 0.0_f64, &faer)).unwrap();
        let w = rt::linalg::eigvals(&eb_f_row);
        let line = format!("faer empty batch [0, 2, 2]: eigenvalues {:?}", w.shape());
        println!("{line}");
        assert_eq!(line, "faer empty batch [0, 2, 2]: eigenvalues [0, 2]");
        let eb_b_row = rt::full_f((vec![0usize, 2, 2], 0.0_f64, &blas)).unwrap();
        let w = rt::linalg::eigvals(&eb_b_row);
        let line = format!("openblas empty batch [0, 2, 2]: eigenvalues {:?}", w.shape());
        println!("{line}");
        assert_eq!(line, "openblas empty batch [0, 2, 2]: eigenvalues [0, 2]");

        // ColMajor empty batch `[2, 2, 0]`
        let mut faer_col = DeviceFaer::default();
        faer_col.set_default_order(ColMajor);
        let mut blas_col = DeviceOpenBLAS::default();
        blas_col.set_default_order(ColMajor);
        let eb_f_col = rt::full_f((vec![2usize, 2, 0], 0.0_f64, &faer_col)).unwrap();
        let w = rt::linalg::eigvals(&eb_f_col);
        let line = format!("faer empty batch [2, 2, 0]: eigenvalues {:?}", w.shape());
        println!("{line}");
        assert_eq!(line, "faer empty batch [2, 2, 0]: eigenvalues [2, 0]");
        let eb_b_col = rt::full_f((vec![2usize, 2, 0], 0.0_f64, &blas_col)).unwrap();
        let w = rt::linalg::eigvals(&eb_b_col);
        let line = format!("openblas empty batch [2, 2, 0]: eigenvalues {:?}", w.shape());
        println!("{line}");
        assert_eq!(line, "openblas empty batch [2, 2, 0]: eigenvalues [2, 0]");
    }

    #[test]
    fn doc_eigvals_docstring_lines() {
        // the composed shape lines displayed in `src/docs/eigvals.md`
        let mut device = DeviceFaer::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device));
        let w = rt::linalg::eigvals(&a);
        let l0 = format!("eigenvalues shape: {:?}", w.shape());
        println!("{l0}");
        assert_eq!(l0, "eigenvalues shape: [2]");

        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let a_row = rt::asarray((STACK_ROW.to_vec(), [2, 3, 3].c(), &row));
        let w_row = rt::linalg::eigvals(&a_row);
        let l1 = format!("row-major eigenvalues shape: {:?}", w_row.shape());
        println!("{l1}");
        assert_eq!(l1, "row-major eigenvalues shape: [2, 3]");
        let a_col = rt::asarray((STACK_COL.to_vec(), [3, 3, 2].f(), &col));
        let w_col = rt::linalg::eigvals(&a_col);
        let l2 = format!("column-major eigenvalues shape: {:?}", w_col.shape());
        println!("{l2}");
        assert_eq!(l2, "column-major eigenvalues shape: [3, 2]");

        let mut device2 = DeviceOpenBLAS::default();
        device2.set_default_order(RowMajor);
        let a2 = rt::asarray((TRI2.to_vec(), [2, 2].c(), &device2));
        let b2 = rt::asarray((B2.to_vec(), [2, 2].c(), &device2));
        let w2 = rt::linalg::eigvals((&a2, &b2));
        let l3 = format!("generalized eigenvalues:\n{w2}");
        println!("{l3}");
        assert_eq!(l3, "generalized eigenvalues:\n[ 2+0i 1.5+0i]");
        let wh = rt::linalg::eigvals((&a2, Homogeneous));
        let l4 = format!("homogeneous eigenvalues:\n{wh}");
        println!("{l4}");
        assert_eq!(l4, "homogeneous eigenvalues:\n[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
        let l5 = format!("homogeneous eigenvalues shape: {:?}", wh.shape());
        println!("{l5}");
        assert_eq!(l5, "homogeneous eigenvalues shape: [2, 2]");
    }
}
