//! `doc_draft` twins for the `lu` anchor docstring (`src/docs/lu.md`).
//!
//! `lu` is implemented for the CPU BLAS devices (`DeviceBLAS`, e.g.
//! `DeviceOpenBLAS`) and for CUDA/HIP; `DeviceFaer` has no `lu`
//! implementation, so calling it on the Faer device is a compile error rather
//! than a runtime error. The tests below use row-major and column-major
//! `DeviceOpenBLAS`.
//!
//! Every displayed output of the docstring originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run.

use rstsr::prelude::linalg::LuResult;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Row indices of `A = L[P] @ U`: row `i` of `L[P]` is row `p[i]` of `L`.
fn gather_rows(l: &TensorView<'_, f64, DeviceOpenBLAS, Ix2>, p: &[usize]) -> Tensor<f64, DeviceOpenBLAS, Ix2> {
    let (m, k) = (l.shape()[0], l.shape()[1]);
    let mut out: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros(([m, k], l.device())).into_dim::<Ix2>();
    for (i, &pi) in p.iter().enumerate() {
        out.i_mut((i, ..)).assign_f(l.i((pi, ..))).unwrap();
    }
    out
}

/// One 2-D `lu` slice: shapes, `p` a permutation, unit lower `L`, upper `U`,
/// and `A == L[P] @ U` within `1e-12`.
fn check_lu_slice(
    a: TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    p: &[usize],
    l: TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    u: TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    tag: &str,
) {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let k = m.min(n);
    assert_eq!(p.len(), m, "{tag}: p length");
    assert_eq!(l.shape().as_slice(), [m, k], "{tag}: L shape");
    assert_eq!(u.shape().as_slice(), [k, n], "{tag}: U shape");
    let mut sorted = p.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..m).collect::<Vec<_>>(), "{tag}: p is not a permutation");

    for i in 0..k {
        assert_eq!(l[[i, i]], 1.0, "{tag}: L must be unit lower triangular");
        for j in (i + 1)..k {
            assert_eq!(l[[i, j]], 0.0, "{tag}: L must be lower triangular");
        }
        for j in 0..i {
            assert_eq!(u[[i, j]], 0.0, "{tag}: U must be upper triangular");
        }
    }
    let prod = rt::matmul(gather_rows(&l, p).view(), u.view());
    assert_eq!(prod.shape().as_slice(), a.shape().as_slice(), "{tag}: product shape");
    assert!(rt::allclose(&prod, &a, Some(1e-12)), "{tag}: A != L[P] U\nA:\n{a}\nproduct:\n{prod}");
}

/// One 2-D `permute_l` slice: `p` absent, unit lower trapezoidal `P L`, upper
/// trapezoidal `U`, and `A == (P L) @ U` within `1e-12`.
fn check_lu_permuted_slice(
    a: TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    pl: TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    u: TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    tag: &str,
) {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let k = m.min(n);
    assert_eq!(pl.shape().as_slice(), [m, k], "{tag}: P L shape");
    assert_eq!(u.shape().as_slice(), [k, n], "{tag}: U shape");
    let prod = rt::matmul(pl.view(), u.view());
    assert_eq!(prod.shape().as_slice(), a.shape().as_slice(), "{tag}: product shape");
    assert!(rt::allclose(&prod, &a, Some(1e-12)), "{tag}: A != (P L) U\nA:\n{a}\nproduct:\n{prod}");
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

macro_rules! assert_invalid_layout {
    ($err:expr, $tag:expr) => {{
        let err = $err;
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{}: expected InvalidLayout, got {err}", $tag);
        println!("{}: {err}", $tag);
    }};
}

/// Check a row-major stack (`(batch, M, N)`) slice by slice.
macro_rules! check_lu_stack_row {
    ($a:expr, $p:expr, $l:expr, $u:expr, $tag:expr) => {{
        let a = &$a;
        let p = &$p;
        let l = &$l;
        let u = &$u;
        let batch = a.shape()[0];
        let (m, n) = (a.shape()[1], a.shape()[2]);
        let k = m.min(n);
        assert_eq!(p.shape().as_slice(), [batch, m], "{}: p shape", $tag);
        assert_eq!(l.shape().as_slice(), [batch, m, k], "{}: L shape", $tag);
        assert_eq!(u.shape().as_slice(), [batch, k, n], "{}: U shape", $tag);
        for kk in 0..batch {
            check_lu_slice(
                a.i((kk, .., ..)).into_dim::<Ix2>(),
                &p.i((kk, ..)).to_vec(),
                l.i((kk, .., ..)).into_dim::<Ix2>(),
                u.i((kk, .., ..)).into_dim::<Ix2>(),
                &format!("{} batch {kk}", $tag),
            );
        }
    }};
}

/// Check a column-major stack (`(M, N, batch)`) slice by slice.
macro_rules! check_lu_stack_col {
    ($a:expr, $p:expr, $l:expr, $u:expr, $tag:expr) => {{
        let a = &$a;
        let p = &$p;
        let l = &$l;
        let u = &$u;
        let batch = a.shape()[2];
        let (m, n) = (a.shape()[0], a.shape()[1]);
        let k = m.min(n);
        assert_eq!(p.shape().as_slice(), [m, batch], "{}: p shape", $tag);
        assert_eq!(l.shape().as_slice(), [m, k, batch], "{}: L shape", $tag);
        assert_eq!(u.shape().as_slice(), [k, n, batch], "{}: U shape", $tag);
        for kk in 0..batch {
            check_lu_slice(
                a.i((.., .., kk)).into_dim::<Ix2>(),
                &p.i((.., kk)).to_vec(),
                l.i((.., .., kk)).into_dim::<Ix2>(),
                u.i((.., .., kk)).into_dim::<Ix2>(),
                &format!("{} batch {kk}", $tag),
            );
        }
    }};
}

mod doc_lu {
    use super::*;

    #[test]
    fn doc_lu_primary_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // `[[0, 2, 1], [1, 0, 2], [2, 1, 0]]`; the maxima force the pivots `[1, 2, 0]`
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));

        let result = rt::linalg::lu(&a);
        let p = result.p.as_ref().unwrap();

        let p_text = format!("p = {p}");
        println!("{p_text}");
        assert_eq!(p_text, "p = [ 1 2 0]");
        let l_text = format!("L =\n{}", result.l);
        println!("{l_text}");
        assert_eq!(l_text, "L =\n[[ 1 0 0]\n [ 0 1 0]\n [ 0.5 -0.25 1]]");
        let u_text = format!("U =\n{}", result.u);
        println!("{u_text}");
        assert_eq!(u_text, "U =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2.25]]");

        // shapes follow SciPy's `p_indices=True` form: p (M,), L (M, K), U (K, N)
        let shapes_text = format!("shapes: {:?} {:?} {:?}", p.shape(), result.l.shape(), result.u.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "shapes: [3] [3, 3] [3, 3]");

        check_lu_slice(
            a.view().into_dim::<Ix2>(),
            &p.to_vec(),
            result.l.view().into_dim::<Ix2>(),
            result.u.view().into_dim::<Ix2>(),
            "primary",
        );
        // the read-only input is untouched
        let expected = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
        assert!(rt::allclose(&a, &expected, Some(1e-12)), "read-only input was modified");
    }

    #[test]
    fn doc_lu_permute_l_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));

        let result = rt::linalg::lu((&a, true));
        let p_opt_text = format!("p = {:?}", result.p);
        println!("{p_opt_text}");
        assert_eq!(p_opt_text, "p = None");

        let (pl, u) = result.into();
        let pl_text = format!("P L =\n{pl}");
        println!("{pl_text}");
        assert_eq!(pl_text, "P L =\n[[ 0 1 0]\n [ 0.5 -0.25 1]\n [ 1 0 0]]");
        let u_text = format!("U =\n{u}");
        println!("{u_text}");
        assert_eq!(u_text, "U =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2.25]]");

        check_lu_permuted_slice(
            a.view().into_dim::<Ix2>(),
            pl.view().into_dim::<Ix2>(),
            u.view().into_dim::<Ix2>(),
            "permute_l",
        );
        // `P L` is the row permutation of the unpermuted `L`
        let unpermuted = rt::linalg::lu(&a);
        let p_idx = unpermuted.p.as_ref().unwrap().to_vec();
        let pl_expected = gather_rows(&unpermuted.l.view().into_dim::<Ix2>(), &p_idx);
        assert!(rt::allclose(&pl, &pl_expected, Some(1e-12)), "P L != L[P]");
        assert!(rt::allclose(
            &a,
            &rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device)),
            Some(1e-12)
        ));
    }

    #[test]
    fn doc_lu_stack_openblas() {
        // A0 = [[2, 0], [1, 2]] and A1 = [[2, 1], [4, 3]]
        let data = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];

        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row));
        let r_row = rt::linalg::lu(&a_row);
        let p_row = r_row.p.as_ref().unwrap();
        let p_text = format!("p =\n{p_row}");
        println!("{p_text}");
        assert_eq!(p_text, "p =\n[[ 0 1]\n [ 1 0]]");
        let l_text = format!("L =\n{}", r_row.l);
        println!("{l_text}");
        assert_eq!(l_text, "L =\n[[[ 1 0]\n  [ 0.5 1]]\n\n [[ 1 0]\n  [ 0.5 1]]]");
        let u_text = format!("U =\n{}", r_row.u);
        println!("{u_text}");
        assert_eq!(u_text, "U =\n[[[ 2 0]\n  [ 0 2]]\n\n [[ 4 3]\n  [ 0 -0.5]]]");
        let shapes_text = format!("shapes: {:?} {:?} {:?}", p_row.shape(), r_row.l.shape(), r_row.u.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "shapes: [2, 2] [2, 2, 2] [2, 2, 2]");

        check_lu_stack_row!(a_row, r_row.p.as_ref().unwrap(), r_row.l, r_row.u, "row stack");

        // under a column-major device the matrix axes come first: (M, N, batch)
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        // F-order data: A0 column-major [2, 1, 0, 2], A1 column-major [2, 4, 1, 3]
        let cdata = vec![2.0_f64, 1.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0];
        let a_col = rt::asarray((cdata, [2, 2, 2].f(), &col));
        let r_col = rt::linalg::lu(&a_col);
        let p_col = r_col.p.as_ref().unwrap();
        let cp_text = format!("p =\n{p_col}");
        println!("{cp_text}");
        assert_eq!(cp_text, "p =\n[[ 0 1]\n [ 1 0]]");
        let cl_text = format!("L =\n{}", r_col.l);
        println!("{cl_text}");
        assert_eq!(cl_text, "L =\n[[[ 1 1]\n  [ 0 0]]\n\n [[ 0.5 0.5]\n  [ 1 1]]]");
        let cu_text = format!("U =\n{}", r_col.u);
        println!("{cu_text}");
        assert_eq!(cu_text, "U =\n[[[ 2 4]\n  [ 0 3]]\n\n [[ 0 0]\n  [ 2 -0.5]]]");
        let cshapes_text = format!("shapes: {:?} {:?} {:?}", p_col.shape(), r_col.l.shape(), r_col.u.shape());
        println!("{cshapes_text}");
        assert_eq!(cshapes_text, "shapes: [2, 2] [2, 2, 2] [2, 2, 2]");

        check_lu_stack_col!(a_col, r_col.p.as_ref().unwrap(), r_col.l, r_col.u, "col stack");

        // `permute_l` on the column-major stack: p is None and L is `P L`
        let perm = rt::linalg::lu((&a_col, true));
        assert!(perm.p.is_none());
        assert_eq!(format!("{:?}", perm.l.shape()), "[2, 2, 2]");
        assert_eq!(format!("{:?}", perm.u.shape()), "[2, 2, 2]");
        for kk in 0..2 {
            let a_k = a_col.i((.., .., kk)).into_dim::<Ix2>();
            let p_k = r_col.p.as_ref().unwrap().i((.., kk)).to_vec();
            let l_k = r_col.l.i((.., .., kk)).into_dim::<Ix2>();
            let pl_expected = gather_rows(&l_k, &p_k);
            let pl_k = perm.l.i((.., .., kk)).into_dim::<Ix2>();
            let u_k = perm.u.i((.., .., kk)).into_dim::<Ix2>();
            assert!(rt::allclose(&pl_k, &pl_expected, Some(1e-12)), "col stack P L != L[P], batch {kk}");
            check_lu_permuted_slice(a_k, pl_k, u_k, &format!("col stack permute_l batch {kk}"));
        }
    }

    #[test]
    fn doc_lu_rectangular_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // tall 4x2: A = [[2, 0], [0, 2], [1, 1], [1, 0]]
        let tall = rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0, 0.0], [4, 2].c(), &device));
        let rtall = rt::linalg::lu(&tall);
        let p = rtall.p.as_ref().unwrap();
        let p_text = format!("tall p = {p}");
        println!("{p_text}");
        assert_eq!(p_text, "tall p = [ 0 1 2 3]");
        let l_text = format!("tall L =\n{}", rtall.l);
        println!("{l_text}");
        assert_eq!(l_text, "tall L =\n[[ 1 0]\n [ 0 1]\n [ 0.5 0.5]\n [ 0.5 0]]");
        let u_text = format!("tall U =\n{}", rtall.u);
        println!("{u_text}");
        assert_eq!(u_text, "tall U =\n[[ 2 0]\n [ 0 2]]");
        let shapes_text = format!("tall shapes: {:?} {:?} {:?}", p.shape(), rtall.l.shape(), rtall.u.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "tall shapes: [4] [4, 2] [2, 2]");
        check_lu_slice(
            tall.view().into_dim::<Ix2>(),
            &p.to_vec(),
            rtall.l.view().into_dim::<Ix2>(),
            rtall.u.view().into_dim::<Ix2>(),
            "tall",
        );

        // wide 2x4: A = [[2, 0, 1, 1], [1, 2, 1, 0]]
        let wide = rt::asarray((vec![2.0_f64, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.0], [2, 4].c(), &device));
        let rwide = rt::linalg::lu(&wide);
        let p = rwide.p.as_ref().unwrap();
        let p_text = format!("wide p = {p}");
        println!("{p_text}");
        assert_eq!(p_text, "wide p = [ 0 1]");
        let l_text = format!("wide L =\n{}", rwide.l);
        println!("{l_text}");
        assert_eq!(l_text, "wide L =\n[[ 1 0]\n [ 0.5 1]]");
        let u_text = format!("wide U =\n{}", rwide.u);
        println!("{u_text}");
        assert_eq!(u_text, "wide U =\n[[ 2 0 1 1]\n [ 0 2 0.5 -0.5]]");
        let shapes_text = format!("wide shapes: {:?} {:?} {:?}", p.shape(), rwide.l.shape(), rwide.u.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "wide shapes: [2] [2, 2] [2, 4]");
        check_lu_slice(
            wide.view().into_dim::<Ix2>(),
            &p.to_vec(),
            rwide.l.view().into_dim::<Ix2>(),
            rwide.u.view().into_dim::<Ix2>(),
            "wide",
        );

        // zero-size slices: p is the identity of `M`, L and U are empty
        for (m, n, p_expected, l_shape, u_shape) in [
            (0usize, 0usize, vec![], vec![0usize, 0], vec![0usize, 0]),
            (0, 4, vec![], vec![0, 0], vec![0, 4]),
            (3, 0, vec![0, 1, 2], vec![3, 0], vec![0, 0]),
        ] {
            let z: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([m, n], &device));
            let rz = rt::linalg::lu_f(&z).unwrap();
            let pz = rz.p.as_ref().unwrap();
            assert_eq!(pz.to_vec(), p_expected, "zero {m}x{n}: p");
            assert_eq!(pz.shape().as_slice(), [m], "zero {m}x{n}: p shape");
            assert_eq!(rz.l.shape().as_slice(), l_shape.as_slice(), "zero {m}x{n}: L shape");
            assert_eq!(rz.u.shape().as_slice(), u_shape.as_slice(), "zero {m}x{n}: U shape");
            assert_eq!(rz.l.size(), 0, "zero {m}x{n}: L must be empty");
            assert_eq!(rz.u.size(), 0, "zero {m}x{n}: U must be empty");
            println!("zero {m}x{n}: p = {pz}, L shape {:?}, U shape {:?}", rz.l.shape(), rz.u.shape());
        }
    }

    #[test]
    fn doc_lu_singular_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // rank-deficient `[[1, 2, 3], [2, 4, 6], [0, 1, 1]]`: not an error
        let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 1.0, 1.0], [3, 3].c(), &device));
        let result = rt::linalg::lu_f(&a).unwrap();
        let p = result.p.as_ref().unwrap();
        println!("singular p = {p}\nL =\n{}\nU =\n{}", result.l, result.u);
        check_lu_slice(
            a.view().into_dim::<Ix2>(),
            &p.to_vec(),
            result.l.view().into_dim::<Ix2>(),
            result.u.view().into_dim::<Ix2>(),
            "singular",
        );
        for i in 0..3 {
            for j in 0..3 {
                assert!(result.l[[i, j]].is_finite(), "singular L must be finite");
                assert!(result.u[[i, j]].is_finite(), "singular U must be finite");
            }
        }
        assert!(
            (0..3).any(|i| result.u[[i, i]] == 0.0),
            "a singular slice must expose an exactly-zero pivot on U's diagonal"
        );

        // tied pivot maxima: reconstruction must hold, but the pivot order is
        // not asserted (a backend may pick either row)
        let tie = rt::asarray((vec![1.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &device));
        let rtie = rt::linalg::lu(&tie);
        let p_tie = rtie.p.as_ref().unwrap();
        println!("tied-pivot p = {p_tie}\nL =\n{}\nU =\n{}", rtie.l, rtie.u);
        check_lu_slice(
            tie.view().into_dim::<Ix2>(),
            &p_tie.to_vec(),
            rtie.l.view().into_dim::<Ix2>(),
            rtie.u.view().into_dim::<Ix2>(),
            "tied pivot",
        );
        assert!(rtie.u[[1, 1]] == 0.0, "a singular 2x2 must expose a zero in U");

        // the all-zero matrix is singular too; any valid permutation reconstructs it
        let zero: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([2, 2], &device));
        let rzero = rt::linalg::lu_f(&zero).unwrap();
        assert!(rzero.p.is_some());
        let pz = rzero.p.as_ref().unwrap();
        println!("all-zero p = {pz}\nL =\n{}\nU =\n{}", rzero.l, rzero.u);
        check_lu_slice(
            zero.view().into_dim::<Ix2>(),
            &pz.to_vec(),
            rzero.l.view().into_dim::<Ix2>(),
            rzero.u.view().into_dim::<Ix2>(),
            "all-zero",
        );
    }

    #[test]
    fn doc_lu_ownership_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let data = vec![2.0_f64, 0.0, 1.0, 2.0];
        let a = rt::asarray((data.clone(), [2, 2].c(), &row));
        let expected = rt::linalg::lu(&a);
        let expected_a = rt::asarray((data.clone(), [2, 2].c(), &row));

        // read-only borrow and read-only view: input untouched, outputs fresh
        let r_ro = rt::linalg::lu(&a);
        let r_view = rt::linalg::lu(a.view());
        let ptr_a = a.storage().as_ptr();
        for r in [&r_ro, &r_view] {
            assert_eq!(r.p.as_ref().unwrap().to_vec(), expected.p.as_ref().unwrap().to_vec());
            assert!(rt::allclose(&r.l, &expected.l, Some(1e-12)));
            assert!(rt::allclose(&r.u, &expected.u, Some(1e-12)));
            assert_ne!(r.l.storage().as_ptr(), ptr_a, "a read-only `lu` output must not alias the input");
            assert_ne!(r.u.storage().as_ptr(), ptr_a, "a read-only `lu` output must not alias the input");
        }
        assert!(rt::allclose(&a, &expected_a, Some(1e-12)), "read-only input was modified");

        // mutable input in device order: destroyed into packed LU, outputs fresh
        let mut a_mut = a.to_owned();
        let ptr_mut = a_mut.storage().as_ptr();
        let r_mut = rt::linalg::lu(a_mut.view_mut());
        assert_ne!(r_mut.l.storage().as_ptr(), ptr_mut, "in-place `lu` outputs must be fresh");
        assert_ne!(r_mut.u.storage().as_ptr(), ptr_mut, "in-place `lu` outputs must be fresh");
        assert_eq!(r_mut.p.as_ref().unwrap().to_vec(), expected.p.as_ref().unwrap().to_vec());
        assert!(rt::allclose(&r_mut.l, &expected.l, Some(1e-12)));
        assert!(rt::allclose(&r_mut.u, &expected.u, Some(1e-12)));
        println!("mutable input after `lu` (packed LU, scratch):\n{a_mut}");
        assert!(rt::allclose(&a_mut, &rt::asarray((vec![2.0_f64, 0.0, 0.5, 2.0], [2, 2].c(), &row)), Some(1e-12)));

        // off-order mutable input: left untouched, outputs fresh
        let mut off = rt::asarray((vec![2.0_f64, 4.0, 1.0, 3.0], [2, 2].f(), &row));
        let off_a1 = rt::asarray((vec![2.0_f64, 1.0, 4.0, 3.0], [2, 2].c(), &row));
        let expected_a1 = rt::linalg::lu(&off_a1);
        let ptr_off = off.storage().as_ptr();
        let r_off = rt::linalg::lu(off.view_mut());
        assert_ne!(r_off.l.storage().as_ptr(), ptr_off, "off-order `lu` outputs must be fresh");
        assert_ne!(r_off.u.storage().as_ptr(), ptr_off, "off-order `lu` outputs must be fresh");
        println!("off-order mutable input after `lu`:\n{off}");
        let off_text = format!("{off}");
        assert_eq!(off_text, "[[ 2 1]\n [ 4 3]]");
        assert_eq!(r_off.p.as_ref().unwrap().to_vec(), expected_a1.p.as_ref().unwrap().to_vec());
        assert!(rt::allclose(&r_off.l, &expected_a1.l, Some(1e-12)));
        assert!(rt::allclose(&r_off.u, &expected_a1.u, Some(1e-12)));

        // owned input: consumed as scratch, outputs fresh and independent
        let a_owned = a.to_owned();
        let ptr_owned = a_owned.storage().as_ptr();
        let r_owned = rt::linalg::lu(a_owned);
        assert_ne!(r_owned.l.storage().as_ptr(), ptr_owned, "owned `lu` outputs must be fresh");
        assert_ne!(r_owned.u.storage().as_ptr(), ptr_owned, "owned `lu` outputs must be fresh");
        assert_eq!(r_owned.p.as_ref().unwrap().to_vec(), expected.p.as_ref().unwrap().to_vec());
        assert!(rt::allclose(&r_owned.l, &expected.l, Some(1e-12)));
        assert!(rt::allclose(&r_owned.u, &expected.u, Some(1e-12)));

        // the `(a, permute_l)` overload accepts the same ownership kinds
        let r_owned_perm = rt::linalg::lu((a.to_owned(), true));
        assert!(r_owned_perm.p.is_none());
        assert!(rt::allclose(&(r_owned_perm.l.view() % r_owned_perm.u.view()), &a, Some(1e-12)));
        let mut a_mut_perm = a.to_owned();
        let r_mut_perm = rt::linalg::lu((a_mut_perm.view_mut(), true));
        assert!(r_mut_perm.p.is_none());
        assert!(rt::allclose(&(r_mut_perm.l.view() % r_mut_perm.u.view()), &a, Some(1e-12)));
        assert!(rt::allclose(&a_mut_perm, &rt::asarray((vec![2.0_f64, 0.0, 0.5, 2.0], [2, 2].c(), &row)), Some(1e-12)));
        let r_ro_perm = rt::linalg::lu((&a, true));
        assert!(r_ro_perm.p.is_none());
        assert!(rt::allclose(&a, &expected_a, Some(1e-12)));

        // fallible anchor agrees with the panic anchor on success
        let r_f = rt::linalg::lu_f(&a).unwrap();
        assert!(rt::allclose(&r_f.l, &expected.l, Some(1e-12)));
        assert!(rt::allclose(&r_f.u, &expected.u, Some(1e-12)));
    }

    #[test]
    fn doc_lu_conversions_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));

        // generic `From<LuResult<P, L, U>> for (P, L, U)`: p stays an `Option`
        let factors = rt::linalg::lu(&a);
        let (p_opt, l, u): (
            Option<Tensor<usize, DeviceOpenBLAS, IxD>>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
        ) = factors.into();
        let p_opt = p_opt.expect("unpermuted factors carry `p`");
        assert_eq!(p_opt.to_vec(), vec![0, 1]);
        assert_eq!(format!("{l}"), "[[ 1 0]\n [ 0.5 1]]");
        assert_eq!(format!("{u}"), "[[ 2 0]\n [ 0 2]]");

        // public fields and `From<(P, L, U)>` build the result back
        let rebuilt: LuResult<
            Option<Tensor<usize, DeviceOpenBLAS, IxD>>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
        > = LuResult::from((Some(p_opt), l, u));
        assert!(rebuilt.p.is_some());

        // specialized `From<LuResult<Option<P>, L, U>> for (P, L, U)` unwraps `Some`
        let (p, l, u): (
            Tensor<usize, DeviceOpenBLAS, IxD>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
        ) = rebuilt.into();
        assert_eq!(p.to_vec(), vec![0, 1]);
        assert_eq!(format!("{l}"), "[[ 1 0]\n [ 0.5 1]]");
        assert_eq!(format!("{u}"), "[[ 2 0]\n [ 0 2]]");

        // generic conversion accepts the permuted (`p = None`) factors
        let permuted = rt::linalg::lu((&a, true));
        let (p_none, pl, u): (
            Option<Tensor<usize, DeviceOpenBLAS, IxD>>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
        ) = permuted.into();
        assert!(p_none.is_none());
        assert_eq!(format!("{pl}"), "[[ 1 0]\n [ 0.5 1]]");
        assert_eq!(format!("{u}"), "[[ 2 0]\n [ 0 2]]");
        let rebuilt_none: LuResult<
            Option<Tensor<usize, DeviceOpenBLAS, IxD>>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
            Tensor<f64, DeviceOpenBLAS, IxD>,
        > = LuResult::from((p_none, pl, u));
        assert!(rebuilt_none.p.is_none());

        // specialized conversion to `(L, U)` is the permuted form
        let permuted = rt::linalg::lu((&a, true));
        let (pl, u): (Tensor<f64, DeviceOpenBLAS, IxD>, Tensor<f64, DeviceOpenBLAS, IxD>) = permuted.into();
        assert_eq!(format!("{pl}"), "[[ 1 0]\n [ 0.5 1]]");
        assert_eq!(format!("{u}"), "[[ 2 0]\n [ 0 2]]");

        // specialized conversion to `(P, L, U)` panics when `p` is `None`
        let permuted = rt::linalg::lu((&a, true));
        let msg = panic_message(move || {
            let _: (
                Tensor<usize, DeviceOpenBLAS, IxD>,
                Tensor<f64, DeviceOpenBLAS, IxD>,
                Tensor<f64, DeviceOpenBLAS, IxD>,
            ) = permuted.into();
        });
        println!("(P, L, U) on permuted factors panics: {msg}");
        assert_eq!(msg, "LuResult: the factors are permuted (permute_l); convert to (L, U) instead");

        // specialized conversion to `(L, U)` panics when `p` is `Some`
        let unpermuted = rt::linalg::lu(&a);
        let msg = panic_message(move || {
            let _: (Tensor<f64, DeviceOpenBLAS, IxD>, Tensor<f64, DeviceOpenBLAS, IxD>) = unpermuted.into();
        });
        println!("(L, U) on unpermuted factors panics: {msg}");
        assert_eq!(msg, "LuResult: the factors are not permuted; convert to (P, L, U) instead");
    }

    #[test]
    fn doc_lu_failures_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // fewer than two axes: `InvalidLayout`, independent of ownership or `permute_l`
        let vd: Tensor<f64, DeviceOpenBLAS, IxD> = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::lu_f(&vd).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D dynamic read-only");
        let err = rt::linalg::lu_f(vd.view()).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D dynamic view");
        let err = rt::linalg::lu_f((&vd, true)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D dynamic read-only, permute_l");

        let v1: Tensor<f64, DeviceOpenBLAS, Ix1> =
            rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device)).into_dim::<Ix1>();
        let err = rt::linalg::lu_f(v1.view()).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D static read-only");
        let err = rt::linalg::lu_f(v1.to_owned()).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D static owned");
        let err = rt::linalg::lu_f((v1.to_owned(), true)).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D static owned, permute_l");

        // success path of the fallible anchor
        let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
        let ok = rt::linalg::lu_f(&a).unwrap();
        let anchor = rt::linalg::lu(&a);
        assert_eq!(ok.p.as_ref().unwrap().to_vec(), anchor.p.as_ref().unwrap().to_vec());
        assert!(rt::allclose(&ok.l, &anchor.l, Some(1e-12)));
        assert!(rt::allclose(&ok.u, &anchor.u, Some(1e-12)));
    }

    #[test]
    fn doc_lu_typed_dims_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);

        // 2-D static input: p is `Ix1`, L and U are `Ix2`
        let a: Tensor<f64, DeviceOpenBLAS, Ix2> =
            rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &row)).into_dim::<Ix2>();
        let result = rt::linalg::lu(&a);
        let (p, l, u): (
            Tensor<usize, DeviceOpenBLAS, Ix1>,
            Tensor<f64, DeviceOpenBLAS, Ix2>,
            Tensor<f64, DeviceOpenBLAS, Ix2>,
        ) = result.into();
        assert_eq!(p.to_vec(), vec![0, 1]);
        assert_eq!(format!("{:?} {:?} {:?}", p.shape(), l.shape(), u.shape()), "[2] [2, 2] [2, 2]");
        assert_eq!(format!("{l}"), "[[ 1 0]\n [ 0.5 1]]");
        assert_eq!(format!("{u}"), "[[ 2 0]\n [ 0 2]]");

        // 3-D static stack: p is `Ix2`, L and U are `Ix3`
        let a3: Tensor<f64, DeviceOpenBLAS, Ix3> =
            rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0], [2, 2, 2].c(), &row)).into_dim::<Ix3>();
        let result3 = rt::linalg::lu(&a3);
        assert_eq!(format!("{:?}", result3.p.as_ref().unwrap().shape()), "[2, 2]");
        assert_eq!(format!("{:?} {:?}", result3.l.shape(), result3.u.shape()), "[2, 2, 2] [2, 2, 2]");
        check_lu_stack_row!(a3, result3.p.as_ref().unwrap(), result3.l, result3.u, "typed row stack");

        // `(a, permute_l)` keeps the same shape typing; `p` is `None`
        let permuted = rt::linalg::lu((a.view(), true));
        assert!(permuted.p.is_none());
        assert_eq!(format!("{:?} {:?}", permuted.l.shape(), permuted.u.shape()), "[2, 2] [2, 2]");
        let permuted_owned = rt::linalg::lu((a3.to_owned(), true));
        assert!(permuted_owned.p.is_none());
        assert_eq!(format!("{:?} {:?}", permuted_owned.l.shape(), permuted_owned.u.shape()), "[2, 2, 2] [2, 2, 2]");
    }

    #[test]
    fn doc_lu_paired_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        // shape [2, 2, 3] is two 2x3 matrices under RowMajor ...
        let row_data = vec![2.0_f64, 0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0];
        // ... and three 2x2 matrices under ColMajor
        let col_data = vec![2.0_f64, 0.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0, 1.0, 0.0, 1.0, 1.0];
        let a_row = rt::asarray((row_data, [2, 2, 3].c(), &row_device));
        let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
        let f_row = rt::linalg::lu(&a_row);
        let f_col = rt::linalg::lu(&a_col);
        let text = format!("{:?} {:?}", f_row.p.as_ref().unwrap().shape(), f_col.p.as_ref().unwrap().shape());
        println!("{text}");
        assert_eq!(text, "[2, 2] [2, 3]");
        assert_eq!(format!("{:?} {:?}", f_row.l.shape(), f_row.u.shape()), "[2, 2, 2] [2, 2, 3]");
        assert_eq!(format!("{:?} {:?}", f_col.l.shape(), f_col.u.shape()), "[2, 2, 3] [2, 2, 3]");
    }
}
