//! `doc_draft` twins for the `lu_factor` anchor docstring (`src/docs/lu_factor.md`).
//!
//! `lu_factor` is implemented for the CPU BLAS devices (`DeviceBLAS`, e.g.
//! `DeviceOpenBLAS`) and for CUDA/HIP; `DeviceFaer` has no `lu_factor`
//! implementation, so calling it on the Faer device is a compile error rather
//! than a runtime error. The tests below use row-major and column-major
//! `DeviceOpenBLAS`.
//!
//! Every displayed output of the docstring originates here: the tests print
//! the value and assert the exact `Display`/`Debug` string, so a pasted
//! docstring line cannot drift from a real run.

use rstsr::prelude::linalg::LuFactorResult;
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

/// `f64` 2-D tensor on OpenBLAS with static dims.
type OpenF64Ix2 = Tensor<f64, DeviceOpenBLAS, Ix2>;

/// Unpack a packed `(M, N)` factor buffer and `min(M, N)` 0-based pivots into
/// `(p, L, U)`: `piv` swaps applied in reverse to `0..M` give `p`.
fn unpack_packed(
    packed: &TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    piv: &[usize],
) -> (Vec<usize>, OpenF64Ix2, OpenF64Ix2) {
    let (m, n) = (packed.shape()[0], packed.shape()[1]);
    let k = m.min(n);
    let mut p: Vec<usize> = (0..m).collect();
    for i in (0..k).rev() {
        p.swap(i, piv[i]);
    }
    let mut l: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros(([m, k], packed.device())).into_dim::<Ix2>();
    let mut u: Tensor<f64, DeviceOpenBLAS, Ix2> = rt::zeros(([k, n], packed.device())).into_dim::<Ix2>();
    for i in 0..m {
        for j in 0..k {
            if i == j {
                l[[i, j]] = 1.0;
            } else if i > j {
                l[[i, j]] = packed[[i, j]];
            }
        }
    }
    for i in 0..k {
        for j in 0..n {
            if j >= i {
                u[[i, j]] = packed[[i, j]];
            }
        }
    }
    (p, l, u)
}

/// One 2-D packed factor slice: shapes, 0-based pivots `piv[i] in i..M`, unit
/// lower `L`, upper `U`, and `A == L[P] @ U` within `1e-12`.
fn check_lu_factor_slice(
    a: TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    packed: TensorView<'_, f64, DeviceOpenBLAS, Ix2>,
    piv: &[usize],
    tag: &str,
) {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let k = m.min(n);
    assert_eq!(packed.shape().as_slice(), [m, n], "{tag}: packed shape");
    assert_eq!(piv.len(), k, "{tag}: piv length must be min(M, N)");
    for (i, &row) in piv.iter().enumerate() {
        assert!(row >= i && row < m, "{tag}: piv[{i}] = {row} is outside {i}..{m}");
    }
    let (p, l, u) = unpack_packed(&packed, piv);
    let mut sorted = p.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..m).collect::<Vec<_>>(), "{tag}: piv does not imply a permutation");

    for i in 0..k {
        assert_eq!(l[[i, i]], 1.0, "{tag}: L must be unit lower triangular");
        for j in (i + 1)..k {
            assert_eq!(l[[i, j]], 0.0, "{tag}: L must be lower triangular");
        }
        for j in 0..i {
            assert_eq!(u[[i, j]], 0.0, "{tag}: U must be upper triangular");
        }
    }
    let prod = rt::matmul(gather_rows(&l.view(), &p).view(), u.view());
    assert_eq!(prod.shape().as_slice(), a.shape().as_slice(), "{tag}: product shape");
    assert!(rt::allclose(&prod, &a, Some(1e-12)), "{tag}: A != L[P] U\nA:\n{a}\nproduct:\n{prod}");
}

macro_rules! assert_invalid_layout {
    ($err:expr, $tag:expr) => {{
        let err = $err;
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{}: expected InvalidLayout, got {err}", $tag);
        println!("{}: {err}", $tag);
    }};
}

/// Check a row-major stack (`(batch, M, N)`) slice by slice.
macro_rules! check_lu_factor_stack_row {
    ($a:expr, $packed:expr, $piv:expr, $tag:expr) => {{
        let a = &$a;
        let packed = &$packed;
        let piv = &$piv;
        let batch = a.shape()[0];
        let (m, n) = (a.shape()[1], a.shape()[2]);
        let k = m.min(n);
        assert_eq!(packed.shape().as_slice(), [batch, m, n], "{}: packed shape", $tag);
        assert_eq!(piv.shape().as_slice(), [batch, k], "{}: piv shape", $tag);
        for kk in 0..batch {
            check_lu_factor_slice(
                a.i((kk, .., ..)).into_dim::<Ix2>(),
                packed.i((kk, .., ..)).into_dim::<Ix2>(),
                &piv.i((kk, ..)).to_vec(),
                &format!("{} batch {kk}", $tag),
            );
        }
    }};
}

/// Check a column-major stack (`(M, N, batch)`) slice by slice.
macro_rules! check_lu_factor_stack_col {
    ($a:expr, $packed:expr, $piv:expr, $tag:expr) => {{
        let a = &$a;
        let packed = &$packed;
        let piv = &$piv;
        let batch = a.shape()[2];
        let (m, n) = (a.shape()[0], a.shape()[1]);
        let k = m.min(n);
        assert_eq!(packed.shape().as_slice(), [m, n, batch], "{}: packed shape", $tag);
        assert_eq!(piv.shape().as_slice(), [k, batch], "{}: piv shape", $tag);
        for kk in 0..batch {
            check_lu_factor_slice(
                a.i((.., .., kk)).into_dim::<Ix2>(),
                packed.i((.., .., kk)).into_dim::<Ix2>(),
                &piv.i((.., kk)).to_vec(),
                &format!("{} batch {kk}", $tag),
            );
        }
    }};
}

mod doc_lu_factor {
    use super::*;

    #[test]
    fn doc_lu_factor_primary_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // `[[0, 2, 1], [1, 0, 2], [2, 1, 0]]`: maxima force pivots 2, 2, 2 (0-based)
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));

        let result = rt::linalg::lu_factor(&a);
        let lu_text = format!("lu =\n{}", result.lu);
        println!("{lu_text}");
        assert_eq!(lu_text, "lu =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0.5 -0.25 2.25]]");
        let piv_text = format!("piv = {}", result.piv);
        println!("{piv_text}");
        assert_eq!(piv_text, "piv = [ 2 2 2]");
        let shapes_text = format!("shapes: {:?} {:?}", result.lu.shape(), result.piv.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "shapes: [3, 3] [3]");

        check_lu_factor_slice(
            a.view().into_dim::<Ix2>(),
            result.lu.view().into_dim::<Ix2>(),
            &result.piv.to_vec(),
            "primary",
        );
        // the fallible anchor returns the same factors; the read-only input is untouched
        let result_f = rt::linalg::lu_factor_f(&a).unwrap();
        assert_eq!(format!("{}", result_f.lu), format!("{}", result.lu));
        assert_eq!(result_f.piv.to_vec(), result.piv.to_vec());
        let expected = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
        assert!(rt::allclose(&a, &expected, Some(1e-12)), "read-only input was modified");
    }

    #[test]
    fn doc_lu_factor_stack_openblas() {
        // A0 = [[2, 0], [1, 2]] and A1 = [[2, 1], [4, 3]]
        let data = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];

        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row));
        let r_row = rt::linalg::lu_factor(&a_row);
        let lu_text = format!("lu =\n{}", r_row.lu);
        println!("{lu_text}");
        assert_eq!(lu_text, "lu =\n[[[ 2 0]\n  [ 0.5 2]]\n\n [[ 4 3]\n  [ 0.5 -0.5]]]");
        let piv_text = format!("piv =\n{}", r_row.piv);
        println!("{piv_text}");
        assert_eq!(piv_text, "piv =\n[[ 0 1]\n [ 1 1]]");
        let shapes_text = format!("shapes: {:?} {:?}", r_row.lu.shape(), r_row.piv.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "shapes: [2, 2, 2] [2, 2]");
        check_lu_factor_stack_row!(a_row, r_row.lu, r_row.piv, "row stack");

        // under a column-major device the matrix axes come first: (M, N, batch)
        let mut col = DeviceOpenBLAS::default();
        col.set_default_order(ColMajor);
        let cdata = vec![2.0_f64, 1.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0];
        let a_col = rt::asarray((cdata, [2, 2, 2].f(), &col));
        let r_col = rt::linalg::lu_factor(&a_col);
        let lu_text = format!("lu =\n{}", r_col.lu);
        println!("{lu_text}");
        assert_eq!(lu_text, "lu =\n[[[ 2 4]\n  [ 0 3]]\n\n [[ 0.5 0.5]\n  [ 2 -0.5]]]");
        let piv_text = format!("piv =\n{}", r_col.piv);
        println!("{piv_text}");
        assert_eq!(piv_text, "piv =\n[[ 0 1]\n [ 1 1]]");
        let shapes_text = format!("shapes: {:?} {:?}", r_col.lu.shape(), r_col.piv.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "shapes: [2, 2, 2] [2, 2]");
        check_lu_factor_stack_col!(a_col, r_col.lu, r_col.piv, "col stack");
    }

    #[test]
    fn doc_lu_factor_rectangular_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // tall 4x2: A = [[2, 0], [0, 2], [1, 1], [1, 0]]
        let tall = rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0, 0.0], [4, 2].c(), &device));
        let rtall = rt::linalg::lu_factor(&tall);
        let lu_text = format!("tall lu =\n{}", rtall.lu);
        println!("{lu_text}");
        assert_eq!(lu_text, "tall lu =\n[[ 2 0]\n [ 0 2]\n [ 0.5 0.5]\n [ 0.5 0]]");
        let piv_text = format!("tall piv = {}", rtall.piv);
        println!("{piv_text}");
        assert_eq!(piv_text, "tall piv = [ 0 1]");
        let shapes_text = format!("tall shapes: {:?} {:?}", rtall.lu.shape(), rtall.piv.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "tall shapes: [4, 2] [2]");
        check_lu_factor_slice(
            tall.view().into_dim::<Ix2>(),
            rtall.lu.view().into_dim::<Ix2>(),
            &rtall.piv.to_vec(),
            "tall",
        );

        // wide 2x4: A = [[2, 0, 1, 1], [1, 2, 1, 0]]
        let wide = rt::asarray((vec![2.0_f64, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.0], [2, 4].c(), &device));
        let rwide = rt::linalg::lu_factor(&wide);
        let lu_text = format!("wide lu =\n{}", rwide.lu);
        println!("{lu_text}");
        assert_eq!(lu_text, "wide lu =\n[[ 2 0 1 1]\n [ 0.5 2 0.5 -0.5]]");
        let piv_text = format!("wide piv = {}", rwide.piv);
        println!("{piv_text}");
        assert_eq!(piv_text, "wide piv = [ 0 1]");
        let shapes_text = format!("wide shapes: {:?} {:?}", rwide.lu.shape(), rwide.piv.shape());
        println!("{shapes_text}");
        assert_eq!(shapes_text, "wide shapes: [2, 4] [2]");
        check_lu_factor_slice(
            wide.view().into_dim::<Ix2>(),
            rwide.lu.view().into_dim::<Ix2>(),
            &rwide.piv.to_vec(),
            "wide",
        );

        // zero-size slices: empty `lu` and empty `piv` (length min(M, N) = 0)
        for (m, n) in [(0usize, 0usize), (0, 4), (3, 0)] {
            let z: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([m, n], &device));
            let rz = rt::linalg::lu_factor(&z);
            assert_eq!(rz.lu.shape().as_slice(), [m, n], "zero {m}x{n}: lu shape");
            assert_eq!(rz.piv.shape().as_slice(), [0], "zero {m}x{n}: piv shape");
            assert_eq!(rz.lu.size(), 0, "zero {m}x{n}: lu must be empty");
            assert!(rz.piv.to_vec().is_empty(), "zero {m}x{n}: piv must be empty");
            println!("zero {m}x{n}: lu shape {:?}, piv shape {:?}", rz.lu.shape(), rz.piv.shape());
        }
    }

    #[test]
    fn doc_lu_factor_singular_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // rank-deficient `[[1, 2, 3], [2, 4, 6], [0, 1, 1]]`: not an error
        let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 1.0, 1.0], [3, 3].c(), &device));
        let result = rt::linalg::lu_factor_f(&a).unwrap();
        println!("singular lu =\n{}\npiv = {}", result.lu, result.piv);
        check_lu_factor_slice(
            a.view().into_dim::<Ix2>(),
            result.lu.view().into_dim::<Ix2>(),
            &result.piv.to_vec(),
            "singular",
        );
        for i in 0..3 {
            for j in 0..3 {
                assert!(result.lu[[i, j]].is_finite(), "singular factors must be finite");
            }
        }
        assert!(
            (0..3).any(|i| result.lu[[i, i]] == 0.0),
            "a singular slice must expose an exactly-zero pivot on `lu`'s diagonal"
        );

        // tied pivot maxima: reconstruction must hold, but the pivot order is
        // not asserted (a backend may pick either row)
        let tie = rt::asarray((vec![1.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &device));
        let rtie = rt::linalg::lu_factor(&tie);
        println!("tied-pivot lu =\n{}\npiv = {}", rtie.lu, rtie.piv);
        check_lu_factor_slice(
            tie.view().into_dim::<Ix2>(),
            rtie.lu.view().into_dim::<Ix2>(),
            &rtie.piv.to_vec(),
            "tied pivot",
        );
        assert!(rtie.lu[[0, 0]] == 1.0 && rtie.lu[[1, 1]] == 0.0, "tied-pivot singular factors");

        // the all-zero matrix is singular too; any valid pivot sequence reconstructs it
        let zero: Tensor<f64, DeviceOpenBLAS, IxD> = rt::zeros(([2, 2], &device));
        let rzero = rt::linalg::lu_factor_f(&zero).unwrap();
        println!("all-zero lu =\n{}\npiv = {}", rzero.lu, rzero.piv);
        check_lu_factor_slice(
            zero.view().into_dim::<Ix2>(),
            rzero.lu.view().into_dim::<Ix2>(),
            &rzero.piv.to_vec(),
            "all-zero",
        );
    }

    #[test]
    fn doc_lu_factor_ownership_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);
        // A1 = [[2, 1], [4, 3]], packed [[4, 3], [0.5, -0.5]], piv [1, 1]
        let data = vec![2.0_f64, 1.0, 4.0, 3.0];
        let a = rt::asarray((data.clone(), [2, 2].c(), &row));
        let expected = rt::linalg::lu_factor(&a);
        let expected_lu = "[[ 4 3]\n [ 0.5 -0.5]]";

        // read-only borrow and read-only view: input untouched, fresh `lu` output
        let r_ro = rt::linalg::lu_factor(&a);
        let r_view = rt::linalg::lu_factor(a.view());
        for r in [&r_ro, &r_view] {
            assert_eq!(format!("{}", r.lu), expected_lu);
            assert_eq!(r.piv.to_vec(), vec![1, 1]);
            assert_ne!(
                r.lu.storage().as_ptr(),
                a.storage().as_ptr(),
                "a read-only `lu_factor` output must not alias the input"
            );
        }
        assert_eq!(format!("{a}"), "[[ 2 1]\n [ 4 3]]", "read-only input was modified");

        // mutable input in device order: factored in place, result aliases the input
        let mut a_mut = a.to_owned();
        let ptr_mut = a_mut.storage().as_ptr();
        {
            let r_mut = rt::linalg::lu_factor(a_mut.view_mut());
            assert_eq!(r_mut.lu.storage().as_ptr(), ptr_mut, "mutable `lu_factor` must alias the input");
            assert_eq!(format!("{}", r_mut.lu), expected_lu);
            assert_eq!(r_mut.piv.to_vec(), vec![1, 1]);
        }
        println!("mutable input after `lu_factor`:\n{a_mut}");
        assert_eq!(format!("{a_mut}"), expected_lu, "mutable input must hold the packed factors");

        // off-order mutable input: factored from a work buffer and written back
        let mut off = rt::asarray((vec![2.0_f64, 4.0, 1.0, 3.0], [2, 2].f(), &row));
        let ptr_off = off.storage().as_ptr();
        {
            let r_off = rt::linalg::lu_factor(off.view_mut());
            assert_eq!(r_off.lu.storage().as_ptr(), ptr_off, "off-order mutable `lu_factor` must alias the input");
            assert_eq!(format!("{}", r_off.lu), expected_lu);
            assert_eq!(r_off.piv.to_vec(), vec![1, 1]);
        }
        println!("off-order mutable input after `lu_factor`:\n{off}");
        assert_eq!(format!("{off}"), expected_lu, "off-order mutable input must be written back");

        // owned input: consumed as scratch, result aliases the input buffer
        let a_owned = a.to_owned();
        let ptr_owned = a_owned.storage().as_ptr();
        let r_owned = rt::linalg::lu_factor(a_owned);
        assert_eq!(r_owned.lu.storage().as_ptr(), ptr_owned, "owned `lu_factor` must alias the input");
        assert_eq!(format!("{}", r_owned.lu), expected_lu);
        assert_eq!(r_owned.piv.to_vec(), vec![1, 1]);

        // a strided read-only view (leading dimension covers the gap) is fine
        let big = rt::asarray((
            vec![2.0_f64, 1.0, 0.0, 0.0, 4.0, 3.0, 0.0, 0.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
            [4, 4].c(),
            &row,
        ));
        let block = big.i((0..2, 0..2));
        let r_block = rt::linalg::lu_factor(block);
        assert_eq!(format!("{}", r_block.lu), expected_lu);
        assert_eq!(r_block.piv.to_vec(), vec![1, 1]);
        assert_ne!(r_block.lu.storage().as_ptr(), big.storage().as_ptr());

        // the same strided block through a mutable view is factored in place
        let mut big_mut = big.to_owned();
        let ptr_big = big_mut.storage().as_ptr();
        {
            let r_block_mut = rt::linalg::lu_factor(big_mut.i_mut((0..2, 0..2)));
            assert_eq!(r_block_mut.lu.storage().as_ptr(), ptr_big);
            assert_eq!(format!("{}", r_block_mut.lu), expected_lu);
        }
        println!("strided mutable input after `lu_factor`:\n{big_mut}");
        assert_eq!(format!("{:?}", big_mut.i((0..2, 0..2)).shape()), "[2, 2]");
        assert!(rt::allclose(
            big_mut.i((0..2, 0..2)),
            rt::asarray((vec![4.0_f64, 3.0, 0.5, -0.5], [2, 2].c(), &row)),
            Some(1e-12)
        ));
        assert_eq!(big_mut[[0, 2]], 0.0);
        assert_eq!(big_mut[[2, 0]], 9.0);

        // fallible anchor agrees on the read-only path
        let r_f = rt::linalg::lu_factor_f(&a).unwrap();
        assert_eq!(format!("{}", r_f.lu), format!("{}", expected.lu));
        assert_eq!(r_f.piv.to_vec(), expected.piv.to_vec());
    }

    #[test]
    fn doc_lu_factor_conversions_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        let a = rt::asarray((vec![2.0_f64, 1.0, 4.0, 3.0], [2, 2].c(), &device));

        // dynamic tuple conversion in both directions
        let result = rt::linalg::lu_factor(&a);
        let (lu, piv): (Tensor<f64, DeviceOpenBLAS, IxD>, Tensor<usize, DeviceOpenBLAS, IxD>) = result.into();
        assert_eq!(format!("{lu}"), "[[ 4 3]\n [ 0.5 -0.5]]");
        assert_eq!(piv.to_vec(), vec![1, 1]);
        let rebuilt = LuFactorResult::from((lu, piv));
        assert_eq!(format!("{}", rebuilt.lu), "[[ 4 3]\n [ 0.5 -0.5]]");
        assert_eq!(rebuilt.piv.to_vec(), vec![1, 1]);
        // fields are public
        let literal = LuFactorResult { lu: rebuilt.lu.clone(), piv: rebuilt.piv.clone() };
        assert_eq!(format!("{}", literal.lu), format!("{}", rebuilt.lu));

        // static-dimension tuple conversion: `Ix2` / `Ix1`
        let at: Tensor<f64, DeviceOpenBLAS, Ix2> =
            rt::asarray((vec![2.0_f64, 1.0, 4.0, 3.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let result_t = rt::linalg::lu_factor(&at);
        let (lu_t, piv_t): (Tensor<f64, DeviceOpenBLAS, Ix2>, Tensor<usize, DeviceOpenBLAS, Ix1>) = result_t.into();
        assert_eq!(format!("{:?} {:?}", lu_t.shape(), piv_t.shape()), "[2, 2] [2]");
        assert_eq!(piv_t.to_vec(), vec![1, 1]);
        let rebuilt_t = LuFactorResult::from((lu_t, piv_t));
        assert_eq!(format!("{:?} {:?}", rebuilt_t.lu.shape(), rebuilt_t.piv.shape()), "[2, 2] [2]");

        // stack conversion: `Ix3` / `Ix2`
        let a3: Tensor<f64, DeviceOpenBLAS, Ix3> =
            rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0], [2, 2, 2].c(), &device)).into_dim::<Ix3>();
        let result3 = rt::linalg::lu_factor(&a3);
        let (lu3, piv3): (Tensor<f64, DeviceOpenBLAS, Ix3>, Tensor<usize, DeviceOpenBLAS, Ix2>) = result3.into();
        assert_eq!(format!("{:?} {:?}", lu3.shape(), piv3.shape()), "[2, 2, 2] [2, 2]");
        assert_eq!(format!("{}", piv3), "[[ 0 1]\n [ 1 1]]");
        let rebuilt3 = LuFactorResult::from((lu3, piv3));
        assert_eq!(format!("{:?} {:?}", rebuilt3.lu.shape(), rebuilt3.piv.shape()), "[2, 2, 2] [2, 2]");
    }

    #[test]
    fn doc_lu_factor_failures_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);

        // fewer than two axes: `InvalidLayout`, independent of ownership
        let vd: Tensor<f64, DeviceOpenBLAS, IxD> = rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device));
        let err = rt::linalg::lu_factor_f(&vd).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D dynamic read-only");
        let err = rt::linalg::lu_factor_f(vd.view()).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D dynamic view");
        let v1: Tensor<f64, DeviceOpenBLAS, Ix1> =
            rt::asarray((vec![1.0_f64, 2.0, 3.0], [3].c(), &device)).into_dim::<Ix1>();
        let err = rt::linalg::lu_factor_f(v1.view()).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D static read-only");
        let err = rt::linalg::lu_factor_f(v1.to_owned()).map(|_| ()).unwrap_err();
        assert_invalid_layout!(err, "1-D static owned");

        // success path of the fallible anchor
        let a = rt::asarray((vec![2.0_f64, 1.0, 4.0, 3.0], [2, 2].c(), &device));
        let ok = rt::linalg::lu_factor_f(&a).unwrap();
        let anchor = rt::linalg::lu_factor(&a);
        assert_eq!(format!("{}", ok.lu), format!("{}", anchor.lu));
        assert_eq!(ok.piv.to_vec(), anchor.piv.to_vec());
    }

    #[test]
    fn doc_lu_factor_relations_openblas() {
        let mut device = DeviceOpenBLAS::default();
        device.set_default_order(RowMajor);
        // A3 = [[0, 2, 1], [1, 0, 2], [2, 1, 0]]
        let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
        let packed = rt::linalg::lu_factor(&a);
        let explicit = rt::linalg::lu(&a);
        let (p, l, u) = unpack_packed(&packed.lu.view().into_dim::<Ix2>(), &packed.piv.to_vec());
        assert_eq!(p, explicit.p.as_ref().unwrap().to_vec(), "piv implies the same p as `lu`");
        assert!(rt::allclose(&l, &explicit.l, Some(1e-12)), "packed L differs from `lu` L");
        assert!(rt::allclose(&u, &explicit.u, Some(1e-12)), "packed U differs from `lu` U");

        // row-major stack: each slice agrees with `lu` on p, L and U
        let data = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];
        let a_row = rt::asarray((data, [2, 2, 2].c(), &device));
        let packed_row = rt::linalg::lu_factor(&a_row);
        let explicit_row = rt::linalg::lu(&a_row);
        for kk in 0..2 {
            let (p, l, u) =
                unpack_packed(&packed_row.lu.i((kk, .., ..)).into_dim::<Ix2>(), &packed_row.piv.i((kk, ..)).to_vec());
            let p_lu = explicit_row.p.as_ref().unwrap().i((kk, ..)).to_vec();
            assert_eq!(p, p_lu, "stack piv implies p, batch {kk}");
            assert!(rt::allclose(&l, explicit_row.l.i((kk, .., ..)), Some(1e-12)));
            assert!(rt::allclose(&u, explicit_row.u.i((kk, .., ..)), Some(1e-12)));
        }
        assert_eq!(format!("{}", packed_row.piv), "[[ 0 1]\n [ 1 1]]");
    }

    #[test]
    fn doc_lu_factor_typed_dims_openblas() {
        let mut row = DeviceOpenBLAS::default();
        row.set_default_order(RowMajor);

        // 2-D static input keeps `lu` as `Ix2` and `piv` as `Ix1`; mutable and
        // owned inputs return the same typed shapes (the input's own types)
        let a: Tensor<f64, DeviceOpenBLAS, Ix2> =
            rt::asarray((vec![2.0_f64, 1.0, 4.0, 3.0], [2, 2].c(), &row)).into_dim::<Ix2>();
        let result = rt::linalg::lu_factor(&a);
        assert_eq!(format!("{}", result.lu), "[[ 4 3]\n [ 0.5 -0.5]]");
        assert_eq!(format!("{}", result.piv), "[ 1 1]");

        let mut a_mut = a.to_owned();
        let r_mut: LuFactorResult<TensorMut<'_, f64, DeviceOpenBLAS, Ix2>, Tensor<usize, DeviceOpenBLAS, Ix1>> =
            rt::linalg::lu_factor(a_mut.view_mut());
        assert_eq!(format!("{}", r_mut.lu), "[[ 4 3]\n [ 0.5 -0.5]]");
        assert_eq!(r_mut.piv.to_vec(), vec![1, 1]);
        drop(r_mut);
        assert_eq!(format!("{a_mut}"), "[[ 4 3]\n [ 0.5 -0.5]]");

        let r_owned: LuFactorResult<Tensor<f64, DeviceOpenBLAS, Ix2>, Tensor<usize, DeviceOpenBLAS, Ix1>> =
            rt::linalg::lu_factor(a.to_owned());
        assert_eq!(format!("{}", r_owned.lu), "[[ 4 3]\n [ 0.5 -0.5]]");
        assert_eq!(format!("{}", r_owned.piv), "[ 1 1]");

        // 3-D static stack: `lu` is `Ix3`, `piv` is `Ix2`
        let a3: Tensor<f64, DeviceOpenBLAS, Ix3> =
            rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0], [2, 2, 2].c(), &row)).into_dim::<Ix3>();
        let result3 = rt::linalg::lu_factor(&a3);
        assert_eq!(format!("{:?}", result3.lu.shape()), "[2, 2, 2]");
        assert_eq!(format!("{:?}", result3.piv.shape()), "[2, 2]");
        check_lu_factor_stack_row!(a3, result3.lu, result3.piv, "typed row stack");
    }

    #[test]
    fn doc_lu_factor_paired_orders_openblas() {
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
        let r_row = rt::linalg::lu_factor(&a_row);
        let r_col = rt::linalg::lu_factor(&a_col);
        let text = format!("{:?} {:?}", r_row.piv.shape(), r_col.piv.shape());
        println!("{text}");
        assert_eq!(text, "[2, 2] [2, 3]");
        assert_eq!(format!("{:?}", r_row.lu.shape()), "[2, 2, 3]");
        assert_eq!(format!("{:?}", r_col.lu.shape()), "[2, 2, 3]");
    }
}
