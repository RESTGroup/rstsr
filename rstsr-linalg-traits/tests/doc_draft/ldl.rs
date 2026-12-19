//! `doc_draft` twins for the [`ldl`](rstsr_linalg_traits::traits_def::ldl) anchor
//! docstring and the [`LdlResult`] result type.
//!
//! Every displayed output of the docstring originates here: the tests print
//! the value and assert the exact `Display` string, and factorizations are
//! checked by `A = lu @ d @ luᵀ` and the triangular/block invariants.

use rstsr::prelude::linalg::LdlResult;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::RSTSRError;

/// Shape-checked `rt::allclose`.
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

/// Symmetric tridiagonal `[[4, 2, 0], [2, 5, 2], [0, 2, 5]]`; pivot-free LDL is
/// `lu = [[1, 0, 0], [1/2, 1, 0], [0, 1/2, 1]]`, `d = diag(4, 4, 4)`.
const SYM3: [f64; 9] = [4.0, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0];
const LDL_LU3: [f64; 9] = [1.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.5, 1.0];
const LDL_D3: [f64; 9] = [4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0];
/// Second exact symmetric matrix `diag(9, 4, 1)`.
const SYM3B: [f64; 9] = [9.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0];

/// Column-major flattening of one 3x3 matrix.
fn col_flat3(m: &[f64; 9]) -> Vec<f64> {
    (0..3).flat_map(|j| (0..3).map(move |i| m[i * 3 + j])).collect()
}

/// Assert `lu[perm, :]` is unit lower triangular and `d` is symmetric block
/// diagonal with 1x1/2x2 blocks, for a small real matrix.
fn check_small_ldl(
    a: impl TensorViewAPI<Type = f64, Backend = DeviceOpenBLAS, Dim = IxD>,
    lu: impl TensorViewAPI<Type = f64, Backend = DeviceOpenBLAS, Dim = IxD>,
    d: impl TensorViewAPI<Type = f64, Backend = DeviceOpenBLAS, Dim = IxD>,
    perm: impl TensorViewAPI<Type = usize, Backend = DeviceOpenBLAS, Dim = IxD>,
    lower: bool,
) {
    let (av, luv, dv, pv) = (a.view(), lu.view(), d.view(), perm.view());
    let n = av.shape()[0];
    assert_eq!(luv.shape().as_slice(), &[n, n]);
    assert_eq!(dv.shape().as_slice(), &[n, n]);
    assert_eq!(pv.shape().as_slice(), &[n]);
    let perm_vals = pv.to_vec();
    let mut sorted = perm_vals.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..n).collect::<Vec<_>>());
    for (row, &src) in perm_vals.iter().enumerate() {
        for col in 0..n {
            let v = luv[[src, col]];
            if col == row {
                assert!((v - 1.0).abs() < 1e-14, "unit diagonal of lu[perm] at ({src}, {col})");
            } else if (lower && col > row) || (!lower && col < row) {
                assert_eq!(v, 0.0, "zero outside the triangle of lu[perm] at ({src}, {col})");
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            if (i as isize - j as isize).abs() >= 2 {
                assert_eq!(dv[[i, j]], 0.0, "d is block diagonal at ({i}, {j})");
            }
        }
        if i + 1 < n {
            assert_eq!(dv[[i, i + 1]], dv[[i + 1, i]], "symmetric 2x2 block at {i}");
        }
    }
    let prod = &(&luv % &dv) % &luv.t();
    assert_eq!(prod.shape().as_slice(), av.shape().as_slice());
    assert!(rt::allclose(&prod, &av, Some(1e-12)), "A = lu @ d @ luᵀ failed");
}

/// `f64` tensor on OpenBLAS with dynamic dims.
type OpenF64IxD = Tensor<f64, DeviceOpenBLAS, IxD>;
/// `usize` tensor on OpenBLAS with dynamic dims.
type OpenUsizeIxD = Tensor<usize, DeviceOpenBLAS, IxD>;

mod doc_ldl {
    use super::*;

    #[test]
    fn doc_ldl_standard_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SYM3.to_vec(), [3, 3].c(), &device));

        let result = rt::linalg::ldl(&a);
        println!("lu:\n{}", result.lu);
        assert_eq!(format!("{}", result.lu), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
        println!("d:\n{}", result.d);
        assert_eq!(format!("{}", result.d), "[[ 4 0 0]\n [ 0 4 0]\n [ 0 0 4]]");
        println!("perm:\n{}", result.perm);
        assert_eq!(format!("{}", result.perm), "[ 0 1 2]");
        println!("lu shape: {:?}", result.lu.shape());
        assert_eq!(format!("{:?}", result.lu.shape()), "[3, 3]");
        assert_eq!(format!("{:?}", result.d.shape()), "[3, 3]");
        assert_eq!(format!("{:?}", result.perm.shape()), "[3]");

        // invariants and reconstruction
        check_small_ldl(&a, &result.lu, &result.d, &result.perm, true);
        assert_eq!(result.perm.to_vec(), vec![0, 1, 2]);
        for k in 0..3 {
            assert!((result.lu[[k, k]] - 1.0).abs() < 1e-14);
            assert_eq!(result.d[[k, k]], 4.0);
        }
        assert_allclose!(&result.lu, &rt::asarray((LDL_LU3.to_vec(), [3, 3].c(), &device)), 0.0);
        assert_allclose!(&result.d, &rt::asarray((LDL_D3.to_vec(), [3, 3].c(), &device)), 0.0);

        // a read-only input is untouched and every output is fresh
        assert_allclose!(&a, &rt::asarray((SYM3.to_vec(), [3, 3].c(), &device)), 0.0);
        assert_ne!(result.lu.storage().as_ptr(), a.storage().as_ptr());
        assert_ne!(result.d.storage().as_ptr(), a.storage().as_ptr());

        // tuple conversions both ways
        let (lu, d, perm): (OpenF64IxD, OpenF64IxD, OpenUsizeIxD) = result.into();
        let rebuilt = LdlResult::from((lu, d, perm));
        println!("rebuilt lu:\n{}", rebuilt.lu);
        assert_eq!(format!("{}", rebuilt.lu), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
        assert_eq!(rebuilt.perm.to_vec(), vec![0, 1, 2]);

        // fallible variant and the bare / view / owned spellings
        let r_f = rt::linalg::ldl_f(&a).unwrap();
        assert_eq!(format!("{}", r_f.lu), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
        let r_view = rt::linalg::ldl(a.view());
        assert_eq!(format!("{}", r_view.lu), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
        let r_owned = rt::linalg::ldl(a.to_owned());
        assert_eq!(format!("{}", r_owned.lu), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
    }

    #[test]
    fn doc_ldl_perm_blocks_openblas() {
        let device = DeviceOpenBLAS::default();

        // 2x2 pivot: `[[0, 1], [1, 1]]` swaps rows 0 and 1
        let swap = rt::asarray((vec![0.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &device));
        let r = rt::linalg::ldl(&swap);
        println!("swap lu:\n{}", r.lu);
        assert_eq!(format!("{}", r.lu), "[[ 1 1]\n [ 1 0]]");
        println!("swap d:\n{}", r.d);
        assert_eq!(format!("{}", r.d), "[[ 1 0]\n [ 0 -1]]");
        println!("swap perm:\n{}", r.perm);
        assert_eq!(format!("{}", r.perm), "[ 1 0]");
        check_small_ldl(&swap, &r.lu, &r.d, &r.perm, true);
        // lu[perm, :] = [[1, 0], [1, 1]]
        assert_eq!(r.lu[[1, 0]], 1.0);
        assert_eq!(r.lu[[1, 1]], 0.0);
        assert_eq!(r.lu[[0, 0]], 1.0);
        assert_eq!(r.lu[[0, 1]], 1.0);

        // 2x2 diagonal block: `[[0, 1], [1, 0]]` gives `d = A`, `lu = I`
        let block = rt::asarray((vec![0.0_f64, 1.0, 1.0, 0.0], [2, 2].c(), &device));
        let r = rt::linalg::ldl(&block);
        println!("block lu:\n{}", r.lu);
        assert_eq!(format!("{}", r.lu), "[[ 1 0]\n [ 0 1]]");
        println!("block d:\n{}", r.d);
        assert_eq!(format!("{}", r.d), "[[ 0 1]\n [ 1 0]]");
        println!("block perm:\n{}", r.perm);
        assert_eq!(format!("{}", r.perm), "[ 0 1]");
        check_small_ldl(&block, &r.lu, &r.d, &r.perm, true);

        // explicit Upper on the same matrix: the block is still a 2x2 pivot
        let r_u = rt::linalg::ldl((&block, Upper));
        println!("block upper lu:\n{}", r_u.lu);
        println!("block upper d:\n{}", r_u.d);
        println!("block upper perm:\n{}", r_u.perm);
        assert_eq!(format!("{}", r_u.lu), "[[ 1 0]\n [ 0 1]]");
        assert_eq!(format!("{}", r_u.d), "[[ 0 1]\n [ 1 0]]");
        assert_eq!(format!("{}", r_u.perm), "[ 0 1]");
        check_small_ldl(&block, &r_u.lu, &r_u.d, &r_u.perm, false);

        // `hermitian = false` equals the default (Hermitian) on real input
        let sym = rt::asarray((SYM3.to_vec(), [3, 3].c(), &device));
        let herm = rt::linalg::ldl(&sym);
        let symm = rt::linalg::ldl((&sym, false));
        assert_eq!(herm.perm.to_vec(), symm.perm.to_vec());
        assert_allclose!(&herm.lu, &symm.lu, 0.0);
        assert_allclose!(&herm.d, &symm.d, 0.0);
    }

    #[test]
    fn doc_ldl_forms_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SYM3.to_vec(), [3, 3].c(), &device));
        let reference = rt::linalg::ldl(&a);
        let upper_reference = rt::linalg::ldl((&a, false, Upper));

        // every accepted tuple spelling
        for (at, r) in [
            ("(a,)", rt::linalg::ldl((&a,))),
            ("(a, hermitian)", rt::linalg::ldl((&a, true))),
            ("(a, hermitian=false)", rt::linalg::ldl((&a, false))),
            ("(a, uplo)", rt::linalg::ldl((&a, Lower))),
            ("(a, hermitian, uplo)", rt::linalg::ldl((&a, true, Lower))),
            ("(a, hermitian, None)", rt::linalg::ldl((&a, true, None))),
            ("(a, hermitian=false, None)", rt::linalg::ldl((&a, false, None))),
            ("(a, true, Some(Lower))", rt::linalg::ldl((&a, true, Some(Lower)))),
            ("(a, false, Some(Lower))", rt::linalg::ldl((&a, false, Some(Lower)))),
        ] {
            assert_eq!(r.perm.to_vec(), reference.perm.to_vec(), "perm, {at}");
            assert_allclose!(&r.lu, &reference.lu, 0.0);
            assert_allclose!(&r.d, &reference.d, 0.0);
        }

        // explicit `Some(Upper)` resolves to the same upper factor
        let r_us = rt::linalg::ldl((&a, true, Some(Upper)));
        assert_eq!(r_us.perm.to_vec(), upper_reference.perm.to_vec());
        assert_allclose!(&r_us.lu, &upper_reference.lu, 0.0);
        assert_allclose!(&r_us.d, &upper_reference.d, 0.0);

        // every ownership spelling of the bare form
        for (at, r) in [
            ("&a", rt::linalg::ldl(&a)),
            ("view", rt::linalg::ldl(a.view())),
            ("owned", rt::linalg::ldl(a.to_owned())),
            ("view_mut", {
                let mut tmp = a.to_owned();
                rt::linalg::ldl(tmp.view_mut())
            }),
            ("(owned,)", rt::linalg::ldl((a.to_owned(),))),
        ] {
            assert_eq!(r.perm.to_vec(), reference.perm.to_vec(), "perm, {at}");
            assert_allclose!(&r.lu, &reference.lu, 0.0);
            assert_allclose!(&r.d, &reference.d, 0.0);
        }

        // explicit Upper on a matrix whose upper triangle is simple
        let up = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
        // LAPACK's upper factor processes from the bottom: `U = [[1, 0.4], [0, 1]]`,
        // `D = diag(3.2, 5)`, and `lu @ d @ luᵀ = A`
        let r_u = rt::linalg::ldl((&up, Upper));
        println!("upper lu:\n{}", r_u.lu);
        assert_eq!(format!("{}", r_u.lu), "[[ 1 0.4]\n [ 0 1]]");
        println!("upper d:\n{}", r_u.d);
        assert_eq!(format!("{}", r_u.d), "[[ 3.2 0]\n [ 0 5]]");
        println!("upper perm:\n{}", r_u.perm);
        assert_eq!(format!("{}", r_u.perm), "[ 0 1]");
        check_small_ldl(&up, &r_u.lu, &r_u.d, &r_u.perm, false);

        // the same factors from a column-major device
        let mut col_dev = DeviceOpenBLAS::default();
        col_dev.set_default_order(ColMajor);
        let up_col = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].f(), &col_dev));
        let r_uc = rt::linalg::ldl((&up_col, Upper));
        assert_eq!(format!("{}", r_uc.lu), "[[ 1 0.4]\n [ 0 1]]");
        assert_eq!(format!("{}", r_uc.d), "[[ 3.2 0]\n [ 0 5]]");
        assert_eq!(format!("{}", r_uc.perm), "[ 0 1]");
    }

    #[test]
    fn doc_ldl_stacked_orders_openblas() {
        // slot 0 is `SYM3`, slot 1 is `diag(9, 4, 1)`
        let mut data = SYM3.to_vec();
        data.extend_from_slice(&SYM3B);

        // row-major: shape `[batch, 3, 3]`, perm `[batch, 3]`
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let a_row = rt::asarray((data.clone(), [2, 3, 3].c(), &row_device));
        let r_row = rt::linalg::ldl(&a_row);
        println!("row-major lu shape: {:?}", r_row.lu.shape());
        assert_eq!(format!("{:?}", r_row.lu.shape()), "[2, 3, 3]");
        assert_eq!(format!("{:?}", r_row.perm.shape()), "[2, 3]");
        println!("row-major perm slot 0:\n{}", r_row.perm.i((0, ..)));
        assert_eq!(format!("{}", r_row.perm.i((0, ..))), "[ 0 1 2]");
        assert_eq!(format!("{}", r_row.perm.i((1, ..))), "[ 0 1 2]");
        println!("row-major lu slot 0:\n{}", r_row.lu.i((0, .., ..)));
        assert_eq!(format!("{}", r_row.lu.i((0, .., ..))), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
        println!("row-major d slot 0:\n{}", r_row.d.i((0, .., ..)));
        assert_eq!(format!("{}", r_row.d.i((0, .., ..))), "[[ 4 0 0]\n [ 0 4 0]\n [ 0 0 4]]");
        assert_eq!(format!("{}", r_row.lu.i((1, .., ..))), "[[ 1 0 0]\n [ 0 1 0]\n [ 0 0 1]]");
        assert_eq!(format!("{}", r_row.d.i((1, .., ..))), "[[ 9 0 0]\n [ 0 4 0]\n [ 0 0 1]]");
        for k in 0..2 {
            let a_k = a_row.i((k, .., ..)).to_owned();
            let lu_k = r_row.lu.i((k, .., ..)).to_owned();
            let d_k = r_row.d.i((k, .., ..)).to_owned();
            let perm_k = r_row.perm.i((k, ..)).to_owned();
            check_small_ldl(&a_k, &lu_k, &d_k, &perm_k, true);
        }

        // column-major: shape `[3, 3, batch]`, perm `[3, batch]`; default triangle is
        // still `Lower` (unlike `cholesky`/`cho_factor`)
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let col_data: Vec<f64> = col_flat3(&SYM3).into_iter().chain(col_flat3(&SYM3B)).collect();
        let a_col = rt::asarray((col_data, [3, 3, 2].f(), &col_device));
        let r_col = rt::linalg::ldl(&a_col);
        println!("column-major lu shape: {:?}", r_col.lu.shape());
        assert_eq!(format!("{:?}", r_col.lu.shape()), "[3, 3, 2]");
        assert_eq!(format!("{:?}", r_col.perm.shape()), "[3, 2]");
        println!("column-major perm slot 0:\n{}", r_col.perm.i((.., 0)));
        assert_eq!(format!("{}", r_col.perm.i((.., 0))), "[ 0 1 2]");
        assert_eq!(format!("{}", r_col.perm.i((.., 1))), "[ 0 1 2]");
        println!("column-major lu slot 0:\n{}", r_col.lu.i((.., .., 0)));
        assert_eq!(format!("{}", r_col.lu.i((.., .., 0))), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
        println!("column-major d slot 0:\n{}", r_col.d.i((.., .., 0)));
        assert_eq!(format!("{}", r_col.d.i((.., .., 0))), "[[ 4 0 0]\n [ 0 4 0]\n [ 0 0 4]]");
        for k in 0..2 {
            let a_k = a_col.i((.., .., k)).to_owned();
            let lu_k = r_col.lu.i((.., .., k)).to_owned();
            let d_k = r_col.d.i((.., .., k)).to_owned();
            let perm_k = r_col.perm.i((.., k)).to_owned();
            check_small_ldl(&a_k, &lu_k, &d_k, &perm_k, true);
        }
    }

    #[test]
    fn doc_ldl_ownership_openblas() {
        let device = DeviceOpenBLAS::default();
        let a = rt::asarray((SYM3.to_vec(), [3, 3].c(), &device));
        let reference = rt::linalg::ldl(&a);

        // owned input: consumed; every output is freshly allocated
        let owned = a.to_owned();
        let owned_ptr = owned.storage().as_ptr();
        let r_owned = rt::linalg::ldl(owned);
        assert_ne!(r_owned.lu.storage().as_ptr(), owned_ptr);
        assert_ne!(r_owned.d.storage().as_ptr(), owned_ptr);
        assert_allclose!(&r_owned.lu, &reference.lu, 0.0);
        assert_allclose!(&r_owned.d, &reference.d, 0.0);

        // mutable view in the device order: scratch (destroyed); outputs are fresh
        let mut m = a.to_owned();
        let m_ptr = m.storage().as_ptr();
        let r_mut = rt::linalg::ldl(m.view_mut());
        assert_eq!(m.storage().as_ptr(), m_ptr, "the input buffer is retained");
        assert_allclose!(&r_mut.lu, &reference.lu, 0.0);
        assert_allclose!(&r_mut.d, &reference.d, 0.0);
        assert!(!rt::allclose(&m, &a, Some(1e-14)), "an in-order mutable input is scratch and destroyed");

        // mutable view of the other order: factored from a work buffer, left untouched
        let mut off = a.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();
        let off_before = off.to_owned();
        let r_off = rt::linalg::ldl(off.view_mut());
        assert_allclose!(&r_off.lu, &reference.lu, 0.0);
        assert_allclose!(&r_off.d, &reference.d, 0.0);
        assert_allclose!(&off, &off_before, 0.0);

        // read-only input is untouched
        assert_allclose!(&a, &rt::asarray((SYM3.to_vec(), [3, 3].c(), &device)), 0.0);
    }

    #[test]
    fn doc_ldl_triangle_and_singular_openblas() {
        let device = DeviceOpenBLAS::default();

        // mixed triangles: Lower defines `[[4, 2], [2, 5]]`, Upper defines `[[4, 9], [9, 5]]`
        let mixed = rt::asarray((vec![4.0_f64, 9.0, 2.0, 5.0], [2, 2].c(), &device));
        let lower = rt::linalg::ldl((&mixed, Lower));
        println!("mixed lower lu:\n{}", lower.lu);
        println!("mixed lower d:\n{}", lower.d);
        println!("mixed lower perm:\n{}", lower.perm);
        assert_eq!(format!("{}", lower.lu), "[[ 1 0]\n [ 0.5 1]]");
        assert_eq!(format!("{}", lower.d), "[[ 4 0]\n [ 0 4]]");
        assert_eq!(format!("{}", lower.perm), "[ 0 1]");
        let lower_def = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
        check_small_ldl(&lower_def, &lower.lu, &lower.d, &lower.perm, true);

        let upper = rt::linalg::ldl((&mixed, Upper));
        println!("mixed upper lu:\n{}", upper.lu);
        println!("mixed upper d:\n{}", upper.d);
        println!("mixed upper perm:\n{}", upper.perm);
        assert_eq!(format!("{}", upper.lu), "[[ 1 0]\n [ 0 1]]");
        assert_eq!(format!("{}", upper.d), "[[ 4 9]\n [ 9 5]]");
        assert_eq!(format!("{}", upper.perm), "[ 0 1]");
        let upper_def = rt::asarray((vec![4.0_f64, 9.0, 9.0, 5.0], [2, 2].c(), &device));
        check_small_ldl(&upper_def, &upper.lu, &upper.d, &upper.perm, false);

        // a singular matrix is not an error: the factorization completes with an
        // exactly-zero pivot on the diagonal of `d`
        let rank2 = rt::asarray((vec![1.0_f64, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0], [3, 3].c(), &device));
        let r = rt::linalg::ldl(&rank2);
        println!("rank-2 lu:\n{}", r.lu);
        assert_eq!(format!("{}", r.lu), "[[ 1 0 0]\n [ 1 1 0]\n [ 0 0 1]]");
        println!("rank-2 d:\n{}", r.d);
        assert_eq!(format!("{}", r.d), "[[ 1 0 0]\n [ 0 0 0]\n [ 0 0 2]]");
        println!("rank-2 perm:\n{}", r.perm);
        assert_eq!(format!("{}", r.perm), "[ 0 1 2]");
        check_small_ldl(&rank2, &r.lu, &r.d, &r.perm, true);

        let zeros = rt::full_f(([3usize, 3], 0.0_f64, &device)).unwrap();
        let r = rt::linalg::ldl(&zeros);
        println!("zero lu:\n{}", r.lu);
        assert_eq!(format!("{}", r.lu), "[[ 1 0 0]\n [ 0 1 0]\n [ 0 0 1]]");
        println!("zero d:\n{}", r.d);
        assert_eq!(format!("{}", r.d), "[[ 0 0 0]\n [ 0 0 0]\n [ 0 0 0]]");
        assert_eq!(format!("{}", r.perm), "[ 0 1 2]");
        check_small_ldl(&zeros, &r.lu, &r.d, &r.perm, true);
    }

    #[test]
    fn doc_ldl_refusals_openblas() {
        let device = DeviceOpenBLAS::default();

        // fewer than two dimensions
        let vector = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [4].c(), &device));
        let err = rt::linalg::ldl_f((vector.view(),)).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");
        let err = rt::linalg::ldl_f(&vector).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // not square
        let nonsquare = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &device));
        let err = rt::linalg::ldl_f(&nonsquare).map(|_| ()).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err}");

        // zero-size matrix and empty batch
        let empty = rt::full_f(([0usize, 0], 0.0_f64, &device)).unwrap();
        let r = rt::linalg::ldl(&empty);
        assert_eq!(format!("{:?}", r.lu.shape()), "[0, 0]");
        assert_eq!(format!("{:?}", r.d.shape()), "[0, 0]");
        assert_eq!(format!("{:?}", r.perm.shape()), "[0]");
        let empty_batch = rt::full_f(([0usize, 3, 3], 0.0_f64, &device)).unwrap();
        let r = rt::linalg::ldl(&empty_batch);
        assert_eq!(format!("{:?}", r.lu.shape()), "[0, 3, 3]");
        assert_eq!(format!("{:?}", r.perm.shape()), "[0, 3]");
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        let empty_batch_col = rt::full_f(([3usize, 3, 0], 0.0_f64, &col_device)).unwrap();
        let r = rt::linalg::ldl(&empty_batch_col);
        assert_eq!(format!("{:?}", r.lu.shape()), "[3, 3, 0]");
        assert_eq!(format!("{:?}", r.perm.shape()), "[3, 0]");
    }
    #[test]
    fn doc_ldl_complex_openblas() {
        let device = DeviceOpenBLAS::default();

        // Hermitian `[[4, 2i], [-2i, 5]]`; `A = L D Lᴴ` with `L = [[1, 0], [-i/2, 1]]`, `D =
        // diag(4, 4)`
        let herm = rt::asarray((
            vec![
                num::Complex::new(4.0_f64, 0.0),
                num::Complex::new(0.0, 2.0),
                num::Complex::new(0.0, -2.0),
                num::Complex::new(5.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let r = rt::linalg::ldl(&herm);
        println!("complex Hermitian lu:\n{}", r.lu);
        assert_eq!(format!("{}", r.lu), "[[ 1+0i 0+0i]\n [ 0-0.5i 1+0i]]");
        println!("complex Hermitian d:\n{}", r.d);
        assert_eq!(format!("{}", r.d), "[[ 4+0i 0+0i]\n [ 0+0i 4+0i]]");
        println!("complex Hermitian perm:\n{}", r.perm);
        assert_eq!(format!("{}", r.perm), "[ 0 1]");
        let recon = &(&r.lu % &r.d) % &rt::conj(r.lu.t());
        assert_allclose!(&recon, &herm, 1e-12);
        assert_eq!(r.lu[[0, 1]], num::Complex::new(0.0, 0.0));
        assert_eq!(r.lu[[1, 1]], num::Complex::new(1.0, 0.0));
        assert_eq!(r.lu[[1, 0]], num::Complex::new(0.0, -0.5));
        assert_eq!(r.perm.to_vec(), vec![0, 1]);

        // explicit Upper processes from the bottom: `L = [[1, 0.4i], [0, 1]]`, `D = diag(3.2, 5)`
        let ru = rt::linalg::ldl((&herm, Upper));
        println!("complex Hermitian upper lu:\n{}", ru.lu);
        assert_eq!(format!("{}", ru.lu), "[[ 1+0i 0+0.4i]\n [ 0+0i 1+0i]]");
        println!("complex Hermitian upper d:\n{}", ru.d);
        assert_eq!(format!("{}", ru.d), "[[ 3.2+0i 0+0i]\n [ 0+0i 5+0i]]");
        assert_eq!(format!("{}", ru.perm), "[ 0 1]");
        let recon_u = &(&ru.lu % &ru.d) % &rt::conj(ru.lu.t());
        assert_allclose!(&recon_u, &herm, 1e-12);
        assert_eq!(ru.lu[[0, 1]], num::Complex::new(0.0, 0.4));

        // complex symmetric `[[4, 2i], [2i, 5]]`: `hermitian = false` gives
        // `L = [[1, 0], [i/2, 1]]`, `D = diag(4, 6)` and `A = L D Lᵀ`
        let sym = rt::asarray((
            vec![
                num::Complex::new(4.0_f64, 0.0),
                num::Complex::new(0.0, 2.0),
                num::Complex::new(0.0, 2.0),
                num::Complex::new(5.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let rs = rt::linalg::ldl((&sym, false, Lower));
        println!("complex symmetric lu:\n{}", rs.lu);
        assert_eq!(format!("{}", rs.lu), "[[ 1+0i 0+0i]\n [ 0+0.5i 1+0i]]");
        println!("complex symmetric d:\n{}", rs.d);
        assert_eq!(format!("{}", rs.d), "[[ 4+0i 0+0i]\n [ 0+0i 6+0i]]");
        println!("complex symmetric perm:\n{}", rs.perm);
        assert_eq!(format!("{}", rs.perm), "[ 0 1]");
        let recon_s = &(&rs.lu % &rs.d) % &rs.lu.t();
        assert_allclose!(&recon_s, &sym, 1e-12);

        // the default (Hermitian) reading of the same lower triangle reconstructs
        // its Hermitian completion `[[4, -2i], [2i, 5]]`, not the symmetric matrix
        let rh = rt::linalg::ldl(&sym);
        println!("complex symmetric read as Hermitian d:\n{}", rh.d);
        assert_eq!(format!("{}", rh.d), "[[ 4+0i 0+0i]\n [ 0+0i 4+0i]]");
        let completion = rt::asarray((
            vec![
                num::Complex::new(4.0_f64, 0.0),
                num::Complex::new(0.0, -2.0),
                num::Complex::new(0.0, 2.0),
                num::Complex::new(5.0, 0.0),
            ],
            [2, 2].c(),
            &device,
        ));
        let recon_h = &(&rh.lu % &rh.d) % &rt::conj(rh.lu.t());
        assert_allclose!(&recon_h, &completion, 1e-12);
    }

    #[test]
    fn doc_ldl_paired_orders_openblas() {
        let mut row_device = DeviceOpenBLAS::default();
        row_device.set_default_order(RowMajor);
        let mut col_device = DeviceOpenBLAS::default();
        col_device.set_default_order(ColMajor);
        // two symmetric 3x3 matrices: `[[4, 2, 0], [2, 5, 2], [0, 2, 5]]` and `diag(9, 4, 1)`
        let mut data = SYM3.to_vec();
        data.extend_from_slice(&SYM3B);
        let a_row = rt::asarray((data.clone(), [2, 3, 3].c(), &row_device));
        let a_col = rt::asarray((data, [3, 3, 2].f(), &col_device));
        let r_row = rt::linalg::ldl(&a_row);
        let r_col = rt::linalg::ldl(&a_col);
        let row_text = format!("{:?} {:?}", r_row.lu.shape(), r_row.perm.shape());
        println!("{row_text}");
        assert_eq!(row_text, "[2, 3, 3] [2, 3]");
        let col_text = format!("{:?} {:?}", r_col.lu.shape(), r_col.perm.shape());
        println!("{col_text}");
        assert_eq!(col_text, "[3, 3, 2] [3, 2]");
        // the default triangle stays lower under both orders
        assert_eq!(format!("{}", r_col.lu.i((.., .., 0))), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
    }
}
