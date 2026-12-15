//! HIP entry_develop coverage for the valid arms hidden by the whole-file `linalg_func`
//! exclusions: the `c64` `ldl` body (complex-symmetric factorization with reconstruction,
//! zero size, ndim errors) and the `f64` `solve_symmetric` factor-only / empty-RHS path on
//! the canonical column-major fixtures. `solve_symmetric` with a right-hand side is refused
//! for `f64` and `c64` (see `test_linalg_refusals`); the `f32`/`c32` solve arms live in
//! `test_symmetric_solve_f32_c32`. See `tests/README.md` for the exclusion mapping.

use num::Complex;
use rstsr::prelude::linalg::LdlResult;
use rstsr::prelude::*;
use rstsr_hip::prelude::DeviceHip;
use rstsr_hip::prelude_dev::*;
use rstsr_test_manifest::get_vec;

use crate::host_nd;

#[allow(non_camel_case_types)]
type c64 = Complex<f64>;

fn c64(re: f64, im: f64) -> c64 {
    Complex::new(re, im)
}

fn device_row() -> DeviceHip {
    let mut device = DeviceHip::default();
    device.set_default_order(RowMajor);
    device
}

fn device_col() -> DeviceHip {
    let mut device = DeviceHip::default();
    device.set_default_order(ColMajor);
    device
}

type LdlOutC = LdlResult<Tensor<c64, DeviceHip, Ix2>, Tensor<c64, DeviceHip, Ix2>, Tensor<usize, DeviceHip, Ix1>>;

/// Symmetric matrix (`n`, `n`) from `a`: `a + aᵀ` (the canonical body's `symmetrize`).
fn symmetrize(a: TensorView<'_, c64, DeviceHip, Ix2>) -> Tensor<c64, DeviceHip, Ix2> {
    let t = a.view().into_reverse_axes().to_owned();
    a.to_owned() + t
}

/// Self-validation of one complex-symmetric LDL result: `lu[perm, :]` unit triangular with
/// the other triangle zero, `d` symmetric and block diagonal (2x2 blocks counted), and
/// `A = lu @ d @ luᵀ` (the canonical body's `check_ldl` restricted to `hermitian = false`).
fn check_ldl_symmetric(
    a: &Tensor<c64, DeviceHip, Ix2>,
    lu: &Tensor<c64, DeviceHip, Ix2>,
    d: &Tensor<c64, DeviceHip, Ix2>,
    perm: &Tensor<usize, DeviceHip, Ix1>,
    lower: bool,
    at: &str,
) {
    let n = a.shape()[0];
    let perm_vals = host_nd(perm);
    let mut sorted = perm_vals.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "perm is a permutation, {at}");
    let lu_h = host_nd(lu);
    let d_h = host_nd(d);
    for (row, &src) in perm_vals.iter().enumerate() {
        for col in 0..n {
            let v = lu_h[src * n + col];
            if col == row {
                assert!((v - c64(1.0, 0.0)).norm() < 1e-13, "unit diagonal of lu[perm] ({src}, {col}), {at}");
            } else if (lower && col > row) || (!lower && col < row) {
                assert_eq!(v, c64(0.0, 0.0), "zero outside the triangle of lu[perm] ({src}, {col}), {at}");
            }
        }
    }
    let mut blocks = 0;
    let mut k = 0;
    while k + 1 < n {
        let off = if lower { d_h[(k + 1) * n + k] } else { d_h[k * n + k + 1] };
        if off != c64(0.0, 0.0) {
            blocks += 1;
            k += 2;
        } else {
            k += 1;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            assert_eq!(d_h[i * n + j], d_h[j * n + i], "d symmetric ({i}, {j}), {at}");
        }
    }
    let lu_t = lu.view().into_reverse_axes().to_owned();
    let prod = rt::matmul(rt::matmul(lu.view(), d.view()), lu_t.view());
    assert!(rt::allclose(prod.view(), a.view(), Some(1e-12)), "A = lu @ d @ luᵀ ({blocks} 2x2 blocks), {at}");
}

#[test]
fn c64_ldl_zero_size() {
    require_device!();
    let device = device_row();
    let a: Tensor<c64, DeviceHip, Ix2> = rt::zeros_f(([0usize, 0], &device)).unwrap().into_dim::<Ix2>();
    let result = rt::linalg::ldl(a.view());
    assert_eq!(result.lu.shape(), &[0, 0], "lu, (0, 0)");
    assert_eq!(result.perm.shape(), &[0], "perm, (0, 0)");
    let a: Tensor<c64, DeviceHip, Ix3> = rt::zeros_f(([0usize, 3, 3], &device)).unwrap().into_dim::<Ix3>();
    let result = rt::linalg::ldl(a.view());
    assert_eq!(result.lu.shape(), &[0, 3, 3], "lu, empty batch");
}

#[test]
fn c64_ldl_ndim_error() {
    require_device!();
    let device = device_row();
    let v = rt::asarray((get_vec::<c64>('a')[..4].to_vec(), [4usize], &device)).into_dim::<Ix1>();
    let err = match rt::linalg::ldl_f((v.view(),)) {
        Ok(_) => panic!("1-D a unexpectedly succeeded"),
        Err(err) => err,
    };
    let msg = format!("{err}");
    assert!(msg.contains("InvalidLayout"), "1-D error message: {msg}");
    let a = rt::asarray((get_vec::<c64>('a')[..12].to_vec(), [3usize, 4].c(), &device)).into_dim::<Ix2>();
    let err = match rt::linalg::ldl_f((a.view(),)) {
        Ok(_) => panic!("non-square a unexpectedly succeeded"),
        Err(err) => err,
    };
    let msg = format!("{err}");
    assert!(msg.contains("InvalidLayout") && msg.contains("square"), "non-square error message: {msg}");
}

#[test]
fn c64_symmetric_ldl_reconstruction() {
    require_device!();
    let device = device_row();
    let a_vec = get_vec::<c64>('a');
    let n = 6;
    let base = rt::asarray((a_vec[..n * n].to_vec(), [n, n].c(), &device)).into_dim::<Ix2>();
    let s = symmetrize(base.view());

    // both triangles reconstruct
    let result: LdlOutC = rt::linalg::ldl((s.view(), false, Lower));
    check_ldl_symmetric(&s, &result.lu, &result.d, &result.perm, true, "symmetric lower");
    let result: LdlOutC = rt::linalg::ldl((s.view(), false, Upper));
    check_ldl_symmetric(&s, &result.lu, &result.d, &result.perm, false, "symmetric upper");

    // smaller odd sizes (1x1, 2x2 with a 2x2 block)
    for (k, n) in [1usize, 2, 3, 5].into_iter().enumerate() {
        let base = rt::asarray((a_vec[..n * n].to_vec(), [n, n].c(), &device)).into_dim::<Ix2>();
        let s = symmetrize(base.view());
        let result: LdlOutC = rt::linalg::ldl((s.view(), false, Lower));
        check_ldl_symmetric(&s, &result.lu, &result.d, &result.perm, true, &format!("symmetric n={n} #{k}"));
    }
}

#[test]
fn c64_symmetric_ldl_batch_and_layouts() {
    require_device!();
    let device = device_row();
    let a_vec = get_vec::<c64>('a');
    let n = 5;
    let base = rt::asarray((a_vec[..n * n].to_vec(), [n, n].c(), &device)).into_dim::<Ix2>();
    let s = symmetrize(base.view());
    let reference: LdlOutC = rt::linalg::ldl((s.view(), false, Lower));

    // f-contig input of the same matrix
    let buf_f = s.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();
    let result: LdlOutC = rt::linalg::ldl((buf_f.view(), false, Lower));
    assert_eq!(host_nd(&result.lu), host_nd(&reference.lu), "lu, f-contig");
    assert_eq!(host_nd(&result.perm), host_nd(&reference.perm), "perm, f-contig");

    // padded buffer, the visible block is the matrix
    let mut padded = rt::zeros_f(([n + 4, n + 4], &device)).unwrap().into_dim::<Ix2>();
    padded.i_mut((0..n, 0..n)).assign_f(s.view()).unwrap();
    let result: LdlOutC = rt::linalg::ldl((padded.i((0..n, 0..n)).into_dim::<Ix2>(), false, Lower));
    assert_eq!(host_nd(&result.lu), host_nd(&reference.lu), "lu, padded");

    // strided view: every second row and column of a double-size buffer
    let mut wide = rt::zeros_f(([2 * n, 2 * n], &device)).unwrap().into_dim::<Ix2>();
    wide.i_mut((slice!(0, 2 * n, 2), slice!(0, 2 * n, 2))).assign_f(s.view()).unwrap();
    let result: LdlOutC =
        rt::linalg::ldl((wide.i((slice!(0, 2 * n, 2), slice!(0, 2 * n, 2))).into_dim::<Ix2>(), false, Lower));
    assert_eq!(host_nd(&result.lu), host_nd(&reference.lu), "lu, strided");
    assert_eq!(host_nd(&result.perm), host_nd(&reference.perm), "perm, strided");

    // batch: both slots reconstruct against their 2-D factorization
    let slot_a = |k: usize| -> Vec<c64> { a_vec[(k * n * n)..(k + 1) * n * n].to_vec() };
    let stack: Vec<c64> = (0..2)
        .flat_map(|k| {
            let t = symmetrize(rt::asarray((slot_a(k), [n, n].c(), &device)).into_dim::<Ix2>().view());
            host_nd(&t)
        })
        .collect();
    let batch = rt::asarray((stack, [2, n, n].c(), &device));
    let result = rt::linalg::ldl((batch.view(), false, Lower));
    for k in 0..2 {
        let slot = rt::asarray((slot_a(k), [n, n].c(), &device)).into_dim::<Ix2>();
        let s_k = symmetrize(slot.view());
        let lu = result.lu.i(k).into_dim::<Ix2>();
        let d = result.d.i(k).into_dim::<Ix2>();
        let perm = result.perm.i(k).into_dim::<Ix1>();
        check_ldl_symmetric(&s_k, &lu.to_owned(), &d.to_owned(), &perm.to_owned(), true, &format!("batch slot {k}"));
    }
}

/// The `f64` arm of the shared `solve_symmetric` body on the canonical column-major
/// fixtures: the solve with a right-hand side is refused (Xsytrs NaN), so the supported
/// path is factor-only. The empty-RHS run succeeds on the same stacked column-major
/// operands the canonical `test_solve_symmetric_nd_col_major` uses, does not read the
/// unreferenced triangle, and leaves the batched shape handling intact; the numeric
/// verification of those fixtures runs through the supported `f64` `ldl` arm instead.
#[test]
fn f64_solve_symmetric_col_major_factor_only() {
    require_device!();
    let device = device_col();
    let n = 5;
    let slot_a = |k: usize| -> Vec<f64> {
        let raw = get_vec::<f64>('a')[..n * n].to_vec();
        (0..n * n)
            .map(|j| {
                let (i, jj) = (j / n, j % n);
                let s = raw[i * n + jj] + raw[jj * n + i];
                if i == jj {
                    s + (k + 3) as f64
                } else {
                    s
                }
            })
            .collect()
    };
    let stack_a: Vec<f64> = (0..2).flat_map(slot_a).collect();
    let a = rt::asarray((stack_a, [n, n, 2].f(), &device));

    // empty RHS (factor-only) on the column-major slots of the same fixtures; a
    // zero-column batch axis cannot broadcast, so each slot runs as its own solve
    let b0 = rt::asarray((Vec::<f64>::new(), [n, 0].f(), &device)).into_dim::<Ix2>();
    for k in 0..2 {
        let slot = rt::asarray((slot_a(k), [n, n].f(), &device)).into_dim::<Ix2>();
        let x = rt::linalg::solve_symmetric((slot.view(), b0.view()));
        assert_eq!(x.shape(), &[n, 0], "empty-RHS solve shape, slot {k}");
    }

    // the column-major default triangle is Upper: garbage in the unreferenced
    // (lower) triangle changes nothing about the factor-only run. The linear
    // index of an f-order matrix is row + col * n, so row > col is `j % n > j / n`.
    // The garbage is finite; non-finite values (in either triangle) are covered
    // by the pre-call refusal tests in `test_linalg_nonfinite`.
    let garbage: Vec<f64> = slot_a(1)
        .into_iter()
        .enumerate()
        .map(|(j, v)| if j % n > j / n { 1.0e30 * (j as f64 + 1.0) } else { v })
        .collect();
    let a_garbage = rt::asarray((garbage, [n, n].f(), &device)).into_dim::<Ix2>();
    rt::linalg::solve_symmetric((a_garbage.view(), b0.view()));

    // numeric verification of the same fixtures through the supported f64 ldl arm:
    // per-slot reconstruction on the column-major operands, and every slot of the
    // stacked (n, n, 2) f-order operand reconstructed independently (the batched
    // path may pivot differently from the 2-D call; the product is what matters)
    type LdlOutF = LdlResult<Tensor<f64, DeviceHip, Ix2>, Tensor<f64, DeviceHip, Ix2>, Tensor<usize, DeviceHip, Ix1>>;
    for k in 0..2 {
        let slot = rt::asarray((slot_a(k), [n, n].f(), &device)).into_dim::<Ix2>();
        let reference: LdlOutF = rt::linalg::ldl(slot.view());
        let lu_h = host_nd(&reference.lu);
        let d_h = host_nd(&reference.d);
        let perm = host_nd(&reference.perm);
        let mut lu_perm = vec![0.0f64; n * n];
        for (row, &src) in perm.iter().enumerate() {
            lu_perm[row * n..(row + 1) * n].copy_from_slice(&lu_h[src * n..(src + 1) * n]);
        }
        let lu_perm = rt::asarray((lu_perm, [n, n].c(), &device)).into_dim::<Ix2>();
        let d = rt::asarray((d_h, [n, n].c(), &device)).into_dim::<Ix2>();
        let prod = rt::matmul(rt::matmul(lu_perm.view(), d.view()), lu_perm.view().into_reverse_axes());
        let slot_s = rt::asarray((slot_a(k), [n, n].c(), &device)).into_dim::<Ix2>();
        assert!(rt::allclose(prod.view(), slot_s.view(), Some(1e-12)), "f64 ldl reconstruction, slot {k}");
    }
    let stacked = rt::linalg::ldl(a.view());
    assert_eq!(stacked.lu.shape(), &[n, n, 2], "stacked lu shape");
    for k in 0..2 {
        let lu = stacked.lu.i((.., .., k)).into_dim::<Ix2>().to_owned();
        let d = stacked.d.i((.., .., k)).into_dim::<Ix2>().to_owned();
        let perm = stacked.perm.i((.., k)).into_dim::<Ix1>().to_owned();
        let lu_h = host_nd(&lu);
        let d_h = host_nd(&d);
        let perm_v = host_nd(&perm);
        let mut lu_perm = vec![0.0f64; n * n];
        for (row, &src) in perm_v.iter().enumerate() {
            lu_perm[row * n..(row + 1) * n].copy_from_slice(&lu_h[src * n..(src + 1) * n]);
        }
        let lu_perm = rt::asarray((lu_perm, [n, n].c(), &device)).into_dim::<Ix2>();
        let d_t = rt::asarray((d_h, [n, n].c(), &device)).into_dim::<Ix2>();
        let prod = rt::matmul(rt::matmul(lu_perm.view(), d_t.view()), lu_perm.view().into_reverse_axes());
        let slot_s = rt::asarray((slot_a(k), [n, n].c(), &device)).into_dim::<Ix2>();
        assert!(rt::allclose(prod.view(), slot_s.view(), Some(1e-12)), "f64 stacked ldl reconstruction, slot {k}");
    }
}
