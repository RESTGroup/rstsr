//! HIP-only pre-call guard coverage for non-finite factorization operands.
//!
//! rocSOLVER's typed `sytrf` can fault the GPU on a NaN in the referenced
//! triangle (`sytrf_kernel_upper<double>`), so HIP refuses any non-finite value
//! in the full factorization operand `A` — including the unreferenced triangle
//! — before packing or calling hipSOLVER. These tests cover the direct `SYTRF`
//! builder, `SYSV` factor-only, the supported `f32` solve, and `LDL`; both
//! triangles, both devices orders and both `uplo` choices; input preservation;
//! and a small operation after every refusal to prove the context survives.
//!
//! Matrices are 2x2 on purpose: the direct vendor fault was reproduced on a
//! 5x5 f64 `Upper` fixture, while a 2x2 call returns without wedging the
//! context if the guard is removed. A removed guard therefore fails these
//! assertions cleanly instead of hanging the suite.

use num::Complex;
use rstsr::prelude::*;
use rstsr_hip::linalg::lapack_solve::sytrf::{DSYTRF, ZSYTRF};
use rstsr_hip::prelude::DeviceHip;
use rstsr_hip::prelude_dev::*;

use crate::host_nd;

#[allow(non_camel_case_types)]
type c64 = Complex<f64>;

fn device(order: FlagOrder) -> DeviceHip {
    let mut device = DeviceHip::default();
    device.set_default_order(order);
    device
}

fn storage_order<T: Clone>(logical: &[T], n: usize, order: FlagOrder) -> Vec<T> {
    match order {
        RowMajor => logical.to_vec(),
        ColMajor => (0..logical.len())
            .map(|k| {
                let (i, j) = (k % n, k / n);
                logical[i * n + j].clone()
            })
            .collect(),
    }
}

fn make_f64(device: &DeviceHip, n: usize, order: FlagOrder, logical: &[f64]) -> Tensor<f64, DeviceHip, Ix2> {
    let data = storage_order(logical, n, order);
    match order {
        RowMajor => rt::asarray((data, [n, n].c(), device)),
        ColMajor => rt::asarray((data, [n, n].f(), device)),
    }
    .into_dim::<Ix2>()
}

fn make_c64(device: &DeviceHip, n: usize, order: FlagOrder, logical: &[c64]) -> Tensor<c64, DeviceHip, Ix2> {
    let data = storage_order(logical, n, order);
    match order {
        RowMajor => rt::asarray((data, [n, n].c(), device)),
        ColMajor => rt::asarray((data, [n, n].f(), device)),
    }
    .into_dim::<Ix2>()
}

fn empty_b_f64(device: &DeviceHip, n: usize, order: FlagOrder) -> Tensor<f64, DeviceHip, Ix2> {
    match order {
        RowMajor => rt::asarray((Vec::<f64>::new(), [n, 0].c(), device)),
        ColMajor => rt::asarray((Vec::<f64>::new(), [n, 0].f(), device)),
    }
    .into_dim::<Ix2>()
}

fn empty_b_c64(device: &DeviceHip, n: usize, order: FlagOrder) -> Tensor<c64, DeviceHip, Ix2> {
    match order {
        RowMajor => rt::asarray((Vec::<c64>::new(), [n, 0].c(), device)),
        ColMajor => rt::asarray((Vec::<c64>::new(), [n, 0].f(), device)),
    }
    .into_dim::<Ix2>()
}

/// A referenced and an unreferenced off-diagonal cell for a 2x2 matrix.
fn cell(uplo: FlagUpLo, referenced: bool) -> (usize, usize) {
    match (uplo, referenced) {
        (Upper, true) => (0, 1),
        (Upper, false) => (1, 0),
        (Lower, true) => (1, 0),
        (Lower, false) => (0, 1),
    }
}

fn finite_f64() -> Vec<f64> {
    vec![4.0, 1.0, 1.0, 3.0]
}

fn finite_c64() -> Vec<c64> {
    vec![c64::new(4.0, 0.0), c64::new(1.0, 1.0), c64::new(1.0, 1.0), c64::new(3.0, 0.0)]
}

fn with_value_f64(logical: &[f64], cell: (usize, usize), value: f64) -> Vec<f64> {
    let mut v = logical.to_vec();
    v[cell.0 * 2 + cell.1] = value;
    v
}

fn with_value_c64(logical: &[c64], cell: (usize, usize), value: c64) -> Vec<c64> {
    let mut v = logical.to_vec();
    v[cell.0 * 2 + cell.1] = value;
    v
}

fn assert_nonfinite_error(err: &Error, at: &str) {
    assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{at}: expected InvalidValue, got {err:?}");
    let msg = format!("{err:?}");
    assert!(msg.contains("non-finite"), "{at}: message does not name non-finite: {msg}");
    assert!(msg.contains("SYTRF"), "{at}: message does not name the SYTRF seam: {msg}");
}

fn assert_f64_unchanged(device: &DeviceHip, a: &Tensor<f64, DeviceHip, Ix2>, expected: &[f64], at: &str) {
    let actual = host_nd(a);
    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{at}: refusal modified A"
    );
    assert!(
        rstsr_hip::prelude::linalg::poisoned_f(device).rstsr_unwrap().is_none(),
        "{at}: refusal recorded a failure"
    );
}

fn assert_c64_unchanged(device: &DeviceHip, a: &Tensor<c64, DeviceHip, Ix2>, expected: &[c64], at: &str) {
    let actual = host_nd(a);
    let bits = |v: c64| (v.re.to_bits(), v.im.to_bits());
    assert_eq!(
        actual.iter().map(|&v| bits(v)).collect::<Vec<_>>(),
        expected.iter().map(|&v| bits(v)).collect::<Vec<_>>(),
        "{at}: refusal modified A"
    );
    assert!(
        rstsr_hip::prelude::linalg::poisoned_f(device).rstsr_unwrap().is_none(),
        "{at}: refusal recorded a failure"
    );
}

/// A small hipBLAS + hipSOLVER operation on the same device/stream, read back
/// to the host: proves the context still executes after a refused call.
fn assert_context_usable(device: &DeviceHip, at: &str) {
    let a = rt::asarray((vec![1.0f64, 2.0, 3.0, 4.0], [2, 2].c(), device)).into_dim::<Ix2>();
    let b = rt::asarray((vec![5.0f64, 6.0, 7.0, 8.0], [2, 2].c(), device)).into_dim::<Ix2>();
    let product = rt::matmul(a.view(), b.view());
    assert_eq!(host_nd(&product), vec![19.0, 22.0, 43.0, 50.0], "{at}: matmul after refusal");

    let m = rt::asarray((vec![2.0f64, 1.0, 1.0, 3.0], [2, 2].c(), device)).into_dim::<Ix2>();
    let rhs = rt::asarray((vec![1.0f64, 2.0], [2, 1].c(), device)).into_dim::<Ix2>();
    let x = rt::linalg::solve_general((m.view(), rhs.view()));
    let xh = host_nd(&x);
    assert!((xh[0] - 0.2).abs() < 1e-12 && (xh[1] - 0.6).abs() < 1e-12, "{at}: solve_general after refusal: {xh:?}");
}

fn check_f64(order: FlagOrder, uplo: FlagUpLo, referenced: bool) {
    let device = device(order);
    let base = finite_f64();
    let target = cell(uplo, referenced);
    let logical = with_value_f64(&base, target, f64::NAN);
    let a = make_f64(&device, 2, order, &logical);
    let at = format!("f64 {order:?} {uplo:?} referenced={referenced}");

    // SYSV factor-only (empty right-hand side)
    let b0 = empty_b_f64(&device, 2, order);
    let err = rt::linalg::solve_symmetric_f((a.view(), b0.view(), true, uplo))
        .err()
        .unwrap_or_else(|| panic!("{at}: SYSV factor-only accepted NaN"));
    assert_nonfinite_error(&err, &format!("{at} SYSV"));
    assert_f64_unchanged(&device, &a, &logical, &format!("{at} SYSV"));
    assert_context_usable(&device, &format!("{at} SYSV"));

    // direct SYTRF builder
    let err = DSYTRF::default()
        .a(a.view())
        .uplo(uplo)
        .build()
        .rstsr_unwrap()
        .run()
        .err()
        .unwrap_or_else(|| panic!("{at}: direct SYTRF builder accepted NaN"));
    assert_nonfinite_error(&err, &format!("{at} SYTRF"));
    assert_f64_unchanged(&device, &a, &logical, &format!("{at} SYTRF"));
    assert_context_usable(&device, &format!("{at} SYTRF"));

    // LDL goes through the same SYTRF seam
    let err = rt::linalg::ldl_f((a.view(), true, uplo)).err().unwrap_or_else(|| panic!("{at}: ldl accepted NaN"));
    assert_nonfinite_error(&err, &format!("{at} LDL"));
    assert_f64_unchanged(&device, &a, &logical, &format!("{at} LDL"));
    assert_context_usable(&device, &format!("{at} LDL"));
}

#[test]
fn f64_sytrf_sysv_ldl_refuse_nonfinite_in_both_triangles() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        for uplo in [Lower, Upper] {
            for referenced in [true, false] {
                check_f64(order, uplo, referenced);
            }
        }
    }
}

#[test]
fn c64_symmetric_sytrf_sysv_ldl_refuse_nonfinite_in_both_triangles() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let device = device(order);
        for uplo in [Lower, Upper] {
            for referenced in [true, false] {
                let base = finite_c64();
                let target = cell(uplo, referenced);
                let logical = with_value_c64(&base, target, c64::new(f64::NAN, 0.0));
                let a = make_c64(&device, 2, order, &logical);
                let at = format!("c64 {order:?} {uplo:?} referenced={referenced}");

                let b0 = empty_b_c64(&device, 2, order);
                let err = rt::linalg::solve_symmetric_f((a.view(), b0.view(), false, uplo))
                    .err()
                    .unwrap_or_else(|| panic!("{at}: SYSV factor-only accepted NaN"));
                assert_nonfinite_error(&err, &format!("{at} SYSV"));
                assert_c64_unchanged(&device, &a, &logical, &format!("{at} SYSV"));
                assert_context_usable(&device, &format!("{at} SYSV"));

                let err = ZSYTRF::default()
                    .a(a.view())
                    .uplo(uplo)
                    .build()
                    .rstsr_unwrap()
                    .run()
                    .err()
                    .unwrap_or_else(|| panic!("{at}: direct SYTRF builder accepted NaN"));
                assert_nonfinite_error(&err, &format!("{at} SYTRF"));
                assert_c64_unchanged(&device, &a, &logical, &format!("{at} SYTRF"));
                assert_context_usable(&device, &format!("{at} SYTRF"));

                let err = rt::linalg::ldl_f((a.view(), false, uplo))
                    .err()
                    .unwrap_or_else(|| panic!("{at}: ldl accepted NaN"));
                assert_nonfinite_error(&err, &format!("{at} LDL"));
                assert_c64_unchanged(&device, &a, &logical, &format!("{at} LDL"));
                assert_context_usable(&device, &format!("{at} LDL"));
            }
        }
    }
}

#[test]
fn f32_supported_solve_refuses_nonfinite_before_factorization() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let device = device(order);
        for uplo in [Lower, Upper] {
            for referenced in [true, false] {
                let target = cell(uplo, referenced);
                let mut logical = vec![4.0f32, 1.0, 1.0, 3.0];
                logical[target.0 * 2 + target.1] = f32::NAN;
                let data = storage_order(&logical, 2, order);
                let a = match order {
                    RowMajor => rt::asarray((data, [2, 2].c(), &device)),
                    ColMajor => rt::asarray((data, [2, 2].f(), &device)),
                };
                let a = a.into_dim::<Ix2>();
                let b_data = vec![1.0f32, 2.0];
                let b = match order {
                    RowMajor => rt::asarray((b_data, [2, 1].c(), &device)),
                    ColMajor => rt::asarray((b_data, [2, 1].f(), &device)),
                };
                let b = b.into_dim::<Ix2>();
                let b_expected = host_nd(&b);
                let at = format!("f32 solve {order:?} {uplo:?} referenced={referenced}");

                let err = rt::linalg::solve_symmetric_f((a.view(), b.view(), true, uplo))
                    .err()
                    .unwrap_or_else(|| panic!("{at}: f32 SYSV solve accepted NaN"));
                assert_nonfinite_error(&err, &at);
                let a_host = host_nd(&a);
                assert_eq!(
                    a_host.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    logical.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{at}: refusal modified A"
                );
                assert_eq!(host_nd(&b), b_expected, "{at}: refusal modified B");
                assert!(
                    rstsr_hip::prelude::linalg::poisoned_f(&device).rstsr_unwrap().is_none(),
                    "{at}: failure recorded"
                );
                assert_context_usable(&device, &at);
            }
        }
    }
}

fn referenced_symmetric<T: Clone>(logical: &[T], n: usize, uplo: FlagUpLo) -> Vec<T> {
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let (si, sj) = match uplo {
                Upper => {
                    if i <= j {
                        (i, j)
                    } else {
                        (j, i)
                    }
                },
                Lower => {
                    if i >= j {
                        (i, j)
                    } else {
                        (j, i)
                    }
                },
            };
            out.push(logical[si * n + sj].clone());
        }
    }
    out
}

/// Reconstruct from the raw LDL outputs: RSTSR's contract is `A = lu @ d @ luᵀ`
/// (the returned `perm` describes which rows of `lu` are the triangular factor,
/// not a permutation to apply before multiplying).
fn reconstruct_f64(
    device: &DeviceHip,
    lu: &Tensor<f64, DeviceHip, Ix2>,
    d: &Tensor<f64, DeviceHip, Ix2>,
    n: usize,
) -> Vec<f64> {
    let lu_t = rt::asarray((host_nd(lu), [n, n].c(), device)).into_dim::<Ix2>();
    let dd = rt::asarray((host_nd(d), [n, n].c(), device)).into_dim::<Ix2>();
    let product = rt::matmul(rt::matmul(lu_t.view(), dd.view()), lu_t.view().into_reverse_axes());
    host_nd(&product)
}

fn reconstruct_c64(
    device: &DeviceHip,
    lu: &Tensor<c64, DeviceHip, Ix2>,
    d: &Tensor<c64, DeviceHip, Ix2>,
    n: usize,
) -> Vec<c64> {
    let lu_t = rt::asarray((host_nd(lu), [n, n].c(), device)).into_dim::<Ix2>();
    let dd = rt::asarray((host_nd(d), [n, n].c(), device)).into_dim::<Ix2>();
    let product = rt::matmul(rt::matmul(lu_t.view(), dd.view()), lu_t.view().into_reverse_axes());
    host_nd(&product)
}

#[test]
fn finite_garbage_still_factors_and_reconstructs() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let device = device(order);
        for uplo in [Lower, Upper] {
            let unreferenced = cell(uplo, false);
            let referenced = cell(uplo, true);
            for (name, target, value) in [("unreferenced", unreferenced, 1.0e30f64), ("referenced", referenced, 5.0f64)]
            {
                // f64
                let base = finite_f64();
                let logical = with_value_f64(&base, target, value);
                let expected = referenced_symmetric(&logical, 2, uplo);
                let a = make_f64(&device, 2, order, &logical);
                let result = rt::linalg::ldl_f((a.view(), true, uplo))
                    .unwrap_or_else(|e| panic!("f64 {name} finite garbage rejected, {order:?} {uplo:?}: {e}"));
                let product = reconstruct_f64(&device, &result.lu, &result.d, 2);
                for (got, want) in product.iter().zip(&expected) {
                    assert!((got - want).abs() < 1e-12, "f64 {name} reconstruction, {order:?} {uplo:?}: {product:?}");
                }
                assert_context_usable(&device, &format!("f64 {name} finite garbage"));

                // c64 symmetric
                let base = finite_c64();
                let logical = with_value_c64(&base, target, c64::new(value, 0.0));
                let expected = referenced_symmetric(&logical, 2, uplo);
                let a = make_c64(&device, 2, order, &logical);
                let result = rt::linalg::ldl_f((a.view(), false, uplo))
                    .unwrap_or_else(|e| panic!("c64 {name} finite garbage rejected, {order:?} {uplo:?}: {e}"));
                let product = reconstruct_c64(&device, &result.lu, &result.d, 2);
                for (got, want) in product.iter().zip(&expected) {
                    assert!((got - want).norm() < 1e-12, "c64 {name} reconstruction, {order:?} {uplo:?}: {product:?}");
                }
                assert_context_usable(&device, &format!("c64 {name} finite garbage"));
            }
        }
    }
}
