//! Residual-based `f32` complex-symmetric `solve_symmetric` coverage (a dtype the
//! shared `linalg_func` body, f64/c64 only, does not reach) and the expected `c32`
//! refusal: hipSOLVER's complex `sytrs` solve returns silent NaN results for
//! `nrhs >= 3` with the lower triangle, so HIP refuses every `c32` solve with a
//! right-hand side before the inputs change. The 6x6 manifest-family fixture,
//! `nrhs` 1..=4, both triangles and both device orders; every result is checked
//! for NaN, against the `solve_general` oracle and through the `A X = B`
//! residual, with the failure-record slot kept clean.

use num::Complex;
use rstsr::prelude::*;
use rstsr_hip::prelude::DeviceHip;
use rstsr_hip::prelude_dev::*;
use rstsr_test_manifest::get_vec;

use crate::host_nd;

#[allow(non_camel_case_types)]
type c32 = Complex<f32>;

fn device(order: FlagOrder) -> DeviceHip {
    let mut device = DeviceHip::default();
    device.set_default_order(order);
    device
}

fn f32_fixture(device: &DeviceHip, c: char) -> Tensor<f32, DeviceHip, Ix2> {
    let n = 6usize;
    let base = rt::asarray((get_vec::<f32>(c)[..n * n].to_vec(), [n, n].c(), device)).into_dim::<Ix2>();
    let t = base.view().into_reverse_axes().to_owned();
    base + t
}

fn c32_fixture(device: &DeviceHip, c: char) -> Tensor<c32, DeviceHip, Ix2> {
    let n = 6usize;
    let base = rt::asarray((get_vec::<c32>(c)[..n * n].to_vec(), [n, n].c(), device)).into_dim::<Ix2>();
    let t = base.view().into_reverse_axes().to_owned();
    base + t
}

#[test]
fn f32_symmetric_solve_residuals() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let device = device(order);
        let n = 6usize;
        let s = f32_fixture(&device, 'a');
        let b_all = get_vec::<f32>('b')[..n * 4].to_vec();
        let mut worst_residual = 0.0f64;
        let mut worst_oracle = 0.0f64;
        for nrhs in 1..=4usize {
            let b = rt::asarray((b_all[..n * nrhs].to_vec(), [n, nrhs].c(), &device)).into_dim::<Ix2>();
            for uplo in [Lower, Upper] {
                let x = rt::linalg::solve_symmetric_f((s.view(), b.view(), false, uplo))
                    .unwrap_or_else(|e| panic!("solve failed, nrhs {nrhs}, {uplo:?}: {e}"));
                assert_eq!(x.shape(), &[n, nrhs], "x shape, nrhs {nrhs}, {uplo:?}");
                assert!(!host_nd(&x).iter().any(|v: &f32| v.is_nan()), "NaN in x, nrhs {nrhs}, {uplo:?}");
                let ax = rt::matmul(s.view(), x.view().into_dim::<Ix2>());
                let ax_h = host_nd(&ax);
                let b_h = host_nd(&b);
                worst_residual =
                    worst_residual.max(ax_h.iter().zip(&b_h).map(|(&x, &y)| (x - y) as f64).fold(0.0f64, f64::max));
                // the general solve is the oracle of the symmetric one
                let x_ref = rt::linalg::solve_general((s.view(), b.view()));
                let x_h = host_nd(&x);
                let r_h = host_nd(&x_ref);
                worst_oracle =
                    worst_oracle.max(x_h.iter().zip(&r_h).map(|(&x, &y)| (x - y) as f64).fold(0.0f64, f64::max));
                assert!(
                    rstsr_hip::prelude::linalg::poisoned_f(&device).rstsr_unwrap().is_none(),
                    "solve recorded a failure, nrhs {nrhs}, {uplo:?}"
                );
            }
        }
        assert!(worst_residual < 2e-4, "f32 {order:?}: residual {worst_residual} above 2e-4");
        assert!(worst_oracle < 2e-4, "f32 {order:?}: oracle gap {worst_oracle} above 2e-4");
        println!("f32 {order:?}: worst residual {worst_residual:.3e}, worst oracle gap {worst_oracle:.3e}");
    }
}

#[test]
fn c32_symmetric_solve_refused_before_input_change() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let device = device(order);
        let n = 6usize;
        let s = c32_fixture(&device, 'a');
        let s_data = host_nd(&s);
        let b = rt::asarray((get_vec::<c32>('b')[..n * 3].to_vec(), [n, 3].c(), &device)).into_dim::<Ix2>();
        let b_data = host_nd(&b);

        let err = rt::linalg::solve_symmetric_f((s.view(), b.view(), false))
            .err()
            .unwrap_or_else(|| panic!("c32 symmetric solve unexpectedly succeeded, {order:?}"));
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}, {order:?}");
        assert_eq!(host_nd(&s), s_data, "refusal modified A, {order:?}");
        assert!(host_nd(&b) == b_data, "refusal modified B, {order:?}");
        assert!(
            rstsr_hip::prelude::linalg::poisoned_f(&device).rstsr_unwrap().is_none(),
            "the refusal recorded a failure, {order:?}"
        );
    }
}
