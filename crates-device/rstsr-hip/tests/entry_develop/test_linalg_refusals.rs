//! Expected HIP refusals for the real and complex SYSV solve with a right-hand side and the
//! complex Hermitian LDL/solve entries, plus the real-symmetric controls.

use num::Complex;
use rstsr::prelude::*;
use rstsr_hip::linalg::lapack_solve::sysv::DSYSV;
use rstsr_hip::prelude::DeviceHip;
use rstsr_hip::prelude_dev::*;

use crate::host_nd;

fn device() -> DeviceHip {
    let mut device = DeviceHip::default();
    device.set_default_order(RowMajor);
    device
}

fn c64(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

#[test]
fn f64_solve_symmetric_refused_before_input_change() {
    require_device!();
    let device = device();
    let a_data = vec![4.0f64, 1.0, 1.0, 3.0];
    let b_data = vec![1.0f64, 2.0];
    let a = rt::asarray((a_data.clone(), [2, 2].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((b_data.clone(), [2, 1].c(), &device)).into_dim::<Ix2>();

    let err = rt::linalg::solve_symmetric_f((a.view(), b.view())).expect_err("f64 solve_symmetric refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    assert_eq!(host_nd(&a), a_data, "solve_symmetric refusal modified A");
    assert_eq!(host_nd(&b), b_data, "solve_symmetric refusal modified B");

    // nrhs == 0 still factors; f64 ldl stays available.
    let b0 = rt::asarray((Vec::<f64>::new(), [2, 0].c(), &device)).into_dim::<Ix2>();
    let run = DSYSV::default().a(a.view()).b(b0.view()).uplo(Lower).build().rstsr_unwrap().run();
    assert!(run.is_ok(), "f64 SYSV nrhs == 0 refused");
    assert!(rt::linalg::ldl_f(a.view()).is_ok(), "f64 ldl refused");
}

#[test]
fn c64_hermitian_solve_symmetric_refused() {
    require_device!();
    let device = device();
    let a_data = vec![c64(2.0, 0.0), c64(1.0, -1.0), c64(1.0, 1.0), c64(2.0, 0.0)];
    let b_data = vec![c64(1.0, 0.0), c64(0.0, 0.0)];
    let a = rt::asarray((a_data.clone(), [2, 2].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((b_data.clone(), [2, 1].c(), &device)).into_dim::<Ix2>();

    let err = rt::linalg::solve_symmetric_f((a.view(), b.view())).expect_err("c64 Hermitian solve refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    assert_eq!(host_nd(&a), a_data, "Hermitian refusal modified A");
    assert_eq!(host_nd(&b), b_data, "Hermitian refusal modified B");
}

#[test]
fn c64_hermitian_ldl_refused() {
    require_device!();
    let device = device();
    let a_data = vec![c64(2.0, 0.0), c64(1.0, -1.0), c64(1.0, 1.0), c64(2.0, 0.0)];
    let a = rt::asarray((a_data.clone(), [2, 2].c(), &device)).into_dim::<Ix2>();

    let err = match rt::linalg::ldl_f(a.view()) {
        Ok(_) => panic!("c64 Hermitian ldl unexpectedly succeeded"),
        Err(err) => err,
    };
    let msg = format!("{err:?}");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{msg}");
    assert!(msg.contains("Xhetrf"), "{msg}");
    assert_eq!(host_nd(&a), a_data, "ldl refusal modified A");
}

#[test]
fn c64_symmetric_ldl_remains_supported() {
    require_device!();
    let device = device();
    let a_data = vec![c64(2.0, 0.0), c64(1.0, 1.0), c64(1.0, 1.0), c64(3.0, 0.0)];
    let a = rt::asarray((a_data, [2, 2].c(), &device)).into_dim::<Ix2>();
    assert!(rt::linalg::ldl_f((a.view(), false, Lower)).is_ok(), "c64 symmetric ldl refused");
}

#[test]
fn c64_symmetric_solve_refused_before_input_change() {
    require_device!();
    let device = device();
    let a_data = vec![c64(2.0, 0.0), c64(1.0, 1.0), c64(1.0, 1.0), c64(3.0, 0.0)];
    let b_data = vec![c64(1.0, 0.0), c64(0.0, 0.0)];
    let a = rt::asarray((a_data.clone(), [2, 2].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((b_data, [2, 1].c(), &device)).into_dim::<Ix2>();

    // HIP's complex-symmetric SYSV solve returns silent NaN results (no failure
    // record) for larger right-hand sides, so every c64 solve with a right-hand
    // side is refused before the inputs change; factor-only and LDL stay enabled
    let err = rt::linalg::solve_symmetric_f((a.view(), b.view(), false)).expect_err("c64 symmetric solve refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    assert_eq!(host_nd(&a), a_data, "symmetric refusal modified A");
    assert!(host_nd(&b).iter().all(|v| !v.re.is_nan() && !v.im.is_nan()), "refusal NaNed B");
}
