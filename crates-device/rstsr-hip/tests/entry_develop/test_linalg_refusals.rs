//! Expected HIP refusals for the real f64 SYSV solve and complex Hermitian LDL/solve entries,
//! plus the real-symmetric controls.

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
    require_hip!();
    let device = device();
    let a_data = vec![4.0f64, 1.0, 1.0, 3.0];
    let b_data = vec![1.0f64, 2.0];
    let a = rt::asarray((a_data.clone(), [2, 2].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((b_data.clone(), [2, 1].c(), &device)).into_dim::<Ix2>();

    let err = rt::linalg::solve_symmetric_f((a.view(), b.view())).err().expect("f64 solve_symmetric refused");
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
    require_hip!();
    let device = device();
    let a_data = vec![c64(2.0, 0.0), c64(1.0, -1.0), c64(1.0, 1.0), c64(2.0, 0.0)];
    let b_data = vec![c64(1.0, 0.0), c64(0.0, 0.0)];
    let a = rt::asarray((a_data.clone(), [2, 2].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((b_data.clone(), [2, 1].c(), &device)).into_dim::<Ix2>();

    let err = rt::linalg::solve_symmetric_f((a.view(), b.view())).err().expect("c64 Hermitian solve refused");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    assert_eq!(host_nd(&a), a_data, "Hermitian refusal modified A");
    assert_eq!(host_nd(&b), b_data, "Hermitian refusal modified B");
}

#[test]
fn c64_hermitian_ldl_refused() {
    require_hip!();
    let device = device();
    let a_data = vec![c64(2.0, 0.0), c64(1.0, -1.0), c64(1.0, 1.0), c64(2.0, 0.0)];
    let a = rt::asarray((a_data.clone(), [2, 2].c(), &device)).into_dim::<Ix2>();

    let err = rt::linalg::ldl_f(a.view()).err().expect("c64 Hermitian ldl refused");
    let msg = format!("{err:?}");
    assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{msg}");
    assert!(msg.contains("Xhetrf"), "{msg}");
    assert_eq!(host_nd(&a), a_data, "ldl refusal modified A");
}

#[test]
fn c64_symmetric_ldl_remains_supported() {
    require_hip!();
    let device = device();
    let a_data = vec![c64(2.0, 0.0), c64(1.0, 1.0), c64(1.0, 1.0), c64(3.0, 0.0)];
    let a = rt::asarray((a_data, [2, 2].c(), &device)).into_dim::<Ix2>();
    assert!(rt::linalg::ldl_f((a.view(), false, Lower)).is_ok(), "c64 symmetric ldl refused");
}

#[test]
fn c64_symmetric_solve_remains_supported() {
    require_hip!();
    let device = device();
    let a_data = vec![c64(2.0, 0.0), c64(1.0, 1.0), c64(1.0, 1.0), c64(3.0, 0.0)];
    let b_data = vec![c64(1.0, 0.0), c64(0.0, 0.0)];
    let a = rt::asarray((a_data, [2, 2].c(), &device)).into_dim::<Ix2>();
    let b = rt::asarray((b_data, [2, 1].c(), &device)).into_dim::<Ix2>();
    let x = rt::linalg::solve_symmetric_f((a.view(), b.view(), false)).rstsr_unwrap();
    let x = host_nd(&x);
    let expected = [c64(0.45, 0.15), c64(-0.10, -0.20)];
    assert_eq!(x.len(), 2);
    assert!((x[0] - expected[0]).norm() < 1e-6, "{x:?}");
    assert!((x[1] - expected[1]).norm() < 1e-6, "{x:?}");
}
