//! HIP GEMM workspace behavior: no user workspace for classic/`cublasGemmEx`, and the
//! c64 `cho_factor` residual regression that motivated it.

use num::Complex;
use rstsr::prelude::*;
use rstsr_core::prelude_dev::fingerprint;
use rstsr_hip::flags::CudaRuntimeFlags;
use rstsr_hip::matmul::MatMulDrivers;
use rstsr_hip::prelude::DeviceHip;
use rstsr_hip::prelude_dev::*;
use rstsr_test_manifest::get_vec;

use crate::host_nd;

#[test]
fn c64_upper_cho_factor_residual_after_fingerprint() {
    require_device!();
    let mut device = DeviceHip::default();
    device.set_default_order(RowMajor);
    let n = 1024usize;
    let b_vec = get_vec::<Complex<f64>>('b');
    let a = rt::asarray((b_vec[..n * n].to_vec(), [n, n].c(), &device)).into_dim::<Ix2>();

    let factors = rt::linalg::cho_factor(&a);
    let _ = fingerprint(&factors.c);

    let l = factors.c.view();
    let lc = l.view().conj();
    let lh = lc.t();
    let llh = &l % lh;
    assert!(rt::allclose(llh.view(), a.view(), (1e-8, 1e-8)), "L L^H does not match A");

    let factors = rt::linalg::cho_factor((&a, Upper));
    let _ = fingerprint(&factors.c);
    let u = &factors.c;
    let uc = u.view().conj();
    let uh = uc.t();
    let uhu = &uh % u.view();
    assert!(rt::allclose(uhu.view(), a.view(), (1e-8, 1e-8)), "U^H U does not match A");
    let host = host_nd(&uhu);
    let expected = b_vec[n * n - 1];
    assert!(
        (host[host.len() - 1] - expected).norm() < 1e-8,
        "residual (1023, 1023) = {:?}, expected {:?}",
        host[host.len() - 1],
        expected
    );
}

#[test]
fn c64_gemm_resolution_reports_no_user_workspace() {
    require_device!();
    let device = DeviceHip::default();
    let bytes =
        device.gemm_workspace_requirement_f::<Complex<f64>, Complex<f64>, Complex<f64>>(64, 64, 64, 1).rstsr_unwrap();
    assert_eq!(bytes, 0, "HIP cublasGemmEx must not request a user workspace");
}

#[test]
fn classic_typed_gemm_resolution_reports_no_user_workspace() {
    require_device!();
    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = MatMulDrivers::CUBLAS;
    let device = DeviceHip::default().with_flags(flags);
    let bytes =
        device.gemm_workspace_requirement_f::<Complex<f64>, Complex<f64>, Complex<f64>>(64, 64, 64, 1).rstsr_unwrap();
    assert_eq!(bytes, 0, "HIP classic typed GEMM must not request a user workspace");
}
