//! Standard GEEV hardware contracts: paired signs, residuals, homogeneous
//! spectra, storage orders, empty inputs and named refusals.

use num::Complex;
use rstsr::prelude::linalg::{EigSide, Homogeneous};
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;

use crate::host_nd;

fn check_dtype<T>()
where
    T: rstsr_cuda::dtype::CudaDType
        + rstsr_cuda::driver_impl::cusolver::eig::xgeev::CudaGeevFloat
        + num::complex::ComplexFloat,
    Complex<T::Real>: rstsr_cuda::dtype::CudaDType,
{
    let dev = DeviceCuda::default();
    let a = rt::asarray((vec![0.0, -1.0, 1.0, 0.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
    for order in [RowMajor, ColMajor] {
        let mut dev = dev.clone();
        let mut flags = rstsr_cuda::prelude_dev::CudaRuntimeFlags::default();
        flags.linalg_check_info = true;
        dev = dev.with_flags(flags);
        dev.set_default_order(order);
        let a = rt::asarray((vec![0.0, -1.0, 1.0, 0.0], [2, 2].c(), &dev)).into_dim::<Ix2>().into_contig(order);
        let r = rt::linalg::eig(a.view());
        let w = host_nd(&r.eigenvalues);
        let v = host_nd(r.right.as_ref().unwrap());
        assert_eq!(w.len(), 2);
        assert!(w.iter().any(|z| (z - Complex::new(0.0, 1.0)).norm() < 1e-5), "{order:?}: {w:?}");
        assert!(w.iter().any(|z| (z - Complex::new(0.0, -1.0)).norm() < 1e-5));
        for j in 0..2 {
            let norm = (0..2).map(|i| v[i * 2 + j].norm_sqr()).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
            for i in 0..2 {
                let av = if i == 0 { -v[2 + j] } else { v[j] };
                assert!((av - w[j] * v[i * 2 + j]).norm() < 1e-5);
            }
        }
        let h = rt::linalg::eigvals((a.view(), Homogeneous));
        assert_eq!(h.shape(), &[2, 2]);
        let h = host_nd(&h);
        assert!(h[2..].iter().all(|&z| z == Complex::new(1.0, 0.0)));
        let e = rt::linalg::eigvals(a.view());
        assert_eq!(host_nd(&e), w);
        let empty: Tensor<T, DeviceCuda, IxD> = rt::zeros(([0usize, 0].c(), &dev));
        assert_eq!(rt::linalg::eigvals(empty.view()).shape(), &[0]);
        assert!(rt::linalg::eig_f((empty.view(), EigSide::Left)).is_err());
        assert!(rt::linalg::eigvals_f((empty.view(), empty.view())).is_err());
        let r = rt::linalg::eig_f((a.view(), EigSide::Left)).err().unwrap();
        assert!(r.to_string().contains("UnImplemented"), "{r}");
    }
    let _ = a;
}

#[test]
fn standard_eig_all_dtypes_both_orders() {
    require_cuda!();
    check_dtype::<f32>();
    check_dtype::<f64>();
    check_dtype::<Complex<f32>>();
    check_dtype::<Complex<f64>>();
}

#[test]
fn standard_eig_preserves_mutable_ownership_and_refuses_unsupported_forms() {
    require_cuda!();
    let dev = DeviceCuda::default();
    let mut a = rt::asarray((vec![0.0, -1.0, 1.0, 0.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
    let ptr = a.raw().device_ptr() as usize;
    let r = rt::linalg::eig(a.view_mut());
    assert_eq!(a.raw().device_ptr() as usize, ptr);
    assert_eq!(r.right.as_ref().unwrap().shape(), &[2, 2]);
    let b = rt::asarray((vec![1.0, 0.0, 0.0, 1.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
    for err in [
        rt::linalg::eig_f((a.view(), b.view())).err().unwrap(),
        rt::linalg::eig_f((a.view(), EigSide::Both)).err().unwrap(),
        rt::linalg::eigvals_f((a.view(), b.view(), Homogeneous)).err().unwrap(),
    ] {
        assert!(err.to_string().contains("UnImplemented"), "{err}");
    }
}

#[cfg(feature = "alloc_trace")]
#[test]
fn standard_eig_allocation_witness() {
    require_cuda!();
    let dev = DeviceCuda::default();
    let a = rt::asarray((vec![0.0, -1.0, 1.0, 0.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
    drop(rt::linalg::eig(a.view()));
    witness!(2, "read-only eig keeps w and vr alive", rt::linalg::eig(a.view()));
    let mut a = a;
    drop(rt::linalg::eig(a.view_mut()));
    witness!(2, "mutable eig keeps w and vr alive", rt::linalg::eig(a.view_mut()));
}
