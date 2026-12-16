//! Standard GEEV hardware contracts: paired signs, residuals, homogeneous
//! spectra, storage orders, empty inputs and named refusals.
//!
//! Nonfinite inputs and `info` coverage: on the probed CUDA 13.4 runtime (RTX
//! 5070 Laptop GPU, driver 595.112.07), real f64 matrices of sizes 2-4 with
//! one NaN, +Inf, -Inf, `MIN_POSITIVE`, or `MAX` in every position (145 cases),
//! and complex c64 matrices of sizes 2-4 with one NaN or +Inf in every
//! position (58 cases), all returned normally from Xgeev with `info = 0`.
//! These are CUDA observations; the contracts below do not depend on them.
//! There is no host finite check and no host `info` read-back by default:
//! nonfinite inputs pass through (CuPy-style), and no reliable vendor
//! `info > 0` case was found. The poison/raise contract of GEEV is therefore
//! covered at the kernel/report level (the pair-expansion `info` guard and
//! `InfoSlot::report`), not end-to-end through a failing Xgeev call.

use crate::backend::prelude_dev::*;
use num::{Complex, Float, One, Zero};
use rstsr::prelude::linalg::{EigSide, Homogeneous};
use rstsr::prelude::*;

use crate::host_nd;

/// Tolerance for the rotation matrix's eigenpairs, typed: a multiple of the
/// real type's machine epsilon (`f32` ≈ 3e-5, `f64` ≈ 5e-14).
fn tol<R: num::Float>() -> R {
    R::epsilon() * R::from(256).unwrap()
}

fn check_dtype<T>()
where
    T: crate::backend::dtype::CudaDType
        + crate::backend::driver_impl::cusolver::eig::xgeev::CudaGeevFloat
        + num::complex::ComplexFloat
        + Zero
        + One
        + core::ops::Neg<Output = T>,
    Complex<T::Real>: crate::backend::dtype::CudaDType,
    T::Real: core::iter::Sum<T::Real>,
{
    let dev = DeviceCuda::default();
    eprintln!("  [eig dtype {}]", core::any::type_name::<T>());
    for order in [RowMajor, ColMajor] {
        let mut dev = dev.clone();
        let mut flags = crate::backend::prelude_dev::CudaRuntimeFlags::default();
        flags.linalg_check_info = true;
        dev = dev.with_flags(flags);
        dev.set_default_order(order);
        // A = [[0, -1], [1, 0]] in the storage type itself: the rotation whose
        // spectrum is exactly ±i (typed zeros and ones, so every instantiation
        // runs its own dtype)
        let (zero, one) = (T::zero(), T::one());
        let a = rt::asarray((vec![zero, -one, one, zero], [2, 2].c(), &dev)).into_dim::<Ix2>().into_contig(order);
        let r = rt::linalg::eig(a.view());
        let w = host_nd(&r.eigenvalues);
        let v = host_nd(r.right.as_ref().unwrap());
        let (r0, i0) = (T::Real::zero(), T::Real::one());
        let tol = tol::<T::Real>();
        assert_eq!(w.len(), 2);
        assert!(w.iter().any(|z| (z - Complex::new(r0, i0)).norm() < tol), "{order:?}: {w:?}");
        assert!(w.iter().any(|z| (z - Complex::new(r0, -i0)).norm() < tol));
        for j in 0..2 {
            let norm = (0..2).map(|i| v[i * 2 + j].norm_sqr()).sum::<T::Real>().sqrt();
            assert!((norm - i0).abs() < tol);
            for i in 0..2 {
                let av = if i == 0 { -v[2 + j] } else { v[j] };
                assert!((av - w[j] * v[i * 2 + j]).norm() < tol);
            }
        }
        let h = rt::linalg::eigvals((a.view(), Homogeneous));
        assert_eq!(h.shape(), &[2, 2]);
        let h = host_nd(&h);
        assert!(h[2..].iter().all(|&z| z == Complex::new(i0, r0)));
        let e = rt::linalg::eigvals(a.view());
        assert_eq!(host_nd(&e), w);
        let empty: Tensor<T, DeviceCuda, IxD> = rt::zeros(([0usize, 0].c(), &dev));
        assert_eq!(rt::linalg::eigvals(empty.view()).shape(), &[0]);
        let err = rt::linalg::eig_f((empty.view(), EigSide::Left)).err().unwrap();
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
        let err = rt::linalg::eigvals_f((empty.view(), empty.view())).err().unwrap();
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
        let err = rt::linalg::eig_f((a.view(), EigSide::Left)).err().unwrap();
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    }
}

#[test]
fn standard_eig_all_dtypes_both_orders() {
    require_geev!();
    check_dtype::<f32>();
    check_dtype::<f64>();
    check_dtype::<Complex<f32>>();
    check_dtype::<Complex<f64>>();
}

#[test]
fn standard_eig_preserves_mutable_ownership_and_refuses_unsupported_forms() {
    require_geev!();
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
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    }
}

#[cfg(feature = "alloc_trace")]
#[test]
fn standard_eig_allocation_witness() {
    require_geev!();
    let dev = DeviceCuda::default();
    let a = rt::asarray((vec![0.0, -1.0, 1.0, 0.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
    drop(rt::linalg::eig(a.view()));
    witness!(2, "read-only eig keeps w and vr alive", rt::linalg::eig(a.view()));
    let mut a = a;
    drop(rt::linalg::eig(a.view_mut()));
    witness!(2, "mutable eig keeps w and vr alive", rt::linalg::eig(a.view_mut()));
}
