//! The `cusolverDnXgetrs` solve given a factorization: the second half of
//! `gesv` and `getri`, and the twin of the CPU's `?getrs` inside
//! `driver_impl/lapack/solve/{gesv,getri}.rs` — a machine-layer call, not a
//! tier-for-tier translation, because the CPU has no `?getrs` translation
//! (LAPACK's `gesv` and `getri` call it internally).
//!
//! The entry is ungated on every supported toolkit and takes no workspace: the
//! `params` handle and the operand types are all it needs, and its pivots are
//! the generic API's `i64`. `info` is argument-error only (`devInfo = -i`),
//! which is why the caller keeps the factorization's verdict in its own slot.
//!
//! The file name carries the route: `xgetrs` calls the generic entry, and a
//! legacy fallback would be `getrs.rs`.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{flags, CusolverScalar, Params};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
use cudarc::cusolver::sys::cusolverDnXgetrs;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// Solve `A X = B` (or its transpose) for the factors of `A`, enqueued on the
/// device's stream; `info` is written to device memory.
///
/// # Safety
/// `a`, `ipiv`, `b` and `info` live on the device's stream: `a` the `[n, n]`
/// column-major factor through `lda`, `ipiv` its `n` pivots, `b` the
/// `[n, nrhs]` column-major right-hand side through `ldb` (overwritten by the
/// solution).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn getrs_solve<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    trans: FlagTrans,
    n: usize,
    nrhs: usize,
    a: *const T,
    lda: usize,
    ipiv: *const i64,
    b: *mut T,
    ldb: usize,
    info: &InfoSlot,
) -> Result<()> {
    run_cusolver_with_rules::<T>(device, "getrs", |raw_handle| {
        let params = Params::new_f()?;
        // SAFETY: the caller guarantees live operands
        let status = unsafe {
            cusolverDnXgetrs(
                raw_handle,
                params.cu(),
                flags::trans(trans)?,
                i64::try_from(n)?,
                i64::try_from(nrhs)?,
                T::CUDA_DATA_TYPE,
                a.cast::<core::ffi::c_void>(),
                i64::try_from(lda)?,
                ipiv,
                T::CUDA_DATA_TYPE,
                b.cast::<core::ffi::c_void>(),
                i64::try_from(ldb)?,
                info.device_ptr(),
            )
        };
        Ok(match check_or_decline("getrs", status)? {
            None => CusolverCallOutcome::Ran,
            Some(status) => CusolverCallOutcome::Declined(status),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::info::{InfoRule, InfoSlot};
    use crate::linalg::lapack_solve::getrf::DGETRF;
    use rstsr::prelude::*;

    /// The transpose operation solves `A^T x = b` from the same factors: the
    /// flag reaches the library as its `cublasOperation_t`.
    #[test]
    fn the_transpose_operation_solves_the_transposed_system() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // A = [[4, 1], [2, 3]] column-major: A^T x = [6, 7] gives x = [0.4, 2.2]
        let a = rt::asarray((vec![4.0f64, 2.0, 1.0, 3.0], [2usize, 2].f(), &device)).into_dim::<Ix2>();
        let (a, ipiv) = DGETRF::default().a(a.view()).build().rstsr_unwrap().run().rstsr_unwrap();
        let mut b = rt::asarray((vec![6.0f64, 7.0], [2usize, 1].f(), &device)).into_dim::<Ix2>();
        // the solve takes the factorization's 1-based pivots
        let pivots = ipiv.view().astype::<i64>() + 1;
        let info = InfoSlot::new_f(device.stream(), "Lapack GETRS", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: `a` holds the factors, `b` a live right-hand side
        unsafe {
            getrs_solve(
                &device,
                FlagTrans::T,
                2,
                1,
                a.view().as_ptr(),
                2,
                pivots.view().as_ptr(),
                b.view_mut().as_mut_ptr(),
                2,
                &info,
            )
            .rstsr_unwrap();
        }
        info.report(&device, b.view()).rstsr_unwrap();
        let host: Vec<f64> = crate::transfer::d2h_full(b.view().raw()).rstsr_unwrap();
        assert!((host[0] - 0.4).abs() < 1e-13, "{host:?}");
        assert!((host[1] - 2.2).abs() < 1e-13, "{host:?}");
    }
}
