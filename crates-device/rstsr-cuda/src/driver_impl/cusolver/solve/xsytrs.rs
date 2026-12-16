//! The `cusolverDnXsytrs` solve: the second half of `sysv`, the twin of
//! `driver_impl/lapack/solve/sysv.rs` reached through the CPU's `?sysv` arm.
//!
//! This file is a machine-layer call, not a tier-for-tier translation: the
//! CPU has no `?sytrs` translation (its `sysv` calls `?sysv`), and the device
//! composes the two halves the generic API splits — the legacy `?sytrf`
//! factorization (i32 pivots, typed) and this 64-bit solve (i64 pivots). The
//! entry is ungated on every supported toolkit but has no `params` argument
//! and no device/host workspace choice to make: the byte workspaces are sized
//! by its `bufferSize` entry and the device side is floored at one byte, while
//! the host pin is skipped when the query asks for none, as `XWorkspace` does
//! for the other generic entries.
//!
//! `dataTypeA` and `dataTypeB` are both the operand type
//! ([`CusolverScalar::CUDA_DATA_TYPE`]); the library requires them equal,
//! and the pivot array is i64 by contract. `info` is argument-error only
//! (`devInfo = -i`), which is why the caller's slot keeps the factorization's
//! singularity in its own slot.
//!
//! The file name carries the route: `xsytrs` calls the generic entry, and a
//! legacy fallback would be `sytrs.rs`.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{flags, CusolverScalar, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
use cudarc::cusolver::sys::{cusolverDnXsytrs, cusolverDnXsytrs_bufferSize};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// Solve `A X = B` for the `?sytrf` factors of `A`: the workspace query, the
/// pair of byte workspaces, then the call — enqueued on the device's stream;
/// `info` is written to device memory.
///
/// # Safety
/// `a`, `ipiv`, `b`, the workspace pair and `info` live on the device's
/// stream: `a` the `[n, n]` column-major factor through `lda`, `ipiv` its `n`
/// pivots widened to i64, `b` the `[n, nrhs]` column-major right-hand side
/// through `ldb` (overwritten by the solution).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sytrs_solve<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    uplo: FlagUpLo,
    n: usize,
    nrhs: usize,
    a: *const T,
    lda: usize,
    ipiv: *const i64,
    b: *mut T,
    ldb: usize,
    info: &InfoSlot,
) -> Result<()> {
    run_cusolver_with_rules::<T>(device, "sytrs", |raw_handle| {
        let mut device_bytes = 0;
        let mut host_bytes = 0;
        // SAFETY: live operands; the sizes are host outputs (the pointers are
        // read for alignment only)
        let status = unsafe {
            cusolverDnXsytrs_bufferSize(
                raw_handle,
                flags::uplo(uplo),
                i64::try_from(n)?,
                i64::try_from(nrhs)?,
                T::CUDA_DATA_TYPE,
                a.cast::<core::ffi::c_void>(),
                i64::try_from(lda)?,
                ipiv,
                T::CUDA_DATA_TYPE,
                b.cast::<core::ffi::c_void>(),
                i64::try_from(ldb)?,
                &mut device_bytes,
                &mut host_bytes,
            )
        };
        if let Some(status) = check_or_decline("sytrs buffer size", status)? {
            return Ok(CusolverCallOutcome::Declined(status));
        }
        // allocate the pair (a failed allocation is the CPU's `-1010`)
        let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
        // SAFETY: the caller guarantees live operands and the workspace pair
        let status = unsafe {
            cusolverDnXsytrs(
                raw_handle,
                flags::uplo(uplo),
                i64::try_from(n)?,
                i64::try_from(nrhs)?,
                T::CUDA_DATA_TYPE,
                a.cast::<core::ffi::c_void>(),
                i64::try_from(lda)?,
                ipiv,
                T::CUDA_DATA_TYPE,
                b.cast::<core::ffi::c_void>(),
                i64::try_from(ldb)?,
                workspace.device_ptr_mut(),
                workspace.device_bytes(),
                workspace.host_ptr_mut(),
                workspace.host_bytes(),
                info.device_ptr(),
            )
        };
        Ok(match check_or_decline("sytrs", status)? {
            None => CusolverCallOutcome::Ran,
            Some(status) => CusolverCallOutcome::Declined(status),
        })
    })
}
