//! The generic Hermitian-indefinite solve `cusolverDnXhetrs` (CUDA >= 13.4):
//! the second half of the Hermitian complex `sysv`, the counterpart of the
//! generic `Xhetrf` factors.
//!
//! The file name carries the route: `xhetrs` calls the generic entry, and the
//! legacy family has no `?hetrs`. Unlike `Xsytrs`, this entry takes the
//! generic API's option structure (`params`).

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::x_symbol::hermitian_solve_entry;
use crate::cusolver_wrap::{flags, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;
use core::ffi::c_void;

/// Solve `A X = B` for the `Xhetrf` factors of `A`: the workspace query, the
/// pair of byte workspaces, then the call — enqueued on the device's stream;
/// `info` is written to device memory.
///
/// # Safety
/// `a`, `ipiv`, `b`, the workspace pair and `info` live on the device's
/// stream: `a` the `[n, n]` column-major factor through `lda`, `ipiv` its `n`
/// pivots, `b` the `[n, nrhs]` column-major right-hand side through `ldb`
/// (overwritten by the solution).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn hetrs_solve<T: CudaBlasFloat + CusolverScalar>(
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
    let entry = hermitian_solve_entry()?;
    run_cusolver_with_rules::<T>(device, "hetrs", |raw_handle| {
        let params = Params::new_f()?;
        let mut device_bytes = 0;
        let mut host_bytes = 0;
        // SAFETY: live operands; the sizes are host outputs (the pointers are
        // read for alignment only)
        let status = unsafe {
            (entry.buffer_size)(
                raw_handle,
                params.cu(),
                flags::uplo(uplo),
                i64::try_from(n)?,
                i64::try_from(nrhs)?,
                T::CUDA_DATA_TYPE,
                a.cast::<c_void>(),
                i64::try_from(lda)?,
                ipiv,
                T::CUDA_DATA_TYPE,
                b.cast::<c_void>(),
                i64::try_from(ldb)?,
                &mut device_bytes,
                &mut host_bytes,
            )
        };
        if let Some(status) = check_or_decline("hetrs buffer size", status)? {
            return Ok(CusolverCallOutcome::Declined(status));
        }
        // allocate the pair (a failed allocation is the CPU's `-1010`)
        let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
        // SAFETY: the caller guarantees live operands and the workspace pair
        let status = unsafe {
            (entry.solve)(
                raw_handle,
                params.cu(),
                flags::uplo(uplo),
                i64::try_from(n)?,
                i64::try_from(nrhs)?,
                T::CUDA_DATA_TYPE,
                a.cast::<c_void>(),
                i64::try_from(lda)?,
                ipiv,
                T::CUDA_DATA_TYPE,
                b.cast::<c_void>(),
                i64::try_from(ldb)?,
                workspace.device_ptr_mut(),
                workspace.device_bytes(),
                workspace.host_ptr_mut(),
                workspace.host_bytes(),
                info.device_ptr(),
            )
        };
        Ok(match check_or_decline("hetrs", status)? {
            None => CusolverCallOutcome::Ran,
            Some(status) => CusolverCallOutcome::Declined(status),
        })
    })
}
