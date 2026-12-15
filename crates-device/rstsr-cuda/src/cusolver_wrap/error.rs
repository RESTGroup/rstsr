//! Error mapping from cuSOLVER statuses to RSTSR errors.

use cudarc::cusolver::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use rstsr_core::prelude_dev::*;

/// Map a cuSOLVER status to an RSTSR error, naming the stage. The status of a
/// launch-time validation failure means nothing was enqueued.
///
/// | status | variant |
/// |---|---|
/// | `NOT_SUPPORTED`, `ARCH_MISMATCH` | `UnImplemented` |
/// | `INVALID_VALUE` | `InvalidValue` |
/// | `ALLOC_FAILED` | `MemoryError` |
/// | `EXECUTION_FAILED`, `INTERNAL_ERROR` | `DeviceError` |
/// | everything else (`NOT_INITIALIZED`, …) | `RuntimeError` |
pub(crate) fn status_error(stage: &'static str, status: sys::cusolverStatus_t) -> Error {
    use sys::cusolverStatus_t as S;
    let msg = format!("{}: {stage}: {} status {status:?}", crate::backend::SOLVER_LOWER, crate::backend::SOLVER);
    match status {
        S::CUSOLVER_STATUS_NOT_SUPPORTED | S::CUSOLVER_STATUS_ARCH_MISMATCH => rstsr_error!(UnImplemented, "{msg}"),
        S::CUSOLVER_STATUS_INVALID_VALUE => rstsr_error!(InvalidValue, "{msg}"),
        S::CUSOLVER_STATUS_ALLOC_FAILED => rstsr_error!(MemoryError, "{msg}"),
        S::CUSOLVER_STATUS_EXECUTION_FAILED | S::CUSOLVER_STATUS_INTERNAL_ERROR => {
            rstsr_error!(DeviceError, "{msg}")
        },
        _ => rstsr_error!(RuntimeError, "{msg}"),
    }
}

/// `Ok(())` on `CUSOLVER_STATUS_SUCCESS`, otherwise [`status_error`].
pub(crate) fn check(stage: &'static str, status: sys::cusolverStatus_t) -> Result<()> {
    if status == sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(status_error(stage, status))
    }
}
