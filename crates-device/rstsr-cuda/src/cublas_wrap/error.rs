//! cuBLAS status mapping for the non-GEMM consumers.

use crate::prelude_dev::*;
use cudarc::cublas::sys;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// Map a cuBLAS status to an RSTSR error, naming the stage. Nothing was enqueued:
/// the status of a launch-time validation failure is a plain error, never a panic.
pub(crate) fn status_error(stage: &'static str, status: sys::cublasStatus_t) -> Error {
    rstsr_error!(DeviceError, "{}: {stage}: {} status {status:?}", crate::backend::BLAS_LOWER, crate::backend::BLAS)
}

/// `Ok(())` on `CUBLAS_STATUS_SUCCESS`, otherwise [`status_error`].
pub(crate) fn check(stage: &'static str, status: sys::cublasStatus_t) -> Result<()> {
    if status == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(status_error(stage, status))
    }
}
