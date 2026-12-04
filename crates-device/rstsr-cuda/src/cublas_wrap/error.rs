//! cuBLAS status mapping and availability for the non-GEMM consumers.

use crate::prelude_dev::*;
use cudarc::cublas::sys;

/// Map a cuBLAS status to an RSTSR error, naming the stage. Nothing was enqueued:
/// the status of a launch-time validation failure is a plain error, never a panic.
#[allow(dead_code)] // consumed by the linalg drivers, wave-1 phase 4
pub(crate) fn status_error(stage: &'static str, status: sys::cublasStatus_t) -> Error {
    rstsr_error!(DeviceError, "cublas: {stage}: cuBLAS status {status:?}")
}

/// `Ok(())` on `CUBLAS_STATUS_SUCCESS`, otherwise [`status_error`].
#[allow(dead_code)] // consumed by the linalg drivers, wave-1 phase 4
pub(crate) fn check(stage: &'static str, status: sys::cublasStatus_t) -> Result<()> {
    if status == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(status_error(stage, status))
    }
}

/// Whether this stream's cuBLAS handle is usable (the library loaded and the
/// handle was created).
#[allow(dead_code)] // consumed by the linalg drivers, wave-1 phase 4
pub(crate) fn is_available(exec: &std::sync::Arc<crate::stream::CudaStreamObj>) -> bool {
    exec.cublas().is_some()
}
