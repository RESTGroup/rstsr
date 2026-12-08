//! The per-stream cuSOLVER handle.

use super::error::status_error;
use cudarc::cusolver::safe::DnHandle;
use cudarc::driver::CudaStream;
use rstsr_core::prelude_dev::*;
use std::sync::Arc;

/// A cuSOLVER handle bound to one stream: cudarc's wrapper, created with
/// `cusolverDnSetStream` and destroyed on drop. The library documents the
/// handle as thread-safe, so it carries no lock.
pub(crate) type CusolverHandle = DnHandle;

/// Create the handle on `stream`, or map the status.
pub(crate) fn new_handle(stream: &Arc<CudaStream>) -> Result<Arc<CusolverHandle>> {
    CusolverHandle::new(stream.clone()).map(Arc::new).map_err(|e| status_error("create handle", e.0))
}
