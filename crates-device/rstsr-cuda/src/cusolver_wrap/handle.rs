//! The per-stream cuSOLVER handle and the lock that serializes its arithmetic controls.

use super::error::status_error;
use cudarc::cusolver::safe::DnHandle;
use cudarc::driver::CudaStream;
use rstsr_core::prelude_dev::*;
use std::sync::{Arc, Mutex, MutexGuard};

/// A cuSOLVER handle plus the mutex that serializes its arithmetic controls.
///
/// The mutex guards the handle's math mode, emulation strategy and mantissa controls across the
/// buffer-size query, the workspace allocation, the compute call and the restore of a scope (see
/// [`super::math`]); the library documents the `cusolverDnHandle_t` itself as thread-safe for
/// ordinary calls.
pub struct CusolverHandle {
    handle: DnHandle,
    api: Mutex<()>,
}

impl CusolverHandle {
    pub(crate) fn new(handle: DnHandle) -> Self {
        Self { handle, api: Mutex::new(()) }
    }

    /// The raw `cusolverDnHandle_t`. Ordinary calls need no guard; anything touching the math
    /// mode, emulation strategy or mantissa controls must hold the guard from [`Self::lock`].
    pub(crate) fn cu(&self) -> cudarc::cusolver::sys::cusolverDnHandle_t {
        self.handle.cu()
    }

    /// Serialize a scope over the handle's arithmetic controls.
    #[allow(dead_code)] // consumed by `math::with_compute_scope` once the drivers wire the scope
    pub(super) fn lock(&self) -> MutexGuard<'_, ()> {
        self.api.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl core::fmt::Debug for CusolverHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CusolverHandle").finish_non_exhaustive()
    }
}

/// Create the handle on `stream`, or map the status.
pub(crate) fn new_handle(stream: &Arc<CudaStream>) -> Result<Arc<CusolverHandle>> {
    DnHandle::new(stream.clone()).map(CusolverHandle::new).map(Arc::new).map_err(|e| status_error("create handle", e.0))
}
