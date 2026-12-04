//! The per-stream cuSOLVER handle.

use super::error;
use super::workspace::WorkspaceCache;
use crate::prelude_dev::*;
use cudarc::cusolver::sys;
use cudarc::driver::CudaStream;
use std::sync::Arc;

/// A cuSOLVER handle bound to one stream, with this stream's workspace-size
/// cache.
///
/// Unlike cuBLAS, a `cusolverDnHandle_t` is documented thread-safe, and the
/// stream object ([`CudaStreamObj`]) already serializes its users, so the
/// handle carries no lock. The handle is created on the stream: `cusolverDnSetStream`
/// is part of creating it, and a handle shared across streams would enqueue work
/// on the wrong one.
pub struct CusolverHandle {
    handle: sys::cusolverDnHandle_t,
    /// The sizes of the last buffer-size queries on this handle (per
    /// routine × dtype × n × math mode).
    workspace: WorkspaceCache,
}

// SAFETY: the raw handle is used only through the library's documented
// thread-safe entries, from the serializing context of one stream; the wrapper
// never hands out `&mut` access to it.
unsafe impl Send for CusolverHandle {}
unsafe impl Sync for CusolverHandle {}

impl CusolverHandle {
    /// Create the handle on `stream`, or map the status.
    #[allow(dead_code)] // called from the stream slot; the linalg drivers are wave-1 phase 4
    pub(crate) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let mut handle: sys::cusolverDnHandle_t = core::ptr::null_mut();
        error::check("create handle", unsafe { sys::cusolverDnCreate(&mut handle) })?;
        // SAFETY: `handle` was just created and is destroyed on drop; the stream
        // is live for the lifetime of the owning `CudaStreamObj`.
        // SAFETY: `CUstream` and `cudaStream_t` are the same ABI pointer type; cudarc
        // re-declares the struct per module.
        let status =
            unsafe { sys::cusolverDnSetStream(handle, stream.cu_stream() as cudarc::cusolver::sys::cudaStream_t) };
        if let Err(e) = error::check("set stream", status) {
            // SAFETY: created above; not registered anywhere, so destruction is
            // total.
            unsafe { sys::cusolverDnDestroy(handle) };
            return Err(e);
        }
        Ok(Self { handle, workspace: WorkspaceCache::default() })
    }

    /// The raw handle for one call. The library is documented thread-safe; the
    /// owning stream object serializes its users anyway.
    pub fn handle(&self) -> sys::cusolverDnHandle_t {
        self.handle
    }

    /// This handle's workspace-size cache.
    pub fn workspace(&self) -> &WorkspaceCache {
        &self.workspace
    }
}

impl Drop for CusolverHandle {
    fn drop(&mut self) {
        // SAFETY: created in `new`; this is the only destruction point.
        unsafe { sys::cusolverDnDestroy(self.handle) };
    }
}

impl std::fmt::Debug for CusolverHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CusolverHandle").finish_non_exhaustive()
    }
}
