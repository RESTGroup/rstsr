//! The per-stream cuBLAS handle and the lock that makes sharing it legal.

use cudarc::cublas::CudaBlas;
use cudarc::driver::CudaStream;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::sync::{Arc, Mutex, MutexGuard};

/// A cuBLAS handle plus the lock that makes sharing it between threads legal.
///
/// # Why the lock is not optional
///
/// `cudarc` declares `unsafe impl Sync for CudaBlas`, so an `Arc<CudaBlas>` can be handed to any
/// number of threads and the compiler will not object — but a `cublasHandle_t` is **not**
/// thread-safe: two host threads entering `cublas*gemm` on one handle at the same time is undefined
/// behaviour, and it fails silently rather than with an error.
///
/// The sharing itself is deliberate, not accidental: [`crate::registry`] caches one
/// [`CudaStreamObj`](crate::stream::CudaStreamObj) per ordinal, so every `DeviceCuda::new(0)` in a
/// process runs on one stream. That is a good default — a stream *is* thread-safe at the CUDA API
/// level, so kernel launches and copies from several threads order correctly.
///
/// Serializing the calls costs nothing measurable: `cublas*gemm` returns after enqueueing, and the
/// work it enqueued is on one stream, so it was going to be ordered anyway.
pub struct CublasHandle {
    blas: CudaBlas,
    /// The stream the handle was created on. `cublasSetStream` on it resets the workspace to the
    /// library's default pool, which is how one call's workspace is detached again.
    stream: Arc<CudaStream>,
    /// Held for the duration of one cuBLAS API call. Not a device-side lock: it orders *host*
    /// entries into the handle, which is the only thing cuBLAS requires and the only thing it fails
    /// to provide itself.
    api: Mutex<()>,
}

impl CublasHandle {
    pub(crate) fn new(blas: CudaBlas, stream: Arc<CudaStream>) -> Self {
        Self { blas, stream, api: Mutex::new(()) }
    }

    /// The raw handle. Callers must hold the guard from [`Self::lock`] around every use.
    pub(super) fn blas(&self) -> &CudaBlas {
        &self.blas
    }

    /// The stream the handle was created on.
    pub(super) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The raw `cublasHandle_t`, for a query that reads no handle state (a version probe); such a
    /// probe needs no guard, every other use must hold the guard from [`Self::lock`].
    pub(crate) fn raw_handle(&self) -> cudarc::cublas::sys::cublasHandle_t {
        *self.blas.handle()
    }

    /// Serialize one cuBLAS API call.
    pub(super) fn lock(&self) -> MutexGuard<'_, ()> {
        self.api.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl std::fmt::Debug for CublasHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CublasHandle").finish_non_exhaustive()
    }
}
