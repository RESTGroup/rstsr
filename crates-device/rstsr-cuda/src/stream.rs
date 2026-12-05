//! Stream wrapper for `DeviceCuda`.

use crate::buffer::CudaBuffer;
use crate::cublas_wrap::CublasHandle;
use crate::cusolver_wrap::{handle::new_handle, CusolverHandle};
use crate::device::DeviceCuda;
use crate::error::{map_driver_error, map_driver_result};
use crate::linalg::poison::PoisonSlot;
use crate::prelude_dev::*;
use cudarc::cublas::CudaBlas;
use cudarc::driver::CudaContext;
use cudarc::driver::CudaStream;
use std::sync::{Arc, OnceLock};

/// A CUDA stream of one ordinal. Identity is (handle, context); the device
/// value's stream participates in `same_device` strictly.
#[derive(Debug)]
pub struct CudaStreamObj {
    pub(crate) stream: Arc<CudaStream>,
    /// Cached ordinal of the owning context (for equality and display).
    pub(crate) ordinal: usize,
    /// cuBLAS handle bound to this stream, or a cached "not available".
    ///
    /// The handle must be per-stream: `cublasSetStream` is part of creating it, and a handle shared
    /// across streams would enqueue work on the wrong one. `None` is cached because probing means
    /// dlopening `libcublas`, which either works once or never — retrying per launch would turn a
    /// missing library into a per-call panic.
    cublas_slot: OnceLock<Option<Arc<CublasHandle>>>,
    /// The cuBLASLt workspace of this stream (32 MiB, lazy): scratch memory of the kernels, so
    /// two streams never share one.
    cublaslt_workspace_slot: OnceLock<Option<Arc<CudaBuffer<u8>>>>,
    /// The cuSOLVER handle bound to this stream, or a cached "not available" (same
    /// reasoning as the cuBLAS slot: probing dlopens `libcusolver`, which either
    /// works once or never).
    cusolver_slot: OnceLock<Option<Arc<CusolverHandle>>>,
    /// The linalg poison record of this stream (4 x i32, zeroed at first
    /// use); the fused poison kernel marks it, `poisoned()` reads and
    /// clears it.
    linalg_poison_slot: OnceLock<Option<Arc<PoisonSlot>>>,
    /// The cuTENSOR workspace of this stream (lazy, sized by
    /// `CudaRuntimeFlags::cutensor_workspace_bytes`).
    #[cfg(cutensor_bindings)]
    cutensor_workspace_slot: OnceLock<Option<Arc<CudaBuffer<u8>>>>,
}

impl CudaStreamObj {
    /// Create a new stream on `device`'s ordinal (context-bound, cublas slot lazy).
    pub fn new_f(device: &DeviceCuda) -> Result<Self> {
        Self::new(device.ordinal_obj().context())
    }

    /// Create a new stream on `ctx`.
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let stream = ctx.new_stream().map_err(map_driver_error)?;
        Ok(Self {
            stream,
            ordinal: ctx.ordinal(),
            cublas_slot: OnceLock::new(),
            cublaslt_workspace_slot: OnceLock::new(),
            cusolver_slot: OnceLock::new(),
            linalg_poison_slot: OnceLock::new(),
            #[cfg(cutensor_bindings)]
            cutensor_workspace_slot: OnceLock::new(),
        })
    }

    /// The underlying stream handle (launches, copies, synchronization).
    pub fn inner(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Wrap an existing cudarc stream of the given ordinal (test/interop
    /// helper; production code goes through `CudaOrdinalObj::new`).
    pub fn wrap(ordinal: usize, stream: Arc<CudaStream>) -> Self {
        Self {
            stream,
            ordinal,
            cublas_slot: OnceLock::new(),
            cublaslt_workspace_slot: OnceLock::new(),
            cusolver_slot: OnceLock::new(),
            linalg_poison_slot: OnceLock::new(),
            #[cfg(cutensor_bindings)]
            cutensor_workspace_slot: OnceLock::new(),
        }
    }

    /// The cuBLAS handle for this stream, or `None` when the library cannot be loaded.
    ///
    /// `cudarc` resolves cuBLAS symbols lazily through `libloading` and **panics** when a symbol is
    /// missing rather than returning an error, so a machine without `libcublas` would abort here.
    /// The probe is therefore wrapped in `catch_unwind`; the panic message still reaches stderr
    /// once per stream, which is the only signal the user gets that they are on the slow path.
    ///
    /// The returned handle is shared by every thread that uses this stream, and a `cublasHandle_t`
    /// is not thread-safe — every cuBLAS call of this crate goes through
    /// `cublas_wrap::with_math_mode`, which holds the handle's lock for the call.
    pub(crate) fn cublas(&self) -> Option<&Arc<CublasHandle>> {
        self.cublas_slot
            .get_or_init(|| {
                let made =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| CudaBlas::new(self.stream.clone())));
                made.ok().and_then(|r| r.ok()).map(|blas| Arc::new(CublasHandle::new(blas)))
            })
            .as_ref()
    }

    /// The linalg poison record of this stream, or `None` when its
    /// allocation failed (cached, like the other slots).
    pub(crate) fn linalg_poison(self: &Arc<Self>) -> Option<&Arc<PoisonSlot>> {
        self.linalg_poison_slot.get_or_init(|| PoisonSlot::new_f(self).ok().map(Arc::new)).as_ref()
    }

    /// The cuSOLVER handle for this stream, or `None` when the library cannot be loaded.
    ///
    /// Same probe discipline as the cuBLAS slot (`Self::cublas`): cudarc's dynamic loader
    /// panics on a missing library, so the creation is wrapped in `catch_unwind` and a `None`
    /// is cached. The handle is documented thread-safe, so — unlike cuBLAS — no lock
    /// accompanies it.
    pub(crate) fn cusolver(&self) -> Option<&Arc<CusolverHandle>> {
        self.cusolver_slot
            .get_or_init(|| {
                let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| new_handle(&self.stream)));
                made.ok().and_then(|r| r.ok())
            })
            .as_ref()
    }

    /// The cuBLASLt workspace of this stream, or `None` when it could not be allocated (cached).
    pub(crate) fn cublaslt_workspace(self: &Arc<Self>) -> Option<&Arc<CudaBuffer<u8>>> {
        self.cublaslt_workspace_slot
            .get_or_init(|| {
                CudaBuffer::new_f(self, crate::matmul::drivers::cublas_lt::WORKSPACE_BYTES).ok().map(Arc::new)
            })
            .as_ref()
    }

    /// The cuTENSOR workspace of this stream, or `None` when `bytes` is `0` or the allocation
    /// failed (both cached). `bytes` is the caller's resolved `cutensor_workspace_bytes`; the
    /// slot reads it once per stream, so a stream initialized by one device value keeps that size
    /// for every device value sharing the stream.
    #[cfg(cutensor_bindings)]
    pub fn cutensor_workspace(self: &Arc<Self>, bytes: usize) -> Option<&Arc<CudaBuffer<u8>>> {
        self.cutensor_workspace_slot
            .get_or_init(|| {
                if bytes == 0 {
                    return None;
                }
                CudaBuffer::new_f(self, bytes).ok().map(Arc::new)
            })
            .as_ref()
    }

    /// The ordinal of this stream's context.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Block the host until all work submitted to this stream completes.
    /// Panics through the error mapping; use [`CudaStreamObj::synchronize_f`]
    /// for the fallible form.
    pub fn synchronize(&self) {
        self.synchronize_f().rstsr_unwrap()
    }

    /// Fallible form of [`CudaStreamObj::synchronize`].
    pub fn synchronize_f(&self) -> Result<()> {
        map_driver_result(self.stream.synchronize())
    }
}

impl PartialEq for CudaStreamObj {
    fn eq(&self, other: &Self) -> bool {
        self.stream == other.stream
    }
}
impl Eq for CudaStreamObj {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-stream cuSOLVER handle: created once per stream object, and
    /// distinct between two streams.
    #[test]
    fn cusolver_handle_is_per_stream() {
        if !crate::registry::is_available() {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
        let dev = DeviceCuda::default();
        let s1 = CudaStreamObj::new_f(&dev).unwrap();
        let h1 = s1.cusolver().expect("libcusolver should load on a CUDA machine");
        assert!(!h1.cu().is_null());
        assert!(std::ptr::eq(h1, s1.cusolver().unwrap()), "cached per stream");
        let s2 = CudaStreamObj::new_f(&dev).unwrap();
        assert_ne!(h1.cu(), s2.cusolver().unwrap().cu());
        s1.synchronize();
        s2.synchronize();
    }
}
