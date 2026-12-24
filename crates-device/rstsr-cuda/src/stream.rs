//! Stream wrapper for `DeviceCuda`.

use crate::buffer::CudaBuffer;
use crate::compute_mode::is_oom;
use crate::cublas_wrap::CublasHandle;
use crate::cusolver_wrap::{handle::new_handle, CusolverHandle};
use crate::device::DeviceCuda;
use crate::error::{map_driver_error, map_driver_result, map_driver_result_alloc};
use crate::linalg::poison::PoisonSlot;
#[cfg(rstsr_hip)]
use crate::pinned::PinnedBuffer;
use crate::prelude_dev::*;
use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
#[cfg(rstsr_hip)]
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Value the mantissa readback slot is primed with before a verified emulated product. The
/// documented "emulation not used" value `-1` was never observed to be written, so an untouched
/// slot is how "the emulation did not run" is recognised.
pub(crate) const MANTISSA_SENTINEL: i32 = -12345;

/// Maximum bytes of temporary scratch retained per HIP stream.
#[cfg(rstsr_hip)]
const TEMP_CACHE_LIMIT_BYTES: usize = 64 << 20;
/// Soft per-stream budget for reusable pinned metadata upload slots.
#[cfg(rstsr_hip)]
const PINNED_UPLOAD_LIMIT_BYTES: usize = 1 << 20;

/// One cached temporary and the generation at which it was returned.
#[cfg(rstsr_hip)]
struct CachedTemp {
    slice: CudaSlice<u8>,
    generation: u64,
}

/// Stream-local temporary blocks available for same-stream reuse.
#[cfg(rstsr_hip)]
#[derive(Default)]
struct TempPool {
    free: BTreeMap<usize, Vec<CachedTemp>>,
    bytes: usize,
    generation: u64,
}

#[cfg(rstsr_hip)]
impl core::fmt::Debug for TempPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TempPool")
            .field("cached_bytes", &self.bytes)
            .field("cached_buffers", &self.free.values().map(Vec::len).sum::<usize>())
            .finish()
    }
}

#[cfg(rstsr_hip)]
impl TempPool {
    fn take(&mut self, bytes: usize) -> Option<CudaSlice<u8>> {
        let size = *self.free.range(bytes..).next().map(|(size, _)| size)?;
        let slice = self.free.get_mut(&size)?.pop()?.slice;
        self.bytes -= size;
        if self.free.get(&size).is_some_and(Vec::is_empty) {
            self.free.remove(&size);
        }
        Some(slice)
    }

    fn put(&mut self, slice: CudaSlice<u8>) {
        let bytes = slice.len();
        self.bytes += bytes;
        self.generation = self.generation.wrapping_add(1);
        self.free.entry(bytes).or_default().push(CachedTemp { slice, generation: self.generation });
    }

    /// Remove cached blocks whose last release is at or before `generation`.
    ///
    /// Blocks released after the snapshot are retained: the caller only knows
    /// that work enqueued before the snapshot has completed.
    fn drain_through(&mut self, generation: u64) -> Vec<CudaSlice<u8>> {
        let mut freed = Vec::new();
        let mut kept = BTreeMap::new();
        for (bytes, entries) in core::mem::take(&mut self.free) {
            let mut remaining = Vec::with_capacity(entries.len());
            for entry in entries {
                if entry.generation <= generation {
                    self.bytes -= bytes;
                    freed.push(entry.slice);
                } else {
                    remaining.push(entry);
                }
            }
            if !remaining.is_empty() {
                kept.insert(bytes, remaining);
            }
        }
        self.free = kept;
        freed
    }
}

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
    /// The GEMM workspace of this stream: scratch memory of the cuBLASLt and classic/`cublasGemmEx`
    /// kernels, grow-only and resettable. Two streams never share one.
    gemm_workspace_slot: Mutex<Option<Arc<CudaBuffer<u8>>>>,
    /// Reusable page-locked staging for DTK metadata uploads. On DTK, a pageable
    /// HtoD blocks until prior work on its stream finishes; pinned staging avoids that.
    #[cfg(rstsr_hip)]
    pinned_uploads: Mutex<Vec<PinnedBuffer<u8>>>,
    /// Temporary blocks retained for same-stream reuse.
    #[cfg(rstsr_hip)]
    temp_pool: Mutex<TempPool>,
    /// The one-element device slot a verified emulated product writes its retained mantissa bit
    /// count into (4 bytes, allocated on first verification only).
    mantissa_readback_slot: Mutex<Option<CudaBuffer<i32>>>,
    /// The cuSOLVER handle bound to this stream, or a cached "not available" (same
    /// reasoning as the cuBLAS slot: probing dlopens `libcusolver`, which either
    /// works once or never).
    cusolver_slot: OnceLock<Option<Arc<CusolverHandle>>>,
    /// The linalg poison record of this stream (4 x i32, zeroed at first
    /// use); the fused poison kernel marks it, `poisoned()` reads and
    /// clears it.
    linalg_poison_slot: OnceLock<Option<Arc<PoisonSlot>>>,
    /// The cuTENSOR workspace of this stream: scratch memory of the execute calls, grow-only and
    /// resettable (same discipline as the GEMM slot).
    #[cfg(cutensor_bindings)]
    cutensor_workspace_slot: Mutex<Option<Arc<CudaBuffer<u8>>>>,
}

impl CudaStreamObj {
    /// Create a new stream on `device`'s ordinal (context-bound, cublas slot lazy).
    pub fn new_f(device: &DeviceCuda) -> Result<Self> {
        Self::new(device.ordinal_obj().context())
    }

    /// Create a new owned stream on `ctx`.
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let stream = ctx.new_stream().map_err(map_driver_error)?;
        Ok(Self::with_stream(ctx, stream))
    }

    /// Create the device's default execution stream: a non-blocking stream that does **not**
    /// enter multi-stream mode.
    ///
    /// On HIP the context's null stream is not usable here: it is the legacy blocking stream,
    /// which serializes with host callbacks and blocking copies on other streams. The stream is
    /// therefore created directly and wrapped as borrowed. Because hiprc's `num_streams` stays at
    /// zero, slice accesses skip per-access event records until an explicit [`Self::new`]
    /// synchronizes the device and enables tracking.
    ///
    /// The raw handle is intentionally process-lifetime: buffers keep only an `Arc<HipStream>`
    /// borrow, so destroying the handle with this wrapper would race their stream-ordered frees.
    pub(crate) fn new_default(ctx: &Arc<CudaContext>) -> Result<Self> {
        #[cfg(rstsr_hip)]
        {
            ctx.bind_to_thread().map_err(map_driver_error)?;
            let raw = hiprc::hip::result::stream::create_with_flags(hiprc::hip::sys::hipStreamNonBlocking)
                .map_err(map_driver_error)?;
            let stream = unsafe { ctx.wrap_borrowed_stream(raw) };
            Ok(Self::with_stream(ctx, stream))
        }
        #[cfg(not(rstsr_hip))]
        {
            let stream = ctx.new_stream().map_err(map_driver_error)?;
            Ok(Self::with_stream(ctx, stream))
        }
    }

    fn with_stream(ctx: &Arc<CudaContext>, stream: Arc<CudaStream>) -> Self {
        Self {
            stream,
            ordinal: ctx.ordinal(),
            cublas_slot: OnceLock::new(),
            gemm_workspace_slot: Mutex::new(None),
            #[cfg(rstsr_hip)]
            pinned_uploads: Mutex::new(Vec::new()),
            #[cfg(rstsr_hip)]
            temp_pool: Mutex::new(TempPool::default()),
            mantissa_readback_slot: Mutex::new(None),
            cusolver_slot: OnceLock::new(),
            linalg_poison_slot: OnceLock::new(),
            #[cfg(cutensor_bindings)]
            cutensor_workspace_slot: Mutex::new(None),
        }
    }

    /// The underlying stream handle (launches, copies, synchronization).
    pub fn inner(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Take the best-fit cached temporary of at least `len` elements.
    ///
    /// Same-stream reuse is ordered by HIP: the new kernel is enqueued after
    /// the previous consumer, so no event is needed.
    #[cfg(rstsr_hip)]
    pub(crate) fn take_temp<T>(&self, len: usize) -> Option<CudaBuffer<T>> {
        let bytes = len.checked_mul(core::mem::size_of::<T>())?;
        if bytes == 0 {
            return None;
        }
        let slice = self.temp_pool.lock().unwrap_or_else(|e| e.into_inner()).take(bytes)?;
        Some(CudaBuffer::from_raw_slice(slice, len))
    }

    /// Allocate raw bytes on this stream.
    ///
    /// On HIP, an allocation failure synchronizes the stream, reclaims cached
    /// temporaries, and retries once. The idle-stream cap check is non-blocking.
    pub(crate) fn alloc_bytes_f(&self, byte_len: usize) -> Result<CudaSlice<u8>> {
        #[cfg(rstsr_hip)]
        {
            self.trim_temp_cache_if_over_limit(TEMP_CACHE_LIMIT_BYTES);
            let res = unsafe { self.stream.alloc::<u8>(byte_len) };
            match map_driver_result_alloc(res, byte_len) {
                Ok(slice) => Ok(slice),
                Err(err) if is_oom(&err) => {
                    let generation = self.temp_generation();
                    map_driver_result(self.stream.synchronize())?;
                    self.trim_temp_cache_through(generation);
                    let retry = unsafe { self.stream.alloc::<u8>(byte_len) };
                    map_driver_result_alloc(retry, byte_len)
                },
                Err(err) => Err(err),
            }
        }
        #[cfg(not(rstsr_hip))]
        {
            let res = unsafe { self.stream.alloc::<u8>(byte_len) };
            map_driver_result_alloc(res, byte_len)
        }
    }

    /// Return a temporary allocation to this stream's cache.
    #[cfg(rstsr_hip)]
    pub(crate) fn recycle_temp(&self, slice: CudaSlice<u8>) {
        if slice.is_empty() {
            return;
        }
        self.temp_pool.lock().unwrap_or_else(|e| e.into_inner()).put(slice);
    }

    /// Snapshot the current cache generation.
    #[cfg(rstsr_hip)]
    fn temp_generation(&self) -> u64 {
        self.temp_pool.lock().unwrap_or_else(|e| e.into_inner()).generation
    }

    /// Free cached blocks when the cache is above `limit` and the owner stream is idle.
    ///
    /// A busy or gated stream is left untouched; its cache is reclaimed on a
    /// later idle allocation or the OOM path.
    #[cfg(rstsr_hip)]
    fn trim_temp_cache_if_over_limit(&self, limit: usize) {
        let (generation, bytes) = {
            let pool = self.temp_pool.lock().unwrap_or_else(|e| e.into_inner());
            (pool.generation, pool.bytes)
        };
        if bytes <= limit || self.stream.query().is_err() {
            return;
        }
        self.trim_temp_cache_through(generation);
    }

    /// Free cached temporaries released no later than `generation`.
    #[cfg(rstsr_hip)]
    fn trim_temp_cache_through(&self, generation: u64) {
        let cached = self.temp_pool.lock().unwrap_or_else(|e| e.into_inner()).drain_through(generation);
        // Drop outside the lock: slice destruction may issue a HIP free.
        drop(cached);
    }

    /// Upload bytes to device memory on this stream.
    ///
    /// On DTK, pageable host memory makes the runtime wait for prior stream work,
    /// which can stall behind a foreign-stream dependency; metadata uploads use a
    /// reusable pinned slot so the host can continue enqueueing. A failed pinned
    /// allocation falls back to the pageable copy. Other HIP ABIs and CUDA use
    /// the plain pageable asynchronous copy. Retained pinned slots are trimmed
    /// to a soft per-stream budget.
    pub(crate) fn upload_bytes_async(&self, dst: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        #[cfg(rstsr_hip)]
        {
            if crate::hiprc::ABI_FAMILY != "dtk" {
                return self.upload_bytes_pageable(dst, bytes);
            }
            let reused = {
                let mut pool = self.pinned_uploads.lock().unwrap_or_else(|e| e.into_inner());
                let index = pool
                    .iter()
                    .position(|slot| slot.len() >= bytes.len() && slot.event().is_complete_f().unwrap_or(false));
                index.map(|index| pool.swap_remove(index))
            };
            let slot = match reused {
                Some(slot) => slot,
                // SAFETY: the prefix copied below is initialized before the DMA reads it.
                None => match unsafe { PinnedBuffer::<u8>::new_f(self.stream.context(), bytes.len()) } {
                    Ok(slot) => slot,
                    Err(_) => return self.upload_bytes_pageable(dst, bytes),
                },
            };
            let ptr = slot.ptr();
            // SAFETY: `slot` holds at least `bytes.len()` bytes, and the copy initializes them.
            unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
            // SAFETY: the source is the initialized pinned prefix and is live during the call.
            let src = unsafe { core::slice::from_raw_parts(ptr as *const u8, bytes.len()) };
            unsafe {
                map_driver_result(cudarc::driver::result::memcpy_htod_async(dst, src, self.stream.cu_stream()))?;
            }
            if let Err(err) = slot.record_f(self.stream.as_ref()) {
                // The copy may already be in flight; do not free its pinned source.
                core::mem::forget(slot);
                return Err(err);
            }
            self.pinned_uploads.lock().unwrap_or_else(|e| e.into_inner()).push(slot);
            self.trim_pinned_uploads(PINNED_UPLOAD_LIMIT_BYTES);
            Ok(())
        }
        #[cfg(not(rstsr_hip))]
        {
            self.upload_bytes_pageable(dst, bytes)
        }
    }

    /// Pageable host-to-device copy on this stream.
    fn upload_bytes_pageable(&self, dst: u64, bytes: &[u8]) -> Result<()> {
        // SAFETY: the host slice stays valid for the copy; same-stream ordering is
        // caller-owned.
        unsafe { map_driver_result(cudarc::driver::result::memcpy_htod_async(dst, bytes, self.stream.cu_stream())) }
    }

    /// Drop completed pinned slots while the retained bytes exceed `limit`.
    #[cfg(rstsr_hip)]
    fn trim_pinned_uploads(&self, limit: usize) {
        let dropped = {
            let mut pool = self.pinned_uploads.lock().unwrap_or_else(|e| e.into_inner());
            let mut total: usize = pool.iter().map(|slot| slot.byte_len()).sum();
            if total <= limit {
                return;
            }
            pool.sort_by_key(|slot| slot.byte_len());
            let mut keep = Vec::with_capacity(pool.len());
            let mut dropped = Vec::new();
            for slot in pool.drain(..) {
                if total > limit && slot.event().is_complete_f().unwrap_or(false) {
                    total -= slot.byte_len();
                    dropped.push(slot);
                } else {
                    keep.push(slot);
                }
            }
            *pool = keep;
            dropped
        };
        drop(dropped);
    }

    /// Wrap an existing cudarc stream of the given ordinal (test/interop
    /// helper; production code goes through `CudaOrdinalObj::new`).
    pub fn wrap(ordinal: usize, stream: Arc<CudaStream>) -> Self {
        Self {
            stream,
            ordinal,
            cublas_slot: OnceLock::new(),
            gemm_workspace_slot: Mutex::new(None),
            #[cfg(rstsr_hip)]
            pinned_uploads: Mutex::new(Vec::new()),
            #[cfg(rstsr_hip)]
            temp_pool: Mutex::new(TempPool::default()),
            mantissa_readback_slot: Mutex::new(None),
            cusolver_slot: OnceLock::new(),
            linalg_poison_slot: OnceLock::new(),
            #[cfg(cutensor_bindings)]
            cutensor_workspace_slot: Mutex::new(None),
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
                made.ok().and_then(|r| r.ok()).map(|blas| Arc::new(CublasHandle::new(blas, self.stream.clone())))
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
    /// is cached. `CusolverHandle` carries a mutex to serialize per-handle math mode, emulation
    /// strategy, and mantissa controls across buffer-size queries, workspace allocation, compute,
    /// and restore (see `cusolver_wrap::math`).
    pub(crate) fn cusolver(&self) -> Option<&Arc<CusolverHandle>> {
        self.cusolver_slot
            .get_or_init(|| {
                let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| new_handle(&self.stream)));
                made.ok().and_then(|r| r.ok())
            })
            .as_ref()
    }

    /// Acquire the GEMM workspace of this stream for `required` bytes, growing the cached buffer
    /// when needed and never above `ceiling`.
    ///
    /// `required == 0` returns `None` without touching the slot. With `grow_with_headroom`, a
    /// replacement buffer is 1.5x the cached size (capped at `ceiling`), so a slightly larger
    /// problem does not reallocate on every call. An allocation failure falls back to the exact
    /// `required` size; a second failure releases the cached buffer (detaching the handle from it
    /// with a stream reset first) and retries once. A replaced buffer drops only after the launches
    /// that read it were enqueued, so its release is ordered against in-flight work.
    pub(crate) fn acquire_gemm_workspace(
        self: &Arc<Self>,
        required: usize,
        ceiling: usize,
        grow_with_headroom: bool,
    ) -> Result<Option<Arc<CudaBuffer<u8>>>> {
        if required == 0 {
            return Ok(None);
        }
        debug_assert!(required <= ceiling, "the workspace requirement exceeds its ceiling");
        let mut slot = self.gemm_workspace_slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = slot.as_ref() {
            if buffer.len() >= required {
                return Ok(Some(buffer.clone()));
            }
        }
        let current = slot.as_ref().map_or(0, |buffer| buffer.len());
        let alloc_size = if grow_with_headroom && current > 0 {
            required.max(current.saturating_mul(3) / 2).min(ceiling)
        } else {
            required.min(ceiling)
        };
        let last = match CudaBuffer::new_f(self, alloc_size) {
            Ok(buffer) => {
                *slot = Some(Arc::new(buffer));
                return Ok(slot.clone());
            },
            Err(err) if alloc_size > required && is_oom(&err) => match CudaBuffer::new_f(self, required) {
                Ok(buffer) => {
                    *slot = Some(Arc::new(buffer));
                    return Ok(slot.clone());
                },
                Err(err) => err,
            },
            Err(err) => return Err(err),
        };
        if current == 0 || !is_oom(&last) {
            return Err(last);
        }
        // the cached buffer still holds the memory: detach it from the handle, release it, retry
        if let Some(Some(blas)) = self.cublas_slot.get() {
            crate::cublas_wrap::reset_workspace(blas)?;
        }
        drop(slot.take());
        let buffer = CudaBuffer::new_f(self, required)?;
        *slot = Some(Arc::new(buffer));
        Ok(slot.clone())
    }

    /// The byte length of the currently cached GEMM workspace (`0` if none).
    pub fn gemm_workspace_bytes(&self) -> usize {
        self.gemm_workspace_slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |buffer| buffer.len())
    }

    /// Release the cached GEMM workspace of this stream.
    ///
    /// The handle's workspace is returned to the library's default pool first, so the handle never
    /// holds a pointer into the freed buffer; the buffer is then dropped, which returns its memory
    /// to this stream's pool in stream order.
    pub fn release_gemm_workspace(&self) {
        self.release_gemm_workspace_f().rstsr_unwrap()
    }

    /// Fallible form of [`CudaStreamObj::release_gemm_workspace`].
    ///
    /// The slot is locked first and held across the handle's workspace reset, matching
    /// the order `acquire_gemm_workspace` takes (slot before the handle's lock).
    pub fn release_gemm_workspace_f(&self) -> Result<()> {
        let mut slot = self.gemm_workspace_slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(blas)) = self.cublas_slot.get() {
            crate::cublas_wrap::reset_workspace(blas)?;
        }
        slot.take();
        Ok(())
    }

    /// Lock the mantissa readback slot of this stream and prime it with [`MANTISSA_SENTINEL`].
    ///
    /// The lock is always taken **before** the cublasLt state and the cuBLAS handle's lock (the
    /// order is readback -> `lt_state` -> workspace -> `blas.api`), and it is held for the whole
    /// verified call so two threads never share the one-element slot.
    pub(crate) fn lock_mantissa_readback(self: &Arc<Self>) -> Result<MantissaReadbackGuard<'_>> {
        let mut slot = self.mantissa_readback_slot.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(CudaBuffer::new_f(self, 1)?);
        }
        let buffer = slot.as_ref().expect("the slot was just filled");
        crate::transfer::upload_scalar(buffer, 0, &MANTISSA_SENTINEL)?;
        Ok(MantissaReadbackGuard { exec: self, slot })
    }

    /// Acquire the cuTENSOR workspace of this stream for `required` bytes, growing the cached
    /// buffer when needed and never above `ceiling`.
    ///
    /// Same lazy grow-only discipline as [`CudaStreamObj::acquire_gemm_workspace`] — `required ==
    /// 0` returns `None` without touching the slot; with `grow_with_headroom`, a replacement
    /// buffer is 1.5x the cached size (capped at `ceiling`); an allocation failure falls back to
    /// the exact `required` size, and a second failure drops the cached buffer (cuTENSOR does not
    /// hold the pointer on the handle, so no handle reset is needed) and retries once. A replaced
    /// buffer drops only after the launches that read it were enqueued, so its release is ordered
    /// against in-flight work.
    #[cfg(cutensor_bindings)]
    pub(crate) fn acquire_cutensor_workspace(
        self: &Arc<Self>,
        required: usize,
        ceiling: usize,
        grow_with_headroom: bool,
    ) -> Result<Option<Arc<CudaBuffer<u8>>>> {
        if required == 0 {
            return Ok(None);
        }
        debug_assert!(required <= ceiling, "the workspace requirement exceeds its ceiling");
        let mut slot = self.cutensor_workspace_slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = slot.as_ref() {
            if buffer.len() >= required {
                return Ok(Some(buffer.clone()));
            }
        }
        let current = slot.as_ref().map_or(0, |buffer| buffer.len());
        let alloc_size = if grow_with_headroom && current > 0 {
            required.max(current.saturating_mul(3) / 2).min(ceiling)
        } else {
            required.min(ceiling)
        };
        let last = match CudaBuffer::new_f(self, alloc_size) {
            Ok(buffer) => {
                *slot = Some(Arc::new(buffer));
                return Ok(slot.clone());
            },
            Err(err) if alloc_size > required && is_oom(&err) => match CudaBuffer::new_f(self, required) {
                Ok(buffer) => {
                    *slot = Some(Arc::new(buffer));
                    return Ok(slot.clone());
                },
                Err(err) => err,
            },
            Err(err) => return Err(err),
        };
        if current == 0 || !is_oom(&last) {
            return Err(last);
        }
        // the cached buffer still holds the memory; cuTENSOR does not hold a pointer on the
        // handle, so dropping the buffer is safe without a handle reset
        drop(slot.take());
        let buffer = CudaBuffer::new_f(self, required)?;
        *slot = Some(Arc::new(buffer));
        Ok(slot.clone())
    }

    /// The byte length of the currently cached cuTENSOR workspace (`0` if none).
    #[cfg(cutensor_bindings)]
    pub fn cutensor_workspace_bytes(&self) -> usize {
        self.cutensor_workspace_slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |buffer| buffer.len())
    }

    /// Release the cached cuTENSOR workspace of this stream.
    ///
    /// The buffer is dropped, which returns its memory to this stream's pool in stream order
    /// (cuTENSOR does not hold the workspace pointer on the handle between calls).
    #[cfg(cutensor_bindings)]
    pub fn release_cutensor_workspace(&self) {
        self.release_cutensor_workspace_f().rstsr_unwrap()
    }

    /// Fallible form of [`CudaStreamObj::release_cutensor_workspace`].
    #[cfg(cutensor_bindings)]
    pub fn release_cutensor_workspace_f(&self) -> Result<()> {
        self.cutensor_workspace_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        Ok(())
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

/// A locked, sentinel-primed mantissa readback slot of one stream.
///
/// The guard is acquired before the cuBLASLt state and the cuBLAS handle's lock and held for the
/// whole verified call; it releases the slot when dropped.
pub(crate) struct MantissaReadbackGuard<'a> {
    exec: &'a Arc<CudaStreamObj>,
    slot: MutexGuard<'a, Option<CudaBuffer<i32>>>,
}

impl MantissaReadbackGuard<'_> {
    fn buffer(&self) -> &CudaBuffer<i32> {
        self.slot.as_ref().expect("the guard primes the slot")
    }

    /// The device address the product writes its retained mantissa bit count into.
    pub(crate) fn device_ptr_on(&self) -> *mut core::ffi::c_int {
        self.buffer().device_ptr_on(self.exec) as *mut core::ffi::c_int
    }

    /// Synchronize the stream and read back the retained mantissa bit count.
    pub(crate) fn sync_and_read(&self) -> Result<i32> {
        let mut bits = MANTISSA_SENTINEL;
        crate::transfer::download_scalar(self.buffer(), 0, &mut bits)?;
        self.exec.synchronize_f()?;
        Ok(bits)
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
            eprintln!("skipping: no {} device visible", crate::backend::BACKEND);
            return;
        }
        let dev = DeviceCuda::default();
        let s1 = CudaStreamObj::new_f(&dev).unwrap();
        let h1 = s1.cusolver().unwrap_or_else(|| {
            panic!("{} should load on a {} machine", crate::backend::LIBSOLVER, crate::backend::BACKEND)
        });
        assert!(!h1.cu().is_null());
        assert!(std::ptr::eq(h1, s1.cusolver().unwrap()), "cached per stream");
        let s2 = CudaStreamObj::new_f(&dev).unwrap();
        assert_ne!(h1.cu(), s2.cusolver().unwrap().cu());
        s1.synchronize();
        s2.synchronize();
    }

    /// Same-stream temporaries are best-fit cached. Synchronization retains
    /// them, a generation trim keeps post-snapshot releases, and an idle
    /// over-limit trim reclaims the rest.
    #[cfg(rstsr_hip)]
    #[test]
    fn temp_buffer_is_recycled_per_stream() {
        if !crate::registry::is_available() {
            eprintln!("skipping: no {} device visible", crate::backend::BACKEND);
            return;
        }
        let dev = DeviceCuda::default();
        let stream = Arc::new(CudaStreamObj::new_f(&dev).unwrap());

        let first_ptr = {
            let buf = crate::buffer::TempBuffer::<u64>::new_f(&stream, 8).unwrap();
            let ptr = buf.device_ptr() as usize;
            drop(buf);
            ptr
        };
        assert_eq!(stream.temp_pool.lock().unwrap().bytes, 8 * core::mem::size_of::<u64>());
        stream.synchronize();
        assert_eq!(
            stream.temp_pool.lock().unwrap().bytes,
            8 * core::mem::size_of::<u64>(),
            "synchronize must retain cached temporaries"
        );

        let reused = crate::buffer::TempBuffer::<u64>::new_f(&stream, 4).unwrap();
        assert_eq!(reused.device_ptr() as usize, first_ptr, "a larger cached block should serve a smaller request");
        assert_eq!(reused.len(), 4);
        assert_eq!(stream.temp_pool.lock().unwrap().bytes, 0);

        drop(reused);
        let snapshot = stream.temp_generation();
        let newer = crate::buffer::TempBuffer::<u64>::new_f(&stream, 16).unwrap();
        drop(newer);
        stream.trim_temp_cache_through(snapshot);
        assert_eq!(
            stream.temp_pool.lock().unwrap().bytes,
            16 * core::mem::size_of::<u64>(),
            "a trim must retain temporaries released after its snapshot"
        );
        stream.synchronize();
        stream.trim_temp_cache_if_over_limit(0);
        assert_eq!(
            stream.temp_pool.lock().unwrap().bytes,
            0,
            "an idle over-limit trim should reclaim cached temporaries"
        );
        stream.synchronize();
        assert_eq!(stream.temp_pool.lock().unwrap().bytes, 0, "synchronize must keep an empty cache empty");
    }

    #[cfg(rstsr_hip)]
    #[test]
    fn pinned_upload_pool_tracks_dtk_and_trims_when_idle() {
        if !crate::registry::is_available() {
            eprintln!("skipping: no {} device visible", crate::backend::BACKEND);
            return;
        }
        let dev = DeviceCuda::default();
        let stream = Arc::new(CudaStreamObj::new_f(&dev).unwrap());
        let dst = crate::buffer::CudaBuffer::<u8>::new_f(&stream, 16).unwrap();
        stream.upload_bytes_async(dst.device_ptr() as u64, &[3u8; 16]).unwrap();
        let expected = usize::from(crate::hiprc::ABI_FAMILY == "dtk");
        assert_eq!(stream.pinned_uploads.lock().unwrap().len(), expected, "pinned staging is DTK-only");
        stream.synchronize();
        stream.trim_pinned_uploads(0);
        assert!(stream.pinned_uploads.lock().unwrap().is_empty(), "idle pinned slots should trim");
    }
}
