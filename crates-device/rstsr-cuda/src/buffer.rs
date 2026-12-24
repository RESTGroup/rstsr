//! Raw device buffer.

use crate::backend::BACKEND;
use crate::error::map_driver_error;
use crate::prelude_dev::*;
use core::marker::PhantomData;
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, SyncOnDrop};
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use std::any::TypeId;
use std::sync::Arc;

/// Owning device buffer of `len` elements of `T`; `DeviceRawAPI::Raw` for
/// `DeviceCuda`.
///
/// - `Clone` is a **deep device-to-device copy** on the allocation stream (value semantics:
///   `Tensor::clone` routes through `Raw::clone`).
/// - `len` is the *logical* element count and may be shrunk by `truncate` (the `unique*` family
///   relies on this); the underlying block keeps its capacity until drop.
/// - The allocation stream (inside `CudaSlice`) owns free/reuse ordering; it is not the same as the
///   device value's execution stream.
/// - Layout-identical to `CudaBuffer<MaybeUninit<T>>` (all `T`-dependence is behind `PhantomData`),
///   so the tensor layer's `Raw<T> <-> Raw<MaybeUninit<T>>` transmutes and the hand-written
///   `assume_init_impl` are sound.
/// - Allocation is byte-based through `CudaSlice<u8>`; the POD (`Copy`) restriction is enforced
///   where bytes cross the host boundary, not here.
pub struct CudaBuffer<T> {
    pub(crate) slice: CudaSlice<u8>,
    pub(crate) len: usize,
    pub(crate) _m: PhantomData<*const T>,
}

/// The logical allocation witness (`alloc_trace` feature): one per
/// `CudaBuffer` creation (fresh or cloned), minus one per drop. Tests assert the delta (0
/// for zero-copy cells, 1 for pack/clone cells) — logical buffers, pool
/// reuse included.
#[cfg(feature = "alloc_trace")]
static ALLOC_TRACE: core::sync::atomic::AtomicIsize = core::sync::atomic::AtomicIsize::new(0);

/// The current logical-allocation delta (allocations minus drops) since
/// process start; only under the `alloc_trace` feature.
#[cfg(feature = "alloc_trace")]
pub fn alloc_trace_delta() -> isize {
    ALLOC_TRACE.load(core::sync::atomic::Ordering::SeqCst)
}

impl<T> CudaBuffer<T> {
    /// Allocate an uninitialized buffer of `len` elements on `stream`
    /// (infallible: driver failure panics through the RSTSR error mapping).
    pub fn new(stream: &Arc<CudaStreamObj>, len: usize) -> Self {
        Self::new_f(stream, len).rstsr_unwrap()
    }

    /// Fallible allocation of an uninitialized buffer.
    ///
    /// On HIP, a failed allocation synchronizes the stream, reclaims cached
    /// temporaries, and retries once; that exceptional path may block.
    pub fn new_f(stream: &Arc<CudaStreamObj>, len: usize) -> Result<Self> {
        let byte_len = len
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| rstsr_error!(MemoryError, "{BACKEND} buffer length overflow: {len} elements"))?;
        let slice = if byte_len == 0 {
            stream.inner().null().map_err(map_driver_error)?
        } else {
            stream.alloc_bytes_f(byte_len)?
        };
        // counted once the buffer exists: a failed allocation leaves no live buffer
        #[cfg(feature = "alloc_trace")]
        {
            ALLOC_TRACE.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        }
        Ok(Self { slice, len, _m: PhantomData })
    }

    /// Wrap an existing raw slice as a logical buffer.
    ///
    /// The caller must have checked the byte length. This is used when a
    /// stream-local temporary cache hands a previously allocated block back.
    #[cfg(rstsr_hip)]
    pub(crate) fn from_raw_slice(slice: CudaSlice<u8>, len: usize) -> Self {
        #[cfg(feature = "alloc_trace")]
        {
            ALLOC_TRACE.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        }
        Self { slice, len, _m: PhantomData }
    }

    /// Logical element count.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the logical length is zero.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Shrink the logical length (capacity untouched). Used by `unique*`.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Base device pointer (erased). Never dereference on the host; this is
    /// the address device kernels and `get_index_ptr` operate on.
    pub fn device_ptr(&self) -> *const T {
        let (ptr, _record) = DevicePtr::<u8>::device_ptr(self.as_bytes(), self.slice.stream());
        ptr as *const T
    }

    /// Base device pointer with the read event recorded on `exec` — the
    /// stream that will actually read the buffer. Kernel argument paths
    /// must use this form so the allocation stream's free waits for the
    /// consuming launch (the plain accessor records on the allocation
    /// stream, which does not cover cross-stream readers).
    pub fn device_ptr_on(&self, exec: &Arc<CudaStreamObj>) -> *const T {
        self.device_ptr_raw_on(exec.inner())
    }

    /// `device_ptr_on` over a raw cudarc stream (memcpy fast paths).
    ///
    /// The read event is recorded when the returned guard drops; the guard
    /// must outlive the enqueued read (kernel launch / memcpy), or the free
    /// on the allocation stream can race the reader. Prefer
    /// [`CudaBuffer::read_ptr_on`] and the `FlatLaunch` argument builders,
    /// which hold the guard past the enqueue.
    pub(crate) fn device_ptr_raw_on(&self, stream: &Arc<cudarc::driver::CudaStream>) -> *const T {
        self.read_ptr_raw_on(stream).0
    }

    /// [`Self::device_ptr_on`] with the read-event guard handed back; the
    /// caller must keep it alive until after the read is enqueued.
    pub fn read_ptr_on<'a>(&'a self, exec: &'a Arc<CudaStreamObj>) -> (*const T, SyncOnDrop<'a>) {
        let (ptr, guard) = self.read_ptr_raw_on(exec.inner());
        (ptr, guard)
    }

    /// [`Self::read_ptr_on`] over a raw cudarc stream.
    pub(crate) fn read_ptr_raw_on<'a>(
        &'a self,
        stream: &'a Arc<cudarc::driver::CudaStream>,
    ) -> (*const T, SyncOnDrop<'a>) {
        let (ptr, guard) = DevicePtr::<u8>::device_ptr(self.as_bytes(), stream);
        (ptr as *const T, guard)
    }

    /// Mutable base device pointer (same caveats as [`Self::device_ptr`]).
    pub fn device_ptr_mut(&mut self) -> *mut T {
        let stream = self.as_bytes().stream().clone();
        let (ptr, _record) = DevicePtrMut::<u8>::device_ptr_mut(self.as_mut_bytes(), &stream);
        ptr as *mut T
    }

    /// The same buffer read as `CudaBuffer<U>`: `Some` iff `T` is `U` or `MaybeUninit<U>`.
    ///
    /// The fast-path dtype dispatch of the matmul drivers checks the type triple at run time and
    /// re-types the buffers, instead of widening every bound to the accelerated dtypes.
    pub(crate) fn view_as<U: 'static>(&self) -> Option<&CudaBuffer<U>>
    where
        T: 'static,
    {
        let same = TypeId::of::<T>() == TypeId::of::<U>();
        let uninit = TypeId::of::<T>() == TypeId::of::<MaybeUninit<U>>();
        if !(same || uninit) {
            return None;
        }
        // SAFETY: the two types differ only in `PhantomData<*const T>`, so their layouts are
        // identical (see the type documentation).
        Some(unsafe { &*(self as *const Self as *const CudaBuffer<U>) })
    }

    /// The stream this buffer was allocated on (owns free/reuse ordering).
    pub fn alloc_stream(&self) -> Arc<CudaStreamObj> {
        let stream = self.slice.stream();
        Arc::new(CudaStreamObj::wrap(stream.context().ordinal(), stream.clone()))
    }

    /// Take ownership of the underlying allocation as a raw device pointer
    /// (the wrapper's tracking events are dropped; the caller must re-wrap
    /// or free — used by `assume_init_impl`).
    pub(crate) fn leak_ptr(self) -> cudarc::driver::sys::CUdeviceptr {
        // forget via ManuallyDrop so the witness counts the leak as a live
        // allocation (it is never freed) — `leak()` itself needs the move
        let this = core::mem::ManuallyDrop::new(self);
        // SAFETY: `this` is forgotten right after; the field is read out once.
        // The wrapper's `leak()` is pointer-typed on HIP (only `CUdeviceptr`
        // itself is translated to an integer), so the address crosses as such.
        #[cfg(rstsr_hip)]
        unsafe {
            core::ptr::read(&this.slice).leak().expose_provenance() as cudarc::driver::sys::CUdeviceptr
        }
        #[cfg(not(rstsr_hip))]
        unsafe {
            core::ptr::read(&this.slice).leak()
        }
    }

    /// Consume the buffer into its raw slice without running `Drop`.
    ///
    /// The caller becomes responsible for recycling or freeing the allocation.
    #[cfg(rstsr_hip)]
    pub(crate) fn into_raw_slice(self) -> CudaSlice<u8> {
        let this = core::mem::ManuallyDrop::new(self);
        #[cfg(feature = "alloc_trace")]
        {
            ALLOC_TRACE.fetch_sub(1, core::sync::atomic::Ordering::SeqCst);
        }
        // SAFETY: `this` is never dropped, and its slice is moved out once.
        unsafe { core::ptr::read(&this.slice) }
    }

    /// Borrow as a raw byte slice (for memcpy sources).
    pub(crate) fn as_bytes(&self) -> &CudaSlice<u8> {
        &self.slice
    }

    /// Borrow as a mutable raw byte slice (for memcpy destinations).
    pub(crate) fn as_mut_bytes(&mut self) -> &mut CudaSlice<u8> {
        &mut self.slice
    }
}

/// A stream-local temporary device buffer.
///
/// On HIP the buffer is returned to its allocation stream's temporary cache
/// instead of being freed to the driver. Reuse is only valid on that same
/// stream: the next kernel is stream-ordered after the temporary's previous
/// consumer, so no completion event is needed. On other backends the buffer
/// simply drops as an ordinary [`CudaBuffer`].
///
/// Every access must be enqueued on the allocation stream before this value is
/// dropped; it must never be accessed from another stream.
pub(crate) struct TempBuffer<T> {
    buf: Option<CudaBuffer<T>>,
    #[cfg(rstsr_hip)]
    stream: Arc<CudaStreamObj>,
}

impl<T> TempBuffer<T> {
    /// Allocate a temporary on `stream`, reusing a cached block when possible.
    pub(crate) fn new_f(stream: &Arc<CudaStreamObj>, len: usize) -> Result<Self> {
        #[cfg(rstsr_hip)]
        if let Some(buf) = stream.take_temp::<T>(len) {
            return Ok(Self::from_buffer(stream, buf));
        }
        let buf = CudaBuffer::new_f(stream, len)?;
        Ok(Self::from_buffer(stream, buf))
    }

    /// Wrap an already allocated buffer that belongs to this stream.
    pub(crate) fn from_buffer(stream: &Arc<CudaStreamObj>, buf: CudaBuffer<T>) -> Self {
        assert_eq!(buf.as_bytes().stream(), stream.inner(), "temporary must belong to its stream");
        Self {
            buf: Some(buf),
            #[cfg(rstsr_hip)]
            stream: stream.clone(),
        }
    }
}

impl<T> core::ops::Deref for TempBuffer<T> {
    type Target = CudaBuffer<T>;

    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("temporary buffer is live outside its destructor")
    }
}

impl<T> core::ops::DerefMut for TempBuffer<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("temporary buffer is live outside its destructor")
    }
}

impl<T> Drop for TempBuffer<T> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            #[cfg(rstsr_hip)]
            {
                let slice = buf.into_raw_slice();
                self.stream.recycle_temp(slice);
            }
            #[cfg(not(rstsr_hip))]
            drop(buf);
        }
    }
}

impl<T> Clone for CudaBuffer<T> {
    /// Deep D2D copy on the allocation stream (value semantics).
    /// Panics through the RSTSR error mapping on driver failure (same class
    /// as `Vec::clone` on OOM).
    fn clone(&self) -> Self {
        self.clone_f().rstsr_unwrap()
    }
}

impl<T> CudaBuffer<T> {
    /// Fallible deep copy.
    pub fn clone_f(&self) -> Result<Self> {
        // the copy is a new logical buffer: the witness counts it like a fresh one
        #[cfg(feature = "alloc_trace")]
        let count = || ALLOC_TRACE.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        if self.len == 0 {
            let slice = self.slice.stream().null().map_err(map_driver_error)?;
            #[cfg(feature = "alloc_trace")]
            count();
            return Ok(Self { slice, len: 0, _m: PhantomData });
        }
        let slice = self.slice.try_clone().map_err(map_driver_error)?;
        #[cfg(feature = "alloc_trace")]
        count();
        Ok(Self { slice, len: self.len, _m: PhantomData })
    }
}

impl<T> core::fmt::Debug for CudaBuffer<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaBuffer").field("len", &self.len).field("ptr", &self.device_ptr()).finish()
    }
}

// # Safety
//
// The buffer is a plain device allocation; the data is only ever touched by
// device-side operations (kernels, memcpys) through the owning stream. The
// `PhantomData<*const T>` poison is deliberate (no host aliasing), and the
// manual impls are the same pattern cudarc uses for `CudaSlice`.
unsafe impl<T: Send> Send for CudaBuffer<T> {}
unsafe impl<T: Sync> Sync for CudaBuffer<T> {}

impl<T> Drop for CudaBuffer<T> {
    fn drop(&mut self) {
        #[cfg(feature = "alloc_trace")]
        {
            ALLOC_TRACE.fetch_sub(1, core::sync::atomic::Ordering::SeqCst);
        }
    }
}
