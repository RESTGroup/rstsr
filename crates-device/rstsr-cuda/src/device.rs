//! The CUDA device type.

use crate::buffer::CudaBuffer;
use crate::flags::{self, ComputeType32F, CudaRuntimeFlags};
use crate::registry::{ordinal_obj, CudaOrdinalObj};
use crate::stream::CudaStreamObj;
use rstsr_core::prelude_dev::*;
use std::sync::Arc;

/// The CUDA device type.
///
/// A device value carries:
/// - `ordinal`: the registry-canonical per-GPU identity (context, default stream, later BLAS
///   handles / kernel cache / allocator config);
/// - `stream`: the execution stream this device value runs ops on;
/// - `flags`: an optional runtime-flags override; `None` tracks the process-global default;
/// - `default_order`: the row/column-major default snapshot.
///
/// Cloning is cheap: heavy fields are Arc handles, the rest are small `Copy`
/// values. Every tensor's `Storage` carries its own device value (framework
/// convention).
///
/// `same_device` compares:
/// - ordinal identity (Arc ptr-eq);
/// - flags **as stored** (`None` vs `Some(x)` differ even when the global is `x`);
/// - `default_order` (the CPU-device precedent).
///
/// The execution stream is not compared: ops order foreign-stream inputs
/// with event record/wait, so tensors on different streams of one ordinal
/// interact correctly. Flags are compared as stored, never resolved.
#[derive(Clone, Debug)]
pub struct DeviceCuda {
    pub(crate) ordinal: Arc<CudaOrdinalObj>,
    pub(crate) stream: Arc<CudaStreamObj>,
    pub(crate) flags: Option<CudaRuntimeFlags>,
    pub(crate) default_order: FlagOrder,
}

impl DeviceCuda {
    /// Build (or fetch from the registry) the canonical per-ordinal object
    /// and return a device on its default (non-blocking) stream.
    pub fn new(ordinal: usize) -> Self {
        Self::new_f(ordinal).rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::new`].
    pub fn new_f(ordinal: usize) -> Result<Self> {
        let ordinal_obj = ordinal_obj(ordinal)?;
        let stream = ordinal_obj.default_stream.clone();
        Ok(Self { ordinal: ordinal_obj, stream, flags: None, default_order: FlagOrder::default() })
    }

    /// A device value of `ordinal` on a **fresh** stream (flags and order at
    /// their defaults). Panics through the error mapping; use
    /// [`DeviceCuda::new_stream_with_ordinal_f`] for the fallible form.
    pub fn new_stream_with_ordinal(ordinal: usize) -> Self {
        Self::new_stream_with_ordinal_f(ordinal).rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::new_stream_with_ordinal`].
    pub fn new_stream_with_ordinal_f(ordinal: usize) -> Result<Self> {
        let mut device = Self::new_f(ordinal)?;
        let stream = Arc::new(CudaStreamObj::new_f(&device)?);
        device.stream = stream;
        Ok(device)
    }

    /// Clone of this device value on a **fresh** stream of the same ordinal
    /// (keeps flags override and default order). Panics through the error
    /// mapping; use [`DeviceCuda::new_stream_f`] for the fallible form.
    pub fn new_stream(&self) -> Self {
        self.new_stream_f().rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::new_stream`].
    pub fn new_stream_f(&self) -> Result<Self> {
        let mut device = self.clone();
        let stream = Arc::new(CudaStreamObj::new_f(self)?);
        device.stream = stream;
        Ok(device)
    }

    /// Immutable twin of [`DeviceCuda::set_stream`]: this device value on
    /// `stream`, otherwise unchanged.
    ///
    /// # Panics
    ///
    /// Panics if `stream` belongs to a different ordinal.
    pub fn with_stream(self, stream: &Arc<CudaStreamObj>) -> Self {
        let mut device = self;
        device.set_stream(stream.clone());
        device
    }

    /// The CUDA ordinal of this device.
    pub fn ordinal(&self) -> usize {
        self.ordinal.ordinal()
    }

    /// The shared per-ordinal object (context, default stream, later BLAS
    /// handles / kernel cache / allocator config).
    ///
    /// Use with [`crate::kernel::make_key`] and
    /// [`CudaOrdinalObj::kernel_function`] to load generated kernels.
    pub fn ordinal_obj(&self) -> &Arc<CudaOrdinalObj> {
        &self.ordinal
    }

    /// The execution stream this device value runs ops on.
    pub fn stream(&self) -> &Arc<CudaStreamObj> {
        &self.stream
    }

    /// Switch the execution stream (mutating setter, like
    /// `set_default_order`). Cross-stream producer/consumer stays explicit:
    /// clone the device, `set_stream`, then re-tag entry tensors via
    /// `to_device`.
    ///
    /// # Panics
    ///
    /// Panics if `stream` belongs to a different ordinal. Use
    /// [`DeviceCuda::set_stream_f`] for the fallible form.
    pub fn set_stream(&mut self, stream: Arc<CudaStreamObj>) {
        self.set_stream_f(stream).rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::set_stream`]: same conditions, error
    /// instead of panic.
    pub fn set_stream_f(&mut self, stream: Arc<CudaStreamObj>) -> Result<()> {
        rstsr_assert_eq!(stream.ordinal(), self.ordinal(), DeviceMismatch, "stream belongs to a different ordinal")?;
        self.stream = stream;
        Ok(())
    }

    /// Resolve flags at launch time: override if pinned, else the global.
    pub fn flags(&self) -> CudaRuntimeFlags {
        self.flags.unwrap_or_else(flags::default_flags)
    }

    /// The stored flags override (comparison uses this, not [`Self::flags`]).
    pub fn flags_override(&self) -> Option<CudaRuntimeFlags> {
        self.flags
    }

    /// Pin (`Some`) or unpin (`None`) the flags of this device value.
    pub fn set_flags_override(&mut self, flags: Option<CudaRuntimeFlags>) {
        self.flags = flags;
    }

    /// Immutable twin of [`DeviceCuda::set_flags_override`]: this device value with `flags`
    /// pinned, otherwise unchanged.
    pub fn with_flags(mut self, flags: CudaRuntimeFlags) -> Self {
        self.flags = Some(flags);
        self
    }

    /// Shortcut accessor for the common flag.
    pub fn compute_type_32f(&self) -> ComputeType32F {
        self.flags().compute_type_32f
    }

    /// The ordinal's default stream.
    pub fn default_stream(&self) -> Arc<CudaStreamObj> {
        self.ordinal.default_stream.clone()
    }

    /// Block the host until this device value's execution stream completes.
    /// Panics through the error mapping; use [`DeviceCuda::synchronize_f`]
    /// for the fallible form.
    pub fn synchronize(&self) {
        self.synchronize_f().rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::synchronize`].
    pub fn synchronize_f(&self) -> Result<()> {
        self.stream.synchronize_f()
    }

    /// Compute capability `(major, minor)` of this device. Panics through
    /// the error mapping; use [`DeviceCuda::compute_capability_f`] for the
    /// fallible form.
    pub fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability_f().rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::compute_capability`].
    pub fn compute_capability_f(&self) -> Result<(i32, i32)> {
        self.ordinal.compute_capability_f()
    }

    /// `(free, total)` device memory in bytes. Panics through the error
    /// mapping; use [`DeviceCuda::memory_info_f`] for the fallible form.
    pub fn memory_info(&self) -> (usize, usize) {
        self.memory_info_f().rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::memory_info`].
    pub fn memory_info_f(&self) -> Result<(usize, usize)> {
        self.ordinal.memory_info_f()
    }
}

impl Default for DeviceCuda {
    /// Ordinal 0. Panics through the error mapping on CUDA-less machines —
    /// a device the program cannot use should fail loudly.
    fn default() -> Self {
        DeviceCuda::new(0)
    }
}

impl DeviceBaseAPI for DeviceCuda {
    /// Same ordinal + flags-as-stored + order. The execution stream is NOT
    /// compared: stream differences are an op-level ordering concern
    /// (event record/wait on foreign-stream inputs), not a type-level gate.
    fn same_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ordinal, &other.ordinal)
            && self.flags == other.flags
            && self.default_order == other.default_order
    }

    fn default_order(&self) -> FlagOrder {
        self.default_order
    }

    fn set_default_order(&mut self, order: FlagOrder) {
        self.default_order = order;
    }
}

impl<T> DeviceRawAPI<T> for DeviceCuda {
    type Raw = CudaBuffer<T>;
}

// `T: Copy` (POD): buffer contents are raw device bytes, and
// `get_index`/`set_index` reinterpret those bytes through a host staging
// buffer. Unlike the CPU device (which stores a real `Vec<T>`), byte storage
// cannot represent owned non-POD values such as `String`.
impl<T: Copy> DeviceStorageAPI<T> for DeviceCuda {
    fn len<R>(storage: &Storage<R, T, Self>) -> usize
    where
        R: DataAPI<Data = Self::Raw>,
    {
        storage.raw().len()
    }

    fn get_index<R>(storage: &Storage<R, T, Self>, index: usize) -> T
    where
        T: Clone,
        R: DataAPI<Data = Self::Raw>,
    {
        // Single-element D2H on the allocation stream + sync; the trait is
        // infallible, so errors panic through the mapping.
        // DEFER: batched/fallible variant; per-element sync is debug-grade.
        let raw = storage.raw();
        assert!(index < raw.len(), "get_index out of bounds");
        crate::transfer::d2h_scalar(raw, index)
    }

    fn get_index_ptr<R>(storage: &Storage<R, T, Self>, index: usize) -> *const T
    where
        R: DataAPI<Data = Self::Raw>,
    {
        // Device address; never host-dereferenceable.
        let base = storage.raw().device_ptr();
        assert!(index < storage.raw().len(), "get_index_ptr out of bounds");
        unsafe { base.add(index) }
    }

    fn get_index_mut_ptr<R>(storage: &mut Storage<R, T, Self>, index: usize) -> *mut T
    where
        R: DataMutAPI<Data = Self::Raw>,
    {
        let base = storage.raw_mut().device_ptr_mut();
        assert!(index < storage.raw().len(), "get_index_mut_ptr out of bounds");
        unsafe { base.add(index) }
    }

    fn set_index<R>(storage: &mut Storage<R, T, Self>, index: usize, value: T)
    where
        R: DataMutAPI<Data = Self::Raw>,
    {
        // DEFER: batched variant; per-element sync is debug-grade.
        assert!(index < storage.raw().len(), "set_index out of bounds");
        // The H2D runs on the allocation stream; order prior execution-stream
        // work first (no-op when both streams match).
        let exec = storage.device().stream().clone();
        let _order = crate::kernel::order_output(storage.raw(), &exec).rstsr_unwrap();
        crate::transfer::h2d_scalar(storage.raw_mut(), index, value);
    }
}

// POD-only storage (see `DeviceStorageAPI` above); finer capability gating
// lives on the op-impl level (`CudaDType`).
impl<T: Copy> DeviceAPI<T> for DeviceCuda {}

/// Display prints `cuda:<ordinal>`; `Debug` is the detailed form.
impl core::fmt::Display for DeviceCuda {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cuda:{}", self.ordinal.ordinal())
    }
}

/// A device on ordinal `ordinal` (registry-canonical). Panics through the
/// error mapping; use [`device_f`] for the fallible form.
pub fn device(ordinal: usize) -> DeviceCuda {
    DeviceCuda::new(ordinal)
}

/// Fallible form of [`device`].
pub fn device_f(ordinal: usize) -> Result<DeviceCuda> {
    DeviceCuda::new_f(ordinal)
}

/// `(free, total)` memory of `device` in bytes. Panics through the error
/// mapping; use [`memory_info_f`] for the fallible form.
pub fn memory_info(device: &DeviceCuda) -> (usize, usize) {
    device.memory_info()
}

/// Fallible form of [`memory_info`].
pub fn memory_info_f(device: &DeviceCuda) -> Result<(usize, usize)> {
    device.memory_info_f()
}
