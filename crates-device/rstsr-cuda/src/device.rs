//! The CUDA device type.

use crate::buffer::CudaBuffer;
use crate::compute_mode::{ComputeMode, MatMulResolution, ResolutionVerdict, WorkspaceOom, WorkspacePolicy};
use crate::dtype::CudaDType;
use crate::flags::{self, CudaRuntimeFlags};
use crate::matmul::geom::resolve_geom;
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
        self.flags.clone().unwrap_or_else(flags::default_flags)
    }

    /// The stored flags override (comparison uses this, not [`Self::flags`]).
    pub fn flags_override(&self) -> Option<CudaRuntimeFlags> {
        self.flags.clone()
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

    /// The workspace policy this device value resolves to (governs both the GEMM and the cuTENSOR
    /// per-stream workspaces; cuSOLVER's LAPACK work buffers are independent).
    pub fn workspace_policy(&self) -> WorkspacePolicy {
        self.flags().workspace_policy
    }

    /// Pin a workspace policy on this device value (governs both the GEMM and the cuTENSOR
    /// per-stream workspaces).
    pub fn set_workspace_policy(&mut self, policy: WorkspacePolicy) {
        let mut flags = self.flags();
        flags.workspace_policy = policy;
        self.flags = Some(flags);
    }

    /// Immutable twin of [`DeviceCuda::set_workspace_policy`] (governs both the GEMM and the
    /// cuTENSOR per-stream workspaces).
    pub fn with_workspace_policy(mut self, policy: WorkspacePolicy) -> Self {
        self.set_workspace_policy(policy);
        self
    }

    /// The workspace OOM policy this device value resolves to (governs both the GEMM and the
    /// cuTENSOR per-stream workspace allocations).
    pub fn workspace_oom(&self) -> WorkspaceOom {
        self.flags().workspace_oom
    }

    /// Pin a workspace OOM policy on this device value.
    pub fn set_workspace_oom(&mut self, oom: WorkspaceOom) {
        let mut flags = self.flags();
        flags.workspace_oom = oom;
        self.flags = Some(flags);
    }

    /// Immutable twin of [`DeviceCuda::set_workspace_oom`].
    pub fn with_workspace_oom(mut self, oom: WorkspaceOom) -> Self {
        self.set_workspace_oom(oom);
        self
    }

    /// Release the cached GEMM workspace of this device value's stream.
    ///
    /// The cuBLAS handle is reset to the library's default workspace pool first, so the buffer is
    /// not freed under a handle that still points into it; the memory then returns to the stream's
    /// pool in stream order.
    pub fn release_gemm_workspace(&self) {
        self.stream.release_gemm_workspace()
    }

    /// Fallible form of [`DeviceCuda::release_gemm_workspace`].
    pub fn release_gemm_workspace_f(&self) -> Result<()> {
        self.stream.release_gemm_workspace_f()
    }

    /// The byte length of the GEMM workspace currently cached on this device value's stream.
    pub fn gemm_workspace_bytes(&self) -> usize {
        self.stream.gemm_workspace_bytes()
    }

    /// The byte length of the cuTENSOR workspace currently cached on this device value's stream.
    #[cfg(cutensor_bindings)]
    pub fn cutensor_workspace_bytes(&self) -> usize {
        self.stream.cutensor_workspace_bytes()
    }

    /// Release the cached cuTENSOR workspace of this device value's stream (the memory returns to
    /// the stream's pool in stream order).
    #[cfg(cutensor_bindings)]
    pub fn release_cutensor_workspace(&self) {
        self.stream.release_cutensor_workspace()
    }

    /// Fallible form of [`DeviceCuda::release_cutensor_workspace`].
    #[cfg(cutensor_bindings)]
    pub fn release_cutensor_workspace_f(&self) -> Result<()> {
        self.stream.release_cutensor_workspace_f()
    }

    /// Resolve how `a @ b` would run under this device value's compute rules, without launching
    /// anything or allocating the GEMM workspace.
    ///
    /// The result names the rule that fits, the route that would take it, and the workspace the
    /// route would need; `driver` is `None` and the verdict carries the exhaustion message when no
    /// rule and route fits. Pass the operands as a call would (`a` and `b` in their mathematical
    /// roles); the output address is unknown before a launch, so the cuBLASLt alignment class of
    /// `c` is resolved as the most-aligned one.
    pub fn resolve_matmul<TA, TB, TC, DA, DB>(
        &self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
    ) -> MatMulResolution
    where
        DA: DimAPI,
        DB: DimAPI,
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
        TA: core::ops::Mul<TB, Output = TC>,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        self.resolve_matmul_f::<TA, TB, TC, DA, DB>(a, b).rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::resolve_matmul`].
    pub fn resolve_matmul_f<TA, TB, TC, DA, DB>(
        &self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
    ) -> Result<MatMulResolution>
    where
        DA: DimAPI,
        DB: DimAPI,
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
        TA: core::ops::Mul<TB, Output = TC>,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        self.resolve_matmul_as_f::<TC, TA, TB, DA, DB>(a, b)
    }

    /// [`DeviceCuda::resolve_matmul`] with an explicit output type, for mixed-storage products
    /// such as `f16 @ f16 -> f32`.
    pub fn resolve_matmul_as<TC, TA, TB, DA, DB>(
        &self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
    ) -> MatMulResolution
    where
        DA: DimAPI,
        DB: DimAPI,
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        self.resolve_matmul_as_f::<TC, TA, TB, DA, DB>(a, b).rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::resolve_matmul_as`].
    pub fn resolve_matmul_as_f<TC, TA, TB, DA, DB>(
        &self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
    ) -> Result<MatMulResolution>
    where
        DA: DimAPI,
        DB: DimAPI,
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        self.resolve_matmul_with::<TC, TA, TB, DA, DB>(a, b, None)
    }

    /// [`DeviceCuda::resolve_matmul_as`] under an ordered per-call list of compute modes
    /// (replacing the device rules for the output type).
    pub fn resolve_matmul_with_policies<TC, TA, TB, DA, DB>(
        &self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) -> MatMulResolution
    where
        DA: DimAPI,
        DB: DimAPI,
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        self.resolve_matmul_with_policies_f::<TC, TA, TB, DA, DB>(a, b, modes).rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::resolve_matmul_with_policies`].
    pub fn resolve_matmul_with_policies_f<TC, TA, TB, DA, DB>(
        &self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) -> Result<MatMulResolution>
    where
        DA: DimAPI,
        DB: DimAPI,
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        let modes: Vec<ComputeMode> = modes.into_iter().map(Into::into).collect();
        self.resolve_matmul_with::<TC, TA, TB, DA, DB>(a, b, Some(&modes))
    }

    /// The shared body of the `resolve_matmul*` entries.
    fn resolve_matmul_with<TC, TA, TB, DA, DB>(
        &self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        modes: Option<&[ComputeMode]>,
    ) -> Result<MatMulResolution>
    where
        DA: DimAPI,
        DB: DimAPI,
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        let (a, b) = (a.view(), b.view());
        rstsr_assert!(self.same_device(a.device()), DeviceMismatch)?;
        rstsr_assert!(self.same_device(b.device()), DeviceMismatch)?;
        let order = a.device().default_order();
        let (la, lb) = (a.layout().to_dim::<IxD>()?, b.layout().to_dim::<IxD>()?);
        let cfg = LayoutMatMulConfig::<DA, DB>::layout_matmul(a.layout(), b.layout(), order)?;
        let lc = cfg.lc;
        let geom = resolve_geom(order, &lc, &la, &lb)?;
        let flags = a.device().flags();
        let fold =
            |base: *const u8, off: usize, esz: usize| (base as u64).wrapping_add((off as u64).wrapping_mul(esz as u64));
        let (pa, ea, pb, eb) = if geom.swapped {
            (
                b.raw().device_ptr() as *const u8,
                core::mem::size_of::<TB>(),
                a.raw().device_ptr() as *const u8,
                core::mem::size_of::<TA>(),
            )
        } else {
            (
                a.raw().device_ptr() as *const u8,
                core::mem::size_of::<TA>(),
                b.raw().device_ptr() as *const u8,
                core::mem::size_of::<TB>(),
            )
        };
        // the output does not exist yet: its address class is unknown
        let ptrs = [fold(pa, geom.a.0, ea), fold(pb, geom.b.0, eb), 0];
        let same_ab_buf = std::ptr::eq(a.raw().device_ptr() as *const u8, b.raw().device_ptr() as *const u8);
        crate::matmul::drivers::resolve_layouts::<TA, TB, TC>(
            a.device(),
            &geom,
            same_ab_buf,
            false,
            ptrs,
            &flags,
            modes,
        )
    }

    /// Resolve a contiguous product of `m x k` with `k x n` into `m x n` (with an optional leading
    /// batch axis), without allocating or launching anything.
    pub fn resolve_matmul_shapes<TA, TB, TC>(&self, m: usize, n: usize, k: usize, batch: usize) -> MatMulResolution
    where
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
    {
        self.resolve_matmul_shapes_f::<TA, TB, TC>(m, n, k, batch).rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::resolve_matmul_shapes`].
    pub fn resolve_matmul_shapes_f<TA, TB, TC>(
        &self,
        m: usize,
        n: usize,
        k: usize,
        batch: usize,
    ) -> Result<MatMulResolution>
    where
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
    {
        let order = self.default_order();
        let (la, lb, lc) = if batch <= 1 {
            (contiguous_layout(order, &[m, k])?, contiguous_layout(order, &[k, n])?, contiguous_layout(order, &[m, n])?)
        } else {
            (
                contiguous_layout(order, &[batch, m, k])?,
                contiguous_layout(order, &[batch, k, n])?,
                contiguous_layout(order, &[batch, m, n])?,
            )
        };
        let geom = resolve_geom(order, &lc, &la, &lb)?;
        let flags = self.flags();
        crate::matmul::drivers::resolve_layouts::<TA, TB, TC>(self, &geom, false, false, [0; 3], &flags, None)
    }

    /// The GEMM workspace bytes a contiguous product of these shapes would need on this device,
    /// without allocating it.
    pub fn gemm_workspace_requirement<TA, TB, TC>(&self, m: usize, n: usize, k: usize, batch: usize) -> usize
    where
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
    {
        self.gemm_workspace_requirement_f::<TA, TB, TC>(m, n, k, batch).rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::gemm_workspace_requirement`]: the decline reason when no
    /// rule and route fits the shapes.
    pub fn gemm_workspace_requirement_f<TA, TB, TC>(&self, m: usize, n: usize, k: usize, batch: usize) -> Result<usize>
    where
        TA: CudaDType,
        TB: CudaDType,
        TC: CudaDType,
    {
        let resolved = self.resolve_matmul_shapes_f::<TA, TB, TC>(m, n, k, batch)?;
        if resolved.is_ran() {
            Ok(resolved.workspace_bytes)
        } else {
            match resolved.verdict {
                ResolutionVerdict::Declined(reason) => Err(rstsr_error!(UnImplemented, "{}", reason)),
                ResolutionVerdict::Ran => Ok(resolved.workspace_bytes),
            }
        }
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

/// A contiguous layout of `shape` in the given major order.
fn contiguous_layout(order: FlagOrder, shape: &[usize]) -> Result<Layout<IxD>> {
    let mut stride = vec![1isize; shape.len()];
    match order {
        FlagOrder::RowMajor => {
            for i in (0..shape.len().saturating_sub(1)).rev() {
                stride[i] = stride[i + 1] * shape[i + 1] as isize;
            }
        },
        FlagOrder::ColMajor => {
            for i in 1..shape.len() {
                stride[i] = stride[i - 1] * shape[i - 1] as isize;
            }
        },
    }
    Layout::<IxD>::new(shape.to_vec(), stride, 0)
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
