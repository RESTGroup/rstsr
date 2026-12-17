//! The CUDA device type.

use crate::buffer::CudaBuffer;
use crate::compute_mode::{
    ComputeCapabilities, ComputeMode, MatMulResolution, ResolutionVerdict, WorkspaceOom, WorkspacePolicy,
};
use crate::dtype::CudaDType;
use crate::flags::{self, CudaRuntimeFlags};
use crate::matmul::geom::resolve_geom;
use crate::registry::{ordinal_obj, CudaOrdinalObj};
use crate::stream::CudaStreamObj;
use num::Num;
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
    ///
    /// The shapes form encodes at most one leading batch axis (`[batch, m, k]`, or `[m, k]` when
    /// `batch <= 1`); arbitrary batch rank goes through the tensor-taking
    /// [`DeviceCuda::resolve_matmul`] entries, where the default chain can report naive `Ran` with
    /// zero workspace for a rank-17 fallback.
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
    ///
    /// Invalid requests (geometry or dtype triple, malformed rules) return
    /// `Err(InvalidValue)`/`Err(InvalidLayout)`; a capability decline is returned as
    /// `Err(UnImplemented)`, mirroring execution.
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

    /// A host-side snapshot of which compute policies this device and its loaded CUDA libraries
    /// can resolve, across every operation family, output type and policy. Panics through the
    /// error mapping; use [`DeviceCuda::compute_capabilities_f`] for the fallible form.
    ///
    /// On CUDA this is a pure host query: no GPU launch, no workspace allocation, no heuristic
    /// query. On HIP, checking hipTensor's baseline support may create the cached ordinal handle
    /// and run its baseline contraction plan probe (still no device buffer, launch or workspace
    /// allocation); `cutensor_version` then reports baseline-supported availability. The verdicts
    /// come from the same shared gates the drivers run.
    pub fn compute_capabilities(&self) -> ComputeCapabilities {
        self.compute_capabilities_f().rstsr_unwrap()
    }

    /// Fallible form of [`DeviceCuda::compute_capabilities`].
    pub fn compute_capabilities_f(&self) -> Result<ComputeCapabilities> {
        let device_name = self.ordinal_obj().context().name().map_err(crate::error::map_driver_error)?;
        let cc = self.compute_capability_f()?;
        let flags = self.flags();
        let cublas_version =
            self.stream().cublas().and_then(|b| crate::cublas_wrap::symbols::cublas_version(b.raw_handle()));
        let cublaslt_version = crate::cublas_wrap::symbols::cublaslt_version();
        let cusolver_version = crate::cusolver_wrap::symbols::cusolver_version();
        let cusolver_available = crate::cusolver_wrap::symbols::cusolver_available();
        #[cfg(all(cutensor_bindings, rstsr_hip))]
        let cutensor_version =
            self.ordinal_obj().cutensor().is_some().then(crate::cutensor_wrap::handle::cutensor_raw_version).flatten();
        #[cfg(all(cutensor_bindings, not(rstsr_hip)))]
        let cutensor_version = crate::cutensor_wrap::handle::cutensor_raw_version();
        #[cfg(not(cutensor_bindings))]
        let cutensor_version = None;
        #[cfg(rstsr_hip)]
        let device_arch = self.ordinal_obj().gfx_arch_number().ok().map(|n| format!("gfx{n}"));
        #[cfg(not(rstsr_hip))]
        let device_arch = Some(format!("sm_{}.{}", cc.0, cc.1));
        Ok(build_compute_capabilities(
            device_name,
            device_arch,
            cc,
            cublas_version,
            cublaslt_version,
            cusolver_version,
            cusolver_available,
            cutensor_version,
            &flags,
        ))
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

/// Build the capability report from host-only facts, evaluating the four shared gates
/// (matmul drivers, cuBLAS BLAS-3, cuSOLVER, cuTENSOR) for every `(op, output, policy)` triple.
/// Pure: no GPU launch, no workspace allocation, no heuristic query.
pub(crate) fn build_compute_capabilities(
    device_name: String,
    device_arch: Option<String>,
    cc: (i32, i32),
    cublas_version: Option<i32>,
    cublaslt_version: Option<usize>,
    cusolver_version: Option<i32>,
    cusolver_available: bool,
    cutensor_version: Option<usize>,
    flags: &CudaRuntimeFlags,
) -> ComputeCapabilities {
    use crate::compute_mode::{CapabilityEntry, ComputeCapabilities, ComputeOpFamily, ComputePolicy, OutputType};
    use crate::cublas_wrap::gate::{blas3_controls, ClassicAsk, CublasRuntime};
    use crate::cusolver_wrap::gate::{cusolver_controls, CusolverAsk, CusolverRuntime};

    let cublas_rt = CublasRuntime { cc, version: cublas_version };
    let cusolver_rt = CusolverRuntime { cc, version: cusolver_version };
    let mut entries = Vec::with_capacity(ComputeOpFamily::ALL.len() * OutputType::ALL.len() * ComputePolicy::ALL.len());
    for &op in ComputeOpFamily::ALL.iter() {
        for &output in OutputType::ALL.iter() {
            for &policy in ComputePolicy::ALL.iter() {
                let mode = ComputeMode::new(policy);
                let (resolvable, note) = match op {
                    ComputeOpFamily::Gemm => crate::matmul::drivers::gemm_capability(
                        output,
                        policy,
                        flags,
                        cc,
                        cublas_version,
                        cublaslt_version,
                    ),
                    ComputeOpFamily::Blas3 => {
                        if cublas_version.is_none() {
                            (false, crate::backend::NO_BLAS_DEVICE)
                        } else {
                            match blas3_controls(output, mode, flags, cublas_rt) {
                                ClassicAsk::Run(_) => (true, crate::backend::SERVED_BLAS3),
                                ClassicAsk::No(why) => (false, why),
                            }
                        }
                    },
                    ComputeOpFamily::Cusolver => {
                        #[cfg(rstsr_hip)]
                        let cusolver_present = cusolver_available;
                        #[cfg(not(rstsr_hip))]
                        let cusolver_present = cusolver_version.is_some();
                        if !cusolver_present {
                            (false, crate::backend::NO_SOLVER_DEVICE)
                        } else {
                            match cusolver_controls(output, mode, flags, cusolver_rt) {
                                CusolverAsk::Run(_) => (true, crate::backend::SERVED_SOLVER),
                                CusolverAsk::No(why) => (false, why),
                            }
                        }
                    },
                    #[cfg(not(cutensor_bindings))]
                    ComputeOpFamily::Cutensor => (false, crate::backend::TENSOR_BINDINGS_OFF),
                    #[cfg(cutensor_bindings)]
                    ComputeOpFamily::Cutensor => {
                        use crate::einsum::flags::cutensor_controls;
                        if cutensor_version.is_none() {
                            (false, crate::backend::NO_TENSOR_LIB)
                        } else {
                            match cutensor_controls(output, mode, flags, cc) {
                                crate::einsum::flags::CutensorAsk::No(why) => (false, why),
                                crate::einsum::flags::CutensorAsk::Run(desc) => {
                                    if desc.resolve().is_ok() {
                                        (true, crate::backend::SERVED_TENSOR)
                                    } else {
                                        (false, crate::backend::TENSOR_DESC_MISSING)
                                    }
                                },
                            }
                        }
                    },
                };
                entries.push(CapabilityEntry { op, output, policy, resolvable, note });
            }
        }
    }
    ComputeCapabilities {
        device_name,
        device_arch,
        compute_capability: cc,
        cublas_version,
        cublaslt_version,
        cusolver_version,
        cusolver_available,
        cutensor_version,
        entries,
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

/// Combined numeric marker (`DeviceNumAPI`): every kernel-representable
/// `Num` type. The reflexive `DTypeCastAPI<T> for T` impl covers the
/// assign supertraits, so no extra bound is needed; half/complex carry
/// `Num` through their crates.
impl<T, D> DeviceNumAPI<T, D> for DeviceCuda
where
    T: CudaDType + Num,
    D: DimAPI,
{
}

/// Combined complex-float marker (`DeviceComplexFloatAPI`): the four
/// cuBLAS-representable scalar kinds (`f32`/`f64`/`c32`/`c64`), through
/// the precise `CudaBlasFloat` bound — half is not covered.
impl<T, D> DeviceComplexFloatAPI<T, D> for DeviceCuda
where
    T: crate::dtype::CudaBlasFloat,
    T::Real: CudaDType + crate::dtype::CudaComplexFrom + Num,
    D: DimAPI,
{
}

/// Display prints the backend and ordinal (`cuda:<ordinal>` or `hip:<ordinal>`); `Debug` is the
/// detailed form.
impl core::fmt::Display for DeviceCuda {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        #[cfg(rstsr_hip)]
        {
            write!(f, "hip:{}", self.ordinal.ordinal())
        }
        #[cfg(not(rstsr_hip))]
        {
            write!(f, "cuda:{}", self.ordinal.ordinal())
        }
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

#[cfg(test)]
mod capabilities_tests {
    use super::*;
    use crate::compute_mode::{ComputeOpFamily, ComputePolicy, OutputType, Reduction, WorkspacePolicy};
    use crate::flags::CudaRuntimeFlags;

    /// A synthetic capability report; every loaded-library fact is supplied, so the test stays off
    /// the GPU and off this machine's libraries (except where noted).
    fn caps(
        cc: (i32, i32),
        cublas: Option<i32>,
        cublaslt: Option<usize>,
        cusolver: Option<i32>,
        cutensor: Option<usize>,
        edit: impl FnOnce(&mut CudaRuntimeFlags),
    ) -> ComputeCapabilities {
        caps_full(cc, cublas, cublaslt, cusolver, cusolver.is_some(), cutensor, edit)
    }

    #[allow(clippy::too_many_arguments)]
    fn caps_full(
        cc: (i32, i32),
        cublas: Option<i32>,
        cublaslt: Option<usize>,
        cusolver: Option<i32>,
        cusolver_available: bool,
        cutensor: Option<usize>,
        edit: impl FnOnce(&mut CudaRuntimeFlags),
    ) -> ComputeCapabilities {
        let mut flags = CudaRuntimeFlags::default();
        edit(&mut flags);
        #[cfg(rstsr_hip)]
        let arch = Some(format!("gfx{}{:02}", cc.0, cc.1));
        #[cfg(not(rstsr_hip))]
        let arch = Some(format!("sm_{}.{}", cc.0, cc.1));
        build_compute_capabilities(
            "test gpu".into(),
            arch,
            cc,
            cublas,
            cublaslt,
            cusolver,
            cusolver_available,
            cutensor,
            &flags,
        )
    }

    fn capable() -> ComputeCapabilities {
        caps((9, 0), Some(130_000), Some(130_000), Some(12_200), Some(20008), |_| {})
    }

    /// The report covers every `(op, output, policy)` triple, in canonical order.
    #[test]
    fn entries_cover_the_canonical_order() {
        let report = capable();
        assert_eq!(report.entries.len(), 192);
        let expected = ComputeOpFamily::ALL
            .iter()
            .flat_map(|&op| OutputType::ALL.iter().map(move |&o| (op, o)))
            .flat_map(|(op, output)| ComputePolicy::ALL.iter().map(move |&p| (op, output, p)));
        for (entry, (op, output, policy)) in report.entries.iter().zip(expected) {
            assert_eq!((entry.op, entry.output, entry.policy), (op, output, policy));
        }
        for op in ComputeOpFamily::ALL {
            for output in OutputType::ALL {
                for policy in ComputePolicy::ALL {
                    let e = report.entry(op, output, policy).expect("every triple is covered");
                    assert_eq!(e.op, op);
                    assert_eq!(e.output, output);
                    assert_eq!(e.policy, policy);
                    assert_eq!(e.resolvable, report.supports(op, output, policy));
                    assert!(!e.note.is_empty());
                }
            }
        }
    }

    /// A `plan` refusal is reported verbatim: the policy does not apply to the triple.
    #[test]
    fn gemm_plan_refusals_are_reported() {
        let report = capable();
        for (output, policy) in [
            (OutputType::C32, ComputePolicy::Reduced(Reduction::Fp16)),
            (OutputType::F64, ComputePolicy::Reduced(Reduction::Tf32)),
            (OutputType::F16, ComputePolicy::Emulated),
            (OutputType::BF16, ComputePolicy::Emulated),
        ] {
            assert!(!report.supports(ComputeOpFamily::Gemm, output, policy), "{output:?} {policy:?}");
        }
        assert!(report.supports(ComputeOpFamily::Gemm, OutputType::F64, ComputePolicy::Effective));
        assert!(report.supports(ComputeOpFamily::Gemm, OutputType::F32, ComputePolicy::Performant));
    }

    /// A missing library refuses every family that needs it, with the availability reason.
    #[test]
    fn missing_libraries_are_refused() {
        let report = caps((9, 0), None, None, None, None, |_| {});
        // the in-house kernels keep serving GEMM without any vendor library
        assert!(report.supports(ComputeOpFamily::Gemm, OutputType::F64, ComputePolicy::Effective));
        for op in [ComputeOpFamily::Blas3, ComputeOpFamily::Cusolver, ComputeOpFamily::Cutensor] {
            assert!(!report.supports(op, OutputType::F64, ComputePolicy::Effective), "{op:?}");
        }
        assert!(report
            .entry(ComputeOpFamily::Blas3, OutputType::F64, ComputePolicy::Effective)
            .unwrap()
            .note
            .contains(crate::backend::NO_BLAS_DEVICE));
        assert!(report
            .entry(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Effective)
            .unwrap()
            .note
            .contains(crate::backend::NO_SOLVER_DEVICE));
    }

    /// cuSOLVER availability is independent of its version query: HIP gates on device
    /// availability, while CUDA keeps the original version predicate.
    #[test]
    fn cusolver_availability_is_independent_of_the_version_query() {
        // A version without device availability: HIP refuses; CUDA keeps its version predicate.
        let version_only = caps_full((9, 0), Some(130_000), Some(130_000), Some(12_200), false, Some(20008), |_| {});
        assert_eq!(version_only.cusolver_version, Some(12_200));
        assert!(!version_only.cusolver_available);
        #[cfg(rstsr_hip)]
        {
            let e = version_only.entry(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Effective).unwrap();
            assert!(!e.resolvable);
            assert!(e.note.contains(crate::backend::NO_SOLVER_DEVICE), "{}", e.note);
        }
        #[cfg(not(rstsr_hip))]
        assert!(version_only.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Effective));

        // Availability without a version query: HIP supports; the old CUDA predicate does not.
        let available_only = caps_full((9, 0), Some(130_000), Some(130_000), None, true, Some(20008), |_| {});
        assert_eq!(available_only.cusolver_version, None);
        assert!(available_only.cusolver_available);
        #[cfg(rstsr_hip)]
        assert!(available_only.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Effective));
        #[cfg(not(rstsr_hip))]
        {
            let e = available_only.entry(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Effective).unwrap();
            assert!(!e.resolvable);
            assert!(e.note.contains(crate::backend::NO_SOLVER_DEVICE), "{}", e.note);
        }
    }

    /// The driver enable set participates: only the classic entries can serve, and an empty set
    /// refuses with the flag named.
    #[test]
    fn matmul_driver_flags_participate() {
        let report = caps((9, 0), Some(130_000), Some(130_000), None, None, |f| {
            f.matmul_drivers = crate::matmul::MatMulDrivers::CUBLAS;
        });
        let e = report.entry(ComputeOpFamily::Gemm, OutputType::F64, ComputePolicy::Effective).unwrap();
        assert!(e.resolvable);
        assert!(e.note.contains("classic"), "{}", e.note);

        let report = caps((9, 0), Some(130_000), Some(130_000), None, None, |f| {
            f.matmul_drivers = crate::matmul::MatMulDrivers::none();
        });
        let e = report.entry(ComputeOpFamily::Gemm, OutputType::F64, ComputePolicy::Effective).unwrap();
        assert!(!e.resolvable);
        assert!(e.note.contains("matmul_drivers"), "{}", e.note);
    }

    /// `WorkspacePolicy::None` refuses every emulation that needs a workspace; cuSOLVER's gate
    /// reads no workspace policy, so its verdict is unaffected.
    #[test]
    fn workspace_none_refuses_workspace_backed_emulation() {
        let no_ws = caps((9, 0), Some(130_000), Some(130_000), Some(12_200), Some(20008), |f| {
            f.workspace_policy = WorkspacePolicy::None;
        });
        for op in [ComputeOpFamily::Gemm, ComputeOpFamily::Blas3, ComputeOpFamily::Cutensor] {
            assert!(!no_ws.supports(op, OutputType::F64, ComputePolicy::Emulated), "{op:?}");
        }
        // cuSOLVER's LAPACK work buffers are independent of the workspace policy
        let with_ws = capable();
        assert_eq!(
            with_ws.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated),
            no_ws.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated),
        );
    }

    /// `verify_compute` refuses every emulation without a readback; `Performant` is untouched.
    #[test]
    fn verify_compute_refuses_unverifiable_emulation() {
        let verified = caps((9, 0), Some(130_000), Some(130_000), Some(12_200), Some(20008), |f| {
            f.verify_compute = true;
        });
        assert!(!verified.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated));
        assert!(!verified.supports(ComputeOpFamily::Cutensor, OutputType::F64, ComputePolicy::Emulated));
        let plain = capable();
        for op in ComputeOpFamily::ALL {
            assert_eq!(
                plain.supports(op, OutputType::F64, ComputePolicy::Performant),
                verified.supports(op, OutputType::F64, ComputePolicy::Performant),
                "{op:?} Performant must be unaffected by verify_compute"
            );
        }
    }

    /// The compute capability participates where the gates read it: cuTENSOR's `8XINT8` FP64
    /// emulation is vendor-documented Hopper-and-newer.
    #[test]
    fn compute_capability_participates() {
        let pre_hopper = caps((8, 0), Some(130_000), Some(130_000), Some(12_200), Some(20008), |_| {});
        let e = pre_hopper.entry(ComputeOpFamily::Cutensor, OutputType::F64, ComputePolicy::Emulated).unwrap();
        assert!(!e.resolvable);
        #[cfg(all(rstsr_hip, cutensor_bindings))]
        {
            assert!(e.note.contains("emulation controls"), "{}", e.note);
            return;
        }
        #[cfg(all(rstsr_hip, not(cutensor_bindings)))]
        {
            assert!(e.note.contains(crate::backend::TENSOR_BINDINGS_OFF), "{}", e.note);
            return;
        }
        #[cfg(not(rstsr_hip))]
        {
            assert!(e.note.contains("9.0"), "{}", e.note);
            // with the library present, the descriptor of a capable device resolves; without
            // cuTENSOR bindings or the library, the availability reason is reported instead
            #[cfg(cutensor_bindings)]
            if crate::cutensor_wrap::handle::libcutensor_available() {
                let hopper = capable();
                assert!(hopper.supports(ComputeOpFamily::Cutensor, OutputType::F64, ComputePolicy::Emulated));
            }
        }
    }

    /// `Performant` never fits cuTENSOR, on every device.
    #[test]
    fn cutensor_performant_never_fits() {
        let report = capable();
        for output in OutputType::ALL {
            assert!(!report.supports(ComputeOpFamily::Cutensor, output, ComputePolicy::Performant), "{output:?}");
        }
    }

    /// `Display` shows the device, the `sm_XX` capability, the library versions and one aligned
    /// section per family; missing libraries print `unavailable`.
    #[test]
    fn display_is_readable() {
        #[cfg(rstsr_hip)]
        let tensor_version = 2_004_000;
        #[cfg(not(rstsr_hip))]
        let tensor_version = 20008;
        let report = caps((9, 0), Some(130_800), None, None, Some(tensor_version), |_| {});
        let text = report.to_string();
        assert!(text.contains("test gpu"), "{text}");
        #[cfg(rstsr_hip)]
        {
            assert!(text.contains("HIP device capabilities"), "{text}");
            assert!(text.contains("gfx900"), "{text}");
            assert!(text.contains("hipBLAS 13.8.0"), "{text}");
            assert!(text.contains("hipBLASLt unavailable"), "{text}");
            assert!(text.contains("hipSOLVER unavailable"), "{text}");
            assert!(text.contains("hipTensor 2.4.0"), "{text}");
        }
        #[cfg(not(rstsr_hip))]
        {
            assert!(text.contains("sm_9.0"), "{text}");
            assert!(text.contains("cuBLAS 13.8.0"), "{text}");
            assert!(text.contains("cuBLASLt unavailable"), "{text}");
            assert!(text.contains("cuSOLVER unavailable"), "{text}");
            assert!(text.contains("cuTENSOR 2.0.8"), "{text}");
        }
        for family in ComputeOpFamily::ALL {
            assert!(text.contains(&format!("{family}:")), "{text}");
        }
        assert!(text.contains("Effective"), "{text}");
        assert!(text.contains("yes") && text.contains("no"), "{text}");
    }
}
