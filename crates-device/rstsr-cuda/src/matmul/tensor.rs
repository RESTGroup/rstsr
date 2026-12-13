//! Tensor-level matmul entries that override the compute policy per call.

use crate::compute_mode::ComputeMode;
use crate::dtype::CudaDType;
use crate::prelude_dev::*;

/// [`matmul`] and its GEMM forms with a runtime compute mode (or ordered list of modes) given per
/// call.
///
/// The per-call mode or mode list **replaces** the device's `compute_fallback` rules for that
/// call's output type and obeys the same exhaustion rule (an error if none fits; `Effective` is
/// never implicitly appended). Other runtime flags (`matmul_drivers`, `matmul_use_syrk`,
/// `trace_matmul`) still come from the device flags.
///
/// Every entry accepts either a [`ComputeMode`] or a bare [`ComputePolicy`] (via
/// `Into<ComputeMode>`). `matmul_with_policy` and `matmul_with_policies` return a pending builder
/// ([`MatMulWithPolicy`]) completed by `out::<TC>()` or `out_f::<TC>()`, so mixed-storage outputs
/// such as `f16 @ f16 -> f32` can name the output type. The entries writing into a caller-provided
/// tensor have fallible `_f` twins; the infallible forms call `.rstsr_unwrap()`.
pub trait TensorCudaMatMulAPI<R, T, D>
where
    T: CudaDType + num::Zero,
    D: DimAPI,
    R: DataAPI<Data = CudaBuffer<T>>,
{
    /// [`matmul`] under a single per-call `mode`, allocating a fresh output once completed with
    /// [`MatMulWithPolicy::out`] or [`MatMulWithPolicy::out_f`].
    fn matmul_with_policy<'a, TB, DB>(
        &'a self,
        rhs: &'a impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        mode: impl Into<ComputeMode>,
    ) -> MatMulWithPolicy<'a, T, D, TB, DB>
    where
        TB: CudaDType + num::Zero,
        DB: DimAPI;

    /// [`matmul`] under an ordered per-call list of `modes` (replacing the device rules for the
    /// output type), completed with [`MatMulWithPolicy::out`] or [`MatMulWithPolicy::out_f`].
    fn matmul_with_policies<'a, TB, DB>(
        &'a self,
        rhs: &'a impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) -> MatMulWithPolicy<'a, T, D, TB, DB>
    where
        TB: CudaDType + num::Zero,
        DB: DimAPI;

    /// [`matmul_with_output`] under a single per-call `mode`.
    fn matmul_with_output_policy<TB, TC, DB, DC>(
        &self,
        rhs: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
        mode: impl Into<ComputeMode>,
    ) where
        TB: CudaDType + num::Zero,
        TC: CudaDType + num::Zero + num::One,
        DB: DimAPI,
        DC: DimAPI;

    /// Fallible form of [`Self::matmul_with_output_policy`].
    fn matmul_with_output_policy_f<TB, TC, DB, DC>(
        &self,
        rhs: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
        mode: impl Into<ComputeMode>,
    ) -> Result<()>
    where
        TB: CudaDType + num::Zero,
        TC: CudaDType + num::Zero + num::One,
        DB: DimAPI,
        DC: DimAPI;

    /// [`matmul_with_output`] under an ordered per-call list of `modes`.
    fn matmul_with_output_policies<TB, TC, DB, DC>(
        &self,
        rhs: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) where
        TB: CudaDType + num::Zero,
        TC: CudaDType + num::Zero + num::One,
        DB: DimAPI,
        DC: DimAPI;

    /// Fallible form of [`Self::matmul_with_output_policies`].
    fn matmul_with_output_policies_f<TB, TC, DB, DC>(
        &self,
        rhs: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) -> Result<()>
    where
        TB: CudaDType + num::Zero,
        TC: CudaDType + num::Zero + num::One,
        DB: DimAPI,
        DC: DimAPI;

    /// [`matmul_from`] under a single per-call `mode`: `self = alpha * (a @ b) + beta * self`.
    fn matmul_from_policy<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        alpha: T,
        beta: T,
        mode: impl Into<ComputeMode>,
    ) where
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        DA: DimAPI,
        DB: DimAPI,
        R: DataMutAPI<Data = CudaBuffer<T>>;

    /// Fallible form of [`Self::matmul_from_policy`].
    fn matmul_from_policy_f<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        alpha: T,
        beta: T,
        mode: impl Into<ComputeMode>,
    ) -> Result<()>
    where
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        DA: DimAPI,
        DB: DimAPI,
        R: DataMutAPI<Data = CudaBuffer<T>>;

    /// [`matmul_from`] under an ordered per-call list of `modes`.
    fn matmul_from_policies<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        alpha: T,
        beta: T,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) where
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        DA: DimAPI,
        DB: DimAPI,
        R: DataMutAPI<Data = CudaBuffer<T>>;

    /// Fallible form of [`Self::matmul_from_policies`].
    fn matmul_from_policies_f<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        alpha: T,
        beta: T,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) -> Result<()>
    where
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        DA: DimAPI,
        DB: DimAPI,
        R: DataMutAPI<Data = CudaBuffer<T>>;
}

impl<R, T, D> TensorCudaMatMulAPI<R, T, D> for TensorAny<R, T, DeviceCuda, D>
where
    T: CudaDType + num::Zero,
    D: DimAPI,
    R: DataAPI<Data = CudaBuffer<T>>,
{
    fn matmul_with_policy<'a, TB, DB>(
        &'a self,
        rhs: &'a impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        mode: impl Into<ComputeMode>,
    ) -> MatMulWithPolicy<'a, T, D, TB, DB>
    where
        TB: CudaDType + num::Zero,
        DB: DimAPI,
    {
        MatMulWithPolicy { a: self.view(), b: rhs.view(), modes: vec![mode.into()] }
    }

    fn matmul_with_policies<'a, TB, DB>(
        &'a self,
        rhs: &'a impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) -> MatMulWithPolicy<'a, T, D, TB, DB>
    where
        TB: CudaDType + num::Zero,
        DB: DimAPI,
    {
        MatMulWithPolicy { a: self.view(), b: rhs.view(), modes: modes.into_iter().map(Into::into).collect() }
    }

    fn matmul_with_output_policy<TB, TC, DB, DC>(
        &self,
        rhs: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
        mode: impl Into<ComputeMode>,
    ) where
        TB: CudaDType + num::Zero,
        TC: CudaDType + num::Zero + num::One,
        DB: DimAPI,
        DC: DimAPI,
    {
        self.matmul_with_output_policy_f(rhs, c, mode).rstsr_unwrap()
    }

    fn matmul_with_output_policy_f<TB, TC, DB, DC>(
        &self,
        rhs: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
        mode: impl Into<ComputeMode>,
    ) -> Result<()>
    where
        TB: CudaDType + num::Zero,
        TC: CudaDType + num::Zero + num::One,
        DB: DimAPI,
        DC: DimAPI,
    {
        let mode = [mode.into()];
        with_policies(c, self.view(), rhs, TC::one(), TC::zero(), &mode)
    }

    fn matmul_with_output_policies<TB, TC, DB, DC>(
        &self,
        rhs: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) where
        TB: CudaDType + num::Zero,
        TC: CudaDType + num::Zero + num::One,
        DB: DimAPI,
        DC: DimAPI,
    {
        self.matmul_with_output_policies_f(rhs, c, modes).rstsr_unwrap()
    }

    fn matmul_with_output_policies_f<TB, TC, DB, DC>(
        &self,
        rhs: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) -> Result<()>
    where
        TB: CudaDType + num::Zero,
        TC: CudaDType + num::Zero + num::One,
        DB: DimAPI,
        DC: DimAPI,
    {
        let modes: Vec<ComputeMode> = modes.into_iter().map(Into::into).collect();
        with_policies(c, self.view(), rhs, TC::one(), TC::zero(), &modes)
    }

    fn matmul_from_policy<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        alpha: T,
        beta: T,
        mode: impl Into<ComputeMode>,
    ) where
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        DA: DimAPI,
        DB: DimAPI,
        R: DataMutAPI<Data = CudaBuffer<T>>,
    {
        self.matmul_from_policy_f(a, b, alpha, beta, mode).rstsr_unwrap()
    }

    fn matmul_from_policy_f<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        alpha: T,
        beta: T,
        mode: impl Into<ComputeMode>,
    ) -> Result<()>
    where
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        DA: DimAPI,
        DB: DimAPI,
        R: DataMutAPI<Data = CudaBuffer<T>>,
    {
        let mode = [mode.into()];
        with_policies(self.view_mut(), a, b, alpha, beta, &mode)
    }

    fn matmul_from_policies<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        alpha: T,
        beta: T,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) where
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        DA: DimAPI,
        DB: DimAPI,
        R: DataMutAPI<Data = CudaBuffer<T>>,
    {
        self.matmul_from_policies_f(a, b, alpha, beta, modes).rstsr_unwrap()
    }

    fn matmul_from_policies_f<TA, TB, DA, DB>(
        &mut self,
        a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
        b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
        alpha: T,
        beta: T,
        modes: impl IntoIterator<Item = impl Into<ComputeMode>>,
    ) -> Result<()>
    where
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        DA: DimAPI,
        DB: DimAPI,
        R: DataMutAPI<Data = CudaBuffer<T>>,
    {
        let modes: Vec<ComputeMode> = modes.into_iter().map(Into::into).collect();
        with_policies(self.view_mut(), a, b, alpha, beta, &modes)
    }
}

/// Pending matmul waiting for its output storage type: constructed by
/// [`TensorCudaMatMulAPI::matmul_with_policy`] or [`TensorCudaMatMulAPI::matmul_with_policies`],
/// completed by [`Self::out`] or [`Self::out_f`].
pub struct MatMulWithPolicy<'a, TA: 'a, DA, TB: 'a, DB>
where
    DA: DimAPI,
    DB: DimAPI,
{
    a: TensorView<'a, TA, DeviceCuda, DA>,
    b: TensorView<'a, TB, DeviceCuda, DB>,
    modes: Vec<ComputeMode>,
}

impl<TA, DA, TB, DB> MatMulWithPolicy<'_, TA, DA, TB, DB>
where
    DA: DimAPI,
    DB: DimAPI,
{
    /// Run the product into a fresh `TC` output (`IxD` tensor), e.g. `out::<f32>()`.
    pub fn out<TC>(self) -> Tensor<TC, DeviceCuda, IxD>
    where
        TC: CudaDType + num::Zero + num::One,
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        self.out_f().rstsr_unwrap()
    }

    /// Fallible form of [`Self::out`].
    pub fn out_f<TC>(self) -> Result<Tensor<TC, DeviceCuda, IxD>>
    where
        TC: CudaDType + num::Zero + num::One,
        TA: CudaDType + num::Zero,
        TB: CudaDType + num::Zero,
        LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = IxD>,
    {
        matmul_fresh_with_policies_f(self.a, self.b, TC::one(), &self.modes)
    }
}

/// Fresh-output matmul under an explicit per-call mode list.
pub(crate) fn matmul_fresh_with_policies_f<TA, TB, TC, DA, DB, DC>(
    a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
    alpha: TC,
    modes: &[ComputeMode],
) -> Result<Tensor<TC, DeviceCuda, DC>>
where
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    TA: CudaDType + num::Zero,
    TB: CudaDType + num::Zero,
    TC: CudaDType + num::Zero,
    LayoutMatMulConfig<DA, DB>: LayoutMatMulAPI<DA, DB, DC = DC>,
{
    let (a, b) = (a.view(), b.view());
    rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
    let cfg = LayoutMatMulConfig::<DA, DB>::layout_matmul(a.layout(), b.layout(), a.device().default_order())?;
    let lc = cfg.lc;
    let device = a.device().clone();
    let mut storage_c = device.uninit_impl(lc.bounds_index()?.1)?;
    crate::matmul::inner::matmul_inner(
        &device,
        storage_c.raw_mut(),
        &lc,
        a.raw(),
        a.layout(),
        b.raw(),
        b.layout(),
        alpha,
        <TC as num::Zero>::zero(),
        Some(modes),
    )?;
    // SAFETY: `matmul_inner` initialized every element of `lc` (`beta == 0`).
    let storage_c = unsafe { DeviceCuda::assume_init_impl(storage_c)? };
    Tensor::new_f(storage_c, lc)
}

/// Output-provided GEMM under an explicit per-call mode list.
pub(crate) fn with_policies<TA, TB, TC, DA, DB, DC>(
    mut c: impl TensorViewMutAPI<Type = TC, Backend = DeviceCuda, Dim = DC>,
    a: impl TensorViewAPI<Type = TA, Backend = DeviceCuda, Dim = DA>,
    b: impl TensorViewAPI<Type = TB, Backend = DeviceCuda, Dim = DB>,
    alpha: TC,
    beta: TC,
    modes: &[ComputeMode],
) -> Result<()>
where
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    TA: CudaDType + num::Zero,
    TB: CudaDType + num::Zero,
    TC: CudaDType + num::Zero,
{
    let (a, b, mut c) = (a.view(), b.view(), c.view_mut());
    rstsr_assert!(c.device().same_device(a.device()), DeviceMismatch)?;
    rstsr_assert!(c.device().same_device(b.device()), DeviceMismatch)?;
    rstsr_assert!(!c.layout().is_broadcasted(), InvalidLayout, "cannot matmul into broadcasted tensor")?;
    let device = c.device().clone();
    let lc = c.layout().clone();
    crate::matmul::inner::matmul_inner(
        &device,
        c.raw_mut(),
        &lc,
        a.raw(),
        a.layout(),
        b.raw(),
        b.layout(),
        alpha,
        beta,
        Some(modes),
    )
}
