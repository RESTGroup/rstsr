//! n-dim `svdvals` on the CUDA device: the singular values of every matrix
//! slice of the stack (`?GESVD` without `U`/`Vᵀ`).
//!
//! A line-for-line twin of `rstsr_linalg_traits::blas_impl::svdvals` (the CPU
//! entry cannot be shared: it is bound on `LapackDriverAPI`); the bodies differ
//! only per the device substitution table (`DeviceBLAS` -> `DeviceCuda`,
//! `LapackDriverAPI` -> the GESVD driver seam, the CPU buffer -> `CudaBuffer`).

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::linalg::lapack_svd::gesvd::CusolverGesvdDriverAPI;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{SVDArgs, SVDArgs_, SVDvalsAPI};

/// Device-facing entry of the n-dim `svdvals`; see the CPU twin for the shapes
/// and the input policy.
pub fn blas_impl_svdvals_f<T>(a: TensorReference<'_, T, DeviceCuda, IxD>) -> Result<Tensor<T::Real, DeviceCuda, IxD>>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    let m = inner_shape[0];
    let n = inner_shape[1];

    let mut converted = overwritable_convert_with_order(a, order)?;
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let mut out: Tensor<T::Real, DeviceCuda, IxD> =
        zeros_f((stack_shape(stack.batch_shape(), &[Ord::min(m, n)], order), &device))?;
    let out_stack = StackLayout::new(out.layout(), 1, order)?;

    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        let svd_args = SVDArgs::default().a(TensorReference::from(slice)).full_matrices(None).build()?;
        let (_, s, _) = with_slice_index(i, || ref_impl_svd_simple_f(svd_args))?;
        let mut out_slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?.into_dim::<Ix1>();
        out_slice.assign_f(s)?;
    }
    Ok(out)
}

/* #region full-args */

impl<T, D, R> SVDvalsAPI<DeviceCuda> for &TensorAny<R, T, DeviceCuda, D>
where
    R: DataAPI<Data = CudaBuffer<T>>,
    T: CudaBlasFloat<Real: CudaDType>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = Tensor<T::Real, DeviceCuda, D::SmallerOne>;
    fn svdvals_f(self) -> Result<Self::Out> {
        blas_impl_svdvals_f(self.view().to_dyn().into()).map(|t| t.into_dim::<D::SmallerOne>())
    }
}

#[duplicate_item(
    Tr; [Tensor<T, DeviceCuda, D>]; [TensorView<'_, T, DeviceCuda, D>];
)]
impl<T, D> SVDvalsAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = Tensor<T::Real, DeviceCuda, D::SmallerOne>;
    fn svdvals_f(self) -> Result<Self::Out> {
        let a = self;
        SVDvalsAPI::<DeviceCuda>::svdvals_f(&a)
    }
}

/* #endregion */

/* #region SVDArgs implementation */

impl<'a, T> SVDvalsAPI<DeviceCuda> for SVDArgs<'a, DeviceCuda, T>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = Tensor<T::Real, DeviceCuda, Ix1>;
    fn svdvals_f(self) -> Result<Self::Out> {
        SVDvalsAPI::<DeviceCuda>::svdvals_f(self.build()?)
    }
}

impl<'a, T> SVDvalsAPI<DeviceCuda> for SVDArgs_<'a, DeviceCuda, T>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = Tensor<T::Real, DeviceCuda, Ix1>;
    fn svdvals_f(self) -> Result<Self::Out> {
        let args = self;
        rstsr_assert!(
            args.full_matrices.is_none(),
            InvalidValue,
            "`svdvals` must not compute UV. Refer to `svd` if UV is required."
        )?;
        let (_, s, _) = ref_impl_svd_simple_f(args)?;
        let s = s.into_dim::<IxD>().into_dim::<Ix1>();
        Ok(s)
    }
}

/* #endregion */
