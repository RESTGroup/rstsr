//! n-dim `inv` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::inv` (the CPU entry cannot be shared: it is
//! bound on `LapackDriverAPI`): the inverse of every matrix slice of the stack
//! (`?getrf` then `?getri`), with the batch shape.
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. An input that is not square is an `InvalidLayout` error.
//!
//! An immutable input is inverted into a fresh contiguous buffer. A mutable
//! input is converted per matrix slice in the slice's own preference: a
//! c-/f-prefer slice is inverted in place, and a non-contiguous slice is
//! inverted in a per-slice work buffer written back.
//!
//! See also [`det`](super::det) and [`slogdet`](super::slogdet).

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::linalg::util::check_mutable_batch_stack;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::InvAPI;

/// Device-facing entry of the n-dim `inv`; see the module documentation for
/// the shapes and the input policy.
pub fn blas_impl_inv_f<T>(a: TensorReference<'_, T, DeviceCuda, IxD>) -> Result<TensorMutable<'_, T, DeviceCuda, IxD>>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    rstsr_assert_eq!(
        inner_shape[0],
        inner_shape[1],
        InvalidLayout,
        "inv: the matrix must be square, got {}x{}",
        inner_shape[0],
        inner_shape[1]
    )?;

    let mut converted =
        if a.is_ref() { overwritable_convert_with_order(a, order)? } else { TensorMutable::Mut(TensorMut::from(a)) };
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    check_mutable_batch_stack(&converted_stack)?;

    let mut task = || -> Result<()> {
        for i in 0..stack.len() {
            let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
            let mut conv = overwritable_convert(slice.into())?;
            let result = with_slice_index(i, || ref_impl_inv_f(conv.view_mut().into()))?;
            result.clone_to_mut();
            conv.clone_to_mut();
        }
        Ok(())
    };
    task()?;
    Ok(converted)
}

#[duplicate_item(
    ImplType                                Tr                               ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                                 ] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> InvAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI,
{
    type Out = Tensor<T, DeviceCuda, D>;
    fn inv_f(self) -> Result<Self::Out> {
        Ok(blas_impl_inv_f(self.view().to_dyn().into())?.into_owned().into_dim::<D>())
    }
}

#[duplicate_item(
    ImplType   Tr                              ;
   ['a, T, D] [TensorMut<'a, T, DeviceCuda, D>];
   [    T, D] [Tensor<T, DeviceCuda, D>       ];
)]
impl<ImplType> InvAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI,
{
    type Out = Tr;
    fn inv_f(self) -> Result<Self::Out> {
        let mut a = self;
        let result = blas_impl_inv_f(a.view_mut().into_dim::<IxD>().into())?;
        result.clone_to_mut();
        Ok(a)
    }
}
