//! n-dim `det` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::det` (the CPU entry cannot be shared: it is
//! bound on `LapackDriverAPI`): the determinant of every matrix slice of the
//! stack, with the batch shape (a 2-D input yields a 0-d tensor).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. An input that is not square is an `InvalidLayout` error.
//!
//! The whole stack goes through `overwritable_convert` once: an immutable
//! input is factored from a fresh contiguous buffer; a mutable input is
//! destroyed by the per-slice LU factorization. A singular slice follows the
//! tier's failure policy: by default the failed slice is NaN-filled and the
//! first failure is recorded in the stream's poison slot
//! (through the facade, `rt::cuda::linalg::poisoned_f` under the `cuda`
//! feature, `rt::hip::linalg::poisoned_f` under `hip`); the opt-in
//! `linalg_check_info` flag
//! raises instead, naming the slice.
//!
//! The per-slice value stays on the device: `?getrf` then the one-thread
//! `slogdet` kernel (the CPU's `sign * logabsdet.exp()`), written into the
//! batch-shaped output slice by slice. Nothing is read back.
//!
//! See also [`slogdet`](super::slogdet) and [`inv`](super::inv).

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::DetAPI;

/// Device-facing entry of the n-dim `det`; see the module documentation for
/// the shapes and the input policy.
pub fn blas_impl_det_f<T>(a: TensorReference<'_, T, DeviceCuda, IxD>) -> Result<Tensor<T, DeviceCuda, IxD>>
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    rstsr_assert_eq!(
        inner_shape[0],
        inner_shape[1],
        InvalidLayout,
        "det: the matrix must be square, got {}x{}",
        inner_shape[0],
        inner_shape[1]
    )?;

    let mut converted = overwritable_convert_with_order(a, order)?;
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let n = stack.len();
    // the output is batch-shaped from the start, so each slice lands in its
    // batch slot under either device order
    let mut out: Tensor<T, DeviceCuda, IxD> = zeros_f((stack.batch_shape().to_vec(), &device))?;
    let out_stack = StackLayout::new(out.view().layout(), 0, order)?;

    for i in 0..n {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        let value = with_slice_index(i, || ref_impl_det_f(slice.into()))?;
        let mut out_slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?;
        out_slice.assign_f(value.view())?;
    }
    Ok(out)
}

#[duplicate_item(
    ImplType                                Tr                               ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                                 ] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> DetAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
    D: DimAPI,
{
    type Out = Tensor<T, DeviceCuda, IxD>;
    fn det_f(self) -> Result<Self::Out> {
        blas_impl_det_f(self.view().to_dyn().into())
    }
}

#[duplicate_item(
    ImplType   Tr                              ;
   ['a, T, D] [TensorMut<'a, T, DeviceCuda, D>];
   [    T, D] [Tensor<T, DeviceCuda, D>       ];
)]
impl<ImplType> DetAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
    D: DimAPI,
{
    type Out = Tensor<T, DeviceCuda, IxD>;
    fn det_f(self) -> Result<Self::Out> {
        let mut a = self;
        blas_impl_det_f(a.view_mut().into_dim::<IxD>().into())
    }
}
