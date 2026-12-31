//! n-dim `cholesky` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::cholesky` (the CPU entry cannot be shared:
//! it is bound on `LapackDriverAPI`). A slice that is not positive definite is
//! NaN-filled and recorded ([`crate::linalg::poisoned`]); under the
//! `linalg_check_info` flag the call raises the `POTRF` error as the CPU does.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::linalg::util::check_mutable_batch_stack;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::CholeskyAPI;

/* #region full-args */

/// n-dim `cholesky`: factor every matrix slice of the stack (the two matrix
/// axes are the last two shape axes under a row-major device, the first two
/// under a column-major one; the rest is the batch).
///
/// An immutable input is factored into a fresh contiguous buffer. A mutable
/// input is converted per matrix slice in the slice's own preference: a
/// c-/f-prefer slice is factored in place, and a non-contiguous slice is
/// factored in a per-slice work buffer written back.
pub fn blas_impl_cholesky_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<'_, T, DeviceCuda, IxD>>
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
        "cholesky: the matrix must be square, got {}x{}",
        inner_shape[0],
        inner_shape[1]
    )?;

    let mut converted =
        if a.is_ref() { overwritable_convert_with_order(a, order)? } else { TensorMutable::Mut(TensorMut::from(a)) };
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    check_mutable_batch_stack(&converted_stack)?;

    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        // a failed slice is reported by its stack index
        let mut conv = overwritable_convert(slice.into())?;
        let result = with_slice_index(i, || ref_impl_cholesky_f(conv.view_mut().into(), uplo))?;
        result.clone_to_mut();
        conv.clone_to_mut();
    }
    Ok(converted)
}

#[duplicate_item(
    ImplType                          Tr                               ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> CholeskyAPI<DeviceCuda> for (Tr, Option<FlagUpLo>)
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI,
{
    type Out = Tensor<T, DeviceCuda, D>;
    fn cholesky_f(self) -> Result<Self::Out> {
        let (a, uplo) = self;
        Ok(blas_impl_cholesky_f(a.view().to_dyn().into(), uplo)?.into_owned().into_dim::<D>())
    }
}

#[duplicate_item(
    ImplType   Tr                              ;
    ['a, T, D] [TensorMut<'a, T, DeviceCuda, D>];
    [    T, D] [Tensor<T, DeviceCuda, D>       ];
)]
impl<ImplType> CholeskyAPI<DeviceCuda> for (Tr, Option<FlagUpLo>)
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI,
{
    type Out = Tr;
    fn cholesky_f(self) -> Result<Self::Out> {
        let (mut a, uplo) = self;
        let result = blas_impl_cholesky_f(a.view_mut().into_dim::<IxD>().into(), uplo)?;
        result.clone_to_mut();
        Ok(a)
    }
}

/* #endregion */

/* #region sub-args */

#[duplicate_item(
    ImplStruct        args_tuple  internal_tuple  ;
    [(Tr, FlagUpLo)] [(a, uplo)] [(a, Some(uplo))];
)]
impl<Tr> CholeskyAPI<DeviceCuda> for ImplStruct
where
    (Tr, Option<FlagUpLo>): CholeskyAPI<DeviceCuda>,
{
    type Out = <(Tr, Option<FlagUpLo>) as CholeskyAPI<DeviceCuda>>::Out;
    fn cholesky_f(self) -> Result<Self::Out> {
        let args_tuple = self;
        CholeskyAPI::<DeviceCuda>::cholesky_f(internal_tuple)
    }
}

#[duplicate_item(
    ImplType                              Tr;
    ['a, T, D, R: DataAPI<Data = CudaBuffer<T>>] [&'a TensorAny<R, T, DeviceCuda, D>];
    ['a, T, D,                          ] [TensorView<'a, T, DeviceCuda, D>  ];
    [    T, D                           ] [Tensor<T, DeviceCuda, D>          ];
    ['a, T, D                           ] [TensorMut<'a, T, DeviceCuda, D>   ];
)]
impl<ImplType> CholeskyAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI,
    (Tr, Option<FlagUpLo>): CholeskyAPI<DeviceCuda>,
{
    type Out = <(Tr, Option<FlagUpLo>) as CholeskyAPI<DeviceCuda>>::Out;
    fn cholesky_f(self) -> Result<Self::Out> {
        let a = self;
        CholeskyAPI::<DeviceCuda>::cholesky_f((a, None))
    }
}

/* #endregion */
