//! n-dim `cho_factor` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::cho_factor` (the CPU entry cannot be
//! shared: it is bound on `LapackDriverAPI`): the Cholesky factorization of
//! every square matrix slice of the stack (`?POTRF`), in SciPy's `cho_factor`
//! form.
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch.
//!
//! The result is [`ChoFactorResult`]: `c` of shape `(..., N, N)` holds the
//! factor of each slice in its `uplo` triangle. `uplo` is the requested
//! triangle, and by default the device order's own (`Lower` under a row-major
//! device, `Upper` under a column-major one), so `cho_factor(a).c` and
//! `cholesky(a)` carry the same triangle on one device. The result converts
//! to and from the `(c, uplo)` pair:
//! `let (c, uplo): (_, FlagUpLo) = cho_factor(&a).into();`.
//!
//! The other triangle of `c` is zero for an immutable input (the SciPy
//! default), and keeps the input's values when an owned or mutable input was
//! factored in place. The input policy follows `lu_factor`: an immutable `a`
//! is factored into a fresh buffer, and an owned or mutable `a` is factored
//! per slice in its own preference: a c- or f-prefer slice is factored in
//! place and destroyed, and a non-contiguous slice uses a per-slice work
//! buffer written back into `a`.
//!
//! A slice that is not positive definite is NaN-filled and recorded
//! ([`crate::linalg::poisoned`]); under the `linalg_check_info` flag the call
//! raises the `POTRF` error (`info = i`) as the CPU does. Zero-size slices are
//! synthesized without a driver call (the factor is empty, the flag is
//! returned). An input with fewer than two axes, or a non-square slice, is an
//! `InvalidLayout` error.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::linalg::util::check_mutable_batch_stack;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{ChoFactorAPI, ChoFactorResult};

/// Device-facing entry of the n-dim `cho_factor`; see the module
/// documentation for the shapes and the input policy.
#[allow(clippy::type_complexity)]
pub fn blas_impl_cho_factor_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    uplo: Option<FlagUpLo>,
) -> Result<(TensorMutable<'_, T, DeviceCuda, IxD>, FlagUpLo)>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let device = a.device().clone();
    let order = device.default_order();
    let uplo = uplo.unwrap_or(match order {
        RowMajor => Lower,
        ColMajor => Upper,
    });
    // the other triangle is cleaned exactly for an immutable input; the
    // mut-ness is read before the conversion consumes the reference
    let clean = a.is_ref();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    rstsr_assert_eq!(
        inner_shape[0],
        inner_shape[1],
        InvalidLayout,
        "cho_factor: the matrix must be square, got {}x{}",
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
        let result = with_slice_index(i, || ref_impl_cho_factor_f(conv.view_mut().into(), uplo, clean))?;
        result.clone_to_mut();
        conv.clone_to_mut();
    }
    Ok((converted, uplo))
}

/* #region full-args, read-only input */

#[duplicate_item(
    ImplType                          Tr                               ;
    [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
    [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> ChoFactorAPI<DeviceCuda> for (Tr, Option<FlagUpLo>)
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI,
{
    type Out = ChoFactorResult<Tensor<T, DeviceCuda, D>>;
    fn cho_factor_f(self) -> Result<Self::Out> {
        let (a, uplo) = self;
        let view = a.view().into_dyn();
        let (c, uplo) = blas_impl_cho_factor_f(view.into(), uplo)?;
        Ok(ChoFactorResult { c: c.into_owned().into_dim::<D>(), uplo })
    }
}

/* #endregion */

/* #region full-args, consumed input */

#[duplicate_item(
    ImplType   Tr                              ;
    ['a, T, D] [TensorMut<'a, T, DeviceCuda, D>];
    [    T, D] [Tensor<T, DeviceCuda, D>       ];
)]
impl<ImplType> ChoFactorAPI<DeviceCuda> for (Tr, Option<FlagUpLo>)
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI,
{
    type Out = ChoFactorResult<Tr>;
    fn cho_factor_f(self) -> Result<Self::Out> {
        let (mut a, uplo) = self;
        let view = a.view_mut().into_dim::<IxD>();
        let (result, uplo) = blas_impl_cho_factor_f(view.into(), uplo)?;
        result.clone_to_mut();
        Ok(ChoFactorResult { c: a, uplo })
    }
}

/* #endregion */

/* #region sub-args */

#[duplicate_item(
    ImplStruct        args_tuple  internal_tuple  ;
    [(Tr, FlagUpLo)] [(a, uplo)] [(a, Some(uplo))];
)]
impl<Tr> ChoFactorAPI<DeviceCuda> for ImplStruct
where
    (Tr, Option<FlagUpLo>): ChoFactorAPI<DeviceCuda>,
{
    type Out = <(Tr, Option<FlagUpLo>) as ChoFactorAPI<DeviceCuda>>::Out;
    fn cho_factor_f(self) -> Result<Self::Out> {
        let args_tuple = self;
        ChoFactorAPI::<DeviceCuda>::cho_factor_f(internal_tuple)
    }
}

#[duplicate_item(
    ImplType                              Tr;
    ['a, T, D, R: DataAPI<Data = CudaBuffer<T>>] [&'a TensorAny<R, T, DeviceCuda, D>];
    ['a, T, D,                          ] [TensorView<'a, T, DeviceCuda, D>  ];
    [    T, D                           ] [Tensor<T, DeviceCuda, D>          ];
    ['a, T, D                           ] [TensorMut<'a, T, DeviceCuda, D>   ];
)]
impl<ImplType> ChoFactorAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI,
    (Tr, Option<FlagUpLo>): ChoFactorAPI<DeviceCuda>,
{
    type Out = <(Tr, Option<FlagUpLo>) as ChoFactorAPI<DeviceCuda>>::Out;
    fn cho_factor_f(self) -> Result<Self::Out> {
        let a = self;
        ChoFactorAPI::<DeviceCuda>::cho_factor_f((a, None))
    }
}

/* #endregion */
