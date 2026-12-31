//! n-dim `lu_factor` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::lu_factor` (the CPU entry cannot be shared:
//! it is bound on `LapackDriverAPI`): the packed LU factorization of
//! every matrix slice of the stack (`?GETRF`), in SciPy's `lu_factor` form.
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch.
//!
//! The result is [`LuFactorResult`]: `lu` of shape `(..., M, N)` holds `U`
//! in its upper triangle (diagonal included) and the multipliers of the unit
//! lower trapezoidal `L` below it; `piv` of shape `(..., min(M, N))` lists,
//! 0-based, the row that was interchanged with row `i` at step `i`. Together
//! they are the packed factor form that [`lu_solve`](super::lu_solve) takes.
//!
//! The input is consumed as scratch: an immutable `a` is factored into a
//! fresh buffer; an owned or mutable `a` is factored per slice in the slice's
//! own preference: a c-/f-prefer slice is factored in place and destroyed,
//! and a non-contiguous slice uses a per-slice work buffer written back.
//!
//! A singular slice is not an error: its factors are returned, with the
//! exactly-zero pivot on the diagonal of `lu`. Zero-size slices are
//! synthesized without a driver call (`lu` all zeros, empty `piv`). An input
//! with fewer than two axes is an `InvalidLayout` error.
//!
//! See also [`lu`](super::lu) and
//! [`lu_solve`](super::lu_solve).

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::linalg::util::check_mutable_batch_stack;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{LuFactorAPI, LuFactorResult};

/// Device-facing entry of the n-dim `lu_factor`; see the module
/// documentation for the shapes and the input policy.
#[allow(clippy::type_complexity)]
pub fn blas_impl_lu_factor_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
) -> Result<(TensorMutable<'_, T, DeviceCuda, IxD>, Tensor<usize, DeviceCuda, IxD>)>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    let k = inner_shape[0].min(inner_shape[1]);
    let batch_shape = stack.batch_shape().to_vec();

    let mut piv: Tensor<usize, DeviceCuda, IxD> = zeros_f((stack_shape(&batch_shape, &[k], order), &device))?;
    let piv_stack = StackLayout::new(piv.layout(), 1, order)?;

    let mut converted =
        if a.is_ref() { overwritable_convert_with_order(a, order)? } else { TensorMutable::Mut(TensorMut::from(a)) };
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    check_mutable_batch_stack(&converted_stack)?;

    let mut task = || -> Result<()> {
        for i in 0..stack.len() {
            let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
            let mut conv = overwritable_convert(slice.into())?;
            let (result, ipiv) = with_slice_index(i, || ref_impl_lu_factor_f(conv.view_mut().into()))?;
            result.clone_to_mut();
            conv.clone_to_mut();
            let mut piv_slice = stack_slice_at_mut(piv.view_mut(), &piv_stack, i)?.into_dim::<Ix1>();
            // the pivots stay on the device: one strided copy into the output
            piv_slice.assign_f(ipiv.view())?;
        }
        Ok(())
    };
    task()?;
    Ok((converted, piv))
}

#[duplicate_item(
    ImplType                                 Tr                              ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                                  ] [TensorView<'_, T, DeviceCuda, D>];
)]
impl<ImplType> LuFactorAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = LuFactorResult<Tensor<T, DeviceCuda, D>, Tensor<usize, DeviceCuda, D::SmallerOne>>;
    fn lu_factor_f(self) -> Result<Self::Out> {
        let view = self.view();
        let (lu, piv) = blas_impl_lu_factor_f(view.to_dyn().into())?;
        Ok(LuFactorResult { lu: lu.into_owned().into_dim::<D>(), piv: piv.into_dim::<D::SmallerOne>() })
    }
}

#[duplicate_item(
    ImplType   Tr                             ;
   ['a, T, D] [TensorMut<'a, T, DeviceCuda, D>];
   [    T, D] [Tensor<T, DeviceCuda, D>       ];
)]
impl<ImplType> LuFactorAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat + CusolverScalar,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = LuFactorResult<Tr, Tensor<usize, DeviceCuda, D::SmallerOne>>;
    fn lu_factor_f(self) -> Result<Self::Out> {
        let mut a = self;
        let (result, piv) = blas_impl_lu_factor_f(a.view_mut().into_dim::<IxD>().into())?;
        result.clone_to_mut();
        Ok(LuFactorResult { lu: a, piv: piv.into_dim::<D::SmallerOne>() })
    }
}
