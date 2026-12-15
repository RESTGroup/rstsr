//! n-dim standard `eigvals` on CUDA; generalized forms return `UnImplemented`.

use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::eig::xgeev::CudaGeevFloat;
use crate::dtype::CudaDType;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::ref_impl_eig_simple_f;
use crate::prelude_dev::*;
use num::Complex;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{EigvalsAPI, Homogeneous};

/// Standard-form eigenvalues of every square stack slice, in library order.
pub fn blas_impl_eigvals_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    b: Option<TensorReference<'_, T, DeviceCuda, IxD>>,
    homogeneous: bool,
) -> Result<Tensor<Complex<T::Real>, DeviceCuda, IxD>>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    if b.is_some() {
        return rstsr_raise!(UnImplemented, "eigvals: generalized eigenvalue problems are not implemented on CUDA");
    }
    let device = a.device().clone();
    let order = device.default_order();
    let mut converted = overwritable_convert_with_order(a, order)?;
    let stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let inner = stack.inner_shape();
    rstsr_assert_eq!(
        inner[0],
        inner[1],
        InvalidLayout,
        "eigvals: matrix a must be square, got {}x{}",
        inner[0],
        inner[1]
    )?;
    let n = inner[0];
    let w_inner = if homogeneous { vec![2, n] } else { vec![n] };
    let mut w: Tensor<Complex<T::Real>, DeviceCuda, IxD> =
        zeros_f((stack_shape(stack.batch_shape(), &w_inner, order), &device))?;
    if n == 0 || stack.is_empty() {
        return Ok(w);
    }
    let w_stack = StackLayout::new(w.layout(), if homogeneous { 2 } else { 1 }, order)?;
    for i in 0..stack.len() {
        let a_slice = stack_slice_at_mut(converted.view_mut(), &stack, i)?.into_dim::<Ix2>();
        let (w_i, _, _) = with_slice_index(i, || ref_impl_eig_simple_f(a_slice.into(), false, false))?;
        let dst = stack_slice_at_mut(w.view_mut(), &w_stack, i)?;
        if homogeneous {
            let beta: Tensor<Complex<T::Real>, DeviceCuda, Ix1> = ones_f(([n], &device))?.into_dim::<Ix1>();
            let mut dst = dst.into_dim::<Ix2>();
            dst.i_mut((0, ..)).assign_f(w_i)?;
            dst.i_mut((1, ..)).assign_f(beta)?;
        } else {
            dst.into_dim::<Ix1>().assign_f(w_i)?;
        }
    }
    Ok(w)
}

/* #region full-args */

#[duplicate_item(
    ImplType  ToRef  Tr  ;
    [T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [a.view().to_dyn().into()]                          [&TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [a.to_dyn().into()]                                 [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [a.to_dyn().into()]                                 [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [a.view_mut().into_dim::<IxD>().into()]             [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigvalsAPI<DeviceCuda> for Tr
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = Tensor<Complex<T::Real>, DeviceCuda, D::SmallerOne>;
    #[allow(unused_mut)]
    fn eigvals_f(self) -> Result<Self::Out> {
        let mut a = self;
        Ok(blas_impl_eigvals_f(ToRef, None, false)?.into_dim::<D::SmallerOne>())
    }
}

#[duplicate_item(
    ImplType  ToRef  Tr  ;
    [T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [a.view().to_dyn().into()]                          [&TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [a.to_dyn().into()]                                 [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [a.to_dyn().into()]                                 [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [a.view_mut().into_dim::<IxD>().into()]             [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigvalsAPI<DeviceCuda> for (Tr, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = Tensor<Complex<T::Real>, DeviceCuda, D>;
    #[allow(unused_mut)]
    fn eigvals_f(self) -> Result<Self::Out> {
        let (mut a, _) = self;
        Ok(blas_impl_eigvals_f(ToRef, None, true)?.into_dim::<D>())
    }
}

/* #endregion */

/* #region full-args (generalized) */
#[duplicate_item(
    ImplType  ToRefA  ToRefB  TrA  TrB  ;
    [T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB, Rb: DataAPI<Data = CudaBuffer<T>>]  [a.view().to_dyn().into()]                          [b.view().to_dyn().into()]                          [&TensorAny<Ra, T, DeviceCuda, DA>]              [&TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [a.view().to_dyn().into()]                          [b.to_dyn().into()]                                 [&TensorAny<Ra, T, DeviceCuda, DA>]              [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                                  [a.view().to_dyn().into()]                          [b.to_dyn().into()]                                 [&TensorAny<Ra, T, DeviceCuda, DA>]              [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [a.view().to_dyn().into()]                          [b.view_mut().into_dim::<IxD>().into()]             [&TensorAny<Ra, T, DeviceCuda, DA>]              [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [a.to_dyn().into()]                                 [b.view().to_dyn().into()]                          [TensorView<'a, T, DeviceCuda, DA>]                 [&TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [a.to_dyn().into()]                                 [b.to_dyn().into()]                                 [TensorView<'a, T, DeviceCuda, DA>]                 [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [a.to_dyn().into()]                                 [b.to_dyn().into()]                                 [TensorView<'a, T, DeviceCuda, DA>]                 [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [a.to_dyn().into()]                                 [b.view_mut().into_dim::<IxD>().into()]             [TensorView<'a, T, DeviceCuda, DA>]                 [TensorMut<'b, T, DeviceCuda, DB>];
    [T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                                  [a.to_dyn().into()]                                 [b.view().to_dyn().into()]                          [Tensor<T, DeviceCuda, DA>]                         [&TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [a.to_dyn().into()]                                 [b.to_dyn().into()]                                 [Tensor<T, DeviceCuda, DA>]                         [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, DB]                                                                  [a.to_dyn().into()]                                 [b.to_dyn().into()]                                 [Tensor<T, DeviceCuda, DA>]                         [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [a.to_dyn().into()]                                 [b.view_mut().into_dim::<IxD>().into()]             [Tensor<T, DeviceCuda, DA>]                         [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [a.view_mut().into_dim::<IxD>().into()]             [b.view().to_dyn().into()]                          [TensorMut<'a, T, DeviceCuda, DA>]                  [&TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [a.view_mut().into_dim::<IxD>().into()]             [b.to_dyn().into()]                                 [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [a.view_mut().into_dim::<IxD>().into()]             [b.to_dyn().into()]                                 [TensorMut<'a, T, DeviceCuda, DA>]                  [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [a.view_mut().into_dim::<IxD>().into()]             [b.view_mut().into_dim::<IxD>().into()]             [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorMut<'b, T, DeviceCuda, DB>];
)]
impl<ImplType> EigvalsAPI<DeviceCuda> for (TrA, TrB)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI + DimSmallerOneAPI,
    DA::SmallerOne: DimAPI,
    DB: DimAPI,
{
    type Out = Tensor<Complex<T::Real>, DeviceCuda, DA::SmallerOne>;
    #[allow(unused_mut)]
    fn eigvals_f(self) -> Result<Self::Out> {
        let (mut a, mut b) = self;
        Ok(blas_impl_eigvals_f(ToRefA, Some(ToRefB), false)?.into_dim::<DA::SmallerOne>())
    }
}

#[duplicate_item(
    ImplType  ToRefA  ToRefB  TrA  TrB  ;
    [T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB, Rb: DataAPI<Data = CudaBuffer<T>>]  [a.view().to_dyn().into()]                          [b.view().to_dyn().into()]                          [&TensorAny<Ra, T, DeviceCuda, DA>]              [&TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [a.view().to_dyn().into()]                          [b.to_dyn().into()]                                 [&TensorAny<Ra, T, DeviceCuda, DA>]              [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                                  [a.view().to_dyn().into()]                          [b.to_dyn().into()]                                 [&TensorAny<Ra, T, DeviceCuda, DA>]              [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [a.view().to_dyn().into()]                          [b.view_mut().into_dim::<IxD>().into()]             [&TensorAny<Ra, T, DeviceCuda, DA>]              [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [a.to_dyn().into()]                                 [b.view().to_dyn().into()]                          [TensorView<'a, T, DeviceCuda, DA>]                 [&TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [a.to_dyn().into()]                                 [b.to_dyn().into()]                                 [TensorView<'a, T, DeviceCuda, DA>]                 [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [a.to_dyn().into()]                                 [b.to_dyn().into()]                                 [TensorView<'a, T, DeviceCuda, DA>]                 [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [a.to_dyn().into()]                                 [b.view_mut().into_dim::<IxD>().into()]             [TensorView<'a, T, DeviceCuda, DA>]                 [TensorMut<'b, T, DeviceCuda, DB>];
    [T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                                  [a.to_dyn().into()]                                 [b.view().to_dyn().into()]                          [Tensor<T, DeviceCuda, DA>]                         [&TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [a.to_dyn().into()]                                 [b.to_dyn().into()]                                 [Tensor<T, DeviceCuda, DA>]                         [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, DB]                                                                  [a.to_dyn().into()]                                 [b.to_dyn().into()]                                 [Tensor<T, DeviceCuda, DA>]                         [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [a.to_dyn().into()]                                 [b.view_mut().into_dim::<IxD>().into()]             [Tensor<T, DeviceCuda, DA>]                         [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [a.view_mut().into_dim::<IxD>().into()]             [b.view().to_dyn().into()]                          [TensorMut<'a, T, DeviceCuda, DA>]                  [&TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [a.view_mut().into_dim::<IxD>().into()]             [b.to_dyn().into()]                                 [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [a.view_mut().into_dim::<IxD>().into()]             [b.to_dyn().into()]                                 [TensorMut<'a, T, DeviceCuda, DA>]                  [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [a.view_mut().into_dim::<IxD>().into()]             [b.view_mut().into_dim::<IxD>().into()]             [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorMut<'b, T, DeviceCuda, DB>];
)]
impl<ImplType> EigvalsAPI<DeviceCuda> for (TrA, TrB, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI + DimSmallerOneAPI,
    DA::SmallerOne: DimAPI,
    DB: DimAPI,
{
    type Out = Tensor<Complex<T::Real>, DeviceCuda, DA>;
    #[allow(unused_mut)]
    fn eigvals_f(self) -> Result<Self::Out> {
        let (mut a, mut b, _) = self;
        Ok(blas_impl_eigvals_f(ToRefA, Some(ToRefB), true)?.into_dim::<DA>())
    }
}

/* #endregion */
