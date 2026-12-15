//! n-dim standard `eigvals` on CUDA; generalized forms return `UnImplemented`.

use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::eig::xgeev::CudaGeevFloat;
use crate::dtype::CudaDType;
use crate::linalg::ref_impl_blas::ref_impl_eig_nd_f;
use crate::prelude_dev::*;
use num::Complex;
use rstsr_linalg_traits::traits_def::{EigSide, EigvalsAPI, Homogeneous};

/// Device-facing entry of the n-dim `eigvals`:
/// [`ref_impl_eig_nd_f`](crate::linalg::ref_impl_blas::ref_impl_eig_nd_f) with
/// [`EigSide::None`] (no eigenvector block is computed or allocated).
#[allow(clippy::type_complexity)]
pub fn blas_impl_eigvals_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    b: Option<TensorReference<'_, T, DeviceCuda, IxD>>,
    homogeneous: bool,
) -> Result<Tensor<Complex<T::Real>, DeviceCuda, IxD>>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    let (eigenvalues, left, right) = ref_impl_eig_nd_f(a, b, EigSide::None, homogeneous, "eigvals")?;
    debug_assert!(left.is_none() && right.is_none());
    Ok(eigenvalues)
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
