//! n-dim standard `eig` on CUDA; left/both and generalized forms return
//! `UnImplemented`.

use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::eig::xgeev::CudaGeevFloat;
use crate::dtype::CudaDType;
use crate::linalg::ref_impl_blas::ref_impl_eig_nd_f;
use crate::prelude_dev::*;
use num::Complex;
use rstsr_linalg_traits::traits_def::{EigAPI, EigResult, EigSide, Homogeneous};

/// Device-facing entry of the n-dim `eig`; see
/// [`ref_impl_eig_nd_f`](crate::linalg::ref_impl_blas::ref_impl_eig_nd_f) for
/// the semantics of the stack walk and the output rules.
#[allow(clippy::type_complexity)]
pub fn blas_impl_eig_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    b: Option<TensorReference<'_, T, DeviceCuda, IxD>>,
    side: EigSide,
    homogeneous: bool,
) -> Result<
    EigResult<
        Tensor<Complex<T::Real>, DeviceCuda, IxD>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, IxD>>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, IxD>>,
    >,
>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    let (eigenvalues, left, right) = ref_impl_eig_nd_f(a, b, side, homogeneous, "eig")?;
    Ok(EigResult { eigenvalues, left, right })
}

/* #region full-args */

/// (Tr, EigSide) and (Tr, EigSide, Homogeneous): the standard-problem cores
#[duplicate_item(
    ImplType                                   ToRef                                        Tr                               ;
    [T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [a.view().to_dyn().into()]                          [&TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [a.to_dyn().into()]                                 [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [a.to_dyn().into()]                                 [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [a.view_mut().into_dim::<IxD>().into()]             [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (Tr, EigSide)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EigResult<
        Tensor<Complex<T::Real>, DeviceCuda, D::SmallerOne>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, D>>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, D>>,
    >;
    #[allow(unused_mut)]
    fn eig_f(self) -> Result<Self::Out> {
        let (mut a, side) = self;
        let EigResult { eigenvalues, left, right } = blas_impl_eig_f(ToRef, None, side, false)?;
        Ok(EigResult {
            eigenvalues: eigenvalues.into_dim::<D::SmallerOne>(),
            left: left.map(|v| v.into_dim::<D>()),
            right: right.map(|v| v.into_dim::<D>()),
        })
    }
}

#[duplicate_item(
    ImplType                                   ToRef                                        Tr                               ;
    [T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [a.view().to_dyn().into()]                          [&TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [a.to_dyn().into()]                                 [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [a.to_dyn().into()]                                 [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [a.view_mut().into_dim::<IxD>().into()]             [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (Tr, EigSide, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
{
    type Out = EigResult<
        Tensor<Complex<T::Real>, DeviceCuda, D>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, D>>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, D>>,
    >;
    #[allow(unused_mut)]
    fn eig_f(self) -> Result<Self::Out> {
        let (mut a, side, _) = self;
        let EigResult { eigenvalues, left, right } = blas_impl_eig_f(ToRef, None, side, true)?;
        Ok(EigResult {
            eigenvalues: eigenvalues.into_dim::<D>(),
            left: left.map(|v| v.into_dim::<D>()),
            right: right.map(|v| v.into_dim::<D>()),
        })
    }
}

/* #endregion */

/* #region sub-args */
#[duplicate_item(
    ImplType  Tr  ;
    ['a, T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigAPI<DeviceCuda> for Tr
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI,
    (Tr, EigSide): EigAPI<DeviceCuda>,
{
    type Out = <(Tr, EigSide) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let a = self;
        EigAPI::<DeviceCuda>::eig_f((a, EigSide::Right))
    }
}
#[duplicate_item(
    ImplType  Tr  ;
    ['a, T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (Tr, &str)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI,
    (Tr, EigSide): EigAPI<DeviceCuda>,
{
    type Out = <(Tr, EigSide) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, side) = self;
        EigAPI::<DeviceCuda>::eig_f((a, EigSide::try_from(side)?))
    }
}
#[duplicate_item(
    ImplType  Tr  ;
    ['a, T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (Tr, FlagSide)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI,
    (Tr, EigSide): EigAPI<DeviceCuda>,
{
    type Out = <(Tr, EigSide) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, side) = self;
        EigAPI::<DeviceCuda>::eig_f((a, EigSide::from(side)))
    }
}
#[duplicate_item(
    ImplType  Tr  ;
    ['a, T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (Tr, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI,
    (Tr, EigSide, Homogeneous): EigAPI<DeviceCuda>,
{
    type Out = <(Tr, EigSide, Homogeneous) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, _) = self;
        EigAPI::<DeviceCuda>::eig_f((a, EigSide::Right, Homogeneous))
    }
}
#[duplicate_item(
    ImplType  Tr  ;
    ['a, T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (Tr, &str, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI,
    (Tr, EigSide, Homogeneous): EigAPI<DeviceCuda>,
{
    type Out = <(Tr, EigSide, Homogeneous) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, side, _) = self;
        EigAPI::<DeviceCuda>::eig_f((a, EigSide::try_from(side)?, Homogeneous))
    }
}
#[duplicate_item(
    ImplType  Tr  ;
    ['a, T, D, Ra: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, D>];
    ['a, T, D]                              [TensorView<'a, T, DeviceCuda, D>];
    [T, D]                                  [Tensor<T, DeviceCuda, D>];
    ['a, T, D]                              [TensorMut<'a, T, DeviceCuda, D>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (Tr, FlagSide, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    D: DimAPI,
    (Tr, EigSide, Homogeneous): EigAPI<DeviceCuda>,
{
    type Out = <(Tr, EigSide, Homogeneous) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, side, _) = self;
        EigAPI::<DeviceCuda>::eig_f((a, EigSide::from(side), Homogeneous))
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
impl<ImplType> EigAPI<DeviceCuda> for (TrA, TrB, EigSide)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI + DimSmallerOneAPI,
    DA::SmallerOne: DimAPI,
    DB: DimAPI,
{
    type Out = EigResult<
        Tensor<Complex<T::Real>, DeviceCuda, DA::SmallerOne>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, DA>>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, DA>>,
    >;
    #[allow(unused_mut)]
    fn eig_f(self) -> Result<Self::Out> {
        let (mut a, mut b, side) = self;
        let EigResult { eigenvalues, left, right } = blas_impl_eig_f(ToRefA, Some(ToRefB), side, false)?;
        Ok(EigResult {
            eigenvalues: eigenvalues.into_dim::<DA::SmallerOne>(),
            left: left.map(|v| v.into_dim::<DA>()),
            right: right.map(|v| v.into_dim::<DA>()),
        })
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
impl<ImplType> EigAPI<DeviceCuda> for (TrA, TrB, EigSide, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI + DimSmallerOneAPI,
    DA::SmallerOne: DimAPI,
    DB: DimAPI,
{
    type Out = EigResult<
        Tensor<Complex<T::Real>, DeviceCuda, DA>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, DA>>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, DA>>,
    >;
    #[allow(unused_mut)]
    fn eig_f(self) -> Result<Self::Out> {
        let (mut a, mut b, side, _) = self;
        let EigResult { eigenvalues, left, right } = blas_impl_eig_f(ToRefA, Some(ToRefB), side, true)?;
        Ok(EigResult {
            eigenvalues: eigenvalues.into_dim::<DA>(),
            left: left.map(|v| v.into_dim::<DA>()),
            right: right.map(|v| v.into_dim::<DA>()),
        })
    }
}

/* #endregion */

/* #region sub-args (generalized) */
#[duplicate_item(
    ImplType  TrA  TrB  ;
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB, Rb: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                                  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorView<'a, T, DeviceCuda, DA>]                 [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorView<'a, T, DeviceCuda, DA>]                 [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorMut<'b, T, DeviceCuda, DB>];
    ['b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                                  [Tensor<T, DeviceCuda, DA>]                         [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, DB]                                                                  [Tensor<T, DeviceCuda, DA>]                         [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorMut<'a, T, DeviceCuda, DA>]                  [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorMut<'a, T, DeviceCuda, DA>]                  [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorMut<'b, T, DeviceCuda, DB>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (TrA, TrB)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI,
    DB: DimAPI,
    (TrA, TrB, EigSide): EigAPI<DeviceCuda>,
{
    type Out = <(TrA, TrB, EigSide) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, b) = self;
        EigAPI::<DeviceCuda>::eig_f((a, b, EigSide::Right))
    }
}
#[duplicate_item(
    ImplType  TrA  TrB  ;
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB, Rb: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                                  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorView<'a, T, DeviceCuda, DA>]                 [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorView<'a, T, DeviceCuda, DA>]                 [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorMut<'b, T, DeviceCuda, DB>];
    ['b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                                  [Tensor<T, DeviceCuda, DA>]                         [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, DB]                                                                  [Tensor<T, DeviceCuda, DA>]                         [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorMut<'a, T, DeviceCuda, DA>]                  [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorMut<'a, T, DeviceCuda, DA>]                  [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorMut<'b, T, DeviceCuda, DB>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (TrA, TrB, &str)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI,
    DB: DimAPI,
    (TrA, TrB, EigSide): EigAPI<DeviceCuda>,
{
    type Out = <(TrA, TrB, EigSide) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, b, side) = self;
        EigAPI::<DeviceCuda>::eig_f((a, b, EigSide::try_from(side)?))
    }
}
#[duplicate_item(
    ImplType  TrA  TrB  ;
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB, Rb: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                                  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorView<'a, T, DeviceCuda, DA>]                 [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorView<'a, T, DeviceCuda, DA>]                 [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorMut<'b, T, DeviceCuda, DB>];
    ['b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                                  [Tensor<T, DeviceCuda, DA>]                         [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, DB]                                                                  [Tensor<T, DeviceCuda, DA>]                         [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorMut<'a, T, DeviceCuda, DA>]                  [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorMut<'a, T, DeviceCuda, DA>]                  [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorMut<'b, T, DeviceCuda, DB>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (TrA, TrB, FlagSide)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI,
    DB: DimAPI,
    (TrA, TrB, EigSide): EigAPI<DeviceCuda>,
{
    type Out = <(TrA, TrB, EigSide) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, b, side) = self;
        EigAPI::<DeviceCuda>::eig_f((a, b, EigSide::from(side)))
    }
}
#[duplicate_item(
    ImplType  TrA  TrB  ;
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB, Rb: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                                  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorView<'a, T, DeviceCuda, DA>]                 [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorView<'a, T, DeviceCuda, DA>]                 [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorMut<'b, T, DeviceCuda, DB>];
    ['b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                                  [Tensor<T, DeviceCuda, DA>]                         [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, DB]                                                                  [Tensor<T, DeviceCuda, DA>]                         [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorMut<'a, T, DeviceCuda, DA>]                  [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorMut<'a, T, DeviceCuda, DA>]                  [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorMut<'b, T, DeviceCuda, DB>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (TrA, TrB, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI,
    DB: DimAPI,
    (TrA, TrB, EigSide, Homogeneous): EigAPI<DeviceCuda>,
{
    type Out = <(TrA, TrB, EigSide, Homogeneous) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, b, _) = self;
        EigAPI::<DeviceCuda>::eig_f((a, b, EigSide::Right, Homogeneous))
    }
}
#[duplicate_item(
    ImplType  TrA  TrB  ;
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB, Rb: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                                  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorView<'a, T, DeviceCuda, DA>]                 [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorView<'a, T, DeviceCuda, DA>]                 [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorMut<'b, T, DeviceCuda, DB>];
    ['b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                                  [Tensor<T, DeviceCuda, DA>]                         [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, DB]                                                                  [Tensor<T, DeviceCuda, DA>]                         [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorMut<'a, T, DeviceCuda, DA>]                  [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorMut<'a, T, DeviceCuda, DA>]                  [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorMut<'b, T, DeviceCuda, DB>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (TrA, TrB, &str, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI,
    DB: DimAPI,
    (TrA, TrB, EigSide, Homogeneous): EigAPI<DeviceCuda>,
{
    type Out = <(TrA, TrB, EigSide, Homogeneous) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, b, side, _) = self;
        EigAPI::<DeviceCuda>::eig_f((a, b, EigSide::try_from(side)?, Homogeneous))
    }
}
#[duplicate_item(
    ImplType  TrA  TrB  ;
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB, Rb: DataAPI<Data = CudaBuffer<T>>]  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                                  [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, Ra: DataAPI<Data = CudaBuffer<T>>, DB]                              [&'a TensorAny<Ra, T, DeviceCuda, DA>]              [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorView<'a, T, DeviceCuda, DA>]                 [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorView<'a, T, DeviceCuda, DA>]                 [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorView<'a, T, DeviceCuda, DA>]                 [TensorMut<'b, T, DeviceCuda, DB>];
    ['b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                                  [Tensor<T, DeviceCuda, DA>]                         [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorView<'b, T, DeviceCuda, DB>];
    [T, DA, DB]                                                                  [Tensor<T, DeviceCuda, DA>]                         [Tensor<T, DeviceCuda, DB>];
    ['b, T, DA, DB]                                                              [Tensor<T, DeviceCuda, DA>]                         [TensorMut<'b, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB, Rb: DataAPI<Data = CudaBuffer<T>>]                              [TensorMut<'a, T, DeviceCuda, DA>]                  [&'b TensorAny<Rb, T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorView<'b, T, DeviceCuda, DB>];
    ['a, T, DA, DB]                                                              [TensorMut<'a, T, DeviceCuda, DA>]                  [Tensor<T, DeviceCuda, DB>];
    ['a, 'b, T, DA, DB]                                                          [TensorMut<'a, T, DeviceCuda, DA>]                  [TensorMut<'b, T, DeviceCuda, DB>];
)]
impl<ImplType> EigAPI<DeviceCuda> for (TrA, TrB, FlagSide, Homogeneous)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DA: DimAPI,
    DB: DimAPI,
    (TrA, TrB, EigSide, Homogeneous): EigAPI<DeviceCuda>,
{
    type Out = <(TrA, TrB, EigSide, Homogeneous) as EigAPI<DeviceCuda>>::Out;
    fn eig_f(self) -> Result<Self::Out> {
        let (a, b, side, _) = self;
        EigAPI::<DeviceCuda>::eig_f((a, b, EigSide::from(side), Homogeneous))
    }
}

/* #endregion */
