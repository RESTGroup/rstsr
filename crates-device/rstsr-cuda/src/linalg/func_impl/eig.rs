//! n-dim standard `eig` on CUDA; left/both and generalized forms return
//! `UnImplemented`.

use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::eig::xgeev::CudaGeevFloat;
use crate::dtype::CudaDType;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::ref_impl_eig_simple_f;
use crate::prelude_dev::*;
use num::Complex;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{EigAPI, EigResult, EigSide, Homogeneous};

/// Standard-form eigenpairs of every square stack slice. Left and both-sided
/// requests are refused before conversion, including for empty inputs.
#[allow(clippy::type_complexity)]
pub fn blas_impl_eig_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    b: Option<TensorReference<'_, T, DeviceCuda, IxD>>,
    side: rstsr_linalg_traits::traits_def::EigSide,
    homogeneous: bool,
) -> Result<
    rstsr_linalg_traits::traits_def::EigResult<
        Tensor<Complex<T::Real>, DeviceCuda, IxD>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, IxD>>,
        Option<Tensor<Complex<T::Real>, DeviceCuda, IxD>>,
    >,
>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    use rstsr_linalg_traits::traits_def::EigSide;
    if b.is_some() || matches!(side, EigSide::Left | EigSide::Both) {
        return rstsr_raise!(
            UnImplemented,
            "eig: generalized and left/both-sided problems are not implemented on CUDA"
        );
    }
    let right = side.wants_right();
    let device = a.device().clone();
    let order = device.default_order();
    let mut converted = overwritable_convert_with_order(a, order)?;
    let stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let inner = stack.inner_shape();
    rstsr_assert_eq!(inner[0], inner[1], InvalidLayout, "eig: matrix a must be square, got {}x{}", inner[0], inner[1])?;
    let n = inner[0];
    let w_inner = if homogeneous { vec![2, n] } else { vec![n] };
    let mut w: Tensor<Complex<T::Real>, DeviceCuda, IxD> =
        zeros_f((stack_shape(stack.batch_shape(), &w_inner, order), &device))?;
    let mut vr: Option<Tensor<Complex<T::Real>, DeviceCuda, IxD>> =
        if right { Some(zeros_f((stack_shape(stack.batch_shape(), &[n, n], order), &device))?) } else { None };
    if n == 0 || stack.is_empty() {
        return Ok(rstsr_linalg_traits::traits_def::EigResult { eigenvalues: w, left: None, right: vr });
    }
    let w_stack = StackLayout::new(w.layout(), if homogeneous { 2 } else { 1 }, order)?;
    let vr_stack = vr.as_ref().map(|v| StackLayout::new(v.layout(), 2, order)).transpose()?;
    for i in 0..stack.len() {
        let a_slice = stack_slice_at_mut(converted.view_mut(), &stack, i)?.into_dim::<Ix2>();
        let (w_i, _, vr_i) = with_slice_index(i, || ref_impl_eig_simple_f(a_slice.into(), false, right))?;
        let dst = stack_slice_at_mut(w.view_mut(), &w_stack, i)?;
        if homogeneous {
            let beta: Tensor<Complex<T::Real>, DeviceCuda, Ix1> = ones_f(([n], &device))?.into_dim::<Ix1>();
            let mut dst = dst.into_dim::<Ix2>();
            dst.i_mut((0, ..)).assign_f(w_i)?;
            dst.i_mut((1, ..)).assign_f(beta)?;
        } else {
            dst.into_dim::<Ix1>().assign_f(w_i)?;
        }
        if let (Some(dst), Some(v_i)) = (vr.as_mut(), vr_i) {
            stack_slice_at_mut(dst.view_mut(), vr_stack.as_ref().unwrap(), i)?.into_dim::<Ix2>().assign_f(v_i)?;
        }
    }
    Ok(rstsr_linalg_traits::traits_def::EigResult { eigenvalues: w, left: None, right: vr })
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
