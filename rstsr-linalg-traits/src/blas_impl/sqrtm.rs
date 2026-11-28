//! n-dim `sqrtm` on the BLAS device: the principal square root of every
//! matrix slice of the stack (Schur recursion, SciPy's `_sqrtm`).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. For a real input the real branch runs whenever no eigenvalue
//! is a negative real number, and the complex branch (the real Schur form
//! converted by `rsf2csf`) otherwise; for a complex input there is no real
//! alternative. The batch variant goes complex as soon as one slice needs
//! the complex branch; the other slices then carry `im = 0`.
//!
//! The result is [`MatrixFunctionResult`]: destructures as
//! `MatrixFunctionResult::Real(x)` / `::Complex(z)`, or convert with
//! `into_complex` (always valid) / `into_real` (an error when the function
//! is complex for this input).
//!
//! A singular matrix keeps its value: the roots on a singular positive
//! semidefinite matrix exist (`sqrtm(diag(1, 0, 0))` is itself), a zero
//! 2x2 block root raises the diagonal entries that have no root to `inf`
//! (`sqrtm([[0, 1], [0, 0]])` is `[[0, inf], [0, 0]]`), and the accuracy
//! channel is silent (`X @ X` vs `a` is the caller's check).
//!
//! The input is consumed as scratch on the Schur path (`?GEES` overwrites
//! an in-order owned or mutable input); the outputs are fresh. Zero-size
//! slices return empty outputs without a driver call. An input with fewer
//! than two axes or a non-square slice is an `InvalidLayout` error.
//!
//! Overloads: `sqrtm(a)`, where `a` is `&TensorAny`, `TensorView`,
//! `Tensor` or `TensorMut`.

use crate::DeviceBLAS;
use num::Complex;
use rstsr_blas_traits::matfun::ScalarOfComplex;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;
use rstsr_linalg_traits::ref_impl_blas::ref_impl_matfun_sqrtm_f;

/// Device-facing entry of the n-dim `sqrtm`; see the module documentation.
#[allow(clippy::type_complexity)]
pub fn blas_impl_sqrtm_f<T>(
    a: TensorReference<'_, T, DeviceBLAS, IxD>,
) -> Result<(Option<Tensor<T, DeviceBLAS, IxD>>, Option<Tensor<Complex<T::Real>, DeviceBLAS, IxD>>)>
where
    T: BlasFloat + num::complex::ComplexFloat + ScalarOfComplex + num::FromPrimitive,
    T::Real: num::Float,
    Complex<T::Real>: BlasFloat + From<T> + ScalarOfComplex,
    DeviceBLAS: LapackDriverAPI<T>
        + LapackDriverAPI<Complex<T::Real>>
        + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>
        + DeviceMatMulAPI<Complex<T::Real>, Complex<T::Real>, Complex<T::Real>, Ix2, Ix2, Ix2>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationNumAPI<T>
        + DeviceCreationAnyAPI<Complex<T::Real>>
        + DeviceCreationNumAPI<Complex<T::Real>>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<Complex<T::Real>>>,
{
    ref_impl_matfun_sqrtm_f(a)
}

/* #region full-args */

#[duplicate_item(
    ImplType                              ToRef                                    Tr                                 ;
   [T, D, R: DataAPI<Data = Vec<T>>] [a.view().to_dyn().into()              ] [&TensorAny<R, T, DeviceBLAS, D>   ];
   ['a, T, D                       ] [a.to_dyn().into()                     ] [TensorView<'a, T, DeviceBLAS, D>  ];
   [    T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [Tensor<T, DeviceBLAS, D>         ];
   ['a, T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [TensorMut<'a, T, DeviceBLAS, D>  ];
)]
impl<ImplType> SqrtmAPI<DeviceBLAS> for Tr
where
    T: BlasFloat + num::complex::ComplexFloat + ScalarOfComplex + num::FromPrimitive,
    T::Real: num::Float,
    Complex<T::Real>: BlasFloat + From<T> + ScalarOfComplex,
    D: DimAPI,
    DeviceBLAS: LapackDriverAPI<T>
        + LapackDriverAPI<Complex<T::Real>>
        + DeviceMatMulAPI<T, T, T, Ix2, Ix2, Ix2>
        + DeviceMatMulAPI<Complex<T::Real>, Complex<T::Real>, Complex<T::Real>, Ix2, Ix2, Ix2>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationNumAPI<T>
        + DeviceCreationAnyAPI<Complex<T::Real>>
        + DeviceCreationNumAPI<Complex<T::Real>>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<Complex<T::Real>>>,
{
    type Out = MatrixFunctionResult<Tensor<T, DeviceBLAS, D>, Tensor<Complex<T::Real>, DeviceBLAS, D>>;
    // the owned row never mutates `a`
    #[allow(unused_mut)]
    fn sqrtm_f(self) -> Result<Self::Out> {
        let mut a = self;
        let (real, complex) = blas_impl_sqrtm_f(ToRef)?;
        Ok(match (real, complex) {
            (Some(x), _) => MatrixFunctionResult::Real(x.into_dim::<D>()),
            (None, Some(z)) => MatrixFunctionResult::Complex(z.into_dim::<D>()),
            (None, None) => unreachable!("sqrtm: exactly one arm is set"),
        })
    }
}

/* #endregion */
