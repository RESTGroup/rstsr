//! n-dim `logm` on the BLAS device: the principal matrix logarithm of every
//! matrix slice of the stack (inverse scaling and squaring over the Schur
//! form with the Gauss-Legendre Pade partial fractions, SciPy's `_logm`).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. For a real input the real branch runs whenever no eigenvalue
//! is a negative real number and the Schur form carries no 2x2 block, and
//! the complex branch (the real Schur form converted by `rsf2csf`)
//! otherwise; for a complex input there is no real alternative. The batch
//! variant goes complex as soon as one slice needs the complex branch; the
//! other slices then carry `im = 0`.
//!
//! The result is [`MatrixFunctionResult`]: destructures as
//! `MatrixFunctionResult::Real(x)` / `::Complex(z)`, or convert with
//! `into_complex` (always valid) / `into_real` (an error when the function
//! is complex for this input).
//!
//! An exactly singular matrix (a zero on the diagonal of the triangular
//! form) is an `InvalidValue` error — no logarithm exists (SciPy's 1e-20
//! diagonal replacement is not copied). The accuracy channel is silent
//! (`expm(logm(a))` is the caller's check).
//!
//! The input is consumed as scratch on the Schur path (`?GEES` overwrites
//! an in-order owned or mutable input); the outputs are fresh. Zero-size
//! slices return empty outputs without a driver call. An input with fewer
//! than two axes or a non-square slice is an `InvalidLayout` error.
//!
//! Overloads: `logm(a)`, where `a` is `&TensorAny`, `TensorView`,
//! `Tensor` or `TensorMut`.

use crate::DeviceBLAS;
use num::Complex;
use rstsr_blas_traits::matfun::ScalarOfComplex;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;
use rstsr_linalg_traits::ref_impl_blas::ref_impl_matfun_logm_f;

/// Device-facing entry of the n-dim `logm`; see the module documentation.
#[allow(clippy::type_complexity)]
pub fn blas_impl_logm_f<T>(
    a: TensorReference<'_, T, DeviceBLAS, IxD>,
) -> Result<(Option<Tensor<T, DeviceBLAS, IxD>>, Option<Tensor<Complex<T::Real>, DeviceBLAS, IxD>>)>
where
    T: BlasFloat + num::complex::ComplexFloat + ScalarOfComplex + num::FromPrimitive + From<T::Real>,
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
    ref_impl_matfun_logm_f(a)
}

/* #region full-args */

#[duplicate_item(
    ImplType                              ToRef                                    Tr                                 ;
   [T, D, R: DataAPI<Data = Vec<T>>] [a.view().to_dyn().into()              ] [&TensorAny<R, T, DeviceBLAS, D>   ];
   ['a, T, D                       ] [a.to_dyn().into()                     ] [TensorView<'a, T, DeviceBLAS, D>  ];
   [    T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [Tensor<T, DeviceBLAS, D>         ];
   ['a, T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [TensorMut<'a, T, DeviceBLAS, D>  ];
)]
impl<ImplType> LogmAPI<DeviceBLAS> for Tr
where
    T: BlasFloat + num::complex::ComplexFloat + ScalarOfComplex + num::FromPrimitive + From<T::Real>,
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
    fn logm_f(self) -> Result<Self::Out> {
        let mut a = self;
        let (real, complex) = blas_impl_logm_f(ToRef)?;
        Ok(match (real, complex) {
            (Some(x), _) => MatrixFunctionResult::Real(x.into_dim::<D>()),
            (None, Some(z)) => MatrixFunctionResult::Complex(z.into_dim::<D>()),
            (None, None) => unreachable!("logm: exactly one arm is set"),
        })
    }
}

/* #endregion */
