//! n-dim `fractional_matrix_power` on the BLAS device: the fractional power
//! of every matrix slice of the stack (the Schur-Pade remainder of
//! SciPy's `_fractional_matrix_power`).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. An integer-valued `p` dispatches to `matrix_power` (SciPy's
//! own path; `p == 0` is the identity, `p < 0` inverts first). A fractional
//! `p` runs `A^a · A^b` with `a + b = p`, `|b| <= 1/2` — `a` the floor or
//! the ceil, chosen by the `svdvals` condition estimate so that the inverse
//! scaling and squaring stays convergent — and takes the real branch
//! whenever no eigenvalue is a negative real number and the Schur form
//! carries no 2x2 block, the complex branch (through `rsf2csf`) otherwise.
//! The batch variant goes complex as soon as one slice needs the complex
//! branch; the other slices then carry `im = 0`.
//!
//! The result is [`MatrixFunctionResult`] for a real input: destructures as
//! `MatrixFunctionResult::Real(x)` / `::Complex(z)`, or convert with
//! `into_complex` (always valid) / `into_real` (an error when the function
//! is complex for this input). A complex input has no real alternative and
//! returns the plain tensor.
//!
//! A singular matrix with `p < 0` is an `InvalidValue` error (no value
//! exists; SciPy fills with NaN); with `p > 0` the `funm` fallback
//! `A^floor(p) · funm(A, x^(p - floor(p)))` runs (a value exists — `0^t =
//! 0` on the null space). The accuracy channel is silent.
//!
//! `p` is a bare real scalar (`fractional_matrix_power(&a, 2.5)`); with an
//! `f32` input the scalar must be `2.5_f32` (the `matrix_rank` rtol rule).
//! The input is consumed as scratch on the Schur path; the outputs are
//! fresh. Zero-size slices return empty outputs without a driver call.
//!
//! Overloads: `fractional_matrix_power((a, p))`, where `a` is `&TensorAny`,
//! `TensorView`, `Tensor` or `TensorMut`.

use crate::DeviceBLAS;
use num::Complex;
use rstsr_blas_traits::matfun::ScalarOfComplex;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;
use rstsr_linalg_traits::ref_impl_blas::ref_impl_matfun_fmp_f;

use super::matrix_power::blas_impl_matrix_power_f;

/// Device-facing entry of the n-dim `fractional_matrix_power`: the integer
/// powers go through `matrix_power` (SciPy's own dispatch), the fractional
/// ones through the Schur-Pade remainder.
#[allow(clippy::type_complexity)]
pub fn blas_impl_fractional_matrix_power_f<T>(
    a: TensorReference<'_, T, DeviceBLAS, IxD>,
    p: T::Real,
) -> Result<(Option<Tensor<T, DeviceBLAS, IxD>>, Option<Tensor<Complex<T::Real>, DeviceBLAS, IxD>>)>
where
    T: BlasFloat + num::complex::ComplexFloat + ScalarOfComplex + num::FromPrimitive + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T> + ScalarOfComplex + num::complex::ComplexFloat<Real = T::Real>,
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
    if p == num::Float::floor(p) {
        // the integer powers: matrix_power is dtype-preserving; the arm
        // follows the input's dtype
        let n_int: isize = num::ToPrimitive::to_isize(&num::Float::floor(p)).unwrap();
        let v = a.view();
        let view = v.to_dyn();
        let x = blas_impl_matrix_power_f(view.into(), n_int)?.into_owned();
        let is_complex_input = core::mem::size_of::<T>() != core::mem::size_of::<T::Real>();
        if !is_complex_input {
            return Ok((Some(x), None));
        }
        // T == Complex<T::Real> here (the identity `From` impl applies);
        // rebuild the same buffer on the complex slot
        let shape = x.shape().to_vec();
        let data: Vec<Complex<T::Real>> = x.raw().iter().map(|&v| <Complex<T::Real> as From<T>>::from(v)).collect();
        let device = x.device().clone();
        let z: Tensor<Complex<T::Real>, DeviceBLAS, IxD> = asarray_f((data, shape.c(), &device))?;
        return Ok((None, Some(z)));
    }
    ref_impl_matfun_fmp_f(a, p)
}

/* #region full-args */

#[duplicate_item(
    ImplType                              ToRef                                    Tr                                 ;
   [T, D, R: DataAPI<Data = Vec<T>>] [a.view().to_dyn().into()              ] [&TensorAny<R, T, DeviceBLAS, D>   ];
   ['a, T, D                       ] [a.to_dyn().into()                     ] [TensorView<'a, T, DeviceBLAS, D>  ];
   [    T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [Tensor<T, DeviceBLAS, D>         ];
   ['a, T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [TensorMut<'a, T, DeviceBLAS, D>  ];
)]
impl<ImplType> FractionalMatrixPowerAPI<DeviceBLAS> for (Tr, T::Real)
where
    T: BlasFloat + num::complex::ComplexFloat + ScalarOfComplex + num::FromPrimitive + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T> + ScalarOfComplex + num::complex::ComplexFloat<Real = T::Real>,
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
    fn fractional_matrix_power_f(self) -> Result<Self::Out> {
        let (mut a, p) = self;
        let (real, complex) = blas_impl_fractional_matrix_power_f(ToRef, p)?;
        Ok(match (real, complex) {
            (Some(x), _) => MatrixFunctionResult::Real(x.into_dim::<D>()),
            (None, Some(z)) => MatrixFunctionResult::Complex(z.into_dim::<D>()),
            (None, None) => unreachable!("fractional_matrix_power: exactly one arm is set"),
        })
    }
}

/* #endregion */
