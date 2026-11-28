//! n-dim `funm` on the BLAS device: a general function of every matrix
//! slice of the stack (the Schur-Parlett recurrence, SciPy's `funm`).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. The callable is applied to **complex scalars** in both dtype
//! branches (D6): a real input takes its Schur form, converts it by
//! `rsf2csf`, evaluates the Parlett recurrence over the complex triangular
//! form and back-transforms; a complex input runs the recurrence directly.
//! For a real input the result is real iff the imaginary part is everywhere
//! negligible — SciPy's `_maybe_real` (`1e6 eps` in double, `1e3 feps` in
//! single); the batch variant goes complex as soon as one slice needs it,
//! the other slices then carry their real part.
//!
//! The result is [`MatrixFunctionResult`] for a real input: destructures as
//! `MatrixFunctionResult::Real(x)` / `::Complex(z)`, or convert with
//! `into_complex` (always valid) / `into_real` (an error when the function
//! is complex for this input). A complex input has no real alternative and
//! returns the plain tensor.
//!
//! A defective matrix (a repeated eigenvalue with an off-diagonal
//! coupling) is **not** an error: the recurrence skips the division on a
//! vanishing denominator and the entry keeps its pre-division value —
//! SciPy's silent inaccuracy (`funm([[1, 1], [0, 1]], exp)` returns
//! `[[e, 0], [0, e]]` where the exact value is `[[e, e], [0, e]]`).
//! Documented, no estimate (D12): `(f(a) - a) @ (f(a) - a)` is the
//! caller's check.
//!
//! The input is consumed as scratch on the Schur path (`?GEES` overwrites
//! an in-order owned or mutable input); the outputs are fresh. Zero-size
//! slices return empty outputs without a driver call. An input with fewer
//! than two axes or a non-square slice is an `InvalidLayout` error.
//!
//! Overloads: `funm((a, f))`, where `a` is `&TensorAny`, `TensorView`,
//! `Tensor` or `TensorMut` and `f: Fn(&Complex<f64>) -> Complex<f64>`
//! (`+ Send + Sync`); with an `f32` input the closure is over
//! `Complex<f32>`.

use crate::DeviceBLAS;
use num::Complex;
use rstsr_blas_traits::matfun::ScalarOfComplex;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;
use rstsr_linalg_traits::ref_impl_blas::ref_impl_matfun_funm_f;

/// Device-facing entry of the n-dim `funm`; see the module documentation.
#[allow(clippy::type_complexity)]
pub fn blas_impl_funm_f<T, Func>(
    a: TensorReference<'_, T, DeviceBLAS, IxD>,
    func: &Func,
) -> Result<(Option<Tensor<T, DeviceBLAS, IxD>>, Option<Tensor<Complex<T::Real>, DeviceBLAS, IxD>>)>
where
    T: BlasFloat + num::complex::ComplexFloat + ScalarOfComplex + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T> + ScalarOfComplex + num::complex::ComplexFloat<Real = T::Real>,
    Func: Fn(&Complex<T::Real>) -> Complex<T::Real>,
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
    ref_impl_matfun_funm_f(a, func)
}

/* #region full-args */

#[duplicate_item(
    ImplType                                    ToRef                                    Tr                                 ;
   [T, D, R: DataAPI<Data = Vec<T>>, Func] [a.view().to_dyn().into()              ] [&TensorAny<R, T, DeviceBLAS, D>   ];
   ['a, T, D, Func                       ] [a.to_dyn().into()                     ] [TensorView<'a, T, DeviceBLAS, D>  ];
   [    T, D, Func                       ] [a.view_mut().into_dim::<IxD>().into() ] [Tensor<T, DeviceBLAS, D>         ];
   ['a, T, D, Func                       ] [a.view_mut().into_dim::<IxD>().into() ] [TensorMut<'a, T, DeviceBLAS, D>  ];
)]
impl<ImplType> FunmAPI<DeviceBLAS> for (Tr, Func)
where
    T: BlasFloat + num::complex::ComplexFloat + ScalarOfComplex + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T> + ScalarOfComplex + num::complex::ComplexFloat<Real = T::Real>,
    Func: Fn(&Complex<T::Real>) -> Complex<T::Real>,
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
    fn funm_f(self) -> Result<Self::Out> {
        let (mut a, func) = self;
        let (real, complex) = blas_impl_funm_f(ToRef, &func)?;
        Ok(match (real, complex) {
            (Some(x), _) => MatrixFunctionResult::Real(x.into_dim::<D>()),
            (None, Some(z)) => MatrixFunctionResult::Complex(z.into_dim::<D>()),
            (None, None) => unreachable!("funm: exactly one arm is set"),
        })
    }
}

/* #endregion */
