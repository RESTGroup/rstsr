//! n-dim `tanm` on the BLAS device: the matrix tangent of every matrix
//! slice of the stack, `solve(cosm, sinm)` through `?GESV` (SciPy's
//! `tanm`).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. The result is a plain tensor: the dtype never changes (real
//! in, real out; complex in, complex out), as in SciPy.
//!
//! A singular cosine raises through the standard LAPACK error mapping
//! (SciPy: `LinAlgError: A singular matrix detected`).
//!
//! The input is only read: every slice is copied into the kernel's own
//! buffers, so a read-only, owned, or mutable argument keeps its values and
//! the output is always fresh. Zero-size slices return empty outputs without
//! a driver call. An input with fewer than two axes or a non-square slice is
//! an `InvalidLayout` error.
//!
//! Overloads: `tanm(a)`, where `a` is `&TensorAny`, `TensorView`, `Tensor`
//! or `TensorMut`.

use crate::DeviceBLAS;
use num::Complex;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;
use rstsr_linalg_traits::ref_impl_blas::ref_impl_matfun_tanm_f;

/// Device-facing entry of the n-dim `tanm`; see the module documentation.
pub fn blas_impl_tanm_f<T>(a: TensorReference<'_, T, DeviceBLAS, IxD>) -> Result<Tensor<T, DeviceBLAS, IxD>>
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    ref_impl_matfun_tanm_f(a)
}

/* #region full-args */

#[duplicate_item(
    ImplType                              ToRef                                    Tr                                 ;
   [T, D, R: DataAPI<Data = Vec<T>>] [a.view().to_dyn().into()              ] [&TensorAny<R, T, DeviceBLAS, D>   ];
   ['a, T, D                       ] [a.to_dyn().into()                     ] [TensorView<'a, T, DeviceBLAS, D>  ];
   [    T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [Tensor<T, DeviceBLAS, D>         ];
   ['a, T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [TensorMut<'a, T, DeviceBLAS, D>  ];
)]
impl<ImplType> TanmAPI<DeviceBLAS> for Tr
where
    T: BlasFloat + From<T::Real>,
    T::Real: num::Float + num::FromPrimitive,
    Complex<T::Real>: BlasFloat + From<T>,
    D: DimAPI,
    DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>,
{
    type Out = Tensor<T, DeviceBLAS, D>;
    // the owned row never mutates `a`
    #[allow(unused_mut)]
    fn tanm_f(self) -> Result<Self::Out> {
        let mut a = self;
        let x = blas_impl_tanm_f(ToRef)?;
        Ok(x.into_dim::<D>())
    }
}

/* #endregion */
