//! n-dim `tanhm` on the BLAS device: the hyperbolic matrix tangent of every
//! matrix slice of the stack, `solve(coshm, sinhm)` through `?GESV`
//! (SciPy's `tanhm`).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. The result is a plain tensor: the dtype never changes (real
//! in, real out; complex in, complex out), as in SciPy.
//!
//! A singular hyperbolic cosine raises through the standard LAPACK error
//! mapping (SciPy: `LinAlgError: A singular matrix detected`).
//!
//! The input is only read: the kernel reads each slice without modifying it,
//! so a read-only, owned, or mutable argument keeps its values and the output
//! is always fresh. Zero-size slices return empty outputs without
//! a driver call. An input with fewer than two axes or a non-square slice is
//! an `InvalidLayout` error.
//!
//! Overloads: `tanhm(a)`, where `a` is `&TensorAny`, `TensorView`,
//! `Tensor` or `TensorMut`.

use crate::DeviceBLAS;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;
use rstsr_linalg_traits::ref_impl_blas::ref_impl_matfun_tanhm_f;

/// Device-facing entry of the n-dim `tanhm`; see the module documentation.
pub fn blas_impl_tanhm_f<T>(a: TensorReference<'_, T, DeviceBLAS, IxD>) -> Result<Tensor<T, DeviceBLAS, IxD>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    DeviceBLAS: LapackDriverAPI<T>,
{
    ref_impl_matfun_tanhm_f(a)
}

/* #region full-args */

#[duplicate_item(
    ImplType                              ToRef                                    Tr                                 ;
   [T, D, R: DataAPI<Data = Vec<T>>] [a.view().to_dyn().into()              ] [&TensorAny<R, T, DeviceBLAS, D>   ];
   ['a, T, D                       ] [a.to_dyn().into()                     ] [TensorView<'a, T, DeviceBLAS, D>  ];
   [    T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [Tensor<T, DeviceBLAS, D>         ];
   ['a, T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [TensorMut<'a, T, DeviceBLAS, D>  ];
)]
impl<ImplType> TanhmAPI<DeviceBLAS> for Tr
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    D: DimAPI,
    DeviceBLAS: LapackDriverAPI<T>,
{
    type Out = Tensor<T, DeviceBLAS, D>;
    // the owned row never mutates `a`
    #[allow(unused_mut)]
    fn tanhm_f(self) -> Result<Self::Out> {
        let mut a = self;
        let x = blas_impl_tanhm_f(ToRef)?;
        Ok(x.into_dim::<D>())
    }
}

/* #endregion */
