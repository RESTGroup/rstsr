//! n-dim `sinhm` on the BLAS device: the hyperbolic matrix sine of every
//! matrix slice of the stack, `0.5 (expm(A) - expm(-A))` (SciPy's
//! `sinhm`). The dtype never changes (real in, real out; complex in,
//! complex out).
//!
//! SciPy may collapse a complex input's result to real when the imaginary
//! part is everywhere negligible (`_maybe_real`); that decision is
//! data-dependent, so rstsr keeps a complex result for a complex input.
//!
//! The input is not consumed (read-only); the output is always fresh.
//! Zero-size slices return empty outputs without a driver call. An input
//! with fewer than two axes or a non-square slice is an `InvalidLayout`
//! error.
//!
//! Overloads: `sinhm(a)`, where `a` is `&TensorAny`, `TensorView`,
//! `Tensor` or `TensorMut`.

use crate::DeviceBLAS;
use rstsr_blas_traits::prelude::*;
use rstsr_core::prelude_dev::*;
use rstsr_linalg_traits::prelude_dev::*;
use rstsr_linalg_traits::ref_impl_blas::ref_impl_matfun_sinhm_f;

/// Device-facing entry of the n-dim `sinhm`; see the module documentation.
pub fn blas_impl_sinhm_f<T>(a: TensorReference<'_, T, DeviceBLAS, IxD>) -> Result<Tensor<T, DeviceBLAS, IxD>>
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    DeviceBLAS: LapackDriverAPI<T>,
{
    ref_impl_matfun_sinhm_f(a)
}

/* #region full-args */

#[duplicate_item(
    ImplType                              ToRef                                    Tr                                 ;
   [T, D, R: DataAPI<Data = Vec<T>>] [a.view().to_dyn().into()              ] [&TensorAny<R, T, DeviceBLAS, D>   ];
   ['a, T, D                       ] [a.to_dyn().into()                     ] [TensorView<'a, T, DeviceBLAS, D>  ];
   [    T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [Tensor<T, DeviceBLAS, D>         ];
   ['a, T, D                       ] [a.view_mut().into_dim::<IxD>().into() ] [TensorMut<'a, T, DeviceBLAS, D>  ];
)]
impl<ImplType> SinhmAPI<DeviceBLAS> for Tr
where
    T: BlasFloat + num::FromPrimitive,
    T::Real: num::Float,
    D: DimAPI,
    DeviceBLAS: LapackDriverAPI<T>,
{
    type Out = Tensor<T, DeviceBLAS, D>;
    // the owned row never mutates `a`
    #[allow(unused_mut)]
    fn sinhm_f(self) -> Result<Self::Out> {
        let mut a = self;
        let x = blas_impl_sinhm_f(ToRef)?;
        Ok(x.into_dim::<D>())
    }
}

/* #endregion */
