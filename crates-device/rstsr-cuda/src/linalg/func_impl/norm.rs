//! n-dim `vector_norm` on the CUDA device, a line-for-line twin of the
//! `vector_norm` half of `rstsr_linalg_traits::blas_impl::norm` (the CPU
//! entry cannot be shared: it is bound on `LapackDriverAPI`). `matrix_norm`
//! is a declared gap: its `±2` and `'nuc'` orders need `svdvals`.
//!
//! `None` resolves to the `2`-norm; `'fro'`/`'nuc'` are rejected. The axes
//! are validated before the empty-input short-circuit, so a bad axis errors
//! on an empty input too. The reduction is the device's own (`sum`, `max`,
//! `min`, `pow` and the fused L2 norm), and the result is real-typed.
//!
//! A normed region with a zero-size dimension yields `0`.
//!
//! Complex input is a declared gap: the device's L2 reduction is real-only
//! (`ReduceAcc` covers `f32`/`f64`), so the entry is bound on
//! `CudaBlasFloat<Real = T>`; `c32`/`c64` `vector_norm` waits for a complex
//! L2 fold. `matrix_norm` is a declared gap too: its `±2` and `'nuc'` orders
//! need `svdvals`.

use crate::device::DeviceCuda;
use crate::kernels::reduce_unary::ReduceAcc;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::traits_def::{NormOrd, VectorNormAPI, VectorNormArgs};

/// n-dim `vector_norm` on the BLAS devices: `|x|` reduced over the requested
/// axes, real-typed.
///
/// `None` resolves to the `2`-norm; `'fro'`/`'nuc'` are rejected. The axes
/// are validated before the empty-input short-circuit, so a bad axis errors
/// on an empty input too.
///
/// Crate-internal: the `ReduceAcc` bound names the kernel's accumulator
/// trait, so the public surface of this entry is the [`VectorNormAPI`] impls
/// below.
pub(crate) fn blas_impl_vector_norm_f<T>(
    a: TensorView<'_, T, DeviceCuda, IxD>,
    ord: NormOrd,
    axes: AxesIndex<isize>,
    keepdims: bool,
) -> Result<Tensor<T::Real, DeviceCuda, IxD>>
where
    T: CudaBlasFloat<Real = T> + ReduceAcc + num::Float,
{
    let ord = ord.resolve_vector()?;
    let device = a.device().clone();

    // validate the axes up front, so a bad axis errors even when the empty-input
    // short-circuit below would otherwise swallow it
    let ndim = a.ndim();
    let axes_norm = match &axes {
        AxesIndex::None => (0..ndim as isize).collect::<Vec<_>>(),
        _ => normalize_axes_index(axes.clone(), ndim, false, true)?,
    };

    // an empty input yields an empty (or, when only a reduced axis vanished, all
    // zero) result: NumPy's `initial=0`, and `max`/`min` reject a zero-size input
    if a.shape().contains(&0) {
        let mut is_reduced = vec![false; ndim];
        for &ax in &axes_norm {
            is_reduced[ax as usize] = true;
        }
        let out_shape = is_reduced
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| (!r).then(|| a.shape()[i]).or_else(|| keepdims.then_some(1)))
            .collect::<Vec<_>>();
        let out: Tensor<T::Real, DeviceCuda, IxD> = zeros_f((out_shape, &device))?;
        return Ok(out);
    }

    match ord {
        NormOrd::Inf => max_with_args_f(abs_f(&a)?, (axes.clone(), keepdims)),
        NormOrd::NegInf => min_with_args_f(abs_f(&a)?, (axes.clone(), keepdims)),
        NormOrd::P(p) => {
            // p = 2 (the default) is the L2 reduction on the input directly; p = 1
            // a plain sum of |x|; p = 0 a count of nonzeros (`sign(|x|)` is 1
            // exactly on nonzero entries); anything else the general (sum |x|^p)^(1/p)
            if p == 2.0 {
                l2_norm_with_args_f(&a, (axes.clone(), keepdims))
            } else if p == 1.0 {
                sum_with_args_f(abs_f(&a)?, (axes.clone(), keepdims))
            } else if p == 0.0 {
                sum_with_args_f(sign_f(abs_f(&a)?)?, (axes.clone(), keepdims))
            } else {
                let abs_a = abs_f(&a)?;
                let out_of_range = || rstsr_error!(InvalidValue, "vector_norm: order {p} out of range");
                let exp = T::Real::from_f64(p).ok_or_else(out_of_range)?;
                let inv_exp = T::Real::from_f64(1.0 / p).ok_or_else(out_of_range)?;
                let t = pow_f(&abs_a, exp)?;
                let s = sum_with_args_f(&t, (axes.clone(), keepdims))?;
                pow_f(&s, inv_exp)
            }
        },
        _ => Err(rstsr_error!(InvalidValue, "vector_norm: invalid norm order")),
    }
}

#[duplicate_item(
    ImplType                          Tr                                  ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D                           ] [Tensor<T, DeviceCuda, D>        ];
)]
impl<ImplType> VectorNormAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real = T> + ReduceAcc + num::Float,
    D: DimAPI,
{
    type Out = Tensor<T::Real, DeviceCuda, IxD>;
    fn vector_norm_f(self) -> Result<Self::Out> {
        blas_impl_vector_norm_f(self.view().to_dyn(), NormOrd::None, AxesIndex::None, false)
    }
}

#[duplicate_item(
    ImplType                          Tr                                  ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D                           ] [Tensor<T, DeviceCuda, D>        ];
)]
impl<ImplType, A> VectorNormAPI<DeviceCuda> for (Tr, A)
where
    T: CudaBlasFloat<Real = T> + ReduceAcc + num::Float,
    D: DimAPI,
    A: TryInto<VectorNormArgs>,
    A::Error: Into<Error>,
{
    type Out = Tensor<T::Real, DeviceCuda, IxD>;
    fn vector_norm_f(self) -> Result<Self::Out> {
        let (a, args) = self;
        let VectorNormArgs { ord, axes, keepdims } = args.try_into().map_err(Into::into)?;
        blas_impl_vector_norm_f(a.view().to_dyn(), ord, axes, keepdims)
    }
}
