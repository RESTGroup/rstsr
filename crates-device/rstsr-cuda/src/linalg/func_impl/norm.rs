//! n-dim `matrix_norm` and `vector_norm` on the CUDA device, line-for-line
//! twins of `rstsr_linalg_traits::blas_impl::norm` (the CPU entries cannot be
//! shared: they are bound on `LapackDriverAPI`).
//!
//! `None` resolves to the `2`-norm; `'fro'`/`'nuc'` are rejected. The axes
//! are validated before the empty-input short-circuit, so a bad axis errors
//! on an empty input too. The reduction is the device's own (`sum`, `max`,
//! `min`, `pow` and the fused L2 norm), and the result is real-typed.
//!
//! A normed region with a zero-size dimension yields `0`.
//!
//! Complex input is served: an `ord` that reduces `|x|` absorbs in the real
//! type, the fused L2 fold squares the magnitude into a real accumulator
//! (`OpL2NormAPI` is `TOut = T::Real`), and `'nuc'`/`±2` consume the real
//! singular values. The entries are bound on `CudaBlasFloat` with
//! `T::Real: ReduceAcc`, not on `Real = T`.

use crate::device::DeviceCuda;
use crate::kernels::reduce_unary::ReduceAcc;
use crate::linalg::lapack_svd::gesvd::CusolverGesvdDriverAPI;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use num::FromPrimitive;
use rstsr_linalg_traits::stack::{stack_shape, stack_split_shape};
use rstsr_linalg_traits::traits_def::{MatrixNormAPI, MatrixNormArgs, NormOrd, VectorNormAPI, VectorNormArgs};

use super::svdvals::blas_impl_svdvals_f;

/// Output shape of a matrix norm: the batch shape, with the two matrix axes
/// re-inserted as singletons under `keepdims` (trailing under `RowMajor`,
/// leading under `ColMajor`).
fn matrix_out_shape(batch_shape: &[usize], order: FlagOrder, keepdims: bool) -> Vec<usize> {
    if keepdims {
        stack_shape(batch_shape, &[1, 1], order)
    } else {
        batch_shape.to_vec()
    }
}

/// n-dim `matrix_norm` on the CUDA device: one norm per matrix slice of the
/// stack, real-typed and batch-shaped.
///
/// The matrix axes are the last two shape axes under a row-major device and
/// the first two under a column-major one; the rest is the batch. The order
/// resolution (`None` -> `'fro'`, only `±1`/`±2` numerically) happens before
/// the empty-input short-circuit, so an invalid order errors on an empty
/// input too. The SVD-based orders run GESVD without `U`/`Vᵀ`.
///
/// Crate-internal: the `ReduceAcc` bound names the kernel's accumulator
/// trait, so the public surface of this entry is the [`MatrixNormAPI`] impls
/// below.
pub(crate) fn blas_impl_matrix_norm_f<T>(
    a: TensorView<'_, T, DeviceCuda, IxD>,
    ord: NormOrd,
    keepdims: bool,
) -> Result<Tensor<T::Real, DeviceCuda, IxD>>
where
    T: CudaBlasFloat,
    // The real operand of every intermediate reduction: `CudaBlasFloat` is the bundle that
    // satisfies `abs_f`/`sign_f`/`pow_f`, `ReduceAcc` the fold, `Float` the ordered rows.
    T::Real: CudaBlasFloat + ReduceAcc + num::Float,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    let ord = ord.resolve_matrix()?;
    let device = a.device().clone();
    // the device's reduce kernel contracts one contiguous block: a tensor strided
    // in both orders is materialized first (declared deviation; the CPU reduces in
    // place)
    let owned;
    let a = if a.layout().c_contig() || a.layout().f_contig() {
        a
    } else {
        owned = to_contig_f(&a, device.default_order())?.into_owned();
        owned.view().into_dyn()
    };
    let order = device.default_order();
    let (batch_shape, inner) = stack_split_shape(a.shape(), 2, order)?;
    let [m, n] = [inner[0], inner[1]];

    // an empty input yields an empty (or, when only a matrix axis vanished, all
    // zero) result: NumPy's `initial=0`, and `max`/`min` reject a zero-size input
    if m == 0 || n == 0 || batch_shape.contains(&0) {
        let out: Tensor<T::Real, DeviceCuda, IxD> =
            zeros_f((matrix_out_shape(&batch_shape, order, keepdims), &device))?;
        return Ok(out);
    }

    // matrix axis indices, and the surviving axis after the first reduction
    let (row_ax, col_ax, after_row, after_col, k_ax): (isize, isize, isize, isize, isize) = match order {
        RowMajor => (-2, -1, -1, -1, -1),
        ColMajor => (0, 1, 0, 0, 0),
    };

    let reduced: Tensor<T::Real, DeviceCuda, IxD> = match ord {
        // `l2_norm` on the (possibly complex) matrix already computes
        // `sqrt(sum |x|^2)`, so no `abs` copy is needed
        NormOrd::Fro => l2_norm_with_args_f(&a, ([row_ax, col_ax], false))?,
        NormOrd::Nuc => sum_with_args_f(blas_impl_svdvals_f(a.into())?, (k_ax, false))?,
        NormOrd::Inf => {
            let t = sum_with_args_f(abs_f(&a)?, (col_ax, false))?;
            max_with_args_f(&t, (after_col, false))?
        },
        NormOrd::NegInf => {
            let t = sum_with_args_f(abs_f(&a)?, (col_ax, false))?;
            min_with_args_f(&t, (after_col, false))?
        },
        // the numeric orders a matrix has a norm for: ±1 (abs -> sum -> max/min)
        // and ±2 (largest/smallest singular value); `resolve_matrix` fixed the set
        NormOrd::P(p) => {
            if p == 1.0 {
                let t = sum_with_args_f(abs_f(&a)?, (row_ax, false))?;
                max_with_args_f(&t, (after_row, false))?
            } else if p == -1.0 {
                let t = sum_with_args_f(abs_f(&a)?, (row_ax, false))?;
                min_with_args_f(&t, (after_row, false))?
            } else if p == 2.0 {
                max_with_args_f(blas_impl_svdvals_f(a.into())?, (k_ax, false))?
            } else if p == -2.0 {
                min_with_args_f(blas_impl_svdvals_f(a.into())?, (k_ax, false))?
            } else {
                return Err(rstsr_error!(InvalidValue, "matrix_norm: invalid norm order"));
            }
        },
        _ => return Err(rstsr_error!(InvalidValue, "matrix_norm: invalid norm order")),
    };

    if keepdims {
        let shape = matrix_out_shape(&batch_shape, order, true).into_iter().map(|v| v as isize).collect::<Vec<_>>();
        Ok(reduced.into_shape_f(shape)?)
    } else {
        Ok(reduced)
    }
}

#[duplicate_item(
    ImplType                          Tr                                  ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D                           ] [Tensor<T, DeviceCuda, D>        ];
)]
impl<ImplType> MatrixNormAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat,
    T::Real: CudaBlasFloat + ReduceAcc + num::Float,
    D: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = Tensor<T::Real, DeviceCuda, IxD>;
    fn matrix_norm_f(self) -> Result<Self::Out> {
        blas_impl_matrix_norm_f(self.view().to_dyn(), NormOrd::None, false)
    }
}

#[duplicate_item(
    ImplType                          Tr                                  ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D                           ] [Tensor<T, DeviceCuda, D>        ];
)]
impl<ImplType, A> MatrixNormAPI<DeviceCuda> for (Tr, A)
where
    T: CudaBlasFloat,
    T::Real: CudaBlasFloat + ReduceAcc + num::Float,
    D: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
    A: TryInto<MatrixNormArgs>,
    A::Error: Into<Error>,
{
    type Out = Tensor<T::Real, DeviceCuda, IxD>;
    fn matrix_norm_f(self) -> Result<Self::Out> {
        let (a, args) = self;
        let MatrixNormArgs { ord, keepdims } = args.try_into().map_err(Into::into)?;
        blas_impl_matrix_norm_f(a.view().to_dyn(), ord, keepdims)
    }
}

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
    T: CudaBlasFloat,
    T::Real: CudaBlasFloat + ReduceAcc + num::Float,
{
    let ord = ord.resolve_vector()?;
    let device = a.device().clone();
    // the device's reduce kernel contracts one contiguous block: a tensor strided
    // in both orders is materialized first (declared deviation; the CPU reduces in
    // place)
    let owned;
    let a = if a.layout().c_contig() || a.layout().f_contig() {
        a
    } else {
        owned = to_contig_f(&a, device.default_order())?.into_owned();
        owned.view().into_dyn()
    };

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
    T: CudaBlasFloat,
    T::Real: CudaBlasFloat + ReduceAcc + num::Float,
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
    T: CudaBlasFloat,
    T::Real: CudaBlasFloat + ReduceAcc + num::Float,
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
