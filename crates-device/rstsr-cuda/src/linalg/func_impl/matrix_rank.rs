//! n-dim `matrix_rank` on the CUDA device (the array-API
//! `linalg.matrix_rank`): the rank of every matrix slice of the stack, from
//! its singular values (`?GESVD` without `U`/`Vᵀ`, see [`svdvals`](super::svdvals)).
//!
//! A line-for-line twin of `rstsr_linalg_traits::blas_impl::matrix_rank` (the
//! CPU entry cannot be shared: it is bound on `LapackDriverAPI`); the bodies
//! differ only per the device substitution table (`DeviceBLAS` -> `DeviceCuda`,
//! `LapackDriverAPI` -> the GESVD driver seam, the CPU buffer -> `CudaBuffer`),
//! except for the count below.
//!
//! The device has no `bool` reduction (`ReduceAcc` covers `f32`/`f64` only), so
//! the singular-value mask is folded on the host: one read of the mask, then
//! one scalar fill per matrix. Declared deviation; the CPU sums the mask on
//! the device.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::{CudaArith, CudaCmp, CudaDType};
use crate::kernels::reduce_unary::ReduceAcc;
use crate::linalg::lapack_svd::gesvd::CusolverGesvdDriverAPI;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use num::Float;
use num::FromPrimitive;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at_mut, stack_split_shape, StackLayout};
use rstsr_linalg_traits::traits_def::{MatrixRankAPI, MatrixRankRtol};

use super::svdvals::blas_impl_svdvals_f;

/// Device-facing entry of the n-dim `matrix_rank`; see the CPU twin for the
/// shapes and the validation policy.
///
/// Crate-internal: the `ReduceAcc` bound names the kernel's accumulator trait,
/// so the public surface of this entry is the [`MatrixRankAPI`] impls below.
pub(crate) fn blas_impl_matrix_rank_f<T>(
    a: TensorView<'_, T, DeviceCuda, IxD>,
    rtol: MatrixRankRtol<T::Real, DeviceCuda>,
) -> Result<Tensor<usize, DeviceCuda, IxD>>
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: CudaArith + CudaCmp + ReduceAcc,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let (batch_shape, inner) = stack_split_shape(a.shape(), 2, order)?;
    let [m, n] = [inner[0], inner[1]];

    // validate `rtol` up front, before the empty-input short-circuit below (and
    // the SVD) can skip it: a bad tolerance errors on an empty input too
    if let MatrixRankRtol::Array(t) = &rtol {
        rstsr_assert!(t.device().same_device(&device), DeviceMismatch, "matrix_rank: rtol is on a different device")?;
        let shape = broadcast_shapes_f(&[t.shape().to_vec(), batch_shape.clone()], order)?;
        rstsr_assert_eq!(
            shape.as_slice(),
            batch_shape.as_slice(),
            InvalidLayout,
            "matrix_rank: rtol shape {:?} must broadcast to the batch shape {:?}",
            t.shape(),
            batch_shape
        )?;
    }

    // zero-size matrix axes give rank 0; an empty batch stays empty
    if m == 0 || n == 0 || batch_shape.contains(&0) {
        return zeros_f((batch_shape, &device));
    }

    // the singular-value axis: trailing under `RowMajor`, leading under `ColMajor`
    let k_ax: isize = match order {
        RowMajor => -1,
        ColMajor => 0,
    };
    let default_scale = T::Real::epsilon() * T::Real::from_usize(Ord::max(m, n)).unwrap();

    let s = blas_impl_svdvals_f(a.into())?;

    let smax = max_with_args_f(&s, (k_ax, true))?;
    // `tol` carries one tolerance per matrix, shaped like `smax` (the batch
    // axes plus a singleton on the singular-value axis)
    let tol: Tensor<T::Real, DeviceCuda, IxD> = match rtol {
        MatrixRankRtol::None => &smax * default_scale,
        MatrixRankRtol::Float(f) => &smax * f,
        MatrixRankRtol::Array(t) => {
            // broadcast the batch tolerance (validated above), then re-insert
            // the singular-value singleton
            let target = stack_shape(&batch_shape, &[1], order);
            let rb = into_broadcast_f(t.view(), batch_shape.clone())?;
            let r_exp = rb.into_shape_f(target)?;
            &smax * &r_exp
        },
    };
    let mask = greater_f(&s, &tol)?;

    // the device has no `bool` reduce: count the mask on the host, one read
    // for the whole stack (the per-matrix slices are contiguous runs of `k`)
    let s_stack = StackLayout::new(s.layout(), 1, order)?;
    let k = s_stack.inner_shape()[0];
    let mask_host: Vec<bool> = crate::transfer::d2h_full(mask.view().raw())?;
    let offsets: Vec<usize> =
        (0..s_stack.len()).map(|i| s_stack.slice_layout(i).map(|l| l.offset())).collect::<Result<_>>()?;
    let mut out: Tensor<usize, DeviceCuda, IxD> = zeros_f((batch_shape.clone(), &device))?;
    let out_stack = StackLayout::new(out.view().layout(), 0, order)?;
    for (i, offset) in offsets.iter().enumerate() {
        let count = (0..k).filter(|&j| mask_host[offset + j]).count();
        let mut slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?;
        slice.fill(count);
    }
    Ok(out)
}

#[duplicate_item(
    ImplType                          Tr                                  ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D                           ] [Tensor<T, DeviceCuda, D>        ];
)]
impl<ImplType> MatrixRankAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: CudaArith + CudaCmp + ReduceAcc,
    D: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = Tensor<usize, DeviceCuda, IxD>;
    fn matrix_rank_f(self) -> Result<Self::Out> {
        blas_impl_matrix_rank_f(self.view().to_dyn(), MatrixRankRtol::None)
    }
}

#[duplicate_item(
    ImplType                          Tr                                  ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                           ] [TensorView<'_, T, DeviceCuda, D>];
   [T, D                           ] [Tensor<T, DeviceCuda, D>        ];
)]
impl<ImplType, A> MatrixRankAPI<DeviceCuda> for (Tr, A)
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: CudaArith + CudaCmp + ReduceAcc,
    D: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
    A: TryInto<MatrixRankRtol<T::Real, DeviceCuda>>,
    A::Error: Into<Error>,
{
    type Out = Tensor<usize, DeviceCuda, IxD>;
    fn matrix_rank_f(self) -> Result<Self::Out> {
        let (a, rtol) = self;
        blas_impl_matrix_rank_f(a.view().to_dyn(), rtol.try_into().map_err(Into::into)?)
    }
}
