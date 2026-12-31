//! n-dim `lstsq` on the CUDA device: the twin of
//! `rstsr_linalg_traits::blas_impl::lstsq`, composing the thin `GESVD` seam with
//! the device matmul.
//!
//! See *The `lstsq` composite route* in the [linalg documentation](crate::linalg)
//! for the authoritative normal-range contract, cutoff/guard rules, ownership
//! and synchronization behavior, and the declared deviations.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernels::reduce_unary::ReduceAcc;
use crate::linalg::lapack_svd::gesvd::CusolverGesvdDriverAPI;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::linalg::util::stack_for_each_ref;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use num::{Float, FromPrimitive};
use rstsr_blas_traits::lapack_lstsq::GELSD_;
use rstsr_linalg_traits::stack::{lstsq_plan, stack_slice_at, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{LstsqAPI, LstsqResult};

/// Device entry for n-dim `lstsq`: the least-squares solution of every matrix
/// slice of the stack, the twin of `rstsr_linalg_traits::blas_impl::lstsq`.
/// The two matrix axes of `a` are the last two shape axes under a row-major
/// device and the first two under a column-major one; the rest is the batch.
///
/// # Shapes
///
/// - `a`: `(batch, M, N)`; `b`: `(batch_b, M, K)` or the vector form `(batch_b, M)`, broadcast
///   against `batch`.
/// - `x`: `(batch, N, K)` or `(batch, N)`; `s`: `(batch, min(M, N))`; `rank`: `(batch)`;
///   `residuals`: `(batch, K)` or `(batch)`.
/// - Zero-size slices synthesize the CPU GELSD shapes without a GESVD call.
///
/// # Policy
///
/// `rcond` follows reference LAPACK `?LALSD` (`None` is `eps * max(M, N)`;
/// `<= 0` or `>= 1` clamps to `eps`), and the rank is the strict descending
/// prefix of `s`. `residuals` follow the CPU/SciPy contract. A tall
/// matching-order owned or mutable `a` is consumed in place; every other `a`
/// and `b` is only read. See *The `lstsq` composite route* in the
/// [linalg documentation](crate::linalg) for the normal-range band, the guarded
/// `S` path, the one host read of `S` per non-zero slice, and the remaining
/// device ownership and synchronization rules.
///
/// Crate-internal: the `ReduceAcc` bound names the kernel's accumulator trait,
/// so the public surface of this entry is the [`LstsqAPI`] impls below.
#[allow(clippy::type_complexity)]
pub(crate) fn blas_impl_lstsq_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    b: TensorReference<'_, T, DeviceCuda, IxD>,
    rcond: Option<T::Real>,
) -> Result<
    LstsqResult<
        Tensor<T, DeviceCuda, IxD>,
        Tensor<T::Real, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<T::Real, DeviceCuda, IxD>,
    >,
>
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: FromPrimitive + CudaBlasFloat + ReduceAcc + Float,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    let device = a.device().clone();
    rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch, "lstsq: a and b are on different devices")?;
    let order = device.default_order();
    let plan = lstsq_plan(a.shape(), b.shape(), order, "lstsq")?;

    let rcond = rcond.unwrap_or_else(|| {
        let maxmn = T::Real::from_usize(plan.m.max(plan.n)).unwrap();
        maxmn * T::Real::epsilon()
    });
    if <T::Real as Float>::is_nan(rcond) {
        return Err(rstsr_error!(InvalidValue, "lstsq: rcond must not be NaN"));
    }

    // consume `a` in place per slice when its batch already matches the
    // broadcast plan; a broadcast view cannot be destroyed
    let a_shape = plan.a_shape(order);
    let a_src = if a.shape() == a_shape.as_slice() { a } else { TensorReference::from(a.broadcast_to(a_shape)) };
    let b_bcast = b.broadcast_to(plan.b_shape(order));

    let mut x: Tensor<T, DeviceCuda, IxD> = zeros_f((plan.x_shape(order), &device))?;
    let mut s: Tensor<T::Real, DeviceCuda, IxD> = zeros_f((plan.s_shape(order), &device))?;
    let mut rank: Tensor<usize, DeviceCuda, IxD> = zeros_f((plan.rank_shape(), &device))?;
    let mut residuals: Tensor<T::Real, DeviceCuda, IxD> = zeros_f((plan.residual_shape(order), &device))?;

    let a_stack = StackLayout::new(a_src.layout(), 2, order)?;
    let b_stack = StackLayout::new(b_bcast.layout(), if plan.is_vec { 1 } else { 2 }, order)?;
    let x_stack = StackLayout::new(x.layout(), if plan.is_vec { 1 } else { 2 }, order)?;
    let s_stack = StackLayout::new(s.layout(), 1, order)?;
    let rank_stack = StackLayout::new(rank.layout(), 0, order)?;
    let res_stack = StackLayout::new(residuals.layout(), if plan.is_vec { 0 } else { 1 }, order)?;

    stack_for_each_ref(a_src, &a_stack, |i, a_slice| -> Result<()> {
        // per-slice device-order scratch, discarded without write-back
        let mut a_work = overwritable_convert_with_order(a_slice, order)?;
        let a_i = TensorReference::from(a_work.view_mut());
        let b_i = stack_slice_at(b_bcast.view(), &b_stack, i)?;
        let b_i = if plan.is_vec { b_i.i((.., None)).into_dim::<Ix2>() } else { b_i.into_dim::<Ix2>() };
        let lstsq_args = GELSD_ { a: a_i, b: TensorReference::from(b_i), rcond };
        let (x_i, s_i, rank_i, res_i) = with_slice_index(i, || ref_impl_lstsq_f(lstsq_args))?;

        let x_slice = stack_slice_at_mut(x.view_mut(), &x_stack, i)?;
        if plan.is_vec {
            x_slice.into_dim::<Ix1>().assign_f(x_i.i((.., 0)))?;
        } else {
            x_slice.into_dim::<Ix2>().assign_f(x_i)?;
        }
        let mut s_slice = stack_slice_at_mut(s.view_mut(), &s_stack, i)?.into_dim::<Ix1>();
        s_slice.assign_f(s_i)?;
        let mut rank_slice = stack_slice_at_mut(rank.view_mut(), &rank_stack, i)?;
        rank_slice.fill_f(rank_i)?;

        if plan.is_vec {
            if plan.m > plan.n {
                let mut res_slice = stack_slice_at_mut(residuals.view_mut(), &res_stack, i)?;
                match res_i {
                    Some(res_i) => res_slice.assign_f(res_i.i(0))?,
                    None => res_slice.fill_f(T::Real::nan())?,
                };
            }
        } else {
            let mut res_slice = stack_slice_at_mut(residuals.view_mut(), &res_stack, i)?.into_dim::<Ix1>();
            match res_i {
                Some(res_i) => res_slice.assign_f(res_i)?,
                None => res_slice.fill_f(T::Real::nan())?,
            }
        }
        Ok(())
    })?;
    Ok(LstsqResult { x, residuals, rank, s })
}

/* #region full-args */

#[duplicate_item(
    ImplTypes                                                            ToRefA                                   Tr1                                  Tr2;
   [T, D1, D2, R1: DataAPI<Data = CudaBuffer<T>>, R2: DataAPI<Data = CudaBuffer<T>>,]  [a.view().to_dyn().into()]               [&TensorAny<R1, T, DeviceCuda, D1>]  [&TensorAny<R2, T, DeviceCuda, D2>];
   [T, D1, D2, R1: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view().to_dyn().into()]               [&TensorAny<R1, T, DeviceCuda, D1>]  [TensorView<'_, T, DeviceCuda, D2>];
   [T, D1, D2, R1: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view().to_dyn().into()]               [&TensorAny<R1, T, DeviceCuda, D1>]  [TensorMut<'_, T, DeviceCuda, D2>];
   [T, D1, D2, R1: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view().to_dyn().into()]               [&TensorAny<R1, T, DeviceCuda, D1>]  [Tensor<T, DeviceCuda, D2>];
   [T, D1, D2, R2: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view().to_dyn().into()]               [TensorView<'_, T, DeviceCuda, D1>]  [&TensorAny<R2, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view().to_dyn().into()]               [TensorView<'_, T, DeviceCuda, D1>]  [TensorView<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view().to_dyn().into()]               [TensorView<'_, T, DeviceCuda, D1>]  [TensorMut<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view().to_dyn().into()]               [TensorView<'_, T, DeviceCuda, D1>]  [Tensor<T, DeviceCuda, D2>];
   [T, D1, D2, R2: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view_mut().into_dim::<IxD>().into()]  [TensorMut<'_, T, DeviceCuda, D1>]   [&TensorAny<R2, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [TensorMut<'_, T, DeviceCuda, D1>]   [TensorView<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [TensorMut<'_, T, DeviceCuda, D1>]   [TensorMut<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [TensorMut<'_, T, DeviceCuda, D1>]   [Tensor<T, DeviceCuda, D2>];
   [T, D1, D2, R2: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view_mut().into_dim::<IxD>().into()]  [Tensor<T, DeviceCuda, D1>]          [&TensorAny<R2, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [Tensor<T, DeviceCuda, D1>]          [TensorView<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [Tensor<T, DeviceCuda, D1>]          [TensorMut<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [Tensor<T, DeviceCuda, D1>]          [Tensor<T, DeviceCuda, D2>];
)]
impl<ImplTypes> LstsqAPI<DeviceCuda> for (Tr1, Tr2)
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: FromPrimitive + CudaBlasFloat + ReduceAcc + Float,
    D1: DimAPI,
    D2: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = LstsqResult<
        Tensor<T, DeviceCuda, IxD>,
        Tensor<T::Real, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<T::Real, DeviceCuda, IxD>,
    >;
    #[allow(unused_mut)]
    fn lstsq_f(self) -> Result<Self::Out> {
        let (mut a, b) = self;
        blas_impl_lstsq_f(ToRefA, b.view().to_dyn().into(), None)
    }
}

#[duplicate_item(
    ImplTypes                                                            ToRefA                                   Tr1                                  Tr2;
   [T, D1, D2, R1: DataAPI<Data = CudaBuffer<T>>, R2: DataAPI<Data = CudaBuffer<T>>,]  [a.view().to_dyn().into()]               [&TensorAny<R1, T, DeviceCuda, D1>]  [&TensorAny<R2, T, DeviceCuda, D2>];
   [T, D1, D2, R1: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view().to_dyn().into()]               [&TensorAny<R1, T, DeviceCuda, D1>]  [TensorView<'_, T, DeviceCuda, D2>];
   [T, D1, D2, R1: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view().to_dyn().into()]               [&TensorAny<R1, T, DeviceCuda, D1>]  [TensorMut<'_, T, DeviceCuda, D2>];
   [T, D1, D2, R1: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view().to_dyn().into()]               [&TensorAny<R1, T, DeviceCuda, D1>]  [Tensor<T, DeviceCuda, D2>];
   [T, D1, D2, R2: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view().to_dyn().into()]               [TensorView<'_, T, DeviceCuda, D1>]  [&TensorAny<R2, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view().to_dyn().into()]               [TensorView<'_, T, DeviceCuda, D1>]  [TensorView<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view().to_dyn().into()]               [TensorView<'_, T, DeviceCuda, D1>]  [TensorMut<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view().to_dyn().into()]               [TensorView<'_, T, DeviceCuda, D1>]  [Tensor<T, DeviceCuda, D2>];
   [T, D1, D2, R2: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view_mut().into_dim::<IxD>().into()]  [TensorMut<'_, T, DeviceCuda, D1>]   [&TensorAny<R2, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [TensorMut<'_, T, DeviceCuda, D1>]   [TensorView<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [TensorMut<'_, T, DeviceCuda, D1>]   [TensorMut<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [TensorMut<'_, T, DeviceCuda, D1>]   [Tensor<T, DeviceCuda, D2>];
   [T, D1, D2, R2: DataAPI<Data = CudaBuffer<T>>,                            ]  [a.view_mut().into_dim::<IxD>().into()]  [Tensor<T, DeviceCuda, D1>]          [&TensorAny<R2, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [Tensor<T, DeviceCuda, D1>]          [TensorView<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [Tensor<T, DeviceCuda, D1>]          [TensorMut<'_, T, DeviceCuda, D2>];
   [T, D1, D2,                                                        ]  [a.view_mut().into_dim::<IxD>().into()]  [Tensor<T, DeviceCuda, D1>]          [Tensor<T, DeviceCuda, D2>];
)]
impl<ImplTypes> LstsqAPI<DeviceCuda> for (Tr1, Tr2, T::Real)
where
    T: CudaBlasFloat<Real: CudaDType>,
    T::Real: FromPrimitive + CudaBlasFloat + ReduceAcc + Float,
    D1: DimAPI,
    D2: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = LstsqResult<
        Tensor<T, DeviceCuda, IxD>,
        Tensor<T::Real, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<T::Real, DeviceCuda, IxD>,
    >;
    #[allow(unused_mut)]
    fn lstsq_f(self) -> Result<Self::Out> {
        let (mut a, b, rcond) = self;
        blas_impl_lstsq_f(ToRefA, b.view().to_dyn().into(), Some(rcond))
    }
}

/* #endregion */
