//! n-dim `solve_general` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::solve_general` (the CPU entry cannot be
//! shared: it is bound on `LapackDriverAPI`): solve `a x = b` for a stack
//! `a` of `(M, M)` matrices and right-hand side `b` of `(M, K)` matrices or
//! `(M)` vectors (the two matrix axes are the last two shape axes under a
//! row-major device, the first two under a column-major one); the batch dims
//! of `a` and `b` broadcast against each other. A rectangular `a` is
//! rejected rather than solved in the least-squares sense (the array-API
//! contract).
//!
//! An immutable `b` is solved into a freshly allocated broadcast solution; a
//! mutable `b` is solved in place when its batch fits the broadcast batch
//! (the in-place solve cannot grow), or in a contiguous work buffer written
//! back by `clone_to_mut` at the call site.
//!
//! The solve is the composed `?GESV` pair in `driver_impl/cusolver/solve/`;
//! a singular `a` fails the slice (NaN-filled and recorded, or raised under
//! the `linalg_check_info` flag).
//!
//! See also [`solve_symmetric`](super::solve_symmetric) and
//! [`solve_triangular`](super::solve_triangular).

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{solve_plan, solve_stack_enumerated_f};
use rstsr_linalg_traits::traits_def::SolveGeneralAPI;

/// n-dim `solve_general`: solve `a x = b` for a stack `a` of `(M, M)` matrices
/// and right-hand side `b` of `(M, K)` matrices or `(M)` vectors (the two
/// matrix axes are the last two shape axes under a row-major device, the
/// first two under a column-major one); the batch dims of `a` and `b`
/// broadcast against each other. A rectangular `a` is rejected rather than
/// solved in the least-squares sense (the array-API contract).
///
/// An immutable `b` is solved into a freshly allocated broadcast solution; a
/// mutable `b` is solved in place when its batch fits the broadcast batch
/// (the in-place solve cannot grow), or in a contiguous work buffer written
/// back by `clone_to_mut` at the call site.
pub fn blas_impl_solve_general_f<'b, T>(
    a: TensorView<'_, T, DeviceCuda, IxD>,
    b: TensorReference<'b, T, DeviceCuda, IxD>,
) -> Result<TensorMutable<'b, T, DeviceCuda, IxD>>
where
    T: CudaBlasFloat + CusolverScalar,
{
    let order = a.device().default_order();
    let plan = solve_plan(a.shape(), b.shape(), order, "solve_general")?;
    solve_stack_enumerated_f(a, b, &plan, order, |i, a_slice, b_slice| {
        let result = with_slice_index(i, || ref_impl_solve_general_f(a_slice.into(), b_slice.into()))?;
        result.clone_to_mut();
        Ok(())
    })
}

#[duplicate_item(
    ImplType                                                            TrA                                 TrB                               ;
   [T, DA, DB, Ra: DataAPI<Data = CudaBuffer<T>>, Rb: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<Ra, T, DeviceCuda, DA>] [&TensorAny<Rb, T, DeviceCuda, DB>];
   [T, DA, DB, R: DataAPI<Data = CudaBuffer<T>>                             ] [&TensorAny<R, T, DeviceCuda, DA> ] [TensorView<'_, T, DeviceCuda, DB>];
   [T, DA, DB, R: DataAPI<Data = CudaBuffer<T>>                             ] [TensorView<'_, T, DeviceCuda, DA>] [&TensorAny<R, T, DeviceCuda, DB> ];
   [T, DA, DB,                                                       ] [TensorView<'_, T, DeviceCuda, DA>] [TensorView<'_, T, DeviceCuda, DB>];
)]
impl<ImplType> SolveGeneralAPI<DeviceCuda> for (TrA, TrB)
where
    T: CudaBlasFloat + CusolverScalar,
    DA: DimAPI,
    DB: DimAPI,
{
    type Out = Tensor<T, DeviceCuda, IxD>;
    fn solve_general_f(self) -> Result<Self::Out> {
        let (a, b) = self;
        let a_view = a.view();
        let a_dyn = a_view.to_dyn();
        let b_view = b.view();
        let b_dyn = b_view.to_dyn();
        Ok(blas_impl_solve_general_f(a_dyn, b_dyn.into())?.into_owned())
    }
}

#[duplicate_item(
    ImplType                                   TrA                                 TrB                              ;
   ['b, T, DA, DB, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, DA> ] [TensorMut<'b, T, DeviceCuda, DB>];
   ['b, T, DA, DB,                          ] [TensorView<'_, T, DeviceCuda, DA>] [TensorMut<'b, T, DeviceCuda, DB>];
   [    T, DA, DB, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, DA> ] [Tensor<T, DeviceCuda, DB>       ];
   [    T, DA, DB,                          ] [TensorView<'_, T, DeviceCuda, DA>] [Tensor<T, DeviceCuda, DB>       ];
)]
impl<ImplType> SolveGeneralAPI<DeviceCuda> for (TrA, TrB)
where
    T: CudaBlasFloat + CusolverScalar,
    DA: DimAPI,
    DB: DimAPI,
{
    type Out = TrB;
    fn solve_general_f(self) -> Result<Self::Out> {
        let (a, mut b) = self;
        let a_view = a.view();
        let a_dyn = a_view.to_dyn();
        let b_ref = b.view_mut().into_dim::<IxD>();
        let result = blas_impl_solve_general_f(a_dyn, b_ref.into())?;
        result.clone_to_mut();
        Ok(b)
    }
}

#[duplicate_item(
    ImplType        TrA                                TrB                              ;
   ['b, T, DA, DB] [TensorMut<'_, T, DeviceCuda, DA>] [TensorMut<'b, T, DeviceCuda, DB>];
   [    T, DA, DB] [TensorMut<'_, T, DeviceCuda, DA>] [Tensor<T, DeviceCuda, DB>       ];
   ['b, T, DA, DB] [Tensor<T, DeviceCuda, DA>       ] [TensorMut<'b, T, DeviceCuda, DB>];
   [    T, DA, DB] [Tensor<T, DeviceCuda, DA>       ] [Tensor<T, DeviceCuda, DB>       ];
)]
impl<ImplType> SolveGeneralAPI<DeviceCuda> for (TrA, TrB)
where
    T: CudaBlasFloat + CusolverScalar,
    DA: DimAPI,
    DB: DimAPI,
{
    type Out = TrB;
    fn solve_general_f(self) -> Result<Self::Out> {
        let (a, mut b) = self;
        let a_view = a.view();
        let a_dyn = a_view.to_dyn();
        let b_ref = b.view_mut().into_dim::<IxD>();
        let result = blas_impl_solve_general_f(a_dyn, b_ref.into())?;
        result.clone_to_mut();
        Ok(b)
    }
}
