//! n-dim `solve_triangular` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::solve_triangular` (the CPU entry cannot be
//! shared: it is bound on `LapackDriverAPI`).

use crate::device::DeviceCuda;
use crate::driver_impl::cublas::blas3::trsm::CublasTrsmScalar;
use crate::linalg::ref_impl_blas::*;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{solve_plan, solve_stack_f};
use rstsr_linalg_traits::traits_def::SolveTriangularAPI;

/// n-dim `solve_triangular`: solve `a x = b` for a triangular stack `a` of
/// `(M, M)` matrices and right-hand side `b` of `(M, K)` matrices or `(M)`
/// vectors (the two matrix axes are the last two shape axes under a row-major
/// device, the first two under a column-major one); the batch dims of `a` and
/// `b` broadcast against each other.
///
/// An immutable `b` is solved into a freshly allocated broadcast solution; a
/// mutable `b` is solved in place when its batch fits the broadcast batch
/// (the in-place solve cannot grow), or in a contiguous work buffer written
/// back by `clone_to_mut` at the call site.
pub fn blas_impl_solve_triangular_f<'b, T>(
    a: TensorView<'_, T, DeviceCuda, IxD>,
    b: TensorReference<'b, T, DeviceCuda, IxD>,
    uplo: Option<FlagUpLo>,
) -> Result<TensorMutable<'b, T, DeviceCuda, IxD>>
where
    T: CublasTrsmScalar,
{
    let order = a.device().default_order();
    let plan = solve_plan(a.shape(), b.shape(), order, "solve_triangular")?;
    solve_stack_f(a, b, &plan, order, |a_slice, b_slice| {
        let result = ref_impl_solve_triangular_f(a_slice.into(), b_slice.into(), uplo)?;
        result.clone_to_mut();
        Ok(())
    })
}

/* #region full-args */

#[duplicate_item(
    ImplType                                                            TrA                               TrB                              ;
    [T, DA, DB, Ra: DataAPI<Data = CudaBuffer<T>>, Rb: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<Ra, T, DeviceCuda, DA>] [&TensorAny<Rb, T, DeviceCuda, DB>];
    [T, DA, DB, R: DataAPI<Data = CudaBuffer<T>>                             ] [&TensorAny<R, T, DeviceCuda, DA> ] [TensorView<'_, T, DeviceCuda, DB>];
    [T, DA, DB, R: DataAPI<Data = CudaBuffer<T>>                             ] [TensorView<'_, T, DeviceCuda, DA>] [&TensorAny<R, T, DeviceCuda, DB> ];
    [T, DA, DB,                                                       ] [TensorView<'_, T, DeviceCuda, DA>] [TensorView<'_, T, DeviceCuda, DB>];
)]
impl<ImplType> SolveTriangularAPI<DeviceCuda> for (TrA, TrB, Option<FlagUpLo>)
where
    T: CublasTrsmScalar,
    DA: DimAPI,
    DB: DimAPI,
{
    type Out = Tensor<T, DeviceCuda, IxD>;
    fn solve_triangular_f(self) -> Result<Self::Out> {
        let (a, b, uplo) = self;
        let a_view = a.view();
        let a_dyn = a_view.to_dyn();
        let b_view = b.view();
        let b_dyn = b_view.to_dyn();
        Ok(blas_impl_solve_triangular_f(a_dyn, b_dyn.into(), uplo)?.into_owned())
    }
}

#[duplicate_item(
    ImplType                                   TrA                              TrB                            ;
    ['b, T, DA, DB, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, DA> ] [TensorMut<'b, T, DeviceCuda, DB>];
    ['b, T, DA, DB,                          ] [TensorView<'_, T, DeviceCuda, DA>] [TensorMut<'b, T, DeviceCuda, DB>];
    [    T, DA, DB, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, DA> ] [Tensor<T, DeviceCuda, DB>       ];
    [    T, DA, DB,                          ] [TensorView<'_, T, DeviceCuda, DA>] [Tensor<T, DeviceCuda, DB>       ];
)]
impl<ImplType> SolveTriangularAPI<DeviceCuda> for (TrA, TrB, Option<FlagUpLo>)
where
    T: CublasTrsmScalar,
    DA: DimAPI,
    DB: DimAPI,
{
    type Out = TrB;
    fn solve_triangular_f(self) -> Result<Self::Out> {
        let (a, mut b, uplo) = self;
        let a_view = a.view();
        let a_dyn = a_view.to_dyn();
        let b_ref = b.view_mut().into_dim::<IxD>();
        let result = blas_impl_solve_triangular_f(a_dyn, b_ref.into(), uplo)?;
        result.clone_to_mut();
        Ok(b)
    }
}

/* #endregion */

/* #region sub-args */

#[duplicate_item(
    ImplStruct             args_tuple     internal_tuple     ;
    [(TrA, TrB, FlagUpLo)] [(a, b, uplo)] [(a, b, Some(uplo))];
    [(TrA, TrB,         )] [(a, b,     )] [(a, b, None      )];
)]
impl<TrA, TrB> SolveTriangularAPI<DeviceCuda> for ImplStruct
where
    (TrA, TrB, Option<FlagUpLo>): SolveTriangularAPI<DeviceCuda>,
{
    type Out = <(TrA, TrB, Option<FlagUpLo>) as SolveTriangularAPI<DeviceCuda>>::Out;
    fn solve_triangular_f(self) -> Result<Self::Out> {
        let args_tuple = self;
        SolveTriangularAPI::<DeviceCuda>::solve_triangular_f(internal_tuple)
    }
}

/* #endregion */

#[duplicate_item(
    ImplType        TrA                               TrB                             ;
    ['b, T, DA, DB] [TensorMut<'_, T, DeviceCuda, DA>] [TensorMut<'b, T, DeviceCuda, DB>];
    [    T, DA, DB] [TensorMut<'_, T, DeviceCuda, DA>] [Tensor<T, DeviceCuda, DB>       ];
    ['b, T, DA, DB] [Tensor<T, DeviceCuda, DA>       ] [TensorMut<'b, T, DeviceCuda, DB>];
    [    T, DA, DB] [Tensor<T, DeviceCuda, DA>       ] [Tensor<T, DeviceCuda, DB>       ];
)]
impl<ImplType> SolveTriangularAPI<DeviceCuda> for (TrA, TrB, Option<FlagUpLo>)
where
    T: CublasTrsmScalar,
    DA: DimAPI,
    DB: DimAPI,
{
    type Out = TrB;
    fn solve_triangular_f(self) -> Result<Self::Out> {
        let (a, mut b, uplo) = self;
        let a_view = a.view();
        let a_dyn = a_view.to_dyn();
        let b_ref = b.view_mut().into_dim::<IxD>();
        let result = blas_impl_solve_triangular_f(a_dyn, b_ref.into(), uplo)?;
        result.clone_to_mut();
        Ok(b)
    }
}
