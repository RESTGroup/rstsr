//! n-dim `pinv` on the CUDA device: the Moore-Penrose pseudoinverse of every
//! matrix slice of the stack (`?GESVD` + the device matmul).
//!
//! A line-for-line twin of `rstsr_linalg_traits::blas_impl::pinv` (the CPU
//! entry cannot be shared: it is bound on `LapackDriverAPI`); the bodies differ
//! only per the device substitution table (`DeviceBLAS` -> `DeviceCuda`,
//! `LapackDriverAPI` -> the GESVD driver seam, the CPU buffer -> `CudaBuffer`).
//!
//! The rank of each slice is a data-dependent count of singular values: the
//! device has no `bool` reduce, so [`super::super::ref_impl_blas::ref_impl_pinv_f`]
//! folds the singular values on the host (one small read) and only the
//! products stay on the device.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::{CudaArith, CudaDType};
use crate::linalg::lapack_svd::gesvd::CusolverGesvdDriverAPI;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use num::FromPrimitive;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{PinvAPI, PinvResult};

/// Device-facing entry of the n-dim `pinv`; see the CPU twin for the shapes
/// and the input policy.
pub fn blas_impl_pinv_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    atol: Option<T::Real>,
    rtol: Option<T::Real>,
) -> Result<PinvResult<Tensor<T, DeviceCuda, IxD>>>
where
    T: CudaBlasFloat<Real: CudaDType> + CudaMatMulMode,
    T::Real: FromPrimitive + CudaArith,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    let m = inner_shape[0];
    let n = inner_shape[1];

    // a zero-size matrix axis yields a zero pinv of shape (n, m) and rank 0;
    // the SVD below would otherwise fail on an empty singular-value vector
    let mut rank = 0;
    if m == 0 || n == 0 || stack.is_empty() {
        let pinv = zeros_f((stack_shape(stack.batch_shape(), &[n, m], order), &device))?;
        return Ok(PinvResult { pinv, rank });
    }

    let mut converted = overwritable_convert_with_order(a, order)?;
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let mut pinv: Tensor<T, DeviceCuda, IxD> = zeros_f((stack_shape(stack.batch_shape(), &[n, m], order), &device))?;
    let pinv_stack = StackLayout::new(pinv.layout(), 2, order)?;

    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        let result = with_slice_index(i, || ref_impl_pinv_f(slice.view(), atol, rtol))?;
        rank = Ord::max(rank, result.rank);
        let mut pinv_slice = stack_slice_at_mut(pinv.view_mut(), &pinv_stack, i)?.into_dim::<Ix2>();
        pinv_slice.assign_f(result.pinv.view())?;
    }
    Ok(PinvResult { pinv, rank })
}

impl<T, D, R> PinvAPI<DeviceCuda> for (&TensorAny<R, T, DeviceCuda, D>, T::Real, T::Real)
where
    R: DataAPI<Data = CudaBuffer<T>>,
    T: CudaBlasFloat<Real: CudaDType> + CudaMatMulMode,
    T::Real: FromPrimitive + CudaArith,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = PinvResult<Tensor<T, DeviceCuda, D>>;
    fn pinv_f(self) -> Result<Self::Out> {
        let (a, atol, rtol) = self;
        let result = blas_impl_pinv_f(a.view().to_dyn().into(), Some(atol), Some(rtol))?;
        Ok(PinvResult { pinv: result.pinv.into_dim::<D>(), rank: result.rank })
    }
}

impl<T, D, R> PinvAPI<DeviceCuda> for &TensorAny<R, T, DeviceCuda, D>
where
    R: DataAPI<Data = CudaBuffer<T>>,
    T: CudaBlasFloat<Real: CudaDType> + CudaMatMulMode,
    T::Real: FromPrimitive + CudaArith,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = PinvResult<Tensor<T, DeviceCuda, D>>;
    fn pinv_f(self) -> Result<Self::Out> {
        let a = self;
        let result = blas_impl_pinv_f(a.view().to_dyn().into(), None, None)?;
        Ok(PinvResult { pinv: result.pinv.into_dim::<D>(), rank: result.rank })
    }
}

#[duplicate_item(
    Tr                               ;
   [Tensor<T, DeviceCuda, D>        ];
   [TensorView<'_, T, DeviceCuda, D>];
)]
impl<T, D> PinvAPI<DeviceCuda> for (Tr, T::Real, T::Real)
where
    T: CudaBlasFloat<Real: CudaDType> + CudaMatMulMode,
    T::Real: FromPrimitive + CudaArith,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = PinvResult<Tensor<T, DeviceCuda, D>>;
    fn pinv_f(self) -> Result<Self::Out> {
        let (a, atol, rtol) = self;
        PinvAPI::<DeviceCuda>::pinv_f((&a, atol, rtol))
    }
}

#[duplicate_item(
    Tr                               ;
   [Tensor<T, DeviceCuda, D>        ];
   [TensorView<'_, T, DeviceCuda, D>];
)]
impl<T, D> PinvAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType> + CudaMatMulMode,
    T::Real: FromPrimitive + CudaArith,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = PinvResult<Tensor<T, DeviceCuda, D>>;
    fn pinv_f(self) -> Result<Self::Out> {
        let a = self;
        PinvAPI::<DeviceCuda>::pinv_f(&a)
    }
}
