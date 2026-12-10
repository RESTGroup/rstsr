//! n-dim `svd` on the CUDA device: the singular-value decomposition of every
//! matrix slice of the stack (`?GESVD`).
//!
//! A line-for-line twin of `rstsr_linalg_traits::blas_impl::svd` (the CPU
//! entry cannot be shared: it is bound on `LapackDriverAPI`); the bodies differ
//! only per the device substitution table (`DeviceBLAS` -> `DeviceCuda`,
//! `LapackDriverAPI` -> the GESVD driver seam, the CPU buffer -> `CudaBuffer`).

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::linalg::lapack_svd::gesvd::CusolverGesvdDriverAPI;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{SVDArgs, SVDArgs_, SVDResult, SVDAPI};

/// Device-facing entry of the n-dim `svd`; see the CPU twin for the shapes
/// and the input policy.
#[allow(clippy::type_complexity)]
pub fn blas_impl_svd_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    full_matrices: bool,
) -> Result<(Tensor<T, DeviceCuda, IxD>, Tensor<T::Real, DeviceCuda, IxD>, Tensor<T, DeviceCuda, IxD>)>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    let [m, n] = [inner_shape[0], inner_shape[1]];
    let k = Ord::min(m, n);
    let (u_inner, vt_inner) = match full_matrices {
        true => ([m, m], [n, n]),
        false => ([m, k], [k, n]),
    };

    let mut converted = overwritable_convert_with_order(a, order)?;
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let mut u: Tensor<T, DeviceCuda, IxD> = zeros_f((stack_shape(stack.batch_shape(), &u_inner, order), &device))?;
    let mut s: Tensor<T::Real, DeviceCuda, IxD> = zeros_f((stack_shape(stack.batch_shape(), &[k], order), &device))?;
    let mut vt: Tensor<T, DeviceCuda, IxD> = zeros_f((stack_shape(stack.batch_shape(), &vt_inner, order), &device))?;
    let u_stack = StackLayout::new(u.layout(), 2, order)?;
    let s_stack = StackLayout::new(s.layout(), 1, order)?;
    let vt_stack = StackLayout::new(vt.layout(), 2, order)?;

    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        let svd_args = SVDArgs::default().a(TensorReference::from(slice)).full_matrices(full_matrices).build()?;
        let (u_i, s_i, vt_i) = with_slice_index(i, || ref_impl_svd_simple_f(svd_args))?;
        let mut u_slice = stack_slice_at_mut(u.view_mut(), &u_stack, i)?.into_dim::<Ix2>();
        u_slice.assign_f(u_i.unwrap())?;
        let mut s_slice = stack_slice_at_mut(s.view_mut(), &s_stack, i)?.into_dim::<Ix1>();
        s_slice.assign_f(s_i)?;
        let mut vt_slice = stack_slice_at_mut(vt.view_mut(), &vt_stack, i)?.into_dim::<Ix2>();
        vt_slice.assign_f(vt_i.unwrap())?;
    }
    Ok((u, s, vt))
}

/* #region full-args */

impl<T, D, R> SVDAPI<DeviceCuda> for (&TensorAny<R, T, DeviceCuda, D>, bool)
where
    R: DataAPI<Data = CudaBuffer<T>>,
    T: CudaBlasFloat<Real: CudaDType>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out =
        SVDResult<Tensor<T, DeviceCuda, D>, Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tensor<T, DeviceCuda, D>>;
    fn svd_f(self) -> Result<Self::Out> {
        let (a, full_matrices) = self;
        let (u, s, vt) = blas_impl_svd_f(a.view().to_dyn().into(), full_matrices)?;
        Ok(SVDResult { u: u.into_dim::<D>(), s: s.into_dim::<D::SmallerOne>(), vt: vt.into_dim::<D>() })
    }
}

#[duplicate_item(
    Tr; [Tensor<T, DeviceCuda, D>]; [TensorView<'_, T, DeviceCuda, D>];
)]
impl<T, D> SVDAPI<DeviceCuda> for (Tr, bool)
where
    T: CudaBlasFloat<Real: CudaDType>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out =
        SVDResult<Tensor<T, DeviceCuda, D>, Tensor<T::Real, DeviceCuda, D::SmallerOne>, Tensor<T, DeviceCuda, D>>;
    fn svd_f(self) -> Result<Self::Out> {
        let (a, full_matrices) = self;
        SVDAPI::<DeviceCuda>::svd_f((&a, full_matrices))
    }
}

/* #endregion */

/* #region sub-args */

#[duplicate_item(
    ImplType                              Tr;
   ['a, T, D, R: DataAPI<Data = CudaBuffer<T>>] [&'a TensorAny<R, T, DeviceCuda, D>];
   ['a, T, D                          ] [TensorView<'a, T, DeviceCuda, D>  ];
   [    T, D                           ] [Tensor<T, DeviceCuda, D>          ];
)]
impl<ImplType> SVDAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType>,
    D: DimAPI,
    (Tr, bool): SVDAPI<DeviceCuda>,
{
    type Out = <(Tr, bool) as SVDAPI<DeviceCuda>>::Out;
    fn svd_f(self) -> Result<Self::Out> {
        let a = self;
        SVDAPI::<DeviceCuda>::svd_f((a, true))
    }
}

/* #endregion */

/* #region SVDArgs implementation */

impl<'a, T> SVDAPI<DeviceCuda> for SVDArgs<'a, DeviceCuda, T>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = SVDResult<Tensor<T, DeviceCuda, Ix2>, Tensor<T::Real, DeviceCuda, Ix1>, Tensor<T, DeviceCuda, Ix2>>;
    fn svd_f(self) -> Result<Self::Out> {
        SVDAPI::<DeviceCuda>::svd_f(self.build()?)
    }
}

impl<'a, T> SVDAPI<DeviceCuda> for SVDArgs_<'a, DeviceCuda, T>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    type Out = SVDResult<Tensor<T, DeviceCuda, Ix2>, Tensor<T::Real, DeviceCuda, Ix1>, Tensor<T, DeviceCuda, Ix2>>;
    fn svd_f(self) -> Result<Self::Out> {
        let args = self;
        rstsr_assert!(
            args.full_matrices.is_some(),
            InvalidValue,
            "`svd` must compute UV. Refer to `svdvals` if UV is not required."
        )?;
        let (u, s, vt) = ref_impl_svd_simple_f(args)?;
        let u = u.unwrap().into_dim::<IxD>().into_dim::<Ix2>();
        let vt = vt.unwrap().into_dim::<IxD>().into_dim::<Ix2>();
        let s = s.into_dim::<IxD>().into_dim::<Ix1>();
        Ok(SVDResult { u, s, vt })
    }
}

/* #endregion */
