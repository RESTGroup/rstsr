//! n-dim `qr` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::qr` (the CPU entry cannot be shared: it is
//! bound on `LapackDriverAPI`): the QR factorization of every matrix slice of
//! the stack (`?GEQRF` + `?ORGQR`), in the array-API's `'reduced'` (default)
//! and `'complete'` modes.
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch; slices may be rectangular `(M, N)`.
//!
//! The whole stack goes through `overwritable_convert` once: an immutable
//! input is factored from a fresh contiguous buffer; a mutable input is
//! destroyed by the per-slice factorization (QR never writes a result back).
//!
//! See also [`svd`](super::svd), the other `?GEQRF`-family consumer.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::qr::orgqr::CusolverOrgqrScalar;
use crate::linalg::poison::with_slice_index;
use crate::linalg::ref_impl_blas::*;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::stack::{stack_shape, stack_slice_at_mut, StackLayout};
use rstsr_linalg_traits::traits_def::{QrAPI, QrMode, QrResult};

/// Device-facing entry of the n-dim `qr`; see the module documentation for the
/// shapes and the input policy.
#[allow(clippy::type_complexity)]
pub fn blas_impl_qr_f<T>(
    a: TensorReference<'_, T, DeviceCuda, IxD>,
    mode: QrMode,
) -> Result<(Tensor<T, DeviceCuda, IxD>, Tensor<T, DeviceCuda, IxD>)>
where
    T: CudaBlasFloat + CusolverScalar + CusolverOrgqrScalar,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner_shape = stack.inner_shape();
    let [m, n] = [inner_shape[0], inner_shape[1]];
    let k = Ord::min(m, n);
    let (q_inner, r_inner) = match mode {
        QrMode::Reduced => ([m, k], [k, n]),
        QrMode::Complete => ([m, m], [m, n]),
        _ => rstsr_invalid!(mode)?,
    };

    let mut converted = overwritable_convert_with_order(a, order)?;
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;
    let mut q: Tensor<T, DeviceCuda, IxD> = zeros_f((stack_shape(stack.batch_shape(), &q_inner, order), &device))?;
    let mut r: Tensor<T, DeviceCuda, IxD> = zeros_f((stack_shape(stack.batch_shape(), &r_inner, order), &device))?;
    let q_stack = StackLayout::new(q.layout(), 2, order)?;
    let r_stack = StackLayout::new(r.layout(), 2, order)?;

    for i in 0..stack.len() {
        let slice = stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?.into_dim::<Ix2>();
        let (q_i, r_i) = with_slice_index(i, || ref_impl_qr_simple_f(TensorReference::from(slice), mode))?;
        let mut q_slice = stack_slice_at_mut(q.view_mut(), &q_stack, i)?.into_dim::<Ix2>();
        q_slice.assign_f(q_i)?;
        let mut r_slice = stack_slice_at_mut(r.view_mut(), &r_stack, i)?.into_dim::<Ix2>();
        r_slice.assign_f(r_i)?;
    }
    Ok((q, r))
}

/* #region full-args */

impl<T, D, R> QrAPI<DeviceCuda> for (&TensorAny<R, T, DeviceCuda, D>, QrMode)
where
    R: DataAPI<Data = CudaBuffer<T>>,
    T: CudaBlasFloat + CusolverScalar + CusolverOrgqrScalar,
    D: DimAPI,
{
    type Out = QrResult<Tensor<T, DeviceCuda, D>, Tensor<T, DeviceCuda, D>>;
    fn qr_f(self) -> Result<Self::Out> {
        let (a, mode) = self;
        let (q, r) = blas_impl_qr_f(a.view().to_dyn().into(), mode)?;
        Ok(QrResult { q: q.into_dim::<D>(), r: r.into_dim::<D>() })
    }
}

#[duplicate_item(
    ImplType   ToRef                                       Tr                               ;
    [T, D] [a.view().into_dim::<IxD>().into()       ] [Tensor<T, DeviceCuda, D>        ];
    ['a, T, D] [a.to_dyn().into()                      ] [TensorView<'a, T, DeviceCuda, D> ];
    ['a, T, D] [a.view_mut().into_dim::<IxD>().into()  ] [TensorMut<'a, T, DeviceCuda, D>  ];
)]
impl<ImplType> QrAPI<DeviceCuda> for (Tr, QrMode)
where
    T: CudaBlasFloat + CusolverScalar + CusolverOrgqrScalar,
    D: DimAPI,
{
    type Out = QrResult<Tensor<T, DeviceCuda, D>, Tensor<T, DeviceCuda, D>>;
    // the owned row never mutates `a`
    #[allow(unused_mut)]
    fn qr_f(self) -> Result<Self::Out> {
        let (mut a, mode) = self;
        let (q, r) = blas_impl_qr_f(ToRef, mode)?;
        Ok(QrResult { q: q.into_dim::<D>(), r: r.into_dim::<D>() })
    }
}

#[duplicate_item(
    ImplType                              Tr                               ;
   ['a, T, D, R: DataAPI<Data = CudaBuffer<T>>] [&'a TensorAny<R, T, DeviceCuda, D> ];
   ['a, T, D                          ] [TensorView<'a, T, DeviceCuda, D> ];
   [T, D                              ] [Tensor<T, DeviceCuda, D>        ];
   ['a, T, D                          ] [TensorMut<'a, T, DeviceCuda, D> ];
)]
impl<ImplType> QrAPI<DeviceCuda> for (Tr, &str)
where
    T: CudaBlasFloat + CusolverScalar + CusolverOrgqrScalar,
    D: DimAPI,
    (Tr, QrMode): QrAPI<DeviceCuda>,
{
    type Out = <(Tr, QrMode) as QrAPI<DeviceCuda>>::Out;
    fn qr_f(self) -> Result<Self::Out> {
        let (a, mode) = self;
        QrAPI::<DeviceCuda>::qr_f((a, QrMode::try_from(mode)?))
    }
}

/* #endregion */

/* #region sub-args */

#[duplicate_item(
    ImplType                              Tr                               ;
   ['a, T, D, R: DataAPI<Data = CudaBuffer<T>>] [&'a TensorAny<R, T, DeviceCuda, D> ];
   ['a, T, D                          ] [TensorView<'a, T, DeviceCuda, D> ];
   [T, D                              ] [Tensor<T, DeviceCuda, D>        ];
   ['a, T, D                          ] [TensorMut<'a, T, DeviceCuda, D> ];
)]
impl<ImplType> QrAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat + CusolverScalar + CusolverOrgqrScalar,
    D: DimAPI,
    (Tr, QrMode): QrAPI<DeviceCuda>,
{
    type Out = <(Tr, QrMode) as QrAPI<DeviceCuda>>::Out;
    fn qr_f(self) -> Result<Self::Out> {
        let a = self;
        QrAPI::<DeviceCuda>::qr_f((a, QrMode::Reduced))
    }
}

/* #endregion */
