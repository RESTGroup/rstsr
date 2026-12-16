//! n-dim `slogdet` on the CUDA device, a line-for-line twin of
//! `rstsr_linalg_traits::blas_impl::slogdet` (the CPU entry cannot be shared:
//! it is bound on `LapackDriverAPI`): the sign and the log-absolute
//! determinant of every matrix slice of the stack, both with the batch shape
//! (a 2-D input yields two 0-d tensors).
//!
//! Matrix slices: the two matrix axes are the last two shape axes under a
//! row-major device and the first two under a column-major one; the rest is
//! the batch. An input that is not square is an `InvalidLayout` error.
//!
//! The per-slice values stay on the device: `?getrf` then the one-thread
//! `slogdet` kernel writes them into the batch-shaped outputs slice by slice.
//! Nothing is read back. A singular slice follows the tier's failure policy:
//! by default the failed slice is NaN-filled and the first failure is recorded
//! in the stream's poison slot (through the facade, `rt::cuda::linalg::poisoned_f` under the
//! `cuda` feature, `rt::hip::linalg::poisoned_f` under `hip`); the opt-in
//! `linalg_check_info` flag raises instead, naming the slice.
//!
//! See also [`det`](super::det) and [`inv`](super::inv).

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::linalg::ref_impl_blas::*;
use crate::prelude_dev::*;
use duplicate::duplicate_item;
use rstsr_linalg_traits::traits_def::{SLogDetAPI, SLogDetResult};

#[duplicate_item(
    ImplType                                Tr                                ;
   [T, D, R: DataAPI<Data = CudaBuffer<T>>] [&TensorAny<R, T, DeviceCuda, D> ];
   [T, D                                 ] [TensorView<'_, T, DeviceCuda, D>];
   ['a, T, D                             ] [TensorMut<'a, T, DeviceCuda, D> ];
   [T, D                                 ] [Tensor<T, DeviceCuda, D>        ];
)]
impl<ImplType> SLogDetAPI<DeviceCuda> for Tr
where
    T: CudaBlasFloat<Real: CudaDType> + CusolverScalar,
    D: DimAPI,
{
    type Out = SLogDetResult<Tensor<T, DeviceCuda, IxD>, Tensor<T::Real, DeviceCuda, IxD>>;
    fn slogdet_f(self) -> Result<Self::Out> {
        let a = self;
        let a_view = a.to_dyn();
        let (sign, logabsdet) = ref_impl_slogdet_nd_f(a_view)?;
        Ok(SLogDetResult { sign, logabsdet })
    }
}
