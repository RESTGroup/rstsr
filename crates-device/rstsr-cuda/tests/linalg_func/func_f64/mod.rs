// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

// the host copy of a result, for the tests' element reads
pub(crate) use super::{called_triangle, host, other_triangle};
use rstsr_cuda::prelude_dev::CudaRuntimeFlags;

// the entries CUDA implements; the other modules of the shared body are not compiled
mod cho_factor;
mod cho_solve;
mod cholesky;
mod solve_triangular;

/// A failed factorization raises only under the `linalg_check_info` flag;
/// the default policy (NaN fill and a record) is tested in
/// `entry_develop::test_linalg_entries`.
pub(crate) fn raising_device(device: &DeviceBLAS) -> DeviceBLAS {
    let mut flags = CudaRuntimeFlags::default();
    flags.linalg_check_info = true;
    device.clone().with_flags(flags)
}

/// CUDA has no general (or symmetric) solve: `None` leaves the residual as
/// the check.
pub(crate) fn general_solve_oracle(
    _: TensorView<'_, f64, DeviceBLAS, Ix2>,
    _: TensorView<'_, f64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<f64, DeviceBLAS, IxD>> {
    None
}

pub(crate) fn symmetric_solve_oracle(
    _: TensorView<'_, f64, DeviceBLAS, Ix2>,
    _: TensorView<'_, f64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<f64, DeviceBLAS, IxD>> {
    None
}

/// Shape of a stack in the axis convention of the device order `order`
/// (matrix axes last under `RowMajor`, first under `ColMajor`).
pub(crate) fn stacked(batch: &[usize], inner: &[usize], order: FlagOrder) -> Vec<usize> {
    match order {
        RowMajor => [batch, inner].concat(),
        ColMajor => [inner, batch].concat(),
    }
}

/// A stack of logical shape [`stacked`](..) holding the C-ordered data `v`,
/// stored contiguously in the memory order `stored` (`RowMajor`: C-contiguous,
/// `ColMajor`: Fortran-contiguous). The matrix slices are in order for a
/// device exactly when `stored` is the device order.
pub(crate) fn stack_tensor(
    v: &[f64],
    batch: &[usize],
    inner: &[usize],
    order: FlagOrder,
    stored: FlagOrder,
    device: &DeviceBLAS,
) -> Tensor<f64, DeviceBLAS, IxD> {
    let stack = rt::asarray((v.to_vec(), stacked(batch, inner, order).c(), device)).into_owned().into_dyn();
    match stored {
        RowMajor => stack,
        ColMajor => stack.to_contig_f(ColMajor).unwrap().into_owned().into_dyn(),
    }
}
