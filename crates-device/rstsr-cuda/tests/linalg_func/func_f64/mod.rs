// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

// test helpers: host copies, leading blocks, stacking
pub(crate) use super::{called_triangle, host, leading_block, other_triangle, stack_tensor, stacked};
use rstsr_cuda::prelude_dev::CudaRuntimeFlags;

// the entries CUDA implements; the other modules of the shared body are not compiled
mod cho_factor;
mod cho_solve;
mod cholesky;
mod eigh;
mod eigvalsh;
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
