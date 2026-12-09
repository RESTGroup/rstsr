// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

#[allow(non_camel_case_types)]
type c64 = num::Complex<f64>;

macro_rules! c64 {
    ($real:expr, $imag:expr) => {
        c64::new($real, $imag)
    };
    ($real:expr) => {
        c64::new($real, 0.0)
    };
}

// test helpers: host copies, leading blocks, stacking
pub(crate) use super::{called_triangle, host, leading_block, other_triangle, raw_vec, stack_tensor, stacked};
use rstsr_cuda::prelude_dev::CudaRuntimeFlags;

// the entries CUDA implements; the other modules of the shared body are not
// compiled. The `det` family reads its results through `to_scalar` and the LU
// family through `raw_vec`, both one D2H copy on the device.
mod cho_factor;
mod cho_solve;
mod cholesky;
mod det;
mod eigh;
mod eigvalsh;
mod generalized_eigh;
mod inv;
mod lu;
mod lu_factor;
mod lu_solve;
mod slogdet;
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
    _: TensorView<'_, c64, DeviceBLAS, Ix2>,
    _: TensorView<'_, c64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<c64, DeviceBLAS, IxD>> {
    None
}
