// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

// test helpers: host copies, leading blocks, stacking
pub(crate) use super::{
    called_triangle, host, host_row_major, leading_block, other_triangle, raw_vec, stack_tensor, stacked,
};

mod cho_factor;
mod cho_solve;
mod cholesky;
mod coshm;
mod cosm;
mod det;
mod eig;
mod eigh;
mod eigvals;
mod eigvalsh;
mod expm;
mod fractional_matrix_power;
mod funm;
mod inv;
mod ldl;
mod logm;
mod lstsq;
mod lu;
mod lu_factor;
mod lu_solve;
mod matrix_power;
mod matrix_rank;
mod norm;
mod pinv;
mod qr;
mod schur;
mod sinhm;
mod sinm;
mod slogdet;
mod solve_general;
mod solve_symmetric;
mod solve_triangular;
mod sqrtm;
mod svd;
mod svdvals;
mod tanhm;
mod tanm;

/// A device on which a failed factorization raises the CPU's error. Every
/// BLAS device does; a device with another failure policy provides its own.
pub(crate) fn raising_device(device: &DeviceBLAS) -> DeviceBLAS {
    device.clone()
}

/// The general solve, an oracle of the `cho_solve` tests (`None` on a
/// device that has none: the residual is the check there).
pub(crate) fn general_solve_oracle(
    a: TensorView<'_, f64, DeviceBLAS, Ix2>,
    b: TensorView<'_, f64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<f64, DeviceBLAS, IxD>> {
    Some(rt::linalg::solve_general((a, b)))
}

/// The symmetric solve as an oracle of the `cho_solve` tests.
pub(crate) fn symmetric_solve_oracle(
    a: TensorView<'_, f64, DeviceBLAS, Ix2>,
    b: TensorView<'_, f64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<f64, DeviceBLAS, IxD>> {
    Some(rt::linalg::solve_symmetric((a, b)))
}
