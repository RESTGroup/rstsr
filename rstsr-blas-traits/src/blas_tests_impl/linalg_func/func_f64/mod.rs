// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
/// The failed slice of a memory device is NaN-filled; a CPU device leaves the
/// factorization's factors in place.
pub(crate) const DESTRUCTIVE_FAIL_IS_NAN: bool = false;
/// A device with a pre-call safety guard may refuse a non-finite factorization
/// operand even in the triangle the routine does not reference.
pub(crate) const NONFINITE_FACTORIZATION_REFUSED: bool = false;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

// test helpers: host copies, leading blocks, stacking
pub(crate) use super::{
    called_triangle, eig_generalized_supported, eig_left_supported, eig_mutable_input_destroyed,
    eig_standard_supported, host, host_row_major, leading_block, other_triangle, perm_vec, perm_vec_f64, raw_vec,
    stack_tensor, stacked,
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

/// A comparable identity of a tensor's storage allocation: the in-place
/// checks compare the token before and after the call. On a host device it is
/// the buffer address; a memory device gives the device pointer.
pub(crate) fn storage_id<T, R, D>(t: &TensorAny<R, T, DeviceBLAS, D>) -> usize
where
    R: DataAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
{
    t.raw().as_ptr() as usize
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
