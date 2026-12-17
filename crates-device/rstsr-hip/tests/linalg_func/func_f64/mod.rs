// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
/// The failed slice of a memory device is NaN-filled; a CPU device leaves the
/// factorization's factors in place.
pub(crate) const DESTRUCTIVE_FAIL_IS_NAN: bool = true;
/// HIP refuses any non-finite factorization operand before the vendor call,
/// including a value in the triangle the factorization does not reference.
pub(crate) const NONFINITE_FACTORIZATION_REFUSED: bool = true;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

// the host copy of a result, for the tests' element reads
pub(crate) use super::{
    called_triangle, host, host_row_major, leading_block, other_triangle, perm_vec, perm_vec_f64, raw_vec,
    stack_tensor, stacked,
};
use rstsr_hip::prelude_dev::CudaRuntimeFlags;

// the entries HIP supports; the other modules of the shared body are not
// compiled. `solve_symmetric` is refused for HIP f64 with a right-hand side
// (`entry_develop` tests the expected error); see `tests/README.md`.
mod cho_factor;
mod cho_solve;
mod cholesky;
mod det;
mod eig;
mod eigh;
mod eigvals;
mod eigvalsh;
mod inv;
mod ldl;
mod lstsq;
mod lu;
mod lu_factor;
mod lu_solve;
mod matrix_power;
mod matrix_rank;
mod norm;
mod pinv;
mod qr;
mod slogdet;
mod solve_general;
mod solve_triangular;
mod svd;
mod svdvals;

/// The device pointer of a tensor's storage: the in-place checks compare it
/// before and after the call.
pub(crate) fn storage_id<T, R, D>(t: &TensorAny<R, T, DeviceBLAS, D>) -> usize
where
    R: DataAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    T: rstsr_hip::dtype::CudaDType,
{
    t.raw().device_ptr() as usize
}

/// A failed factorization raises only under the `linalg_check_info` flag;
/// the default policy (NaN fill and a record) is tested in
/// `entry_develop::test_linalg_entries`.
pub(crate) fn raising_device(device: &DeviceBLAS) -> DeviceBLAS {
    let mut flags = CudaRuntimeFlags::default();
    flags.linalg_check_info = true;
    device.clone().with_flags(flags)
}

/// The general solve, an oracle of the `cho_solve`/`lu_solve` tests.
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
    // HIP's f64 SYSV solve is refused with a right-hand side; see `entry_develop`.
    let _ = (a, b);
    None
}

/// HIP implements standard right eigenvectors only.
pub(crate) fn eig_left_supported() -> bool {
    false
}
/// Generalized QZ is not translated on HIP.
pub(crate) fn eig_generalized_supported() -> bool {
    false
}
/// The generic `Xgeev` route is queried from the loaded hipSOLVER.
pub(crate) fn eig_standard_supported() -> bool {
    rstsr_hip::cusolver_wrap::geev_available()
}
/// hipSOLVER leaves an in-order mutable A intact; callers must still treat it as scratch.
pub(crate) fn eig_mutable_input_destroyed() -> bool {
    false
}
