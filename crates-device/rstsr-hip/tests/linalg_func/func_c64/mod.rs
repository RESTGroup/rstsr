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
pub(crate) use super::{
    called_triangle, host, host_row_major, leading_block, other_triangle, raw_vec, stack_tensor, stacked,
};
use rstsr_hip::prelude_dev::CudaRuntimeFlags;

// the entries HIP supports; the Hermitian `ldl`/`solve_symmetric` modules of
// the shared body are not compiled (they need `Xhetrf`; see `tests/README.md`).
// The complex eigh/eigvalsh/generalized_eigh modules use the shared body.
mod cho_factor;
mod cho_solve;
mod cholesky;
mod det;
mod eig;
mod eigh;
mod eigvals;
mod eigvalsh;
mod generalized_eigh;
mod inv;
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

/// The general solve, an oracle of the `lu_solve` tests.
pub(crate) fn general_solve_oracle(
    a: TensorView<'_, c64, DeviceBLAS, Ix2>,
    b: TensorView<'_, c64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<c64, DeviceBLAS, IxD>> {
    Some(rt::linalg::solve_general((a, b)))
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
