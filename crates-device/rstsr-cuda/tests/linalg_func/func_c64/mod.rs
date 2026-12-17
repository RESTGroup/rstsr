// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
/// The failed slice of a memory device is NaN-filled; a CPU device leaves the
/// factorization's factors in place.
pub(crate) const DESTRUCTIVE_FAIL_IS_NAN: bool = true;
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
    called_triangle, host, host_row_major, leading_block, other_triangle, perm_vec, perm_vec_f64, raw_vec,
    stack_tensor, stacked,
};
use rstsr_cuda::prelude_dev::CudaRuntimeFlags;

// the entries CUDA implements; the other modules of the shared body are not
// compiled. The `det` family reads its results through `to_scalar` and the LU
// family through `raw_vec`, both one D2H copy on the device.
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
mod solve_symmetric;
mod solve_triangular;
mod svd;
mod svdvals;

/// The device pointer of a tensor's storage: the in-place checks compare it
/// before and after the call.
pub(crate) fn storage_id<T, R, D>(t: &TensorAny<R, T, DeviceBLAS, D>) -> usize
where
    R: DataAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    T: rstsr_cuda::dtype::CudaDType,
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

/// CUDA implements standard right eigenvectors only.
pub(crate) fn eig_left_supported() -> bool {
    false
}
/// Generalized QZ is not translated on CUDA.
pub(crate) fn eig_generalized_supported() -> bool {
    false
}
/// The generic `Xgeev` route exists from CUDA 12.6 Update 2 (cuSOLVER 11.7):
/// an older runtime declines every call, so the standard bodies skip on the
/// driver's own availability query instead of failing.
pub(crate) fn eig_standard_supported() -> bool {
    rstsr_cuda::cusolver_wrap::geev_available()
}
/// cuSOLVER destroys an in-order mutable A.
pub(crate) fn eig_mutable_input_destroyed() -> bool {
    true
}
