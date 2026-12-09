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
    called_triangle, host, host_row_major, leading_block, other_triangle, perm_vec, perm_vec_f64, raw_vec,
    stack_tensor, stacked,
};
use rstsr_cuda::prelude_dev::CudaRuntimeFlags;

// the entries CUDA implements; the other modules of the shared body are not
// compiled. The `det` family reads its results through `to_scalar` and the LU
// family through `raw_vec`, both one D2H copy on the device. `norm` is not
// wired here: the device's norm reductions fold reals only, so the complex
// arms are a declared gap (`src/linalg/func_impl/norm.rs`).
mod cho_factor;
mod cho_solve;
mod cholesky;
mod det;
mod eigh;
mod eigvalsh;
mod generalized_eigh;
mod inv;
mod ldl;
mod lu;
mod lu_factor;
mod lu_solve;
mod matrix_power;
mod matrix_rank;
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

/// CUDA has no general (or symmetric) solve: `None` leaves the residual as
/// the check.
pub(crate) fn general_solve_oracle(
    _: TensorView<'_, c64, DeviceBLAS, Ix2>,
    _: TensorView<'_, c64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<c64, DeviceBLAS, IxD>> {
    None
}
