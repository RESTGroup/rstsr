//! The generic symmetric-indefinite factorization `cusolverDnXsytrf`: the
//! preferred route of `sytrf` wherever the toolkit has it (CUDA >= 13.4), with
//! the legacy typed `?sytrf` of `sytrf.rs` as the fallback.
//!
//! The file name carries the route: `xsytrf` calls the generic entry, and the
//! legacy fallback is `sytrf.rs`.
//!
//! The generic entry writes the generic API's 64-bit pivots, which `Xsytrs`
//! takes unchanged: `sysv`'s generic arm hands them over without conversion.

use crate::cusolver_wrap::x_symbol::{indefinite_available, indefinite_entry};
use crate::cusolver_wrap::{factorize_indefinite, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;

/// Whether this process can call the generic entry.
pub(crate) fn xsytrf_available() -> bool {
    indefinite_available(false)
}

/// Factor `P A P^T = L D L^T` of a real symmetric or complex symmetric `A`,
/// enqueued on the device's stream; `ipiv` and `info` are written to device
/// memory.
///
/// # Safety
/// `a` is the `[n, n]` column-major operand through `lda`, `ipiv` has `n`
/// entries, and both, and `info`, live on the device's stream.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn xsytrf_factor<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    uplo: FlagUpLo,
    n: usize,
    a: *mut T,
    lda: usize,
    ipiv: *mut i64,
    info: &InfoSlot,
) -> Result<()> {
    // resolve here so the error names the missing entry before any query
    indefinite_entry(false)?;
    // SAFETY: the caller's contract is this function's
    unsafe { factorize_indefinite::<T, false>(device, uplo, n, a, lda, ipiv, info) }
}
