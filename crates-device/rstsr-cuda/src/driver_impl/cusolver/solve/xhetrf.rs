//! The generic Hermitian-indefinite factorization `cusolverDnXhetrf`
//! (CUDA >= 13.4): the only route of the Hermitian complex form of `sytrf` —
//! the legacy family has no `?hetrf`, and its complex `?sytrf` factors the
//! *symmetric* matrix (a different factorization of a different operand).
//!
//! The file name carries the route: `xhetrf` calls the generic entry.
//!
//! The factors are `P A P^T = L D L^H` for Hermitian `A`; the pivots are the
//! generic API's 64-bit ones, which `Xhetrs` takes unchanged.

use crate::cusolver_wrap::{factorize_indefinite, generic_entry_available, CusolverScalar};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;

/// The CUDA toolkit that added `cusolverDnXhetrf`.
const MIN_CUDA: u32 = 13_040;

/// Whether this process can call the generic entry.
pub(crate) fn xhetrf_available() -> bool {
    generic_entry_available(MIN_CUDA, b"cusolverDnXhetrf\0")
}

/// Factor `P A P^T = L D L^H` of a Hermitian complex `A` (a real symmetric `A`
/// is Hermitian, so the entry accepts the real dtypes too), enqueued on the
/// device's stream; `ipiv` and `info` are written to device memory.
///
/// # Safety
/// `a` is the `[n, n]` column-major operand through `lda`, `ipiv` has `n`
/// entries, and both, and `info`, live on the device's stream.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn xhetrf_factor<T: CudaBlasFloat + CusolverScalar>(
    device: &DeviceCuda,
    uplo: FlagUpLo,
    n: usize,
    a: *mut T,
    lda: usize,
    ipiv: *mut i64,
    info: &InfoSlot,
) -> Result<()> {
    // SAFETY: the caller's contract is this function's
    unsafe { factorize_indefinite::<T, true>(device, uplo, n, a, lda, ipiv, info) }
}
