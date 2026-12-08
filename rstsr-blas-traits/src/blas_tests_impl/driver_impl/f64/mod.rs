// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

mod gees;
pub mod geev;
mod gelsd;
mod geqrf;
mod gesdd;
mod gesv;
mod gesvd;
mod getrf;
mod getrf_getri;
mod ggev;
pub mod orgqr;
mod potrf;
mod syev;
mod syevd;
mod sygv;
mod sygvd;
mod sysv;
mod sytrf;
mod trsyl;

// layout tests
mod svd_layout;

/// Row-major `n x n` leading principal block of a `full x full` matrix.
pub(crate) fn leading_block<T: Copy>(flat: &[T], n: usize, full: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        out.extend_from_slice(&flat[i * full..i * full + n]);
    }
    out
}
