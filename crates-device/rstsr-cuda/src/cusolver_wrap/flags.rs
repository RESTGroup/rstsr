//! Flag → cuSOLVER enum, the twin of `rstsr-blas-traits`' `cblas_flags.rs`.
//! Free functions rather than `From` impls: both the flag and the cudarc enum
//! are foreign to this crate.

use rstsr_core::prelude_dev::*;

/// `FlagUpLo` → `cublasFillMode_t`.
pub(crate) fn uplo(flag: FlagUpLo) -> cudarc::cusolver::sys::cublasFillMode_t {
    match flag {
        FlagUpLo::U => cudarc::cusolver::sys::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
        FlagUpLo::L => cudarc::cusolver::sys::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
    }
}
