//! Flag → cuBLAS enum, the twin of `rstsr-blas-traits`' `cblas_flags.rs`.
//! Free functions rather than `From` impls: both the flag and the cudarc enum
//! are foreign to this crate.

use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// `FlagSide` → `cublasSideMode_t`.
pub(crate) fn side(flag: FlagSide) -> cudarc::cublas::sys::cublasSideMode_t {
    match flag {
        FlagSide::L => cudarc::cublas::sys::cublasSideMode_t::CUBLAS_SIDE_LEFT,
        FlagSide::R => cudarc::cublas::sys::cublasSideMode_t::CUBLAS_SIDE_RIGHT,
    }
}

/// `FlagUpLo` → `cublasFillMode_t`.
pub(crate) fn uplo(flag: FlagUpLo) -> cudarc::cublas::sys::cublasFillMode_t {
    match flag {
        FlagUpLo::U => cudarc::cublas::sys::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
        FlagUpLo::L => cudarc::cublas::sys::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
    }
}

/// `FlagDiag` → `cublasDiagType_t`.
pub(crate) fn diag(flag: FlagDiag) -> cudarc::cublas::sys::cublasDiagType_t {
    match flag {
        FlagDiag::N => cudarc::cublas::sys::cublasDiagType_t::CUBLAS_DIAG_NON_UNIT,
        FlagDiag::U => cudarc::cublas::sys::cublasDiagType_t::CUBLAS_DIAG_UNIT,
    }
}

/// `FlagTrans` → `cublasOperation_t`; `ConjNoTrans` has no cuBLAS operation.
pub(crate) fn trans(flag: FlagTrans) -> Result<cudarc::cublas::sys::cublasOperation_t> {
    match flag {
        FlagTrans::N => Ok(cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N),
        FlagTrans::T => Ok(cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T),
        FlagTrans::C => Ok(cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_C),
        _ => rstsr_invalid!(flag),
    }
}
