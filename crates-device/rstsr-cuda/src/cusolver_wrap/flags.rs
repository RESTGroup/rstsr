//! Flag → cuSOLVER enum, the twin of `rstsr-blas-traits`' `cblas_flags.rs`.
//! Free functions rather than `From` impls: both the flag and the cudarc enum
//! are foreign to this crate.

#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
use rstsr_core::prelude_dev::*;

/// `FlagUpLo` → `cublasFillMode_t`.
pub(crate) fn uplo(flag: FlagUpLo) -> cudarc::cusolver::sys::cublasFillMode_t {
    match flag {
        FlagUpLo::U => cudarc::cusolver::sys::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
        FlagUpLo::L => cudarc::cusolver::sys::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
    }
}

/// `FlagTrans` → `cublasOperation_t`; `ConjNoTrans` has no cuSOLVER operation.
pub(crate) fn trans(flag: FlagTrans) -> Result<cudarc::cusolver::sys::cublasOperation_t> {
    use cudarc::cusolver::sys::cublasOperation_t;
    #[cfg(rstsr_hip)]
    use hiprc::import_as_cuda as cudarc;
    match flag {
        FlagTrans::N => Ok(cublasOperation_t::CUBLAS_OP_N),
        FlagTrans::T => Ok(cublasOperation_t::CUBLAS_OP_T),
        FlagTrans::C => Ok(cublasOperation_t::CUBLAS_OP_C),
        _ => rstsr_invalid!(flag),
    }
}

/// `jobz` → `cusolverEigMode_t` (the CPU builders' `char` field: `'N'` no
/// vectors, `'V'` eigenvectors; anything else is the CPU's invalid value).
pub(crate) fn jobz(c: char) -> Result<cudarc::cusolver::sys::cusolverEigMode_t> {
    use cudarc::cusolver::sys::cusolverEigMode_t;
    match c {
        'N' => Ok(cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR),
        'V' => Ok(cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR),
        _ => rstsr_raise!(InvalidValue, "{}: jobz must be 'N' or 'V', got {c:?}", crate::backend::SOLVER),
    }
}

/// `itype` → `cusolverEigType_t` (the generalized problem type 1/2/3; the
/// shared entry already validates the range, this is the library mapping).
pub(crate) fn itype(i: i32) -> Result<cudarc::cusolver::sys::cusolverEigType_t> {
    use cudarc::cusolver::sys::cusolverEigType_t;
    match i {
        1 => Ok(cusolverEigType_t::CUSOLVER_EIG_TYPE_1),
        2 => Ok(cusolverEigType_t::CUSOLVER_EIG_TYPE_2),
        3 => Ok(cusolverEigType_t::CUSOLVER_EIG_TYPE_3),
        _ => rstsr_raise!(InvalidValue, "{}: itype must be 1, 2 or 3, got {i}", crate::backend::SOLVER),
    }
}

#[cfg(test)]
mod tests {
    /// The failed conversions are `InvalidValue`, never a silent default: a
    /// mistyped `jobz`/`itype` cannot run as a different problem.
    #[test]
    fn jobz_and_itype_reject_the_rest() {
        assert!(super::jobz('V').is_ok());
        assert!(super::jobz('N').is_ok());
        assert!(super::jobz('v').is_err());
        assert!(super::jobz('X').is_err());
        assert!(super::itype(1).is_ok());
        assert!(super::itype(3).is_ok());
        assert!(super::itype(0).is_err());
        assert!(super::itype(4).is_err());
    }
}
