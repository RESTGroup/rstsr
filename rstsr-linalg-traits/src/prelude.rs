//! User-facing exports of the linalg API, grouped the way the `rstsr` facade
//! re-exports them as `rstsr::prelude::linalg` and `rt::linalg`.
//!
//! - [`rstsr_traits`]: the dispatch traits, one per family (`EighAPI`, `SVDAPI`, ...).
//! - [`rstsr_funcs`]: the free functions, the panic-version anchor of each family and its fallible
//!   `_f` variant.
//! - [`rstsr_structs`]: the result, argument, and builder types the families use.

pub mod rstsr_traits {
    //! Re-exports the dispatch traits, one per linalg family.
    pub use crate::traits_def::{
        ChoFactorAPI, ChoSolveAPI, CholeskyAPI, CoshmAPI, CosmAPI, DetAPI, EigAPI, EighAPI, EigvalsAPI, EigvalshAPI,
        ExpmAPI, FractionalMatrixPowerAPI, FunmAPI, InvAPI, LdlAPI, LogmAPI, LstsqAPI, LuAPI, LuFactorAPI, LuSolveAPI,
        MatrixNormAPI, MatrixPowerAPI, MatrixRankAPI, PinvAPI, QrAPI, SLogDetAPI, SVDvalsAPI, SchurAPI, SinhmAPI,
        SinmAPI, SolveGeneralAPI, SolveSymmetricAPI, SolveTriangularAPI, SqrtmAPI, TanhmAPI, TanmAPI, VectorNormAPI,
        SVDAPI,
    };
}

pub mod rstsr_funcs {
    //! Re-exports the free functions of each family: the panic-version anchor and its fallible `_f`
    //! variant.
    pub use crate::traits_def::{
        cho_factor, cho_factor_f, cho_solve, cho_solve_f, cholesky, cholesky_f, coshm, coshm_f, cosm, cosm_f, det,
        det_f, eig, eig_f, eigh, eigh_f, eigvals, eigvals_f, eigvalsh, eigvalsh_f, expm, expm_f,
        fractional_matrix_power, fractional_matrix_power_f, funm, funm_f, inv, inv_f, ldl, ldl_f, logm, logm_f, lstsq,
        lstsq_f, lu, lu_f, lu_factor, lu_factor_f, lu_solve, lu_solve_f, matrix_norm, matrix_norm_f, matrix_power,
        matrix_power_f, matrix_rank, matrix_rank_f, pinv, pinv_f, qr, qr_f, schur, schur_f, sinhm, sinhm_f, sinm,
        sinm_f, slogdet, slogdet_f, solve_general, solve_general_f, solve_symmetric, solve_symmetric_f,
        solve_triangular, solve_triangular_f, sqrtm, sqrtm_f, svd, svd_f, svdvals, svdvals_f, tanhm, tanhm_f, tanm,
        tanm_f, vector_norm, vector_norm_f,
    };
}

pub mod rstsr_structs {
    //! Re-exports the result, argument, and builder types of the linalg families.
    pub use crate::traits_def::{
        ChoFactorResult, EigResult, EigSide, EighArgs, EighArgs_, EighArgs_Builder, EighResult, Homogeneous, LdlResult,
        LstsqResult, LuFactorResult, LuResult, MatrixFunctionResult, MatrixNormArgs, MatrixRankRtol, NormOrd,
        PinvResult, PinvRtol, QrMode, QrResult, SLogDetResult, SVDArgs, SVDArgs_, SVDArgs_Builder, SVDResult,
        SchurResult, VectorNormArgs,
    };
}
