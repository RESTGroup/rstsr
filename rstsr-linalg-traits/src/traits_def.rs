//! Generated dispatch families of the linalg API.
//!
//! Every linalg operation is one *dispatch family* with three generated public
//! members: a dispatch trait (`EighAPI`), the panic-version free function
//! (`eigh`, the anchor of the family), and its fallible variant (`eigh_f`).
//! The three tables below generate them from the same family list, so the
//! members of a family always stay in step: the rows appear in the same order
//! in all three tables, and a new family is added to all three at the same
//! position.
//!
//! # Documentation attachment
//!
//! Each table carries a fourth substitution column, `docs`, which holds whole
//! doc attributes that are attached to the generated item:
//!
//! - the anchor of a documented family uses `#[doc = include_str!("docs/<family>.md")]`, so the
//!   authored docstring of a family has exactly one source file;
//! - the dispatch trait and the `_f` variant of that family carry a minimal inline docstring (the
//!   anchor's title plus a `See also` pointer).
//!
//! The tables use the function-like `duplicate!` invocation because
//! `#[duplicate_item]` cannot parse a bare attribute placeholder.
//!
//! Result, argument, and builder types such as [`EighResult`] and [`EighArgs`]
//! are hand-written items of this module and carry their own docstrings.

use core::str::FromStr;
use derive_builder::Builder;
use num::Complex;
use rstsr_blas_traits::prelude::BlasFloat;
use rstsr_core::prelude_dev::*;

/* #region trait and fn definitions */

duplicate! {
    [
            LinalgAPI            func               func_f             docs;
   [ChoFactorAPI      ] [cho_factor      ] [cho_factor_f      ] [#[doc = "Computes the Cholesky factorization of a Hermitian (or real symmetric) positive-definite matrix in the packed form that [`cho_solve`] takes.\n\nSee also [`cho_factor`]."]];
   [ChoSolveAPI       ] [cho_solve       ] [cho_solve_f       ] [#[doc = "Solves a Hermitian (or real symmetric) positive-definite system `A x = b` from the Cholesky factor produced by [`cho_factor`].\n\nSee also [`cho_solve`]."]];
   [CholeskyAPI       ] [cholesky        ] [cholesky_f        ] [#[doc = "Computes the Cholesky factorization of a Hermitian (or real symmetric) positive-definite matrix, or a stack of such matrices.\n\nSee also [`cholesky`]."]];
   [CosmAPI           ] [cosm            ] [cosm_f            ] [#[doc = "Computes the matrix cosine of a square matrix, or of every matrix of a stack.\n\nSee also [`cosm`]."]];
   [CoshmAPI          ] [coshm           ] [coshm_f           ] [#[doc = "Computes the hyperbolic matrix cosine of a square matrix, or of every matrix of a stack.\n\nSee also [`coshm`]."]];
   [DetAPI            ] [det             ] [det_f             ] [#[doc = "Computes the determinant of a square matrix, or of every matrix of a stack.\n\nSee also [`det`]."]];
   [EigAPI            ] [eig             ] [eig_f             ] [#[doc = "Returns the eigenvalues and the requested eigenvectors of a general (non-Hermitian) square matrix, or a stack of such matrices.\n\nSee also [`eig`]."]];
   [EighAPI           ] [eigh            ] [eigh_f            ] [#[doc = "Returns the eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix, or a stack of such matrices.\n\nSee also [`eigh`]."]];
   [EigvalsAPI        ] [eigvals         ] [eigvals_f         ] [#[doc = "Returns the eigenvalues of a general (non-Hermitian) square matrix, or a stack of such matrices.\n\nSee also [`eigvals`]."]];
   [EigvalshAPI       ] [eigvalsh        ] [eigvalsh_f        ] [#[doc = "Returns the eigenvalues of a real symmetric or complex Hermitian matrix, or a stack of such matrices.\n\nSee also [`eigvalsh`]."]];
   [ExpmAPI           ] [expm            ] [expm_f            ] [#[doc = "Computes the matrix exponential of a square matrix, or of every matrix of a stack.\n\nSee also [`expm`]."]];
   [FractionalMatrixPowerAPI] [fractional_matrix_power] [fractional_matrix_power_f] [#[doc = "Computes the fractional power of a square matrix, or of every matrix of a stack.\n\nSee also [`fractional_matrix_power`]."]];
   [FunmAPI           ] [funm            ] [funm_f            ] [#[doc = "Evaluates a function of a square matrix, or of every matrix of a stack.\n\nSee also [`funm`]."]];
   [InvAPI            ] [inv             ] [inv_f             ] [#[doc = "Computes the inverse of a square matrix, or of every matrix of a stack.\n\nSee also [`inv`]."]];
   [LdlAPI            ] [ldl             ] [ldl_f             ] [#[doc = "Computes the LDL factorization of a symmetric or Hermitian matrix, or a stack of such matrices.\n\nSee also [`ldl`]."]];
   [LogmAPI           ] [logm            ] [logm_f            ] [#[doc = "Computes the matrix logarithm of a square matrix, or of every matrix of a stack.\n\nSee also [`logm`]."]];
   [LstsqAPI          ] [lstsq           ] [lstsq_f           ] [#[doc = "Solves a linear least-squares problem for a matrix, or for every matrix of a stack.\n\nSee also [`lstsq`]."]];
   [LuAPI             ] [lu              ] [lu_f             ] [#[doc = "Computes the LU decomposition with partial pivoting of a matrix, or of every matrix of a stack.\n\nSee also [`lu`]."]];
   [LuFactorAPI       ] [lu_factor       ] [lu_factor_f       ] [#[doc = "Computes the packed LU factorization with partial pivoting of a matrix, or of every matrix of a stack.\n\nSee also [`lu_factor`]."]];
   [LuSolveAPI        ] [lu_solve        ] [lu_solve_f        ] [#[doc = "Solves a linear system from an LU factorization produced by [`lu_factor`] or [`lu`].\n\nSee also [`lu_solve`]."]];
   [MatrixNormAPI     ] [matrix_norm     ] [matrix_norm_f     ] [#[doc = "Computes the norm of a matrix, or of every matrix of a stack.\n\nSee also [`matrix_norm`]."]];
   [MatrixPowerAPI    ] [matrix_power    ] [matrix_power_f    ] [#[doc = "Raises a square matrix to an integer power, or every matrix of a stack to that power.\n\nSee also [`matrix_power`]."]];
   [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [#[doc = "Computes the numerical rank of a matrix, or of every matrix of a stack.\n\nSee also [`matrix_rank`]."]];
   [PinvAPI           ] [pinv            ] [pinv_f            ] [#[doc = "Computes the Moore-Penrose pseudoinverse of a matrix, or of every matrix of a stack.\n\nSee also [`pinv`]."]];
   [QrAPI             ] [qr              ] [qr_f              ] [#[doc = "Computes the QR factorization of a matrix, or of every matrix of a stack.\n\nSee also [`qr`]."]];
   [SchurAPI          ] [schur           ] [schur_f           ] [#[doc = "Computes the Schur decomposition of a square matrix, or of every matrix of a stack.\n\nSee also [`schur`]."]];
   [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = "Computes the sign and the natural logarithm of the absolute value of the determinant of a square matrix, or of every matrix of a stack.\n\nSee also [`slogdet`]."]];
   [SinhmAPI          ] [sinhm           ] [sinhm_f           ] [#[doc = "Computes the hyperbolic matrix sine of a square matrix, or of every matrix of a stack.\n\nSee also [`sinhm`]."]];
   [SinmAPI           ] [sinm            ] [sinm_f            ] [#[doc = "Computes the matrix sine of a square matrix, or of every matrix of a stack.\n\nSee also [`sinm`]."]];
   [SolveGeneralAPI   ] [solve_general   ] [solve_general_f   ] [#[doc = "Solves a general square linear system `A x = b`, or a stack of such systems.\n\nSee also [`solve_general`]."]];
   [SolveSymmetricAPI ] [solve_symmetric ] [solve_symmetric_f ] [#[doc = "Solves a symmetric or Hermitian system `A x = b`, or a stack of such systems.\n\nSee also [`solve_symmetric`]."]];
   [SolveTriangularAPI] [solve_triangular] [solve_triangular_f] [#[doc = "Solves a triangular linear system `A x = b`, or a stack of such systems.\n\nSee also [`solve_triangular`]."]];
   [SqrtmAPI          ] [sqrtm           ] [sqrtm_f           ] [#[doc = "Computes the principal square root of a square matrix, or of every matrix of a stack.\n\nSee also [`sqrtm`]."]];
   [SVDAPI            ] [svd             ] [svd_f             ] [#[doc = "Computes the singular value decomposition of a matrix, or of every matrix of a stack.\n\nSee also [`svd`]."]];
   [SVDvalsAPI        ] [svdvals         ] [svdvals_f         ] [#[doc = "Computes the singular values of a matrix, or of every matrix of a stack.\n\nSee also [`svdvals`]."]];
   [TanhmAPI          ] [tanhm           ] [tanhm_f           ] [#[doc = "Computes the hyperbolic matrix tangent of a square matrix, or of every matrix of a stack.\n\nSee also [`tanhm`]."]];
   [TanmAPI           ] [tanm            ] [tanm_f            ] [#[doc = "Computes the matrix tangent of a square matrix, or of every matrix of a stack.\n\nSee also [`tanm`]."]];
   [VectorNormAPI     ] [vector_norm     ] [vector_norm_f     ] [#[doc = "Computes the vector norm of a tensor along the chosen axes.\n\nSee also [`vector_norm`]."]];
    ]
    docs
    pub trait LinalgAPI<Inp> {
        /// The output type of the operation.
        type Out;
        /// Runs the operation and returns its result or an error.
        fn func_f(self) -> Result<Self::Out>;
        /// Runs the operation and unwraps the result, panicking on error.
        fn func(self) -> Self::Out
        where
            Self: Sized,
        {
            Self::func_f(self).rstsr_unwrap()
        }
    }
}

duplicate! {
    [
            LinalgAPI            func               func_f             docs;
   [ChoFactorAPI      ] [cho_factor      ] [cho_factor_f      ] [#[doc = "Computes the Cholesky factorization of a Hermitian (or real symmetric) positive-definite matrix in the packed form that [`cho_solve`] takes.\n\nSee also [`cho_factor`]."]];
   [ChoSolveAPI       ] [cho_solve       ] [cho_solve_f       ] [#[doc = "Solves a Hermitian (or real symmetric) positive-definite system `A x = b` from the Cholesky factor produced by [`cho_factor`].\n\nSee also [`cho_solve`]."]];
   [CholeskyAPI       ] [cholesky        ] [cholesky_f        ] [#[doc = "Computes the Cholesky factorization of a Hermitian (or real symmetric) positive-definite matrix, or a stack of such matrices.\n\nSee also [`cholesky`]."]];
   [CosmAPI           ] [cosm            ] [cosm_f            ] [#[doc = "Computes the matrix cosine of a square matrix, or of every matrix of a stack.\n\nSee also [`cosm`]."]];
   [CoshmAPI          ] [coshm           ] [coshm_f           ] [#[doc = "Computes the hyperbolic matrix cosine of a square matrix, or of every matrix of a stack.\n\nSee also [`coshm`]."]];
   [DetAPI            ] [det             ] [det_f             ] [#[doc = "Computes the determinant of a square matrix, or of every matrix of a stack.\n\nSee also [`det`]."]];
   [EigAPI            ] [eig             ] [eig_f             ] [#[doc = "Returns the eigenvalues and the requested eigenvectors of a general (non-Hermitian) square matrix, or a stack of such matrices.\n\nSee also [`eig`]."]];
   [EighAPI           ] [eigh            ] [eigh_f            ] [#[doc = "Returns the eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix, or a stack of such matrices.\n\nSee also [`eigh`]."]];
   [EigvalsAPI        ] [eigvals         ] [eigvals_f         ] [#[doc = "Returns the eigenvalues of a general (non-Hermitian) square matrix, or a stack of such matrices.\n\nSee also [`eigvals`]."]];
   [EigvalshAPI       ] [eigvalsh        ] [eigvalsh_f        ] [#[doc = "Returns the eigenvalues of a real symmetric or complex Hermitian matrix, or a stack of such matrices.\n\nSee also [`eigvalsh`]."]];
   [ExpmAPI           ] [expm            ] [expm_f            ] [#[doc = "Computes the matrix exponential of a square matrix, or of every matrix of a stack.\n\nSee also [`expm`]."]];
   [FractionalMatrixPowerAPI] [fractional_matrix_power] [fractional_matrix_power_f] [#[doc = "Computes the fractional power of a square matrix, or of every matrix of a stack.\n\nSee also [`fractional_matrix_power`]."]];
   [FunmAPI           ] [funm            ] [funm_f            ] [#[doc = "Evaluates a function of a square matrix, or of every matrix of a stack.\n\nSee also [`funm`]."]];
   [InvAPI            ] [inv             ] [inv_f             ] [#[doc = "Computes the inverse of a square matrix, or of every matrix of a stack.\n\nSee also [`inv`]."]];
   [LdlAPI            ] [ldl             ] [ldl_f             ] [#[doc = "Computes the LDL factorization of a symmetric or Hermitian matrix, or a stack of such matrices.\n\nSee also [`ldl`]."]];
   [LogmAPI           ] [logm            ] [logm_f            ] [#[doc = "Computes the matrix logarithm of a square matrix, or of every matrix of a stack.\n\nSee also [`logm`]."]];
   [LstsqAPI          ] [lstsq           ] [lstsq_f           ] [#[doc = "Solves a linear least-squares problem for a matrix, or for every matrix of a stack.\n\nSee also [`lstsq`]."]];
   [LuAPI             ] [lu              ] [lu_f             ] [#[doc = "Computes the LU decomposition with partial pivoting of a matrix, or of every matrix of a stack.\n\nSee also [`lu`]."]];
   [LuFactorAPI       ] [lu_factor       ] [lu_factor_f       ] [#[doc = "Computes the packed LU factorization with partial pivoting of a matrix, or of every matrix of a stack.\n\nSee also [`lu_factor`]."]];
   [LuSolveAPI        ] [lu_solve        ] [lu_solve_f        ] [#[doc = "Solves a linear system from an LU factorization produced by [`lu_factor`] or [`lu`].\n\nSee also [`lu_solve`]."]];
   [MatrixNormAPI     ] [matrix_norm     ] [matrix_norm_f     ] [#[doc = "Computes the norm of a matrix, or of every matrix of a stack.\n\nSee also [`matrix_norm`]."]];
   [MatrixPowerAPI    ] [matrix_power    ] [matrix_power_f    ] [#[doc = "Raises a square matrix to an integer power, or every matrix of a stack to that power.\n\nSee also [`matrix_power`]."]];
   [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [#[doc = "Computes the numerical rank of a matrix, or of every matrix of a stack.\n\nSee also [`matrix_rank`]."]];
   [PinvAPI           ] [pinv            ] [pinv_f            ] [#[doc = "Computes the Moore-Penrose pseudoinverse of a matrix, or of every matrix of a stack.\n\nSee also [`pinv`]."]];
   [QrAPI             ] [qr              ] [qr_f              ] [#[doc = "Computes the QR factorization of a matrix, or of every matrix of a stack.\n\nSee also [`qr`]."]];
   [SchurAPI          ] [schur           ] [schur_f           ] [#[doc = "Computes the Schur decomposition of a square matrix, or of every matrix of a stack.\n\nSee also [`schur`]."]];
   [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = "Computes the sign and the natural logarithm of the absolute value of the determinant of a square matrix, or of every matrix of a stack.\n\nSee also [`slogdet`]."]];
   [SinhmAPI          ] [sinhm           ] [sinhm_f           ] [#[doc = "Computes the hyperbolic matrix sine of a square matrix, or of every matrix of a stack.\n\nSee also [`sinhm`]."]];
   [SinmAPI           ] [sinm            ] [sinm_f            ] [#[doc = "Computes the matrix sine of a square matrix, or of every matrix of a stack.\n\nSee also [`sinm`]."]];
   [SolveGeneralAPI   ] [solve_general   ] [solve_general_f   ] [#[doc = "Solves a general square linear system `A x = b`, or a stack of such systems.\n\nSee also [`solve_general`]."]];
   [SolveSymmetricAPI ] [solve_symmetric ] [solve_symmetric_f ] [#[doc = "Solves a symmetric or Hermitian system `A x = b`, or a stack of such systems.\n\nSee also [`solve_symmetric`]."]];
   [SolveTriangularAPI] [solve_triangular] [solve_triangular_f] [#[doc = "Solves a triangular linear system `A x = b`, or a stack of such systems.\n\nSee also [`solve_triangular`]."]];
   [SqrtmAPI          ] [sqrtm           ] [sqrtm_f           ] [#[doc = "Computes the principal square root of a square matrix, or of every matrix of a stack.\n\nSee also [`sqrtm`]."]];
   [SVDAPI            ] [svd             ] [svd_f             ] [#[doc = "Computes the singular value decomposition of a matrix, or of every matrix of a stack.\n\nSee also [`svd`]."]];
   [SVDvalsAPI        ] [svdvals         ] [svdvals_f         ] [#[doc = "Computes the singular values of a matrix, or of every matrix of a stack.\n\nSee also [`svdvals`]."]];
   [TanhmAPI          ] [tanhm           ] [tanhm_f           ] [#[doc = "Computes the hyperbolic matrix tangent of a square matrix, or of every matrix of a stack.\n\nSee also [`tanhm`]."]];
   [TanmAPI           ] [tanm            ] [tanm_f            ] [#[doc = "Computes the matrix tangent of a square matrix, or of every matrix of a stack.\n\nSee also [`tanm`]."]];
   [VectorNormAPI     ] [vector_norm     ] [vector_norm_f     ] [#[doc = "Computes the vector norm of a tensor along the chosen axes.\n\nSee also [`vector_norm`]."]];
    ]
    docs
    pub fn func_f<Args, Inp>(args: Args) -> Result<<Args as LinalgAPI<Inp>>::Out>
    where
        Args: LinalgAPI<Inp>,
    {
        Args::func_f(args)
    }
}

duplicate! {
    [
            LinalgAPI            func               func_f             docs;
   [ChoFactorAPI      ] [cho_factor      ] [cho_factor_f      ] [#[doc = include_str!("docs/cho_factor.md")]];
   [ChoSolveAPI       ] [cho_solve       ] [cho_solve_f       ] [#[doc = include_str!("docs/cho_solve.md")]];
   [CholeskyAPI       ] [cholesky        ] [cholesky_f        ] [#[doc = include_str!("docs/cholesky.md")]];
   [CosmAPI           ] [cosm            ] [cosm_f            ] [#[doc = include_str!("docs/cosm.md")]];
   [CoshmAPI          ] [coshm           ] [coshm_f           ] [#[doc = include_str!("docs/coshm.md")]];
   [DetAPI            ] [det             ] [det_f             ] [#[doc = include_str!("docs/det.md")]];
   [EigAPI            ] [eig             ] [eig_f             ] [#[doc = include_str!("docs/eig.md")]];
   [EighAPI           ] [eigh            ] [eigh_f            ] [#[doc = include_str!("docs/eigh.md")]];
   [EigvalsAPI        ] [eigvals         ] [eigvals_f         ] [#[doc = include_str!("docs/eigvals.md")]];
   [EigvalshAPI       ] [eigvalsh        ] [eigvalsh_f        ] [#[doc = include_str!("docs/eigvalsh.md")]];
   [ExpmAPI           ] [expm            ] [expm_f            ] [#[doc = include_str!("docs/expm.md")]];
   [FractionalMatrixPowerAPI] [fractional_matrix_power] [fractional_matrix_power_f] [#[doc = include_str!("docs/fractional_matrix_power.md")]];
   [FunmAPI           ] [funm            ] [funm_f            ] [#[doc = include_str!("docs/funm.md")]];
   [InvAPI            ] [inv             ] [inv_f             ] [#[doc = include_str!("docs/inv.md")]];
   [LdlAPI            ] [ldl             ] [ldl_f             ] [#[doc = include_str!("docs/ldl.md")]];
   [LogmAPI           ] [logm            ] [logm_f            ] [#[doc = include_str!("docs/logm.md")]];
   [LstsqAPI          ] [lstsq           ] [lstsq_f           ] [#[doc = include_str!("docs/lstsq.md")]];
   [LuAPI             ] [lu              ] [lu_f             ] [#[doc = include_str!("docs/lu.md")]];
   [LuFactorAPI       ] [lu_factor       ] [lu_factor_f       ] [#[doc = include_str!("docs/lu_factor.md")]];
   [LuSolveAPI        ] [lu_solve        ] [lu_solve_f        ] [#[doc = include_str!("docs/lu_solve.md")]];
   [MatrixNormAPI     ] [matrix_norm     ] [matrix_norm_f     ] [#[doc = include_str!("docs/matrix_norm.md")]];
   [MatrixPowerAPI    ] [matrix_power    ] [matrix_power_f    ] [#[doc = include_str!("docs/matrix_power.md")]];
   [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [#[doc = include_str!("docs/matrix_rank.md")]];
   [PinvAPI           ] [pinv            ] [pinv_f            ] [#[doc = include_str!("docs/pinv.md")]];
   [QrAPI             ] [qr              ] [qr_f              ] [#[doc = include_str!("docs/qr.md")]];
   [SchurAPI          ] [schur           ] [schur_f           ] [#[doc = include_str!("docs/schur.md")]];
   [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = include_str!("docs/slogdet.md")]];
   [SinhmAPI          ] [sinhm           ] [sinhm_f           ] [#[doc = include_str!("docs/sinhm.md")]];
   [SinmAPI           ] [sinm            ] [sinm_f            ] [#[doc = include_str!("docs/sinm.md")]];
   [SolveGeneralAPI   ] [solve_general   ] [solve_general_f   ] [#[doc = include_str!("docs/solve_general.md")]];
   [SolveSymmetricAPI ] [solve_symmetric ] [solve_symmetric_f ] [#[doc = include_str!("docs/solve_symmetric.md")]];
   [SolveTriangularAPI] [solve_triangular] [solve_triangular_f] [#[doc = include_str!("docs/solve_triangular.md")]];
   [SqrtmAPI          ] [sqrtm           ] [sqrtm_f           ] [#[doc = include_str!("docs/sqrtm.md")]];
   [SVDAPI            ] [svd             ] [svd_f             ] [#[doc = include_str!("docs/svd.md")]];
   [SVDvalsAPI        ] [svdvals         ] [svdvals_f         ] [#[doc = include_str!("docs/svdvals.md")]];
   [TanhmAPI          ] [tanhm           ] [tanhm_f           ] [#[doc = include_str!("docs/tanhm.md")]];
   [TanmAPI           ] [tanm            ] [tanm_f            ] [#[doc = include_str!("docs/tanm.md")]];
   [VectorNormAPI     ] [vector_norm     ] [vector_norm_f     ] [#[doc = include_str!("docs/vector_norm.md")]];
    ]
    docs
    pub fn func<Args, Inp>(args: Args) -> <Args as LinalgAPI<Inp>>::Out
    where
        Args: LinalgAPI<Inp>,
    {
        Args::func(args)
    }
}

/* #endregion */

/* #region eig */

/// Result of a general (non-Hermitian) eigenproblem: the eigenvalues `W` and
/// the left (`VL`) and right (`VR`) eigenvector blocks of the requested sides.
///
/// One type describes every form of [`eig`]:
///
/// - `eigenvalues` holds the spectrum of every matrix of the input. Its dtype is always the complex
///   counterpart of the input's real dtype (`Complex<f64>` for an `f64` and for a `c64` input),
///   because a real matrix can have a complex spectrum. The eigenvalues come in the backend's order
///   and are not sorted. For a single matrix the field is 1-D with one entry per eigenvalue; for a
///   stack it carries the batch axes plus one eigenvalue axis, which is the last axis under a
///   [`RowMajor`](rstsr_common::flags::RowMajor) device and the first axis under a
///   [`ColMajor`](rstsr_common::flags::ColMajor) one. The [`Homogeneous`] form replaces that
///   eigenvalue axis by the two axes of the `(alpha, beta)` pair, so the field keeps the rank of
///   the input.
/// - `left` holds the left eigenvectors and `right` the right ones. A side that the form did not
///   request is `None`: [`EigSide::None`] requests neither side, [`EigSide::Left`] and
///   [`EigSide::Right`] request one, [`EigSide::Both`] requests both, and the bare `eig(a)` form
///   requests [`EigSide::Right`]. `DeviceFaer` never returns a left block, and `DeviceCuda` and
///   `DeviceHip` refuse a left or a both-sided request, so on those devices `left` is always
///   `None`.
/// - A present block has the dtype of `eigenvalues` and the shape of the input, with the matrix
///   axes in the same position as in the input. For a single matrix, `right[[i, j]]` is component
///   `i` of the eigenvector belonging to `eigenvalues[[j]]`, and `left` is indexed the same way.
///   [`eig`] documents the normalization and the non-uniqueness of these columns.
///
/// Ownership: every field is freshly allocated, and none of them aliases an input. The inputs of
/// [`eig`] are scratch, so a mutable or owned input may be destroyed by the driver; the fields
/// never write back into it.
///
/// # Tuple conversions
///
/// - `EigResult<W, VL, VR>` converts to and from the tuple `(W, VL, VR)` in both directions. Both
///   conversions are infallible and keep the `Option` fields as they are.
/// - `EigResult<W, Option<T>, Option<T>>` converts to `(W, T)`. This panics when both sides are
///   present (convert to `(W, T, T)` instead) and when neither is (read `.eigenvalues` directly).
///   The default form, which returns the right block only, gives `(w, vr)`.
/// - `EigResult<W, Option<T>, Option<T>>` converts to `(W, T, T)`. This panics unless both sides
///   are present.
///
/// The struct has no derives of its own; its fields are public.
///
/// See also [`eig`], [`eigvals`], [`EigSide`], [`Homogeneous`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct EigResult<W, VL, VR> {
    /// The spectrum of every input matrix, complex dtype, backend order.
    pub eigenvalues: W,
    /// The left eigenvector block, or `None` when it was not requested.
    pub left: VL,
    /// The right eigenvector block, or `None` when it was not requested.
    pub right: VR,
}

impl<W, VL, VR> From<(W, VL, VR)> for EigResult<W, VL, VR> {
    fn from((eigenvalues, left, right): (W, VL, VR)) -> Self {
        Self { eigenvalues, left, right }
    }
}

impl<W, VL, VR> From<EigResult<W, VL, VR>> for (W, VL, VR) {
    fn from(eig_result: EigResult<W, VL, VR>) -> Self {
        (eig_result.eigenvalues, eig_result.left, eig_result.right)
    }
}

impl<W, T> From<EigResult<W, Option<T>, Option<T>>> for (W, T) {
    /// Destructures a one-sided result into `(eigenvalues, eigenvectors)`.
    ///
    /// # Panics
    ///
    /// Panics when both sides are present (use the `(W, T, T)` conversion) or
    /// neither is (the spectrum is still available as `.eigenvalues`).
    fn from(eig_result: EigResult<W, Option<T>, Option<T>>) -> Self {
        let EigResult { eigenvalues, left, right } = eig_result;
        match (left, right) {
            (Some(v), None) => (eigenvalues, v),
            (None, Some(v)) => (eigenvalues, v),
            (Some(_), Some(_)) => panic!("EigResult: both eigenvector sides are present; convert to (W, T, T) instead"),
            (None, None) => panic!("EigResult: no eigenvector side is present; read `eigenvalues` directly"),
        }
    }
}

impl<W, T> From<EigResult<W, Option<T>, Option<T>>> for (W, T, T) {
    /// Destructures a two-sided result into `(eigenvalues, left, right)`.
    ///
    /// # Panics
    ///
    /// Panics unless both sides are present.
    fn from(eig_result: EigResult<W, Option<T>, Option<T>>) -> Self {
        let EigResult { eigenvalues, left, right } = eig_result;
        match (left, right) {
            (Some(vl), Some(vr)) => (eigenvalues, vl, vr),
            (Some(_), None) => panic!("EigResult: only the left eigenvectors are present; convert to (W, T) instead"),
            (None, Some(_)) => panic!("EigResult: only the right eigenvectors are present; convert to (W, T) instead"),
            (None, None) => panic!("EigResult: no eigenvector side is present; read `eigenvalues` directly"),
        }
    }
}

/// Which eigenvector blocks [`eig`] returns.
///
/// The default is [`EigSide::Right`], the NumPy `eig` convention `A v = λ v`.
/// [`EigSide::Left`] returns `u` with `uᴴ A = λ uᴴ` (the SciPy
/// `left=True, right=False` form), [`EigSide::Both`] returns the two blocks, and
/// [`EigSide::None`] returns the spectrum alone, as [`eigvals`] does.
///
/// The side slot of [`eig`] accepts the enum, the strings `"none"`, `"left"`,
/// `"right"` and `"both"` (any other string is refused with `InvalidValue`), and
/// [`FlagSide::L`] / [`FlagSide::R`], which convert to [`EigSide::Left`] and
/// [`EigSide::Right`]. [`eigvals`] has no side slot: it always runs with
/// [`EigSide::None`].
///
/// Availability: the six CPU BLAS devices implement every side. `DeviceFaer`
/// takes the bare `eig(a)` form only, which returns the right block and leaves
/// `left` as `None`. `DeviceCuda` and `DeviceHip` implement [`EigSide::Right`]
/// and [`EigSide::None`] and refuse [`EigSide::Left`] and [`EigSide::Both`] at
/// run time with `UnImplemented`.
///
/// `#[non_exhaustive]`: further sides (if any) can be added without a
/// breaking change.
///
/// See also [`eig`], [`eigvals`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EigSide {
    /// Neither block: the eigenvalues only.
    None,
    /// Left eigenvectors only: `u(j)ᴴ A = λ(j) u(j)ᴴ`.
    Left,
    /// Right eigenvectors only: `A v(j) = λ(j) v(j)` (the default).
    #[default]
    Right,
    /// Both the left and the right eigenvectors.
    Both,
}

impl EigSide {
    /// Whether the left eigenvector block is requested.
    pub fn wants_left(self) -> bool {
        matches!(self, EigSide::Left | EigSide::Both)
    }

    /// Whether the right eigenvector block is requested.
    pub fn wants_right(self) -> bool {
        matches!(self, EigSide::Right | EigSide::Both)
    }
}

impl TryFrom<&str> for EigSide {
    type Error = Error;
    fn try_from(s: &str) -> Result<Self> {
        match s {
            "none" => Ok(EigSide::None),
            "left" => Ok(EigSide::Left),
            "right" => Ok(EigSide::Right),
            "both" => Ok(EigSide::Both),
            _ => Err(rstsr_error!(InvalidValue, "invalid eig side '{s}'")),
        }
    }
}

impl FromStr for EigSide {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::try_from(s)
    }
}

impl From<FlagSide> for EigSide {
    fn from(side: FlagSide) -> Self {
        match side {
            FlagSide::L => EigSide::Left,
            FlagSide::R => EigSide::Right,
        }
    }
}

/// Marker for the SciPy `homogeneous_eigvals=True` form of [`eig`] and
/// [`eigvals`]: the eigenvalues come as the `(alpha, beta)` pair instead of the
/// quotient, so that `lambda = alpha / beta` is never divided out.
///
/// The pair takes the place of the eigenvalue axis: with `N` the matrix size the
/// spectrum has the two inner axes `(2, N)`, which are the last two axes under a
/// [`RowMajor`](rstsr_common::flags::RowMajor) device and the first two under a
/// [`ColMajor`](rstsr_common::flags::ColMajor) one, so the field keeps the rank
/// of the input. The first of the two axes holds `alpha` and the second `beta`.
/// For a single matrix under [`RowMajor`](rstsr_common::flags::RowMajor),
/// `w[[0, j]]` is `alpha(j)` and `w[[1, j]]` is `beta(j)`.
///
/// For the standard problem `beta` is identically `1`. For the generalized
/// problem `A v = lambda B v` the pair is the LAPACK `(alpha, beta)`
/// representation, where a singular `b` gives `beta(j) = 0` for some `j`; the
/// non-homogeneous form then reports `inf` or `NaN` instead, as [`eig`]
/// documents.
///
/// The marker is a unit struct, so it is passed by value:
/// `eig((a, Homogeneous))` and `eigvals((a, Homogeneous))`. It is implemented by
/// the CPU BLAS devices and by CUDA/HIP, and it has no `DeviceFaer` form.
///
/// See also [`eig`], [`eigvals`], [`EigResult`].
#[allow(rustdoc::redundant_explicit_links)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Homogeneous;

/* #endregion */

/* #region eigh */

/// Result of [`eigh`]: the eigenvalues and the matching eigenvector block.
///
/// One type describes every form of [`eigh`]:
///
/// - `eigenvalues` holds the real eigenvalues of every matrix of the input, in ascending order,
///   each repeated according to its multiplicity. Its dtype is the real counterpart of the input
///   dtype. For a single matrix it is a 1-D tensor with one entry per eigenvalue; for a stack it
///   carries the batch axes plus one eigenvalue axis, which is the last axis under a
///   [`RowMajor`](rstsr_common::flags::RowMajor) device and the first axis under a
///   [`ColMajor`](rstsr_common::flags::ColMajor) one.
/// - `eigenvectors` holds the eigenvectors in the input dtype, with the matrix axes in the same
///   position as in the input and the batch axes around them. For a single matrix,
///   `eigenvectors[[i, j]]` is component `i` of the eigenvector belonging to `eigenvalues[[j]]`.
///   For the standard problem the columns are orthonormal; [`eigh`] documents the generalized
///   conventions.
///
/// Ownership: both fields are freshly allocated when the input is read-only.
/// Faer consumes an owned standard-form input and freshly allocates both
/// fields. On CPU BLAS devices and CUDA/HIP, a mutable view or an owned tensor
/// passed as `a` of the standard problem receives the eigenvectors, and that
/// same tensor is returned in `eigenvectors`.
///
/// # Tuple conversions
///
/// `EighResult<W, V>` converts to and from the tuple `(W, V)`:
/// `let (w, v) = result.into();` and `EighResult::from((w, v))`. Both
/// conversions are infallible: the type has no optional field, and neither
/// conversion has a panic condition.
///
/// See also [`eigh`], [`eigvalsh`], [`EighArgs`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct EighResult<W, V> {
    /// Eigenvalues of every input matrix, real dtype, ascending order.
    pub eigenvalues: W,
    /// Eigenvector block belonging to `eigenvalues`, input dtype.
    pub eigenvectors: V,
}

impl<W, V> From<(W, V)> for EighResult<W, V> {
    fn from((vals, vecs): (W, V)) -> Self {
        Self { eigenvalues: vals, eigenvectors: vecs }
    }
}

impl<W, V> From<EighResult<W, V>> for (W, V) {
    fn from(eigh_result: EighResult<W, V>) -> Self {
        (eigh_result.eigenvalues, eigh_result.eigenvectors)
    }
}

/// Built argument record of the [`EighArgs`] builder, consumed by the `eigh`
/// and `eigvalsh` dispatch families.
///
/// A typical call is `EighArgs::default().a(a.view()).build()?`. The record
/// holds borrowed tensor references — an immutable or a mutable view, never an
/// owned tensor — so it cannot outlive the tensors it borrows: `'a` is the
/// lifetime of `a` and `'b` that of `b`. Both operands are 2-D; the record has
/// no stacked form.
///
/// - `a` (required): the matrix. Omitting it fails at build time with a builder error; every other
///   field has a default.
/// - `b` (optional, default `None`): the second matrix of the generalized problem.
/// - `uplo` (default `None`): the triangle that is read. `None` resolves to
///   [`Lower`](rstsr_common::flags::Lower) on a [`RowMajor`](rstsr_common::flags::RowMajor) device
///   and [`Upper`](rstsr_common::flags::Upper) on a [`ColMajor`](rstsr_common::flags::ColMajor)
///   one.
/// - `eigvals_only` (default `false`): [`eigh`] requires `false` and [`eigvalsh`] requires `true`;
///   the other value is refused at run time with `InvalidValue`.
/// - `eig_type` (default `1`): the LAPACK `ITYPE` of the generalized problem. The anchors validate
///   it in their tuple forms; this record forwards it to the backend, which refuses an out-of-range
///   value at run time.
/// - `subset_by_index`, `subset_by_value` (default `None`): accepted by the builder, refused at run
///   time with `UnImplemented`, because no driver computes a subset.
/// - `driver` (default `None`): CPU BLAS accepts `"ev"` or `"evd"` for the standard problem and
///   `"gv"` or `"gvd"` for the generalized one. CUDA/HIP accept only `"evd"` and `"gvd"`. The
///   defaults are `"evd"` and `"gvd"`; any other value is refused at run time with `InvalidValue`.
///
/// Ownership:
///
/// - a read-only `a` is left untouched, and the outputs are freshly allocated;
/// - on a successful call, a mutable `a` is written through by [`eigh`], which returns the
///   eigenvectors in it (also when the solve runs in a work copy); under [`eigvalsh`] it is
///   scratch, with unspecified contents after the call;
/// - a mutable `b` is scratch: when it is used in place, its contents after the call are
///   unspecified and must not be read, and when the solve runs in a work copy the caller's `b` is
///   left untouched. Pass a read-only `b` when its values are needed afterwards.
///
/// The `eigh` and `eigvalsh` dispatch accepts this record and the [`EighArgs`] builder on CPU BLAS
/// devices and CUDA/HIP; the Faer device provides no builder form.
///
/// See also [`EighArgs`], [`eigh`], [`eigvalsh`].
#[allow(rustdoc::redundant_explicit_links)]
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
pub struct EighArgs_<'a, 'b, B, T>
where
    T: BlasFloat,
    B: DeviceAPI<T>,
{
    #[builder(setter(into))]
    /// The matrix (required).
    pub a: TensorReference<'a, T, B, Ix2>,
    #[builder(setter(into, strip_option), default = "None")]
    /// The second matrix of the generalized problem.
    pub b: Option<TensorReference<'b, T, B, Ix2>>,

    #[builder(setter(into), default = "None")]
    /// The triangle that is read; `None` follows the device default order.
    pub uplo: Option<FlagUpLo>,
    #[builder(setter(into), default = false)]
    /// Eigenvalues only; `false` for `eigh`, `true` for `eigvalsh`.
    pub eigvals_only: bool,
    #[builder(setter(into), default = 1)]
    /// LAPACK `ITYPE` of the generalized problem, forwarded to the driver.
    pub eig_type: i32,
    #[builder(setter(into, strip_option), default = "None")]
    /// Not implemented: a set value is refused with `UnImplemented` (no driver computes a subset).
    pub subset_by_index: Option<(usize, usize)>,
    #[builder(setter(into, strip_option), default = "None")]
    /// Not implemented: refused like `subset_by_index`.
    pub subset_by_value: Option<(T::Real, T::Real)>,
    #[builder(setter(into, strip_option), default = "None")]
    /// LAPACK driver name; `None` selects `"evd"` or `"gvd"`.
    pub driver: Option<&'static str>,
}

/// Builder for the argument record [`EighArgs_`] of the `eigh` and `eigvalsh`
/// families.
///
/// `EighArgs` is the user-facing alias of the builder type that `derive_builder`
/// generates from [`EighArgs_`], which is named `EighArgs_Builder`. Assemble
/// the arguments with `EighArgs::default()`, set fields with the owned-pattern
/// setters, and finish with `build()`, which returns the [`EighArgs_`] record
/// or a builder error when the required field `a` is missing. The `eigh` and
/// `eigvalsh` dispatch also accepts the builder itself, which builds the record
/// internally.
///
/// This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
/// and `openblas`.
///
/// ```rust
/// # use rstsr::prelude::*;
/// # use rstsr::prelude::linalg::EighArgs;
/// # let device = DeviceOpenBLAS::default();
/// let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
/// let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();
/// let standard = rt::linalg::eigh(EighArgs::default().a(a.view()).build().unwrap());
/// println!("{}", standard.eigenvalues);
/// // [ 1 3]
/// let generalized = rt::linalg::eigh(EighArgs::default().a(a.view()).b(b.view()).driver("gvd").build().unwrap());
/// println!("{}", generalized.eigenvalues);
/// // [ 0.25 0.75]
/// ```
///
/// Field defaults, accepted values, and the build-time/runtime distinction are
/// documented on [`EighArgs_`]. The operands are 2-D; on a successful call,
/// [`eigh`] writes the eigenvectors into a mutable `a`, while [`eigvalsh`] uses
/// it as scratch.
///
/// See also [`eigh`], [`eigvalsh`], [`EighArgs_`], [`EighResult`].
pub type EighArgs<'a, 'b, B, T> = EighArgs_Builder<'a, 'b, B, T>;

/* #endregion */

/* #region pinv */

/// Result of [`pinv`]: the Moore-Penrose pseudoinverse and the numerical rank
/// that the cutoff produced.
///
/// One type describes every form of [`pinv`]:
///
/// - `pinv` holds the pseudoinverse of every matrix of the input, in the dtype of the input. With
///   `M`-by-`N` slices it has shape `(..., N, M)` under a
///   [`RowMajor`](rstsr_common::flags::RowMajor) device and `(N, M, ...)` under a
///   [`ColMajor`](rstsr_common::flags::ColMajor) one, so the matrix axes are transposed against the
///   input and the batch axes keep their position.
/// - `rank` is a plain `usize`, not a tensor: it is the largest per-matrix rank of the stack, so a
///   stack whose slices have different ranks reports their maximum. For a single matrix it is that
///   matrix's rank. [`pinv`] documents the cutoff that defines it, and a zero-size matrix axis
///   gives `rank = 0` with a zero-filled `pinv`.
///
/// Ownership: `pinv` is freshly allocated and never aliases the input, which [`pinv`] never writes
/// through.
///
/// # Tuple conversions
///
/// `PinvResult<T>` converts to and from the tuple `(T, usize)` in both directions. Both conversions
/// are infallible.
///
/// The struct has no derives of its own; its fields are public.
///
/// See also [`pinv`], [`PinvRtol`], [`matrix_rank`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct PinvResult<T> {
    /// The pseudoinverse of every input matrix, input dtype, transposed matrix axes.
    pub pinv: T,
    /// The largest per-matrix numerical rank of the stack.
    pub rank: usize,
}

impl<T> From<(T, usize)> for PinvResult<T> {
    fn from((pinv, rank): (T, usize)) -> Self {
        Self { pinv, rank }
    }
}

impl<T> From<PinvResult<T>> for (T, usize) {
    fn from(pinv_result: PinvResult<T>) -> Self {
        (pinv_result.pinv, pinv_result.rank)
    }
}

/// Relative tolerance of the two-argument form of [`pinv`]: a singular value at
/// or below `atol + rtol * s_max` is treated as zero, where `s_max` is the
/// largest singular value of that matrix and `atol` is `0` in this form.
///
/// This enum is the tolerance type of `pinv((a, rtol))`, which only `DeviceFaer`
/// implements. The CPU BLAS devices and CUDA/HIP take the two scalars of
/// `pinv((a, atol, rtol))` instead, with the same cutoff rule and the same
/// default; [`pinv`] documents the forms of each device.
///
/// - [`None`](PinvRtol::None), the default, which `()` and `None` also produce: the default
///   relative tolerance `max(M, N) * eps`, with `eps` the machine epsilon of the input's real
///   dtype.
/// - [`Float`](PinvRtol::Float): one relative tolerance for every matrix, a scalar of the input's
///   own real type.
/// - [`Array`](PinvRtol::Array): one tolerance per matrix. A 0-d tensor applies to every matrix;
///   any other shape must broadcast to the batch shape in device order. The tensor must live on the
///   same device as the input, which is checked with `DeviceMismatch`, and both checks run before
///   an empty input can skip them. On `DeviceFaer` an unbatched input with a zero-size matrix axis
///   returns before the tolerance shape is compared with the batch, so a tolerance that does not
///   fit that batch is not reported there.
///
/// A scalar carries no device; an array does, so the two cannot share one
/// representation.
///
/// **Order notice.** The matrix axes are the last two under
/// [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
/// [`ColMajor`](rstsr_common::flags::ColMajor); all remaining axes form the batch. The batch shape
/// is therefore `shape(x)[:-2]` under [`RowMajor`](rstsr_common::flags::RowMajor) and `shape(x)[2:]`
/// under [`ColMajor`](rstsr_common::flags::ColMajor). An [`Array`](PinvRtol::Array) tolerance
/// broadcasts to that batch shape with right alignment under
/// [`RowMajor`](rstsr_common::flags::RowMajor), which is NumPy's rule, and left alignment under
/// [`ColMajor`](rstsr_common::flags::ColMajor).
///
/// `TR` is the input's real scalar type (`T::Real`) and `B` its device. `From`
/// converts the scalar, array, `()`, and `None` forms, so `pinv((x, 1e-8))`,
/// `pinv((x, rtol_array))`, and `pinv((x, None))` all resolve. A scalar is taken
/// as the input's own real type: with an `f32` input a bare literal such as
/// `1e-8` infers to `f32`, while a typed `f64` value does not convert.
///
/// See also [`pinv`], [`PinvResult`], [`MatrixRankRtol`].
#[allow(rustdoc::redundant_explicit_links)]
pub enum PinvRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    /// The default tolerance `max(M, N) * eps`.
    None,
    /// One tolerance for every matrix — a scalar of the input's real type.
    Float(TR),
    /// A 0-d tolerance applies to every matrix; any other shape must broadcast
    /// to the batch shape in device order.
    Array(Tensor<TR, B, IxD>),
}

// not derived: `#[derive(Default)]` would add spurious `TR: Default, B: Default` bounds
#[allow(clippy::derivable_impls)]
impl<TR, B> Default for PinvRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    fn default() -> Self {
        Self::None
    }
}

impl<TR, B> From<Tensor<TR, B, IxD>> for PinvRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    fn from(rtol: Tensor<TR, B, IxD>) -> Self {
        Self::Array(rtol)
    }
}

// the scalar overload is written per real type, not as a generic `From<TR>`:
// a generic impl would overlap `From<()>`/`From<Option<()>>` at `TR = ()`
impl<B> From<f32> for PinvRtol<f32, B>
where
    B: DeviceRawAPI<f32>,
{
    fn from(rtol: f32) -> Self {
        Self::Float(rtol)
    }
}

impl<B> From<f64> for PinvRtol<f64, B>
where
    B: DeviceRawAPI<f64>,
{
    fn from(rtol: f64) -> Self {
        Self::Float(rtol)
    }
}

impl<TR, B> From<()> for PinvRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    fn from(_: ()) -> Self {
        Self::None
    }
}

impl<TR, B> From<Option<()>> for PinvRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    /// `None` is equivalent to `()`: both request the default tolerance.
    fn from(_: Option<()>) -> Self {
        Self::None
    }
}

/* #endregion */

/* #region lstsq */

/// Result of a least-squares solve: the solution `x`, the residual
/// sum-of-squares per right-hand side, the numerical rank and the singular
/// values.
///
/// One type describes every form of [`lstsq`]. With `M`-by-`N` slices of `a`
/// and a matrix right-hand side `b` of `K` columns:
///
/// - `x` holds the solution, in the dtype of the input. It has shape `(..., N, K)` under a
///   [`RowMajor`](rstsr_common::flags::RowMajor) device and `(N, K, ...)` under a
///   [`ColMajor`](rstsr_common::flags::ColMajor) one. A vector right-hand side of shape `(..., M)`
///   squeezes the right-hand-side axis, so `x` has shape `(..., N)` or `(N, ...)`.
/// - `s` holds the singular values of `a` in the real counterpart of the input dtype, in descending
///   order, with shape `(..., min(M, N))` or `(min(M, N), ...)`.
/// - `rank` holds one numerical rank per matrix, of dtype `usize`, with the batch shape of the
///   broadcast inputs (a 0-d tensor for a single matrix).
/// - `residuals` holds the column sums of squares of `b - a x`, in the real counterpart of the
///   input dtype. It has shape `(..., K)` for a matrix right-hand side and the batch shape for a
///   vector right-hand side, and it is empty, with a zero-length axis in the right-hand-side
///   position, when `M <= N`.
///
/// A slice contributes residuals only when it is tall and full rank (`M > N` and `rank == N`): a
/// tall slice with `rank < N` gives `NaN` in every entry, and a slice with `M <= N` contributes
/// nothing because the axis is empty. The SciPy rule applies, while NumPy returns an empty array in
/// both cases.
///
/// Ownership: all four fields are freshly allocated and never alias an input. `b` is only read. An
/// owned or mutable `a` may be consumed in place, as [`lstsq`] documents.
///
/// # Tuple conversions
///
/// `LstsqResult<X, Res, Rank, S>` converts to and from the tuple `(X, Res, Rank, S)` in both
/// directions. Both conversions are infallible.
///
/// The struct has no derives of its own; its fields are public.
///
/// See also [`lstsq`], [`LstsqAPI`], [`pinv`], [`matrix_rank`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct LstsqResult<X, Res, Rank, S> {
    /// The least-squares solution of every slice, input dtype.
    pub x: X,
    /// The column sums of squares of `b - a x`, real dtype, empty when `M <= N`.
    pub residuals: Res,
    /// The numerical rank of every slice, dtype `usize`.
    pub rank: Rank,
    /// The singular values of every slice, real dtype, descending.
    pub s: S,
}

impl<X, Res, Rank, S> From<(X, Res, Rank, S)> for LstsqResult<X, Res, Rank, S> {
    fn from((x, residuals, rank, s): (X, Res, Rank, S)) -> Self {
        Self { x, residuals, rank, s }
    }
}

impl<X, Res, Rank, S> From<LstsqResult<X, Res, Rank, S>> for (X, Res, Rank, S) {
    fn from(lstsq_result: LstsqResult<X, Res, Rank, S>) -> Self {
        (lstsq_result.x, lstsq_result.residuals, lstsq_result.rank, lstsq_result.s)
    }
}

/* #endregion */

/* #region ldl */

/// Result of an LDL factorization: the permuted unit triangular outer factor
/// `lu`, the block diagonal `d` and the row permutation `perm`.
///
/// One type describes the result of [`ldl`] in the SciPy `ldl` convention:
/// `A = lu @ d @ luᴴ`, or `A = lu @ d @ luᵀ` for a complex symmetric input
/// (`hermitian = false`). `lu[perm, :]` is the unit triangular outer factor:
/// lower triangular when `uplo` is [`Lower`](rstsr_common::flags::Lower), upper triangular when it
/// is [`Upper`](rstsr_common::flags::Upper), and zero outside that triangle. `lu` itself is dense;
/// before the row permutation is applied it is in general neither unit-diagonal
/// nor triangular.
///
/// With `N` the matrix size, `lu` and `d` have the shape of the input: `(..., N,
/// N)` under a [`RowMajor`](rstsr_common::flags::RowMajor) device and `(N, N, ...)` under a
/// [`ColMajor`](rstsr_common::flags::ColMajor) one. `perm` has one axis fewer than the input: `(..., N)`
/// under [`RowMajor`](rstsr_common::flags::RowMajor) and `(N, ...)` under [`ColMajor`](rstsr_common::flags::ColMajor). It holds
/// 0-based row indices of dtype `usize`.
///
/// `d` is dense and zero outside its blocks. It carries 1x1 and 2x2 blocks in
/// factored order: Hermitian blocks (real diagonal, conjugate off-diagonals)
/// for a complex Hermitian input, and symmetric blocks for a complex symmetric
/// one.
///
/// Ownership: all three fields are freshly allocated, and none of them aliases
/// the input. The input `a` of [`ldl`] is scratch: a read-only input is copied,
/// an owned or in-order mutable input is overwritten, and an off-order mutable
/// input is left untouched.
///
/// A slice whose `d` has an exactly-zero pivot factors completely: the result
/// is singular, not an error.
///
/// # Tuple conversions
///
/// `LdlResult<LU, D, Perm>` converts to and from the tuple `(LU, D, Perm)` in
/// both directions. Both conversions are infallible.
///
/// See also [`ldl`], [`solve_symmetric`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct LdlResult<LU, D, Perm> {
    /// The permuted outer factor; `lu[perm, :]` is unit triangular.
    pub lu: LU,
    /// The block diagonal factor, dense and zero outside its 1x1 and 2x2 blocks.
    pub d: D,
    /// The 0-based row permutation, dtype `usize`.
    pub perm: Perm,
}

impl<LU, D, Perm> From<(LU, D, Perm)> for LdlResult<LU, D, Perm> {
    fn from((lu, d, perm): (LU, D, Perm)) -> Self {
        Self { lu, d, perm }
    }
}

impl<LU, D, Perm> From<LdlResult<LU, D, Perm>> for (LU, D, Perm) {
    fn from(ldl_result: LdlResult<LU, D, Perm>) -> Self {
        (ldl_result.lu, ldl_result.d, ldl_result.perm)
    }
}

/* #endregion */

/* #region lu */

/// Result of an LU decomposition: the row permutation, the unit lower
/// trapezoidal factor `L` and the upper trapezoidal `U`.
///
/// One type describes every form of [`lu`]: `A = L[P] @ U`, equivalently
/// `A = Π L U` where `Π` is the permutation matrix with `Π[i, p[i]] = 1` (the
/// SciPy `lu(a, p_indices=True)` convention). With `K = min(M, N)`, `p` has
/// shape `(..., M)`, `l` `(..., M, K)` and `u` `(..., K, N)` under a
/// [`RowMajor`](rstsr_common::flags::RowMajor) device; under a [`ColMajor`](rstsr_common::flags::ColMajor) device the matrix
/// axes lead and `p` has shape `(M, ...)`.
///
/// - `p` holds 0-based row indices of dtype `usize`. Row `i` of `Π L` is row `p[i]` of `L`.
/// - `l` is unit lower trapezoidal: the diagonal entries are `1`, and the rows beyond `K` hold the
///   multipliers of the eliminated rows.
/// - `u` is upper trapezoidal.
/// - In the `permute_l` form of [`lu`], `p` is `None` and `l` is the already permuted `Π L`, so
///   that `A = L @ U`. `Π L` is not triangular in general.
///
/// Ownership: all three fields are freshly allocated, and none of them aliases
/// the input. The input `a` of [`lu`] is scratch: a read-only input is left
/// untouched, an owned or in-order mutable input is overwritten with the packed
/// factors, and an off-order mutable input is left untouched.
///
/// # Tuple conversions
///
/// - `LuResult<P, L, U>` converts to and from `(P, L, U)` in both directions, infallibly.
/// - `LuResult<Option<P>, L, U>` converts to `(P, L, U)`. This panics when `p` is `None` (the
///   `permute_l` form); convert to `(L, U)` instead.
/// - `LuResult<Option<P>, L, U>` converts to `(L, U)`. This panics when `p` is present, because the
///   two-tuple would drop the permutation; convert to `(P, L, U)` instead.
///
/// The struct has no derives of its own; its fields are public.
///
/// See also [`lu`], [`LuFactorResult`], [`lu_solve`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct LuResult<P, L, U> {
    /// The 0-based row permutation, or `None` for the `permute_l` form.
    pub p: P,
    /// The unit lower trapezoidal factor, or `Π L` for the `permute_l` form.
    pub l: L,
    /// The upper trapezoidal factor.
    pub u: U,
}

impl<P, L, U> From<(P, L, U)> for LuResult<P, L, U> {
    fn from((p, l, u): (P, L, U)) -> Self {
        Self { p, l, u }
    }
}

impl<P, L, U> From<LuResult<P, L, U>> for (P, L, U) {
    fn from(lu_result: LuResult<P, L, U>) -> Self {
        (lu_result.p, lu_result.l, lu_result.u)
    }
}

impl<P, L, U> From<LuResult<Option<P>, L, U>> for (P, L, U) {
    /// Destructures an unpermuted result into `(p, l, u)`.
    ///
    /// # Panics
    ///
    /// Panics when `p` is `None` (the `permute_l` form); convert to `(L, U)`
    /// instead.
    fn from(lu_result: LuResult<Option<P>, L, U>) -> Self {
        let LuResult { p, l, u } = lu_result;
        match p {
            Some(p) => (p, l, u),
            None => panic!("LuResult: the factors are permuted (permute_l); convert to (L, U) instead"),
        }
    }
}

impl<P, L, U> From<LuResult<Option<P>, L, U>> for (L, U) {
    /// Destructures a permuted result into `(pl, u)`.
    ///
    /// # Panics
    ///
    /// Panics when `p` is present: the 2-tuple would drop the permutation.
    /// Convert to `(P, L, U)` instead.
    fn from(lu_result: LuResult<Option<P>, L, U>) -> Self {
        let LuResult { p, l, u } = lu_result;
        match p {
            None => (l, u),
            Some(_) => panic!("LuResult: the factors are not permuted; convert to (P, L, U) instead"),
        }
    }
}

/// Result of a packed LU factorization: the factors `lu` in one matrix and the pivot indices `piv`.
///
/// One type describes the result of [`lu_factor`] in the SciPy `lu_factor`
/// convention. Together the two fields are the packed factor form that
/// [`lu_solve`] takes.
///
/// - `lu` has the shape and dtype of the input, `(..., M, N)` under a
///   [`RowMajor`](rstsr_common::flags::RowMajor) device and `(M, N, ...)` under a
///   [`ColMajor`](rstsr_common::flags::ColMajor) one. It holds `U` in its upper triangle (diagonal
///   included) and the multipliers of the unit lower trapezoidal `L` strictly below it; the unit
///   diagonal of `L` is not stored.
/// - `piv` holds 0-based indices of dtype `usize`, `K = min(M, N)` per slice: `(..., K)` under
///   [`RowMajor`](rstsr_common::flags::RowMajor) and `(K, ...)` under
///   [`ColMajor`](rstsr_common::flags::ColMajor). Entry `i` is the row that was interchanged with
///   row `i` at step `i`. This is a swap sequence, not the row permutation `p` of [`LuResult`].
///
/// Ownership: `piv` is always freshly allocated. `lu` is freshly allocated for a
/// read-only input; for an owned or mutable input it is that input, factored in
/// place or through a work buffer that is written back.
///
/// A singular input is not an error: the factorization completes and `lu`
/// carries an exactly zero pivot.
///
/// # Tuple conversions
///
/// `LuFactorResult<LU, Piv>` converts to and from the tuple `(LU, Piv)` in both
/// directions. Both conversions are infallible.
///
/// See also [`lu_factor`], [`lu_solve`], [`LuResult`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct LuFactorResult<LU, Piv> {
    /// The packed factors: `U` on and above the diagonal, the multipliers of `L` below it.
    pub lu: LU,
    /// The 0-based pivot swap sequence, dtype `usize`.
    pub piv: Piv,
}

impl<LU, Piv> From<(LU, Piv)> for LuFactorResult<LU, Piv> {
    fn from((lu, piv): (LU, Piv)) -> Self {
        Self { lu, piv }
    }
}

impl<LU, Piv> From<LuFactorResult<LU, Piv>> for (LU, Piv) {
    fn from(lu_factor_result: LuFactorResult<LU, Piv>) -> Self {
        (lu_factor_result.lu, lu_factor_result.piv)
    }
}

/* #endregion */

/* #region cholesky_factor */

/// The packed result of [`cho_factor`], the SciPy `cho_factor` object.
///
/// One type describes the result of [`cho_factor`], which [`cho_solve`] takes
/// directly.
///
/// - `c` has the shape and dtype of the input: `(..., N, N)` under a
///   [`RowMajor`](rstsr_common::flags::RowMajor) device and `(N, N, ...)` under a
///   [`ColMajor`](rstsr_common::flags::ColMajor) one. The Cholesky factor of each square slice sits
///   in its `uplo` triangle. The other triangle is zero when the input was read-only, and keeps the
///   input's values when an owned or mutable input was factored (in place or through a work
///   buffer).
/// - `uplo` is the resolved triangle, [`Lower`](rstsr_common::flags::Lower) or
///   [`Upper`](rstsr_common::flags::Upper), never an absent value: it is the flag that was passed,
///   or the device-order default of [`cho_factor`].
///
/// [`cho_solve`] reads only the `uplo` triangle of `c`, so the content of the
/// other triangle never affects a solve.
///
/// Ownership: `c` is freshly allocated, and contiguous in device order, for a
/// read-only input. For an owned or mutable input, `c` is that input, factored
/// in place or through a work buffer that is written back, and it keeps the
/// caller's layout.
///
/// # Tuple conversions
///
/// `ChoFactorResult<C>` converts to and from the tuple `(C, FlagUpLo)` in both
/// directions. Both conversions are infallible.
///
/// See also [`cho_factor`], [`cho_solve`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct ChoFactorResult<C> {
    /// The packed factor, with the factor in the `uplo` triangle.
    pub c: C,
    /// The triangle that holds the factor.
    pub uplo: FlagUpLo,
}

impl<C> From<(C, FlagUpLo)> for ChoFactorResult<C> {
    fn from((c, uplo): (C, FlagUpLo)) -> Self {
        Self { c, uplo }
    }
}

impl<C> From<ChoFactorResult<C>> for (C, FlagUpLo) {
    fn from(cho_factor_result: ChoFactorResult<C>) -> Self {
        (cho_factor_result.c, cho_factor_result.uplo)
    }
}

/* #endregion */

/* #region slogdet */

/// Result of [`slogdet`]: the sign of the determinant and the natural
/// logarithm of its absolute value.
///
/// The two fields satisfy `det = sign * exp(logabsdet)`.
///
/// - `sign` has the dtype of the input: `1`, `-1` or `0` for a real input, and a unit-modulus
///   complex number (the phase of the determinant) or `0` for a complex input.
/// - `logabsdet` has the real dtype of the input, for a real and for a complex input alike.
///
/// Both fields have the batch shape of the input: a 0-d tensor for a single
/// matrix, and one value per stack element otherwise. They are freshly
/// allocated, and neither aliases the input, which [`slogdet`] never modifies.
///
/// A singular matrix is reported differently by the devices: Faer gives
/// `sign = 0` and `logabsdet = -inf` when a pivot is exactly zero, a CPU BLAS
/// device raises, and CUDA/HIP poison the failed slice by default. [`slogdet`]
/// documents the conditions.
///
/// # Tuple conversions
///
/// `SLogDetResult<S, L>` converts to and from the tuple `(S, L)` in both
/// directions. Both conversions are infallible.
///
/// The struct has no derives of its own; its fields are public.
///
/// See also [`slogdet`], [`det`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct SLogDetResult<S, L> {
    /// The sign (real) or phase (complex) of the determinant.
    pub sign: S,
    /// The natural logarithm of the absolute value of the determinant.
    pub logabsdet: L,
}

impl<S, L> From<(S, L)> for SLogDetResult<S, L> {
    fn from((sign, logabsdet): (S, L)) -> Self {
        Self { sign, logabsdet }
    }
}

impl<S, L> From<SLogDetResult<S, L>> for (S, L) {
    fn from(slogdet_result: SLogDetResult<S, L>) -> Self {
        (slogdet_result.sign, slogdet_result.logabsdet)
    }
}

/* #endregion */

/* #region svd */

/// Result of a singular value decomposition: the left singular vectors `u`,
/// the singular values `s` and the transposed right singular vectors `vt`.
///
/// One type describes every form of [`svd`]. With `M`-by-`N` slices and
/// `K = min(M, N)`:
///
/// - `u` has shape `(..., M, M)` in the full mode and `(..., M, K)` in the thin mode, in the dtype
///   of the input;
/// - `s` has shape `(..., K)` in the real counterpart of the input dtype, in descending order;
/// - `vt` has shape `(..., N, N)` in the full mode and `(..., K, N)` in the thin mode, in the dtype
///   of the input.
///
/// Under a [`ColMajor`](rstsr_common::flags::ColMajor) device the matrix axes lead and the
/// singular-value axis leads with them. The builder form of [`svd`] takes a 2-D operand, so its
/// fields are a 2-D `u`, a 1-D `s` and a 2-D `vt`; [`svdvals`] returns the singular values alone.
///
/// What `vt` holds for a complex input is device-specific: the CPU BLAS devices and CUDA/HIP return
/// the conjugate transpose `Vᴴ`, so that `A = U diag(s) vt`, while `DeviceFaer` returns the plain
/// transpose `Vᵀ`, so that `A = U diag(s) conj(vt)`. For a real input the two agree. [`svd`]
/// documents the reconstruction to use per device.
///
/// Ownership: all three fields are freshly allocated and never alias the input, which [`svd`] never
/// writes through.
///
/// # Tuple conversions
///
/// `SVDResult<U, S, Vt>` converts to and from the tuple `(U, S, Vt)` in both directions. Both
/// conversions are infallible.
///
/// The struct has no derives of its own; its fields are public.
///
/// See also [`svd`], [`svdvals`], [`SVDArgs`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct SVDResult<U, S, Vt> {
    /// The left singular vectors, input dtype.
    pub u: U,
    /// The singular values, real dtype, descending.
    pub s: S,
    /// The transposed right singular vectors, input dtype.
    pub vt: Vt,
}

impl<U, S, Vt> From<(U, S, Vt)> for SVDResult<U, S, Vt> {
    fn from((u, s, vt): (U, S, Vt)) -> Self {
        Self { u, s, vt }
    }
}

impl<U, S, Vt> From<SVDResult<U, S, Vt>> for (U, S, Vt) {
    fn from(svd_result: SVDResult<U, S, Vt>) -> Self {
        (svd_result.u, svd_result.s, svd_result.vt)
    }
}

/// Built argument record of the [`SVDArgs`] builder, consumed by the `svd`
/// and `svdvals` dispatch families.
///
/// A typical call is `SVDArgs::default().a(a.view()).full_matrices(false).build()?`. The record
/// holds a borrowed tensor reference, an immutable or a mutable view but never an owned tensor, so
/// it cannot outlive the tensor it borrows: `'a` is the lifetime of `a`. The operand is 2-D; the
/// record has no stacked form. [`svd`] returns a 2-D `u`, a 1-D `s` and a 2-D `vt` for it, and
/// [`svdvals`] returns the 1-D `s` alone.
///
/// - `a` (required): the matrix. Omitting it fails at build time with a builder error; every other
///   field has a default.
/// - `full_matrices` (default `Some(true)`): `Some(true)` computes the full `U` and `VT`,
///   `Some(false)` the thin ones, and `None` computes the singular values alone. [`svd`] requires
///   `Some(_)` and refuses `None` at run time with `InvalidValue`, because it must return `U` and
///   `VT`; [`svdvals`] requires `None` and refuses `Some(_)` at run time with `InvalidValue`,
///   because it must not compute them. Acceptance by the builder is not implementation: the refusal
///   is raised by the entry, not by `build`.
/// - `driver` (default `None`): the LAPACK driver name. The CPU BLAS devices accept `"gesdd"` (the
///   default) and `"gesvd"`. CUDA/HIP accept `"gesvd"` (the default) and refuse `"gesdd"` at run
///   time with `UnImplemented`, because cuSOLVER and hipSOLVER have no divide-and-conquer driver.
///   Any other name is refused at run time with `InvalidValue`.
///
/// Ownership: the record never writes through `a`. [`svd`] and [`svdvals`] hand the driver a
/// read-only view of it, so a mutable view passed here keeps its values after the call.
///
/// The `svd` and `svdvals` dispatch accepts this record and the [`SVDArgs`] builder on the CPU BLAS
/// devices and on CUDA/HIP; the Faer device provides no builder form.
///
/// See also [`SVDArgs`], [`svd`], [`svdvals`], [`SVDResult`].
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
pub struct SVDArgs_<'a, B, T>
where
    B: DeviceAPI<T>,
{
    #[builder(setter(into))]
    /// The matrix (required).
    pub a: TensorReference<'a, T, B, Ix2>,
    #[builder(setter(into), default = "Some(true)")]
    /// `Some(true)` full, `Some(false)` thin, `None` singular values only.
    pub full_matrices: Option<bool>,
    #[builder(setter(into), default = "None")]
    /// LAPACK driver name; `None` selects the device default.
    pub driver: Option<&'static str>,
}

/// Builder for the argument record [`SVDArgs_`] of the `svd` and `svdvals`
/// families.
///
/// `SVDArgs` is the user-facing alias of the builder type that `derive_builder`
/// generates from [`SVDArgs_`], which is named `SVDArgs_Builder`. Assemble the
/// arguments with `SVDArgs::default()`, set fields with the owned-pattern
/// setters, and finish with `build()`, which returns the [`SVDArgs_`] record
/// or a builder error when the required field `a` is missing. The `svd` and
/// `svdvals` dispatch also accepts the builder itself, which builds the record
/// internally.
///
/// Field defaults, accepted values, the build-time and run-time distinction,
/// and the per-device driver names are documented on [`SVDArgs_`]. The operand
/// is 2-D, and neither family writes through it.
///
/// This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
/// and `openblas`.
///
/// ```rust
/// # use rstsr::prelude::linalg::SVDArgs;
/// # use rstsr::prelude::*;
/// # let device = DeviceOpenBLAS::default();
/// let a = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3, 2].c(), &device)).into_dim::<Ix2>();
/// let record = SVDArgs::default().a(a.view()).build().unwrap();
/// let full = rt::linalg::svd(record);
/// println!("builder default: u {:?}, s {:?}, vt {:?}; s = {}", full.u.shape(), full.s.shape(), full.vt.shape(), full.s);
/// // builder default: u [3, 3], s [2], vt [2, 2]; s = [ 2 1]
/// let thin = rt::linalg::svd(SVDArgs::default().a(a.view()).full_matrices(false).build().unwrap());
/// println!("builder thin: u {:?}, s {:?}, vt {:?}; s = {}", thin.u.shape(), thin.s.shape(), thin.vt.shape(), thin.s);
/// // builder thin: u [3, 2], s [2], vt [2, 2]; s = [ 2 1]
/// # assert_eq!(format!("{}", full.s), "[ 2 1]");
/// # assert_eq!(thin.u.shape().as_slice(), [3usize, 2].as_slice());
/// ```
///
/// See also [`svd`], [`svdvals`], [`SVDArgs_`], [`SVDResult`].
pub type SVDArgs<'a, B, T> = SVDArgs_Builder<'a, B, T>;

/* #endregion */

/* #region qr */

/// Result of [`qr`]: the orthogonal (or unitary) factor `Q` and the
/// upper-trapezoidal factor `R`, with `A = Q R`.
///
/// With `M`-by-`N` slices and `K = min(M, N)`:
///
/// - in the reduced mode, `q` has shape `(..., M, K)` and `r` `(..., K, N)`;
/// - in the complete mode, `q` has shape `(..., M, M)` and `r` `(..., M, N)`.
///
/// Under a [`ColMajor`](rstsr_common::flags::ColMajor) device the matrix axes lead. For a wide or
/// square matrix the two modes have the same shapes. For a tall matrix, the
/// complete `q` has `M - K` additional orthonormal columns and the complete `r`
/// has `M - K` zero rows below the first `K`.
///
/// `q` and `r` have the dtype of the input and are always freshly allocated;
/// neither aliases the input.
///
/// `Q` is not unique: the sign of a real column of `Q`, the phase of a complex
/// one, and the additional columns of the complete mode are backend choices, and
/// the diagonal of `R` is not normalized. [`qr`] documents how to compare
/// factors.
///
/// # Tuple conversions
///
/// `QrResult<Q, R>` converts to and from the tuple `(Q, R)` in both directions.
/// Both conversions are infallible.
///
/// The struct has no derives of its own; its fields are public.
///
/// See also [`qr`], [`QrMode`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct QrResult<Q, R> {
    /// The orthogonal (real) or unitary (complex) factor.
    pub q: Q,
    /// The upper-trapezoidal factor.
    pub r: R,
}

impl<Q, R> From<(Q, R)> for QrResult<Q, R> {
    fn from((q, r): (Q, R)) -> Self {
        Self { q, r }
    }
}

impl<Q, R> From<QrResult<Q, R>> for (Q, R) {
    fn from(qr_result: QrResult<Q, R>) -> Self {
        (qr_result.q, qr_result.r)
    }
}

/// The [`qr`] factorization mode, named by the array-API string `'reduced'`
/// (default) or `'complete'`.
///
/// `DeviceFaer`, the CPU BLAS devices and CUDA/HIP implement both modes. The
/// shapes of `q` and `r` in each mode are documented on [`QrResult`].
///
/// `QrMode` also parses from a string, which [`qr`] accepts in place of the
/// enum: `"reduced"` and `"complete"`, in lower case. Any other string, such as
/// `"full"`, `"economic"` or `"r"`, is refused with `InvalidValue`. The
/// `R`-only, raw and pivoting modes of NumPy and SciPy have no counterpart.
///
/// `#[non_exhaustive]`: only these two modes exist today, but further modes can
/// be added without a breaking change.
///
/// See also [`qr`], [`QrResult`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum QrMode {
    /// Reduced (thin): `Q` is `(..., M, K)`, `R` is `(..., K, N)` for `K = min(M, N)`.
    #[default]
    Reduced,
    /// Complete: `Q` is `(..., M, M)`, `R` is `(..., M, N)`.
    Complete,
}

impl TryFrom<&str> for QrMode {
    type Error = Error;
    fn try_from(s: &str) -> Result<Self> {
        match s {
            "reduced" => Ok(QrMode::Reduced),
            "complete" => Ok(QrMode::Complete),
            _ => Err(rstsr_error!(InvalidValue, "invalid qr mode '{s}'")),
        }
    }
}

impl FromStr for QrMode {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::try_from(s)
    }
}

/* #endregion */

/* #region schur */

/// Schur decomposition result: the Schur form `t` and the Schur vectors
/// `z`, with `A = z t zᴴ` (or `A = z t zᵀ` for a real input's real form).
///
/// One type describes every form of [`schur`]:
///
/// - `t` holds the Schur form of every matrix of the input, in the shape and dtype of the input:
///   `(..., N, N)` under a [`RowMajor`](rstsr_common::flags::RowMajor) device and `(N, N, ...)`
///   under a [`ColMajor`](rstsr_common::flags::ColMajor) one. For a real input it is the real Schur
///   form, upper quasi-triangular with standardized 2x2 blocks for the complex-conjugate eigenvalue
///   pairs; for a complex input it is upper triangular. The eigenvalues are not returned
///   separately: in a complex form they are the diagonal of `t`; in a real form a 1x1 block holds
///   its eigenvalue on the diagonal, and a 2x2 block `[[a, b], [c, a]]` holds the conjugate pair `a
///   ± i·√(-b·c)`, which is not read off the diagonal.
/// - `z` holds the Schur vectors, with the shape and dtype of `t`. It is orthogonal for a real
///   input and unitary for a complex one, so that `A = z t zᵀ` (real) or `A = z t zᴴ` (complex).
/// - `sdim` is `None` in every current form: no form of [`schur`] sorts the eigenvalues, so there
///   is no count of eigenvalues in a selected part of the spectrum.
///
/// Ownership: `t` and `z` are freshly allocated and never alias the input. The input of [`schur`]
/// is scratch, so an in-order owned or mutable input may be destroyed by the driver.
///
/// # Tuple conversions
///
/// - `SchurResult<T, Z, Sdim>` converts to and from the tuple `(T, Z, Sdim)` in both directions.
/// - `(T, Z)` converts to `SchurResult<T, Z, Option<usize>>` with `sdim = None`.
/// - `SchurResult<T, Z, Sdim>` converts to `(T, Z)`, which drops `sdim`.
///
/// None of these conversions can panic.
///
/// The struct has no derives of its own; its fields are public.
///
/// See also [`schur`], [`eig`].
#[allow(rustdoc::redundant_explicit_links)]
pub struct SchurResult<T, Z, Sdim> {
    /// The Schur form, input shape and dtype.
    pub t: T,
    /// The Schur vectors, input shape and dtype.
    pub z: Z,
    /// Always `None`: no form sorts the eigenvalues.
    pub sdim: Sdim,
}

impl<T, Z, Sdim> From<(T, Z, Sdim)> for SchurResult<T, Z, Sdim> {
    fn from((t, z, sdim): (T, Z, Sdim)) -> Self {
        Self { t, z, sdim }
    }
}

impl<T, Z, Sdim> From<SchurResult<T, Z, Sdim>> for (T, Z, Sdim) {
    fn from(schur_result: SchurResult<T, Z, Sdim>) -> Self {
        (schur_result.t, schur_result.z, schur_result.sdim)
    }
}

impl<T, Z> From<(T, Z)> for SchurResult<T, Z, Option<usize>> {
    fn from((t, z): (T, Z)) -> Self {
        Self { t, z, sdim: None }
    }
}

impl<T, Z, Sdim> From<SchurResult<T, Z, Sdim>> for (T, Z) {
    fn from(schur_result: SchurResult<T, Z, Sdim>) -> Self {
        (schur_result.t, schur_result.z)
    }
}

/* #endregion */

/* #region matfun */

/// Result of a matrix function: the tensor of the real branch or the tensor of
/// the complex branch.
///
/// [`sqrtm`], [`logm`], [`fractional_matrix_power`] and [`funm`] return this
/// enum. The tensor of the chosen arm is freshly allocated, never aliases the
/// input, keeps the shape of the input, and uses the layout of the device
/// default order. For a real input the two arms differ in dtype: `Real` carries
/// the real dtype of the input and `Complex` its complex counterpart. For a
/// complex input both payload types have the dtype of the input and only the
/// `Complex` arm is produced.
///
/// # Which arm is returned
///
/// For a **real** input the arm follows the branch the implementation took:
///
/// - [`sqrtm`]: `Real` when no eigenvalue is a negative real number, `Complex` otherwise. A real
///   2x2 Schur block alone keeps the real branch.
/// - [`logm`]: `Real` when no eigenvalue is a negative real number. A form with 2x2 blocks is
///   evaluated in complex arithmetic and still returns `Real` when the imaginary part of the result
///   is everywhere negligible.
/// - [`fractional_matrix_power`]: an integer exponent keeps the dtype of the input, so the arm is
///   `Real`. A fractional exponent returns `Real` when no eigenvalue is a negative real number and
///   the Schur form carries no 2x2 block, and `Complex` otherwise; a singular slice with a positive
///   fractional exponent takes the [`funm`] fallback, whose result can still come back in the
///   `Real` arm.
/// - [`funm`]: `Real` when the imaginary part of the result is everywhere negligible (`1e6 * eps`
///   in double precision, `1e3 * feps` in single precision), `Complex` otherwise.
///
/// For a **complex** input the `Real` arm is unreachable: the result is
/// `Complex` even when every value is real.
///
/// The arm is decided for the whole stack. A batch in which one slice needs the
/// complex branch returns `Complex` for every slice, and the other slices carry
/// `im = 0`.
///
/// This data-dependent rule is the rule of SciPy's matrix functions. It is not
/// the rule of [`eig`] and [`eigvals`], which always return complex
/// eigenvalues.
///
/// # Conversions
///
/// [`MatrixFunctionResult::into_complex`] and
/// [`MatrixFunctionResult::into_real`] are implemented for the result of a real
/// input, the case in which the two arms have different dtypes:
///
/// - `into_complex` always succeeds. The `Real` arm becomes a fresh complex tensor with `re = x, im
///   = 0` and the layout of the real one, and the `Complex` arm passes through.
/// - `into_real` passes the `Real` arm through and reports `InvalidValue` for the `Complex` arm,
///   because dropping the imaginary part would change the value.
///
/// For a complex input both arms have the same dtype and neither method is
/// available; destructure the enum instead.
///
/// # Matching
///
/// The enum is `#[non_exhaustive]`, so a `match` outside this crate needs a
/// wildcard arm.
///
/// # See also
///
/// [`sqrtm`], [`logm`], [`fractional_matrix_power`], [`funm`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum MatrixFunctionResult<R, C> {
    /// The result of the real branch: a freshly allocated tensor with the shape
    /// of the input. For a real input it carries the real dtype of the input;
    /// for a complex input this arm is never produced.
    Real(R),
    /// The result of the complex branch: a freshly allocated tensor with the
    /// shape of the input. For a real input it carries the complex counterpart
    /// dtype of the input; for a complex input it carries the dtype of the
    /// input itself.
    Complex(C),
}

impl<T, B, D> MatrixFunctionResult<Tensor<T, B, D>, Tensor<Complex<T>, B, D>>
where
    T: num::complex::ComplexFloat<Real = T> + num::Float + num::Zero,
    B: DeviceAPI<T, Raw = Vec<T>> + DeviceAPI<Complex<T>, Raw = Vec<Complex<T>>> + DeviceCreationAnyAPI<Complex<T>>,
    D: DimAPI,
{
    /// The complex form of the result: the `Complex` arm passes through, the
    /// `Real` arm writes `re = x, im = 0` into a fresh complex tensor (the
    /// same layout as the real one).
    ///
    /// This method exists for the result of a real input; the result of a
    /// complex input has the same dtype in both arms.
    pub fn into_complex(self) -> Tensor<Complex<T>, B, D> {
        match self {
            MatrixFunctionResult::Real(x) => {
                let device = x.device().clone();
                let data: Vec<Complex<T>> = x.raw().iter().map(|&v| Complex::new(v, T::zero())).collect();
                let storage = device.outof_cpu_vec(data).rstsr_unwrap();
                Tensor::new_f(storage, x.layout().clone().into_dim().rstsr_unwrap()).rstsr_unwrap()
            },
            MatrixFunctionResult::Complex(z) => z,
        }
    }

    /// The real form of the result: the `Real` arm passes through; the
    /// `Complex` arm is an `InvalidValue` error (the matrix function is complex
    /// for this input, and dropping the imaginary part would change the
    /// value).
    ///
    /// This method exists for the result of a real input; the result of a
    /// complex input has the same dtype in both arms.
    pub fn into_real(self) -> Result<Tensor<T, B, D>> {
        match self {
            MatrixFunctionResult::Real(x) => Ok(x),
            MatrixFunctionResult::Complex(_) => {
                rstsr_invalid!("the matrix function is complex for this input; no real form exists")
            },
        }
    }
}

/* #endregion */

/* #region norm */

/// Norm order shared by [`matrix_norm`] and [`vector_norm`].
///
/// `None` is the default and resolves to each operation's own default order
/// (`'fro'` for [`matrix_norm`], `2` for [`vector_norm`]), so the same value
/// names different orders in the two operations. `P` holds a numeric order;
/// `vector_norm` accepts any real `p`, `matrix_norm` only `±1`/`±2`.
///
/// The string forms accept exactly `"fro"` and `"nuc"`, in lower case; `"inf"`
/// is not a valid string. Write the infinite orders as `f64::INFINITY`,
/// `f64::NEG_INFINITY`, [`NormOrd::Inf`] or [`NormOrd::NegInf`]. A numeric
/// order given as an `isize` (a bare integer literal infers `isize`) or an
/// `f64` (including the two infinities) converts to the enum through
/// `TryFrom`; an integer of another type does not. `()`, `None` and `Some(())`
/// convert to [`NormOrd::None`]. `FromStr` parses the two strings.
///
/// See also [`MatrixNormArgs`], [`VectorNormArgs`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum NormOrd {
    /// The operation's own default order (`'fro'` for matrices, `2` for vectors).
    #[default]
    None,
    /// Frobenius norm (matrix only).
    Fro,
    /// Nuclear norm (matrix only).
    Nuc,
    /// A numeric order `p`.
    P(f64),
    /// `+inf`.
    Inf,
    /// `-inf`.
    NegInf,
}

impl NormOrd {
    /// Resolve to a [`matrix_norm`] order: `None` becomes [`NormOrd::Fro`], and a
    /// numeric order outside `±1`/`±2` is rejected with `InvalidValue`.
    pub fn resolve_matrix(self) -> Result<Self> {
        match self {
            NormOrd::None => Ok(NormOrd::Fro),
            NormOrd::Fro | NormOrd::Nuc | NormOrd::Inf | NormOrd::NegInf => Ok(self),
            NormOrd::P(p) if p == 1.0 || p == -1.0 || p == 2.0 || p == -2.0 => Ok(NormOrd::P(p)),
            NormOrd::P(p) => Err(rstsr_error!(InvalidValue, "matrix_norm: invalid norm order {p} for a matrix")),
        }
    }

    /// Resolve to a [`vector_norm`] order: `None` becomes the `2`-norm, and the
    /// matrix-only orders (`'fro'`/`'nuc'`) are rejected with `InvalidValue`.
    pub fn resolve_vector(self) -> Result<Self> {
        match self {
            NormOrd::None => Ok(NormOrd::P(2.0)),
            NormOrd::P(_) | NormOrd::Inf | NormOrd::NegInf => Ok(self),
            NormOrd::Fro => Err(rstsr_error!(InvalidValue, "vector_norm: 'fro' is not a vector norm order")),
            NormOrd::Nuc => Err(rstsr_error!(InvalidValue, "vector_norm: 'nuc' is not a vector norm order")),
        }
    }
}

impl TryFrom<()> for NormOrd {
    type Error = Error;
    fn try_from(_: ()) -> Result<Self> {
        Ok(NormOrd::None)
    }
}

impl TryFrom<Option<()>> for NormOrd {
    type Error = Error;
    fn try_from(_: Option<()>) -> Result<Self> {
        Ok(NormOrd::None)
    }
}

impl TryFrom<&str> for NormOrd {
    type Error = Error;
    fn try_from(s: &str) -> Result<Self> {
        match s {
            "fro" => Ok(NormOrd::Fro),
            "nuc" => Ok(NormOrd::Nuc),
            _ => Err(rstsr_error!(InvalidValue, "invalid norm order '{s}'")),
        }
    }
}

impl FromStr for NormOrd {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::try_from(s)
    }
}

impl TryFrom<isize> for NormOrd {
    type Error = Error;
    fn try_from(v: isize) -> Result<Self> {
        Ok(NormOrd::P(v as f64))
    }
}

impl TryFrom<f64> for NormOrd {
    type Error = Error;
    fn try_from(v: f64) -> Result<Self> {
        Ok(if v == f64::INFINITY {
            NormOrd::Inf
        } else if v == f64::NEG_INFINITY {
            NormOrd::NegInf
        } else {
            NormOrd::P(v)
        })
    }
}

/// Arguments for [`matrix_norm`]: the norm order and `keepdims`.
///
/// `matrix_norm((a, args))` accepts any type that converts into this struct:
/// `()` and `None` for the defaults, a bare `bool` as `keepdims`, a [`NormOrd`]
/// or the `&str`, `isize` and `f64` spellings of an order (a bare integer
/// literal infers `isize`), any of those paired with a `bool` in a tuple, and
/// this struct itself. There is no axis field: the matrix axes follow the
/// device default order. `FromStr` parses `"fro"` and `"nuc"`.
///
/// `Default` is the Frobenius norm without `keepdims`.
///
/// See also [`matrix_norm`], [`NormOrd`], [`VectorNormArgs`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MatrixNormArgs {
    /// The norm order; `None` resolves to the Frobenius norm.
    pub ord: NormOrd,
    /// Whether the two matrix axes are kept as size-one axes.
    pub keepdims: bool,
}

/// Arguments for [`vector_norm`]: the norm order, the axis or axes to reduce
/// (`AxesIndex::None` reduces all of them), and `keepdims`.
///
/// `vector_norm((a, args))` accepts any type that converts into this struct:
/// `()` and `None` for the defaults, a bare `bool` as `keepdims`, a [`NormOrd`]
/// or the `&str`, `isize` and `f64` spellings of an order (a bare integer
/// literal infers `isize`), any of those paired with a `bool`, any of those
/// paired with an `AxesIndex<isize>`, any of those in a three-tuple with an
/// `AxesIndex<isize>` and a `bool`, and this struct itself. The axes element
/// must already be an `AxesIndex<isize>` value such as
/// `AxesIndex::Val(0)`, `AxesIndex::from([0, 2])` or `AxesIndex::None`; a bare
/// integer or list does not convert in that position. `FromStr` parses `"fro"`
/// and `"nuc"`, which the call then refuses.
///
/// `Default` is the 2-norm over all axes without `keepdims`.
///
/// See also [`vector_norm`], [`NormOrd`], [`MatrixNormArgs`].
#[derive(Debug, Clone)]
pub struct VectorNormArgs {
    /// The norm order; `None` resolves to the 2-norm.
    pub ord: NormOrd,
    /// The axes to reduce; `AxesIndex::None` reduces all of them.
    pub axes: AxesIndex<isize>,
    /// Whether each reduced axis is kept as a size-one axis.
    pub keepdims: bool,
}

impl Default for VectorNormArgs {
    fn default() -> Self {
        Self { ord: NormOrd::None, axes: AxesIndex::None, keepdims: false }
    }
}

macro_rules! impl_norm_args_default {
    ($Args: ident) => {
        impl TryFrom<()> for $Args {
            type Error = Error;
            fn try_from(_: ()) -> Result<Self> {
                Ok(Self::default())
            }
        }

        impl TryFrom<Option<()>> for $Args {
            type Error = Error;
            fn try_from(_: Option<()>) -> Result<Self> {
                Ok(Self::default())
            }
        }

        impl TryFrom<bool> for $Args {
            type Error = Error;
            fn try_from(keepdims: bool) -> Result<Self> {
                Ok(Self { keepdims, ..Default::default() })
            }
        }
    };
}

impl_norm_args_default!(MatrixNormArgs);
impl_norm_args_default!(VectorNormArgs);

impl TryFrom<NormOrd> for MatrixNormArgs {
    type Error = Error;
    fn try_from(ord: NormOrd) -> Result<Self> {
        Ok(Self { ord, keepdims: false })
    }
}

impl TryFrom<(NormOrd, bool)> for MatrixNormArgs {
    type Error = Error;
    fn try_from((ord, keepdims): (NormOrd, bool)) -> Result<Self> {
        Ok(Self { ord, keepdims })
    }
}

impl TryFrom<NormOrd> for VectorNormArgs {
    type Error = Error;
    fn try_from(ord: NormOrd) -> Result<Self> {
        Ok(Self { ord, ..Default::default() })
    }
}

impl TryFrom<(NormOrd, bool)> for VectorNormArgs {
    type Error = Error;
    fn try_from((ord, keepdims): (NormOrd, bool)) -> Result<Self> {
        Ok(Self { ord, keepdims, ..Default::default() })
    }
}

/// `ord` value forms accepted anywhere an order is expected: the enum itself,
/// `"fro"`/`"nuc"`, an integer, or a float (`±inf` included).
macro_rules! impl_matrix_norm_args_ord {
    ($($t: ty),* $(,)?) => {$(
        impl TryFrom<$t> for MatrixNormArgs {
            type Error = Error;
            fn try_from(ord: $t) -> Result<Self> {
                Ok(Self { ord: NormOrd::try_from(ord)?, keepdims: false })
            }
        }

        impl TryFrom<($t, bool)> for MatrixNormArgs {
            type Error = Error;
            fn try_from((ord, keepdims): ($t, bool)) -> Result<Self> {
                Ok(Self { ord: NormOrd::try_from(ord)?, keepdims })
            }
        }
    )*};
}

impl_matrix_norm_args_ord!(&str, isize, f64);

macro_rules! impl_vector_norm_args_ord {
    ($($t: ty),* $(,)?) => {$(
        impl TryFrom<$t> for VectorNormArgs {
            type Error = Error;
            fn try_from(ord: $t) -> Result<Self> {
                Ok(Self { ord: NormOrd::try_from(ord)?, ..Default::default() })
            }
        }

        impl TryFrom<($t, bool)> for VectorNormArgs {
            type Error = Error;
            fn try_from((ord, keepdims): ($t, bool)) -> Result<Self> {
                Ok(Self { ord: NormOrd::try_from(ord)?, keepdims, ..Default::default() })
            }
        }

        impl TryFrom<($t, AxesIndex<isize>)> for VectorNormArgs {
            type Error = Error;
            fn try_from((ord, axes): ($t, AxesIndex<isize>)) -> Result<Self> {
                Ok(Self { ord: NormOrd::try_from(ord)?, axes, keepdims: false })
            }
        }

        impl TryFrom<($t, AxesIndex<isize>, bool)> for VectorNormArgs {
            type Error = Error;
            fn try_from((ord, axes, keepdims): ($t, AxesIndex<isize>, bool)) -> Result<Self> {
                Ok(Self { ord: NormOrd::try_from(ord)?, axes, keepdims })
            }
        }
    )*};
}

impl_vector_norm_args_ord!(&str, isize, f64);

impl TryFrom<(NormOrd, AxesIndex<isize>)> for VectorNormArgs {
    type Error = Error;
    fn try_from((ord, axes): (NormOrd, AxesIndex<isize>)) -> Result<Self> {
        Ok(Self { ord, axes, keepdims: false })
    }
}

impl TryFrom<(NormOrd, AxesIndex<isize>, bool)> for VectorNormArgs {
    type Error = Error;
    fn try_from((ord, axes, keepdims): (NormOrd, AxesIndex<isize>, bool)) -> Result<Self> {
        Ok(Self { ord, axes, keepdims })
    }
}

impl FromStr for MatrixNormArgs {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::try_from(s)
    }
}

impl FromStr for VectorNormArgs {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::try_from(s)
    }
}

/* #endregion */

/* #region matrix_rank */

/// The relative tolerance handed to [`matrix_rank`], the argument type of its
/// two-argument form: the rank of a matrix is the number of its singular values
/// strictly greater than `rtol * s_max`, where `s_max` is its largest singular
/// value.
///
/// - [`None`](MatrixRankRtol::None), the default, which `()` and `None` also produce: the default
///   tolerance `max(M, N) * eps`, with `eps` the machine epsilon of the input's real dtype.
/// - [`Float`](MatrixRankRtol::Float): one relative tolerance for every matrix, a scalar of the
///   input's own real type.
/// - [`Array`](MatrixRankRtol::Array): one tolerance per matrix. A 0-d tensor applies to every
///   matrix; any other shape must broadcast to the batch shape in device order. The tensor must
///   live on the same device as the input, which is checked with `DeviceMismatch`, and both checks
///   run before an empty input can skip them. On `DeviceFaer` an unbatched input with a zero-size
///   matrix axis returns before the tolerance shape is compared with the batch, so a tolerance that
///   does not fit that batch is not reported there.
///
/// A scalar carries no device; an array does, so the two cannot share one
/// representation.
///
/// **Order notice.** The input's two matrix axes are its *trailing* axes under a
/// [`RowMajor`](rstsr_common::flags::RowMajor) device but its *leading* axes under a
/// [`ColMajor`](rstsr_common::flags::ColMajor) one; the batch is whatever remains, and an
/// [`Array`](MatrixRankRtol::Array) tolerance is broadcast against the batch in that same device
/// order. On a [`RowMajor`](rstsr_common::flags::RowMajor) device this is NumPy's trailing alignment
/// against `shape(x)[:-2]`; on a [`ColMajor`](rstsr_common::flags::ColMajor) device the matrix axes
/// are the left-most and the tolerance aligns from the opposite end.
///
/// `TR` is the input's real scalar type (`T::Real`) and `B` its device. `From`
/// converts the scalar, array, `()`, and `None` forms, so
/// `matrix_rank((x, 1e-8))`, `matrix_rank((x, rtol_array))`, and
/// `matrix_rank((x, None))` all resolve. A scalar is taken as the input's own
/// real type: with an `f32` input a bare literal such as `1e-8` infers to
/// `f32`, while a typed `f64` value does not convert.
///
/// See also [`matrix_rank`], [`PinvRtol`], [`pinv`].
#[allow(rustdoc::redundant_explicit_links)]
pub enum MatrixRankRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    /// The default tolerance `max(M, N) * eps`.
    None,
    /// One tolerance for every matrix — a scalar of the input's real type.
    Float(TR),
    /// One tolerance per matrix, broadcast against the batch in device order.
    Array(Tensor<TR, B, IxD>),
}

// not derived: `#[derive(Default)]` would add spurious `TR: Default, B: Default` bounds
#[allow(clippy::derivable_impls)]
impl<TR, B> Default for MatrixRankRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    fn default() -> Self {
        Self::None
    }
}

impl<TR, B> From<Tensor<TR, B, IxD>> for MatrixRankRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    fn from(rtol: Tensor<TR, B, IxD>) -> Self {
        Self::Array(rtol)
    }
}

// the scalar overload is written per real type, not as a generic `From<TR>`:
// a generic impl would overlap `From<()>`/`From<Option<()>>` at `TR = ()`
impl<B> From<f32> for MatrixRankRtol<f32, B>
where
    B: DeviceRawAPI<f32>,
{
    fn from(rtol: f32) -> Self {
        Self::Float(rtol)
    }
}

impl<B> From<f64> for MatrixRankRtol<f64, B>
where
    B: DeviceRawAPI<f64>,
{
    fn from(rtol: f64) -> Self {
        Self::Float(rtol)
    }
}

impl<TR, B> From<()> for MatrixRankRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    fn from(_: ()) -> Self {
        Self::None
    }
}

impl<TR, B> From<Option<()>> for MatrixRankRtol<TR, B>
where
    B: DeviceRawAPI<TR>,
{
    /// `None` is equivalent to `()`: both request the default tolerance.
    fn from(_: Option<()>) -> Self {
        Self::None
    }
}

/* #endregion */
