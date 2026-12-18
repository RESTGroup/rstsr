//! Generated dispatch families of the linalg API.
//!
//! Every linalg operation is one *dispatch family* with three generated public
//! members: a dispatch trait (`EighAPI`), the panic-version free function
//! (`eigh`, the anchor of the family), and its fallible variant (`eigh_f`).
//! The three tables below generate them from the same 38-row list, so the
//! members of a family always stay in step.
//!
//! # Documentation attachment
//!
//! Each table carries a fourth substitution column, `docs`, which holds whole
//! doc attributes that are attached to the generated item:
//!
//! - the anchor of a documented family uses `#[doc = include_str!("docs/<family>.md")]`, so the
//!   authored docstring of a family has exactly one source file;
//! - the dispatch trait and the `_f` variant of that family carry a minimal inline docstring (the
//!   anchor's title plus a `See also` pointer);
//! - every other row substitutes an empty `[]` and receives no doc content.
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
   [CosmAPI           ] [cosm            ] [cosm_f            ] [];
   [CoshmAPI          ] [coshm           ] [coshm_f           ] [];
   [DetAPI            ] [det             ] [det_f             ] [#[doc = "Computes the determinant of a square matrix, or of every matrix of a stack.\n\nSee also [`det`]."]];
   [EigAPI            ] [eig             ] [eig_f             ] [];
   [EighAPI           ] [eigh            ] [eigh_f            ] [#[doc = "Returns the eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix, or a stack of such matrices.\n\nSee also [`eigh`]."]];
   [EigvalsAPI        ] [eigvals         ] [eigvals_f         ] [];
   [EigvalshAPI       ] [eigvalsh        ] [eigvalsh_f        ] [#[doc = "Returns the eigenvalues of a real symmetric or complex Hermitian matrix, or a stack of such matrices.\n\nSee also [`eigvalsh`]."]];
   [ExpmAPI           ] [expm            ] [expm_f            ] [];
   [FractionalMatrixPowerAPI] [fractional_matrix_power] [fractional_matrix_power_f] [];
   [FunmAPI           ] [funm            ] [funm_f            ] [];
   [InvAPI            ] [inv             ] [inv_f             ] [#[doc = "Computes the inverse of a square matrix, or of every matrix of a stack.\n\nSee also [`inv`]."]];
   [LdlAPI            ] [ldl             ] [ldl_f             ] [#[doc = "Computes the LDL factorization of a symmetric or Hermitian matrix, or a stack of such matrices.\n\nSee also [`ldl`]."]];
   [LogmAPI           ] [logm            ] [logm_f            ] [];
   [LstsqAPI          ] [lstsq           ] [lstsq_f           ] [];
   [LuAPI             ] [lu              ] [lu_f             ] [#[doc = "Computes the LU decomposition with partial pivoting of a matrix, or of every matrix of a stack.\n\nSee also [`lu`]."]];
   [LuFactorAPI       ] [lu_factor       ] [lu_factor_f       ] [#[doc = "Computes the packed LU factorization with partial pivoting of a matrix, or of every matrix of a stack.\n\nSee also [`lu_factor`]."]];
   [LuSolveAPI        ] [lu_solve        ] [lu_solve_f        ] [#[doc = "Solves a linear system from an LU factorization produced by [`lu_factor`] or [`lu`].\n\nSee also [`lu_solve`]."]];
   [MatrixNormAPI     ] [matrix_norm     ] [matrix_norm_f     ] [#[doc = "Computes the norm of a matrix, or of every matrix of a stack.\n\nSee also [`matrix_norm`]."]];
   [MatrixPowerAPI    ] [matrix_power    ] [matrix_power_f    ] [#[doc = "Raises a square matrix to an integer power, or every matrix of a stack to that power.\n\nSee also [`matrix_power`]."]];
   [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
   [PinvAPI           ] [pinv            ] [pinv_f            ] [];
   [QrAPI             ] [qr              ] [qr_f              ] [#[doc = "Computes the QR factorization of a matrix, or of every matrix of a stack.\n\nSee also [`qr`]."]];
   [SchurAPI          ] [schur           ] [schur_f           ] [];
   [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = "Computes the sign and the natural logarithm of the absolute value of the determinant of a square matrix, or of every matrix of a stack.\n\nSee also [`slogdet`]."]];
   [SinhmAPI          ] [sinhm           ] [sinhm_f           ] [];
   [SinmAPI           ] [sinm            ] [sinm_f            ] [];
   [SolveGeneralAPI   ] [solve_general   ] [solve_general_f   ] [#[doc = "Solves a general square linear system `A x = b`, or a stack of such systems.\n\nSee also [`solve_general`]."]];
   [SolveSymmetricAPI ] [solve_symmetric ] [solve_symmetric_f ] [#[doc = "Solves a symmetric or Hermitian system `A x = b`, or a stack of such systems.\n\nSee also [`solve_symmetric`]."]];
   [SolveTriangularAPI] [solve_triangular] [solve_triangular_f] [#[doc = "Solves a triangular linear system `A x = b`, or a stack of such systems.\n\nSee also [`solve_triangular`]."]];
   [SqrtmAPI          ] [sqrtm           ] [sqrtm_f           ] [];
   [SVDAPI            ] [svd             ] [svd_f             ] [];
   [SVDvalsAPI        ] [svdvals         ] [svdvals_f         ] [];
   [TanhmAPI          ] [tanhm           ] [tanhm_f           ] [];
   [TanmAPI           ] [tanm            ] [tanm_f            ] [];
   [VectorNormAPI     ] [vector_norm     ] [vector_norm_f     ] [#[doc = "Computes the vector norm of a tensor along the chosen axes.\n\nSee also [`vector_norm`]."]];
    ]
    docs
    pub trait LinalgAPI<Inp> {
        type Out;
        fn func_f(self) -> Result<Self::Out>;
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
   [CosmAPI           ] [cosm            ] [cosm_f            ] [];
   [CoshmAPI          ] [coshm           ] [coshm_f           ] [];
   [DetAPI            ] [det             ] [det_f             ] [#[doc = "Computes the determinant of a square matrix, or of every matrix of a stack.\n\nSee also [`det`]."]];
   [EigAPI            ] [eig             ] [eig_f             ] [];
   [EighAPI           ] [eigh            ] [eigh_f            ] [#[doc = "Returns the eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix, or a stack of such matrices.\n\nSee also [`eigh`]."]];
   [EigvalsAPI        ] [eigvals         ] [eigvals_f         ] [];
   [EigvalshAPI       ] [eigvalsh        ] [eigvalsh_f        ] [#[doc = "Returns the eigenvalues of a real symmetric or complex Hermitian matrix, or a stack of such matrices.\n\nSee also [`eigvalsh`]."]];
   [ExpmAPI           ] [expm            ] [expm_f            ] [];
   [FractionalMatrixPowerAPI] [fractional_matrix_power] [fractional_matrix_power_f] [];
   [FunmAPI           ] [funm            ] [funm_f            ] [];
   [InvAPI            ] [inv             ] [inv_f             ] [#[doc = "Computes the inverse of a square matrix, or of every matrix of a stack.\n\nSee also [`inv`]."]];
   [LdlAPI            ] [ldl             ] [ldl_f             ] [#[doc = "Computes the LDL factorization of a symmetric or Hermitian matrix, or a stack of such matrices.\n\nSee also [`ldl`]."]];
   [LogmAPI           ] [logm            ] [logm_f            ] [];
   [LstsqAPI          ] [lstsq           ] [lstsq_f           ] [];
   [LuAPI             ] [lu              ] [lu_f             ] [#[doc = "Computes the LU decomposition with partial pivoting of a matrix, or of every matrix of a stack.\n\nSee also [`lu`]."]];
   [LuFactorAPI       ] [lu_factor       ] [lu_factor_f       ] [#[doc = "Computes the packed LU factorization with partial pivoting of a matrix, or of every matrix of a stack.\n\nSee also [`lu_factor`]."]];
   [LuSolveAPI        ] [lu_solve        ] [lu_solve_f        ] [#[doc = "Solves a linear system from an LU factorization produced by [`lu_factor`] or [`lu`].\n\nSee also [`lu_solve`]."]];
   [MatrixNormAPI     ] [matrix_norm     ] [matrix_norm_f     ] [#[doc = "Computes the norm of a matrix, or of every matrix of a stack.\n\nSee also [`matrix_norm`]."]];
   [MatrixPowerAPI    ] [matrix_power    ] [matrix_power_f    ] [#[doc = "Raises a square matrix to an integer power, or every matrix of a stack to that power.\n\nSee also [`matrix_power`]."]];
   [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
   [PinvAPI           ] [pinv            ] [pinv_f            ] [];
   [QrAPI             ] [qr              ] [qr_f              ] [#[doc = "Computes the QR factorization of a matrix, or of every matrix of a stack.\n\nSee also [`qr`]."]];
   [SchurAPI          ] [schur           ] [schur_f           ] [];
   [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = "Computes the sign and the natural logarithm of the absolute value of the determinant of a square matrix, or of every matrix of a stack.\n\nSee also [`slogdet`]."]];
   [SinhmAPI          ] [sinhm           ] [sinhm_f           ] [];
   [SinmAPI           ] [sinm            ] [sinm_f            ] [];
   [SolveGeneralAPI   ] [solve_general   ] [solve_general_f   ] [#[doc = "Solves a general square linear system `A x = b`, or a stack of such systems.\n\nSee also [`solve_general`]."]];
   [SolveSymmetricAPI ] [solve_symmetric ] [solve_symmetric_f ] [#[doc = "Solves a symmetric or Hermitian system `A x = b`, or a stack of such systems.\n\nSee also [`solve_symmetric`]."]];
   [SolveTriangularAPI] [solve_triangular] [solve_triangular_f] [#[doc = "Solves a triangular linear system `A x = b`, or a stack of such systems.\n\nSee also [`solve_triangular`]."]];
   [SqrtmAPI          ] [sqrtm           ] [sqrtm_f           ] [];
   [SVDAPI            ] [svd             ] [svd_f             ] [];
   [SVDvalsAPI        ] [svdvals         ] [svdvals_f         ] [];
   [TanhmAPI          ] [tanhm           ] [tanhm_f           ] [];
   [TanmAPI           ] [tanm            ] [tanm_f            ] [];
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
   [CosmAPI           ] [cosm            ] [cosm_f            ] [];
   [CoshmAPI          ] [coshm           ] [coshm_f           ] [];
   [DetAPI            ] [det             ] [det_f             ] [#[doc = include_str!("docs/det.md")]];
   [EigAPI            ] [eig             ] [eig_f             ] [];
   [EighAPI           ] [eigh            ] [eigh_f            ] [#[doc = include_str!("docs/eigh.md")]];
   [EigvalsAPI        ] [eigvals         ] [eigvals_f         ] [];
   [EigvalshAPI       ] [eigvalsh        ] [eigvalsh_f        ] [#[doc = include_str!("docs/eigvalsh.md")]];
   [ExpmAPI           ] [expm            ] [expm_f            ] [];
   [FractionalMatrixPowerAPI] [fractional_matrix_power] [fractional_matrix_power_f] [];
   [FunmAPI           ] [funm            ] [funm_f            ] [];
   [InvAPI            ] [inv             ] [inv_f             ] [#[doc = include_str!("docs/inv.md")]];
   [LdlAPI            ] [ldl             ] [ldl_f             ] [#[doc = include_str!("docs/ldl.md")]];
   [LogmAPI           ] [logm            ] [logm_f            ] [];
   [LstsqAPI          ] [lstsq           ] [lstsq_f           ] [];
   [LuAPI             ] [lu              ] [lu_f             ] [#[doc = include_str!("docs/lu.md")]];
   [LuFactorAPI       ] [lu_factor       ] [lu_factor_f       ] [#[doc = include_str!("docs/lu_factor.md")]];
   [LuSolveAPI        ] [lu_solve        ] [lu_solve_f        ] [#[doc = include_str!("docs/lu_solve.md")]];
   [MatrixNormAPI     ] [matrix_norm     ] [matrix_norm_f     ] [#[doc = include_str!("docs/matrix_norm.md")]];
   [MatrixPowerAPI    ] [matrix_power    ] [matrix_power_f    ] [#[doc = include_str!("docs/matrix_power.md")]];
   [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
   [PinvAPI           ] [pinv            ] [pinv_f            ] [];
   [QrAPI             ] [qr              ] [qr_f              ] [#[doc = include_str!("docs/qr.md")]];
   [SchurAPI          ] [schur           ] [schur_f           ] [];
   [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = include_str!("docs/slogdet.md")]];
   [SinhmAPI          ] [sinhm           ] [sinhm_f           ] [];
   [SinmAPI           ] [sinm            ] [sinm_f            ] [];
   [SolveGeneralAPI   ] [solve_general   ] [solve_general_f   ] [#[doc = include_str!("docs/solve_general.md")]];
   [SolveSymmetricAPI ] [solve_symmetric ] [solve_symmetric_f ] [#[doc = include_str!("docs/solve_symmetric.md")]];
   [SolveTriangularAPI] [solve_triangular] [solve_triangular_f] [#[doc = include_str!("docs/solve_triangular.md")]];
   [SqrtmAPI          ] [sqrtm           ] [sqrtm_f           ] [];
   [SVDAPI            ] [svd             ] [svd_f             ] [];
   [SVDvalsAPI        ] [svdvals         ] [svdvals_f         ] [];
   [TanhmAPI          ] [tanhm           ] [tanhm_f           ] [];
   [TanmAPI           ] [tanm            ] [tanm_f            ] [];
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
/// One type describes every form of [`eig`]: `W` is the spectrum (the
/// homogeneous form carries `(alpha, beta)` instead), and `VL`/`VR` are
/// whatever the form returns. `left` is `None` on the faer device (right
/// eigenvectors only), and every side that was not requested is `None`. The fields are
/// public, and the conversions below destructure the common shapes:
///
/// - `(W, VL, VR)` — always available, type-preserving.
/// - `(W, T)` — from `EigResult<W, Option<T>, Option<T>>` when exactly one side is present (the
///   default form gives `(w, vr)`); panics otherwise.
/// - `(W, T, T)` — from `EigResult<W, Option<T>, Option<T>>` when both sides are present; panics
///   otherwise.
///
/// See also [`eig`], [`eigvals`], [`EigSide`].
pub struct EigResult<W, VL, VR> {
    pub eigenvalues: W,
    pub left: VL,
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
/// The default is [`EigSide::Right`] (the NumPy `eig` convention
/// `A v = λ v`). [`EigSide::Left`] returns `u` with
/// `uᴴ A = λ uᴴ` (the SciPy `left=True, right=False` form),
/// [`EigSide::Both`] returns the two blocks, and [`EigSide::None`] returns the
/// spectrum alone. On the BLAS devices [`eig`] accepts the enum, the
/// `"none"`/`"left"`/`"right"`/`"both"` strings, and [`FlagSide::L`]/
/// [`FlagSide::R`] in the side slot; the faer device takes the bare `eig(a)`
/// (right eigenvectors) only.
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
/// [`eigvals`] (BLAS devices only): the eigenvalues come as the `(alpha,
/// beta)` pair stacked on a new second-to-last axis (shape `(..., 2, M)`,
/// `(2, M, ...)` under a column-major device), so that
/// `lambda = alpha / beta` is never divided out.
///
/// For the standard problem `beta` is identically `1`; for the generalized
/// problem `A v = lambda B v` the pair is the LAPACK `(alpha, beta)`
/// representation (a singular `B` gives `beta(j) = 0` for some `j`, without an `inf` appearing).
///
/// See also [`eig`], [`eigvals`], [`EigResult`].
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

pub struct PinvResult<T> {
    pub pinv: T,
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

/// Relative tolerance for [`pinv`]: singular values at
/// or below `atol + rtol * s_max` are set to zero.
///
/// A scalar carries no device; an array does — so the two cannot share one
/// representation, and the array's device is checked against the input's before
/// the pseudoinverse is computed. `None` selects the default `max(M, N) * eps`.
///
/// **Order notice.** The matrix axes are the last two under `RowMajor` and the
/// first two under `ColMajor`; all remaining axes form the batch. The batch shape
/// is therefore `shape(x)[:-2]` under `RowMajor` and `shape(x)[2:]` under
/// `ColMajor`. An [`Array`](PinvRtol::Array) tolerance broadcasts to that batch
/// shape with right alignment under `RowMajor` (NumPy's rule) and left alignment
/// under `ColMajor`.
///
/// `TR` is the input's real scalar type (`T::Real`) and `B` its device. `From`
/// converts the scalar, array, `()`, and `None` forms, so `pinv((x, 1e-8))` (an
/// `f64` input), `pinv((x, rtol_array))`, and `pinv((x, None))` all resolve. A
/// scalar is taken as the input's own real type — with an `f32` input write
/// `1e-8_f32` (a bare `1e-8` is `f64` and does not convert).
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
/// The shapes follow SciPy. With a matrix right-hand side `b` of shape
/// `(..., M, K)` the solution is `(..., N, K)`, `s` is `(..., min(M, N))`,
/// `rank` is `(...)` and `residuals` is `(..., K)`; a vector `b` of shape
/// `(..., M)` squeezes the last axis of `x`, and its `residuals` take the
/// batch shape (0-d when unbatched).
///
/// `residuals` are real even for complex inputs (the NumPy dtype rule). They
/// are the column sums of squares of `b - a x` only for a tall full-rank
/// slice (`M > N` and `rank == N`): a slice with `rank < N` gives `NaN`, a
/// slice with `M <= N` an empty array (the SciPy rule; NumPy gives an empty
/// array in both cases).
///
/// # Device notes
///
/// On CUDA/HIP, `lstsq` is a normal-range composite of a thin `GESVD` and the
/// device matmul rather than a CPU BLAS device's LAPACK `GELSD` driver, with no
/// scaling of `a` or `b`. Each non-zero slice reads `s` to the host once (four
/// host reads under `linalg_check_info`, including the GESVD `info` read-backs);
/// zero-size slices and empty batches perform no GESVD or host copy. See *The
/// `lstsq` composite route* in the `rstsr-cuda` linalg documentation for the
/// normal-range contract, cutoff/guard rules, ownership and exclusions.
///
/// See also [`lstsq`], [`LstsqAPI`].
pub struct LstsqResult<X, Res, Rank, S> {
    pub x: X,
    pub residuals: Res,
    pub rank: Rank,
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

pub struct SVDResult<U, S, Vt> {
    pub u: U,
    pub s: S,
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

#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
pub struct SVDArgs_<'a, B, T>
where
    B: DeviceAPI<T>,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, B, Ix2>,
    #[builder(setter(into), default = "Some(true)")]
    pub full_matrices: Option<bool>,
    #[builder(setter(into), default = "None")]
    pub driver: Option<&'static str>,
}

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
/// For a real input the form is the real Schur form: `t` is upper
/// quasi-triangular with standardized 2x2 blocks for the complex-conjugate
/// pairs, and `z` is real orthogonal; for a complex input `t` is upper
/// triangular and `z` unitary. `sdim` is `None` unless eigenvalues are
/// sorted (no current form sorts).
///
/// The fields are public; `(T, Z)` converts both ways (`sdim` is dropped /
/// set to `None`), as does `(T, Z, Sdim)`.
///
/// See also [`schur`].
pub struct SchurResult<T, Z, Sdim> {
    pub t: T,
    pub z: Z,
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

/// Matrix function result: real or complex by the spectrum of the input.
///
/// The four matrix functions [`sqrtm`], [`logm`],
/// [`fractional_matrix_power`] and [`funm`] return this enum for a **real**
/// input: the real branch runs whenever the real Schur form admits a real
/// value (no negative real eigenvalue for [`sqrtm`]; no negative real
/// eigenvalue and no 2x2 block for [`logm`] and [`fractional_matrix_power`];
/// an everywhere-negligible imaginary part for [`funm`]), and the complex
/// branch otherwise — the data-dependent rule of SciPy, not the
/// always-complex `eig` rule. A complex input has no real alternative: it
/// also returns the enum, with the `Real` arm unreachable.
///
/// The variant is decided for the whole stack: a batch where one slice
/// needs the complex branch gives `Complex` for every slice.
///
/// Destructure the variants directly, or convert with
/// [`MatrixFunctionResult::into_complex`] (always valid; the `Real` arm
/// becomes `re = x, im = 0`) and [`MatrixFunctionResult::into_real`] (an
/// error for the `Complex` arm).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum MatrixFunctionResult<R, C> {
    /// The real-valued result of the real branch.
    Real(R),
    /// The complex-valued result of the complex branch.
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
    /// `Complex` arm is an error (the matrix function is complex for this
    /// input, and dropping the imaginary part would change the value).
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

/// The relative tolerance handed to [`matrix_rank`] — the entry's argument type.
///
/// A scalar carries no device; an array does — so the two cannot share one
/// representation, and the array's device is checked against the input's before
/// the rank is computed. `None` selects the default `max(M, N) * eps`.
///
/// **Order notice.** The input's two matrix axes are its *trailing* axes under a
/// row-major device but its *leading* axes under a column-major one; the batch
/// is whatever remains, and an [`Array`](MatrixRankRtol::Array) tolerance is
/// broadcast against the batch in that same device order. On a row-major device
/// this is NumPy's trailing alignment against `shape(x)[:-2]`; on a
/// column-major device the matrix axes are the left-most and the tolerance
/// aligns from the opposite end.
///
/// `TR` is the input's real scalar type (`T::Real`) and `B` its device. `From`
/// converts the scalar, array, `()`, and `None` forms, so
/// `matrix_rank((x, 1e-8))` (an `f64` input), `matrix_rank((x, rtol_array))`,
/// and `matrix_rank((x, None))` all resolve. A scalar is taken as the input's
/// own real type — with an `f32` input write `1e-8_f32` (a bare `1e-8` is `f64`
/// and does not convert).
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
