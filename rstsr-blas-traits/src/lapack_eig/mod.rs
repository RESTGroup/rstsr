//! LAPACK interface layer (ADR-0010) of the non-symmetric eigendecomposition
//! drivers `?GEEV` (standard), `?GGEV` (generalized `A v = lambda B v`), the
//! unsorted `?GEES` (Schur) and the Sylvester equation solver `?TRSYL`:
//! the `XxxDriverAPI<T>` traits, the builder structs `GEEV_`/`GGEV_`, and the
//! aliases `S/D/C/ZGEEV`, `S/D/C/ZGGEV`, `S/D/C/ZGEES`, `S/D/C/ZTRSYL`.

use crate::prelude_dev::*;
use rstsr_core::prelude_dev::*;

pub mod gees;
pub mod geev;
pub mod ggev;
pub mod trsyl;

pub use gees::*;
pub use geev::*;
pub use ggev::*;
pub use trsyl::*;

/// Eigenvalues of one 2-D matrix (the assembled complex spectrum).
pub type ComplexEigvals<B, T> = Tensor<Complex<<T as ComplexFloat>::Real>, B, Ix1>;

/// One block of complex eigenvectors (left or right), `(N, N)`.
pub type ComplexEigvecs<B, T> = Tensor<Complex<<T as ComplexFloat>::Real>, B, Ix2>;
