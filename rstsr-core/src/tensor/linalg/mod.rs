//! Basic linear algebra operations: matrix multiplication ([`matmul`]),
//! vector dot product ([`vecdot`]), outer product ([`outer`]), trace
//! ([`trace`]), cross product ([`cross`]), tensor contraction
//! ([`tensordot`]), and matrix transpose ([`matrix_transpose`]).
//!
//! This module covers the array-API-level linalg functions of rstsr-core;
//! BLAS-level interfaces live in the separate `rstsr-linalg-traits` crate.
//! The same operations with Array-API dtype promotion live in
//! [`crate::tensor::ext_linalg`].

pub mod cross;
pub mod matmul;
pub mod matrix_transpose;
pub mod outer;
pub mod tensordot;
pub mod trace;
pub mod vecdot;

pub mod exports {
    //! Re-exports of the linear algebra functions.

    use super::*;

    pub use cross::*;
    pub use matmul::*;
    pub use matrix_transpose::*;
    pub use outer::*;
    pub use tensordot::*;
    pub use trace::*;
    pub use vecdot::*;
}
