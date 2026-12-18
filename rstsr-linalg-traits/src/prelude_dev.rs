//! Developer-facing exports: what a device crate needs to implement the linalg
//! dispatch families.
//!
//! This prelude re-exports the generated families of [`crate::traits_def`]
//! together with the BLAS reference implementations of [`crate::ref_impl_blas`]
//! and the stacked-matrix helpers of [`crate::stack`]. It is not the user-facing
//! surface; see [`crate::prelude`] for that.

pub use crate::ref_impl_blas::*;
pub use crate::stack::*;
pub use crate::traits_def::*;
