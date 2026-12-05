//! The linalg drivers and entries, laid out like `rstsr-blas-traits` and
//! `rstsr-linalg-traits`: one file per routine under the same directory names
//! ([`blas3`], [`lapack_solve`]), each a line-for-line twin of the CPU
//! builder; the linalg API entries ([`func_impl`]) over the per-slice functions
//! ([`ref_impl_blas`]), twins of the `rstsr-linalg-traits` files; the info and
//! poison contract ([`info`], [`poison`]); the shared helpers ([`util`]). The
//! device-generic expression impls are [`outer`] and [`cross`]. Design notes:
//! `doc.md` in this directory.

pub mod blas3;
pub mod cross;
pub mod func_impl;
pub mod info;
pub mod lapack_solve;
pub mod outer;
pub mod poison;
pub mod ref_impl_blas;
pub mod util;

pub use poison::{poisoned, poisoned_f, LinalgPoison};
