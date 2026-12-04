//! The linalg drivers, laid out like `rstsr-blas-traits`: one file per routine
//! under the same directory names ([`blas3`], [`lapack_solve`]), each a
//! line-for-line twin of the CPU builder; the info and poison contract
//! ([`info`], [`poison`]); the shared helpers ([`util`]). The device-generic
//! expression impls are [`outer`] and [`cross`]. Design notes: `doc.md` in
//! this directory.

pub mod blas3;
pub mod cross;
pub mod info;
pub mod lapack_solve;
pub mod outer;
pub mod poison;
pub mod util;

pub use poison::{poisoned, poisoned_f, LinalgPoison};
