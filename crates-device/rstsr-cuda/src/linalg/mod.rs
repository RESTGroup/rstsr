#![doc = include_str!("doc.md")]

pub mod blas3;
pub mod cross;
pub mod func_impl;
pub mod info;
pub mod lapack_eigh;
pub mod lapack_qr;
pub mod lapack_solve;
pub mod lapack_svd;
pub(crate) mod layout;
// the kit's callers land in C3; the allow goes with them
pub mod outer;
#[allow(dead_code)]
pub(crate) mod pivots;
pub mod poison;
pub mod ref_impl_blas;
pub mod util;

pub use poison::{poisoned, poisoned_f, LinalgPoison};
