//! LAPACK linear-equation routines on the cuSOLVER side: one file per
//! routine, each a line-for-line twin of the file at the same path in
//! `rstsr-blas-traits`.

pub mod potrf;
pub mod sysv;
pub mod sytrf;
