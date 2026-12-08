//! LAPACK Hermitian eigensolvers on the cuSOLVER side: one file per routine,
//! each a line-for-line twin of the file at the same path in
//! `rstsr-blas-traits` (the `lapack_solve` shape).

pub mod syevd;
pub mod sygvd;
