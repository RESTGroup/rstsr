//! `DeviceFaer` implementations of the linalg dispatch families.
//!
//! Each child module implements one family, or a small group of related ones, on
//! the Faer backend; `batch` holds the stacked-matrix helpers they share. A
//! family without a module here is not implemented on `DeviceFaer`, so calling
//! its anchor is a compile-time error there.

pub mod batch;
pub mod cholesky;
pub mod det;
pub mod eig;
pub mod eigh;
pub mod eigvals;
pub mod eigvalsh;
pub mod inv;
pub mod matrix_power;
pub mod matrix_rank;
pub mod norm;
pub mod pinv;
pub mod qr;
pub mod slogdet;
pub mod solve_general;
pub mod solve_triangular;
pub mod svd;
pub mod svdvals;
