//! The linalg API entries of the CUDA device: one file per function, each a
//! line-for-line twin of `blas_impl/<function>.rs` in `rstsr-linalg-traits`
//! (the function names are the CPU's).
//! The BLAS devices include those files by symlink; here they are real files,
//! since the bodies name the CUDA builders and the CUDA device type.

pub mod cho_factor;
pub mod cho_solve;
pub mod cholesky;
pub mod det;
pub mod eig;
pub mod eigh;
pub mod eigvals;
pub mod eigvalsh;
pub mod inv;
pub mod ldl;
pub mod lstsq;
pub mod lu;
pub mod lu_factor;
pub mod lu_solve;
pub mod matrix_power;
pub mod matrix_rank;
pub mod norm;
pub mod pinv;
pub mod qr;
pub mod slogdet;
pub mod solve_general;
pub mod solve_symmetric;
pub mod solve_triangular;
pub mod svd;
pub mod svdvals;
