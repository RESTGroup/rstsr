//! The device translations of the CPU BLAS/LAPACK drivers, at the CPU tree's
//! paths (`driver_impl/cblas/` → `driver_impl/cublas/`, `driver_impl/lapack/`
//! → `driver_impl/cusolver/`; skill `driver-translation-parity`).
//!
//! A translation holds the routine's typed FFI entry (its scalar trait), the
//! `_work` tier with the layout branch and the driver tier; the builder and
//! its seam trait live in `crate::linalg` at the CPU builder's path. There is
//! no `lapacke/` arm: the device library has no LAPACKE tier.

pub mod cublas;
pub mod cusolver;
