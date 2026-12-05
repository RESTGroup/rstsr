//! The shared linalg conformance body
//! (`rstsr-blas-traits/src/blas_tests_impl/linalg_func`), selected at compile
//! time to the entries CUDA implements — the `entry_row_cuda` mechanism. The
//! compiled subset is listed in `linalg_func/func_{f64,c64}/mod.rs`.

// device alias for the shared test sources
pub use rstsr_cuda::prelude::DeviceCuda as DeviceBLAS;

mod linalg_func;
