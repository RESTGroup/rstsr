//! The shared linalg conformance body
//! (`rstsr-blas-traits/src/blas_tests_impl/linalg_func`), symlinked file by
//! file as in the BLAS crates. The real `linalg_func/func_{f64,c64}/mod.rs`
//! list the entries CUDA implements and carry the two device hooks of the
//! shared tests (the raising device, the solve oracles).

// device alias for the shared test sources
pub use rstsr_cuda::prelude::DeviceCuda as DeviceBLAS;

mod linalg_func;
