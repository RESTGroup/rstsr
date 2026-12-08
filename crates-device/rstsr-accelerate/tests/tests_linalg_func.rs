// device alias for the shared test sources (rstsr-blas-traits/src/blas_tests_impl)
#[cfg(feature = "linalg")]
pub use rstsr_accelerate::DeviceAccelerate as DeviceBLAS;
#[cfg(feature = "linalg")]
pub const GENERALIZED_ND_EIGVALSH: bool = true;

#[cfg(feature = "linalg")]
mod linalg_func;
