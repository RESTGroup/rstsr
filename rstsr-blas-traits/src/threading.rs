//! BLAS threading control.
//!
//! Most BLAS distributions have a way to control the number of threads used by
//! the library. This module provides trait to set the number of threads used by
//! the BLAS library.
//!
//! The scope of the setting is backend-dependent: some backends are controlled
//! per thread (e.g. the MKL `_Local` entry points), others process-wide (e.g.
//! the OpenBLAS pthread setter). `with_blas_num_threads` restores the previous
//! value on exit, which is exact for a per-thread backend and best-effort for a
//! process-wide one, where regions running on other threads may observe the
//! temporary value or race with the restore. Which case applies is a property
//! of the backend; the `rstsr-openblas` readme documents its own in detail.

pub trait BlasThreadAPI {
    /// Set the number of threads used by the BLAS library.
    ///
    /// `nthreads` is advisory: `1` requests single-threaded execution, and any other value the
    /// backend's default multi-threading. A backend without a thread-count API (Apple
    /// Accelerate) implements exactly that, and its `get_blas_num_threads` then returns a
    /// model (`1` single, `0` multi) rather than a count; callers that need an exact width must
    /// not rely on `get` for it.
    fn set_blas_num_threads(&self, nthreads: usize);
    /// Get the number of threads used by the BLAS library.
    ///
    /// For most backends this is the configured width. Where the backend has no thread-count
    /// API (Apple Accelerate), the value is a model: `1` single-threaded, `0` multi-threaded.
    fn get_blas_num_threads(&self) -> usize;
    /// Run `f` with the BLAS library restricted to `nthreads` threads.
    ///
    /// The current setting is restored after `f` returns; it is not restored if
    /// `f` panics.
    fn with_blas_num_threads<T>(&self, nthreads: usize, f: impl FnOnce() -> T) -> T {
        let n = self.get_blas_num_threads();
        self.set_blas_num_threads(nthreads);
        let result = f();
        self.set_blas_num_threads(n);
        result
    }
}
