//! AOCL threading

use crate::prelude_dev::*;
use rstsr_blas_traits::prelude_dev::*;

/* #region threading number control */

struct AOCLConfig;

impl AOCLConfig {
    fn set_num_threads(&mut self, n: usize) {
        // `bli_thread_set_num_threads` is process-global (it also overwrites the
        // caller's own rntm); only the `_local` variant confines this thread and
        // leaves other threads alone, as MKL's `MKL_Set_Num_Threads_Local`.
        unsafe { rstsr_aocl_ffi::blis::bli_thread_set_num_threads_local(n as _) };
    }

    fn get_num_threads(&mut self) -> usize {
        unsafe { rstsr_aocl_ffi::blis::bli_thread_get_num_threads() as usize }
    }
}

/// Set number of threads for AOCL.
///
/// This function should be safe to call from multiple threads.
///
/// The setting is thread-local: it applies to the BLAS calls made by the calling
/// thread and leaves every other thread (including the main thread) untouched.
/// From then on the thread keeps a stored width, and AOCL ignores
/// `omp_set_num_threads` on it until `bli_thread_reset()`. Restoring a value
/// re-establishes it as this thread's own setting: `bli_thread_reset()` would
/// clear the override, but it drops the thread's whole runtime setting back to
/// the process template, discarding an earlier `set_num_threads` on this thread.
pub fn set_num_threads(n: usize) {
    AOCLConfig.set_num_threads(n);
}

/// Get the number of threads AOCL uses for the calling thread.
///
/// This function should be safe to call from multiple threads.
///
/// AOCL's MT build gives the next BLAS call on this thread the thread's stored
/// width or, if it has none, OpenMP's current `omp_get_max_threads()`
/// (`OMP_NUM_THREADS`, or `omp_set_num_threads`). A width is stored on a thread
/// by `BLIS_NUM_THREADS`, by [`set_num_threads`] on that thread, or by inheriting
/// a template that `bli_thread_set_num_threads` pinned before the thread's first
/// BLIS call; once stored, AOCL ignores `omp_set_num_threads` on that thread
/// until `bli_thread_reset()`.
pub fn get_num_threads() -> usize {
    AOCLConfig.get_num_threads()
}

pub fn with_num_threads<F, R>(nthreads: usize, f: F) -> R
where
    F: FnOnce() -> R,
{
    rstsr_blas_traits::threading::with_blas_thread_pin(nthreads, || {
        let n = get_num_threads();
        set_num_threads(nthreads);
        let r = f();
        set_num_threads(n);
        r
    })
}

/* #endregion */

/* #region trait impl */

impl BlasThreadAPI for DeviceBLAS {
    fn get_blas_num_threads(&self) -> usize {
        crate::threading::get_num_threads()
    }

    fn set_blas_num_threads(&self, nthreads: usize) {
        crate::threading::set_num_threads(nthreads);
    }

    fn with_blas_num_threads<T>(&self, nthreads: usize, f: impl FnOnce() -> T) -> T {
        crate::threading::with_num_threads(nthreads, f)
    }
}

/* #endregion */
