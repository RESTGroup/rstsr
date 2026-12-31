#![doc = include_str!("threading.md")]

use crate::prelude_dev::*;
use rstsr_accelerate_ffi::thread_api::{BLASGetThreading, BLASSetThreading, BLAS_THREADING};
use rstsr_blas_traits::threading::BlasThreadAPI;

/* #region threading model control */

/// Apply `model` on the calling thread; a non-zero return means the platform has no switch.
fn set_model(model: BLAS_THREADING) {
    let rc = unsafe { BLASSetThreading(model) };
    if rc != 0 {
        eprintln!(
            "rstsr-accelerate: BLASSetThreading returned {rc}; the threading model is unchanged. \
             The single/multi switch requires macOS 15.0 or later."
        );
        panic!("rstsr-accelerate: BLASSetThreading failed with code {rc} (macOS 15.0 or later required)");
    }
}

/// Select multi- (`true`) or single-threaded (`false`) Accelerate on the calling thread.
///
/// This is the accurate form of [`set_num_threads`]: Accelerate's multi-threaded model has no
/// controllable width, so a boolean is all that can be requested. The setting is thread-local;
/// see the module documentation for how it interacts with rayon workers.
pub fn set_parallel(multi: bool) {
    set_model(if multi {
        BLAS_THREADING::BLAS_THREADING_MULTI_THREADED
    } else {
        BLAS_THREADING::BLAS_THREADING_SINGLE_THREADED
    })
}

/// Whether the calling thread is set to multi-threaded Accelerate.
pub fn is_parallel() -> bool {
    (unsafe { BLASGetThreading() }) == BLAS_THREADING::BLAS_THREADING_MULTI_THREADED
}

/// Set the calling thread's Accelerate model from an rstsr-style thread count.
///
/// `n == 1` selects the single-threaded model; any other value (`0` = default, `>= 2`) selects
/// the multi-threaded model, whose actual width the library decides per call. The value is a
/// model selector, not a width request: Accelerate has no thread-count API.
pub fn set_num_threads(n: usize) {
    set_parallel(n != 1);
}

/// The calling thread's Accelerate model: `1` if single-threaded, `0` if multi-threaded.
///
/// This mirrors Apple's enum values and [`DeviceAccelerate::new`]'s `0 = default` convention.
/// It is a model, not a count: `0` does not mean "zero threads" nor "the machine's core count",
/// and no arithmetic on it yields the width Accelerate will actually use.
pub fn get_num_threads() -> usize {
    (unsafe { BLASGetThreading() }) as usize
}

/// Run `f` with the calling thread's model set from `nthreads` (see [`set_num_threads`]); the
/// previous model is restored after `f` returns, not if `f` panics.
///
/// If `f` panics, the thread keeps the value this function set. Rayon reuses worker threads, so
/// a task that panics while confined to single-threaded leaves that worker single-threaded for
/// later, unrelated tasks; check [`is_parallel`] after catching a panic if the process mixes
/// confined and unconfined regions.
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
