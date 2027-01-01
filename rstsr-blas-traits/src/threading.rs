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
//!
//! rstsr backend `with_blas_num_threads` calls also record an explicit pin on the
//! calling thread (`get_blas_thread_pin`) for the dynamic extent of the closure, so
//! nested helpers that choose a BLAS team size can honor it instead of overriding it.

use core::cell::Cell;

thread_local! {
    static BLAS_THREAD_PIN: Cell<Option<usize>> = const { Cell::new(None) };
}

struct PinRestore(Option<usize>);

impl Drop for PinRestore {
    fn drop(&mut self) {
        BLAS_THREAD_PIN.with(|pin| pin.set(self.0));
    }
}

/// Run `f` with an explicit BLAS thread pin recorded on the calling thread.
///
/// Backends call this inside their `with_num_threads` / `with_blas_num_threads`
/// entry points. The pin is thread-local, nestable (the innermost value is
/// active), and restored to the previous pin on drop, including unwinds.
pub fn with_blas_thread_pin<T>(nthreads: usize, f: impl FnOnce() -> T) -> T {
    let prev = BLAS_THREAD_PIN.with(|pin| pin.replace(Some(nthreads)));
    let _restore = PinRestore(prev);
    f()
}

/// The innermost explicit BLAS thread pin active on the calling thread, if any.
///
/// Returns `Some(n)` only inside a `with_blas_num_threads` (or `with_num_threads`)
/// closure on this thread; an ambient thread count set by `set_blas_num_threads`
/// is not reported as a pin.
pub fn get_blas_thread_pin() -> Option<usize> {
    BLAS_THREAD_PIN.with(|pin| pin.get())
}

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
    /// `f` panics. While `f` runs, `get_blas_thread_pin` returns `Some(nthreads)`
    /// on the calling thread.
    fn with_blas_num_threads<T>(&self, nthreads: usize, f: impl FnOnce() -> T) -> T {
        with_blas_thread_pin(nthreads, || {
            let n = self.get_blas_num_threads();
            self.set_blas_num_threads(nthreads);
            let result = f();
            self.set_blas_num_threads(n);
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBlas(Cell<usize>);

    impl BlasThreadAPI for MockBlas {
        fn set_blas_num_threads(&self, nthreads: usize) {
            self.0.set(nthreads);
        }
        fn get_blas_num_threads(&self) -> usize {
            self.0.get()
        }
    }

    #[test]
    fn pin_scope_and_nesting() {
        assert_eq!(get_blas_thread_pin(), None);
        with_blas_thread_pin(4, || {
            assert_eq!(get_blas_thread_pin(), Some(4));
            with_blas_thread_pin(1, || assert_eq!(get_blas_thread_pin(), Some(1)));
            assert_eq!(get_blas_thread_pin(), Some(4));
        });
        assert_eq!(get_blas_thread_pin(), None);
    }

    #[test]
    fn pin_restored_on_unwind() {
        let r = std::panic::catch_unwind(|| {
            with_blas_thread_pin(5, || panic!("unwind inside pin"));
        });
        assert!(r.is_err());
        assert_eq!(get_blas_thread_pin(), None);
    }

    #[test]
    fn default_trait_method_records_pin_and_restores_count() {
        let dev = MockBlas(Cell::new(8));
        assert_eq!(get_blas_thread_pin(), None);
        dev.with_blas_num_threads(1, || {
            assert_eq!(get_blas_thread_pin(), Some(1));
            assert_eq!(dev.get_blas_num_threads(), 1);
        });
        assert_eq!(get_blas_thread_pin(), None);
        assert_eq!(dev.get_blas_num_threads(), 8);
    }
}
