#![doc = include_str!("threading.md")]

use crate::prelude_dev::*;
#[cfg(any(feature = "openmp", feature = "dynamic_loading"))]
use core::ffi::c_int;
use rstsr_blas_traits::prelude_dev::*;
use std::sync::Mutex;

use rstsr_openblas_ffi::cblas::{OPENBLAS_OPENMP, OPENBLAS_SEQUENTIAL, OPENBLAS_THREAD};

/* #region required openmp ffi */

/* #endregion */

/* #region parallel scheme */

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenBLASParallel {
    Sequential,
    Thread,
    OpenMP,
}

pub fn get_parallel() -> OpenBLASParallel {
    unsafe {
        match rstsr_openblas_ffi::cblas::openblas_get_parallel().try_into().unwrap() {
            OPENBLAS_SEQUENTIAL => OpenBLASParallel::Sequential,
            OPENBLAS_THREAD => OpenBLASParallel::Thread,
            OPENBLAS_OPENMP => {
                if cfg!(any(feature = "openmp", feature = "dynamic_loading")) {
                    OpenBLASParallel::OpenMP
                } else {
                    panic!(concat!(
                        "OpenMP-built `libopenblas` detected, but this crate was built without features `openmp` or `dynamic_loading`.\n",
                        "Please either\n",
                        "- enable feature `openmp` of `rstsr-openblas` (a default feature of this crate; the integration crate `rstsr` also enables it by default whenever its `openblas` feature is on — with non-default `rstsr` features, add it via a direct `rstsr-openblas` dependency), and link the OpenMP runtime (e.g. `gomp` on Linux, `omp` on macOS) in build.rs or `RUSTFLAGS`;\n",
                        "- enable feature `dynamic_loading` when building `rstsr-openblas` and rebuild this crate, and everything will be determined at runtime;\n",
                        "- run with libopenblas compiled with pthread, and no OpenMP runtime is needed.",
                    ))
                }
            },
            _ => panic!("Unknown parallelism type"),
        }
    }
}

/* #endregion */

/* #region openmp pinned thread count */

/// OpenBLAS 0.3.34 pins the thread count process-wide once
/// `openblas_set_num_threads*` has been called: `num_cpu_avail()` then returns
/// `blas_cpu_number` instead of the OpenMP ICV, and a GEMM team narrower than
/// that pin spins forever in `inner_thread` (OpenBLAS issue #5806). The flag is
/// not in the public headers (so not in the FFI crate either) and is resolved
/// by name at runtime: from the global scope when linked, from the loaded
/// library under `dynamic_loading` through the FFI crate's `try_lookup_ptr`
/// (`libloading` opens it `RTLD_LOCAL`, which `dlsym(RTLD_DEFAULT)` cannot
/// see). An absent symbol (older OpenBLAS,
/// statically linked OpenBLAS, the stock macOS export list, unsupported
/// platform) means "no pin" to this guard; with the stock macOS dylib the
/// symbol is not exported, so the guard is inert and callers must follow the
/// module-level threading contract.
#[cfg(any(feature = "openmp", feature = "dynamic_loading"))]
mod openmp_pin {
    use core::ffi::{c_int, CStr};
    use std::sync::OnceLock;

    const FLAG: &CStr = c"blas_is_num_threads_set_explicitly";

    #[cfg(feature = "dynamic_loading")]
    fn flag_addr() -> Option<*const c_int> {
        static ADDR: OnceLock<Option<usize>> = OnceLock::new();
        let addr = ADDR.get_or_init(|| {
            // resolve inside the library the loader opened; it is opened `RTLD_LOCAL`, so
            // `dlsym(RTLD_DEFAULT)` cannot see it
            let name = FLAG.to_str().ok()?;
            rstsr_openblas_ffi::cblas::try_lookup_ptr(name).map(|ptr| ptr as usize)
        });
        addr.map(|addr| addr as *const c_int)
    }

    #[cfg(all(unix, not(feature = "dynamic_loading")))]
    fn flag_addr() -> Option<*const c_int> {
        static ADDR: OnceLock<Option<usize>> = OnceLock::new();
        let addr = ADDR.get_or_init(|| unsafe {
            let sym = libc::dlsym(libc::RTLD_DEFAULT, FLAG.as_ptr());
            if sym.is_null() {
                None
            } else {
                Some(sym as usize)
            }
        });
        addr.map(|addr| addr as *const c_int)
    }

    #[cfg(not(any(unix, feature = "dynamic_loading")))]
    fn flag_addr() -> Option<*const c_int> {
        None
    }

    /// Pinned thread count, when the linked OpenBLAS has one.
    pub(super) fn pinned() -> Option<usize> {
        let addr = flag_addr()?;
        if unsafe { core::ptr::read_volatile(addr) } == 0 {
            return None;
        }
        Some(unsafe { rstsr_openblas_ffi::cblas::openblas_get_num_threads() as usize })
    }

    pub(super) fn warn_once(pinned: usize, requested: usize) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let why = if requested < pinned { "a narrower team would deadlock" } else { "a wider request is ignored" };
            eprintln!(
                "rstsr-openblas: the linked OpenBLAS has a pinned thread count ({pinned} threads), \
                 so the OpenMP per-thread setting cannot take effect (requested {requested}); \
                 OpenBLAS keeps using {pinned} threads ({why}; OpenBLAS #5806). \
                 Remove the out-of-band `openblas_set_num_threads*` call, or set the default via \
                 `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS` instead."
            );
        });
    }
}

/* #endregion */

/* #region threading number control */

struct OpenBLASConfig {
    parallel: Option<u32>,
}

impl OpenBLASConfig {
    fn set_num_threads(&mut self, n: usize) {
        unsafe {
            match self.get_parallel() {
                OPENBLAS_THREAD => rstsr_openblas_ffi::cblas::openblas_set_num_threads(n as i32),
                #[cfg(any(feature = "openmp", feature = "dynamic_loading"))]
                OPENBLAS_OPENMP => {
                    // a pinned OpenBLAS ignores the ICV; keep the team at least that wide
                    let n = match openmp_pin::pinned() {
                        Some(pinned) if pinned != n => {
                            openmp_pin::warn_once(pinned, n);
                            pinned.max(n)
                        },
                        _ => n,
                    };
                    rstsr_openblas_ffi::cblas::omp_set_num_threads(n as c_int)
                },
                _ => (),
            }
        }
    }

    fn get_num_threads(&mut self) -> usize {
        unsafe {
            match self.get_parallel() {
                OPENBLAS_THREAD => rstsr_openblas_ffi::cblas::openblas_get_num_threads() as usize,
                #[cfg(any(feature = "openmp", feature = "dynamic_loading"))]
                OPENBLAS_OPENMP => rstsr_openblas_ffi::cblas::omp_get_max_threads() as usize,
                _ => 1,
            }
        }
    }

    fn get_parallel(&mut self) -> u32 {
        match self.parallel {
            Some(p) => p,
            None => {
                let p = unsafe { rstsr_openblas_ffi::cblas::openblas_get_parallel() } as u32;
                if cfg!(any(feature = "openmp", feature = "dynamic_loading")) || p != OPENBLAS_OPENMP {
                    self.parallel = Some(p);
                    p
                } else {
                    panic!(concat!(
                        "OpenMP-built `libopenblas` detected, but this crate was built without features `openmp` or `dynamic_loading`.\n",
                        "Please either\n",
                        "- enable feature `openmp` of `rstsr-openblas` (a default feature of this crate; the integration crate `rstsr` also enables it by default whenever its `openblas` feature is on — with non-default `rstsr` features, add it via a direct `rstsr-openblas` dependency), and link the OpenMP runtime (e.g. `gomp` on Linux, `omp` on macOS) in build.rs or `RUSTFLAGS`;\n",
                        "- enable feature `dynamic_loading` when building `rstsr-openblas` and rebuild this crate, and everything will be determined at runtime;\n",
                        "- run with libopenblas compiled with pthread, and no OpenMP runtime is needed.",
                    ))
                }
            },
        }
    }
}

static INTERNAL: Mutex<OpenBLASConfig> = Mutex::new(OpenBLASConfig { parallel: None });

/// Set number of threads for OpenBLAS.
///
/// This function should be safe to call from multiple threads.
///
/// On an OpenMP build of OpenBLAS 0.3.34 or later, a thread count pinned by an
/// out-of-band `openblas_set_num_threads*` call takes precedence over the OpenMP
/// setting. The request is then raised to at least the pin (a narrower team
/// would deadlock, OpenBLAS #5806) and a warning is printed once if the two
/// differ.
///
/// This guard is best-effort: it only applies to calls that pass through here
/// after the pin was set. A BLAS or LAPACK call made from a thread whose OpenMP
/// setting is already narrower than the pin deadlocks before this can help, so
/// do not call `openblas_set_num_threads*` in the same process at all.
///
/// See the [module documentation](self) for the full process-wide pin contract.
pub fn set_num_threads(n: usize) {
    INTERNAL.lock().unwrap().set_num_threads(n);
}

/// Get the number of threads OpenBLAS is set to use.
///
/// On an OpenMP build this is the calling thread's OpenMP setting, which is what
/// [`set_num_threads`] writes; it is not necessarily the width OpenBLAS uses
/// when a thread count has been pinned (see [`set_num_threads`]).
///
/// See the [module documentation](self) for the pin contract.
pub fn get_num_threads() -> usize {
    INTERNAL.lock().unwrap().get_num_threads()
}

/// Run `f` with the calling thread's OpenBLAS thread count set to
/// `nthreads`, and restore the previous value after `f` returns.
///
/// On an OpenMP build this writes the calling thread's OpenMP ICV; it does not
/// create or clear an OpenBLAS pin. See the [module documentation](self) for
/// the pin contract.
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
