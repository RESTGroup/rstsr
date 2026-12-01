//! OpenBLAS >= 0.3.34 pins the thread count process-wide once a global setter
//! has been called (`blas_is_num_threads_set_explicitly`, OpenBLAS #5806); the
//! OpenMP ICV is then ignored, and a GEMM team narrower than the pin spins
//! forever in `inner_thread`. `with_blas_num_threads` must degrade to the pin
//! instead of hanging when that happens.

use rstsr::prelude::*;
use rstsr_openblas::threading::{get_num_threads, set_num_threads};
// dual-mode wrappers: link-time externs or the dlopen'd library under `dynamic_loading`
use rstsr_openblas_ffi::cblas::{openblas_get_num_threads, openblas_set_num_threads};

/// `(major, minor, patch)` from the linked OpenBLAS config string.
fn openblas_version() -> Option<(u32, u32, u32)> {
    let config = rstsr_openblas::openblas_config();
    let version = config.split_whitespace().nth(1)?;
    let mut parts = version.split('.').map(|part| part.parse::<u32>().ok());
    Some((parts.next()??, parts.next()??, parts.next()??))
}

/// Pinning above the requested width deadlocks from 0.3.34 on OpenMP builds.
fn vulnerable() -> bool {
    rstsr_openblas::openblas_config().contains("USE_OPENMP")
        && matches!(openblas_version(), Some(version) if version >= (0, 3, 34))
}

#[test]
fn issue_openblas_omp_thread_pin() {
    if !vulnerable() {
        println!("skipped: not an OpenBLAS >= 0.3.34 OpenMP build");
        return;
    }

    // 4 BLAS threads requested per call (the rayon pool width); the pin must be above it
    let requested = 4;
    let device = DeviceOpenBLAS::new(requested);
    let n = 1024;
    let previous = unsafe { openblas_get_num_threads() };
    // the pin is capped by the build's `MAX_CPU_NUMBER`; read back what it is
    unsafe { openblas_set_num_threads(16) };
    let pin = unsafe { openblas_get_num_threads() };
    if pin <= requested as i32 {
        println!("skipped: pin capped at {pin} threads, not above the requested {requested}");
        unsafe { openblas_set_num_threads(previous) };
        return;
    }
    let pin = pin as usize;
    // The pin is process-wide and cannot be cleared (OpenBLAS never resets the
    // flag), so it leaks into the rest of this test binary; this test sorts last
    // and the device crates are run with `--test-threads=1`.

    // a narrower request is widened to the pin; checked without any GEMM, so an
    // inactive guard fails here instead of hanging further down
    set_num_threads(2);
    assert_eq!(get_num_threads(), pin, "pin guard did not widen the request (flag symbol not found?)");

    // the matmul requests `requested` threads through `with_blas_num_threads`
    let a = rt::asarray((vec![1.0f64; n * n], [n, n], &device));
    let b = rt::asarray((vec![2.0f64; n * n], [n, n], &device));
    let c = &a % &b;
    for value in c.raw().to_vec() {
        assert_eq!(value, 2.0 * n as f64);
    }

    // the guard keeps the team at the pin and leaves the pin itself untouched
    assert_eq!(get_num_threads(), pin);
    assert_eq!(unsafe { openblas_get_num_threads() }, pin as i32);
    unsafe { openblas_set_num_threads(previous) };
}
