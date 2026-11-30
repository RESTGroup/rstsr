//! OpenBLAS >= 0.3.34 pins the thread count process-wide once a global setter
//! has been called (`blas_is_num_threads_set_explicitly`, OpenBLAS #5806); the
//! OpenMP ICV is then ignored, and a GEMM team narrower than the pin spins
//! forever in `inner_thread`. `with_blas_num_threads` must degrade to the pin
//! instead of hanging when that happens.

use rstsr::prelude::*;

extern "C" {
    fn openblas_set_num_threads(n: i32);
    fn openblas_get_num_threads() -> i32;
}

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

    // 4 BLAS threads requested per call; a pinned 16 must not hang the call
    let device = DeviceOpenBLAS::new(4);
    let n = 1024;
    let previous = unsafe { openblas_get_num_threads() };
    unsafe { openblas_set_num_threads(16) };

    let a = rt::asarray((vec![1.0f64; n * n], [n, n], &device));
    let b = rt::asarray((vec![2.0f64; n * n], [n, n], &device));
    let c = &a % &b;
    for value in c.raw().to_vec() {
        assert_eq!(value, 2.0 * n as f64);
    }

    // the guard keeps the team at the pin and leaves the pin itself untouched
    assert_eq!(unsafe { openblas_get_num_threads() }, 16);
    unsafe { openblas_set_num_threads(previous) };
}
