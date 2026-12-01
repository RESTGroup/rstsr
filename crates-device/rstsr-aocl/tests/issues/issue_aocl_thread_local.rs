//! AOCL's `bli_thread_set_num_threads` is process-global: a thread that never
//! calls the API still sees the value, so concurrent rayon workers race on one
//! setting and a worker's region leaves the main thread confined.
//! `with_blas_num_threads` must use the thread-local
//! `bli_thread_set_num_threads_local` instead.

use rstsr_aocl::threading;

#[test]
fn issue_aocl_thread_local() {
    let main = threading::get_num_threads();
    assert!(main >= 1, "unexpected default width {main}");
    let probe = if main == 1 { 2 } else { 1 };

    // the setting round-trips on the calling thread
    threading::set_num_threads(probe);
    assert_eq!(threading::get_num_threads(), probe);
    threading::set_num_threads(main);

    // nested regions restore the calling thread's own value
    let nested = threading::with_num_threads(probe, || {
        let inner = threading::with_num_threads(main, threading::get_num_threads);
        (inner, threading::get_num_threads())
    });
    assert_eq!(nested, (main, probe));

    // a value set here must not be visible to a thread that never calls the API
    threading::set_num_threads(probe);
    let leaked = std::thread::spawn(threading::get_num_threads).join().unwrap();
    threading::set_num_threads(main);
    assert_eq!(leaked, main, "a setting made on one thread leaked to another");

    // and a region on a worker leaves the main thread at its own width
    let worker = std::thread::spawn(|| threading::with_num_threads(1, threading::get_num_threads));
    assert_eq!(worker.join().unwrap(), 1);
    assert_eq!(threading::get_num_threads(), main);
}
