//! Accelerate's `BLASSetThreading` / `BLASGetThreading` are thread-local: the model must
//! round-trip on the calling thread in both forms, a nested region must restore the caller's
//! own model, and a setting made on one thread must never be visible on another.

use rstsr_accelerate::threading;

fn restore_to(model: usize) {
    threading::set_num_threads(model);
}

#[test]
fn issue_accelerate_thread_local() {
    let entry = threading::get_num_threads();
    let entry_parallel = threading::is_parallel();

    // the model round-trips in both forms
    threading::set_num_threads(1);
    assert_eq!(threading::get_num_threads(), 1);
    assert!(!threading::is_parallel());
    threading::set_num_threads(4);
    assert_eq!(threading::get_num_threads(), 0);
    assert!(threading::is_parallel());
    threading::set_num_threads(0);
    assert!(threading::is_parallel());

    // boolean form agrees
    threading::set_parallel(false);
    assert!(!threading::is_parallel());
    threading::set_parallel(true);
    assert!(threading::is_parallel());

    // a nested region restores the calling thread's own model
    restore_to(1);
    let nested = threading::with_num_threads(0, || {
        let inner = threading::with_num_threads(1, threading::is_parallel);
        (inner, threading::is_parallel())
    });
    assert_eq!(nested, (true, false));

    // a region on this thread must not leak into a fresh thread (fresh threads start multi)
    restore_to(1);
    let leaked = std::thread::spawn(|| {
        let model = threading::get_num_threads();
        threading::set_num_threads(1);
        model
    })
    .join()
    .unwrap();
    restore_to(leaked);
    assert_eq!(leaked, 0, "a fresh thread should start multi-threaded, not inherit our single");
    assert_eq!(threading::get_num_threads(), 1, "a set_num_threads on the worker leaked back to the main thread");

    // a worker's confined region leaves the main thread at its own model
    restore_to(0);
    let worker = std::thread::spawn(|| threading::with_num_threads(1, threading::get_num_threads));
    assert_eq!(worker.join().unwrap(), 1);
    assert_eq!(threading::get_num_threads(), 0);

    // leave the process as we found it
    restore_to(entry);
    assert_eq!(threading::is_parallel(), entry_parallel);
}
