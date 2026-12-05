//! The `cusolver_wrap` machine layer on hardware: per-stream handle creation,
//! independence of two streams, the math-mode round trip, and the
//! workspace-size cache.

use rstsr_cuda::cusolver_wrap::{self, CusolverHandle, WorkspaceKey};
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;

#[test]
fn cusolver_wrap_machine_layer() {
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
    let dev = DeviceCuda::default();

    // the per-stream slot creates and caches the handle
    let s1 = CudaStreamObj::new_f(&dev).unwrap();
    let h1: &std::sync::Arc<CusolverHandle> = s1.cusolver().expect("libcusolver should load on a CUDA machine");
    assert!(!h1.handle().is_null());
    // cached: the second call returns the same handle
    let h1b = s1.cusolver().unwrap();
    assert!(std::ptr::eq(std::sync::Arc::as_ptr(h1), std::sync::Arc::as_ptr(h1b)));

    // a second stream object gets its own handle
    let s2 = CudaStreamObj::new_f(&dev).unwrap();
    let h2 = s2.cusolver().unwrap();
    assert_ne!(h1.handle(), h2.handle());

    // math-mode round trip (`Default` is the only mode carried)
    // SAFETY: the handle is live and this test is the only user of this stream.
    let got = unsafe { cusolver_wrap::math::get_math_mode(h1.handle()) }.unwrap();
    assert_eq!(got, cusolver_wrap::MathMode::Default);
    // SAFETY: as above.
    unsafe { cusolver_wrap::math::set_math_mode(h1.handle(), cusolver_wrap::MathMode::Default) }.unwrap();

    // workspace-size cache: hit for the same key, miss for another
    let key = WorkspaceKey { routine: "potrf", dtype_size: 8, n: 4096, lower: true, math_mode: 1 };
    assert_eq!(h1.workspace().size(&key), None);
    h1.workspace().insert(key, 384);
    assert_eq!(h1.workspace().size(&key), Some(384));
    let other = WorkspaceKey { routine: "potrf", dtype_size: 8, n: 1024, lower: true, math_mode: 1 };
    assert_eq!(h1.workspace().size(&other), None);
    // the two triangles of one size are different queries
    let upper = WorkspaceKey { routine: "potrf", dtype_size: 8, n: 4096, lower: false, math_mode: 1 };
    assert_eq!(h1.workspace().size(&upper), None);

    // stream-level synchronization still works with the handles alive
    s1.synchronize();
    s2.synchronize();
}
