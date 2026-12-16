//! Two-CUDA-GPU peer transfers: exact bidirectional copies, source preservation, destination
//! ordinals, pending-source event ordering, destination-context restoration,
//! and allocation ownership. Set
//! `RSTSR_CUDA_REQUIRE_TWO_GPUS=1` to make an insufficient device count a hard failure.

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;

use crate::host_nd;

fn require_two_cuda() -> usize {
    let count = rstsr_cuda::registry::device_count();
    if count >= 2 {
        return count;
    }
    if std::env::var("RSTSR_CUDA_REQUIRE_TWO_GPUS").ok().as_deref() == Some("1") {
        panic!("RSTSR_CUDA_REQUIRE_TWO_GPUS=1 but only {count} CUDA-visible device(s) are visible");
    }
    eprintln!("skipping test_multi_device: need 2 CUDA-visible devices, found {count}");
    0
}

fn assert_f64_exact(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some((i, (g, w))) = got.iter().zip(want).enumerate().find(|(_, (g, w))| g != w) {
        panic!("{what}: first mismatch at {i}: got {g}, want {w}");
    }
}

fn assert_current_context(device: &DeviceCuda) {
    let current = rstsr_cuda::cudarc::driver::result::ctx::get_current().expect("current CUDA context");
    assert_eq!(current, Some(device.stream().inner().context().cu_ctx()), "destination context remains current");
}

#[test]
fn test_multi_device() {
    let count = require_two_cuda();
    if count < 2 {
        return;
    }
    let d0 = DeviceCuda::new(0);
    let d1 = DeviceCuda::new(1);
    let name0 = d0.ordinal_obj().context().name().expect("device 0 name");
    let name1 = d1.ordinal_obj().context().name().expect("device 1 name");
    eprintln!(
        "CUDA two-GPU: visible={count} ordinal=0 name={name0:?} cc={:?}; ordinal=1 name={name1:?} cc={:?}",
        d0.compute_capability(),
        d1.compute_capability()
    );

    #[cfg(feature = "alloc_trace")]
    let trace_base = rstsr_cuda::buffer::alloc_trace_delta();
    {
        let mut w0 = d0.new_stream();
        let mut w1 = d1.new_stream();
        w0.set_default_order(RowMajor);
        w1.set_default_order(RowMajor);

        let copy_host = vec![10.0f64, -20.0, 30.5, 40.25];
        let src = rt::asarray((copy_host.clone(), [2, 2].c(), &w0)).into_dim::<IxD>();
        let copied = src.to_device(&w1);
        assert_current_context(&d1);
        assert_eq!(copied.device().ordinal(), 1);
        assert_eq!(copied.raw().alloc_stream().ordinal(), 1);
        assert_eq!(host_nd(&copied), copy_host, "to_device exact copy");
        assert_eq!(host_nd(&src), copy_host, "to_device preserves its source");
        assert_ne!(copied.raw().device_ptr(), src.raw().device_ptr());

        let into = rt::asarray((copy_host.clone(), [2, 2].c(), &w0)).into_dim::<IxD>();
        let into = into.into_device(&w1);
        assert_current_context(&d1);
        assert_eq!(into.device().ordinal(), 1);
        assert_eq!(host_nd(&into), copy_host, "into_device exact copy");
        let back = into.to_device(&w0);
        assert_current_context(&d0);
        assert_eq!(back.device().ordinal(), 0);
        assert_eq!(host_nd(&back), copy_host, "reverse-direction exact copy");

        // Pending source work is captured by a source-context event before the peer copy.
        let n = 1usize << 20;
        let base0: Tensor<f64, _, _> = rt::arange((0.0, n as f64, 1.0, &w0));
        let pending0 = &base0 + &base0;
        let copied_pending = pending0.to_device(&w1);
        assert_current_context(&d1);
        let expected0: Vec<f64> = (0..n).map(|i| 2.0 * i as f64).collect();
        assert_f64_exact(&host_nd(&copied_pending), &expected0, "to_device waits for pending source work");

        let base1: Tensor<f64, _, _> = rt::arange((1.0, 1.0 + 2.0 * n as f64, 2.0, &w1));
        let pending1 = &base1 + &base1;
        let moved_pending = pending1.into_device(&w0);
        assert_current_context(&d0);
        let expected1: Vec<f64> = (0..n).map(|i| 2.0 * (1.0 + 2.0 * i as f64)).collect();
        assert_f64_exact(&host_nd(&moved_pending), &expected1, "into_device waits for pending source work");
    }

    #[cfg(feature = "alloc_trace")]
    assert_eq!(rstsr_cuda::buffer::alloc_trace_delta(), trace_base, "alloc_trace leak across the two-GPU test");
    eprintln!("RSTSR_CUDA_TWO_GPU_PASS");
}
