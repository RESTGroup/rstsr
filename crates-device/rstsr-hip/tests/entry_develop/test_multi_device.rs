//! Two-HIP-GPU semantics: distinct canonical ordinals/contexts/streams, independent work and
//! compiled kernels, source/sentinel isolation, mixed-ordinal refusal, cross-ordinal transfers
//! and ordering, event behavior, poison isolation, and same-ordinal zero-copy relabeling.

use rstsr::prelude::*;
use rstsr_hip::cudarc::driver::{LaunchConfig, PushKernelArg};
use rstsr_hip::prelude::DeviceHip;
use rstsr_hip::prelude_dev::*;
use std::ffi::CStr;
use std::sync::Arc;

use crate::host_nd;

fn device_info(ordinal: usize) -> (String, String) {
    let name = rstsr_hip::hiprc::hip::result::device::get_name(ordinal as i32).expect("device name");
    let props = rstsr_hip::hiprc::hip::result::device::get_properties(ordinal as i32).expect("device properties");
    // SAFETY: `gcnArchName` is a NUL-terminated device-property array.
    let gfx = unsafe { CStr::from_ptr(props.gcnArchName.as_ptr()) }.to_string_lossy().into_owned();
    (name, gfx)
}

fn assert_f64_exact(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some((i, (g, w))) = got.iter().zip(want).enumerate().find(|(_, (g, w))| g != w) {
        panic!("{what}: first mismatch at {i}: got {g}, want {w}");
    }
}

fn require_two_hip() -> usize {
    let count = rstsr_hip::registry::device_count();
    if count >= 2 {
        return count;
    }
    if std::env::var("RSTSR_HIP_REQUIRE_TWO_GPUS").ok().as_deref() == Some("1") {
        panic!("RSTSR_HIP_REQUIRE_TWO_GPUS=1 but only {count} HIP-visible device(s) are visible");
    }
    eprintln!("skipping test_multi_device: need 2 HIP-visible devices, found {count}");
    0
}

#[test]
fn test_multi_device() {
    let count = require_two_hip();
    if count < 2 {
        return;
    }
    let (name0, gfx0) = device_info(0);
    let (name1, gfx1) = device_info(1);
    eprintln!(
        "RSTSR_HIP two-GPU: visible={count} ordinal=0 name={name0:?} arch={gfx0}; ordinal=1 name={name1:?} arch={gfx1}"
    );

    let d0 = DeviceHip::new(0);
    let d1 = DeviceHip::new(1);

    #[cfg(feature = "alloc_trace")]
    let trace_base = rstsr_hip::buffer::alloc_trace_delta();

    {
        // Canonical per-ordinal contexts and default streams.
        let d0_again = DeviceHip::new(0);
        assert_eq!(d0.ordinal(), 0);
        assert_eq!(d1.ordinal(), 1);
        assert!(Arc::ptr_eq(d0.ordinal_obj(), d0_again.ordinal_obj()));
        assert!(Arc::ptr_eq(d0.stream(), d0_again.stream()));
        assert!(Arc::ptr_eq(d0.ordinal_obj().context(), d0_again.ordinal_obj().context()));
        assert!(!Arc::ptr_eq(d0.ordinal_obj(), d1.ordinal_obj()));
        assert!(!Arc::ptr_eq(d0.ordinal_obj().context(), d1.ordinal_obj().context()));
        assert!(!Arc::ptr_eq(d0.stream(), d1.stream()));
        assert_eq!(d0.stream().ordinal(), 0);
        assert_eq!(d1.stream().ordinal(), 1);

        // Fresh execution streams on each ordinal (independent allocations and workspace slots).
        let mut w0 = d0.new_stream();
        w0.set_default_order(RowMajor);
        let mut w1 = d1.new_stream();
        w1.set_default_order(RowMajor);
        assert_eq!(w0.ordinal(), 0);
        assert_eq!(w1.ordinal(), 1);
        assert_eq!(w0.stream().ordinal(), 0);
        assert_eq!(w1.stream().ordinal(), 1);
        assert!(!Arc::ptr_eq(w0.stream(), d0.stream()));
        assert!(!Arc::ptr_eq(w1.stream(), d1.stream()));

        let alloc0 = rt::asarray((vec![1.0f64, 2.0, 3.0], &w0));
        let alloc1 = rt::asarray((vec![-1.0f64, -2.0, -3.0], &w1));
        assert_eq!(alloc0.raw().alloc_stream().ordinal(), 0, "ordinal-0 allocation stream");
        assert_eq!(alloc1.raw().alloc_stream().ordinal(), 1, "ordinal-1 allocation stream");
        assert_eq!(alloc0.raw().alloc_stream().inner().cu_stream(), w0.stream().inner().cu_stream());
        assert_eq!(alloc1.raw().alloc_stream().inner().cu_stream(), w1.stream().inner().cu_stream());

        // Independent different numerical work on the two ordinals, checked against host values.
        let a0 = rt::asarray((vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &w0)).into_dim::<Ix2>();
        let b0 = rt::asarray((vec![7.0f64, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2].c(), &w0)).into_dim::<Ix2>();
        let a1 = rt::asarray((vec![1.0f64, 0.0, 0.0, 1.0, 2.0, -1.0], [3, 2].c(), &w1)).into_dim::<Ix2>();
        let b1 = rt::asarray((vec![3.0f64, 1.0, 2.0, 4.0, 5.0, 6.0], [2, 3].c(), &w1)).into_dim::<Ix2>();
        let c0 = rt::matmul(&a0, &b0);
        let c1 = rt::matmul(&a1, &b1);
        assert_eq!(host_nd(&c0), vec![58.0, 64.0, 139.0, 154.0], "ordinal-0 matmul");
        assert_eq!(host_nd(&c1), vec![3.0, 1.0, 2.0, 4.0, 5.0, 6.0, 2.0, -3.0, -2.0], "ordinal-1 matmul");

        // Independent compiled kernel functions/resources: same source, one function per ordinal.
        let src = r#"
extern "C" __global__ void ext_multi_device_write(float* p, float v) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        p[0] = v;
    }
}
"#;
        let key0 = rstsr_hip::kernel::make_key(w0.ordinal_obj(), "ext_multi_device_write", src, &[]).unwrap();
        let key1 = rstsr_hip::kernel::make_key(w1.ordinal_obj(), "ext_multi_device_write", src, &[]).unwrap();
        let f0 = w0.ordinal_obj().kernel_function(&key0).unwrap();
        let f1 = w1.ordinal_obj().kernel_function(&key1).unwrap();
        assert!(!Arc::ptr_eq(&f0, &f1), "compiled kernel functions are per ordinal");
        assert_ne!(f0.cu_function(), f1.cu_function(), "raw kernel resources are distinct");

        let stream0 = w0.stream().inner().clone();
        let stream1 = w1.stream().inner().clone();
        let mut y0 = stream0.clone_htod(&[0.0f32]).unwrap();
        let mut y1 = stream1.clone_htod(&[0.0f32]).unwrap();
        let (v0, v1) = (11.5f32, -3.25f32);
        // SAFETY: arguments match each kernel signature; the buffers outlive the enqueue and
        // each stream is synchronized before readback.
        unsafe {
            stream0.launch_builder(&f0).arg(&mut y0).arg(&v0).launch(LaunchConfig::for_num_elems(1)).unwrap();
            stream1.launch_builder(&f1).arg(&mut y1).arg(&v1).launch(LaunchConfig::for_num_elems(1)).unwrap();
        }
        stream0.synchronize().unwrap();
        stream1.synchronize().unwrap();
        assert_eq!(stream0.clone_dtoh(&y0).unwrap(), vec![v0], "ordinal-0 kernel result");
        assert_eq!(stream1.clone_dtoh(&y1).unwrap(), vec![v1], "ordinal-1 kernel result");

        // Source/sentinel isolation: work on one ordinal leaves the other's data untouched.
        let host0 = vec![1.0f64, 2.0, 3.0];
        let host1 = vec![-9.0f64, -10.0, -11.0];
        let s0 = rt::asarray((host0.clone(), &w0));
        let s1 = rt::asarray((host1.clone(), &w1));
        let r0 = &s0 + &s0;
        let r1 = &s1 + &s1;
        assert_eq!(host_nd(&r0), vec![2.0, 4.0, 6.0]);
        assert_eq!(host_nd(&r1), vec![-18.0, -20.0, -22.0]);
        assert_eq!(host_nd(&s0), host0, "ordinal-0 source values unchanged");
        assert_eq!(host_nd(&s1), host1, "ordinal-1 sentinel values unchanged");

        // Mixed-ordinal arithmetic is a DeviceMismatch.
        let mixed_a = rt::asarray((vec![1.0f64, 2.0], &w0));
        let mixed_b = rt::asarray((vec![3.0f64, 4.0], &w1));
        let err = rt::add_f(&mixed_a, &mixed_b).err().expect("mixed-ordinal add refused");
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "mixed-ordinal arithmetic: {err:?}");

        // Same-ordinal relabeling is zero-copy; `to_device` borrows and stays zero-copy too.
        let relabel_host = vec![4.0f64, 5.0, 6.0];
        let owned = rt::asarray((relabel_host.clone(), &w0));
        let ptr = owned.raw().device_ptr();
        let mut relabel_dev = w0.new_stream();
        relabel_dev.set_default_order(ColMajor);
        let relabeled = owned.change_device(&relabel_dev);
        assert_eq!(relabeled.raw().device_ptr(), ptr, "same-ordinal change_device must not copy");
        assert!(Arc::ptr_eq(relabeled.device().ordinal_obj(), w0.ordinal_obj()));
        assert!(Arc::ptr_eq(relabeled.device().stream(), relabel_dev.stream()));
        assert!(!relabeled.device().same_device(&w0), "the default-order difference participates");
        assert_eq!(host_nd(&relabeled), relabel_host);

        let borrowed = rt::asarray((relabel_host.clone(), &w0));
        let borrowed_ptr = borrowed.raw().device_ptr();
        let retagged = borrowed.to_device(&relabel_dev);
        assert_eq!(retagged.raw().device_ptr(), borrowed_ptr, "same-ordinal to_device must not copy");
        assert_eq!(host_nd(&borrowed), relabel_host, "borrowed source unchanged");
        assert_eq!(host_nd(&retagged), relabel_host);

        // Cross-ordinal `change_device` refuses; `to_device`/`into_device` copy exactly.
        let cross = rt::asarray((vec![7.0f64, 8.0], &w0));
        let err = cross.change_device_f(&w1).err().expect("cross-ordinal change_device refused");
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "cross-ordinal change_device: {err:?}");
        assert!(format!("{err}").contains("into_device"), "refusal names into_device: {err}");

        let copy_host = vec![10.0f64, -20.0, 30.5, 40.25];
        let src = rt::asarray((copy_host.clone(), [2, 2].c(), &w0)).into_dim::<IxD>();
        let copied = src.to_device(&w1);
        assert_eq!(copied.device().ordinal(), 1);
        assert_eq!(copied.raw().alloc_stream().ordinal(), 1);
        assert_eq!(host_nd(&copied), copy_host, "to_device exact copy");
        assert_eq!(host_nd(&src), copy_host, "to_device leaves its borrowed source unchanged");
        assert_ne!(copied.raw().device_ptr(), src.raw().device_ptr());

        let into = rt::asarray((copy_host.clone(), [2, 2].c(), &w0)).into_dim::<IxD>();
        let into = into.into_device(&w1);
        assert_eq!(into.device().ordinal(), 1);
        assert_eq!(into.raw().alloc_stream().ordinal(), 1);
        assert_eq!(host_nd(&into), copy_host, "into_device exact copy");
        let back = into.to_device(&w0);
        assert_eq!(back.device().ordinal(), 0);
        assert_eq!(host_nd(&back), copy_host, "reverse-direction exact copy");

        // Ordering: source work pending on a fresh stream must be complete before the copy.
        let n = 1usize << 21;
        let base0: Tensor<f64, _, _> = rt::arange((0.0, n as f64, 1.0, &w0));
        let pending0 = &base0 + &base0;
        let copied_pending = pending0.to_device(&w1);
        let expected0: Vec<f64> = (0..n).map(|i| 2.0 * i as f64).collect();
        assert_f64_exact(&host_nd(&copied_pending), &expected0, "to_device waits for pending source work");

        let base1: Tensor<f64, _, _> = rt::arange((1.0, 1.0 + 2.0 * n as f64, 2.0, &w1));
        let pending1 = &base1 + &base1;
        let moved_pending = pending1.into_device(&w0);
        let expected1: Vec<f64> = (0..n).map(|i| 2.0 * (1.0 + 2.0 * i as f64)).collect();
        assert_f64_exact(&host_nd(&moved_pending), &expected1, "into_device waits for pending source work");

        // Per-stream poison isolation (the poison record lives on the stream).
        let mut p0a = w0.new_stream();
        let mut p0b = w0.new_stream();
        let mut p1 = w1.new_stream();
        p0a.set_default_order(RowMajor);
        p0b.set_default_order(RowMajor);
        p1.set_default_order(RowMajor);
        let bad = rt::asarray((vec![1.0f64, 0.0, 0.0, -1.0], [2, 2].c(), &p0a)).into_dim::<Ix2>();
        let _ = rt::linalg::cho_factor_f(bad.view()).expect("the default policy returns factors");
        assert!(rstsr_hip::linalg::poisoned_f(&p0a).unwrap().is_some(), "failure recorded on its stream");
        assert!(rstsr_hip::linalg::poisoned_f(&p0b).unwrap().is_none(), "another stream is clean");
        assert!(rstsr_hip::linalg::poisoned_f(&p1).unwrap().is_none(), "another ordinal is clean");
        assert!(rstsr_hip::linalg::poisoned_f(&p0a).unwrap().is_none(), "the query clears its stream");

        // Same-ordinal events remain valid; cross-ordinal event record/wait fails early.
        let ev0 = rstsr_hip::event::CudaEvent::new_f(&w0).unwrap();
        let same_stream = w0.new_stream();
        ev0.record_f(same_stream.stream()).expect("same-ordinal record");
        ev0.wait_f(same_stream.stream()).expect("same-ordinal wait");
        ev0.synchronize_f().expect("same-ordinal event synchronize");
        assert!(ev0.is_complete_f().unwrap(), "same-ordinal event completes");

        let ev1 = rstsr_hip::event::CudaEvent::new_f(&w1).unwrap();
        let err = ev1.record_f(w0.stream()).err().expect("cross-ordinal record refused");
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "cross-ordinal record: {err:?}");
        let err = ev1.wait_f(w0.stream()).err().expect("cross-ordinal wait refused");
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "cross-ordinal wait: {err:?}");
        let err = ev0.wait_f(w1.stream()).err().expect("cross-ordinal wait refused");
        assert!(matches!(err.inner, RSTSRError::DeviceMismatch(_)), "cross-ordinal wait: {err:?}");
    }

    #[cfg(feature = "alloc_trace")]
    assert_eq!(rstsr_hip::buffer::alloc_trace_delta(), trace_base, "alloc_trace leak across the two-GPU test");

    eprintln!("RSTSR_HIP_TWO_GPU_PASS");
}
