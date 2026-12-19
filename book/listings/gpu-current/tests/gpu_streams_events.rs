//! Listing source for the book page on CUDA and HIP streams, events, and pinned memory.
//! Build with `--features hip` or `--features cuda`; run with `-- --test-threads=1`.
#![cfg(any(feature = "cuda", feature = "hip"))]

// ANCHOR: stream_backend_alias
#[cfg(feature = "cuda")]
use rstsr::prelude::rt::cuda as gpu;
#[cfg(feature = "cuda")]
type Dev = rstsr::prelude::rt::cuda::DeviceCuda;
#[cfg(feature = "hip")]
use rstsr::prelude::rt::hip as gpu;
#[cfg(feature = "hip")]
type Dev = rstsr::prelude::rt::hip::DeviceHip;
// ANCHOR_END: stream_backend_alias

use rstsr::prelude::*;
use std::sync::Arc;

// Trait methods used below; they need to be in scope.
use gpu::{CudaSyncAPI, TensorPinnedHostViewAPI, TensorPinnedHostViewMutAPI};

macro_rules! require_device {
    () => {
        if !gpu::is_available() {
            eprintln!("skipping: no GPU device visible");
            return;
        }
    };
}

#[test]
fn default_and_explicit_streams() {
    require_device!();
    // ANCHOR: stream_default_and_explicit_01
    let device = Dev::new(0);
    let default_stream = device.stream();
    // The default stream is the per-ordinal non-blocking stream created by
    // the registry; it is not the driver legacy null stream.
    let explicit = device.new_stream();
    // Attach the fresh stream to another device value on the same ordinal.
    let attached = device.clone().with_stream(explicit.stream());

    let same_default = Arc::ptr_eq(default_stream, Dev::new(0).stream());
    let distinct = !Arc::ptr_eq(default_stream, explicit.stream());
    let attached_same = Arc::ptr_eq(attached.stream(), explicit.stream());
    let same_ordinal = default_stream.ordinal() == explicit.stream().ordinal();
    let same_device = device.same_device(&explicit) && device.same_device(&attached);

    assert!(same_default);
    assert!(distinct);
    assert!(attached_same);
    assert!(same_ordinal);
    assert_eq!(explicit.stream().ordinal(), device.ordinal());
    assert_eq!(device.ordinal(), 0);
    assert!(same_device);

    println!("ordinal: {}", device.ordinal());
    println!("default stream shared by new(0): {}", same_default);
    println!("explicit stream distinct from default: {}", distinct);
    println!("with_stream attached the explicit stream: {}", attached_same);
    println!("streams report the same ordinal: {}", same_ordinal);
    println!("same_device across streams: {}", same_device);
    // output:
    // ordinal: 0
    // default stream shared by new(0): true
    // explicit stream distinct from default: true
    // with_stream attached the explicit stream: true
    // streams report the same ordinal: true
    // same_device across streams: true
    // ANCHOR_END: stream_default_and_explicit_01
}

#[test]
fn same_device_ignores_stream() {
    require_device!();
    // ANCHOR: stream_same_device_01
    let base = Dev::new(0);
    let other_stream = base.new_stream();

    // A stream difference alone keeps the two devices identical.
    let mut col_major = base.clone();
    col_major.set_default_order(ColMajor);
    let mut pinned = base.clone();
    pinned.set_flags_override(Some(gpu::CudaRuntimeFlags::default()));
    let mut pinned2 = base.clone();
    pinned2.set_flags_override(Some(gpu::CudaRuntimeFlags::default()));

    let same_across_streams = base.same_device(&other_stream);
    let same_with_col_major = base.same_device(&col_major);
    let same_with_flags = base.same_device(&pinned);
    let same_with_same_flags = pinned.same_device(&pinned2);

    assert!(same_across_streams);
    assert!(!same_with_col_major);
    assert!(!same_with_flags);
    assert!(same_with_same_flags);

    println!("same ordinal, different streams: same_device = {}", same_across_streams);
    println!("different default order: same_device = {}", same_with_col_major);
    println!("different flags override: same_device = {}", same_with_flags);
    println!("same flags override: same_device = {}", same_with_same_flags);
    // output:
    // same ordinal, different streams: same_device = true
    // different default order: same_device = false
    // different flags override: same_device = false
    // same flags override: same_device = true
    // ANCHOR_END: stream_same_device_01
}

#[test]
fn retag_tensor_across_streams() {
    require_device!();
    // ANCHOR: stream_retag_tensors_01
    let device_a = Dev::new(0);
    let device_b = device_a.new_stream();

    // Every tensor carries its own device value; these are produced on A.
    let a = rt::arange((0.0f64, 8.0, 1.0, &device_a));
    let b = rt::arange((1.0f64, 9.0, 1.0, &device_a));

    // Re-tag b to B: same ordinal, so the buffer is shared, not copied.
    let b_on_b = b.to_device(&device_b);

    // Work enqueued on B reads A's buffer; mixed reads inputs from both streams.
    let on_b = rt::add(&b_on_b, &b_on_b);
    let mixed = rt::add(&a, &b_on_b);

    let cpu = DeviceCpuSerial::default();
    let on_b_vals = on_b.to_device(&cpu).to_vec();
    let mixed_vals = mixed.to_device(&cpu).to_vec();

    let stream_changed = !Arc::ptr_eq(b.device().stream(), b_on_b.device().stream());
    let retagged_on_b = Arc::ptr_eq(b_on_b.device().stream(), device_b.stream());
    let no_copy = std::ptr::eq(b.raw(), b_on_b.raw());
    let same_device = b.device().same_device(b_on_b.device());

    assert!(stream_changed);
    assert!(retagged_on_b);
    assert!(no_copy);
    assert!(same_device);
    assert_eq!(on_b_vals, vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]);
    assert_eq!(mixed_vals, vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]);

    println!("tensor stream changed: {}", stream_changed);
    println!("retagged onto stream B: {}", retagged_on_b);
    println!("same buffer (zero-copy relabel): {}", no_copy);
    println!("same_device across streams: {}", same_device);
    println!("computed on B: {:?}", on_b_vals);
    println!("mixed A and B inputs: {:?}", mixed_vals);
    // output:
    // tensor stream changed: true
    // retagged onto stream B: true
    // same buffer (zero-copy relabel): true
    // same_device across streams: true
    // computed on B: [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    // mixed A and B inputs: [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]
    // ANCHOR_END: stream_retag_tensors_01
}

#[test]
fn event_orders_work() {
    require_device!();
    // ANCHOR: event_orders_work_01
    let device_a = Dev::new(0);
    let device_b = device_a.new_stream();
    let cpu = DeviceCpuSerial::default();

    // Enqueue work on B, then record an event on B. `record` captures only
    // work already enqueued on that stream.
    let x = rt::arange((1.0f64, 9.0, 1.0, &device_b));
    let y = rt::add(&x, &x);
    let event = gpu::CudaEvent::new_f(&device_b).unwrap();
    event.record(device_b.stream());

    // A waits for the recorded point, then enqueues its work on A.
    event.wait(device_a.stream());
    let y_on_a = y.to_device(&device_a);
    let z = rt::add(&y_on_a, &y_on_a);

    // These tensor operations are ordered by RSTSR even without the event; the
    // explicit event is for work you enqueue yourself.

    event.synchronize();
    let complete = event.is_complete_f().unwrap();
    let vals = z.to_device(&cpu).to_vec();

    assert!(complete);
    assert_eq!(vals, vec![4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]);

    println!("event complete after synchronize: {}", complete);
    println!("result on A: {:?}", vals);
    // output:
    // event complete after synchronize: true
    // result on A: [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]
    // ANCHOR_END: event_orders_work_01
}

#[test]
fn synchronize_scopes() {
    require_device!();
    // ANCHOR: sync_scopes_01
    let device = Dev::new(0);
    let other_stream = device.new_stream();
    let pinned_device = gpu::DeviceCudaPinned::new(0);
    let cpu = DeviceCpuSerial::default();

    // Device synchronize waits this device value's execution stream only.
    let a = rt::arange((0.0f64, 8.0, 1.0, &device));
    let b = rt::add(&a, &a);
    device.synchronize();
    // `gpu::synchronize` is the free-function form of `device.synchronize()`.
    gpu::synchronize(&device);

    // Tensor synchronize waits the execution stream and the allocation stream.
    let c = rt::arange((0.0f64, 8.0, 1.0, &other_stream));
    let c_on_device = c.to_device(&device);
    c_on_device.synchronize();
    // `gpu::synchronize_tensor` is the free-function form of the trait method.
    gpu::synchronize_tensor(&c_on_device);

    // Pinned tensor synchronize waits the pinned buffer's event.
    let p = pinned_device.tensor_f(pinned_device.from_vec_f(vec![1.0f64, 2.0, 3.0, 4.0]).unwrap(), [4]).unwrap();
    p.synchronize();

    // DeviceCudaPinned synchronize waits nothing (no-op).
    pinned_device.synchronize();

    let b_vals = b.to_device(&cpu).to_vec();
    let c_vals = c_on_device.to_device(&cpu).to_vec();
    let p_vals = p.to_device(&cpu).to_vec();

    assert_eq!(b_vals, vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]);
    assert_eq!(c_vals, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    assert_eq!(p_vals, vec![1.0, 2.0, 3.0, 4.0]);

    println!("device sync result: {:?}", b_vals);
    println!("tensor sync result: {:?}", c_vals);
    println!("pinned tensor sync result: {:?}", p_vals);
    println!("pinned device sync returned");
    // output:
    // device sync result: [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
    // tensor sync result: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    // pinned tensor sync result: [1.0, 2.0, 3.0, 4.0]
    // pinned device sync returned
    // ANCHOR_END: sync_scopes_01
}

#[test]
fn pinned_allocation() {
    require_device!();
    // ANCHOR: pinned_allocation_01
    let pinned_device = gpu::DeviceCudaPinned::new(0);

    let from_vec = pinned_device.from_vec_f(vec![1.0f64, 2.0, 3.0, 4.0]).unwrap();
    let zeros = pinned_device.zeros_f::<f64>(4).unwrap();
    let full = pinned_device.full_f(4, 2.5f64).unwrap();

    // SAFETY: `alloc_f` leaves elements uninitialized; every element is written
    // through `as_mut_slice` before it is read as `f64`.
    let mut alloc = unsafe { pinned_device.alloc_f::<f64>(4).unwrap() };
    alloc.as_mut_slice().copy_from_slice(&[9.0, 8.0, 7.0, 6.0]);
    // Reading an uninitialized `alloc` result as `T` is undefined behavior.

    assert_eq!(from_vec.len(), 4);
    let from_vec_vals = from_vec.to_vec_f().unwrap();
    assert_eq!(from_vec_vals, vec![1.0, 2.0, 3.0, 4.0]);
    let tensor = pinned_device.tensor_f(from_vec, [2, 2]).unwrap();

    assert_eq!(zeros.len(), 4);
    assert_eq!(zeros.as_slice(), &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(full.len(), 4);
    assert_eq!(full.as_slice(), &[2.5, 2.5, 2.5, 2.5]);
    assert_eq!(alloc.len(), 4);
    assert_eq!(alloc.as_slice(), &[9.0, 8.0, 7.0, 6.0]);
    assert_eq!(tensor.shape(), &[2, 2]);
    let tensor_vals = tensor.raw().to_vec_f().unwrap();
    assert_eq!(tensor_vals, vec![1.0, 2.0, 3.0, 4.0]);

    println!("from_vec_f: len {}, {:?}", from_vec_vals.len(), from_vec_vals);
    println!("zeros_f: {:?}", zeros.as_slice());
    println!("full_f: {:?}", full.as_slice());
    println!("alloc_f (initialized): {:?}", alloc.as_slice());
    println!("tensor_f shape: {:?}", tensor.shape());
    println!("tensor_f values: {:?}", tensor_vals);
    // output:
    // from_vec_f: len 4, [1.0, 2.0, 3.0, 4.0]
    // zeros_f: [0.0, 0.0, 0.0, 0.0]
    // full_f: [2.5, 2.5, 2.5, 2.5]
    // alloc_f (initialized): [9.0, 8.0, 7.0, 6.0]
    // tensor_f shape: [2, 2]
    // tensor_f values: [1.0, 2.0, 3.0, 4.0]
    // ANCHOR_END: pinned_allocation_01
}

#[test]
fn pinned_transfer() {
    require_device!();
    // ANCHOR: pinned_transfer_01
    let device = Dev::new(0);
    let pinned_device = gpu::DeviceCudaPinned::new(0);
    let host: Vec<f64> = (1..=6).map(|i| i as f64).collect();

    // Pinned -> device, borrowing form: the pinned source stays alive.
    let pin_a = pinned_device.tensor_f(pinned_device.from_vec_f(host.clone()).unwrap(), [2, 3]).unwrap();
    let on_device = pin_a.to_device(&device);
    let doubled = rt::add(&on_device, &on_device);

    // Device -> pinned: the copy is enqueued on the device stream. The result
    // is host-ready only after an accessor (or this synchronize) waits the
    // pinned buffer's event.
    let back = doubled.to_device(&pinned_device);
    back.synchronize();
    let got_borrow: Vec<f64> = back.host_view().reshape([-1]).to_vec();

    // Pinned -> device, consuming form: the pinned source's drop waits its event.
    let pin_b = pinned_device.tensor_f(pinned_device.from_vec_f(host.clone()).unwrap(), [2, 3]).unwrap();
    let on_device_b = pin_b.into_device(&device);
    let back_b = on_device_b.to_device(&pinned_device);
    back_b.synchronize();
    let got_consuming: Vec<f64> = back_b.host_view().reshape([-1]).to_vec();

    let expected: Vec<f64> = host.iter().map(|x| 2.0 * x).collect();
    assert_eq!(back.shape(), &[2, 3]);
    assert_eq!(back_b.shape(), &[2, 3]);
    assert_eq!(got_borrow, expected);
    assert_eq!(got_consuming, host);

    println!("borrowing to_device, computed and returned: {:?}", got_borrow);
    println!("consuming into_device, returned: {:?}", got_consuming);
    // output:
    // borrowing to_device, computed and returned: [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    // consuming into_device, returned: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    // ANCHOR_END: pinned_transfer_01
}

#[test]
fn pinned_host_views() {
    require_device!();
    // ANCHOR: pinned_host_view_01
    let pinned_device = gpu::DeviceCudaPinned::new(0);
    let vals: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let mut t = pinned_device.tensor_f(pinned_device.from_vec_f(vals.clone()).unwrap(), [3, 4]).unwrap();
    let pinned_ptr = t.raw().as_slice().as_ptr();

    // host_view is a zero-copy view on the host device.
    let v = t.host_view();
    let view_zero_copy = v.raw().as_ptr() == pinned_ptr;
    let read_vals = v.reshape([-1]).to_vec();
    drop(v);
    assert!(view_zero_copy);
    assert_eq!(read_vals, vals);

    // host_view_mut is zero-copy too; writes land in the pinned bytes.
    let mut expected = vals.clone();
    expected[5] = -1.0;
    let mut_zero_copy = {
        let mut m = t.host_view_mut();
        let same = m.raw().as_ptr() == pinned_ptr;
        m[&[1usize, 1][..]] = -1.0;
        same
    };
    assert!(mut_zero_copy);
    let written = t.raw().to_vec_f().unwrap();
    assert_eq!(written, expected);

    // A CPU operation on the views writes straight into pinned memory.
    let a = pinned_device.tensor_f(pinned_device.from_vec_f(vals.clone()).unwrap(), [3, 4]).unwrap();
    let mut c = pinned_device.tensor_f(pinned_device.zeros_f::<f64>(12).unwrap(), [3, 4]).unwrap();
    {
        let va = a.host_view();
        let mut vc = c.host_view_mut();
        vc.assign(rt::add(&va, &va));
    }
    let doubled: Vec<f64> = vals.iter().map(|x| 2.0 * x).collect();
    let c_vals = c.raw().to_vec_f().unwrap();
    assert_eq!(c_vals, doubled);

    // Layout is preserved: the transposed view has transposed shape and strides
    // (row-major default order).
    let tv = t.transpose([1, 0]);
    let vt = tv.host_view();
    let transposed_shape = vt.shape().to_vec();
    let transposed_stride = vt.stride().to_vec();
    assert_eq!(transposed_shape, vec![4, 3]);
    assert_eq!(transposed_stride, vec![1, 4]);
    assert_eq!(vt[&[0usize, 1][..]], expected[4]);
    assert_eq!(vt[&[1usize, 0][..]], expected[1]);

    println!("host_view zero-copy: {}", view_zero_copy);
    println!("host_view read: {:?}", read_vals);
    println!("host_view_mut zero-copy: {}", mut_zero_copy);
    println!("host_view_mut write: {:?}", written);
    println!("CPU op into pinned memory: {:?}", c_vals);
    println!("transposed view shape: {:?}, stride: {:?}", transposed_shape, transposed_stride);
    // output:
    // host_view zero-copy: true
    // host_view read: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    // host_view_mut zero-copy: true
    // host_view_mut write: [0.0, 1.0, 2.0, 3.0, 4.0, -1.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    // CPU op into pinned memory: [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]
    // transposed view shape: [4, 3], stride: [1, 4]
    // ANCHOR_END: pinned_host_view_01
}

#[test]
fn pinned_flags() {
    require_device!();
    // ANCHOR: pinned_flags_01
    let pinned_device = gpu::DeviceCudaPinned::new(0);

    // The flag constants are the driver host-allocation bits.
    let default = gpu::pinned_flags::DEFAULT;
    let portable = gpu::pinned_flags::PORTABLE;
    let mapped = gpu::pinned_flags::MAPPED;
    let write_combined = gpu::pinned_flags::WRITE_COMBINED;
    assert_eq!(default, 0);
    assert_eq!(portable, 1);
    assert_eq!(mapped, 2);
    assert_eq!(write_combined, 4);

    // RSTSR never reads a WRITE_COMBINED buffer on the host in its tests, so
    // host reads of write-combined pages are not verified here.
    let n = 16usize;
    // SAFETY: only length and byte length are observed; no element is read.
    let wc = unsafe {
        gpu::PinnedBuffer::<f64>::with_flags_f(pinned_device.context(), n, gpu::pinned_flags::WRITE_COMBINED).unwrap()
    };
    assert_eq!(wc.len(), n);
    assert_eq!(wc.byte_len(), n * 8);

    println!(
        "pinned flags: DEFAULT={}, PORTABLE={}, MAPPED={}, WRITE_COMBINED={}",
        default, portable, mapped, write_combined
    );
    println!("write-combined buffer: len={}, byte_len={}", wc.len(), wc.byte_len());
    // output:
    // pinned flags: DEFAULT=0, PORTABLE=1, MAPPED=2, WRITE_COMBINED=4
    // write-combined buffer: len=16, byte_len=128
    // ANCHOR_END: pinned_flags_01
}

#[test]
fn pipeline_three_streams() {
    require_device!();
    // ANCHOR: stream_pipeline_01
    let base = Dev::new(0);
    let dev_h = base.new_stream();
    let dev_c = base.new_stream();
    let dev_d = base.new_stream();
    let pinned_device = gpu::DeviceCudaPinned::new(0);
    let cpu = DeviceCpuSerial::default();
    let chunks = 4usize;
    let n = 4096usize;

    let host_in: Vec<Vec<f64>> = (0..chunks).map(|c| (0..n).map(|i| (c * n + i) as f64).collect()).collect();

    // Serial reference on the default stream with pageable host memory.
    let serial: Vec<Vec<f64>> = host_in
        .iter()
        .map(|v| {
            let t = rt::asarray((v.clone(), &cpu));
            let g = t.to_device(&base);
            let g2 = rt::add(&g, &g);
            let r = rt::add(&g2, &g);
            r.to_device(&cpu).to_vec()
        })
        .collect();

    // Three-stream pipeline with pinned input and output chunks.
    let pin_in: Vec<_> = host_in
        .iter()
        .map(|v| pinned_device.tensor_f(pinned_device.from_vec_f(v.clone()).unwrap(), [n]).unwrap())
        .collect();
    let mut pin_out = Vec::with_capacity(chunks);
    for src in pin_in.iter() {
        let g_h = src.to_device(&dev_h); // H2D on H
        let g_c = g_h.to_device(&dev_c); // retag to compute stream C
        let g2 = rt::add(&g_c, &g_c); // compute on C
        let r = rt::add(&g2, &g_c);
        let r_d = r.to_device(&dev_d); // retag to D2H stream D
        let out = r_d.to_device(&pinned_device); // D2H on D into pinned memory
        pin_out.push(out);
        // Intermediates drop here; RSTSR orders the frees against later uses.
    }

    assert_eq!(serial.len(), chunks);
    assert_eq!(pin_in.len(), chunks);
    assert_eq!(pin_out.len(), chunks);
    assert!(pin_in.iter().all(|t| t.raw().len() == n));
    assert!(pin_out.iter().all(|t| t.raw().len() == n));

    let mut equal = true;
    for (c, out) in pin_out.iter().enumerate() {
        out.synchronize();
        let got = out.raw().to_vec_f().unwrap();
        let same = got == serial[c];
        assert!(same, "chunk {c} differs from the serial result");
        equal &= same;
    }

    println!("chunks: {}", chunks);
    println!("chunk length: {}", n);
    println!("pipeline equals serial bitwise: {}", equal);
    // output:
    // chunks: 4
    // chunk length: 4096
    // pipeline equals serial bitwise: true
    // ANCHOR_END: stream_pipeline_01
}

#[test]
fn two_devices() {
    let count = gpu::device_count();
    if count < 2 {
        eprintln!("skipping: need 2 GPU devices, found {count}");
        return;
    }
    // ANCHOR: stream_two_devices_01
    let d0 = Dev::new(0);
    let d1 = Dev::new(1);
    let s0 = d0.new_stream();
    let s1 = d1.new_stream();
    let cpu = DeviceCpuSerial::default();

    let p0 = gpu::DeviceCudaPinned::new(0);
    let p1 = gpu::DeviceCudaPinned::new(1);

    let a0 = rt::arange((0.0f64, 4.0, 1.0, &d0));
    let a1 = rt::arange((10.0f64, 14.0, 1.0, &d1));
    let b0 = rt::add(&a0, &a0);
    let b1 = rt::add(&a1, &a1);
    let v0 = b0.to_device(&cpu).to_vec();
    let v1 = b1.to_device(&cpu).to_vec();

    // Ordinals are distinct identities: streams and devices do not match.
    let different_ordinal = d0.ordinal() != d1.ordinal();
    let different_device = !d0.same_device(&d1);
    let different_stream = !Arc::ptr_eq(d0.stream(), d1.stream());
    let stream_ordinals = s0.stream().ordinal() == 0 && s1.stream().ordinal() == 1;
    let pinned_different = !p0.same_device(&p1);

    assert!(different_ordinal);
    assert!(different_device);
    assert!(different_stream);
    assert!(stream_ordinals);
    assert!(pinned_different);
    assert_eq!(v0, vec![0.0, 2.0, 4.0, 6.0]);
    assert_eq!(v1, vec![20.0, 22.0, 24.0, 26.0]);

    println!("ordinals: {} and {}", d0.ordinal(), d1.ordinal());
    println!("different devices (same_device = false): {}", different_device);
    println!("different default streams: {}", different_stream);
    println!("fresh streams on ordinals 0 and 1: {}", stream_ordinals);
    println!("pinned devices on different ordinals: {}", pinned_different);
    println!("ordinal 0 result: {:?}", v0);
    println!("ordinal 1 result: {:?}", v1);
    // output:
    // ordinals: 0 and 1
    // different devices (same_device = false): true
    // different default streams: true
    // fresh streams on ordinals 0 and 1: true
    // pinned devices on different ordinals: true
    // ordinal 0 result: [0.0, 2.0, 4.0, 6.0]
    // ordinal 1 result: [20.0, 22.0, 24.0, 26.0]
    // ANCHOR_END: stream_two_devices_01
}
