//! Kernel-round tests: strided/offset assigns, cast assigns, sequence
//! creation, elementwise ops, stream mixing — all vs CPU reference
//! (copy-and-compare parity shape).

use crate::backend::prelude_dev::*;
use crate::backend::registry::is_available;
use half::{bf16, f16};
use num::complex::Complex;
use num::Zero;
use rstsr::prelude::*;
use std::sync::Arc;

#[allow(non_camel_case_types)]
type c64 = Complex<f64>;

/// D2H of a tensor's visible elements by layout gather (house helper).
///
/// **1-D only**: it goes through `to_raw_f`, which asserts `ndim == 1`. Use [`host_nd`] for
/// anything of higher rank and `to_scalar` for a 0-D result.
fn host_vec1<T, B, D, R>(t: &TensorAny<R, T, B, D>) -> Vec<T>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    T: Clone + Send + Sync + 'static,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignAPI<T, Ix1>,
{
    let raw = t.to_raw_f().rstsr_unwrap();
    DeviceToCpuAPI::<T>::to_cpu_vec::<DataOwned<<B as DeviceRawAPI<T>>::Raw>>(&Storage::new(
        DataOwned::from(raw),
        t.device().clone(),
    ))
    .rstsr_unwrap()
}

/// Layout-ordered host values of a tensor (N-d safe: the D2H goes
/// through the trusted CPU device, so strided views gather correctly).
///
/// Generic in the element type because a reduction is instantiated at every width it supports, and
/// testing only the `f64` instantiation would leave the `f32` template text unexercised. Inference
/// picks `T` from the argument, so the existing `f64` call sites read unchanged.
fn host_nd<'a, T, Tr, B, D>(t: &TensorAny<Tr, T, B, D>) -> Vec<T>
where
    T: Clone + Send + Sync + 'static,
    Tr: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let contig = t.to_contig(RowMajor);
    DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap()
}

macro_rules! require_device {
    () => {
        // `cudarc` *panics* when the driver library is absent (nothing to dlopen) instead of
        // reporting zero devices, so `is_available()` is not a probe on a machine without CUDA —
        // it aborts the test. Treat the panic as "no device" so this file skips on a laptop
        // instead of failing every GPU test, and still runs normally where a driver is present.
        let available = std::panic::catch_unwind(is_available).unwrap_or(false);
        if !available {
            eprintln!("skipping: no device visible");
            return;
        }
    };
}

/* #region assign */

#[test]
fn assign_strided_view_sources() {
    require_device!();
    let d = DeviceCuda::new(0);
    let a: Tensor<f64, _, _> = rt::arange((0., 12., 1., &d)).into_shape([3, 4]);

    // transpose (strided view) -> to_contig: the strided-source regression shape
    let at = a.swapaxes(0, 1);
    let at_contig = at.to_contig(RowMajor);
    let want = host_nd(&at);
    assert_eq!(host_nd(&at_contig), want);

    // row slice of the transpose (partially strided, offset != 0)
    let row_view = at.i(1);
    let row = row_view.to_contig(RowMajor);
    let want_row = host_vec1(&row_view);
    assert_eq!(host_vec1(&row), want_row);

    // assign through a strided source without intermediate to_contig
    let mut c: Tensor<f64, _, _> = rt::zeros(([4, 3], &d));
    c.assign(&at);
    assert_eq!(host_nd(&c), want);
}

#[test]
fn assign_cast_pairs() {
    require_device!();
    let d = DeviceCuda::new(0);
    let a: Tensor<f64, _, _> = rt::arange((0., 16., 1., &d));

    // f64 -> f32
    let mut c: Tensor<f32, _, _> = rt::zeros(([16], &d));
    c.assign(&a);
    let want: Vec<f32> = (0..16).map(|v| v as f32).collect();
    assert_eq!(host_vec1(&c), want);

    // f64 -> i32
    let mut c2: Tensor<i32, _, _> = rt::zeros(([16], &d));
    c2.assign(&a);
    let want2: Vec<i32> = (0..16).collect();
    assert_eq!(host_vec1(&c2), want2);

    // bool -> f32
    // (pin the host device: DeviceCpu resolves to DeviceFaer under
    // faer_as_default, whose conversion impls are feature-gated)
    let b_cpu: Tensor<bool, DeviceCpuSerial, _> =
        rt::asarray((vec![true, false, true, true], &DeviceCpuSerial::default()));
    let b = b_cpu.to_device(&d);
    let mut c3: Tensor<f32, _, _> = rt::zeros(([4], &d));
    c3.assign(&b);
    assert_eq!(host_vec1(&c3), vec![1.0f32, 0.0, 1.0, 1.0]);
}

#[test]
fn fill_strided_and_full() {
    require_device!();
    let d = DeviceCuda::new(0);
    let c: Tensor<f64, _, _> = rt::full(([2, 3], 2.5f64, &d));
    assert_eq!(host_nd(&c), vec![2.5f64; 6]);
    // strided fill through a mutable slice view (partially strided dst)
    let mut d2: Tensor<f64, _, _> = rt::zeros(([4, 3], &d));
    d2.i_mut(1..3).fill(7.0f64);
    let host = host_nd(&d2);
    assert_eq!(&host[3..9], &vec![7.0f64; 6][..]);
    assert_eq!(&host[0..3], &vec![0.0f64; 3][..]);
}

/* #endregion */

/* #region creation */

#[test]
fn arange_linspace_values() {
    require_device!();
    let d = DeviceCuda::new(0);
    let a: Tensor<f64, _, _> = rt::arange((0., 10., 2., &d));
    assert_eq!(host_vec1(&a), vec![0.0f64, 2.0, 4.0, 6.0, 8.0]);
    let l: Tensor<f64, _, _> = rt::linspace((0., 1., 5, &d));
    assert_eq!(host_vec1(&l), vec![0.0f64, 0.25, 0.5, 0.75, 1.0]);
}

/* #endregion */

/* #region elementwise ops */

#[test]
fn binary_arith_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let a = rt::arange((0., 32., 1., &d)).into_shape([4, 8]);
    let b = rt::arange((100., 132., 1., &d)).into_shape([4, 8]);
    let a_cpu = a.to_device(&dcpu);
    let b_cpu = b.to_device(&dcpu);

    let s = rt::add(&a, &b);
    assert_eq!(host_nd(&s), host_nd(&rt::add(&a_cpu, &b_cpu)));

    // strided inputs: row-slice views (partially strided, offset != 0)
    let a_sl = a.i(1..3);
    let b_sl = b.i(1..3);
    let st = rt::add(&a_sl, &b_sl);
    let want = rt::add(&a_cpu.i(1..3), &b_cpu.i(1..3));
    assert_eq!(host_nd(&st), host_nd(&want));

    // broadcast input: [4,1] column view + [1,8] row view
    let col = a.i((.., 0..1));
    let row_cpu = b_cpu.i((0..1, ..));
    let row = row_cpu.to_device(&d);
    let sb = rt::add(&col, &row);
    let want_b = rt::add(&a_cpu.i((.., 0..1)), &row_cpu);
    assert_eq!(host_nd(&sb), host_nd(&want_b));
}

#[test]
fn compare_ops_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let a = rt::arange((0., 8., 1., &d));
    let b = rt::arange((4., 12., 1., &d));
    let a_cpu = a.to_device(&dcpu);
    let b_cpu = b.to_device(&dcpu);
    let m = rt::lt(&a, &b);
    assert_eq!(host_vec1(&m), host_vec1(&rt::lt(&a_cpu, &b_cpu)));
    let e = rt::eq(&a, &b);
    assert_eq!(host_vec1(&e), host_vec1(&rt::eq(&a_cpu, &b_cpu)));
}

#[test]
fn unary_float_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let a = rt::linspace((0.1, 1.0, 16, &d));
    let a_cpu = a.to_device(&dcpu);
    let s = rt::sin(&a);
    let want: Vec<f64> = host_vec1(&rt::sin(&a_cpu));
    let got = host_vec1(&s);
    assert_eq!(got.len(), want.len());
    assert!(got.iter().zip(want.iter()).all(|(x, y)| (x - y).abs() < 1e-12));
    let e = rt::exp(&a);
    let want_e: Vec<f64> = host_vec1(&rt::exp(&a_cpu));
    let got_e = host_vec1(&e);
    assert_eq!(got_e.len(), want_e.len());
    assert!(got_e.iter().zip(want_e.iter()).all(|(x, y)| (x - y).abs() < 1e-12));
}

/// `pow` is generated by `impl_promoting_binary!`, not written as an `impl … for DeviceCuda`, which
/// is why an `impl`-grep once reported it missing (see `reduce_ops.rs`, "Why not the rest"). It has
/// been implemented all along and had no hardware test — this is that test, and nothing else.
///
/// The exponents are integer-valued on purpose: `(-3)^0.5` is NaN and a NaN comparison proves
/// nothing, whereas integer exponents keep every result exact integer arithmetic on both sides.
#[test]
fn pow_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let base_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(48, 95), &dcpu)).into_shape([6, 8]);
    let exp_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(48, 96).into_iter().map(|v| v.abs()).collect::<Vec<f64>>(), &dcpu)).into_shape([6, 8]);
    let (base, exp) = (base_cpu.to_device(&d), exp_cpu.to_device(&d));
    assert_close(&host_nd(&rt::pow(&base, &exp)), &host_nd(&rt::pow(&base_cpu, &exp_cpu)), "pow(a, b)");
    // scalar exponent, the other branch of the promoting macro
    assert_close(&host_nd(&rt::pow(&base, 3.0)), &host_nd(&rt::pow(&base_cpu, 3.0)), "pow(a, 3.0)");
}

/* #endregion */

/* #region streams + same_device */

#[test]
fn same_device_relaxed_streams() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let s2obj = Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2));
    let mut d2 = d1.clone();
    d2.set_stream(s2obj);
    // different streams, same ordinal: same device
    assert!(d1.same_device(&d2));
    // a cross-stream op succeeds and orders correctly
    let a = rt::arange((0., 16., 1., &d1));
    let b = rt::arange((0., 16., 1., &d2));
    let s = rt::add(&a, &b);
    let want: Vec<f64> = (0..16).map(|v| (v as f64) * 2.0).collect();
    assert_eq!(host_vec1(&s), want);
}

#[test]
fn mixed_stream_assign() {
    require_device!();
    // produce on stream A, assign on stream B (foreign-stream input)
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let s2obj = Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2));
    let mut d2 = d1.clone();
    d2.set_stream(s2obj);

    let a = rt::arange((0., 8., 1., &d1));
    let mut c: Tensor<f64, _, _> = rt::zeros(([8], &d2));
    c.assign(&a);
    let want: Vec<f64> = (0..8).map(|v| v as f64).collect();
    assert_eq!(host_vec1(&c), want);
}

/* #endregion */

/* #region DeviceFaer interop (feature = "faer") */

#[cfg(feature = "faer")]
#[test]
fn faer_to_cuda_and_back() {
    require_device!();
    let dcpu = DeviceFaer::default();
    let d = DeviceCuda::new(0);
    let a_cpu = rt::arange((0., 12., 1., &dcpu)).into_shape([3, 4]);
    let a = a_cpu.to_device(&d);
    let s = rt::add(&a, &a);
    let s_back = s.to_device(&dcpu);
    let want = host_nd(&rt::add(&a_cpu, &a_cpu));
    assert_eq!(host_nd(&s_back), want);

    // into_device (owned transfer)
    let owned = a_cpu.clone().into_device(&d);
    assert_eq!(host_nd(&owned), host_nd(&a_cpu));
}

/* #endregion */

#[test]
fn linspace_endpoint_false_and_complex() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // endpoint = false (and the n <= 1 boundary: output is just `start`)
    let a: Tensor<f64, _, _> = rt::linspace((0., 1., 5, false, &d));
    let a_cpu: Tensor<f64, _, _> = rt::linspace((0., 1., 5, false, &dcpu));
    assert_eq!(host_vec1(&a), host_vec1(&a_cpu));
    // exact-representable step so the literal is a readability check
    let b: Tensor<f64, _, _> = rt::linspace((0., 1., 4, false, &d));
    assert_eq!(host_vec1(&b), vec![0.0f64, 0.25, 0.5, 0.75]);
    let one: Tensor<f64, _, _> = rt::linspace((3., 9., 1, false, &d));
    assert_eq!(host_vec1(&one), vec![3.0f64]);

    // complex linspace: component-wise kernel (no struct<->scalar casts)
    let z0 = num::Complex::new(0.0f64, 1.0);
    let z1 = num::Complex::new(1.0f64, 2.0);
    let z = rt::linspace((z0, z1, 5, &d));
    let z_cpu: Tensor<num::Complex<f64>, _, _> = rt::linspace((z0, z1, 5, &dcpu));
    let got = host_vec1(&z);
    let want = host_vec1(&z_cpu);
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want.iter()) {
        assert!((g.re - w.re).abs() < 1e-15 && (g.im - w.im).abs() < 1e-15, "{g} vs {w}");
    }
}

#[test]
fn scalar_ops_and_inplace_unary() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let a = rt::arange((0., 16., 1., &d)).into_shape([4, 4]);
    let a_cpu = rt::arange((0., 16., 1., &dcpu)).into_shape([4, 4]);

    // tensor-scalar arithmetic (scalar is a kernel argument, no staging sync)
    assert_eq!(host_nd(&(&a + 1.5)), host_nd(&(&a_cpu + 1.5)));
    assert_eq!(host_nd(&(2.0 - &a)), host_nd(&(2.0 - &a_cpu)));
    assert_eq!(host_nd(&(&a * 3.0)), host_nd(&(&a_cpu * 3.0)));

    // tensor-scalar comparisons, both orientations (1-D for to_vec)
    let v = rt::arange((0., 16., 1., &d));
    let v_cpu = rt::arange((0., 16., 1., &dcpu));
    assert_eq!(host_vec1(&rt::lt(&v, 7.0)), host_vec1(&rt::lt(&v_cpu, 7.0)));
    assert_eq!(host_vec1(&rt::gt(7.0, &v)), host_vec1(&rt::gt(7.0, &v_cpu)));
    assert_eq!(host_vec1(&rt::eq(&v, 3.0)), host_vec1(&rt::eq(&v_cpu, 3.0)));

    // in-place unary on an owned tensor
    // `f64` spelled out: `host_nd` is generic over the element type, so the literal no longer pins
    // it.
    let b = rt::arange((0.1f64, 16.1, 1., &d)).into_shape([4, 4]);
    let b_cpu = rt::arange((0.1f64, 16.1, 1., &dcpu)).into_shape([4, 4]);
    let s = rt::sin(b);
    let got = host_nd(&s);
    let want = host_nd(&rt::sin(&b_cpu));
    assert_eq!(got.len(), want.len());
    assert!(got.iter().zip(want.iter()).all(|(x, y)| (x - y).abs() < 1e-12));
}

#[test]
fn elementwise_negative_stride() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let v = rt::arange((0., 32., 1., &d));
    let v_cpu = rt::arange((0., 32., 1., &dcpu));
    let r = SliceI::new(None::<isize>, None::<isize>, Some(-2isize));
    let a = v.i(r);
    let a_cpu = v_cpu.i(r);
    assert_eq!(a.layout().stride()[0], -2);
    assert_eq!(host_vec1(&rt::add(&a, &a)), host_vec1(&rt::add(&a_cpu, &a_cpu)));
    let s_cuda: Vec<f64> = host_vec1(&rt::sin(&a));
    let s_cpu: Vec<f64> = host_vec1(&rt::sin(&a_cpu));
    assert_eq!(s_cuda.len(), s_cpu.len());
    assert!(s_cuda.iter().zip(s_cpu.iter()).all(|(x, y)| (x - y).abs() < 1e-12));
}

#[test]
fn cross_stream_ordering_loop() {
    require_device!();
    // produce on stream A, consume on stream B, every iteration; event
    // ordering must make each read see the produced values
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let s2obj = Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2));
    let mut d2 = d1.clone();
    d2.set_stream(s2obj);
    for _ in 0..50 {
        let a = rt::arange((0., 4096., 1., &d1));
        let mut c: Tensor<f64, _, _> = rt::zeros(([4096], &d2));
        c.assign(&a);
        let r = rt::add(&c, &c);
        let v = host_vec1(&r);
        assert_eq!(v.len(), 4096);
        assert_eq!(v[0], 0.0);
        assert_eq!(v[1], 2.0);
        assert_eq!(v[4095], 8190.0);
    }
}

/* #region assign order/shape regressions */

#[test]
fn assign_reshape_of_strided_view() {
    require_device!();
    // rank/shape-changing assign: each side decomposes by its own shape, so
    // the result must match the CPU devices' positional zip
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let base = rt::arange((0., 12., 1., &d)).into_shape([3, 4]);
    let a = base.swapaxes(0, 1);
    let got = host_nd(&a.reshape([2, 6]).into_owned());

    let base_cpu = rt::arange((0., 12., 1., &dcpu)).into_shape([3, 4]);
    let a_cpu = base_cpu.swapaxes(0, 1);
    let want = host_nd(&a_cpu.reshape([2, 6]).into_owned());

    assert_eq!(got, want);
}

#[test]
fn assign_reshape_flatten_of_strided_view() {
    require_device!();
    // flattening a non-contiguous view: same-rank source/dest must not take
    // the linear-copy fast path
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let base = rt::arange((0., 12., 1., &d)).into_shape([3, 4]);
    let a = base.swapaxes(0, 1);
    let got = host_nd(&a.reshape([12]).into_owned());

    let base_cpu = rt::arange((0., 12., 1., &dcpu)).into_shape([3, 4]);
    let a_cpu = base_cpu.swapaxes(0, 1);
    let want = host_nd(&a_cpu.reshape([12]).into_owned());

    assert_eq!(got, want);
}

#[test]
fn assign_shape_change_on_col_major_device() {
    require_device!();
    // the same shape-changing assign under ColMajor must follow the
    // column-major positional zip
    let mut d = DeviceCuda::new(0);
    d.set_default_order(ColMajor);
    let mut dcpu = DeviceCpuSerial::default();
    dcpu.set_default_order(ColMajor);

    let base = rt::arange((0., 12., 1., &d)).into_shape([3, 4]);
    let a = base.swapaxes(0, 1);
    let got = host_nd(&a.reshape([2, 6]).into_owned());

    let base_cpu = rt::arange((0., 12., 1., &dcpu)).into_shape([3, 4]);
    let a_cpu = base_cpu.swapaxes(0, 1);
    let want = host_nd(&a_cpu.reshape([2, 6]).into_owned());

    assert_eq!(got, want);
}

#[test]
fn assign_same_size_cast_pairs() {
    require_device!();
    // equal-size dtype pairs must cast element-wise, not byte-copy
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let a: Tensor<i64, _, _> = rt::arange((0i64, 8i64, 1i64, &d));
    let mut c: Tensor<f64, _, _> = rt::zeros(([8], &d));
    c.assign(&a);
    assert_eq!(host_vec1(&c), (0..8).map(|i| i as f64).collect::<Vec<_>>());

    let b: Tensor<f32, _, _> = rt::arange((0f32, 8f32, 1f32, &d));
    let mut ci: Tensor<i32, _, _> = rt::zeros(([8], &d));
    ci.assign(&b);
    assert_eq!(host_vec1(&ci), (0..8).collect::<Vec<i32>>());

    // strided source (same shape) goes through the cast kernel
    let base = rt::arange((0i64, 12i64, 1i64, &d)).into_shape([3, 4]);
    let at = base.swapaxes(0, 1);
    let mut cs: Tensor<f64, _, _> = rt::zeros(([4, 3], &d));
    cs.assign(&at);

    let base_cpu = rt::arange((0i64, 12i64, 1i64, &dcpu)).into_shape([3, 4]);
    let at_cpu = base_cpu.swapaxes(0, 1);
    let mut cs_cpu: Tensor<f64, _, _> = rt::zeros(([4, 3], &dcpu));
    cs_cpu.assign(&at_cpu);
    let view_cpu = cs_cpu.view();
    assert_eq!(host_nd(&cs), host_nd(&view_cpu));
}

/* #endregion */

/* #region stream write-target ordering */

#[test]
fn inplace_after_stream_retag() {
    require_device!();
    // a re-tagged buffer lives on its allocation stream while ops run on the
    // device's execution stream; host reads must still see the op's result
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));

    for _ in 0..40 {
        let a = rt::arange((0., 4096., 1., &d1));
        let owned = a.into_device(&d2);
        let s = rt::sin(owned);
        let v = host_vec1(&s);
        assert_eq!(v.len(), 4096);
        for (i, x) in v.iter().enumerate() {
            assert!((*x - (i as f64).sin()).abs() < 1e-12);
        }
    }
}

#[test]
fn set_index_orders_against_execution_stream() {
    require_device!();
    // Allocate on d1's stream, then retag to d2. A raw D2D copy keeps d2 busy,
    // then a raw scalar H2D overwrites index 0 without a published write event.
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));

    let mut t = rt::arange((0., 4., 1., &d1)).into_device(&d2);
    const N: usize = 256 << 20;
    let src = CudaBuffer::<u8>::new_f(d2.stream(), N).unwrap();
    let mut scratch = CudaBuffer::<u8>::new_f(d2.stream(), N).unwrap();
    let stream = d2.stream().inner().cu_stream();
    let value = (-1.0f64).to_ne_bytes();
    unsafe {
        crate::backend::cudarc::driver::result::memcpy_dtod_async(
            scratch.device_ptr_mut() as u64,
            src.device_ptr() as u64,
            N,
            stream,
        )
        .unwrap();
        crate::backend::cudarc::driver::result::memcpy_htod_async(
            t.storage_mut().raw_mut().device_ptr_mut() as u64,
            &value,
            stream,
        )
        .unwrap();
    }
    t.storage_mut().set_index(0, 7.0);
    d2.synchronize();
    assert_eq!(host_vec1(&t), vec![7.0, 1.0, 2.0, 3.0]);
}

/* #endregion */

/* #region vecdot */

/// Deterministic, deliberately non-representable f64 data.
fn probe_data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) / ((1u64 << 53) as f64); // [0, 1)
            (u - 0.5) * 8.0 // [-4, 4)
        })
        .collect()
}

/// Small integers as f64: every product is exact, every sum below 2^53 is exact, so the result is
/// independent of summation order and may be compared with `assert_eq!`.
fn exact_data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 9) as f64 - 4.0 // integers in [-4, 4]
        })
        .collect()
}

/// `err <= atol + rtol * |want|`, reported with the offending index.
///
/// `atol` is not slack: for a length-1024 dot product of O(1) terms two legitimate summation orders
/// differ by ~1e-12 absolute when the result cancels, and a purely relative criterion would fail on
/// the near-zero outputs.
fn assert_close(got: &[f64], want: &[f64], ctx: &str) {
    const ATOL: f64 = 1e-9;
    const RTOL: f64 = 1e-12;
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    let mut worst = 0.0f64;
    let mut at = 0usize;
    for i in 0..got.len() {
        let err = (got[i] - want[i]).abs();
        let budget = ATOL + RTOL * want[i].abs();
        if err / budget > worst {
            worst = err / budget;
            at = i;
        }
    }
    assert!(
        worst <= 1.0,
        "{ctx}: |got - want| = {:e} at index {at} (got {:?}, want {:?}) exceeds {ATOL:e} + \
         {RTOL:e}*|want|. A scattered pattern of small errors means the addressing is right and only \
         the summation order differs; a large or structured one means the data is wrong.",
        (got[at] - want[at]).abs(),
        got[at],
        want[at],
    );
}

/// One shape per lane count the classifier can emit: `(rows, cols, contracted axis)`.
///
/// C-order, so contracting the last axis makes the contraction unit-stride and contracting the
/// first axis makes the output unit-stride. Row 5 is the interesting one for addressing: the
/// contraction is *strided* and lanes > 1, which the old `ContigS` kernel never had to handle.
///
/// Rows 2-6 put lanes on a unit-stride contraction (2/4/8/16/32 lanes); the tiny-output rows force
/// 64/128/256 lanes so the multi-warp shared-memory stage runs; the output-coalesced rows exercise
/// `lanes = 1` and a `blockIdx.y` split; the rest cover a strided contraction and a wide output.
const VECDOT_CASES: &[(usize, usize, isize)] = &[
    (20_000, 1_024, 0), // lanes 1   — output-coalesced, 128-way split
    (20_000, 2, 1),     // lanes 2
    (20_000, 3, 1),     // lanes 4
    (20_000, 8, 1),     // lanes 8
    (20_000, 16, 1),    // lanes 16
    (20_000, 32, 1),    // lanes 32  — one warp per output
    (4, 1_024, 1),      // lanes 64  — 4 outputs in one block
    (2, 1_024, 1),      // lanes 128 — 2 outputs
    (1, 1_024, 1),      // lanes 256 — whole block, multi-warp stage
    (100, 10_024, 0),   // lanes 1   — strided contraction, step 10024
    (3_000, 64, 1),     // lanes 32  — wide output
    (1_500, 128, 1),    // lanes 32  — wide output, longer contraction
];

/// One case, built on the CPU device, copied to the GPU, and compared back.
fn vecdot_case(rows: usize, cols: usize, axis: isize, exact: bool) {
    let d = DeviceCuda::new(0);
    // Pin the host device: `DeviceCpu` resolves to `DeviceFaer` under `faer_as_default`, whose
    // impls are feature-gated.
    let dcpu = DeviceCpuSerial::default();
    let gen = if exact { exact_data } else { probe_data };

    let seed = (rows as u64) * 1_000_003 + cols as u64;
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((gen(rows * cols, seed), &dcpu)).into_shape([rows, cols]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((gen(rows * cols, seed ^ 0x9e37_79b9), &dcpu)).into_shape([rows, cols]);

    let want: Vec<f64> = host_vec1(&rt::vecdot(&a_cpu, &b_cpu, axis));

    let a = a_cpu.to_device(&d);
    let b = b_cpu.to_device(&d);
    let got: Vec<f64> = host_vec1(&rt::vecdot(&a, &b, axis));

    let ctx = format!("vecdot ({rows} x {cols}, axis {axis}, exact={exact})");
    assert_eq!(got.len(), want.len(), "{ctx}: output length");
    if exact {
        assert_eq!(got, want, "{ctx}: integer-valued data must agree bitwise in any summation order");
    } else {
        assert_close(&got, &want, &ctx);
    }
}

/// Every lane count, on data where the summation order cannot matter.
///
/// Named for what it asserts, not for the fixture it uses: `exact_data` is the generator
/// below and a test of the same name would shadow it.
#[test]
fn vecdot_all_lane_counts_exact() {
    require_device!();
    for &(rows, cols, axis) in VECDOT_CASES {
        vecdot_case(rows, cols, axis, true);
    }
}

/// Every lane count, on data where only the tolerance applies.
#[test]
fn vecdot_all_lane_counts_vs_cpu() {
    require_device!();
    for &(rows, cols, axis) in VECDOT_CASES {
        vecdot_case(rows, cols, axis, false);
    }
}

/// Non-zero `layout.offset()` on the cooperative path.
///
/// The launcher folds the split layouts' offset into the base pointer and the kernel then walks
/// `ia = j * out_step + m * step`. A double-counted or dropped offset shows up here and nowhere
/// else, and it shows up as wrong numbers rather than as an error — hence exact data, so the
/// comparison is bitwise.
#[test]
fn vecdot_offset_view() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let (rows, cols) = (100usize, 10_024usize);

    let a_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(rows * cols, 5), &dcpu)).into_shape([rows, cols]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(rows * cols, 6), &dcpu)).into_shape([rows, cols]);

    let want: Vec<f64> = host_vec1(&rt::vecdot(a_cpu.i(3..), b_cpu.i(3..), 0));

    let a = a_cpu.to_device(&d);
    let b = b_cpu.to_device(&d);
    let got: Vec<f64> = host_vec1(&rt::vecdot(a.i(3..), b.i(3..), 0));

    assert_eq!(got, want, "offset view (97 x 10024, axis 0): exact data must agree bitwise");
}

/// Contracted layouts the first classifier refused now compute through the common-run + outer-map
/// plan: stepped on both axes, operands whose contracted blocks are enumerated in different orders,
/// and a gapped contracted block. Exact integer-valued data keeps the comparison with the CPU
/// bitwise despite the reordered folds.
#[test]
fn vecdot_general_layouts_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // Stepped on both axes: shape [256, 256] with strides [1024, 2], contracted axis 0.
    let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
    let a2: Tensor<f64, _, _> = rt::arange((0., 512. * 512., 1., &d)).into_shape([512, 512]);
    let b2: Tensor<f64, _, _> = rt::arange((1., (512. * 512.) + 1., 1., &d)).into_shape([512, 512]);
    let a2_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((0., 512. * 512., 1., &dcpu)).into_shape([512, 512]);
    let b2_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::arange((1., (512. * 512.) + 1., 1., &dcpu)).into_shape([512, 512]);
    assert_eq!(a2.i((r, r)).layout().stride(), &[1024, 2], "fixture: stepped on both axes");
    let got: Vec<f64> = host_vec1(&rt::vecdot(a2.i((r, r)), b2.i((r, r)), 0));
    let want: Vec<f64> = host_vec1(&rt::vecdot(a2_cpu.i((r, r)), b2_cpu.i((r, r)), 0));
    assert_eq!(got.len(), 256);
    assert_eq!(got, want, "stepped on both axes");

    // Different contracted enumeration orders: a is C-ordered over (i, j), b's (i, j) block is
    // F-ordered. The planner keeps a common inner run (j) and puts the mismatched outer axis (i)
    // into per-operand maps, so pairing stays positional.
    let (p, i, j) = (2usize, 2usize, 3usize);
    let ac_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(p * i * j, 17), &dcpu)).into_shape([p, i, j]);
    let bj_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(p * j * i, 18), &dcpu)).into_shape([p, j, i]);
    let bt_cpu = bj_cpu.swapaxes(1, 2); // [p, i, j] with its (i, j) block F-ordered
    assert_eq!(bt_cpu.layout().stride()[1], 1, "fixture: b's contracted block must be F-ordered");
    let ac = ac_cpu.to_device(&d);
    let bt = bt_cpu.to_device(&d);

    let axes = || (AxesIndex::Vec(vec![1isize, 2]), AxesIndex::Vec(vec![1isize, 2]));
    let got: Vec<f64> = host_vec1(&rt::vecdot(&ac, &bt, axes()));
    let want: Vec<f64> = host_vec1(&rt::vecdot(&ac_cpu, &bt_cpu, axes()));
    assert_eq!(got, want, "different contracted enumeration orders");
    // Two operands whose orders match (even F-ordered) still work.
    let same: Vec<f64> = host_vec1(&rt::vecdot(&bt, &bt, axes()));
    let same_cpu: Vec<f64> = host_vec1(&rt::vecdot(&bt_cpu, &bt_cpu, axes()));
    assert_eq!(same, same_cpu, "(bt, bt): two equally-ordered blocks must agree with the CPU");

    // Gapped contracted block: shape [4, 8, 8] over axes (1, 2) has strides (16, 1).
    let base_a_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(4 * 16 * 8, 31), &dcpu)).into_shape([4, 16, 8]);
    let base_b_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(4 * 16 * 8, 32), &dcpu)).into_shape([4, 16, 8]);
    let a_g_cpu = base_a_cpu.i((.., slice!(0, None, 2), ..));
    let b_g_cpu = base_b_cpu.i((.., slice!(0, None, 2), ..));
    assert_eq!(a_g_cpu.layout().stride(), &[128, 16, 1], "fixture: gapped contracted block");
    let a_g = a_g_cpu.to_device(&d);
    let b_g = b_g_cpu.to_device(&d);
    let got: Vec<f64> = host_vec1(&rt::vecdot(&a_g, &b_g, axes()));
    let want: Vec<f64> = host_vec1(&rt::vecdot(&a_g_cpu, &b_g_cpu, axes()));
    assert_eq!(got, want, "gapped contracted block");

    // Multi-axis broadcast output (tpi, spi -> tsi) was also refused before the output maps.
    let t = 2usize;
    let s_b = 3usize;
    let (pp, ii) = (4usize, 5usize);
    let a_b_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(t * pp * ii, 41), &dcpu)).into_shape([t, 1, pp, ii]);
    let b_b_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(s_b * pp * ii, 42), &dcpu)).into_shape([1, s_b, pp, ii]);
    let a_b_cpu = rt::broadcast_to(&a_b_cpu, vec![t, s_b, pp, ii]);
    let b_b_cpu = rt::broadcast_to(&b_b_cpu, vec![t, s_b, pp, ii]);
    let a_b = a_b_cpu.to_device(&d);
    let b_b = b_b_cpu.to_device(&d);
    let got = host_nd(&rt::vecdot(&a_b, &b_b, (2, 2)));
    let want = host_nd(&rt::vecdot(&a_b_cpu, &b_b_cpu, (2, 2)));
    assert_eq!(got.len(), t * s_b * ii);
    assert_eq!(got, want, "broadcast tpi,spi->tsi");
}

/// Contracting the last axis of a rank-3 tensor leaves a **two-axis** output part.
///
/// This was refused by the first classifier, which required the output side to be a single axis,
/// and that refusal was asserted in `vecdot_refuses_unplannable_shapes` until it quietly stopped
/// being true. It is now supported: `[4, 8]` with strides `[64, 8]` is one arithmetic progression
/// with step 8, so the kernel's `j * out_step` covers it.
/// `reduce_plan::tests::multi_axis_output_is_planned` pins the same shape on the host.
#[test]
fn vecdot_multi_axis_output_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // Exact data, so any summation order agrees and the comparison stays an assert_eq!.
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(4 * 8 * 8, 21), &dcpu)).into_shape([4, 8, 8]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(4 * 8 * 8, 22), &dcpu)).into_shape([4, 8, 8]);
    let a = a_cpu.to_device(&d);
    let b = b_cpu.to_device(&d);

    // Output is rank 2 here, so `host_nd` rather than `host_vec1`.
    let got = host_nd(&rt::vecdot(&a, &b, 2));
    let want = host_nd(&rt::vecdot(&a_cpu, &b_cpu, 2));
    assert_eq!(got.len(), 32, "(4, 8, 8) contracted on axis 2 leaves 4 * 8 outputs");
    assert_eq!(got, want, "rank-3 input with a two-axis output part");
}

#[test]
fn vecdot_complex_conjugate_exact() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    macro_rules! check {
        ($t:ty, $zero:expr) => {{
            let a_cpu: Tensor<Complex<$t>, DeviceCpuSerial, _> =
                rt::asarray((vec![Complex::new(1., 0.), Complex::new(0., 2.), Complex::new(3., 0.)], &dcpu));
            let b_cpu: Tensor<Complex<$t>, DeviceCpuSerial, _> =
                rt::asarray((vec![Complex::new(1., 0.), Complex::new(2., 0.), Complex::new(3., 0.)], &dcpu));
            let want = Complex::new(10., -4.);
            assert_eq!(host_nd(&rt::vecdot(&a_cpu, &b_cpu, None)), vec![want]);
            let got = host_nd(&rt::vecdot(&a_cpu.to_device(&d), &b_cpu.to_device(&d), None));
            assert_eq!(got, vec![want]);
            let empty_a: Tensor<Complex<$t>, _, _> = rt::zeros(([0], &d));
            let empty_b: Tensor<Complex<$t>, _, _> = rt::zeros(([0], &d));
            assert_eq!(host_nd(&rt::vecdot(&empty_a, &empty_b, None)), vec![$zero]);
        }};
    }
    check!(f32, Complex::zero());
    check!(f64, Complex::zero());
}

#[test]
fn vecdot_complex_multi_output_shared_stage() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    macro_rules! check {
        ($t:ty) => {{
            let mut av = Vec::new();
            let mut bv = Vec::new();
            for p in 0..512 {
                for i in 0..64 {
                    av.push(Complex::new((1 + p % 3) as $t, ((i % 5) as $t) - 2.));
                    bv.push(Complex::new((2 - i % 3) as $t, (1 + p % 2) as $t));
                }
            }
            let a_cpu: Tensor<Complex<$t>, DeviceCpuSerial, _> = rt::asarray((av, &dcpu)).into_shape([512, 64]);
            let b_cpu: Tensor<Complex<$t>, DeviceCpuSerial, _> = rt::asarray((bv, &dcpu)).into_shape([512, 64]);
            let want = host_vec1(&rt::vecdot(&a_cpu, &b_cpu, None));
            let got = host_vec1(&rt::vecdot(&a_cpu.to_device(&d), &b_cpu.to_device(&d), None));
            assert_eq!(got, want, "c{} multi-output shared-stage conjugate", core::mem::size_of::<$t>() * 4);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn vecdot_half_bf16_accumulate_in_output_type() {
    require_device!();
    let d = DeviceCuda::new(0);
    macro_rules! check {
        ($t:ty, $av:expr, $bv:expr, $want:expr) => {{
            // These trees differ from an f32 accumulation rounded once at the end, so they
            // enforce same-type half accumulation rather than accidental f32 promotion.
            let av: Vec<$t> = $av.into_iter().map(<$t>::from_f64).collect();
            let bv: Vec<$t> = $bv.into_iter().map(<$t>::from_f64).collect();
            let a: Tensor<$t, _, _> = rt::asarray((av, &d));
            let b: Tensor<$t, _, _> = rt::asarray((bv, &d));
            assert_eq!(host_nd(&rt::vecdot(&a, &b, None)), vec![<$t>::from_f64($want)]);
        }};
    }
    check!(f16, vec![-2047.9375, -0.25, 0.75, 2048.0625], vec![2., -0.5, 2., 2.], 2.);
    check!(bf16, vec![-32., -31.75, 0., 4.5], vec![2., -2., 1., 0.5], 2.);
}

#[test]
fn vecdot_empty_from_offset_strided_foreign_stream() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));
    let a: Tensor<f64, _, _> = rt::zeros(([2, 3, 0], &d1));
    let b: Tensor<f64, _, _> = rt::zeros(([2, 3, 0], &d1));
    let mut storage: Tensor<f64, _, _> = rt::asarray((vec![7.; 10], &d1)).into_shape([2, 5]);
    // Destination allocation belongs to stream 1; the fill executes on stream 2.
    storage.device_mut().set_stream(d2.stream().clone());
    let mut c = storage.i_mut((slice!(0isize, None::<isize>), slice!(1, 4)));
    rt::vecdot_from(&mut c, &a, &b, None);
    assert_eq!(host_nd(&c), vec![0.; 6]);
    drop(c);
    assert_eq!(host_nd(&storage), vec![7., 0., 0., 0., 7., 7., 0., 0., 0., 7.]);
}

#[test]
fn vecdot_nonempty_from_dense_foreign_stream() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));

    let dcpu = DeviceCpuSerial::default();
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((0.0f64, 12.0, 1.0, &dcpu)).into_shape([4, 3]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((12.0f64, 24.0, 1.0, &dcpu)).into_shape([4, 3]);
    let want = rt::vecdot(&a_cpu, &b_cpu, None).to_vec();

    // Operands live on the execution stream; the destination is allocated on stream 1.
    let a: Tensor<f64, _, _> = rt::arange((0.0f64, 12.0, 1.0, &d2)).into_shape([4, 3]);
    let b: Tensor<f64, _, _> = rt::arange((12.0f64, 24.0, 1.0, &d2)).into_shape([4, 3]);

    // Warm the kernel cache so the ordering probe launches immediately.
    let mut warm: Tensor<f64, _, _> = rt::zeros(([4], &d1));
    rt::vecdot_from(&mut warm, &a, &b, None);
    assert_eq!(host_vec1(&warm), want, "warm-up");

    let mut c: Tensor<f64, _, _> = rt::zeros(([4], &d1));
    let stale: Tensor<f64, _, _> = rt::full(([1], -1.0f64, &d1));
    let c_ptr = c.storage_mut().raw_mut().device_ptr_mut() as u64;
    let stale_ptr = stale.storage().raw().device_ptr() as u64;
    d1.synchronize();

    // Keep stream 1 blocked at a host callback, with a raw destination overwrite queued behind it.
    // Raw copies do not update the buffer's write-event bookkeeping, so only the kernel's
    // destination ordering can make the stream-2 launch wait for that overwrite.
    unsafe extern "C" fn hold_stream(arg: *mut std::ffi::c_void) {
        let flag = unsafe { &*(arg as *const std::sync::atomic::AtomicBool) };
        while !flag.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    struct ReleaseFlag<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for ReleaseFlag<'_> {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let flag = Box::new(std::sync::atomic::AtomicBool::new(false));
    unsafe {
        #[cfg(not(rstsr_hip))]
        crate::backend::cudarc::driver::result::stream::launch_host_function(
            d1.stream().inner().cu_stream(),
            hold_stream,
            &*flag as *const _ as *mut std::ffi::c_void,
        )
        .unwrap();
        #[cfg(rstsr_hip)]
        hiprc::hip::sys::hipLaunchHostFunc(
            d1.stream().inner().cu_stream(),
            Some(hold_stream),
            &*flag as *const _ as *mut std::ffi::c_void,
        )
        .result()
        .unwrap();
    }
    let release = ReleaseFlag(&flag);
    unsafe {
        crate::backend::cudarc::driver::result::memcpy_dtod_async(c_ptr, stale_ptr, 8, d1.stream().inner().cu_stream())
            .unwrap();
    }

    // Destination allocation belongs to stream 1; the kernel executes on stream 2.
    c.device_mut().set_stream(d2.stream().clone());
    rt::vecdot_from(&mut c, &a, &b, None);
    let probe = d1.ordinal_obj().context().new_event(None).unwrap();
    probe.record(d2.stream().inner()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    while !probe.try_is_complete().unwrap() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let ran_before_release = probe.try_is_complete().unwrap();

    drop(release);
    let got = host_vec1(&c);
    assert!(!ran_before_release, "vecdot ran before the destination allocation stream's pending write");
    assert_eq!(got, want, "non-empty dense vecdot_from on a foreign stream");
}

/* #endregion */

/* #region unary reductions */

/// The shapes the reduce kernels are exercised on, `(rows, cols, contracted axis)`.
///
/// Deliberately the same rows as `VECDOT_CASES`, adapted to the reduce lane rule: these are the
/// shapes that compile the 1/2/4/8/16/32/64/128/256-lane variants and the output-coalesced split.
/// Only `sum` walks all of them — the tree and addressing are shared across ops, so a per-op fold
/// is checked on small tensors instead of every shape.
const REDUCE_CASES: &[(usize, usize, isize)] = &[
    (20_000, 1_024, 0), // lanes 1   — output-coalesced, split
    (20_000, 2, 1),     // lanes 2
    (20_000, 3, 1),     // lanes 4
    (20_000, 8, 1),     // lanes 8
    (20_000, 16, 1),    // lanes 16
    (20_000, 32, 1),    // lanes 32  — one warp per output
    (4, 1_024, 1),      // lanes 64  — 4 outputs in one block
    (2, 1_024, 1),      // lanes 128 — 2 outputs
    (1, 1_024, 1),      // lanes 256 — whole block, multi-warp stage
    (100, 10_024, 0),   // lanes 1   — strided contraction, step 10024
    (3_000, 64, 1),     // lanes 32  — wide output
    (1_500, 128, 1),    // lanes 32  — wide output, longer contraction
];

/// One `(rows, cols)` pair of tensors on both devices, integer-valued so summation order cannot
/// matter, plus the probe-data twin for the ops where it can.
fn reduce_pair(
    rows: usize,
    cols: usize,
    seed: u64,
) -> (Tensor<f64, DeviceCuda, IxD>, Tensor<f64, DeviceCpuSerial, IxD>) {
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(rows * cols, seed), &dcpu)).into_shape([rows, cols]);
    let gpu = cpu.to_device(&d);
    (gpu, cpu)
}

/// `sum` over the contracted axis, one shape per lane count.
///
/// Every failure mode of the tree shows up here: a wrong `lane` mask sends another output's partial
/// sum into this one (values, not just a crash), a missing shared-memory stage truncates the result
/// for lanes > 32, and a wrong `step` reads the wrong element. Exact data makes the comparison an
/// `assert_eq!` rather than a tolerance, so a single flipped bit fails the test.
#[test]
fn reduce_sum_over_all_lane_counts() {
    require_device!();
    for &(rows, cols, axis) in REDUCE_CASES {
        let (gpu, cpu) = reduce_pair(rows, cols, rows as u64 * 1_000_003 + cols as u64);
        let got: Vec<f64> = host_vec1(&gpu.sum_axes(axis));
        let want: Vec<f64> = host_vec1(&cpu.sum_axes(axis));
        assert_eq!(got, want, "sum over axis {axis} of ({rows} x {cols})");
    }
}

/// The folds that are not a sum: `min`, `max` (order-blind) and `mean`, `l2_norm`
/// (order-dependent).
#[test]
fn reduce_families_vs_cpu() {
    require_device!();
    for &(rows, cols, axis) in &[(7usize, 5usize, 0isize), (7, 5, 1), (3, 64, 1), (1_000, 33, 0)] {
        let (gpu, cpu) = reduce_pair(rows, cols, rows as u64 * 31 + cols as u64);
        let ctx = format!("({rows} x {cols}, axis {axis})");

        // Integer-valued input: min/max/sum agree bitwise whatever the visiting order.
        assert_eq!(host_vec1(&gpu.min_axes(axis)), host_vec1(&cpu.min_axes(axis)), "min {ctx}");
        assert_eq!(host_vec1(&gpu.max_axes(axis)), host_vec1(&cpu.max_axes(axis)), "max {ctx}");
        assert_eq!(host_vec1(&gpu.sum_axes(axis)), host_vec1(&cpu.sum_axes(axis)), "sum {ctx}");

        // Division and the square root do not survive reordering bit-for-bit.
        assert_close(&host_vec1(&gpu.mean_axes(axis)), &host_vec1(&cpu.mean_axes(axis)), &format!("mean {ctx}"));
        assert_close(&host_vec1(&gpu.l2_norm_axes(axis)), &host_vec1(&cpu.l2_norm_axes(axis)), &format!("l2 {ctx}"));

        // The whole-array forms, which take the `to_cpu_vec` path in the device impl.
        assert_eq!(gpu.min(), cpu.min(), "min_all {ctx}");
        assert_eq!(gpu.max(), cpu.max(), "max_all {ctx}");
        assert_eq!(gpu.sum(), cpu.sum(), "sum_all {ctx}");
        assert!((gpu.mean() - cpu.mean()).abs() < 1e-12, "mean_all {ctx}");
        assert!((gpu.l2_norm() - cpu.l2_norm()).abs() < 1e-12, "l2_norm_all {ctx}");
    }
}

/// `prod` is its own case: a long contraction of values in [-4, 4] overflows and stops being exact.
///
/// Values are restricted to {-2, -1, 0, 1, 2} over eight elements, so every partial product is
/// representable and the comparison stays bitwise.
#[test]
fn reduce_prod_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let vals: Vec<f64> = (0..48).map(|k| [-2.0, -1.0, 0.0, 1.0, 2.0][(k * 7 + k / 5) % 5]).collect();

    let cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((vals, &dcpu)).into_shape([6, 8]);
    let gpu = cpu.to_device(&d);

    assert_eq!(host_vec1(&gpu.prod_axes(1)), host_vec1(&cpu.prod_axes(1)), "prod over axis 1");
    assert_eq!(host_vec1(&gpu.prod_axes(0)), host_vec1(&cpu.prod_axes(0)), "prod over axis 0");
    assert_eq!(gpu.prod(), cpu.prod(), "prod_all");
}

/// Three shapes `_axes` does not cover: several contracted axes, `keepdims`, and `axes = None`.
///
/// The last one is the interesting one structurally — it leaves the device through `sum_all` and
/// comes back through `outof_cpu_vec`, so a mistake in either transfer shows up only here.
#[test]
fn reduce_multi_axis_keepdims_and_whole() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(24, 11), &dcpu)).into_shape([2, 3, 4]);
    let gpu = cpu.to_device(&d);

    // (1, 2) contracted: those axes are one contiguous 12-element block per output
    let got: Vec<f64> = host_vec1(&gpu.sum_axes([1isize, 2]));
    let want: Vec<f64> = host_vec1(&cpu.sum_axes([1isize, 2]));
    assert_eq!(got, want, "sum over (1, 2)");
    assert_eq!(got.len(), 2, "shape [2, 3, 4] reduced over (1, 2) leaves 2 elements");

    // (0, 2) contracted is gapped: the two runs of 4 sit 8 elements apart, because the middle
    // axis belongs to the output. The plan walks the unit j-run and carries the gap in an outer
    // map, so this now computes (general coverage is in `reduce_general_layouts_vs_cpu`).
    let got: Vec<f64> = host_vec1(&gpu.sum_axes([0isize, 2]));
    let want: Vec<f64> = host_vec1(&cpu.sum_axes([0isize, 2]));
    assert_eq!(got, want, "sum over (0, 2)");
    assert_eq!(got.len(), 3, "shape [2, 3, 4] reduced over (0, 2) leaves 3 elements");

    // keepdims is a host-side layout rewrite: the values must be untouched, the shape must not be
    let k = gpu.sum_with_args((-1isize, true));
    let k_cpu = cpu.sum_with_args((-1isize, true));
    assert_eq!(k.shape(), &[2, 3, 1]);
    assert_eq!(k.shape(), k_cpu.shape());
    assert_eq!(host_nd(&k), host_nd(&k_cpu), "keepdims values (rank-3, so host_nd)");

    // axes = None: 0-D output, built by a D2H + H2D round trip in the tensor tier
    let w = gpu.sum_with_args(());
    let w_cpu = cpu.sum_with_args(());
    assert_eq!(w.shape(), &[] as &[usize], "axes = None gives a 0-D tensor");
    assert_eq!(w.to_scalar(), w_cpu.to_scalar(), "axes = None values");
}

/// General contracted layouts for value and arg reductions: gapped axes, gapped contracted
/// blocks, transposed/F-order, step-2, broadcast (stride 0), negative strides and a permuted 3-D
/// view. Integer-valued fixtures keep sum/min/max/arg* comparisons bitwise; mean/var use the
/// tolerance because their folds reorder.
#[test]
fn reduce_general_layouts_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    macro_rules! check {
        ($lbl:expr, $gpu:expr, $cpu:expr, $axes:expr) => {{
            let (gpu, cpu) = (&$gpu, &$cpu);
            let axes = $axes;
            assert_eq!(host_nd(&gpu.sum_axes(axes)), host_nd(&cpu.sum_axes(axes)), "{} sum {:?}", $lbl, axes);
            assert_eq!(host_nd(&gpu.max_axes(axes)), host_nd(&cpu.max_axes(axes)), "{} max {:?}", $lbl, axes);
            assert_eq!(host_nd(&gpu.min_axes(axes)), host_nd(&cpu.min_axes(axes)), "{} min {:?}", $lbl, axes);
            assert_eq!(host_nd(&gpu.argmax_axes(axes)), host_nd(&cpu.argmax_axes(axes)), "{} argmax {:?}", $lbl, axes);
            assert_eq!(host_nd(&gpu.argmin_axes(axes)), host_nd(&cpu.argmin_axes(axes)), "{} argmin {:?}", $lbl, axes);
            assert_close(
                &host_nd(&gpu.mean_axes(axes)),
                &host_nd(&cpu.mean_axes(axes)),
                &format!("{} mean {:?}", $lbl, axes),
            );
            assert_close(
                &host_nd(&gpu.var_axes(axes)),
                &host_nd(&cpu.var_axes(axes)),
                &format!("{} var {:?}", $lbl, axes),
            );
        }};
    }

    let pair = |shape: &[usize], seed: u64| {
        let n: usize = shape.iter().product();
        let cpu: Tensor<f64, DeviceCpuSerial, IxD> =
            rt::asarray((exact_data(n, seed), &dcpu)).into_shape(shape.to_vec());
        let gpu = cpu.to_device(&d);
        (gpu, cpu)
    };

    // C-contiguous [2, 3, 4], gapped reduced axes (0, 2), and a single middle axis.
    let (gpu, cpu) = pair(&[2, 3, 4], 51);
    check!("C [2,3,4]", gpu, cpu, 1isize);
    check!("C [2,3,4]", gpu, cpu, [0isize, 2]);
    check!("C [2,3,4]", gpu, cpu, [1isize, 2]);
    check!("C [2,3,4]", gpu, cpu, [0isize, 1, 2]);
    check!("C [2,3,4]", gpu, cpu, [2isize, 0]);

    // Gapped contracted block: [4, 8, 8] with strides [128, 16, 1].
    let (gpu, cpu) = pair(&[4, 16, 8], 52);
    let (g, c) = (gpu.i((.., slice!(0, None, 2), ..)), cpu.i((.., slice!(0, None, 2), ..)));
    assert_eq!(g.layout().stride(), &[128, 16, 1], "fixture: gapped block");
    check!("gapped [4,8,8]", g, c, 1isize);
    check!("gapped [4,8,8]", g, c, [1isize, 2]);
    check!("gapped [4,8,8]", g, c, [0isize, 2]);
    check!("gapped [4,8,8]", g, c, [0isize, 1, 2]);

    // Transposed [12, 8] with strides [1, 12]: F-order full reduction and both axes.
    let (gpu, cpu) = pair(&[8, 12], 53);
    let (g, c) = (gpu.swapaxes(0, 1), cpu.swapaxes(0, 1));
    assert_eq!(g.layout().stride(), &[1, 12], "fixture: transposed");
    check!("transposed [12,8]", g, c, 0isize);
    check!("transposed [12,8]", g, c, 1isize);
    check!("transposed [12,8]", g, c, [0isize, 1]);

    // Stepped on both axes: [4, 8] with strides [32, 2].
    let (gpu, cpu) = pair(&[8, 16], 54);
    let (g, c) =
        (gpu.i((slice!(None, None, 2), slice!(None, None, 2))), cpu.i((slice!(None, None, 2), slice!(None, None, 2))));
    assert_eq!(g.layout().stride(), &[32, 2], "fixture: step-2");
    check!("step2 [4,8]", g, c, 0isize);
    check!("step2 [4,8]", g, c, 1isize);
    check!("step2 [4,8]", g, c, [0isize, 1]);

    // Broadcast over both axes: strides [0, 1] from a [4, 1] base.
    let (gpu, cpu) = pair(&[4, 1], 55);
    let g = rt::broadcast_to(&gpu, vec![4usize, 3]);
    let c = rt::broadcast_to(&cpu, vec![4usize, 3]);
    check!("broadcast [4,3]", g, c, 0isize);
    check!("broadcast [4,3]", g, c, 1isize);
    check!("broadcast [4,3]", g, c, [0isize, 1]);

    // Negative strides on both axes (flipped [4, 6]).
    let (gpu, cpu) = pair(&[4, 6], 56);
    let (g, c) = (
        gpu.i((slice!(None, None, -1), slice!(None, None, -1))),
        cpu.i((slice!(None, None, -1), slice!(None, None, -1))),
    );
    assert_eq!(g.layout().stride(), &[-6, -1], "fixture: negative strides");
    check!("reversed [4,6]", g, c, 0isize);
    check!("reversed [4,6]", g, c, 1isize);
    check!("reversed [4,6]", g, c, [0isize, 1]);

    // Permuted 3-D: shape [4, 3, 2], strides [1, 4, 12].
    let (gpu, cpu) = pair(&[2, 3, 4], 57);
    let (g, c) = (gpu.swapaxes(0, 2), cpu.swapaxes(0, 2));
    assert_eq!(g.layout().stride(), &[1, 4, 12], "fixture: permuted 3-D");
    check!("permuted [4,3,2]", g, c, 1isize);
    check!("permuted [4,3,2]", g, c, [0isize, 2]);
    check!("permuted [4,3,2]", g, c, [0isize, 1, 2]);

    // Caller-order raveling for unsorted axes (the logical-order plan): minima at different cells,
    // so sorting the axes would pick a different answer.
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((vec![9.0f64, 5.0, 1.0, 1.0, 9.0, 9.0], &dcpu)).into_shape([2, 3]);
    let a = a_cpu.to_device(&d);
    for axes in [[0isize, 1], [1, 0]] {
        assert_eq!(
            host_nd(&rt::argmax_axes(&a, axes)),
            host_nd(&rt::argmax_axes(&a_cpu, axes)),
            "unsorted argmax {axes:?}"
        );
        assert_eq!(
            host_nd(&rt::argmin_axes(&a, axes)),
            host_nd(&rt::argmin_axes(&a_cpu, axes)),
            "unsorted argmin {axes:?}"
        );
    }
    assert_eq!(rt::argmax(&a), rt::argmax(&a_cpu), "raveled full argmax");
    assert_eq!(rt::argmin(&a), rt::argmin(&a_cpu), "raveled full argmin");
}

/// A view with a non-zero `layout.offset()`: the launcher folds the split layout's offset into the
/// base pointer, so a doubled or dropped offset shifts every result by a constant.
#[test]
fn reduce_offset_view() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(100 * 40, 5), &dcpu)).into_shape([100, 40]);
    let gpu = cpu.to_device(&d);

    for axis in [0isize, 1] {
        let got: Vec<f64> = host_vec1(&gpu.i(3..).sum_axes(axis));
        let want: Vec<f64> = host_vec1(&cpu.i(3..).sum_axes(axis));
        assert_eq!(got, want, "offset view (97 x 40), axis {axis}");
    }
}

/// The four traits whose output is not the operand type: `all`, `any`, `count_nonzero`, and `sum`
/// over `bool` (which is `TensorSumBoolAPI`, not `OpSumAPI`).
#[test]
fn reduce_bool_family() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let a: Tensor<f64, _, _> = rt::arange((0., 32., 1., &d)).into_shape([4, 8]);
    let b = rt::lt(&a, 20.0);
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((0., 32., 1., &dcpu)).into_shape([4, 8]);
    let b_cpu = rt::lt(&a_cpu, 20.0);

    // whole-array forms: bool in, bool out; bool in, usize out
    assert_eq!(b.all(), b_cpu.all(), "all");
    assert_eq!(b.any(), b_cpu.any(), "any");
    assert_eq!(host_nd(&b.any_axes(0)), host_nd(&b_cpu.any_axes(0)), "any over axis 0");
    assert_eq!(host_nd(&b.any_axes(1)), host_nd(&b_cpu.any_axes(1)), "any over axis 1");
    assert_eq!(b.sum(), b_cpu.sum(), "sum over bool (TensorSumBoolAPI)");

    // axes form: the `usize` output travels through `@TOUT@` and the store cast
    let got: Vec<usize> = host_vec1(&b.sum_axes(0));
    let want: Vec<usize> = host_vec1(&b_cpu.sum_axes(0));
    assert_eq!(got, want, "sum over bool, axis 0");
    assert_eq!(got.len(), 8);
    assert_eq!(got.iter().sum::<usize>(), b.sum() as usize, "the axis form must partition the total");

    // count_nonzero on a numeric tensor, where the fold's predicate is `x != 0`
    let z: Tensor<f64, _, _> = rt::full(([5usize], 0.0f64, &d));
    assert_eq!(z.count_nonzero(), 0);
    let m: Tensor<f64, _, _> = rt::asarray((vec![0.0f64, 1.0, 0.0, -2.0, 0.0], &d));
    assert_eq!(m.count_nonzero(), 2);
}

/// Float `min`/`max` are the only rows whose identity is an infinity, and the only rows where the
/// CPU and CUDA defaults disagree: `ExtReal::ext_min` propagates NaN, while CUDA's `fmin` returns
/// the non-NaN operand. Integer rows use exact extrema and direct comparisons. These cases exercise
/// the `RSTSR_MIN`/`RSTSR_MAX` preamble.
#[test]
fn reduce_min_max_nan_and_signed_zero() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let with_nan: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((vec![1.0f64, f64::NAN, -2.0, 3.0], &dcpu));
    let g = with_nan.to_device(&d);
    assert!(with_nan.min().is_nan(), "CPU reference: NaN propagates");
    assert!(g.min().is_nan(), "min must propagate NaN, like ExtReal::ext_min");
    assert!(g.max().is_nan(), "max must propagate NaN");

    // ±0. The device must be order-INDEPENDENT here; the CPU is not. The CPU folds with
    // `ExtReal::ext_min`, which resolves an exact tie to the second operand; a reduction still
    // visits elements in order, so the CPU sign depends on the visiting order. A commutative tree
    // cannot reproduce an order-dependent tie-break, and should not: `fmin`/`fmax` fix the sign
    // regardless of order. The two are numerically equal either way, so the assertion is on the
    // device sign being stable, plus plain `==` against the CPU.
    for vals in [vec![-0.0f64, 0.0], vec![0.0f64, -0.0]] {
        let c: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((vals, &dcpu));
        let g = c.to_device(&d);
        assert_eq!(g.min().to_bits(), (-0.0f64).to_bits(), "device min keeps -0, either order");
        assert_eq!(g.max().to_bits(), 0.0f64.to_bits(), "device max keeps +0, either order");
        assert_eq!(g.min(), c.min(), "min agrees numerically with the CPU");
        assert_eq!(g.max(), c.max(), "max agrees numerically with the CPU");
    }
}

/// `min`/`max` on the split path. The combine kernel is a second NVRTC module; it compiles only
/// when the `RSTSR_MIN`/`RSTSR_MAX` preamble reaches it, and no small fixture can show that it
/// did. 2^20 elements trips the split gate: the full reduction takes the warp combine, and both
/// axis forms the one-thread-per-output combine.
#[test]
fn min_max_split_path_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((probe_data(1 << 20, 21), &dcpu)).into_shape([1024, 1024]);
    let a = a_cpu.to_device(&d);

    assert_eq!(rt::max(&a), rt::max(&a_cpu), "max over every axis (warp combine)");
    assert_eq!(rt::min(&a), rt::min(&a_cpu), "min over every axis (warp combine)");
    assert_eq!(host_nd(&rt::max_axes(&a, 0)), host_nd(&rt::max_axes(&a_cpu, 0)), "max axis 0 (thread combine)");
    assert_eq!(host_nd(&rt::min_axes(&a, 1)), host_nd(&rt::min_axes(&a_cpu, 1)), "min axis 1 (thread combine)");
}

/// Empty input: the launcher returns without writing, so the caller must have filled the output
/// with the identity. `sum([]) == 0` reading uninitialised device memory that happens to look like
/// zero is exactly the bug this catches.
#[test]
fn reduce_empty_identities() {
    require_device!();
    let d = DeviceCuda::new(0);
    let e: Tensor<f64, _, _> = rt::zeros(([0usize, 3], &d));

    assert_eq!(e.sum(), 0.0, "sum of an empty tensor is the additive identity");
    assert_eq!(e.prod(), 1.0, "prod of an empty tensor is the multiplicative identity");
    assert_eq!(e.l2_norm(), 0.0);
    assert!(e.mean().is_nan(), "an empty mean is 0/0, as on the CPU");
    assert_eq!(e.count_nonzero(), 0);

    // min/max have no identity: the CPU raises, and so must we
    match rt::min_f(&e) {
        Ok(v) => panic!("min of an empty tensor should raise, got {v}"),
        Err(e) => assert!(format!("{e}").contains("zero-size"), "got: {e}"),
    }
    match rt::max_f(&e) {
        Ok(v) => panic!("max of an empty tensor should raise, got {v}"),
        Err(e) => assert!(format!("{e}").contains("zero-size"), "got: {e}"),
    }
}

/// The explicit-output-dtype path: `f32` operand accumulated in `f64`.
///
/// `0.1f32` is exact in `f64`, so summing 1000 of them in `f64` is exact while summing them in
/// `f32` is not — which is what makes this a test of `@TACC@` and not just of the kernel running.
#[test]
fn reduce_dtype_accumulator() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let a: Tensor<f32, _, _> = rt::full(([1_000usize], 0.1f32, &d));
    let a_cpu: Tensor<f32, DeviceCpuSerial, _> = rt::full(([1_000usize], 0.1f32, &dcpu));

    // `axes = ()` gives a 0-D result, and `host_vec1` needs a 1-D tensor (`to_raw_f` asserts it),
    // so read the single element with `to_scalar` instead.
    let got: f64 = rt::sum_with_dtype::<f32, f64, _, _>(&a, ()).to_scalar();
    let want: f64 = rt::sum_with_dtype::<f32, f64, _, _>(&a_cpu, ()).to_scalar();
    let in_f32: f32 = rt::sum_with_dtype::<f32, f32, _, _>(&a_cpu, ()).to_scalar();

    assert_eq!(got, want, "f32 operand accumulated in f64");

    // `prod`/`mean` share the kernel and the helpers and differ only by the fold row, but neither
    // had a direct test. Exact values, so the comparison is bitwise.
    let small: Tensor<f32, _, _> = rt::full(([4usize], 2.0f32, &d));
    let small_cpu: Tensor<f32, DeviceCpuSerial, _> = rt::full(([4usize], 2.0f32, &dcpu));
    assert_eq!(
        rt::prod_with_dtype::<f32, f64, _, _>(&small, ()).to_scalar(),
        rt::prod_with_dtype::<f32, f64, _, _>(&small_cpu, ()).to_scalar(),
        "prod_with_dtype: 2^4"
    );
    assert_eq!(
        rt::mean_with_dtype::<f32, f64, _, _>(&small, ()).to_scalar(),
        rt::mean_with_dtype::<f32, f64, _, _>(&small_cpu, ()).to_scalar(),
        "mean_with_dtype"
    );
    assert_ne!(got as f32, in_f32, "the test data must actually distinguish an f64 accumulator from an f32 one");
}

/// `var` and `std` are the two-slot folds: `(Σx, Σx²)` accumulated together, `Σx²/n − (Σx/n)²` at
/// the writer. Three things are tested separately because they fail for different reasons:
///
/// - the **arithmetic**, against the CPU's own one-pass formula;
/// - the **strided path**, where the contracted axis is a view's (the plan's step machinery);
/// - the **multi-warp stage**, a contraction long enough that one output spans several warps — the
///   only case that executes the shared-memory half of the tree, and the half a second accumulator
///   could plausibly break.
///
/// Tolerances are `assert_close`, not equality: the CPU sums sequentially and the kernel sums as a
/// tree, so a variance is the same quantity in two summation orders.
#[test]
fn var_std_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // Arithmetic: both axes, and the whole array. Integer-valued data with a mean near zero, so the
    // one-pass formula is not dominated by cancellation and the comparison is about the fold.
    let (m, k) = (6usize, 32usize);
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * k, 91), &dcpu)).into_shape([m, k]);
    let a = a_cpu.to_device(&d);
    assert_close(&host_nd(&rt::var_axes(&a, 1)), &host_nd(&rt::var_axes(&a_cpu, 1)), "var over the last axis");
    assert_close(&host_nd(&rt::var_axes(&a, 0)), &host_nd(&rt::var_axes(&a_cpu, 0)), "var over the first axis");
    // `var`/`var_all` reduce every axis and hand back the scalar itself, not a 0-D tensor.
    assert_close(&[rt::var(&a)], &[rt::var(&a_cpu)], "var over every axis");
    assert_close(&host_nd(&rt::std_axes(&a, 1)), &host_nd(&rt::std_axes(&a_cpu, 1)), "std over the last axis");

    // Strided: `a^T` has the `m` axis contiguous, so the contracted axis of `var(t, 0)` is a view.
    let t_cpu = a_cpu.swapaxes(0, 1);
    let t = t_cpu.to_device(&d);
    assert_eq!(t.layout().stride()[0], 1, "fixture: the m axis must be the contiguous one");
    assert_close(&host_nd(&rt::var_axes(&t, 0)), &host_nd(&rt::var_axes(&t_cpu, 0)), "var over a strided axis");
    assert_close(&host_nd(&rt::std_axes(&t, 0)), &host_nd(&rt::std_axes(&t_cpu, 0)), "std over a strided axis");

    // Multi-warp: the lane count is `max(free, need).next_power_of_two().min(cap)` with
    // `need = MIN_BLOCKS*BLOCK/n_out`, so it is *few outputs* rather than long contractions that
    // push lanes past a warp — here 4 outputs of 4096 give `lanes = 256`, which is what makes the
    // shared-memory half of the tree live. A single-warp fixture cannot reach that code.
    let (m2, k2) = (4usize, 4096usize);
    let big_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m2 * k2, 92), &dcpu)).into_shape([m2, k2]);
    let big = big_cpu.to_device(&d);
    assert_close(&host_nd(&rt::var_axes(&big, 1)), &host_nd(&rt::var_axes(&big_cpu, 1)), "var over 4096 elements");
    assert_close(&host_nd(&rt::std_axes(&big, 1)), &host_nd(&rt::std_axes(&big_cpu, 1)), "std over 4096 elements");

    // A single `f32` instantiation: the template's `nan`/`sqrt` text and the accumulator width are
    // per-dtype, and an untested second instantiation is exactly the kind of thing that compiles
    // and is wrong.
    let f_cpu: Tensor<f32, DeviceCpuSerial, _> =
        rt::asarray((exact_data(64, 93).into_iter().map(|v| v as f32).collect::<Vec<f32>>(), &dcpu)).into_shape([8, 8]);
    let f = f_cpu.to_device(&d);
    let got: Vec<f64> = host_nd(&rt::var_axes(&f, 1)).into_iter().map(|v| v as f64).collect();
    let want: Vec<f64> = host_nd(&rt::var_axes(&f_cpu, 1)).into_iter().map(|v| v as f64).collect();
    assert_close(&got, &want, "f32 var");
}

/* #endregion */

/* #region outer + cross */

/// `outer` reuses the planned binary launcher with the operands widened onto `(n, m)`; the only new
/// thing is the zero stride on the axis each operand does not own. Strided and offset views are the
/// cases that would break if the widening dropped the operand's own stride or offset.
#[test]
fn outer_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let a: Tensor<f64, _, _> = rt::arange((0., 5., 1., &d));
    let b: Tensor<f64, _, _> = rt::arange((10., 13., 1., &d));
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((0., 5., 1., &dcpu));
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((10., 13., 1., &dcpu));

    assert_eq!(host_nd(&rt::outer(&a, &b)), host_nd(&rt::outer(&a_cpu, &b_cpu)), "dense");

    // offset view: a[1..]
    assert_eq!(host_nd(&rt::outer(a.i(1..), &b)), host_nd(&rt::outer(a_cpu.i(1..), &b_cpu)), "offset operand");

    // negative-stride view: a[::-2]
    let rev = SliceI::new(None::<isize>, None::<isize>, Some(-2isize));
    assert_eq!(host_nd(&rt::outer(a.i(rev), &b)), host_nd(&rt::outer(a_cpu.i(rev), &b_cpu)), "negative-stride operand");

    // into an existing output: the tier transmutes it into the write-only slot
    // `outer_from` wants a fixed-rank `Ix2` output; `into_shape` yields `IxD`, so narrow it
    let mut c: Tensor<f64, DeviceCuda, Ix2> = rt::zeros(([15usize], &d)).into_shape([5, 3]).into_dim::<Ix2>();
    let mut c_cpu: Tensor<f64, DeviceCpuSerial, Ix2> =
        rt::zeros(([15usize], &dcpu)).into_shape([5, 3]).into_dim::<Ix2>();
    rt::outer_from(&mut c, &a, &b);
    rt::outer_from(&mut c_cpu, &a_cpu, &b_cpu);
    assert_eq!(host_nd(&c), host_nd(&c_cpu), "outer_from");
}

/// `cross` has its own kernel (six reads, three writes per slot). The four cases pin the parts
/// that a one-value-per-operand template could not have handled: the cyclic component order, a
/// broadcast operand (stride 0 on a batch axis; both operands still have extent 3 on the cross
/// axis), a non-last axis, and a negative `axis`.
#[test]
fn cross_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let a: Tensor<f64, _, _> = rt::arange((0., 12., 1., &d)).into_shape([4, 3]);
    let b: Tensor<f64, _, _> = rt::arange((1., 13., 1., &d)).into_shape([4, 3]);
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((0., 12., 1., &dcpu)).into_shape([4, 3]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((1., 13., 1., &dcpu)).into_shape([4, 3]);

    // last axis, named and negative
    assert_eq!(host_nd(&rt::cross(&a, &b, 1)), host_nd(&rt::cross(&a_cpu, &b_cpu, 1)), "axis 1");
    assert_eq!(host_nd(&rt::cross(&a, &b, -1)), host_nd(&rt::cross(&a_cpu, &b_cpu, -1)), "axis -1");

    // a × a == 0
    let z = host_nd(&rt::cross(&a, &a, 1));
    assert!(z.iter().all(|v| *v == 0.0), "a × a must vanish, got {z:?}");

    // broadcast: a single vector against a stack — stride 0 along the batch axis for `b`
    let v: Tensor<f64, _, _> = rt::arange((1., 4., 1., &d));
    let v_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((1., 4., 1., &dcpu));
    assert_eq!(host_nd(&rt::cross(&a, &v, 1)), host_nd(&rt::cross(&a_cpu, &v_cpu, 1)), "broadcast operand");

    // a middle axis of a rank-3 tensor, and a strided (non-contiguous) stack
    let a3: Tensor<f64, _, _> = rt::arange((0., 24., 1., &d)).into_shape([2, 3, 4]);
    let b3: Tensor<f64, _, _> = rt::arange((1., 25., 1., &d)).into_shape([2, 3, 4]);
    let a3_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((0., 24., 1., &dcpu)).into_shape([2, 3, 4]);
    let b3_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((1., 25., 1., &dcpu)).into_shape([2, 3, 4]);
    assert_eq!(host_nd(&rt::cross(&a3, &b3, 1)), host_nd(&rt::cross(&a3_cpu, &b3_cpu, 1)), "axis 1 of [2,3,4]");

    // every other row of the stack: the collapsed plan is then strided, not flat
    let step = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
    assert_eq!(
        host_nd(&rt::cross(a.i(step), b.i(step), 1)),
        host_nd(&rt::cross(a_cpu.i(step), b_cpu.i(step), 1)),
        "strided stack"
    );
}

/* #endregion */

/* #region matmul */

/// One operand on both devices.
type F64Pair = (Tensor<f64, DeviceCuda, IxD>, Tensor<f64, DeviceCpuSerial, IxD>);

/// Integer-valued `[m, k]` and `[k, n]` on both devices, so every product and every partial sum is
/// exact and the comparison stays an `assert_eq!`.
fn matmul_pair(m: usize, k: usize, n: usize, seed: u64) -> (F64Pair, F64Pair) {
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * k, seed), &dcpu)).into_shape([m, k]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(k * n, seed ^ 0x5bf0_3635), &dcpu)).into_shape([k, n]);
    ((a_cpu.to_device(&d), a_cpu), (b_cpu.to_device(&d), b_cpu))
}

/// Plain `[m, k] @ [k, n]`, including shapes that are not multiples of the 64x64 tile in any axis —
/// those are what exercise the three clipping guards (A slab, B slab, epilogue).
#[test]
fn matmul_gemm22_vs_cpu() {
    require_device!();
    for &(m, k, n) in &[(32usize, 32usize, 32usize), (64, 64, 64), (17, 33, 5), (1, 8, 9), (130, 70, 129)] {
        let ((a, a_cpu), (b, b_cpu)) = matmul_pair(m, k, n, m as u64 * 7 + n as u64);
        let got = host_nd(&rt::matmul(&a, &b));
        let want = host_nd(&rt::matmul(&a_cpu, &b_cpu));
        assert_eq!(got.len(), m * n, "({m} x {k}) @ ({k} x {n}) has {m}x{n} outputs");
        assert_eq!(got, want, "({m} x {k}) @ ({k} x {n})");
    }
}

/// The two non-default operand orientations, which select a different thread map each.
///
/// `a[m, k]` built from a `[k, m]` array has its `m` axis contiguous → the lanes follow `m`.
/// `b[k, n]` built from `[n, k]` has its `k` axis contiguous → the lanes follow `k`. Both are plain
/// views, so a transposed matmul costs no copy; that is the whole reason the lane map is a
/// compile-time choice instead of a fixed axis.
#[test]
fn matmul_transposed_operands() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (40usize, 24usize, 20usize);

    // a^T-style left operand: [m, k] whose m axis is contiguous. `swapaxes` yields a view, which is
    // the point — a transposed matmul must not require a copy on either side.
    let a_base = rt::asarray((exact_data(k * m, 3), &dcpu)).into_shape([k, m]);
    let at_cpu = a_base.swapaxes(0, 1);
    // b^T-style right operand: [k, n] whose k axis is contiguous
    let b_base = rt::asarray((exact_data(n * k, 4), &dcpu)).into_shape([n, k]);
    let bt_cpu = b_base.swapaxes(0, 1);
    let b0_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(k * n, 5), &dcpu)).into_shape([k, n]);
    let a0_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * k, 6), &dcpu)).into_shape([m, k]);

    let at = at_cpu.to_device(&d);
    let bt = bt_cpu.to_device(&d);
    let a0 = a0_cpu.to_device(&d);
    let b0 = b0_cpu.to_device(&d);

    assert_eq!(at.layout().stride()[0], 1, "fixture: the m axis must be the contiguous one");
    assert_eq!(bt.layout().stride()[0], 1, "fixture: the k axis must be the contiguous one");

    for (label, got, want) in [
        ("a(m-contig) @ b", &rt::matmul(&at, &b0), &rt::matmul(&at_cpu, &b0_cpu)),
        ("a @ b(k-contig)", &rt::matmul(&a0, &bt), &rt::matmul(&a0_cpu, &bt_cpu)),
        ("a(m-contig) @ b(k-contig)", &rt::matmul(&at, &bt), &rt::matmul(&at_cpu, &bt_cpu)),
    ] {
        assert_eq!(host_nd(got), host_nd(want), "{label}");
    }
}

/// Batched matmul: one `grid.z` slice per output matrix.
#[test]
fn matmul_batched_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let (p, m, k, n) = (5usize, 12usize, 16usize, 8usize);

    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(p * m * k, 11), &dcpu)).into_shape([p, m, k]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(p * k * n, 12), &dcpu)).into_shape([p, k, n]);
    let a = a_cpu.to_device(&d);
    let b = b_cpu.to_device(&d);

    let got = host_nd(&rt::matmul(&a, &b));
    assert_eq!(got.len(), p * m * n);
    assert_eq!(got, host_nd(&rt::matmul(&a_cpu, &b_cpu)), "batched [p,m,k] @ [p,k,n]");

    // broadcast batch: the left operand has no batch axis, so its batch stride is 0
    let a2_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * k, 13), &dcpu)).into_shape([m, k]);
    let a2 = a2_cpu.to_device(&d);
    assert_eq!(
        host_nd(&rt::matmul(&a2, &b)),
        host_nd(&rt::matmul(&a2_cpu, &b_cpu)),
        "broadcast batch: [m,k] @ [p,k,n]"
    );
}

/// `matmul_from`: the `beta` path, which reads `c`. The opposite of `matmul_uninit`, whose buffer
/// is `MaybeUninit` and must never be read — hence the two entry points.
#[test]
fn matmul_from_alpha_beta() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (20usize, 12usize, 16usize);
    let ((a, a_cpu), (b, b_cpu)) = matmul_pair(m, k, n, 21);

    let mut c: Tensor<f64, _, _> = rt::full(([m * n], 1.0f64, &d)).into_shape([m, n]);
    let mut c_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::full(([m * n], 1.0f64, &dcpu)).into_shape([m, n]);

    rt::matmul_from(&mut c, &a, &b, 2.0f64, 3.0f64);
    rt::matmul_from(&mut c_cpu, &a_cpu, &b_cpu, 2.0f64, 3.0f64);
    assert_eq!(host_nd(&c), host_nd(&c_cpu), "c = 2*(a@b) + 3*c");

    // beta = 0 must not read c: same answer from a NaN-filled buffer
    let mut z: Tensor<f64, _, _> = rt::full(([m * n], f64::NAN, &d)).into_shape([m, n]);
    let mut z_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::full(([m * n], f64::NAN, &dcpu)).into_shape([m, n]);
    rt::matmul_from(&mut z, &a, &b, 1.0f64, 0.0f64);
    rt::matmul_from(&mut z_cpu, &a_cpu, &b_cpu, 1.0f64, 0.0f64);
    assert_eq!(host_nd(&z), host_nd(&z_cpu), "beta = 0 must ignore c's contents");
    assert!(host_nd(&z).iter().all(|v| v.is_finite()), "NaN leaked in through beta = 0");
}

/// Rules 3 and 4 (GEMV / GEVM). Both go through the same kernel with a length-1 tile axis, because
/// the layout module presents every rule as a 2-D matmul on its `_matmul` parts.
#[test]
fn matmul_gemv_gevm_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (24usize, 16usize, 18usize);

    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * k, 31), &dcpu)).into_shape([m, k]);
    let v_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(k, 32), &dcpu));
    let w_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(k, 33), &dcpu));
    let c_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(k * n, 34), &dcpu)).into_shape([k, n]);

    let a = a_cpu.to_device(&d);
    let v = v_cpu.to_device(&d);
    let w = w_cpu.to_device(&d);
    let c = c_cpu.to_device(&d);

    // rule 4: [m, k] @ [k] -> [m]
    assert_eq!(host_vec1(&rt::matmul(&a, &v)), host_vec1(&rt::matmul(&a_cpu, &v_cpu)), "gemv: [m,k] @ [k]");
    // rule 3: [k] @ [k, n] -> [n]
    assert_eq!(host_vec1(&rt::matmul(&w, &c)), host_vec1(&rt::matmul(&w_cpu, &c_cpu)), "gevm: [k] @ [k,n]");
}

/// `ColMajor`: the device reverses every layout and swaps the operands, per the identity in
/// `rstsr_common::layout::matmul`. If that reversal is wrong the numbers come out transposed, which
/// only a rectangular case can show.
#[test]
fn matmul_col_major_vs_cpu() {
    require_device!();
    let mut d = DeviceCuda::new(0);
    d.set_default_order(ColMajor);
    let mut dcpu = DeviceCpuSerial::default();
    dcpu.set_default_order(ColMajor);
    let (m, k, n) = (20usize, 12usize, 32usize);

    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * k, 41), &dcpu)).into_shape([m, k]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(k * n, 42), &dcpu)).into_shape([k, n]);
    let a = a_cpu.to_device(&d);
    let b = b_cpu.to_device(&d);

    let got = host_nd(&rt::matmul(&a, &b));
    let want = host_nd(&rt::matmul(&a_cpu, &b_cpu));
    assert_eq!(got.len(), m * n, "a transposed answer would have {k} elements");
    assert_eq!(got, want, "col-major ({m} x {k}) @ ({k} x {n})");
}

/// Several threads using one device at once, which is one stream and therefore one cuBLAS handle.
///
/// `cublasHandle_t` is not thread-safe, but `cudarc` declares `unsafe impl Sync for CudaBlas`, and
/// the registry's one-stream-per-ordinal cache hands every `DeviceCuda::new(0)` the same handle.
/// The lock inside `CublasHandle` is what makes this legal, and this is the test that exercises it:
/// the library is expected to support several threads on one device, not merely to survive `cargo
/// test`'s default parallelism.
///
/// Each thread uses its **own** data on purpose. An earlier version gave every thread the same
/// matrices, which made the test blind to exactly what it should catch: if two threads' buffers or
/// results were confused for one another, both would still compute the expected answer.
#[test]
fn matmul_from_several_threads_on_one_device() {
    require_device!();
    const THREADS: u64 = 4;
    const ROUNDS: usize = 8;
    let (m, k, n) = (24usize, 16usize, 20usize);
    let dcpu = DeviceCpuSerial::default();

    // (a, b, reference) per thread, all distinct.
    let cases: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..THREADS)
        .map(|t| {
            let a_data = exact_data(m * k, 61 + 2 * t);
            let b_data = exact_data(k * n, 62 + 2 * t);
            let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((a_data.clone(), &dcpu)).into_shape([m, k]);
            let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((b_data.clone(), &dcpu)).into_shape([k, n]);
            let want = host_nd(&rt::matmul(&a_cpu, &b_cpu));
            (a_data, b_data, want)
        })
        .collect();

    std::thread::scope(|scope| {
        for (t, (a_data, b_data, want)) in cases.iter().enumerate() {
            scope.spawn(move || {
                let d = DeviceCuda::new(0);
                let a = rt::asarray((a_data.clone(), &d)).into_shape([m, k]);
                let b = rt::asarray((b_data.clone(), &d)).into_shape([k, n]);
                for round in 0..ROUNDS {
                    assert_eq!(
                        host_nd(&rt::matmul(&a, &b)),
                        *want,
                        "thread {t}, round {round}: a concurrent call on the shared stream returned \
                         another thread's product"
                    );
                }
            });
        }
    });
}

/* #endregion */

/* #region tensordot */

/// Planner-accepted contractions against the CPU oracle.
///
/// What is being tested is the *scheduling*: the axis reorder to `[free…, ctr…]` /
/// `[ctr…, free…]`, and the merge of each side's contracted block into one `K` factor.
/// Every case runs on the tensor-contraction engine (cuTENSOR/hipTensor), so the cell
/// skips behind the HIP-only baseline-probe gate and fails hard on CUDA without
/// `libcutensor`.
#[test]
#[cfg(cutensor_bindings)]
fn tensordot_planner_cases_vs_cpu() {
    require_device!();
    // HIP: the baseline probe is the real hipTensor availability gate. CUDA keeps its
    // former fail-hard missing-cuTENSOR contract.
    if !crate::backend::cutensor_wrap::handle::is_available() {
        #[cfg(rstsr_hip)]
        {
            eprintln!("skipping: the hipTensor baseline probe fails on this device");
            return;
        }
    }
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // (5,4) @ (4,6), contracting a's trailing with b's leading axis.
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(5 * 4, 71), &dcpu)).into_shape([5, 4]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(4 * 6, 72), &dcpu)).into_shape([4, 6]);
    let (a, b) = (a_cpu.to_device(&d), b_cpu.to_device(&d));
    assert_eq!(
        host_nd(&rt::tensordot(&a, &b, 1)),
        host_nd(&rt::tensordot(&a_cpu, &b_cpu, 1)),
        "2-D: contract a[i, k] with b[k, j]"
    );

    // A left operand whose `m` axis is contiguous. The canonical block is already `[m, k]` with
    // strides `[1, m]`, i.e. a 2-D layout cuBLAS takes as `OP_T` with `lda = m` — the case that
    // would silently transpose if the planner or the geometry got the roles wrong.
    let base_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(4 * 5, 73), &dcpu)).into_shape([4, 5]);
    let at_cpu = base_cpu.swapaxes(0, 1);
    let at = at_cpu.to_device(&d);
    assert_eq!(at.layout().stride()[0], 1, "fixture: the m axis must be the contiguous one");
    assert_eq!(
        host_nd(&rt::tensordot(&at, &b, 1)),
        host_nd(&rt::tensordot(&at_cpu, &b_cpu, 1)),
        "2-D with an m-contiguous left operand (OP_T)"
    );

    // (2,3,4) @ (3,4,5) contracting a's trailing *block* with b's leading block: the K factor is a
    // merge of two axes on each side, still a view.
    let a3_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(2 * 3 * 4, 74), &dcpu)).into_shape([2, 3, 4]);
    let b3_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(3 * 4 * 5, 75), &dcpu)).into_shape([3, 4, 5]);
    let (a3, b3) = (a3_cpu.to_device(&d), b3_cpu.to_device(&d));
    assert_eq!(
        host_nd(&rt::tensordot(&a3, &b3, ([1, 2], [0, 1]))),
        host_nd(&rt::tensordot(&a3_cpu, &b3_cpu, ([1, 2], [0, 1]))),
        "3-D: contract a's trailing block"
    );

    // The *leading*-axis orientation: contract a's axis 0 of (3,4,5) with (3,2). The free block of
    // `a` is (4,5) with the contracted axis trailing in memory, so the 2-D block comes back as
    // [20, 3] with strides [1, 20] — unit stride on `M`, i.e. an `OP_T` handover. This was the case
    // I expected tier 0 to refuse; the audit in `probe/geomprobe` showed it does not, so it is
    // pinned here rather than left to the doc comment.
    let l_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(3 * 4 * 5, 82), &dcpu)).into_shape([3, 4, 5]);
    let m_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(3 * 2, 83), &dcpu)).into_shape([3, 2]);
    let (l, m) = (l_cpu.to_device(&d), m_cpu.to_device(&d));
    assert_eq!(
        host_nd(&rt::tensordot(&l, &m, ([0], [0]))),
        host_nd(&rt::tensordot(&l_cpu, &m_cpu, ([0], [0]))),
        "3-D: contract a's leading axis (the OP_T handover)"
    );

    // The DF-MP2 shape: one contracted axis, two free axes on the left, one on the right. This is
    // `(i, a, P) x (P, b) -> (i, a, b)`, the pair-energy tile, and it must not need a pack.
    let c_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(3 * 4 * 5, 76), &dcpu)).into_shape([3, 4, 5]);
    let v_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(5 * 2, 77), &dcpu)).into_shape([5, 2]);
    let (c, v) = (c_cpu.to_device(&d), v_cpu.to_device(&d));
    assert_eq!(
        host_nd(&rt::tensordot(&c, &v, ([2], [0]))),
        host_nd(&rt::tensordot(&c_cpu, &v_cpu, ([2], [0]))),
        "DF-MP2 tile: (i, a, P) x (P, b)"
    );
}

/// `ColMajor`: the planner is given col-major canonical blocks, and the geometry reverses and swaps
/// them. A transposed answer is the failure mode, so the fixture is rectangular in every axis.
/// Runs on the tensor-contraction engine; gated as in [`tensordot_planner_cases_vs_cpu`].
#[test]
#[cfg(cutensor_bindings)]
fn tensordot_col_major_vs_cpu() {
    require_device!();
    if !crate::backend::cutensor_wrap::handle::is_available() {
        #[cfg(rstsr_hip)]
        {
            eprintln!("skipping: the hipTensor baseline probe fails on this device");
            return;
        }
    }
    let mut d = DeviceCuda::new(0);
    d.set_default_order(ColMajor);
    let mut dcpu = DeviceCpuSerial::default();
    dcpu.set_default_order(ColMajor);

    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(4 * 5 * 3, 78), &dcpu)).into_shape([4, 5, 3]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(3 * 6, 79), &dcpu)).into_shape([3, 6]);
    let (a, b) = (a_cpu.to_device(&d), b_cpu.to_device(&d));

    let out = crate::rt_backend::tensordot(&a, &b, ([2], [0]));
    assert!(out.layout().f_contig(), "fresh output must follow the device's ColMajor default");
    assert!(!out.layout().c_contig(), "shape [4, 5, 6] is not C-contiguous");
    let got = host_nd(&out);
    assert_eq!(got.len(), 4 * 5 * 6, "a transposed answer would have the wrong extent");
    assert_eq!(got, host_nd(&rt::tensordot(&a_cpu, &b_cpu, ([2], [0]))), "col-major tensordot");
}

/// A `K` that is not one stride: contracting `a`'s axes `[0, 2]` of `(2, 3, 4)`
/// leaves the contracted axes with a hole between them in memory. The
/// tensor-contraction engine computes it against the CPU oracle; gated as in
/// [`tensordot_planner_cases_vs_cpu`].
#[test]
#[cfg(cutensor_bindings)]
fn tensordot_computes_a_contraction_with_a_holed_k() {
    require_device!();
    if !crate::backend::cutensor_wrap::handle::is_available() {
        #[cfg(rstsr_hip)]
        {
            eprintln!("skipping: the hipTensor baseline probe fails on this device");
            return;
        }
    }
    let d = DeviceCuda::new(0);
    let a_cpu: Tensor<f64, _, _> =
        rt::asarray((exact_data(2 * 3 * 4, 80), &DeviceCpuSerial::default())).into_shape([2, 3, 4]);
    let b_cpu: Tensor<f64, _, _> =
        rt::asarray((exact_data(2 * 4 * 5, 81), &DeviceCpuSerial::default())).into_shape([2, 4, 5]);
    let a = a_cpu.to_device(&d);
    let b = b_cpu.to_device(&d);

    let got = host_nd(&rt::tensordot(&a, &b, ([0, 2], [0, 1])));
    assert_eq!(got, host_nd(&rt::tensordot(&a_cpu, &b_cpu, ([0, 2], [0, 1]))), "K with a hole matches CPU");
}

/* #endregion */

/* #region arg reductions + scan + var_with_dtype */

/// `var_with_dtype` and `std_with_dtype` on CUDA.
///
/// The `correction` is handed to the device, which computes the factor from the reduced size and
/// folds it in; the public wrappers carry no element bound and no host-closure bound.
///
/// The first assertion is the `None` path (no factor at all); the second pins `M / (M -
/// correction)` against the CPU.
#[test]
fn var_std_with_dtype_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let mut data = exact_data(6 * 8, 121);
    for (i, v) in data.iter_mut().enumerate() {
        *v += (i % 7) as f64 * 0.25; // keep the variance away from zero
    }
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((data, &dcpu)).into_shape([6, 8]);
    let a = a_cpu.to_device(&d);

    // (1) no correction: must not need the correction machinery at all
    // The turbofish pins `TOut`: a `Tensor<f64, _, Ix1>` annotation would not, because the second
    // parameter is the backend and `_` there leaves the whole type ambiguous.
    let got_none = rt::var_with_dtype::<f64, f64, _, _>(&a, 1);
    let want_none = rt::var_with_dtype::<f64, f64, _, _>(&a_cpu, 1);
    assert_close(&host_nd(&got_none), &host_nd(&want_none), "var_with_dtype, correction None");

    // (2) with a correction: `M / (M - 1)`, applied by the device
    let args = |ap: AxesIndex<isize>| VarArgs { axes: ap, keepdims: false, correction: Some(1.0) };
    let got = rt::var_with_dtype::<f64, f64, _, _>(&a, args(AxesIndex::Val(1)));
    let want = rt::var_with_dtype::<f64, f64, _, _>(&a_cpu, args(AxesIndex::Val(1)));
    assert_close(&host_nd(&got), &host_nd(&want), "var_with_dtype, correction Some(1.0)");

    let got_std = rt::std_with_dtype::<f64, f64, _, _>(&a, args(AxesIndex::Val(1)));
    let want_std = rt::std_with_dtype::<f64, f64, _, _>(&a_cpu, args(AxesIndex::Val(1)));
    assert_close(&host_nd(&got_std), &host_nd(&want_std), "std_with_dtype, correction Some(1.0)");

    // (3) an explicit narrower accumulator, which is the reason the API exists at all.
    let got_f32 = rt::var_with_dtype::<f64, f32, _, _>(&a, 1);
    let want_f32 = rt::var_with_dtype::<f64, f32, _, _>(&a_cpu, 1);
    let got64: Vec<f64> = host_nd(&got_f32).into_iter().map(|v| v as f64).collect();
    let want64: Vec<f64> = host_nd(&want_f32).into_iter().map(|v| v as f64).collect();
    assert_close(&got64, &want64, "var_with_dtype<f32>");
}

/// `argmax`/`argmin`/`nanargmax`/`nanargmin`, compared against the CPU's own answer.
///
/// The comparison is the test: the index of an extremum is a *convention* (which of two equal
/// values wins, what a NaN does), and the only authority is what the CPU device returns. Ties and
/// NaNs are therefore placed deliberately rather than left to the data.
#[test]
fn arg_reductions_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // (1) plain data through both axes, plus the full reduction
    let (m, k) = (6usize, 32usize);
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * k, 131), &dcpu)).into_shape([m, k]);
    let a = a_cpu.to_device(&d);
    for (lbl, got, want) in [
        ("argmax axis 1", rt::argmax_axes(&a, 1), rt::argmax_axes(&a_cpu, 1)),
        ("argmax axis 0", rt::argmax_axes(&a, 0), rt::argmax_axes(&a_cpu, 0)),
        ("argmin axis 1", rt::argmin_axes(&a, 1), rt::argmin_axes(&a_cpu, 1)),
        ("argmin axis 0", rt::argmin_axes(&a, 0), rt::argmin_axes(&a_cpu, 0)),
    ] {
        assert_eq!(host_nd(&got), host_nd(&want), "{lbl}");
    }
    assert_eq!(rt::argmax(&a), rt::argmax(&a_cpu), "argmax over every axis");

    // (2) ties. `[3, 3, 1, 3]` has its maximum at three positions; the CPU keeps the smallest
    // index, and the kernel's lexicographic combine has to agree even though the tree visits blocks
    // in an order the fold never sees.
    let tie_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((vec![3.0, 3.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 2.0, 2.0, 2.0, 2.0], &dcpu)).into_shape([3, 4]);
    let tie = tie_cpu.to_device(&d);
    assert_eq!(
        host_nd(&rt::argmax_axes(&tie, 1)),
        host_nd(&rt::argmax_axes(&tie_cpu, 1)),
        "argmax must take the first of several equal maxima"
    );
    assert_eq!(
        host_nd(&rt::argmin_axes(&tie, 0)),
        host_nd(&rt::argmin_axes(&tie_cpu, 0)),
        "argmin must take the first of several equal minima"
    );

    // (3) NaN. The two policies disagree *on purpose*: a leading NaN wins for `argmax` and is
    // skipped for `nanargmax` (CPU: `f_comp_std_max` vs `f_comp_nan_max`). Both are pinned, because
    // "do the sane thing" would silently differ from the CPU on one of them.
    let nan_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((vec![f64::NAN, 5.0, 1.0, 9.0, 5.0, f64::NAN, 9.0, f64::NAN, 2.0, 2.0, f64::NAN, 2.0], &dcpu))
            .into_shape([3, 4]);
    let nan = nan_cpu.to_device(&d);
    assert_eq!(
        host_nd(&rt::argmax_axes(&nan, 1)),
        host_nd(&rt::argmax_axes(&nan_cpu, 1)),
        "argmax with NaNs (a leading NaN wins)"
    );
    assert_eq!(
        host_nd(&rt::nanargmax_axes(&nan, 1)),
        host_nd(&rt::nanargmax_axes(&nan_cpu, 1)),
        "nanargmax with NaNs (NaN is skipped)"
    );
    assert_eq!(host_nd(&rt::nanargmin_axes(&nan, 1)), host_nd(&rt::nanargmin_axes(&nan_cpu, 1)), "nanargmin with NaNs");

    // (4) an all-NaN slice: the CPU raises, so the kernel writes an out-of-range index and the impl
    // turns it into the same error.
    let all_nan_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((vec![f64::NAN, f64::NAN, 1.0, 2.0], &dcpu)).into_shape([2, 2]);
    let all_nan = all_nan_cpu.to_device(&d);
    assert!(rt::nanargmax_axes_f(&all_nan_cpu, 1).is_err(), "cpu: all-NaN must raise");
    match rt::nanargmax_axes_f(&all_nan, 1) {
        Ok(_) => panic!("all-NaN slice should raise"),
        Err(e) => assert!(format!("{e}").contains("All-NaN"), "unexpected error: {e}"),
    }

    // (5) a contraction long enough that one output spans several warps: `n_out = 4` pushes `lanes`
    // to 256, which is the only way the shared-memory stage runs.
    let (m2, k2) = (4usize, 4096usize);
    let big_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m2 * k2, 132), &dcpu)).into_shape([m2, k2]);
    let big = big_cpu.to_device(&d);
    assert_eq!(
        host_nd(&rt::argmax_axes(&big, 1)),
        host_nd(&rt::argmax_axes(&big_cpu, 1)),
        "argmax across the multi-warp stage"
    );

    // A full reduction whose `split` exceeds a warp: every partial is equal, so the winner is the
    // smallest global index (0). This is where a warp tree could reorder the tie-break.
    let flat_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((vec![1.0f64; 1024 * 1024], &dcpu)).into_shape([1024, 1024]);
    let flat = flat_cpu.to_device(&d);
    assert_eq!(rt::argmax(&flat), 0, "argmax full reduction with all ties");
    assert_eq!(rt::argmin(&flat), 0, "argmin full reduction with all ties");
}

/// The index is raveled over the caller-order C-order of the contracted axes. A transposed
/// multi-axis contraction (memory order opposite to logical order) is no longer refused: the
/// planner folds the logical suffix and maps the prefix through an outer map, so values and
/// indices match the CPU, including on ties.
#[test]
fn arg_transposed_multi_axis_matches_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let n = 6usize;
    let base_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(n, 133), &dcpu)).into_shape([3, 2]);
    let base = base_cpu.to_device(&d);
    let (t_cpu, t) = (base_cpu.swapaxes(0, 1), base.swapaxes(0, 1));
    assert_eq!(t.layout().stride()[0], 1, "fixture: axis 0 must be the fast axis");

    // One contracted axis: strided, still logical.
    assert_eq!(
        host_nd(&rt::argmax_axes(&t, 1)),
        host_nd(&rt::argmax_axes(&t_cpu, 1)),
        "a single contracted axis is in logical order whatever its stride"
    );
    // Both axes: memory order is the transpose of the caller/logical order.
    assert_eq!(rt::argmax(&t), rt::argmax(&t_cpu), "transposed multi-axis argmax");
    assert_eq!(rt::argmin(&t), rt::argmin(&t_cpu), "transposed multi-axis argmin");
    assert_eq!(
        host_nd(&rt::argmax_axes(&t, [0isize, 1])),
        host_nd(&rt::argmax_axes(&t_cpu, [0isize, 1])),
        "sorted caller axes"
    );
    assert_eq!(
        host_nd(&rt::argmax_axes(&t, [1isize, 0])),
        host_nd(&rt::argmax_axes(&t_cpu, [1isize, 0])),
        "unsorted caller axes"
    );
    // The old workaround still agrees.
    let contig = t.to_contig(RowMajor);
    assert_eq!(rt::argmax(&contig), rt::argmax(&t_cpu), "to_contig agrees");

    // Ties: caller-order first wins, so axis order and transpose both matter.
    let tie_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::tensor_from_nested!([[9.0, 5.0, 9.0], [5.0, 9.0, 9.0]], &dcpu);
    let tie = tie_cpu.to_device(&d);
    let (tt_cpu, tt) = (tie_cpu.swapaxes(0, 1), tie.swapaxes(0, 1));
    for axes in [[0isize, 1], [1, 0]] {
        assert_eq!(
            host_nd(&rt::argmin_axes(&tt, axes)),
            host_nd(&rt::argmin_axes(&tt_cpu, axes)),
            "transposed tie argmin {axes:?}"
        );
        assert_eq!(
            host_nd(&rt::argmax_axes(&tt, axes)),
            host_nd(&rt::argmax_axes(&tt_cpu, axes)),
            "transposed tie argmax {axes:?}"
        );
    }
    assert_eq!(rt::argmin(&tt), rt::argmin(&tt_cpu), "tie full argmin");
    assert_eq!(rt::argmax(&tt), rt::argmax(&tt_cpu), "tie full argmax");
}

/// Logical values of one CUDA coordinate tensor, including 0-D and empty outputs.
fn coord_values_cuda(t: &Tensor<usize, DeviceCuda, IxD>) -> Vec<usize> {
    if t.ndim() == 0 {
        vec![t.to_scalar()]
    } else {
        host_nd(t)
    }
}

/// Logical values of one CPU coordinate tensor, including 0-D and empty outputs.
fn coord_values_cpu(t: &Tensor<usize, DeviceCpuSerial, IxD>) -> Vec<usize> {
    if t.ndim() == 0 {
        vec![t.to_scalar()]
    } else {
        host_nd(t)
    }
}

fn assert_unraveled_matches_cpu(
    got: &[Tensor<usize, DeviceCuda, IxD>],
    want: &[Tensor<usize, DeviceCpuSerial, IxD>],
    label: &str,
) {
    assert_eq!(got.len(), want.len(), "{label}: coordinate tensor count");
    for (d, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.shape(), w.shape(), "{label}: axis {d} shape");
        assert_eq!(coord_values_cuda(g), coord_values_cpu(w), "{label}: axis {d} values");
    }
}

fn assert_unraveled_layout_matches(
    got: &[Tensor<usize, DeviceCuda, IxD>],
    arg: &Tensor<usize, DeviceCuda, IxD>,
    label: &str,
) {
    for (d, g) in got.iter().enumerate() {
        assert_eq!(g.shape(), arg.shape(), "{label}: axis {d} shape vs raveled arg");
        assert_eq!(g.layout().stride(), arg.layout().stride(), "{label}: axis {d} stride vs raveled arg");
        assert_eq!(g.layout().offset(), arg.layout().offset(), "{label}: axis {d} offset vs raveled arg");
    }
}

/// Compare `_axes` for argmin and argmax against CPU, and each coordinate tensor's layout against
/// the raveled `arg*_axes` output (accepted caller-order cases only).
macro_rules! assert_unraveled_pair {
    ($dev:expr, $cpu:expr, $axes:expr, $lbl:expr) => {{
        let dev = $dev;
        let cpu = $cpu;
        let axes = $axes;
        let lbl = $lbl;
        let m = rt::unraveled_argmin_axes(dev, axes);
        let w = rt::unraveled_argmin_axes(cpu, axes);
        assert_unraveled_matches_cpu(&m, &w, &format!("{lbl} argmin"));
        assert_unraveled_layout_matches(&m, &rt::argmin_axes(dev, axes), &format!("{lbl} argmin"));
        let m = rt::unraveled_argmax_axes(dev, axes);
        let w = rt::unraveled_argmax_axes(cpu, axes);
        assert_unraveled_matches_cpu(&m, &w, &format!("{lbl} argmax"));
        assert_unraveled_layout_matches(&m, &rt::argmax_axes(dev, axes), &format!("{lbl} argmax"));
    }};
}

/// Unraveled argmin/argmax on CUDA against the CPU authority: `_all`, `_axes` (k = 1 and k > 1),
/// `_with_args`/keepdims and `None` forms, the layout rule, ties, the plain NaN policy, and the
/// complete CUDA comparison-dtype matrix (bool, every signed/unsigned width, f32/f64).
#[test]
fn unraveled_arg_reductions_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // 2-D C-contiguous: k=1, k=2, negative axis, layout parity with the raveled rows.
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(8 * 12, 151), &dcpu)).into_shape([8, 12]);
    let a = a_cpu.to_device(&d);
    assert_unraveled_pair!(&a, &a_cpu, 0, "2-D axis 0");
    assert_unraveled_pair!(&a, &a_cpu, 1, "2-D axis 1");
    assert_unraveled_pair!(&a, &a_cpu, -1, "2-D axis -1");
    assert_unraveled_pair!(&a, &a_cpu, [0, 1], "2-D axes [0, 1]");

    assert_eq!(rt::unraveled_argmin(&a), rt::unraveled_argmin(&a_cpu), "2-D argmin all");
    assert_eq!(rt::unraveled_argmax(&a), rt::unraveled_argmax(&a_cpu), "2-D argmax all");
    let m = rt::unraveled_argmin_axes(&a, None);
    let w = rt::unraveled_argmin_axes(&a_cpu, None);
    assert_unraveled_matches_cpu(&m, &w, "2-D argmin None");
    let m = rt::unraveled_argmax_with_args(&a, ([0, 1], true));
    let w = rt::unraveled_argmax_with_args(&a_cpu, ([0, 1], true));
    assert_unraveled_matches_cpu(&m, &w, "2-D argmax keepdims multi");
    assert_unraveled_layout_matches(&m, &rt::argmax_with_args(&a, ([0, 1], true)), "2-D argmax keepdims multi");
    let m = rt::unraveled_argmin_with_args(&a, (1, true));
    let w = rt::unraveled_argmin_with_args(&a_cpu, (1, true));
    assert_unraveled_matches_cpu(&m, &w, "2-D argmin keepdims axis 1");
    assert_unraveled_layout_matches(&m, &rt::argmin_with_args(&a, (1, true)), "2-D argmin keepdims axis 1");
    let m = rt::unraveled_argmin_with_args(&a, true);
    let w = rt::unraveled_argmin_with_args(&a_cpu, true);
    assert_unraveled_matches_cpu(&m, &w, "2-D argmin keepdims all");
    let m = rt::unraveled_argmax_with_args(&a, ());
    let w = rt::unraveled_argmax_with_args(&a_cpu, ());
    assert_unraveled_matches_cpu(&m, &w, "2-D argmax with_args default");

    // 3-D C-contiguous: k=2, k=3 (all axes), middle axis, keepdims; ascending caller axes.
    let b_cpu: Tensor<i64, DeviceCpuSerial, _> = rt::arange((24, &dcpu)).into_shape([2, 3, 4]);
    let b = b_cpu.to_device(&d);
    assert_unraveled_pair!(&b, &b_cpu, [1, 2], "3-D axes [1, 2]");
    assert_unraveled_pair!(&b, &b_cpu, [0, 1], "3-D axes [0, 1]");
    assert_unraveled_pair!(&b, &b_cpu, [0, 1, 2], "3-D all axes explicit");
    assert_unraveled_pair!(&b, &b_cpu, 1, "3-D axis 1");
    assert_eq!(rt::unraveled_argmin(&b), rt::unraveled_argmin(&b_cpu), "3-D argmin all");
    assert_eq!(rt::unraveled_argmax(&b), rt::unraveled_argmax(&b_cpu), "3-D argmax all");
    let m = rt::unraveled_argmax_with_args(&b, ([1, 2], true));
    let w = rt::unraveled_argmax_with_args(&b_cpu, ([1, 2], true));
    assert_unraveled_matches_cpu(&m, &w, "3-D argmax keepdims [1, 2]");
    assert_unraveled_layout_matches(&m, &rt::argmax_with_args(&b, ([1, 2], true)), "3-D argmax keepdims [1, 2]");
    let m = rt::unraveled_argmin_axes(&b, None);
    let w = rt::unraveled_argmin_axes(&b_cpu, None);
    assert_unraveled_matches_cpu(&m, &w, "3-D argmin None");

    // Ties: first occurrence in caller-order row-major traversal, across k=1 and k=2.
    let tie_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::tensor_from_nested!([[2.0, 1.0, 2.0], [1.0, 2.0, 2.0]], &dcpu);
    let tie = tie_cpu.to_device(&d);
    assert_eq!(rt::unraveled_argmin(&tie), rt::unraveled_argmin(&tie_cpu), "tie argmin all");
    assert_eq!(rt::unraveled_argmax(&tie), rt::unraveled_argmax(&tie_cpu), "tie argmax all");
    assert_unraveled_pair!(&tie, &tie_cpu, 0, "tie axis 0");
    assert_unraveled_pair!(&tie, &tie_cpu, 1, "tie axis 1");
    assert_unraveled_pair!(&tie, &tie_cpu, [0, 1], "tie axes [0, 1]");
    let all_ties_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::tensor_from_nested!([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]], &dcpu);
    let all_ties = all_ties_cpu.to_device(&d);
    assert_unraveled_pair!(&all_ties, &all_ties_cpu, [0, 1], "all-ties axes [0, 1]");
    assert_unraveled_pair!(&all_ties, &all_ties_cpu, 1, "all-ties axis 1");

    // Plain NaN policy: leading NaN wins, later NaN is ignored, all-NaN yields 0.
    let nan_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::tensor_from_nested!([[1.0, f64::NAN, 3.0], [4.0, 5.0, f64::NAN]], &dcpu);
    let nan = nan_cpu.to_device(&d);
    assert_eq!(rt::unraveled_argmin(&nan), rt::unraveled_argmin(&nan_cpu), "NaN argmin all");
    assert_eq!(rt::unraveled_argmax(&nan), rt::unraveled_argmax(&nan_cpu), "NaN argmax all");
    assert_unraveled_pair!(&nan, &nan_cpu, 0, "NaN axis 0");
    assert_unraveled_pair!(&nan, &nan_cpu, 1, "NaN axis 1");
    assert_unraveled_pair!(&nan, &nan_cpu, [0, 1], "NaN axes [0, 1]");
    let leading_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::tensor_from_nested!([f64::NAN, 5.0, 1.0], &dcpu);
    let leading = leading_cpu.to_device(&d);
    assert_eq!(rt::unraveled_argmin(&leading), rt::unraveled_argmin(&leading_cpu), "leading NaN argmin");
    assert_eq!(rt::unraveled_argmax(&leading), rt::unraveled_argmax(&leading_cpu), "leading NaN argmax");
    let later_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::tensor_from_nested!([5.0, f64::NAN, 1.0], &dcpu);
    let later = later_cpu.to_device(&d);
    assert_eq!(rt::unraveled_argmin(&later), rt::unraveled_argmin(&later_cpu), "later NaN argmin");
    assert_eq!(rt::unraveled_argmax(&later), rt::unraveled_argmax(&later_cpu), "later NaN argmax");
    let all_nan_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::tensor_from_nested!([f64::NAN, f64::NAN], &dcpu);
    let all_nan = all_nan_cpu.to_device(&d);
    assert_eq!(rt::unraveled_argmin(&all_nan), rt::unraveled_argmin(&all_nan_cpu), "all-NaN argmin");
    assert_eq!(rt::unraveled_argmax(&all_nan), rt::unraveled_argmax(&all_nan_cpu), "all-NaN argmax");
    assert_unraveled_pair!(&all_nan, &all_nan_cpu, 0, "all-NaN axis 0");
    let m = rt::unraveled_argmin_axes(&all_nan, None);
    let w = rt::unraveled_argmin_axes(&all_nan_cpu, None);
    assert_unraveled_matches_cpu(&m, &w, "all-NaN None");

    // Dtype matrix: every ordered CUDA dtype. bool has its own fixture; numeric widths share one.
    macro_rules! check_dtype_hw {
        ($ty:ty) => {{
            let data: Vec<$ty> = [3, 1, 4, 1, 5, 9].into_iter().map(|v| v as $ty).collect();
            let cpu: Tensor<$ty, DeviceCpuSerial, _> = rt::asarray((data.clone(), &dcpu)).into_shape([2, 3]);
            let dev: Tensor<$ty, DeviceCuda, _> = rt::asarray((data, &d)).into_shape([2, 3]);
            assert_eq!(rt::unraveled_argmin(&dev), rt::unraveled_argmin(&cpu), "dtype argmin all");
            assert_eq!(rt::unraveled_argmax(&dev), rt::unraveled_argmax(&cpu), "dtype argmax all");
            let m = rt::unraveled_argmin_axes(&dev, 1);
            let w = rt::unraveled_argmin_axes(&cpu, 1);
            assert_unraveled_matches_cpu(&m, &w, "dtype argmin axis 1");
            let m = rt::unraveled_argmax_axes(&dev, 0);
            let w = rt::unraveled_argmax_axes(&cpu, 0);
            assert_unraveled_matches_cpu(&m, &w, "dtype argmax axis 0");
        }};
    }
    check_dtype_hw!(i8);
    check_dtype_hw!(i16);
    check_dtype_hw!(i32);
    check_dtype_hw!(i64);
    check_dtype_hw!(isize);
    check_dtype_hw!(u8);
    check_dtype_hw!(u16);
    check_dtype_hw!(u32);
    check_dtype_hw!(u64);
    check_dtype_hw!(usize);
    check_dtype_hw!(f32);
    check_dtype_hw!(f64);
    let bool_data = vec![true, false, true, false, true, false];
    let bool_cpu: Tensor<bool, DeviceCpuSerial, _> = rt::asarray((bool_data.clone(), &dcpu)).into_shape([2, 3]);
    let bool_dev: Tensor<bool, DeviceCuda, _> = rt::asarray((bool_data, &d)).into_shape([2, 3]);
    assert_unraveled_pair!(&bool_dev, &bool_cpu, 0, "bool axis 0");
    assert_unraveled_pair!(&bool_dev, &bool_cpu, 1, "bool axis 1");
    assert_unraveled_pair!(&bool_dev, &bool_cpu, [0, 1], "bool axes [0, 1]");
}

/// Edge shapes and accepted general layouts: 0-D, k=0, empty outputs, static dims, F-order caller
/// axes, stepped/offset views and negative single-axis strides.
#[test]
fn unraveled_arg_edges_and_layouts_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // 0-D static and dynamic: _all yields an empty coordinate; tensor forms are the empty Vec.
    let z_cpu: Tensor<i32, DeviceCpuSerial, _> =
        rt::asarray((vec![3i32], &dcpu)).into_shape([] as [usize; 0]).into_dim::<[usize; 0]>();
    let z: Tensor<i32, DeviceCuda, _> =
        rt::asarray((vec![3i32], &d)).into_shape([] as [usize; 0]).into_dim::<[usize; 0]>();
    let all: [usize; 0] = rt::unraveled_argmin(&z);
    let want: [usize; 0] = rt::unraveled_argmin(&z_cpu);
    assert_eq!(all, want, "0-D argmin all");
    let all: [usize; 0] = rt::unraveled_argmax(&z);
    let want: [usize; 0] = rt::unraveled_argmax(&z_cpu);
    assert_eq!(all, want, "0-D argmax all");
    assert!(rt::unraveled_argmin_axes(&z, None).is_empty(), "0-D _axes(None)");
    assert!(rt::unraveled_argmin_axes(&z, ()).is_empty(), "0-D _axes(())");
    assert!(rt::unraveled_argmin_with_args(&z, ()).is_empty(), "0-D _with_args(())");
    assert!(rt::unraveled_argmax_with_args(&z, true).is_empty(), "0-D _with_args(true)");
    let zd = rt::asarray((vec![3i32], &d)).into_shape([] as [usize; 0]);
    let all_d: Vec<usize> = rt::unraveled_argmin(&zd);
    assert!(all_d.is_empty(), "dynamic 0-D _all");

    // k=0 on a non-0-D tensor: the empty Vec, independent of shape.
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(8 * 12, 152), &dcpu)).into_shape([8, 12]);
    let a = a_cpu.to_device(&d);
    assert!(rt::unraveled_argmin_axes(&a, ()).is_empty(), "k=0 _axes(())");
    assert!(rt::unraveled_argmin_axes(&a, [] as [isize; 0]).is_empty(), "k=0 _axes([])");
    assert!(rt::unraveled_argmax_with_args(&a, ([] as [isize; 0], true)).is_empty(), "k=0 _with_args keepdims");

    // Static 2-D input: _all keeps the static D, _axes still returns dynamic coordinate tensors.
    let s_cpu: Tensor<i32, DeviceCpuSerial, _> =
        rt::asarray((vec![3i32, 1, 4, 1, 5, 9], &dcpu)).into_shape([2, 3]).into_dim::<[usize; 2]>();
    let s: Tensor<i32, DeviceCuda, _> =
        rt::asarray((vec![3i32, 1, 4, 1, 5, 9], &d)).into_shape([2, 3]).into_dim::<[usize; 2]>();
    let all: [usize; 2] = rt::unraveled_argmin(&s);
    let want: [usize; 2] = rt::unraveled_argmin(&s_cpu);
    assert_eq!(all, want, "static 2-D argmin all");
    assert_unraveled_pair!(&s, &s_cpu, 0, "static 2-D axis 0");
    assert_unraveled_pair!(&s, &s_cpu, [0, 1], "static 2-D axes [0, 1]");

    // Empty outputs: [2, 0] axis 0 (k=1) and [0, 2, 3] axes [1, 2] (k=2) are legal and empty.
    let e_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::zeros(([2, 0], &dcpu));
    let e: Tensor<f64, _> = rt::zeros(([2, 0], &d));
    assert_unraveled_pair!(&e, &e_cpu, 0, "empty output [2, 0] axis 0");
    let m = rt::unraveled_argmax_with_args(&e, (0, true));
    let w = rt::unraveled_argmax_with_args(&e_cpu, (0, true));
    assert_unraveled_matches_cpu(&m, &w, "empty output keepdims");
    assert_eq!(m[0].shape(), &[1, 0]);
    let e3_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::zeros(([0, 2, 3], &dcpu));
    let e3: Tensor<f64, _> = rt::zeros(([0, 2, 3], &d));
    let m = rt::unraveled_argmin_axes(&e3, [1, 2]);
    let w = rt::unraveled_argmin_axes(&e3_cpu, [1, 2]);
    assert_unraveled_matches_cpu(&m, &w, "empty output [0, 2, 3] axes [1, 2]");
    assert_eq!(m.len(), 2, "k=2 empty output still returns two tensors");
    assert_eq!(m[0].shape(), &[0]);
    assert_eq!(m[1].shape(), &[0]);
    let m = rt::unraveled_argmax_with_args(&e3, ([1, 2], true));
    assert_eq!(m.len(), 2);
    assert_eq!(m[0].shape(), &[0, 1, 1]);
    assert_eq!(m[1].shape(), &[0, 1, 1]);

    // F-order [2, 3] with caller axes [1, 0]: accepted because the caller-order block is C-order
    // in memory. Single-axis forms on the same view are accepted for any stride.
    let base_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::tensor_from_nested!([[3.0, 1.0], [4.0, 1.0], [5.0, 9.0]], &dcpu);
    let base = base_cpu.to_device(&d);
    let (f_cpu, f) = (base_cpu.t(), base.t());
    assert_unraveled_pair!(&f, &f_cpu, [1, 0], "F-order axes [1, 0]");
    assert_unraveled_pair!(&f, &f_cpu, 0, "F-order axis 0");
    assert_unraveled_pair!(&f, &f_cpu, 1, "F-order axis 1");
    let m = rt::unraveled_argmax_with_args(&f, ([1, 0], true));
    let w = rt::unraveled_argmax_with_args(&f_cpu, ([1, 0], true));
    assert_unraveled_matches_cpu(&m, &w, "F-order keepdims [1, 0]");
    assert_unraveled_layout_matches(&m, &rt::argmax_with_args(&f, ([1, 0], true)), "F-order keepdims [1, 0]");

    // Stepped C-logical block: base [2, 6] columns 0, 2, 4 -> shape [2, 3], strides [6, 2].
    let base2_cpu: Tensor<i64, DeviceCpuSerial, _> = rt::arange((12, &dcpu)).into_shape([2, 6]);
    let base2 = base2_cpu.to_device(&d);
    let (step_cpu, step) = (base2_cpu.i((.., slice!(0, None, 2))), base2.i((.., slice!(0, None, 2))));
    assert_eq!(rt::unraveled_argmin(&step), rt::unraveled_argmin(&step_cpu), "stepped argmin all");
    assert_eq!(rt::unraveled_argmax(&step), rt::unraveled_argmax(&step_cpu), "stepped argmax all");
    assert_unraveled_pair!(&step, &step_cpu, [0, 1], "stepped axes [0, 1]");
    assert_unraveled_pair!(&step, &step_cpu, 1, "stepped axis 1");

    // Offset row slice: base [3, 4] rows 1..3 -> shape [2, 4], strides [4, 1], offset 4.
    let base3_cpu: Tensor<i64, DeviceCpuSerial, _> = rt::arange((12, &dcpu)).into_shape([3, 4]);
    let base3 = base3_cpu.to_device(&d);
    let (off_cpu, off) = (base3_cpu.i((slice!(1, 3), ..)), base3.i((slice!(1, 3), ..)));
    assert_eq!(off.layout().offset(), 4);
    assert_eq!(rt::unraveled_argmin(&off), rt::unraveled_argmin(&off_cpu), "offset argmin all");
    assert_eq!(rt::unraveled_argmax(&off), rt::unraveled_argmax(&off_cpu), "offset argmax all");
    assert_unraveled_pair!(&off, &off_cpu, [0, 1], "offset axes [0, 1]");
    assert_unraveled_pair!(&off, &off_cpu, 1, "offset axis 1");

    // Negative stride on a single reduced axis.
    let base4_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &dcpu);
    let base4 = base4_cpu.to_device(&d);
    let (rev_cpu, rev) = (base4_cpu.i((.., slice!(None, None, -1))), base4.i((.., slice!(None, None, -1))));
    assert_unraveled_pair!(&rev, &rev_cpu, 1, "negative stride axis 1");
    assert_unraveled_pair!(&rev, &rev_cpu, 0, "negative stride axis 0");
}

/// General unraveled-arg layouts now match the CPU: unsorted caller axes, F-order full reductions,
/// gapped blocks and multi-axis negative strides. The remaining error contract stays: empty
/// contraction raises `InvalidLayout` with the CPU reason phrase, invalid axes are structured, and
/// duplicate axes are rejected before any kernel.
#[test]
fn unraveled_arg_general_layouts_and_errors() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    macro_rules! assert_invalid_layout {
        ($res:expr, $lbl:expr) => {{
            match $res {
                Ok(_) => panic!("{}: expected InvalidLayout, got Ok", $lbl),
                Err(e) => match e.inner {
                    rstsr_core::prelude_dev::RSTSRError::InvalidLayout(msg) => {
                        assert!(
                            msg.contains("empty sequence is not allowed for reduce_arg."),
                            "{}: unexpected message: {msg}",
                            $lbl
                        );
                    },
                    other => panic!("{}: expected InvalidLayout, got {other:?}", $lbl),
                },
            }
        }};
    }

    // C-contiguous [2, 3]: sorted and unsorted caller axes both compute caller-order answers.
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::tensor_from_nested!([[9.0, 5.0, 9.0], [5.0, 9.0, 9.0]], &dcpu);
    let a = a_cpu.to_device(&d);
    assert_unraveled_pair!(&a, &a_cpu, [0isize, 1], "C-contiguous sorted axes");
    assert_unraveled_pair!(&a, &a_cpu, [1isize, 0], "C-contiguous unsorted axes");
    assert_eq!(rt::unraveled_argmin(&a), rt::unraveled_argmin(&a_cpu), "C-contiguous argmin all");
    assert_eq!(rt::unraveled_argmax(&a), rt::unraveled_argmax(&a_cpu), "C-contiguous argmax all");
    let m = rt::unraveled_argmin_with_args(&a, ([1isize, 0], true));
    let w = rt::unraveled_argmin_with_args(&a_cpu, ([1isize, 0], true));
    assert_unraveled_matches_cpu(&m, &w, "unsorted argmin keepdims");
    assert_eq!(m[0].shape(), &[1, 1]);

    // F-order [2, 3]: caller axes [1, 0], sorted [0, 1], None and the full _all all match the CPU.
    let base_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::tensor_from_nested!([[3.0, 1.0], [4.0, 1.0], [5.0, 9.0]], &dcpu);
    let base = base_cpu.to_device(&d);
    let (f_cpu, f) = (base_cpu.t(), base.t());
    assert_unraveled_pair!(&f, &f_cpu, [1isize, 0], "F-order caller axes [1, 0]");
    assert_unraveled_pair!(&f, &f_cpu, [0isize, 1], "F-order sorted axes");
    assert_unraveled_pair!(&f, &f_cpu, None, "F-order axes None");
    assert_eq!(rt::unraveled_argmin(&f), rt::unraveled_argmin(&f_cpu), "F-order full argmin");
    assert_eq!(rt::unraveled_argmax(&f), rt::unraveled_argmax(&f_cpu), "F-order full argmax");
    let f_contig = f.to_contig(RowMajor);
    assert_eq!(rt::unraveled_argmin(&f_contig), rt::unraveled_argmin(&f_cpu), "to_contig agrees");
    assert_unraveled_pair!(&f_contig, &f_cpu, [0isize, 1], "to_contig sorted axes");

    // Gapped reduced axes [0, 2] on C-contiguous [2, 3, 4], in sorted and unsorted caller order.
    let g_cpu: Tensor<i64, DeviceCpuSerial, _> = rt::arange((24, &dcpu)).into_shape([2, 3, 4]);
    let g = g_cpu.to_device(&d);
    assert_unraveled_pair!(&g, &g_cpu, [0isize, 2], "gapped axes [0, 2]");
    assert_unraveled_pair!(&g, &g_cpu, [2isize, 0], "gapped unsorted axes [2, 0]");
    assert_unraveled_pair!(&g, &g_cpu, [0isize, 1], "C-contiguous [2, 3, 4] axes [0, 1]");
    assert_eq!(rt::unraveled_argmin(&g), rt::unraveled_argmin(&g_cpu), "gapped full argmin");
    assert_eq!(rt::unraveled_argmax(&g), rt::unraveled_argmax(&g_cpu), "gapped full argmax");
    let m = rt::unraveled_argmax_with_args(&g, ([0isize, 2], true));
    let w = rt::unraveled_argmax_with_args(&g_cpu, ([0isize, 2], true));
    assert_unraveled_matches_cpu(&m, &w, "gapped keepdims argmax");
    assert_eq!(m[0].shape(), &[1, 3, 1]);

    // Negative strides on both reduced axes: single axis, multi-axis and full reductions match CPU.
    let rev_base_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::tensor_from_nested!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &dcpu);
    let rev_base = rev_base_cpu.to_device(&d);
    let (rev_cpu, rev) = (rev_base_cpu.i((.., slice!(None, None, -1))), rev_base.i((.., slice!(None, None, -1))));
    assert_unraveled_pair!(&rev, &rev_cpu, [1isize, 0], "negative-stride multi-axis");
    assert_unraveled_pair!(&rev, &rev_cpu, 1isize, "negative-stride single axis");
    assert_eq!(rt::unraveled_argmax(&rev), rt::unraveled_argmax(&rev_cpu), "negative-stride full argmax");
    assert_eq!(rt::unraveled_argmin(&rev), rt::unraveled_argmin(&rev_cpu), "negative-stride full argmin");

    // Empty contraction: InvalidLayout with the CPU reason phrase, for raveled and unraveled rows.
    let empty_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::zeros(([0, 3], &dcpu));
    let empty: Tensor<f64, _> = rt::zeros(([0, 3], &d));
    assert_invalid_layout!(rt::unraveled_argmin_all_f(&empty), "unraveled all empty");
    assert_invalid_layout!(rt::unraveled_argmax_axes_f(&empty, 0), "unraveled axes empty");
    assert_invalid_layout!(rt::unraveled_argmin_axes_f(&empty, None), "unraveled None empty");
    assert_invalid_layout!(rt::argmax_axes_f(&empty, 0), "raveled axes empty");
    assert_invalid_layout!(
        rt::argmin_with_args_f(&empty, ReduceArgs { axes: AxesIndex::Val(0), keepdims: false }),
        "raveled with_args empty"
    );
    assert!(rt::unraveled_argmin_axes(&empty, [] as [isize; 0]).is_empty(), "empty tensor k=0 accepted");
    assert_unraveled_pair!(&empty, &empty_cpu, 1, "empty tensor axis 1 keeps the empty output");

    // Structured axis errors and duplicates are raised before any kernel, on both devices.
    let a2: Tensor<i32, _> = rt::tensor_from_nested!([[1, 2], [3, 4]], &d);
    match rt::unraveled_argmin_axes_f(&a2, 2).unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::AxisError { axis, ndim } => assert_eq!((axis, ndim), (2, 2)),
        other => panic!("expected AxisError, got {other:?}"),
    }
    match rt::unraveled_argmax_axes_f(&a2, -3).unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::AxisError { axis, ndim } => assert_eq!((axis, ndim), (-3, 2)),
        other => panic!("expected AxisError, got {other:?}"),
    }
    match rt::unraveled_argmin_axes_f(&a2, [0, 0]).unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::InvalidValue(msg) => {
            assert!(msg.contains("Duplicate axes"), "unexpected message: {msg}");
        },
        other => panic!("expected InvalidValue, got {other:?}"),
    }
    let z: Tensor<i32, _> = rt::asarray((vec![3i32], &d)).into_shape([] as [usize; 0]);
    match rt::unraveled_argmin_axes_f(&z, 0).unwrap_err().inner {
        rstsr_core::prelude_dev::RSTSRError::AxisError { axis, ndim } => assert_eq!((axis, ndim), (0, 0)),
        other => panic!("expected AxisError, got {other:?}"),
    }
}

/// The multi-axis unraveled path's coordinate decomposition must respect a pending producer on a
/// foreign stream: input ordering comes from the raveled launch, output/table ordering from the
/// decomposition launch. A missing input guard would read zeros and complete before release.
#[test]
fn unraveled_arg_foreign_stream_pending_producer() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));

    // Warm the raveled and coordinate kernels so the ordering probe launches immediately.
    let warm = rt::asarray((vec![3.0f64, 1.0, 4.0, 1.0, 5.0, 9.0], &d2)).into_shape([2, 3]);
    let warm_m = rt::unraveled_argmin_axes(&warm, [0, 1]);
    assert_eq!(warm_m.len(), 2);
    assert_eq!(coord_values_cuda(&warm_m[0]), vec![0]);
    assert_eq!(coord_values_cuda(&warm_m[1]), vec![1]);
    d2.synchronize();

    let mut a: Tensor<f64, _, _> = rt::zeros(([2, 3], &d1));
    let fresh = rt::asarray((vec![3.0f64, 1.0, 4.0, 1.0, 5.0, 9.0], &d1)).into_shape([2, 3]);
    let a_ptr = a.storage().raw().device_ptr() as u64;
    let fresh_ptr = fresh.storage().raw().device_ptr() as u64;
    d1.synchronize();

    let flag = Box::new(std::sync::atomic::AtomicBool::new(false));
    let release = hold_dtype_stream_until_release(&d1, &flag);
    unsafe {
        crate::backend::cudarc::driver::result::memcpy_dtod_async(
            a_ptr,
            fresh_ptr,
            std::mem::size_of::<f64>() * 6,
            d1.stream().inner().cu_stream(),
        )
        .unwrap();
    }

    a.device_mut().set_stream(d2.stream().clone());
    let result = rt::unraveled_argmin_axes(&a, [0, 1]);
    let probe = d1.ordinal_obj().context().new_event(None).unwrap();
    probe.record(d2.stream().inner()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    while !probe.try_is_complete().unwrap() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let ran_before_release = probe.try_is_complete().unwrap();
    drop(release);
    d1.synchronize();
    d2.synchronize();
    assert!(!ran_before_release, "unraveled arg ran before the foreign input producer");
    assert_eq!(result.len(), 2);
    assert_eq!(coord_values_cuda(&result[0]), vec![0], "axis 0 coordinate after pending producer");
    assert_eq!(coord_values_cuda(&result[1]), vec![1], "axis 1 coordinate after pending producer");
}

/// `cumulative_sum`/`cumulative_prod` against the CPU, over the shapes that exercise each part of
/// the kernel:
///
/// - a 1-D scan, which is the trivial line split;
/// - axis 1 and axis 0 of a 2-D array, i.e. the innermost and the outermost axis (different strides
///   on both sides);
/// - a **middle** axis of a 3-D array, where a line's base offset is neither a row nor a column —
///   the case that only works because the kernel computes offsets from the rest layout instead of
///   assuming a merged stride;
/// - `include_initial`, which grows the axis and writes the identity at position 0;
/// - a scan longer than one block (`600 > 256`), which is the only fixture that runs the chunk
///   `carry` more than once;
/// - a transposed input, to check the two rest layouts really are read independently.
#[test]
fn cumulative_sum_prod_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    // 1-D
    let v_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(9, 141), &dcpu));
    let v = v_cpu.to_device(&d);
    assert_close(&host_nd(&rt::cumulative_sum(&v, 0)), &host_nd(&rt::cumulative_sum(&v_cpu, 0)), "cumsum 1-D");
    assert_close(
        &host_nd(&rt::cumulative_sum(&v, (0, true))),
        &host_nd(&rt::cumulative_sum(&v_cpu, (0, true))),
        "cumsum 1-D, include_initial",
    );

    // 2-D, both axes
    let (m, n) = (5usize, 6usize);
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * n, 142), &dcpu)).into_shape([m, n]);
    let a = a_cpu.to_device(&d);
    for axis in [0isize, 1] {
        for init in [false, true] {
            assert_close(
                &host_nd(&rt::cumulative_sum(&a, (axis, init))),
                &host_nd(&rt::cumulative_sum(&a_cpu, (axis, init))),
                &format!("cumsum 2-D axis {axis} include_initial={init}"),
            );
        }
    }

    // 3-D, middle axis
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(2 * 3 * 4, 143), &dcpu)).into_shape([2, 3, 4]);
    let b = b_cpu.to_device(&d);
    for axis in [0isize, 1, 2] {
        assert_close(
            &host_nd(&rt::cumulative_sum(&b, axis)),
            &host_nd(&rt::cumulative_sum(&b_cpu, axis)),
            &format!("cumsum 3-D axis {axis}"),
        );
    }

    // longer than one block: the chunk carry must be right, or everything past element 256 drifts
    let (m2, n2) = (3usize, 600usize);
    let long_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m2 * n2, 144), &dcpu)).into_shape([m2, n2]);
    // scale down so the cumulative sum stays in a range where an f64 comparison is meaningful
    let long_cpu = long_cpu / 8.0;
    let long = long_cpu.to_device(&d);
    assert_close(
        &host_nd(&rt::cumulative_sum(&long, 1)),
        &host_nd(&rt::cumulative_sum(&long_cpu, 1)),
        "cumsum 600 elements (two chunks)",
    );

    // transposed input: the two rest layouts have different strides, so a shared assumption would
    // fail
    let t_cpu = a_cpu.swapaxes(0, 1);
    let t = t_cpu.to_device(&d);
    assert_close(
        &host_nd(&rt::cumulative_sum(&t, 0)),
        &host_nd(&rt::cumulative_sum(&t_cpu, 0)),
        "cumsum of a transposed view",
    );

    // cumprod on small integers, so every partial product is exact
    let p_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray(((0..24).map(|i| 1.0 + (i % 3) as f64).collect::<Vec<f64>>(), &dcpu)).into_shape([4, 6]);
    let p = p_cpu.to_device(&d);
    for init in [false, true] {
        assert_close(
            &host_nd(&rt::cumulative_prod(&p, (1, init))),
            &host_nd(&rt::cumulative_prod(&p_cpu, (1, init))),
            &format!("cumprod include_initial={init}"),
        );
    }
}

use crate::backend::dtype::{CudaArith, CudaDType};

fn complex_scan_pair<T>(
    a: &TensorView<'_, T, DeviceCpuSerial, IxD>,
    d: &DeviceCuda,
    prod: bool,
    axis: isize,
    initial: bool,
) -> (Tensor<T, DeviceCpuSerial, IxD>, Tensor<T, DeviceCuda, IxD>)
where
    T: CudaDType + CudaArith + num::Zero + num::One + Clone,
    DeviceCpuSerial: DeviceRawAPI<T, Raw = Vec<T>>
        + DeviceCreationAnyAPI<T>
        + OpCumSumAPI<T, IxD, TOut = T>
        + OpCumProdAPI<T, IxD, TOut = T>,
    DeviceCuda: DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceCreationAnyAPI<T>
        + OpCumSumAPI<T, IxD, TOut = T>
        + OpCumProdAPI<T, IxD, TOut = T>,
{
    let cpu = if prod { rt::cumulative_prod(a, (axis, initial)) } else { rt::cumulative_sum(a, (axis, initial)) };
    let gpu = a.to_device(d);
    let gpu = if prod { rt::cumulative_prod(&gpu, (axis, initial)) } else { rt::cumulative_sum(&gpu, (axis, initial)) };
    (cpu, gpu)
}

fn complex_scan_values(v: &[Complex<f64>]) -> Vec<Complex<f64>> {
    v.to_vec()
}

fn assert_complex_scan_close(
    expected: &[Complex<f64>],
    actual: &[Complex<f64>],
    atol: f64,
    rtol: f64,
    label: &str,
) -> (f64, f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let mut worst_abs = 0.0_f64;
    let mut worst_ratio = 0.0_f64;
    for (i, (&e, &a)) in expected.iter().zip(actual).enumerate() {
        for (ec, ac) in [(e.re, a.re), (e.im, a.im)] {
            let error = (ec - ac).abs();
            let scale = 1.0_f64.max(ec.abs()).max(ac.abs());
            let bound = atol + rtol * scale;
            assert!(
                error <= bound && ec.is_finite() && ac.is_finite(),
                "{label}[{i}]: expected {ec:?}, got {ac:?}, error {error:?} > {bound:?}"
            );
            worst_abs = worst_abs.max(error);
            worst_ratio = worst_ratio.max(error / bound);
        }
    }
    (worst_abs, worst_ratio)
}

macro_rules! complex_scan_suite {
    ($suite:ident, $scalar:ty, $real:ty, $atol:expr, $rtol:expr, $theta:expr) => {
        mod $suite {
            use super::*;
            use num::Complex;

            fn z(re: $real, im: $real) -> Complex<$real> {
                Complex::new(re, im)
            }

            fn tensor(values: &[Complex<$real>]) -> Tensor<Complex<$real>, DeviceCpuSerial, IxD> {
                let mut device = DeviceCpuSerial::default();
                device.set_default_order(RowMajor);
                rt::asarray((values.to_vec(), &device)).into_dyn()
            }

            fn gaussian(n: usize, seed: usize) -> Vec<Complex<$real>> {
                (0..n)
                    .map(|i| {
                        z(
                            ((i * 17 + seed) % 7) as $real - 3.0,
                            ((i * 13 + seed) % 5) as $real - 2.0,
                        )
                    })
                    .collect()
            }

            fn units(n: usize, phase: usize) -> Vec<Complex<$real>> {
                const UNITS: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
                (0..n)
                    .map(|i| {
                        let (re, im) = UNITS[(i + phase) % 4];
                        z(re as $real, im as $real)
                    })
                    .collect()
            }

            fn check(
                a: &TensorView<'_, Complex<$real>, DeviceCpuSerial, IxD>,
                d: &DeviceCuda,
                prod: bool,
                axis: isize,
                initial: bool,
                exact: bool,
            ) {
                let (cpu, gpu) = complex_scan_pair(a, d, prod, axis, initial);
                assert_eq!(gpu.shape(), cpu.shape(), "output shape");
                assert_eq!(gpu.stride(), cpu.stride(), "output strides");
                assert_eq!(gpu.offset(), cpu.offset(), "output offset");
                let expected = complex_scan_values(&host_nd(&cpu).iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect::<Vec<_>>());
                let actual = complex_scan_values(&host_nd(&gpu).iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect::<Vec<_>>());
                let label = format!("{} prod={prod} axis={axis} initial={initial}", stringify!($suite));
                if exact {
                    assert_eq!(actual, expected, "{label}: exact Gaussian/unit parity");
                } else {
                    assert_complex_scan_close(&expected, &actual, $atol, $rtol, &label);
                }
            }

            #[test]
            fn lengths_axes_and_identities() {
                require_device!();
                let d = DeviceCuda::new(0);
                for prod in [false, true] {
                    for n in [0usize, 1, 2, 31, 32, 33, 255, 256, 257, 600] {
                        let values = if prod { units(n * 6, 1) } else { gaussian(n * 6, 3) };
                        let a = if n == 0 {
                            rt::zeros(([2, 0, 3], &DeviceCpuSerial::default())).into_dyn()
                        } else {
                            tensor(&values).into_shape([2, n, 3])
                        };
                        for initial in [false, true] {
                            check(&a.view(), &d, prod, 1, initial, true);
                            if n == 0 {
                                assert_eq!(host_nd(&rt::cumulative_sum(&a.to_device(&d), (1, initial))).len(), if initial { 6 } else { 0 });
                            }
                        }
                    }
                    let empty: Tensor<Complex<$real>, DeviceCpuSerial, _> =
                        rt::zeros(([2, 0, 3], &DeviceCpuSerial::default()));
                    check(&empty.view(), &d, prod, 1, false, true);
                    check(&empty.view(), &d, prod, 1, true, true);
                    let rank0_rest = tensor(&[]);
                    check(&rank0_rest.view(), &d, prod, 0, false, true);
                    check(&rank0_rest.view(), &d, prod, 0, true, true);
                    let no_lines: Tensor<Complex<$real>, DeviceCpuSerial, _> =
                        rt::zeros(([0, 4], &DeviceCpuSerial::default()));
                    check(&no_lines.view(), &d, prod, 1, false, true);
                    check(&no_lines.view(), &d, prod, 1, true, true);

                    let a = tensor(&if prod { units(24, 2) } else { gaussian(24, 5) }).into_shape([2, 3, 4]);
                    for axis in [0isize, 1, 2, -1, -2, -3] {
                        for initial in [false, true] {
                            check(&a.view(), &d, prod, axis, initial, true);
                        }
                    }
                }
            }

            #[test]
            fn layouts_and_validation() {
                require_device!();
                let d = DeviceCuda::new(0);
                for prod in [false, true] {
                    let values = if prod { units(60, 0) } else { gaussian(60, 7) };
                    let layout = Layout::<IxD>::new(vec![2, 3], vec![12, 2], 7).unwrap();
                    let a = tensor(&values);
                    // SAFETY: the largest addressed element is 7 + 12 + 2*2 = 23, within 60.
                    let a = unsafe { Tensor::new_unchecked(a.into_data(), layout.clone()) };
                    let a_gpu = a.to_device(&d);
                    assert_eq!(host_nd(&a_gpu), host_nd(&a.view()), "strided input transfer");
                    assert_eq!(a.shape(), &[2, 3]);
                    assert_eq!(a.stride(), &[12, 2]);
                    assert_eq!(a.offset(), 7);
                    for axis in [0isize, 1, -1] {
                        for initial in [false, true] {
                            check(&a.view(), &d, prod, axis, initial, true);
                        }
                    }

                    let t = a.swapaxes(0, 1);
                    check(&t, &d, prod, 0, true, true);
                    check(&t, &d, prod, 1, false, true);
                    if !prod {
                        let t_gpu = t.to_device(&d);
                        let out_cpu = rt::cumulative_sum(&t, (0, true));
                        let out_gpu = rt::cumulative_sum(&t_gpu, (0, true));
                        assert!(out_cpu.f_contig() && out_gpu.f_contig(), "transposed scan must produce F-order output");
                    }

                    let rev = tensor(&values[..24]).into_shape([2, 3, 4]).into_flip(&[0]);
                    assert_eq!(rev.shape(), &[2, 3, 4]);
                    assert_eq!(rev.stride(), &[-12, 4, 1]);
                    assert_eq!(rev.offset(), 12);
                    for axis in [0isize, 1] {
                        for initial in [false, true] {
                            check(&rev.view(), &d, prod, axis, initial, true);
                        }
                    }
                    let rev_out = if prod { rt::cumulative_prod(&rev, (1, true)) } else { rt::cumulative_sum(&rev, (1, true)) };
                    assert_eq!(rev_out.shape(), &[2, 4, 4]);
                    assert_eq!(rev_out.stride(), &[16, 4, 1]);
                    assert_eq!(rev_out.offset(), 0);

                    let base = tensor(&values[..6]).into_shape([6]);
                    let stepped = base.i((slice!(None, None, -2),));
                    assert_eq!(stepped.shape(), &[3]);
                    assert_eq!(stepped.stride(), &[-2]);
                    assert_eq!(stepped.offset(), 5);
                    for initial in [false, true] {
                        check(&stepped, &d, prod, 0, initial, true);
                    }
                    let reversed = base.i((slice!(2, None, -1),));
                    assert_eq!(reversed.shape(), &[3]);
                    assert_eq!(reversed.stride(), &[-1]);
                    assert_eq!(reversed.offset(), 2);
                    for initial in [false, true] {
                        check(&reversed, &d, prod, 0, initial, true);
                    }

                    let av = tensor(&values[..3]).into_shape([1, 3]);
                    let broadcast_rest = rt::broadcast_to(&av, vec![2, 3]);
                    assert_eq!(broadcast_rest.stride()[0], 0);
                    check(&broadcast_rest, &d, prod, 0, true, true);
                    let av = tensor(&values[..3]).into_shape([3, 1]);
                    let broadcast_scan = rt::broadcast_to(&av, vec![3, 4]);
                    assert_eq!(broadcast_scan.stride()[1], 0);
                    check(&broadcast_scan, &d, prod, 1, true, true);

                    for axis in [3isize, -4] {
                        let a_gpu = a.to_device(&d);
                        let cpu_err = if prod { rt::cumulative_prod_f(&a, axis).is_err() } else { rt::cumulative_sum_f(&a, axis).is_err() };
                        let gpu_err = if prod { rt::cumulative_prod_f(&a_gpu, axis).is_err() } else { rt::cumulative_sum_f(&a_gpu, axis).is_err() };
                        assert!(cpu_err && gpu_err, "invalid axis {axis} must fail on both devices");
                    }
                }
            }

            #[test]
            fn nonexact_finite_parity() {
                require_device!();
                let d = DeviceCuda::new(0);
                for prod in [false, true] {
                    let mut values = Vec::new();
                    for i in 0..1800usize {
                        if prod {
                            let angle = $theta * ((i % 17) as $real + 1.0);
                            values.push(z(angle.cos(), angle.sin()));
                        } else {
                            values.push(z(
                                (((i * 37) % 101) as $real - 50.0) / 63.0,
                                (((i * 29) % 89) as $real - 44.0) / 37.0,
                            ));
                        }
                    }
                    let a = tensor(&values).into_shape([3, 600]);
                    let (cpu, gpu) = complex_scan_pair(&a.view(), &d, prod, 1, true);
                    assert_eq!(gpu.shape(), cpu.shape());
                    assert_eq!(gpu.stride(), cpu.stride());
                    assert_eq!(host_nd(&gpu).len(), 3 * 601);
                    let expected = host_nd(&cpu).iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect::<Vec<_>>();
                    let actual = host_nd(&gpu).iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect::<Vec<_>>();
                    let (worst_abs, worst_ratio) =
                        assert_complex_scan_close(&expected, &actual, $atol, $rtol, stringify!($suite));
                    println!(
                        "{} prod={prod} length600: worst component abs error={worst_abs:.6e}, worst error/bound={worst_ratio:.6e}",
                        stringify!($suite)
                    );
                    let reversed = a.flip(1);
                    let (cpu, gpu) = complex_scan_pair(&reversed.view(), &d, prod, 1, false);
                    assert_eq!(gpu.shape(), cpu.shape());
                    assert_eq!(gpu.stride(), cpu.stride());
                    let expected = host_nd(&cpu).iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect::<Vec<_>>();
                    let actual = host_nd(&gpu).iter().map(|v| Complex::new(v.re as f64, v.im as f64)).collect::<Vec<_>>();
                    assert_complex_scan_close(&expected, &actual, $atol, $rtol, "length600 negative-step scan");
                }
            }
        }
    };
}

complex_scan_suite!(scan_c32, Complex<f32>, f32, 2e-5, 2e-4, 0.017);
complex_scan_suite!(scan_c64, Complex<f64>, f64, 2e-12, 2e-11, 0.013);

#[test]
fn cumulative_real_and_complex_same_process() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let real_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(66, 145), &dcpu)).into_shape([2, 33]);
    let real = real_cpu.to_device(&d);
    let c32_cpu: Tensor<Complex<f32>, DeviceCpuSerial, _> = rt::asarray((
        (0..66).map(|i| Complex::new(((i % 5) as f32) - 2.0, ((i % 3) as f32) - 1.0)).collect::<Vec<_>>(),
        &dcpu,
    ))
    .into_shape([2, 33]);
    let c32 = c32_cpu.to_device(&d);
    let c64_cpu: Tensor<Complex<f64>, DeviceCpuSerial, _> = rt::asarray((
        (0..66).map(|i| Complex::new(((i % 5) as f64) - 2.0, ((i % 3) as f64) - 1.0)).collect::<Vec<_>>(),
        &dcpu,
    ))
    .into_shape([2, 33]);
    let c64 = c64_cpu.to_device(&d);
    for initial in [false, true] {
        assert_eq!(
            host_nd(&rt::cumulative_sum(&real, (1, initial))),
            host_nd(&rt::cumulative_sum(&real_cpu, (1, initial)))
        );
        assert_eq!(
            host_nd(&rt::cumulative_prod(&real, (1, initial))),
            host_nd(&rt::cumulative_prod(&real_cpu, (1, initial)))
        );
        assert_eq!(
            host_nd(&rt::cumulative_sum(&c32, (1, initial))),
            host_nd(&rt::cumulative_sum(&c32_cpu, (1, initial)))
        );
        assert_eq!(
            host_nd(&rt::cumulative_prod(&c32, (1, initial))),
            host_nd(&rt::cumulative_prod(&c32_cpu, (1, initial)))
        );
        assert_eq!(
            host_nd(&rt::cumulative_sum(&c64, (1, initial))),
            host_nd(&rt::cumulative_sum(&c64_cpu, (1, initial)))
        );
        assert_eq!(
            host_nd(&rt::cumulative_prod(&c64, (1, initial))),
            host_nd(&rt::cumulative_prod(&c64_cpu, (1, initial)))
        );
    }
}

fn cumulative_dtype_pair<TIn, TOut>(
    a: &TensorView<'_, TIn, DeviceCpuSerial, IxD>,
    d: &DeviceCuda,
    prod: bool,
    axis: isize,
    initial: bool,
) -> (Tensor<TOut, DeviceCpuSerial, IxD>, Tensor<TOut, DeviceCuda, IxD>)
where
    TIn: CudaDType + Clone + DTypeCastAPI<TOut>,
    TOut: CudaDType + Clone,
    DeviceCpuSerial: DeviceRawAPI<TIn, Raw = Vec<TIn>>
        + DeviceCreationAnyAPI<TOut>
        + OpCumSumDtypeAPI<TIn, TOut, IxD>
        + OpCumProdDtypeAPI<TIn, TOut, IxD>,
    DeviceCuda: DeviceRawAPI<TIn, Raw = CudaBuffer<TIn>>
        + DeviceCreationAnyAPI<TOut>
        + OpCumSumDtypeAPI<TIn, TOut, IxD>
        + OpCumProdDtypeAPI<TIn, TOut, IxD>,
{
    let cpu = if prod {
        rt::cumulative_prod_with_dtype(a, (axis, initial))
    } else {
        rt::cumulative_sum_with_dtype(a, (axis, initial))
    };
    let gpu_input = a.to_device(d);
    let gpu = if prod {
        rt::cumulative_prod_with_dtype(&gpu_input, (axis, initial))
    } else {
        rt::cumulative_sum_with_dtype(&gpu_input, (axis, initial))
    };
    (cpu, gpu)
}

fn assert_dtype_scan_parity<TOut>(
    got: &Tensor<TOut, DeviceCuda, IxD>,
    want: &Tensor<TOut, DeviceCpuSerial, IxD>,
    label: &str,
) where
    TOut: CudaDType + Clone + PartialEq + Debug + Send + Sync + 'static,
    DeviceCuda: DeviceRawAPI<TOut, Raw = CudaBuffer<TOut>> + DeviceCreationAnyAPI<TOut>,
    DeviceCpuSerial: DeviceRawAPI<TOut, Raw = Vec<TOut>> + DeviceCreationAnyAPI<TOut>,
    DeviceCuda: DeviceToCpuAPI<TOut>,
    DeviceCpuSerial: DeviceToCpuAPI<TOut>,
{
    assert_eq!(got.shape(), want.shape(), "{label}: shape");
    assert_eq!(got.stride(), want.stride(), "{label}: stride");
    assert_eq!(got.offset(), want.offset(), "{label}: offset");
    assert_eq!(host_nd(got), host_nd(want), "{label}: values");
}

#[test]
fn cumulative_dtype_pair_classes_and_empty_identities() {
    require_device!();
    let mut d = DeviceCuda::new(0);
    d.set_default_order(RowMajor);
    let mut cpu = DeviceCpuSerial::default();
    cpu.set_default_order(RowMajor);

    macro_rules! check_pair {
        ($in:ty, $out:ty, $values:expr) => {{
            let a: Tensor<$in, DeviceCpuSerial, _> = rt::asarray(($values, &cpu)).into_shape([2, 12]);
            for prod in [false, true] {
                for axis in [0isize, 1] {
                    for initial in [false, true] {
                        let (want, got) = cumulative_dtype_pair::<$in, $out>(&a.view(), &d, prod, axis, initial);
                        assert_dtype_scan_parity(
                            &got,
                            &want,
                            &format!(
                                "{} -> {} prod={prod} axis={axis} initial={initial}",
                                stringify!($in),
                                stringify!($out)
                            ),
                        );
                    }
                }
            }
        }};
    }

    check_pair!(bool, i32, vec![
        true, false, true, true, false, true, false, false, true, true, false, true, true, true, true, false, true,
        false, true, false, true, true, false, true
    ]);
    check_pair!(bool, f64, vec![
        true, false, true, true, false, true, false, false, true, true, false, true, true, true, true, false, true,
        false, true, false, true, true, false, true
    ]);
    check_pair!(bool, c64, vec![
        true, false, true, true, false, true, false, false, true, true, false, true, true, true, true, false, true,
        false, true, false, true, true, false, true
    ]);
    check_pair!(i32, f64, vec![
        1i32, -2, 3, 4, -5, 6, 7, -8, 9, 10, -11, 12, 13, -14, 15, 16, -17, 18, 19, -20, 21, 22, -23, 24
    ]);
    check_pair!(f64, i32, vec![
        -3.9f64, 2.1, 3.0, -4.0, 0.9, 1.9, -2.9, 4.0, 3.0, -2.0, 2.0, 1.0, 2.0, -3.0, 4.0, 3.0, -2.0, 1.0, 2.0, -1.0,
        3.0, 4.0, -2.0, 1.0
    ]);
    check_pair!(f32, num::Complex<f32>, vec![
        1.0f32, -1.0, 0.5, 2.0, 1.0, -1.0, 0.5, 2.0, 1.0, -1.0, 0.5, 2.0, 1.0, -1.0, 0.5, 2.0, 1.0, -1.0, 0.5, 2.0,
        1.0, -1.0, 0.5, 2.0
    ]);
    check_pair!(
        c64,
        num::Complex<f32>,
        (0..24).map(|i| c64::new((i % 7) as f64 - 3.0, (i % 5) as f64 - 2.0)).collect::<Vec<_>>()
    );
    check_pair!(
        num::Complex<f32>,
        c64,
        (0..24).map(|i| num::Complex::new((i % 7) as f32 - 3.0, (i % 5) as f32 - 2.0)).collect::<Vec<_>>()
    );

    macro_rules! check_empty {
        ($in:ty, $out:ty, $value:expr) => {{
            let a: Tensor<$in, DeviceCpuSerial, _> = rt::full(([2, 0, 3], $value, &cpu)).into_dyn();
            for prod in [false, true] {
                for initial in [false, true] {
                    let (want, got) = cumulative_dtype_pair::<$in, $out>(&a.view(), &d, prod, 1, initial);
                    assert_dtype_scan_parity(
                        &got,
                        &want,
                        &format!("empty {} -> {} prod={prod} initial={initial}", stringify!($in), stringify!($out)),
                    );
                    assert_eq!(got.shape(), if initial { &[2, 1, 3][..] } else { &[2, 0, 3][..] });
                }
            }
            let no_rest: Tensor<$in, DeviceCpuSerial, _> = rt::full(([0, 4], $value, &cpu)).into_dyn();
            for initial in [false, true] {
                let (want, got) = cumulative_dtype_pair::<$in, $out>(&no_rest.view(), &d, false, 1, initial);
                assert_dtype_scan_parity(&got, &want, "empty rest");
            }
        }};
    }
    check_empty!(bool, i32, false);
    check_empty!(i64, i8, 0i64);
    check_empty!(f64, f64, 0.0f64);
    check_empty!(c64, num::Complex<f32>, c64::new(0.0, 0.0));
}

#[test]
fn cumulative_dtype_layout_parity() {
    require_device!();
    let mut d = DeviceCuda::new(0);
    d.set_default_order(RowMajor);
    let mut cpu = DeviceCpuSerial::default();
    cpu.set_default_order(RowMajor);

    macro_rules! check_layout {
        ($in:ty, $out:ty, $values:expr) => {{
            let values: Vec<$in> = $values;
            let a: Tensor<$in, DeviceCpuSerial, _> = rt::asarray((values.clone(), &cpu)).into_shape([2, 3, 4]);
            let transposed = a.swapaxes(0, 1);
            let reversed = a.flip(0);
            let stepped = a.i((slice!(None, None, -1), slice!(1, None, 2), slice!(None, None, 2)));
            let rest_base = a.i((slice!(0isize, 1), slice!(0isize, 3), slice!(0isize, 4)));
            let rest = rt::broadcast_to(&rest_base, vec![2, 3, 4]);
            let scan_base = a.i((slice!(0isize, 2), slice!(0isize, 3), slice!(0isize, 1)));
            let scan = rt::broadcast_to(&scan_base, vec![2, 3, 4]);
            for (label, view) in [
                ("transposed", transposed.view()),
                ("reversed", reversed.view()),
                ("stepped", stepped.view()),
                ("broadcast rest", rest.view()),
                ("broadcast scan", scan.view()),
            ] {
                for prod in [false, true] {
                    for axis in [0isize, 1, 2] {
                        for initial in [false, true] {
                            let (want, got) = cumulative_dtype_pair::<$in, $out>(&view, &d, prod, axis, initial);
                            assert_dtype_scan_parity(
                                &got,
                                &want,
                                &format!(
                                    "{label} {} -> {} prod={prod} axis={axis} initial={initial}",
                                    stringify!($in),
                                    stringify!($out)
                                ),
                            );
                        }
                    }
                }
            }

            let padded_values = (0..64).map(|i| values[i % values.len()]).collect::<Vec<_>>();
            let padded: Tensor<$in, DeviceCpuSerial, _> = rt::asarray((padded_values, &cpu));
            let layout = Layout::<IxD>::new(vec![2, 3], vec![12, 2], 7).unwrap();
            // SAFETY: the largest addressed element is 7 + 12 + 2*2 = 23, within 64.
            let padded = unsafe { Tensor::new_unchecked(padded.into_data(), layout) };
            for prod in [false, true] {
                for axis in [0isize, 1] {
                    for initial in [false, true] {
                        let (want, got) = cumulative_dtype_pair::<$in, $out>(&padded.view(), &d, prod, axis, initial);
                        assert_dtype_scan_parity(
                            &got,
                            &want,
                            &format!(
                                "padded {} -> {} prod={prod} axis={axis} initial={initial}",
                                stringify!($in),
                                stringify!($out)
                            ),
                        );
                    }
                }
            }
        }};
    }

    check_layout!(i64, i32, (0..24).map(|i| (i as i64) - 12).collect::<Vec<_>>());
    check_layout!(f64, f64, (0..24).map(|i| (i as f64) * 0.5 - 6.0).collect::<Vec<_>>());
    check_layout!(
        c64,
        num::Complex<f32>,
        (0..24).map(|i| c64::new((i % 7) as f64 - 3.0, (i % 5) as f64 - 2.0)).collect::<Vec<_>>()
    );
}

macro_rules! integer_scan_oracle {
    ($name:ident, $t:ty) => {
        fn $name(values: &[$t], prod: bool, initial: bool) -> Vec<$t> {
            let mut acc = if prod { 1 as $t } else { 0 as $t };
            let mut out = Vec::with_capacity(values.len() + usize::from(initial));
            if initial {
                out.push(acc);
            }
            for &value in values {
                acc = if prod { acc.wrapping_mul(value) } else { acc.wrapping_add(value) };
                out.push(acc);
            }
            out
        }
    };
}

integer_scan_oracle!(scan_oracle_i8, i8);
integer_scan_oracle!(scan_oracle_u8, u8);
integer_scan_oracle!(scan_oracle_i16, i16);
integer_scan_oracle!(scan_oracle_u16, u16);
integer_scan_oracle!(scan_oracle_i32, i32);
integer_scan_oracle!(scan_oracle_u32, u32);
integer_scan_oracle!(scan_oracle_i64, i64);
integer_scan_oracle!(scan_oracle_u64, u64);
integer_scan_oracle!(scan_oracle_isize, isize);
integer_scan_oracle!(scan_oracle_usize, usize);

#[test]
fn integer_scan_wrapping_at_chunk_boundaries() {
    require_device!();
    let d = DeviceCuda::new(0);
    let n = 600usize;

    macro_rules! check_plain {
        ($t:ty, $oracle:ident, $signed:literal) => {{
            let mut sum = vec![1 as $t; n];
            let mut prod = vec![1 as $t; n];
            for &idx in &[255, 256, 511, 512] {
                sum[idx] = <$t>::MAX;
            }
            if $signed {
                prod[255] = <$t>::MIN;
                prod[256] = (1 as $t).wrapping_neg();
            } else {
                prod[255] = 2;
                prod[256] = <$t>::MAX;
            }
            prod[511] = 2;
            prod[512] = <$t>::MAX;
            let a = rt::asarray((sum.clone(), &d));
            let p = rt::asarray((prod.clone(), &d));
            for initial in [false, true] {
                assert_eq!(a.cumulative_sum((0, initial)).to_vec(), $oracle(&sum, false, initial), stringify!($t));
                assert_eq!(p.cumulative_prod((0, initial)).to_vec(), $oracle(&prod, true, initial), stringify!($t));
            }
        }};
    }

    macro_rules! check_dtype {
        ($in:ty, $out:ty, $oracle:ident, $signed:literal) => {{
            let mut sum = vec![1 as $in; n];
            let mut prod = vec![1 as $in; n];
            for &idx in &[255, 256, 511, 512] {
                sum[idx] = <$out>::MAX as $in;
            }
            sum[513] = (<$out>::MAX as u64).wrapping_add(1) as $in;
            if $signed {
                prod[255] = <$out>::MIN as $in;
                prod[256] = (1 as $in).wrapping_neg();
            } else {
                prod[255] = 2;
                prod[256] = <$out>::MAX as $in;
            }
            prod[511] = 2;
            prod[512] = <$out>::MAX as $in;
            prod[513] = (<$out>::MAX as u64).wrapping_add(1) as $in;
            let cast_sum: Vec<$out> = sum.iter().map(|&v| v as $out).collect();
            let cast_prod: Vec<$out> = prod.iter().map(|&v| v as $out).collect();
            let a = rt::asarray((sum, &d));
            let p = rt::asarray((prod, &d));
            for initial in [false, true] {
                assert_eq!(
                    a.cumulative_sum_with_dtype::<$out>((0, initial)).to_vec(),
                    $oracle(&cast_sum, false, initial),
                    "{} -> {}",
                    stringify!($in),
                    stringify!($out)
                );
                assert_eq!(
                    p.cumulative_prod_with_dtype::<$out>((0, initial)).to_vec(),
                    $oracle(&cast_prod, true, initial),
                    "{} -> {}",
                    stringify!($in),
                    stringify!($out)
                );
            }
        }};
    }

    check_plain!(i8, scan_oracle_i8, true);
    check_plain!(i16, scan_oracle_i16, true);
    check_plain!(i32, scan_oracle_i32, true);
    check_plain!(i64, scan_oracle_i64, true);
    check_plain!(isize, scan_oracle_isize, true);
    check_plain!(u8, scan_oracle_u8, false);
    check_plain!(u16, scan_oracle_u16, false);
    check_plain!(u32, scan_oracle_u32, false);
    check_plain!(u64, scan_oracle_u64, false);
    check_plain!(usize, scan_oracle_usize, false);

    check_dtype!(i16, i8, scan_oracle_i8, true);
    check_dtype!(i32, i16, scan_oracle_i16, true);
    check_dtype!(i64, i32, scan_oracle_i32, true);
    check_dtype!(i64, i64, scan_oracle_i64, true);
    check_dtype!(i64, isize, scan_oracle_isize, true);
    check_dtype!(u16, u8, scan_oracle_u8, false);
    check_dtype!(u32, u16, scan_oracle_u16, false);
    check_dtype!(u64, u32, scan_oracle_u32, false);
    check_dtype!(u64, u64, scan_oracle_u64, false);
    check_dtype!(u64, usize, scan_oracle_usize, false);
}

#[test]
fn cumulative_float_scan_uses_condition_scaled_tolerance() {
    require_device!();
    let d = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();
    let mut values = vec![1.0f64; 600];
    for (i, value) in values.iter_mut().enumerate() {
        *value = match i % 4 {
            0 => 1.0e16,
            1 => 1.0,
            2 => -1.0e16,
            _ => -1.0,
        };
    }
    let a_cpu = rt::asarray((values.clone(), &cpu));
    let a = rt::asarray((values, &d));
    let want = a_cpu.cumulative_sum(0).to_vec();
    let got = a.cumulative_sum(0).to_vec();
    assert_eq!(got.len(), want.len());
    let mut sum_abs = 0.0;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        sum_abs += a_cpu.i((i,)).to_scalar().abs();
        let condition = sum_abs / w.abs().max(1.0);
        let bound = 256.0 * f64::EPSILON * condition * w.abs().max(1.0);
        assert!((g - w).abs() <= bound, "prefix {i}: got {g}, want {w}, condition-scaled bound {bound}");
    }
}

unsafe extern "C" fn hold_dtype_stream(arg: *mut std::ffi::c_void) {
    let flag = unsafe { &*(arg as *const std::sync::atomic::AtomicBool) };
    while !flag.load(std::sync::atomic::Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

struct DtypeStreamRelease<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for DtypeStreamRelease<'_> {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

fn hold_dtype_stream_until_release<'a>(
    device: &DeviceCuda,
    flag: &'a std::sync::atomic::AtomicBool,
) -> DtypeStreamRelease<'a> {
    unsafe {
        #[cfg(not(rstsr_hip))]
        crate::backend::cudarc::driver::result::stream::launch_host_function(
            device.stream().inner().cu_stream(),
            hold_dtype_stream,
            flag as *const _ as *mut std::ffi::c_void,
        )
        .unwrap();
        #[cfg(rstsr_hip)]
        hiprc::hip::sys::hipLaunchHostFunc(
            device.stream().inner().cu_stream(),
            Some(hold_dtype_stream),
            flag as *const _ as *mut std::ffi::c_void,
        )
        .result()
        .unwrap();
    }
    DtypeStreamRelease(flag)
}

#[test]
fn mixed_reduce_dtype_orders_foreign_stream_pending_producer() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));

    let warm = rt::asarray((vec![1i32, 2, 3], &d2));
    assert_eq!(warm.sum_with_dtype::<i64>(()).to_scalar(), 6);
    d2.synchronize();

    let mut a = rt::asarray((vec![1i32, 2, 3], &d1));
    let fresh = rt::asarray((vec![10i32, 20, 30], &d1));
    let a_ptr = a.storage().raw().device_ptr() as u64;
    let fresh_ptr = fresh.storage().raw().device_ptr() as u64;
    d1.synchronize();
    let flag = Box::new(std::sync::atomic::AtomicBool::new(false));
    let release = hold_dtype_stream_until_release(&d1, &flag);
    unsafe {
        crate::backend::cudarc::driver::result::memcpy_dtod_async(
            a_ptr,
            fresh_ptr,
            12,
            d1.stream().inner().cu_stream(),
        )
        .unwrap();
    }

    a.device_mut().set_stream(d2.stream().clone());
    let result = a.sum_with_dtype::<i64>(());
    let probe = d1.ordinal_obj().context().new_event(None).unwrap();
    probe.record(d2.stream().inner()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    while !probe.try_is_complete().unwrap() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let ran_before_release = probe.try_is_complete().unwrap();
    drop(release);
    d1.synchronize();
    d2.synchronize();
    assert!(!ran_before_release, "mixed reduction ran before the foreign input producer");
    assert_eq!(result.to_scalar(), 60i64);
}

#[test]
fn mixed_scan_dtype_orders_foreign_stream_pending_producer() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));

    let warm = rt::asarray((vec![1i32, 2, 3], &d2));
    assert_eq!(warm.cumulative_sum_with_dtype::<i64>(0).to_vec(), vec![1i64, 3, 6]);
    d2.synchronize();

    let mut a = rt::asarray((vec![1i32, 2, 3], &d1));
    let fresh = rt::asarray((vec![10i32, 20, 30], &d1));
    let a_ptr = a.storage().raw().device_ptr() as u64;
    let fresh_ptr = fresh.storage().raw().device_ptr() as u64;
    d1.synchronize();
    let flag = Box::new(std::sync::atomic::AtomicBool::new(false));
    let release = hold_dtype_stream_until_release(&d1, &flag);
    unsafe {
        crate::backend::cudarc::driver::result::memcpy_dtod_async(
            a_ptr,
            fresh_ptr,
            12,
            d1.stream().inner().cu_stream(),
        )
        .unwrap();
    }

    a.device_mut().set_stream(d2.stream().clone());
    let result = a.cumulative_sum_with_dtype::<i64>(0);
    let probe = d1.ordinal_obj().context().new_event(None).unwrap();
    probe.record(d2.stream().inner()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    while !probe.try_is_complete().unwrap() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let ran_before_release = probe.try_is_complete().unwrap();
    drop(release);
    d1.synchronize();
    d2.synchronize();
    assert!(!ran_before_release, "mixed scan ran before the foreign input producer");
    assert_eq!(result.to_vec(), vec![10i64, 30, 60]);
}

/* #endregion */

/* #region owned binary operands (consume traits) */

/// `a + b` on **owned** tensors — the `OpLConsume*`/`OpRConsume*` family.
///
/// These had no CUDA impls at all, and nothing caught it: `&a + &b` goes through the out-of-place
/// traits and worked, so every existing test passed while the most natural expression in the crate
/// failed to compile. The census missed it too, because the CPU device declares these traits
/// through `#[duplicate_item]`, which hides both sides from a scan for `impl … for
/// DeviceCpuSerial`.
///
/// The two directions are separate impls because they are not symmetric: the left-consuming form
/// writes `a = a op b` (destination is the first operand) and the right-consuming form writes
/// `b = a op b` (destination is the second). `sub` and `div` are the ones that expose a swap.
#[test]
fn owned_binary_operands_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let (m, n) = (5usize, 6usize);
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * n, 161), &dcpu)).into_shape([m, n]);
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * n, 162), &dcpu)).into_shape([m, n]);
    let (a, b) = (a_cpu.to_device(&d), b_cpu.to_device(&d));

    // left-consuming, commutative
    assert_eq!(host_nd(&(a.clone() + b.clone())), host_nd(&(a_cpu.clone() + b_cpu.clone())), "owned a + b");
    // left-consuming, non-commutative: a swapped operand order would show here and nowhere else
    assert_eq!(host_nd(&(a.clone() - b.clone())), host_nd(&(a_cpu.clone() - b_cpu.clone())), "owned a - b");
    // right-consuming: the scalar is the left operand, the tensor the destination
    assert_eq!(host_nd(&(2.0 - a.clone())), host_nd(&(2.0 - a_cpu.clone())), "owned 2.0 - a");
    assert_eq!(host_nd(&(3.0 * b.clone())), host_nd(&(3.0 * b_cpu.clone())), "owned 3.0 * b");
    // and the borrowed forms must still work — they are a different trait, and the new impls must
    // not have shadowed them
    assert_eq!(host_nd(&(&a * &b)), host_nd(&(&a_cpu * &b_cpu)), "borrowed a * b");
}

/* #endregion */

/* #region index_select + index_put */

/// `index_select` and `index_put`: one axis addressed indirectly, everything else copied.
///
/// The fixtures are chosen so that each part of the addressing is load-bearing:
///
/// - axis 1 and axis 0 of a 2-D array (different strides, different position in the index order);
/// - a **middle** axis of a 3-D array, where the indirect axis is neither first nor last;
/// - a transposed input, indexed along both its fast and its slow axis;
/// - a repeated index for the select — legal, and the CPU does it too;
/// - duplicate indices for the put — the last occurrence wins, as on the CPU;
/// - an in-place put, which must leave every unselected element untouched.
#[test]
fn index_select_and_put_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let (m, n) = (5usize, 6usize);
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * n, 151), &dcpu)).into_shape([m, n]);
    let a = a_cpu.to_device(&d);

    // (1) along the inner axis, with a repeat and an out-of-order pick
    let idx = vec![2isize, 0, 2, 5];
    assert_eq!(
        host_nd(&rt::index_select(&a, 1, idx.clone())),
        host_nd(&rt::index_select(&a_cpu, 1, idx.clone())),
        "index_select axis 1 (repeat + reorder)"
    );

    // (2) along the outer axis
    let idx0 = vec![4isize, 1];
    assert_eq!(
        host_nd(&rt::index_select(&a, 0, idx0.clone())),
        host_nd(&rt::index_select(&a_cpu, 0, idx0.clone())),
        "index_select axis 0"
    );

    // (3) middle axis of a 3-D array
    let b_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(2 * 3 * 4, 152), &dcpu)).into_shape([2, 3, 4]);
    let b = b_cpu.to_device(&d);
    assert_eq!(
        host_nd(&rt::index_select(&b, 1, vec![2isize, 0])),
        host_nd(&rt::index_select(&b_cpu, 1, vec![2isize, 0])),
        "index_select, middle axis of a 3-D array"
    );

    // (4) a transposed source, indexed both ways. `t = aᵀ` has shape [n, m] and strides [1, n], so
    // axis 0 is the fast one and axis 1 the slow one: the two calls below are the two possible
    // orientations of an indirect axis over the same data.
    let t_cpu = a_cpu.swapaxes(0, 1);
    let t = t_cpu.to_device(&d);
    assert_eq!(t.layout().stride(), &[1isize, n as isize], "fixture: t = aᵀ");
    assert_eq!(
        host_nd(&rt::index_select(&t, 0, vec![5isize, 0, 3])),
        host_nd(&rt::index_select(&t_cpu, 0, vec![5isize, 0, 3])),
        "index_select on a transposed view, indirect axis contiguous"
    );
    assert_eq!(
        host_nd(&rt::index_select(&t, 1, vec![4isize, 1])),
        host_nd(&rt::index_select(&t_cpu, 1, vec![4isize, 1])),
        "index_select on a transposed view, indirect axis strided"
    );

    // (5) put: in place, and every unselected row must survive
    let put_idx = vec![1isize, 4, 0];
    let v_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * 3, 153), &dcpu)).into_shape([m, 3]);
    let v = v_cpu.to_device(&d);
    let mut want = a_cpu.clone();
    rt::index_put(&mut want, 1, put_idx.clone(), &v_cpu);
    let mut got = a_cpu.to_device(&d);
    rt::index_put(&mut got, 1, put_idx.clone(), &v);
    assert_eq!(host_nd(&got), host_nd(&want), "index_put axis 1");

    // (6) put along axis 0 of the contiguous array ...
    let v0_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(2 * n, 154), &dcpu)).into_shape([2, n]);
    let v0 = v0_cpu.to_device(&d);
    let mut want0 = a_cpu.clone();
    rt::index_put(&mut want0, 0, vec![3isize, 0], &v0_cpu);
    let mut got0 = a_cpu.to_device(&d);
    rt::index_put(&mut got0, 0, vec![3isize, 0], &v0);
    assert_eq!(host_nd(&got0), host_nd(&want0), "index_put axis 0");

    // (6b) ... and one where the destination is itself a strided view, so every write offset comes
    // from the view's strides instead of from a contiguous row. The previous fixture claimed this
    // coverage and did not have it: `a` is C-contiguous, so the destination was contiguous too.
    let v1_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(6 * 2, 156), &dcpu)).into_shape([6, 2]);
    let v1 = v1_cpu.to_device(&d);
    // `to_owned` gathers the visible elements, so the reference is contiguous — the *values* are
    // what is being compared, and the device side is the one that must cope with the view's
    // strides.
    let mut want_t = t_cpu.to_owned();
    rt::index_put(&mut want_t, 1, vec![4isize, 1], &v1_cpu);
    let mut got_t = t_cpu.to_device(&d);
    rt::index_put(&mut got_t, 1, vec![4isize, 1], &v1);
    assert_eq!(host_nd(&got_t), host_nd(&want_t), "index_put into a strided destination");

    // (7) duplicates on a put: the last occurrence in `indices` wins, matching the CPU
    let mut dup = a_cpu.to_device(&d);
    let v2_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * 2, 155), &dcpu)).into_shape([m, 2]);
    let v2 = v2_cpu.to_device(&d);
    let mut want_dup = a_cpu.clone();
    rt::index_put(&mut want_dup, 1, vec![2isize, 2], &v2_cpu);
    rt::index_put(&mut dup, 1, vec![2isize, 2], &v2);
    assert_eq!(host_nd(&dup), host_nd(&want_dup), "index_put duplicate last-wins");

    // Range and shape errors still leave the destination untouched.
    let before_dup = host_nd(&dup);
    let bad_idx = rt::index_put_f(&mut dup, 1, vec![2isize, n as isize], &v2);
    assert!(
        matches!(bad_idx.unwrap_err().inner, rstsr_core::prelude_dev::RSTSRError::IndexError(_)),
        "out-of-range index must be an IndexError"
    );
    assert_eq!(host_nd(&dup), before_dup, "range error must not write");
    let bad_val_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * 3, 157), &dcpu)).into_shape([m, 3]);
    let bad_val = bad_val_cpu.to_device(&d);
    let bad_shape = rt::index_put_f(&mut dup, 1, vec![2isize, 2], &bad_val);
    assert!(
        matches!(bad_shape.unwrap_err().inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_)),
        "value shape mismatch must be an InvalidLayout"
    );
    assert_eq!(host_nd(&dup), before_dup, "shape error must not write");
}

/* #endregion */

/* #region foreign-stream read lifetime */

#[test]
fn foreign_stream_temporary_kernel_input_ordered() {
    require_device!();
    // 2026-10-25 repro: a temporary allocated on S2 is consumed by a kernel
    // on S0 and freed (with immediate pool reuse on S2) while the kernel is
    // still pending. The launch-time read event must order the S2 free
    // behind the S0 kernel; pre-fix this corrupted the output intermittently.
    let dev_s0 = DeviceCuda::new(0);
    let dev_s2 = DeviceCuda::new_stream_with_ordinal(0);
    let n = 1 << 22;
    let a = rt::asarray(((0..n).map(|i| i as f64).collect::<Vec<_>>(), &dev_s0));
    // bitwise reference computed on-device with the same kernels, no frees
    let tmp_ref = rt::arange((0.0f64, n as f64, 1.0, &dev_s0));
    let mut expected = rt::add(&a, &tmp_ref);
    for _ in 0..6 {
        expected = rt::sin(&expected);
    }
    let expected = host_vec1(&expected);
    // No syncs inside the loop: the S2 fill/copy work and the churn reusing the
    // freed block run while the S0 kernel is still pending — the window the
    // read event must close.
    let outs: Vec<_> = (0..20)
        .map(|_| {
            // inline temporary: allocated and written on S2, read by a long
            // S0 kernel chain, dropped (free on S2) at statement end; the
            // short S2 churn re-allocates the block and rewrites it while
            // the S0 chain is still running
            let tmp = rt::arange((0.0f64, n as f64, 1.0, &dev_s2));
            let mut out = rt::add(&a, &tmp);
            drop(tmp);
            for _ in 0..6 {
                out = rt::sin(&out);
            }
            let _churn = rt::add(&a, &rt::arange((0.0f64, n as f64, 1.0, &dev_s2)));
            out
        })
        .collect();
    for out in &outs {
        assert_eq!(host_vec1(out), expected);
    }
    dev_s0.synchronize();
    dev_s2.synchronize();
}

/// K-order output, cross-block split, and rank-3 keep axes, checked against the CPU.
///
/// The split path is only reachable above the gate (`n_contract >= 1024`, work `>= 2^20`), which
/// the earlier fixtures deliberately stay below; this test crosses it for every family.
#[test]
fn reduce_korder_split_and_layout_vs_cpu() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let n = 4096usize;
    let a_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(n * n, 11), &dcpu)).into_shape([n, n]);
    let a = a_cpu.to_device(&d);

    // Full reductions: one output, split over the contracted run.
    assert_eq!(a.sum(), a_cpu.sum(), "full sum (split)");
    assert_eq!(a.argmax(), a_cpu.argmax(), "full argmax (split)");
    assert_close(&[a.mean()], &[a_cpu.mean()], "full mean (split)");
    assert_close(&[a.var()], &[a_cpu.var()], "full var (split)");
    assert_close(&[a.std()], &[a_cpu.std()], "full std (split)");
    assert_close(&[a.l2_norm()], &[a_cpu.l2_norm()], "full l2 (split)");

    // Axis 0 on a square matrix: thousands of outputs, each split over 4096 elements.
    assert_eq!(host_nd(&a.sum_axes(0)), host_nd(&a_cpu.sum_axes(0)), "sum axis 0 (split)");
    assert_close(&host_nd(&rt::var_axes(&a, 0)), &host_nd(&rt::var_axes(&a_cpu, 0)), "var axis 0 (split)");
    assert_eq!(host_nd(&rt::argmax_axes(&a, 0)), host_nd(&rt::argmax_axes(&a_cpu, 0)), "argmax axis 0 (split)");
    assert_eq!(
        rt::var_axes(&a, 1).layout().stride(),
        rt::var_axes(&a_cpu, 1).layout().stride(),
        "var axis 1: output stride"
    );

    // The output buffer must be the CPU's K-order layout, not merely the same values.
    for axis in [0isize, 1] {
        assert_eq!(
            a.sum_axes(axis).layout().stride(),
            a_cpu.sum_axes(axis).layout().stride(),
            "sum axis {axis}: output stride"
        );
    }

    // Predicates go through the `bool` partial buffer.
    let b = rt::lt(&a, 0.0);
    let b_cpu = rt::lt(&a_cpu, 0.0);
    assert_eq!(b.any(), b_cpu.any(), "any (split)");
    assert_eq!(b.all(), b_cpu.all(), "all (split)");
    assert_eq!(b.sum(), b_cpu.sum(), "count over bool (split)");

    // Rank-3, C and F: the middle axis is the one the old plan refused, and the keep part is the
    // unit axis on one side and the outer axis on the other.
    let shape = [64usize, 32, 16];
    let c_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(64 * 32 * 16, 12), &dcpu)).into_shape(shape);
    let c = c_cpu.to_device(&d);
    for axis in [0isize, 1, 2] {
        let got = c.sum_axes(axis);
        let want = c_cpu.sum_axes(axis);
        assert_eq!(host_nd(&got), host_nd(&want), "rank-3 C sum axis {axis}");
        assert_eq!(got.layout().stride(), want.layout().stride(), "rank-3 C axis {axis}: output stride");
        assert_eq!(
            rt::argmax_axes(&c, axis).layout().stride(),
            rt::argmax_axes(&c_cpu, axis).layout().stride(),
            "rank-3 C argmax axis {axis}: output stride"
        );
    }

    let f_cpu = c_cpu.t();
    let f = f_cpu.to_device(&d);
    for axis in [0isize, 1, 2] {
        let got = f.sum_axes(axis);
        let want = f_cpu.sum_axes(axis);
        assert_eq!(host_nd(&got), host_nd(&want), "rank-3 F sum axis {axis}");
        assert_eq!(got.layout().stride(), want.layout().stride(), "rank-3 F axis {axis}: output stride");
    }

    // `keepdims` only inserts size-1 axes; the underlying K-order strides must still match.
    let got = c.sum_with_args((1isize, true));
    let want = c_cpu.sum_with_args((1isize, true));
    assert_eq!(host_nd(&got), host_nd(&want), "rank-3 keepdims sum");
    assert_eq!(got.layout().stride(), want.layout().stride(), "rank-3 keepdims strides");

    // f32 instantiation of the same split path (partials and the combine are typed).
    let m = 2048usize;
    let f32_vals: Vec<f32> = exact_data(m * m, 14).into_iter().map(|v| v as f32).collect();
    let af_cpu: Tensor<f32, DeviceCpuSerial, _> = rt::asarray((f32_vals, &dcpu)).into_shape([m, m]);
    let af = af_cpu.to_device(&d);
    let (g, w) = (af.sum() as f64, af_cpu.sum() as f64);
    assert!(((g - w) / w).abs() < 1e-5, "f32 full sum (split): {g} vs {w}");
    let (gm, wm) = (af.mean() as f64, af_cpu.mean() as f64);
    assert!((gm - wm).abs() < 1e-6, "f32 full mean (split): {gm} vs {wm}");
    let (gv, wv) = (af.var() as f64, af_cpu.var() as f64);
    assert!((gv - wv).abs() < 1e-4 + 1e-4 * wv.abs(), "f32 full var (split): {gv} vs {wv}");

    // A split whose last chunk is shorter than the others: 100000 / 512 is not integral.
    let odd_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(100_000 * 32, 13), &dcpu)).into_shape([100_000, 32]);
    let odd = odd_cpu.to_device(&d);
    assert_eq!(host_nd(&odd.sum_axes(0)), host_nd(&odd_cpu.sum_axes(0)), "sum axis 0 (ragged split)");
    assert_eq!(
        host_nd(&rt::argmax_axes(&odd, 0)),
        host_nd(&rt::argmax_axes(&odd_cpu, 0)),
        "argmax axis 0 (ragged split)"
    );
    assert_close(&host_nd(&rt::var_axes(&odd, 0)), &host_nd(&rt::var_axes(&odd_cpu, 0)), "var axis 0 (ragged split)");

    // Broadcast contracted axis: stride 0, so every lane reads the same address.
    let base_cpu: Tensor<f64, DeviceCpuSerial, _> = rt::arange((1.0f64, 4.0, 1.0, &dcpu));
    let base = base_cpu.to_device(&d);
    let bc_cpu = rt::broadcast_to(&base_cpu, vec![4usize, 3]);
    let bc = rt::broadcast_to(&base, vec![4usize, 3]);
    assert_eq!(host_nd(&bc.sum_axes(0)), host_nd(&bc_cpu.sum_axes(0)), "sum over a broadcast contracted axis");
    assert_eq!(host_nd(&bc.sum_axes(1)), host_nd(&bc_cpu.sum_axes(1)), "sum with a broadcast keep axis");

    // Stride-2 view: neither side is unit-stride, which the old plan refused. The contracted axis
    // is the cheaper side (2 elements per sector against 4), so the lanes sit on it and the run
    // splits 8 ways.
    let wide_cpu: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((exact_data(512 * 4096 * 2, 15), &dcpu)).into_shape([512, 4096, 2]);
    let wide = wide_cpu.to_device(&d);
    let (v_cpu, v) = (wide_cpu.i((.., .., 0)), wide.i((.., .., 0)));
    assert_eq!(v.layout().stride(), &[8192isize, 2], "fixture: stride-2 view");
    let (g, w) = (v.sum_axes(1), v_cpu.sum_axes(1));
    assert_eq!(host_nd(&g), host_nd(&w), "sum over a stride-2 contracted axis");
    assert_eq!(g.layout().stride(), w.layout().stride(), "stride-2 output stride");
    assert_close(&host_nd(&rt::var_axes(&v, 1)), &host_nd(&rt::var_axes(&v_cpu, 1)), "var over a stride-2 axis");
}

/* #endregion */

/* #region generic cross parity */

fn ordered_devices(order: FlagOrder) -> (DeviceCuda, DeviceCpuSerial) {
    let mut d = DeviceCuda::new(0);
    d.set_default_order(order);
    let mut dcpu = DeviceCpuSerial::default();
    dcpu.set_default_order(order);
    (d, dcpu)
}

fn raw_mut_uninit<T: CudaDType>(t: &mut Tensor<T, DeviceCuda, IxD>) -> &mut CudaBuffer<MaybeUninit<T>> {
    // SAFETY: layout-identical MaybeUninit transmute (crate invariant)
    unsafe { &mut *(t.raw_mut() as *mut CudaBuffer<T> as *mut CudaBuffer<MaybeUninit<T>>) }
}

fn cross_ramp_f64(n: usize, shift: f64) -> Vec<f64> {
    (0..n).map(|i| ((i % 7) as f64) - 3.0 + shift).collect()
}
fn cross_ramp_f32(n: usize, shift: f32) -> Vec<f32> {
    (0..n).map(|i| ((i % 7) as f32) - 3.0 + shift).collect()
}
fn cross_ramp_i32(n: usize, shift: i32) -> Vec<i32> {
    (0..n).map(|i| ((i % 7) as i32) - 3 + shift).collect()
}
fn cross_ramp_c64(n: usize, shift: f64) -> Vec<c64> {
    (0..n).map(|i| Complex::new(((i % 5) as f64) - 2.0 + shift, ((i % 3) as f64) - 1.0)).collect()
}

macro_rules! cross_generic_dtype {
    ($order:expr, $ty:ty, $a:expr, $b:expr, $label:expr) => {{
        let (d, dcpu) = ordered_devices($order);
        let ad: Vec<$ty> = $a;
        let bd: Vec<$ty> = $b;
        let a_base = rt::asarray((ad.clone(), &d)).into_shape([2, 2, 2, 2, 2, 3]);
        let b_base = rt::asarray((bd.clone(), &d)).into_shape([2, 2, 2, 2, 2, 3]);
        let a_perm = a_base.transpose([1, 0, 3, 2, 5, 4]);
        let b_perm = b_base.transpose([1, 0, 3, 2, 5, 4]);
        let a_neg = a_perm.flip([0, 4]);
        let b_neg = b_perm.flip([1, 4]);
        let a_base_c = rt::asarray((ad, &dcpu)).into_shape([2, 2, 2, 2, 2, 3]);
        let b_base_c = rt::asarray((bd, &dcpu)).into_shape([2, 2, 2, 2, 2, 3]);
        let a_perm_c = a_base_c.transpose([1, 0, 3, 2, 5, 4]);
        let b_perm_c = b_base_c.transpose([1, 0, 3, 2, 5, 4]);
        let a_neg_c = a_perm_c.flip([0, 4]);
        let b_neg_c = b_perm_c.flip([1, 4]);
        assert_eq!(a_neg.shape(), &[2, 2, 2, 2, 3, 2], "{}: probe shape", $label);
        assert_eq!(a_neg.layout().stride(), a_neg_c.layout().stride(), "{}: probe strides parity", $label);
        assert!(a_neg.layout().stride().iter().any(|&s| s < 0), "{}: probe has a negative axis", $label);
        assert_eq!(
            host_nd(&rt::cross(&a_perm, &b_perm, 4)),
            host_nd(&rt::cross(&a_perm_c, &b_perm_c, 4)),
            "{} permuted",
            $label
        );
        assert_eq!(
            host_nd(&rt::cross(&a_neg, &b_neg, 4)),
            host_nd(&rt::cross(&a_neg_c, &b_neg_c, 4)),
            "{} flipped",
            $label
        );
    }};
}

/// Generic cross: the rank-6 permuted/flipped probes take the dedicated
/// rank-generic fallback for `f64`, `f32`, `i32` and `c64` in both orders.
#[test]
fn cross_generic_rank6_vs_cpu() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        cross_generic_dtype!(order, f64, cross_ramp_f64(96, 0.0), cross_ramp_f64(96, 0.5), "f64");
        cross_generic_dtype!(order, f32, cross_ramp_f32(96, 0.0), cross_ramp_f32(96, 0.25), "f32");
        cross_generic_dtype!(order, i32, cross_ramp_i32(96, 0), cross_ramp_i32(96, 1), "i32");
        cross_generic_dtype!(order, c64, cross_ramp_c64(96, 0.0), cross_ramp_c64(96, 0.5), "c64");
    }
}

/// The rank-generic cross path on a genuine multi-block launch: base
/// `[18, 2, 2, 2, 2, 3]` (864 elements) permuted and flipped gives output
/// `[2, 18, 2, 2, 3, 2]`; collapsing the size-3 cross axis leaves `n = 288`,
/// so the launch uses `ceil(288 / 256) = 2` blocks.
#[test]
fn cross_generic_multi_block_vs_cpu() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let (d, dcpu) = ordered_devices(order);
        let base_shape = [18usize, 2, 2, 2, 2, 3];
        let a_base: Tensor<f64, _, _> = rt::asarray((cross_ramp_f64(864, 3.0), &d)).into_shape(base_shape.to_vec());
        let b_base: Tensor<f64, _, _> = rt::asarray((cross_ramp_f64(864, 5.0), &d)).into_shape(base_shape.to_vec());
        let a_base_c: Tensor<f64, DeviceCpuSerial, _> =
            rt::asarray((cross_ramp_f64(864, 3.0), &dcpu)).into_shape(base_shape.to_vec());
        let b_base_c: Tensor<f64, DeviceCpuSerial, _> =
            rt::asarray((cross_ramp_f64(864, 5.0), &dcpu)).into_shape(base_shape.to_vec());

        let a_v = a_base.view();
        let a_t = a_v.transpose([1, 0, 3, 2, 5, 4]);
        let a = a_t.flip([0, 4]);
        let b_v = b_base.view();
        let b_t = b_v.transpose([1, 0, 3, 2, 5, 4]);
        let b = b_t.flip([0, 4]);
        let a_cv = a_base_c.view();
        let a_ct = a_cv.transpose([1, 0, 3, 2, 5, 4]);
        let a_c = a_ct.flip([0, 4]);
        let b_cv = b_base_c.view();
        let b_ct = b_cv.transpose([1, 0, 3, 2, 5, 4]);
        let b_c = b_ct.flip([0, 4]);
        assert_eq!(a.shape(), &[2, 18, 2, 2, 3, 2], "multi-block fixture shape");
        assert!(a.layout().stride().iter().any(|&s| s < 0), "multi-block fixture is flipped");

        let got = host_nd(&rt::cross(&a, &b, 4));
        let want = host_nd(&rt::cross(&a_c, &b_c, 4));
        assert_eq!(got, want, "rank-6 generic cross multi-block ({order:?})");
    }
}

/// Negative-stride planned coverage plus an offset rank-6 Generic case:
/// after collapsing the size-3 cross axis, a rank-5 layout has four levels and
/// stays on the planned kernel, while the rank-6 offset layout needs five.
#[test]
fn cross_planned_negative_and_generic_offset_vs_cpu() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let (d, dcpu) = ordered_devices(order);

        // Rank-5 planned: slice axis 0 (offset > 0), permute, flip batch axis 0 and cross axis 2.
        let av = cross_ramp_f64(96, 0.0);
        let bv = cross_ramp_f64(96, 0.5);
        let a_base = rt::asarray((av.clone(), &d)).into_shape([2, 2, 2, 2, 2, 3]);
        let b_base = rt::asarray((bv.clone(), &d)).into_shape([2, 2, 2, 2, 2, 3]);
        let a_slice = a_base.i(1);
        let b_slice = b_base.i(1);
        let a_perm = a_slice.transpose([3, 1, 4, 0, 2]);
        let b_perm = b_slice.transpose([3, 1, 4, 0, 2]);
        let a_neg = a_perm.flip([0, 2]);
        let b_neg = b_perm.flip([1, 2]);
        let a_base_c = rt::asarray((av, &dcpu)).into_shape([2, 2, 2, 2, 2, 3]);
        let b_base_c = rt::asarray((bv, &dcpu)).into_shape([2, 2, 2, 2, 2, 3]);
        let a_slice_c = a_base_c.i(1);
        let b_slice_c = b_base_c.i(1);
        let a_perm_c = a_slice_c.transpose([3, 1, 4, 0, 2]);
        let b_perm_c = b_slice_c.transpose([3, 1, 4, 0, 2]);
        let a_neg_c = a_perm_c.flip([0, 2]);
        let b_neg_c = b_perm_c.flip([1, 2]);
        assert_eq!(a_neg.shape(), &[2, 2, 3, 2, 2], "rank-5 planned fixture shape");
        assert_eq!(a_neg.layout().stride(), a_neg_c.layout().stride(), "rank-5 planned fixture strides parity");
        assert!(a_neg.layout().stride().iter().any(|&s| s < 0), "rank-5 planned fixture has a negative axis");
        assert_eq!(a_neg.layout().offset(), a_neg_c.layout().offset(), "rank-5 planned fixture offset parity");
        assert!(a_neg.layout().offset() > 0, "rank-5 planned fixture carries an offset");
        assert_eq!(
            host_nd(&rt::cross(&a_neg, &b_neg, 2)),
            host_nd(&rt::cross(&a_neg_c, &b_neg_c, 2)),
            "rank-5 planned negative-stride cross ({order:?})"
        );

        // Rank-6 offset Generic: slice axis 0 (offset > 0), permute, flip batch and cross axes.
        let av6 = cross_ramp_f64(288, 0.0);
        let bv6 = cross_ramp_f64(288, 0.25);
        let a6_base = rt::asarray((av6.clone(), &d)).into_shape([3, 2, 2, 2, 2, 2, 3]);
        let b6_base = rt::asarray((bv6.clone(), &d)).into_shape([3, 2, 2, 2, 2, 2, 3]);
        let a6_slice = a6_base.i(1);
        let b6_slice = b6_base.i(1);
        let a6 = a6_slice.transpose([1, 0, 3, 2, 5, 4]);
        let b6 = b6_slice.transpose([1, 0, 3, 2, 5, 4]);
        let a6_neg = a6.flip([0, 4]);
        let b6_neg = b6.flip([1, 4]);
        let a6_base_c = rt::asarray((av6, &dcpu)).into_shape([3, 2, 2, 2, 2, 2, 3]);
        let b6_base_c = rt::asarray((bv6, &dcpu)).into_shape([3, 2, 2, 2, 2, 2, 3]);
        let a6_slice_c = a6_base_c.i(1);
        let b6_slice_c = b6_base_c.i(1);
        let a6_c = a6_slice_c.transpose([1, 0, 3, 2, 5, 4]);
        let b6_c = b6_slice_c.transpose([1, 0, 3, 2, 5, 4]);
        let a6_neg_c = a6_c.flip([0, 4]);
        let b6_neg_c = b6_c.flip([1, 4]);
        assert_eq!(a6_neg.layout().stride(), a6_neg_c.layout().stride(), "rank-6 offset fixture strides parity");
        assert_eq!(a6_neg.layout().offset(), a6_neg_c.layout().offset(), "rank-6 offset fixture offset parity");
        assert!(a6_neg.layout().offset() > 0, "rank-6 offset fixture carries an offset");
        assert_eq!(
            host_nd(&rt::cross(&a6_neg, &b6_neg, 4)),
            host_nd(&rt::cross(&a6_neg_c, &b6_neg_c, 4)),
            "rank-6 offset Generic cross ({order:?})"
        );
    }
}

/// Generic cross with a broadcast batch axis (extent-1 base expanded to the
/// output shape) and flipped batch/cross axes.
#[test]
fn cross_generic_broadcast_batch_vs_cpu() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let (d, dcpu) = ordered_devices(order);
        let av = cross_ramp_f64(96, 0.0);
        let bv = cross_ramp_f64(48, 0.25);
        let a_base = rt::asarray((av.clone(), &d)).into_shape([2, 2, 2, 2, 2, 3]);
        let b_base = rt::asarray((bv.clone(), &d)).into_shape([1, 2, 2, 2, 2, 3]);
        let a_perm = a_base.transpose([1, 0, 3, 2, 5, 4]);
        let b_perm = b_base.transpose([1, 0, 3, 2, 5, 4]);
        let a_neg = a_perm.flip([0, 4]);
        let b_neg = b_perm.flip([0, 4]);
        let a_base_c = rt::asarray((av, &dcpu)).into_shape([2, 2, 2, 2, 2, 3]);
        let b_base_c = rt::asarray((bv, &dcpu)).into_shape([1, 2, 2, 2, 2, 3]);
        let a_perm_c = a_base_c.transpose([1, 0, 3, 2, 5, 4]);
        let b_perm_c = b_base_c.transpose([1, 0, 3, 2, 5, 4]);
        let a_neg_c = a_perm_c.flip([0, 4]);
        let b_neg_c = b_perm_c.flip([0, 4]);
        assert_eq!(b_neg.shape(), &[2, 1, 2, 2, 3, 2], "broadcast rank-6 fixture shape");
        assert_eq!(
            host_nd(&rt::cross(&a_neg, &b_neg, 4)),
            host_nd(&rt::cross(&a_neg_c, &b_neg_c, 4)),
            "broadcast batch Generic cross ({order:?})"
        );
    }
}

/// Direct `DeviceCrossAPI` call with a Generic operand (fresh output) and the
/// empty case (no launch).
#[test]
fn cross_generic_direct_device_and_empty() {
    require_device!();
    let d = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();

    let av = cross_ramp_f64(96, 0.0);
    let bv = cross_ramp_f64(96, 0.5);
    let a_base = rt::asarray((av.clone(), &d)).into_shape([2, 2, 2, 2, 2, 3]);
    let b_base = rt::asarray((bv.clone(), &d)).into_shape([2, 2, 2, 2, 2, 3]);
    let a_perm = a_base.transpose([1, 0, 3, 2, 5, 4]);
    let b_perm = b_base.transpose([1, 0, 3, 2, 5, 4]);
    let a = a_perm.flip([0, 4]);
    let b = b_perm.flip([1, 4]);
    let a_base_c = rt::asarray((av, &dcpu)).into_shape([2, 2, 2, 2, 2, 3]);
    let b_base_c = rt::asarray((bv, &dcpu)).into_shape([2, 2, 2, 2, 2, 3]);
    let a_perm_c = a_base_c.transpose([1, 0, 3, 2, 5, 4]);
    let b_perm_c = b_base_c.transpose([1, 0, 3, 2, 5, 4]);
    let a_c = a_perm_c.flip([0, 4]);
    let b_c = b_perm_c.flip([1, 4]);
    let want = host_nd(&rt::cross(&a_c, &b_c, 4));

    let shape = a.shape().to_vec();
    let mut out: Tensor<f64, DeviceCuda, IxD> = rt::zeros((shape.clone(), &d));
    let lc = out.layout().clone();
    d.cross(raw_mut_uninit(&mut out), &lc, a.raw(), a.layout(), b.raw(), b.layout(), 4)
        .expect("direct-device generic cross");
    assert_eq!(host_nd(&out), want, "direct-device Generic cross matches CPU");

    let a_empty: Tensor<f64, DeviceCuda, IxD> = rt::zeros(([0, 3], &d));
    let b_empty: Tensor<f64, DeviceCuda, IxD> = rt::zeros(([0, 3], &d));
    let mut out_empty: Tensor<f64, DeviceCuda, IxD> = rt::zeros(([0, 3], &d));
    let lc_empty = out_empty.layout().clone();
    d.cross(
        raw_mut_uninit(&mut out_empty),
        &lc_empty,
        a_empty.raw(),
        a_empty.layout(),
        b_empty.raw(),
        b_empty.layout(),
        1,
    )
    .expect("empty direct-device cross");
    assert!(host_nd(&out_empty).is_empty(), "empty direct-device cross writes nothing");
    let got = rt::cross_f(&a_empty, &b_empty, 1).expect("empty high-level cross");
    assert_eq!(got.shape(), &[0, 3], "empty cross keeps the output shape");
    assert!(host_nd(&got).is_empty());
}

/* #endregion */
