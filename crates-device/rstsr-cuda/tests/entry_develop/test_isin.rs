//! Direct and end-to-end development tests for `isin` on CUDA and HIP.
//!
//! Public wrappers are exercised against the CPU serial oracle; direct device-trait calls cover
//! arbitrary raw layouts, rank-0/rank-1/rank-2/rank-N operands, all 17 dtypes (including half,
//! bf16 and complex), NaN/signed-zero semantics, validation order/error kinds, foreign streams
//! with pending producers, empty/huge shapes, grid-stride, sort tiers and `alloc_trace`
//! buffer counts. Shared with HIP by symlink.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::backend::dtype::CudaSortCmp;
use crate::backend::prelude_dev::*;
use half::{bf16, f16};
use num::complex::Complex;
use rstsr::prelude::*;

#[allow(non_camel_case_types)]
type c32 = Complex<f32>;
#[allow(non_camel_case_types)]
type c64 = Complex<f64>;

fn is_layout_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_))
}

fn is_out_of_range(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::ValueOutOfRange(_))
}

fn is_memory_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::MemoryError(_))
}

fn error_text(err: &rt::Error) -> String {
    format!("{err:?}")
}

/// Row-major host values of a device tensor.
fn host_logical<U: Clone + Send + Sync + 'static>(t: &Tensor<U, DeviceCuda, IxD>) -> Vec<U>
where
    DeviceCuda: DeviceAPI<U> + DeviceToCpuAPI<U> + DeviceCreationAnyAPI<U> + OpAssignArbitaryAPI<U, IxD, IxD>,
{
    crate::host_nd(t)
}

/// CPU serial oracle on 1-D logical values.
fn cpu_isin_expected<T>(x1: &[T], x2: &[T], invert: bool) -> Vec<bool>
where
    T: Clone + PartialEq + Send + Sync + 'static,
    DeviceCpuSerial: OpIsinAPI<T, IxD>
        + DeviceRawAPI<T, Raw = Vec<T>>
        + DeviceRawAPI<bool, Raw = Vec<bool>>
        + DeviceCreationAnyAPI<bool>
        + DeviceAPI<T>
        + DeviceAPI<bool>,
{
    let cpu = DeviceCpuSerial::default();
    let l1 = Layout::<IxD>::new(vec![x1.len()], vec![1], 0).unwrap();
    let l2 = Layout::<IxD>::new(vec![x2.len()], vec![1], 0).unwrap();
    let (st, lo) = cpu.isin(&x1.to_vec(), &l1, &x2.to_vec(), &l2, invert).unwrap();
    Tensor::<bool, DeviceCpuSerial, IxD>::new_f(st, lo).unwrap().to_vec()
}

/// Row-major coordinates of a contiguous logical value list.
fn visit_coords(shape: &[usize]) -> Vec<Vec<usize>> {
    let n: usize = shape.iter().product();
    let rank = shape.len();
    let mut out = Vec::with_capacity(n);
    for lin in 0..n {
        let mut coords = vec![0usize; rank];
        let mut rem = lin;
        for d in (0..rank).rev() {
            coords[d] = rem % shape[d];
            rem /= shape[d];
        }
        out.push(coords);
    }
    out
}

/// Flat raw memory holding `logical` at the addresses the explicit layout names.
fn memory_with_layout<T: Clone>(logical: &[T], shape: &[usize], strides: &[isize], offset: usize, fill: T) -> Vec<T> {
    let layout = Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), offset).unwrap();
    let (_, upper) = layout.bounds_index().unwrap();
    let mut raw = vec![fill; upper];
    for (lin, coords) in visit_coords(shape).into_iter().enumerate() {
        let mut off = offset;
        for (c, s) in coords.iter().zip(strides.iter()) {
            off = (off as isize + *c as isize * *s) as usize;
        }
        raw[off] = logical[lin].clone();
    }
    raw
}

/// Build a raw device buffer of `logical` placed at the addresses of an explicit layout; the
/// returned tensor owns the raw allocation and carries the logical layout.
fn raw_with_layout<T>(
    dev: &DeviceCuda,
    logical: &[T],
    shape: &[usize],
    strides: &[isize],
    offset: usize,
    fill: T,
) -> (Tensor<T, DeviceCuda, IxD>, Layout<IxD>)
where
    T: Clone + Send + Sync + 'static,
    DeviceCuda: DeviceAPI<T>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let memory = memory_with_layout(logical, shape, strides, offset, fill);
    let buf = rt::asarray((memory, dev));
    let layout = Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), offset).unwrap();
    (buf, layout)
}

/// Direct `isin` on raw buffers/layouts, returning the owned output tensor and layout.
fn direct_isin_raw<T>(
    dev: &DeviceCuda,
    x1: &CudaBuffer<T>,
    l1: &Layout<IxD>,
    x2: &CudaBuffer<T>,
    l2: &Layout<IxD>,
    invert: bool,
) -> Result<(Tensor<bool, DeviceCuda, IxD>, Layout<IxD>)>
where
    T: CudaSortCmp,
    DeviceCuda: OpIsinAPI<T, IxD>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<bool, Raw = CudaBuffer<bool>>
        + DeviceCreationAnyAPI<bool>
        + DeviceAPI<T>
        + DeviceAPI<bool>,
{
    let (st, lo) = dev.isin(x1, l1, x2, l2, invert)?;
    let out = Tensor::new_f(st, lo.clone())?;
    Ok((out, lo))
}

#[test]
fn test_isin_public_forms_and_orders() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let x1 = rt::tensor_from_nested!([3i32, 1, 4, 1, 5, 9], &dev);
    let x2 = rt::tensor_from_nested!([9i32, 1, 2, 1], &dev);
    let expected = vec![false, true, false, true, false, true];
    let expected_inv = expected.iter().map(|v| !*v).collect::<Vec<_>>();

    // Public function, fallible function and associated methods; invert false/true.
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), expected);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), expected_inv);
    assert_eq!(host_logical(&rt::isin_f(&x1, &x2, false).unwrap()), expected);
    assert_eq!(host_logical(&rt::isin_f(&x1, &x2, true).unwrap()), expected_inv);
    assert_eq!(host_logical(&x1.isin(&x2, false)), expected);
    assert_eq!(host_logical(&x1.isin(&x2, true)), expected_inv);
    assert_eq!(host_logical(&x1.isin_f(&x2, false).unwrap()), expected);
    assert_eq!(host_logical(&x1.isin_f(&x2, true).unwrap()), expected_inv);

    // 2-D and 3-D x1; shape-mismatched x2 (no broadcasting); output shape equals x1 shape.
    let a = rt::tensor_from_nested!([[3i32, 1, 4], [1, 5, 9]], &dev);
    let b_flat = rt::tensor_from_nested!([9i32, 1, 2, 1, 4, 7], &dev);
    let b_2d = rt::tensor_from_nested!([[9i32, 1, 2], [1, 4, 7]], &dev);
    let b_3d = rt::tensor_from_nested!([[[9i32, 1], [2, 1]], [[4, 7], [0, 3]]], &dev);
    let exp2d = vec![false, true, true, true, false, true];
    for b in [&b_flat, &b_2d] {
        let out = rt::isin(&a, b, false);
        assert_eq!(out.shape().as_slice(), &[2, 3]);
        assert_eq!(out.layout().offset(), 0);
        assert_eq!(out.layout().stride().as_slice(), &[3, 1]);
        assert_eq!(host_logical(&out), exp2d);
    }
    let a3 = rt::tensor_from_nested!([[[3i32, 1], [4, 1]], [[5, 9], [1, 0]]], &dev);
    let out3 = rt::isin(&a3, &b_3d, false);
    assert_eq!(out3.shape().as_slice(), &[2, 2, 2]);
    assert_eq!(out3.layout().offset(), 0);
    assert_eq!(out3.layout().stride().as_slice(), &[4, 2, 1]);
    assert_eq!(host_logical(&out3), vec![true, true, true, true, false, true, true, true]);

    // 0-D x1, 0-D x2, both 0-D, and scalar-indexed 0-D views with nonzero offset.
    let scalar = rt::asarray((vec![1i32], &dev)).into_shape([] as [usize; 0]);
    let out = rt::isin(&scalar, &x2, false);
    assert_eq!(out.shape().as_slice(), &[] as &[usize]);
    assert_eq!(out.layout().offset(), 0);
    assert_eq!(host_logical(&out), vec![true]);
    assert_eq!(host_logical(&rt::isin(&x1, &scalar, false)), vec![false, true, false, true, false, false]);
    assert_eq!(host_logical(&rt::isin(&scalar, &scalar, false)), vec![true]);
    assert_eq!(host_logical(&rt::isin(&scalar, &x2, true)), vec![false]);

    let base = rt::tensor_from_nested!([10i32, 20, 30, 40, 50], &dev);
    let view = base.i((3,));
    assert_eq!(view.layout().offset(), 3);
    let x2_scalar = rt::asarray((vec![30i32], &dev)).into_shape([] as [usize; 0]);
    assert_eq!(host_logical(&rt::isin(&view, &x2_scalar, false)), vec![false]);
    let x2_view = base.i((3,));
    assert_eq!(host_logical(&rt::isin(&x1, &x2_view, false)), vec![false, false, false, false, false, false]);
    assert_eq!(host_logical(&rt::isin(&view, &view, false)), vec![true]);

    // Empty shapes: output shape and zero strides/offset are preserved; x2 nonempty or empty.
    for shape in [vec![0usize], vec![0, 3], vec![3, 0], vec![0, 0], vec![2, 0, 3]] {
        let empty_x1 = rt::zeros((shape.clone(), &dev));
        let out = rt::isin(&empty_x1, &x2, false);
        assert_eq!(out.shape().as_slice(), shape.as_slice());
        assert_eq!(out.layout().offset(), 0);
        assert_eq!(out.layout().stride().as_slice(), vec![0isize; shape.len()].as_slice());
        assert!(host_logical(&out).is_empty());
    }
    let empty_x2: Tensor<i32, _> = rt::zeros(([0], &dev));
    let all_false = rt::isin(&x1, &empty_x2, false);
    assert_eq!(all_false.shape().as_slice(), &[6]);
    assert_eq!(host_logical(&all_false), vec![false; 6]);
    let all_true = rt::isin(&x1, &empty_x2, true);
    assert_eq!(host_logical(&all_true), vec![true; 6]);
    let both_empty: Tensor<i32, _> = rt::zeros(([0, 3], &dev));
    let out = rt::isin(&both_empty, &empty_x2, true);
    assert_eq!(out.shape().as_slice(), &[0, 3]);
    assert_eq!(out.layout().stride().as_slice(), &[0, 0]);
    assert_eq!(out.layout().offset(), 0);

    // Output is fresh and not aliased to either input; output layout is default-order contiguous.
    let out = rt::isin(&a, &b_2d, false);
    assert_ne!(out.raw().device_ptr() as u64, a.raw().device_ptr() as u64);
    assert_ne!(out.raw().device_ptr() as u64, b_2d.raw().device_ptr() as u64);
    assert_eq!(host_logical(&a), vec![3, 1, 4, 1, 5, 9]);
    assert_eq!(host_logical(&b_2d), vec![9, 1, 2, 1, 4, 7]);

    // Both default orders: RowMajor and ColMajor produce identical logical values and
    // default-order contiguous output layouts (1-D, 2-D, 0-D and empty).
    for order in [RowMajor, ColMajor] {
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        let a = rt::tensor_from_nested!([[3i32, 1, 4], [1, 5, 9]], &d);
        let b = rt::tensor_from_nested!([9i32, 1, 2, 1, 4, 7], &d);
        let out = rt::isin(&a, &b, false);
        assert_eq!(out.shape().as_slice(), &[2, 3]);
        assert_eq!(out.layout().offset(), 0);
        let strides: &[isize] = if order == RowMajor { &[3, 1] } else { &[1, 2] };
        assert_eq!(out.layout().stride().as_slice(), strides, "order {order:?}");
        assert_eq!(host_logical(&out), exp2d);
        assert_eq!(host_logical(&rt::isin(&a, &b, true)), expected_inv_2d());
        assert!(out.raw().device_ptr() as u64 != a.raw().device_ptr() as u64);

        let a1 = rt::tensor_from_nested!([3i32, 1, 4, 1], &d);
        let b1 = rt::tensor_from_nested!([1i32, 9], &d);
        let out1 = rt::isin(&a1, &b1, false);
        assert_eq!(out1.shape().as_slice(), &[4]);
        assert_eq!(out1.layout().stride().as_slice(), &[1]);
        assert_eq!(host_logical(&out1), vec![false, true, false, true]);

        let s = rt::asarray((vec![1i32], &d)).into_shape([] as [usize; 0]);
        let outs = rt::isin(&s, &b1, false);
        assert_eq!(outs.shape().as_slice(), &[] as &[usize]);
        assert_eq!(outs.layout().stride().as_slice(), &[] as &[isize]);
        assert_eq!(host_logical(&outs), vec![true]);

        let e: Tensor<i32, _> = rt::zeros(([0, 3], &d));
        let oute = rt::isin(&e, &b1, true);
        assert_eq!(oute.shape().as_slice(), &[0, 3]);
        assert_eq!(oute.layout().stride().as_slice(), &[0, 0]);
        assert_eq!(oute.layout().offset(), 0);
    }
}

fn expected_inv_2d() -> Vec<bool> {
    vec![true, false, false, false, true, false]
}

#[test]
fn test_isin_dtype_sweep_hardware() {
    require_device!();
    let dev = DeviceCuda::new(0);

    macro_rules! check_dtype {
        ($t:ty, $x1:expr, $x2:expr) => {{
            let x1v: Vec<$t> = $x1;
            let x2v: Vec<$t> = $x2;
            let x2_2d_vals = x2v.clone();
            let x1 = rt::asarray((x1v.clone(), &dev));
            let x2 = rt::asarray((x2v.clone(), &dev));
            let x2_2d = rt::asarray((x2_2d_vals, &dev)).into_shape([x2v.len(), 1]);
            for invert in [false, true] {
                let expected = cpu_isin_expected(&x1v, &x2v, invert);
                let out = rt::isin(&x1, &x2, invert);
                assert_eq!(out.shape().as_slice(), &[x1v.len()]);
                assert_eq!(host_logical(&out), expected, "wrapper {} invert {invert}", stringify!($t));
                assert_eq!(host_logical(&rt::isin(&x1, &x2_2d, invert)), expected);
                assert_eq!(host_logical(&x1.isin(&x2, invert)), expected);
                assert_eq!(host_logical(&x1.isin_f(&x2, invert).unwrap()), expected);
                assert_eq!(host_logical(&rt::isin_f(&x1, &x2, invert).unwrap()), expected);
                let (outd, _) = direct_isin_raw(&dev, x1.raw(), x1.layout(), x2.raw(), x2.layout(), invert).unwrap();
                assert_eq!(host_logical(&outd), expected, "direct {} invert {invert}", stringify!($t));
            }
        }};
    }

    check_dtype!(bool, vec![true, false, true, false, true], vec![false, true]);
    // Signed `x1` includes the negative member `-2` (also in `x2`) so hardware
    // exercises negative signed-char membership against the oracle expectation.
    check_dtype!(i8, vec![i8::MIN, -1, -2, 0, 1, i8::MAX, 1, 0, i8::MAX], vec![i8::MAX, 0, 2, 0, -2]);
    check_dtype!(i16, vec![i16::MIN, -1, -2, 0, 1, i16::MAX, 1, 0, i16::MAX], vec![i16::MAX, 0, 2, 0, -2]);
    check_dtype!(i32, vec![i32::MIN, -1, -2, 0, 1, i32::MAX, 1, 0, i32::MAX], vec![i32::MAX, 0, 2, 0, -2]);
    check_dtype!(i64, vec![i64::MIN, -1, -2, 0, 1, i64::MAX, 1, 0, i64::MAX], vec![i64::MAX, 0, 2, 0, -2]);
    check_dtype!(isize, vec![isize::MIN, -1, -2, 0, 1, isize::MAX, 1, 0, isize::MAX], vec![isize::MAX, 0, 2, 0, -2]);
    check_dtype!(u8, vec![0, 1, u8::MAX, 2, 1, 0, u8::MAX], vec![u8::MAX, 2, 1, 2, 0]);
    check_dtype!(u16, vec![0, 1, u16::MAX, 2, 1, 0, u16::MAX], vec![u16::MAX, 2, 1, 2, 0]);
    check_dtype!(u32, vec![0, 1, u32::MAX, 2, 1, 0, u32::MAX], vec![u32::MAX, 2, 1, 2, 0]);
    check_dtype!(u64, vec![0, 1, u64::MAX, 2, 1, 0, u64::MAX], vec![u64::MAX, 2, 1, 2, 0]);
    check_dtype!(usize, vec![0, 1, usize::MAX, 2, 1, 0, usize::MAX], vec![usize::MAX, 2, 1, 2, 0]);

    let f32_sub = f32::from_bits(1);
    let f32_snan = f32::from_bits(0x7f80_0001);
    check_dtype!(
        f32,
        vec![
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32_snan,
            1.0,
            f32_sub,
            -f32_sub,
            f32::MAX,
            f32::MIN
        ],
        vec![0.0, f32::NAN, f32::INFINITY, f32_snan, f32_sub, -f32_sub, f32::MAX, f32::NAN]
    );
    let f64_sub = f64::from_bits(1);
    let f64_snan = f64::from_bits(0x7ff0_0000_0000_0001);
    check_dtype!(
        f64,
        vec![
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64_snan,
            1.0,
            f64_sub,
            -f64_sub,
            f64::MAX,
            f64::MIN
        ],
        vec![0.0, f64::NAN, f64::INFINITY, f64_snan, f64_sub, -f64_sub, f64::MAX, f64::NAN]
    );

    let f16_sub = f16::from_bits(1);
    let f16_pos_sub = f16::from_bits(0x0001);
    let f16_neg_sub = f16::from_bits(0x8001);
    let f16_qnan = f16::from_bits(0x7e00);
    let f16_snan = f16::from_bits(0x7c01);
    check_dtype!(
        f16,
        vec![
            f16::ZERO,
            -f16::ZERO,
            f16::INFINITY,
            f16::NEG_INFINITY,
            f16::ONE,
            f16_sub,
            f16_pos_sub,
            f16_neg_sub,
            f16_qnan,
            f16_snan,
        ],
        vec![f16::ZERO, f16::INFINITY, f16_pos_sub, f16_neg_sub, f16_qnan, f16_snan, f16::ONE]
    );
    let bf16_qnan = bf16::from_bits(0x7fc0);
    let bf16_snan = bf16::from_bits(0x7f81);
    check_dtype!(
        bf16,
        vec![
            bf16::ZERO,
            -bf16::ZERO,
            bf16::INFINITY,
            bf16::NEG_INFINITY,
            bf16::ONE,
            bf16::from_bits(0x0001),
            bf16::from_bits(0x8001),
            bf16_qnan,
            bf16_snan,
        ],
        vec![bf16::ZERO, bf16::INFINITY, bf16::from_bits(0x0001), bf16_qnan, bf16_snan, bf16::ONE]
    );

    let c32_fin = c32::new(1.0, 2.0);
    let c32_vals = vec![
        c32::new(1.0, 2.0),
        c32::new(-0.0, 0.0),
        c32::new(0.0, -0.0),
        c32::new(f32::INFINITY, 0.0),
        c32::new(f32::NAN, 1.0),
        c32::new(1.0, f32::NAN),
        c32::new(f32::NAN, f32::NAN),
        c32_fin,
        c32::new(2.0, 1.0),
    ];
    let c32_set = vec![
        c32::new(0.0, 0.0),
        c32::new(1.0, 2.0),
        c32::new(f32::INFINITY, 0.0),
        c32::new(f32::NAN, 1.0),
        c32::new(1.0, f32::NAN),
        c32_fin,
    ];
    check_dtype!(c32, c32_vals, c32_set);
    let c64_vals = c64_vals();
    let c64_set = c64_set();
    check_dtype!(c64, c64_vals, c64_set);
}

fn c64_vals() -> Vec<c64> {
    vec![
        c64::new(1.0, 2.0),
        c64::new(-0.0, 0.0),
        c64::new(0.0, -0.0),
        c64::new(f64::INFINITY, 0.0),
        c64::new(f64::NAN, 1.0),
        c64::new(1.0, f64::NAN),
        c64::new(f64::NAN, f64::NAN),
        c64::new(1.0, 2.0),
        c64::new(2.0, 1.0),
    ]
}

fn c64_set() -> Vec<c64> {
    vec![
        c64::new(0.0, 0.0),
        c64::new(1.0, 2.0),
        c64::new(f64::INFINITY, 0.0),
        c64::new(f64::NAN, 1.0),
        c64::new(1.0, f64::NAN),
        c64::new(1.0, 2.0),
    ]
}

#[test]
fn test_isin_special_floats_hardware() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let f32_sub = f32::from_bits(1);
    let f32_qnan = f32::from_bits(0x7fc0_0000);
    let f32_qnan2 = f32::from_bits(0x7fc0_0001);
    let f32_snan = f32::from_bits(0x7f80_0001);
    let x1v = vec![
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0,
        -1.0,
        f32_sub,
        -f32_sub,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        f32_qnan,
        f32_qnan2,
        f32_snan,
    ];
    let x2v = vec![
        0.0f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32_sub,
        -f32_sub,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32_qnan,
        f32_qnan,
        f32_qnan2,
        f32_snan,
    ];
    let expected =
        vec![true, true, true, true, false, false, true, true, true, false, true, false, false, false, false];
    let expected_inv = expected.iter().map(|v| !*v).collect::<Vec<_>>();
    let x1 = rt::asarray((x1v.clone(), &dev));
    let x2 = rt::asarray((x2v.clone(), &dev));
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), expected);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), expected_inv);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), cpu_isin_expected(&x1v, &x2v, false));
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), cpu_isin_expected(&x1v, &x2v, true));
    assert_eq!(rt::isin(&x1, &x2, false).shape().as_slice(), &[15]);

    // NaN keys against NaN-containing and empty sets; invert flips the verdict.
    let nan_x1 = rt::asarray((vec![f32_qnan, f32_snan, f32::from_bits(0xffc0_0000)], &dev));
    let nan_x2 = rt::asarray((vec![f32_qnan, f32_qnan2, f32_snan], &dev));
    assert_eq!(host_logical(&rt::isin(&nan_x1, &nan_x2, false)), vec![false, false, false]);
    assert_eq!(host_logical(&rt::isin(&nan_x1, &nan_x2, true)), vec![true, true, true]);
    let empty_x2: Tensor<f32, _> = rt::zeros(([0], &dev));
    assert_eq!(host_logical(&rt::isin(&nan_x1, &empty_x2, false)), vec![false, false, false]);
    assert_eq!(host_logical(&rt::isin(&nan_x1, &empty_x2, true)), vec![true, true, true]);

    // f64 mirrors the same real-special matrix.
    let f64_sub = f64::from_bits(1);
    let f64_qnan = f64::from_bits(0x7ff8_0000_0000_0000);
    let f64_qnan2 = f64::from_bits(0x7ff8_0000_0000_0001);
    let f64_snan = f64::from_bits(0x7ff0_0000_0000_0001);
    let x1v = vec![
        0.0f64,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.0,
        -1.0,
        f64_sub,
        -f64_sub,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        f64_qnan,
        f64_qnan2,
        f64_snan,
    ];
    let x2v = vec![
        0.0f64,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64_sub,
        -f64_sub,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64_qnan,
        f64_qnan,
        f64_qnan2,
        f64_snan,
    ];
    let x1 = rt::asarray((x1v.clone(), &dev));
    let x2 = rt::asarray((x2v.clone(), &dev));
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), expected);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), expected_inv);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), cpu_isin_expected(&x1v, &x2v, false));

    let nan_x1 = rt::asarray((vec![f64_qnan, f64_snan, f64::from_bits(0xfff8_0000_0000_0000)], &dev));
    let nan_x2 = rt::asarray((vec![f64_qnan, f64_qnan2, f64_snan], &dev));
    assert_eq!(host_logical(&rt::isin(&nan_x1, &nan_x2, false)), vec![false, false, false]);
    assert_eq!(host_logical(&rt::isin(&nan_x1, &nan_x2, true)), vec![true, true, true]);
}

#[test]
fn test_isin_half_bf16() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let f16_pos_sub = f16::from_bits(0x0001);
    let f16_neg_sub = f16::from_bits(0x8001);
    let f16_qnan = f16::from_bits(0x7e00);
    let f16_qnan2 = f16::from_bits(0x7e01);
    let f16_snan = f16::from_bits(0x7c01);
    let x1v = vec![
        f16::ZERO,
        -f16::ZERO,
        f16::INFINITY,
        f16::NEG_INFINITY,
        f16::ONE,
        -f16::ONE,
        f16_pos_sub,
        f16_neg_sub,
        f16::MIN_POSITIVE,
        -f16::MIN_POSITIVE,
        f16::MAX,
        f16::MIN,
        f16_qnan,
        f16_snan,
    ];
    let x2v = vec![
        f16::ZERO,
        f16::INFINITY,
        f16::NEG_INFINITY,
        f16_pos_sub,
        f16_neg_sub,
        f16::MIN_POSITIVE,
        f16::MAX,
        f16_qnan,
        f16_qnan2,
        f16_snan,
    ];
    let expected = vec![true, true, true, true, false, false, true, true, true, false, true, false, false, false];
    let expected_inv = expected.iter().map(|v| !*v).collect::<Vec<_>>();
    let x1 = rt::asarray((x1v.clone(), &dev));
    let x2 = rt::asarray((x2v.clone(), &dev));
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), expected);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), expected_inv);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), cpu_isin_expected(&x1v, &x2v, false));
    assert_eq!(rt::isin(&x1, &x2, false).shape().as_slice(), &[14]);

    let bf16_pos_sub = bf16::from_bits(0x0001);
    let bf16_neg_sub = bf16::from_bits(0x8001);
    let bf16_qnan = bf16::from_bits(0x7fc0);
    let bf16_qnan2 = bf16::from_bits(0x7fc1);
    let bf16_snan = bf16::from_bits(0x7f81);
    let x1v = vec![
        bf16::ZERO,
        -bf16::ZERO,
        bf16::INFINITY,
        bf16::NEG_INFINITY,
        bf16::ONE,
        -bf16::ONE,
        bf16_pos_sub,
        bf16_neg_sub,
        bf16::MIN_POSITIVE,
        -bf16::MIN_POSITIVE,
        bf16::MAX,
        bf16::MIN,
        bf16_qnan,
        bf16_snan,
    ];
    let x2v = vec![
        bf16::ZERO,
        bf16::INFINITY,
        bf16::NEG_INFINITY,
        bf16_pos_sub,
        bf16_neg_sub,
        bf16::MIN_POSITIVE,
        bf16::MAX,
        bf16_qnan,
        bf16_qnan2,
        bf16_snan,
    ];
    let expected = vec![true, true, true, true, false, false, true, true, true, false, true, false, false, false];
    let expected_inv = expected.iter().map(|v| !*v).collect::<Vec<_>>();
    let x1 = rt::asarray((x1v.clone(), &dev));
    let x2 = rt::asarray((x2v.clone(), &dev));
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), expected);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), expected_inv);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), cpu_isin_expected(&x1v, &x2v, false));
}

#[test]
fn test_isin_complex_hardware() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let x1v = vec![
        c32::new(1.0, 2.0),
        c32::new(-0.0, 0.0),
        c32::new(0.0, -0.0),
        c32::new(0.0, 0.0),
        c32::new(f32::INFINITY, 0.0),
        c32::new(0.0, f32::NEG_INFINITY),
        c32::new(f32::NAN, 1.0),
        c32::new(1.0, f32::NAN),
        c32::new(f32::NAN, f32::NAN),
        c32::new(2.0, 1.0),
        c32::new(1.0, 2.0),
    ];
    let x2v = vec![
        c32::new(0.0, 0.0),
        c32::new(1.0, 2.0),
        c32::new(1.0, 2.0),
        c32::new(f32::INFINITY, 0.0),
        c32::new(0.0, f32::NEG_INFINITY),
        c32::new(f32::NAN, 1.0),
        c32::new(1.0, f32::NAN),
        c32::new(f32::NAN, f32::NAN),
        c32::new(2.0, 3.0),
    ];
    let expected = vec![true, true, true, true, true, true, false, false, false, false, true];
    let expected_inv = expected.iter().map(|v| !*v).collect::<Vec<_>>();
    let x1 = rt::asarray((x1v.clone(), &dev));
    let x2 = rt::asarray((x2v.clone(), &dev));
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), expected);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), expected_inv);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), cpu_isin_expected(&x1v, &x2v, false));
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), cpu_isin_expected(&x1v, &x2v, true));
    assert_eq!(rt::isin(&x1, &x2, false).shape().as_slice(), &[11]);

    // NaN-bearing x2 entries never join a finite key; NaN-bearing keys are never members.
    let finite_x1 = rt::asarray((vec![c32::new(1.0, 2.0), c32::new(2.0, 1.0), c32::new(0.0, 0.0)], &dev));
    let nan_x2 =
        rt::asarray((vec![c32::new(f32::NAN, 1.0), c32::new(1.0, f32::NAN), c32::new(f32::NAN, f32::NAN)], &dev));
    assert_eq!(host_logical(&rt::isin(&finite_x1, &nan_x2, false)), vec![false, false, false]);
    assert_eq!(host_logical(&rt::isin(&finite_x1, &nan_x2, true)), vec![true, true, true]);
    assert_eq!(
        host_logical(&rt::isin(&finite_x1, &nan_x2, false)),
        cpu_isin_expected(
            &[c32::new(1.0, 2.0), c32::new(2.0, 1.0), c32::new(0.0, 0.0)],
            &[c32::new(f32::NAN, 1.0), c32::new(1.0, f32::NAN), c32::new(f32::NAN, f32::NAN)],
            false
        )
    );
    let nan_x1 =
        rt::asarray((vec![c32::new(f32::NAN, 1.0), c32::new(1.0, f32::NAN), c32::new(f32::NAN, f32::NAN)], &dev));
    let finite_x2 = rt::asarray((vec![c32::new(1.0, 2.0), c32::new(0.0, 0.0)], &dev));
    assert_eq!(host_logical(&rt::isin(&nan_x1, &finite_x2, false)), vec![false, false, false]);
    assert_eq!(host_logical(&rt::isin(&nan_x1, &finite_x2, true)), vec![true, true, true]);

    let x1v = c64_vals();
    let x2v = c64_set();
    let expected = vec![true, true, true, true, false, false, false, true, false];
    let expected_inv = expected.iter().map(|v| !*v).collect::<Vec<_>>();
    let x1 = rt::asarray((x1v.clone(), &dev));
    let x2 = rt::asarray((x2v.clone(), &dev));
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), expected);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, true)), expected_inv);
    assert_eq!(host_logical(&rt::isin(&x1, &x2, false)), cpu_isin_expected(&x1v, &x2v, false));
}

#[test]
fn test_isin_layouts_and_alias() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Public transposed x1: shape [3, 2], strides [1, 3].
    let base = rt::tensor_from_nested!([[1i32, 2, 3], [4, 5, 6]], &dev);
    let x1_t = base.t();
    assert_eq!(x1_t.shape().as_slice(), &[3, 2]);
    assert_eq!(x1_t.layout().stride().as_slice(), &[1, 3]);
    let x2 = rt::tensor_from_nested!([6i32, 1, 5, 3], &dev);
    let out = rt::isin(&x1_t, &x2, false);
    assert_eq!(out.shape().as_slice(), &[3, 2]);
    assert_eq!(out.layout().offset(), 0);
    assert_eq!(out.layout().stride().as_slice(), &[2, 1]);
    assert_eq!(host_logical(&out), vec![true, false, false, true, true, true]);
    assert_eq!(host_logical(&base), vec![1, 2, 3, 4, 5, 6]);

    // Flipped negative-stride x1 and x2 views.
    let base2 = rt::tensor_from_nested!([[1i32, 2, 3], [4, 5, 6]], &dev);
    let flipped = base2.flip(1);
    assert_eq!(flipped.layout().stride().as_slice(), &[3, -1]);
    assert_eq!(flipped.layout().offset(), 2);
    let x2_flip_owner = rt::tensor_from_nested!([6i32, 3, 1, 5], &dev);
    let x2_flip = x2_flip_owner.flip(0);
    let exp = cpu_isin_expected(&[3, 2, 1, 6, 5, 4], &[5, 1, 3, 6], false);
    assert_eq!(host_logical(&rt::isin(&flipped, &x2_flip, false)), exp);

    // Slice/offset and 3-D permuted x1/x2.
    let base3 = rt::arange((10i32, &dev));
    let x1_slice = base3.i((slice!(1, 4),));
    assert_eq!(x1_slice.layout().offset(), 1);
    let x2_slice = base3.i((slice!(2, None),));
    assert_eq!(x2_slice.layout().offset(), 2);
    assert_eq!(
        host_logical(&rt::isin(&x1_slice, &x2_slice, false)),
        cpu_isin_expected(&[1, 2, 3], &[2, 3, 4, 5, 6, 7, 8, 9], false)
    );

    let cube = rt::asarray((vec![0i32, 1, 2, 3, 4, 5, 6, 7], &dev)).into_shape([2, 2, 2]);
    let x1_perm = cube.permute_dims([2, 0, 1]);
    let x2_flip = cube.flip(2);
    let x1_logical = crate::host_nd(&x1_perm);
    let x2_logical = crate::host_nd(&x2_flip);
    assert_eq!(host_logical(&rt::isin(&x1_perm, &x2_flip, false)), cpu_isin_expected(&x1_logical, &x2_logical, false));

    // Broadcast (stride 0) x1 and x2 through public views.
    let row_owner = rt::tensor_from_nested!([[1i32, 2, 3]], &dev);
    let row = row_owner.broadcast_to(vec![2, 3]);
    assert_eq!(crate::host_nd(&row), vec![1, 2, 3, 1, 2, 3]);
    let x2b = rt::tensor_from_nested!([3i32, 2, 9], &dev);
    let out = rt::isin(&row, &x2b, false);
    assert_eq!(host_logical(&out), vec![false, true, true, false, true, true]);
    let col_owner = rt::tensor_from_nested!([[1i32, 2]], &dev);
    let col = col_owner.broadcast_to(vec![2, 2]);
    let x1b = rt::tensor_from_nested!([1i32, 3, 2, 0], &dev);
    assert_eq!(host_logical(&rt::isin(&x1b, &col, false)), vec![true, false, true, false]);

    // Public alias: x1 and x2 are overlapping windows of one allocation; read-only and fresh.
    let buf = rt::tensor_from_nested!([10i32, 20, 30, 40, 50, 60], &dev);
    let x1_alias = buf.i((slice!(1, 5),)); // [20, 30, 40, 50]
    let x2_alias = buf.i((slice!(2, 6),)); // [30, 40, 50, 60]
    let out = rt::isin(&x1_alias, &x2_alias, false);
    assert_eq!(host_logical(&out), vec![false, true, true, true]);
    assert_ne!(out.raw().device_ptr() as u64, buf.raw().device_ptr() as u64);
    assert_eq!(host_logical(&buf), vec![10, 20, 30, 40, 50, 60]);
    let out_same = rt::isin(&x1_alias, &x1_alias, true);
    assert_eq!(host_logical(&out_same), vec![false; 4]);
    assert_eq!(host_logical(&buf), vec![10, 20, 30, 40, 50, 60]);
}

#[test]
fn test_isin_direct_raw_layouts() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // x1 2-D transposed raw layout, x2 3-D stepped/offset raw layout.
    let x1_logical = vec![30i32, 10, 20, 50, 40, 60];
    let x1_raw_expected = memory_with_layout(&x1_logical, &[2, 3], &[1, 2], 0, -99);
    let (x1, l1) = raw_with_layout(&dev, &x1_logical, &[2, 3], &[1, 2], 0, -99);
    let x2_logical = vec![10i32, 40, 20, 50, 60, 30, 70, 80];
    let x2_raw_expected = memory_with_layout(&x2_logical, &[2, 2, 2], &[5, 2, 1], 1, -77);
    let (x2, l2) = raw_with_layout(&dev, &x2_logical, &[2, 2, 2], &[5, 2, 1], 1, -77);
    let (out, lo) = direct_isin_raw(&dev, x1.raw(), &l1, x2.raw(), &l2, false).unwrap();
    assert_eq!(lo.shape().as_slice(), &[2, 3]);
    assert_eq!(lo.stride().as_slice(), &[3, 1]);
    assert_eq!(lo.offset(), 0);
    assert_eq!(host_logical(&out), cpu_isin_expected(&x1_logical, &x2_logical, false));
    assert_eq!(host_logical(&x1), x1_raw_expected);
    assert_eq!(host_logical(&x2), x2_raw_expected);
    let (out_inv, _) = direct_isin_raw(&dev, x1.raw(), &l1, x2.raw(), &l2, true).unwrap();
    assert_eq!(host_logical(&out_inv), cpu_isin_expected(&x1_logical, &x2_logical, true));

    // Negative-stride and stepped layouts for both operands.
    let (x1, l1) = raw_with_layout(&dev, &[40i32, 30, 20, 10], &[3], &[-1], 3, -1);
    let (x2, l2) = raw_with_layout(&dev, &[10i32, 40, 70, 30], &[2], &[-2], 4, -2);
    let (out, lo) = direct_isin_raw(&dev, x1.raw(), &l1, x2.raw(), &l2, false).unwrap();
    assert_eq!(lo.shape().as_slice(), &[3]);
    assert_eq!(lo.stride().as_slice(), &[1]);
    assert_eq!(host_logical(&out), cpu_isin_expected(&[40, 30, 20], &[10, 40], false));

    // Stepped positive-stride layouts with nonzero offsets.
    let (x1, l1) = raw_with_layout(&dev, &[1i32, 2, 3], &[3], &[2], 1, -1);
    let (x2, l2) = raw_with_layout(&dev, &[2i32, 3, 4, 5], &[4], &[2], 0, -2);
    let (out, lo) = direct_isin_raw(&dev, x1.raw(), &l1, x2.raw(), &l2, false).unwrap();
    assert_eq!(lo.shape().as_slice(), &[3]);
    assert_eq!(host_logical(&out), cpu_isin_expected(&[1, 2, 3], &[2, 3, 4, 5], false));

    // Raw stride-0 broadcast on x1 and x2.
    let (x1, l1) = raw_with_layout(&dev, &[2i32, 3, 4, 2, 3, 4], &[2, 3], &[0, 1], 0, -1);
    let (x2, l2) = raw_with_layout(&dev, &[3i32, 9, 3, 9], &[2, 2], &[0, 1], 0, -2);
    let (out, lo) = direct_isin_raw(&dev, x1.raw(), &l1, x2.raw(), &l2, false).unwrap();
    assert_eq!(lo.shape().as_slice(), &[2, 3]);
    assert_eq!(lo.stride().as_slice(), &[3, 1]);
    assert_eq!(host_logical(&out), cpu_isin_expected(&[2, 3, 4, 2, 3, 4], &[3, 9, 3, 9], false));

    // Rank-0 direct layouts: scalar-indexed with max valid offset (len - 1).
    let base1 = rt::tensor_from_nested!([10i32, 20, 30], &dev);
    let base2 = rt::tensor_from_nested!([30i32, 10, 20], &dev);
    let l0 = Layout::<IxD>::new(vec![], vec![], 2).unwrap(); // base1[2] == 30
    let l0_x2 = Layout::<IxD>::new(vec![], vec![], 0).unwrap(); // base2[0] == 30
    let (out, lo) = direct_isin_raw(&dev, base1.raw(), &l0, base2.raw(), &l0_x2, false).unwrap();
    assert_eq!(lo.shape().as_slice(), &[] as &[usize]);
    assert_eq!(lo.offset(), 0);
    assert_eq!(host_logical(&out), vec![true]);
    let l0 = Layout::<IxD>::new(vec![], vec![], 1).unwrap(); // base1[1] == 20
    let l0_x2 = Layout::<IxD>::new(vec![], vec![], 2).unwrap(); // base2[2] == 20
    let (out, _) = direct_isin_raw(&dev, base1.raw(), &l0, base2.raw(), &l0_x2, false).unwrap();
    assert_eq!(host_logical(&out), vec![true]);

    // Alias: x1 and x2 are overlapping raw windows of one allocation.
    let buf = rt::tensor_from_nested!([10i32, 20, 30, 40, 50], &dev);
    let l_a = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
    let l_b = Layout::<IxD>::new(vec![3], vec![1], 1).unwrap();
    let (out, _) = direct_isin_raw(&dev, buf.raw(), &l_a, buf.raw(), &l_b, false).unwrap();
    assert_eq!(host_logical(&out), vec![false, true, true, true]);
    assert_ne!(out.raw().device_ptr() as u64, buf.raw().device_ptr() as u64);
    assert_eq!(host_logical(&buf), vec![10, 20, 30, 40, 50]);

    // Raw output layout under ColMajor: values agree, layout is F-contig.
    let mut dev_col = DeviceCuda::new(0);
    dev_col.set_default_order(ColMajor);
    let (x1c, l1c) = raw_with_layout(&dev_col, &[2i32, 3, 4, 2, 3, 4], &[2, 3], &[0, 1], 0, -1);
    let (x2c, l2c) = raw_with_layout(&dev_col, &[3i32, 9, 3, 9], &[2, 2], &[0, 1], 0, -2);
    let (out, lo) = direct_isin_raw(&dev_col, x1c.raw(), &l1c, x2c.raw(), &l2c, false).unwrap();
    assert_eq!(lo.shape().as_slice(), &[2, 3]);
    assert_eq!(lo.stride().as_slice(), &[1, 2]);
    assert_eq!(host_logical(&out), cpu_isin_expected(&[2, 3, 4, 2, 3, 4], &[3, 9, 3, 9], false));
}

#[test]
fn test_isin_sizes_and_routes() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Routes: m = 0, 1; sort tier boundaries 511/512/513 and long-tier probes 1024/1025;
    // several thousand; unsorted with duplicates, invert both.
    let x1 = rt::tensor_from_nested!([1i32, 2, 3, 4, 5, 6, 500, 511, 512, 513, 1024, 1025, 4000], &dev);
    for m in [0usize, 1, 2, 511, 512, 513, 1024, 1025, 4097] {
        let mut values = Vec::with_capacity(m);
        for i in 0..m {
            values.push(((i * 37 + 11) % 1200) as i32);
        }
        if m > 0 {
            values[0] = 3;
            values[m / 2] = 512;
        }
        let x2 = rt::asarray((values.clone(), &dev));
        for invert in [false, true] {
            let expected =
                cpu_isin_expected(&[1, 2, 3, 4, 5, 6, 500, 511, 512, 513, 1024, 1025, 4000], &values, invert);
            let out = rt::isin(&x1, &x2, invert);
            assert_eq!(out.shape().as_slice(), &[13]);
            assert_eq!(host_logical(&out), expected, "m {m} invert {invert}");
            let (outd, _) = direct_isin_raw(&dev, x1.raw(), x1.layout(), x2.raw(), x2.layout(), invert).unwrap();
            assert_eq!(host_logical(&outd), expected, "direct m {m} invert {invert}");
        }
    }
    let empty_x2: Tensor<i32, _> = rt::zeros(([0], &dev));
    assert_eq!(host_logical(&rt::isin(&x1, &empty_x2, false)), vec![false; 13]);
    assert_eq!(host_logical(&rt::isin(&x1, &empty_x2, true)), vec![true; 13]);
    let one_x2 = rt::tensor_from_nested!([512i32], &dev);
    assert_eq!(host_logical(&rt::isin(&x1, &one_x2, false)), vec![
        false, false, false, false, false, false, false, false, true, false, false, false, false
    ]);

    // Grid-geometry boundaries plus 1,048,577 = 4096 * 256 + 1 (grid-stride second iteration).
    for n1 in [1usize, 255, 256, 257, 512, 4096, 1_048_577] {
        let x1v: Vec<i8> = (0..n1).map(|i| (i % 17) as i8).collect();
        let x2v = vec![3i8, 11, 16, 3, 7];
        let x1 = rt::asarray((x1v.clone(), &dev));
        let x2 = rt::asarray((x2v.clone(), &dev));
        let expected = cpu_isin_expected(&x1v, &x2v, false);
        let out = rt::isin(&x1, &x2, false);
        assert_eq!(out.shape().as_slice(), &[n1]);
        let got = host_logical(&out);
        assert_eq!(got.len(), n1);
        for (i, expected_i) in expected.iter().enumerate() {
            assert_eq!(got[i], *expected_i, "n1 {n1} index {i}");
        }
        let expected_inv = expected.iter().map(|v| !*v).collect::<Vec<_>>();
        let out_inv = rt::isin(&x1, &x2, true);
        assert_eq!(host_logical(&out_inv), expected_inv, "invert n1 {n1}");
        if n1 == 257 {
            let (outd, _) = direct_isin_raw(&dev, x1.raw(), x1.layout(), x2.raw(), x2.layout(), false).unwrap();
            assert_eq!(host_logical(&outd), expected);
        }
    }

    // Broadcast x2 at the sort-tier boundaries; broadcast x1 expands n1.
    for (m, base_len, rows) in [(512usize, 256usize, 2usize), (513, 171, 3), (1024, 512, 2), (1025, 205, 5)] {
        let base_vals: Vec<i32> = (0..base_len).map(|i| (i % 97) as i32).collect();
        let logical_set: Vec<i32> = (0..rows).flat_map(|_| base_vals.clone()).collect();
        let base = rt::asarray((base_vals.clone(), &dev)).into_shape([1, base_len]);
        let x2_b = base.broadcast_to(vec![rows, base_len]);
        assert_eq!(x2_b.layout().size(), m);
        let x1v: Vec<i32> = (0..40).map(|i| (i * 13) % 100).collect();
        let x1b = rt::asarray((x1v.clone(), &dev));
        for invert in [false, true] {
            let expected = cpu_isin_expected(&x1v, &logical_set, invert);
            assert_eq!(host_logical(&rt::isin(&x1b, &x2_b, invert)), expected, "broadcast m {m} invert {invert}");
        }
        // Direct raw broadcast x2 layout, same values.
        let raw_layout = Layout::<IxD>::new(vec![rows, base_len], vec![0, 1], 0).unwrap();
        let (outd, _) = direct_isin_raw(&dev, x1b.raw(), x1b.layout(), base.raw(), &raw_layout, false).unwrap();
        assert_eq!(host_logical(&outd), cpu_isin_expected(&x1v, &logical_set, false));
    }
    let x1_base_owner = rt::tensor_from_nested!([[1i32, 2, 3]], &dev);
    let x1_base = x1_base_owner.broadcast_to(vec![4096, 3]);
    let x2_small = rt::tensor_from_nested!([2i32, 9], &dev);
    let out = rt::isin(&x1_base, &x2_small, false);
    assert_eq!(out.shape().as_slice(), &[4096, 3]);
    let got = host_logical(&out);
    assert_eq!(got.len(), 4096 * 3);
    for (i, v) in got.iter().enumerate() {
        assert_eq!(*v, i % 3 == 1, "x1 broadcast index {i}");
    }
}

#[test]
fn test_isin_direct_validation_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let label = crate::DEVICE_LABEL;

    let x1_host = vec![1i32, 2, 3, 4];
    let x2_host = vec![2i32, 3, 4, 5];
    let x1 = rt::asarray((x1_host.clone(), &dev));
    let x2 = rt::asarray((x2_host.clone(), &dev));
    let l1_ok = x1.layout().clone();
    let l2_ok = x2.layout().clone();

    let raw = |shape: Vec<usize>, stride: Vec<isize>, offset: usize| unsafe {
        Layout::<IxD>::new_unchecked(shape, stride, offset)
    };
    let call_err = |a: &CudaBuffer<i32>, la: &Layout<IxD>, b: &CudaBuffer<i32>, lb: &Layout<IxD>| {
        dev.isin(a, la, b, lb, false).unwrap_err()
    };

    // Structural: length mismatch x1/x2, labels and backend prefix.
    let err = call_err(x1.raw(), &raw(vec![4, 1], vec![1], 0), x2.raw(), &l2_ok);
    assert!(is_layout_error(&err), "got {err:?}");
    assert!(
        error_text(&err).contains(&format!("{label} isin x1: shape and stride lengths differ (2 vs 1)")),
        "{err:?}"
    );
    let err = call_err(x1.raw(), &l1_ok, x2.raw(), &raw(vec![4, 1], vec![1], 0));
    assert!(is_layout_error(&err), "got {err:?}");
    assert!(
        error_text(&err).contains(&format!("{label} isin x2: shape and stride lengths differ (2 vs 1)")),
        "{err:?}"
    );

    // Structural shape overflow x1/x2.
    let err = call_err(x1.raw(), &raw(vec![usize::MAX, 2], vec![0, 0], 0), x2.raw(), &l2_ok);
    assert!(error_text(&err).contains(&format!("{label} isin x1: shape size overflows isize")), "{err:?}");
    let err = call_err(x1.raw(), &l1_ok, x2.raw(), &raw(vec![usize::MAX, 2], vec![0, 0], 0));
    assert!(error_text(&err).contains(&format!("{label} isin x2: shape size overflows isize")), "{err:?}");

    // Offsets.
    let err = call_err(x1.raw(), &raw(vec![4], vec![1], 5), x2.raw(), &l2_ok);
    assert!(error_text(&err).contains(&format!("{label} isin x1: input offset 5 exceeds buffer length 4")), "{err:?}");
    let err = call_err(x1.raw(), &l1_ok, x2.raw(), &raw(vec![4], vec![1], 5));
    assert!(error_text(&err).contains(&format!("{label} isin x2: input offset 5 exceeds buffer length 4")), "{err:?}");

    // Shared overlap message is unprefixed.
    let err = call_err(x1.raw(), &raw(vec![2, 2], vec![1, 1], 0), x2.raw(), &l2_ok);
    assert!(is_layout_error(&err), "got {err:?}");
    assert!(error_text(&err).contains("Either stride be zero, or stride too small"), "{err:?}");
    assert!(!error_text(&err).contains(&format!("{label} isin")), "overlap must be unprefixed: {err:?}");
    let err = call_err(x1.raw(), &l1_ok, x2.raw(), &raw(vec![2, 2], vec![1, 1], 0));
    assert!(error_text(&err).contains("Either stride be zero, or stride too small"), "{err:?}");
    assert!(!error_text(&err).contains(&format!("{label} isin")), "{err:?}");

    // Upper bounds.
    let err = call_err(x1.raw(), &raw(vec![5], vec![1], 0), x2.raw(), &l2_ok);
    assert!(
        error_text(&err).contains(&format!("{label} isin x1: input layout addresses up to 5, buffer length 4")),
        "{err:?}"
    );
    let err = call_err(x1.raw(), &l1_ok, x2.raw(), &raw(vec![5], vec![1], 0));
    assert!(
        error_text(&err).contains(&format!("{label} isin x2: input layout addresses up to 5, buffer length 4")),
        "{err:?}"
    );

    // Negative minimum is shared unprefixed ValueOutOfRange.
    let err = call_err(x1.raw(), &raw(vec![3], vec![-1], 1), x2.raw(), &l2_ok);
    assert!(is_out_of_range(&err), "got {err:?}");
    assert!(!error_text(&err).contains(&format!("{label} isin")), "{err:?}");
    let err = call_err(x1.raw(), &l1_ok, x2.raw(), &raw(vec![3], vec![-1], 1));
    assert!(is_out_of_range(&err), "got {err:?}");
    assert!(!error_text(&err).contains(&format!("{label} isin")), "{err:?}");

    // 0-D operands: offset == len is rejected when read; offset == len - 1 is valid.
    let err = call_err(x1.raw(), &raw(vec![], vec![], 4), x2.raw(), &l2_ok);
    assert!(
        error_text(&err).contains(&format!("{label} isin x1: input layout addresses up to 5, buffer length 4")),
        "{err:?}"
    );
    let err = call_err(x1.raw(), &l1_ok, x2.raw(), &raw(vec![], vec![], 4));
    assert!(
        error_text(&err).contains(&format!("{label} isin x2: input layout addresses up to 5, buffer length 4")),
        "{err:?}"
    );
    let l0_len3 = raw(vec![], vec![], 3); // x1[3] == 4
    let l0_x2 = raw(vec![], vec![], 2); // x2[2] == 4
    let (out, lo) = direct_isin_raw(&dev, x1.raw(), &l0_len3, x2.raw(), &l0_x2, false).unwrap();
    assert_eq!(lo.shape().as_slice(), &[] as &[usize]);
    assert_eq!(host_logical(&out), vec![true]);

    // Empty x1: offset == len accepted, > len rejected; unread x2 bounds/overlap skipped.
    let empty_buf = rt::asarray((Vec::<i32>::new(), &dev));
    let l_empty = raw(vec![0], vec![1], 0);
    let err = call_err(empty_buf.raw(), &raw(vec![0], vec![1], 1), x2.raw(), &l2_ok);
    assert!(error_text(&err).contains(&format!("{label} isin x1: input offset 1 exceeds buffer length 0")), "{err:?}");
    let huge_empty = raw(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0);
    let (st, lo) = dev.isin(empty_buf.raw(), &huge_empty, x2.raw(), &l2_ok, false).unwrap();
    assert_eq!(st.len(), 0);
    assert_eq!(lo.shape().as_slice(), &[usize::MAX, 2, 0]);
    assert_eq!(lo.stride().as_slice(), &[0, 0, 0]);
    assert_eq!(lo.offset(), 0);

    // n1 == 0 skips nonempty x2 overlap and upper bounds, but not structure/offset.
    let x2_overlap = raw(vec![2, 2], vec![1, 1], 0);
    let x2_upper = raw(vec![5], vec![1], 0);
    let (st, lo) = dev.isin(empty_buf.raw(), &l_empty, x2.raw(), &x2_overlap, true).unwrap();
    assert_eq!(st.len(), 0);
    assert_eq!(lo.shape().as_slice(), &[0]);
    let (st, lo) = dev.isin(empty_buf.raw(), &l_empty, x2.raw(), &x2_upper, false).unwrap();
    assert_eq!(st.len(), 0);
    assert_eq!(lo.shape().as_slice(), &[0]);
    // Even a 0-D x2 at offset == len is unread and accepted when n1 == 0.
    let x2_0d_at_len = raw(vec![], vec![], 4);
    let (st, lo) = dev.isin(empty_buf.raw(), &l_empty, x2.raw(), &x2_0d_at_len, false).unwrap();
    assert_eq!(st.len(), 0);
    assert_eq!(lo.shape().as_slice(), &[0]);
    let err = dev.isin(empty_buf.raw(), &l_empty, x2.raw(), &raw(vec![4, 1], vec![1], 0), false).unwrap_err();
    assert!(error_text(&err).contains(&format!("{label} isin x2: shape and stride lengths differ")), "{err:?}");
    let err = dev.isin(empty_buf.raw(), &l_empty, x2.raw(), &raw(vec![4], vec![1], 5), false).unwrap_err();
    assert!(error_text(&err).contains(&format!("{label} isin x2: input offset 5 exceeds buffer length 4")), "{err:?}");

    // n1 > 0, m == 0: x1 is validated even though nothing is read; x2 empty skips bounds.
    let empty_x2_buf = rt::asarray((Vec::<i32>::new(), &dev));
    let l_empty_x2 = raw(vec![0], vec![1], 0);
    let x2_huge_empty = raw(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0);
    let (out, lo) = direct_isin_raw(&dev, x1.raw(), &l1_ok, empty_x2_buf.raw(), &x2_huge_empty, true).unwrap();
    assert_eq!(lo.shape().as_slice(), &[4]);
    assert_eq!(host_logical(&out), vec![true; 4]);
    let (out, _) = direct_isin_raw(&dev, x1.raw(), &l1_ok, empty_x2_buf.raw(), &l_empty_x2, false).unwrap();
    assert_eq!(host_logical(&out), vec![false; 4]);
    let err = call_err(x1.raw(), &raw(vec![5], vec![1], 0), empty_x2_buf.raw(), &l_empty_x2);
    assert!(
        error_text(&err).contains(&format!("{label} isin x1: input layout addresses up to 5, buffer length 4")),
        "{err:?}"
    );
    let err = call_err(x1.raw(), &raw(vec![2, 2], vec![1, 1], 0), empty_x2_buf.raw(), &l_empty_x2);
    assert!(error_text(&err).contains("Either stride be zero, or stride too small"), "{err:?}");
    let err = call_err(x1.raw(), &raw(vec![3], vec![-1], 1), empty_x2_buf.raw(), &l_empty_x2);
    assert!(is_out_of_range(&err), "got {err:?}");
    let err = dev.isin(x1.raw(), &l1_ok, empty_x2_buf.raw(), &raw(vec![0, 1], vec![1], 0), false).unwrap_err();
    assert!(is_layout_error(&err), "got {err:?}");

    // Precedence: x1 structure > x2 structure > x1 offset > x2 offset > x1 overlap/bounds >
    // x2 overlap/bounds.
    let err = call_err(x1.raw(), &raw(vec![4, 1], vec![1], 0), x2.raw(), &raw(vec![4], vec![1], 5));
    assert!(error_text(&err).contains("isin x1: shape and stride lengths differ"), "{err:?}");
    let err = call_err(x1.raw(), &raw(vec![4], vec![1], 5), x2.raw(), &raw(vec![4, 1], vec![1], 0));
    assert!(error_text(&err).contains("isin x2: shape and stride lengths differ"), "{err:?}");
    let err = call_err(x1.raw(), &raw(vec![4], vec![1], 5), x2.raw(), &raw(vec![4], vec![1], 5));
    assert!(error_text(&err).contains("isin x1: input offset"), "{err:?}");
    let err = call_err(x1.raw(), &raw(vec![2, 2], vec![1, 1], 0), x2.raw(), &raw(vec![4], vec![1], 5));
    assert!(error_text(&err).contains("isin x2: input offset"), "{err:?}");
    let err = call_err(x1.raw(), &raw(vec![5], vec![1], 0), x2.raw(), &raw(vec![2, 2], vec![1, 1], 0));
    assert!(error_text(&err).contains("isin x1: input layout addresses"), "{err:?}");
    let err = call_err(x1.raw(), &raw(vec![2, 2], vec![1, 1], 0), x2.raw(), &raw(vec![2, 2], vec![1, 1], 0));
    assert!(error_text(&err).contains("Either stride be zero, or stride too small"), "{err:?}");
    let err = call_err(x1.raw(), &l1_ok, x2.raw(), &raw(vec![5], vec![1], 0));
    assert!(error_text(&err).contains("isin x2: input layout addresses"), "{err:?}");
    let err = call_err(x1.raw(), &raw(vec![4], vec![1], 2), x2.raw(), &l2_ok);
    assert!(error_text(&err).contains("isin x1: input layout addresses up to 6, buffer length 4"), "{err:?}");

    // Validation errors leave inputs untouched (canaries).
    assert_eq!(host_logical(&x1), x1_host);
    assert_eq!(host_logical(&x2), x2_host);

    // Huge broadcast x2 (f64, m = isize::MAX): validation passes, the checked
    // byte-size multiply overflows and maps to MemoryError with no panic.
    let x1f = rt::tensor_from_nested!([1.0f64, 2.0, 3.0], &dev);
    let x2f = rt::tensor_from_nested!([2.0f64], &dev);
    let huge_broadcast = raw(vec![isize::MAX as usize], vec![0], 0);
    let err = dev.isin(x1f.raw(), x1f.layout(), x2f.raw(), &huge_broadcast, false).unwrap_err();
    assert!(is_memory_error(&err), "huge broadcast allocation should be MemoryError, got {err:?}");
    assert_eq!(host_logical(&x1f), vec![1.0, 2.0, 3.0]);
    assert_eq!(host_logical(&x2f), vec![2.0]);
}

fn expected_4(invert: bool) -> Vec<bool> {
    // x1 = [10, 20, 30, 40], x2 = [20, 35, 10] (or 2-D permutation).
    let mut v = vec![true, true, false, false];
    if invert {
        for x in &mut v {
            *x = !*x;
        }
    }
    v
}

#[test]
fn test_isin_pending_producers_and_g3() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let d2 = d1.new_stream_f().unwrap();

    // Non-pending foreign-stream matrix both directions: outputs are recorded on the execution
    // stream and logical values are correct after synchronizing both streams.
    let x1_on_d1 = rt::tensor_from_nested!([10i32, 20, 30, 40], &d1);
    let x2_on_d2 = rt::tensor_from_nested!([20i32, 35, 10], &d2);
    let (out, _) =
        direct_isin_raw(&d1, x1_on_d1.raw(), x1_on_d1.layout(), x2_on_d2.raw(), x2_on_d2.layout(), false).unwrap();
    assert!(Arc::ptr_eq(out.device().stream(), d1.stream()), "direct output not recorded on d1");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&out), expected_4(false));

    let x2_on_d1 = rt::tensor_from_nested!([20i32, 35, 10], &d1);
    let (out, _) =
        direct_isin_raw(&d2, x1_on_d1.raw(), x1_on_d1.layout(), x2_on_d1.raw(), x2_on_d1.layout(), true).unwrap();
    assert!(Arc::ptr_eq(out.device().stream(), d2.stream()), "direct output not recorded on d2");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&out), expected_4(true));

    let mut w1 = rt::asarray((vec![10i32, 20, 30, 40], &d1));
    let w2 = rt::asarray((vec![20i32, 35, 10], &d2));
    w1.device_mut().set_stream(d2.stream().clone());
    let out = w1.isin(&w2, false);
    assert!(Arc::ptr_eq(out.device().stream(), d2.stream()), "wrapper output not on d2");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&out), expected_4(false));

    let mut v1 = rt::asarray((vec![10i32, 20, 30, 40], &d2));
    let v2 = rt::asarray((vec![20i32, 35, 10], &d1));
    v1.device_mut().set_stream(d1.stream().clone());
    let out = v1.isin(&v2, true);
    assert!(Arc::ptr_eq(out.device().stream(), d1.stream()), "wrapper output not on d1");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&out), expected_4(true));

    // Warm the 2-D gather/copy path and 1-D offset-window copy path so first-use JIT work is not
    // attributed to the pending-producer watchdog below.
    {
        let warm_x1 = rt::asarray((vec![10i32, 20, 30, 40], [2usize, 2], &d1));
        let warm_x2 = rt::asarray((vec![20i32, 35, 10, 50], [2usize, 2], &d1));
        let _ = direct_isin_raw(&d2, warm_x1.raw(), warm_x1.layout(), warm_x2.raw(), warm_x2.layout(), false).unwrap();
        d1.synchronize();
        d2.synchronize();
        let warm_buf = rt::asarray((vec![10i32, 20, 30, 40, 50, 60, 70, 80, 90, 100], &d1));
        let l1 = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let l2 = Layout::<IxD>::new(vec![4], vec![1], 2).unwrap();
        let _ = direct_isin_raw(&d2, warm_buf.raw(), &l1, warm_buf.raw(), &l2, false).unwrap();
        d1.synchronize();
        d2.synchronize();
    }

    #[cfg(feature = "alloc_trace")]
    let live_before_rounds = crate::witness_live();
    for round in 0..3 {
        let invert = round % 2 == 0;

        // Wrapper: both operands pending on d1, execution on d2 (foreign stream), 1-D x2.
        {
            let a: Tensor<i32, _> = rt::zeros(([4usize], &d1));
            let fresh_a = rt::asarray((vec![10i32, 20, 30, 40], &d1));
            let k: Tensor<i32, _> = rt::zeros(([3usize], &d1));
            let fresh_k = rt::asarray((vec![20i32, 35, 10], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_isin_stream_until_release(&d1, flag.clone());
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    a_ptr,
                    fresh_a_ptr,
                    4 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    k_ptr,
                    fresh_k_ptr,
                    3 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            let returned = Arc::new(AtomicBool::new(false));
            let (timed_out, watchdog) = spawn_isin_watchdog(flag.clone(), returned.clone());
            let mut a = a;
            a.device_mut().set_stream(d2.stream().clone());
            let result = a.isin(&k, invert);
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(!timed_out.load(Ordering::SeqCst), "wrapper isin blocked on pending producers (round {round})");
            assert!(Arc::ptr_eq(result.device().stream(), d2.stream()), "wrapper output not on d2");
            drop(a);
            drop(k);
            let probe = d2.ordinal_obj().context().new_event(None).unwrap();
            probe.record(d2.stream().inner()).unwrap();
            let deadline = Instant::now() + Duration::from_millis(50);
            while !probe.try_is_complete().unwrap() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let ran_before_release = probe.try_is_complete().unwrap();
            drop(release);
            d1.synchronize();
            d2.synchronize();
            drop(fresh_a);
            drop(fresh_k);
            assert!(!ran_before_release, "wrapper isin ran before pending producers released (round {round})");
            assert_eq!(host_logical(&result), expected_4(invert));
        }

        // Direct: both operands pending on d1, execution on d2, 2-D x1 and x2 (async x1
        // metadata and a 2-D gather).
        {
            let a: Tensor<i32, _> = rt::zeros(([2usize, 2], &d1));
            let fresh_a = rt::asarray((vec![10i32, 20, 30, 40], [2usize, 2], &d1));
            let k: Tensor<i32, _> = rt::zeros(([2usize, 2], &d1));
            let fresh_k = rt::asarray((vec![20i32, 35, 10, 50], [2usize, 2], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_isin_stream_until_release(&d1, flag.clone());
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    a_ptr,
                    fresh_a_ptr,
                    4 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    k_ptr,
                    fresh_k_ptr,
                    4 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            let returned = Arc::new(AtomicBool::new(false));
            let (timed_out, watchdog) = spawn_isin_watchdog(flag.clone(), returned.clone());
            let la = a.layout().clone();
            let lk = k.layout().clone();
            let (result, lo) = direct_isin_raw(&d2, a.raw(), &la, k.raw(), &lk, invert).unwrap();
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(!timed_out.load(Ordering::SeqCst), "direct isin blocked on pending producers (round {round})");
            assert!(Arc::ptr_eq(result.device().stream(), d2.stream()), "direct output not on d2");
            assert_eq!(lo.shape().as_slice(), &[2, 2]);
            drop(a);
            drop(k);
            let probe = d2.ordinal_obj().context().new_event(None).unwrap();
            probe.record(d2.stream().inner()).unwrap();
            let deadline = Instant::now() + Duration::from_millis(50);
            while !probe.try_is_complete().unwrap() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let ran_before_release = probe.try_is_complete().unwrap();
            drop(release);
            d1.synchronize();
            d2.synchronize();
            drop(fresh_a);
            drop(fresh_k);
            assert!(!ran_before_release, "direct isin ran before pending producers released (round {round})");
            assert_eq!(host_logical(&result), expected_4(invert));
        }

        // (B) Reverse foreign direction: both operands pending on d2, execution on d1, wrapper.
        {
            let a: Tensor<i32, _> = rt::zeros(([4usize], &d2));
            let fresh_a = rt::asarray((vec![10i32, 20, 30, 40], &d2));
            let k: Tensor<i32, _> = rt::zeros(([3usize], &d2));
            let fresh_k = rt::asarray((vec![20i32, 35, 10], &d2));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d2.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_isin_stream_until_release(&d2, flag.clone());
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    a_ptr,
                    fresh_a_ptr,
                    4 * std::mem::size_of::<i32>(),
                    d2.stream().inner().cu_stream(),
                )
                .unwrap();
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    k_ptr,
                    fresh_k_ptr,
                    3 * std::mem::size_of::<i32>(),
                    d2.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            let returned = Arc::new(AtomicBool::new(false));
            let (timed_out, watchdog) = spawn_isin_watchdog(flag.clone(), returned.clone());
            let mut a = a;
            a.device_mut().set_stream(d1.stream().clone());
            let result = a.isin(&k, invert);
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(
                !timed_out.load(Ordering::SeqCst),
                "reverse wrapper isin blocked on pending producers (round {round})"
            );
            assert!(Arc::ptr_eq(result.device().stream(), d1.stream()), "reverse wrapper output not on d1");
            drop(a);
            drop(k);
            let probe = d1.ordinal_obj().context().new_event(None).unwrap();
            probe.record(d1.stream().inner()).unwrap();
            let deadline = Instant::now() + Duration::from_millis(50);
            while !probe.try_is_complete().unwrap() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let ran_before_release = probe.try_is_complete().unwrap();
            drop(release);
            d2.synchronize();
            d1.synchronize();
            drop(fresh_a);
            drop(fresh_k);
            assert!(!ran_before_release, "reverse wrapper isin ran before pending producers released (round {round})");
            assert_eq!(host_logical(&result), expected_4(invert));
        }

        // (G3a) m == 0: pending x1 must not be guarded; the constant membership kernel and the
        // result become ready while the x1 producer is still held.
        {
            let a: Tensor<i32, _> = rt::zeros(([4usize], &d1));
            let fresh_a = rt::asarray((vec![10i32, 20, 30, 40], &d1));
            let empty_x2: Tensor<i32, _> = rt::zeros(([0usize], &d2));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_isin_stream_until_release(&d1, flag.clone());
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    a_ptr,
                    fresh_a_ptr,
                    4 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            let returned = Arc::new(AtomicBool::new(false));
            let (timed_out, watchdog) = spawn_isin_watchdog(flag.clone(), returned.clone());
            let mut a = a;
            a.device_mut().set_stream(d2.stream().clone());
            let result = a.isin(&empty_x2, false);
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(!timed_out.load(Ordering::SeqCst), "m==0 isin blocked on unread pending x1 (round {round})");
            assert!(Arc::ptr_eq(result.device().stream(), d2.stream()));
            drop(a);
            let probe = d2.ordinal_obj().context().new_event(None).unwrap();
            probe.record(d2.stream().inner()).unwrap();
            let deadline = Instant::now() + Duration::from_millis(500);
            while !probe.try_is_complete().unwrap() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let ready_before_release = probe.try_is_complete().unwrap();
            assert!(ready_before_release, "m==0 isin result waited for unread pending x1 producer (round {round})");
            assert_eq!(host_logical(&result), vec![false; 4]);
            drop(release);
            d1.synchronize();
            d2.synchronize();
            drop(fresh_a);
        }

        // (G3b) n1 == 0: pending x2 must not be guarded; the empty output is returned without
        // waiting for the foreign producer.
        {
            let x1_empty: Tensor<i32, _> = rt::zeros(([0usize], &d2));
            let k: Tensor<i32, _> = rt::zeros(([3usize], &d1));
            let fresh_k = rt::asarray((vec![20i32, 35, 10], &d1));
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_isin_stream_until_release(&d1, flag.clone());
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    k_ptr,
                    fresh_k_ptr,
                    3 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            let returned = Arc::new(AtomicBool::new(false));
            let (timed_out, watchdog) = spawn_isin_watchdog(flag.clone(), returned.clone());
            let result = x1_empty.isin(&k, true);
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(!timed_out.load(Ordering::SeqCst), "n1==0 isin blocked on unread pending x2 (round {round})");
            assert!(Arc::ptr_eq(result.device().stream(), d2.stream()));
            assert_eq!(result.shape().as_slice(), &[0]);
            drop(k);
            let probe = d2.ordinal_obj().context().new_event(None).unwrap();
            probe.record(d2.stream().inner()).unwrap();
            let deadline = Instant::now() + Duration::from_millis(500);
            while !probe.try_is_complete().unwrap() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(
                probe.try_is_complete().unwrap(),
                "n1==0 isin empty result waited for unread pending x2 producer (round {round})"
            );
            drop(release);
            d1.synchronize();
            d2.synchronize();
            drop(fresh_k);
        }

        // (Alias + pending) One pending allocation on d2 serves as both x1 and x2 windows;
        // execution on d1; both read guards wait for the shared producer, and canaries survive.
        {
            let buf: Tensor<i32, _> = rt::zeros(([10usize], &d2));
            let fresh = rt::asarray((vec![10i32, 20, 30, 40, 50, 60, 70, 80, 90, 100], &d2));
            let buf_ptr = buf.storage().raw().device_ptr() as u64;
            let fresh_ptr = fresh.storage().raw().device_ptr() as u64;
            d2.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_isin_stream_until_release(&d2, flag.clone());
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    buf_ptr,
                    fresh_ptr,
                    10 * std::mem::size_of::<i32>(),
                    d2.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            let returned = Arc::new(AtomicBool::new(false));
            let (timed_out, watchdog) = spawn_isin_watchdog(flag.clone(), returned.clone());
            let l1 = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
            let l2 = Layout::<IxD>::new(vec![4], vec![1], 2).unwrap();
            let (result, _) = direct_isin_raw(&d1, buf.raw(), &l1, buf.raw(), &l2, false).unwrap();
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(!timed_out.load(Ordering::SeqCst), "alias pending isin blocked on producer (round {round})");
            assert!(Arc::ptr_eq(result.device().stream(), d1.stream()));
            drop(buf);
            let probe = d1.ordinal_obj().context().new_event(None).unwrap();
            probe.record(d1.stream().inner()).unwrap();
            let deadline = Instant::now() + Duration::from_millis(50);
            while !probe.try_is_complete().unwrap() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let ran_before_release = probe.try_is_complete().unwrap();
            drop(release);
            d2.synchronize();
            d1.synchronize();
            drop(fresh);
            assert!(!ran_before_release, "alias pending isin ran before producer release (round {round})");
            assert_eq!(host_logical(&result), vec![false, false, true, true]);
        }

        #[cfg(feature = "alloc_trace")]
        assert_eq!(crate::witness_live(), live_before_rounds, "pending-drop round {round} retained a live buffer");
    }
}

/// The long sort tier allocates keys and positions scratch before the membership
/// launch. Those temporaries must not reintroduce a host-blocking driver free
/// while the execution stream is gated by a pending foreign producer.
#[test]
fn test_isin_long_sort_pending_producer() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let d2 = d1.new_stream_f().unwrap();

    // Warm the long-tier sort and membership kernels outside the watchdog.
    {
        let warm_x1 = rt::asarray((vec![10i32, 20, 30, 513], &d1));
        let warm_x2 = rt::arange((513i32, &d1));
        let warm =
            direct_isin_raw(&d2, warm_x1.raw(), warm_x1.layout(), warm_x2.raw(), warm_x2.layout(), false).unwrap().0;
        d1.synchronize();
        d2.synchronize();
        assert_eq!(host_logical(&warm), vec![true, true, true, false]);
    }

    let x1: Tensor<i32, _> = rt::zeros(([4usize], &d1));
    let fresh_x1 = rt::asarray((vec![10i32, 20, 30, 513], &d1));
    let x2: Tensor<i32, _> = rt::zeros(([513usize], &d1));
    let fresh_x2 = rt::arange((513i32, &d1));
    let x1_ptr = x1.storage().raw().device_ptr() as u64;
    let x2_ptr = x2.storage().raw().device_ptr() as u64;
    let fresh_x1_ptr = fresh_x1.storage().raw().device_ptr() as u64;
    let fresh_x2_ptr = fresh_x2.storage().raw().device_ptr() as u64;
    d1.synchronize();

    let flag = Arc::new(AtomicBool::new(false));
    let release = hold_isin_stream_until_release(&d1, flag.clone());
    unsafe {
        crate::backend::cudarc::driver::result::memcpy_dtod_async(
            x1_ptr,
            fresh_x1_ptr,
            4 * std::mem::size_of::<i32>(),
            d1.stream().inner().cu_stream(),
        )
        .unwrap();
        crate::backend::cudarc::driver::result::memcpy_dtod_async(
            x2_ptr,
            fresh_x2_ptr,
            513 * std::mem::size_of::<i32>(),
            d1.stream().inner().cu_stream(),
        )
        .unwrap();
    }

    let returned = Arc::new(AtomicBool::new(false));
    let (timed_out, watchdog) = spawn_isin_watchdog(flag.clone(), returned.clone());
    let l1 = x1.layout().clone();
    let l2 = x2.layout().clone();
    let (result, _) = direct_isin_raw(&d2, x1.raw(), &l1, x2.raw(), &l2, false).unwrap();
    returned.store(true, Ordering::SeqCst);
    watchdog.join().unwrap();
    assert!(!timed_out.load(Ordering::SeqCst), "long-sort isin blocked on a pending producer");
    assert!(Arc::ptr_eq(result.device().stream(), d2.stream()), "long-sort output not on d2");

    let probe = d2.ordinal_obj().context().new_event(None).unwrap();
    probe.record(d2.stream().inner()).unwrap();
    let deadline = Instant::now() + Duration::from_millis(50);
    while !probe.try_is_complete().unwrap() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    let ran_before_release = probe.try_is_complete().unwrap();
    drop(release);
    d1.synchronize();
    d2.synchronize();
    drop(x1);
    drop(x2);
    drop(fresh_x1);
    drop(fresh_x2);
    assert!(!ran_before_release, "long-sort isin ran before pending producers released");
    assert_eq!(host_logical(&result), vec![true, true, true, false]);
}

#[cfg(feature = "alloc_trace")]
#[test]
fn test_isin_churn_and_alloc() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let label = crate::DEVICE_LABEL;

    let x1 = rt::tensor_from_nested!([3i32, 1, 4, 1, 5, 9], &dev);
    let x1_2d = rt::tensor_from_nested!([[3i32, 1, 4], [1, 5, 9]], &dev);
    let x2 = rt::tensor_from_nested!([9i32, 1, 2, 1], &dev);
    let x2_2d = rt::tensor_from_nested!([[9i32, 1], [2, 1]], &dev);
    let x2_one = rt::tensor_from_nested!([1i32], &dev);
    let empty_x2: Tensor<i32, _> = rt::zeros(([0], &dev));
    let empty_x1: Tensor<i32, _> = rt::zeros(([0], &dev));
    let scalar = rt::asarray((vec![1i32], &dev)).into_shape([] as [usize; 0]);
    let x2_long = rt::arange((600i32, &dev));
    let x1_small = rt::tensor_from_nested!([3i32, 600, -1], &dev);

    // Successful routes: full gather+sort+membership, metadata (2-D), invert, m==0, m==1,
    // n1==0, 0-D, long-tier scratch, direct and alias all leave exactly the output live.
    witness!(1, "wrapper isin full route keeps one output buffer", rt::isin(&x1, &x2, false));
    witness!(1, "wrapper isin invert keeps one output buffer", rt::isin(&x1, &x2, true));
    witness!(
        1,
        "wrapper isin 2-D x2 keeps one output buffer (metadata transient released)",
        rt::isin(&x1_2d, &x2_2d, false)
    );
    witness!(1, "wrapper isin m==1 keeps one output buffer", rt::isin(&x1, &x2_one, false));
    witness!(1, "wrapper isin m==0 keeps one output buffer", rt::isin(&x1, &empty_x2, true));
    witness!(1, "wrapper isin n1==0 keeps one zero-length output buffer", rt::isin(&empty_x1, &x2, false));
    witness!(1, "wrapper isin 0-D x1 keeps one output buffer", rt::isin(&scalar, &x2, false));
    witness!(1, "wrapper isin long-tier scratch released", rt::isin(&x1_small, &x2_long, false));
    let bcast_owner = rt::tensor_from_nested!([[9i32, 1]], &dev);
    let bcast_x2 = bcast_owner.broadcast_to(vec![2, 2]);
    witness!(1, "wrapper isin broadcast x2 (expanded gather) releases scratch", rt::isin(&x1, &bcast_x2, false));

    // Direct calls: output only (gather, sorted storage, metadata and guards released on enqueue).
    witness!(1, "direct isin keeps one output buffer", dev.isin(x1.raw(), x1.layout(), x2.raw(), x2.layout(), false));
    witness!(
        1,
        "direct isin 2-D x1/x2 keeps one output buffer",
        dev.isin(x1_2d.raw(), x1_2d.layout(), x2_2d.raw(), x2_2d.layout(), false)
    );
    witness!(
        1,
        "direct isin m==1 keeps one output buffer",
        dev.isin(x1.raw(), x1.layout(), x2_one.raw(), x2_one.layout(), false)
    );
    witness!(
        1,
        "direct isin m==0 keeps one output buffer",
        dev.isin(x1.raw(), x1.layout(), empty_x2.raw(), empty_x2.layout(), false)
    );
    witness!(
        1,
        "direct isin long-tier scratch released",
        dev.isin(x1_small.raw(), x1_small.layout(), x2_long.raw(), x2_long.layout(), false)
    );
    let empty_buf = rt::asarray((Vec::<i32>::new(), &dev));
    let huge_empty = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0) };
    witness!(
        1,
        "huge empty direct isin keeps one zero-length output buffer",
        dev.isin(empty_buf.raw(), &huge_empty, x2.raw(), x2.layout(), false)
    );
    witness!(
        1,
        "alias direct isin keeps one output buffer",
        dev.isin(x1.raw(), x1.layout(), x1.raw(), &Layout::<IxD>::new(vec![4], vec![1], 1).unwrap(), false)
    );

    // Validation errors allocate nothing.
    let mismatch = unsafe { Layout::<IxD>::new_unchecked(vec![4, 1], vec![1], 0) };
    witness!(
        0,
        "shape/stride mismatch allocates nothing",
        dev.isin(x1.raw(), &mismatch, x2.raw(), x2.layout(), false).unwrap_err()
    );
    let offset = unsafe { Layout::<IxD>::new_unchecked(vec![4], vec![1], 5) };
    witness!(
        0,
        "offset error allocates nothing",
        dev.isin(x1.raw(), &offset, x2.raw(), x2.layout(), false).unwrap_err()
    );
    let overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 2], vec![1, 1], 0) };
    witness!(
        0,
        "overlap error allocates nothing",
        dev.isin(x1.raw(), x1.layout(), x2.raw(), &overlap, false).unwrap_err()
    );
    let upper = unsafe { Layout::<IxD>::new_unchecked(vec![5], vec![1], 0) };
    witness!(
        0,
        "upper-bound error allocates nothing",
        dev.isin(x1.raw(), x1.layout(), x2.raw(), &upper, false).unwrap_err()
    );
    let neg = unsafe { Layout::<IxD>::new_unchecked(vec![3], vec![-1], 1) };
    witness!(
        0,
        "negative-min error allocates nothing",
        dev.isin(x1.raw(), &neg, x2.raw(), x2.layout(), false).unwrap_err()
    );
    witness!(
        0,
        "empty x1 + structural x2 error allocates nothing",
        dev.isin(empty_x1.raw(), empty_x1.layout(), x2.raw(), &mismatch, false).unwrap_err()
    );
    let upper_x1 = unsafe { Layout::<IxD>::new_unchecked(vec![7], vec![1], 0) };
    witness!(
        0,
        "m==0 + x1 bounds error allocates nothing",
        dev.isin(x1.raw(), &upper_x1, empty_x2.raw(), empty_x2.layout(), false).unwrap_err()
    );
    let huge_nonempty = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2], vec![0, 0], 0) };
    witness!(
        0,
        "huge nonempty shape error allocates nothing",
        dev.isin(x1.raw(), &huge_nonempty, x2.raw(), x2.layout(), false).unwrap_err()
    );

    // Huge broadcast x2: validation passes, the checked gather allocation multiply
    // overflows, nothing stays live.
    let x1f = rt::tensor_from_nested!([1.0f64, 2.0, 3.0], &dev);
    let x2f = rt::tensor_from_nested!([2.0f64], &dev);
    let huge_broadcast = unsafe { Layout::<IxD>::new_unchecked(vec![isize::MAX as usize], vec![0], 0) };
    witness!(
        0,
        "huge broadcast x2 MemoryError leaves nothing live",
        dev.isin(x1f.raw(), x1f.layout(), x2f.raw(), &huge_broadcast, false).unwrap_err()
    );

    // Churn: mixed routes/invert, wrapper + associated + direct, empty/huge-empty/error paths,
    // with the live-buffer count back at baseline after each batch.
    let baseline = crate::witness_live();
    for round in 0..16 {
        let invert = round % 2 == 0;
        let out = rt::isin(&x1, &x2, invert);
        assert_eq!(host_logical(&out), cpu_isin_expected(&[3, 1, 4, 1, 5, 9], &[9, 1, 2, 1], invert));
        drop(out);
        let out = x1.isin(&x2, invert);
        assert_eq!(host_logical(&out), cpu_isin_expected(&[3, 1, 4, 1, 5, 9], &[9, 1, 2, 1], invert));
        drop(out);
        let out = rt::isin(&x1, &empty_x2, invert);
        assert_eq!(host_logical(&out), vec![invert; 6]);
        drop(out);
        let out = rt::isin(&empty_x1, &x2, invert);
        assert_eq!(out.shape().as_slice(), &[0]);
        drop(out);
        let out = rt::isin(&x1_2d, &x2_2d, invert);
        assert_eq!(host_logical(&out), cpu_isin_expected(&[3, 1, 4, 1, 5, 9], &[9, 1, 2, 1], invert));
        drop(out);
        let (st, lo) = dev.isin(x1.raw(), x1.layout(), x2.raw(), x2.layout(), invert).unwrap();
        assert_eq!(lo.shape().as_slice(), &[6]);
        drop((st, lo));
        let err = dev.isin(x1.raw(), &mismatch, x2.raw(), x2.layout(), invert).unwrap_err();
        assert!(is_layout_error(&err), "got {err:?}");
        assert!(error_text(&err).contains(&format!("{label} isin x1: shape and stride lengths differ")));
        let (st, lo) = dev.isin(empty_buf.raw(), &huge_empty, x2.raw(), x2.layout(), false).unwrap();
        assert_eq!(st.len(), 0);
        assert_eq!(lo.shape().as_slice(), &[usize::MAX, 2, 0]);
        drop((st, lo));
        assert_eq!(crate::witness_live(), baseline, "churn round {round} retained a live buffer");
    }
    assert_eq!(crate::witness_live(), baseline, "churn retained a live buffer");
}

unsafe extern "C" fn hold_isin_stream(arg: *mut std::ffi::c_void) {
    let flag = unsafe { &*(arg as *const AtomicBool) };
    while !flag.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

struct IsinStreamRelease(Arc<AtomicBool>);

impl Drop for IsinStreamRelease {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn hold_isin_stream_until_release(device: &DeviceCuda, flag: Arc<AtomicBool>) -> IsinStreamRelease {
    unsafe {
        #[cfg(not(rstsr_hip))]
        crate::backend::cudarc::driver::result::stream::launch_host_function(
            device.stream().inner().cu_stream(),
            hold_isin_stream,
            Arc::as_ptr(&flag) as *mut std::ffi::c_void,
        )
        .unwrap();
        #[cfg(rstsr_hip)]
        hiprc::hip::sys::hipLaunchHostFunc(
            device.stream().inner().cu_stream(),
            Some(hold_isin_stream),
            Arc::as_ptr(&flag) as *mut std::ffi::c_void,
        )
        .result()
        .unwrap();
    }
    IsinStreamRelease(flag)
}

/// Releases a held producer gate and reports `timed_out = true` if `returned` was not set within
/// 500 ms; this turns a blocking implementation into a test failure instead of a hang.
fn spawn_isin_watchdog(
    flag: Arc<AtomicBool>,
    returned: Arc<AtomicBool>,
) -> (Arc<AtomicBool>, std::thread::JoinHandle<()>) {
    let timed_out = Arc::new(AtomicBool::new(false));
    let timed_out_c = timed_out.clone();
    let handle = std::thread::spawn(move || {
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(500) {
            if returned.load(Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if !returned.load(Ordering::SeqCst) {
            timed_out_c.store(true, Ordering::SeqCst);
            flag.store(true, Ordering::SeqCst);
        }
    });
    (timed_out, handle)
}
