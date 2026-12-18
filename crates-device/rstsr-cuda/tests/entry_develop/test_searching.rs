//! Direct and end-to-end development tests for `searchsorted` on CUDA and HIP.
//!
//! Public wrappers are exercised against the CPU serial oracle; direct device-trait calls cover
//! arbitrary raw layouts, rank-0/rank-1/rank-2/rank-N `x2`, complex and half dtypes, host sorter
//! semantics, validation order/error kinds, foreign streams with pending producers, empty/huge
//! shapes, grid-stride and `alloc_trace` buffer counts. Shared with HIP by symlink.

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

fn is_value_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_))
}

fn is_out_of_range(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::ValueOutOfRange(_))
}

fn is_device_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::DeviceError(_))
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

/// CPU serial oracle: positions for the logical `x2` values against the already-sorted sequence
/// `x1_sorted`, returned in row-major logical order.
fn cpu_search_expected<T>(x1_sorted: &[T], x2_logical: &[T], side: &str) -> Vec<usize>
where
    T: Clone + ExtSortCmp + Send + Sync + 'static,
    DeviceCpuSerial: DeviceAPI<T>
        + DeviceRawAPI<T, Raw = Vec<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<usize, Raw = Vec<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = Vec<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<usize>
        + OpSearchSortedAPI<T, T, IxD>,
{
    let cpu = DeviceCpuSerial::default();
    let x1 = rt::asarray((x1_sorted, &cpu));
    let x2 = rt::asarray((x2_logical, &cpu));
    rt::searchsorted(&x1, &x2, side).to_vec()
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
/// returned layout is the logical one. The returned tensor only owns the raw allocation.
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

/// Direct `searchsorted` on raw buffers/layouts, returning the owned output tensor and layout.
#[allow(clippy::too_many_arguments)]
fn direct_search_raw<T, D2>(
    dev: &DeviceCuda,
    x1: &CudaBuffer<T>,
    l1: &Layout<IxD>,
    x2: &CudaBuffer<T>,
    l2: &Layout<D2>,
    side_right: bool,
    sorter: Option<&[usize]>,
) -> Result<(Tensor<usize, DeviceCuda, IxD>, Layout<IxD>)>
where
    T: CudaSortCmp,
    D2: DimAPI,
    DeviceCuda: OpSearchSortedAPI<T, T, D2>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceCreationAnyAPI<usize>
        + DeviceAPI<T>
        + DeviceAPI<usize>,
{
    let (st, lo) = dev.searchsorted(x1, l1, x2, l2, side_right, sorter)?;
    let out = Tensor::new_f(st, lo.clone())?;
    Ok((out, lo))
}

#[test]
fn searching_public_wrappers_and_edges() {
    require_device!();
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(RowMajor);

    let x1 = rt::tensor_from_nested!([1, 3, 5], &dev);
    let x2 = rt::tensor_from_nested!([0, 3, 6], &dev);
    assert_eq!(rt::searchsorted(&x1, &x2, "left").to_vec(), vec![0, 1, 3]);
    assert_eq!(rt::searchsorted(&x1, &x2, "right").to_vec(), vec![0, 2, 3]);
    assert_eq!(rt::searchsorted(&x1, &x2, "left").to_vec(), cpu_search_expected(&[1, 3, 5], &[0, 3, 6], "left"));
    assert_eq!(x1.searchsorted(&x2, ()).to_vec(), vec![0, 1, 3]);
    assert_eq!(x1.searchsorted(&x2, None).to_vec(), vec![0, 1, 3]);
    assert_eq!(x1.searchsorted(&x2, "right".to_string()).to_vec(), vec![0, 2, 3]);
    assert_eq!(x1.searchsorted(&x2, &"right".to_string()).to_vec(), vec![0, 2, 3]);
    assert_eq!(x1.searchsorted(&x2, SearchSide::Left).to_vec(), vec![0, 1, 3]);
    assert_eq!(x1.searchsorted(&x2, SearchSide::from(true)).to_vec(), vec![0, 2, 3]);
    let identity = vec![0usize, 1, 2];
    assert_eq!(x1.searchsorted(&x2, &identity).to_vec(), vec![0, 1, 3]);
    assert_eq!(x1.searchsorted(&x2, identity.clone()).to_vec(), vec![0, 1, 3]);
    assert_eq!(x1.searchsorted(&x2, (SearchSide::Right, identity.clone())).to_vec(), vec![0, 2, 3]);
    assert_eq!(x1.searchsorted(&x2, ("left", identity)).to_vec(), vec![0, 1, 3]);
    assert_eq!(x1.searchsorted(&x2, SearchSortedArgs { side: SearchSide::Right, sorter: None }).to_vec(), vec![
        0, 2, 3
    ]);

    // 2-D x2 shape/values; x1[x2] unsorted keys are searched as-is.
    let x1b = rt::tensor_from_nested!([10, 20, 30, 40], &dev);
    let x2b = rt::tensor_from_nested!([[35, 10], [20, 45]], &dev);
    let out = rt::searchsorted(&x1b, &x2b, "left");
    assert_eq!(out.shape().as_slice(), &[2, 2]);
    assert_eq!(host_logical(&out), vec![3, 0, 1, 4]);
    assert_eq!(host_logical(&out), cpu_search_expected(&[10, 20, 30, 40], &[35, 10, 20, 45], "left"));

    // Nonempty 3-D x2 launches the same kernel with a rank-3 metadata pack.
    let x2_3d = rt::tensor_from_nested!([[[35, 10], [20, 45]], [[0, 50], [30, 25]]], &dev);
    let out3d = rt::searchsorted(&x1b, &x2_3d, "left");
    assert_eq!(out3d.shape().as_slice(), &[2, 2, 2]);
    assert_eq!(out3d.layout().offset(), 0);
    assert!(out3d.layout().c_contig());
    assert_eq!(host_logical(&out3d), cpu_search_expected(&[10, 20, 30, 40], &[35, 10, 20, 45, 0, 50, 30, 25], "left"));
    assert_eq!(host_logical(&out3d), vec![3, 0, 1, 4, 0, 4, 2, 2]);

    // 0-D x2 and scalar-indexed view with nonzero offset.
    let scalar = rt::asarray((vec![30i32], &dev)).into_shape([] as [usize; 0]);
    let out = rt::searchsorted(&x1b, &scalar, "left");
    assert_eq!(out.shape().as_slice(), &[] as &[usize]);
    assert_eq!(out.layout().offset(), 0);
    assert_eq!(out.to_scalar(), 2);
    let base = rt::tensor_from_nested!([10, 20, 30, 40, 50], &dev);
    let view = base.i((3,));
    assert_eq!(view.layout().offset(), 3);
    assert_eq!(rt::searchsorted(&x1b, &view, "left").to_scalar(), 3);
    assert_eq!(rt::searchsorted(&x1b, &view, "right").to_scalar(), 4);

    // Empty x1 -> zeros; empty x2 -> empty output; sorter validation still applies.
    let empty_x1: Tensor<i32, _> = rt::zeros(([0], &dev));
    assert_eq!(rt::searchsorted(&empty_x1, &x2, "left").to_vec(), vec![0, 0, 0]);
    assert_eq!(rt::searchsorted(&empty_x1, &x2, "right").to_vec(), vec![0, 0, 0]);
    let empty_x2: Tensor<i32, _> = rt::zeros(([0], &dev));
    let out = rt::searchsorted(&x1, &empty_x2, ());
    assert_eq!(out.shape().as_slice(), &[0]);
    assert_eq!(out.layout().offset(), 0);
    assert_eq!(rt::searchsorted(&empty_x1, &empty_x2, ()).shape().as_slice(), &[0]);

    // Wrapper validation: rank, side, sorter length/range; no panic.
    let x1_2d = rt::arange((6, &dev)).into_shape([2, 3]);
    let err = rt::searchsorted_f(&x1_2d, &x2, ()).unwrap_err();
    assert!(is_layout_error(&err), "got {err:?}");
    assert!(error_text(&err).contains("one-dimensional x1"));
    let err = rt::searchsorted_f(&x1, &x2, "middle").unwrap_err();
    assert!(is_value_error(&err), "got {err:?}");
    let err = rt::searchsorted_f(&x1, &x2, (SearchSide::Left, vec![0, 1])).unwrap_err();
    assert!(is_value_error(&err));
    assert!(error_text(&err).contains("same length as x1"));
    let err = rt::searchsorted_f(&x1, &x2, (SearchSide::Left, vec![0, 1, 3])).unwrap_err();
    assert!(is_value_error(&err));
    assert!(error_text(&err).contains("within x1 bounds"));
    let err = rt::searchsorted_f(&empty_x1, &x2, (SearchSide::Left, vec![0])).unwrap_err();
    assert!(is_value_error(&err));
    assert_eq!(rt::searchsorted(&empty_x1, &x2, (SearchSide::Left, Vec::<usize>::new())).to_vec(), vec![0, 0, 0]);

    // The key machinery rejects a kernel key whose fixed entry symbol is not defined in its
    // source (the renderer itself always emits `rstsr_searchsorted`).
    let bad_src = "extern \"C\" __global__ void rstsr_not_search() {}";
    let err = crate::backend::kernel::make_key(dev.ordinal_obj(), "rstsr_searchsorted", bad_src, &[]).unwrap_err();
    assert!(is_device_error(&err), "got {err:?}");
    assert!(error_text(&err).contains("not defined"), "got {err:?}");

    // Output layout follows the device default order; logical values agree.
    let mut dev_col = DeviceCuda::new(0);
    dev_col.set_default_order(ColMajor);
    let x1c = rt::tensor_from_nested!([0, 2, 4, 6], &dev_col);
    let x2c = rt::tensor_from_nested!([[7, 1, 5], [3, 9, 0]], &dev_col);
    let outc = rt::searchsorted(&x1c, &x2c, ());
    assert_eq!(outc.shape().as_slice(), &[2, 3]);
    assert_eq!(outc.layout().offset(), 0);
    assert_eq!(outc.layout().stride().as_slice(), &[1, 2]);
    assert!(outc.layout().f_contig());
    assert_eq!(host_logical(&outc), vec![4, 1, 3, 2, 4, 0]);
    let mut dev_row = DeviceCuda::new(0);
    dev_row.set_default_order(RowMajor);
    let x1r = rt::tensor_from_nested!([0, 2, 4, 6], &dev_row);
    let x2r = rt::tensor_from_nested!([[7, 1, 5], [3, 9, 0]], &dev_row);
    let outr = rt::searchsorted(&x1r, &x2r, ());
    assert_eq!(outr.layout().stride().as_slice(), &[3, 1]);
    assert!(outr.layout().c_contig());
    assert_eq!(host_logical(&outr), vec![4, 1, 3, 2, 4, 0]);
}

#[test]
fn searching_dtype_matrix_vs_cpu() {
    require_device!();
    let dev = DeviceCuda::new(0);

    fn check<T>(dev: &DeviceCuda, x1_sorted: Vec<T>, keys: Vec<T>)
    where
        T: CudaSortCmp + ExtSortCmp + Clone + Send + Sync + std::fmt::Debug + 'static,
        DeviceCuda: OpSearchSortedAPI<T, T, IxD>
            + DeviceRawAPI<T, Raw = CudaBuffer<T>>
            + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
            + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
            + DeviceCreationAnyAPI<usize>
            + DeviceAPI<T>
            + DeviceAPI<usize>
            + DeviceToCpuAPI<T>
            + DeviceCreationAnyAPI<T>
            + OpAssignArbitaryAPI<T, IxD, IxD>
            + OpAssignArbitaryAPI<usize, IxD, IxD>,
    {
        let x1 = rt::asarray((x1_sorted.clone(), dev));
        let x2 = rt::asarray((keys.clone(), dev));
        for side in ["left", "right"] {
            let out = rt::searchsorted(&x1, &x2, side);
            let got: Vec<usize> = crate::host_nd(&out);
            assert_eq!(got, cpu_search_expected(&x1_sorted, &keys, side), "{side} mismatch for {keys:?}");
        }
    }

    check(&dev, vec![false, false, true, true], vec![false, true, true]);
    check(&dev, vec![i8::MIN, -1, 0, 1, i8::MAX], vec![i8::MIN, 0, i8::MAX, -2, 2]);
    check(&dev, vec![i16::MIN, -1, 0, 1, i16::MAX], vec![i16::MIN, 0, i16::MAX, -2, 2]);
    check(&dev, vec![i32::MIN, -1, 0, 1, i32::MAX], vec![i32::MIN, 0, i32::MAX, -2, 2]);
    check(&dev, vec![i64::MIN, -1, 0, 1, i64::MAX], vec![i64::MIN, 0, i64::MAX, -2, 2]);
    check(&dev, vec![isize::MIN, -1, 0, 1, isize::MAX], vec![isize::MIN, 0, isize::MAX, -2, 2]);
    check(&dev, vec![u8::MIN, 1, 2, u8::MAX], vec![0, 2, u8::MAX]);
    check(&dev, vec![u16::MIN, 1, 2, u16::MAX], vec![0, 2, u16::MAX]);
    check(&dev, vec![u32::MIN, 1, 2, u32::MAX], vec![0, 2, u32::MAX]);
    check(&dev, vec![u64::MIN, 1, 2, u64::MAX], vec![0, 2, u64::MAX]);
    check(&dev, vec![usize::MIN, 1, 2, usize::MAX], vec![0, 2, usize::MAX]);

    // f32/f64: ±0, ±inf, ±minimum subnormal, qNaN payload/sign variants and genuine sNaN.
    let f32_min = f32::from_bits(1);
    let f32_neg_min = -f32_min;
    let f32_qnan_payload = f32::from_bits(0x7fc0_0001);
    let f32_neg_qnan = f32::from_bits(0xffc0_1234);
    let f32_snan = f32::from_bits(0x7f80_0001);
    let f32_x1 = vec![
        f32::NEG_INFINITY,
        -1.0,
        f32_neg_min,
        -0.0,
        0.0,
        f32_min,
        1.0,
        f32::INFINITY,
        f32::NAN,
        f32_qnan_payload,
        f32_neg_qnan,
        f32_snan,
    ];
    let f32_k =
        vec![f32::NEG_INFINITY, f32_neg_min, -0.0, 0.0, f32_min, 1.0, f32::INFINITY, f32::NAN, f32_neg_qnan, f32_snan];
    check(&dev, f32_x1, f32_k);

    let f64_min = f64::from_bits(1);
    let f64_neg_min = -f64_min;
    let f64_qnan_payload = f64::from_bits(0x7ff8_0000_0000_0001);
    let f64_neg_qnan = f64::from_bits(0xfff8_0000_0000_1234);
    let f64_snan = f64::from_bits(0x7ff0_0000_0000_0001);
    let f64_x1 = vec![
        f64::NEG_INFINITY,
        -1.0,
        f64_neg_min,
        -0.0,
        0.0,
        f64_min,
        1.0,
        f64::INFINITY,
        f64::NAN,
        f64_qnan_payload,
        f64_neg_qnan,
        f64_snan,
    ];
    let f64_k =
        vec![f64::NEG_INFINITY, f64_neg_min, -0.0, 0.0, f64_min, 1.0, f64::INFINITY, f64::NAN, f64_neg_qnan, f64_snan];
    check(&dev, f64_x1, f64_k);

    // f16: genuine subnormal (±bits 1), qNaN sign/payload and genuine sNaN (quiet bit clear).
    let h_x1: Vec<f16> = vec![
        f16::from_f32(f32::NEG_INFINITY),
        f16::from_f32(-1.0),
        f16::from_bits(0x8001),
        f16::from_f32(-0.0),
        f16::from_f32(0.0),
        f16::from_bits(0x0001),
        f16::from_f32(1.0),
        f16::from_f32(f32::INFINITY),
        f16::from_bits(0x7e01),
        f16::from_bits(0xfe02),
        f16::from_bits(0x7c01),
    ];
    let h_k: Vec<f16> = vec![
        f16::from_f32(f32::NEG_INFINITY),
        f16::from_bits(0x8001),
        f16::from_f32(-0.0),
        f16::from_f32(0.0),
        f16::from_bits(0x0001),
        f16::from_f32(1.0),
        f16::from_f32(f32::INFINITY),
        f16::from_bits(0x7e01),
        f16::from_bits(0xfe02),
        f16::from_bits(0x7c01),
    ];
    check(&dev, h_x1, h_k);

    // bf16: genuine subnormal (±bits 1; 1e-7 is normal here), qNaN sign/payload and genuine sNaN.
    let b_x1: Vec<bf16> = vec![
        bf16::from_f32(f32::NEG_INFINITY),
        bf16::from_f32(-1.0),
        bf16::from_bits(0x8001),
        bf16::from_f32(-0.0),
        bf16::from_f32(0.0),
        bf16::from_bits(0x0001),
        bf16::from_f32(1.0),
        bf16::from_f32(f32::INFINITY),
        bf16::from_bits(0x7fc1),
        bf16::from_bits(0xffc2),
        bf16::from_bits(0x7f81),
    ];
    let b_k: Vec<bf16> = vec![
        bf16::from_f32(f32::NEG_INFINITY),
        bf16::from_bits(0x8001),
        bf16::from_f32(-0.0),
        bf16::from_f32(0.0),
        bf16::from_bits(0x0001),
        bf16::from_f32(1.0),
        bf16::from_f32(f32::INFINITY),
        bf16::from_bits(0x7fc1),
        bf16::from_bits(0xffc2),
        bf16::from_bits(0x7f81),
    ];
    check(&dev, b_x1, b_k);

    // Complex: finite lexicographic, NaN-bearing tail and signed-zero components; both widths.
    let c64_inf = f64::INFINITY;
    let c64_nan = f64::NAN;
    let c64_x1: Vec<c64> = vec![
        Complex::new(-1.0, 0.0),
        Complex::new(0.0, 1.0),
        Complex::new(1.0, -0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 2.0),
        Complex::new(2.0, 0.0),
        Complex::new(c64_inf, 0.0),
        Complex::new(-1.0, c64_nan),
        Complex::new(1.0, c64_nan),
        Complex::new(2.0, c64_nan),
        Complex::new(c64_nan, 0.0),
        Complex::new(c64_nan, 1.0),
        Complex::new(c64_nan, c64_nan),
    ];
    let c64_keys: Vec<c64> = vec![
        Complex::new(-2.0, 0.0),
        Complex::new(-1.0, 0.0),
        Complex::new(-1.0, 1.0),
        Complex::new(0.0, 1.0),
        Complex::new(1.0, -0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 2.0),
        Complex::new(2.0, 0.0),
        Complex::new(c64_inf, 0.0),
        Complex::new(-1.0, c64_nan),
        Complex::new(0.0, c64_nan),
        Complex::new(1.0, c64_nan),
        Complex::new(2.0, c64_nan),
        Complex::new(c64_nan, 0.0),
        Complex::new(c64_nan, 1.0),
        Complex::new(c64_nan, c64_nan),
    ];
    check(&dev, c64_x1, c64_keys);
    // c32 x1 tail is ExtSortCmp-sorted: finite real precedes NaN real, so (1, NaN) < (NaN, 0).
    let c32_x1: Vec<c32> = vec![
        c32::new(-0.0, 0.0),
        c32::new(0.0, -0.0),
        c32::new(0.0, 1.0),
        c32::new(1.0, 0.0),
        c32::new(2.0, 0.0),
        c32::new(1.0, f32::NAN),
        c32::new(f32::NAN, 0.0),
    ];
    let c32_keys: Vec<c32> = vec![
        c32::new(-2.0, 0.0),
        c32::new(0.0, 1.0),
        c32::new(1.0, 0.0),
        c32::new(2.0, 0.0),
        c32::new(f32::NAN, 0.0),
        c32::new(1.0, f32::NAN),
    ];
    let c32_dev_x1 = rt::asarray((c32_x1.clone(), &dev));
    let c32_dev_k = rt::asarray((c32_keys.clone(), &dev));
    assert_eq!(host_logical(&rt::searchsorted(&c32_dev_x1, &c32_dev_k, "left")), vec![0, 2, 3, 4, 6, 5]);
    assert_eq!(host_logical(&rt::searchsorted(&c32_dev_x1, &c32_dev_k, "right")), vec![0, 3, 4, 5, 7, 6]);
    check(&dev, c32_x1, c32_keys);

    // c32 signed-zero components compare equal to (0, 0) and to each other.
    let c32_zero_x1: Vec<c32> = vec![c32::new(-0.0, 0.0), c32::new(0.0, -0.0), c32::new(0.0, 1.0)];
    let c32_zero_keys: Vec<c32> =
        vec![c32::new(-0.0, 0.0), c32::new(0.0, -0.0), c32::new(0.0, 0.0), c32::new(-0.0, -0.0), c32::new(0.0, 1.0)];
    let c32_zero_dev_x1 = rt::asarray((c32_zero_x1.clone(), &dev));
    let c32_zero_dev_k = rt::asarray((c32_zero_keys.clone(), &dev));
    assert_eq!(host_logical(&rt::searchsorted(&c32_zero_dev_x1, &c32_zero_dev_k, "left")), vec![0, 0, 0, 0, 2]);
    assert_eq!(host_logical(&rt::searchsorted(&c32_zero_dev_x1, &c32_zero_dev_k, "right")), vec![2, 2, 2, 2, 3]);
    check(&dev, c32_zero_x1, c32_zero_keys);
}

#[test]
fn searching_direct_rank_and_layout_matrix() {
    require_device!();
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(RowMajor);

    // D2 = Ix0 (rank 0), Ix1, Ix2 and IxD on the same logical data.
    let x1 = rt::tensor_from_nested!([10i32, 20, 30, 40], &dev);
    let expected = cpu_search_expected(&[10, 20, 30, 40], &[35, 10, 20, 45], "left");

    let x2_0 = rt::asarray((vec![35i32], &dev)).into_shape([] as [usize; 0]);
    let (out0, lo0) = direct_search_raw(&dev, x1.raw(), x1.layout(), x2_0.raw(), x2_0.layout(), false, None).unwrap();
    assert_eq!(out0.shape().as_slice(), &[] as &[usize]);
    assert_eq!(out0.to_scalar(), 3);
    assert_eq!(lo0.offset(), 0);
    assert_eq!(lo0.stride().as_slice(), &[] as &[isize]);

    let x2_1 = rt::tensor_from_nested!([35, 10, 20, 45], &dev);
    let l2_1 = Layout::<Ix1>::new([4], [1], 0).unwrap();
    let (out1, _) = direct_search_raw(&dev, x1.raw(), x1.layout(), x2_1.raw(), &l2_1, false, None).unwrap();
    assert_eq!(host_logical(&out1), expected);

    let x2_2 = rt::tensor_from_nested!([[35, 10], [20, 45]], &dev);
    let l2_2 = Layout::<Ix2>::new([2, 2], [2, 1], 0).unwrap();
    let (out2, _) = direct_search_raw(&dev, x1.raw(), x1.layout(), x2_2.raw(), &l2_2, false, None).unwrap();
    assert_eq!(host_logical(&out2), expected);

    let x2_3 = rt::tensor_from_nested!([[[35, 10], [20, 45]], [[0, 50], [30, 25]]], &dev);
    let l2_3 = Layout::<IxD>::new(vec![2, 2, 2], vec![4, 2, 1], 0).unwrap();
    let (out3, _) = direct_search_raw(&dev, x1.raw(), x1.layout(), x2_3.raw(), &l2_3, false, None).unwrap();
    assert_eq!(out3.shape().as_slice(), &[2, 2, 2]);
    assert_eq!(host_logical(&out3), cpu_search_expected(&[10, 20, 30, 40], &[35, 10, 20, 45, 0, 50, 30, 25], "left"));

    let x2_d = rt::tensor_from_nested!([[35, 10], [20, 45]], &dev);
    let (outd, _) = direct_search_raw(&dev, x1.raw(), x1.layout(), x2_d.raw(), x2_d.layout(), false, None).unwrap();
    assert_eq!(host_logical(&outd), expected);

    // Arbitrary x1: negative stride, offset, step and stride-0 broadcast.
    let x1_base = rt::tensor_from_nested!([0i32, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110], &dev);
    let x2 = rt::tensor_from_nested!([0i32, 5, 30, 100, 110], &dev);
    // x1 = base[2], base[5], base[8], base[11] = [20, 50, 80, 110] (offset 2, stride 3)
    let l1_off = Layout::<IxD>::new(vec![4], vec![3], 2).unwrap();
    let (l1_out, _) = direct_search_raw(&dev, x1_base.raw(), &l1_off, x2.raw(), x2.layout(), false, None).unwrap();
    assert_eq!(host_logical(&l1_out), cpu_search_expected(&[20, 50, 80, 110], &[0, 5, 30, 100, 110], "left"));
    // x1 = desc[3], desc[2], desc[1], desc[0] = [0, 10, 20, 30] (descending base, negative
    // stride, offset 3): sorted after layout interpretation.
    let x1_desc = rt::tensor_from_nested!([30i32, 20, 10, 0], &dev);
    let l1_neg = Layout::<IxD>::new(vec![4], vec![-1], 3).unwrap();
    let (l1_out, _) = direct_search_raw(&dev, x1_desc.raw(), &l1_neg, x2.raw(), x2.layout(), false, None).unwrap();
    assert_eq!(host_logical(&l1_out), vec![0, 1, 3, 4, 4]);
    assert_eq!(host_logical(&l1_out), cpu_search_expected(&[0, 10, 20, 30], &[0, 5, 30, 100, 110], "left"));
    let (l1_right, _) = direct_search_raw(&dev, x1_desc.raw(), &l1_neg, x2.raw(), x2.layout(), true, None).unwrap();
    assert_eq!(host_logical(&l1_right), vec![1, 1, 4, 4, 4]);
    assert_eq!(host_logical(&l1_right), cpu_search_expected(&[0, 10, 20, 30], &[0, 5, 30, 100, 110], "right"));
    // x1 description above uses offset 2/3; direct calls validate the raw layout and read it.
    assert_eq!(host_logical(&x1), vec![10, 20, 30, 40]);

    // Stride-0 x1 broadcast: x1[1] = 20 for every position (shape [5]).
    let l1_bcast = Layout::<IxD>::new(vec![5], vec![0], 1).unwrap();
    let (x1_bcast, _) = direct_search_raw(&dev, x1.raw(), &l1_bcast, x2.raw(), x2.layout(), false, None).unwrap();
    assert_eq!(host_logical(&x1_bcast), vec![0, 0, 5, 5, 5]);

    // Arbitrary x2: transposed, negative stride, offset and stride-0 broadcast.
    let logical2 = [35i32, 10, 20, 45];
    let (raw_t, l2_t) = raw_with_layout(&dev, &logical2, &[2, 2], &[1, 2], 0, 0);
    let (out, _) = direct_search_raw(&dev, x1.raw(), x1.layout(), raw_t.raw(), &l2_t, false, None).unwrap();
    assert_eq!(host_logical(&out), expected);

    let logical_neg = [10i32, 20, 35];
    let (raw_n, l2_n) = raw_with_layout(&dev, &logical_neg, &[3], &[-1], 2, 0);
    let (out, _) = direct_search_raw(&dev, x1.raw(), x1.layout(), raw_n.raw(), &l2_n, false, None).unwrap();
    assert_eq!(host_logical(&out), cpu_search_expected(&[10, 20, 30, 40], &logical_neg, "left"));

    let logical_bcast = [20i32, 20, 35, 35, 50, 50];
    let (raw_b, l2_b) = raw_with_layout(&dev, &logical_bcast, &[3, 2], &[1, 0], 0, 0);
    let (out, _) = direct_search_raw(&dev, x1.raw(), x1.layout(), raw_b.raw(), &l2_b, false, None).unwrap();
    assert_eq!(out.shape().as_slice(), &[3, 2]);
    let want = cpu_search_expected(&[10, 20, 30, 40], &logical_bcast, "left");
    assert_eq!(host_logical(&out), want);

    // x2 rank-0 with nonzero offset (len-1 valid).
    let (raw_scalar, l2_scalar) = raw_with_layout(&dev, &[35i32], &[], &[], 1, 0);
    let (out, _) = direct_search_raw(&dev, x1.raw(), x1.layout(), raw_scalar.raw(), &l2_scalar, false, None).unwrap();
    assert_eq!(out.to_scalar(), 3);

    // Default-order ColMajor: x2 metadata is interpreted in column-major linear order.
    let mut dev_col = DeviceCuda::new(0);
    dev_col.set_default_order(ColMajor);
    let x1c = rt::tensor_from_nested!([10i32, 20, 30, 40], &dev_col);
    let x2c = rt::tensor_from_nested!([[35, 10], [20, 45]], &dev_col);
    let (outc, loc) =
        direct_search_raw(&dev_col, x1c.raw(), x1c.layout(), x2c.raw(), x2c.layout(), false, None).unwrap();
    assert_eq!(loc.stride().as_slice(), &[1, 2]);
    assert!(loc.f_contig());
    assert_eq!(host_logical(&outc), cpu_search_expected(&[10, 20, 30, 40], &[35, 10, 20, 45], "left"));
}

#[test]
fn searching_sorter_semantics() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Integer ties; positions index x1[sorter].
    let a = rt::tensor_from_nested!([2i32, 1, 2, 0, 2, 1], &dev);
    let b = rt::tensor_from_nested!([0i32, 1, 1, 2, 2, 2], &dev);
    let sorter = vec![3usize, 1, 5, 0, 2, 4];
    let k = rt::tensor_from_nested!([0i32, 1, 2, 3], &dev);
    for side in ["left", "right"] {
        assert_eq!(rt::searchsorted(&a, &k, (side, sorter.clone())).to_vec(), rt::searchsorted(&b, &k, side).to_vec());
        assert_eq!(
            rt::searchsorted(&a, &k, (side, sorter.clone())).to_vec(),
            cpu_search_expected(&[0, 1, 1, 2, 2, 2], &[0, 1, 2, 3], side)
        );
    }
    assert_eq!(rt::searchsorted(&a, &k, ("left", sorter.clone())).to_vec(), vec![0, 1, 3, 6]);
    assert_eq!(rt::searchsorted(&a, &k, ("right", sorter)).to_vec(), vec![1, 3, 6, 6]);

    // Host sorter is copied before launch; dropping the caller Vec on return is safe.
    let sorter_tmp = vec![3usize, 1, 5, 0, 2, 4];
    let out = rt::searchsorted(&a, &k, (SearchSide::Left, sorter_tmp));
    dev.synchronize();
    assert_eq!(host_logical(&out), vec![0, 1, 3, 6]);

    // NaN tail through a valid sorter.
    let nan = f64::NAN;
    let a2 = rt::asarray((vec![1.0_f64, nan, 0.0, nan, -1.0], &dev));
    let b2 = rt::asarray((vec![-1.0_f64, 0.0, 1.0, nan, nan], &dev));
    let sorter2 = vec![4usize, 2, 0, 1, 3];
    let k2 = rt::asarray((vec![0.0_f64, nan, 2.0, f64::NEG_INFINITY], &dev));
    for side in ["left", "right"] {
        assert_eq!(
            rt::searchsorted(&a2, &k2, (side, sorter2.clone())).to_vec(),
            rt::searchsorted(&b2, &k2, side).to_vec()
        );
    }

    // Strided/offset x1 with sorter: public negative-stride view (offset 3) over a descending
    // base, and a direct positive-stride (2) offset-1 buffer; both permute to sorted sequences.
    let base_strided = rt::tensor_from_nested!([60i32, 40, 40, 0], &dev);
    let view_strided = base_strided.i((slice!(None, None, -1),));
    assert_eq!(view_strided.layout().offset(), 3);
    assert!(view_strided.layout().stride()[0] < 0);
    let keys_strided = rt::tensor_from_nested!([0i32, 20, 40, 60, 80], &dev);
    let sorter_strided = vec![0usize, 2, 1, 3];
    for side in ["left", "right"] {
        let got = view_strided.searchsorted(&keys_strided, (side, sorter_strided.clone())).to_vec();
        assert_eq!(got, cpu_search_expected(&[0, 40, 40, 60], &[0, 20, 40, 60, 80], side));
        let fixed = if side == "left" { vec![0, 1, 1, 3, 4] } else { vec![1, 1, 3, 4, 4] };
        assert_eq!(got, fixed);
    }
    let (x1_stride_buf, l1_stride) = raw_with_layout(&dev, &[10i32, 20, 20, 50], &[4], &[2], 1, 0);
    let keys_stride = rt::tensor_from_nested!([10i32, 20, 30, 50], &dev);
    let (out_stride, _) = direct_search_raw(
        &dev,
        x1_stride_buf.raw(),
        &l1_stride,
        keys_stride.raw(),
        keys_stride.layout(),
        false,
        Some(&[0usize, 2, 1, 3]),
    )
    .unwrap();
    assert_eq!(host_logical(&out_stride), vec![0, 1, 3, 3]);
    assert_eq!(host_logical(&out_stride), cpu_search_expected(&[10, 20, 20, 50], &[10, 20, 30, 50], "left"));

    // Complex sorter is supplied by the caller (public argsort declines complex): x1[sorter] is
    // sorted under ExtSortCmp; public searchsorted supports complex directly.
    let c = |re: f64, im: f64| Complex::new(re, im);
    let cx1 =
        rt::asarray((vec![c(2.0, 0.0), c(-1.0, 0.0), c(1.0, 1.0), c(1.0, -0.0), c(f64::NAN, 0.0), c(0.0, 1.0)], &dev));
    let cperm =
        rt::asarray((vec![c(-1.0, 0.0), c(0.0, 1.0), c(1.0, -0.0), c(1.0, 1.0), c(2.0, 0.0), c(f64::NAN, 0.0)], &dev));
    let csorter = vec![1usize, 5, 3, 2, 0, 4];
    let ckeys = rt::asarray((vec![c(0.0, 1.0), c(1.0, 0.0), c(2.0, 0.0), c(-2.0, 0.0), c(f64::NAN, 0.0)], &dev));
    for side in ["left", "right"] {
        assert_eq!(
            rt::searchsorted(&cx1, &ckeys, (side, csorter.clone())).to_vec(),
            rt::searchsorted(&cperm, &ckeys, side).to_vec()
        );
    }

    // Empty combinations.
    let empty_x1: Tensor<i32, _> = rt::zeros(([0], &dev));
    let nonempty = rt::tensor_from_nested!([1i32, 2], &dev);
    assert_eq!(rt::searchsorted(&empty_x1, &nonempty, (SearchSide::Left, Vec::<usize>::new())).to_vec(), vec![0, 0]);
    let empty_x2: Tensor<i32, _> = rt::zeros(([0], &dev));
    assert_eq!(rt::searchsorted(&a, &empty_x2, (SearchSide::Left, vec![0, 1, 2, 3, 4, 5])).shape().as_slice(), &[0]);
    let err = rt::searchsorted_f(&a, &empty_x2, (SearchSide::Left, Vec::<usize>::new())).unwrap_err();
    assert!(is_value_error(&err));

    // In-range duplicates are accepted (outside the permutation precondition; result unspecified
    // by the contract, but validation must not reject them).
    let dup = rt::tensor_from_nested!([0i32, 1], &dev);
    let keys = rt::tensor_from_nested!([1i32], &dev);
    assert!(rt::searchsorted_f(&dup, &keys, (SearchSide::Left, vec![1usize, 1])).is_ok());
    assert!(rt::searchsorted_f(&dup, &keys, (SearchSide::Left, vec![0usize, 0])).is_ok());
}

#[test]
fn searching_direct_validation_and_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let x1 = rt::tensor_from_nested!([1i32, 3, 5], &dev);
    let x2 = rt::tensor_from_nested!([4i32], &dev);
    let l1 = x1.layout().clone();
    let l2 = x2.layout().clone();

    // 2-D x1 + malformed sorter: direct rank error; wrapper sorter error first.
    let l1_2d = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
    let err = direct_search_raw(&dev, x1.raw(), &l1_2d, x2.raw(), &l2, false, Some(&[0])).unwrap_err();
    assert!(is_layout_error(&err), "got {err:?}");
    assert!(error_text(&err).contains("one-dimensional x1"));
    let x1_2d = rt::arange((6, &dev)).into_shape([2, 3]);
    let err = rt::searchsorted_f(&x1_2d, &x2, (SearchSide::Left, vec![0])).unwrap_err();
    assert!(is_value_error(&err), "wrapper must validate sorter first, got {err:?}");

    // x1 structural errors.
    let bad_struct = unsafe { Layout::<IxD>::new_unchecked(vec![3], vec![], 0) };
    let err = direct_search_raw(&dev, x1.raw(), &bad_struct, x2.raw(), &l2, false, None).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(error_text(&err).contains("x1 shape/stride length mismatch"));
    let huge_shape = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX], vec![1], 0) };
    let err = direct_search_raw(&dev, x1.raw(), &huge_shape, x2.raw(), &l2, false, None).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(error_text(&err).contains("x1 shape size overflows"));

    // x2 structural errors and huge empty shape.
    let bad_x2_struct = unsafe { Layout::<IxD>::new_unchecked(vec![2, 2], vec![1], 0) };
    let err = direct_search_raw(&dev, x1.raw(), &l1, x2.raw(), &bad_x2_struct, false, None).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(error_text(&err).contains("x2 shape/stride length mismatch"));
    let empty_buf = rt::asarray((Vec::<i32>::new(), &dev));
    let huge_empty = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0) };
    // Direct trait returns storage + layout; a huge-empty layout cannot be wrapped by
    // `Tensor::new_f` (core `Layout::size` would multiply dimensions), so inspect the parts.
    let (st, lo) = dev.searchsorted(x1.raw(), &l1, empty_buf.raw(), &huge_empty, false, None).unwrap();
    assert_eq!(lo.shape().as_slice(), &[usize::MAX, 2, 0]);
    assert_eq!(lo.stride().as_slice(), &[0, 0, 0]);
    assert_eq!(lo.offset(), 0);
    assert_eq!(st.len(), 0);
    // Huge-empty shape with `1usize << 63`: empty output skips the output bounds check.
    let huge63 = unsafe { Layout::<IxD>::new_unchecked(vec![1usize << 63, 0], vec![0, 0], 0) };
    let (st63, lo63) = dev.searchsorted(x1.raw(), &l1, empty_buf.raw(), &huge63, false, None).unwrap();
    assert_eq!(lo63.shape().as_slice(), &[1usize << 63, 0]);
    assert_eq!(lo63.stride().as_slice(), &[0, 0]);
    assert_eq!(lo63.offset(), 0);
    assert_eq!(st63.len(), 0);

    // Offsets: x1 before x2; x1 offset == len valid only when output is empty.
    let off_x1 = unsafe { Layout::<IxD>::new_unchecked(vec![3], vec![1], 4) };
    let off_x2 = unsafe { Layout::<IxD>::new_unchecked(vec![1], vec![1], 2) };
    let err = direct_search_raw(&dev, x1.raw(), &off_x1, x2.raw(), &off_x2, false, Some(&[0])).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(error_text(&err).contains("x1 offset 4 exceeds buffer length 3"));
    let err = direct_search_raw(&dev, x1.raw(), &l1, x2.raw(), &off_x2, false, Some(&[0])).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(error_text(&err).contains("x2 offset 2 exceeds buffer length 1"));
    let off_at_len = unsafe { Layout::<IxD>::new_unchecked(vec![3], vec![1], 3) };
    let err = direct_search_raw(&dev, x1.raw(), &off_at_len, x2.raw(), &l2, false, None).unwrap_err();
    assert!(is_layout_error(&err));
    let (st, lo) = dev.searchsorted(x1.raw(), &off_at_len, empty_buf.raw(), &huge_empty, false, None).unwrap();
    assert_eq!(st.len(), 0, "empty output skips nonempty x1 bounds");
    assert_eq!(lo.shape().as_slice(), &[usize::MAX, 2, 0]);

    // Sorter validation on empty output and empty x1.
    let empty_x2 = rt::asarray((Vec::<i32>::new(), &dev));
    let empty_x2_layout = Layout::<IxD>::new(vec![0], vec![1], 0).unwrap();
    let err = direct_search_raw(&dev, x1.raw(), &l1, empty_x2.raw(), &empty_x2_layout, false, Some(&[0])).unwrap_err();
    assert!(is_value_error(&err));
    assert!(error_text(&err).contains("same length as x1"));
    let empty_x1 = rt::asarray((Vec::<i32>::new(), &dev));
    let empty_x1_layout = Layout::<IxD>::new(vec![0], vec![1], 0).unwrap();
    let err = direct_search_raw(&dev, empty_x1.raw(), &empty_x1_layout, x2.raw(), &l2, false, Some(&[0])).unwrap_err();
    assert!(is_value_error(&err));
    let err =
        direct_search_raw(&dev, x1.raw(), &l1, empty_x2.raw(), &empty_x2_layout, false, Some(&[0, 1, 5])).unwrap_err();
    assert!(is_value_error(&err));
    assert!(error_text(&err).contains("within x1 bounds"));

    // Overlap rejection and broadcast acceptance.
    let overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 2], vec![1, 1], 0) };
    let err = direct_search_raw(&dev, x1.raw(), &l1, x2.raw(), &overlap, false, None).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(error_text(&err).contains("overlapped"));
    let x2_bcast = Layout::<IxD>::new(vec![2, 2], vec![0, 0], 0).unwrap();
    let x2_buf = rt::tensor_from_nested!([4i32], &dev);
    let (out, _) = direct_search_raw(&dev, x1.raw(), &l1, x2_buf.raw(), &x2_bcast, false, None).unwrap();
    assert_eq!(host_logical(&out), vec![2, 2, 2, 2]);
    let x1_bcast = Layout::<IxD>::new(vec![4], vec![0], 1).unwrap();
    let (out, _) = direct_search_raw(&dev, x1.raw(), &x1_bcast, x2.raw(), &l2, false, None).unwrap();
    assert_eq!(host_logical(&out), vec![4]);

    // Bounds: negative minimum -> ValueOutOfRange; upper > len -> InvalidLayout; 0-D offset==len.
    let neg_x1 = unsafe { Layout::<IxD>::new_unchecked(vec![3], vec![-1], 1) };
    let err = direct_search_raw(&dev, x1.raw(), &neg_x1, x2.raw(), &l2, false, None).unwrap_err();
    assert!(is_out_of_range(&err), "got {err:?}");
    let upper_x2 = Layout::<IxD>::new(vec![3], vec![1], 0).unwrap();
    let err = direct_search_raw(&dev, x1.raw(), &l1, x2.raw(), &upper_x2, false, None).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(error_text(&err).contains("x2 layout addresses up to 3, buffer length 1"), "got {err:?}");
    let scalar_buf = rt::tensor_from_nested!([4i32], &dev);
    let scalar_at_len = Layout::<IxD>::new(vec![], vec![], 1).unwrap();
    let err = direct_search_raw(&dev, x1.raw(), &l1, scalar_buf.raw(), &scalar_at_len, false, None).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(error_text(&err).contains("x2 layout addresses up to 2, buffer length 1"), "got {err:?}");
    let scalar_off0 = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
    let (out, _) = direct_search_raw(&dev, x1.raw(), &l1, scalar_buf.raw(), &scalar_off0, false, None).unwrap();
    assert_eq!(out.to_scalar(), 2);

    // Inputs are read-only; invalid calls do not modify them.
    assert_eq!(host_logical(&x1), vec![1, 3, 5]);
    assert_eq!(host_logical(&x2), vec![4]);
}

#[test]
fn searching_aliases_are_read_only_and_output_is_fresh() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // x1 and x2 share one raw allocation (x2 is a window into x1); both are read-only and the
    // output is freshly allocated on the execution stream.
    let buf = rt::asarray((vec![10i32, 20, 30, 40], &dev));
    let l1 = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
    let l2_window = Layout::<IxD>::new(vec![3], vec![1], 1).unwrap(); // [20, 30, 40]
    let (out, _) = direct_search_raw(&dev, buf.raw(), &l1, buf.raw(), &l2_window, false, None).unwrap();
    assert_eq!(host_logical(&out), vec![1, 2, 3]);
    assert_ne!(out.raw().device_ptr() as u64, buf.raw().device_ptr() as u64, "output must not alias inputs");
    assert_eq!(host_logical(&buf), vec![10, 20, 30, 40], "aliased input must stay unchanged");

    // x2 traverses the same allocation in reverse.
    let l2_rev = Layout::<IxD>::new(vec![3], vec![-1], 3).unwrap(); // [40, 30, 20]
    let (out, _) = direct_search_raw(&dev, buf.raw(), &l1, buf.raw(), &l2_rev, false, None).unwrap();
    assert_eq!(host_logical(&out), vec![3, 2, 1]);
    assert_eq!(host_logical(&buf), vec![10, 20, 30, 40]);

    // Wrapper call with x2 aliasing x1 through a view also leaves the source untouched.
    let x1 = rt::tensor_from_nested!([10i32, 20, 30, 40], &dev);
    let x2 = x1.i((slice!(1, None),)); // [20, 30, 40], shares storage
    let out = rt::searchsorted(&x1, &x2, "right");
    assert_eq!(host_logical(&out), vec![2, 3, 4]);
    assert_eq!(host_logical(&x1), vec![10, 20, 30, 40]);
}

#[test]
fn searching_foreign_streams_and_pending_producer() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let d2 = d1.new_stream_f().unwrap();

    // Non-pending foreign-stream matrix: inputs on d2 executed on d1, inputs on d1 executed on
    // d2, direct and wrapper, with and without sorter; outputs are recorded on the execution
    // stream and logical values are correct.
    let x2_on_d2 = rt::tensor_from_nested!([15i32, 25, 35], &d2);
    let x1_on_d1 = rt::tensor_from_nested!([10i32, 20, 30, 40], &d1);
    let sorter = [0usize, 1, 2, 3];
    for side_right in [false, true] {
        let (direct_out, _) = direct_search_raw(
            &d1,
            x1_on_d1.raw(),
            x1_on_d1.layout(),
            x2_on_d2.raw(),
            x2_on_d2.layout(),
            side_right,
            None,
        )
        .unwrap();
        assert!(Arc::ptr_eq(direct_out.device().stream(), d1.stream()), "direct output not recorded on d1");
        d1.synchronize();
        d2.synchronize();
        assert_eq!(host_logical(&direct_out), vec![1, 2, 3]);
    }
    let x2_on_d1 = rt::tensor_from_nested!([15i32, 25, 35], &d1);
    for sorter_opt in [None, Some(&sorter[..])] {
        let (direct_out, _) = direct_search_raw(
            &d2,
            x1_on_d1.raw(),
            x1_on_d1.layout(),
            x2_on_d1.raw(),
            x2_on_d1.layout(),
            false,
            sorter_opt,
        )
        .unwrap();
        assert!(Arc::ptr_eq(direct_out.device().stream(), d2.stream()), "direct output not recorded on d2");
        d1.synchronize();
        d2.synchronize();
        assert_eq!(host_logical(&direct_out), vec![1, 2, 3]);
    }

    // Wrapper both directions: retag x1's device stream to the execution stream.
    let mut w1 = rt::asarray((vec![10i32, 20, 30, 40], &d1));
    let w2 = rt::asarray((vec![15i32, 25, 35], &d2));
    w1.device_mut().set_stream(d2.stream().clone());
    let wrapper_out = w1.searchsorted(&w2, "left");
    assert!(Arc::ptr_eq(wrapper_out.device().stream(), d2.stream()), "wrapper output not on d2");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&wrapper_out), vec![1, 2, 3]);

    let mut v1 = rt::asarray((vec![10i32, 20, 30, 40], &d2));
    let v2 = rt::asarray((vec![15i32, 25, 35], &d1));
    v1.device_mut().set_stream(d1.stream().clone());
    let wrapper_out = v1.searchsorted(&v2, "right");
    assert!(Arc::ptr_eq(wrapper_out.device().stream(), d1.stream()), "wrapper output not on d1");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&wrapper_out), vec![1, 2, 3]);

    // Pending foreign producer: calls must return before release, post-call events stay pending,
    // and values must be correct after release (x1/x2 dropped while pending). Three rounds and a
    // watchdog detect stale flags, leaked buffers or blocking; 2-D x2 exercises async metadata.
    #[cfg(feature = "alloc_trace")]
    let live_before_rounds = crate::witness_live();
    for round in 0..3 {
        // (A1) Wrapper, inputs on d1, exec d2, no sorter.
        {
            let a: Tensor<i32, _> = rt::zeros(([4usize], &d1));
            let fresh_a = rt::asarray((vec![10i32, 20, 30, 40], &d1));
            let k: Tensor<i32, _> = rt::zeros(([3usize], &d1));
            let fresh_k = rt::asarray((vec![15i32, 25, 35], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_search_stream_until_release(&d1, flag.clone());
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
            let (timed_out, watchdog) = spawn_search_watchdog(flag.clone(), returned.clone());
            let mut a = a;
            a.device_mut().set_stream(d2.stream().clone());
            let result = a.searchsorted(&k, "left");
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(!timed_out.load(Ordering::SeqCst), "wrapper call blocked on pending producer (round {round})");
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
            assert!(
                !ran_before_release,
                "wrapper searchsorted ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), vec![1, 2, 3]);
        }

        // (A2) Wrapper, inputs on d1, exec d2, with host sorter (blocking sorter upload before
        // guards; call must still return before the foreign x1/x2 producer is released).
        {
            let a: Tensor<i32, _> = rt::zeros(([4usize], &d1));
            let fresh_a = rt::asarray((vec![40i32, 10, 30, 20], &d1));
            let k: Tensor<i32, _> = rt::zeros(([3usize], &d1));
            let fresh_k = rt::asarray((vec![10i32, 25, 40], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_search_stream_until_release(&d1, flag.clone());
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
            let (timed_out, watchdog) = spawn_search_watchdog(flag.clone(), returned.clone());
            let mut a = a;
            a.device_mut().set_stream(d2.stream().clone());
            let result = a.searchsorted(&k, (SearchSide::Left, vec![1usize, 3, 2, 0]));
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(
                !timed_out.load(Ordering::SeqCst),
                "wrapper sorter call blocked on pending producer (round {round})"
            );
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
            assert!(
                !ran_before_release,
                "wrapper sorter searchsorted ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), vec![0, 2, 3]);
        }

        // (A3) Direct call, inputs on d1, exec d2, with sorter and 2-D x2 (async metadata pack).
        {
            let a: Tensor<i32, _> = rt::zeros(([4usize], &d1));
            let fresh_a = rt::asarray((vec![40i32, 10, 30, 20], &d1));
            let k: Tensor<i32, _> = rt::zeros(([2usize, 2], &d1));
            let fresh_k = rt::asarray((vec![15i32, 25, 35, 5], [2usize, 2], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_search_stream_until_release(&d1, flag.clone());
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
            let (timed_out, watchdog) = spawn_search_watchdog(flag.clone(), returned.clone());
            let la = a.layout().clone();
            let lk = k.layout().clone();
            let (result, lo) =
                direct_search_raw(&d2, a.raw(), &la, k.raw(), &lk, false, Some(&[1usize, 3, 2, 0])).unwrap();
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(
                !timed_out.load(Ordering::SeqCst),
                "direct sorter call blocked on pending producer (round {round})"
            );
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
            assert!(
                !ran_before_release,
                "direct searchsorted ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), vec![1, 2, 3, 0]);
        }

        // (B1) Wrapper, inputs on d2, exec d1, no sorter (reverse direction).
        {
            let a: Tensor<i32, _> = rt::zeros(([4usize], &d2));
            let fresh_a = rt::asarray((vec![10i32, 20, 30, 40], &d2));
            let k: Tensor<i32, _> = rt::zeros(([3usize], &d2));
            let fresh_k = rt::asarray((vec![15i32, 25, 35], &d2));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d2.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_search_stream_until_release(&d2, flag.clone());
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
            let (timed_out, watchdog) = spawn_search_watchdog(flag.clone(), returned.clone());
            let mut a = a;
            a.device_mut().set_stream(d1.stream().clone());
            let result = a.searchsorted(&k, "left");
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(
                !timed_out.load(Ordering::SeqCst),
                "reverse wrapper call blocked on pending producer (round {round})"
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
            assert!(
                !ran_before_release,
                "reverse wrapper searchsorted ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), vec![1, 2, 3]);
        }

        // (B2) Direct call, inputs on d2, exec d1, with sorter (reverse direction).
        {
            let a: Tensor<i32, _> = rt::zeros(([4usize], &d2));
            let fresh_a = rt::asarray((vec![40i32, 10, 30, 20], &d2));
            let k: Tensor<i32, _> = rt::zeros(([3usize], &d2));
            let fresh_k = rt::asarray((vec![10i32, 25, 40], &d2));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let k_ptr = k.storage().raw().device_ptr() as u64;
            let fresh_a_ptr = fresh_a.storage().raw().device_ptr() as u64;
            let fresh_k_ptr = fresh_k.storage().raw().device_ptr() as u64;
            d2.synchronize();
            let flag = Arc::new(AtomicBool::new(false));
            let release = hold_search_stream_until_release(&d2, flag.clone());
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
            let (timed_out, watchdog) = spawn_search_watchdog(flag.clone(), returned.clone());
            let la = a.layout().clone();
            let lk = k.layout().clone();
            let (result, _) =
                direct_search_raw(&d1, a.raw(), &la, k.raw(), &lk, false, Some(&[1usize, 3, 2, 0])).unwrap();
            returned.store(true, Ordering::SeqCst);
            watchdog.join().unwrap();
            assert!(
                !timed_out.load(Ordering::SeqCst),
                "reverse direct call blocked on pending producer (round {round})"
            );
            assert!(Arc::ptr_eq(result.device().stream(), d1.stream()), "reverse direct output not on d1");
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
            assert!(
                !ran_before_release,
                "reverse direct searchsorted ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), vec![0, 2, 3]);
        }

        #[cfg(feature = "alloc_trace")]
        assert_eq!(crate::witness_live(), live_before_rounds, "pending-drop round {round} retained a live buffer");
    }
}

#[cfg(feature = "alloc_trace")]
#[test]
fn searching_alloc_trace_witnesses() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let x1 = rt::tensor_from_nested!([1i32, 3, 5], &dev);
    let x2 = rt::tensor_from_nested!([0i32, 3, 6], &dev);
    let x2_2d = rt::tensor_from_nested!([[0i32, 3], [6, 9]], &dev);
    let scalar = rt::asarray((vec![3i32], &dev)).into_shape([] as [usize; 0]);
    witness!(1, "wrapper searchsorted keeps one output buffer", rt::searchsorted(&x1, &x2, ()));
    witness!(
        1,
        "wrapper searchsorted with sorter keeps one output buffer (upload transient released)",
        rt::searchsorted(&x1, &x2, (SearchSide::Left, vec![0usize, 1, 2]))
    );
    witness!(
        1,
        "wrapper 2-D x2 keeps one output buffer (metadata transient released)",
        rt::searchsorted(&x1, &x2_2d, ())
    );
    witness!(1, "wrapper 0-D x2 keeps one output buffer", rt::searchsorted(&x1, &scalar, ()));
    let empty_x1: Tensor<i32, _> = rt::zeros(([0], &dev));
    witness!(1, "empty x1 keeps one output buffer", rt::searchsorted(&empty_x1, &x2, ()));
    let empty_x2: Tensor<i32, _> = rt::zeros(([0], &dev));
    witness!(1, "empty x2 keeps one zero-length output buffer", rt::searchsorted(&x1, &empty_x2, ()));
    witness!(
        1,
        "empty x1 with empty sorter keeps one output buffer",
        rt::searchsorted(&empty_x1, &x2, (SearchSide::Left, Vec::<usize>::new()))
    );

    // Direct trait calls: output only (sorter/metadata transients released after enqueue).
    witness!(
        1,
        "direct searchsorted keeps one output buffer",
        dev.searchsorted(x1.raw(), x1.layout(), x2.raw(), x2.layout(), false, None)
    );
    witness!(
        1,
        "direct searchsorted with sorter keeps one output buffer",
        dev.searchsorted(x1.raw(), x1.layout(), x2.raw(), x2.layout(), false, Some(&[0usize, 1, 2]))
    );
    witness!(
        1,
        "direct 2-D x2 keeps one output buffer",
        dev.searchsorted(x1.raw(), x1.layout(), x2_2d.raw(), x2_2d.layout(), false, None)
    );
    let empty_buf = rt::asarray((Vec::<i32>::new(), &dev));
    let huge = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0) };
    witness!(
        1,
        "huge empty direct searchsorted keeps one zero-length output buffer",
        dev.searchsorted(x1.raw(), x1.layout(), empty_buf.raw(), &huge, false, None)
    );

    // Errors allocate nothing.
    let x1_2d = rt::arange((6, &dev)).into_shape([2, 3]);
    witness!(0, "rank error allocates nothing", rt::searchsorted_f(&x1_2d, &x2, ()).unwrap_err());
    witness!(0, "side error allocates nothing", rt::searchsorted_f(&x1, &x2, "middle").unwrap_err());
    witness!(
        0,
        "sorter length error allocates nothing",
        rt::searchsorted_f(&x1, &x2, (SearchSide::Left, vec![0usize, 1])).unwrap_err()
    );
    witness!(
        0,
        "sorter range error allocates nothing",
        rt::searchsorted_f(&x1, &x2, (SearchSide::Left, vec![0usize, 1, 3])).unwrap_err()
    );
    witness!(
        0,
        "empty x2 sorter length error allocates nothing",
        rt::searchsorted_f(&x1, &empty_x2, (SearchSide::Left, vec![0usize])).unwrap_err()
    );
    let mismatch = unsafe { Layout::<IxD>::new_unchecked(vec![3], vec![], 0) };
    witness!(
        0,
        "shape/stride mismatch allocates nothing",
        dev.searchsorted(x1.raw(), &mismatch, x2.raw(), x2.layout(), false, None).unwrap_err()
    );
    let offset = unsafe { Layout::<IxD>::new_unchecked(vec![3], vec![1], 4) };
    witness!(
        0,
        "offset error allocates nothing",
        dev.searchsorted(x1.raw(), &offset, x2.raw(), x2.layout(), false, None).unwrap_err()
    );
    let upper = unsafe { Layout::<IxD>::new_unchecked(vec![4], vec![1], 0) };
    witness!(
        0,
        "bounds error allocates nothing",
        dev.searchsorted(x1.raw(), x1.layout(), x2.raw(), &upper, false, None).unwrap_err()
    );
    let overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 2], vec![1, 1], 0) };
    let x2_4 = rt::tensor_from_nested!([0i32, 1, 2, 3], &dev);
    witness!(
        0,
        "overlap error allocates nothing",
        dev.searchsorted(x1.raw(), x1.layout(), x2_4.raw(), &overlap, false, None).unwrap_err()
    );
    let neg = unsafe { Layout::<IxD>::new_unchecked(vec![3], vec![-1], 1) };
    witness!(
        0,
        "negative-min error allocates nothing",
        dev.searchsorted(x1.raw(), &neg, x2.raw(), x2.layout(), false, None).unwrap_err()
    );
}

#[test]
fn searching_grid_stride_many_outputs() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // 1,048,577 outputs > 4096 * 256: the grid-stride loop must cover the tail.
    let n2 = 1_048_577usize;
    let x1 = rt::tensor_from_nested!([0i8, 10, 20], &dev);
    let keys: Vec<i8> = (0..n2).map(|i| (i % 21) as i8).collect();
    let x2 = rt::asarray((keys, &dev));
    let out = rt::searchsorted(&x1, &x2, "left");
    assert_eq!(out.shape().as_slice(), &[n2]);
    let values = host_logical(&out);
    assert_eq!(values.len(), n2);
    assert_eq!(values[0], 0);
    assert_eq!(values[9], 1);
    assert_eq!(values[10], 1);
    assert_eq!(values[20], 2);
    assert_eq!(values[1_048_576], 1);
    for (i, &v) in values.iter().enumerate() {
        let key = (i % 21) as i8;
        let want = if key <= 0 {
            0
        } else if key <= 10 {
            1
        } else {
            2
        };
        assert_eq!(v, want, "grid-stride output at {i}");
    }

    // Empty x1 with a large output writes zeros through the same kernel.
    let empty_x1 = rt::asarray((Vec::<i8>::new(), &dev));
    let out0 = rt::searchsorted(&empty_x1, &x2, "right");
    assert_eq!(host_logical(&out0)[1_048_576], 0);
}

unsafe extern "C" fn hold_search_stream(arg: *mut std::ffi::c_void) {
    let flag = unsafe { &*(arg as *const AtomicBool) };
    while !flag.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

struct SearchStreamRelease(Arc<AtomicBool>);

impl Drop for SearchStreamRelease {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn hold_search_stream_until_release(device: &DeviceCuda, flag: Arc<AtomicBool>) -> SearchStreamRelease {
    unsafe {
        #[cfg(not(rstsr_hip))]
        crate::backend::cudarc::driver::result::stream::launch_host_function(
            device.stream().inner().cu_stream(),
            hold_search_stream,
            Arc::as_ptr(&flag) as *mut std::ffi::c_void,
        )
        .unwrap();
        #[cfg(rstsr_hip)]
        hiprc::hip::sys::hipLaunchHostFunc(
            device.stream().inner().cu_stream(),
            Some(hold_search_stream),
            Arc::as_ptr(&flag) as *mut std::ffi::c_void,
        )
        .result()
        .unwrap();
    }
    SearchStreamRelease(flag)
}

/// Releases a held producer gate and reports `timed_out = true` if `returned` was not set within
/// 500 ms; this turns a blocking implementation into a test failure instead of a hang.
fn spawn_search_watchdog(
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
