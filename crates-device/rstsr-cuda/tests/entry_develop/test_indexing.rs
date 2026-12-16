//! Direct development tests for the indexing family: compaction plans,
//! capacity/canary contracts, non-canonical layouts, 0-d paths, dtypes/bits,
//! foreign streams and alloc_trace witnesses. Shared with HIP by symlink.

use crate::backend::dtype::{CudaDType, CudaEqCmp};
use crate::backend::prelude_dev::*;
use half::{bf16, f16};
use num::complex::Complex;
use rstsr::prelude::*;

#[allow(non_camel_case_types)]
type c32 = Complex<f32>;
#[allow(non_camel_case_types)]
type c64 = Complex<f64>;

fn host_logical<T: Clone + CudaDType>(t: &Tensor<T, DeviceCuda, IxD>) -> Vec<T> {
    crate::host_nd(t)
}

fn is_layout_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_))
}

fn is_index_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::IndexError(_))
}

/// Visit-order coordinates of a contiguous tensor, without reading its values.
fn visit_coords(shape: &[usize], order: FlagOrder) -> Vec<Vec<usize>> {
    let n: usize = shape.iter().product();
    let rank = shape.len();
    let mut out = Vec::with_capacity(n);
    for lin in 0..n {
        let mut coords = vec![0usize; rank];
        let mut rem = lin;
        if order == RowMajor {
            for d in (0..rank).rev() {
                coords[d] = rem % shape[d];
                rem /= shape[d];
            }
        } else {
            for d in 0..rank {
                coords[d] = rem % shape[d];
                rem /= shape[d];
            }
        }
        out.push(coords);
    }
    out
}

/// Memory of a logically row-major value list under the given contiguous order.
fn memory_from_logical<T: Clone>(logical: &[T], shape: &[usize], order: FlagOrder) -> Vec<T> {
    let n: usize = shape.iter().product();
    assert_eq!(logical.len(), n);
    if n == 0 {
        return Vec::new();
    }
    let rank = shape.len();
    let mut strides = vec![1usize; rank];
    if order == RowMajor {
        for d in (0..rank.saturating_sub(1)).rev() {
            strides[d] = strides[d + 1] * shape[d + 1];
        }
    } else {
        for d in 1..rank {
            strides[d] = strides[d - 1] * shape[d - 1];
        }
    }
    let mut out = vec![logical[0].clone(); n];
    for (lin, val) in logical.iter().enumerate() {
        let mut rem = lin;
        let mut off = 0usize;
        for d in (0..rank).rev() {
            let coord = rem % shape[d];
            rem /= shape[d];
            off += coord * strides[d];
        }
        out[off] = val.clone();
    }
    out
}

fn check_nonzero_1d<T: CudaDType + CudaEqCmp>(dev: &DeviceCuda, values: Vec<T>, expected: Vec<usize>) {
    let a = rt::asarray((values, dev));
    let coords = rt::nonzero(&a);
    assert_eq!(coords.len(), 1);
    assert_eq!(host_logical(&coords[0]), expected, "tensor-level nonzero");
    assert_eq!(dev.nonzero_count(a.raw(), a.layout()).unwrap(), expected.len(), "direct nonzero_count");
}

/// Direct `nonzero_count` + `nonzero_fill` against a row-major expected coordinate list.
/// `slack` extra elements at the end of every output buffer must stay at the sentinel.
fn direct_nonzero_check<T: CudaDType + CudaEqCmp>(
    dev: &DeviceCuda,
    a: &Tensor<T, DeviceCuda, IxD>,
    expected: &[Vec<usize>],
    slack: usize,
) {
    assert_eq!(expected.len(), a.ndim());
    let count = expected[0].len();
    assert!(expected.iter().all(|e| e.len() == count));
    assert_eq!(dev.nonzero_count(a.raw(), a.layout()).unwrap(), count, "direct count");
    let sentinel = usize::MAX - 1;
    let out_len = count + slack;
    let mut outs: Vec<Tensor<usize, DeviceCuda, IxD>> =
        (0..a.ndim()).map(|_| rt::asarray((vec![sentinel; out_len], dev))).collect();
    {
        let mut raws: Vec<&mut CudaBuffer<MaybeUninit<usize>>> = Vec::with_capacity(a.ndim());
        for t in outs.iter_mut() {
            let ptr = t.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
            raws.push(unsafe { &mut *ptr });
        }
        dev.nonzero_fill(&mut raws, a.raw(), a.layout()).unwrap();
    }
    for (d, t) in outs.iter().enumerate() {
        let got = host_logical(t);
        assert_eq!(&got[..count], expected[d].as_slice(), "fill dim {d}");
        assert!(got[count..].iter().all(|&v| v == sentinel), "canary dim {d}");
    }
}

#[test]
fn nonzero_views_broadcast_and_order() {
    require_device!();
    let mut dev_row = DeviceCuda::new(0);
    dev_row.set_default_order(RowMajor);
    let mut dev_col = DeviceCuda::new(0);
    dev_col.set_default_order(ColMajor);

    // Broadcasted read-only source: RowMajor visits (0,0),(0,2),(1,0),(1,2).
    let base_r = rt::tensor_from_nested!([[1, 0, 2]], &dev_row);
    let a_r = base_r.broadcast_to(vec![2, 3]);
    let coords_r = rt::nonzero(&a_r);
    assert_eq!(host_logical(&coords_r[0]), vec![0, 0, 1, 1]);
    assert_eq!(host_logical(&coords_r[1]), vec![0, 2, 0, 2]);
    assert_eq!(dev_row.nonzero_count(a_r.raw(), a_r.layout()).unwrap(), 4);

    // ColMajor visits columns first: (0,0),(1,0),(0,2),(1,2).
    let base_c = rt::tensor_from_nested!([[1, 0, 2]], &dev_col);
    let a_c = base_c.broadcast_to(vec![2, 3]);
    let coords_c = rt::nonzero(&a_c);
    assert_eq!(host_logical(&coords_c[0]), vec![0, 1, 0, 1]);
    assert_eq!(host_logical(&coords_c[1]), vec![0, 0, 2, 2]);
    assert_eq!(dev_col.nonzero_count(a_c.raw(), a_c.layout()).unwrap(), 4);

    // Offset + negative-stride view, transposed view, and a 3-D permuted view.
    let base = rt::tensor_from_nested!([[0, 1, 2], [3, 0, 5], [6, 7, 8], [9, 10, 11]], &dev_row);
    let swapped = base.swapaxes(0, 1);
    let view = swapped.i((1..3, slice!(None, None, -2)));
    // view logical rows: swapped rows 1,2 (base columns 1,2) at columns 3,1
    let view_vals: Vec<i32> = view.to_contig(RowMajor).into_shape([-1]).to_vec();
    assert_eq!(view_vals, vec![10, 0, 11, 5]);
    let coords = rt::nonzero(&view);
    assert_eq!(host_logical(&coords[0]), vec![0, 1, 1]);
    assert_eq!(host_logical(&coords[1]), vec![0, 0, 1]);

    let b3 = rt::tensor_from_nested!([[[0, 1], [2, 0]], [[3, 0], [0, 4]]], &dev_col);
    let perm = b3.swapaxes(0, 2); // shape [2, 2, 2], device order stays ColMajor
    let coords = rt::nonzero(&perm);
    // ColMajor visit order over perm: (0,0,0)=0, (1,0,0)=2, (0,1,0)=3, (1,1,0)=0,
    // (0,0,1)=1, (1,0,1)=0, (0,1,1)=0, (1,1,1)=4.
    assert_eq!(host_logical(&coords[0]), vec![1, 0, 0, 1]);
    assert_eq!(host_logical(&coords[1]), vec![0, 1, 0, 1]);
    assert_eq!(host_logical(&coords[2]), vec![0, 0, 1, 1]);
}

#[test]
fn nonzero_zero_dim_and_static_dims_direct() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // 0-d: tensor layer rejects, direct API counts/fills as a size-one tensor.
    let a1: Tensor<i32, _, Ix0> = rt::full(([], 5, &dev)).into_dim::<Ix0>();
    let a0: Tensor<i32, _, Ix0> = rt::full(([], 0, &dev)).into_dim::<Ix0>();
    assert!(is_layout_error(&rt::nonzero_f(&a1).unwrap_err()));
    assert_eq!(dev.nonzero_count(a1.raw(), a1.layout()).unwrap(), 1);
    assert_eq!(dev.nonzero_count(a0.raw(), a0.layout()).unwrap(), 0);
    let mut no_out: [&mut CudaBuffer<MaybeUninit<usize>>; 0] = [];
    dev.nonzero_fill(&mut no_out, a1.raw(), a1.layout()).unwrap();
    dev.nonzero_fill(&mut no_out, a0.raw(), a0.layout()).unwrap();

    // Ix2 static dimensions: direct count and exact-capacity fill.
    let a2: Tensor<i32, _, Ix2> = rt::tensor_from_nested!([[0, 1, 2], [3, 0, 0]], &dev).into_dim::<Ix2>();
    assert_eq!(dev.nonzero_count(a2.raw(), a2.layout()).unwrap(), 3);
    let mut o0 = rt::asarray((vec![0usize; 3], &dev));
    let mut o1 = rt::asarray((vec![0usize; 3], &dev));
    {
        let p0 = o0.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
        let p1 = o1.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
        dev.nonzero_fill(&mut [unsafe { &mut *p0 }, unsafe { &mut *p1 }], a2.raw(), a2.layout()).unwrap();
    }
    assert_eq!(host_logical(&o0), vec![0, 0, 1]);
    assert_eq!(host_logical(&o1), vec![1, 2, 0]);

    // Empty inputs: count 0 and no writes even with nonempty canary buffers.
    let empty: Tensor<i32, _, Ix2> = rt::zeros(([0, 3], &dev)).into_dim::<Ix2>();
    assert_eq!(dev.nonzero_count(empty.raw(), empty.layout()).unwrap(), 0);
    let mut e0 = rt::asarray((vec![7usize; 2], &dev));
    let mut e1 = rt::asarray((vec![8usize; 2], &dev));
    {
        let p0 = e0.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
        let p1 = e1.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
        dev.nonzero_fill(&mut [unsafe { &mut *p0 }, unsafe { &mut *p1 }], empty.raw(), empty.layout()).unwrap();
    }
    assert_eq!(host_logical(&e0), vec![7, 7]);
    assert_eq!(host_logical(&e1), vec![8, 8]);
}

#[test]
fn nonzero_capacity_canaries_and_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let a = rt::tensor_from_nested!([[0, 1, 2], [3, 0, 0]], &dev);
    let expected = vec![vec![0, 0, 1], vec![1, 2, 0]];

    // Extra capacity leaves the canary tail intact; exact capacity writes only the count.
    direct_nonzero_check(&dev, &a, &expected, 2);
    direct_nonzero_check(&dev, &a, &expected, 0);

    // All-zero input: count 0, nonempty canary outputs untouched.
    let z = rt::tensor_from_nested!([[0, 0], [0, 0]], &dev);
    direct_nonzero_check(&dev, &z, &[vec![], vec![]], 2);
    direct_nonzero_check(&dev, &z, &[vec![], vec![]], 0);

    // Empty input with canary outputs (early return, no writes).
    let empty: Tensor<i32, _> = rt::zeros(([0, 3], &dev));
    direct_nonzero_check(&dev, &empty, &[vec![], vec![]], 2);

    let mut outs = [rt::asarray((vec![11usize; 3], &dev)), rt::asarray((vec![12usize; 3], &dev))];
    let pa = |t: &mut Tensor<usize, DeviceCuda, IxD>| -> *mut CudaBuffer<MaybeUninit<usize>> {
        t.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>
    };

    // Wrong output count (1 for a rank-2 nonzero_fill).
    {
        let mut o0 = rt::asarray((vec![1usize; 2], &dev));
        let p0 = pa(&mut o0);
        let err = dev.nonzero_fill(&mut [unsafe { &mut *p0 }], a.raw(), a.layout()).unwrap_err();
        assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&o0), vec![1, 1]);
    }

    // Unequal output lengths.
    {
        let mut l0 = rt::asarray((vec![1usize; 3], &dev));
        let mut l1 = rt::asarray((vec![2usize; 2], &dev));
        let p0 = pa(&mut l0);
        let p1 = pa(&mut l1);
        let err = dev.nonzero_fill(&mut [unsafe { &mut *p0 }, unsafe { &mut *p1 }], a.raw(), a.layout()).unwrap_err();
        assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
    }

    // Invalid input layout bounds (offset past the buffer).
    let bad_la = Layout::<IxD>::new(vec![2], vec![1], 100).unwrap();
    let small = rt::asarray((vec![1i32, 0i32], &dev));
    let err = dev.nonzero_count(small.raw(), &bad_la).unwrap_err();
    assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
    {
        let p0 = pa(&mut outs[0]);
        let err = dev.nonzero_fill(&mut [unsafe { &mut *p0 }], small.raw(), &bad_la).unwrap_err();
        assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&outs[0]), vec![11, 11, 11]);
    }

    // Invalid output bounds are also rejected before launch.
    {
        let p0 = pa(&mut outs[0]);
        let p1 = pa(&mut outs[1]);
        let err = dev.nonzero_fill(&mut [unsafe { &mut *p0 }, unsafe { &mut *p1 }], a.raw(), &bad_la).unwrap_err();
        assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
    }
}

#[test]
fn nonzero_block_boundaries() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Compaction plan boundaries: n = 1, 255, 256, 257.
    for n in [1usize, 255, 256, 257] {
        let all_true = rt::asarray((vec![1i32; n], &dev));
        let expected = vec![(0..n).collect::<Vec<_>>()];
        direct_nonzero_check(&dev, &all_true, &expected, 2);
        direct_nonzero_check(&dev, &all_true, &expected, 0);
    }
    for n in [1usize, 255, 256, 257] {
        let all_false: Tensor<i32, _, IxD> = rt::zeros(([n], &dev));
        direct_nonzero_check(&dev, &all_false, &[vec![]], 2);
        direct_nonzero_check(&dev, &all_false, &[vec![]], 0);
    }

    // Sparse pattern crossing the 257-element chunk boundary and tile boundaries.
    {
        let n = 257usize;
        let mut vals = vec![0i32; n];
        let mut exp = vec![0usize, 17, 128, 129, 254, 255, 256];
        for &i in &exp {
            vals[i] = i as i32 + 1;
        }
        exp.sort_unstable();
        direct_nonzero_check(&dev, &rt::asarray((vals, &dev)), &[exp], 2);
    }

    // n = 65536, 2-D, both device orders: every element except the (0, ...) first visit is nonzero.
    let shape = [256usize, 256];
    for order in [RowMajor, ColMajor] {
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        let a = rt::arange((65536usize, &d)).into_shape(shape);
        let coords = rt::nonzero(&a);
        assert_eq!(coords.len(), 2);
        let visits = visit_coords(&shape, order);
        let exp0: Vec<usize> = visits[1..].iter().map(|c| c[0]).collect();
        let exp1: Vec<usize> = visits[1..].iter().map(|c| c[1]).collect();
        assert_eq!(host_logical(&coords[0]), exp0, "n=65536 order {order:?}");
        assert_eq!(host_logical(&coords[1]), exp1, "n=65536 order {order:?}");
        assert_eq!(d.nonzero_count(a.raw(), a.layout()).unwrap(), 65535);
    }

    // n = 65537: 257-element chunks with two tiles in most blocks; direct fill with canaries.
    {
        let n = 65537usize;
        let all_true = rt::asarray((vec![7i32; n], &dev));
        let expected = vec![(0..n).collect::<Vec<_>>()];
        direct_nonzero_check(&dev, &all_true, &expected, 2);
    }

    // n = 65537 sparse: tensor-level coords and count.
    {
        let n = 65537usize;
        let mut vals = vec![0i32; n];
        let mut exp = Vec::new();
        for (i, v) in vals.iter_mut().enumerate() {
            if i == 0 || i == 256 || i == 257 || i % 4096 == 1 || i + 2 >= n {
                *v = 1;
                exp.push(i);
            }
        }
        let a = rt::asarray((vals, &dev));
        let coords = rt::nonzero(&a);
        assert_eq!(host_logical(&coords[0]), exp);
        assert_eq!(dev.nonzero_count(a.raw(), a.layout()).unwrap(), exp.len());
    }
}

#[test]
fn nonzero_dtypes_and_bits() {
    require_device!();
    let dev = DeviceCuda::new(0);

    check_nonzero_1d(&dev, vec![true, false, true, false], vec![0, 2]);
    check_nonzero_1d(&dev, vec![0i8, 1, -1, 0], vec![1, 2]);
    check_nonzero_1d(&dev, vec![0i16, -1, 0, 2], vec![1, 3]);
    check_nonzero_1d(&dev, vec![0i32, 1, 0, -2], vec![1, 3]);
    check_nonzero_1d(&dev, vec![0i64, i64::MIN, 0, i64::MAX], vec![1, 3]);
    check_nonzero_1d(&dev, vec![0isize, -1, 0, 1], vec![1, 3]);
    check_nonzero_1d(&dev, vec![0u8, 1, 0, 255], vec![1, 3]);
    check_nonzero_1d(&dev, vec![0u16, 1, 0, 2], vec![1, 3]);
    check_nonzero_1d(&dev, vec![0u32, 1, 0, u32::MAX], vec![1, 3]);
    check_nonzero_1d(&dev, vec![0u64, 1, 0, u64::MAX], vec![1, 3]);
    check_nonzero_1d(&dev, vec![0usize, 1, 0, usize::MAX], vec![1, 3]);

    // Floats: -0 is zero, NaN and subnormals are nonzero.
    check_nonzero_1d(&dev, vec![0.0f32, -0.0, f32::NAN, f32::from_bits(1), 1.0, f32::INFINITY, -f32::INFINITY], vec![
        2, 3, 4, 5, 6,
    ]);
    check_nonzero_1d(
        &dev,
        vec![0.0f64, -0.0, f64::from_bits(0x7ff8_0000_0000_1234), f64::from_bits(1), 1.0, f64::INFINITY],
        vec![2, 3, 4, 5],
    );

    // half/bf16: normal, NaN and signed zero; subnormal probe is hardware evidence.
    let f16_vals = vec![
        f16::from_bits(0x0000),
        f16::from_bits(0x8000),
        f16::from_bits(0x7e00),
        f16::from_bits(0x3c00),
        f16::from_bits(0xbc00),
        f16::from_bits(0x7c00),
        f16::from_bits(0x0001),
    ];
    check_nonzero_1d(&dev, f16_vals, vec![2, 3, 4, 5, 6]);
    let bf16_vals = vec![
        bf16::from_bits(0x0000),
        bf16::from_bits(0x8000),
        bf16::from_bits(0x7fc0),
        bf16::from_bits(0x3f80),
        bf16::from_bits(0xbf80),
        bf16::from_bits(0x7f80),
        bf16::from_bits(0x0001),
    ];
    check_nonzero_1d(&dev, bf16_vals, vec![2, 3, 4, 5, 6]);

    // Complex: nonzero when either component is nonzero.
    let c32_vals = vec![
        c32::new(0.0, 0.0),
        c32::new(-0.0, 0.0),
        c32::new(0.0, -0.0),
        c32::new(1.0, 0.0),
        c32::new(0.0, -1.0),
        c32::new(f32::NAN, 0.0),
        c32::new(0.0, f32::NAN),
        c32::new(1e-30, 0.0),
    ];
    check_nonzero_1d(&dev, c32_vals, vec![3, 4, 5, 6, 7]);
    let c64_vals = vec![
        c64::new(0.0, 0.0),
        c64::new(-0.0, 0.0),
        c64::new(0.0, -0.0),
        c64::new(1.0, 0.0),
        c64::new(0.0, -1.0),
        c64::new(f64::NAN, 0.0),
        c64::new(0.0, f64::NAN),
    ];
    check_nonzero_1d(&dev, c64_vals, vec![3, 4, 5, 6]);
}

fn direct_mask_select_check<T, DA, DM>(
    dev: &DeviceCuda,
    a_raw: &CudaBuffer<T>,
    la: &Layout<DA>,
    mask_raw: &CudaBuffer<bool>,
    lm: &Layout<DM>,
    out_shape: &[usize],
    expected_logical: &[T],
    sentinel: T,
) where
    T: CudaDType + PartialEq,
    DA: DimAPI,
    DM: DimAPI,
{
    let total: usize = out_shape.iter().product();
    assert_eq!(expected_logical.len(), total);
    let expected_mem = memory_from_logical(expected_logical, out_shape, dev.default_order());
    let mut c = rt::asarray((vec![sentinel; total + 2], dev));
    {
        let ptr = c.raw_mut() as *mut CudaBuffer<T> as *mut CudaBuffer<MaybeUninit<T>>;
        dev.mask_select(unsafe { &mut *ptr }, a_raw, la, mask_raw, lm).unwrap();
    }
    let got = host_logical(&c);
    assert_eq!(&got[..total], expected_mem.as_slice(), "canonical memory shape {out_shape:?}");
    assert_eq!(&got[total..], &[sentinel, sentinel], "canary tail");
}

#[test]
fn mask_select_direct_canonical_views_and_orders() {
    require_device!();
    let mut dev_row = DeviceCuda::new(0);
    dev_row.set_default_order(RowMajor);
    let mut dev_col = DeviceCuda::new(0);
    dev_col.set_default_order(ColMajor);

    // Trailing rank 2, count > 1, both orders: canonical memory and canaries.
    let expected = vec![0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17];
    for (order, dev) in [(RowMajor, &dev_row), (ColMajor, &dev_col)] {
        let a = rt::tensor_from_nested!(
            [[[0, 1, 2], [3, 4, 5]], [[6, 7, 8], [9, 10, 11]], [[12, 13, 14], [15, 16, 17]], [[18, 19, 20], [
                21, 22, 23
            ]]],
            dev
        );
        let m = rt::tensor_from_nested!([true, false, true, false], dev);
        let a_before = host_logical(&a);
        let m_before = host_logical(&m);
        direct_mask_select_check(dev, a.raw(), a.layout(), m.raw(), m.layout(), &[2, 2, 3], &expected, -99);
        assert_eq!(host_logical(&a), a_before, "source untouched ({order:?})");
        assert_eq!(host_logical(&m), m_before, "mask untouched ({order:?})");
    }

    // RowMajor offset + negative-stride source and mask views (prefix mask).
    {
        let base = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], &dev_row);
        let src = base.i((slice!(1, 4), slice!(None, None, -1)));
        let mask_base = rt::tensor_from_nested!([true, false, true, false], &dev_row);
        let mask = mask_base.i(slice!(2, None, -1));
        let base_before = host_logical(&base);
        let mask_before = host_logical(&mask_base);
        direct_mask_select_check(
            &dev_row,
            src.raw(),
            src.layout(),
            mask.raw(),
            mask.layout(),
            &[2, 3],
            &[5, 4, 3, 11, 10, 9],
            -99,
        );
        assert_eq!(host_logical(&base), base_before);
        assert_eq!(host_logical(&mask_base), mask_before);
    }

    // ColMajor offset + negative/strided source and mask views (prefix mask).
    {
        let base = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], &dev_col);
        let src = base.i((slice!(1, 4), slice!(None, None, -2)));
        let mask_base = rt::tensor_from_nested!([false, true, false, true, false, false], &dev_col);
        let mask = mask_base.i(slice!(5, None, -2));
        let base_before = host_logical(&base);
        let mask_before = host_logical(&mask_base);
        direct_mask_select_check(
            &dev_col,
            src.raw(),
            src.layout(),
            mask.raw(),
            mask.layout(),
            &[2, 2],
            &[8, 6, 11, 9],
            -99,
        );
        assert_eq!(host_logical(&base), base_before);
        assert_eq!(host_logical(&mask_base), mask_before);
    }

    // Full-rank mask: the count axis follows the device visit order.
    {
        let a_r = rt::tensor_from_nested!([[0, 1], [2, 3]], &dev_row);
        let m_r = rt::tensor_from_nested!([[false, true], [true, false]], &dev_row);
        direct_mask_select_check(&dev_row, a_r.raw(), a_r.layout(), m_r.raw(), m_r.layout(), &[2], &[1, 2], -99);
        let a_c = rt::tensor_from_nested!([[0, 1], [2, 3]], &dev_col);
        let m_c = rt::tensor_from_nested!([[false, true], [true, false]], &dev_col);
        direct_mask_select_check(&dev_col, a_c.raw(), a_c.layout(), m_c.raw(), m_c.layout(), &[2], &[2, 1], -99);
    }

    // Broadcasted mask (same-rank broadcast) in both orders.
    {
        let a_r = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev_row);
        let m_owner_r = rt::tensor_from_nested!([[true, false, true]], &dev_row);
        let m_r = m_owner_r.broadcast_to(vec![2, 3]);
        direct_mask_select_check(&dev_row, a_r.raw(), a_r.layout(), m_r.raw(), m_r.layout(), &[4], &[0, 2, 3, 5], -99);

        let a_c = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev_col);
        let m_owner_c = rt::tensor_from_nested!([[true, false, true]], &dev_col);
        let m_c = m_owner_c.broadcast_to(vec![2, 3]);
        direct_mask_select_check(&dev_col, a_c.raw(), a_c.layout(), m_c.raw(), m_c.layout(), &[4], &[0, 3, 2, 5], -99);
    }

    // Broadcasted read-only source in both orders.
    {
        let s_owner_r = rt::tensor_from_nested!([[1, 2, 3]], &dev_row);
        let s_r = s_owner_r.broadcast_to(vec![2, 3]);
        let m_r = rt::tensor_from_nested!([true, false], &dev_row);
        direct_mask_select_check(&dev_row, s_r.raw(), s_r.layout(), m_r.raw(), m_r.layout(), &[1, 3], &[1, 2, 3], -99);

        let s_owner_c = rt::tensor_from_nested!([[1, 2, 3]], &dev_col);
        let s_c = s_owner_c.broadcast_to(vec![2, 3]);
        let m_c = rt::tensor_from_nested!([true, false], &dev_col);
        direct_mask_select_check(&dev_col, s_c.raw(), s_c.layout(), m_c.raw(), m_c.layout(), &[1, 3], &[1, 2, 3], -99);
    }

    // 0-d mask: always adds a count axis of length 0 or 1; dm == 0 special path.
    for dev in [&dev_row, &dev_col] {
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], dev);
        let mt = rt::full(([], true, dev));
        direct_mask_select_check(dev, a.raw(), a.layout(), mt.raw(), mt.layout(), &[1, 2, 3], &[0, 1, 2, 3, 4, 5], -99);
    }

    // 0-d tensor and 0-d mask: static Ix0 layouts on both sides.
    for dev in [&dev_row, &dev_col] {
        let s: Tensor<i32, _, Ix0> = rt::full(([], 7, dev)).into_dim::<Ix0>();
        let mt: Tensor<bool, _, Ix0> = rt::full(([], true, dev)).into_dim::<Ix0>();
        direct_mask_select_check(dev, s.raw(), s.layout(), mt.raw(), mt.layout(), &[1], &[7], -99);
    }
}

#[test]
fn mask_select_zero_d_empty_paths_and_errors() {
    require_device!();
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(RowMajor);

    // 0-d mask false: empty c (early return) and oversized canary c (kernel writes nothing).
    {
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev);
        let mf = rt::full(([], false, &dev));
        let mut empty = CudaBuffer::<MaybeUninit<i32>>::new_f(dev.stream(), 0).unwrap();
        dev.mask_select(&mut empty, a.raw(), a.layout(), mf.raw(), mf.layout()).unwrap();
        let out = rt::mask_select(&a, &mf);
        assert_eq!(out.shape(), &vec![0, 2, 3]);
        assert!(host_logical(&out).is_empty());

        let mut c = rt::asarray((vec![-7i32; 8], &dev));
        {
            let ptr = c.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            dev.mask_select(unsafe { &mut *ptr }, a.raw(), a.layout(), mf.raw(), mf.layout()).unwrap();
        }
        assert_eq!(host_logical(&c), vec![-7; 8], "false 0-d mask writes nothing");
    }

    // 0-d tensor + 0-d mask false.
    {
        let s: Tensor<i32, _, Ix0> = rt::full(([], 7, &dev)).into_dim::<Ix0>();
        let mf: Tensor<bool, _, Ix0> = rt::full(([], false, &dev)).into_dim::<Ix0>();
        let mut empty = CudaBuffer::<MaybeUninit<i32>>::new_f(dev.stream(), 0).unwrap();
        dev.mask_select(&mut empty, s.raw(), s.layout(), mf.raw(), mf.layout()).unwrap();
        let out = rt::mask_select(&s, &mf);
        assert_eq!(out.shape(), &vec![0]);
        assert!(host_logical(&out).is_empty());
    }

    // All-false prefix mask, B > 0: empty c and canary c.
    {
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev);
        let m = rt::tensor_from_nested!([false, false], &dev);
        let mut empty = CudaBuffer::<MaybeUninit<i32>>::new_f(dev.stream(), 0).unwrap();
        dev.mask_select(&mut empty, a.raw(), a.layout(), m.raw(), m.layout()).unwrap();
        let mut c = rt::asarray((vec![-3i32; 5], &dev));
        {
            let ptr = c.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            dev.mask_select(unsafe { &mut *ptr }, a.raw(), a.layout(), m.raw(), m.layout()).unwrap();
        }
        assert_eq!(host_logical(&c), vec![-3; 5]);
        let out = rt::mask_select(&a, &m);
        assert_eq!(out.shape(), &vec![0, 3]);
        assert!(host_logical(&out).is_empty());
    }

    // Trailing zero block with zero and nonzero mask counts, both orders.
    for order in [RowMajor, ColMajor] {
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        let dev = &d;
        let a: Tensor<i32, _> = rt::zeros(([3, 0], dev));
        let m_false = rt::tensor_from_nested!([false, false, false], dev);
        direct_mask_select_check(
            dev,
            a.raw(),
            a.layout(),
            m_false.raw(),
            m_false.layout(),
            &[0, 0],
            &[] as &[i32],
            -99,
        );
        let out = rt::mask_select(&a, &m_false);
        assert_eq!(out.shape(), &vec![0, 0]);
        assert!(host_logical(&out).is_empty());

        let m_true = rt::tensor_from_nested!([true, false, true], dev);
        direct_mask_select_check(dev, a.raw(), a.layout(), m_true.raw(), m_true.layout(), &[2, 0], &[] as &[i32], -99);
        let out = rt::mask_select(&a, &m_true);
        assert_eq!(out.shape(), &vec![2, 0]);
        assert!(host_logical(&out).is_empty());

        let mt = rt::full(([], true, dev));
        direct_mask_select_check(dev, a.raw(), a.layout(), mt.raw(), mt.layout(), &[1, 3, 0], &[] as &[i32], -99);
        let out = rt::mask_select(&a, &mt);
        assert_eq!(out.shape(), &vec![1, 3, 0]);
        assert!(host_logical(&out).is_empty());
    }

    // Zero-size mask axis and empty tensor.
    {
        let a = rt::arange((6usize, &dev)).into_shape([3, 2]);
        let m0: Tensor<bool, _> = rt::full(([0], false, &dev));
        direct_mask_select_check(
            &dev,
            a.raw(),
            a.layout(),
            m0.raw(),
            m0.layout(),
            &[0, 2],
            &[] as &[usize],
            usize::MAX - 1,
        );
        let out = rt::mask_select(&a, &m0);
        assert_eq!(out.shape(), &vec![0, 2]);
        assert!(host_logical(&out).is_empty());

        let ae: Tensor<i32, _> = rt::zeros(([0, 2], &dev));
        let me: Tensor<bool, _> = rt::full(([0], false, &dev));
        direct_mask_select_check(&dev, ae.raw(), ae.layout(), me.raw(), me.layout(), &[0, 2], &[] as &[i32], -99);
        let out = rt::mask_select(&ae, &me);
        assert_eq!(out.shape(), &vec![0, 2]);
        assert!(host_logical(&out).is_empty());
    }

    // Nonempty c shorter than one block: capacity error, no write.
    {
        let a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev);
        let m = rt::tensor_from_nested!([true, false, true], &dev);
        let mut c = rt::asarray((vec![-5i32; 1], &dev));
        let ptr = c.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
        let err = dev.mask_select(unsafe { &mut *ptr }, a.raw(), a.layout(), m.raw(), m.layout()).unwrap_err();
        assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&c), vec![-5]);
    }

    // Invalid bounds on source or mask layouts.
    {
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev);
        let m = rt::tensor_from_nested!([true, false], &dev);
        let bad_la = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 100).unwrap();
        let mut empty = CudaBuffer::<MaybeUninit<i32>>::new_f(dev.stream(), 0).unwrap();
        let err = dev.mask_select(&mut empty, a.raw(), &bad_la, m.raw(), m.layout()).unwrap_err();
        assert!(is_layout_error(&err), "source bounds: expected InvalidLayout, got {err}");

        let bad_lm = Layout::<IxD>::new(vec![2], vec![1], 100).unwrap();
        let mut empty2 = CudaBuffer::<MaybeUninit<i32>>::new_f(dev.stream(), 0).unwrap();
        let err = dev.mask_select(&mut empty2, a.raw(), a.layout(), m.raw(), &bad_lm).unwrap_err();
        assert!(is_layout_error(&err), "mask bounds: expected InvalidLayout, got {err}");
    }

    // Structural mask errors: rank too large and axis mismatch.
    {
        let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev);
        let mut empty = CudaBuffer::<MaybeUninit<i32>>::new_f(dev.stream(), 0).unwrap();
        let bad_rank = rt::tensor_from_nested!([[[true], [false], [true]], [[false], [true], [false]]], &dev);
        let err = dev.mask_select(&mut empty, a.raw(), a.layout(), bad_rank.raw(), bad_rank.layout()).unwrap_err();
        assert!(is_index_error(&err), "rank: expected IndexError, got {err}");

        let bad_shape = rt::tensor_from_nested!([[true, false], [false, true]], &dev);
        let mut empty2 = CudaBuffer::<MaybeUninit<i32>>::new_f(dev.stream(), 0).unwrap();
        let err = dev.mask_select(&mut empty2, a.raw(), a.layout(), bad_shape.raw(), bad_shape.layout()).unwrap_err();
        assert!(is_index_error(&err), "shape: expected IndexError, got {err}");
    }
}

fn direct_mask_fill_owned<T: CudaDType, R>(
    dev: &DeviceCuda,
    a: &mut Tensor<T, DeviceCuda, IxD>,
    mask: &TensorAny<R, bool, DeviceCuda, IxD>,
    value: T,
) where
    R: DataAPI<Data = CudaBuffer<bool>>,
{
    let la = a.layout().clone();
    let lm = mask.layout().clone();
    dev.mask_fill(a.raw_mut(), &la, mask.raw(), &lm, value).unwrap();
}

#[test]
fn mask_fill_direct_views_broadcast_zero_d_and_errors() {
    require_device!();
    let mut dev_row = DeviceCuda::new(0);
    dev_row.set_default_order(RowMajor);
    let mut dev_col = DeviceCuda::new(0);
    dev_col.set_default_order(ColMajor);

    // Prefix and trailing masks on owned targets.
    {
        let mut a = rt::tensor_from_nested!([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], &dev_row);
        let m = rt::tensor_from_nested!([true, false, true], &dev_row);
        direct_mask_fill_owned(&dev_row, &mut a, &m, 9);
        assert_eq!(host_logical(&a), vec![9, 9, 9, 9, 4, 5, 6, 7, 9, 9, 9, 9]);
    }
    {
        let mut a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev_row);
        let m = rt::tensor_from_nested!([true, false, true], &dev_row);
        direct_mask_fill_owned(&dev_row, &mut a, &m, -1);
        assert_eq!(host_logical(&a), vec![-1, -1, 2, 3, -1, -1]);
    }

    // RowMajor offset + negative-stride target view.
    {
        let mut base = rt::tensor_from_nested!([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], &dev_row);
        let mask = rt::tensor_from_nested!([true, false], &dev_row);
        {
            let mut view = base.i_mut((slice!(1, 3), slice!(None, None, -1)));
            let lv = view.layout().clone();
            let lm = mask.layout().clone();
            dev_row.mask_fill(view.raw_mut(), &lv, mask.raw(), &lm, 9).unwrap();
        }
        assert_eq!(host_logical(&base), vec![0, 1, 2, 3, 9, 9, 9, 9, 8, 9, 10, 11]);
    }

    // RowMajor strided target view (columns 0 and 2).
    {
        let mut base = rt::tensor_from_nested!([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], &dev_row);
        let mask = rt::tensor_from_nested!([true, false, true], &dev_row);
        {
            let mut view = base.i_mut((.., slice!(None, None, 2)));
            let lv = view.layout().clone();
            let lm = mask.layout().clone();
            dev_row.mask_fill(view.raw_mut(), &lv, mask.raw(), &lm, 7).unwrap();
        }
        assert_eq!(host_logical(&base), vec![7, 1, 7, 3, 4, 5, 6, 7, 7, 9, 7, 11]);
    }

    // ColMajor offset + negative/strided target and mask views.
    {
        let mut base = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], &dev_col);
        let mask_base = rt::tensor_from_nested!([false, true, false, true, false, false], &dev_col);
        let mask = mask_base.i(slice!(5, None, -2));
        {
            let mut view = base.i_mut((slice!(1, 4), slice!(None, None, -2)));
            let lv = view.layout().clone();
            let lm = mask.layout().clone();
            dev_col.mask_fill(view.raw_mut(), &lv, mask.raw(), &lm, 9).unwrap();
        }
        assert_eq!(host_logical(&base), vec![0, 1, 2, 3, 4, 5, 9, 7, 9, 9, 10, 9]);
        assert_eq!(host_logical(&mask_base), vec![false, true, false, true, false, false]);
    }

    // Broadcasted mask is allowed on row- and column-major targets.
    {
        let mut a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev_row);
        let m_owner = rt::tensor_from_nested!([[true, false, true]], &dev_row);
        let m = m_owner.broadcast_to(vec![2, 3]);
        direct_mask_fill_owned(&dev_row, &mut a, &m, 7);
        assert_eq!(host_logical(&a), vec![7, 1, 7, 7, 4, 7]);

        let mut a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev_col);
        let m_owner = rt::tensor_from_nested!([[true, false, true]], &dev_col);
        let m = m_owner.broadcast_to(vec![2, 3]);
        direct_mask_fill_owned(&dev_col, &mut a, &m, 7);
        assert_eq!(host_logical(&a), vec![7, 1, 7, 7, 4, 7]);
    }

    // 0-d mask on a 2-D target (true fills all, false leaves unchanged).
    {
        let mut a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev_row);
        let mt = rt::full(([], true, &dev_row));
        let mf = rt::full(([], false, &dev_row));
        let la = a.layout().clone();
        dev_row.mask_fill(a.raw_mut(), &la, mt.raw(), mt.layout(), 9).unwrap();
        assert_eq!(host_logical(&a), vec![9; 6]);
        dev_row.mask_fill(a.raw_mut(), &la, mf.raw(), mf.layout(), 1).unwrap();
        assert_eq!(host_logical(&a), vec![9; 6]);
    }

    // 0-d target with a 0-d mask: static Ix0 layouts on both sides.
    {
        let mut s: Tensor<i32, _, Ix0> = rt::full(([], 3, &dev_row)).into_dim::<Ix0>();
        let mt: Tensor<bool, _, Ix0> = rt::full(([], true, &dev_row)).into_dim::<Ix0>();
        let mf: Tensor<bool, _, Ix0> = rt::full(([], false, &dev_row)).into_dim::<Ix0>();
        let ls = s.layout().clone();
        dev_row.mask_fill(s.raw_mut(), &ls, mt.raw(), mt.layout(), 4).unwrap();
        assert_eq!(s.to_scalar(), 4);
        dev_row.mask_fill(s.raw_mut(), &ls, mf.raw(), mf.layout(), 8).unwrap();
        assert_eq!(s.to_scalar(), 4);
    }

    // Empty target, all-false mask, and zero-size mask axis.
    {
        let mut empty: Tensor<i32, _> = rt::zeros(([0, 2], &dev_row));
        let m_empty: Tensor<bool, _> = rt::full(([0], false, &dev_row));
        direct_mask_fill_owned(&dev_row, &mut empty, &m_empty, 5);
        assert!(host_logical(&empty).is_empty());

        let mut a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev_row);
        let m0: Tensor<bool, _> = rt::full(([0], false, &dev_row));
        let la = a.layout().clone();
        dev_row.mask_fill(a.raw_mut(), &la, m0.raw(), m0.layout(), 9).unwrap();
        assert_eq!(host_logical(&a), vec![0, 1, 2, 3, 4, 5], "zero-size mask selects nothing");

        let m_false = rt::tensor_from_nested!([false, false, false], &dev_row);
        direct_mask_fill_owned(&dev_row, &mut a, &m_false, 9);
        assert_eq!(host_logical(&a), vec![0, 1, 2, 3, 4, 5]);
    }

    // Broadcasted target is rejected without writing.
    {
        let mut b = rt::full(([3], 1i32, &dev_row)).into_broadcast(vec![2, 3]);
        assert!(b.layout().is_broadcasted());
        let before = host_logical(&b);
        let m = rt::tensor_from_nested!([[true, false, true], [false, true, false]], &dev_row);
        let lb = b.layout().clone();
        let lm = m.layout().clone();
        let err = dev_row.mask_fill(b.raw_mut(), &lb, m.raw(), &lm, 9).unwrap_err();
        assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&b), before);
    }

    // Invalid target/mask bounds and structural mask errors leave the target unchanged.
    {
        let mut a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev_row);
        let m = rt::tensor_from_nested!([true, false], &dev_row);
        let before = host_logical(&a);

        let bad_la = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 100).unwrap();
        let lm = m.layout().clone();
        let err = dev_row.mask_fill(a.raw_mut(), &bad_la, m.raw(), &lm, 9).unwrap_err();
        assert!(is_layout_error(&err), "target bounds: expected InvalidLayout, got {err}");

        let bad_lm = Layout::<IxD>::new(vec![2], vec![1], 100).unwrap();
        let la = a.layout().clone();
        let err = dev_row.mask_fill(a.raw_mut(), &la, m.raw(), &bad_lm, 9).unwrap_err();
        assert!(is_layout_error(&err), "mask bounds: expected InvalidLayout, got {err}");

        let bad_rank = rt::tensor_from_nested!([[[true], [false], [true]], [[false], [true], [false]]], &dev_row);
        let lmr = bad_rank.layout().clone();
        let err = dev_row.mask_fill(a.raw_mut(), &la, bad_rank.raw(), &lmr, 9).unwrap_err();
        assert!(is_index_error(&err), "rank: expected IndexError, got {err}");

        let bad_shape = rt::tensor_from_nested!([[true, false], [false, true]], &dev_row);
        let lms = bad_shape.layout().clone();
        let err = dev_row.mask_fill(a.raw_mut(), &la, bad_shape.raw(), &lms, 9).unwrap_err();
        assert!(is_index_error(&err), "shape: expected IndexError, got {err}");

        assert_eq!(host_logical(&a), before, "failed mask_fill never writes");
    }
}

fn check_mask_fill_value<T: CudaDType + PartialEq + core::fmt::Debug>(
    dev: &DeviceCuda,
    init: Vec<T>,
    mask: Vec<bool>,
    value: T,
    expected: Vec<T>,
) {
    let mut a = rt::asarray((init, dev));
    let m = rt::asarray((mask, dev));
    direct_mask_fill_owned(dev, &mut a, &m, value);
    assert_eq!(host_logical(&a), expected);
}

fn check_mask_select_1d<T: CudaDType + PartialEq + core::fmt::Debug>(
    dev: &DeviceCuda,
    values: Vec<T>,
    mask: Vec<bool>,
    expected: Vec<T>,
) {
    let a = rt::asarray((values, dev));
    let m = rt::asarray((mask, dev));
    let out = rt::mask_select(&a, &m);
    assert_eq!(out.shape(), &vec![expected.len()]);
    assert_eq!(host_logical(&out), expected);
}

#[test]
fn mask_fill_and_select_dtypes() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // mask_fill value passes through for every supported dtype family.
    check_mask_fill_value(&dev, vec![true, false, true, false], vec![false, true, false, true], true, vec![true; 4]);
    check_mask_fill_value(&dev, vec![-1i8, 0, 1, 2], vec![true, false, true, false], i8::MIN, vec![
        i8::MIN,
        0,
        i8::MIN,
        2,
    ]);
    check_mask_fill_value(&dev, vec![-1i16, 0, 1, 2], vec![true, false, true, false], i16::MIN, vec![
        i16::MIN,
        0,
        i16::MIN,
        2,
    ]);
    check_mask_fill_value(&dev, vec![-1i32, 0, 1, 2], vec![true, false, true, false], i32::MIN, vec![
        i32::MIN,
        0,
        i32::MIN,
        2,
    ]);
    check_mask_fill_value(&dev, vec![-1i64, 0, 1, 2], vec![true, false, true, false], i64::MIN, vec![
        i64::MIN,
        0,
        i64::MIN,
        2,
    ]);
    check_mask_fill_value(&dev, vec![-1isize, 0, 1, 2], vec![true, false, true, false], isize::MIN, vec![
        isize::MIN,
        0,
        isize::MIN,
        2,
    ]);
    check_mask_fill_value(&dev, vec![0u8, 1, 2, 3], vec![true, false, true, false], u8::MAX, vec![
        u8::MAX,
        1,
        u8::MAX,
        3,
    ]);
    check_mask_fill_value(&dev, vec![0u16, 1, 2, 3], vec![true, false, true, false], u16::MAX, vec![
        u16::MAX,
        1,
        u16::MAX,
        3,
    ]);
    check_mask_fill_value(&dev, vec![0u32, 1, 2, 3], vec![true, false, true, false], u32::MAX, vec![
        u32::MAX,
        1,
        u32::MAX,
        3,
    ]);
    check_mask_fill_value(&dev, vec![0u64, 1, 2, 3], vec![true, false, true, false], u64::MAX, vec![
        u64::MAX,
        1,
        u64::MAX,
        3,
    ]);
    check_mask_fill_value(&dev, vec![0usize, 1, 2, 3], vec![true, false, true, false], usize::MAX, vec![
        usize::MAX,
        1,
        usize::MAX,
        3,
    ]);
    check_mask_fill_value(&dev, vec![0.0f32; 4], vec![true, false, true, false], -2.25f32, vec![
        -2.25, 0.0, -2.25, 0.0,
    ]);
    check_mask_fill_value(&dev, vec![0.0f64; 4], vec![true, false, true, false], -2.25f64, vec![
        -2.25, 0.0, -2.25, 0.0,
    ]);
    check_mask_fill_value(&dev, vec![f16::from_f32(0.0); 4], vec![true, false, true, false], f16::from_f32(1.5), vec![
        f16::from_f32(1.5),
        f16::from_f32(0.0),
        f16::from_f32(1.5),
        f16::from_f32(0.0),
    ]);
    check_mask_fill_value(
        &dev,
        vec![bf16::from_f32(0.0); 4],
        vec![true, false, true, false],
        bf16::from_f32(1.5),
        vec![bf16::from_f32(1.5), bf16::from_f32(0.0), bf16::from_f32(1.5), bf16::from_f32(0.0)],
    );
    check_mask_fill_value(
        &dev,
        vec![c32::new(0.0, 0.0); 4],
        vec![true, false, true, false],
        c32::new(1.5, -2.5),
        vec![c32::new(1.5, -2.5), c32::new(0.0, 0.0), c32::new(1.5, -2.5), c32::new(0.0, 0.0)],
    );
    check_mask_fill_value(
        &dev,
        vec![c64::new(0.0, 0.0); 4],
        vec![true, false, true, false],
        c64::new(1.5, -2.5),
        vec![c64::new(1.5, -2.5), c64::new(0.0, 0.0), c64::new(1.5, -2.5), c64::new(0.0, 0.0)],
    );

    // mask_select value copy for every supported dtype family.
    check_mask_select_1d(
        &dev,
        vec![true, false, true, false, true, false],
        vec![true, false, true, false, true, false],
        vec![true, true, true],
    );
    check_mask_select_1d(&dev, vec![0i8, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0i16, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0i32, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0i64, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0isize, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0u8, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0u16, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0u32, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0u64, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(&dev, vec![0usize, 1, 2, 3, 4, 5], vec![true, false, true, false, true, false], vec![0, 2, 4]);
    check_mask_select_1d(
        &dev,
        vec![0.0f32, 1.5, -2.0, 3.25, 4.0, 5.5],
        vec![true, false, true, false, true, false],
        vec![0.0, -2.0, 4.0],
    );
    check_mask_select_1d(
        &dev,
        vec![0.0f64, 1.5, -2.0, 3.25, 4.0, 5.5],
        vec![true, false, true, false, true, false],
        vec![0.0, -2.0, 4.0],
    );
    check_mask_select_1d(
        &dev,
        vec![
            f16::from_f32(0.0),
            f16::from_f32(1.5),
            f16::from_f32(-2.0),
            f16::from_f32(3.0),
            f16::from_f32(4.0),
            f16::from_f32(5.0),
        ],
        vec![true, false, true, false, true, false],
        vec![f16::from_f32(0.0), f16::from_f32(-2.0), f16::from_f32(4.0)],
    );
    check_mask_select_1d(
        &dev,
        vec![
            bf16::from_f32(0.0),
            bf16::from_f32(1.5),
            bf16::from_f32(-2.0),
            bf16::from_f32(3.0),
            bf16::from_f32(4.0),
            bf16::from_f32(5.0),
        ],
        vec![true, false, true, false, true, false],
        vec![bf16::from_f32(0.0), bf16::from_f32(-2.0), bf16::from_f32(4.0)],
    );
    check_mask_select_1d(
        &dev,
        vec![
            c32::new(0.0, 0.0),
            c32::new(1.0, 2.0),
            c32::new(-1.0, 3.0),
            c32::new(4.0, 5.0),
            c32::new(6.0, 7.0),
            c32::new(8.0, 9.0),
        ],
        vec![true, false, true, false, true, false],
        vec![c32::new(0.0, 0.0), c32::new(-1.0, 3.0), c32::new(6.0, 7.0)],
    );
    check_mask_select_1d(
        &dev,
        vec![
            c64::new(0.0, 0.0),
            c64::new(1.0, 2.0),
            c64::new(-1.0, 3.0),
            c64::new(4.0, 5.0),
            c64::new(6.0, 7.0),
            c64::new(8.0, 9.0),
        ],
        vec![true, false, true, false, true, false],
        vec![c64::new(0.0, 0.0), c64::new(-1.0, 3.0), c64::new(6.0, 7.0)],
    );
}

#[test]
fn mask_fill_and_select_bits() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // f64: NaN payloads, -0.0 and subnormals keep their exact bits through mask_fill.
    {
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let mut a: Tensor<f64, _, IxD> = rt::asarray((vec![0.0f64; 4], &dev));
        let m1 = rt::tensor_from_nested!([true, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m1, nan);
        let m2 = rt::tensor_from_nested!([false, true, false, true], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m2, neg0);
        let m3 = rt::tensor_from_nested!([false, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m3, sub);
        let bits: Vec<u64> = host_logical(&a).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![nan.to_bits(), neg0.to_bits(), sub.to_bits(), neg0.to_bits()]);
    }
    // f32
    {
        let nan = f32::from_bits(0x7fc0_1234);
        let neg0 = f32::from_bits(0x8000_0000);
        let sub = f32::from_bits(1);
        let mut a: Tensor<f32, _, IxD> = rt::asarray((vec![0.0f32; 4], &dev));
        let m1 = rt::tensor_from_nested!([true, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m1, nan);
        let m2 = rt::tensor_from_nested!([false, true, false, true], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m2, neg0);
        let m3 = rt::tensor_from_nested!([false, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m3, sub);
        let bits: Vec<u32> = host_logical(&a).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![nan.to_bits(), neg0.to_bits(), sub.to_bits(), neg0.to_bits()]);
    }
    // f16 / bf16
    {
        let nan = f16::from_bits(0x7e55);
        let neg0 = f16::from_bits(0x8000);
        let sub = f16::from_bits(0x0001);
        let mut a: Tensor<f16, _, IxD> = rt::asarray((vec![f16::from_bits(0); 4], &dev));
        let m1 = rt::tensor_from_nested!([true, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m1, nan);
        let m2 = rt::tensor_from_nested!([false, true, false, true], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m2, neg0);
        let m3 = rt::tensor_from_nested!([false, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m3, sub);
        let bits: Vec<u16> = host_logical(&a).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![0x7e55, 0x8000, 0x0001, 0x8000]);

        let nan = bf16::from_bits(0x7fc5);
        let neg0 = bf16::from_bits(0x8000);
        let sub = bf16::from_bits(0x0001);
        let mut a: Tensor<bf16, _, IxD> = rt::asarray((vec![bf16::from_bits(0); 4], &dev));
        direct_mask_fill_owned(&dev, &mut a, &m1, nan);
        direct_mask_fill_owned(&dev, &mut a, &m2, neg0);
        let m4 = rt::tensor_from_nested!([false, false, false, true], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m4, sub);
        let bits: Vec<u16> = host_logical(&a).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![0x7fc5, 0x8000, 0x7fc5, 0x0001]);
    }
    // complex
    {
        let val = c64::new(f64::from_bits(0x7ff8_0000_0000_4321), -0.0);
        let mut a: Tensor<c64, _, IxD> = rt::asarray((vec![c64::new(0.0, 0.0); 4], &dev));
        let m = rt::tensor_from_nested!([true, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m, val);
        let got = host_logical(&a);
        assert_eq!(got[0].re.to_bits(), val.re.to_bits());
        assert_eq!(got[0].im.to_bits(), val.im.to_bits());
        assert_eq!(got[1].re.to_bits(), 0);
        assert_eq!(got[2].re.to_bits(), val.re.to_bits());
        assert_eq!(got[3].re.to_bits(), 0);

        let val = c32::new(f32::from_bits(0x7fc0_4321), -0.0);
        let mut a: Tensor<c32, _, IxD> = rt::asarray((vec![c32::new(0.0, 0.0); 4], &dev));
        direct_mask_fill_owned(&dev, &mut a, &m, val);
        let got = host_logical(&a);
        assert_eq!(got[0].re.to_bits(), val.re.to_bits());
        assert_eq!(got[0].im.to_bits(), val.im.to_bits());
        assert_eq!(got[1].re.to_bits(), 0);
        assert_eq!(got[3].re.to_bits(), 0);
    }
    // Integers and bool: exact values including MIN/MAX.
    {
        let mut a: Tensor<i64, _, IxD> = rt::asarray((vec![1i64, 2, 3, 4], &dev));
        let m = rt::tensor_from_nested!([false, true, false, true], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m, i64::MIN);
        assert_eq!(host_logical(&a), vec![1, i64::MIN, 3, i64::MIN]);
        let m2 = rt::tensor_from_nested!([true, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut a, &m2, i64::MAX);
        assert_eq!(host_logical(&a), vec![i64::MAX, i64::MIN, i64::MAX, i64::MIN]);

        let mut b: Tensor<bool, _, IxD> = rt::asarray((vec![true, false, true, false], &dev));
        let mb = rt::tensor_from_nested!([false, true, false, true], &dev);
        direct_mask_fill_owned(&dev, &mut b, &mb, true);
        assert_eq!(host_logical(&b), vec![true; 4]);
        let mb2 = rt::tensor_from_nested!([true, false, true, false], &dev);
        direct_mask_fill_owned(&dev, &mut b, &mb2, false);
        assert_eq!(host_logical(&b), vec![false, true, false, true]);
    }

    // mask_select copies exact bits (f64, f16, bf16, complex).
    {
        let nan = f64::from_bits(0x7ff8_0000_0000_abcd);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let src = rt::asarray((vec![nan, 1.0, neg0, sub, 2.0, f64::INFINITY], &dev));
        let m = rt::tensor_from_nested!([true, false, true, true, false, true], &dev);
        let out = rt::mask_select(&src, &m);
        let bits: Vec<u64> = host_logical(&out).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![nan.to_bits(), neg0.to_bits(), sub.to_bits(), f64::INFINITY.to_bits()]);
        let src_bits: Vec<u64> = host_logical(&src).iter().map(|x| x.to_bits()).collect();
        assert_eq!(src_bits[0], nan.to_bits(), "source untouched");

        let f16_src = rt::asarray((
            vec![
                f16::from_bits(0x7e55),
                f16::from_f32(1.0),
                f16::from_bits(0x8000),
                f16::from_bits(0x0001),
                f16::from_f32(2.0),
            ],
            &dev,
        ));
        let m16 = rt::tensor_from_nested!([true, false, true, true, false], &dev);
        let out16 = rt::mask_select(&f16_src, &m16);
        let bits16: Vec<u16> = host_logical(&out16).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits16, vec![0x7e55, 0x8000, 0x0001]);

        let bf_src = rt::asarray((
            vec![bf16::from_bits(0x7fc5), bf16::from_f32(1.0), bf16::from_bits(0x8000), bf16::from_bits(0x0001)],
            &dev,
        ));
        let mbf = rt::tensor_from_nested!([false, true, true, true], &dev);
        let outbf = rt::mask_select(&bf_src, &mbf);
        let bitsbf: Vec<u16> = host_logical(&outbf).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bitsbf, vec![bf16::from_f32(1.0).to_bits(), 0x8000, 0x0001]);

        let c_src = rt::asarray((vec![c64::new(nan, -0.0), c64::new(1.0, 2.0), c64::new(0.0, -0.0)], &dev));
        let mc = rt::tensor_from_nested!([true, false, true], &dev);
        let outc = rt::mask_select(&c_src, &mc);
        let gc = host_logical(&outc);
        assert_eq!(gc[0].re.to_bits(), nan.to_bits());
        assert_eq!(gc[0].im.to_bits(), (-0.0f64).to_bits());
        assert_eq!(gc[1].re.to_bits(), 0);
        assert_eq!(gc[1].im.to_bits(), (-0.0f64).to_bits());
    }
}

#[test]
fn indexing_foreign_stream_ordering() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let d2 = d1.new_stream_f().unwrap();

    // F13: tensor and outputs allocated on d2, executed on d1.
    {
        let a2 = rt::tensor_from_nested!([[0, 1, 0], [2, 0, 3]], &d2);
        let count = d1.nonzero_count(a2.raw(), a2.layout()).unwrap();
        assert_eq!(count, 3, "foreign-stream nonzero_count");
        let mut outs2: Vec<Tensor<usize, DeviceCuda, IxD>> =
            (0..2).map(|_| rt::asarray((vec![999usize; 5], &d2))).collect();
        {
            let mut raws: Vec<&mut CudaBuffer<MaybeUninit<usize>>> = Vec::with_capacity(2);
            for t in outs2.iter_mut() {
                let p = t.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
                raws.push(unsafe { &mut *p });
            }
            d1.nonzero_fill(&mut raws, a2.raw(), a2.layout()).unwrap();
        }
        let c0 = host_logical(&outs2[0]);
        let c1 = host_logical(&outs2[1]);
        assert_eq!(&c0[..3], &[0, 1, 1]);
        assert_eq!(&c1[..3], &[1, 0, 2]);
        assert_eq!(&c0[3..], &[999, 999]);
        assert_eq!(&c1[3..], &[999, 999]);
    }

    // F16 mask_select: inputs and output on d2, executed on d1 (general and 0-d mask).
    {
        let a2 = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &d2);
        let m2 = rt::tensor_from_nested!([true, false, true], &d2);
        let mut c = rt::asarray((vec![-7i32; 6], &d2));
        {
            let p = c.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            d1.mask_select(unsafe { &mut *p }, a2.raw(), a2.layout(), m2.raw(), m2.layout()).unwrap();
        }
        let got = host_logical(&c);
        assert_eq!(&got[..4], &[0, 1, 4, 5]);
        assert_eq!(&got[4..], &[-7, -7]);

        let a0 = rt::tensor_from_nested!([[0, 1, 2, 3], [4, 5, 6, 7]], &d2);
        let mt = rt::full(([], true, &d2));
        let mut c0 = rt::asarray((vec![-8i32; 10], &d2));
        {
            let p = c0.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            d1.mask_select(unsafe { &mut *p }, a0.raw(), a0.layout(), mt.raw(), mt.layout()).unwrap();
        }
        let got = host_logical(&c0);
        assert_eq!(&got[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&got[8..], &[-8, -8]);
    }

    // F16 mask_select: inputs and output on d1, executed on d2.
    {
        let a1 = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &d1);
        let m1 = rt::tensor_from_nested!([true, false, true], &d1);
        let mut c1 = rt::asarray((vec![-9i32; 6], &d1));
        {
            let p = c1.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            d2.mask_select(unsafe { &mut *p }, a1.raw(), a1.layout(), m1.raw(), m1.layout()).unwrap();
        }
        let got = host_logical(&c1);
        assert_eq!(&got[..4], &[0, 1, 4, 5]);
        assert_eq!(&got[4..], &[-9, -9]);
    }

    // F16 mask_fill: both foreign directions.
    {
        let mut a2 = rt::tensor_from_nested!([[0, 1], [2, 3]], &d2);
        let m2 = rt::tensor_from_nested!([true, false], &d2);
        {
            let la = a2.layout().clone();
            let lm = m2.layout().clone();
            d1.mask_fill(a2.raw_mut(), &la, m2.raw(), &lm, 7).unwrap();
        }
        assert_eq!(host_logical(&a2), vec![7, 7, 2, 3]);

        let mut a1 = rt::tensor_from_nested!([[0, 1], [2, 3]], &d1);
        let m1 = rt::tensor_from_nested!([true, false], &d1);
        {
            let la = a1.layout().clone();
            let lm = m1.layout().clone();
            d2.mask_fill(a1.raw_mut(), &la, m1.raw(), &lm, 7).unwrap();
        }
        assert_eq!(host_logical(&a1), vec![7, 7, 2, 3]);
    }

    // Churn: fresh tensors allocated on d2 while d1 consumes them; cached
    // allocations are reused across iterations after ordered completion.
    for iter in 0..8i32 {
        let a = rt::tensor_from_nested!([[iter + 1, 1], [2, 3]], &d2);
        let m = rt::tensor_from_nested!([false, true], &d2);
        let count = d1.nonzero_count(a.raw(), a.layout()).unwrap();
        assert_eq!(count, 4);
        let mut t = rt::tensor_from_nested!([[0, 1], [2, 3]], &d2);
        {
            let la = t.layout().clone();
            let lm = m.layout().clone();
            d1.mask_fill(t.raw_mut(), &la, m.raw(), &lm, iter + 10).unwrap();
        }
        assert_eq!(host_logical(&t), vec![0, 1, iter + 10, iter + 10]);
    }
    d2.synchronize();
    d1.synchronize();
}

#[cfg(feature = "alloc_trace")]
#[allow(dropping_copy_types)]
#[test]
fn indexing_alloc_trace_witnesses() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let a = rt::tensor_from_nested!([[0, 1, 0], [2, 0, 3]], &dev);
    let mut fill_t = rt::tensor_from_nested!([[0, 1], [2, 3]], &dev);
    let fill_m = rt::tensor_from_nested!([true, false], &dev);
    // Warm kernel caches and allocator pools before measuring ownership deltas.
    drop(rt::nonzero(&a));
    drop(rt::mask_select(&a, rt::full(([2], true, &dev))));
    let _ = fill_t.raw();
    let la = fill_t.layout().clone();
    let lm = fill_m.layout().clone();
    dev.mask_fill(fill_t.raw_mut(), &la, fill_m.raw(), &lm, 9i32).unwrap();

    // F13 tensor-level nonzero: one live buffer per dimension, scratch released.
    witness!(2, "nonzero output count equals ndim", rt::nonzero(&a));
    let z: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
    witness!(2, "nonzero all-zero output count still equals ndim", rt::nonzero(&z));
    let a0: Tensor<i32, _, Ix0> = rt::full(([], 1, &dev)).into_dim::<Ix0>();
    witness!(0, "nonzero 0-d rejection allocates nothing", rt::nonzero_f(&a0).unwrap_err());

    // F13 direct count: transient totals/offsets scratch only.
    let _ = dev.nonzero_count(a.raw(), a.layout()).unwrap();
    witness!(0, "nonzero_count releases its scratch", dev.nonzero_count(a.raw(), a.layout()).unwrap());

    // F13 direct fill: caller-owned outputs, transient count/scan/pointer scratch.
    {
        let mut outs: Vec<Tensor<usize, DeviceCuda, IxD>> =
            (0..2).map(|_| rt::asarray((vec![0usize; 5], &dev))).collect();
        // Warm kernel caches.
        {
            let mut raws: Vec<&mut CudaBuffer<MaybeUninit<usize>>> = Vec::with_capacity(2);
            for t in outs.iter_mut() {
                let p = t.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
                raws.push(unsafe { &mut *p });
            }
            dev.nonzero_fill(&mut raws, a.raw(), a.layout()).unwrap();
        }
        let la = a.layout().clone();
        witness!(0, "nonzero_fill releases all scratch", {
            let mut raws: Vec<&mut CudaBuffer<MaybeUninit<usize>>> = Vec::with_capacity(2);
            for t in outs.iter_mut() {
                let p = t.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
                raws.push(unsafe { &mut *p });
            }
            dev.nonzero_fill(&mut raws, a.raw(), &la).unwrap()
        });
    }

    // F16 mask_select: tensor-level allocates exactly one output buffer, even
    // for zero-count empty outputs and the 0-d mask path.
    let a_sel = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev);
    let m_sel = rt::tensor_from_nested!([true, false, true], &dev);
    witness!(1, "mask_select allocates one output buffer", rt::mask_select(&a_sel, &m_sel));
    let m_false = rt::tensor_from_nested!([false, false, false], &dev);
    witness!(1, "mask_select zero-count output is one buffer", rt::mask_select(&a_sel, &m_false));
    let mt = rt::full(([], true, &dev));
    witness!(1, "mask_select 0-d mask output is one buffer", rt::mask_select(&a_sel, &mt));

    // F16 direct mask_select: caller-owned output, transient scratch only.
    {
        let mut c = rt::asarray((vec![-1i32; 6], &dev));
        {
            let p = c.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            dev.mask_select(unsafe { &mut *p }, a_sel.raw(), a_sel.layout(), m_sel.raw(), m_sel.layout()).unwrap();
        }
        let la = a_sel.layout().clone();
        let lm = m_sel.layout().clone();
        witness!(0, "mask_select direct releases scratch", {
            let p = c.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            dev.mask_select(unsafe { &mut *p }, a_sel.raw(), &la, m_sel.raw(), &lm).unwrap()
        });
    }

    // F16 mask_fill: in-place, no device allocation at either level.
    {
        let mut t = rt::tensor_from_nested!([[0, 1], [2, 3]], &dev);
        let m = rt::tensor_from_nested!([true, false], &dev);
        let lt = t.layout().clone();
        let lm = m.layout().clone();
        witness!(0, "mask_fill tensor-level allocates nothing", rt::mask_fill(&mut t, &m, 9i32));
        witness!(0, "mask_fill direct allocates nothing", {
            dev.mask_fill(t.raw_mut(), &lt, m.raw(), &lm, 7i32).unwrap()
        });
    }

    // Error paths are allocation-free as well.
    {
        let mut short = rt::asarray((vec![-1i32; 1], &dev));
        let la = a_sel.layout().clone();
        let lm = m_sel.layout().clone();
        witness!(0, "mask_select capacity error allocates nothing", {
            let p = short.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            dev.mask_select(unsafe { &mut *p }, a_sel.raw(), &la, m_sel.raw(), &lm).unwrap_err()
        });
        witness!(0, "nonzero_fill shape error allocates nothing", {
            let mut o = rt::asarray((vec![0usize; 3], &dev));
            let p = o.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
            dev.nonzero_fill(&mut [unsafe { &mut *p }], a.raw(), a.layout()).unwrap_err()
        });
    }
}
