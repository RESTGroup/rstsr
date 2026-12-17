//! Direct development tests for the indexing family: compaction plans,
//! caller-guaranteed capacity and canary contracts, non-canonical layouts,
//! take/put along-axis direct calls, 0-d paths, dtypes/bits,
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

fn is_invalid_value(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidValue(_))
}

fn is_axis_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::AxisError { .. })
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

/// Reinterpret a typed tensor buffer as the `MaybeUninit` output buffer the
/// fancy-gather trait expects. Only used for caller-owned direct gather tests.
fn raw_mut_uninit<T: CudaDType>(t: &mut Tensor<T, DeviceCuda, IxD>) -> &mut CudaBuffer<MaybeUninit<T>> {
    let ptr = t.raw_mut() as *mut CudaBuffer<T> as *mut CudaBuffer<MaybeUninit<T>>;
    unsafe { &mut *ptr }
}

/// Build a logical tensor whose memory follows an explicit (possibly
/// non-canonical) layout. `logical` is in row-major coordinate order.
fn tensor_with_layout<T: Clone + CudaDType>(
    dev: &DeviceCuda,
    logical: &[T],
    shape: &[usize],
    strides: &[isize],
    offset: usize,
) -> Tensor<T, DeviceCuda, IxD> {
    assert!(!logical.is_empty(), "non-empty tensor required for an explicit layout");
    let layout = Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), offset).unwrap();
    let (_, upper) = layout.bounds_index().unwrap();
    let raw = memory_with_layout(logical, shape, strides, offset, upper, logical[0]);
    rt::asarray((raw, layout, dev))
}

/// Raw memory (a flat row-major buffer) holding `logical` at the addresses an
/// explicit layout names, with `fill` everywhere else.
fn memory_with_layout<T: Clone>(
    logical: &[T],
    shape: &[usize],
    strides: &[isize],
    offset: usize,
    len: usize,
    fill: T,
) -> Vec<T> {
    assert_eq!(logical.len(), shape.iter().product::<usize>());
    let mut raw = vec![fill; len];
    for (coords, value) in visit_coords(shape, RowMajor).into_iter().zip(logical.iter()) {
        let mut off = offset as isize;
        for (d, &coord) in coords.iter().enumerate() {
            off += coord as isize * strides[d];
        }
        raw[off as usize] = value.clone();
    }
    raw
}

/// Direct gather (`array_index`) call with caller-owned raw output storage.
#[allow(clippy::too_many_arguments)]
fn direct_gather<T: CudaDType>(
    dev: &DeviceCuda,
    out_storage: &mut Tensor<T, DeviceCuda, IxD>,
    lc: &Layout<IxD>,
    a: &Tensor<T, DeviceCuda, IxD>,
    la: &Layout<IxD>,
    base_layout: &Layout<IxD>,
    indexers: &[ArrayAuxIndexer<'_, DeviceCuda>],
    consec: usize,
    order: FlagOrder,
) -> Result<()>
where
    DeviceCuda: DeviceArrayIndexAPI<T>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
{
    dev.array_index(raw_mut_uninit(out_storage), lc, a.raw(), la, base_layout, indexers, consec, order)
}

/// Direct scatter (`array_index_assign`) call with explicit layouts.
#[allow(clippy::too_many_arguments)]
fn direct_assign<TC, TA>(
    dev: &DeviceCuda,
    a: &mut Tensor<TC, DeviceCuda, IxD>,
    la: &Layout<IxD>,
    base_layout: &Layout<IxD>,
    indexers: &[ArrayAuxIndexer<'_, DeviceCuda>],
    value: &Tensor<TA, DeviceCuda, IxD>,
    lvalue: &Layout<IxD>,
    consec: usize,
    order: FlagOrder,
) -> Result<()>
where
    TC: CudaDType,
    TA: CudaDType + DTypeCastAPI<TC>,
    DeviceCuda: DeviceArrayIndexAssignAPI<TC, TA>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
{
    dev.array_index_assign(a.raw_mut(), la, base_layout, indexers, value.raw(), lvalue, consec, order)
}

/// Direct scatter (`array_index_assign`) of one scalar value onto
/// `target[index]` through the full trait path, checking the cast result.
fn direct_assign_one<TC, TA>(
    dev: &DeviceCuda,
    target: &mut Tensor<TC, DeviceCuda, IxD>,
    index: usize,
    value: TA,
    expected: TC,
) where
    TC: CudaDType + PartialEq,
    TA: CudaDType + DTypeCastAPI<TC>,
    DeviceCuda: DeviceArrayIndexAssignAPI<TC, TA>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
{
    let idx = rt::asarray((vec![index], dev));
    let val = rt::asarray((vec![value], dev));
    let la = target.layout().clone();
    let base = Layout::<IxD>::new(vec![], vec![], la.offset()).unwrap();
    let idx_layout = idx.layout().clone();
    let val_layout = val.layout().clone();
    let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
    direct_assign(dev, target, &la, &base, &metas, &val, &val_layout, 0, RowMajor).unwrap();
    assert_eq!(host_logical(target)[index], expected);
}

/// Direct `index_put` call with explicit layouts and host indices.
#[allow(clippy::too_many_arguments)]
fn direct_put<TC, TA>(
    dev: &DeviceCuda,
    a: &mut Tensor<TC, DeviceCuda, IxD>,
    la: &Layout<IxD>,
    axis: usize,
    indices: &[usize],
    value: &Tensor<TA, DeviceCuda, IxD>,
    lvalue: &Layout<IxD>,
) -> Result<()>
where
    TC: CudaDType,
    TA: CudaDType + DTypeCastAPI<TC>,
    DeviceCuda:
        DeviceIndexPutAPI<TC, TA> + DeviceRawAPI<TC, Raw = CudaBuffer<TC>> + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>,
{
    dev.index_put(a.raw_mut(), la, axis, indices, value.raw(), lvalue)
}

/// Direct `take_along_axis` call with explicit layouts and resolved indices.
#[allow(clippy::too_many_arguments)]
fn direct_take<T: CudaDType>(
    dev: &DeviceCuda,
    out_storage: &mut Tensor<T, DeviceCuda, IxD>,
    layout_c: &Layout<IxD>,
    a: &Tensor<T, DeviceCuda, IxD>,
    la: &Layout<IxD>,
    idx: &Tensor<usize, DeviceCuda, IxD>,
    lidx: &Layout<IxD>,
    axis: usize,
) -> Result<()>
where
    DeviceCuda: DeviceTakeAlongAxisAPI<T, IxD, IxD>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
{
    dev.take_along_axis(raw_mut_uninit(out_storage), layout_c, a.raw(), la, idx.raw(), lidx, axis)
}

/// Direct `put_along_axis` call with explicit layouts and resolved indices.
#[allow(clippy::too_many_arguments)]
fn direct_put_axis<TC, TA>(
    dev: &DeviceCuda,
    a: &mut Tensor<TC, DeviceCuda, IxD>,
    la: &Layout<IxD>,
    idx: &Tensor<usize, DeviceCuda, IxD>,
    lidx: &Layout<IxD>,
    values: &Tensor<TA, DeviceCuda, IxD>,
    lvalues: &Layout<IxD>,
    axis: usize,
) -> Result<()>
where
    TC: CudaDType,
    TA: CudaDType + DTypeCastAPI<TC>,
    DeviceCuda: DevicePutAlongAxisAPI<TC, IxD, IxD, TA>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>,
{
    dev.put_along_axis(a.raw_mut(), la, idx.raw(), lidx, values.raw(), lvalues, axis)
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

    // The same bad input layout is rejected before any output write; canaries stay put.
    {
        let p0 = pa(&mut outs[0]);
        let p1 = pa(&mut outs[1]);
        let err = dev.nonzero_fill(&mut [unsafe { &mut *p0 }, unsafe { &mut *p1 }], a.raw(), &bad_la).unwrap_err();
        assert!(is_layout_error(&err), "expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&outs[0]), vec![11, 11, 11]);
        assert_eq!(host_logical(&outs[1]), vec![12, 12, 12]);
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

    // Sparse pattern for n = 257: grid = 2, chunk = 129, so it crosses the
    // 129-element chunk boundary and the 256-thread tile boundary.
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

    // count == 0 accepts a short nonempty canary output and writes nothing:
    // capacity is only required to be at least count * B, so a buffer shorter
    // than B is a caller violation only when some block is selected. Both
    // device orders and all zero-count mask shapes are covered; extra-capacity
    // false-mask canaries are checked above and in the canonical tests.
    for order in [RowMajor, ColMajor] {
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        let d = &d;
        let a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], d);
        assert!(a.shape()[1] > 1, "test shape needs a trailing block larger than one");

        // dm == 0, false 0-d mask: B = 6, c.len = 1 in (0, B).
        let mf = rt::full(([], false, d));
        let mut c0 = rt::asarray((vec![-6i32; 1], d));
        {
            let ptr = c0.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            d.mask_select(unsafe { &mut *ptr }, a.raw(), a.layout(), mf.raw(), mf.layout()).unwrap();
        }
        assert_eq!(host_logical(&c0), vec![-6], "false 0-d mask with short c writes nothing ({order:?})");
        let out = rt::mask_select(&a, &mf);
        assert_eq!(out.shape(), &vec![0, 3, 2]);
        assert!(host_logical(&out).is_empty());

        // all-false prefix mask dm > 0: B = 2, c.len = 1 in (0, B).
        let m = rt::tensor_from_nested!([false, false, false], d);
        let mut c = rt::asarray((vec![-5i32; 1], d));
        {
            let ptr = c.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            d.mask_select(unsafe { &mut *ptr }, a.raw(), a.layout(), m.raw(), m.layout()).unwrap();
        }
        assert_eq!(host_logical(&c), vec![-5], "all-false prefix mask with short c writes nothing ({order:?})");
        let out = rt::mask_select(&a, &m);
        assert_eq!(out.shape(), &vec![0, 2]);
        assert!(host_logical(&out).is_empty());

        // zero-size mask axis: B = 2, c.len = 1 in (0, B).
        let m0: Tensor<bool, _> = rt::full(([0], false, d));
        let mut cz = rt::asarray((vec![-4i32; 1], d));
        {
            let ptr = cz.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            d.mask_select(unsafe { &mut *ptr }, a.raw(), a.layout(), m0.raw(), m0.layout()).unwrap();
        }
        assert_eq!(host_logical(&cz), vec![-4], "zero-size mask axis with short c writes nothing ({order:?})");
        let out = rt::mask_select(&a, &m0);
        assert_eq!(out.shape(), &vec![0, 2]);
        assert!(host_logical(&out).is_empty());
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

#[test]
fn mask_fill_rejects_aliasing_bool_mask() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // The same bool allocation as destination and mask: the masked store would
    // read the mask while writing the destination. Raw/Cow callers can build
    // this alias even though the safe tensor API cannot; direct calls must
    // reject it before ordering or launching, leaving the destination intact.
    // The base `device_ptr()` is the storage identity for any view; a TensorArc
    // clone would detach on `raw_mut` and would not exercise the guard.
    {
        let mut t = rt::tensor_from_nested!([[true, false], [false, true]], &dev);
        let before = host_logical(&t);
        let la = t.layout().clone();
        let view = t.i(..);
        let mask_ptr: *const CudaBuffer<bool> = view.raw();
        let lm = view.layout().clone();
        let mask_base = view.raw().device_ptr();
        drop(view);
        assert_eq!(mask_base, t.raw().device_ptr(), "view shares the base allocation");
        let err = unsafe { dev.mask_fill(t.raw_mut(), &la, &*mask_ptr, &lm, false) }.unwrap_err();
        assert!(is_invalid_value(&err), "same-buffer alias: expected InvalidValue, got {err}");
        assert_eq!(host_logical(&t), before, "aliasing rejection writes nothing");
    }

    // Offset view over the same allocation: the base device pointer (not an
    // offset-adjusted one) identifies the storage, so the alias is still caught.
    {
        let mut t = rt::tensor_from_nested!([[true, false], [false, true]], &dev);
        let before = host_logical(&t);
        let la = t.layout().clone();
        let view = t.i(1);
        let mask_ptr: *const CudaBuffer<bool> = view.raw();
        let lm = view.layout().clone();
        assert_eq!(lm.offset(), 2, "row view has a nonzero offset");
        assert_eq!(view.raw().device_ptr(), t.raw().device_ptr(), "offset view shares the base allocation");
        drop(view);
        let err = unsafe { dev.mask_fill(t.raw_mut(), &la, &*mask_ptr, &lm, false) }.unwrap_err();
        assert!(is_invalid_value(&err), "offset-view alias: expected InvalidValue, got {err}");
        assert_eq!(host_logical(&t), before, "offset-view aliasing rejection writes nothing");
    }

    // Broadcast mask over the same allocation (shape [2], stride 0).
    {
        let mut t = rt::tensor_from_nested!([[true, false, true], [false, true, false]], &dev);
        let before = host_logical(&t);
        let la = t.layout().clone();
        let lm = Layout::<IxD>::new(vec![2], vec![0], 0).unwrap();
        let mask_ptr = t.raw() as *const CudaBuffer<bool>;
        let err = unsafe { dev.mask_fill(t.raw_mut(), &la, &*mask_ptr, &lm, false) }.unwrap_err();
        assert!(is_invalid_value(&err), "broadcast alias: expected InvalidValue, got {err}");
        assert_eq!(host_logical(&t), before, "broadcast aliasing rejection writes nothing");
    }

    // 0-d mask over the same allocation.
    {
        let mut t = rt::tensor_from_nested!([true, false, true], &dev);
        let before = host_logical(&t);
        let la = t.layout().clone();
        let lm = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let mask_ptr = t.raw() as *const CudaBuffer<bool>;
        let err = unsafe { dev.mask_fill(t.raw_mut(), &la, &*mask_ptr, &lm, false) }.unwrap_err();
        assert!(is_invalid_value(&err), "0-d mask alias: expected InvalidValue, got {err}");
        assert_eq!(host_logical(&t), before, "0-d mask aliasing rejection writes nothing");
    }

    // Empty no-op alias may remain accepted (the early return precedes the guard).
    {
        let mut t = rt::tensor_from_nested!([true, false, true, false], &dev);
        let before = host_logical(&t);
        let la = t.layout().clone();
        let lm = Layout::<IxD>::new(vec![0], vec![0], 0).unwrap();
        let mask_ptr = t.raw() as *const CudaBuffer<bool>;
        unsafe { dev.mask_fill(t.raw_mut(), &la, &*mask_ptr, &lm, false) }.unwrap();
        assert_eq!(host_logical(&t), before, "empty mask alias is a no-op");
    }

    // Separate empty destination and mask buffers (possibly both null base
    // pointers) also return Ok before the pointer comparison.
    {
        let mut t: Tensor<bool, _, IxD> = rt::full(([0], false, &dev)).into_dim::<IxD>();
        let m: Tensor<bool, _, IxD> = rt::full(([0], false, &dev)).into_dim::<IxD>();
        let la = t.layout().clone();
        let lm = m.layout().clone();
        dev.mask_fill(t.raw_mut(), &la, m.raw(), &lm, false).unwrap();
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
fn fancy_gather_tensor_level_and_dtypes() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Tensor-level: an integer selection plus a 1-D index array on the next axis.
    let a = rt::tensor_from_nested!([[0i32, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], &dev);
    let cols = rt::tensor_from_nested!([3isize, 0, 2], &dev);
    let out = a.array_index((1, &cols)).into_owned();
    assert_eq!(host_logical(&out), vec![7, 4, 6]);

    // Dtype sweep: full selection from a 1-D source.
    let idx = rt::tensor_from_nested!([2isize, 0, 3], &dev);

    let a_f64: Tensor<f64, _, IxD> = rt::asarray((vec![1.5, -2.0, 0.0, 4.25], &dev));
    assert_eq!(host_logical(&a_f64.array_index(&idx).into_owned()), vec![0.0, 1.5, 4.25]);

    let a_i32: Tensor<i32, _, IxD> = rt::asarray((vec![10, 20, 30, 40], &dev));
    assert_eq!(host_logical(&a_i32.array_index(&idx).into_owned()), vec![30, 10, 40]);

    let a_bool: Tensor<bool, _, IxD> = rt::asarray((vec![true, false, true, false], &dev));
    assert_eq!(host_logical(&a_bool.array_index(&idx).into_owned()), vec![true, true, false]);

    let a_f16: Tensor<f16, _, IxD> =
        rt::asarray((vec![f16::from_f32(1.0), f16::from_f32(-2.5), f16::from_f32(0.5), f16::from_f32(4.0)], &dev));
    assert_eq!(host_logical(&a_f16.array_index(&idx).into_owned()), vec![
        f16::from_f32(0.5),
        f16::from_f32(1.0),
        f16::from_f32(4.0)
    ]);

    let a_bf16: Tensor<bf16, _, IxD> =
        rt::asarray((vec![bf16::from_f32(1.0), bf16::from_f32(-2.5), bf16::from_f32(0.5), bf16::from_f32(4.0)], &dev));
    assert_eq!(host_logical(&a_bf16.array_index(&idx).into_owned()), vec![
        bf16::from_f32(0.5),
        bf16::from_f32(1.0),
        bf16::from_f32(4.0)
    ]);

    let a_c64: Tensor<c64, _, IxD> =
        rt::asarray((vec![c64::new(1.0, 2.0), c64::new(-3.0, 4.0), c64::new(0.0, 0.0), c64::new(5.0, -6.0)], &dev));
    assert_eq!(host_logical(&a_c64.array_index(&idx).into_owned()), vec![
        c64::new(0.0, 0.0),
        c64::new(1.0, 2.0),
        c64::new(5.0, -6.0)
    ]);

    // Direct gather: caller-owned output with a sentinel canary.
    {
        let a = rt::tensor_from_nested!([[1i32, 2, 3], [4, 5, 6], [7, 8, 9]], &dev);
        let rows = rt::tensor_from_nested!([2usize, 0], &dev);
        let cols = rt::tensor_from_nested!([1usize, 0], &dev);
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], la.offset()).unwrap();
        let lc = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let row_layout = rows.layout().clone();
        let col_layout = cols.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 1,
            indices: cols.raw(),
            layout: col_layout,
        }];
        let mut out = rt::asarray((vec![-7i32; 3], &dev));
        direct_gather(&dev, &mut out, &lc, &a, &la, &base, &metas, 0, RowMajor).unwrap();
        let got = host_logical(&out);
        assert_eq!(&got[..2], &[8, 1]);
        assert_eq!(got[2], -7, "direct gather canary");
    }
}

#[test]
fn fancy_gather_bits_preserved() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // f64: NaN payload, signed zero, subnormal and infinity survive bit-exact.
    {
        let nan = f64::from_bits(0x7ff8_0000_0000_abcd);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let inf = f64::INFINITY;
        let a = rt::asarray((vec![nan, 1.0, neg0, sub, inf], &dev));
        let idx = rt::asarray((vec![3isize, 0, 4, 2, 1], &dev));
        let out = a.array_index(&idx).into_owned();
        let bits: Vec<u64> = host_logical(&out).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![sub.to_bits(), nan.to_bits(), inf.to_bits(), neg0.to_bits(), 1.0f64.to_bits()]);
    }

    // f16 and bf16: NaN payload, signed zero and subnormal.
    {
        let a = rt::asarray((
            vec![f16::from_bits(0x7e55), f16::from_bits(0x8000), f16::from_bits(0x0001), f16::from_f32(1.0)],
            &dev,
        ));
        let idx = rt::asarray((vec![2isize, 0, 3, 1], &dev));
        let out = a.array_index(&idx).into_owned();
        let bits: Vec<u16> = host_logical(&out).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![0x0001, 0x7e55, f16::from_f32(1.0).to_bits(), 0x8000]);

        let a = rt::asarray((
            vec![bf16::from_bits(0x7fc5), bf16::from_bits(0x8000), bf16::from_bits(0x0001), bf16::from_f32(1.0)],
            &dev,
        ));
        let out = a.array_index(&idx).into_owned();
        let bits: Vec<u16> = host_logical(&out).iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![0x0001, 0x7fc5, bf16::from_f32(1.0).to_bits(), 0x8000]);
    }

    // Complex: component NaN payload and signed zeros survive bit-exact.
    {
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let neg0 = -0.0f64;
        let sub = f64::from_bits(1);
        let a = rt::asarray((
            vec![c64::new(nan, neg0), c64::new(1.0, 2.0), c64::new(0.0, neg0), c64::new(sub, -sub)],
            &dev,
        ));
        let idx = rt::asarray((vec![3isize, 0, 2, 1], &dev));
        let out = a.array_index(&idx).into_owned();
        let got = host_logical(&out);
        assert_eq!(got[0].re.to_bits(), sub.to_bits());
        assert_eq!(got[0].im.to_bits(), (-sub).to_bits());
        assert_eq!(got[1].re.to_bits(), nan.to_bits());
        assert_eq!(got[1].im.to_bits(), neg0.to_bits());
        assert_eq!(got[2].re.to_bits(), 0);
        assert_eq!(got[2].im.to_bits(), neg0.to_bits());
        assert_eq!(got[3].re.to_bits(), 1.0f64.to_bits());
        assert_eq!(got[3].im.to_bits(), 2.0f64.to_bits());
    }
}

#[test]
fn fancy_gather_direct_layouts_and_indexers() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Non-canonical source (`la` offset + negative stride), mixed-rank
    // non-canonical indexers (offset, negative stride, size-1 broadcast) and a
    // non-canonical output layout with sentinel canaries.
    {
        let la = Layout::<IxD>::new(vec![3, 4], vec![6, -1], 5).unwrap();
        let a = tensor_with_layout(&dev, &[0i32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], &[3, 4], &[6, -1], 5);
        let rows = tensor_with_layout(&dev, &[2usize, 0], &[2, 1], &[-2, 7], 6);
        let cols = tensor_with_layout(&dev, &[3usize, 0, 2], &[3], &[-1], 4);
        let row_layout = rows.layout().clone();
        let col_layout = cols.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 1,
            indices: cols.raw(),
            layout: col_layout,
        }];
        let base = Layout::<IxD>::new(vec![], vec![], la.offset()).unwrap();
        let lc = Layout::<IxD>::new(vec![2, 3], vec![1, 5], 3).unwrap();
        let mut out = rt::asarray((vec![-99i32; 15], &dev));
        direct_gather(&dev, &mut out, &lc, &a, &la, &base, &metas, 0, RowMajor).unwrap();
        let expected = memory_with_layout(&[11, 8, 10, 3, 0, 2], &[2, 3], &[1, 5], 3, 15, -99);
        assert_eq!(host_logical(&out), expected);
    }

    // New axis in `base_layout` (size-1, stride 0) in front of a together run.
    {
        let a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
        let rows = rt::tensor_from_nested!([1usize, 0], &dev);
        let cols = rt::tensor_from_nested!([2usize, 0], &dev);
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![1], vec![0], 0).unwrap();
        let lc = Layout::<IxD>::new(vec![1, 2], vec![2, 1], 0).unwrap();
        let row_layout = rows.layout().clone();
        let col_layout = cols.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 1,
            indices: cols.raw(),
            layout: col_layout,
        }];
        let mut out = rt::asarray((vec![-5i32; 4], &dev));
        direct_gather(&dev, &mut out, &lc, &a, &la, &base, &metas, 1, RowMajor).unwrap();
        let got = host_logical(&out);
        assert_eq!(&got[..2], &[5, 0]);
        assert_eq!(&got[2..], &[-5, -5], "newaxis canaries untouched");
    }

    // Integer selection baked into `base_layout`'s offset (row 1 of a 2x3x4),
    // with a displaced array indexer on the last axis; row-major and column-major
    // insertion positions differ.
    {
        let a = rt::arange((24, &dev)).into_shape([2, 3, 4]);
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![3], vec![4], 12).unwrap();
        let idx = rt::tensor_from_nested!([3usize, 0], &dev);
        let idx_layout = idx.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 2, indices: idx.raw(), layout: idx_layout }];

        let lc_row = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
        let mut out_row = rt::asarray((vec![-1i32; 6], &dev));
        direct_gather(&dev, &mut out_row, &lc_row, &a, &la, &base, &metas, 0, RowMajor).unwrap();
        assert_eq!(host_logical(&out_row), vec![15, 19, 23, 12, 16, 20]);

        let lc_col = Layout::<IxD>::new(vec![3, 2], vec![2, 1], 0).unwrap();
        let mut out_col = rt::asarray((vec![-1i32; 6], &dev));
        direct_gather(&dev, &mut out_col, &lc_col, &a, &la, &base, &metas, 1, ColMajor).unwrap();
        assert_eq!(host_logical(&out_col), vec![15, 12, 19, 16, 23, 20]);
    }

    // Rank-0 indexer: a constant selection on axis 0, base axis 1 preserved.
    {
        let a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
        let la = a.layout().clone();
        let idx = tensor_with_layout(&dev, &[1usize], &[], &[], 0);
        let idx_layout = idx.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        let base = Layout::<IxD>::new(vec![3], vec![1], 0).unwrap();
        let lc = Layout::<IxD>::new(vec![3], vec![1], 0).unwrap();
        let mut out = rt::asarray((vec![-2i32; 4], &dev));
        direct_gather(&dev, &mut out, &lc, &a, &la, &base, &metas, 0, RowMajor).unwrap();
        let got = host_logical(&out);
        assert_eq!(&got[..3], &[3, 4, 5]);
        assert_eq!(got[3], -2, "rank-0 indexer canary");
    }
}

#[test]
fn fancy_gather_empty_and_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let big = rt::arange((24, &dev)).into_shape([2, 3, 4]);

    // Empty broadcast: an empty indexer buffer with a non-empty layout is never
    // read (`a[[], [99]]` shape); empty output canaries stay intact.
    {
        let la = big.layout().clone();
        let base = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let empty_a = rt::asarray((Vec::<usize>::new(), &dev));
        let empty_b = rt::asarray((Vec::<usize>::new(), &dev));
        let l0 = Layout::<IxD>::new(vec![0], vec![1], 0).unwrap();
        let l1 = Layout::<IxD>::new(vec![1], vec![1], 0).unwrap();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: empty_a.raw(), layout: l0 }, ArrayAuxIndexer {
            src_axis: 1,
            indices: empty_b.raw(),
            layout: l1,
        }];
        let lc = Layout::<IxD>::new(vec![0, 4], vec![4, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-77i32; 4], &dev));
        direct_gather(&dev, &mut out, &lc, &big, &la, &base, &metas, 0, RowMajor).unwrap();
        assert_eq!(host_logical(&out), vec![-77; 4]);

        // Incompatible empty-broadcast shapes are still structural errors.
        let l2 = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let bad = [
            ArrayAuxIndexer { src_axis: 0, indices: empty_a.raw(), layout: Layout::new(vec![0], vec![1], 0).unwrap() },
            ArrayAuxIndexer { src_axis: 1, indices: empty_b.raw(), layout: l2 },
        ];
        let err = direct_gather(&dev, &mut out, &lc, &big, &la, &base, &bad, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "empty-broadcast shape clash: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&out), vec![-77; 4]);

        // Output shape mismatch is structural even when the broadcast is empty.
        let lc_bad = Layout::<IxD>::new(vec![0, 3], vec![3, 1], 0).unwrap();
        let err = direct_gather(&dev, &mut out, &lc_bad, &big, &la, &base, &metas, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "empty-broadcast shape mismatch: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&out), vec![-77; 4]);

        // Output offset is still checked for an empty selection.
        let lc_off = Layout::<IxD>::new(vec![0, 4], vec![4, 1], 5).unwrap();
        let err = direct_gather(&dev, &mut out, &lc_off, &big, &la, &base, &metas, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "empty output offset: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&out), vec![-77; 4]);
    }

    // No indexers, conflicting non-empty shapes, and indexer capacity errors.
    let a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
    let la = a.layout().clone();
    let base = Layout::<IxD>::new(vec![3], vec![1], 0).unwrap();
    let lc = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
    let mut out = rt::asarray((vec![-4i32; 6], &dev));

    let err = direct_gather(&dev, &mut out, &lc, &a, &la, &base, &[], 0, RowMajor).unwrap_err();
    assert!(is_layout_error(&err), "empty indexer list: expected InvalidLayout, got {err}");
    assert_eq!(host_logical(&out), vec![-4; 6]);

    {
        let rows = rt::tensor_from_nested!([1usize, 0], &dev);
        let cols = rt::tensor_from_nested!([0usize, 1, 2], &dev);
        let rl = rows.layout().clone();
        let cl = cols.layout().clone();
        let bad = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: rl }, ArrayAuxIndexer {
            src_axis: 1,
            indices: cols.raw(),
            layout: cl,
        }];
        let err = direct_gather(&dev, &mut out, &lc, &a, &la, &base, &bad, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "conflicting indexer shapes: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&out), vec![-4; 6]);
    }

    // Indexer layout bounds beyond the buffer (short buffer and offset past end).
    {
        let short_buf = rt::asarray((vec![0usize; 2], &dev));
        let lm_short = Layout::<IxD>::new(vec![3], vec![1], 0).unwrap();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: short_buf.raw(), layout: lm_short }];
        let lc_short = Layout::<IxD>::new(vec![3, 3], vec![3, 1], 0).unwrap();
        let mut out3 = rt::asarray((vec![-4i32; 9], &dev));
        let err = direct_gather(&dev, &mut out3, &lc_short, &a, &la, &base, &metas, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "short indexer buffer: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&out3), vec![-4; 9]);

        let lm_off = Layout::<IxD>::new(vec![2], vec![1], 4).unwrap();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: short_buf.raw(), layout: lm_off }];
        let err = direct_gather(&dev, &mut out, &lc, &a, &la, &base, &metas, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "offset indexer buffer: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&out), vec![-4; 6]);
    }

    // Output layout: short capacity, overlap/broadcast, and shape mismatch.
    {
        let rows = rt::tensor_from_nested!([1usize, 0], &dev);
        let rl = rows.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: rl }];

        // shape [2, 3], strides [3, 1], offset 4 -> upper bound 10, buffer 9.
        let lc_short = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 4).unwrap();
        let mut short_out = rt::asarray((vec![-9i32; 9], &dev));
        let err = direct_gather(&dev, &mut short_out, &lc_short, &a, &la, &base, &metas, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "short output: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&short_out), vec![-9; 9]);

        // Overlapping strides cannot be built through the safe layout
        // constructor; raw/Cow callers can still hand one to the device.
        let lc_overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1, 1], 0) };
        let mut overlap_out = rt::asarray((vec![-8i32; 8], &dev));
        let err = direct_gather(&dev, &mut overlap_out, &lc_overlap, &a, &la, &base, &metas, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "overlapping output: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&overlap_out), vec![-8; 8]);

        let lc_shape = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut shape_out = rt::asarray((vec![-6i32; 4], &dev));
        let err = direct_gather(&dev, &mut shape_out, &lc_shape, &a, &la, &base, &metas, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "output shape mismatch: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&shape_out), vec![-6; 4]);
    }

    // Empty base subspace: structural checks pass, indexers are validated, and
    // the op returns without launching or writing.
    {
        let empty_a: Tensor<i32, _, IxD> = rt::zeros(([0, 3, 4], &dev));
        let la = empty_a.layout().clone();
        let base = Layout::<IxD>::new(vec![0], vec![12], 0).unwrap();
        let rows = rt::tensor_from_nested!([0usize, 1], &dev);
        let cols = rt::tensor_from_nested!([1usize, 0], &dev);
        let rl = rows.layout().clone();
        let cl = cols.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 1, indices: rows.raw(), layout: rl }, ArrayAuxIndexer {
            src_axis: 2,
            indices: cols.raw(),
            layout: cl,
        }];
        let lc = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-3i32; 4], &dev));
        direct_gather(&dev, &mut out, &lc, &empty_a, &la, &base, &metas, 1, RowMajor).unwrap();
        assert_eq!(host_logical(&out), vec![-3; 4]);
    }
}

#[test]
fn fancy_scatter_direct_duplicates_per_base_and_orders() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Two base positions (rows) each have a duplicate collision among their
    // 2-D broadcast positions; the bulk traversal order picks the winner per
    // base independently (no winner-ID or atomics).
    for (order, expected) in [(RowMajor, vec![1, 3, 4, 0, 5, 7, 8, 0]), (ColMajor, vec![1, 2, 4, 0, 5, 6, 8, 0])] {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 4], &dev));
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![2], vec![4], 0).unwrap();
        let idx = rt::tensor_from_nested!([[0usize, 1], [1, 2]], &dev);
        let vals = rt::tensor_from_nested!([[[1i32, 2], [3, 4]], [[5, 6], [7, 8]]], &dev);
        let idx_layout = idx.layout().clone();
        let val_layout = vals.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 1, indices: idx.raw(), layout: idx_layout }];
        direct_assign(&dev, &mut a, &la, &base, &metas, &vals, &val_layout, 1, order).unwrap();
        assert_eq!(host_logical(&a), expected, "order={order:?}");
    }

    // A single base position: all duplicate writes land on one target element;
    // the last bulk position in the traversal wins.
    for order in [RowMajor, ColMajor] {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([4], &dev));
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let idx = rt::tensor_from_nested!([1usize, 1, 1], &dev);
        let vals = rt::tensor_from_nested!([10i32, 20, 30], &dev);
        let idx_layout = idx.layout().clone();
        let val_layout = vals.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        direct_assign(&dev, &mut a, &la, &base, &metas, &vals, &val_layout, 0, order).unwrap();
        assert_eq!(host_logical(&a), vec![0, 30, 0, 0], "order={order:?}");
    }
}

#[test]
fn fancy_scatter_direct_layouts_newaxis_displaced_consec() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Non-canonical target (`la` permuted + offset), non-canonical base layout
    // and non-canonical lvalue (negative stride + offset).
    {
        let initial: Vec<i32> = (0..12).collect();
        let mut a = tensor_with_layout(&dev, &initial, &[3, 4], &[1, 5], 3);
        let la = a.layout().clone();
        // Target axis 1 is the base axis: stride 5, offset 3 (no integer select).
        let base = Layout::<IxD>::new(vec![4], vec![5], 3).unwrap();
        // Indexer on axis 0 selects row 2 (la stride 1).
        let idx = rt::tensor_from_nested!([2usize], &dev);
        let idx_layout = idx.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        // lvalue logical [10, 20, 30, 40] lives at raw positions 5, 4, 3, 2.
        let value = tensor_with_layout(&dev, &[10i32, 20, 30, 40], &[1, 4], &[7, -1], 5);
        let lvalue = value.layout().clone();
        direct_assign(&dev, &mut a, &la, &base, &metas, &value, &lvalue, 0, RowMajor).unwrap();
        assert_eq!(
            host_logical(&a),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 10, 20, 30, 40],
            "only row 2 is written through the non-canonical layouts"
        );
    }

    // New axis carried by base_layout (size-1, stride 0) ahead of the bulk run.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![1], vec![0], 0).unwrap();
        let rows = rt::tensor_from_nested!([0usize, 1], &dev);
        let cols = rt::tensor_from_nested!([1usize, 2], &dev);
        let vals = rt::tensor_from_nested!([[10i32, 20]], &dev);
        let row_layout = rows.layout().clone();
        let col_layout = cols.layout().clone();
        let val_layout = vals.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 1,
            indices: cols.raw(),
            layout: col_layout,
        }];
        direct_assign(&dev, &mut a, &la, &base, &metas, &vals, &val_layout, 1, RowMajor).unwrap();
        assert_eq!(host_logical(&a), vec![0, 10, 0, 0, 0, 20]);
    }

    // Broadcast lvalue (zero strides) over a one-element value tensor.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let rows = rt::tensor_from_nested!([0usize, 1], &dev);
        let cols = rt::tensor_from_nested!([1usize, 2], &dev);
        let val = rt::asarray((vec![7i32], &dev));
        let lvalue = Layout::<IxD>::new(vec![2], vec![0], 0).unwrap();
        let row_layout = rows.layout().clone();
        let col_layout = cols.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 1,
            indices: cols.raw(),
            layout: col_layout,
        }];
        direct_assign(&dev, &mut a, &la, &base, &metas, &val, &lvalue, 0, RowMajor).unwrap();
        assert_eq!(host_logical(&a), vec![0, 7, 0, 0, 0, 7]);
    }

    // Displaced non-consecutive array indexers around the base axis; the bulk
    // insertion position is before (RowMajor, consec 0) or after (ColMajor,
    // consec 1) the base axis.
    let mut expected = vec![0i32; 27];
    expected[1] = 1;
    expected[4] = 2;
    expected[7] = 3;
    expected[18] = 4;
    expected[21] = 5;
    expected[24] = 6;
    for (order, consec, vals, val_shape) in [
        (RowMajor, 0, rt::tensor_from_nested!([[1i32, 2, 3], [4, 5, 6]], &dev), vec![2, 3]),
        (ColMajor, 1, rt::tensor_from_nested!([[1i32, 4], [2, 5], [3, 6]], &dev), vec![3, 2]),
    ] {
        assert_eq!(vals.shape(), &val_shape);
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([3, 3, 3], &dev));
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![3], vec![3], 0).unwrap();
        let rows = rt::tensor_from_nested!([0usize, 2], &dev);
        let cols = rt::tensor_from_nested!([1usize, 0], &dev);
        let row_layout = rows.layout().clone();
        let col_layout = cols.layout().clone();
        let val_layout = vals.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 2,
            indices: cols.raw(),
            layout: col_layout,
        }];
        direct_assign(&dev, &mut a, &la, &base, &metas, &vals, &val_layout, consec, order).unwrap();
        assert_eq!(host_logical(&a), expected, "order={order:?}");
    }

    // Consecutive array indexers after the base axis (consec 1).
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3, 4], &dev));
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![2], vec![12], 0).unwrap();
        let rows = rt::tensor_from_nested!([0usize, 2], &dev);
        let cols = rt::tensor_from_nested!([1usize, 3], &dev);
        let vals = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &dev);
        let row_layout = rows.layout().clone();
        let col_layout = cols.layout().clone();
        let val_layout = vals.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 1, indices: rows.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 2,
            indices: cols.raw(),
            layout: col_layout,
        }];
        direct_assign(&dev, &mut a, &la, &base, &metas, &vals, &val_layout, 1, RowMajor).unwrap();
        let mut expected = vec![0i32; 24];
        expected[1] = 10;
        expected[11] = 20;
        expected[13] = 30;
        expected[23] = 40;
        assert_eq!(host_logical(&a), expected);
    }
}

#[test]
fn fancy_scatter_direct_casts_and_bits() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // In-range casts across dtype families; only target[index] changes.
    {
        let mut t: Tensor<f64, _, IxD> = rt::asarray((vec![9.0f64; 4], &dev));
        direct_assign_one(&dev, &mut t, 1, 7i32, 7.0f64);
        assert_eq!(host_logical(&t), vec![9.0, 7.0, 9.0, 9.0]);
    }
    {
        let mut t: Tensor<f32, _, IxD> = rt::asarray((vec![9.0f32; 4], &dev));
        direct_assign_one(&dev, &mut t, 2, 1.5f64, 1.5f32);
        assert_eq!(host_logical(&t), vec![9.0, 9.0, 1.5, 9.0]);
    }
    {
        let mut t: Tensor<i64, _, IxD> = rt::asarray((vec![9i64; 4], &dev));
        direct_assign_one(&dev, &mut t, 0, -5i32, -5i64);
        assert_eq!(host_logical(&t), vec![-5, 9, 9, 9]);
    }
    {
        let mut t: Tensor<i32, _, IxD> = rt::asarray((vec![9i32; 4], &dev));
        direct_assign_one(&dev, &mut t, 3, 3.0f64, 3i32);
        assert_eq!(host_logical(&t), vec![9, 9, 9, 3]);
    }
    {
        let mut t: Tensor<i32, _, IxD> = rt::asarray((vec![9i32; 4], &dev));
        direct_assign_one(&dev, &mut t, 1, true, 1i32);
        assert_eq!(host_logical(&t), vec![9, 1, 9, 9]);
        direct_assign_one(&dev, &mut t, 2, false, 0i32);
        assert_eq!(host_logical(&t), vec![9, 1, 0, 9]);
    }
    {
        let mut t: Tensor<bool, _, IxD> = rt::asarray((vec![true; 4], &dev));
        direct_assign_one(&dev, &mut t, 1, 2i32, true);
        assert_eq!(host_logical(&t), vec![true, true, true, true]);
        direct_assign_one(&dev, &mut t, 2, 0i32, false);
        assert_eq!(host_logical(&t), vec![true, true, false, true]);
    }
    {
        let mut t: Tensor<c64, _, IxD> = rt::asarray((vec![c64::new(9.0, 9.0); 4], &dev));
        direct_assign_one(&dev, &mut t, 1, c32::new(1.5, -2.25), c64::new(1.5, -2.25));
        assert_eq!(host_logical(&t), vec![
            c64::new(9.0, 9.0),
            c64::new(1.5, -2.25),
            c64::new(9.0, 9.0),
            c64::new(9.0, 9.0)
        ]);
    }
    {
        let mut t: Tensor<c32, _, IxD> = rt::asarray((vec![c32::new(9.0, 9.0); 4], &dev));
        direct_assign_one(&dev, &mut t, 2, c64::new(3.0, -4.5), c32::new(3.0, -4.5));
        assert_eq!(host_logical(&t), vec![
            c32::new(9.0, 9.0),
            c32::new(9.0, 9.0),
            c32::new(3.0, -4.5),
            c32::new(9.0, 9.0)
        ]);
    }
    {
        let mut t: Tensor<bool, _, IxD> = rt::asarray((vec![true, false, true, false], &dev));
        direct_assign_one(&dev, &mut t, 1, c64::new(0.0, 0.0), false);
        assert_eq!(host_logical(&t), vec![true, false, true, false]);
        direct_assign_one(&dev, &mut t, 3, c64::new(0.0, 1.0), true);
        assert_eq!(host_logical(&t), vec![true, false, true, true]);
        direct_assign_one(&dev, &mut t, 0, c64::new(2.0, 0.0), true);
        assert_eq!(host_logical(&t), vec![true, false, true, true]);
    }

    // Same-dtype assignments preserve exact bits (NaN payload, signed zero,
    // subnormal), and only the selected element is touched.
    {
        let sentinel = f64::from_bits(0x4000_0000_0000_0000);
        let nan = f64::from_bits(0x7ff8_0000_0000_abcd);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        for (index, raw, expect_bits) in
            [(1usize, nan, nan.to_bits()), (2, neg0, neg0.to_bits()), (3, sub, sub.to_bits())]
        {
            let mut t = rt::asarray((vec![sentinel; 4], &dev));
            let idx = rt::asarray((vec![index], &dev));
            let val = rt::asarray((vec![raw], &dev));
            let la = t.layout().clone();
            let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
            let idx_layout = idx.layout().clone();
            let val_layout = val.layout().clone();
            let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
            direct_assign(&dev, &mut t, &la, &base, &metas, &val, &val_layout, 0, RowMajor).unwrap();
            let got = host_logical(&t);
            assert_eq!(got[index].to_bits(), expect_bits);
            for (i, g) in got.iter().enumerate() {
                if i != index {
                    assert_eq!(g.to_bits(), sentinel.to_bits(), "f64 non-target element {i}");
                }
            }
        }
    }
    {
        let sentinel = f16::from_bits(0x7e55);
        let mut t: Tensor<f16, _, IxD> = rt::asarray((vec![sentinel; 4], &dev));
        let idx = rt::asarray((vec![1usize], &dev));
        let raw = f16::from_bits(0x0001);
        let val = rt::asarray((vec![raw], &dev));
        let la = t.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let idx_layout = idx.layout().clone();
        let val_layout = val.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        direct_assign(&dev, &mut t, &la, &base, &metas, &val, &val_layout, 0, RowMajor).unwrap();
        let got = host_logical(&t);
        assert_eq!(got[1].to_bits(), raw.to_bits());
        assert_eq!(got[0].to_bits(), sentinel.to_bits());
        assert_eq!(got[2].to_bits(), sentinel.to_bits());
        assert_eq!(got[3].to_bits(), sentinel.to_bits());
    }
    {
        let mut t: Tensor<bf16, _, IxD> = rt::asarray((vec![bf16::from_bits(0x7fc5); 4], &dev));
        let idx = rt::asarray((vec![1usize], &dev));
        let raw = bf16::from_bits(0x8000);
        let val = rt::asarray((vec![raw], &dev));
        let la = t.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let idx_layout = idx.layout().clone();
        let val_layout = val.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        direct_assign(&dev, &mut t, &la, &base, &metas, &val, &val_layout, 0, RowMajor).unwrap();
        let got = host_logical(&t);
        assert_eq!(got[1].to_bits(), raw.to_bits());
        assert_eq!(got[0].to_bits(), 0x7fc5);
        assert_eq!(got[2].to_bits(), 0x7fc5);
        assert_eq!(got[3].to_bits(), 0x7fc5);
    }
    {
        let sentinel = c64::new(f64::from_bits(0x4000_0000_0000_0000), 2.0);
        let mut t = rt::asarray((vec![sentinel; 4], &dev));
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let raw = c64::new(nan, neg0);
        let idx = rt::asarray((vec![2usize], &dev));
        let val = rt::asarray((vec![raw], &dev));
        let la = t.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let idx_layout = idx.layout().clone();
        let val_layout = val.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        direct_assign(&dev, &mut t, &la, &base, &metas, &val, &val_layout, 0, RowMajor).unwrap();
        let got = host_logical(&t);
        assert_eq!(got[2].re.to_bits(), nan.to_bits());
        assert_eq!(got[2].im.to_bits(), neg0.to_bits());
        assert_eq!(got[0].re.to_bits(), sentinel.re.to_bits());
        assert_eq!(got[0].im.to_bits(), sentinel.im.to_bits());
        assert_eq!(got[1].re.to_bits(), sentinel.re.to_bits());
        assert_eq!(got[3].re.to_bits(), sentinel.re.to_bits());

        // Also check a subnormal component.
        let raws = rt::asarray((vec![c64::new(sub, -sub)], &dev));
        let raw_layout = raws.layout().clone();
        let idx2 = rt::asarray((vec![1usize], &dev));
        let idx2_layout = idx2.layout().clone();
        let metas2 = [ArrayAuxIndexer { src_axis: 0, indices: idx2.raw(), layout: idx2_layout }];
        direct_assign(&dev, &mut t, &la, &base, &metas2, &raws, &raw_layout, 0, RowMajor).unwrap();
        let got = host_logical(&t);
        assert_eq!(got[1].re.to_bits(), sub.to_bits());
        assert_eq!(got[1].im.to_bits(), (-sub).to_bits());
    }
}

#[test]
fn fancy_scatter_direct_empty_and_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Empty broadcast: n == 0 skips indexer bounds, but structural shape checks
    // and the lvalue offset still apply; the destination stays untouched.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3, 4], &dev));
        let before = host_logical(&a);
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let empty_a = rt::asarray((Vec::<usize>::new(), &dev));
        let empty_b = rt::asarray((Vec::<usize>::new(), &dev));
        let l0 = Layout::<IxD>::new(vec![0], vec![1], 0).unwrap();
        let l1 = Layout::<IxD>::new(vec![1], vec![1], 0).unwrap();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: empty_a.raw(), layout: l0 }, ArrayAuxIndexer {
            src_axis: 1,
            indices: empty_b.raw(),
            layout: l1,
        }];
        let empty_val = rt::asarray((Vec::<i32>::new(), &dev));
        let lv = Layout::<IxD>::new(vec![0, 4], vec![4, 1], 0).unwrap();
        direct_assign(&dev, &mut a, &la, &base, &metas, &empty_val, &lv, 0, RowMajor).unwrap();
        assert_eq!(host_logical(&a), before);

        // Structural mismatch is still an error even when the broadcast is empty.
        let l2 = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let bad = [
            ArrayAuxIndexer { src_axis: 0, indices: empty_a.raw(), layout: Layout::new(vec![0], vec![1], 0).unwrap() },
            ArrayAuxIndexer { src_axis: 1, indices: empty_b.raw(), layout: l2 },
        ];
        let err = direct_assign(&dev, &mut a, &la, &base, &bad, &empty_val, &lv, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "empty-broadcast shape clash: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);

        // Lvalue offset beyond its buffer is rejected for an empty output too.
        let lv_off = Layout::<IxD>::new(vec![0, 4], vec![4, 1], 1).unwrap();
        let err = direct_assign(&dev, &mut a, &la, &base, &metas, &empty_val, &lv_off, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "empty output lvalue offset: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);
    }

    // Broadcasted and overlapping destinations are rejected without writing.
    {
        let mut storage: Tensor<i32, _, IxD> = rt::zeros(([4], &dev));
        let before = host_logical(&storage);
        let idx = rt::tensor_from_nested!([0usize], &dev);
        let vals: Tensor<i32, _, IxD> = rt::zeros(([1, 2], &dev));
        let idx_layout = idx.layout().clone();
        let val_layout = vals.layout().clone();
        let base = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];

        let la_b = Layout::<IxD>::new(vec![2, 2], vec![0, 1], 0).unwrap();
        assert!(la_b.is_broadcasted());
        let err = direct_assign(&dev, &mut storage, &la_b, &base, &metas, &vals, &val_layout, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "broadcast destination: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&storage), before);

        let la_o = unsafe { Layout::<IxD>::new_unchecked(vec![2, 2], vec![1, 1], 0) };
        let err = direct_assign(&dev, &mut storage, &la_o, &base, &metas, &vals, &val_layout, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "overlapping destination: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&storage), before);
    }

    // Broadcasted base_layout (stride 0 on a size-2 base axis) is rejected.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 2], &dev));
        let before = host_logical(&a);
        let la = a.layout().clone();
        let base_b = Layout::<IxD>::new(vec![2], vec![0], 0).unwrap();
        let idx = rt::tensor_from_nested!([0usize], &dev);
        let vals: Tensor<i32, _, IxD> = rt::zeros(([1, 2], &dev));
        let idx_layout = idx.layout().clone();
        let val_layout = vals.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        let err = direct_assign(&dev, &mut a, &la, &base_b, &metas, &vals, &val_layout, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "broadcast base layout: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);
    }

    // Lvalue shape mismatch, value bounds, and short destination capacity.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([4], &dev));
        let before = host_logical(&a);
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let idx = rt::asarray((vec![0usize], &dev));
        let idx_layout = idx.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        let vals_mismatch: Tensor<i32, _, IxD> = rt::zeros(([2], &dev));
        let lv_mismatch = vals_mismatch.layout().clone();
        let err =
            direct_assign(&dev, &mut a, &la, &base, &metas, &vals_mismatch, &lv_mismatch, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "lvalue shape mismatch: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);

        let idx2 = rt::asarray((vec![0usize, 1], &dev));
        let idx2_layout = idx2.layout().clone();
        let metas2 = [ArrayAuxIndexer { src_axis: 0, indices: idx2.raw(), layout: idx2_layout }];
        let empty_val = rt::asarray((Vec::<i32>::new(), &dev));
        let lv2 = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let err = direct_assign(&dev, &mut a, &la, &base, &metas2, &empty_val, &lv2, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "value bounds: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);
    }
    {
        let mut storage: Tensor<i32, _, IxD> = rt::zeros(([3], &dev));
        let before = host_logical(&storage);
        // shape [2, 2], strides [2, 1] -> upper bound 4 beyond the 3-element buffer.
        let la_short = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let base = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let idx = rt::tensor_from_nested!([0usize], &dev);
        let vals: Tensor<i32, _, IxD> = rt::zeros(([1, 2], &dev));
        let idx_layout = idx.layout().clone();
        let val_layout = vals.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        let err =
            direct_assign(&dev, &mut storage, &la_short, &base, &metas, &vals, &val_layout, 0, RowMajor).unwrap_err();
        assert!(is_layout_error(&err), "short destination: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&storage), before);
    }

    // Empty base subspace: valid indexers are bounded, then the op returns
    // without launching (no writes possible).
    {
        let mut empty_a: Tensor<i32, _, IxD> = rt::zeros(([0, 3], &dev));
        let la = empty_a.layout().clone();
        let base = Layout::<IxD>::new(vec![0], vec![3], 0).unwrap();
        let idx = rt::tensor_from_nested!([0usize, 1], &dev);
        let idx_layout = idx.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 1, indices: idx.raw(), layout: idx_layout }];
        let vals = rt::asarray((Vec::<i32>::new(), &dev));
        let lv = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 0).unwrap();
        direct_assign(&dev, &mut empty_a, &la, &base, &metas, &vals, &lv, 1, RowMajor).unwrap();
        assert_eq!(host_logical(&empty_a), Vec::<i32>::new());
    }
}

#[test]
fn index_put_direct_duplicates_axes_and_layouts() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Axis 0: repeated/out-of-order indices, last occurrence wins; unselected rows survive.
    {
        let mut a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev);
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([[10, 11], [20, 21], [30, 31], [40, 41], [50, 51]], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[2, 0, 2, 1, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![20, 21, 40, 41, 50, 51]);
    }

    // All-unique path uses the same paired kernel.
    {
        let mut a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev);
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([[10, 11], [20, 21]], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[0, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![10, 11, 2, 3, 20, 21]);
    }

    // Axis 1: duplicates are resolved per row on the indirect axis.
    {
        let mut a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &dev);
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([[10, 11, 12], [20, 21, 22]], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 1, &[2, 0, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![11, 1, 12, 21, 4, 22]);
    }

    // Middle axis of a 3-D destination.
    {
        let mut a: Tensor<i32, _, IxD> = rt::arange((12, &dev)).into_shape([2, 3, 2]);
        let la = a.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::arange((100i32, 112i32, 1i32, &dev)).into_shape([2, 3, 2]);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 1, &[2, 0, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![102, 103, 2, 3, 104, 105, 108, 109, 8, 9, 110, 111]);
    }

    // Last axis of a 3-D destination.
    {
        let mut a: Tensor<i32, _, IxD> = rt::arange((12, &dev)).into_shape([2, 2, 3]);
        let la = a.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::arange((100i32, 112i32, 1i32, &dev)).into_shape([2, 2, 3]);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 2, &[2, 0, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![101, 1, 102, 104, 4, 105, 107, 7, 108, 110, 10, 111]);
    }

    // Non-canonical destination layout and offset/negative-stride value layout.
    {
        let mut a = tensor_with_layout(&dev, &[0, 1, 2, 3, 4, 5], &[3, 2], &[4, 1], 5);
        let la = a.layout().clone();
        let v = tensor_with_layout(&dev, &[10, 11, 20, 21, 30, 31, 40, 41], &[4, 2], &[2, -1], 4);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[2, 0, 1, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![20, 21, 30, 31, 40, 41]);
    }

    // Negative-stride destination with an offset.
    {
        let mut a = tensor_with_layout(&dev, &[0, 1, 2, 3, 4, 5], &[3, 2], &[4, -1], 8);
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([[10, 11], [20, 21], [30, 31], [40, 41]], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[2, 0, 1, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![20, 21, 30, 31, 40, 41]);
    }

    // Broadcast lvalue (zero strides) over a one-element value, both device default orders.
    for order in [RowMajor, ColMajor] {
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        let d = &d;
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], d));
        let la = a.layout().clone();
        let v = rt::asarray((vec![7i32], d));
        let lv = Layout::<IxD>::new(vec![2, 3], vec![0, 0], 0).unwrap();
        direct_put(d, &mut a, &la, 0, &[1, 0], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![7, 7, 7, 7, 7, 7], "broadcast lvalue ({order:?})");
    }
}

#[test]
fn index_put_direct_casts_and_bits() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // In-range casts across dtype families; last-occurrence winner is cast.
    {
        let mut a: Tensor<f64, _, IxD> = rt::asarray((vec![9.0f64; 4], &dev));
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([1i32, 2, 3], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[2, 0, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![2.0, 9.0, 3.0, 9.0]);
    }
    {
        let mut a: Tensor<f32, _, IxD> = rt::asarray((vec![9.0f32; 4], &dev));
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([1.5f64, 2.5, 3.5], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[1, 3, 1], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![9.0, 3.5, 9.0, 2.5]);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::asarray((vec![9i32; 4], &dev));
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([3.7f64, -2.9, 5.1], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[1, 1, 3], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![9, -2, 9, 5]);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::asarray((vec![9i32; 4], &dev));
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([true, false, true], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[0, 2, 0], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![1, 9, 0, 9]);
    }
    {
        let mut a: Tensor<bool, _, IxD> = rt::asarray((vec![true; 4], &dev));
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([0i32, 2, 5, 0], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[0, 1, 2, 0], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![false, true, true, true]);
    }
    {
        let mut a: Tensor<c64, _, IxD> = rt::asarray((vec![c64::new(9.0, 9.0); 4], &dev));
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([c32::new(1.0, 2.0), c32::new(3.0, 4.0), c32::new(5.0, 6.0)], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[1, 0, 1], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![
            c64::new(3.0, 4.0),
            c64::new(5.0, 6.0),
            c64::new(9.0, 9.0),
            c64::new(9.0, 9.0)
        ]);
    }
    {
        let mut a: Tensor<c32, _, IxD> = rt::asarray((vec![c32::new(9.0, 9.0); 4], &dev));
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([c64::new(1.0, 2.0), c64::new(3.0, 4.0)], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[2, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![
            c32::new(9.0, 9.0),
            c32::new(9.0, 9.0),
            c32::new(3.0, 4.0),
            c32::new(9.0, 9.0)
        ]);
    }
    {
        let mut a: Tensor<bool, _, IxD> = rt::asarray((vec![true; 4], &dev));
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([c64::new(2.0, 0.0), c64::new(0.0, 1.0), c64::new(0.0, 0.0)], &dev);
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[0, 1, 0], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), vec![false, true, true, true]);
    }

    // Same-dtype assignments preserve exact bits (NaN payload, signed zero,
    // subnormal) and only the selected elements change.
    {
        let sentinel = f64::from_bits(0x4000_0000_0000_0000);
        let nan0 = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan1 = f64::from_bits(0x7ff8_0000_0000_abcd);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let mut a = rt::asarray((vec![sentinel; 4], &dev));
        let la = a.layout().clone();
        let v = rt::asarray((vec![nan0, neg0, sub, nan1], &dev));
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[3, 0, 3, 1], &v, &lv).unwrap();
        let got = host_logical(&a);
        assert_eq!(got[0].to_bits(), neg0.to_bits());
        assert_eq!(got[1].to_bits(), nan1.to_bits());
        assert_eq!(got[2].to_bits(), sentinel.to_bits());
        assert_eq!(got[3].to_bits(), sub.to_bits());
    }
    {
        let sentinel = f16::from_bits(0x7e55);
        let raw0 = f16::from_bits(0x0001);
        let raw1 = f16::from_bits(0x8000);
        let mut a: Tensor<f16, _, IxD> = rt::asarray((vec![sentinel; 3], &dev));
        let la = a.layout().clone();
        let v: Tensor<f16, _, IxD> = rt::asarray((vec![raw0, raw1], &dev));
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[1, 1], &v, &lv).unwrap();
        let got = host_logical(&a);
        assert_eq!(got[1].to_bits(), raw1.to_bits());
        assert_eq!(got[0].to_bits(), sentinel.to_bits());
        assert_eq!(got[2].to_bits(), sentinel.to_bits());
    }
    {
        let sentinel = bf16::from_bits(0x7fc5);
        let raw = bf16::from_bits(0x8000);
        let mut a: Tensor<bf16, _, IxD> = rt::asarray((vec![sentinel; 3], &dev));
        let la = a.layout().clone();
        let v: Tensor<bf16, _, IxD> = rt::asarray((vec![raw], &dev));
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[2], &v, &lv).unwrap();
        let got = host_logical(&a);
        assert_eq!(got[2].to_bits(), raw.to_bits());
        assert_eq!(got[0].to_bits(), sentinel.to_bits());
        assert_eq!(got[1].to_bits(), sentinel.to_bits());
    }
    {
        let sentinel = c64::new(f64::from_bits(0x4000_0000_0000_0000), 2.0);
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let mut a = rt::asarray((vec![sentinel; 3], &dev));
        let la = a.layout().clone();
        let v = rt::asarray((vec![c64::new(nan, neg0), c64::new(sub, -sub)], &dev));
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[2, 2], &v, &lv).unwrap();
        let got = host_logical(&a);
        assert_eq!(got[2].re.to_bits(), sub.to_bits());
        assert_eq!(got[2].im.to_bits(), (-sub).to_bits());
        assert_eq!(got[0].re.to_bits(), sentinel.re.to_bits());
        assert_eq!(got[1].im.to_bits(), sentinel.im.to_bits());
    }
}

#[test]
fn index_put_direct_empty_and_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Empty index list: valid no-op, including an empty value buffer.
    {
        let mut a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev);
        let before = host_logical(&a);
        let la = a.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::zeros(([0, 2], &dev));
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), before);
    }

    // Zero rest extent (nonempty indices): valid no-op on either side.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([3, 0], &dev));
        let la = a.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 0, &[0, 2], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), Vec::<i32>::new());
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([0, 2], &dev));
        let la = a.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::zeros(([0, 2], &dev));
        let lv = v.layout().clone();
        direct_put(&dev, &mut a, &la, 1, &[0, 1], &v, &lv).unwrap();
        assert_eq!(host_logical(&a), Vec::<i32>::new());
    }

    // Lvalue offset beyond its buffer is rejected even when the selection is empty.
    {
        let mut a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev);
        let before = host_logical(&a);
        let la = a.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::zeros(([0, 2], &dev));
        let lv = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 1).unwrap();
        let err = direct_put(&dev, &mut a, &la, 0, &[], &v, &lv).unwrap_err();
        assert!(is_layout_error(&err), "empty lvalue offset: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);
    }

    // Axis, shape and range checks run in that order and never modify the destination.
    {
        let mut a = rt::tensor_from_nested!([[0, 1, 2, 3], [4, 5, 6, 7]], &dev);
        let before = host_logical(&a);
        let la = a.layout().clone();
        let v = rt::tensor_from_nested!([[10, 11, 12, 13], [20, 21, 22, 23]], &dev);
        let lv = v.layout().clone();

        let err = direct_put(&dev, &mut a, &la, 2, &[0, 1], &v, &lv).unwrap_err();
        assert!(is_axis_error(&err), "axis out of range: expected AxisError, got {err}");
        assert_eq!(host_logical(&a), before);

        let lv_rank = Layout::<IxD>::new(vec![8], vec![1], 0).unwrap();
        let err = direct_put(&dev, &mut a, &la, 0, &[0, 1], &v, &lv_rank).unwrap_err();
        assert!(is_layout_error(&err), "rank mismatch: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);

        let lv_bad = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
        let err = direct_put(&dev, &mut a, &la, 0, &[0, 9], &v, &lv_bad).unwrap_err();
        assert!(is_layout_error(&err), "rest shape mismatch: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);

        let lv_short_axis = Layout::<IxD>::new(vec![1, 4], vec![4, 1], 0).unwrap();
        let err = direct_put(&dev, &mut a, &la, 0, &[0, 9], &v, &lv_short_axis).unwrap_err();
        assert!(is_layout_error(&err), "axis length mismatch: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);

        let err = direct_put(&dev, &mut a, &la, 0, &[0, 2], &v, &lv).unwrap_err();
        assert!(is_index_error(&err), "out-of-range index: expected IndexError, got {err}");
        assert_eq!(host_logical(&a), before);
    }

    // Broadcasted and overlapping destinations are rejected without writing.
    {
        let mut storage: Tensor<i32, _, IxD> = rt::zeros(([8], &dev));
        let before = host_logical(&storage);
        let v = rt::tensor_from_nested!([[1, 2, 3, 4], [5, 6, 7, 8]], &dev);
        let lv = v.layout().clone();
        let la_b = Layout::<IxD>::new(vec![2, 4], vec![0, 1], 0).unwrap();
        assert!(la_b.is_broadcasted());
        let err = direct_put(&dev, &mut storage, &la_b, 0, &[0, 1], &v, &lv).unwrap_err();
        assert!(is_layout_error(&err), "broadcast destination: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&storage), before);

        let la_o = unsafe { Layout::<IxD>::new_unchecked(vec![2, 4], vec![1, 1], 0) };
        let err = direct_put(&dev, &mut storage, &la_o, 0, &[0, 1], &v, &lv).unwrap_err();
        assert!(is_layout_error(&err), "overlapping destination: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&storage), before);
    }

    // Value bounds, value offset and destination capacity are checked before launch.
    {
        let mut a = rt::tensor_from_nested!([[0, 1, 2, 3], [4, 5, 6, 7]], &dev);
        let before = host_logical(&a);
        let la = a.layout().clone();
        let v8 = rt::tensor_from_nested!([[1, 2, 3, 4], [5, 6, 7, 8]], &dev);
        let lv8 = v8.layout().clone();

        let short_val: Tensor<i32, _, IxD> = rt::zeros(([3], &dev));
        let lv = Layout::<IxD>::new(vec![2, 4], vec![4, 1], 0).unwrap();
        let err = direct_put(&dev, &mut a, &la, 0, &[0, 1], &short_val, &lv).unwrap_err();
        assert!(is_layout_error(&err), "value bounds: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);

        let lv_off = Layout::<IxD>::new(vec![2, 4], vec![4, 1], 1).unwrap();
        let err = direct_put(&dev, &mut a, &la, 0, &[0, 1], &v8, &lv_off).unwrap_err();
        assert!(is_layout_error(&err), "value offset bounds: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&a), before);

        let mut storage: Tensor<i32, _, IxD> = rt::zeros(([4], &dev));
        let before_storage = host_logical(&storage);
        let la_short = Layout::<IxD>::new(vec![2, 4], vec![4, 1], 0).unwrap();
        let err = direct_put(&dev, &mut storage, &la_short, 0, &[0, 1], &v8, &lv8).unwrap_err();
        assert!(is_layout_error(&err), "short destination: expected InvalidLayout, got {err}");
        assert_eq!(host_logical(&storage), before_storage);
    }
}

#[test]
fn take_along_axis_direct_layouts() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Transposed output layout on axis 1.
    {
        let a = rt::tensor_from_nested!([[10i32, 20, 30], [40, 50, 60]], &dev);
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![2, 2], vec![1, 2], 0).unwrap();
        let mut out = rt::asarray((vec![-99i32; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), memory_with_layout(&[30, 10, 50, 50], &[2, 2], &[1, 2], 0, 4, -99));
    }

    // Gapped output with a negative stride and an offset; canaries stay untouched.
    {
        let a = rt::tensor_from_nested!([[10i32, 20, 30], [40, 50, 60]], &dev);
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![2, 2], vec![3, -1], 4).unwrap();
        let mut out = rt::asarray((vec![-99i32; 8], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), memory_with_layout(&[30, 10, 50, 50], &[2, 2], &[3, -1], 4, 8, -99));
    }

    // Arbitrary read layouts: transposed source and indices, both with offsets.
    {
        let a = tensor_with_layout(&dev, &[10i32, 20, 30, 40, 50, 60], &[2, 3], &[1, 2], 1);
        let la = Layout::<IxD>::new(vec![2, 3], vec![1, 2], 1).unwrap();
        let idx = tensor_with_layout(&dev, &[2usize, 0, 1, 1], &[2, 2], &[1, 2], 1);
        let lidx = Layout::<IxD>::new(vec![2, 2], vec![1, 2], 1).unwrap();
        let lc = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-99i32; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), vec![30, 10, 50, 50]);
    }

    // Negative-stride source and index read layouts with offsets.
    {
        let a = tensor_with_layout(&dev, &[10i32, 20, 30, 40, 50, 60], &[2, 3], &[-3, -1], 5);
        let la = Layout::<IxD>::new(vec![2, 3], vec![-3, -1], 5).unwrap();
        let idx = tensor_with_layout(&dev, &[2usize, 0, 1, 1], &[2, 2], &[-2, -1], 3);
        let lidx = Layout::<IxD>::new(vec![2, 2], vec![-2, -1], 3).unwrap();
        let lc = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-99i32; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), vec![30, 10, 50, 50]);
    }

    // Broadcast read layouts: size-1 source rest axis (stride 0) and size-1
    // index rest axis (stride 0) both clamp to coordinate 0.
    {
        let a = tensor_with_layout(&dev, &[10i32, 20, 30], &[1, 3], &[0, 1], 0);
        let la = Layout::<IxD>::new(vec![1, 3], vec![0, 1], 0).unwrap();
        let idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-99i32; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), vec![30, 10, 20, 20]);
    }
    {
        let a = rt::tensor_from_nested!([[10i32, 20, 30], [40, 50, 60]], &dev);
        let la = a.layout().clone();
        let idx = tensor_with_layout(&dev, &[2usize, 0], &[1, 2], &[0, 1], 0);
        let lidx = Layout::<IxD>::new(vec![1, 2], vec![0, 1], 0).unwrap();
        let lc = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-99i32; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), vec![30, 10, 60, 40]);
    }

    // Rank-3 axis 0.
    {
        let a = rt::arange((12i32, &dev)).into_shape([2, 2, 3]);
        let la = a.layout().clone();
        let mut idx_vals = vec![0usize; 12];
        for j in 0..2 {
            for k in 0..3 {
                let t = (j + k) % 2;
                idx_vals[j * 3 + k] = t;
                idx_vals[6 + j * 3 + k] = 1 - t;
            }
        }
        let idx = rt::asarray((idx_vals, [2, 2, 3], &dev));
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![2, 2, 3], vec![6, 3, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-1i32; 12], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        let mut expected = vec![0i32; 12];
        for j in 0..2 {
            for k in 0..3 {
                let t = (j + k) % 2;
                expected[j * 3 + k] = (t * 6 + j * 3 + k) as i32;
                expected[6 + j * 3 + k] = ((1 - t) * 6 + j * 3 + k) as i32;
            }
        }
        assert_eq!(host_logical(&out), expected);
    }
}

#[test]
fn take_along_axis_direct_empty_and_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // 0-vs-1 empty output in both orientations: no launch and no writes.
    {
        let a: Tensor<i32, _, IxD> = rt::zeros(([0, 3], &dev));
        let idx = rt::tensor_from_nested!([[2usize, 0]], &dev);
        let la = a.layout().clone();
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-7i32; 3], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), vec![-7, -7, -7]);
    }
    {
        let a: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
        let idx = rt::tensor_from_nested!([[0usize]], &dev);
        let la = a.layout().clone();
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![1, 0], vec![0, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-8i32; 2], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        assert_eq!(host_logical(&out), vec![-8, -8]);
    }
    {
        // Opposite orientation: a (1, 3), idx (0, 2), axis 1 -> (0, 2).
        let a = rt::tensor_from_nested!([[10i32, 20, 30]], &dev);
        let la = a.layout().clone();
        let idx: Tensor<usize, _, IxD> = rt::zeros(([0, 2], &dev));
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-9i32; 2], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), vec![-9, -9]);
    }
    {
        // 3-D non-axis 0-vs-1: a (2, 0, 3), idx (2, 1, 2), axis 2 -> (2, 0, 2).
        let a: Tensor<i32, _, IxD> = rt::zeros(([2, 0, 3], &dev));
        let la = a.layout().clone();
        let idx = rt::asarray((vec![1usize, 0, 2, 1], [2, 1, 2], &dev));
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![2, 0, 2], vec![0, 2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-10i32; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 2).unwrap();
        assert_eq!(host_logical(&out), vec![-10, -10, -10, -10]);
    }

    // Empty outputs skip source/index bounds checks entirely.
    {
        let a = rt::asarray((vec![1i32], &dev));
        let idx = rt::asarray((vec![0usize; 2], &dev));
        let la = Layout::<IxD>::new(vec![0, 3], vec![3, 1], 100).unwrap();
        let lidx = Layout::<IxD>::new(vec![1, 2], vec![2, 1], 50).unwrap();
        let lc = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-9i32; 2], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out), vec![-9, -9]);
    }

    // Structural and output-offset errors, with the caller buffer untouched.
    let a_ok = rt::tensor_from_nested!([[10i32, 20, 30], [40, 50, 60]], &dev);
    let la_ok = a_ok.layout().clone();
    let idx_ok = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
    let lidx_ok = idx_ok.layout().clone();
    let lc_ok = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
    let mut canary = rt::asarray((vec![-77i32; 6], &dev));

    let bad_rank = rt::tensor_from_nested!([[[0usize, 1]]], &dev);
    let lidx_bad_rank = bad_rank.layout().clone();
    let err = direct_take(&dev, &mut canary, &lc_ok, &a_ok, &la_ok, &bad_rank, &lidx_bad_rank, 1).unwrap_err();
    assert!(is_layout_error(&err), "rank mismatch: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let a_empty: Tensor<i32, _, IxD> = rt::zeros(([0, 3], &dev));
    let la_empty = a_empty.layout().clone();
    let idx_conflict = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
    let lidx_conflict = idx_conflict.layout().clone();
    let lc_empty = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 0).unwrap();
    let err =
        direct_take(&dev, &mut canary, &lc_empty, &a_empty, &la_empty, &idx_conflict, &lidx_conflict, 1).unwrap_err();
    assert!(is_layout_error(&err), "broadcast conflict: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let idx_empty_ok = rt::tensor_from_nested!([[2usize, 0]], &dev);
    let lidx_empty_ok = idx_empty_ok.layout().clone();
    let lc_bad_shape = Layout::<IxD>::new(vec![0, 3], vec![3, 1], 0).unwrap();
    let err = direct_take(&dev, &mut canary, &lc_bad_shape, &a_empty, &la_empty, &idx_empty_ok, &lidx_empty_ok, 1)
        .unwrap_err();
    assert!(is_layout_error(&err), "output shape mismatch: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let lc_overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 2], vec![1, 1], 0) };
    let err = direct_take(&dev, &mut canary, &lc_overlap, &a_ok, &la_ok, &idx_ok, &lidx_ok, 1).unwrap_err();
    assert!(is_layout_error(&err), "overlapping output: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let lc_zero_stride = Layout::<IxD>::new(vec![2, 2], vec![0, 1], 0).unwrap();
    let err = direct_take(&dev, &mut canary, &lc_zero_stride, &a_ok, &la_ok, &idx_ok, &lidx_ok, 1).unwrap_err();
    assert!(is_layout_error(&err), "stride-0 output: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let err = direct_take(&dev, &mut canary, &lc_ok, &a_ok, &la_ok, &idx_ok, &lidx_ok, 5).unwrap_err();
    assert!(is_axis_error(&err), "axis out of range: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let lc_off = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 7).unwrap();
    let err = direct_take(&dev, &mut canary, &lc_off, &a_ok, &la_ok, &idx_ok, &lidx_ok, 1).unwrap_err();
    assert!(is_layout_error(&err), "output offset: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let lc_eoff = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 7).unwrap();
    let err =
        direct_take(&dev, &mut canary, &lc_eoff, &a_empty, &la_empty, &idx_empty_ok, &lidx_empty_ok, 1).unwrap_err();
    assert!(is_layout_error(&err), "empty output offset: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    // Bounds errors only apply to non-empty outputs.
    let a_short = rt::asarray((vec![1i32; 3], &dev));
    let la_bad = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 4).unwrap();
    let err = direct_take(&dev, &mut canary, &lc_ok, &a_short, &la_bad, &idx_ok, &lidx_ok, 1).unwrap_err();
    assert!(is_layout_error(&err), "source bounds: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let idx_short = rt::asarray((vec![0usize; 2], &dev));
    let lidx_bad = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 1).unwrap();
    let err = direct_take(&dev, &mut canary, &lc_ok, &a_ok, &la_ok, &idx_short, &lidx_bad, 1).unwrap_err();
    assert!(is_layout_error(&err), "index bounds: {err}");
    assert_eq!(host_logical(&canary), vec![-77; 6]);

    let mut out_short = rt::asarray((vec![-1i32; 3], &dev));
    let err = direct_take(&dev, &mut out_short, &lc_ok, &a_ok, &la_ok, &idx_ok, &lidx_ok, 1).unwrap_err();
    assert!(is_layout_error(&err), "short output: {err}");
    assert_eq!(host_logical(&out_short), vec![-1, -1, -1]);
}

#[test]
fn take_along_axis_direct_dtypes_and_bits() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Bool.
    {
        let a = rt::tensor_from_nested!([true, false, true, false], &dev);
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([3usize, 1, 0, 2], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let mut out = rt::asarray((vec![false; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        assert_eq!(host_logical(&out), vec![false, false, true, true]);
    }

    // f64: NaN payload, signed zero and subnormal bits are copied verbatim.
    {
        let nan0 = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan1 = f64::from_bits(0x7ff8_0000_0000_abcd);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let a = rt::asarray((vec![nan0, neg0, sub, nan1], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([3usize, 1, 0, 2], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let mut out = rt::asarray((vec![0.0f64; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        let got = host_logical(&out);
        assert_eq!(got[0].to_bits(), nan1.to_bits());
        assert_eq!(got[1].to_bits(), neg0.to_bits());
        assert_eq!(got[2].to_bits(), nan0.to_bits());
        assert_eq!(got[3].to_bits(), sub.to_bits());
    }

    // f32: NaN payload, signed zero and subnormal bits.
    {
        let nan = f32::from_bits(0x7fc0_0001);
        let neg0 = f32::from_bits(0x8000_0000);
        let sub = f32::from_bits(1);
        let a = rt::asarray((vec![nan, neg0, sub, 3.0f32], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([3usize, 1, 0, 2], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let mut out = rt::asarray((vec![0.0f32; 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        let got = host_logical(&out);
        assert_eq!(got[0].to_bits(), 3.0f32.to_bits());
        assert_eq!(got[1].to_bits(), neg0.to_bits());
        assert_eq!(got[2].to_bits(), nan.to_bits());
        assert_eq!(got[3].to_bits(), sub.to_bits());
    }

    // f16 / bf16: raw 16-bit patterns.
    {
        let raw = [f16::from_bits(0x0001), f16::from_bits(0x8000), f16::from_bits(0x7c00), f16::from_bits(0x3c00)];
        let a: Tensor<f16, _, IxD> = rt::asarray((raw.to_vec(), &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([3usize, 1, 0, 2], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let mut out: Tensor<f16, _, IxD> = rt::asarray((vec![f16::from_bits(0x7e55); 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        let got = host_logical(&out);
        assert_eq!(got[0].to_bits(), raw[3].to_bits());
        assert_eq!(got[1].to_bits(), raw[1].to_bits());
        assert_eq!(got[2].to_bits(), raw[0].to_bits());
        assert_eq!(got[3].to_bits(), raw[2].to_bits());
    }
    {
        let raw = [bf16::from_bits(0x0001), bf16::from_bits(0x8000), bf16::from_bits(0x7f80), bf16::from_bits(0x3f80)];
        let a: Tensor<bf16, _, IxD> = rt::asarray((raw.to_vec(), &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([3usize, 1, 0, 2], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let mut out: Tensor<bf16, _, IxD> = rt::asarray((vec![bf16::from_bits(0x7fc5); 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        let got = host_logical(&out);
        assert_eq!(got[0].to_bits(), raw[3].to_bits());
        assert_eq!(got[1].to_bits(), raw[1].to_bits());
        assert_eq!(got[2].to_bits(), raw[0].to_bits());
        assert_eq!(got[3].to_bits(), raw[2].to_bits());
    }

    // Complex bits.
    {
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let a = rt::asarray((
            vec![c64::new(nan, neg0), c64::new(sub, -sub), c64::new(1.0, -2.0), c64::new(0.0, 0.0)],
            &dev,
        ));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([3usize, 1, 0, 2], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let mut out = rt::asarray((vec![c64::new(9.0, 9.0); 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        let got = host_logical(&out);
        assert_eq!(got[0].re.to_bits(), 0.0f64.to_bits());
        assert_eq!(got[0].im.to_bits(), 0.0f64.to_bits());
        assert_eq!(got[1].re.to_bits(), sub.to_bits());
        assert_eq!(got[1].im.to_bits(), (-sub).to_bits());
        assert_eq!(got[2].re.to_bits(), nan.to_bits());
        assert_eq!(got[2].im.to_bits(), neg0.to_bits());
        assert_eq!(got[3].re.to_bits(), 1.0f64.to_bits());
        assert_eq!(got[3].im.to_bits(), (-2.0f64).to_bits());
    }
    // c32 bits: NaN payloads, signed zero and subnormal components.
    {
        let nan = f32::from_bits(0x7fc0_1234);
        let neg0 = f32::from_bits(0x8000_0000);
        let sub = f32::from_bits(1);
        let raw = [c32::new(nan, neg0), c32::new(sub, -sub), c32::new(1.0, -2.0), c32::new(0.0, 0.0)];
        let a: Tensor<c32, _, IxD> = rt::asarray((raw.to_vec(), &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([3usize, 1, 0, 2], &dev);
        let lidx = idx.layout().clone();
        let lc = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let mut out: Tensor<c32, _, IxD> = rt::asarray((vec![c32::new(9.0, 9.0); 4], &dev));
        direct_take(&dev, &mut out, &lc, &a, &la, &idx, &lidx, 0).unwrap();
        let got = host_logical(&out);
        assert_eq!(got[0].re.to_bits(), 0.0f32.to_bits());
        assert_eq!(got[0].im.to_bits(), 0.0f32.to_bits());
        assert_eq!(got[1].re.to_bits(), sub.to_bits());
        assert_eq!(got[1].im.to_bits(), (-sub).to_bits());
        assert_eq!(got[2].re.to_bits(), nan.to_bits());
        assert_eq!(got[2].im.to_bits(), neg0.to_bits());
        assert_eq!(got[3].re.to_bits(), 1.0f32.to_bits());
        assert_eq!(got[3].im.to_bits(), (-2.0f32).to_bits());
    }
}

#[test]
fn put_along_axis_direct_layouts_and_duplicates() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Canonical axis 1: duplicates keep the last axis occurrence per rest line.
    {
        let mut a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([[2usize, 0, 2], [1, 1, 1]], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([[10i32, 20, 30], [40, 50, 60]], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        assert_eq!(host_logical(&a), vec![20, 1, 30, 3, 60, 5]);
    }

    // Gapped, negative-stride destination layout; canaries stay untouched.
    {
        let la = Layout::<IxD>::new(vec![2, 3], vec![5, -1], 6).unwrap();
        let mut a = rt::asarray((vec![-7i32; 12], &dev));
        let idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        let mut expected = vec![-7i32; 12];
        expected[4] = 10;
        expected[6] = 20;
        expected[10] = 40;
        assert_eq!(host_logical(&a), expected);
    }

    // Rank-3 axis 0 with distinct targets per rest line and last-axis winner.
    {
        let mut a = rt::arange((12i32, &dev)).into_shape([2, 2, 3]);
        let la = a.layout().clone();
        let mut idx_vals = vec![0usize; 12];
        let mut val_vals = vec![0i32; 12];
        for j in 0..2 {
            for k in 0..3 {
                let t = (j + k) % 2;
                idx_vals[j * 3 + k] = t;
                idx_vals[6 + j * 3 + k] = 1 - t;
                val_vals[j * 3 + k] = (100 + j * 3 + k) as i32;
                val_vals[6 + j * 3 + k] = (106 + j * 3 + k) as i32;
            }
        }
        let idx = rt::asarray((idx_vals, [2, 2, 3], &dev));
        let lidx = idx.layout().clone();
        let v = rt::asarray((val_vals, [2, 2, 3], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        let mut expected = vec![0i32; 12];
        for j in 0..2 {
            for k in 0..3 {
                let t = (j + k) % 2;
                expected[t * 6 + j * 3 + k] = (100 + j * 3 + k) as i32;
                expected[(1 - t) * 6 + j * 3 + k] = (106 + j * 3 + k) as i32;
            }
        }
        assert_eq!(host_logical(&a), expected);
    }

    // Broadcast values read layout: rows share the same two values.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lidx = idx.layout().clone();
        let lv = Layout::<IxD>::new(vec![2, 2], vec![0, 1], 0).unwrap();
        let v = rt::asarray((vec![10i32, 20], lv.clone(), &dev));
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        assert_eq!(host_logical(&a), vec![20, 0, 10, 0, 20, 0]);
    }

    // Arbitrary transposed read layouts with offsets for both indices and values.
    {
        let mut a = rt::tensor_from_nested!([[0i32, 0, 0, 0], [0, 0, 0, 0]], &dev);
        let la = a.layout().clone();
        let idx = tensor_with_layout(&dev, &[3usize, 1, 0, 2], &[2, 2], &[1, 2], 1);
        let lidx = Layout::<IxD>::new(vec![2, 2], vec![1, 2], 1).unwrap();
        let v = tensor_with_layout(&dev, &[10i32, 20, 30, 40], &[2, 2], &[1, 2], 1);
        let lv = Layout::<IxD>::new(vec![2, 2], vec![1, 2], 1).unwrap();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        assert_eq!(host_logical(&a), vec![0, 20, 0, 10, 30, 0, 40, 0]);
    }

    // Negative-stride index and value read layouts with offsets.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 4], &dev));
        let la = a.layout().clone();
        let idx = tensor_with_layout(&dev, &[3usize, 1, 0, 2], &[2, 2], &[-2, -1], 3);
        let lidx = Layout::<IxD>::new(vec![2, 2], vec![-2, -1], 3).unwrap();
        let v = tensor_with_layout(&dev, &[10i32, 20, 30, 40], &[2, 2], &[-2, -1], 3);
        let lv = Layout::<IxD>::new(vec![2, 2], vec![-2, -1], 3).unwrap();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        assert_eq!(host_logical(&a), vec![0, 20, 0, 10, 30, 0, 40, 0]);
    }

    // Broadcast index read layout: stride 0 on the rest axis.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let idx = tensor_with_layout(&dev, &[0usize, 1, 0, 1], &[2, 2], &[0, 1], 0);
        let lidx = Layout::<IxD>::new(vec![2, 2], vec![0, 1], 0).unwrap();
        let v = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        assert_eq!(host_logical(&a), vec![10, 20, 0, 30, 40, 0]);
    }

    // Negative rest-axis destination stride with gaps and canaries.
    {
        let la = Layout::<IxD>::new(vec![2, 3], vec![-5, 2], 11).unwrap();
        let mut a = rt::asarray((vec![-7i32; 16], &dev));
        let idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        let mut expected = vec![-7i32; 16];
        expected[8] = 40;
        expected[11] = 20;
        expected[15] = 10;
        assert_eq!(host_logical(&a), expected);
    }
}

#[test]
fn put_along_axis_direct_casts_and_bits() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Mixed-dtype casts along the indexed axis; duplicates use the last value.
    {
        let mut a: Tensor<f64, _, IxD> = rt::full(([2, 3], 9.0f64, &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([[1i32, 2], [3, 4]], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        assert_eq!(host_logical(&a), vec![2.0, 9.0, 1.0, 9.0, 4.0, 9.0]);
    }
    {
        let mut a: Tensor<f32, _, IxD> = rt::asarray((vec![9.0f32; 4], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([1usize, 3], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([1.5f64, 2.5], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![9.0f32, 1.5, 9.0, 2.5]);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::asarray((vec![9i32; 4], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([1usize, 1, 3], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([3.7f64, -2.9, 5.1], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![9, -2, 9, 5]);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::asarray((vec![9i32; 4], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([0usize, 2, 0], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([true, false, true], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![1, 9, 0, 9]);
    }
    {
        let mut a: Tensor<bool, _, IxD> = rt::asarray((vec![true; 4], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([0usize, 1, 2, 0], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([0i32, 2, 5, 0], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![false, true, true, true]);
    }
    {
        let mut a: Tensor<c64, _, IxD> = rt::asarray((vec![c64::new(9.0, 9.0); 4], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([1usize, 0, 1], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([c32::new(1.0, 2.0), c32::new(3.0, 4.0), c32::new(5.0, 6.0)], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![
            c64::new(3.0, 4.0),
            c64::new(5.0, 6.0),
            c64::new(9.0, 9.0),
            c64::new(9.0, 9.0)
        ]);
    }
    {
        let mut a: Tensor<c32, _, IxD> = rt::asarray((vec![c32::new(9.0, 9.0); 4], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([2usize, 2], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([c64::new(1.0, 2.0), c64::new(3.0, 4.0)], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![
            c32::new(9.0, 9.0),
            c32::new(9.0, 9.0),
            c32::new(3.0, 4.0),
            c32::new(9.0, 9.0)
        ]);
    }

    // Same-dtype assignments preserve exact bits.
    {
        let sentinel = f64::from_bits(0x4000_0000_0000_0000);
        let nan0 = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan1 = f64::from_bits(0x7ff8_0000_0000_abcd);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let mut a = rt::asarray((vec![sentinel; 4], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([3usize, 0, 3, 1], &dev);
        let lidx = idx.layout().clone();
        let v = rt::asarray((vec![nan0, neg0, sub, nan1], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        let got = host_logical(&a);
        assert_eq!(got[0].to_bits(), neg0.to_bits());
        assert_eq!(got[1].to_bits(), nan1.to_bits());
        assert_eq!(got[2].to_bits(), sentinel.to_bits());
        assert_eq!(got[3].to_bits(), sub.to_bits());
    }
    {
        let sentinel = f16::from_bits(0x7e55);
        let raw0 = f16::from_bits(0x0001);
        let raw1 = f16::from_bits(0x8000);
        let mut a: Tensor<f16, _, IxD> = rt::asarray((vec![sentinel; 3], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([1usize, 1], &dev);
        let lidx = idx.layout().clone();
        let v: Tensor<f16, _, IxD> = rt::asarray((vec![raw0, raw1], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        let got = host_logical(&a);
        assert_eq!(got[1].to_bits(), raw1.to_bits());
        assert_eq!(got[0].to_bits(), sentinel.to_bits());
        assert_eq!(got[2].to_bits(), sentinel.to_bits());
    }
    {
        let sentinel = bf16::from_bits(0x7fc5);
        let raw = bf16::from_bits(0x8000);
        let mut a: Tensor<bf16, _, IxD> = rt::asarray((vec![sentinel; 3], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([2usize], &dev);
        let lidx = idx.layout().clone();
        let v: Tensor<bf16, _, IxD> = rt::asarray((vec![raw], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        let got = host_logical(&a);
        assert_eq!(got[2].to_bits(), raw.to_bits());
        assert_eq!(got[0].to_bits(), sentinel.to_bits());
        assert_eq!(got[1].to_bits(), sentinel.to_bits());
    }
    {
        let sentinel = c64::new(f64::from_bits(0x4000_0000_0000_0000), 2.0);
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        let neg0 = f64::from_bits(0x8000_0000_0000_0000);
        let sub = f64::from_bits(1);
        let mut a = rt::asarray((vec![sentinel; 3], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([2usize, 2], &dev);
        let lidx = idx.layout().clone();
        let v = rt::asarray((vec![c64::new(nan, neg0), c64::new(sub, -sub)], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        let got = host_logical(&a);
        assert_eq!(got[2].re.to_bits(), sub.to_bits());
        assert_eq!(got[2].im.to_bits(), (-sub).to_bits());
        assert_eq!(got[0].re.to_bits(), sentinel.re.to_bits());
        assert_eq!(got[1].im.to_bits(), sentinel.im.to_bits());
    }

    // Mixed f16/bf16 casts: bool <-> half are the available `DTypeCastAPI` pairs.
    {
        let mut a: Tensor<f16, _, IxD> = rt::asarray((vec![f16::from_f32(-2.0); 3], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([0usize, 2], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([true, false], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![f16::from_f32(1.0), f16::from_f32(-2.0), f16::from_f32(0.0)]);
    }
    {
        let mut a: Tensor<bool, _, IxD> = rt::asarray((vec![true, false, true], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([0usize, 2, 1], &dev);
        let lidx = idx.layout().clone();
        let v: Tensor<f16, _, IxD> =
            rt::asarray((vec![f16::from_f32(0.0), f16::from_f32(1.5), f16::from_f32(-2.0)], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![false, true, true]);
    }
    {
        let mut a: Tensor<bf16, _, IxD> = rt::asarray((vec![bf16::from_f32(-2.0); 3], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([1usize, 1], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([false, true], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![bf16::from_f32(-2.0), bf16::from_f32(1.0), bf16::from_f32(-2.0)]);
    }
    {
        let mut a: Tensor<bool, _, IxD> = rt::asarray((vec![true, true, true], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([0usize, 2, 1], &dev);
        let lidx = idx.layout().clone();
        let v: Tensor<bf16, _, IxD> =
            rt::asarray((vec![bf16::from_f32(-0.0), bf16::from_f32(2.5), bf16::from_f32(0.0)], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![false, false, true]);
    }
    // Primitive -> complex.
    {
        let mut a: Tensor<c64, _, IxD> = rt::asarray((vec![c64::new(9.0, 9.0); 3], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([1usize, 0, 1], &dev);
        let lidx = idx.layout().clone();
        let v = rt::tensor_from_nested!([1i32, 2, 3], &dev);
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![c64::new(2.0, 0.0), c64::new(3.0, 0.0), c64::new(9.0, 9.0)]);
    }
    // Complex -> bool: nonzero test, including zero and imaginary-only values.
    {
        let mut a: Tensor<bool, _, IxD> = rt::asarray((vec![false; 3], &dev));
        let la = a.layout().clone();
        let idx = rt::tensor_from_nested!([0usize, 2, 1], &dev);
        let lidx = idx.layout().clone();
        let v = rt::asarray((vec![c64::new(2.0, -3.0), c64::new(0.0, 0.0), c64::new(0.0, 4.0)], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![true, true, false]);
    }
}

#[test]
fn put_along_axis_direct_empty_and_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Empty selection along the axis: valid calls do not launch or write.
    {
        let mut a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
        let la = a.layout().clone();
        let before = host_logical(&a);
        let idx: Tensor<usize, _, IxD> = rt::zeros(([2, 0], &dev));
        let lidx = idx.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
        assert_eq!(host_logical(&a), before);
    }
    {
        let la = Layout::<IxD>::new(vec![2, 3], vec![5, -1], 6).unwrap();
        let mut a = rt::asarray((vec![-3i32; 12], &dev));
        let idx: Tensor<usize, _, IxD> = rt::zeros(([0, 3], &dev));
        let lidx = idx.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::zeros(([0, 3], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 0).unwrap();
        assert_eq!(host_logical(&a), vec![-3; 12]);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
        let la = a.layout().clone();
        let idx: Tensor<usize, _, IxD> = rt::zeros(([2, 0], &dev));
        let lidx = idx.layout().clone();
        let v: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
        let lv = v.layout().clone();
        direct_put_axis(&dev, &mut a, &la, &idx, &lidx, &v, &lv, 1).unwrap();
    }

    // Structural errors run even for empty selections and leave the destination untouched.
    let la_b = Layout::<IxD>::new(vec![2, 2], vec![0, 1], 0).unwrap();
    let idx_e: Tensor<usize, _, IxD> = rt::zeros(([2, 0], &dev));
    let lidx_e = idx_e.layout().clone();
    let v_e: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
    let lv_e = v_e.layout().clone();
    {
        let mut a = rt::asarray((vec![-4i32; 2], &dev));
        let err = direct_put_axis(&dev, &mut a, &la_b, &idx_e, &lidx_e, &v_e, &lv_e, 1).unwrap_err();
        assert!(is_layout_error(&err), "broadcast destination: {err}");
        assert!(err.to_string().contains("cannot assign to broadcasted tensor"), "got {err}");
        assert_eq!(host_logical(&a), vec![-4, -4]);
    }
    let la_o = unsafe { Layout::<IxD>::new_unchecked(vec![2, 2], vec![1, 1], 0) };
    {
        let mut a = rt::asarray((vec![-5i32; 3], &dev));
        let err = direct_put_axis(&dev, &mut a, &la_o, &idx_e, &lidx_e, &v_e, &lv_e, 1).unwrap_err();
        assert!(is_layout_error(&err), "overlapping destination: {err}");
        assert_eq!(host_logical(&a), vec![-5, -5, -5]);
    }
    {
        let mut a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
        let la = a.layout().clone();
        let before = host_logical(&a);
        let idx_bad_rest: Tensor<usize, _, IxD> = rt::zeros(([1, 0], &dev));
        let lidx_bad_rest = idx_bad_rest.layout().clone();
        let v_bad_rest: Tensor<i32, _, IxD> = rt::zeros(([1, 0], &dev));
        let lv_bad_rest = v_bad_rest.layout().clone();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_bad_rest, &lidx_bad_rest, &v_bad_rest, &lv_bad_rest, 1)
            .unwrap_err();
        assert!(is_layout_error(&err), "rest mismatch: {err}");
        assert_eq!(host_logical(&a), before);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let before = host_logical(&a);
        let v_bad_shape = rt::tensor_from_nested!([[7i32], [8]], &dev);
        let lv_bad_shape = v_bad_shape.layout().clone();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_e, &lidx_e, &v_bad_shape, &lv_bad_shape, 1).unwrap_err();
        assert!(is_layout_error(&err), "values shape mismatch: {err}");
        assert_eq!(host_logical(&a), before);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let before = host_logical(&a);
        let v_one = rt::asarray((vec![0i32; 1], &dev));
        let lv_bad_off = Layout::<IxD>::new(vec![2, 0], vec![0, 1], 5).unwrap();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_e, &lidx_e, &v_one, &lv_bad_off, 1).unwrap_err();
        assert!(is_layout_error(&err), "empty selection value offset: {err}");
        assert_eq!(host_logical(&a), before);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let before = host_logical(&a);
        let idx_rank: Tensor<usize, _, IxD> = rt::zeros(([2], &dev));
        let lidx_rank = idx_rank.layout().clone();
        let v_rank: Tensor<i32, _, IxD> = rt::zeros(([2], &dev));
        let lv_rank = v_rank.layout().clone();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_rank, &lidx_rank, &v_rank, &lv_rank, 0).unwrap_err();
        assert!(is_layout_error(&err), "rank mismatch: {err}");
        assert_eq!(host_logical(&a), before);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let before = host_logical(&a);
        let err = direct_put_axis(&dev, &mut a, &la, &idx_e, &lidx_e, &v_e, &lv_e, 5).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::AxisError { .. }), "axis out of range: {err}");
        assert_eq!(host_logical(&a), before);
    }

    // Non-empty bounds and offsets.
    let idx_ok = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
    let lidx_ok = idx_ok.layout().clone();
    let v_ok = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &dev);
    let lv_ok = v_ok.layout().clone();

    // Non-empty selection with empty or oversized values is rejected by the
    // strict already-broadcast shape rule, before any write.
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let before = host_logical(&a);
        let v_empty: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
        let lv_empty = v_empty.layout().clone();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_ok, &lidx_ok, &v_empty, &lv_empty, 1).unwrap_err();
        assert!(is_layout_error(&err), "non-empty selection empty values: {err}");
        assert_eq!(host_logical(&a), before);
        let v_over = rt::full(([2, 3], 1i32, &dev));
        let lv_over = v_over.layout().clone();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_ok, &lidx_ok, &v_over, &lv_over, 1).unwrap_err();
        assert!(is_layout_error(&err), "non-empty selection oversized values: {err}");
        assert_eq!(host_logical(&a), before);
    }

    {
        let la_short = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
        let mut a = rt::asarray((vec![-6i32; 2], &dev));
        let err = direct_put_axis(&dev, &mut a, &la_short, &idx_ok, &lidx_ok, &v_ok, &lv_ok, 1).unwrap_err();
        assert!(is_layout_error(&err), "destination bounds: {err}");
        assert_eq!(host_logical(&a), vec![-6, -6]);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let before = host_logical(&a);
        let idx_short = rt::asarray((vec![0usize; 2], &dev));
        let lidx_bad = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 1).unwrap();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_short, &lidx_bad, &v_ok, &lv_ok, 1).unwrap_err();
        assert!(is_layout_error(&err), "index bounds: {err}");
        assert_eq!(host_logical(&a), before);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let before = host_logical(&a);
        let v_short = rt::asarray((vec![0i32; 2], &dev));
        let lv_bad = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 1).unwrap();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_ok, &lidx_ok, &v_short, &lv_bad, 1).unwrap_err();
        assert!(is_layout_error(&err), "value bounds: {err}");
        assert_eq!(host_logical(&a), before);
    }
    {
        let mut a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let la = a.layout().clone();
        let before = host_logical(&a);
        let v_short = rt::asarray((vec![0i32; 2], &dev));
        let lv_bad_off = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 3).unwrap();
        let err = direct_put_axis(&dev, &mut a, &la, &idx_ok, &lidx_ok, &v_short, &lv_bad_off, 1).unwrap_err();
        assert!(is_layout_error(&err), "value offset: {err}");
        assert_eq!(host_logical(&a), before);
    }
}

#[test]
fn indexing_foreign_stream_ordering() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let d2 = d1.new_stream_f().unwrap();

    // nonzero: tensor and outputs allocated on d2, executed on d1.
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

    // mask_select: inputs and output on d2, executed on d1 (general and 0-d mask).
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

    // mask_select: inputs and output on d1, executed on d2.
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

    // mask_fill: both foreign directions.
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

    // array_index: source, indexers and output on d2, executed on d1.
    {
        let a2 = rt::tensor_from_nested!([[1i32, 2, 3], [4, 5, 6], [7, 8, 9]], &d2);
        let rows2 = rt::tensor_from_nested!([2usize, 0], &d2);
        let cols2 = rt::tensor_from_nested!([1usize, 0], &d2);
        let la = a2.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], la.offset()).unwrap();
        let row_layout = rows2.layout().clone();
        let col_layout = cols2.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows2.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 1,
            indices: cols2.raw(),
            layout: col_layout,
        }];
        let lc = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let mut out2 = rt::asarray((vec![-7i32; 4], &d2));
        direct_gather(&d1, &mut out2, &lc, &a2, &la, &base, &metas, 0, RowMajor).unwrap();
        let got = host_logical(&out2);
        assert_eq!(&got[..2], &[8, 1], "foreign array_index gather (d2 -> d1)");
        assert_eq!(&got[2..], &[-7, -7], "foreign array_index gather canaries");
    }

    // array_index: source, indexers and output on d1, executed on d2.
    {
        let a1 = rt::tensor_from_nested!([[1i32, 2, 3], [4, 5, 6], [7, 8, 9]], &d1);
        let rows1 = rt::tensor_from_nested!([2usize, 0], &d1);
        let cols1 = rt::tensor_from_nested!([1usize, 0], &d1);
        let la = a1.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], la.offset()).unwrap();
        let row_layout = rows1.layout().clone();
        let col_layout = cols1.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows1.raw(), layout: row_layout }, ArrayAuxIndexer {
            src_axis: 1,
            indices: cols1.raw(),
            layout: col_layout,
        }];
        let lc = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let mut out1 = rt::asarray((vec![-7i32; 4], &d1));
        direct_gather(&d2, &mut out1, &lc, &a1, &la, &base, &metas, 0, RowMajor).unwrap();
        let got = host_logical(&out1);
        assert_eq!(&got[..2], &[8, 1], "foreign array_index gather (d1 -> d2)");
        assert_eq!(&got[2..], &[-7, -7], "foreign array_index gather canaries");
    }

    // array_index_assign: destination, indexer and value on d2, executed on d1.
    {
        let mut a2: Tensor<i32, _, IxD> = rt::zeros(([2, 4], &d2));
        let la = a2.layout().clone();
        let base = Layout::<IxD>::new(vec![2], vec![4], 0).unwrap();
        let idx2 = rt::tensor_from_nested!([[0usize, 1], [1, 2]], &d2);
        let vals2 = rt::tensor_from_nested!([[[1i32, 2], [3, 4]], [[5, 6], [7, 8]]], &d2);
        let idx_layout = idx2.layout().clone();
        let val_layout = vals2.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 1, indices: idx2.raw(), layout: idx_layout }];
        direct_assign(&d1, &mut a2, &la, &base, &metas, &vals2, &val_layout, 1, RowMajor).unwrap();
        assert_eq!(host_logical(&a2), vec![1, 3, 4, 0, 5, 7, 8, 0], "foreign array_index_assign scatter (d2 -> d1)");
    }

    // array_index_assign: destination, indexer and value on d1, executed on d2.
    {
        let mut a1: Tensor<i32, _, IxD> = rt::zeros(([2, 4], &d1));
        let la = a1.layout().clone();
        let base = Layout::<IxD>::new(vec![2], vec![4], 0).unwrap();
        let idx1 = rt::tensor_from_nested!([[0usize, 1], [1, 2]], &d1);
        let vals1 = rt::tensor_from_nested!([[[1i32, 2], [3, 4]], [[5, 6], [7, 8]]], &d1);
        let idx_layout = idx1.layout().clone();
        let val_layout = vals1.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 1, indices: idx1.raw(), layout: idx_layout }];
        direct_assign(&d2, &mut a1, &la, &base, &metas, &vals1, &val_layout, 1, RowMajor).unwrap();
        assert_eq!(host_logical(&a1), vec![1, 3, 4, 0, 5, 7, 8, 0], "foreign array_index_assign scatter (d1 -> d2)");
    }

    // index_put (host winner plan + async pair table): both foreign directions.
    {
        let mut a2 = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &d2);
        let v2 = rt::tensor_from_nested!([[10, 11], [20, 21], [30, 31]], &d2);
        let la = a2.layout().clone();
        let lv = v2.layout().clone();
        direct_put(&d1, &mut a2, &la, 0, &[2, 0, 2], &v2, &lv).unwrap();
        assert_eq!(host_logical(&a2), vec![20, 21, 2, 3, 30, 31], "foreign index_put (d2 -> d1)");
    }
    {
        let mut a1 = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &d1);
        let v1 = rt::tensor_from_nested!([[10, 11], [20, 21], [30, 31]], &d1);
        let la = a1.layout().clone();
        let lv = v1.layout().clone();
        direct_put(&d2, &mut a1, &la, 0, &[2, 0, 2], &v1, &lv).unwrap();
        assert_eq!(host_logical(&a1), vec![20, 21, 2, 3, 30, 31], "foreign index_put (d1 -> d2)");
    }

    // take_along_axis: inputs and output on d2, executed on d1.
    {
        let a2 = rt::tensor_from_nested!([[10i32, 20, 30], [40, 50, 60]], &d2);
        let idx2 = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &d2);
        let la = a2.layout().clone();
        let lidx = idx2.layout().clone();
        let lc = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut out2 = rt::asarray((vec![-7i32; 4], &d2));
        direct_take(&d1, &mut out2, &lc, &a2, &la, &idx2, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out2), vec![30, 10, 50, 50], "foreign take_along_axis (d2 -> d1)");
    }

    // take_along_axis: inputs and output on d1, executed on d2.
    {
        let a1 = rt::tensor_from_nested!([[10i32, 20, 30], [40, 50, 60]], &d1);
        let idx1 = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &d1);
        let la = a1.layout().clone();
        let lidx = idx1.layout().clone();
        let lc = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut out1 = rt::asarray((vec![-8i32; 4], &d1));
        direct_take(&d2, &mut out1, &lc, &a1, &la, &idx1, &lidx, 1).unwrap();
        assert_eq!(host_logical(&out1), vec![30, 10, 50, 50], "foreign take_along_axis (d1 -> d2)");
    }

    // put_along_axis: destination, indices and values on d2, executed on d1.
    {
        let mut a2 = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &d2);
        let idx2 = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &d2);
        let v2 = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &d2);
        let la = a2.layout().clone();
        let lidx = idx2.layout().clone();
        let lv = v2.layout().clone();
        direct_put_axis(&d1, &mut a2, &la, &idx2, &lidx, &v2, &lv, 1).unwrap();
        assert_eq!(host_logical(&a2), vec![20, 1, 10, 3, 40, 5], "foreign put_along_axis (d2 -> d1)");
    }

    // put_along_axis: destination, indices and values on d1, executed on d2.
    {
        let mut a1 = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &d1);
        let idx1 = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &d1);
        let v1 = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &d1);
        let la = a1.layout().clone();
        let lidx = idx1.layout().clone();
        let lv = v1.layout().clone();
        direct_put_axis(&d2, &mut a1, &la, &idx1, &lidx, &v1, &lv, 1).unwrap();
        assert_eq!(host_logical(&a1), vec![20, 1, 10, 3, 40, 5], "foreign put_along_axis (d1 -> d2)");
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

        // array_index fresh d2 tensors consumed by d1.
        let src = rt::tensor_from_nested!([[iter, iter + 1], [iter + 2, iter + 3]], &d2);
        let idx = rt::tensor_from_nested!([1usize], &d2);
        let mut out = rt::asarray((vec![-1i32; 2], &d2));
        let la = src.layout().clone();
        let base = Layout::<IxD>::new(vec![2], vec![1], 0).unwrap();
        let idx_layout = idx.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        let lc = Layout::<IxD>::new(vec![1, 2], vec![2, 1], 0).unwrap();
        direct_gather(&d1, &mut out, &lc, &src, &la, &base, &metas, 0, RowMajor).unwrap();
        assert_eq!(host_logical(&out), vec![iter + 2, iter + 3], "array_index churn iter {iter}");

        // array_index_assign fresh d2 tensors consumed by d1.
        let mut target: Tensor<i32, _, IxD> = rt::zeros(([3], &d2));
        let idx = rt::tensor_from_nested!([2usize], &d2);
        let val = rt::tensor_from_nested!([iter + 100i32], &d2);
        let la = target.layout().clone();
        let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let idx_layout = idx.layout().clone();
        let val_layout = val.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        direct_assign(&d1, &mut target, &la, &base, &metas, &val, &val_layout, 0, RowMajor).unwrap();
        assert_eq!(host_logical(&target), vec![0, 0, iter + 100], "array_index_assign churn iter {iter}");

        // index_put fresh d2 tensors with duplicate indices consumed by d1.
        let mut put_target = rt::tensor_from_nested!([[0, 1], [2, 3]], &d2);
        let put_val =
            rt::tensor_from_nested!([[iter + 10, iter + 11], [iter + 20, iter + 21], [iter + 30, iter + 31]], &d2);
        let la = put_target.layout().clone();
        let lv = put_val.layout().clone();
        direct_put(&d1, &mut put_target, &la, 0, &[1, 0, 1], &put_val, &lv).unwrap();
        assert_eq!(
            host_logical(&put_target),
            vec![iter + 20, iter + 21, iter + 30, iter + 31],
            "index_put churn iter {iter}"
        );

        // take_along_axis fresh d2 tensors consumed by d1.
        let take_src = rt::tensor_from_nested!([[iter, iter + 1, iter + 2], [iter + 3, iter + 4, iter + 5]], &d2);
        let take_idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &d2);
        let la_take = take_src.layout().clone();
        let lidx_take = take_idx.layout().clone();
        let lc_take = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut out_take = rt::asarray((vec![-1i32; 4], &d2));
        direct_take(&d1, &mut out_take, &lc_take, &take_src, &la_take, &take_idx, &lidx_take, 1).unwrap();
        assert_eq!(
            host_logical(&out_take),
            vec![iter + 2, iter, iter + 4, iter + 4],
            "take_along_axis churn iter {iter}"
        );

        // put_along_axis fresh d2 tensors with duplicate targets consumed by d1.
        let mut put_axis_target = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &d2);
        let put_axis_idx = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &d2);
        let put_axis_val = rt::tensor_from_nested!([[iter + 10i32, iter + 20], [iter + 30, iter + 40]], &d2);
        let la_pa = put_axis_target.layout().clone();
        let lidx_pa = put_axis_idx.layout().clone();
        let lv_pa = put_axis_val.layout().clone();
        direct_put_axis(&d1, &mut put_axis_target, &la_pa, &put_axis_idx, &lidx_pa, &put_axis_val, &lv_pa, 1).unwrap();
        assert_eq!(
            host_logical(&put_axis_target),
            vec![iter + 20, 1, iter + 10, 3, iter + 40, 5],
            "put_along_axis churn iter {iter}"
        );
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

    // Warm fancy gather/scatter kernels before measuring live deltas.
    let warm_src = rt::tensor_from_nested!([[0i32, 1], [2, 3]], &dev);
    let warm_idx = rt::tensor_from_nested!([1isize], &dev);
    drop(warm_src.array_index(&warm_idx));
    let mut warm_dst = rt::tensor_from_nested!([0i32, 1, 2], &dev);
    let warm_rows = rt::tensor_from_nested!([1isize], &dev);
    let warm_vals = rt::tensor_from_nested!([7i32], &dev);
    warm_dst.array_index_assign(&warm_rows, &warm_vals);

    // Warm the index_put winner-plan scatter kernel and its scratch pool.
    let mut warm_put = rt::tensor_from_nested!([0i32, 1, 2, 3], &dev);
    let warm_put_val = rt::tensor_from_nested!([10i32, 20, 30, 40], &dev);
    {
        let la = warm_put.layout().clone();
        let lv = warm_put_val.layout().clone();
        direct_put(&dev, &mut warm_put, &la, 0, &[2, 0, 2, 1], &warm_put_val, &lv).unwrap();
    }

    // Warm the take/put along-axis kernels.
    let warm_take_a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
    let warm_take_idx = rt::tensor_from_nested!([[2isize, 0], [1, 1]], &dev);
    drop(warm_take_a.take_along_axis(&warm_take_idx, 1));
    let mut warm_put_a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
    let warm_put_idx = rt::tensor_from_nested!([[2isize, 0], [1, 1]], &dev);
    let warm_put_vals = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &dev);
    warm_put_a.put_along_axis(&warm_put_idx, &warm_put_vals, 1);

    // tensor-level nonzero: one live buffer per dimension, scratch released.
    witness!(2, "nonzero output count equals ndim", rt::nonzero(&a));
    let z: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
    witness!(2, "nonzero all-zero output count still equals ndim", rt::nonzero(&z));
    let a0: Tensor<i32, _, Ix0> = rt::full(([], 1, &dev)).into_dim::<Ix0>();
    witness!(0, "nonzero 0-d rejection allocates nothing", rt::nonzero_f(&a0).unwrap_err());

    // direct count: transient totals/offsets scratch only.
    let _ = dev.nonzero_count(a.raw(), a.layout()).unwrap();
    witness!(0, "nonzero_count releases its scratch", dev.nonzero_count(a.raw(), a.layout()).unwrap());

    // direct fill: caller-owned outputs, transient count/scan/pointer scratch.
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

    // mask_select: tensor-level allocates exactly one output buffer, even for
    // zero-count empty outputs and the 0-d mask path.
    let a_sel = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &dev);
    let m_sel = rt::tensor_from_nested!([true, false, true], &dev);
    witness!(1, "mask_select allocates one output buffer", rt::mask_select(&a_sel, &m_sel));
    let m_false = rt::tensor_from_nested!([false, false, false], &dev);
    witness!(1, "mask_select zero-count output is one buffer", rt::mask_select(&a_sel, &m_false));
    let mt = rt::full(([], true, &dev));
    witness!(1, "mask_select 0-d mask output is one buffer", rt::mask_select(&a_sel, &mt));

    // direct mask_select: caller-owned output, transient scratch only.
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

    // mask_fill: in-place, no device allocation at either level.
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

    // array_index: tensor-level keeps only the output buffer; direct calls
    // (caller-owned output, empty broadcast, shape error) release all scratch.
    witness!(1, "array_index tensor-level allocates one output buffer", warm_src.array_index(&warm_idx));
    {
        let a = rt::tensor_from_nested!([[1i32, 2, 3], [4, 5, 6]], &dev);
        let rows = rt::tensor_from_nested!([1usize], &dev);
        let la = a.layout().clone();
        let base = Layout::<IxD>::new(vec![3], vec![1], 0).unwrap();
        let row_layout = rows.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: rows.raw(), layout: row_layout }];
        let lc = Layout::<IxD>::new(vec![1, 3], vec![3, 1], 0).unwrap();
        let mut out = rt::asarray((vec![-1i32; 3], &dev));
        witness!(0, "array_index direct releases scratch", {
            direct_gather(&dev, &mut out, &lc, &a, &la, &base, &metas, 0, RowMajor).unwrap()
        });

        // Empty broadcast with a nonempty layout on the empty indexer buffer:
        // valid and allocation-free at the direct level.
        let big = rt::arange((24, &dev)).into_shape([2, 3, 4]);
        let big_la = big.layout().clone();
        let big_base = Layout::<IxD>::new(vec![4], vec![1], 0).unwrap();
        let empty_a = rt::asarray((Vec::<usize>::new(), &dev));
        let empty_b = rt::asarray((Vec::<usize>::new(), &dev));
        let empty_metas = [
            ArrayAuxIndexer { src_axis: 0, indices: empty_a.raw(), layout: Layout::new(vec![0], vec![1], 0).unwrap() },
            ArrayAuxIndexer { src_axis: 1, indices: empty_b.raw(), layout: Layout::new(vec![1], vec![1], 0).unwrap() },
        ];
        let lc_empty = Layout::<IxD>::new(vec![0, 4], vec![4, 1], 0).unwrap();
        let mut empty_out = rt::asarray((vec![-77i32; 4], &dev));
        witness!(0, "array_index direct empty broadcast allocates nothing", {
            direct_gather(&dev, &mut empty_out, &lc_empty, &big, &big_la, &big_base, &empty_metas, 0, RowMajor).unwrap()
        });

        // Shape error before any scratch/table allocation.
        let lc_bad = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
        let mut bad_out = rt::asarray((vec![-1i32; 6], &dev));
        witness!(0, "array_index direct shape error allocates nothing", {
            direct_gather(&dev, &mut bad_out, &lc_bad, &a, &la, &base, &metas, 0, RowMajor).unwrap_err()
        });
    }

    // array_index_assign: in-place at both levels, no device allocation,
    // including the empty-broadcast skip and shape errors.
    {
        let mut target = rt::tensor_from_nested!([0i32, 1, 2], &dev);
        let rows = rt::tensor_from_nested!([1isize], &dev);
        let vals = rt::tensor_from_nested!([7i32], &dev);
        witness!(0, "array_index_assign tensor-level allocates nothing", { target.array_index_assign(&rows, &vals) });

        let la = target.layout().clone();
        let idx = rt::tensor_from_nested!([1usize], &dev);
        let val = rt::tensor_from_nested!([7i32], &dev);
        let base = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
        let idx_layout = idx.layout().clone();
        let val_layout = val.layout().clone();
        let metas = [ArrayAuxIndexer { src_axis: 0, indices: idx.raw(), layout: idx_layout }];
        witness!(0, "array_index_assign direct allocates nothing", {
            direct_assign(&dev, &mut target, &la, &base, &metas, &val, &val_layout, 0, RowMajor).unwrap()
        });

        let mut eb_target: Tensor<i32, _, IxD> = rt::arange((24, &dev)).into_shape([2, 3, 4]);
        let eb_empty = rt::asarray((Vec::<isize>::new(), &dev));
        let eb_value: Tensor<i32, _, IxD> = rt::zeros(([0, 4], &dev));
        witness!(0, "array_index_assign empty broadcast allocates nothing", {
            eb_target.array_index_assign((&eb_empty, [99]), &eb_value)
        });
        let eb_bad_value: Tensor<i32, _, IxD> = rt::zeros(([0, 3], &dev));
        witness!(0, "array_index_assign shape error allocates nothing", {
            eb_target.array_index_assign_f((&eb_empty, [99]), &eb_bad_value).unwrap_err()
        });
    }

    // index_put: host winner plan and async pair-table scratch are transient;
    // the direct call releases all device scratch, and empty/error paths do no work.
    {
        let mut target = rt::tensor_from_nested!([0i32, 1, 2, 3], &dev);
        let val = rt::tensor_from_nested!([10i32, 20, 30, 40], &dev);
        let la = target.layout().clone();
        let lv = val.layout().clone();
        witness!(0, "index_put direct duplicate winner plan allocates nothing", {
            direct_put(&dev, &mut target, &la, 0, &[2, 0, 2, 1], &val, &lv).unwrap()
        });
        assert_eq!(host_logical(&target), vec![20, 40, 30, 3]);

        let mut unique = rt::tensor_from_nested!([0i32, 1, 2], &dev);
        let unique_val = rt::tensor_from_nested!([7i32, 8], &dev);
        let la_u = unique.layout().clone();
        let lv_u = unique_val.layout().clone();
        witness!(0, "index_put direct unique allocates nothing", {
            direct_put(&dev, &mut unique, &la_u, 0, &[2, 0], &unique_val, &lv_u).unwrap()
        });
        assert_eq!(host_logical(&unique), vec![8, 1, 7]);

        let mut empty_target: Tensor<i32, _, IxD> = rt::zeros(([2, 2], &dev));
        let empty_sel: Tensor<i32, _, IxD> = rt::zeros(([0, 2], &dev));
        let la_e = empty_target.layout().clone();
        let lv_e = empty_sel.layout().clone();
        witness!(0, "index_put direct empty selection allocates nothing", {
            direct_put(&dev, &mut empty_target, &la_e, 0, &[], &empty_sel, &lv_e).unwrap()
        });

        let mut short_target: Tensor<i32, _, IxD> = rt::zeros(([2], &dev));
        let la_short = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let val_short = rt::tensor_from_nested!([[1i32, 2], [3, 4]], &dev);
        let lv_short = val_short.layout().clone();
        witness!(0, "index_put bounds error allocates nothing", {
            direct_put(&dev, &mut short_target, &la_short, 0, &[0, 1], &val_short, &lv_short).unwrap_err()
        });
    }

    // take_along_axis / put_along_axis: the whole index readback is host memory;
    // the resolved upload is transient, and empty/error paths allocate no device
    // buffer. The tensor-level take result owns exactly one output buffer.
    {
        let take_a = rt::tensor_from_nested!([[10i32, 20, 30], [40, 50, 60]], &dev);
        let take_idx = rt::tensor_from_nested!([[2isize, 0], [1, 1]], &dev);
        witness!(1, "take_along_axis tensor-level keeps one output buffer", take_a.take_along_axis(&take_idx, 1));

        let empty_take_a: Tensor<i32, _, IxD> = rt::zeros(([0, 3], &dev));
        let empty_take_idx = rt::tensor_from_nested!([[1isize, 0]], &dev);
        witness!(
            1,
            "take_along_axis empty output is one zero-length buffer",
            empty_take_a.take_along_axis(&empty_take_idx, 1)
        );
        let bad_take_idx = rt::tensor_from_nested!([[3isize, 0]], &dev);
        witness!(0, "take_along_axis index error allocates no device buffer", {
            empty_take_a.take_along_axis_f(&bad_take_idx, 1).unwrap_err()
        });

        let mut put_a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
        let put_idx = rt::tensor_from_nested!([[2isize, 0], [1, 1]], &dev);
        let put_vals = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &dev);
        witness!(0, "put_along_axis tensor-level allocates nothing", { put_a.put_along_axis(&put_idx, &put_vals, 1) });
        let mut empty_put_a: Tensor<i32, _, IxD> = rt::zeros(([2, 3], &dev));
        let empty_put_idx: Tensor<isize, _, IxD> = rt::zeros(([2, 0], &dev));
        let empty_put_vals: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
        witness!(0, "put_along_axis empty selection allocates nothing", {
            empty_put_a.put_along_axis(&empty_put_idx, &empty_put_vals, 1)
        });
        let put_bad_vals = rt::full(([2, 3], 1i32, &dev));
        witness!(0, "put_along_axis values error allocates nothing", {
            put_a.put_along_axis_f(&put_idx, &put_bad_vals, 1).unwrap_err()
        });

        let la_take = take_a.layout().clone();
        let lidx_take = take_idx.layout().clone();
        let take_resolved = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lc_take = Layout::<IxD>::new(vec![2, 2], vec![2, 1], 0).unwrap();
        let mut take_out = rt::asarray((vec![-1i32; 4], &dev));
        witness!(0, "take_along_axis direct releases all scratch", {
            direct_take(&dev, &mut take_out, &lc_take, &take_a, &la_take, &take_resolved, &lidx_take, 1).unwrap()
        });
        assert_eq!(host_logical(&take_out), vec![30, 10, 50, 50]);
        let lc_bad = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
        witness!(0, "take_along_axis direct shape error allocates nothing", {
            direct_take(&dev, &mut take_out, &lc_bad, &take_a, &la_take, &take_resolved, &lidx_take, 1).unwrap_err()
        });
        let empty_take_resolved = rt::tensor_from_nested!([[1usize, 0]], &dev);
        let la_empty_take = empty_take_a.layout().clone();
        let lidx_empty_take = empty_take_resolved.layout().clone();
        let lc_empty_take = Layout::<IxD>::new(vec![0, 2], vec![2, 1], 0).unwrap();
        let mut empty_take_out = rt::asarray((vec![-2i32; 2], &dev));
        witness!(0, "take_along_axis direct empty output allocates nothing", {
            direct_take(
                &dev,
                &mut empty_take_out,
                &lc_empty_take,
                &empty_take_a,
                &la_empty_take,
                &empty_take_resolved,
                &lidx_empty_take,
                1,
            )
            .unwrap()
        });
        assert_eq!(host_logical(&empty_take_out), vec![-2, -2]);

        let mut direct_put_a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
        let la_pa = direct_put_a.layout().clone();
        let idx_pa = rt::tensor_from_nested!([[2usize, 0], [1, 1]], &dev);
        let lidx_pa = idx_pa.layout().clone();
        let val_pa = rt::tensor_from_nested!([[10i32, 20], [30, 40]], &dev);
        let lv_pa = val_pa.layout().clone();
        witness!(0, "put_along_axis direct releases all scratch", {
            direct_put_axis(&dev, &mut direct_put_a, &la_pa, &idx_pa, &lidx_pa, &val_pa, &lv_pa, 1).unwrap()
        });
        assert_eq!(host_logical(&direct_put_a), vec![20, 1, 10, 3, 40, 5]);
        let mut empty_direct_a = rt::tensor_from_nested!([[0i32, 1, 2], [3, 4, 5]], &dev);
        let empty_direct_idx: Tensor<usize, _, IxD> = rt::zeros(([2, 0], &dev));
        let empty_direct_vals: Tensor<i32, _, IxD> = rt::zeros(([2, 0], &dev));
        let la_ea = empty_direct_a.layout().clone();
        let lidx_ea = empty_direct_idx.layout().clone();
        let lv_ea = empty_direct_vals.layout().clone();
        witness!(0, "put_along_axis direct empty selection allocates nothing", {
            direct_put_axis(
                &dev,
                &mut empty_direct_a,
                &la_ea,
                &empty_direct_idx,
                &lidx_ea,
                &empty_direct_vals,
                &lv_ea,
                1,
            )
            .unwrap()
        });
        let bad_direct_la = Layout::<IxD>::new(vec![2, 2], vec![0, 1], 0).unwrap();
        witness!(0, "put_along_axis direct destination error allocates nothing", {
            direct_put_axis(
                &dev,
                &mut empty_direct_a,
                &bad_direct_la,
                &empty_direct_idx,
                &lidx_ea,
                &empty_direct_vals,
                &lv_ea,
                1,
            )
            .unwrap_err()
        });
    }

    // Valid zero-count short-c calls and error paths are allocation-free as well.
    {
        // A false mask with a short nonempty canary c is valid (count == 0):
        // capacity is only required to be at least count * B, so the call
        // succeeds without writing or device allocation for every zero-count
        // mask shape and both device orders.
        for order in [RowMajor, ColMajor] {
            let mut d = DeviceCuda::new(0);
            d.set_default_order(order);
            let d = &d;
            let a_short = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], d);
            let m_false = rt::tensor_from_nested!([false, false, false], d);
            let m_zero: Tensor<bool, _> = rt::full(([0], false, d));
            let m_scalar = rt::full(([], false, d));

            let mut c_prefix = rt::asarray((vec![-5i32; 1], d));
            {
                let p = c_prefix.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
                witness!(0, "mask_select all-false short-c allocates nothing", {
                    d.mask_select(unsafe { &mut *p }, a_short.raw(), a_short.layout(), m_false.raw(), m_false.layout())
                        .unwrap()
                });
            }
            assert_eq!(host_logical(&c_prefix), vec![-5], "all-false short c untouched ({order:?})");

            let mut c_zero = rt::asarray((vec![-4i32; 1], d));
            {
                let p = c_zero.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
                witness!(0, "mask_select zero-size-mask short-c allocates nothing", {
                    d.mask_select(unsafe { &mut *p }, a_short.raw(), a_short.layout(), m_zero.raw(), m_zero.layout())
                        .unwrap()
                });
            }
            assert_eq!(host_logical(&c_zero), vec![-4], "zero-size mask short c untouched ({order:?})");

            let mut c_scalar = rt::asarray((vec![-6i32; 1], d));
            {
                let p = c_scalar.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
                witness!(0, "mask_select false-0d short-c allocates nothing", {
                    d.mask_select(
                        unsafe { &mut *p },
                        a_short.raw(),
                        a_short.layout(),
                        m_scalar.raw(),
                        m_scalar.layout(),
                    )
                    .unwrap()
                });
            }
            assert_eq!(host_logical(&c_scalar), vec![-6], "false 0-d short c untouched ({order:?})");
        }

        let lm = m_sel.layout().clone();
        witness!(0, "mask_select bounds error allocates nothing", {
            let bad_la = Layout::<IxD>::new(vec![3], vec![1], 100).unwrap();
            let mut c = rt::asarray((vec![-1i32; 3], &dev));
            let p = c.raw_mut() as *mut CudaBuffer<i32> as *mut CudaBuffer<MaybeUninit<i32>>;
            dev.mask_select(unsafe { &mut *p }, a_sel.raw(), &bad_la, m_sel.raw(), &lm).unwrap_err()
        });
        witness!(0, "nonzero_fill shape error allocates nothing", {
            let mut o = rt::asarray((vec![0usize; 3], &dev));
            let p = o.raw_mut() as *mut CudaBuffer<usize> as *mut CudaBuffer<MaybeUninit<usize>>;
            dev.nonzero_fill(&mut [unsafe { &mut *p }], a.raw(), a.layout()).unwrap_err()
        });
    }
}
