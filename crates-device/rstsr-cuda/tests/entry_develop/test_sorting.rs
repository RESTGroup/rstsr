//! Direct and end-to-end development tests for `sort`/`argsort` on CUDA and HIP.
//!
//! The public wrappers are exercised against the CPU oracle; direct device-trait calls cover
//! arbitrary valid raw layouts, complex dtypes, host validation order and error kinds, complex
//! value ordering, foreign streams with pending producers, and `alloc_trace` buffer counts. Shared
//! with HIP by symlink.

use crate::backend::dtype::{CudaDType, CudaSortCmp};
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

fn cpu_logical<T: Clone + Send + Sync + 'static>(t: &Tensor<T, DeviceCpuSerial, IxD>) -> Vec<T>
where
    DeviceCpuSerial: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    crate::host_nd(t)
}

fn is_layout_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_))
}

fn is_axis_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::AxisError { .. })
}

fn is_out_of_range(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::ValueOutOfRange(_))
}

fn is_unimplemented(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::UnImplemented(_))
}

fn axis_payload(err: &rt::Error) -> Option<(isize, usize)> {
    match &err.inner {
        rstsr_core::prelude_dev::RSTSRError::AxisError { axis, ndim } => Some((*axis, *ndim)),
        _ => None,
    }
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

/// Gather `raw` (row-major logical input) with axis-local `argsort` indices `idx` (output logical
/// order), reproducing the sorted values.
fn gather_from_raw<T: Clone>(raw: &[T], shape: &[usize], axis: usize, idx: &[usize]) -> Vec<T> {
    let coords = visit_coords(shape);
    let mut out = Vec::with_capacity(idx.len());
    for (lin, &pos) in idx.iter().enumerate() {
        let mut c = coords[lin].clone();
        assert!(pos < shape[axis], "argsort index {pos} out of range for axis size {}", shape[axis]);
        c[axis] = pos;
        let mut in_lin = 0usize;
        for (d, &dim) in shape.iter().enumerate() {
            in_lin = in_lin * dim + c[d];
        }
        out.push(raw[in_lin].clone());
    }
    out
}

/// Flat raw memory holding `logical` (row-major order) at the addresses an explicit layout names.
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

/// Direct `sort_axes` on a raw buffer/layout, wrapping the returned storage as a tensor.
fn direct_sort_raw<T>(
    dev: &DeviceCuda,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    axis: usize,
    descending: bool,
    stable: bool,
) -> Result<(Tensor<T, DeviceCuda, IxD>, Layout<IxD>)>
where
    T: CudaSortCmp + Clone + Send + Sync + 'static,
    DeviceCuda: OpSortAPI<T, IxD> + DeviceRawAPI<T, Raw = CudaBuffer<T>> + DeviceCreationAnyAPI<T> + DeviceAPI<T>,
{
    let (st, lo) = dev.sort_axes(a, la, axis, descending, stable)?;
    let out = Tensor::new_f(st, lo.clone())?;
    Ok((out, lo))
}

/// Direct `argsort_axes` on a raw buffer/layout, wrapping the returned storage as a tensor.
fn direct_argsort_raw<T>(
    dev: &DeviceCuda,
    a: &CudaBuffer<T>,
    la: &Layout<IxD>,
    axis: usize,
    descending: bool,
    stable: bool,
) -> Result<(Tensor<usize, DeviceCuda, IxD>, Layout<IxD>)>
where
    T: CudaSortCmp + Clone + Send + Sync + 'static,
    DeviceCuda: OpArgSortAPI<T, IxD>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceCreationAnyAPI<usize>
        + DeviceAPI<T>
        + DeviceAPI<usize>,
{
    let (st, lo) = dev.argsort_axes(a, la, axis, descending, stable)?;
    let out = Tensor::new_f(st, lo.clone())?;
    Ok((out, lo))
}

/// CPU direct sort oracle (covers complex and half dtypes, which the public wrapper declines or
/// only offers through the CPU trait).
fn cpu_sort_direct<T>(cpu: &DeviceCpuSerial, raw: Vec<T>, shape: &[usize], axis: usize, descending: bool) -> Vec<T>
where
    T: Clone + ExtSortCmp + Send + Sync + 'static,
    DeviceCpuSerial: OpSortAPI<T, IxD> + DeviceRawAPI<T, Raw = Vec<T>> + DeviceToCpuAPI<T>,
{
    let a = rt::asarray((raw, shape.to_vec(), cpu));
    let (st, lo) = cpu.sort_axes(a.raw(), a.layout(), axis, descending, false).unwrap();
    let out: Tensor<T, DeviceCpuSerial, IxD> = Tensor::new_f(st, lo).unwrap();
    crate::host_nd(&out)
}

/// CPU direct argsort oracle (covers complex and half dtypes).
fn cpu_argsort_direct<T>(
    cpu: &DeviceCpuSerial,
    raw: Vec<T>,
    shape: &[usize],
    axis: usize,
    descending: bool,
) -> Vec<usize>
where
    T: Clone + ExtSortCmp + Send + Sync + 'static,
    DeviceCpuSerial: OpArgSortAPI<T, IxD> + DeviceRawAPI<T, Raw = Vec<T>> + DeviceToCpuAPI<usize>,
{
    let a = rt::asarray((raw, shape.to_vec(), cpu));
    let (st, lo) = cpu.argsort_axes(a.raw(), a.layout(), axis, descending, false).unwrap();
    let out: Tensor<usize, DeviceCpuSerial, IxD> = Tensor::new_f(st, lo).unwrap();
    crate::host_nd(&out)
}

#[test]
fn sorting_smoke_public_wrappers() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let a = rt::tensor_from_nested!([[3_i32, 1, 2], [0, 5, 4]], &dev);
    assert_eq!(host_logical(&rt::sort(&a, 1)), vec![1, 2, 3, 0, 4, 5]);
    assert_eq!(host_logical(&rt::sort(&a, (1, true))), vec![3, 2, 1, 5, 4, 0]);
    assert_eq!(host_logical(&rt::argsort(&a, 1)), vec![1, 2, 0, 0, 2, 1]);
    assert_eq!(host_logical(&rt::argsort(&a, (1, true))), vec![0, 2, 1, 1, 2, 0]);
    assert_eq!(host_logical(&rt::sort(&a, 0)), vec![0, 1, 2, 3, 5, 4]);
    assert_eq!(host_logical(&rt::argsort(&a, 0)), vec![1, 0, 0, 0, 1, 1]);
    // `stable=false` is accepted and ignored; ties keep input order.
    let ties = rt::tensor_from_nested!([[2_i32, 1, 2, 1]], &dev);
    assert_eq!(host_logical(&rt::argsort(&ties, (1, false, false))), vec![1, 3, 0, 2]);
    assert_eq!(host_logical(&rt::sort(&ties, (1, false, false))), vec![1, 1, 2, 2]);
}

#[test]
fn sorting_short_and_long_tiers() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Short tier boundary: 512 uses the shared-memory tile; 513 adds the first merge pass.
    for n in [1usize, 2, 3, 31, 32, 33, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4096] {
        let raw: Vec<i64> = (0..n)
            .map(|x| {
                let x = x as i64;
                ((x * 97 + 13) % (n as i64 + 3)) - (n as i64 / 2)
            })
            .collect();
        let a = rt::asarray((raw.clone(), [n], &dev));
        let cpu = rt::asarray((raw.clone(), [n], &DeviceCpuSerial::default()));
        for desc in [false, true] {
            let got = host_logical(&rt::sort(&a, (0, desc)));
            let want = cpu_logical(&rt::sort(&cpu, (0, desc)));
            assert_eq!(got, want, "sort n={n} desc={desc}");
            let idx = host_logical(&rt::argsort(&a, (0, desc)));
            assert_eq!(idx, cpu_logical(&rt::argsort(&cpu, (0, desc))), "argsort n={n} desc={desc}");
            assert_eq!(gather_from_raw(&raw, &[n], 0, &idx), got, "gather n={n} desc={desc}");
        }
    }

    // Multiple lines, including long lines with a partial tail chunk and partial final merge.
    let rows = 7usize;
    let cols = 1030usize;
    let raw: Vec<i32> = (0..rows * cols).map(|x| ((x * 31 + 7) % 101) as i32 - 50).collect();
    let a = rt::asarray((raw.clone(), [rows, cols], &dev));
    let cpu = rt::asarray((raw.clone(), [rows, cols], &DeviceCpuSerial::default()));
    for desc in [false, true] {
        let got = host_logical(&rt::sort(&a, (1, desc)));
        assert_eq!(got, cpu_logical(&rt::sort(&cpu, (1, desc))), "multi-line sort desc={desc}");
        let idx = host_logical(&rt::argsort(&a, (1, desc)));
        assert_eq!(idx, cpu_logical(&rt::argsort(&cpu, (1, desc))), "multi-line argsort desc={desc}");
        assert_eq!(gather_from_raw(&raw, &[rows, cols], 1, &idx), got, "multi-line gather desc={desc}");
    }

    // Grid-stride: more lines than the 65535-block cap, each line length 2, both directions and
    // both ops against the CPU oracle.
    let n_lines = 65537usize;
    let raw: Vec<i32> = (0..n_lines * 2).map(|x| ((x * 13 + 5) % 17) as i32).collect();
    let a = rt::asarray((raw.clone(), [n_lines, 2], &dev));
    let ac = rt::asarray((raw.clone(), [n_lines, 2], &DeviceCpuSerial::default()));
    for desc in [false, true] {
        let got = host_logical(&rt::sort(&a, (1, desc)));
        assert_eq!(got, cpu_logical(&rt::sort(&ac, (1, desc))), "grid-stride sort desc={desc}");
        let idx = host_logical(&rt::argsort(&a, (1, desc)));
        assert_eq!(idx, cpu_logical(&rt::argsort(&ac, (1, desc))), "grid-stride argsort desc={desc}");
        assert_eq!(idx.len(), n_lines * 2);
        for (k, &i) in idx.iter().enumerate() {
            assert!(i < 2, "grid-stride index out of range at {k}: {i}");
        }
        assert_eq!(gather_from_raw(&raw, &[n_lines, 2], 1, &idx), got, "grid-stride gather desc={desc}");
    }
}

#[test]
fn sorting_direct_validation_and_errors() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // Snapshot every input before the first rejected call, so the no-write assertion below
    // covers every error path rather than only the calls that happen before the snapshot.
    let scalar: Tensor<i32, _, IxD> = rt::full(([], 1, &dev));
    let scalar_before = host_logical(&scalar);
    let a = rt::tensor_from_nested!([[1_i32, 2], [3, 4]], &dev);
    let a_before = host_logical(&a);
    let raw = rt::asarray((vec![0_i32, 1, 2, 3, 4, 5, 6, 7], &dev));
    let raw_before = host_logical(&raw);
    let scalar_buf = rt::asarray((vec![1_i32], &dev));
    let scalar_buf_before = host_logical(&scalar_buf);

    // Axis: 0-D and out-of-range; huge usize does not wrap to the last axis.
    let err = rt::sort_f(&scalar, 0).unwrap_err();
    assert!(is_axis_error(&err), "0-D sort axis: {err:?}");
    assert_eq!(axis_payload(&err), Some((0, 0)));
    let err = a.sort_f(2).unwrap_err();
    assert!(is_axis_error(&err), "out-of-range sort axis: {err:?}");
    assert_eq!(axis_payload(&err), Some((2, 2)));
    let err = a.argsort_f(-3).unwrap_err();
    assert!(is_axis_error(&err), "out-of-range argsort axis: {err:?}");
    assert_eq!(axis_payload(&err), Some((-3, 2)));

    // Direct axis saturates an unrepresentable usize rather than folding.
    let la = a.layout().clone();
    let err = dev.sort_axes(a.raw(), &la, usize::MAX, false, false).unwrap_err();
    assert!(is_axis_error(&err), "huge direct axis: {err:?}");
    assert_eq!(axis_payload(&err), Some((isize::MAX, 2)));
    let scalar_la = Layout::<IxD>::new(vec![], vec![], 0).unwrap();
    let err = dev.sort_axes(scalar_buf.raw(), &scalar_la, 0, false, false).unwrap_err();
    assert!(is_axis_error(&err), "direct 0-D sort axis: {err:?}");
    assert_eq!(axis_payload(&err), Some((0, 0)));
    let err = dev.argsort_axes(scalar_buf.raw(), &scalar_la, 0, false, false).unwrap_err();
    assert!(is_axis_error(&err), "direct 0-D argsort axis: {err:?}");
    assert_eq!(axis_payload(&err), Some((0, 0)));

    // Layout structure: overlapping strides are rejected for nonempty inputs.
    let overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1, 1], 0) };
    let err = dev.sort_axes(raw.raw(), &overlap, 1, false, false).unwrap_err();
    assert!(is_layout_error(&err), "overlap: {err:?}");
    let mismatch = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1], 0) };
    let err = dev.sort_axes(raw.raw(), &mismatch, 1, false, false).unwrap_err();
    assert!(is_layout_error(&err), "length mismatch: {err:?}");

    // Shape overflow (nonempty) is rejected before any unchecked size product.
    let huge = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2], vec![0, 0], 0) };
    let err = dev.sort_axes(raw.raw(), &huge, 0, false, false).unwrap_err();
    assert!(is_layout_error(&err), "shape overflow: {err:?}");

    // Empty inputs: huge dims plus zero dim are accepted, no panic, no launch.
    let empty_buf = rt::asarray((Vec::<i32>::new(), &dev));
    let huge_empty = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0) };
    let (st, lo) = dev.sort_axes(empty_buf.raw(), &huge_empty, 1, false, false).unwrap();
    assert_eq!(st.len(), 0);
    assert_eq!(lo.shape(), &vec![usize::MAX, 2, 0]);
    assert_eq!(lo.stride(), &vec![0, 0, 0]);
    assert_eq!(lo.offset(), 0);
    drop(st);
    let (st, lo) = dev.argsort_axes(empty_buf.raw(), &huge_empty, 1, false, false).unwrap();
    assert_eq!(st.len(), 0);
    assert_eq!(lo.shape(), &vec![usize::MAX, 2, 0]);
    drop(st);

    // Structural shape/stride length is checked before offset; offset is always checked, even
    // for empty inputs; bounds and overlap are skipped when empty.
    let bad_len_empty = unsafe { Layout::<IxD>::new_unchecked(vec![2, 0], vec![1], 1) };
    let err = dev.sort_axes(empty_buf.raw(), &bad_len_empty, 1, false, false).unwrap_err();
    assert!(is_layout_error(&err), "empty shape/stride length: {err:?}");
    let bad_off = unsafe { Layout::<IxD>::new_unchecked(vec![2, 0], vec![0, 0], 1) };
    let err = dev.sort_axes(empty_buf.raw(), &bad_off, 1, false, false).unwrap_err();
    assert!(is_layout_error(&err), "empty offset: {err:?}");
    let empty_ok = unsafe { Layout::<IxD>::new_unchecked(vec![2, 0], vec![1, 1], 0) };
    let (st, _) = dev.sort_axes(empty_buf.raw(), &empty_ok, 1, false, false).unwrap();
    assert_eq!(st.len(), 0);

    // Nonempty bounds: short buffer, negative-stride underflow, offset past end.
    let la_short = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
    let short_buf = rt::asarray((vec![0_i32; 5], &dev));
    let err = dev.sort_axes(short_buf.raw(), &la_short, 1, false, false).unwrap_err();
    assert!(is_layout_error(&err), "short input: {err:?}");
    let la_neg = unsafe { Layout::<IxD>::new_unchecked(vec![2], vec![-1], 0) };
    let err = dev.sort_axes(raw.raw(), &la_neg, 0, false, false).unwrap_err();
    assert!(is_out_of_range(&err), "negative range: {err:?}");
    let la_off = Layout::<IxD>::new(vec![2], vec![1], 9).unwrap();
    let err = dev.sort_axes(raw.raw(), &la_off, 0, false, false).unwrap_err();
    assert!(is_layout_error(&err), "offset past end: {err:?}");
    let la_bounds = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 2).unwrap();
    let err = dev.sort_axes(short_buf.raw(), &la_bounds, 1, false, false).unwrap_err();
    assert!(is_layout_error(&err), "upper bound: {err:?}");
    let err = dev.argsort_axes(short_buf.raw(), &la_bounds, 1, false, false).unwrap_err();
    assert!(is_layout_error(&err), "argsort upper bound: {err:?}");

    // No failed call modified any input buffer, including the directly supplied raw buffers.
    assert_eq!(host_logical(&scalar), scalar_before, "0-D input changed by a rejected call");
    assert_eq!(host_logical(&a), a_before, "axis-error input changed by a rejected call");
    assert_eq!(host_logical(&raw), raw_before, "direct-call input changed by a rejected call");
    assert_eq!(host_logical(&scalar_buf), scalar_buf_before, "0-D direct-call input changed");
}

#[test]
fn sorting_direct_empty_matrix_and_layouts() {
    require_device!();
    // Every zero-size shape/axis family, on both default orders: direct and wrapper, both ops,
    // both directions, and both `stable` values.
    type EmptyCase = (Vec<usize>, Vec<usize>);
    let cases: Vec<EmptyCase> = vec![
        (vec![0], vec![0]),
        (vec![0, 3], vec![0, 1]),
        (vec![3, 0], vec![0, 1]),
        (vec![2, 0], vec![0, 1]),
        (vec![0, 0], vec![0, 1]),
        (vec![0, 3, 2], vec![0, 1, 2]),
        (vec![3, 0, 4], vec![0, 1, 2]),
        (vec![2, 0, 3], vec![0, 1, 2]),
    ];
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        for (shape, axes) in &cases {
            let n: usize = shape.iter().product();
            assert_eq!(n, 0);
            let raw = rt::asarray((Vec::<i32>::new(), &dev));
            let la = Layout::<IxD>::new(shape.clone(), vec![0; shape.len()], 0).unwrap();
            let expected_strides = vec![0isize; shape.len()];
            for &axis in axes {
                for (desc, stable) in [(false, false), (true, true)] {
                    let (st, lo) = dev.sort_axes(raw.raw(), &la, axis, desc, stable).unwrap();
                    assert_eq!(st.len(), 0);
                    assert_eq!(lo.shape(), shape);
                    assert_eq!(lo.stride(), &expected_strides);
                    assert_eq!(lo.offset(), 0);
                    let (st_i, lo_i) = dev.argsort_axes(raw.raw(), &la, axis, desc, stable).unwrap();
                    assert_eq!(st_i.len(), 0);
                    assert_eq!(lo_i.shape(), shape);
                    assert_eq!(lo_i.stride(), &expected_strides);
                    assert_eq!(lo_i.offset(), 0);

                    // Wrapper empty path: same layout, no values, and the default-order
                    // contiguity flag.
                    let t: Tensor<i32, _, IxD> = rt::zeros((shape.clone(), &dev));
                    let out = t.sort_f(axis as isize).unwrap();
                    assert_eq!(out.shape(), shape);
                    assert_eq!(out.layout().stride(), &expected_strides);
                    assert_eq!(out.layout().offset(), 0);
                    assert_eq!(host_logical(&out).len(), 0);
                    if order == RowMajor {
                        assert!(out.c_contig());
                    } else {
                        assert!(out.f_contig());
                    }
                    let idx = t.argsort_f(axis as isize).unwrap();
                    assert_eq!(idx.shape(), shape);
                    assert_eq!(idx.layout().stride(), &expected_strides);
                    assert_eq!(idx.layout().offset(), 0);
                    assert_eq!(host_logical(&idx).len(), 0);
                    if order == RowMajor {
                        assert!(idx.c_contig());
                    } else {
                        assert!(idx.f_contig());
                    }
                }
            }
        }
    }
}

#[test]
fn sorting_direct_complex_parity() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();

    // Ascending and descending, including NaN-bearing values (value class after finite, then
    // position order) and ties in real/imaginary parts.
    let vals: Vec<c64> = vec![
        Complex::new(2.0, 1.0),
        Complex::new(1.0, 3.0),
        Complex::new(1.0, 1.0),
        Complex::new(f64::NAN, 0.0),
        Complex::new(1.0, f64::NAN),
        Complex::new(2.0, f64::NAN),
        Complex::new(f64::NAN, f64::NAN),
        Complex::new(1.0, 1.0),
        Complex::new(-1.0, 2.0),
        Complex::new(1.0, f64::NAN),
    ];
    let shape = [2usize, 5];
    let a = rt::asarray((vals.clone(), shape, &dev));
    let la = a.layout().clone();
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, vals.clone(), &shape, 1, desc);
        let want_idx = cpu_argsort_direct(&cpu, vals.clone(), &shape, 1, desc);
        let (got, lo) = direct_sort_raw(&dev, a.raw(), &la, 1, desc, false).unwrap();
        assert!(lo.c_contig());
        let got_v = host_logical(&got);
        let got_bits: Vec<(u64, u64)> = got_v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        let want_bits: Vec<(u64, u64)> = want.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        assert_eq!(got_bits, want_bits, "complex sort desc={desc}");
        let (idx, _) = direct_argsort_raw(&dev, a.raw(), &la, 1, desc, false).unwrap();
        assert_eq!(host_logical(&idx), want_idx, "complex argsort desc={desc}");
    }

    // c32 too (float NaN payloads preserved bit-for-bit).
    let vals32: Vec<c32> = vec![
        Complex::new(1.0f32, 2.0),
        Complex::new(f32::NAN, 0.0),
        Complex::new(1.0, f32::NAN),
        Complex::new(0.5, -1.0),
        Complex::new(1.0, 2.0),
        Complex::new(-0.0, 0.0),
    ];
    let a32 = rt::asarray((vals32.clone(), [2usize, 3], &dev));
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, vals32.clone(), &[2, 3], 1, desc);
        let want_idx = cpu_argsort_direct(&cpu, vals32.clone(), &[2, 3], 1, desc);
        let (got, _) = direct_sort_raw(&dev, a32.raw(), a32.layout(), 1, desc, false).unwrap();
        let got_v = host_logical(&got);
        let got_bits: Vec<(u32, u32)> = got_v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        let want_bits: Vec<(u32, u32)> = want.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        assert_eq!(got_bits, want_bits, "c32 sort desc={desc}");
        let (idx, _) = direct_argsort_raw(&dev, a32.raw(), a32.layout(), 1, desc, false).unwrap();
        assert_eq!(host_logical(&idx), want_idx, "c32 argsort desc={desc}");
    }

    // Infinities, signed zeros and NaN payloads; row 0 begins `(NaN, 0)` then `(1, NaN)` so an
    // ascending part-wise order differs from position-only order, while descending keeps
    // NaN-bearing values in position order. Row 1 has a finite real/NaN imag, both-NaN and
    // real-NaN/NaN pairs.
    let c64_bits: Vec<c64> = vec![
        Complex::new(f64::from_bits(0x7ff8_0000_0000_0001), 0.0),
        Complex::new(1.0, f64::from_bits(0xfff8_0000_0000_0002)),
        Complex::new(f64::INFINITY, 0.0),
        Complex::new(f64::NEG_INFINITY, 0.0),
        Complex::new(0.0, 0.0),
        Complex::new(-0.0, 0.0),
        Complex::new(f64::from_bits(0x7ff8_0000_0000_0003), 0.0),
        Complex::new(2.0, 1.0),
        Complex::new(1.0, 3.0),
        Complex::new(1.0, f64::NEG_INFINITY),
        Complex::new(1.0, f64::INFINITY),
        Complex::new(f64::NAN, f64::NAN),
        Complex::new(2.0, f64::NAN),
        Complex::new(1.0, 1.0),
        Complex::new(-1.0, 2.0),
        Complex::new(f64::NAN, 1.0),
    ];
    let a64_bits = rt::asarray((c64_bits.clone(), [2usize, 8], &dev));
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, c64_bits.clone(), &[2, 8], 1, desc);
        let want_idx = cpu_argsort_direct(&cpu, c64_bits.clone(), &[2, 8], 1, desc);
        let (got, _) = direct_sort_raw(&dev, a64_bits.raw(), a64_bits.layout(), 1, desc, false).unwrap();
        let got_v = host_logical(&got);
        let got_bits: Vec<(u64, u64)> = got_v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        let want_bits: Vec<(u64, u64)> = want.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        assert_eq!(got_bits, want_bits, "c64 special-bits sort desc={desc}");
        let (idx, _) = direct_argsort_raw(&dev, a64_bits.raw(), a64_bits.layout(), 1, desc, false).unwrap();
        assert_eq!(host_logical(&idx), want_idx, "c64 special-bits argsort desc={desc}");
    }
    // Distinguishing checks independent of the CPU oracle: ascending puts `(1, NaN)` (pos 1)
    // before `(NaN, 0)` (pos 0); descending keeps NaN-bearing values in position order.
    let (order_asc_t, _) = direct_argsort_raw(&dev, a64_bits.raw(), a64_bits.layout(), 1, false, false).unwrap();
    let order_asc = host_logical(&order_asc_t);
    assert_eq!(order_asc, vec![3, 4, 5, 7, 2, 1, 0, 6, 6, 1, 5, 0, 2, 4, 7, 3]);
    let (order_desc_t, _) = direct_argsort_raw(&dev, a64_bits.raw(), a64_bits.layout(), 1, true, false).unwrap();
    let order_desc = host_logical(&order_desc_t);
    assert_eq!(order_desc, vec![2, 7, 4, 5, 3, 0, 1, 6, 2, 0, 5, 1, 6, 3, 4, 7]);

    let c32_bits: Vec<c32> = vec![
        Complex::new(f32::from_bits(0x7fc0_0001), 0.0),
        Complex::new(1.0, f32::from_bits(0xffc0_0002)),
        Complex::new(f32::INFINITY, 0.0),
        Complex::new(f32::NEG_INFINITY, 0.0),
        Complex::new(0.0, 0.0),
        Complex::new(-0.0, 0.0),
        Complex::new(2.0, 1.0),
        Complex::new(1.0, f32::NAN),
        Complex::new(f32::NAN, f32::NAN),
        Complex::new(-1.0, 2.0),
        Complex::new(1.0, 3.0),
        Complex::new(f32::NAN, 1.0),
    ];
    let a32_bits = rt::asarray((c32_bits.clone(), [2usize, 6], &dev));
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, c32_bits.clone(), &[2, 6], 1, desc);
        let want_idx = cpu_argsort_direct(&cpu, c32_bits.clone(), &[2, 6], 1, desc);
        let (got, _) = direct_sort_raw(&dev, a32_bits.raw(), a32_bits.layout(), 1, desc, false).unwrap();
        let got_v = host_logical(&got);
        let got_bits: Vec<(u32, u32)> = got_v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        let want_bits: Vec<(u32, u32)> = want.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        assert_eq!(got_bits, want_bits, "c32 special-bits sort desc={desc}");
        let (idx, _) = direct_argsort_raw(&dev, a32_bits.raw(), a32_bits.layout(), 1, desc, false).unwrap();
        assert_eq!(host_logical(&idx), want_idx, "c32 special-bits argsort desc={desc}");
    }

    // Public wrappers keep declining complex.
    assert!(is_unimplemented(&a.sort_f(1).unwrap_err()));
    assert!(is_unimplemented(&a.argsort_f(1).unwrap_err()));
}

#[test]
fn sorting_direct_layouts_and_ties() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // 2D input with offset 2, logical [[5, 2, 5], [1, 5, 2]]:
    // raw memory has canaries before/after; layout [2, 3] strides [4, 1] offset 2.
    let shape = [2usize, 3];
    let strides = [4isize, 1];
    let offset = 2usize;
    let logical = vec![5_i32, 2, 5, 1, 5, 2];
    let raw = memory_with_layout(&logical, &shape, &strides, offset, -99_i32);
    let buf = rt::asarray((raw, &dev));
    let la = Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), offset).unwrap();
    for desc in [false, true] {
        let (out, lo) = direct_sort_raw(&dev, buf.raw(), &la, 1, desc, false).unwrap();
        assert!(lo.c_contig());
        assert_eq!(lo.shape(), &shape);
        assert_eq!(lo.offset(), 0);
        let want = if desc { vec![5, 5, 2, 5, 2, 1] } else { vec![2, 5, 5, 1, 2, 5] };
        assert_eq!(host_logical(&out), want, "offset/gapped sort desc={desc}");
        let (idx, loidx) = direct_argsort_raw(&dev, buf.raw(), &la, 1, desc, false).unwrap();
        assert!(loidx.c_contig());
        let want_idx = if desc { vec![0, 2, 1, 1, 2, 0] } else { vec![1, 0, 2, 0, 2, 1] };
        assert_eq!(host_logical(&idx), want_idx, "offset/gapped argsort desc={desc}");
    }

    // Transposed short layout: shape [2, 3] strides [1, 2] (column-major storage), sorted along
    // axis 1; the sorted axis has stride 2 and the rest axis stride 1.
    let shape = [2usize, 3];
    let strides = [1isize, 2];
    let logical = vec![5_i32, 2, 5, 1, 5, 2];
    let raw = memory_with_layout(&logical, &shape, &strides, 0, -55_i32);
    let buf = rt::asarray((raw, &dev));
    let la = Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), 0).unwrap();
    for desc in [false, true] {
        let (out, lo) = direct_sort_raw(&dev, buf.raw(), &la, 1, desc, false).unwrap();
        assert!(lo.c_contig());
        assert_eq!(lo.shape(), &shape);
        let want = if desc { vec![5, 5, 2, 5, 2, 1] } else { vec![2, 5, 5, 1, 2, 5] };
        assert_eq!(host_logical(&out), want, "transposed short sort desc={desc}");
        let (idx, loidx) = direct_argsort_raw(&dev, buf.raw(), &la, 1, desc, false).unwrap();
        assert!(loidx.c_contig());
        let want_idx = if desc { vec![0, 2, 1, 1, 2, 0] } else { vec![1, 0, 2, 0, 2, 1] };
        assert_eq!(host_logical(&idx), want_idx, "transposed short argsort desc={desc}");
    }

    // Negative stride along the sorted axis: flip of [[5, 2, 5], [1, 5, 2]], with canaries.
    let shape = [2usize, 3];
    let strides = [3isize, -1];
    let offset = 2usize;
    let logical = vec![5_i32, 2, 5, 1, 5, 2];
    let raw = memory_with_layout(&logical, &shape, &strides, offset, -77_i32);
    let buf = rt::asarray((raw, &dev));
    let la = Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), offset).unwrap();
    let (out, _) = direct_sort_raw(&dev, buf.raw(), &la, 1, false, false).unwrap();
    assert_eq!(host_logical(&out), vec![2, 5, 5, 1, 2, 5]);
    let (idx, _) = direct_argsort_raw(&dev, buf.raw(), &la, 1, false, false).unwrap();
    assert_eq!(host_logical(&idx), vec![1, 0, 2, 0, 2, 1]);
    let (out_d, _) = direct_sort_raw(&dev, buf.raw(), &la, 1, true, false).unwrap();
    assert_eq!(host_logical(&out_d), vec![5, 5, 2, 5, 2, 1]);

    // Stride-0 broadcast along the sorted axis (all equal -> first-seen order) and along the rest
    // axes (every line is the same row).
    let row = rt::tensor_from_nested!([3_i32, 1, 2], &dev);
    let bc_row = rt::broadcast_to(&row, vec![3, 3]);
    let idx = host_logical(&rt::argsort(&bc_row, 1));
    assert_eq!(idx, [1, 2, 0, 1, 2, 0, 1, 2, 0]);
    let base_axis = rt::tensor_from_nested!([[7_i32], [4], [7], [4]], &dev);
    let bc_axis = rt::broadcast_to(&base_axis, vec![4, 3]);
    let idx_axis = host_logical(&rt::argsort(&bc_axis, 0));
    // each column is [7, 4, 7, 4] (stride 0 along the 3 rest positions): the two 4s keep
    // positions 1,3 ascending and the two 7s positions 0,2 ascending.
    assert_eq!(idx_axis, vec![1, 1, 1, 3, 3, 3, 0, 0, 0, 2, 2, 2]);
    let sorted_axis = host_logical(&rt::sort(&bc_axis, 0));
    assert_eq!(sorted_axis, vec![4, 4, 4, 4, 4, 4, 7, 7, 7, 7, 7, 7]);
}

#[test]
fn sorting_rank1_rank3_and_all_axes() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();

    // Rank 1: both directions, output layout and values.
    let a1 = rt::asarray((vec![4_i32, 1, 3, 1, 2], &dev));
    for desc in [false, true] {
        assert_eq!(
            host_logical(&rt::sort(&a1, (0, desc))),
            cpu_logical(&rt::sort(rt::asarray((vec![4_i32, 1, 3, 1, 2], &cpu)), (0, desc)))
        );
        assert_eq!(
            host_logical(&rt::argsort(&a1, (0, desc))),
            cpu_logical(&rt::argsort(rt::asarray((vec![4_i32, 1, 3, 1, 2], &cpu)), (0, desc)))
        );
    }

    // Rank 3, all axes and both default orders.
    let raw: Vec<i32> = (0..24).map(|x| (x * 5 + 2) % 7).collect();
    for order in [RowMajor, ColMajor] {
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        let mut c = DeviceCpuSerial::default();
        c.set_default_order(order);
        let a = rt::asarray((raw.clone(), [2, 3, 4], &d));
        let ac = rt::asarray((raw.clone(), [2, 3, 4], &c));
        for axis in [0isize, 1, 2, -1, -2, -3] {
            for desc in [false, true] {
                let out = rt::sort(&a, (axis, desc));
                assert_eq!(
                    host_logical(&out),
                    cpu_logical(&rt::sort(&ac, (axis, desc))),
                    "rank3 axis={axis} desc={desc} order={order:?}"
                );
                if order == RowMajor {
                    assert!(out.c_contig());
                } else {
                    assert!(out.f_contig());
                }
                let idx = rt::argsort(&a, (axis, desc));
                assert_eq!(host_logical(&idx), cpu_logical(&rt::argsort(&ac, (axis, desc))));
                if order == RowMajor {
                    assert!(idx.c_contig());
                } else {
                    assert!(idx.f_contig());
                }
            }
        }
    }
}

/// Bitwise oracle check for one float dtype: sort output bits and argsort indices must match the
/// CPU direct trait in both directions; `raw` is in row-major logical order.
fn check_special_bits<T>(
    dev: &DeviceCuda,
    cpu: &DeviceCpuSerial,
    raw: &[T],
    shape: &[usize],
    axis: usize,
    bits: impl Fn(&T) -> u64,
) where
    T: CudaSortCmp + ExtSortCmp + Clone + Send + Sync + 'static,
    DeviceCuda: OpSortAPI<T, IxD>
        + OpArgSortAPI<T, IxD>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceAPI<T>
        + DeviceAPI<usize>,
    DeviceCpuSerial: OpSortAPI<T, IxD>
        + OpArgSortAPI<T, IxD>
        + DeviceRawAPI<T, Raw = Vec<T>>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>,
{
    for desc in [false, true] {
        let want = cpu_sort_direct(cpu, raw.to_vec(), shape, axis, desc);
        let a = rt::asarray((raw.to_vec(), shape.to_vec(), dev));
        let la = a.layout().clone();
        let (got, _) = direct_sort_raw(dev, a.raw(), &la, axis, desc, false).unwrap();
        let got_b: Vec<u64> = host_logical(&got).iter().map(&bits).collect();
        let want_b: Vec<u64> = want.iter().map(&bits).collect();
        assert_eq!(got_b, want_b, "sort bits desc={desc} shape={shape:?}");
        let want_idx = cpu_argsort_direct(cpu, raw.to_vec(), shape, axis, desc);
        let (idx, _) = direct_argsort_raw(dev, a.raw(), &la, axis, desc, false).unwrap();
        let idx_v = host_logical(&idx);
        assert_eq!(idx_v, want_idx, "argsort desc={desc} shape={shape:?}");
        let gathered_b: Vec<u64> = gather_from_raw(raw, shape, axis, &idx_v).iter().map(&bits).collect();
        assert_eq!(gathered_b, got_b, "gather reproduces sort desc={desc} shape={shape:?}");
    }
}

#[test]
fn sorting_dtype_sweep_vs_cpu() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();

    macro_rules! check_public {
        ($ty:ty, $raw:expr) => {{
            let raw: Vec<$ty> = $raw;
            let a = rt::asarray((raw.clone(), [4usize, 5], &dev));
            let ac = rt::asarray((raw.clone(), [4usize, 5], &cpu));
            for desc in [false, true] {
                let sorted = host_logical(&rt::sort(&a, (1, desc)));
                let want = cpu_logical(&rt::sort(&ac, (1, desc)));
                assert_eq!(sorted, want, "sort {} desc={desc}", stringify!($ty));
                let idx = host_logical(&rt::argsort(&a, (1, desc)));
                let want_idx = cpu_logical(&rt::argsort(&ac, (1, desc)));
                assert_eq!(idx, want_idx, "argsort {} desc={desc}", stringify!($ty));
                for (k, &j) in idx.iter().enumerate() {
                    let r = k / 5;
                    assert!(j < 5, "index out of range {} k={k}", stringify!($ty));
                    assert_eq!(raw[r * 5 + j], sorted[k], "gather {} k={k}", stringify!($ty));
                }
            }
        }};
    }

    check_public!(bool, (0..20).map(|x| x % 3 == 0).collect());
    check_public!(i8, (0..20).map(|x| ((x * 7 + 3) % 11) as i8 - 5).collect());
    check_public!(i16, (0..20).map(|x| ((x * 7 + 3) % 11) as i16 - 5).collect());
    check_public!(i32, (0..20).map(|x| (x * 7 + 3) % 11 - 5).collect());
    check_public!(i64, (0..20).map(|x| ((x * 7 + 3) % 11) as i64 - 5).collect());
    check_public!(isize, (0..20).map(|x| ((x * 7 + 3) % 11) as isize - 5).collect());
    check_public!(u8, (0..20).map(|x| ((x * 7 + 3) % 11) as u8 * 3).collect());
    check_public!(u16, (0..20).map(|x| ((x * 7 + 3) % 11) as u16 * 3).collect());
    check_public!(u32, (0..20).map(|x| ((x * 7 + 3) % 11) as u32 * 3).collect());
    check_public!(u64, (0..20).map(|x| ((x * 7 + 3) % 11) as u64 * 3).collect());
    check_public!(usize, (0..20).map(|x| ((x * 7 + 3) % 11) as usize * 3).collect());
    check_public!(f32, (0..20).map(|x| ((x * 7 + 3) % 11) as f32 - 5.5).collect());
    check_public!(f64, (0..20).map(|x| ((x * 7 + 3) % 11) as f64 - 5.5).collect());
    check_public!(f16, (0..20).map(|x| f16::from_f32(((x * 7 + 3) % 11) as f32 - 5.5)).collect());
    check_public!(bf16, (0..20).map(|x| bf16::from_f32(((x * 7 + 3) % 11) as f32 - 5.5)).collect());

    // Complex: direct device traits vs direct CPU traits (public wrappers decline).
    let raw32: Vec<c32> =
        (0..20).map(|x| Complex::new(((x * 7 + 3) % 11) as f32 - 5.0, ((x * 5 + 1) % 7) as f32 - 3.0)).collect();
    let a32 = rt::asarray((raw32.clone(), [4usize, 5], &dev));
    let la32 = a32.layout().clone();
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, raw32.clone(), &[4, 5], 1, desc);
        let (got, _) = direct_sort_raw(&dev, a32.raw(), &la32, 1, desc, false).unwrap();
        let got_v = host_logical(&got);
        assert_eq!(got_v, want, "c32 sort desc={desc}");
        let want_idx = cpu_argsort_direct(&cpu, raw32.clone(), &[4, 5], 1, desc);
        let (idx, _) = direct_argsort_raw(&dev, a32.raw(), &la32, 1, desc, false).unwrap();
        let idx_v = host_logical(&idx);
        assert_eq!(idx_v, want_idx, "c32 argsort desc={desc}");
        for (k, &j) in idx_v.iter().enumerate() {
            let r = k / 5;
            assert_eq!(raw32[r * 5 + j], got_v[k], "c32 gather k={k}");
        }
    }
    let raw64: Vec<c64> =
        (0..20).map(|x| Complex::new(((x * 7 + 3) % 11) as f64 - 5.0, ((x * 5 + 1) % 7) as f64 - 3.0)).collect();
    let a64 = rt::asarray((raw64.clone(), [4usize, 5], &dev));
    let la64 = a64.layout().clone();
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, raw64.clone(), &[4, 5], 1, desc);
        let (got, _) = direct_sort_raw(&dev, a64.raw(), &la64, 1, desc, false).unwrap();
        let got_v = host_logical(&got);
        assert_eq!(got_v, want, "c64 sort desc={desc}");
        let want_idx = cpu_argsort_direct(&cpu, raw64.clone(), &[4, 5], 1, desc);
        let (idx, _) = direct_argsort_raw(&dev, a64.raw(), &la64, 1, desc, false).unwrap();
        let idx_v = host_logical(&idx);
        assert_eq!(idx_v, want_idx, "c64 argsort desc={desc}");
        for (k, &j) in idx_v.iter().enumerate() {
            let r = k / 5;
            assert_eq!(raw64[r * 5 + j], got_v[k], "c64 gather k={k}");
        }
    }

    // Aliases with identical C names produce identical keys and values.
    let vals_i: Vec<i64> = (0..20).map(|x| ((x * 7 + 3) % 11) as i64 - 5).collect();
    let vals_is: Vec<isize> = vals_i.iter().map(|&x| x as isize).collect();
    let ai = rt::asarray((vals_i, [4usize, 5], &dev));
    let ais = rt::asarray((vals_is, [4usize, 5], &dev));
    for desc in [false, true] {
        let vi = host_logical(&rt::sort(&ai, (1, desc)));
        let vis: Vec<i64> = host_logical(&rt::sort(&ais, (1, desc))).into_iter().map(|x| x as i64).collect();
        assert_eq!(vi, vis);
        assert_eq!(host_logical(&rt::argsort(&ai, (1, desc))), host_logical(&rt::argsort(&ais, (1, desc))));
    }
    let vals_u: Vec<u64> = (0..20).map(|x| ((x * 7 + 3) % 11) as u64 * 3).collect();
    let vals_us: Vec<usize> = vals_u.iter().map(|&x| x as usize).collect();
    let au = rt::asarray((vals_u, [4usize, 5], &dev));
    let aus = rt::asarray((vals_us, [4usize, 5], &dev));
    for desc in [false, true] {
        let vu = host_logical(&rt::sort(&au, (1, desc)));
        let vus: Vec<u64> = host_logical(&rt::sort(&aus, (1, desc))).into_iter().map(|x| x as u64).collect();
        assert_eq!(vu, vus);
        assert_eq!(host_logical(&rt::argsort(&au, (1, desc))), host_logical(&rt::argsort(&aus, (1, desc))));
    }
}

#[test]
fn sorting_special_values() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();

    // f32: qNaN payloads/signs, ±0, ±inf, min subnormals; repeated to length 520 to cross into
    // the long merge tier with NaNs and ties.
    let raw32: Vec<f32> = vec![
        f32::from_bits(0x7fc0_0001),
        1.0,
        f32::from_bits(0xffc0_0002),
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x8000_0001),
        1.0,
        f32::from_bits(0x7fc0_0001),
    ];
    check_special_bits(&dev, &cpu, &raw32, &[raw32.len()], 0, |x| x.to_bits() as u64);
    let long32: Vec<f32> = (0..520).map(|i| raw32[i % raw32.len()]).collect();
    check_special_bits(&dev, &cpu, &long32, &[520], 0, |x| x.to_bits() as u64);

    // f64: qNaN payloads/signs, ±0, ±inf, min subnormals; also long tier.
    let raw64: Vec<f64> = vec![
        f64::from_bits(0x7ff8_0000_0000_0001),
        1.0,
        f64::from_bits(0xfff8_0000_0000_0002),
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x0000_0000_0000_0001),
        f64::from_bits(0x8000_0000_0000_0001),
        1.0,
        f64::from_bits(0x7ff8_0000_0000_0001),
    ];
    check_special_bits(&dev, &cpu, &raw64, &[raw64.len()], 0, |x| x.to_bits());
    let long64: Vec<f64> = (0..520).map(|i| raw64[i % raw64.len()]).collect();
    check_special_bits(&dev, &cpu, &long64, &[520], 0, |x| x.to_bits());

    // f16 and bf16: subnormals (positive/negative), max finite, ±inf, qNaN payloads/signs, ±0.
    let raw16: Vec<f16> =
        [0x0001u16, 0x8001, 0x03ff, 0x7bff, 0x7c00, 0xfc00, 0x7e01, 0xfe02, 0x0000, 0x8000, 0x3c00, 0x7e01]
            .iter()
            .map(|&b| f16::from_bits(b))
            .collect();
    check_special_bits(&dev, &cpu, &raw16, &[raw16.len()], 0, |x| x.to_bits() as u64);
    let long16: Vec<f16> = (0..520).map(|i| raw16[i % raw16.len()]).collect();
    check_special_bits(&dev, &cpu, &long16, &[520], 0, |x| x.to_bits() as u64);

    let rawbf: Vec<bf16> =
        [0x0001u16, 0x8001, 0x007f, 0x7f7f, 0x7f80, 0xff80, 0x7fc1, 0xffc2, 0x0000, 0x8000, 0x3f80, 0x7fc1]
            .iter()
            .map(|&b| bf16::from_bits(b))
            .collect();
    check_special_bits(&dev, &cpu, &rawbf, &[rawbf.len()], 0, |x| x.to_bits() as u64);
    let longbf: Vec<bf16> = (0..520).map(|i| rawbf[i % rawbf.len()]).collect();
    check_special_bits(&dev, &cpu, &longbf, &[520], 0, |x| x.to_bits() as u64);

    // Integer extrema (signed/unsigned full width) and bool.
    macro_rules! check_eq {
        ($ty:ty, $raw:expr) => {{
            let raw: Vec<$ty> = $raw;
            let n = raw.len();
            let a = rt::asarray((raw.clone(), [n], &dev));
            let ac = rt::asarray((raw, [n], &cpu));
            for desc in [false, true] {
                assert_eq!(
                    host_logical(&rt::sort(&a, (0, desc))),
                    cpu_logical(&rt::sort(&ac, (0, desc))),
                    "sort {} desc={desc}",
                    stringify!($ty)
                );
                assert_eq!(
                    host_logical(&rt::argsort(&a, (0, desc))),
                    cpu_logical(&rt::argsort(&ac, (0, desc))),
                    "argsort {} desc={desc}",
                    stringify!($ty)
                );
            }
        }};
    }
    check_eq!(bool, vec![true, false, true, false, false, true]);
    check_eq!(i8, vec![i8::MIN, 0, i8::MAX, -1, 1, i8::MIN, i8::MAX]);
    check_eq!(i16, vec![i16::MIN, 0, i16::MAX, -1, 1, i16::MIN, i16::MAX]);
    check_eq!(i32, vec![i32::MIN, 0, i32::MAX, -1, 1, i32::MIN, i32::MAX]);
    check_eq!(i64, vec![i64::MIN, 0, i64::MAX, -1, 1, i64::MIN, i64::MAX]);
    check_eq!(isize, vec![isize::MIN, 0, isize::MAX, -1, 1, isize::MIN, isize::MAX]);
    check_eq!(u8, vec![u8::MIN, 0, u8::MAX, 1, 128, u8::MIN, u8::MAX]);
    check_eq!(u16, vec![u16::MIN, 0, u16::MAX, 1, 32768, u16::MIN, u16::MAX]);
    check_eq!(u32, vec![u32::MIN, 0, u32::MAX, 1, 1 << 31, u32::MIN, u32::MAX]);
    check_eq!(u64, vec![u64::MIN, 0, u64::MAX, 1, 1 << 63, u64::MIN, u64::MAX]);
    check_eq!(usize, vec![usize::MIN, 0, usize::MAX, 1, 1 << 63, usize::MIN, usize::MAX]);
}

#[test]
fn sorting_snan_payload_probe() {
    require_device!();
    let dev = DeviceCuda::new(0);

    // f32 signaling NaN: exponent all ones, quiet bit clear, distinct payloads and signs.
    let f32_pos = f32::from_bits(0x7f80_0003);
    let f32_neg = f32::from_bits(0xff80_0004);
    let a32 = rt::asarray((vec![f32_pos, 1.0_f32, f32_neg], &dev));
    for desc in [false, true] {
        let sorted = host_logical(&rt::sort(&a32, (0, desc)));
        let bits: Vec<u32> = sorted.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            bits,
            vec![1.0_f32.to_bits(), f32_pos.to_bits(), f32_neg.to_bits()],
            "f32 sNaN preserved desc={desc}"
        );
        assert_eq!(host_logical(&rt::argsort(&a32, (0, desc))), vec![1, 0, 2]);
    }

    // f64 signaling NaN.
    let f64_pos = f64::from_bits(0x7ff0_0000_0000_0003);
    let f64_neg = f64::from_bits(0xfff0_0000_0000_0004);
    let a64 = rt::asarray((vec![f64_pos, 1.0_f64, f64_neg], &dev));
    for desc in [false, true] {
        let sorted = host_logical(&rt::sort(&a64, (0, desc)));
        let bits: Vec<u64> = sorted.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            bits,
            vec![1.0_f64.to_bits(), f64_pos.to_bits(), f64_neg.to_bits()],
            "f64 sNaN preserved desc={desc}"
        );
        assert_eq!(host_logical(&rt::argsort(&a64, (0, desc))), vec![1, 0, 2]);
    }

    // Half signaling NaN (quiet bit is bit 9) and bf16 signaling NaN (quiet bit is bit 6).
    let h_pos = f16::from_bits(0x7c01);
    let h_neg = f16::from_bits(0xfc02);
    let ah = rt::asarray((vec![h_pos, f16::from_bits(0x3c00), h_neg], &dev));
    for desc in [false, true] {
        let sorted = host_logical(&rt::sort(&ah, (0, desc)));
        let bits: Vec<u16> = sorted.iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![0x3c00u16, h_pos.to_bits(), h_neg.to_bits()], "f16 sNaN preserved desc={desc}");
        assert_eq!(host_logical(&rt::argsort(&ah, (0, desc))), vec![1, 0, 2]);
    }
    let b_pos = bf16::from_bits(0x7f81);
    let b_neg = bf16::from_bits(0xff82);
    let ab = rt::asarray((vec![b_pos, bf16::from_bits(0x3f80), b_neg], &dev));
    for desc in [false, true] {
        let sorted = host_logical(&rt::sort(&ab, (0, desc)));
        let bits: Vec<u16> = sorted.iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, vec![0x3f80u16, b_pos.to_bits(), b_neg.to_bits()], "bf16 sNaN preserved desc={desc}");
        assert_eq!(host_logical(&rt::argsort(&ab, (0, desc))), vec![1, 0, 2]);
    }
}

#[test]
fn sorting_long_tier_strided_and_nan() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let cpu = DeviceCpuSerial::default();

    // [3, 513] f64 with NaN payloads, ties, infinities, subnormals, signed zeros.
    let shape = [3usize, 513];
    let logical: Vec<f64> = (0..3 * 513)
        .map(|k| {
            let j = k % 513;
            let row = k / 513;
            match j % 41 {
                0 => f64::from_bits(0x7ff8_0000_0000_0000 | ((j as u64 + row as u64) % 7 + 1)),
                1 => -0.0,
                2 => 0.0,
                3 => f64::INFINITY,
                4 => f64::NEG_INFINITY,
                5 => f64::from_bits(0x0000_0000_0000_0001),
                _ => (((j * 13 + row * 7) % 29) as f64) - 14.0,
            }
        })
        .collect();
    check_special_bits(&dev, &cpu, &logical, &shape, 1, |x| x.to_bits());

    // Negative stride along the sorted axis (length 513) with canaries.
    let strides = [513isize, -1];
    let offset = 512usize;
    let raw_mem = memory_with_layout(&logical, &shape, &strides, offset, -1234.5_f64);
    let buf = rt::asarray((raw_mem, &dev));
    let la = Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), offset).unwrap();
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, logical.clone(), &shape, 1, desc);
        let (got, lo) = direct_sort_raw(&dev, buf.raw(), &la, 1, desc, false).unwrap();
        assert!(lo.c_contig());
        let got_b: Vec<u64> = host_logical(&got).iter().map(|x| x.to_bits()).collect();
        let want_b: Vec<u64> = want.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_b, want_b, "negative-stride long f64 desc={desc}");
        let want_idx = cpu_argsort_direct(&cpu, logical.clone(), &shape, 1, desc);
        let (idx, _) = direct_argsort_raw(&dev, buf.raw(), &la, 1, desc, false).unwrap();
        let idx_v = host_logical(&idx);
        assert_eq!(idx_v, want_idx, "negative-stride long argsort desc={desc}");
        let gathered_b: Vec<u64> = gather_from_raw(&logical, &shape, 1, &idx_v).iter().map(|x| x.to_bits()).collect();
        assert_eq!(gathered_b, got_b, "negative-stride long gather desc={desc}");
    }

    // Transposed long layout: sorted axis (length 513) has stride 3, the rest axis has stride 1.
    let t_strides = [1isize, 3];
    let raw_mem = memory_with_layout(&logical, &shape, &t_strides, 0, -4321.5_f64);
    let buf = rt::asarray((raw_mem, &dev));
    let la = Layout::<IxD>::new(shape.to_vec(), t_strides.to_vec(), 0).unwrap();
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, logical.clone(), &shape, 1, desc);
        let (got, _) = direct_sort_raw(&dev, buf.raw(), &la, 1, desc, false).unwrap();
        let got_b: Vec<u64> = host_logical(&got).iter().map(|x| x.to_bits()).collect();
        let want_b: Vec<u64> = want.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_b, want_b, "transposed long f64 desc={desc}");
        let want_idx = cpu_argsort_direct(&cpu, logical.clone(), &shape, 1, desc);
        let (idx, _) = direct_argsort_raw(&dev, buf.raw(), &la, 1, desc, false).unwrap();
        let idx_v = host_logical(&idx);
        assert_eq!(idx_v, want_idx, "transposed long argsort desc={desc}");
        let gathered_b: Vec<u64> = gather_from_raw(&logical, &shape, 1, &idx_v).iter().map(|x| x.to_bits()).collect();
        assert_eq!(gathered_b, got_b, "transposed long gather desc={desc}");
    }

    // Broadcast along the sorted axis of a long line: all 513 entries in a column are equal for
    // each rest position, so argsort is the position sequence 0..513 and values are unchanged.
    let bshape = [513usize, 2];
    let raw = rt::asarray((vec![7.0_f64, 3.0], &dev));
    let la = Layout::<IxD>::new(bshape.to_vec(), vec![0, 1], 0).unwrap();
    // `raw` has stride [1] in the rest axis (position 1), so use shape [2] stride [1] as the rest
    // axis: layout shape [513, 2], stride [0, 1] matches raw values [7.0, 3.0].
    let (out, lo) = direct_sort_raw(&dev, raw.raw(), &la, 0, false, false).unwrap();
    assert!(lo.c_contig());
    assert_eq!(host_logical(&out), [7.0, 3.0].repeat(513));
    let (idx, _) = direct_argsort_raw(&dev, raw.raw(), &la, 0, false, false).unwrap();
    let idx_v = host_logical(&idx);
    for (k, &i) in idx_v.iter().enumerate() {
        assert_eq!(i, k / 2, "broadcast long argsort k={k}");
    }
    let broadcast_logical = [7.0, 3.0].repeat(513);
    assert_eq!(gather_from_raw(&broadcast_logical, &bshape, 0, &idx_v), host_logical(&out));
    let (out_d, _) = direct_sort_raw(&dev, raw.raw(), &la, 0, true, false).unwrap();
    assert_eq!(host_logical(&out_d), [7.0, 3.0].repeat(513));

    // Complex long tier with NaN-bearing values and ties.
    let cshape = [2usize, 513];
    let craw: Vec<c64> = (0..2 * 513)
        .map(|k| {
            let j = k % 513;
            let row = k / 513;
            match j % 31 {
                0 => Complex::new(f64::NAN, 0.0),
                1 => Complex::new(1.0, f64::NAN),
                2 => Complex::new(
                    ((j + row) % 5) as f64 - 2.0,
                    f64::from_bits(0x7ff8_0000_0000_0000 | (j as u64 % 5 + 1)),
                ),
                3 => Complex::new(0.0, -0.0),
                _ => Complex::new(((j * 7 + row * 3) % 13) as f64 - 6.0, ((j * 5 + row) % 9) as f64 - 4.0),
            }
        })
        .collect();
    let ca = rt::asarray((craw.clone(), cshape, &dev));
    let cla = ca.layout().clone();
    for desc in [false, true] {
        let want = cpu_sort_direct(&cpu, craw.clone(), &cshape, 1, desc);
        let (got, _) = direct_sort_raw(&dev, ca.raw(), &cla, 1, desc, false).unwrap();
        let got_b: Vec<(u64, u64)> = host_logical(&got).iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        let want_b: Vec<(u64, u64)> = want.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        assert_eq!(got_b, want_b, "complex long sort desc={desc}");
        let want_idx = cpu_argsort_direct(&cpu, craw.clone(), &cshape, 1, desc);
        let (idx, _) = direct_argsort_raw(&dev, ca.raw(), &cla, 1, desc, false).unwrap();
        let idx_v = host_logical(&idx);
        assert_eq!(idx_v, want_idx, "complex long argsort desc={desc}");
        let gathered_b: Vec<(u64, u64)> =
            gather_from_raw(&craw, &cshape, 1, &idx_v).iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect();
        assert_eq!(gathered_b, got_b, "complex long gather desc={desc}");
    }
}

#[test]
fn sorting_wrapper_surface_and_overloads() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let a = rt::tensor_from_nested!([[3_i32, 1, 2], [0, 5, 4]], &dev);
    let asc = vec![0, 1, 2, 3, 5, 4];
    let desc = vec![3, 5, 4, 0, 1, 2];
    let row_asc = vec![1, 2, 3, 0, 4, 5];
    let row_desc = vec![3, 2, 1, 5, 4, 0];

    // `SortArgs` forms: (), None, axis, descending bool, (axis, desc), (axis, desc, stable).
    assert_eq!(host_logical(&a.sort(())), row_asc);
    assert_eq!(host_logical(&a.sort(None)), row_asc);
    assert_eq!(host_logical(&a.sort(-1)), row_asc);
    assert_eq!(host_logical(&a.sort(1)), row_asc);
    assert_eq!(host_logical(&a.sort(true)), row_desc);
    assert_eq!(host_logical(&a.sort(false)), row_asc);
    assert_eq!(host_logical(&a.sort((1, true))), row_desc);
    assert_eq!(host_logical(&a.sort((1, true, false))), row_desc);
    assert_eq!(host_logical(&a.sort((1, false, true))), row_asc);
    assert_eq!(host_logical(&a.sort((1, false, false))), row_asc);
    assert_eq!(host_logical(&rt::sort(&a, 0)), asc);
    assert_eq!(host_logical(&rt::sort(&a, (0, true))), desc);
    assert_eq!(host_logical(&rt::sort_f(&a, (1, true)).unwrap()), row_desc);

    assert_eq!(host_logical(&a.argsort(())), vec![1, 2, 0, 0, 2, 1]);
    assert_eq!(host_logical(&a.argsort(None)), vec![1, 2, 0, 0, 2, 1]);
    assert_eq!(host_logical(&a.argsort(1)), vec![1, 2, 0, 0, 2, 1]);
    assert_eq!(host_logical(&a.argsort(true)), vec![0, 2, 1, 1, 2, 0]);
    assert_eq!(host_logical(&a.argsort((1, true, false))), vec![0, 2, 1, 1, 2, 0]);
    assert_eq!(host_logical(&a.argsort((1, false, false))), vec![1, 2, 0, 0, 2, 1]);
    assert_eq!(host_logical(&rt::argsort(&a, (0, true))), vec![0, 1, 1, 1, 0, 0]);
    assert_eq!(host_logical(&rt::argsort_f(&a, (0, false, true)).unwrap()), vec![1, 0, 0, 0, 1, 1]);

    // 0-D wrappers reject any axis: default (-1) and explicit 0 are `AxisError`.
    let scalar: Tensor<i32, _, IxD> = rt::full(([], 1, &dev));
    let err = rt::sort_f(&scalar, ()).unwrap_err();
    assert!(is_axis_error(&err), "0-D default axis: {err:?}");
    assert_eq!(axis_payload(&err), Some((-1, 0)));
    let err = scalar.argsort_f(0).unwrap_err();
    assert!(is_axis_error(&err), "0-D argsort axis 0: {err:?}");
    assert_eq!(axis_payload(&err), Some((0, 0)));
    assert!(is_axis_error(&scalar.sort_f(0).unwrap_err()));
    assert!(is_axis_error(&scalar.argsort_f(0).unwrap_err()));

    // Out-of-range axes on both wrappers.
    let err = rt::sort_f(&a, 2).unwrap_err();
    assert!(is_axis_error(&err), "sort axis 2: {err:?}");
    assert_eq!(axis_payload(&err), Some((2, 2)));
    let err = rt::argsort_f(&a, -3).unwrap_err();
    assert!(is_axis_error(&err), "argsort axis -3: {err:?}");
    assert_eq!(axis_payload(&err), Some((-3, 2)));
}

#[test]
fn sorting_foreign_streams_and_pending_producer() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let d2 = d1.new_stream_f().unwrap();

    // Direct calls: input allocated on d2, executed on d1.
    let a2 = rt::asarray((vec![4_i32, 1, 3, 2, 6, 5, 0, 7, 8, 9, 11, 10], [3usize, 4], &d2));
    let (out, _) = direct_sort_raw(&d1, a2.raw(), a2.layout(), 1, false, false).unwrap();
    let (idx, _) = direct_argsort_raw(&d1, a2.raw(), a2.layout(), 1, false, false).unwrap();
    assert!(std::sync::Arc::ptr_eq(out.device().stream(), d1.stream()), "direct sort output not on d1");
    assert!(std::sync::Arc::ptr_eq(idx.device().stream(), d1.stream()), "direct argsort output not on d1");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&out), vec![1, 2, 3, 4, 0, 5, 6, 7, 8, 9, 10, 11]);
    assert_eq!(host_logical(&idx), vec![1, 3, 2, 0, 2, 1, 0, 3, 0, 1, 3, 2]);

    // Direct calls: input allocated on d1, executed on d2.
    let a1 = rt::asarray((vec![9_i32, 7, 8, 9, 1, 2, 3, 0, 5, 4, 6, 5], [3usize, 4], &d1));
    let (out2, _) = direct_sort_raw(&d2, a1.raw(), a1.layout(), 1, true, false).unwrap();
    let (idx2, _) = direct_argsort_raw(&d2, a1.raw(), a1.layout(), 1, true, false).unwrap();
    assert!(std::sync::Arc::ptr_eq(out2.device().stream(), d2.stream()), "direct sort output not on d2");
    assert!(std::sync::Arc::ptr_eq(idx2.device().stream(), d2.stream()), "direct argsort output not on d2");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&out2), vec![9, 9, 8, 7, 3, 2, 1, 0, 6, 5, 5, 4]);
    assert_eq!(host_logical(&idx2), vec![0, 3, 2, 1, 2, 1, 0, 3, 2, 0, 3, 1]);

    // Wrapper calls: input allocated on d2, executed on d1. Retagging the input's device stream
    // makes the wrapper run on the foreign stream; the output must be allocated/recorded on d1.
    let mut w2 = rt::asarray((vec![4_i32, 1, 3, 2, 6, 5, 0, 7, 8, 9, 11, 10], [3usize, 4], &d2));
    w2.device_mut().set_stream(d1.stream().clone());
    let wrapper_out = w2.sort(1);
    let wrapper_idx = w2.argsort(1);
    assert!(std::sync::Arc::ptr_eq(wrapper_out.device().stream(), d1.stream()), "wrapper sort output not on d1");
    assert!(std::sync::Arc::ptr_eq(wrapper_idx.device().stream(), d1.stream()), "wrapper argsort output not on d1");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&wrapper_out), vec![1, 2, 3, 4, 0, 5, 6, 7, 8, 9, 10, 11]);
    assert_eq!(host_logical(&wrapper_idx), vec![1, 3, 2, 0, 2, 1, 0, 3, 0, 1, 3, 2]);

    // Wrapper calls: input allocated on d1, executed on d2 (reverse foreign-stream direction).
    let mut w1 = rt::asarray((vec![9_i32, 7, 8, 9, 1, 2, 3, 0, 5, 4, 6, 5], [3usize, 4], &d1));
    w1.device_mut().set_stream(d2.stream().clone());
    let wrapper_sort = w1.sort((1, true));
    let wrapper_out2 = w1.argsort((1, true));
    assert!(std::sync::Arc::ptr_eq(wrapper_sort.device().stream(), d2.stream()), "wrapper sort output not on d2");
    assert!(std::sync::Arc::ptr_eq(wrapper_out2.device().stream(), d2.stream()), "wrapper argsort output not on d2");
    d1.synchronize();
    d2.synchronize();
    assert_eq!(host_logical(&wrapper_sort), vec![9, 9, 8, 7, 3, 2, 1, 0, 6, 5, 5, 4]);
    assert_eq!(host_logical(&wrapper_out2), vec![0, 3, 2, 1, 2, 1, 0, 3, 2, 0, 3, 1]);

    // Pending producer on d1, consumer on d2: the call must return while the producer is held,
    // an event recorded on d2 must not complete before release, and the result must be correct
    // after release. The input tensor is dropped while the kernel is still pending (the read-event
    // guard must keep its allocation alive without a leak or double free). Each path is repeated
    // across three independent rounds so a stale flag, skipped release or leaked buffer cannot hide
    // in a single cycle; every round releases the producer before synchronizing (no deadlock).
    #[cfg(feature = "alloc_trace")]
    let live_before_rounds = crate::witness_live();
    for round in 0..3 {
        // (1) Wrapper sort, input dropped while pending.
        {
            let mut a = rt::asarray((vec![0_i32; 12], [3usize, 4], &d1));
            let fresh = rt::asarray((vec![4_i32, 1, 3, 2, 6, 5, 0, 7, 8, 9, 11, 10], [3usize, 4], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let fresh_ptr = fresh.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Box::new(std::sync::atomic::AtomicBool::new(false));
            let release = hold_sort_stream_until_release(&d1, &flag);
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    a_ptr,
                    fresh_ptr,
                    12 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            a.device_mut().set_stream(d2.stream().clone());
            let result = a.sort(1);
            drop(a);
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
            drop(fresh);
            assert!(
                !ran_before_release,
                "sort wrapper ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), vec![1, 2, 3, 4, 0, 5, 6, 7, 8, 9, 10, 11]);
        }

        // (2) Wrapper argsort, input dropped while pending, descending.
        {
            let mut a = rt::asarray((vec![0_i32; 12], [3usize, 4], &d1));
            let fresh = rt::asarray((vec![4_i32, 1, 3, 2, 6, 5, 0, 7, 8, 9, 11, 10], [3usize, 4], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let fresh_ptr = fresh.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Box::new(std::sync::atomic::AtomicBool::new(false));
            let release = hold_sort_stream_until_release(&d1, &flag);
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    a_ptr,
                    fresh_ptr,
                    12 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            a.device_mut().set_stream(d2.stream().clone());
            let result = a.argsort((1, true));
            drop(a);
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
            drop(fresh);
            assert!(
                !ran_before_release,
                "argsort wrapper ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), vec![0, 2, 3, 1, 3, 0, 1, 2, 2, 3, 1, 0]);
        }

        // (3) Direct sort on a foreign stream, input dropped while pending.
        {
            let a = rt::asarray((vec![0_i32; 12], [3usize, 4], &d1));
            let fresh = rt::asarray((vec![4_i32, 1, 3, 2, 6, 5, 0, 7, 8, 9, 11, 10], [3usize, 4], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let fresh_ptr = fresh.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Box::new(std::sync::atomic::AtomicBool::new(false));
            let release = hold_sort_stream_until_release(&d1, &flag);
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    a_ptr,
                    fresh_ptr,
                    12 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            let la = a.layout().clone();
            let (result, _) = direct_sort_raw(&d2, a.raw(), &la, 1, false, false).unwrap();
            drop(a);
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
            drop(fresh);
            assert!(
                !ran_before_release,
                "direct sort ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), vec![1, 2, 3, 4, 0, 5, 6, 7, 8, 9, 10, 11]);
        }

        // (4) Direct long-tier sort (scratch and metadata path), input dropped while pending.
        {
            let data: Vec<i32> = (0..600).map(|x| (x * 37 + 11) % 101).collect();
            let mut want = data.clone();
            want.sort();
            let a = rt::asarray((vec![0_i32; 600], [600usize], &d1));
            let fresh = rt::asarray((data, [600usize], &d1));
            let a_ptr = a.storage().raw().device_ptr() as u64;
            let fresh_ptr = fresh.storage().raw().device_ptr() as u64;
            d1.synchronize();
            let flag = Box::new(std::sync::atomic::AtomicBool::new(false));
            let release = hold_sort_stream_until_release(&d1, &flag);
            unsafe {
                crate::backend::cudarc::driver::result::memcpy_dtod_async(
                    a_ptr,
                    fresh_ptr,
                    600 * std::mem::size_of::<i32>(),
                    d1.stream().inner().cu_stream(),
                )
                .unwrap();
            }
            let la = a.layout().clone();
            let (result, lo) = direct_sort_raw(&d2, a.raw(), &la, 0, false, false).unwrap();
            assert!(lo.c_contig());
            drop(a);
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
            drop(fresh);
            assert!(
                !ran_before_release,
                "long direct sort ran before the foreign input producer was released (round {round})"
            );
            assert_eq!(host_logical(&result), want);
        }
        #[cfg(feature = "alloc_trace")]
        assert_eq!(crate::witness_live(), live_before_rounds, "pending-drop round {round} retained a live buffer");
    }
}

#[cfg(feature = "alloc_trace")]
#[test]
fn sorting_alloc_trace_witnesses() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let short = rt::tensor_from_nested!([[3_i32, 1, 2], [0, 5, 4]], &dev);
    witness!(1, "short sort keeps one output buffer", rt::sort(&short, 1));
    witness!(1, "short argsort keeps one output buffer", rt::argsort(&short, 1));

    let raw: Vec<i32> = (0..600).map(|x| (x * 17 + 3) % 97).collect();
    let long = rt::asarray((raw, [600usize], &dev));
    witness!(1, "long sort releases scratch and keeps one output buffer", rt::sort(&long, 0));
    witness!(1, "long argsort releases scratch and keeps one output buffer", rt::argsort(&long, 0));

    // Direct trait calls: same live-buffer accounting (output only; long scratch released).
    let direct_short_buf = rt::asarray((vec![3_i32, 1, 2, 0, 5, 4], &dev));
    let direct_short_la = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
    witness!(
        1,
        "direct short sort keeps one output buffer",
        dev.sort_axes(direct_short_buf.raw(), &direct_short_la, 1, false, false)
    );
    witness!(
        1,
        "direct short argsort keeps one output buffer",
        dev.argsort_axes(direct_short_buf.raw(), &direct_short_la, 1, false, false)
    );
    let raw_direct: Vec<i32> = (0..600).map(|x| (x * 17 + 3) % 97).collect();
    let direct_long_buf = rt::asarray((raw_direct, &dev));
    let direct_long_la = Layout::<IxD>::new(vec![600], vec![1], 0).unwrap();
    witness!(
        1,
        "direct long sort releases scratch and keeps one output buffer",
        dev.sort_axes(direct_long_buf.raw(), &direct_long_la, 0, false, false)
    );
    witness!(
        1,
        "direct long argsort releases scratch and keeps one output buffer",
        dev.argsort_axes(direct_long_buf.raw(), &direct_long_la, 0, false, false)
    );

    let empty: Tensor<i32, _, IxD> = rt::zeros(([2usize, 0], &dev));
    witness!(1, "empty sort is one zero-length buffer", rt::sort(&empty, 1));
    witness!(1, "empty argsort is one zero-length buffer", rt::argsort(&empty, 1));

    // Huge empty shape direct call (no wrapper `Tensor::new_f` size check).
    let empty_buf = rt::asarray((Vec::<i32>::new(), &dev));
    let huge = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0) };
    witness!(
        1,
        "huge empty direct sort is one zero-length buffer",
        dev.sort_axes(empty_buf.raw(), &huge, 1, false, false)
    );
    witness!(
        1,
        "huge empty direct argsort is one zero-length buffer",
        dev.argsort_axes(empty_buf.raw(), &huge, 1, false, false)
    );

    // Errors allocate nothing.
    witness!(
        0,
        "axis error allocates nothing",
        dev.sort_axes(short.raw(), short.layout(), 2, false, false).unwrap_err()
    );
    let mismatch = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1], 0) };
    witness!(0, "layout error allocates nothing", dev.sort_axes(short.raw(), &mismatch, 1, false, false).unwrap_err());
    let short_buf = rt::asarray((vec![0_i32; 5], &dev));
    let la_short = Layout::<IxD>::new(vec![2, 3], vec![3, 1], 0).unwrap();
    witness!(
        0,
        "bounds error allocates nothing",
        dev.sort_axes(short_buf.raw(), &la_short, 1, false, false).unwrap_err()
    );
    let overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1, 1], 0) };
    witness!(0, "overlap error allocates nothing", dev.sort_axes(short.raw(), &overlap, 1, false, false).unwrap_err());
    let cmplx = rt::asarray((vec![Complex::new(1.0_f64, 2.0), Complex::new(0.0, 1.0)], &dev));
    witness!(0, "complex public decline allocates nothing", cmplx.sort_f(0).unwrap_err());
    witness!(0, "complex argsort public decline allocates nothing", cmplx.argsort_f(0).unwrap_err());
    witness!(0, "0-D axis error allocates nothing", {
        let scalar: Tensor<i32, _, IxD> = rt::full(([], 1, &dev));
        scalar.sort_f(0).unwrap_err()
    });
}

unsafe extern "C" fn hold_sort_stream(arg: *mut std::ffi::c_void) {
    let flag = unsafe { &*(arg as *const std::sync::atomic::AtomicBool) };
    while !flag.load(std::sync::atomic::Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

struct SortStreamRelease<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for SortStreamRelease<'_> {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

fn hold_sort_stream_until_release<'a>(
    device: &DeviceCuda,
    flag: &'a std::sync::atomic::AtomicBool,
) -> SortStreamRelease<'a> {
    unsafe {
        #[cfg(not(rstsr_hip))]
        crate::backend::cudarc::driver::result::stream::launch_host_function(
            device.stream().inner().cu_stream(),
            hold_sort_stream,
            flag as *const _ as *mut std::ffi::c_void,
        )
        .unwrap();
        #[cfg(rstsr_hip)]
        hiprc::hip::sys::hipLaunchHostFunc(
            device.stream().inner().cu_stream(),
            Some(hold_sort_stream),
            flag as *const _ as *mut std::ffi::c_void,
        )
        .result()
        .unwrap();
    }
    SortStreamRelease(flag)
}
