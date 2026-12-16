//! The `tril`/`triu` kernels against the CPU oracle: both matrix orders, the
//! strided and reversed operands (the line forms), the generic floor through a
//! doubly-strided `view_mut`, `k ∈ {-2, 0, 3}`, f64 and c64, and a stacked
//! (batched) operand — the building block of `cholesky`'s other-triangle
//! zeroing. The same file hosts the `pack_tri`/`unpack_tri` hardware tests:
//! the dtype/uplo/symm matrix, order-and-layout cases, strided and reversed
//! operands, sentinel `_with_output` destinations, empty shapes, and foreign
//! streams, all against the CPU oracle.

use crate::backend::prelude_dev::*;
use num::Complex;
use rstsr::prelude::*;
use std::sync::Arc;

use crate::host_nd;

fn order_layout(shape: [usize; 2], order: FlagOrder) -> Layout<Ix2> {
    match order {
        RowMajor => shape.c(),
        ColMajor => shape.f(),
    }
}

/// `tril` or `triu` in place on a doubly-strided `view_mut` of the last two axes
/// of `t` — the `(TensorMut, isize)` overload, the one that reaches the generic
/// kernel (the view overload makes its input contiguous first).
fn tri_strided_in_place<T, B>(t: &mut Tensor<T, B, IxD>, lower: bool, k: isize, batch_axis: bool)
where
    T: num::Num + Clone,
    B: DeviceAPI<T>
        + DeviceCreationTriAPI<T>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, IxD, IxD>
        + OpAssignAPI<T, IxD>,
{
    let vs = if batch_axis {
        t.i_mut((.., slice!(None, None, 2), slice!(None, None, 3)))
    } else {
        t.i_mut((slice!(None, None, 2), slice!(None, None, 3)))
    };
    if lower {
        rt::tril((vs, k));
    } else {
        rt::triu((vs, k));
    }
}

/// The generic floor against the CPU oracle: `[3, 2]` out of `[6, 6]` and
/// `[2, 3, 2]` out of `[2, 6, 6]` (non-square and with a batch axis, so a wrong
/// `(i, j)` decode cannot cancel out), zeroed in place on both devices, stored
/// in the layout order `order`. Needs a `k` that zeroes part of the matrix.
fn generic_floor_matches_cpu(
    lower: bool,
    k: isize,
    order: FlagOrder,
    dev: &DeviceCuda,
    cpu: &DeviceCpuSerial,
    tag: &str,
) {
    for (shape, batch_axis) in [(&[6usize, 6][..], false), (&[2usize, 6, 6][..], true)] {
        let layout = match order {
            RowMajor => shape.to_vec().c(),
            ColMajor => shape.to_vec().f(),
        };
        let data: Vec<f64> = (0..shape.iter().product::<usize>()).map(|i| i as f64).collect();
        let mut a = rt::asarray((data.clone(), layout.clone(), dev));
        tri_strided_in_place(&mut a, lower, k, batch_axis);
        let mut ac = rt::asarray((data.clone(), layout, cpu));
        tri_strided_in_place(&mut ac, lower, k, batch_axis);
        assert_eq!(host_nd(&a), ac.to_contig(RowMajor).raw().to_vec(), "{tag}: generic floor of {shape:?}");
    }
}

#[test]
fn tri_matches_cpu_f64() {
    require_device!();
    let dev = DeviceCuda::default();
    let cpu = DeviceCpuSerial::default();
    let data: Vec<f64> = (0..30).map(|i| (i * 7 % 13) as f64).collect();

    for order in [RowMajor, ColMajor] {
        for k in [-2isize, 0, 3] {
            for lower in [true, false] {
                // full operand: the line form (row lines under C, column lines under F)
                let a = rt::asarray((data.clone(), order_layout([5, 6], order), &dev)).into_dim::<Ix2>();
                let got = if lower { rt::tril((&a, k)) } else { rt::triu((&a, k)) };
                let ac = rt::asarray((data.clone(), order_layout([5, 6], order), &cpu)).into_dim::<Ix2>();
                let want = {
                    let r = if lower { rt::tril((&ac, k)) } else { rt::triu((&ac, k)) };
                    r.to_contig(RowMajor).raw().to_vec()
                };
                assert_eq!(host_nd(&got), want, "{order:?} k={k} lower={lower} full");

                // strided operand through the view overload: made contiguous first (the line form)
                let ap =
                    rt::asarray(((0..36).map(|i| i as f64).collect::<Vec<_>>(), order_layout([6, 6], order), &dev))
                        .into_dim::<Ix2>();
                let vs = ap.i((slice!(None, None, 2), slice!(None, None, 2)));
                let got = if lower { rt::tril((&vs, k)) } else { rt::triu((&vs, k)) };
                let apc =
                    rt::asarray(((0..36).map(|i| i as f64).collect::<Vec<_>>(), order_layout([6, 6], order), &cpu))
                        .into_dim::<Ix2>();
                let vsc = apc.i((slice!(None, None, 2), slice!(None, None, 2)));
                let want = {
                    let r = if lower { rt::tril((&vsc, k)) } else { rt::triu((&vsc, k)) };
                    r.to_contig(RowMajor).raw().to_vec()
                };
                assert_eq!(host_nd(&got), want, "{order:?} k={k} lower={lower} strided");
                generic_floor_matches_cpu(lower, k, order, &dev, &cpu, &format!("{order:?} k={k} lower={lower}"));

                // reversed operand: a transposed view (the other line form)
                let vr = a.view().into_reverse_axes();
                let got = if lower { rt::tril((&vr, k)) } else { rt::triu((&vr, k)) };
                let vrc = ac.view().into_reverse_axes();
                let want = {
                    let r = if lower { rt::tril((&vrc, k)) } else { rt::triu((&vrc, k)) };
                    r.to_contig(RowMajor).raw().to_vec()
                };
                assert_eq!(host_nd(&got), want, "{order:?} k={k} lower={lower} reversed");
            }
        }
    }
}

#[test]
fn tri_matches_cpu_c64_and_stack() {
    require_device!();
    let dev = DeviceCuda::default();
    let cpu = DeviceCpuSerial::default();

    // c64 over the line form
    let data: Vec<Complex<f64>> = (0..25).map(|i| Complex::new(i as f64, -(i as f64))).collect();
    for k in [-2isize, 3] {
        for lower in [true, false] {
            let a = rt::asarray((data.clone(), [5, 5].c(), &dev)).into_dim::<Ix2>();
            let got = if lower { rt::tril((&a, k)) } else { rt::triu((&a, k)) };
            let ac = rt::asarray((data.clone(), [5, 5].c(), &cpu)).into_dim::<Ix2>();
            let want = {
                let r = if lower { rt::tril((&ac, k)) } else { rt::triu((&ac, k)) };
                r.to_contig(RowMajor).raw().to_vec()
            };
            assert_eq!(host_nd(&got), want, "c64 k={k} lower={lower}");
        }
    }

    // stacked operand: one launch over both slices
    let data: Vec<f64> = (0..18).map(|i| i as f64).collect();
    for k in [-1isize, 2] {
        for lower in [true, false] {
            let a = rt::asarray((data.clone(), [2, 3, 3].c(), &dev)).into_dim::<Ix3>();
            let got = if lower { rt::tril((&a, k)) } else { rt::triu((&a, k)) };
            let ac = rt::asarray((data.clone(), [2, 3, 3].c(), &cpu)).into_dim::<Ix3>();
            let want = {
                let r = if lower { rt::tril((&ac, k)) } else { rt::triu((&ac, k)) };
                r.to_contig(RowMajor).raw().to_vec()
            };
            assert_eq!(host_nd(&got), want, "stack k={k} lower={lower}");
        }
    }
}

/// `k` at the `isize` bounds and beyond the shape: the CPU's saturating
/// arithmetic, in both line forms, the reversed view and the generic floor,
/// on both device orders.
#[test]
fn tri_extreme_k_matches_cpu() {
    require_device!();
    let cpu = DeviceCpuSerial::default();
    let data: Vec<f64> = (0..30).map(|i| (i * 7 % 13) as f64).collect();
    let strided: Vec<f64> = (0..36).map(|i| i as f64).collect();
    let want = |t: TensorView<'_, f64, DeviceCpuSerial, Ix2>, k: isize, lower: bool| -> Vec<f64> {
        let r = if lower { rt::tril((&t, k)) } else { rt::triu((&t, k)) };
        r.to_contig(RowMajor).raw().to_vec()
    };
    for device_order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default();
        dev.set_default_order(device_order);
        for layout_order in [RowMajor, ColMajor] {
            for k in [isize::MIN, -7, -6, -5, 5, 6, 7, isize::MAX] {
                for lower in [true, false] {
                    let tag = format!("{device_order:?} device, {layout_order:?} layout, k={k}, lower={lower}");
                    // the line form: row lines under C, column lines under F
                    let a = rt::asarray((data.clone(), order_layout([5, 6], layout_order), &dev)).into_dim::<Ix2>();
                    let ac = rt::asarray((data.clone(), order_layout([5, 6], layout_order), &cpu)).into_dim::<Ix2>();
                    let got = if lower { rt::tril((&a, k)) } else { rt::triu((&a, k)) };
                    assert_eq!(host_nd(&got), want(ac.view(), k, lower), "full, {tag}");
                    // the other line form: the transposed view
                    let vr = a.view().into_reverse_axes();
                    let got = if lower { rt::tril((&vr, k)) } else { rt::triu((&vr, k)) };
                    assert_eq!(host_nd(&got), want(ac.view().into_reverse_axes(), k, lower), "reversed, {tag}");
                    // the strided operand through the view overload: contiguous first (the line
                    // form)
                    let ap = rt::asarray((strided.clone(), order_layout([6, 6], layout_order), &dev)).into_dim::<Ix2>();
                    let vs = ap.i((slice!(None, None, 2), slice!(None, None, 2)));
                    let apc =
                        rt::asarray((strided.clone(), order_layout([6, 6], layout_order), &cpu)).into_dim::<Ix2>();
                    let vsc = apc.i((slice!(None, None, 2), slice!(None, None, 2)));
                    let got = if lower { rt::tril((&vs, k)) } else { rt::triu((&vs, k)) };
                    assert_eq!(host_nd(&got), want(vsc.into_dim::<Ix2>(), k, lower), "strided view, {tag}");
                    generic_floor_matches_cpu(lower, k, layout_order, &dev, &cpu, &tag);
                }
            }
        }
    }
}

/* #region pack/unpack tri */

/// The pack/unpack matrix over one dtype: all `uplo`s and `symm`s, every
/// `n = 0..=5` (batched), contiguous operands, both devices at the same
/// default order. Diagonal slots carry nonzero imaginary parts, so a
/// conjugated diagonal cannot masquerade as the raw one, and every packed
/// value identifies its exact `(i, j)` source.
macro_rules! tri_pack_unpack_dtype_vs_cpu {
    ($dev:expr, $cpu:expr, $mk:expr, $tag:expr) => {{
        let batch = 2usize;
        let mk = $mk;
        for uplo in [FlagUpLo::L, FlagUpLo::U] {
            for n in 0..=5usize {
                let data: Vec<_> = (0..batch * n * n)
                    .map(|idx| {
                        if n > 0 && idx % (n + 1) == 0 {
                            mk(idx as f64 + 17.0, idx as f64 * 3.0 + 11.0)
                        } else {
                            mk(idx as f64 * 0.5 - 3.0, -(idx as f64) * 0.25 + 1.0)
                        }
                    })
                    .collect();
                let a_cpu = rt::asarray((data.clone(), [batch, n, n].c(), $cpu)).into_dim::<Ix3>();
                let a_dev = rt::asarray((data, [batch, n, n].c(), $dev)).into_dim::<Ix3>();
                let packed_cpu = a_cpu.pack_tri(uplo);
                let packed_dev = a_dev.pack_tri(uplo);
                assert_eq!(
                    host_nd(&packed_dev),
                    packed_cpu.to_contig(RowMajor).raw().to_vec(),
                    "{}: pack {uplo:?} n={n}",
                    $tag
                );
                for symm in [FlagSymm::Sy, FlagSymm::He, FlagSymm::Ay, FlagSymm::Ah, FlagSymm::N] {
                    let ur_cpu = packed_cpu.unpack_tri(uplo, symm);
                    let ur_dev = packed_dev.unpack_tri(uplo, symm);
                    assert_eq!(
                        host_nd(&ur_dev),
                        ur_cpu.to_contig(RowMajor).raw().to_vec(),
                        "{}: unpack {uplo:?} {symm:?} n={n}",
                        $tag
                    );
                }
            }
        }
    }};
}

/// Every pack/unpack dtype (`f32`/`f64`/`c32`/`c64`) over the macro matrix.
#[test]
fn tri_pack_unpack_all_dtypes() {
    require_device!();
    let dev = DeviceCuda::default();
    let cpu = DeviceCpuSerial::default();
    tri_pack_unpack_dtype_vs_cpu!(&dev, &cpu, |re: f64, _im: f64| re as f32, "f32");
    tri_pack_unpack_dtype_vs_cpu!(&dev, &cpu, |re: f64, _im: f64| re, "f64");
    tri_pack_unpack_dtype_vs_cpu!(&dev, &cpu, |re: f64, im: f64| Complex::new(re as f32, im as f32), "c32");
    tri_pack_unpack_dtype_vs_cpu!(&dev, &cpu, |re: f64, im: f64| Complex::new(re, im), "c64");
}

/// Pack-only matrix over the remaining `CudaDType` set (bool, the ten
/// integers through 64 bits, and the half floats): the CPU pack bound is
/// plain `Clone`, so the oracle covers them directly. `unpack_tri` is not
/// routed — its CPU `ComplexFloat` bound excludes these types.
#[test]
fn tri_pack_remaining_dtypes() {
    require_device!();
    use half::{bf16, f16};
    let dev = DeviceCuda::default();
    let cpu = DeviceCpuSerial::default();
    macro_rules! tri_pack_dtype_case {
        ($t:ty, $mk:expr, $tag:expr) => {{
            let batch = 2usize;
            let mk = $mk;
            for uplo in [FlagUpLo::L, FlagUpLo::U] {
                for n in [0usize, 2, 3] {
                    let data: Vec<$t> = (0..batch * n * n).map(mk).collect();
                    let a_cpu = rt::asarray((data.clone(), [batch, n, n].c(), &cpu)).into_dim::<Ix3>();
                    let a_dev = rt::asarray((data, [batch, n, n].c(), &dev)).into_dim::<Ix3>();
                    let packed_cpu = a_cpu.pack_tri(uplo);
                    let packed_dev = a_dev.pack_tri(uplo);
                    assert_eq!(
                        host_nd(&packed_dev),
                        packed_cpu.to_contig(RowMajor).raw().to_vec(),
                        "{}: pack {uplo:?} n={n}",
                        $tag
                    );
                }
            }
        }};
    }
    tri_pack_dtype_case!(bool, |idx: usize| idx % 3 == 0, "bool");
    tri_pack_dtype_case!(i8, |idx: usize| ((idx as i64) * 7 - 9) as i8, "i8");
    tri_pack_dtype_case!(i16, |idx: usize| ((idx as i64) * 7 - 9) as i16, "i16");
    tri_pack_dtype_case!(i32, |idx: usize| ((idx as i64) * 7 - 9) as i32, "i32");
    tri_pack_dtype_case!(i64, |idx: usize| (idx as i64) * 7 - 9, "i64");
    tri_pack_dtype_case!(isize, |idx: usize| ((idx as i64) * 7 - 9) as isize, "isize");
    tri_pack_dtype_case!(u8, |idx: usize| ((idx as u64) * 7 + 3) as u8, "u8");
    tri_pack_dtype_case!(u16, |idx: usize| ((idx as u64) * 7 + 3) as u16, "u16");
    tri_pack_dtype_case!(u32, |idx: usize| ((idx as u64) * 7 + 3) as u32, "u32");
    tri_pack_dtype_case!(u64, |idx: usize| (idx as u64) * 7 + 3, "u64");
    tri_pack_dtype_case!(usize, |idx: usize| idx * 7 + 3, "usize");
    tri_pack_dtype_case!(f16, |idx: usize| f16::from_f64(idx as f64 * 0.5 - 3.0), "f16");
    tri_pack_dtype_case!(bf16, |idx: usize| bf16::from_f64(idx as f64 * 0.5 - 3.0), "bf16");
}

/// The rank-2/rank-3 order-and-layout matrix over one dtype: the square block
/// trailing under a row-major device, leading under a column-major one, with
/// input layouts that agree with and contradict the device default order,
/// `n ∈ {0, 2, 3}`, plus the `n = 0` and zero-batch ColMajor counterparts. The CPU
/// oracle carries the same default order: pack/unpack semantics are
/// order-dependent.
macro_rules! tri_pack_unpack_orders_case {
    ($mk:expr, $tag:expr) => {{
        let mk = $mk;
        let data: Vec<_> = (0..96).map(|i| mk(((i * 7) % 23) as f64 - 11.0, ((i * 5) % 17) as f64 - 8.0)).collect();
        for device_order in [RowMajor, ColMajor] {
            let mut dev = DeviceCuda::default();
            dev.set_default_order(device_order);
            let mut cpu = DeviceCpuSerial::default();
            cpu.set_default_order(device_order);
            // (shape, C-layout?): the natural and the contradictory preference
            let cases: Vec<([usize; 3], bool)> = match device_order {
                // the square block is the trailing two axes under a row-major
                // device and the leading two under a column-major one
                RowMajor => vec![
                    ([2, 3, 3], true),
                    ([2, 3, 3], false),
                    ([3, 2, 2], true),
                    ([3, 2, 2], false),
                    ([0, 3, 3], true),
                    ([2, 0, 0], true),
                ],
                ColMajor => vec![
                    ([3, 3, 2], false),
                    ([3, 3, 2], true),
                    ([2, 2, 3], false),
                    ([2, 2, 3], true),
                    ([3, 3, 0], false),
                    ([0, 0, 2], false),
                ],
            };
            for (shape, is_c) in &cases {
                let layout = if *is_c { shape.to_vec().c() } else { shape.to_vec().f() };
                let a_cpu = rt::asarray((data.clone(), layout.clone(), &cpu)).into_dim::<IxD>();
                let a_dev = rt::asarray((data.clone(), layout, &dev)).into_dim::<IxD>();
                for uplo in [FlagUpLo::L, FlagUpLo::U] {
                    let packed_cpu = a_cpu.pack_tri(uplo);
                    let packed_dev = a_dev.pack_tri(uplo);
                    let tag = format!("{device_order:?} {} {} {shape:?} {uplo:?}", if *is_c { "C" } else { "F" }, $tag);
                    assert_eq!(packed_dev.shape(), packed_cpu.shape(), "{tag}: packed shape");
                    assert_eq!(host_nd(&packed_dev), packed_cpu.to_contig(RowMajor).raw().to_vec(), "{tag}: pack");
                    for symm in [FlagSymm::Sy, FlagSymm::He, FlagSymm::Ay, FlagSymm::Ah, FlagSymm::N] {
                        let ur_cpu = packed_cpu.unpack_tri(uplo, symm);
                        let ur_dev = packed_dev.unpack_tri(uplo, symm);
                        assert_eq!(ur_dev.shape(), ur_cpu.shape(), "{tag} {symm:?}: unpacked shape");
                        assert_eq!(
                            host_nd(&ur_dev),
                            ur_cpu.to_contig(RowMajor).raw().to_vec(),
                            "{tag} {symm:?}: unpack"
                        );
                    }
                }
            }
        }
    }};
}

/// Both device orders with mixed C/F layout preferences, for f64 and c64.
#[test]
fn tri_pack_unpack_orders_and_layouts() {
    require_device!();
    tri_pack_unpack_orders_case!(|re: f64, _im: f64| re, "f64");
    tri_pack_unpack_orders_case!(|re: f64, im: f64| Complex::new(re, im), "c64");
}

/// The pack/unpack view matrix over one dtype (see `tri_pack_unpack_dtype_vs_cpu`
/// for the value recipe): a stepped rest axis, a reversed (negative-stride)
/// matrix axis and a broadcast rest axis, plus a strided packed input for
/// unpack. Both device orders.
macro_rules! tri_pack_unpack_strided_views_case {
    ($mk:expr, $tag:expr) => {{
        let n = 3usize;
        let batch = 2usize;
        let plen = n * (n + 1) / 2;
        let mk = $mk;
        let data: Vec<_> = (0..batch * n * n).map(|i| mk(i as f64 - 5.5, 2.0 * (i as f64) - 11.0)).collect();
        for device_order in [RowMajor, ColMajor] {
            let mut dev = DeviceCuda::default();
            dev.set_default_order(device_order);
            let mut cpu = DeviceCpuSerial::default();
            cpu.set_default_order(device_order);
            // the base follows the device's canonical form (matrix block
            // trailing under row-major, leading under col-major), with the
            // matching and the contradictory layout preference
            let layout = match device_order {
                RowMajor => [batch, n, n].to_vec().c(),
                ColMajor => [n, n, batch].to_vec().f(),
            };
            let a_cpu = rt::asarray((data.clone(), layout.clone(), &cpu)).into_dim::<IxD>();
            let a_dev = rt::asarray((data.clone(), layout, &dev)).into_dim::<IxD>();
            let av_cpu = a_cpu.view();
            let av_dev = a_dev.view();
            // long-lived bindings for the broadcast-rest views
            let (single_cpu, single_dev, bcast_shape) = match device_order {
                RowMajor => (av_cpu.i((0, .., ..)), av_dev.i((0, .., ..)), vec![batch, n, n]),
                ColMajor => (av_cpu.i((.., .., 0)), av_dev.i((.., .., 0)), vec![n, n, batch]),
            };
            let bcast_cpu = single_cpu.to_broadcast(bcast_shape.clone());
            let bcast_dev = single_dev.to_broadcast(bcast_shape);
            for case in 0..3usize {
                let (view_cpu, view_dev) = match (device_order, case) {
                    // stepped rest axis (stride 2)
                    (RowMajor, 0) => (av_cpu.i((slice!(0, None, 2), .., ..)), av_dev.i((slice!(0, None, 2), .., ..))),
                    (ColMajor, 0) => (av_cpu.i((.., .., slice!(0, None, 2))), av_dev.i((.., .., slice!(0, None, 2)))),
                    // reversed matrix axis: a negative matrix stride
                    (RowMajor, 1) => {
                        (av_cpu.i((.., .., slice!(None, None, -1))), av_dev.i((.., .., slice!(None, None, -1))))
                    },
                    (ColMajor, 1) => {
                        (av_cpu.i((slice!(None, None, -1), .., ..)), av_dev.i((slice!(None, None, -1), .., ..)))
                    },
                    // broadcast rest axis: one matrix packed into every batch slot
                    (_, _) => (bcast_cpu.view(), bcast_dev.view()),
                };
                assert_eq!(view_dev.shape(), view_cpu.shape(), "{device_order:?} case {case} {}: shape", $tag);
                for uplo in [FlagUpLo::L, FlagUpLo::U] {
                    let packed_cpu = view_cpu.pack_tri(uplo);
                    let packed_dev = view_dev.pack_tri(uplo);
                    let tag = format!("{device_order:?} case {case} {} {uplo:?}", $tag);
                    assert_eq!(host_nd(&packed_dev), packed_cpu.to_contig(RowMajor).raw().to_vec(), "{tag}: pack");
                    for symm in [FlagSymm::He, FlagSymm::N] {
                        let ur_cpu = packed_cpu.unpack_tri(uplo, symm);
                        let ur_dev = packed_dev.unpack_tri(uplo, symm);
                        assert_eq!(
                            host_nd(&ur_dev),
                            ur_cpu.to_contig(RowMajor).raw().to_vec(),
                            "{tag} {symm:?}: unpack"
                        );
                    }
                }
            }

            // strided packed input: every second slot of a longer buffer, on
            // both devices; `Ah`/`N` walk the opposite triangle and their zero
            // fill must survive the non-contiguous packed axis
            let packed_cpu = a_cpu.pack_tri(FlagUpLo::L);
            let packed_dev = a_dev.pack_tri(FlagUpLo::L);
            let big = match device_order {
                RowMajor => [batch, 2 * plen],
                ColMajor => [2 * plen, batch],
            };
            // (the packed axis is the last dim under row-major, the first
            // under col-major, matching each device's canonical form)
            let big_vals: Vec<_> = (0..big[0] * big[1]).map(|i| mk(i as f64, -(i as f64))).collect();
            let mut big_cpu = rt::asarray((big_vals.clone(), big.to_vec().c(), &cpu)).into_dim::<IxD>();
            let mut big_dev = rt::asarray((big_vals, big.to_vec().c(), &dev)).into_dim::<IxD>();
            {
                let (mut dst_cpu, mut dst_dev) = match device_order {
                    RowMajor => (big_cpu.i_mut((.., slice!(0, None, 2))), big_dev.i_mut((.., slice!(0, None, 2)))),
                    ColMajor => (big_cpu.i_mut((slice!(0, None, 2), ..)), big_dev.i_mut((slice!(0, None, 2), ..))),
                };
                dst_cpu.assign(&packed_cpu);
                dst_dev.assign(&packed_dev);
            }
            let (vs_cpu, vs_dev) = match device_order {
                RowMajor => (big_cpu.i((.., slice!(0, None, 2))), big_dev.i((.., slice!(0, None, 2)))),
                ColMajor => (big_cpu.i((slice!(0, None, 2), ..)), big_dev.i((slice!(0, None, 2), ..))),
            };
            for symm in [FlagSymm::He, FlagSymm::Ah, FlagSymm::N] {
                let ur_cpu = vs_cpu.unpack_tri(FlagUpLo::L, symm);
                let ur_dev = vs_dev.unpack_tri(FlagUpLo::L, symm);
                assert_eq!(
                    host_nd(&ur_dev),
                    ur_cpu.to_contig(RowMajor).raw().to_vec(),
                    "{device_order:?} {}: strided packed input {symm:?}",
                    $tag
                );
            }

            // reversed (negative-stride) packed axis: a contiguous packed
            // buffer read back through a reversed view, on both devices
            let sq = match device_order {
                RowMajor => [batch, plen],
                ColMajor => [plen, batch],
            };
            let packed_vals = packed_cpu.raw().to_vec();
            let sq_cpu = rt::asarray((packed_vals.clone(), sq.to_vec().c(), &cpu)).into_dim::<IxD>();
            let sq_dev = rt::asarray((packed_vals, sq.to_vec().c(), &dev)).into_dim::<IxD>();
            let (vr_cpu, vr_dev) = match device_order {
                RowMajor => (sq_cpu.i((.., slice!(None, None, -1))), sq_dev.i((.., slice!(None, None, -1)))),
                ColMajor => (sq_cpu.i((slice!(None, None, -1), ..)), sq_dev.i((slice!(None, None, -1), ..))),
            };
            for symm in [FlagSymm::He, FlagSymm::N] {
                let ur_cpu = vr_cpu.unpack_tri(FlagUpLo::L, symm);
                let ur_dev = vr_dev.unpack_tri(FlagUpLo::L, symm);
                assert_eq!(
                    host_nd(&ur_dev),
                    ur_cpu.to_contig(RowMajor).raw().to_vec(),
                    "{device_order:?} {}: reversed packed input {symm:?}",
                    $tag
                );
            }
        }
    }};
}

/// Arbitrary, negative and broadcast input strides, for f64 and c64.
#[test]
fn tri_pack_unpack_strided_views() {
    require_device!();
    tri_pack_unpack_strided_views_case!(|re: f64, _im: f64| re, "f64");
    tri_pack_unpack_strided_views_case!(|re: f64, im: f64| Complex::new(re, im), "c64");
}

/// The sentinel `_with_output` matrix over one dtype: a destination of
/// exactly the output shape with negative-step matrix axes (an arbitrary,
/// non-contiguous window), for unpack; a stepped window of a padded sentinel
/// buffer for pack. Every covered element must be rewritten (the `N` zeros,
/// the `Ay`/`Ah` zero diagonals and the opposite-triangle mirrors all become
/// visible); uncovered slots keep the sentinel.
macro_rules! tri_pack_unpack_sentinel_case {
    ($mk:expr, $sent:expr, $tag:expr) => {{
        let n = 3usize;
        let batch = 2usize;
        let n_tp = n * (n + 1) / 2;
        let mk = $mk;
        let data: Vec<_> = (0..batch * n * n).map(|i| mk(i as f64 - 5.5, 2.0 * (i as f64) - 11.0)).collect();
        for device_order in [RowMajor, ColMajor] {
            let mut dev = DeviceCuda::default();
            dev.set_default_order(device_order);
            let mut cpu = DeviceCpuSerial::default();
            cpu.set_default_order(device_order);
            let layout = match device_order {
                RowMajor => [batch, n, n].to_vec().c(),
                ColMajor => [n, n, batch].to_vec().f(),
            };
            let a_cpu = rt::asarray((data.clone(), layout.clone(), &cpu)).into_dim::<IxD>();
            let a_dev = rt::asarray((data.clone(), layout, &dev)).into_dim::<IxD>();
            let packed_cpu = a_cpu.pack_tri(FlagUpLo::L);
            let packed_dev = a_dev.pack_tri(FlagUpLo::L);

            // unpack into a sentinel buffer of exactly the output shape
            let dst_shape: Vec<usize> = match device_order {
                RowMajor => vec![batch, n, n],
                ColMajor => vec![n, n, batch],
            };
            let fill: Vec<_> = vec![$sent; dst_shape.iter().product::<usize>()];
            let mut dst_cpu = rt::asarray((fill.clone(), dst_shape.clone().c(), &cpu)).into_dim::<IxD>();
            let mut dst_dev = rt::asarray((fill, dst_shape.c(), &dev)).into_dim::<IxD>();
            // the negative steps ride the matrix axes, which are the trailing
            // two under a row-major device and the leading two under col-major
            let (mut win_cpu, mut win_dev) = match device_order {
                RowMajor => (
                    dst_cpu.i_mut((.., slice!(None, None, -1), slice!(None, None, -1))),
                    dst_dev.i_mut((.., slice!(None, None, -1), slice!(None, None, -1))),
                ),
                ColMajor => (
                    dst_cpu.i_mut((slice!(None, None, -1), slice!(None, None, -1), ..)),
                    dst_dev.i_mut((slice!(None, None, -1), slice!(None, None, -1), ..)),
                ),
            };
            for symm in [FlagSymm::Sy, FlagSymm::He, FlagSymm::Ay, FlagSymm::Ah, FlagSymm::N] {
                packed_cpu.unpack_tri_with_output_f(FlagUpLo::L, symm, &mut win_cpu).rstsr_unwrap();
                packed_dev.unpack_tri_with_output_f(FlagUpLo::L, symm, &mut win_dev).rstsr_unwrap();
                let got = host_nd(&win_dev);
                assert_eq!(
                    got,
                    win_cpu.to_contig(RowMajor).raw().to_vec(),
                    "{device_order:?} {}: unpack window {symm:?}",
                    $tag
                );
                assert!(
                    !got.iter().any(|x| *x == $sent),
                    "{device_order:?} {}: sentinel survived the unpack window {symm:?}",
                    $tag
                );
            }
            drop(win_cpu);
            drop(win_dev);

            // pack: destination = a stepped window of a padded sentinel buffer
            let pad_p: Vec<usize> = match device_order {
                RowMajor => vec![batch, 2 * n_tp],
                ColMajor => vec![2 * n_tp, batch],
            };
            let fill_p: Vec<_> = vec![$sent; pad_p.iter().product::<usize>()];
            let mut dp_cpu = rt::asarray((fill_p.clone(), pad_p.c(), &cpu)).into_dim::<IxD>();
            let mut dp_dev = rt::asarray((fill_p, pad_p.c(), &dev)).into_dim::<IxD>();
            let odd = match device_order {
                RowMajor => {
                    let mut win_cpu = dp_cpu.i_mut((.., slice!(0, None, 2)));
                    let mut win_dev = dp_dev.i_mut((.., slice!(0, None, 2)));
                    a_cpu.pack_tri_with_output_f(FlagUpLo::L, &mut win_cpu).rstsr_unwrap();
                    a_dev.pack_tri_with_output_f(FlagUpLo::L, &mut win_dev).rstsr_unwrap();
                    let got = host_nd(&win_dev);
                    assert_eq!(
                        got,
                        win_cpu.to_contig(RowMajor).raw().to_vec(),
                        "{device_order:?} {}: packed window",
                        $tag
                    );
                    assert!(
                        !got.iter().any(|x| *x == $sent),
                        "{device_order:?} {}: sentinel survived the pack window",
                        $tag
                    );
                    dp_dev.i((0, slice!(1, None, 2))).to_vec()
                },
                ColMajor => {
                    let mut win_cpu = dp_cpu.i_mut((slice!(0, None, 2), ..));
                    let mut win_dev = dp_dev.i_mut((slice!(0, None, 2), ..));
                    a_cpu.pack_tri_with_output_f(FlagUpLo::L, &mut win_cpu).rstsr_unwrap();
                    a_dev.pack_tri_with_output_f(FlagUpLo::L, &mut win_dev).rstsr_unwrap();
                    let got = host_nd(&win_dev);
                    assert_eq!(
                        got,
                        win_cpu.to_contig(RowMajor).raw().to_vec(),
                        "{device_order:?} {}: packed window",
                        $tag
                    );
                    assert!(
                        !got.iter().any(|x| *x == $sent),
                        "{device_order:?} {}: sentinel survived the pack window",
                        $tag
                    );
                    dp_dev.i((slice!(1, None, 2), 0)).to_vec()
                },
            };
            // the odd slots (outside the stepped window) keep the sentinel
            assert!(odd.iter().all(|x| *x == $sent), "{device_order:?} {}: odd slots must keep the sentinel", $tag);

            // pack into a reversed (negative-stride) destination: a sentinel
            // buffer of exactly the packed shape whose single axis is walked
            // backwards, so every slot must be rewritten
            let rev_shape = match device_order {
                RowMajor => vec![batch, n_tp],
                ColMajor => vec![n_tp, batch],
            };
            let fill_r: Vec<_> = vec![$sent; rev_shape.iter().product::<usize>()];
            let mut dr_cpu = rt::asarray((fill_r.clone(), rev_shape.c(), &cpu)).into_dim::<IxD>();
            let mut dr_dev = rt::asarray((fill_r, rev_shape.c(), &dev)).into_dim::<IxD>();
            let (mut rwin_cpu, mut rwin_dev) = match device_order {
                RowMajor => (dr_cpu.i_mut((.., slice!(None, None, -1))), dr_dev.i_mut((.., slice!(None, None, -1)))),
                ColMajor => (dr_cpu.i_mut((slice!(None, None, -1), ..)), dr_dev.i_mut((slice!(None, None, -1), ..))),
            };
            a_cpu.pack_tri_with_output_f(FlagUpLo::L, &mut rwin_cpu).rstsr_unwrap();
            a_dev.pack_tri_with_output_f(FlagUpLo::L, &mut rwin_dev).rstsr_unwrap();
            let got_r = host_nd(&rwin_dev);
            assert_eq!(
                got_r,
                rwin_cpu.to_contig(RowMajor).raw().to_vec(),
                "{device_order:?} {}: reversed packed destination",
                $tag
            );
            assert!(
                !got_r.iter().any(|x| *x == $sent),
                "{device_order:?} {}: sentinel survived the reversed pack destination",
                $tag
            );
            drop(rwin_cpu);
            drop(rwin_dev);
        }
    }};
}

/// Sentinel-prefilled `_with_output` destinations, for f64 and c64.
#[test]
fn tri_pack_unpack_with_output_sentinel() {
    require_device!();
    tri_pack_unpack_sentinel_case!(|re: f64, _im: f64| re, -777.0f64, "f64");
    tri_pack_unpack_sentinel_case!(|re: f64, im: f64| Complex::new(re, im), Complex::new(-777.0, 999.0), "c64");
}

/// A broadcast output is refused before anything is written (the core-level
/// guard, exercised through the CUDA device).
#[test]
fn tri_pack_unpack_broadcast_output_refused() {
    require_device!();
    let dev = DeviceCuda::default();
    let packed = rt::arange((0.0f64, 6.0, 1.0, &dev));
    let (storage, _) = rt::zeros(([1], &dev)).into_raw_parts();
    let mut broadcast = Tensor::<f64, DeviceCuda, IxD>::new(storage, Layout::new(vec![3, 3], vec![0, 0], 0).unwrap());
    assert!(
        rt::unpack_tri_with_output_f(&packed, FlagUpLo::L, FlagSymm::Sy, &mut broadcast).is_err(),
        "broadcast unpack output must be refused"
    );
    let a = rt::arange((0.0f64, 9.0, 1.0, &dev)).into_shape([3, 3]).into_dim::<IxD>();
    let (storage, _) = rt::zeros(([1], &dev)).into_raw_parts();
    let mut broadcast_p = Tensor::<f64, DeviceCuda, IxD>::new(storage, Layout::new(vec![6], vec![0], 0).unwrap());
    assert!(
        rt::pack_tri_with_output_f(&a, FlagUpLo::L, &mut broadcast_p).is_err(),
        "broadcast pack output must be refused"
    );
}

/// Zero batch and empty `n = 0` blocks, under both device default orders
/// (the square block trailing under row-major, leading under col-major), with
/// and without a provided output: nothing runs, the shapes round-trip.
#[test]
fn tri_pack_unpack_zero_batch_and_empty() {
    require_device!();
    for device_order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::default();
        dev.set_default_order(device_order);
        let mut cpu = DeviceCpuSerial::default();
        cpu.set_default_order(device_order);
        let cases: Vec<(&[usize], &[usize])> = match device_order {
            RowMajor => vec![(&[0usize, 3, 3], &[0usize, 6]), (&[2usize, 0, 0], &[2usize, 0])],
            ColMajor => vec![(&[3usize, 3, 0], &[6usize, 0]), (&[0usize, 0, 2], &[0usize, 2])],
        };
        for (shape, out_shape) in cases {
            let a_cpu = rt::asarray((Vec::<f64>::new(), shape.to_vec().c(), &cpu)).into_dim::<IxD>();
            let a_dev = rt::asarray((Vec::<f64>::new(), shape.to_vec().c(), &dev)).into_dim::<IxD>();
            let packed_cpu = a_cpu.pack_tri(FlagUpLo::L);
            let packed_dev = a_dev.pack_tri(FlagUpLo::L);
            assert_eq!(packed_dev.shape(), out_shape, "{device_order:?} {shape:?}: packed shape");
            assert_eq!(packed_dev.shape(), packed_cpu.shape(), "{device_order:?} {shape:?}: packed shape vs CPU");
            let ur_cpu = packed_cpu.unpack_tri(FlagUpLo::L, FlagSymm::Sy);
            let ur_dev = packed_dev.unpack_tri(FlagUpLo::L, FlagSymm::Sy);
            assert_eq!(ur_dev.shape().as_slice(), shape, "{device_order:?} {shape:?}: unpacked shape");
            assert_eq!(host_nd(&ur_dev), host_nd(&ur_cpu), "{device_order:?} {shape:?}: unpacked values");
            // _with_output variants run the same empty path
            let mut out_cpu = rt::zeros((out_shape.to_vec(), &cpu)).into_dim::<IxD>();
            let mut out_dev = rt::zeros((out_shape.to_vec(), &dev)).into_dim::<IxD>();
            a_cpu.pack_tri_with_output_f(FlagUpLo::L, &mut out_cpu.i_mut(..)).rstsr_unwrap();
            a_dev.pack_tri_with_output_f(FlagUpLo::L, &mut out_dev.i_mut(..)).rstsr_unwrap();
            assert_eq!(
                host_nd(&out_dev),
                host_nd(&out_cpu),
                "{device_order:?} {shape:?}: pack_with_output empty values"
            );
            let mut back_cpu = rt::zeros((shape.to_vec(), &cpu)).into_dim::<IxD>();
            let mut back_dev = rt::zeros((shape.to_vec(), &dev)).into_dim::<IxD>();
            packed_cpu.unpack_tri_with_output_f(FlagUpLo::L, FlagSymm::N, &mut back_cpu.i_mut(..)).rstsr_unwrap();
            packed_dev.unpack_tri_with_output_f(FlagUpLo::L, FlagSymm::N, &mut back_dev.i_mut(..)).rstsr_unwrap();
            assert_eq!(
                host_nd(&back_dev),
                host_nd(&back_cpu),
                "{device_order:?} {shape:?}: unpack_with_output empty values"
            );
        }
    }
}

/// The packed input is a temporary produced (and freed) on a foreign stream
/// while the unpacking kernel on the default stream is still pending: the
/// launch-time read event must order the producer's free behind the consumer
/// (the `foreign_stream_temporary_kernel_input_ordered` pattern).
#[test]
fn tri_foreign_stream_temporary_input_ordered() {
    require_device!();
    let dev_s0 = DeviceCuda::new(0);
    let dev_s2 = DeviceCuda::new_stream_with_ordinal(0);
    let n = 3usize;
    let batch = 64usize;
    let data: Vec<f64> = (0..batch * n * n).map(|i| i as f64 - 5.5).collect();
    // reference on the default stream, no frees involved
    let packed_ref = rt::asarray((data.clone(), [batch, n, n].c(), &dev_s0)).into_dim::<IxD>().pack_tri(FlagUpLo::L);
    let expected = host_nd(&packed_ref.unpack_tri(FlagUpLo::L, FlagSymm::He));
    // no syncs inside the loop: the S2 pack work and the churn reusing the
    // freed block run while the S0 unpack is still pending
    let outs: Vec<_> = (0..12)
        .map(|_| {
            let tmp_src = rt::asarray((data.clone(), [batch, n, n].c(), &dev_s2)).into_dim::<IxD>();
            // inline temporary: packed on S2, retagged to S0, dropped (free on
            // S2) at statement end while the S0 unpack is still pending
            let mut tmp = tmp_src.pack_tri(FlagUpLo::L);
            tmp.device_mut().set_stream(dev_s0.stream().clone());
            let out = tmp.unpack_tri(FlagUpLo::L, FlagSymm::He);
            drop(tmp);
            drop(tmp_src);
            let _churn =
                rt::asarray((data.clone(), [batch, n, n].c(), &dev_s2)).into_dim::<IxD>().pack_tri(FlagUpLo::L);
            out
        })
        .collect();
    for out in &outs {
        assert_eq!(host_nd(out), expected, "foreign-stream packed temporary consumed on the default stream");
    }
    dev_s0.synchronize();
    dev_s2.synchronize();
}

/// The unpack destination is allocated on the default stream with a pending
/// raw overwrite queued behind a host-callback stall; the kernel runs on a
/// foreign stream and must wait for that overwrite before writing (the
/// `vecdot_nonempty_from_dense_foreign_stream` pattern, for `unpack_tri`).
#[test]
fn tri_foreign_stream_output_ordered() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));
    let n = 3usize;
    let batch = 2usize;
    let data: Vec<f64> = (0..batch * n * n).map(|i| i as f64 - 5.5).collect();
    let packed_cpu =
        rt::asarray((data, [batch, n, n].c(), &DeviceCpuSerial::default())).into_dim::<IxD>().pack_tri(FlagUpLo::L);
    let want = host_nd(&packed_cpu.unpack_tri(FlagUpLo::L, FlagSymm::He));

    // input lives on the execution stream; the destination is allocated on stream 1
    let packed = rt::asarray((packed_cpu.raw().to_vec(), [batch, n * (n + 1) / 2].c(), &d2)).into_dim::<IxD>();
    // warm the kernel cache so the ordering probe launches immediately
    let mut warm = rt::zeros(([batch, n, n], &d1)).into_dim::<IxD>();
    packed.unpack_tri_with_output_f(FlagUpLo::L, FlagSymm::He, &mut warm.i_mut(..)).rstsr_unwrap();
    assert_eq!(host_nd(&warm), want, "warm-up");

    let mut c = rt::zeros(([batch, n, n], &d1)).into_dim::<IxD>();
    let stale = rt::full(([1], -1.0f64, &d1));
    let c_ptr = c.storage_mut().raw_mut().device_ptr_mut() as u64;
    let stale_ptr = stale.storage().raw().device_ptr() as u64;
    d1.synchronize();

    // hold stream 1 at a host callback, then queue a raw destination overwrite
    // behind it; only the kernel's destination ordering can make the stream-2
    // launch wait for that overwrite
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

    // destination allocation belongs to stream 1; the kernel executes on stream 2
    c.device_mut().set_stream(d2.stream().clone());
    packed.unpack_tri_with_output_f(FlagUpLo::L, FlagSymm::He, &mut c.i_mut(..)).rstsr_unwrap();
    let probe = d1.ordinal_obj().context().new_event(None).unwrap();
    probe.record(d2.stream().inner()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    while !probe.try_is_complete().unwrap() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let ran_before_release = probe.try_is_complete().unwrap();

    drop(release);
    assert!(!ran_before_release, "unpack ran before the destination allocation stream's pending write");
    assert_eq!(host_nd(&c), want, "foreign-stream unpack output ordering");
}

/* #endregion */
