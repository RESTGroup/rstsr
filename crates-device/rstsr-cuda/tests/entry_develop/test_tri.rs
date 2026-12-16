//! The `tril`/`triu` kernels against the CPU oracle: both matrix orders, the
//! strided and reversed operands (the line forms), the generic floor through a
//! doubly-strided `view_mut`, `k ∈ {-2, 0, 3}`, f64 and c64, and a stacked
//! (batched) operand — the building block of `cholesky`'s other-triangle
//! zeroing.

use crate::backend::prelude_dev::*;
use num::Complex;
use rstsr::prelude::*;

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
