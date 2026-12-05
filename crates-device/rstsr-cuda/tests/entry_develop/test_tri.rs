//! The `tril`/`triu` kernels against the CPU oracle: both matrix orders, the
//! strided (generic-floor) and reversed operands, `k ∈ {-2, 0, 3}`, f64 and
//! c64, and a stacked (batched) operand — the building block of
//! `cholesky`'s other-triangle zeroing.

use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;

/// Layout-ordered host values of a tensor (the house D2H gather).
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

fn order_layout(shape: [usize; 2], order: FlagOrder) -> Layout<Ix2> {
    match order {
        RowMajor => shape.c(),
        ColMajor => shape.f(),
    }
}

#[test]
fn tri_matches_cpu_f64() {
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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

                // strided operand: neither axis unit-strided — the generic floor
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
    if !is_available() {
        eprintln!("skipping: no CUDA device visible");
        return;
    }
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
                    // the generic floor: neither axis unit-strided
                    let ap = rt::asarray((strided.clone(), order_layout([6, 6], layout_order), &dev)).into_dim::<Ix2>();
                    let vs = ap.i((slice!(None, None, 2), slice!(None, None, 2)));
                    let apc =
                        rt::asarray((strided.clone(), order_layout([6, 6], layout_order), &cpu)).into_dim::<Ix2>();
                    let vsc = apc.i((slice!(None, None, 2), slice!(None, None, 2)));
                    let got = if lower { rt::tril((&vs, k)) } else { rt::triu((&vs, k)) };
                    assert_eq!(host_nd(&got), want(vsc.into_dim::<Ix2>(), k, lower), "strided, {tag}");
                }
            }
        }
    }
}
