//! Development tests for the unique family on CUDA and HIP.
//!
//! Device tests cover the 17 `CudaSortCmp` dtypes, CPU-authoritative ordering and
//! first-occurrence semantics, raw-bit specials, arbitrary layouts/broadcast/0-D/empty inputs,
//! direct validation/capacity/truncation contracts, tier/grid boundaries, complex first-occurrence
//! mapping (prepass, second argsort, rank, direct final emit), stream guards, pending producers and
//! `alloc_trace` buffer counts. Shared with HIP by symlink.

#![allow(clippy::type_complexity)]

use core::mem::MaybeUninit;

use crate::backend::dtype::{CudaDType, CudaSortCmp};
use crate::backend::prelude_dev::*;
use half::{bf16, f16};
use num::Complex;
use rstsr::prelude::*;

#[allow(non_camel_case_types)]
type c32 = Complex<f32>;
#[allow(non_camel_case_types)]
type c64 = Complex<f64>;

/* #region host helpers */

trait RawBits: Clone {
    fn raw_bits(&self) -> Vec<u64>;
}

macro_rules! raw_bits_int {
    ($($t:ty),* $(,)?) => {
        $(
            impl RawBits for $t {
                fn raw_bits(&self) -> Vec<u64> {
                    vec![*self as u64]
                }
            }
        )*
    };
}
raw_bits_int!(bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl RawBits for f32 {
    fn raw_bits(&self) -> Vec<u64> {
        vec![self.to_bits() as u64]
    }
}
impl RawBits for f64 {
    fn raw_bits(&self) -> Vec<u64> {
        vec![self.to_bits()]
    }
}
impl RawBits for f16 {
    fn raw_bits(&self) -> Vec<u64> {
        vec![self.to_bits() as u64]
    }
}
impl RawBits for bf16 {
    fn raw_bits(&self) -> Vec<u64> {
        vec![self.to_bits() as u64]
    }
}
impl RawBits for c32 {
    fn raw_bits(&self) -> Vec<u64> {
        vec![self.re.to_bits() as u64, self.im.to_bits() as u64]
    }
}
impl RawBits for c64 {
    fn raw_bits(&self) -> Vec<u64> {
        vec![self.re.to_bits(), self.im.to_bits()]
    }
}

fn assert_bits_eq<T: RawBits>(got: &[T], want: &[T], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: value length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.raw_bits(), w.raw_bits(), "{ctx}: value[{i}] bits");
    }
}

fn raw_bits_of<T: RawBits>(xs: &[T]) -> Vec<Vec<u64>> {
    xs.iter().map(RawBits::raw_bits).collect()
}

fn host_visit<T: Clone + CudaDType>(t: &Tensor<T, DeviceCuda, IxD>, order: FlagOrder) -> Vec<T> {
    let contig = t.to_contig(order);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

fn cpu_visit<T: Clone + Send + Sync + 'static>(t: &Tensor<T, DeviceCpuSerial, IxD>) -> Vec<T>
where
    DeviceCpuSerial: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    crate::host_nd(t)
}

fn cpu_unique_all<T>(visit: &[T], order: FlagOrder) -> (Vec<T>, Vec<usize>, Vec<usize>, Vec<usize>)
where
    T: Clone + PartialEq + Send + Sync + 'static,
    DeviceCpuSerial: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let mut cpu = DeviceCpuSerial::default();
    cpu.set_default_order(order);
    let a = rt::asarray((visit.to_vec(), [visit.len()], &cpu));
    let r = rt::unique_all(&a);
    (cpu_visit(&r.values), crate::host_nd(&r.indices), crate::host_nd(&r.inverse_indices), crate::host_nd(&r.counts))
}

fn check_gpu_against_cpu<T>(visit: &[T], order: FlagOrder, ctx: &str) -> (Vec<T>, Vec<usize>, Vec<usize>, Vec<usize>)
where
    T: CudaSortCmp + Clone + PartialEq + Send + Sync + 'static + RawBits,
    DeviceCuda: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
    DeviceCpuSerial: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(order);
    let a = rt::asarray((visit.to_vec(), [visit.len()], &dev));
    let r = rt::unique_all(&a);
    let u = r.values.size();
    let got = (
        host_visit(&r.values, order),
        host_visit(&r.indices, order),
        host_visit(&r.inverse_indices, order),
        host_visit(&r.counts, order),
    );
    let (want_v, want_i, want_inv, want_c) = cpu_unique_all(visit, order);
    assert_eq!(got.0.len(), want_v.len(), "{ctx}: u mismatch");
    assert_bits_eq(&got.0, &want_v, ctx);
    assert_eq!(got.1, want_i, "{ctx}: indices");
    assert_eq!(got.2, want_inv, "{ctx}: inverse");
    assert_eq!(got.3, want_c, "{ctx}: counts");
    assert_eq!(r.values.shape(), &[u], "{ctx}: values shape");
    assert_eq!(r.indices.shape(), &[u], "{ctx}: indices shape");
    assert_eq!(r.counts.shape(), &[u], "{ctx}: counts shape");
    assert_eq!(r.inverse_indices.shape(), &[visit.len()], "{ctx}: inverse shape");
    got
}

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

fn row_major_index(coords: &[usize], shape: &[usize]) -> usize {
    let mut lin = 0usize;
    for (c, d) in coords.iter().zip(shape.iter()) {
        lin = lin * d + c;
    }
    lin
}

/// Host logical row-major values arranged in a default-order contiguous buffer.
fn logical_to_memory<T: Clone>(logical: &[T], shape: &[usize], order: FlagOrder) -> Vec<T> {
    if logical.is_empty() {
        return Vec::new();
    }
    let mut mem = Vec::with_capacity(logical.len());
    for coords in visit_coords(shape, order) {
        mem.push(logical[row_major_index(&coords, shape)].clone());
    }
    mem
}

/// Row-major logical values scattered into raw memory at the addresses `(shape, strides, offset)`
/// name.
fn memory_with_layout<T: Clone>(logical: &[T], shape: &[usize], strides: &[isize], offset: usize, fill: T) -> Vec<T> {
    let layout = Layout::<IxD>::new(shape.to_vec(), strides.to_vec(), offset).unwrap();
    let (_, upper) = layout.bounds_index().unwrap();
    let mut raw = vec![fill; upper];
    for (lin, coords) in visit_coords(shape, RowMajor).into_iter().enumerate() {
        let mut off = offset as isize;
        for (c, s) in coords.iter().zip(strides.iter()) {
            off += *c as isize * *s;
        }
        raw[off as usize] = logical[lin].clone();
    }
    raw
}

/// Logical values read in the device default-order visit sequence from a raw memory/layout.
fn visit_sequence_from_raw<T: Clone>(
    raw: &[T],
    shape: &[usize],
    strides: &[isize],
    offset: usize,
    order: FlagOrder,
) -> Vec<T> {
    visit_coords(shape, order)
        .into_iter()
        .map(|coords| {
            let mut off = offset as isize;
            for (c, s) in coords.iter().zip(strides.iter()) {
                off += *c as isize * *s;
            }
            raw[off as usize].clone()
        })
        .collect()
}

fn layout_is_contig_order(layout: &Layout<IxD>, shape: &[usize], order: FlagOrder) -> bool {
    let want = shape.to_vec().new_contig(None, order);
    layout.shape().as_slice() == shape && layout.stride() == want.stride() && layout.offset() == 0
}

fn raw_mut_uninit<T: CudaDType>(t: &mut Tensor<T, DeviceCuda, IxD>) -> &mut CudaBuffer<MaybeUninit<T>> {
    let ptr = t.raw_mut() as *mut CudaBuffer<T> as *mut CudaBuffer<MaybeUninit<T>>;
    unsafe { &mut *ptr }
}

fn raw_host<T: Clone + CudaDType>(t: &Tensor<T, DeviceCuda, IxD>) -> Vec<T> {
    DeviceToCpuAPI::<T>::to_cpu_vec(t.storage()).rstsr_unwrap()
}

fn direct_all<T>(
    dev: &DeviceCuda,
    input: &CudaBuffer<T>,
    la: &Layout<IxD>,
    cap: usize,
    order: FlagOrder,
) -> Result<(
    usize,
    Tensor<T, DeviceCuda, IxD>,
    Tensor<usize, DeviceCuda, IxD>,
    Tensor<usize, DeviceCuda, IxD>,
    Tensor<usize, DeviceCuda, IxD>,
)>
where
    T: CudaSortCmp + Clone + Send + Sync + 'static,
    DeviceCuda: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>,
{
    let mut vs = <DeviceCuda as DeviceCreationAnyAPI<T>>::uninit_impl(dev, cap)?;
    let mut is = <DeviceCuda as DeviceCreationAnyAPI<usize>>::uninit_impl(dev, cap)?;
    let mut invs = <DeviceCuda as DeviceCreationAnyAPI<usize>>::uninit_impl(dev, cap)?;
    let mut cs = <DeviceCuda as DeviceCreationAnyAPI<usize>>::uninit_impl(dev, cap)?;
    let u = dev.unique_all(input, la, vs.raw_mut(), is.raw_mut(), invs.raw_mut(), cs.raw_mut())?;
    assert_eq!(vs.raw().len(), u, "values truncated to u");
    assert_eq!(is.raw().len(), u, "indices truncated to u");
    assert_eq!(cs.raw().len(), u, "counts truncated to u");
    assert_eq!(invs.raw().len(), la.size(), "inverse truncated to n");
    let vst = unsafe { <DeviceCuda as DeviceCreationAnyAPI<T>>::assume_init_impl(vs)? };
    let ist = unsafe { <DeviceCuda as DeviceCreationAnyAPI<usize>>::assume_init_impl(is)? };
    let invst = unsafe { <DeviceCuda as DeviceCreationAnyAPI<usize>>::assume_init_impl(invs)? };
    let cst = unsafe { <DeviceCuda as DeviceCreationAnyAPI<usize>>::assume_init_impl(cs)? };
    let values = Tensor::new_f(vst, vec![u].new_contig(None, order))?;
    let indices = Tensor::new_f(ist, vec![u].new_contig(None, order))?;
    let counts = Tensor::new_f(cst, vec![u].new_contig(None, order))?;
    let inverse = Tensor::new_f(invst, la.shape().clone().new_contig(None, order))?;
    Ok((u, values, indices, inverse, counts))
}

fn direct_values<T>(
    dev: &DeviceCuda,
    input: &CudaBuffer<T>,
    la: &Layout<IxD>,
    cap: usize,
    order: FlagOrder,
) -> Result<(usize, Tensor<T, DeviceCuda, IxD>)>
where
    T: CudaSortCmp + Clone + Send + Sync + 'static,
    DeviceCuda: DeviceAPI<T>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceCreationAnyAPI<T>
        + OpUniqueAPI<T, IxD>,
{
    let mut vs = <DeviceCuda as DeviceCreationAnyAPI<T>>::uninit_impl(dev, cap)?;
    let u = dev.unique_values(input, la, vs.raw_mut())?;
    assert_eq!(vs.raw().len(), u, "values truncated to u");
    let vst = unsafe { <DeviceCuda as DeviceCreationAnyAPI<T>>::assume_init_impl(vs)? };
    Ok((u, Tensor::new_f(vst, vec![u].new_contig(None, order))?))
}

/// Wrapper comparison on paired tensors with the same logical values and default order.
fn compare_wrapper_pair<T, Ag, Ac>(ag: Ag, ac: Ac, order: FlagOrder, ctx: &str)
where
    T: CudaSortCmp + Clone + PartialEq + Send + Sync + 'static + RawBits,
    Ag: TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    Ac: TensorViewAPI<Type = T, Backend = DeviceCpuSerial, Dim = IxD>,
    DeviceCuda: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
    DeviceCpuSerial: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let rg = rt::unique_all(ag.view());
    let rc = rt::unique_all(ac.view());
    let shape: Vec<usize> = ag.view().layout().shape().clone();
    let gv: Vec<T> = crate::host_nd(&rg.values);
    let cv: Vec<T> = crate::host_nd(&rc.values);
    assert_bits_eq(&gv, &cv, ctx);
    for (name, gl, cl) in [
        ("indices", rg.indices.layout(), rc.indices.layout()),
        ("counts", rg.counts.layout(), rc.counts.layout()),
        ("inverse", rg.inverse_indices.layout(), rc.inverse_indices.layout()),
    ] {
        assert_eq!(
            (gl.shape(), gl.stride(), gl.offset()),
            (cl.shape(), cl.stride(), cl.offset()),
            "{ctx}: {name} layout"
        );
    }
    assert_eq!(crate::host_nd(&rg.indices), crate::host_nd(&rc.indices), "{ctx}: indices");
    assert_eq!(crate::host_nd(&rg.counts), crate::host_nd(&rc.counts), "{ctx}: counts");
    assert_eq!(crate::host_nd(&rg.inverse_indices), crate::host_nd(&rc.inverse_indices), "{ctx}: inverse logical");
    let u = gv.len();
    assert!(layout_is_contig_order(rg.values.layout(), &[u], order), "{ctx}: values layout");
    assert!(layout_is_contig_order(rg.indices.layout(), &[u], order), "{ctx}: indices layout");
    assert!(layout_is_contig_order(rg.counts.layout(), &[u], order), "{ctx}: counts layout");
    assert!(layout_is_contig_order(rg.inverse_indices.layout(), &shape, order), "{ctx}: inverse layout");
    // unique_counts / unique_inverse agree with unique_all.
    let vg = rt::unique_values(ag.view());
    assert_bits_eq(&crate::host_nd(&vg), &cv, ctx);
    assert_eq!(vg.shape(), &[u], "{ctx}: unique_values shape");
    assert!(layout_is_contig_order(vg.layout(), &[u], order), "{ctx}: unique_values layout");
    let cg = rt::unique_counts(ag.view());
    assert_bits_eq(&crate::host_nd(&cg.values), &cv, ctx);
    assert_eq!(crate::host_nd(&cg.counts), crate::host_nd(&rg.counts), "{ctx}: unique_counts");
    let ig = rt::unique_inverse(ag.view());
    assert_bits_eq(&crate::host_nd(&ig.values), &cv, ctx);
    assert_eq!(crate::host_nd(&ig.inverse_indices), crate::host_nd(&rg.inverse_indices), "{ctx}: unique_inverse");
}

/// Wrapper comparison on the same logical values and device default order: GPU vs CPU.
fn check_wrapper_orders<T>(shape: &[usize], logical: &[T], order: FlagOrder, ctx: &str)
where
    T: CudaSortCmp + Clone + PartialEq + Send + Sync + 'static + RawBits,
    DeviceCuda: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
    DeviceCpuSerial: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let mem = logical_to_memory(logical, shape, order);
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(order);
    let mut cpu = DeviceCpuSerial::default();
    cpu.set_default_order(order);
    let ag = rt::asarray((mem.clone(), shape.to_vec(), &dev));
    let ac = rt::asarray((mem, shape.to_vec(), &cpu));
    compare_wrapper_pair(ag, ac, order, ctx);
}

/* #endregion */

/* #region alloc_trace witnesses */

#[cfg(feature = "alloc_trace")]
#[test]
fn unique_alloc_trace_witnesses() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let a = rt::tensor_from_nested!([[3_i32, 1, 3, 2], [1, 2, 2, 0]], &dev);
    let c = rt::asarray((
        vec![
            c64::new(2.0, 0.0),
            c64::new(1.0, 0.0),
            c64::new(2.0, 0.0),
            c64::new(0.0, -0.0),
            c64::new(-0.0, 0.0),
            c64::new(1.0, 0.0),
        ],
        &dev,
    ));

    // Wrapper ownership: outputs only (scratch and aliases released on return).
    witness!(1, "unique_values keeps one output buffer", rt::unique_values(&a));
    witness!(2, "unique_counts keeps two output buffers", rt::unique_counts(&a));
    witness!(2, "unique_inverse keeps two output buffers", rt::unique_inverse(&a));
    witness!(4, "unique_all keeps four output buffers", rt::unique_all(&a));
    witness!(1, "complex unique_values keeps one output buffer", rt::unique_values(&c));
    witness!(2, "complex unique_counts keeps two output buffers", rt::unique_counts(&c));
    witness!(2, "complex unique_inverse keeps two output buffers", rt::unique_inverse(&c));
    witness!(4, "complex unique_all keeps four output buffers", rt::unique_all(&c));
    witness!(4, "associated unique_all keeps four output buffers", a.unique_all());
    witness!(1, "associated unique_values keeps one output buffer", c.unique_values());

    // n == 1 keeps the four outputs; empty inputs keep four zero-length output buffers.
    let one = rt::asarray((vec![7_i32], &dev));
    witness!(4, "n=1 unique_all keeps four output buffers", rt::unique_all(&one));
    let empty: Tensor<i32, _, IxD> = rt::zeros(([2usize, 0], &dev));
    witness!(1, "empty unique_values keeps one zero-length buffer", rt::unique_values(&empty));
    witness!(2, "empty unique_counts keeps two zero-length buffers", rt::unique_counts(&empty));
    witness!(2, "empty unique_inverse keeps two zero-length buffers", rt::unique_inverse(&empty));
    witness!(4, "empty unique_all keeps four zero-length buffers", rt::unique_all(&empty));

    // Direct calls: caller owns the outputs, so only transient scratch remains; the call must
    // hold no logical scratch after return (witness delta 0) for both routes and for empty inputs.
    let la = Layout::<IxD>::new(vec![2, 4], vec![4, 1], 0).unwrap();
    {
        let mut v = canary_i32(&dev, 8, -777);
        let mut i = canary_usize(&dev, 8, usize::MAX - 1);
        let mut inv = canary_usize(&dev, 8, usize::MAX - 1);
        let mut cc = canary_usize(&dev, 8, usize::MAX - 1);
        witness!(
            0,
            "direct unique_all releases scratch",
            Box::new(
                dev.unique_all(
                    a.raw(),
                    &la,
                    raw_mut_uninit(&mut v),
                    raw_mut_uninit(&mut i),
                    raw_mut_uninit(&mut inv),
                    raw_mut_uninit(&mut cc)
                )
                .unwrap()
            )
        );
    }
    {
        let mut v = canary_i32(&dev, 8, -777);
        witness!(
            0,
            "direct unique_values releases scratch",
            Box::new(dev.unique_values(a.raw(), &la, raw_mut_uninit(&mut v)).unwrap())
        );
    }
    {
        let la_c = Layout::<IxD>::new(vec![6], vec![1], 0).unwrap();
        let mut v = rt::asarray((vec![c64::new(-9.0, -9.0); 6], &dev));
        let mut i = canary_usize(&dev, 6, usize::MAX - 1);
        let mut inv = canary_usize(&dev, 6, usize::MAX - 1);
        let mut cc = canary_usize(&dev, 6, usize::MAX - 1);
        witness!(
            0,
            "direct complex unique_all releases scratch",
            Box::new(
                dev.unique_all(
                    c.raw(),
                    &la_c,
                    raw_mut_uninit(&mut v),
                    raw_mut_uninit(&mut i),
                    raw_mut_uninit(&mut inv),
                    raw_mut_uninit(&mut cc)
                )
                .unwrap()
            )
        );
    }
    {
        let empty_buf = rt::asarray((Vec::<i32>::new(), &dev));
        let empty_la = unsafe { Layout::<IxD>::new_unchecked(vec![2, 0], vec![0, 0], 0) };
        let mut v = canary_i32(&dev, 4, -777);
        let mut i = canary_usize(&dev, 4, usize::MAX - 1);
        let mut inv = canary_usize(&dev, 4, usize::MAX - 1);
        let mut cc = canary_usize(&dev, 4, usize::MAX - 1);
        witness!(
            0,
            "direct empty unique_all allocates nothing",
            Box::new(
                dev.unique_all(
                    empty_buf.raw(),
                    &empty_la,
                    raw_mut_uninit(&mut v),
                    raw_mut_uninit(&mut i),
                    raw_mut_uninit(&mut inv),
                    raw_mut_uninit(&mut cc)
                )
                .unwrap()
            )
        );
        let huge = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0) };
        let mut v = canary_i32(&dev, 4, -777);
        witness!(
            0,
            "direct huge-empty unique_values allocates nothing",
            Box::new(dev.unique_values(empty_buf.raw(), &huge, raw_mut_uninit(&mut v)).unwrap())
        );
    }

    // Host-validation errors allocate nothing: structural, capacity, and bounds classes.
    {
        let overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 4], vec![1, 1], 0) };
        let mut v = canary_i32(&dev, 8, -777);
        let mut i = canary_usize(&dev, 8, usize::MAX - 1);
        let mut inv = canary_usize(&dev, 8, usize::MAX - 1);
        let mut cc = canary_usize(&dev, 8, usize::MAX - 1);
        witness!(
            0,
            "overlap error allocates nothing",
            dev.unique_all(
                a.raw(),
                &overlap,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut cc)
            )
            .unwrap_err()
        );
        let rank = unsafe { Layout::<IxD>::new_unchecked(vec![2, 4], vec![1], 0) };
        witness!(
            0,
            "rank-mismatch error allocates nothing",
            dev.unique_values(a.raw(), &rank, raw_mut_uninit(&mut v)).unwrap_err()
        );
        let mut cc = canary_usize(&dev, 8, usize::MAX - 1);
        let mut small_v = canary_i32(&dev, 7, -777);
        witness!(
            0,
            "capacity error allocates nothing",
            dev.unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut small_v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut cc)
            )
            .unwrap_err()
        );
        let short = rt::asarray((vec![0_i32; 5], &dev));
        let mut v = canary_i32(&dev, 8, -777);
        let mut i = canary_usize(&dev, 8, usize::MAX - 1);
        let mut inv = canary_usize(&dev, 8, usize::MAX - 1);
        let mut cc = canary_usize(&dev, 8, usize::MAX - 1);
        witness!(
            0,
            "bounds error allocates nothing",
            dev.unique_all(
                short.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut cc)
            )
            .unwrap_err()
        );
    }

    // Churn: repeated wrapper/direct calls and errors return to the baseline live-buffer count.
    let raw: Vec<i32> = (0..1024).map(|i| (i * 37 + 11) % 257).collect();
    let churn = rt::asarray((raw, [1024usize], &dev));
    let la_churn = churn.layout().clone();
    let baseline = crate::witness_live();
    for _ in 0..3 {
        drop(rt::unique_all(&churn));
        drop(rt::unique_values(&churn));
        drop(rt::unique_counts(&churn));
        drop(rt::unique_inverse(&churn));
        drop(rt::unique_all(&c));
        let mut v = canary_i32(&dev, 1024, -777);
        let mut i = canary_usize(&dev, 1024, usize::MAX - 1);
        let mut inv = canary_usize(&dev, 1024, usize::MAX - 1);
        let mut cc = canary_usize(&dev, 1024, usize::MAX - 1);
        dev.unique_all(
            churn.raw(),
            &la_churn,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut cc),
        )
        .unwrap();
        let overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 512], vec![1, 1], 0) };
        let mut v = canary_i32(&dev, 1024, -777);
        dev.unique_values(churn.raw(), &overlap, raw_mut_uninit(&mut v)).unwrap_err();
    }
    assert_eq!(crate::witness_live(), baseline, "unique churn did not return to baseline");
}

/* #endregion */

/* #region smoke and dtype sweep */

#[test]
fn unique_smoke_public_wrappers() {
    require_device!();
    let dev = DeviceCuda::new(0);

    let a = rt::tensor_from_nested!([3_i32, 1, 3, 2, 1, 2, 2], &dev);
    let r = rt::unique_all(&a);
    assert_eq!(host_visit(&r.values, RowMajor), vec![1, 2, 3]);
    assert_eq!(host_visit(&r.indices, RowMajor), vec![1, 3, 0]);
    assert_eq!(host_visit(&r.counts, RowMajor), vec![2, 3, 2]);
    assert_eq!(host_visit(&r.inverse_indices, RowMajor), vec![2, 0, 2, 1, 0, 1, 1]);
    let (v, c): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = rt::unique_counts(&a).into();
    assert_eq!(host_visit(&v, RowMajor), vec![1, 2, 3]);
    assert_eq!(host_visit(&c, RowMajor), vec![2, 3, 2]);
    let (v, inv): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = a.unique_inverse().into();
    assert_eq!(host_visit(&v, RowMajor), vec![1, 2, 3]);
    assert_eq!(host_visit(&inv, RowMajor), vec![2, 0, 2, 1, 0, 1, 1]);
    assert_eq!(a.unique_values().to_vec(), vec![1, 2, 3]);
    assert_eq!(rt::unique_values(&a).shape(), &[3]);

    // complex: first occurrence, not sorted
    let z = rt::asarray((vec![c64::new(2.0, 0.0), c64::new(1.0, 0.0), c64::new(2.0, 0.0)], &dev));
    assert_eq!(host_visit(&rt::unique_values(&z), RowMajor), vec![c64::new(2.0, 0.0), c64::new(1.0, 0.0)]);
    let r = rt::unique_all(&z);
    assert_eq!(host_visit(&r.values, RowMajor), vec![c64::new(2.0, 0.0), c64::new(1.0, 0.0)]);
    assert_eq!(host_visit(&r.indices, RowMajor), vec![0, 1]);
    assert_eq!(host_visit(&r.inverse_indices, RowMajor), vec![0, 1, 0]);
    assert_eq!(host_visit(&r.counts, RowMajor), vec![2, 1]);

    // empty and 0-D
    let empty: Tensor<i32, _, IxD> = rt::zeros(([2usize, 0, 3], &dev));
    assert_eq!(rt::unique_values(&empty).shape(), &[0]);
    let re = rt::unique_all(&empty);
    assert_eq!(re.values.shape(), &[0]);
    assert_eq!(re.inverse_indices.shape(), &[2, 0, 3]);
    let scalar: Tensor<i32, _, IxD> = rt::full(([], 7_i32, &dev));
    let rs = rt::unique_all(&scalar);
    assert_eq!(host_visit(&rs.values, RowMajor), vec![7]);
    assert_eq!(host_visit(&rs.indices, RowMajor), vec![0]);
    assert_eq!(host_visit(&rs.counts, RowMajor), vec![1]);
    assert_eq!(rs.inverse_indices.shape().len(), 0);
    assert_eq!(host_visit(&rs.inverse_indices, RowMajor), vec![0]);
}

#[test]
fn unique_wrapper_associated_and_tuple_forms() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let a = rt::tensor_from_nested!([[3_i32, 1, 3], [2, 1, 2]], &dev);
    let want_v = vec![1, 2, 3];
    let want_i = vec![1, 3, 0];
    let want_inv = vec![2, 0, 2, 1, 0, 1];
    let want_c = vec![2, 2, 2];
    let expect_all = |r: &UniqueAll<i32, DeviceCuda>| {
        assert_eq!(host_visit(&r.values, RowMajor), want_v);
        assert_eq!(host_visit(&r.indices, RowMajor), want_i);
        assert_eq!(host_visit(&r.inverse_indices, RowMajor), want_inv);
        assert_eq!(host_visit(&r.counts, RowMajor), want_c);
        assert_eq!(r.values.shape(), &[3]);
        assert_eq!(r.inverse_indices.shape(), &[2, 3]);
    };
    expect_all(&rt::unique_all(&a));
    expect_all(&a.unique_all());
    let (v, i, inv, c) = Into::<(
        Tensor<i32, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
    )>::into(a.unique_all());
    assert_eq!(host_visit(&v, RowMajor), want_v);
    assert_eq!(host_visit(&i, RowMajor), want_i);
    assert_eq!(host_visit(&inv, RowMajor), want_inv);
    assert_eq!(host_visit(&c, RowMajor), want_c);
    let r = rt::unique_all(&a);
    let (v2, i2, inv2, c2): (
        Tensor<i32, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
    ) = r.into();
    fn p<T>(_x: T) {}
    p((v2, i2, inv2, c2));

    let cg: UniqueCounts<i32, DeviceCuda> = rt::unique_counts(&a);
    assert_eq!(host_visit(&cg.values, RowMajor), want_v);
    assert_eq!(host_visit(&cg.counts, RowMajor), want_c);
    let (cv, cc): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = rt::unique_counts(&a).into();
    assert_eq!(host_visit(&cv, RowMajor), want_v);
    assert_eq!(host_visit(&cc, RowMajor), want_c);
    let (av, ac): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = a.unique_counts().into();
    assert_eq!(host_visit(&av, RowMajor), want_v);
    assert_eq!(host_visit(&ac, RowMajor), want_c);
    let cg2 = rt::unique_counts(&a);
    assert_eq!(host_visit(&cg2.values, RowMajor), want_v);
    assert_eq!(host_visit(&cg2.counts, RowMajor), want_c);

    let ig: UniqueInverse<i32, DeviceCuda> = rt::unique_inverse(&a);
    assert_eq!(host_visit(&ig.values, RowMajor), want_v);
    assert_eq!(host_visit(&ig.inverse_indices, RowMajor), want_inv);
    let (iv, ii): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = rt::unique_inverse(&a).into();
    assert_eq!(host_visit(&iv, RowMajor), want_v);
    assert_eq!(host_visit(&ii, RowMajor), want_inv);
    let (aiv, aii): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = a.unique_inverse().into();
    assert_eq!(host_visit(&aiv, RowMajor), want_v);
    assert_eq!(host_visit(&aii, RowMajor), want_inv);
    let ig2 = a.unique_inverse();
    assert_eq!(host_visit(&ig2.values, RowMajor), want_v);
    assert_eq!(host_visit(&ig2.inverse_indices, RowMajor), want_inv);

    assert_eq!(host_visit(&rt::unique_values(&a), RowMajor), want_v);
    assert_eq!(host_visit(&a.unique_values(), RowMajor), want_v);
    let av_struct = rt::unique_values(&a);
    assert_eq!(host_visit(&av_struct, RowMajor), want_v);

    // Fallible wrapper functions and associated methods.
    expect_all(&rt::unique_all_f(&a).unwrap());
    expect_all(&a.unique_all_f().unwrap());
    assert_eq!(host_visit(&rt::unique_values_f(&a).unwrap(), RowMajor), want_v);
    assert_eq!(host_visit(&a.unique_values_f().unwrap(), RowMajor), want_v);
    let cg_f = rt::unique_counts_f(&a).unwrap();
    assert_eq!(host_visit(&cg_f.values, RowMajor), want_v);
    assert_eq!(host_visit(&cg_f.counts, RowMajor), want_c);
    let (avf, acf): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = a.unique_counts_f().unwrap().into();
    assert_eq!(host_visit(&avf, RowMajor), want_v);
    assert_eq!(host_visit(&acf, RowMajor), want_c);
    let ig_f = rt::unique_inverse_f(&a).unwrap();
    assert_eq!(host_visit(&ig_f.values, RowMajor), want_v);
    assert_eq!(host_visit(&ig_f.inverse_indices, RowMajor), want_inv);
    let (aivf, aiif): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = a.unique_inverse_f().unwrap().into();
    assert_eq!(host_visit(&aivf, RowMajor), want_v);
    assert_eq!(host_visit(&aiif, RowMajor), want_inv);

    // The same surface for the first-occurrence complex path.
    let z = rt::asarray((
        vec![c64::new(2.0, 0.0), c64::new(1.0, 0.0), c64::new(2.0, 0.0), c64::new(0.0, -0.0), c64::new(-0.0, 0.0)],
        &dev,
    ));
    let zr = z.unique_all();
    assert_eq!(host_visit(&zr.values, RowMajor), vec![c64::new(2.0, 0.0), c64::new(1.0, 0.0), c64::new(0.0, -0.0)]);
    assert_eq!(host_visit(&zr.indices, RowMajor), vec![0, 1, 3]);
    assert_eq!(host_visit(&zr.counts, RowMajor), vec![2, 1, 2]);
    assert_eq!(host_visit(&zr.inverse_indices, RowMajor), vec![0, 1, 0, 2, 2]);
    let zc = z.unique_counts();
    assert_eq!(host_visit(&zc.values, RowMajor), host_visit(&zr.values, RowMajor));
    assert_eq!(host_visit(&zc.counts, RowMajor), vec![2, 1, 2]);
    let zi = z.unique_values();
    assert_eq!(host_visit(&zi, RowMajor), host_visit(&zr.values, RowMajor));
    assert_eq!(host_visit(&z.unique_all_f().unwrap().values, RowMajor), host_visit(&zr.values, RowMajor));
    assert_eq!(host_visit(&rt::unique_values_f(&z).unwrap(), RowMajor), host_visit(&zr.values, RowMajor));
}

macro_rules! sweep_one {
    ($ty:ty, $visit:expr, $ctx:expr) => {{
        let visit: Vec<$ty> = $visit;
        for order in [RowMajor, ColMajor] {
            check_gpu_against_cpu(&visit, order, concat!($ctx, " ", stringify!($ty)));
        }
    }};
}

#[test]
fn unique_dtype_sweep_all_seventeen() {
    require_device!();
    let n = 40usize;
    sweep_one!(bool, (0..n).map(|x| x % 3 == 0).collect(), "bool");
    sweep_one!(i8, (0..n).map(|x| ((x * 7 + 3) % 13) as i8 - 6).collect(), "i8");
    sweep_one!(i16, (0..n).map(|x| ((x * 7 + 3) % 13) as i16 - 6).collect(), "i16");
    sweep_one!(i32, (0..n).map(|x| ((x * 7 + 3) % 13) as i32 - 6).collect(), "i32");
    sweep_one!(i64, (0..n).map(|x| ((x * 7 + 3) % 13) as i64 - 6).collect(), "i64");
    sweep_one!(isize, (0..n).map(|x| ((x * 7 + 3) % 13) as isize - 6).collect(), "isize");
    sweep_one!(u8, (0..n).map(|x| ((x * 7 + 3) % 13) as u8).collect(), "u8");
    sweep_one!(u16, (0..n).map(|x| ((x * 7 + 3) % 13) as u16).collect(), "u16");
    sweep_one!(u32, (0..n).map(|x| ((x * 7 + 3) % 13) as u32).collect(), "u32");
    sweep_one!(u64, (0..n).map(|x| ((x * 7 + 3) % 13) as u64).collect(), "u64");
    sweep_one!(usize, (0..n).map(|x| (x * 7 + 3) % 13).collect(), "usize");
    sweep_one!(f32, (0..n).map(|x| ((x * 7 + 3) % 13) as f32 - 6.5).collect(), "f32");
    sweep_one!(f64, (0..n).map(|x| ((x * 7 + 3) % 13) as f64 - 6.5).collect(), "f64");
    sweep_one!(f16, (0..n).map(|x| f16::from_f32(((x * 7 + 3) % 13) as f32 - 6.5)).collect(), "f16");
    sweep_one!(bf16, (0..n).map(|x| bf16::from_f32(((x * 7 + 3) % 13) as f32 - 6.5)).collect(), "bf16");
    sweep_one!(
        c32,
        (0..n).map(|x| c32::new(((x * 7 + 3) % 13) as f32 - 6.0, ((x * 5 + 1) % 7) as f32 - 3.0)).collect(),
        "c32"
    );
    sweep_one!(
        c64,
        (0..n).map(|x| c64::new(((x * 7 + 3) % 13) as f64 - 6.0, ((x * 5 + 1) % 7) as f64 - 3.0)).collect(),
        "c64"
    );

    // Integer extremes, aliases and bool: exact ascending order and first-occurrence slots.
    macro_rules! extremes_one {
        ($ty:ty, $vals:expr, $ctx:expr) => {{
            let vals: Vec<$ty> = $vals;
            for order in [RowMajor, ColMajor] {
                let (values, _, _, counts) = check_gpu_against_cpu(&vals, order, concat!($ctx, " extremes"));
                let mut sorted = vals.clone();
                sorted.sort_unstable();
                sorted.dedup();
                assert_eq!(values, sorted, "{}: sorted order", $ctx);
                assert_eq!(counts.iter().sum::<usize>(), vals.len(), "{}: conservation", $ctx);
            }
        }};
    }
    extremes_one!(bool, vec![true, false, true, false, true], "bool");
    extremes_one!(i8, vec![i8::MIN, i8::MAX, 0, 1, -1, i8::MIN, i8::MAX], "i8");
    extremes_one!(i16, vec![i16::MIN, i16::MAX, 0, 1, -1, i16::MAX, i16::MIN], "i16");
    extremes_one!(i32, vec![i32::MIN, i32::MAX, 0, 1, -1, i32::MAX, i32::MIN], "i32");
    extremes_one!(i64, vec![i64::MIN, i64::MAX, 0, 1, -1, i64::MAX, i64::MIN], "i64");
    extremes_one!(isize, vec![isize::MIN, isize::MAX, 0, 1, -1, isize::MIN], "isize");
    extremes_one!(u8, vec![0, u8::MAX, 1, 127, u8::MAX, 0], "u8");
    extremes_one!(u16, vec![0, u16::MAX, 1, 32768, u16::MAX], "u16");
    extremes_one!(u32, vec![0, u32::MAX, 1, 1 << 31, u32::MAX], "u32");
    extremes_one!(u64, vec![0, u64::MAX, 1, 1 << 63, u64::MAX], "u64");
    extremes_one!(usize, vec![0, usize::MAX, 1, usize::MAX / 2, usize::MAX], "usize");
}

/* #endregion */

/* #region order, layouts and empty/0-D */

#[test]
fn unique_orderable_ascending_and_stable_ties() {
    require_device!();
    // stable ties: values ascending, indices in first-occurrence order.
    let visit = vec![2_i32, 1, 2, 1, 2, 0, 1];
    for order in [RowMajor, ColMajor] {
        let (v, i, inv, c) = check_gpu_against_cpu(&visit, order, "ties i32");
        assert_eq!(v, vec![0, 1, 2]);
        assert_eq!(i, vec![5, 1, 0]);
        assert_eq!(c, vec![1, 3, 3]);
        assert_eq!(inv, vec![2, 1, 2, 1, 2, 0, 1]);
    }
    for (logical, shape) in
        [(vec![5_i32, 1, 5, 0, 1, 0], vec![2usize, 3]), (vec![5_i32, 1, 5, 0, 1, 0], vec![3usize, 2])]
    {
        for order in [RowMajor, ColMajor] {
            check_wrapper_orders(&shape, &logical, order, "orderable grid");
        }
    }
    // F64 finite ascending, both orders agree on finite values.
    let logical = vec![4.25_f64, -1.5, 4.25, 0.5, -1.5, 0.5];
    for order in [RowMajor, ColMajor] {
        check_wrapper_orders(&[2, 3], &logical, order, "f64 orderable");
    }
}

fn check_direct_layout<T>(raw: Vec<T>, shape: &[usize], strides: &[isize], offset: usize, order: FlagOrder, ctx: &str)
where
    T: CudaSortCmp + Clone + PartialEq + Send + Sync + 'static + RawBits,
    DeviceCuda: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(order);
    let n: usize = shape.iter().product();
    let buf = rt::asarray((raw.clone(), &dev));
    let la = unsafe { Layout::<IxD>::new_unchecked(shape.to_vec(), strides.to_vec(), offset) };
    let visit = visit_sequence_from_raw(&raw, shape, strides, offset, order);
    let (want_v, want_i, want_inv, want_c) = cpu_unique_all(&visit, order);
    let (u, values, indices, inverse, counts) = direct_all(&dev, buf.raw(), &la, n, order).unwrap();
    assert_eq!(u, want_v.len(), "{ctx}: u");
    let got_v = host_visit(&values, order);
    assert_bits_eq(&got_v, &want_v, ctx);
    assert_eq!(host_visit(&indices, order), want_i, "{ctx}: indices");
    assert_eq!(host_visit(&counts, order), want_c, "{ctx}: counts");
    assert_eq!(host_visit(&inverse, order), want_inv, "{ctx}: inverse");
    assert!(layout_is_contig_order(values.layout(), &[u], order), "{ctx}: values layout");
    assert!(layout_is_contig_order(indices.layout(), &[u], order), "{ctx}: indices layout");
    assert!(layout_is_contig_order(counts.layout(), &[u], order), "{ctx}: counts layout");
    assert!(layout_is_contig_order(inverse.layout(), shape, order), "{ctx}: inverse layout");
    // unique_values route skips indices/counts/inverse and agrees on values.
    let (uv, vv) = direct_values(&dev, buf.raw(), &la, n, order).unwrap();
    assert_eq!(uv, u, "{ctx}: values-only u");
    assert_bits_eq(&host_visit(&vv, order), &want_v, ctx);
}

#[test]
fn unique_layouts_direct_and_wrapper_views() {
    require_device!();
    let shape = [2usize, 3];
    let logical = vec![5_i32, 2, 5, 1, 5, 2];
    // offset 2, row-gapped strides
    let raw = memory_with_layout(&logical, &shape, &[4, 1], 2, -99_i32);
    for order in [RowMajor, ColMajor] {
        check_direct_layout(raw.clone(), &shape, &[4, 1], 2, order, "offset/gapped");
    }
    // transposed (column-major storage)
    let raw = memory_with_layout(&logical, &shape, &[1, 2], 0, -55_i32);
    for order in [RowMajor, ColMajor] {
        check_direct_layout(raw.clone(), &shape, &[1, 2], 0, order, "transposed");
    }
    // negative stride along dim 1
    let raw = memory_with_layout(&logical, &shape, &[3, -1], 2, -77_i32);
    for order in [RowMajor, ColMajor] {
        check_direct_layout(raw.clone(), &shape, &[3, -1], 2, order, "negative");
    }
    // rank-3 permuted strides: shape [2, 3, 2], strides [2, 4, 1], offset 1.
    let shape3 = [2usize, 3, 2];
    let logical3 = vec![7_i32, 1, 7, 2, 1, 2, 7, 1, 2, 7, 1, 2];
    let raw = memory_with_layout(&logical3, &shape3, &[2, 4, 1], 1, -33_i32);
    for order in [RowMajor, ColMajor] {
        check_direct_layout(raw.clone(), &shape3, &[2, 4, 1], 1, order, "rank3 permuted");
    }
    // broadcast: shape [2, 3], strides [0, 1], offset 1 (base [5, 1, 5] with canaries)
    let raw = vec![9_i32, 5, 1, 5, 8];
    for order in [RowMajor, ColMajor] {
        check_direct_layout(raw.clone(), &shape, &[0, 1], 1, order, "broadcast");
    }
    // 1-D, axis-1 and axis-2 broadcasts, plus a negative-stride base broadcast with an offset.
    for order in [RowMajor, ColMajor] {
        check_direct_layout(vec![7_i32], &[4], &[0], 0, order, "1-D broadcast");
        check_direct_layout(vec![1_i32, 2, 3], &[3, 4], &[1, 0], 0, order, "axis-1 broadcast");
        check_direct_layout(vec![1_i32, 2, 3, 4, 5, 6], &[2, 3, 4], &[3, 1, 0], 0, order, "axis-2 broadcast");
        check_direct_layout(vec![9_i32, 5, 1], &[2, 3], &[0, -1], 2, order, "negative-offset base broadcast");
    }
    // 0-D direct input
    for order in [RowMajor, ColMajor] {
        check_direct_layout(vec![7_i32], &[], &[], 0, order, "0-D");
    }

    // Wrapper views: transpose, broadcast and rank-3 permute mirrored on CPU.
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let mut cpu = DeviceCpuSerial::default();
        cpu.set_default_order(order);

        let logical = vec![3_i32, 1, 2, 1, 2, 3, 1, 3];
        let mem = logical_to_memory(&logical, &[2, 4], order);
        let bg = rt::asarray((mem.clone(), [2usize, 4], &dev));
        let bc = rt::asarray((mem, [2usize, 4], &cpu));
        compare_wrapper_pair(bg.swapaxes(0, 1), bc.swapaxes(0, 1), order, "wrapper transpose");

        let logical = vec![3_i32, 1, 2];
        let mem = logical_to_memory(&logical, &[3], order);
        let bg = rt::asarray((mem.clone(), [3usize], &dev));
        let bc = rt::asarray((mem, [3usize], &cpu));
        let ag = rt::broadcast_to(&bg, vec![3, 3]);
        let ac = rt::broadcast_to(&bc, vec![3, 3]);
        compare_wrapper_pair(ag, ac, order, "wrapper broadcast");

        let logical = vec![7_i32];
        let mem = logical_to_memory(&logical, &[1], order);
        let bg = rt::asarray((mem.clone(), [1usize], &dev));
        let bc = rt::asarray((mem, [1usize], &cpu));
        let ag = rt::broadcast_to(&bg, vec![4]);
        let ac = rt::broadcast_to(&bc, vec![4]);
        compare_wrapper_pair(ag, ac, order, "wrapper 1-D broadcast");

        let logical = vec![1_i32, 2, 3];
        let mem = logical_to_memory(&logical, &[3, 1], order);
        let bg = rt::asarray((mem.clone(), [3usize, 1], &dev));
        let bc = rt::asarray((mem, [3usize, 1], &cpu));
        let ag = rt::broadcast_to(&bg, vec![3, 4]);
        let ac = rt::broadcast_to(&bc, vec![3, 4]);
        compare_wrapper_pair(ag, ac, order, "wrapper axis-1 broadcast");

        let logical = vec![1_i32, 2, 3, 4, 5, 6];
        let mem = logical_to_memory(&logical, &[2, 3, 1], order);
        let bg = rt::asarray((mem.clone(), [2usize, 3, 1], &dev));
        let bc = rt::asarray((mem, [2usize, 3, 1], &cpu));
        let ag = rt::broadcast_to(&bg, vec![2, 3, 4]);
        let ac = rt::broadcast_to(&bc, vec![2, 3, 4]);
        compare_wrapper_pair(ag, ac, order, "wrapper axis-2 broadcast");

        let logical = vec![1_i32, 2, 3, 3, 2, 1, 2, 1];
        let mem = logical_to_memory(&logical, &[2, 2, 2], order);
        let bg = rt::asarray((mem.clone(), [2usize, 2, 2], &dev));
        let bc = rt::asarray((mem, [2usize, 2, 2], &cpu));
        compare_wrapper_pair(bg.swapaxes(0, 2), bc.swapaxes(0, 2), order, "wrapper permute");
    }
}

#[test]
fn unique_empty_0d_and_huge_empty() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        for shape in [vec![0usize], vec![2, 0, 3], vec![0, 0]] {
            let empty: Tensor<i32, _, IxD> = rt::zeros((shape.clone(), &dev));
            let rv = rt::unique_values(&empty);
            assert_eq!(rv.shape(), &[0], "{shape:?}: values shape");
            assert!(layout_is_contig_order(rv.layout(), &[0], order));
            let r = rt::unique_all(&empty);
            assert_eq!(r.values.shape(), &[0]);
            assert_eq!(r.indices.shape(), &[0]);
            assert_eq!(r.counts.shape(), &[0]);
            assert_eq!(r.inverse_indices.shape(), shape.as_slice());
            assert!(layout_is_contig_order(r.inverse_indices.layout(), &shape, order));
            let (v, i, inv, c): (
                Tensor<i32, _, IxD>,
                Tensor<usize, _, IxD>,
                Tensor<usize, _, IxD>,
                Tensor<usize, _, IxD>,
            ) = rt::unique_all(&empty).into();
            assert_eq!(v.shape(), &[0]);
            assert_eq!(i.shape(), &[0]);
            assert_eq!(c.shape(), &[0]);
            assert_eq!(inv.shape(), shape.as_slice());
        }
        // 0-D scalar under both orders
        let scalar: Tensor<f64, _, IxD> = rt::full(([], -0.0_f64, &dev));
        let r = rt::unique_all(&scalar);
        assert_eq!(r.values.shape(), &[1]);
        assert_eq!(r.indices.shape(), &[1]);
        assert_eq!(r.counts.shape(), &[1]);
        assert_eq!(r.inverse_indices.shape().len(), 0);
        assert_eq!(host_visit(&r.values, order)[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(host_visit(&r.indices, order), vec![0]);
        assert_eq!(host_visit(&r.counts, order), vec![1]);
        assert_eq!(host_visit(&r.inverse_indices, order), vec![0]);
        assert!(r.inverse_indices.layout().shape().is_empty());
        assert_eq!(r.inverse_indices.layout().offset(), 0);
    }

    // Huge empty direct shape [usize::MAX, 2, 0]: no product overflow, no scratch/readback/launch.
    let dev = DeviceCuda::new(0);
    let empty_buf = rt::asarray((Vec::<i32>::new(), &dev));
    let huge = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0, 0], 0) };
    let mut vs = <DeviceCuda as DeviceCreationAnyAPI<i32>>::uninit_impl(&dev, 5).unwrap();
    let mut is = <DeviceCuda as DeviceCreationAnyAPI<usize>>::uninit_impl(&dev, 5).unwrap();
    let mut invs = <DeviceCuda as DeviceCreationAnyAPI<usize>>::uninit_impl(&dev, 5).unwrap();
    let mut cs = <DeviceCuda as DeviceCreationAnyAPI<usize>>::uninit_impl(&dev, 5).unwrap();
    let u = dev.unique_all(empty_buf.raw(), &huge, vs.raw_mut(), is.raw_mut(), invs.raw_mut(), cs.raw_mut()).unwrap();
    assert_eq!(u, 0);
    assert_eq!(vs.raw().len(), 0);
    assert_eq!(is.raw().len(), 0);
    assert_eq!(invs.raw().len(), 0);
    assert_eq!(cs.raw().len(), 0);
    let mut vv = <DeviceCuda as DeviceCreationAnyAPI<i32>>::uninit_impl(&dev, 5).unwrap();
    let uv = dev.unique_values(empty_buf.raw(), &huge, vv.raw_mut()).unwrap();
    assert_eq!(uv, 0);
    assert_eq!(vv.raw().len(), 0);
}

/* #endregion */

/* #region specials and complex semantics */

#[test]
fn unique_specials_nan_signed_zero_and_inf_bits() {
    require_device!();
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan2 = f64::from_bits(0x7ff8_0000_0000_0002);
    let neg_nan = f64::from_bits(0xfff8_0000_0000_0003);
    let snan = f64::from_bits(0x7ff0_0000_0000_0004);
    let input = vec![nan1, 1.0, nan2, neg_nan, -0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, 1.0, snan, nan1, 0.0];
    for order in [RowMajor, ColMajor] {
        let (v, i, inv, c) = check_gpu_against_cpu(&input, order, "f64 specials");
        assert_eq!(v.len(), 9);
        assert_eq!(v[0], f64::NEG_INFINITY);
        assert_eq!(v[1].to_bits(), (-0.0_f64).to_bits(), "first-seen -0 bits");
        assert_eq!(v[2], 1.0);
        assert_eq!(v[3], f64::INFINITY);
        assert_eq!(v[4].to_bits(), nan1.to_bits());
        assert_eq!(v[5].to_bits(), nan2.to_bits());
        assert_eq!(v[6].to_bits(), neg_nan.to_bits());
        assert_eq!(v[7].to_bits(), snan.to_bits());
        assert_eq!(v[8].to_bits(), nan1.to_bits());
        assert_eq!(c, vec![1, 3, 2, 1, 1, 1, 1, 1, 1]);
        assert_eq!(i, vec![7, 4, 1, 6, 0, 2, 3, 9, 10]);
        assert_eq!(inv, vec![4, 2, 5, 6, 1, 1, 3, 0, 2, 7, 8, 1]);
    }

    // Cross-order: finite ascending values are identical; ±0 raw bits and
    // order-dependent inverse/indices follow the visit sequence.
    // logical [2,2] = [[1.0, +0.0], [-0.0, 1.0]]: RowMajor sees +0 first, ColMajor sees -0 first.
    let logical = vec![1.0_f64, 0.0, -0.0, 1.0];
    for order in [RowMajor, ColMajor] {
        check_wrapper_orders(&[2, 2], &logical, order, "cross-order f64");
    }
    let mem_row = logical_to_memory(&logical, &[2, 2], RowMajor);
    let mem_col = logical_to_memory(&logical, &[2, 2], ColMajor);
    let dev_row = DeviceCuda::new(0);
    let mut dev_col = DeviceCuda::new(0);
    dev_col.set_default_order(ColMajor);
    let a_row = rt::asarray((mem_row, [2usize, 2], &dev_row));
    let a_col = rt::asarray((mem_col, [2usize, 2], &dev_col));
    let r_row = rt::unique_all(&a_row);
    let r_col = rt::unique_all(&a_col);
    assert_eq!(r_row.values.to_vec().len(), 2);
    assert_eq!(r_row.values.to_vec()[0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(r_col.values.to_vec()[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(r_row.values.to_vec()[1], 1.0);
    assert_eq!(r_col.values.to_vec()[1], 1.0);
    assert_eq!(r_row.counts.to_vec(), vec![2, 2]);
    assert_eq!(r_col.counts.to_vec(), vec![2, 2]);
    // RowMajor indices for +0/1.0: first +0 at visit 1, first 1.0 at visit 0.
    assert_eq!(r_row.indices.to_vec(), vec![1, 0]);
    assert_eq!(crate::host_nd(&r_row.inverse_indices), vec![1, 0, 0, 1]);
    // ColMajor visit: (0,0)=1.0, (1,0)=-0.0, (0,1)=+0.0, (1,1)=1.0.
    assert_eq!(r_col.indices.to_vec(), vec![1, 0]);
    assert_eq!(crate::host_nd(&r_col.inverse_indices), vec![1, 0, 0, 1]);

    // NaN distinct entries and raw bits, with duplicates of the same NaN payload.
    let nan1 = f32::from_bits(0x7fc0_0001);
    let nan2 = f32::from_bits(0x7fc0_0002);
    let snan = f32::from_bits(0x7fa0_0003);
    let input32 = vec![nan1, 1.0_f32, nan2, nan1, snan, 1.0];
    for order in [RowMajor, ColMajor] {
        let (v, i, inv, c) = check_gpu_against_cpu(&input32, order, "f32 NaN payloads");
        assert_eq!(v.len(), 5);
        assert_eq!(v[0], 1.0);
        assert_eq!(v[1].to_bits(), nan1.to_bits());
        assert_eq!(v[2].to_bits(), nan2.to_bits());
        assert_eq!(v[3].to_bits(), nan1.to_bits());
        assert_eq!(v[4].to_bits(), snan.to_bits());
        assert_eq!(c, vec![2, 1, 1, 1, 1]);
        assert_eq!(i, vec![1, 0, 2, 3, 4]);
        assert_eq!(inv, vec![1, 0, 2, 3, 4, 0]);
    }

    // Half and bfloat16: subnormals, ±0 first-seen bits, ±inf, qNaN/sNaN payload preservation;
    // every assertion is checked against DeviceCpuSerial (the authoritative half oracle).
    let hsub = f16::from_bits(0x0001);
    let hnsub = f16::from_bits(0x8001);
    let hinf = f16::from_bits(0x7c00);
    let hninf = f16::from_bits(0xfc00);
    let hqnan = f16::from_bits(0x7e00);
    let hsnan = f16::from_bits(0x7d01);
    let hnan1 = f16::from_bits(0x7e01);
    let hnan2 = f16::from_bits(0x7e02);
    let hz = f16::from_bits(0x0000);
    let hnz = f16::from_bits(0x8000);
    let hinput = vec![hinf, hsub, hqnan, hninf, hnz, hsnan, hsub, hnan1, hnsub, hz, hnan2, hqnan];
    let want_hbits = vec![0xfc00u16, 0x8001, 0x8000, 0x0001, 0x7c00, 0x7e00, 0x7d01, 0x7e01, 0x7e02, 0x7e00];
    let want_i = vec![3usize, 8, 4, 1, 0, 2, 5, 7, 10, 11];
    let want_c = vec![1usize, 1, 2, 2, 1, 1, 1, 1, 1, 1];
    let want_inv = vec![4usize, 3, 5, 0, 2, 6, 3, 7, 1, 2, 8, 9];
    for order in [RowMajor, ColMajor] {
        let (v, i, inv, c) = check_gpu_against_cpu(&hinput, order, "f16 specials");
        assert_eq!(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want_hbits, "f16 raw bits");
        assert_eq!(i, want_i, "f16 indices");
        assert_eq!(c, want_c, "f16 counts");
        assert_eq!(inv, want_inv, "f16 inverse");
    }

    let bsub = bf16::from_bits(0x0001);
    let bnsub = bf16::from_bits(0x8001);
    let binf = bf16::from_bits(0x7f80);
    let bninf = bf16::from_bits(0xff80);
    let bqnan = bf16::from_bits(0x7fc0);
    let bsnan = bf16::from_bits(0x7f81);
    let bnan1 = bf16::from_bits(0x7fc1);
    let bnan2 = bf16::from_bits(0x7fc2);
    let bz = bf16::from_bits(0x0000);
    let bnz = bf16::from_bits(0x8000);
    let binput = vec![binf, bsub, bqnan, bninf, bnz, bsnan, bsub, bnan1, bnsub, bz, bnan2, bqnan];
    let want_bbits = vec![0xff80u16, 0x8001, 0x8000, 0x0001, 0x7f80, 0x7fc0, 0x7f81, 0x7fc1, 0x7fc2, 0x7fc0];
    for order in [RowMajor, ColMajor] {
        let (v, i, inv, c) = check_gpu_against_cpu(&binput, order, "bf16 specials");
        assert_eq!(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want_bbits, "bf16 raw bits");
        assert_eq!(i, want_i, "bf16 indices");
        assert_eq!(c, want_c, "bf16 counts");
        assert_eq!(inv, want_inv, "bf16 inverse");
    }
}

#[test]
fn unique_cross_order_nan_payloads_and_signed_zero_slots() {
    require_device!();
    let nan_a = f64::from_bits(0x7ff8_0000_0000_000a);
    let nan_b = f64::from_bits(0x7ff8_0000_0000_000b);
    let run = |logical: &[f64], shape: &[usize], order: FlagOrder| {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let mem = logical_to_memory(logical, shape, order);
        let a = rt::asarray((mem, shape.to_vec(), &dev));
        rt::unique_all(&a)
    };

    // 2-D off-diagonal fixture: +0 and -0, and NaN payloads A/B, are placed so RowMajor and
    // ColMajor visit opposite first occurrences.
    let logical = vec![
        1.0, 0.0, nan_a, //
        -0.0, 2.0, nan_b, //
        nan_b, 3.0, nan_a,
    ];
    let shape = [3usize, 3];
    for order in [RowMajor, ColMajor] {
        check_wrapper_orders(&shape, &logical, order, "cross-order 2-D");
    }
    let r_row = run(&logical, &shape, RowMajor);
    let r_col = run(&logical, &shape, ColMajor);
    assert_eq!(host_visit(&r_row.values, RowMajor).iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vec![
        0.0_f64.to_bits(),
        1.0_f64.to_bits(),
        2.0_f64.to_bits(),
        3.0_f64.to_bits(),
        nan_a.to_bits(),
        nan_b.to_bits(),
        nan_b.to_bits(),
        nan_a.to_bits(),
    ]);
    assert_eq!(host_visit(&r_row.indices, RowMajor), vec![1, 0, 4, 7, 2, 5, 6, 8]);
    assert_eq!(host_visit(&r_row.counts, RowMajor), vec![2, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(host_visit(&r_row.inverse_indices, RowMajor), vec![1, 0, 4, 0, 2, 5, 6, 3, 7]);
    assert_eq!(host_visit(&r_col.values, ColMajor).iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vec![
        (-0.0_f64).to_bits(),
        1.0_f64.to_bits(),
        2.0_f64.to_bits(),
        3.0_f64.to_bits(),
        nan_b.to_bits(),
        nan_a.to_bits(),
        nan_b.to_bits(),
        nan_a.to_bits(),
    ]);
    assert_eq!(host_visit(&r_col.indices, ColMajor), vec![1, 0, 4, 5, 2, 6, 7, 8]);
    assert_eq!(host_visit(&r_col.counts, ColMajor), vec![2, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(host_visit(&r_col.inverse_indices, ColMajor), vec![1, 0, 4, 0, 2, 3, 5, 6, 7]);
    // Finite ascending order is the same numeric sequence; only ±0 encoding and NaN/visit slots
    // depend on the visit order.
    let mut finite_row: Vec<f64> = host_visit(&r_row.values, RowMajor).into_iter().filter(|x| !x.is_nan()).collect();
    let mut finite_col: Vec<f64> = host_visit(&r_col.values, ColMajor).into_iter().filter(|x| !x.is_nan()).collect();
    finite_row.sort_by(|a, b| a.partial_cmp(b).unwrap());
    finite_col.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(finite_row, finite_col);
    assert_eq!(finite_row, vec![0.0, 1.0, 2.0, 3.0]);
    assert_ne!(
        host_visit(&r_row.indices, RowMajor),
        host_visit(&r_col.indices, ColMajor),
        "RowMajor/ColMajor NaN payload visit order differs"
    );

    // 3-D off-diagonal fixture; both visit orders match the CPU serial oracle and differ in
    // first-seen zero encoding and NaN slot order.
    let logical3 = vec![nan_a, 1.0, -0.0, 2.0, 0.0, nan_b, nan_a, 3.0];
    let shape3 = [2usize, 2, 2];
    for order in [RowMajor, ColMajor] {
        check_wrapper_orders(&shape3, &logical3, order, "cross-order 3-D");
    }
    let r3_row = run(&logical3, &shape3, RowMajor);
    let r3_col = run(&logical3, &shape3, ColMajor);
    assert_eq!(host_visit(&r3_row.values, RowMajor).iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vec![
        (-0.0_f64).to_bits(),
        1.0_f64.to_bits(),
        2.0_f64.to_bits(),
        3.0_f64.to_bits(),
        nan_a.to_bits(),
        nan_b.to_bits(),
        nan_a.to_bits(),
    ]);
    assert_eq!(host_visit(&r3_row.indices, RowMajor), vec![2, 1, 3, 7, 0, 5, 6]);
    assert_eq!(host_visit(&r3_row.inverse_indices, RowMajor), vec![4, 1, 0, 2, 0, 5, 6, 3]);
    assert_eq!(host_visit(&r3_col.values, ColMajor).iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vec![
        0.0_f64.to_bits(),
        1.0_f64.to_bits(),
        2.0_f64.to_bits(),
        3.0_f64.to_bits(),
        nan_a.to_bits(),
        nan_a.to_bits(),
        nan_b.to_bits(),
    ]);
    assert_eq!(host_visit(&r3_col.indices, ColMajor), vec![1, 4, 6, 7, 0, 3, 5]);
    assert_eq!(host_visit(&r3_col.inverse_indices, ColMajor), vec![4, 0, 0, 5, 1, 6, 2, 3]);
}

#[test]
fn unique_complex_first_occurrence_and_specials() {
    require_device!();
    let input = vec![
        c64::new(2.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(2.0, 0.0),
        c64::new(0.0, -0.0),
        c64::new(-0.0, 0.0),
        c64::new(f64::NAN, 0.0),
        c64::new(0.0, f64::NAN),
        c64::new(f64::NAN, 0.0),
        c64::new(f64::NAN, f64::NAN),
        c64::new(f64::NAN, 0.0),
        c64::new(1.0, 0.0),
        c64::new(0.0, 0.0),
    ];
    for order in [RowMajor, ColMajor] {
        let (v, i, inv, c) = check_gpu_against_cpu(&input, order, "c64 specials");
        assert_eq!(v.len(), 8);
        assert_fn_bits(&v[0], 2.0, 0.0);
        assert_fn_bits(&v[1], 1.0, 0.0);
        assert_fn_bits(&v[2], 0.0, -0.0);
        assert!(v[3].re.is_nan() && v[3].im == 0.0);
        assert!(v[4].re == 0.0 && v[4].im.is_nan());
        assert!(v[5].re.is_nan() && v[5].im == 0.0);
        assert!(v[6].re.is_nan() && v[6].im.is_nan());
        assert!(v[7].re.is_nan() && v[7].im == 0.0);
        assert_eq!(i, vec![0, 1, 3, 5, 6, 7, 8, 9]);
        assert_eq!(c, vec![2, 2, 3, 1, 1, 1, 1, 1]);
        assert_eq!(inv, vec![0, 1, 0, 2, 2, 3, 4, 5, 6, 7, 1, 2]);
    }

    // Shape [2, 3] with finite first-occurrence order differing from sorted order, plus NaN-bearing
    // entries; both orders and CPU oracle.
    let logical = vec![
        c64::new(3.0, -1.0),
        c64::new(1.0, 2.0),
        c64::new(3.0, -1.0),
        c64::new(-0.0, 0.0),
        c64::new(f64::NAN, 1.0),
        c64::new(1.0, 2.0),
    ];
    for order in [RowMajor, ColMajor] {
        check_wrapper_orders(&[2, 3], &logical, order, "c64 first occurrence");
    }
    // First occurrence order is not sorted: [3-1i, 1+2i, ±0, NaN+1i].
    let mem = logical_to_memory(&logical, &[2, 3], RowMajor);
    let dev = DeviceCuda::new(0);
    let a = rt::asarray((mem, [2usize, 3], &dev));
    let r = rt::unique_all(&a);
    let v = r.values.to_vec();
    assert_fn_bits(&v[0], 3.0, -1.0);
    assert_fn_bits(&v[1], 1.0, 2.0);
    assert_fn_bits(&v[2], -0.0, 0.0);
    assert!(v[3].re.is_nan() && v[3].im == 1.0);
    assert_eq!(r.counts.to_vec(), vec![2, 2, 1, 1]);
    assert_eq!(r.indices.to_vec(), vec![0, 1, 3, 4]);

    // c32 with component NaN, signed-zero first-seen bits, and repeated finite duplicates.
    let input32 = vec![
        c32::new(1.0, -0.0),
        c32::new(1.0, 0.0),
        c32::new(f32::NAN, 0.0),
        c32::new(1.0, -0.0),
        c32::new(0.0, f32::NAN),
        c32::new(f32::NAN, 0.0),
        c32::new(-2.0, 3.0),
    ];
    for order in [RowMajor, ColMajor] {
        let (v, i, inv, c) = check_gpu_against_cpu(&input32, order, "c32 specials");
        assert_eq!(v.len(), 5);
        assert_fn_bits32(&v[0], 1.0, -0.0);
        assert!(v[1].re.is_nan() && v[1].im == 0.0);
        assert!(v[2].re == 0.0 && v[2].im.is_nan());
        assert!(v[3].re.is_nan() && v[3].im == 0.0);
        assert_fn_bits32(&v[4], -2.0, 3.0);
        assert_eq!(c, vec![3, 1, 1, 1, 1]);
        assert_eq!(i, vec![0, 2, 4, 5, 6]);
        assert_eq!(inv, vec![0, 0, 1, 0, 2, 3, 4]);
    }

    // Second-argsort position boundaries: u = 2 and 511/512/513/1025 with first occurrences in
    // descending visit order, so the rank mapping genuinely differs from the sorted-slot order.
    for u in [2usize, 511, 512, 513, 1025] {
        let n = u + u / 2 + 1;
        let input: Vec<c64> = (0..n)
            .map(|p| {
                let idx = if p < u { u - 1 - p } else { (p * 7 + 3) % u };
                c64::new(idx as f64, -0.5 * idx as f64)
            })
            .collect();
        for order in [RowMajor, ColMajor] {
            let (v, _, _, _) =
                check_gpu_against_cpu(&input, order, &format!("c64 first-occurrence mapping u={u} {order:?}"));
            assert_eq!(v.len(), u);
        }
    }

    // 0-D complex NaN-bearing scalar: one unique entry, inverse shape [].
    let scalar: Tensor<c64, _, IxD> = rt::full(([], c64::new(f64::NAN, 0.0), &dev));
    let rs = rt::unique_all(&scalar);
    assert_eq!(rs.values.shape(), &[1]);
    assert!(rs.values.to_vec()[0].re.is_nan());
    assert_eq!(rs.counts.to_vec(), vec![1]);
    assert_eq!(rs.indices.to_vec(), vec![0]);
    assert_eq!(crate::host_nd(&rs.inverse_indices), vec![0]);
    assert_eq!(rs.inverse_indices.shape().len(), 0);
}

fn assert_fn_bits(z: &c64, re: f64, im: f64) {
    assert_eq!(z.re.to_bits(), re.to_bits(), "real bits");
    assert_eq!(z.im.to_bits(), im.to_bits(), "imag bits");
}

fn assert_fn_bits32(z: &c32, re: f32, im: f32) {
    assert_eq!(z.re.to_bits(), re.to_bits(), "real bits");
    assert_eq!(z.im.to_bits(), im.to_bits(), "imag bits");
}

/* #endregion */

/* #region direct validation, capacity, canaries */

fn is_layout_error(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_))
}

fn is_out_of_range(err: &rt::Error) -> bool {
    matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::ValueOutOfRange(_))
}

fn err_text(err: &rt::Error) -> String {
    format!("{err:?}")
}

fn canary_i32(dev: &DeviceCuda, cap: usize, sentinel: i32) -> Tensor<i32, DeviceCuda, IxD> {
    rt::asarray((vec![sentinel; cap], dev))
}

fn canary_usize(dev: &DeviceCuda, cap: usize, sentinel: usize) -> Tensor<usize, DeviceCuda, IxD> {
    rt::asarray((vec![sentinel; cap], dev))
}

fn assert_i32_canary(t: &Tensor<i32, DeviceCuda, IxD>, cap: usize, sentinel: i32) {
    assert_eq!(t.raw().len(), cap, "i32 canary length unchanged");
    assert_eq!(raw_host(t), vec![sentinel; cap], "i32 canary contents unchanged");
}

fn assert_usize_canary(t: &Tensor<usize, DeviceCuda, IxD>, cap: usize, sentinel: usize) {
    assert_eq!(t.raw().len(), cap, "usize canary length unchanged");
    assert_eq!(raw_host(t), vec![sentinel; cap], "usize canary contents unchanged");
}

#[test]
fn unique_direct_validation_and_error_contracts() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let backend = crate::DEVICE_LABEL;
    let prefix = format!("{backend} unique:");
    let n = 6usize;
    let pad = 3usize;
    let cap = n + pad;
    let sv = -777_i32;
    let su = usize::MAX - 1;
    let raw = vec![5_i32, 2, 5, 1, 5, 2];
    let input = rt::asarray((raw.clone(), &dev));

    // Structural errors: overlap, rank mismatch, nonempty shape overflow. Outputs stay untouched
    // and untruncated.
    for (name, la) in [
        ("overlap", unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1, 1], 0) }),
        ("rank mismatch", unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1], 0) }),
        ("shape overflow", unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2], vec![0, 0], 0) }),
    ] {
        let mut v = canary_i32(&dev, cap, sv);
        let mut i = canary_usize(&dev, cap, su);
        let mut inv = canary_usize(&dev, cap, su);
        let mut c = canary_usize(&dev, cap, su);
        let err = dev
            .unique_all(
                input.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap_err();
        assert!(is_layout_error(&err), "{name}: {err:?}");
        let msg = err_text(&err);
        if name == "overlap" {
            assert!(!msg.contains(&prefix), "{name}: shared unprefixed message: {msg}");
        } else {
            assert!(msg.contains(&prefix), "{name}: backend prefix: {msg}");
        }
        assert_i32_canary(&v, cap, sv);
        assert_usize_canary(&i, cap, su);
        assert_usize_canary(&inv, cap, su);
        assert_usize_canary(&c, cap, su);
        let err = dev.unique_values(input.raw(), &la, raw_mut_uninit(&mut v)).unwrap_err();
        assert!(is_layout_error(&err), "{name} values: {err:?}");
        assert_i32_canary(&v, cap, sv);
    }

    // Offset is checked even for empty inputs; empty valid layouts skip overlap/bounds and
    // truncate outputs. Empty inputs do not require output capacity.
    let empty = rt::asarray((Vec::<i32>::new(), &dev));
    let empty_off = unsafe { Layout::<IxD>::new_unchecked(vec![0, 2], vec![0, 0], 1) };
    let mut v = canary_i32(&dev, 4, sv);
    let mut i = canary_usize(&dev, 4, su);
    let mut inv = canary_usize(&dev, 4, su);
    let mut c = canary_usize(&dev, 4, su);
    let err = dev
        .unique_all(
            empty.raw(),
            &empty_off,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap_err();
    assert!(is_layout_error(&err), "empty offset: {err:?}");
    assert_i32_canary(&v, 4, sv);
    assert_usize_canary(&i, 4, su);
    assert_usize_canary(&inv, 4, su);
    assert_usize_canary(&c, 4, su);

    let empty_ok = unsafe { Layout::<IxD>::new_unchecked(vec![2, 0], vec![-1, 0], 0) };
    let u = dev
        .unique_all(
            empty.raw(),
            &empty_ok,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap();
    assert_eq!(u, 0);
    assert_eq!((v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len()), (0, 0, 0, 0));
    // Zero-capacity outputs are accepted for empty inputs.
    let mut v0 = canary_i32(&dev, 0, sv);
    let mut i0 = canary_usize(&dev, 0, su);
    let mut inv0 = canary_usize(&dev, 0, su);
    let mut c0 = canary_usize(&dev, 0, su);
    assert_eq!(
        dev.unique_all(
            empty.raw(),
            &empty_ok,
            raw_mut_uninit(&mut v0),
            raw_mut_uninit(&mut i0),
            raw_mut_uninit(&mut inv0),
            raw_mut_uninit(&mut c0)
        )
        .unwrap(),
        0
    );

    // Empty offset boundary: offset == len is accepted and truncates; offset > len is rejected.
    let empty_base = rt::asarray((vec![1_i32, 2, 3], &dev));
    let empty_at_len = unsafe { Layout::<IxD>::new_unchecked(vec![0, 2], vec![1, 0], 3) };
    let mut v = canary_i32(&dev, 2, sv);
    let mut i = canary_usize(&dev, 2, su);
    let mut inv = canary_usize(&dev, 2, su);
    let mut c = canary_usize(&dev, 2, su);
    assert_eq!(
        dev.unique_all(
            empty_base.raw(),
            &empty_at_len,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c)
        )
        .unwrap(),
        0
    );
    assert_eq!((v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len()), (0, 0, 0, 0));
    let empty_over = unsafe { Layout::<IxD>::new_unchecked(vec![0, 2], vec![1, 0], 4) };
    let mut v = canary_i32(&dev, 2, sv);
    let err = dev.unique_values(empty_base.raw(), &empty_over, raw_mut_uninit(&mut v)).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(err_text(&err).contains(&prefix), "empty offset prefix: {err:?}");
    assert_i32_canary(&v, 2, sv);

    // 0-D offset: offset len-1 (0 for len 1) is valid; offset == len is out of bounds.
    let one = rt::asarray((vec![7_i32], &dev));
    let zero_d = unsafe { Layout::<IxD>::new_unchecked(vec![], vec![], 0) };
    let mut v = canary_i32(&dev, 2, sv);
    let mut i = canary_usize(&dev, 2, su);
    let mut inv = canary_usize(&dev, 2, su);
    let mut c = canary_usize(&dev, 2, su);
    assert_eq!(
        dev.unique_all(
            one.raw(),
            &zero_d,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c)
        )
        .unwrap(),
        1
    );
    assert_eq!((raw_host(&v), raw_host(&i), raw_host(&inv), raw_host(&c)), (vec![7], vec![0], vec![0], vec![1]));
    let zero_d_bad = unsafe { Layout::<IxD>::new_unchecked(vec![], vec![], 1) };
    let mut v = canary_i32(&dev, 2, sv);
    let err = dev.unique_values(one.raw(), &zero_d_bad, raw_mut_uninit(&mut v)).unwrap_err();
    assert!(is_layout_error(&err), "0-D offset==len: {err:?}");
    assert!(err_text(&err).contains(&prefix), "0-D offset prefix: {err:?}");
    assert_i32_canary(&v, 2, sv);

    // Huge-empty direct layout: bad offset/rank are rejected without writing, while the valid
    // huge-empty shape is covered in unique_empty_0d_and_huge_empty.
    let huge_bad_off = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0, 0], 1) };
    let mut v = canary_i32(&dev, 2, sv);
    let err = dev.unique_values(empty.raw(), &huge_bad_off, raw_mut_uninit(&mut v)).unwrap_err();
    assert!(is_layout_error(&err), "huge-empty offset: {err:?}");
    assert!(err_text(&err).contains(&prefix), "huge-empty offset prefix: {err:?}");
    assert_i32_canary(&v, 2, sv);
    let huge_bad_rank = unsafe { Layout::<IxD>::new_unchecked(vec![usize::MAX, 2, 0], vec![0, 0], 0) };
    let mut v = canary_i32(&dev, 2, sv);
    let err = dev.unique_values(empty.raw(), &huge_bad_rank, raw_mut_uninit(&mut v)).unwrap_err();
    assert!(is_layout_error(&err), "huge-empty rank: {err:?}");
    assert!(err_text(&err).contains(&prefix), "huge-empty rank prefix: {err:?}");
    assert_i32_canary(&v, 2, sv);

    // Bounds: negative-stride underflow is ValueOutOfRange; upper-bound overflow and short
    // buffers are InvalidLayout. Nothing is written or truncated.
    let raw2 = rt::asarray((vec![1_i32, 2], &dev));
    let neg = unsafe { Layout::<IxD>::new_unchecked(vec![2], vec![-1], 0) };
    let mut v = canary_i32(&dev, 4, sv);
    let err = dev.unique_values(raw2.raw(), &neg, raw_mut_uninit(&mut v)).unwrap_err();
    assert!(is_out_of_range(&err), "negative stride: {err:?}");
    assert_i32_canary(&v, 4, sv);

    let short = rt::asarray((vec![0_i32; 5], &dev));
    let upper = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![3, 1], 0) };
    let mut v = canary_i32(&dev, cap, sv);
    let mut i = canary_usize(&dev, cap, su);
    let mut inv = canary_usize(&dev, cap, su);
    let mut c = canary_usize(&dev, cap, su);
    let err = dev
        .unique_all(
            short.raw(),
            &upper,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap_err();
    assert!(is_layout_error(&err), "upper bound: {err:?}");
    assert_i32_canary(&v, cap, sv);
    assert_usize_canary(&i, cap, su);
    assert_usize_canary(&inv, cap, su);
    assert_usize_canary(&c, cap, su);

    let la = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![3, 1], 0) };
    // Capacity checks run in the fixed order values, indices, inverse, counts, before bounds and
    // before any launch/write. Only the first undersized label is reported.
    let cases = [
        (n - 1, n - 1, n - 1, n - 1, "values"),
        (n, n - 1, n - 1, n - 1, "indices"),
        (n, n, n - 1, n - 1, "inverse"),
        (n, n, n, n - 1, "counts"),
    ];
    for (cv, ci, cinv, cc, label) in cases {
        let mut v = canary_i32(&dev, cv, sv);
        let mut i = canary_usize(&dev, ci, su);
        let mut inv = canary_usize(&dev, cinv, su);
        let mut c = canary_usize(&dev, cc, su);
        let err = dev
            .unique_all(
                input.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap_err();
        let msg = err_text(&err);
        assert!(is_layout_error(&err), "{label}: {msg}");
        assert!(msg.contains(&prefix), "{label}: backend prefix: {msg}");
        assert!(
            msg.contains(&format!("output {label} buffer length {} is smaller than input size {n}", n - 1)),
            "{label}: message: {msg}"
        );
        assert_i32_canary(&v, cv, sv);
        assert_usize_canary(&i, ci, su);
        assert_usize_canary(&inv, cinv, su);
        assert_usize_canary(&c, cc, su);
    }
    // Values-only capacity message and no-write contract.
    let mut v = canary_i32(&dev, n - 1, sv);
    let err = dev.unique_values(input.raw(), &la, raw_mut_uninit(&mut v)).unwrap_err();
    let msg = err_text(&err);
    assert!(is_layout_error(&err), "{msg}");
    assert!(msg.contains(&prefix), "{msg}");
    assert!(msg.contains(&format!("output values buffer length {} is smaller than input size {n}", n - 1)), "{msg}");
    assert_i32_canary(&v, n - 1, sv);

    // Order: structure before capacity, capacity before bounds.
    let overlap = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![1, 1], 0) };
    let mut v = canary_i32(&dev, n - 1, sv);
    let err = dev.unique_values(input.raw(), &overlap, raw_mut_uninit(&mut v)).unwrap_err();
    assert!(is_layout_error(&err));
    assert!(!err_text(&err).contains("output values buffer length"), "structure first: {err:?}");
    assert_i32_canary(&v, n - 1, sv);
    let mut v = canary_i32(&dev, n - 1, sv);
    let mut i = canary_usize(&dev, n - 1, su);
    let mut inv = canary_usize(&dev, n - 1, su);
    let mut c = canary_usize(&dev, n - 1, su);
    let err = dev
        .unique_all(
            short.raw(),
            &upper,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap_err();
    assert!(is_layout_error(&err));
    assert!(
        err_text(&err).contains(&format!("output values buffer length {} is smaller than input size {n}", n - 1)),
        "capacity before bounds: {err:?}"
    );
    assert_i32_canary(&v, n - 1, sv);
    assert_usize_canary(&i, n - 1, su);
    assert_usize_canary(&inv, n - 1, su);
    assert_usize_canary(&c, n - 1, su);

    // Precedence #2: nonempty offset > len beats any output-capacity shortfall.
    let off_over = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![3, 1], n + 1) };
    for cap_v in [n - 1, n] {
        let mut v = canary_i32(&dev, cap_v, sv);
        let mut i = canary_usize(&dev, cap_v, su);
        let mut inv = canary_usize(&dev, cap_v, su);
        let mut c = canary_usize(&dev, cap_v, su);
        let err = dev
            .unique_all(
                input.raw(),
                &off_over,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap_err();
        assert!(is_layout_error(&err), "offset>len + cap {cap_v}: {err:?}");
        let msg = err_text(&err);
        assert!(msg.contains(&prefix), "offset>len prefix: {msg}");
        assert!(!msg.contains("smaller than input size"), "offset>len must precede capacity: {msg}");
        assert_i32_canary(&v, cap_v, sv);
        assert_usize_canary(&i, cap_v, su);
        assert_usize_canary(&inv, cap_v, su);
        assert_usize_canary(&c, cap_v, su);
    }
    let mut v = canary_i32(&dev, n - 1, sv);
    let err = dev.unique_values(input.raw(), &off_over, raw_mut_uninit(&mut v)).unwrap_err();
    assert!(is_layout_error(&err), "values offset>len + short cap: {err:?}");
    assert!(err_text(&err).contains(&prefix));
    assert!(!err_text(&err).contains("smaller than input size"), "values offset>len before capacity: {err:?}");
    assert_i32_canary(&v, n - 1, sv);

    // Precedence #4: 0-D offset == len passes the offset check, so a short output reports
    // capacity (step 6) before the bounds error (step 7); adequate capacity reaches bounds.
    let zero_d_len = unsafe { Layout::<IxD>::new_unchecked(vec![], vec![], 1) };
    let mut v = canary_i32(&dev, 0, sv);
    let mut i = canary_usize(&dev, 0, su);
    let mut inv = canary_usize(&dev, 0, su);
    let mut c = canary_usize(&dev, 0, su);
    let err = dev
        .unique_all(
            one.raw(),
            &zero_d_len,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap_err();
    let msg = err_text(&err);
    assert!(is_layout_error(&err), "0-D offset==len + short cap: {msg}");
    assert!(msg.contains(&prefix), "0-D short prefix: {msg}");
    assert!(
        msg.contains("output values buffer length 0 is smaller than input size 1"),
        "capacity before 0-D bounds: {msg}"
    );
    assert_i32_canary(&v, 0, sv);
    assert_usize_canary(&i, 0, su);
    assert_usize_canary(&inv, 0, su);
    assert_usize_canary(&c, 0, su);
    let mut v = canary_i32(&dev, 1, sv);
    let mut i = canary_usize(&dev, 1, su);
    let mut inv = canary_usize(&dev, 1, su);
    let mut c = canary_usize(&dev, 1, su);
    let err = dev
        .unique_all(
            one.raw(),
            &zero_d_len,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap_err();
    let msg = err_text(&err);
    assert!(is_layout_error(&err), "0-D offset==len full cap: {msg}");
    assert!(msg.contains(&prefix), "0-D bounds prefix: {msg}");
    assert!(!msg.contains("smaller than input size"), "0-D full capacity reaches bounds: {msg}");
    assert_i32_canary(&v, 1, sv);
    assert_usize_canary(&i, 1, su);
    assert_usize_canary(&inv, 1, su);
    assert_usize_canary(&c, 1, su);

    // Precedence #6: negative-minimum error follows capacities; short capacity reports capacity
    // first, while adequate capacity reaches the inherited unprefixed ValueOutOfRange.
    let mut v = canary_i32(&dev, 1, sv);
    let mut i = canary_usize(&dev, 1, su);
    let mut inv = canary_usize(&dev, 1, su);
    let mut c = canary_usize(&dev, 1, su);
    let err = dev
        .unique_all(
            raw2.raw(),
            &neg,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap_err();
    let msg = err_text(&err);
    assert!(is_layout_error(&err), "negative-min + short cap: {msg}");
    assert!(msg.contains(&prefix), "negative-min short prefix: {msg}");
    assert!(
        msg.contains("output values buffer length 1 is smaller than input size 2"),
        "capacity before negative-min: {msg}"
    );
    assert_i32_canary(&v, 1, sv);
    assert_usize_canary(&i, 1, su);
    assert_usize_canary(&inv, 1, su);
    assert_usize_canary(&c, 1, su);
    let mut v = canary_i32(&dev, 2, sv);
    let mut i = canary_usize(&dev, 2, su);
    let mut inv = canary_usize(&dev, 2, su);
    let mut c = canary_usize(&dev, 2, su);
    let err = dev
        .unique_all(
            raw2.raw(),
            &neg,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap_err();
    assert!(is_out_of_range(&err), "negative-min full cap: {err:?}");
    assert!(!err_text(&err).contains(&prefix), "negative-min is inherited/unprefixed: {err:?}");
    assert_i32_canary(&v, 2, sv);
    assert_usize_canary(&i, 2, su);
    assert_usize_canary(&inv, 2, su);
    assert_usize_canary(&c, 2, su);

    // Nonzero 0-D offset over a multi-element buffer reads exactly that element (index 2 of
    // [9, 7, 5, 3]) and truncates outputs to u = 1; offset == len still reports bounds.
    let multi = rt::asarray((vec![9_i32, 7, 5, 3], &dev));
    let zero_d_at2 = unsafe { Layout::<IxD>::new_unchecked(vec![], vec![], 2) };
    let mut v = canary_i32(&dev, 2, sv);
    let mut i = canary_usize(&dev, 2, su);
    let mut inv = canary_usize(&dev, 2, su);
    let mut c = canary_usize(&dev, 2, su);
    assert_eq!(
        dev.unique_all(
            multi.raw(),
            &zero_d_at2,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap(),
        1
    );
    assert_eq!((raw_host(&v), raw_host(&i), raw_host(&inv), raw_host(&c)), (vec![5], vec![0], vec![0], vec![1]));
    let mut v = canary_i32(&dev, 2, sv);
    assert_eq!(dev.unique_values(multi.raw(), &zero_d_at2, raw_mut_uninit(&mut v)).unwrap(), 1);
    assert_eq!(raw_host(&v), vec![5]);
    let zero_d_len_multi = unsafe { Layout::<IxD>::new_unchecked(vec![], vec![], 4) };
    let mut v = canary_i32(&dev, 1, sv);
    let err = dev.unique_values(multi.raw(), &zero_d_len_multi, raw_mut_uninit(&mut v)).unwrap_err();
    assert!(is_layout_error(&err), "0-D multi offset==len: {err:?}");
    assert!(err_text(&err).contains(&prefix));
    assert_i32_canary(&v, 1, sv);

    // Valid broadcast with an offset, direct success and truncation beyond capacity.
    let broadcast_raw = vec![9_i32, 5, 1, 5, 8];
    let bc_buf = rt::asarray((broadcast_raw.clone(), &dev));
    let bc_la = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![0, 1], 1) };
    let mut v = canary_i32(&dev, 7, sv);
    let mut i = canary_usize(&dev, 7, su);
    let mut inv = canary_usize(&dev, 7, su);
    let mut c = canary_usize(&dev, 7, su);
    let u = dev
        .unique_all(
            bc_buf.raw(),
            &bc_la,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap();
    assert_eq!(u, 2);
    assert_eq!((v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len()), (2, 2, 6, 2));
    assert_eq!(raw_host(&v), vec![1, 5]);
    assert_eq!(raw_host(&i), vec![1, 0]);
    assert_eq!(raw_host(&c), vec![2, 4]);
    // Row-major visit [5,1,5,5,1,5]: slots 1->0, 5->1.
    assert_eq!(raw_host(&inv), vec![1, 0, 1, 1, 0, 1]);
}

#[test]
fn unique_direct_canaries_and_truncation() {
    require_device!();
    let dev = DeviceCuda::new(0);
    let n = 6usize;
    let pad = 3usize;
    let cap = n + pad;
    let sv = -777_i32;
    let su = usize::MAX - 1;
    let raw = vec![5_i32, 2, 5, 1, 5, 2];
    let input = rt::asarray((raw.clone(), &dev));
    let la = unsafe { Layout::<IxD>::new_unchecked(vec![2, 3], vec![3, 1], 0) };

    // Extra capacity: outputs are truncated to u (inverse to n) and hold no stale prefix before
    // this call; inputs are unchanged.
    let mut v = canary_i32(&dev, cap, sv);
    let mut i = canary_usize(&dev, cap, su);
    let mut inv = canary_usize(&dev, cap, su);
    let mut c = canary_usize(&dev, cap, su);
    let u = dev
        .unique_all(
            input.raw(),
            &la,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap();
    assert_eq!(u, 3);
    assert_eq!(v.raw().len(), 3);
    assert_eq!(i.raw().len(), 3);
    assert_eq!(c.raw().len(), 3);
    assert_eq!(inv.raw().len(), n);
    assert_eq!(raw_host(&v), vec![1, 2, 5]);
    assert_eq!(raw_host(&i), vec![3, 1, 0]);
    assert_eq!(raw_host(&c), vec![1, 2, 3]);
    assert_eq!(raw_host(&inv), vec![2, 1, 2, 0, 2, 1]);
    assert_eq!(raw_host(&input), raw, "successful call leaves input unchanged");

    // values-only extras: same truncation and prefix.
    let mut vv = canary_i32(&dev, cap, sv);
    assert_eq!(dev.unique_values(input.raw(), &la, raw_mut_uninit(&mut vv)).unwrap(), 3);
    assert_eq!(vv.raw().len(), 3);
    assert_eq!(raw_host(&vv), vec![1, 2, 5]);
    assert_eq!(raw_host(&input), raw);

    // Capacity exactly n writes all n words (inverse) and u words (others).
    let mut v = canary_i32(&dev, n, sv);
    let mut i = canary_usize(&dev, n, su);
    let mut inv = canary_usize(&dev, n, su);
    let mut c = canary_usize(&dev, n, su);
    let u = dev
        .unique_all(
            input.raw(),
            &la,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap();
    assert_eq!(u, 3);
    assert_eq!((v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len()), (3, 3, n, 3));
    assert_eq!(raw_host(&v), vec![1, 2, 5]);
    assert_eq!(raw_host(&i), vec![3, 1, 0]);
    assert_eq!(raw_host(&c), vec![1, 2, 3]);
    assert_eq!(raw_host(&inv), vec![2, 1, 2, 0, 2, 1]);

    // Duplicate-heavy input: u = 2, counts/inverse align.
    let dup = rt::asarray((vec![4_i32, 4, 4, 4, 4, 4], &dev));
    let mut v = canary_i32(&dev, cap, sv);
    let mut i = canary_usize(&dev, cap, su);
    let mut inv = canary_usize(&dev, cap, su);
    let mut c = canary_usize(&dev, cap, su);
    assert_eq!(
        dev.unique_all(
            dup.raw(),
            &la,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap(),
        1
    );
    assert_eq!((v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len()), (1, 1, n, 1));
    assert_eq!(raw_host(&v), vec![4]);
    assert_eq!(raw_host(&i), vec![0]);
    assert_eq!(raw_host(&c), vec![6]);
    assert_eq!(raw_host(&inv), vec![0; 6]);

    // Empty input with canary outputs: all outputs truncate to 0 and no launch writes.
    let empty = rt::asarray((Vec::<i32>::new(), &dev));
    let empty_la = unsafe { Layout::<IxD>::new_unchecked(vec![2, 0], vec![0, 0], 0) };
    let mut v = canary_i32(&dev, 4, sv);
    let mut i = canary_usize(&dev, 4, su);
    let mut inv = canary_usize(&dev, 4, su);
    let mut c = canary_usize(&dev, 4, su);
    assert_eq!(
        dev.unique_all(
            empty.raw(),
            &empty_la,
            raw_mut_uninit(&mut v),
            raw_mut_uninit(&mut i),
            raw_mut_uninit(&mut inv),
            raw_mut_uninit(&mut c),
        )
        .unwrap(),
        0
    );
    assert_eq!((v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len()), (0, 0, 0, 0));
    let mut vv = canary_i32(&dev, 4, sv);
    assert_eq!(dev.unique_values(empty.raw(), &empty_la, raw_mut_uninit(&mut vv)).unwrap(), 0);
    assert_eq!(vv.raw().len(), 0);
}

/* #endregion */

/* #region tiers, grid boundaries and large complex */

fn host_orderable_i32_expected(visit: &[i32]) -> (Vec<i32>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut values = visit.to_vec();
    values.sort_unstable();
    values.dedup();
    let mut counts = vec![0usize; values.len()];
    let mut indices = vec![usize::MAX; values.len()];
    let mut inverse = vec![0usize; visit.len()];
    let map: std::collections::HashMap<i32, usize> =
        values.iter().copied().enumerate().map(|(slot, v)| (v, slot)).collect();
    for (pos, &v) in visit.iter().enumerate() {
        let slot = map[&v];
        if indices[slot] == usize::MAX {
            indices[slot] = pos;
        }
        counts[slot] += 1;
        inverse[pos] = slot;
    }
    (values, indices, inverse, counts)
}

fn check_orderable_large(dev: &DeviceCuda, visit: &[i32], order: FlagOrder, ctx: &str) {
    let n = visit.len();
    let a = rt::asarray((visit.to_vec(), [n], dev));
    let (want_v, want_i, want_inv, want_c) = host_orderable_i32_expected(visit);
    let r = rt::unique_all(&a);
    let u = want_v.len();
    assert_eq!(r.values.size(), u, "{ctx}: u");
    assert_eq!(r.indices.size(), u, "{ctx}: u indices");
    assert_eq!(r.counts.size(), u, "{ctx}: u counts");
    assert_eq!(r.inverse_indices.size(), n, "{ctx}: inverse size");
    assert_eq!(host_visit(&r.values, order), want_v, "{ctx}: values");
    assert_eq!(host_visit(&r.indices, order), want_i, "{ctx}: indices");
    assert_eq!(host_visit(&r.counts, order), want_c, "{ctx}: counts");
    assert_eq!(host_visit(&r.inverse_indices, order), want_inv, "{ctx}: inverse");
    assert!(layout_is_contig_order(r.values.layout(), &[u], order), "{ctx}: values layout");
    assert!(layout_is_contig_order(r.inverse_indices.layout(), &[n], order), "{ctx}: inverse layout");
    let vv = rt::unique_values(&a);
    assert_eq!(vv.size(), u, "{ctx}: values-only u");
    assert_eq!(host_visit(&vv, order), want_v, "{ctx}: values-only values");
}

#[test]
fn unique_tiers_and_compaction_grid_boundaries() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        // Sizes straddling block/warp/chunk/grid powers and the 256-block cap.
        let sizes = [1usize, 2, 255, 256, 257, 511, 512, 513, 1024, 1025, 65_535, 65_536, 65_537, 1_048_577];
        for &n in &sizes {
            let dedup: Vec<i32> = (0..n).map(|i| ((i * 37 + 11) % 257) as i32).collect();
            check_orderable_large(&dev, &dedup, order, &format!("dedup n={n} {order:?}"));
        }
        for &n in &[64usize, 65_535, 65_536, 65_537, 1_048_577] {
            let all_unique: Vec<i32> = (0..n).map(|i| i as i32).collect();
            check_orderable_large(&dev, &all_unique, order, &format!("all-unique n={n} {order:?}"));
            let reversed: Vec<i32> = (0..n).map(|i| (n - 1 - i) as i32).collect();
            check_orderable_large(&dev, &reversed, order, &format!("reversed n={n} {order:?}"));
            let all_same = vec![42_i32; n];
            check_orderable_large(&dev, &all_same, order, &format!("all-same n={n} {order:?}"));
        }

        // Large broadcast: n = 1,048,576 (grid 256, chunk 4096) from a [1, 1024] row base
        // broadcast to [1024, 1024]; exercises n >> storage and the fixed-grid chunk path.
        let n = 1024 * 1024;
        let base: Vec<i32> = (0..1024).map(|j| j % 13).collect();
        let b = rt::asarray((base, [1usize, 1024], &dev));
        let view = rt::broadcast_to(&b, vec![1024, 1024]);
        let r = rt::unique_all(&view);
        assert_eq!(r.values.size(), 13, "broadcast u");
        assert_eq!(host_visit(&r.values, order), (0..13).collect::<Vec<i32>>(), "broadcast values");
        let want_counts: Vec<usize> = (0..13).map(|v| if v < 10 { 79 * 1024 } else { 78 * 1024 }).collect();
        assert_eq!(host_visit(&r.counts, order), want_counts, "broadcast counts");
        let want_indices: Vec<usize> =
            if order == RowMajor { (0..13).collect() } else { (0..13).map(|v| v * 1024).collect() };
        assert_eq!(host_visit(&r.indices, order), want_indices, "broadcast indices");
        let inv = host_visit(&r.inverse_indices, order);
        assert_eq!(inv.len(), n, "broadcast inverse length");
        if order == RowMajor {
            for (p, &slot) in inv.iter().enumerate() {
                assert_eq!(slot, (p % 1024) % 13, "broadcast inverse pos {p}");
            }
        } else {
            for (p, &slot) in inv.iter().enumerate() {
                assert_eq!(slot, (p / 1024) % 13, "broadcast inverse pos {p}");
            }
        }
        assert!(layout_is_contig_order(r.inverse_indices.layout(), &[1024, 1024], order), "broadcast inverse layout");
    }
}

fn host_complex_first_occurrence(input: &[c64]) -> (Vec<c64>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut map: std::collections::HashMap<(u64, u64), usize> = std::collections::HashMap::new();
    let mut values = Vec::new();
    let mut indices = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut inverse = Vec::with_capacity(input.len());
    for (pos, z) in input.iter().enumerate() {
        let nan_bearing = z.re.is_nan() || z.im.is_nan();
        let norm = |x: f64| if x == 0.0 { 0.0_f64.to_bits() } else { x.to_bits() };
        let key = (norm(z.re), norm(z.im));
        // NaN-bearing complex values are always distinct; finite values merge by equal components
        // with signed zeros treated as equal (first-seen bits preserved).
        let existing = if nan_bearing { None } else { map.get(&key).copied() };
        let slot = match existing {
            Some(slot) => {
                counts[slot] += 1;
                slot
            },
            None => {
                let slot = values.len();
                if !nan_bearing {
                    map.insert(key, slot);
                }
                values.push(*z);
                indices.push(pos);
                counts.push(1);
                slot
            },
        };
        inverse.push(slot);
    }
    (values, indices, inverse, counts)
}

fn check_complex_large(dev: &DeviceCuda, input: &[c64], order: FlagOrder, ctx: &str) {
    let n = input.len();
    let a = rt::asarray((input.to_vec(), [n], dev));
    let (want_v, want_i, want_inv, want_c) = host_complex_first_occurrence(input);
    let r = rt::unique_all(&a);
    let u = want_v.len();
    assert_eq!(r.values.size(), u, "{ctx}: u");
    assert_eq!(r.indices.size(), u, "{ctx}: u indices");
    assert_eq!(r.counts.size(), u, "{ctx}: u counts");
    assert_eq!(r.inverse_indices.size(), n, "{ctx}: inverse size");
    assert_bits_eq(&host_visit(&r.values, order), &want_v, &format!("{ctx}: values"));
    assert_eq!(host_visit(&r.indices, order), want_i, "{ctx}: indices");
    assert_eq!(host_visit(&r.counts, order), want_c, "{ctx}: counts");
    assert_eq!(host_visit(&r.inverse_indices, order), want_inv, "{ctx}: inverse");
    let vv = rt::unique_values(&a);
    assert_eq!(vv.size(), u, "{ctx}: values-only u");
    assert_bits_eq(&host_visit(&vv, order), &want_v, &format!("{ctx}: values-only values"));
}

#[test]
fn unique_large_complex_tiers() {
    require_device!();
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);

        // 65,537 all-unique c64: identity order, second argsort over u = 65,537 entries.
        let n = 65_537usize;
        let input: Vec<c64> = (0..n).map(|i| c64::new(i as f64, ((i % 7) as f64) - 3.0)).collect();
        check_complex_large(&dev, &input, order, &format!("all-unique c64 n={n} {order:?}"));
        // Explicit identity assertions for the first/last slots and counts.
        let a = rt::asarray((input.clone(), [n], &dev));
        let r = rt::unique_all(&a);
        let idx = host_visit(&r.indices, order);
        assert_eq!(idx, (0..n).collect::<Vec<_>>(), "all-unique indices");
        assert!(host_visit(&r.counts, order).iter().all(|&c| c == 1), "all-unique counts");
        let inv = host_visit(&r.inverse_indices, order);
        assert_eq!(inv, (0..n).collect::<Vec<_>>(), "all-unique inverse");

        // 262,145 dedup-heavy c64: first occurrences appear in reverse sorted order in the
        // first 257 positions, followed by cyclic repeats. u = 257, first_pos is descending, so
        // the second argsort/rank/direct-final path does real work at a large n.
        let n = 262_145usize;
        let input: Vec<c64> = (0..n)
            .map(|p| {
                let v = 256 - (p % 257);
                c64::new(v as f64, -(v as f64))
            })
            .collect();
        check_complex_large(&dev, &input, order, &format!("dedup c64 n={n} {order:?}"));
        let a = rt::asarray((input.clone(), [n], &dev));
        let r = rt::unique_all(&a);
        assert_eq!(r.values.size(), 257);
        let vals = host_visit(&r.values, order);
        for (i, z) in vals.iter().enumerate() {
            let v = (256 - i) as f64;
            assert_eq!(z.re.to_bits(), v.to_bits(), "first occurrence real slot {i}");
            assert_eq!(z.im.to_bits(), (-v).to_bits(), "first occurrence imag slot {i}");
        }
        assert_eq!(host_visit(&r.indices, order), (0..257).collect::<Vec<_>>(), "dedup indices");
        assert_eq!(host_visit(&r.inverse_indices, order), (0..n).map(|p| p % 257).collect::<Vec<_>>(), "dedup inverse");
        let counts = host_visit(&r.counts, order);
        let mut want_counts = vec![0usize; 257];
        for p in 0..n {
            let v = 256 - (p % 257);
            want_counts[256 - v] += 1;
        }
        assert_eq!(counts, want_counts, "dedup counts");

        // All-same complex at a grid tier: u = 1 with a large inverse.
        let n = 65_537usize;
        let same = vec![c64::new(3.5, -2.25); n];
        check_complex_large(&dev, &same, order, &format!("all-same c64 n={n} {order:?}"));
        let a = rt::asarray((same, [n], &dev));
        let r = rt::unique_all(&a);
        assert_eq!(r.values.size(), 1);
        assert_eq!(host_visit(&r.counts, order), vec![n]);
        assert_eq!(host_visit(&r.indices, order), vec![0]);
        assert_eq!(host_visit(&r.inverse_indices, order), vec![0; n]);
    }
}

/* #endregion */

/* #region roundtrip and consistency */

fn same_i32(got: &i32, want: &i32) -> bool {
    got == want
}

fn same_f64(got: &f64, want: &f64) -> bool {
    if got.is_nan() || want.is_nan() {
        got.to_bits() == want.to_bits()
    } else if *got == 0.0 && *want == 0.0 {
        true
    } else {
        got.to_bits() == want.to_bits()
    }
}

fn same_c64(got: &c64, want: &c64) -> bool {
    let got_nan = got.re.is_nan() || got.im.is_nan();
    let want_nan = want.re.is_nan() || want.im.is_nan();
    if got_nan || want_nan {
        return got.re.to_bits() == want.re.to_bits() && got.im.to_bits() == want.im.to_bits();
    }
    let comp = |a: f64, b: f64| (a == 0.0 && b == 0.0) || a.to_bits() == b.to_bits();
    comp(got.re, want.re) && comp(got.im, want.im)
}

fn assert_unique_invariants<T: RawBits>(
    values: &[T],
    indices: &[usize],
    inverse: &[usize],
    counts: &[usize],
    visit: &[T],
    same_merged: impl Fn(&T, &T) -> bool,
    ctx: &str,
) {
    let n = visit.len();
    let u = values.len();
    assert_eq!(indices.len(), u, "{ctx}: indices length");
    assert_eq!(counts.len(), u, "{ctx}: counts length");
    assert_eq!(inverse.len(), n, "{ctx}: inverse length");
    assert_eq!(counts.iter().sum::<usize>(), n, "{ctx}: counts sum");
    let mut histogram = vec![0usize; u];
    for (pos, &slot) in inverse.iter().enumerate() {
        assert!(slot < u, "{ctx}: inverse[{pos}]={slot} out of range");
        histogram[slot] += 1;
        assert!(
            same_merged(&values[slot], &visit[pos]),
            "{ctx}: gather slot {slot} at visit {pos}: values {:?} vs input {:?}",
            values[slot].raw_bits(),
            visit[pos].raw_bits()
        );
    }
    assert_eq!(histogram, counts, "{ctx}: inverse histogram");
    for (slot, &pos) in indices.iter().enumerate() {
        assert!(pos < n, "{ctx}: indices[{slot}]={pos} out of range");
        assert_eq!(values[slot].raw_bits(), visit[pos].raw_bits(), "{ctx}: values[indices[{slot}]] raw bits");
        assert_eq!(inverse[pos], slot, "{ctx}: inverse at first occurrence {pos}");
    }
}

fn check_roundtrip_view<T, V, F>(view: V, visit: &[T], order: FlagOrder, same_merged: F, ctx: &str)
where
    V: TensorViewAPI<Type = T, Backend = DeviceCuda, Dim = IxD>,
    T: CudaSortCmp + Clone + PartialEq + Send + Sync + 'static + RawBits,
    F: Fn(&T, &T) -> bool,
    DeviceCuda: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let view_shape = view.view().layout().shape().clone();
    let r = rt::unique_all(view.view());
    let u = r.values.size();
    let vals = host_visit(&r.values, order);
    let idx = host_visit(&r.indices, order);
    let inv = host_visit(&r.inverse_indices, order);
    let cnt = host_visit(&r.counts, order);
    assert_unique_invariants(&vals, &idx, &inv, &cnt, visit, &same_merged, ctx);
    assert_eq!(r.values.shape(), &[u], "{ctx}: values shape");
    assert_eq!(r.indices.shape(), &[u], "{ctx}: indices shape");
    assert_eq!(r.counts.shape(), &[u], "{ctx}: counts shape");
    assert_eq!(r.inverse_indices.shape(), view_shape.as_slice(), "{ctx}: inverse shape");
    assert!(layout_is_contig_order(r.inverse_indices.layout(), &view_shape, order), "{ctx}: inverse layout");
    // Derived wrappers agree with unique_all.
    let vv = rt::unique_values(view.view());
    assert_bits_eq(&host_visit(&vv, order), &vals, ctx);
    assert_eq!(vv.shape(), &[u], "{ctx}: unique_values shape");
    let cg = rt::unique_counts(view.view());
    assert_bits_eq(&host_visit(&cg.values, order), &vals, ctx);
    assert_eq!(host_visit(&cg.counts, order), cnt, "{ctx}: unique_counts counts");
    let ig = rt::unique_inverse(view.view());
    assert_bits_eq(&host_visit(&ig.values, order), &vals, ctx);
    assert_eq!(host_visit(&ig.inverse_indices, order), inv, "{ctx}: unique_inverse inverse");
    // Fallible forms agree as well.
    let (fv, fi, finv, fc): (
        Tensor<T, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
        Tensor<usize, DeviceCuda, IxD>,
    ) = rt::unique_all_f(view.view()).rstsr_unwrap().into();
    assert_bits_eq(&host_visit(&fv, order), &vals, ctx);
    assert_eq!(host_visit(&fi, order), idx, "{ctx}: _f indices");
    assert_eq!(host_visit(&finv, order), inv, "{ctx}: _f inverse");
    assert_eq!(host_visit(&fc, order), cnt, "{ctx}: _f counts");
}

fn check_roundtrip_1d<T, F>(visit: &[T], order: FlagOrder, same_merged: F, ctx: &str)
where
    T: CudaSortCmp + Clone + PartialEq + Send + Sync + 'static + RawBits,
    F: Fn(&T, &T) -> bool,
    DeviceCuda: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>
        + DeviceToCpuAPI<T>
        + DeviceToCpuAPI<usize>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(order);
    let a = rt::asarray((visit.to_vec(), [visit.len()], &dev));
    check_roundtrip_view(&a, visit, order, same_merged, ctx);
}

#[test]
fn unique_roundtrip_and_wrapper_consistency() {
    require_device!();
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0011);
    let nan2 = f64::from_bits(0x7ff8_0000_0000_0012);
    let neg_nan = f64::from_bits(0xfff8_0000_0000_0013);
    let snan = f64::from_bits(0x7ff0_0000_0000_0014);
    let fspecials = vec![nan1, 1.0, nan2, neg_nan, -0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, 1.0, snan, nan1, 0.0];
    let cspecials = vec![
        c64::new(2.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(2.0, 0.0),
        c64::new(0.0, -0.0),
        c64::new(-0.0, 0.0),
        c64::new(f64::NAN, 0.0),
        c64::new(0.0, f64::NAN),
        c64::new(f64::NAN, 0.0),
        c64::new(f64::NAN, f64::NAN),
        c64::new(f64::NAN, 0.0),
        c64::new(1.0, 0.0),
        c64::new(0.0, 0.0),
    ];
    let all_unique_i32: Vec<i32> = (0..33).map(|i| i * 3 - 10).collect();
    let reverse_i32: Vec<i32> = (0..40).rev().collect();
    let dedup_i32: Vec<i32> = (0..257).map(|i| (i * 37 + 11) % 23).collect();

    for order in [RowMajor, ColMajor] {
        check_roundtrip_1d(&[7_i32; 17], order, same_i32, "roundtrip i32 all-equal");
        check_roundtrip_1d(&all_unique_i32, order, same_i32, "roundtrip i32 all-unique");
        check_roundtrip_1d(&reverse_i32, order, same_i32, "roundtrip i32 reverse");
        check_roundtrip_1d(&dedup_i32, order, same_i32, "roundtrip i32 dedup");
        check_roundtrip_1d(&fspecials, order, same_f64, "roundtrip f64 specials");
        check_roundtrip_1d(&[-0.0_f64; 9], order, same_f64, "roundtrip f64 all-equal zeros");
        check_roundtrip_1d(&cspecials, order, same_c64, "roundtrip c64 specials");
        check_roundtrip_1d(&[c64::new(3.5, -2.25); 13], order, same_c64, "roundtrip c64 all-equal");

        // Layout view: transposed 2-D view, expected visit order derived from the raw storage and
        // the view layout.
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let shape = [2usize, 4];
        let logical = vec![3_i32, 1, 2, 1, 2, 3, 1, 3];
        let mem = logical_to_memory(&logical, &shape, order);
        let base = rt::asarray((mem.clone(), shape.to_vec(), &dev));
        let view = base.swapaxes(0, 1);
        let visit =
            visit_sequence_from_raw(&mem, view.layout().shape(), view.layout().stride(), view.layout().offset(), order);
        check_roundtrip_view(&view, &visit, order, same_i32, "roundtrip transposed view");

        // Broadcast view: [1, 5] base broadcast to [3, 5], n > storage (valid under both
        // default orders because the base varies along the trailing dimension).
        let base_logical = vec![3_i32, 1, 2, 1, 3];
        let base_mem = logical_to_memory(&base_logical, &[1, 5], order);
        let base = rt::asarray((base_mem.clone(), [1usize, 5], &dev));
        let view = rt::broadcast_to(&base, vec![3, 5]);
        let visit = visit_sequence_from_raw(
            &base_mem,
            view.layout().shape(),
            view.layout().stride(),
            view.layout().offset(),
            order,
        );
        check_roundtrip_view(&view, &visit, order, same_i32, "roundtrip broadcast view");
    }
}

/* #endregion */

/* #region stream attribution and ordering */

unsafe extern "C" fn hold_unique_stream(arg: *mut std::ffi::c_void) {
    let flag = unsafe { &*(arg as *const std::sync::atomic::AtomicBool) };
    while !flag.load(std::sync::atomic::Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

struct UniqueStreamRelease<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for UniqueStreamRelease<'_> {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

fn hold_unique_stream_until_release<'a>(
    device: &DeviceCuda,
    flag: &'a std::sync::atomic::AtomicBool,
) -> UniqueStreamRelease<'a> {
    unsafe {
        #[cfg(not(rstsr_hip))]
        crate::backend::cudarc::driver::result::stream::launch_host_function(
            device.stream().inner().cu_stream(),
            hold_unique_stream,
            flag as *const _ as *mut std::ffi::c_void,
        )
        .unwrap();
        #[cfg(rstsr_hip)]
        hiprc::hip::sys::hipLaunchHostFunc(
            device.stream().inner().cu_stream(),
            Some(hold_unique_stream),
            flag as *const _ as *mut std::ffi::c_void,
        )
        .result()
        .unwrap();
    }
    UniqueStreamRelease(flag)
}

#[test]
fn unique_foreign_streams_and_prior_work() {
    require_device!();
    let d1 = DeviceCuda::new(0);
    let d2 = d1.new_stream_f().unwrap();
    let visit = vec![4_i32, 1, 3, 2, 6, 5, 0, 7, 8, 9, 11, 10];
    let shape = [3usize, 4];
    let (want_v, want_i, want_inv, want_c) = host_orderable_i32_expected(&visit);

    // Direct: input on d2, executed on d1, caller outputs already on d1.
    {
        let a = rt::asarray((visit.clone(), shape, &d2));
        let la = a.layout().clone();
        let mut v = canary_i32(&d1, visit.len(), -777);
        let mut i = canary_usize(&d1, visit.len(), usize::MAX - 1);
        let mut inv = canary_usize(&d1, visit.len(), usize::MAX - 1);
        let mut c = canary_usize(&d1, visit.len(), usize::MAX - 1);
        let u = d1
            .unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap();
        assert_eq!(u, want_v.len());
        assert!(std::sync::Arc::ptr_eq(v.device().stream(), d1.stream()), "direct output values not on d1");
        assert!(std::sync::Arc::ptr_eq(i.device().stream(), d1.stream()), "direct output indices not on d1");
        assert!(std::sync::Arc::ptr_eq(inv.device().stream(), d1.stream()), "direct output inverse not on d1");
        assert!(std::sync::Arc::ptr_eq(c.device().stream(), d1.stream()), "direct output counts not on d1");
        d1.synchronize();
        d2.synchronize();
        assert_eq!(raw_host(&v), want_v);
        assert_eq!(raw_host(&i), want_i);
        assert_eq!(raw_host(&inv), want_inv);
        assert_eq!(raw_host(&c), want_c);
    }

    // Direct: input on d1, executed on d2, caller outputs already on d2.
    {
        let a = rt::asarray((visit.clone(), shape, &d1));
        let la = a.layout().clone();
        let mut v = canary_i32(&d2, visit.len(), -777);
        let mut i = canary_usize(&d2, visit.len(), usize::MAX - 1);
        let mut inv = canary_usize(&d2, visit.len(), usize::MAX - 1);
        let mut c = canary_usize(&d2, visit.len(), usize::MAX - 1);
        let u = d2
            .unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap();
        assert_eq!(u, want_v.len());
        assert!(std::sync::Arc::ptr_eq(v.device().stream(), d2.stream()), "direct d2 output values not on d2");
        assert!(std::sync::Arc::ptr_eq(c.device().stream(), d2.stream()), "direct d2 output counts not on d2");
        d1.synchronize();
        d2.synchronize();
        assert_eq!(raw_host(&v), want_v);
        assert_eq!(raw_host(&i), want_i);
        assert_eq!(raw_host(&inv), want_inv);
        assert_eq!(raw_host(&c), want_c);
    }

    // Wrapper: input allocated on d2, retagged to d1; outputs must be allocated on d1.
    {
        let mut a = rt::asarray((visit.clone(), shape, &d2));
        a.device_mut().set_stream(d1.stream().clone());
        let r = a.unique_all();
        for (name, t) in [
            ("values", r.values.device()),
            ("indices", r.indices.device()),
            ("inverse", r.inverse_indices.device()),
            ("counts", r.counts.device()),
        ] {
            assert!(std::sync::Arc::ptr_eq(t.stream(), d1.stream()), "wrapper output {name} not on d1");
        }
        let vonly = a.unique_values();
        assert!(std::sync::Arc::ptr_eq(vonly.device().stream(), d1.stream()), "unique_values output not on d1");
        let (vc, cc): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = a.unique_counts().into();
        assert!(std::sync::Arc::ptr_eq(vc.device().stream(), d1.stream()));
        assert!(std::sync::Arc::ptr_eq(cc.device().stream(), d1.stream()));
        let (vi, ii): (Tensor<i32, _, IxD>, Tensor<usize, _, IxD>) = a.unique_inverse().into();
        assert!(std::sync::Arc::ptr_eq(vi.device().stream(), d1.stream()));
        assert!(std::sync::Arc::ptr_eq(ii.device().stream(), d1.stream()));
        d1.synchronize();
        d2.synchronize();
        assert_eq!(crate::host_nd(&r.values), want_v);
        assert_eq!(crate::host_nd(&r.indices), want_i);
        assert_eq!(crate::host_nd(&r.inverse_indices), want_inv);
        assert_eq!(crate::host_nd(&r.counts), want_c);
        assert_eq!(crate::host_nd(&vonly), want_v);
        assert_eq!(crate::host_nd(&cc), want_c);
        assert_eq!(crate::host_nd(&ii), want_inv);
    }

    // Wrapper: input allocated on d1, retagged to d2; outputs on d2.
    {
        let mut a = rt::asarray((visit.clone(), shape, &d1));
        a.device_mut().set_stream(d2.stream().clone());
        let r = a.unique_all();
        assert!(std::sync::Arc::ptr_eq(r.values.device().stream(), d2.stream()));
        assert!(std::sync::Arc::ptr_eq(r.inverse_indices.device().stream(), d2.stream()));
        d1.synchronize();
        d2.synchronize();
        assert_eq!(crate::host_nd(&r.values), want_v);
        assert_eq!(crate::host_nd(&r.indices), want_i);
        assert_eq!(crate::host_nd(&r.inverse_indices), want_inv);
        assert_eq!(crate::host_nd(&r.counts), want_c);
    }

    // Empty input with a foreign stream: outputs are still allocated on the execution device
    // stream and have the empty shapes/layouts.
    {
        let mut e: Tensor<i32, _, IxD> = rt::zeros(([2usize, 0], &d2));
        e.device_mut().set_stream(d1.stream().clone());
        let r = e.unique_all();
        assert_eq!(r.values.shape(), &[0]);
        assert_eq!(r.indices.shape(), &[0]);
        assert_eq!(r.counts.shape(), &[0]);
        assert_eq!(r.inverse_indices.shape(), &[2, 0]);
        assert!(std::sync::Arc::ptr_eq(r.values.device().stream(), d1.stream()));
        assert!(std::sync::Arc::ptr_eq(r.inverse_indices.device().stream(), d1.stream()));
        let v = e.unique_values();
        assert_eq!(v.shape(), &[0]);
        assert!(std::sync::Arc::ptr_eq(v.device().stream(), d1.stream()));
    }

    // Col-major device/default order with a foreign execution stream: visit order, output
    // layouts and values follow the ColMajor default order.
    {
        let mut dcol = DeviceCuda::new(0);
        dcol.set_default_order(ColMajor);
        let logical = vec![5_i32, 1, 5, 0, 1, 0];
        let mem = logical_to_memory(&logical, &[2, 3], ColMajor);
        let mut a = rt::asarray((mem.clone(), [2usize, 3], &dcol));
        a.device_mut().set_stream(d1.stream().clone());
        let r = a.unique_all();
        assert!(std::sync::Arc::ptr_eq(r.values.device().stream(), d1.stream()));
        assert!(layout_is_contig_order(r.values.layout(), &[3], ColMajor));
        assert!(layout_is_contig_order(r.inverse_indices.layout(), &[2, 3], ColMajor));
        let (ev, ei, einv, ec) = host_orderable_i32_expected(&mem);
        d1.synchronize();
        assert_eq!(crate::host_nd(&r.values), ev);
        assert_eq!(crate::host_nd(&r.indices), ei);
        assert_eq!(host_visit(&r.inverse_indices, ColMajor), einv);
        assert_eq!(crate::host_nd(&r.counts), ec);
    }

    // Prior work on the same stream and on foreign streams, without host syncs in between.
    {
        let fresh = rt::asarray((visit.clone(), shape, &d2));
        let a = rt::asarray((vec![0_i32; visit.len()], shape, &d2));
        let mut v = rt::asarray((vec![-777_i32; visit.len()], &d2));
        let mut i = rt::asarray((vec![usize::MAX - 1; visit.len()], &d2));
        let mut inv = rt::asarray((vec![usize::MAX - 1; visit.len()], &d2));
        let mut c = rt::asarray((vec![usize::MAX - 1; visit.len()], &d2));
        let zero = rt::asarray((vec![0_i32; visit.len()], &d2));
        let zero_u = rt::asarray((vec![0usize; visit.len()], &d2));
        d2.synchronize();
        unsafe {
            let stream = d2.stream().inner().cu_stream();
            crate::backend::cudarc::driver::result::memcpy_dtod_async(
                a.storage().raw().device_ptr() as u64,
                fresh.storage().raw().device_ptr() as u64,
                visit.len() * std::mem::size_of::<i32>(),
                stream,
            )
            .unwrap();
            // Prior async work on the same output buffers (zeroing them) must be ordered before
            // the unique emit.
            crate::backend::cudarc::driver::result::memcpy_dtod_async(
                v.storage().raw().device_ptr() as u64,
                zero.storage().raw().device_ptr() as u64,
                visit.len() * std::mem::size_of::<i32>(),
                stream,
            )
            .unwrap();
            crate::backend::cudarc::driver::result::memcpy_dtod_async(
                c.storage().raw().device_ptr() as u64,
                zero_u.storage().raw().device_ptr() as u64,
                visit.len() * std::mem::size_of::<usize>(),
                stream,
            )
            .unwrap();
        }
        let la = a.layout().clone();
        let u = d2
            .unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap();
        assert_eq!(u, want_v.len());
        d2.synchronize();
        assert_eq!(raw_host(&v), want_v);
        assert_eq!(raw_host(&i), want_i);
        assert_eq!(raw_host(&inv), want_inv);
        assert_eq!(raw_host(&c), want_c);
    }
    {
        // Foreign input/output streams with prior work: input on d1 receives data asynchronously
        // while the call runs on d2 and outputs live on d1.
        let fresh = rt::asarray((visit.clone(), shape, &d1));
        let a = rt::asarray((vec![0_i32; visit.len()], shape, &d1));
        let mut v = canary_i32(&d1, visit.len(), -777);
        let mut i = canary_usize(&d1, visit.len(), usize::MAX - 1);
        let mut inv = canary_usize(&d1, visit.len(), usize::MAX - 1);
        let mut c = canary_usize(&d1, visit.len(), usize::MAX - 1);
        let zero = rt::asarray((vec![-5_i32; visit.len()], &d1));
        d1.synchronize();
        unsafe {
            let stream = d1.stream().inner().cu_stream();
            crate::backend::cudarc::driver::result::memcpy_dtod_async(
                a.storage().raw().device_ptr() as u64,
                fresh.storage().raw().device_ptr() as u64,
                visit.len() * std::mem::size_of::<i32>(),
                stream,
            )
            .unwrap();
            crate::backend::cudarc::driver::result::memcpy_dtod_async(
                v.storage().raw().device_ptr() as u64,
                zero.storage().raw().device_ptr() as u64,
                visit.len() * std::mem::size_of::<i32>(),
                stream,
            )
            .unwrap();
        }
        let la = a.layout().clone();
        let u = d2
            .unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap();
        assert_eq!(u, want_v.len());
        d1.synchronize();
        d2.synchronize();
        assert_eq!(raw_host(&v), want_v);
        assert_eq!(raw_host(&i), want_i);
        assert_eq!(raw_host(&inv), want_inv);
        assert_eq!(raw_host(&c), want_c);
    }

    // Complex route: wrapper input allocated on d2 and retagged to d1 (outputs on d1), plus
    // direct execution on d2 with caller outputs on d1 after prior async work.
    {
        let z_visit = vec![
            c64::new(2.0, 0.0),
            c64::new(1.0, 0.0),
            c64::new(2.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(-0.0, 0.0),
            c64::new(1.0, 0.0),
        ];
        let (zv, zi, zinv, zc) = host_complex_first_occurrence(&z_visit);
        let mut a = rt::asarray((z_visit.clone(), [z_visit.len()], &d2));
        a.device_mut().set_stream(d1.stream().clone());
        let r = a.unique_all();
        assert!(std::sync::Arc::ptr_eq(r.values.device().stream(), d1.stream()));
        assert!(std::sync::Arc::ptr_eq(r.inverse_indices.device().stream(), d1.stream()));
        let vonly = a.unique_values();
        assert!(std::sync::Arc::ptr_eq(vonly.device().stream(), d1.stream()));
        d1.synchronize();
        d2.synchronize();
        assert_bits_eq(&crate::host_nd(&r.values), &zv, "foreign complex wrapper values");
        assert_eq!(crate::host_nd(&r.indices), zi);
        assert_eq!(crate::host_nd(&r.inverse_indices), zinv);
        assert_eq!(crate::host_nd(&r.counts), zc);
        assert_bits_eq(&crate::host_nd(&vonly), &zv, "foreign complex wrapper values-only");

        let a = rt::asarray((z_visit.clone(), [z_visit.len()], &d1));
        let la = a.layout().clone();
        let n = z_visit.len();
        let mut v = rt::asarray((vec![c64::new(-999.0, -999.0); n], &d1));
        let mut i = canary_usize(&d1, n, usize::MAX - 1);
        let mut inv = canary_usize(&d1, n, usize::MAX - 1);
        let mut c = canary_usize(&d1, n, usize::MAX - 1);
        let zero = rt::asarray((vec![c64::new(-5.0, -5.0); n], &d1));
        d1.synchronize();
        unsafe {
            crate::backend::cudarc::driver::result::memcpy_dtod_async(
                v.storage().raw().device_ptr() as u64,
                zero.storage().raw().device_ptr() as u64,
                n * std::mem::size_of::<c64>(),
                d1.stream().inner().cu_stream(),
            )
            .unwrap();
        }
        let u = d2
            .unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap();
        assert_eq!(u, zv.len());
        d1.synchronize();
        d2.synchronize();
        let got_v = raw_host(&v);
        assert_bits_eq(&got_v, &zv, "foreign complex direct values");
        assert_eq!(raw_host(&i), zi);
        assert_eq!(raw_host(&inv), zinv);
        assert_eq!(raw_host(&c), zc);
    }
}

fn check_pending_input_blocks(
    input_rows: Vec<i32>,
    shape: Vec<usize>,
    foreign: bool,
    direct: bool,
    values_only: bool,
    drop_input: bool,
    ctx: &'static str,
) {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};

    assert!(!input_rows.is_empty(), "pending-input helper used for nonempty inputs");
    let n = input_rows.len();
    let (want_v, want_i, want_inv, want_c) = host_orderable_i32_expected(&input_rows);
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (call_tx, call_rx) = mpsc::channel::<()>();
    let (final_tx, final_rx) = mpsc::channel::<std::result::Result<(), String>>();
    let flag = Arc::new(AtomicBool::new(false));
    let flag_thread = flag.clone();
    let shape_thread = shape.clone();
    let handle = std::thread::spawn(move || {
        let d1 = DeviceCuda::new(0);
        let d2 = d1.new_stream_f().unwrap();
        let exec = if foreign { &d2 } else { &d1 };
        let fresh = rt::asarray((input_rows, shape_thread, &d1));
        let shape_out = shape.clone();
        let mut a = rt::asarray((vec![0_i32; n], shape, &d1));
        let la = a.layout().clone();
        let mut v = rt::asarray((vec![-777_i32; n], exec));
        let mut i = rt::asarray((vec![usize::MAX - 1; n], exec));
        let mut inv = rt::asarray((vec![usize::MAX - 1; n], exec));
        let mut c = rt::asarray((vec![usize::MAX - 1; n], exec));
        d1.synchronize();
        let release = hold_unique_stream_until_release(&d1, &flag_thread);
        unsafe {
            crate::backend::cudarc::driver::result::memcpy_dtod_async(
                a.storage().raw().device_ptr() as u64,
                fresh.storage().raw().device_ptr() as u64,
                n * std::mem::size_of::<i32>(),
                d1.stream().inner().cu_stream(),
            )
            .unwrap();
        }
        if foreign && !direct {
            a.device_mut().set_stream(d2.stream().clone());
        }
        let _ = started_tx.send(());
        let result: std::result::Result<(), String> = if values_only {
            if direct {
                let res = exec.unique_values(a.raw(), &la, raw_mut_uninit(&mut v));
                let _ = call_tx.send(());
                if drop_input {
                    drop(a);
                }
                d1.synchronize();
                if foreign {
                    d2.synchronize();
                }
                drop(fresh);
                drop(release);
                match res {
                    Ok(u) => {
                        let out: std::result::Result<(), String> = if u != want_v.len() {
                            Err(format!("u {u} != {}", want_v.len()))
                        } else if raw_host(&v) != want_v {
                            Err(format!("values {:?} != {:?}", raw_host(&v), want_v))
                        } else if v.raw().len() != u {
                            Err(format!("values raw len {} != u {u}", v.raw().len()))
                        } else if !std::sync::Arc::ptr_eq(v.device().stream(), exec.stream()) {
                            Err("direct values output stream mismatch".to_string())
                        } else {
                            Ok(())
                        };
                        out
                    },
                    Err(e) => Err(format!("direct unique_values error: {e:?}")),
                }
            } else {
                let out = a.unique_values();
                let _ = call_tx.send(());
                if drop_input {
                    drop(a);
                }
                d1.synchronize();
                if foreign {
                    d2.synchronize();
                }
                drop(fresh);
                drop(release);
                let got = crate::host_nd(&out);
                if got != want_v {
                    Err(format!("values {got:?} != {want_v:?}"))
                } else if out.shape() != &[want_v.len()] {
                    Err(format!("values shape {:?}", out.shape()))
                } else if !std::sync::Arc::ptr_eq(out.device().stream(), exec.stream()) {
                    Err("wrapper values output stream mismatch".to_string())
                } else {
                    Ok(())
                }
            }
        } else if direct {
            let res = exec.unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            );
            let _ = call_tx.send(());
            if drop_input {
                drop(a);
            }
            d1.synchronize();
            if foreign {
                d2.synchronize();
            }
            drop(fresh);
            drop(release);
            match res {
                Ok(u) => {
                    if u != want_v.len() {
                        Err(format!("u {u} != {}", want_v.len()))
                    } else if (v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len())
                        != (want_v.len(), want_v.len(), n, want_v.len())
                    {
                        Err("direct output truncation mismatch".to_string())
                    } else if raw_host(&v) != want_v
                        || raw_host(&i) != want_i
                        || raw_host(&inv) != want_inv
                        || raw_host(&c) != want_c
                    {
                        Err("direct unique_all output mismatch".to_string())
                    } else if !std::sync::Arc::ptr_eq(v.device().stream(), exec.stream())
                        || !std::sync::Arc::ptr_eq(inv.device().stream(), exec.stream())
                    {
                        Err("direct unique_all output stream mismatch".to_string())
                    } else {
                        Ok(())
                    }
                },
                Err(e) => Err(format!("direct unique_all error: {e:?}")),
            }
        } else {
            let r = a.unique_all();
            let _ = call_tx.send(());
            if drop_input {
                drop(a);
            }
            d1.synchronize();
            if foreign {
                d2.synchronize();
            }
            drop(fresh);
            drop(release);
            let got_v = crate::host_nd(&r.values);
            let got_i = crate::host_nd(&r.indices);
            let got_inv = crate::host_nd(&r.inverse_indices);
            let got_c = crate::host_nd(&r.counts);
            if r.values.shape() != &[want_v.len()]
                || r.indices.shape() != &[want_v.len()]
                || r.counts.shape() != &[want_v.len()]
                || r.inverse_indices.shape() != &shape_out
            {
                Err(format!(
                    "wrapper shapes wrong: values {:?} inverse {:?}",
                    r.values.shape(),
                    r.inverse_indices.shape()
                ))
            } else if got_v != want_v || got_i != want_i || got_inv != want_inv || got_c != want_c {
                Err(format!("wrapper output mismatch: v={got_v:?} i={got_i:?} inv={got_inv:?} c={got_c:?}"))
            } else if !std::sync::Arc::ptr_eq(r.values.device().stream(), exec.stream())
                || !std::sync::Arc::ptr_eq(r.inverse_indices.device().stream(), exec.stream())
            {
                Err("wrapper output stream mismatch".to_string())
            } else {
                Ok(())
            }
        };
        let _ = final_tx.send(result);
    });
    started_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("pending-input thread did not start");
    std::thread::sleep(std::time::Duration::from_millis(50));
    let early = call_rx.try_recv().is_ok();
    flag.store(true, Ordering::SeqCst);
    let returned = call_rx.recv_timeout(std::time::Duration::from_secs(30));
    let final_res = final_rx.recv_timeout(std::time::Duration::from_secs(60));
    handle.join().unwrap();
    assert!(!early, "{ctx}: call returned before the pending input producer was released");
    assert!(returned.is_ok(), "{ctx}: call did not return after the producer was released");
    let final_res = final_res.expect("thread did not report its result");
    if let Err(msg) = final_res {
        panic!("{ctx}: {msg}");
    }
}

fn check_pending_input_complex(input: Vec<c64>, values_only: bool, ctx: &'static str) {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};

    let n = input.len();
    let shape = vec![n];
    let (want_v, want_i, want_inv, want_c) = host_complex_first_occurrence(&input);
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (call_tx, call_rx) = mpsc::channel::<()>();
    let (final_tx, final_rx) = mpsc::channel::<std::result::Result<(), String>>();
    let flag = Arc::new(AtomicBool::new(false));
    let flag_thread = flag.clone();
    let handle = std::thread::spawn(move || {
        let d1 = DeviceCuda::new(0);
        let d2 = d1.new_stream_f().unwrap();
        let fresh = rt::asarray((input, shape.clone(), &d1));
        let a = rt::asarray((vec![c64::new(0.0, 0.0); n], shape, &d1));
        let la = a.layout().clone();
        let mut v = rt::asarray((vec![c64::new(-999.0, -999.0); n], &d2));
        let mut i = rt::asarray((vec![usize::MAX - 1; n], &d2));
        let mut inv = rt::asarray((vec![usize::MAX - 1; n], &d2));
        let mut c = rt::asarray((vec![usize::MAX - 1; n], &d2));
        d1.synchronize();
        let release = hold_unique_stream_until_release(&d1, &flag_thread);
        unsafe {
            crate::backend::cudarc::driver::result::memcpy_dtod_async(
                a.storage().raw().device_ptr() as u64,
                fresh.storage().raw().device_ptr() as u64,
                n * std::mem::size_of::<c64>(),
                d1.stream().inner().cu_stream(),
            )
            .unwrap();
        }
        let _ = started_tx.send(());
        let res = if values_only {
            d2.unique_values(a.raw(), &la, raw_mut_uninit(&mut v))
        } else {
            d2.unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
        };
        let _ = call_tx.send(());
        drop(a);
        d1.synchronize();
        d2.synchronize();
        drop(fresh);
        drop(release);
        let result: std::result::Result<(), String> = match res {
            Ok(u) => {
                let got_v = raw_host(&v);
                if u != want_v.len() {
                    Err(format!("u {u} != {}", want_v.len()))
                } else if got_v.len() != want_v.len()
                    || got_v.iter().zip(&want_v).any(|(g, w)| g.raw_bits() != w.raw_bits())
                {
                    Err(format!("complex pending values mismatch: {got_v:?} != {want_v:?}"))
                } else if values_only {
                    if v.raw().len() != u {
                        Err(format!("values raw len {} != u {u}", v.raw().len()))
                    } else if !Arc::ptr_eq(v.device().stream(), d2.stream()) {
                        Err("values output stream mismatch".to_string())
                    } else {
                        Ok(())
                    }
                } else if (v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len())
                    != (want_v.len(), want_v.len(), n, want_v.len())
                {
                    Err("complex pending output truncation mismatch".to_string())
                } else if raw_host(&i) != want_i || raw_host(&inv) != want_inv || raw_host(&c) != want_c {
                    Err("complex pending indices/inverse/counts mismatch".to_string())
                } else if !Arc::ptr_eq(v.device().stream(), d2.stream())
                    || !Arc::ptr_eq(inv.device().stream(), d2.stream())
                {
                    Err("complex pending output stream mismatch".to_string())
                } else {
                    Ok(())
                }
            },
            Err(e) => Err(format!("complex pending call error: {e:?}")),
        };
        let _ = final_tx.send(result);
    });
    started_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("complex pending thread did not start");
    std::thread::sleep(std::time::Duration::from_millis(100));
    let early = call_rx.try_recv().is_ok();
    flag.store(true, Ordering::SeqCst);
    let returned = call_rx.recv_timeout(std::time::Duration::from_secs(30));
    let final_res = final_rx.recv_timeout(std::time::Duration::from_secs(60));
    handle.join().unwrap();
    assert!(!early, "{ctx}: call returned before the pending complex input producer was released");
    assert!(returned.is_ok(), "{ctx}: call did not return after the producer was released");
    let final_res = final_res.expect("complex pending thread did not report its result");
    if let Err(msg) = final_res {
        panic!("{ctx}: {msg}");
    }
}

#[test]
fn unique_pending_input_blocks_and_releases() {
    require_device!();
    // Warm up the orderable kernels before the held-producer cases so the channel checks observe
    // stream blocking rather than first-launch compilation.
    {
        let warm_dev = DeviceCuda::new(0);
        let warm = rt::asarray((vec![3_i32, 1, 2, 1], &warm_dev));
        let warm_z = rt::asarray((vec![c64::new(2.0, 0.0), c64::new(1.0, 0.0), c64::new(2.0, 0.0)], &warm_dev));
        let _ = rt::unique_all(&warm);
        let _ = rt::unique_values(&warm);
        let _ = rt::unique_all(&warm_z);
        let _ = rt::unique_values(&warm_z);
        warm_dev.synchronize();
    }
    #[cfg(feature = "alloc_trace")]
    let live_before = crate::witness_live();
    let visit = vec![4_i32, 1, 3, 2, 6, 5, 0, 7, 8, 9, 11, 10];
    // Wrapper foreign stream, input dropped while the output tail is pending.
    check_pending_input_blocks(visit.clone(), vec![3, 4], true, false, false, true, "wrapper foreign drop");
    // Wrapper same stream.
    check_pending_input_blocks(visit.clone(), vec![3, 4], false, false, false, true, "wrapper same stream");
    // Direct foreign stream with caller outputs on the execution stream.
    check_pending_input_blocks(visit.clone(), vec![3, 4], true, true, false, true, "direct foreign drop");
    // Direct same stream.
    check_pending_input_blocks(visit.clone(), vec![3, 4], false, true, false, false, "direct same stream");
    // Values-only wrapper foreign stream.
    check_pending_input_blocks(visit.clone(), vec![3, 4], true, false, true, true, "wrapper foreign values-only");
    // n == 1 runs the full pipeline and blocks on its pending producer.
    check_pending_input_blocks(vec![7], vec![1], true, true, false, true, "n=1 direct foreign");
    check_pending_input_blocks(vec![7], vec![1], true, false, false, true, "n=1 wrapper foreign");
    // Complex route blocks on the same single readback and releases; both output forms.
    let z_visit = vec![
        c64::new(2.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(2.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(-0.0, 0.0),
        c64::new(1.0, 0.0),
    ];
    check_pending_input_complex(z_visit.clone(), false, "complex direct foreign pending unique_all");
    check_pending_input_complex(z_visit, true, "complex direct foreign pending unique_values");
    #[cfg(feature = "alloc_trace")]
    assert_eq!(crate::witness_live(), live_before, "pending-input cases retained live buffers");
}

fn check_foreign_output_nonblocking<T>(
    input: Vec<T>,
    shape: Vec<usize>,
    order: FlagOrder,
    fill: T,
    expected: (Vec<T>, Vec<usize>, Vec<usize>, Vec<usize>),
    with_all: bool,
    ctx: &'static str,
) where
    T: CudaSortCmp + Clone + PartialEq + core::fmt::Debug + Send + Sync + 'static + RawBits,
    DeviceCuda: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<T, Raw = CudaBuffer<T>>
        + DeviceRawAPI<MaybeUninit<T>, Raw = CudaBuffer<MaybeUninit<T>>>
        + DeviceRawAPI<usize, Raw = CudaBuffer<usize>>
        + DeviceRawAPI<MaybeUninit<usize>, Raw = CudaBuffer<MaybeUninit<usize>>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, IxD>,
{
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};

    let n = input.len();
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let (final_tx, final_rx) = mpsc::channel::<std::result::Result<(), String>>();
    let flag = Arc::new(AtomicBool::new(false));
    let flag_thread = flag.clone();
    let handle = std::thread::spawn(move || {
        let mut d1 = DeviceCuda::new(0);
        d1.set_default_order(order);
        let d2 = d1.new_stream_f().unwrap();
        let a = rt::asarray((input, shape, &d2));
        let la = a.layout().clone();
        // Warm up kernels/plans before the held producer so the timing observed below is
        // stream ordering, not first-launch compilation.
        {
            let mut wv = rt::asarray((vec![fill; n], &d2));
            let mut wi = rt::asarray((vec![usize::MAX - 1; n], &d2));
            let mut winv = rt::asarray((vec![usize::MAX - 1; n], &d2));
            let mut wc = rt::asarray((vec![usize::MAX - 1; n], &d2));
            let warm = if with_all {
                d2.unique_all(
                    a.raw(),
                    &la,
                    raw_mut_uninit(&mut wv),
                    raw_mut_uninit(&mut wi),
                    raw_mut_uninit(&mut winv),
                    raw_mut_uninit(&mut wc),
                )
            } else {
                d2.unique_values(a.raw(), &la, raw_mut_uninit(&mut wv))
            };
            d2.synchronize();
            warm.expect("warm-up unique call failed");
        }
        let mut v = rt::asarray((vec![fill; n], &d1));
        let mut i = rt::asarray((vec![usize::MAX - 1; n], &d1));
        let mut inv = rt::asarray((vec![usize::MAX - 1; n], &d1));
        let mut c = rt::asarray((vec![usize::MAX - 1; n], &d1));
        let release = hold_unique_stream_until_release(&d1, &flag_thread);
        let _ = started_tx.send(());
        let res = if with_all {
            d2.unique_all(
                a.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
        } else {
            d2.unique_values(a.raw(), &la, raw_mut_uninit(&mut v))
        };
        // The call must return while d1 is still held by the output producer.
        let _ = done_tx.send(());
        // Drop the input (allocated on the execution stream) while the output tail may still be
        // waiting on the foreign output stream.
        drop(a);
        d1.synchronize();
        d2.synchronize();
        drop(release);
        let result: std::result::Result<(), String> = match res {
            Ok(u) => {
                let (want_v, want_i, want_inv, want_c) = expected;
                if with_all {
                    let got_v = raw_host(&v);
                    let got_i = raw_host(&i);
                    let got_inv = raw_host(&inv);
                    let got_c = raw_host(&c);
                    if u != want_v.len() {
                        Err(format!("u {u} != {}", want_v.len()))
                    } else if (v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len())
                        != (want_v.len(), want_v.len(), n, want_v.len())
                    {
                        Err("truncation mismatch".to_string())
                    } else if raw_bits_of(&got_v) != raw_bits_of(&want_v) {
                        // Raw bits require exact first-seen ±0 and NaN payload encodings.
                        Err(format!(
                            "value bits mismatch v={got_v:?} want_v={want_v:?} (got {:?}, want {:?})",
                            raw_bits_of(&got_v),
                            raw_bits_of(&want_v)
                        ))
                    } else if got_i != want_i || got_inv != want_inv || got_c != want_c {
                        Err(format!(
                            "output mismatch v={got_v:?} i={got_i:?} inv={got_inv:?} c={got_c:?} want_i={want_i:?} want_inv={want_inv:?} want_c={want_c:?}"
                        ))
                    } else if !std::sync::Arc::ptr_eq(v.device().stream(), d1.stream()) {
                        Err("output buffer not on d1".to_string())
                    } else {
                        Ok(())
                    }
                } else {
                    let got = raw_host(&v);
                    if u != want_v.len() {
                        Err(format!("values u {u} != {}", want_v.len()))
                    } else if raw_bits_of(&got) != raw_bits_of(&want_v) {
                        Err(format!(
                            "values bits mismatch got={got:?} want={want_v:?} (got {:?}, want {:?})",
                            raw_bits_of(&got),
                            raw_bits_of(&want_v)
                        ))
                    } else if v.raw().len() != u {
                        Err(format!("values raw len {} != u {u}", v.raw().len()))
                    } else if !std::sync::Arc::ptr_eq(v.device().stream(), d1.stream()) {
                        Err("values buffer not on d1".to_string())
                    } else {
                        Ok(())
                    }
                }
            },
            Err(e) => Err(format!("call error: {e:?}")),
        };
        let _ = final_tx.send(result);
    });
    started_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("foreign-output thread did not start");
    // If the call blocks on the held output stream, the done signal arrives only after the
    // timeout-driven release below.
    let done = done_rx.recv_timeout(std::time::Duration::from_secs(2));
    let returned_while_held = done.is_ok();
    flag.store(true, Ordering::SeqCst);
    let final_res = final_rx.recv_timeout(std::time::Duration::from_secs(60));
    handle.join().unwrap();
    assert!(returned_while_held, "{ctx}: call blocked until the foreign output producer was released");
    let final_res = final_res.expect("thread did not report its result");
    if let Err(msg) = final_res {
        panic!("{ctx}: {msg}");
    }
}

#[test]
fn unique_foreign_output_streams_do_not_block() {
    require_device!();
    #[cfg(feature = "alloc_trace")]
    let live_before = crate::witness_live();
    let visit = vec![5_i32, 2, 5, 1, 5, 2, 0, 1];
    let (want_v, want_i, want_inv, want_c) = host_orderable_i32_expected(&visit);
    check_foreign_output_nonblocking(
        visit.clone(),
        vec![visit.len()],
        RowMajor,
        -777_i32,
        (want_v, want_i, want_inv, want_c),
        true,
        "foreign output i32 unique_all",
    );
    // Values-only direct route.
    let visit = vec![5_i32, 2, 5, 1, 5, 2, 0, 1];
    let (want_v, _, _, _) = host_orderable_i32_expected(&visit);
    check_foreign_output_nonblocking(
        visit.clone(),
        vec![visit.len()],
        RowMajor,
        -777_i32,
        (want_v, vec![], vec![], vec![]),
        false,
        "foreign output i32 unique_values",
    );
    // Complex route: prepass, second argsort, rank reuse and direct final emit must also not
    // sync the foreign output stream.
    let input: Vec<c64> = vec![
        c64::new(2.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(2.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(-0.0, 0.0),
        c64::new(1.0, 0.0),
    ];
    let expected = host_complex_first_occurrence(&input);
    check_foreign_output_nonblocking(
        input.clone(),
        vec![input.len()],
        RowMajor,
        c64::new(-999.0, -999.0),
        expected.clone(),
        true,
        "foreign output c64 unique_all",
    );
    let input_len = input.len();
    let expected_values = host_complex_first_occurrence(&input).0;
    check_foreign_output_nonblocking(
        input,
        vec![input_len],
        RowMajor,
        c64::new(-999.0, -999.0),
        (expected_values, vec![], vec![], vec![]),
        false,
        "foreign output c64 unique_values",
    );
    // Both default visit orders on a 2-D input: row-major and column-major memory differ, so
    // the first-occurrence sequence exercises different complex prepass/rank/final work.
    let logical: Vec<c64> = vec![
        c64::new(2.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(2.0, 0.0),
        c64::new(0.0, 0.0),
        c64::new(-0.0, 0.0),
        c64::new(1.0, 0.0),
        c64::new(3.0, 1.0),
        c64::new(0.0, 0.0),
    ];
    let shape = vec![2usize, 4];
    for order in [RowMajor, ColMajor] {
        let mem = logical_to_memory(&logical, &shape, order);
        let expected = host_complex_first_occurrence(&mem);
        let expected_values = expected.0.clone();
        let (all_ctx, values_ctx) = match order {
            RowMajor => ("foreign output c64 row-major unique_all", "foreign output c64 row-major unique_values"),
            ColMajor => ("foreign output c64 col-major unique_all", "foreign output c64 col-major unique_values"),
        };
        check_foreign_output_nonblocking(
            mem.clone(),
            shape.clone(),
            order,
            c64::new(-999.0, -999.0),
            expected,
            true,
            all_ctx,
        );
        check_foreign_output_nonblocking(
            mem,
            shape.clone(),
            order,
            c64::new(-999.0, -999.0),
            (expected_values, vec![], vec![], vec![]),
            false,
            values_ctx,
        );
    }
    #[cfg(feature = "alloc_trace")]
    assert_eq!(crate::witness_live(), live_before, "foreign-output cases retained live buffers");
}

#[test]
fn unique_empty_does_not_wait_for_a_pending_producer() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};
    require_device!();
    #[cfg(feature = "alloc_trace")]
    let live_before = crate::witness_live();
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<std::result::Result<(), String>>();
    let flag = Arc::new(AtomicBool::new(false));
    let flag_thread = flag.clone();
    let handle = std::thread::spawn(move || {
        let d1 = DeviceCuda::new(0);
        let d2 = d1.new_stream_f().unwrap();
        let mut e: Tensor<i32, _, IxD> = rt::zeros(([2usize, 0], &d1));
        let mut ev: Tensor<i32, _, IxD> = rt::zeros(([2usize, 0], &d1));
        let ed: Tensor<i32, _, IxD> = rt::zeros(([2usize, 0], &d1));
        e.device_mut().set_stream(d2.stream().clone());
        ev.device_mut().set_stream(d2.stream().clone());
        let release = hold_unique_stream_until_release(&d1, &flag_thread);
        let mut v = rt::asarray((vec![-77_i32; 4], &d2));
        let mut i = rt::asarray((vec![usize::MAX - 1; 4], &d2));
        let mut inv = rt::asarray((vec![usize::MAX - 1; 4], &d2));
        let mut c = rt::asarray((vec![usize::MAX - 1; 4], &d2));
        let la = ed.layout().clone();
        let _ = started_tx.send(());
        // All of these must complete while d1 is still held: empty inputs skip readback/guards.
        let rw = e.unique_all();
        let vw = ev.unique_values();
        let u = d2
            .unique_all(
                ed.raw(),
                &la,
                raw_mut_uninit(&mut v),
                raw_mut_uninit(&mut i),
                raw_mut_uninit(&mut inv),
                raw_mut_uninit(&mut c),
            )
            .unwrap();
        let u2 = d2.unique_values(ed.raw(), &la, raw_mut_uninit(&mut v)).unwrap();
        let result: std::result::Result<(), String> = (|| {
            if rw.values.shape() != &[0]
                || rw.indices.shape() != &[0]
                || rw.counts.shape() != &[0]
                || rw.inverse_indices.shape() != &[2, 0]
            {
                return Err("wrapper empty shapes wrong".to_string());
            }
            if vw.shape() != &[0] {
                return Err("values-only empty shape wrong".to_string());
            }
            if !std::sync::Arc::ptr_eq(rw.values.device().stream(), d2.stream())
                || !std::sync::Arc::ptr_eq(rw.inverse_indices.device().stream(), d2.stream())
                || !std::sync::Arc::ptr_eq(vw.device().stream(), d2.stream())
            {
                return Err("wrapper empty outputs not on the execution stream".to_string());
            }
            if u != 0 || u2 != 0 {
                return Err(format!("direct empty returned {u}/{u2}"));
            }
            if (v.raw().len(), i.raw().len(), inv.raw().len(), c.raw().len()) != (0, 0, 0, 0) {
                return Err("direct empty outputs not truncated".to_string());
            }
            Ok(())
        })();
        let _ = done_tx.send(result);
        d1.synchronize();
        drop(release);
        d2.synchronize();
    });
    started_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("empty-no-wait thread did not start");
    let done = done_rx.recv_timeout(std::time::Duration::from_secs(2));
    flag.store(true, Ordering::SeqCst);
    handle.join().unwrap();
    #[cfg(feature = "alloc_trace")]
    assert_eq!(crate::witness_live(), live_before, "empty no-wait case retained live buffers");
    let done = done.expect("empty unique call waited on a pending producer on another stream");
    if let Err(msg) = done {
        panic!("{msg}");
    }
}

/* #endregion */
