//! The naive matmul driver and the driver chain, on hardware.
//!
//! `tests/entry_develop/test_kernels.rs` covers the plain shapes through the default chain (cuBLAS
//! first) and `tests/entry_develop/test_matmul_tiled.rs` the tiled kernel alone. This file covers
//! what is new in the chain:
//!
//! - the layouts the accelerated drivers decline (stepped operand, non-affine batch) now give the
//!   right answer through the default chain, and the same answer with naive forced;
//! - the type triples that only naive serves: integers, mixed operands, `f16 -> f32`;
//! - the enable set: a forced driver that cannot serve is an error naming it, never a wrong answer;
//! - runtime dtype validity, error precedence and resolution for invalid/mixed triples;
//! - the runtime-rank naive fallback beyond batch rank 16, including rank-17 singleton, non-affine,
//!   negative-stride, broadcast, noncontiguous-output and ColMajor addressing variants.
//!
//! Every operand is integer-valued, so products and sums are exact in every dtype used and the
//! comparison is `assert_eq!` (half excepted: `f16` storage rounds the inputs, so the `f16 -> f32`
//! case compares against the CPU product of the *rounded* inputs, still exact).

use crate::backend::dtype::CudaDType;
use crate::backend::prelude_dev::*;
use crate::backend::registry::is_available;
use half::{bf16, f16};
use num::Complex;
use rstsr::prelude::*;

/// Integer-valued data in `[-4, 4]`, exactly representable in every dtype used here.
fn exact_data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 9) as f64 - 4.0
        })
        .collect()
}

fn forced(drivers: MatMulDrivers) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = drivers;
    DeviceCuda::new(0).with_flags(flags)
}

macro_rules! require_device {
    () => {
        if !std::panic::catch_unwind(is_available).unwrap_or(false) {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
    };
}

/// Row-major host values of a tensor of any rank.
fn host_nd<'a, Tr, T, B, D>(t: &TensorAny<Tr, T, B, D>) -> Vec<T>
where
    T: Clone + Send + Sync + 'static,
    Tr: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let contig = t.to_contig(RowMajor);
    DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap()
}

/// `a @ b` on one CUDA device against the CPU device, exactly.
fn check<'a, T, Ra, Rb>(
    d: &DeviceCuda,
    what: &str,
    a: &'a TensorAny<Ra, T, DeviceCpuSerial, IxD>,
    b: &'a TensorAny<Rb, T, DeviceCpuSerial, IxD>,
) where
    T: CudaDType
        + Copy
        + Clone
        + Send
        + Sync
        + 'static
        + PartialEq
        + core::fmt::Debug
        + core::ops::Mul<Output = T>
        + num::Zero
        + num::One,
    DeviceCpuSerial: DeviceRawAPI<T, Raw = Vec<T>>,
    Ra: DataAPI<Data = <DeviceCpuSerial as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    Rb: DataAPI<Data = <DeviceCpuSerial as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    DeviceCpuSerial: DeviceChangeAPI<'a, DeviceCuda, Ra, T, IxD> + DeviceChangeAPI<'a, DeviceCuda, Rb, T, IxD>,
{
    let want = rt::matmul(a, b);
    let (ag, bg) = (a.to_device(d), b.to_device(d));
    let got = rt::matmul(&ag, &bg);
    assert_eq!(host_nd(&got), host_nd(&want), "{what}");
}

/// The error of `a @ b` (which must fail).
fn matmul_err<'a, T, Ra, Rb>(a: &TensorAny<Ra, T, DeviceCuda, IxD>, b: &TensorAny<Rb, T, DeviceCuda, IxD>) -> String
where
    T: CudaDType + Copy + Clone + Send + Sync + 'static + PartialEq + core::ops::Mul<Output = T> + num::Zero + num::One,
    Ra: DataAPI<Data = <DeviceCuda as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    Rb: DataAPI<Data = <DeviceCuda as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    T: Copy,
{
    match rt::matmul_f(a, b) {
        Ok(_) => panic!("the matmul should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// `[m, k] @ [k, n]`, including shapes that are not multiples of any tile.
#[test]
fn naive_gemm22_vs_cpu() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let dcpu = DeviceCpuSerial::default();
    for &(m, k, n) in
        &[(32usize, 32usize, 32usize), (1, 1, 1), (1, 37, 1), (17, 33, 5), (130, 70, 129), (5, 1, 7), (7, 9, 1)]
    {
        let a: Tensor<f64, DeviceCpuSerial, _> =
            rt::asarray((exact_data(m * k, m as u64 + 1), &dcpu)).into_shape([m, k]);
        let b: Tensor<f64, DeviceCpuSerial, _> =
            rt::asarray((exact_data(k * n, n as u64 + 2), &dcpu)).into_shape([k, n]);
        check(&d, &format!("({m} x {k}) @ ({k} x {n})"), &a, &b);
    }
}

/// The layouts cuBLAS and the tiled kernel decline: a stepped operand (no unit-stride axis), a
/// reversed operand into a stepped output, and a non-affine two-axis batch.
#[test]
fn declined_layouts_run_on_naive() {
    require_device!();
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (20usize, 16usize, 12usize);
    let mk = |n: usize, seed: u64, shape: &[usize]| -> Tensor<f64, DeviceCpuSerial, IxD> {
        rt::asarray((exact_data(n, seed), &dcpu)).into_shape(shape.to_vec())
    };
    let b = mk(k * n, 2, &[k, n]);
    let a = mk(m * k, 3, &[m, k]);
    let stepped0 = mk(4 * m * k, 4, &[2 * m, 2 * k]);
    let stepped = stepped0.i(s![slice!(None, None, 2), slice!(None, None, 2)]);
    assert_eq!(stepped.stride(), &[4 * k as isize, 2]);
    let flipped = a.flip(1);
    let nonaffine0 = mk(2 * m * 3 * k, 5, &[2, m, 3, k]);
    let nonaffine = nonaffine0.transpose([2, 0, 1, 3]);
    assert_eq!(nonaffine.shape(), &[3, 2, m, k]);
    let b_np = mk(3 * 2 * k * n, 6, &[3, 2, k, n]);

    // through the default chain (cuBLAS and tiled decline, naive runs) ...
    let d = DeviceCuda::new(0);
    check(&d, "chain: stepped a", &stepped, &b);
    check(&d, "chain: a flipped on k", &flipped, &b);
    check(&d, "chain: non-affine batch", &nonaffine, &b_np);
    // ... and with naive forced; the answers agree bit for bit.
    let dn = forced(MatMulDrivers::NAIVE);
    check(&dn, "naive: stepped a", &stepped, &b);
    check(&dn, "naive: a flipped on k", &flipped, &b);
    check(&dn, "naive: non-affine batch", &nonaffine, &b_np);
}

/// A forced driver that cannot serve the layout is an error naming it, never a wrong answer.
#[test]
fn forced_driver_that_cannot_serve_is_an_error() {
    require_device!();
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (20usize, 16usize, 12usize);
    let mk = |n: usize, seed: u64, shape: &[usize]| -> Tensor<f64, DeviceCpuSerial, IxD> {
        rt::asarray((exact_data(n, seed), &dcpu)).into_shape(shape.to_vec())
    };
    let b = mk(k * n, 2, &[k, n]);
    let stepped0 = mk(4 * m * k, 4, &[2 * m, 2 * k]);
    let stepped = stepped0.i(s![slice!(None, None, 2), slice!(None, None, 2)]);
    let dt = forced(MatMulDrivers::TILED);
    let (a, b) = (stepped.to_device(&dt), b.to_device(&dt));
    let msg = matmul_err(&a, &b);
    eprintln!("  [tiled alone, stepped operand] {}", msg.chars().take(400).collect::<String>());
    assert!(msg.contains("tiled: cannot serve") && msg.contains("no unit-stride axis"), "{msg}");
    assert!(msg.contains("f64 x f64 -> f64"), "the error names the type triple: {msg}");
    assert!(msg.contains("matmul_drivers MatMulDrivers(tiled)"), "{msg}");

    // an empty enable set names the set and the triple
    let de = forced(MatMulDrivers::none());
    let (a, b) = (stepped.to_device(&de), b.to_device(&de));
    let msg = matmul_err(&a, &b);
    assert!(msg.contains("MatMulDrivers(none)") && msg.contains("f64 x f64 -> f64"), "{msg}");
}

/// Integer and mixed triples, served by the naive driver only.
#[test]
fn integer_and_mixed_triples() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (12usize, 16usize, 8usize);
    let ai: Tensor<i32, DeviceCpuSerial, _> =
        rt::asarray((exact_data(m * k, 1).iter().map(|&x| x as i32).collect::<Vec<_>>(), &dcpu)).into_shape([m, k]);
    let bi: Tensor<i32, DeviceCpuSerial, _> =
        rt::asarray((exact_data(k * n, 2).iter().map(|&x| x as i32).collect::<Vec<_>>(), &dcpu)).into_shape([k, n]);
    check(&d, "i32 @ i32", &ai, &bi);
    // `u8` with a contraction short enough that no sum leaves the type: the CPU reference panics
    // on integer overflow where the device (like C and NumPy) wraps.
    let (m4, k4, n4) = (12usize, 4usize, 8usize);
    let bytes =
        |seed: u64, cnt: usize| -> Vec<u8> { exact_data(cnt, seed).into_iter().map(|x| (x as i8 + 4) as u8).collect() };
    let au: Tensor<u8, DeviceCpuSerial, _> = rt::asarray((bytes(3, m4 * k4), &dcpu)).into_shape([m4, k4]);
    let bu: Tensor<u8, DeviceCpuSerial, _> = rt::asarray((bytes(4, k4 * n4), &dcpu)).into_shape([k4, n4]);
    check(&d, "u8 @ u8", &au, &bu);

    // mixed operands: `f32 x f64 -> f64` through `matmul_from` (no `Mul` bound). The CPU serial
    // device has no mixed entry, so the reference is the f32 product of the f32 operands.
    let a32: Tensor<f32, DeviceCpuSerial, _> =
        rt::asarray((exact_data(m * k, 5).iter().map(|&x| x as f32).collect::<Vec<_>>(), &dcpu)).into_shape([m, k]);
    let b32: Tensor<f32, DeviceCpuSerial, _> =
        rt::asarray((exact_data(k * n, 6).iter().map(|&x| x as f32).collect::<Vec<_>>(), &dcpu)).into_shape([k, n]);
    // the same integer-valued data as f64 (no cast API needed)
    let b64: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(k * n, 6), &dcpu)).into_shape([k, n]);
    let mut got: Tensor<f64, _, _> = rt::full(([m * n], f64::NAN, &d)).into_shape([m, n]);
    got.matmul_from(&a32.to_device(&d), &b64.to_device(&d), 1.0, 0.0);
    let want = rt::matmul(&a32, &b32);
    let got32: Vec<f32> = host_nd(&got).into_iter().map(|x| x as f32).collect();
    assert_eq!(got32, host_nd(&want), "f32 @ f64 -> f64");
    assert!(!host_nd(&got).contains(&f64::NAN));
}

/// Complex `c32` and `c64`, served by the naive driver only: batched, transposed operand, and a
/// stepped operand. Integer- or half-integer-valued in exact binary fractions, so exact.
#[test]
fn complex_triples() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let dcpu = DeviceCpuSerial::default();
    let (p, m, k, n) = (3usize, 12usize, 16usize, 8usize);
    let data = |seed: usize, cnt: usize| -> Vec<Complex<f64>> {
        (0..cnt)
            .map(|i| Complex::new((((i * 7 + seed) % 9) as f64 - 4.0) / 2.0, ((i + seed) % 5) as f64 - 2.0))
            .collect()
    };
    let mk = |seed: usize, shape: &[usize]| -> Tensor<Complex<f64>, DeviceCpuSerial, IxD> {
        let cnt = shape.iter().product();
        rt::asarray((data(seed, cnt), &dcpu)).into_shape(shape.to_vec())
    };
    let a = mk(1, &[p, m, k]);
    let b = mk(2, &[p, k, n]);
    let a2 = mk(1, &[m, k]);
    let base = mk(5, &[n, k]);
    let bt = base.t();
    let stepped0 = mk(6, &[2 * m, 2 * k]);
    let stepped = stepped0.i(s![slice!(None, None, 2), slice!(None, None, 2)]);
    check(&d, "c64 batched", &a, &b);
    check(&d, "c64 @ c64.t()", &a2, &bt);
    check(&d, "c64 stepped operand", &stepped, &bt);

    let a32: Tensor<Complex<f32>, DeviceCpuSerial, _> =
        rt::asarray((data(3, m * k).iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect::<Vec<_>>(), &dcpu))
            .into_shape([m, k]);
    let b32: Tensor<Complex<f32>, DeviceCpuSerial, _> =
        rt::asarray((data(4, k * n).iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect::<Vec<_>>(), &dcpu))
            .into_shape([k, n]);
    check(&d, "c32", &a32, &b32);
}

/// `f16 x f16 -> f32` through `matmul_from` (no `Mul` bound): the inputs are rounded to `f16`
/// storage on both devices, so the CPU product of the rounded inputs is the exact expectation.
#[test]
fn f16_inputs_into_f32_output() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (12usize, 64usize, 8usize);
    let round = |seed: u64, cnt: usize| -> Vec<f16> { exact_data(cnt, seed).into_iter().map(f16::from_f64).collect() };
    let a_cpu: Tensor<f16, DeviceCpuSerial, _> = rt::asarray((round(1, m * k), &dcpu)).into_shape([m, k]);
    let b_cpu: Tensor<f16, DeviceCpuSerial, _> = rt::asarray((round(2, k * n), &dcpu)).into_shape([k, n]);
    let (a, b) = (a_cpu.to_device(&d), b_cpu.to_device(&d));

    let mut c: Tensor<f32, _, _> = rt::full(([m * n], f32::NAN, &d)).into_shape([m, n]);
    c.matmul_from(&a, &b, 1.0, 0.0);
    // the CPU reference multiplies the rounded inputs as f32 (each `f16` is an exact `f32`)
    let up = |seed: u64, cnt: usize| -> Vec<f32> { round(seed, cnt).into_iter().map(f16::to_f32).collect() };
    let ar: Tensor<f32, DeviceCpuSerial, _> = rt::asarray((up(1, m * k), &dcpu)).into_shape([m, k]);
    let br: Tensor<f32, DeviceCpuSerial, _> = rt::asarray((up(2, k * n), &dcpu)).into_shape([k, n]);
    let want = rt::matmul(&ar, &br);
    assert_eq!(host_nd(&c), host_nd(&want), "f16 @ f16 -> f32");
    // NaN survivors would show a slot that was not written
    assert!(!host_nd(&c).contains(&f32::NAN));
}

/// `matmul_from` reads `c` when `beta != 0` and never reads it when `beta == 0`: a stepped or
/// reversed output view on the naive driver.
///
/// The CPU device refuses a strided `c`, so the reference is assembled by hand from the CPU
/// product and the base buffer.
#[test]
fn naive_matmul_from_strided_output() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (20usize, 16usize, 12usize);
    let a: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * k, 7), &dcpu)).into_shape([m, k]);
    let b: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(k * n, 8), &dcpu)).into_shape([k, n]);
    // The device buffer is the CPU base buffer `c0` (so `beta != 0` has something to read); the
    // reference is `c0` with `alpha * a @ b + beta * c0` written into the selected slots.
    let c0: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(m * 2 * n, 9), &dcpu)).into_shape([m, 2 * n]);
    let prod = rt::matmul(&a, &b);
    let (pv, cv) = (host_nd(&prod), host_nd(&c0));
    // index of element `i` of an axis of extent `d` sliced by `slice!(None, None, step)`
    let at = |i: usize, d: usize, step: isize| -> usize {
        if step > 0 {
            (step as usize) * i
        } else {
            d - 1 - ((step.unsigned_abs()) * i)
        }
    };
    macro_rules! case {
        ($what:expr, $rstep:expr, $cstep:expr, $alpha:expr, $beta:expr) => {{
            let mut want = cv.clone();
            for i in 0..m {
                for j in 0..n {
                    let (ri, cj) = (at(i, m, $rstep), at(j, 2 * n, $cstep));
                    want[ri * 2 * n + cj] = $alpha * pv[i * n + j] + $beta * cv[ri * 2 * n + cj];
                }
            }
            let mut got = c0.to_device(&d);
            let (ra, rb) = (a.to_device(&d), b.to_device(&d));
            let mut view = got.slice_mut(s![slice!(None, None, $rstep), slice!(None, None, $cstep)]);
            assert_eq!(view.shape(), &[m, n].into_iter().collect::<Vec<_>>(), "{}: fixture shape", $what);
            view.matmul_from(&ra, &rb, $alpha, $beta);
            let hv = host_nd(&got);
            // every slot: written ones against the reference, untouched ones against the base
            assert_eq!(hv.len(), cv.len());
            for i in 0..m {
                for j in 0..n {
                    let (ri, cj) = (at(i, m, $rstep), at(j, 2 * n, $cstep));
                    assert_eq!(hv[ri * 2 * n + cj], want[ri * 2 * n + cj], "{}: c[{}, {}]", $what, ri, cj);
                }
            }
        }};
    }
    case!("stepped c, beta != 0", 1isize, 2isize, 2.0f64, 3.0f64);
    case!("flipped c, beta != 0", -1isize, 2isize, 1.0f64, -1.5f64);
    case!("flipped c, beta = 0", -1isize, -2isize, 0.5f64, 0.0f64);
}

/// Both default orders agree with the CPU device on the same batched problem.
///
/// Under col-major the two matrix axes come first, so the batch axis moves to the end of the
/// shape there; the tensors are the same logical objects and the results are compared in
/// row-major.
#[test]
fn naive_both_orders() {
    require_device!();
    let dcpu = DeviceCpuSerial::default();
    let (p, m, k, n) = (3usize, 12usize, 16usize, 8usize);
    let a: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(p * m * k, 10), &dcpu)).into_shape([p, m, k]);
    let b: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((exact_data(p * k * n, 11), &dcpu)).into_shape([p, k, n]);
    // reference: row-major everywhere
    let want = rt::matmul(&a, &b);
    {
        let d = forced(MatMulDrivers::NAIVE);
        let got = rt::matmul(a.to_device(&d), b.to_device(&d));
        assert_eq!(host_nd(&got), host_nd(&want), "row-major");
    }
    let mut d = forced(MatMulDrivers::NAIVE);
    d.set_default_order(ColMajor);
    let (at, bt) = (a.transpose([1, 2, 0]), b.transpose([1, 2, 0]));
    let ac = at.to_contig(ColMajor);
    let bc = bt.to_contig(ColMajor);
    assert_eq!(ac.stride(), &[1, m as isize, (m * k) as isize], "fixture: col-major contiguous");
    let got = rt::matmul(ac.to_device(&d), bc.to_device(&d));
    assert_eq!(got.shape(), &[m, n, p]);
    assert_eq!(host_nd(&got), host_nd(&want.transpose([1, 2, 0])), "col-major");
}

/// `bf16` on the naive kernel: `bf16 -> bf16` and `bf16 -> f32`. The kernel's half helpers are
/// per dtype (`__bfloat162float`, not `__half2float`): with the `f16` names the kernel did not
/// compile, which only a `bf16` triple forced onto naive shows.
#[test]
fn bf16_triples_on_naive() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (8usize, 16usize, 6usize);
    let round = |seed: u64, cnt: usize| -> Vec<half::bf16> {
        exact_data(cnt, seed).into_iter().map(half::bf16::from_f64).collect()
    };
    let a: Tensor<half::bf16, DeviceCpuSerial, _> = rt::asarray((round(1, m * k), &dcpu)).into_shape([m, k]);
    let b: Tensor<half::bf16, DeviceCpuSerial, _> = rt::asarray((round(2, k * n), &dcpu)).into_shape([k, n]);
    let (ag, bg) = (a.to_device(&d), b.to_device(&d));

    let mut c: Tensor<f32, _, _> = rt::full(([m * n], f32::NAN, &d)).into_shape([m, n]);
    c.matmul_from(&ag, &bg, 1.0, 0.0);
    let up = |t: &Tensor<half::bf16, DeviceCpuSerial, IxD>| -> Tensor<f32, DeviceCpuSerial, IxD> {
        rt::asarray((host_nd(t).into_iter().map(f32::from).collect::<Vec<_>>(), &dcpu)).into_shape(t.shape().to_vec())
    };
    let want = rt::matmul(up(&a), up(&b));
    assert_eq!(host_nd(&c), host_nd(&want), "bf16 @ bf16 -> f32");
    assert!(!host_nd(&c).contains(&f32::NAN));

    let got: Tensor<half::bf16, DeviceCuda, IxD> = rt::matmul(&ag, &bg);
    let got: Vec<f32> = host_nd(&got).into_iter().map(f32::from).collect();
    let want: Vec<f32> = host_nd(&want);
    // bf16 output: within one bf16 rounding of the f32 product
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 4e-3 * (1.0 + w.abs()), "bf16 @ bf16 -> bf16");
    }
}

// ---------------------------------------------------------------------------
// Runtime dtype guards, shared validation and valid mixed/complex triples
// ---------------------------------------------------------------------------

fn with_flags(edit: impl FnOnce(&mut CudaRuntimeFlags)) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = MatMulDrivers::NAIVE;
    edit(&mut flags);
    DeviceCuda::new(0).with_flags(flags)
}

/// The `InvalidValue` payload of an error, panicking for any other variant.
fn invalid_value(err: rt::Error) -> String {
    match err.inner {
        rstsr_core::prelude_dev::RSTSRError::InvalidValue(msg) => msg,
        other => panic!("expected InvalidValue, got {other:?}"),
    }
}

/// Direct `DeviceMatMulAPI::matmul` on row-major contiguous tensors, returning the result and the
/// output buffer read back after the call (so error paths can check the canary).
fn raw_matmul<TA, TB, TC>(
    d: &DeviceCuda,
    a: (Vec<TA>, Vec<usize>),
    b: (Vec<TB>, Vec<usize>),
    c: (Vec<TC>, Vec<usize>),
    alpha: TC,
    beta: TC,
) -> (Result<()>, Vec<TC>)
where
    TA: CudaDType,
    TB: CudaDType,
    TC: CudaDType,
    DeviceCuda: DeviceMatMulAPI<TA, TB, TC, IxD, IxD, IxD>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<std::mem::MaybeUninit<TA>, Raw = CudaBuffer<std::mem::MaybeUninit<TA>>>
        + DeviceRawAPI<std::mem::MaybeUninit<TB>, Raw = CudaBuffer<std::mem::MaybeUninit<TB>>>
        + DeviceRawAPI<std::mem::MaybeUninit<TC>, Raw = CudaBuffer<std::mem::MaybeUninit<TC>>>
        + DeviceAPI<TA>
        + DeviceAPI<TB>
        + DeviceAPI<TC>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + OpAssignArbitaryAPI<TA, IxD, IxD, TA>
        + OpAssignArbitaryAPI<TB, IxD, IxD, TB>
        + OpAssignArbitaryAPI<TC, IxD, IxD, TC>
        + DeviceToCpuAPI<TC>,
{
    let (av, ash) = a;
    let (bv, bsh) = b;
    let (cv, csh) = c;
    let a = rt::asarray((av, d)).into_shape(ash);
    let b = rt::asarray((bv, d)).into_shape(bsh);
    let c = rt::asarray((cv, d)).into_shape(csh);
    let (a_raw, la) = a.into_raw_parts();
    let (b_raw, lb) = b.into_raw_parts();
    let (mut c_raw, lc) = c.into_raw_parts();
    let res = DeviceMatMulAPI::<TA, TB, TC, IxD, IxD, IxD>::matmul(
        d,
        c_raw.raw_mut(),
        &lc,
        a_raw.raw(),
        &la,
        b_raw.raw(),
        &lb,
        alpha,
        beta,
    );
    let after = DeviceToCpuAPI::<TC>::to_cpu_vec(Tensor::new(c_raw, lc).storage()).rstsr_unwrap();
    (res, after)
}

/// Direct `DeviceMatMulAPI::matmul_uninit` on row-major matrices. The output is a zero-filled
/// placeholder buffer reinterpreted as `MaybeUninit`, matching the `test_indexing` pattern.
fn raw_matmul_uninit<TA, TB, TC>(
    d: &DeviceCuda,
    a: (Vec<TA>, Vec<usize>),
    b: (Vec<TB>, Vec<usize>),
    c_shape: Vec<usize>,
    alpha: TC,
) -> Result<Vec<TC>>
where
    TA: CudaDType,
    TB: CudaDType,
    TC: CudaDType + num::Zero,
    DeviceCuda: DeviceMatMulAPI<TA, TB, TC, IxD, IxD, IxD>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<std::mem::MaybeUninit<TA>, Raw = CudaBuffer<std::mem::MaybeUninit<TA>>>
        + DeviceRawAPI<std::mem::MaybeUninit<TB>, Raw = CudaBuffer<std::mem::MaybeUninit<TB>>>
        + DeviceRawAPI<std::mem::MaybeUninit<TC>, Raw = CudaBuffer<std::mem::MaybeUninit<TC>>>
        + DeviceAPI<TA>
        + DeviceAPI<TB>
        + DeviceAPI<TC>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + OpAssignArbitaryAPI<TA, IxD, IxD, TA>
        + OpAssignArbitaryAPI<TB, IxD, IxD, TB>
        + OpAssignArbitaryAPI<TC, IxD, IxD, TC>
        + DeviceToCpuAPI<TC>,
{
    let (av, ash) = a;
    let (bv, bsh) = b;
    let a = rt::asarray((av, d)).into_shape(ash);
    let b = rt::asarray((bv, d)).into_shape(bsh);
    let (a_raw, la) = a.into_raw_parts();
    let (b_raw, lb) = b.into_raw_parts();
    let n: usize = c_shape.iter().product();
    let c = rt::asarray((vec![<TC as num::Zero>::zero(); n], d)).into_shape(c_shape);
    let (mut c_raw, lc) = c.into_raw_parts();
    let uninit = c_raw.raw_mut() as *mut CudaBuffer<TC> as *mut CudaBuffer<MaybeUninit<TC>>;
    // SAFETY: the kernel writes every output element; the placeholder zeros are valid
    // `MaybeUninit` storage and are never read before being overwritten.
    let res = unsafe {
        DeviceMatMulAPI::<TA, TB, TC, IxD, IxD, IxD>::matmul_uninit(
            d,
            &mut *uninit,
            &lc,
            a_raw.raw(),
            &la,
            b_raw.raw(),
            &lb,
            alpha,
        )
    };
    let got = DeviceToCpuAPI::<TC>::to_cpu_vec(Tensor::new(c_raw, lc).storage()).rstsr_unwrap();
    res.map(|()| got)
}

/// `matmul_from_f` on row-major matrices with a zero-initialized `beta == 0` output.
fn matmul_from_vec<TA, TB, TC>(
    d: &DeviceCuda,
    a: Vec<TA>,
    b: Vec<TB>,
    (m, k, n): (usize, usize, usize),
    alpha: TC,
) -> Vec<TC>
where
    TA: CudaDType,
    TB: CudaDType,
    TC: CudaDType + num::Zero,
    DeviceCuda: DeviceMatMulAPI<TA, TB, TC, IxD, IxD, IxD>
        + DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<std::mem::MaybeUninit<TA>, Raw = CudaBuffer<std::mem::MaybeUninit<TA>>>
        + DeviceRawAPI<std::mem::MaybeUninit<TB>, Raw = CudaBuffer<std::mem::MaybeUninit<TB>>>
        + DeviceRawAPI<std::mem::MaybeUninit<TC>, Raw = CudaBuffer<std::mem::MaybeUninit<TC>>>
        + DeviceAPI<TA>
        + DeviceAPI<TB>
        + DeviceAPI<TC>
        + DeviceCreationAnyAPI<TA>
        + DeviceCreationAnyAPI<TB>
        + DeviceCreationAnyAPI<TC>
        + OpAssignArbitaryAPI<TA, IxD, IxD, TA>
        + OpAssignArbitaryAPI<TB, IxD, IxD, TB>
        + OpAssignArbitaryAPI<TC, IxD, IxD, TC>
        + DeviceToCpuAPI<TC>,
{
    let a = rt::asarray((a, d)).into_shape([m, k]);
    let b = rt::asarray((b, d)).into_shape([k, n]);
    let mut c: Tensor<TC, DeviceCuda, IxD> =
        rt::asarray((vec![<TC as num::Zero>::zero(); m * n], d)).into_shape([m, n]);
    rt::matmul_from_f(&mut c, &a, &b, alpha, <TC as num::Zero>::zero()).rstsr_unwrap();
    DeviceToCpuAPI::<TC>::to_cpu_vec(c.storage()).rstsr_unwrap()
}

/// Invalid matmul triples are `InvalidValue` before any launch; direct and uninit entries agree,
/// output canaries stay untouched, and resolution mirrors execution.
#[test]
fn matmul_dtype_guard_invalid_triples_and_resolution() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let (m, k, n) = (2usize, 3usize, 4usize);

    // complex operand with a real output: a-side and b-side, plus half output (tacc = float)
    let (res, after) = raw_matmul::<Complex<f32>, f32, f32>(
        &d,
        (vec![Complex::new(1.0f32, 2.0); m * k], vec![m, k]),
        (vec![1.5f32; k * n], vec![k, n]),
        (vec![123.0f32; m * n], vec![m, n]),
        1.0f32,
        0.0f32,
    );
    let msg = invalid_value(res.unwrap_err());
    assert!(
        msg.ends_with(
            "matmul: no kernel for triple rstsr_c32 x float -> float (a: rstsr_c32 -> float: complex-to-real cast has no kernel)"
        ),
        "{msg}"
    );
    assert_eq!(after, vec![123.0f32; m * n], "matmul error left output untouched");
    let uninit_msg = invalid_value(
        raw_matmul_uninit::<Complex<f32>, f32, f32>(
            &d,
            (vec![Complex::new(1.0f32, 2.0); m * k], vec![m, k]),
            (vec![1.5f32; k * n], vec![k, n]),
            vec![m, n],
            1.0f32,
        )
        .unwrap_err(),
    );
    assert_eq!(uninit_msg, msg, "matmul_uninit reports the same triple error");

    let (res, after) = raw_matmul::<f32, Complex<f64>, f64>(
        &d,
        (vec![2.0f32; m * k], vec![m, k]),
        (vec![Complex::new(3.0f64, -1.0); k * n], vec![k, n]),
        (vec![77.0f64; m * n], vec![m, n]),
        1.0f64,
        0.0f64,
    );
    let msg = invalid_value(res.unwrap_err());
    assert!(
        msg.ends_with(
            "matmul: no kernel for triple float x rstsr_c64 -> double (b: rstsr_c64 -> double: complex-to-real cast has no kernel)"
        ),
        "{msg}"
    );
    assert_eq!(after, vec![77.0f64; m * n], "matmul error left output untouched");

    // half output accumulates in float: the detail and tacc show `float`
    let canary = vec![f16::from_f32(12.0); m * n];
    let (res, after) = raw_matmul::<Complex<f32>, Complex<f32>, f16>(
        &d,
        (vec![Complex::new(1.0f32, 2.0); m * k], vec![m, k]),
        (vec![Complex::new(1.0f32, 0.0); k * n], vec![k, n]),
        (canary.clone(), vec![m, n]),
        f16::from_f32(1.0),
        f16::from_f32(0.0),
    );
    let msg = invalid_value(res.unwrap_err());
    assert!(
        msg.ends_with(
            "matmul: no kernel for triple rstsr_c32 x rstsr_c32 -> __half (a: rstsr_c32 -> float: complex-to-real cast has no kernel)"
        ),
        "{msg}"
    );
    assert_eq!(after, canary, "half-output matmul error left output untouched");

    // empty (m == 0, and a zero batch axis) and k == 0 still refuse the invalid triple
    let (res, after) = raw_matmul::<Complex<f32>, f32, f32>(
        &d,
        (Vec::new(), vec![0, k]),
        (vec![1.0f32; k * n], vec![k, n]),
        (Vec::new(), vec![0, n]),
        1.0f32,
        0.0f32,
    );
    assert!(invalid_value(res.unwrap_err()).contains("no kernel for triple rstsr_c32 x float -> float"));
    assert!(after.is_empty());
    let (res, after) = raw_matmul::<Complex<f32>, f32, f32>(
        &d,
        (Vec::new(), vec![0, m, k]),
        (Vec::new(), vec![0, k, n]),
        (Vec::new(), vec![0, m, n]),
        1.0f32,
        0.0f32,
    );
    assert!(invalid_value(res.unwrap_err()).contains("no kernel for triple rstsr_c32 x float -> float"));
    assert!(after.is_empty());
    let (res, after) = raw_matmul::<Complex<f32>, f32, f32>(
        &d,
        (Vec::new(), vec![m, 0]),
        (Vec::new(), vec![0, n]),
        (vec![55.0f32; m * n], vec![m, n]),
        1.0f32,
        0.0f32,
    );
    assert!(invalid_value(res.unwrap_err()).contains("no kernel for triple rstsr_c32 x float -> float"));
    assert_eq!(after, vec![55.0f32; m * n], "k == 0 invalid triple left output untouched");

    // resolution mirrors execution: shape, actual-tensor and shapes-only entries
    let msg = invalid_value(d.resolve_matmul_shapes_f::<Complex<f32>, f32, f32>(m, n, k, 1).unwrap_err());
    assert!(
        msg.ends_with(
            "matmul: no kernel for triple rstsr_c32 x float -> float (a: rstsr_c32 -> float: complex-to-real cast has no kernel)"
        ),
        "{msg}"
    );
    let msg = invalid_value(d.resolve_matmul_shapes_f::<Complex<f32>, f32, f32>(0, n, k, 1).unwrap_err());
    assert!(msg.contains("complex-to-real cast has no kernel"), "{msg}");
    let a32: Tensor<Complex<f32>, DeviceCuda, IxD> =
        rt::asarray((vec![Complex::new(1.0f32, 0.0); m * k], &d)).into_shape([m, k]);
    let b32: Tensor<f32, DeviceCuda, IxD> = rt::asarray((vec![1.0f32; k * n], &d)).into_shape([k, n]);
    let msg = invalid_value(d.resolve_matmul_as_f::<f32, Complex<f32>, f32, IxD, IxD>(&a32, &b32).unwrap_err());
    assert!(
        msg.ends_with(
            "matmul: no kernel for triple rstsr_c32 x float -> float (a: rstsr_c32 -> float: complex-to-real cast has no kernel)"
        ),
        "{msg}"
    );
    // bool triples are compile-time absent for execution but resolution rejects them at runtime
    for (ta_c, tb_c, tc_c, res) in [
        ("bool", "float", "float", d.resolve_matmul_shapes_f::<bool, f32, f32>(m, n, k, 1)),
        ("float", "bool", "float", d.resolve_matmul_shapes_f::<f32, bool, f32>(m, n, k, 1)),
        ("float", "float", "bool", d.resolve_matmul_shapes_f::<f32, f32, bool>(m, n, k, 1)),
    ] {
        let msg = invalid_value(res.unwrap_err());
        assert!(
            msg.ends_with(&format!(
                "matmul: no kernel for triple {ta_c} x {tb_c} -> {tc_c} (bool is not supported by the naive matmul kernel)"
            )),
            "{msg}"
        );
    }
}

/// Error precedence: geometry -> dtype guard -> empty short-circuit -> rule validation -> drivers.
#[test]
fn matmul_dtype_guard_error_precedence() {
    require_device!();
    let d = DeviceCuda::new(0);
    let malformed = ComputeMode::new(ComputePolicy::Effective).with_precision(FixedMantissaBits(40));
    let bad_rule = with_flags(|f| {
        f.matmul_drivers = MatMulDrivers::all();
        f.compute_fallback = ComputeRule::for_types([OutputType::F64], malformed);
    });
    let disabled = with_flags(|f| f.matmul_drivers = MatMulDrivers::none());
    let exact = |cnt: usize, seed: u64| exact_data(cnt, seed);

    // invalid shape (contraction mismatch) beats invalid dtype
    let a: Tensor<Complex<f32>, DeviceCuda, IxD> =
        rt::asarray((vec![Complex::new(1.0f32, 0.0); 6], &d)).into_shape([2, 3]);
    let b: Tensor<f32, DeviceCuda, IxD> = rt::asarray((vec![1.0f32; 8], &d)).into_shape([2, 4]);
    let mut c: Tensor<f32, DeviceCuda, IxD> = rt::asarray((vec![5.0f32; 8], &d)).into_shape([2, 4]);
    let err = rt::matmul_from_f(&mut c, &a, &b, 1.0f32, 0.0f32).unwrap_err();
    assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::InvalidLayout(_)), "{err:?}");

    // valid empty + malformed rule -> Ok (rules are skipped after the empty short-circuit)
    let a0: Tensor<f64, DeviceCuda, IxD> = rt::asarray((Vec::new(), &bad_rule)).into_shape([0, 3]);
    let b0: Tensor<f64, DeviceCuda, IxD> = rt::asarray((exact(12, 1), &bad_rule)).into_shape([3, 4]);
    let mut c0: Tensor<f64, DeviceCuda, IxD> = rt::asarray((Vec::new(), &bad_rule)).into_shape([0, 4]);
    assert!(rt::matmul_from_f(&mut c0, &a0, &b0, 1.0f64, 0.0f64).is_ok(), "valid empty skips rule validation");

    // nonempty valid + malformed rule -> rule error; output untouched
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((exact(6, 2), &bad_rule)).into_shape([2, 3]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((exact(12, 3), &bad_rule)).into_shape([3, 4]);
    let sentinel = vec![999.0f64; 8];
    let mut c: Tensor<f64, DeviceCuda, IxD> = rt::asarray((sentinel.clone(), &bad_rule)).into_shape([2, 4]);
    let msg = invalid_value(rt::matmul_from_f(&mut c, &a, &b, 1.0, 0.0).unwrap_err());
    assert!(msg.contains("compute_mode") && msg.contains("precision"), "{msg}");
    assert_eq!(host_nd(&c), sentinel, "rule error left output untouched");

    // nonempty invalid dtype + malformed rule -> dtype error (guard runs before rule validation)
    let a32: Tensor<Complex<f32>, DeviceCuda, IxD> =
        rt::asarray((vec![Complex::new(1.0f32, 0.0); 6], &bad_rule)).into_shape([2, 3]);
    let b32: Tensor<f32, DeviceCuda, IxD> = rt::asarray((vec![1.0f32; 12], &bad_rule)).into_shape([3, 4]);
    let mut c32: Tensor<f32, DeviceCuda, IxD> = rt::asarray((vec![7.0f32; 8], &bad_rule)).into_shape([2, 4]);
    let msg = invalid_value(rt::matmul_from_f(&mut c32, &a32, &b32, 1.0f32, 0.0f32).unwrap_err());
    assert!(
        msg.ends_with(
            "matmul: no kernel for triple rstsr_c32 x float -> float (a: rstsr_c32 -> float: complex-to-real cast has no kernel)"
        ),
        "{msg}"
    );
    assert_eq!(host_nd(&c32), vec![7.0f32; 8], "dtype error left output untouched");

    // disabled driver: valid nonempty -> UnImplemented; invalid dtype -> still InvalidValue
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((exact(6, 4), &disabled)).into_shape([2, 3]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((exact(12, 5), &disabled)).into_shape([3, 4]);
    let mut c: Tensor<f64, DeviceCuda, IxD> = rt::asarray((sentinel.clone(), &disabled)).into_shape([2, 4]);
    let err = rt::matmul_from_f(&mut c, &a, &b, 1.0, 0.0).unwrap_err();
    assert!(matches!(err.inner, rstsr_core::prelude_dev::RSTSRError::UnImplemented(_)), "{err:?}");
    assert_eq!(host_nd(&c), sentinel, "driver error left output untouched");
    let a32: Tensor<Complex<f32>, DeviceCuda, IxD> =
        rt::asarray((vec![Complex::new(1.0f32, 0.0); 6], &disabled)).into_shape([2, 3]);
    let b32: Tensor<f32, DeviceCuda, IxD> = rt::asarray((vec![1.0f32; 12], &disabled)).into_shape([3, 4]);
    let mut c32: Tensor<f32, DeviceCuda, IxD> = rt::asarray((vec![7.0f32; 8], &disabled)).into_shape([2, 4]);
    let msg = invalid_value(rt::matmul_from_f(&mut c32, &a32, &b32, 1.0f32, 0.0f32).unwrap_err());
    assert!(msg.contains("rstsr_c32 x float -> float"), "{msg}");
}

/// Valid mixed real/complex/half triples and mixed complex widths (both directions and narrowing).
#[test]
fn matmul_valid_mixed_and_complex_triples() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (3usize, 4usize, 2usize);
    let ar = exact_data(m * k, 41);
    let ai = exact_data(m * k, 42);
    let br = exact_data(k * n, 43);
    let bi = exact_data(k * n, 44);
    let f32_of = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    let c32_of =
        |re: &[f64], im: &[f64]| re.iter().zip(im).map(|(&r, &i)| Complex::new(r as f32, i as f32)).collect::<Vec<_>>();
    let c64_of = |re: &[f64], im: &[f64]| re.iter().zip(im).map(|(&r, &i)| Complex::new(r, i)).collect::<Vec<_>>();
    let cpu_c64 = |a: Vec<Complex<f64>>, b: Vec<Complex<f64>>| -> Vec<Complex<f64>> {
        let a: Tensor<Complex<f64>, DeviceCpuSerial, IxD> = rt::asarray((a, &dcpu)).into_shape([m, k]);
        let b: Tensor<Complex<f64>, DeviceCpuSerial, IxD> = rt::asarray((b, &dcpu)).into_shape([k, n]);
        host_nd(&rt::matmul(&a, &b))
    };
    let cpu_c32 = |a: Vec<Complex<f32>>, b: Vec<Complex<f32>>| -> Vec<Complex<f32>> {
        let a: Tensor<Complex<f32>, DeviceCpuSerial, IxD> = rt::asarray((a, &dcpu)).into_shape([m, k]);
        let b: Tensor<Complex<f32>, DeviceCpuSerial, IxD> = rt::asarray((b, &dcpu)).into_shape([k, n]);
        host_nd(&rt::matmul(&a, &b))
    };
    let cpu_f32 = |a: Vec<f32>, b: Vec<f32>| -> Vec<f32> {
        let a: Tensor<f32, DeviceCpuSerial, IxD> = rt::asarray((a, &dcpu)).into_shape([m, k]);
        let b: Tensor<f32, DeviceCpuSerial, IxD> = rt::asarray((b, &dcpu)).into_shape([k, n]);
        host_nd(&rt::matmul(&a, &b))
    };
    let a32 = c32_of(&ar, &ai);
    let b32 = c32_of(&br, &bi);
    let a64 = c64_of(&ar, &ai);
    let b64 = c64_of(&br, &bi);
    let a32r = f32_of(&ar);
    let b32r = f32_of(&br);
    let a16: Vec<f16> = ar.iter().map(|&x| f16::from_f64(x)).collect();
    let b16: Vec<f16> = br.iter().map(|&x| f16::from_f64(x)).collect();
    let wide = |v: &[Complex<f32>]| v.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect::<Vec<_>>();
    let narrow = |v: &[Complex<f64>]| v.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect::<Vec<_>>();

    // c32 @ c64 -> c64 (widening)
    let got = matmul_from_vec::<Complex<f32>, Complex<f64>, Complex<f64>>(
        &d,
        a32.clone(),
        b64.clone(),
        (m, k, n),
        Complex::new(1.0, 0.0),
    );
    assert_eq!(got, cpu_c64(wide(&a32), b64.clone()), "c32 @ c64 -> c64");

    // c64 @ c64 -> c32 (narrowing via component casts)
    let got = matmul_from_vec::<Complex<f64>, Complex<f64>, Complex<f32>>(
        &d,
        a64.clone(),
        b64.clone(),
        (m, k, n),
        Complex::new(1.0f32, 0.0),
    );
    assert_eq!(got, cpu_c32(narrow(&a64), narrow(&b64)), "c64 @ c64 -> c32");

    // c32 @ c32 -> c64 (output widening)
    let got = matmul_from_vec::<Complex<f32>, Complex<f32>, Complex<f64>>(
        &d,
        a32.clone(),
        b32.clone(),
        (m, k, n),
        Complex::new(1.0, 0.0),
    );
    assert_eq!(got, cpu_c64(wide(&a32), wide(&b32)), "c32 @ c32 -> c64");

    // complex x real and real x complex
    let got = matmul_from_vec::<Complex<f32>, f64, Complex<f64>>(
        &d,
        a32.clone(),
        br.clone(),
        (m, k, n),
        Complex::new(1.0, 0.0),
    );
    assert_eq!(got, cpu_c64(wide(&a32), c64_of(&br, &vec![0.0; k * n])), "c32 @ f64 -> c64");
    let got = matmul_from_vec::<f32, Complex<f64>, Complex<f64>>(
        &d,
        a32r.clone(),
        b64.clone(),
        (m, k, n),
        Complex::new(1.0, 0.0),
    );
    let a32r_c64: Vec<Complex<f64>> = a32r.iter().map(|&x| Complex::new(x as f64, 0.0)).collect();
    assert_eq!(got, cpu_c64(a32r_c64, b64.clone()), "f32 @ c64 -> c64");

    // int x complex, half x complex, complex x half
    let ai32: Vec<i32> = ar.iter().map(|&x| x as i32).collect();
    let got = matmul_from_vec::<i32, Complex<f64>, Complex<f64>>(
        &d,
        ai32.clone(),
        b64.clone(),
        (m, k, n),
        Complex::new(1.0, 0.0),
    );
    let ai32_c64: Vec<Complex<f64>> = ai32.iter().map(|&x| Complex::new(x as f64, 0.0)).collect();
    assert_eq!(got, cpu_c64(ai32_c64, b64.clone()), "i32 @ c64 -> c64");
    let a16_c64: Vec<Complex<f64>> = a16.iter().map(|x| Complex::new(x.to_f64(), 0.0)).collect();
    let got = matmul_from_vec::<f16, Complex<f64>, Complex<f64>>(
        &d,
        a16.clone(),
        b64.clone(),
        (m, k, n),
        Complex::new(1.0, 0.0),
    );
    assert_eq!(got, cpu_c64(a16_c64, b64.clone()), "f16 @ c64 -> c64");
    let b16_c32: Vec<Complex<f32>> = b16.iter().map(|x| Complex::new(x.to_f32(), 0.0)).collect();
    let got = matmul_from_vec::<Complex<f32>, f16, Complex<f32>>(
        &d,
        a32.clone(),
        b16.clone(),
        (m, k, n),
        Complex::new(1.0f32, 0.0),
    );
    assert_eq!(got, cpu_c32(a32.clone(), b16_c32), "c32 @ f16 -> c32");

    // half output (accumulates in float) and narrowing to f32
    let got = matmul_from_vec::<f32, f32, f16>(&d, a32r.clone(), b32r.clone(), (m, k, n), f16::from_f32(1.0));
    let want_f16: Vec<f16> = cpu_f32(a32r.clone(), b32r.clone()).into_iter().map(f16::from_f32).collect();
    assert_eq!(got, want_f16, "f32 @ f32 -> f16");
    let got = matmul_from_vec::<f64, f64, f32>(&d, ar.clone(), br.clone(), (m, k, n), 1.0f32);
    assert_eq!(got, cpu_f32(f32_of(&ar), f32_of(&br)), "f64 @ f64 -> f32");
    let a16_f32: Vec<f32> = a16.iter().map(|x| x.to_f32()).collect();
    let b16_f32: Vec<f32> = b16.iter().map(|x| x.to_f32()).collect();
    let got = matmul_from_vec::<f16, f16, f16>(&d, a16.clone(), b16.clone(), (m, k, n), f16::from_f32(1.0));
    let want_f16: Vec<f16> = cpu_f32(a16_f32, b16_f32).into_iter().map(f16::from_f32).collect();
    assert_eq!(got, want_f16, "f16 @ f16 -> f16");

    // real-only inputs widening to a complex output
    let got =
        matmul_from_vec::<f32, f32, Complex<f64>>(&d, a32r.clone(), b32r.clone(), (m, k, n), Complex::new(1.0, 0.0));
    let a32r_c64: Vec<Complex<f64>> = a32r.iter().map(|&x| Complex::new(x as f64, 0.0)).collect();
    let b32r_c64: Vec<Complex<f64>> = b32r.iter().map(|&x| Complex::new(x as f64, 0.0)).collect();
    assert_eq!(got, cpu_c64(a32r_c64, b32r_c64), "f32 @ f32 -> c64");

    // every output element written: NaN sentinel on a mixed complex output
    let a_dev: Tensor<Complex<f32>, DeviceCuda, IxD> = rt::asarray((a32.clone(), &d)).into_shape([m, k]);
    let b_dev: Tensor<Complex<f64>, DeviceCuda, IxD> = rt::asarray((b64.clone(), &d)).into_shape([k, n]);
    let mut c_nan: Tensor<Complex<f64>, DeviceCuda, IxD> =
        rt::asarray((vec![Complex::new(f64::NAN, f64::NAN); m * n], &d)).into_shape([m, n]);
    rt::matmul_from_f(&mut c_nan, &a_dev, &b_dev, Complex::new(1.0, 0.0), Complex::new(0.0, 0.0)).unwrap();
    assert!(!host_nd(&c_nan).iter().any(|z| z.re.is_nan() || z.im.is_nan()), "mixed matmul wrote every output element");
}

// ---------------------------------------------------------------------------
// No batch-rank cap: runtime-rank naive fallback beyond rank 16
// ---------------------------------------------------------------------------

/// Rank-17 non-singleton batch shape `[2, 2, 1×13, 2, 2]` plus matrix axes.
const RANK17_BATCH: [usize; 17] = [2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2];

fn rank17_shape(tail: &[usize]) -> Vec<usize> {
    let mut shape = RANK17_BATCH.to_vec();
    shape.extend_from_slice(tail);
    shape
}

/// Swap the first two (non-unit) batch axes; on the contiguous base this makes
/// the batch strides non-affine (`[4·mk, 8·mk, 2·mk, mk]` instead of a single run).
fn rank17_perm(ndim: usize) -> Vec<isize> {
    let mut perm: Vec<isize> = (0..ndim as isize).collect();
    perm.swap(0, 1);
    perm
}

/// Rank-17 all-singleton and non-singleton non-affine batches on the naive fallback, including
/// mixed real widths, complex, half/bf16, `k == 0`, `beta == 0`, empty output and direct
/// `matmul_uninit` / resolution.
#[test]
fn naive_rank17_singleton_nonaffine_and_edge_cases() {
    require_device!();
    let d = forced(MatMulDrivers::NAIVE);
    let dn = DeviceCuda::new(0);
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (4usize, 3usize, 2usize);
    let batch = 16usize; // 2 * 2 * 2 * 2
    let mk_f64 = |cnt: usize, seed: u64, shape: &[usize]| -> Tensor<f64, DeviceCpuSerial, IxD> {
        rt::asarray((exact_data(cnt, seed), &dcpu)).into_shape(shape.to_vec())
    };
    let mk_i32 = |cnt: usize, seed: u64, shape: &[usize]| -> Tensor<i32, DeviceCpuSerial, IxD> {
        rt::asarray((exact_data(cnt, seed).iter().map(|&x| x as i32).collect::<Vec<_>>(), &dcpu))
            .into_shape(shape.to_vec())
    };
    let mk_f32 = |cnt: usize, seed: u64, shape: &[usize]| -> Tensor<f32, DeviceCpuSerial, IxD> {
        rt::asarray((exact_data(cnt, seed).iter().map(|&x| x as f32).collect::<Vec<_>>(), &dcpu))
            .into_shape(shape.to_vec())
    };
    let mk_f16 = |cnt: usize, seed: u64, shape: &[usize]| -> Tensor<f16, DeviceCpuSerial, IxD> {
        rt::asarray((exact_data(cnt, seed).iter().map(|&x| f16::from_f64(x)).collect::<Vec<_>>(), &dcpu))
            .into_shape(shape.to_vec())
    };
    let mk_bf16 = |cnt: usize, seed: u64, shape: &[usize]| -> Tensor<bf16, DeviceCpuSerial, IxD> {
        rt::asarray((exact_data(cnt, seed).iter().map(|&x| bf16::from_f64(x)).collect::<Vec<_>>(), &dcpu))
            .into_shape(shape.to_vec())
    };

    // (1) rank-17 all-singleton i32 probe: raw batch rank 17 goes through the fallback even though
    // the batch is affine and compresses to nothing.
    let mut sa = vec![1usize; 17];
    sa.extend([m, k]);
    let mut sb = vec![1usize; 17];
    sb.extend([k, n]);
    let a_s = mk_i32(m * k, 101, &sa);
    let b_s = mk_i32(k * n, 102, &sb);
    check(&d, "rank-17 singleton i32", &a_s, &b_s);
    let (ag, bg) = (a_s.to_device(&d), b_s.to_device(&d));
    let res = d.resolve_matmul_as_f::<i32, i32, i32, IxD, IxD>(&ag, &bg).unwrap();
    assert!(res.is_ran(), "rank-17 singleton resolution: {:?}", res.verdict);
    assert_eq!(res.driver, Some(MatMulRoute::Naive), "naive serves rank-17 singleton");
    assert_eq!(res.workspace_bytes, 0);

    // (2) rank-17 non-singleton non-affine batch for i32 and f64
    let a_b = mk_i32(batch * m * k, 103, &rank17_shape(&[m, k]));
    let b_b = mk_i32(batch * k * n, 104, &rank17_shape(&[k, n]));
    let a = a_b.transpose(rank17_perm(a_b.ndim()));
    let b = b_b.transpose(rank17_perm(b_b.ndim()));
    check(&d, "rank-17 non-affine i32", &a, &b);
    let af_b = mk_f64(batch * m * k, 105, &rank17_shape(&[m, k]));
    let bf_b = mk_f64(batch * k * n, 106, &rank17_shape(&[k, n]));
    let af = af_b.transpose(rank17_perm(af_b.ndim()));
    let bf = bf_b.transpose(rank17_perm(bf_b.ndim()));
    check(&d, "rank-17 non-affine f64", &af, &bf);
    // resolution: forced naive reports Ran/naive; the default chain also resolves (never Declined)
    let (ag, bg) = (af.to_device(&d), bf.to_device(&d));
    let res = d.resolve_matmul_as_f::<f64, f64, f64, IxD, IxD>(&ag, &bg).unwrap();
    assert!(res.is_ran() && res.driver == Some(MatMulRoute::Naive), "rank-17 resolution: {:?}", res.verdict);
    let (ag, bg) = (af.to_device(&dn), bf.to_device(&dn));
    let res = dn.resolve_matmul_as_f::<f64, f64, f64, IxD, IxD>(&ag, &bg).unwrap();
    assert!(res.is_ran(), "default-chain rank-17 resolution: {:?}", res.verdict);

    // high-level `rt::matmul_f` on the rank-17 non-affine view
    let got = rt::matmul_f(&ag, &bg).unwrap();
    assert_eq!(host_nd(&got), host_nd(&rt::matmul(&af, &bf)), "rt::matmul_f rank-17");
    let (ag, bg) = (af.to_device(&d), bf.to_device(&d));

    // (3) mixed f32 @ f64 -> f64, rank 17 non-affine (CPU reference: widened f64 operands)
    let a32_b: Tensor<f32, DeviceCpuSerial, IxD> = mk_f32(batch * m * k, 107, &rank17_shape(&[m, k]));
    let a32 = a32_b.transpose(rank17_perm(a32_b.ndim()));
    let a64_ref_b = mk_f64(batch * m * k, 107, &rank17_shape(&[m, k]));
    let a64_ref = a64_ref_b.transpose(rank17_perm(a64_ref_b.ndim()));
    let want = host_nd(&rt::matmul(&a64_ref, &bf));
    let a32_g = a32.to_device(&d);
    let bf_g = bf.to_device(&d);
    let mut c: Tensor<f64, DeviceCuda, IxD> =
        rt::asarray((vec![f64::NAN; batch * m * n], &d)).into_shape(rank17_shape(&[m, n]));
    rt::matmul_from_f(&mut c, &a32_g, &bf_g, 1.0f64, 0.0f64).unwrap();
    assert_eq!(host_nd(&c), want, "rank-17 non-affine f32 @ f64 -> f64");
    assert!(!host_nd(&c).contains(&f64::NAN), "every output written");

    // (4) c64 rank-17 non-affine
    let mk_c64 = |cnt: usize, seed: u64, shape: &[usize]| -> Tensor<Complex<f64>, DeviceCpuSerial, IxD> {
        let data: Vec<Complex<f64>> = exact_data(cnt, seed)
            .into_iter()
            .zip(exact_data(cnt, seed + 1000))
            .map(|(r, i)| Complex::new(r, i))
            .collect();
        rt::asarray((data, &dcpu)).into_shape(shape.to_vec())
    };
    let ac_b = mk_c64(batch * m * k, 109, &rank17_shape(&[m, k]));
    let bc_b = mk_c64(batch * k * n, 110, &rank17_shape(&[k, n]));
    let ac = ac_b.transpose(rank17_perm(ac_b.ndim()));
    let bc = bc_b.transpose(rank17_perm(bc_b.ndim()));
    check(&d, "rank-17 non-affine c64", &ac, &bc);

    // (5) half and bf16 rank-17 non-affine -> f32 (CPU reference: f32 product of the rounded
    // inputs)
    let a16_b = mk_f16(batch * m * k, 111, &rank17_shape(&[m, k]));
    let b16_b = mk_f16(batch * k * n, 112, &rank17_shape(&[k, n]));
    let a16 = a16_b.transpose(rank17_perm(a16_b.ndim()));
    let b16 = b16_b.transpose(rank17_perm(b16_b.ndim()));
    let a32_ref_b = mk_f32(batch * m * k, 111, &rank17_shape(&[m, k]));
    let a32_ref = a32_ref_b.transpose(rank17_perm(a32_ref_b.ndim()));
    let b32_ref_b = mk_f32(batch * k * n, 112, &rank17_shape(&[k, n]));
    let b32_ref = b32_ref_b.transpose(rank17_perm(b32_ref_b.ndim()));
    let want = host_nd(&rt::matmul(&a32_ref, &b32_ref));
    let (a16_g, b16_g) = (a16.to_device(&d), b16.to_device(&d));
    let mut out: Tensor<f32, DeviceCuda, IxD> =
        rt::asarray((vec![0.0f32; batch * m * n], &d)).into_shape(rank17_shape(&[m, n]));
    rt::matmul_from_f(&mut out, &a16_g, &b16_g, 1.0f32, 0.0f32).unwrap();
    assert_eq!(host_nd(&out), want, "rank-17 non-affine f16 @ f16 -> f32");
    let ab_b = mk_bf16(batch * m * k, 113, &rank17_shape(&[m, k]));
    let bb_b = mk_bf16(batch * k * n, 114, &rank17_shape(&[k, n]));
    let ab = ab_b.transpose(rank17_perm(ab_b.ndim()));
    let bb = bb_b.transpose(rank17_perm(bb_b.ndim()));
    let a32_ref2_b = mk_f32(batch * m * k, 113, &rank17_shape(&[m, k]));
    let a32_ref2 = a32_ref2_b.transpose(rank17_perm(a32_ref2_b.ndim()));
    let b32_ref2_b = mk_f32(batch * k * n, 114, &rank17_shape(&[k, n]));
    let b32_ref2 = b32_ref2_b.transpose(rank17_perm(b32_ref2_b.ndim()));
    let want = host_nd(&rt::matmul(&a32_ref2, &b32_ref2));
    let (ab_g, bb_g) = (ab.to_device(&d), bb.to_device(&d));
    let mut out: Tensor<f32, DeviceCuda, IxD> =
        rt::asarray((vec![0.0f32; batch * m * n], &d)).into_shape(rank17_shape(&[m, n]));
    rt::matmul_from_f(&mut out, &ab_g, &bb_g, 1.0f32, 0.0f32).unwrap();
    assert_eq!(host_nd(&out), want, "rank-17 non-affine bf16 @ bf16 -> f32");

    // (6) k == 0: alpha * 0 + beta * c on the rank-17 fallback
    let shape_ak = rank17_shape(&[m, 0]);
    let shape_bk = rank17_shape(&[0, n]);
    let a0: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((Vec::new(), &dcpu)).into_shape(shape_ak);
    let b0: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((Vec::new(), &dcpu)).into_shape(shape_bk);
    let (a0g, b0g) = (a0.to_device(&d), b0.to_device(&d));
    let mut c0: Tensor<f64, DeviceCuda, IxD> =
        rt::asarray((vec![3.0f64; batch * m * n], &d)).into_shape(rank17_shape(&[m, n]));
    rt::matmul_from_f(&mut c0, &a0g, &b0g, 2.0f64, 1.5f64).unwrap();
    assert!(host_nd(&c0).iter().all(|&v| v == 4.5), "rank-17 k == 0: alpha*0 + beta*c");

    // (7) beta == 0: the output is never read (NaN sentinel must not survive)
    let mut c_nan: Tensor<f64, DeviceCuda, IxD> =
        rt::asarray((vec![f64::NAN; batch * m * n], &d)).into_shape(rank17_shape(&[m, n]));
    rt::matmul_from_f(&mut c_nan, &ag, &bg, 2.0f64, 0.0f64).unwrap();
    let want2: Vec<f64> = host_nd(&rt::matmul(&af, &bf)).into_iter().map(|x| 2.0 * x).collect();
    assert_eq!(host_nd(&c_nan), want2, "rank-17 beta == 0 ignores NaN output");

    // (8) empty output: zero batch extent (m, n > 0) and m == 0 both return Ok
    let mut empty_batch = RANK17_BATCH.to_vec();
    empty_batch[7] = 0;
    let mut shape_ae = empty_batch.clone();
    shape_ae.extend([m, k]);
    let mut shape_be = empty_batch.clone();
    shape_be.extend([k, n]);
    let mut shape_ce = empty_batch;
    shape_ce.extend([m, n]);
    let ae: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((Vec::new(), &dcpu)).into_shape(shape_ae);
    let be: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((Vec::new(), &dcpu)).into_shape(shape_be);
    let (aeg, beg) = (ae.to_device(&d), be.to_device(&d));
    let mut ce: Tensor<f64, DeviceCuda, IxD> = rt::asarray((Vec::new(), &d)).into_shape(shape_ce);
    rt::matmul_from_f(&mut ce, &aeg, &beg, 1.0, 0.0).unwrap();
    let shape_am = rank17_shape(&[0, k]);
    let shape_bm = rank17_shape(&[k, n]);
    let shape_cm = rank17_shape(&[0, n]);
    let am: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((Vec::new(), &dcpu)).into_shape(shape_am);
    let bm: Tensor<f64, DeviceCpuSerial, IxD> =
        rt::asarray((exact_data(batch * k * n, 115), &dcpu)).into_shape(shape_bm);
    let (amg, bmg) = (am.to_device(&d), bm.to_device(&d));
    let mut cm: Tensor<f64, DeviceCuda, IxD> = rt::asarray((Vec::new(), &d)).into_shape(shape_cm);
    rt::matmul_from_f(&mut cm, &amg, &bmg, 1.0, 0.0).unwrap();

    // (9) direct matmul_uninit on a rank-17 singleton batch
    let got = raw_matmul_uninit::<i32, i32, i32>(
        &d,
        (exact_data(m * k, 116).iter().map(|&x| x as i32).collect(), sa),
        (exact_data(k * n, 117).iter().map(|&x| x as i32).collect(), sb),
        {
            let mut sc = vec![1usize; 17];
            sc.extend([m, n]);
            sc
        },
        1,
    )
    .unwrap();
    let a_cpu = mk_i32(m * k, 116, &{
        let mut s = vec![1usize; 17];
        s.extend([m, k]);
        s
    });
    let b_cpu = mk_i32(k * n, 117, &{
        let mut s = vec![1usize; 17];
        s.extend([k, n]);
        s
    });
    assert_eq!(got, host_nd(&rt::matmul(&a_cpu, &b_cpu)), "direct rank-17 matmul_uninit");
}

/// Rank-17 generic-path addressing variants: negative batch and matrix strides, lower-rank
/// broadcast operand (leading-unit padding), a noncontiguous output view and a column-major
/// non-affine batch, each against the CPU device.
#[test]
fn naive_rank17_addressing_variants() {
    require_device!();
    let dcpu = DeviceCpuSerial::default();
    let (m, k, n) = (4usize, 3usize, 2usize);
    let batch = 16usize;
    let mk_f64 = |cnt: usize, seed: u64, shape: &[usize]| -> Tensor<f64, DeviceCpuSerial, IxD> {
        rt::asarray((exact_data(cnt, seed), &dcpu)).into_shape(shape.to_vec())
    };

    // (1) Negative batch strides from flipped batch axes; one operand also reverses its `n` axis.
    let d = forced(MatMulDrivers::NAIVE);
    let a_b = mk_f64(batch * m * k, 201, &rank17_shape(&[m, k]));
    let b_b = mk_f64(batch * k * n, 202, &rank17_shape(&[k, n]));
    let a_v = a_b.transpose(rank17_perm(a_b.ndim()));
    let b_v = b_b.transpose(rank17_perm(b_b.ndim()));
    let a_flip = a_v.flip(0);
    let b_flip_batch = b_v.flip(16);
    let b_flip = b_flip_batch.flip(b_v.ndim() - 1);
    check(&d, "rank-17 negative batch and matrix strides", &a_flip, &b_flip);

    // (2) Lower-rank operand broadcast across the rank-17 batch: unbatched `[m, k]` pads 17 unit
    // batch axes.
    let b_bcast_b = mk_f64(batch * k * n, 203, &rank17_shape(&[k, n]));
    let b_bcast_v = b_bcast_b.transpose(rank17_perm(b_bcast_b.ndim()));
    let a_2d = mk_f64(m * k, 204, &[m, k]);
    check(&d, "rank-17 broadcast from an unbatched operand", &a_2d, &b_bcast_v);

    // (3) Noncontiguous rank-17 output: write into every second column of a `[.., m, 2*n]`
    // device buffer with `beta != 0`, leaving the odd columns untouched.
    let c_base = mk_f64(batch * m * 2 * n, 206, &rank17_shape(&[m, 2 * n]));
    let pv = host_nd(&rt::matmul(&a_v, &b_v));
    let mut want = host_nd(&c_base);
    for bi in 0..batch {
        for i in 0..m {
            for j in 0..n {
                let slot = (bi * m + i) * (2 * n) + 2 * j;
                want[slot] = 2.0 * pv[bi * m * n + i * n + j] + 3.0 * want[slot];
            }
        }
    }
    let (ra, rb) = (a_v.to_device(&d), b_v.to_device(&d));
    let mut c_dev = c_base.to_device(&d);
    let mut c_view = c_dev.slice_mut(s![Indexer::Ellipsis, slice!(None, None, 2)]);
    assert_eq!(c_view.shape(), &rank17_shape(&[m, n]).into_iter().collect::<Vec<_>>(), "rank-17 output view shape");
    c_view.matmul_from(&ra, &rb, 2.0, 3.0);
    drop(c_view);
    assert_eq!(host_nd(&c_dev), want, "rank-17 noncontiguous output write");

    // (4) Column-major default order with a non-affine rank-17 batch: the matrix axes come first
    // and the first two batch axes (`full axes 2, 3`) are swapped on both operands.
    let mut d_col = forced(MatMulDrivers::NAIVE);
    d_col.set_default_order(ColMajor);
    let mut shape_a = vec![m, k];
    shape_a.extend(RANK17_BATCH);
    let mut shape_b = vec![k, n];
    shape_b.extend(RANK17_BATCH);
    let a_row = mk_f64(batch * m * k, 207, &shape_a);
    let b_row = mk_f64(batch * k * n, 208, &shape_b);
    let a_col = a_row.to_contig(ColMajor);
    let b_col = b_row.to_contig(ColMajor);
    let mut perm_swap: Vec<isize> = (0..shape_a.len() as isize).collect();
    perm_swap.swap(2, 3);
    let a_cpu_v = a_col.transpose(perm_swap.clone());
    let b_cpu_v = b_col.transpose(perm_swap.clone());
    // Reorder to `[batch..., m, k]` so the CPU row-major matmul multiplies the same matrix axes.
    let perm_to_row: Vec<isize> = (2..shape_a.len() as isize).chain([0, 1]).collect();
    let want = rt::matmul(a_cpu_v.transpose(perm_to_row.clone()), b_cpu_v.transpose(perm_to_row.clone()));
    let a_g_base = a_col.to_device(&d_col);
    let b_g_base = b_col.to_device(&d_col);
    assert_eq!(a_g_base.stride(), a_col.stride(), "column-major device base strides");
    let a_g = a_g_base.transpose(perm_swap.clone());
    let b_g = b_g_base.transpose(perm_swap);
    assert_eq!(a_g.stride()[2], (2 * m * k) as isize, "swapped batch stride is non-affine");
    assert_eq!(a_g.stride()[3], (m * k) as isize, "swapped batch stride is non-affine");
    let got = rt::matmul(&a_g, &b_g);
    assert_eq!(host_nd(&got.transpose(perm_to_row)), host_nd(&want), "rank-17 non-affine ColMajor");
}
