//! Compute policies of the matmul drivers, on hardware: every declared rule of `f32` and `f64`
//! on each cuBLAS driver that serves it, against a CPU `f64` reference.
//!
//! The tolerance is per `(triple, policy)`: the exact policies are held to ordinary summation
//! error, the input down-conversions to the precision of the conversion, and the emulation to the
//! width cuBLAS picks by default. A rule a triple cannot serve is never a silently different
//! precision: with that rule alone the call is an error naming the triple. cuBLASLt serves every
//! 32F policy (`Reduced(Bf16)` included) and the emulated 64F family; the argument shapes
//! (batch, broadcast, transposes) run on each cuBLAS driver alone, and pointer alignment on
//! cuBLASLt.
//!
//! The printed `max rel err` per policy is the measurement the tolerances were set from.
//!
//! [`policy_output_type_matrix`] states the expected outcome of every output-type × policy cell up
//! front (a product within a stated tolerance, or a refusal naming the triple), and
//! [`f64_policy_accuracy_band`] holds the `f64` policies inside a two-sided band.

use half::{bf16, f16};
use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::dtype::CudaDType;
use rstsr_cuda::matmul::{MatMulDrivers, MatMulUseSyrk, TensorCudaMatMulAPI};
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;

/// Uniform data in `[-1, 1]`.
fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

macro_rules! require_device {
    () => {
        if !std::panic::catch_unwind(is_available).unwrap_or(false) {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
    };
}

fn device(drivers: MatMulDrivers, edit: impl FnOnce(&mut CudaRuntimeFlags)) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = drivers;
    edit(&mut flags);
    DeviceCuda::new(0).with_flags(flags)
}

/// The error of `a @ b` on `d` (which must fail), with `f64` operands.
fn matmul_err(d: &DeviceCuda, a: Vec<f64>, b: Vec<f64>) -> String {
    let (a, b) = (square(d, a, 2), square(d, b, 2));
    match rt::matmul_f(&a, &b) {
        Ok(_) => panic!("the matmul should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// The error of `a @ b` on `d` (which must fail), with `f32` operands rounded from `f64` data.
fn matmul_err_f32(d: &DeviceCuda, a: Vec<f64>, b: Vec<f64>) -> String {
    let (a, b) = (
        square(d, a.into_iter().map(|x| x as f32).collect(), 2),
        square(d, b.into_iter().map(|x| x as f32).collect(), 2),
    );
    match rt::matmul_f(&a, &b) {
        Ok(_) => panic!("the matmul should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// The error of `a @ b` on `d` (which must fail), with both operands stored as `S`.
fn matmul_err_stored<S>(d: &DeviceCuda, to_s: fn(f64) -> S, a: Vec<f64>, b: Vec<f64>) -> String
where
    S: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero + num::One + core::ops::Mul<Output = S>,
{
    let (a, b) = (square(d, a.into_iter().map(to_s).collect(), 2), square(d, b.into_iter().map(to_s).collect(), 2));
    match rt::matmul_f(&a, &b) {
        Ok(_) => panic!("the matmul should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// The error of `f16 @ f16 -> f32` on `d` (which must fail), through an explicit `f32` output.
fn matmul_err_f16_to_f32(d: &DeviceCuda, policy: impl Into<ComputeMode>, a: Vec<f64>, b: Vec<f64>) -> String {
    let (a, b) = (
        square(d, a.into_iter().map(f16::from_f64).collect(), 2),
        square(d, b.into_iter().map(f16::from_f64).collect(), 2),
    );
    let mut c: Tensor<f32, DeviceCuda, IxD> = rt::full(([2, 2], 0.0f32, d));
    match a.matmul_with_output_policy_f(&b, &mut c.view_mut(), policy) {
        Ok(()) => panic!("the matmul should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// The error of `f16 @ f16 -> f32` on `d` (which must fail) under an explicit per-call list.
fn matmul_err_f16_to_f32_list(d: &DeviceCuda, modes: &[ComputeMode], a: Vec<f64>, b: Vec<f64>) -> String {
    let (a, b) = (
        square(d, a.into_iter().map(f16::from_f64).collect(), 2),
        square(d, b.into_iter().map(f16::from_f64).collect(), 2),
    );
    let mut c: Tensor<f32, DeviceCuda, IxD> = rt::full(([2, 2], 0.0f32, d));
    match a.matmul_with_output_policies_f(&b, &mut c.view_mut(), modes.iter().copied()) {
        Ok(()) => panic!("the matmul should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// A `[n, n]` device tensor.
fn square<T: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero + num::One + core::ops::Mul<Output = T>>(
    d: &DeviceCuda,
    v: Vec<T>,
    n: usize,
) -> Tensor<T, DeviceCuda, IxD> {
    rt::asarray((v, d)).into_shape([n, n])
}

/// `max |got - want| / max |want|`, elementwise over the `f64` values of both.
fn rel_err(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0, |s: f64, &x| s.max(x.abs()));
    got.iter().zip(want).map(|(&g, &w)| (g - w).abs()).fold(0.0, |e: f64, d| e.max(d)) / scale
}

/// `a @ b` on the device with `dtype` storage, compared with the CPU `f64` product of the
/// `f32`-rounded operands (for `f32`) or of the operands themselves (for `f64`).
fn check_f32(d: &DeviceCuda, what: &str, m: usize, k: usize, n: usize, tol: f64) {
    let dcpu = DeviceCpuSerial::default();
    let av = data(m * k, 1);
    let bv = data(k * n, 2);
    let a32: Tensor<f32, DeviceCpuSerial, _> =
        rt::asarray((av.iter().map(|&x| x as f32).collect::<Vec<_>>(), &dcpu)).into_shape([m, k]);
    let b32: Tensor<f32, DeviceCpuSerial, _> =
        rt::asarray((bv.iter().map(|&x| x as f32).collect::<Vec<_>>(), &dcpu)).into_shape([k, n]);
    let a64: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((av.iter().map(|&x| x as f32 as f64).collect::<Vec<_>>(), &dcpu)).into_shape([m, k]);
    let b64: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((bv.iter().map(|&x| x as f32 as f64).collect::<Vec<_>>(), &dcpu)).into_shape([k, n]);
    let want = rt::matmul(&a64, &b64);
    let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
    let got = rt::matmul(a32.to_device(d), b32.to_device(d));
    let got: Vec<f64> = DeviceToCpuAPI::<f32>::to_cpu_vec(got.to_contig(RowMajor).storage())
        .rstsr_unwrap()
        .into_iter()
        .map(f64::from)
        .collect();
    let err = rel_err(&got, &want);
    eprintln!("  [f32 {what}] max rel err {err:.3e}");
    assert!(err <= tol, "{what}: max rel err {err:.3e} > {tol:.1e}");
}

fn check_f64(d: &DeviceCuda, what: &str, m: usize, k: usize, n: usize, tol: f64) {
    let dcpu = DeviceCpuSerial::default();
    let a: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((data(m * k, 3), &dcpu)).into_shape([m, k]);
    let b: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((data(k * n, 4), &dcpu)).into_shape([k, n]);
    let want = rt::matmul(&a, &b);
    let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
    let got = rt::matmul(a.to_device(d), b.to_device(d));
    let got = DeviceToCpuAPI::<f64>::to_cpu_vec(got.to_contig(RowMajor).storage()).rstsr_unwrap();
    let err = rel_err(&got, &want);
    eprintln!("  [f64 {what}] max rel err {err:.3e}");
    assert!(err <= tol, "{what}: max rel err {err:.3e} > {tol:.1e}");
}

/// Whether the loaded `libcublas` exports the handle math mode: the classic entries probe the
/// loaded library, so the answer comes from a resolution, not from this build's bindings.
fn classic_math_mode_served() -> bool {
    let d = device(MatMulDrivers::CUBLAS, |f| f.compute_fallback = f32_rule(ComputePolicy::Pedantic));
    d.resolve_matmul_shapes::<f32, f32, f32>(8, 8, 8, 1).is_ran()
}

/// Whether the loaded libraries and this device can serve fixed-point `f64` emulation, asked the
/// same way.
fn fixedpoint_served() -> bool {
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = f64_rule(ComputePolicy::Emulated));
    d.resolve_matmul_shapes::<f64, f64, f64>(8, 8, 8, 1).is_ran()
}

/// Whether the classic entries can apply the handle math mode a policy needs.
fn classic_serves(policy: ComputePolicy) -> bool {
    match policy {
        ComputePolicy::Effective => true,
        ComputePolicy::Reduced(Reduction::Bf16) => false,
        ComputePolicy::Pedantic | ComputePolicy::Reduced(Reduction::Fp16) | ComputePolicy::Reduced(Reduction::Tf32) => {
            classic_math_mode_served()
        },
        _ => true,
    }
}

fn f32_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::F32], policy)
}

fn f64_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::F64], policy)
}

fn c32_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::C32], policy)
}

fn c64_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::C64], policy)
}

fn f16_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::F16], policy)
}

fn bf16_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::BF16], policy)
}

type Cpu<T> = Tensor<T, DeviceCpuSerial, IxD>;

/// `a @ b` with **complex** operands carrying real and imaginary parts, output `T`, on `d`,
/// against the CPU complex product of the same (narrowed) operands: both parts compared. A
/// conjugation error (`OP_C` instead of `OP_T`) is invisible on real-only data, which is why the
/// complex coverage does not run through the `f64` plumbing of `check_rounded`.
fn check_complex<T>(
    d: &DeviceCuda,
    what: &str,
    m: usize,
    k: usize,
    n: usize,
    tol: f64,
    narrow: fn(Complex<f64>) -> T,
    widen: fn(T) -> Complex<f64>,
) where
    T: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero + num::One,
{
    let dcpu = DeviceCpuSerial::default();
    let parts = |seed: u64, cnt: usize| -> Vec<Complex<f64>> {
        let (re, im) = (data(cnt, seed), data(cnt, seed + 9));
        re.into_iter().zip(im).map(|(re, im)| Complex::new(re, im)).collect()
    };
    let av: Vec<T> = parts(1, m * k).into_iter().map(narrow).collect();
    let bv: Vec<T> = parts(2, k * n).into_iter().map(narrow).collect();
    let a64: Cpu<Complex<f64>> =
        rt::asarray((av.iter().map(|z| widen(*z)).collect::<Vec<_>>(), &dcpu)).into_shape([m, k]);
    let b64: Cpu<Complex<f64>> =
        rt::asarray((bv.iter().map(|z| widen(*z)).collect::<Vec<_>>(), &dcpu)).into_shape([k, n]);
    let want = rt::matmul(&a64, &b64);
    let want: Vec<Complex<f64>> =
        DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();

    let a: Tensor<T, DeviceCuda, IxD> = rt::asarray((av, d)).into_shape([m, k]);
    let b: Tensor<T, DeviceCuda, IxD> = rt::asarray((bv.clone(), d)).into_shape([k, n]);
    let mut c: Tensor<T, DeviceCuda, IxD> = rt::full(([m * n], T::one(), d)).into_shape([m, n]);
    a.matmul_with_output::<T, T, IxD, IxD>(&b, &mut c.view_mut());
    let got: Vec<Complex<f64>> = DeviceToCpuAPI::<T>::to_cpu_vec(c.to_contig(RowMajor).storage())
        .rstsr_unwrap()
        .into_iter()
        .map(widen)
        .collect();
    let err = |pick: fn(&Complex<f64>) -> f64| {
        rel_err(&got.iter().map(pick).collect::<Vec<_>>(), &want.iter().map(pick).collect::<Vec<_>>())
    };
    let (err_re, err_im) = (err(|z| z.re), err(|z| z.im));
    eprintln!("  [{what}] max rel err re {err_re:.3e}, im {err_im:.3e}");
    assert!(err_re <= tol && err_im <= tol, "{what}: max rel err re {err_re:.3e}, im {err_im:.3e} > {tol:.1e}");

    // the transposed right operand runs on `OP_T`, where a conjugation error (`OP_C`) is the
    // mistake to catch: with real-only data it is invisible, with imaginary parts it is not.
    // The same values stored as `[n, k]` and presented with one transposition.
    let bt64: Cpu<Complex<f64>> =
        rt::asarray((bv.iter().map(|z| widen(*z)).collect::<Vec<_>>(), &dcpu)).into_shape([n, k]);
    let want = rt::matmul(&a64, bt64.t());
    let want: Vec<Complex<f64>> =
        DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
    let bt: Tensor<T, DeviceCuda, IxD> = rt::asarray((bv, d)).into_shape([n, k]);
    let got = rt::matmul(&a, bt.t());
    let got: Vec<Complex<f64>> = DeviceToCpuAPI::<T>::to_cpu_vec(got.to_contig(RowMajor).storage())
        .rstsr_unwrap()
        .into_iter()
        .map(widen)
        .collect();
    let err = |pick: fn(&Complex<f64>) -> f64| {
        rel_err(&got.iter().map(pick).collect::<Vec<_>>(), &want.iter().map(pick).collect::<Vec<_>>())
    };
    let (err_re, err_im) = (err(|z| z.re), err(|z| z.im));
    eprintln!("  [{what}, b transposed] max rel err re {err_re:.3e}, im {err_im:.3e}");
    assert!(
        err_re <= tol && err_im <= tol,
        "{what}, b transposed: max rel err re {err_re:.3e}, im {err_im:.3e} > {tol:.1e}"
    );
}

/// `a @ b` with the operands stored as `S` (rounded from the `f64` data) and the output `C`, on
/// `d`, against the CPU `f64` product of the **rounded** operands.
#[allow(clippy::too_many_arguments)]
fn check_rounded<S, C>(
    d: &DeviceCuda,
    what: &str,
    m: usize,
    k: usize,
    n: usize,
    tol: f64,
    to_s: fn(f64) -> S,
    of_s: fn(S) -> f64,
    of_c: fn(C) -> f64,
) where
    S: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero,
    C: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero + num::One,
{
    let dcpu = DeviceCpuSerial::default();
    let av: Vec<S> = data(m * k, 1).into_iter().map(to_s).collect();
    let bv: Vec<S> = data(k * n, 2).into_iter().map(to_s).collect();
    let up = |v: Vec<S>, cnt: usize| -> Vec<f64> {
        assert_eq!(v.len(), cnt);
        v.into_iter().map(of_s).collect()
    };
    let a64: Cpu<f64> = rt::asarray((up(av.clone(), m * k), &dcpu)).into_shape([m, k]);
    let b64: Cpu<f64> = rt::asarray((up(bv.clone(), k * n), &dcpu)).into_shape([k, n]);
    let want = rt::matmul(&a64, &b64);
    let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();

    let a: Tensor<S, DeviceCuda, IxD> = rt::asarray((av, d)).into_shape([m, k]);
    let b: Tensor<S, DeviceCuda, IxD> = rt::asarray((bv, d)).into_shape([k, n]);
    let mut c: Tensor<C, DeviceCuda, IxD> = rt::full(([m * n], C::one(), d)).into_shape([m, n]);
    a.matmul_with_output::<S, C, IxD, IxD>(&b, &mut c.view_mut());
    let got: Vec<f64> =
        DeviceToCpuAPI::<C>::to_cpu_vec(c.to_contig(RowMajor).storage()).rstsr_unwrap().into_iter().map(of_c).collect();
    let err = rel_err(&got, &want);
    eprintln!("  [{what}] max rel err {err:.3e}");
    assert!(err <= tol, "{what}: max rel err {err:.3e} > {tol:.1e}");
}

/// The cuBLAS drivers alone, then the chain. The classic entries take `Pedantic` as a handle math
/// mode, which the loaded `libcublas` exports from CUDA 12.9 on: without it the classic driver is
/// left out of a `Pedantic` run (it refuses, as `policies_32f` checks).
fn drivers(classic_serves_pedantic: bool) -> impl Iterator<Item = MatMulDrivers> {
    let all = [MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX, MatMulDrivers::CUBLAS, MatMulDrivers::all()];
    all.into_iter().filter(move |f| classic_serves_pedantic || *f != MatMulDrivers::CUBLAS)
}

/// Every 32F policy on cuBLASLt and `cublasGemmEx` (always served) and on the classic entries
/// (served where a math mode exists for it), through the device flags.
#[test]
fn policies_32f() {
    require_device!();
    let (m, k, n) = (200usize, 300usize, 180usize);
    let cases: [(ComputePolicy, &str, f64); 5] = [
        (ComputePolicy::Effective, "effective", 1e-5),
        (ComputePolicy::Pedantic, "pedantic", 1e-5),
        (ComputePolicy::Reduced(Reduction::Tf32), "reduced tf32", 1e-2),
        (ComputePolicy::Reduced(Reduction::Fp16), "reduced fp16", 1e-2),
        (ComputePolicy::Reduced(Reduction::Bf16), "reduced bf16", 5e-2),
    ];
    for (policy, name, tol) in cases {
        let set = |f: &mut CudaRuntimeFlags| f.compute_fallback = f32_rule(policy);
        let lt = device(MatMulDrivers::CUBLAS_LT, set);
        check_f32(&lt, &format!("{name}, cublasLt"), m, k, n, tol);
        let ex = device(MatMulDrivers::CUBLAS_EX, set);
        check_f32(&ex, &format!("{name}, cublasEx"), m, k, n, tol);
        // the default chain takes the same driver
        let all = device(MatMulDrivers::all(), set);
        check_f32(&all, &format!("{name}, chain"), m, k, n, tol);

        let classic = device(MatMulDrivers::CUBLAS, set);
        if classic_serves(policy) {
            check_f32(&classic, &format!("{name}, cublas"), m, k, n, tol);
        } else {
            let msg = matmul_err_f32(&classic, data(4, 5), data(4, 6));
            let why = if policy == ComputePolicy::Reduced(Reduction::Bf16) { "bf16" } else { "libcublas" };
            assert!(msg.contains("cublas: cannot serve") && msg.contains(why), "{name}: {msg}");
        }
    }
}

/// Every 64F policy on the three drivers, the fixed-point emulation included.
#[test]
fn policies_64f() {
    require_device!();
    let (m, k, n) = (200usize, 300usize, 180usize);
    for (policy, name, tol) in
        [(ComputePolicy::Effective, "effective", 1e-13), (ComputePolicy::Pedantic, "pedantic", 1e-13)]
    {
        let set = |f: &mut CudaRuntimeFlags| f.compute_fallback = f64_rule(policy);
        let lt = device(MatMulDrivers::CUBLAS_LT, set);
        check_f64(&lt, &format!("{name}, cublasLt"), m, k, n, tol);
        let ex = device(MatMulDrivers::CUBLAS_EX, set);
        check_f64(&ex, &format!("{name}, cublasEx"), m, k, n, tol);
        let all = device(MatMulDrivers::all(), set);
        check_f64(&all, &format!("{name}, chain"), m, k, n, tol);
        let classic = device(MatMulDrivers::CUBLAS, set);
        if classic_math_mode_served() {
            check_f64(&classic, &format!("{name}, cublas"), m, k, n, tol);
        }
    }

    let set = |f: &mut CudaRuntimeFlags| f.compute_fallback = f64_rule(ComputePolicy::Emulated);
    let classic = device(MatMulDrivers::CUBLAS, set);
    let ex = device(MatMulDrivers::CUBLAS_EX, set);
    let all = device(MatMulDrivers::all(), set);
    if fixedpoint_served() {
        // the default mantissa width of cuBLAS: measured, then held with a margin
        check_f64(&classic, "fixed point, cublas", m, k, n, 1e-9);
        check_f64(&ex, "fixed point, cublasEx", m, k, n, 1e-9);
        check_f64(&all, "fixed point, chain", m, k, n, 1e-9);
    } else {
        for forced in [classic, ex, all] {
            let msg = matmul_err(&forced, data(4, 5), data(4, 6));
            assert!(msg.contains("fixed-point"), "{msg}");
        }
    }
    // cuBLASLt emulates the 64F family too
    let lt = device(MatMulDrivers::CUBLAS_LT, set);
    if fixedpoint_served() {
        check_f64(&lt, "fixed point, cublasLt", m, k, n, 1e-9);
    } else {
        let msg = matmul_err(&lt, data(4, 5), data(4, 6));
        assert!(msg.contains("fixed-point"), "{msg}");
    }
}

/// A fixed mantissa count is applied by the emulation: the product comes out at the requested
/// width, on every cuBLAS entry that serves the triple.
#[test]
fn fixed_mantissa_count_is_applied() {
    require_device!();
    let (m, k, n) = (200usize, 300usize, 180usize);
    if fixedpoint_served() {
        for forced in [MatMulDrivers::CUBLAS, MatMulDrivers::CUBLAS_EX, MatMulDrivers::CUBLAS_LT] {
            // 30 retained bits: rounding of the operands, then ordinary summation error
            let d = device(forced, |f| f.compute_fallback = f64_rule(ComputeMode::emulated_fixed(30)));
            check_f64(&d, &format!("fixed(30), {forced:?}"), m, k, n, 1e-6);
        }
        let all = device(MatMulDrivers::all(), |f| f.compute_fallback = f64_rule(ComputeMode::emulated_fixed(30)));
        check_f64(&all, "fixed(30), chain", m, k, n, 1e-6);
    } else {
        for forced in [MatMulDrivers::CUBLAS, MatMulDrivers::CUBLAS_EX, MatMulDrivers::all()] {
            let d = device(forced, |f| f.compute_fallback = f64_rule(ComputeMode::emulated_fixed(30)));
            let msg = matmul_err(&d, data(4, 5), data(4, 6));
            assert!(msg.contains("fixed-point") && msg.contains("f64 x f64 -> f64"), "{forced:?}: {msg}");
        }
    }

    // a fixed count on an f32 output can never be served: BF16x9 has no mantissa control
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = f32_rule(ComputeMode::emulated_fixed(30)));
    let msg = matmul_err_f32(&d, data(4, 5), data(4, 6));
    assert!(msg.contains("BF16x9") && msg.contains("f32 x f32 -> f32"), "{msg}");
}

/// The symmetric form honors the policy of its plan, like any other driver: a rule the plan
/// declines is the same error on `a @ a.t()` as on `a @ b` (the form used to bypass the check),
/// and a policy that changes the arithmetic is never silently answered with `Effective` math by
/// the form — the `?syrk` entries do not apply it, so the form declines and the policy is served
/// on the `gemm` instead (visible: `Reduced(Tf32)` accuracy, not `Effective`).
#[test]
fn syrk_honors_the_compute_policy() {
    require_device!();
    let emu = device(MatMulDrivers::CUBLAS, |f| f.compute_fallback = f64_rule(ComputeMode::reduced(Reduction::Tf32)));
    let a = square(&emu, data(4, 1), 2);
    let err = match rt::matmul_f(&a, a.t()) {
        Ok(_) => panic!("the symmetric form must not bypass a rule the plan declines"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect::<String>(),
    };
    assert!(err.contains("reduced-precision") && err.contains("f64 x f64 -> f64"), "{err}");

    // a policy that changes the arithmetic is not answered with `Effective` math by the form:
    // forced on the classic entries, `a @ a.t()` under `Reduced(Tf32)` must come out at TF32
    // accuracy (the form declines; the gemm applies the math mode) — the form used to run plain
    // `f32` here
    if !classic_math_mode_served() {
        eprintln!("  [f32 syrk] skipped: the loaded libcublas exports no cublasSetMathMode");
        return;
    }
    let dcpu = DeviceCpuSerial::default();
    let av = data(256 * 256, 5);
    let a64: Tensor<f64, DeviceCpuSerial, _> =
        rt::asarray((av.iter().map(|&x| x as f32 as f64).collect::<Vec<_>>(), &dcpu)).into_shape([256, 256]);
    let want = rt::matmul(&a64, a64.t());
    let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
    let a32: Vec<f32> = av.into_iter().map(|x| x as f32).collect();
    for (policy, name) in
        [(ComputePolicy::Effective, "effective"), (ComputePolicy::Reduced(Reduction::Tf32), "reduced tf32")]
    {
        let d = device(MatMulDrivers::CUBLAS, |f| {
            f.compute_fallback = f32_rule(policy);
            f.matmul_use_syrk = MatMulUseSyrk::Allow;
        });
        let a = rt::asarray((a32.clone(), &d)).into_shape([256, 256]);
        let got = rt::matmul(&a, a.t());
        let got = DeviceToCpuAPI::<f32>::to_cpu_vec(got.to_contig(RowMajor).storage())
            .rstsr_unwrap()
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
        let err = rel_err(&got, &want);
        eprintln!("  [f32 syrk {name}] max rel err {err:.3e}");
        let tol = if policy == ComputePolicy::Effective { 1e-5 } else { 1e-2 };
        assert!(err <= tol, "syrk {name}: max rel err {err:.3e} > {tol:.1e}");
        if policy == ComputePolicy::Reduced(Reduction::Tf32) {
            assert!(err > 1e-5, "syrk {name}: max rel err {err:.3e} is Effective accuracy: policy silently ignored");
        }
    }
}

/// `c32` and `c64` on each cuBLAS driver with `Effective` and `Pedantic`; an input down-conversion
/// and the emulation do not fit a complex output, so a rule asking for one is an error naming the
/// triple. A rule keyed on `f32` does not follow a `c32` output (there is no real-to-complex
/// inheritance): the built-in `Effective` runs. The data carries real and imaginary parts, and
/// both parts of the output are compared.
#[test]
fn policies_complex() {
    require_device!();
    let (m, k, n) = (64usize, 96usize, 48usize);
    let c32 = (
        (|z: Complex<f64>| Complex::new(z.re as f32, z.im as f32)) as fn(Complex<f64>) -> Complex<f32>,
        (|z: Complex<f32>| Complex::new(z.re as f64, z.im as f64)) as fn(Complex<f32>) -> Complex<f64>,
    );
    let c64 = (
        (|z: Complex<f64>| z) as fn(Complex<f64>) -> Complex<f64>,
        (|z: Complex<f64>| z) as fn(Complex<f64>) -> Complex<f64>,
    );
    for (policy, name) in [(ComputePolicy::Effective, "effective"), (ComputePolicy::Pedantic, "pedantic")] {
        for forced in drivers(policy == ComputePolicy::Effective || classic_math_mode_served()) {
            let d = device(forced, |f| f.compute_fallback = c32_rule(policy));
            check_complex::<Complex<f32>>(&d, &format!("c32 {name}, {forced:?}"), m, k, n, 1e-5, c32.0, c32.1);
        }
    }
    for (policy, name) in [(ComputePolicy::Effective, "effective"), (ComputePolicy::Pedantic, "pedantic")] {
        for forced in drivers(policy == ComputePolicy::Effective || classic_math_mode_served()) {
            let d = device(forced, |f| f.compute_fallback = c64_rule(policy));
            check_complex::<Complex<f64>>(&d, &format!("c64 {name}, {forced:?}"), m, k, n, 1e-13, c64.0, c64.1);
        }
    }
    // TF32 fits a c32 output across the driver chain (cuBLASLt, cublasGemmEx, classic cublas)
    let to_c32 = |z: f64| Complex::new(z as f32, 0.0f32);
    for forced in drivers(classic_math_mode_served()) {
        let d = device(forced, |f| f.compute_fallback = c32_rule(ComputePolicy::Reduced(Reduction::Tf32)));
        check_complex::<Complex<f32>>(&d, &format!("c32 tf32, {forced:?}"), m, k, n, 1e-2, c32.0, c32.1);
    }
    // the other input down-conversions do not fit a c32 output: the only rule is exhausted
    for reduction in [Reduction::Fp16, Reduction::Bf16] {
        let policy = ComputePolicy::Reduced(reduction);
        let d = device(MatMulDrivers::all(), |f| f.compute_fallback = c32_rule(policy));
        let msg = matmul_err_stored::<Complex<f32>>(&d, to_c32, data(4, 5), data(4, 6));
        assert!(msg.contains("c32 x c32 -> c32") && msg.contains("does not fit"), "{policy}: {msg}");
    }
    // a c64 output does emulate: on the chain (cuBLASLt first) and on the classic typed entry
    let emulated = device(MatMulDrivers::all(), |f| f.compute_fallback = c64_rule(ComputePolicy::Emulated));
    if fixedpoint_served() {
        check_complex::<Complex<f64>>(&emulated, "c64 emulated, chain", m, k, n, 1e-13, c64.0, c64.1);
        let classic = device(MatMulDrivers::CUBLAS, |f| f.compute_fallback = c64_rule(ComputePolicy::Emulated));
        check_complex::<Complex<f64>>(&classic, "c64 emulated, cublas", m, k, n, 1e-13, c64.0, c64.1);
    } else {
        for forced in
            [emulated, device(MatMulDrivers::CUBLAS, |f| f.compute_fallback = c64_rule(ComputePolicy::Emulated))]
        {
            let msg = matmul_err_stored::<Complex<f64>>(&forced, |z| Complex::new(z, 0.0), data(4, 5), data(4, 6));
            assert!(msg.contains("fixed-point"), "{msg}");
        }
    }
    // a rule keyed on f32 does not apply to a c32 output: the built-in Effective runs
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = f32_rule(ComputePolicy::Reduced(Reduction::Tf32)));
    check_complex::<Complex<f32>>(&d, "c32 under an f32 rule, built-in", m, k, n, 1e-5, c32.0, c32.1);
}

/// The half triples on cuBLASLt and `cublasGemmEx`, and through the default chain: `f16 -> f16`
/// in every 16F policy, `f16 -> f32`, `bf16 -> bf16`, `bf16 -> f32` in `Effective` and `Pedantic`.
/// The tolerance is the rounding of the **output** storage (the operands are rounded before the
/// reference is taken).
///
/// A policy the triple cannot serve is an error naming the triple: 16-bit accumulation on a
/// `bf16` output (which has none), and a 32F input down-conversion on half operands with an `f32`
/// output (the rules are keyed by the output, so those operands read the `f32` rules — and
/// `Reduced` serves no half-input triple).
#[test]
fn policies_half() {
    require_device!();
    let (m, k, n) = (80usize, 256usize, 40usize);
    for (policy, name) in [
        (ComputePolicy::Effective, "effective"),
        (ComputePolicy::Pedantic, "pedantic"),
        (ComputePolicy::Reduced(Reduction::Acc16F), "acc16f"),
    ] {
        // Acc16F keeps fewer bits of the sum: measured, then held with a margin
        let tol = if policy == ComputePolicy::Reduced(Reduction::Acc16F) { 5e-3 } else { 1e-2 };
        let set = |f: &mut CudaRuntimeFlags| f.compute_fallback = f16_rule(policy);
        for forced in [MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX, MatMulDrivers::all()] {
            let d = device(forced, set);
            check_rounded::<f16, f16>(
                &d,
                &format!("f16 -> f16 {name}, {forced:?}"),
                m,
                k,
                n,
                tol,
                f16::from_f64,
                f64::from,
                f64::from,
            );
        }
    }
    for (policy, name) in [(ComputePolicy::Effective, "effective"), (ComputePolicy::Pedantic, "pedantic")] {
        let set = |f: &mut CudaRuntimeFlags| f.compute_fallback = f32_rule(policy);
        for forced in [MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX, MatMulDrivers::all()] {
            let d = device(forced, set);
            check_rounded::<f16, f32>(
                &d,
                &format!("f16 -> f32 {name}, {forced:?}"),
                m,
                k,
                n,
                1e-5,
                f16::from_f64,
                f64::from,
                f64::from,
            );
            check_rounded::<bf16, f32>(
                &d,
                &format!("bf16 -> f32 {name}, {forced:?}"),
                m,
                k,
                n,
                1e-5,
                bf16::from_f64,
                f64::from,
                f64::from,
            );
        }
    }
    for (policy, name) in [(ComputePolicy::Effective, "effective"), (ComputePolicy::Pedantic, "pedantic")] {
        let set = |f: &mut CudaRuntimeFlags| f.compute_fallback = bf16_rule(policy);
        for forced in [MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX, MatMulDrivers::all()] {
            let d = device(forced, set);
            check_rounded::<bf16, bf16>(
                &d,
                &format!("bf16 -> bf16 {name}, {forced:?}"),
                m,
                k,
                n,
                1e-2,
                bf16::from_f64,
                f64::from,
                f64::from,
            );
        }
    }
    // 16-bit accumulation on a bf16 output: the triple has none
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = bf16_rule(ComputePolicy::Reduced(Reduction::Acc16F)));
    let msg = matmul_err_stored::<bf16>(&d, bf16::from_f64, data(4, 1), data(4, 2));
    assert!(msg.contains("bf16 x bf16 -> bf16") && msg.contains("does not fit"), "{msg}");
    // a 32F input down-conversion on half operands with an f32 output: no such triple
    let policy = ComputePolicy::Reduced(Reduction::Tf32);
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = f32_rule(policy));
    let msg = matmul_err_f16_to_f32(&d, policy, data(4, 1), data(4, 2));
    assert!(msg.contains("f16 x f16 -> f32") && msg.contains("does not fit"), "{msg}");
}

/// The entries that pass the policy per call: `matmul_with_policy(..).out()`,
/// `matmul_with_policies(..).out()`, `matmul_from_policy` and `matmul_with_output_policy` with
/// their `_f` twins, with `f16` operands into an `f32` output and with `f32` operands, whatever
/// the device flags say. `rt::matmul` and `%` infer the `f16` output from `Mul`.
#[test]
fn tensor_level_policies() {
    require_device!();
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = f32_rule(ComputePolicy::Effective));
    let (m, k, n) = (24usize, 64usize, 12usize);
    let a: Tensor<f16, DeviceCuda, IxD> =
        rt::asarray((data(m * k, 1).into_iter().map(f16::from_f64).collect::<Vec<_>>(), &d)).into_shape([m, k]);
    let mut b: Tensor<f16, DeviceCuda, IxD> =
        rt::asarray((data(k * n, 2).into_iter().map(f16::from_f64).collect::<Vec<_>>(), &d)).into_shape([k, n]);

    let plain: Tensor<f32, DeviceCuda, IxD> = a.matmul_with_policy(&b, ComputePolicy::Pedantic).out::<f32>();
    let with_output: Tensor<f32, DeviceCuda, IxD> = a.matmul_with_policy(&b, ComputePolicy::Pedantic).out::<f32>();
    let mut c: Tensor<f32, DeviceCuda, IxD> = rt::full(([m * n], 2.0f32, &d)).into_shape([m, n]);
    c.matmul_from_policy(&a, &b, 1.0, 0.0, ComputePolicy::Pedantic);
    let mut scaled: Tensor<f32, DeviceCuda, IxD> = rt::full(([m * n], 2.0f32, &d)).into_shape([m, n]);
    scaled.matmul_from_policy(&a, &b, 3.0, 0.5, ComputePolicy::Pedantic);
    let read = |t: &Tensor<f32, DeviceCuda, IxD>| -> Vec<f32> {
        DeviceToCpuAPI::<f32>::to_cpu_vec(t.to_contig(RowMajor).storage()).rstsr_unwrap()
    };
    let (p, o, s) = (read(&plain), read(&c), read(&scaled));
    assert_eq!(p, read(&with_output), "matmul_with_policy");
    assert_eq!(p, o, "matmul_from_policy");
    for (x, y) in p.iter().zip(&s) {
        assert!((3.0 * x + 1.0 - y).abs() <= 1e-5 * (1.0 + (3.0 * x).abs()), "matmul_from_policy with alpha, beta");
    }
    // the `_f` twins return the error, and `matmul_with_policy` takes any tensor argument as its
    // siblings do (a mutable handle here)
    let mut w: Tensor<f32, DeviceCuda, IxD> = rt::full(([m * n], 2.0f32, &d)).into_shape([m, n]);
    a.matmul_with_output_policy_f(&b, &mut w.view_mut(), ComputePolicy::Pedantic).rstsr_unwrap();
    assert_eq!(p, read(&w), "matmul_with_output_policy_f");
    let mut z: Tensor<f32, DeviceCuda, IxD> = rt::full(([m * n], 2.0f32, &d)).into_shape([m, n]);
    z.matmul_from_policy_f(&a, &b, 3.0, 0.5, ComputePolicy::Pedantic).rstsr_unwrap();
    for (x, y) in p.iter().zip(read(&z)) {
        assert!((3.0 * x + 1.0 - y).abs() <= 1e-5 * (1.0 + (3.0 * x).abs()), "matmul_from_policy_f with alpha, beta");
    }
    let through: Tensor<f32, DeviceCuda, IxD> =
        a.matmul_with_policy(&b.i_mut(s![.., ..]), ComputePolicy::Pedantic).out::<f32>();
    assert_eq!(p, read(&through), "matmul_with_policy through a mutable handle");
    // `c` is `[m, n]` while `b @ b` would be `[k, n] @ [k, n]`: an `Err`, not a panic
    assert!(c.matmul_from_policy_f(&b, &b, 1.0, 0.0, ComputePolicy::Pedantic).is_err(), "k-dim mismatch is an Err");
    // f32 operands: the policy given, not the flags'
    let a32: Tensor<f32, DeviceCuda, IxD> =
        rt::asarray((data(m * k, 3).into_iter().map(|x| x as f32).collect::<Vec<_>>(), &d)).into_shape([m, k]);
    let b32: Tensor<f32, DeviceCuda, IxD> =
        rt::asarray((data(k * n, 4).into_iter().map(|x| x as f32).collect::<Vec<_>>(), &d)).into_shape([k, n]);
    let pedantic: Tensor<f32, DeviceCuda, IxD> = a32.matmul_with_policy(&b32, ComputePolicy::Pedantic).out();
    let fast: Tensor<f32, DeviceCuda, IxD> =
        a32.matmul_with_policy(&b32, ComputePolicy::Reduced(Reduction::Tf32)).out();
    assert_ne!(read(&pedantic), read(&fast), "the policy of the call is the one run");

    // a per-call list is tried in order, skipping a rule that does not fit (the emulation serves
    // no f16 -> f32 triple, so the pedantic rule behind it runs)
    let listed: Tensor<f32, DeviceCuda, IxD> =
        a.matmul_with_policies(&b, [ComputePolicy::Emulated, ComputePolicy::Pedantic]).out::<f32>();
    assert_eq!(p, read(&listed), "matmul_with_policies advances past a rule that does not fit");
    // an exhausted per-call list is an error naming the triple
    let only_reduced = [ComputeMode::reduced(Reduction::Tf32)];
    let err = matmul_err_f16_to_f32_list(&d, &only_reduced, data(4, 1), data(4, 2));
    assert!(err.contains("f16 x f16 -> f32") && err.contains("does not fit"), "{err}");

    // operands of different dtypes need no policy entry: `matmul_from` has no `Mul` bound, and
    // the chain takes the mixed triple (on the naive driver: the reference is the `f32` product)
    let b64: Tensor<f64, DeviceCuda, IxD> =
        rt::asarray((data(k * n, 2).into_iter().map(|x| x as f32 as f64).collect::<Vec<_>>(), &d)).into_shape([k, n]);
    let a32h: Tensor<f32, DeviceCuda, IxD> =
        rt::asarray((data(m * k, 1).into_iter().map(|x| x as f32).collect::<Vec<_>>(), &d)).into_shape([m, k]);
    let mut mixed: Tensor<f64, DeviceCuda, IxD> = rt::full(([m * n], f64::NAN, &d)).into_shape([m, n]);
    mixed.matmul_from(&a32h, &b64, 1.0, 0.0);
    let mixed = DeviceToCpuAPI::<f64>::to_cpu_vec(mixed.to_contig(RowMajor).storage()).rstsr_unwrap();
    assert!(mixed.iter().all(|x| x.is_finite()), "f32 @ f64 -> f64 on the chain");

    // `rt::matmul` and `%` give the `f16` output
    let h: Tensor<f16, DeviceCuda, IxD> = rt::matmul(&a, &b);
    let op: Tensor<f16, DeviceCuda, IxD> = &a % &b;
    let host = |t: &Tensor<f16, DeviceCuda, IxD>| -> Vec<f16> {
        DeviceToCpuAPI::<f16>::to_cpu_vec(t.to_contig(RowMajor).storage()).rstsr_unwrap()
    };
    assert_eq!(host(&h), host(&op));
    let (hp, hh) = (read(&plain), host(&h));
    for (x, y) in hp.iter().zip(hh) {
        assert!((x - f32::from(y)).abs() <= 1e-2 * (1.0 + x.abs()), "f16 output against the f32 output");
    }
}

/// The argument shapes of the layout matrix: a plain product, the inner dot, the symmetric
/// product `a @ a.t()`, a strided batch, a transposed right operand broadcast against the batch
/// of `a`, a transposed left operand, a broadcast batch of `a` against a batched `b`, and a
/// stepped (strided) `a`. `mk(data(seed, count), shape)` makes a
/// tensor and `sh(batch, [m, k])` places the batch axis as the default order has it (leading
/// under row-major, trailing under column-major), so the same cases are built on the CPU (`f64`
/// of the rounded values) and on the device (the storage type), each in its own order.
macro_rules! shape_cases {
    ($mk:expr, $sh:expr, $data:expr, $m:expr, $k:expr, $n:expr, $p:expr) => {{
        let (m, k, n, p) = ($m, $k, $n, $p);
        let a = $mk($data(7, p * m * k), $sh(p, [m, k]));
        let b = $mk($data(8, p * k * n), $sh(p, [k, n]));
        let c2 = $mk($data(9, n * k), $sh(1, [n, k]));
        let a2 = $mk($data(10, m * k), $sh(1, [m, k]));
        let at = $mk($data(11, k * m), $sh(1, [k, m]));
        let stepped0 = $mk($data(12, 4 * m * k), $sh(1, [2 * m, 2 * k]));
        let stepped = stepped0.i(s![slice!(None, None, 2), slice!(None, None, 2)]);
        // the inner dot is the chain's second special form; the symmetric form runs on real views
        // in `syrk_views` (test_matmul_forms) — a transposed **copy** like this row is a
        // look-alike with different buffers, which the gemm chain serves
        let dot = $mk($data(16, k), vec![k]);
        let square = $mk($data(17, m * k), $sh(1, [m, k]));
        vec![
            ("plain", $mk($data(13, m * k), $sh(1, [m, k])), $mk($data(14, k * n), $sh(1, [k, n]))),
            ("inner dot", dot.clone(), dot.clone()),
            ("transposed copy (a syrk look-alike)", square.clone(), square.t().to_owned()),
            ("batched", a.clone(), b.clone()),
            ("transposed b, broadcast", a.clone(), c2.t().to_owned()),
            ("transposed a", at.t().to_owned(), b.clone()),
            ("a broadcast over the batch", a2.clone(), b.clone()),
            ("stepped a", stepped.to_owned(), $mk($data(15, k * n), $sh(1, [k, n]))),
        ]
    }};
}

/// `[batch, dims]` under row-major, `[dims, batch]` under column-major (a unit batch is dropped).
fn sh(order: FlagOrder, batch: usize, dims: [usize; 2]) -> Vec<usize> {
    let mut out = Vec::new();
    if batch > 1 && order == RowMajor {
        out.push(batch);
    }
    out.extend_from_slice(&dims);
    if batch > 1 && order == ColMajor {
        out.push(batch);
    }
    out
}

/// Every serving cuBLAS driver alone, the naive kernel (the on-device oracle) and the chain, for
/// `to_s` operands stored as `S` and the output `C`, in both default orders.
#[allow(clippy::too_many_arguments)]
fn matrix<S, C>(what: &str, cublas_classic: bool, to_s: fn(f64) -> S, of_s: fn(S) -> f64, of_c: fn(C) -> f64, tol: f64)
where
    S: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero,
    C: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero + num::One,
{
    let (m, k, n, p) = (12usize, 32usize, 8usize, 3usize);
    let rounded = |seed: u64, cnt: usize| -> Vec<f64> { data(cnt, seed).into_iter().map(to_s).map(of_s).collect() };
    let stored = |seed: u64, cnt: usize| -> Vec<S> { data(cnt, seed).into_iter().map(to_s).collect() };

    let mut drivers = vec![MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX];
    if cublas_classic {
        drivers.push(MatMulDrivers::CUBLAS);
    }
    drivers.extend([MatMulDrivers::NAIVE, MatMulDrivers::all()]);
    for order in [RowMajor, ColMajor] {
        let mut dcpu = DeviceCpuSerial::default();
        dcpu.set_default_order(order);
        let cpu = |v: Vec<f64>, s: Vec<usize>| -> Cpu<f64> { rt::asarray((v, &dcpu)).into_shape(s) };
        let cases = shape_cases!(cpu, |b: usize, d: [usize; 2]| sh(order, b, d), rounded, m, k, n, p);
        for forced in &drivers {
            let mut flags = CudaRuntimeFlags::default();
            flags.matmul_drivers = *forced;
            let mut d = DeviceCuda::new(0).with_flags(flags);
            d.set_default_order(order);
            let on_device = shape_cases!(
                |v: Vec<S>, s: Vec<usize>| rt::asarray((v, &d)).into_shape(s),
                |b: usize, dims: [usize; 2]| sh(order, b, dims),
                stored,
                m,
                k,
                n,
                p
            );
            for ((shape, a, b), (_, ag, bg)) in cases.iter().zip(&on_device) {
                let want = rt::matmul(a, b);
                let c_shape = want.shape().to_vec();
                let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
                let mut c: Tensor<C, DeviceCuda, IxD> = rt::full((c_shape, C::one(), &d));
                ag.matmul_with_output::<S, C, IxD, IxD>(bg, &mut c.view_mut());
                let got: Vec<f64> = DeviceToCpuAPI::<C>::to_cpu_vec(c.to_contig(RowMajor).storage())
                    .rstsr_unwrap()
                    .into_iter()
                    .map(of_c)
                    .collect();
                let err = rel_err(&got, &want);
                assert!(err <= tol, "{what} {shape}, {order:?}, {forced:?}: max rel err {err:.3e} > {tol:.1e}");
            }
        }
    }
    eprintln!("  [{what}] 6 shapes x 2 orders x {} driver settings within {tol:.1e}", drivers.len());
}

/// The layout matrix over the real and half type triples (the complex triples run in
/// `complex_matrix`, whose data carries imaginary parts: a conjugation error is invisible on
/// real-only data). Tolerance per `(triple, mode)` here means the output rounding (all in the
/// `Default` mode), the same numbers as `modes_half`.
#[test]
fn triple_layout_matrix() {
    require_device!();
    matrix::<f32, f32>("f32 -> f32", true, |x| x as f32, f64::from, f64::from, 1e-5);
    matrix::<f64, f64>("f64 -> f64", true, |x| x, |x| x, |x| x, 1e-13);
    matrix::<f16, f16>("f16 -> f16", false, f16::from_f64, f64::from, f64::from, 1e-2);
    matrix::<f16, f32>("f16 -> f32", false, f16::from_f64, f64::from, f64::from, 1e-5);
    matrix::<bf16, bf16>("bf16 -> bf16", false, bf16::from_f64, f64::from, f64::from, 1e-2);
    matrix::<bf16, f32>("bf16 -> f32", false, bf16::from_f64, f64::from, f64::from, 1e-5);
}

/// The complex layout matrix: the same shapes and driver settings as `matrix`, with real and
/// imaginary parts in the data and **both parts of the output** compared with the CPU complex
/// product of the same operands. A conjugation error (`OP_C` instead of `OP_T`) would pass the
/// real-only rows of `matrix`, so the complex triples live here instead.
fn complex_matrix<S>(what: &str, tol: f64, narrow: fn(Complex<f64>) -> S, widen: fn(S) -> Complex<f64>)
where
    S: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero + num::One,
{
    let (m, k, n, p) = (12usize, 32usize, 8usize, 3usize);
    let parts = |seed: u64, cnt: usize| -> Vec<Complex<f64>> {
        let (re, im) = (data(cnt, seed), data(cnt, seed + 9));
        re.into_iter().zip(im).map(|(re, im)| Complex::new(re, im)).collect()
    };
    let stored = |seed: u64, cnt: usize| -> Vec<S> { parts(seed, cnt).into_iter().map(narrow).collect() };
    let rounded =
        |seed: u64, cnt: usize| -> Vec<Complex<f64>> { parts(seed, cnt).into_iter().map(narrow).map(widen).collect() };
    let mut drivers =
        vec![MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX, MatMulDrivers::CUBLAS, MatMulDrivers::NAIVE];
    drivers.push(MatMulDrivers::all());
    for order in [RowMajor, ColMajor] {
        let mut dcpu = DeviceCpuSerial::default();
        dcpu.set_default_order(order);
        let cpu = |v: Vec<Complex<f64>>, s: Vec<usize>| -> Cpu<Complex<f64>> { rt::asarray((v, &dcpu)).into_shape(s) };
        let cases = shape_cases!(cpu, |b: usize, d: [usize; 2]| sh(order, b, d), rounded, m, k, n, p);
        for forced in &drivers {
            let mut flags = CudaRuntimeFlags::default();
            flags.matmul_drivers = *forced;
            let mut d = DeviceCuda::new(0).with_flags(flags);
            d.set_default_order(order);
            let on_device = shape_cases!(
                |v: Vec<S>, s: Vec<usize>| rt::asarray((v, &d)).into_shape(s),
                |b: usize, dims: [usize; 2]| sh(order, b, dims),
                stored,
                m,
                k,
                n,
                p
            );
            for ((shape, a, b), (_, ag, bg)) in cases.iter().zip(&on_device) {
                let want = rt::matmul(a, b);
                let c_shape = want.shape().to_vec();
                let want: Vec<Complex<f64>> =
                    DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
                let mut c: Tensor<S, DeviceCuda, IxD> = rt::full((c_shape, S::one(), &d));
                ag.matmul_with_output::<S, S, IxD, IxD>(bg, &mut c.view_mut());
                let got: Vec<Complex<f64>> = DeviceToCpuAPI::<S>::to_cpu_vec(c.to_contig(RowMajor).storage())
                    .rstsr_unwrap()
                    .into_iter()
                    .map(widen)
                    .collect();
                let err = |pick: fn(&Complex<f64>) -> f64| {
                    rel_err(&got.iter().map(pick).collect::<Vec<_>>(), &want.iter().map(pick).collect::<Vec<_>>())
                };
                let (err_re, err_im) = (err(|z| z.re), err(|z| z.im));
                assert!(
                    err_re <= tol && err_im <= tol,
                    "{what} {shape}, {order:?}, {forced:?}: max rel err re {err_re:.3e}, im {err_im:.3e} > {tol:.1e}"
                );
            }
        }
    }
    eprintln!("  [{what}] 8 shapes x 2 orders x {} driver settings within {tol:.1e}", drivers.len());
}

#[test]
fn complex_layout_matrix() {
    require_device!();
    complex_matrix::<Complex<f32>>(
        "c32 -> c32",
        1e-5,
        |z| Complex::new(z.re as f32, z.im as f32),
        |z| Complex::new(z.re as f64, z.im as f64),
    );
    complex_matrix::<Complex<f64>>("c64 -> c64", 1e-13, |z| z, |z| z);
}

/// The inner dot `[k] @ [k] -> []`: a `1 x k @ k x 1` GEMM on the chain. Every serving driver
/// alone, the naive kernel and the chain, both orders, contiguous and stepped vectors, a fresh
/// output and the `alpha`/`beta` path into a caller's rank-0 output.
#[allow(clippy::too_many_arguments)]
fn dot_matrix<S>(what: &str, classic: bool, to_s: fn(f64) -> S, close: fn(S, S) -> bool)
where
    S: CudaDType + Copy + Clone + Send + Sync + 'static + num::Zero + num::One,
{
    let k = 40usize;
    let mut drivers = vec![MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX];
    if classic {
        drivers.push(MatMulDrivers::CUBLAS);
    }
    drivers.extend([MatMulDrivers::NAIVE, MatMulDrivers::all()]);
    for order in [RowMajor, ColMajor] {
        let mut dcpu = DeviceCpuSerial::default();
        dcpu.set_default_order(order);
        for forced in &drivers {
            let mut flags = CudaRuntimeFlags::default();
            flags.matmul_drivers = *forced;
            let mut d = DeviceCuda::new(0).with_flags(flags);
            d.set_default_order(order);
            for stepped in [false, true] {
                // the stepped pair reads every 2nd of `wa` against every 3rd of `wb`
                let (na, nb) = if stepped { (2 * k, 3 * k) } else { (k, k) };
                let (va, vb) = (data(na, 7), data(nb, 8));
                let cpu = |v: Vec<f64>| -> Cpu<f64> {
                    let n = v.len();
                    rt::asarray((v, &dcpu)).into_shape([n])
                };
                let dev = |v: Vec<f64>| -> Tensor<S, DeviceCuda, IxD> {
                    let n = v.len();
                    rt::asarray((v.into_iter().map(to_s).collect::<Vec<S>>(), &d)).into_shape([n])
                };
                let (a_cpu, b_cpu) = if stepped {
                    (
                        cpu(va.clone()).i(s![slice!(None, None, 2)]).to_owned(),
                        cpu(vb.clone()).i(s![slice!(None, None, 3)]).to_owned(),
                    )
                } else {
                    (cpu(va.clone()), cpu(vb.clone()))
                };
                let (a, b) = if stepped {
                    (
                        dev(va.clone()).i(s![slice!(None, None, 2)]).to_owned(),
                        dev(vb.clone()).i(s![slice!(None, None, 3)]).to_owned(),
                    )
                } else {
                    (dev(va.clone()), dev(vb.clone()))
                };
                let ctx = format!("{what}, {order:?}, {forced:?}, stepped = {stepped}");
                let host = |t: &Tensor<S, DeviceCuda, IxD>| -> S { t.to_scalar() };
                let host64 = |t: &Cpu<f64>| -> f64 { t.to_scalar() };

                let got = rt::matmul(&a, &b);
                assert!(got.shape().is_empty(), "a rank-0 output: {ctx}");
                let want = host64(&rt::matmul(&a_cpu, &b_cpu));
                assert!(close(host(&got), to_s(want)), "{ctx}: fresh dot vs {want}");

                let fill = to_s(0.5);
                let mut c = rt::full(([], fill, &d));
                let mut c_cpu = rt::full(([], 0.5f64, &dcpu));
                rt::matmul_from(&mut c, &a, &b, to_s(2.0), to_s(3.0));
                rt::matmul_from(&mut c_cpu, &a_cpu, &b_cpu, 2.0f64, 3.0f64);
                let want = host64(&c_cpu);
                assert!(close(host(&c), to_s(want)), "{ctx}: 2 * dot + 3 * c vs {want}");
            }
        }
    }
}

/// The inner dot for the real types the cuBLAS drivers serve (the complex dots run in
/// `complex_layout_matrix`, whose data carries imaginary parts).
#[test]
fn inner_dot() {
    require_device!();
    dot_matrix::<f32>("f32", true, |x| x as f32, |a, b| (a - b).abs() <= 1e-5 * (1.0 + b.abs()));
    dot_matrix::<f64>("f64", true, |x| x, |a, b| (a - b).abs() <= 1e-13 * (1.0 + b.abs()));
}

/// The degenerate inner dots, on every cuBLAS driver set: `[0] @ [0]` is exactly `0.0` — the
/// lifted `1 x 0` operand declares `ld = 1`, which cuBLAS accepts (`ld = 0` was an
/// `INVALID_VALUE` from `cublasGemmEx` and the classic entries) — and `[3] @ [3]` is exact.
#[test]
fn degenerate_dots() {
    require_device!();
    let dcpu = DeviceCpuSerial::default();
    for drivers in [MatMulDrivers::all(), MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX, MatMulDrivers::CUBLAS] {
        let d = device(drivers, |_| {});
        for (k, val) in [(0usize, 0.0f64), (1, 3.0)] {
            let cpu: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((vec![val; k], &dcpu)).into_shape([k]);
            let g = cpu.to_device(&d);
            let got = rt::matmul(&g, g.t());
            let got = DeviceToCpuAPI::<f64>::to_cpu_vec(got.to_contig(RowMajor).storage()).rstsr_unwrap();
            let want = val * val * k as f64;
            assert!(got.len() == 1 && got[0] == want, "{drivers:?}, k = {k}: got {got:?}, want {want}");
        }
    }
}
/// An operand broadcast along a matmul axis (a zero stride with extent over 1): the cuBLAS
/// drivers have no expression for it (forced alone, an error), and the chain serves it through
/// the tiled or naive driver, with the broadcast repeated. The symmetric form on such an operand
/// is declined by the form and served by the chain as well.
#[test]
fn broadcast_along_matmul_axis() {
    require_device!();
    let (m, k, n) = (5usize, 4usize, 3usize);
    // (base shape, broadcast shape, whether the left operand is the broadcast one)
    let cases: [(&str, [usize; 2], [usize; 2], bool); 4] = [
        ("b broadcast along k", [1, n], [k, n], false),
        ("b broadcast along n", [k, 1], [k, n], false),
        ("a broadcast along m", [1, k], [m, k], true),
        ("a broadcast along k", [m, 1], [m, k], true),
    ];
    for order in [RowMajor, ColMajor] {
        let mut dcpu = DeviceCpuSerial::default();
        dcpu.set_default_order(order);
        let mut d = DeviceCuda::new(0);
        d.set_default_order(order);
        let av = data(m * k, 1);
        let bv = data(k * n, 2);
        let a_cpu = rt::asarray((av.clone(), &dcpu)).into_shape([m, k]);
        let b_cpu = rt::asarray((bv.clone(), &dcpu)).into_shape([k, n]);
        let a_dev = rt::asarray((av.clone(), &d)).into_shape([m, k]);
        let b_dev = rt::asarray((bv.clone(), &d)).into_shape([k, n]);
        for (what, base, full, left) in cases {
            // the reference multiplies materialized operands: a broadcast view's own product is
            // no oracle here, the same zero stride that breaks cuBLAS may break the oracle
            let cnt = base[0] * base[1];
            let base_v = if left { &av[..cnt] } else { &bv[..cnt] }.to_vec();
            let base_cpu = rt::asarray((base_v.clone(), &dcpu)).into_shape(base.to_vec());
            let full_cpu = base_cpu.broadcast_to(full.to_vec()).to_owned();
            let want = if left { rt::matmul(&full_cpu, &b_cpu) } else { rt::matmul(&a_cpu, &full_cpu) };
            let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
            // the chain on the broadcast operands
            let base_dev = rt::asarray((base_v.clone(), &d)).into_shape(base.to_vec());
            let got = if left {
                rt::matmul(base_dev.broadcast_to(full.to_vec()), b_dev.clone())
            } else {
                rt::matmul(a_dev.clone(), base_dev.broadcast_to(full.to_vec()))
            };
            let got = DeviceToCpuAPI::<f64>::to_cpu_vec(got.to_contig(RowMajor).storage()).rstsr_unwrap();
            let err = rel_err(&got, &want);
            assert!(err <= 1e-12, "{what}, {order:?}: max rel err {err:.3e} > 1e-12");
            // a cuBLAS driver forced alone refuses instead of reading a wrong leading dimension
            let mut forced = device(MatMulDrivers::CUBLAS, |_| {});
            forced.set_default_order(order);
            let base = rt::asarray((base_v.clone(), &forced)).into_shape(base.to_vec());
            let a_forced = rt::asarray((av.clone(), &forced)).into_shape([m, k]);
            let b_forced = rt::asarray((bv.clone(), &forced)).into_shape([k, n]);
            let (fa, fb) = if left {
                (base.broadcast_to(full.to_vec()), b_forced.view())
            } else {
                (a_forced.view(), base.broadcast_to(full.to_vec()))
            };
            match rt::matmul_f(fa, fb) {
                Ok(_) => panic!("{what}, {order:?}: the classic driver should have refused"),
                Err(e) => {
                    let msg = format!("{e:?}");
                    assert!(
                        msg.contains("no route can serve") && msg.contains("f64 x f64 -> f64"),
                        "{what}, {order:?}: {msg}"
                    );
                },
            }
        }
        // the symmetric form on a broadcast operand: declined by the form, served by the chain
        let n2 = 8usize;
        let col_v = data(n2, 3);
        let col_cpu = rt::asarray((col_v.clone(), &dcpu)).into_shape([n2, 1]);
        let full_cpu = col_cpu.broadcast_to(vec![n2, n2]).to_owned();
        let want = rt::matmul(&full_cpu, full_cpu.t());
        let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
        let col_base = rt::asarray((col_v, &d)).into_shape([n2, 1]);
        let col_dev = col_base.broadcast_to(vec![n2, n2]);
        let got = rt::matmul(&col_dev, col_dev.t());
        let got = DeviceToCpuAPI::<f64>::to_cpu_vec(got.to_contig(RowMajor).storage()).rstsr_unwrap();
        let err = rel_err(&got, &want);
        assert!(err <= 1e-12, "syrk of a broadcast operand, {order:?}: max rel err {err:.3e} > 1e-12");
    }
}

/// In-place matmul with the output re-tagged onto another stream: the host read-back must see
/// every update, i.e. the product is ordered behind the output buffer's allocation stream
/// before the read (`order_output` after the enqueue, not before it).
#[test]
fn inplace_cross_stream_is_ordered() {
    require_device!();
    use rstsr_cuda::stream::CudaStreamObj;
    use std::sync::Arc;
    // the same-stream control: the accumulation is exact
    let (n, iters) = (256usize, 2usize);
    let d = DeviceCuda::new(0);
    let a = rt::asarray((vec![1.0f64; n * n], &d)).into_shape([n, n]);
    let b = rt::asarray((vec![1.0f64; n * n], &d)).into_shape([n, n]);
    let mut c = rt::asarray((vec![0.0f64; n * n], &d)).into_shape([n, n]);
    for i in 1..=iters {
        rt::matmul_from(&mut c, &a, &b, 1.0, 1.0);
        let got = DeviceToCpuAPI::<f64>::to_cpu_vec(c.to_contig(RowMajor).storage()).rstsr_unwrap();
        let want = (i * n) as f64;
        assert!(got.iter().all(|&x| x == want), "same stream, iteration {i}: {:?}", &got[..4]);
    }
    // the cross-stream case: the output allocated on the default stream, then re-tagged
    let d1 = DeviceCuda::new(0);
    let s2 = d1.ordinal_obj().context().new_stream().unwrap();
    let mut d2 = d1.clone();
    d2.set_stream(Arc::new(CudaStreamObj::wrap(d1.ordinal(), s2)));
    let (n, iters) = (1024usize, 4usize);
    let a = rt::asarray((vec![1.0f64; n * n], &d2)).into_shape([n, n]);
    let b = rt::asarray((vec![1.0f64; n * n], &d2)).into_shape([n, n]);
    let c = rt::asarray((vec![0.0f64; n * n], &d1)).into_shape([n, n]);
    let mut c = c.into_device(&d2);
    for i in 1..=iters {
        rt::matmul_from(&mut c, &a, &b, 1.0, 1.0);
        let got = DeviceToCpuAPI::<f64>::to_cpu_vec(c.to_contig(RowMajor).storage()).rstsr_unwrap();
        let want = (i * n) as f64;
        assert!(got.iter().all(|&x| x == want), "cross stream, iteration {i}: {:?}", &got[..4]);
    }
}

/// The one-line debug text of a call error.
fn error_text(e: impl core::fmt::Debug) -> String {
    format!("{e:?}").chars().filter(|&c| c != '\n').collect()
}

/// The tolerance of a correct product for one matrix cell, or `None` when the single rule of the
/// cell must be refused.
fn expected_tolerance(output: OutputType, policy: ComputePolicy, bf16x9: bool) -> Option<f64> {
    use ComputePolicy::*;
    match policy {
        Effective | Pedantic => Some(match output {
            OutputType::F32 | OutputType::C32 => 1e-5,
            OutputType::F64 | OutputType::C64 => 1e-13,
            OutputType::F16 | OutputType::BF16 => 2e-2,
            _ => unreachable!("the matrix covers every output type"),
        }),
        // the vendor may replace the arithmetic with accuracy-preserving emulation
        Performant => Some(match output {
            OutputType::F32 | OutputType::C32 => 1e-3,
            OutputType::F64 | OutputType::C64 => 1e-9,
            OutputType::F16 | OutputType::BF16 => 2e-2,
            _ => unreachable!("the matrix covers every output type"),
        }),
        Reduced(Reduction::Tf32) => matches!(output, OutputType::F32 | OutputType::C32).then_some(1e-2),
        Reduced(Reduction::Fp16) => (output == OutputType::F32).then_some(1e-2),
        Reduced(Reduction::Bf16) => (output == OutputType::F32).then_some(5e-2),
        Reduced(Reduction::Acc16F) => (output == OutputType::F16).then_some(5e-3),
        Emulated => match output {
            OutputType::F64 | OutputType::C64 => Some(1e-9),
            OutputType::F32 if bf16x9 => Some(1e-3),
            _ => None,
        },
        _ => None,
    }
}

/// A cell whose operands and output are the real scalar `$t`: the product is compared with the CPU
/// `f64` product of the same rounded operands.
macro_rules! matrix_real_cell {
    ($d:expr, $m:expr, $k:expr, $n:expr, $tol:expr, $out:expr, $t:ty, $to:expr, $of:expr) => {{
        let (m, k, n, tol, out) = ($m, $k, $n, $tol, $out);
        let dcpu = DeviceCpuSerial::default();
        let av: Vec<$t> = data(m * k, 1).into_iter().map($to).collect();
        let bv: Vec<$t> = data(k * n, 2).into_iter().map($to).collect();
        let a64: Cpu<f64> = rt::asarray((av.iter().map(|&x| $of(x)).collect::<Vec<f64>>(), &dcpu)).into_shape([m, k]);
        let b64: Cpu<f64> = rt::asarray((bv.iter().map(|&x| $of(x)).collect::<Vec<f64>>(), &dcpu)).into_shape([k, n]);
        let want = rt::matmul(&a64, &b64);
        let want: Vec<f64> = want.to_contig(RowMajor).into_shape([m * n]).to_vec();
        let a: Tensor<$t, DeviceCuda, IxD> = rt::asarray((av, $d)).into_shape([m, k]);
        let b: Tensor<$t, DeviceCuda, IxD> = rt::asarray((bv, $d)).into_shape([k, n]);
        match rt::matmul_f(&a, &b) {
            Err(e) => Err(error_text(e)),
            Ok(c) => {
                let got: Vec<f64> = c.to_contig(RowMajor).into_shape([m * n]).to_vec().into_iter().map($of).collect();
                let err = rel_err(&got, &want);
                assert!(err <= tol, "{out}: max rel err {err:.3e} > {tol:.1e}");
                Ok(())
            },
        }
    }};
}

/// A cell whose operands and output are the complex scalar `$t`: both parts are compared with the
/// CPU complex `f64` product of the same rounded operands.
macro_rules! matrix_complex_cell {
    ($d:expr, $m:expr, $k:expr, $n:expr, $tol:expr, $out:expr, $t:ty, $to:expr, $of:expr) => {{
        let (m, k, n, tol, out) = ($m, $k, $n, $tol, $out);
        let dcpu = DeviceCpuSerial::default();
        let parts = |seed: u64, cnt: usize| -> Vec<Complex<f64>> {
            let (re, im) = (data(cnt, seed), data(cnt, seed + 9));
            re.into_iter().zip(im).map(|(re, im)| Complex::new(re, im)).collect()
        };
        let av: Vec<$t> = parts(1, m * k).into_iter().map($to).collect();
        let bv: Vec<$t> = parts(2, k * n).into_iter().map($to).collect();
        let a64: Cpu<Complex<f64>> =
            rt::asarray((av.iter().map(|&z| $of(z)).collect::<Vec<Complex<f64>>>(), &dcpu)).into_shape([m, k]);
        let b64: Cpu<Complex<f64>> =
            rt::asarray((bv.iter().map(|&z| $of(z)).collect::<Vec<Complex<f64>>>(), &dcpu)).into_shape([k, n]);
        let want = rt::matmul(&a64, &b64);
        let want: Vec<Complex<f64>> = want.to_contig(RowMajor).into_shape([m * n]).to_vec();
        let a: Tensor<$t, DeviceCuda, IxD> = rt::asarray((av, $d)).into_shape([m, k]);
        let b: Tensor<$t, DeviceCuda, IxD> = rt::asarray((bv, $d)).into_shape([k, n]);
        match rt::matmul_f(&a, &b) {
            Err(e) => Err(error_text(e)),
            Ok(c) => {
                let got: Vec<Complex<f64>> =
                    c.to_contig(RowMajor).into_shape([m * n]).to_vec().into_iter().map($of).collect();
                let pick = |v: &[Complex<f64>], f: fn(&Complex<f64>) -> f64| v.iter().map(f).collect::<Vec<_>>();
                let (er, ei) = (
                    rel_err(&pick(&got, |z| z.re), &pick(&want, |z| z.re)),
                    rel_err(&pick(&got, |z| z.im), &pick(&want, |z| z.im)),
                );
                assert!(er <= tol && ei <= tol, "{out}: max rel err re {er:.3e}, im {ei:.3e} > {tol:.1e}");
                Ok(())
            },
        }
    }};
}

/// One matrix cell: `Ok(())` when the product is within `tol`, `Err(text)` when the call failed.
fn matrix_cell(
    output: OutputType,
    d: &DeviceCuda,
    m: usize,
    k: usize,
    n: usize,
    tol: f64,
) -> core::result::Result<(), String> {
    match output {
        OutputType::F32 => matrix_real_cell!(d, m, k, n, tol, output, f32, |x: f64| x as f32, f64::from),
        OutputType::F64 => matrix_real_cell!(d, m, k, n, tol, output, f64, |x: f64| x, |x: f64| x),
        OutputType::C32 => matrix_complex_cell!(
            d,
            m,
            k,
            n,
            tol,
            output,
            Complex<f32>,
            |z: Complex<f64>| Complex::new(z.re as f32, z.im as f32),
            |z: Complex<f32>| Complex::new(z.re as f64, z.im as f64)
        ),
        OutputType::C64 => {
            matrix_complex_cell!(d, m, k, n, tol, output, Complex<f64>, |z: Complex<f64>| z, |z: Complex<f64>| z)
        },
        OutputType::F16 => matrix_real_cell!(d, m, k, n, tol, output, f16, f16::from_f64, f64::from),
        OutputType::BF16 => matrix_real_cell!(d, m, k, n, tol, output, bf16, bf16::from_f64, f64::from),
        _ => unreachable!("the matrix covers every output type"),
    }
}

/// The complete policy × output-type matrix, each cell a single-rule `compute_fallback`: the table
/// states up front whether the cell is a product within a tolerance or a refusal naming the triple.
///
/// `Effective`, `Pedantic` and `Performant` serve every output type. The input down-conversions
/// serve `f32` only; 16-bit accumulation serves `f16` only; emulation serves `f64` and `c64`, and
/// `f32` on BF16x9 hardware (compute capability 10.0 or 10.3).
#[test]
fn policy_output_type_matrix() {
    require_device!();
    let probe = device(MatMulDrivers::all(), |_| {});
    let (major, minor) = probe.compute_capability();
    let bf16x9 = (major, minor) == (10, 0) || (major, minor) == (10, 3);
    eprintln!("  [policy matrix] compute capability {major}.{minor}, BF16x9 {bf16x9}");
    let (m, k, n) = (64usize, 96usize, 48usize);
    let policies = [
        ComputePolicy::Effective,
        ComputePolicy::Performant,
        ComputePolicy::Pedantic,
        ComputePolicy::Reduced(Reduction::Tf32),
        ComputePolicy::Reduced(Reduction::Fp16),
        ComputePolicy::Reduced(Reduction::Bf16),
        ComputePolicy::Reduced(Reduction::Acc16F),
        ComputePolicy::Emulated,
    ];
    for output in OutputType::ALL {
        let triple = format!("{0} x {0} -> {0}", output.name());
        for policy in policies {
            let d = device(MatMulDrivers::all(), |f| f.compute_fallback = ComputeRule::for_types([output], policy));
            let expected = expected_tolerance(output, policy, bf16x9);
            let outcome = matrix_cell(output, &d, m, k, n, expected.unwrap_or(1.0));
            match expected {
                Some(tol) => {
                    if let Err(msg) = outcome {
                        panic!("{triple} {policy}: expected a product within {tol:.1e}, got {msg}");
                    }
                    eprintln!("  [{triple} {policy}] product within {tol:.1e}");
                },
                None => {
                    let msg = match outcome {
                        Err(msg) => msg,
                        Ok(()) => panic!("{triple} {policy}: expected the call to be refused"),
                    };
                    assert!(msg.contains(&triple), "{triple} {policy}: the error must name the triple: {msg}");
                    assert!(
                        msg.contains(&policy.to_string()),
                        "{triple} {policy}: the error must name the policy: {msg}"
                    );
                    eprintln!("  [{triple} {policy}] refused: {}", msg.chars().take(120).collect::<String>());
                },
            }
        }
    }
}

/// The two-sided accuracy band of the `f64` policies at a fixed 512^3 shape against a CPU `f64`
/// reference. `Effective` stays at ordinary summation error; the fixed 40-bit emulation sits inside
/// a band whose lower edge catches a silent native fallback and whose upper edge catches garbage;
/// the vendor-dynamic emulation is held at its verified width.
#[test]
fn f64_policy_accuracy_band() {
    require_device!();
    if !fixedpoint_served() {
        eprintln!("skipping: the loaded libraries cannot serve fixed-point emulation here");
        return;
    }
    const N: usize = 512;
    let dcpu = DeviceCpuSerial::default();
    let (av, bv) = (data(N * N, 31), data(N * N, 32));
    let a64: Cpu<f64> = rt::asarray((av.clone(), &dcpu)).into_shape([N, N]);
    let b64: Cpu<f64> = rt::asarray((bv.clone(), &dcpu)).into_shape([N, N]);
    let want = rt::matmul(&a64, &b64);
    let want: Vec<f64> = want.to_contig(RowMajor).into_shape([N * N]).to_vec();
    let base = DeviceCuda::new(0);
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((av, &base)).into_shape([N, N]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((bv, &base)).into_shape([N, N]);

    let measure = |what: &str, d: &DeviceCuda, lower: f64, upper: f64| {
        let (a, b) = (a.to_device(d), b.to_device(d));
        let got = rt::matmul(&a, &b);
        let got: Vec<f64> = got.to_contig(RowMajor).into_shape([N * N]).to_vec();
        let err = rel_err(&got, &want);
        eprintln!("  [512^3 f64 {what}] max rel err {err:.3e}");
        assert!(err >= lower && err <= upper, "{what}: max rel err {err:.3e} outside [{lower:.1e}, {upper:.1e}]");
        err
    };

    let effective = device(MatMulDrivers::all(), |f| f.compute_fallback = f64_rule(ComputePolicy::Effective));
    measure("effective", &effective, 0.0, 1e-13);

    let fixed = device(MatMulDrivers::all(), |f| f.compute_fallback = f64_rule(ComputeMode::emulated_fixed(40)));
    measure("emulated fixed(40)", &fixed, 5e-14, 1e-9);

    let dynamic = device(MatMulDrivers::all(), |f| {
        f.compute_fallback = f64_rule(ComputeMode::emulated());
        f.verify_compute = true;
    });
    measure("emulated dynamic, verified", &dynamic, 0.0, 1e-10);
}

/// With `trace_matmul` on, every attempt of one product goes through the resolution formatter (the
/// printed line is the unit-tested `trace_line` output) and the product still runs.
#[test]
fn trace_flag_prints_every_attempt() {
    require_device!();
    let d = device(MatMulDrivers::all(), |f| f.trace_matmul = true);
    let a = square(&d, data(16, 1), 4);
    let b = square(&d, data(16, 2), 4);
    assert!(rt::matmul_f(&a, &b).is_ok());
}
