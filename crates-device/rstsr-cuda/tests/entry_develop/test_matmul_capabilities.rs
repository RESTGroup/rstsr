//! Runtime capability detection, emulation verification and the non-launching resolution surface,
//! on hardware.
//!
//! The verification tests are self-checking: with `verify_compute` on, an emulated rule whose
//! product did not write the requested retained mantissa count into the readback slot makes the
//! call fail. A passing call therefore proves the route emulated (and held the fixed count)
//! rather than answering with native arithmetic.

use half::{bf16, f16};
use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::matmul::MatMulDrivers;
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;

macro_rules! require_device {
    () => {
        if !std::panic::catch_unwind(is_available).unwrap_or(false) {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
    };
}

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

fn device(drivers: MatMulDrivers, edit: impl FnOnce(&mut CudaRuntimeFlags)) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = drivers;
    edit(&mut flags);
    DeviceCuda::new(0).with_flags(flags)
}

fn f64_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::F64], policy)
}

fn f32_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::F32], policy)
}

fn c64_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::C64], policy)
}

/// Whether the classic entries can serve fixed-point `f64` emulation: the drivers probe the loaded
/// library, so the resolution answers, not this build's bindings.
fn classic_fixedpoint_served() -> bool {
    let d = device(MatMulDrivers::CUBLAS, |f| f.compute_fallback = f64_rule(ComputePolicy::Emulated));
    d.resolve_matmul_shapes::<f64, f64, f64>(8, 8, 8, 1).is_ran()
}

/// `max |got - want| / max |want|`.
fn rel_err(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0, |s: f64, &x| s.max(x.abs()));
    got.iter().zip(want).map(|(&g, &w)| (g - w).abs()).fold(0.0, |e: f64, d| e.max(d)) / scale
}

fn cpu_f64(m: usize, k: usize, n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let dcpu = DeviceCpuSerial::default();
    let a: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((data(m * k, seed), &dcpu)).into_shape([m, k]);
    let b: Tensor<f64, DeviceCpuSerial, _> = rt::asarray((data(k * n, seed + 1), &dcpu)).into_shape([k, n]);
    let want = rt::matmul(&a, &b);
    let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
    (
        DeviceToCpuAPI::<f64>::to_cpu_vec(a.to_contig(RowMajor).storage()).rstsr_unwrap(),
        DeviceToCpuAPI::<f64>::to_cpu_vec(b.to_contig(RowMajor).storage()).rstsr_unwrap(),
        want,
    )
}

/// The `f64` product on `d` against the CPU reference.
fn check_f64(d: &DeviceCuda, what: &str, m: usize, k: usize, n: usize, tol: f64) {
    let (av, bv, want) = cpu_f64(m, k, n, 3);
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((av, d)).into_shape([m, k]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((bv, d)).into_shape([k, n]);
    let got = rt::matmul(&a, &b);
    let got = DeviceToCpuAPI::<f64>::to_cpu_vec(got.to_contig(RowMajor).storage()).rstsr_unwrap();
    let err = rel_err(&got, &want);
    eprintln!("  [f64 {what}] max rel err {err:.3e}");
    assert!(err <= tol, "{what}: max rel err {err:.3e} > {tol:.1e}");
}

/// The `c64` product on `d` against the CPU reference (both parts).
fn check_c64(d: &DeviceCuda, what: &str, m: usize, k: usize, n: usize, tol: f64) {
    let dcpu = DeviceCpuSerial::default();
    let parts = |seed: u64, cnt: usize| -> Vec<Complex<f64>> {
        let (re, im) = (data(cnt, seed), data(cnt, seed + 9));
        re.into_iter().zip(im).map(|(re, im)| Complex::new(re, im)).collect()
    };
    let av = parts(1, m * k);
    let bv = parts(2, k * n);
    let a64: Tensor<Complex<f64>, DeviceCpuSerial, _> = rt::asarray((av.clone(), &dcpu)).into_shape([m, k]);
    let b64: Tensor<Complex<f64>, DeviceCpuSerial, _> = rt::asarray((bv.clone(), &dcpu)).into_shape([k, n]);
    let want = rt::matmul(&a64, &b64);
    let want: Vec<Complex<f64>> =
        DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();
    let a: Tensor<Complex<f64>, DeviceCuda, IxD> = rt::asarray((av, d)).into_shape([m, k]);
    let b: Tensor<Complex<f64>, DeviceCuda, IxD> = rt::asarray((bv, d)).into_shape([k, n]);
    let got = rt::matmul(&a, &b);
    let got: Vec<Complex<f64>> =
        DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(got.to_contig(RowMajor).storage()).rstsr_unwrap();
    let pick = |v: &[Complex<f64>], f: fn(&Complex<f64>) -> f64| v.iter().map(f).collect::<Vec<_>>();
    let (er, ei) = (
        rel_err(&pick(&got, |z| z.re), &pick(&want, |z| z.re)),
        rel_err(&pick(&got, |z| z.im), &pick(&want, |z| z.im)),
    );
    eprintln!("  [c64 {what}] max rel err re {er:.3e}, im {ei:.3e}");
    assert!(er <= tol && ei <= tol, "{what}: max rel err re {er:.3e}, im {ei:.3e} > {tol:.1e}");
}

/// `f64` emulation is served by every cuBLAS entry (cuBLASLt, `cublasGemmEx`, classic) and the
/// readback proves it: with `verify_compute` on, a native answer (or a missed fixed count) fails.
#[test]
fn f64_emulation_verifies_on_every_route() {
    require_device!();
    let (m, k, n) = (120usize, 90usize, 70usize);
    for (drivers, name) in [
        (MatMulDrivers::CUBLAS_LT, "cublasLt"),
        (MatMulDrivers::CUBLAS_EX, "cublasEx"),
        (MatMulDrivers::CUBLAS, "cublas"),
    ] {
        if drivers == MatMulDrivers::CUBLAS && !classic_fixedpoint_served() {
            eprintln!("  [f64 {name}] skipped: the loaded libcublas exports no fixed-point math mode");
            continue;
        }
        let verdict = |mode: ComputeMode| {
            device(drivers, |f| {
                f.compute_fallback = f64_rule(mode);
                f.verify_compute = true;
            })
        };
        check_f64(&verdict(ComputeMode::emulated()), &format!("{name}, dynamic"), m, k, n, 1e-9);
        check_f64(&verdict(ComputeMode::emulated_fixed(40)), &format!("{name}, fixed(40)"), m, k, n, 1e-9);
        check_f64(&verdict(ComputeMode::emulated_fixed(55)), &format!("{name}, fixed(55)"), m, k, n, 1e-13);
        let d = verdict(ComputeMode::emulated());
        let res = d.resolve_matmul_shapes::<f64, f64, f64>(m, n, k, 1);
        assert!(res.is_ran(), "{name}: {:?}", res.verdict);
    }
}

/// Complex `f64` emulation is served by cuBLASLt and `cublasGemmEx`; the classic typed complex
/// entry is measured, and a route without the capability declines by name.
#[test]
fn c64_emulation_verifies_or_declines() {
    require_device!();
    let (m, k, n) = (90usize, 70usize, 60usize);
    for (drivers, name) in [
        (MatMulDrivers::CUBLAS_LT, "cublasLt"),
        (MatMulDrivers::CUBLAS_EX, "cublasEx"),
        (MatMulDrivers::CUBLAS, "cublas"),
    ] {
        let d = device(drivers, |f| {
            f.compute_fallback = c64_rule(ComputeMode::emulated_fixed(40));
            f.verify_compute = true;
        });
        let parts = |seed: u64, cnt: usize| -> Vec<Complex<f64>> {
            let (re, im) = (data(cnt, seed), data(cnt, seed + 9));
            re.into_iter().zip(im).map(|(re, im)| Complex::new(re, im)).collect()
        };
        let a: Tensor<Complex<f64>, DeviceCuda, IxD> = rt::asarray((parts(1, m * k), &d)).into_shape([m, k]);
        let b: Tensor<Complex<f64>, DeviceCuda, IxD> = rt::asarray((parts(2, k * n), &d)).into_shape([k, n]);
        match rt::matmul_f(&a, &b) {
            Ok(_) => check_c64(&d, name, m, k, n, 1e-9),
            Err(e) => {
                let msg = format!("{e:?}").chars().filter(|&c| c != '\n').collect::<String>();
                assert!(msg.contains("emulat") || msg.contains("complex"), "{name}: {msg}");
                eprintln!("  [c64 {name}] declined: {msg}");
            },
        }
    }
}

/// `f32` emulation needs BF16x9 hardware (compute capability 10.0 or 10.3): on older devices the
/// rule declines and a following `Effective` rule serves the call.
#[test]
fn f32_emulation_follows_the_hardware() {
    require_device!();
    let (m, k, n) = (80usize, 60usize, 50usize);
    let probe = device(MatMulDrivers::all(), |_| {});
    let (major, minor) = probe.compute_capability();
    let bf16x9 = (major, minor) == (10, 0) || (major, minor) == (10, 3);
    eprintln!("  [f32 emulation] compute capability {major}.{minor}, BF16x9 {bf16x9}");

    if bf16x9 {
        let d = device(MatMulDrivers::all(), |f| {
            f.compute_fallback = f32_rule(ComputeMode::emulated());
            f.verify_compute = true;
        });
        let (av, bv, want) = cpu_f64(m, k, n, 5);
        let to32 = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<_>>();
        let a: Tensor<f32, DeviceCuda, IxD> = rt::asarray((to32(av), &d)).into_shape([m, k]);
        let b: Tensor<f32, DeviceCuda, IxD> = rt::asarray((to32(bv), &d)).into_shape([k, n]);
        let product = rt::matmul(&a, &b);
        let got = product.to_contig(RowMajor);
        let got: Vec<f64> =
            DeviceToCpuAPI::<f32>::to_cpu_vec(got.storage()).rstsr_unwrap().into_iter().map(f64::from).collect();
        let want32: Vec<f32> = want.into_iter().map(|x| x as f32).collect();
        let want: Vec<f64> = want32.into_iter().map(f64::from).collect();
        let err = rel_err(&got, &want);
        eprintln!("  [f32 emulated] max rel err {err:.3e}");
        assert!(err <= 1e-3, "{err}");
    } else {
        let d = device(MatMulDrivers::all(), |f| f.compute_fallback = f32_rule(ComputeMode::emulated()));
        let a: Tensor<f32, DeviceCuda, IxD> =
            rt::asarray((data(m * k, 1).into_iter().map(|x| x as f32).collect::<Vec<_>>(), &d)).into_shape([m, k]);
        let b: Tensor<f32, DeviceCuda, IxD> =
            rt::asarray((data(k * n, 2).into_iter().map(|x| x as f32).collect::<Vec<_>>(), &d)).into_shape([k, n]);
        let msg = match rt::matmul_f(&a, &b) {
            Ok(_) => panic!("the emulated rule should decline on this device"),
            Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect::<String>(),
        };
        assert!(msg.contains("BF16x9") || msg.contains("compute capability"), "{msg}");
        // the declared order advances to the next rule instead of bypassing inside a route
        let res = d.resolve_matmul_with_policies::<f32, f32, f32, IxD, IxD>(&a, &b, [
            ComputeMode::emulated(),
            ComputeMode::effective(),
        ]);
        assert!(res.is_ran(), "{:?}", res.verdict);
        assert_eq!(res.policy, ComputePolicy::Effective);
        assert_eq!(res.rule_index, Some(1));
    }
}

/// `Performant` fits every output type: the declared rule set resolves the half triples and the
/// mixed triples, and the products run.
#[test]
fn performant_covers_every_output_type() {
    require_device!();
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = ComputeRule::for_all(ComputePolicy::Performant));
    for probe in [
        d.resolve_matmul_shapes::<f32, f32, f32>(64, 64, 64, 1).is_ran(),
        d.resolve_matmul_shapes::<f64, f64, f64>(64, 64, 64, 1).is_ran(),
        d.resolve_matmul_shapes::<Complex<f32>, Complex<f32>, Complex<f32>>(64, 64, 64, 1).is_ran(),
        d.resolve_matmul_shapes::<Complex<f64>, Complex<f64>, Complex<f64>>(64, 64, 64, 1).is_ran(),
        d.resolve_matmul_shapes::<f16, f16, f16>(64, 64, 64, 1).is_ran(),
        d.resolve_matmul_shapes::<bf16, bf16, bf16>(64, 64, 64, 1).is_ran(),
        d.resolve_matmul_shapes::<f16, f16, f32>(64, 64, 64, 1).is_ran(),
        d.resolve_matmul_shapes::<bf16, bf16, f32>(64, 64, 64, 1).is_ran(),
    ] {
        assert!(probe);
    }
    macro_rules! run {
        ($t:ty, $conv:expr) => {{
            let a: Tensor<$t, DeviceCuda, IxD> =
                rt::asarray((data(48 * 40, 1).into_iter().map($conv).collect::<Vec<_>>(), &d)).into_shape([48, 40]);
            let b: Tensor<$t, DeviceCuda, IxD> =
                rt::asarray((data(40 * 32, 2).into_iter().map($conv).collect::<Vec<_>>(), &d)).into_shape([40, 32]);
            let c = rt::matmul_f(&a, &b);
            assert!(c.is_ok(), "performant {}", stringify!($t));
        }};
    }
    run!(f32, |x| x as f32);
    run!(f64, |x| x);
    run!(Complex<f32>, |x| Complex::new(x as f32, 0.0));
    run!(Complex<f64>, |x| Complex::new(x, 0.0));
    run!(f16, f16::from_f64);
    run!(bf16, bf16::from_f64);
}

/// Resolution allocates nothing and launches nothing; it reports the route's workspace with the
/// tier that chose it, and an emulated rule with no emulation-capable algorithm at the cap
/// declines instead of falling through to native arithmetic.
#[test]
fn resolution_reports_workspace_without_allocating() {
    require_device!();
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = f64_rule(ComputeMode::emulated()));
    assert_eq!(d.gemm_workspace_bytes(), 0);

    // a real pair of operands resolves without launching: the emulated rule fits
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(48 * 40, 1), &d)).into_shape([48, 40]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(40 * 32, 2), &d)).into_shape([40, 32]);
    let live = d.resolve_matmul::<f64, f64, f64, IxD, IxD>(&a, &b);
    assert!(live.is_ran(), "{:?}", live.verdict);
    assert_eq!(live.driver, Some(MatMulRoute::CublasLt));
    assert_eq!(d.gemm_workspace_bytes(), 0);

    #[cfg(feature = "alloc_trace")]
    {
        let before = crate::witness_live();
        let _ = d.resolve_matmul_shapes::<f64, f64, f64>(2048, 2048, 2048, 1);
        assert_eq!(crate::witness_live(), before, "resolution allocated no live buffer");
    }

    let mid = d.resolve_matmul_shapes::<f64, f64, f64>(512, 512, 512, 1);
    assert!(mid.is_ran(), "{:?}", mid.verdict);
    assert_eq!(mid.driver, Some(MatMulRoute::CublasLt));
    eprintln!("  [resolve 512^3] {} bytes, {:?}", mid.workspace_bytes, mid.workspace_sizing);
    assert_eq!(d.gemm_workspace_requirement_f::<f64, f64, f64>(512, 512, 512, 1).unwrap(), mid.workspace_bytes);

    let big = d.resolve_matmul_shapes::<f64, f64, f64>(2048, 2048, 2048, 1);
    assert!(big.is_ran(), "{:?}", big.verdict);
    eprintln!("  [resolve 2048^3] {} MiB, {:?}", big.workspace_bytes >> 20, big.workspace_sizing);
    assert!(big.workspace_bytes > 200 << 20, "{}", big.workspace_bytes);
    assert_eq!(big.workspace_sizing, WorkspaceSizing::Cap);
    assert_eq!(d.gemm_workspace_requirement_f::<f64, f64, f64>(2048, 2048, 2048, 1).unwrap(), big.workspace_bytes);

    // 4096^3 does not fit the 512 MiB cap: the rule declines, no other cuBLAS entry answers it
    let huge = d.resolve_matmul_shapes::<f64, f64, f64>(4096, 4096, 4096, 1);
    assert!(!huge.is_ran(), "{:?}", huge.verdict);
    let msg = match &huge.verdict {
        ResolutionVerdict::Declined(msg) => msg.clone(),
        ResolutionVerdict::Ran => unreachable!(),
    };
    assert!(msg.contains("emulation-capable"), "{msg}");
    assert!(d.gemm_workspace_requirement_f::<f64, f64, f64>(4096, 4096, 4096, 1).is_err());

    // an emulated rule at a 32 MiB budget is not served by native arithmetic: the next declared
    // rule (Effective) serves it inside cuBLASLt
    let capped = device(MatMulDrivers::all(), |f| {
        f.workspace_policy = WorkspacePolicy::Fixed(32 << 20);
        f.compute_fallback =
            [ComputeMode::emulated(), ComputeMode::effective()].into_iter().flat_map(f64_rule).collect();
    });
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(48 * 40, 1), &capped)).into_shape([48, 40]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(40 * 32, 2), &capped)).into_shape([40, 32]);
    let fixed = capped.resolve_matmul_with_policies::<f64, f64, f64, IxD, IxD>(&a, &b, [
        ComputeMode::emulated(),
        ComputeMode::effective(),
    ]);
    assert!(fixed.is_ran(), "{:?}", fixed.verdict);
    assert_eq!(fixed.policy, ComputePolicy::Effective);
    assert_eq!(fixed.rule_index, Some(1));
    assert_eq!(fixed.driver, Some(MatMulRoute::CublasLt));
    assert_eq!(capped.gemm_workspace_bytes(), 0);

    // the same rules on a real call advance the same way, and the effective route needs no
    // workspace at all
    assert!(rt::matmul_f(&a, &b).is_ok());
    assert_eq!(capped.gemm_workspace_bytes(), 0);
}

/// The workspace cap exhaustion of a real launch names the cap and the workspace knob, and the
/// emulated rule is not bypassed to a native entry.
#[test]
fn emulated_cap_exhaustion_names_the_cap_and_policy() {
    require_device!();
    let d = device(MatMulDrivers::all(), |f| {
        f.workspace_policy = WorkspacePolicy::Fixed(32 << 20);
        f.compute_fallback = f64_rule(ComputeMode::emulated());
    });
    // 2048^3 needs more emulation workspace than the 32 MiB budget allows: the rule declines
    // before anything is enqueued
    let n = 2048usize;
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(n * n, 3), &d)).into_shape([n, n]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(n * n, 4), &d)).into_shape([n, n]);
    let msg = match rt::matmul_f(&a, &b) {
        Ok(_) => panic!("the emulated rule should be refused under a 32 MiB budget"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect::<String>(),
    };
    assert!(msg.contains("f64 x f64 -> f64"), "{msg}");
    assert!(msg.contains("Emulated"), "the error must name the policy: {msg}");
    assert!(msg.contains("32 MiB"), "the error must name the workspace cap: {msg}");
    assert!(msg.contains("workspace_policy Fixed"), "the error must name the workspace knob: {msg}");
    assert_eq!(d.gemm_workspace_bytes(), 0, "nothing was allocated for the refused rule");
}

/// `Performant` accepts both verification outcomes: the vendor may keep the emulation it estimated
/// a win for (`verified` is `Some(bits)`) or answer with native arithmetic (`verified` is `None`).
/// With `verify_compute` on, neither outcome is an error.
#[test]
fn performant_verification_accepts_both_outcomes() {
    require_device!();
    let (m, k, n) = (90usize, 70usize, 60usize);
    // the strategy is set explicitly, so the library may emulate or stay native
    let d64 = device(MatMulDrivers::all(), |f| {
        f.compute_fallback = f64_rule(ComputePolicy::Performant);
        f.verify_compute = true;
    });
    check_f64(&d64, "performant, verified f64", m, k, n, 1e-9);

    let d32 = device(MatMulDrivers::all(), |f| {
        f.compute_fallback = f32_rule(ComputePolicy::Performant);
        f.verify_compute = true;
    });
    let a: Tensor<f32, DeviceCuda, IxD> =
        rt::asarray((data(m * k, 5).into_iter().map(|x| x as f32).collect::<Vec<_>>(), &d32)).into_shape([m, k]);
    let b: Tensor<f32, DeviceCuda, IxD> =
        rt::asarray((data(k * n, 6).into_iter().map(|x| x as f32).collect::<Vec<_>>(), &d32)).into_shape([k, n]);
    assert!(rt::matmul_f(&a, &b).is_ok(), "a performant product must not fail its verification");
}

/// A symmetric product resolves to `syrk` for the exact policies and to cuBLASLt when the policy
/// changes the arithmetic.
#[test]
fn resolution_picks_syrk_for_the_exact_policies() {
    require_device!();
    let d = device(MatMulDrivers::all(), |_| {});
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(64 * 64, 7), &d)).into_shape([64, 64]);
    let effective = d.resolve_matmul::<f64, f64, f64, IxD, IxD>(&a, a.t());
    assert_eq!(effective.driver, Some(MatMulRoute::Syrk), "{:?}", effective.verdict);
    // `Pedantic` is the other exact policy, so the symmetric form takes it too
    let pedantic = d.resolve_matmul_with_policies::<f64, f64, f64, IxD, IxD>(&a, a.t(), [ComputePolicy::Pedantic]);
    assert_eq!(pedantic.driver, Some(MatMulRoute::Syrk), "{:?}", pedantic.verdict);
    // every policy that changes the arithmetic resolves to the gemm chain instead
    let performant = d.resolve_matmul_with_policies::<f64, f64, f64, IxD, IxD>(&a, a.t(), [ComputePolicy::Performant]);
    assert_eq!(performant.driver, Some(MatMulRoute::CublasLt));
    let emulated = d.resolve_matmul_with_policies::<f64, f64, f64, IxD, IxD>(&a, a.t(), [ComputePolicy::Emulated]);
    assert_eq!(emulated.driver, Some(MatMulRoute::CublasLt), "{:?}", emulated.verdict);
    // a policy that does not fit the triple at all declines before any route
    let tf32 =
        d.resolve_matmul_with_policies::<f64, f64, f64, IxD, IxD>(&a, a.t(), [ComputePolicy::Reduced(Reduction::Tf32)]);
    assert!(!tf32.is_ran());
    assert!(matches!(tf32.verdict, ResolutionVerdict::Declined(_)));
}

/// The non-launching capability report: no workspace is allocated on a fresh stream, every
/// `(op, output, policy)` triple is covered, and `Display` is readable.
#[test]
fn compute_capabilities_report_is_host_only() {
    require_device!();
    let device = DeviceCuda::new(0).new_stream();
    assert_eq!(device.gemm_workspace_bytes(), 0, "no GEMM workspace on a fresh stream");
    assert_eq!(device.cutensor_workspace_bytes(), 0, "no cuTENSOR workspace on a fresh stream");

    let caps = device.compute_capabilities();
    assert_eq!(caps.compute_capability, device.compute_capability());
    assert_eq!(caps.entries.len(), 4 * 6 * 8, "every (op, output, policy) triple is covered");
    for op in ComputeOpFamily::ALL {
        for output in OutputType::ALL {
            for policy in ComputePolicy::ALL {
                assert!(caps.entry(op, output, policy).is_some(), "{op:?} {output:?} {policy:?}");
            }
        }
    }
    // the report leaves the stream's workspace untouched
    assert_eq!(device.gemm_workspace_bytes(), 0);
    assert_eq!(device.cutensor_workspace_bytes(), 0);

    let text = caps.to_string();
    assert!(text.contains(&caps.device_name), "{text}");
    assert!(text.contains(&format!("sm_{}.{}", caps.compute_capability.0, caps.compute_capability.1)), "{text}");
    for family in ComputeOpFamily::ALL {
        assert!(text.contains(&format!("{family}:")), "{text}");
    }
    assert!(!text.is_empty());

    // `Performant` never fits cuTENSOR, on every output and every device
    for output in OutputType::ALL {
        assert!(!caps.supports(ComputeOpFamily::Cutensor, output, ComputePolicy::Performant), "{output:?}");
    }
}

/// `verify_compute` refuses every emulation without a readback; `Performant` is unaffected.
#[test]
fn compute_capabilities_respect_verify_compute() {
    require_device!();
    let mut flags = CudaRuntimeFlags::default();
    flags.verify_compute = true;
    let verified = DeviceCuda::new(0).with_flags(flags).compute_capabilities();
    assert!(
        !verified.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated),
        "cuSOLVER provides no emulation readback"
    );
    assert!(
        !verified.supports(ComputeOpFamily::Cutensor, OutputType::F64, ComputePolicy::Emulated),
        "cuTENSOR provides no emulation readback"
    );
    let plain = DeviceCuda::new(0).compute_capabilities();
    assert_eq!(
        plain.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Performant),
        verified.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Performant),
        "Performant must be unaffected by verify_compute"
    );
}

/// `WorkspacePolicy::None` refuses the workspace-backed emulations; the cuSOLVER gate reads no
/// workspace policy, so its verdict is unaffected.
#[test]
fn compute_capabilities_respect_workspace_none() {
    require_device!();
    let mut flags = CudaRuntimeFlags::default();
    flags.workspace_policy = WorkspacePolicy::None;
    let no_ws = DeviceCuda::new(0).with_flags(flags).compute_capabilities();
    assert!(!no_ws.supports(ComputeOpFamily::Blas3, OutputType::F64, ComputePolicy::Emulated));
    assert!(!no_ws.supports(ComputeOpFamily::Cutensor, OutputType::F64, ComputePolicy::Emulated));
    let plain = DeviceCuda::new(0).compute_capabilities();
    assert_eq!(
        plain.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated),
        no_ws.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated),
        "the cuSOLVER gate must be unaffected by the workspace policy"
    );
}
