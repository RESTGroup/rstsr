//! The GEMM workspace policy on hardware: the per-stream grow-only buffer, its release, the
//! two-tier heuristic query, and the zero-workspace refusal of the emulated policy.
//!
//! Every device here gets a **fresh stream**: the workspace is per stream, so a test observes only
//! the buffers it caused (the registry's default stream is shared with every other test of the
//! binary).

use rstsr::prelude::*;
use rstsr_cuda::compute_mode::{ComputeMode, ComputePolicy, ComputeRule, OutputType, WorkspaceOom, WorkspacePolicy};
use rstsr_cuda::matmul::MatMulDrivers;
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

/// A device on a fresh stream with the given drivers and flags.
fn device(drivers: MatMulDrivers, edit: impl FnOnce(&mut CudaRuntimeFlags)) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = drivers;
    edit(&mut flags);
    DeviceCuda::new(0).with_flags(flags).new_stream()
}

fn f64_rule(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    ComputeRule::for_types([OutputType::F64], policy)
}

/// Whether the loaded libraries and this device can serve fixed-point `f64` emulation: the drivers
/// probe the loaded library, so the resolution answers, not this build's bindings.
fn fixedpoint_served() -> bool {
    let d = device(MatMulDrivers::all(), |f| f.compute_fallback = f64_rule(ComputePolicy::Emulated));
    d.resolve_matmul_shapes::<f64, f64, f64>(8, 8, 8, 1).is_ran()
}

/// `max |got - want| / max |want|`, elementwise over the `f64` values of both.
fn rel_err(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0, |s: f64, &x| s.max(x.abs()));
    got.iter().zip(want).map(|(&g, &w)| (g - w).abs()).fold(0.0, |e: f64, d| e.max(d)) / scale
}

/// A plain `f64 @ f64` product of a fixed shape on `d`, against the CPU reference.
fn check_product(d: &DeviceCuda, tol: f64) {
    const M: usize = 24;
    const K: usize = 32;
    const N: usize = 16;
    let dcpu = DeviceCpuSerial::default();
    let a: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((data(M * K, 1), &dcpu)).into_shape([M, K]);
    let b: Tensor<f64, DeviceCpuSerial, IxD> = rt::asarray((data(K * N, 2), &dcpu)).into_shape([K, N]);
    let want = rt::matmul(&a, &b);
    let want = DeviceToCpuAPI::<f64>::to_cpu_vec(want.to_contig(RowMajor).storage()).rstsr_unwrap();

    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(M * K, 1), d)).into_shape([M, K]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(K * N, 2), d)).into_shape([K, N]);
    let got = rt::matmul(&a, &b);
    let got = DeviceToCpuAPI::<f64>::to_cpu_vec(got.to_contig(RowMajor).storage()).rstsr_unwrap();
    let err = rel_err(&got, &want);
    eprintln!("  [workspace] max rel err {err:.3e}");
    assert!(err <= tol, "max rel err {err:.3e} > {tol:.1e}");
}

/// The error of a small `f64 @ f64` that must fail.
fn matmul_err(d: &DeviceCuda) -> String {
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(16, 1), d)).into_shape([4, 4]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((data(16, 2), d)).into_shape([4, 4]);
    match rt::matmul_f(&a, &b) {
        Ok(_) => panic!("the matmul should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// Under the default `Auto { cap: 512 MiB }`, the cap is a ceiling: cuBLASLt stays at its modest
/// tier, while the classic entries get the modest 32 MiB buffer.
#[test]
fn auto_cap_is_a_ceiling_not_an_allocation() {
    require_device!();
    let lt = device(MatMulDrivers::CUBLAS_LT, |_| {});
    check_product(&lt, 1e-13);
    assert_eq!(lt.workspace_policy(), WorkspacePolicy::Auto { cap: 512 << 20 });
    let ws = lt.gemm_workspace_bytes();
    eprintln!("  [workspace] cuBLASLt Effective cached {ws} bytes under the default cap");
    assert!(ws <= 32 << 20, "cuBLASLt Effective allocated {ws} bytes under the default cap");

    for forced in [MatMulDrivers::CUBLAS_EX, MatMulDrivers::CUBLAS] {
        let d = device(forced, |_| {});
        check_product(&d, 1e-13);
        assert_eq!(d.gemm_workspace_bytes(), 32 << 20, "{forced:?}: the modest classic workspace");
    }
}

/// The buffer grows to a larger fixed budget, stays at its size for a smaller one, and is released
/// (and re-allocated by the next call) on request.
#[test]
fn workspace_grows_monotonically_and_releases() {
    require_device!();
    let mut d = device(MatMulDrivers::CUBLAS_EX, |_| {}).with_workspace_policy(WorkspacePolicy::Fixed(16 << 20));
    assert_eq!(d.workspace_policy(), WorkspacePolicy::Fixed(16 << 20));
    check_product(&d, 1e-13);
    assert_eq!(d.gemm_workspace_bytes(), 16 << 20);

    d.set_workspace_policy(WorkspacePolicy::Fixed(32 << 20));
    check_product(&d, 1e-13);
    assert_eq!(d.gemm_workspace_bytes(), 32 << 20);

    // grow-only: a smaller budget keeps the larger buffer, and the product stays exact
    d.set_workspace_policy(WorkspacePolicy::Fixed(8 << 20));
    check_product(&d, 1e-13);
    assert_eq!(d.gemm_workspace_bytes(), 32 << 20, "the buffer is grow-only");

    d.release_gemm_workspace();
    assert_eq!(d.gemm_workspace_bytes(), 0);
    // a call right after the release succeeds: the free is ordered against the earlier work
    check_product(&d, 1e-13);

    assert_eq!(d.workspace_oom(), WorkspaceOom::Fail);
    let shrunk = d.clone().with_workspace_oom(WorkspaceOom::Shrink { floor: 4 << 20, steps: 3 });
    assert_eq!(shrunk.workspace_oom(), WorkspaceOom::Shrink { floor: 4 << 20, steps: 3 });
    d.set_workspace_oom(WorkspaceOom::Shrink { floor: 4 << 20, steps: 3 });
    assert_eq!(d.workspace_oom(), WorkspaceOom::Shrink { floor: 4 << 20, steps: 3 });
}

/// `WorkspacePolicy::None` runs every route without allocating a buffer.
#[test]
fn workspace_none_provides_no_buffer() {
    require_device!();
    for forced in [MatMulDrivers::CUBLAS_LT, MatMulDrivers::CUBLAS_EX, MatMulDrivers::CUBLAS] {
        let d = device(forced, |f| f.workspace_policy = WorkspacePolicy::None);
        check_product(&d, 1e-13);
        assert_eq!(d.gemm_workspace_bytes(), 0, "{forced:?}: no workspace under None");
    }
}

/// An emulated policy cannot honour a zero-byte budget: `cublasGemmEx` with no workspace was
/// measured to run native arithmetic, so the route declines and the rule list is exhausted.
#[test]
fn emulated_policy_requires_a_non_zero_workspace() {
    require_device!();
    if !fixedpoint_served() {
        eprintln!("skipping: the loaded libraries cannot serve fixed-point emulation here");
        return;
    }
    let policies = [WorkspacePolicy::None, WorkspacePolicy::Fixed(0), WorkspacePolicy::Auto { cap: 0 }];
    for policy in policies {
        for forced in [MatMulDrivers::CUBLAS_EX, MatMulDrivers::CUBLAS] {
            let d = device(forced, |f| {
                f.workspace_policy = policy;
                f.compute_fallback = f64_rule(ComputePolicy::Emulated);
            });
            let msg = matmul_err(&d);
            assert!(msg.contains("workspace"), "{forced:?}, {policy:?}: {msg}");
            assert!(msg.contains("emulated"), "{forced:?}, {policy:?}: {msg}");
            assert_eq!(d.gemm_workspace_bytes(), 0, "{forced:?}, {policy:?}");
        }
    }
}

/// An emulated policy on the classic entries gets the whole cap, not the default 512 MiB.
#[test]
fn emulated_classic_respects_the_cap() {
    require_device!();
    if !fixedpoint_served() {
        eprintln!("skipping: the loaded libraries cannot serve fixed-point emulation here");
        return;
    }
    let d = device(MatMulDrivers::CUBLAS_EX, |f| {
        f.workspace_policy = WorkspacePolicy::Auto { cap: 64 << 20 };
        f.compute_fallback = f64_rule(ComputePolicy::Emulated);
    });
    // the vendor default mantissa width: held with a margin
    check_product(&d, 1e-9);
    assert_eq!(d.gemm_workspace_bytes(), 64 << 20, "the emulated rule takes the cap");
}

/// The host forward substitution of a lower-triangular `n x n` factor and an `n`-vector
/// right-hand side: the reference of the typed `trsm` entries.
fn forward_substitution(tri: &[f64], rhs: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= tri[i * n + j] * x[j];
        }
        x[i] = sum / tri[i * n + i];
    }
    x
}

/// A triangular system whose solution is exact in both `f32` and `f64`: unit diagonal, a `±1`
/// subdiagonal and `±1` right-hand side, so the forward substitution stays integral and bounded.
fn trsm_case(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut tri = vec![0.0f64; n * n];
    let mut rhs = vec![0.0f64; n];
    for i in 0..n {
        tri[i * n + i] = 1.0;
        if i > 0 {
            tri[i * n + (i - 1)] = if i % 3 == 0 { 1.0 } else { -1.0 };
        }
        rhs[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    let want = forward_substitution(&tri, &rhs, n);
    (tri, rhs, want)
}

/// One dtype of [`check_trsm`].
macro_rules! trsm_checks {
    ($d:expr, $n:expr, $tri:expr, $rhs:expr, $want:expr, $t:ty, $to:expr, $to64:expr) => {{
        let d = $d;
        let (n, tri, rhs, want) = ($n, $tri, $rhs, $want);
        let a: Tensor<$t, DeviceCuda, IxD> =
            rt::asarray((tri.iter().map(|&x| $to(x)).collect::<Vec<$t>>(), d)).into_shape([n, n]);
        let b: Tensor<$t, DeviceCuda, IxD> =
            rt::asarray((rhs.iter().map(|&x| $to(x)).collect::<Vec<$t>>(), d)).into_shape([n]);
        let x = rt::linalg::solve_triangular_f((a.view(), b.view(), Lower)).rstsr_unwrap();
        let got: Vec<f64> = x.to_contig(RowMajor).into_shape([n]).to_vec().into_iter().map($to64).collect();
        let err = rel_err(&got, want);
        assert!(err <= 1e-10, "trsm n = {n}: max rel err {err:.3e} > 1e-10");
    }};
}

/// The typed `trsm` entries (`f32` and `f64`) at the four sizes of the workspace regression,
/// against the host forward substitution. The solution is integral, so both dtypes are held to the
/// same tolerance.
fn check_trsm(d: &DeviceCuda) {
    for n in [4usize, 64, 512, 2048] {
        let (tri, rhs, want) = trsm_case(n);
        trsm_checks!(d, n, &tri, &rhs, &want, f32, |x: f64| x as f32, f64::from);
        trsm_checks!(d, n, &tri, &rhs, &want, f64, |x: f64| x, |x: f64| x);
    }
}

/// The GEMM workspace is call-scoped: a scoped product returns the handle to the library's default
/// workspace pool, so a non-GEMM consumer of the same handle (the typed `trsm` entries, which
/// attach no workspace of their own) keeps working after the cache was released or replaced.
///
/// Leaving the GEMM buffer attached would hand `trsm` memory the slot may free; attaching
/// `(NULL, 0)` instead would disable the default pool and make `trsm` fail to allocate its
/// scratch. The sizes run up to 2048 so the library actually needs that scratch.
#[test]
fn a_scoped_gemm_leaves_the_library_default_workspace_for_trsm() {
    require_device!();
    let mut flags = CudaRuntimeFlags::default();
    // the classic entries own the modest 32 MiB workspace under `Effective`
    flags.matmul_drivers = MatMulDrivers::CUBLAS;
    let d = DeviceCuda::new(0).new_stream().with_flags(flags.clone());

    // an `Effective` product caches the modest tier
    let (av, bv) = (data(24 * 32, 1), data(32 * 16, 2));
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((av.clone(), &d)).into_shape([24, 32]);
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((bv.clone(), &d)).into_shape([32, 16]);
    let product = rt::matmul(&a, &b);
    drop(product);
    assert_eq!(d.gemm_workspace_bytes(), 32 << 20, "Effective on the classic entries caches the modest tier");

    // the typed entries share the handle; they never attach a workspace of their own
    check_trsm(&d);

    // releasing the cache must not leave the handle pointing into the freed buffer
    d.release_gemm_workspace();
    assert_eq!(d.gemm_workspace_bytes(), 0);
    check_trsm(&d);

    // an emulated rule grows the cache to the device value's cap; the same reset must still leave
    // `trsm` on the library's default pool
    if !fixedpoint_served() {
        eprintln!("  [workspace/trsm] skipping the emulated phase: the loaded libraries cannot emulate");
        return;
    }
    let mut emulated_flags = flags.clone();
    emulated_flags.compute_fallback = f64_rule(ComputeMode::emulated());
    let emulated = d.clone().with_flags(emulated_flags);
    let a_base: Tensor<f64, DeviceCuda, IxD> = rt::asarray((av, &d)).into_shape([24, 32]);
    let b_base: Tensor<f64, DeviceCuda, IxD> = rt::asarray((bv, &d)).into_shape([32, 16]);
    let a = a_base.to_device(&emulated);
    let b = b_base.to_device(&emulated);
    let product = rt::matmul(&a, &b);
    drop(product);
    assert_eq!(
        emulated.gemm_workspace_bytes(),
        emulated.workspace_policy().cap_bytes(),
        "the emulated classic entry takes the cap"
    );
    check_trsm(&emulated);
}
