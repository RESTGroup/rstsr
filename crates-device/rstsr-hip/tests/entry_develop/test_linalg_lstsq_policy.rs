//! HIP-owned compute-policy coverage for the composite `lstsq` entry (thin
//! GESVD plus device matmul): default policy on `f32`/`f64`, GESVD rule-gate refusals for
//! `Reduced(Tf32)`, `Emulated`, `Performant` and `Pedantic`, `Effective` rescue of
//! each refused head, and the `f32`/`verify_compute` first-family refusal.
//! hipSOLVER accepts `Effective` only; each refusal is a named `UnImplemented`
//! error before any vendor call, with inputs unchanged and no poison.
//!
//! Scope: this file covers default/refusal/`Effective`-rescue on HIP. The
//! deterministic second-family no-rollback partial-failure cells and policy
//! allocation witnesses require CUDA's f64 `Emulated` + workspace trigger and
//! stay CUDA-only in `test_linalg_policy.rs`; hipSOLVER has no f64 `Emulated`
//! trigger, so HIP makes no no-rollback runtime claim here, and no skip line
//! stands in for those cells.

use crate::backend::dtype::CudaDType;
use crate::backend::linalg::poisoned_f;
use crate::backend::prelude_dev::*;
use crate::host_nd;
use rstsr::prelude::linalg::LstsqResult;
use rstsr::prelude::*;
use rstsr_hip::prelude::DeviceHip;

const M: usize = 8;
const N: usize = 4;
const K: usize = 2;

type LstsqOut<T> = LstsqResult<
    Tensor<T, DeviceHip, IxD>,
    Tensor<T, DeviceHip, IxD>,
    Tensor<usize, DeviceHip, IxD>,
    Tensor<T, DeviceHip, IxD>,
>;

trait LstsqScalar: CudaDType + PartialEq {
    fn finite_value(self) -> bool;
    fn nonnegative_value(self) -> bool;
}

impl LstsqScalar for f32 {
    fn finite_value(self) -> bool {
        self.is_finite()
    }
    fn nonnegative_value(self) -> bool {
        self >= 0.0
    }
}

impl LstsqScalar for f64 {
    fn finite_value(self) -> bool {
        self.is_finite()
    }
    fn nonnegative_value(self) -> bool {
        self >= 0.0
    }
}

/// Uniform data in `[-1, 1)`, seeded deterministically.
fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

/// A full-rank tall system (`m >= n`) with diagonal-dominant `a` and `k` right-hand sides.
fn tall_system(m: usize, n: usize, k: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let noise = data(m * n, seed);
    let a = (0..m * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            if i == j {
                2.5
            } else {
                0.2 * noise[idx]
            }
        })
        .collect();
    let b = data(m * k, seed + 1);
    (a, b)
}

fn tall_system_f32(m: usize, n: usize, k: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let (a, b) = tall_system(m, n, k, seed);
    (a.into_iter().map(|x| x as f32).collect(), b.into_iter().map(|x| x as f32).collect())
}

/// A device with the given flag edits pinned on it.
fn dev(edit: impl FnOnce(&mut CudaRuntimeFlags)) -> DeviceHip {
    let mut flags = CudaRuntimeFlags::default();
    edit(&mut flags);
    DeviceHip::new(0).with_flags(flags)
}

/// One compute rule for the output storage type of `T`.
fn rule<T: CudaDType>(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    vec![ComputeRule::for_dtype_f::<T>(policy).rstsr_unwrap()]
}

/// Two rules for the output of `T`: the policies in order.
fn rules<T: CudaDType>(first: impl Into<ComputeMode>, second: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    vec![ComputeRule::for_dtype_f::<T>(first).rstsr_unwrap(), ComputeRule::for_dtype_f::<T>(second).rstsr_unwrap()]
}

/// The (flattened) message of a call that must fail.
fn err_msg<T>(res: Result<T>) -> String {
    match res {
        Ok(_) => panic!("the call should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// Row-major `m x n` device matrix from C-order host data, in `order`.
fn mat_mn<T: CudaDType>(v: Vec<T>, m: usize, n: usize, order: FlagOrder, d: &DeviceHip) -> Tensor<T, DeviceHip, Ix2> {
    let t = rt::asarray((v, [m, n].c(), d)).into_dim::<Ix2>();
    match order {
        RowMajor => t,
        ColMajor => t.into_contig(ColMajor),
    }
}

/// A padded `m x n` tensor with leading dimension `ld` in `order`; non-logical cells hold
/// `sentinel`.
fn mat_pad<T: CudaDType>(
    v: &[T],
    m: usize,
    n: usize,
    order: FlagOrder,
    ld: usize,
    d: &DeviceHip,
    sentinel: T,
) -> Tensor<T, DeviceHip, Ix2> {
    let (strides, len): (Vec<isize>, usize) = match order {
        RowMajor => (vec![ld as isize, 1], (m - 1) * ld + n),
        ColMajor => (vec![1, ld as isize], (n - 1) * ld + m),
    };
    let mut raw = vec![sentinel; len];
    for i in 0..m {
        for j in 0..n {
            let off = match order {
                RowMajor => i * ld + j,
                ColMajor => j * ld + i,
            };
            raw[off] = v[i * n + j];
        }
    }
    let layout = Layout::<IxD>::new(vec![m, n], strides, 0).rstsr_unwrap();
    rt::asarray((raw, layout, d)).into_dim::<Ix2>()
}

fn raw_host<T: CudaDType, D: DimAPI>(t: &Tensor<T, DeviceHip, D>) -> Vec<T> {
    DeviceToCpuAPI::<T>::to_cpu_vec(t.storage()).rstsr_unwrap()
}

fn pad_ld(order: FlagOrder) -> usize {
    match order {
        RowMajor => N + 4,
        ColMajor => M + 4,
    }
}

/// The padded ownership check: at least one logical cell changed, every padding cell intact.
fn assert_padded_destroyed<T: LstsqScalar>(raw_before: &[T], raw_after: &[T], order: FlagOrder, ld: usize, what: &str) {
    let mut changed = 0usize;
    let mut logical = vec![false; raw_before.len()];
    for i in 0..M {
        for j in 0..N {
            let off = match order {
                RowMajor => i * ld + j,
                ColMajor => j * ld + i,
            };
            logical[off] = true;
            if raw_before[off] != raw_after[off] {
                changed += 1;
            }
        }
    }
    assert!(changed > 0, "{what}: tall in-order a must be destroyed in place");
    for (idx, ((&b, &a), &is_logical)) in raw_before.iter().zip(raw_after).zip(&logical).enumerate() {
        if !is_logical {
            assert_eq!(b, a, "{what}: padding cell {idx} untouched");
        }
    }
}

fn assert_results<T: LstsqScalar>(out: &LstsqOut<T>, what: &str) {
    assert_eq!(host_nd(&out.rank), vec![N], "{what}: rank");
    assert_eq!(out.x.shape(), &[N, K], "{what}: x shape");
    assert_eq!(out.residuals.shape(), &[K], "{what}: residual shape");
    assert!(host_nd(&out.x).into_iter().all(|v| v.finite_value()), "{what}: x finite");
    let residuals = host_nd(&out.residuals);
    assert!(residuals.iter().all(|v| v.finite_value() && v.nonnegative_value()), "{what}: residuals {residuals:?}");
}

/// The default (`Effective`) policy solves f64/f32 tall systems, consumes a padded in-order `a`,
/// leaves `b` and the padding intact, and records no poison.
fn assert_default_policy<T: LstsqScalar>(
    a_data: &[T],
    b_data: &[T],
    sentinel: T,
    order: FlagOrder,
    what: &str,
    call: impl FnOnce(&mut Tensor<T, DeviceHip, Ix2>, &Tensor<T, DeviceHip, Ix2>) -> Result<LstsqOut<T>>,
) {
    let mut d = dev(|_| ());
    d.set_default_order(order);
    let ld = pad_ld(order);
    let mut a = mat_pad(a_data, M, N, order, ld, &d, sentinel);
    let b = mat_mn(b_data.to_vec(), M, K, order, &d);
    let a_before = raw_host(&a);
    let b_before = host_nd(&b);
    let out = call(&mut a, &b).rstsr_unwrap();
    assert_results(&out, what);
    assert_padded_destroyed(&a_before, &raw_host(&a), order, ld, what);
    assert_eq!(host_nd(&b), b_before, "{what}: b unchanged");
    assert!(poisoned_f(&d).rstsr_unwrap().is_none(), "{what}: no poison");
}

/// A refused GESVD rule leaves a padded mutable `a` and `b` untouched and records no poison.
fn assert_gesvd_refusal<T: LstsqScalar>(
    a_data: &[T],
    b_data: &[T],
    sentinel: T,
    order: FlagOrder,
    policy: ComputePolicy,
    expected_reason: &str,
    verify_compute: bool,
    call: impl FnOnce(&mut Tensor<T, DeviceHip, Ix2>, &Tensor<T, DeviceHip, Ix2>) -> Result<LstsqOut<T>>,
) {
    let mut d = dev(|f| {
        f.compute_fallback = rule::<T>(policy);
        f.verify_compute = verify_compute;
    });
    d.set_default_order(order);
    let ld = pad_ld(order);
    let mut a = mat_pad(a_data, M, N, order, ld, &d, sentinel);
    let b = mat_mn(b_data.to_vec(), M, K, order, &d);
    let a_before = raw_host(&a);
    let b_before = host_nd(&b);
    let msg = err_msg(call(&mut a, &b));
    assert!(msg.contains("hip gesvd"), "HIP GESVD refusal names the route: {msg}");
    assert!(msg.contains("no compute rule serves"), "no-rule message: {msg}");
    assert!(msg.contains("rule#0"), "refusal names rule#0: {msg}");
    assert!(msg.contains(expected_reason), "policy-specific reason: {msg}");
    assert!(msg.contains("ComputePolicy::Effective"), "refusal suggests Effective: {msg}");
    assert!(msg.contains(&format!("verify_compute {verify_compute}")), "verify flag: {msg}");
    assert!(!msg.contains("hip matmul") && !msg.contains("no route can serve"), "first-family refusal: {msg}");
    assert_eq!(raw_host(&a), a_before, "refusal leaves padded a untouched ({order:?})");
    assert_eq!(host_nd(&b), b_before, "refusal leaves b untouched ({order:?})");
    assert!(poisoned_f(&d).rstsr_unwrap().is_none(), "refusal records no poison");
}

/// Appending `Effective` rescues a refused head; the call consumes a padded in-order `a`,
/// leaves padding and `b` intact, and records no poison.
fn assert_effective_rescue<T: LstsqScalar>(
    a_data: &[T],
    b_data: &[T],
    sentinel: T,
    order: FlagOrder,
    policy: ComputePolicy,
    what: &str,
    call: impl FnOnce(&mut Tensor<T, DeviceHip, Ix2>, &Tensor<T, DeviceHip, Ix2>) -> Result<LstsqOut<T>>,
) {
    let mut d = dev(|f| f.compute_fallback = rules::<T>(policy, ComputePolicy::Effective));
    d.set_default_order(order);
    let ld = pad_ld(order);
    let mut a = mat_pad(a_data, M, N, order, ld, &d, sentinel);
    let b = mat_mn(b_data.to_vec(), M, K, order, &d);
    let a_before = raw_host(&a);
    let b_before = host_nd(&b);
    let out = call(&mut a, &b).rstsr_unwrap();
    assert_results(&out, what);
    assert_padded_destroyed(&a_before, &raw_host(&a), order, ld, what);
    assert_eq!(host_nd(&b), b_before, "{what}: b unchanged");
    assert!(poisoned_f(&d).rstsr_unwrap().is_none(), "{what}: no poison");
}

#[test]
fn lstsq_policy_default_refusals_and_effective_rescue() {
    require_device!();
    let caps = DeviceHip::new(0).compute_capabilities();
    assert!(
        caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Effective),
        "HIP GESVD must serve Effective"
    );
    assert!(
        caps.supports(ComputeOpFamily::Cusolver, OutputType::F32, ComputePolicy::Effective),
        "HIP GESVD must serve f32 Effective"
    );

    let (a64, b64) = tall_system(M, N, K, 101);
    let (a32, b32) = tall_system_f32(M, N, K, 101);

    // 1. Default policy on f64 and f32.
    for order in [RowMajor, ColMajor] {
        assert_default_policy(&a64, &b64, -98765.4321f64, order, &format!("default f64 {order:?}"), |a, b| {
            rt::linalg::lstsq_f((a.view_mut(), b.view()))
        });
        assert_default_policy(&a32, &b32, -98765.5f32, order, &format!("default f32 {order:?}"), |a, b| {
            rt::linalg::lstsq_f((a.view_mut(), b.view()))
        });
    }

    // 2. Every refused head is named at GESVD rule #0; appending Effective rescues each one.
    let cases: &[(ComputePolicy, &str)] = &[
        (ComputePolicy::Reduced(Reduction::Tf32), "hipSOLVER has no reduced-precision math mode"),
        (ComputePolicy::Emulated, "hipSOLVER has no floating-point emulation controls"),
        (
            ComputePolicy::Performant,
            "hipSOLVER has no emulation strategy; Performant does not fit the handle-mode linalg family",
        ),
        (ComputePolicy::Pedantic, "hipSOLVER has no math-mode controls, so Pedantic does not fit"),
    ];
    for &(policy, reason) in cases {
        let refused = caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, policy);
        assert!(!refused, "HIP GESVD must decline {policy:?}");
        for order in [RowMajor, ColMajor] {
            assert_gesvd_refusal(&a64, &b64, -98765.4321f64, order, policy, reason, false, |a, b| {
                rt::linalg::lstsq_f((a.view_mut(), b.view()))
            });
            assert_effective_rescue(
                &a64,
                &b64,
                -98765.4321f64,
                order,
                policy,
                &format!("f64 {policy:?}+Effective {order:?}"),
                |a, b| rt::linalg::lstsq_f((a.view_mut(), b.view())),
            );
        }
    }

    // 3. f32 Emulated is refused at GESVD and rescued by Effective.
    for order in [RowMajor, ColMajor] {
        assert_gesvd_refusal(
            &a32,
            &b32,
            -98765.5f32,
            order,
            ComputePolicy::Emulated,
            "hipSOLVER has no floating-point emulation controls",
            false,
            |a, b| rt::linalg::lstsq_f((a.view_mut(), b.view())),
        );
        assert_effective_rescue(
            &a32,
            &b32,
            -98765.5f32,
            order,
            ComputePolicy::Emulated,
            &format!("f32 Emulated+Effective {order:?}"),
            |a, b| rt::linalg::lstsq_f((a.view_mut(), b.view())),
        );
    }

    // 4. verify_compute does not defer the refusal to the second family: GESVD rule #0 refuses
    //    Emulated for both widths before matmul, with inputs untouched and no poison.
    for order in [RowMajor, ColMajor] {
        assert_gesvd_refusal(
            &a64,
            &b64,
            -98765.4321f64,
            order,
            ComputePolicy::Emulated,
            "hipSOLVER has no floating-point emulation controls",
            true,
            |a, b| rt::linalg::lstsq_f((a.view_mut(), b.view())),
        );
        assert_gesvd_refusal(
            &a32,
            &b32,
            -98765.5f32,
            order,
            ComputePolicy::Emulated,
            "hipSOLVER has no floating-point emulation controls",
            true,
            |a, b| rt::linalg::lstsq_f((a.view_mut(), b.view())),
        );
    }
}
