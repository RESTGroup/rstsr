//! Listing source for the book page on CUDA and HIP GEMM/linalg compute policy.
//! Build with `--features hip` or `--features cuda`; run with `-- --test-threads=1`.

// ANCHOR: policy_backend_alias
#[cfg(feature = "cuda")]
use rstsr::prelude::rt::cuda as gpu;
#[cfg(feature = "cuda")]
type Dev = rstsr::prelude::rt::cuda::DeviceCuda;
#[cfg(feature = "hip")]
use rstsr::prelude::rt::hip as gpu;
#[cfg(feature = "hip")]
type Dev = rstsr::prelude::rt::hip::DeviceHip;
// ANCHOR_END: policy_backend_alias

#[test]
#[cfg(any(feature = "cuda", feature = "hip"))]
fn policy_vocabulary_01() {
    // ANCHOR: policy_vocabulary_01
    use gpu::{ComputeMode, ComputePolicy, ComputeRule, FixedMantissaBits, OutputType, Reduction};

    // Modes carry a policy; only `Emulated` may also carry a fixed mantissa count.
    let effective = ComputeMode::effective();
    let pedantic = ComputeMode::pedantic();
    let tf32 = ComputeMode::reduced(Reduction::Tf32);
    let emulated = ComputeMode::emulated();
    let fixed = ComputeMode::emulated_fixed(40);

    assert_eq!(effective.to_string(), "Effective");
    assert_eq!(pedantic.to_string(), "Pedantic");
    assert_eq!(tf32.to_string(), "Reduced(Tf32)");
    assert_eq!(emulated.to_string(), "Emulated");
    assert_eq!(fixed.to_string(), "Emulated prec=fixed(40)");

    // Rules pair an output storage type with a mode.
    let one = ComputeRule::new(OutputType::F64, fixed);
    let some = ComputeRule::for_types([OutputType::F32, OutputType::C64], emulated);
    assert_eq!(one.output, OutputType::F64);
    assert_eq!(one.mode, fixed);
    assert_eq!(some.len(), 2);
    assert_eq!(some[0], ComputeRule::new(OutputType::F32, emulated));
    assert_eq!(some[1], ComputeRule::new(OutputType::C64, emulated));

    let show = |rules: &[ComputeRule]| {
        rules.iter().map(|r| format!("{} -> {}", r.output, r.mode)).collect::<Vec<_>>().join(", ")
    };
    let one_text = show(&[one]);
    let some_text = show(&some);
    assert_eq!(one_text, "f64 -> Emulated prec=fixed(40)");
    assert_eq!(some_text, "f32 -> Emulated, c64 -> Emulated");

    println!("effective: {effective}");
    println!("pedantic: {pedantic}");
    println!("reduced: {tf32}");
    println!("emulated: {emulated}");
    println!("emulated_fixed: {fixed}");
    println!("rule new: {one_text}");
    println!("rule for_types: {some_text}");
    // output:
    // effective: Effective
    // pedantic: Pedantic
    // reduced: Reduced(Tf32)
    // emulated: Emulated
    // emulated_fixed: Emulated prec=fixed(40)
    // rule new: f64 -> Emulated prec=fixed(40)
    // rule for_types: f32 -> Emulated, c64 -> Emulated
    // ANCHOR_END: policy_vocabulary_01

    // The canonical policy order and the all-output-type expansion are checked
    // here rather than shown on the page.
    assert_eq!(FixedMantissaBits::new(40).bits(), 40);
    let order: Vec<String> = ComputePolicy::ALL.iter().map(ToString::to_string).collect();
    assert_eq!(order, [
        "Effective",
        "Pedantic",
        "Performant",
        "Reduced(Tf32)",
        "Reduced(Fp16)",
        "Reduced(Bf16)",
        "Reduced(Acc16F)",
        "Emulated",
    ]);
    let all = ComputeRule::for_all(pedantic);
    assert_eq!(all.len(), OutputType::ALL.len());
    assert!(all.iter().all(|r| r.mode == pedantic));
    assert_eq!(
        show(&all),
        "f32 -> Pedantic, f64 -> Pedantic, c32 -> Pedantic, c64 -> Pedantic, f16 -> Pedantic, bf16 -> Pedantic"
    );
}

#[test]
#[cfg(any(feature = "cuda", feature = "hip"))]
fn policy_default_builtin_01() {
    // ANCHOR: policy_default_builtin_01
    use gpu::{ComputePolicy, OutputType};
    use rstsr::prelude::*;

    let device = Dev::new(0);
    assert!(device.flags().compute_fallback.is_empty());

    let a = rt::asarray((vec![1.0f32, 2.0, 3.0, 4.0], [2, 2].c(), &device));
    let b = rt::asarray((vec![5.0f32, 6.0, 7.0, 8.0], [2, 2].c(), &device));

    // No configured rule matches f32: the built-in [Effective] rule is used.
    let resolved = device.resolve_matmul_f(&a, &b).unwrap();
    assert!(resolved.is_ran(), "{:?}", resolved.verdict);
    assert!(resolved.rule_index.is_none());
    assert_eq!(resolved.policy, ComputePolicy::Effective);
    assert_eq!(resolved.output, Some(OutputType::F32));
    assert_eq!(resolved.triple, "f32 x f32 -> f32");

    let backend = if cfg!(feature = "hip") { "hip" } else { "cuda" };
    let line = resolved.trace_line(2, 2, 2, 1);
    assert!(
        line.starts_with(&format!("[rstsr-{backend} matmul] f32 x f32 -> f32 2x2x2 batch 1 built-in Effective ")),
        "{line}"
    );
    assert!(line.contains(": ran (ws "), "{line}");

    println!("rule_index: {:?}", resolved.rule_index);
    println!("policy: {}", resolved.policy);
    println!("{line}");
    // output:
    // rule_index: None
    // policy: Effective
    // [rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 built-in Effective cublasLt: ran (ws 0 B, none)
    // ANCHOR_END: policy_default_builtin_01
}

#[test]
#[cfg(feature = "hip")]
fn policy_ordered_fallback_hip_01() {
    // ANCHOR: policy_ordered_fallback_hip_01
    use gpu::{ComputeMode, ComputePolicy, ComputeRule, CudaRuntimeFlags, OutputType};
    use rstsr::prelude::*;

    // On this HIP host the first rule declines and the second rule runs.
    let mut flags = CudaRuntimeFlags::default();
    flags.compute_fallback = vec![
        ComputeRule::new(OutputType::F32, ComputeMode::emulated()),
        ComputeRule::new(OutputType::F32, ComputeMode::effective()),
    ];
    flags.trace_matmul = true; // prints one line per attempt to stderr
    let device = Dev::new(0).with_flags(flags);
    assert_eq!(device.flags().compute_fallback.len(), 2);

    let a = rt::asarray((vec![1.0f32, 2.0, 3.0, 4.0], [2, 2].c(), &device));
    let b = rt::asarray((vec![5.0f32, 6.0, 7.0, 8.0], [2, 2].c(), &device));

    // The first rule alone is declined on this host.
    let mut first_flags = CudaRuntimeFlags::default();
    first_flags.compute_fallback = vec![ComputeRule::new(OutputType::F32, ComputeMode::emulated())];
    let first_only = Dev::new(0).with_flags(first_flags);
    let blocked = first_only.resolve_matmul_shapes_f::<f32, f32, f32>(2, 2, 2, 1).unwrap();
    assert!(!blocked.is_ran());
    assert_eq!(blocked.rule_index, Some(0));
    assert_eq!(blocked.policy, ComputePolicy::Emulated);

    // Resolution walks the same rules without launching.
    let resolved = device.resolve_matmul_f(&a, &b).unwrap();
    assert!(resolved.is_ran(), "{:?}", resolved.verdict);
    assert_eq!(resolved.rule_index, Some(1));
    assert_eq!(resolved.policy, ComputePolicy::Effective);
    let line = resolved.trace_line(2, 2, 2, 1);
    assert!(line.contains("rule#1 Effective "), "{line}");
    assert!(line.contains(": ran (ws "), "{line}");

    // The real call prints the rule#0 declines and the rule#1 success to stderr.
    let product = rt::matmul_f(&a, &b).unwrap();
    assert_eq!(product.get_index([0, 0]), 19.0);
    assert_eq!(product.get_index([0, 1]), 22.0);
    assert_eq!(product.get_index([1, 0]), 43.0);
    assert_eq!(product.get_index([1, 1]), 50.0);

    println!("winning rule_index: {:?}", resolved.rule_index);
    println!("winning policy: {}", resolved.policy);
    println!("{line}");
    // stderr trace (trace_matmul = true), printed during the call above:
    // [rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#0 Emulated cublasLt: declined (cannot serve: hipBLASLt has no floating-point emulation controls)
    // [rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#0 Emulated cublasEx: declined (cannot serve: hipBLAS has no floating-point emulation controls)
    // [rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#0 Emulated cublas: declined (cannot serve: hipBLAS has no floating-point emulation controls)
    // [rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#1 Effective cublasLt: ran (ws 0 B, none)
    // output:
    // winning rule_index: Some(1)
    // winning policy: Effective
    // [rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 rule#1 Effective cublasLt: ran (ws 0 B, none)
    // ANCHOR_END: policy_ordered_fallback_hip_01
}

#[test]
#[cfg(feature = "hip")]
fn policy_exhaustion_hip_01() {
    // ANCHOR: policy_exhaustion_hip_01
    use gpu::{ComputeMode, ComputePolicy, ComputeRule, CudaRuntimeFlags, OutputType};
    use rstsr::prelude::*;

    // Only an Emulated rule is configured for f32. The list is not backfilled with Effective.
    let mut flags = CudaRuntimeFlags::default();
    flags.compute_fallback = ComputeRule::for_types([OutputType::F32], ComputeMode::emulated());
    let device = Dev::new(0).with_flags(flags);
    assert_eq!(device.flags().compute_fallback.len(), 1);
    assert_eq!(device.flags().compute_fallback[0], ComputeRule::new(OutputType::F32, ComputeMode::emulated()));

    let a = rt::asarray((vec![1.0f32, 2.0, 3.0, 4.0], [2, 2].c(), &device));
    let b = rt::asarray((vec![5.0f32, 6.0, 7.0, 8.0], [2, 2].c(), &device));

    // Resolution reports the same decline and identifies rule#0, with no route selected.
    let resolved = device.resolve_matmul_f(&a, &b).unwrap();
    assert!(!resolved.is_ran());
    assert_eq!(resolved.rule_index, Some(0));
    assert_eq!(resolved.policy, ComputePolicy::Emulated);
    assert!(resolved.driver.is_none());
    assert!(matches!(resolved.verdict, gpu::ResolutionVerdict::Declined(_)));

    // The call itself returns UnImplemented; Effective was never appended.
    let err = match rt::matmul_f(&a, &b) {
        Ok(_) => panic!("the emulated-only rule list must not run"),
        Err(err) => err,
    };
    // Error Debug text prefixes the payload with file:line and Error::Variant.
    let debug = format!("{:?}", err.inner);
    assert!(debug.starts_with("UnImplemented(\""), "{debug}");
    assert!(!debug.contains("built-in [Effective]"), "{debug}");

    // The page shows the head of the message and its first decline; the whole
    // message is asserted below.
    let payload = debug.strip_prefix("UnImplemented(\"").unwrap().strip_suffix("\")").unwrap();
    let message = payload.split_once("Error::UnImplemented : ").unwrap().1;
    let head = message.split("; tried: ").next().unwrap();
    let first_decline = message.split("; tried: ").nth(1).unwrap().split("; cublasEx").next().unwrap();

    println!("variant: UnImplemented");
    println!("message head: {head}");
    println!("first decline: {first_decline}");
    // output:
    // variant: UnImplemented
    // message head: hip matmul: no route can serve f32 x f32 -> f32 (2x2 @ 2x2, batch 1); output type f32
    // first decline: rule#0 Emulated: cublasLt: cannot serve: hipBLASLt has no floating-point emulation controls
    // ANCHOR_END: policy_exhaustion_hip_01

    // The complete message is asserted here rather than shown on the page.
    let expected = "hip matmul: no route can serve f32 x f32 -> f32 (2x2 @ 2x2, batch 1); \
        output type f32; tried: rule#0 Emulated: cublasLt: cannot serve: hipBLASLt has no floating-point \
        emulation controls; cublasEx: cannot serve: hipBLAS has no floating-point emulation controls; \
        cublas: cannot serve: hipBLAS has no floating-point emulation controls; matmul_drivers \
        MatMulDrivers(cublasLt|cublasEx|cublas|tiled|naive); workspace_policy Auto { cap: 536870912 }; \
        append a rule that accepts another arithmetic (such as ComputePolicy::Effective) to \
        `compute_fallback`, or pass one in the per-call policy list";
    let declined = match &resolved.verdict {
        gpu::ResolutionVerdict::Declined(msg) => msg.clone(),
        gpu::ResolutionVerdict::Ran => panic!("the only rule cannot run on this host"),
    };
    assert_eq!(declined, expected);
    assert!(debug.ends_with(&format!("Error::UnImplemented : {expected}\")")), "{debug}");
    // The named HIP refusals are part of the message.
    assert!(debug.contains("cannot serve: hipBLASLt has no floating-point emulation controls"), "{debug}");
    assert!(debug.contains("cannot serve: hipBLAS has no floating-point emulation controls"), "{debug}");
}

#[test]
#[cfg(any(feature = "cuda", feature = "hip"))]
fn policy_per_call_01() {
    // ANCHOR: policy_per_call_01
    use gpu::{ComputeMode, ComputePolicy, ComputeRule, CudaRuntimeFlags, OutputType, Reduction, TensorCudaMatMulAPI};
    use rstsr::prelude::*;

    // Device rule: Reduced(Tf32) for f32 outputs.
    let mut flags = CudaRuntimeFlags::default();
    flags.compute_fallback = ComputeRule::for_types([OutputType::F32], ComputeMode::reduced(Reduction::Tf32));
    let device = Dev::new(0).with_flags(flags);

    let a = rt::asarray((vec![1.0f32, 2.0, 3.0, 4.0], [2, 2].c(), &device));
    let b = rt::asarray((vec![5.0f32, 6.0, 7.0, 8.0], [2, 2].c(), &device));
    let device_rule = device.resolve_matmul_f(&a, &b).unwrap();
    assert_eq!(device_rule.rule_index, Some(0));
    assert_eq!(device_rule.policy, ComputePolicy::Reduced(Reduction::Tf32));

    // A single per-call mode (a bare ComputePolicy also converts).
    let single = a.matmul_with_policy(&b, ComputePolicy::Effective).out::<f32>();
    assert_eq!(single.get_index([0, 0]), 19.0);
    assert_eq!(single.get_index([0, 1]), 22.0);
    assert_eq!(single.get_index([1, 0]), 43.0);
    assert_eq!(single.get_index([1, 1]), 50.0);

    // A per-call ordered list: fixed 55 bits does not fit f32, so the second mode runs.
    let listed = a.matmul_with_policies(&b, [ComputeMode::emulated_fixed(55), ComputeMode::effective()]).out::<f32>();
    assert_eq!(listed.get_index([0, 0]), 19.0);
    assert_eq!(listed.get_index([0, 1]), 22.0);
    assert_eq!(listed.get_index([1, 0]), 43.0);
    assert_eq!(listed.get_index([1, 1]), 50.0);

    // The overrides applied to those calls only; the device rule is unchanged.
    assert_eq!(device.flags().compute_fallback.len(), 1);
    let after = device.resolve_matmul_f(&a, &b).unwrap();
    assert_eq!(after.rule_index, Some(0));
    assert_eq!(after.policy, ComputePolicy::Reduced(Reduction::Tf32));

    // The next plain call on the same device still uses the device rule.
    let plain = rt::matmul_f(&a, &b).unwrap();
    assert_eq!(plain.get_index([0, 0]), 19.0);
    assert_eq!(plain.get_index([0, 1]), 22.0);
    assert_eq!(plain.get_index([1, 0]), 43.0);
    assert_eq!(plain.get_index([1, 1]), 50.0);

    println!("per-call result: {:?}", vec![
        single.get_index([0, 0]),
        single.get_index([0, 1]),
        single.get_index([1, 0]),
        single.get_index([1, 1])
    ]);
    println!("device rule before: rule_index={:?}, policy={}", device_rule.rule_index, device_rule.policy);
    println!("device rule after: rule_index={:?}, policy={}", after.rule_index, after.policy);
    // output:
    // per-call result: [19.0, 22.0, 43.0, 50.0]
    // device rule before: rule_index=Some(0), policy=Reduced(Tf32)
    // device rule after: rule_index=Some(0), policy=Reduced(Tf32)
    // ANCHOR_END: policy_per_call_01
}

#[test]
#[cfg(any(feature = "cuda", feature = "hip"))]
fn policy_config_error_01() {
    // ANCHOR: policy_config_error_01
    use gpu::{ComputeMode, FixedMantissaBits, OutputType, TensorCudaMatMulAPI};
    use rstsr::prelude::*;

    let backend = if cfg!(feature = "hip") { "hip" } else { "cuda" };

    // A fixed mantissa count is valid only with Emulated.
    let mut flags = gpu::CudaRuntimeFlags::default();
    flags.compute_fallback = vec![gpu::ComputeRule::new(
        OutputType::F32,
        ComputeMode::pedantic().with_precision(FixedMantissaBits::new(40)),
    )];
    let device = Dev::new(0).with_flags(flags);
    let err = match device.resolve_matmul_shapes_f::<f32, f32, f32>(2, 2, 2, 1) {
        Ok(_) => panic!("precision with a non-emulated policy is a configuration error"),
        Err(err) => err,
    };
    // The failed condition is appended to the payload by the assertion macro.
    let precision_message = format!(
        "{backend} compute_mode: `precision` (fixed(40)) is valid only with ComputePolicy::Emulated, got policy Pedantic : self.policy == ComputePolicy::Emulated"
    );
    // Error Debug text prefixes the payload with file:line and Error::Variant; check the variant and tail.
    let debug = format!("{:?}", err.inner);
    assert!(debug.starts_with("InvalidValue(\""), "{debug}");
    assert!(debug.ends_with(&format!("Error::InvalidValue : {precision_message}\")")), "{debug}");

    // A non-Effective per-call policy for an integer output is also a configuration error.
    let a = rt::asarray((vec![1i32, 2, 3, 4], [2, 2].c(), &device));
    let b = rt::asarray((vec![5i32, 6, 7, 8], [2, 2].c(), &device));
    let int_err = match a.matmul_with_policies(&b, [ComputeMode::pedantic()]).out_f::<i32>() {
        Ok(_) => panic!("an integer output cannot use a non-Effective policy"),
        Err(err) => err,
    };
    let int_message = format!(
        "{backend} compute_mode: `output` type `i32` is an integer or non-floating type and cannot use policy Pedantic"
    );
    let int_debug = format!("{:?}", int_err.inner);
    assert!(int_debug.starts_with("InvalidValue(\""), "{int_debug}");
    assert!(int_debug.ends_with(&format!("Error::InvalidValue : {int_message}\")")), "{int_debug}");

    println!("precision error: {precision_message}");
    println!("integer error: {int_message}");
    // output:
    // precision error: hip compute_mode: `precision` (fixed(40)) is valid only with ComputePolicy::Emulated, got policy Pedantic : self.policy == ComputePolicy::Emulated
    // integer error: hip compute_mode: `output` type `i32` is an integer or non-floating type and cannot use policy Pedantic
    // ANCHOR_END: policy_config_error_01
}

#[test]
#[cfg(any(feature = "cuda", feature = "hip"))]
fn policy_capabilities_01() {
    // ANCHOR: policy_capabilities_01
    use gpu::{ComputeOpFamily, ComputePolicy, OutputType};

    // The hardware and library strings below are host- and toolkit-specific.
    let device = Dev::new(0);
    let caps = device.compute_capabilities();
    assert!(caps.supports(ComputeOpFamily::Gemm, OutputType::F32, ComputePolicy::Effective));
    assert_eq!(caps.entries.len(), ComputeOpFamily::ALL.len() * OutputType::ALL.len() * ComputePolicy::ALL.len());
    let entry = caps
        .entry(ComputeOpFamily::Gemm, OutputType::F32, ComputePolicy::Effective)
        .expect("the report covers every (op, output, policy) triple");
    assert!(entry.resolvable);
    assert!(!entry.note.is_empty());
    assert!(!caps.device_name.is_empty());
    assert_eq!(entry.op, ComputeOpFamily::Gemm);
    assert_eq!(entry.output, OutputType::F32);
    assert_eq!(entry.policy, ComputePolicy::Effective);

    println!("device_name: {}", caps.device_name);
    println!("device_arch: {}", caps.device_arch.as_deref().unwrap_or("unknown"));
    println!("compute_capability: ({}, {})", caps.compute_capability.0, caps.compute_capability.1);
    println!("cublas_version: {:?}", caps.cublas_version);
    println!("cublaslt_version: {:?}", caps.cublaslt_version);
    println!("cusolver_version: {:?}", caps.cusolver_version);
    println!("cusolver_available: {}", caps.cusolver_available);
    println!("cutensor_version: {:?}", caps.cutensor_version);
    println!("gemm/f32/Effective: resolvable={}, note={}", entry.resolvable, entry.note);
    println!("entries: {}", caps.entries.len());
    // output:
    // device_name: AMD Radeon RX 9070
    // device_arch: gfx1201
    // compute_capability: (12, 0)
    // cublas_version: Some(30800)
    // cublaslt_version: Some(100500)
    // cusolver_version: None
    // cusolver_available: true
    // cutensor_version: None
    // gemm/f32/Effective: resolvable=true, note=served by the hipBLASLt driver with the plan's compute descriptor
    // entries: 192
    // ANCHOR_END: policy_capabilities_01
}

#[test]
#[cfg(any(feature = "cuda", feature = "hip"))]
fn policy_workspace_01() {
    // ANCHOR: policy_workspace_01
    use gpu::WorkspacePolicy;

    let device = Dev::new(0);
    let before = device.gemm_workspace_bytes();
    assert_eq!(device.workspace_policy(), WorkspacePolicy::Auto { cap: 512 << 20 });

    // Resolution reports the workspace a route would ask for without allocating it.
    let auto = device.resolve_matmul_shapes_f::<f32, f32, f32>(1024, 1024, 1024, 1).unwrap();
    assert!(auto.is_ran(), "{:?}", auto.verdict);
    assert_eq!(auto.workspace_bytes, device.gemm_workspace_requirement::<f32, f32, f32>(1024, 1024, 1024, 1));
    assert!(auto.workspace_bytes <= (512 << 20));
    assert!(matches!(
        auto.workspace_sizing,
        gpu::WorkspaceSizing::Modest | gpu::WorkspaceSizing::Cap | gpu::WorkspaceSizing::None
    ));
    assert_eq!(device.gemm_workspace_bytes(), before);

    // `set_workspace_policy` mutates this device value; `with_workspace_policy` returns a twin.
    let mut fixed = device.clone();
    fixed.set_workspace_policy(WorkspacePolicy::Fixed(64 << 20));
    assert_eq!(fixed.workspace_policy(), WorkspacePolicy::Fixed(64 << 20));
    let fixed_res = fixed.resolve_matmul_shapes_f::<f32, f32, f32>(1024, 1024, 1024, 1).unwrap();
    assert!(fixed_res.is_ran(), "{:?}", fixed_res.verdict);
    assert!(fixed_res.workspace_bytes <= (64 << 20));
    assert!(matches!(fixed_res.workspace_sizing, gpu::WorkspaceSizing::Fixed | gpu::WorkspaceSizing::None));
    assert_eq!(fixed.gemm_workspace_bytes(), before);

    let none = device.clone().with_workspace_policy(WorkspacePolicy::None);
    assert_eq!(none.workspace_policy(), WorkspacePolicy::None);
    let none_res = none.resolve_matmul_shapes_f::<f32, f32, f32>(1024, 1024, 1024, 1).unwrap();
    assert!(none_res.is_ran(), "{:?}", none_res.verdict);
    assert_eq!(none_res.workspace_bytes, 0);
    assert_eq!(none_res.workspace_sizing, gpu::WorkspaceSizing::None);
    assert_eq!(none.gemm_workspace_bytes(), before);
    assert_eq!(device.gemm_workspace_bytes(), before);

    // On this HIP host these f32 effective cases report no user workspace; the policy still sets the cap.
    println!("gemm_workspace_bytes before resolution: {before}");
    println!("auto ({:?}): {} bytes, {}", device.workspace_policy(), auto.workspace_bytes, auto.workspace_sizing);
    println!(
        "fixed ({:?}): {} bytes, {}",
        fixed.workspace_policy(),
        fixed_res.workspace_bytes,
        fixed_res.workspace_sizing
    );
    println!("none ({:?}): {} bytes, {}", none.workspace_policy(), none_res.workspace_bytes, none_res.workspace_sizing);
    println!("gemm_workspace_bytes after resolution: {}", device.gemm_workspace_bytes());
    // output:
    // gemm_workspace_bytes before resolution: 0
    // auto (Auto { cap: 536870912 }): 0 bytes, none
    // fixed (Fixed(67108864)): 0 bytes, none
    // none (None): 0 bytes, none
    // gemm_workspace_bytes after resolution: 0
    // ANCHOR_END: policy_workspace_01
}

#[test]
#[cfg(any(feature = "cuda", feature = "hip"))]
fn policy_verify_01() {
    // ANCHOR: policy_verify_01
    use gpu::{ComputePolicy, CudaRuntimeFlags};
    use rstsr::prelude::*;

    // verify_compute checks fixed-point emulation readback; Effective has no readback.
    let mut flags = CudaRuntimeFlags::default();
    flags.verify_compute = true;
    let device = Dev::new(0).with_flags(flags);
    assert!(device.flags().verify_compute);

    let a = rt::asarray((vec![1.0f32, 2.0, 3.0, 4.0], [2, 2].c(), &device));
    let b = rt::asarray((vec![5.0f32, 6.0, 7.0, 8.0], [2, 2].c(), &device));

    // Effective has no mantissa readback; a passing call proves route acceptance, not engagement.
    let product = rt::matmul_f(&a, &b).unwrap();
    assert_eq!(product.get_index([0, 0]), 19.0);
    assert_eq!(product.get_index([0, 1]), 22.0);
    assert_eq!(product.get_index([1, 0]), 43.0);
    assert_eq!(product.get_index([1, 1]), 50.0);

    let resolved = device.resolve_matmul_f(&a, &b).unwrap();
    assert!(resolved.is_ran(), "{:?}", resolved.verdict);
    assert_eq!(resolved.policy, ComputePolicy::Effective);
    assert!(resolved.verified.is_none());
    let line = resolved.trace_line(2, 2, 2, 1);
    assert!(!line.contains("verified="), "{line}");

    println!("verify_compute: {}", device.flags().verify_compute);
    println!("policy: {}", resolved.policy);
    println!("verified: {:?}", resolved.verified);
    println!("{line}");
    // output:
    // verify_compute: true
    // policy: Effective
    // verified: None
    // [rstsr-hip matmul] f32 x f32 -> f32 2x2x2 batch 1 built-in Effective cublasLt: ran (ws 0 B, none)
    // ANCHOR_END: policy_verify_01
}

#[test]
#[cfg(any(feature = "cuda", feature = "hip"))]
fn policy_trace_01() {
    // ANCHOR: policy_trace_01
    use gpu::{ComputeMode, ComputeRule, CudaRuntimeFlags, MatMulDrivers, OutputType, Reduction};

    let backend = if cfg!(feature = "hip") { "hip" } else { "cuda" };

    // Force the in-house tiled route so the trace line is deterministic on this host.
    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = MatMulDrivers::TILED;
    let device = Dev::new(0).with_flags(flags);
    let built_in = device.resolve_matmul_shapes_f::<f32, f32, f32>(4, 4, 8, 1).unwrap();
    assert!(built_in.is_ran(), "{:?}", built_in.verdict);
    let built_in_line = built_in.trace_line(4, 8, 4, 1);
    assert_eq!(
        built_in_line,
        format!("[rstsr-{backend} matmul] f32 x f32 -> f32 4x8x4 batch 1 built-in Effective tiled: ran (ws 0 B, none)")
    );

    // A declared rule is labelled rule#i; the policy is the mode that was resolved.
    let mut flags = CudaRuntimeFlags::default();
    flags.matmul_drivers = MatMulDrivers::TILED;
    flags.compute_fallback = ComputeRule::for_types([OutputType::F32], ComputeMode::reduced(Reduction::Tf32));
    let device = Dev::new(0).with_flags(flags);
    let ruled = device.resolve_matmul_shapes_f::<f32, f32, f32>(4, 4, 8, 1).unwrap();
    assert!(ruled.is_ran(), "{:?}", ruled.verdict);
    assert_eq!(ruled.rule_index, Some(0));
    let ruled_line = ruled.trace_line(4, 8, 4, 1);
    assert_eq!(
        ruled_line,
        format!(
            "[rstsr-{backend} matmul] f32 x f32 -> f32 4x8x4 batch 1 rule#0 Reduced(Tf32) tiled: ran (ws 0 B, none)"
        )
    );

    println!("{built_in_line}");
    println!("{ruled_line}");
    // output:
    // [rstsr-hip matmul] f32 x f32 -> f32 4x8x4 batch 1 built-in Effective tiled: ran (ws 0 B, none)
    // [rstsr-hip matmul] f32 x f32 -> f32 4x8x4 batch 1 rule#0 Reduced(Tf32) tiled: ran (ws 0 B, none)
    // ANCHOR_END: policy_trace_01
}
