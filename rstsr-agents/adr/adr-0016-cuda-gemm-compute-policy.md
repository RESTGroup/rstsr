---
sidebar_label: 0016 - CUDA GEMM compute policy
sidebar_position: 16
rstsr_meta:
  date: 2026-12-13
  rstsr_version: "0.10.4"
  ai_generated: true
---

# ADR 0016 - CUDA GEMM compute policy: runtime rules and a workspace budget

*Accepted 2026-12-13.*

*Amended 2026-12-14 by ADR-0017: `Reduced(Tf32)` now fits a `c32` output as well as `f32` on the
GEMM routes (cuBLAS serves the complex TF32 compute type), matching the BLAS-3 gate.*

## Context

`rstsr-cuda` exposed compute modes as type-level selections: a caller named a mode through a type
parameter and a trait, and only an `f32` output had the full set (plain, TF32, FP16, BF16). A
`f64` or complex product had no way to request the vendor's floating-point emulation, and a mode
the selected route could not honour was silently replaced by native arithmetic. The cuBLASLt
workspace was a fixed 32 MiB per stream and the classic handle was given none, so an algorithm that
needed more either declined or allocated inside the library, where an out-of-memory failure is
invisible to the caller. There was no way to ask, before a launch, which rule and route a product
would take.

## Decision

1. **A runtime vocabulary, keyed by the output storage type.** `compute_mode` defines `OutputType`,
   `ComputePolicy` (`Effective`, `Performant`, `Pedantic`, `Reduced(Reduction)`, `Emulated`),
   `ComputeMode` (a policy plus an optional `FixedMantissaBits`), and `ComputeRule` (an output type
   plus a mode). `CudaRuntimeFlags::compute_fallback` is an ordered `Vec<ComputeRule>`.

2. **Ordered fallback, explicit exhaustion.** A call collects the rules whose output type matches
   exactly and tries them in order; an empty match uses the built-in `Effective`, and `Effective` is
   never appended to a non-empty list. The first rule an enabled route can honour wins. A rule that
   does not fit advances silently; exhausting the list is an error that names the triple, the output
   type, every rule with its reason, and the `matmul_drivers` and workspace knobs.

3. **Per-call entries.** `matmul_with_policy`, `matmul_with_policies` and the `_policy` forms of
   `matmul_with_output` and `matmul_from` replace the device rules for that call's output type. The
   two allocating entries return a builder completed by `MatMulWithPolicy::out::<TC>()` or its
   fallible form `out_f`, so a mixed-storage product can name its output type; the entries writing
   into a caller-provided tensor have fallible `_f` twins.

4. **A workspace policy, not a constant.** `WorkspacePolicy::{Auto { cap }, Fixed(bytes), None}`
   defaults to `Auto { cap: 512 MiB }`; `WorkspaceOom::{Fail, Shrink { floor, steps }}` defaults to
   `Fail`. The buffer is per stream and grow-only. cuBLASLt is queried in two tiers, 32 MiB first
   and the cap only when the modest tier finds nothing or (for `Performant`) lacks the emulation
   capability bit. The classic and `cublasGemmEx` routes take the modest tier for ordinary rules and
   the whole cap for emulation. The buffer is attached to the classic handle for one call only; a
   stream reset returns the handle to the library's default workspace pool, and `(NULL, 0)` is never
   attached.

5. **Capability enforcement at run time.** The loaded libraries and the device decide whether a rule
   fits: an in-crate symbol lookup, the loaded cuBLAS/cuBLASLt version, the device compute
   capability, and the cuBLASLt algorithm capability bit. `Emulated` requires an emulation-capable
   algorithm; cuBLASLt's "no emulation-capable algorithm within the cap" is final for that rule and
   is not bypassed by the classic entries.

6. **Opt-in verification and non-launching resolution.** `verify_compute` wires a
   sentinel-initialized device slot into the fixed-point emulation controls, synchronizes once per
   call, and fails if emulation did not run or a fixed mantissa count was not honoured; the trace
   records `verified=<bits>`. `resolve_matmul` and its `_as`, `_with_policies`, `_shapes` and
   `gemm_workspace_requirement` variants report the rule, route, workspace and verdict without
   launching or allocating. `trace_matmul` prints one line per route attempt.

## Considered

- **Keep the type-level modes.** Rejected: they cannot express `f64` and complex fixed-point
  emulation, cannot be replaced per call without a second vocabulary, and force a mode type
  parameter through the linalg entries.
- **Control emulation through environment variables only.** Rejected: the setting is process-global,
  not per device or per call, cannot be inspected before a launch, and is already the source of the
  environment sensitivity that `Effective` has.
- **Silent fallback with a warning.** Rejected: a warning is not a contract, and the ordered list is
  the caller's declared fallback. A configured list that cannot be served fails; the trace and the
  resolution entry are the observability, and no warnings are emitted.

## Consequences

- The good: a policy is one value for every output type, per call or per device; emulation cannot
  silently degrade; the workspace is a budget rather than a constant; the resolution entry makes a
  policy testable before it runs.
- `Effective` remains environment-sensitive, because it deliberately touches no cuBLAS control.
  `Pedantic` sets its control explicitly and is the environment-proof choice.
- `CudaRuntimeFlags` is no longer `Copy`; device values clone their flags, and `same_device` compares
  the flags as stored.
- cuBLASLt is the definitive arbiter of `Emulated` on every shape it can express: when it reports
  that no emulation-capable algorithm fits the budget, the rule ends rather than falling through to
  `cublasGemmEx` or the classic entries, even though a small non-zero budget can make the classic
  route emulate. That keeps "`Emulated` means emulated" true, at the cost of a rule that might have
  been served elsewhere.
- `Emulated` is hardware- and library-dependent: BF16x9 `f32` needs compute capability 10.0/10.3,
  and fixed-point `f64`/`c64` needs compute capability 8.0+ and cuBLAS 13.0+. The classification can
  change with a driver or toolkit upgrade.
- The workspace is per stream, so the real ceiling is `streams x cap`; a release returns the buffer
  to the stream's pool, and a grow-only buffer can keep a large allocation alive until it is
  released.
