---
sidebar_label: 0017 - CUDA linalg and cuTENSOR compute policy
sidebar_position: 17
rstsr_meta:
  date: 2026-12-14
  rstsr_version: "0.10.4"
  ai_generated: true
---

# ADR 0017 - CUDA linalg and cuTENSOR compute policy: one vocabulary, per-family gates

*Accepted 2026-12-14.*

## Context

ADR-0016 gave the GEMM routes a runtime compute policy: a `ComputeRule` list keyed by the output
storage type, ordered fallback, explicit exhaustion, a workspace budget and a non-launching
resolution entry. The rest of the CUDA backend kept its own, older arrangements:

- `trsm` set no cuBLAS control at all, on the strength of a measurement that `?trsm` was
  bit-identical under the default, pedantic and TF32 modes — a measurement true of the small
  shapes tried and false of large ones, as a probe on CUDA 13.4 showed (`Strsm`/`Ctrsm` honour
  TF32 from `N = 1024`; `Dtrsm`/`Ztrsm` return the fixed-point emulated result).
- the cuSOLVER drivers never touched the library's math mode, and the handle had no lock, so a
  math mode could not have been set safely per call.
- cuTENSOR carried two standalone flags (`cutensor_compute_32f`, `cutensor_compute_64f`) with their
  own enums, silently downgraded `Complex<f32>` to the strict descriptor, retried a declined
  emulation on the strict descriptor, and had no way to express the vendor's FP64 emulation.
- no entry could answer "does policy P fit output O on this machine" without launching.

The maintainer asked for the follow-up to be rule-based rather than performance-based: the
backend is to admit a HIP implementation later, and a policy tuned to one laptop GPU (or to
scientific-compute cards such as H100) would be overfit to hardware that will not be there.

## Decision

1. **One vocabulary, keyed by the output storage type.** `compute_fallback` is the only compute
   policy list; `trsm`, every cuSOLVER driver call and every cuTENSOR contraction step resolve it
   with the same `resolve_rules_for_output` ordering the GEMM routes use (exact output match, the
   built-in `[Effective]` when nothing matches, `Effective` never appended, exhaustion an error
   naming every attempt). `ComputeOpFamily { Gemm, Blas3, Cusolver, Cutensor }` names the family a
   verdict is about; there is no per-routine vocabulary.

2. **Arithmetic policies and procedure policies are different kinds, and only arithmetic needs
   proof.** `Pedantic`, `Reduced` and `Emulated` name an arithmetic outcome; `Effective` and
   `Performant` name a procedure (touch nothing / ask the vendor's `PERFORMANT` strategy) and commit
   to no outcome. Consequences:
   - an arithmetic policy fits only on positive vendor proof. A status-success is not proof.
     `Emulated` on cuTENSOR is admitted only when the plan asks for a positive workspace (a
     zero-workspace plan is the library's native fallback) — an admission check, not a readback,
     so `verify_compute` still declines it as it declines cuSOLVER's; `Emulated` on cuBLASLt GEMM
     only on the algorithm's emulation capability bit.
   - `Performant` fits only where a vendor `PERFORMANT` strategy constant exists (cuBLAS,
     cuBLASLt, cuSOLVER) and never on cuTENSOR, which has none. It is never proof-checked and never
     refused by `verify_compute` or `WorkspacePolicy::None`. On the two handle-mode families the
     strategy applies to an emulated math mode, so `Performant` there also needs the emulation
     capability and sets that mode; without it the rule does not fit, where the GEMM routes answer
     with native arithmetic instead.
   - `Pedantic` asks for the strictest mode the family names and declines when it cannot be set:
     BLAS-3 takes `CUBLAS_PEDANTIC_MATH`, the pedantic compute type of a typed call, and declines
     without `cublasSetMathMode`; cuSOLVER names no pedantic mode, so the rule pins
     `CUSOLVER_DEFAULT_MATH` and declines without `cusolverDnSetMathMode`.

3. **One shared gate per family.** `cublas_wrap::gate::blas3_controls`,
   `cusolver_wrap::gate::cusolver_controls` and `einsum::flags::cutensor_controls` are pure
   functions of `(output, mode, flags, runtime facts)`, called by the drivers and by
   `compute_capabilities()` alike. The gates encode vendor-documented requirements only — compute
   capability thresholds and library-version thresholds — and no per-card table, no runtime
   query of the hardware beyond the compute capability, and no performance input.

4. **The handle is the control surface for BLAS-3 and cuSOLVER, and it is locked.** cuSOLVER's
   handle gained a mutex over its arithmetic controls (`CusolverHandle::lock`) and a scope
   (`with_compute_scope`: math mode, emulation strategy, fixed-point mantissa, restored on exit);
   the missing entries of older toolkits are cfg-gated from the build's toolkit version and probed
   per symbol, so a missing entry is "this rule does not fit", never a native call. `trsm` runs
   under the existing `with_compute_scope` with the controls its rule names.

5. **The two families differ exactly where their control surfaces differ.** `trsm` has the
   fixed-point mantissa readback, so `verify_compute` verifies it and `WorkspacePolicy::None`
   refuses an emulation it cannot give a workspace. cuSOLVER has no readback, so `verify_compute`
   *declines* `Emulated` rather than running an unverifiable emulation, and `WorkspacePolicy::None`
   does not refuse it: the LAPACK work buffer is the routine's own, queried per call (ADR-0013's
   memory contract), independent of the GEMM workspace policy.

6. **cuTENSOR joins the workspace policy.** The standalone `cutensor_workspace_bytes` is gone; a
   per-stream slot grows lazily to the plan's requirement under `WorkspacePolicy`, with
   `WorkspaceOom::Shrink` replanning through the plan cache. The plan cache is keyed at the cap.
   The admission check of an emulated contraction is the plan's `required_workspace > 0`, checked
   before anything is enqueued, so a declined rule leaves the output untouched; there is no
   readback, so `verify_compute` declines the policy.

7. **Per driver call, not per entry.** A composite entry (`qr`, `cho_solve`, `pinv`,
   `matrix_power`) resolves the rules at each driver call it makes, so a rule that fits one
   routine and not the next fails the second rather than serving both at the lower arithmetic.

8. **`compute_capabilities()`.** `DeviceCuda::compute_capabilities()` and `_f` return a
   host-only snapshot — device name, compute capability, loaded library versions and one
   `CapabilityEntry` per `(family, output, policy)` with `resolvable` and a note — built from the
   shared gates: no launch, no allocation, no heuristic query. `resolvable` means the gate admits
   the call; it is not a promise of engagement or of speed. `trace_linalg` (default `false`)
   prints one line per linalg driver attempt in the shape of `trace_matmul`.

9. **Engagement is the vendor's, per routine.** A fitted arithmetic policy promises the control was
   set and the call is within the policy's tolerance, not that every routine computed with that
   arithmetic. The vendor engages a handle mode per routine and per toolkit; no per-routine table
   is kept, and a routine left native under a mode is the vendor's classification.

## Considered

- **A performance-derived policy** (choose the fastest policy per card from measurements).
  Rejected by the maintainer: it overfits to the probe hardware, is invalid on cards with a
  different balance (H100), and will not transfer to a HIP backend. Rules are derived from
  vendor-documented capability; performance is never an input.
- **A per-routine engagement table** (record which cuSOLVER routines honour which mode, measured on
  this machine). Rejected: it is a per-card table in disguise, it rots with every toolkit, and the
  gate's job is to admit what the vendor documents. The probe's findings are cited as labelled
  illustrations in the documentation, never as rules.
- **Extending the GEMM gate to BLAS-3 by sharing its code path.** Rejected: the GEMM routes have a
  per-call compute descriptor (cuBLASLt) or compute type (`cublasGemmEx`) with a capability bit;
  BLAS-3 and cuSOLVER have only a handle mode. The shared part — the capability thresholds, the
  workspace plan, the readback — was extracted into `cublas_wrap::gate` and reused; the
  per-family decision stayed separate.
- **Refusing `Emulated` on cuSOLVER outright** (no readback, so it can never be verified).
  Rejected: the policy is a request to set a vendor control, `verify_compute` is the opt-in to
  demand proof, and the right behaviour is to decline the combination that cannot be honoured
  while serving the policy when proof is not asked for.
- **Keeping the standalone cuTENSOR flags alongside `compute_fallback`.** Rejected: two
  vocabularies for one concept, a second silently-downgrading path, and no way to express the
  FP64 emulation in the GEMM vocabulary.
- **Mapping cuTENSOR's `9X16BF`/`4X16F` and `16F`/`16BF` for complex inputs.** Rejected on the
  vendor's table and on measurement: the former silently run TF32 on Blackwell, the latter have no
  complex row. `Reduced(Fp16 | Bf16)` is an `f32`-output policy on cuTENSOR.
- **Fitting `Performant` on the handle-mode families without the emulation capability** (answer
  with native arithmetic, as the GEMM routes do, so one rule serves every family). Rejected by the
  maintainer: the fallback belongs in the caller's rule vector — `[Performant]` alone then fails
  the driver call that cannot serve it, and the caller names `Effective` or `Pedantic` after it.
  The two strengths of `Performant` are documented in `linalg/doc.md` instead of unified.

## Consequences

- The good: one policy list drives GEMM, `trsm`, cuSOLVER and cuTENSOR; no path silently changes
  arithmetic; the capability report answers "would it fit" before anything runs; the gates are
  pure and unit-tested per table cell.
- `Performant` is honest: it may answer with native arithmetic, by definition, and the trace
  shows the strategy it set. `Pedantic` on BLAS-3/cuSOLVER promises no looser than the default,
  not bitwise identity.
- `Emulated` on `f32` needs compute capability 10.0/10.3 (BF16x9) and is refused on Ampere,
  Hopper and the 12.0 cards; `Emulated` on `f64`/`c64` needs compute capability 8.0 (fixed point)
  or 9.0 (cuTENSOR's `8XINT8`). The classification can change with a driver or toolkit upgrade.
  The BF16x9 requirement is the vendor's enumeration, not a range, so a capability NVIDIA
  documents later must be added to the gate's list or the rule refuses it.
- The cuSOLVER handle is locked across a driver call; two threads on one stream's handle serialize
  on the controls, as they already did on cuBLAS.
- The cuTENSOR workspace is per stream and grow-only under the cap; the real ceiling is
  `streams x cap`, and a release returns the buffer to the stream's pool.
- The upstream cuBLAS advisory (≤ 13.10 except 13.8.2 may give incorrect `c64` fixed-point results
  with a fixed mantissa) is a documentation note; no version check is encoded.
- ADR-0013's statement that `trsm` asks for no math mode is superseded by this decision; its
  memory contract (the per-call LAPACK work buffer) is unchanged and is what keeps cuSOLVER
  independent of `workspace_policy`.
