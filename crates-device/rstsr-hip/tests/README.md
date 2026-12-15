# rstsr-hip tests

This crate has two shared conformance entries, one HIP development entry, and one
issue-regression entry:

| Target | Body | Notes |
|---|---|---|
| `entry_row_hip` | `core_func/` + `test_utils/` (whole-directory symlinks from `rstsr-core/tests/`) | row-major `TESTCFG`; the selected shared files are declared in `entry_row_hip.rs` |
| `entry_linalg_hip` | `linalg_func/` (per-file symlinks from `rstsr-blas-traits/src/blas_tests_impl/linalg_func/`) | the shared `rt::linalg` body for the entries HIP implements |
| `entry_develop` | `entry_develop/` (HIP-owned) | HIP-specific expected refusals, the c32 manifest complex-eigh regression, GEMM workspace selection, the hipTensor baseline-plan probe, and the two-GPU ordinal/copy tests |
| `tests_issues` | `issues/` | backend regressions; currently `issue_189` (native generated-kernel artifacts, using `RSTSR_HIP_*`) |

The HIP entries mirror the `rstsr-cuda` topology. Shared `core_func` and `test_issues` bodies are
only compiled through the explicit selection in the entry; a missing trait implementation is a
compile error and runtime `TESTCFG` skips cannot hide it.

Run the entries on a HIP machine with one test thread and the ROCm loader path:

```bash
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test entry_row_hip -- --test-threads=1
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test entry_linalg_hip -- --test-threads=1
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test tests_issues -- --test-threads=1
```

`entry_develop` needs the same one-thread / loader-path invocation:

```bash
LD_LIBRARY_PATH=/opt/rocm/lib cargo test -p rstsr-hip --test entry_develop -- --test-threads=1
```

## Runtime skips

`entry_row_hip` skips `reduction::custom_argmax_nan::test_nan_skipped` and
`reduction::custom_argmin_nan::test_nan_skipped`: their strided arg-reduction layout is not
supported by the generated kernel (same reason as the CUDA entry).

## Expected HIP refusals

- `Emulated` and `Reduced` compute policies are refused on the affected families: hipBLAS,
  hipBLASLt and hipSOLVER expose no matching math-mode/emulation controls, and hipTensor has no
  FP32/FP64 emulation path. For hipSOLVER, `Effective` is the only accepted policy; `Pedantic`
  and `Performant` are refused as well.
- Complex Hermitian factorizations needing `Xhetrf` are refused (`UnImplemented`); they are never
  routed through the symmetric `?sytrf` entry.
- `c64` `ldl`/`solve_symmetric` are omitted from the shared `func_c64` body because the Hermitian
  path needs `Xhetrf`; the complex-symmetric control remains in `entry_develop`.
- `f64` `solve_symmetric` with a right-hand side is refused with `UnImplemented`: hipSOLVER
  `Xsytrs` returns NaN, while the factor-only (`nrhs == 0`) path and factors themselves are
  correct. The shared `func_f64` body omits `solve_symmetric`; `entry_develop` covers the
  refusal, input preservation, and the factor-only control.
- hipTensor is optional (off by default). The ordinal slot performs one cached baseline probe:
  real descriptors for a minimal f32 1x1 contraction, a plan preference and a workspace-free plan,
  with no device buffer or launch. A descriptor, preference or plan failure (`ARCH_MISMATCH`,
  `NOT_SUPPORTED`, ...) makes `cutensor_wrap::handle::is_available()` false, so `einsum` and
  `tensordot` decline with `UnImplemented` before any work, leave a supplied output untouched and
  allocate no stream workspace. On `gfx1201` the probe fails at contraction-descriptor creation
  (`ARCH_MISMATCH`). Per-call library errors remain for every dtype and operation after a passing
  probe; no CPU fallback exists. `compute_capabilities()` uses the same cached ordinal probe: on
  HIP `cutensor_version` is set only when the baseline plan probe passes, and every
  `ComputeOpFamily::Cutensor` row is non-resolvable when it fails. `entry_develop::test_hiptensor`
  asserts the actual probe result, the capability report, and, if the probe unexpectedly passes,
  runs an exact small contraction instead of hiding it.

## Complex eigh on HIP

hipSOLVER's complex eigensolvers do not ignore the imaginary part of the diagonal of `A` the
way LAPACK does. On the shared manifest fixtures, whose diagonal entries have nonzero imaginary
parts, that produced wrong `c32`/`c64` eigenvalues even when the referenced triangle was
Hermitian. HIP zeroes the imaginary part of the packed `A` diagonal on the device before
standard `Xsyevd` and typed generalized `sygvd` calls. The canonicalization is HIP-only (CUDA is
unchanged), does not touch `B`, and does not mirror the unreferenced triangle. It runs after the
workspace/query and pack steps and just before the eigensolver call, so refusal and allocation
errors do not alter the caller first.

The shared `func_c64` `eigh`, `eigvalsh`, and `generalized_eigh` modules are enabled.
`entry_develop` adds the same manifest fixtures for `c32` standard and generalized cells (the
1024 standard matrix, the 128-leading-block generalized pencils, both triangles, all `itype`s,
and both row- and column-major storage). No complex-eigh capability guard remains; `ldl` and
`solve_symmetric` remain the c64 linalg exclusions above. The compute-policy gate above still
applies; this section adds no eigh capability guard.

## GEMM workspace selection

On HIP, the classic typed GEMM and `cublasGemmEx` routes request and use zero user workspace; the
`hipBLASLt` route keeps its workspace. A user workspace supplied to hipBLAS can corrupt a later
`GemmEx` result (the last K term is dropped after an earlier 1D call), so the driver resolution
reports the zero workspace for classic/`GemmEx`. `entry_develop` checks the reported requirement
and the original `cho_factor` / fingerprint / upper-residual sequence.

## Two-GPU tests

`entry_develop::test_multi_device` tests HIP's two visible logical ordinals (respecting
`HIP_VISIBLE_DEVICES`, with no PCI-order assumption). With fewer than two visible devices it skips
with a message; `RSTSR_HIP_REQUIRE_TWO_GPUS=1` makes that a hard failure. On success it prints both
ordinals, device names and `gfx` architectures, runs every assertion, and prints
`RSTSR_HIP_TWO_GPU_PASS` only after all assertions.

The test covers distinct canonical contexts/default streams and allocation-stream ordinals,
independent different matmul and generated-kernel work (distinct kernel functions/resources) with
host checks, source/sentinel isolation, mixed-ordinal arithmetic `DeviceMismatch`, same-ordinal
zero-copy `change_device`/`to_device` and cross-ordinal `change_device` refusal, exact `to_device`
and `into_device` copies in both directions (borrowed sources unchanged), pending source work on a
fresh stream, per-stream linalg poison isolation, same-ordinal events and cross-ordinal event
record/wait refusal, and no `alloc_trace` leak.

HIP contexts are per ordinal. Cross-ordinal `to_device`/`into_device` copy through the raw peer D2D
path after synchronizing the source stream; the destination's stream is synchronized when the copy
returns. Peer access is queried/enabled only if the driver reports it as not enabled, and an
unavailable/failed peer copy is a named `DeviceError` (the fresh destination is dropped, no partial
output escapes, and there is no host staging). Same-ordinal transfers keep event ordering. Public
cross-ordinal event `record_f`/`wait_f` fail early with `DeviceMismatch`.

## Hardware notes

Known device/library limitations are reported as declines, not hidden with retries or host
fallbacks. The generated-kernel entry test uses `RSTSR_HIP_ARCH` and `RSTSR_HIP_CACHE_DIR`; the
cache is separate from CUDA (`rstsr/hip`).
