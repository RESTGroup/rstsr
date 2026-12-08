---
sidebar_label: 0015 - CUDA NVRTC CUBIN
sidebar_position: 15
rstsr_meta:
  date: 2026-12-08
  rstsr_version: "0.10.4"
  ai_generated: true
---

# ADR 0015 - CUDA generated kernels: CUBIN default, PTX opt-in

## Context

`rstsr-cuda` compiles its generated CUDA C at runtime through NVRTC. It
originally asked NVRTC for PTX and let the driver JIT it. NVRTC 12.6 and 12.8
emit PTX ISA 8.5 and 8.7; a driver from the 550 branch supports at most PTX
8.4. The result is `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` at first use, even
though the toolkit and driver otherwise work together. Issue #189 is that
failure on `rstsr_matmul_mirror` and `rstsr_index_select`; the reporter
confirmed that NVRTC's CUBIN output loads on the same machine.

CUBIN has a different compatibility rule: a CUBIN for `sm_X.y` loads on
`sm_X.z` with `z >= y`, and never across major versions. PTX is
forward-compatible within the driver's PTX ISA limit, but that limit is
exactly what failed. The two artifacts therefore answer different questions:
CUBIN fixes the native-device load, while PTX remains the forward-compatible
and diagnostic path.

CuPy's CUDA compiler is the reference: it uses CUBIN by default and exposes
`CUPY_COMPILE_WITH_PTX=1` as the opt-in. This project is unreleased and stays
alpha, so a default change does not need a compatibility staging release.

## Decision

1. **CUBIN is the default for native-arch generated kernels.** `rstsr-cuda`
   asks NVRTC for `sm_<major><minor>` and loads `nvrtcGetCUBIN` output through
   `cuModuleLoadData` (cudarc's `Ptx::from_binary`). PTX remains available by
   explicit request. No driver-version probe; CUBIN either loads or returns a
   normal driver error.

2. **One selector: `RSTSR_CUDA_ARCH`.** Accepted values are `auto`, `cubin`,
   `ptx`, `sm_XY`, and `compute_XY`. Unset and `auto` use the native `sm_`
   CUBIN; `cubin` forces the native CUBIN; `ptx` uses native `compute_` PTX;
   `sm_XY`/`compute_XY` force an explicit target. It is read once per process
   at the first generated kernel, with no programmatic setter. Empty is
   `auto` silently; an unparsable value warns once and falls back to `auto`.
   The name is kept because `sm_` and `compute_` are NVRTC's spellings and the
   arch matrix already uses it; its documented meaning is target plus artifact.

3. **`auto` caps to NVRTC, and explicit targets may cross-compile.** `auto`
   uses the exact native arch when `nvrtcGetSupportedArchs` lists it. If the
   device is newer than NVRTC, it compiles PTX for NVRTC's highest supported
   arch and warns. If the device is older than every supported arch, it
   errors. Explicit `cubin` fails when NVRTC cannot target the device;
   explicit `sm_`/`compute_` are allowed even when they cannot load here, with
   a "will not load on this device" warning, because the arch matrix needs
   them.

4. **The compile helper is local.** cudarc's safe `Program::compile` only
   returns PTX. A private `kernel::compile` module owns every raw NVRTC call:
   the program, the version and supported-arch queries, and
   `nvrtcGetCUBIN`/`nvrtcGetCUBINSize`; `unsafe` stays there. It checks the
   program log and an empty CUBIN. No cudarc upstream change and no
   `nvcc`/`ptxas` subprocess; the helper itself stays private.

5. **Cache format.** `FORMAT_VERSION` becomes 5 and the NVRTC version enters
   the cache key; the resolved target is already hashed, so `auto` and `cubin`
   share a native-`sm_` entry and `ptx` and `compute_<device>` share a
   `compute_` entry. CUBIN is stored as `.cubin`, PTX as `.ptx`; old entries
   are not deleted. `RSTSR_CUDA_LOG=1` prints one first-kernel diagnostic line
   per ordinal. The canonical record is this ADR; the stale user guide is not
   updated.

6. **The kernel facade is public.** `kernel::{KernelKey, KernelArch,
   make_key}` and `CudaOrdinalObj::kernel_function` are public for crates
   that depend on `rstsr-cuda`, and `cudarc` is re-exported so callers can
   name `CudaFunction`. They share the per-ordinal memory cache, the resolved
   target, the disk cache and the process-wide `RSTSR_CUDA_ARCH` /
   `RSTSR_CUDA_CACHE*` policy. `KernelKey` is `#[non_exhaustive]` and
   constructed through `make_key`; the facade adds no cache or compiler of
   its own.

## Considered

- **Keep PTX as the default.** Rejected: it preserves the #189 failure on
  current toolkits with older drivers, which is the bug being fixed.
- **Ship CUBIN opt-in first, flip later.** Rejected for an alpha crate: the
  backward-compatibility reason for staging is gone, and the two commits keep
  the flip revertible without a second release.
- **Use cudarc's safe compiler and accept PTX.** Rejected: it cannot emit
  CUBIN, and adding it upstream would put a CUDA-version-specific surface in a
  dependency for one call site.
- **Probe the driver version and choose PTX/CUBIN automatically.** Rejected:
  there is no reliable driver-to-PTX-ISA table to maintain, and CUBIN either
  loads or reports a normal driver error.
- **Add a public compile API or extra knobs.** Rejected: the selector is a
  deployment surface, not a library feature; PCH, nvcc `--generate-code`,
  extra cache modes, and an automatic cache prune are out of scope.

## Consequences

- The first native kernel per cache key now runs NVRTC's CUBIN backend
  (including ptxas), which is slower than PTX emission; subsequent processes
  load the cached CUBIN without JIT.
- CUBIN is arch-specific. A cache moved between different major devices, or a
  `sm_` cross-compile target, will not load; `auto` recompiles per device and
  `ptx`/`compute_` remain the portable option.
- A toolkit upgrade invalidates the cache through the NVRTC-version key. Old
  `.ptx`/`.cubin` files remain on disk until manually removed.
- `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` now means the explicit PTX path was
  chosen (or `auto` had to fall back to PTX); the error names the NVRTC cap
  and the driver's PTX-ISA limit when `auto` capped, quotes the
  `RSTSR_CUDA_ARCH` value it saw, and points at `RSTSR_CUDA_ARCH=cubin`/unset
  otherwise.
- Compilation is not locked per key or across processes. Two threads or MPI
  ranks may compile the same cold key at the same time; each writes through a
  temporary file and an atomic rename, so the cache stays correct and later
  processes hit one entry.
- The `book/` user guide is stale and deliberately unchanged; this ADR is the
  canonical documentation of the behavior.
