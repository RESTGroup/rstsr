---
name: test-device
description: Wire and author tests in a device crate (crates-device/*) - CPU BLAS entry binaries, symlink sets, blas_tests_impl conformance bodies, dedicated-file exceptions, the non-BLAS CUDA/HIP entry shape, and local run specifics (RSTSR_DEV, --test-threads=1). Policy in rules/testing.md; structure rationale in ADR-0012.
---

# test-device: device-crate testing

Policy (categories, tiers, regression mandate) lives in `rules/testing.md`;
why the sharing is shaped this way, in ADR-0012. This skill is the mechanics
for the CPU BLAS crates `crates-device/rstsr-{openblas,mkl,blis,aocl,kml,accelerate}`,
the non-BLAS shape `rstsr-cuda` and `rstsr-hip` follow instead, and the
checklist a new device follows.

## Entry set

Every CPU BLAS device crate's `tests/` carries:

| Target | Body | Source |
|---|---|---|
| `entry_row_<device>` | `core_func/` + `test_utils/` + `test_issues/` | symlinked from `rstsr-core/tests/` |
| `tests_driver_impl` | `driver_impl/` | symlinked from `rstsr-blas-traits/src/blas_tests_impl/` |
| `tests_linalg_func` | `linalg_func/` (feature `linalg`) | same source |

CUDA and HIP do not use this table: they keep a `src/driver_impl/` tree
(`rstsr-cuda` owns it, `rstsr-hip` symlinks the CUDA source under ADR-0018),
symlink the `linalg_func` files they implement one by one, and expose
`entry_row_<device>`, `entry_linalg_<device>`, `entry_develop` and `tests_issues`
instead, with no `tests_driver_impl` / `tests_linalg_func` target. That shape is
specified in `rules/testing.md` "Adding a new entry" and summarized under
"Adding a new device" below.

- The entry file is a real file: `type DeviceType` (= the crate's device),
  `static TESTCFG` (row-major default; skip list for genuine device
  divergences), `mod` declarations, and the dev-dependency on the facade
  `rstsr` crate (`rstsr-test-manifest` for the conformance entries' golden
  data).
- Conformance entries alias `pub use rstsr_<device>::DeviceX as DeviceBLAS;`
  so the shared BLAS bodies compile unchanged.
- Symlink individual files of the BLAS bodies (as today), not the whole tree,
  so a dedicated-file exception can replace one file.

## Dedicated-file exception

Replace a symlinked file with a real file only when device semantics genuinely
differ (precedent: KML `driver_impl/f64/gesvd.rs` - non-unique U at zero
singular values). Keep everything else symlinked, and record the exception in
the crate's `tests/README.md`. Every crate's `tests/README.md` lists its entry
set and all divergences; create or update it with any change here.

## Backend-specific regressions

A bug that only manifests on one backend goes in the device crate's own
`tests/issues/` (real files, `tests_issues.rs` entry; OpenBLAS is the worked
example - `issue_45`, `issue_blas3_view_layout`, ...). Core issues do NOT go
here: they live in rstsr-core's `test_issues/` body, which this crate runs
automatically via the symlink. Skip a core issue test through `TESTCFG`'s
skip list only when it genuinely cannot run on this backend, with the reason
in a comment.

## Authoring a conformance test (blas_tests_impl bodies)

The bodies live in `rstsr-blas-traits/src/blas_tests_impl/` (device-agnostic;
edited there, every crate picks them up through the symlinks). A test case:

1. Generates or loads reference data (`rstsr-test-manifest`'s
   `get_vec::<T>(c)` loaders over the `.npy` golden arrays).
2. Runs the driver/linalg call on `DeviceBLAS`.
3. Asserts against a fingerprint or reference solution; the expected values
   come from the SciPy/NumPy validator scripts kept beside the tests
   (`driver_validation_f64.py`, `func_validation_f64.py`, `func_validation_c64.py`)
   - run those to (re)generate expectations when the reference surface changes.
4. New files are added to the body first, then symlinked into each device
   crate (and `mod.rs` updated there) - never copied into a crate.

## Running locally

See skill `cargo-inst` for the full command set; the device specifics:

- `--test-threads=1`: always for device crates, every invocation, on every
  host - CPU BLAS and CUDA/HIP alike; full suite, filtered single test, `--lib`,
  `--doc`, filtered tests, release builds and CI commands, with or without
  `--exact`/`--nocapture`. Parallel test threads oversubscribe and race a CPU
  BLAS thread pool, and CUDA/HIP device initialization can deadlock outright.
  A GPU-less parallel run can appear green and hide the race; never omit the
  flag.
- `RSTSR_DEV=1`: for a backend that reads it (currently OpenBLAS, MKL and AOCL),
  switches the dev `build.rs` to its development linking path (search paths from
  `LD_LIBRARY_PATH`/`LIBRARY_PATH` plus `MKL_ROOT`-style variables; rpath baked
  in). Prefer this over the `dynamic_loading` cargo feature - runtime symbol
  resolution is extremely slow in debug builds. Use `dynamic_loading` only when
  dynamic linking is impossible. Other backends do not read this variable.
  Per-crate env vars and threading notes (e.g. MKL's `MKL_THREADING_LAYER`) are
  in each crate's `tests/README.md`.
- Usual feature set: `--features "rstsr/backtrace"` plus the crate's defaults
  (`openblas` also wants `openmp`).

## Adding a new device

Follow `rules/testing.md` "Adding a new entry" - device entry checklist:
entry file, symlink set, `tests/README.md`, CI tier + `tier<N>-<surface>.yml`,
and the tier assignment and full-surface list update in that rule (maintainer).
A device with a library of its own (CUDA,
HIP) still runs the shared linalg body (`entry_linalg_<device>`, the
per-file symlink set) and skips only the BLAS driver body; see its
`tests/README.md`. `rstsr-hip` additionally shares the CUDA implementation
through symlinks (ADR-0018); its test entries are HIP-owned.

Testing is not the whole change. Walk the API-change checklist in
`rstsr-agents/skills/api-doc-conventions/references/api-change-routing.md` ("New
device, or changed device support") for the rest: facade features and prelude
namespaces, the crate's own docs, the `# Device support` note on every affected
shared anchor, the runtime and numerical detail the device crate owns, the tier
and surface list in `rules/testing.md`, and the conditional curated surfaces. A
device whose tests pass but whose API surfaces were never routed is not onboarded.
