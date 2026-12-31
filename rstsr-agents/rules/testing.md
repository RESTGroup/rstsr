# Testing (rstsr ecosystem) — policy and router

The normative testing policy for the rstsr ecosystem: what test categories
exist, where each lives, and the process around them. This file is policy
only — exact commands live in the skills it routes to (rules rank above
skills; a skill may restate policy for its own context). Terminology is
fixed in `rstsr-agents/CONTEXT.md` (testing section); design
rationale in `rstsr-agents/adr/` (ADR-0012 for the entry-binary matrix). Maintained by
the maintainer: update the tier assignment and the full-surface list when
a backend or category is added.

If a test you are about to write fits none of the categories below, **stop
and ask the human** — do not improvise a placement.

## Test taxonomy & placement

| Category | Lives in | Authored per | Route for mechanics |
|---|---|---|---|
| NumPy parity test (`numpy_<func>`) | rstsr-core `tests/core_func/` | function | skill `test-core` |
| Custom correctness test (`custom_<func>`) | rstsr-core `tests/core_func/` | function | skill `test-core` |
| Docstring twin (`doc_<func>`) | rstsr-core `tests/doc_draft/` | function | skill `test-core` + `api-doc-conventions` |
| Docstring twin, linalg family | rstsr-linalg-traits `tests/doc_draft/` | family | skill `api-doc-conventions`, linalg profile (`references/linalg-traits.md`) |
| Regression test, core issue (`issue_<n>`) | rstsr-core `tests/test_issues/` | issue | skill `test-core-issues` |
| Regression test, backend issue | device crate's own `tests/issues/` | issue | skill `test-device` |
| Device conformance (BLAS/LAPACK drivers) | `rstsr-blas-traits/src/blas_tests_impl/` | driver/function | skill `test-device` |
| Allocatable-dtype soundness | rstsr-core `tests/allocatable/` | as needed (ADR-0008) | — (self-contained body) |
| Efficiency benchmark | `crates-bench/` (future) | scenario/device | — (no skill yet; see Benchmarks) |
| Col-major correctness | future `col_func/`-style body | near-future task | — (second-class; ADR-0012) |

Other member-crate surfaces outside this table: `rstsr-linalg-traits`'s Faer
implementation and unit/integration tests (tracking in its own `tests/tracking/`,
tier 1 `tier1-linalg-traits`; its docstring twins are in the table above),
`rstsr-cpu-dlpack` (its own crate-level
tests, tier 2), `rstsr-faer-py` (array-api conformance suite, tier 3, skill
`rstsr-faer-py-tests`), `rstsr-tblis` / `rstsr-native-impl` (no test
obligation of their own; covered indirectly through device/core entries),
rstsr-ffi (test-free by design; verified through the device crates that
consume it). The facade's cheat-sheet pages are parity artifacts of their
own (skill `api-cheatsheet-conventions`, tier 1).

## Process rules

1. **Regression mandate**: every bug fix adds a test. Core bugs →
   `test_issues/` (one test per ticket, issue number cited); backend-specific
   bugs → the device crate's own `tests/issues/`. A `test_issues/` case runs
   on every backend (the body is symlinked into device crates); use
   `specify_test!`/`TESTCFG` skips only when the bug is genuinely
   device-specific, and record the skip's reason.
2. **Parity contract**: a transferred test tracks a pinned NumPy version,
   carries the provenance header, and is registered in
   `tracking/numpy_coverage.csv`; any divergence is recorded in
   `tracking/numpy_differences.md` (tagged) — never left in a code comment.
   Terminology is "NumPy parity", not "NumPy style".
3. **Docstring examples** are verified twice (ADR-0007): the rustdoc doctest,
   and the `doc_draft/` twin that owns the example, run on the device, default
   order, and feature configuration the example names. Per-order examples whose
   outputs differ are valid when each names the order it was run under;
   displayed output that is nondeterministic, or whose device/order dependence
   is unqualified, is a docstring bug to fix. Narrow exemption: a device-internal
   helper that only selects an output order keeps its doctest and carries no
   `doc_draft` twin (skill `api-doc-conventions` §1.3).
4. **Sharing is by symlink** (ADR-0012): shared bodies are symlinked, never
   `include!`-d or copied. A device crate may replace one shared file with a
   real file only when semantics genuinely differ (dedicated-file exception),
   and every divergence is recorded in that crate's `tests/README.md` along
   with its entry set.
5. **Per-device skips at runtime**: `specify_test!` / `TESTCFG` skip/allow
   lists; no `cfg`-based per-device test exclusion (avoids recompilation).
6. **Benchmarks** (future `crates-bench/`, multiple non-published crates per
   scenario/device): never CI-gated; ad-hoc experiments and numbers live in
   the `rstsr-improve-trajectory` repo; the main repo receives results inside
   PRs only.
7. **Device-crate tests are single-threaded**: pass `--test-threads=1` to
   every `cargo test` of a `crates-device/*` crate, on every host - CPU BLAS
   and CUDA/HIP alike; full suite or filtered, including `--lib`, `--doc` and
   release/CI commands. Parallel test threads oversubscribe and race a CPU BLAS
   thread pool, and CUDA/HIP device initialization can deadlock; a GPU-less
   parallel run can appear green and hide the race.
8. **RSS / wall-time probes are manual, never CI-gated**: peak-RSS (`VmRSS` /
   `VmHWM`) threshold probes and timing probes carry `#[ignore]` and run
   explicitly with `--ignored --nocapture --test-threads=1` (as in
   `mem_probe_solve.rs`). `VmHWM` is a process high-water mark: earlier tests
   in the same process can pre-fault arenas so a later run sees zero growth,
   and allocator or host differences can shift it past a bound. CI memory
   checks use deterministic witnesses instead: buffer pointers and
   `TensorMutable` ownership kinds, or the device `alloc_trace` net-live
   allocation witnesses.

## CI tiers

One GitHub workflow per surface, named `tier<N>-<surface>.yml`.
clippy/rustfmt run outside the tiers (always, on every PR).

- **T1 — every PR and push to main**: `tier1-core` (rstsr-core lib +
  col-major lib + integration entries + doctests), `tier1-openblas`
  (conformance via `RSTSR_DEV` linking), `tier1-facade` (cheat sheet),
  `tier1-linalg-traits`.
- **T2 — context-gated**: `tier2-cpu-dlpack`, `tier2-openblas-arm`,
  `tier2-accelerate` (macOS). Run on push to main; on PRs only when the
  `ci:full` label is added (or when a future device-path filter matches).
- **T3 — pre-release**: `tier3-no-std` (push to main + manual),
  `tier3-faer-py-wheel` (manual), CUDA conformance (`tier3-cuda.yml`), which
  moves to T2 if a GPU-capable CI vendor becomes available, and HIP
  compile-only checks (`tier3-hip.yml`): host tests, doc build, all-target
  compilation, pinned-ABI/cfg checks, facade wiring and packaging. It
  deliberately does not run the hardware tests (they would skip without a
  device and end green after executing nothing); real-HIP runs happen on an
  AMD GPU host per `crates-device/rstsr-hip/tests/README.md`.
- **T4 — manual / big-version-change**: benchmarks (when they exist), and
  MKL / BLIS / AOCL / KML for now (no CI; exercised locally via
  `RSTSR_DEV=1` + the dev `build.rs`, see each crate's `tests/README.md`).

Release process runs the T3/T4 checklists (skill `crate-publish`).

## Adding a new entry

### Device entry (`entry_row_<device>.rs`)

1. Real entry file in the device crate's `tests/`: `type DeviceType` alias +
   `static TESTCFG` (device with default order set, skip/allow lists) + `mod`
   declarations, plus the dev-dependencies it needs (facade crate; BLAS crates
   also `rstsr-test-manifest`). Current device crates, CPU BLAS and CUDA/HIP
   alike, rely on cargo's auto-discovery of `tests/*.rs` and declare no
   `[[test]]` section; add one only when the target needs `required-features` or
   another explicit target setting. Reference shape: any
   `crates-device/*/tests/entry_row_*.rs`.
2. Symlink set: `core_func/`, `test_utils/`, `test_issues/` from
   rstsr-core. BLAS device crates additionally symlink `driver_impl/` +
   `linalg_func/` from `rstsr-blas-traits/src/blas_tests_impl/` and declare
   the `tests_driver_impl` / `tests_linalg_func` conformance entries. A
   non-BLAS device instead declares its driver tree or a documented sharing
   relationship. Currently `rstsr-cuda` owns `src/driver_impl/` and `rstsr-hip`
   symlinks the CUDA source (ADR-0018). The device symlinks the `linalg_func`
   files it implements one by one under `tests/linalg_func/`,
   with a real `func_{f64,c64}/mod.rs` listing them
   and providing the hooks. Its entries are the auto-discovered
   `tests/entry_row_<device>.rs` (the shared `core_func/` and `test_issues/`
   bodies, selected per file), `tests/entry_linalg_<device>.rs` (the linalg
   conformance body), `tests/entry_develop/` (the device contracts) and
   `tests/tests_issues.rs` (backend regressions from `issues/`); like the CPU BLAS
   crates it declares no `[[test]]` section, and it has no `tests_driver_impl` /
   `tests_linalg_func` target.
3. Divergences: a dedicated real file may replace one individual symlink only
   when device semantics genuinely differ (KML `gesvd.rs` precedent). Record
   the crate's entry set and every divergence in its `tests/README.md`.
4. CI: assign the tier; create/rename the `tier<N>-<surface>.yml` workflow.
5. Update the tier assignment and the full-surface list in this rule (maintainer).

### Order entry (`entry_col_<device>.rs`)

1. New order-specific body (`col_func/`-style) — the shared row body is NOT
   reused blindly, because order-dependent functions genuinely differ by
   order (contract: `rstsr-core/src/docs/order_semantics.md`). Col-major is
   not NumPy parity.
2. Entry gated `required-features = ["col_major"]` (row/col are
   compile-time exclusive); per-test order pinning where a case must
   neutralize the device default.
3. Reference implementation: the verified 2026-09-14 wiring patch
   (`entry_col_cpu` + `tests/col_func/`, held in the
   `rstsr-improve-trajectory` repo, `2026-09-14-soundness-check/T2-col-major/`).
4. CI tier assignment (col cpu is slated T1) + full-surface list update (maintainer).

## Full surface enumeration

Every testing surface, with its routing line:

- rstsr-core matrix (row cpu/faer wired; col future): skills `test-core`,
  `test-core-issues`, `test-core-numpy-sync`; ADR-0012.
- Device crates (openblas/mkl/blis/aocl/kml/accelerate): skill `test-device`;
  per-crate `tests/README.md`; ADR-0012.
- `rstsr-linalg-traits`: docstring twins under `tests/doc_draft/` (linalg
  profile of skill `api-doc-conventions`); `tier1-linalg-traits`.
- `blas_tests_impl` bodies + SciPy/NumPy validator scripts: skill
  `test-device`.
- Allocatable soundness: `rstsr-core/tests/allocatable/` (ADR-0008).
- Facade cheat sheet: skill `api-cheatsheet-conventions` (`tier1-facade`).
- `rstsr-cpu-dlpack`: crate-level tests (`tier2-cpu-dlpack`); col variant
  included there until the col track integrates.
- `rstsr-faer-py`: skill `rstsr-faer-py-tests` (`tier3-faer-py-wheel`).
- no_std builds: `tier3-no-std`.
- Benchmarks: `crates-bench/` (future; T4; no skill yet).
- `rstsr-cuda`: onboarded (`tier3-cuda.yml`) — host-side `--lib` tests,
  compiling the hardware suite, the facade `cuda` feature, the pinned-cfg
  check and the `alloc_trace` job; the hardware tests run on a rented GPU,
  not in CI. Entries `entry_row_cuda`, `entry_linalg_cuda`,
  `entry_develop` and `tests_issues`.
- `rstsr-hip`: onboarded (`tier3-hip.yml`) with the same shape as CUDA —
  host-side `--lib` tests (deterministic no-toolkit ABI via the `docs`
  feature pin), doctests, all-target compilation, the pinned-ABI cfg check,
  facade `hip` / `cuda+hip` wiring, `alloc_trace` and packaging; hardware
  tests run only on the AMD GPU host. Entries `entry_row_hip`,
  `entry_linalg_hip`, `entry_develop` and `tests_issues`; expected HIP
  refusals are covered by `entry_develop`, not runtime skips.
- rstsr-ffi: no tests of its own; verified through the device crates.
- rstsr book (`book/`): documentation build and listing smoke tests only; not part of the core test matrix.
