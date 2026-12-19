<!-- Authored by AI (model MiniMax-M4, DeepSeek Harness session 2026-12-19) from current
     source and the existing documentation conventions; prepared for maintainer review. -->

# API-change routing

Conditional checklist for a change to public API or to device support. Load it
with skill `api-doc-conventions`; the policy itself stays in that skill and in
its linalg profile. This file routes each kind of change to its owners. It does
not restate their rules.

Walk only the sections that apply. Every owner is either updated or recorded N/A
with a reason in the change description. Not every item applies to every device:
an explicit N/A with a documented refusal is valid.

## New or changed core function

- **Code concepts**: naming, ownership, and trait conventions in
  `rstsr-agents/rules/code-concepts.md`.
- **Tests**: skill `test-core` owns the parity test, the `doc_draft` twin, and
  the docstring. Register a new `core_func/<category>/test_*.rs` and
  `doc_draft/<category>/test_*.rs` by hand in that category's `mod.rs`.
- **Device entries**: the CUDA and HIP `entry_row_*` binaries select shared core
  test files explicitly. Add the tests the device supports there, and do not add
  a test the device cannot compile.
- **Docstring**: this skill (tiers, anchor and variants, sections, order
  notice, device support, API accordance). Examples follow core §5 and §5.1.
- **Prelude**: skill `prelude-conventions` for the `exports` block, the core
  prelude, and the `rt::` surface.
- **Coverage**: update the applicable row in
  `rstsr-core/tests/tracking/doc_coverage.csv` in the same change.
- **API indices**: `rstsr-core/src/docs/api_specification.md` when the API
  surface changes, `rstsr-core/src/docs/array_api_standard.md` when the surface
  or a conformance status changes, and the facade's
  `rstsr/src/docs/array_api_standard_extension.md` alongside them. Prose-only
  docstring edits do not touch them.
- **Differences**: record each divergence in
  `rstsr-core/tests/tracking/numpy_differences.md` and state it inline in the
  docstring. An unintentional divergence remains a bug to fix, not a convention
  to codify.
- **Curated surfaces**: review the section below.

## New linalg family

- **Profile**: `references/linalg-traits.md` owns the family shape.
- **Generated tables**: add the family to all three aligned `duplicate!` tables
  in `rstsr-linalg-traits/src/traits_def.rs` (trait, `_f`, anchor) in the same
  change, with the anchor's `docs` column pointing at `src/docs/<family>.md`.
- **Anchor source**: one file, `src/docs/<family>.md`.
- **doc_draft and doctests**: `tests/doc_draft/<family>.rs`, registered by hand
  in `tests/doc_draft.rs`. The `tier1-linalg-traits` `doc_draft` and `--doc`
  targets must pass.
- **Coverage**: the `family:` row with its required `type:` and `builder:` rows
  in `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`.
- **Prelude and facade**: skill `prelude-conventions` for the linalg prelude and
  the `rstsr` facade member-crate wiring.
- **Shared device source**: the applicable
  `rstsr-linalg-traits/src/blas_impl/` source (usually `<family>.rs`; related
  families may share a file such as `norm.rs`), which CPU devices symlink into
  `linalg_auto_impl`. Update every applicable CPU device list (currently
  Accelerate, AOCL, BLIS, KML, MKL, OpenBLAS), or record a documented special
  implementation, N/A, or refusal.
- **CUDA and HIP**: CUDA owns the `func_impl` registration; HIP shares it.
- **Device conformance tests**: the real test-module lists in
  `tests/linalg_func/func_f64/mod.rs` and `tests/linalg_func/func_c64/mod.rs` on
  CUDA and HIP, plus the path and statement parity tests.
- **CPU conformance tests**: skill `test-device` owns the shared body under
  `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_{f64,c64}/`, including
  its `mod.rs` registration and the applicable per-device symlinks.
- **Docs**: anchor, result, builder, and device-support docs.
- **Differences**: record each divergence inline and in
  `rstsr-linalg-traits/tests/tracking/linalg_differences.md` under profile §9;
  an unintentional divergence remains a bug to fix.
- **API indices**: review `rstsr/src/docs/array_api_standard_extension.md` when
  the linalg surface or a conformance status changes.

## New device, or changed device support

- **Tests**: skill `test-device`; the device crate's `tests/README.md` records a
  dedicated-file exception.
- **Translation**: the applicable translation skill (`lapacke-translation`,
  `driver-translation-parity`, `cuda-linalg-translation`).
- **Facade wiring**: the facade Cargo features, the docs.rs metadata, and the
  crate root and prelude namespaces (skill `prelude-conventions`).
- **Crate docs**: the device crate's crate root, README, and any dedicated
  support statement.
- **Shared anchors**: update `# Device support` on every affected core and
  linalg anchor in the same reviewed change, naming the exact public device
  types that differ. Evidence starts from reachable public `impl`s and source;
  CUDA-owned source shared with HIP needs the dual-backend review and validation
  required by ADR-0018, and a CUDA run alone is not HIP runtime evidence.
- **Device docs**: backend implementation detail and extended runtime/numerical
  rationale stay in the device crate. Caller-visible availability, numerical,
  and failure differences are still summarized on the shared anchor (for
  linalg, see its profile §8).
- **Tier list**: the tier and surface list in `rstsr-agents/rules/testing.md`.

## Existing semantics change

Search every surface that states the changed fact, and update each affected one:

- anchors and their minimal variants;
- argument, builder, and result types;
- registries and checklists when their entries or status are affected
  (`doc_coverage.csv`, `numpy_differences.md`, `linalg_differences.md`);
- crate doc pages and guides (`src/docs/*`, `order_semantics`).

## Curated surfaces

These are review triggers, not a demand to add every function to every curated
page. Update only what the change actually affects:

- the API-index pages named above, and the umbrella cheat-sheet triad (page,
  Rust test, Python parity block) under skill `api-cheatsheet-conventions`;
- conditionally: the book cheat-sheet pages, `book/listings`, the device
  guides, the workspace root `readme.md`, and the `book/static/llms.txt` routing.

A book edit needs its mapped zh-hans counterpart updated in the same change and
a book build; `book/dev/doc-guide.mdx` owns the book conventions.

## Crates outside the current scope

Public items in a crate this policy does not bind are not silently pulled into
full tier. Adoption is a maintainer decision: a bounded scope or profile,
tracking in that crate's own checklist, and the executable-doc validation that
scope needs. Do not open an empty registry in advance.

## Completion

The change is complete when:

- every applicable owner above is updated, or recorded N/A with a reason;
- every added or changed example and doc test went through its owning workflow
  (`doc_draft` first, then the docstring); and
- no duplicate device-support matrix or caller-facing contract was introduced
  alongside the shared anchor. Backend-specific prose remains in the device
  crate's documentation.
