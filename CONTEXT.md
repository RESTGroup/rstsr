# RSTSR Ubiquitous Language

The shared vocabulary for AI agents working across the rstsr ecosystem: one
section for the *documentation* domain, one for the *testing* domain.
Library-implementation terms (tensor, device, layout) live in
`rules/code-concepts.md` and source, not here. Normative rules live in the
skills (`skills/*/SKILL.md`) and the rules (`rules/*.md`); this file only
fixes the words.

## Language

### Documentation model (rstsr-core API docs)

**Anchor function**:
The single member of a function family that carries the full docstring -
the panic-version free function returning a view (e.g. `transpose`). All other
family members point to it. *Avoid:* "core function" (collides with the crate
name `rstsr-core`), "main function", "common function".

**Variant**:
A family member documented minimally (title + `See also [anchor]`) because it
only differs in failure mode or ownership: the fallible `_f` form, the
ownership-consuming `into_*` / `to_*` / `change_*` forms. *Avoid:* "wrapper"
(a wrapper is an implementation detail, not a documented surface).

**Alias**:
A `pub use` re-export of the anchor under another name (`transpose` as
`permute_dims`, `expand_dims` as `unsqueeze`). Inherits the anchor's docstring;
never documented separately.

**Associated method**:
The `TensorAny::`-method form of a free function (`TensorAny::transpose`). A
variant in documentation terms; enumerated in the anchor's see-also, not
documented standalone.

**Overload**:
One tuple-argument form of an overloaded function (`rt::asarray((vec, shape,
&device))` vs `rt::asarray(vec)`), or one input kind of a parameter-level
generic argument (`axis: impl Into<AxesIndex<isize>>` accepts `None`, an
integer, a tuple, a list). Enumerated in the anchor's Overloads Table and
exemplified in its Overload List.

**Overloads Table**:
The `# Overloads Table` docstring section listing every overload signature,
grouped by output type (`asarray` is the exemplar).

**Overload List**:
The `# Overload List` docstring section every overloaded anchor carries right
after `# Examples`: a bullet list of the overload forms, then one minimal tested
snippet covering them.

### Documentation tiers

**Full tier**:
User-facing anchor functions: complete docstring (structure, row/col notice,
examples, API accordance, see-also). Assignment list in skill
`api-doc-conventions` §1.1.

**Minimal tier**:
Variants, aliases, macro-generated operator traits, storage/device internals:
summary line + see-also only.

**Type/module floor**:
Types get an accurate summary paragraph (body free-form); public modules get a
`//!` one-liner.

### Documentation artifacts

**doc_draft twin**:
The `tests/doc_draft/<category>/test_<func>.rs` test that a docstring example
MUST originate from - written and run first, its real output pasted into the
docstring second. Direction of truth for every example.

**Row/col-major notice**:
The explicit order-behavior statement every full-tier docstring carries: the
identical-behavior one-liner, or the warning div + per-mode examples when
behavior differs by device default order.

**API accordance**:
The `# Notes of API accordance` section: array-api / NumPy / RSTSR signature
triple with links, plus inline statements of differences.

**Differences report** (docs context):
The NumPy-differences registry `rstsr-core/tests/tracking/numpy_differences.md`
(per-function headings, `intentional`/`bug`/`col-major-transfer` tags) and its
future rstsr-book mirror. Three layers: registry (source of truth, agent-facing)
/ docstring (self-contained statement) / book page (human-facing).

**Doc coverage checklist**:
`rstsr-core/tests/tracking/doc_coverage.csv` - module-level rows tracking
documentation status. Drives the retrofit; distinct from API-conformance status
in `src/docs/array_api_standard.md`. *Avoid:* "doc tracking file" (ambiguous
with the numpy coverage checklist).

**API doc campaign**:
The planned retrofit of rstsr-core docstrings to this policy, in batches
(`plans/2026-09-api-doc-campaign.md`). Policy is binding-on-touch outside the
campaign; the campaign is the only vehicle for wholesale rewrite.

## Testing

The authoritative policy is `rules/testing.md`; the mechanics of authoring a
core test are in skill `test-core`. ADR-0012 records *why* the entry-binary
matrix is shaped as it is.

### Matrix & structure

**Entry binary** (`entry_<order>_<device>.rs`):
A top-level `tests/` file that becomes one cargo test binary: `type
DeviceType`, `static TESTCFG`, then `mod`-includes its bodies. The order ×
device matrix is formed by entry binaries, not by duplicating test code.
Core: `entry_row_cpu`, `entry_row_faer`, (future `entry_col_cpu`). Devices:
`entry_row_openblas`, `entry_row_mkl`, ... (ADR-0012).

**Body** (shared body):
Device-agnostic test modules under a crate's `tests/` holding the test logic,
`mod`-included by every entry binary and designed to be symlinked: `core_func/`
(parity + custom), `doc_draft/` (docstring twins), `test_issues/` (regressions),
`test_utils/` (helpers). rstsr-core owns the bodies; device crates symlink
them. BLAS crates share a third body from `rstsr-blas-traits/src/blas_tests_impl/`
(`driver_impl/`, `linalg_func/`).

**Conformance entry** (`tests_driver_impl.rs` / `tests_linalg_func.rs`):
A device crate's entry binary for the BLAS/LAPACK conformance bodies, aliasing
`DeviceBLAS` to its own device type.

**Dedicated-file exception**:
A device crate replacing one individual shared file with a real file when
device semantics genuinely differ (KML `driver_impl/f64/gesvd.rs` - non-unique
U at zero singular values). Only that file diverges; the divergence is recorded
in the crate's `tests/README.md`.

**doc_draft** (short form):
The tree of docstring-twin tests, `tests/doc_draft/`. Not symlinked into
device crates (doctests already verify the examples; ADR-0007 + ADR-0012).

**col-major track**:
The planned rstsr-correctness test body (`col_func/`-style) for the column-
major convention. Not NumPy parity (NumPy is row-major); entries
`entry_col_<device>.rs` will consume it (ADR-0012, second-class until
integrated).

### Test categories & placement

**Parity test**:
A test asserting rstsr's output matches NumPy's for inputs where both define
behavior. The NumPy source is kept as commented Python and acts as the
reference oracle. Lives in `core_func/` as module `numpy_<func>`. Inherently
row-major (NumPy is C-order). *Avoid:* "NumPy style test" (parity is the
contract, not a stylistic preference); "NumPy-transferred test" (ambiguous
with the coverage checklist).

**Custom test**:
A rstsr-authored correctness test with no NumPy counterpart, `core_func/`
module `custom_<func>` - 2-10 cases on the edge cases that matter.

**Regression test** (issue test):
One test per reported ticket, named `issue_<n>`, in `test_issues/`. Core
regressions live in rstsr-core's body (and thus run on every device crate via
the symlink); backend-specific bugs live in the device crate's own
`tests/issues/` and are wired by that crate's `tests_issues` entry. Mirrors
NumPy's `test_regression.py` pattern.

**NumPy identifier**:
A pytest-nodeid-style key for a NumPy test function:
`<path>::<Class>::<method>`, e.g.
`_core/tests/test_multiarray.py::TestMethods::test_transpose`. Shared between
the inline provenance comment and the coverage-checklist row.

**Provenance header**:
The mandatory `// numpy: <version> | <path>::<Class>::<method> (L<line>)`
comment opening every transferred parity test, byte-identical to a
`numpy_coverage.csv` row.

**Coverage checklist**:
`tracking/numpy_coverage.csv` - machine-readable list of every tracked NumPy
test function with transfer status (`transferred` / `partial` /
`not-applicable` / `skipped`). A project-management artifact, not a test.
*Avoid:* "tracking file" (ambiguous - covers both checklist and report).

**Differences report** (testing context):
`tracking/numpy_differences.md` - human-readable record of where rstsr
diverges from NumPy, tagged `intentional` / `bug` / `col-major-transfer`;
resolved bugs move to `numpy_differences_resolved.md`.

### Mechanics

**`specify_test!` / `TestCfg`**:
The runtime test-gating mechanism. A test opens with
`crate::specify_test!("<item>")`, checking `[CATEGORY, FUNC, ITEM]` against
the entry's `TESTCFG` skip/allow lists and returning early when skipped -
per-device skips without recompilation.

**rstsr-test-manifest**:
A workspace crate holding NumPy-generated `.npy` golden arrays and loaders
(`get_vec::<T>(c)`), used by device crates for large reference data. **Out of
scope for rstsr-core**: core tests use `tensor_from_nested!` for small tensors
and `rt::asarray` with a Rust `Vec` otherwise - no `.npy`, no Python regen
step in core.

**rstest**:
The chosen Rust fixture/parametrization framework if a test needs
setup/teardown or data reuse. Not adopted blanketly - only when a test
genuinely needs it.

**allclose broadcast gotcha**:
`rt::allclose` is broadcast-permissive - two tensors of *different* shapes can
be "allclose." `assert_equal` is safe (it `assert_eq!`s shapes first); raw
`rt::allclose` is not. Document the choice wherever raw `allclose` is used.

### CI & execution

**Test tiers** (T1–T4):
The CI execution ladder (policy and current assignments in
`rules/testing.md`): T1 every PR; T2 context-gated (scheduled / `ci:full`
label / device-path trigger); T3 pre-release checks; T4 manual
(benchmarks, big-version device checks). One GitHub workflow file per
surface, named `tier<N>-<surface>.yml`; clippy/rustfmt sit outside the tiers.

**Benchmark**:
Efficiency measurement, home `crates-bench/` (future; multiple non-published
crates per scenario/device, criterion). Never CI-gated; experiments live in
the `rstsr-improve-trajectory` repo, results reach the main repo inside PRs
only.
