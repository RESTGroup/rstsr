---
name: test-core
description: Author a rstsr-core function's parity test (core_func/), doc test (doc_draft/), and API docstring. Rstsr-core only - device crates (crates-device/*) use skill test-device. Policy in rules/testing.md.
---

# test-core: author parity test, doc test, and docstring

Refers to `rules/testing.md` (this repository) for the policy - what test
categories exist, where each lives, the regression mandate, CI tiers. This
skill carries the authoring mechanics: folder layout, entry binaries,
`specify_test!`, provenance format, tensor creation, and tracking hygiene
(§1-7 below, absorbed from the former `test-conventions` skill). Refers to
`cargo-inst` for compile/test commands.

**Scope:** rstsr-core functions only. Device crates (`crates-device/*`, CPU BLAS
and CUDA/HIP alike) are out of scope here: route them to skill `test-device`.

## Must know

- RSTSR may be incorrect or behave differently from NumPy. If so, report it. **Never
  cheat by weakening the test target to make it pass.**
- A function's parity test (`core_func/`), doc test (`doc_draft/`), and docstring are
  authored together as one unit of work.

## Workflow

### Step 1 - Parity test (in `core_func/<category>/test_<func>.rs`)

1. **Find the NumPy test.** First locate the pinned NumPy checkout: read the
   path from the repository root's `AGENTS.local.md` (`Reference checkouts:`
   entry); if it is not recorded there, ask the user. Then look in
   `numpy/_core/tests` or `numpy/lib/tests` of that checkout. Identify the test
   function(s) covering this function.
2. **Translate** following `conventions.md` §4 (provenance header + commented-Python
   pairing). Module `numpy_<func>`, `FUNC = "numpy_<func>"`.
3. **If NumPy has no test** for this function, write a `custom_<func>` module with 2-10
   cases hitting the 1-3 edge cases that matter. `FUNC = "custom_<func>"`.
4. **Map NumPy functions to rstsr.** Check `rstsr-core/src/prelude_dev.rs` for
   implemented functions. Some NumPy constructs have no direct equivalent
   (`flatten()` == `reshape(-1)`); if no rstsr equivalent exists, skip that case and
   note it in `tracking/numpy_differences.md`.
5. **Run** on the device matrix (`cargo-inst`): at minimum `entry_row_cpu`, then
   `entry_row_faer`. Use `--nocapture` to inspect output.
6. **Update tracking** (`conventions.md` §6): add the row to `numpy_coverage.csv`
   (status, `rstsr_test`, `numpy_source_hash`) and any divergence to
   `numpy_differences.md`.
7. **Register the file.** Nothing discovers it: add `pub mod test_<func>;` to
   `core_func/<category>/mod.rs`. Then check the GPU entries, which select shared
   files at compile time: when the core implementation is supported on CUDA/HIP,
   add `#[path = "test_<func>.rs"] pub mod test_<func>;` under the matching
   category in `crates-device/rstsr-cuda/tests/entry_row_cuda.rs` and
   `crates-device/rstsr-hip/tests/entry_row_hip.rs`. When the device does not
   implement the function, leave it out: the selection is compile-time, so a
   missing impl is a build error that a `TESTCFG` runtime skip cannot hide.

Style (see `test_transpose.rs` for a full example):

```rust
use crate::test_utils::*;
use rstsr::prelude::*;
use super::CATEGORY;
use crate::TESTCFG;

#[cfg(test)]
mod numpy_transpose {
    use super::*;
    static FUNC: &str = "numpy_transpose";

    #[test]
    fn test_multiarray() {
        // numpy: v2.4.2 | _core/tests/test_multiarray.py::TestMethods::test_transpose (L2221)
        crate::specify_test!("test_multiarray");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        // ... commented NumPy + rstsr equivalent, per conventions.md §4
    }
}
```

For a list of small cases in one NumPy class (e.g. `TestRegression::test_reshape*`),
use the compact `// CASE <name> (line N)` sub-header - see `test_reshape.rs`
`numpy_reshape::regression`.

For error cases, first try the fallible form (`assert!(tensor.transpose_f(-2, -5).is_err())`);
only if the function has no `_f` variant, catch the panic with
`std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ...))` and assert the
error (see `broadcast_arrays_f` usage in `test_broadcast_shapes.rs`).

### Step 2 - Doc test (in `doc_draft/<category>/test_<func>.rs`)

1. **Find inspiration** in NumPy/SciPy/array-api docstrings, or write your own.
2. Write `mod doc_<func>` (`FUNC = "doc_<func>"`). Each `#[test]` builds an example,
   runs it, prints with `println!("{result}")` (tensors use Display, not Debug).
3. **Run first**, capture stdout via `--nocapture`, then paste the actual output as
   comments - never invent the output before running.
4. **Assert values and displayed output.** Values through a shape-aware assertion:
   `crate::test_utils::assert_equal(&result, &target, None)` checks shapes before
   `rt::allclose`, while raw `rt::allclose` is broadcast-permissive and needs an
   explicit shape assertion beside it. And, for any output the docstring will
   display, output-string equality: `assert_eq!(format!("{result}"), "...")`, which
   is what keeps the pasted output honest. Print layout/shape/strides with `{:?}`
   (Debug) and assert that string too when the docstring shows it.
5. **Register the file** with `pub mod test_<func>;` in `doc_draft/<category>/mod.rs`;
   nothing discovers it. The GPU entries select `core_func` files only, so a
   `doc_draft` file needs no GPU-side registration.

```rust
mod doc_transpose {
    use super::*;
    static FUNC: &str = "doc_transpose";

    #[test]
    fn test_doc() {
        crate::specify_test!("test_doc");
        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);

        let x = rt::tensor_from_nested!([[[0, 1], [2, 3]], [[4, 5], [6, 7]]], &device);
        let result = x.swapaxes(0, 2);
        println!("{result}");
        // [[[ 0 4]
        //   [ 2 6]]
        //
        //  [[ 1 5]
        //   [ 3 7]]]    <- pasted from actual --nocapture output
        let target = rt::tensor_from_nested!([[[0, 4], [2, 6]], [[1, 5], [3, 7]]], &device);
        crate::test_utils::assert_equal(&result, &target, None);
        assert_eq!(format!("{result}"), "[[[ 0 4]\n  [ 2 6]]\n\n [[ 1 5]\n  [ 3 7]]]");
    }
}
```

### Step 3 - API documentation (the docstring, on the *anchor function*)

**Follow skill `api-doc-conventions`** (this repository) - it *is* the
normative policy (tiers, anchor vs variants, canonical section order, row/col
notices, doctest rules, overloads, API accordance, micro-style). Terminology in
`CONTEXT.md` at the repository root. Reference exemplars: `transpose.rs`,
`reshape.rs`, `asarray.rs` in `rstsr-core/src/tensor/`.

Workflow essentials (details in the policy):

- **Anchor and variants** are defined by `api-doc-conventions` §2, including its
  method-only, macro-only, fallible-only, and multiple-ownership cases. A
  `pub use` alias inherits the anchor's docstring from rustdoc and carries none
  of its own (§1.3); list it in the anchor's variants section.
- The docstring's **examples must come from the Step 2 doc test**: copy from the
  run, keep shown output byte-identical, add hidden `#` setup lines.
- Every full-tier function states its **row/col-major behavior** with one of the
  three `api-doc-conventions` §4 choices: (a) order-independent one-liner,
  (b) order-dependent warning div plus per-mode examples, (c) logically
  order-independent with an allocation-order-dependent result layout. Take the
  wording from §4; do not re-invent the templates here.
- Record NumPy differences inline in `# Notes of API accordance` **and** in
  `tracking/numpy_differences.md` (tagged `intentional` / `bug` /
  `col-major-transfer`).

## Final checklist

- [ ] Parity test passes on `entry_row_cpu` and `entry_row_faer`.
- [ ] Provenance header byte-matches a `numpy_coverage.csv` row.
- [ ] New `core_func` / `doc_draft` files registered in their category `mod.rs`;
      CUDA/HIP `entry_row_*` compile-time selections updated for supported
      functions only.
- [ ] Doc test output pasted from actual run, not invented; shape-aware value
      assertion plus output-string assertion for every displayed output.
- [ ] `doc_draft` twin run on the device, default order, and feature set the
      docstring example names (when the example names one).
- [ ] `cargo test -p rstsr-core --doc` green (docstring examples compile and pass).
- [ ] Docstring complies with skill `api-doc-conventions`.
- [ ] `numpy_coverage.csv` row added/refreshed (incl. `numpy_source_hash`).
- [ ] Any divergence recorded in `numpy_differences.md` (tagged).
- [ ] `tracking/doc_coverage.csv` accounts for the new or changed item; its row
      is updated even when its existing status remains `done`.
- [ ] Prelude wiring and API-index pages routed through
      `rstsr-agents/skills/api-doc-conventions/references/api-change-routing.md`,
      which also decides whether a cheat-sheet or book surface applies.

## Conventions reference

The authoring conventions absorbed from the former `test-conventions` skill
live in [`conventions.md`](conventions.md) next to this file: §1 folder
taxonomy, §2 entry binaries & the device matrix, §3 `specify_test!`/`TestCfg`
runtime gating, §4 provenance convention, §5 tensor creation & comparison,
§6 tracking hygiene, §7 fixtures. Read the section you need; the policy-level
"why" is `rules/testing.md`.
