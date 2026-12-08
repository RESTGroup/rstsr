---
name: test-core-issues
description: Write a regression test for a reported rstsr-core issue, in tests/test_issues/. Mirrors NumPy's test_regression.py pattern - one test per ticket, citing the issue number. Policy (regression mandate) in rules/testing.md.
---

# test-core-issues: tests for reported issues

Add a regression test when a bug is reported against rstsr-core, so it cannot silently
return. Mirrors NumPy's `test_regression.py` convention: one test per ticket, the
ticket number in the test name/comment, grouped in one place. This is the
regression mandate of `rules/testing.md`; authoring conventions (gating, device
cloning idioms) are skill `test-core`'s `conventions.md`.

## Location & structure

- One file per issue: `rstsr-core/tests/test_issues/issue_<n>.rs`, declared in
  `test_issues/mod.rs`.
- A test module per issue, included by every entry binary via `mod test_issues;`
  (see `test-core/conventions.md` §1-2). The body is symlinked into device
  crates, so a core regression test runs on every backend automatically.

```rust
// issue_77.rs
use crate::test_utils::*;
use rstsr::prelude::*;
use crate::TESTCFG;

#[cfg(test)]
mod issue_77 {
    use super::*;
    static FUNC: &str = "issue_77";

    #[test]
    fn regression() {
        // Issue #77: <one-line summary>
        crate::specify_test!("regression");

        let mut device = TESTCFG.device.clone();
        device.set_default_order(RowMajor);
        // ... minimal reproducer + assert
    }
}
```

## Rules

- **Minimal reproducer.** Cut the report down to the smallest input that triggers the
  bug. No sprawling fixtures.
- **Cite the issue number** in the module name (`issue_<n>`), `FUNC`, and a leading
  comment.
- **Run on the device matrix** (`entry_row_cpu`, `entry_row_faer` at minimum) - a
  regression that only manifests on one device is still a regression. A backend-only
  bug belongs in that device crate's own `tests/issues/` instead (skill
  `test-device`).
- **Per-device skips are exceptional**: if the reproducer genuinely cannot run on some
  device, skip it via `TESTCFG`'s skip list in that device's entry and say why in a
  comment - do not weaken the test itself.
- If the issue is layout/order-specific, note it; otherwise the test should be
  order-agnostic (it runs in the row-major entries; col-major gets its own if needed).
- Do **not** mark `not-applicable` NumPy rows for these - issue tests are rstsr-internal
  regressions, not NumPy parity. They are tracked separately from
  `numpy_coverage.csv`.
