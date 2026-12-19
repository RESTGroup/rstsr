---
name: cargo-inst
description: Rust's cargo instructions for building, testing, API documentation for various cases and crates.
---

## Example

```bash
RUST_BACKTRACE=1 cargo test --package rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- core_func::manipulation::test_reshape::numpy_reshape::regression --exact --nocapture
```

## Testing rules

- Only test one crate at a time.

- The workspace pins `nightly` (`rust-toolchain.toml`) so devs get the better
  `rustfmt`/`clippy`; the library itself stays on stable (MSRV `1.82.0`) for API users.
  On a fresh machine the first `cargo` inside the workspace auto-installs nightly via
  rustup (one-time download; the example commands show no progress).

- Always add `RUST_BACKTRACE=1` (for backtrace).
- Add `RSTSR_DEV=1` when a command's dev-dependency tree includes a backend that
  reads it (currently the OpenBLAS, MKL and AOCL dev `build.rs` scripts). It
  selects their development linking path. Set it on those device-crate commands,
  and also on a non-device command whose dev-dependency tree pulls in such a
  crate - the linalg doctest command in skill `api-doc-conventions`
  (`references/linalg-traits.md` §8) is the worked example. Core and the facade
  have no build script; backends without an `RSTSR_DEV` hook do not read it.

- Testing cases (`--test entry_row_cpu` in example above) depends on the real testing needs.
  - Doctest (rustdoc examples in `src/` docstrings; runs in CI for `rstsr-core`):
    `cargo test -p rstsr-core --doc`. Required by skill `api-doc-conventions` §5
    whenever a docstring example is added or changed.
  - Integration test (in dir `tests`): `--test <test_name>`, where `<test_name>` is the name of the test `.rs` file under `tests` directory.
  - All integration tests: `--tests`.
  - Unittest (in dir `src`): `--lib`.

- Cargo feature selection (for crate `rstsr-core`):
  - **Only test usual situation, unless user explicitly specifies**.
  - Usual situation (fast, Faer-free): `--features "backtrace row_major" --no-default-features`.
  - `row_major` is **required** for the `entry_*` test binaries (each has
    `required-features = ["row_major"]` in `Cargo.toml`), and `backtrace` does **not**
    imply it. With `--features backtrace --no-default-features` cargo errors:
    `target 'entry_row_cpu' requires the features: 'row_major'`.
  - With Faer (default features): drop `--no-default-features` - defaults are
    `row_major` + `aligned_alloc` + `faer` + `faer_as_default` (correct, slower build).
  - With column-major: `--features "backtrace col_major" --no-default-features`
    (`col_major` is compile-time exclusive with `row_major`).

- Cargo feature selection (for crate `rstsr`):
  - **Only test usual situation, unless user explicitly specifies**.
  - Usual situation: `--features "backtrace row_major" --no-default-features`
    (`row_major` must be explicit here too; the facade's `backtrace` does not imply it).
  - With parallel (using Faer device): ` ` (default features for users, but not for development).
  - With column-major: additionally add `col_major` after `--features` (for example, `--features "backtrace col_major"`).

- Cargo feature selection (for crates listed in `crates-device`):
  - **Only test usual situation, unless user explicitly specifies**.
  - **Always pass `--test-threads=1` to every `cargo test` run of a device crate, on every host (CPU BLAS and CUDA/HIP alike)** - full suite, single test, `--lib`, `--doc`, filtered tests, release builds and CI commands, with or without `--exact`/`--nocapture`. Parallel test threads oversubscribe/race a CPU BLAS thread pool, and CUDA/HIP device initialization can deadlock; a GPU-less parallel run can appear green and hide the race. Example: `RUST_BACKTRACE=1 RSTSR_DEV=1 cargo test -p rstsr-openblas --test tests_linalg_func -- --test-threads=1`.
  - Usual situation: `--features "rstsr/backtrace"` with other default features.
    - Exception for crate `rstsr-openblas`'s usual case: `--features "rstsr/backtrace openmp"`
  - Currently integration test only allows row-major.

## API Document Building

```bash
RUSTDOCFLAGS="--html-in-header katex-header.html" cargo doc --no-deps
```

It is better to provide `katex-header.html`; however if that causes error, ignoring it is also fine.

Always create document at crate level, instead of workspace level.

## Linting and Formatting

```bash
cargo fmt  # Only run this before commit. This can be run at workspace level.
cargo clippy --all-targets --all-features -- -D warnings  # Run at crate level.
```
