# rstsr-lapack-ffi (netlib LAPACK)

Upstream: [Reference LAPACK](https://github.com/Reference-LAPACK/lapack). One
checkout generates all five modules of the crate: `blas`, `cblas`, `lapack`,
`lapacke`, `lapacke_utils`.

## Upstream checkout

Per-developer, read-only. Find it in the repo-root `AGENTS.local.md` /
`CLAUDE.local.md` - a `Resources and Directories` entry (e.g. `Netlib LAPACK
source checkout: ~/Git-Others/lapack`) or a `Reference checkouts:` line. If
absent, ask the human to add the LAPACK clone. Pass it to the generator as
`RSTSR_LAPACK_REPO=<path>` (the script defaults to `~/Git-Others/lapack`);
never write a local path into tracked files.

Keep the clone current (`git pull`, `git fetch --tags`) and target the newest
**release tag**: `git tag --sort=-v:refname | head -1`, then `git checkout <tag>`
(detached HEAD is fine). Upstream `master` runs far ahead of the newest tag and
is not a binding target — bind release tags only. The crate readme's "Current
FFI version" line is the canonical record of what the bindings currently track
(v3.12.1 as of 2026-10-02; releases are rare).

## Generator

`rstsr-lapack-ffi/scripts/perform_bindgen.py`, run from its own directory with
the venv/interpreter that carries the Python deps:

```bash
cd rstsr-lapack-ffi/scripts
RSTSR_LAPACK_REPO=<checkout> <python> perform_bindgen.py
```

It copies every `.h`/`.h.in` from `CBLAS/include` + `LAPACKE/include` into
`header/` (renaming the two `*_mangling_with_flags.h.in`), regenerates the
three files under each `src/<module>/` (`mod.rs`, `ffi_content.rs`,
`loader.rs`), and runs `cargo fmt -p rstsr-lapack-ffi`.
Test and internal headers (`cblas_test.h`, `lapacke_test.h`, `*_64.h`,
`cblas_xerbla_internal.h`, ...) are vendored on purpose; do not prune them by
hand. `scripts/tmp/` is gitignored scratch.

Toolchain: `bindgen` CLI, Python with `tree_sitter` + `tree_sitter_rust`,
`clang`, and the nightly toolchain pinned by `rust-toolchain.toml` (for
`cargo fmt`). Setup example: `cargo install bindgen-cli --version 0.73.2`;
`uv pip install tree_sitter tree_sitter_rust`. Bindgen 0.73.2 was verified to
reproduce the committed v3.12.1 bindings byte-for-byte except the version
stamp, so a toolchain bump alone is a stamp-only diff.

## Checker

The drift gate is the generator's own check:

```bash
cd rstsr-lapack-ffi/scripts
python3 perform_bindgen.py --check
```

It regenerates into `scripts/tmp/`, compares each module's three files with the
committed output (rustfmt-normalized), and exits non-zero on drift. It also
refreshes `header/` from `RSTSR_LAPACK_REPO` first, so point it at the pinned
tag. CI runs it in `.github/workflows/clippy.yml` (`bindings-drift`) with the
v3.12.1 checkout and follows it with
`git diff --exit-code -- rstsr-lapack-ffi/header`, which fails if the refreshed
headers differ from the committed ones.

`skills/update-ffi-blas/scripts/check_lapack_bindings.py` is the coverage +
header-parity checker, but it still reads the retired `ffi_base.rs` /
`ffi_extern.rs` / per-module dyload files; **port it to `ffi_content.rs`
before using it**. Its header-parity half is still the way to verify every
vendored header byte-for-byte, and must run while the checkout is at the
chosen tag - against a different revision it will (correctly) report upstream
drift.

## Verification

```bash
cd rstsr-ffi
crate=rstsr-lapack-ffi
modules=blas,cblas,lapack,lapacke,lapacke_utils
for features in "$modules" "dynamic_loading,$modules" \
                "dynamic_loading,ilp64,$modules" \
                "dynamic_loading,lp64_as_int,$modules" \
                "ilp64,$modules"; do
    cargo check -p "$crate" --all-targets --features "$features"
    cargo clippy -p "$crate" --all-targets --features "$features" -- -D warnings
done
cargo clippy -p "$crate" --all-targets --all-features -- -D warnings   # clippy only
cargo check -p "$crate" --all-targets --no-default-features
cargo clippy -p "$crate" --all-targets --no-default-features -- -D warnings
cargo fmt --all -- --check
cargo test -p rstsr-lapack-ffi --features dynamic_loading --test playground
cd rstsr-lapack-ffi/scripts && python3 perform_bindgen.py --check
```

Known pre-existing smoke failure: the `blas` playground panics in the
`ddotsub_` wrapper (`src/blas/ffi_content.rs`) on distro BLAS builds that ship
only the function form of `ddot`/`dnrm2` (e.g. Ubuntu `libblas.so.3` lacks
`ddotsub_`). `cblas::playground` and `lapack::playground` must pass; treat only
new failures as regressions.

## Pitfalls

- **Text-patch pipeline.** `perform_bindgen.py` rewrites headers and bindgen
  output by targeted text patches (the `*_INT` type defines, the
  `*_FORTRAN_STRLEN_END` defines, the include redirects, the alias removals,
  the LAPACKE constant retypes). Patches that must fire assert that they did,
  so an upstream reformat fails the run loudly instead of silently emitting
  wrong bindings; if an assert fires, update the pattern in the generator -
  never skip the patch. Until the checker is ported, confirm the alias
  plumbing by reviewing that `ffi_content.rs` defines no local
  `pub type lapack_int` / `pub type blas_int` and that signatures use the
  aliases imported from `rstsr-cblas-base`.
- **Bindgen version stamps.** Each `ffi_content.rs` records the bindgen
  version used (the `automatically generated by rust-bindgen` line); report
  the version in the hand-off. Changing it without a binding change is at most
  a patch-level concern - the openblas crate kept such a regeneration as its
  own commit.
- **Dynamic-loading candidates lack versioned SONAMEs** (`liblapack.so.3`
  etc.); on runtime-only installs without the `-dev` symlinks, loading falls
  back to `RSTSR_DYLOAD_*`. The openblas crate has the versioned-SONAME fix
  (#11); porting it to `rstsr-lapack-ffi` is a separate change.
