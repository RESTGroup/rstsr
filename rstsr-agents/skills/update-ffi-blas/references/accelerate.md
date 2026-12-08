# rstsr-accelerate-ffi (Apple Accelerate, macOS)

Upstream: [Apple Accelerate](https://developer.apple.com/documentation/accelerate)
(vecLib), the macOS system framework. There is no source checkout and no
release tag: the binding input is the six headers copied from the macOS SDK
(see `header/PROVENANCE.md`), and the "upstream update" is an SDK refresh
(usually via Xcode / Command Line Tools). The crate generates `blas` (151
functions), `cblas` (159), `lapack` (2054) and `thread_api` (2). It compiles on
any platform, but only **links** on macOS, so a Linux build (and docs.rs) works
with the declarations present.

The crate binds the **new** LAPACK interface (`ACCELERATE_NEW_LAPACK`, symbols
suffixed `$NEWLAPACK`), not the legacy one - the legacy interface is LAPACK
3.2.1, the new one is current LAPACK (3.12.0 as of SDK 26.5).

## Upstream distribution

The "checkout" is the SDK on the developer machine:

```bash
xcrun --show-sdk-path          # e.g. /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
xcrun --show-sdk-version       # e.g. 26.5
ls "$(xcrun --show-sdk-path)/System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/Headers"
```

The framework version is in the same SDK: `vecLib-1126.100` in
`Accelerate.tbd`, and `lapack_version.h` carries the LAPACK version of the new
interface. Record the SDK path, SDK version, `vecLib-*` and the LAPACK version.

## Vendored headers

`header/` holds `blas_new.h`, `cblas_new.h`, `lapack.h`, `lapack_types.h`,
`lapack_version.h` and `thread_api.h`, copied verbatim from the SDK's
`System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/Headers`
directory (about 1.15 MB; `lapack.h` alone is 1.02 MB). The legacy trio
(`cblas.h`, `fortran_blas.h`, `clapack.h`) and `vecLib.h` are deliberately not
vendored.

The tracked version is macOS SDK 26.5 (vecLib-1126.100), whose new LAPACK
interface is LAPACK v3.12.0. Refresh all six from a newer SDK, update the
provenance table (byte counts and SHA-256) and keep the copy byte-identical, then
run the generator and review the diff. The generator reads only `header/`;
bindgen still needs `-isysroot $SDK` because `lapack.h`, `blas_new.h`,
`cblas_new.h` and `thread_api.h` include `<os/availability.h>`.

## Generator

`perform_bindgen.py` is the only generator and runs **on macOS only** (it calls
`xcrun --show-sdk-path` before any bindgen step). Run it from its own directory
with `bindgen` 0.73.2 (the script asserts the version), a Python with
`tree_sitter` + `tree_sitter_rust`, and the SDK installed:

```bash
cd rstsr-accelerate-ffi/scripts
python3 perform_bindgen.py
```

Paths come from `__file__`, so the script runs from any directory (unlike the
older per-crate scripts, which use `os.getcwd()`). Python 3.9's newest
installable `tree_sitter` runtime is ABI-14 while `tree_sitter_rust` 0.24 is
ABI-15, so use 3.11+ (`Parser(Language(...))` raises "Incompatible Language
version 15" otherwise).

- The script runs bindgen with `-DACCELERATE_NEW_LAPACK` and the SDK sysroot,
  one invocation per header, all with `--allowlist-file <header>
  --no-layout-tests --use-core --merge-extern-blocks`; `cblas_new.h` and
  `thread_api.h` also add `--default-enum-style rust`. `--allowlist-file` is
  not optional: without it bindgen 0.73 also emits the 66 C99 `<complex.h>`
  inline functions (`cabs`, `csin`, ...) into the BLAS/CBLAS modules.
- Post-processing, in order: `__LAPACK_int` -> `blas_int` (blas, cblas) /
  `lapack_int` (lapack) with the local alias line removed (`rstsr-cblas-base`
  provides the type), `__LAPACK_bool` -> `lapack_int` (four-byte Fortran
  logical); the five `CBLAS_{ORDER,TRANSPOSE,UPLO,DIAG,SIDE}` enum blocks are
  regex-stripped (Apple's `AtlasConj` disappears with them); **ILP64** turns
  every `#[link_name = "\u{1}_X$NEWLAPACK"]` into a `cfg_attr` pair selecting
  `...X$NEWLAPACK$ILP64` under feature `ilp64` and `...X$NEWLAPACK` otherwise
  (`thread_api` symbols carry no suffix); `finalize` prepends the
  `core::ffi`/`rstsr_cblas_base` re-exports and drops the qualified prefixes.
- The script rewrites every link name to `$NEWLAPACK` / `$NEWLAPACK$ILP64` and
  writes the three files (`mod.rs`, `ffi_content.rs`, `loader.rs`) per module.
  It asserts the expected surface before writing (151 BLAS, 159 CBLAS, 2054
  LAPACK, 2 threading functions, one link name each, the alias and enum
  removals, and one dyload lookup per width). There is no separate checker
  script.
- The framework is not a `lib*` file: the loader carries the absolute
  `Accelerate.framework` / `vecLib.framework` paths, and accepts
  `RSTSR_DYLOAD_ACCELERATE` / `RSTSR_DYLOAD`.
- `--check` (`python3 perform_bindgen.py --check`) compares regenerated output
  with the committed files; it also needs macOS.

`util_dyload.py` (repo root) derives dyload symbol strings from `#[link_name]`
when present (stripping bindgen's `\u{1}_` marker) and emits one `#[cfg(...)]`-
gated lookup per symbol, which is what makes the ILP64 symbol selection work.
Crates whose generated files have no `link_name` keep the identifier-derived
behaviour.

## Status

The committed `src/` is the generator's macOS output since 2026-12-07 (SDK 26.5,
`bindgen` 0.73.2, stamp kept). The hand-converted output and its two defects are
gone: the BLAS/CBLAS/LAPACK probes are the looked-up `$NEWLAPACK` /
`$NEWLAPACK$ILP64` symbols, selected by the loader table's `(cfg, names)` probe
form, and `finalize` no longer strips the bindgen stamp. (`thread_api`'s
`BLASGetThreading` is unaffected: the thread API symbols carry no suffix.)

`tests/playground.rs` runs one call per module under `dynamic_loading` in both
integer widths; `tests/link.rs` remains the static counterpart. There is still
no `bindings-drift` job for this crate in `bindings-drift.yml` because the
generator needs macOS; instead `.github/workflows/regenerate-accelerate.yml`
is the `workflow_dispatch` job that regenerates on a macOS runner, checks
reproducibility and uploads the output.

## Verification

Compile-only anywhere (the ordinary gate on a Linux host):

```bash
cd rstsr-ffi
crate=rstsr-accelerate-ffi
modules=blas,cblas,lapack,thread_api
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
```

Non-macOS compile + docs (this is exactly what docs.rs runs):

```bash
rustup target add x86_64-unknown-linux-gnu
cargo check -p rstsr-accelerate-ffi --target x86_64-unknown-linux-gnu
cargo doc -p rstsr-accelerate-ffi --no-deps --target x86_64-unknown-linux-gnu
```

On macOS, also run the tests in both modes and widths:

```bash
cargo test -p rstsr-accelerate-ffi
cargo test -p rstsr-accelerate-ffi --features ilp64
cargo test -p rstsr-accelerate-ffi --features dynamic_loading
cargo test -p rstsr-accelerate-ffi --features dynamic_loading,ilp64
cd rstsr-accelerate-ffi/scripts && python3 perform_bindgen.py --check
```

`tests/link.rs` is the static-mode counterpart (`not(feature =
"dynamic_loading")`, macOS only) and is what proves the real `$NEWLAPACK` /
`$NEWLAPACK$ILP64` names, which dyload cannot. `tests/playground.rs` is gated
`all(feature = "dynamic_loading", target_os = "macos")` and runs one call per
module in both widths.

Determinism: run the generator again, `cargo fmt --all`, then `git diff
--exit-code` - the output is byte-identical.

## Pitfalls

- **Do not run the generator off macOS.** It calls `xcrun` first and fails on
  Linux; a compile check is not a regeneration.
- **No thread-count API exists**: `thread_api.h` is a per-thread single/multi
  switch (`BLASSetThreading`/`BLASGetThreading`, macOS 15.0+, not inherited by
  new threads). `VECLIB_MAXIMUM_THREADS` is a process-global cap read once at
  the first Accelerate call. Do not add a thread-count setter to this crate;
  how a caller maps a requested count is the caller's problem.
- **`thread_api` needs macOS 15.0**, and it is a default feature; that is what
  sets the crate's floor. The new LAPACK interface needs 13.3.
- **The declaration identifiers are the netlib ones**; only the link names
  carry `$NEWLAPACK`. Grep for `$NEWLAPACK`, not for Apple-specific C names,
  when reviewing a regeneration.
- **Apple's `?dotc_`/`?dotu_` are subroutines** taking the complex result as
  first argument, unlike netlib's value-returning form. The binding follows
  Apple; downstream code cannot share those two signatures with
  `rstsr-lapack-ffi`.
- **ILP64 is the same dylib**: only the symbol suffix changes, and every
  `$NEWLAPACK` symbol has a `$NEWLAPACK$ILP64` twin (verified 2054/2054 in
  `libLAPACK`, 326/326 in `libBLAS`).
- **The framework attribute lives in `lib.rs`**, on an empty `extern` block with
  `#[cfg_attr(target_os = "macos", link(name = "Accelerate", kind =
  "framework"))]`. Do not annotate the generated extern blocks: the dyload
  splitter removes the block from `ffi_content.rs`, so a block-level attribute
  would have to be re-attached by hand.
- **`util_dyload.py` output changed shape** (four inner `#![allow]` lines
  instead of one). clippy's `large_stack_frames` lint has been renamed in *both*
  directions across nightlies - `..._unopt_...` on 1.100 (Sept 2026) and
  `large_stack_frames` on 1.102 (Dec 2026) - and `-D warnings` turns either a
  renamed or an unknown spelling into an error. The template allows both names
  plus `unknown_lints` and `renamed_and_removed_lints`, and that whole block must
  be regenerated, not hand-edited. The sibling crates' committed
  `dyload_initializer.rs` files were synced once for this.
- **Verify with the CI toolchain, not the local one.** `rust-toolchain.toml`
  floats on `nightly`, and rustup does not auto-update an installed nightly, so a
  months-old local nightly differs from the runner's. `rustup update nightly`
  before the clippy/test matrix, or the lint rename above only shows up in CI.
- **Version policy**: an SDK refresh is a patch bump unless a signature changes
  (then the middle number), none for a stamp-only regeneration. Record the SDK /
  vecLib / LAPACK version in the crate readme's version line,
  `header/PROVENANCE.md`, and the repo-root `readme.md` table row; update
  `Cargo.toml` and the changelog in the same change.
