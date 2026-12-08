# rstsr-accelerate-ffi (Apple Accelerate)

Upstream: [Apple Accelerate](https://developer.apple.com/documentation/accelerate)
(vecLib), the macOS system framework. There is no source checkout: the
binding input is the six headers copied from the macOS SDK (see
`header/PROVENANCE.md`). The crate generates `blas`, `cblas`, `lapack` and
`thread_api`. It compiles on any platform, but only **links** on macOS.

## Vendored headers

`header/` holds `blas_new.h`, `cblas_new.h`, `lapack.h`, `lapack_types.h`,
`lapack_version.h` and `thread_api.h`, copied verbatim from the SDK's
`System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/Headers`
directory. The tracked version is macOS SDK 26.5 (vecLib-1126.100), whose new LAPACK
interface is LAPACK v3.12.0. Refresh all six from a newer SDK, update the
provenance table (sizes and SHA-256), and keep the copy byte-identical.

## Generator

`perform_bindgen.py` is the only generator and runs **on macOS only** (it calls
`xcrun --show-sdk-path`). Run it from its own directory with `bindgen` 0.73.2
(the script asserts the version), a Python with `tree_sitter` +
`tree_sitter_rust`, and the SDK installed:

```bash
cd rstsr-accelerate-ffi/scripts
python3 perform_bindgen.py
```

- The script runs bindgen with `-DACCELERATE_NEW_LAPACK` and the SDK sysroot,
  rewrites every link name to `$NEWLAPACK` / `$NEWLAPACK$ILP64`, and writes the
  three files (`mod.rs`, `ffi_content.rs`, `loader.rs`) per module. It asserts
  the expected surface before writing (151 BLAS, 159 CBLAS, 2054 LAPACK, 2
  threading functions, one link name each).
- The framework is not a `lib*` file: the loader carries the absolute
  `Accelerate.framework` / `vecLib.framework` paths, and accepts
  `RSTSR_DYLOAD_ACCELERATE` / `RSTSR_DYLOAD`.
- `--check` (`python3 perform_bindgen.py --check`) compares regenerated output
  with the committed files; it also needs macOS.

## Status: not yet regenerated

The committed `src/` was **hand-converted** from the previous five-file output
on Linux; the rewritten generator has never produced it. Two known items are
pending for the owner's macOS session:

1. **Probes name legacy symbols.** The BLAS/CBLAS/LAPACK probes are `dgemm_`,
   `cblas_dgemm` and `dgesv_`, while the bound symbols are
   `dgemm$NEWLAPACK`, `cblas_dgemm$NEWLAPACK` and `dgesv$NEWLAPACK` (and the
   `$NEWLAPACK$ILP64` variants under `ilp64`). The probes therefore validate
   the wrong thing; they must become the looked-up symbols. (`thread_api`'s
   `BLASGetThreading` is unaffected: the thread API symbols carry no suffix.)
2. **bindgen's stamp is stripped** by the script's `finalize`, unlike every
   other crate; the regeneration should keep it.

Do not report this crate as regenerated or verified until a macOS run
replaces the committed files. There is no `bindings-drift` job for it in
`.github/workflows/clippy.yml`; the per-crate `clippy` matrix does cover it.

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

On macOS, also run the tests in both modes and widths:

```bash
cargo test -p rstsr-accelerate-ffi
cargo test -p rstsr-accelerate-ffi --features ilp64
cargo test -p rstsr-accelerate-ffi --features dynamic_loading
cargo test -p rstsr-accelerate-ffi --features dynamic_loading,ilp64
cd rstsr-accelerate-ffi/scripts && python3 perform_bindgen.py --check
```

`tests/link.rs` checks the `$NEWLAPACK` link names in static mode (macOS
only); the dynamic paths need the framework, which ships with macOS.

## Pitfalls

- **Do not run the generator off macOS.** It calls `xcrun` before any bindgen
  step and fails on Linux; a compile check is not a regeneration.
- **Threading API needs macOS 15+.** `BLASSetThreading` / `BLASGetThreading`
  are `API_AVAILABLE(macos(15.0))`; the new LAPACK interface is available
  since 13.3.
- **The declaration identifiers are the netlib ones**; only the link names
  carry `$NEWLAPACK`. Grep for `$NEWLAPACK`, not for Apple-specific C names,
  when reviewing a regeneration.
- **Version policy**: patch by default, bump the middle number for a
  user-visible break, none for a stamp-only regeneration. Update the crate
  readme's version line + changelog, `Cargo.toml`, and the root `readme.md`
  table row. Record the SDK and framework version in `header/PROVENANCE.md`
  and the readme.
