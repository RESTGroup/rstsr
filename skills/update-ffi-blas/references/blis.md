# rstsr-blis-ffi (BLIS and FLAME)

Upstream: [BLIS](https://github.com/flame/blis) and
[FLAME](https://github.com/flame/libflame). The crate generates `blis_x86_64`
(from `blis.h`) and `flame` (from `FLAME.h`); `lapack` shares its bindings with
`rstsr-lapack-ffi` - only `ffi_content.rs` is a git symlink there, while the
crate-owned `mod.rs` and the crate-local `loader.rs` are generated here and
load FLAME, not netlib LAPACK.

## Upstream

Per-developer checkout (e.g. `~/Git-Others/blis`); read the real location from
the repo-root `AGENTS.local.md` / `CLAUDE.local.md` and record it there if it
is missing. Pin the newest **release tag** (`git tag --sort=-v:refname | head -1`;
the crate currently tracks BLIS v2.0). The binding input is **not** the
source tree: both headers are produced by a build. Configure BLIS for x86_64,
build it, then configure/build FLAME against that build, as the crate readme
describes:

```bash
# BLIS
./configure --enable-shared --enable-cblas --enable-blas \
    --enable-threading=openmp,pthread x86_64
# FLAME, in its own checkout
LDFLAGS=-L<blis-build-dir> LIBS=-lblis ./configure \
    --enable-dynamic-build --enable-lapack2flame
```

Copy the resulting `blis.h` and `FLAME.h` into `header/`. The header is
architecture-specific and the tracked module is `blis_x86_64`: regenerating on
another architecture changes the item set and the module name, so treat that
as an owner decision, not a routine update.

## Vendored headers

`header/` holds exactly `blis.h` and `FLAME.h`; refresh both from the new
build and byte-verify. `src/blis_types.rs` (integer and complex aliases) is
hand-written and is not produced by any script - keep it out of the
regeneration diff unless upstream changed a type.

## Generator

`perform_bindgen.py` is the only generator; run it from its own directory
(paths come from `os.getcwd()`), with the `bindgen` CLI on PATH and a Python
that carries `tree_sitter` + `tree_sitter_rust`:

```bash
cd rstsr-blis-ffi/scripts
python3 perform_bindgen.py
```

- `LOADER_BY_MODULE` is the per-module table (library names, candidates,
  probes, extra candidates). The script writes the three files (`mod.rs`,
  `ffi_content.rs`, `loader.rs`) for `blis_x86_64` and `flame`, and only
  `mod.rs` + `loader.rs` for `lapack`; the last requires
  `rstsr-lapack-ffi/src/lapack/ffi_content.rs`, so run the
  `rstsr-lapack-ffi` generator first.
- The `lapack` loader uses `FLAME` and probes `dsyevd_`; `blis_x86_64` probes
  `bli_thread_set_num_threads`, `dgemm_` and `cblas_dgemm` (all must resolve)
  and accepts `libblis-mt` / `libblis_mt` as an AOCL-BLIS fallback (loading
  AOCL through this crate is unsupported).
- The script prints the `bindgen` version, runs `cargo fmt -p
  rstsr-blis-ffi`, and leaves `scripts/tmp/` as gitignored scratch.
- `--check`: `python3 perform_bindgen.py --check` regenerates into
  `scripts/tmp/` and compares the committed files (rustfmt-normalized),
  including the `lapack` symlink target; non-zero exit on drift. CI runs it in
  `.github/workflows/clippy.yml` (`bindings-drift`).

## Verification

```bash
cd rstsr-ffi
crate=rstsr-blis-ffi
modules=x86_64,lapack,flame
modules_ilp64=x86_64,lapack          # flame and ilp64 are mutually exclusive
for features in "$modules" "dynamic_loading,$modules" \
                "dynamic_loading,ilp64,$modules_ilp64" \
                "dynamic_loading,lp64_as_int,$modules" \
                "ilp64,$modules_ilp64"; do
    cargo check -p "$crate" --all-targets --features "$features"
    cargo clippy -p "$crate" --all-targets --features "$features" -- -D warnings
done
cargo clippy -p "$crate" --all-targets --all-features -- -D warnings   # clippy only
cargo check -p "$crate" --all-targets --no-default-features
cargo clippy -p "$crate" --all-targets --no-default-features -- -D warnings
cargo fmt --all -- --check
cd rstsr-blis-ffi/scripts && python3 perform_bindgen.py --check
```

- `cargo check --all-features` is not a valid plain build here (`flame` +
  `ilp64`); run `--all-features` under clippy, as CI does.
- Where BLIS/FLAME are installed, a scratch example with
  `--features dynamic_loading` should print `bli_info_get_version_str()`, run
  a `cblas_dgemm`, and call `lapack::dsyevd_`; `RSTSR_DYLOAD_BLIS` /
  `RSTSR_DYLOAD_FLAME` select the libraries. Delete the example afterwards.
- No binding checker beyond `--check`. Review the diff: changes should be
  confined to the regenerated module files (and `header/` when refreshed).

## Pitfalls

- **The headers come from a build, not the repo.** Refreshing `header/` from
  the checkout's source tree is the silent failure mode; use the configured
  build output.
- **`lapack` provenance is netlib.** Its local loader loads FLAME, but the
  declarations track `rstsr-lapack-ffi`'s LAPACK version, not the BLIS tag -
  the same accepted skew as OpenBLAS.
- **Run the lapack generator first.** `--check` and a real run of this crate
  read `rstsr-lapack-ffi/src/lapack/ffi_content.rs`; a missing file aborts
  with that message.
- **x86_64 generated.** The `x86_64` feature defaults on; the
  architecture-independent items also build on arm64, but the
  architecture-dependent surface is not generated for it.
- **Version policy**: patch by default, bump the middle number for a
  user-visible break (e.g. removed or retyped functions), none for a
  stamp-only regeneration. Update the crate readme's version line + changelog,
  `Cargo.toml`, and the root `readme.md` table row.
