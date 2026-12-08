# rstsr-mkl-ffi (Intel oneAPI MKL)

Upstream: [Intel oneAPI MKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl-download.html)
(Math Kernel Library). A binary-only distribution - there is no source
checkout. The crate generates the modules `blas`, `cblas`, `lapack`, `lapacke`
and `service`, plus the shared `mkl_types`.

## Upstream distribution

The upstream "checkout" is the **install tree**, and where it sits is
per-developer: find it in the repo-root `AGENTS.local.md` / `CLAUDE.local.md`
(a `Resources and Directories` entry; example `~/intel/oneapi/mkl/<version>`).
The non-root default of the offline installer is `$HOME/intel/oneapi`;
installs must not use `sudo` (root installs go to `/opt/intel/oneapi`, a
different tree than the one the crate's dyload search and the recorded path
assume).

Get a newer version from the download page's Linux "offline installer" link
(direct `registrationcenter-download.intel.com` URL, no registration), keep it
wherever you keep downloads, then:

```bash
cd <download dir>
wget <intel-onemkl-<version>_offline.sh URL>
sh ./intel-onemkl-<version>_offline.sh -a --silent --eula accept \
    --install-dir="$HOME/intel/oneapi"
```

Record the installer and the resulting install tree in `CLAUDE.local.md`;
later runs read the location from there, not from this reference.

The download page is not scriptable (it answers 403 to non-browser clients), so
the Linux offline `.sh` URL has to be found elsewhere: vcpkg's
`ports/intel-mkl/portfile.cmake` records the current `IRC_NAS` directory plus
the exact filename for each platform (2026.2.0 = build `.890`, dir
`97415287-271a-4d14-967f-72e2d9ceeb1e`); probe the candidate with `curl -I` and
confirm the `Content-Length` before downloading.

The version to record is in `mkl/<ver>/include/mkl_version.h`
(`INTEL_MKL_VERSION`, e.g. `20260100` = 2026.1, `20260200` = 2026.2;
`__INTEL_MKL_BUILD_DATE` is the release build date). PyPI `mkl-include` / `mkl`
wheels are an alternative header/lib source but not the tracked install.

## Vendored headers

`header/` is the binding input: the classic C headers copied verbatim from
`mkl/<ver>/include` (48 headers as of 2026.2). The install's
`*_omp_offload.h` / `*_omp_variant.h` headers are **not** vendored - the crate
binds the classic interface only. Refresh each already-vendored file from the
new install and byte-verify (any difference beyond the ones upstream really
changed is a sign of a hand edit or a stale copy).

Until 2026-10 the crate also vendored `header/symbol_table.txt` (a 2.5 MB
`nm -D` dump of `libmkl_rt.so`) for a generator-side coverage assert. It was
removed as repository noise; the library-coverage check now lives in this
procedure (see Verification).

## Generator

Two jupytext-style scripts under `rstsr-mkl-ffi/scripts/`: `perform_bindgen.py`
generates the five modules, and `gen_types.py` produces the generated half of
`src/mkl_types.rs`. Run them as plain Python from that directory (cwd matters -
paths are built from `os.getcwd()`), with the Python that carries
`tree_sitter` + `tree_sitter_rust` and the `bindgen` CLI on PATH:

```bash
cd rstsr-mkl-ffi/scripts
python3 perform_bindgen.py      # five modules: three files each + cargo fmt
python3 gen_types.py            # only the generated half of src/mkl_types.rs
```

- `perform_bindgen.py` copies `header/` -> `scripts/tmp/`, writes
  `tmp/mkl_types_rstsr.h` (the `#define`-to-`typedef` pre-processing that
  `gen_types.py` also needs), runs bindgen for `blas`, `cblas`, `lapack`,
  `lapacke` and `service`, applies the tree-sitter post-processing, and emits
  exactly three files per module from `LOADER_BY_MODULE`: `mod.rs` (crate-owned
  glue), `ffi_content.rs` (the bindings) and `loader.rs` (crate-local loader
  facts: `mkl_rt`, the `MKL_ROOT`/`MKLROOT`/home candidates, probes, panic
  texts). It then runs `cargo fmt -p rstsr-mkl-ffi`.
- `gen_types.py` writes `scripts/tmp/mkl_types_rstsr.h` and
  `scripts/tmp/mkl_types.rs`; it touches no file under `src/`. `src/mkl_types.rs`
  is half hand-written and its generated part must be merged by hand after
  `gen_types.py`: keep the preamble (imports, cfg-selected
  `MKL_INT`/`MKL_UINT`/`MKL_LONG`, fixed-width aliases) and append the
  regenerated part, dropping the `_MKL_Complex8/16` structs and the generated
  `MKL_INT*`/`MKL_UINT*`/`MKL_LONG`/`MKL_F16`/`MKL_BF16`/`MKL_E5M2`/`MKL_E4M3`
  aliases (the preamble defines them), and stripping `::core::ffi::` prefixes.
  A merge-only change is invisible to `perform_bindgen.py`, so it is easy to
  forget - diff `src/mkl_types.rs` explicitly.
- **Recheck the hand-merge every run.** Diff the raw bindgen output
  (`scripts/tmp/mkl_types.rs`) against the committed `src/mkl_types.rs`: every
  difference must be either an upstream change or one of the adaptations listed
  above. Bindgen or upstream can add, rename or retype items such that an
  adaptation no longer fits; when that happens, edit `src/mkl_types.rs`
  accordingly - and update this reference, so the next run inherits the
  knowledge.
- `--check`: `python3 perform_bindgen.py --check` regenerates into
  `scripts/tmp/` and compares the committed three files per module
  (rustfmt-normalized); non-zero exit on drift. It does not cover the
  hand-merged `src/mkl_types.rs` or `gen_types.py`. CI runs it in
  `.github/workflows/clippy.yml` (`bindings-drift`).

The only text-patch assertion left in `perform_bindgen.py` is the `MKLVersion`
block; the old symbol-coverage assert went with the vendored table. Review the
diff - not the exit status - for every module.

## Verification

```bash
cd rstsr-ffi
crate=rstsr-mkl-ffi
modules=blas,cblas,lapack,lapacke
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
cd rstsr-mkl-ffi/scripts && python3 perform_bindgen.py --check
```

- For a runtime smoke, use a scratch example (`--features dynamic_loading`)
  that prints `service::MKL_Get_Version` and runs a `cblas_dgemm`.
  `$HOME/intel/oneapi/mkl/latest/lib` is already one of the dyload candidates,
  so the user install is found without setting `RSTSR_DYLOAD_MKL`; delete the
  example afterwards. A threaded routine may first fail with `undefined
  symbol: omp_get_num_procs` - see the pitfalls.
- **Library-coverage audit** (this is what the removed vendored symbol table
  used to enforce): every lapack name the generator binds must be exported by
  the runtime library, as both `<name>` and `<name>_`. With the install at hand:

  ```bash
  # <install tree> = the one recorded in CLAUDE.local.md, e.g. ~/intel/oneapi/mkl/2026.2
  nm -D <install tree>/lib/libmkl_rt.so | awk '{print $NF}' | LC_ALL=C sort -u > /tmp/mkl_exports.txt
  grep -oE '^void[[:space:]]+[A-Za-z_][A-Za-z0-9_]*' rstsr-mkl-ffi/header/mkl_lapack.h \
      | awk '{print tolower($2)}' | sed -e 's/_64$//' -e 's/_$//' | LC_ALL=C sort -u > /tmp/mkl_names.txt
  { sed 's/$/_/' /tmp/mkl_names.txt; cat /tmp/mkl_names.txt; } | LC_ALL=C sort -u \
      | LC_ALL=C comm -23 - /tmp/mkl_exports.txt     # must print nothing
  ```

  Keep the `LC_ALL=C` sorts: `comm`'s collation differs from plain `sort`'s
  locale order, and mixing the two silently reports phantom missing symbols.
  (`_64` declarations are folded onto the canonical name by the generator; the
  uppercase spelling is a Rust-level alias, so it needs no extra symbol.)
- No automated coverage checker beyond that; `--check` only proves the
  regeneration reproduces the committed output. Diff review: the post-update
  diff should be limited to the headers that changed upstream,
  `src/mkl_types.rs`, and the modules whose headers changed.

## Pitfalls

- **Ordering**: `perform_bindgen.py` writes its own `mkl_types_rstsr.h` into
  `scripts/tmp/`, so the module run no longer depends on `gen_types.py`;
  `gen_types.py` is needed only for the `src/mkl_types.rs` half.
- **OpenMP runtime**: `dynamic_loading` users can hit
  `libmkl_intel_thread.so.3: undefined symbol: omp_get_num_procs` on the first
  threaded call - a plain Rust binary loads no OpenMP runtime, and MKL's
  threading layers deliberately leave the `omp_*` symbols for the application
  to provide. Working setups: `MKL_THREADING_LAYER=SEQUENTIAL`/`GNU`, or
  `LD_PRELOAD=$HOME/intel/oneapi/compiler/latest/lib/libiomp5.so`. Do not
  "fix" this by having the crate dlopen libiomp5 itself: loading an OpenMP
  runtime is the host application's decision (mixing libiomp5 with libgomp in
  one process is the classic failure it avoids).
- **Stale vendored headers are silent**: the generator never reads the MKL
  install, only `header/`.
- **`src/mkl_types.rs` is hand-merged** - the one file a script cannot update
  for you.
- **Upstream drops constants**: MKL removes dead CPU-target values as it retires
  them (2026.1 dropped the Knights-Landing/old-AVX `MKL_CBWR_*` and
  `MKL_ENABLE_*` values). Removed Rust items are user-visible breakage: list
  them under API Breaking in the changelog.
- **Version policy**: same as the other references - patch by default, bump the
  middle number for a user-visible break (here: the constant removals made
  0.2.1 -> 0.3.0), no bump for a stamp-only regeneration. Update the crate
  readme's version line + changelog, `Cargo.toml`, and the root `readme.md`
  table row.
- The `libmkl_rt.so` **SONAME** bumps between major series (`.so.2` -> `.so.3`
  at 2026.0). Dynamic loading by filename is unaffected; it matters only for
  programs linking `-lmkl_rt`.
