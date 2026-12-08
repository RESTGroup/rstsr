---
sidebar_label: 0014 - Unified FFI module layout
sidebar_position: 14
rstsr_meta:
  date: 2026-12-07
  rstsr_version: "0.10.4"
  ai_generated: true
---

# ADR 0014 - Unified FFI module layout: three generated files, lazy per-symbol loading

## Context

The `rstsr-ffi` crates bind seven BLAS/LAPACK distributions (Reference
LAPACK, OpenBLAS, oneAPI MKL, BLIS/FLAME, AOCL, KML, Apple Accelerate) whose
APIs overlap heavily but whose libraries, sonames, probes and load
diagnostics differ. The previous layout emitted five generated files per
module (`ffi_base.rs`, `ffi_extern.rs`, `dyload_struct.rs`,
`dyload_initializer.rs`, `dyload_compatible.rs`): the bindgen declarations, a
crate-level `DyLoadLib` with one huge initializer, and several files per
module carrying the loader. The declarations were copied into every crate
that bound the same library, and every module carried its own copy of the
loading machinery. The cost was mostly paid by consumers of
`dynamic_loading`: measured cold debug builds ranged from 152 MB to 1.69 GB
per crate, 3.26 GB for the largest with debuginfo (which is what consumers
get), 1.9-64 s, of which 55-70 % was incremental cache.

The migration replaced that layout in all seven crates (Accelerate's committed
output was converted by hand and awaits a macOS regeneration). It must leave a
record of the target shape because new distributions will be bound from the
rewritten `update-ffi-blas` skill, and because the shape deliberately
deviates from cudarc's `sys` module, which was the stylistic reference.

## Decision

1. **Exactly three generated files per module.** `src/<module>/mod.rs` is the
   crate-owned glue (`MOD_NAME`, `mod ffi_content` with a re-export,
   `mod loader` with the exports); it is byte-identical in every crate and is
   never symlinked. `src/<module>/ffi_content.rs` is the crate-independent
   binding content: the bindgen types, one wrapper per function, one accessor
   per data global, any token prelude, and no loader facts; it is the only
   file that may be a symlink. `src/<module>/loader.rs` is crate-local:
   `LIB_NAME*`, the candidate list, the probe set and panic texts, and the
   library handle; it is never symlinked. The legacy five-file set, the
   crate-level loader module, `DyLoadLib` and the `mod_template.rs` scaffold
   are gone.

2. **Declarations shared by git symlink.** Crates that bind the same library
   share its `ffi_content.rs`; the shared modules are the netlib/LAPACKE
   modules of `rstsr-lapack-ffi` (openblas `lapack`/`lapacke`, blis `lapack`,
   aocl `lapack`/`lapacke`, kml `blas`/`lapack`). The consuming crate always
   owns its `mod.rs` and `loader.rs`, so a shared module still loads that
   crate's distribution. Sharing is visible in the tree, and there is one
   place to change the declarations.

3. **One generator per crate.** `scripts/perform_bindgen.py` holds the
   per-module loader table, drives bindgen, applies the crate's text patches,
   writes the three files, and runs `cargo fmt` for the crate. It is run from
   `scripts/` because paths are derived from the working directory. Each
   crate's `--check` mode regenerates into `scripts/tmp/` and compares with
   the committed output (rustfmt-normalized), including the shared symlink
   targets and the crate-owned files; it is the reproducibility gate.

4. **Lazy per-symbol loading, one adapter shape in both modes.** Under
   `dynamic_loading`, each function is a `pub unsafe fn` that caches its
   symbol in its own `AtomicPtr<()>` (Acquire load, Release store); a null
   cache entry calls a non-generic `lookup(name)`. A failed lookup leaves the
   cache empty, so the next call retries. Link mode exposes the same public
   signature and calls a nested `extern "C"` declaration instead. Data globals
   become accessors (`*mut T` / `*const T`); variadic C functions take named
   parameters in both modes. There is no safe wrapper layer.

5. **Loader state is per module.** Under `dynamic_loading`, each module
   exports `loaded_library_paths()`, `lookup`, `lookup_ptr` and the fallible
   `try_lookup_ptr`; the crate-level `LIB_NAME*` constants and the crate-level
   candidate function are retired. Probing happens on the module's first
   lookup, and a failed probe reports the module, the probe symbols and the
   loaded paths.

6. **Deviations from cudarc.** cudarc's shape is followed (same signature in
   both modes, no safe wrapper, per-symbol lazy cache); its literal mechanism
   is not. cudarc's `OnceLock<_F>` plus generic `load::<F>` costs far more
   debug info per symbol (about 82.8 KB, against 2.7 KB for this
   non-generic `AtomicPtr` form) and it monomorphizes `load` per signature.
   cudarc also has one library and one module file per crate; here several
   crates bind the same library, so the loader facts cannot live in the shared
   file - hence the three-file split rather than cudarc's single `sys/mod.rs`.

## Considered

- **Keep the five-file split** - rejected: the loader duplication is what made
  every module carry the same machinery, and the crate-level `DyLoadLib`
  kept one huge initializer in the build.
- **A single generated file per module** (bindings, adapters and loader
  together) - rejected: the shared binding file would then carry crate-local
  library names and candidates, so it could not be shared by symlink, and
  every crate would copy the declarations again.
- **Copy the shared declarations instead of symlinking** - rejected: drift
  between crates is undetectable and a fix must be applied per crate.
- **cudarc's generic adapter verbatim** - rejected: measurably larger per
  symbol and it monomorphizes the loader; the shape, not the mechanism, is
  what the crates need.
- **One crate-level loader module** - rejected: a symlinked module would
  reference `crate::dyload`, which only exists in the consuming crate's
  layout, and the diagnostics would lose the module path. The reused loader
  code is generated into each `loader.rs` instead.
- **A Rust source generator** - out of scope: the Python emitter already owns
  the post-processing and the per-crate tables; replacing it would be a
  separate change.

## Consequences

- **API break for FFI users.** Linked `extern` items become `unsafe fn`
  wrappers with the same signatures; data globals become accessor functions;
  variadic declarations take named parameters; `DyLoadLib`, `dyload_lib()`
  and `__libraries*` disappear in favour of module-level accessors. Downstream
  crates must bump when they adopt the release.
- **Build and disk cost drop.** The largest cold debug build fell from
  3.26 GB / 83 s to 0.49 GB / 11 s with debuginfo, and from 1.69 GB / 64 s to
  0.42 GB / 9.6 s without. Each crate's readme documents the workspace
  profile guidance that removes most of the remaining incremental cache.
- **Shared files are symlinks.** Publishing dereferences them, so the crate
  packages stay complete; a Windows checkout needs `core.symlinks` and a
  symlink-capable environment. CI runs on Linux and macOS.
- **Regeneration is a gate.** `--check` catches generator drift and symlink
  breakage; CI runs it for the six Linux-generatable crates. A change to a
  shared binding means regenerating `rstsr-lapack-ffi` first and then the
  consumers.
- **Apple Accelerate is transitional.** Its committed output was converted by
  hand from the old files; the generator has not produced it, the probe names
  still need correction, and no drift job covers the crate until it is
  regenerated on macOS. Until then it is not evidence that the other six
  crates' regeneration path works.
- **Generated files are not edited.** A wrong output means fixing the
  generator or its per-crate table and regenerating; hand edits are lost on
  the next run and fail `--check`.
