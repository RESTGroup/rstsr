---
sidebar_label: 0018 - Shared CUDA/HIP source
sidebar_position: 18
rstsr_meta:
  date: 2026-12-15
  rstsr_version: "0.11.0-alpha.1"
  ai_generated: true
---

# ADR 0018 - Shared CUDA/HIP source and backend seams

*Accepted 2026-12-15. This record supersedes only the HIP-fresh-files decision
in OP-5 of skill `driver-translation-parity`.*

## Context

The CPU-to-CUDA linalg tier is a mechanical translation with its own builders,
driver seams and translations. CUDA and HIP instead share the same
device-generic tensor algorithms and memory model behind cudarc-shaped APIs;
their substantive differences occur at vendor FFI, kernel-compilation and
compute-policy boundaries. Copying the CUDA tree for HIP would create two
sources for unchanged logic and let correctness fixes drift apart.

## Decision

### 1. CUDA owns the shared physical source

`rstsr-cuda` owns the physical implementation shared with `rstsr-hip`. The HIP
crate reaches that implementation through relative symlinks, not copies or
`include!`. Crate identity files, build scripts, public crate roots,
documentation and backend-specific test entries remain real files owned by
their respective crates. Each crate remains independently publishable.

### 2. Backend selection is a build fact

Only the HIP build script sets `cfg(rstsr_hip)`; both crates declare it to the
cfg checker. This cfg is not a user-selectable feature and does not join either
crate's public feature graph. `cfg(not(rstsr_hip))` preserves CUDA behavior.
A module may use `hiprc::import_as_cuda as cudarc` under this cfg while keeping
its existing cudarc-shaped implementation.

### 3. Vendor differences live at the lowest seam

Shared builders, layout handling, ownership and control flow stay unchanged.
Genuine vendor differences use small, named cfg arms at the lowest appropriate
FFI, handle, symbol, kernel-compilation or compute-policy seam. Every numeric
value, symbol, function signature, version rule and architecture capability has
an explicit backend mapping or refusal. An absent routine or policy returns a
named error; no numeric alias or silent substitute supplies a different
operation.

When backend-specific control flow dominates a file, replace that symlink with
a real HIP file and record the divergence and reason in the crate's divergence
documentation. This is an exception for readability, not a second copy of the
whole backend.

### 4. Existing translation rulings retain their scope

ADR-0013 and R1-R4 of `driver-translation-parity` continue to govern the
CPU-to-CUDA translation and its path/statement ratchets. CUDA-to-HIP sharing is
not a claim of textual CPU-to-HIP parity. Shared changes receive dual-backend
review and validation, while HIP-specific behavior receives its own numerical
and hardware tests.

OP-1's tensor-operand seam and the rejection of a `Raw`-generic CPU seam remain
unchanged, as do OP-2 through OP-4 and all other owner rulings. Only OP-5's
requirement for fresh HIP translation file pairs is superseded.

### Amendment 2026-12-16: cfg-gated HIP arms may live in the shared tree

Decision 1 listed "documentation and backend-specific files" among the real
files owned by their respective crates. Review found this reads as if every
HIP-only item must be a physically separate file, which forced either copies or
awkward indirection for small, fully HIP-owned pieces. We amend the ruling
explicitly:

- **Canonical aliases.** `cfg(rstsr_hip)` re-export arms in a shared source
  file (for example `DeviceHip` in the shared `prelude`/`device` module) are a
  lowest-seam shared-source arm, not an ownership violation. They add zero code
  under `not(rstsr_hip)` and the CUDA spellings remain the compiled names.
- **HIP-only modules and module docs.** A whole-file `#[cfg(rstsr_hip)]` module
  (for example a kernels/eigh module) and a HIP-only module document
  (`*-doc.md`, or its `#[doc = include_str!]` arm) may physically live in the
  CUDA-owned shared tree when the HIP content is a named arm of a shared
  module, not a fork of a CUDA-owned file. The inactive arm ships inertly inside
  the CUDA package (dead text or an uncalled cfg arm); a packaging check that
  dereferences symlinks already covers this, and `not(rstsr_hip)` builds must
  not compile, expose, or document the arm.
- **The boundary stands.** Crate roots (`lib.rs`), `Cargo.toml` manifests and
  build scripts, support/readme documents, test entry binaries and their
  `main.rs` seams remain real per-crate files. This amendment does not license a
  wholesale HIP directory inside the CUDA tree: the file list stays the
  shared-source set plus the small named arms above, each recorded in review.

## Considered

- **A fresh HIP translation of the CUDA tree.** Rejected as the default: it
  duplicates device-generic code and makes every later CUDA fix a second manual
  port. A real HIP file remains available under Decision 3.
- **A generic CPU builder or a second device-abstraction layer.** Rejected: the
  existing tensor-operand seam intentionally absorbs library-specific API
  differences. Generalizing the CPU seam would hide those differences and
  overturn OP-1 without improving the CUDA-to-HIP boundary.
- **Unconditional HIP branches or a vendor-neutral rewrite.** Rejected: they
  would churn working CUDA code and risk changing established behavior. Cfg
  arms keep vendor differences beside the shared logic they specialize.
- **Sharing manifests, crate roots, and backend-specific support/test entries.**
  Rejected: dependencies, ABI selection, support contracts, and test topology
  need real per-crate owners. Canonical aliases and narrow HIP module documents
  are instead governed by the dated shared-source amendment above.

## Consequences

- Correctness fixes to shared logic have one physical source, and cfg selection
  adds no runtime dispatch or wrapper cost. Both crates still compile the
  implementation independently.
- A shared edit can affect two backends. Review must show unchanged behavior
  under `not(rstsr_hip)` and run the CUDA checks affected by the edit as well as
  the corresponding HIP tests.
- Real-file exceptions are visible divergences that need justification and
  documentation; they are not silent forks of the backend.
- Development checkouts need working relative symlinks. Packaging and CI must
  reject dangling links and verify that each published crate contains complete,
  dereferenced sources.
- ADR-0013 points to this record, and `driver-translation-parity` §3 and OP-5
  state the widened scope without erasing their earlier rulings.
