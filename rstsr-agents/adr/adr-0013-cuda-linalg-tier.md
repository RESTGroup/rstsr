---
sidebar_label: 0013 - CUDA linalg tier
sidebar_position: 13
rstsr_meta:
  date: 2026-12-07
  rstsr_version: "0.10.4"
  ai_generated: true
---

# ADR 0013 - CUDA linalg tier: sharing boundary and memory discipline

*Amended 2026-12-14 by ADR-0017: `trsm` and the cuSOLVER drivers now resolve the runtime
compute policy (the handle math mode and emulation controls), and the cuSOLVER handle carries a
lock over those controls. The memory contract of §6 is unchanged.*

*Amended 2026-12-15 by ADR-0018: §§1-2 continue to govern the CPU-to-CUDA
translation. CUDA-to-HIP uses relative symlinks to the CUDA implementation,
with lowest-seam cfg exceptions, rather than fresh translation file pairs.
ADR-0018 supersedes only OP-5's HIP-fresh-files decision; the tensor-operand
seam, memory discipline and CPU-to-CUDA parity rules are unchanged.*

*Amended 2026-12-16: nonempty `sysv`/`hesv` solves take a narrow
`Xsytrs`/`Xhetrs` pivot-ordering exception. The default `info` reporting
contract is unchanged; see the dated amendment.*

*Amended 2026-12-17: `lstsq` lands as a composite thin-`GESVD` + matmul entry
without a `gelsd` builder or driver, under a normal-range contract. As a
declared exception to the tier's default no-readback policy, each non-zero
`lstsq` slice reads `S` to the host once (four host reads under
`linalg_check_info`, including the three GESVD `info` read-backs). The
historical absence statements in §§4 and 6 are annotated; see the dated
amendment.*

## Context

The BLAS devices serve `rt::linalg` through four layers: the LAPACKE
translation layer (ADR-0009), the builder layer (ADR-0010), and above them
the per-matrix reference impls and the `LinalgAPI<Inp>` traits of
`rstsr-linalg-traits`, whose entries loop over the matrix slices of a stack.
`DeviceCuda` could not join any of the lower layers: `BlasDriverBaseAPI<T>`
pins `Raw = Vec<T>`, the CPU drivers are synchronous calls that return
`info` on the host, and cuBLAS / cuSOLVER are column-major-only C libraries
whose calls are enqueued on a stream, write `info` to **device memory**, and
are reached through cudarc, not through `rstsr-ffi`.

The maintainers' principle for the CUDA work was *"direct translation of
CPU (BLAS) algorithms, just in a CUDA framework"*: for a concrete dtype and
argument shape, the high-level API must read the same on CUDA as on
OpenBLAS, and the device code should be checkable against the CPU code
rather than designed anew.

## Decision

### 1. Sharing boundary

`DeviceCuda` implements **no** CPU `*DriverAPI` trait and reuses **no** CPU
builder; no bound of a CPU trait is narrowed for it. What is shared: the
`LinalgAPI<Inp>` traits, the device-generic `stack.rs` walker, and the
device-generic helpers of `rstsr-core` — `overwritable_convert[_with_order]`
and `TensorMutable`, `get_output_order`, `flip_trans` (the last three moved
from `rstsr-blas-traits` into core so that a device without a BLAS library
can call them). `rstsr-cuda` depends on `rstsr-core`, `rstsr-linalg-traits`
and `rstsr-blas-traits` — the last for the scalar marker `BlasFloat`, which
the shared entry traits are written against (`CudaBlasFloat: BlasFloat`).
The edge is accepted, not a violation of this boundary: re-exporting the
marker from `rstsr-linalg-traits` would move the same dependency one crate
along (owner, 2026-12-07).

### 2. Twins, not parameterized builders

Every CUDA builder (`rstsr-cuda/src/linalg/blas3/trsm.rs`,
`linalg/lapack_solve/potrf.rs`, `linalg/lapack_eigh/syevd.rs`,
`sygvd.rs`, each with its seam trait beside it), every translation
(`src/driver_impl/{cublas,cusolver}/<family>/<routine>.rs` — the CPU
`driver_impl/{cblas,lapack}/` tree at the CPU's relative paths) and every
entry (`linalg/func_impl/<entry>.rs`, with the per-matrix reference impls
in `linalg/ref_impl_blas.rs` — the eigensolvers split one CPU function by
routine: `ref_impl_eigh_simple_f`, `ref_impl_eigh_generalized_f` and the
`b`-dispatching `ref_impl_eigh_f`) is a **line-for-line twin** of its CPU
file. A builder and a translation keep the CPU tree's path; the translation's
file name is the routine's, with an `x` prefix when it calls a 64-bit generic
entry (`xgetrf`, `xgesvd`, `xgeqrf`, `xsytrf`, ...: ten files), and the path
test's reverse walk maps the prefix back. An entry twin is
`linalg/func_impl/<entry>.rs` (the CPU's
`rstsr-linalg-traits/src/blas_impl/<entry>.rs`, under the name the owner
chose). The mechanical rule is skill
`driver-translation-parity`; its path test
(`rstsr-cuda/tests/entry_develop/test_path_parity.rs`) is the ratchet and
its §5 table plus declared exceptions the closed difference list. A
normalized diff of the two bodies (blank lines, comments and indentation
stripped; `DeviceCuda` mapped to the CPU device parameter) must leave
`run()` identical and `internal_run()` different in the driver line and
its immediate consequences only (the seam call; the info slot and the
report where the CPU maps `info`; the workspace and the workspace query
inside the translation). The permitted differences are the substitution
table of skill `driver-translation-parity` §5 (rows T, F, J, R, D, S, P,
P′, N, I′, I, K, A, Q, W, H, M, X, U, L and the declared exceptions). This
ADR does not duplicate it. Two rows worth naming here: the CPU's
`LapackDriverAPI` bound disappears — the seam trait is the bound, one
implementor by construction, and the builder names no library atom; and
`blas_int` becomes `usize` in the builder with `i32::try_from(..)?` at the
FFI boundary, refused rather than clamped.

No argument structs or derivation enums are introduced: the builder
reuses the existing flag types, and per-dtype impls are `duplicate_item`
tables. The driver tier is the CPU's own `driver_impl/` tier, not a new
one: R2 puts the scalar trait, the `_work` thunk and the driver tier in
the translation file, and the builder keeps only the struct and the seam
trait — the retrofit of 2026-12-07.

### 3. Memory discipline

Per operand, the CPU tier's preference order is kept: zero-copy `(pointer,
ld)`; then flag flips on the same buffer; a pack (a relayout, not a
transpose) only where the CPU bridge packs too; never an unconditional
clone. In the cells of the accounting table the CUDA tier equals the CPU
tier — a Hermitian **mutable** input costs 0 in either storage order for
the one-triangle builders (`potrf`: a c-prefer buffer through `uplo` flipped
on the transposed view) and a read-only one costs the fresh result; `trsm`
costs 0 for a factor in either storage order and for a right-hand side with
one unit stride (the role swap), and `cho_solve` conjugates the right-hand
side twice instead of materializing a conjugate-transposed off-order
factor; a mutable tensor without a unit stride costs one work buffer
written back. A stack is converted once by the ownership rule, every
slice is derived from its own layout, and a per-call buffer (workspace,
info slot, pack) is one slice, never a whole stack.

*The stack-conversion sentence above is narrowed by the 2026-12-31
amendment below: where the entry policy allows, stack inputs are sliced and
converted per slice rather than materialized whole.*

**The full-matrix-output row.** A routine whose result is the whole matrix
— `syevd`'s eigenvectors in `A`, the generalized `sygvd`'s write-back of
`B` — is where the zero-copy claim stops: a row-major operand is packed
into a tight column-major scratch and written back only on a successful
`info`, one `n²` scratch and two launches per operand. That is the CPU
`lapack/` bridge's own price (LAPACKE's `?ge_trans`), and paying it is the
decision: the first draft's view trick — `uplo.flip()` plus one in-place
conjugate-transpose of `V` for a row-major `jobz = 'V'` — would have been
cheaper, and was reversed: a device-only route would have been better
than parity, which is not this rule. The one-triangle builders
keep the flip route: their result is a triangle or a right-hand side, which
the CPU builder addresses by flipping `uplo` instead of copying.

### 4. Failure reporting — the divergences that remain

By default an info-bearing call does not read `info` back and does not
synchronize. Right after the library call, one fused kernel per output
NaN-fills a failed slice and records the first failure —
`{poisoned, routine, slice, info}` — in a per-stream poison slot;
`poisoned()` reads
and clears that slot in one launch and is the only synchronization of the
policy. The eigensolvers are the two-output case: `eigh` fills the
eigenvector matrix and the eigenvalues, `eigvalsh` the eigenvalues — but
`eigvalsh` reports on both its scratch `a` and its `w`, because every
output reports; for a complex `T`, both components of both outputs. The
opt-in runtime flag `linalg_check_info` reads the `info` array back once
per output (two for `eigh`) and raises what the CPU raises.

The NaN fill is the policy, not a promise in every circumstance: a failed
`potrf` may leave its buffer unchanged (the exactly-singular case returns
a plausible factor), a stream whose poison slot could not be allocated
gets neither fill nor record, and the record is read once — a failure is
returned to the first query that observes it, whichever host thread
issues it. Calls without an `info` (`trsm`) stay fully asynchronous and
record nothing. The eigensolvers could afford a read-back — their
cuSOLVER calls block the host, so the information is there — and the
policy is still the uniform one: a free read-back is not a reason for a
second error contract in the tier.

The other recorded divergence is the driver-name set: the CPU's `eigh`
accepts `"ev"`/`"evd"` (standard) and `"gv"`/`"gvd"` (generalized), and its
`svd` accepts `"gesdd"`/`"gesvd"`; CUDA binds `syevd`/`sygvd`/`gesvd`
only, so the device refuses `"ev"` and `"gv"` with `InvalidValue` (a CPU
driver with no device binding) and `"gesdd"` with `UnImplemented` —
cuSOLVER has no divide-and-conquer SVD, so that refusal is a declared
absence, not a pending translation (skill `driver-translation-parity` §7
owns the class, and `tests/entry_develop/test_linalg_entries.rs` tests it).
`eig`/`eigvals` have no driver set on either side: they are absent from the
device. *Superseded 2026-12-17: standard `eig`/`eigvals` are now implemented
through the runtime-resolved generic `Xgeev` route; the historical sentence is
kept here and corrected by the 2026-12-17 amendment.*

### 5. Machine layer

Two modules wrap the libraries: `cublas_wrap` and `cusolver_wrap` — one
handle per stream, created lazily; status → `Error`, where `Err` means
nothing was enqueued; flag conversion as free functions; the math-mode
policy (matmul's classic driver and `?syrk` set a mode per call and
restore it; `trsm` and cuSOLVER set the controls their compute rule names
under the handle lock — ADR-0017; the earlier note that `?trsm` was
bit-identical under every mode held only of small shapes); the
workspace size queried on every call (a host call of 0.02–0.15 µs), the
buffer allocated from the stream-ordered pool. The cuBLAS handle carries
the lock — every call of the crate goes through `with_math_mode`; the
cuSOLVER handle is cudarc's `DnHandle` with a lock over its arithmetic
controls (ADR-0017). A run-time
route gate (`cusolver_wrap/route.rs`, `RSTSR_CUDA_GATE`) pins one arm for
diagnostics: a routine with both routes takes the legacy typed entry where
the gate says legacy or no generic entry is available (a `dynamic-linking`
build without the generic bindings), the generic `X` entry otherwise. The
generic 64-bit entries cudarc does not declare are resolved from the loaded
library by name (`cusolver_wrap/x_symbol.rs`): in the default
(non-`dynamic-linking`) mode the build's `cuda-XXXXX` feature only selects
which bindings cudarc compiles and availability is decided at run time by the
loaded library's symbols — neither a ceiling nor a floor; under
`dynamic-linking` the six generic symbols are direct-linked and the build
feature decides. Neither route is an `rstsr-ffi` dependency.

### 6. Scope

The tier is two waves under this decision. The first wave: the routines
`trsm` and `potrf`, the entries `solve_triangular`, `cholesky`,
`cho_factor` and `cho_solve`. The eigensolver wave (2026-12-07): the
routines `syevd` and `sygvd`, the entries `eigh` and `eigvalsh`, every CPU
overload (view input, explicit `uplo`, the generalized `(a, b)` pair with
`itype`, f32/f64/c32/c64, both storage orders); the five previously
unverified shared linalg bodies (`eigh`, `eigvalsh`, the c64
`generalized_eigh`) run on CUDA through symlinks, green at 47/47
`entry_linalg_cuda`; the OpenBLAS shared bodies are green too —
`tests_linalg_func` 405 and `tests_driver_impl` 132 (the CUDA
`entry_develop` body is 230 at rstsr `961dd914`). No batched library
entry in either wave (the per-slice loop, as on the CPU; the owner put
small-matrix stacks out of scope for now, 2026-12-07). `eig`, `eigvals`,
`schur`, the matrix functions and `lstsq` were declared absent on CUDA at
that point, with no hop to the host (later waves add `eig`/`eigvals`; the
2026-12-17 amendment adds `lstsq`; `schur` and the matrix functions other
than `matrix_power` remain declared absent).
The general-class wave (2026-12-09) adds the routines `getrf`, `getri`,
`gesv`, `sytrf`, `sysv`, `geqrf`, `orgqr` and `gesvd` and the entries
`lu`, `lu_factor`, `lu_solve`, `solve_general`, `solve_symmetric`, `ldl`,
`matrix_power`, `det`, `slogdet`, `inv`, `qr`, `svd`, `svdvals`, `pinv`,
`matrix_rank`, `vector_norm` and `matrix_norm`; that wave's shared linalg
body was 206 tests over the twenty-three entries, and the `entry_develop`
body carries the default failure policy, the pivot kit and the source
ratchets. Later waves add `eig`/`eigvals` and the 2026-12-17 amendment adds
`lstsq`: `entry_linalg_cuda` now lists 256 tests over the twenty-six entries
and `--lib` lists 381, while `entry_develop` lists 473 (483 with `alloc_trace`;
default features, measured 2026-12-17; includes the F17/F18 take/put additions;
the `--lib` helper suite adds the `rcond`/rank-boundary tests).

## Considered

- **Narrowing the CPU builders' bounds to share them with CUDA.** The first
  proposal. Rejected by the maintainer: CUDA does not implement the CPU
  driver traits and shares nothing below the `LinalgAPI` traits. (The
  `Raw = Vec<T>` pin *was* dropped from `overwritable_convert` and
  `solve_stack`, where it blocked CPU devices, and those helpers moved to
  core — a change that serves every device and narrows no driver trait.)
- **A separate argument-derivation tier** — a pure layout-to-argument table
  (`args.rs`), a pack module, and driver functions between the builders and
  the libraries. Rejected in review: it invents argument structs and enums
  the CPU code does not have, so the CUDA builder stops diffing against its
  source ("OpenBLAS do not have such struct"; translate the CPU builders
  mechanically).
- **A synchronous `info` read-back per call**, the CPU behaviour. Rejected
  as the default: one synchronization per slice forfeits the enqueue-ahead
  that makes a stack of small calls cheap to submit. Kept as the opt-in
  flag for callers who need the error.
- **Returning `Err` without reading `info`.** Not available: the library
  writes `info` to device memory, and the host cannot branch on it without
  a copy and a wait.
- **Moving the conjugate-transpose rewrite into the builder.** The entry
  path already avoids the copy: the reference impl behind `cho_solve` runs
  the conjugated step of an off-order factor as conj `b`, `Trans`, conj `b`
  (on the CPU devices and on CUDA alike). A *direct* `ConjTrans` call of the
  `trsm` builder still materializes `conj(Aᵀ)`. Deferred: the builder is a
  twin, and moving the rewrite into it would depart from the CPU builder for
  a call no entry makes.
- **A leaner CUDA-only entry loop** — the builder's per-call resources
  (workspace, info slots, the poison and zeroing launches) hoisted out of
  the per-slice loop. Measured: the host cost of a `potrf` entry falls from
  16.6 to 5.7 µs per 16 × 16 matrix and a stack call is 2.8–3.9× quicker.
  Rejected by the maintainer: the entries keep the CPU shape, the loop
  included; a faster stack is to come from a cheaper builder or from a new
  batched entry (the latter is out of scope for now, below).
- **Batched library entries** (`potrfBatched`, pointer arrays;
  `syevjBatched` for the eigensolvers). Rejected for now: the per-slice
  loop is the tier's shape — the same route as the CPU — and the owner put
  small-matrix stacks out of scope (2026-12-07); a batched entry, if ever
  added, is a new entry and only where it adds no memory (Hermitian and
  triangular presentations by pointer arrays; `potrfBatched` for
  `cholesky`).
- **An `rstsr-ffi` crate for cuBLAS / cuSOLVER.** Not needed: cudarc
  carries the bindings of both libraries.
- **A cache of cuSOLVER workspace sizes.** Tried first, dropped on review:
  the query is a host call of 0.02–0.15 µs; a cached key omitted the
  triangle and failed with `INTERNAL_ERROR`; and every routine to come
  would have had to remember what its key must contain.

## Consequences

- A CUDA builder, translation or entry is reviewed by a diff against its
  CPU file, and the path-parity test fails a CPU routine without a device
  twin or a declared entry; the values, the ownership of results, the
  layout handling and the defaults follow from the twin, and the shared
  conformance body of the CPU devices runs on CUDA unchanged wherever its
  idioms compile.
- The builders and translations exist twice (CPU and CUDA); a change to a
  twinned CPU body must be mirrored by hand, and the normalized diff is
  the tool that finds an unmirrored change (the path test finds a missing
  or orphan file, not a drifted body).
- A failed factorization is silent by default: callers who need the error
  query `poisoned()` or set `linalg_check_info`; a failed slice is NaN, so
  it is visible in any later result.
- The entry loop costs the host 16–22 µs per slice of a stack, so stacks of
  small matrices are host-bound (PyTorch's batched `cholesky` is 76–350×
  quicker there); for single large matrices `matmul` and the triangular
  solves sit within ±10 % of PyTorch and CuPy, and `cholesky` is 1.3–1.7×
  behind PyTorch (the triangle cuSOLVER factors, not the entry). This is
  the accepted price of the CPU shape.
- The eigensolver wave measured the same shape (2026-12-07, RTX 5070
  Laptop): the single-matrix entries are at parity with PyTorch/CuPy (the
  same `syevd` kernels, 0.96–1.01×) and 1.4–5.8× ahead of the 16-thread
  CPU OpenBLAS device from n = 1024 (behind at 256, where the blocking
  call dominates); the generalized form is 2.0–4.5× ahead at 1024 and
  `eigvalsh` is 1.3–2× cheaper than `eigh`. On stacks the per-slice loop
  pays the library's own blocking eigensolver call per matrix — the
  entry's overhead is invisible — so the CPU is 2.6–19× faster and the
  batched references 60–1800×; the owner put the batched small-matrix
  entry out of scope for now (2026-12-07), so the bench records the price
  rather than a promise.
- `rstsr-cuda` gains a dependency on `rstsr-linalg-traits`, which is pure
  (its `rstsr-blas-traits` edge pulls no BLAS library).
- The recipe for extending the tier is the skill `cuda-linalg-translation`
  (`skills/` of this repository); the mechanical rule its twins are held to
  is skill `driver-translation-parity` (mechanical in text, point-to-point
  in functionality, declared exceptions).

## Prior state

Before the first wave, `rstsr-cuda/src/linalg.rs` held the device-generic
expression impls (`outer`, `cross`) only; `DeviceCuda` had no `rt::linalg`
entry, and `tril`/`triu` were not implemented for it. The eigensolver wave
started from the first wave's tier (the two builders, the four entries)
with `syevd`/`sygvd` and the `eigh`/`eigvalsh` entries absent.

## References

- Fact base and measurements: `rstsr-improve-trajectory/2026-12-03-cuda-linalg/`
  (first wave; `DECISIONS.md`, `PROBES.md`, `PLAN.md`, `bench/results/`) and
  `rstsr-improve-trajectory/2026-12-06-cuda-eigh/` (eigensolver wave;
  `DECISIONS.md`, `PROBES.md`, `PLAN.md`, `bench/results/`).
- ADR-0009 (LAPACKE translation layer), ADR-0010 (LAPACK interface layer):
  the CPU tiers this one twins.
- ADR-0012 (entry-binary test matrix): how the shared linalg body reaches
  the CUDA crate.

## Amendment - 2026-12-16

On the tested CUDA 13.4 route, `Xsytrs`/`Xhetrs` use a synchronous
`cudaMemcpy` to copy device `i64` pivots to host through the legacy default
stream on entry. A `sysv`/`hesv` call with `nrhs > 0` therefore drains its
non-blocking execution stream immediately before the solve, ordering the pivot
producer. It also drains the legacy stream on success and error as an explicit
compute-sanitizer ordering barrier. That post-solve drain is not evidence of a
post-return pivot-lifetime requirement; neither drain reads `info`.

Factor-only calls do not pay these barriers. The legacy drain applies to the
calling thread's current device context and may wait for unrelated work on
that context's legacy stream; it is not a cross-context ordering guarantee.
Other cuSOLVER routines do not inherit the barriers without evidence:
`Xgetrs` consumes pivots in device-side kernels rather than this host copy.

## Amendment - 2026-12-17

`lstsq` lands on CUDA (and on HIP through the shared `src/linalg` symlink)
as a **composite entry**, not a `gelsd` translation. There is no
`src/lapack_lstsq/gelsd.rs` builder, no `driver_impl/lapack/lstsq/gelsd.rs`
driver, and no GELSD-specific argument or `info` mapping; LAPACK's GELSD
sizing/query and its `info` conventions are not translated. The CPU entry
`rstsr-linalg-traits/src/blas_impl/lstsq.rs` still owns the stack loop, the
argument overloads and the broadcast plan (`lstsq_plan`), and the device entry
`src/linalg/func_impl/lstsq.rs` is its line-for-line twin with five declared
statement-parity exceptions: the rank stack slice vs the CPU's host offset
iterator, the residual stack slice vs the CPU's offset iterator, the shared
`GELSD_` argument container passed directly instead of `GELSD::default()...build()`,
the scalar rank write through its stack slice, and the vector-residual write
through a stack slice. `ref_impl_lstsq_f` (the single-slice reference impl in
`ref_impl_blas.rs`) composes the existing thin `GESVD` builder with the device
matmul; it is added to the statement-parity name-only ratchet. The path-parity
`UNIMPLEMENTED` rows for the two `gelsd` files remain and now record the
composite exception as their reason, while the old "no SVD-based least-squares
driver" entry row is removed, so `lstsq` is a regular entry in
`ENTRY_UNIMPLEMENTED`'s complement. This amendment also records the stale-§4
correction: the historical sentence stating that `eig`/`eigvals` are absent is
superseded by the runtime-resolved generic `Xgeev` route and is annotated in
place above rather than silently rewritten. The `GESVD` builder/driver and the
CPU `blas_impl/lstsq.rs` logic are unchanged by this amendment.

**Contract of the composite.** The route is for finite inputs in the normal
floating-point range: the tolerances were measured on `8x4` and `4x8` cells at
scale `1`, `1e±15` (f32/c32) and `1e±150` (f64/c64), independent `A`/`B`
scales (`1e-5`/`1e5` and `1e-50`/`1e50` pairs), and `A = B = MAX·I` (rank 2).
No vendor scaling or equilibration is applied (`A` and `b` are unscaled); a
nonfinite `b` propagates without an error, and overflow/underflow rescaling,
severe ill-conditioning, and residual or solution vectors outside the working
or representable range are outside the contract. Near-consistent residuals
are cancellation-limited: the projection uses the unscaled `z` and the
residual bound is
`|res_got - res_true| <= 8·eps·sqrt(m)·||b_j||·sqrt(res_true) + 64·m·eps²·||b_j||²`
(f32 weights `m` and `eps` with f64 test arithmetic). In the tested cells the
solution relative error is within `2e-4` (f32/c32) or `2e-11` (f64/c64), and
`s` relative to `s_0` within `2e-6`/`2e-12`. A row-major operand above the
existing `relayout2d` bridge limit (`65535 · 32 = 2_097_120` rows) is refused
by the SVD bridge with `InvalidLayout`; the large-`m` default-cutoff clamp cell
runs on a column-major device.

**Cutoff, rank and guards.** The default tolerance `eps · max(M, N)` is
clamped to `eps` when it reaches `1` (the f32 `M = 2²³ + 1` cell observes the
clamped cutoff, not `1.0`); explicit `rcond <= 0` or `rcond >= 1` is clamped
to `eps`, and `rcond = NaN` is rejected before conversions, GESVD or
allocation. The rank is the strict descending prefix of `s` with
`s_i > effective_rcond · s_0`. A returned `S` that is nonfinite, negative or
not non-increasing is treated as a GESVD guard failure: default policy fills
safe `NaN` outputs with `rank = 0` and no poison record; `linalg_check_info`
raises `InvalidValue` naming `Lapack GESVD`, the stack slice index and
`info = 0`. Other nonfinite-`A` inputs reach the library `info > 0` path
(measured `info = 4` at `8x4`/`4x8`; the 2x2 guard cell measured `info = 0` on
CUDA 13.4), which records the normal `Lapack GESVD` poison entry and raises by
slice under the check flag. Across the measured CUDA toolkits the shared
nonfinite-`A` cell reports `guard=8`/`info=12` (the eight 2x2 matrix and vector
cases use the guard); other toolkit versions may differ. On the tested HIP
configuration (gfx1201, HIP 7.17.26434), all 20 nonfinite-`A` cases take the
GESVD `info > 0` path (`guard=0`/`info=20`), including the 2x2 matrix and
vector cases: default calls record `Lapack GESVD` poison and
`linalg_check_info` raises the info-style error for every case. Exact per-case
HIP `info` values are toolkit-dependent and not pinned; the shared test pins
this measured device-label split while keeping the per-case output, poison and
error assertions. The CUDA 13.4 measurements are not a HIP claim.

**Ordering, ownership and failures.** Each non-zero slice runs GESVD and then
the matmul; zero-size slices and empty batches perform no GESVD, matmul or
host copy, while a non-zero `M, N` slice with `K = 0` still runs GESVD. Each
non-zero slice copies `S` to the host once (one read per slice; four reads per
slice under `linalg_check_info` including the three GESVD `info` read-backs).
A tall matching-order mutable `a` is consumed in place by the SVD pack/write-back
including a padded operand's logical cells (padding untouched); a wide or
mismatched-order `a`, an immutable `a`, and `b` are copied/read and left
untouched. There is no rollback: when GESVD succeeds on a tall mutable `a` and
the subsequent matmul fails (e.g. `Emulated` + `WorkspacePolicy::None` +
`MatMulDrivers::CUBLAS` resolved per driver call), the error is returned with
`a` already destroyed and no poison recorded, and an `Effective` compute-policy
rescue succeeds. `WorkspacePolicy` applies only to the matmul; GESVD's
workspace is cuSOLVER-owned. A normal call witnesses the four result buffers
and releases scratch/input copies. A refused or failed slice returns with no
live result or scratch buffers (net live delta 0): the four result buffers, the
GESVD factor buffers, and any input or wide-path copy may be allocated
transiently before the policy gate; no output slice is written for the failing
slice, and the allocated outputs and GESVD factors are dropped. Only a NaN
`rcond` is rejected before any allocation.

**Validation boundary.** The composite was measured on the tested CUDA 13.4
route, and the shared nonfinite-`A` cell additionally on HIP 7.17.26434 /
gfx1201 (see the guard paragraph above): 12 shared `lstsq` conformance tests
(f64/c64) from `entry_linalg_cuda`, the CUDA `f32`/`c32` shared contract in
`entry_develop/test_linalg_entries.rs`, the normal-range/nonfinite/ownership/
slice-attribution cells, the discriminating default-`rcond`/truncated-`x`
fixture and the zero-size/k=0/nonfinite-`B` cells in
`entry_develop/test_linalg_lstsq.rs` (shared by the CUDA and HIP entries, 12
default cells plus the `alloc_trace` witness), and the policy/no-rollback/
allocation cells in `entry_develop/test_linalg_policy.rs` (CUDA-only f64
`Emulated` trigger). The CUDA-only large-`m` default-clamp cell is in
`entry_develop/test_linalg_lstsq_cuda.rs`. The HIP entry compiles the shared
`test_linalg_lstsq` cells and the shared conformance modules, and owns
`rstsr-hip/tests/entry_develop/test_linalg_lstsq_policy.rs` for default
f32/f64, GESVD rule-gate refusals (`Reduced`, `Emulated`, `Performant`,
`Pedantic`), `Effective` rescue, f32 `Emulated` and `verify_compute`
first-family behavior; its `entry_develop` list is 385 (395 with
`alloc_trace`). The deterministic no-rollback partial-failure and policy
allocation-witness cells remain CUDA-only because hipSOLVER is `Effective`-only
and has no f64 `Emulated` trigger; no HIP no-rollback claim is made. Together
with the parity ratchets, the remaining CUDA 13.4 measurements above are not a
HIP accuracy or performance claim; the measured HIP nonfinite-`A` path is
recorded above.

## Amendment - 2026-12-31

**Stack inputs are sliced and converted per slice where the entry's
ownership policy permits, instead of materializing the whole stack in the
device order.** Converting an off-order stack whole and then running a
per-matrix driver on it allocated a second full copy of the stack even when
the driver never returned that buffer and only ever overwrote one slice at
a time. The shared `stack.rs` walker and the CUDA/HIP `func_impl` twins keep
their per-slice loops; only the input scratch placement changes.

Three input policies now apply on CPU BLAS and (where implemented) CUDA/HIP:

1. **In-place-result mutable entries** (`solve_triangular`, `solve_general`,
   `solve_symmetric`, `cho_solve`, `lu_solve`, and mutable `inv`,
   `cholesky`, `cho_factor`, `lu_factor`, `eigh`): `b` (or `a`) is sliced
   directly in its own layout and converted per slice with preference-aware
   `overwritable_convert`, then written back per slice (`clone_to_mut`).
   Off-order `c_prefer` slices on a column-major device (and vice versa) run
   in place with no per-slice or whole-stack copy. Immutable inputs on these
   entries, and `matrix_power` (which returns its `TensorMutable` in the
   input's storage), still materialize once in the device order.
2. **Scratch-only entries whose mutable input may be consumed** (`det`,
   `eigvalsh`, `lu`, `ldl`, `qr`, and `lstsq` for `a` when its batch needs no
   broadcast, plus CPU-only `schur`): each slice is taken with its original
   mutable-or-immutable reference kind (`stack_for_each_ref`) and converted
   with `overwritable_convert_with_order(slice, order)` without calling
   `clone_to_mut` on the entry's handle. An in-order mutable slice yields
   `Mut` and is factored in place (destroyed, as documented); an off-order
   mutable slice, a broadcast `a`, and an immutable `a` yield one-slice work
   buffers that are discarded, leaving the caller's tensor untouched.
   Peak entry input scratch is at most one slice rather than the whole
   stack.
3. **Entries that never write `a`** (`svd`, `svdvals`, `pinv`, and
   `matrix_rank` through `svdvals`) pass read-only slices of `a` to the
   per-slice reference impl, whose per-matrix builder already allocates its
   own one-slice copy. The entry allocates no input buffer at all.

Also on CPU BLAS, `ref_impl` team sizing derives the BLAS width from an
explicit `with_blas_num_threads` pin active on the calling thread when one
is set, and otherwise from pool width outside rayon workers and `1` inside
rayon workers. High-level matmul is unchanged: it sizes its BLAS teams from
the pool width. Inside rayon tasks, an explicit pin larger than `1` can
oversubscribe concurrent workers and is not recommended; `1` per task (or
no pin) keeps one BLAS thread per worker.

`VmHWM` threshold assertions are manual probes (`#[ignore]`), not CI gates,
per `rules/testing.md` process rule 8.

**Measured verification.** On f64 OpenBLAS `solve_triangular` with a
0.78 GiB f-layout `b` on a column-major device, `origin/main` took 0.380 s
wall and grew `VmHWM` by 1081.8 MiB; the per-slice branch takes 0.112 s and
grows `VmHWM` by 63.4 MiB (driver workspace only). A 256 MiB off-order
stack of 512×512 slices under `det` grew `VmHWM` by 269.7 MiB on
`origin/main` versus 13.2 MiB after amendment, with matching determinant
values. OpenBLAS's full test suite passes; on HIP (`gfx1201`),
`entry_linalg_hip` passes 243/243 and `entry_develop` under `alloc_trace`
passes 447/447 with `--test-threads=1`.
