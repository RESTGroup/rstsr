# linalg

The linalg drivers, laid out like `rstsr-blas-traits`:

| path | content |
|---|---|
| [`blas3::trsm`](blas3::trsm) | the `trsm` builder (cuBLAS) and its seam trait |
| [`lapack_solve::potrf`](lapack_solve::potrf) | the `potrf` builder (cuSOLVER) and its seam trait |
| [`lapack_solve::sytrf`](lapack_solve::sytrf), [`lapack_solve::sysv`](lapack_solve::sysv) | the Bunch–Kaufman factorization and the symmetric solve builders (cuSOLVER) and their seam traits, with the device's pivot kit (`pivots`) |
| [`lapack_solve::getrf`](lapack_solve::getrf), [`lapack_solve::gesv`](lapack_solve::gesv), [`lapack_solve::getri`](lapack_solve::getri) | the general LU factorization, the general solve and the inversion builders (cuSOLVER) and their seam traits |
| [`lapack_eigh::syevd`](lapack_eigh::syevd), [`lapack_eigh::sygvd`](lapack_eigh::sygvd) | the standard and the generalized symmetric eigensolver builders (cuSOLVER) and their seam traits |
| [`lapack_eig::geev`](lapack_eig::geev) | the standard nonsymmetric eigensolver builder and its seam trait (generic `Xgeev`, CUDA 12.6 Update 2 / cuSOLVER 11.7 or newer) |
| [`crate::driver_impl`] | the translations at the CPU `driver_impl/{cblas,lapack}/` paths: the typed FFI entry, the `_work` tier with the layout branch, the driver tier, the seam impl |
| `layout` | the row-major bridge of the `_work` tiers: the pack and the write-back (the `lapack/` `RowMajor` arm of the BLAS devices) |
| `kernels/transpose.rs` | the relayout kernel behind `layout`: one 2-D tile copied between two storages of the same matrix, each side through its own strides |
| [`ref_impl_blas`] | the per-matrix reference impls the entries loop over (`rstsr_linalg_traits::ref_impl_blas` minus its LAPACK half) |
| [`func_impl`] | the `rt::linalg` entries: the `LinalgAPI` impls for `DeviceCuda`, one file per function |
| [`info`], [`poison`], `kernels/poison.rs` | the info contract |
| [`util`] | shared helpers: the NaN fill pattern |
| [`outer`], [`cross`] | the device-generic expression impls |

A routine is two files at the CPU tree's paths (ADR-0013, skill
`driver-translation-parity`): the builder at `linalg/<family>/<routine>.rs`,
a line-for-line twin of the CPU builder (same fields, same `run()` /
`internal_run()` body, the same flag types and the same device-generic
helpers: `get_output_order`, `overwritable_convert`, `flip_trans`, all three
in `rstsr-core`), and the translation at
`driver_impl/{cublas,cusolver}/<family>/<routine>.rs`, the twin of the CPU's
vendor file (the typed FFI entry, the `_work` tier, the driver tier). The
seam between them is the CPU's `<ROUTINE>DriverAPI`, redeclared beside the
builder and implemented for `DeviceCuda` in the translation. Only the driver
line and what it needs differ.

## The route

An X entry is preferred where it is ungated on every supported toolkit: it
covers the four dtypes in one call, so the routine needs no per-routine scalar
trait. Where the X entry needs a newer toolkit than the legacy typed entry
does, the routine asks the loaded library at run time
(`cusolver_wrap::x_symbol`): the generic entry where the library exports its
symbol, the legacy typed one otherwise, and the reason is in the routine's
translation doc. `syevd` and `potrf` have
only the generic form and call it outright; `sygvd` has both (the generic
`Xsygvd` from CUDA 13.2 on, the legacy typed call below it) and routes by
the same gate as `sytrf`.

`geev` has only the generic `Xgeev` route (CUDA 12.6 Update 2, cuSOLVER 11.7,
or newer; 12.6 GA predates it). It resolves both library symbols at run time;
a toolkit without them declines the entry by name. The default build probes
the loaded library, so any runtime exporting the symbols is accepted; a
`dynamic-linking` build links them only under a CUDA 12.8+ cudarc pin (the
first pin that guarantees them). The real-A/complex-W/real-paired-VR
representation is a declared device-specific exception, not a generic
fallback route.

`sytrf` and `sysv` carry both: the generic `Xsytrf` (CUDA 13.4) and the
legacy typed `?sytrf` as its fallback, with the solve `Xsytrs`, whose pivots
are the generic API's `i64` (the legacy arm widens them with `astype`). The
Hermitian complex form is `Xhetrf` + `Xhetrs` or a refusal: no legacy
`?hetrf` exists, and the legacy complex `?sytrf` factors the *symmetric*
matrix. `RSTSR_CUDA_GATE=x` or `legacy` pins one arm for a test or a caller
who wants the conservative route.

`getrf` is the generic `Xgetrf` too, ungated on every supported toolkit and
one `dataTypeA` call for the four dtypes (no per-routine scalar trait). Its
pivots are the generic API's `i64` and the builder's public tensor keeps the
CPU's `i32`, so the driver tier narrows them with `astype`. cuSOLVER has
neither `?gesv` nor `?getri`: both are compositions in the CPU routine's
file, the factorization plus the generic `Xgetrs`. That solve's `info` is
argument-only, so `gesv` keeps it in a slot of its own (a singular `U` is the
factorization's `info`, which fails both outputs as `?gesv` does), and
`getri` inverts by solving `A X = I` against an identity built on the device
(`eye_f`), relaying the solution into the caller's buffer (the CPU inverts in
place).

The eigensolvers are translated in the CPU's three tiers (ADR-0009, the
`lapacke-translation` recipe), in the routine's translation file: the typed
FFI entry (`CusolverXxxScalar`, the `lapack_ffi::lapack::func_` of a CPU
vendor file), the `_work` tier (`syevd_work`, `sygvd_work`) carrying the
layout branch — a row-major operand relaid out into a tight column-major
scratch through `layout`, the call with the flags as given, the write-back
on `info == 0` only — and the driver tier (`driver_syevd`, `driver_sygvd`)
doing the workspace query, the workspace and the compute call as two
statements. `potrf` carries its `_work` tier too (the CPU thunk's
`ColMajor` arm and the `-4` check of its `RowMajor` arm); its builder still
takes the flip route, so only a direct call reaches the row-major arm.
`syevd` and `potrf` call the 64-bit generic entry (`cusolverDnX<routine>`),
so they have no per-routine scalar trait: one call covers the four dtypes.
`sytrf` and `sysv` route by the gate (see above): the file named after the
CPU routine holds the dispatch, and the `x`-prefixed neighbours hold the
generic routes. The legacy typed `?sytrf` keeps the CPU vendor file's shape
(one `CusolverSytrfScalar` body per dtype, with the host `lwork` query); the
generic factorizations are one `dataTypeA` call for the four dtypes, and the
solve's `i64` pivots are the generic API's own (the legacy arm widens them
with `astype`, and the seam narrows them back to the CPU's `i32`).
`trsm` has no `_work` tier, as its CPU vendor file has none (cblas takes
row-major natively).

## Compute policy

Every driver call — the `trsm` entry and each cuSOLVER routine a builder or a
composite entry reaches — resolves the arithmetic the same way a matmul does:
from the device's `compute_fallback` rules, keyed by the **output storage
type**, in order, and never by a silent downgrade. The one exception is
`geev`: its rules key on the **input scalar type**, because the vendor writes
complex `W` and pair-packed real `VR` for a real `A`, so the output storage
type would name a dtype the driver never sees — a `c32`-keyed rule never
reaches the `f32` driver, which falls back to `Effective` and still solves.
The vocabulary
([`OutputType`], [`ComputePolicy`], [`ComputeMode`], [`ComputeRule`]) and the
resolution rule are the matmul's (see
[the matmul configuration](crate::matmul#configuration)); this section is
about what the two families here do with it. A composite entry (`qr`,
`cho_solve`, `pinv`, `matrix_power`, `inv`, `solve_general`, ...) resolves the
rules **per driver call**: a `qr` is a `geqrf` followed by an `orgqr`, and
each asks the list afresh, so a rule that fits one routine and not the next
runs the first and fails the second rather than serving both at the lower
arithmetic.

### The two families

| family | routines | control surface | what proves engagement |
|---|---|---|---|
| `Blas3` | `trsm` | the cuBLAS handle math mode, plus the emulation controls and a call-scoped workspace for `Emulated` | the fixed-point mantissa readback (`f64`/`c64`); none on `f32`/`c32` |
| `Cusolver` | `potrf`, `getrf`, `getrs`, `sytrf`, `hetrf`, `sytrs`, `hetrs`, `geqrf`, `orgqr`, `syevd`, `sygvd`, `geev`, `gesvd` | cuSOLVER's own handle math mode (`cusolverDnSetMathMode`) and emulation strategy | nothing: cuSOLVER exposes no readback |

Neither family has a per-call compute descriptor, so the arithmetic is a
**handle** setting the vendor engages per routine and per toolkit. That is
why the policy split of the matmul matters here: `Effective` and
`Performant` are *procedure* policies — they commit to a setting, not to an
outcome — while `Pedantic`, `Reduced` and `Emulated` are *arithmetic*
policies, which the gate admits only on positive vendor proof. A routine that
accepts the handle mode and then runs native arithmetic is **not** a fit for
an arithmetic policy unless the vendor documents the engagement.

### What each policy does here

| policy | `Blas3` (`trsm`) | `Cusolver` |
|---|---|---|
| `Effective` | no control touched: the library's defaults and the process environment | the same |
| `Pedantic` | `CUBLAS_PEDANTIC_MATH` on the handle (the pedantic compute type of a typed call); declines without `cublasSetMathMode` | cuSOLVER names no pedantic math mode: the rule pins `CUSOLVER_DEFAULT_MATH` and declines without `cusolverDnSetMathMode` |
| `Performant` | the emulated math mode with the `PERFORMANT` strategy and a call-scoped workspace; needs the emulation capability, and a native result is acceptable once it fits | the emulated math mode (BF16x9 / fixed-point) with the `PERFORMANT` strategy; needs the emulation capability; never proof-checked, never refused by `verify_compute` or `WorkspacePolicy::None` |
| `Reduced(Tf32)` | `CUBLAS_TF32_TENSOR_OP_MATH` on `f32` and `c32` only | refused: cuSOLVER has no reduced-precision math mode |
| `Reduced(Fp16)`, `Reduced(Bf16)`, `Reduced(Acc16F)` | refused (no such BLAS-3 math mode; complex outputs have no 16-bit row) | refused |
| `Emulated` on `f32` | BF16x9 (compute capability 10.0 or 10.3, cuBLAS 12.9+); refused elsewhere | BF16x9 (compute capability 10.0 or 10.3, cuSOLVER 12.0.7+ / CUDA 13.1+) |
| `Emulated` on `f64`/`c64` | fixed-point (compute capability 8.0+, cuBLAS 13.0+) with a call-scoped workspace; `verify_compute` reads the retained bits back | fixed-point (compute capability 8.0+, cuSOLVER 12.2+ / CUDA 13.2+) |
| `Emulated` + `FixedMantissaBits(n)` | the same, at `n` bits | the same, at `n` bits |

`Pedantic` asks for the strictest mode each family names and declines where it
cannot be set: BLAS-3 takes `CUBLAS_PEDANTIC_MATH`, cuSOLVER has no pedantic
mode and pins its default. The promise stays "no looser than the default", not
bitwise identity — the vendor engages a handle mode per routine and per toolkit
(measured on one Blackwell card and CUDA 13.4: inert for `Strsm`/`Dtrsm`, slower
for `Ctrsm`).

### `verify_compute`, workspace and the two families differ

`Emulated` is the one policy the two families treat differently, and the
difference is the control surface:

- **`trsm`** has the fixed-point mantissa readback. Under
  `verify_compute == true` an emulated `f64`/`c64` solve wires a sentinel slot
  into the control, synchronizes once after the call, and fails if emulation
  did not run or the fixed count was not honoured (the trace prints
  `verified=<bits>`). `Emulated` also needs a workspace, so
  `WorkspacePolicy::None` refuses it before the call.
- **cuSOLVER** has no readback at all. Under `verify_compute == true` the gate
  **declines** `Emulated` rather than running an emulation it cannot check,
  and the message says so. Its LAPACK work buffer is the routine's own
  (queried per call, [Memory contract](#memory-contract)), independent of
  `workspace_policy`: `WorkspacePolicy::None` does not refuse an emulated
  cuSOLVER call.

### Engagement is the vendor's, per routine

A fitted arithmetic policy promises the control was set and the call was
correct within the policy's tolerance — not that every routine of the family
computed with that arithmetic. The vendor engages the handle mode per routine:
on one Blackwell card and CUDA 13.4, `Dtrsm`/`Ztrsm` under the fixed-point
mode return the emulated result while `Strsm`/`Ctrsm` honour TF32 only from
`N = 1024` on; cuSOLVER's engagement varies by routine in the same way. No
per-card or per-routine table is kept: a routine the vendor leaves native
under a mode is the vendor's classification, and it changes with a toolkit
upgrade. [`DeviceCuda::compute_capabilities`] reports what the gate *admits*
per `(family, output, policy)` on this device and these libraries, before
anything runs:

```rust
# use rstsr::prelude::*;
# use rstsr_cuda::prelude_dev::*;
# if !rstsr_cuda::registry::is_available() { return; }
let caps = DeviceCuda::new(0).compute_capabilities();
// admitted on this device and these libraries; not a promise of engagement
let ok = caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated);
println!("{caps}");
# let _ = ok;
```

### Exhaustion, and the trace

The rule list is a fallback chain. A rule that does not fit (the gate refuses
it, a symbol the loaded library lacks, a `CUBLAS_STATUS_NOT_SUPPORTED` or
`ARCH_MISMATCH` from the call) advances silently; a list exhausted without a
serving rule is an `UnImplemented` error naming the routine, the output type,
every rule with its reason, and the fix — append `ComputePolicy::Effective`:

```text
cuda trsm: no compute rule serves the output type f64 (workspace_policy Auto { cap: 536870912 }); attempted:
  rule#0 Reduced(Tf32): TF32 reduced precision applies to f32 and c32 outputs only;
  append ComputePolicy::Effective to the compute_fallback rules to run with library-default arithmetic
```

`Effective` is never appended to a non-empty list: a device configured with
`[Emulated]` for `f64` fails its `potrf` on a pre-Ampere card rather than
silently factoring at native precision. An output type with no matching rule
takes the built-in `[Effective]`.

`trace_linalg` (default `false`) prints one stderr line per driver attempt,
in the shape of `trace_matmul`:

```text
[rstsr-cuda linalg] op=potrf family=cusolver output=f64 rule=built-in policy=Effective verdict=ran
[rstsr-cuda linalg] op=trsm family=blas3 output=f64 rule=rule#0 policy=Emulated verdict=ran verified=52
[rstsr-cuda linalg] op=syevd family=cusolver output=f64 rule=rule#0 policy=Emulated verdict=declined (cuSOLVER provides no readback; ...)
```

### The rule vector names the fallback

`compute_fallback` is an ordered list per output type and nothing is appended to
a non-empty one: a rule that does not fit advances to the next rule the caller
wrote, and an exhausted list raises. A policy one family serves and another does
not is therefore the caller's to spell out — the same shape cuTENSOR already
needs, where `Performant` never fits and `[Performant, Effective]` is the
rescued spelling:

```rust
# use rstsr::prelude::*;
# use rstsr_cuda::prelude_dev::*;
# if !rstsr_cuda::registry::is_available() { return; }
let mut f = CudaRuntimeFlags::default();
// the fastest policy that fits, then the library default
f.compute_fallback = [ComputePolicy::Performant, ComputePolicy::Effective]
    .into_iter()
    .flat_map(|policy| ComputeRule::for_types([OutputType::F32], policy))
    .collect();
let d = DeviceCuda::new(0).with_flags(f);
# let _ = d;
```

`[Performant, Pedantic]` is the same shape with the strictest mode the family
names after the fast one; `Pedantic` needs `cusolverDnSetMathMode` on cuSOLVER
and `cublasSetMathMode` on BLAS-3, and declines without it. The list is resolved
per driver call, so an entry that
mixes families takes the first fitting rule at each call and fails at the one
that cannot serve it. [`DeviceCuda::compute_capabilities`] answers which
`(family, output, policy)` triples fit before anything runs.

### Common issues

**"`[Performant]` runs my matmul but `cholesky` raises `UnImplemented`."**
Expected, and the error says why: it names the routine, the output type and
every rule with its reason — for an `f32` `potrf` on a compute-capability 12.0
card, `rule#0: BF16x9 emulation requires compute capability 10.0 or 10.3`. The
policy is one value on every family; what differs is what the vendor can do
with it on this device. On the GEMM routes `Performant` asks the vendor's
`PERFORMANT` strategy and accepts a native answer, so it always fits; on BLAS-3
and cuSOLVER it sets an emulated math mode with that strategy, so it fits only
where that emulation does (BF16x9: compute capability 10.0 or 10.3;
fixed-point: 8.0 or newer with cuSOLVER 12.2+ — on the 12.0 card above an `f64`
factorization fits and an `f32` one does not). Append the fallback you accept —
`Effective`, or `Pedantic` for the strictest mode the family names — to the rule
vector;
nothing is appended for you, by decision.

**"Should `Performant` then mean the same thing on every family?"** Fitting it
on the handle-mode families too, answering with native arithmetic where the
emulation is incapable, was considered and rejected: the caller names the
arithmetic it accepts, and a policy that answers native on its own is the silent
downgrade the vocabulary exists to prevent (ADR-0017, "Considered"). The two
strengths are documented here rather than unified.

### Two facts of the `trsm` entry

- `cublasZtrsm_v2` dispatches into cuBLASLt, which loads the `Complex<f64>`
  scale with an aligned SIMD load while Rust aligns `Complex<f64>` to 8
  bytes: the entry passes `alpha` from 16-byte-aligned storage.
- `cublasSetWorkspace` is persistent on the handle, so the call-scoped
  workspace of an emulation policy is followed by a stream reset (the
  [`cublas_wrap`](crate::cublas_wrap) contract); the other policies leave the
  library's default pool alone.

## Why twins

`BlasDriverBaseAPI<T>` pins `Raw = Vec<T>` for every dtype, so
`DeviceCuda` cannot implement the CPU driver traits. A twin duplicates the
builder body only; nothing is shared below the `LinalgAPI` traits and no
bound is narrowed.

## The substitutions

| CPU | CUDA |
|---|---|
| `B::driver_trsm(ColMajor, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)` | `DeviceCuda::driver_trsm(&device, ColMajor, side, uplo, transa, diag, m, n, alpha, &a, &mut b)?` (the seam) → `T::trsm(&blas, side, uplo, transa, diag, m, n, alpha, ptr_a, lda, ptr_b, ldb)?` in the translation: enqueued on the handle's stream under the handle lock, at the handle's own math mode, the leading dimensions derived from the operands |
| `B::driver_potrf(ColMajor, uplo_call, n, a, lda) -> info` | `DeviceCuda::driver_potrf(&device, ColMajor, uplo_call, n, &mut a, lda, &info)?` (the seam) → in the translation the workspace-size query (a host call, made on every call), the (device, host) byte workspace pair (the host side pinned and word-aligned), then `cusolverDnXpotrf(handle, params, uplo, n, dataTypeA, ptr_a, lda, computeType, ..)` through `potrf_work_on_handle` in the compute-rule walk: enqueued, `info` written to device memory. The route is the generic entry, ungated on every supported toolkit |
| `B::driver_syevd(order, jobz, uplo, n, a, lda, w) -> info` | `DeviceCuda::driver_syevd(&device, order, jobz, uplo, n, &mut a, w, &info)?` (the seam; `driver_sygvd(.., &mut a, &mut b, ..)`): `lda` derived from the operand in the translation, the two tiers of the CPU vendor file, `info` the builder's slot |
| the `RowMajor` arm of `driver_impl/lapack/<family>/<routine>.rs`: `a_t` from `uninitialized_vec`, `orderchange_out_r2c/c2r_ix2_cpu_serial` | `layout`: `pack_r2c` (a `CudaBuffer` scratch, the `relayout2d` kernel) and `unpack_c2r` (the same kernel, the write-back) — the CPU bridge packs a full-matrix output, so this one packs; the flag-flip route of the one-triangle builders does not serve one |
| `if *info != 0 { return *info; }` before the back-transpose | the write-back kernel reads the slot on the device and returns early on a nonzero `info`: the rule without a host wait |
| `lwork_from_query` / `MAX(1, ·)` clamps | `usize` from the query (i32 at the FFI boundary, checked), `.max(1)` |
| `map_lapack_info(info, "Lapack POTRF")` | the info contract below |
| `T: BlasFloat`, `B: XDriverAPI<T>` | `T: CudaBlasFloat`, `T: XScalar` (the capability: the routine's scalar trait, or `CusolverScalar` where one generic call serves every dtype) and `DeviceCuda: XDriverAPI<T>` (the device seam). The dtype selects the routine; the FFI atom (cudarc's complex pair) is a fact of the library's scalar trait, `CublasScalar::Atom` resp. `CusolverScalar::Atom`, not of the routine |
| `blas_int` | `usize` in the builder, `i32::try_from(..)?` at the FFI boundary |
| reference impls: `device.with_blas_num_threads(nthreads, task)` (the CPU thread-pool pin) | `task()` directly — no host thread pool on the device path |
| reference impls: `conj_elem`, a host loop over the raw buffer (`trsm_in_place`) | `conj_in_place`: the device's `OpConjAPI::op_muta` kernel, one launch |

The capability is bound on the scalar (`CusolverXxxScalar`, or the
machine-layer `CusolverScalar` where the generic entry serves every dtype
from one call): one vendor library behind one device type, and the dtype is
what varies. The builder
adds the device seam (`DeviceCuda: CusolverXxxDriverAPI<T>`); it has one
implementor by construction and exists so the builder names no library atom
(no `cudarc`, no handle, no `CusolverScalar`), not as a device abstraction.
The CPU's `LapackDriverAPI`/`BlasDriverAPI` lists have no device twin. The
flag → enum conversions live with the machine layer (`cublas_wrap::flags`,
`cusolver_wrap::flags`), the twin of `cblas_flags.rs`.

## Layout

The CPU builders' own logic, unchanged: a row-major slice is the
column-major reading of the same bytes (`Aᵀ`). `potrf` and `trsm` serve it
by views and flag flips, never by a copy; the eigensolvers pack it, as the
CPU's `lapack/` arm does. The library is always called column-major; the
default `uplo` follows the device order (`Lower` under row-major, `Upper`
under column-major).

- `potrf`: `uplo.flip()` for a row-major `a`, and `lda` derived from the
  layout order, as the CPU builder derives it.
- `trsm`: `get_output_order` follows `b`. The column-major branch applies
  `flip_trans` and flips `uplo` when that changed `trans`; the row-major
  branch does the same, then presents `aᵀ` (`a.t()`), reverses `b`, and
  flips `side` and `uplo` for the presentation (the result is reversed
  back).
- `geev`: explicit column-major and row-major arms. A is packed only for
  row-major. Complex row-major VR uses output-only scratch and is written
  back through the bridge; complex column-major VR uses the caller pointer
  and its actual leading dimension. Real VR always uses real output scratch,
  then the info-guarded pair-expansion kernel writes the complex destination.
- `syevd`/`sygvd`/`potrf` (the `_work` tiers): the pack bridge (`layout`,
  `kernels/transpose.rs`). A row-major operand is relaid out into a tight
  column-major scratch (`ld = n.max(1)`), the routine is called with the
  caller's `uplo` — no flip, the scratch holds the same matrix — and the
  result is written back only when `info == 0`, which the kernel reads on
  the device. A column-major operand is served in place. The first draft's
  view trick (`uplo.flip()` plus one in-place conjugate-transpose of `V`
  for `RowMajor && 'V'`) is not what landed: the CPU bridge packs, so this
  one packs. `potrf`'s arm is reached only by a direct call — its builder
  flips instead — and keeps the CPU thunk's `-4` leading-dimension check.
- `ConjTrans` on a factor outside the preferred order materializes
  `conj(Aᵀ)`, as the CPU does. The `cho_solve` reference impl avoids that
  copy for an off-order factor: `trsm_in_place` runs the conjugated step as
  conj `y`, `Trans`, conj `y`, as the CPU's does.

## Memory contract

As on the CPU: nothing extra for a mutable input already in the branch
order (either storage order) — except the eigensolvers, whose full-matrix
output packs a row-major operand (the symmetric eigensolver rows below); one
contiguous copy when the input is immutable or its layout disagrees with
the branch order, written back by `clone_to_mut`. The builders are per
matrix as on the CPU; the stack loop belongs to the entry. The `alloc_trace` feature counts the live buffers
(`rstsr_cuda::buffer::alloc_trace_delta`); the tests assert the input-copy
column.

What one builder call enqueues under the default policy, besides the
library call (every buffer is stream-ordered and dies before `run`
returns):

| call | input buffers | allocations | memsets | H2D | kernel / copy launches |
|---|---|---|---|---|---|
| `potrf`, mutable input in the branch order | 0 | 2: workspace, info slot | 1 (4 B: the info slot) | 0 | 1 (poison) |
| `potrf`, immutable input | 1 (the fresh result) | +1 | — | — | +1 copy |
| `potrf`, mutable input off the branch order | 1 (work, written back) | +1 | — | — | +2 copies |
| `trsm`, `b` mutable in the branch order | 0 | 0 | 0 | 0 | 0 |
| `trsm`, immutable `b` | 1 (the fresh result) | +1 | — | — | +1 copy |
| `trsm`, `b` mutable off the branch order | 1 (work, written back) | +1 | — | — | +2 copies |
| `trsm`, `ConjTrans` on an out-of-order `a` | 1 (`conj(Aᵀ)`) | +1 | — | — | +1 copy |
| `syevd`, column-major operand | 0 | 3: `w`, workspace, info slot | 1 (4 B: the info slot) | 0 | 2 (one poison per output) |
| `syevd`, row-major operand | 1 (the pack scratch of `a`, written back) | +1 | — | — | +2 (the pack, the write-back) |
| `sygvd`, column-major operands | 0 | 3: `w`, workspace, info slot | 1 (4 B: the info slot) | 0 | 2 (one poison per output) |
| `sygvd`, row-major operands | 2 (the pack scratches of `a` and `b`, written back) | +2 | — | — | +4 (two packs, two write-backs) |

Both eigensolvers query the workspace size on the host on every call (no
buffer, no copy) and allocate it from the stream pool: about 4.2 n²
elements in the matrix dtype, `sygvd` with a 2²¹-element floor at small n.
`eigvalsh` asks the same builders for eigenvalues only (`jobz = 'N'`), so
its rows are the same: the pack and the write-back do not depend on
`jobz`.

`geev` allocates complex W, optional complex VR, the queried workspace and
the info slot. Real right vectors add one real `n x n` output scratch and one
pair-expansion launch; values-only omits VR and expansion. Row-major A adds
one pack and one info-guarded write-back. Complex row-major VR adds
output-only scratch and one info-guarded write-back; complex column-major
VR is written through the caller pointer at its actual leading dimension.

The LU builders hand the pivots back 0-based and in the CPU's `i32`: the
driver tier narrows the generic entry's `i64` (`astype`, one kernel) and the
builder shifts them (`ipiv_to_zero_based`/`ipiv_to_one_based`, one kernel).
`getri` adds one `n x n` device identity buffer (built on the device by
`eye_f`, no upload) and one `relayout2d` launch (the solution into the
caller's buffer); `gesv`'s row-major arm packs and writes back both
operands. `lu` adds one `lu_permutation` launch (the
row indices) and one `lu_pl_into` launch (the unit-lower factor, with the
rows gathered when `permute_l`), plus `getrf`'s pack on a row-major device;
`lu_factor` one `astype` (the pivots to the CPU's `usize`); `lu_solve` two
`trsm` calls per slice and, on the factor form, one `perm_to_ipiv` scan (the
row indices back into the swap sequence) — the pivots never leave the
device. `det` and `slogdet` add `?getrf` and the one-thread `slogdet` kernel
per slice: both values stay device scalars, `det`'s being the kernel's
bucket (`sign * exp(logabsdet)`, the CPU's arithmetic in one launch), and
the stacking entry writes each value into its slot of the batch-shaped
result (no restaging, no read-back). `inv` adds `?getri` on the
factor `?getrf` already produced, with its device-built identity and
`relayout2d` write-back. `ldl` adds the pivot kit's four launches per slice
(sanitize, split, interchange, invert); `solve_symmetric` reuses the `sysv`
factorization and its solve; `solve_general` `gesv`'s two calls;
`matrix_power` one `inv` for a negative power plus the squaring chain of
`matmul` calls per slice.

The QR and SVD builders follow the `potrf` rows: on a column-major operand
the workspace (queried on the host, as the eigensolvers' are) and the info
slot, then one poison launch; on a row-major one the pack scratch of `a`
(written back) and, for `gesvd`, one scratch per requested factor, each with
its own pack and write-back. `gesvd` also allocates the builder's own
results — `s`, the zero-filled `superb` slot, and the `u`/`vt` buffers the
caller does not pass — and `geqrf`/`orgqr` the `tau` vector.

Per entry slice: `cholesky` adds one `tril`/`triu` launch (its own 8-byte
scratch allocation and upload), `cho_factor` the same when `clean`,
`cho_solve` two `trsm` calls (and two `conj` launches for an out-of-order
`ConjTrans` step), `solve_triangular` one. Under `linalg_check_info` each
report reads the info slot back instead — one D2H copy and one stream wait
per output — so an eigensolver call pays two.

## Info and poison (`info.rs`, `poison.rs`)

The `InfoSlot` of a call carries its routine's name (`"Lapack POTRF"`) and
one zeroed `i32`; after the library call, `report` applies the policy to
the `info` the library wrote (nonzero is a failure, unless the routine's
rule says its positive values are data — `getrf`'s and `sytrf`'s zero
pivots — and then only a negative one fails). By default the fused poison
kernel runs right after the driver: a failed matrix is NaN-filled whole
(`cholesky`, and `cho_factor` with `clean`, then zero the other triangle;
the eigensolvers fill both of their outputs) and the first failure is
atomically recorded into the per-stream
`PoisonSlot` (4 × `i32`: `{poisoned, routine, slice, info}`), fully async;
a stream whose slot could not be allocated gets no poison launch.
`poisoned_f(&device)` is the failure-query synchronization point: one launch copies the slot to
a scratch buffer and clears it, then one D2H copy reads that buffer. The
read and the clear are one launch, so no marker can slip between them.
`Ok(None)` means no failure since the previous query. The slot is per
ordinal and shared by the process's host threads: any thread may query it,
and a failure is returned to the first query that observes it.
On CUDA, a `sysv`/`hesv` solve with `nrhs > 0` is the vendor-ordering
exception. It drains the execution stream before `Xsytrs`/`Xhetrs` to order
the pivot producer, then drains the legacy stream on success and error as an
explicit sanitizer-ordering barrier. Neither drain reads `info`. Factor-only
calls do not pay them, and other CUDA routines do not inherit them without
evidence of the same host pivot copy.
A call with two outputs reports each of them: the eigensolvers'
eigenvector matrix keeps its `2-D` strides and the fresh `w` is one contiguous
row.
`LinalgPoison.routine` is the name the builder passed; the slot stores a
small integer assigned on first use, so there is no closed list of routines
to maintain. Under the opt-in `linalg_check_info` flag the info value is
read back instead, and the call raises the CPU's error kind
(`InvalidValue`), the message naming the routine, the slice's index in the
stack and the `info` value.

## Entries (`func_impl/`)

The twenty-six entries `cholesky`, `cho_factor`, `cho_solve`,
`solve_triangular`, `eigh`, `eigvalsh`, `lu`, `lu_factor`, `lu_solve`,
`eig`, `eigvals`, `solve_general`, `solve_symmetric`, `ldl`, `matrix_power`, `det`, `slogdet`,
`inv`, `qr`, `svd`, `svdvals`, `pinv`, `matrix_rank`, `lstsq`, `vector_norm` and
`matrix_norm` are line-for-line twins of
`rstsr_linalg_traits::blas_impl` (the API traits are in
`rstsr_linalg_traits::traits_def`; `rt::linalg` is
`rstsr_linalg_traits::prelude::rstsr_funcs`; the function names keep the CPU
`blas_impl_*_f`); the impls sit here because `DeviceCuda` is local to this
crate. `lstsq` is the declared **composite exception**: it has no translated
`gelsd` builder or driver and is composed from the thin `gesvd` seam and the
device matmul under a normal-range contract (see *The `lstsq` composite route*
below). The substitution table is the builders'
plus `R: DataAPI<Data = Vec<T>>` → `R: DataAPI<Data = CudaBuffer<T>>`, and no
`LapackDriverAPI` bound (the `potrf` scalar bound is on the reference impl).
The stack loop is the shared one (`rstsr_linalg_traits::stack`), and each
slice's call runs inside `with_slice_index(i, ..)` in every entry that can
report a failure (`cholesky`, `cho_factor`, `eigh`, `eigvalsh`, `eig`, `eigvals`, the LU/det/
slogdet/inv/qr/svd/pinv family, `lstsq` and the two solves): a
thread-local the poison kernel and the check read as the base slice index,
so a failure in a stack is reported by its position in the stack. It is a thread-local because the shared stack
helpers take a closure that knows nothing of the entry; the guard resets it
on drop, including on an early `?` return. The triangular and Cholesky solves carry no `info`
and skip it; `det`, `slogdet` and `inv` factor with `?getrf`'s `AnyNonzero`
rule, so a singular slice fails (the CPU's `GETRF::run`).

The eigh entries carry every argument form the CPU template does (the
tuples, the in-place forms, the generalized pencils with the broadcast
`b`, `EighArgs`/`EighArgs_`), generated from it by the substitution table
above plus one split the CUDA driver tier needs: the CPU's one
`ref_impl_eigh_simple_f` is generic over the driver API, the CUDA pair is
bound per routine, so the reference impl comes as a standard form
(`ref_impl_eigh_simple_f`, on the `syevd` scalar), a generalized one
(`ref_impl_eigh_generalized_f`, on the `sygvd` scalar) and the dispatcher
`ref_impl_eigh_f` for the argument forms, which may carry either problem.
The stack functions and their impls call the one of their problem, in the
CPU's bound order (`T` scalar, then the `D` bounds; the `LapackDriverAPI`
bound has no counterpart). A failed generalized slice is NaN in both
outputs: the report runs on the eigenvector buffer and on the fresh `w`
stack alike.

The standard `eig`/`eigvals` entries keep the shared
`ref_impl_eig_nd_f` walker and thin CPU entry twins. Their per-slice
reference impls call the `geev` builder; final homogeneous output reporting
uses the same info slot as the compute call.

The entries carry the deviations their routines force:

- `ldl` and `solve_symmetric` route through `sytrf`/`sysv` (`Xsytrf` + `Xhetrf`
  by the gate, the legacy `?sytrf`/`?sysv` as the fallback) and expand the
  compact factor through the pivot kit (`ldl_split`): one `ldl_sanitize` scan,
  one `ldl_split` grid, one `ldl_interchange` grid, one `ldl_perm_invert`
  scan per slice, no read-back. The CPU twin's `ldl` returns the factorization
  `info`; the device contract keeps the positive `info` as data (a zero pivot
  on `d`) and returns `Result<()>`.
- `solve_general` is the CPU's `?gesv` composition (`Xgetrf` + `Xgetrs`) with
  the CPU's argument-only `info` slot; a singular slice follows the tier's
  failure policy: NaN-filled and recorded in the stream's poison slot by
  default, raised under `linalg_check_info`.
- `matrix_power` composes the device's own `inv` and the generic `matmul`
  driver for integer powers; a negative power of a singular slice follows the
  same failure policy (NaN by default, a raise under the check flag). It
  serves complex input like the other entries: the inverse is the complex
  `getri` path, and the generic matmul handles `c32`/`c64`.
- `qr` is the CPU twin down to the `Reduced`/`Complete` modes; `geqrf` takes
  the generic `Xgeqrf` and `orgqr` the typed `?orgqr`/`?ungqr` pair (cuSOLVER
  has no generic `orgqr`), both through the layout branch.
- `svd`, `svdvals`, `pinv` and `matrix_rank` build on one `gesvd` seam, which
  takes the generic `Xgesvd`. Two deviations are declared at the driver: the
  entry has no `superb` (the bidiagonal data stays in its workspace, so the
  builder's slot is zero-filled at the CPU's shape), and `Xgesvd` refuses a
  wide operand (`m < n`), so the driver factors the conjugate transpose and
  relays both factors back (`A = (VT')^H S (U')^H`). `pinv` keeps the CPU's
  `take_while` rank rule; `matrix_rank` folds the singular-value mask on the
  host (the device has no `bool` reduce), one read for the stack.
- `vector_norm` and `matrix_norm` reduce with the device's
  `sum`/`max`/`min`/`pow` and the fused L2 kernel (`ReduceAcc`);
  `matrix_norm`'s `±2` and `'nuc'` orders ask the device's `svdvals`. The L2
  fold takes the operand's real part, so a complex operand is served too: the
  entries are bound on `CudaBlasFloat` with `T::Real: ReduceAcc`, and the
  shared `norm` corpus body lands for both dtypes. A strided operand is
  materialized first: the reduce kernel contracts one contiguous block, where
  the CPU reduces in place.

### The `lstsq` composite route

`lstsq` has no vendor `GELSD` translation. Each non-zero slice runs the thin
`GESVD` builder (`full_matrices = false`, `compute_uv = true`) and then the
device matmul for the unscaled least-squares composition (`z = Uᴴ b`,
`x = V_r (z_r / s_r)`, residual `b - U_n z_n` using the unscaled `z`); it reuses
the shared `GELSD_` argument container from `rstsr-blas-traits` instead of a
builder/driver pair. `GELSD`-named paths and files remain declared absent in the
path-parity ratchet. The source is the CUDA linalg tree, which HIP also
includes through its `src/linalg` symlink.

**Normal-range contract.** The route is intended for finite inputs whose
entries, singular values, projections, solution and squared residual sums stay
in the normal range (or are zero) of the real storage type, with the rank
decision separated from the cutoff and accepted singular values well above
working precision. In that band the tested tolerances hold against the
exact-input problem: `x` relative error within `2e-4` (f32/c32) or `2e-11`
(f64/c64), and `s` relative to `s_0` within `2e-6` / `2e-12`; tall full-rank
residuals obey the absolute bound below. Measured cells cover `8x4` and `4x8`
at scale `1`, `1e±15` (f32/c32) and `1e±150` (f64/c64), independent `A`/`B`
scales (`1e-5`/`1e5` and `1e-50`/`1e50` pairs), and `A = B = MAX·I` (rank 2,
`x ~ I`). There is no vendor row scaling or equilibration and no CPU-device
computation or host fallback; the only host read is `S`, once per non-zero
slice. Overflow/underflow rescaling, severely ill-conditioned problems, and residual
or solution vectors outside the working or representable range are outside the
contract. Near-consistent residuals are cancellation-limited and obey the
absolute bound
`|res_got - res_true| <= 8·eps·sqrt(m)·||b_j||·sqrt(res_true) + 64·m·eps²·||b_j||²`
(test alphas `0, 1e-4, 1e-2` in f32 and `0, 1e-8, 1e-4, 1e-2` in f64). A
row-major GESVD operand taller than the existing `relayout2d` bridge limit
(`65535 · 32 = 2_097_120` rows) is refused with `InvalidLayout`; the large-`m`
default-cutoff clamp cell therefore runs on a column-major device.

**Cutoff, rank and singular-value guard.** The default tolerance is
`eps · max(M, N)`, clamped to `eps` when it reaches `1` (so the `f32`
`M = 2²³ + 1` default is `eps`, not `1.0`). An explicit `rcond <= 0` or
`rcond >= 1` is likewise clamped to `eps`; `rcond = NaN` is rejected with
`InvalidValue` (`lstsq: rcond must not be NaN`) before any conversion, GESVD
call or allocation. The rank is the strict descending prefix of `s` with
`s_i > effective_rcond · s_0`. A returned `S` that is non-finite, negative or
not non-increasing is guarded: under the default policy the slice returns safe
`NaN` outputs with `rank = 0` and no poison record; under `linalg_check_info`
it raises `InvalidValue` naming `Lapack GESVD`, the enclosing stack's slice
index and `info = 0` (the measured 2x2 nonfinite-`A` path on CUDA 13.4). Other
nonfinite-`A` sizes take the library `info > 0` path (measured `info = 4` at
`8x4`/`4x8`), which records the `Lapack GESVD` poison entry by default and
raises the same routine/slice message under the check flag. Nonfinite `b`
propagates through the arithmetic without an error and is not guarded. Each
entry slice runs inside `with_slice_index(i, ..)`, so a failed slice is
attributed to its batch index.

**Ownership and failure.** A tall matching-order mutable `a` (including a
padded operand: logical cells only) is consumed in place by GESVD; a wide or
mismatched-order `a`, an immutable operand and a broadcast input are copied and
left untouched; `b` is only read. A non-zero `M, N` slice with `K = 0` still
runs GESVD; zero-size slices and empty batches perform no GESVD, matmul or host
copy. Each non-zero slice reads `S` to the host once (a stack of `batch`
non-zero slices: `batch` copies); under `linalg_check_info` the GESVD `info`
read-backs add three more per slice (four host reads in total). The composite
does not roll back: if GESVD succeeds and writes `a` in place and the following
matmul fails, the call returns the matmul error with `a` already destroyed and
no poison recorded. `compute_fallback` is resolved per driver call, and
`WorkspacePolicy` applies only to the matmul (GESVD's workspace is
cuSOLVER-owned): for example, `Emulated` + `WorkspacePolicy::None` +
`MatMulDrivers::CUBLAS` fails deterministically at the matmul
(`emulated policy requires a non-zero workspace; workspace_policy permits 0
bytes`), and appending `ComputePolicy::Effective` rescues it. A normal call
returns exactly the four result buffers (`x`, `s`, `rank`, `residuals`; empty
residual tensors are zero-size buffers) and releases every scratch and input
copy. A refused or failed slice returns with no live result or scratch buffers
(net live delta 0): the four result buffers, GESVD factor buffers, and any
input or wide-path copy may be allocated transiently before the policy gate;
no output slice is written for the failing slice, and the allocated outputs and
GESVD factors are dropped. Only a NaN `rcond` is rejected before any
allocation.

## Drivers

`eigh` picks its branch by the problem, not by the driver name: a call with
`b` is the generalized form, without it the standard form. The name then
selects the routine inside the branch, and only the `*d` drivers are bound:

| form | `driver` | routine |
|---|---|---|
| standard | `"evd"` (default) | `syevd` |
| standard | `"ev"` | refused, `InvalidValue`: the plain `syev` driver has no cuSOLVER binding |
| generalized | `"gvd"` (default) | `sygvd` |
| generalized | `"gv"` | refused, `InvalidValue`, same reason |
| either | any other name | refused, `InvalidValue` |

The remaining refusals are the problem form (a standard call carrying `b`,
a generalized one without it: `InvalidValue`), the subset request
(`UnImplemented`, as the CPU refuses it) and, in the generalized form,
`itype` outside `1..=3` (the enum conversion, `InvalidValue`); the standard
form ignores `eig_type`, as the CPU does. `eigvalsh` takes no driver name:
it asks the same two builders for eigenvalues only.

## Standard nonsymmetric eigenproblem

`eig` and `eigvals` use `cusolverDnXgeev` for f32/f64/c32/c64 and require
CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer at run time. Only the standard
problem is implemented: left and both-sided requests, and every generalized
`(a, b)` form, return `UnImplemented` before conversion (including empty
inputs). Eigenvalues remain unsorted in library order. Standard `Homogeneous`
returns `(alpha, beta)` with `beta = 1` in the CPU shape and order.

**Asynchronous nonfinite policy (CuPy-style).** `eig`/`eigvals` perform no
host finite check and no host read-back of `info` by default: the call adds no
host synchronization, and `linalg_check_info` is the opt-in read-back. On the
probed CUDA 13.4 runtime (RTX 5070 Laptop GPU, cuSOLVER 12.3.4), real f64
matrices of sizes 2-4 with one NaN, +Inf, -Inf, `MIN_POSITIVE` or `MAX` in
every position (145 cases), and complex c64 matrices of sizes 2-4 with one NaN
or +Inf in every position (58 cases), all returned normally with `info = 0`.
Xgeev therefore passes nonfinite inputs through to the outputs; no poison or
raise guarantee is attached to them, and no reliable vendor `info > 0` case
was found. The poison/raise contract is covered at the kernel/report level
(the pair-expansion `info` guard and `InfoSlot::report`), not end-to-end
through a failing Xgeev call.

**Declared device-specific exception to the closed translation table:** real
A remains real through query and compute. The vendor writes complex W
directly and real pair-packed VR into fresh real output scratch; the
postprocess kernel only expands VR into RSTSR's complex columns. Complex
inputs keep native complex A/W/VR, with output-only scratch for row-major
VR. Query and compute use the actual packed leading dimensions. Workspace
query, FFI and postprocessing share one compute-rule scope keyed by the
input/compute scalar T. The host workspace keeps the established `XWorkspace`
lifetime; no stronger asynchronous-lifetime guarantee is made.

The workspace query is a host size call whose returned sizes are
address-independent; it is not a stream-ordered operand read. Around the
compute call, input/output event guards order every caller buffer the vendor
touches directly — W, `info`, a column-major A and a complex column-major
caller VR — with their allocation streams. A row-major A and a row-major
complex VR are relaid out through tight column-major scratch: the read kernel
orders its caller operand, the write-back kernel orders the caller destination
and `info` on the device, and the real-input pair expansion orders its `info`,
W, real scratch VR and the caller destination. The real-input path writes VR
from that kernel and refuses negative VR strides (`InvalidLayout`) before the
call. `jobvr = 'V'` requires a VR block and `jobvr = 'N'` refuses one
(`InvalidValue`), enforced before the query; no arm reads a VR block the caller
did not pass.

[`OutputType`]: crate::compute_mode::OutputType
[`ComputePolicy`]: crate::compute_mode::ComputePolicy
[`ComputeMode`]: crate::compute_mode::ComputeMode
[`ComputeRule`]: crate::compute_mode::ComputeRule
[`ComputeOpFamily`]: crate::compute_mode::ComputeOpFamily
[`DeviceCuda::compute_capabilities`]: crate::device::DeviceCuda::compute_capabilities
