---
name: cuda-linalg-translation
description: Translate a BLAS/LAPACK routine or an linalg entry into the CUDA device (rstsr-cuda `linalg/` builder twins, `func_impl/` entry twins, the `cublas_wrap`/`cusolver_wrap` machine layers), or retrofit one to the settled policy. Load before any new cuBLAS/cuSOLVER builder, a `DeviceCuda` linalg entry or per-slice reference-impl edit, an info/poison or math-mode change in `rstsr-cuda`, or a CUDA linalg test.
---

# CUDA Linalg Translation (rstsr-cuda)

Operational recipe for translating a BLAS/LAPACK routine — and the linalg
entry that calls it — into `rstsr-cuda`, or retrofitting an existing
translation to the settled policy. The recipe is **translation, not
invention**: every CUDA file is a *twin* of its CPU counterpart, and the
check of a twin is a diff, not a review. **ADR-0013** (`adr/` of
rstsr-agents) carries the "why" (the sharing boundary, the memory
discipline, the info policy); this skill carries the "how". The fact base
(probes, measurements, the owner's grill) is in
`rstsr-improve-trajectory/2026-12-03-cuda-linalg/` (`DECISIONS.md`,
`PROBES.md`, `bench/`).

> **Gap-notice rule (mandatory)**: if a routine you are translating hits a
> situation this recipe does not cover, **stop and report** — tell the user
> the skill/ADR lacks coverage and needs updating. Do not improvise
> silently; different agents must converge on the same translation.

## 1. Where things live

```
rstsr-cuda/src/
├── cublas_wrap/                      # cuBLAS machine layer: per-stream handle, the atom of a
│                                     #   scalar (CublasScalar), math mode, flags, status → Error
├── cusolver_wrap/                    # cuSOLVER machine layer: the same shape, on cudarc's DnHandle
├── linalg/
│   ├── blas3/, lapack_{eig,eigh,qr,solve,svd}/  # builder + seam twins at the CPU relative paths
│   ├── ref_impl_blas.rs              # the per-matrix reference impls the entries loop over
│   ├── func_impl/<entry>.rs          # the rt::linalg entries (the CPU's blas_impl/<entry>.rs, renamed)
│   ├── layout.rs, util.rs            # shared layout helpers (the CPU's util/), nan_words
│   ├── info.rs, poison.rs            # the info contract
│   └── doc.md                        # the developer doc of the tier
├── driver_impl/                      # the translations at the CPU crate's paths
│   ├── cublas/                       # cblas substitution; scalar trait, driver tier, seam impl
│   └── cusolver/{eig,eigh,qr,solve,svd}/  # lapack substitution; x-prefixed generic entries where used
├── kernels/poison.rs                 # the fused NaN-fill-and-mark kernel
├── kernels/transpose.rs              # the relayout kernel of the pack bridge
├── kernels/tri.rs                    # tril/triu
└── dtype.rs                          # CudaBlasFloat, the BlasFloat analogue
```

Shared, never twinned: `rstsr-linalg-traits` (the `LinalgAPI<Inp>` traits
of `traits_def.rs` and the `stack.rs` walker; its `ref_impl_blas` and
`blas_impl` are the sources the twins copy) and `rstsr-core`
(`overwritable_convert[_with_order]`, `get_output_order`, `flip_trans`,
`TensorMutable`). Tests: `tests/entry_linalg_cuda.rs` (the shared linalg
conformance body), `tests/entry_develop/test_linalg_builders.rs` and
`test_linalg_entries.rs` (the CUDA-specific contracts), and the host-side
`test_path_parity.rs` / `test_statement_parity.rs` ratchets; the per-stream
cuSOLVER handle is a unit test of `stream.rs`.

## 2. The twin rule (the sharing boundary)

`DeviceCuda` implements no CPU `*DriverAPI` trait and reuses no CPU builder:
`BlasDriverBaseAPI<T>` pins `Raw = Vec<T>`, and no bound is narrowed. A
twin has the CPU file's name and path (entries excepted: `func_impl/<entry>.rs`
is the CPU's `blas_impl/<entry>.rs`, under the owner's name), the same fields,
the same `run()` / `internal_run()` body, the same flag types, and calls the
same device-generic helpers. Beyond the entry twin's file name, the
differences are the substitution table, and only it (the short form below;
the closed list is `driver-translation-parity` §5):

| CPU | CUDA |
|---|---|
| `B::driver_trsm(ColMajor, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)` | `DeviceCuda::driver_trsm(&device, ColMajor, side, uplo, transa, diag, m, n, alpha, &a, &mut b)?` (the seam) → `T::trsm(&blas, side, uplo, transa, diag, m, n, alpha, ptr_a, lda, ptr_b, ldb)?` in `driver_impl/cublas/blas3/trsm.rs`: enqueued on the handle's stream |
| `B::driver_potrf(..) -> info` and `map_lapack_info(info, "Lapack POTRF")` | `DeviceCuda::driver_potrf(&device, ColMajor, uplo_call, n, &mut a, lda, &info)?` (the seam) → in `driver_impl/cusolver/solve/xpotrf.rs` the generic `cusolverDnXpotrf`: the `_bufferSize` query (a host call), the `XWorkspace` pair, the FFI call through `potrf_work_on_handle` inside the compute-rule walk (`T::CUDA_DATA_TYPE`/`T::CUDA_COMPUTE_TYPE`), then the info contract with the same name (§5) |
| `T: BlasFloat`, `B: XDriverAPI<T>` | `T: CudaBlasFloat`, `T: XScalar` (a scalar trait per routine, carrying the library functions only) plus the seam `DeviceCuda: XDriverAPI<T>` (one implementor by construction; the builder names no library atom). `T::Real` from `CudaBlasFloat` (its `BlasFloat` supertrait carries the projection), the FFI atom from the library's scalar trait (§3). A routine trait that writes a real output pins `Real: CudaDType`; a helper with no scalar bound spells `<T as num::complex::ComplexFloat>::Real` |
| `blas_int` | `usize` in the builder, `i32::try_from(..)?` at the FFI boundary |
| reference impls: `device.with_blas_num_threads(nthreads, task)` (the CPU thread-pool pin) | `task()` directly — no host thread pool on the device path |
| reference impls: `conj_elem`, a host loop over the raw buffer (`trsm_in_place`) | `conj_in_place`: the device's `OpConjAPI::op_muta` kernel, one launch |
| entries: `R: DataAPI<Data = Vec<T>>`, a `LapackDriverAPI` bound | `R: DataAPI<Data = CudaBuffer<T>>`, no driver bound (the scalar bound sits on the reference impls and the entries) |

**The check of a twin — its completion criterion.** A normalized diff of
the two bodies: strip blank lines, comments and leading whitespace, map
`DeviceCuda` → `B`. `run()` must come out identical; `internal_run()` may
differ in the driver line and what it needs (the seam call — the handle
lookup is in the translation —, the info slot and the report). The
translation is paired file to file against the CPU vendor file by
`driver_impl/` (skill `driver-translation-parity`, which also owns the
path test that keeps the pairing). Diff against the CPU source itself,
never against notes of it: a summary of the CPU `trsm` once dropped the
conditional `uplo` flip, and 8 of 16 layout cells came out wrong.

House rules from the owner's reviews:

- One file per function at each CPU path: the builder and its seam trait
  under `linalg/`, the translation under `driver_impl/` (skill
  `driver-translation-parity` R1/R2). No invented argument structs or
  enums: the builder reuses the existing flag types (`FlagUpLo`,
  `FlagSide`, `FlagTrans`, `FlagDiag`, `FlagOrder`).
- Per-dtype impls are `#[duplicate_item]` tables with bare identifiers in
  the groups (a placeholder also rewrites the associated type's own name:
  `type Atom = Atom;` turned into `type f32 = f32;`).
- Flag → enum conversions are free functions in `cublas_wrap::flags` /
  `cusolver_wrap::flags` (`From` impls are impossible: both sides are
  foreign types, and the two libraries' fill-mode enums are distinct).
- No decision, plan, probe or wave ids in rstsr code: comments, module docs
  and commit messages name the reason, never a `D..`/`P..` id or a trajectory
  reference (rule `code-style-general-guide`).
- **The cuSOLVER `_work` tier splits in two.** The CPU `_work` twin stays as
  the tier's own entry, and `<routine>_work_on_handle` carries the same body
  on a raw `cusolverDnHandle_t`; the driver tier calls that one inside
  `run_cusolver_with_rules`, so one rule's handle scope spans the workspace
  query, the workspace allocation and the compute call (ADR-0017). The split
  is a declared difference from the CPU twin (skill
  `driver-translation-parity` R4).

## 3. The scalar traits: one fact per trait

The type facts are not repeated per routine; each has one home, and the
routine trait carries its library functions only:

| fact | home |
|---|---|
| the dtype's arithmetic and its **real type** `T::Real` | `CudaBlasFloat` (`dtype.rs`), through `num::complex::ComplexFloat` as the CPU's `BlasFloat` has it |
| the **FFI atom** of one library — the scalar itself, or cudarc's complex pair of the same size | the library's scalar trait: `CublasScalar::Atom` (`cublas_wrap/scalar.rs`), `CusolverScalar::Atom` (`cusolver_wrap/scalar.rs`) |
| the routine's **library functions** | the routine trait, `CudaBlasFloat` + the library's scalar trait as supertraits: `CublasTrsmScalar`, `CusolverPotrfScalar` |

One atom trait per library, none on `CudaBlasFloat`: cudarc declares the
complex pair in each of its `sys` modules, so `cublas::sys::cuFloatComplex`
and `cusolver::sys::cuComplex` are two types of one layout.

The real-type projection is the CPU's `BlasFloat::Real`, reached through
`CudaBlasFloat`'s supertrait — one projection, two spellings. A routine
trait that allocates the real output of a complex input pins it
(`pub trait CusolverSyevdScalar: CudaBlasFloat<Real: CudaDType> +
CusolverScalar`), so the scalar impl may allocate `T::Real` rows; a helper
with no scalar bound (the eigensolvers' shared output alias is the case)
spells `<T as num::complex::ComplexFloat>::Real`, because an unbounded
`T::Real` does not resolve. Neither spelling adds a trait.

```rust
/// The scalars `cublas<t>xxx` covers: one routine per dtype.
pub trait CublasXxxScalar: CudaBlasFloat + CublasScalar {
    /// One column-major library call, enqueued on the handle's stream.
    ///
    /// # Safety
    /// Live device pointers with the extents implied by the call.
    unsafe fn xxx(handle: &CublasHandle, /* flags, */ m: usize, /* .. , */ a: *const Self, lda: usize, /* .. */) -> Result<()>;
}

#[duplicate_item(
    T             xxx_func;
   [f32          ] [cublasSxxx];
   [f64          ] [cublasDxxx];
   [Complex<f32> ] [cublasCxxx];
   [Complex<f64> ] [cublasZxxx];
)]
impl CublasXxxScalar for T {
    unsafe fn xxx(/* .. */) -> Result<()> {
        xxx_func(handle, /* .. , */ a.cast::<Self::Atom>(), lda /* .. */)
    }
}
```

- The signature mirrors the CPU `driver_*` method: flags and `usize` in,
  one call out. An argument in the real type is `*mut T::Real` — an
  eigensolver writes real eigenvalues for a complex Hermitian input, a
  singular-value routine real singular values, as the CPU `syevd` /
  `gesvd` declare them. The enum mapping, the `i32` checks, the handle lock
  and the math mode live in the impl.
- The `#[duplicate_item]` table names the library routine per dtype and
  nothing else; pointers go in as `.cast::<Self::Atom>()`, so a routine
  file names no cudarc complex type. Real and complex forms that differ in
  more than the routine's letter (an extra argument, another workspace)
  get two tables, one per form, as the CPU driver impls do
  (`lapacke-translation` §1).
- A library's atom that is missing is added beside the existing ones, not
  to the routine trait.
- The status becomes `crate::cublas_wrap::check("trsm", status)` or
  `crate::cusolver_wrap::check("potrf", status)`: an `Err` means nothing
  was enqueued (the one exception: a math mode that could not be restored
  *after* the cuBLAS call).
- The traits are bound on the scalar, not on the device: one vendor library
  behind one device type, and the dtype is what varies.

## 4. Layout and memory (per operand)

The CPU builders' own logic, unchanged: a row-major slice is the
column-major reading of the same bytes (`Aᵀ`), served by views and flag
flips for `potrf`/`trsm`; the eigensolver builders pack, as the CPU's
`lapack/` bridge does. Extra memory per call beyond the result
(`N = n²` elements):

| routine class · input | extra memory | how |
|---|---|---|
| Hermitian one-triangle (`potrf`; later `potrs`/`lauum`; `sytrf` is the `ldl`/`solve_symmetric` fallback) · mutable, either order | 0 | in place: pointer and `ld` derived from the stride; a c-prefer buffer through `uplo.flip()` |
| · read-only, either order | 1·N | the fresh result |
| · no unit stride, mutable | 1·N work + write-back | `overwritable_convert` |
| `syevd`/`sygvd` (the **full-matrix output**) · mutable, column-major | 0 | in place: the routine writes the eigenvectors into `A` |
| · mutable, row-major | 1·N per operand + write-back | the pack bridge: `pack_r2c` into a tight column-major scratch, `unpack_c2r` on `info == 0` only (read on the device); the CPU bridge's `?ge_trans` price |
| · read-only, row-major | 1·N (the fresh result) + 1·N (the pack) | `overwritable_convert`, then the pack bridge |
| `sygvd` · `b` (consumed scratch) | 1·N when row-major + write-back | the same pack bridge; the CPU bridge writes `b` back too |
| `trsm` · `a` in either order, `NoTrans` / `Trans` | 0 | `flip_trans` by view; `uplo` flipped when `trans` changed |
| `trsm` · `a` off-order, `ConjTrans`, through `cho_solve` | 0 | conj `y`, `Trans`, conj `y` (`trsm_in_place`, the CPU's own reference impl) |
| `trsm` · `a` off-order, `ConjTrans`, by a direct builder call | 1·N | `conj(Aᵀ)` materialized, as the CPU builder does |
| `trsm` · `b` with one unit stride | 0 | in place; a row-major `b` by reversed axes with `side` and `uplo` flipped (the role swap), the result reversed back |
| general class (`getrf`, `getri`, `gesv`, `geqrf`, `orgqr`, `gesvd`) | landed, with the `lu`, `lu_factor`, `lu_solve`, `solve_general`, `det`, `slogdet`, `inv`, `qr`, `svd`, `svdvals`, `pinv` and `matrix_rank` entries | the CPU thunk's per-slice pack (`pack_r2c`/`unpack_c2r` over `relayout2d`, tight col-major scratch) is the route; `sytrf`/`sysv` are the legacy fallback arms of `ldl`/`solve_symmetric`; see `lapack_solve/xgetrf.rs` and doc.md's memory contract |

The full-matrix-output row is the one class where a row-major operand is
copied in both directions: the routine's result is the whole matrix, so
the CPU bridge packs (`?ge_trans`) and this one packs. The first draft's
view trick — `uplo.flip()` plus one in-place conjugate-transpose of `V`
for a row-major `jobz = 'V'` — would have avoided the scratch, and was
reversed: a device-only route would have been better than parity, which
is not this rule.

Rules inherited unchanged: `ld` floors at one (`testify_ld`); offsets fold
into the pointer; a zero size returns before the library (the converted
input, `n == 0`); 1-D arguments are made contiguous; a dimension over
`i32` is refused by `i32::try_from`, never clamped. Stack inputs are sliced
per matrix instead of converted whole by default (ADR-0013's 2026-12-31
amendment): mutable solve right-hand sides are sliced directly and converted
per slice in their own preference (`overwritable_convert`) with per-slice
write-back; mutable `a` on preference-aware stack entries (`inv`,
`cholesky`, `cho_factor`, `lu_factor`, `eigh`) converts per slice in the
slice's own preference; scratch-only entries (`det`, `eigvalsh`, `lu`,
`ldl`, `qr`, `lstsq`) convert per slice in the device order and omit
`clone_to_mut`, so in-order mutable slices are consumed in place and
off-order mutable ones stay untouched; `svd`, `svdvals` and `pinv` pass
read-only slices and let the per-matrix builder allocate its own one-slice
copy. Immutable `a` on an in-place-result entry, and `matrix_power` itself,
still materialize once in the device order. The builder is per matrix, so a
pack buffer is one slice, never a whole-stack pack.

## 5. The info contract (`linalg/info.rs`, `linalg/poison.rs`)

`info` lives in device memory. An info-bearing builder allocates one
`InfoSlot` with the CPU's `map_lapack_info(info, "<what>")` name string,
passes its pointer to the library, and reports it right after the call:

```rust
let info = InfoSlot::new_f(device.stream(), "Lapack POTRF", InfoRule::AnyNonzero)?;   // zeroed
// .. the library writes through `info.device_ptr()`
info.report(&device, a.view())?;
```

- A nonzero `info` is a failure, as in the CPU's `map_lapack_info`, unless
  the slot's `InfoRule` says the routine's positive values are data. There
  are two variants: `AnyNonzero` (the default) and `NegativeOnly` for the
  `?getrf`/`?sytrf` family, where a positive value is the pivot at which the
  factor became exactly singular and the factors are complete. The builder
  picks the rule when it allocates the slot (`getrf`'s `run_with_rule` /
  `run_with_info`, `sytrf`'s slot, which `ldl` needs as data); the poison
  kernel and the bridged write-back read it from the slot.
- **Default failure reporting: no host read of `info` and no failure-reporting synchronization.** Right after the library call one
  fused kernel NaN-fills the failed slice and records the first failure —
  `{poisoned, routine, slice, info}`, 4 × `i32` in the stream's
  `PoisonSlot`. A failed `potrf` may leave its buffer *unchanged* (probe
  P4: the exactly-singular case returns a plausible factor), so this
  kernel is what makes a failed slice NaN. It runs unless the stream has
  no slot: a stream whose poison slot could not be allocated gets neither
  fill nor record.
- `rt::cuda::linalg::poisoned_f(&device) -> Result<Option<LinalgPoison>>`
  is the failure-query synchronization of the policy: one kernel reads the slot into
  a scratch buffer and clears it, then one D2H copy reads that buffer —
  `Ok(None)` means no failure since the previous query, and no marker can
  slip between the read and the clear. `rt::cuda::linalg::poisoned(&device)`
  is the infallible form (a read error raises, never reads as "clean"). The
  slot is per stream and shared by the process's host threads; a failure
  goes to the first query that observes it.
- **Vendor-ordering exception:** a `sysv`/`hesv` solve with `nrhs > 0` drains
  its execution stream before `Xsytrs`/`Xhetrs`, then drains the legacy stream
  on success and error. The first drain orders the pivot producer; the second
  is the path's explicit sanitizer-ordering barrier. Neither reads `info`;
  factor-only calls and other routines do not inherit the barriers without
  evidence.
- The opt-in flag `linalg_check_info` (`CudaRuntimeFlags`, default off)
  reads the info back once per output (two D2H copies for `eigh`) and
  raises what the CPU raises: `InvalidValue`, naming the slice.
- **One report per output, any rank.** `report` takes a `TensorView<D>` of
  any rank: `eigh` reports on the 2-D eigenvector matrix and on the 1-D
  `w` stack; `eigvalsh` on its scratch `a` and on `w` — every output
  reports, so an eigenvalues-only call still costs two launches (and two
  kernels). A failed generalized slice is NaN in both outputs, and `b`
  (consumed scratch) is not reported.
- In a stack, every entry that can report a failure (`cholesky`,
  `cho_factor`, `eigh`, `eigvalsh`, the LU/det/slogdet/inv/qr/svd/pinv family,
  `lstsq`, `matrix_rank` through `svdvals`, and the two solves) runs each
  slice's call inside
  `poison::with_slice_index(i, ..)` — a thread-local, restored on drop — so
  a failure is reported by its index in the stack. (`cho_solve`,
  `solve_triangular` and `lu_solve` carry no `info`.)
- A routine without `info` (`trsm`) records nothing: the solve entries are
  fully async, and a singular factor is silent, as cuBLAS is.

## 6. The machine layer (`cublas_wrap/`, `cusolver_wrap/`)

- FFI is cudarc only (`cudarc::cublas::sys`, `cudarc::cusolver::sys`); no
  `rstsr-ffi` crate. cudarc resolves symbols at run time
  (`fallback-dynamic-loading`): a missing binding or library fails at
  **run time** — probe it (§8).
- Handles: one per `CudaStreamObj`, created lazily on first use. A
  `cublasHandle_t` is not thread-safe, so every linalg call goes through
  `with_compute_scope(&blas, scope, |h| ..)`, which takes the handle's lock
  and holds it for the call. The cuSOLVER handle is cudarc's `DnHandle` plus
  a mutex over its arithmetic controls: an ordinary call needs no guard,
  a call that sets a math mode, an emulation strategy or a mantissa control
  runs under `with_compute_scope`. Every item of both layers is `pub(crate)`
  but the scalar traits.
- Compute policy: every driver call (`trsm` and every cuSOLVER routine)
  resolves the device's `compute_fallback` rules through the family's shared
  gate (`cublas_wrap::gate::blas3_controls`,
  `cusolver_wrap::gate::cusolver_controls`; ADR-0017), never by a silent
  downgrade. Do not add a per-routine mode or a per-card engagement table;
  a routine the vendor leaves native under a mode is the vendor's
  classification. An earlier measurement that `?trsm` ignores the math mode
  held only of small shapes: on CUDA 13.4 `Strsm`/`Ctrsm` honour TF32 from
  `N = 1024` and `Dtrsm`/`Ztrsm` return the fixed-point emulated result.
  The mode functions are cfg-gated by
  `cublas_math_mode`: bound from CUDA 12.9 on, absent at the CUDA 12.6 pin
  of the `docs` feature (where matmul's classic driver declines a mode) —
  which is why `cargo check -p rstsr-cuda --features docs` is part of the
  gate.
- Workspace: the size is queried on every call (`*_bufferSize` is a host
  call of 0.02–0.15 µs) and the buffer is allocated from the stream pool,
  `lwork.max(1)` elements. No cache: a cached key once omitted the triangle
  — the lower and the upper blocked `potrf` need different sizes — and the
  query takes `uplo` itself.
- The generic `X` entries also take a host workspace: `XWorkspace` backs it
  with page-locked, word-aligned memory. The `*_bufferSize` size is
  independent of the operand address (translation rule:
  `driver-translation-parity` row Q). The host workspace is used during the
  host phase before the call returns, so it may be freed after the return on
  the tested paths; it does not make `Xgesvd` wait for the device work (the
  call returns with it still pending).
- Allocation is stream-ordered where the context has memory pools
  (`cuMemAllocAsync` / `cuMemFreeAsync` on the allocation stream): there a
  dropping `CudaBuffer` adds no synchronization.

## 7. Tests

- **Construction oracles**, not hand-indexed residuals: pick a
  well-conditioned factor and the solution, form the right-hand side on
  the host, upload storage-order-aware, compare the solution; check a
  factorization by reconstruction (`L·Lᵀ = A` in the factored triangle).
  Hand-written residual oracles were wrong four times before the code was.
- **The shared conformance body comes first.** `tests/entry_linalg_cuda.rs`
  runs `rstsr-blas-traits/src/blas_tests_impl/linalg_func` for the entries
  CUDA implements, every test file a symlink as in the BLAS crates. The
  shared body is device-neutral by construction: a result moves to the host
  as a tensor (`host(&t)`, an owned `DeviceCpuSerial` copy), triangles
  are compared with `rt::tril` / `rt::triu` and `rt::allclose` on it, and
  aliasing checks use `storage().as_ptr()`. The host read is
  `DeviceChangeAPI::to_device(&DeviceCpuSerial::default())` followed by
  `into_contig` in the operand device's default order; inside these
  device-generic bodies its bound is stated as
  `DeviceBLAS: DeviceChangeAPI<'a, DeviceCpuSerial, R, T, D>` with
  `R: DataCloneAPI<Data = <DeviceBLAS as DeviceRawAPI<T>>::Raw>`, which is why
  every conversion impl keeps its storage bound in the same projection form.
  Host values carry the operand device's order, so a body comparing flat data
  against fixture rows (row-major text data) reads it through
  `host_row_major`, never `host(..).raw()`; comparisons between two `host`
  tensors, against zeros, or through `[[i, j]]` are order-free.
  The device is asked through
  hooks that live in the per-dtype `mod.rs`: `raising_device` (a device on
  which a failed factorization raises) and the solve oracles (`None` where
  the device has no `solve_general`; the residual is then the check). A
  device crate's real `func_*/mod.rs` lists the modules it implements and
  provides the hooks; every fingerprint stays the CPU's.
- **The `_work`-tier unit tests are an exception to the placement below**:
  they live in the translation file's `#[cfg(test)] mod tests`, beside the
  raw-pointer branch they pin. The tiers are `pub` (the builders reach
  them), so this is a placement choice, not a visibility constraint.
- **CUDA-specific contracts** go to `tests/entry_develop/`: the builder
  alone in `test_linalg_builders.rs` (the layout cells, the write-back of
  mutable inputs, the info contract), through the entry in
  `test_linalg_entries.rs` (the first failed slice of a stack by its index
  under both device orders, the NaN fill of a failed slice, the flag's
  error naming the slice, the silence of the solve entries).
- **The ownership witness** (`--features alloc_trace`):
  `rstsr_cuda::buffer::alloc_trace_delta()` is allocations minus drops
  since process start. Read it with the result alive, after one warm-up
  call (the first poison-mode call on a stream creates its `PoisonSlot`):
  0 for a consumed input, 1 for a read-only one — the CPU's cells.
- A contract that touches a default or the matrix axes runs under both
  device orders (`device.set_default_order(RowMajor | ColMajor)`): the
  default triangle is Lower resp. Upper, the matrix axes the last two resp.
  the first two. The builder tests vary each operand's storage order on the
  default device instead.
- Without a GPU (`rstsr_cuda::registry::is_available()` is false) a test
  returns early; CI compiles the targets and does not run them. On
  hardware: `--test-threads=1`.

## 8. Step-by-step: a new routine

1. **Probe first.** A small Rust binary depending on cudarc directly — not
   on rstsr — under the trajectory directory of the task: does the binding
   link on the toolkit in use; what does the routine leave in its buffer
   on failure; is the workspace query a pure host call and what does its
   size depend on; which dtypes are served. Record the results before
   implementing (the precedent: probes P1, P4, P8 in
   `rstsr-improve-trajectory/2026-12-03-cuda-linalg/PROBES.md`).
2. Machine layer: a missing flag conversion goes into `*_wrap::flags`; a
   missing binding in cudarc is a **gap notice** (the FFI crate is not the
   route).
3. The scalar trait and its `#[duplicate_item]` table (§3), in the
   routine's translation file under `driver_impl/`; with it the `_work`
   tier and the driver tier (the seam impl included) — the CPU vendor
   file, tier for tier. A `_work` arm that packs carries the pack bridge
   (`pack_r2c`/`unpack_c2r`, skill `driver-translation-parity` §7), and
   the driver tier's **workspace query sizes the operand the call
   actually receives**: on the row-major arm that is the packed scratch's
   leading dimension (`m.max(1)` resp. `n.max(1)`), not the caller's row
   stride. The query is the one tier the CPU has no counterpart for, so
   nothing else catches a wrong argument: `getrf` and `potrf` both passed
   `lda`, and the tall row-major `getrf` failed its query with
   `CUSOLVER_STATUS_INVALID_VALUE` before computing anything.
4. The builder twin: the CPU builder at the same path under `linalg/`,
   its seam trait above it, the driver line replaced by the seam call, the
   normalized diff (§2).
5. The info contract, if the routine has an `info` (§5).
6. The per-slice reference impl in `ref_impl_blas.rs`, then the entry twin
   in `func_impl/<entry>.rs` — the `LinalgAPI` impl for `DeviceCuda`. The
   stack loop stays the shared `stack.rs` walker; the entry keeps the CPU
   entry's shape.
7. The rows of `linalg/doc.md` and of the crate doc in `lib.rs` (a
   function CUDA does not get is a declared gap there), and the tests (§7).
   When public entry availability or behavior changes, also update the shared
   linalg anchor and its associated argument/result docs under skill
   `api-doc-conventions`; its `references/api-change-routing.md` checklist
   covers the facade, tracking, and conditional book/cheat-sheet surfaces.
   Backend implementation detail stays in the device documentation;
   caller-visible numerical and failure differences remain summarized on the
   shared anchor.
8. Verify:

   ```bash
   RUST_BACKTRACE=1 cargo test -p rstsr-cuda --lib -- --test-threads=1
   RUST_BACKTRACE=1 cargo test -p rstsr-cuda --test entry_linalg_cuda -- --test-threads=1
   RUST_BACKTRACE=1 cargo test -p rstsr-cuda --test entry_develop test_linalg -- --test-threads=1
   RUST_BACKTRACE=1 cargo test -p rstsr-cuda --features alloc_trace --test entry_develop test_linalg -- --test-threads=1
   RUST_BACKTRACE=1 cargo test -p rstsr-cuda --test entry_develop test_path_parity -- --test-threads=1
   RUST_BACKTRACE=1 cargo test -p rstsr-cuda --test entry_develop test_statement_parity -- --test-threads=1
   cargo fmt -p rstsr-cuda -- --check
   cargo clippy -p rstsr-cuda --all-targets --all-features -- -D warnings
   cargo check -p rstsr-cuda --features docs
   ```

   Done when the diff of step 4 is clean and every command above is green
   on hardware.

## 9. Deviations (deliberate — a change is the owner's decision)

- **The entries keep the CPU shape, the per-slice loop included.** A
  CUDA-only loop that hoists the builder's resources out of the loop was
  measured 2.8–3.9× quicker on stacks of small matrices and rejected. A
  faster stack needs a cheaper builder or a new batched entry, never a
  rewritten entry loop.
- No batching in linalg: no `*Batched` / `*StridedBatched` library entry
  (later, and only where it costs no memory: Hermitian and triangular
  presentations by pointer arrays; `potrfBatched` for `cholesky`).
- No `info` read-back by default; the opt-in flag is the CPU behaviour.
- `ConjTrans`: `cho_solve` runs the conjugated step of an off-order
  factor as conj `y`, `Trans`, conj `y` (`trsm_in_place`, the CPU's own
  reference impl, twinned); the `TRSM` builder itself materializes
  `conj(Aᵀ)` for a direct `ConjTrans`, as the CPU builder does. Moving the
  rewrite into the builder would break the twin.
- `schur` and the matrix functions other than
  `matrix_power` (`sqrtm`/`logm`/`funm`/`fractional_matrix_power`) are absent
  on CUDA (declared gaps in the crate doc); there is no CPU-device computation
  or host fallback. The
  remaining entries are translated: `eigh`/`eigvalsh`, `eig`/`eigvals`, the LU family
  (`lu`/`lu_factor`/`lu_solve`/`solve_general`), `cholesky`, `cho_factor`,
  `cho_solve`, `ldl`, `solve_symmetric`, `matrix_power`, `det`/`slogdet`/
  `inv`, `qr`, `svd`/`svdvals`/`pinv`/`matrix_rank`, `lstsq`, and
  `vector_norm`/`matrix_norm`.
- **`lstsq` is a declared composite exception, not a `gelsd` translation.**
  There is no `lapack_lstsq/gelsd.rs` builder, no `driver_impl/lapack/lstsq/gelsd.rs`
  driver and no GELSD argument/`info` route; both files stay in path parity's
  `UNIMPLEMENTED` list with that reason. The entry twin
  (`func_impl/lstsq.rs`) keeps the CPU loop and the shared `GELSD_` argument
  container, then calls `ref_impl_lstsq_f`, which composes the existing thin
  `GESVD` seam with the device matmul for the unscaled normal-range solution
  (`z = Uᴴ b`, `x = V_r (z_r / s_r)`, residual `b - U_n z_n`); the five
  statement-parity exceptions are the rank/residual stack slices (vs host
  offset iterators), `GELSD_` vs the GELSD builder, and the two stack-slice
  writes. The contract, exclusions (no rescaling: overflow/underflow, severe
  ill-conditioning, cancellation-bound residuals; row-major huge-`m` bridge
  limit), cutoff/rank guard, ownership, no-rollback and host-read counts are
  in `linalg/doc.md` (*The `lstsq` composite route*) and ADR-0013's 2026-12-17
  amendment. Validate a change to this route with the shared `func_f64`/
  `func_c64` `lstsq` modules (wired into both CUDA and HIP shared entries), the
  shared `entry_develop/test_linalg_lstsq.rs` (12 default cells plus the
  `alloc_trace` witness, symlinked into HIP), the shared `test_linalg_entries.rs`
  cells, the CUDA-only `test_linalg_lstsq_cuda.rs` large-`m` cell, the CUDA-only
  policy/no-rollback/allocation cells in `test_linalg_policy.rs`, and the
  HIP-owned `test_linalg_lstsq_policy.rs` default/refusal/`Effective`-rescue
  coverage. The deterministic no-rollback failure and policy allocation
  witnesses require CUDA's f64 `Emulated` trigger and stay CUDA-only; the shared
  file includes the discriminating default-`rcond`/truncated-`x` fixture and the
  zero-size/k=0 nonfinite cells.
- **Standard `eig`/`eigvals` are a declared mixed-representation exception.**
  They require CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer at run time and the
  runtime-resolved generic `Xgeev` symbols; the linked `dynamic-linking`
  declarations use the conservative CUDA 12.8+ pin. Real A stays real; the
  vendor writes complex W directly and real pair-packed VR into output
  scratch. An info-guarded device kernel expands VR into complex output
  columns. Complex A uses native complex W/VR, with output-only scratch for
  row-major VR. Nonfinite inputs pass through with `info = 0` in the measured cases and no host
  finite check; the default call adds no host `info` read-back or
  synchronization (CuPy-style), so the poison/raise contract is not an
  end-to-end nonfinite guarantee. This is the exact `geev` exception, not a
  general substitution for other real-output/complex-output routines; left,
  both-sided and generalized forms remain `UnImplemented`.
- The LU family keeps the pivots on the device: `lu_factor`'s public pivots
  are the CPU's `usize` (one `astype` from the seam's `i32`), `lu` writes
  them through `to_perm`, the factor form of `lu_solve` inverts them back to
  the swap sequence with the one-thread `perm_to_ipiv` kernel, and `lu`'s
  `permute_l` is the `lu_pl_into` kernel (the gather is a kernel; the CPU's
  host loop has no twin).
- `det`/`slogdet`/`inv` are the LU family's consumers. Their per-slice value
  is a **device scalar**, never a host one: `slogdet_from_factors` writes
  `sign`/`log|det|`/`det` (the CPU's `sign * exp(logabsdet)`) into 0-d
  tensors, so `det`'s entry writes each value into its slot of the
  batch-shaped output (no restaging, no copy). They factor with
  `GETRF::run()` (`AnyNonzero`), so a singular slice fails as on the CPU —
  unlike the `lu` family, which uses `run_with_info` (`NegativeOnly`).
- **The eigensolvers' driver names are the bound routines' set.** `eigh`
  takes the CPU's defaults, `"evd"` (standard form) and `"gvd"`
  (generalized); `"ev"`/`"gv"` are refused with `InvalidValue` because
  plain `syev`/`sygv` are not bound, and so is any other name. There is no
  device-only driver clause: every accepted name maps to a device routine
  (the Jacobi drivers `"evj"`/`"gvj"` are not translated).
- **The eigensolver reference impl splits by routine.** The CPU's one
  `ref_impl_eigh_simple_f` is generic over the driver API and carries both
  driver arms; the device drivers are bound to one routine's scalar each,
  so the device has `ref_impl_eigh_simple_f` (the `syevd` scalar),
  `ref_impl_eigh_generalized_f` (the `sygvd` scalar) and the `b`-dispatching
  `ref_impl_eigh_f` the entries call. A `b` passed to the standard half or
  missing from the generalized one is `InvalidValue` (the split's guard),
  and a subset request stays `UnImplemented`, as the CPU refuses it.
- No TF32 and no f64-emulation opt-in is offered: f64 emulation engages
  only through the `X` API with an EAGER strategy, at about 5 % on
  `potrf` n = 4096.
- `tril`/`triu` write zeros only: one contiguous run per line for a
  unit-stride matrix, per-element writes otherwise.
