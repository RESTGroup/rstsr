---
name: driver-translation-parity
description: The mechanical translation rule from a CPU BLAS device crate to a device backend (rstsr-cuda first) - same tree, same tiers, same control flow, a closed substitution table plus declared exceptions; how to translate driver_impl/lapack, driver_impl/cblas and the linalg builders of rstsr-blas-traits line for line onto cuSOLVER/cuBLAS, what the device forces to differ (info on device, operands as tensors, the query entry) and how each difference is written down - mechanical in text, point-to-point in functionality, with the seam absorbing per-dtype API drift (syevd/heevd) and improvements landing as named exception commits; the path-parity test that keeps the two trees locked. Use when translating a BLAS/LAPACK routine onto a device backend, when reviewing such a translation for parity, or when the CPU tree changes and the device twin must follow.
metadata:
  type: project
---

# Driver Translation Parity (CPU → device backend)

The rule that governs how a BLAS/LAPACK routine of `rstsr-blas-traits` is
carried onto a device backend. It is **stricter than parity**: parity says
the results agree, the rule says the *text* agrees except where a closed
table — or a declared exception (§1) — says it may not. The CPU recipe is skill `lapacke-translation` (ADRs
0009 and 0010); this skill adds the device side and changes nothing on the
CPU's.

> **Status: installed in `rstsr-agents` (`skills/driver-translation-parity`)
> on 2026-12-07, after the owner ruled all five open points (§10).** It
> is grounded in four routines translated on `rstsr-cuda` (`trsm`,
> `potrf`, `syevd`, `sygvd`) and in three probes (the trajectory's
> P9–P11); the §8 walk against a routine not used to write it was done on
> `gesvd` and `getrf` (CPU side, 2026-12-06), which exposed rows P′, N and
> I′. **R1/R2 hold for `trsm`, `potrf`, `syevd` and `sygvd` since the
> 2026-12-07 retrofit** (rstsr branch `261203/cuda-linalg-w1`): the four
> builders keep only the builder struct and the seam trait, and each
> translation lives at the §2 path with the FFI entry, the `_work` tier
> and the seam impl. The §9 path test is
> `rstsr-cuda/tests/entry_develop/test_path_parity.rs`.

> **Gap-notice rule (mandatory, inherited):** if a routine hits a situation
> this recipe does not cover, **stop and report** — the rule's table is
> closed; a new row is a decision, not a convenience.

## 1. What "mechanical" means here

Four rules, in decreasing strength. A translation is done when all four
hold and the path-parity test (§9) passes.

- **R1 — Same tree.** Every path under the CPU's
  `rstsr-blas-traits/{src/<builder dirs>, driver_impl/}` has a path under
  `rstsr-cuda/src/` with the same name, or with an `x` prefix on the file
  stem when that file calls the library's generic 64-bit entry
  (`xpotrf.rs` calls `cusolverDnXpotrf`, `xsytrf.rs` the generic
  `cusolverDnXsytrf`, while `sytrf.rs` keeps the legacy typed call, the seam
  impl and the dispatch). Every `mod.rs` lists its modules in the
  same order with the same `pub`/`pub(crate)` visibility. (The CPU vendor
  crates reach the shared tree through symlinks; the device crate owns its
  copy of the tree — §3.)
- **R2 — Same tiers, same order.** A translation file holds, in this
  order: the FFI entry (the device library's typed call, the twin of
  `lapack_ffi::lapack::func_`), the `_work` thunk with the layout branch,
  the driver-tier impl. A builder file holds the builder struct, the
  driver **seam trait**, and nothing else. No tier of a translation lives
  in a builder file.
- **R3 — Same control flow, statement for statement.** The statements of
  the CPU `_work` arm appear in the device `_work` arm in the same order,
  each carrying the CPU's comment (the CPU comments are part of the text:
  "Check leading dimension(s); Fortran (reference-LAPACK) argument
  indices", "Allocate memory for temporary array(s)", "Transpose input
  matrices", "Call LAPACK function and adjust info", "Transpose output
  matrices"). The builder's `internal_run` is the CPU builder's body.
- **R4 — Differences only from the table or a declared exception.**
  Every token that differs from the CPU text must be an instance of a row
  of §5 or of an exception declared as such (§1 "Exceptions"). No
  undeclared difference exists. If a translation needs one the table
  lacks, that is a gap notice (above), not an edit.

A reviewer checks R3–R4 by placing the two `_work` arms side by side:
lines pair up one to one, and each unpaired token names its row.

**Mechanical is the method; point-to-point functionality is the goal**
(the owner, 2026-12-07). The rule makes the *text* mechanical where the
two libraries' calls correspond, not where they cannot: cuSOLVER names
the complex routine `heevd` (`cusolverDnCheevd`/`Zheevd`) while the real
ones are `syevd`, and the complex variants carry a real workspace the
real ones do not — LAPACK's `zheevd` is `dsyevd` plus `RWORK`/`LRWORK`,
and cuSOLVER's complex variants differ similarly (the `X` API differs
again). Those drifts are absorbed **at the seam**, which is why it takes
tensors (OP-1, shape A): the seam's per-dtype scalar impls may differ in
what they call and what they allocate, while the builder above them and
the table's rows stay one shape. A difference beyond that — a genuine
API-shape mismatch, not a rename — is a declared exception (§1) or a new
row by the owner's decision, never an improvisation. The rule's closure
is on undeclared differences, not on the libraries being identical.

**Exceptions (the owner, 2026-12-07).** The mechanical translation is the
baseline: the first version is the CPU text under the table, and it must
compile, pass, and be reviewed as a twin. A divergence is then a *separate
patch commit*, one per exception, named in the commit subject and in the
file's own doc note — never folded silently into the twin. Two families
are expected: (a) an *improvement* on top of a working twin — the candidate
is the `potrf`/`trsm`-family builder flip (the translation twins the CPU's
flip; the exception would be a device-side variant, and `trsm`'s builder is
already the CPU text, so it needs none); (b) *device-only additions* with
no CPU counterpart — the batched (`syevjBatched`, a batched `potrf`/`trsm`)
and Jacobi (`syevj`) special drivers. An addition is declared as an
addition with its own tests and doc note, not written as a row of the
translation. Every exception patch states what differs, why, and the
measurement (or the missing routine) that justifies it.

## 2. The CPU tree, the device tree

```
rstsr-blas-traits/                         rstsr-cuda/src/
├── src/                                   ├── linalg/            ← the builders (CPU: src/)
│   ├── blas3/trsm.rs       builder+seam   │   ├── blas3/trsm.rs        builder+seam
│   ├── lapack_solve/potrf.rs              │   ├── lapack_solve/potrf.rs
│   ├── lapack_eigh/{syevd,sygvd}.rs       │   ├── lapack_eigh/{syevd,sygvd}.rs
│   ├── trait_def.rs        driver lists   │   └── (no twin: one device, no lists — row S)
│   └── util/{util_error,util_layout,..}   │   └── util/                 (§5 row U)
├── driver_impl/                           ├── driver_impl/
│   ├── cblas/blas3/trsm.rs                │   ├── mod.rs                the device's own (`pub`)
│   └── lapack/{solve/potrf, eigh/syevd..} │   ├── cublas/blas3/trsm.rs  ← cblas/ → cublas/
│                                          │   └── cusolver/{solve/potrf, eigh/syevd..}
└── (rstsr-native-impl/cpu_serial/         └── kernels/transpose.rs      ← the orderchange kernels
     transpose.rs: orderchange_out_*)
```

The device `driver_impl/` tree is `pub`: its scalar traits and `_work`
tiers are reached from the `linalg` builders and reference impls, and a
`pub(crate)` tree would trip `private_bounds` on their public signatures.

Decisions the tree encodes:

- **Builders under `linalg/`, not `src/`.** The CPU's `src/` *is* its
  linalg tier; the device crate has other things in `src/`, so the tier
  gets the directory the crate already uses for it. The *relative* paths
  (`blas3/trsm.rs`, `lapack_eigh/syevd.rs`) are identical, which is what
  R1 checks. The translations keep the CPU's `driver_impl/` root, so R1's
  two roots are `linalg/` ↔ `src/` and `driver_impl/` ↔ `driver_impl/`.
- **`driver_impl/cblas/` → `driver_impl/cublas/`, `driver_impl/lapack/`
  → `driver_impl/cusolver/`.** One row of §5 (row T); the sub-trees
  (`blas3/trsm.rs`, `eigh/syevd.rs`, `solve/potrf.rs`) keep their names.
- **No `lapacke/` arm.** The CPU keeps two mutually exclusive translation
  trees (`lapack`, the raw Fortran, and `lapacke`, the passthrough) because
  some vendors ship LAPACKE and some do not. cuSOLVER/cuBLAS have no
  LAPACKE tier: there is one translation, and `driver_impl/mod.rs` has no
  `cfg(feature = "lapacke")`. (Recorded as a table row so that its
  absence is a decision, not an omission.)
- **The orderchange kernels have a home.** The CPU bridge copies are
  `rstsr_native_impl::orderchange_out_{r2c,c2r}_ix2_cpu_serial`; the
  device's are `kernels/transpose.rs::relayout2d` (row K). They are the
  same primitive in the two memory models — §4.

## 3. Device-tree ownership and CUDA/HIP sharing

The CPU builders are **shared**: `DeviceBLAS` is one type, the vendor libraries
differ behind `lapack_ffi`, and every CPU vendor crate symlinks the same
`driver_impl/`. CPU-to-CUDA cannot share that tree: `BlasDriverBaseAPI<T>` pins
`Raw = Vec<T>`, which `DeviceCuda` cannot implement. The CUDA crate therefore
**carries its own copy of every builder file**, line for line, and redeclares
the seam trait beside it (row S). This remains the R1-R2 translation boundary.
The `Raw`-generic alternative (option C of OP-1) stays rejected because it
would force signatures to agree across libraries whose APIs genuinely differ.

CUDA-to-HIP is a different boundary, settled by ADR-0018 on 2026-12-15. Where
sound, `rstsr-hip` symlinks the CUDA implementation instead of making a fresh
translation file pair. The same builder and seam definitions serve both crates;
HIP is not thereby declared a textual CPU translation. Backend differences use
small `cfg(rstsr_hip)` arms at the lowest seam, with an explicit HIP mapping or
refusal. A file dominated by backend control flow becomes a documented real-
file exception rather than accumulating cfg branches.

The seam's shape is unchanged: the capability stays on the scalar trait, the
builder bounds its device by the seam, and the builder names no library atom.
There is one implementor per compiled backend, not a new device abstraction or
a second driver registry.

## 4. The memory model, stated once

Every difference the device forces comes from one fact: **the device's
memory is not the host's.** Three consequences, each one table row:

1. `info` is written by the library into **device** memory. The host
   cannot read or write it without a transfer (row I).
2. The operands' buffers carry an **allocation stream**; a raw pointer
   does not. The bridge copies need it for their ordering guards (row P).
3. The bridge copy is a **kernel launch**, not a host loop (row K).

Everything else — the layout branch, the scratch's leading dimension, the
`uplo` passed as given, the write-back only on a successful `info`, the
`MAX(1, ·)` clamps, the two-statement driver tier — is identical because
none of it touches memory directly. Two rows are about *shape*, not
memory, and were added from the `gesvd` walk: non-square operands (N) and
optional outputs (P′).

## 5. The substitution table (closed)

| row | CPU text | Device text | why / note |
|---|---|---|---|
| **T** | `driver_impl/cblas/`, `driver_impl/lapack/` | `driver_impl/cublas/`, `driver_impl/cusolver/` | the library's name; sub-paths unchanged |
| **F** | `lapack_ffi::lapack::func_(..)` inside a `duplicate_item` block | `T::syevd(handle, ..)` on the scalar trait `CusolverSyevdScalar` (one `duplicate_item` impl for the four dtypes, placed at the top of the translation file) | the typed FFI entry; the trait carries the routine's library functions only |
| **J** | the flag characters at the FFI: `&jobz`, `&uplo`, `&itype` (a `char` / `i32` pointer) | `jobz: char`, `itype: i32` passed by value and converted to the library's enum in the scalar impl (`cusolver_wrap::flags::jobz`/`itype`); an unlisted character or integer is `InvalidValue` | the FFI takes enums, not bytes; the conversion is a free function because both types are foreign (§2 house rules) |
| **R** | a real output of a complex routine: `T::Real: BlasReal` (the CPU `BlasFloat` projection) | the same projection through `CudaBlasFloat`'s `BlasFloat` supertrait, spelled `T::Real` where the scalar bound is present and `<T as num::complex::ComplexFloat>::Real` where it is not (a helper with no scalar bound — the eigensolvers' output alias); the routine trait pins `Real: CudaDType` for the real buffers | one projection, two spellings; no new trait. The eigenvalues (`w`, `n` reals) allocate as `T::Real`, the FFI takes `*mut T::Real` / the library's real pointer |
| **D** | `impl SYEVDDriverAPI<T> for DeviceBLAS` in the CPU translation file | `impl CusolverSyevdDriverAPI<T> for DeviceCuda` in the device translation file | the seam is redeclared beside the builder (row S) and implemented in the translation (R2); the implementing type is the device |
| **S** | `pub trait SYEVDDriverAPI<T>` in `src/lapack_eigh/syevd.rs`, listed in `LapackDriverAPI` | `pub trait CusolverSyevdDriverAPI<T>` in `linalg/lapack_eigh/syevd.rs`; **not listed anywhere** | same name + `Cusolver`/`Cublas` prefix. The CPU's `trait_def.rs` list has no device twin: there is one device type, so the builder bounds its own seam (`DeviceCuda: CusolverSyevdDriverAPI<T>`) and a list would be a second registry of the same fact |
| **P** | `a: *mut T, lda: usize` (and `b`, `c`, ..) | `a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>` — `lda` derived inside through `testify_ld`/`ld` | §4(2); the builder's `overwritable_convert` result is passed as is. **The one signature change.** A `*mut T` seam is possible only by dropping the ordering guards; see §10. Many seams now also carry `lda`/`ldb` (`getrf`, `getri`, `gesv`, `sytrf`, `sysv`, `geqrf`, `orgqr`) because the builder's layout branch needs the caller's leading dimension; the CPU builder's `testify_ld(layout_order)` line stays in the device builder |
| **P′** | `u: *mut T, ldu: usize` with `null_mut()` when the job produces nothing (`gesvd`'s `u_f.as_mut().map_or(null_mut, ..)`) | `u: Option<&mut TensorMutable<'_, T, DeviceCuda, Ix2>>` | the optional output of a job-flag routine: `None` is the CPU's null pointer; the thunk skips the output's scratch and write-back under `if let Some(u)` where the CPU has `if !u.is_null()` / `jobu != 'N'` |
| **N** | a non-square operand: `lda_t = m.max(1)`, `ldu_t = nrows_u.max(1)`, `Layout::new_unchecked([m, n], [lda, 1], 0)` | `pack_r2c`/`unpack_c2r` with the operand's `[nrow, ncol]` and `ld_t = nrow.max(1)`; the bridge serves rectangular operands (`getrf`, `geqrf`, `gesvd`) | the scratch is the operand **relaid out**, `[nrow, ncol]` column-major; the square-only first draft was generalised |
| **I′** | `if *info != 0 { return *info; }` — or, for a routine whose `info > 0` is a valid result, `if *info < 0 { return *info; }` (`getrf`: the factors are handed out by `lu`) | the write-back guard is the routine's `InfoSlot` with its `InfoRule`: `unpack_c2r(.., info)` hands `Some(info.buf())` and the rule to the kernel, which returns early when the rule calls the slot a failure (`AnyNonzero`, or `NegativeOnly`). The `ldl`/`lu` family uses `NegativeOnly`; the rule is carried as a parameter of row I rather than a second mechanism | the skill's §3 exception |
| **I** | `info: *mut blas_int` / `return blas_int`; `*info = -5`; `if *info != 0 { return *info; }` | `info: &InfoSlot`; a host-side check `rstsr_assert!(..)` raising `InvalidLayout`/`MemoryError`; the write-back kernel takes `Some(info.buf())` and returns early on a nonzero slot | §4(1). **Never write the slot from the host** (an illegal access — P10). The CPU's integer codes are a `blas_int` convention; a `Result`-returning tier reports with `Err`, and `map_lapack_info`'s mapping is reached directly |
| **K** | `orderchange_out_r2c_ix2_cpu_serial(&mut a_t, &la_t, a_slice, &la)` / `orderchange_out_c2r_ix2_cpu_serial(a_slice, &la, &a_t, &la_t)` | `pack_r2c(device, order, a.view_mut(), "A")` → `Packed` / `unpack_c2r(device, order, &packed, a.view_mut(), "A", guard)` | the same primitive: a **relayout** of the same logical matrix (not a transpose — P9). The `Packed` is the CPU's `a_t` + `lda_t` + the borrowed-or-owned pointer, in one value. **Every** bridged write-back — the input's and each output's (`gesvd`: `a`, `u`, `vt`) — carries the same guard, as the CPU's single `return` precedes them all |
| **A** | `uninitialized_vec(lda_t * n.max(1))`, `Err(_) => return -1011` | `CudaBuffer::<T>::new_f(device.stream(), lda_t * n.max(1))?` | the scratch; a failed allocation is `-1011` on the CPU, `MemoryError` here (row I) |
| **Q** | the query short-circuit inside `_work`: `if lwork == -1 { func_(.., a, lda_t, ..); return *info; }` | `T::syevd_buffer_size(handle, .., lda_query, .., &mut lwork)?` in the driver tier; **the query sizes the operand the paired call receives**: `lda_query = n.max(1)` (square) resp. `m.max(1)` (rectangular) on the row-major arm — the packed scratch's leading dimension — and the caller's `lda` on the column-major arm | cuSOLVER has a separate query entry, and the CPU's short-circuit has no workspace to size: **this tier has no CPU twin, so nothing in the translation flags a wrong argument**. It happened twice (`getrf`, `potrf` passed the caller's ld): for a tall row-major operand the caller's ld is smaller than the packed scratch's `m`, and `cusolverDnXgetrf_bufferSize` rejected the query itself (`CUSOLVER_STATUS_INVALID_VALUE`) before computing anything |
| **W** | `lwork_from_query(work_query)`, `liwork_from_query(..)`, `MAX(1, ·)` | `usize::try_from(lwork_i32)?` at the FFI boundary; `.max(1)` | the hardening, same clamps; the `nextafter` guard is not needed (the query returns an `i32`, not an `f32` mantissa) |
| **H** | — (the handle is the vendor library) | `device.stream().cusolver()` / `.cublas()`, `ok_or_else(.. UnImplemented ..)?` | the library's context, per stream; looked up in the tier, never stored |
| **M** | `map_lapack_info(info, "Lapack SYEVD")?` in the builder | `info.report(&device, a.view())?;` per output, after the driver call; the report is rank-generic (`TensorView<D>`) | the builder's info mapping; `InfoSlot::new_f(stream, "Lapack SYEVD")` is created before the call. Two outputs report twice — `eigh`: the 2-D eigenvector matrix and the 1-D `w`; a consumed scratch (`sygvd`'s `b`) is not reported |
| **X** | `rstsr_assert_eq!(n, m, InvalidLayout)?` etc. | identical | no row: the builder's checks are the same text |
| **U** | `util_error::{lwork_from_query,..}`, `util_tensor::overwritable_convert` | `rstsr_core`'s `overwritable_convert` / `get_output_order` are used as is; `util/` holds only `nan_words` | nothing to twin where the CPU helper moved into `rstsr-core` |
| **L** | `#[cfg(feature = "lapacke")] pub mod lapacke;` | absent | no LAPACKE tier on the device library |

Reading the table: a `_work` arm on the device is the CPU arm with rows
F, I, K, A, P applied and **nothing else**. A builder is the CPU builder
with rows M and (for the driver call) P applied.

Row Q has a pointer half as well: the generic `X` entries' row-major arm
queries with null, not the caller's address or the packed scratch. The
`*_bufferSize` size follows the shape and leading dimension; the caller
pointer, an odd offset and null return the same size, which the unit test
in `cusolver_wrap/x_routine.rs` pins.

## 6. The shape, worked: `syevd`

The CPU translation arm (`rstsr-blas-traits/driver_impl/lapack/eigh/syevd.rs`,
real dtype), abbreviated to its statements, paired with the device arm
the rule produces (`rstsr-cuda/src/driver_impl/cusolver/eigh/syevd.rs`):

```
CPU                                            device (rows)
-------------------------------------------    -------------------------------------------
match order {                                  match order {
ColMajor => {                                  ColMajor => {
  func_(&jobz, &uplo, &n, a, &lda, w,            T::syevd(handle, jobz, uplo, n, a_ptr, lda, w,   (F,P)
         work, &lwork, iwork, &liwork, info)              ws, lwork, info.device_ptr())?
  *info                                        },                                            (I)
},                                             },
RowMajor => {                                  RowMajor => {
  let lda_t = n.max(1);                           let lda_t = n.max(1);
  // Check leading dimension(s); ..               // Check leading dimension(s); ..
  if lda < n { *info = -5; return *info; }        rstsr_assert!(lda >= n, InvalidLayout, ..)?;    (I)
  // Query optimal working array(s) size if       (the query lives in the driver tier — row Q)
  // requested
  if lwork == -1 || liwork == -1 { .. }
  // Allocate memory for temporary array(s)       // Allocate memory for temporary array(s)
  let mut a_t = match uninitialized_vec(..)       let mut packed = pack_r2c(device, order,         (K,A)
    { Ok(a_t) => a_t, Err(_) => return -1011 };     a.view_mut(), "A")?;
  let a_slice = from_raw_parts_mut(a, n * lda);    // (the scratch's layout is the Packed's)
  let la = Layout::new_unchecked(..); let la_t = ..
  // Transpose input matrices                    // Transpose input matrices
  orderchange_out_r2c_ix2_cpu_serial(&mut a_t,     //   (done by pack_r2c above)
    &la_t, a_slice, &la)  →  -1011 on Err
  // Call LAPACK function and adjust info         // Call LAPACK function and adjust info
  func_(&jobz, &uplo, &n, a_t.as_mut_ptr(),        T::syevd(handle, jobz, uplo, n, packed.ptr(),  (F)
         &lda_t, w, work, .., info);                      packed.ld(), w, ws, lwork,
  if *info != 0 { return *info; }                       info.device_ptr())?;
                                                 //   (the `info` check is the write-back's: row I)
  // Transpose output matrices                   // Transpose output matrices
  orderchange_out_c2r_ix2_cpu_serial(a_slice,      unpack_c2r(device, order, &packed,            (K,I)
    &la, &a_t, &la_t)  →  -1011 on Err               a.view_mut(), "A", info)?;
  *info                                          Ok(())
},                                             },
}                                              }
```

Two statements move rather than pair, and the table says so: the query
short-circuit (row Q — it becomes the driver tier's `bufferSize` call) and
the `if *info != 0` before the write-back (row I — it becomes the kernel's
early return). Both are **in the arm's text as comments** at the position
the CPU has them, so a reader pairing lines finds them.

The driver tier pairs statement for statement:

```
// double query: lwork and liwork in one call      // Query optimal working array(s) size — no packing
let info_query = fn_work(.., -1, .., -1, ..);      let mut lwork = 0;
if info_query != 0 { return info_query; }          T::syevd_buffer_size(handle, .., n.max(1), ..)?;
let Some(lwork) = lwork_from_query(..) else {      let lwork = lwork.max(1);                      (W)
  return -1010;                                   };
let mut work = match uninitialized_vec(lwork)      let mut workspace = CudaBuffer::new_f(stream,  (A)
  { Ok(w) => w, Err(_) => return -1010 };             lwork)?;
// call LAPACK routine                            // call the routine
fn_work(order, .., work.as_mut_ptr(), lwork,       syevd_work(device, order, .., a, w,
  iwork.as_mut_ptr(), liwork, &mut info)                workspace.device_ptr_mut(), lwork, info)?
```

The builder (`linalg/lapack_eigh/syevd.rs`) is the CPU builder's body with
two lines changed: the driver call (`driver_syevd(&device, order, jobz,
uplo, n, &mut a, ptr_w, &info)?`, rows P, D) and the info mapping
(`info.report(..)` per output, row M). The seam trait sits above it with
the CPU trait's doc comment.

## 7. Routines whose builder flips (potrf, trsm)

The CPU **builders** of `potrf` and `trsm` pass `(ColMajor, uplo.flip())`
(or `side.flip()`) to the driver and never enter the translation's
`RowMajor` arm (skill `lapacke-translation` §2b: a one-triangle result
needs no bridge). Under this rule:

- the **builder** twins that line for line — `let uplo_call = match
  layout_order { ColMajor => uplo, RowMajor => uplo.flip() }` is the same
  text on the device; the call is `driver_potrf(&device, ColMajor,
  uplo_call, n, &mut a, &info)?`;
- the **translation** still carries the full two-branch `_work`, because
  the CPU file does. The builder never packs `potrf`: it passes
  `ColMajor`, so the `RowMajor` arm's pack bridge is never entered from
  the builder. That arm is reachable only by a direct call; it was probed
  on both sides (P11): the CPU arm reconstructs `A`
  to 8.9e-16, and the device arm through the pack bridge passes every
  `potrf` cell. **Do not special-case it.** (P9's "trap 3" that the bridge
  corrupts `potrf` was an artifact of a transposing kernel since replaced
  by the relayout; the probe that settled it is P11.)

`trsm`'s translation is the one-branch file the CPU has (cblas takes
row-major natively; no `_work` tier, no layout branch) — twinned as is.

### The driver-name refusals (eigensolvers and `svd`)

The CPU `eigh` entry accepts `"ev"`/`"evd"` for the standard form and
`"gv"`/`"gvd"` for the generalized, and refuses any other name; the device
binds `syevd`/`sygvd` only, so it accepts `"evd"`/`"gvd"` and refuses
`"ev"`, `"gv"` and every other name with `InvalidValue`. The CPU `svd`
accepts `"gesdd"`/`"gesvd"`; the device accepts only `"gesvd"` and refuses
`"gesdd"` with `UnImplemented` — cuSOLVER has no divide-and-conquer SVD, so
that refusal is a declared absence (nothing to bind later), not a pending
translation. The available drivers are the bound ones. **No device-only
driver clause**: the rule adds no escape hatch for a CPU driver name that
would map to a different device routine — no translated routine needs one
here (the Jacobi `"evj"`/`"gvj"` drivers are not translated), and if one
ever appears it is a gap notice for the owner, not a row of §5.

### The eigensolver reference impl splits by routine

The CPU's `ref_impl_eigh_simple_f` is generic over `LapackDriverAPI<T>`
and holds both driver arms; the device driver tiers are bound to one
routine's scalar each (row F), so the device twin of that one function is
two — `ref_impl_eigh_simple_f` on the `syevd` scalar and
`ref_impl_eigh_generalized_f` on the `sygvd` scalar — plus the
`b`-dispatching `ref_impl_eigh_f` for the argument forms, whose split is
the guard: a `b` in the standard half or missing from the generalized one
is `InvalidValue`, so neither half can silently discard the other
problem. This is the rule's first **function-level** split: R1–R2 pair
files, this one splits inside a file pair; both halves carry the CPU
function's doc comment and the dispatcher carries the CPU entry's
`if b.is_some()` branch text.

## 8. Procedure: translating a routine (or auditing one)

1. **Read the three CPU files**: the builder (`rstsr-blas-traits/src/
   <family>/<routine>.rs`), the translation (`driver_impl/{lapack,cblas}/
   ..`), and the seam's line in `trait_def.rs`. Skim
   `driver_impl/lapacke/` only to know it has no device twin (row L).
2. **Check §5 covers every token.** Walk the CPU `_work` arm line by line
   and name the row for each differing token *before writing*. A token
   with no row → gap notice, stop.
3. **Write the translation file** at the §2 path: FFI scalar trait (row
   F) → `_work` (rows K, A, I, P) → driver tier (rows Q, W, A) → the seam
   impl (row D). Keep the CPU comments in place (R3).
4. **Write the builder file** at the §2 path: seam trait (row S) → the
   CPU builder's body (rows M, P) → the CPU tests' twins in the entry
   binary (skill `test-device`).
5. **Nothing to register.** The device has no `trait_def.rs`: the
   builder bounds its own seam (row S), and the impl in the translation
   file satisfies it.
6. **Side-by-side review**: `diff <(sed -n '/RowMajor =>/,/^}/p' cpu)`
   against the device arm; every hunk names its row or it is a defect.
7. **Synchronize caller-facing documentation** when entry availability or
   behavior changes. Follow skill `api-doc-conventions` and its
   `references/api-change-routing.md`; backend implementation detail stays in
   the device documentation, while the shared anchor owns concise caller-visible
   availability, numerical, and failure differences.
8. **Run the path and statement parity tests** (§9) and the gates:
   `entry_develop`, `entry_linalg_cuda` (the shared fingerprints), the
   allocation witnesses, clippy `-D warnings`, rustfmt, rustdoc.
9. **Mutation-check every new witness** (P10): disable the line it pins
   and confirm the test fails. A witness that passes with the fix removed
   is documentation, not a test.

## 9. The path-parity test (keeps R1 true over time)

The rule is only "mechanical" if a drift on the CPU side fails the device
build. A test, in `rstsr-cuda`
(`tests/entry_develop/test_path_parity.rs`, pure file walk, no GPU), reads
the workspace-relative tree `rstsr-blas-traits/src/{blas2,blas3,lapack_*}/`
and `rstsr-blas-traits/driver_impl/{cblas,lapack}/` (symlinks resolved for
the vendor crates; for `rstsr-cuda` the source is the sibling path
`../../rstsr-blas-traits`), and for every `*.rs` with a builder or a
translation asserts the §2-mapped path exists under `rstsr-cuda/src/`, or its
`x`-prefixed variant (R1). The prefix maps back to the CPU name when the walk
is reversed, so `xsytrs.rs` — which has no CPU source — is a declared
`DEVICE_ONLY` row rather than an orphan.

The test's lists are reviewed state:

- `UNIMPLEMENTED` — routines the device library does not provide, or does
  not yet translate, each with its reason (cuSOLVER has no plain `syev`
  binding; `schur` remains general-class **gap notice**: implementable, not
  translated; `getrf`, `geqrf` and `gesvd` are translated). The two GELSD
  files (`src/lapack_lstsq/gelsd.rs`, `driver_impl/lapack/lstsq/gelsd.rs`)
  also remain listed, but as a **declared composite exception**: the device
  `lstsq` entry is composed from the thin `gesvd` driver and matmul with the
  shared `GELSD_` argument container, so no GELSD builder or driver is
  translated (see the entry's row in `PAIRS` and its five declared statement
  exceptions; ADR-0013, 2026-12-17 amendment). `lstsq` is no longer in
  `ENTRY_UNIMPLEMENTED`;

**Declared `geev` exception:** standard `eig`/`eigvals` now exist through
the runtime-resolved generic `Xgeev` route (CUDA 12.6 Update 2, cuSOLVER
11.7, or newer; the linked `dynamic-linking` declarations use the conservative
CUDA 12.8+ pin). Real A remains real, complex W is written directly by the
vendor, and real pair-packed VR is expanded into complex columns by an
info-guarded device kernel. Complex row-major VR is output-only scratch. This
exact real-A/complex-W/real-paired-VR exception does not generalize to other
routines; left, both-sided and generalized forms remain `UnImplemented`.
- `EXPRESSED_ELSEWHERE` — a CPU row served by another device tier, with
  that tier's file: the cblas GEMM rows are the matmul tier's
  (`src/matmul/drivers/cublas.rs`), which predates this tree.

A listed path that gains a twin fails the test, as does a path listed
twice or an entry without a reason; the second test walks the device roots
back and fails an orphan translation. Adding a routine to the CPU tree
without a device twin or a declared entry fails here, not in a reader's
memory.

The linalg entries are matched the same way, in the same file:
`rstsr-linalg-traits/src/blas_impl/<name>.rs` against
`src/linalg/func_impl/<name>.rs`, with `ENTRY_UNIMPLEMENTED` as the
reviewed list (and no duplicate rows either). A device entry without a CPU
source is an orphan and fails.

**Statement parity.** `tests/entry_develop/test_statement_parity.rs`
compares the public bodies of every entry and builder twin after a
declared normalization — §5's rows in executable form (`DeviceCuda` →
`DeviceBLAS`, `CudaBuffer<T>` → `Vec<T>`, the poison wrapper, the
CPU-only driver bounds) — and fails on any unlisted difference, and on an
exception row that no longer matches either side. An exception names the
§5 row and why the device cannot carry the CPU's statement. The
translation files are out of scope: the CPU carries one arm per dtype
where the device carries one generic body (rows F and R2), so their parity
is §6's side-by-side review.

## 10. Open points (the owner's rulings)

**Settled by the owner, 2026-12-07** — these are binding on the installed
skill:

- **OP-2 — the builder flips and the device-only drivers are the
  *exception* mechanism** ("first make mechanical translation, then patch
  commits that serve as exception and note them explicitly"). The twin is
  written first and must work; the candidate exceptions are the
  `potrf`/`trsm` builder flip (note: `trsm`'s builder already twins the
  CPU's flip, so it needs no exception) and the batched / Jacobi special
  drivers that the GPU has and the CPU does not (those are additions, not
  translation rows). See §1 "Exceptions".
- **OP-3 — the cost is paid** ("paying it"). The row-major bridge's `n²`
  scratch and two launches are accepted as the price of the CPU text;
  removing the pay is an explicit deviation from the mechanical
  translation — an exception patch, named as such, with the measurement.
- **OP-4 — shared test bodies are preferred**; if the shared body hits a
  problem, the maintainer is asked — the body is not forked per device
  silently.
- **OP-5 — the scope includes HIP sharing.** The original 2026-12-07 ruling was
  CUDA-first and expected HIP to be a fresh translation file pair. **Amended
  2026-12-15 by ADR-0018:** HIP uses relative symlinks to the CUDA
  implementation where sound, with small `cfg(rstsr_hip)` exceptions at the
  lowest seam. Rows F and H, literal symbols and signatures, and the kernel
  target remain vendor-specific and require an explicit mapping or refusal. A
  file dominated by backend control flow becomes a documented real-file
  exception. Option C of OP-1 is not revived, and R1-R4 continue to govern the
  CPU-to-CUDA translation rather than asserting CPU-to-HIP textual parity.

**OP-1 — settled: shape A, the tensor operand** (the owner, 2026-12-07).
`a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>` at the seam, `lda`
derived and checked inside, 1-D outputs like `w` staying raw pointers; the
row-major bridge keeps the view (`pack_r2c`/`unpack_c2r`), the ordering
guard stays in the seam where the layout is known, and the `&mut` carries
the write-back ownership. The cost is row P's one signature line per
matrix operand — a declared difference, which is the point: the seam is
where the two libraries' drifts are absorbed (see §1's goal paragraph).

- **B (the full CPU signature, `*mut T, lda: usize`) — rejected.** It
  twinned the line but moved the ordering guard to every call site that
  builds the raw parts, and the packing/write-back would reconstruct
  views from raw parts: the shape in which §11's trap 1 was written.
- **C (a `Raw`-generic CPU seam) — rejected.** It would make the seams
  literally identical, but it would force the seam signatures to agree
  across two libraries whose eigensolver APIs genuinely differ — cuSOLVER
  `syevd`/`heevd`, the complex variants' real workspaces, the `X` API
  against LAPACK's `dsyevd`/`zheevd` — so the "uniform" seam would buy
  text parity by hiding exactly the drift it cannot represent. "This
  mechanical translation does not mean everything to be mechanical, but
  should be functionality point-to-point" (the owner). The duplication in
  §3 is the CPU-to-CUDA price; CUDA-to-HIP sharing follows OP-5 as amended
  by ADR-0018.

## 11. Traps this rule exists to prevent (each one happened)

1. **A transposing kernel where a relayout is needed** — the bridge is a
   layout change of the same matrix; a transpose passes a symmetric
   round-trip test and returns `Vᵀ` (P9).
2. **Writing the `info` slot from the host** — the CPU thunk's `*info = -5`
   transcribed as `info.device_ptr().write(-5)`; illegal, unreachable
   from the builder's callers, green suite (P10).
3. **A witness that cannot fail** — `sygvd` fails on `b` before touching
   `a`'s scratch, so "the operand is untouched" holds with or without the
   guard; the guard's test is the kernel's (P10).
4. **Tiers in the builder file, no seam** — the first "explicit parity"
   attempt put `_work` beside the builder and dropped the trait; the tree
   did not pair (this skill's R1–R2).
5. **Concluding from a broken kernel** — "the bridge corrupts `potrf`"
   was measured with trap 1's kernel; re-probed, the CPU arm and the
   device arm both serve `potrf` (P11).
6. **Writing the rule from one routine** — the table drafted from the
   square, single-operand, `info == 0` eigensolvers ran out on the first
   walk (`gesvd`: non-square, optional outputs, three write-backs;
   `getrf`: `info >= 0`). A closed table is only closed once a routine
   unlike the template has been walked through it.
