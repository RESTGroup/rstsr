# Linalg Differences Report (rstsr-linalg-traits)

Where the user-facing linalg surface diverges from NumPy and SciPy. This is the
agent-facing registry for `rstsr-linalg-traits`; it does not replace the inline
statements in the docstrings, which stay self-contained for docs.rs readers. The
core NumPy registry (`rstsr-core/tests/tracking/numpy_differences.md`) is a
separate file and is not reused here.

**Pinned sources:** NumPy v2.5.2 (checkout tag `v2.5.2`, `numpy/linalg/_linalg.py`) ·
SciPy commit `dcd1437` (`scipy/linalg/_decomp.py`; SciPy has no global pin, so the
commit is named at each claim) · Netlib LAPACK commit `6ec7f2bc4` (`SRC/ssyev.f`,
`ssyevd.f`, `ssygv.f`, `ssygvd.f`, `zhegvd.f`, `zhetd2.f`).

## Tags

- `intentional` - rstsr deliberately differs (device-order convention, driver
  selection, refused options). Not a bug; its accepted status means the
  difference is documented and validated rather than awaiting action.
- `bug` - rstsr differs unintentionally. File an issue; link it here.

## Format

```
## <short title>

- **numpy / scipy:** <signature and source>
- **rstsr:** <family> anchor, `tests/doc_draft/<family>.rs`
- **tag:** intentional | bug
- **status:** accepted | open | fixed (issue #<n>) | wontfix

<what differs and why>
```

## `eigh` / `eigvalsh`: default triangle follows the device order

- **numpy / scipy:** `numpy.linalg.eigh(a, UPLO='L')` and
  `numpy.linalg.eigvalsh(a, UPLO='L')` default to `UPLO='L'`;
  `scipy.linalg.eigh(a, b=None, *, lower=True, ...)` and
  `scipy.linalg.eigvalsh(a, b=None, *, lower=True, ...)` default to
  `lower=True` (NumPy v2.5.2; SciPy commit `dcd1437`).
- **rstsr:** `eigh` / `eigvalsh` anchors, `tests/doc_draft/eigh.rs`,
  `tests/doc_draft/eigvalsh.rs` (`doc_eigh_uplo_faer`, `doc_eigvalsh_standard_faer`)
- **tag:** intentional
- **status:** accepted

An omitted `uplo` resolves to `Lower` on a `RowMajor` device and `Upper` on a
`ColMajor` one (`src/faer_impl/eigh.rs`, `src/faer_impl/eigvalsh.rs`,
`rstsr-blas-traits/src/lapack_eigh/syev.rs`). A port that relies on the NumPy
or SciPy default must pass `uplo` explicitly on a column-major device.

## `eigh` / `eigvalsh`: generalized problem is not a NumPy function

- **numpy / scipy:** NumPy has no generalized form (`numpy.linalg.eigh` takes
  only `a`); SciPy takes `b` plus the LAPACK problem type.
- **rstsr:** `eigh` / `eigvalsh` anchors (`eigh((a, b, uplo, eig_type))`,
  `eigvalsh((a, b, uplo, eig_type))`), `tests/doc_draft/eigh.rs`
  (`doc_eigh_generalized_faer`), `tests/doc_draft/eigvalsh.rs`
  (`doc_eigvalsh_generalized_openblas`)
- **tag:** intentional
- **status:** accepted

The generalized form and `eig_type` follow the LAPACK `ITYPE` convention of
`SYGV`/`SYGVD` (`1`: `A v = λ B v`, `2`: `A B v = λ v`, `3`: `B A v = λ v`;
Netlib LAPACK commit `6ec7f2bc4`). Generalized `eigh` is implemented on CPU
BLAS devices, CUDA/HIP, and Faer. Generalized `eigvalsh` is implemented on CPU
BLAS devices and CUDA/HIP; Faer provides the standard `eigvalsh` forms.

## `eigh` / `eigvalsh`: LAPACK driver defaults and availability

- **numpy / scipy:** SciPy defaults to the `evr` driver for the standard problem
  and to `gvd` for the generalized one, and also accepts `ev`, `evd`, `evx`,
  `gv`, `gvx` (SciPy commit `dcd1437`). NumPy's `eigh` calls `_syevd`/`_heevd`
  (NumPy v2.5.2).
- **rstsr:** `eigh` / `eigvalsh` builder form (`EighArgs::driver`),
  `tests/doc_draft/eigh.rs` (`doc_eigh_builder_openblas`),
  `tests/doc_draft/eigvalsh.rs` (`doc_eigvalsh_builder_openblas`)
- **tag:** intentional
- **status:** accepted

On CPU BLAS devices RSTSR accepts `"ev"` and `"evd"` for the standard problem
(default `"evd"`) and `"gv"` and `"gvd"` for the generalized one (default
`"gvd"`). CUDA/HIP accept only `"evd"` and `"gvd"` with the same defaults
(`src/ref_impl_blas.rs`, `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs`).
Any other name is refused at run time with `InvalidValue`. RSTSR therefore has
no `evr`, `evx`, or `gvx` equivalent, and its standard-problem default matches
NumPy's `_syevd` rather than SciPy's `evr`.

## `eigh` / `eigvalsh`: subset selection is accepted but refused

- **numpy / scipy:** `scipy.linalg.eigh` and `scipy.linalg.eigvalsh` accept
  `subset_by_index` and `subset_by_value` and return only the selected
  eigenvalues (SciPy commit `dcd1437`).
- **rstsr:** `EighArgs::subset_by_index` / `EighArgs::subset_by_value`,
  `tests/doc_draft/eigh.rs` (`doc_eigh_builder_openblas`),
  `tests/doc_draft/eigvalsh.rs` (`doc_eigvalsh_builder_openblas`)
- **tag:** intentional
- **status:** accepted

The builder fields exist, so a SciPy-shaped call compiles, but no RSTSR driver
computes a subset: a set value is refused at run time with `UnImplemented`
(`src/ref_impl_blas.rs`). Acceptance by the builder is not implementation.

## `eigh` / `eigvalsh`: stack axes follow the device order

- **numpy / scipy:** NumPy takes `(..., M, M)` input with leading batch axes;
  SciPy has been batch capable since 1.16.0 (`doc/source/release/1.16.0-notes.rst`).
- **rstsr:** `eigh` / `eigvalsh` anchors, `tests/doc_draft/eigh.rs`
  (`doc_eigh_stack_orders_faer`), `tests/doc_draft/eigvalsh.rs`
  (`doc_eigvalsh_stack_orders_faer`)
- **tag:** intentional
- **status:** accepted

The two matrix axes are the last two under `RowMajor` and the first two under
`ColMajor`, and the eigenvalue axis of a stacked result follows the same
placement; the batch shapes of `a` and `b` broadcast in device order
(`src/stack.rs`, `src/faer_impl/batch.rs`).

## `eigvalsh`: the builder form requires `eigvals_only(true)`

- **numpy / scipy:** `scipy.linalg.eigvalsh` returns the eigenvalues without an
  extra flag; `scipy.linalg.eigh(..., eigvals_only=True)` is the eigenvalues-only
  spelling (SciPy commit `dcd1437`).
- **rstsr:** `eigvalsh(args)` with an `EighArgs` record,
  `tests/doc_draft/eigvalsh.rs` (`doc_eigvalsh_builder_openblas`)
- **tag:** intentional
- **status:** accepted

`EighArgs::eigvals_only` defaults to `false`, which `eigh` requires; the
`eigvalsh` builder form refuses `false` at run time with `InvalidValue`
(`src/blas_impl/eigvalsh.rs`).

## `eigh` / `eigvalsh`: no uniform rule for a complex diagonal

- **numpy / scipy:** NumPy states that only the real parts of the diagonal are
  considered, so the imaginary part is treated as zero (NumPy v2.5.2,
  `numpy/linalg/_linalg.py::eigh` and `::eigvalsh`).
- **rstsr:** `eigh` / `eigvalsh` anchors (`# Numerical notes`),
  `tests/doc_draft/eigh.rs` (`doc_eigh_generalized_complex_diagonal_faer`),
  `src/faer_impl/eigh.rs`, and HIP's `cfg(rstsr_hip)` branches in
  `crates-device/rstsr-cuda/src/driver_impl/cusolver/eigh/xsyevd.rs` and
  `sygvd.rs`
- **tag:** intentional
- **status:** accepted

CPU BLAS LAPACK reads only the selected triangle and takes the real diagonal
of complex Hermitian input (`zhetd2.f` uses `DBLE(A(J,J))`). Faer's generalized
`eigh` symmetrizes a copy of `a` from the selected triangle and takes the real
diagonal. No uniform diagonal rule is claimed for Faer's standard forms or
CUDA. HIP zeroes the imaginary part of the packed `a` diagonal before both
standard and generalized solves; generalized `b` is not canonicalized. Callers
must pass a matrix whose referenced triangle is exactly symmetric or Hermitian.
