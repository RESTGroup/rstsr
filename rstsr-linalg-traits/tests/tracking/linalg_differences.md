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

## `cholesky` / `cho_factor` / `solve_symmetric` / `solve_triangular`: default triangle follows the device order

- **numpy / scipy:** `numpy.linalg.cholesky(a, /, *, upper=False)` defaults to
  the lower factor; `scipy.linalg.cholesky(a, lower=False)`,
  `scipy.linalg.cho_factor(a, lower=False)`, `scipy.linalg.solve(..., lower=False)`
  and `scipy.linalg.solve_triangular(a, b, lower=False)` default to the upper
  one (NumPy v2.5.2, `numpy/linalg/_linalg.py`; SciPy commit `dcd1437`,
  `scipy/linalg/_decomp_cholesky.py` and `scipy/linalg/_basic.py`).
- **rstsr:** `cholesky`, `cho_factor`, `solve_symmetric` and `solve_triangular`
  anchors, `tests/doc_draft/cholesky.rs` (`doc_cholesky_default_uplo_faer`),
  `tests/doc_draft/cho_factor.rs` (`doc_cho_factor_stack_orders_openblas`),
  `tests/doc_draft/solve_symmetric.rs` (`doc_solve_symmetric_uplo_orders_openblas`),
  `tests/doc_draft/solve_triangular.rs` (`doc_solve_triangular_default_uplo_by_order_faer`)
- **tag:** intentional
- **status:** accepted

An omitted `uplo` resolves to `Lower` on a `RowMajor` device and `Upper` on a
`ColMajor` one (`src/ref_impl_blas.rs`, `src/blas_impl/cho_factor.rs`,
`src/faer_impl/cholesky.rs`, `src/faer_impl/solve_triangular.rs`). A port that
relies on the NumPy or SciPy default must pass `uplo` explicitly on a
column-major device. `solve_triangular` has no NumPy or Array API counterpart;
it is an RSTSR extension.

## `ldl`: the default triangle is always lower

- **numpy / scipy:** `scipy.linalg.ldl(A, lower=True, hermitian=True, ...)`
  defaults to the lower triangle (SciPy commit `dcd1437`,
  `scipy/linalg/_decomp_ldl.py`).
- **rstsr:** `ldl` anchor, `tests/doc_draft/ldl.rs`
  (`doc_ldl_stacked_orders_openblas`, `doc_ldl_complex_openblas`)
- **tag:** intentional
- **status:** accepted

Unlike the other symmetric families, an omitted `uplo` is `Lower` under both
device orders (`src/blas_impl/ldl.rs`). For a complex Hermitian input with a
nonzero imaginary part on the diagonal, SciPy issues a `ComplexWarning` and
RSTSR ignores the imaginary part silently. `ldl` has no NumPy or Array API
counterpart.

## `det` / `slogdet` / `inv` / `matrix_power`: a singular matrix is not uniformly zero or an error

- **numpy / scipy:** `numpy.linalg.det` returns `0` and `numpy.linalg.slogdet`
  returns `(0, -inf)` for a singular matrix; `numpy.linalg.inv` and
  `numpy.linalg.matrix_power` with a negative exponent raise `LinAlgError`
  (NumPy v2.5.2, `numpy/linalg/_linalg.py` and
  `numpy/linalg/tests/test_linalg.py::TestDet.test_zero`).
- **rstsr:** `det`, `slogdet`, `inv` and `matrix_power` anchors,
  `tests/doc_draft/det.rs` (`doc_det_singular_faer`, `doc_det_refusals`),
  `tests/doc_draft/slogdet.rs` (`doc_slogdet_singular_faer`, `doc_slogdet_refusals`),
  `tests/doc_draft/inv.rs` (`doc_inv_singular_devices`),
  `tests/doc_draft/matrix_power.rs` (`doc_matrix_power_singular_devices`)
- **tag:** intentional
- **status:** accepted

On CPU BLAS devices an exactly singular matrix is reported as `InvalidValue`
from LAPACK `GETRF`. On Faer it is not an error: `det` can return zero, a
negative zero or `NaN`, `slogdet` usually returns `(0, -inf)` (an all-zero
matrix gives `(NaN, NaN)`), and `inv` and a negative `matrix_power` return
non-finite entries. On CUDA/HIP the failed slice is NaN-filled and recorded in
the stream poison slot by default, and raises only with `linalg_check_info`.
The docstrings state the per-device behavior instead of promising a uniform
rule.

## `cho_solve` / `lu_solve` / `solve_general` / `solve_symmetric` / `solve_triangular`: the right-hand side form is rank-relative on CPU BLAS devices

- **numpy / scipy:** NumPy 2.x and SciPy fix the core rank of `b` (one axis for a
  vector, two for a matrix) and broadcast the remaining batch axes, so a 2-D
  `b` is one matrix shared by every stacked `a` and a 1-D `b` broadcasts over
  the stack (NumPy v2.5.2, `numpy/linalg/_linalg.py`; SciPy commit `dcd1437`,
  `scipy/linalg/_decomp_cholesky.py`, `scipy/linalg/_decomp_lu.py`,
  `scipy/linalg/_basic.py`).
- **rstsr:** `cho_solve`, `lu_solve`, `solve_general`, `solve_symmetric` and
  `solve_triangular` anchors, `tests/doc_draft/cho_solve.rs`
  (`doc_cho_solve_stack_orders_openblas`), `tests/doc_draft/lu_solve.rs`
  (`doc_lu_solve_stack_openblas`), `tests/doc_draft/solve_general.rs`
  (`doc_solve_general_backend_rhs_rank_rules`),
  `tests/doc_draft/solve_triangular.rs` (`doc_solve_triangular_backend_rhs_rank_rules`)
- **tag:** intentional
- **status:** accepted

On CPU BLAS devices and CUDA/HIP, `b` must have the rank of `a` (matrix form) or
one axis fewer (vector form) (`src/stack.rs`). Next to stacked factors a 2-D `b`
is therefore a batch of vectors, and a 1-D `b` is refused; sharing one matrix
needs a size-one batch axis. On Faer only a 1-D `b` is the vector form, and it
broadcasts over a stacked `a` (`src/faer_impl/batch.rs`). The docstrings name
the forms that mean the same thing on every device.

## `lu` / `lu_factor` / `lu_solve`: a SciPy-only family with RSTSR-specific forms

- **numpy / scipy:** SciPy has `lu(a, permute_l=False, overwrite_a=False,
  check_finite=True, p_indices=False)`, `lu_factor(a, overwrite_a=False,
  check_finite=True)` and `lu_solve(lu_and_piv, b, trans=0, overwrite_b=False,
  check_finite=True)` (SciPy commit `dcd1437`, `scipy/linalg/_decomp_lu.py`).
  NumPy and the Array API have none of them.
- **rstsr:** `lu`, `lu_factor` and `lu_solve` anchors, `tests/doc_draft/lu.rs`
  (`doc_lu_primary_openblas`, `doc_lu_permute_l_openblas`),
  `tests/doc_draft/lu_factor.rs` (`doc_lu_factor_singular_openblas`),
  `tests/doc_draft/lu_solve.rs` (`doc_lu_solve_matrix_and_trans_openblas`)
- **tag:** intentional
- **status:** accepted

`lu` returns row indices only, which is SciPy's `p_indices=True` form. The
`p` of `lu` is a row permutation while the `piv` of `lu_factor` is a swap
sequence. `lu_factor` is silent on a singular matrix where SciPy issues a
`LinAlgWarning`. `lu_solve` applies the pivot swaps and two `?TRSM` solves
instead of LAPACK `?GETRS`, takes a `FlagTrans` value instead of `0`/`1`/`2`,
and refuses the conjugate-only variant. None of the three is implemented on
`DeviceFaer`.

## `qr`: mode names and default differ from SciPy

- **numpy / scipy:** `numpy.linalg.qr(a, mode='reduced')` and the Array API
  `qr(x, /, *, mode='reduced')` use `'reduced'` and `'complete'` (NumPy v2.5.2;
  Array API 2025.12 extension). `scipy.linalg.qr(a, ..., mode='full',
  pivoting=False, ...)` uses `'full'`, `'economic'`, `'r'` and `'raw'`, and
  defaults to `'full'` (SciPy commit `dcd1437`, `scipy/linalg/_decomp_qr.py`).
- **rstsr:** `qr` anchor and `QrMode`, `tests/doc_draft/qr.rs`
  (`doc_qr_primary_faer`, `doc_qr_tall_modes_faer`, `doc_qr_modes_and_conversions`)
- **tag:** intentional
- **status:** accepted

RSTSR follows NumPy and the Array API: `'reduced'` (the default) and
`'complete'`. It has no `R`-only, raw or pivoting mode, and returns a
`QrResult` instead of a tuple. The diagonal of `R` is not normalized, so `Q`
is unique only up to a sign or phase per column, as in NumPy and SciPy.

## `matrix_norm` / `vector_norm`: order spellings and empty inputs

- **numpy / scipy:** `numpy.linalg.matrix_norm(x, /, *, keepdims=False,
  ord='fro')` accepts `'f'`, `'fro'`, `'nuc'`, `±1`, `±2` and `±inf`, and raises
  for the minimum-based orders of an empty matrix;
  `numpy.linalg.vector_norm(x, /, *, axis=None, keepdims=False, ord=2)` takes
  `axis` and `ord` independently, and raises for `-inf` on an empty input
  (NumPy v2.5.2, `numpy/linalg/_linalg.py` and
  `numpy/linalg/tests/test_linalg.py`).
- **rstsr:** `matrix_norm` and `vector_norm` anchors, `NormOrd`,
  `MatrixNormArgs` and `VectorNormArgs`, `tests/doc_draft/matrix_norm.rs`
  (`doc_matrix_norm_orders_faer`, `doc_matrix_norm_refusals_faer`),
  `tests/doc_draft/vector_norm.rs` (`doc_vector_norm_orders_faer`,
  `doc_vector_norm_spellings_faer`)
- **tag:** intentional
- **status:** accepted

RSTSR accepts only `"fro"` and `"nuc"` as strings (no `'f'`, no `"inf"`), and
an explicit axis of `vector_norm` needs an `AxesIndex<isize>` value together
with an order. An input with a zero-size axis returns zero for every order on
every device, which is a deliberate divergence from NumPy
(`src/faer_impl/norm.rs`, `src/blas_impl/norm.rs`). The matrix axes of
`matrix_norm` follow the device default order.

## `matrix_power`: the exponent is an `isize` and the call is a tuple

- **numpy / scipy:** `numpy.linalg.matrix_power(a, n)` takes an arbitrary
  Python integer and raises `TypeError` at run time for a non-integer exponent
  (NumPy v2.5.2, `numpy/linalg/_linalg.py`).
- **rstsr:** `matrix_power` anchor, `tests/doc_draft/matrix_power.rs`
  (`doc_matrix_power_basic_faer`)
- **tag:** intentional
- **status:** accepted

`matrix_power((a, n))` takes an `isize` exponent, so an exponent of another
integer type is a compile-time error rather than a run-time one, and there is
no two-argument spelling.
