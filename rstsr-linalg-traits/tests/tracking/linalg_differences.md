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

## `eig` / `eigvals`: side selection, generalized problem and homogeneous spectrum

- **numpy / scipy:** `numpy.linalg.eig(a)` and `numpy.linalg.eigvals(a)` return the
  right eigenvectors and the spectrum only; `scipy.linalg.eig(a, b=None,
  left=False, right=True, overwrite_a=False, overwrite_b=False,
  check_finite=True, homogeneous_eigvals=False)` and `scipy.linalg.eigvals(a,
  b=None, overwrite_a=False, overwrite_b=False, check_finite=True,
  homogeneous_eigvals=False)` take the two flags, the second matrix and the
  homogeneous switch (SciPy commit `dcd1437`, `scipy/linalg/_decomp.py:72-73`,
  `:830-831`; NumPy v2.5.2, `numpy/linalg/_linalg.py:1367`, `:1182`).
- **rstsr:** `eig` and `eigvals` anchors, `tests/doc_draft/eig.rs`,
  `tests/doc_draft/eigvals.rs` (`doc_eig_side_forms_openblas`,
  `doc_eig_generalized_openblas`, `doc_eigvals_homogeneous_openblas`)
- **tag:** intentional
- **status:** accepted

RSTSR replaces SciPy's two booleans by one side value (`EigSide`, plus the
`"none"`/`"left"`/`"right"`/`"both"` strings and `FlagSide::L`/`FlagSide::R`),
takes `b` as the second tuple element of the generalized form, and exposes
SciPy's `homogeneous_eigvals=True` as the `Homogeneous` marker. The generalized
form and the left/both sides exist on the six CPU BLAS devices only: `DeviceFaer`
implements the bare standard form and CUDA/HIP refuse the other forms at run
time with `UnImplemented`. Neither family has a `check_finite` equivalent, and
the spectrum dtype is complex on every device, which matches NumPy, the Array
API and SciPy 2.0 and later (NumPy's docstring still says otherwise).

## `eig` / `eigvals`: single-precision inputs are solved in their own precision

- **numpy / scipy:** NumPy computes a single-precision input in double precision
  and casts the result back (NumPy v2.5.2, `numpy/linalg/_linalg.py:201-222`).
- **rstsr:** `eig` and `eigvals` anchors, `tests/doc_draft/eig.rs`
  (`doc_eig_f32_both`), `tests/doc_draft/eigvals.rs` (`doc_eigvals_f32_both`)
- **tag:** intentional
- **status:** accepted

RSTSR runs the native `f32`/`c32` solver on every device, so a single-precision
result can differ from NumPy's double-precision round trip in the last bits.

## `svd` / `svdvals`: no `compute_uv` or `hermitian`, and per-device drivers

- **numpy / scipy:** `numpy.linalg.svd(a, full_matrices=True, compute_uv=True,
  hermitian=False)` and `numpy.linalg.svdvals(a)`;
  `scipy.linalg.svd(a, full_matrices=True, compute_uv=True, overwrite_a=False,
  check_finite=True, lapack_driver='gesdd')` (SciPy commit `dcd1437`).
- **rstsr:** `svd` and `svdvals` anchors and the `SVDArgs` builder,
  `tests/doc_draft/svd.rs` (`doc_svd_builder_openblas`,
  `doc_svd_shapes_faer`), `tests/doc_draft/svdvals.rs`
  (`doc_svdvals_builder_openblas`)
- **tag:** intentional
- **status:** accepted

RSTSR has no `compute_uv` flag (`svdvals` is the values-only entry, and the
builder form selects it with `full_matrices = None`) and no Hermitian fast path.
The driver names come from the builder: `"gesdd"` (default) and `"gesvd"` on the
CPU BLAS devices, `"gesvd"` only on CUDA/HIP, where `"gesdd"` is refused with
`UnImplemented`. The builder is 2-D only and does not exist on `DeviceFaer`. The
input is never written through, so there is no counterpart of SciPy's
`overwrite_a`, and there is no `check_finite`.

## `svd`: complex `vt` is `Vᵀ` on `DeviceFaer` and `Vᴴ` elsewhere

- **numpy / scipy:** NumPy returns `vh = Vᴴ`, SciPy returns `Vh`, and LAPACK
  `?GESVD`/`?GESDD` return `VT = Vᴴ` (Netlib LAPACK commit `6ec7f2bc4`,
  `SRC/cgesvd.f:45-53`).
- **rstsr:** `svd` anchor and `SVDResult`, `tests/doc_draft/svd.rs`
  (`doc_svd_complex_faer`, `doc_svd_complex_openblas`)
- **tag:** bug
- **status:** open

For a complex input the CPU BLAS devices and CUDA/HIP satisfy
`A = U diag(s) vt`, while `DeviceFaer` satisfies `A = U diag(s) conj(vt)`,
because `src/faer_impl/svd.rs` reverses the axes of Faer's unconjugated `V`. The
docstrings state the device-specific reconstruction instead of promising one
formula. `svdvals`, `pinv` and `matrix_rank` do not read this field and are
unaffected. A code fix is out of scope for the documentation group.

## `lstsq`: default cutoff, options and residual rule

- **numpy / scipy:** `numpy.linalg.lstsq(a, b, rcond=None)` defaults to
  `eps * max(m, n)` and returns empty residuals whenever `rank != n` or
  `m <= n` (NumPy v2.5.2, `numpy/linalg/_linalg.py:2525-2526`, `:2552-2558`);
  `scipy.linalg.lstsq(a, b, cond=None, overwrite_a=False, overwrite_b=False,
  check_finite=True, lapack_driver=None)` defaults `cond=None` to bare `eps`
  and returns `NaN` residuals for a tall rank-deficient slice (SciPy commit
  `dcd1437`, `scipy/linalg/_basic.py:1476`, `:1499-1503`).
- **rstsr:** `lstsq` anchor and `LstsqResult`, `tests/doc_draft/lstsq.rs`
  (`doc_lstsq_rcond_openblas`, `doc_lstsq_rank_deficient_openblas`)
- **tag:** intentional
- **status:** accepted

RSTSR follows NumPy's `eps * max(M, N)` default and SciPy's residual rule, so the
two references disagree with each other and RSTSR matches one of them per item.
The third argument is `rcond` only: there is no driver choice (the CPU BLAS
devices always run `?GELSD` and CUDA/HIP a thin-`GESVD` composite), no
`overwrite_a`/`overwrite_b` flag (the Rust ownership of the argument decides) and
no `check_finite`. RSTSR also accepts a stacked `a` and a batched vector
right-hand side, which NumPy (2-D only) and SciPy (1-D vector only) do not.

## `matrix_rank`: no Hermitian fast path and a batch-shaped array tolerance

- **numpy / scipy:** `numpy.linalg.matrix_rank(A, tol=None, hermitian=False, *,
  rtol=None)` takes `hermitian`, accepts an input with fewer than two dimensions
  and may expand the returned shape with an array tolerance (NumPy v2.5.2,
  `numpy/linalg/_linalg.py:2126-2141`); SciPy has no `matrix_rank`.
- **rstsr:** `matrix_rank` anchor and `MatrixRankRtol`,
  `tests/doc_draft/matrix_rank.rs` (`doc_matrix_rank_rtol_faer`,
  `doc_matrix_rank_stack_orders_faer`, `doc_matrix_rank_refusals_faer`)
- **tag:** intentional
- **status:** accepted

RSTSR ranks every matrix from its singular values, requires at least two
dimensions, returns an unsigned `usize` tensor of the batch shape, and requires
an array tolerance to broadcast to that batch shape rather than expanding it.

## `pinv`: default cutoff, tolerance spelling and the reported rank

- **numpy / scipy:** `numpy.linalg.pinv(a, rcond=1e-15, hermitian=False, *,
  rtol=<no value>)` keeps the legacy `rcond = 1e-15` default and returns the
  pseudoinverse alone (NumPy v2.5.2, `numpy/linalg/_linalg.py:2154-2254`);
  `scipy.linalg.pinv(a, *, atol=None, rtol=None, return_rank=False,
  check_finite=True)` defaults `rtol` to `max(M, N) * eps`, rejects a negative
  tolerance and returns one rank per matrix (SciPy commit `dcd1437`,
  `scipy/linalg/_basic.py:1615-1640`).
- **rstsr:** `pinv` anchor, `PinvResult` and `PinvRtol`,
  `tests/doc_draft/pinv.rs` (`doc_pinv_basic_faer`, `doc_pinv_cutoff_openblas`,
  `doc_pinv_stack_faer`)
- **tag:** intentional
- **status:** accepted

RSTSR follows SciPy and the Array API with `max(M, N) * eps`, takes the two
scalars of `pinv((a, atol, rtol))` on every device but the single-tolerance form
only on `DeviceFaer`, does not validate a negative tolerance, and reports one
`usize` rank, the maximum over the stack, instead of SciPy's per-matrix array.
`matrix_rank` is the per-matrix counterpart.

## `schur`: a SciPy-only family with a fixed form and no sorting

- **numpy / scipy:** `scipy.linalg.schur(a, output='real', lwork=_NoValue,
  overwrite_a=False, sort=None, check_finite=True)` selects the real or complex
  form, can sort the eigenvalues and then returns `sdim` (SciPy commit `dcd1437`,
  `scipy/linalg/_decomp_schur.py:32-33`; `lwork` is deprecated since SciPy 2.0.0
  and SciPy 1.18.1 still spells that default `lwork=None`); NumPy and the Array
  API have no `schur`.
- **rstsr:** `schur` anchor and `SchurResult`, `tests/doc_draft/schur.rs`
  (`doc_schur_printed_openblas`, `doc_schur_refusals_openblas`)
- **tag:** intentional
- **status:** accepted

RSTSR derives the form from the input dtype, never sorts (so `sdim` is always
`None`), has no `overwrite_a` or `check_finite`, and is implemented by the six
CPU BLAS devices only: `DeviceFaer`, `DeviceCuda`, `DeviceHip` and
`DeviceCpuSerial` do not implement it, so the call is a compile-time error there.

## `expm` / `sinm` / `cosm` / `tanm` / `sinhm` / `coshm` / `tanhm`: SciPy-only families composed over `expm`

- **numpy / scipy:** `scipy.linalg.expm(A)`, `sinm(A)`, `cosm(A)`, `tanm(A)`,
  `sinhm(A)`, `coshm(A)` and `tanhm(A)`; NumPy and the Array API have none of
  them. SciPy evaluates `cosm` and `sinm` of a real input as the real and the
  imaginary part of one `expm(1j*A)` call, and the complex input as the half sum
  `0.5 (expm(1j*A) + expm(-1j*A))` for `cosm` and the half difference
  `-0.5j (expm(1j*A) - expm(-1j*A))` for `sinm`; it solves `tanm` and `tanhm`
  with `solve(cos*, sin*)` (SciPy commit `dcd1437`,
  `scipy/linalg/_matfuncs.py`).
- **rstsr:** the seven anchors, `tests/doc_draft/{expm,sinm,cosm,tanm,sinhm,coshm,tanhm}.rs`
  (`doc_expm_real_openblas`, `doc_sinm_identities_openblas`,
  `doc_tanhm_identities_openblas`, and the `_docstring_lines_` tests)
- **tag:** intentional
- **status:** accepted

RSTSR follows the same compositions, so the dtype never changes and a real
input never returns a complex result. It has no sparse entry and no
`overwrite_a`: every accepted argument form is only read, and the result is a
fresh tensor. The position of the matrix axes of a stack follows the device
default order instead of SciPy's trailing matrix axes. The seven families are
implemented by the six CPU BLAS devices only, so `DeviceFaer`, `DeviceCuda`,
`DeviceHip` and `DeviceCpuSerial` reject the call at compile time.

## `sqrtm`: the result names its branch and no diagnostic is published

- **numpy / scipy:** `scipy.linalg.sqrtm(A)` returns the principal square root
  as an array that is real when every value is real and complex otherwise, and
  warns with a `LinAlgWarning` when the matrix is singular or ill-conditioned
  (SciPy commit `dcd1437`, `scipy/linalg/_matfuncs.py`).
- **rstsr:** `sqrtm` anchor and `MatrixFunctionResult`,
  `tests/doc_draft/sqrtm.rs` (`doc_sqrtm_real_positive_openblas`,
  `doc_sqrtm_complex_branch_openblas`, `doc_sqrtm_singular_openblas`,
  `doc_sqrtm_conversions_openblas`)
- **tag:** intentional
- **status:** accepted

RSTSR returns `MatrixFunctionResult`, whose `Real` arm is taken when no
eigenvalue is a negative real number and whose `Complex` arm is taken otherwise
(a real 2x2 Schur block alone keeps the real branch). A singular input is not
an error and no warning channel exists: a singular positive semidefinite matrix
still has a root, which is returned, and a nilpotent matrix that has no root
returns infinite entries.

## `logm`: a singular matrix is an error

- **numpy / scipy:** `scipy.linalg.logm(A)` returns the principal logarithm as
  an array that is real when every value is real and complex otherwise; it
  replaces the zero diagonal entries of an exactly singular input with `1e-20`
  and warns with `LogmExactlySingularWarning` or `LogmNearlySingularWarning`,
  and its wrapper warns through a `RuntimeWarning` when the error estimate is
  large (SciPy commit `dcd1437`, `scipy/linalg/_matfuncs.py` and
  `scipy/linalg/_matfuncs_inv_ssq.py`).
- **rstsr:** `logm` anchor and `MatrixFunctionResult`,
  `tests/doc_draft/logm.rs` (`doc_logm_real_triangular_openblas`,
  `doc_logm_2x2_block_openblas`, `doc_logm_complex_branch_openblas`,
  `doc_logm_singular_openblas`)
- **tag:** intentional
- **status:** accepted

RSTSR reports a singular slice as an `InvalidValue` error instead of
substituting `1e-20` for an exactly zero diagonal and warning, and it publishes
no error estimate. A real input returns
the `Real` arm when no eigenvalue is a negative real number; a form with 2x2
blocks is evaluated in complex arithmetic and still returns `Real` when the
imaginary part of the result is everywhere negligible.

## `fractional_matrix_power`: a singular matrix with a negative power is an error

- **numpy / scipy:** `scipy.linalg.fractional_matrix_power(A, t)` dispatches an
  integer `t` to `numpy.linalg.matrix_power`, which raises for a singular
  matrix with a negative exponent; for a fractional `t` it chooses between
  `floor(t)` and `ceil(t)` with the `svdvals` condition estimate, falls back to
  `funm` for a singular matrix with `t >= 0`, and returns an array filled with
  `NaN` for a singular matrix with `t < 0` (SciPy commit `dcd1437`,
  `scipy/linalg/_matfuncs.py` and `scipy/linalg/_matfuncs_inv_ssq.py`).
- **rstsr:** `fractional_matrix_power` anchor and `MatrixFunctionResult`,
  `tests/doc_draft/fractional_matrix_power.rs` (`doc_fmp_integer_openblas`,
  `doc_fmp_fractional_openblas`, `doc_fmp_complex_branch_openblas`,
  `doc_fmp_errors_openblas`)
- **tag:** intentional
- **status:** accepted

RSTSR follows the same algorithm and dispatch, but reports a singular matrix
with a negative power and a non-finite exponent as `InvalidValue` errors
instead of returning `NaN` (fractional power) or raising through `matrix_power`
(integer power). The call is a tuple `fractional_matrix_power((a,
p))` whose exponent has the real scalar type of the input, and the result is
`MatrixFunctionResult`: an integer exponent keeps the dtype of the input, while
a fractional exponent takes the real branch only when no eigenvalue is a
negative real number and the Schur form carries no 2x2 block.

## `funm`: a complex-scalar closure and no error estimate

- **numpy / scipy:** `funm(A, func, disp=True)` takes a vectorized callable,
  prints a warning when its error estimate is large, and returns the estimate
  as a second value with `disp=False` (SciPy commit `dcd1437`,
  `scipy/linalg/_matfuncs.py`).
- **rstsr:** `funm` anchor and `MatrixFunctionResult`,
  `tests/doc_draft/funm.rs` (`doc_funm_exp_real_openblas`,
  `doc_funm_genuinely_complex_openblas`, `doc_funm_defective_openblas`)
- **tag:** intentional
- **status:** accepted

RSTSR takes a closure over a single complex scalar, which must be `Send` and
`Sync`, applies it in both dtype branches, and returns neither a warning nor an
error estimate. The Schur-Parlett recurrence is the same, so a defective
matrix is silently inaccurate in both libraries: `funm(([[1, 1], [0, 1]],
exp))` returns `[[e, 0], [0, e]]` where the exact value is `[[e, e], [0, e]]`.
A real input returns the `Real` arm when the imaginary part of the result is
everywhere negligible.
