Returns the eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix, or a stack of such matrices.

Computes the eigenvalues and the matching eigenvectors of `a`. Two problems are
supported:

- the standard problem `A v = λ v`;
- the generalized problem, which additionally takes a symmetric/Hermitian
  positive-definite `b` and a problem type `eig_type` (the LAPACK `ITYPE` of
  `SYGV`/`SYGVD`): `1` solves `A v = λ B v` (the default), `2` solves
  `A B v = λ v`, and `3` solves `B A v = λ v`.

Only the triangle of `a` (and of `b`) named by `uplo` is read; the other
triangle is ignored, so an input that is not symmetric yields the spectrum of
the matrix that triangle defines. For a single matrix, `eigenvectors[[i, j]]`
is component `i` of the eigenvector belonging to `eigenvalues[[j]]`.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the eigenvalue axis of a stacked result follows the same placement;
- the batch shapes of `a` and `b` broadcast in device order;
- an omitted `uplo` resolves to [`Lower`](rstsr_common::flags::Lower) under
  [`RowMajor`](rstsr_common::flags::RowMajor) and [`Upper`](rstsr_common::flags::Upper) under
  [`ColMajor`](rstsr_common::flags::ColMajor).

A stack of `N`-by-`N` matrices therefore has shape `[..., N, N]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[N, N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor). See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `eigh(a)`: standard problem, triangle from the device default order.
- `eigh((a, uplo))`: standard problem, explicit triangle.
- `eigh((a, b))`, `eigh((a, b, uplo))`, `eigh((a, b, uplo, eig_type))`:
  generalized problem, with `eig_type = 1` unless it is given.
- `eigh(args)`: the [`EighArgs`] builder or the built [`EighArgs_`] record, an
  alternative spelling of the two problems with 2-D operands and explicit
  driver and option fields.

Every form returns an [`EighResult`], which documents the result fields and the
tuple conversions; the builder form takes its fields from [`EighArgs_`].

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes.
  - Read-only `a` (`&TensorAny` or a view): left untouched.
  - Mutable view of the standard problem on CPU BLAS devices and CUDA/HIP:
    receives the eigenvectors on a successful call. A matrix slice in
    `c_prefer` or `f_prefer` (`ld` gaps allowed) receives them in place even
    when its order differs from the device default; only a slice matching
    neither preference uses a per-slice work buffer written back into it. A
    zero-stride (broadcast) batch axis is rejected with `InvalidLayout`.
  - Owned `Tensor` of the standard problem: consumed. Faer returns freshly
    allocated outputs; CPU BLAS devices and CUDA/HIP return that tensor as
    `eigenvectors`.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) or [`Upper`](rstsr_common::flags::Upper), the triangle that is read. When omitted it
  follows the device default order, as stated in the notice above.
- `b`: the second matrix of the generalized problem. It must be symmetric or
  Hermitian, positive definite, on the same device as `a`, and share the matrix
  shape of `a`; only the batch shapes of the two stacks may differ.
  - Generalized tuple forms: `a` and `b` are read-only, and neither input is
    modified.
  - Builder form: a mutable `b` is scratch, as [`EighArgs_`] documents; a
    read-only `b` is left untouched.
- `eig_type`: `1`, `2` or `3`. The tuple forms validate the value; the builder
  form forwards it to the backend, which refuses an out-of-range value.
- `args` (builder form): field defaults, accepted driver names, and refusals are
  documented on [`EighArgs_`].

# Returns

[`EighResult`], whose `eigenvalues` field holds the real eigenvalues in
ascending order and whose `eigenvectors` field holds the matching eigenvector
block; [`EighResult`] documents the field shapes, dtypes, ownership, and the
infallible tuple conversions. The eigenvectors are freshly allocated unless a
mutable or owned input of the standard problem on a CPU BLAS device or CUDA/HIP
is written back, in which case `eigenvectors` is that tensor.

For a standard input, `eigenvalues` has shape `[..., N]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor), while `eigenvectors` has the same
shape as `a`. Generalized results use the broadcast batch shape of `a` and `b`.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements the standard forms for a read-only or an owned `a` and
  the generalized tuple forms; it has no mutable form and no builder form.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form; their builder form accepts
  only the drivers `"evd"` and `"gvd"` ([`EighArgs_`]).
- `DeviceCpuSerial` implements none of them.

# Panics

- the matrix axes of `a` are not square, or the input has fewer than two
  dimensions;
- in the generalized form, `a` and `b` do not share the matrix shape, live on
  different devices, or have batch shapes that do not broadcast in device
  order;
- `eig_type` is not `1`, `2` or `3`;
- on CPU BLAS devices and Faer, `b` is not positive definite, or the driver
  does not converge;
- a builder form is refused at run time, as [`EighArgs_`] documents.

On CUDA/HIP, a non-positive-definite `b` or solver nonconvergence instead
NaN-fills the failed slice and records it in the stream poison slot by default.
With `linalg_check_info`, the call returns `InvalidValue`, which this panic
anchor unwraps.

For a fallible version, use [`eigh_f`].

# Examples

For a symmetric matrix on a row-major Faer device, the default triangle is the
lower one:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let result = rt::linalg::eigh(&a);
println!("{}", result.eigenvalues);
// [ 1 3]
# let lhs = &a % &result.eigenvectors;
# let rhs = &result.eigenvectors % rt::diag(&result.eigenvalues);
# assert!(rt::allclose(&lhs, &rhs, Some(1e-12)));
```

A stack holds one matrix per batch element. The matrix axes are the last two
under [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under [`ColMajor`](rstsr_common::flags::ColMajor), and the eigenvalue axis
of the result follows the same placement:

```rust
# use rstsr::prelude::*;
let data = vec![2.0_f64, 0.0, 0.0, 5.0, 3.0, 0.0, 0.0, 6.0];
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row_device));
let row = rt::linalg::eigh(&a_row);
println!("{}", row.eigenvalues);
// [[ 2 5]
//  [ 3 6]]
println!("{:?}", row.eigenvalues.shape());
// [2, 2]
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
let a_col = rt::asarray((data, [2, 2, 2].f(), &col_device));
let col = rt::linalg::eigh(&a_col);
println!("{}", col.eigenvalues);
// [[ 2 3]
//  [ 5 6]]
println!("{:?}", col.eigenvalues.shape());
// [2, 2]
```

The generalized form takes `b` and an optional problem type:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
let generalized = rt::linalg::eigh((&a, &b));
println!("{}", generalized.eigenvalues);
// [ 0.25 0.75]
let type2 = rt::linalg::eigh((&a, &b, Lower, 2));
println!("{}", type2.eigenvalues);
// [ 4 12]
# // `eig_type = 2` solves `A B v = lambda v`
# let lhs = &a % &b % &type2.eigenvectors;
# let rhs = &type2.eigenvectors % rt::diag(&type2.eigenvalues);
# assert!(rt::allclose(&lhs, &rhs, Some(1e-12)));
```

# Numerical notes

- Eigenvalues are real and sorted in ascending order, each repeated according
  to its multiplicity; LAPACK documents ascending order for `SYEV`, `SYEVD`,
  `SYGV` and `SYGVD`, and Faer sorts the eigenvalues of its self-adjoint
  eigen-decomposition in nondecreasing order.
- For the standard problem the eigenvector columns are orthonormal: `v^H v = I`
  for complex input and `v^T v = I` for real input. For the generalized problem
  they satisfy `A v = λ B v` (`eig_type = 1`), `A B v = λ v` (`2`), or
  `B A v = λ v` (`3`); the columns are `B`-orthonormal for types 1 and 2 and
  `inv(B)`-orthonormal for type 3, using the conjugate transpose for complex
  input. RSTSR passes the driver result through without rescaling.
- Eigenvectors are not unique. The sign of a real eigenvector, the phase of a
  complex one, and the basis chosen inside the eigenspace of a repeated
  eigenvalue are backend choices, so eigenvector blocks must not be compared
  elementwise across runs, devices, or drivers. Compare the spectrum, the
  standard-problem residual `A v - v diag(w)`, and the appropriate orthogonality
  relation instead.
- Backends differ in how they treat a nonzero imaginary part on the diagonal of
  a complex input:
  - CPU BLAS (LAPACK) uses the real part.
  - Faer's generalized form mirrors the selected triangle of `a` and realifies
    `a`'s diagonal; `b` is not canonicalized.
  - RSTSR canonicalizes nothing in Faer's standard forms: faer 0.24.4
    tridiagonalizes the selected triangle with the complex diagonal as supplied
    and extracts the diagonal's real part only when the tridiagonal problem is
    formed, so a nonzero imaginary diagonal is not discarded beforehand and must
    not be assumed to have no effect.
  - HIP zeroes the imaginary part of `a`'s diagonal before the standard solve
    and before the generalized solve on its legacy route only (never for `b`).
  - CUDA canonicalizes nothing.

Pass exactly Hermitian input.

- Requesting eigenvalues only runs a different code path than requesting
  eigenvectors, so [`eigvalsh`] and `eigh` may differ at the level of rounding.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.eigh(x, /)`
  ([`array_api.linalg.eigh`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.eigh.html))
- NumPy: `numpy.linalg.eigh(a, UPLO='L')`
  ([`numpy.linalg.eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html))
- SciPy: `scipy.linalg.eigh(a, b=None, *, lower=True, eigvals_only=False, ...)`
  ([`scipy.linalg.eigh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html))
- RSTSR: `rt::linalg::eigh(args)`

Differences a caller porting code should know:

- Default triangle: NumPy defaults to `UPLO='L'` and SciPy to `lower=True`,
  while RSTSR derives it from the device default order ([`Lower`](rstsr_common::flags::Lower) under
  [`RowMajor`](rstsr_common::flags::RowMajor), [`Upper`](rstsr_common::flags::Upper) under [`ColMajor`](rstsr_common::flags::ColMajor)).
- NumPy and Array API have no generalized form, and Array API also has no
  `uplo` parameter. The generalized problem and `eig_type` follow the LAPACK
  `ITYPE` convention of `SYGV`/`SYGVD`, which SciPy also exposes.
- Driver defaults and values: RSTSR defaults to `evd` for the standard problem
  and `gvd` for the generalized one, and implements neither SciPy's `evr`/`evx`
  nor `gvx`; SciPy defaults to `evr` and `gvd` (`scipy/linalg/_decomp.py`,
  verified at SciPy commit `dcd1437`), and NumPy's `eigh` calls
  `_syevd`/`_heevd`, the same divide-and-conquer driver as the RSTSR default.
  The accepted names are listed on [`EighArgs_`].
- SciPy computes a subset through `subset_by_index`/`subset_by_value`; the
  RSTSR builder accepts both fields but refuses them at run time.
- In-place work: SciPy's `overwrite_a`/`overwrite_b` default to `False` and are
  opt-in hints: SciPy documents that the routine may work in place and silently
  copies when the input is not a writeable 2-D F-contiguous LAPACK array. RSTSR
  has no such flag: mutation is selected by the Rust ownership of the argument,
  and a mutable or owned standard-form `a` receives the eigenvectors on a
  successful call, including through a per-slice work buffer for a non-contiguous
  mutable view. The analogy stops there; an owned `a` on Faer is consumed but returns
  freshly allocated outputs, with no output aliasing.
- Stacking: NumPy and Array API use innermost matrix axes with shape
  `(..., M, M)`, and SciPy is batch capable since 1.16.0. In RSTSR the position
  of the matrix axes follows the device default order.
- Ordering: Array API 2025.12 leaves eigenvalue sort order implementation-
  dependent; RSTSR returns eigenvalues in ascending order.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html)
- [`scipy.linalg.eigh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html)

## Related functions in RSTSR

- [`eigvalsh`]: the eigenvalues alone, with the same problems and shape rules.
- [`eig`], [`eigvals`]: the non-symmetric eigenproblem.
- [`cholesky`]: the factorization behind the generalized form.
- [`EighResult`], [`EighArgs`], [`EighArgs_`].

## Variants of this function

- [`eigh_f`]: the fallible version.
- [`EighAPI`]: the dispatch trait that selects the implementation.
