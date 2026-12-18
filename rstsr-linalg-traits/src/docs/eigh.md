Returns the eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix, or a stack of such matrices.

Computes the eigenvalues and the matching eigenvectors of `a`. Two problems are
supported:

- the standard problem `A v = λ v`;
- the generalized problem, which additionally takes a symmetric/Hermitian
  positive-definite `b` and a problem type `eig_type` (the LAPACK `ITYPE` of
  `SYGV`/`SYGVD`): `1` solves `A v = λ B v` (the default), `2` solves
  `A B v = λ v`, and `3` solves `B A v = λ v`.

Only the triangle of `a` (and of `b`) named by `uplo` is read; the other
triangle is ignored. For a single matrix, `eigenvectors[[i, j]]` is component
`i` of the eigenvector belonging to `eigenvalues[[j]]`.

The examples use the `rstsr` facade with features `linalg` and `faer`; examples
using `DeviceOpenBLAS` additionally require `openblas`. `DeviceFaer` handles the
tuple forms, while `DeviceOpenBLAS` demonstrates the builder, ownership, and
refusal forms because Faer implements neither the builder nor a mutable form.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device: the two matrix axes of a stack are the last two axes
under [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under [`ColMajor`](rstsr_common::flags::ColMajor), the eigenvalue axis of
a stacked result follows the same placement, the batch shapes of `a` and `b`
broadcast in device order, and an omitted `uplo` resolves to [`Lower`](rstsr_common::flags::Lower) under
[`RowMajor`](rstsr_common::flags::RowMajor) and [`Upper`](rstsr_common::flags::Upper) under [`ColMajor`](rstsr_common::flags::ColMajor). See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

For a stack of `N`-by-`N` matrices, `a` has shape `[..., N, N]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[N, N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor).

</div>

# Parameters

- `args`: the input of the call. The accepted spellings are the semantic forms
  listed under `# Overload List`; their ownership is:
  - `a` alone or `(a, uplo)`: read-only when `a` is `&TensorAny` or a view. The
    input is copied into a fresh buffer and left untouched.
  - Faer also accepts an owned `Tensor` for the standard forms, consumes it,
    and returns freshly allocated outputs.
  - On CPU BLAS devices and CUDA/HIP the standard problem also accepts a
    mutable view or an owned tensor: the eigenvectors are written back into
    that tensor, which is then returned as `eigenvectors`. A mutable input
    whose layout does not match the device order is factored in a contiguous
    work buffer that is written back into the input.
  - The generalized tuple forms take read-only `a` and `b`; both results are
    freshly allocated and neither input is modified.
  - The builder form takes 2-D operands only. A mutable `a` receives the
    eigenvectors. A mutable `b` is overwritten with its Cholesky factor when
    its layout matches the device order; an off-order mutable `b` uses a work
    copy and is left untouched.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) or [`Upper`](rstsr_common::flags::Upper), the triangle that is read. When omitted it
  follows the device default order, as stated in the notice above.
- `b`: the second matrix of the generalized problem. It must be symmetric or
  Hermitian, positive definite, on the same device as `a`, and share the matrix
  shape of `a`; only the batch shapes of the two stacks may differ.
- `eig_type`: `1`, `2` or `3`. The tuple forms validate the value. A CPU BLAS
  builder forwards it to LAPACK; CUDA/HIP validate it in their driver layer.
- `driver` (builder form): CPU BLAS accepts `ev`/`evd` for the standard problem
  and `gv`/`gvd` for the generalized one. CUDA/HIP accept only `evd`/`gvd`.
  The defaults are `evd` and `gvd`; see [`EighArgs_`].

# Returns

[`EighResult`], whose `eigenvalues` field holds the real eigenvalues in
ascending order and whose `eigenvectors` field holds the matching eigenvector
block. [`EighResult`] documents the shapes, dtypes, ownership, and the
infallible tuple conversions. The eigenvectors are freshly allocated unless a
mutable or owned CPU BLAS or CUDA/HIP input of the standard problem is written
back, in which case `eigenvectors` is that tensor.

For a standard input with the shapes above, `eigenvalues` has shape `[..., N]`
under `RowMajor` and `[N, ...]` under `ColMajor`, while `eigenvectors` has the
same shape as `a`. Generalized results use the broadcast batch shape of `a` and
`b`.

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

Only the triangle named by `uplo` is read, so an input that is not symmetric
gives the spectrum of the matrix that triangle defines:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 5.0, 1.0, 2.0], [2, 2].c(), &device));
let lower = rt::linalg::eigh((&a, Lower));
println!("{}", lower.eigenvalues);
// [ 1 3]
let upper = rt::linalg::eigh((&a, Upper));
println!("{}", upper.eigenvalues);
// [ -3 7]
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

The batch shapes of `a` and `b` broadcast against each other, so a stack can be
paired with a single 2-D `b`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 8.0], [2, 2, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
let result = rt::linalg::eigh((&a, &b));
println!("{}", result.eigenvalues);
// [[ 0.5 1]
//  [ 1.5 2]]
```

On a CPU BLAS device the builder spells the same problems with explicit fields:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::EighArgs;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let standard = rt::linalg::eigh(EighArgs::default().a(a.view()).build().unwrap());
println!("{}", standard.eigenvalues);
// [ 1 3]
let general = rt::linalg::eigh(EighArgs::default().a(a.view()).b(b.view()).driver("gvd").build().unwrap());
println!("{}", general.eigenvalues);
// [ 0.25 0.75]
```

A mutable input of the standard problem receives the eigenvectors:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let mut a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let result = rt::linalg::eigh(a.view_mut());
println!("{}", result.eigenvalues);
// [ 1 3]
# let v = result.eigenvectors.to_owned();
# drop(result);
# assert!(rt::allclose(&a, &v, Some(1e-12)));
```

The fallible form reports the refusals that the panic version turns into
panics:

```rust
# use rstsr::prelude::*;
# use rstsr_core::prelude_dev::RSTSRError;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
let err = rt::linalg::eigh_f((&a, &b, Lower, 4)).map(|_| ()).unwrap_err();
assert!(matches!(err.inner, RSTSRError::InvalidValue(_)));
```

# Overload List

- `eigh(a)`: standard problem, triangle from the device default order.
- `eigh((a, uplo))`: standard problem, explicit triangle.
- `eigh((a, b))`: generalized problem, default triangle, `eig_type = 1`.
- `eigh((a, b, uplo))`: generalized problem, explicit triangle.
- `eigh((a, b, uplo, eig_type))`: generalized problem, explicit triangle and
  problem type.
- `eigh(args)`: the [`EighArgs`] builder or the built [`EighArgs_`] record on
  CPU BLAS devices and CUDA/HIP, an alternative spelling of the forms above
  with 2-D operands.

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::EighArgs;
# let mut faer = DeviceFaer::default();
# faer.set_default_order(RowMajor);
# let blas = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &faer));
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &faer));
# let expected = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &faer));
# let generalized = rt::asarray((vec![0.25_f64, 0.75], [2].c(), &faer));
let standard = rt::linalg::eigh(&a);
let explicit_uplo = rt::linalg::eigh((&a, Upper));
let general = rt::linalg::eigh((&a, &b));
let general_uplo = rt::linalg::eigh((&a, &b, Lower));
let general_typed = rt::linalg::eigh((&a, &b, Lower, 1));
# let a_blas = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &blas)).into_dim::<Ix2>();
# let expected_blas = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &blas));
let builder = rt::linalg::eigh(EighArgs::default().a(a_blas.view()).build().unwrap());
# assert!(rt::allclose(&standard.eigenvalues, &expected, None));
# assert!(rt::allclose(&explicit_uplo.eigenvalues, &expected, None));
# assert!(rt::allclose(&general.eigenvalues, &generalized, None));
# assert!(rt::allclose(&general_uplo.eigenvalues, &generalized, None));
# assert!(rt::allclose(&general_typed.eigenvalues, &generalized, None));
# assert!(rt::allclose(&builder.eigenvalues, &expected_blas, None));
```

# Numerical notes

- Eigenvalues are real and sorted in ascending order, each repeated according
  to its multiplicity. LAPACK documents ascending order for `SYEV`, `SYEVD`,
  `SYGV` and `SYGVD`, and Faer sorts the eigenvalues of its self-adjoint
  eigen-decomposition in nondecreasing order.
- For the standard problem the eigenvector columns are orthonormal: `v^H v = I`
  for complex input and `v^T v = I` for real input. For the generalized problem
  they satisfy `A v = λ B v` (`eig_type = 1`), `A B v = λ v` (`2`), or
  `B A v = λ v` (`3`). The columns are `B`-orthonormal for types 1 and 2, and
  `inv(B)`-orthonormal for type 3, using the conjugate transpose for complex
  input. RSTSR passes the driver result through without rescaling.
- Eigenvectors are not unique. The sign of a real eigenvector, the phase of a
  complex one, and the basis chosen inside the eigenspace of a repeated
  eigenvalue are backend choices, so eigenvector blocks must not be compared
  elementwise across runs, devices, or drivers. Compare the spectrum, the
  standard-problem residual `A v - v diag(w)`, and the appropriate
  orthogonality relation instead.
- Input canonicalization is backend-specific. CPU BLAS LAPACK reads only the
  selected triangle and ignores the imaginary diagonal of Hermitian input.
  Faer's generalized form symmetrizes a copy of `a` from the selected triangle
  and takes the real diagonal; no uniform diagonal rule is claimed for Faer's
  standard forms or CUDA. HIP zeroes the imaginary part of `a`'s packed
  diagonal before the standard and generalized solves. Pass exactly Hermitian
  input in every case.
- Requesting eigenvalues only runs a different LAPACK code path than
  requesting eigenvectors, so [`eigvalsh`] and [`eigh`] may differ at the level
  of rounding.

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
- NumPy and Array API have no generalized form. Array API also has no `uplo`
  parameter. The generalized problem and `eig_type` follow the LAPACK `ITYPE`
  convention of `SYGV`/`SYGVD`, which SciPy also exposes.
- Driver defaults and values: CPU BLAS uses `evd` for the standard problem and
  `gvd` for the generalized one, and also accepts `ev` and `gv`. CUDA/HIP use
  the same defaults but accept only `evd` and `gvd`. SciPy defaults to `evr`
  and `gvd` respectively (`scipy/linalg/_decomp.py`, verified at SciPy commit
  `dcd1437`). RSTSR implements neither `evr`/`evx` nor `gvx`, and NumPy's
  `eigh` calls `_syevd`/`_heevd`, the same divide-and-conquer driver as the
  RSTSR default.
- SciPy computes a subset through `subset_by_index`/`subset_by_value`. The
  RSTSR builder accepts both fields but refuses them at run time with
  `UnImplemented`.
- Stacking: NumPy and Array API use innermost matrix axes with shape
  `(..., M, M)`, and SciPy is batch capable since 1.16.0. In RSTSR the position
  of the matrix axes follows the device default order.
- Ordering: Array API 2025.12 leaves eigenvalue sort order implementation-
  dependent; RSTSR returns eigenvalues in ascending order.

# Panics

- the matrix axes of `a` are not square, or the input has fewer than two
  dimensions;
- in the generalized form, `a` and `b` do not share the matrix shape, live on
  different devices, or have batch shapes that do not broadcast in device
  order;
- `eig_type` is not `1`, `2` or `3`: tuple forms validate it, and builder forms
  are rejected by the backend or driver;
- on CPU BLAS devices and Faer, `b` is not positive definite;
- on CPU BLAS devices and Faer, the driver does not converge;
- a builder form is refused at run time: unknown driver, a subset request, or
  `eigvals_only = true`.

On CUDA/HIP, a non-positive-definite `b` or solver nonconvergence instead
NaN-fills the failed slice and records it in the stream poison slot by default.
With `linalg_check_info`, the call returns `InvalidValue`, which this panic
anchor unwraps.

For a fallible version, use [`eigh_f`].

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
