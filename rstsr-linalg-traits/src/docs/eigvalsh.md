Returns the eigenvalues of a real symmetric or complex Hermitian matrix, or a stack of such matrices.

Computes the eigenvalues of `a` without the eigenvectors. It solves the same
standard and generalized problems as [`eigh`], with the same shape, matrix-axis,
batching, and triangle rules; this page documents what differs. The differences
are:

- the return value is a plain tensor of eigenvalues, not an [`EighResult`], and
  no eigenvector block is produced;
- on CPU BLAS devices and CUDA/HIP a mutable or owned input is scratch, not an
  output: its contents after the call are unspecified;
- the builder form requires `eigvals_only(true)`, because the field defaults to
  `false`;
- the generalized tuple forms and the builder form exist on CPU BLAS devices
  and CUDA/HIP, not Faer; `DeviceFaer` implements the standard forms.

`DeviceKML` provides a specialized `eigvalsh` implementation for 2-D inputs
only.

The examples use the `rstsr` facade with features `linalg` and `faer`; examples
using `DeviceOpenBLAS` additionally require `openblas`. `DeviceFaer` handles
the standard tuple forms, while `DeviceOpenBLAS` demonstrates the builder,
scratch, and refusal forms.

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

- `args`: the input of the call, in one of the spellings listed under
  `# Overload List`. Ownership:
  - `a` alone or `(a, uplo)`: read-only when `a` is `&TensorAny` or a view. The
    input is left untouched.
  - Faer also accepts an owned `Tensor` for the standard forms, consumes it,
    and returns a freshly allocated eigenvalue tensor.
  - On CPU BLAS devices and CUDA/HIP a mutable view or an owned tensor is
    accepted as well, but it is used as scratch: the driver may overwrite it,
    so its contents after the call are unspecified and must not be read.
  - The generalized tuple forms take read-only `a` and `b`; neither input is
    modified.
  - The builder form takes 2-D operands only, and a mutable operand is scratch
    in the same way.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) or [`Upper`](rstsr_common::flags::Upper), the triangle that is read. When omitted it
  follows the device default order, as stated in the notice above.
- `b`: the second matrix of the generalized problem, symmetric or Hermitian and
  positive definite, with the same matrix shape as `a`.
- `eig_type`: `1` solves `A v = λ B v` (the default), `2` solves
  `A B v = λ v`, and `3` solves `B A v = λ v`. The tuple forms validate the
  value. A CPU BLAS builder forwards it to LAPACK; CUDA/HIP validate it in
  their driver layer.
- `driver` (builder form): CPU BLAS accepts `ev`/`evd` for the standard problem
  and `gv`/`gvd` for the generalized one. CUDA/HIP accept only `evd`/`gvd`.
  The defaults are `evd` and `gvd`; see [`EighArgs_`].
- `eigvals_only` (builder form): must be `true`; see [`EighArgs_`].

# Returns

A tensor of the real eigenvalues of every input matrix, in ascending order, each
repeated according to its multiplicity. Its dtype is the real counterpart of the
input dtype. For a single matrix it is 1-D with one entry per eigenvalue; for a
stack it carries the batch axes plus one eigenvalue axis, which is the last axis
under [`RowMajor`](rstsr_common::flags::RowMajor) and the first under [`ColMajor`](rstsr_common::flags::ColMajor). The result is always newly
allocated.

Equivalently, a standard input of shape `[..., N, N]` returns `[..., N]` under
`RowMajor`, and `[N, N, ...]` returns `[N, ...]` under `ColMajor`. Generalized
results use the broadcast batch shape of `a` and `b`.

# Examples

The standard form on a row-major Faer device:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let w = rt::linalg::eigvalsh(&a);
println!("{w}");
// [ 1 3]
println!("{:?}", w.shape());
// [2]
# assert!(rt::allclose(&w, &rt::linalg::eigh(&a).eigenvalues, None));
```

The eigenvalue axis of a stacked result sits where the matrix axes of the input
sit, so the two device orders place it differently:

```rust
# use rstsr::prelude::*;
let data = vec![2.0_f64, 0.0, 0.0, 5.0, 3.0, 0.0, 0.0, 6.0];
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row_device));
let row = rt::linalg::eigvalsh(&a_row);
println!("{row}");
// [[ 2 5]
//  [ 3 6]]
println!("{:?}", row.shape());
// [2, 2]
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
let a_col = rt::asarray((data, [2, 2, 2].f(), &col_device));
let col = rt::linalg::eigvalsh(&a_col);
println!("{col}");
// [[ 2 3]
//  [ 5 6]]
println!("{:?}", col.shape());
// [2, 2]
```

The builder form needs `eigvals_only(true)`, which is not the field default:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::EighArgs;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let standard = rt::linalg::eigvalsh(EighArgs::default().a(a.view()).eigvals_only(true).build().unwrap());
println!("{standard}");
// [ 1 3]
let general = rt::linalg::eigvalsh(
    EighArgs::default().a(a.view()).b(b.view()).eigvals_only(true).build().unwrap(),
);
println!("{general}");
// [ 0.25 0.75]
```

A mutable input is accepted and used as scratch:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let mut a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let w = rt::linalg::eigvalsh(a.view_mut());
println!("{w}");
// [ 1 3]
```

The fallible form reports the refusals:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::EighArgs;
# use rstsr_core::prelude_dev::RSTSRError;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let args = EighArgs::default().a(a.view()).build().unwrap();
let err = rt::linalg::eigvalsh_f(args).map(|_| ()).unwrap_err();
assert!(matches!(err.inner, RSTSRError::InvalidValue(_)));
```

# Overload List

- `eigvalsh(a)`: standard problem, triangle from the device default order.
- `eigvalsh((a, uplo))`: standard problem, explicit triangle.
- `eigvalsh((a, b))`: generalized problem, default triangle, `eig_type = 1`
  on CPU BLAS devices and CUDA/HIP.
- `eigvalsh((a, b, uplo))`: generalized problem, explicit triangle on CPU BLAS
  devices and CUDA/HIP.
- `eigvalsh((a, b, uplo, eig_type))`: generalized problem, explicit triangle
  and problem type on CPU BLAS devices and CUDA/HIP.
- `eigvalsh(args)`: the [`EighArgs`] builder or the built [`EighArgs_`] record
  with `eigvals_only(true)` on CPU BLAS devices and CUDA/HIP, an alternative
  spelling of the forms above with 2-D operands.

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::EighArgs;
# let mut faer = DeviceFaer::default();
# faer.set_default_order(RowMajor);
# let blas = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &faer));
# let expected = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &faer));
let standard = rt::linalg::eigvalsh(&a);
let explicit_uplo = rt::linalg::eigvalsh((&a, Upper));
# let b = rt::asarray((vec![4.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &blas)).into_dim::<Ix2>();
# let a_blas = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &blas)).into_dim::<Ix2>();
# let expected_blas = rt::asarray((vec![1.0_f64, 3.0], [2].c(), &blas));
# let generalized_blas = rt::asarray((vec![0.25_f64, 0.75], [2].c(), &blas));
let general = rt::linalg::eigvalsh((a_blas.view(), b.view()));
let general_uplo = rt::linalg::eigvalsh((a_blas.view(), b.view(), Lower));
let general_typed = rt::linalg::eigvalsh((a_blas.view(), b.view(), Lower, 1));
let builder = rt::linalg::eigvalsh(EighArgs::default().a(a_blas.view()).eigvals_only(true).build().unwrap());
# assert!(rt::allclose(&standard, &expected, None));
# assert!(rt::allclose(&explicit_uplo, &expected, None));
# assert!(rt::allclose(&general, &generalized_blas, None));
# assert!(rt::allclose(&general_uplo, &generalized_blas, None));
# assert!(rt::allclose(&general_typed, &generalized_blas, None));
# assert!(rt::allclose(&builder, &expected_blas, None));
```

# Numerical notes

- The eigenvalues are real and sorted in ascending order, each repeated
  according to its multiplicity; the ordering and the generalized problem types
  are the same as in [`eigh`].
- No eigenvectors are computed, so the sign, phase, and basis non-uniqueness
  that [`eigh`] documents does not apply to the return value.
- Requesting eigenvalues only runs a different LAPACK code path than
  requesting eigenvectors, so these values may differ from the eigenvalues of
  [`eigh`] at the level of rounding.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.eigvalsh(x, /)`
  ([`array_api.linalg.eigvalsh`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.eigvalsh.html))
- NumPy: `numpy.linalg.eigvalsh(a, UPLO='L')`
  ([`numpy.linalg.eigvalsh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html))
- SciPy: `scipy.linalg.eigvalsh(a, b=None, *, lower=True, ...)`
  ([`scipy.linalg.eigvalsh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigvalsh.html))
- RSTSR: `rt::linalg::eigvalsh(args)`

Differences a caller porting code should know:

- Default triangle: RSTSR follows the device order instead of NumPy's
  `UPLO='L'` and SciPy's `lower=True`.
- Generalized problem: `b` and `eig_type` follow the LAPACK `ITYPE`
  convention; NumPy and Array API have no generalized form, and Array API has no
  `uplo` parameter.
- Drivers: CPU BLAS defaults to `evd` and `gvd` and also accepts `ev` and `gv`;
  CUDA/HIP accept only `evd` and `gvd` with the same defaults. SciPy defaults
  to `evr` and `gvd` (verified at SciPy commit `dcd1437`).
- Subsets: the builder accepts `subset_by_index` and `subset_by_value` but
  refuses them at run time with `UnImplemented`.
- Stacking: NumPy and Array API use innermost matrix axes with shape
  `(..., M, M)`. RSTSR follows the device default order. SciPy is batch capable
  since 1.16.0.
- Ordering: Array API 2025.12 leaves eigenvalue sort order implementation-
  dependent; RSTSR returns eigenvalues in ascending order.
- Eigenvalues-only spelling: SciPy uses the same subset and driver options as
  `eigh`, whereas the RSTSR builder form additionally requires
  `eigvals_only(true)`.

# Panics

- the matrix axes of `a` are not square, or the input has fewer than two
  dimensions;
- in the generalized form, `a` and `b` do not share the matrix shape, live on
  different devices, or have batch shapes that do not broadcast in device
  order;
- `eig_type` is not `1`, `2` or `3`: tuple forms validate it, and builder forms
  are rejected by the backend or driver. KML's specialized implementation
  reports this as `InvalidLayout` rather than `InvalidValue`;
- on CPU BLAS devices, `b` is not positive definite;
- on CPU BLAS devices and Faer, the driver does not converge;
- a builder form is refused at run time: unknown driver, a subset request, or
  `eigvals_only = false`.

On CUDA/HIP, a non-positive-definite `b` or solver nonconvergence instead
NaN-fills the failed slice and records it in the stream poison slot by default.
With `linalg_check_info`, the call returns `InvalidValue`, which this panic
anchor unwraps.

For a fallible version, use [`eigvalsh_f`].

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.eigvalsh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html)
- [`scipy.linalg.eigvalsh`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigvalsh.html)

## Related functions in RSTSR

- [`eigh`]: the same problems with the eigenvector block; the reference for
  shapes, axes, batching, and the generalized problem types.
- [`eigvals`], [`eig`]: the non-symmetric eigenproblem.
- [`EighArgs`], [`EighArgs_`], [`EighResult`].

## Variants of this function

- [`eigvalsh_f`]: the fallible version.
- [`EigvalshAPI`]: the dispatch trait that selects the implementation.
