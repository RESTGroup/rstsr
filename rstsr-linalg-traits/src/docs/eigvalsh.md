Returns the eigenvalues of a real symmetric or complex Hermitian matrix, or a stack of such matrices.

Computes the eigenvalues of `a` without the eigenvectors. It solves the same
standard and generalized problems as [`eigh`], with the same shape, matrix-axis,
batching, triangle, and numerical rules; this page documents what differs:

- the return value is a plain tensor of eigenvalues, not an [`EighResult`], and
  no eigenvector block is produced;
- on CPU BLAS devices and CUDA/HIP a mutable or owned input is scratch, not an
  output: its contents after the call are unspecified;
- the builder form requires `eigvals_only(true)`, because the field defaults to
  `false`;
- the generalized tuple forms and the builder form exist on CPU BLAS devices
  and CUDA/HIP, not on Faer, which implements the standard forms only.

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

- `eigvalsh(a)`: standard problem, triangle from the device default order.
- `eigvalsh((a, uplo))`: standard problem, explicit triangle.
- `eigvalsh((a, b))`, `eigvalsh((a, b, uplo))`,
  `eigvalsh((a, b, uplo, eig_type))`: generalized problem, with `eig_type = 1`
  unless it is given, on CPU BLAS devices and CUDA/HIP.
- `eigvalsh(args)`: the [`EighArgs`] builder or the built [`EighArgs_`] record
  with `eigvals_only(true)`, an alternative spelling of the two problems with
  2-D operands and explicit driver and option fields.

Every form returns a plain tensor of eigenvalues; the builder form takes its
fields from [`EighArgs_`].

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes.
  - Read-only `a` (`&TensorAny` or a view): left untouched.
  - Mutable view on CPU BLAS devices and CUDA/HIP: scratch. The driver may
    overwrite it, so its contents after the call are unspecified and must not be
    read.
  - Owned `Tensor`: consumed. On Faer the eigenvalues are freshly allocated; on
    CPU BLAS devices and CUDA/HIP the tensor is scratch in the same way.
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
- `args` (builder form): `eigvals_only` must be `true`; the other fields, their
  defaults, and the refusals are documented on [`EighArgs_`].

# Returns

A tensor of the real eigenvalues of every input matrix, in ascending order, each
repeated according to its multiplicity. The result is always newly allocated,
and its dtype is the real counterpart of the input dtype.

For a single matrix the result is 1-D with one entry per eigenvalue; for a stack
it carries the batch axes plus one eigenvalue axis, which is the last axis under
[`RowMajor`](rstsr_common::flags::RowMajor) and the first under [`ColMajor`](rstsr_common::flags::ColMajor).
A standard input of shape `[..., N, N]` returns `[..., N]` under
[`RowMajor`](rstsr_common::flags::RowMajor), and `[N, N, ...]` returns `[N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor); generalized results use the broadcast
batch shape of `a` and `b`.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements the standard forms for a read-only or an owned `a`; it
  has no mutable form, no generalized form, and no builder form.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL` and `DeviceAccelerate` implement every form.
- `DeviceKML` implements every form, but its tuple forms accept 2-D inputs only
  and reject a stack with `InvalidLayout`; its builder form is 2-D by type, like
  every other builder form.
- `DeviceCuda` and `DeviceHip` implement every form; their builder form accepts
  only the drivers `"evd"` and `"gvd"` ([`EighArgs_`]).
- `DeviceCpuSerial` implements none of them.

# Panics

- the matrix axes of `a` are not square, or the input has fewer than two
  dimensions;
- in the generalized form, `a` and `b` do not share the matrix shape, live on
  different devices, or have batch shapes that do not broadcast in device
  order;
- `eig_type` is not `1`, `2` or `3`. The tuple forms validate it, and KML's
  specialized implementation reports an invalid value as `InvalidLayout` rather
  than `InvalidValue`;
- on CPU BLAS devices, `b` is not positive definite;
- on CPU BLAS devices and Faer, the driver does not converge;
- a builder form is refused at run time, as [`EighArgs_`] documents.

On CUDA/HIP, a non-positive-definite `b` or solver nonconvergence instead
NaN-fills the failed slice and records it in the stream poison slot by default.
With `linalg_check_info`, the call returns `InvalidValue`, which this panic
anchor unwraps.

For a fallible version, use [`eigvalsh_f`].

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

The generalized problem and the builder form are demonstrated on [`eigh`] and
[`EighArgs`]; the examples here cover the eigenvalues-only return and the two
device orders.

# Numerical notes

- The eigenvalues are real and sorted in ascending order, each repeated
  according to its multiplicity; the ordering and the generalized problem types
  are the same as in [`eigh`].
- No eigenvectors are computed, so the sign, phase, and basis non-uniqueness
  that [`eigh`] documents does not apply to the return value.
- Requesting eigenvalues only runs a different code path than requesting
  eigenvectors, so these values may differ from the eigenvalues of [`eigh`] at
  the level of rounding.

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
- Drivers: RSTSR defaults to `evd` and `gvd`, and SciPy defaults to `evr` and
  `gvd` (verified at SciPy commit `dcd1437`); the accepted names are listed on
  [`EighArgs_`].
- Subsets: the builder accepts `subset_by_index` and `subset_by_value` but
  refuses them at run time.
- Stacking: NumPy and Array API use innermost matrix axes with shape
  `(..., M, M)`. RSTSR follows the device default order. SciPy is batch capable
  since 1.16.0.
- Ordering: Array API 2025.12 leaves eigenvalue sort order implementation-
  dependent; RSTSR returns eigenvalues in ascending order.
- Eigenvalues-only spelling: SciPy uses the same subset and driver options as
  `eigh`, whereas the RSTSR builder form additionally requires
  `eigvals_only(true)`.
- In-place work: SciPy's `overwrite_a`/`overwrite_b` are opt-in hints with a
  silent-copy fallback, while RSTSR selects mutation by Rust ownership; see
  [`eigh`] for the full comparison. Here a mutable or owned `a` is scratch, and
  no eigenvector block is produced.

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
