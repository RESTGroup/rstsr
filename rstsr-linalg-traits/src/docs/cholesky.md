Computes the Cholesky factorization of a Hermitian (or real symmetric) positive-definite matrix, or a stack of such matrices.

`cholesky` reads only the triangle of `a` named by `uplo` and returns the factor of
that triangle in the same shape:

- [`Lower`](rstsr_common::flags::Lower) gives `A = L Lᴴ` with a lower-triangular `L`;
- [`Upper`](rstsr_common::flags::Upper) gives `A = Uᴴ U` with an upper-triangular `U`.

For a complex input the transpose is the conjugate transpose. The other triangle
of the result is zero, and the input is not checked for symmetry or positive
definiteness beyond what the factorization itself detects.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- an omitted `uplo` resolves to [`Lower`](rstsr_common::flags::Lower) under
  [`RowMajor`](rstsr_common::flags::RowMajor) and [`Upper`](rstsr_common::flags::Upper) under
  [`ColMajor`](rstsr_common::flags::ColMajor).

A stack of `N`-by-`N` matrices therefore has shape `[..., N, N]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[N, N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor). See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `cholesky(a)`: the triangle follows the device default order.
- `cholesky((a, uplo))`: an explicit triangle. The second element may also be an
  `Option<FlagUpLo>`, where `None` selects the default.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes. Every stack element is factored independently; batch axes
  are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched, and the factor is
    freshly allocated.
  - Mutable view or owned `Tensor` on CPU BLAS devices and CUDA/HIP: factored in
    place and returned as the result. A matrix slice in `c_prefer` or `f_prefer`
    (`ld` gaps allowed) is factored in place even when its order differs from
    the device default; only a slice matching neither preference runs in a
    per-slice work buffer written back into it. A zero-stride (broadcast) batch
    axis is rejected with `InvalidLayout`.
  - Owned `Tensor` on Faer: consumed, and the factor is freshly allocated.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) or [`Upper`](rstsr_common::flags::Upper), the triangle that is
  read. When omitted it follows the device default order, as stated in the
  notice above.

# Returns

The factor tensor, with the shape and dtype of `a`. The factor sits in the
`uplo` triangle and the other triangle is zero. The result is freshly allocated
for a read-only input, and for an owned Faer input; a mutable or owned input on
a CPU BLAS device or CUDA/HIP is returned as the result.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements every form for a read-only or an owned `a`; it has no
  mutable form.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceCpuSerial` implements none of them.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square;
- on CPU BLAS devices, `a` is not positive definite: the LAPACK `POTRF` routine
  reports the order of the leading minor that failed, and the call returns
  `InvalidValue`;
- on Faer, `a` is not positive definite: the call returns `FaerError`.

On CUDA/HIP, a matrix that is not positive definite instead NaN-fills the failed
slice and records it in the stream poison slot by default. With
`linalg_check_info`, the call returns `InvalidValue`, which this panic anchor
unwraps.

For a fallible version, use [`cholesky_f`].

# Examples

For a row-major Faer device, the default triangle is the lower one:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0], [3, 3].c(), &device));
let l = rt::linalg::cholesky(&a);
println!("{l}");
// [[ 2 0 0]
//  [ 1 2 0]
//  [ 0 1 2]]
# assert!(rt::allclose(&(&l % &l.t()), &a, Some(1e-12)));
```

The same values give the lower factor under [`RowMajor`](rstsr_common::flags::RowMajor) and the upper
factor under [`ColMajor`](rstsr_common::flags::ColMajor), because the omitted triangle follows the
device default order:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
let a_row = rt::asarray((vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0], [3, 3].c(), &row_device));
let a_col = rt::asarray((vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0], [3, 3].c(), &col_device));
let row = rt::linalg::cholesky(&a_row);
let col = rt::linalg::cholesky(&a_col);
println!("{row}");
// [[ 2 0 0]
//  [ 1 2 0]
//  [ 0 1 2]]
println!("{col}");
// [[ 2 1 0]
//  [ 0 2 1]
//  [ 0 0 2]]
```

# Numerical notes

- Only the `uplo` triangle of `a` is read. The values in the other triangle do
  not affect the factor, and no symmetry check is performed.
- CPU BLAS devices call LAPACK `?POTRF`, CUDA/HIP call the vendor `potrf`, and
  Faer uses its own Cholesky factorization. All of them detect a leading minor
  that is not positive definite without pivoting.
- For a complex input, the imaginary part of the diagonal is not validated;
  LAPACK uses the real part of the diagonal (Netlib LAPACK `cpotrf2.f`,
  commit `6ec7f2bc4`).
- An `N = 0` slice and an empty batch return empty results without a driver
  call.
- No finite check is performed. A `NaN` or infinite entry reaches the backend
  routine unchanged.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.cholesky(x, /, *, upper=False)`
  ([`array_api.linalg.cholesky`](https://data-apis.org/array-api/latest/API_specification/extensions/linear_algebra_functions.html))
- NumPy: `numpy.linalg.cholesky(a, /, *, upper=False)`
  ([`numpy.linalg.cholesky`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html))
- SciPy: `scipy.linalg.cholesky(a, lower=False, overwrite_a=False, check_finite=True)`
  ([`scipy.linalg.cholesky`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cholesky.html))
- RSTSR: `rt::linalg::cholesky(args)`

Differences a caller porting code should know:

- Default triangle: NumPy and the Array API default to the lower factor and
  SciPy to the upper one, while RSTSR derives it from the device default order
  ([`Lower`](rstsr_common::flags::Lower) under [`RowMajor`](rstsr_common::flags::RowMajor),
  [`Upper`](rstsr_common::flags::Upper) under [`ColMajor`](rstsr_common::flags::ColMajor)).
- The triangle is a [`FlagUpLo`](rstsr_common::flags::FlagUpLo) value rather than a boolean.
- In-place work: SciPy's `overwrite_a` is an opt-in hint, while RSTSR selects
  mutation by the Rust ownership of the argument. A mutable or owned input on a
  CPU BLAS device or CUDA/HIP receives the factor, including through a work
  buffer for an off-order mutable view.
- RSTSR has no `check_finite` option, and its failure policy on CUDA/HIP differs
  from the error raised on CPU BLAS devices (see `# Panics`).
- Stacking: NumPy and the Array API use innermost matrix axes with shape
  `(..., M, M)`. In RSTSR the position of the matrix axes follows the device
  default order.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.cholesky`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html)
- [`scipy.linalg.cholesky`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cholesky.html)

## Related functions in RSTSR

- [`cho_factor`]: the same factorization with the triangle flag returned, in
  the packed form that [`cho_solve`] takes.
- [`solve_symmetric`]: solves a symmetric or Hermitian system without requiring
  positive definiteness.
- [`ldl`]: the indefinite symmetric factorization.

## Variants of this function

- [`cholesky_f`]: the fallible version.
- [`CholeskyAPI`]: the dispatch trait that selects the implementation.
