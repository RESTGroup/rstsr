Computes the Moore-Penrose pseudoinverse of a matrix, or of every matrix of a stack.

`pinv` returns the pseudoinverse of every matrix slice of `a`, computed from a
singular value decomposition with a tolerance cutoff. Rectangular slices are
accepted, and the result carries the transposed matrix shape.

The cutoff is `atol + rtol * s_max`, where `s_max` is the largest singular value
of that slice: a singular value at or below it counts as zero, and only the
singular values above it enter the pseudoinverse.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor), and the result transposes them:
  an `M`-by-`N` slice gives an `N`-by-`M` one;
- an array tolerance broadcasts against the batch shape in device order.

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `pinv(a)`: the default tolerance, `atol = 0` and `rtol = max(M, N) * eps`.
- `pinv((a, atol, rtol))`: an explicit absolute and relative tolerance, both
  real scalars of the input's real dtype. Every device that implements `pinv`
  implements this form.
- `pinv((a, rtol))`: a relative tolerance alone, spelled as a scalar, a tensor,
  `()` or `None`. This form exists on `DeviceFaer` only; on the CPU BLAS devices
  and on CUDA/HIP it is a compile-time error, and the two scalars of the
  three-argument form are the way to pass a tolerance there.
  [`PinvRtol`] documents the accepted spellings and the device check.

There is no builder form.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  Rectangular slices are accepted, and every stack element is inverted
  independently, so there is no batch broadcasting.
  - The input is only read, in every form and on every device, and there is no
    mutable-input form. Each slice is factored from a copy or a read-only view.
- `atol`, `rtol`: real scalars of the input's real dtype. With an `f32` input a
  bare literal such as `1e-8` infers to `f32`, while a typed `f64` value does
  not convert.
- `rtol` (two-argument form): the [`PinvRtol`] value. An array tolerance must
  live on the same device as `a` and must broadcast to the batch shape in device
  order; in this form `atol` is `0`.

# Returns

[`PinvResult`], whose `pinv` field holds the pseudoinverse of every slice in the
dtype of the input and whose `rank` field is a plain `usize`: the largest
per-matrix rank of the stack, not one rank per matrix. [`PinvResult`] documents
the field shapes and the tuple conversion. Use [`matrix_rank`] when a per-matrix
rank is needed.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements all three forms, for a read-only or an owned `a`.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement the bare and the
  three-argument form.
- `DeviceCuda` and `DeviceHip` implement the bare and the three-argument form.
- `DeviceCpuSerial` implements none of them.

# Panics

- the input has fewer than two dimensions;
- an array tolerance of the two-argument form lives on another device, or its
  shape does not broadcast to the batch shape;
- on the CPU BLAS devices the singular-value driver reports an illegal argument,
  fails to converge or runs out of workspace memory, and on `DeviceFaer` the
  decomposition fails.

On CUDA/HIP a slice whose `GESVD` call fails is NaN-filled and recorded in the
stream poison slot by default. With `linalg_check_info`, the call returns
`InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`pinv_f`].

# Examples

The pseudoinverse of a tall full-column-rank matrix on a row-major Faer device
transposes the matrix shape:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 0.0, 2.0, 0.0, 0.0, 4.0], [3, 2].c(), &device));
let result = rt::linalg::pinv(&a);
println!("pinv:\n{}", result.pinv);
// pinv:
// [[ 0 0.5 0]
//  [ 0 0 0.25]]
println!("pinv shape: {:?}", result.pinv.shape());
// pinv shape: [2, 3]
println!("rank: {}", result.rank);
// rank: 2
# assert_eq!(format!("{}", result.pinv), "[[ 0 0.5 0]\n [ 0 0 0.25]]");
# assert_eq!(format!("{:?}", result.pinv.shape()), "[2, 3]");
# assert_eq!(format!("{}", result.rank), "2");
```

The three-argument form sets the cutoff `atol + rtol * s_max` explicitly. This
example uses `DeviceOpenBLAS`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-4], [3, 3].c(), &device));
let r_default = rt::linalg::pinv(&a);
println!("default rank: {}", r_default.rank);
// default rank: 3
let r_1e3 = rt::linalg::pinv((&a, 0.0_f64, 1e-3_f64));
println!("(a, 0, 1e-3) pinv:\n{}", r_1e3.pinv);
// (a, 0, 1e-3) pinv:
// [[ 0.5 0 0]
//  [ 0 1 0]
//  [ 0 0 0]]
println!("(a, 0, 1e-3) rank: {}", r_1e3.rank);
// (a, 0, 1e-3) rank: 2
# assert_eq!(format!("{}", r_default.rank), "3");
# assert_eq!(format!("{}", r_1e3.pinv), "[[ 0.5 0 0]\n [ 0 1 0]\n [ 0 0 0]]");
# assert_eq!(format!("{}", r_1e3.rank), "2");
```

A stack holds one matrix per batch element, and the batch axes of the result
move with the device default order:

```rust
# use rstsr::prelude::*;
# let mut row = DeviceFaer::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceFaer::default();
# col.set_default_order(ColMajor);
let data = vec![2.0_f64, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0, 2.0];
let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row));
let r_row = rt::linalg::pinv(&a_row);
println!("row-major pinv shape: {:?}", r_row.pinv.shape());
// row-major pinv shape: [3, 2, 2]
println!("row-major pinv[0]:\n{}", r_row.pinv.i((0, .., ..)));
// row-major pinv[0]:
// [[ 0.5 0]
//  [ 0 1]]
let a_col = rt::asarray((data, [2, 2, 3].f(), &col));
let r_col = rt::linalg::pinv(&a_col);
println!("column-major pinv shape: {:?}", r_col.pinv.shape());
// column-major pinv shape: [2, 2, 3]
println!("column-major pinv[0]:\n{}", r_col.pinv.i((.., .., 0)));
// column-major pinv[0]:
// [[ 0.5 0]
//  [ 0 1]]
# assert_eq!(format!("{:?}", r_row.pinv.shape()), "[3, 2, 2]");
# assert_eq!(format!("{:?}", r_col.pinv.shape()), "[2, 2, 3]");
```

# Numerical notes

- The pseudoinverse is the rank-truncated product
  `V_r diag(1 / s_r) U_rᴴ`, where `r` counts the singular values strictly above
  `atol + rtol * s_max`; the tail beyond `r` is zero because it is truncated,
  not because a retained `1 / s` is zeroed.
- The result satisfies the four Moore-Penrose conditions. For a square
  full-rank slice that means `pinv(a) a = I` and `a pinv(a) = I` within
  rounding; for a tall or wide full-rank slice the product on the smaller side
  is the identity and the other one is an orthogonal projection, not the
  identity.
- `rank` is the maximum over the stack. A stack in which one slice is
  rank-deficient and another is full rank reports the full rank, so read
  [`matrix_rank`] when the per-matrix ranks matter.
- An all-zero matrix has `s_max = 0`, so the default cutoff is `0` and no
  singular value is above it: the pseudoinverse is zero and the rank is `0`.
- No validation of the tolerance values is performed: a negative `atol` or
  `rtol` can count the zero singular values as well, and a `NaN` tolerance
  counts none, which gives a zero pseudoinverse and rank `0`.
- A zero-size matrix axis returns a zero-filled `N`-by-`M` pseudoinverse with
  `rank = 0` without calling a driver. An array tolerance of the two-argument
  form is validated before that short-circuit, except on `DeviceFaer` for an
  unbatched zero-size input, which returns before the tolerance shape is
  compared with the batch.
- No finite check is performed on the input, and no Hermitian option exists.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.pinv(x, /, *, rtol=None)`
  ([`array_api.linalg.pinv`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.pinv.html))
- NumPy: `numpy.linalg.pinv(a, rcond=1e-15, hermitian=False, *, rtol=<no value>)`
  ([`numpy.linalg.pinv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html))
- SciPy: `scipy.linalg.pinv(a, *, atol=None, rtol=None, return_rank=False, check_finite=True)`
  ([`scipy.linalg.pinv`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.pinv.html))
- RSTSR: `rt::linalg::pinv(args)`

Differences a caller porting code should know:

- Default tolerance: RSTSR, SciPy and the Array API default to
  `max(M, N) * eps`, while NumPy keeps its legacy `rcond = 1e-15` unless `rtol`
  is passed explicitly.
- Tolerance spelling: NumPy and the Array API take a relative tolerance only.
  SciPy takes `atol` and `rtol` keywords with the same `atol + rtol * s_max`
  cutoff as RSTSR's `pinv((a, atol, rtol))`, which every device that implements
  `pinv` implements; the single-tolerance `pinv((a, rtol))` form exists on
  `DeviceFaer` only.
- Returned rank: NumPy and the Array API return the pseudoinverse alone, and
  SciPy's `return_rank=True` returns one rank per matrix. RSTSR returns
  [`PinvResult`] with a single `usize` rank, the maximum of the stack.
- Tolerance validation: SciPy rejects a negative `atol` or `rtol`, while RSTSR
  does not validate the values.
- Finite checks: SciPy rejects a non-finite input by default through
  `check_finite`, while RSTSR has no equivalent.
- Stacking: NumPy, SciPy and the Array API use innermost matrix axes with shape
  `(..., M, N)`. In RSTSR the position of the matrix axes follows the device
  default order.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.pinv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html)
- [`scipy.linalg.pinv`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.pinv.html)

## Related functions in RSTSR

- [`matrix_rank`]: the per-matrix numerical rank with the same cutoff family.
- [`lstsq`]: the least-squares solve, which reports one rank per matrix.
- [`svd`], [`svdvals`]: the singular values behind the cutoff.
- [`inv`]: the inverse of a square full-rank matrix.
- [`PinvResult`], [`PinvRtol`].

## Variants of this function

- [`pinv_f`]: the fallible version.
- [`PinvAPI`]: the dispatch trait that selects the implementation.
