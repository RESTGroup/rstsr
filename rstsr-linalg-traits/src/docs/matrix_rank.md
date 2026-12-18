Computes the numerical rank of a matrix, or of every matrix of a stack.

`matrix_rank` returns the number of singular values of each matrix slice that
are strictly greater than `rtol * s_max`, where `s_max` is the largest singular
value of that slice. Every matrix is ranked from its singular values; there is
no Hermitian fast path.

The bare call `matrix_rank(a)` uses the default tolerance `max(M, N) * eps`, and
`matrix_rank((a, rtol))` takes an explicit one. There is no builder form.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the result has the batch shape only, so its axes are the leading axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the trailing axes under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- an array tolerance broadcasts against that batch shape in device order.

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  Rectangular slices are accepted, and every stack element is ranked
  independently, so there is no batch broadcasting.
  - The input is only read, in every form and on every device, and there is no
    mutable-input form. The singular values are computed from a copy or a
    read-only view.
- `rtol`: the relative tolerance. [`MatrixRankRtol`] documents the value type,
  the defaults, the device check and the broadcast rule.
  - Overloads: a scalar of the input's real type (with an `f32` input a bare
    literal such as `1e-8` infers to `f32`, while a typed `f64` value does not
    convert); a tensor, where a 0-d tensor applies to every matrix and any other
    shape carries one tolerance per matrix; `()` and `None` for the default
    `max(M, N) * eps`; and a [`MatrixRankRtol`] value itself.

# Returns

A freshly allocated tensor of dtype `usize` with the batch shape of the input:
a 0-d tensor for a single matrix, and one rank per stack element otherwise. It
never aliases the input.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements both forms, for a read-only or an owned `a`.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement both forms.
- `DeviceCuda` and `DeviceHip` implement both forms.
- `DeviceCpuSerial` implements neither.

# Panics

- the input has fewer than two dimensions;
- an array tolerance lives on another device, or its shape does not broadcast to
  the batch shape;
- on the CPU BLAS devices the singular-value driver reports an illegal argument,
  fails to converge or runs out of workspace memory, and on `DeviceFaer` the
  singular values cannot be computed.

On CUDA/HIP a slice whose `GESVD` call fails is NaN-filled and recorded in the
stream poison slot by default, which gives a rank of `0` for that slice. With
`linalg_check_info`, the call returns `InvalidValue`, which this panic anchor
unwraps.

For a fallible version, use [`matrix_rank_f`].

# Examples

The default tolerance keeps a small singular value that an explicit `rtol` drops:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1e-8], [2, 2].c(), &device));
let r_default = rt::linalg::matrix_rank(&a);
println!("default rank:\n{r_default}");
// default rank:
// 2
let r_1e7 = rt::linalg::matrix_rank((&a, 1e-7_f64));
println!("rtol 1e-7 rank:\n{r_1e7}");
// rtol 1e-7 rank:
// 1
# assert_eq!(format!("{r_default}"), "2");
# assert_eq!(format!("{r_1e7}"), "1");
```

The same shape means different matrices under the two device orders: `[2, 2, 3]`
holds two 2x3 matrices under [`RowMajor`](rstsr_common::flags::RowMajor) and
three 2x2 matrices under [`ColMajor`](rstsr_common::flags::ColMajor), so the
result has two ranks in one case and three in the other:

```rust
# use rstsr::prelude::*;
# let mut row = DeviceFaer::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceFaer::default();
# col.set_default_order(ColMajor);
let data = vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
let a_row = rt::asarray((data.clone(), [2, 2, 3].c(), &row));
let r_row = rt::linalg::matrix_rank(&a_row);
println!("row-major ranks: {}", r_row);
// row-major ranks: [ 2 1]
println!("row-major ranks shape: {:?}", r_row.shape());
// row-major ranks shape: [2]
let a_col = rt::asarray((data, [2, 2, 3].f(), &col));
let r_col = rt::linalg::matrix_rank(&a_col);
println!("column-major ranks: {}", r_col);
// column-major ranks: [ 1 1 0]
println!("column-major ranks shape: {:?}", r_col.shape());
// column-major ranks shape: [3]
# assert_eq!(format!("{}", r_row), "[ 2 1]");
# assert_eq!(format!("{:?}", r_row.shape()), "[2]");
# assert_eq!(format!("{}", r_col), "[ 1 1 0]");
# assert_eq!(format!("{:?}", r_col.shape()), "[3]");
```

# Elaborated examples

## One tolerance per matrix

An array tolerance carries one value per batch element:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a_row = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1e-8, 1.0, 2.0, 2.0, 4.0, 1.0, 0.0, 0.0, 1.0], [3, 2, 2].c(), &device));
let r_arr = rt::linalg::matrix_rank((&a_row, rt::asarray((vec![1e-7_f64; 3], [3].c(), &device))));
println!("row stack array rtol rank:\n{r_arr}");
// row stack array rtol rank:
// [ 1 1 2]
# assert_eq!(format!("{r_arr}"), "[ 1 1 2]");
```

# Numerical notes

- The comparison is strict: a singular value equal to `rtol * s_max` is not
  counted. The default `rtol` is `max(M, N) * eps`, with `eps` the machine
  epsilon of the input's real dtype, computed per slice.
- A zero-size matrix axis or an empty batch returns zeros of the batch shape
  without calling a driver.
- No validation of the tolerance value is performed: a negative tolerance counts
  the zero singular values as well, and a `NaN` tolerance counts none, which
  gives rank `0`.
- No finite check is performed on the input. A non-finite input usually makes
  the driver fail, as listed under Panics; should a non-finite singular value
  come back instead, the comparison counts nothing and the rank is `0`.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.matrix_rank(x, /, *, rtol=None)`
  ([`array_api.linalg.matrix_rank`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.matrix_rank.html))
- NumPy: `numpy.linalg.matrix_rank(A, tol=None, hermitian=False, *, rtol=None)`
  ([`numpy.linalg.matrix_rank`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html))
- RSTSR: `rt::linalg::matrix_rank(args)`

Differences a caller porting code should know:

- Hermitian fast path: NumPy takes `hermitian=True` and then ranks from the
  eigenvalues. RSTSR always ranks from the singular values.
- Tolerance: RSTSR, the Array API and NumPy's `rtol` default to
  `max(M, N) * eps`, while NumPy's legacy `tol` has its own default. An array
  tolerance in RSTSR must broadcast to the batch shape, whereas NumPy may
  expand the returned shape with it.
- Input rank: NumPy accepts an input with fewer than two dimensions and returns
  `int(not all(A == 0))`; RSTSR requires at least two dimensions.
- Output dtype: RSTSR returns an unsigned `usize` tensor; NumPy returns a signed
  integer scalar or array, and the Array API returns the default integer dtype.
- Stacking: NumPy and the Array API use innermost matrix axes with shape
  `(..., M, N)`. In RSTSR the position of the matrix axes follows the device
  default order.
- SciPy has no `matrix_rank`; `numpy.linalg.matrix_rank` and the Array API are
  the counterparts.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.matrix_rank`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html)

## Related functions in RSTSR

- [`pinv`]: the pseudoinverse, which reports the largest rank of the stack.
- [`svdvals`], [`svd`]: the singular values this function counts.
- [`lstsq`]: the least-squares solve, which reports one rank per matrix.
- [`MatrixRankRtol`].

## Variants of this function

- [`matrix_rank_f`]: the fallible version.
- [`MatrixRankAPI`]: the dispatch trait that selects the implementation.
