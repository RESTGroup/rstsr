Computes the norm of a matrix, or of every matrix of a stack.

`matrix_norm` reduces the two matrix axes of `a` and returns one real value per
stack element. The order is selected by `ord`; the default is the Frobenius
norm.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- with `keepdims`, the two reduced axes come back as size-one axes in the same
  position.

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `matrix_norm(a)`: the Frobenius norm, without `keepdims`.
- `matrix_norm((a, ord))`: one order.
- `matrix_norm((a, (ord, keepdims)))`: one order and `keepdims`.
- `matrix_norm((a, keepdims))`: a bare `bool` sets `keepdims` with the default
  order.
- `matrix_norm((a, args))`: a [`MatrixNormArgs`] value, or `()` or `None` for
  the defaults.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  Rectangular matrices are accepted. The input is read-only in every form,
  including a mutable view or an owned tensor, and is never modified.
- `ord`: the norm order, given as a [`NormOrd`] value, the string `"fro"` or
  `"nuc"`, an `isize` (a bare integer literal infers `isize`), or an `f64`
  (including `f64::INFINITY` and `f64::NEG_INFINITY`). [`NormOrd`] documents
  the accepted orders; the numeric orders a matrix norm is defined for are
  `1`, `-1`, `2` and `-2`.
- `keepdims` (default `false`): whether the two matrix axes are kept as
  size-one axes in the result.

# Returns

A freshly allocated tensor with the real dtype of `a` and the batch shape of
`a`: a 0-d tensor for a single matrix, and one value per stack element
otherwise. With `keepdims`, the two matrix axes are re-inserted as size-one
axes, so the result keeps the rank of `a`. Read a 0-d result with `to_scalar`.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer`, the CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`,
  `DeviceBLIS`, `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML`, `DeviceCuda`
  and `DeviceHip` implement every form.
- `DeviceCpuSerial` implements none of them.

# Panics

- the input has fewer than two dimensions;
- the order string is not `"fro"` or `"nuc"`: the call returns `InvalidValue`;
- a numeric order other than `1`, `-1`, `2` or `-2`: the call returns
  `InvalidValue`;
- the singular values behind the nuclear and the `±2` orders cannot be
  computed: on CPU BLAS devices the LAPACK `GESDD` routine reports the failure
  as `InvalidValue`, on Faer the call returns `FaerError`, and on CUDA/HIP the
  failed slice is NaN-filled and recorded in the stream poison slot by default
  (an `InvalidValue` with `linalg_check_info`).

For a fallible version, use [`matrix_norm_f`].

# Examples

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
let fro = rt::linalg::matrix_norm(&a);
let nuc = rt::linalg::matrix_norm((a.view(), "nuc"));
let one = rt::linalg::matrix_norm((a.view(), 1));
println!("{fro}");
// 5
println!("{nuc}");
// 7
println!("{one}");
// 4
let kept = rt::linalg::matrix_norm((a.view(), ("nuc", true)));
println!("{kept}");
// [[ 7]]
# assert_eq!(format!("{fro}"), "5");
# assert_eq!(format!("{nuc}"), "7");
# assert_eq!(format!("{one}"), "4");
# assert_eq!(format!("{kept}"), "[[ 7]]");
```

For a stack, the matrix axes and the `keepdims` axes follow the device order:

```rust
# use rstsr::prelude::*;
# let mut row = DeviceFaer::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceFaer::default();
# col.set_default_order(ColMajor);
let data = vec![3.0_f64, 0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 8.0];
let a_row = rt::asarray((data.clone(), [2, 2, 2].c(), &row));
let one = rt::linalg::matrix_norm((a_row.view(), 1));
println!("{one}");
// [ 4 8]
let kept_row = rt::linalg::matrix_norm((a_row.view(), ("fro", true)));
println!("{kept_row}");
// [[[ 5]]
//
//  [[ 10]]]
let a_col = rt::asarray((data, [2, 2, 2], &col));
let fro_col = rt::linalg::matrix_norm((a_col.view(), "fro"));
println!("{fro_col}");
// [ 5 10]
let kept_col = rt::linalg::matrix_norm((a_col.view(), ("fro", true)));
println!("{kept_col}");
// [[[ 5 10]]]
# assert_eq!(format!("{one}"), "[ 4 8]");
# assert_eq!(format!("{kept_row}"), "[[[ 5]]\n\n [[ 10]]]");
# assert_eq!(format!("{fro_col}"), "[ 5 10]");
# assert_eq!(format!("{kept_col}"), "[[[ 5 10]]]");
```

# Numerical notes

With `A` the matrix of one slice:

- `"fro"`: `sqrt(sum |A_ij|^2)` over both matrix axes;
- `"nuc"`: the sum of the singular values;
- `1`: the largest column sum of `|A|`; `-1`: the smallest;
- `inf`: the largest row sum of `|A|`; `-inf`: the smallest;
- `2`: the largest singular value; `-2`: the smallest.

The nuclear and the `±2` orders come from an SVD, so they can differ in the last
digits between devices. The other orders are plain reductions whose summation
order can vary with threading; they are not scaled, so very large or very small
entries can overflow or underflow. A `NaN` entry propagates to the result.

A matrix with a zero-size axis, or an empty batch, gives zero for every order.
This differs from NumPy, which raises for some orders of an empty matrix.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.matrix_norm(x, /, *, keepdims=False, ord='fro')`
  ([`array_api.linalg.matrix_norm`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.matrix_norm.html))
- NumPy: `numpy.linalg.matrix_norm(x, /, *, keepdims=False, ord='fro')`
  ([`numpy.linalg.matrix_norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_norm.html))
- SciPy: `scipy.linalg.norm(a, ord=None, axis=None, keepdims=False, check_finite=True)`
  ([`scipy.linalg.norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.norm.html))
- RSTSR: `rt::linalg::matrix_norm(args)`

Differences a caller porting code should know:

- Matrix axes: NumPy and the Array API always reduce the last two axes. In
  RSTSR the position of the matrix axes, and of the `keepdims` axes, follows
  the device default order.
- Order spellings: NumPy also accepts `'f'` and `None`; RSTSR accepts only
  `"fro"`, `"nuc"` and the numeric orders. RSTSR has no axis argument.
- Empty input: RSTSR returns zero for every order, while NumPy raises for the
  minimum-based orders of an empty matrix.
- SciPy has one `norm` function with an `axis` argument rather than a separate
  matrix norm. RSTSR has no `check_finite` option, and accepts only `f32`,
  `f64` and their complex counterparts.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.matrix_norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_norm.html)
- [`scipy.linalg.norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.norm.html)

## Related functions in RSTSR

- [`vector_norm`]: the norm along chosen axes, with any real order.
- [`matrix_rank`]: a related reduction of the singular values.
- [`NormOrd`], [`MatrixNormArgs`].

## Variants of this function

- [`matrix_norm_f`]: the fallible version.
- [`MatrixNormAPI`]: the dispatch trait that selects the implementation.
