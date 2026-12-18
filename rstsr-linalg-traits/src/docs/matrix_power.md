Raises a square matrix to an integer power, or every matrix of a stack to that power.

`matrix_power` returns `a^n` for each square matrix slice of `a`. The exponent
`n` is an `isize`:

- `n = 0` gives the identity matrix of the same shape and dtype, whatever `a`
  is;
- `n > 0` raises `a` to `n` by repeated squaring;
- `n < 0` inverts `a` once and raises the inverse to `|n|`.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor), and the result keeps the input
  shape.

The same shape can therefore describe square matrices under one order and a
non-square matrix under the other. See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes. Every stack element is raised independently; batch axes
  are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched, and the power is
    freshly allocated.
  - Mutable view or owned `Tensor` on CPU BLAS devices and CUDA/HIP: raised in
    place and returned as the result. When its layout does not match the device
    order, the power is computed in a contiguous work buffer that is written
    back into it.
  - Owned `Tensor` on Faer: consumed, and the power is freshly allocated.
- `n`: the exponent, of type `isize`. An integer literal infers that type; a
  variable of another integer type does not compile.

# Returns

The power, with the shape and dtype of `a`. It is freshly allocated for a
read-only input and for an owned Faer input; a mutable or owned input on a CPU
BLAS device or CUDA/HIP is returned holding the power.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements the read-only, view and owned forms; it has no mutable
  form.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceCpuSerial` implements none of them.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square. The shape is validated before the exponent is applied, so a
  non-square input fails even for `n = 0`;
- on CPU BLAS devices, `n < 0` and a matrix is exactly singular: the inversion
  of the base reports a zero pivot, and the call returns `InvalidValue`. The
  content of a mutable or owned input is then unspecified.

On Faer, `n < 0` on a singular matrix is not an error: the result can contain
infinite or `NaN` entries. On CUDA/HIP, the same case NaN-fills the failed slice
and records it in the stream poison slot by default. With `linalg_check_info`,
the call returns `InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`matrix_power_f`].

# Examples

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 1.0, 0.0, 1.0], [2, 2].c(), &device));
let identity = rt::linalg::matrix_power((&a, 0));
println!("{identity}");
// [[ 1 0]
//  [ 0 1]]
let n: isize = 10;
let p10 = rt::linalg::matrix_power((&a, n));
println!("{p10}");
// [[ 1 10]
//  [ 0 1]]
let p_neg2 = rt::linalg::matrix_power((&a, -2));
println!("{p_neg2}");
// [[ 1 -2]
//  [ 0 1]]
# let p2 = rt::linalg::matrix_power((&a, 2));
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert!(rt::allclose(&(&p_neg2 % &p2), &eye, Some(1e-12)));
```

The shape `[2, 2, 3]` is three 2x2 matrices under
[`ColMajor`](rstsr_common::flags::ColMajor), whose last slice is the 2x2
identity for `n = 0`, and one non-square 2x3 matrix under
[`RowMajor`](rstsr_common::flags::RowMajor):

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
# let data = vec![1.0_f64, 0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 1.0];
let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
let p_col = rt::linalg::matrix_power((&a_col, 0));
println!("{:?}", p_col.shape());
// [2, 2, 3]
println!("{}", p_col.i((.., .., 0)));
// [[ 1 0]
//  [ 0 1]]
# assert_eq!(format!("{:?}", p_col.shape()), "[2, 2, 3]");
# assert_eq!(format!("{}", p_col.i((.., .., 0))), "[[ 1 0]\n [ 0 1]]");
// the same shape under RowMajor is not square, even for n = 0
# let ns = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
# assert!(rt::linalg::matrix_power_f((ns.view(), 0)).is_err());
```

# Numerical notes

- A large exponent costs a logarithmic number of matrix products, so
  `matrix_power((a, 10))` and ten explicit products agree up to rounding.
- A negative power inverts the base with the same routine as [`inv`], so its
  rounding follows that device: Faer can return values such as
  `5.000000000000005` where a CPU BLAS device returns an exact integer.
- A singular base is only a problem for `n < 0`. `n = 0` and `n > 0` return
  their result for any square matrix.
- An `N = 0` matrix and an empty batch return empty results.
- No finite check is performed.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.matrix_power(x, n, /)`
  ([`array_api.linalg.matrix_power`](https://data-apis.org/array-api/latest/API_specification/extensions/linear_algebra_functions.html))
- NumPy: `numpy.linalg.matrix_power(a, n)`
  ([`numpy.linalg.matrix_power`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_power.html))
- RSTSR: `rt::linalg::matrix_power((a, n))`

Differences a caller porting code should know:

- Exponent type: NumPy and the Array API accept an arbitrary-precision integer,
  and NumPy raises a `TypeError` at run time for a non-integer exponent. RSTSR
  takes an `isize`, so the exponent is a compile-time type, and the call is a
  tuple.
- Singular base with `n < 0`: NumPy raises. RSTSR reports it on CPU BLAS
  devices and on CUDA/HIP with `linalg_check_info`, while Faer returns
  non-finite entries and CUDA/HIP poison the failed slice by default (see
  `# Panics`).
- Input dtype: NumPy accepts integer and boolean inputs and keeps their dtype
  for `n >= 0`; the inversion for `n < 0` promotes to floating point (NumPy
  v2.5.2, `numpy/linalg/_linalg.py`). RSTSR accepts only `f32`, `f64` and their
  complex counterparts.
- Stacking: NumPy and the Array API use innermost matrix axes with shape
  `(..., M, M)`. In RSTSR the position of the matrix axes follows the device
  default order.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.matrix_power`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_power.html)

## Related functions in RSTSR

- [`inv`]: the inverse used for a negative exponent.

## Variants of this function

- [`matrix_power_f`]: the fallible version.
- [`MatrixPowerAPI`]: the dispatch trait that selects the implementation.
