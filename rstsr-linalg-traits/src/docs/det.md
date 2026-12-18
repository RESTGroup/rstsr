Computes the determinant of a square matrix, or of every matrix of a stack.

`det` returns the determinant of each square matrix slice of `a`. For a single
matrix the result is a 0-d tensor; for a stack it has the batch shape.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor).

The same shape can therefore describe square matrices under one order and a
non-square matrix under the other. See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes. Every stack element is treated independently; batch axes
  are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched.
  - Mutable view or owned `Tensor` on CPU BLAS devices and CUDA/HIP: used as
    scratch by the LU factorization and not written back. A mutable view whose
    layout matches the device order is overwritten with the factors; a mutable
    view of the other layout is factored in a work buffer and left untouched. The
    result is always freshly allocated.
  - Owned `Tensor` on Faer: consumed, and the result is freshly allocated.

# Returns

A freshly allocated tensor with the dtype of `a` and the batch shape of `a`: a
0-d tensor for a single matrix, and one determinant per stack element otherwise.
Read a 0-d result with `to_scalar`.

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
  square;
- on CPU BLAS devices, a matrix is exactly singular: the LAPACK `GETRF` routine
  reports a zero pivot, and the call returns `InvalidValue`.

On Faer a singular matrix is not an error: the result can be zero, a negative
zero, or `NaN`, depending on where the zero pivot falls. On CUDA/HIP, a singular
matrix instead NaN-fills the failed slice and records it in the stream poison
slot by default. With `linalg_check_info`, the call returns `InvalidValue`,
which this panic anchor unwraps.

For a fallible version, use [`det_f`].

# Examples

For a single matrix the determinant is a 0-d tensor, not a Rust scalar:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
let d = rt::linalg::det(&a);
println!("{d}");
// -2
println!("{:?}", d.shape());
// []
# assert_eq!(d.ndim(), 0);
# assert_eq!(d.to_scalar(), 1.0 * 4.0 - 2.0 * 3.0);
```

A stack returns one determinant per batch element:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let data = vec![1.0_f64, 2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 2.0];
let a = rt::asarray((data, [2, 2, 2].c(), &device));
let dets = rt::linalg::det(&a);
println!("{dets}");
// [ -2 4]
println!("{:?}", dets.shape());
// [2]
# assert_eq!(rt::linalg::det(&a.i((0, .., ..))).to_scalar(), -2.0);
```

The shape `[2, 2, 3]` is three 2x2 matrices under
[`ColMajor`](rstsr_common::flags::ColMajor), with batch shape `[3]`, and one
non-square 2x3 matrix under [`RowMajor`](rstsr_common::flags::RowMajor):

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
# let col_data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let d_col = rt::linalg::det(&a_col);
println!("{:?}", d_col.shape());
// [3]
# assert_eq!(format!("{d_col}"), "[ -2 4 4]");
// the same shape under RowMajor is not square
# let ns = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
# assert!(rt::linalg::det_f(ns.view()).is_err());
```

# Numerical notes

- CPU BLAS devices factor each matrix with LAPACK `?GETRF` and compute the
  determinant as `sign * exp(logabsdet)`. Because of the logarithm and the
  exponential, an integer determinant can come back with rounding in the last
  digits. CUDA/HIP use the vendor factorization with the same formula, and Faer
  uses its own LU determinant.
- An `N = 0` matrix has determinant `1`; an empty batch returns an empty result
  without a driver call.
- No finite check is performed.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.det(x, /)`
  ([`array_api.linalg.det`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.det.html))
- NumPy: `numpy.linalg.det(a, /)`
  ([`numpy.linalg.det`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html))
- SciPy: `scipy.linalg.det(a, overwrite_a=False, check_finite=True)`
  ([`scipy.linalg.det`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.det.html))
- RSTSR: `rt::linalg::det(a)`

Differences a caller porting code should know:

- Result kind: NumPy and SciPy return a scalar for a 2-D input, while RSTSR
  returns a 0-d tensor, as the Array API requires.
- Singular matrices: NumPy and the Array API return `0` for a singular matrix.
  RSTSR reports it instead: CPU BLAS devices raise, CUDA/HIP poison the failed
  slice by default, and only Faer returns a value (see `# Panics`).
- In-place work: SciPy's `overwrite_a` is an opt-in hint, while RSTSR selects
  scratch use by the Rust ownership of the argument.
- RSTSR has no `check_finite` option, and accepts only `f32`, `f64` and their
  complex counterparts.
- Stacking: NumPy and the Array API use innermost matrix axes with shape
  `(..., M, M)`. In RSTSR the position of the matrix axes follows the device
  default order.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.det`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html)
- [`scipy.linalg.det`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.det.html)

## Related functions in RSTSR

- [`slogdet`]: the sign and the logarithm of the absolute value, which stay
  finite for large or small determinants.
- [`lu`], [`lu_factor`]: the factorization the determinant is computed from.

## Variants of this function

- [`det_f`]: the fallible version.
- [`DetAPI`]: the dispatch trait that selects the implementation.
