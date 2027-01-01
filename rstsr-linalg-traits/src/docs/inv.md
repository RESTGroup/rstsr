Computes the inverse of a square matrix, or of every matrix of a stack.

`inv` returns the multiplicative inverse of each square matrix slice of `a`. The
result has the shape and dtype of `a`.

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
  square matrix axes. Every stack element is inverted independently; batch axes
  are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched, and the inverse is
    freshly allocated.
  - Mutable view or owned `Tensor` on CPU BLAS devices and CUDA/HIP: inverted in
    place and returned as the result. A matrix slice in `c_prefer` or `f_prefer`
    (`ld` gaps allowed) is inverted in place even when its order differs from
    the device default; only a slice matching neither preference runs in a
    per-slice work buffer written back into it. A zero-stride (broadcast) batch
    axis is rejected with `InvalidLayout`.
  - Owned `Tensor` on Faer: consumed, and the inverse is freshly allocated.

# Returns

The inverse, with the shape and dtype of `a`. It is freshly allocated for a
read-only input and for an owned Faer input; a mutable or owned input on a CPU
BLAS device or CUDA/HIP is returned holding the inverse.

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

On Faer a singular matrix is not an error: the SVD-based inverse divides by the
singular values without a rank check, so the result can contain infinite or
`NaN` entries. On CUDA/HIP, a singular matrix instead NaN-fills the failed slice
and records it in the stream poison slot by default. With `linalg_check_info`,
the call returns `InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`inv_f`].

# Examples

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 1.0, 0.0, 1.0], [2, 2].c(), &device));
let inv = rt::linalg::inv(&a);
println!("{inv}");
// [[ 1 -1]
//  [ 0 1]]
println!("{:?}", inv.shape());
// [2, 2]
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert!(rt::allclose(&(&a % &inv), &eye, Some(1e-12)));
# assert!(rt::allclose(&(&inv % &a), &eye, Some(1e-12)));
```

The shape `[2, 2, 3]` is three 2x2 matrices under
[`ColMajor`](rstsr_common::flags::ColMajor), whose last slice is a 2x2 matrix,
and one non-square 2x3 matrix under [`RowMajor`](rstsr_common::flags::RowMajor):

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
# let data = vec![1.0_f64, 0.0, 2.0, -2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 4.0];
let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
let inv = rt::linalg::inv(&a_col);
println!("{:?} {:?}", inv.shape(), inv.i((.., .., 0)).shape());
// [2, 2, 3] [2, 2]
# assert_eq!(format!("{:?} {:?}", inv.shape(), inv.i((.., .., 0)).shape()), "[2, 2, 3] [2, 2]");
// the same shape under RowMajor is not square
# let ns = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
# assert!(rt::linalg::inv_f(ns.view()).is_err());
```

# Numerical notes

- CPU BLAS devices invert with LAPACK `?GETRF` followed by `?GETRI`; CUDA/HIP
  factorize and then solve against an identity matrix, because cuSOLVER has no
  `GETRI`; Faer builds the inverse from a full SVD.
- The backends round differently. For an integer-valued inverse, Faer can
  return values such as `1.0000000000000004`, and a CPU BLAS device can print a
  negative zero where Faer prints zero. Compare inverses numerically rather
  than by their printed form.
- No condition number is estimated and no warning is issued for an
  ill-conditioned matrix.
- An `N = 0` matrix and an empty batch return empty results without a driver
  call.
- No finite check is performed.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.inv(x, /)`
  ([`array_api.linalg.inv`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.inv.html))
- NumPy: `numpy.linalg.inv(a, /)`
  ([`numpy.linalg.inv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html))
- SciPy: `scipy.linalg.inv(a, overwrite_a=False, check_finite=True, *, assume_a=None, lower=False)`
  ([`scipy.linalg.inv`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.inv.html))
- RSTSR: `rt::linalg::inv(a)`

Differences a caller porting code should know:

- Singular matrices: NumPy and SciPy raise for a singular matrix. RSTSR reports
  it on CPU BLAS devices and on CUDA/HIP with `linalg_check_info`, while Faer
  returns non-finite entries and CUDA/HIP poison the failed slice by default
  (see `# Panics`).
- Structure and condition: SciPy accepts `assume_a`, detects the structure of
  the matrix, and warns for an ill-conditioned result. RSTSR has no structure
  selection and no condition warning.
- In-place work: SciPy's `overwrite_a` is an opt-in hint, while RSTSR selects
  mutation by the Rust ownership of the argument.
- RSTSR has no `check_finite` option, and accepts only `f32`, `f64` and their
  complex counterparts.
- Stacking: NumPy and the Array API use innermost matrix axes with shape
  `(..., M, M)`. In RSTSR the position of the matrix axes follows the device
  default order.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.inv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html)
- [`scipy.linalg.inv`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.inv.html)

## Related functions in RSTSR

- [`matrix_power`]: negative powers invert the base.
- [`solve_general`]: solves a system without forming the inverse.
- [`pinv`]: the pseudoinverse for a singular or rectangular matrix.

## Variants of this function

- [`inv_f`]: the fallible version.
- [`InvAPI`]: the dispatch trait that selects the implementation.
