Computes the sign and the natural logarithm of the absolute value of the determinant of a square matrix, or of every matrix of a stack.

`slogdet` returns the pair `(sign, logabsdet)` with
`det = sign * exp(logabsdet)`. The logarithm keeps the result finite for
determinants that would overflow or underflow. For a single matrix both fields
are 0-d tensors; for a stack they have the batch shape.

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
  are not broadcast. The input is read-only in every form: a mutable view or an
  owned tensor is accepted, but neither is modified, and the outputs are always
  freshly allocated.

# Returns

[`SLogDetResult`], whose `sign` and `logabsdet` fields are always freshly
allocated; [`SLogDetResult`] documents the dtypes of the two fields, their
batch shape, and the tuple conversion.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements the read-only, view, mutable and owned forms; the
  mutable and owned forms do not modify the input.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceCpuSerial` implements none of them.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square;
- on CPU BLAS devices, a matrix is exactly singular: the LAPACK `GETRF` routine
  reports a zero pivot, and the call returns `InvalidValue`.

On Faer a singular matrix is not an error. A rank-deficient matrix with a zero
pivot gives `sign = 0` and `logabsdet = -inf`, while an all-zero matrix gives
`NaN` for both. On CUDA/HIP, a singular matrix instead NaN-fills the failed
slice and records it in the stream poison slot by default. With
`linalg_check_info`, the call returns `InvalidValue`, which this panic anchor
unwraps.

For a fallible version, use [`slogdet_f`].

# Examples

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![1.0_f64, 2.0, 0.0, -2.0], [2, 2].c(), &device));
let result = rt::linalg::slogdet(&a);
println!("{}", result.sign);
// -1
println!("{}", result.logabsdet);
// 0.6931471805599453
println!("{:?}", result.sign.shape());
// []
# let recon = result.sign.to_scalar() * result.logabsdet.to_scalar().exp();
# assert!((recon - rt::linalg::det(&a).to_scalar()).abs() < 1e-12);
```

For a complex input `sign` keeps the input dtype and `logabsdet` stays real:

```rust
# use rstsr::prelude::*;
# use num::Complex;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let ci = Complex::<f64>::new;
let a = rt::asarray((vec![ci(0.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(2.0, 0.0)], [2, 2].c(), &device));
let result = rt::linalg::slogdet(&a);
println!("{}", result.sign);
// 0+1i
println!("{}", result.logabsdet);
// 0.6931471805599453
# let sign: Complex<f64> = result.sign.to_scalar();
# let logabsdet: f64 = result.logabsdet.to_scalar();
# assert!((sign * logabsdet.exp() - rt::linalg::det(&a).to_scalar()).norm() < 1e-12);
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
let r_col = rt::linalg::slogdet(&a_col);
println!("{:?}", r_col.sign.shape());
// [3]
# assert_eq!(format!("{}", r_col.sign), "[ -1 1 1]");
# assert_eq!(format!("{}", r_col.logabsdet), "[ 0.6931471805599453 1.3862943611198906 1.3862943611198906]");
// the same shape under RowMajor is not square
# let ns = rt::asarray((vec![1.0_f64; 12], [2, 2, 3].c(), &row_device));
# assert!(rt::linalg::slogdet_f(ns.view()).is_err());
```

# Numerical notes

- Every device factors each matrix with partial pivoting: `sign` is the product
  of the pivot phases times the parity of the row permutation, and `logabsdet`
  is the sum of the logarithms of the pivot magnitudes.
- The sign of a real input is `1`, `-1` or `0`; the sign of a complex input is a
  unit complex number or `0`.
- An `N = 0` matrix gives `sign = 1` and `logabsdet = 0`; an empty batch returns
  empty results without a driver call.
- No finite check is performed.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.slogdet(x, /)`
  ([`array_api.linalg.slogdet`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.slogdet.html))
- NumPy: `numpy.linalg.slogdet(a, /)`
  ([`numpy.linalg.slogdet`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.slogdet.html))
- RSTSR: `rt::linalg::slogdet(a)`

SciPy has no dense `slogdet`. Differences a caller porting code should know:

- Result kind: NumPy returns a named tuple and RSTSR returns an
  [`SLogDetResult`] with the same field names; both convert to a plain tuple.
- Singular matrices: NumPy and the Array API return `(0, -inf)` for a singular
  matrix. RSTSR reports it instead: CPU BLAS devices raise, CUDA/HIP poison the
  failed slice by default, and only Faer returns a value (see `# Panics`).
- NumPy and the Array API always use the last two axes as the matrix axes. In
  RSTSR the position of the matrix axes follows the device default order.
- RSTSR accepts only `f32`, `f64` and their complex counterparts.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.slogdet`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.slogdet.html)

## Related functions in RSTSR

- [`det`]: the determinant itself.
- [`lu`], [`lu_factor`]: the factorization the result is computed from.
- [`SLogDetResult`].

## Variants of this function

- [`slogdet_f`]: the fallible version.
- [`SLogDetAPI`]: the dispatch trait that selects the implementation.
