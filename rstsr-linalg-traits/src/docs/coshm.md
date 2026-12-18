Computes the hyperbolic matrix cosine of a square matrix, or of every matrix of a stack.

`coshm` returns the hyperbolic matrix cosine `cosh(A)` for each square matrix
slice of `a`. It is composed over [`expm`] as
`0.5 (expm(A) + expm(-A))`, evaluated in the dtype of the input. The dtype never
changes: a real input gives a real result and a complex input a complex result,
and the result is a plain tensor, not a result enum.

`coshm(a)` is the only call form. The four argument kinds (a read-only
reference, a view, an owned `Tensor`, and a mutable view) name the same
operation.

This family is implemented by the CPU BLAS devices only, so every example below
uses `DeviceOpenBLAS` and needs the facade features `linalg` and `openblas`.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor), and the result keeps that
  placement.

A stack of `N`-by-`N` matrices therefore has shape `[..., N, N]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[N, N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor). See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes. Every stack element is evaluated independently, so there
  is no batch broadcasting.
  - Every accepted form only reads `a`: a read-only reference, a view, an owned
    `Tensor`, and a mutable view all leave the caller's buffer unchanged, and
    the result never aliases the input.

# Returns

The hyperbolic matrix cosine, freshly allocated, with the shape and dtype of
`a` and the layout of the device default order.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement `coshm`.
- `DeviceFaer` has no `coshm`: the call is a compile-time error, not a run-time
  refusal.
- `DeviceCuda` and `DeviceHip` do not translate this family, so the call is a
  compile-time error there as well.
- `DeviceCpuSerial` does not implement it.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square;
- the Padé denominator of a slice is exactly singular, or a LAPACK driver
  reports an illegal argument, a failure to converge, or a lack of workspace
  memory.

For a fallible version, use [`coshm_f`].

# Examples

The hyperbolic cosine of a nilpotent matrix is a polynomial in it, so the
entries below are exact:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![0.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &device));
let x = rt::linalg::coshm(&a);
println!("{x}");
// [[ 1 0]
//  [ 0 1]]
# let expected = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert!(rt::allclose(&x, &expected, None));
```

A complex input keeps its dtype:

```rust
# use rstsr::prelude::*;
# use num::Complex;
# let device = DeviceOpenBLAS::default();
# let ci = Complex::<f64>::new;
let a = rt::asarray((vec![ci(0.0, 0.0), ci(1.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0)], [2, 2].c(), &device));
let x = rt::linalg::coshm(&a);
println!("{x}");
// [[ 1+0i 0+0i]
//  [ 0+0i 1+0i]]
# assert_eq!(format!("{x}"), "[[ 1+0i 0+0i]\n [ 0+0i 1+0i]]");
```

A stack holds one matrix per batch element, and the matrix axes move with the
device default order:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let row_data = vec![0.0_f64, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
let col_data = vec![0.0_f64, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0];
let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let row = rt::linalg::coshm(&a_row);
let col = rt::linalg::coshm(&a_col);
println!("row-major shape: {:?}", row.shape());
// row-major shape: [3, 2, 2]
println!("column-major shape: {:?}", col.shape());
// column-major shape: [2, 2, 3]
println!("row-major stack:\n{row}");
// row-major stack:
// [[[ 1 0]
//   [ 0 1]]
//
//  [[ 1 0]
//   [ 0 1]]
//
//  [[ 1 0]
//   [ 0 1]]]
# assert_eq!(format!("{:?}", row.shape()), "[3, 2, 2]");
# assert_eq!(format!("{:?}", col.shape()), "[2, 2, 3]");
# let eye_row = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &row_device));
# let eye_col = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &col_device));
# assert!(rt::allclose(&row.i((2, .., ..)).to_owned(), &eye_row, None));
# assert!(rt::allclose(&col.i((.., .., 2)).to_owned(), &eye_col, None));
```

# Numerical notes

- The value is composed from [`expm`], so it inherits the scaling-and-squaring
  accuracy of that kernel; no error estimate is returned.
- Every slice needs two `expm` evaluations, of `A` and of `-A`, both in the
  dtype of the input.
- `coshm(A) + sinhm(A) = expm(A)` and `coshm(A) - sinhm(A) = expm(-A)` hold up
  to rounding, and `coshm(A)^2 - sinhm(A)^2 = I` does as well.
- A matrix whose eigenvalues are `±i`, such as the rotation `[[0, -1], [1, 0]]`,
  exchanges the hyperbolic and the trigonometric values: its hyperbolic matrix
  cosine is `cos(1)` times the identity, not `cosh(1)` times the identity.
- A `1 x 1` slice is the scalar hyperbolic cosine of its entry.
- A zero-size matrix axis or an empty batch returns the matching empty result
  without calling a driver.
- No finite check is performed: a non-finite input reaches the kernel.

# Notes of API accordance

- SciPy: `scipy.linalg.coshm(A)`
  ([`scipy.linalg.coshm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.coshm.html))
- RSTSR: `rt::linalg::coshm(a)`

NumPy and the Array API have no hyperbolic matrix cosine, so SciPy is the only
counterpart.

Differences a caller porting code should know:

- Stacking: SciPy accepts batch dimensions with the matrix axes last, while in
  RSTSR the position of the matrix axes follows the device default order.
- Input dtype: SciPy converts an input that is not single or double precision
  (real or complex) inside `expm`. RSTSR accepts only `f32`, `f64` and their
  complex counterparts.
- In-place work: SciPy has no `overwrite_a` for `coshm`, and RSTSR never writes
  into the input either.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.coshm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.coshm.html)

## Related functions in RSTSR

- [`sinhm`], [`tanhm`]: the other matrix hyperbolic functions.
- [`sinm`], [`cosm`], [`tanm`]: the matrix trigonometric functions.
- [`expm`]: the matrix exponential the composition is built on.

## Variants of this function

- [`coshm_f`]: the fallible version.
- [`CoshmAPI`]: the dispatch trait that selects the implementation.
