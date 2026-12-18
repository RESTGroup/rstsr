Computes the matrix sine of a square matrix, or of every matrix of a stack.

`sinm` returns the matrix sine `sin(A)` for each square matrix slice of `a`. It
is composed over [`expm`]: a real input takes the imaginary part of one
`expm(i A)` evaluation, and a complex input evaluates
`-0.5 i (expm(i A) - expm(-i A))`. The dtype never changes: a real input gives a
real result and a complex input a complex result, and the result is a plain
tensor, not a result enum.

`sinm(a)` is the only call form. The four argument kinds (a read-only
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

The matrix sine, freshly allocated, with the shape and dtype of `a` and the
layout of the device default order.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement `sinm`.
- `DeviceFaer` has no `sinm`: the call is a compile-time error, not a run-time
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

For a fallible version, use [`sinm_f`].

# Examples

The sine of a nilpotent matrix is a polynomial in it, so the entries below are
exact:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![0.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &device));
let x = rt::linalg::sinm(&a);
println!("{x}");
// [[ 0 1]
//  [ 0 0]]
# let expected = rt::asarray((vec![0.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &device));
# assert!(rt::allclose(&x, &expected, None));
```

A complex input keeps its dtype and takes the half-difference form:

```rust
# use rstsr::prelude::*;
# use num::Complex;
# let device = DeviceOpenBLAS::default();
# let ci = Complex::<f64>::new;
let a = rt::asarray((vec![ci(0.0, 0.0), ci(1.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0)], [2, 2].c(), &device));
let x = rt::linalg::sinm(&a);
println!("{x}");
// [[ 0+-0i 1+1i]
//  [ 0+-0i 0+-0i]]
# assert_eq!(format!("{x}"), "[[ 0+-0i 1+1i]\n [ 0+-0i 0+-0i]]");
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
let row = rt::linalg::sinm(&a_row);
let col = rt::linalg::sinm(&a_col);
println!("row-major shape: {:?}", row.shape());
// row-major shape: [3, 2, 2]
println!("column-major shape: {:?}", col.shape());
// column-major shape: [2, 2, 3]
println!("row-major stack:\n{row}");
// row-major stack:
// [[[ 0 1]
//   [ 0 0]]
//
//  [[ 0 0]
//   [ 0 0]]
//
//  [[ 0 2]
//   [ 0 0]]]
# assert_eq!(format!("{:?}", row.shape()), "[3, 2, 2]");
# assert_eq!(format!("{:?}", col.shape()), "[2, 2, 3]");
# let zero_row = rt::asarray((vec![0.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &row_device));
# let zero_col = rt::asarray((vec![0.0_f64, 0.0, 0.0, 0.0], [2, 2].c(), &col_device));
# assert!(rt::allclose(&row.i((1, .., ..)).to_owned(), &zero_row, None));
# assert!(rt::allclose(&col.i((.., .., 1)).to_owned(), &zero_col, None));
```

# Numerical notes

- The value is composed from [`expm`], so it inherits the scaling-and-squaring
  accuracy of that kernel; no error estimate is returned.
- A real input needs one `expm` evaluation of the complex matrix `i A`, whose
  imaginary part is the sine and whose real part is the cosine ([`cosm`]); a
  complex input needs two evaluations, of `i A` and of `-i A`.
- `sinm(A)^2 + cosm(A)^2 = I` holds up to rounding, and `expm(i A)` equals
  `cosm(A) + i sinm(A)` for a real `A`.
- A matrix whose eigenvalues are `±i`, such as the rotation `[[0, -1], [1, 0]]`,
  exchanges the trigonometric and the hyperbolic values: its matrix sine is
  `sinh(1)` times the matrix, not `sin(1)` times the matrix.
- A `1 x 1` slice is the scalar sine of its entry.
- A zero-size matrix axis or an empty batch returns the matching empty result
  without calling a driver.
- No finite check is performed: a non-finite input reaches the kernel.

# Notes of API accordance

- SciPy: `scipy.linalg.sinm(A)`
  ([`scipy.linalg.sinm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.sinm.html))
- RSTSR: `rt::linalg::sinm(a)`

NumPy and the Array API have no matrix sine, so SciPy is the only counterpart.

Differences a caller porting code should know:

- Stacking: SciPy accepts batch dimensions with the matrix axes last, while in
  RSTSR the position of the matrix axes follows the device default order.
- Input dtype: SciPy converts an input that is not single or double precision
  (real or complex) inside `expm`. RSTSR accepts only `f32`, `f64` and their
  complex counterparts.
- In-place work: SciPy has no `overwrite_a` for `sinm`, and RSTSR never writes
  into the input either.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.sinm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.sinm.html)

## Related functions in RSTSR

- [`cosm`], [`tanm`]: the other matrix trigonometric functions.
- [`sinhm`], [`coshm`], [`tanhm`]: the matrix hyperbolic functions.
- [`expm`]: the matrix exponential both compositions are built on.

## Variants of this function

- [`sinm_f`]: the fallible version.
- [`SinmAPI`]: the dispatch trait that selects the implementation.
