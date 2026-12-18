Computes the matrix exponential of a square matrix, or of every matrix of a stack.

`expm` returns `exp(A) = sum_k A^k / k!` for each square matrix slice of `a`.
The value is computed by scaling and squaring with a Padé approximant (the
Al-Mohy and Higham 2009 algorithm, the one SciPy uses), so the cost grows with
the 1-norm of the slice. The dtype never changes: a real input gives a real
result and a complex input a complex result, and the result is a plain tensor,
not a result enum.

`expm(a)` is the only call form. The four argument kinds (a read-only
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
  square matrix axes. Every stack element is exponentiated independently, so
  there is no batch broadcasting.
  - Every accepted form only reads `a`: a read-only reference, a view, an owned
    `Tensor`, and a mutable view all leave the caller's buffer unchanged, and
    the result never aliases the input.

# Returns

The matrix exponential, freshly allocated, with the shape and dtype of `a` and
the layout of the device default order.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement `expm`.
- `DeviceFaer` has no `expm`: the call is a compile-time error, not a run-time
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

For a fallible version, use [`expm_f`].

# Examples

The exponential of a nilpotent matrix is a polynomial in it, so the entries
below are exact:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![0.0_f64, 1.0, 0.0, 0.0], [2, 2].c(), &device));
let x = rt::linalg::expm(&a);
println!("{x}");
// [[ 1 1]
//  [ 0 1]]
# let expected = rt::asarray((vec![1.0_f64, 1.0, 0.0, 1.0], [2, 2].c(), &device));
# assert!(rt::allclose(&x, &expected, None));
```

A complex input keeps its dtype, and the exponential of a diagonal matrix is
the scalar exponential of the diagonal:

```rust
# use rstsr::prelude::*;
# use num::Complex;
# let device = DeviceOpenBLAS::default();
# let ci = Complex::<f64>::new;
let a = rt::asarray((vec![ci(0.0, 0.0), ci(1.0, 1.0), ci(0.0, 0.0), ci(0.0, 0.0)], [2, 2].c(), &device));
let x = rt::linalg::expm(&a);
println!("{x}");
// [[ 1+0i 1+1i]
//  [ 0+0i 1+0i]]
let d = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
let e = rt::linalg::expm(&d);
println!("{e}");
// [[ 2.718281828459045 0]
//  [ 0 7.38905609893065]]
# assert!(rt::allclose(&e, &rt::diag(&rt::asarray((vec![1.0_f64.exp(), 2.0_f64.exp()], [2].c(), &device))), None));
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
let row = rt::linalg::expm(&a_row);
let col = rt::linalg::expm(&a_col);
println!("row-major shape: {:?}", row.shape());
// row-major shape: [3, 2, 2]
println!("column-major shape: {:?}", col.shape());
// column-major shape: [2, 2, 3]
println!("row-major stack:\n{row}");
// row-major stack:
// [[[ 1 1]
//   [ 0 1]]
//
//  [[ 1 0]
//   [ 0 1]]
//
//  [[ 1 2]
//   [ 0 1]]]
# assert_eq!(format!("{:?}", row.shape()), "[3, 2, 2]");
# assert_eq!(format!("{:?}", col.shape()), "[2, 2, 3]");
# let eye_row = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &row_device));
# let eye_col = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &col_device));
# assert!(rt::allclose(&row.i((1, .., ..)).to_owned(), &eye_row, None));
# assert!(rt::allclose(&col.i((.., .., 1)).to_owned(), &eye_col, None));
```

# Numerical notes

- The Padé degree and the number of squarings are chosen from norm estimates of
  the slice and of its powers (degrees 3, 5, 7, 9 and 13), the approximant is
  solved through `?GESV`, and the result is squared until the scaling is undone.
  The exact 1-norms of `A^8` and `A^10` are computed for every matrix order,
  where SciPy switches to a 1-norm estimator from `n >= 400` on. The estimator
  that selects the degree uses row sums where SciPy uses column sums, so the
  chosen degree and the number of squarings, and with them the rounding of the
  result, can differ from SciPy's on a non-symmetric input.
- A `1 x 1` slice is the scalar exponential of its entry, and an exactly
  diagonal slice is the scalar exponential of the diagonal.
- An exactly triangular slice refreshes its diagonal and its first off-diagonal
  with the exact values after every squaring.
- No error estimate is returned; the caller checks the result.
- A zero-size matrix axis or an empty batch returns the matching empty result
  without calling a driver.
- No finite check is performed: a non-finite input reaches the kernel.

# Notes of API accordance

- SciPy: `scipy.linalg.expm(A)`
  ([`scipy.linalg.expm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.expm.html))
- RSTSR: `rt::linalg::expm(a)`

NumPy and the Array API have no matrix exponential, so SciPy is the only
counterpart.

Differences a caller porting code should know:

- Stacking: SciPy accepts batch dimensions with the matrix axes last, while in
  RSTSR the position of the matrix axes follows the device default order.
- Input dtype: SciPy copies an input that is not single or double precision
  (real or complex) into a new array. RSTSR accepts only `f32`, `f64` and their
  complex counterparts.
- Sparse input: `scipy.sparse.linalg.expm` handles sparse matrices; RSTSR has
  no sparse entry.
- Rank: SciPy accepts a size-1 zero-dimensional or one-dimensional input and
  returns a `1 x 1` array. RSTSR requires at least two dimensions.
- In-place work: SciPy has no `overwrite_a` for `expm`, and RSTSR never writes
  into the input either.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.expm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.expm.html)

## Related functions in RSTSR

- [`logm`], [`sqrtm`], [`funm`]: the matrix functions evaluated through the
  Schur form.
- [`sinm`], [`cosm`], [`tanm`], [`sinhm`], [`coshm`], [`tanhm`]: the matrix
  trigonometric and hyperbolic functions, composed over `expm`.
- [`matrix_power`]: the integer power of a matrix.

## Variants of this function

- [`expm_f`]: the fallible version.
- [`ExpmAPI`]: the dispatch trait that selects the implementation.
