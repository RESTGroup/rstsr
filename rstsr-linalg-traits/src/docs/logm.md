Computes the matrix logarithm of a square matrix, or of every matrix of a stack.

`logm` returns the principal logarithm `X` with `exp(X) = A` for each square
matrix slice of `a`, computed from the Schur form by inverse scaling and
squaring on the triangular form, as SciPy's `logm` does. The result is a
[`MatrixFunctionResult`]: for a real input the `Real` arm is returned when no
eigenvalue is a negative real number, and the `Complex` arm otherwise; a
complex input always gives the `Complex` arm.

`logm(a)` is the only call form. The four argument kinds (a read-only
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

[`MatrixFunctionResult`], with the tensor of the chosen arm freshly allocated,
keeping the shape of `a` and the layout of the device default order.
[`MatrixFunctionResult`] documents the two arms, the whole-stack rule, and the
`into_complex` and `into_real` conversions.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement `logm`.
- `DeviceFaer` has no `logm`: the call is a compile-time error, not a run-time
  refusal.
- `DeviceCuda` and `DeviceHip` do not translate this family, so the call is a
  compile-time error there as well.
- `DeviceCpuSerial` does not implement it.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square;
- a slice is singular, so no logarithm exists;
- a LAPACK driver reports an illegal argument, a failure to converge, or a lack
  of workspace memory.

For a fallible version, use [`logm_f`].

# Examples

An upper triangular matrix with a positive spectrum stays in the `Real` arm,
and the exponential of the result returns the input up to rounding:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::MatrixFunctionResult;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let x = match rt::linalg::logm(&a) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("no negative real eigenvalue, so the real arm is returned"),
};
println!("{x}");
// [[ 0.6931471805599453 0.4054651081081643]
//  [ 0 1.0986122886681098]]
# assert!(rt::allclose(&rt::linalg::expm(&x), &a, Some(1e-12)));
```

A complex input always gives the `Complex` arm:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::MatrixFunctionResult;
# use num::Complex;
# let device = DeviceOpenBLAS::default();
# let ci = Complex::<f64>::new;
let a = rt::asarray((vec![ci(2.0, 0.0), ci(0.0, 0.0), ci(0.0, 0.0), ci(3.0, 0.0)], [2, 2].c(), &device));
let z = match rt::linalg::logm(&a) {
    MatrixFunctionResult::Complex(z) => z,
    _ => panic!("a complex input has no real arm"),
};
println!("{z}");
// [[ 0.6931471805599453+0i 0+0i]
//  [ 0+0i 1.0986122886681098+0i]]
# assert!(rt::allclose(&rt::linalg::expm(&z), &a, Some(1e-12)));
```

A stack holds one matrix per batch element, and the matrix axes move with the
device default order:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::MatrixFunctionResult;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let row_data = vec![2.0_f64, 1.0, 0.0, 3.0, 1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 2.0];
let col_data = vec![2.0_f64, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 2.0];
let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let row = match rt::linalg::logm(&a_row) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("every slice has a positive spectrum"),
};
let col = match rt::linalg::logm(&a_col) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("every slice has a positive spectrum"),
};
println!("row-major shape: {:?}", row.shape());
// row-major shape: [3, 2, 2]
println!("column-major shape: {:?}", col.shape());
// column-major shape: [2, 2, 3]
println!("row-major slice 0:\n{}", row.i((0, .., ..)));
// row-major slice 0:
// [[ 0.6931471805599453 0.4054651081081643]
//  [ 0 1.0986122886681098]]
println!("column-major slice 0:\n{}", col.i((.., .., 0)));
// column-major slice 0:
// [[ 0.6931471805599453 0.4054651081081643]
//  [ 0 1.0986122886681098]]
# assert_eq!(format!("{:?}", row.shape()), "[3, 2, 2]");
# assert_eq!(format!("{:?}", col.shape()), "[2, 2, 3]");
# let xr = row.i((2, .., ..)).to_owned();
# let ar = a_row.i((2, .., ..)).to_owned();
# assert!(rt::allclose(&rt::linalg::expm(&xr), &ar, Some(1e-12)));
# let xc = col.i((.., .., 2)).to_owned();
# let ac = a_col.i((.., .., 2)).to_owned();
# assert!(rt::allclose(&rt::linalg::expm(&xc), &ac, Some(1e-12)));
```

# Numerical notes

- The value is the principal logarithm: a negative real eigenvalue contributes
  an imaginary part of `+pi`, as in `logm([[-1, 0], [0, 2]])`, whose first
  diagonal entry is `3.141592653589793i`.
- For a real input the real kernel runs on a strictly triangular Schur form
  without a negative real eigenvalue. A form with 2x2 blocks goes through the
  complex kernel instead, and its result still comes back in the `Real` arm
  when the imaginary part is everywhere negligible, so the rotation
  `[[0, -2], [2, 0]]` returns the real matrix `[[ln 2, -pi/2], [pi/2, ln 2]]`
  up to rounding.
- A singular slice has no logarithm and is reported as an error.
- No error estimate is returned; `expm(X)` against `A` is the caller's check.
- A `1 x 1` slice is the scalar logarithm of its entry.
- A zero-size matrix axis or an empty batch returns the matching empty result
  without calling a driver, in the arm that follows the input dtype.
- No finite check is performed: a non-finite input reaches the driver.

# Notes of API accordance

- SciPy: `scipy.linalg.logm(A)`
  ([`scipy.linalg.logm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.logm.html))
- RSTSR: `rt::linalg::logm(a)`

NumPy and the Array API have no matrix logarithm, so SciPy is the only
counterpart.

Differences a caller porting code should know:

- Return type: SciPy returns the logarithm as an array that is real when every
  value is real and complex otherwise, the same data-dependent rule as the two
  arms. RSTSR returns [`MatrixFunctionResult`], which names the branch that was
  taken and converts through `into_complex` and `into_real`.
- Singular input: SciPy (commit `dcd1437`) replaces the zero diagonal entries
  of an exactly singular input with `1e-20` and warns with
  `LogmExactlySingularWarning` or `LogmNearlySingularWarning`, and its wrapper
  warns through a `RuntimeWarning` when the error estimate is large. RSTSR
  reports a singular slice as an error.
- Stacking: SciPy accepts batch dimensions with the matrix axes last, while in
  RSTSR the position of the matrix axes follows the device default order.
- Input dtype: RSTSR accepts only `f32`, `f64` and their complex counterparts.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.logm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.logm.html)

## Related functions in RSTSR

- [`expm`]: the inverse function, `expm(logm(a)) = a`.
- [`sqrtm`], [`funm`], [`fractional_matrix_power`]: the other matrix functions
  evaluated through the Schur form.
- [`MatrixFunctionResult`]: the result type of this family.

## Variants of this function

- [`logm_f`]: the fallible version.
- [`LogmAPI`]: the dispatch trait that selects the implementation.
