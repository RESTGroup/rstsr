Computes the fractional power of a square matrix, or of every matrix of a stack.

`fractional_matrix_power` returns `A^p` for each square matrix slice of `a`. An
integer-valued `p` dispatches to [`matrix_power`] and keeps the dtype of the
input. A fractional `p` evaluates `A^a · A^b` with `a + b = p` and
`-1 < b < 1`, where `a` is the floor or the ceil of `p`, chosen by the
`svdvals` condition estimate so that the inverse scaling and squaring on the
Schur form converges. The result is a [`MatrixFunctionResult`].

`fractional_matrix_power((a, p))` is the only call form: the arguments are a
tuple. `p` has the real scalar type of the input, so an `f64` input takes an
`f64` exponent and an `f32` input an `f32` exponent. The four tensor argument
kinds (a read-only reference, a view, an owned `Tensor`, and a mutable view)
name the same operation.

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
- `p`: the exponent, of the real scalar type of `a`. An integer value is
  applied by [`matrix_power`]; a fractional value takes the Schur-Padé path.

# Returns

[`MatrixFunctionResult`], with the tensor of the chosen arm freshly allocated,
keeping the shape of `a` and the layout of the device default order.
[`MatrixFunctionResult`] documents the two arms, the whole-stack rule, and the
`into_complex` and `into_real` conversions.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement
  `fractional_matrix_power`.
- `DeviceFaer` has no `fractional_matrix_power`: the call is a compile-time
  error, not a run-time refusal.
- `DeviceCuda` and `DeviceHip` do not translate this family, so the call is a
  compile-time error there as well.
- `DeviceCpuSerial` does not implement it.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square;
- a slice is singular and `p` is negative, so no value exists;
- `p` is not finite;
- a LAPACK driver reports an illegal argument, a failure to converge, or a lack
  of workspace memory.

For a fallible version, use [`fractional_matrix_power_f`].

# Examples

An integer exponent goes through [`matrix_power`] and keeps the real arm:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::MatrixFunctionResult;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
let x = match rt::linalg::fractional_matrix_power((&a, 2.0)) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("an integer exponent keeps the dtype of the input"),
};
println!("{x}");
// [[ 7 10]
//  [ 15 22]]
# assert!(rt::allclose(&x, &(&a % &a), None));
```

A fractional exponent of a positive diagonal matrix squares back to the input:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::MatrixFunctionResult;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 0.0, 0.0, 9.0], [2, 2].c(), &device));
let x = match rt::linalg::fractional_matrix_power((&a, 0.5)) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("no negative real eigenvalue, so the real arm is returned"),
};
println!("{x}");
// [[ 2 0]
//  [ 0 3]]
# assert!(rt::allclose(&(&x % &x), &a, None));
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
let row_data = vec![4.0_f64, 0.0, 0.0, 9.0, 9.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0];
let col_data = vec![4.0_f64, 0.0, 0.0, 9.0, 9.0, 0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0];
let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let row = match rt::linalg::fractional_matrix_power((&a_row, 0.5)) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("every slice has a positive spectrum"),
};
let col = match rt::linalg::fractional_matrix_power((&a_col, 0.5)) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("every slice has a positive spectrum"),
};
println!("row-major shape: {:?}", row.shape());
// row-major shape: [3, 2, 2]
println!("column-major shape: {:?}", col.shape());
// column-major shape: [2, 2, 3]
println!("row-major slice 0:\n{}", row.i((0, .., ..)));
// row-major slice 0:
// [[ 2 0]
//  [ 0 3]]
println!("column-major slice 0:\n{}", col.i((.., .., 0)));
// column-major slice 0:
// [[ 2 0]
//  [ 0 3]]
# assert_eq!(format!("{:?}", row.shape()), "[3, 2, 2]");
# assert_eq!(format!("{:?}", col.shape()), "[2, 2, 3]");
# let xr = row.i((2, .., ..)).to_owned();
# let ar = a_row.i((2, .., ..)).to_owned();
# assert!(rt::allclose(&(&xr % &xr), &ar, None));
# let xc = col.i((.., .., 2)).to_owned();
# let ac = a_col.i((.., .., 2)).to_owned();
# assert!(rt::allclose(&(&xc % &xc), &ac, None));
```

# Numerical notes

- An integer `p` is applied by [`matrix_power`]: `p = 0` is the identity and
  `p < 0` inverts the base first. The arm then follows the dtype of the input,
  so a matrix with a negative real eigenvalue still returns the `Real` arm for
  `p = 2.0`.
- A fractional `p` takes the real branch when no eigenvalue is a negative real
  number and the Schur form carries no 2x2 block, and the complex branch
  otherwise. The complex branch has no step that drops a negligible imaginary
  part, so the rotation `[[0, -1], [1, 0]]` with `p = 0.5` returns the
  `Complex` arm although its values are real up to rounding.
- A singular slice with `p > 0` falls back to [`funm`], as
  `A^floor(p) · funm(A, x^(p - floor(p)))`, so `sqrtm`-like values on a
  singular positive semidefinite matrix exist. A singular slice with `p < 0`
  is an error.
- A non-finite `p` is an error; an integer-valued `p` that does not fit the
  exponent type of [`matrix_power`] is an error as well.
- No error estimate is returned; the caller checks the result.
- A `1 x 1` slice is the scalar power of its entry.
- A zero-size matrix axis or an empty batch returns the matching empty result
  without calling a driver, in the arm that follows the input dtype.
- No finite check is performed: a non-finite input reaches the driver.

# Notes of API accordance

- SciPy: `scipy.linalg.fractional_matrix_power(A, t)`
  ([`scipy.linalg.fractional_matrix_power`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.fractional_matrix_power.html))
- RSTSR: `rt::linalg::fractional_matrix_power((a, p))`

NumPy and the Array API have no fractional matrix power, so SciPy is the only
counterpart.

Differences a caller porting code should know:

- Return type: SciPy returns the power as an array. RSTSR returns
  [`MatrixFunctionResult`], which names the branch that was taken and converts
  through `into_complex` and `into_real`.
- Singular input with a negative power: for a fractional exponent SciPy
  (commit `dcd1437`) returns an array filled with `NaN`, and for an integer
  exponent it goes through `numpy.linalg.matrix_power`, which raises. RSTSR
  reports both cases as errors.
- Exponent: SciPy takes a Python number. RSTSR takes the real scalar type of
  the input, and the call is a tuple.
- Stacking: SciPy accepts batch dimensions with the matrix axes last, while in
  RSTSR the position of the matrix axes follows the device default order.
- Input dtype: RSTSR accepts only `f32`, `f64` and their complex counterparts.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.fractional_matrix_power`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.fractional_matrix_power.html)

## Related functions in RSTSR

- [`matrix_power`]: the integer power an integer `p` dispatches to.
- [`sqrtm`], [`logm`], [`funm`]: the other matrix functions evaluated through
  the Schur form.
- [`MatrixFunctionResult`]: the result type of this family.

## Variants of this function

- [`fractional_matrix_power_f`]: the fallible version.
- [`FractionalMatrixPowerAPI`]: the dispatch trait that selects the
  implementation.
