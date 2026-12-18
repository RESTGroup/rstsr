Evaluates a function of a square matrix, or of every matrix of a stack.

`funm` returns `f(A)` for each square matrix slice of `a`, evaluated with the
Schur-Parlett recurrence on the triangular Schur form, the algorithm SciPy's
`funm` uses. The function sees complex scalars in both dtype branches. The result is a [`MatrixFunctionResult`]: for a real input the `Real`
arm is returned when the imaginary part of the result is everywhere
negligible, and the `Complex` arm otherwise; a complex input always gives the
`Complex` arm.

`funm((a, f))` is the only call form: the arguments are a tuple. `f` is a
closure `Fn(&Complex<f64>) -> Complex<f64>` for an `f64` input, and
`Fn(&Complex<f32>) -> Complex<f32>` for an `f32` input; it must be `Send` and
`Sync`. The four tensor argument kinds (a read-only reference, a view, an owned
`Tensor`, and a mutable view) name the same operation.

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
- `f`: the scalar function, applied to the complex eigenvalues (the diagonal
  of the Schur form); the off-diagonal entries follow from the Parlett
  divided-difference recurrence and do not call `f`.

# Returns

[`MatrixFunctionResult`], with the tensor of the chosen arm freshly allocated,
keeping the shape of `a` and the layout of the device default order.
[`MatrixFunctionResult`] documents the two arms, the whole-stack rule, and the
`into_complex` and `into_real` conversions.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement `funm`.
- `DeviceFaer` has no `funm`: the call is a compile-time error, not a run-time
  refusal.
- `DeviceCuda` and `DeviceHip` do not translate this family, so the call is a
  compile-time error there as well.
- `DeviceCpuSerial` does not implement it.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square;
- a LAPACK driver reports an illegal argument, a failure to converge, or a lack
  of workspace memory.

The function itself never raises a domain error; see `# Numerical notes`. A
panic inside `f` propagates to the caller.

For a fallible version, use [`funm_f`].

# Examples

The exponential closure reproduces [`expm`] up to rounding:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::MatrixFunctionResult;
# use num::Complex;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![1.0_f64, 2.0, 0.0, 3.0], [2, 2].c(), &device));
let f = |z: &Complex<f64>| z.exp();
let x = match rt::linalg::funm((&a, f)) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("the result of exp on this input is real"),
};
println!("{x}");
// [[ 2.718281828459045 17.367255094728623]
//  [ 0 20.085536923187668]]
# assert!(rt::allclose(&x, &rt::linalg::expm(&a), Some(1e-12)));
```

A function that is complex on a real input gives the `Complex` arm:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::MatrixFunctionResult;
# use num::Complex;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![-1.0_f64, 0.0, 0.0, 4.0], [2, 2].c(), &device));
let f = |z: &Complex<f64>| z.ln();
let z = match rt::linalg::funm((&a, f)) {
    MatrixFunctionResult::Complex(z) => z,
    _ => panic!("the logarithm of a negative real eigenvalue is complex"),
};
println!("{z}");
// [[ 0+3.141592653589793i 0+0i]
//  [ 0+0i 1.3862943611198906+0i]]
# assert!(rt::linalg::funm((&a, f)).into_real().is_err());
```

A stack holds one matrix per batch element, and the matrix axes move with the
device default order:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::MatrixFunctionResult;
# use num::Complex;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let row_data = vec![1.0_f64, 2.0, 0.0, 3.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0];
let col_data = vec![1.0_f64, 0.0, 2.0, 3.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0];
let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let f = |z: &Complex<f64>| z.exp();
let row = match rt::linalg::funm((&a_row, f)) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("every slice gives a real result"),
};
let col = match rt::linalg::funm((&a_col, f)) {
    MatrixFunctionResult::Real(x) => x,
    _ => panic!("every slice gives a real result"),
};
println!("row-major shape: {:?}", row.shape());
// row-major shape: [3, 2, 2]
println!("column-major shape: {:?}", col.shape());
// column-major shape: [2, 2, 3]
println!("row-major slice 0:\n{}", row.i((0, .., ..)));
// row-major slice 0:
// [[ 2.718281828459045 17.367255094728623]
//  [ 0 20.085536923187668]]
println!("column-major slice 0:\n{}", col.i((.., .., 0)));
// column-major slice 0:
// [[ 2.718281828459045 17.367255094728623]
//  [ 0 20.085536923187668]]
# assert_eq!(format!("{:?}", row.shape()), "[3, 2, 2]");
# assert_eq!(format!("{:?}", col.shape()), "[2, 2, 3]");
# let xr = row.i((2, .., ..)).to_owned();
# let ar = a_row.i((2, .., ..)).to_owned();
# assert!(rt::allclose(&xr, &rt::linalg::expm(&ar), Some(1e-12)));
# let xc = col.i((.., .., 2)).to_owned();
# let ac = a_col.i((.., .., 2)).to_owned();
# assert!(rt::allclose(&xc, &rt::linalg::expm(&ac), Some(1e-12)));
```

# Numerical notes

- The recurrence evaluates `f` on the triangular Schur form. A defective
  matrix (a repeated eigenvalue with an off-diagonal coupling) is not an error:
  the division on a vanishing denominator is skipped and the entry keeps its
  pre-division value, so `funm(([[1, 1], [0, 1]], exp))` returns
  `[[e, 0], [0, e]]` where the exact value is `[[e, e], [0, e]]`. SciPy
  behaves the same way.
- No numerical-domain error is raised: a function that is not finite at an
  eigenvalue propagates, so `funm(([[0]], ln))` returns `[[-inf]]`.
- The `Real` arm of a real input is taken when the largest imaginary part of
  the result is at most `1e6 * eps` in double precision (`1e3 * feps` in
  single precision), the rule SciPy's `_maybe_real` uses.
- No error estimate is returned.
- A `1 x 1` slice is the scalar function of its entry.
- A zero-size matrix axis or an empty batch returns the matching empty result
  without calling a driver, in the arm that follows the input dtype.
- No finite check is performed: a non-finite input reaches the driver.

# Notes of API accordance

- SciPy: `funm(A, func, disp=True)`
  ([`scipy.linalg.funm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.funm.html))
- RSTSR: `rt::linalg::funm((a, f))`

NumPy and the Array API have no general matrix function, so SciPy is the only
counterpart.

Differences a caller porting code should know:

- The function: SciPy (commit `dcd1437`) takes a vectorized callable and
  applies it to arrays. RSTSR takes a closure over a single complex scalar,
  which must be `Send` and `Sync`.
- Diagnostics: SciPy prints a warning when its error estimate is large
  (`disp=True`) and returns the estimate as a second value with `disp=False`.
  RSTSR returns neither.
- Return type: SciPy returns the value as an array. RSTSR returns
  [`MatrixFunctionResult`], which names the branch that was taken and converts
  through `into_complex` and `into_real`.
- Stacking: SciPy accepts batch dimensions with the matrix axes last, while in
  RSTSR the position of the matrix axes follows the device default order.
- Input dtype: RSTSR accepts only `f32`, `f64` and their complex counterparts.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.funm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.funm.html)

## Related functions in RSTSR

- [`expm`], [`logm`], [`sqrtm`], [`fractional_matrix_power`]: the matrix
  functions with a fixed function.
- [`MatrixFunctionResult`]: the result type of this family.

## Variants of this function

- [`funm_f`]: the fallible version.
- [`FunmAPI`]: the dispatch trait that selects the implementation.
