Solves a general square linear system `A x = b`, or a stack of such systems.

`solve_general` solves `A x = b` for every square matrix slice of `a`, with no
assumption about the structure of `a`. The matrix is never written.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the batch shapes of `a` and `b` broadcast in device order;
- the axes of `b` and of the solution follow the same placement.

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes. It is read-only in every form: even a mutable view or an
  owned tensor is only read.
- `b`: the right-hand side.
  - The same rank as `a` is a matrix right-hand side `(..., M, K)` on every
    device.
  - The vector form `(..., M)` is selected by rank on CPU BLAS devices and
    CUDA/HIP, where `b` must have one axis fewer than `a`. On Faer only a 1-D
    `b` is the vector form, and it broadcasts over a stacked `a`; a `b` with two
    or more axes is a matrix stack there.
  - The batch shapes of `a` and `b` must broadcast in device order.
  - Read-only `b` (`&TensorAny` or a view): left untouched, and the solution is
    freshly allocated with the broadcast batch shape.
  - Mutable view or owned `Tensor`: the solution is written into `b` and `b` is
    returned. Its shape must already equal the solution shape. A matrix slice
    in `c_prefer` or `f_prefer` (leading-dimension gaps allowed) is solved in
    place even when its order differs from the device default; slices matching
    neither preference run in a work buffer (per slice on BLAS devices) that is
    written back into it. A mutable `b` with a zero-stride (broadcast) batch
    axis is `InvalidLayout`.

  Forms that mean the same thing on every device are a 2-D `a` with a 1-D or
  2-D `b`, matched batch stacks, and a matrix right-hand side with a size-one
  batch axis (`(1, M, K)` under [`RowMajor`](rstsr_common::flags::RowMajor)) to share one matrix across
  a stack.

# Returns

The solution `x` with the dtype of the inputs and the shape of `b`'s inner axes
under the broadcast batch: `(..., M, K)` for a matrix right-hand side and
`(..., M)` for a vector one, with the matrix axes placed by the device order. A
read-only `b` gives a freshly allocated result; a mutable or owned `b` is
returned holding the solution.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements every form. It also accepts a mutable or owned `a`
  together with a read-only `b`, which the other devices do not.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceCpuSerial` implements none of them.

# Panics

- `a` has fewer than two dimensions, or its matrix axes are not square;
- `b` has no dimension, has a rank that is not a vector or matrix form, or its
  inner row dimension does not match `a`;
- the batch shapes of `a` and `b` do not broadcast in device order;
- a mutable or owned `b` would have to grow to the solution shape;
- `a` and `b` live on different devices;
- on CPU BLAS devices, a matrix is exactly singular: the LAPACK `GESV` routine
  reports the zero pivot, and the call returns `InvalidValue`.

On Faer a singular matrix is not an error: the SVD-based solve divides by the
singular values without a rank check, so the solution can contain `NaN` or
infinite entries. On CUDA/HIP, a singular matrix instead NaN-fills the failed
slice and records it in the stream poison slot by default. With
`linalg_check_info`, the call returns `InvalidValue`, which this panic anchor
unwraps.

For a fallible version, use [`solve_general_f`].

# Examples

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 4.0, 0.0], [2, 2].c(), &device));
let b = rt::asarray((vec![5.0_f64, 6.0, 7.0, 8.0], [2, 2].c(), &device));
let x = rt::linalg::solve_general((&a, &b));
println!("{x}");
// [[ 1.75 2]
//  [ 2.5 3]]
let bv = rt::asarray((vec![4.0_f64, 6.0], [2].c(), &device));
let xv = rt::linalg::solve_general((&a, &bv));
println!("{xv}");
// [ 1.5 2]
# assert_eq!(format!("{x}"), "[[ 1.75 2]\n [ 2.5 3]]");
# assert_eq!(format!("{xv}"), "[ 1.5 2]");
# assert!(rt::allclose(&(&a % &x), &b, Some(1e-12)));
# assert!(rt::allclose(&(&a % &xv), &bv, Some(1e-12)));
```

A stack of three systems with matched batch shapes solves on every device, and
the solution keeps the placement of the matrix axes:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
# let row_a = vec![0.0_f64, 2.0, 4.0, 0.0, 0.0, 4.0, 8.0, 0.0, 0.0, 8.0, 16.0, 0.0];
# let row_b = vec![5.0_f64, 6.0, 7.0, 8.0, 2.0, 0.0, 0.0, 4.0, 10.0, 12.0, 14.0, 16.0];
# let col_a = vec![0.0_f64, 4.0, 2.0, 0.0, 0.0, 8.0, 4.0, 0.0, 0.0, 16.0, 8.0, 0.0];
# let col_b = vec![5.0_f64, 7.0, 6.0, 8.0, 2.0, 0.0, 0.0, 4.0, 10.0, 14.0, 12.0, 16.0];
let a_row = rt::asarray((row_a, [3, 2, 2].c(), &row_device));
let b_row = rt::asarray((row_b, [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((col_a, [2, 2, 3].f(), &col_device));
let b_col = rt::asarray((col_b, [2, 2, 3].f(), &col_device));
let x_row = rt::linalg::solve_general((a_row.view(), b_row.view()));
let x_col = rt::linalg::solve_general((a_col.view(), b_col.view()));
println!("{:?} {:?}", x_row.shape(), x_col.shape());
// [3, 2, 2] [2, 2, 3]
# assert_eq!(format!("{:?} {:?}", x_row.shape(), x_col.shape()), "[3, 2, 2] [2, 2, 3]");
# for kk in 0..3 {
#     assert!(rt::allclose(&rt::matmul(a_row.i((kk, .., ..)), x_row.i((kk, .., ..))), &b_row.i((kk, .., ..)), Some(1e-12)));
#     assert!(rt::allclose(&rt::matmul(a_col.i((.., .., kk)), x_col.i((.., .., kk))), &b_col.i((.., .., kk)), Some(1e-12)));
# }
```

# Numerical notes

- CPU BLAS devices call LAPACK `?GESV` (LU with partial pivoting, then the
  triangular solves), CUDA/HIP compose the vendor factorization and solve, and
  Faer solves from a full SVD. The results can therefore differ in the last
  digits between devices.
- No equilibration, iterative refinement or condition estimate is applied, so
  an ill-conditioned system is solved without a warning.
- An `M = 0` system and an empty batch return empty results without a driver
  call; a zero-width right-hand side still runs the factorization, so a
  singular `a` is still reported.
- No finite check is performed.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.solve(x1, x2, /)`
  ([`array_api.linalg.solve`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.solve.html))
- NumPy: `numpy.linalg.solve(a, b)`
  ([`numpy.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html))
- SciPy: `scipy.linalg.solve(a, b, assume_a=None, transposed=False, lower=False, overwrite_a=False, overwrite_b=False, check_finite=True)`
  ([`scipy.linalg.solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html))
- RSTSR: `rt::linalg::solve_general((a, b))`

Differences a caller porting code should know:

- Name: RSTSR has no `solve` alias; the general solve is `solve_general`.
- Right-hand side: NumPy and the Array API treat a 1-D `b` as a vector that
  broadcasts over a stacked `a`. On CPU BLAS devices and CUDA/HIP, RSTSR
  decides the vector form by the rank of `b` relative to `a`, so a 1-D `b`
  next to a stacked `a` is refused there (see `# Parameters`).
- Structure: SciPy detects the structure of `a` or takes it from `assume_a`,
  and can solve the transposed system. RSTSR always solves the general system;
  [`solve_symmetric`] and [`solve_triangular`] cover the structured cases.
- Singular matrices: NumPy and SciPy raise. RSTSR raises on CPU BLAS devices,
  while Faer returns non-finite entries and CUDA/HIP poison the failed slice by
  default (see `# Panics`).
- In-place work: SciPy's `overwrite_a` and `overwrite_b` are opt-in hints. In
  RSTSR only `b` can receive the solution, and `a` is never written.
- RSTSR has no `check_finite` option, and accepts only `f32`, `f64` and their
  complex counterparts.
- Stacking: NumPy and the Array API use innermost matrix axes. In RSTSR the
  position of the matrix axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html)
- [`scipy.linalg.solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html)

## Related functions in RSTSR

- [`solve_symmetric`], [`solve_triangular`]: the structured solves.
- [`lstsq`]: the least-squares solve for an overdetermined or singular system.
- [`lu_factor`], [`lu_solve`]: factor once, solve many right-hand sides.

## Variants of this function

- [`solve_general_f`]: the fallible version.
- [`SolveGeneralAPI`]: the dispatch trait that selects the implementation.
