Solves a triangular linear system `A x = b`, or a stack of such systems.

`solve_triangular` solves `A x = b` when `A` is triangular, using only the
triangle of `a` named by `uplo`. The other triangle is ignored, and `a` is never
written.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the batch shapes of `a` and `b` broadcast in device order;
- an omitted `uplo` resolves to [`Lower`](rstsr_common::flags::Lower) under
  [`RowMajor`](rstsr_common::flags::RowMajor) and [`Upper`](rstsr_common::flags::Upper) under
  [`ColMajor`](rstsr_common::flags::ColMajor).

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `solve_triangular((a, b))`: the triangle follows the device default order.
- `solve_triangular((a, b, uplo))`: an explicit triangle. The third element may
  also be an `Option<FlagUpLo>`, where `None` selects the default.

# Parameters

- `a`: the triangular matrix or the stack of such matrices, with at least two
  dimensions and square matrix axes. It is read-only in every form: even a
  mutable view or an owned tensor is only read.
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
    in `c_prefer` or `f_prefer` (row- or column-major preference, `ld` gaps
    allowed) is solved in place even when its order differs from the device
    default; slices matching neither preference run in a work buffer (per
    slice on BLAS devices) written back into it. A mutable `b` with a zero-stride
    (broadcast) batch axis is `InvalidLayout`.

  Forms that mean the same thing on every device are a 2-D `a` with a 1-D or
  2-D `b`, matched batch stacks, and a matrix right-hand side with a size-one
  batch axis (`(1, M, K)` under [`RowMajor`](rstsr_common::flags::RowMajor)) to share one matrix across
  a stack.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) or [`Upper`](rstsr_common::flags::Upper), the triangle of `a` that is
  read. When omitted it follows the device default order, as stated in the
  notice above.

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
- `a` and `b` live on different devices.

A singular triangle is not detected on any device: a zero on the diagonal
divides by zero, so the solution can contain infinite or `NaN` entries.

For a fallible version, use [`solve_triangular_f`].

# Examples

Only the named triangle is read, so the entries of the other triangle do not
matter:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 100.0, 1.0, 4.0], [2, 2].c(), &device));
let b = rt::asarray((vec![2.0_f64, 6.0], [2].c(), &device));
let x = rt::linalg::solve_triangular((&a, &b));
println!("{x}");
// [ 1 1.25]
let xu = rt::linalg::solve_triangular((a.view(), b.view(), Upper));
println!("{xu}");
// [ -74 1.5]
let bm = rt::asarray((vec![2.0_f64, 4.0, 6.0, 8.0], [2, 2].c(), &device));
let xm = rt::linalg::solve_triangular((&a, &bm));
println!("{xm}");
// [[ 1 2]
//  [ 1.25 1.5]]
# assert_eq!(format!("{x}"), "[ 1 1.25]");
# assert_eq!(format!("{xu}"), "[ -74 1.5]");
# assert_eq!(format!("{xm}"), "[[ 1 2]\n [ 1.25 1.5]]");
```

The same two matrices give different solutions when `uplo` is omitted, because
the default triangle follows the device order:

```rust
# use rstsr::prelude::*;
# let mut row = DeviceFaer::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceFaer::default();
# col.set_default_order(ColMajor);
let a_row = rt::asarray((vec![2.0_f64, 100.0, 1.0, 4.0], [2, 2].c(), &row));
let a_col = rt::asarray((vec![2.0_f64, 1.0, 100.0, 4.0], [2, 2].f(), &col));
let b_row = rt::asarray((vec![2.0_f64, 6.0], [2].c(), &row));
let b_col = rt::asarray((vec![2.0_f64, 6.0], [2].c(), &col));
let x_row = rt::linalg::solve_triangular((a_row.view(), b_row.view()));
let x_col = rt::linalg::solve_triangular((a_col.view(), b_col.view()));
println!("{x_row}");
// [ 1 1.25]
println!("{x_col}");
// [ -74 1.5]
# assert_eq!(format!("{x_row}"), "[ 1 1.25]");
# assert_eq!(format!("{x_col}"), "[ -74 1.5]");
```

# Numerical notes

- CPU BLAS devices call BLAS `?TRSM`, CUDA/HIP the vendor `trsm`, and Faer its
  own triangular solve. None of them returns a status for a singular factor.
- The solve always uses the non-transposed matrix, the left side, a non-unit
  diagonal, and a scale of one. There is no transposition, unit-diagonal or
  scaling argument.
- The triangle that is not named is neither read nor checked, so a full
  matrix may be passed as `a`.
- A zero-size system and an empty batch return empty results without a driver
  call.
- No finite check is performed.

# Notes of API accordance

- SciPy: `scipy.linalg.solve_triangular(a, b, trans=0, lower=False, unit_diagonal=False, overwrite_b=False, check_finite=True)`
  ([`scipy.linalg.solve_triangular`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_triangular.html))
- RSTSR: `rt::linalg::solve_triangular(args)`

NumPy and the Array API have no triangular solve; this function is an RSTSR
extension. Differences a caller porting code should know:

- Default triangle: SciPy defaults to `lower=False`, while RSTSR derives the
  triangle from the device default order.
- Missing options: RSTSR has no `trans`, `unit_diagonal`, `overwrite_b` or
  `check_finite` argument.
- Singular matrices: SciPy calls LAPACK `?TRTRS` and raises on its `info`.
  RSTSR does not detect a singular triangle.
- Batching: SciPy takes a 2-D `a` and a 1-D or 2-D `b`. RSTSR also solves
  stacks and broadcasts the batch shapes, with the right-hand-side rule of
  `# Parameters`.
- Stacking: In RSTSR the position of the matrix axes follows the device default
  order.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.solve_triangular`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_triangular.html)

## Related functions in RSTSR

- [`solve_general`], [`solve_symmetric`]: the general and the symmetric solve.
- [`cho_solve`], [`lu_solve`]: solves from a precomputed factorization.

## Variants of this function

- [`solve_triangular_f`]: the fallible version.
- [`SolveTriangularAPI`]: the dispatch trait that selects the implementation.
