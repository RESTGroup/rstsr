Solves a Hermitian (or real symmetric) positive-definite system `A x = b` from the Cholesky factor produced by [`cho_factor`].

`cho_solve` takes the factor `c` together with the triangle `uplo` that holds it,
and the right-hand side `b`. Only the `uplo` triangle of `c` is read, so a
factor whose other triangle contains unrelated values solves the same system. The
factor is never written.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a factor stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the batch shapes of the factor and of `b` broadcast in device order;
- the axes of `b` and of the solution follow the same placement.

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `cho_solve((factors, b))`: the factor and its triangle come from a
  [`ChoFactorResult`] (by value or by reference).
- `cho_solve((c, uplo, b))`: an explicit triangle.
- `cho_solve(((c, uplo), b))`: the nested spelling of the same form.

There is no form without a triangle; pass the flag explicitly or use the
[`ChoFactorResult`] of [`cho_factor`].

# Parameters

- `c`: the factor, with at least two dimensions and square matrix axes. It is
  read-only in every form, including a mutable view or an owned tensor: only the
  `uplo` triangle is read.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) or [`Upper`](rstsr_common::flags::Upper), the triangle of `c`
  that holds the factor. A [`ChoFactorResult`] carries the flag that
  [`cho_factor`] resolved.
- `b`: the right-hand side. Its rank relative to `c` selects the form:
  - the same rank as `c` is a matrix right-hand side `(..., N, K)`;
  - one rank less is a vector right-hand side `(..., N)`.
  - The batch shapes of `c` and `b` must broadcast in device order.
  - Read-only `b` (`&TensorAny` or a view): left untouched, and the solution is
    freshly allocated with the broadcast batch shape.
  - Mutable view or owned `Tensor`: the solution is written into `b` and `b` is
    returned. Its batch shape must already equal the broadcast batch shape. A
    matrix slice in `c_prefer` or `f_prefer` (`ld` gaps allowed) is solved in
    place even when its order differs from the device default; slices matching
    neither preference run in a work buffer (per slice on BLAS devices) written
    back into it. A mutable `b` with a zero-stride (broadcast) batch axis is
    `InvalidLayout`.

  A right-hand side of rank two next to a stacked (rank three) factor is a batch
  of vectors, one per stack element. To share one matrix across a stack, give it
  a size-one batch axis: `(1, N, K)` under [`RowMajor`](rstsr_common::flags::RowMajor) and `(N, K, 1)`
  under [`ColMajor`](rstsr_common::flags::ColMajor).

# Returns

The solution `x` with the dtype of the inputs and the shape of `b`'s inner axes
under the broadcast batch: `(..., N, K)` for a matrix right-hand side and
`(..., N)` for a vector one, with the matrix axes placed by the device order. A
read-only `b` gives a freshly allocated result; a mutable or owned `b` is
returned holding the solution.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceFaer` and `DeviceCpuSerial` implement none of them; calling
  `cho_solve` on a Faer tensor is a compile-time error.

# Panics

- the factor has fewer than two dimensions, or its matrix axes are not square;
- `b` has a rank other than `rank(c)` or `rank(c) - 1`, its inner row dimension
  does not match the factor, or the batch shapes do not broadcast in device
  order;
- a mutable or owned `b` would have to grow to the broadcast batch shape;
- the factor and `b` live on different devices.

A singular factor is not detected: `cho_solve` composes two triangular solves
and reports no failure, so a zero pivot can produce infinite or `NaN` entries.

For a fallible version, use [`cho_solve_f`].

# Examples

This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
and `openblas`:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
let factors = rt::linalg::cho_factor(&a);
let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
let x = rt::linalg::cho_solve((&factors, &b));
println!("{x}");
// [ 1 2]
```

Only the named triangle of the factor is read, so an unrelated value in the
other triangle does not change the solution:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
// only the lower triangle is read; 99 is never used
let c = rt::asarray((vec![2.0_f64, 99.0, 1.0, 2.0], [2, 2].c(), &device));
let x = rt::linalg::cho_solve((&c, Lower, &b));
println!("{x}");
// [ 1 2]
```

With one vector right-hand side per matrix, the solution shape follows the
device order:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
# let data = vec![4.0_f64, 2.0, 2.0, 5.0, 9.0, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0];
# let b_data = vec![8.0_f64, 12.0, 9.0, 8.0, 3.0, 4.0];
let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row_device));
let b_row = rt::asarray((b_data.clone(), [3, 2].c(), &row_device));
let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
let b_col = rt::asarray((b_data, [2, 3].f(), &col_device));
let x_row = rt::linalg::cho_solve((&rt::linalg::cho_factor(&a_row), &b_row));
let x_col = rt::linalg::cho_solve((&rt::linalg::cho_factor(&a_col), &b_col));
println!("{:?} {:?}", x_row.shape(), x_col.shape());
// [3, 2] [2, 3]
# assert_eq!(format!("{x_row}"), "[[ 1 2]\n [ 1 2]\n [ 3 4]]");
# assert_eq!(format!("{x_col}"), "[[ 1 1 3]\n [ 2 2 4]]");
```

# Numerical notes

- The solve composes two triangular solves, `L z = b` then `Lᴴ x = z` for
  [`Lower`](rstsr_common::flags::Lower), and `Uᴴ z = b` then `U x = z` for
  [`Upper`](rstsr_common::flags::Upper). For a complex input the transpose is the
  conjugate transpose.
- The factor is assumed to come from a Hermitian positive-definite matrix. A
  factor that is not triangular in the named triangle gives undefined results
  rather than an error.
- A zero-size right-hand side returns an empty solution without a driver call.
- No finite check is performed.

# Notes of API accordance

- SciPy: `scipy.linalg.cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True)`
  ([`scipy.linalg.cho_solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cho_solve.html))
- RSTSR: `rt::linalg::cho_solve(args)`

NumPy and the Array API have no Cholesky solve. Differences a caller porting
code should know:

- Right-hand side batching: SciPy fixes the core rank of `b` (one or two axes)
  and broadcasts the remaining batch axes, so a 2-D `b` is one matrix shared by
  every stacked factor. RSTSR decides by the rank of `b` relative to the
  factor, so a 2-D `b` next to a stacked factor is a batch of vectors; use a
  size-one batch axis to share one matrix.
- Singularity: SciPy calls LAPACK `?POTRS`, whose `info` reports argument
  errors only; neither SciPy nor RSTSR detects a singular factor, and both
  return non-finite entries.
- In-place work: SciPy's `overwrite_b` is an opt-in hint, while RSTSR selects
  mutation by the Rust ownership of `b`.
- RSTSR has no `check_finite` option.
- Stacking: SciPy uses innermost matrix axes. In RSTSR the position of the
  matrix axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.cho_solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cho_solve.html)

## Related functions in RSTSR

- [`cho_factor`]: produces the factor and the triangle this function takes.
- [`cholesky`]: the same factorization as a plain tensor.
- [`solve_symmetric`], [`solve_general`]: solves without a precomputed factor.
- [`ChoFactorResult`].

## Variants of this function

- [`cho_solve_f`]: the fallible version.
- [`ChoSolveAPI`]: the dispatch trait that selects the implementation.
