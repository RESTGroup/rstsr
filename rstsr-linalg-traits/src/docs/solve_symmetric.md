Solves a symmetric or Hermitian system `A x = b`, or a stack of such systems.

`solve_symmetric` factors `a` with the Bunch-Kaufman factorization and solves
the system in one call. It does not require `a` to be positive definite: any
nonsingular symmetric or Hermitian matrix is accepted. Only the triangle of `a`
named by `uplo` is read, and `a` is never written.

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

- `solve_symmetric((a, b))`: default structure and triangle.
- `solve_symmetric((a, b, uplo))`: an explicit triangle.
- `solve_symmetric((a, b, hermi))`: selects the structure for a complex `a`.
- `solve_symmetric((a, b, hermi, uplo))`: both options; `uplo` may also be an
  `Option<FlagUpLo>` here.

The third positional argument is the structure flag, not the triangle.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes. It is read-only in every form: even a mutable view or an
  owned tensor is only read.
  - A mutable or owned `a` must already have the broadcast batch shape of `a`
    and `b`; a read-only `a` broadcasts freely.
- `b`: the right-hand side. Its rank relative to `a` selects the form:
  - the same rank as `a` is a matrix right-hand side `(..., M, K)`;
  - one rank less is a vector right-hand side `(..., M)`.
  - The batch shapes of `a` and `b` must broadcast in device order.
  - Read-only `b` (`&TensorAny` or a view): left untouched, and the solution is
    freshly allocated with the broadcast batch shape.
  - Mutable view or owned `Tensor`: the solution is written into `b` and `b` is
    returned. Its batch shape must already equal the broadcast batch shape. A
    matrix slice in `c_prefer` or `f_prefer` (`ld` gaps allowed) is solved in
    place even when its order differs from the device default; slices matching
    neither preference run in a work buffer (per slice on BLAS devices) written
    back into it. A mutable `b` with a zero-stride (broadcast) batch axis is
    `InvalidLayout`.

  A right-hand side of rank two next to a stacked (rank three) `a` is a batch of
  vectors, one per stack element. To share one matrix across a stack, give it a
  size-one batch axis: `(1, M, K)` under [`RowMajor`](rstsr_common::flags::RowMajor) and `(M, K, 1)`
  under [`ColMajor`](rstsr_common::flags::ColMajor).
- `hermi` (default `true`): `true` completes the named triangle of a complex `a`
  as Hermitian; `false` completes it as complex symmetric. It has no effect on a
  real `a`.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) or [`Upper`](rstsr_common::flags::Upper), the triangle that is read.
  When omitted it follows the device default order, as stated in the notice
  above.

# Returns

The solution `x` with the dtype of the inputs and the shape of `b`'s inner axes
under the broadcast batch: `(..., M, K)` for a matrix right-hand side and
`(..., M)` for a vector one, with the matrix axes placed by the device order. A
read-only `b` gives a freshly allocated result; a mutable or owned `b` is
returned holding the solution.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` implements every form; the complex Hermitian form needs
  `cusolverDnXhetrf` and `cusolverDnXhetrs` (CUDA 13.4 or newer) and is refused
  with `UnImplemented` on an older toolkit.
- `DeviceHip` implements the real `f32` form. It refuses, with `UnImplemented`,
  a solve with a right-hand side for `f64` and for complex symmetric input, and
  it refuses the complex Hermitian form entirely. HIP also refuses any `a` that
  contains a `NaN` or an infinite value, including in the triangle that is not
  read.
- `DeviceFaer` and `DeviceCpuSerial` implement none of them; calling
  `solve_symmetric` on a Faer tensor is a compile-time error.

# Panics

- `a` has fewer than two dimensions, or its matrix axes are not square;
- `b` has a rank other than `rank(a)` or `rank(a) - 1`, its inner row dimension
  does not match `a`, or the batch shapes do not broadcast in device order;
- a mutable or owned `b` would have to grow to the broadcast batch shape, or a
  mutable `a` would have to grow to it;
- `a` and `b` live on different devices;
- on CPU BLAS devices, `a` is singular: the LAPACK `SYSV` or `HESV` routine
  reports the zero pivot, and the call returns `InvalidValue`;
- a backend refuses the request, as `# Device support` states.

On CUDA/HIP, a singular `a` instead NaN-fills the failed slice and records it in
the stream poison slot by default. With `linalg_check_info`, the call returns
`InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`solve_symmetric_f`].

# Examples

This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
and `openblas`:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![2.0_f64, 1.0, 1.0, 2.0], [2, 2].c(), &device));
let b = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &device));
let x = rt::linalg::solve_symmetric((&a, &b));
println!("{x}");
// [ 1 1]
```

The same values give different solutions when only one triangle of `a` is
meaningful, because the omitted triangle follows the device default order:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 2.0], [2, 2].c(), &row_device));
let b = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &row_device));
let row = rt::linalg::solve_symmetric((&a, &b));
println!("{row}");
// [ 1.5 1.5]
let a_col = rt::asarray((vec![2.0_f64, 1.0, 0.0, 2.0], [2, 2].c(), &col_device));
let b_col = rt::asarray((vec![3.0_f64, 3.0], [2].c(), &col_device));
let col = rt::linalg::solve_symmetric((&a_col, &b_col));
println!("{col}");
// [ 1 1]
```

# Numerical notes

- CPU BLAS devices call LAPACK `?SYSV` (real and complex symmetric) or `?HESV`
  (complex Hermitian); CUDA/HIP compose the vendor factorization and solve. The
  factors are internal and are not returned.
- The matrix is not assumed positive definite. A symmetric indefinite but
  nonsingular `a` solves normally; only a zero pivot is reported as a failure,
  and only on CPU BLAS devices and with `linalg_check_info` on CUDA/HIP.
- For a complex Hermitian input the imaginary part of the diagonal is ignored.
- No condition estimate is computed and no ill-conditioning warning is issued.
- A zero-size right-hand side still runs the factorization, so a singular `a`
  can be reported even when no solution is needed.
- No finite check is performed on CPU BLAS devices and CUDA.

# Notes of API accordance

- SciPy: `scipy.linalg.solve(a, b, ..., assume_a='sym' | 'her', lower=False, overwrite_a=False, overwrite_b=False, check_finite=True, transposed=False)`
  ([`scipy.linalg.solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html))
- RSTSR: `rt::linalg::solve_symmetric(args)`

NumPy and the Array API have no structure-aware solve; their `solve` is the
general one. Differences a caller porting code should know:

- Structure: SciPy detects the structure of `a` or takes it from `assume_a`,
  and its `'sym'`/`'her'` routes add a condition estimate and a warning for
  ill-conditioned systems. RSTSR always takes the indefinite Bunch-Kaufman
  path, never detects structure, and issues no warning.
- Default triangle: SciPy defaults to `lower=False`, while RSTSR derives the
  triangle from the device default order.
- Transposition: SciPy has `transposed`; RSTSR solves `A x = b` only.
- Right-hand side batching: SciPy fixes the core rank of `b` and broadcasts the
  remaining batch axes, so a 2-D `b` is one matrix shared by every stacked `a`.
  RSTSR decides by the rank of `b` relative to `a`, so a 2-D `b` next to a
  stacked `a` is a batch of vectors; use a size-one batch axis to share one
  matrix.
- In-place work: SciPy's `overwrite_a` and `overwrite_b` are opt-in hints. In
  RSTSR only `b` can receive the solution, and `a` is never written.
- RSTSR has no `check_finite` option on CPU BLAS devices and CUDA; HIP refuses
  non-finite input instead.
- Stacking: SciPy uses innermost matrix axes. In RSTSR the position of the
  matrix axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html)

## Related functions in RSTSR

- [`solve_general`]: the general square solve without a structure assumption.
- [`cholesky`], [`cho_factor`], [`cho_solve`]: the positive-definite route.
- [`ldl`]: exposes the factors of the same Bunch-Kaufman factorization.

## Variants of this function

- [`solve_symmetric_f`]: the fallible version.
- [`SolveSymmetricAPI`]: the dispatch trait that selects the implementation.
