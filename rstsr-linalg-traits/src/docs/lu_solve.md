Solves a linear system from an LU factorization produced by [`lu_factor`] or [`lu`].

`lu_solve` applies the pivot sequence to the right-hand side and then performs
two triangular solves, so it solves `A x = b`, or `Aᵀ x = b` or `Aᴴ x = b` when
a transposition is requested. The factors are only read.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a factor stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the batch shapes of the factors and of `b` broadcast in device order;
- the axes of `b` and of the solution follow the same placement.

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `lu_solve((lu, piv, b))`: the packed factors and the pivot sequence.
- `lu_solve((lu, piv, b, trans))`: the same with a transposition.
- `lu_solve(((lu, piv), b))`: the nested spelling of the two forms above.
- `lu_solve((factors, b))`: a [`LuFactorResult`] by value or by reference.
- `lu_solve((&lu_result, b))`: the explicit factors of an [`LuResult`] that
  carries its row permutation.

Every form takes an optional trailing `trans`.

# Parameters

- `lu`, `piv` or `lu_result`: the factorization. The factors are read-only in
  every form, including a mutable view. Each slice must be square `N`-by-`N`,
  and the pivot axis must hold exactly `N` entries with the batch shape of the
  factors.
- `b`: the right-hand side. Its rank relative to the factors selects the form:
  - the same rank as the factors is a matrix right-hand side `(..., N, K)`;
  - one rank less is a vector right-hand side `(..., N)`.
  - The batch shapes of the factors and `b` must broadcast in device order.
  - Read-only `b` (`&TensorAny` or a view): left untouched, and the solution is
    freshly allocated with the broadcast batch shape.
  - Mutable view or owned `Tensor`: the solution is written into `b` and `b` is
    returned. Its batch shape must already equal the broadcast batch shape. A
    matrix slice in `c_prefer` or `f_prefer` (`ld` gaps allowed) is solved in
    place even when its order differs from the device default; slices matching
    neither preference run in a work buffer (per slice on BLAS devices) written
    back into it. A mutable `b` with a zero-stride (broadcast) batch axis is
    `InvalidLayout`.

  A right-hand side of rank two next to stacked (rank three) factors is a batch
  of vectors, one per stack element. To share one matrix across a stack, give it
  a size-one batch axis: `(1, N, K)` under [`RowMajor`](rstsr_common::flags::RowMajor) and `(N, K, 1)`
  under [`ColMajor`](rstsr_common::flags::ColMajor).
- `trans` (default [`NoTrans`](rstsr_common::flags::NoTrans)): [`NoTrans`](rstsr_common::flags::NoTrans) solves
  `A x = b`, [`Trans`](rstsr_common::flags::Trans) solves `Aᵀ x = b`, and
  [`ConjTrans`](rstsr_common::flags::ConjTrans) solves `Aᴴ x = b`. The conjugate-only
  variant is refused.

# Returns

The solution `x` with the dtype of the inputs and the shape of `b`'s inner axes
under the broadcast batch. A read-only `b` gives a freshly allocated result; a
mutable or owned `b` is returned holding the solution.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceFaer` and `DeviceCpuSerial` implement none of them; calling
  `lu_solve` on a Faer tensor is a compile-time error.

# Panics

- the factors have fewer than two dimensions, are not square, or `l` and `u`
  have different shapes;
- the pivot axis does not hold exactly `N` entries with the batch shape of the
  factors;
- `b` has a rank other than `rank(factors)` or `rank(factors) - 1`, its inner
  row dimension does not match the factors, or the batch shapes do not
  broadcast in device order;
- a mutable or owned `b` would have to grow to the broadcast batch shape;
- an [`LuResult`] without a row permutation (the `permute_l` form of [`lu`]) is
  passed as explicit factors;
- `trans` is the conjugate-only variant;
- the factors and `b` live on different devices.

A singular factorization is not detected: the triangular solve divides by a zero
pivot, so the solution can contain infinite or `NaN` entries.

For a fallible version, use [`lu_solve_f`].

# Examples

This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
and `openblas`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 1.0, 2.0], [2, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
let factors = rt::linalg::lu_factor(&a);
let x = rt::linalg::lu_solve((&factors.lu, &factors.piv, &b));
println!("x = {x}");
// x = [ 2 0.5]
# assert_eq!(format!("x = {x}"), "x = [ 2 0.5]");
# assert!(rt::allclose(&rt::matmul(a.view(), x.view()), &b, Some(1e-12)));
```

Next to stacked factors, a rank-two right-hand side is a batch of vectors, one
per factor slice. Under the two device orders the same two systems give the
same solutions along the other axis:

```rust
# use rstsr::prelude::*;
# let mut row = DeviceOpenBLAS::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceOpenBLAS::default();
# col.set_default_order(ColMajor);
# let data = vec![2.0_f64, 0.0, 1.0, 2.0, 2.0, 1.0, 4.0, 3.0];
# let cdata = vec![2.0_f64, 1.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0];
# let bdata = vec![4.0_f64, 3.0, 1.0, 1.0];
let a_row = rt::asarray((data, [2, 2, 2].c(), &row));
let a_col = rt::asarray((cdata, [2, 2, 2].f(), &col));
// one vector right-hand side per factor slice
let b_row = rt::asarray((bdata.clone(), [2, 2].c(), &row));
let b_col = rt::asarray((bdata, [2, 2].f(), &col));
let f_row = rt::linalg::lu_factor(&a_row);
let f_col = rt::linalg::lu_factor(&a_col);
let x_row = rt::linalg::lu_solve((&f_row.lu, &f_row.piv, &b_row));
let x_col = rt::linalg::lu_solve((&f_col.lu, &f_col.piv, &b_col));
println!("{x_row}");
// [[ 2 0.5]
//  [ 1 -1]]
println!("{x_col}");
// [[ 2 1]
//  [ 0.5 -1]]
# assert_eq!(format!("{x_row}"), "[[ 2 0.5]\n [ 1 -1]]");
# assert_eq!(format!("{x_col}"), "[[ 2 1]\n [ 0.5 -1]]");
# for kk in 0..2 {
#     assert!(rt::allclose(&rt::matmul(a_row.i((kk, .., ..)), x_row.i((kk, ..))), &b_row.i((kk, ..)), Some(1e-12)));
# }
```

# Numerical notes

- The solve applies the pivot swaps to the right-hand side and then two
  triangular solves with BLAS `?TRSM` (CPU BLAS devices) or the vendor `trsm`
  (CUDA/HIP). It does not call LAPACK `?GETRS`.
- For `Aᵀ x = b` and `Aᴴ x = b` the order of the steps is reversed: the upper
  factor is solved first and the pivot swaps are applied last.
- A zero-size slice and an empty batch return empty results without a driver
  call.
- No finite check is performed.

# Notes of API accordance

- SciPy: `scipy.linalg.lu_solve(lu_and_piv, b, trans=0, overwrite_b=False, check_finite=True)`
  ([`scipy.linalg.lu_solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu_solve.html))
- RSTSR: `rt::linalg::lu_solve(args)`

NumPy and the Array API have no LU solve. Differences a caller porting code
should know:

- Right-hand side batching: SciPy fixes the core rank of `b` (one or two axes)
  and broadcasts the remaining batch axes, so a 2-D `b` is one matrix shared by
  every stacked factorization, and a 1-D `b` broadcasts over the stack. RSTSR
  decides by the rank of `b` relative to the factors, so a 2-D `b` next to
  stacked factors is a batch of vectors, and a 1-D `b` is accepted only next to
  2-D factors.
- Transposition: SciPy takes `trans` as `0`, `1` or `2`. RSTSR takes a
  [`FlagTrans`](rstsr_common::flags::FlagTrans) value and refuses the conjugate-only variant.
- In-place work: SciPy's `overwrite_b` is an opt-in hint, while RSTSR selects
  mutation by the Rust ownership of `b`.
- RSTSR has no `check_finite` option.
- Stacking: SciPy uses innermost matrix axes. In RSTSR the position of the
  matrix axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.lu_solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu_solve.html)

## Related functions in RSTSR

- [`lu_factor`], [`lu`]: produce the factorizations this function takes.
- [`solve_general`]: solves a square system without a precomputed
  factorization.
- [`LuFactorResult`], [`LuResult`].

## Variants of this function

- [`lu_solve_f`]: the fallible version.
- [`LuSolveAPI`]: the dispatch trait that selects the implementation.
