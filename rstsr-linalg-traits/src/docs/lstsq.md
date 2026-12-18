Solves a linear least-squares problem for a matrix, or for every matrix of a stack.

`lstsq` solves `min ||a x - b||₂` for every matrix slice of `a`. A tall slice
(`M > N`) gives the least-squares solution; a wide or square slice (`M <= N`)
gives the minimum-norm solution. Rectangular slices are accepted.

This family is implemented by the CPU BLAS devices and by CUDA/HIP, and not by
`DeviceFaer`, so every example below uses `DeviceOpenBLAS` and needs the facade
features `linalg` and `openblas`.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of `a` are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor), and the result fields keep that
  placement;
- the right-hand-side axes of `b` follow the same rule, and the vector form of
  `b` is the one with one inner axis fewer than `a`;
- the batch shapes of `a` and `b` broadcast in device order, which aligns them
  from the right under [`RowMajor`](rstsr_common::flags::RowMajor) and from the
  left under [`ColMajor`](rstsr_common::flags::ColMajor).

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `lstsq((a, b))`: the least-squares solve with the default cutoff.
- `lstsq((a, b, rcond))`: the same with an explicit relative cutoff.

`b` is either a matrix right-hand side or a vector right-hand side. There is no
driver argument, no builder and no `None` spelling of `rcond`.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  - Read-only `a` (`&TensorAny` or a view): copied into a work buffer in the
    device order, so the caller's tensor is left untouched.
  - Owned `Tensor` or an in-order mutable view whose batch already matches the
    broadcast plan: scratch. The driver consumes it in place, and the call does
    not roll back after a later failure. On the CPU BLAS devices this holds for
    a tall and for a wide slice; on CUDA/HIP only a tall slice is consumed, and
    a wide mutable `a` is copied and left untouched. A padded in-order input is
    consumed in its logical cells.
  - An off-order mutable view, and an input whose batch must be broadcast, are
    copied and left untouched.
- `b`: the right-hand side, on the same device as `a`. Its rank must be the rank
  of `a` (matrix form) or one axis fewer (vector form), and its row dimension
  must equal `M`.
  - `b` is only read, including when it is passed as a mutable view. An owned
    `b` is consumed without being written.
- `rcond`: the relative cutoff of the small singular values, a real scalar of
  the input's real dtype. A singular value at or below `rcond * s_max` counts as
  zero, where `s_max` is the largest singular value of that slice. The default
  is `eps * max(M, N)`, with `eps` the machine epsilon of the input's real
  dtype. `NaN` is refused before any conversion, allocation or driver call.

# Returns

[`LstsqResult`], whose `x`, `residuals`, `rank` and `s` fields are freshly
allocated and never alias an input; [`LstsqResult`] documents the field shapes,
dtypes and the tuple conversion.

One distinction belongs here: a vector right-hand side squeezes the
right-hand-side axis of `x`, and its `residuals` take the batch shape instead of
one value per right-hand side.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form, through
  LAPACK `?GELSD`.
- `DeviceCuda` and `DeviceHip` implement every form as a composite of a thin
  `GESVD` and the device matmul, because cuSOLVER and hipSOLVER have no `GELSD`
  driver. The composite has no row scaling and no host fallback; it is intended
  for inputs whose entries, singular values, projections, solution and squared
  residual sums stay in the normal range of the real storage type.
- `DeviceFaer` and `DeviceCpuSerial` implement none of it: on `DeviceFaer` the
  call is a compile-time error.

# Panics

- `a` has fewer than two dimensions, `b` has neither the rank of `a` nor one
  axis fewer, `b`'s row dimension does not match `M`, or the batch shapes do
  not broadcast in device order;
- `a` and `b` live on different devices;
- `rcond` is `NaN`;
- on the CPU BLAS devices the driver reports a non-finite input, an illegal
  argument, a failed convergence or a workspace allocation failure;
- on CUDA/HIP the solver library is unavailable, no compute rule serves the
  output type, or a row-major operand is taller than the relayout bridge
  supports.

On CUDA/HIP a slice whose `GESVD` call fails is NaN-filled and recorded in the
stream poison slot by default. A slice whose call succeeds but returns
non-finite, negative or increasing singular values is guarded instead: it
returns a `NaN` `x` with `rank = 0` and records no poison entry. With
`linalg_check_info`, both cases return `InvalidValue`, which this panic anchor
unwraps.

For a fallible version, use [`lstsq_f`].

# Examples

A tall full-rank system with a matrix right-hand side on a row-major OpenBLAS
device:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0], [3, 2].c(), &device));
let b = rt::asarray((vec![4.0_f64, -2.0, 3.0, 1.0, 5.0, 1.0], [3, 2].c(), &device));
let result = rt::linalg::lstsq((&a, &b));
println!("x:\n{}", result.x);
// x:
// [[ 2 -1]
//  [ 3 1]]
println!("residuals:\n{}", result.residuals);
// residuals:
// [ 25 1]
println!("rank:\n{}", result.rank);
// rank:
// 2
# assert_eq!(format!("{}", result.x), "[[ 2 -1]\n [ 3 1]]");
# assert_eq!(format!("{}", result.residuals), "[ 25 1]");
# assert_eq!(format!("{}", result.rank), "2");
```

A vector right-hand side squeezes the right-hand-side axis of `x`, and its
residual becomes a 0-d tensor:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
# let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0], [3, 2].c(), &device));
let bv = rt::asarray((vec![4.0_f64, 3.0, 5.0], [3].c(), &device));
let rv = rt::linalg::lstsq((&a, &bv));
println!("vector x:\n{}", rv.x);
// vector x:
// [ 2 3]
println!("vector residuals:\n{}", rv.residuals);
// vector residuals:
// 25
println!("vector rank:\n{}", rv.rank);
// vector rank:
// 2
# assert_eq!(format!("{}", rv.x), "[ 2 3]");
# assert_eq!(format!("{}", rv.residuals), "25");
# assert_eq!(format!("{}", rv.rank), "2");
```

A stack holds one system per batch element. The matrix axes are the last two
under [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
[`ColMajor`](rstsr_common::flags::ColMajor), and the result axes follow the same
placement:

```rust
# use rstsr::prelude::*;
# let mut row = DeviceOpenBLAS::default();
# row.set_default_order(RowMajor);
# let mut col = DeviceOpenBLAS::default();
# col.set_default_order(ColMajor);
let a_row = rt::asarray((vec![2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0], [2, 3, 2].c(), &row));
let b_row = rt::asarray((vec![4.0_f64, 0.0, 3.0, 0.0, 5.0, 2.0, 4.0, 0.0, 3.0, 0.0, 5.0, 2.0], [2, 3, 2].c(), &row));
let rr = rt::linalg::lstsq((&a_row, &b_row));
println!("row-major shapes x={:?} residuals={:?} s={:?} rank={:?}", rr.x.shape(), rr.residuals.shape(), rr.s.shape(), rr.rank.shape());
// row-major shapes x=[2, 2, 2] residuals=[2, 2] s=[2, 2] rank=[2]
println!("row-major s:\n{}", rr.s);
// row-major s:
// [[ 2 1]
//  [ 4 2]]
let a_col = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 2.0, 0.0], [3, 2, 2].f(), &col));
let b_col = rt::asarray((vec![4.0_f64, 3.0, 5.0, 0.0, 0.0, 2.0, 4.0, 3.0, 5.0, 0.0, 0.0, 2.0], [3, 2, 2].f(), &col));
let rc = rt::linalg::lstsq((&a_col, &b_col));
println!("col-major shapes x={:?} residuals={:?} s={:?} rank={:?}", rc.x.shape(), rc.residuals.shape(), rc.s.shape(), rc.rank.shape());
// col-major shapes x=[2, 2, 2] residuals=[2, 2] s=[2, 2] rank=[2]
println!("col-major s:\n{}", rc.s);
// col-major s:
// [[ 2 4]
//  [ 1 2]]
# assert_eq!(format!("{}", rr.s), "[[ 2 1]\n [ 4 2]]");
# assert_eq!(format!("{}", rc.s), "[[ 2 4]\n [ 1 2]]");
```

# Elaborated examples

## Wide system

A wide slice (`M <= N`) gives the minimum-norm solution and an empty residual:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a_wide = rt::asarray((vec![2.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0], [2, 3].c(), &device));
let b_wide = rt::asarray((vec![4.0_f64, 3.0], [2].c(), &device));
let r_wide = rt::linalg::lstsq((&a_wide, &b_wide));
println!("wide x:\n{}", r_wide.x);
// wide x:
// [ 2 3 0]
println!("wide residuals:\n{}", r_wide.residuals);
// wide residuals:
// []
println!("wide rank:\n{}", r_wide.rank);
// wide rank:
// 2
# assert_eq!(format!("{}", r_wide.x), "[ 2 3 0]");
# assert_eq!(format!("{}", r_wide.residuals), "[]");
# assert_eq!(format!("{}", r_wide.rank), "2");
```

# Numerical notes

- `s` holds the singular values of `a` in the real counterpart of the input
  dtype, in descending order, and `rank` holds the number of them strictly above
  `rcond * s_max`. An explicit `rcond <= 0` or `rcond >= 1` is clamped to `eps`
  on CUDA/HIP, as reference LAPACK `DLALSD` does; on the CPU BLAS devices the
  result for those degenerate values depends on the vendor build.
- A tall full-rank slice (`M > N` and `rank == N`) reports the column sums of
  squares of `b - a x` in `residuals`, which is the square of the 2-norm, not
  the norm itself. A tall slice with `rank < N` reports `NaN` in every entry,
  and a slice with `M <= N` contributes nothing because the axis is empty. A
  slice with `N == 0 < M` reports the column sums of squares of `b`.
- A rank-deficient slice still returns a solution: `x` is the truncated-SVD
  solution, not `NaN`. Only the residuals are `NaN`. An all-zero `a` gives a
  zero `x` with `rank = 0`.
- A zero-size slice is synthesized without a driver call, and an empty batch
  runs no slice at all. A slice with `M, N > 0` and `K = 0` still runs the
  driver on every implementing device, with the CPU `?GELSD` call padding the
  right-hand side to one column.
- No scaling or equilibration is applied to `a` or `b`, and no finite check is
  performed: a non-finite input reaches the driver, and a non-finite `b`
  propagates through the arithmetic without an error on CUDA/HIP.

# Notes of API accordance

- NumPy: `numpy.linalg.lstsq(a, b, rcond=None)`
  ([`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html))
- SciPy: `scipy.linalg.lstsq(a, b, cond=None, overwrite_a=False, overwrite_b=False, check_finite=True, lapack_driver=None)`
  ([`scipy.linalg.lstsq`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html))
- LAPACK: [`?GELSD`](https://netlib.org/lapack/explore-html/)
- RSTSR: `rt::linalg::lstsq((a, b))` or `rt::linalg::lstsq((a, b, rcond))`

Differences a caller porting code should know:

- Default cutoff: NumPy and RSTSR use `eps * max(M, N)`, while SciPy's
  `cond=None` means bare `eps`. The two give different ranks on a graded
  spectrum. SciPy also refuses a negative `cond` with `ValueError`, while RSTSR
  forwards a degenerate `rcond` to the vendor driver on the CPU BLAS devices and
  clamps it on CUDA/HIP.
- Options: SciPy takes `lapack_driver` (`'gelsd'`, `'gelsy'`, `'gelss'`, with
  `None` resolving to `'gelsd'`), `overwrite_a`, `overwrite_b` and
  `check_finite`. RSTSR has none of them: the CPU BLAS devices always run
  `?GELSD`, CUDA/HIP always run the composite, the Rust ownership of the argument
  decides whether `a` is consumed, and no finite check is performed.
- Stacking: NumPy's `lstsq` is 2-D only, and SciPy's vector right-hand side is
  1-D only. RSTSR accepts stacked `a` and a batched vector right-hand side, and
  the position of the matrix axes follows the device default order.
- Residuals: NumPy returns an empty array whenever `rank != N` or `M <= N`,
  while RSTSR follows SciPy and returns `NaN` for a tall slice with `rank < N`.
- Return type: NumPy and SciPy return the tuple `(x, residuals, rank, s)`;
  RSTSR returns [`LstsqResult`], whose `rank` is a `usize` tensor rather than a
  scalar.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)
- [`scipy.linalg.lstsq`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html)

## Related functions in RSTSR

- [`solve_general`]: the square full-rank system, solved directly.
- [`pinv`]: the pseudoinverse, which uses the same singular-value cutoff.
- [`matrix_rank`]: the numerical rank alone.
- [`svd`], [`svdvals`]: the singular values behind the cutoff.
- [`LstsqResult`].

## Variants of this function

- [`lstsq_f`]: the fallible version.
- [`LstsqAPI`]: the dispatch trait that selects the implementation.
