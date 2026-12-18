Computes the LU decomposition with partial pivoting of a matrix, or of every matrix of a stack.

`lu` factors each matrix slice as `A = L[P] @ U`, equivalently `A = Π L U` where
`Π` is the permutation matrix with `Π[i, p[i]] = 1`. `p` holds 0-based row
indices, so row `i` of `Π L` is row `p[i]` of `L`. Rectangular matrices are
accepted.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the axis of `p` follows the same placement: the last axis under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first axis under
  [`ColMajor`](rstsr_common::flags::ColMajor).

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `lu(a)`: the factors with the row permutation `p`.
- `lu((a, permute_l))`: with `permute_l = true`, the permutation is applied to
  `L` instead, so `p` is absent and `A = l @ u`.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  Every stack element is factored independently; batch axes are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched.
  - Owned `Tensor` or a mutable view whose layout matches the device order:
    used as scratch. It is overwritten with the packed factors and is not
    returned, so its content afterwards must not be read.
  - A mutable view whose layout does not match the device order: factored in a
    contiguous work buffer and left untouched.
- `permute_l` (default `false`): whether to return `Π L` in place of `L` and
  drop `p`.

# Returns

[`LuResult`], whose fields are always freshly allocated; [`LuResult`] documents
the fields, their shapes under both device orders, the dtypes, and the tuple
conversions with their panic conditions.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceFaer` and `DeviceCpuSerial` implement none of them; calling `lu` on a
  Faer tensor is a compile-time error.

# Panics

- the input has fewer than two dimensions.

An exactly singular matrix is not an error: the factorization completes, and
`u` carries an exactly zero pivot. A matrix that is singular only numerically
factors with a tiny pivot instead.

For a fallible version, use [`lu_f`].

# Examples

This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
and `openblas`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
let factors = rt::linalg::lu(&a);
let p = factors.p.as_ref().expect("unpermuted LU carries the row permutation");
println!("p = {p}");
// p = [ 1 2 0]
println!("L =\n{}", factors.l);
// L =
// [[ 1 0 0]
//  [ 0 1 0]
//  [ 0.5 -0.25 1]]
println!("U =\n{}", factors.u);
// U =
// [[ 2 1 0]
//  [ 0 2 1]
//  [ 0 0 2.25]]
# assert_eq!(format!("p = {p}"), "p = [ 1 2 0]");
# assert_eq!(format!("L =\n{}", factors.l), "L =\n[[ 1 0 0]\n [ 0 1 0]\n [ 0.5 -0.25 1]]");
# assert_eq!(format!("U =\n{}", factors.u), "U =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2.25]]");
```

With `permute_l = true` the permutation is applied to `L`, so the result
converts to a two-tuple:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
let factors = rt::linalg::lu((&a, true));
println!("p = {:?}", factors.p);
// p = None
# assert!(factors.p.is_none());
let (pl, u) = factors.into();
println!("P L =\n{pl}");
// P L =
// [[ 0 1 0]
//  [ 0.5 -0.25 1]
//  [ 1 0 0]]
println!("U =\n{u}");
// U =
// [[ 2 1 0]
//  [ 0 2 1]
//  [ 0 0 2.25]]
# assert_eq!(format!("P L =\n{pl}"), "P L =\n[[ 0 1 0]\n [ 0.5 -0.25 1]\n [ 1 0 0]]");
# assert_eq!(format!("U =\n{u}"), "U =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0 0 2.25]]");
```

The shape `[2, 2, 3]` describes two 2x3 matrices under
[`RowMajor`](rstsr_common::flags::RowMajor) and three 2x2 matrices under
[`ColMajor`](rstsr_common::flags::ColMajor), so the permutation axis follows the
device order:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
# let row_data = vec![2.0_f64, 0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0];
# let col_data = vec![2.0_f64, 0.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0, 1.0, 0.0, 1.0, 1.0];
let a_row = rt::asarray((row_data, [2, 2, 3].c(), &row_device));
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let f_row = rt::linalg::lu(&a_row);
let f_col = rt::linalg::lu(&a_col);
println!("{:?} {:?}", f_row.p.as_ref().unwrap().shape(), f_col.p.as_ref().unwrap().shape());
// [2, 2] [2, 3]
# assert_eq!(format!("{:?} {:?}", f_row.l.shape(), f_row.u.shape()), "[2, 2, 2] [2, 2, 3]");
# assert_eq!(format!("{:?} {:?}", f_col.l.shape(), f_col.u.shape()), "[2, 2, 3] [2, 2, 3]");
```

# Numerical notes

- CPU BLAS devices call LAPACK `?GETRF` and CUDA/HIP the vendor `getrf`, both
  with partial (row) pivoting. `p` is derived from the LAPACK pivot sequence and
  is 0-based.
- `l` is unit lower trapezoidal: its diagonal entries are `1`, the rows beyond
  `K` hold the multipliers of the eliminated rows. `u` is upper trapezoidal.
- No equilibration, no complete pivoting, and no sign normalization of `u` are
  applied, so the factors depend on the backend's pivot choice for tied
  magnitudes.
- A zero-size slice and an empty batch return empty results without a driver
  call.
- No finite check is performed.

# Notes of API accordance

- SciPy: `scipy.linalg.lu(a, permute_l=False, overwrite_a=False, check_finite=True, p_indices=False)`
  ([`scipy.linalg.lu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu.html))
- RSTSR: `rt::linalg::lu(args)`

NumPy and the Array API have no LU decomposition. Differences a caller porting
code should know:

- Permutation form: SciPy returns a permutation matrix by default and row
  indices with `p_indices=True`. RSTSR returns row indices only.
- Result kind: SciPy returns a tuple, while RSTSR returns an [`LuResult`] whose
  tuple conversions depend on the form (see that type).
- In-place work: SciPy's `overwrite_a` is an opt-in hint, while RSTSR selects
  scratch use by the Rust ownership of the argument.
- RSTSR has no `check_finite` option, and accepts only `f32`, `f64` and their
  complex counterparts.
- Stacking: SciPy uses innermost matrix axes. In RSTSR the position of the
  matrix axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.lu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu.html)

## Related functions in RSTSR

- [`lu_factor`]: the same factorization in the packed form, with the pivot
  sequence instead of the row permutation.
- [`lu_solve`]: solves a system from either factorization.
- [`solve_general`]: solves a square system without exposing the factors.
- [`LuResult`], [`LuFactorResult`].

## Variants of this function

- [`lu_f`]: the fallible version.
- [`LuAPI`]: the dispatch trait that selects the implementation.
