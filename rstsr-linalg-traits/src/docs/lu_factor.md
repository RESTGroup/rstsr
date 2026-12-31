Computes the packed LU factorization with partial pivoting of a matrix, or of every matrix of a stack.

`lu_factor` performs the same factorization as [`lu`] and returns it in the
packed form: `lu` holds `U` on and above the diagonal and the multipliers of the
unit lower `L` strictly below it, and `piv` holds the 0-based row swaps LAPACK
performed. [`lu_solve`] takes this pair directly.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the axis of `piv` follows the same placement: the last axis under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first axis under
  [`ColMajor`](rstsr_common::flags::ColMajor).

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  Rectangular matrices are accepted. Every stack element is factored
  independently; batch axes are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched, and `lu` is freshly
    allocated.
  - Owned `Tensor` or a mutable view whose matrix slices are in `c_prefer` or
    `f_prefer` (`ld` gaps allowed): factored in place and returned as `lu`, so
    the input and the result share their storage — also when the slice order
    differs from the device default order on BLAS devices.
  - A mutable view with matrix slices matching neither preference: factored
    per slice in a work buffer on BLAS devices (one buffer on other devices)
    that is written back into it, and returned as `lu`. On BLAS devices and
    CUDA/HIP a zero-stride (broadcast) mutable batch axis is `InvalidLayout`.

# Returns

[`LuFactorResult`]. Its `piv` field is always freshly allocated, and its `lu`
field is freshly allocated for a read-only input and is the input itself for an
owned or mutable one; [`LuFactorResult`] documents the fields, their shapes
under both device orders, and the tuple conversion.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceFaer` and `DeviceCpuSerial` implement none of them; calling
  `lu_factor` on a Faer tensor is a compile-time error.

# Panics

- the input has fewer than two dimensions.

An exactly singular matrix is not an error: the factorization completes, and
`lu` carries an exactly zero pivot on its diagonal. A matrix that is singular
only numerically factors with a tiny pivot instead.

For a fallible version, use [`lu_factor_f`].

# Examples

This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
and `openblas`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0], [3, 3].c(), &device));
let result = rt::linalg::lu_factor(&a);
println!("lu =\n{}", result.lu);
// lu =
// [[ 2 1 0]
//  [ 0 2 1]
//  [ 0.5 -0.25 2.25]]
println!("piv = {}", result.piv);
// piv = [ 2 2 2]
# assert_eq!(format!("lu =\n{}", result.lu), "lu =\n[[ 2 1 0]\n [ 0 2 1]\n [ 0.5 -0.25 2.25]]");
# assert_eq!(format!("piv = {}", result.piv), "piv = [ 2 2 2]");
```

The shape `[2, 2, 3]` describes two 2x3 matrices under
[`RowMajor`](rstsr_common::flags::RowMajor) and three 2x2 matrices under
[`ColMajor`](rstsr_common::flags::ColMajor), so the pivot axis follows the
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
let r_row = rt::linalg::lu_factor(&a_row);
let r_col = rt::linalg::lu_factor(&a_col);
println!("{:?} {:?}", r_row.piv.shape(), r_col.piv.shape());
// [2, 2] [2, 3]
# assert_eq!(format!("{:?}", r_row.lu.shape()), "[2, 2, 3]");
# assert_eq!(format!("{:?}", r_col.lu.shape()), "[2, 2, 3]");
```

# Numerical notes

- CPU BLAS devices call LAPACK `?GETRF` and CUDA/HIP the vendor `getrf`, both
  with partial (row) pivoting. `piv[i]` is the row interchanged with row `i` at
  step `i`, converted to 0-based indices; the unit diagonal of `L` is not
  stored.
- `piv` is a swap sequence, not the row permutation `p` of [`lu`]. Applying the
  swaps in reverse order gives that permutation.
- No equilibration, no complete pivoting, and no sign normalization are
  applied.
- A zero-size slice and an empty batch return empty results without a driver
  call.
- No finite check is performed.

# Notes of API accordance

- SciPy: `scipy.linalg.lu_factor(a, overwrite_a=False, check_finite=True)`
  ([`scipy.linalg.lu_factor`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu_factor.html))
- RSTSR: `rt::linalg::lu_factor(a)`

NumPy and the Array API have no packed LU factorization. Differences a caller
porting code should know:

- Singular matrices: SciPy issues a `LinAlgWarning` when a diagonal entry of
  `lu` is exactly zero (`scipy/linalg/_decomp_lu.py`, SciPy commit `dcd1437`).
  RSTSR is silent.
- Result kind: SciPy returns a `(lu, piv)` tuple, while RSTSR returns a
  [`LuFactorResult`] that converts to and from that tuple.
- In-place work: SciPy's `overwrite_a` is an opt-in hint, while RSTSR selects
  in-place factorization by the Rust ownership of the argument.
- RSTSR has no `check_finite` option, and accepts only `f32`, `f64` and their
  complex counterparts.
- Stacking: SciPy uses innermost matrix axes. In RSTSR the position of the
  matrix axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.lu_factor`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu_factor.html)

## Related functions in RSTSR

- [`lu_solve`]: solves a system from this factorization.
- [`lu`]: the same factorization with separate `L`, `U` and row permutation.
- [`LuFactorResult`], [`LuResult`].

## Variants of this function

- [`lu_factor_f`]: the fallible version.
- [`LuFactorAPI`]: the dispatch trait that selects the implementation.
