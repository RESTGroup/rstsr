Computes the LDL factorization of a symmetric or Hermitian matrix, or a stack of such matrices.

`ldl` factors `a` as `A = lu d luᴴ` (or `A = lu d luᵀ` for a complex symmetric
input with `hermitian = false`), where `d` is block diagonal with 1x1 and 2x2
blocks and `lu[perm, :]` is unit triangular. Only the triangle of `a` named by
`uplo` is read.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor), and the permutation axis of
  `perm` follows the same placement;
- the default triangle does not depend on the order: an omitted `uplo` is
  [`Lower`](rstsr_common::flags::Lower) under both orders.

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `ldl(a)`: Hermitian completion, lower triangle.
- `ldl((a, uplo))`: an explicit triangle.
- `ldl((a, hermitian))`: selects the structure for a complex input.
- `ldl((a, hermitian, uplo))`: both options; `uplo` may also be an
  `Option<FlagUpLo>` here.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes. Every stack element is factored independently; batch axes
  are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched, and copied first.
  - Owned `Tensor` or a mutable view whose layout matches the device order:
    used as scratch. Its values are overwritten by the factorization and must
    not be read afterwards.
  - A mutable view whose layout does not match the device order: factored in a
    contiguous work buffer, and left untouched.
- `hermitian` (default `true`): `true` completes the named triangle of a complex
  input as Hermitian; `false` completes it as complex symmetric. It has no
  effect on a real input.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) (the default under both device orders) or
  [`Upper`](rstsr_common::flags::Upper), the triangle that is read.

# Returns

[`LdlResult`], whose `lu`, `d` and `perm` fields are always freshly allocated;
[`LdlResult`] documents the field shapes, dtypes and the tuple conversion.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` implements every form; the complex Hermitian form needs
  `cusolverDnXhetrf` (CUDA 13.4 or newer) and is refused with `UnImplemented` on
  an older toolkit.
- `DeviceHip` implements the real and the complex symmetric forms; the complex
  Hermitian form is refused with `UnImplemented`. HIP also refuses any `a` that
  contains a `NaN` or an infinite value, including in the triangle that is not
  read.
- `DeviceFaer` and `DeviceCpuSerial` implement none of them; calling `ldl` on a
  Faer tensor is a compile-time error.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square;
- a backend refuses the request, as `# Device support` states.

A singular matrix is not an error: the factorization completes and `d` carries
an exactly zero pivot.

For a fallible version, use [`ldl_f`].

# Examples

This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
and `openblas`:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0], [3, 3].c(), &device));
let result = rt::linalg::ldl(&a);
println!("{}", result.lu);
// [[ 1 0 0]
//  [ 0.5 1 0]
//  [ 0 0.5 1]]
println!("{}", result.d);
// [[ 4 0 0]
//  [ 0 4 0]
//  [ 0 0 4]]
println!("{}", result.perm);
// [ 0 1 2]
```

When the factorization pivots, `lu` is not triangular as stored; `lu[perm, :]`
is the unit triangular outer factor:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![0.0_f64, 1.0, 1.0, 1.0], [2, 2].c(), &device));
let result = rt::linalg::ldl(&a);
println!("{}", result.lu);
// [[ 1 1]
//  [ 1 0]]
println!("{}", result.d);
// [[ 1 0]
//  [ 0 -1]]
println!("{}", result.perm);
// [ 1 0]
```

The permutation axis follows the device order: under
[`RowMajor`](rstsr_common::flags::RowMajor) it trails the matrix axes, and
under [`ColMajor`](rstsr_common::flags::ColMajor) it leads them, while the
default triangle stays lower.

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
# let data = vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 2.0, 0.0, 2.0, 5.0, 9.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0];
let a_row = rt::asarray((data.clone(), [2, 3, 3].c(), &row_device));
let a_col = rt::asarray((data, [3, 3, 2].f(), &col_device));
let r_row = rt::linalg::ldl(&a_row);
let r_col = rt::linalg::ldl(&a_col);
println!("{:?} {:?}", r_row.lu.shape(), r_row.perm.shape());
// [2, 3, 3] [2, 3]
println!("{:?} {:?}", r_col.lu.shape(), r_col.perm.shape());
// [3, 3, 2] [3, 2]
# assert_eq!(format!("{:?} {:?}", r_row.lu.shape(), r_row.perm.shape()), "[2, 3, 3] [2, 3]");
# assert_eq!(format!("{:?} {:?}", r_col.lu.shape(), r_col.perm.shape()), "[3, 3, 2] [3, 2]");
# assert_eq!(format!("{}", r_col.lu.i((.., .., 0))), "[[ 1 0 0]\n [ 0.5 1 0]\n [ 0 0.5 1]]");
```

# Numerical notes

- CPU BLAS devices call LAPACK `?SYTRF` (real and complex symmetric) or
  `?HETRF` (complex Hermitian), and CUDA/HIP the vendor equivalents. The
  factorization is the Bunch-Kaufman one, so `d` is block diagonal with 1x1 and
  2x2 blocks rather than diagonal.
- The two triangles are not transposes of each other: LAPACK processes the
  upper triangle from the bottom up, so `ldl((a, Upper))` generally gives
  different `lu`, `d` and `perm` than `ldl((a, Lower))` for the same symmetric
  matrix. Both reconstruct `a`.
- For a complex Hermitian input the imaginary part of the diagonal is ignored
  and `d` has a real diagonal; for a complex symmetric input `d` is complex
  symmetric and nothing is conjugated.
- Singularity: LAPACK reports `info > 0` when a pivot of `d` is exactly zero.
  RSTSR ignores that report, so the factorization is complete and valid. A
  matrix that is singular without an exactly zero pivot can factor with a tiny
  pivot instead.
- An `N = 0` slice and an empty batch return empty results without a driver
  call.
- No finite check is performed on CPU BLAS devices and CUDA.

# Notes of API accordance

- SciPy: `scipy.linalg.ldl(A, lower=True, hermitian=True, overwrite_a=False, check_finite=True)`
  ([`scipy.linalg.ldl`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.ldl.html))
- RSTSR: `rt::linalg::ldl(args)`

NumPy and the Array API have no LDL factorization. Differences a caller porting
code should know:

- Default triangle: SciPy defaults to `lower=True` and RSTSR to
  [`Lower`](rstsr_common::flags::Lower), independently of the device order.
- Complex diagonal: SciPy warns when a Hermitian input has a nonzero imaginary
  part on the diagonal (`scipy/linalg/_decomp_ldl.py`, SciPy commit `dcd1437`),
  while RSTSR ignores it silently.
- `perm` dtype: SciPy returns an integer tensor of indices, and RSTSR returns
  `usize` indices with the same meaning.
- In-place work: SciPy's `overwrite_a` is an opt-in hint, while RSTSR selects
  scratch use by the Rust ownership of the argument.
- RSTSR has no `check_finite` option on CPU BLAS devices and CUDA; HIP refuses
  non-finite input instead.
- Stacking: SciPy uses innermost matrix axes. In RSTSR the position of the
  matrix axes follows the device default order, and `perm` has one axis fewer
  than `a`.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.ldl`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.ldl.html)

## Related functions in RSTSR

- [`solve_symmetric`]: solves a symmetric or Hermitian system with the same
  Bunch-Kaufman factorization, without exposing the factors.
- [`cholesky`]: the positive-definite factorization.
- [`LdlResult`].

## Variants of this function

- [`ldl_f`]: the fallible version.
- [`LdlAPI`]: the dispatch trait that selects the implementation.
