Computes the Cholesky factorization of a Hermitian (or real symmetric) positive-definite matrix in the packed form that [`cho_solve`] takes.

`cho_factor` performs the same factorization as [`cholesky`] and additionally
returns the triangle it used. Only the triangle of `a` named by `uplo` is read.
The factor sits in that triangle of `c`; the other triangle is zero for a
read-only input, and keeps the input's values when an owned or mutable input was
factored. [`cho_solve`] reads only the `uplo` triangle, so the content of the
other triangle never affects a later solve.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- an omitted `uplo` resolves to [`Lower`](rstsr_common::flags::Lower) under
  [`RowMajor`](rstsr_common::flags::RowMajor) and [`Upper`](rstsr_common::flags::Upper) under
  [`ColMajor`](rstsr_common::flags::ColMajor).

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `cho_factor(a)`: the triangle follows the device default order.
- `cho_factor((a, uplo))`: an explicit triangle. The second element may also be
  an `Option<FlagUpLo>`, where `None` selects the default.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes. Every stack element is factored independently; batch axes
  are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched. `c` is freshly
    allocated and its other triangle is zero.
  - Mutable view or owned `Tensor`: factored in place and returned as `c`; the
    other triangle keeps the input's values. On BLAS devices a matrix slice in
    `c_prefer` or `f_prefer` (`ld` gaps allowed) is factored in place even when
    its order differs from the device default; only a slice matching neither
    preference runs in a per-slice work buffer written back into the input. A
    zero-stride (broadcast) batch axis is rejected with `InvalidLayout`.
- `uplo`: [`Lower`](rstsr_common::flags::Lower) or [`Upper`](rstsr_common::flags::Upper), the triangle that is
  read. When omitted it follows the device default order, as stated in the
  notice above.

# Returns

[`ChoFactorResult`], whose `c` field holds the packed factor and whose `uplo`
field holds the resolved triangle; [`ChoFactorResult`] documents the fields and
the tuple conversion. `c` has the shape and dtype of `a`.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceFaer` and `DeviceCpuSerial` implement none of them; calling
  `cho_factor` on a Faer tensor is a compile-time error.

# Panics

- the input has fewer than two dimensions, or the matrix axes of `a` are not
  square;
- on CPU BLAS devices, `a` is not positive definite: the LAPACK `POTRF` routine
  reports the order of the leading minor that failed, and the call returns
  `InvalidValue`.

On CUDA/HIP, a matrix that is not positive definite instead NaN-fills the failed
slice and records it in the stream poison slot by default. With
`linalg_check_info`, the call returns `InvalidValue`, which this panic anchor
unwraps.

For a fallible version, use [`cho_factor_f`].

# Examples

This example uses `DeviceOpenBLAS` with the `rstsr` facade features `linalg`
and `openblas`. A read-only input leaves the other triangle zero:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
let factors = rt::linalg::cho_factor(&a);
println!("{:?}", factors.uplo);
// L
println!("{}", factors.c);
// [[ 2 0]
//  [ 1 2]]
# assert!(rt::allclose(&(&factors.c % &factors.c.t()), &a, Some(1e-12)));
```

An owned input is factored in place, so the other triangle keeps its input
values. The solve is unaffected, because [`cho_solve`] reads only the `uplo`
triangle:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![4.0_f64, 2.0, 2.0, 5.0], [2, 2].c(), &device));
let factors = rt::linalg::cho_factor(a.to_owned());
println!("{}", factors.c);
// [[ 2 2]
//  [ 1 2]]
# let b = rt::asarray((vec![8.0_f64, 12.0], [2].c(), &device));
# let x = rt::linalg::cho_solve((&factors, &b));
# assert_eq!(format!("{x}"), "[ 1 2]");
```

The shape `[3, 2, 2]` under [`RowMajor`](rstsr_common::flags::RowMajor) and
`[2, 2, 3]` under [`ColMajor`](rstsr_common::flags::ColMajor) hold the same
three 2x2 matrices, and the omitted triangle resolves to the opposite one:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
# let data = vec![4.0_f64, 2.0, 2.0, 5.0, 9.0, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0];
let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device));
let f_row = rt::linalg::cho_factor(&a_row);
let f_col = rt::linalg::cho_factor(&a_col);
println!("{:?} {:?}", f_row.uplo, f_row.c.shape());
// L [3, 2, 2]
println!("{:?} {:?}", f_col.uplo, f_col.c.shape());
// U [2, 2, 3]
# assert_eq!(format!("{:?} {:?}", f_row.uplo, f_row.c.shape()), "L [3, 2, 2]");
# assert_eq!(format!("{:?} {:?}", f_col.uplo, f_col.c.shape()), "U [2, 2, 3]");
# assert_eq!(format!("{}", f_row.c.i((0, .., ..))), "[[ 2 0]\n [ 1 2]]");
# assert_eq!(format!("{}", f_col.c.i((.., .., 0))), "[[ 2 1]\n [ 0 2]]");
```

# Numerical notes

- Only the `uplo` triangle of `a` is read, and no symmetry check is performed.
- CPU BLAS devices call LAPACK `?POTRF` and CUDA/HIP the vendor `potrf`; both
  detect a leading minor that is not positive definite without pivoting.
- For a complex input, the imaginary part of the diagonal is not validated;
  LAPACK uses the real part of the diagonal (Netlib LAPACK `cpotrf2.f`,
  commit `6ec7f2bc4`).
- An `N = 0` slice and an empty batch return empty results without a driver
  call, and the returned flag is still resolved.
- No finite check is performed.

# Notes of API accordance

- SciPy: `scipy.linalg.cho_factor(a, lower=False, overwrite_a=False, check_finite=True)`
  ([`scipy.linalg.cho_factor`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cho_factor.html))
- RSTSR: `rt::linalg::cho_factor(args)`

NumPy and the Array API have no packed-factor function. Differences a caller
porting code should know:

- Default triangle: SciPy defaults to the upper factor, while RSTSR derives it
  from the device default order.
- Cleaning: SciPy ≥ 1.18 zero-fills the other triangle when
  `overwrite_a=False` and documents unspecified data when `overwrite_a=True`
  (`scipy/linalg/_decomp_cholesky.py`, SciPy commit `dcd1437`). RSTSR instead
  decides by ownership: a read-only input gets a zero other triangle, and an
  owned or mutable input keeps its own values there.
- In-place work: SciPy's `overwrite_a` is an opt-in hint, while RSTSR selects
  mutation by the Rust ownership of the argument.
- RSTSR has no `check_finite` option, and returns a [`ChoFactorResult`] rather
  than a tuple; the tuple conversion is documented on that type.
- Stacking: SciPy uses innermost matrix axes with shape `(..., M, M)`. In RSTSR
  the position of the matrix axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.cho_factor`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cho_factor.html)

## Related functions in RSTSR

- [`cho_solve`]: solves `A x = b` from this packed factor.
- [`cholesky`]: the same factorization as a plain tensor.
- [`ChoFactorResult`].

## Variants of this function

- [`cho_factor_f`]: the fallible version.
- [`ChoFactorAPI`]: the dispatch trait that selects the implementation.
