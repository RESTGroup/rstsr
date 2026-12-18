Computes the QR factorization of a matrix, or of every matrix of a stack.

`qr` factors each matrix slice as `A = Q R` with an orthogonal (or unitary) `Q`
and an upper-trapezoidal `R`. Rectangular matrices are accepted. The
factorization is the Householder QR without pivoting.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor), and both factors keep that
  placement.

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `qr(a)`: the reduced (thin) factorization.
- `qr((a, QrMode::Complete))`: the complete factorization, with a square `Q`.
- `qr((a, "complete"))`: the same, spelled with the mode string; `"reduced"`
  selects the default.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  Every stack element is factored independently; batch axes are not broadcast.
  - Read-only `a` (`&TensorAny` or a view): left untouched.
  - Owned `Tensor`: consumed and not modified, because it is factored from a
    read-only view.
  - A mutable view whose layout matches the device order, on CPU BLAS devices
    and CUDA/HIP: used as scratch. It is overwritten by the factorization and is
    not returned, so its content afterwards must not be read.
  - A mutable view whose layout does not match the device order: factored in a
    contiguous work buffer and left untouched.
  - `DeviceFaer` has no mutable form.
- `mode`: [`QrMode::Reduced`] (the default) or [`QrMode::Complete`], or the
  strings `"reduced"` and `"complete"`.

# Returns

[`QrResult`], whose `q` and `r` fields are always freshly allocated;
[`QrResult`] documents the shapes of both modes under both device orders and
the tuple conversion.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements every form for a read-only or an owned `a`; it has no
  mutable form.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement every form.
- `DeviceCpuSerial` implements none of them.

# Panics

- the input has fewer than two dimensions;
- the mode string is not `"reduced"` or `"complete"`: the call returns
  `InvalidValue`.

A rank-deficient matrix is not an error. On CPU BLAS devices, a failure inside
the LAPACK `GEQRF` or `ORGQR` routine is reported as `InvalidValue`. On CUDA/HIP,
such a failure instead NaN-fills the failed slice and records it in the stream
poison slot by default. With `linalg_check_info`, the call returns
`InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`qr_f`].

# Examples

`A = Q R`, with a `Q` whose columns are orthonormal:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &device));
let result = rt::linalg::qr(&a);
println!("{:?} {:?}", result.q.shape(), result.r.shape());
// [2, 2] [2, 2]
# assert_eq!(format!("{:?} {:?}", result.q.shape(), result.r.shape()), "[2, 2] [2, 2]");
# assert!(rt::allclose(&rt::matmul(result.q.view(), result.r.view()), &a, Some(1e-12)));
# let eye = rt::asarray((vec![1.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device));
# assert!(rt::allclose(&(&result.q.t() % &result.q), &eye, Some(1e-12)));
```

For a tall matrix the two modes differ in shape:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3, 2].c(), &device));
let reduced = rt::linalg::qr(&a);
let complete = rt::linalg::qr((&a, "complete"));
println!(
    "shapes: reduced {:?} {:?}, complete {:?} {:?}",
    reduced.q.shape(), reduced.r.shape(), complete.q.shape(), complete.r.shape()
);
// shapes: reduced [3, 2] [2, 2], complete [3, 3] [3, 2]
```

The shape `[2, 2, 3]` is two 2x3 matrices under
[`RowMajor`](rstsr_common::flags::RowMajor) and three 2x2 matrices under
[`ColMajor`](rstsr_common::flags::ColMajor), so the factor shapes follow the
device order:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
# let row_data = vec![2.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0];
# let col_data = vec![2.0_f64, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
let a_row = rt::asarray((row_data, [2, 2, 3].c(), &row_device));
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let q_row = rt::linalg::qr(&a_row);
let q_col = rt::linalg::qr(&a_col);
println!("{:?} {:?} {:?} {:?}", q_row.q.shape(), q_row.r.shape(), q_col.q.shape(), q_col.r.shape());
// [2, 2, 2] [2, 2, 3] [2, 2, 3] [2, 2, 3]
# assert_eq!(
#     format!("{:?} {:?} {:?} {:?}", q_row.q.shape(), q_row.r.shape(), q_col.q.shape(), q_col.r.shape()),
#     "[2, 2, 2] [2, 2, 3] [2, 2, 3] [2, 2, 3]"
# );
```

# Elaborated examples

## Sign-normalized factors

The factors are unique only up to the sign of each column of `Q`, so this
example flips the rows of `R` and the columns of `Q` to make the diagonal of `R`
positive:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![0.0_f64, 2.0, 1.0, 3.0], [2, 2].c(), &device));
let result = rt::linalg::qr(&a);
let (mut q, mut r) = (result.q, result.r);
// QR is unique only up to the sign of each column: make R's diagonal positive.
for i in 0..2 {
    if r[[i, i]] < 0.0 {
        for j in 0..2 {
            r[[i, j]] = -r[[i, j]] + 0.0;
        }
        for row in 0..2 {
            q[[row, i]] = -q[[row, i]] + 0.0;
        }
    }
}
println!("Q =\n{q}");
// Q =
// [[ 0 1]
//  [ 1 0]]
println!("R =\n{r}");
// R =
// [[ 1 3]
//  [ 0 2]]
# assert_eq!(format!("Q =\n{q}"), "Q =\n[[ 0 1]\n [ 1 0]]");
# assert_eq!(format!("R =\n{r}"), "R =\n[[ 1 3]\n [ 0 2]]");
# assert!(rt::allclose(&rt::matmul(q.view(), r.view()), &a, Some(1e-12)));
```

# Numerical notes

- CPU BLAS devices call LAPACK `?GEQRF` followed by `?ORGQR` (real) or `?UNGQR`
  (complex), CUDA/HIP the vendor equivalents, and Faer its own Householder QR.
- `Q` is not unique. The sign of a real column of `Q`, the phase of a complex
  one, and the extra columns that the complete mode adds to a tall matrix are
  backend choices, and the diagonal of `R` is not normalized. Compare
  `Q R` against `A`, check that `Qᵀ Q` is the identity, and canonicalize the
  diagonal of `R` before comparing factors across runs, devices or drivers.
- No pivoting is performed, so the factorization does not reveal the rank of a
  rank-deficient matrix; the diagonal of `R` then has a zero (or numerically
  zero) entry.
- A zero-size slice returns zero-filled factors without a driver call; the
  complete mode returns the identity for `Q` when the matrix has rows but no
  columns.
- No finite check is performed.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.qr(x, /, *, mode='reduced')`
  ([`array_api.linalg.qr`](https://data-apis.org/array-api/latest/API_specification/extensions/linear_algebra_functions.html))
- NumPy: `numpy.linalg.qr(a, mode='reduced')`
  ([`numpy.linalg.qr`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html))
- SciPy: `scipy.linalg.qr(a, overwrite_a=False, lwork=None, mode='full', pivoting=False, check_finite=True)`
  ([`scipy.linalg.qr`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.qr.html))
- RSTSR: `rt::linalg::qr(args)`

Differences a caller porting code should know:

- Mode names: NumPy and the Array API use `'reduced'` and `'complete'`, as
  RSTSR does. SciPy uses `'economic'` and `'full'`, and defaults to `'full'`,
  so SciPy's default is the complete form.
- Missing modes: NumPy and SciPy also offer an `R`-only and a raw mode, and
  SciPy offers column pivoting. RSTSR implements neither.
- Result kind: NumPy returns a named tuple, SciPy a plain tuple, and RSTSR a
  [`QrResult`] with the fields `q` and `r`.
- In-place work: SciPy's `overwrite_a` is an opt-in hint, while RSTSR selects
  scratch use by the Rust ownership of the argument.
- RSTSR has no `check_finite` option, and accepts only `f32`, `f64` and their
  complex counterparts.
- Stacking: NumPy and the Array API use innermost matrix axes. In RSTSR the
  position of the matrix axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.qr`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html)
- [`scipy.linalg.qr`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.qr.html)

## Related functions in RSTSR

- [`solve_general`]: solves a square system; `qr` is the route for a
  least-squares problem.
- [`lstsq`]: the least-squares solve.
- [`QrResult`], [`QrMode`].

## Variants of this function

- [`qr_f`]: the fallible version.
- [`QrAPI`]: the dispatch trait that selects the implementation.
