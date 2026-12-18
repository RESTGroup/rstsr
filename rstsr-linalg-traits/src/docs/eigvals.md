Returns the eigenvalues of a general (non-Hermitian) square matrix, or a stack of such matrices.

`eigvals` is the eigenvalue-only companion of [`eig`]: it solves the same two
problems, the standard `A v = λ v` and the generalized `A v = λ B v`, and
returns the spectrum without computing any eigenvector block. On the CPU BLAS
devices and on CUDA/HIP it runs the same driver as [`eig`] with the eigenvector
flags off, so only the eigenvector back-substitution is skipped; on `DeviceFaer`
it uses Faer's eigenvalue-only entry point.

The spectrum is always complex, because a real matrix can have a complex
spectrum: the result has the complex counterpart of the input's real dtype
(`c32` for an `f32` input, `c64` for an `f64` input). The eigenvalues come in
the backend's order and are not sorted.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the eigenvalue axis of a stacked result follows the same placement, and so do
  the two axes of the [`Homogeneous`] `(alpha, beta)` pair;
- the batch shapes of `a` and `b` broadcast in device order, which aligns them
  from the right under [`RowMajor`](rstsr_common::flags::RowMajor) and from the
  left under [`ColMajor`](rstsr_common::flags::ColMajor).

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `eigvals(a)`: the standard problem.
- `eigvals((a, Homogeneous))`: the standard problem with the `(alpha, beta)`
  spectrum instead of the eigenvalues.
- `eigvals((a, b))`: the generalized problem.
- `eigvals((a, b, Homogeneous))`: the generalized problem with the
  `(alpha, beta)` spectrum.

There is no side slot and no builder form: every form runs with
[`EigSide::None`]. [`eig`] returns the same spectrum together with the
requested eigenvector blocks.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes.
  - Read-only `a` (`&TensorAny` or a view): copied into a work buffer in the
    device order, so the caller's tensor is left untouched.
  - Owned `Tensor`: consumed. The current implementation copies it like a
    read-only input, so its buffer is not overwritten, but it is dropped by the
    call and must not be used afterwards.
  - Mutable view: scratch. An in-order mutable view is handed to the driver
    directly, which overwrites it on the CPU BLAS devices and on CUDA when its
    batch needs no broadcast; hipSOLVER leaves it intact. An off-order mutable
    view is factored in a contiguous work buffer and is never written back. The
    result never aliases an input; still, treat every mutable input as destroyed.
  - On `DeviceFaer` the input is only read, through a zero-copy view, and there
    is no mutable form.
- `b`: the second matrix of the generalized problem. It must be square, have
  the dtype of `a`, live on the same device as `a`, and share the matrix shape
  of `a`; only the batch shapes of the two stacks may differ, and they broadcast
  in device order. `b` follows the same ownership rule as `a`. A generalized
  input whose batch must be broadcast is copied per slice, so even a mutable
  broadcast input keeps its values. In the static-rank overloads, which type the
  result by `a`, a `b` with more batch axes than `a` is refused; use
  dynamic-rank tensors for that broadcast.
- `Homogeneous`: the marker of the `(alpha, beta)` spectrum; [`Homogeneous`]
  documents the shape of the pair.

# Returns

A freshly allocated tensor that never aliases an input. For a standard input it
has shape `[..., N]` under [`RowMajor`](rstsr_common::flags::RowMajor) and
`[N, ...]` under [`ColMajor`](rstsr_common::flags::ColMajor), with `N` the
matrix size; a generalized result uses the broadcast batch shape of `a` and
`b`. With the [`Homogeneous`] marker the result keeps the rank of the input and
carries the `(2, N)` pair axes in the matrix-axis position.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements `eigvals(a)` only: the standard problem, for a
  read-only or an owned `a`. It has no generalized form, no [`Homogeneous`]
  form and no mutable form, so the other spellings are compile-time errors.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement the standard problem, with or without
  the [`Homogeneous`] marker. A generalized form is refused at run time with
  `UnImplemented`, before any conversion and also for an empty input. The route
  needs the generic `Xgeev` solver: CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer,
  and a hipSOLVER build with generic `Xgeev` support.
- `DeviceCpuSerial` implements none of them.

# Panics

- the matrix axes of `a` are not square, or the input has fewer than two
  dimensions;
- in the generalized form, `a` and `b` live on different devices, do not share
  the matrix shape, have batch shapes that do not broadcast in device order, or
  `b` has more batch axes than a static-rank `a`;
- on the CPU BLAS devices the driver reports an illegal argument, fails to
  converge or runs out of workspace memory, and on `DeviceFaer` the eigenvalue
  computation fails;
- on CUDA/HIP a generalized form is used, or the generic `Xgeev` route is
  unavailable.

On CUDA/HIP a slice whose `GEEV` call fails is NaN-filled and recorded in the
stream poison slot by default. With `linalg_check_info`, the call returns
`InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`eigvals_f`].

# Examples

The spectrum of an upper-triangular matrix on a row-major Faer device, and the
complex spectrum of a real rotation:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let w = rt::linalg::eigvals(&a);
println!("eigenvalues:\n{w}");
// eigenvalues:
// [ 2+0i 3+0i]
println!("eigenvalues shape: {:?}", w.shape());
// eigenvalues shape: [2]
let rot = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
let wr = rt::linalg::eigvals(&rot);
println!("real rotation eigenvalues:\n{wr}");
// real rotation eigenvalues:
// [ 0+1i 0-1i]
# assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");
# assert_eq!(format!("{:?}", w.shape()), "[2]");
# assert_eq!(format!("{wr}"), "[ 0+1i 0-1i]");
```

A stack holds one matrix per batch element. The matrix axes are the last two
under [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
[`ColMajor`](rstsr_common::flags::ColMajor), and the eigenvalue axis of the
result follows the same placement:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let row_data = vec![2.0_f64, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0];
let col_data = vec![2.0_f64, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0, 4.0, 5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0];
let a_row = rt::asarray((row_data, [2, 3, 3].c(), &row_device));
let w_row = rt::linalg::eigvals(&a_row);
println!("row-major eigenvalues:\n{w_row}");
// row-major eigenvalues:
// [[ 2+0i 3+0i 4+0i]
//  [ 5+0i 6+0i 7+0i]]
println!("row-major eigenvalues shape: {:?}", w_row.shape());
// row-major eigenvalues shape: [2, 3]
let a_col = rt::asarray((col_data, [3, 3, 2].f(), &col_device));
let w_col = rt::linalg::eigvals(&a_col);
println!("column-major eigenvalues:\n{w_col}");
// column-major eigenvalues:
// [[ 2+0i 5+0i]
//  [ 3+0i 6+0i]
//  [ 4+0i 7+0i]]
println!("column-major eigenvalues shape: {:?}", w_col.shape());
// column-major eigenvalues shape: [3, 2]
# assert_eq!(format!("{w_row}"), "[[ 2+0i 3+0i 4+0i]\n [ 5+0i 6+0i 7+0i]]");
# assert_eq!(format!("{w_col}"), "[[ 2+0i 5+0i]\n [ 3+0i 6+0i]\n [ 4+0i 7+0i]]");
```

# Elaborated examples

## Generalized and homogeneous spectra

A second matrix `b` turns the problem into `A v = λ B v`, and the
[`Homogeneous`] marker returns the `(alpha, beta)` pair instead of the
quotient:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::Homogeneous;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let b = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
let w = rt::linalg::eigvals((&a, &b));
println!("generalized eigenvalues:\n{w}");
// generalized eigenvalues:
// [ 2+0i 1.5+0i]
let wh = rt::linalg::eigvals((&a, Homogeneous));
println!("homogeneous eigenvalues:\n{wh}");
// homogeneous eigenvalues:
// [[ 2+0i 3+0i]
//  [ 1+0i 1+0i]]
println!("homogeneous eigenvalues shape: {:?}", wh.shape());
// homogeneous eigenvalues shape: [2, 2]
# assert_eq!(format!("{w}"), "[ 2+0i 1.5+0i]");
# assert_eq!(format!("{wh}"), "[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
# assert_eq!(format!("{:?}", wh.shape()), "[2, 2]");
```

# Numerical notes

- The spectrum is complex for every input dtype and is not sorted. The CPU BLAS
  devices return the order of LAPACK `?GEEV` and `?GGEV`, which is the order of
  the Schur form and of the generalized Schur form; for a real input, LAPACK
  returns a complex-conjugate pair consecutively with the positive imaginary
  part first. `DeviceFaer` returns its own Schur order, and CUDA/HIP return the
  order of the vendor `Xgeev` solver. Sort the spectrum yourself when a
  comparison across devices matters.
- With the [`Homogeneous`] marker the spectrum is the raw `(alpha, beta)` pair
  and is never divided out. For the standard problem `beta` is exactly `1`.
  Without the marker, the generalized eigenvalues are `alpha / beta`, and the
  quotient is taken in an overflow- and underflow-safe form. A vanishing `beta`
  is then reported as `inf` when `alpha` is nonzero, and as `NaN` when `alpha`
  and `beta` both vanish; the `NaN` is `nan + 0j` when every `alpha` of that
  matrix slice is real and `nan + nan j` otherwise. The decision is per matrix
  slice, while SciPy takes it over the whole stack.
- No finite check is performed on the CPU BLAS devices or on CUDA/HIP: a
  non-finite input reaches the driver, and the outcome depends on the backend.
  `DeviceFaer` rejects a non-finite input in its eigen-decomposition.
- A zero-size matrix axis or an empty batch returns a zero-filled spectrum
  without calling a driver.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.eigvals(x, /)`
  ([`array_api.linalg.eigvals`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.eigvals.html))
- NumPy: `numpy.linalg.eigvals(a)`
  ([`numpy.linalg.eigvals`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvals.html))
- SciPy: `scipy.linalg.eigvals(a, b=None, overwrite_a=False, overwrite_b=False, check_finite=True, homogeneous_eigvals=False)`
  ([`scipy.linalg.eigvals`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigvals.html))
- RSTSR: `rt::linalg::eigvals(args)`

Differences a caller porting code should know:

- Returned dtype: NumPy, the Array API and SciPy also return a complex spectrum
  for a real input, so RSTSR matches them. The precision differs for a
  single-precision input: NumPy computes it in double precision and casts the
  result back, while RSTSR runs the native `f32`/`c32` solver.
- Returned container: like NumPy and SciPy, `eigvals` returns the spectrum
  alone, as a bare tensor rather than an [`EigResult`].
- Generalized problem: NumPy and the Array API have no `b`; SciPy takes `b` for
  `A v = λ B v`, which RSTSR follows. LAPACK `?GGEV` defines the
  `(alpha, beta)` representation that the [`Homogeneous`] marker exposes, as
  SciPy's `homogeneous_eigvals=True` does.
- Finite checks: NumPy and SciPy reject a non-finite input by default, while
  RSTSR has no equivalent of SciPy's `check_finite`.
- Ordering: neither NumPy nor RSTSR sorts the spectrum, and the Array API leaves
  the order implementation-dependent.
- Stacking: NumPy and the Array API use innermost matrix axes with shape
  `(..., M, M)`, and SciPy is batch capable since 1.16.0. In RSTSR the position
  of the matrix axes follows the device default order.
- Ownership: SciPy's `overwrite_a` and `overwrite_b` are opt-in hints that may
  copy silently. RSTSR has no such flag: the Rust ownership of the argument
  decides, a mutable input is scratch, and nothing is written back.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.eigvals`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvals.html)
- [`scipy.linalg.eigvals`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigvals.html)

## Related functions in RSTSR

- [`eig`]: the same spectrum together with the requested eigenvector blocks.
- [`eigvalsh`]: the eigenvalues of a symmetric or Hermitian matrix, which are
  real and sorted.
- [`Homogeneous`].

## Variants of this function

- [`eigvals_f`]: the fallible version.
- [`EigvalsAPI`]: the dispatch trait that selects the implementation.
