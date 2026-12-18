Returns the eigenvalues and the requested eigenvectors of a general (non-Hermitian) square matrix, or a stack of such matrices.

`eig` solves the eigenproblem of every square matrix slice of `a`. Two problems
are supported:

- the standard problem `A v = λ v`;
- the generalized problem `A v = λ B v`, which additionally takes a second
  square matrix `b` of the same matrix shape and dtype.

The spectrum is always complex, and so are the eigenvector blocks: a real
matrix can have a complex spectrum, so every field of the result has the complex
counterpart of the input's real dtype (`c32` for an `f32` input, `c64` for an
`f64` input). The eigenvalues come in the backend's order and are not sorted.

The `side` argument selects which eigenvector blocks are computed. For a single
matrix, `right[[i, j]]` is component `i` of the eigenvector belonging to
`eigenvalues[[j]]`, and a present `left` block is indexed the same way.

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

A stack of `N`-by-`N` matrices therefore has shape `[..., N, N]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[N, N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor). See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `eig(a)`: the standard problem with the right eigenvectors.
- `eig((a, side))`: the standard problem with the requested sides, where `side`
  is an [`EigSide`] value, one of the strings `"none"`, `"left"`, `"right"` and
  `"both"`, or [`FlagSide::L`](rstsr_common::flags::FlagSide) /
  [`FlagSide::R`](rstsr_common::flags::FlagSide).
- `eig((a, Homogeneous))` and `eig((a, side, Homogeneous))`: the same problems
  with the `(alpha, beta)` spectrum instead of the eigenvalues.
- `eig((a, b))`, `eig((a, b, side))`, `eig((a, b, Homogeneous))` and
  `eig((a, b, side, Homogeneous))`: the generalized problem, with the side and
  the marker in the same slots as above. `eig((a, b))` requests the right
  eigenvectors.

There is no builder form. Every form returns an [`EigResult`], which documents
the fields and the tuple conversions; [`eigvals`] is the eigenvalue-only
companion and has no side slot.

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
- `side`: which eigenvector blocks are computed; [`EigSide`] documents the
  values, the string and flag spellings, and the per-device availability.
- `Homogeneous`: the marker of the `(alpha, beta)` spectrum; [`Homogeneous`]
  documents the shape of the pair.

# Returns

[`EigResult`], whose `eigenvalues` field holds the complex spectrum and whose
`left` and `right` fields hold the requested eigenvector blocks, `None` for a
side that was not requested. All three fields are freshly allocated and never
alias an input; [`EigResult`] documents the field shapes, dtypes and the tuple
conversions.

Two distinctions belong here: a generalized result uses the broadcast batch
shape of `a` and `b`, and with the [`Homogeneous`] marker the spectrum keeps the
rank of the input, because the `(2, N)` pair axes take the place of the
eigenvalue axis.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements `eig(a)` only: the standard problem with the right
  eigenvectors, for a read-only or an owned `a`. It has no side slot, no
  generalized form, no [`Homogeneous`] form and no mutable form, so the other
  spellings are compile-time errors rather than run-time refusals.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form.
- `DeviceCuda` and `DeviceHip` implement the standard problem with
  [`EigSide::Right`] or [`EigSide::None`], with or without the
  [`Homogeneous`] marker. A generalized form and a left or both-sided request
  are refused at run time with `UnImplemented`, before any conversion and also
  for an empty input. The route needs the generic `Xgeev` solver: CUDA 12.6
  Update 2 (cuSOLVER 11.7) or newer, and a hipSOLVER build with generic `Xgeev`
  support; a build without it refuses the call.
- `DeviceCpuSerial` implements none of them.

# Panics

- the matrix axes of `a` are not square, or the input has fewer than two
  dimensions;
- in the generalized form, `a` and `b` live on different devices, do not share
  the matrix shape, have batch shapes that do not broadcast in device order, or
  `b` has more batch axes than a static-rank `a`;
- the side string is not one of `"none"`, `"left"`, `"right"` and `"both"`;
- on the CPU BLAS devices the driver reports an illegal argument, fails to
  converge or runs out of workspace memory, and on `DeviceFaer` the
  eigen-decomposition fails;
- on CUDA/HIP a generalized form or a left or both-sided request is used, or
  the generic `Xgeev` route is unavailable.

On CUDA/HIP a slice whose `GEEV` call fails is NaN-filled and recorded in the
stream poison slot by default. With `linalg_check_info`, the call returns
`InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`eig_f`].

# Examples

A diagonal matrix on a row-major Faer device has the canonical right
eigenvectors, and the default form converts to the pair `(w, v)`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let d = rt::asarray((vec![2.0_f64, 0.0, 0.0, 5.0], [2, 2].c(), &device));
let (w, v): (_, _) = rt::linalg::eig(&d).into();
println!("{w}\n{v}");
// [ 2+0i 5+0i]
// [[ 1+0i 0+0i]
//  [ 0+0i 1+0i]]
# assert_eq!(format!("{w}\n{v}"), "[ 2+0i 5+0i]\n[[ 1+0i 0+0i]\n [ 0+0i 1+0i]]");
```

The side slot selects which blocks are computed. This example uses
`DeviceOpenBLAS`, which implements every side:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::EigSide;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let result = rt::linalg::eig((&a, EigSide::Both));
println!("{}", result.eigenvalues);
// [ 2+0i 3+0i]
println!("{:?} {:?} {:?}", result.eigenvalues.shape(), result.left.as_ref().unwrap().shape(), result.right.as_ref().unwrap().shape());
// [2] [2, 2] [2, 2]
# assert!(result.left.is_some() && result.right.is_some());
# let bare = rt::linalg::eig(&a);
# assert!(bare.left.is_none() && bare.right.is_some());
# let none = rt::linalg::eig((&a, "none"));
# assert!(none.left.is_none() && none.right.is_none());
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
let row = rt::linalg::eig(&a_row);
println!("row-major eigenvalues:\n{}", row.eigenvalues);
// row-major eigenvalues:
// [[ 2+0i 3+0i 4+0i]
//  [ 5+0i 6+0i 7+0i]]
println!("row-major eigenvalues shape: {:?}, eigenvectors shape: {:?}", row.eigenvalues.shape(), row.right.as_ref().unwrap().shape());
// row-major eigenvalues shape: [2, 3], eigenvectors shape: [2, 3, 3]
let a_col = rt::asarray((col_data, [3, 3, 2].f(), &col_device));
let col = rt::linalg::eig(&a_col);
println!("column-major eigenvalues:\n{}", col.eigenvalues);
// column-major eigenvalues:
// [[ 2+0i 5+0i]
//  [ 3+0i 6+0i]
//  [ 4+0i 7+0i]]
println!("column-major eigenvalues shape: {:?}, eigenvectors shape: {:?}", col.eigenvalues.shape(), col.right.as_ref().unwrap().shape());
// column-major eigenvalues shape: [3, 2], eigenvectors shape: [3, 3, 2]
# assert_eq!(format!("{}", row.eigenvalues), "[[ 2+0i 3+0i 4+0i]\n [ 5+0i 6+0i 7+0i]]");
# assert_eq!(format!("{}", col.eigenvalues), "[[ 2+0i 5+0i]\n [ 3+0i 6+0i]\n [ 4+0i 7+0i]]");
```

# Elaborated examples

## Homogeneous spectrum

The [`Homogeneous`] marker returns the `(alpha, beta)` pair instead of the
quotient. For the standard problem `beta` is exactly `1`:

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::Homogeneous;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let result = rt::linalg::eig((&a, Homogeneous));
println!("{}", result.eigenvalues);
// [[ 2+0i 3+0i]
//  [ 1+0i 1+0i]]
let alpha = result.eigenvalues.i((0, ..)).to_owned();
let beta = result.eigenvalues.i((1, ..)).to_owned();
println!("{}", &alpha / &beta);
// [ 2+0i 3+0i]
# assert_eq!(format!("{}", result.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
# assert_eq!(format!("{}", &alpha / &beta), "[ 2+0i 3+0i]");
```

## Generalized problem

A second matrix `b` turns the problem into `A v = λ B v`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let b = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
let (w, v): (_, _) = rt::linalg::eig((&a, &b)).into();
println!("{w}");
// [ 2+0i 1.5+0i]
println!("{:?}", v.shape());
// [2, 2]
# assert_eq!(format!("{w}"), "[ 2+0i 1.5+0i]");
# assert_eq!(format!("{:?}", v.shape()), "[2, 2]");
```

# Numerical notes

- The spectrum is complex for every input dtype and is not sorted. The CPU BLAS
  devices return the order of LAPACK `?GEEV` and `?GGEV`, which is the order of
  the Schur form and of the generalized Schur form; for a real input, LAPACK
  returns a complex-conjugate pair consecutively with the positive imaginary
  part first. `DeviceFaer` returns its own Schur order, and CUDA/HIP return the
  order of the vendor `Xgeev` solver. Sort the spectrum yourself when a
  comparison across devices matters.
- Normalization is device-specific:
  - on the CPU BLAS devices the standard eigenvectors are the ones `?GEEV`
    returns, with unit Euclidean norm and the largest component real;
  - on the CPU BLAS devices the generalized eigenvectors are the ones `?GGEV`
    returns, rescaled by RSTSR to unit Euclidean norm on both sides, which is
    the SciPy convention, while LAPACK itself scales the largest component to
    `|re| + |im| = 1`;
  - on `DeviceFaer` RSTSR rescales every column to unit Euclidean norm, because
    Faer does not normalize its eigenvectors; no phase is canonicalized;
  - on CUDA/HIP the columns are the vendor `Xgeev` output, with no RSTSR
    normalization and no documented phase convention.
- Eigenvectors are not unique. The phase of a complex eigenvector, the sign of a
  real one, and the basis chosen inside the eigenspace of a repeated eigenvalue
  are backend choices, so eigenvector blocks must not be compared elementwise
  across runs, devices or drivers. Compare the spectrum, the residual
  `A v - v diag(w)` of the standard problem, the corresponding generalized
  residual, and the column norms instead. The eigenvectors of a general matrix
  are not orthogonal, and RSTSR makes no such claim.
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
- A zero-size matrix axis or an empty batch returns zero-filled outputs without
  calling a driver.
- [`eigvals`] runs the same driver with the eigenvector flags off on the CPU
  BLAS devices and on CUDA/HIP, and Faer's eigenvalue-only entry point on
  `DeviceFaer`. Only the eigenvector back-substitution is skipped, so the two
  agree on the spectrum up to rounding, not bitwise.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.eig(x, /)`
  ([`array_api.linalg.eig`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.eig.html))
- NumPy: `numpy.linalg.eig(a)`
  ([`numpy.linalg.eig`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html))
- SciPy: `scipy.linalg.eig(a, b=None, left=False, right=True, overwrite_a=False, overwrite_b=False, check_finite=True, homogeneous_eigvals=False)`
  ([`scipy.linalg.eig`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eig.html))
- RSTSR: `rt::linalg::eig(args)`

Differences a caller porting code should know:

- Returned dtype: NumPy, the Array API and SciPy also return a complex spectrum
  for a real input (SciPy always did; since 2.0.0 its eigenvectors are complex
  as well), so RSTSR matches them. The precision differs for a single-precision
  input: NumPy computes it in double precision and casts the result back, while
  RSTSR runs the native `f32`/`c32` solver.
- Result container: NumPy returns a named tuple of `eigenvalues` and
  `eigenvectors`, SciPy returns a tuple whose length depends on `left` and
  `right`, and RSTSR always returns [`EigResult`] with the optional `left` and
  `right` fields.
- Sides: NumPy returns the right eigenvectors only. SciPy takes the two flags
  `left` and `right`, which RSTSR replaces by a single side value
  ([`EigSide`]); the default is the same right-only form, and
  [`EigSide::None`] is SciPy's `left=False, right=False`.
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

- [`numpy.linalg.eig`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html)
- [`scipy.linalg.eig`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eig.html)

## Related functions in RSTSR

- [`eigvals`]: the eigenvalues alone, with the same problems and shape rules.
- [`eigh`], [`eigvalsh`]: the symmetric or Hermitian eigenproblem, whose
  spectrum is real and sorted.
- [`schur`]: the Schur form that carries the eigenvalues of a general matrix.
- [`EigResult`], [`EigSide`], [`Homogeneous`].

## Variants of this function

- [`eig_f`]: the fallible version.
- [`EigAPI`]: the dispatch trait that selects the implementation.
