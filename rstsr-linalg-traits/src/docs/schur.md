Computes the Schur decomposition of a square matrix, or of every matrix of a stack.

`schur` factors each square matrix slice of `a` as `A = Z T Zᴴ`, with `T` the
Schur form and `Z` the Schur vectors. For a real input the form is the real
Schur form, `A = Z T Zᵀ` with an orthogonal `Z` and an upper quasi-triangular
`T` whose 2x2 blocks carry the complex-conjugate eigenvalue pairs; for a complex
input it is the complex Schur form, with a unitary `Z` and an upper triangular
`T`. The eigenvalues are not returned separately: a 1x1 block of `T` holds a
real eigenvalue on the diagonal, and a 2x2 block of a real form holds a
complex-conjugate pair whose values are not on the diagonal of that block.

`schur(a)` is the only call form: the real or complex form follows the dtype of
`a`, no form sorts the eigenvalues, and there is no builder.

This family is implemented by the CPU BLAS devices only, so every example below
uses `DeviceOpenBLAS` and needs the facade features `linalg` and `openblas`.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor), and `t` and `z` keep that
  placement.

A stack of `N`-by-`N` matrices therefore has shape `[..., N, N]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[N, N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor). See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions and
  square matrix axes.
  - Read-only `a` (`&TensorAny` or a view): copied into a work buffer in the
    device order, so the caller's tensor is left untouched.
  - Owned `Tensor` or an in-order mutable view: scratch. `?GEES` overwrites it
    with the Schur form, so its content after the call must not be read; the
    returned `t` and `z` are still fresh buffers.
  - An off-order mutable view is factored in a contiguous work buffer and is
    left untouched.
  - Every stack element is factored independently, so there is no batch
    broadcasting.

# Returns

[`SchurResult`], whose `t` and `z` fields are freshly allocated, keep the shape
and dtype of the input, and never alias it, and whose `sdim` field is `None`
because no form sorts. [`SchurResult`] documents the fields and the tuple
conversions.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement `schur`.
- `DeviceFaer` has no `schur`: the call is a compile-time error, not a run-time
  refusal.
- `DeviceCuda` and `DeviceHip` do not translate this family, so the call is a
  compile-time error there as well.
- `DeviceCpuSerial` implements none of it.

# Panics

- the matrix axes of `a` are not square, or the input has fewer than two
  dimensions;
- the driver reports an illegal argument, fails to converge or runs out of
  workspace memory.

For a fallible version, use [`schur_f`].

# Examples

A real rotation has the eigenvalues `±i`, so its real Schur form is one
standardized 2x2 block and `z` is the identity:

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
let result = rt::linalg::schur(&a);
println!("t:\n{}", result.t);
// t:
// [[ 0 -1]
//  [ 1 0]]
println!("z:\n{}", result.z);
// z:
// [[ 1 0]
//  [ 0 1]]
println!("sdim: {:?}", result.sdim);
// sdim: None
# let recon = &result.z % &result.t % result.z.t();
# assert!(rt::allclose(&recon, &a, Some(1e-12)));
```

A complex input gives the complex Schur form, which is upper triangular:

```rust
# use rstsr::prelude::*;
# use num::Complex;
# let device = DeviceOpenBLAS::default();
let ci = Complex::<f64>::new;
let a = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
let result = rt::linalg::schur(&a);
println!("t:\n{}", result.t);
// t:
// [[ 1+1i 2+0i]
//  [ 0+0i 3-1i]]
println!("z:\n{}", result.z);
// z:
// [[ 1+0i 0+0i]
//  [ 0+0i 1+0i]]
# assert!(rt::allclose(&(&result.z % &result.t % rt::conj(result.z.t())), &a, Some(1e-12)));
```

A stack holds one matrix per batch element, and the matrix axes move with the
device default order:

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let row_data = vec![0.0_f64, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0];
let col_data = vec![0.0_f64, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0];
let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let row = rt::linalg::schur(&a_row);
let col = rt::linalg::schur(&a_col);
println!("row-major t shape: {:?}", row.t.shape());
// row-major t shape: [3, 2, 2]
println!("column-major t shape: {:?}", col.t.shape());
// column-major t shape: [2, 2, 3]
println!("row-major z shape: {:?}", row.z.shape());
// row-major z shape: [3, 2, 2]
println!("column-major z shape: {:?}", col.z.shape());
// column-major z shape: [2, 2, 3]
# for k in 0..3 {
#     let zr = row.z.i((k, .., ..)).to_owned();
#     let tr = row.t.i((k, .., ..)).to_owned();
#     assert!(rt::allclose(&(&zr % &tr % zr.t()), &a_row.i((k, .., ..)), Some(1e-12)));
#     let zc = col.z.i((.., .., k)).to_owned();
#     let tc = col.t.i((.., .., k)).to_owned();
#     assert!(rt::allclose(&(&zc % &tc % zc.t()), &a_col.i((.., .., k)), Some(1e-12)));
# }
```

# Numerical notes

- The form is unsorted: the order of the eigenvalues along the diagonal of `t`
  is the order `?GEES` produces, and no form reorders it or counts a selected
  part of the spectrum, so `sdim` is always `None`.
- The Schur form is not unique. The order of the diagonal blocks is a backend
  choice, each column of `z` may be scaled by a sign or a phase with the
  matching change in `t`, and a repeated eigenvalue allows a unitary rotation
  inside its invariant subspace. Compare the reconstruction
  `A = Z T Zᴴ`, the orthogonality of `Z` and the quasi-triangular shape of `T`
  instead of the pasted entries; the examples above print exact values only
  because their inputs are already in Schur form.
- A zero-size matrix axis or an empty batch returns the matching empty `t` and
  `z` without calling a driver.
- No finite check is performed: a non-finite input reaches the driver and the
  outcome depends on the backend.

# Notes of API accordance

- SciPy: `scipy.linalg.schur(a, output='real', lwork=_NoValue, overwrite_a=False, sort=None, check_finite=True)`
  ([`scipy.linalg.schur`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.schur.html)).
  `lwork` is deprecated since SciPy 2.0.0 and no longer used; SciPy 1.18.1 still
  spells that default `lwork=None`.
- LAPACK: [`?GEES`](https://netlib.org/lapack/explore-html/) with `SORT = 'N'`
- RSTSR: `rt::linalg::schur(a)`

NumPy and the Array API have no `schur`, so SciPy is the only counterpart.

Differences a caller porting code should know:

- Output form: SciPy takes `output='real'` or `'complex'`, while RSTSR derives
  the form from the dtype of the input.
- Sorting: SciPy takes `sort` and then returns a third value `sdim`. No RSTSR
  form sorts, so `sdim` is always `None`.
- Return type: SciPy returns the tuple `(T, Z)`; RSTSR returns
  [`SchurResult`], which converts to `(T, Z)` and to `(T, Z, Sdim)`.
- In-place work: SciPy's `overwrite_a` is an opt-in hint that may copy silently.
  RSTSR has no such flag: the Rust ownership of the argument decides, and an
  owned or in-order mutable input is scratch.
- Finite checks: SciPy rejects a non-finite input by default, while RSTSR has no
  equivalent of `check_finite`.
- Stacking: RSTSR accepts a stack of matrices, and the position of the matrix
  axes follows the device default order.

# See also

## Similar function from other crates/libraries

- [`scipy.linalg.schur`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.schur.html)

## Related functions in RSTSR

- [`eig`], [`eigvals`]: the eigenvalues and eigenvectors of the same matrix.
- [`qr`]: another orthogonal factorization of a square matrix.
- [`SchurResult`].

## Variants of this function

- [`schur_f`]: the fallible version.
- [`SchurAPI`]: the dispatch trait that selects the implementation.
