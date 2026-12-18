Computes the singular value decomposition of a matrix, or of every matrix of a stack.

`svd` factors each matrix slice of `a` as `A = U diag(s) Vt`, with `U` and `Vt`
carrying orthonormal (or unitary) columns and rows and `s` holding the singular
values in descending order. Rectangular matrices are accepted. The default is the
full decomposition; the thin form keeps only `K = min(M, N)` columns of `U` and
rows of `Vt`.

For a single matrix, `u[[i, j]]` is component `i` of the left singular vector
belonging to `s[[j]]`, and row `j` of `vt` holds the matching right singular
vector: `vt[[j, i]]` is component `i` of it for a real input and for a complex
input on `DeviceFaer`, and the complex conjugate of that component for a complex
input on the CPU BLAS devices and on CUDA/HIP. What `vt` means for a complex
input is device-specific, as the numerical notes state.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor), and `u` and `vt` keep that
  placement;
- the singular-value axis of `s` follows the same placement: it is the last axis
  under [`RowMajor`](rstsr_common::flags::RowMajor) and the first axis under
  [`ColMajor`](rstsr_common::flags::ColMajor).

A stack of `M`-by-`N` matrices therefore has shape `[..., M, N]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[M, N, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor). See
[`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `svd(a)`: the full decomposition of every matrix of the stack.
- `svd((a, full_matrices))`: `true` for the full decomposition, `false` for the
  thin one.
- `svd(args)`: the [`SVDArgs`] builder or the built [`SVDArgs_`] record, an
  alternative spelling of the same two modes for a single 2-D matrix, with an
  explicit driver name. [`SVDArgs_`] documents the fields, the defaults, the
  build-time error and the run-time refusals.

[`svdvals`] returns the singular values alone and shares the shape rules.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  Rectangular slices are accepted, and every stack element is factored
  independently, so there is no batch broadcasting.
  - The input is never written through, in any form and on any device: `svd`
    hands the driver a read-only view, so a read-only `a` and an owned `Tensor`
    keep their values, and so does a mutable view that is passed to the builder.
    There is no mutable-input form for the bare and tuple spellings, and no
    in-place result.
- `full_matrices`: `true` (the default of the bare form) for the full `U` and
  `Vt`, `false` for the thin ones.
- `args` (builder form): a 2-D operand plus `full_matrices` and `driver`; see
  [`SVDArgs_`].

# Returns

[`SVDResult`], whose `u`, `s` and `vt` fields are always freshly allocated and
never alias the input; [`SVDResult`] documents the field shapes of both modes
under both device orders, the dtypes and the tuple conversion.

Two distinctions belong here: the full and the thin mode differ in the shapes of
`u` and `vt`, which the result type lists, and the builder form takes a 2-D
operand, so its fields are a 2-D `u`, a 1-D `s` and a 2-D `vt`.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements `svd(a)` and `svd((a, full_matrices))` for a read-only
  or an owned `a`. It has no builder form and no driver option.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement every form,
  including the builder. Their default driver is `"gesdd"`, and `"gesvd"` is also
  accepted.
- `DeviceCuda` and `DeviceHip` implement every form, including the builder. Their
  default and only driver is `"gesvd"`; `"gesdd"` is refused at run time with
  `UnImplemented`, because cuSOLVER and hipSOLVER have no divide-and-conquer
  driver.
- `DeviceCpuSerial` implements none of them.

# Panics

- the input has fewer than two dimensions;
- the builder form is missing the required field `a` (a build-time error), or
  passes `full_matrices = None`, which `svd` refuses because it must return `U`
  and `Vt`;
- the driver name is not one of the accepted names of the device;
- on the CPU BLAS devices the driver reports an illegal argument, fails to
  converge or runs out of workspace memory, and on `DeviceFaer` the decomposition
  fails;
- on CUDA/HIP the solver library is unavailable or no compute rule serves the
  output type.

On CUDA/HIP a slice whose `GESVD` call fails is NaN-filled and recorded in the
stream poison slot by default. With `linalg_check_info`, the call returns
`InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`svd_f`].

# Examples

The full decomposition of a diagonal matrix on a row-major Faer device:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let result = rt::linalg::svd(&a);
println!("s = {}", result.s);
// s = [ 3 1]
println!("u {:?}, s {:?}, vt {:?}", result.u.shape(), result.s.shape(), result.vt.shape());
// u [2, 2], s [2], vt [2, 2]
# let k = result.s.shape()[0];
# let recon = result.u.i((.., ..k)) % rt::diag(&result.s) % result.vt.i((..k, ..));
# assert!(rt::allclose(&recon, &a, Some(1e-12)));
```

The thin mode keeps `K = min(M, N)` columns of `u` and rows of `vt`:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
# let a = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0], [3, 2].c(), &device)).into_dim::<Ix2>();
let full = rt::linalg::svd(&a);
println!("tall full: u {:?}, s {:?}, vt {:?}; s = {}", full.u.shape(), full.s.shape(), full.vt.shape(), full.s);
// tall full: u [3, 3], s [2], vt [2, 2]; s = [ 2 1]
let thin = rt::linalg::svd((&a, false));
println!("tall thin: u {:?}, s {:?}, vt {:?}; s = {}", thin.u.shape(), thin.s.shape(), thin.vt.shape(), thin.s);
// tall thin: u [3, 2], s [2], vt [2, 2]; s = [ 2 1]
# assert_eq!(full.s.shape().as_slice(), [2usize].as_slice());
# assert_eq!(thin.u.shape().as_slice(), [3usize, 2].as_slice());
# let k = thin.s.shape()[0];
# let rec = thin.u.i((.., ..k)) % rt::diag(&thin.s) % thin.vt.i((..k, ..));
# assert!(rt::allclose(&rec, &a, Some(1e-12)));
```

A stack holds one matrix per batch element, and the matrix axes and the
singular-value axis move with the device default order:

```rust
# use rstsr::prelude::*;
let data = vec![3.0_f64, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row_device)).into_dim::<Ix3>();
let row = rt::linalg::svd(&a_row);
println!("row square full: u {:?}, s {:?}, vt {:?}", row.u.shape(), row.s.shape(), row.vt.shape());
// row square full: u [3, 2, 2], s [3, 2], vt [3, 2, 2]
println!("row square full s =\n{}", row.s);
// row square full s =
// [[ 3 1]
//  [ 2 1]
//  [ 1 1]]
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device)).into_dim::<Ix3>();
let col = rt::linalg::svd(&a_col);
println!("col square full: u {:?}, s {:?}, vt {:?}", col.u.shape(), col.s.shape(), col.vt.shape());
// col square full: u [2, 2, 3], s [2, 3], vt [2, 2, 3]
println!("col square full s =\n{}", col.s);
// col square full s =
// [[ 3 2 1]
//  [ 1 1 1]]
# assert_eq!(format!("{}", row.s), "[[ 3 1]\n [ 2 1]\n [ 1 1]]");
# assert_eq!(format!("{}", col.s), "[[ 3 2 1]\n [ 1 1 1]]");
```

# Numerical notes

- The singular values are real, non-negative and in descending order on every
  device and driver. `svd` applies no truncation or thresholding: a
  rank-deficient matrix still returns all `K` values, the zero ones included, and
  no rank. Use [`matrix_rank`] or [`pinv`] for a tolerance-based decision.
- Reconstruction is device-specific for a complex input:
  - on the CPU BLAS devices and on CUDA/HIP, `vt` is the conjugate transpose
    `Vᴴ`, so `A = U diag(s) vt` holds for a real and for a complex input;
  - on `DeviceFaer`, `vt` is the plain transpose `Vᵀ`, so a complex input
    satisfies `A = U diag(s) conj(vt)` instead. For a real input the two
    conventions agree.
  [`svdvals`], [`pinv`] and [`matrix_rank`] do not use this field and are
  unaffected.
- In the full mode `u` is `M`-by-`M` and `vt` is `N`-by-`N`, with orthonormal
  (or unitary) columns and rows. In the thin mode `u` has orthonormal columns
  and `vt` orthonormal rows.
- `u` and `vt` are not unique. Each singular-vector pair is determined only up
  to a sign (real) or a phase (complex), repeated singular values allow any
  unitary rotation inside their subspace, and the columns beyond `K` of a full
  `u` are an arbitrary orthonormal completion. Do not compare the factors
  elementwise across runs, devices, drivers or modes; compare `s`, the
  reconstruction and the orthonormality instead.
- A zero-size matrix axis (`M = 0` or `N = 0`) returns an empty `s`, an identity
  `u` of shape `(M, M)` and an identity `vt` of shape `(N, N)` in the full mode,
  and a `(M, 0)` `u` with a `(0, N)` `vt` in the thin mode. On the CPU BLAS
  devices and on CUDA/HIP the LAPACK or solver call is skipped for such a slice,
  although the driver name is still validated; `DeviceFaer` runs its own
  decomposition on the empty slice. An empty batch dispatches no slice at all.
- No scaling or balancing is applied to `a` or `s`, and no finite check is
  performed: a non-finite input reaches the driver and the outcome depends on
  the backend.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.svd(x, /, *, full_matrices=True)`
  ([`array_api.linalg.svd`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.svd.html))
- NumPy: `numpy.linalg.svd(a, full_matrices=True, compute_uv=True, hermitian=False)`
  ([`numpy.linalg.svd`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html))
- SciPy: `scipy.linalg.svd(a, full_matrices=True, compute_uv=True, overwrite_a=False, check_finite=True, lapack_driver='gesdd')`
  ([`scipy.linalg.svd`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html))
- RSTSR: `rt::linalg::svd(args)`

Differences a caller porting code should know:

- Return type: NumPy returns a named tuple `(U, S, Vh)`, SciPy the tuple
  `(U, S, Vh)`, and RSTSR the [`SVDResult`] struct with the fields `u`, `s` and
  `vt` and a two-way tuple conversion.
- Flags: NumPy and SciPy take `compute_uv` and NumPy also `hermitian`. RSTSR
  has neither: [`svdvals`] is the singular-values-only form, and there is no
  Hermitian fast path.
- Drivers: SciPy exposes `lapack_driver` with `'gesdd'` and `'gesvd'` on the CPU;
  CuPy has no driver argument. RSTSR exposes the same two names through the
  builder on the CPU BLAS devices, and only `"gesvd"` on CUDA/HIP.
- Stacking: NumPy, SciPy and the Array API use innermost matrix axes with shape
  `(..., M, N)`. In RSTSR the position of the matrix axes follows the device
  default order.
- In-place work: SciPy's `overwrite_a` is an opt-in hint that may copy silently.
  RSTSR never writes through its input, and has no flag for it.
- Finite checks: SciPy rejects a non-finite input by default through
  `check_finite`, and NumPy surfaces a non-finite input as a convergence error,
  while RSTSR has no equivalent of SciPy's `check_finite` and leaves the outcome
  to the backend.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.svd`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)
- [`scipy.linalg.svd`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svd.html)

## Related functions in RSTSR

- [`svdvals`]: the singular values alone, with the same shape rules.
- [`pinv`], [`matrix_rank`]: the tolerance-based consumers of the singular
  values.
- [`qr`]: another factorization of a rectangular matrix.
- [`SVDResult`], [`SVDArgs`], [`SVDArgs_`].

## Variants of this function

- [`svd_f`]: the fallible version.
- [`SVDAPI`]: the dispatch trait that selects the implementation.
