Computes the singular values of a matrix, or of every matrix of a stack.

`svdvals` is the singular-value-only companion of [`svd`]: it returns the `K = min(M, N)`
singular values of every matrix slice of `a`, in descending order, without
computing `U` or `Vt`. Rectangular matrices are accepted.

<div class="warning">

**Row/Column Major Notice**

This function behaves differently on default orders ([`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor)) of device:

- the two matrix axes of a stack are the last two axes under
  [`RowMajor`](rstsr_common::flags::RowMajor) and the first two under
  [`ColMajor`](rstsr_common::flags::ColMajor);
- the singular-value axis of the result follows the same placement: it is the
  last axis under [`RowMajor`](rstsr_common::flags::RowMajor) and the first axis
  under [`ColMajor`](rstsr_common::flags::ColMajor).

See [`order_semantics`](rstsr_core::order_semantics) for the general rule.

</div>

# Call forms

- `svdvals(a)`: the singular values of every matrix of the stack.
- `svdvals(args)`: the [`SVDArgs`] builder or the built [`SVDArgs_`] record, an
  alternative spelling for a single 2-D matrix with an explicit driver name.
  This form requires `full_matrices = None`, because it must not compute `U` and
  `Vt`; [`SVDArgs_`] documents the fields, the defaults and the refusals.

There is no `svdvals((a, full_matrices))` form: [`svd`] is the one that takes the
mode flag.

# Parameters

- `a`: the matrix or the stack of matrices, with at least two dimensions.
  Rectangular slices are accepted, and every stack element is factored
  independently, so there is no batch broadcasting.
  - The input is never written through, in any form and on any device: `svdvals`
    hands the driver a read-only view, so a read-only `a`, an owned `Tensor` and
    a mutable view all keep their values. There is no mutable-input form.
- `args` (builder form): a 2-D operand plus `full_matrices` and `driver`; see
  [`SVDArgs_`].

# Returns

A freshly allocated tensor of the real counterpart of the input dtype, which
never aliases the input. With `M`-by-`N` slices it has shape `[..., K]` under
[`RowMajor`](rstsr_common::flags::RowMajor) and `[K, ...]` under
[`ColMajor`](rstsr_common::flags::ColMajor), where `K = min(M, N)`; the builder
form takes a 2-D operand and returns a 1-D tensor.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer` implements `svdvals(a)` for a read-only or an owned `a`. It has no
  builder form and no driver option.
- The CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`,
  `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML` implement both forms, with
  the builder restricted to a 2-D operand. Their default driver is `"gesdd"`, and
  `"gesvd"` is also accepted.
- `DeviceCuda` and `DeviceHip` implement both forms, with the same 2-D builder
  restriction. Their default and only driver is `"gesvd"`; `"gesdd"` is refused
  at run time with `UnImplemented`.
- `DeviceCpuSerial` implements none of them.

# Panics

- the input has fewer than two dimensions;
- the builder form is missing the required field `a` (a build-time error), or
  passes `full_matrices = Some(_)`, which `svdvals` refuses because it must not
  compute `U` and `Vt`;
- the driver name is not one of the accepted names of the device;
- on the CPU BLAS devices the driver reports an illegal argument, fails to
  converge or runs out of workspace memory, and on `DeviceFaer` the computation
  fails;
- on CUDA/HIP the solver library is unavailable or no compute rule serves the
  output type.

On CUDA/HIP a slice whose `GESVD` call fails is NaN-filled and recorded in the
stream poison slot by default. With `linalg_check_info`, the call returns
`InvalidValue`, which this panic anchor unwraps.

For a fallible version, use [`svdvals_f`].

# Examples

The singular values of a diagonal matrix on a row-major Faer device:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![3.0_f64, 0.0, 0.0, 1.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let s = rt::linalg::svdvals(&a);
println!("s = {s}");
// s = [ 3 1]
println!("s shape {:?}", s.shape());
// s shape [2]
# assert_eq!(format!("{s}"), "[ 3 1]");
```

A stack holds one matrix per batch element, and the singular-value axis moves
with the device default order:

```rust
# use rstsr::prelude::*;
let data = vec![3.0_f64, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
# let mut row_device = DeviceFaer::default();
# row_device.set_default_order(RowMajor);
let a_row = rt::asarray((data.clone(), [3, 2, 2].c(), &row_device)).into_dim::<Ix3>();
let sv_row = rt::linalg::svdvals(&a_row);
println!("row square: s shape {:?}; s =\n{}", sv_row.shape(), sv_row);
// row square: s shape [3, 2]; s =
// [[ 3 1]
//  [ 2 1]
//  [ 1 1]]
# let mut col_device = DeviceFaer::default();
# col_device.set_default_order(ColMajor);
let a_col = rt::asarray((data, [2, 2, 3].f(), &col_device)).into_dim::<Ix3>();
let sv_col = rt::linalg::svdvals(&a_col);
println!("col square: s shape {:?}; s =\n{}", sv_col.shape(), sv_col);
// col square: s shape [2, 3]; s =
// [[ 3 2 1]
//  [ 1 1 1]]
# assert_eq!(format!("{}", sv_row), "[[ 3 1]\n [ 2 1]\n [ 1 1]]");
# assert_eq!(format!("{}", sv_col), "[[ 3 2 1]\n [ 1 1 1]]");
```

# Numerical notes

- The singular values are real, non-negative and in descending order on every
  device and driver, and they agree with the `s` field of [`svd`] for the same
  input up to rounding.
- No truncation or thresholding is applied: a rank-deficient matrix still
  returns all `K` values, the zero ones included, and no rank. Use
  [`matrix_rank`] or [`pinv`] for a tolerance-based decision.
- A zero-size matrix axis (`M = 0` or `N = 0`) returns an empty result. On the
  CPU BLAS devices and on CUDA/HIP the LAPACK or solver call is skipped for such
  a slice, although the driver name is still validated; `DeviceFaer` runs its own
  decomposition on the empty slice. An empty batch dispatches no slice at all.
- No scaling or balancing is applied to `a`, and no finite check is performed: a
  non-finite input reaches the driver and the outcome depends on the backend.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.svdvals(x, /)`
  ([`array_api.linalg.svdvals`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.svdvals.html))
- NumPy: `numpy.linalg.svdvals(a)`
  ([`numpy.linalg.svdvals`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svdvals.html))
- SciPy: `scipy.linalg.svdvals(a, overwrite_a=False, check_finite=True)`
  ([`scipy.linalg.svdvals`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svdvals.html))
- RSTSR: `rt::linalg::svdvals(args)`

Differences a caller porting code should know:

- NumPy's `svdvals` is `svd(a, compute_uv=False)`; RSTSR has a separate entry
  point, and the builder form of `svdvals` is the spelling that selects a driver.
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

- [`numpy.linalg.svdvals`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svdvals.html)
- [`scipy.linalg.svdvals`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.svdvals.html)

## Related functions in RSTSR

- [`svd`]: the same singular values together with `U` and `Vt`.
- [`matrix_norm`]: the nuclear norm is the sum of these values.
- [`matrix_rank`], [`pinv`]: the tolerance-based consumers of the singular
  values.
- [`SVDArgs`], [`SVDArgs_`].

## Variants of this function

- [`svdvals_f`]: the fallible version.
- [`SVDvalsAPI`]: the dispatch trait that selects the implementation.
