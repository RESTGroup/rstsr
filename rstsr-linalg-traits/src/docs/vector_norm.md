Computes the vector norm of a tensor along the chosen axes.

`vector_norm` reduces `|x|` over the requested axes and returns one real value
per remaining element. The order is selected by `ord`; the default is the
2-norm, and the default axes are all axes.

This function behaves identically under [`RowMajor`](rstsr_common::flags::RowMajor) and
[`ColMajor`](rstsr_common::flags::ColMajor) device default orders.

# Call forms

- `vector_norm(a)`: the 2-norm over all axes, without `keepdims`.
- `vector_norm((a, ord))`: one order, over all axes.
- `vector_norm((a, (ord, keepdims)))`: one order and `keepdims`.
- `vector_norm((a, (ord, axes)))` and `vector_norm((a, (ord, axes, keepdims)))`:
  one order over the given axes.
- `vector_norm((a, keepdims))`: a bare `bool` sets `keepdims` with the default
  order and all axes.
- `vector_norm((a, args))`: a [`VectorNormArgs`] value, or `()` or `None` for
  the defaults.

# Parameters

- `a`: the input tensor, of any rank. The input is read-only in every form,
  including a mutable view or an owned tensor, and is never modified.
- `ord`: the norm order, given as a [`NormOrd`] value, an `isize` (a bare
  integer literal infers `isize`), or an `f64` (including `f64::INFINITY` and
  `f64::NEG_INFINITY`). [`NormOrd`] documents the accepted orders; any real
  order is accepted here, and the matrix-only orders `"fro"` and `"nuc"` are
  refused.
- `axes`: the axes to reduce, as an `AxesIndex<isize>` value such as
  `AxesIndex::Val(0)`, `AxesIndex::from([0, 2])` or `AxesIndex::None`. A
  negative axis counts from the end. `AxesIndex::None` reduces every axis;
  `AxesIndex::from(())` is the empty axis list and reduces nothing. The axes
  are positions in the shape of `a`, in either device order.
- `keepdims` (default `false`): whether each reduced axis is kept as a
  size-one axis in the result.

# Returns

A freshly allocated tensor with the real dtype of `a`. Its shape holds the
axes that were not reduced, in their original order; with `keepdims`, each
reduced axis is re-inserted as a size-one axis. Reducing every axis gives a 0-d
tensor, which can be read with `to_scalar`.

# Device support

Every form needs the facade feature `linalg` and the feature of the device in
use.

- `DeviceFaer`, the CPU BLAS devices `DeviceOpenBLAS`, `DeviceMKL`,
  `DeviceBLIS`, `DeviceAOCL`, `DeviceAccelerate` and `DeviceKML`, `DeviceCuda`
  and `DeviceHip` implement every form.
- `DeviceCpuSerial` implements none of them.

# Panics

- a string order is supplied: vector norms accept numeric orders only, so
  every string, including `"fro"` and `"nuc"`, returns `InvalidValue`;
- an axis is out of range: the call returns `AxisError`;
- the same axis is given twice: the call returns `InvalidValue`.

The order and the axes are validated before the input is inspected, so they are
refused even for an empty input.

For a fallible version, use [`vector_norm_f`].

# Examples

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let v = rt::asarray((vec![3.0_f64, 0.0, 4.0], [3].c(), &device));
let n2 = rt::linalg::vector_norm(&v);
let n1 = rt::linalg::vector_norm((v.view(), 1));
let n0 = rt::linalg::vector_norm((v.view(), 0));
let ninf = rt::linalg::vector_norm((v.view(), f64::INFINITY));
println!("{n2}");
// 5
println!("{n1}");
// 7
println!("{n0}");
// 2
println!("{ninf}");
// 4
let kept = rt::linalg::vector_norm((v.view(), true));
println!("{kept}");
// [ 5]
# assert_eq!(format!("{n2}"), "5");
# assert_eq!(format!("{n1}"), "7");
# assert_eq!(format!("{n0}"), "2");
# assert_eq!(format!("{ninf}"), "4");
# assert_eq!(format!("{kept}"), "[ 5]");
```

Reducing one axis keeps the other axes, and `keepdims` re-inserts the reduced
axis:

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![3.0_f64, 4.0, 0.0, 0.0], [2, 2].c(), &device));
let ax0 = rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(0))));
let ax1 = rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(1))));
println!("{ax0}");
// [ 3 4]
println!("{ax1}");
// [ 5 0]
let kept = rt::linalg::vector_norm((a.view(), (2, AxesIndex::Val(1), true)));
println!("{kept}");
// [[ 5]
//  [ 0]]
let all = rt::linalg::vector_norm((a.view(), (2, AxesIndex::None)));
let all_kept = rt::linalg::vector_norm((a.view(), (2, AxesIndex::None, true)));
println!("{all}");
// 5
println!("{all_kept}");
// [[ 5]]
# assert_eq!(format!("{ax0}"), "[ 3 4]");
# assert_eq!(format!("{ax1}"), "[ 5 0]");
# assert_eq!(format!("{kept}"), "[[ 5]\n [ 0]]");
# assert_eq!(format!("{all}"), "5");
# assert_eq!(format!("{all_kept}"), "[[ 5]]");
```

# Numerical notes

With `S` the set of reduced elements:

- `2` (the default): `sqrt(sum |x|^2)`;
- `1`: `sum |x|`;
- `0`: the number of nonzero elements;
- `inf`: `max |x|`; `-inf`: `min |x|`;
- any other real `p`: `(sum |x|^p)^(1/p)`, which also covers negative orders.

The general order is computed with `powf` on `|x|`, so it is neither scaled
nor compensated and can overflow or underflow for extreme values. A `NaN` entry
propagates to the result. An input with a zero-size axis gives zero for every
order. This differs from NumPy, which raises for `-inf` on an empty input and
returns `inf` for the other negative orders.

# Notes of API accordance

- Array API 2025.12: `array_api.linalg.vector_norm(x, /, *, axis=None, keepdims=False, ord=2)`
  ([`array_api.linalg.vector_norm`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linalg.vector_norm.html))
- NumPy: `numpy.linalg.vector_norm(x, /, *, axis=None, keepdims=False, ord=2)`
  ([`numpy.linalg.vector_norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.vector_norm.html))
- SciPy: `scipy.linalg.norm(a, ord=None, axis=None, keepdims=False, check_finite=True)`
  ([`scipy.linalg.norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.norm.html))
- RSTSR: `rt::linalg::vector_norm(args)`

Differences a caller porting code should know:

- Argument order: NumPy and the Array API take `axis`, `keepdims` and `ord` as
  independent keyword arguments. RSTSR passes them in a tuple, and an explicit
  axis can only be given together with an order.
- Axis type: RSTSR needs an `AxesIndex<isize>` value in the axes slot; a bare
  integer or list does not compile there.
- Empty input: RSTSR returns zero for every order, where NumPy raises or
  returns `inf` for the negative orders.
- SciPy has one `norm` function with an `axis` argument rather than a separate
  vector norm. RSTSR has no `check_finite` option, and accepts only `f32`,
  `f64` and their complex counterparts.

# See also

## Similar function from other crates/libraries

- [`numpy.linalg.vector_norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.vector_norm.html)
- [`scipy.linalg.norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.norm.html)

## Related functions in RSTSR

- [`matrix_norm`]: the norm of the two matrix axes of a stack.
- [`NormOrd`], [`VectorNormArgs`].

## Variants of this function

- [`vector_norm_f`]: the fallible version.
- [`VectorNormAPI`]: the dispatch trait that selects the implementation.
