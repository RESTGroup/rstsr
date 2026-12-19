# NumPy Differences Report (rstsr-core)

Where rstsr diverges from NumPy. Distilled from the parity tests in `core_func/` and
the coverage checklist `numpy_coverage.csv`. See ADR-0003.

**Pinned NumPy:** v2.5.2 · **Checkout:** tag v2.5.2

This file holds **open** divergences. Fixed/resolved divergences are archived in
`numpy_differences_resolved.md`.

## Tags

- `intentional` - rstsr deliberately differs (ownership semantics, no `out=`, trait
  dispatch, col-major convention). Not a bug.
- `bug` - rstsr differs unintentionally. File an issue; link it here.
- `col-major-transfer` - difficulty mapping row-major NumPy behavior to rstsr's
  column-major convention. (Col-major tests belong to a future `tests/col_func/`-style
  body, deferred.)

## Format

One section per divergence. Cite the NumPy identifier and the rstsr test:

```
## <short title>

- **numpy:** _core/tests/test_multiarray.py::TestMethods::test_<x> (L<n>)
- **rstsr:** entry_row_cpu::core_func::<category>::test_<func>::numpy_<func>::<case>
- **tag:** intentional | bug | col-major-transfer
- **status:** open | fixed (issue #<n>) | wontfix

<what differs and why>
```

<!-- Entries below. Append new divergences here as parity tests are authored.
     When a divergence is fixed, move it to numpy_differences_resolved.md. -->

## Default order is `device.default_order()`, not C

- **numpy:** `np.reshape` / `np.ravel` default `order='C'` (C-order).
- **rstsr:** core_func::manipulation::test_reshape (all `numpy_reshape` cases)
- **tag:** intentional
- **status:** open

rstsr reshape/ravel default to `device.default_order()`, so on a `ColMajor`-default
device a plain `reshape(shape)` diverges from NumPy. All parity tests pin
`device.set_default_order(RowMajor)` first to match NumPy. Documented in the
reshape docstring's Row/Column Major Notice.

## `order='A'` / `order='K'` unsupported

- **numpy:** `_core/tests/test_multiarray.py::TestMethods::test_ravel` (L4088) exercises
  all four orders C/F/A/K.
- **rstsr:** reshape/ravel accept only `RowMajor` / `ColMajor`.
- **tag:** intentional
- **status:** open

rstsr has no `'A'` (any) or `'K'` (keep) order concept. The A/K cases of
`test_ravel` are therefore not-applicable; the C/F value cases are covered by
`numpy_reshape::test_ravel` (see `numpy_coverage.csv`, status `transferred`).

## `flatten()` always-copies vs `reshape(-1)` view-when-possible

- **numpy:** `_core/tests/test_multiarray.py::TestMethods::test_flatten` (L3717);
  `np.flatten()` returns a copy.
- **rstsr:** `flatten` is folded into `reshape(-1)` (`docs/numpy-cheatsheet.mdx`), which
  returns a view (Cow/Ref) when layout-compatible.
- **tag:** intentional
- **status:** open

rstsr's `reshape(-1)` matches NumPy's `ravel` (view when possible), not `flatten`
(always copy). No `flatten` API exists; the equivalence is documented in the
cheatsheet and exercised by `numpy_reshape::test_flatten` (C/F value cases via
`reshape(-1)`). Value results match for all orders rstsr supports.

## Error taxonomy: unified `InvalidValue` vs NumPy's `AxisError`/`ValueError` split

- **numpy:** transpose (`test_transpose` L2260, wrong axis count -> `ValueError`),
  swapaxes (`test_swapaxes` L4205, OOB -> `AxisError`), moveaxis (`test_errors` L3937:
  `AxisError` for OOB source/destination; `ValueError` for duplicates / length mismatch),
  squeeze/expand_dims/flip (similar split).
- **rstsr:** core_func::manipulation::{test_transpose, test_moveaxis, test_squeeze,
  test_expand_dims, test_flip}
- **tag:** intentional
- **status:** open

rstsr raises a single error kind per operation family (`InvalidValue` for moveaxis/
squeeze/expand_dims; `InvalidLayout` for transpose axis-count; `ValueOutOfRange` for
swapaxes OOB) rather than NumPy's `AxisError`-vs-`ValueError` distinction. All parity
tests assert only `.is_err()`, so coverage is unaffected, but error-kind parity is lost.
Error messages also differ (e.g. `"Duplicate axes are not allowed."` vs NumPy
`'repeated axis in source'`). Acceptable for a Rust `Result`-based API.

## Strides are element-unit, not byte-unit

- **numpy:** strides reported in bytes (e.g. int32 0-d->(1,1) reshape yields `(4,4)`).
- **rstsr:** `rstsr-common` layouts use element strides (the same case yields `[1,1]`).
- **tag:** intentional
- **status:** open

Behaviorally equivalent when scaled by dtype size. rstsr's `attempt_nocopy_reshape`
comment ("Assuming element size of 1") is correct *because* rstsr uses element strides.
Parity tests assert element-unit strides.

## Negative shapes / strides unsupported

- **numpy:** `test_broadcast_to_raises` (L268) includes negative-shape ->
  negative-stride readonly-view cases.
- **rstsr:** core_func::manipulation::test_broadcast::numpy_broadcast_to::test_broadcast_to_raises
- **tag:** intentional
- **status:** open

rstsr dimensions are `usize`; there are no negative shapes or strides. The 3
negative-shape error cases are skipped in the parity test (with an explicit comment).

## ColMajor broadcast applies from the left (rstsr extension)

- **numpy:** broadcast is strictly row-major (rules applied from the right).
- **rstsr:** `broadcast_shapes` / `broadcast_to` take an explicit `order`; in `ColMajor`
  the broadcast rules apply from the left.
- **tag:** intentional
- **status:** open

NumPy has no `order` parameter on broadcast. rstsr's ColMajor broadcast is an rstsr
extension exercised by the rstsr-only `test_broadcast_shapes_col_major` case. Row-major
behavior matches NumPy exactly.

## `broadcast_shapes` signature takes `&[IxD], order`, not varargs

- **numpy:** `np.broadcast_shapes(*shapes)` varargs.
- **rstsr:** `broadcast_shapes(&[IxD], order)` with an explicit order argument.
- **tag:** intentional
- **status:** open

API-shape difference; results are identical for the row-major cases.

## `np.flip(a)` default `axis=None` vs rstsr explicit-`None` argument

- **numpy:** `lib/tests/test_function_base.py::TestFlip::test_default_axis` (L234);
  `np.flip(a)` has an implicit `axis=None` default.
- **rstsr:** core_func::manipulation::test_flip::numpy_flip::test_default_axis
- **tag:** intentional
- **status:** open

rstsr `flip(tensor, axes)` requires an explicit `None` to flip all axes; there is no
default. Behavior is identical when `None` is passed (the parity test does so).

## `concat` has no `axis=None` (flatten-concat) mode

- **numpy:** `_core/tests/test_shape_base.py::TestConcatenate::test_concatenate_axis_None` (L311)
- **rstsr:** entry_row_cpu::core_func::creation_from_tensor::test_concat::numpy_concatenate
- **tag:** intentional
- **status:** open

NumPy `concatenate(..., axis=None)` flattens all inputs and concatenates into 1-D.
rstsr `concat` takes an explicit integer axis only - there is no `axis=None` mode.
The `axis=None` cases are not-applicable; to flatten-and-concat, chain
`reshape(-1)` / `concat` manually.

## `meshgrid` has no `sparse=` parameter

- **numpy:** `lib/tests/test_function_base.py::TestMeshgrid::test_sparse` (L2809)
- **rstsr:** (no rstsr equivalent)
- **tag:** intentional
- **status:** open

NumPy `meshgrid(..., sparse=True)` returns stride-0 broadcasted views. rstsr `meshgrid`
has no `sparse` parameter; it always returns dense broadcasts.

## `meshgrid` is homogeneous-dtype (no per-input dtype preservation)

- **numpy:** `lib/tests/test_function_base.py::TestMeshgrid::test_return_type` (L2827)
- **rstsr:** (no rstsr equivalent)
- **tag:** intentional
- **status:** open

NumPy `meshgrid` preserves each input's dtype (x=f32 -> X=f32, y=f64 -> Y=f64). rstsr
`meshgrid` is generic over a single `T`; all inputs must share one dtype. The
mixed-dtype `test_return_type` case is therefore not-applicable.

## `unstack` returns `Vec`, not a tuple

- **numpy:** `_core/tests/test_shape_base.py::test_unstack` (L531)
- **rstsr:** entry_row_cpu::core_func::creation_from_tensor::test_unstack::numpy_unstack::test_unstack
- **tag:** intentional
- **status:** open

API-shape difference; values match. rstsr `unstack` returns `Vec<TensorView>`; NumPy
returns a tuple.

## Statistical reductions require a `Float` input (no int→float promotion)

- **numpy:** `test_mean`/`test_std`/`test_var` (TestNonarrayArgs L142/303/360) call
  `np.mean/std/var` on integer lists; NumPy promotes int → float internally.
- **rstsr:** entry_row_cpu::core_func::reduction::{test_mean,test_std,test_var}
- **tag:** intentional
- **status:** open

rstsr `mean`/`std`/`var` require the element type to satisfy `num::Float +
FloatConst`; an integer tensor does not compile. Parity tests therefore build the
input as `f64` (e.g. `[[1.0, 2.0, 3.0], ...]`) rather than `i32`. Output values
match NumPy (population statistics, ddof = 0). `sum`/`prod`/`min`/`max`/`argmin`/
`argmax` do accept integers.

## `all`/`any` require a `bool` tensor (NumPy accepts truthy int)

- **numpy:** `lib/tests/test_function_base.py::TestAll::test_basic` (L283) /
  `TestAny::test_basic` (L266) pass Python int lists (`[0, 1, 1, 0]`), treating
  nonzero as True.
- **rstsr:** entry_row_cpu::core_func::reduction::{test_all,test_any}
- **tag:** intentional
- **status:** open

rstsr `all`/`any` operate on `Tensor<bool>`; there is no implicit truthiness for
integer tensors. Parity tests use bool tensors (`[false, true, true, false]`).
Also, `bool` result tensors cannot be compared with `assert_equal` (`bool:
ExtNum` unsatisfied), so the axes results are compared via `to_vec()`.

## `linspace` requires an explicit `num` (NumPy defaults to 50)

- **numpy:** `_core/tests/test_function_base.py::TestLinspace::test_basic` (L322)
  calls `linspace(0, 10)` with no `num`.
- **rstsr:** entry_row_cpu::core_func::creation::test_linspace::numpy_linspace::test_basic
- **tag:** intentional
- **status:** open

rstsr `linspace` has no `num` default — the call forms are
`(start, stop, num, &device)` and `(start, stop, num, endpoint, &device)`. Parity
tests pass `num` explicitly. Consequently `linspace(0, 10, num=-1)` (NumPy raises
`ValueError`) is not expressible — `num` is `usize`, so a negative count is a
compile-time type error rather than a runtime error. Output values match NumPy.

## The `%` operator is matrix multiplication, not remainder

- **numpy:** `np.remainder` / Python `%` (elementwise remainder).
- **rstsr:** entry_row_cpu::core_func::operators::test_arithmetic::custom_rem
- **tag:** intentional
- **status:** open

In RSTSR the `%` (`Rem`) operator is bound to **matrix multiplication**
(`a % b == a.matmul(b)`), not elementwise remainder. The elementwise
`rem`→`Rem` binding is deliberately commented out in the core-ops module
(`op_binary_arithmetic.rs`), so the matmul `Rem` impl (`linalg/matmul.rs`)
applies instead. For example, with `a = [[10, 21], [33, 44]]` and
`b = [[3, 4], [5, 7]]`, `a % b` returns the matrix product `[[135, 187], [319, 440]]`
(not the elementwise remainder `[[1, 1], [3, 2]]`). The free function
`rt::rem(&a, &b)` provides the NumPy-compatible elementwise remainder; the
parity test asserts both `rt::rem` (remainder) and `a % b` (matmul) accordingly.

## Consuming and in-place floating-point remainder keeps Rust `%` on CPU

- **numpy:** `_core/tests/test_umath.py::TestRemainder::test_float_remainder_exact` (L755) expects
  sign-of-divisor remainder and signed-zero behavior.
- **rstsr:** entry_row_cpu::core_func::operators::test_arithmetic::custom_rem::test_float_floored_and_special;
  entry_develop::test_ops_wave::core_consume_rem_forms
- **tag:** intentional
- **status:** open

Borrowed `rt::rem` uses NumPy's sign-of-divisor floating remainder on every device. On the CPU
reference devices, consuming (`rt::rem` owned forms) and in-place
(`rt::rem_assign`, `%=`) floating-point routes keep Rust `%` (fmod, dividend sign): for example,
`-5.5 % 2.0` is `-1.5` on CPU where NumPy gives `0.5`. CUDA/HIP use the shared divisor-sign route
for borrowed, consuming, and in-place forms. Integer consuming and in-place remainders agree with
CPU only for ordinary non-edge values: CPU panics on zero and `MIN % -1`, while CUDA/HIP return the
documented `0` sentinels. CPU behavior is unchanged; whether consuming and in-place float remainder
adopts the borrowed contract is a separate decision.

## `cumulative_sum`/`cumulative_prod` require `axis` for n-D input (no flatten-on-`None`)

- **numpy:** `np.cumsum(a)` / `np.cumprod(a)` with `axis=None` (the default) flatten the input
  first and return a 1-D cumulative result for any `ndim` (`test_function_base.py` `TestCumsum`
  relies on this legacy spelling).
- **rstsr:** entry_row_cpu::core_func::reduction::test_cumulative::custom_cumulative::test_axis_none_contract
- **tag:** intentional
- **status:** open

RSTSR follows the array-api-aligned `numpy.cumulative_sum` / `numpy.cumulative_prod`
(NumPy >= 2.1): `axis = None` is only valid for 1-D input, and an n-D input without an
explicit axis raises `InvalidValue` instead of flattening. Pass `axis` explicitly
(`rt::cumulative_sum(&x, 0)`) for n-D inputs; the legacy flatten-then-scan is a
caller-side `rt::cumulative_sum(&x.reshape([-1]), 0)`.

## `cumulative_sum`/`cumulative_prod` keep the input dtype (no platform-integer widening)

- **numpy:** `np.cumsum`/`np.cumprod` (and array-api `cumulative_sum`) accumulate narrow integer
  inputs (`int8`/`uint8`/`int16`/...) in the platform default integer (`int64`/`uint64`) when
  `dtype` is not given; `test_function_base.py::TestCumsum::test_basic` passes with small dtypes
  precisely because the accumulator is widened.
- **rstsr:** entry_row_cpu::core_func::reduction::test_cumulative_dtype::custom_cumulative_dtype::test_with_dtype
- **tag:** intentional
- **status:** open

RSTSR is strongly typed: with no explicit dtype the scan accumulates in `T` itself, so a
`u8` input that overflows panics in debug builds instead of silently widening. The
anti-overflow use case is served by the `*_with_dtype` variants (array-api `dtype=`):
`x.cumulative_sum_with_dtype::<i64>(args)` casts each element into the accumulator inside
the scan (no materialized cast copy).
## `where` condition must be a boolean tensor (no truthiness)

- **numpy:** `_core/tests/test_multiarray.py::TestWhere::test_dtype_mix` (L10016)
  accepts non-bool conditions (`c.astype(int)`, values like 34242324) via
  truthiness; the iterator casts any operand dtype to `NPY_BOOL`.
- **rstsr:** `rt::where` requires `TensorAny<R, bool, B, D>` for the condition;
  translate NumPy int masks with an explicit `ne(mask, 0)` (see
  `core_func::operators::test_where::numpy_where::test_dtype_mix`).
- **tag:** intentional
- **status:** open

Matches the array API standard ("condition should have a boolean data type")
and rstsr's typed-dtype design; no numeric-to-bool coercion exists elsewhere in
rstsr either.

## Scalar arguments promote like tensors (no NEP 50 weak scalars)

- **numpy:** `_core/tests/test_multiarray.py::TestWhere::test_exotic` (L9959)
  pins NEP 50 weak Python scalars: `np.where(True, float32_arr, float('nan'))`
  stays float32, `1e150` overflows with a warning but stays float32,
  `test_scalar_overflow` raises OverflowError for out-of-range Python ints.
- **rstsr:** `rt::where` scalar x/y follow the house rule of other elementwise
  functions (e.g. `maximum`): scalars are strong and promote (`f32` tensor +
  `0.5` -> `f64`); there is no value-based dtype minimization and no
  OverflowError analog. The NaN/inf minimality and overflow cases of
  `test_exotic` are not translated.
- **tag:** intentional
- **status:** open

Library-wide divergence (applies to all elementwise scalars), recorded here
because `where` is the first select-family function with scalar overloads.

## `where` has no one-argument form (indices/nonzero)

- **numpy:** `np.where(condition)` with a single argument returns the indices
  of truthy elements (equivalent to `np.nonzero`) - see
  `_core/tests/test_multiarray.py::TestWhere::test_empty_result` (L10086) /
  `test_largedim` (L10094).
- **rstsr:** `rt::where` provides only the three-argument select form
  `where(cond, x, y)`; the one-argument indices form is out of scope.
- **tag:** intentional
- **status:** open

API-surface scope decision: index retrieval should be served by dedicated
nonzero/argwhere-style APIs rather than an overloaded `where` (none wired yet).

## Basic indexing surface: no inclusive ranges, `Some(n)` panics

- **numpy:** bracket syntax accepts inclusive bounds (`x[1..=4]` -> `slice(1, 5)`),
  any tuple arity, and any expression in indexer position.
- **rstsr:** basic slicing (`tensor.i(index)`) accepts exclusive Rust ranges only
  (`1..5`, no `..=`), whole-index tuples of arity 1-10 plus a bare single indexer,
  and `None` as the only meaningful `Option` indexer: `Some(n)` compiles but
  always panics. (One-element tuples were unsupported until 2026-10-06; adding
  `TryFrom<(F1,)>` in `rstsr-common/src/axis_index.rs` resolved that part.)
  Verified NumPy-parity of the *semantics* (negative
  bounds, clamping, integer axis removal, `None`/`Ellipsis` placement) in
  `doc_draft::indexing::doc_slice*`.
- **tag:** intentional
- **status:** open

Surface-level consequence of Rust argument syntax instead of `[]`-bracket
indexing; documented inline on the `slice` anchor (src/docs/basic_indexing.md).

## `[]` operator is scalar multi-index access, not an index array

- **numpy:** `a[[1, 2]]` (a list or array in index position) selects rows 1
  and 2 (`numpy.ndarray.__getitem__`, advanced indexing).
- **rstsr:** `a[[1, 2]]` (`Index` / `IndexMut` for `Tensor`, `TensorView`,
  `TensorViewMut`, and `TensorCow` with a host `Vec<T>` buffer,
  `rstsr-core/src/tensor/indexing.rs`) reads or writes one element with one
  index per axis; index-array selection is `array_index`. Exercised by the
  `slice` anchor doctest in src/docs/basic_indexing.md.
- **tag:** intentional
- **status:** open

Rust's `Index` trait takes a single index value, so the operator form is
scalar access (`len(index) == ndim`), while NumPy overloads scalar access and
array selection in the same bracket position. Documented inline on the `slice`
anchor (src/docs/basic_indexing.md).

## Sort/argsort decline complex dtypes

- **numpy:** `np.sort` / `np.argsort` accept complex arrays; NumPy orders them
  lexicographically (real part first, then imaginary), NaN components last
  (`_core/tests/test_multiarray.py::TestMethods::test_sort_complex`).
- **rstsr:** `rt::sort` / `rt::argsort` raise `UnImplemented` for `Complex<f32>` /
  `Complex<f64>` (tensor-layer gate `decline_complex_sort`); the comparator
  variants `sort_custom`/`argsort_custom` remain available and reach the same
  order through the closure `|a, b| a.ext_total_cmp(b)` (`ExtSortCmp` of
  `rstsr-dtype-traits`). With `descending = true` the custom wrappers reverse the
  comparator, so NaN-bearing values then come first, unlike the built-in sort.
- **tag:** intentional
- **status:** open

The Python array-API standard restricts sort/argsort to real-valued data types
("Should have a real-valued data type"), so the decline is spec-aligned; the
comparator is implemented in `rstsr-dtype-traits/src/ext_sort_cmp.rs` should a
complex surface ever be wanted.

## `np.sort` `kind=` stability knob absent

- **numpy:** `np.sort(x, kind='stable'|'quicksort'|'heapsort'|'mergesort')` selects
  the algorithm; `stable=` maps onto it.
- **rstsr:** `SortArgs.stable` defaults to `true` and is accepted but ignored: the
  kernels are always stable, and `stable = false` does not select an unstable
  algorithm (documented on `SortArgs`). NumPy's default `stable=None` gives no
  stability guarantee, so rstsr is at least as stable as NumPy's default.
- **tag:** intentional
- **status:** open

Single-algorithm implementation; a selection knob is a registered follow-up.

## `diff` `prepend`/`append` must match shape (no scalar expansion)

- **numpy:** a scalar `prepend`/`append` is expanded to length 1 along `axis`
  and to `x`'s shape on the other axes
  (`np.diff(np.arange(4).reshape(2, 2), axis=1, prepend=0)` → `[[0, 1], [2, 1]]`);
  otherwise the shape must match `x` except along `axis`.
- **rstsr:** `rt::diff` takes `Option<&TensorAny>`, so both sides must be
  tensors on the same device with the same `ndim` and the same shape as `x`
  outside `axis`. Callers must materialize a length-1 tensor explicitly
  (`x.full(1)`-style) to reach the scalar case.
- **tag:** intentional
- **status:** open

Typed `&TensorAny` signature keeps the device/dtype consistent; scalar
expansion is not performed (the array-api standard takes arrays for
`prepend`/`append` and NumPy expands scalars). `bool` input is also N/A:
`rt::diff` requires `T: Sub<Output = T>`, and Rust's `bool` has no `Sub` (NumPy
diffs bool arrays as XOR).

Two further `diff` differences: `n = 0` still validates `axis` and concatenates
the sides in rstsr, while NumPy returns its input unchanged; and `axis` is a
required argument where `None` (or `()`) selects the last axis, while NumPy
rejects `axis=None`.

## `unique_*` value order and NaN handling vs NumPy

- **numpy:** `np.unique` returns values in ascending (sorted) order and collapses
  NaNs into a single trailing entry. The array-api aliases (`np.unique_values`,
  `np.unique_counts`, `np.unique_inverse`, `np.unique_all`) pass
  `equal_nan=False` — so NaNs stay distinct — and, since NumPy 2.3, do not
  guarantee any order.
- **rstsr:** `rt::unique_values`/`unique_counts`/`unique_inverse`/`unique_all`
  return ascending order for orderable scalar dtypes (bool, the ten integer
  types through 64 bits plus CPU-only `i128`/`u128`, real floats; half/bfloat16
  on `DeviceCpuSerial` and CUDA/HIP — the `ExtSortCmp` fast path), and
  **first-occurrence order** over the device-default-order visit sequence for
  complex. NaNs are kept as **distinct entries**. CUDA/HIP support the 17
  `CudaSortCmp` dtypes (bool, the ten integer types through 64 bits, `f32`/`f64`,
  `f16`/`bf16`, and `c32`/`c64`); CPU devices additionally cover custom `PartialEq`
  types, which are compile-time absent on CUDA/HIP.
- **tag:** intentional
- **status:** open

rstsr targets the array-api aliases: distinct NaNs is parity with them
(`equal_nan=False`; `np.unique_all([nan, 1, nan])` → values `[1., nan, nan]`,
counts `[1, 1, 1]`), and diffs from `np.unique`'s collapsing. Ascending order
matches `np.unique` (and the pre-2.3 aliases); the naive (general-bound
`Clone + PartialEq`) algorithm cannot order complex values without the
`ExtSortCmp` total order, so first-occurrence order stands for them on both CPU
and CUDA/HIP; CUDA/HIP implements it with a prepass, second argsort, rank build
and direct final emit, matching the CPU first-occurrence sequence (substituting a
sorted path for complex is a registered follow-up). `DeviceCpuSerial` and
CUDA/HIP return ascending half/bfloat16 values, while every other CPU device
(`DeviceFaer` and the CPU BLAS device crates) currently returns first-occurrence order for
half/bfloat16; this
pre-existing CPU divergence is not changed here; half/bf16 coverage is device-only
in `entry_develop` (no shared-row half cells). On CUDA/HIP, a nonempty call reads back
one bounded count block and blocks once to validate the unique count (backend
behavior; `n == 0` does no
such work); this is not zero-sync or zero-transfer. NaN collapse and signed-zero
normalization are unchanged. Signed zeros merge into the single shared zero slot,
which keeps the first-seen encoding in all paths (also NumPy's behavior:
`np.unique([-0., 1., 0.])` → `[-0., 1.]`).

## Array indexing: nested index tuples are not a spelling

- **numpy:** a nested tuple of index arrays inside a key, such as
  `x[1:3, ([0, 1, 2], [0, 2, 1])]`, is read as one multi-dimensional index array.
- **rstsr:** entry_row_cpu::core_func::indexing::test_array_index (numpy_array_index + custom_array_index)
- **tag:** intentional
- **status:** open

`rt::array_index` implements NumPy's *vectorized indexing* for flat keys
(`x[1:3, [0, 1, 2], [0, 2, 1]]`) including the placement rule for the broadcast dimensions
and boolean masks: a mask is lowered to its `nonzero` coordinates, so it consumes one axis
per mask axis (they must match the indexed axes exactly — a zero-size mask axis is allowed,
NumPy-style) and contributes one `(count,)` dimension. A nested tuple of index arrays is not a
spelling RSTSR accepts: a nested tuple does not convert into an indexer, so it is a compile-time
type error, not a runtime `UnImplemented`. NumPy instead reads such a nested tuple as one
multi-dimensional index array (observed with NumPy 2.5.4; the pinned source is v2.5.2). In the
Python layer a lone boolean
array still routes to whole-tensor mask indexing (`rt::mask_select`, i.e. `x[mask]`); a
boolean mask mixed into a Python key rides the same `rt::array_index` path (the faer-py shim
exposes it since 2026-10-09). Advanced key assignment (`x[idx] = value`) is implemented by
[`rt::array_index_assign`]; the duplicate-index and column-major divergences of its write order
are registered separately (see "Array-indexing assignment: write order"). The index
argument is a dedicated argument type ([`ArrayIndexArgs`]) rather than
`AxesIndex<ArrayIndexer<B>>`, because the latter's conversions cannot be implemented outside
`rstsr-common` (the orphan rule); the `AxesIndex` form is still accepted through `TryFrom`.

## Array-indexing assignment: write order

- **numpy:** when an index selects the same element more than once
  (`a[[3, 3, 3]] = [1, 2, 3]`), the value written last wins; the NumPy manual gives no
  guarantee about the iteration order of an advanced assignment, and the observed order is
  C (row-major).
- **rstsr:** entry_row_cpu::core_func::indexing::test_array_index_assign and
  entry_row_cpu::core_func::indexing::test_index_put_mask_assign
- **tag:** col-major-transfer
- **status:** open

`rt::array_index_assign` overwrites the selected elements in place. When an element is selected by
more than one index entry, the value written last wins, and the entries are visited in the device
default order: the last write in the traversal of the broadcast index block. Under `RowMajor`
this is the C-order last-write-wins that NumPy exhibits, while under `ColMajor` it is a
**different winner** (the visit order is the device's, registered under `col-major-transfer`).
NumPy documents no guarantee for this order, so the RowMajor match is an observation, not a
contract. The
last write wins is part of the operator semantics, not an implementation detail: the serial CPU
devices execute the scatter in visit order, and a parallel implementation must preserve the same
winner for duplicate destinations. The derived setters `index_put` and array-valued `mask_assign`
follow the same rule; `put_along_axis` is registered separately below (its duplicate winner is the
last occurrence along the indexed axis, independent of order). For `index_put`, a value accepted
under both orders writes the same selection slices and the same values (the last occurrence in
`indices` wins under either device order); broadcast acceptance is order-specific under the strict
array-valued shape rule, so `index_put` is not unconditionally order-independent.

For **array-valued indexing** (an indexer containing at least one array indexer or boolean mask),
the value broadcasts against the selection shape and, after broadcasting, must equal it; a
broadcast that would enlarge the selection is rejected before any element is written. An empty
array-valued selection accepts any value broadcastable to it and writes nothing. **Basic
indexers** (integers, slices/ranges, `NewAxis`, with no array indexer) route to ordinary slice
assignment through `assign_f`, which is destination-bound: rank-adding extent-1 source axes at
the order's alignment frontier are ignored (leading axes under `RowMajor`; trailing axes under
`ColMajor`), and the broadcast result must equal the destination slice shape; extra axes or
enlargement are rejected before writing (see "Assignment broadcast: RowMajor leading-unit strip,
ColMajor opposite-end mirror, residual differences"). Under `ColMajor` the array-valued broadcast
aligns from the first axis, so which values satisfy the rule can differ from row-major
(order-specific broadcasting). An array-valued `mask_assign` with a mask of rank two or more also
carries the mask's `nonzero` visit order on its count axis, so its value mapping can differ under
`ColMajor`; the both-order tests cover 2-D broadcast duplicate winners and the `mask_assign` value
mapping.

The array-valued rule matches NumPy for same-rank and lower-rank sources, but not for rank-adding
unit sources: NumPy also strips leading unit source axes for fancy assignment (for example
`a[[0, 1]] = ones((1, 2, 3))` is accepted), whereas RSTSR's array-valued path keeps strict
post-broadcast equality without frontier stripping (pre-existing, out of scope here).

## Assignment broadcast: RowMajor leading-unit strip, ColMajor opposite-end mirror, residual differences

- **numpy:** `numpy/_core/src/multiarray/array_assign_array.c:403-415` (v2.5.1 checkout; repo parity
  pins v2.5.2; end-to-end wheel probes on NumPy 2.5.4)
- **rstsr:** entry_row_cpu::core_func::operators::test_assignment::custom_assignment (shared
  `test_assignment` row; also in the CUDA/HIP rows);
  entry_row_cpu::core_func::indexing::test_array_index_assign::custom_array_index_assign::test_basic_*
  (also in the CUDA/HIP rows); entry_row_cpu::core_func::linalg::test_tensordot::custom_tensordot::test_zero_dimensional_empty_sum
- **tag:** intentional
- **status:** open

The ColMajor acceptance is the assignment-side mirror of the `col-major-transfer`-class
extension registered under "ColMajor broadcast applies from the left (rstsr extension)".

Whole-tensor assignment (`assign` / `assign_f`, slice assignment, and basic-indexer
`array_index_assign`) is **destination-bound**. The destination is never resized, reinterpreted,
or copied; its shape, strides, offset, and storage are unchanged. Before broadcasting, rank-adding
extent-1 source axes at the alignment frontier are ignored:

- **RowMajor:** strip leading unit source axes while the source has more axes than the destination
  (NumPy's "special case for backwards compatibility", `array_assign_array.c:403-415`).
- **ColMajor:** strip trailing unit source axes instead, the opposite-end mirror required by
  RSTSR's established first-axis broadcast alignment.

The remaining source is then broadcast, and the broadcast result must have exactly the
destination shape; otherwise the call fails with `InvalidLayout` before any element is written.
This rejects destination enlargement (including the former aliasing where the old expanded write
layout had stride-0 axes, such as `[2, 1] <- [2, 2]` and `[2, 1] <- [2]` under `RowMajor`), a
source whose post-trim result is still larger or not equal, and any stride-0 destination. A
stride-0 source view is valid; no temporary destination buffer or data copy is allocated, and the
source metadata normalization is `O(rank)`.

Under `RowMajor`, an end-to-end `rstsr-faer-py` wheel run against NumPy 2.5.4 matched NumPy's
`a[...] = ones(src)` acceptance and written values with **0 mismatches** across all 93,025 shape
pairs with rank <= 4, dimensions in `{0, 1, 2, 3}`, and product <= 12 (owned contiguous
destinations). A basic-selection matrix over `(2, 3)`, `(3, 2)`, and `(2, 3, 4)` parents matched
NumPy in 7,930 cases with 0 mismatches and 8 expected scalar-element residuals (residual written
values also match). Examples: `(2, 3) <- (1, 2, 3)` and `(1, 1, 2, 3)` (leading units stripped),
`(2, 3) <- (1, 2, 1)` (stripped to `(2, 1)` then broadcast), `(0, 2) <- (1, 0, 2)`, and
`(2, 0) <- (1, 2, 1)` are accepted; `(2, 3) <- (2, 3, 1)` fails broadcasting (NumPy also rejects
trailing units); `(1, 3) <- (1, 2, 3)` is rejected descriptively after stripping to `(2, 3)`;
static-rank destinations such as `Ix2`/`Ix1`/`Ix0` now succeed for these normalized sources.

Under `ColMajor`, the mirror accepts `(2, 3) <- (2, 3, 1)` and `(2, 3) <- (2, 3, 1, 1)`,
`(3, 2) <- (3, 2, 1, 1)`, `(3) <- (3, 1, 1)`, and `(2, 0) <- (2, 1, 1)`; it rejects
`(2, 3) <- (1, 2, 3)`, `(2, 3) <- (1, 1, 2, 3)`, `(2, 3) <- (1, 2, 1)`, and `(3) <- (1, 3)`.
Those trailing-unit cases are rejected under `RowMajor`, while the RowMajor-only leading-unit
cases above are rejected under `ColMajor`. ColMajor also accepts lower-rank sources aligned from
the first axis, including `(2, 3) <- (2)` and `(2, 1) <- (2)`; NumPy rejects both. NumPy has no
order parameter and rejects all trailing-unit sources; the ColMajor side is an RSTSR order
extension, registered together with the general left-alignment rule.

Residual differences:

1. **ColMajor alignment extension:** which rank-adding unit sources are accepted is order-specific
   (see the examples above and the existing "ColMajor broadcast applies from the left" entry).
   ColMajor also accepts lower-rank sources aligned from the first axis, for example
   `(2, 3) <- (2)` and `(2, 1) <- (2)`, which NumPy rejects.
2. **0-d and scalar-element residual:** NumPy's whole-array selections `a[...]` (and `a[()]` on a
   positive-rank array) accept all-unit RHS shapes such as `(1,)`, `(1, 1)`, and `(1, 1, 1)`. In
   contrast, a 0-d `z[()]` or scalar-element `a[0, 0]` rejects **any** non-0-d RHS (including
   all-unit shapes and non-unit shapes such as `(2,)` or `(1, 2)`), raising `ValueError: setting
   an array element with a sequence`. RSTSR routes `...`, `()`, and integer element selections to
   the same 0-d assignment view, so the normalized rule accepts an all-unit RHS for all of them
   (for example `z[()] <- [1]`, `(0, 0) <- [1]`, and `[] <- [1, 1]`). This is intentional:
   special-casing by key would complicate the basic path and make 0-d tensors inconsistent with
   the 0-d `fill_zeros` source.
3. **Array-valued assignment and derived setters remain strict:** NumPy strips leading units for
   fancy assignment too (`a[[0, 1]] = ones((1, 2, 3))` is accepted), while RSTSR's array-valued
   `array_index_assign`, `index_put`, `mask_assign`, and `put_along_axis` keep strict
   post-broadcast equality without frontier stripping. This is pre-existing and out of scope;
   the write-order paragraph above qualifies the earlier "matches NumPy" wording.
4. **Array API deviation:** the Array API standard forbids shape-changing in-place operations.
   RSTSR deliberately accepts, under `RowMajor`, a rank-adding unit RHS such as `x[1, ...] =
   ones((1, 3, 4))` for a `(3, 4)` selection, matching NumPy rather than the standard's example.
   The conformance suite's setitem tests use exact-shape or scalar/0-d values, so they remain
   green.

**Note on `fill_zeros` (not a difference):** 0-d empty-sum zerofill matches NumPy (both produce
0-d `0.0`) and relies on the accepted `[] <- [1]` normalization; production `fill_zeros` code is
unchanged. The shared CPU sentinel `test_zero_dimensional_empty_sum` pins this; no device-specific
0-d `fill_zeros` runtime test was added (device coverage of `[] <- [1]` comes through `assign_f`
in the assignment rows).

## `put_along_axis` requires indices to match the tensor outside `axis`

- **numpy:** `numpy.put_along_axis` docs: indices dimensions `Ni`/`Nk` may be 1 to broadcast against `arr`.
- **rstsr:** entry_row_cpu::core_func::indexing::test_put_along_axis and
  entry_row_cuda::core_func::indexing::test_put_along_axis (direct suite: `entry_develop` `put_along_axis_direct_*`)
- **tag:** intentional
- **status:** open

`rt::put_along_axis` requires `indices.shape()` to equal `tensor.shape()` on every axis other than
`axis` exactly; size-1 `indices` dimensions outside `axis` are rejected rather than broadcast
against the destination. Values are broadcast to the indices shape and must then match it exactly.
Because rest lines are exact, duplicates can occur only along the indexed axis within one rest
line; the write order along that axis is ascending under both device default orders, so the last
occurrence along the axis wins in both orders (matching NumPy's last-along-axis winner under
row-major iteration, and independent of the device order). The destination must not be a
broadcasted view. NumPy 2.4.6 probes agree on RSTSR's strict values rule: values shapes `(2, 2)`
and `(2, 0)` against indices `(2, 1)` are errors while `(2, 1)`, `(1,)` and `()` are accepted. The
remaining value-side difference is the order-specific lower-rank alignment registered below.

## `axis=None` means the last axis in the along-axis pair, not NumPy's flatten

- **numpy:** `numpy.take_along_axis(arr, indices, axis=None)` and
  `numpy.put_along_axis(arr, indices, values, axis=None)` flatten `arr` and require
  one-dimensional indices (`numpy/lib/_shape_base_impl.py`).
- **rstsr:** `rt::take_along_axis` / `rt::put_along_axis` (`rstsr-core/src/tensor/adv_indexing.rs`);
  `doc_draft::indexing::doc_take_along_axis` and `doc_put_along_axis` cover the `None` form.
- **tag:** intentional
- **status:** open

The `axis` argument of both along-axis functions is `impl TryInto<AxisIndex<isize>>`: an integer
(negative values count from the back) or `None` / `()`, and both `None` and `()` select the **last
axis**. NumPy uses `axis=None` to flatten the input instead. `numpy_coverage.csv` records the
`take_along_axis` `axis=None` case as not applicable; this entry registers the difference.
Observed with NumPy 2.5.4; the pinned source is v2.5.2.

## `take` requires an axis and one-dimensional host indices

- **numpy:** `numpy.take(a, indices, axis=None, out=None, mode='raise')` flattens when
  `axis=None`, accepts n-dimensional `indices` (which expand the result shape), and supports
  `mode` and `out` (`numpy/_core/fromnumeric.py`).
- **rstsr:** `rt::take(&tensor, indices, axis)` (`rstsr-core/src/tensor/adv_indexing.rs`);
  `doc_draft::indexing::doc_take`.
- **tag:** intentional
- **status:** open

`axis` is mandatory in RSTSR (there is no flattened whole-tensor form), `indices` is a
one-dimensional host list or a single integer (so the result only grows along `axis`), and
`mode` / `out` are not supported. Observed with NumPy 2.5.4; the pinned source is v2.5.2.

## Empty selections: RSTSR resolves or skips index entries deterministically

- **numpy:** for an empty advanced-index result, the manual states that out-of-bounds index
  entries are undefined behavior (`numpy` user guide, "Assigning values to indexed arrays");
  `np.take_along_axis(np.zeros((0, 3)), [[5, 0]], axis=1)` returns an empty array.
- **rstsr:** `rt::take_along_axis` validates every index entry before returning an empty result
  (`rstsr-core/src/tensor/adv_indexing.rs`); `rt::array_index` never resolves the entries of an
  empty index array, so an out-of-range entry inside an empty selection is accepted.
- **tag:** intentional
- **status:** open

Both behaviors are deterministic refinements of NumPy's undefined case: the along-axis gather
validates first (an out-of-range entry is an error even when the output is empty), while the
array-indexing gather skips resolution entirely for an empty broadcast block. Observed with
NumPy 2.5.4; the pinned source is v2.5.2.

## `put_along_axis`: lower-rank values align by device order

- **numpy:** `numpy.put_along_axis` broadcasts `values` to the indices shape in C order (trailing alignment).
- **rstsr:** entry_row_cpu::core_func::indexing::test_put_along_axis::custom_scatter::test_both_orders_values_broadcast
  and `test_empty_selection_values_and_order_alignment` (also in the CUDA/HIP rows);
  CUDA/HIP direct `put_along_axis_direct_layouts_and_duplicates`
- **tag:** col-major-transfer
- **status:** open

Under `RowMajor`, lower-rank `values` align from the trailing axis and match NumPy. Under
`ColMajor`, they align from the leading axis, so the same call can write different positions (and
some lower-rank shapes accepted under one order are rejected under the other; for an empty
selection of indices shape `[2, 0]`, values of shape `[2]` are accepted only under `ColMajor`).
Equal-rank values behave identically in both orders.

## Array indexing: no zero-dimensional boolean indexers

- **numpy:** a zero-dimensional boolean adds a `{0, 1}`-sized block without consuming an axis.
- **rstsr:** entry_row_cpu::core_func::indexing::test_array_index::custom_array_index and
  entry_row_cpu::core_func::indexing::test_mask_select::custom_mask_select
- **tag:** intentional
- **status:** wontfix

A zero-dimensional boolean is declined in `rt::array_index` (`UnImplemented`): it would add a
`{0, 1}`-sized block without consuming an axis, which the index-array lowering cannot express.
This is a permanent decision rather than a follow-up; a lone boolean array in the Python layer
is unaffected (it routes to `rt::mask_select`).

The whole-tensor mask ops are different: `rt::mask_fill` and `rt::mask_select` accept a 0-d
boolean mask (it always adds a count axis of length 0 or 1, selecting all or nothing), while
array-valued `rt::mask_assign` declines it like `rt::array_index`.

## Gathering results follow the device order when flattened

- **numpy:** a gathered result is C-ordered, so its flattened sequence (`tolist()`, `ravel()`,
  iteration) is the row-major one — for `x[mask]` (`np.nonzero` order) and for
  `x[int_array, ..]` alike.
- **rstsr:** `entry_row_cpu::core_func::indexing::test_array_index::device_order` —
  `test_array_index_order_arrangement` (the displaced-run placement flip, the
  arrangement of a multi-dimensional result — identical for 1-D results — with
  the row-major/column-major flattenings checked against NumPy's `ravel()` /
  `ravel(order='F')`), `test_array_index_order_invariance` (the shapes and
  values of together runs) and `test_boolean_mask_orders` (the same for boolean
  masks, plus the count-axis `nonzero` sequence of a rank-2 mask), plus
  `core_func::indexing::test_mask_select::device_order` (the mask visit order
  and canonical block placement of `mask_select`), and
  [`mask_select`]'s Row/Column Major Notice for the mask side
- **tag:** col-major-transfer
- **status:** open

`rt::array_index` follows NumPy exactly under the row-major default order (the placement rule and
the trailing-aligned broadcast of the index arrays included). Under a `ColMajor` device the
placement rule is measured in the device's access order: a run of advanced indexers that other
indexers *displace* is placed at the back of the result instead of the front (the broadcast block
keeps its contiguity role, the most-strided axis), so the *placement* differs from NumPy's there
(the shape vector can still coincide when the moved block and the axes it moves past have equal
extents, but the logical positions of the values differ),
while a run that stays together keeps its shape and only the arrangement differs (the output is
allocated with `new_contig(order)` like every other op, so its flattened visit order is
column-major where NumPy's is row-major). A boolean mask in a key is lowered to its `nonzero`
coordinates, so a mask of rank two or more also carries the device's `nonzero` sequence on its
count dimension: under `ColMajor` it gathers the same positions in a different order, a value
difference and not merely an arrangement one. `rt::mask_select` goes one step further: its selection
*sequence* is the mask visit order, which follows the device default order by design (its
Row/Column Major Notice), so there the element order itself — not merely the memory arrangement —
is device-dependent, and a 1-D result carries the device sequence. Its result is allocated
contiguously in the device default order, with the block selected by the `j`-th true mask entry at
logical `out[j, ...]`; under `ColMajor` the count axis is the fastest, so the selected trailing
blocks are interleaved in memory rather than adjacent. All of these follow NumPy exactly under the
row-major default order, which is the order the library is held to (the column-major device-order
convention of
[`order_semantics`](https://github.com/RESTGroup/rstsr/blob/main/rstsr-core/src/docs/order_semantics.md)
is the registered transfer this entry tracks).


## `clip` takes an `(lo, hi)` group with `None` for an absent bound

- **numpy:** `numpy.clip(a, a_min, a_max)`; an absent bound is `None` in
  either position (`np.clip(a, 3)`, `np.clip(a, max=4)`).
- **rstsr:** `rt::clip(&a, (lo, hi))` / `a.clip((lo, hi))` - a single argument
  group whose `lo`/`hi` are each a scalar, a tensor (broadcast), or the `None`
  wildcard. With both bounds absent, the result is a copy of `a`, which the
  array-api standard and NumPy 2.1 and later also specify (only the legacy C
  entry point `PyArray_Clip` raises for two NULL bounds).
- **tag:** intentional
- **status:** open

The `None` wildcard borrows the tensor's own element type, so
`rt::clip(&x_f32, (0.0_f32, None))` stays `float32`, while a differently-typed
scalar bound still promotes (see *Scalar arguments promote like tensors*). NumPy's
in-place `out=` / `casting=` variants are not provided (rstsr clip is
out-of-place only).


## `tensordot`'s bare axes collection means "same axes", not NumPy's pair

- **numpy:** `_core/tests/test_numeric.py::TestTensordot` - `np.tensordot(a, b, [0, 1])`
  treats a 2-element `axes` as the *pair* `(0, 1)` (contract `a` axis 0 with `b` axis 1),
  identical to `axes=(0, 1)`.
- **rstsr:** `rt::tensordot(&a, &b, [0, 1])` / `vec![0, 1]` is the `AxesPairIndex`
  same-axes shorthand - contract `a` axes {0, 1} with `b` axes {0, 1}. For NumPy's pair
  meaning use the explicit tuple `(0, 1)`. The array-API-valid forms (`int`, `(seq, seq)`)
  are unaffected; this only touches the bare-collection spelling.
- **tag:** intentional
- **status:** open

`axes = None` / `()` is accepted as the array-API default `2` (Rust has no default
arguments); NumPy raises on `None`. This is a Rust-callers' convenience, not a behavioral
divergence for the Python surface.

## `outer` follows `np.linalg.outer` (1-D only), not `np.outer` (flattens)

- **numpy:** `linalg/tests/test_linalg.py::TestOuter` (L1960) for the 1-D contract;
  `_core/numeric.py::outer` (L906) for the top-level function.
- **rstsr:** core_func::linalg::test_outer::numpy_outer::test_outer
- **tag:** intentional
- **status:** open

`rt::outer` implements the array-API `linalg.outer` contract: both operands must be
one-dimensional and a non-vector operand is rejected (`InvalidValue` here, `ValueError`
in NumPy) — byte-for-byte the behaviour that `np.linalg.outer` and its `TestOuter`
check. The top-level `np.outer` instead flattens any input, so calling `np.outer` with
a 2-D argument succeeds there and fails here. rstsr does not offer the flattening form;
`reshape(-1)` first if that is what is wanted.

## `trace` default axes follow the device default order

- **numpy:** `numpy.trace` (always `axis1=0, axis2=1` by default; NumPy is row-major only).
- **rstsr:** core_func::linalg::test_trace::custom_trace::test_trace_stack;
  `tensor::linalg::trace::test::test_trace_follows_device_default_order`
- **tag:** intentional
- **status:** open

`rt::trace`'s **default axes** depend on the device default order: the last two under `RowMajor`
(which matches the array-API `linalg.trace` contract that the conformance suite checks over
stacks) and the first two under `ColMajor` (which matches NumPy). For a two-dimensional input the
two conventions coincide, so NumPy's `TestNonarrayArgs::test_trace` transfers unchanged under
either order; for a stacked input `rt::trace(&a, ())` collapses the last two axes on a row-major
device and the first two on a column-major one. Pass an explicit `(offset, axis1, axis2)` to pin
the axes regardless of order — that form is order-independent.

## `cross` takes one shared axis, not per-operand axes

- **numpy:** `_core/tests/test_numeric.py::TestCross::test_broadcasting_shapes` (L3995)
- **rstsr:** core_func::linalg::test_cross::numpy_cross::test_broadcasting_shapes
- **tag:** intentional
- **status:** open

NumPy's `np.cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None)` takes a **separate** axis for
each operand and for the result, so `np.cross(u, v, axisb=0)` may compute over `u`'s last axis
and `v`'s first axis at once. `rt::cross` follows the array-API `linalg.cross(x1, x2, axis=-1)`
contract instead: **one shared `axis`** (size 3 in both operands, counted from the back when
negative). Under a `ColMajor` device the *broadcasting* of unequal-rank operands follows rstsr's
leading-axis convention rather than NumPy's trailing one, so which axes broadcast (and therefore
whether the shared axis exists at all) differs from NumPy there; for equal-rank operands the two
orders agree. The cases of `TestCross::test_broadcasting_shapes` whose operand axes agree transfer
unchanged; the mixed-axis cases are not expressible and are not transferred. `np.cross` does not
conjugate either operand for complex input, and neither does `rt::cross`.

## `matmul` matrix axes follow the device default order

- **numpy:** `numpy.matmul` (always contracts the last two axes; NumPy is row-major only).
- **rstsr:** `tensor::linalg::matmul::test::test_matmul_follows_device_default_order`
- **tag:** col-major-transfer
- **status:** open

For an operand stack, `rt::matmul` picks the two contracted axes from the device default order:
the **last two** under `RowMajor` (matching NumPy and the array-API `matmul` contract) and the
**first two** under `ColMajor` (the Fortran/Julia convention). The batch axes are the remaining
ones, so the same call on the same logical data can contract different axes and produce a
different result on a column-major device. NumPy parity tests therefore pin
`device.set_default_order(RowMajor)` first. This mirrors `trace`, whose default axes are also
device-default-order dependent (next section). For two-dimensional operands the two conventions
coincide (`rt::matmul` is order-independent for matrices, as its docstring states); only stacked
inputs with more than two axes are affected.


## `astype` has no `copy` / `order` / `casting` / `subok` arguments

- **numpy:** `_core/tests/test_numeric.py::TestAsType::test_astype` (L4258), `_core/tests/test_api.py::test_astype_copyflag` (L653)
- **rstsr:** core_func::dtype::test_astype (`numpy_astype` cases)
- **tag:** intentional
- **status:** open

rstsr's `astype` always returns a `TensorCow`: a view when the target dtype equals the
input dtype (NumPy `copy=False`), otherwise a newly allocated dense copy in the input's
memory order (NumPy `order='K'`). There is no `copy`, `order`, `casting` or `subok`
argument (NumPy), nor a `copy` or `device` keyword (Array API); an explicit copy is
`tensor.astype::<T>().into_owned()`. The cast is element-wise
`DTypeCastAPI::into_cast`, so float-to-int follows Rust's saturating `as` semantics
(NumPy leaves out-of-range float-to-int casts undefined under `casting='unsafe'`; the
Array API also declares them implementation-defined).

## complex-to-real `astype` is unavailable

- **numpy:** `_core/tests/test_numeric.py::TestAsType::test_astype` (L4258)
- **rstsr:** core_func::dtype::test_astype
- **tag:** intentional
- **status:** open

`DTypeCastAPI` implements every real/bool/complex pair except complex-to-real, so
`astype` from a complex tensor to a real dtype does not compile. NumPy allows it,
discarding the imaginary part with a warning; the Array API explicitly forbids it, and
the intended explicit form is `mapv` with `real` or `imag`.

## `vecdot` free axes align by the device default order

- **numpy:** `numpy.vecdot` (always aligns the non-contracted axes from the last
  axis; NumPy is row-major only).
- **rstsr:** doc_draft::linalg::test_vecdot::doc_vecdot::test_doc_rank_differing_order
- **tag:** col-major-transfer
- **status:** open

`rt::vecdot` / `rt::ext_vecdot` broadcast the non-contracted axes like every
broadcasting operation: from the last axis under `RowMajor` (NumPy and the
array-API contract) and from the first axis under `ColMajor`. For operands whose
free parts differ in rank the conventions disagree: `vecdot(&a, &b, (1, 2))` with
`a: [3, 4]`, `b: [2, 3, 4]` gives shape `[2, 3]` on a row-major device and raises
`InvalidLayout` (3 vs 2) on a column-major one. For equal free ranks the values
coincide and only the result layout follows the order. Same class as the
`matmul` and `trace` entries.

## `nonzero` coordinate sequence follows the device default order

- **numpy:** `np.nonzero` always returns coordinates in the row-major (C-order)
  visit sequence of the flattened input.
- **rstsr:** `rt::nonzero` follows the device default order: the row-major
  sequence under `RowMajor` (NumPy parity) and the column-major sequence under
  `ColMajor`. The return container is a `Vec` of `usize` tensors, while NumPy
  returns a tuple of `intp` arrays.
- **tag:** col-major-transfer
- **status:** open

Tests: `core_func/searching/test_nonzero.rs` (`test_visit_order_col_major`,
`test_visit_order_both_orders_3d`, `test_nonzero_row_major_order`); doc twin
`doc_draft/sorting/test_nonzero.rs`.

## `searchsorted` takes a host `sorter` and one dtype

- **numpy:** `np.searchsorted(a, v, side, sorter)` accepts array-like operands
  with dtype promotion, an array-like `sorter`, and returns `intp` positions; a
  scalar `v` returns a scalar.
- **rstsr:** `rt::searchsorted` takes two tensors of the same element type and
  device (no promotion), a host `Vec<usize>` `sorter` (not a tensor), and
  returns a `usize` tensor whose shape equals the shape of `x2`; a 0-D `x2`
  gives a 0-D tensor. A scalar must be wrapped with `asarray`.
- **tag:** intentional
- **status:** open

The typed tensor signature keeps dtype and device consistent; the sorter is
host data because the device route uploads it once before the launch.

## `allclose` refuses a zero-size input

- **numpy:** `np.allclose` returns `True` for two empty arrays (and for any
  pair with a zero extent).
- **rstsr:** `rt::allclose` raises `InvalidValue` ("zero-size array is not
  supported for allclose") when either operand has a zero extent, on the CPU
  serial device, the rayon-backed devices, and CUDA/HIP alike.
- **tag:** intentional
- **status:** open

The reduction kernel has no defined pairing for an empty input, so the call is
refused instead of returning a vacuous truth value.

## `allclose` non-finite pairs follow the tolerance formula

- **numpy:** `np.allclose` treats `inf` against `inf` as close and never pairs a
  finite value with an infinity.
- **rstsr:** `rt::allclose` evaluates `|a - b| <= atol + rtol * |b|` without a
  finiteness guard, so an `inf`/`inf` pair is not close, while a finite value
  against an infinity can be close when `rtol * |b|` is infinite.
- **tag:** intentional
- **status:** open

The formula is applied as written; whether a finiteness guard should be added
is a runtime question for maintainer triage, not a documentation change.

## `var`/`std` give NaN when `correction` reaches the element count

- **numpy:** `np.var(x, ddof=len(x))` returns `inf` with a `RuntimeWarning`.
- **rstsr:** `rt::var_with_args` / `rt::std_with_args` return NaN when
  `M - correction <= 0`.
- **tag:** intentional
- **status:** open

The rescale factor `M / (M - correction)` is folded in `f64` and produces a
non-finite value that propagates as NaN.

## `cumulative_sum`/`cumulative_prod` reject a 0-D input

- **numpy:** `np.cumsum(np.array(1))` returns a one-element 1-D array.
- **rstsr:** `rt::cumulative_sum` / `rt::cumulative_prod` raise for a
  zero-dimensional input, and for an n-D input without an explicit axis.
- **tag:** intentional
- **status:** open

The scan axis must exist; the n-D `axis=None` case is already recorded above.

## `div` keeps the integer dtype for integer operands

- **numpy:** `numpy.divide` / `numpy.true_divide` promotes integer and boolean operands to
  floating point: `PyUFunc_TrueDivisionTypeResolver`
  (`numpy/_core/src/umath/ufunc_type_resolution.c:1444-1464`) routes integer and boolean pairs to
  `default_truediv_type_tup`, which `numpy/_core/src/multiarray/npy_static_data.c:174-181` builds
  as `(float64, float64, float64)`; `numpy/_core/code_generators/generate_umath.py:419-428`
  registers only floating and complex loops.
- **rstsr:** `rt::div` and `/` are same-dtype maps that keep the operands' dtype, so integer
  operands divide as integers and truncate toward zero, for example a tensor `[7, -7]` divided
  by `[2, 2]` gives `[3, -3]`; mixed dtypes use `ext_div`, and boolean tensors are rejected. Source:
  `rstsr-core/src/tensor/operators/op_binary_arithmetic.rs` `div`;
  `rstsr-core/src/device_cpu_serial/operators/op_ternary_arithmetic.rs` `OpDivAPI`.
- **tag:** intentional
- **status:** open

rstsr's binary operators do not promote, and same-dtype integer division stays in the integer
dtype, whereas NumPy's `divide` computes true division and returns floating point. The Array API
`divide` requires a floating-point result when it accepts integer operands and allows an
implementation to raise instead
(`src/array_api_stubs/_2024_12/elementwise_functions.py:1080-1110`), so an integer result is not
conforming there either. Cast with `astype` before `div` when a floating-point quotient is
intended.

## `floor_divide` panics on CPU integer zero divisors and signed `MIN / -1`

- **numpy:** integer `numpy.floor_divide` uses `floor_div_@TYPE@`
  (`numpy/_core/src/umath/loops_arithmetic.dispatch.c.src:346-368`, selected by
  `numpy/_core/code_generators/generate_umath.py:405-417`): a zero divisor returns `0` and raises
  the divide-by-zero warning, and signed `MIN / -1` returns the type minimum and raises the
  overflow warning.
- **rstsr:** `rt::floor_divide` on the CPU reference devices computes integers through
  `num::Integer::div_floor`, which panics for a zero divisor and for signed `MIN / -1` in debug and
  release builds; `floor_divide_f` does not catch these panics. CUDA and HIP instead return `0`
  for a zero divisor and the dividend for signed `MIN / -1`. Source:
  `rstsr-core/src/device_cpu_serial/operators/op_ternary_common.rs` `OpFloorDivideAPI`;
  `rstsr-dtype-traits/src/ext_real.rs` `ext_floor_divide`;
  `crates-device/rstsr-cuda/src/operators.rs` `floor_divide_expr`.
- **tag:** intentional
- **status:** open

The CPU integer path follows Rust's checked division, so both edge cases panic in every build
profile, whereas NumPy raises a `RuntimeWarning` and returns a wrapped sentinel (`0` or the type
minimum); the CUDA and HIP kernels use the same sentinel rule as NumPy. The same CPU division path
and panic rule also apply to integer `div` and `ext_div`, whose docs state it inline. Whether the
CPU path should return the sentinels instead is a runtime question.

## `log_add_exp` overflows for large finite inputs

- **numpy:** `numpy.logaddexp` uses the max-shifted `npy_logaddexp@c@`
  (`numpy/_core/src/npymath/npy_math_internal.h.src:467-485`): `x == y` gives `x + ln 2`, and
  otherwise the larger operand plus `log1p(exp(-|x - y|))`, so large finite operands remain finite.
- **rstsr:** `rt::log_add_exp` evaluates `ln(exp(a) + exp(b))` directly on the CPU devices, and the
  CUDA and HIP kernels emit the same formula
  (`rstsr-core/src/device_cpu_serial/operators/op_ternary_common.rs` `OpLogAddExpAPI`;
  `crates-device/rstsr-cuda/src/operators.rs` `OpLogAddExpAPI`). Two inputs of
  `1000.0` overflow to `+inf` because both exponentials overflow before the sum.
- **tag:** intentional
- **status:** open

The direct formula is kept for CPU parity; the CUDA source comment explicitly declines a
max-shifted upgrade, so the overflow behavior is deliberate and uniform across CPU and GPU. NumPy's
formula avoids the intermediate overflow and returns `1000.6931471805599` for
`np.logaddexp(1000.0, 1000.0)`, while rstsr returns `+inf` for the same inputs. `NaN` propagation
and the single-infinity cases otherwise match.

## `ext_div` keeps an integer result for integer operands

- **numpy:** `numpy.divide` / `numpy.true_divide` promotes integer and boolean operands to
  `float64` (`PyUFunc_TrueDivisionTypeResolver` in
  `numpy/_core/src/umath/ufunc_type_resolution.c:1444-1464`; the `float64` tuple in
  `numpy/_core/src/multiarray/npy_static_data.c:174-181`).
- **rstsr:** `rt::ext_div` promotes both operands through the house promotion table and divides in
  the promoted dtype, so an integer pair returns an integer result truncated toward zero
  (`[7, -7]` divided by `[2, 2]` gives `[3, -3]`); the CPU integer edge cases panic as for
  `floor_divide`, and the CUDA/HIP guarded expression returns integer sentinels. Source:
  `rstsr-core/src/tensor/operators/op_binary_common.rs` `ext_div`;
  `rstsr-core/src/device_cpu_serial/operators/op_ternary_common.rs` `OpExtDivAPI`;
  `crates-device/rstsr-cuda/src/kernels/exprs.rs` `arith_bin`.
- **tag:** intentional
- **status:** open

`ext_div` serves rstsr's mixed-dtype promotion contract but does not adopt NumPy's true-division
result type: integer operands remain integer and truncate. The Array API `divide` requires a
floating-point result when it accepts integer operands and permits an error instead
(`src/array_api_stubs/_2024_12/elementwise_functions.py:1080-1110`), so the integer result is not
conforming there. Use `floor_divide` for floored integer division, or cast to a floating dtype
before `ext_div` when a floating-point quotient is wanted.

## `shl` and `shr` follow Rust shift semantics for out-of-range counts

- **numpy:** `numpy.left_shift` and `numpy.right_shift` apply the boundary rule in `npy_lshift`
  and `npy_rshift` (`numpy/_core/src/npymath/npy_math_internal.h.src:684-708`; loop wrappers in
  `numpy/_core/src/umath/loops_autovec.dispatch.c.src:76-99`): a left shift by a negative count or
  a count at least the bit width yields `0`, and a right shift by such a count yields `-1` for
  negative values and `0` otherwise.
- **rstsr:** `rt::shl`/`<<` and `rt::shr`/`>>` are integer maps that apply Rust's operators; on
  the CPU reference devices an out-of-range or negative count panics in debug builds and masks the
  count modulo the bit width in release builds, while the CUDA/HIP kernels mask in every build.
  `rt::ext_shl` and `rt::ext_shr` implement the NumPy boundary rule on the promoted dtype. Source:
  `rstsr-core/src/tensor/operators/op_binary_arithmetic.rs` `shl`/`shr`;
  `rstsr-core/src/device_cpu_serial/operators/op_ternary_arithmetic.rs` `OpShlAPI`/`OpShrAPI`;
  `rstsr-core/src/device_cpu_serial/operators/op_ternary_common.rs` `OpExtShlAPI`/`OpExtShrAPI`.
- **tag:** intentional
- **status:** open

The same-dtype shift operators deliberately follow Rust's `<<` and `>>`, including their debug
checking and masking behavior, whereas NumPy's ufuncs apply the boundary rule; `ext_shl`/`ext_shr`
provide the NumPy rule (left shift by at least the width yields `0`, right shift saturates to the
sign) together with promotion. The CUDA and HIP kernels mask counts in all builds, so they match
release CPU semantics rather than debug CPU semantics. Use `ext_shl`/`ext_shr` when NumPy's
boundary behavior is required.

## `neg` rejects unsigned integer and boolean tensors

- **numpy:** `numpy.negative` accepts unsigned integers and wraps them in two's complement
  (`numpy/_core/code_generators/generate_umath.py:516-523`; `np.negative(np.uint8(1))` is `255`) and
  rejects boolean input with a `TypeError` (`PyUFunc_NegativeTypeResolver` in
  `numpy/_core/src/umath/ufunc_type_resolution.c:408-430`). Signed minimum values wrap silently:
  `np.negative(np.int32(-2**31))` is `-2147483648`.
- **rstsr:** `rt::neg` and unary `-` require Rust's `Neg`, so unsigned integer and boolean tensors
  are compile-time unsupported on every device; at a signed type's minimum, `neg` panics in CPU
  debug builds and wraps in release builds, while CUDA and HIP wrap in every build. `rt::ext_neg`
  wraps signed and unsigned integers in every build (a `u8` tensor `[1]` becomes `[255]`) and
  rejects booleans. Source: `rstsr-core/src/tensor/operators/op_unary_arithmetic.rs` `neg`;
  `rstsr-core/src/device_cpu_serial/operators/op_binary_arithmetic.rs` `OpNegAPI`;
  `rstsr-core/src/device_cpu_serial/operators/op_binary_common.rs` `OpExtNegAPI`;
  `rstsr-dtype-traits/src/ext_num.rs` `ext_neg`.
- **tag:** intentional
- **status:** open

NumPy accepts unsigned integer input and wraps it, while rstsr's `neg` rejects it at compile time;
`ext_neg` is the wrapping counterpart and also wraps signed values at the minimum. Boolean input is
rejected by both NumPy and rstsr, so only the unsigned case differs there. At a signed minimum,
`ext_neg` matches NumPy's silent wrap, whereas `neg` panics in CPU debug builds and wraps in
release.

## `not` is the bitwise complement, matching `np.invert` not `np.logical_not`

- **numpy:** `numpy.logical_not` returns a boolean array for numeric inputs
  (`numpy/_core/code_generators/generate_umath.py:626-635`; `@TYPE@_logical_not` is `*out = !in` in
  `numpy/_core/src/umath/loops_autovec.dispatch.c.src:195-199`), so
  `np.logical_not(np.array([0, 1, 2]))` is `[True, False, False]`; `numpy.invert` (alias
  `numpy.bitwise_invert`) returns the same-dtype bitwise complement
  (`generate_umath.py:751-759`; `@TYPE@_invert` is `*out = ~in` at
  `loops_autovec.dispatch.c.src:201-205`), so `np.invert(np.array([0, 1, 2]))` is
  `[-1, -2, -3]`.
- **rstsr:** `rt::not` and unary `!` apply Rust's `!` as a same-dtype map: on booleans it is
  logical negation, on integers it is the two's-complement bitwise complement (`!0i32` is `-1`,
  `!0u8` is `255`), and floating-point, half, and complex tensors are compile-time rejected.
  Source: `rstsr-core/src/tensor/operators/op_unary_arithmetic.rs` `not`;
  `rstsr-core/src/device_cpu_serial/operators/op_binary_arithmetic.rs` `OpNotAPI`.
- **tag:** intentional
- **status:** open

rstsr's `not` is named for logical negation but implements NumPy's `invert`/`bitwise_invert` for
integer tensors, while NumPy's `logical_not` returns a boolean mask; use `rt::equal(&a, 0)` when
the boolean `logical_not` result is wanted. On booleans the two NumPy functions and rstsr's `not`
agree. NumPy's `logical_not` also accepts floating and complex input, which rstsr's `not` rejects
(NumPy's `invert` rejects them too).

## `is_finite`, `is_inf`, and `is_nan` reject integer tensors

- **numpy:** `numpy.isfinite`, `numpy.isinf`, and `numpy.isnan` accept integer and boolean input
  and return constant boolean results (`True` for `isfinite`; `False` for `isinf` and `isnan`):
  `numpy/_core/code_generators/generate_umath.py:1064-1100` dispatches `bints` to the
  `loops_autovec` `@TYPE@_@kind@` loop at
  `numpy/_core/src/umath/loops_autovec.dispatch.c.src:173-187`, while floating and complex input
  use the `npy_isnan`/`npy_isinf`/`npy_isfinite` kernels. Probes:
  `np.isfinite(np.int32(1))` is `True`; `np.isinf(np.int32(1))` and `np.isnan(np.int32(1))` are
  `False`; boolean inputs behave the same.
- **rstsr:** `rt::is_finite`, `rt::is_inf`, and `rt::is_nan` accept `f32`, `f64`, the half types
  `f16`/`bf16`, and complex tensors on every device, and reject integer, boolean, and
  `i128`/`u128` tensors at compile time. Source: `rstsr-core/src/tensor/operators/op_unary_common.rs`
  `is_finite`/`is_inf`/`is_nan`; `rstsr-core/src/device_cpu_serial/operators/op_binary_common.rs`
  `OpIsFiniteAPI`/`OpIsInfAPI`/`OpIsNanAPI`; CUDA `crates-device/rstsr-cuda/src/operators.rs`
  `impl_query_unary!`.
- **tag:** intentional
- **status:** open

The predicates are restricted to floating and complex element types, so integer and boolean tensors
do not compile; NumPy accepts them and returns the constant answer implied by the element type
(finite and neither infinite nor NaN). The Array API specifies a numeric input data type for
`isfinite`, `isinf`, and `isnan`
(`src/array_api_stubs/_2024_12/elementwise_functions.py:1575-1659`), which includes integers, and
its conformance tests draw integer arrays; the rstsr restriction is therefore narrower than both
NumPy and the Array API. Whether to add integer overloads is a runtime question.

## `count_nonzero` rejects boolean tensors

- **numpy:** `numpy.count_nonzero` counts the nonzero entries of boolean and integer arrays with a
  dedicated path: `PyArray_CountNonzero` calls `count_nonzero_int` after special-casing boolean and
  integer dtypes (`numpy/_core/src/multiarray/item_selection.c:2693-2773`; Python entry
  `numpy/_core/src/multiarray/multiarraymodule.c:2295-2306`). Probe:
  `np.count_nonzero(np.array([True, False, True]))` is `2`.
- **rstsr:** `rt::count_nonzero` requires a `num::Zero` element type (`OpCountNonZeroAPI`: CPU
  `T: Clone + PartialEq + Zero`, rayon adds `Send + Sync`, CUDA and HIP
  `CudaDType + CudaEqCmp + num::Zero`), and `bool` does not implement `Zero`, so boolean tensors
  are compile-time rejected. The boolean count is the method family
  `TensorSumBoolAPI::{sum, sum_all, sum_axes, sum_with_args}`, which returns `usize` scalars or
  `usize` tensors (for example `a.sum()` returns a `usize`). Source:
  `rstsr-core/src/tensor/reduction.rs` `count_nonzero` and `TensorSumBoolAPI`;
  `rstsr-core/src/device_cpu_serial/reduction.rs` `OpCountNonZeroAPI`/`OpSumBoolAPI`;
  `crates-device/rstsr-cuda/src/reduce_ops.rs`.
- **tag:** intentional
- **status:** open

NumPy and the Array API both accept boolean input for `count_nonzero`; rstsr's free function is
restricted by its `Zero` bound, and the boolean count is available only through the
`TensorSumBoolAPI` methods. This is a known dtype-coverage gap; whether `count_nonzero` should gain
a boolean path is a runtime question.

## `argmin` and `argmax` keep a leading NaN and ignore later NaNs

- **numpy:** `numpy.argmin` and `numpy.argmax` treat NaN as the extreme: a leading NaN returns
  index 0, and otherwise the first NaN encountered wins and stops the scan
  (`numpy/_core/src/multiarray/arraytypes.c.src:3185-3253` `@fname@_argmax`, `:3285-3353`
  `@fname@_argmin`). Probes: `np.argmax(np.array([1.0, np.nan, 3.0]))` is `1`;
  `np.argmax(np.array([1.0, 5.0, np.nan, 2.0]))` and the `argmin` twin both return `2`;
  `np.argmin(np.array([np.nan, 1.0, 0.0]))` and an all-NaN input return `0`.
- **rstsr:** `rt::argmin` and `rt::argmax` use `ArgCmp::Min` and `ArgCmp::Max`, where a NaN never
  wins an update: a leading NaN poisons the accumulator to index 0, a later NaN is ignored, and an
  all-NaN input returns `0`; `rt::nanargmin` and `rt::nanargmax` skip NaNs. Source:
  `rstsr-native-impl/src/cpu_serial/reduction.rs` `ArgCmp` and `arg_contig_cpu_serial`; tests:
  `core_func/reduction/test_argmax.rs` `custom_argmax_nan::test_nan_skipped` and
  `core_func/reduction/test_argmin.rs` `custom_argmin_nan::test_nan_skipped`.
- **tag:** intentional
- **status:** open

The plain arg reductions use the fast comparison rule (a NaN never updates the current best)
instead of NumPy's NaN propagation, so a mid-stream NaN is skipped and a leading NaN returns 0. The
kernel's `ArgCmp` documentation explicitly calls this policy not a stable contract and says it may
change toward NumPy conformance in a future version; the test comment records that adopting
NumPy's rule measurably de-vectorizes the arg kernel. Use `nanargmin`/`nanargmax` for NumPy's
NaN-skipping semantics.

## `conj`, `inv`, and `reciprocal` widen integer inputs to `f64` on CPU

- **numpy:** `numpy.conj` / `numpy.conjugate` keeps the integer dtype as the identity, and
  `numpy.reciprocal` on integers truncates toward zero in the integer dtype (`reciprocal(2)` is
  `0`); there is no elementwise `numpy.inv` (`numpy.linalg.inv` is matrix inverse)
  (`numpy/_core/code_generators/generate_umath.py:431-438`, `:461-466`;
  `numpy/_core/src/umath/loops_autovec.dispatch.c.src:53-57` `@TYPE@_reciprocal` and `:189-193`
  `@TYPE@_conjugate`). Probes: `np.conj(np.array([2, 4], dtype=np.int64))` is `[2, 4]` with dtype
  `int64`; `np.reciprocal` gives `[0, 0]` with dtype `int64`; `hasattr(np, "inv")` is `False`.
- **rstsr:** on the CPU devices `rt::conj`, `rt::inv`, and `rt::reciprocal` use the floating
  conversion family: `f32`, `f64`, half, and complex inputs keep their dtype, while integers
  through 64 bits are cast to `f64` (an integer tensor containing `2` gives `2.0` for `conj` and
  `0.5` for `inv`), and boolean and `i128`/`u128` tensors are not accepted. `inv` and
  `reciprocal` are identical. On CUDA and HIP, `conj` keeps the input dtype including integers,
  while `inv`/`reciprocal` accept only `f32`, `f64`, and complex and reject integers and half.
  Source:
  `rstsr-core/src/device_cpu_serial/operators/op_binary_common.rs` `OpConjAPI`/`OpInvAPI`/`OpReciprocalAPI`;
  `rstsr-core/src/tensor/operators/op_unary_common.rs`; CUDA `crates-device/rstsr-cuda/src/operators.rs`
  `OpConjAPI`/`OpInvAPI`/`OpReciprocalAPI` and `crates-device/rstsr-cuda/src/dtype.rs`
  `CudaComplexFrom`/`CudaTranscend`; HIP shares that source.
- **tag:** intentional
- **status:** open

NumPy's `conj` and `reciprocal` preserve the integer dtype, and NumPy's integer reciprocal
truncates toward zero, whereas the CPU widening returns floating results (an integer tensor
containing `2` gives `0.5` for `inv`, where `np.reciprocal(2)` is `0`). The CPU path funnels all
three functions through `DTypeIntoFloatAPI` so that the same `ComplexFloat` scalar kernel applies,
which forces integer inputs to `f64` even for `conj` and `reciprocal`. On CUDA and HIP, `conj`
keeps the integer dtype and agrees with NumPy, while `inv`/`reciprocal` accept only `f32`, `f64`,
and complex; the Array API requires floating-point input for `reciprocal` (matching the CUDA/HIP
restriction) and requires `conj` to preserve the input dtype (matching CUDA/HIP, not CPU). NumPy
exposes no elementwise `inv`; `rstsr::inv` corresponds to `numpy.reciprocal`. NumPy also promotes
boolean input to `int8` for these ufuncs, while rstsr rejects boolean tensors.

## `var` and `std` use a one-pass `E[x^2] - E[x]^2` fold

- **numpy:** `numpy.var` computes the mean first and then sums the squared deviations
  (`numpy/_core/_methods.py:148-215` `_var`, with the mean at `:165-183` and the squared
  deviations at `:185-208`); `numpy.std` is the square root of that (`:217-229` `_std`). The public
  wrappers are `numpy/_core/fromnumeric.py:4076` (`var`) and `:3872` (`std`). Probe:
  `np.var(np.array([10008.0, 10009.0, 10010.0], dtype=np.float32))` is `0.6666667` and
  `np.std` is `0.8164966`.
- **rstsr:** `rt::var` and `rt::std` (including the `_with_args` forms) fold
  `(sum x, sum |x|^2)` in one pass and evaluate `E[x^2] - |E[x]|^2` at the end, then apply the
  correction factor; `var_with_dtype`/`std_with_dtype` fold `(sum x, sum x^2)` in `TOut` and
  evaluate `acc_2/n - mean^2`. Source: `rstsr-core/src/device_cpu_serial/reduction.rs`
  `OpVarAPI`/`OpStdAPI`/`OpVarDtypeAPI`/`OpStdDtypeAPI`;
  `rstsr-core/src/feature_rayon/auto_impl/reduction.rs`; CUDA `crates-device/rstsr-cuda/src/reduce_ops.rs`
  and `kernels/reduce_pair.rs`; HIP shares that source.
- **tag:** intentional
- **status:** open

NumPy's two-pass algorithm subtracts the mean before squaring and avoids this cancellation.
rstsr evaluates the mean from the same pass, so at a large mean offset the subtraction of two
nearly equal large values loses precision and can return a negative variance, which makes `std`
NaN. On the `f32` tensor `[10008.0, 10009.0, 10010.0]`, the one-pass fold used by `rt::var`
evaluates the variance to `-8.0` (so `std` is NaN), while NumPy returns `0.6666667` and
`0.8164966`. The one-pass fold is the current implementation; whether to adopt a two-pass or
compensated algorithm is a runtime question.
