# Array API standard Fulfillment

RSTSR targets the Python Array API standard 2025.12, as reported by
`rstsr_faer.api.__array_api_version__`.

Conformance evidence comes from the faer-backed `rstsr_faer.api` namespace in
[`rstsr-faer-py`](https://pypi.org/project/rstsr-faer-py/), validated with the
official [`array-api-tests`](https://github.com/data-apis/array-api-tests)
suite. RSTSR's `rstsr-faer-py-tests` harness owns the suite and specification
pins. The Python package is a validation tool, not a general-use library.

Conformance is partial. The status columns below map RSTSR's Rust surface to
the standard; they are not a full-conformance verdict. The `/latest/` Python
API links are navigation references and do not define the conformance target.

For column status:
- Y: Implemented in rstsr (may not be fully functional like numpy or Python array API specification, but should be enough);
- C: Changed feature (**breaking using experience from numpy**);
- P: Partial implemented in rstsr (not all features in Python array API is implemented);
- D: Features that would be dropped in rstsr.
- T: Handled by Rust's type system or external traits, instead of runtime tensor functions.
- Fixed: Realized as a fixed default in RSTSR, not a runtime-configurable concept.
- blank: Will be implemented in future version of RSTSR.

## Operators

### Arithmetic Operators

<div class="warning">

**Usage of `%` in RSTSR is matrix multiplication**

Please note that in RSTSR, we use notation `%` to represent matrix multiplication, instead of using `@` as in python/numpy. We also offer [`rt::matmul_from`] to offer matrix multiplication with more control.

To use remainder (modular) function correctly, one may use [`rt::rem`] (as function), instead of using `x1 % x2` (as operator) or `x1.rem(x2)` (as associated method).

</div>

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`positive`] | [`__pos__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__pos__.html) | `+x` |
| Y | `-`[^3] | [`__neg__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__neg__.html) | `-x` |
| Y | `+`, [`ext_add`][^5] | [`__add__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__add__.html) | `x1 + x2` |
| Y | `-`, [`ext_sub`][^5] | [`__sub__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__sub__.html) | `x1 - x2` |
| Y | `*`, [`ext_mul`][^5] | [`__mul__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__mul__.html) | `x1 * x2` |
| Y | `/`, [`ext_div`][^5] | [`__truediv__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__truediv__.html) | `x1 / x2` |
| Y | [`floor_divide`] | [`__floordiv__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__floordiv__.html) | `x1 // x2` |
| **C** | [`rt::rem`][^2] | [`__mod__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__mod__.html) | `x1 % x2` |
| Y | [`pow`] | [`__pow__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__pow__.html) | `x1 ** x2` |
| Y | `+=` | `__iadd__` | `x1 += x2` |
| Y | `-=` | `__isub__` | `x1 -= x2` |
| Y | `*=` | `__imul__` | `x1 *= x2` |
| Y | `/=` | `__itruediv__` | `x1 /= x2` |
| D | | `__ifloordiv__` | `x1 //= x2` |
| D | | `__ipow__` | `x1 **= x2` |
| Y | `%=` | `__imod__` | `x1 %= x2` |

[^2]: To use remainder (modular) function correctly, one may use `rt::rem` (as function), instead of using `x1 % x2` (as operator) or `x1.rem(x2)` (as associated method). In this crate, the latter two will call [`matmul()`].

**Changed feature**
- `__mod__`: We do not use remainder function to represent something like `8 % 3 = 2`, but instead using notation `%` to represent matrix multiplication (`@` in python/numpy).

**Dropped support**
- `__ifloordiv__`: This is not a priority for implementation.
- `__ipow__`: This is not a priority for implementation.

### Array Operators

| status | implementation | Python API | description |
|-|-|-|-|
| **C** | `%`, [`matmul()`] | [`__matmul__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__matmul__.html) | `x1 @ x2` |
| D | | `__imatmul__` | `x1 @= x2` |

**Changed feature**
- `__matmul__`: In rust, there was discussions whether to implement `@` as matrix multiplication (or other operator notations, since `@` has been used in binary operation for pattern matching). Instead we use notation `%` to represent matrix multiplication (`@` in python/numpy). See `__rem__` function for more information.

**Dropped support**
- `__imatmul__`: Inplace matmul is not convenient to be realized.

### Bitwise Operators

| status | implementation | Python API | description |
|-|-|-|-|
| Y | `!` [`Not`] | [`__invert__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__invert__.html) | `~x` |
| Y | `&` [`BitAnd`], [`ext_bitand`][^5] | [`__and__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__and__.html) | `x1 & x2` |
| Y | `\|` [`BitOr`], [`ext_bitor`][^5] | [`__or__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__or__.html) | `x1 \| x2` |
| Y | `^`  [`BitXor`], [`ext_bitxor`][^5] | [`__xor__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__xor__.html) | `x1 ^ x2` |
| Y | `<<` [`Shl`], [`ext_shl`][^5] | [`__lshift__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__lshift__.html) | `x1 << x2` |
| Y | `>>` [`Shr`], [`ext_shr`][^5] | [`__rshift__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__rshift__.html) | `x1 >> x2` |
| Y | `&=` [`BitAndAssign`] | `__iand__` | `x1 &= x2` |
| Y | `\|=` [`BitOrAssign`] | `__ior__` | `x1 \|= x2` |
| Y | `^=` [`BitXorAssign`] | `__ixor__` | `x1 ^= x2` |
| Y | `<<=` [`ShlAssign`] | `__ilshift__` | `x1 <<= x2` |
| Y | `>>=` [`ShrAssign`] | `__irshift__` | `x1 >>= x2` |

### Comparison Operators

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`lt`], [`less`] | [`__lt__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__lt__.html) | `x1 < x2` |
| Y | [`le`], [`less_equal`] | [`__le__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__le__.html) | `x1 <= x2` |
| Y | [`gt`], [`greater`] | [`__gt__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__gt__.html) | `x1 > x2` |
| Y | [`ge`], [`greater_equal`] | [`__ge__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__ge__.html) | `x1 >= x2` |
| Y | [`eq`], [`equal`] | [`__eq__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__eq__.html) | `x1 == x2` |
| Y | [`ne`], [`not_equal`] | [`__ne__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__ne__.html) | `x1 != x2` |

### Array Object Attributes

| status | implementation | Python API | description |
|-|-|-|-|
| C | `T` of [`TensorAny<R, T, B, D>`] | [`dtype`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.dtype.html) | Data type of the array elements. |
| C | `B` of [`TensorAny<R, T, B, D>`] | [`device`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.device.html) | Hardware device the array data resides on. |
| Y | [`TensorBase::swapaxes`]`(-1, -2)` | [`mT`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.mT.html) | Transpose of a matrix (or a stack of matrices). |
| Y | [`TensorBase::ndim`] | [`ndim`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.ndim.html) | Number of array dimensions (axes). |
| Y | [`TensorBase::shape`] | [`shape`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.shape.html) | Array dimensions. |
| Y | [`TensorBase::size`] | [`size`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.size.html) | Number of elements in an array. |
| Y | [`transpose`], [`TensorBase::t`] | [`T`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.T.html) | Transpose of the array. |

### Methods

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`abs`] | [`__abs__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__abs__.html) | Calculates the absolute value for each element of an array instance. |
| Y | [`asarray`] | [`__bool__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__bool__.html) | Converts a zero-dimensional array to a Python bool object. |
| Y | [`asarray`] | [`__complex__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__complex__.html) | Converts a zero-dimensional array to a Python `complex` object. |
| Y | [`asarray`] | [`__float__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__float__.html) | Converts a zero-dimensional array to a Python `float` object. |
| Y | [`Index`] | [`__getitem__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__getitem__.html) | Returns `self[key]`. |
| Y | [`TensorBase::to_scalar`] | [`__index__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__index__.html) | Converts a zero-dimensional integer array to a Python `int` object. |
| Y | [`asarray`] | [`__int__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__int__.html) | Converts a zero-dimensional array to a Python `int` object. |
| Y | [`IndexMut`] | [`__setitem__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__setitem__.html) | Sets `self[key]` to `value`. |
| P | [`DeviceChangeAPI::to_device`] | [`to_device`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.to_device.html) | Copy the array from the device on which it currently resides to the specified `device`. |

Boolean-mask indexing (`x[mask]` and `x[mask] = value`) is provided by [`mask_select`] / [`mask_fill`]; see **Indexing Functions** below for the mask-shape contract and the element order.

## Creation Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`arange`] | [`arange`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.arange.html) | Returns evenly spaced values within the half-open interval `[start, stop)` as a one-dimensional array. |
| P | [`asarray`] | [`asarray`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.asarray.html) | Convert the input to an array. |
| Y | [`empty`] | [`empty`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.empty.html) | Returns an uninitialized array having a specified `shape`. |
| Y | [`empty_like`] | [`empty_like`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.empty_like.html) | Returns an uninitialized array with the same `shape` as an input array `x`. |
| Y | [`eye`] | [`eye`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.eye.html) | Returns a two-dimensional array with ones on the kth diagonal and zeros elsewhere. |
| Y | `from_dlpack_versioned_f` | [`from_dlpack`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.from_dlpack.html) | Returns a new array containing the data from another (array) object with a `__dlpack__` method. Requires the `dlpack` cargo feature of the `rstsr` facade crate (the `rt::dlpack` module). |
| Y | [`full`] | [`full`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.full.html) | Returns a new array having a specified `shape` and filled with `fill_value`. |
| Y | [`full_like`] | [`full_like`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.full_like.html) | Returns a new array filled with fill_value and having the same `shape` as an input array `x`. |
| Y | [`linspace`] | [`linspace`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.linspace.html) | Returns evenly spaced numbers over a specified interval. |
| Y | [`meshgrid`] | [`meshgrid`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.meshgrid.html) | Returns coordinate matrices from coordinate vectors. |
| Y | [`ones`] | [`ones`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.ones.html) | Returns a new array having a specified shape and filled with ones. |
| Y | [`ones_like`] | [`ones_like`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.ones_like.html) | Returns a new array filled with ones and having the same `shape` as an input array `x`. |
| Y | [`tril`] | [`tril`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.tril.html) | Returns the lower triangular part of a matrix (or a stack of matrices) `x`. |
| Y | [`triu`] | [`triu`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.triu.html) | Returns the upper triangular part of a matrix (or a stack of matrices) `x`. |
| Y | [`zeros`] | [`zeros`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.zeros.html) | Returns a new array having a specified `shape` and filled with zeros. |
| Y | [`zeros_like`] | [`zeros_like`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.zeros_like.html) | Returns a new array filled with zeros and having the same `shape` as an input array x. |

**Partial implementation**
- [`asarray`]: This function have different implementations for `Vec<T>`, `[T; N]` and [`Tensor<T, B, D>`]. Different signatures are utilized for different inputs and purposes.

## Data Type

### Data Type Functions

Data type promotion rules are handled by devices instead of core functions (you can implement your promotion rule for your device).

The reference implementation (as in [`DeviceCpuSerial`] and [`DeviceFaer`]), follows two kinds of promotion rules:
- The rule from operator itself: this affects most functions that comes with intrinsic operator (+, -, *, /, &, |, ...), as well as some functions ([`abs`], [`real`], [`imag`], [`pow`], etc.); also see crate [`num`].
- The rule from promotion rule (the same rule of [NumPy's](https://numpy.org/doc/stable/reference/arrays.promotion.html)): this affects most common functions ([`sin`], [`greater`], [`sqrt`], to list a few).

| status | implementation | Python API | description |
|-|-|-|-|
| P[^8] | [`astype`]<br>[`mapv`][TensorAny::mapv] | [`astype`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.astype.html) | Copies an array to a specified data type irrespective of Type Promotion Rules. |
| T | [`DTypePromoteAPI::CAN_CAST_SELF`]<br>[`DTypePromoteAPI::CAN_CAST_OTHER`]<br>operator trait definition | [`can_cast`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.can_cast.html) | Determines if one data type can be cast to another data type according to Type Promotion Rules. |
| T | [`num::Float`] | [`finfo`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.finfo.html) | Machine limits for floating-point data types. |
| T | [`num::Integer`] | [`iinfo`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.iinfo.html) | Machine limits for integer data types. |
| T | [`core::any::TypeId`] | [`isdtype`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isdtype.html) | Returns a boolean indicating whether a provided dtype is of a specified data type "kind". |
| T | [`DTypePromoteAPI::Res`] | [`result_type`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.result_type.html) | Returns the dtype that results from applying the type promotion rules (see Type Promotion Rules) to the arguments. |

[^8]: [`astype`] takes no `copy` and no `device` keyword argument: a same-dtype conversion is always a view and a dtype-changing conversion always allocates, so there is no separate copy control and no cast onto another device. Call [`TensorAny::into_owned`] on the result when an explicit copy is required. For a conversion outside the dtype-cast matrix (notably complex-to-real, which the Array API forbids), use [`mapv`][TensorAny::mapv] with an explicit converter such as `real` or `imag`.

### Data Type Categories

| rust trait or struct | data type category | dtypes |
|-|-|-|
| [`Num`], [`ExtNum`] | Numeric | int8, int16, int32, int64, uint8, uint16, uint32, uint64, float32, float64, complex64, complex128 |
| [`ExtReal`] | Real-valued | int8, int16, int32, int64, uint8, uint16, uint32, uint64, float32, float64 |
| [`Integer`] | Integer | int8, int16, int32, int64, uint8, uint16, uint32, uint64 |
| [`ComplexFloat`] | Floating-point | float32, float64, complex64, complex128 |
| [`Float`], [`ExtFloat`] | Real-valued floating-point | float32, float64 |
| [`Complex`] | Complex floating-point | complex64, complex128 |
| [`bool`] | Boolean | bool |


## Indexing Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`bool_select`] | — | Returns elements of an array along one axis at the positions where a boolean mask is `True` (RSTSR extension). |
| Y | [`index_select`] | — | Returns elements of an array along one axis at the given integer indices (RSTSR extension). |
| Y | [`array_index`] | [`__getitem__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__getitem__.html) | Returns the elements selected by integer index arrays (`x[int_array, ..]`), optionally mixed with basic indexers. |
| Y | [`array_index_assign`] | [`__setitem__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__setitem__.html) | Writes a broadcastable value into the elements selected by integer index arrays (`x[int_array, ..] = value`); the assignment form of [`array_index`]. |
| Y | [`mask_fill`] | [`__setitem__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__setitem__.html) | Writes a scalar into the elements where a boolean mask is `True` (`x[mask] = value`). |
| Y | [`mask_select`] | [`__getitem__`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__getitem__.html) | Returns the elements where a boolean mask is `True` (`x[mask]`). |
| P | [`take`] | [`take`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.take.html) | Returns elements of an array along an axis. |
| Y | [`take_along_axis`] | [`take_along_axis`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.take_along_axis.html) | Returns elements from an array at the one-dimensional indices specified by `indices` along a provided `axis`. |

**Partial implementation**
- [`take`] currently only supports indexing from an axis, which is also the Python Array API requires. However, NumPy also allows `axis = None` to index the flattened array, which is not implemented in RSTSR.

**Notes**
- Boolean-mask indexing requires the mask to have no more axes than the indexed array, each matching the indexed array's corresponding leading axis **or be `0`** (NumPy parity); the result is `(count,) + x.shape[mask.ndim() ..]`, where `count` is the number of `True` entries. The element and block order follow the device default order — deliberately not the row-major rule the Python Array API prescribes for boolean index arrays, so that a column-major device stays column-major (see the [`mask_select`] Row/Column Major Notice).
- Integer-array (fancy) indexing (`x[int_array, ..]`) is provided by [`array_index`] (gather) and [`array_index_assign`] (scatter, `x[int_array, ..] = value`): the index arrays broadcast together (aligning from the last axis) and the broadcast dimensions follow NumPy's placement rule (in place for a contiguous run of advanced indexers, at the front otherwise). The array API's integer-array form — every indexer an integer or an integer array — is the special case where no basic indexer is present. Boolean index arrays (masks) mixed into a tuple are supported — a mask consumes one axis per mask axis; grouped ("parenthesized") index tuples and zero-dimensional booleans are not. `x[mask] = value` with an array `value` rides `array_index_assign` (a scalar `value` rides [`mask_fill`]); duplicate index targets follow NumPy's last-write-wins under the row-major default order.
- [`bool_select`] and [`index_select`] select along a single axis (PyTorch-style); `nonzero` gives the coordinates of every non-zero element (see Searching Functions).

## Inspection

| status | implementation | Python API | description |
|-|-|-|-|
| D | requires reflection | [`capabilities`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.into.capabilities.html) | Returns a dictionary of array library capabilities. |
| Fixed | [`DeviceCpu`] | [`default_device`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.info.default_device.html) | Returns the default device. |
| D | controled by rust | [`default_dtypes`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.info.default_dtypes.html) | Returns a dictionary containing default data types. |
| Y | [`TensorBase::device`] | [`devices`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.info.devices.html) | Returns a list of supported devices which are available at runtime. |
| Y | [`core::any::type_name_of_val`] | [`dtypes`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.info.dtypes.html) | Returns a dictionary of supported Array API data types. |

## Linear Algebra Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`matmul`], [`ext_matmul`][^6] | [`matmul`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.matmul.html) | Computes the matrix product. |
| Y | [`matrix_transpose`] <br> [`swapaxes`]`(-1, -2)` | [`matrix_transpose`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.matrix_transpose.html) | Transposes a matrix (or a stack of matrices) x. |
| Y | [`tensordot`], [`ext_tensordot`][^6][^7]<br>[`rt::tblis::einsum`](https://docs.rs/rstsr-tblis/latest/rstsr_tblis/einsum_impl/fn.einsum.html)<br>[`rt::tblis::tensordot`](https://docs.rs/rstsr-tblis/latest/rstsr_tblis/tensordot_impl/fn.tensordot.html) | [`tensordot`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.tensordot.html) | Returns a tensor contraction of x1 and x2 over specific axes. |
| Y | [`vecdot`], [`ext_vecdot`][^6] | [`vecdot`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.vecdot.html) | Computes the (vector) dot product of two arrays. |
| Y | [`outer`], [`ext_outer`][^6] | [`outer`](https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.outer.html) | Returns the outer product of two vectors `x1` and `x2`. |
| Y | [`trace`] | [`trace`](https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.trace.html) | Returns the sum along the specified diagonals of a matrix (or a stack of matrices) `x`. |
| Y | [`cross`], [`ext_cross`][^6] | [`cross`](https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.cross.html) | Returns the cross product of 3-element vectors. |

[^6]: The Array API `matmul` / `vecdot` / `tensordot` / `linalg.outer` / `linalg.cross` promote mixed-dtype operands to their common data type ([`DTypePromoteAPI`], the same rule as NumPy) and compute the product in that type; this is served by the `ext_` forms ([`ext_matmul`], [`ext_vecdot`], [`ext_tensordot`], [`ext_outer`], [`ext_cross`]) and their associated methods. These exist only for array-API compliance, not as the idiomatic rstsr surface. The same-dtype entries ([`matmul`], [`vecdot`], [`tensordot`], [`outer`], [`cross`]) require matching operand dtypes. As with the elementwise `ext_*` functions, prefer the same-dtype entries in Rust code when the operands already share a dtype.

[^7]: **`rt::tensordot` and `rt::ext_tensordot` are not recommended** when efficiency matters: general axis pairs run on a naive kernel with no BLAS-backed path. Prefer [`rt::tblis::einsum`](https://docs.rs/rstsr-tblis/latest/rstsr_tblis/einsum_impl/fn.einsum.html), enabled in the main crate `rstsr` with feature `tblis` — this requires the user to build and install the TBLIS library themselves.

## Manipulation Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`broadcast_arrays`] | [`broadcast_arrays`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.broadcast_arrays.html) | Broadcasts one or more arrays against one another. |
| Y | [`to_broadcast`] | [`broadcast_to`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.broadcast_to.html) | Broadcasts an array to a specified shape. |
| Y | [`broadcast_shapes`] | [`broadcast_shapes`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.broadcast_shapes.html) | Broadcasts one or more shapes against one another. |
| Y | [`concat`](concat()) | [`concat`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.concat.html) | Joins a sequence of arrays along an existing axis. |
| Y | [`expand_dims`] | [`expand_dims`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.expand_dims.html) | Expands the shape of an array by inserting a new axis of size one at the position (or positions) specified by `axis`. |
| Y | [`flip`] | [`flip`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.flip.html) | Reverses the order of elements in an array along the given axis. |
| Y | [`moveaxis`] | [`moveaxis`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.moveaxis.html) | Moves array axes (dimensions) to new positions, while leaving other axes in their original positions. |
| Y | [`transpose`], [`permute_dims`] | [`permute_dims`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.permute_dims.html) | Permutes the axes (dimensions) of an array `x`. |
| Y | [`repeat`] | [`repeat`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.repeat.html) | Repeats each element of an array a specified number of times on a per-element basis. |
| Y | [`reshape`] | [`reshape`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.reshape.html) | Reshapes an array without changing its data. |
| Y | [`reshape_with_args`] | [`reshape`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.reshape.html) | Reshapes an array without changing its data, with explicit control of reading order and copy policy (argument type [`ReshapeArgs`]). |
| Y | [`roll`] | [`roll`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.roll.html) | Rolls array elements along a specified axis. |
| Y | [`squeeze`] | [`squeeze`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.squeeze.html) | Removes singleton axes from `x`. |
| Y | [`stack`] | [`stack`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.stack.html) | Joins a sequence of arrays along a new axis. |
| Y | [`tile`] | [`tile`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.tile.html) | Constructs an array by tiling an input array. |
| Y | [`unstack`] | [`unstack`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unstack.html) | Splits an array into a sequence of arrays along the given axis. |

**Implementation notes**
- [`reshape`]: full functionality (explicit reading order and copy policy) is provided by [`reshape_with_args`]. See also [`order_semantics`](crate::order_semantics).
- [`concat`](concat()) / [`stack`]: the Array API promotes mixed input dtypes to their common data type; rstsr's joins are single-dtype kernels (a join's inputs share one element type), so cast the inputs to the promoted dtype first (see [`DTypePromoteAPI`] and [`DTypeCastAPI`]) — the reference Array-API shim does this.

## Searching Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`argmax`], [`argmax_axes`], [`argmax_with_args`] | [`argmax`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.argmax.html) | Returns the indices of the maximum values along a specified axis. |
| Y | [`argmin`], [`argmin_axes`], [`argmin_with_args`] | [`argmin`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.argmin.html) | Returns the indices of the minimum values along a specified axis. |
| Y | [`count_nonzero`], [`count_nonzero_axes`], [`count_nonzero_with_args`] | [`count_nonzero`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.count_nonzero.html) | Counts the number of array elements which are non-zero. |
| Y | [`nonzero`] | [`nonzero`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.nonzero.html) | Returns the indices of the array elements which are non-zero. |
| Y | [`searchsorted`] | [`searchsorted`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.searchsorted.html) | Finds the indices into x1 such that, if the corresponding elements in x2 were inserted before the indices, the order of x1, when sorted in ascending order, would be preserved. |
| Y | [`where`], [`where_f`] | [`where`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.where.html) | Returns elements chosen from x1 or x2 depending on condition. |

## Set Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`isin`] | [`isin`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isin.html) | Tests for each element in `x1` whether the element is in `x2`. |
| Y | [`unique_all`] | [`unique_all`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_all.html) | Returns the unique elements of an input array `x`, the first occurring indices for each unique element in `x`, the indices from the set of unique elements that reconstruct `x`, and the corresponding counts for each unique element in `x`. |
| Y | [`unique_counts`] | [`unique_counts`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_counts.html) | Returns the unique elements of an input array `x` and the corresponding counts for each unique element in `x`. |
| Y | [`unique_inverse`] | [`unique_inverse`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_inverse.html) | Returns the unique elements of an input array `x` and the indices from the set of unique elements that reconstruct `x`. |
| Y | [`unique_values`] | [`unique_values`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_values.html) | Returns the unique elements of an input array `x`. |

## Sorting Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`argsort`], [`argsort_custom`] | [`argsort`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.argsort.html) | Returns the indices that sort an array x along a specified axis. |
| Y | [`sort`], [`sort_custom`] | [`sort`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.sort.html) | Returns a sorted copy of an input array x. |

## Statistical Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`cumulative_prod`], [`cumulative_prod_with_dtype`] | [`cumulative_prod`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.cumulative_prod.html) | Calculates the cumulative product of elements in the input array `x`. |
| Y | [`cumulative_sum`], [`cumulative_sum_with_dtype`] | [`cumulative_sum`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.cumulative_sum.html) | Calculates the cumulative sum of elements in the input array `x`. |
| Y | [`max`], [`max_axes`], [`max_with_args`] | [`max`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.max.html) | Calculates the maximum value of the input array `x`. |
| Y | [`mean`], [`mean_axes`], [`mean_with_args`], [`mean_with_dtype`] | [`mean`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.mean.html) | Calculates the arithmetic mean of the input array `x`. |
| Y | [`min`], [`min_axes`], [`min_with_args`] | [`min`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.min.html) | Calculates the minimum value of the input array `x`. |
| Y | [`prod`], [`prod_axes`], [`prod_with_args`], [`prod_with_dtype`] | [`prod`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.prod.html) | Calculates the product of input array `x` elements. |
| Y | [`std`]([std()]), [`std_axes`], [`std_with_args`], [`std_with_dtype`] | [`std`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.std.html) | Calculates the standard deviation of the input array `x`. |
| Y | [`sum`], [`sum_axes`], [`sum_with_args`], [`sum_with_dtype`] | [`sum`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.sum.html) | Calculates the sum of the input array `x`. |
| Y | [`var`], [`var_axes`], [`var_with_args`], [`var_with_dtype`] | [`var`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.var.html) | Calculates the variance of the input array `x`. |

## Utility Functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`all`], [`all_axes`], [`all_with_args`] | [`all`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.all.html) | Tests whether all input array elements evaluate to `True` along a specified axis. |
| Y | [`any`], [`any_axes`], [`any_with_args`] | [`any`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.any.html) | Tests whether any input array element evaluates to `True` along a specified axis. |
| Y | [`diff`] | [`diff`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.diff.html) | Calculates the n-th discrete forward difference along a specified axis. |


## Element-wise Functions

### Unary Functions

| status | implementation | Python API | description |
|-|-|-|-|
| [`ExtNum`] | [`abs`] | [`abs`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.abs.html) | Calculates the absolute value for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`acos`] | [`acos`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.acos.html) | Calculates an implementation-dependent approximation of the principal value of the inverse cosine for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`acosh`] | [`acosh`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.acosh.html) | Calculates an implementation-dependent approximation to the inverse hyperbolic cosine for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`asin`] | [`asin`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.asin.html) | Calculates an implementation-dependent approximation of the principal value of the inverse sine for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`asinh`] | [`asinh`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.asinh.html) | Calculates an implementation-dependent approximation to the inverse hyperbolic sine for each element x_i in the input array x. |
| [`ComplexFloat`] | [`atan`] | [`atan`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.atan.html) | Calculates an implementation-dependent approximation of the principal value of the inverse tangent for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`atanh`] | [`atanh`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.atanh.html) | Calculates an implementation-dependent approximation to the inverse hyperbolic tangent for each element x_i of the input array x. |
| [`Not`] | `!`, [`not`] | [`bitwise_invert`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.bitwise_invert.html) | Inverts (flips) each bit for each element x_i of the input array x. |
| [`ExtReal`] | [`ceil`][^4] | [`ceil`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.ceil.html) | Rounds each element x_i of the input array x to the smallest (i.e., closest to -infinity) integer-valued number that is not less than x_i. |
| [`ComplexFloat`] | [`conj`] | [`conj`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.conj.html) | Returns the complex conjugate for each element x_i of the input array x. |
| [`ComplexFloat`] | [`cos`] | [`cos`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.cos.html) | Calculates an implementation-dependent approximation to the cosine for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`cosh`] | [`cosh`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.cosh.html) | Calculates an implementation-dependent approximation to the hyperbolic cosine for each element x_i in the input array x. |
| [`ComplexFloat`] | [`exp`] | [`exp`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.exp.html) | Calculates an implementation-dependent approximation to the exponential function for each element x_i of the input array x (e raised to the power of x_i, where e is the base of the natural logarithm). |
| [`ExtComplexFloat`] | [`expm1`] | [`expm1`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.expm1.html) | Calculates an implementation-dependent approximation to exp(x)-1 for each element x_i of the input array x. |
| [`ExtReal`] | [`floor`][^4] | [`floor`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.floor.html) | Rounds each element x_i of the input array x to the greatest (i.e., closest to +infinity) integer-valued number that is not greater than x_i. |
| [`ExtNum`] | [`imag`] | [`imag`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.imag.html) | Returns the imaginary component of a complex number for each element x_i of the input array x. |
| [`ComplexFloat`] | [`is_finite`] | [`isfinite`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isfinite.html) | Tests each element x_i of the input array x to determine if finite. |
| [`ComplexFloat`] | [`is_inf`] | [`isinf`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isinf.html) | Tests each element x_i of the input array x to determine if equal to positive or negative infinity. |
| [`ComplexFloat`] | [`is_nan`] | [`isnan`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isnan.html) | Tests each element x_i of the input array x to determine whether the element is NaN. |
| [`ComplexFloat`] | [`log`] | [`log`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.log.html) | Calculates an implementation-dependent approximation to the natural (base e) logarithm for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`log1p`] | [`log1p`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.log1p.html) | Calculates an implementation-dependent approximation to log(1+x), where log refers to the natural (base e) logarithm, for each element x_i of the input array x. |
| [`ComplexFloat`] | [`log2`] | [`log2`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.log2.html) | Calculates an implementation-dependent approximation to the base 2 logarithm for each element x_i of the input array x. |
| [`ComplexFloat`] | [`log10`] | [`log10`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.log10.html) | Calculates an implementation-dependent approximation to the base 10 logarithm for each element x_i of the input array x. |
| [`Not`] | [`not`] instead | [`logical_not`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.logical_not.html) | Computes the logical NOT for each element x_i of the input array x. |
| [`ExtNum`] | [`ext_neg`], `-`, [`neg`][^3] | [`negative`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.negative.html) | Computes the numerical negative of each element x_i (i.e., y_i = -x_i) of the input array x. |
| [`Clone`] | [`positive`] | [`positive`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.positive.html) | Computes the numerical positive of each element x_i (i.e., y_i = +x_i) of the input array x. |
| [`ExtNum`] | [`real`] | [`real`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.real.html) | Returns the real component of a complex number for each element x_i of the input array x. |
| [`ComplexFloat`] | [`reciprocal`] | [`reciprocal`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.reciprocal.html) | Returns the reciprocal for each element x_i of the input array x. |
| [`ExtNum`] | [`round`][^4] | [`round`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.round.html) | Rounds each element x_i of the input array x to the nearest integer-valued number. |
| [`ExtNum`] | [`sign`] | [`sign`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.sign.html) | Returns an indication of the sign of a number for each element x_i of the input array x. |
| [`ExtReal`] | [`signbit`] | [`signbit`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.signbit.html) | Determines whether the sign bit is set for each element x_i of the input array x. |
| [`ComplexFloat`] | [`sin`] | [`sin`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.sin.html) | Calculates an implementation-dependent approximation to the sine for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`sinh`] | [`sinh`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.sinh.html) | Calculates an implementation-dependent approximation to the hyperbolic sine for each element x_i of the input array x. |
| [`Num`] | [`square`] | [`square`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.square.html) | Squares each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`sqrt`] | [`sqrt`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.sqrt.html) | Calculates the principal square root for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`tan`] | [`tan`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.tan.html) | Calculates an implementation-dependent approximation to the tangent for each element x_i of the input array x. |
| [`ExtComplexFloat`] | [`tanh`] | [`tanh`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.tanh.html) | Calculates an implementation-dependent approximation to the hyperbolic tangent for each element x_i of the input array x. |
| [`ExtReal`] | [`trunc`][^4] | [`trunc`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.trunc.html) | Rounds each element x_i of the input array x to the nearest integer-valued number that is closer to zero than x_i. |

[^3]: The Array API `negative` / `__neg__` is served by [`ext_neg`] (bound [`ExtNum`]), which also wraps unsigned integers around the two's-complement modulus — NumPy's unary-minus semantics. The operator `-` and [`neg`] (bound [`Neg`]) cover signed integers, floats and complex, but not unsigned dtypes.

[^4]: [`ceil`], [`floor`], [`trunc`] and [`round`] preserve the input data type (the Array API rule "the same data type as `x`"): integers are returned unchanged, and [`round`] additionally accepts complex dtypes, rounding the real and imaginary parts independently.

[^5]: In Rust code, prefer the native operators (`+`, `-`, `*`, `/`, `&`, `|`, `^`, `<<`, `>>`) and the same-dtype functions (`add`, `bitand`, ...); the `ext_*` functions exist for the Array API's mixed-dtype contract, not as the idiomatic rstsr surface. The Array API binary `add` / `subtract` / `multiply` / `divide` and the `bitwise_*` functions promote mixed-dtype operands to their common data type ([`DTypePromoteAPI`], the same rule as NumPy) and compute the result in that type; this is served by the `ext_*` functions ([`ext_add`], [`ext_sub`], [`ext_mul`], [`ext_div`], [`ext_bitand`], [`ext_bitor`], [`ext_bitxor`], [`ext_shl`], [`ext_shr`]) and their associated methods. The Rust operators and same-dtype functions instead require matching operand dtypes and are unaffected. `ext_shl` / `ext_shr` additionally follow the Array API shift rule at the bit-width boundary: a left shift by at least the bit width yields `0`, and a right shift saturates to the sign — unlike Rust's `<<` / `>>`, which mask the amount.

### Binary Functions

| status | implementation | Python API | description |
|-|-|-|-|
| [`Add`] | `+`, [`add`], [`ext_add`][^5] | [`add`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.add.html) | Calculates the sum for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`Float`] | [`atan2`] | [`atan2`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.atan2.html) | Calculates an implementation-dependent approximation of the inverse tangent of the quotient x1/x2, having domain [-infinity, +infinity] x [-infinity, +infinity] (where the x notation denotes the set of ordered pairs of elements (x1_i, x2_i)) and codomain [-π, +π], for each pair of elements (x1_i, x2_i) of the input arrays x1 and x2, respectively. |
| [`BitAnd`] | `&`, [`bitand`], [`ext_bitand`][^5] | [`bitwise_and`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.bitwise_and.html) | Computes the bitwise AND of the underlying binary representation of each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`Shl`] | `<<`, [`shl`], [`ext_shl`][^5] | [`bitwise_left_shift`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.bitwise_left_shift.html) | Shifts the bits of each element x1_i of the input array x1 to the left by appending x2_i (i.e., the respective element in the input array x2) zeros to the right of x1_i. |
| [`BitOr`] | `\|`, [`bitor`], [`ext_bitor`][^5] | [`bitwise_or`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.bitwise_or.html) | Computes the bitwise OR of the underlying binary representation of each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`Shr`] | `>>`, [`shr`], [`ext_shr`][^5] | [`bitwise_right_shift`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.bitwise_right_shift.html) | Shifts the bits of each element x1_i of the input array x1 to the right according to the respective element x2_i of the input array x2. |
| [`BitXor`] | `^`, [`bitxor`], [`ext_bitxor`][^5] | [`bitwise_xor`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.bitwise_xor.html) | Computes the bitwise XOR of the underlying binary representation of each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`Float`] | [`copysign`] | [`copysign`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.copysign.html) | Composes a floating-point value with the magnitude of x1_i and the sign of x2_i for each element of the input array x1. |
| [`Div`] | `/`, [`div`], [`ext_div`][^5] | [`divide`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.divide.html) | Calculates the division of each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`PartialEq`] | [`eq`], [`equal`] | [`equal`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.equal.html) | Computes the truth value of x1_i == x2_i for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`ExtReal`] | [`floor_divide`] | [`floor_divide`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.floor_divide.html) | Rounds the result of dividing each element x1_i of the input array x1 by the respective element x2_i of the input array x2 to the greatest (i.e., closest to +infinity) integer-value number that is not greater than the division result. |
| [`PartialOrd`] | [`gt`], [`greater`] | [`greater`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.greater.html) | Computes the truth value of x1_i > x2_i for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`PartialOrd`] | [`ge`], [`greater_equal`] | [`greater_equal`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.greater_equal.html) | Computes the truth value of x1_i >= x2_i for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`Float`] | [`hypot`] | [`hypot`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.hypot.html) | Computes the square root of the sum of squares for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`PartialOrd`] | [`lt`], [`less`] | [`less`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.less.html) | Computes the truth value of x1_i < x2_i for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`PartialOrd`] | [`le`], [`less_equal`] | [`less_equal`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.less_equal.html) | Computes the truth value of x1_i <= x2_i for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`ComplexFloat`] | [`log_add_exp`] | [`logaddexp`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.logaddexp.html) | Calculates the logarithm of the sum of exponentiations log(exp(x1) + exp(x2)) for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| | [`bitand`] instead | [`logical_and`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.logical_and.html) | Computes the logical AND for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| | [`bitor`] instead | [`logical_or`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.logical_or.html) | Computes the logical OR for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| | [`bitxor`] instead | [`logical_xor`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.logical_xor.html) | Computes the logical XOR for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`ExtReal`] | [`maximum`] | [`maximum`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.maximum.html) | Computes the maximum value for each element x1_i of the input array x1 relative to the respective element x2_i of the input array x2. |
| [`ExtReal`] | [`minimum`] | [`minimum`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.minimum.html) | Computes the minimum value for each element x1_i of the input array x1 relative to the respective element x2_i of the input array x2. |
| [`Mul`] | [`mul`], [`ext_mul`][^5] | [`multiply`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.multiply.html) | Calculates the product for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`ExtFloat`] | [`nextafter`] | [`nextafter`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.nextafter.html) | Returns the next representable floating-point value for each element x1_i of the input array x1 in the direction of the respective element x2_i of the input array x2. |
| [`PartialEq`] | [`ne`], [`not_equal`] | [`not_equal`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.not_equal.html) | Computes the truth value of x1_i != x2_i for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |
| [`ExtNum`] | [`pow`] | [`pow`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.pow.html) | Calculates an implementation-dependent approximation of exponentiation by raising each element x1_i (the base) of the input array x1 to the power of x2_i (the exponent), where x2_i is the corresponding element of the input array x2. |
| [`Rem`] | [`rt::rem`][^2] | [`remainder`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.remainder.html) | Returns the remainder of division for each element x1_i of the input array x1 and the respective element x2_i of the input array x2. |
| [`Sub`] | `-`, [`sub`], [`ext_sub`][^5] | [`subtract`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.subtract.html) | Calculates the difference for each element x1_i of the input array x1 with the respective element x2_i of the input array x2. |

### Other functions

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`clip`] | [`clip`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.clip.html) | Clamps each element `x_i` of the input array `x` to the range `[min, max]`. |

## Constants

| status | implementation | Python API | description |
|-|-|-|-|
| Y | [`core::f64::consts::E`] | [`e`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.constants.e.html) | IEEE 754 floating-point representation of Euler's constant. |
| Y | [`f64::INFINITY`] | [`inf`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.constants.inf.html) | IEEE 754 floating-point representation of (positive) infinity. |
| Y | [`f64::NAN`] | [`nan`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.constants.nan.html) | IEEE 754 floating-point representation of Not a Number (`NaN`). |
| Y | [`Indexer::Insert`] | [`newaxis`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.constants.newaxis.html) | An alias for `None` which is useful for indexing arrays. |
| Y | [`core::f64::consts::PI`] | [`pi`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.constants.pi.html) | IEEE 754 floating-point representation of the mathematical constant `π`. |

## Other Dropped Specifications

We decide to **drop** some supports in Python Array API:
- **Reflected (swapped) operands.** A typical function in python is [`__radd__`](https://docs.python.org/3/reference/datamodel.html#object.__radd__). Reflected operands are not easy to be implemented in rust. I believe that in python, this is realized by checking dynamic object type; this is not friendly to language that requires compilation.
- **Functions related to Python Array API namespace.** These routines are mostly for forcing other python packages to be compatible to Python Array API. This is not possible for another language currently. (DLPack interop itself is not dropped: it is available behind the `dlpack` cargo feature of the `rstsr` facade crate; see `from_dlpack` above.)
