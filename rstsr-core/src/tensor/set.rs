//! Set-function tensor API: the [`unique_*`](unique_values) family and
//! [`isin`], with named multi-output structs.

use crate::prelude_dev::*;

/* #region unique output structs */

/// Output of [`unique_counts`]: unique values and their multiplicities.
///
/// Both fields are fresh 1-D tensors in the device default order (offset 0); `values`
/// follows the [`unique_values`] ordering contract and `counts` is aligned with it.
/// Converts into and from a plain `(values, counts)` tuple (both directions
/// through [`From`]).
pub struct UniqueCounts<T, B>
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    /// Unique values (ascending for orderable dtypes; first-occurrence order for
    /// complex — the [`unique_values`] ordering contract, including NaN/±0 handling).
    pub values: Tensor<T, B, IxD>,
    /// Multiplicity of each unique value, aligned with [`Self::values`].
    pub counts: Tensor<usize, B, IxD>,
}

impl<T, B> From<UniqueCounts<T, B>> for (Tensor<T, B, IxD>, Tensor<usize, B, IxD>)
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    fn from(value: UniqueCounts<T, B>) -> Self {
        (value.values, value.counts)
    }
}

impl<T, B> From<(Tensor<T, B, IxD>, Tensor<usize, B, IxD>)> for UniqueCounts<T, B>
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    fn from(value: (Tensor<T, B, IxD>, Tensor<usize, B, IxD>)) -> Self {
        Self { values: value.0, counts: value.1 }
    }
}

/// Output of [`unique_inverse`]: unique values and the inverse mapping.
///
/// Both fields are fresh tensors in the device default order (offset 0):
/// `values` is 1-D and `inverse_indices` has the input shape. `values` follows the
/// [`unique_values`] ordering contract; `inverse_indices` holds, for every input
/// element in the visit sequence, the index of its unique entry (merged ±0 map to
/// the single shared zero slot, which keeps the first-seen encoding; NaN entries are
/// distinct; complex slots follow first-occurrence order).
/// Converts into and from a plain `(values, inverse_indices)` tuple (both
/// directions through [`From`]).
pub struct UniqueInverse<T, B>
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    /// Unique values (ascending for orderable dtypes; first-occurrence order for
    /// complex — the [`unique_values`] ordering contract, including NaN/±0 handling).
    pub values: Tensor<T, B, IxD>,
    /// For every input element (in the device default-order visit sequence), the
    /// index of its unique entry; shape equals the input shape. NaN entries are
    /// distinct; merged ±0 map to the single shared zero slot, which keeps the
    /// first-seen encoding; complex slots follow first-occurrence order.
    pub inverse_indices: Tensor<usize, B, IxD>,
}

impl<T, B> From<UniqueInverse<T, B>> for (Tensor<T, B, IxD>, Tensor<usize, B, IxD>)
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    fn from(value: UniqueInverse<T, B>) -> Self {
        (value.values, value.inverse_indices)
    }
}

impl<T, B> From<(Tensor<T, B, IxD>, Tensor<usize, B, IxD>)> for UniqueInverse<T, B>
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    fn from(value: (Tensor<T, B, IxD>, Tensor<usize, B, IxD>)) -> Self {
        Self { values: value.0, inverse_indices: value.1 }
    }
}

/// Output of [`unique_all`].
///
/// All four fields are fresh tensors in the device default order (offset 0):
/// `values`, `indices` and `counts` are 1-D with the same length `u`, while
/// `inverse_indices` has the input shape. `values` follows the [`unique_values`]
/// ordering contract; `indices` holds flat visit positions of first occurrences;
/// `inverse_indices` maps every visit position to its unique slot; `counts` is
/// aligned with `values`. For orderable dtypes the finite ascending sequence is
/// order-independent, while kept ±0 encoding, NaN tail order, `indices` and
/// NaN/complex inverse slots follow the visit sequence; complex outputs follow
/// first-occurrence visit order.
/// Converts into and from a plain `(values, indices, inverse_indices,
/// counts)` tuple (both directions through [`From`]).
pub struct UniqueAll<T, B>
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    /// Unique values (ascending for orderable dtypes; first-occurrence order for
    /// complex — the [`unique_values`] ordering contract, including NaN/±0 handling).
    pub values: Tensor<T, B, IxD>,
    /// First-occurrence flat index of each unique value (the visit position under
    /// the device default order); `values[j]` is the value at visit position
    /// `indices[j]`.
    pub indices: Tensor<usize, B, IxD>,
    /// Unique-entry index for every input element (input's shape; visit-order
    /// slots as in [`UniqueInverse::inverse_indices`]).
    pub inverse_indices: Tensor<usize, B, IxD>,
    /// Multiplicity of each unique value, aligned with [`Self::values`].
    pub counts: Tensor<usize, B, IxD>,
}

#[allow(clippy::type_complexity)]
impl<T, B> From<UniqueAll<T, B>>
    for (Tensor<T, B, IxD>, Tensor<usize, B, IxD>, Tensor<usize, B, IxD>, Tensor<usize, B, IxD>)
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    fn from(value: UniqueAll<T, B>) -> Self {
        (value.values, value.indices, value.inverse_indices, value.counts)
    }
}

#[allow(clippy::type_complexity)]
impl<T, B> From<(Tensor<T, B, IxD>, Tensor<usize, B, IxD>, Tensor<usize, B, IxD>, Tensor<usize, B, IxD>)>
    for UniqueAll<T, B>
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    fn from(value: (Tensor<T, B, IxD>, Tensor<usize, B, IxD>, Tensor<usize, B, IxD>, Tensor<usize, B, IxD>)) -> Self {
        Self { values: value.0, indices: value.1, inverse_indices: value.2, counts: value.3 }
    }
}

/* #endregion */

/* #region shared implementation */

#[allow(clippy::type_complexity)]
fn unique_impl<T, B, D>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>,
    with_all: bool,
) -> Result<(
    usize,
    Tensor<T, B, IxD>,
    Option<Tensor<usize, B, IxD>>,
    Option<Tensor<usize, B, IxD>>,
    Option<Tensor<usize, B, IxD>>,
)>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    let tensor = tensor.view();
    let device = tensor.device().clone();
    let n = tensor.size();
    // caller-allocated scratch of the input's count; the kernels return the
    // unique count and the tensor level truncates
    let values_layout = vec![n].new_contig(None, device.default_order());
    let (v_max,) = (values_layout.bounds_index()?.1,);
    let mut values = device.uninit_impl(v_max)?;
    if !with_all {
        let u = device.unique_values(tensor.raw(), tensor.layout(), values.raw_mut())?;
        // SAFETY: the device impl truncated the raw Vec to the `u` written
        // entries before returning (OpUniqueAPI contract).
        let storage = unsafe { <B as DeviceCreationAnyAPI<T>>::assume_init_impl(values)? };
        let t = Tensor::new_f(storage, vec![u].new_contig(None, device.default_order()))?;
        return Ok((u, t, None, None, None));
    }
    let mut indices = device.uninit_impl(v_max)?;
    let mut inverse = device.uninit_impl(v_max)?;
    let mut counts = device.uninit_impl(v_max)?;
    let u = device.unique_all(
        tensor.raw(),
        tensor.layout(),
        values.raw_mut(),
        indices.raw_mut(),
        inverse.raw_mut(),
        counts.raw_mut(),
    )?;
    // SAFETY: the device impl truncated values/indices/counts to the `u`
    // written entries and inverse to `n` (OpUniqueAPI contract).
    let values_t = Tensor::new_f(
        unsafe { <B as DeviceCreationAnyAPI<T>>::assume_init_impl(values)? },
        vec![u].new_contig(None, device.default_order()),
    )?;
    let indices_t = Tensor::new_f(
        unsafe { <B as DeviceCreationAnyAPI<usize>>::assume_init_impl(indices)? },
        vec![u].new_contig(None, device.default_order()),
    )?;
    let shape_in: Vec<usize> = tensor.shape().as_ref().to_vec();
    // inverse is written in the device-order visit sequence → matching contig layout
    let inverse_t = Tensor::new_f(
        unsafe { <B as DeviceCreationAnyAPI<usize>>::assume_init_impl(inverse)? },
        shape_in.new_contig(None, device.default_order()),
    )?;
    let counts_t = Tensor::new_f(
        unsafe { <B as DeviceCreationAnyAPI<usize>>::assume_init_impl(counts)? },
        vec![u].new_contig(None, device.default_order()),
    )?;
    Ok((u, values_t, Some(indices_t), Some(inverse_t), Some(counts_t)))
}

/* #endregion */

/* #region unique_values */

/// Returns the unique values of a tensor.
///
/// See also [`unique_values`].
pub fn unique_values_f<T, B, D>(tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>) -> Result<Tensor<T, B, IxD>>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    let (_, values, _, _, _) = unique_impl(tensor, false)?;
    Ok(values)
}

/// Returns the unique values of the flattened tensor.
///
/// The output is a fresh 1-D tensor (offset 0, contiguous in the device default
/// order) whose length `u` is data-dependent; the input is read through its layout
/// and never modified. Ordering and special-value handling depend on the dtype:
///
/// - **Orderable dtypes** (`bool`, the ten signed/unsigned integer types through 64 bits plus
///   CPU-only `i128`/`u128`, `f32`/`f64`, and `f16`/`bf16` on `DeviceCpuSerial` and CUDA/HIP)
///   return values in ascending order (NumPy parity), with equal duplicates merged and ties
///   resolved by first occurrence. NaNs are distinct entries appended after all non-NaN values in
///   first-occurrence visit order, preserving their raw bits. Signed zeros (`+0.0`/`-0.0`) merge
///   into a single shared zero slot, keeping the first-seen raw encoding.
/// - **Complex dtypes** (`c32`/`c64`) have no ascending order and return values in first-occurrence
///   order over the visit sequence. Componentwise signed zeros merge keeping the first-seen
///   component bits; a NaN-bearing value (any NaN component) is unequal to every value including
///   itself, so each occurrence is a distinct entry in visit order.
///
/// For orderable dtypes the finite ascending sequence is value-defined and identical
/// under both default orders, while the kept signed-zero encoding and NaN tail order
/// follow the visit sequence. For complex dtypes the values sequence itself follows
/// the visit sequence and may differ between [`RowMajor`] and [`ColMajor`].
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// For orderable dtypes the finite ascending sequence is defined by value and is
/// identical under both orders; the first-occurrence order for complex dtypes, and
/// which signed-zero encoding is kept or which NaN payload appears where, follow the
/// device default order — row-major under [`RowMajor`], column-major under
/// [`ColMajor`] — and may differ between the two orders.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Shapes, dtypes and backends
///
/// Inputs may have any rank and valid layout, including 0-D scalars, empty shapes,
/// transposed, negative-stride, nonzero-offset, stepped and stride-0 broadcast
/// views; an empty input returns a length-0 output. CPU devices cover `bool`, the ten
/// signed/unsigned integer types through 64 bits, `f32`/`f64`, `f16`/`bf16`,
/// `i128`/`u128`, the complex pairs and custom `PartialEq` types. CUDA/HIP support
/// the 17 `CudaSortCmp` dtypes (`bool`, ten integer types through 64 bits,
/// `f32`/`f64`, `f16`/`bf16`, `c32`/`c64`); `i128`/`u128` and custom `PartialEq`
/// types are compile-time absent there with no runtime fallback. `f16`/`bf16` on
/// CUDA/HIP match `DeviceCpuSerial` (ascending), while `DeviceFaer`/`DeviceOpenBLAS`
/// currently return first-occurrence order for half/bf16. Half/bf16 coverage is
/// device-only (`entry_develop`; no shared-row half cells).
///
/// # Costs and synchronization
///
/// CPU devices keep their existing unique implementation unchanged. On CUDA/HIP,
/// `unique_values` gathers the visit order into device scratch, argsorts it, scans
/// flags/totals, reads back one bounded count block (`8 * (grid + 1)` bytes, at most
/// 2056 bytes, independent of `u`, never output-sized) and blocks once on the execution stream to
/// validate `u`; `n == 0` performs no readback, sync or launch. The final direct-emit
/// tail may still be in flight on return, so synchronize (or host-read) outputs before
/// relying on them. Scratch is `O(n)` plus the shared argsort and, for complex, only
/// `O(u)` prepass/second-argsort scratch (`first_pos` reused as `rank`; the `O(n)`
/// inverse output is written directly once; no complex `O(n)` scratch); all device buffer
/// allocations, kernel loads, and complex prepass/second argsort/rank occur before
/// output guards, and pre-guard final-source scratch is released stream-ordered after
/// the final emit. Orderable inputs use 5 device launches and complex inputs use 8 for
/// both `unique_values` and `unique_all` (complex `unique_values` adds one launch over
/// the former 7-launch route; `unique_all` keeps its former 8-launch count), with the
/// same single readback and no added host sync; see
/// [`OpUniqueAPI`] for the full route, direct
/// validation order, cost and postcondition contract. There is no host fallback and
/// no throughput claim.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny): the input tensor.
///
/// # Returns
///
/// - [`Tensor<T, B, IxD>`][`Tensor`]: unique values, 1-D.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([3, 1, 3, 2, 1], &device);
/// println!("{}", rt::unique_values(&a));
/// // [ 1 2 3]
/// # assert_eq!(format!("{}", rt::unique_values(&a)), "[ 1 2 3]");
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// For orderable dtypes the values are ascending in both orders; for other
/// dtypes (here complex) the first-occurrence sequence follows the device
/// order. Both constructions below build the same logical tensor
/// `[[0 1 0] [2 0 2]]` (`into_shape` fills in the device order):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # use num::Complex;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let c = |v: f64| Complex::new(v, 0.0);
/// let a = rt::asarray((vec![c(0.), c(1.), c(0.), c(2.), c(0.), c(2.)], &device)).into_shape([2, 3]);
/// println!("{}", rt::unique_values(&a));
/// // [ 0+0i 1+0i 2+0i]
///
/// device.set_default_order(ColMajor);
/// let a = rt::asarray((vec![c(0.), c(2.), c(1.), c(0.), c(0.), c(2.)], &device)).into_shape([2, 3]);
/// println!("{}", rt::unique_values(&a));
/// // [ 0+0i 2+0i 1+0i]
/// # assert_eq!(rt::unique_values(&a).to_vec(), vec![c(0.), c(2.), c(1.)]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `unique_values(x, /)` ([`unique_values`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_values.html))
/// - NumPy: `numpy.unique(x)` ([`numpy.unique`](https://numpy.org/doc/stable/reference/generated/numpy.unique.html))
/// - RSTSR: `rt::unique_values(tensor)`
///
/// Ordering note: on CUDA/HIP and `DeviceCpuSerial`, rstsr returns ascending order for
/// orderable scalar dtypes (bool/integers/real floats, including CPU-only `i128`/`u128`,
/// and half/bf16 on those backends); `DeviceFaer`/`DeviceOpenBLAS` currently return
/// first-occurrence order for half/bf16 (see above). Complex uses first-occurrence
/// order. This matches `numpy.unique` but not the array-api aliases
/// (`numpy.unique_values`/`unique_all`/...), which since NumPy 2.3 do not
/// guarantee an order. NaNs are distinct entries (parity with the array-api
/// aliases, which pass `equal_nan=False`; differs from `numpy.unique`, which
/// collapses them into one entry).
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`unique_values`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_values.html)
/// - NumPy: [`numpy.unique`](https://numpy.org/doc/stable/reference/generated/numpy.unique.html)
///
/// ## Related functions in RSTSR
///
/// - [`unique_counts`], [`unique_inverse`], [`unique_all`]: the same ordering with auxiliary
///   fields.
/// - [`isin`]: element membership against another tensor.
///
/// ## Variants of this function
///
/// - [`unique_values_f`]: fallible version.
/// - [`TensorAny::unique_values`]: associated method.
/// - [`TensorAny::unique_values_f`]: associated fallible method.
pub fn unique_values<T, B, D>(tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>) -> Tensor<T, B, IxD>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    unique_values_f(tensor).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    /// Returns the unique values of a tensor.
    ///
    /// See also [`unique_values`].
    pub fn unique_values_f(&self) -> Result<Tensor<T, B, IxD>> {
        unique_values_f(self)
    }

    /// Returns the unique values of a tensor.
    ///
    /// See also [`unique_values`].
    pub fn unique_values(&self) -> Tensor<T, B, IxD> {
        unique_values_f(self).rstsr_unwrap()
    }
}
/* #endregion */

/* #region unique_counts */

/// Returns the unique values of a tensor and their counts.
///
/// See also [`unique_counts`].
pub fn unique_counts_f<T, B, D>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>,
) -> Result<UniqueCounts<T, B>>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    let (_, values, _, _, counts) = unique_impl(tensor, true)?;
    Ok(UniqueCounts { values, counts: counts.expect("unique_all returns counts") })
}

/// Returns the unique values of the flattened tensor and, for each, the
/// number of times it appears. Values follow the [`unique_values`]
/// ordering contract; `counts` is aligned with `values` (1-D, same length) and
/// counts multiplicities in the input's device default-order visit sequence. Both
/// outputs are fresh default-order contiguous 1-D tensors with offset 0; 0-D and
/// empty inputs are accepted (an empty input gives two length-0 outputs).
///
/// `unique_counts` is derived from `unique_all` at the tensor level: it allocates all
/// four output buffers transiently and returns `values` and `counts`, dropping
/// `indices` and `inverse_indices`. Its device cost, bounded count readback, blocking
/// sync and asynchronous tail therefore match [`unique_all`]; ordering, NaN/±0/
/// complex, dtype and half/bf16 backend behavior match [`unique_values`]. See
/// [`OpUniqueAPI`] for the full device contract.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// For orderable dtypes the finite ascending sequence is defined by value and is
/// identical under both orders; the kept ±0 encoding, NaN tail order and complex
/// first-occurrence sequence (and therefore the aligned counts order) follow the
/// device default order — row-major under [`RowMajor`], column-major under
/// [`ColMajor`] — and may differ between the two orders.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny): the input tensor.
///
/// # Returns
///
/// - [`UniqueCounts<T, B>`][`UniqueCounts`]: `values` (1-D) and `counts` (1-D, same length);
///   converts into a `(values, counts)` tuple and back through [`From`].
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([3, 1, 3, 2, 1], &device);
/// let res = rt::unique_counts(&a);
/// println!("{}", res.values);
/// // [ 1 2 3]
/// println!("{}", res.counts);
/// // [ 2 1 2]
///
/// // the result struct converts into a plain `(values, counts)` tuple:
/// let (values, counts) = res.into();
/// println!("{}", values);
/// // [ 1 2 3]
/// println!("{}", counts);
/// // [ 2 1 2]
/// # assert_eq!(format!("{}", values), "[ 1 2 3]");
/// # assert_eq!(format!("{}", counts), "[ 2 1 2]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `unique_counts(x, /)` ([`unique_counts`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_counts.html))
/// - NumPy: `numpy.unique(x, return_counts=True)`
/// - RSTSR: `rt::unique_counts(tensor)`
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`unique_counts`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_counts.html)
/// - NumPy: [`numpy.unique`](https://numpy.org/doc/stable/reference/generated/numpy.unique.html)
///   (`return_counts=True`)
///
/// ## Related functions in RSTSR
///
/// - [`unique_values`]: the values alone.
/// - [`unique_inverse`], [`unique_all`]: other auxiliary fields.
///
/// ## Variants of this function
///
/// - [`unique_counts_f`]: fallible version.
/// - [`TensorAny::unique_counts`]: associated method.
/// - [`TensorAny::unique_counts_f`]: associated fallible method.
pub fn unique_counts<T, B, D>(tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>) -> UniqueCounts<T, B>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    unique_counts_f(tensor).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    /// Returns the unique values of a tensor and their counts.
    ///
    /// See also [`unique_counts`].
    pub fn unique_counts_f(&self) -> Result<UniqueCounts<T, B>> {
        unique_counts_f(self)
    }

    /// Returns the unique values of a tensor and their counts.
    ///
    /// See also [`unique_counts`].
    pub fn unique_counts(&self) -> UniqueCounts<T, B> {
        unique_counts_f(self).rstsr_unwrap()
    }
}
/* #endregion */

/* #region unique_inverse */

/// Returns the unique values of a tensor and the inverse mapping.
///
/// See also [`unique_inverse`].
pub fn unique_inverse_f<T, B, D>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>,
) -> Result<UniqueInverse<T, B>>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    let (_, values, _, inverse, _) = unique_impl(tensor, true)?;
    Ok(UniqueInverse { values, inverse_indices: inverse.expect("unique_all returns inverse") })
}

/// Returns the unique values of the flattened tensor and, for every input
/// element, the index of its unique entry. Values follow the [`unique_values`]
/// ordering contract; `inverse_indices` is a fresh tensor with the input's shape,
/// offset 0 and default-order contiguous strides (the input's visit layout).
///
/// For every visit position `t`, `inverse_indices[t]` is the unique slot of that
/// element, so `values[inverse_indices[t]]` reconstructs the visit value. NaN
/// entries are distinct (each occurrence is its own slot); for orderable dtypes,
/// merged ±0 map to the single shared zero slot, which keeps the first-seen encoding;
/// for complex dtypes finite duplicates and componentwise signed zeros merge,
/// NaN-bearing entries stay distinct, and slots follow first-occurrence visit order.
/// `values` and the inverse slots therefore follow the dtype ordering contract of
/// [`unique_values`].
///
/// `unique_inverse` is derived from `unique_all` at the tensor level: it allocates
/// all four output buffers transiently and returns `values` and `inverse_indices`,
/// dropping `indices` and `counts`. Its device cost, bounded count readback, blocking
/// sync and asynchronous tail match [`unique_all`]; dtype and half/bf16 backend
/// behavior match [`unique_values`]. See
/// [`OpUniqueAPI`] for the full device contract.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// For orderable dtypes the finite ascending sequence of `values` is defined by
/// value and is identical under both orders; the kept ±0 encoding, NaN slots,
/// complex first-occurrence slots and the memory arrangement of `inverse_indices`
/// follow the device default order — row-major under [`RowMajor`], column-major
/// under [`ColMajor`] — and may differ between the two orders.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny): the input tensor.
///
/// # Returns
///
/// - [`UniqueInverse<T, B>`][`UniqueInverse`]: `values` (1-D) and `inverse_indices` (input's
///   shape); converts into a `(values, inverse_indices)` tuple and back through [`From`].
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([3, 1, 3], &device);
/// let res = rt::unique_inverse(&a);
/// println!("{}", res.values);
/// // [ 1 3]
/// println!("{}", res.inverse_indices);
/// // [ 1 0 1]
///
/// // the result struct converts into a plain tuple:
/// let (values, inverse_indices) = res.into();
/// # assert_eq!(format!("{}", values), "[ 1 3]");
/// # assert_eq!(format!("{}", inverse_indices), "[ 1 0 1]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `unique_inverse(x, /)` ([`unique_inverse`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_inverse.html))
/// - NumPy: `numpy.unique(x, return_inverse=True)` — NumPy flattens `inverse_indices`; the
///   array-api standard keeps the input shape (rstsr follows the standard).
/// - RSTSR: `rt::unique_inverse(tensor)`
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`unique_inverse`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_inverse.html)
/// - NumPy: [`numpy.unique`](https://numpy.org/doc/stable/reference/generated/numpy.unique.html)
///   (`return_inverse=True`)
///
/// ## Related functions in RSTSR
///
/// - [`unique_values`]: the values alone.
/// - [`unique_counts`], [`unique_all`]: other auxiliary fields.
///
/// ## Variants of this function
///
/// - [`unique_inverse_f`]: fallible version.
/// - [`TensorAny::unique_inverse`]: associated method.
/// - [`TensorAny::unique_inverse_f`]: associated fallible method.
pub fn unique_inverse<T, B, D>(tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>) -> UniqueInverse<T, B>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    unique_inverse_f(tensor).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    /// Returns the unique values of a tensor and the inverse mapping.
    ///
    /// See also [`unique_inverse`].
    pub fn unique_inverse_f(&self) -> Result<UniqueInverse<T, B>> {
        unique_inverse_f(self)
    }

    /// Returns the unique values of a tensor and the inverse mapping.
    ///
    /// See also [`unique_inverse`].
    pub fn unique_inverse(&self) -> UniqueInverse<T, B> {
        unique_inverse_f(self).rstsr_unwrap()
    }
}
/* #endregion */

/* #region unique_all */

/// Returns the unique values, first-occurrence indices, inverse mapping,
/// and counts of a tensor.
///
/// See also [`unique_all`].
pub fn unique_all_f<T, B, D>(tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>) -> Result<UniqueAll<T, B>>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    let (_, values, indices, inverse, counts) = unique_impl(tensor, true)?;
    Ok(UniqueAll {
        values,
        indices: indices.expect("unique_all returns indices"),
        inverse_indices: inverse.expect("unique_all returns inverse"),
        counts: counts.expect("unique_all returns counts"),
    })
}

/// Returns the unique values, first-occurrence flat indices, the inverse mapping,
/// and multiplicities. The four outputs are produced by one `unique_all` device
/// call; on CUDA/HIP that call uses multiple device passes (gather, argsort, flags,
/// scan, orderable emit or complex prepass/second argsort/rank/direct final emit) and
/// one bounded count readback with a blocking host sync. The readback is not
/// output-sized. It is not a single pass and is not host-synchronization-free for
/// nonempty inputs. `n == 0` performs no readback, sync or launch. The final
/// direct-emit tail may still be in flight on return, so synchronize
/// or host-read outputs before relying on them. Ordering, NaN/±0, complex, dtype and
/// half/bf16 backend behavior match [`unique_values`]; the full CUDA/HIP route, cost,
/// scratch and direct-call contract are on
/// [`OpUniqueAPI`].
///
/// # Fields and layout
///
/// All four outputs are fresh default-order contiguous tensors with offset 0:
/// `values`, `indices` and `counts` are 1-D with the same length `u` (the unique
/// count), and `inverse_indices` has the input's shape with default-order contiguous
/// strides. For every unique entry `j`, `values[j]` is the value at visit position
/// `indices[j]` (its first occurrence), and `counts[j]` is its multiplicity; every
/// input visit position `t` maps to `inverse_indices[t]`, and
/// `values[inverse_indices[t]]` reconstructs that visit value. NaN entries are
/// distinct; for orderable dtypes, merged ±0 map to the single shared zero slot,
/// which keeps the first-seen encoding; for complex dtypes finite duplicates merge,
/// componentwise signed zeros merge first-seen, and NaN-bearing entries stay
/// distinct. 0-D and empty inputs are accepted (empty gives length-0
/// `values`/`indices`/`counts` and an empty inverse with the input shape).
///
/// # Ordering and backends
///
/// For orderable dtypes the finite ascending sequence is value-defined and identical
/// under both default orders, while kept ±0 encoding, NaN tail order, `indices` and
/// NaN/complex inverse slots follow the device default-order visit sequence. For
/// complex dtypes values, indices, counts order and inverse slots all follow
/// first-occurrence visit order and may differ between [`RowMajor`] and [`ColMajor`].
/// CPU and CUDA/HIP dtype sets match [`unique_values`]: the 17 CUDA/HIP types include
/// `f16`/`bf16` and complex, while `i128`/`u128` and custom `PartialEq` types are
/// CPU-only. `f16`/`bf16` on CUDA/HIP match `DeviceCpuSerial` (ascending), whereas
/// `DeviceFaer`/`DeviceOpenBLAS` currently return first-occurrence order for
/// half/bf16. Half/bf16 coverage is device-only (`entry_develop`; no shared-row half
/// cells).
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// For orderable dtypes the finite ascending sequence of `values` is defined by
/// value and is identical under both orders; the kept ±0 encoding, NaN tail order,
/// `indices` (flat position in the device default order), NaN/complex inverse slots,
/// the complex first-occurrence sequence and the memory arrangement of
/// `inverse_indices` follow the device default order — row-major under [`RowMajor`],
/// column-major under [`ColMajor`] — and may differ between the two orders.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny): the input tensor.
///
/// # Returns
///
/// - [`UniqueAll<T, B>`][`UniqueAll`]: fields `values`, `indices`, `inverse_indices`, `counts`;
///   converts into a `(values, indices, inverse_indices, counts)` tuple and back through [`From`].
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([3, 1, 3], &device);
/// let res = rt::unique_all(&a);
/// println!("{}", res.values);
/// // [ 1 3]
/// println!("{}", res.indices);
/// // [ 1 0]
/// println!("{}", res.inverse_indices);
/// // [ 1 0 1]
/// println!("{}", res.counts);
/// // [ 1 2]
///
/// // the result struct converts into a plain 4-tuple:
/// let (values, indices, inverse_indices, counts) = res.into();
/// # assert_eq!(format!("{}", values), "[ 1 3]");
/// # assert_eq!(format!("{}", indices), "[ 1 0]");
/// # assert_eq!(format!("{}", inverse_indices), "[ 1 0 1]");
/// # assert_eq!(format!("{}", counts), "[ 1 2]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `unique_all(x, /)` returning a namedtuple with fields
///   `values`, `indices`, `inverse_indices`, `counts`
///   ([`unique_all`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_all.html))
/// - NumPy: `numpy.unique(x, return_index=True, return_inverse=True, return_counts=True)` — NumPy's
///   `indices` refer to the *sorted* unique sequence; rstsr refers to the first-occurrence
///   sequence.
/// - RSTSR: `rt::unique_all(tensor)`
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`unique_all`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_all.html)
/// - NumPy: [`numpy.unique`](https://numpy.org/doc/stable/reference/generated/numpy.unique.html)
///   (`return_index=True, return_inverse=True, return_counts=True`)
///
/// ## Related functions in RSTSR
///
/// - [`unique_values`]: the values alone.
/// - [`unique_counts`], [`unique_inverse`]: other auxiliary fields.
///
/// ## Variants of this function
///
/// - [`unique_all_f`]: fallible version.
/// - [`TensorAny::unique_all`]: associated method.
/// - [`TensorAny::unique_all_f`]: associated fallible method.
pub fn unique_all<T, B, D>(tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>) -> UniqueAll<T, B>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    unique_all_f(tensor).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + OpUniqueAPI<T, D>,
{
    /// Returns the unique values of a tensor with all auxiliary fields.
    ///
    /// See also [`unique_all`].
    pub fn unique_all_f(&self) -> Result<UniqueAll<T, B>> {
        unique_all_f(self)
    }

    /// Returns the unique values of a tensor with all auxiliary fields.
    ///
    /// See also [`unique_all`].
    pub fn unique_all(&self) -> UniqueAll<T, B> {
        unique_all_f(self).rstsr_unwrap()
    }
}
/* #endregion */

/* #region isin */

/// Element membership of `x1` in `x2`.
///
/// See also [`isin`].
pub fn isin_f<T, B, D1, D2>(
    x1: impl TensorViewAPI<Type = T, Backend = B, Dim = D1>,
    x2: impl TensorViewAPI<Type = T, Backend = B, Dim = D2>,
    invert: bool,
) -> Result<Tensor<bool, B, IxD>>
where
    D1: DimAPI,
    D2: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<bool>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceRawAPI<MaybeUninit<bool>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceCreationAnyAPI<bool>
        + OpIsinAPI<T, D1>,
{
    let (x1, x2) = (x1.view(), x2.view());
    let device = x1.device().clone();
    rstsr_assert!(device.same_device(x2.device()), DeviceMismatch, "isin requires x1 and x2 on the same device.")?;
    let l2: Layout<IxD> = x2.layout().to_dim()?;
    let (storage, layout) = device.isin(x1.raw(), x1.layout(), x2.raw(), &l2, invert)?;
    Tensor::new_f(storage, layout)
}

/// Calculates the element-wise membership of `x1` in `x2`: the output is
/// `true` where an element of `x1` appears in `x2` (and inverted with
/// `invert = true`). Output shape equals `x1`'s shape; `x2` may have any shape
/// or rank, and the operands are never broadcast against each other. Membership
/// is value equality, so a NaN (or NaN-bearing complex) element is never a
/// member, even of a set containing NaN (NumPy parity).
///
/// The result is a fresh `bool` tensor in the device default order with offset
/// 0; it never inherits either input's layout. 0-D and empty `x1` shapes are
/// preserved. CUDA/HIP direct device-trait calls accept huge-empty shapes without
/// multiplying dimensions; CPU direct calls and tensor construction (including
/// this API) require a representable checked size. Membership is
/// order-independent: the logical output values are identical under both default
/// orders.
///
/// This function behaves identically under [`RowMajor`] and [`ColMajor`] device
/// default orders. (Only the memory arrangement of the new tensor follows the
/// device default order.)
///
/// # Parameters
///
/// - `x1`: [`&TensorAny<R, T, B, D>`](TensorAny): the values to test, of any rank (including 0-D)
///   and any valid layout.
/// - `x2`: [`&TensorAny<R, T, B, D>`](TensorAny): the membership set, of any shape and rank
///   (including 0-D and empty). Its shape does not affect the output shape, it is not broadcast
///   against `x1`, and repeated or unsorted entries do not change the result.
/// - `invert`: required positional `bool`; if `true`, returns the complement of the membership
///   result (applied once to the final result). It has no default.
///
/// There are no `assume_unique`, `kind`, `equal_nan`, `out` or axes arguments,
/// and no scalar or array-like coercion: wrap a scalar or array-like value as a
/// tensor (for example with [`asarray`](asarray()) or a 0-D tensor).
///
/// # Returns
///
/// - [`Tensor<bool, B, IxD>`][`Tensor`]
///
///   - Shape equals `x1.shape()`. A 0-D `x1` gives a 0-D output with one `bool`; a nonempty `x1`
///     with empty `x2` gives an `x1`-shaped output filled with the constant `invert`.
///   - Fresh storage with offset 0 and default-order contiguous layout `x1.shape().new_contig(None,
///     device.default_order())`: C-contiguous under [`RowMajor`], F-contiguous under [`ColMajor`].
///     The output never aliases an input and never inherits input strides or offset.
///   - An empty `x1` (any zero dimension) preserves its shape with zero strides and a zero-length
///     buffer; CUDA/HIP direct calls accept huge-empty shapes such as `[usize::MAX, 2, 0]` without
///     multiplying dimensions. CPU direct calls and tensor construction require a representable
///     checked size.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([1, 2, 3, 4], &device);
/// let b = rt::tensor_from_nested!([2, 4], &device);
/// println!("{}", rt::isin(&a, &b, false));
/// // [ false true false true]
/// # assert_eq!(format!("{}", rt::isin(&a, &b, false)), "[ false true false true]");
/// ```
///
/// # Value semantics
///
/// Membership is value equality (not bitwise equality, and not equality in any
/// sorted order):
///
/// - `bool` and integer types compare with ordinary `==`; extreme values (`MIN`/`MAX`, unsigned
///   `MAX`) are exact.
/// - `f32` and `f64` compare with IEEE `==`: `+0.0` equals `-0.0`, `+inf` equals only `+inf`
///   (`-inf` only `-inf`), finite values and subnormals compare by value, and any NaN is unequal to
///   everything, including itself. A NaN element of `x1` is therefore never a member, even when
///   `x2` contains NaN.
/// - `f16` and `bf16` are promoted exactly to `f32` and compared there, with the same rules (`±0`
///   equal, same-sign infinities equal, subnormals by value, NaN never a member). Subnormal and NaN
///   handling on CUDA/HIP is measured hardware behavior, not a portable flush-to-zero guarantee.
/// - `Complex<f32>` and `Complex<f64>` compare componentwise with IEEE `==`: components `±0` are
///   equal, infinities compare only with the same-sign infinity per component, and a value is
///   NaN-bearing when either component is NaN. A NaN-bearing value is never a member, even of an
///   `x2` containing NaN-bearing values.
///
/// `x2` is treated as a set: duplicate values, duplicate NaNs and unsorted order
/// do not affect the result. `invert = true` returns the complement of the
/// membership result, applied once to the final boolean (including for NaN
/// elements and for empty `x2`); it does not define a different membership
/// relation. Only the boolean output is defined: nothing is promised about NaN
/// payloads or signaling behavior, sign bits, or distinguishing `+0.0` from
/// `-0.0`, and there is no `equal_nan` option.
///
/// # Dtypes
///
/// Both operands must have the same element type `T` and the same backend; there
/// is no mixed-dtype support or type promotion, and no automatic device transfer
/// (the operands must already be on the same device). The output is always
/// `bool`.
///
/// - CPU devices: any supported `Clone + PartialEq` element type, including complex, `f16`/`bf16`,
///   `i128`/`u128` and user-defined types.
/// - CUDA/HIP: the 17 `CudaSortCmp` types — `bool`, the ten signed and unsigned integer types
///   through 64 bits (`i8`/`i16`/`i32`/`i64`/`isize`, `u8`/`u16`/`u32`/`u64`/`usize`), `f32`/`f64`,
///   `f16`/`bf16`, and `Complex<f32>`/`Complex<f64>`. Complex and half/bfloat16 types are supported
///   both through this API and directly through [`OpIsinAPI`].
///
/// `i128`/`u128` and user-defined types are **compile-time absent** on CUDA/HIP
/// (there is no [`OpIsinAPI`] implementation for them, so a call does not
/// satisfy the trait bound; it is not a runtime `UnImplemented` error) and have
/// no host fallback. The CPU devices retain them.
///
/// # Layouts and aliasing
///
/// Both inputs are read-only and may have any valid layout: C-contiguous,
/// F-contiguous, transposed/permuted, negative or stepped strides, nonzero
/// offset, stride-0 broadcast, 0-D, and empty shapes; CUDA/HIP direct calls also
/// accept huge-empty shapes such as `[usize::MAX, 2, 0]` without multiplying
/// dimensions. `x1` and `x2` may
/// alias each other or point into the same allocation; the output is always
/// fresh and never aliases an input. `x1` is read directly through its layout and
/// is not materialized or copied; `x2` is gathered into a flat buffer for the
/// sorted membership route (an `O(m)` scratch for `m = x2.size()`, with a
/// broadcast `x2` expanded to its logical size `m`).
///
/// Malformed layouts are not repaired by hidden copies. Tensor-level calls with
/// safe views always satisfy the direct-call preconditions; direct [`OpIsinAPI`]
/// calls validate the layout as described below.
///
/// # Validation and device behavior
///
/// The public wrappers validate only that `x1` and `x2` are on the same device
/// (`DeviceMismatch` otherwise). They do not validate layouts or shapes; valid
/// tensor views always satisfy the direct-call layout preconditions.
///
/// Direct [`OpIsinAPI`] calls on CUDA/HIP validate the host-side metadata before
/// any allocation or launch, in this order (the full contract, including error
/// messages, is on [`OpIsinAPI`]):
///
/// 1. Shape/stride structure of `x1`, then `x2`: a length mismatch is `InvalidLayout`. Any zero
///    dimension makes the input empty without multiplying dimensions, so CUDA/HIP direct calls
///    accept huge-empty shapes; otherwise the shape product must fit `isize::MAX`
///    (`InvalidLayout`).
/// 2. Input offsets of `x1`, then `x2`: `offset > buffer length` is `InvalidLayout`. `offset ==
///    buffer length` is accepted at this step: it is accepted for an empty input, and rejected by
///    the bounds check for a readable 0-D input.
/// 3. If `x1` is empty (`n1 == 0`), the call returns a zero-length output immediately, skipping
///    stride-overlap, address-extent and bounds checks for both operands and reading no data.
/// 4. For nonempty `x1`, stride-overlap and checked address range/bounds of `x1` are validated even
///    when `x2` is empty: overlapping nonzero strides are `InvalidLayout` (shared message),
///    stride-0 broadcasts are accepted, and the checked address range rejects an extent overflow or
///    range outside `isize` (`InvalidLayout`), a negative minimum address (`ValueOutOfRange`,
///    shared unprefixed error), and addresses above `buffer.len()` (`InvalidLayout`).
/// 5. When `x1` is nonempty, `x2`'s stride-overlap and address range/bounds are validated only if
///    `x2` is nonempty (`n2 > 0`); an empty `x2` skips them and is not read.
///
/// CUDA/HIP direct calls return `Err` rather than panicking on malformed layouts.
/// Backend-originated messages are prefixed with the backend and the operand
/// label (`isin x1` or `isin x2`); the shared stride-overlap message and the
/// shared negative-minimum `ValueOutOfRange` keep their unprefixed forms.
/// Allocation, compilation or launch failures propagate as `MemoryError` or the
/// backend's mapped error, not as `InvalidLayout`: checked buffer byte-size
/// overflow and out-of-memory map to `MemoryError`, while other driver allocation
/// failures may surface as `DeviceError`. A valid layout with an enormous logical
/// size (for example a huge stride-0 broadcast `x2`) can still fail at allocation
/// when its scratch cannot be allocated. Alias inputs are accepted. The CPU direct
/// traits remain lenient: they do not perform these host checks, and safe layouts
/// remain the caller's precondition.
///
/// # Route, costs and streams
///
/// On CUDA/HIP, for nonempty `x1` and `x2` (`m > 0`), `x2` is gathered in the
/// device default order into a flat buffer; when `m > 1` the buffer is sorted by
/// value, and each `x1` element is located by binary search using the same
/// comparator, with a NaN key handled before the search and a comparator-equality
/// test deciding membership. `x2` is not deduplicated. The route reuses the
/// device sort path and the lower-bound search primitive of [`searchsorted`],
/// with no hash table, CUB/Thrust, host fallback or host readback. Launch counts
/// are 0 for an empty `x1`, 1 for nonempty `x1` with empty `x2` (writing the
/// constant `invert`), 2 for nonempty `x1` with `m == 1`, and 3 for nonempty
/// `x1` with `m > 1`.
///
/// Work is `O(m)` gather, `O(m log^2 m)` sort comparisons and `O(n1 log m)`
/// membership comparisons. Scratch consists of the `O(m)` gathered and sorted
/// `x2` buffers, the sort's own long-tier transient scratch (`2m` values and `2m`
/// `u64` positions when that tier applies), and an asynchronous `x1`
/// layout-metadata upload of `16 * (rank1 + 1)` bytes when both operands are
/// nonempty and `x1` has rank greater than zero, plus any transient gather
/// metadata. The output is one fresh buffer.
///
/// Allocations and launches are issued on the execution stream; output ownership
/// is recorded, and foreign-stream inputs are ordered only when actually read:
/// with `n1 = x1.size()` and `m = x2.size()`, `x2` is read iff `n1 > 0 && m > 0`,
/// and `x1` is read iff `n1 > 0 && m > 0` (it is not read when `x2` is empty).
/// Transients are released in stream order, and inputs remain caller-owned. The
/// call performs no blocking host-device transfer, no host synchronization and no
/// host readback; only small layout metadata is uploaded asynchronously.
/// First-use kernel compilation and cache lookup are host-side work, not a
/// device synchronization. This is a correctness-first route; no throughput or
/// optimality is claimed.
///
/// # Notes of API accordance
///
/// - Array-API: `isin(x1, x2, /, *, invert=False)` (2025.12) ([`isin`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isin.html))
/// - NumPy: `numpy.isin(element, test_elements, assume_unique=False, invert=False, *, kind=None)` ([`numpy.isin`](https://numpy.org/doc/stable/reference/generated/numpy.isin.html))
/// - RSTSR: `rt::isin(x1, x2, invert)`
///
/// Deviation from NumPy: RSTSR requires tensor operands; wrap a scalar or
/// array-like value with [`asarray`](asarray()) (or a 0-D tensor). NumPy's
/// `assume_unique` and `kind` parameters are not provided, and `invert` is a
/// required positional argument rather than defaulting to `false`. Both RSTSR
/// and NumPy preserve `x1`'s shape and neither broadcasts `element` against
/// `test_elements`: NumPy ravels both operands internally, while RSTSR treats
/// `x2` as a set of any shape or rank. The array-api standard also returns
/// `x1`'s shape, accepts scalar or array-like operands, and has no
/// `assume_unique`/`kind` parameters; it recommends integer dtypes, while RSTSR
/// accepts any supported dtype (like NumPy). There is no `equal_nan` option;
/// NaN is never a member (matching NumPy's default and the array-api standard).
///
/// # Panics
///
/// - Panics if `x1` and `x2` are on different devices (`DeviceMismatch`). Since `isin` unwraps the
///   fallible result, it can also panic on any other error returned by the backend or an
///   allocation.
///
/// For a fallible version, use [`isin_f`]: it returns the same-device
/// `DeviceMismatch` as well as any backend or allocation error instead of
/// panicking.
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`isin`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isin.html)
/// - NumPy: [`numpy.isin`](https://numpy.org/doc/stable/reference/generated/numpy.isin.html)
///
/// ## Related functions in RSTSR
///
/// - [`unique_values`]: the distinct values of a tensor.
/// - [`searchsorted`]: positional lookup instead of membership.
///
/// ## Variants of this function
///
/// - [`isin_f`]: fallible version.
/// - [`TensorAny::isin`]: associated method.
/// - [`TensorAny::isin_f`]: associated fallible method.
pub fn isin<T, B, D1, D2>(
    x1: impl TensorViewAPI<Type = T, Backend = B, Dim = D1>,
    x2: impl TensorViewAPI<Type = T, Backend = B, Dim = D2>,
    invert: bool,
) -> Tensor<bool, B, IxD>
where
    D1: DimAPI,
    D2: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<bool>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceRawAPI<MaybeUninit<bool>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceCreationAnyAPI<bool>
        + OpIsinAPI<T, D1>,
{
    isin_f(x1, x2, invert).rstsr_unwrap()
}

impl<R1, T, B, D1> TensorAny<R1, T, B, D1>
where
    R1: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D1: DimAPI,
    B: DeviceAPI<T>
        + DeviceAPI<bool>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceRawAPI<MaybeUninit<bool>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceCreationAnyAPI<bool>
        + OpIsinAPI<T, D1>,
{
    /// Element membership of `x1` in `x2`.
    ///
    /// See also [`isin`].
    pub fn isin_f<D2>(
        &self,
        x2: impl TensorViewAPI<Type = T, Backend = B, Dim = D2>,
        invert: bool,
    ) -> Result<Tensor<bool, B, IxD>>
    where
        D2: DimAPI,
    {
        isin_f(self, x2, invert)
    }

    /// Element membership of `x1` in `x2`.
    ///
    /// See also [`isin`].
    pub fn isin<D2>(
        &self,
        x2: impl TensorViewAPI<Type = T, Backend = B, Dim = D2>,
        invert: bool,
    ) -> Tensor<bool, B, IxD>
    where
        D2: DimAPI,
    {
        isin_f(self, x2, invert).rstsr_unwrap()
    }
}

/* #endregion */
