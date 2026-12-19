//! Set-function tensor API: the [`unique_*`](unique_values) family and
//! [`isin`], with named multi-output structs.

use crate::prelude_dev::*;

/* #region unique output structs */

/// Output of [`unique_counts`]: unique values and their multiplicities.
///
/// As returned by [`unique_counts`], both fields are fresh 1-D tensors in the device default
/// order (offset 0); `values` follows the [`unique_values`] ordering contract and `counts` is
/// aligned with it. The fields are public and the conversions below perform no validation, so a
/// hand-built value can violate that alignment. Converts into and from a plain `(values, counts)`
/// tuple (both directions through [`From`]).
pub struct UniqueCounts<T, B>
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    /// Unique values, as returned by the function: ascending for the sorted-path dtypes,
    /// first-occurrence order for complex dtypes and for the non-ascending CPU fallbacks
    /// (`f16`/`bf16` off `DeviceCpuSerial`, and custom [`PartialEq`] types). See
    /// [`unique_values`] for the full ordering contract, including NaN and ±0 handling.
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
/// As returned by [`unique_inverse`], both fields are fresh tensors in the device default order
/// (offset 0): `values` is 1-D and `inverse_indices` has the input shape. The fields are public
/// and the conversions below perform no validation. `values` follows the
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
    /// Unique values, as returned by the function: ascending for the sorted-path dtypes,
    /// first-occurrence order for complex dtypes and for the non-ascending CPU fallbacks
    /// (`f16`/`bf16` off `DeviceCpuSerial`, and custom [`PartialEq`] types). See
    /// [`unique_values`] for the full ordering contract, including NaN and ±0 handling.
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
/// As returned by [`unique_all`], all four fields are fresh tensors in the device default order
/// (offset 0): `values`, `indices` and `counts` are 1-D with the same length `u`, while
/// `inverse_indices` has the input shape. The fields are public and the conversions below perform
/// no validation. `values` follows the [`unique_values`] ordering contract; `indices` holds flat
/// visit positions of first occurrences; `inverse_indices` maps every visit position to its
/// unique slot; `counts` is aligned with `values`. For the sorted-path dtypes the finite ascending
/// sequence is order-independent, while the kept ±0 encoding, the NaN tail order, `indices`, and
/// the NaN and complex inverse slots follow the visit sequence; complex outputs and the
/// non-ascending CPU fallbacks follow first-occurrence visit order. Converts into and from a plain
/// `(values, indices, inverse_indices, counts)` tuple (both directions through [`From`]).
pub struct UniqueAll<T, B>
where
    B: DeviceAPI<T> + DeviceRawAPI<usize>,
{
    /// Unique values, as returned by the function: ascending for the sorted-path dtypes,
    /// first-occurrence order for complex dtypes and for the non-ascending CPU fallbacks
    /// (`f16`/`bf16` off `DeviceCpuSerial`, and custom [`PartialEq`] types). See
    /// [`unique_values`] for the full ordering contract, including NaN and ±0 handling.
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

/// Returns the unique values of the flattened tensor.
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
/// - **Complex dtypes** (`c32`/`c64`) are not sorted by `unique_*`: values follow first-occurrence
///   order over the visit sequence. Componentwise signed zeros merge keeping the first-seen
///   component bits; a NaN-bearing value (any NaN component) is unequal to every value including
///   itself, so each occurrence is a distinct entry in visit order.
/// - **Non-ascending CPU fallbacks**: `f16`/`bf16` on every CPU device other than `DeviceCpuSerial`
///   (`DeviceFaer` and the six CPU BLAS device crates, which share the rayon-backed implementation)
///   and custom [`PartialEq`] types on every CPU device also return first-occurrence order over the
///   visit sequence instead of ascending order.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// For orderable dtypes the finite ascending sequence is defined by value and is identical under
/// both orders; the first-occurrence order for complex dtypes and for the non-ascending CPU
/// fallbacks, which signed-zero encoding is kept, and which NaN payload appears where follow the
/// device default order (row-major under [`RowMajor`], column-major under [`ColMajor`]) and may
/// differ between the two orders. See [`order_semantics`](crate::order_semantics).
///
/// # Parameters
///
/// - `tensor`: any tensor view of the element type `T` (owned, borrowed, or a view) of any rank and
///   any valid layout, including 0-D scalars, empty shapes, transposed, negative-stride,
///   nonzero-offset, stepped, and stride-0 broadcast views. It is read through its layout and never
///   modified.
///
/// # Returns
///
/// - [`Tensor<T, B, IxD>`][`Tensor`]: the unique values, 1-D; an empty input returns a length-0
///   output.
///
/// # Device support
///
/// The CPU devices cover `bool`, the signed and unsigned integer types through 64 bits,
/// `f32`/`f64`, `f16`/`bf16`, `i128`/`u128`, the complex pairs, and custom [`PartialEq`] types.
/// CUDA and HIP cover 17 dtypes (`bool`, the ten integer types through 64 bits, `f32`/`f64`,
/// `f16`/`bf16`, `c32`/`c64`); `i128`/`u128` and custom [`PartialEq`] types are compile-time absent
/// there, with no runtime fallback. The non-ascending CPU fallbacks are listed above.
///
/// On CUDA/HIP the call reads back one bounded count block (at most 2056 bytes, independent of the
/// unique count) and blocks once on the execution stream to validate that count; an empty input
/// performs no readback, synchronization, or launch. The final emit may still be in flight when
/// the call returns, so synchronize or host-read the outputs before relying on them. There is no
/// host fallback. [`OpUniqueAPI`] owns the full route, the direct-call validation order, and the
/// scratch contract.
///
/// # Panics
///
/// - Panics on any error returned by the device, for example an allocation failure.
///
/// For a fallible version, use [`unique_values_f`].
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
/// and half/bf16 on those backends); every other CPU device (`DeviceFaer` and the CPU BLAS device
/// crates) currently returns first-occurrence order for half/bf16 (see above). Complex uses
/// first-occurrence order. This matches `numpy.unique` but not the array-api aliases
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
    /// Returns the unique values of the flattened tensor.
    ///
    /// See also [`unique_values`].
    pub fn unique_values_f(&self) -> Result<Tensor<T, B, IxD>> {
        unique_values_f(self)
    }

    /// Returns the unique values of the flattened tensor.
    ///
    /// See also [`unique_values`].
    pub fn unique_values(&self) -> Tensor<T, B, IxD> {
        unique_values_f(self).rstsr_unwrap()
    }
}
/* #endregion */

/* #region unique_counts */

/// Returns the unique values of the flattened tensor and, for each, the number of times it appears.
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
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// For the sorted-path dtypes the finite ascending sequence is defined by value and is identical
/// under both orders; the kept ±0 encoding, the NaN tail order, and the first-occurrence sequence
/// of complex dtypes and of the non-ascending CPU fallbacks (and therefore the aligned counts
/// order) follow the device default order and may differ between the two orders. See
/// [`order_semantics`](crate::order_semantics).
///
/// # Parameters
///
/// - `tensor`: any tensor view of the element type `T` (owned, borrowed, or a view); it is read
///   through its layout and never modified.
///
/// # Returns
///
/// - [`UniqueCounts<T, B>`][`UniqueCounts`]: `values` (1-D) and `counts` (1-D, same length);
///   converts into a `(values, counts)` tuple and back through [`From`].
///
/// # Device support
///
/// The device contract is that of [`unique_all`]: the same dtype sets, the same bounded count
/// readback and blocking synchronization on CUDA/HIP, and the same asynchronous tail. The two
/// outputs of [`unique_all`] that this function does not return are allocated and dropped at the
/// tensor level.
///
/// # Panics
///
/// - Panics on any error returned by the device, for example an allocation failure.
///
/// For a fallible version, use [`unique_counts_f`].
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
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// For a complex dtype the value sequence follows the first occurrence in the device default order,
/// so the same logical matrix gives another sequence under the other order:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # use num::Complex;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let c = |v: f64| Complex::new(v, 0.0);
/// let a = rt::asarray((vec![c(0.), c(1.), c(0.), c(2.), c(0.), c(2.)], &device)).into_shape([2, 3]);
/// let res = rt::unique_counts(&a);
/// println!("{}", res.values);
/// // [ 0+0i 1+0i 2+0i]
/// println!("{}", res.counts);
/// // [ 3 1 2]
/// # assert_eq!(format!("{}", res.values), "[ 0+0i 1+0i 2+0i]");
/// # assert_eq!(format!("{}", res.counts), "[ 3 1 2]");
/// #
/// device.set_default_order(ColMajor);
/// let a = rt::asarray((vec![c(0.), c(2.), c(1.), c(0.), c(0.), c(2.)], &device)).into_shape([2, 3]);
/// let res = rt::unique_counts(&a);
/// println!("{}", res.values);
/// // [ 0+0i 2+0i 1+0i]
/// println!("{}", res.counts);
/// // [ 3 2 1]
/// # assert_eq!(format!("{}", res.values), "[ 0+0i 2+0i 1+0i]");
/// # assert_eq!(format!("{}", res.counts), "[ 3 2 1]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `unique_counts(x, /)` ([`unique_counts`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_counts.html))
/// - NumPy: `numpy.unique(x, return_counts=True)` ([`numpy.unique`](https://numpy.org/doc/stable/reference/generated/numpy.unique.html))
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
    /// Returns the unique values of the flattened tensor and, for each, the number of times it
    /// appears.
    ///
    /// See also [`unique_counts`].
    pub fn unique_counts_f(&self) -> Result<UniqueCounts<T, B>> {
        unique_counts_f(self)
    }

    /// Returns the unique values of the flattened tensor and, for each, the number of times it
    /// appears.
    ///
    /// See also [`unique_counts`].
    pub fn unique_counts(&self) -> UniqueCounts<T, B> {
        unique_counts_f(self).rstsr_unwrap()
    }
}
/* #endregion */

/* #region unique_inverse */

/// Returns the unique values of the flattened tensor and, for every input element, the index of its
/// unique entry.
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
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// For the sorted-path dtypes the finite ascending sequence of `values` is defined by value and is
/// identical under both orders; the kept ±0 encoding, the NaN slots, the first-occurrence slots of
/// complex dtypes and of the non-ascending CPU fallbacks, and the memory arrangement of
/// `inverse_indices` follow the device default order and may differ between the two orders. See
/// [`order_semantics`](crate::order_semantics).
///
/// # Parameters
///
/// - `tensor`: any tensor view of the element type `T` (owned, borrowed, or a view); it is read
///   through its layout and never modified.
///
/// # Returns
///
/// - [`UniqueInverse<T, B>`][`UniqueInverse`]: `values` (1-D) and `inverse_indices` (input's
///   shape); converts into a `(values, inverse_indices)` tuple and back through [`From`].
///
/// # Device support
///
/// The device contract is that of [`unique_all`]: the same dtype sets, the same bounded count
/// readback and blocking synchronization on CUDA/HIP, and the same asynchronous tail. The two
/// outputs of [`unique_all`] that this function does not return are allocated and dropped at the
/// tensor level.
///
/// # Panics
///
/// - Panics on any error returned by the device, for example an allocation failure.
///
/// For a fallible version, use [`unique_inverse_f`].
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
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// For a complex dtype the unique slots follow the first occurrence in the device default order, so
/// the same logical matrix gives another slot mapping under the other order:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # use num::Complex;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let c = |v: f64| Complex::new(v, 0.0);
/// let a = rt::asarray((vec![c(0.), c(1.), c(0.), c(2.), c(0.), c(2.)], &device)).into_shape([2, 3]);
/// let res = rt::unique_inverse(&a);
/// println!("{}", res.values);
/// // [ 0+0i 1+0i 2+0i]
/// println!("{}", res.inverse_indices);
/// // [[ 0 1 0]
/// //  [ 2 0 2]]
/// # assert_eq!(format!("{}", res.values), "[ 0+0i 1+0i 2+0i]");
/// # assert_eq!(format!("{}", res.inverse_indices), "[[ 0 1 0]\n [ 2 0 2]]");
/// #
/// device.set_default_order(ColMajor);
/// let a = rt::asarray((vec![c(0.), c(2.), c(1.), c(0.), c(0.), c(2.)], &device)).into_shape([2, 3]);
/// let res = rt::unique_inverse(&a);
/// println!("{}", res.values);
/// // [ 0+0i 2+0i 1+0i]
/// println!("{}", res.inverse_indices);
/// // [[ 0 2 0]
/// //  [ 1 0 1]]
/// # assert_eq!(format!("{}", res.values), "[ 0+0i 2+0i 1+0i]");
/// # assert_eq!(format!("{}", res.inverse_indices), "[[ 0 2 0]\n [ 1 0 1]]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `unique_inverse(x, /)` ([`unique_inverse`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_inverse.html))
/// - NumPy: `numpy.unique(x, return_inverse=True)` ([`numpy.unique`](https://numpy.org/doc/stable/reference/generated/numpy.unique.html));
///   with `axis=None`, NumPy 2.x reshapes `inverse_indices` to the input shape, like the array-api
///   standard and rstsr.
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
    /// Returns the unique values of the flattened tensor and, for every input element, the index of
    /// its unique entry.
    ///
    /// See also [`unique_inverse`].
    pub fn unique_inverse_f(&self) -> Result<UniqueInverse<T, B>> {
        unique_inverse_f(self)
    }

    /// Returns the unique values of the flattened tensor and, for every input element, the index of
    /// its unique entry.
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
/// and multiplicities of the flattened tensor.
///
/// For every unique entry `j`, `values[j]` is the value at visit position `indices[j]` (its first
/// occurrence) and `counts[j]` is its multiplicity; every input visit position `t` maps to
/// `inverse_indices[t]`, and `values[inverse_indices[t]]` reconstructs that visit value. NaN
/// entries are distinct; for orderable dtypes merged ±0 map to the single shared zero slot, which
/// keeps the first-seen encoding; for complex dtypes finite duplicates merge, componentwise signed
/// zeros merge first-seen, and NaN-bearing entries stay distinct. 0-D and empty inputs are
/// accepted (an empty input gives length-0 `values`, `indices` and `counts`, and an empty inverse
/// with the input shape). [`UniqueAll`] owns the four fields and their layouts.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// For the sorted-path dtypes the finite ascending sequence of `values` is defined by value and is
/// identical under both orders; the kept ±0 encoding, the NaN tail order, `indices` (a flat
/// position in the device default order), the NaN and complex inverse slots, the first-occurrence
/// sequence of complex dtypes and of the non-ascending CPU fallbacks, and the memory arrangement
/// of `inverse_indices` follow the device default order and may differ between the two orders. See
/// [`order_semantics`](crate::order_semantics).
///
/// # Parameters
///
/// - `tensor`: any tensor view of the element type `T` (owned, borrowed, or a view); it is read
///   through its layout and never modified.
///
/// # Returns
///
/// - [`UniqueAll<T, B>`][`UniqueAll`]: fields `values`, `indices`, `inverse_indices`, `counts`;
///   converts into a `(values, indices, inverse_indices, counts)` tuple and back through [`From`].
///
/// # Device support
///
/// The dtype sets and the CUDA/HIP synchronization contract are those of [`unique_values`]: one
/// bounded count readback with a blocking host synchronization for a nonempty input, no readback,
/// synchronization, or launch for an empty input, and a final emit that may still be in flight
/// when the call returns, so synchronize or host-read the outputs before relying on them. The four
/// outputs come from one device call; [`OpUniqueAPI`] owns the route, the scratch, and the
/// direct-call contract.
///
/// # Panics
///
/// - Panics on any error returned by the device, for example an allocation failure.
///
/// For a fallible version, use [`unique_all_f`].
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
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// For an orderable dtype the value sequence stays ascending, while `indices` holds flat positions
/// in the device default order and therefore changes with the order:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([[1, 2], [3, 1]], &device);
/// let res = rt::unique_all(&a);
/// println!("{}", res.values);
/// // [ 1 2 3]
/// println!("{}", res.indices);
/// // [ 0 1 2]
/// println!("{}", res.inverse_indices);
/// // [[ 0 1]
/// //  [ 2 0]]
/// println!("{}", res.counts);
/// // [ 2 1 1]
/// # assert_eq!(format!("{}", res.values), "[ 1 2 3]");
/// # assert_eq!(format!("{}", res.indices), "[ 0 1 2]");
/// # assert_eq!(format!("{}", res.inverse_indices), "[[ 0 1]\n [ 2 0]]");
/// # assert_eq!(format!("{}", res.counts), "[ 2 1 1]");
/// #
/// device.set_default_order(ColMajor);
/// let a = rt::tensor_from_nested!([[1, 2], [3, 1]], &device);
/// let res = rt::unique_all(&a);
/// println!("{}", res.values);
/// // [ 1 2 3]
/// println!("{}", res.indices);
/// // [ 0 2 1]
/// println!("{}", res.inverse_indices);
/// // [[ 0 1]
/// //  [ 2 0]]
/// println!("{}", res.counts);
/// // [ 2 1 1]
/// # assert_eq!(format!("{}", res.values), "[ 1 2 3]");
/// # assert_eq!(format!("{}", res.indices), "[ 0 2 1]");
/// # assert_eq!(format!("{}", res.inverse_indices), "[[ 0 1]\n [ 2 0]]");
/// # assert_eq!(format!("{}", res.counts), "[ 2 1 1]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `unique_all(x, /)` returning a namedtuple with fields
///   `values`, `indices`, `inverse_indices`, `counts`
///   ([`unique_all`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.unique_all.html))
/// - NumPy: `numpy.unique(x, return_index=True, return_inverse=True, return_counts=True)` ([`numpy.unique`](https://numpy.org/doc/stable/reference/generated/numpy.unique.html));
///   NumPy's `return_index` positions are the first occurrences in the flattened input, which is
///   also what `indices` holds here.
/// - RSTSR: `rt::unique_all(tensor)`
///
/// NumPy returns the auxiliary outputs only on request and adds `axis`, `equal_nan`, and `sorted`;
/// rstsr always returns all four fields, has no `axis`, and places NaN entries after the finite
/// values without an `equal_nan` option.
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
    /// Returns the unique values, first-occurrence flat indices, the inverse mapping, and
    /// multiplicities of the flattened tensor.
    ///
    /// See also [`unique_all`].
    pub fn unique_all_f(&self) -> Result<UniqueAll<T, B>> {
        unique_all_f(self)
    }

    /// Returns the unique values, first-occurrence flat indices, the inverse mapping, and
    /// multiplicities of the flattened tensor.
    ///
    /// See also [`unique_all`].
    pub fn unique_all(&self) -> UniqueAll<T, B> {
        unique_all_f(self).rstsr_unwrap()
    }
}
/* #endregion */

/* #region isin */

/// Calculates the element-wise membership of `x1` in `x2`.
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

/// Calculates the element-wise membership of `x1` in `x2`.
///
/// The output is `true` where an element of `x1` appears in `x2`, and the complement of that
/// result with `invert = true`. The output shape equals the shape of `x1`; `x2` may have any shape
/// or rank, and the operands are never broadcast against each other. Membership is value equality
/// (not bitwise equality, and not equality in any sorted order):
///
/// - `bool` and integer types compare with ordinary `==`; extreme values (`MIN`/`MAX`, unsigned
///   `MAX`) are exact.
/// - `f32` and `f64` compare with IEEE `==`: `+0.0` equals `-0.0`, `+inf` equals only `+inf`
///   (`-inf` only `-inf`), finite values and subnormals compare by value, and any NaN is unequal to
///   everything, including itself. A NaN element of `x1` is therefore never a member, even when
///   `x2` contains NaN.
/// - `f16` and `bf16` are promoted exactly to `f32` and compared there, with the same rules.
///   Subnormal and NaN handling on CUDA/HIP follows the device kernels; no portable flush-to-zero
///   guarantee is made.
/// - `Complex<f32>` and `Complex<f64>` compare componentwise with IEEE `==`: components `±0` are
///   equal, infinities compare only with the same-sign infinity per component, and a value is
///   NaN-bearing when either component is NaN. A NaN-bearing value is never a member, even of an
///   `x2` containing NaN-bearing values.
///
/// `x2` is treated as a set: duplicate values, duplicate NaNs, and unsorted order do not affect
/// the result. `invert = true` complements the membership result once, including for NaN elements
/// and for an empty `x2`; it does not define a different membership relation. Only the boolean
/// output is defined: nothing is promised about NaN payloads, signaling behavior, or sign bits,
/// there is no way to distinguish `+0.0` from `-0.0` in the result, and there is no `equal_nan`
/// option.
///
/// Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly
/// allocated result follows the device default order.
///
/// # Parameters
///
/// - `x1`: [`&TensorAny<R, T, B, D>`](TensorAny): the values to test, of any rank (including 0-D)
///   and any valid layout.
/// - `x2`: [`&TensorAny<R2, T, B, D2>`](TensorAny): the membership set, of any shape and rank
///   (including 0-D and empty). Its shape does not affect the output shape, it is not broadcast
///   against `x1`, and repeated or unsorted entries do not change the result.
/// - `invert`: required positional `bool`; if `true`, returns the complement of the membership
///   result. It has no default.
///
/// Both inputs are read-only and may have any valid layout: contiguous, transposed, negative or
/// stepped strides, nonzero offset, stride-0 broadcast, 0-D, and empty shapes. `x1` and `x2` may
/// alias each other. `x1` is read directly through its layout and is not copied; `x2` is gathered
/// into a flat buffer for the sorted membership route.
///
/// # Returns
///
/// - [`Tensor<bool, B, IxD>`][`Tensor`]: a fresh `bool` tensor with the shape of `x1`, offset 0,
///   and a contiguous layout in the device default order; it never aliases an input and never
///   inherits input strides. A 0-D `x1` gives a 0-D output with one `bool`, an empty `x1` keeps its
///   shape with a zero-length buffer, and a nonempty `x1` with an empty `x2` gives an `x1`-shaped
///   output filled with the constant `invert`.
///
/// # Device support
///
/// Both operands must have the same element type and the same device; there is no mixed-dtype
/// support, no type promotion, and no automatic device transfer. The output is always `bool`.
///
/// - The CPU devices accept any supported `Clone + PartialEq` element type, including complex,
///   `f16`/`bf16`, `i128`/`u128`, and user-defined types.
/// - CUDA and HIP accept 17 dtypes: `bool`, the ten signed and unsigned integer types through 64
///   bits, `f32`/`f64`, `f16`/`bf16`, and `Complex<f32>`/`Complex<f64>`. `i128`/`u128` and
///   user-defined types are compile-time absent there, with no runtime fallback.
///
/// The public wrappers validate only that `x1` and `x2` are on the same device. On CUDA/HIP the
/// call performs no blocking host-device transfer, no host synchronization, and no host readback;
/// the direct-call validation order, the route, and the stream contract are on [`OpIsinAPI`]. The
/// CPU direct traits stay lenient, and safe layouts remain the caller's precondition on every
/// backend.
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
/// `x1`'s shape, accepts `array | int` operands (at least one of them an array), and has no
/// `assume_unique`/`kind` parameters; it recommends integer dtypes, while RSTSR
/// accepts any supported dtype (like NumPy). There is no `equal_nan` option;
/// NaN is never a member, as in NumPy and in the array-api standard.
///
/// # Panics
///
/// - Panics if `x1` and `x2` are on different devices (`DeviceMismatch`); two instances of one
///   device type with different default orders also count as different devices. Since `isin`
///   unwraps the fallible result, it can also panic on any other error returned by the backend or
///   an allocation.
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
    /// Calculates the element-wise membership of `x1` in `x2`.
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

    /// Calculates the element-wise membership of `x1` in `x2`.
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
