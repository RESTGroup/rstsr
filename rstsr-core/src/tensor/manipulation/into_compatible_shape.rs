//! Reshape a tensor to a compatible shape without copying: [`to_compatible_shape`] and its
//! variants.

use crate::prelude_dev::*;

/* #region into_compatible_shape */

/// Reshapes the given tensor to the specified shape if the layout is compatible.
///
/// See also [`to_compatible_shape`].
pub fn into_compatible_shape_f<R, T, B, D>(
    tensor: TensorAny<R, T, B, D>,
    shape: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    order: impl Into<Option<FlagOrder>>,
) -> Result<TensorAny<R, T, B, IxD>>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    let shape_new = reshape_substitute_negatives(shape.try_into().map_err(Into::into)?.as_ref(), tensor.size())?;
    let order = order.into().unwrap_or(tensor.device().default_order());
    if let Some(layout_new) = layout_reshapeable(&tensor.layout().to_dim()?, &shape_new, order)? {
        let (storage, _) = tensor.into_raw_parts();
        // SAFETY: contiguity is checked above, and the new contiguous layout covers
        // the same `size` elements at the same offset as the validated input.
        unsafe { Ok(TensorBase::new_unchecked(storage, layout_new)) }
    } else {
        rstsr_raise!(InvalidLayout, "Cannot reshape {:?} to {shape_new:?} with order {order:?}.", tensor.layout())?
    }
}

/// Reshapes the given tensor to the specified shape if the layout is compatible.
///
/// See also [`to_compatible_shape`].
pub fn into_compatible_shape<R, T, B, D>(
    tensor: TensorAny<R, T, B, D>,
    shape: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    order: impl Into<Option<FlagOrder>>,
) -> TensorAny<R, T, B, IxD>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    into_compatible_shape_f(tensor, shape, order).rstsr_unwrap()
}

/// Reshapes the given tensor to the specified shape if the layout is compatible.
///
/// See also [`to_compatible_shape`].
pub fn to_compatible_shape_f<R, T, B, D>(
    tensor: &TensorAny<R, T, B, D>,
    shape: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    order: impl Into<Option<FlagOrder>>,
) -> Result<TensorView<'_, T, B, IxD>>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    into_compatible_shape_f(tensor.view(), shape, order)
}

/// Returns a view of the tensor with the specified shape if the layout is compatible.
///
/// This function takes a reference to the input tensor and returns a view with the new shape.
/// No data is copied; only the layout is modified. If the layout is not compatible,
/// this function will panic.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// Which shapes are compatible depends on the order: it is the `order` argument when one is
/// given, and the device default order when `order` is `None`. Because this function never
/// copies, an incompatible pair of shape and order is an error rather than a rearrangement.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// <div class="warning">
///
/// **Different Signature Convention to [`reshape`]**
///
/// This function does not change the underlying data, only manipulating the layout. So this
/// function returns a view instead of copy-on-write tensor.
///
/// </div>
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The input tensor.
///
/// - `shape`: TryInto [`AxesIndex<isize>`]
///
///   - The new shape of the tensor.
///   - At most one entry may be `-1`, which is inferred from the total number of elements. No other
///     negative value is accepted.
///   - Overloads:
///
///     - integer: 1-D shape with a single dimension.
///     - vector/array/tuple of integers: N-D shape with N dimensions. For tuples,
///       mixed-signed/unsigned integers are supported.
///
/// - `order`: Into [`Option<FlagOrder>`]
///
///   - The indexing order for reading and writing the tensor.
///   - [`RowMajor`] and [`ColMajor`] are supported.
///   - `None`: the device default order is used.
///
/// # Returns
///
/// - [`TensorView<'_, T, B, IxD>`]
///
///   - A view of the tensor with the new shape.
///   - The view keeps the offset of the input and may alias a larger backing buffer; it is not
///     required to be contiguous.
///
/// # Examples
///
/// Reshape a tensor when the layout is compatible:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// // shape: (4, 6), stride: (6, 1), c-contiguous
/// let a = rt::arange((24, &device)).into_shape([4, 6]);
/// // Split a dimension: (4, 6) -> (2, 2, 6) - layout compatible
/// let b = a.to_compatible_shape([2, 2, 6], RowMajor);
/// # assert_eq!(b.shape(), &[2, 2, 6]);
/// ```
///
/// Reshape a tensor when the layout is not compatible will panic (or use the fallible variant
/// `to_compatible_shape_f` to handle the error):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// // shape: (4, 6, 9), stride: (72, 9, 1), not c-contiguous
/// let a = rt::arange((288, &device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
/// // layout compatible
/// assert!(a.to_compatible_shape_f([4, 6 * 9], RowMajor).is_ok());
/// // layout incompatible
/// assert!(a.to_compatible_shape_f([4 * 6, 9], RowMajor).is_err());
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// On a column-major device, the same tensor is compatible with the other shape, and an explicit
/// [`RowMajor`] argument on it is compatible with neither:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(ColMajor);
/// let a = rt::arange((288, &device)).into_shape([4, 8, 9]).into_slice((.., 0..6, ..));
/// // layout compatible under ColMajor
/// assert!(a.to_compatible_shape_f([4 * 6, 9], ColMajor).is_ok());
/// // layout incompatible under ColMajor
/// assert!(a.to_compatible_shape_f([4, 6 * 9], ColMajor).is_err());
/// // neither merge is compatible when reading in the other order
/// assert!(a.to_compatible_shape_f([4, 6 * 9], RowMajor).is_err());
/// assert!(a.to_compatible_shape_f([4 * 6, 9], RowMajor).is_err());
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `reshape(x, /, shape, *, copy=None)` ([`reshape`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.reshape.html))
/// - NumPy: `reshape(a, /, shape, order='C', *, copy=False)` ([`numpy.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html))
/// - RSTSR: `rt::to_compatible_shape(&tensor, shape, order)` or `tensor.to_compatible_shape(shape,
///   order)`
///
/// This function is similar to reshape with `copy=False` in NumPy/array-API, but with explicit
/// order parameter. Unlike [`reshape`], this function never copies data and will panic if the
/// layout is not compatible.
///
/// # Panics
///
/// - Panics if the tensor cannot be reshaped to the specified shape with the given order without
///   copying data.
/// - Panics if the shape is invalid: more than one `-1`, a negative value other than `-1`, a `-1`
///   that does not divide the total number of elements, or a shape whose size differs from the size
///   of the input.
///
/// For a fallible version, use [`to_compatible_shape_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Array-API: [`reshape`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.reshape.html)
/// - NumPy: [`numpy.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html)
///
/// ## Related functions in RSTSR
///
/// - [`reshape`]: Reshapes a tensor, copying data if necessary (returning copy-on-write tensor).
/// - [`reshapeable_without_copy`]: Check if reshape can be done without copying data.
///
/// ## Variants of this function
///
/// - [`to_compatible_shape`] / [`to_compatible_shape_f`]: Returning a view.
/// - [`into_compatible_shape`] / [`into_compatible_shape_f`]: Consuming version.
///
/// - Associated methods on [`TensorAny`]:
///
///   - [`TensorAny::to_compatible_shape`] / [`TensorAny::to_compatible_shape_f`]
///   - [`TensorAny::into_compatible_shape`] / [`TensorAny::into_compatible_shape_f`]
pub fn to_compatible_shape<R, T, B, D>(
    tensor: &TensorAny<R, T, B, D>,
    shape: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    order: impl Into<Option<FlagOrder>>,
) -> TensorView<'_, T, B, IxD>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    to_compatible_shape_f(tensor, shape, order).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    /// Reshapes the given tensor to the specified shape if the layout is compatible.
    ///
    /// See also [`to_compatible_shape`].
    pub fn into_compatible_shape_f(
        self,
        shape: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
        order: impl Into<Option<FlagOrder>>,
    ) -> Result<TensorAny<R, T, B, IxD>> {
        into_compatible_shape_f(self, shape, order)
    }

    /// Reshapes the given tensor to the specified shape if the layout is compatible.
    ///
    /// See also [`to_compatible_shape`].
    pub fn into_compatible_shape(
        self,
        shape: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
        order: impl Into<Option<FlagOrder>>,
    ) -> TensorAny<R, T, B, IxD> {
        into_compatible_shape(self, shape, order)
    }

    /// Reshapes the given tensor to the specified shape if the layout is compatible.
    ///
    /// See also [`to_compatible_shape`].
    pub fn to_compatible_shape_f(
        &self,
        shape: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
        order: impl Into<Option<FlagOrder>>,
    ) -> Result<TensorView<'_, T, B, IxD>> {
        to_compatible_shape_f(self, shape, order)
    }

    /// Reshapes the given tensor to the specified shape if the layout is compatible.
    ///
    /// See also [`to_compatible_shape`].
    pub fn to_compatible_shape(
        &self,
        shape: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
        order: impl Into<Option<FlagOrder>>,
    ) -> TensorView<'_, T, B, IxD> {
        to_compatible_shape(self, shape, order)
    }
}

/* #endregion */

/* #region reshape_assume_contig (deprecated) */

/// Assuming contiguous array, reshapes an array without changing its data (fallible variant).
///
/// See also [`to_shape_assume_contig`].
#[deprecated(since = "0.6.2", note = "Use `into_compatible_shape_f` instead with explicit order argument")]
pub fn into_shape_assume_contig_f<R, T, B, D, D2>(
    tensor: TensorAny<R, T, B, D>,
    shape: D2,
) -> Result<TensorAny<R, T, B, D2>>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
    D2: DimAPI,
{
    let default_order = tensor.device().default_order();
    let (storage, layout) = tensor.into_raw_parts();

    rstsr_assert_eq!(layout.size(), shape.shape_size(), InvalidLayout, "Number of elements not same.")?;

    let new_layout = {
        if default_order == FlagOrder::C && layout.c_contig() {
            shape.new_c_contig(Some(layout.offset()))
        } else if default_order == FlagOrder::F && layout.f_contig() {
            shape.new_f_contig(Some(layout.offset()))
        } else {
            rstsr_raise!(InvalidLayout, "This array is not contiguous by {:?}", default_order)?
        }
    };
    // SAFETY: `layout_reshapeable` returned a layout visiting exactly the same
    // elements as the validated input.
    unsafe { Ok(TensorBase::new_unchecked(storage, new_layout)) }
}

/// Assuming contiguous array, reshapes an array without changing its data.
///
/// Returns a view of the tensor with the new shape, assuming the tensor is contiguous.
/// This function returns a c-contiguous or f-contiguous view depending on the default order of
/// the device.
///
/// <div class="warning">
///
/// **Deprecated**
///
/// This function is deprecated since version 0.6.2. Use [`to_compatible_shape`] instead
/// which provides the same functionality with a more consistent API.
///
/// </div>
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The input tensor. Must be contiguous in the default order of the device (c-contiguous under
///     [`RowMajor`], f-contiguous under [`ColMajor`]).
///
/// - `shape`: `D2`
///
///   - The new shape of the tensor.
///   - The number of elements must match the original tensor.
///
/// # Returns
///
/// - [`TensorView<'_, T, B, D2>`]
///
///   - A view of the tensor with the new shape.
///
/// # Panics
///
/// Panics if
///
/// - The number of elements in the new shape does not match the original tensor.
/// - The tensor is not contiguous in the default order of the device.
///
/// # Migration guide
///
/// ```ignore
/// // Before
/// let view = to_shape_assume_contig(&tensor, shape);
///
/// // After
/// let view = to_compatible_shape(&tensor, shape, RowMajor);
/// // or use the device's default order
/// let view = to_compatible_shape(&tensor, shape, tensor.device().default_order());
/// ```
///
/// # See also
///
/// - [`to_compatible_shape`]: The recommended replacement with explicit order argument.
/// - [Python array API standard: `reshape`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.reshape.html)
#[deprecated(since = "0.6.2", note = "Use `to_compatible_shape` instead with explicit order argument")]
#[allow(deprecated)]
pub fn to_shape_assume_contig<R, T, B, D, D2>(tensor: &TensorAny<R, T, B, D>, shape: D2) -> TensorView<'_, T, B, D2>
where
    D: DimAPI,
    D2: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    into_shape_assume_contig_f(tensor.view(), shape).rstsr_unwrap()
}

/// Assuming contiguous array, reshapes an array without changing its data (fallible variant).
///
/// See also [`to_shape_assume_contig`].
#[deprecated(since = "0.6.2", note = "Use `to_compatible_shape_f` instead with explicit order argument")]
#[allow(deprecated)]
pub fn to_shape_assume_contig_f<R, T, B, D, D2>(
    tensor: &TensorAny<R, T, B, D>,
    shape: D2,
) -> Result<TensorView<'_, T, B, D2>>
where
    D: DimAPI,
    D2: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    into_shape_assume_contig_f(tensor.view(), shape)
}

/// Assuming contiguous array, reshapes an array without changing its data.
///
/// See also [`to_shape_assume_contig`].
#[deprecated(since = "0.6.2", note = "Use `into_compatible_shape` instead with explicit order argument")]
#[allow(deprecated)]
pub fn into_shape_assume_contig<R, T, B, D, D2>(tensor: TensorAny<R, T, B, D>, shape: D2) -> TensorAny<R, T, B, D2>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
    D2: DimAPI,
{
    into_shape_assume_contig_f(tensor, shape).rstsr_unwrap()
}

#[deprecated(since = "0.6.2", note = "Use `to_compatible_shape` instead with explicit order argument")]
#[allow(deprecated)]
pub use to_shape_assume_contig as reshape_assume_contig;
#[deprecated(since = "0.6.2", note = "Use `to_compatible_shape_f` instead with explicit order argument")]
#[allow(deprecated)]
pub use to_shape_assume_contig_f as reshape_assume_contig_f;

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    /// Assuming contiguous array, reshapes an array without changing its data.
    ///
    /// See also [`to_shape_assume_contig`].
    #[deprecated(since = "0.6.2", note = "Use `to_compatible_shape` instead with explicit order argument")]
    #[allow(deprecated)]
    pub fn reshape_assume_contig<D2>(&self, shape: D2) -> TensorView<'_, T, B, D2>
    where
        D2: DimAPI,
    {
        into_shape_assume_contig(self.view(), shape)
    }

    /// Assuming contiguous array, reshapes an array without changing its data (fallible variant).
    ///
    /// See also [`to_shape_assume_contig`].
    #[deprecated(since = "0.6.2", note = "Use `to_compatible_shape_f` instead with explicit order argument")]
    #[allow(deprecated)]
    pub fn reshape_assume_contig_f<D2>(&self, shape: D2) -> Result<TensorView<'_, T, B, D2>>
    where
        D2: DimAPI,
    {
        into_shape_assume_contig_f(self.view(), shape)
    }

    /// Assuming contiguous array, reshapes an array without changing its data.
    ///
    /// See also [`to_shape_assume_contig`].
    #[deprecated(since = "0.6.2", note = "Use `to_compatible_shape` instead with explicit order argument")]
    #[allow(deprecated)]
    pub fn to_shape_assume_contig<D2>(&self, shape: D2) -> TensorView<'_, T, B, D2>
    where
        D2: DimAPI,
    {
        into_shape_assume_contig(self.view(), shape)
    }

    /// Assuming contiguous array, reshapes an array without changing its data (fallible variant).
    ///
    /// See also [`to_shape_assume_contig`].
    #[deprecated(since = "0.6.2", note = "Use `to_compatible_shape_f` instead with explicit order argument")]
    #[allow(deprecated)]
    pub fn to_shape_assume_contig_f<D2>(&self, shape: D2) -> Result<TensorView<'_, T, B, D2>>
    where
        D2: DimAPI,
    {
        into_shape_assume_contig_f(self.view(), shape)
    }

    /// Assuming contiguous array, reshapes an array without changing its data.
    ///
    /// See also [`to_shape_assume_contig`].
    #[deprecated(since = "0.6.2", note = "Use `into_compatible_shape` instead with explicit order argument")]
    #[allow(deprecated)]
    pub fn into_shape_assume_contig<D2>(self, shape: D2) -> TensorAny<R, T, B, D2>
    where
        D2: DimAPI,
    {
        into_shape_assume_contig(self, shape)
    }

    /// Assuming contiguous array, reshapes an array without changing its data (fallible variant).
    ///
    /// See also [`to_shape_assume_contig`].
    #[deprecated(since = "0.6.2", note = "Use `into_compatible_shape_f` instead with explicit order argument")]
    #[allow(deprecated)]
    pub fn into_shape_assume_contig_f<D2>(self, shape: D2) -> Result<TensorAny<R, T, B, D2>>
    where
        D2: DimAPI,
    {
        into_shape_assume_contig_f(self, shape)
    }
}

/* #endregion */
