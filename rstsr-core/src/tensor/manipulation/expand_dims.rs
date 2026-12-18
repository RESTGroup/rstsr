//! Insert size-1 axes into a tensor: [`expand_dims`] and its variants.

use crate::prelude_dev::*;

/// Expands the shape of an array by inserting a new axis (dimension) of size one at the position
/// specified by `axis`.
///
/// See also [`expand_dims`].
pub fn into_expand_dims_f<S, D>(
    tensor: TensorBase<S, D>,
    axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
) -> Result<TensorBase<S, IxD>>
where
    D: DimAPI,
{
    // convert axis to negative indexes and sort
    let ndim = tensor.ndim();
    let (storage, layout) = tensor.into_raw_parts();
    let mut layout = layout.into_dim::<IxD>()?;
    let axes = axes.try_into().map_err(Into::into)?;
    let len_axes = axes.as_ref().len();
    let axes = normalize_axes_index(axes, ndim + len_axes, false, true)?;
    for axis in axes {
        layout = layout.dim_insert(axis)?;
    }
    // SAFETY: `dim_insert` adds a size-1 axis to the validated layout — same
    // elements, same storage.
    unsafe { Ok(TensorBase::new_unchecked(storage, layout)) }
}

/// Expands the shape of an array by inserting a new axis (dimension) of size one at the position
/// specified by `axis`.
///
/// Inserting an axis only changes the layout: the result is a view over the same elements. The
/// dimensionality type of the result is always dynamic ([`IxD`]), whatever the dimensionality type
/// of the input.
/// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The input tensor.
///   - Note on variant [`into_expand_dims`]: This takes ownership [`Tensor<R, T, B, D>`] of input
///     tensor, and will not perform change to underlying data, only layout changes.
///
/// - `axes`: TryInto [`AxesIndex<isize>`]
///
///   - Position in the expanded axes where the new axis (or axes) is placed.
///   - Negative values are supported and indicate counting dimensions from the back.
///   - Overloads:
///     - An integer: insert one size-1 axis at that position of the result.
///     - A tuple, array, [`Vec`], or slice of `k` integers: insert `k` size-1 axes. The positions
///       refer to the axes of the result, so for an input with `N` axes every position in
///       `0..=N+k-1` is valid.
///     - `()`: an empty axis list, which inserts no axis and returns a view of the same shape.
///   - `None` is not supported by this function and panics before any validation, in the fallible
///     variant as well.
///
/// # Returns
///
/// - [`TensorView<'_, T, B, IxD>`](TensorView)
///
///   - A view of the input tensor with the new axis (or axes) inserted.
///   - If you want to convert the tensor itself (taking the ownership instead of returning view),
///     use [`into_expand_dims`] instead.
///
/// # Examples
///
/// Expand dims at axis 0, which is equivalent to `x.i(None)`:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let x = rt::arange((2, &device));
/// let y = x.expand_dims(0);
/// println!("{y}");
/// // [[ 0 1]]
/// println!("y shape: {:?}", y.shape());
/// // y shape: [1, 2]
/// # assert_eq!(y.shape(), &[1, 2]);
/// # assert_eq!(x.i(None).shape(), y.shape());
/// ```
///
/// Several axes can be inserted at once; the positions refer to the axes of the result:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let x = rt::arange((2, &device));
/// let y = x.expand_dims([0, 2]);
/// println!("{y}");
/// // [[[ 0]
/// //   [ 1]]]
/// println!("y shape: {:?}", y.shape());
/// // y shape: [1, 2, 1]
/// # assert_eq!(y.shape(), &[1, 2, 1]);
/// # assert_eq!(x.i((None, Ellipsis, None)).shape(), &[1, 2, 1]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `expand_dims(x, /, axis)` ([`expand_dims` in Array-API](https://data-apis.org/array-api/latest/API_specification/generated/array_api.expand_dims.html))
/// - NumPy: `expand_dims(a, axis)` ([`numpy.expand_dims`](https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html))
/// - RSTSR: `rt::expand_dims(tensor, axes)`
///
/// # Panics
///
/// - Panics if `axes` is `None`.
/// - Panics if an insertion position is out of bounds, that is, outside `[-N-k, N+k-1]` for `k`
///   inserted axes and an input with `N` axes.
/// - Panics if the expanded axes contain duplicated values.
///
/// For a fallible version, use [`expand_dims_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Array-API: [`expand_dims`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.expand_dims.html)
/// - NumPy: [`numpy.expand_dims`](https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html)
///
/// ## Related functions in RSTSR
///
/// - [`i`](TensorAny::i) or [`slice`](slice()): Basic indexing and slicing of tensors, without
///   modification of the underlying data.
/// - [`squeeze`]: Removes singleton dimensions (axes) from `x`.
///
/// ## Variants of this function
///
/// - [`expand_dims`] / [`expand_dims_f`]: Returning a view.
/// - [`into_expand_dims`] / [`into_expand_dims_f`]: Consuming version.
/// - [`unsqueeze`] / [`unsqueeze_f`]: Alias of [`expand_dims`] / [`expand_dims_f`].
/// - [`into_unsqueeze`] / [`into_unsqueeze_f`]: Alias of [`into_expand_dims`] /
///   [`into_expand_dims_f`].
///
/// - Associated methods on [`TensorAny`]:
///
///   - [`TensorAny::expand_dims`] / [`TensorAny::expand_dims_f`]
///   - [`TensorAny::into_expand_dims`] / [`TensorAny::into_expand_dims_f`]
///   - [`TensorAny::unsqueeze`] / [`TensorAny::unsqueeze_f`]
///   - [`TensorAny::into_unsqueeze`] / [`TensorAny::into_unsqueeze_f`]
pub fn expand_dims<R, T, B, D>(
    tensor: &TensorAny<R, T, B, D>,
    axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
) -> TensorView<'_, T, B, IxD>
where
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    into_expand_dims_f(tensor.view(), axes).rstsr_unwrap()
}

/// Expands the shape of an array by inserting a new axis (dimension) of size one at the position
/// specified by `axis`.
///
/// See also [`expand_dims`].
pub fn expand_dims_f<R, T, B, D>(
    tensor: &TensorAny<R, T, B, D>,
    axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
) -> Result<TensorView<'_, T, B, IxD>>
where
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    into_expand_dims_f(tensor.view(), axes)
}

/// Expands the shape of an array by inserting a new axis (dimension) of size one at the position
/// specified by `axis`.
///
/// See also [`expand_dims`].
pub fn into_expand_dims<S, D>(
    tensor: TensorBase<S, D>,
    axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
) -> TensorBase<S, IxD>
where
    D: DimAPI,
{
    into_expand_dims_f(tensor, axes).rstsr_unwrap()
}

pub use expand_dims as unsqueeze;
pub use expand_dims_f as unsqueeze_f;
pub use into_expand_dims as into_unsqueeze;
pub use into_expand_dims_f as into_unsqueeze_f;

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    /// Expands the shape of an array by inserting a new axis (dimension) of size one at the
    /// position specified by `axis`.
    ///
    /// See also [`expand_dims`].
    pub fn expand_dims(&self, axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>) -> TensorView<'_, T, B, IxD> {
        into_expand_dims(self.view(), axes)
    }

    /// Expands the shape of an array by inserting a new axis (dimension) of size one at the
    /// position specified by `axis`.
    ///
    /// See also [`expand_dims`].
    pub fn expand_dims_f(
        &self,
        axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    ) -> Result<TensorView<'_, T, B, IxD>> {
        into_expand_dims_f(self.view(), axes)
    }

    /// Expands the shape of an array by inserting a new axis (dimension) of size one at the
    /// position specified by `axis`.
    ///
    /// See also [`expand_dims`].
    pub fn into_expand_dims(self, axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>) -> TensorAny<R, T, B, IxD> {
        into_expand_dims(self, axes)
    }

    /// Expands the shape of an array by inserting a new axis (dimension) of size one at the
    /// position specified by `axis`.
    ///
    /// See also [`expand_dims`].
    pub fn into_expand_dims_f(
        self,
        axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    ) -> Result<TensorAny<R, T, B, IxD>> {
        into_expand_dims_f(self, axes)
    }

    /// Expands the shape of an array by inserting a new axis (dimension) of size one at the
    /// position specified by `axis`.
    ///
    /// See also [`expand_dims`].
    pub fn unsqueeze(&self, axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>) -> TensorView<'_, T, B, IxD> {
        self.expand_dims(axes)
    }

    /// Expands the shape of an array by inserting a new axis (dimension) of size one at the
    /// position specified by `axis`.
    ///
    /// See also [`expand_dims`].
    pub fn unsqueeze_f(
        &self,
        axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    ) -> Result<TensorView<'_, T, B, IxD>> {
        self.expand_dims_f(axes)
    }

    /// Expands the shape of an array by inserting a new axis (dimension) of size one at the
    /// position specified by `axis`.
    ///
    /// See also [`expand_dims`].
    pub fn into_unsqueeze(self, axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>) -> TensorAny<R, T, B, IxD> {
        self.into_expand_dims(axes)
    }

    /// Expands the shape of an array by inserting a new axis (dimension) of size one at the
    /// position specified by `axis`.
    ///
    /// See also [`expand_dims`].
    pub fn into_unsqueeze_f(
        self,
        axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    ) -> Result<TensorAny<R, T, B, IxD>> {
        self.into_expand_dims_f(axes)
    }
}
