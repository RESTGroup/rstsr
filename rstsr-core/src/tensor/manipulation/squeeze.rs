//! Remove size-1 axes from a tensor: [`squeeze`] and its variants.

use crate::prelude_dev::*;

/// Removes singleton dimensions (axes) from a tensor.
///
/// See also [`squeeze`].
pub fn into_squeeze_f<S, D>(
    tensor: TensorBase<S, D>,
    axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
) -> Result<TensorBase<S, IxD>>
where
    D: DimAPI,
{
    // convert axis to positive indexes and (reversed) sort
    let ndim: isize = TryInto::<isize>::try_into(tensor.ndim())?;
    let (storage, layout) = tensor.into_raw_parts();
    let mut layout = layout.into_dim::<IxD>()?;
    let axes = axes.try_into().map_err(Into::into)?;
    let axes = match axes {
        AxesIndex::None => {
            // find all axes with size 1
            let mut axes: Vec<isize> = Vec::new();
            for i in (0..ndim).rev() {
                if layout.shape()[i as usize] == 1 {
                    axes.push(i);
                }
            }
            axes
        },
        _ => {
            let mut axes: Vec<isize> = axes.as_ref().iter().map(|&v| if v >= 0 { v } else { v + ndim }).collect();
            axes.sort_by(|a, b| b.cmp(a));
            // scan every axis: checking only the descending-sort head let mixed
            // lists like (-4, 0) through (the invalid -1 survived the sort)
            if axes.iter().any(|&v| v < 0) {
                return Err(rstsr_error!(InvalidValue, "Some negative index is too small."));
            }
            // check no two axis are the same
            for i in 0..axes.len().saturating_sub(1) {
                rstsr_assert!(axes[i] != axes[i + 1], InvalidValue, "Same axes is not allowed here.")?;
            }
            axes
        },
    };
    // perform squeeze
    for &axis in axes.iter() {
        layout = layout.dim_eliminate(axis)?;
    }
    // SAFETY: `dim_remove` drops size-1 axes of the validated layout — same
    // elements, same storage.
    unsafe { Ok(TensorBase::new_unchecked(storage, layout)) }
}

/// Removes singleton dimensions (axes) from `x`.
///
/// See also [`squeeze`].
pub fn into_squeeze<S, D>(
    tensor: TensorBase<S, D>,
    axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
) -> TensorBase<S, IxD>
where
    D: DimAPI,
{
    into_squeeze_f(tensor, axes).rstsr_unwrap()
}

/// Removes singleton dimensions (axes) from a tensor.
///
/// Removing an axis only changes the layout: the result is a view over the same elements. The
/// dimensionality type of the result is always dynamic ([`IxD`]), whatever the dimensionality type
/// of the input.
///
/// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The input tensor.
///   - Note on variant [`into_squeeze`]: This takes ownership [`Tensor<R, T, B, D>`] of input
///     tensor, and will not perform change to underlying data, only layout changes.
///
/// - `axes`: TryInto [`AxesIndex<isize>`]
///
///   - The axis (or axes) to squeeze.
///   - Negative values are supported and indicate counting dimensions from the back.
///   - Each axis in `axes` must have size 1; otherwise an error is raised.
///   - Overloads:
///     - An integer: remove that size-1 axis.
///     - A tuple, array, [`Vec`], or slice of integers: remove each listed size-1 axis.
///     - `None`: remove every axis with size 1.
///     - `()`: an empty axis list, which removes no axis and returns a view of the input tensor.
///
/// # Returns
///
/// - [`TensorView<'_, T, B, IxD>`](TensorView)
///
///   - A view of the input tensor with the specified singleton dimensions removed.
///   - The underlying data is not copied; only the layout of the view is modified.
///   - If you want to convert the tensor itself (taking the ownership instead of returning view),
///     use [`into_squeeze`] instead.
///
/// # Examples
///
/// A single axis removes only that axis, while `None` removes every axis with size 1:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a: Tensor<f64, _> = rt::zeros(([1, 3, 1, 4], &device));
/// let b = a.squeeze(0);
/// println!("{:?}", b.shape());
/// // [3, 1, 4]
/// let c = a.squeeze(None);
/// println!("{:?}", c.shape());
/// // [3, 4]
/// # assert_eq!(b.shape(), &[3, 1, 4]);
/// # assert_eq!(c.shape(), &[3, 4]);
/// # assert_eq!(a.squeeze([0, 2]).shape(), &[3, 4]);
/// # assert_eq!(a.squeeze(()).shape(), &[1, 3, 1, 4]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `squeeze(x, /, axis)` ([`squeeze`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.squeeze.html))
/// - NumPy: `squeeze(a, axis=None)` ([`numpy.squeeze`](https://numpy.org/doc/stable/reference/generated/numpy.squeeze.html))
/// - RSTSR: `rt::squeeze(tensor, axes)`
///
/// RSTSR's behavior matches NumPy and Array-API:
/// - `a.squeeze(None)` squeezes all axes with size 1
/// - `a.squeeze(())` squeezes no axes (returns a view of the original tensor)
///
/// # Panics
///
/// - Panics if an axis specified does not have size 1.
/// - Panics if an axis is out of bounds, that is, outside `[-ndim, ndim-1]`.
/// - Panics if `axes` has duplicated values.
///
/// For a fallible version, use [`squeeze_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Array-API: [`squeeze`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.squeeze.html)
/// - NumPy: [`numpy.squeeze`](https://numpy.org/doc/stable/reference/generated/numpy.squeeze.html)
///
/// ## Related functions in RSTSR
///
/// - [`expand_dims`]: Adds singleton dimensions (axes) to a tensor.
///
/// ## Variants of this function
///
/// - [`squeeze`] / [`squeeze_f`]: Returning a view.
/// - [`into_squeeze`] / [`into_squeeze_f`]: Consuming version.
/// - Associated methods on [`TensorAny`]:
///
///   - [`TensorAny::squeeze`] / [`TensorAny::squeeze_f`]
///   - [`TensorAny::into_squeeze`] / [`TensorAny::into_squeeze_f`]
pub fn squeeze<R, T, B, D>(
    tensor: &TensorAny<R, T, B, D>,
    axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
) -> TensorView<'_, T, B, IxD>
where
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    into_squeeze_f(tensor.view(), axes).rstsr_unwrap()
}

/// Removes singleton dimensions (axes) from a tensor.
///
/// See also [`squeeze`].
pub fn squeeze_f<R, T, B, D>(
    tensor: &TensorAny<R, T, B, D>,
    axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
) -> Result<TensorView<'_, T, B, IxD>>
where
    D: DimAPI,
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
{
    into_squeeze_f(tensor.view(), axes)
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw>,
    B: DeviceAPI<T>,
    D: DimAPI,
{
    /// Removes singleton dimensions (axes) from a tensor.
    ///
    /// See also [`squeeze`].
    pub fn squeeze(&self, axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>) -> TensorView<'_, T, B, IxD> {
        squeeze(self, axes)
    }

    /// Removes singleton dimensions (axes) from a tensor.
    ///
    /// See also [`squeeze`].
    pub fn squeeze_f(
        &self,
        axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    ) -> Result<TensorView<'_, T, B, IxD>> {
        squeeze_f(self, axes)
    }

    /// Removes singleton dimensions (axes) from a tensor.
    ///
    /// See also [`squeeze`].
    pub fn into_squeeze(self, axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>) -> TensorAny<R, T, B, IxD> {
        into_squeeze(self, axes)
    }

    /// Removes singleton dimensions (axes) from a tensor.
    ///
    /// See also [`squeeze`].
    pub fn into_squeeze_f(
        self,
        axes: impl TryInto<AxesIndex<isize>, Error: Into<Error>>,
    ) -> Result<TensorAny<R, T, B, IxD>> {
        into_squeeze_f(self, axes)
    }
}
