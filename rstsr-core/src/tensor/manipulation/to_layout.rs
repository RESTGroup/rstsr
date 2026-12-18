//! Convert a tensor to a specified layout: [`to_layout`] and its variants.

use crate::prelude_dev::*;

/* #region to_layout */

/// Convert tensor to a specified layout.
///
/// See also [`to_layout`].
pub fn change_layout_f<'a, R, T, B, D, D2>(
    tensor: TensorAny<R, T, B, D>,
    layout: Layout<D2>,
) -> Result<TensorCow<'a, T, B, D2>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    D2: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D2, D>,
{
    let shape = layout.shape();
    rstsr_assert_eq!(tensor.size(), shape.shape_size(), InvalidLayout)?;
    let same_layout = tensor.layout().to_dim::<IxD>()? == layout.to_dim::<IxD>()?;
    if same_layout {
        // no data cloned
        let (storage, _) = tensor.into_raw_parts();
        // SAFETY: layouts were compared equal above, so `layout` addresses exactly
        // what the validated tensor addressed.
        let tensor = unsafe { TensorBase::new_unchecked(storage, layout) };
        return Ok(tensor.into_cow());
    } else {
        // layout changed, or not c and f contiguous with same layout
        // clone data by assign
        let (storage_old, layout_old) = tensor.into_raw_parts();
        let device = storage_old.device();
        let (_, idx_max) = layout.bounds_index()?;
        let mut storage_new = device.uninit_impl(idx_max)?;
        device.assign_arbitary_uninit(storage_new.raw_mut(), &layout, storage_old.raw(), &layout_old)?;
        // SAFETY: `assign_arbitary_uninit` above filled every element of `layout`
        // (fresh storage sized to its bounds).
        let storage_new = unsafe { B::assume_init_impl(storage_new)? };
        // SAFETY: fresh storage sized to `layout`'s bounds and fully written by
        // `assign_arbitary_uninit` above; layout matches storage by construction.
        let tensor = unsafe { TensorBase::new_unchecked(storage_new, layout) };
        return Ok(tensor.into_cow());
    }
}

/// Convert tensor to a specified layout.
///
/// This function takes a reference to a tensor and a target layout, returning a [`TensorCow`]
/// that is either a view of the input, when the input layout already equals the target layout, or
/// a newly allocated copy with the requested layout.
///
/// The layout can differ from the original in shape, strides, or even dimensionality,
/// as long as the total number of elements remains the same.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// When the target layout has the same shape as the input, the result is order-independent: every
/// element keeps its multi-index. When the target layout changes the shape, the copy pairs the
/// input and the target by traversal in the device default order, the same order that
/// [`reshape`](reshape()) uses, so the element order of the result follows the device default
/// order. See [`order_semantics`](crate::order_semantics) for the general rule.
///
/// </div>
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The input tensor.
///
/// - `layout`: [`Layout<D2>`](Layout)
///
///   - The target layout for the output tensor (shape, strides, offset, and dimensionality).
///   - Its dimensionality type `D2` is the dimensionality type of the result, which may differ from
///     the dimensionality type of the input.
///
/// # Returns
///
/// - [`TensorCow<'_, T, B, D2>`](TensorCow)
///
///   - A view of the input if its layout already equals the target layout (same shape, offset, and
///     strides of the axes of size other than 0 or 1); otherwise a newly allocated owned tensor
///     with the specified layout.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// // Convert tensor to a different layout
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// println!("{:?}", a.layout());
/// // 2-Dim (dyn), contiguous: Cc
/// // shape: [3, 4], stride: [4, 1], offset: 0
///
/// // Convert to F-contiguous layout
/// let layout_f = [3, 4].f();
/// let b = a.to_layout(layout_f);
/// println!("{:?}", b.layout());
/// // 2-Dim, contiguous: Ff
/// // shape: [3, 4], stride: [1, 3], offset: 0
/// # assert!(b.f_contig());
/// # assert!(b.is_owned());
/// ```
///
/// A target layout with another shape reads the input and fills the result in the device default
/// order, like [`reshape`](reshape()):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// let b = a.to_layout([2, 6].c());
/// println!("{b}");
/// // [[ 0 1 2 3 4 5]
/// //  [ 6 7 8 9 10 11]]
/// # assert_eq!(b.shape(), &[2, 6]);
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// The same call on a device with the other default order fills the result in that order:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(ColMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// let b = a.to_layout([2, 6].c());
/// println!("{b}");
/// // [[ 0 2 4 6 8 10]
/// //  [ 1 3 5 7 9 11]]
/// # assert_eq!(b.shape(), &[2, 6]);
/// ```
///
/// # Panics
///
/// - Panics if the layout size does not match the tensor size.
/// - Panics if the internal copy path fails (e.g. a device allocation error).
///
/// For a fallible version, use [`to_layout_f`].
///
/// # Notes of API accordance
///
/// - ndarray: `as_standard_layout(self)` ([`ArrayBase::as_standard_layout`](https://docs.rs/ndarray/latest/ndarray/struct.ArrayBase.html#method.as_standard_layout))
/// - RSTSR: `tensor.to_layout(layout)` or `rt::to_layout(&tensor, layout)`
///
/// ndarray's `as_standard_layout` only produces the standard (row-major) layout of the same
/// shape, while RSTSR takes an arbitrary target layout, including one with another shape or
/// dimensionality type.
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - ndarray: [`ArrayBase::as_standard_layout`](https://docs.rs/ndarray/latest/ndarray/struct.ArrayBase.html#method.as_standard_layout)
///
/// ## Related functions in RSTSR
///
/// - [`reshape`]: Change the shape of a tensor (inputs shape instead of layout).
/// - [`to_contig`]: Convert tensor to C or F contiguous layout.
/// - [`transpose`]: Permute dimensions of a tensor (returns a view).
///
/// ## Variants of this function
///
/// - [`to_layout`] / [`to_layout_f`]: Non-consuming version that takes a reference and returns a
///   view or owned tensor.
/// - [`into_layout`] / [`into_layout_f`]: Consuming version that returns an owned tensor directly.
/// - [`change_layout`] / [`change_layout_f`]: Consuming version that returns a view or owned
///   tensor.
/// - Associated methods on [`TensorAny`]:
///
///   - [`TensorAny::to_layout`] / [`TensorAny::to_layout_f`]
///   - [`TensorAny::into_layout`] / [`TensorAny::into_layout_f`]
///   - [`TensorAny::change_layout`] / [`TensorAny::change_layout_f`]
pub fn to_layout<R, T, D, B, D2>(tensor: &TensorAny<R, T, B, D>, layout: Layout<D2>) -> TensorCow<'_, T, B, D2>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    D2: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D2, D>,
{
    change_layout_f(tensor.view(), layout).rstsr_unwrap()
}

/// Convert tensor to a specified layout.
///
/// See also [`to_layout`].
pub fn to_layout_f<R, T, D, B, D2>(
    tensor: &TensorAny<R, T, B, D>,
    layout: Layout<D2>,
) -> Result<TensorCow<'_, T, B, D2>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    D2: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D2, D>,
{
    change_layout_f(tensor.view(), layout)
}

/// Convert tensor to a specified layout.
///
/// See also [`to_layout`].
pub fn into_layout_f<'a, R, T, B, D, D2>(tensor: TensorAny<R, T, B, D>, layout: Layout<D2>) -> Result<Tensor<T, B, D2>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    D2: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, D2, D>
        + OpAssignAPI<T, D2>,
    <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
{
    change_layout_f(tensor, layout).map(|v| v.into_owned())
}

/// Convert tensor to a specified layout.
///
/// See also [`to_layout`].
pub fn into_layout<'a, R, T, B, D, D2>(tensor: TensorAny<R, T, B, D>, layout: Layout<D2>) -> Tensor<T, B, D2>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    D2: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, D2, D>
        + OpAssignAPI<T, D2>,
    <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
{
    into_layout_f(tensor, layout).rstsr_unwrap()
}

/// Convert tensor to a specified layout.
///
/// See also [`to_layout`].
pub fn change_layout<'a, R, T, B, D, D2>(tensor: TensorAny<R, T, B, D>, layout: Layout<D2>) -> TensorCow<'a, T, B, D2>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    D2: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D2, D>,
{
    change_layout_f(tensor, layout).rstsr_unwrap()
}

impl<'a, R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T>,
{
    /// Convert tensor to a specified layout.
    ///
    /// See also [`to_layout`].
    pub fn to_layout<D2>(&self, layout: Layout<D2>) -> TensorCow<'_, T, B, D2>
    where
        D2: DimAPI,
        B: OpAssignArbitaryAPI<T, D2, D>,
    {
        to_layout(self, layout)
    }

    /// Convert tensor to a specified layout.
    ///
    /// See also [`to_layout`].
    pub fn to_layout_f<D2>(&self, layout: Layout<D2>) -> Result<TensorCow<'_, T, B, D2>>
    where
        D2: DimAPI,
        B: OpAssignArbitaryAPI<T, D2, D>,
    {
        to_layout_f(self, layout)
    }

    /// Convert tensor to a specified layout.
    ///
    /// See also [`to_layout`].
    pub fn into_layout_f<D2>(self, layout: Layout<D2>) -> Result<Tensor<T, B, D2>>
    where
        D2: DimAPI,
        B: DeviceRawAPI<MaybeUninit<T>> + OpAssignArbitaryAPI<T, D2, D> + OpAssignAPI<T, D2>,
        <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
    {
        into_layout_f(self, layout)
    }

    /// Convert tensor to a specified layout.
    ///
    /// See also [`to_layout`].
    pub fn into_layout<D2>(self, layout: Layout<D2>) -> Tensor<T, B, D2>
    where
        D2: DimAPI,
        B: DeviceRawAPI<MaybeUninit<T>> + OpAssignArbitaryAPI<T, D2, D> + OpAssignAPI<T, D2>,
        <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
    {
        into_layout(self, layout)
    }

    /// Convert tensor to a specified layout.
    ///
    /// See also [`to_layout`].
    pub fn change_layout_f<D2>(self, layout: Layout<D2>) -> Result<TensorCow<'a, T, B, D2>>
    where
        D2: DimAPI,
        B: OpAssignArbitaryAPI<T, D2, D>,
    {
        change_layout_f(self, layout)
    }

    /// Convert tensor to a specified layout.
    ///
    /// See also [`to_layout`].
    pub fn change_layout<D2>(self, layout: Layout<D2>) -> TensorCow<'a, T, B, D2>
    where
        D2: DimAPI,
        B: OpAssignArbitaryAPI<T, D2, D>,
    {
        change_layout(self, layout)
    }
}

/* #endregion */
