//! Convert a tensor to a contiguous or preferred layout: [`to_contig`], [`to_prefer`], and their
//! variants.

use crate::prelude_dev::*;

/* #region to_contig */

/// Convert tensor to contiguous layout.
///
/// See also [`to_contig`].
pub fn change_contig_f<'a, R, T, B, D>(
    tensor: TensorAny<R, T, B, D>,
    order: FlagOrder,
) -> Result<TensorCow<'a, T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    // view decision follows the NumPy-style contiguity flags (singleton-axis
    // strides are irrelevant), not exact layout equality
    let is_contig = match order {
        RowMajor => tensor.layout().c_contig(),
        ColMajor => tensor.layout().f_contig(),
    };
    if is_contig {
        // no copy: return a view with singleton-axis strides reset, so the
        // layout becomes the usual contiguous one over the same elements
        let layout_old = tensor.layout().clone();
        let shape = layout_old.shape().clone();
        let layout_new = match order {
            RowMajor => shape.new_c_contig(Some(layout_old.offset())),
            ColMajor => shape.new_f_contig(Some(layout_old.offset())),
        };
        let (storage, _) = tensor.into_raw_parts();
        // safety: `is_contig` ensures the normalized layout references exactly
        // the same elements of `storage` as the original layout
        let tensor = unsafe { TensorBase::new_unchecked(storage, layout_new) };
        return Ok(tensor.into_cow());
    }
    // layout is not contiguous in the requested order; copy data by assign
    let shape = tensor.shape().clone();
    let layout_new = match order {
        RowMajor => shape.new_c_contig(None),
        ColMajor => shape.new_f_contig(None),
    };
    change_layout_f(tensor, layout_new)
}

/// Convert tensor to contiguous layout.
///
/// This function takes a reference to a tensor and returns a [`TensorCow`] that is
/// either a view (if the tensor is already contiguous with the requested order) or
/// a newly allocated contiguous copy. Contiguity is decided by the NumPy-style
/// flags ([`TensorBase::c_contig`] / [`TensorBase::f_contig`]), so a
/// padded-singleton tensor is returned as a view; the singleton-axis strides of
/// a viewed result are reset, making the layout the usual contiguous one.
///
/// The `order` argument, not the device default order, decides the layout of the result.
///
/// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The input tensor.
///
/// - `order`: [`FlagOrder`]
///
///   - The target memory layout order ([`RowMajor`] for C-contiguous, [`ColMajor`] for
///     F-contiguous).
///
/// # Returns
///
/// - [`TensorCow<'_, T, B, D>`](TensorCow)
///
///   - A view if the input is already contiguous in the requested order; otherwise a newly
///     allocated contiguous copy.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// // Create a non-contiguous tensor to contiguous
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// let sliced = a.i((.., slice!(None, None, 2))); // Every other column
/// println!("{:?}", sliced.layout());
/// // 2-Dim (dyn), contiguous: Custom
/// // shape: [3, 2], stride: [4, 2], offset: 0
///
/// // Convert to C-contiguous
/// let contig = sliced.to_contig(RowMajor);
/// println!("{:?}", contig.layout());
/// // 2-Dim (dyn), contiguous: Cc
/// // shape: [3, 2], stride: [2, 1], offset: 0
/// ```
///
/// A padded-singleton tensor that is already contiguous by the NumPy-style
/// flags is returned as a view, with the singleton-axis stride reset:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let reshaped = rt::arange((15, &device)).into_shape([3, 5]);
/// let parent = reshaped.to_contig(ColMajor);
/// let a = parent.i((.., 0..1)); // shape [3, 1], stride [1, 3]
/// println!("{:?}", a.layout());
/// // 2-Dim (dyn), contiguous: CcFf
/// // shape: [3, 1], stride: [1, 3], offset: 0
///
/// let b = a.to_contig(RowMajor); // no copy; stride reset to [1, 1]
/// println!("{:?}", b.layout());
/// // 2-Dim (dyn), contiguous: CcFf
/// // shape: [3, 1], stride: [1, 1], offset: 0
/// # assert!(!b.is_owned());
/// # assert_eq!(b.stride(), &[1, 1]);
/// ```
///
/// # Panics
///
/// - Panics if the internal copy path fails (e.g. an overflowing element count or a device
///   allocation error).
///
/// For a fallible version, use [`to_contig_f`].
///
/// # Notes of API accordance
///
/// - NumPy: `ascontiguousarray(a, dtype=None, ...)` ([`numpy.ascontiguousarray`](https://numpy.org/doc/stable/reference/generated/numpy.ascontiguousarray.html))
/// - NumPy: `asfortranarray(a, dtype=None, ...)` ([`numpy.asfortranarray`](https://numpy.org/doc/stable/reference/generated/numpy.asfortranarray.html))
/// - RSTSR: `tensor.to_contig(order)` or `rt::to_contig(&tensor, order)`
///
/// NumPy selects C or Fortran order by the function called, while RSTSR takes the order as a
/// [`FlagOrder`] argument. RSTSR returns a [`TensorCow`], which borrows the input when the input
/// is already contiguous in the requested order and owns a fresh copy otherwise. NumPy's
/// `ascontiguousarray` and `asfortranarray` also pass `ndmin=1`, so a zero-dimensional input
/// becomes one-dimensional there, while RSTSR keeps the shape.
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: [`numpy.ascontiguousarray`](https://numpy.org/doc/stable/reference/generated/numpy.ascontiguousarray.html)
///   / [`numpy.asfortranarray`](https://numpy.org/doc/stable/reference/generated/numpy.asfortranarray.html)
///
/// ## Related functions in RSTSR
///
/// - [`reshape`]: Change the shape of a tensor without changing its data layout (returns
///   copy-on-write tensor, view or necessarily clone). Reshape function inputs shape instead of
///   layout.
/// - [`to_prefer`]: Only converts if not already in preferred layout.
///
/// ## Variants of this function
///
/// - [`to_contig`] / [`to_contig_f`]: Non-consuming version that takes a reference and returns a
///   view or owned tensor.
/// - [`into_contig`] / [`into_contig_f`]: Consuming version that returns an owned tensor directly.
/// - [`change_contig`] / [`change_contig_f`]: Consuming version that returns a view or owned
///   tensor.
/// - Associated methods on [`TensorAny`]:
///
///   - [`TensorAny::to_contig`] / [`TensorAny::to_contig_f`]
///   - [`TensorAny::into_contig`] / [`TensorAny::into_contig_f`]
///   - [`TensorAny::change_contig`] / [`TensorAny::change_contig_f`]
pub fn to_contig<R, T, B, D>(tensor: &TensorAny<R, T, B, D>, order: FlagOrder) -> TensorCow<'_, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    to_contig_f(tensor, order).rstsr_unwrap()
}

/// Convert tensor to contiguous layout.
///
/// See also [`to_contig`].
pub fn to_contig_f<R, T, B, D>(tensor: &TensorAny<R, T, B, D>, order: FlagOrder) -> Result<TensorCow<'_, T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    change_contig_f(tensor.view(), order)
}

/// Convert tensor to contiguous layout.
///
/// See also [`to_contig`].
pub fn into_contig_f<'a, R, T, B, D>(tensor: TensorAny<R, T, B, D>, order: FlagOrder) -> Result<Tensor<T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, D, D>
        + OpAssignAPI<T, D>,
    <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
{
    change_contig_f(tensor, order).map(|v| v.into_owned())
}

/// Convert tensor to contiguous layout.
///
/// See also [`to_contig`].
pub fn change_contig<'a, R, T, B, D>(tensor: TensorAny<R, T, B, D>, order: FlagOrder) -> TensorCow<'a, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    change_contig_f(tensor, order).rstsr_unwrap()
}

/// Convert tensor to contiguous layout.
///
/// See also [`to_contig`].
pub fn into_contig<'a, R, T, B, D>(tensor: TensorAny<R, T, B, D>, order: FlagOrder) -> Tensor<T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, D, D>
        + OpAssignAPI<T, D>,
    <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
{
    into_contig_f(tensor, order).rstsr_unwrap()
}

impl<'a, R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T>,
{
    /// Convert tensor to contiguous layout.
    ///
    /// See also [`to_contig`].
    pub fn to_contig(&self, order: FlagOrder) -> TensorCow<'_, T, B, D>
    where
        B: OpAssignArbitaryAPI<T, D, D>,
    {
        to_contig(self, order)
    }

    /// Convert tensor to contiguous layout.
    ///
    /// See also [`to_contig`].
    pub fn to_contig_f(&self, order: FlagOrder) -> Result<TensorCow<'_, T, B, D>>
    where
        B: OpAssignArbitaryAPI<T, D, D>,
    {
        to_contig_f(self, order)
    }

    /// Convert tensor to contiguous layout.
    ///
    /// See also [`to_contig`].
    pub fn into_contig_f(self, order: FlagOrder) -> Result<Tensor<T, B, D>>
    where
        B: DeviceRawAPI<MaybeUninit<T>> + OpAssignArbitaryAPI<T, D, D> + OpAssignAPI<T, D>,
        <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
    {
        into_contig_f(self, order)
    }

    /// Convert tensor to contiguous layout.
    ///
    /// # See also
    ///
    /// Refer to [`to_contig`] for more detailed documentation.
    pub fn into_contig(self, order: FlagOrder) -> Tensor<T, B, D>
    where
        B: DeviceRawAPI<MaybeUninit<T>> + OpAssignArbitaryAPI<T, D, D> + OpAssignAPI<T, D>,
        <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
    {
        into_contig(self, order)
    }

    /// Convert tensor to contiguous layout.
    ///
    /// See also [`to_contig`].
    pub fn change_contig_f(self, order: FlagOrder) -> Result<TensorCow<'a, T, B, D>>
    where
        B: OpAssignArbitaryAPI<T, D, D>,
    {
        change_contig_f(self, order)
    }

    /// Convert tensor to contiguous layout.
    ///
    /// See also [`to_contig`].
    pub fn change_contig(self, order: FlagOrder) -> TensorCow<'a, T, B, D>
    where
        B: OpAssignArbitaryAPI<T, D, D>,
    {
        change_contig(self, order)
    }
}

/* #endregion */

/* #region to_prefer */

/// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
///
/// See also [`to_prefer`].
pub fn change_prefer_f<'a, R, T, B, D>(
    tensor: TensorAny<R, T, B, D>,
    order: FlagOrder,
) -> Result<TensorCow<'a, T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    if (order == RowMajor && tensor.c_prefer()) || (order == ColMajor && tensor.f_prefer()) {
        Ok(tensor.into_cow())
    } else {
        change_contig_f(tensor, order)
    }
}

/// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
///
/// This function checks whether the layout of the tensor already prefers the specified order
/// ([`TensorBase::c_prefer`] for [`RowMajor`], [`TensorBase::f_prefer`] for [`ColMajor`]). If it
/// does, a view of the input is returned without copying data and without changing its strides.
/// Otherwise, data is copied to a new contiguous layout in the specified order.
///
/// Preference is weaker than contiguity: it only requires the strides of the non-singleton axes
/// to be ordered for an iteration in the specified order, with a unit innermost stride, so a
/// layout with gaps between rows still prefers that order. Use [`to_contig`] when the result must
/// be contiguous.
///
/// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny)
///
///   - The input tensor.
///
/// - `order`: [`FlagOrder`]
///
///   - The memory layout order ([`RowMajor`] or [`ColMajor`]).
///
/// # Returns
///
/// - [`TensorCow<'_, T, B, D>`](TensorCow)
///
///   - A view of the input if its layout already prefers the requested order; otherwise a newly
///     allocated contiguous copy.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([4, 3]);
/// let rows = a.i((slice!(None, None, 2), ..)); // every other row
/// println!("{:?}", rows.stride());
/// // [6, 1]
///
/// // the strides are already ordered for row-major iteration: no copy
/// let preferred = rows.to_prefer(RowMajor);
/// println!("{:?}", preferred.stride());
/// // [6, 1]
///
/// // the layout has gaps, so contiguity requires a copy
/// let contig = rows.to_contig(RowMajor);
/// println!("{:?}", contig.stride());
/// // [3, 1]
/// # assert!(!preferred.is_owned());
/// # assert!(contig.is_owned());
/// ```
///
/// # Panics
///
/// - Panics if the internal copy path fails (e.g. an overflowing element count or a device
///   allocation error).
///
/// For a fallible version, use [`to_prefer_f`].
///
/// # Notes of API accordance
///
/// - NumPy: `ascontiguousarray(a, dtype=None, ...)` ([`numpy.ascontiguousarray`](https://numpy.org/doc/stable/reference/generated/numpy.ascontiguousarray.html))
/// - NumPy: `asfortranarray(a, dtype=None, ...)` ([`numpy.asfortranarray`](https://numpy.org/doc/stable/reference/generated/numpy.asfortranarray.html))
/// - RSTSR: `tensor.to_prefer(order)` or `rt::to_prefer(&tensor, order)`
///
/// The preference test is RSTSR's own notion of a layout that iterates well in the requested
/// order; NumPy has no direct counterpart of the weaker-than-contiguous check.
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: [`numpy.ascontiguousarray`](https://numpy.org/doc/stable/reference/generated/numpy.ascontiguousarray.html)
///   / [`numpy.asfortranarray`](https://numpy.org/doc/stable/reference/generated/numpy.asfortranarray.html)
///
/// ## Related functions in RSTSR
///
/// - [`reshape`]: Change the shape of a tensor without changing its data layout (returns
///   copy-on-write tensor, view or necessarily clone). Reshape function inputs shape instead of
///   layout.
/// - [`to_contig`]: Always converts to a contiguous layout in the requested order.
///
/// ## Variants of this function
///
/// - [`to_prefer`] / [`to_prefer_f`]: Non-consuming version that takes a reference and returns a
///   view or owned tensor.
/// - [`into_prefer`] / [`into_prefer_f`]: Consuming version that returns an owned tensor directly.
/// - [`change_prefer`] / [`change_prefer_f`]: Consuming version that returns a view or owned
///   tensor.
/// - Associated methods on [`TensorAny`]:
///
///   - [`TensorAny::to_prefer`] / [`TensorAny::to_prefer_f`]
///   - [`TensorAny::into_prefer`] / [`TensorAny::into_prefer_f`]
///   - [`TensorAny::change_prefer`] / [`TensorAny::change_prefer_f`]
pub fn to_prefer<R, T, B, D>(tensor: &TensorAny<R, T, B, D>, order: FlagOrder) -> TensorCow<'_, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    to_prefer_f(tensor, order).rstsr_unwrap()
}

/// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
///
/// See also [`to_prefer`].
pub fn to_prefer_f<R, T, B, D>(tensor: &TensorAny<R, T, B, D>, order: FlagOrder) -> Result<TensorCow<'_, T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    change_prefer_f(tensor.view(), order)
}

/// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
///
/// See also [`to_prefer`].
pub fn into_prefer_f<'a, R, T, B, D>(tensor: TensorAny<R, T, B, D>, order: FlagOrder) -> Result<Tensor<T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, D, D>
        + OpAssignAPI<T, D>,
    <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
{
    change_prefer_f(tensor, order).map(|v| v.into_owned())
}

/// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
///
/// See also [`to_prefer`].
pub fn change_prefer<'a, R, T, B, D>(tensor: TensorAny<R, T, B, D>, order: FlagOrder) -> TensorCow<'a, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    change_prefer_f(tensor, order).rstsr_unwrap()
}

/// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
///
/// See also [`to_prefer`].
pub fn into_prefer<'a, R, T, B, D>(tensor: TensorAny<R, T, B, D>, order: FlagOrder) -> Tensor<T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, D, D>
        + OpAssignAPI<T, D>,
    <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
{
    into_prefer_f(tensor, order).rstsr_unwrap()
}

impl<'a, R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = B::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T> + DeviceCreationAnyAPI<T>,
{
    /// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
    ///
    /// See also [`to_prefer`].
    pub fn to_prefer(&self, order: FlagOrder) -> TensorCow<'_, T, B, D>
    where
        B: OpAssignArbitaryAPI<T, D, D>,
    {
        to_prefer(self, order)
    }

    /// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
    ///
    /// See also [`to_prefer`].
    pub fn to_prefer_f(&self, order: FlagOrder) -> Result<TensorCow<'_, T, B, D>>
    where
        B: OpAssignArbitaryAPI<T, D, D>,
    {
        to_prefer_f(self, order)
    }

    /// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
    ///
    /// See also [`to_prefer`].
    pub fn into_prefer_f(self, order: FlagOrder) -> Result<Tensor<T, B, D>>
    where
        B: DeviceRawAPI<MaybeUninit<T>> + OpAssignArbitaryAPI<T, D, D> + OpAssignAPI<T, D>,
        <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
    {
        into_prefer_f(self, order)
    }

    /// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
    ///
    /// See also [`to_prefer`].
    pub fn into_prefer(self, order: FlagOrder) -> Tensor<T, B, D>
    where
        B: DeviceRawAPI<MaybeUninit<T>> + OpAssignArbitaryAPI<T, D, D> + OpAssignAPI<T, D>,
        <B as DeviceRawAPI<T>>::Raw: Clone + 'a,
    {
        into_prefer(self, order)
    }

    /// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
    ///
    /// See also [`to_prefer`].
    pub fn change_prefer_f(self, order: FlagOrder) -> Result<TensorCow<'a, T, B, D>>
    where
        B: OpAssignArbitaryAPI<T, D, D>,
    {
        change_prefer_f(self, order)
    }

    /// Convert tensor to a contiguous layout, unless the input already prefers the requested order.
    ///
    /// See also [`to_prefer`].
    pub fn change_prefer(self, order: FlagOrder) -> TensorCow<'a, T, B, D>
    where
        B: OpAssignArbitaryAPI<T, D, D>,
    {
        change_prefer(self, order)
    }
}

/* #endregion */
