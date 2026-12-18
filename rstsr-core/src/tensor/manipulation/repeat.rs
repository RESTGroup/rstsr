//! Repeat elements of a tensor: [`repeat`], [`repeat_f`], with argument type
//! [`RepeatArg`].

use crate::prelude_dev::*;

/* #region RepeatArg */

/// Repeats argument for [`repeat`]: a single count for every element, or
/// per-element counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RepeatArg {
    /// Every element repeats this many times.
    All(usize),
    /// Per-element repeat counts; see [`repeat`] for the accepted lengths.
    Elems(Vec<usize>),
}

impl From<usize> for RepeatArg {
    fn from(value: usize) -> Self {
        Self::All(value)
    }
}

impl From<&usize> for RepeatArg {
    fn from(value: &usize) -> Self {
        Self::All(*value)
    }
}

impl From<Vec<usize>> for RepeatArg {
    fn from(value: Vec<usize>) -> Self {
        Self::Elems(value)
    }
}

impl From<&Vec<usize>> for RepeatArg {
    fn from(value: &Vec<usize>) -> Self {
        Self::Elems(value.clone())
    }
}

impl From<&[usize]> for RepeatArg {
    fn from(value: &[usize]) -> Self {
        Self::Elems(value.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for RepeatArg {
    fn from(value: [usize; N]) -> Self {
        Self::Elems(value.into_iter().collect())
    }
}

impl<const N: usize> From<&[usize; N]> for RepeatArg {
    fn from(value: &[usize; N]) -> Self {
        Self::Elems(value.to_vec())
    }
}

/* #endregion */

/// Arguments for [`repeat`]: the repeat counts, and the axis to repeat along.
///
/// Overloaded forms (all `Into`/`TryInto` [`RepeatArgs`]):
///
/// - `repeats`: a single count or a list of counts; the tensor is flattened first
///   ([`AxesIndex::None`]) and a 1-D tensor is returned;
/// - `(repeats, axis)`: a tuple combining the counts with the axis. [`AxesIndex::None`] selects the
///   flattened form, an integer selects one axis, and any other axis kind is rejected by
///   [`repeat`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatArgs {
    /// Repeat counts (see [`RepeatArg`]).
    pub repeats: RepeatArg,
    /// Axis to repeat along; [`AxesIndex::None`] flattens the tensor first.
    pub axis: AxesIndex<isize>,
}

impl RepeatArgs {
    /// Arguments with the given repeat counts and no axis (the flattened form).
    pub fn new(repeats: impl Into<RepeatArg>) -> Self {
        Self { repeats: repeats.into(), axis: AxesIndex::None }
    }
}

impl From<RepeatArg> for RepeatArgs {
    fn from(repeats: RepeatArg) -> Self {
        Self::new(repeats)
    }
}

impl<R, A> TryFrom<(R, A)> for RepeatArgs
where
    R: Into<RepeatArg>,
    A: TryInto<AxesIndex<isize>, Error: Into<Error>>,
{
    type Error = Error;

    fn try_from((repeats, axis): (R, A)) -> Result<Self> {
        Ok(Self { repeats: repeats.into(), axis: axis.try_into().map_err(Into::into)? })
    }
}

macro_rules! impl_from_repeats_to_repeat_args {
    ($($t:ty),*) => {
        $(
            impl From<$t> for RepeatArgs {
                fn from(repeats: $t) -> Self {
                    Self::new(repeats)
                }
            }
        )*
    };
}

impl_from_repeats_to_repeat_args!(usize, &usize, Vec<usize>, &Vec<usize>, &[usize]);

impl<const N: usize> From<[usize; N]> for RepeatArgs {
    fn from(repeats: [usize; N]) -> Self {
        Self::new(repeats)
    }
}

impl<const N: usize> From<&[usize; N]> for RepeatArgs {
    fn from(repeats: &[usize; N]) -> Self {
        Self::new(repeats)
    }
}

/* #region repeat */

/// Repeat elements of a tensor.
///
/// See also [`repeat`].
pub fn repeat_f<T, B, D>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>,
    args: impl TryInto<RepeatArgs, Error: Into<Error>>,
) -> Result<Tensor<T, B, IxD>>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignAPI<T, IxD>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    let args = args.try_into().map_err(Into::into)?;
    let (repeats, axis) = (args.repeats, args.axis);
    let tensor = tensor.view();
    let device = tensor.device().clone();
    let ndim = tensor.ndim();

    // normalize axis: at most one axis; None means flatten
    let axis = match axis {
        AxesIndex::None => None,
        AxesIndex::Val(v) => Some(rstsr_check_axis!(v, ndim)?),
        AxesIndex::Vec(_) => return rstsr_raise!(InvalidValue, "repeat accepts at most one axis."),
    };

    // resolve repeat counts per repeated position; the scalar forms are kept
    // lazy (no O(size) materialization) via a count-at accessor
    let n_rep = match axis {
        None => tensor.size(),
        Some(axis) => tensor.shape()[axis],
    };
    let counts_vec: Option<Vec<usize>> = match &repeats {
        RepeatArg::All(_) => None,
        RepeatArg::Elems(v) if v.len() == 1 => None,
        RepeatArg::Elems(v) => {
            rstsr_assert_eq!(
                v.len(),
                n_rep,
                InvalidLayout,
                "repeat: number of repeat counts must equal the repeated axis size (or total size when axis is None)."
            )?;
            Some(v.clone())
        },
    };
    // broadcast count for the scalar / length-1 forms (None => lazy count_at)
    let all_count: Option<usize> = match (&repeats, &counts_vec) {
        (RepeatArg::All(n), _) => Some(*n),
        (RepeatArg::Elems(v), None) => Some(v[0]),
        (_, Some(_)) => None,
    };
    let count_at = |pos: usize| match (&counts_vec, all_count) {
        (Some(v), _) => v[pos],
        (None, Some(n)) => n,
        (None, None) => unreachable!("scalar forms always set all_count"),
    };
    let out_size: usize = match &counts_vec {
        Some(v) => v.iter().sum(),
        None => all_count.unwrap_or(0) * n_rep,
    };

    // allocate output, contiguous in device default order
    let out_shape = match axis {
        None => vec![out_size],
        Some(axis) => {
            let mut shape = tensor.shape().as_ref().to_vec();
            shape[axis] = out_size;
            shape
        },
    };
    let layout_c = out_shape.new_contig(None, device.default_order());
    let (_, idx_max) = layout_c.bounds_index()?;
    let mut storage = device.uninit_impl(idx_max)?;

    match axis {
        None => {
            // flattened repeat: visit in the device default order (row-major
            // under RowMajor, column-major under ColMajor) — `reshape(-1)` order
            let layout: Layout<IxD> = tensor.layout().to_dim()?;
            let ndim_in = layout.ndim();
            if ndim_in == 0 {
                // 0-d input: the single element repeats into a 1-D output
                let layout_result = layout_c.dim_narrow(0, slice!(0, out_size as isize))?;
                let (layout_result, layout_src) =
                    broadcast_layout_to_first(&layout_result, &layout, device.default_order())?;
                device.assign_arbitary_uninit(storage.raw_mut(), &layout_result, tensor.raw(), &layout_src)?;
            } else {
                let iter = IndexedIterLayout::new(&layout, device.default_order())?;
                let mut offset = 0;
                for (flat, (index, _)) in iter.enumerate() {
                    let count = count_at(flat);
                    if count == 0 {
                        continue;
                    }
                    let layout_result = layout_c.dim_narrow(0, slice!(offset as isize, (offset + count) as isize))?;
                    // select the element: eliminate axes in descending order so
                    // each dim_select's axis index stays valid as axes are removed
                    let index_vec: &[usize] = index.as_ref();
                    let mut layout_src: Layout<IxD> = layout.clone();
                    for (axis_i, &pos) in index_vec.iter().enumerate().rev() {
                        layout_src = layout_src.dim_select(axis_i as isize, pos as isize)?;
                    }
                    // broadcast the 1-element source over the output slice
                    let (layout_result, layout_src) =
                        broadcast_layout_to_first(&layout_result, &layout_src, device.default_order())?;
                    device.assign_arbitary_uninit(storage.raw_mut(), &layout_result, tensor.raw(), &layout_src)?;
                    offset += count;
                }
            }
        },
        Some(axis) => {
            // repeat along one axis: for each element k of the axis, assign
            // `count` copies as one slab spanning all other axes — the slab's
            // source keeps the input's real strides on the non-repeated axes
            // and reads a single (stride-0) element along the repeated axis
            let layout: Layout<IxD> = tensor.layout().to_dim()?;
            let axis_stride = layout.stride()[axis];
            let axis_base = layout.offset();
            let mut offset = 0;
            let layout_in = layout;
            let stride_ref: &[isize] = layout_in.stride().as_ref();
            let src_stride_base: Vec<isize> = stride_ref.to_vec();
            for k in 0..tensor.shape()[axis] {
                let count = count_at(k);
                if count == 0 {
                    continue;
                }
                let elem_offset = (axis_base as isize + axis_stride * k as isize) as usize;
                let layout_result =
                    layout_c.dim_narrow(axis as isize, slice!(offset as isize, (offset + count) as isize))?;
                // source layout: output-slice shape, input strides, with the
                // repeated axis stride forced to 0 — every element of the
                // repeated axis reads the same source element
                let mut src_shape: Vec<usize> = tensor.shape().as_ref().to_vec();
                let mut src_stride: Vec<isize> = src_stride_base.clone();
                src_shape[axis] = count;
                src_stride[axis] = 0;
                // SAFETY: strides and offset derive from the validated input
                // layout with only the repeated axis stride forced to 0 and
                // offset advanced along the (validated) axis — all addresses
                // stay within the input's own storage.
                let layout_elem = unsafe { Layout::new_unchecked(src_shape, src_stride, elem_offset) };
                device.assign_arbitary_uninit(storage.raw_mut(), &layout_result, tensor.raw(), &layout_elem)?;
                offset += count;
            }
        },
    }

    // SAFETY: the `assign_uninit` calls above initialized every element of
    // `layout_c` exactly once (slices partition the repeated axis / flat axis).
    let storage = unsafe { B::assume_init_impl(storage)? };
    Tensor::new_f(storage, layout_c)
}

/// Repeat elements of a tensor.
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// With an explicit `axis`, the values of the result are identical under both orders, and only
/// the memory arrangement of the new tensor follows the device default order. The flattened form
/// (`axis = None`) visits elements in the device default order, the `reshape(-1)` order: row-major
/// under [`RowMajor`], column-major under [`ColMajor`]. Per-element counts follow that visit
/// sequence, so its results may differ between the two orders.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Call forms
///
/// - `repeat(tensor, repeats)`: counts only. The tensor is flattened in the device default order
///   and a 1-D tensor is returned.
/// - `repeat(tensor, (repeats, axis))`: counts with an axis. An integer repeats along that axis
///   only and preserves the rank; `None` selects the flattened form of the bare call. Every other
///   axis kind (a tuple, array, [`Vec`], slice, or `()`, even with a single element) is rejected at
///   runtime, because this function accepts at most one axis.
///
/// # Parameters
///
/// - `tensor`: [`TensorAny<R, T, B, D>`](TensorAny), by reference, as a view, or by value
///
///   - The input tensor.
///   - Only a view of it is read; the input is not modified.
///
/// - `repeats`: TryInto [`RepeatArg`]
///
///   - A single count (`usize`): every element repeats this many times.
///   - A list of counts ([`Vec<usize>`], slice, or array): per-element counts. Its length must be
///     `1` (treated as the single-count form), the size of the selected axis, or the total size
///     when `axis` is `None`.
///   - A count of zero drops the element (or empties the selected axis).
///
/// - `axis`: TryInto [`AxesIndex<isize>`]
///
///   - A single axis: only elements along that axis are repeated; other dimensions are preserved.
///   - `None`: the tensor is flattened in the device default order, elements are repeated, and a
///     1-D tensor is returned.
///   - Negative values count from the back.
///
/// # Returns
///
/// - [`Tensor<T, B, IxD>`][`Tensor`]
///
///   - A new owned tensor; the input is not modified.
///   - Shape is the input shape with the selected axis replaced by the sum of the repeat counts
///     (1-D when `axis` is `None`).
///   - The new tensor is contiguous in the device default order.
///
/// # Examples
///
/// Repeating every element (scalar count):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((3, &device));
/// println!("{}", rt::repeat(&a, (2, None)));
/// // [ 0 0 1 1 2 2]
/// # assert_eq!(format!("{}", rt::repeat(&a, (2, None))), "[ 0 0 1 1 2 2]");
/// ```
///
/// Per-element counts along a given axis:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((6, &device)).into_shape([2, 3]);
/// println!("{}", rt::repeat(&a, ([2, 1], 0)));
/// // [[ 0 1 2]
/// //  [ 0 1 2]
/// //  [ 3 4 5]]
/// # assert_eq!(format!("{}", rt::repeat(&a, ([2, 1], 0))), "[[ 0 1 2]\n [ 0 1 2]\n [ 3 4 5]]");
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// The flattened form (`axis = None`) visits elements in the device default
/// order; the same tensor repeats differently under the two orders:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
/// println!("{}", rt::repeat(&a, ([2, 1, 1, 1, 1, 1], None)));
/// // [ 0 0 1 2 3 4 5]
///
/// device.set_default_order(ColMajor);
/// let a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
/// println!("{}", rt::repeat(&a, ([2, 1, 1, 1, 1, 1], None)));
/// // [ 0 0 3 1 4 2 5]
/// # assert_eq!(format!("{}", rt::repeat(&a, ([2, 1, 1, 1, 1, 1], None))), "[ 0 0 3 1 4 2 5]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `repeat(x, repeats, /, *, axis=None)` ([`repeat`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.repeat.html))
/// - NumPy: `numpy.repeat(a, repeats, axis=None)` ([`numpy.repeat`](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html))
/// - RSTSR: `rt::repeat(tensor, repeats)` or `rt::repeat(tensor, (repeats, axis))`
///
/// RSTSR's behavior matches NumPy and Array-API, with two differences: `repeats` of an integer
/// array should be passed as host-side counts (`Vec<usize>`), mirroring rstsr's convention that
/// index-like host arguments are plain sequences; and the flattened form follows the device
/// default order, so its element order differs from row-major NumPy under [`ColMajor`].
///
/// # Panics
///
/// - Panics if `axis` (after normalization) is not within range.
/// - Panics if `axis` is given as a list, tuple, array, or `()`, even with a single element.
/// - Panics if the number of repeat counts matches neither `1` nor the repeated axis size.
///
/// For a fallible version, use [`repeat_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Array-API: [`repeat`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.repeat.html)
/// - NumPy: [`numpy.repeat`](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html)
///
/// ## Related functions in RSTSR
///
/// - [`tile`]: repeat the whole tensor (block-wise) instead of its elements.
/// - `rt::concat`: join tensors along an axis (the composition building block).
///
/// ## Variants of this function
///
/// - [`repeat_f`]: fallible version.
/// - [`TensorAny::repeat`]: associated method.
/// - [`TensorAny::repeat_f`]: associated fallible method.
pub fn repeat<T, B, D>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = D>,
    args: impl TryInto<RepeatArgs, Error: Into<Error>>,
) -> Tensor<T, B, IxD>
where
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignAPI<T, IxD>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    repeat_f(tensor, args).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    B: DeviceAPI<T>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + OpAssignAPI<T, IxD>
        + OpAssignArbitaryAPI<T, IxD, IxD>,
{
    /// Repeat elements of a tensor.
    ///
    /// See also [`repeat`].
    pub fn repeat_f<AArg>(&self, args: AArg) -> Result<Tensor<T, B, IxD>>
    where
        AArg: TryInto<RepeatArgs, Error: Into<Error>>,
    {
        repeat_f(self, args)
    }

    /// Repeat elements of a tensor.
    ///
    /// See also [`repeat`].
    pub fn repeat<AArg>(&self, args: AArg) -> Tensor<T, B, IxD>
    where
        AArg: TryInto<RepeatArgs, Error: Into<Error>>,
    {
        repeat_f(self, args).rstsr_unwrap()
    }
}

/* #endregion */
