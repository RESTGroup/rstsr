//! Advanced indexing related tensor manipulations.
//!
//! - One-axis gathers by a host index list: [`index_select`], [`take`], and [`bool_select`].
//! - Along-axis gather and scatter by an index tensor: [`take_along_axis`] and [`put_along_axis`].
//! - Whole-tensor boolean-mask selection and assignment: [`mask_select`], [`mask_fill`],
//!   [`mask_assign`], and the host-index setter [`index_put`].
//!
//! Array indexing (*fancy indexing*, integer index arrays possibly mixed with
//! basic indexers) lives in [`array_index`].

use crate::prelude_dev::*;

/* #region index_select */

/// Returns a new tensor, which indexes the input tensor along dimension `axis` using the entries in
/// `indices`.
///
/// See also [`index_select`].
pub fn index_select_f<R, T, B, D, I>(tensor: &TensorAny<R, T, B, D>, axis: isize, indices: I) -> Result<Tensor<T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    B: DeviceAPI<T> + DeviceIndexSelectAPI<T, D> + DeviceCreationAnyAPI<T>,
    I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
{
    // TODO: output layout control (TensorIterOrder::K or default layout)
    let device = tensor.device().clone();
    let tensor_layout = tensor.layout();
    let ndim = tensor_layout.ndim();
    // check axis and index
    let axis = rstsr_check_axis!(axis, ndim)?;
    let nshape: usize = tensor_layout.shape()[axis];
    let indices = indices.try_into().map_err(Into::into)?;
    let indices = indices
        .as_ref()
        .iter()
        .map(|&i| -> Result<usize> {
            let i = if i < 0 { nshape as isize + i } else { i };
            rstsr_pattern!(
                i,
                0..nshape as isize,
                IndexError,
                "Invalid index that exceeds shape length at axis {}.",
                axis
            )?;
            Ok(i as usize)
        })
        .collect::<Result<Vec<usize>>>()?;
    let mut out_shape = tensor_layout.shape().as_ref().to_vec();
    out_shape[axis] = indices.len();
    let out_layout = out_shape.new_contig(None, device.default_order()).into_dim()?;
    let mut out_storage = device.uninit_impl(out_layout.size())?;
    device.index_select(out_storage.raw_mut(), &out_layout, tensor.storage().raw(), tensor_layout, axis, &indices)?;
    // SAFETY: `device.index_select` above wrote all `out_layout.size()` elements
    // of the fresh storage.
    let out_storage = unsafe { B::assume_init_impl(out_storage)? };
    TensorBase::new_f(out_storage, out_layout)
}

/// Returns a new tensor, which indexes the input tensor along dimension `axis`
/// using the entries in `indices`.
///
/// The output has the same shape as the input except on `axis`, whose length
/// becomes `indices.len()`. Entries may repeat, and negative values count from
/// the back.
///
/// Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly
/// allocated result follows the device default order.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny): the input tensor.
/// - `axis`: the axis to index along; negative values count from the back.
/// - `indices`: TryInto [`AxesIndex<isize>`][AxesIndex]: the positions to select along `axis`.
///
///   - Overloads:
///     - An array, [`Vec`], or slice of integers: select those positions.
///     - A single integer: select that one position along `axis`, as a one-element list does.
///   - Negative values count from the back; a repeated entry repeats the selected slice.
///   - `None` is not an accepted form (it panics); `Some(n)` is a single index.
///
/// # Returns
///
/// - [`Tensor<T, B, D>`][`Tensor`]: the gathered tensor, owning its data and contiguous in the
///   device default order.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// println!("{}", rt::index_select(&a, 0, [0, 2]));
/// // [[ 0 1 2 3]
/// //  [ 8 9 10 11]]
/// println!("{}", rt::index_select(&a, 1, vec![3, 1]));
/// // [[ 3 1]
/// //  [ 7 5]
/// //  [ 11 9]]
/// # assert_eq!(format!("{}", rt::index_select(&a, 1, vec![3, 1])), "[[ 3 1]\n [ 7 5]\n [ 11 9]]");
/// ```
///
/// Negative indices count from the back:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// # let a = rt::arange((12, &device)).into_shape([3, 4]);
/// println!("{}", rt::index_select(&a, 0, [-1]));
/// // [[ 8 9 10 11]]
/// # assert_eq!(format!("{}", rt::index_select(&a, 0, [-1])), "[[ 8 9 10 11]]");
/// ```
///
/// # Notes of API accordance
///
/// - PyTorch: `torch.index_select(input, dim, index)` ([`torch.index_select`](https://docs.pytorch.org/docs/stable/generated/torch.index_select.html))
/// - RSTSR: `rt::index_select(&tensor, axis, indices)`; indices are integers (negative allowed),
///   not a tensor.
///
/// # Panics
///
/// - Panics if `axis` is out of range, or if any index (after resolving negative values) is out of
///   bound on `axis`.
/// - Panics if `indices` is `None`.
///
/// For a fallible version, use [`index_select_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - PyTorch: [`torch.index_select`](https://docs.pytorch.org/docs/stable/generated/torch.index_select.html)
/// - NumPy: [`numpy.take`](https://numpy.org/doc/stable/reference/generated/numpy.take.html) (see
///   also [`take`])
///
/// ## Related functions in RSTSR
///
/// - [`take`]: the same operation with NumPy's argument order.
/// - [`bool_select`]: select by boolean mask.
/// - [`index_put`]: the scatter that inverts this gather.
/// - [`Tensor::i`](Tensor::i), [`slice`](slice()): basic indexing (views).
///
/// ## Variants of this function
///
/// - [`index_select_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::index_select`] /
///   [`TensorAny::index_select_f`].
pub fn index_select<R, T, B, D, I>(tensor: &TensorAny<R, T, B, D>, axis: isize, indices: I) -> Tensor<T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    B: DeviceAPI<T> + DeviceIndexSelectAPI<T, D> + DeviceCreationAnyAPI<T>,
    I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
{
    index_select_f(tensor, axis, indices).rstsr_unwrap()
}

/// Take elements from a tensor along an axis.
///
/// See also [`take`].
pub fn take_f<R, T, B, D, I>(tensor: &TensorAny<R, T, B, D>, indices: I, axis: isize) -> Result<Tensor<T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    B: DeviceAPI<T> + DeviceIndexSelectAPI<T, D> + DeviceCreationAnyAPI<T>,
    I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
{
    index_select_f(tensor, axis, indices)
}

/// Take elements from a tensor along an axis.
///
/// The same operation as [`index_select`] (indices may repeat, negative values
/// count from the back), with NumPy's argument order: `indices` before `axis`.
///
/// Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly
/// allocated result follows the device default order.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny): the input tensor.
/// - `indices`: TryInto [`AxesIndex<isize>`][AxesIndex]: the positions to take along `axis`.
///
///   - Overloads:
///     - An array, [`Vec`], or slice of integers: take those positions.
///     - A single integer: take that one position along `axis`, as a one-element list does.
///   - Negative values count from the back; a repeated entry repeats the taken slice.
///   - `None` is not an accepted form (it panics); `Some(n)` is a single index.
/// - `axis`: the axis to take along; negative values count from the back.
///
/// # Returns
///
/// - [`Tensor<T, B, D>`][`Tensor`]: the gathered tensor, owning its data and contiguous in the
///   device default order.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// println!("{}", rt::take(&a, [0, 2], 0));
/// // [[ 0 1 2 3]
/// //  [ 8 9 10 11]]
/// # assert_eq!(format!("{}", rt::take(&a, [0, 2], 0)), "[[ 0 1 2 3]\n [ 8 9 10 11]]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `take(x, indices, /, *, axis=None)` ([`take`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.take.html))
/// - NumPy: `numpy.take(a, indices, axis=None)` ([`numpy.take`](https://numpy.org/doc/stable/reference/generated/numpy.take.html))
/// - RSTSR: `rt::take(&tensor, indices, axis)`; `axis` is mandatory (no flattened whole-tensor
///   form), and `mode`/`out` are not supported.
///
/// NumPy expands n-dimensional `indices` into the result shape; RSTSR takes a one-dimensional
/// host index list (or a single integer), so the result only grows along `axis`.
///
/// # Panics
///
/// - Panics if `axis` is out of range, or if any index (after resolving negative values) is out of
///   bound on `axis`.
/// - Panics if `indices` is `None`.
///
/// For a fallible version, use [`take_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`take`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.take.html)
/// - NumPy: [`numpy.take`](https://numpy.org/doc/stable/reference/generated/numpy.take.html)
///
/// ## Related functions in RSTSR
///
/// - [`index_select`]: the same operation with PyTorch's argument order.
/// - [`bool_select`]: select by boolean mask.
///
/// ## Variants of this function
///
/// - [`take_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::take`] / [`TensorAny::take_f`].
pub fn take<R, T, B, D, I>(tensor: &TensorAny<R, T, B, D>, indices: I, axis: isize) -> Tensor<T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    B: DeviceAPI<T> + DeviceIndexSelectAPI<T, D> + DeviceCreationAnyAPI<T>,
    I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
{
    index_select(tensor, axis, indices)
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    B: DeviceAPI<T> + DeviceIndexSelectAPI<T, D> + DeviceCreationAnyAPI<T>,
{
    /// See also [`index_select`].
    pub fn index_select_f<I>(&self, axis: isize, indices: I) -> Result<Tensor<T, B, D>>
    where
        I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
    {
        index_select_f(self, axis, indices)
    }

    /// Returns a new tensor, which indexes the input tensor along dimension
    /// `axis` using the entries in `indices`.
    ///
    /// See also [`index_select`](index_select()).
    pub fn index_select<I>(&self, axis: isize, indices: I) -> Tensor<T, B, D>
    where
        I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
    {
        index_select(self, axis, indices)
    }

    /// Take elements from a tensor along an axis.
    ///
    /// See also [`take_f`](take_f()).
    pub fn take_f<I>(&self, indices: I, axis: isize) -> Result<Tensor<T, B, D>>
    where
        I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
    {
        take_f(self, indices, axis)
    }

    /// Take elements from a tensor along an axis.
    ///
    /// See also [`take`](take()).
    pub fn take<I>(&self, indices: I, axis: isize) -> Tensor<T, B, D>
    where
        I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
    {
        take(self, indices, axis)
    }
}

/* #endregion */

/* #region bool_select */

/// Returns a new tensor, which indexes the input tensor along dimension `axis` using the boolean
/// entries in `mask`.
///
/// See also [`bool_select`].
pub fn bool_select_f<R, T, B, D, I>(tensor: &TensorAny<R, T, B, D>, axis: isize, mask: I) -> Result<Tensor<T, B, D>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    B: DeviceAPI<T> + DeviceIndexSelectAPI<T, D> + DeviceCreationAnyAPI<T>,
    I: TryInto<AxesIndex<bool>, Error: Into<Error>>,
{
    // transform bool to index
    let indices = mask
        .try_into()
        .map_err(Into::into)?
        .as_ref()
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect::<Vec<usize>>();
    index_select_f(tensor, axis, indices)
}

/// Returns a new tensor, which indexes the input tensor along dimension `axis`
/// using the boolean entries in `mask`.
///
/// Positions where `mask` is true are selected along `axis`; the output length
/// on `axis` equals the number of true entries.
///
/// Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly
/// allocated result follows the device default order.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`](TensorAny): the input tensor.
/// - `axis`: the axis to select along; negative values count from the back.
/// - `mask`: TryInto [`AxesIndex<bool>`][AxesIndex]: the boolean flags along `axis`; each `true`
///   entry selects its position on `axis`.
///
///   - Overloads:
///     - An array, [`Vec`], or slice of `bool`: one flag per position on `axis`.
///     - A single `bool`: one flag, selecting position `0` when true and nothing when false.
///   - The mask is applied as an index list, so it need not fill the axis.
///
/// # Returns
///
/// - [`Tensor<T, B, D>`][`Tensor`]: the selected tensor, owning its data and contiguous in the
///   device default order.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// println!("{}", rt::bool_select(&a, 1, [true, false, true, false]));
/// // [[ 0 2]
/// //  [ 4 6]
/// //  [ 8 10]]
/// # assert_eq!(format!("{}", rt::bool_select(&a, 1, [true, false, true, false])), "[[ 0 2]\n [ 4 6]\n [ 8 10]]");
/// ```
///
/// # Notes of API accordance
///
/// - PyTorch: `torch.index_select` applied on a boolean mask's positions ([`torch.masked_select`](https://docs.pytorch.org/docs/stable/generated/torch.masked_select.html)
///   flattens instead; rstsr selects along one axis)
/// - RSTSR: `rt::bool_select(&tensor, axis, mask)`
///
/// # Panics
///
/// - Panics if `axis` is out of range, or if any selected position is not smaller than the length
///   of `axis` (possible only when the mask is longer than the axis).
///
/// For a fallible version, use [`bool_select_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - PyTorch: [`torch.masked_select`](https://docs.pytorch.org/docs/stable/generated/torch.masked_select.html)
///
/// ## Related functions in RSTSR
///
/// - [`index_select`] / [`take`]: select by integer indices.
/// - [`mask_select`]: select by a boolean mask over several axes.
///
/// ## Variants of this function
///
/// - [`bool_select_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::bool_select`] /
///   [`TensorAny::bool_select_f`].
pub fn bool_select<R, T, B, D, I>(tensor: &TensorAny<R, T, B, D>, axis: isize, mask: I) -> Tensor<T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    B: DeviceAPI<T> + DeviceIndexSelectAPI<T, D> + DeviceCreationAnyAPI<T>,
    I: TryInto<AxesIndex<bool>, Error: Into<Error>>,
{
    bool_select_f(tensor, axis, mask).rstsr_unwrap()
}

impl<R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    B: DeviceAPI<T> + DeviceIndexSelectAPI<T, D> + DeviceCreationAnyAPI<T>,
{
    /// Returns a new tensor, which indexes the input tensor along dimension
    /// `axis` using the boolean entries in `mask`.
    ///
    /// See also [`bool_select_f`](bool_select_f()).
    pub fn bool_select_f<I>(&self, axis: isize, indices: I) -> Result<Tensor<T, B, D>>
    where
        I: TryInto<AxesIndex<bool>, Error: Into<Error>>,
    {
        bool_select_f(self, axis, indices)
    }

    /// Returns a new tensor, which indexes the input tensor along dimension
    /// `axis` using the boolean entries in `mask`.
    ///
    /// See also [`bool_select`](bool_select()).
    pub fn bool_select<I>(&self, axis: isize, indices: I) -> Tensor<T, B, D>
    where
        I: TryInto<AxesIndex<bool>, Error: Into<Error>>,
    {
        bool_select(self, axis, indices)
    }
}

/* #endregion */

/* #region take_along_axis */

/// Gather values along an axis using an index tensor.
///
/// See also [`take_along_axis`].
pub fn take_along_axis_f<T, B, DA, DI>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = DA>,
    indices: impl TensorViewAPI<Type = isize, Backend = B, Dim = DI>,
    axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>,
) -> Result<Tensor<T, B, IxD>>
where
    DA: DimAPI,
    DI: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceAPI<isize>
        + DeviceToCpuAPI<isize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceTakeAlongAxisAPI<T, DA, DI>,
{
    let (tensor, indices) = (tensor.view(), indices.view());
    let axis: AxisIndex<isize> = axis.try_into().map_err(Into::into)?;
    let device = tensor.device().clone();
    rstsr_assert!(
        device.same_device(indices.device()),
        DeviceMismatch,
        "take_along_axis requires tensor and indices on the same device."
    )?;
    let axis = axis.into_normalized(tensor.ndim())?;
    // shape checks: same rank; non-axis dims must be broadcast-compatible
    // (array-api 2025.12: indices "must be compatible with x, except for the
    // axis specified by axis (see broadcasting)"; the output shape follows
    // that broadcasting)
    let la = tensor.layout();
    let lidx = indices.layout();
    rstsr_assert_eq!(
        lidx.ndim(),
        la.ndim(),
        InvalidLayout,
        "take_along_axis requires indices with the same ndim as the tensor."
    )?;
    let mut out_shape: Vec<usize> = la.shape().as_ref().to_vec();
    #[allow(clippy::needless_range_loop)] // reads and writes out_shape[i]
    for i in 0..la.ndim() {
        if i != axis {
            let d1 = out_shape[i];
            let d2 = lidx.shape()[i];
            let bcast = if d1 == d2 {
                d1
            } else if d1 == 1 {
                d2
            } else if d2 == 1 {
                d1
            } else {
                rstsr_assert!(
                    false,
                    InvalidLayout,
                    "take_along_axis requires broadcast-compatible shapes outside the indexed axis; got {} and {} along axis {}.",
                    d1,
                    d2,
                    i
                )?;
                unreachable!()
            };
            out_shape[i] = bcast;
        }
    }
    // validate + resolve index entries in logical row-major order (the index
    // tensor may be strided, offset, or broadcast; it is read back once):
    // negatives count from the back (array-api/NumPy semantics; the suite draws
    // ~half negative indices)
    let axis_size = la.shape()[axis];
    let lidx_ixd = lidx.to_dim::<IxD>()?;
    let mut resolved: Vec<usize> = Vec::with_capacity(indices.size());
    resolve_host_index_buffer_into(
        indices.storage(),
        &lidx_ixd,
        RowMajor,
        axis_size,
        axis,
        "take_along_axis",
        &mut resolved,
    )?;
    // output shape: broadcast outside the axis, indices' length along it
    out_shape[axis] = lidx.shape()[axis];
    let layout_c = out_shape.new_contig(None, device.default_order());
    let (_, idx_max) = layout_c.bounds_index()?;
    let mut storage = device.uninit_impl(idx_max)?;
    if layout_c.size() == 0 {
        // All index entries were validated; an empty result needs no upload or
        // device work.
        let storage = unsafe { <B as DeviceCreationAnyAPI<T>>::assume_init_impl(storage)? };
        return Tensor::new_f(storage, layout_c);
    }
    // a fresh C-contig layout over the (unchanged) index shape addresses the
    // resolved index vector
    let lidx_resolved: Layout<DI> = lidx.shape().as_ref().to_vec().new_c_contig(None).to_dim()?;
    let resolved_storage = device.outof_cpu_vec(resolved)?;
    device.take_along_axis(
        storage.raw_mut(),
        &layout_c,
        tensor.raw(),
        la,
        resolved_storage.raw(),
        &lidx_resolved,
        axis,
    )?;
    // SAFETY: `take_along_axis` above wrote every element of the fresh
    // storage exactly once (each (rest, j) position is filled from one
    // indexed source element).
    let storage = unsafe { <B as DeviceCreationAnyAPI<T>>::assume_init_impl(storage)? };
    Tensor::new_f(storage, layout_c)
}

/// Gather values along an axis using an index tensor: at every position
/// outside `axis`, `out[i_0, ..., j, ..., i_n] = x[i_0, ..., indices[i_0,
/// ..., j, ..., i_n], ..., i_n]`. This is the companion of [`argsort`]:
/// gathering `x` with `argsort(x, axis)` reproduces [`sort`].
///
/// Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory layout of a newly
/// allocated result follows the device default order.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, DA>`](TensorAny): the source tensor.
/// - `indices`: [`&TensorAny<RI, isize, B, DI>`](TensorAny): integer indices along `axis`; same
///   rank, broadcast-compatible shapes outside `axis`. Negative entries count from the back of the
///   indexed axis.
/// - `axis`: TryInto [`AxisIndex<isize>`]: the axis to gather along.
///
///   - Overloads:
///     - An integer: that axis (negative values count from the back).
///     - `None` (or `()`): the default, the last axis.
///
/// # Returns
///
/// - [`Tensor<T, B, IxD>`][`Tensor`]: a new owned tensor, contiguous in the device default order,
///   whose shape is the broadcast of the shapes outside `axis` with the length of `indices` along
///   it.
///
/// Shapes outside `axis` must be broadcast-compatible: a size-1 dimension on either side
/// broadcasts against the other, and an extent of 0 broadcasts with 1 or 0 to yield 0 (0 against a
/// larger extent is incompatible). Every index entry is validated before an empty output is
/// returned; a 0-vs-1 pair therefore still produces a zero-size output of the broadcast shape.
///
/// # Device support
///
/// The index tensor is read back to the host once per call (a whole-buffer read-back) to resolve
/// negative entries and validate their range before the resolved indices are uploaded. On devices
/// with asynchronous transfer this synchronizes the allocation stream of the index tensor; a raw
/// foreign-stream writer must order the index buffer before the call, while standard device
/// producers are ordered by their allocation-stream events.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device);
/// let idx = rt::tensor_from_nested!([[2, 0], [1, 1]], &device);
/// println!("{}", rt::take_along_axis(&a, &idx, -1));
/// // [[ 30 10]
/// //  [ 50 50]]
/// # let out = rt::take_along_axis(&a, &idx, -1);
/// # assert_eq!(out.reshape([-1]).to_vec(), vec![30, 10, 50, 50]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `take_along_axis(x, indices, /, *, axis=-1)` ([`take_along_axis`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.take_along_axis.html))
/// - NumPy: `numpy.take_along_axis(arr, indices, axis)` ([`numpy.take_along_axis`](https://numpy.org/doc/stable/reference/generated/numpy.take_along_axis.html))
/// - RSTSR: `rt::take_along_axis(tensor, indices, axis)`
///
/// In NumPy, `axis=None` flattens the input; in RSTSR, `None` (or `()`) selects the last axis.
/// NumPy returns an empty result without checking out-of-range indices when the output is empty,
/// while RSTSR validates every index entry first.
///
/// # Panics
///
/// - Panics if `axis` is out of range, shapes mismatch outside `axis`, an index is out of range, or
///   the devices differ, or if the index read-back or device execution fails.
///
/// For a fallible version, use [`take_along_axis_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - Python Array API standard: [`take_along_axis`](https://data-apis.org/array-api/2024.12/API_specification/generated/array_api.take_along_axis.html)
/// - NumPy: [`numpy.take_along_axis`](https://numpy.org/doc/stable/reference/generated/numpy.take_along_axis.html)
///
/// ## Related functions in RSTSR
///
/// - [`argsort`]: produces valid index tensors.
/// - [`take`]: a single host-side index list along one axis.
/// - [`put_along_axis`]: the scatter that inverts this gather.
///
/// ## Variants of this function
///
/// - [`take_along_axis_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::take_along_axis`] /
///   [`TensorAny::take_along_axis_f`].
pub fn take_along_axis<T, B, DA, DI>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = DA>,
    indices: impl TensorViewAPI<Type = isize, Backend = B, Dim = DI>,
    axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>,
) -> Tensor<T, B, IxD>
where
    DA: DimAPI,
    DI: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceAPI<isize>
        + DeviceToCpuAPI<isize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceTakeAlongAxisAPI<T, DA, DI>,
{
    take_along_axis_f(tensor, indices, axis).rstsr_unwrap()
}

impl<R, T, B, DA> TensorAny<R, T, B, DA>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceAPI<isize>
        + DeviceToCpuAPI<isize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>,
{
    /// Gather values along an axis using an index tensor.
    ///
    /// See also [`take_along_axis`].
    pub fn take_along_axis_f<DI, AArg>(
        &self,
        indices: impl TensorViewAPI<Type = isize, Backend = B, Dim = DI>,
        axis: AArg,
    ) -> Result<Tensor<T, B, IxD>>
    where
        DI: DimAPI,
        AArg: TryInto<AxisIndex<isize>, Error: Into<Error>>,
        B: DeviceAPI<T>
            + DeviceAPI<usize>
            + DeviceAPI<isize>
            + DeviceToCpuAPI<isize>
            + DeviceRawAPI<MaybeUninit<T>>
            + DeviceCreationAnyAPI<T>
            + DeviceCreationAnyAPI<usize>
            + DeviceTakeAlongAxisAPI<T, DA, DI>,
    {
        take_along_axis_f(self, indices, axis)
    }

    /// Gather values along an axis using an index tensor.
    ///
    /// See also [`take_along_axis`].
    pub fn take_along_axis<DI, AArg>(
        &self,
        indices: impl TensorViewAPI<Type = isize, Backend = B, Dim = DI>,
        axis: AArg,
    ) -> Tensor<T, B, IxD>
    where
        DI: DimAPI,
        AArg: TryInto<AxisIndex<isize>, Error: Into<Error>>,
        B: DeviceAPI<T>
            + DeviceAPI<usize>
            + DeviceAPI<isize>
            + DeviceToCpuAPI<isize>
            + DeviceRawAPI<MaybeUninit<T>>
            + DeviceCreationAnyAPI<T>
            + DeviceCreationAnyAPI<usize>
            + DeviceTakeAlongAxisAPI<T, DA, DI>,
    {
        take_along_axis_f(self, indices, axis).rstsr_unwrap()
    }
}

/* #endregion */

/* #region mask_select / mask_fill */

/// A boolean-mask index is valid when it has no more axes than the tensor and
/// each of its axes matches the tensor's leading axis, or is zero (NumPy
/// allows a zero-size mask axis; it selects nothing).
fn check_mask_axes<DA, DM>(la: &Layout<DA>, lm: &Layout<DM>) -> Result<()>
where
    DA: DimAPI,
    DM: DimAPI,
{
    rstsr_assert!(
        lm.ndim() <= la.ndim(),
        IndexError,
        "boolean-mask index has {} axes, but the indexed tensor has only {}",
        lm.ndim(),
        la.ndim()
    )?;
    #[allow(clippy::needless_range_loop)] // reads both shapes
    for d in 0..lm.ndim() {
        let (m, x) = (lm.shape()[d], la.shape()[d]);
        rstsr_assert!(
            m == x || m == 0,
            IndexError,
            "boolean-mask axis {} has size {}, but the indexed tensor has size {} (must match, or be 0)",
            d,
            m,
            x
        )?;
    }
    Ok(())
}

/// Select the elements of `tensor` where `mask` is true (Array API `x[mask]`).
///
/// See also [`mask_select`].
pub fn mask_select_f<T, B, DA, DM>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = DA>,
    mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
) -> Result<Tensor<T, B, IxD>>
where
    DA: DimAPI,
    DM: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<bool>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + OpNonzeroAPI<bool, DM>
        + DeviceMaskIndexAPI<T, DA, DM>,
{
    let (tensor, mask) = (tensor.view(), mask.view());
    let device = tensor.device().clone();
    rstsr_assert!(device.same_device(mask.device()), DeviceMismatch)?;
    let (la, lm) = (tensor.layout(), mask.layout());
    check_mask_axes(la, lm)?;
    // the leading output length is data-dependent: one element per true entry
    let count = device.nonzero_count(mask.raw(), lm)?;
    let mut out_shape: Vec<usize> = Vec::with_capacity(la.ndim() - lm.ndim() + 1);
    out_shape.push(count);
    out_shape.extend_from_slice(&la.shape().as_ref()[lm.ndim()..]);
    let layout_c: Layout<IxD> = out_shape.new_contig(None, device.default_order());
    let (_, size) = layout_c.bounds_index()?;
    let mut storage = device.uninit_impl(size)?;
    device.mask_select(storage.raw_mut(), tensor.raw(), la, mask.raw(), lm)?;
    // SAFETY: `mask_select` wrote exactly `count * prod(shape[lm.ndim()..])`
    // elements = `size`.
    let storage = unsafe { <B as DeviceCreationAnyAPI<T>>::assume_init_impl(storage)? };
    Tensor::new_f(storage, layout_c)
}

/// Select the elements of `tensor` where `mask` is true (Array API `x[mask]`).
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// The mask may have at most `x.ndim()` axes; each of its axes must match the
/// corresponding leading axis of `x` (a zero-size mask axis selects nothing).
/// The result is `(count,) + x.shape[mask.ndim() ..]`, where `count` is the
/// number of true entries.
///
/// The mask entries are visited in the device default order, and the selected
/// elements (for a prefix mask, each trailing block) appear along the count
/// axis in that same order — row-major under [`RowMajor`], column-major under
/// [`ColMajor`]; block `j` (the `j`-th true mask entry) is the logical slice
/// `out[j, ...]`. The result is allocated contiguously in the device default
/// order, so under [`ColMajor`] the count axis is the fastest and a block's
/// trailing elements are strided by `count` in memory rather than adjacent.
/// This is intentionally *not* the Python array API rule, which prescribes
/// row-major (C-style) iteration of a boolean index array regardless of
/// device; RSTSR keeps its device-order convention for flattened visit
/// orders, as in [`crate::tensor::nonzero::nonzero`].
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Parameters
///
/// - `tensor`: [`impl TensorViewAPI<Type = T, Backend = B>`][TensorViewAPI]: the source tensor.
/// - `mask`: [`impl TensorViewAPI<Type = bool, Backend = B>`][TensorViewAPI]: the mask; at most
///   `x.ndim()` axes, each matching the corresponding leading axis of `x` (a zero-size axis selects
///   nothing; a 0-d mask selects all or nothing and always adds a count axis of length 0 or 1).
///
/// # Returns
///
/// - [`Tensor<T, B, IxD>`][`Tensor`]: the selected elements, owning its data, shaped `(count,) +
///   x.shape[mask.ndim() ..]`, where `count` is the number of true entries, in the contiguous
///   device-order layout (block `j` at logical `out[j, ...]`).
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// let mask = rt::tensor_from_nested!([[true, false, true, false], [false, false, false, true], [false, false, true, false]], &device);
/// println!("{}", rt::mask_select(&a, &mask));
/// // [ 0 2 7 10]
/// # assert_eq!(rt::mask_select(&a, &mask).to_vec(), vec![0, 2, 7, 10]);
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// The selection sequence and the result arrangement both follow the device default order: the
/// mask of the example above selects `[ 0 2 7 10]` under [`RowMajor`] and `[ 0 2 10 7]` under
/// [`ColMajor`].
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// device.set_default_order(ColMajor);
/// let a = rt::tensor_from_nested!([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], &device);
/// let mask = rt::tensor_from_nested!(
///     [[true, false, true, false], [false, false, false, true], [false, false, true, false]],
///     &device
/// );
/// println!("{}", rt::mask_select(&a, &mask));
/// // [ 0 2 10 7]
/// # assert_eq!(format!("{}", rt::mask_select(&a, &mask)), "[ 0 2 10 7]");
///
/// // a prefix mask selects whole trailing blocks; `out` is F-contiguous
/// let a = rt::tensor_from_nested!([[0, 1], [2, 3], [4, 5]], &device);
/// let mask = rt::tensor_from_nested!([true, false, true], &device);
/// let out = rt::mask_select(&a, &mask);
/// println!("{out}");
/// // [[ 0 1]
/// //  [ 4 5]]
/// # assert_eq!(format!("{out}"), "[[ 0 1]\n [ 4 5]]");
/// let mem = out.into_shape([-1]).to_vec();
/// println!("{mem:?}");
/// // [0, 4, 1, 5]
/// # assert_eq!(mem, vec![0, 4, 1, 5]);
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `x[mask]` ([`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html))
/// - NumPy: `x[mask]` ([`numpy.ndarray.__getitem__`](https://numpy.org/doc/stable/user/basics.indexing.html#boolean-array-indexing))
/// - RSTSR: `rt::mask_select(x, mask)`
///
/// # Panics
///
/// - Panics if the mask has more axes than `x`, or an axis whose size is neither `x`'s nor zero.
/// - Panics if the mask lives on a different device.
///
/// For a fallible version, use [`mask_select_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: `x[mask]` ([`numpy.ndarray.__getitem__`](https://numpy.org/doc/stable/user/basics.indexing.html#boolean-array-indexing))
/// - Python Array API standard: [`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html)
///   (`x[mask]`)
///
/// ## Related functions in RSTSR
///
/// - [`bool_select`]: select along one axis by a per-axis mask.
/// - [`mask_fill`] / [`mask_assign`]: write into the elements a mask selects.
/// - [`crate::tensor::nonzero::nonzero`]: the coordinates of the true entries.
///
/// ## Variants of this function
///
/// - [`mask_select_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::mask_select`] /
///   [`TensorAny::mask_select_f`].
pub fn mask_select<T, B, DA, DM>(
    tensor: impl TensorViewAPI<Type = T, Backend = B, Dim = DA>,
    mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
) -> Tensor<T, B, IxD>
where
    DA: DimAPI,
    DM: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<bool>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + OpNonzeroAPI<bool, DM>
        + DeviceMaskIndexAPI<T, DA, DM>,
{
    mask_select_f(tensor, mask).rstsr_unwrap()
}

/// Write `value` into every element of `tensor` where `mask` is true (Array API
/// `x[mask] = value`).
///
/// See also [`mask_fill`].
pub fn mask_fill_f<RA, T, B, DA, DM>(
    tensor: &mut TensorAny<RA, T, B, DA>,
    mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
    value: T,
) -> Result<()>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    DM: DimAPI,
    T: Clone,
    B: DeviceAPI<T> + DeviceAPI<bool> + DeviceRawAPI<MaybeUninit<T>> + DeviceMaskIndexAPI<T, DA, DM>,
{
    let mask = mask.view();
    let device = tensor.device().clone();
    rstsr_assert!(device.same_device(mask.device()), DeviceMismatch)?;
    rstsr_assert!(!tensor.layout().is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
    check_mask_axes(tensor.layout(), mask.layout())?;
    let la = tensor.layout().clone();
    device.mask_fill(tensor.raw_mut(), &la, mask.raw(), mask.layout(), value)
}

/// Write `value` into every element of `tensor` where `mask` is true (Array API
/// `x[mask] = value`).
///
/// See [`mask_select`] for the mask-shape contract. Only a scalar `value` is
/// supported.
///
/// This function behaves identically under [`RowMajor`] and [`ColMajor`] device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&mut TensorAny<R, T, B, DA>`][TensorAny]: the destination; must not be a
///   broadcasted view.
/// - `mask`: [`impl TensorViewAPI<Type = bool, Backend = B>`][TensorViewAPI]: the mask; at most
///   `x.ndim()` axes matching `x`'s leading axes (see [`mask_select`]); a 0-d mask fills all
///   elements if true and none if false.
/// - `value`: `T`: the scalar written into every selected element.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a = rt::arange((6, &device)).into_shape([3, 2]);
/// let mask = rt::tensor_from_nested!([true, false, true], &device);
/// rt::mask_fill(&mut a, &mask, 0);
/// println!("{a}");
/// // [[ 0 0]
/// //  [ 2 3]
/// //  [ 0 0]]
/// # assert_eq!(a.reshape([-1]).to_vec(), vec![0, 0, 2, 3, 0, 0]);
/// ```
///
/// A zero-dimensional mask fills every element when it is true and none when it is false:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut b = rt::arange((6, &device)).into_shape([3, 2]);
/// rt::mask_fill(&mut b, &rt::full(([], true, &device)), 9);
/// println!("{b}");
/// // [[ 9 9]
/// //  [ 9 9]
/// //  [ 9 9]]
/// # assert_eq!(format!("{b}"), "[[ 9 9]\n [ 9 9]\n [ 9 9]]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `x[mask] = value` ([`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html))
/// - NumPy: `x[mask] = value` ([`numpy.ndarray.__setitem__`](https://numpy.org/doc/stable/user/basics.indexing.html#boolean-array-indexing))
/// - RSTSR: `rt::mask_fill(&mut x, mask, value)`
///
/// # Panics
///
/// - Panics if `tensor` is a broadcasted view, the mask has more axes than `x`, or an axis whose
///   size is neither `x`'s nor zero.
/// - Panics if the mask lives on a different device.
///
/// For a fallible version, use [`mask_fill_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: `x[mask] = value` ([`numpy.ndarray.__setitem__`](https://numpy.org/doc/stable/user/basics.indexing.html#boolean-array-indexing))
/// - Python Array API standard: [`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html)
///   (`x[mask] = value`)
///
/// ## Related functions in RSTSR
///
/// - [`mask_select`]: gather the elements a mask selects.
/// - [`mask_assign`]: write an array of values into the elements a mask selects.
///
/// ## Variants of this function
///
/// - [`mask_fill_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::mask_fill`] / [`TensorAny::mask_fill_f`].
pub fn mask_fill<RA, T, B, DA, DM>(
    tensor: &mut TensorAny<RA, T, B, DA>,
    mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
    value: T,
) where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    DM: DimAPI,
    T: Clone,
    B: DeviceAPI<T> + DeviceAPI<bool> + DeviceRawAPI<MaybeUninit<T>> + DeviceMaskIndexAPI<T, DA, DM>,
{
    mask_fill_f(tensor, mask, value).rstsr_unwrap()
}

impl<R, T, B, DA> TensorAny<R, T, B, DA>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<bool>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>,
{
    /// Select the elements of `tensor` where `mask` is true.
    ///
    /// See also [`mask_select_f`](mask_select_f()).
    pub fn mask_select_f<DM>(
        &self,
        mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
    ) -> Result<Tensor<T, B, IxD>>
    where
        DM: DimAPI,
        B: OpNonzeroAPI<bool, DM> + DeviceMaskIndexAPI<T, DA, DM>,
    {
        mask_select_f(self, mask)
    }

    /// Select the elements of `tensor` where `mask` is true.
    ///
    /// See also [`mask_select`](mask_select()).
    pub fn mask_select<DM>(&self, mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>) -> Tensor<T, B, IxD>
    where
        DM: DimAPI,
        B: OpNonzeroAPI<bool, DM> + DeviceMaskIndexAPI<T, DA, DM>,
    {
        mask_select(self, mask)
    }
}

impl<RA, T, B, DA> TensorAny<RA, T, B, DA>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    T: Clone,
    B: DeviceAPI<T> + DeviceAPI<bool> + DeviceRawAPI<MaybeUninit<T>>,
{
    /// Write `value` into every element of `tensor` where `mask` is true.
    ///
    /// See also [`mask_fill_f`](mask_fill_f()).
    pub fn mask_fill_f<DM>(
        &mut self,
        mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
        value: T,
    ) -> Result<()>
    where
        DM: DimAPI,
        B: DeviceMaskIndexAPI<T, DA, DM>,
    {
        mask_fill_f(self, mask, value)
    }

    /// Write `value` into every element of `tensor` where `mask` is true.
    ///
    /// See also [`mask_fill`](mask_fill()).
    pub fn mask_fill<DM>(&mut self, mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>, value: T)
    where
        DM: DimAPI,
        B: DeviceMaskIndexAPI<T, DA, DM>,
    {
        mask_fill(self, mask, value)
    }
}

/* #endregion */

/* #region put_along_axis / index_put / mask_assign (scatter) */

/// Writes values along one axis at the positions an index tensor gives.
///
/// See also [`put_along_axis`].
pub fn put_along_axis_f<RA, T, B, DA, DI, U, V>(
    tensor: &mut TensorAny<RA, T, B, DA>,
    indices: impl TensorViewAPI<Type = isize, Backend = B, Dim = DI>,
    values: V,
    axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>,
) -> Result<()>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    DI: DimAPI,
    T: Clone,
    V: TensorViewAPI<Type = U, Backend = B>,
    U: Clone + DTypeCastAPI<T>,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceAPI<isize>
        + DeviceToCpuAPI<isize>
        + DeviceAPI<U>
        + DeviceCreationAnyAPI<usize>
        + DevicePutAlongAxisAPI<T, DA, DI, U>,
{
    let indices = indices.view();
    let axis: AxisIndex<isize> = axis.try_into().map_err(Into::into)?;
    let device = tensor.device().clone();
    rstsr_assert!(
        device.same_device(indices.device()),
        DeviceMismatch,
        "put_along_axis requires tensor and indices on the same device."
    )?;
    let axis = axis.into_normalized(tensor.ndim())?;
    rstsr_assert!(!tensor.layout().is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
    let la = tensor.layout().clone();
    let lidx = indices.layout();
    rstsr_assert_eq!(
        lidx.ndim(),
        la.ndim(),
        InvalidLayout,
        "put_along_axis requires indices with the same ndim as the tensor."
    )?;
    for i in 0..la.ndim() {
        if i != axis {
            rstsr_assert_eq!(
                la.shape()[i],
                lidx.shape()[i],
                InvalidLayout,
                "put_along_axis requires indices to match the tensor shape outside the indexed axis."
            )?;
        }
    }
    // resolve the index entries (logical row-major order; strided/broadcast
    // index tensors are read back once, negatives count from the back)
    let axis_size = la.shape()[axis];
    let lidx_ixd = lidx.to_dim::<IxD>()?;
    let mut resolved: Vec<usize> = Vec::with_capacity(indices.size());
    resolve_host_index_buffer_into(
        indices.storage(),
        &lidx_ixd,
        RowMajor,
        axis_size,
        axis,
        "put_along_axis",
        &mut resolved,
    )?;
    let lidx_resolved: Layout<DI> = lidx.shape().as_ref().to_vec().new_c_contig(None).to_dim()?;
    // broadcast the values to the indices' shape
    let value = values.view();
    rstsr_assert!(device.same_device(value.device()), DeviceMismatch)?;
    let lvalue0 = value.layout().to_dim::<IxD>()?;
    let (_, lvalues) = broadcast_layout_to_first(&lidx_ixd, &lvalue0, device.default_order())?;
    let lvalues = lvalues.to_dim::<DI>()?;
    rstsr_assert!(
        lvalues.shape().as_ref() == lidx.shape().as_ref(),
        InvalidLayout,
        "value cannot broadcast to the indices' shape (broadcast value shape {:?}, indices shape {:?})",
        lvalues.shape(),
        lidx.shape()
    )?;
    if lidx.size() == 0 {
        return Ok(());
    }
    let resolved_storage = device.outof_cpu_vec(resolved)?;
    device.put_along_axis(tensor.raw_mut(), &la, resolved_storage.raw(), &lidx_resolved, value.raw(), &lvalues, axis)
}

/// Writes values along one axis at the positions an index tensor gives: at every
/// position outside `axis`, `x[i_0, ..., indices[i_0, ..., j, ..., i_n], ..., i_n]
/// = values[i_0, ..., j, ..., i_n]`. The inverse of [`take_along_axis`].
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// `indices` must have the same rank as `tensor` and the same extent as `tensor`
/// on every axis other than `axis`; unlike NumPy, a size-1 entry outside `axis`
/// is not broadcast against `tensor`. Every index entry is validated, including
/// when the selection is empty; negative entries count from the back.
///
/// `values` is broadcast to the shape of `indices` and then cast to the dtype of
/// `tensor` (with the same conversion rules as [`astype`]). A lower-rank `values`
/// aligns from the trailing side under [`RowMajor`] and from the leading side
/// under [`ColMajor`], so the same call can write different positions in the two
/// orders; the broadcast result must equal `indices.shape()` exactly, and a
/// value that would broadcast to a different shape is rejected. When a rest
/// slice repeats an index, writes visit `axis` in ascending order and the last
/// occurrence along `axis` wins; this winner rule is independent of the device
/// default order. The destination must not be a broadcasted view; its existing
/// layout (strided, offset, transposed, or negative-stride) is honored.
///
/// An empty selection still validates the destination, rank, exact rest shapes,
/// values broadcast/equality and any index entries present, then returns without
/// device work.
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// # Parameters
///
/// - `tensor`: [`&mut TensorAny<R, T, B, DA>`](TensorAny): the destination tensor; must not be a
///   broadcasted view.
/// - `indices`: integer indices along `axis`; same rank as `tensor` and the same shape outside
///   `axis`. Negative entries count from the back.
/// - `values`: the values to write; broadcast to the shape of `indices` (with the order-specific
///   lower-rank alignment described above), then cast to `T`.
/// - `axis`: TryInto [`AxisIndex<isize>`]: the axis to write along.
///
///   - Overloads:
///     - An integer: that axis (negative values count from the back).
///     - `None` (or `()`): the default, the last axis.
///
/// # Device support
///
/// The index tensor is read back to the host once per call (a whole-buffer read-back) to resolve
/// negative entries and validate their range. On devices with asynchronous transfer this
/// synchronizes the allocation stream of the index tensor; a raw foreign-stream writer must order
/// the index buffer before the call, while standard device producers are ordered by their
/// allocation-stream events.
///
/// Direct CUDA/HIP calls also reject non-injective (overlapping) destination layouts; the safe
/// tensor API cannot construct them.
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
/// let idx = rt::tensor_from_nested!([[2, 0], [1, 1]], &device);
/// let vals = rt::tensor_from_nested!([[30, 10], [50, 50]], &device);
/// rt::put_along_axis(&mut a, &idx, &vals, -1);
/// println!("{a}");
/// // [[ 10 0 30]
/// //  [ 0 50 0]]
/// # assert_eq!(a.reshape([-1]).to_vec(), vec![10, 0, 30, 0, 50, 0]);
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// With indices of shape `[2, 3]` into a `[2, 4]` destination, a rank-1 value tensor of length 3
/// aligns to the trailing axis under [`RowMajor`] and writes both rows; under [`ColMajor`]
/// it aligns to the leading axis and cannot broadcast to the indices' shape. A
/// rank-1 value tensor of length 2 is the reverse: rejected under [`RowMajor`],
/// accepted under [`ColMajor`].
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let idx = rt::tensor_from_nested!([[0isize, 1, 2], [1, 2, 3]], &device);
/// let vals = rt::tensor_from_nested!([10, 20, 30], &device);
/// let mut a: Tensor<i32, _> = rt::zeros(([2, 4], &device));
/// rt::put_along_axis(&mut a, &idx, &vals, 1);
/// println!("{a}");
/// // [[ 10 20 30 0]
/// //  [ 0 10 20 30]]
/// # assert_eq!(format!("{a}"), "[[ 10 20 30 0]\n [ 0 10 20 30]]");
///
/// device.set_default_order(ColMajor);
/// let idx = rt::tensor_from_nested!([[0isize, 1, 2], [1, 2, 3]], &device);
/// let bad = rt::tensor_from_nested!([10, 20, 30], &device);
/// let mut unchanged: Tensor<i32, _> = rt::zeros(([2, 4], &device));
/// assert!(rt::put_along_axis_f(&mut unchanged, &idx, &bad, 1).is_err());
/// let vals = rt::tensor_from_nested!([10, 20], &device);
/// let mut b: Tensor<i32, _> = rt::zeros(([2, 4], &device));
/// rt::put_along_axis(&mut b, &idx, &vals, 1);
/// println!("{b}");
/// // [[ 10 10 10 0]
/// //  [ 0 20 20 20]]
/// # assert_eq!(format!("{b}"), "[[ 10 10 10 0]\n [ 0 20 20 20]]");
/// ```
///
/// Duplicate targets follow the last occurrence along the indexed axis, whichever
/// device order is active:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(ColMajor);
/// let idx = rt::tensor_from_nested!([[2isize, 0, 2]], &device);
/// let vals = rt::tensor_from_nested!([[10, 20, 30]], &device);
/// let mut a: Tensor<i32, _> = rt::zeros(([1, 4], &device));
/// rt::put_along_axis(&mut a, &idx, &vals, 1);
/// println!("{a}");
/// // [[ 20 0 30 0]]
/// # assert_eq!(format!("{a}"), "[[ 20 0 30 0]]");
/// ```
///
/// # Notes of API accordance
///
/// - NumPy: `numpy.put_along_axis(arr, indices, values, axis)` ([`numpy.put_along_axis`](https://numpy.org/doc/stable/reference/generated/numpy.put_along_axis.html))
/// - RSTSR: `rt::put_along_axis(&mut x, indices, values, axis)`
///
/// NumPy broadcasts size-1 dimensions of `indices` against `arr` outside `axis`
/// and always aligns lower-rank `values` from the trailing axis (C order); RSTSR
/// requires `indices` to match `arr` exactly outside `axis`, and aligns
/// lower-rank `values` according to the device default order. The last-occurrence
/// winner for duplicate indices along the indexed axis matches NumPy in both
/// orders.
///
/// In NumPy, `axis=None` flattens the input; in RSTSR, `None` (or `()`) selects the last axis.
///
/// # Panics
///
/// - Panics if `axis` is out of range, the shapes mismatch outside `axis`, an index is out of
///   range, the broadcast values shape does not equal the indices' shape, the devices differ, or
///   the destination is a broadcasted view, or if the index read-back or device execution fails.
///
/// For a fallible version, use [`put_along_axis_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: [`numpy.put_along_axis`](https://numpy.org/doc/stable/reference/generated/numpy.put_along_axis.html)
///
/// ## Related functions in RSTSR
///
/// - [`take_along_axis`]: the gather this inverts.
///
/// ## Variants of this function
///
/// - [`put_along_axis_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::put_along_axis`] /
///   [`TensorAny::put_along_axis_f`].
#[allow(clippy::type_complexity)]
pub fn put_along_axis<RA, T, B, DA, DI, U, V>(
    tensor: &mut TensorAny<RA, T, B, DA>,
    indices: impl TensorViewAPI<Type = isize, Backend = B, Dim = DI>,
    values: V,
    axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>,
) where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    DI: DimAPI,
    T: Clone,
    V: TensorViewAPI<Type = U, Backend = B>,
    U: Clone + DTypeCastAPI<T>,
    B: DeviceAPI<T>
        + DeviceAPI<usize>
        + DeviceAPI<isize>
        + DeviceToCpuAPI<isize>
        + DeviceAPI<U>
        + DeviceCreationAnyAPI<usize>
        + DevicePutAlongAxisAPI<T, DA, DI, U>,
{
    put_along_axis_f(tensor, indices, values, axis).rstsr_unwrap()
}

/// Writes a broadcastable value along one axis at a host index list.
///
/// See also [`index_put`].
pub fn index_put_f<RA, T, B, D, I, U, V>(
    tensor: &mut TensorAny<RA, T, B, D>,
    axis: isize,
    indices: I,
    value: V,
) -> Result<()>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    T: Clone,
    V: TensorViewAPI<Type = U, Backend = B>,
    U: Clone + DTypeCastAPI<T>,
    I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
    B: DeviceAPI<T> + DeviceAPI<U> + DeviceIndexPutAPI<T, U>,
{
    let device = tensor.device().clone();
    let order = device.default_order();
    let ndim = tensor.ndim();
    let axis = rstsr_check_axis!(axis, ndim)?;
    rstsr_assert!(!tensor.layout().is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
    let nshape = tensor.layout().shape()[axis];
    let indices = indices.try_into().map_err(Into::into)?;
    let indices = indices
        .as_ref()
        .iter()
        .map(|&i| -> Result<usize> {
            let i = if i < 0 { nshape as isize + i } else { i };
            rstsr_pattern!(
                i,
                0..nshape as isize,
                IndexError,
                "Invalid index that exceeds shape length at axis {}.",
                axis
            )?;
            Ok(i as usize)
        })
        .collect::<Result<Vec<usize>>>()?;
    // the selection shape is the input shape with `axis` of length `indices.len()`
    let mut sel_shape = tensor.layout().shape().as_ref().to_vec();
    sel_shape[axis] = indices.len();
    let value = value.view();
    rstsr_assert!(device.same_device(value.device()), DeviceMismatch)?;
    let sel_layout: Layout<IxD> = sel_shape.new_contig(None, order);
    let lvalue0 = value.layout().to_dim::<IxD>()?;
    let (_, lvalue) = broadcast_layout_to_first(&sel_layout, &lvalue0, order)?;
    rstsr_assert!(
        lvalue.shape() == sel_layout.shape(),
        InvalidLayout,
        "value cannot broadcast to the selection shape (broadcast value shape {:?}, selection shape {:?})",
        lvalue.shape(),
        sel_layout.shape()
    )?;
    let la = tensor.layout().to_dim::<IxD>()?;
    device.index_put(tensor.raw_mut(), &la, axis, &indices, value.raw(), &lvalue)
}

/// Writes a broadcastable value along one axis at a host index list. The
/// inverse of [`index_select`].
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// For any value accepted under both orders (for example, any value whose shape
/// equals the selection shape), the selected elements and the written values are
/// order-independent. Broadcast acceptance is order-specific: when `value` has
/// fewer axes than the selection shape or carries size-1 axes, dimensions align
/// from the last axis under [`RowMajor`] and from the first axis under
/// [`ColMajor`], so a value accepted by one order may be rejected by the other.
///
/// Repeated indices are allowed. The operation behaves as if each selected slice were written in
/// `indices` order, so when an index occurs more than once, the last occurrence in `indices` wins.
/// That winner is independent of the device default order; only the broadcast acceptance of
/// `value` above is order-specific. `value` still has to match the full selection shape, including
/// slices overwritten by a later duplicate.
///
/// # Parameters
///
/// - `tensor`: [`&mut TensorAny<R, T, B, D>`](TensorAny): the destination tensor.
/// - `axis`: the axis to write along (negative counts from the back).
/// - `indices`: TryInto [`AxesIndex<isize>`][AxesIndex]: the positions to write at along `axis`.
///
///   - Overloads:
///     - An array, [`Vec`], or slice of integers: write at those positions.
///     - A single integer: write at that one position along `axis`, as a one-element list does.
///   - Negative values count from the back; a repeated entry is allowed and the last occurrence in
///     `indices` wins (see above).
///   - `None` is not an accepted form (it panics); `Some(n)` is a single index.
/// - `value`: the values to write, broadcast to the selection shape and cast to `T`. After
///   broadcasting, its shape must equal the selection shape (a broadcast that would enlarge the
///   selection is rejected). Broadcast alignment follows the device default order (see the notice
///   above).
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a: Tensor<i32, _> = rt::zeros(([3, 2], &device));
/// let vals = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
/// rt::index_put(&mut a, 0, [0, 2], &vals);
/// println!("{a}");
/// // [[ 1 2]
/// //  [ 0 0]
/// //  [ 3 4]]
/// # assert_eq!(a.reshape([-1]).to_vec(), vec![1, 2, 0, 0, 3, 4]);
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// Under [`RowMajor`], the length-3 value below broadcasts across the two selected rows; under
/// [`ColMajor`] it would align against the leading axis and is rejected. A selection-shaped value
/// works under either order and writes the same values:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let row = rt::tensor_from_nested!([10, 20, 30], &device);
/// let mut a: Tensor<i32, _> = rt::zeros(([2, 3], &device));
/// rt::index_put(&mut a, 0, [0, 1], &row);
/// println!("{a}");
/// // [[ 10 20 30]
/// //  [ 10 20 30]]
/// # assert_eq!(format!("{a}"), "[[ 10 20 30]\n [ 10 20 30]]");
///
/// device.set_default_order(ColMajor);
/// let rows = rt::tensor_from_nested!([[10, 20, 30], [40, 50, 60]], &device);
/// let mut b: Tensor<i32, _> = rt::zeros(([2, 3], &device));
/// rt::index_put(&mut b, 0, [0, 1], &rows);
/// println!("{b}");
/// // [[ 10 20 30]
/// //  [ 40 50 60]]
/// # assert_eq!(format!("{b}"), "[[ 10 20 30]\n [ 40 50 60]]");
///
/// let row = rt::tensor_from_nested!([10, 20, 30], &device);
/// let mut c: Tensor<i32, _> = rt::zeros(([2, 3], &device));
/// let rejected = rt::index_put_f(&mut c, 0, [0, 1], &row);
/// println!("broadcast rejected under ColMajor: {}", rejected.is_err());
/// // broadcast rejected under ColMajor: true
/// # assert!(rejected.is_err());
/// # assert_eq!(format!("{c}"), "[[ 0 0 0]\n [ 0 0 0]]");
/// ```
///
/// Duplicate indices are allowed, and the last occurrence in `indices` wins under either device
/// order:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a: Tensor<i32, _> = rt::zeros(([3, 2], &device));
/// let vals = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
/// rt::index_put(&mut a, 0, [0, 0], &vals);
/// println!("{a}");
/// // [[ 3 4]
/// //  [ 0 0]
/// //  [ 0 0]]
/// # assert_eq!(format!("{a}"), "[[ 3 4]\n [ 0 0]\n [ 0 0]]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `x[indices] = value` ([`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html))
/// - NumPy: `x[indices] = value` ([`numpy.ndarray.__setitem__`](https://numpy.org/doc/stable/user/basics.indexing.html#advanced-indexing))
/// - RSTSR: `rt::index_put(&mut x, axis, indices, value)` (the inverse of [`index_select`])
///
/// Unlike NumPy's advanced assignment, RSTSR does not strip rank-adding leading unit axes of
/// `value`: after broadcasting, its shape must equal the selection shape. A lower-rank or size-1
/// `value` aligns from the last axis under [`RowMajor`] and from the first axis under
/// [`ColMajor`], so a value accepted by one order can be rejected by the other. Repeated indices
/// are allowed and the last occurrence in `indices` wins under either order. These differences are
/// recorded in the
/// [NumPy differences registry](https://github.com/RESTGroup/rstsr/blob/main/rstsr-core/tests/tracking/numpy_differences.md).
///
/// # Panics
///
/// - Panics if `axis` is out of range, an index is out of range, the value cannot broadcast to (or,
///   after broadcasting, does not match) the selection shape, the devices differ, or the
///   destination is a broadcasted view.
/// - Panics if `indices` is `None`.
///
/// For a fallible version, use [`index_put_f`].
///
/// # See also
///
/// ## Related functions in RSTSR
///
/// - [`index_select`]: the gather this inverts.
///
/// ## Variants of this function
///
/// - [`index_put_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::index_put`] / [`TensorAny::index_put_f`].
#[allow(clippy::type_complexity)]
pub fn index_put<RA, T, B, D, I, U, V>(tensor: &mut TensorAny<RA, T, B, D>, axis: isize, indices: I, value: V)
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    T: Clone,
    V: TensorViewAPI<Type = U, Backend = B>,
    U: Clone + DTypeCastAPI<T>,
    I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
    B: DeviceAPI<T> + DeviceAPI<U> + DeviceIndexPutAPI<T, U>,
{
    index_put_f(tensor, axis, indices, value).rstsr_unwrap()
}

/// Write a broadcastable value into every element of `tensor` where `mask` is
/// true (array-valued `x[mask] = value`).
///
/// See also [`mask_assign`].
pub fn mask_assign_f<RA, T, B, DA, DM, U, V>(
    tensor: &mut TensorAny<RA, T, B, DA>,
    mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
    value: V,
) -> Result<()>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    DM: DimAPI,
    T: Clone,
    V: TensorViewAPI<Type = U, Backend = B>,
    U: Clone + DTypeCastAPI<T>,
    B: DeviceAPI<T>
        + DeviceAPI<bool>
        + DeviceAPI<isize>
        + DeviceAPI<usize>
        + DeviceAPI<U>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + DeviceCreationAnyAPI<bool>
        + DeviceRawAPI<MaybeUninit<bool>>
        + OpAssignAPI<bool, IxD>
        + OpAssignAPI<T, IxD, U>
        + DeviceArrayIndexAssignAPI<T, U>
        + OpNonzeroAPI<bool, IxD>,
    <B as DeviceRawAPI<bool>>::Raw: Clone,
{
    let mask = mask.view();
    let device = tensor.device().clone();
    rstsr_assert!(device.same_device(mask.device()), DeviceMismatch)?;
    let mask_owned: Tensor<bool, B, IxD> = mask.into_dim::<IxD>().into_owned();
    array_index_assign_f(tensor, mask_owned, value)
}

/// Write a broadcastable value into every element of `tensor` where `mask` is
/// true (array-valued `x[mask] = value`). The mask has `dm <= x.ndim` axes
/// matching `x`'s leading axes.
///
/// `x[mask] = value` with a *scalar* value is [`mask_fill`]; this is the
/// array-valued form, which routes through [`array_index_assign`] (the mask's
/// `nonzero` coordinates become index arrays). The mask is materialized into an
/// owned tensor, as [`array_index`] does for boolean masks, so a borrowed mask
/// is copied once. The value follows [`array_index_assign`]'s shape rule: after
/// broadcasting it must equal the selected shape, and a broadcast that would
/// enlarge the selection is rejected. A zero-dimensional boolean mask is
/// declined for this array-valued form (`UnImplemented`), unlike [`mask_fill`]
/// and [`mask_select`], which accept a 0-d mask (it always adds a count axis of
/// length 0 or 1).
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// See [`order_semantics`](crate::order_semantics) for the two device default orders.
///
/// The mask is lowered to its `nonzero` coordinates in the device default order; for a mask of
/// rank two or more the count-axis mapping of `value` therefore follows that visit order, so the
/// same value can be written to different selected elements under [`ColMajor`] than under
/// [`RowMajor`] (see the example below). The coordinates of a single mask are distinct, so no
/// selected position is written twice.
///
/// # Parameters
///
/// - `tensor`: [`&mut TensorAny<R, T, B, DA>`][TensorAny]: the destination; must not be a
///   broadcasted view.
/// - `mask`: [`impl TensorViewAPI<Type = bool, Backend = B>`][TensorViewAPI]: the mask; `dm <=
///   x.ndim` axes matching `x`'s leading axes (see [`mask_select`]).
/// - `value`: [`impl TensorViewAPI<Type = U, Backend = B>`][TensorViewAPI]: the values to write,
///   broadcast to the selected shape and cast from `U` to `T`. After broadcasting, its shape must
///   equal the selected shape (a broadcast that would enlarge the selection is rejected).
///
/// # Examples
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a: Tensor<i32, _> = rt::zeros(([3, 2], &device));
/// let mask = rt::asarray((vec![true, false, true], &device));
/// let vals = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
/// rt::mask_assign(&mut a, &mask, &vals);
/// println!("{a}");
/// // [[ 1 2]
/// //  [ 0 0]
/// //  [ 3 4]]
/// # assert_eq!(a.reshape([-1]).to_vec(), vec![1, 2, 0, 0, 3, 4]);
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// The mask's `nonzero` visit order decides which element of `value` each selected position
/// receives:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mask = rt::tensor_from_nested!([[false, true], [true, false]], &device);
/// let vals = rt::tensor_from_nested!([10, 20], &device);
/// let mut a: Tensor<i32, _> = rt::zeros(([2, 2], &device));
/// rt::mask_assign(&mut a, &mask, &vals);
/// println!("{a}");
/// // [[ 0 10]
/// //  [ 20 0]]
/// # assert_eq!(format!("{a}"), "[[ 0 10]\n [ 20 0]]");
///
/// device.set_default_order(ColMajor);
/// let mask = rt::tensor_from_nested!([[false, true], [true, false]], &device);
/// let vals = rt::tensor_from_nested!([10, 20], &device);
/// let mut a: Tensor<i32, _> = rt::zeros(([2, 2], &device));
/// rt::mask_assign(&mut a, &mask, &vals);
/// println!("{a}");
/// // [[ 0 20]
/// //  [ 10 0]]
/// # assert_eq!(format!("{a}"), "[[ 0 20]\n [ 10 0]]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `x[mask] = value` ([`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html))
/// - NumPy: `x[mask] = value` ([`numpy.ndarray.__setitem__`](https://numpy.org/doc/stable/user/basics.indexing.html#boolean-array-indexing))
/// - RSTSR: `rt::mask_assign(&mut x, mask, value)`
///
/// # Panics
///
/// - Panics if the mask has more axes than `x`, an axis whose size is neither `x`'s nor zero, the
///   value cannot broadcast to (or, after broadcasting, does not match) the selected shape, the
///   devices differ, or the destination is a broadcasted view.
/// - Panics if the mask is zero-dimensional (this array-valued form declines a 0-d mask; use
///   [`mask_fill`] or [`mask_select`] for that case).
///
/// For a fallible version, use [`mask_assign_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: `x[mask] = value` ([`numpy.ndarray.__setitem__`](https://numpy.org/doc/stable/user/basics.indexing.html#boolean-array-indexing))
/// - Python Array API standard: [`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html)
///   (`x[mask] = value`)
///
/// ## Related functions in RSTSR
///
/// - [`mask_fill`]: the scalar form.
/// - [`array_index_assign`]: the general setter this delegates to.
///
/// ## Variants of this function
///
/// - [`mask_assign_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::mask_assign`] /
///   [`TensorAny::mask_assign_f`].
#[allow(clippy::type_complexity)]
pub fn mask_assign<RA, T, B, DA, DM, U, V>(
    tensor: &mut TensorAny<RA, T, B, DA>,
    mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
    value: V,
) where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    DM: DimAPI,
    T: Clone,
    V: TensorViewAPI<Type = U, Backend = B>,
    U: Clone + DTypeCastAPI<T>,
    B: DeviceAPI<T>
        + DeviceAPI<bool>
        + DeviceAPI<isize>
        + DeviceAPI<usize>
        + DeviceAPI<U>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + DeviceCreationAnyAPI<bool>
        + DeviceRawAPI<MaybeUninit<bool>>
        + OpAssignAPI<bool, IxD>
        + OpAssignAPI<T, IxD, U>
        + DeviceArrayIndexAssignAPI<T, U>
        + OpNonzeroAPI<bool, IxD>,
    <B as DeviceRawAPI<bool>>::Raw: Clone,
{
    mask_assign_f(tensor, mask, value).rstsr_unwrap()
}

impl<RA, T, B, DA> TensorAny<RA, T, B, DA>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    DA: DimAPI,
    T: Clone,
    B: DeviceRawAPI<T>,
{
    /// Writes values along one axis at the positions an index tensor gives.
    ///
    /// See also [`put_along_axis`].
    pub fn put_along_axis_f<DI, U, V>(
        &mut self,
        indices: impl TensorViewAPI<Type = isize, Backend = B, Dim = DI>,
        values: V,
        axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>,
    ) -> Result<()>
    where
        DI: DimAPI,
        V: TensorViewAPI<Type = U, Backend = B>,
        U: Clone + DTypeCastAPI<T>,
        B: DeviceAPI<T>
            + DeviceAPI<usize>
            + DeviceAPI<isize>
            + DeviceToCpuAPI<isize>
            + DeviceAPI<U>
            + DeviceCreationAnyAPI<usize>
            + DevicePutAlongAxisAPI<T, DA, DI, U>,
    {
        put_along_axis_f(self, indices, values, axis)
    }

    /// Writes values along one axis at the positions an index tensor gives.
    ///
    /// See also [`put_along_axis`].
    pub fn put_along_axis<DI, U, V>(
        &mut self,
        indices: impl TensorViewAPI<Type = isize, Backend = B, Dim = DI>,
        values: V,
        axis: impl TryInto<AxisIndex<isize>, Error: Into<Error>>,
    ) where
        DI: DimAPI,
        V: TensorViewAPI<Type = U, Backend = B>,
        U: Clone + DTypeCastAPI<T>,
        B: DeviceAPI<T>
            + DeviceAPI<usize>
            + DeviceAPI<isize>
            + DeviceToCpuAPI<isize>
            + DeviceAPI<U>
            + DeviceCreationAnyAPI<usize>
            + DevicePutAlongAxisAPI<T, DA, DI, U>,
    {
        put_along_axis(self, indices, values, axis)
    }

    /// Writes a broadcastable value along one axis at a host index list.
    ///
    /// See also [`index_put`].
    pub fn index_put_f<I, U, V>(&mut self, axis: isize, indices: I, value: V) -> Result<()>
    where
        I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
        V: TensorViewAPI<Type = U, Backend = B>,
        U: Clone + DTypeCastAPI<T>,
        B: DeviceAPI<T> + DeviceAPI<U> + DeviceIndexPutAPI<T, U>,
    {
        index_put_f(self, axis, indices, value)
    }

    /// Writes a broadcastable value along one axis at a host index list.
    ///
    /// See also [`index_put`].
    pub fn index_put<I, U, V>(&mut self, axis: isize, indices: I, value: V)
    where
        I: TryInto<AxesIndex<isize>, Error: Into<Error>>,
        V: TensorViewAPI<Type = U, Backend = B>,
        U: Clone + DTypeCastAPI<T>,
        B: DeviceAPI<T> + DeviceAPI<U> + DeviceIndexPutAPI<T, U>,
    {
        index_put(self, axis, indices, value)
    }

    /// Writes a broadcastable value into every element where `mask` is true.
    ///
    /// See also [`mask_assign`].
    pub fn mask_assign_f<DM, U, V>(
        &mut self,
        mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>,
        value: V,
    ) -> Result<()>
    where
        DM: DimAPI,
        V: TensorViewAPI<Type = U, Backend = B>,
        U: Clone + DTypeCastAPI<T>,
        B: DeviceAPI<T>
            + DeviceAPI<bool>
            + DeviceAPI<isize>
            + DeviceAPI<usize>
            + DeviceAPI<U>
            + DeviceRawAPI<MaybeUninit<usize>>
            + DeviceCreationAnyAPI<usize>
            + DeviceCreationAnyAPI<bool>
            + DeviceRawAPI<MaybeUninit<bool>>
            + OpAssignAPI<bool, IxD>
            + OpAssignAPI<T, IxD, U>
            + DeviceArrayIndexAssignAPI<T, U>
            + OpNonzeroAPI<bool, IxD>,
        <B as DeviceRawAPI<bool>>::Raw: Clone,
    {
        mask_assign_f(self, mask, value)
    }

    /// Writes a broadcastable value into every element where `mask` is true.
    ///
    /// See also [`mask_assign`].
    pub fn mask_assign<DM, U, V>(&mut self, mask: impl TensorViewAPI<Type = bool, Backend = B, Dim = DM>, value: V)
    where
        DM: DimAPI,
        V: TensorViewAPI<Type = U, Backend = B>,
        U: Clone + DTypeCastAPI<T>,
        B: DeviceAPI<T>
            + DeviceAPI<bool>
            + DeviceAPI<isize>
            + DeviceAPI<usize>
            + DeviceAPI<U>
            + DeviceRawAPI<MaybeUninit<usize>>
            + DeviceCreationAnyAPI<usize>
            + DeviceCreationAnyAPI<bool>
            + DeviceRawAPI<MaybeUninit<bool>>
            + OpAssignAPI<bool, IxD>
            + OpAssignAPI<T, IxD, U>
            + DeviceArrayIndexAssignAPI<T, U>
            + OpNonzeroAPI<bool, IxD>,
        <B as DeviceRawAPI<bool>>::Raw: Clone,
    {
        mask_assign(self, mask, value)
    }
}

/* #endregion */

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_index_select() {
        #[cfg(not(feature = "col_major"))]
        {
            let device = DeviceCpuSerial::default();
            let a = linspace((1.0, 24.0, 24, &device)).into_shape((2, 3, 4));
            let b = a.index_select(0, [0, 0, 1, -1]);
            assert!(fingerprint(&b) - -31.94175930917264 < 1e-8);
            let b = a.index_select(1, [0, 0, 1, -1]);
            assert!(fingerprint(&b) - 3.5719025258942088 < 1e-8);
            let b = a.index_select(2, [0, 0, 1, -1]);
            assert!(fingerprint(&b) - -25.648600916145096 < 1e-8);
        }
        #[cfg(feature = "col_major")]
        {
            let device = DeviceCpuSerial::default();
            let a = linspace((1.0, 24.0, 24, &device)).into_shape((4, 3, 2));
            let b = a.index_select(2, [0, 0, 1, -1]);
            assert!(fingerprint(&b) - -31.94175930917264 < 1e-8);
            let b = a.index_select(1, [0, 0, 1, -1]);
            assert!(fingerprint(&b) - 3.5719025258942088 < 1e-8);
            let b = a.index_select(0, [0, 0, 1, -1]);
            assert!(fingerprint(&b) - -25.648600916145096 < 1e-8);
        }

        // 1-dim select with empty index
        let device = DeviceCpuSerial::default();
        let a = linspace((1.0, 4.0, 4, &device));
        let mask: Vec<usize> = vec![];
        let b = a.index_select(0, &mask);
        assert!(b.raw().is_empty());
    }

    #[test]
    fn test_index_select_default_device() {
        #[cfg(not(feature = "col_major"))]
        {
            let device = DeviceCpu::default();
            let a = linspace((1.0, 2.0, 256 * 256 * 256, &device)).into_shape((256, 256, 256));
            let sel = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233];
            let b = a.index_select(0, sel);
            assert!(fingerprint(&b) - 0.9357016252766746 < 1e-10);
            let b = a.index_select(1, sel);
            assert!(fingerprint(&b) - 1.012193909979973 < 1e-10);
            let b = a.index_select(2, sel);
            assert!(fingerprint(&b) - 1.010735112247236 < 1e-10);
        }
        #[cfg(feature = "col_major")]
        {
            let device = DeviceCpu::default();
            let a = linspace((1.0, 2.0, 256 * 256 * 256, &device)).into_shape((256, 256, 256));
            let sel = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233];
            let b = a.index_select(2, sel);
            assert!(fingerprint(&b) - 0.9357016252766746 < 1e-10);
            let b = a.index_select(1, sel);
            assert!(fingerprint(&b) - 1.012193909979973 < 1e-10);
            let b = a.index_select(0, sel);
            assert!(fingerprint(&b) - 1.010735112247236 < 1e-10);
        }
    }

    #[test]
    fn test_bool_select_workable() {
        let a = arange(24).into_shape((2, 3, 4));
        let b = a.bool_select(-2, [true, false, true]);
        println!("{b:?}");
    }

    #[test]
    fn test_mask_indexing_workable() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);
        let a = arange((12, &device)).into_shape([3, 4]);

        // full mask: 1-D result in row-major visit order
        let m =
            asarray((vec![true, false, true, false, false, false, false, true, false, false, true, false], &device))
                .into_shape([3, 4]);
        let out = a.mask_select(&m);
        assert_eq!(out.shape(), &vec![4]);
        assert_eq!(out.to_vec(), vec![0, 2, 7, 10]);

        // prefix mask: (count,) + the trailing shape
        let pm = asarray((vec![true, false, true], &device));
        let out = a.mask_select(&pm);
        assert_eq!(out.shape(), &vec![2, 4]);
        assert_eq!(out.into_shape([-1]).to_vec(), vec![0, 1, 2, 3, 8, 9, 10, 11]);

        // scatter a scalar into the true positions
        let mut c = zeros(([3, 4], &device));
        c.mask_fill(&m, 9);
        assert_eq!(c.into_shape([-1]).to_vec(), vec![9, 0, 9, 0, 0, 0, 0, 9, 0, 0, 9, 0]);

        // column-major device: block `j` sits at logical `out[j, ...]`
        let mut device_col = DeviceCpu::default();
        device_col.set_default_order(ColMajor);
        let i = arange((3, &device_col)).into_shape([3, 1]);
        let j = arange((4, &device_col)).into_shape([1, 4]);
        let a_col = i * 4 + j;
        let pm_col = asarray((vec![true, false, true], &device_col));
        let out = a_col.mask_select(&pm_col);
        assert_eq!(out.shape(), &vec![2, 4]);
        assert_eq!(out.stride(), &vec![1, 2]);
        for r in 0..2 {
            for cc in 0..4 {
                let expected = if r == 0 { cc } else { 8 + cc };
                assert_eq!(out.i((r, cc)).to_scalar(), expected);
            }
        }
        // F-contiguous storage: offset `j + 2 * t`
        assert_eq!(out.into_shape([-1]).to_vec(), vec![0, 8, 1, 9, 2, 10, 3, 11]);

        // full-rank mask visit order under column-major
        let a2 = tensor_from_nested!([[0, 1], [2, 3]], &device_col);
        let m2 = tensor_from_nested!([[false, true], [true, false]], &device_col);
        assert_eq!(a2.mask_select(&m2).to_vec(), vec![2, 1]);

        // scatter under column-major writes the same logical positions
        let mut c = tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device_col);
        let mf = tensor_from_nested!([[true, false, true], [false, true, false]], &device_col);
        c.mask_fill(&mf, 9);
        let expected = [[9, 1, 9], [3, 9, 5]];
        for (r, expected_row) in expected.iter().enumerate() {
            for (cc, &want) in expected_row.iter().enumerate() {
                assert_eq!(c.i((r, cc)).to_scalar(), want);
            }
        }
    }

    // `DeviceCpu` is the rayon device under the default features; the sizes
    // below cross its parallel switch, so these compare the parallel mask /
    // take_along_axis kernels with the serial ones.
    #[test]
    #[cfg(feature = "rayon")]
    fn test_mask_indexing_parallel_matches_serial() {
        let mut d_rayon = DeviceCpu::default();
        d_rayon.set_default_order(RowMajor);
        let mut d_serial = DeviceCpuSerial::default();
        d_serial.set_default_order(RowMajor);

        // a prefix mask over the leading axis of a 2-D array: the selected
        // trailing blocks are large enough to cross the switch
        let (rows, cols) = (200_usize, 256_usize);
        let host: Vec<f64> = (0..rows * cols).map(|x| x as f64).collect();
        let sel: Vec<bool> = (0..rows).map(|i| i % 3 != 0).collect();
        let a_r = asarray((host.clone(), &d_rayon)).into_shape((rows, cols));
        let m_r = asarray((sel.clone(), &d_rayon));
        let a_s = asarray((host, &d_serial)).into_shape((rows, cols));
        let m_s = asarray((sel.clone(), &d_serial));

        let v_r = mask_select(&a_r, &m_r).into_shape([-1]).to_vec();
        let v_s = mask_select(&a_s, &m_s).into_shape([-1]).to_vec();
        // the expected blocks are the rows not divisible by 3, in visit order
        let expected: Vec<f64> =
            (0..rows).filter(|i| i % 3 != 0).flat_map(|i| (0..cols).map(move |j| (i * cols + j) as f64)).collect();
        assert_eq!(v_r, expected);
        assert_eq!(v_r, v_s);

        // scatter a scalar into the same selection
        let mut c_r = a_r.clone();
        let mut c_s = a_s.clone();
        c_r.mask_fill(&m_r, -1.0);
        c_s.mask_fill(&m_s, -1.0);
        let v_r = c_r.into_shape([-1]).to_vec();
        let v_s = c_s.into_shape([-1]).to_vec();
        let expected: Vec<f64> = (0..rows * cols).map(|x| if (x / cols) % 3 != 0 { -1.0 } else { x as f64 }).collect();
        assert_eq!(v_r, expected);
        assert_eq!(v_r, v_s);
    }

    #[test]
    #[cfg(feature = "rayon")]
    fn test_take_along_axis_parallel_matches_serial() {
        let mut d_rayon = DeviceCpu::default();
        d_rayon.set_default_order(RowMajor);
        let mut d_serial = DeviceCpuSerial::default();
        d_serial.set_default_order(RowMajor);

        let (rows, cols) = (300_usize, 300_usize);
        let host: Vec<f64> = (0..rows * cols).map(|x| x as f64).collect();
        let idx: Vec<isize> = (0..rows * cols).map(|x| ((x * 7) % cols) as isize).collect();
        let a_r = asarray((host.clone(), &d_rayon)).into_shape((rows, cols));
        let i_r = asarray((idx.clone(), &d_rayon)).into_shape((rows, cols));
        let a_s = asarray((host, &d_serial)).into_shape((rows, cols));
        let i_s = asarray((idx.clone(), &d_serial)).into_shape((rows, cols));

        let v_r = a_r.take_along_axis(&i_r, 1).into_shape([-1]).to_vec();
        let v_s = a_s.take_along_axis(&i_s, 1).into_shape([-1]).to_vec();
        // `a[r, c] = r * cols + c` with `c` the taken column
        let expected: Vec<f64> = (0..rows * cols).map(|x| ((x / cols) * cols + (x * 7) % cols) as f64).collect();
        assert_eq!(v_r, expected);
        assert_eq!(v_r, v_s);

        // take along the leading axis as well (a different rest/axis split)
        let v_r = a_r.take_along_axis(&i_r, 0).into_shape([-1]).to_vec();
        let v_s = a_s.take_along_axis(&i_s, 0).into_shape([-1]).to_vec();
        assert_eq!(v_r, v_s);
    }

    #[test]
    fn test_put_along_axis_workable() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);

        // overwrite along axis 1 at per-row columns
        let mut a: Tensor<i32, _> = zeros(([2, 3], &device));
        let idx = tensor_from_nested!([[2isize, 0], [1, 1]], &device);
        let vals = tensor_from_nested!([[10, 20], [30, 40]], &device);
        a.put_along_axis(&idx, &vals, -1);
        // a[0,2]=10, a[0,0]=20, a[1,1]=30 then 40 (last wins)
        assert_eq!(a.into_shape([-1]).to_vec(), vec![20, 0, 10, 0, 40, 0]);

        // values broadcast to the indices' shape (2, 1) -> (2, 2)
        let mut b: Tensor<i32, _> = zeros(([2, 3], &device));
        b.put_along_axis(&idx, tensor_from_nested!([[5], [6]], &device), 1);
        assert_eq!(b.into_shape([-1]).to_vec(), vec![5, 0, 5, 0, 6, 0]);

        // along the leading axis
        let mut c: Tensor<i32, _> = zeros(([3, 2], &device));
        let idx0 = tensor_from_nested!([[1isize, 2], [0, 1]], &device);
        c.put_along_axis(&idx0, tensor_from_nested!([[10, 11], [12, 13]], &device), 0);
        // c[1,0]=10, c[0,0]=12, c[2,1]=11, c[1,1]=13
        assert_eq!(c.into_shape([-1]).to_vec(), vec![12, 0, 10, 13, 0, 11]);
    }

    #[test]
    fn test_index_put_workable() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);

        // overwrite rows 0 and 1 along axis 0
        let mut a = arange((6, &device)).into_shape([3, 2]);
        a.index_put(0, [0, 1], tensor_from_nested!([[10, 11], [12, 13]], &device));
        assert_eq!(a.into_shape([-1]).to_vec(), vec![10, 11, 12, 13, 4, 5]);

        // duplicate indices: the last write wins
        let mut b = arange((6, &device)).into_shape([3, 2]);
        b.index_put(0, [2, 2], tensor_from_nested!([[1, 2], [3, 4]], &device));
        assert_eq!(b.into_shape([-1]).to_vec(), vec![0, 1, 2, 3, 3, 4]);

        // broadcast value (a column) into the selection
        let mut c: Tensor<f64, _> = zeros(([3, 2], &device));
        c.index_put(1, [0, 1], full(([3, 1], 5.0f64, &device)));
        assert_eq!(c.into_shape([-1]).to_vec(), vec![5., 5., 5., 5., 5., 5.]);

        // a broadcast that would enlarge the selection is rejected before write
        let mut d = arange((6, &device)).into_shape([3, 2]);
        let oversized = tensor_from_nested!([[7, 8], [9, 10]], &device);
        let err = d.index_put_f(0, [1], oversized).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "got {err}");
        assert_eq!(d.into_shape([-1]).to_vec(), vec![0, 1, 2, 3, 4, 5]);

        // empty selection: broadcastable values accepted, incompatible rejected
        let mut e = arange((6, &device)).into_shape([3, 2]);
        let empty: Vec<isize> = Vec::new();
        e.index_put(0, empty.clone(), full(([1, 2], 1i32, &device)));
        assert_eq!(e.clone().into_shape([-1]).to_vec(), vec![0, 1, 2, 3, 4, 5]);
        let err = e.index_put_f(0, empty, full(([2, 2], 1i32, &device))).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "got {err}");
        assert_eq!(e.into_shape([-1]).to_vec(), vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_mask_assign_workable() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);

        let mut a: Tensor<f64, _> = zeros(([3, 2], &device));
        let mask = asarray((vec![true, false, true], &device));
        a.mask_assign(&mask, full(([2, 2], 1.5f64, &device)));
        assert_eq!(a.into_shape([-1]).to_vec(), vec![1.5, 1.5, 0.0, 0.0, 1.5, 1.5]);

        // a broadcast that would enlarge the selection is rejected before write
        let mut b: Tensor<i32, _> = zeros(([3, 2], &device));
        let one_row = asarray((vec![true, false, false], &device));
        let err = b.mask_assign_f(&one_row, tensor_from_nested!([[7, 8], [9, 10]], &device)).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "got {err}");
        assert_eq!(b.clone().into_shape([-1]).to_vec(), vec![0, 0, 0, 0, 0, 0]);

        // 0-d bool masks remain declined for array-valued mask_assign
        let mask0 = full(([], true, &device));
        let err = b.mask_assign_f(&mask0, full(([1, 2, 2], 0i32, &device))).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "got {err}");

        // mask_fill rejects a broadcasted destination before writing
        let mut bc = full(([3], 0i32, &device)).into_broadcast(vec![2, 3]);
        let mask = tensor_from_nested!([true, false], &device);
        let err = bc.mask_fill_f(&mask, 7).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "got {err}");
        assert_eq!(bc.raw().to_vec(), vec![0, 0, 0]);
    }
}
