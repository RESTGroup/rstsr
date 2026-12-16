//! Advanced indexing related device traits.
//!
//! Currently, full support of advanced indexing is not available. However, it
//! is still possible to index one axis by list.

use crate::prelude_dev::*;

pub trait DeviceIndexSelectAPI<T, D>
where
    D: DimAPI + DimSmallerOneAPI,
    D::SmallerOne: DimAPI,
    Self: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<T>>,
{
    /// Index select on one axis.
    fn index_select(
        &self,
        c: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
        lc: &Layout<D>,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        axis: usize,
        indices: &[usize],
    ) -> Result<()>;
}

/// Gather along one axis with an index TENSOR (see
/// [`take_along_axis`]).
///
/// `idx` must have the same rank as `a`; every non-axis dimension must match
/// `a`'s shape; entries must be within `0..a.shape()[axis]` (all validated
/// at the tensor level). `layout_c` is a contiguous layout of the output
/// shape (input shape with the axis length replaced by `idx`'s).
pub trait DeviceTakeAlongAxisAPI<T, DA, DI>
where
    DA: DimAPI,
    DI: DimAPI,
    Self: DeviceAPI<T> + DeviceAPI<usize> + DeviceRawAPI<MaybeUninit<T>>,
{
    #[allow(clippy::too_many_arguments)]
    fn take_along_axis(
        &self,
        c: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
        layout_c: &Layout<IxD>,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<DA>,
        idx: &<Self as DeviceRawAPI<usize>>::Raw,
        lidx: &Layout<DI>,
        axis: usize,
    ) -> Result<()>;
}

/// Scatter along one axis with an index TENSOR (see [`put_along_axis`]).
///
/// The inverse of [`DeviceTakeAlongAxisAPI::take_along_axis`]: at every
/// position, the value read from `values` is written into `a` at `idx` along
/// `axis`. `idx` has the same rank as `a`, and the `values` layout is broadcast
/// to the indices' shape. Duplicate index targets write the same destination
/// more than once; the visit order decides the winner (last write wins), so
/// this op is not parallelized. The value dtype `TA` is cast to `TC`.
pub trait DevicePutAlongAxisAPI<TC, DA, DI, TA = TC>
where
    DA: DimAPI,
    DI: DimAPI,
    Self: DeviceAPI<TC> + DeviceAPI<usize> + DeviceAPI<TA>,
{
    #[allow(clippy::too_many_arguments)]
    fn put_along_axis(
        &self,
        a: &mut <Self as DeviceRawAPI<TC>>::Raw,
        la: &Layout<DA>,
        idx: &<Self as DeviceRawAPI<usize>>::Raw,
        lidx: &Layout<DI>,
        values: &<Self as DeviceRawAPI<TA>>::Raw,
        lvalues: &Layout<DI>,
        axis: usize,
    ) -> Result<()>;
}

/// Scatter along one axis by a host index list (see [`index_put`]).
///
/// The inverse of [`DeviceIndexSelectAPI::index_select`]: the value read from
/// `value` at the selection shape (the input shape with `axis` of length
/// `indices.len()`) is written into `a` along `axis` at `indices`. Duplicate
/// indices write the same destination slice more than once; the last occurrence
/// in `indices` wins, independent of the device default order. Implementations
/// may update the selected slices in parallel while preserving that winner. The
/// value dtype `TA` is cast to `TC`.
///
/// Direct-call preconditions: `a` (the destination) must not share storage with
/// `value`, because the CUDA/HIP scatter kernels read `value` while writing `a`
/// and mark the two buffers restricted; implementations add no runtime alias
/// check. The tensor-level entry detaches shared storage under its ownership and
/// copy-on-write rules, so its safe API cannot form this alias.
pub trait DeviceIndexPutAPI<TC, TA = TC>
where
    Self: DeviceAPI<TC> + DeviceAPI<TA>,
{
    #[allow(clippy::too_many_arguments)]
    fn index_put(
        &self,
        a: &mut <Self as DeviceRawAPI<TC>>::Raw,
        la: &Layout<IxD>,
        axis: usize,
        indices: &[usize],
        value: &<Self as DeviceRawAPI<TA>>::Raw,
        lvalue: &Layout<IxD>,
    ) -> Result<()>;
}

/// Whole-tensor boolean-mask gather / scatter (see [`mask_select`] /
/// [`mask_fill`]).
///
/// The mask has `dm <= da` axes matching `a`'s leading axes; a `true` selects
/// the trailing block `a[i_0, .., i_{dm-1}, ..]` of size
/// `B = prod(a.shape()[dm..])`. Mask entries are visited in the device default
/// order.
pub trait DeviceMaskIndexAPI<TA, DA, DM>
where
    DA: DimAPI,
    DM: DimAPI,
    Self: DeviceAPI<TA> + DeviceAPI<bool> + DeviceRawAPI<MaybeUninit<TA>>,
{
    /// Gather the blocks of `a` selected by `mask` into `c`.
    ///
    /// `c` must have capacity at least `count * B` (`count` = number of `true`
    /// entries in `mask`). The caller guarantees this capacity; implementations
    /// do not validate it on the host, since `count` is only known on the
    /// device. When `count == 0` nothing is written and any caller-provided
    /// buffer is accepted, including an empty one or one shorter than `B`.
    /// `c` is filled in the canonical contiguous device-order layout of
    /// `(count,) + a.shape()[dm ..]` (C-contiguous under `RowMajor`,
    /// F-contiguous under `ColMajor`): the block selected by the `j`-th true
    /// mask entry occupies the logical slice `out[j, ...]`. Under `RowMajor`
    /// its offset is `j * B + t`; under `ColMajor` the count axis is the
    /// fastest, so its offset is `j + count * t` (`t` the trailing-block offset
    /// in device order) and the blocks are not adjacent in memory.
    fn mask_select(
        &self,
        c: &mut <Self as DeviceRawAPI<MaybeUninit<TA>>>::Raw,
        a: &<Self as DeviceRawAPI<TA>>::Raw,
        la: &Layout<DA>,
        mask: &<Self as DeviceRawAPI<bool>>::Raw,
        lm: &Layout<DM>,
    ) -> Result<()>;

    /// Write `value` into every element of `a` selected by `mask`.
    ///
    /// `la` must not be a broadcasted layout; the tensor level rejects a
    /// broadcasted destination, and a direct caller must not pass one.
    ///
    /// `mask` must not alias `a` (they must not share storage): the kernel
    /// reads the mask while writing `a`. A direct caller passing a `bool`
    /// destination and a mask over the same allocation is rejected with
    /// `InvalidValue`; a no-op empty selection may still alias.
    fn mask_fill(
        &self,
        a: &mut <Self as DeviceRawAPI<TA>>::Raw,
        la: &Layout<DA>,
        mask: &<Self as DeviceRawAPI<bool>>::Raw,
        lm: &Layout<DM>,
        value: TA,
    ) -> Result<()>;
}

/// One array indexer at the device boundary (see
/// [`DeviceArrayIndexAPI::array_index`]).
///
/// The tensor level resolves and validates everything, so a device only ever
/// sees non-negative in-bounds `usize` entries, and those entries live in
/// **device storage**. `(indices, layout)` represents the resolved index array,
/// but the representation is deliberately not canonical: an index array is not
/// required to be row-major (or contiguous, or in any particular order), so a
/// device reads the entries through `layout` — arbitrary strides and offset
/// included — instead of assuming a host slice or a C-contiguous buffer. Any
/// layout that represents the same index array yields the same result.
pub struct ArrayAuxIndexer<'a, B>
where
    B: DeviceRawAPI<usize>,
{
    /// Source axis consumed by this index array.
    pub src_axis: usize,
    /// Resolved index entries, in device storage.
    pub indices: &'a <B as DeviceRawAPI<usize>>::Raw,
    /// Layout of the index array's own shape.
    pub layout: Layout<IxD>,
}

/// Array indexing (fancy indexing) by integer arrays on one or more axes.
///
/// See [`array_index`]. The result
/// is fully described by `lc` (the output layout, with the broadcast index
/// dimensions placed at `consec`) and `base_layout` (the layout of the
/// non-array-indexed subspace, whose strides are those of `la` and whose offset
/// already carries the integer selections).
pub trait DeviceArrayIndexAPI<T>
where
    Self: DeviceAPI<T> + DeviceRawAPI<usize> + DeviceRawAPI<MaybeUninit<T>>,
{
    /// Gather `a` into `c` by integer arrays on selected axes.
    ///
    /// `order` is the device default order: the broadcast index dimensions are
    /// visited in that order. The gathered values do not depend on it (the
    /// output arrangement is carried by `lc`); the traversal, and with it the
    /// locality of the writes, follows the device.
    #[allow(clippy::too_many_arguments)]
    fn array_index(
        &self,
        c: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
        lc: &Layout<IxD>,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<IxD>,
        base_layout: &Layout<IxD>,
        indexers: &[ArrayAuxIndexer<'_, Self>],
        consec: usize,
        order: FlagOrder,
    ) -> Result<()>;
}

/// Array-indexing assignment (scatter): write a broadcastable value into the
/// positions the index arrays select.
///
/// See [`array_index_assign`]. This is the inverse of
/// [`DeviceArrayIndexAPI::array_index`]: the destination `a` is addressed
/// through `la` / `base_layout` / `indexers` exactly as the gather addresses
/// its source, while the written values come from `value` read through
/// `lvalue`, a layout already broadcast to the gather output shape (its
/// `shape()[consec..consec + fancy_ndim]` is the broadcast block, as `lc` is
/// for the gather). The value dtype `TA` is cast to the destination dtype `TC`.
///
/// Duplicate index targets write the same destination position more than once;
/// the visit order — the device default order — decides the winner (the last
/// write wins). Implementations may parallelize over positions with disjoint
/// destinations while preserving that order for duplicates.
///
/// Direct-call preconditions: `a` (the destination) must not share storage with
/// `value` or any indexer buffer, since the scatter reads them while writing
/// `a`. Race-free per-base parallelism requires `base_layout` to be the
/// non-indexed subspace of `la`, with integer selections folded into its offset
/// (a `NewAxis` stride-0 entry is allowed).
pub trait DeviceArrayIndexAssignAPI<TC, TA = TC>
where
    Self: DeviceAPI<TC> + DeviceAPI<TA> + DeviceRawAPI<usize>,
{
    #[allow(clippy::too_many_arguments)]
    fn array_index_assign(
        &self,
        a: &mut <Self as DeviceRawAPI<TC>>::Raw,
        la: &Layout<IxD>,
        base_layout: &Layout<IxD>,
        indexers: &[ArrayAuxIndexer<'_, Self>],
        value: &<Self as DeviceRawAPI<TA>>::Raw,
        lvalue: &Layout<IxD>,
        consec: usize,
        order: FlagOrder,
    ) -> Result<()>;
}
