//! Sorting operator traits: [`OpSortAPI`], [`OpArgSortAPI`], and
//! [`OpSortCustomAPI`] (user comparator).

#![allow(clippy::type_complexity)]

use crate::prelude_dev::*;

/// Sort arguments: which axis, direction, and stability requirement.
///
/// Mirrors [`ReduceArgs`]-style conversion ergonomics: `()` gives the defaults
/// (`axis = -1`, ascending, stable), and tuples override individual fields.
/// The accepted spellings are enumerated on [`sort`] and [`argsort`], which own
/// the call-form contract; this type owns the field defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortArgs {
    /// Axis to sort along (negative counts from the back); default `-1`.
    pub axis: isize,
    /// Sort descending; default `false`.
    pub descending: bool,
    /// Require a stable sort (ties keep input order); default `true`. The
    /// current kernels are always stable; `stable = false` is currently
    /// accepted but does not select an unstable algorithm.
    pub stable: bool,
}

impl Default for SortArgs {
    fn default() -> Self {
        Self { axis: -1, descending: false, stable: true }
    }
}

impl From<()> for SortArgs {
    fn from(_: ()) -> Self {
        Self::default()
    }
}

impl From<Option<()>> for SortArgs {
    /// `None` is equivalent to `()`: both request the default arguments.
    fn from(_: Option<()>) -> Self {
        Self::default()
    }
}

impl From<isize> for SortArgs {
    fn from(axis: isize) -> Self {
        Self { axis, ..Self::default() }
    }
}

impl From<bool> for SortArgs {
    fn from(descending: bool) -> Self {
        Self { descending, ..Self::default() }
    }
}

impl From<(isize, bool)> for SortArgs {
    fn from((axis, descending): (isize, bool)) -> Self {
        Self { axis, descending, ..Self::default() }
    }
}

impl From<(isize, bool, bool)> for SortArgs {
    fn from((axis, descending, stable): (isize, bool, bool)) -> Self {
        Self { axis, descending, stable }
    }
}

/// Built-in sort along one axis (default comparator, see [`ExtSortCmp`]).
///
/// # Ordering
///
/// Each line is sorted as `(value, logical_axis_position)` pairs with the CPU
/// pair order: ascending compares values with [`ExtSortCmp::ext_total_cmp`]
/// and breaks ties by logical axis position ascending; descending treats
/// [`ExtSortCmp::ext_is_nan`] values as a class greater than every non-NaN
/// value and flips `ext_total_cmp` only for non-NaN pairs, keeping equal and
/// NaN ties by logical axis position ascending. Logically equal values
/// (including `-0.0` and `0.0`, and NaN-vs-NaN for real floats) therefore keep
/// their input order and raw bits, independent of the input strides.
///
/// Direct device-trait calls on a backend that implements complex support
/// (the CPU devices and CUDA/HIP) sort complex values with the exact CPU
/// `ExtSortCmp` rules; the public `sort`/`argsort` wrappers decline complex
/// dtypes before calling a device.
///
/// # Direct-call contract
///
/// `axis` must be normalized (`0 <= axis < la.ndim()`); CUDA/HIP revalidate it
/// and return `AxisError` for a 0-D layout or an out-of-range axis (including
/// values that cannot be represented as `isize`), rather than folding a huge
/// `usize` to the last axis. `la` may be any valid layout of `a`'s shape
/// (contiguous, transposed, negative-stride, nonzero-offset or broadcast);
/// its address range must fit `a`. CUDA/HIP validate the structural layout,
/// input offset, checked address bounds and shape overflow on the host before
/// allocating or launching, returning `InvalidLayout` or `ValueOutOfRange`;
/// the CPU device traits keep their shared kernel's unchecked direct-call
/// behavior. Safe layouts and buffers remain the caller's precondition in
/// every case.
///
/// The output is a fresh storage of `la`'s shape with layout
/// `shape.new_contig(None, device.default_order())` and offset 0, independent
/// of the input strides. Every output element is written exactly once. Empty
/// inputs allocate one zero-length output buffer in that layout and launch
/// nothing. CUDA/HIP return immediately after enqueue (no host sync and no
/// host fallback). The sort is always stable; `stable = false` is accepted
/// and ignored.
pub trait OpSortAPI<T, D>
where
    D: DimAPI,
    Self: DeviceAPI<T>,
{
    /// Sort `a` along `axis` (already normalized, non-negative) into a fresh
    /// storage; the output layout is `shape.new_contig(None, default_order())`.
    /// Direct CUDA/HIP calls validate `axis`, the input layout, offset, address
    /// bounds and shape overflow on the host; see the trait documentation for
    /// the ordering and error contract.
    fn sort_axes(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        axis: usize,
        descending: bool,
        stable: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<T>>::Raw>, T, Self>, Layout<IxD>)>;
}

/// Argsort along one axis (default comparator, see [`ExtSortCmp`]); output
/// dtype is `usize`, each element the position within `axis` of the sorted
/// element at that output position (an axis-local index, not a flat index).
///
/// Per line, the returned positions form a permutation of `0..n`; gathering
/// the input along `axis` with them reproduces [`OpSortAPI`]. Ordering, ties,
/// stability and complex direct-call behavior are exactly those documented on
/// [`OpSortAPI`]; ties and NaN-vs-NaN ties keep logical axis position ascending
/// even for negative-stride or broadcast inputs. The output has the same shape
/// as the input and layout `shape.new_contig(None, device.default_order())`
/// (offset 0); empty inputs return a zero-length `usize` buffer and launch
/// nothing. Direct CUDA/HIP calls follow the same host validation order and
/// error kinds as [`OpSortAPI`].
pub trait OpArgSortAPI<T, D>
where
    D: DimAPI,
    Self: DeviceAPI<T> + DeviceAPI<usize>,
{
    /// Argsort `a` along `axis` (already normalized, non-negative) into a
    /// fresh storage of `usize` indices; see the trait documentation for the
    /// ordering, layout and direct-call validation contract.
    fn argsort_axes(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        axis: usize,
        descending: bool,
        stable: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<usize>>::Raw>, usize, Self>, Layout<IxD>)>;
}

/// Sort/argsort with a user-supplied comparator (see [`OpReduceCustomAPI`] for
/// the closure-carrying precedent); `F: Fn(&T, &T) -> core::cmp::Ordering`.
///
/// These methods take a host closure, so CUDA/HIP device backends do not
/// implement this trait (the operations are compile-time absent there); the
/// CPU devices keep them as the escape hatch for complex or user-defined
/// orderings.
pub trait OpSortCustomAPI<T, D>
where
    D: DimAPI,
    Self: DeviceAPI<T> + DeviceAPI<usize>,
{
    /// Sort with a custom comparator.
    fn sort_axes_custom<F>(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        axis: usize,
        f: F,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<T>>::Raw>, T, Self>, Layout<IxD>)>
    where
        F: Fn(&T, &T) -> core::cmp::Ordering + Send + Sync;

    /// Argsort with a custom comparator; indices are positions within `axis`.
    fn argsort_axes_custom<F>(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        axis: usize,
        f: F,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<usize>>::Raw>, usize, Self>, Layout<IxD>)>
    where
        F: Fn(&T, &T) -> core::cmp::Ordering + Send + Sync;
}
