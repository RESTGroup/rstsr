//! Searchsorted and nonzero operator traits, with the searchsorted argument types.

#![allow(clippy::type_complexity)]

use crate::prelude_dev::*;

/// Insertion side for [`searchsorted`], defined under the total order of
/// [`ExtSortCmp`]: `'left'` gives the first insertion point (`x1[i-1] < v <=
/// x1[i]`), `'right'` gives the last (`x1[i-1] <= v < x1[i]`). Values equal
/// under [`ExtSortCmp`] (including `-0.0` and `0.0`) compare equal; for real
/// floats all NaN values compare equal and order after every non-NaN value,
/// while for complex values every NaN-bearing value orders after every finite
/// value (see [`OpSearchSortedAPI`] for the full order). Returned positions
/// lie in `0..=n1`; `x2` may be unsorted and need not be monotone. `From<bool>`
/// maps `false` to `'left'` and `true` to `'right'` (a Rust-side convenience;
/// NumPy does not accept booleans for `side`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchSide {
    /// First insertion point.
    Left,
    /// Last insertion point.
    Right,
}

impl From<SearchSide> for bool {
    fn from(value: SearchSide) -> Self {
        matches!(value, SearchSide::Right)
    }
}

/// Searchsorted arguments: side and optional sorter permutation.
///
/// The accepted spellings are enumerated on [`searchsorted`], which owns the
/// call-form contract; this type owns the fields, their defaults, and the sorter
/// semantics. An invalid side string is `InvalidValue`; the conversion does not
/// inspect the sorter.
///
/// `sorter` must be a permutation of `0..x1.size()` that sorts `x1` ascending
/// under [`ExtSortCmp`]; returned positions then index the permuted sequence
/// `x1[sorter[j]]` (NumPy-parity `sorter`). The public wrappers validate only
/// its length and entry range (`InvalidValue`), never uniqueness, permutation
/// or sortedness; in-range duplicates are accepted but outside the
/// precondition and yield unspecified results. On CUDA/HIP a nonempty sorter is
/// copied to a device buffer with one blocking upload/sync on the execution
/// stream before the launch; there is no device-tensor sorter in this API, and
/// the CPU devices read the host slice directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchSortedArgs {
    /// Insertion side; default [`SearchSide::Left`].
    pub side: SearchSide,
    /// Permutation of `x1` that sorts it ascending (NumPy-parity `sorter`).
    pub sorter: Option<Vec<usize>>,
}

impl Default for SearchSortedArgs {
    fn default() -> Self {
        Self { side: SearchSide::Left, sorter: None }
    }
}

impl From<()> for SearchSortedArgs {
    fn from(_: ()) -> Self {
        Self::default()
    }
}

impl From<Option<()>> for SearchSortedArgs {
    /// `None` is equivalent to `()`: both request the default arguments.
    fn from(_: Option<()>) -> Self {
        Self::default()
    }
}

impl From<SearchSide> for SearchSortedArgs {
    fn from(side: SearchSide) -> Self {
        Self { side, ..Self::default() }
    }
}

impl core::str::FromStr for SearchSortedArgs {
    type Err = Error;

    /// String form of the side (`"left"` / `"right"`), sorter unset.
    fn from_str(side: &str) -> Result<Self> {
        Self::try_from(side)
    }
}

impl TryFrom<&str> for SearchSortedArgs {
    type Error = Error;

    fn try_from(side: &str) -> Result<Self> {
        Ok(Self { side: side.try_into()?, ..Self::default() })
    }
}

impl TryFrom<String> for SearchSortedArgs {
    type Error = Error;

    fn try_from(side: String) -> Result<Self> {
        Self::try_from(side.as_str())
    }
}

impl TryFrom<&String> for SearchSortedArgs {
    type Error = Error;

    fn try_from(side: &String) -> Result<Self> {
        Self::try_from(side.as_str())
    }
}

impl<T: Into<usize>> TryFrom<Vec<T>> for SearchSortedArgs {
    type Error = Error;

    fn try_from(sorter: Vec<T>) -> Result<Self> {
        Ok(Self { sorter: Some(sorter.into_iter().map(|v| v.into()).collect()), ..Self::default() })
    }
}

impl<T: Into<usize> + Clone> TryFrom<&Vec<T>> for SearchSortedArgs {
    type Error = Error;

    fn try_from(sorter: &Vec<T>) -> Result<Self> {
        Vec::clone(sorter).try_into()
    }
}

impl TryFrom<(SearchSide, Vec<usize>)> for SearchSortedArgs {
    type Error = Error;

    fn try_from((side, sorter): (SearchSide, Vec<usize>)) -> Result<Self> {
        Ok(Self { side, sorter: Some(sorter) })
    }
}

impl TryFrom<(&str, Vec<usize>)> for SearchSortedArgs {
    type Error = Error;

    fn try_from((side, sorter): (&str, Vec<usize>)) -> Result<Self> {
        Ok(Self { side: side.try_into()?, sorter: Some(sorter) })
    }
}

impl TryFrom<&str> for SearchSide {
    type Error = Error;

    fn try_from(side: &str) -> Result<Self> {
        match side {
            "left" => Ok(SearchSide::Left),
            "right" => Ok(SearchSide::Right),
            other => rstsr_raise!(InvalidValue, "searchsorted side must be 'left' or 'right', got {:?}.", other),
        }
    }
}

impl core::str::FromStr for SearchSide {
    type Err = Error;

    /// Parse `"left"` or `"right"`.
    fn from_str(side: &str) -> Result<Self> {
        Self::try_from(side)
    }
}

impl From<bool> for SearchSide {
    /// Rust-side ergonomics: `false` = 'left', `true` = 'right'
    /// (mirrors the C-level convention of some libraries; NumPy itself does
    /// not accept booleans for `side`).
    fn from(value: bool) -> Self {
        if value {
            SearchSide::Right
        } else {
            SearchSide::Left
        }
    }
}

/// Binary search of sorted 1-D `x1` for each value of `x2` (any shape).
///
/// # Contract
///
/// `l1` is a rank-1 `Layout<IxD>` describing `x1` (`shape = [n1]`, arbitrary
/// positive, negative, stepped or zero strides and any offset); `l2` is a
/// `Layout<D2>` describing `x2` for any `D2` (including 0-D, fixed `Ix0`/`Ix1`/
/// `Ix2` and `IxD`), with any valid strides (transposed, negative, stepped,
/// offset, stride-0 broadcast) and any shape. `x1` and `x2` are read-only, may
/// alias each other, and are never modified. No input materialization or copy
/// is performed: the kernels read
/// the supplied layouts directly (x1 through its scalar offset/stride, x2
/// through an uploaded small metadata pack for nonempty rank > 0).
///
/// Comparisons use [`ExtSortCmp`] (`side_right = false` is `'left'`, `true` is
/// `'right'`): `'left'` returns the first index `i` with `x1[i] >= v`,
/// `'right'` the first index with `x1[i] > v`. `x1` must be sorted ascending
/// under that order; **sortedness is not validated**, and unsorted `x1` yields
/// unspecified positions. `x2` need not be sorted. All real NaN values compare
/// equal and order after every non-NaN value; complex values order every finite value
/// before every NaN-bearing value and compare NaN-bearing values part-wise
/// lexicographically with a NaN component after a finite component; `-0.0` and
/// `0.0` compare equal. NaN payloads and signs, signed zeros and subnormals are
/// only compared, never copied or canonicalized; the output is positions, so
/// no value-bit preservation is claimed or needed.
///
/// With `sorter`, the searched sequence is `x1[sorter[j]]` (`x1_permuted[j] =
/// x1[sorter[j]]`) and positions index that permuted sequence, matching NumPy.
/// Only the host slice's length (`== n1`) and entry range (`< n1`) are
/// validated, before the empty-output early return; there is no uniqueness,
/// permutation or sortedness check. In-range duplicates are accepted and lie
/// outside the permutation precondition. The sorter is host data: CUDA/HIP
/// upload it to a device buffer (a blocking upload/sync on the execution
/// stream, released after the launch) rather than accepting a device sorter;
/// the CPU devices read the slice directly.
///
/// # Output
///
/// The result is a fresh storage of `usize` positions with shape equal to
/// `x2`'s shape and layout `shape.new_contig(None, device.default_order())`,
/// offset 0, independent of `x2`'s strides/offset. A 0-D `x2` gives a 0-D
/// output with an empty stride. An empty output (including a huge-empty shape
/// such as `[usize::MAX, 2, 0]` or `[1usize << 63, 0]`, accepted structurally
/// without multiplying dimensions or inspecting its bounds) returns one
/// zero-length storage and that layout; no metadata, sorter upload, guards or
/// launch are performed. Every output element of a nonempty call is written
/// exactly once.
///
/// # Direct-call validation and errors (CUDA/HIP)
///
/// The public wrappers validate args, same device, sorter length/range and
/// `x1` rank before this call. CUDA/HIP direct calls additionally validate on
/// the host, before allocation/upload/launch:
///
/// 1. `x1` rank 1 (`searchsorted requires a one-dimensional x1.`, shared `InvalidLayout`) and `l1`
///    shape/stride length equality; checked shape size (`InvalidLayout`, no unchecked product; zero
///    dims make it empty).
/// 2. `l2` shape/stride length equality and checked shape size; zero-dim scan.
/// 3. Offsets `> buffer.len()` for `x1` then `x2` (`InvalidLayout`, always, including empty
///    layouts).
/// 4. Sorter length and range (`InvalidValue`, wrapper texts), before the empty-output early
///    return.
/// 5. Empty output: return the zero-length output (skips nonempty-input overlap/extent/bounds
///    checks).
/// 6. For nonempty output: `x1` overlap/extents/bounds when `n1 > 0` (skipped when `x1` is empty),
///    then `x2` overlap/extents/bounds. Overlapping nonzero strides are rejected by shared
///    `check_strides(true)` (stride-0 broadcast is accepted); checked `i128` address ranges reject
///    a negative minimum (`ValueOutOfRange`, shared pattern), an extent outside `isize`, and an
///    upper bound above `buffer.len()` (`InvalidLayout`). A 0-D `x2` at `offset == len` is rejected
///    by its `[offset, offset+1)` range.
/// 7. Plan/grid bounds and output allocation.
///
/// Backend-originated messages are prefixed `"{backend} searchsorted: ..."`;
/// the rank message, sorter messages, shared `check_strides` message and
/// shared `ValueOutOfRange` pattern remain unprefixed. The CPU device traits
/// keep the shared kernel's lenient direct-call behavior (they do not perform
/// these strict host checks), while public wrappers remain uniform. Safe
/// buffers/layouts remain the caller's precondition in every case.
///
/// # Costs (CUDA/HIP, no performance claims)
///
/// One launch with `BLOCK = 256` threads, `grid = min(ceil(n2 / BLOCK), 4096)`
/// and a grid-stride loop; one thread per output, `O(n2 log n1)` comparisons,
/// no shared memory/atomics/CUB/Thrust/PTX and no host fallback. Nonempty
/// calls allocate one zero-length-or-`n2` output buffer on the execution
/// stream, a transient host-sorter upload when a nonempty `sorter` is
/// supplied, and a transient `16 * (rank + 1)`-byte `LayoutPack` metadata upload only for
/// nonempty `x2` of rank > 0; neither is held by the call after enqueue. On HIP, the
/// metadata may remain in the execution stream's temporary cache, while the sorter
/// upload is released stream-ordered. `alloc_trace` sees a net live-buffer delta of 1
/// after a returned success or
/// empty call (the output) and 0 after a validation error. Foreign-stream
/// inputs are ordered before the launch, and output ownership is recorded on
/// the execution stream; with a host sorter the upload synchronizes the
/// execution stream before guards are recorded (the call still returns before
/// a foreign producer is released). The public `searchsorted` call returns
/// after enqueue and issues no host readback; only the sorter upload and
/// metadata copy occur on the host side.
///
/// # Dtypes
///
/// `V = T` only; there is no mixed-dtype or promotion impl. CUDA/HIP implement
/// `T: CudaSortCmp` (17 types: `bool`, ten integers through 64 bits,
/// `f32`/`f64`, `f16`/`bf16`, `Complex<f32>`/`Complex<f64>`); `i128`/`u128` and
/// custom types are compile-time absent there. The CPU devices support the
/// `ExtSortCmp` set including `i128`/`u128` (and half/bf16 with the core
/// `half` feature, default-enabled). Unlike the public `sort`/`argsort`
/// wrappers, which decline complex, `searchsorted` accepts complex.
pub trait OpSearchSortedAPI<T, V, D2>
where
    D2: DimAPI,
    Self: DeviceAPI<T> + DeviceAPI<V> + DeviceAPI<usize>,
{
    /// Search sorted 1-D `x1` for each element of `x2`; see the trait
    /// documentation for the layout, sorter, validation, output and cost
    /// contract. `side_right = false` is `'left'`, `true` is `'right'`.
    fn searchsorted(
        &self,
        x1: &<Self as DeviceRawAPI<T>>::Raw,
        l1: &Layout<IxD>,
        x2: &<Self as DeviceRawAPI<V>>::Raw,
        l2: &Layout<D2>,
        side_right: bool,
        sorter: Option<&[usize]>,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<usize>>::Raw>, usize, Self>, Layout<IxD>)>;
}

/// Nonzero: two-pass count + coordinate fill in the device default order. The
/// output buffers are allocated at the tensor level, one per dimension
/// (capacity = the count from [`Self::nonzero_count`]); the element test
/// (`!= 0`) is carried by the device impl's own `T` bounds.
pub trait OpNonzeroAPI<T, D>
where
    D: DimAPI,
    Self: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<usize>>,
{
    /// Count the nonzero elements in device default order.
    fn nonzero_count(&self, a: &<Self as DeviceRawAPI<T>>::Raw, la: &Layout<D>) -> Result<usize>;

    /// Fill the coordinates of every nonzero element into `out` (one buffer
    /// per dimension, capacity = the count from [`Self::nonzero_count`]), in
    /// device default order.
    fn nonzero_fill(
        &self,
        out: &mut [&mut <Self as DeviceRawAPI<MaybeUninit<usize>>>::Raw],
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
    ) -> Result<()>;
}
