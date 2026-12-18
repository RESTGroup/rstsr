//! Set-operation operator traits: unique family and isin.

#![allow(clippy::type_complexity)]

use crate::prelude_dev::*;

/// Unique-family operations over the device default-order visit sequence.
///
/// Output storages are caller-allocated with the INPUT's element count `n`
/// (the unique count is data-dependent and returned); the device impl MUST
/// truncate every output raw Vec to its initialized prefix (values/indices/
/// counts to the returned `u`, inverse to the input element count) before
/// returning — the tensor level `assume_init`s the Vecs as-is.
/// `unique_counts`/`unique_inverse` derive from `unique_all` at the tensor
/// level, so only the two kernels below exist.
pub trait OpUniqueAPI<T, D>
where
    D: DimAPI,
    Self: DeviceAPI<T> + DeviceRawAPI<MaybeUninit<T>> + DeviceRawAPI<MaybeUninit<usize>>,
{
    /// Unique values only. Writes up to `n` values into `values`; returns
    /// the unique count.
    fn unique_values(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        values: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
    ) -> Result<usize>;

    /// Unique values + first-occurrence flat indices in the device default-order
    /// visit sequence (length `u`), inverse indices (length `n`, one per input
    /// element in the same visit sequence), and counts (length `u`). Returns the
    /// unique count.
    #[allow(clippy::type_complexity)]
    fn unique_all(
        &self,
        a: &<Self as DeviceRawAPI<T>>::Raw,
        la: &Layout<D>,
        values: &mut <Self as DeviceRawAPI<MaybeUninit<T>>>::Raw,
        indices: &mut <Self as DeviceRawAPI<MaybeUninit<usize>>>::Raw,
        inverse: &mut <Self as DeviceRawAPI<MaybeUninit<usize>>>::Raw,
        counts: &mut <Self as DeviceRawAPI<MaybeUninit<usize>>>::Raw,
    ) -> Result<usize>;
}

/// Element membership of `x1` in `x2` at the device level (public API:
/// [`isin`]).
///
/// # Contract
///
/// The trait is generic over `D1`, the rank type of `x1`'s layout `l1`; `l2` is
/// a `Layout<IxD>` describing `x2`, and the returned output layout is also
/// `Layout<IxD>`. `x1` and `x2` share the same element type `T` and backend, are
/// read-only, and may alias each other. `x1` may have any rank and shape
/// (including 0-D and empty shapes), as may `x2`; the operands are never
/// broadcast against each other, and `x2` is treated as a membership set of any
/// shape or rank. There is no output-buffer argument: the device allocates a
/// fresh `bool` output and returns `(storage, layout)`. The returned layout is
/// `x1.shape().new_contig(None, self.default_order())` with offset 0
/// (C-contiguous under `RowMajor`, F-contiguous under `ColMajor`), independent
/// of the input strides/offset and never aliasing an input. A 0-D `x1` gives a
/// 0-D output; an empty `x1` gives an empty output with `x1`'s shape, zero
/// strides and a zero-length buffer. CUDA/HIP direct calls accept huge-empty
/// shapes such as `[usize::MAX, 2, 0]` without multiplying dimensions; CPU
/// direct calls and tensor construction require a representable checked size.
///
/// `invert` is a required positional flag: membership is computed by value
/// equality and the final boolean is complemented once when `invert` is `true`.
/// Value equality matches the public [`isin`] contract and the CPU devices:
/// `bool` and integer types compare with `==`; `f32`/`f64` compare with IEEE
/// `==` (`±0` equal, same-sign infinities equal, subnormals by value, NaN never a
/// member); `f16`/`bf16` are promoted exactly to `f32` and compared there
/// (measured subnormal/NaN behavior, no portable flush-to-zero guarantee);
/// complex values compare componentwise, and a NaN-bearing value (any NaN
/// component) is never a member. A NaN key is handled before the membership
/// search, so it is never reported as a member even when `x2` contains NaN;
/// `invert` flips that result as usual. Duplicate and unsorted `x2` entries do
/// not change the result. No NaN payload, signaling or signed-zero encoding is
/// promised, and there is no `equal_nan` option.
///
/// # Output and ownership
///
/// The returned storage is one fresh `bool` buffer owned by the caller; inputs
/// remain caller-owned and are never modified, and the output never aliases an
/// input. The output is laid out contiguously in the device default order;
/// logical output values are identical under both default orders. On CUDA/HIP,
/// output ownership is recorded on the execution stream, and the transient
/// gather/sort buffers, layout metadata and guard events stay alive through
/// enqueue; transient buffers are released in stream order before the call
/// returns. With `alloc_trace`, a returned call (including an empty output)
/// leaves one live buffer (the output), and an error leaves zero.
///
/// # Direct-call validation and errors (CUDA/HIP)
///
/// The public wrappers check only that both operands are on the same device
/// (`DeviceMismatch`) and perform no layout or shape validation; valid tensor
/// views satisfy the direct-call preconditions. CUDA/HIP direct calls validate on
/// the host, before any allocation or launch, in this order:
///
/// 1. `l1.to_dim::<IxD>()` (the wrapper erases `x2`'s rank; for supported `D1` this conversion is
///    infallible).
/// 2. `x1` structural shape/stride checks with the `isin x1` label: matching lengths
///    (`InvalidLayout`; shape length is compared first), a zero-dimension scan (any zero dimension
///    makes `x1` empty without multiplying, accepting huge-empty shapes), else a checked shape
///    product that must fit `isize::MAX` (`InvalidLayout`).
/// 3. `x2` structural checks with the same rules and the `isin x2` label.
/// 4. Input offsets, `x1` then `x2`: `offset > buffer.len()` is `InvalidLayout`. `offset ==
///    buffer.len()` is accepted at this step; it is valid for empty inputs and for the empty-output
///    skip, but a readable nonempty input (for example a 0-D input at `offset == len`) is rejected
///    later by the bounds step.
/// 5. If `x1` is empty (`n1 == 0`), allocate the zero-length output and return immediately,
///    skipping stride-overlap, extent and bounds checks for both operands (no data is read).
/// 6. For nonempty `x1`, validate `x1` even when `x2` is empty: overlapping nonzero strides are
///    rejected (`InvalidLayout`, shared message; stride-0 broadcasts and alias inputs are
///    accepted), then the checked `i128` address range rejects an extent overflow or range outside
///    `isize` (`InvalidLayout`), a negative minimum address (`ValueOutOfRange`, shared pattern),
///    and addresses above `buffer.len()` (`InvalidLayout`).
/// 7. Validate `x2`'s stride overlap and address range only when `x2` is nonempty (`n2 > 0`), with
///    the same checks and the `isin x2` labels; an empty `x2` skips them and is never read.
/// 8. Plan the launch and allocate the output; the defensive output-layout size check for nonempty
///    outputs is `InvalidLayout`. Checked buffer byte-size overflow and out-of-memory map to
///    `MemoryError`; other driver allocation failures map to the backend's error.
///
/// Malformed layouts return `Err` rather than panicking. Backend-originated
/// messages carry the `"{backend} isin x1: ..."` or `"{backend} isin x2: ..."`
/// prefix (`backend` is `cuda` or `hip`):
///
/// - shape/stride length mismatch: `shape and stride lengths differ ({A} vs {B})`;
/// - shape product overflow: `shape size overflows isize (shape [...])`;
/// - offset above the buffer: `input offset {offset} exceeds buffer length {len}`;
/// - address extent overflow: `address extent overflows`;
/// - address range outside `isize`: `input layout address range [{min}, {max}] does not fit isize`;
/// - address above the buffer: `input layout addresses up to {upper}, buffer length {len}`.
///
/// The stride-overlap rejection uses the shared unprefixed `InvalidLayout`
/// message, a negative minimum address uses the shared unprefixed
/// `ValueOutOfRange` pattern, and the defensive output check reads
/// `"{backend} isin: output layout size {size} does not match input size {n1}"`.
/// A valid layout with an enormous logical size (for example a huge stride-0
/// broadcast `x2`) can still fail at allocation when the gather/sorted scratch
/// cannot be allocated: checked byte-size overflow and out-of-memory map to
/// `MemoryError`, while other driver allocation failures may surface as
/// `DeviceError`. These strict checks are direct-call requirements
/// on CUDA/HIP only: the CPU direct traits keep their lenient behavior (they do
/// not perform these host checks), and safe buffers/layouts remain the caller's
/// precondition on every backend.
///
/// # Streams and read set
///
/// Allocations and launches are issued on the execution stream, output ownership
/// is recorded, and foreign-stream inputs are ordered only when they are actually
/// read: with `n1 = x1.size()` and `m = x2.size()`, `x2` is read iff
/// `n1 > 0 && m > 0`, and `x1` is read iff `n1 > 0 && m > 0` (an empty `x2`
/// makes the kernel write the constant `invert` without reading `x1`; an empty
/// `x1` launches nothing and reads neither operand). The CUDA/HIP path performs
/// no blocking host-device transfer, no host synchronization and no host
/// readback: only small layout metadata is uploaded asynchronously (the `x1`
/// layout pack of `16 * (rank1 + 1)` bytes when both operands are nonempty and
/// `x1` has rank greater than zero, plus any transient gather metadata).
/// Transient buffers stay alive through enqueue and are released in stream
/// order; inputs remain caller-owned. First-use kernel compilation and cache
/// lookup are host-side work, not a device synchronization.
///
/// # Route and accepted costs (CUDA/HIP)
///
/// For nonempty `x1` and `x2`, the device gathers `x2` in the device default
/// order into a flat buffer, sorts it by value through the shared device sort
/// path ([`OpSortAPI`]; skipped when `m == 1`), and locates each `x1` element by
/// binary search using the lower-bound primitive shared with [`searchsorted`],
/// with a NaN-key guard before the search and a comparator-equality test for
/// membership. `x2` is not deduplicated. No hash table, CUB/Thrust, host
/// fallback or host readback is used. Launch counts are 0 for `n1 == 0`, 1 for
/// `n1 > 0` and `m == 0`, 2 for nonempty `x1` with `m == 1`, and 3 for nonempty
/// `x1` with `m > 1`. The membership kernel uses 256-thread blocks with
/// `grid = min(ceil(n1 / 256), 4096)` and a grid-stride loop, so all `n1` are
/// covered without a grid-overflow refusal, subject to layout validation and
/// allocation limits.
///
/// Work is `O(m)` gather, `O(m log^2 m)` sort comparisons and `O(n1 log m)`
/// membership comparisons. Scratch is `O(m)` for the gathered and sorted `x2`
/// buffers, plus the sort's own long-tier transient scratch (`2m` values and `2m`
/// `u64` positions when that tier applies), plus the asynchronous `x1` layout
/// pack and transient gather metadata; the output is one fresh buffer. No dedupe
/// buffer, persistent cache or host staging is used. This is a correctness-first
/// route with no throughput, speedup or optimality claim.
///
/// # Dtypes
///
/// `T` is the only value type: `x1` and `x2` share the same element type and
/// backend, with no mixed-dtype or promotion impl and no new marker trait or
/// public helper. CUDA/HIP implement this trait for the 17 `CudaSortCmp` types
/// (`bool`, ten integers through 64 bits, `f32`/`f64`, `f16`/`bf16`,
/// `Complex<f32>`/`Complex<f64>`), both publicly and directly; `i128`/`u128` and
/// user-defined types are compile-time absent there (no impl, not a runtime
/// `UnImplemented` error, and no host fallback). The CPU devices support their
/// wider `Clone + PartialEq` set, including `i128`/`u128` and user-defined types,
/// in their existing lenient direct-call form.
pub trait OpIsinAPI<T, D1>
where
    D1: DimAPI,
    Self: DeviceAPI<T> + DeviceAPI<bool>,
{
    /// Compute the element-wise membership of `x1` in `x2`; see the trait
    /// documentation for the operand, output, validation, stream and cost
    /// contract.
    fn isin(
        &self,
        x1: &<Self as DeviceRawAPI<T>>::Raw,
        l1: &Layout<D1>,
        x2: &<Self as DeviceRawAPI<T>>::Raw,
        l2: &Layout<IxD>,
        invert: bool,
    ) -> Result<(Storage<DataOwned<<Self as DeviceRawAPI<bool>>::Raw>, bool, Self>, Layout<IxD>)>;
}
