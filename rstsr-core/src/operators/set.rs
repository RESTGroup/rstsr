//! Set-operation operator traits: unique family and isin.

#![allow(clippy::type_complexity)]

use crate::prelude_dev::*;

/// Unique-family operations over the device default-order visit sequence.
///
/// # Contract
///
/// `unique_values` and `unique_all` are the two device kernels behind the public
/// [`unique_values`], [`unique_counts`],
/// [`unique_inverse`] and [`unique_all`]
/// tensor wrappers. The derived wrappers call `unique_all` at the tensor level, so
/// only the two kernels below exist.
///
/// ## Buffers, truncation and outputs
///
/// Caller-allocated raw output buffers have capacities of at least `n`, the input
/// element count, in the fixed order values, indices, inverse, counts (the
/// `unique_all` argument order is `values, indices, inverse, counts`; `unique_values`
/// has only `values`). The unique count `u` is data-dependent and returned. On success
/// a kernel MUST truncate every output raw Vec to the initialized prefix — values,
/// indices and counts to `u`, inverse to `n` — before returning; the tensor level
/// `assume_init`s the Vecs as-is. Outputs are flat in the device default-order visit
/// sequence: `values`, `indices` and `counts` have length `u` (counts aligned with
/// values), and `inverse` has length `n` in the same visit order; the tensor wrapper
/// reshapes `inverse` to the input shape.
///
/// `n == 0` (including zero-size shapes and empty views) is accepted: both kernels
/// truncate the outputs (inverse to `0`) and return `0` without reading data or
/// launching. `n == 1` runs the same pipeline as larger inputs.
///
/// ## Ordering, stability and special values
///
/// The ordering is dtype-defined for orderable scalar dtypes and visit-defined for
/// complex:
///
/// - **Orderable dtypes** (`bool`, the ten signed/unsigned integer types through 64 bits plus
///   CPU-only `i128`/`u128`, `f32`/`f64`, and `f16`/`bf16` on `DeviceCpuSerial` and CUDA/HIP)
///   return values in ascending `ExtSortCmp` order. Equal values are contiguous and appear once,
///   with ties resolved by first occurrence. NaNs are distinct entries sorted after all non-NaN
///   values (including `+inf`) in first-occurrence visit order, preserving their raw bit patterns.
///   `+0.0` and `-0.0` compare equal and merge into one shared zero slot keeping the first-seen raw
///   encoding. Integers and `bool` compare with ordinary ordering; `f32`/`f64` follow IEEE values
///   (subnormals by value, infinities at the ends). `f16`/`bf16` are promoted exactly to `f32` for
///   comparison; matching `DeviceCpuSerial`, values follow that order, while every other CPU device
///   (`DeviceFaer` and the CPU BLAS device crates) currently returns first-occurrence order for
///   half/bf16 (a pre-existing CPU divergence, not changed here). Half/bf16 coverage is device-only
///   (`entry_develop`; no shared-row half cells).
/// - **Complex dtypes** (`c32`/`c64`) do not have an ascending order: values follow
///   first-occurrence order over the visit sequence. Componentwise `+0`/`-0` compare equal and
///   merge, keeping the first-seen component bits; a NaN-bearing value (any NaN component) is
///   unequal to every value including itself, so each occurrence is a distinct unique entry, in
///   visit order.
///
/// For orderable dtypes the finite ascending sequence is value-defined (it does not
/// depend on the default order), while which signed-zero encoding is kept, the NaN
/// tail order, `indices` and NaN/complex `inverse` slots follow the visit sequence.
/// For complex dtypes the whole values sequence, `indices`, counts order and inverse
/// slots follow the visit sequence and can differ between [`RowMajor`] and
/// [`ColMajor`].
///
/// `indices[j]` is the flat visit position of the first occurrence of unique entry
/// `j`; `counts[j]` is its multiplicity; `inverse[t]` is the unique slot of visit
/// position `t` (so `values[inverse[t]]` reconstructs the visit value; the single
/// shared ±0 slot keeps the first-seen encoding for signed zeros, and NaN entries
/// keep their raw bits). Every slot `0..u` is used and `sum(counts) == n`.
///
/// ## Shapes, layouts and direct calls
///
/// Both kernels accept arbitrary valid layouts of any rank, including 0-D scalars,
/// empty shapes, transposed, negative-stride, nonzero-offset, stepped and stride-0
/// broadcast views; they read the input through its layout (gather into flat keys)
/// rather than requiring a contiguous input. Outputs are fresh caller-provided
/// buffers; no output may overlap the input or another output. The returned layouts
/// are the tensor layer's responsibility (flat `[u]` for values/indices/counts,
/// input shape with default-order contiguous strides for inverse, all offset 0).
/// CUDA/HIP direct calls accept huge-empty shapes such as `[usize::MAX, 2, 0]`
/// without multiplying dimensions; CPU direct calls and tensor construction keep
/// their representable checked-size behavior, and CPU direct traits add no new
/// validation.
///
/// ## Dtypes and compile-time absence
///
/// CUDA/HIP implement these kernels for the 17 `CudaSortCmp` types: `bool`, the ten
/// signed/unsigned integer types through 64 bits, `f32`/`f64`, `f16`/`bf16`, and
/// `Complex<f32>`/`Complex<f64>` (including their aliases). `i128`/`u128` and
/// custom `PartialEq` types have no CUDA/HIP impl and are compile-time absent;
/// there is no runtime fallback. CPU devices cover their existing dtype set,
/// including `i128`/`u128` and custom `PartialEq` types.
///
/// ## CUDA/HIP implementation route and costs
///
/// Both backends share the same source. For `n > 0`:
///
/// 1. Gather the logical visit order into a flat `[n]` key buffer with the shared copy helper.
/// 2. Stable argsort the keys with F25's public `OpArgSortAPI::argsort_axes`; the pair order
///    `(value, visit_position)` puts equal orderable groups contiguous and orders ties by first
///    occurrence.
/// 3. Run dedicated flags/totals and compaction-scan kernels on a fixed grid (`grid <= 256`), then
///    read back only the `grid + 1` offsets words (`8 * (grid + 1)` bytes, at most 2056 bytes,
///    independent of `u`) with one blocking host synchronization on the execution stream.
/// 4. Validate `1 <= u <= n`. Orderable inputs preload the emit kernel and write outputs directly.
///    Complex inputs run a prepass writing only the `O(u)` first-occurrence visit positions, run a
///    second F25 argsort on those positions, record `rank[old] = new` by reusing the `first_pos`
///    buffer, release the second-argsort order, preload the final emit, and only then record output
///    guards; the direct final emit writes values/indices/counts at their final first-occurrence
///    slots and writes the `O(n)` inverse directly in final slots (no pre-guard inverse write or
///    remap pass).
///
/// The readback is bounded and constant-size and never output-sized, but the call is
/// **not** zero-sync or zero-transfer. `n == 0` performs no readback, sync, guard or launch. The
/// blocking sync covers the gather/argsort/flag/scan prefix only; the final direct-emit tail may
/// still be in flight on return, so direct callers must
/// synchronize the output stream before reading, and wrapper callers must synchronize
/// before host reads. There is no host fallback and no host-computed unique result.
///
/// Scratch is `O(n)` for the key buffer and flags plus the shared F25 argsort
/// permutation and, for `n > 512`, the F25 long tier's `2n` keys and `2n` `u64`
/// positions; compaction uses `O(grid)` offset bytes. Complex adds only `O(u)`
/// prepass/second-argsort scratch (`first_pos` reused as `rank` plus the released
/// second-argsort order; no `values_sorted`/`counts_sorted`) and writes the `O(n)`
/// inverse output directly once; there is no complex `O(n)` scratch. All device buffer
/// allocations, kernel loads, the complex prepass, second argsort and rank build
/// occur before output guards; the scan scratch and `rank` are allocated before
/// guards and released stream-ordered after the final emit. Outputs are `O(u)` for
/// values/indices/counts and `O(n)` for inverse; the derived `unique_counts` /
/// `unique_inverse` wrappers call `unique_all` and allocate all four output buffers
/// transiently. Orderable inputs use 5 device launches and complex inputs use 8 for
/// both `unique_values` and `unique_all` (complex `unique_values` adds one launch
/// over the former 7-launch route; complex `unique_all` keeps its former 8-launch
/// count), with the same single readback and no added host sync. No zero-allocation
/// claim is made. The F25 long tier (`n > 512`) uses
/// one block per line (one line here) and is correctness-first; no throughput is
/// promised. Kernels use no atomics, CUB/Thrust/hipCUB, dynamic shared memory, PTX,
/// cooperative groups or host fallback; the fixed-grid compaction/prefix helper
/// uses static shared memory and warp shuffles.
///
/// ## Direct-call validation, errors and postconditions (CUDA/HIP)
///
/// Direct calls validate on the host before any scratch allocation, launch or output
/// write, in this order:
///
/// 1. shape/stride structure and checked size (`n = 0` on any zero dim; otherwise the product must
///    fit `isize::MAX`) — `InvalidLayout`;
/// 2. for `n > 0`, stride overlap/non-representable extents — `InvalidLayout` (stride-0 broadcasts
///    are accepted);
/// 3. input offset `> buffer length` — `InvalidLayout`, also for empty inputs;
/// 4. `n == 0`: truncate outputs to zero and return `0`;
/// 5. for `n > 0`, output capacities in the fixed order values, indices, inverse, counts must each
///    be `>= n` — `InvalidLayout`, naming the buffer;
/// 6. input address bounds: a negative minimum is `ValueOutOfRange`; an extent outside `isize` or
///    an upper bound beyond the buffer is `InvalidLayout`.
///
/// Error kinds follow the shared device convention: structural, offset, capacity and
/// address-bound failures are `InvalidLayout`; a nonempty negative minimum is
/// `ValueOutOfRange`; buffer/allocation failures are `MemoryError`; a readback count
/// outside `1..=n` or a readback word-count mismatch is `DeviceError`; driver, launch
/// and readback failures map through the existing device error mapping (no new
/// variant). No unique validation path panics or returns `UnImplemented`, `AxisError`
/// or `InvalidValue`. Precedence is the order above: offset errors win over capacity
/// shortfalls, capacities win over input address bounds, and `n == 0` returns before
/// capacity/bounds checks so zero-length outputs never fail a capacity check; a
/// huge-empty shape within the buffer and offset passes.
///
/// Backend-originated messages are prefixed `"{backend} unique: ..."`, for example
/// `"{backend} unique: output values buffer length {got} is smaller than input size {n}"`,
/// `"{backend} unique: device returned unique count {u} for nonempty input of size {n}"`
/// and `"{backend} unique: readback returned {got} offsets, expected {expected}"`; the
/// shared `ValueOutOfRange` negative-minimum pattern and shared stride-overlap messages
/// keep their unprefixed shapes. Host validation errors, readback failures, an
/// invalid readback `u`, and any allocation, kernel-load, complex
/// prepass/second-argsort/rank or other failure before output guards are recorded
/// leave outputs unwritten, truncate nothing, and record no guards. Once an output
/// guard has been recorded (for `n > 0`, after readback/`u` validation and all
/// precomputation/kernel loading, immediately before the first output write), a
/// later failure — including the final emit launch, output-guard recording or output
/// ordering — may leave outputs unwritten or partially written, may already have
/// recorded guards, and does not truncate outputs; direct callers must treat output
/// contents as unspecified on any error after readback. Wrapper callers receive an
/// error and no returned outputs. Direct callers must supply non-aliasing buffers
/// and synchronize the output stream before reading.
///
/// Input ordering is helper-owned (the gather orders a nonempty input); output
/// ordering and guards are recorded only for `n > 0`, after the readback, `u`
/// validation and complex precompute/kernel preload, immediately before the final
/// write. A pending producer on an input stream delays the count readback; a pending
/// producer on a foreign output stream does not block the call and only delays that
/// output stream when the caller later reads or synchronizes it. Wrapper outputs and
/// scratch are allocated on the execution stream; direct outputs are caller-owned and
/// may live on another stream. Scratch is no longer held by the call after enqueue;
/// on HIP, shared argsort scratch and metadata may remain in the execution stream's
/// temporary cache, while the pre-guard-allocated final-source scratch is released only
/// after the final emit is enqueued. With `alloc_trace`, a returned wrapper call leaves
/// only its output buffers live (1 for `unique_values`, 2 for `unique_counts` /
/// `unique_inverse`, 4 for `unique_all`, including empty inputs) and an error leaves
/// the baseline live count.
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
/// enqueue. Their logical lifetime ends when the call returns; on HIP, transient
/// scratch (including the gather/sorted buffers, long-sort scratch and metadata)
/// may remain in the execution stream's temporary cache. With `alloc_trace`, a
/// returned call (including an empty output) leaves one live buffer (the output),
/// and an error leaves zero.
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
/// Transient buffers stay alive through enqueue; on HIP, transient scratch may
/// remain in the execution stream's temporary cache after return. Inputs remain
/// caller-owned. First-use kernel compilation and cache lookup are host-side
/// work, not a device synchronization.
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
/// buffer or host staging is used; HIP may retain the transient scratch in the
/// execution stream's temporary cache. This is a correctness-first route with no
/// throughput, speedup or optimality claim.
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
