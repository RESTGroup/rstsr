//! Array indexing (fancy indexing) by integer arrays and boolean masks.
//!
//! Contrary to basic slicing ([`slice`](crate::tensor::indexing::slice())),
//! which only moves the layout, array indexing gathers elements and therefore
//! returns an owned tensor (or a view, when no array indexer is actually
//! involved; see [`array_index`]).

use crate::prelude_dev::*;

/// The rejection for the one boolean indexer that array indexing does not
/// lower: a zero-dimensional boolean. NumPy lets it add a `{0, 1}`-sized block
/// without consuming an axis, which the index-array lowering cannot express.
fn bool_scalar_declined<X>() -> Result<X> {
    rstsr_raise!(
        UnImplemented,
        "a zero-dimensional boolean index is not supported by array_index; use a 1-D mask, mask_select or bool_select instead."
    )
}

/// One parsed index entry, describing what one group of the index does.
enum Entry<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<usize>,
{
    /// A slice on `axis`.
    Slice { axis: usize, slice: SliceI },
    /// An integer selection on `axis`, dropping it.
    Select { axis: usize, index: usize },
    /// A new axis (size-1 dimension).
    Insert,
    /// An integer array indexing `src_axis`, with the raw (unresolved) entries
    /// and the layout of its own shape.
    Array { src_axis: usize, raw: RawIndex<B>, layout: Layout<IxD> },
}

/// Raw (unresolved) entries of one index array, kept in the carrier they
/// arrived in until the broadcast shape is known.
enum RawIndex<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<usize>,
{
    /// Host-carried entries ([`ArrayIndexer::OneDimIndex`]).
    Host(Vec<isize>),
    /// Entries of an index tensor, still in device storage.
    Device(Tensor<isize, B, IxD>),
    /// Entries already resolved and kept in device storage: the coordinates a
    /// boolean mask selects along one axis (`nonzero`), non-negative and in
    /// bounds by construction.
    Coords(Tensor<usize, B, IxD>),
}

impl<B> RawIndex<B>
where
    B: DeviceAPI<isize> + DeviceAPI<usize>,
{
    /// Resolve negative entries and check the bounds of every entry, appending
    /// the resolved values to `resolved` in the order `layout` is traversed.
    ///
    /// Entries of an index tensor are read element by element through the
    /// device storage (never through a host slice of the raw buffer), visited
    /// in `order` — the device default order, the same order the caller stores
    /// the resolved values in.
    fn resolve_into(
        &self,
        src_axis: usize,
        layout: &Layout<IxD>,
        axis_size: usize,
        order: FlagOrder,
        resolved: &mut Vec<usize>,
    ) -> Result<()> {
        let axis_size_isize = axis_size as isize;
        match self {
            Self::Host(values) => {
                resolved.reserve(values.len());
                for &value in values.iter() {
                    resolved.push(resolve_one_what(value, axis_size_isize, src_axis, "Array")?);
                }
            },
            Self::Device(index) => {
                resolved.reserve(index.size());
                resolve_entries_into(layout, order, axis_size, src_axis, "Array", resolved, |offset| {
                    index.storage().get_index(offset)
                })?;
            },
            Self::Coords(index) => {
                resolved.reserve(index.size());
                for (_, offset) in IndexedIterLayout::<IxD>::new(layout, order)? {
                    let value = index.storage().get_index(offset);
                    rstsr_pattern!(
                        value,
                        0..axis_size,
                        IndexError,
                        "Array index out of range along axis {}.",
                        src_axis
                    )?;
                    resolved.push(value);
                }
            },
        }
        Ok(())
    }
}

/// Resolve one raw index entry (negatives count from the back) and check it.
fn resolve_one_what(value: isize, axis_size: isize, src_axis: usize, what: &str) -> Result<usize> {
    let value = if value < 0 { value + axis_size } else { value };
    rstsr_pattern!(value, 0..axis_size, IndexError, "{} index out of range along axis {}.", what, src_axis)?;
    Ok(value as usize)
}

/// Resolve entries visited through `layout` in `order` (negative entries count
/// from the back) using an offset lookup, appending the resolved values to
/// `resolved`.
fn resolve_entries_into<F>(
    layout: &Layout<IxD>,
    order: FlagOrder,
    axis_size: usize,
    src_axis: usize,
    what: &str,
    resolved: &mut Vec<usize>,
    mut lookup: F,
) -> Result<()>
where
    F: FnMut(usize) -> isize,
{
    let axis_size = axis_size as isize;
    for (_, offset) in IndexedIterLayout::<IxD>::new(layout, order)? {
        let value = lookup(offset);
        resolved.push(resolve_one_what(value, axis_size, src_axis, what)?);
    }
    Ok(())
}

/// Resolve and bounds-check a host-visible index tensor in one read-back.
///
/// The whole base buffer is copied to the host once (a zero-size index layout
/// skips the copy), then logical entries are visited in `order`. The tensor
/// layer owns the stream-ordering responsibility for the read-back; see the
/// `take_along_axis`/`put_along_axis` docs.
pub(crate) fn resolve_host_index_buffer_into<R, B>(
    storage: &Storage<R, isize, B>,
    layout: &Layout<IxD>,
    order: FlagOrder,
    axis_size: usize,
    src_axis: usize,
    what: &str,
    resolved: &mut Vec<usize>,
) -> Result<()>
where
    B: DeviceToCpuAPI<isize>,
    R: DataAPI<Data = <B as DeviceRawAPI<isize>>::Raw>,
{
    if layout.size() == 0 {
        return Ok(());
    }
    let host = storage.to_cpu_vec()?;
    resolve_entries_into(layout, order, axis_size, src_axis, what, resolved, |offset| host[offset])
}

/// The parsed and resolved form of one array index, shared by the gather
/// ([`array_index`]) and the scatter ([`array_index_assign`]).
enum ResolvedArrayIndex<B>
where
    B: DeviceRawAPI<isize> + DeviceRawAPI<usize>,
{
    /// No array indexer: the index is basic slicing, described by the parsed
    /// [`Indexer`] list the caller views or writes through.
    Basic(Vec<Indexer>),
    /// An array index, resolved and ready for the device op.
    Array {
        /// Layout of the indexed tensor (gather source / scatter destination).
        la: Layout<IxD>,
        /// Layout of the non-indexed subspace (integer selections folded in).
        base_layout: Layout<IxD>,
        /// Position of the broadcast index dimensions in the output shape.
        consec: usize,
        /// Gather output shape (the broadcast dimensions inserted at `consec`).
        out_shape: Vec<usize>,
        /// One resolved index array per indexer.
        resolved: Vec<ResolvedBuffer<B>>,
    },
}

/// One resolved index array's device storage carrier: `(src_axis, layout,
/// storage)`.
type ResolvedBuffer<B> = (usize, Layout<IxD>, Storage<DataOwned<<B as DeviceRawAPI<usize>>::Raw>, usize, B>);

/// Parses, validates and resolves an array index. Shares all the machinery of
/// the gather and the scatter: indexer lowering, ellipsis and boolean
/// expansion, the placement rule, the subspace layout, the broadcast shape, and
/// the resolution of every entry into device storage.
#[allow(clippy::type_complexity)]
fn resolve_array_index<RA, T, B, D, I>(
    tensor: &TensorAny<RA, T, B, D>,
    indexer: I,
    order: FlagOrder,
) -> Result<ResolvedArrayIndex<B>>
where
    RA: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<isize>
        + DeviceAPI<bool>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + OpNonzeroAPI<bool, IxD>,
    I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
{
    let device = tensor.device().clone();
    let la = tensor.layout().to_dim::<IxD>()?;
    let ndim = la.ndim();

    let indexers = indexer.try_into().map_err(Into::into)?.indexers;

    // lower host carriers; a zero-dimensional integer tensor is a scalar index
    enum Lowered<B>
    where
        B: DeviceRawAPI<isize> + DeviceRawAPI<usize>,
    {
        Basic(Indexer),
        Array {
            raw: RawIndex<B>,
            layout: Layout<IxD>,
        },
        /// A boolean mask indexer: one 1-D index array per mask axis (its
        /// `nonzero` coordinates, each consuming one source axis), plus the
        /// mask's own axis sizes (`mask_shape`) for NumPy's exact-match check.
        /// It expands into as many `Array` entries once the ellipsis fill has
        /// decided the source axes.
        Mask {
            coords: Vec<RawIndex<B>>,
            mask_shape: Vec<usize>,
            layout: Layout<IxD>,
        },
        /// A zero-width ellipsis: it selects nothing, but still separates the
        /// advanced indexers around it (NumPy's placement rule).
        Noop,
    }

    let mut lowered: Vec<Lowered<B>> = Vec::with_capacity(indexers.len());
    for indexer in indexers {
        match indexer {
            ArrayIndexer::Basic(indexer) => lowered.push(Lowered::Basic(indexer)),
            ArrayIndexer::OneDimIndex(values) => {
                let layout = vec![values.len()].new_c_contig(None);
                lowered.push(Lowered::Array { raw: RawIndex::Host(values), layout });
            },
            ArrayIndexer::OneDimBool(values) => {
                let coords: Vec<isize> =
                    values.iter().enumerate().filter_map(|(i, &b)| b.then_some(i as isize)).collect();
                let layout = vec![coords.len()].new_c_contig(None);
                lowered.push(Lowered::Mask {
                    coords: vec![RawIndex::Host(coords)],
                    mask_shape: vec![values.len()],
                    layout,
                });
            },
            ArrayIndexer::ArrayBool(mask) => {
                rstsr_assert!(
                    device.same_device(mask.device()),
                    DeviceMismatch,
                    "array_index requires the index arrays on the same device as the tensor."
                )?;
                if mask.ndim() == 0 {
                    return bool_scalar_declined();
                }
                // the mask's coordinates (`nonzero`): one 1-D index array per
                // mask axis, visited in the device default order; `nonzero_f`
                // builds them with one shared layout
                let coords = crate::tensor::nonzero::nonzero_f(&mask)?;
                let layout = coords[0].layout().to_dim::<IxD>()?;
                lowered.push(Lowered::Mask {
                    coords: coords.into_iter().map(RawIndex::Coords).collect(),
                    mask_shape: mask.layout().shape().clone(),
                    layout,
                });
            },
            ArrayIndexer::ArrayIndex(index) => {
                rstsr_assert!(
                    device.same_device(index.device()),
                    DeviceMismatch,
                    "array_index requires the index arrays on the same device as the tensor."
                )?;
                if index.ndim() == 0 {
                    // a zero-dimensional integer array is an integer index
                    let value = index.storage().get_index(index.layout().offset());
                    lowered.push(Lowered::Basic(Indexer::Select(value)));
                    continue;
                }
                // the index array keeps its own (possibly strided) layout until
                // its entries are resolved below
                let layout = index.layout().to_dim::<IxD>()?;
                lowered.push(Lowered::Array { raw: RawIndex::Device(index), layout });
            },
        }
    }

    // expand ellipsis and validate the number of consumed axes
    let mut consumed = 0_usize;
    let mut n_ellipsis = 0_usize;
    for entry in &lowered {
        match entry {
            Lowered::Basic(Indexer::Insert) => {},
            Lowered::Basic(Indexer::Ellipsis) => n_ellipsis += 1,
            // a mask consumes one axis per mask axis
            Lowered::Mask { coords, .. } => consumed += coords.len(),
            _ => consumed += 1,
        }
    }
    rstsr_assert!(n_ellipsis <= 1, IndexError, "Only one ellipsis indexer is allowed in array indexing.")?;
    rstsr_assert!(
        consumed <= ndim,
        IndexError,
        "Too many indices for the tensor: the index consumes {} axes, but the tensor has only {}.",
        consumed,
        ndim
    )?;
    let n_fill = ndim - consumed;

    // without any array indexer, array indexing degenerates to basic slicing
    if !lowered.iter().any(|e| matches!(e, Lowered::Array { .. } | Lowered::Mask { .. })) {
        let mut basic: Vec<Indexer> = Vec::with_capacity(lowered.len());
        for entry in lowered {
            match entry {
                Lowered::Basic(indexer) => basic.push(indexer),
                Lowered::Array { .. } => unreachable!(),
                // `Lowered::Mask` was rejected by the predicate above
                Lowered::Mask { .. } => unreachable!(),
                Lowered::Noop => {},
            }
        }
        return Ok(ResolvedArrayIndex::Basic(basic));
    }

    // expand the ellipsis, and lower each boolean mask into one index array per
    // source axis it consumes; NumPy requires a mask axis to match the indexed
    // axis exactly (no broadcasting), which the ellipsis fill makes checkable
    let mut expanded: Vec<Lowered<B>> = Vec::with_capacity(lowered.len() + n_fill);
    let mut curr_axis = 0_usize;
    for entry in lowered {
        match entry {
            Lowered::Basic(Indexer::Ellipsis) => {
                if n_fill == 0 {
                    expanded.push(Lowered::Noop);
                } else {
                    for _ in 0..n_fill {
                        expanded.push(Lowered::Basic(Indexer::Slice(SliceI::new(None, None, None))));
                        curr_axis += 1;
                    }
                }
            },
            Lowered::Mask { coords, mask_shape, layout } => {
                for (j, coord) in coords.into_iter().enumerate() {
                    let axis_size = la.shape()[curr_axis + j];
                    rstsr_assert!(
                        mask_shape[j] == axis_size || mask_shape[j] == 0,
                        IndexError,
                        "boolean index did not match indexed array along axis {}; size of axis is {} but size of corresponding boolean axis is {}.",
                        curr_axis + j,
                        axis_size,
                        mask_shape[j]
                    )?;
                    expanded.push(Lowered::Array { raw: coord, layout: layout.clone() });
                }
                curr_axis += mask_shape.len();
            },
            other => {
                if !matches!(other, Lowered::Basic(Indexer::Insert) | Lowered::Noop) {
                    curr_axis += 1;
                }
                expanded.push(other);
            },
        }
    }
    if n_ellipsis == 0 {
        for _ in 0..n_fill {
            expanded.push(Lowered::Basic(Indexer::Slice(SliceI::new(None, None, None))));
        }
    }

    // walk the index: resolve entries, compute the placement of the broadcast
    // index dimensions (NumPy's rule: in place when the advanced indexers are
    // consecutive, at the front otherwise)
    let mut entries: Vec<Entry<B>> = Vec::with_capacity(expanded.len());
    let mut curr_axis = 0_usize;
    let mut result_dim = 0_usize;
    let mut consec = 0_usize;
    let mut consec_status = -1_i8;
    let mut fancy_ndim = 0_usize;
    for entry in expanded {
        let advanced = matches!(&entry, Lowered::Basic(Indexer::Select(_)) | Lowered::Array { .. });
        if advanced {
            if consec_status == -1 {
                consec = result_dim;
                consec_status = 0;
            } else if consec_status == 1 {
                consec_status = 2;
                consec = 0;
            }
        } else if consec_status == 0 {
            consec_status = 1;
        }
        match entry {
            Lowered::Basic(Indexer::Slice(slice)) => {
                entries.push(Entry::Slice { axis: curr_axis, slice });
                curr_axis += 1;
                result_dim += 1;
            },
            Lowered::Basic(Indexer::Select(index)) => {
                let axis_size = la.shape()[curr_axis];
                let index = if index < 0 { index + axis_size as isize } else { index };
                rstsr_pattern!(
                    index,
                    0..axis_size as isize,
                    IndexError,
                    "Integer index out of range along axis {}.",
                    curr_axis
                )?;
                entries.push(Entry::Select { axis: curr_axis, index: index as usize });
                curr_axis += 1;
            },
            Lowered::Basic(Indexer::Insert) => {
                entries.push(Entry::Insert);
                result_dim += 1;
            },
            // `Indexer` is `non_exhaustive`: every variant is handled above
            Lowered::Basic(_) => unreachable!(),
            // masks were expanded into `Array` entries above
            Lowered::Mask { .. } => unreachable!(),
            Lowered::Noop => {},
            Lowered::Array { raw, layout } => {
                fancy_ndim = fancy_ndim.max(layout.ndim());
                entries.push(Entry::Array { src_axis: curr_axis, raw, layout });
                curr_axis += 1;
            },
        }
    }
    rstsr_assert_eq!(curr_axis, ndim, Miscellaneous, "Internal error: array index did not consume all axes.")?;

    // layout of the non-array-indexed subspace (slices and new axes), with the
    // integer selections already folded into its offset
    let mut base_shape: Vec<usize> = Vec::with_capacity(entries.len());
    let mut base_stride: Vec<isize> = Vec::with_capacity(entries.len());
    let mut base_offset = la.offset() as isize;
    for entry in &entries {
        match entry {
            Entry::Slice { axis, slice } => {
                let narrowed = la.dim_narrow(*axis as isize, *slice)?;
                base_shape.push(narrowed.shape()[*axis]);
                base_stride.push(narrowed.stride()[*axis]);
                base_offset += narrowed.offset() as isize - la.offset() as isize;
            },
            Entry::Select { axis, index } => {
                base_offset += la.stride()[*axis] * *index as isize;
            },
            Entry::Insert => {
                base_shape.push(1);
                base_stride.push(0);
            },
            Entry::Array { .. } => {},
        }
    }
    rstsr_assert!(base_offset >= 0, InvalidLayout, "Array indexing produced a layout with negative offset.")?;
    let base_layout = Layout::<IxD>::new(base_shape, base_stride, base_offset as usize)?;

    // broadcast shape of the index arrays (trailing-aligned)
    let mut bulk_shape = vec![1_usize; fancy_ndim];
    for entry in &entries {
        if let Entry::Array { layout, .. } = entry {
            let ndim_idx = layout.ndim();
            for d in 0..ndim_idx {
                let dim = layout.shape()[d];
                if dim != 1 {
                    let broadcast = bulk_shape[fancy_ndim - ndim_idx + d];
                    if broadcast != 1 && broadcast != dim {
                        // NumPy reports every index array's shape, not only the clashing pair
                        let shapes = entries
                            .iter()
                            .filter_map(|entry| match entry {
                                Entry::Array { layout, .. } => Some(DebugShape(layout.shape()).to_string()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join(" ");
                        rstsr_raise!(
                            IndexError,
                            "shape mismatch: indexing arrays could not be broadcast together with shapes {}.",
                            shapes
                        )?;
                    }
                    bulk_shape[fancy_ndim - ndim_idx + d] = dim;
                }
            }
        }
    }

    // Resolve (and bounds-check) the index entries only when the broadcast is
    // non-empty: an empty broadcast never touches the index arrays, so NumPy
    // does not raise for values that are out of range but never gathered. An
    // empty *subspace* (a zero-sized non-indexed dimension) is still validated.
    let bulk_size: usize = bulk_shape.iter().product();

    // NumPy's placement measured in the device's access order: a displaced run
    // goes to the front under `RowMajor` and to the back under `ColMajor`; a
    // together run keeps its position. `consec_status == 2` marks the displaced
    // run (a merely leading run also yields `consec == 0`).
    let consec = if order == ColMajor && consec_status == 2 { base_layout.ndim() } else { consec };

    // output layout shape: the broadcast dimensions inserted at `consec`
    let mut out_shape: Vec<usize> = Vec::with_capacity(base_layout.ndim() + fancy_ndim);
    out_shape.extend_from_slice(&base_layout.shape()[..consec]);
    out_shape.extend_from_slice(&bulk_shape);
    out_shape.extend_from_slice(&base_layout.shape()[consec..]);

    // Move each index array's resolved entries into device storage: the device
    // reads resolved `usize` entries in its own memory (never a host slice),
    // visited in `order` and addressed through the handed layouts. An empty
    // broadcast leaves every buffer empty and the op returns early.
    let mut resolved: Vec<ResolvedBuffer<B>> = Vec::new();
    for entry in entries {
        let Entry::Array { src_axis, raw, layout } = entry else { continue };
        let mut values: Vec<usize> = Vec::new();
        if bulk_size != 0 {
            raw.resolve_into(src_axis, &layout, la.shape()[src_axis], order, &mut values)?;
        }
        let buffer_layout: Layout<IxD> = layout.shape().clone().new_contig(None, order);
        resolved.push((src_axis, buffer_layout, device.outof_cpu_vec(values)?));
    }
    Ok(ResolvedArrayIndex::Array { la, base_layout, consec, out_shape, resolved })
}

/// Indexes a tensor by integer arrays (array indexing, *fancy indexing*).
///
/// See also [`array_index`].
#[allow(clippy::type_complexity)]
pub fn array_index_f<'a, R, T, B, D, I>(
    tensor: &'a TensorAny<R, T, B, D>,
    indexer: I,
) -> Result<TensorCow<'a, T, B, IxD>>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<isize>
        + DeviceAPI<bool>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceArrayIndexAPI<T>
        + OpNonzeroAPI<bool, IxD>,
    I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
{
    let device = tensor.device().clone();
    let order = device.default_order();
    match resolve_array_index(tensor, indexer, order)? {
        // no array indexer: the index degenerates to basic slicing, a view
        ResolvedArrayIndex::Basic(basic) => {
            Ok(into_slice_f(tensor.view(), AxesIndex::<Indexer>::Vec(basic))?.into_cow())
        },
        ResolvedArrayIndex::Array { la, base_layout, consec, out_shape, resolved } => {
            let layout_c: Layout<IxD> = out_shape.new_contig(None, order);
            let (_, idx_max) = layout_c.bounds_index()?;
            let mut storage = device.uninit_impl(idx_max)?;
            let aux: Vec<ArrayAuxIndexer<'_, B>> = resolved
                .iter()
                .map(|(src_axis, layout, buffer)| ArrayAuxIndexer {
                    src_axis: *src_axis,
                    indices: buffer.raw(),
                    layout: layout.clone(),
                })
                .collect();
            device.array_index(storage.raw_mut(), &layout_c, tensor.raw(), &la, &base_layout, &aux, consec, order)?;
            // SAFETY: `device.array_index` above wrote every element of the fresh
            // storage exactly once (each output position is filled from one gathered
            // source element).
            let storage = unsafe { <B as DeviceCreationAnyAPI<T>>::assume_init_impl(storage)? };
            let out = Tensor::new_f(storage, layout_c)?;
            Ok(out.into_cow())
        },
    }
}

/// Helper for reporting index-array shapes in broadcast errors.
struct DebugShape<'a>(&'a [usize]);

impl Display for DebugShape<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "(")?;
        for (i, dim) in self.0.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{dim}")?;
        }
        write!(f, ")")
    }
}

/// Indexes a tensor by integer arrays (array indexing, *fancy indexing*).
///
/// Array indexing gathers the elements selected by index arrays, in the sense
/// of NumPy's *vectorized indexing*: each index array consumes one axis (a
/// boolean mask consumes as many axes as its own rank), the index arrays
/// broadcast against each other (aligning from the last axis), and the gathered
/// elements are the coordinates they describe together. Contrary to basic
/// slicing it is a copying operation; basic indexers may be mixed freely with
/// the index arrays in the same index ([`ArrayIndexer`]).
///
/// - With no index array at all, the index degenerates to basic slicing and the result is a
///   **view**.
/// - With one or more index arrays, the broadcast result of the index arrays forms the *advanced*
///   dimensions, which are placed following NumPy's rule: at the position of the advanced indexers
///   when those are consecutive, at the front otherwise. A plain integer index counts as an
///   "advanced" indexer for this grouping. (That is the row-major statement of the rule; the
///   Row/Column Major Notice above gives the column-major placement.)
///
/// <div class="warning">
///
/// **Row/Column Major Notice**
///
/// This function behaves differently on default orders ([`RowMajor`] and [`ColMajor`]) of device.
///
/// </div>
///
/// The placement of the broadcast dimensions is measured in the device's access
/// order: on a column-major device a run of advanced indexers that other
/// indexers *displace* is placed at the **back** of the result instead of the
/// front (where the broadcast axes keep their contiguity role — outermost, the
/// most-strided axis), while a run that stays together keeps its position in
/// both orders. The result's *shape* therefore differs between the two orders
/// exactly when the advanced indexers are apart; either way the new tensor is
/// allocated in the device default order, and a one-dimensional result is
/// identical in both. A boolean mask contributes its `nonzero` visit sequence
/// as the count dimension, so a mask of rank two or more also permutes that
/// dimension's values under [`ColMajor`] — not only the memory arrangement. See
/// [`order_semantics`](crate::order_semantics) for the device-order conventions.
///
/// # Overloads Table
///
/// ## Output `TensorCow<'a, T, B, IxD>`
///
/// - `array_index(tensor, indexer: impl Into<ArrayIndexer<B>>) -> TensorCow<'a, T, B, IxD>` — a
///   single per-axis indexer, applied to the first axis. A host list or vector is *one* index array
///   here, not a tuple of integer indexers.
/// - `array_index(tensor, indexers: (F1, .., F6)) -> TensorCow<'a, T, B, IxD>` — a tuple of up to
///   six per-axis indexers, one per indexed axis (the preferred form).
/// - `array_index(tensor, indexers: Vec<ArrayIndexer<B>>) -> TensorCow<'a, T, B, IxD>` — an
///   explicit list of indexers.
/// - `array_index(tensor, indexers: AxesIndex<ArrayIndexer<B>>) -> TensorCow<'a, T, B, IxD>` — the
///   `Val` / `Vec` forms; [`AxesIndex::None`] is rejected.
///
/// Also, per-axis indexer overloads (the elements of the forms above):
///
/// - integer (`isize` / `usize` / `i32` / `i64` / `u32` / `u64`): one axis dropped (`Select`);
/// - range (`1..4`) or [`slice!`] result: one axis narrowed (`Slice`);
/// - `None` / [`NewAxis`]: one new size-1 axis (`Insert`) — note that `None` is the *new-axis*
///   indexer (as in basic slicing), not an alias of the empty index `()` — and `Some(n)` is
///   rejected; [`Ellipsis`]: the ellipsis;
/// - host list (`Vec` / `&Vec` / `&[T]` / `[T; N]` / `&[T; N]`): a one-dimensional index array;
/// - integer tensor or tensor view of rank at least one: an index array (a zero-dimensional integer
///   tensor is an integer index, i.e. a `Select`, like a plain integer);
/// - boolean host list (`Vec<bool>` / `&Vec<bool>` / `&[bool]` / `[bool; N]` / `&[bool; N]`) or
///   boolean tensor/view: a mask, consuming as many axes as its rank (its own axes must match those
///   axes exactly) and contributing one dimension of its `true` count.
///
/// # Parameters
///
/// - `tensor`: [`&TensorAny<R, T, B, D>`][TensorAny]: the tensor to index.
///
/// - `indexer`: Into [`ArrayIndexArgs<B>`]: the indexers, one per indexed axis.
///
///   - Overloads: a single indexer, a tuple of indexers, a host list/vector, a vector of
///     [`ArrayIndexer`], or an [`AxesIndex<ArrayIndexer<B>>`][AxesIndex].
///
/// # Returns
///
/// - [`TensorCow<'a, T, B, IxD>`][TensorCow]: a borrowed **view** when the index contains no index
///   array (basic slicing), an **owned** gathered tensor otherwise.
///
/// # Examples
///
/// A host list indexes the first axis by a one-dimensional index array:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// let result = rt::array_index(&a, [2, 0]);
/// println!("{result}");
/// // [[ 8 9 10 11]
/// //  [ 0 1 2 3]]
/// # assert_eq!(format!("{result}"), "[[ 8 9 10 11]\n [ 0 1 2 3]]");
/// ```
///
/// A tuple of index arrays zips them together (one index array per axis):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// let idx = rt::asarray((vec![0_isize, 2], &device));
/// let result = rt::array_index(&a, (&idx, [1, 3]));
/// println!("{result}");
/// // [ 1 11]
/// # assert_eq!(format!("{result}"), "[ 1 11]");
/// ```
///
/// # Overload List
///
/// The `indexer` argument is overloaded:
///
/// - `array_index(tensor, indexer)` — a single per-axis indexer, applied to the first axis.
///   `indexer` is an integer (`isize` / `usize` / `i32` / ...), a range/slice, `None` / `NewAxis`
///   (a new axis), an integer or boolean tensor/view, or a host list/vector. A host list/vector is
///   **one** index array on axis 0 (`[2, 0]` selects rows 2 and 0), not a tuple of integer
///   indexers.
/// - `array_index(tensor, (i1, .., iN))` — a tuple of up to six per-axis indexers, one per indexed
///   axis (the preferred form).
/// - `array_index(tensor, vec![i1, .., iN])` — an explicit `Vec<ArrayIndexer<B>>` list; equivalent
///   to the tuple form.
/// - `array_index(tensor, axes_index)` — an [`AxesIndex<ArrayIndexer<B>>`][AxesIndex] (`Val` = one
///   indexer, `Vec` = a list); [`AxesIndex::None`] is rejected.
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let a = rt::arange((12, &device)).into_shape([3, 4]);
/// // a single host list is one index array on the first axis
/// println!("{}", rt::array_index(&a, [2, 0]));
/// // [[ 8 9 10 11]
/// //  [ 0 1 2 3]]
/// // a tuple zips one indexer per axis
/// println!("{}", rt::array_index(&a, ([2, 0], [1, 3])));
/// // [ 9 3]
/// // an explicit `Vec<ArrayIndexer<B>>` list (same as the tuple), or `AxesIndex::Val`/`::Vec`
/// let idx: Vec<ArrayIndexer<DeviceCpu>> = vec![ArrayIndexer::from([2, 0]), ArrayIndexer::from([1, 3])];
/// println!("{}", rt::array_index(&a, idx));
/// // [ 9 3]
/// # assert_eq!(format!("{}", rt::array_index(&a, [2, 0])), "[[ 8 9 10 11]\n [ 0 1 2 3]]");
/// # assert_eq!(format!("{}", rt::array_index(&a, ([2, 0], [1, 3]))), "[ 9 3]");
/// # assert_eq!(
/// #     format!("{}", rt::array_index(&a, AxesIndex::Val(ArrayIndexer::from([2, 0])))),
/// #     "[[ 8 9 10 11]\n [ 0 1 2 3]]"
/// # );
/// ```
///
/// # Elaborated examples
///
/// ## Mixing basic indexers with index arrays
///
/// Basic indexers may appear between the index arrays. Here a slice is taken
/// first, then two index arrays select along the remaining axes (they are
/// consecutive, so the broadcast dimension is inserted in place):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let b = rt::arange((36, &device)).into_shape([4, 3, 3]);
/// let result = rt::array_index(&b, (1..3, [0, 1, 2], [0, 2, 1]));
/// println!("{result}");
/// // [[ 9 14 16]
/// //  [18 23 25]]
/// # assert_eq!(format!("{result}"), "[[ 9 14 16]\n [ 18 23 25]]");
/// ```
///
/// ## Boolean masks
///
/// A boolean mask in the index is its `nonzero` coordinates: it consumes as many
/// axes as its own rank (they must match those axes exactly) and contributes one
/// dimension holding the selected positions, taking part in the placement rule
/// like an integer index array.
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let x = rt::arange((12, &device)).into_shape([3, 4]);
/// let mask = rt::asarray((vec![true, false, true], &device));
/// let result = rt::array_index(&x, &mask);
/// println!("{result}");
/// // [[ 0 1 2 3]
/// //  [ 8 9 10 11]]
/// # assert_eq!(format!("{result}"), "[[ 0 1 2 3]\n [ 8 9 10 11]]");
/// ```
///
/// ## Placement of the broadcast dimensions
///
/// When the advanced indexers are separated by a basic indexer, the broadcast
/// dimensions move to the front instead of staying in place:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let x = rt::arange((2 * 3 * 4, &device)).into_shape([2, 3, 4]);
/// // the two index arrays are consecutive: the broadcast dimension stays at
/// // position 1
/// println!("{:?}", rt::array_index(&x, (.., [1, 0], 1)).shape());
/// // [2, 2]
/// // separated by a slice: it moves to the front
/// println!("{:?}", rt::array_index(&x, ([1, 0], .., 1)).shape());
/// // [2, 3]
/// # assert_eq!(rt::array_index(&x, (.., [1, 0], 1)).shape(), &[2, 2]);
/// # assert_eq!(rt::array_index(&x, ([1, 0], .., 1)).shape(), &[2, 3]);
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// A run of advanced indexers that other indexers *displace* is placed at the
/// front of the result on a row-major device and at the **back** on a
/// column-major one (the broadcast block keeps its contiguity role: the
/// most-strided axis). A run that stays together keeps its position in both
/// orders.
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// # let mut device_col = DeviceCpu::default();
/// # device_col.set_default_order(ColMajor);
/// # let build = |d: &DeviceCpu| {
/// #     let i = rt::arange((2, d)).into_shape([2, 1, 1]);
/// #     let j = rt::arange((3, d)).into_shape([1, 3, 1]);
/// #     let k = rt::arange((4, d)).into_shape([1, 1, 4]);
/// #     i * 12 + j * 4 + k
/// # };
/// # let x_row = build(&device);
/// # let x_col = build(&device_col);
/// println!("{:?}", rt::array_index(&x_row, ([1, 0], .., 1)).shape());
/// // [2, 3]
/// println!("{:?}", rt::array_index(&x_col, ([1, 0], .., 1)).shape());
/// // [3, 2]
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `x[k1, .., kN]` ([`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html)):
///   the standard defines the *reduced* integer-array form (every indexer an integer or an integer
///   array, broadcast together, zipped). RSTSR accepts that form as a special case; mixing slices
///   with index arrays is left implementation-defined by the standard.
/// - NumPy: `x[k1, .., kN]` ([`numpy.ndarray.__getitem__`](https://numpy.org/doc/stable/reference/arrays.indexing.html#advanced-indexing)):
///   RSTSR implements NumPy's vectorized indexing, including the placement rule for the broadcast
///   dimensions and boolean masks (a mask is its `nonzero` coordinates, contributing a `(count,)`
///   dimension), but not grouped ("parenthesized") index tuples, and not a zero-dimensional
///   boolean.
/// - RSTSR: `rt::array_index(&tensor, indexers)`.
///
/// # Panics
///
/// - Panics if an axis index is out of range, if an index array entry (after resolving negative
///   values) is out of range on its axis, if the index arrays cannot be broadcast together, if the
///   index consumes more axes than the tensor has, if the index tensors live on a different device,
///   if a boolean mask's axes do not match the indexed axes, or if a zero-dimensional boolean is
///   used.
///
/// For a fallible version, use [`array_index_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: `x[k1, .., kN]` ([`numpy.ndarray.__getitem__`](https://numpy.org/doc/stable/reference/arrays.indexing.html#advanced-indexing))
///   — `array_index` is the function form of NumPy's vectorized (advanced) indexing.
/// - Python Array API standard: [`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html)
///   (`x[k1, .., kN]` with integer arrays).
///
/// ## Related functions in RSTSR
///
/// - [`slice`](crate::tensor::indexing::slice()): basic indexing, always a view.
/// - [`take`] / [`index_select`]: gather along one axis by a host integer list.
/// - [`take_along_axis`]: gather along one axis by an index tensor of the same rank.
/// - [`mask_select`]: gather by a boolean mask.
///
/// ## Variants of this function
///
/// - [`array_index_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::array_index`] /
///   [`TensorAny::array_index_f`].
#[allow(clippy::type_complexity)]
pub fn array_index<'a, R, T, B, D, I>(tensor: &'a TensorAny<R, T, B, D>, indexer: I) -> TensorCow<'a, T, B, IxD>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<isize>
        + DeviceAPI<bool>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceArrayIndexAPI<T>
        + OpNonzeroAPI<bool, IxD>,
    I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
{
    array_index_f(tensor, indexer).rstsr_unwrap()
}

impl<'a, R, T, B, D> TensorAny<R, T, B, D>
where
    R: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    T: Clone,
    B: DeviceAPI<T>
        + DeviceAPI<isize>
        + DeviceAPI<bool>
        + DeviceAPI<usize>
        + DeviceRawAPI<MaybeUninit<T>>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<T>
        + DeviceCreationAnyAPI<usize>
        + DeviceArrayIndexAPI<T>
        + OpNonzeroAPI<bool, IxD>,
{
    /// Indexes a tensor by integer arrays (array indexing, *fancy indexing*).
    ///
    /// See also [`array_index`].
    pub fn array_index_f<I>(&'a self, indexer: I) -> Result<TensorCow<'a, T, B, IxD>>
    where
        I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
    {
        array_index_f(self, indexer)
    }

    /// Indexes a tensor by integer arrays (array indexing, *fancy indexing*).
    ///
    /// See also [`array_index`].
    pub fn array_index<I>(&'a self, indexer: I) -> TensorCow<'a, T, B, IxD>
    where
        I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
    {
        array_index(self, indexer)
    }
}

/// Assigns a broadcastable value into the elements selected by an array index.
///
/// See also [`array_index_assign`].
pub fn array_index_assign_f<RA, T, B, D, I, U, V>(
    tensor: &mut TensorAny<RA, T, B, D>,
    indexer: I,
    value: V,
) -> Result<()>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    T: Clone,
    V: TensorViewAPI<Type = U, Backend = B>,
    U: Clone + DTypeCastAPI<T>,
    B: DeviceAPI<T>
        + DeviceAPI<isize>
        + DeviceAPI<bool>
        + DeviceAPI<usize>
        + DeviceAPI<U>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + OpAssignAPI<T, IxD, U>
        + DeviceArrayIndexAssignAPI<T, U>
        + OpNonzeroAPI<bool, IxD>,
    I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
{
    let device = tensor.device().clone();
    let order = device.default_order();
    rstsr_assert!(!tensor.layout().is_broadcasted(), InvalidLayout, "cannot assign to broadcasted tensor")?;
    match resolve_array_index(&*tensor, indexer, order)? {
        // no array indexer: assign through the basic-slicing view
        ResolvedArrayIndex::Basic(basic) => {
            let mut view = slice_mut_f(tensor, AxesIndex::<Indexer>::Vec(basic))?;
            assign_f(&mut view, value.view())
        },
        ResolvedArrayIndex::Array { la, base_layout, consec, out_shape, resolved } => {
            let value = value.view();
            rstsr_assert!(device.same_device(value.device()), DeviceMismatch)?;
            // broadcast the value against the gather output shape (the shape
            // carrier is only metadata; nothing is allocated)
            let lvalue0 = value.layout().to_dim::<IxD>()?;
            let out_layout: Layout<IxD> = out_shape.new_contig(None, order);
            let (_, lvalue) = broadcast_layout_to_first(&out_layout, &lvalue0, order)?;
            rstsr_assert!(
                lvalue.shape() == out_layout.shape(),
                InvalidLayout,
                "value cannot broadcast to the selected shape (broadcast value shape {:?}, selected shape {:?})",
                lvalue.shape(),
                out_layout.shape()
            )?;
            let aux: Vec<ArrayAuxIndexer<'_, B>> = resolved
                .iter()
                .map(|(src_axis, layout, buffer)| ArrayAuxIndexer {
                    src_axis: *src_axis,
                    indices: buffer.raw(),
                    layout: layout.clone(),
                })
                .collect();
            device.array_index_assign(tensor.raw_mut(), &la, &base_layout, &aux, value.raw(), &lvalue, consec, order)
        },
    }
}

/// Assigns a broadcastable value into the elements selected by an array index.
///
/// This is the assignment form of [`array_index`]: the index selects the same
/// elements (`tensor.array_index(indexer)`), `value` is cast to `tensor`'s
/// element type, and the selected elements are overwritten in place. Both
/// forms are destination-bound and never resize `tensor` or create a temporary
/// destination. A basic indexer (one with no array indexer) makes this an
/// ordinary slice assignment through [`assign_f`], including its order-frontier
/// normalization of rank-adding unit source axes. For array-valued indexing,
/// `value` must broadcast to exactly the selection shape. A boolean mask in the
/// index selects the positions it keeps (an array-valued `x[mask] = value`).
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
/// The index arrays and the placement of the broadcast index dimensions follow
/// [`array_index`] (see its Row/Column Major Notice). When an element is
/// selected by more than one index entry (duplicate entries), the value written
/// last wins — the entries are visited in the device default order.
///
/// For **array-valued indexing** (an indexer containing at least one integer or
/// boolean array indexer or mask), the value broadcasts against the selection
/// shape and must not enlarge it: after broadcasting, its shape must equal the
/// selection shape, and a mismatch is rejected before any element is written.
/// For an empty array-valued selection, any value broadcastable to it is accepted
/// and nothing is written.
///
/// A **basic indexer** (integers, slices/ranges, `NewAxis`, with no array
/// indexer) routes to ordinary slice assignment through [`assign_f`] and is
/// destination-bound in the same way: rank-adding extent-1 source axes at the
/// order's alignment frontier are ignored before broadcasting (leading unit
/// axes under [`RowMajor`], trailing unit axes under [`ColMajor`]), and the
/// broadcast result must then equal the destination slice shape. Extra axes or
/// any enlargement of the selection are rejected before any element is written;
/// a stride-0 source view is a valid source, while a broadcasted destination is
/// rejected. Under [`ColMajor`], which rank-adding sources are accepted is
/// therefore order-specific.
///
/// # Overloads Table
///
/// ## Signature `array_index_assign(tensor, indexer, value)`
///
/// - `array_index_assign(tensor: &mut TensorAny<..>, indexer: impl Into<ArrayIndexer<B>>, value:
///   impl TensorViewAPI) -> ()` — a single per-axis indexer, applied to the first axis.
/// - `array_index_assign(tensor: &mut TensorAny<..>, indexer: (F1, .., F6), value: impl
///   TensorViewAPI) -> ()` — a tuple of up to six per-axis indexers (the preferred form).
/// - `array_index_assign(tensor: &mut TensorAny<..>, indexer: Vec<ArrayIndexer<B>>, value: impl
///   TensorViewAPI) -> ()` — an explicit list of indexers.
/// - `array_index_assign(tensor: &mut TensorAny<..>, indexer: AxesIndex<ArrayIndexer<B>>, value:
///   impl TensorViewAPI) -> ()` — the `Val` / `Vec` forms; [`AxesIndex::None`] is rejected.
///
/// The per-axis indexer overloads are those of [`array_index`].
///
/// # Parameters
///
/// - `tensor`: [`&mut TensorAny<R, T, B, D>`][TensorAny]: the destination; must not be a
///   broadcasted view.
/// - `indexer`: Into [`ArrayIndexArgs<B>`]: the indexers, as in [`array_index`].
/// - `value`: [`impl TensorViewAPI<Type = U, Backend = B>`][TensorViewAPI]: the source; any tensor
///   (view or owned), cast from `U` to `T`. For array-valued indexing it is broadcast to the shape
///   of `tensor.array_index(indexer)` and must match that shape after broadcasting (a broadcast
///   that would enlarge the selection is rejected); for basic indexers it is normalized and
///   broadcast as in [`assign`], and must match the destination slice shape after broadcasting.
///
/// # Returns
///
/// `()`; the selected elements of `tensor` are overwritten in place.
///
/// # Examples
///
/// A host list indexes the first axis; the value is the two matching rows:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a = rt::arange((12, &device)).into_shape([3, 4]);
/// let rows = rt::tensor_from_nested!([[100, 101, 102, 103], [-1, -2, -3, -4]], &device);
/// a.array_index_assign([2, 0], &rows);
/// println!("{a}");
/// // [[ -1 -2 -3 -4]
/// //  [ 4 5 6 7]
/// //  [ 100 101 102 103]]
/// # assert_eq!(format!("{a}"), "[[ -1 -2 -3 -4]\n [ 4 5 6 7]\n [ 100 101 102 103]]");
/// ```
///
/// A boolean mask selects the rows it keeps (the value is cast to the
/// destination dtype):
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a: Tensor<f64, _> = rt::zeros(([3, 2], &device));
/// let mask = rt::asarray((vec![true, false, true], &device));
/// a.array_index_assign(&mask, rt::full(([2, 2], 1.5f64, &device)));
/// println!("{a}");
/// // [[ 1.5 1.5]
/// //  [ 0 0]
/// //  [ 1.5 1.5]]
/// # assert_eq!(format!("{a}"), "[[ 1.5 1.5]\n [ 0 0]\n [ 1.5 1.5]]");
/// ```
///
/// ## Difference between [`RowMajor`] and [`ColMajor`]
///
/// Two broadcast index arrays form a 2-D selection block; when several entries
/// select the same destination, the visit order decides the winner:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let rows = rt::tensor_from_nested!([[0, 0], [0, 0]], &device);
/// let cols = rt::tensor_from_nested!([[0, 1], [1, 0]], &device);
/// let vals = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
/// let mut a: Tensor<i32, _> = rt::zeros(([1, 2], &device));
/// a.array_index_assign((rows, cols), &vals);
/// println!("{a}");
/// // [[ 4 3]]
/// # assert_eq!(format!("{a}"), "[[ 4 3]]");
///
/// device.set_default_order(ColMajor);
/// let rows = rt::tensor_from_nested!([[0, 0], [0, 0]], &device);
/// let cols = rt::tensor_from_nested!([[0, 1], [1, 0]], &device);
/// let vals = rt::tensor_from_nested!([[1, 2], [3, 4]], &device);
/// let mut b: Tensor<i32, _> = rt::zeros(([1, 2], &device));
/// b.array_index_assign((rows, cols), &vals);
/// println!("{b}");
/// // [[ 4 2]]
/// # assert_eq!(format!("{b}"), "[[ 4 2]]");
/// ```
///
/// A basic selection is a destination-bound slice assignment. Under
/// [`RowMajor`], the leading unit axis of `[1, 2, 1]` is stripped; under
/// [`ColMajor`], the trailing unit axis of `[2, 1, 1]` is stripped:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// let mut a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
/// let v = rt::tensor_from_nested!([[[10], [20]]], &device);
/// a.array_index_assign((.., slice!(0, 1)), &v);
/// println!("{a}");
/// // [[ 10 1 2]
/// //  [ 20 4 5]]
/// # assert_eq!(format!("{a}"), "[[ 10 1 2]\n [ 20 4 5]]");
///
/// device.set_default_order(ColMajor);
/// let mut b = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
/// let v = rt::tensor_from_nested!([[[10]], [[20]]], &device);
/// b.array_index_assign((.., slice!(0, 1)), &v);
/// println!("{b}");
/// // [[ 10 1 2]
/// //  [ 20 4 5]]
/// # assert_eq!(format!("{b}"), "[[ 10 1 2]\n [ 20 4 5]]");
/// ```
///
/// A value that would enlarge the basic selection is rejected without writing:
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(ColMajor);
/// let mut a = rt::tensor_from_nested!([[0, 1, 2], [3, 4, 5]], &device);
/// let bad = rt::tensor_from_nested!([[10, 20], [30, 40]], &device);
/// assert!(a.array_index_assign_f((.., slice!(0, 1)), &bad).is_err());
/// assert_eq!(format!("{a}"), "[[ 0 1 2]\n [ 3 4 5]]");
/// ```
///
/// # Overload List
///
/// The `indexer` argument is overloaded exactly as in [`array_index`]:
///
/// - `array_index_assign(tensor, indexer, value)` — a single per-axis indexer, applied to the first
///   axis: an integer (`isize` / `usize` / `i32` / ...), a range/slice, `None` / `NewAxis`, an
///   integer or boolean tensor/view, or a host list/vector (a host list is **one** index array on
///   axis 0).
/// - `array_index_assign(tensor, (i1, .., iN), value)` — a tuple of up to six per-axis indexers.
/// - `array_index_assign(tensor, vec![i1, .., iN], value)` — an explicit `Vec<ArrayIndexer<B>>`
///   list.
/// - `array_index_assign(tensor, axes_index, value)` — an [`AxesIndex<ArrayIndexer<B>>`][AxesIndex]
///   (`Val` = one indexer, `Vec` = a list).
///
/// The `value` argument takes any tensor (owned or a view/reference) and is cast to the destination
/// dtype. For an array-valued indexer it must broadcast to exactly the selection shape (enlarging
/// the selection is rejected); for a basic indexer it follows [`assign`]'s destination-bound
/// frontier normalization and must match the destination slice shape after broadcasting. Scalars
/// are not accepted.
///
/// ```rust
/// # use rstsr::prelude::*;
/// # let mut device = DeviceCpu::default();
/// # device.set_default_order(RowMajor);
/// // a single host list indexes the first axis; the value holds the matching rows
/// let mut a = rt::arange((12, &device)).into_shape([3, 4]);
/// let rows = rt::tensor_from_nested!([[100, 101, 102, 103], [-1, -2, -3, -4]], &device);
/// a.array_index_assign([2, 0], rows);
/// println!("{a}");
/// // [[ -1 -2 -3 -4]
/// //  [ 4 5 6 7]
/// //  [ 100 101 102 103]]
/// // a tuple indexes several axes; the value broadcasts to the selected shape
/// let mut b: Tensor<i32, _> = rt::zeros(([3, 4], &device));
/// b.array_index_assign(([0, 2], [1, 3]), rt::tensor_from_nested!([7, 8], &device));
/// println!("{b}");
/// // [[ 0 7 0 0]
/// //  [ 0 0 0 0]
/// //  [ 0 0 0 8]]
/// # assert_eq!(format!("{a}"), "[[ -1 -2 -3 -4]\n [ 4 5 6 7]\n [ 100 101 102 103]]");
/// # assert_eq!(format!("{b}"), "[[ 0 7 0 0]\n [ 0 0 0 0]\n [ 0 0 0 8]]");
/// ```
///
/// # Notes of API accordance
///
/// - Array-API: `x[k1, .., kN] = value` ([`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html)):
///   the standard's integer-array form.
/// - NumPy: `x[k1, .., kN] = value` ([`numpy.ndarray.__setitem__`](https://numpy.org/doc/stable/reference/arrays.indexing.html#advanced-indexing)):
///   RSTSR implements NumPy's vectorized-indexing assignment, including boolean masks, but not
///   grouped ("parenthesized") index tuples.
/// - RSTSR: `rt::array_index_assign(&mut x, indexers, value)` or method
///   `x.array_index_assign(indexers, value)`.
///
/// Basic (non-array) indexers route through [`assign`]: under [`RowMajor`] they
/// accept NumPy's legacy leading-unit source axes and reject any broadcast
/// result larger than the selection; under [`ColMajor`] the unit-axis frontier
/// is the trailing end and lower-rank sources align from the first axis (RSTSR
/// extensions). Array-valued indexers keep a strict post-broadcast equality
/// rule without frontier stripping, so some rank-adding unit sources that
/// NumPy accepts for advanced assignment are rejected here. A 0-d scalar
/// element selection or 0-d `()` selection also accepts an all-unit RHS (for
/// example `[1]` or `z[()] <- [1]`), where NumPy's scalar-element path rejects
/// any non-0-d RHS. These residual differences are recorded in the
/// [NumPy differences registry](https://github.com/RESTGroup/rstsr/blob/main/rstsr-core/tests/tracking/numpy_differences.md).
///
/// # Panics
///
/// - Panics if the index is invalid (as [`array_index`]), if `value` cannot be broadcast or does
///   not match the selected shape under the array-valued rule above (basic indexers are
///   destination-bound after order-frontier unit-axis normalization), if the devices differ, or if
///   the destination is a broadcasted (read-only) view.
///
/// For a fallible version, use [`array_index_assign_f`].
///
/// # See also
///
/// ## Similar function from other crates/libraries
///
/// - NumPy: `x[k1, .., kN] = value` ([`numpy.ndarray.__setitem__`](https://numpy.org/doc/stable/reference/arrays.indexing.html#advanced-indexing))
/// - Python Array API standard: [`indexing`](https://data-apis.org/array-api/2024.12/API_specification/indexing.html)
///   (`x[k1, .., kN] = value`)
///
/// ## Related functions in RSTSR
///
/// - [`array_index`]: the gather this assigns into.
/// - [`assign`]: whole-tensor assignment with broadcasting.
/// - [`mask_fill`]: write a scalar into every element a mask selects.
///
/// ## Variants of this function
///
/// - [`array_index_assign_f`]: fallible version.
/// - Associated methods on [`TensorAny`]: [`TensorAny::array_index_assign`] /
///   [`TensorAny::array_index_assign_f`].
#[allow(clippy::type_complexity)]
pub fn array_index_assign<RA, T, B, D, I, U, V>(tensor: &mut TensorAny<RA, T, B, D>, indexer: I, value: V)
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    T: Clone,
    V: TensorViewAPI<Type = U, Backend = B>,
    U: Clone + DTypeCastAPI<T>,
    B: DeviceAPI<T>
        + DeviceAPI<isize>
        + DeviceAPI<bool>
        + DeviceAPI<usize>
        + DeviceAPI<U>
        + DeviceRawAPI<MaybeUninit<usize>>
        + DeviceCreationAnyAPI<usize>
        + OpAssignAPI<T, IxD, U>
        + DeviceArrayIndexAssignAPI<T, U>
        + OpNonzeroAPI<bool, IxD>,
    I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
{
    array_index_assign_f(tensor, indexer, value).rstsr_unwrap()
}

impl<RA, T, B, D> TensorAny<RA, T, B, D>
where
    RA: DataMutAPI<Data = <B as DeviceRawAPI<T>>::Raw>,
    D: DimAPI,
    T: Clone,
    B: DeviceRawAPI<T>,
{
    /// Assigns a broadcastable value into the elements selected by an array index.
    ///
    /// See also [`array_index_assign`].
    pub fn array_index_assign_f<I, U, V>(&mut self, indexer: I, value: V) -> Result<()>
    where
        V: TensorViewAPI<Type = U, Backend = B>,
        U: Clone + DTypeCastAPI<T>,
        I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
        B: DeviceAPI<T>
            + DeviceAPI<isize>
            + DeviceAPI<bool>
            + DeviceAPI<usize>
            + DeviceAPI<U>
            + DeviceRawAPI<MaybeUninit<usize>>
            + DeviceCreationAnyAPI<usize>
            + OpAssignAPI<T, IxD, U>
            + DeviceArrayIndexAssignAPI<T, U>
            + OpNonzeroAPI<bool, IxD>,
    {
        array_index_assign_f(self, indexer, value)
    }

    /// Assigns a broadcastable value into the elements selected by an array index.
    ///
    /// See also [`array_index_assign`].
    pub fn array_index_assign<I, U, V>(&mut self, indexer: I, value: V)
    where
        V: TensorViewAPI<Type = U, Backend = B>,
        U: Clone + DTypeCastAPI<T>,
        I: TryInto<ArrayIndexArgs<B>, Error: Into<Error>>,
        B: DeviceAPI<T>
            + DeviceAPI<isize>
            + DeviceAPI<bool>
            + DeviceAPI<usize>
            + DeviceAPI<U>
            + DeviceRawAPI<MaybeUninit<usize>>
            + DeviceCreationAnyAPI<usize>
            + OpAssignAPI<T, IxD, U>
            + DeviceArrayIndexAssignAPI<T, U>
            + OpNonzeroAPI<bool, IxD>,
    {
        array_index_assign(self, indexer, value)
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_array_index_workable() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);
        let a = arange((12, &device)).into_shape([3, 4]);

        // one host list: one index array on axis 0 (not a tuple of selects)
        let b = a.array_index([2, 0]);
        assert_eq!(b.shape(), &vec![2, 4]);
        assert_eq!(b.into_shape([-1]).to_vec(), vec![8, 9, 10, 11, 0, 1, 2, 3]);

        // tuple of two host lists: two index arrays, mutually broadcast
        let c = a.array_index(([0, 2], [1, 3]));
        assert_eq!(c.shape(), &vec![2]);
        assert_eq!(c.into_shape([-1]).to_vec(), vec![1, 11]);

        // no array indexer at all: basic slicing, hence a view
        let d = a.array_index((1..3, 0));
        assert_eq!(d.shape(), &vec![2]);
        assert!(!d.is_owned());
    }

    #[test]
    fn test_array_index_placement() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);
        let a = arange((36, &device)).into_shape([4, 3, 3]);

        // slice first, then two consecutive index arrays: the broadcast
        // dimensions are inserted in place (position 1)
        let b = a.array_index((1..3, [0, 1, 2], [0, 2, 1]));
        assert_eq!(b.shape(), &vec![2, 3]);
        assert_eq!(b.into_shape([-1]).to_vec(), vec![9, 14, 16, 18, 23, 25]);
    }

    #[test]
    fn test_array_index_placement_separated() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);
        let a = arange((24, &device)).into_shape([2, 3, 4]);

        // an array separated from an integer by a slice: the broadcast
        // dimensions move to the front
        let b = a.array_index(([1, 0], .., 1));
        assert_eq!(b.shape(), &vec![2, 3]);
        assert_eq!(b.into_shape([-1]).to_vec(), vec![13, 17, 21, 1, 5, 9]);

        // the same indexers without the separating slice: in place
        let c = a.array_index((.., [1, 0], 1));
        assert_eq!(c.shape(), &vec![2, 2]);
        assert_eq!(c.into_shape([-1]).to_vec(), vec![5, 1, 17, 13]);
    }

    #[test]
    fn test_array_index_broadcast() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);
        let a = arange((12, &device)).into_shape([3, 4]);
        let idx0 = asarray((vec![0_isize, 2], &device)).into_shape([2, 1]);
        let idx1 = asarray((vec![1_isize, 3, 0, 2], &device)).into_shape([1, 4]);

        let b = a.array_index((&idx0, &idx1));
        assert_eq!(b.shape(), &vec![2, 4]);
        assert_eq!(b.into_shape([-1]).to_vec(), vec![1, 3, 0, 2, 9, 11, 8, 10]);
    }

    #[test]
    fn test_array_index_scalar_and_empty() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);
        let a = arange((12, &device)).into_shape([3, 4]);

        // a zero-dimensional integer array is a scalar index (a view)
        let idx0d_owner = asarray((vec![2_isize], &device));
        let idx0d = idx0d_owner.i(0);
        let b = a.array_index((&idx0d,));
        assert_eq!(b.shape(), &vec![4]);
        assert!(!b.is_owned());
        assert_eq!(b.into_shape([-1]).to_vec(), vec![8, 9, 10, 11]);

        // an empty index array gives an empty result
        let empty = asarray((Vec::<isize>::new(), &device));
        let c = a.array_index((&empty,));
        assert_eq!(c.shape(), &vec![0, 4]);
    }

    #[test]
    fn test_array_index_errors() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);
        let a = arange((12, &device)).into_shape([3, 4]);

        // out of range
        assert!(a.array_index_f([3]).is_err());
        assert!(a.array_index_f([-4]).is_err());
        // negatives count from the back
        let b = a.array_index([-1]);
        assert_eq!(b.into_shape([-1]).to_vec(), vec![8, 9, 10, 11]);
        // too many indexers
        assert!(a.array_index_f((1, 2, 3)).is_err());
        // index arrays that cannot broadcast
        assert!(a.array_index_f(([0, 1], [0, 1, 2])).is_err());
    }

    // `DeviceCpu` is the rayon device under the default features; the sizes
    // below cross its parallel switch, so this compares the parallel gather
    // with the serial one.
    #[test]
    #[cfg(feature = "rayon")]
    fn test_array_index_parallel_matches_serial() {
        let mut d_rayon = DeviceCpu::default();
        d_rayon.set_default_order(RowMajor);
        let mut d_serial = DeviceCpuSerial::default();
        d_serial.set_default_order(RowMajor);

        // one index array on the only axis
        let n = 20_000_usize;
        let host: Vec<f64> = (0..n).map(|k| k as f64).collect();
        let idx: Vec<isize> = (0..n).map(|k| ((k * 7919) % n) as isize).collect();
        let a_r = asarray((host.clone(), &d_rayon));
        let i_r = asarray((idx.clone(), &d_rayon));
        let a_s = asarray((host, &d_serial));
        let i_s = asarray((idx.clone(), &d_serial));

        let v_r = a_r.array_index((&i_r,)).into_shape([-1]).to_vec();
        let v_s = a_s.array_index((&i_s,)).into_shape([-1]).to_vec();
        // `a[k] == k`, so the gather reproduces the index array
        assert_eq!(v_r, idx.iter().map(|&x| x as f64).collect::<Vec<_>>());
        assert_eq!(v_r, v_s);

        // two index arrays broadcast to a 2-D block
        let (m, k) = (200_usize, 200_usize);
        let host2: Vec<f64> = (0..m * k).map(|x| x as f64).collect();
        let i0: Vec<isize> = (0..m * k).map(|x| (x % m) as isize).collect();
        let i1: Vec<isize> = (0..m * k).map(|x| (x / m) as isize).collect();
        let a_r = asarray((host2.clone(), &d_rayon)).into_shape((m, k));
        let j0_r = asarray((i0.clone(), &d_rayon)).into_shape([m, k]);
        let j1_r = asarray((i1.clone(), &d_rayon)).into_shape([m, k]);
        let a_s = asarray((host2, &d_serial)).into_shape((m, k));
        let j0_s = asarray((i0.clone(), &d_serial)).into_shape([m, k]);
        let j1_s = asarray((i1.clone(), &d_serial)).into_shape([m, k]);

        let v_r = a_r.array_index((&j0_r, &j1_r)).into_shape([-1]).to_vec();
        let v_s = a_s.array_index((&j0_s, &j1_s)).into_shape([-1]).to_vec();
        // `a[i0, i1] = i0 * k + i1` (row-major flattened offset)
        let expected: Vec<f64> = i0.iter().zip(i1.iter()).map(|(&x, &y)| (x * k as isize + y) as f64).collect();
        assert_eq!(v_r, expected);
        assert_eq!(v_r, v_s);
    }

    #[test]
    fn test_array_index_assign_workable() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);

        // one host list on axis 0: whole rows
        let mut a = arange((12, &device)).into_shape([3, 4]);
        let rows = tensor_from_nested!([[100, 101, 102, 103], [-1, -2, -3, -4]], &device);
        a.array_index_assign([2, 0], &rows);
        assert_eq!(a.into_shape([-1]).to_vec(), vec![-1, -2, -3, -4, 4, 5, 6, 7, 100, 101, 102, 103]);

        // two index arrays zipped into a one-dimensional selection
        let mut b = arange((12, &device)).into_shape([3, 4]);
        b.array_index_assign(([0, 2], [1, 3]), tensor_from_nested!([10, 20], &device));
        assert_eq!(b.into_shape([-1]).to_vec(), vec![0, 10, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20]);

        // no array indexer (integer select): basic assignment into the row
        let mut c: Tensor<i32, _> = zeros(([2, 3], &device));
        c.array_index_assign(1, tensor_from_nested!([7, 8, 9], &device));
        assert_eq!(c.into_shape([-1]).to_vec(), vec![0, 0, 0, 7, 8, 9]);

        // boolean mask selects rows
        let mut d: Tensor<f64, _> = zeros(([3, 2], &device));
        let mask = asarray((vec![true, false, true], &device));
        d.array_index_assign(&mask, full(([2, 2], 1.5f64, &device)));
        assert_eq!(d.into_shape([-1]).to_vec(), vec![1.5, 1.5, 0.0, 0.0, 1.5, 1.5]);

        // duplicate targets: the last written value wins
        let mut e: Tensor<f64, _> = zeros(([4], &device));
        e.array_index_assign([3, 3, 3], tensor_from_nested!([1.0, 2.0, 3.0], &device));
        assert_eq!(e.to_vec(), vec![0., 0., 0., 3.]);
    }

    #[test]
    fn test_array_index_assign_cast_broadcast_and_errors() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);

        // i32 value into an f64 destination (cast), broadcast (2, 1) -> (2, 3)
        let mut a: Tensor<f64, _> = zeros(([3, 3], &device));
        let v = tensor_from_nested!([[1i32], [2i32]], &device);
        a.array_index_assign(([0, 2], ..), &v);
        let expected: Vec<f64> = vec![1., 1., 1., 0., 0., 0., 2., 2., 2.];
        assert_eq!(a.into_shape([-1]).to_vec(), expected);

        // value cannot broadcast to the selection shape (2, 3) vs (3, 3)
        let mut z: Tensor<f64, _> = zeros(([3, 3], &device));
        assert!(z.array_index_assign_f([0, 1, 2], tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device)).is_err());
        // index out of range
        assert!(z.array_index_assign_f([9], tensor_from_nested!([1, 2], &device)).is_err());
    }

    #[test]
    fn test_array_index_assign_strict_value_shape() {
        let mut device = DeviceCpu::default();
        device.set_default_order(RowMajor);

        // selection row 0 is (1, 3); a (2, 3) value would enlarge it and must
        // be rejected before any element is written
        let mut a = arange((9, &device)).into_shape([3, 3]);
        let oversized = tensor_from_nested!([[1, 2, 3], [4, 5, 6]], &device);
        let err = a.array_index_assign_f([0], oversized).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "got {err}");
        assert_eq!(a.into_shape([-1]).to_vec(), vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);

        // empty selection: values broadcastable to (0, 2) are accepted; a
        // (2, 2) value is rejected
        let mut b = arange((6, &device)).into_shape([3, 2]);
        let empty = asarray((Vec::<isize>::new(), &device));
        b.array_index_assign(&empty, full(([1, 2], 1i32, &device)));
        b.array_index_assign(&empty, full(([0, 1], 1i32, &device)));
        assert_eq!(b.clone().into_shape([-1]).to_vec(), vec![0, 1, 2, 3, 4, 5]);
        let err = b.array_index_assign_f(&empty, full(([2, 2], 1i32, &device))).unwrap_err();
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "got {err}");
        assert_eq!(b.into_shape([-1]).to_vec(), vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_array_index_assign_matches_serial() {
        // DeviceCpu is the rayon device under default features; its setter must
        // delegate to the same serial kernel
        let mut d_rayon = DeviceCpu::default();
        d_rayon.set_default_order(RowMajor);
        let mut d_serial = DeviceCpuSerial::default();
        d_serial.set_default_order(RowMajor);

        let base: Vec<f64> = (0..120).map(|k| k as f64).collect();
        let idx: Vec<isize> = (0..30).map(|k| ((k * 7) % 10) as isize).collect();
        let val: Vec<f64> = (0..30).map(|k| -((k + 1) as f64)).collect();

        let mut a_r = asarray((base.clone(), &d_rayon)).into_shape([10, 12]);
        let mut a_s = asarray((base, &d_serial)).into_shape([10, 12]);
        let i_r = asarray((idx.clone(), &d_rayon));
        let i_s = asarray((idx, &d_serial));
        let v_r = asarray((val.clone(), &d_rayon)).into_shape([30, 1]);
        let v_s = asarray((val, &d_serial)).into_shape([30, 1]);

        a_r.array_index_assign((&i_r, ..), &v_r);
        a_s.array_index_assign((&i_s, ..), &v_s);
        assert_eq!(a_r.into_shape([-1]).to_vec(), a_s.into_shape([-1]).to_vec());
    }
}
