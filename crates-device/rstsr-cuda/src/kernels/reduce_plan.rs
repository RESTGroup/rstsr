//! Host-side plan selection for reduction and vecdot kernels.
//!
//! A GPU kernel must commit to a thread mapping *before* it launches, and the planner's inputs are
//! shapes, strides and the device's cached tuning attributes. Two plans cover the two families:
//!
//! - [`classify_reduce_k`] plans a reduction into the fresh dense K-order output buffer. Its output
//!   side is described by a [`KeepMap`] (arbitrary strides, broadcast, negative strides), its
//!   contracted side by one constant-step run plus an outer [`KeepMap`], and it carries a
//!   cross-block split.
//! - [`classify_vecdot`] plans a contraction into a caller-provided output layout. Both operands
//!   get an output [`KeepMap`] aligned to the output's storage order, the contracted side is one
//!   common run plus per-operand outer maps, and the output gets a linear fast path or its own map.
//!
//! # One run plus one map per side
//!
//! The PyTorch/CuPy reduction model collapses contiguous dimensions and keeps an offset map for
//! everything else. This planner takes the same split in a smaller form:
//!
//! - The **output** side is a [`KeepMap`]: shape/stride pairs in the order the output buffer is
//!   enumerated (fastest first), with stride 0 for a broadcast axis and signed strides elsewhere.
//! - The **contracted** side is a [`ContractRun`]: the longest constant-step inner run plus a
//!   [`KeepMap`] for the remaining outer axes. The kernel walks `m = outer * run_len + inner` with
//!   `offset = inner * step + outer_offset(outer)`. When the outer map is empty (`run_len ==
//!   n_contract`) this is exactly the old `m * step` loop.
//!
//! Value reductions are free to pick the longest arithmetic-progression slice in stride order
//! (`ContractOrder::Free`): summation order is not observable. Arg reductions must keep `m` equal
//! to the caller-order C-order ravel index, so they take the longest arithmetic-progression
//! *suffix* in caller order and put the prefix in the outer map (`ContractOrder::Logical`).
//!
//! # Geometry
//!
//! - Reduction (`ReducePlanK`): lanes follow coalescing (`choose_lanes`); a short grid is filled by
//!   splitting the contraction across `blockIdx.y` (`choose_split`), never by putting lanes on a
//!   strided contraction.
//! - Vecdot (`VecDotPlan`): lanes sit on the contracted run when it is unit-stride in both
//!   operands; on the output when the output's fastest axis is unit-stride in both; otherwise the
//!   side with lower sector waste wins. Small outputs raise lanes only to fill a block, and the
//!   rest of the grid shortfall is handled by the same contraction split plus a small combine.
//!
//! # Lanes above a warp are allowed, and cost something
//!
//! [`WARP_LANES`] is the *free* ceiling, not the hard one. Past 32 the partial sums of one output
//! span several warps, so the kernel needs a shared-memory stage and a `__syncthreads()` — roughly
//! one round trip, fixed. Worth paying for tiny outputs and for splits that would otherwise leave
//! most of a block idle.
//!
//! # Reproducibility
//!
//! `lanes` and `outputs_per_block` are derived from shapes only. Split targets and the
//! broadcast-reuse cache budget also use the caller-supplied [`DeviceTuning`], which is cached
//! per device ordinal from driver attributes (never an L3/Infinity-Cache assumption). This module
//! is **host-only**: every decision here is testable on a machine with no GPU.

use crate::backend::BACKEND_LOWER as backend;
use crate::prelude_dev::*;

/// Threads per block for reduction kernels.
///
/// Must stay a **compile-time constant**: sizing it with `cudaOccupancyMaxPotentialBlockSize` would
/// make the summation tree depend on the driver and device.
pub(crate) const BLOCK: usize = 256;

/// Lanes per output that keep the summation tree inside one warp.
///
/// Not a limit — the point past which a second reduction stage appears. See [`MAX_LANES`].
pub(crate) const WARP_LANES: u32 = 32;

/// Hard ceiling on lanes per output.
///
/// A whole block, because a block is the largest unit that can cooperate without a second kernel.
/// Above 32 needs the shared-memory stage, which is why it is only reached when the grid demands
/// it.
pub(crate) const MAX_LANES: u32 = BLOCK as u32;

/// Enumeration-order policy for the contracted axes of a reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContractOrder {
    /// Value reductions: any visit order is valid, so pick the longest constant-step run.
    Free,
    /// Arg reductions: the linear index `m` must be the caller-order C-order ravel index.
    Logical,
}

/// Maximum number of keep axes the by-value output map carries.
///
/// The map is a kernel parameter (4 KB limit); 32 axes are more than any practical tensor and
/// keep the struct at 520 bytes. A higher-rank reduction is refused rather than silently mapped
/// with a truncated descriptor.
pub(crate) const MAX_KEEP_AXES: usize = 32;

/// Device attributes that drive planning, cached once per GPU ordinal.
///
/// Every field comes from a driver attribute (or is derived from one); two ordinals with different
/// hardware therefore plan different split targets and cache budgets from the same shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceTuning {
    /// `MULTIPROCESSOR_COUNT` (SMs on CUDA, CUs/workgroups on HIP).
    pub(crate) sm_count: usize,
    /// `MAX_THREADS_PER_MULTIPROCESSOR`; divided by [`BLOCK`] to estimate blocks per SM.
    pub(crate) max_threads_per_sm: usize,
    /// `L2_CACHE_SIZE` in bytes.
    pub(crate) l2_cache_bytes: usize,
}

impl DeviceTuning {
    /// Resident blocks per SM estimate for a 256-thread, low-resource reduction kernel.
    pub(crate) fn blocks_per_sm(&self) -> usize {
        (self.max_threads_per_sm / BLOCK).max(1)
    }

    /// Resident blocks in one full grid wave.
    pub(crate) fn blocks_per_wave(&self) -> usize {
        self.sm_count.max(1).saturating_mul(self.blocks_per_sm())
    }

    /// Synthetic 256-block-wave device: keeps host-side geometry tests aligned with the old fixed
    /// targets (64/128/256/512) while production targets come from real device attributes.
    #[cfg(test)]
    pub(crate) fn test_device() -> Self {
        Self { sm_count: 32, max_threads_per_sm: 2048, l2_cache_bytes: 8 * 1024 * 1024 }
    }
}

/// K-order output map, passed to the reduction kernels **by value**.
///
/// `shape`/`stride` are in the order the output buffer is laid out (fastest first); `stride` is
/// the *input* keep-part stride, so a broadcast axis contributes 0. The enumeration is the
/// CPU-rayon one (both start from `layout_for_array_copy(&lm, K)`).
///
/// Every field is 64-bit: no padding, and the C struct in `keep_map_struct` has the same layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KeepMap {
    pub(crate) ndim: u64,
    pub(crate) shape: [u64; MAX_KEEP_AXES],
    pub(crate) stride: [i64; MAX_KEEP_AXES],
}

impl KeepMap {
    pub(crate) fn new() -> Self {
        Self { ndim: 0, shape: [0; MAX_KEEP_AXES], stride: [0; MAX_KEEP_AXES] }
    }

    /// Pack this map into the by-value layout rendered for `width` axes.
    pub(crate) fn packed(&self, width: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 16 * width);
        out.extend_from_slice(&self.ndim.to_ne_bytes());
        for i in 0..width {
            let v = if i < self.ndim as usize { self.shape[i] } else { 0 };
            out.extend_from_slice(&v.to_ne_bytes());
        }
        for i in 0..width {
            let v = if i < self.ndim as usize { self.stride[i] } else { 0 };
            out.extend_from_slice(&v.to_ne_bytes());
        }
        out
    }

    /// Input stride of the fastest keep axis, or `None` when there is no keep axis.
    pub(crate) fn fastest_stride(&self) -> Option<isize> {
        (self.ndim > 0).then(|| self.stride[0] as isize)
    }

    /// Build a map from already-gathered `shape`/`stride` values in fastest-first order.
    fn from_shape_stride(shape: &[usize], stride: &[isize]) -> Result<Self> {
        if shape.len() > MAX_KEEP_AXES {
            rstsr_raise!(
                UnImplemented,
                "{backend}: {} map axes exceed the by-value map limit ({MAX_KEEP_AXES})",
                shape.len()
            )?;
        }
        let mut map = KeepMap::new();
        map.ndim = shape.len() as u64;
        for i in 0..shape.len() {
            map.shape[i] = shape[i] as u64;
            map.stride[i] = stride[i] as i64;
        }
        Ok(map)
    }

    /// Build a map from `(axis, stride)` pairs already in fastest-first order.
    fn from_order(shape: &[usize], strides: &[isize], axes: &[usize]) -> Result<Self> {
        let s: Vec<usize> = axes.iter().map(|&k| shape[k]).collect();
        let st: Vec<isize> = axes.iter().map(|&k| strides[k]).collect();
        Self::from_shape_stride(&s, &st)
    }
}

/// Contracted-side enumeration: a constant-step inner run plus an outer offset map.
///
/// `m = outer * run_len + inner`; `offset = inner * step + outer_map(outer)`. `outer` has `ndim ==
/// 0` exactly when the whole contracted part is one run (`run_len == n_contract`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ContractRun {
    pub(crate) run_len: usize,
    pub(crate) step: isize,
    pub(crate) outer: KeepMap,
}

/// Fully specified vecdot launch geometry: counts, maps, and the cross-block split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VecDotPlan {
    /// Threads cooperating on one output. Power of two, `1..=MAX_LANES`.
    pub(crate) lanes: u32,
    /// Outputs per block; `lanes * outputs_per_block == block`.
    pub(crate) outputs_per_block: u32,
    /// Threads per block.
    pub(crate) block: u32,
    /// Contracted length.
    pub(crate) n_contract: usize,
    /// Common inner run length, and its element step in each operand.
    pub(crate) con_run: usize,
    pub(crate) step_a: isize,
    pub(crate) step_b: isize,
    /// Outer contracted maps (fastest first); `ndim == 0` when `con_run == n_contract`.
    pub(crate) con_a: KeepMap,
    pub(crate) con_b: KeepMap,
    /// Output count and the two operand output maps (output axes fastest first).
    pub(crate) n_out: usize,
    pub(crate) keep_a: KeepMap,
    pub(crate) keep_b: KeepMap,
    /// Output map for writes; only consulted when `c_linear` is false.
    pub(crate) out_c: KeepMap,
    /// True when the sorted output strides are a dense unit progression, so `c` is written at `j`.
    pub(crate) c_linear: bool,
    /// Cross-block split of the contracted indexing and its per-block chunk length.
    pub(crate) split: u32,
    pub(crate) chunk: usize,
}

impl VecDotPlan {
    /// Output groups along `blockIdx.x`.
    pub(crate) fn grid_blocks(&self) -> usize {
        let opb = self.outputs_per_block as usize;
        self.n_out.div_ceil(opb)
    }
}

/// Map capacities the kernels are rendered for. A launch packs every map into the smallest
/// width covering its axes; the by-value kernel argument block is expensive on HIP, so compact
/// maps matter more than one fixed capacity.
pub(super) const MAP_WIDTHS: [usize; 6] = [1, 2, 4, 8, 16, 32];

/// Smallest supported map width covering every map of a launch.
pub(super) fn map_width(maps: &[&KeepMap]) -> usize {
    let max = maps.iter().map(|m| m.ndim as usize).max().unwrap_or(0);
    *MAP_WIDTHS.iter().find(|&&w| w >= max).unwrap_or(&MAX_KEEP_AXES)
}

/// The C declaration every K-order reduction kernel includes before its body, rendered for
/// `width` map axes.
pub(super) fn keep_map_struct(width: usize) -> String {
    format!(
        r#"
struct rstsr_keep_map {{
    unsigned long long ndim;
    unsigned long long shape[{width}];
    long long stride[{width}];
}};

// Input offset of K-order output `j` over a keep part of more than one axis.
// The loop bound is the compile-time width, not `keep.ndim`: a runtime-bounded loop over the
// by-value map makes the compiler promote the struct to local memory, which on this target lands
// in 48 KiB of static LDS and caps occupancy at one block per CU. Constant indices keep it in
// registers and let the extra iterations vanish for shorter maps.
__device__ __forceinline__ rstsr_isz rstsr_keep_offset(rstsr_usz j, rstsr_keep_map keep) {{
    rstsr_isz base = 0;
    #pragma unroll
    for (int i = 0; i < {width}; ++i) {{
        if ((rstsr_usz)i < keep.ndim) {{
            const rstsr_usz s = keep.shape[i];
            base += (rstsr_isz)(j % s) * keep.stride[i];
            j /= s;
        }}
    }}
    return base;
}}

// Input base of K-order output `j`. A one-axis keep part is a multiply; for more axes the
// leader of each lane group computes the offset and broadcasts it, so the cost is per output.
__device__ __forceinline__ rstsr_isz rstsr_keep_base(rstsr_usz j, rstsr_keep_map keep, rstsr_usz lanes) {{
    if (keep.ndim == 0) return 0;
    if (keep.ndim == 1) return (rstsr_isz)j * keep.stride[0];

    // Lane groups never straddle a warp, so a group of 32 or more lanes is led by warp lane 0.
    const unsigned ws = (unsigned)warpSize;
    const unsigned grp = ((unsigned)lanes < ws) ? (unsigned)lanes : ws;
    const unsigned t = (unsigned)threadIdx.x;
    rstsr_isz base = 0;
    if ((t & (grp - 1u)) == 0u) base = rstsr_keep_offset(j, keep);
    return __shfl_sync(RSTSR_WARP_MASK, base, (int)((t & (ws - 1u)) & ~(grp - 1u)));
}}
"#
    )
}

/// Launch geometry for a K-order reduction.
///
/// Separate from [`VecDotPlan`] because the output rule is different: a reduction owns the fresh
/// K-order buffer, while a contraction writes into a caller-provided layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReducePlanK {
    /// Threads cooperating on one output. Power of two, `1..=MAX_LANES`.
    pub(crate) lanes: u32,
    /// Outputs per block; `lanes * outputs_per_block == block`.
    pub(crate) outputs_per_block: u32,
    /// Threads per block.
    pub(crate) block: u32,
    /// Contracted length.
    pub(crate) n_contract: usize,
    /// Inner run length and element step; `con_run == n_contract` is the single-run fast path.
    pub(crate) con_run: usize,
    pub(crate) con_step: isize,
    /// Outer contracted map (fastest first); empty on the single-run fast path.
    pub(crate) con_outer: KeepMap,
    /// Output count and its K-order input map.
    pub(crate) n_out: usize,
    pub(crate) keep: KeepMap,
    /// Cross-block split of the contracted run, and the per-block chunk length.
    pub(crate) split: u32,
    pub(crate) chunk: usize,
}

impl ReducePlanK {
    /// Output groups along `blockIdx.x`.
    pub(crate) fn grid_blocks(&self) -> usize {
        let opb = self.outputs_per_block as usize;
        self.n_out.div_ceil(opb)
    }
}

/// Build the K-order map from the keep layout `lm` and its dense K-order output `lo`.
///
/// The order comes from `lo`'s strides: a dense K-order layout has strictly increasing strides,
/// so sorting by `|stride|` recovers the same axis order `layout_for_array_copy` used. Shape-1
/// axes are dropped (they consume no output index).
fn keep_map(lm: &Layout<IxD>, lo: &Layout<IxD>) -> Result<KeepMap> {
    rstsr_assert_eq!(
        lo.shape(),
        lm.shape(),
        InvalidLayout,
        "{backend} reduce: output shape does not match the keep part"
    )?;

    let mut order: Vec<usize> = (0..lo.ndim()).filter(|&k| lo.shape()[k] > 1).collect();
    if order.len() > MAX_KEEP_AXES {
        rstsr_raise!(
            UnImplemented,
            "{backend} reduce: {} keep axes exceed the by-value map limit ({MAX_KEEP_AXES})",
            order.len()
        )?;
    }
    order.sort_by_key(|&k| (lo.stride()[k].unsigned_abs(), k));

    let mut map = KeepMap::new();
    map.ndim = order.len() as u64;
    for (i, &k) in order.iter().enumerate() {
        map.shape[i] = lo.shape()[k] as u64;
        map.stride[i] = lm.stride()[k] as i64;
    }
    Ok(map)
}

/// Element count in one 32-byte sector, used to price a strided walk.
fn sector_elems(itemsize: usize) -> isize {
    (32 / itemsize.max(1)).max(1) as isize
}

/// Sector waste of a step: a step at least as wide as a sector costs one sector per element.
fn sector_waste(step: isize, itemsize: usize) -> isize {
    step.unsigned_abs().min(sector_elems(itemsize) as usize) as isize
}

/// Minimum per-split budget for reused broadcast operands.
///
/// Splitting a small broadcast footprint further costs more in partial-buffer/combine overhead
/// than it saves in cache misses; this floor also keeps the cap within the smallest common L2.
const CACHE_MIN_CAP: usize = 8 * 1024 * 1024;

/// Per-split budget for reused broadcast operands, derived from the device's L2 size.
///
/// For large L2, use half of it and leave the other half for streaming traffic/output. For small
/// L2 (≤ 8 MiB), use the whole L2 rather than splitting into slices that are too small to amortize
/// the combine; the result never exceeds L2.
fn vecdot_cache_cap(l2_cache_bytes: usize) -> usize {
    let l2 = if l2_cache_bytes == 0 { CACHE_MIN_CAP } else { l2_cache_bytes };
    (l2 / 2).max(l2.min(CACHE_MIN_CAP))
}

/// Split targets as fractions of one device wave (blocks per wave), by workload class.
#[derive(Clone, Copy, Debug)]
struct SplitWaves {
    full_small: (usize, usize),
    full: (usize, usize),
    strided_full: (usize, usize),
    small: (usize, usize),
    logical: (usize, usize),
    value: (usize, usize),
    vec_full: (usize, usize),
    vec_short: (usize, usize),
    vec: (usize, usize),
    gapped: (usize, usize),
}

impl SplitWaves {
    const DEFAULT: Self = Self {
        full_small: (1, 4),
        full: (1, 2),
        strided_full: (2, 1),
        small: (1, 4),
        logical: (1, 1),
        value: (1, 2),
        vec_full: (1, 1),
        vec_short: (1, 2),
        vec: (1, 1),
        gapped: (7, 8),
    };
}

/// Ceil a fraction of one wave to at least one block.
fn wave_target(blocks_per_wave: usize, waves: (usize, usize)) -> usize {
    waves.0.saturating_mul(blocks_per_wave).div_ceil(waves.1.max(1)).max(1)
}

/// Align a split chunk to the vector tile, or to whole contracted runs when a strided/gapped
/// contraction needs sector-aligned segment boundaries.
fn align_chunk(n_contract: usize, split: usize, lanes: u32, con_run: usize) -> (usize, usize) {
    let chunk = n_contract.div_ceil(split.max(1));
    let vec_tile = (lanes as usize * 4).max(4);
    // `con_run` can be far larger than the desired chunk (a broadcast contraction can fold almost
    // the whole tensor into one run); only align to it when it is close to the split chunk.
    let con_run_tile =
        con_run > 1 && con_run < n_contract && con_run >= vec_tile && con_run <= 2 * chunk && con_run % vec_tile == 0;
    let tile = if con_run_tile { con_run } else { vec_tile };
    let chunk = chunk.div_ceil(tile).saturating_mul(tile);
    (n_contract.div_ceil(chunk).max(1), chunk)
}

/// Lanes on the contracted side: a warp normally, more only when the output is too short to fill
/// a block (`n_out = 1` uses all 256 threads of one output).
fn contracted_lanes(n_contract: usize, n_out: usize) -> u32 {
    let want = (BLOCK / n_out.max(1)).next_power_of_two().max(WARP_LANES as usize).min(MAX_LANES as usize);
    let cap = n_contract.next_power_of_two().min(MAX_LANES as usize);
    // A unit-step contraction with a moderate output count leaves the grid below two full waves
    // at 32 lanes; 64 lanes fills it without adding a split (the extra tree stage is cheaper than
    // a partial buffer and combine launch). Small L3-resident contractions keep 32 lanes.
    let want = if n_contract >= 8192 && n_out <= 2048 {
        let need = (512 * BLOCK).div_ceil(n_out.max(1)).next_power_of_two().min(64);
        want.max(need)
    } else {
        want
    };
    want.min(cap) as u32
}

/// Choose lanes by which side is coalesced, never by grid occupancy.
fn choose_lanes(
    n_contract: usize,
    n_out: usize,
    con_step: isize,
    keep_fast: Option<isize>,
    itemsize: usize,
    logical: bool,
) -> u32 {
    let con_unit = con_step == 1;
    let keep_unit = keep_fast == Some(1);

    match keep_fast {
        None => {
            if con_unit {
                contracted_lanes(n_contract, n_out)
            } else {
                n_contract.next_power_of_two().min(WARP_LANES as usize).max(1) as u32
            }
        },
        Some(_) if con_unit => contracted_lanes(n_contract, n_out),
        Some(_) if keep_unit => 1,
        Some(k) => {
            if sector_waste(con_step, itemsize) <= sector_waste(k, itemsize) {
                let mut lanes = n_contract.next_power_of_two().min(WARP_LANES as usize).max(1);
                // Scalar f32 argmax over a stepped run is compute-bound at 32 lanes; a wider
                // lane group shortens each thread's loop (measured best at 128).
                if logical && itemsize == 4 && con_step != 1 && lanes == WARP_LANES as usize {
                    lanes *= 4;
                }
                lanes as u32
            } else {
                1
            }
        },
    }
}

/// Split the contracted run when the output grid is short enough to leave the GPU idle.
///
/// Targets are block counts, not per-output splits. The legacy counts below were tuned around a
/// ~224-block wave; they act as floors on devices with a smaller wave. Larger devices scale the
/// target with [`DeviceTuning::blocks_per_wave`]; gapped multi-output contractions use 7/8 of a
/// wave rounded down to whole output groups. Wave-scaled targets also align chunks to the vector
/// tile (see [`align_chunk`]); unscaled targets keep the legacy geometry exactly.
fn choose_split(
    n_contract: usize,
    n_out: usize,
    lanes: u32,
    groups: usize,
    con_run: usize,
    strided_full: bool,
    logical: bool,
    tuning: DeviceTuning,
) -> (u32, usize) {
    const MIN_SPLIT_WORK: usize = 1 << 20;

    let work = n_contract.saturating_mul(n_out);
    if n_contract < 4 * BLOCK || work < MIN_SPLIT_WORK {
        return (1, n_contract);
    }
    let small = work <= 4 * MIN_SPLIT_WORK;
    let legacy_target = if n_out == 1 {
        if strided_full {
            512
        } else if small {
            64
        } else {
            128
        }
    } else if small {
        64
    } else if logical {
        256
    } else {
        128
    };
    let wave = tuning.blocks_per_wave();
    let waves = SplitWaves::DEFAULT;
    // A full reduction whose contracted axes do not form one contiguous run (for example an
    // F-order `argmax`, whose logical index order keeps the caller's last axis as the run) walks
    // memory at a large stride; it needs more resident threads than a contiguous full reduction
    // to hide that latency.
    let target_blocks = if n_out == 1 {
        if strided_full {
            legacy_target.max(wave_target(wave, waves.strided_full))
        } else if small {
            legacy_target.max(wave_target(wave, waves.full_small))
        } else {
            legacy_target.max(wave_target(wave, waves.full))
        }
    } else if !small && con_run < n_contract {
        // Gapped value/argmax contractions with several outputs: fill at most one wave, in whole
        // output groups, so no sparse tail wave is left behind.
        let target = wave_target(wave, waves.gapped);
        (target / groups.max(1)).max(1) * groups.max(1)
    } else if small {
        legacy_target.max(wave_target(wave, waves.small))
    } else if logical {
        legacy_target.max(wave_target(wave, waves.logical))
    } else {
        legacy_target.max(wave_target(wave, waves.value))
    };
    let wave_scaled = target_blocks != legacy_target;
    if groups >= target_blocks {
        return (1, n_contract);
    }
    let target = target_blocks.div_ceil(groups).max(1);
    let max_split = (n_contract / (lanes as usize * 4)).clamp(1, 512.max(target_blocks));
    let split = target.min(max_split).max(1);
    let (split, mut chunk) = if wave_scaled {
        align_chunk(n_contract, split, lanes, con_run)
    } else {
        let chunk = n_contract.div_ceil(split);
        (n_contract.div_ceil(chunk).max(1), chunk)
    };
    if split == 1 {
        chunk = n_contract;
    }
    (split as u32, chunk)
}

/// Live contracted axes: shape-1 axes carry no index and impose no order.
fn live_axes(l: &Layout<IxD>) -> Vec<usize> {
    (0..l.ndim()).filter(|&k| l.shape()[k] > 1).collect()
}

/// Longest constant-step slice of the contracted axes in `|stride|` order.
///
/// Any visit order is valid for a value reduction, so the slice is free to pick whichever axes form
/// an arithmetic progression; a step-1 slice is always preferred so the kernel can put lanes on it.
fn free_run(l: &Layout<IxD>, live: &[usize]) -> Result<ContractRun> {
    if live.is_empty() {
        return Ok(ContractRun { run_len: 1, step: 1, outer: KeepMap::new() });
    }
    let mut sorted = live.to_vec();
    sorted.sort_by_key(|&k| (l.stride()[k].unsigned_abs(), k));

    // `(start, end, run_len, step)`; prefer unit step, then the longest run, then the innermost
    // one.
    let mut best: Option<(usize, usize, usize, isize)> = None;
    for s in 0..sorted.len() {
        let step = l.stride()[sorted[s]];
        let mut run_len = l.shape()[sorted[s]];
        let mut expect = step as i128 * l.shape()[sorted[s]] as i128;
        let mut e = s + 1;
        while e < sorted.len() && l.stride()[sorted[e]] as i128 == expect {
            run_len = run_len.saturating_mul(l.shape()[sorted[e]]);
            expect = expect.saturating_mul(l.shape()[sorted[e]] as i128);
            e += 1;
        }
        let unit = step == 1;
        let better = match best {
            None => true,
            Some((bs, _, b_len, b_step)) => {
                let b_unit = b_step == 1;
                (unit && !b_unit)
                    || (unit == b_unit && run_len > b_len)
                    || (unit == b_unit && run_len == b_len && s < bs)
            },
        };
        if better {
            best = Some((s, e, run_len, step));
        }
    }
    let (s, e, run_len, step) = best.expect("live is nonempty");
    let chosen = &sorted[s..e];
    let outer_axes: Vec<usize> = sorted.iter().copied().filter(|k| !chosen.contains(k)).collect();
    let outer = KeepMap::from_order(l.shape(), l.stride(), &outer_axes)?;
    Ok(ContractRun { run_len, step, outer })
}

/// Longest constant-step suffix of the caller-order contracted axes.
///
/// The enumeration `m` is the caller-order C-order ravel index: the last caller axis varies
/// fastest, so only a suffix can be folded into the run while keeping `m` equal to the logical
/// index.
fn logical_run(l: &Layout<IxD>, live: &[usize]) -> Result<ContractRun> {
    if live.is_empty() {
        return Ok(ContractRun { run_len: 1, step: 1, outer: KeepMap::new() });
    }
    let last = *live.last().expect("live is nonempty");
    let step = l.stride()[last];
    let mut run_len = l.shape()[last];
    let mut start = live.len() - 1;
    while start > 0 {
        let prev = live[start - 1];
        let expect = step as i128 * run_len as i128;
        if l.stride()[prev] as i128 == expect {
            run_len = run_len.saturating_mul(l.shape()[prev]);
            start -= 1;
        } else {
            break;
        }
    }
    // Prefix axes stay in caller order outermost-first; the map stores fastest first.
    let outer_axes: Vec<usize> = live[..start].iter().rev().copied().collect();
    let outer = KeepMap::from_order(l.shape(), l.stride(), &outer_axes)?;
    Ok(ContractRun { run_len, step, outer })
}

/// Decompose the contracted part into its inner constant-step run and outer offset map.
pub(crate) fn decompose_contract(l: &Layout<IxD>, order: ContractOrder) -> Result<ContractRun> {
    if l.size() == 0 {
        return Ok(ContractRun { run_len: 0, step: 1, outer: KeepMap::new() });
    }
    let live = live_axes(l);
    match order {
        ContractOrder::Free => free_run(l, &live),
        ContractOrder::Logical => logical_run(l, &live),
    }
}

/// Plan a **reduction**: the output is the fresh K-order layout from `layout_for_array_copy`,
/// so the kernel enumerates `j` in K order and writes the dense buffer directly.
///
/// `lc` is the layout the caller allocated; its shape/strides must equal the canonical K-order
/// layout or the write pattern would not match the buffer.
pub(crate) fn classify_reduce_k(
    la: &Layout<IxD>,
    lc: &Layout<IxD>,
    axes: &[isize],
    itemsize: usize,
    tuning: DeviceTuning,
) -> Result<ReducePlanK> {
    classify_reduce_k_ordered(la, lc, axes, itemsize, ContractOrder::Free, tuning)
}

/// [`classify_reduce_k`] with an explicit contracted enumeration-order policy.
///
/// Arg reductions pass [`ContractOrder::Logical`] so the kernel's `m` is the caller-order ravel
/// index; value reductions use [`ContractOrder::Free`].
pub(crate) fn classify_reduce_k_ordered(
    la: &Layout<IxD>,
    lc: &Layout<IxD>,
    axes: &[isize],
    itemsize: usize,
    order: ContractOrder,
    tuning: DeviceTuning,
) -> Result<ReducePlanK> {
    let (las, lm) = la.dim_split_axes(axes)?;
    let lo = layout_for_array_copy(&lm, TensorIterOrder::K)?;
    rstsr_assert_eq!(lo.shape(), lc.shape(), InvalidLayout, "{backend} reduce: output shape is not K-order")?;
    rstsr_assert_eq!(lo.stride(), lc.stride(), InvalidLayout, "{backend} reduce: output strides are not K-order")?;

    let n_contract = las.size();
    let n_out = lo.size();
    let keep = keep_map(&lm, &lo)?;

    if n_contract == 0 || n_out == 0 {
        return Ok(ReducePlanK {
            lanes: 1,
            outputs_per_block: BLOCK as u32,
            block: BLOCK as u32,
            n_contract,
            con_run: 0,
            con_step: 1,
            con_outer: KeepMap::new(),
            n_out,
            keep,
            split: 1,
            chunk: 0,
        });
    }

    let run = decompose_contract(&las, order)?;
    let (con_run, con_step, con_outer) = (run.run_len, run.step, run.outer);
    let logical = matches!(order, ContractOrder::Logical);

    let lanes = choose_lanes(n_contract, n_out, con_step, keep.fastest_stride(), itemsize, logical);
    let outputs_per_block = BLOCK as u32 / lanes;
    let groups = n_out.div_ceil(outputs_per_block as usize);
    let (split, chunk) = choose_split(n_contract, n_out, lanes, groups, con_run, con_run < n_contract, logical, tuning);

    Ok(ReducePlanK {
        lanes,
        outputs_per_block,
        block: BLOCK as u32,
        n_contract,
        con_run,
        con_step,
        con_outer,
        n_out,
        keep,
        split,
        chunk,
    })
}

/// Candidate contracted-axis orders: permutations of positions into `live`, outermost first.
///
/// Exhaustive up to four axes; beyond that, caller order, reverse, and stride-sorted orders are the
/// plausible candidates and an exhaustive search would not pay for itself.
fn candidate_orders(las: &Layout<IxD>, lbs: &Layout<IxD>, live: &[usize]) -> Vec<Vec<usize>> {
    fn permute(prefix: &mut Vec<usize>, rest: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if rest.is_empty() {
            out.push(prefix.clone());
            return;
        }
        for i in 0..rest.len() {
            let v = rest.remove(i);
            prefix.push(v);
            permute(prefix, rest, out);
            prefix.pop();
            rest.insert(i, v);
        }
    }
    let k = live.len();
    let mut out = Vec::new();
    if k <= 4 {
        let mut rest: Vec<usize> = (0..k).collect();
        permute(&mut Vec::new(), &mut rest, &mut out);
    } else {
        let id: Vec<usize> = (0..k).collect();
        out.push(id.clone());
        out.push(id.iter().rev().copied().collect());
        let mut by_a = id.clone();
        by_a.sort_by_key(|&i| (core::cmp::Reverse(las.stride()[live[i]].unsigned_abs()), i));
        out.push(by_a);
        let mut by_b = id;
        by_b.sort_by_key(|&i| (core::cmp::Reverse(lbs.stride()[live[i]].unsigned_abs()), i));
        out.push(by_b);
    }
    out
}

/// Longest suffix of `p` that is a constant-step run in **both** operands.
///
/// Returns `(suffix_start, run_len, step_a, step_b)`. `p` lists positions into `live`, outermost
/// first, so the suffix is the innermost set of contracted axes.
fn common_run(las: &Layout<IxD>, lbs: &Layout<IxD>, live: &[usize], p: &[usize]) -> (usize, usize, isize, isize) {
    let last = live[*p.last().expect("nonempty order")];
    let step_a = las.stride()[last];
    let step_b = lbs.stride()[last];
    let mut run_len = las.shape()[last];
    let mut exp_a = step_a as i128 * run_len as i128;
    let mut exp_b = step_b as i128 * run_len as i128;
    let mut start = p.len() - 1;
    while start > 0 {
        let axis = live[p[start - 1]];
        if las.stride()[axis] as i128 == exp_a && lbs.stride()[axis] as i128 == exp_b {
            run_len = run_len.saturating_mul(las.shape()[axis]);
            exp_a = exp_a.saturating_mul(las.shape()[axis] as i128);
            exp_b = exp_b.saturating_mul(las.shape()[axis] as i128);
            start -= 1;
        } else {
            break;
        }
    }
    (start, run_len, step_a, step_b)
}

/// Decide how to decompose a contraction over `axes_a` / `axes_b` into a [`VecDotPlan`].
///
/// Both operands' output parts are aligned to `lc` and mapped through `lc`'s storage order; the
/// contracted parts share a common inner run and carry per-operand outer maps. `order` is the
/// device's default order, which decides how lower-rank output parts broadcast against `lc`.
/// `tuning` is the per-device plan tuning; its L2 size bounds how much broadcast-reuse data one
/// contracted split may keep resident and its blocks-per-wave sets the split target.
pub(crate) fn classify_vecdot(
    la: &Layout<IxD>,
    lb: &Layout<IxD>,
    lc: &Layout<IxD>,
    axes_a: &[isize],
    axes_b: &[isize],
    itemsize: usize,
    order: FlagOrder,
    tuning: DeviceTuning,
) -> Result<VecDotPlan> {
    let (las, lam) = la.dim_split_axes(axes_a)?;
    let (lbs, lbm) = lb.dim_split_axes(axes_b)?;
    rstsr_assert_eq!(
        las.shape(),
        lbs.shape(),
        InvalidLayout,
        "the dimensions of a and b along the contracted axis should be the same"
    )?;

    // Align both operand output parts to `lc`. The equality check verifies that `lc` really is a
    // broadcast of the remaining parts.
    let (lc_aligned, lam) = broadcast_layout_to_first(lc, &lam, order)?;
    let (lc_aligned, lbm) = broadcast_layout_to_first(&lc_aligned, &lbm, order)?;
    rstsr_assert_eq!(lc_aligned, *lc, InvalidLayout, "layout of c is not a broadcast of a/b after axis sum")?;

    let n_contract = las.size();
    let n_out = lc.size();

    if n_contract > 0 && n_out > 0 && lc.is_broadcasted() {
        rstsr_raise!(
            InvalidLayout,
            "{backend} vecdot: output layout must not be broadcast (shape {:?}, strides {:?})",
            lc.shape(),
            lc.stride()
        )?;
    }

    // Output axes in the output buffer's storage order (fastest first); shape-1 axes are inert.
    let mut out_order: Vec<usize> = (0..lc.ndim()).filter(|&k| lc.shape()[k] > 1).collect();
    out_order.sort_by_key(|&k| (lc.stride()[k].unsigned_abs(), k));
    let out_shape: Vec<usize> = out_order.iter().map(|&k| lc.shape()[k]).collect();
    let sa: Vec<isize> = out_order.iter().map(|&k| lam.stride()[k]).collect();
    let sb: Vec<isize> = out_order.iter().map(|&k| lbm.stride()[k]).collect();
    let sc: Vec<isize> = out_order.iter().map(|&k| lc.stride()[k]).collect();
    let keep_a = KeepMap::from_shape_stride(&out_shape, &sa)?;
    let keep_b = KeepMap::from_shape_stride(&out_shape, &sb)?;
    let out_c = KeepMap::from_shape_stride(&out_shape, &sc)?;

    // Dense output fast path: sorted output strides are 1, s0, s0*s1, ...
    let mut c_linear = true;
    let mut expect: i128 = 1;
    for i in 0..out_shape.len() {
        if lc.stride()[out_order[i]] as i128 != expect {
            c_linear = false;
            break;
        }
        expect = expect.saturating_mul(out_shape[i] as i128);
    }

    if n_contract == 0 || n_out == 0 {
        return Ok(VecDotPlan {
            lanes: 1,
            outputs_per_block: BLOCK as u32,
            block: BLOCK as u32,
            n_contract,
            con_run: 0,
            step_a: 1,
            step_b: 1,
            con_a: KeepMap::new(),
            con_b: KeepMap::new(),
            n_out,
            keep_a,
            keep_b,
            out_c,
            c_linear,
            split: 1,
            chunk: 0,
        });
    }

    let live: Vec<usize> = (0..las.ndim()).filter(|&p| las.shape()[p] > 1).collect();
    let (con_run, step_a, step_b, con_a, con_b) = if live.is_empty() {
        (1, 1, 1, KeepMap::new(), KeepMap::new())
    } else {
        let mut best: Option<(Vec<usize>, usize, usize, isize, isize)> = None;
        for p in candidate_orders(&las, &lbs, &live) {
            let (start, run_len, sa, sb) = common_run(&las, &lbs, &live, &p);
            let unit_both = sa == 1 && sb == 1;
            let better = match &best {
                None => true,
                Some((_, _, b_len, bsa, bsb)) => {
                    let b_unit = *bsa == 1 && *bsb == 1;
                    run_len > *b_len || (run_len == *b_len && unit_both && !b_unit)
                },
            };
            if better {
                best = Some((p, start, run_len, sa, sb));
            }
        }
        let (p, start, run_len, sa, sb) = best.expect("live is nonempty");
        let outer_shape: Vec<usize> = p[..start].iter().rev().map(|&pos| las.shape()[live[pos]]).collect();
        let outer_sa: Vec<isize> = p[..start].iter().rev().map(|&pos| las.stride()[live[pos]]).collect();
        let outer_sb: Vec<isize> = p[..start].iter().rev().map(|&pos| lbs.stride()[live[pos]]).collect();
        let con_a = KeepMap::from_shape_stride(&outer_shape, &outer_sa)?;
        let con_b = KeepMap::from_shape_stride(&outer_shape, &outer_sb)?;
        (run_len, sa, sb, con_a, con_b)
    };

    // --- geometry ------------------------------------------------------------------------------
    //
    // Two coalescing regimes decide where lanes go:
    // - a unit-step contraction puts lanes there, and extra lanes are cheap occupancy;
    // - a unit-step output keeps lanes on the output (`lanes = 1`), unless the output is short:
    //   then 16 lanes coalesce both operands through adjacent output columns (one 32-byte sector
    //   serves 4 f64 values) and the extra blocks fill the GPU;
    // - strided on both sides: the cheaper side gets the lanes; a tie still uses 16 lanes for the
    //   same sector sharing, never 1.
    let con_unit = step_a == 1 && step_b == 1;
    let out_fast_a = keep_a.fastest_stride();
    let out_fast_b = keep_b.fastest_stride();
    let out_unit = n_out > 1 && out_fast_a == Some(1) && out_fast_b == Some(1);
    let cap = n_contract.next_power_of_two().min(MAX_LANES as usize).max(1);
    let small_out = if n_out < 32 { (BLOCK / n_out.max(1)).next_power_of_two().min(MAX_LANES as usize) } else { 1 };
    let base = if con_unit {
        // Aim the grid at one broad wave (256 blocks; 512 for DRAM-sized contractions) instead of
        // splitting to a tiny chunk. High lanes are free here: each lane still streams a long
        // contiguous slice, and the warp tree hides the extra stage.
        let target = if n_contract >= 8192 && n_out >= 512 { 512 } else { 256 };
        let need = (target * BLOCK).div_ceil(n_out.max(1)).next_power_of_two();
        let min_lanes = if n_out <= 6144 && n_contract < 8192 { 16 } else { 32 };
        let work_cap = (n_contract / 8).max(1).next_power_of_two().min(MAX_LANES as usize).min(cap);
        need.max(min_lanes).min(work_cap).max(1)
    } else if step_a == 0 && step_b == 0 {
        // A constant contraction already shares one address across lanes; lanes only waste
        // outputs per warp.
        1
    } else if out_unit && n_out <= 2048 {
        16
    } else if out_unit {
        1
    } else {
        let con_waste = sector_waste(step_a, itemsize).max(sector_waste(step_b, itemsize));
        let out_waste = match (out_fast_a, out_fast_b) {
            (Some(a), Some(b)) => sector_waste(a, itemsize).max(sector_waste(b, itemsize)),
            _ => isize::MAX,
        };
        if con_waste < out_waste {
            WARP_LANES as usize
        } else if con_waste == out_waste {
            16
        } else {
            1
        }
    };
    // Tiny outputs still have to fill a block; the contraction split handles the rest of the grid.
    let lanes = base.max(small_out).next_power_of_two().min(cap).max(1) as u32;
    let outputs_per_block = BLOCK as u32 / lanes;
    let groups = n_out.div_ceil(outputs_per_block as usize);

    // Splits serve two independent purposes: fill the GPU when the output grid is short, and keep
    // broadcast operands' reused footprint inside L2 between output copies.
    let floor_target = if n_out == 1 {
        256
    } else if lanes <= 16 && n_out <= 2048 {
        // Short, narrow-output contractions are already latency-bound; a partial/combine round
        // trip costs more than the extra blocks.
        0
    } else if lanes <= 16 {
        128
    } else {
        256
    };
    let target = if floor_target == 0 {
        0
    } else {
        let wave = tuning.blocks_per_wave();
        let waves = SplitWaves::DEFAULT;
        let scaled = if n_out == 1 {
            wave_target(wave, waves.vec_full)
        } else if lanes <= 16 {
            wave_target(wave, waves.vec_short)
        } else {
            wave_target(wave, waves.vec)
        };
        floor_target.max(scaled)
    };
    let max_split = (n_contract / (lanes as usize * 4).max(1)).clamp(1, 512.max(target));
    let mut split = 1usize;
    if target > 0 && groups < target && n_contract > 0 {
        split = target.div_ceil(groups).min(max_split).max(1);
    }
    let has_broadcast_keep = |k: &KeepMap| (0..k.ndim as usize).any(|i| k.shape[i] > 1 && k.stride[i] == 0);
    let mut reuse_bytes = 0usize;
    for k in [&keep_a, &keep_b] {
        if has_broadcast_keep(k) {
            let prod: usize = (0..k.ndim as usize).filter(|&i| k.stride[i] != 0).map(|i| k.shape[i] as usize).product();
            reuse_bytes = reuse_bytes.saturating_add(prod.saturating_mul(n_contract).saturating_mul(itemsize));
        }
    }
    // Budget the total reused footprint from the device's L2 (half of large L2; see
    // `vecdot_cache_cap`). No L3/Infinity-Cache assumption: L2 exists on every CUDA/HIP GPU.
    let cache_cap = vecdot_cache_cap(tuning.l2_cache_bytes);
    let cache_split = if reuse_bytes > cache_cap { reuse_bytes.div_ceil(cache_cap) } else { 1 };
    split = split.max(cache_split).min(max_split).max(1);
    let chunk = n_contract.div_ceil(split);
    let split = n_contract.div_ceil(chunk).max(1) as u32;

    Ok(VecDotPlan {
        lanes,
        outputs_per_block,
        block: BLOCK as u32,
        n_contract,
        con_run,
        step_a,
        step_b,
        con_a,
        con_b,
        n_out,
        keep_a,
        keep_b,
        out_c,
        c_linear,
        split,
        chunk,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(shape: &[usize], stride: &[isize], offset: usize) -> Layout<IxD> {
        Layout::<IxD>::new(shape.to_vec(), stride.to_vec(), offset).unwrap()
    }

    /// Dense row-major layout of `shape`.
    fn c_layout(shape: &[usize]) -> Layout<IxD> {
        let mut stride = vec![0isize; shape.len()];
        let mut s = 1isize;
        for k in (0..shape.len()).rev() {
            stride[k] = s;
            s *= shape[k] as isize;
        }
        layout(shape, &stride, 0)
    }

    fn plan(la: &Layout<IxD>, lb: &Layout<IxD>, lc: &Layout<IxD>, axes_a: &[isize], axes_b: &[isize]) -> VecDotPlan {
        classify_vecdot(la, lb, lc, axes_a, axes_b, 8, RowMajor, DeviceTuning::test_device()).unwrap()
    }

    #[test]
    fn cache_cap_fits_l2_and_avoids_tiny_slices() {
        let mib = 1024 * 1024;
        assert_eq!(vecdot_cache_cap(0), 8 * mib);
        assert_eq!(vecdot_cache_cap(4 * mib), 4 * mib);
        assert_eq!(vecdot_cache_cap(8 * mib), 8 * mib);
        assert_eq!(vecdot_cache_cap(12 * mib), 8 * mib);
        assert_eq!(vecdot_cache_cap(32 * mib), 16 * mib);
        assert_eq!(vecdot_cache_cap(50 * mib), 25 * mib);
        assert_eq!(vecdot_cache_cap(96 * mib), 48 * mib);
    }

    /// Plans follow the ordinal's attributes: the same shapes on a 28-SM / 8 MiB-L2 device, a
    /// 36-SM / 6-blocks-per-SM laptop, and a 132-SM / 50 MiB-L2 part must not share tuned values.
    #[test]
    fn device_attributes_drive_split_targets_and_cache_cap() {
        let mib = 1024 * 1024;
        let rx = DeviceTuning { sm_count: 28, max_threads_per_sm: 2048, l2_cache_bytes: 8 * mib };
        let rev = DeviceTuning { sm_count: 36, max_threads_per_sm: 1536, l2_cache_bytes: 32 * mib };
        let h100 = DeviceTuning { sm_count: 132, max_threads_per_sm: 2048, l2_cache_bytes: 50 * mib };
        assert_eq!((rx.blocks_per_wave(), rev.blocks_per_wave(), h100.blocks_per_wave()), (224, 216, 1056));

        // 16M-element full reduction: the tuned 128-block floor holds on both ~220-block waves;
        // the 132-SM part scales to half a wave, which chunk alignment lands on 512 blocks.
        let la = c_layout(&[4096, 4096]);
        let lc = layout(&[], &[], 0);
        let split = |tuning| classify_reduce_k(&la, &lc, &[0, 1], 8, tuning).unwrap().split;
        assert_eq!((split(rx), split(rev), split(h100)), (128, 128, 512));

        // Gapped multi-output contraction: 7/8 wave in whole 32-group units, then chunk alignment.
        // RX gets 192 blocks (6 splits), rev 128 blocks (4 splits after con_run tiling), H100 512.
        let lga = layout(&[16, 128, 8192], &[(128 * 8192) as isize, 8192, 1], 0);
        let lgc = c_layout(&[128]);
        let gapped = |tuning, order| classify_reduce_k_ordered(&lga, &lgc, &[0, 2], 8, order, tuning).unwrap().split;
        assert_eq!(
            (gapped(rx, ContractOrder::Free), gapped(rev, ContractOrder::Free), gapped(h100, ContractOrder::Free)),
            (6, 4, 16)
        );
        assert_eq!(
            (
                gapped(rx, ContractOrder::Logical),
                gapped(rev, ContractOrder::Logical),
                gapped(h100, ContractOrder::Logical)
            ),
            (6, 4, 16)
        );

        // Same broadcast vecdot: cache cap scales with L2 and the split target with the wave.
        let (t, s, p, i) = (6usize, 6usize, 2048usize, 512usize);
        let a = layout(&[t, s, p, i], &[(p * i) as isize, 0, i as isize, 1], 0);
        let b = layout(&[t, s, p, i], &[0, (p * i) as isize, i as isize, 1], 0);
        let c = c_layout(&[t, s, i]);
        let split = |tuning| classify_vecdot(&a, &b, &c, &[2], &[2], 8, RowMajor, tuning).unwrap().split;
        // 96 MiB reused: 12 x 8 MiB on RX, 6 x 16 MiB on rev, 8 x 25 MiB on the larger target/wave.
        assert_eq!((split(rx), split(rev), split(h100)), (12, 6, 8));
    }

    fn geometry(p: &VecDotPlan) -> (u32, u32, usize, u32, usize) {
        (p.lanes, p.outputs_per_block, p.grid_blocks(), p.split, p.chunk)
    }

    /// Element offset from a [`KeepMap`], using the same `j % shape` walk as the kernel.
    fn map_offset(map: &KeepMap, mut j: usize) -> isize {
        let mut off = 0;
        for i in 0..map.ndim as usize {
            let s = map.shape[i] as usize;
            off += (j % s) as isize * map.stride[i] as isize;
            j /= s;
        }
        off
    }

    fn stride(map: &KeepMap, i: usize) -> isize {
        map.stride[i] as isize
    }

    fn map_product(map: &KeepMap) -> usize {
        (0..map.ndim as usize).map(|i| map.shape[i] as usize).product()
    }

    /// Required case `pi,pi->p`, output-coalesced shape: lanes on the contraction, grid split.
    #[test]
    fn pi_pi_uses_contracted_lanes_and_split() {
        let (p, i) = (512usize, 2048usize);
        let (a, b, c) = (c_layout(&[p, i]), c_layout(&[p, i]), c_layout(&[p]));
        let p = plan(&a, &b, &c, &[1], &[1]);
        assert_eq!((p.con_run, p.step_a, p.step_b), (i, 1, 1));
        assert_eq!((p.con_a.ndim, p.con_b.ndim), (0, 0));
        assert_eq!((p.keep_a.ndim, p.keep_a.shape[0], stride(&p.keep_a, 0)), (1, 512, i as isize));
        assert!(p.c_linear);
        assert_eq!(geometry(&p), (128, 2, 256, 1, 2048));
    }

    /// Required case `ip,ip->p`: output is unit-stride, lanes sit on the output axis.
    #[test]
    fn ip_ip_uses_output_lanes_and_split() {
        let (i, p) = (2048usize, 512usize);
        let (a, b, c) = (c_layout(&[i, p]), c_layout(&[i, p]), c_layout(&[p]));
        let pl = plan(&a, &b, &c, &[0], &[0]);
        assert_eq!((pl.con_run, pl.step_a, pl.step_b), (i, p as isize, p as isize));
        assert_eq!((stride(&pl.keep_a, 0), stride(&pl.keep_b, 0)), (1, 1));
        // Unit output coalesces 16 adjacent outputs per block; no split for a short output.
        assert_eq!(geometry(&pl), (16, 16, 32, 1, 2048));

        // The (2048, 512) shape leaves the contracted run too short to split: fewer blocks.
        let (i, p) = (512usize, 2048usize);
        let (a, b, c) = (c_layout(&[i, p]), c_layout(&[i, p]), c_layout(&[p]));
        let pl = plan(&a, &b, &c, &[0], &[0]);
        assert_eq!(geometry(&pl), (16, 16, 128, 1, 512));
    }

    /// Required case `pi,ip->p`: one operand's output is strided, so lanes stay on outputs and the
    /// split fills the grid.
    #[test]
    fn pi_ip_pairs_contracted_axes_in_place() {
        let (p, i) = (512usize, 2048usize);
        let (a, b, c) = (c_layout(&[p, i]), c_layout(&[i, p]), c_layout(&[p]));
        let pl = plan(&a, &b, &c, &[1], &[0]);
        assert_eq!((pl.con_run, pl.step_a, pl.step_b), (i, 1, p as isize));
        assert_eq!((stride(&pl.keep_a, 0), stride(&pl.keep_b, 0)), (i as isize, 1));
        assert_eq!((pl.con_a.ndim, pl.con_b.ndim), (0, 0));
        // A tie uses 16 lanes to share sectors on both operands; no split for a short output.
        assert_eq!(geometry(&pl), (16, 16, 32, 1, 2048));
    }

    /// Transposed operands: the output axis is unit-stride in both, so output lanes win.
    #[test]
    fn transposed_views_use_output_lanes() {
        let (p, i) = (512usize, 2048usize);
        let a = layout(&[p, i], &[1, p as isize], 0);
        let b = layout(&[p, i], &[1, p as isize], 0);
        let c = c_layout(&[p]);
        let pl = plan(&a, &b, &c, &[1], &[1]);
        assert_eq!((pl.step_a, pl.step_b), (p as isize, p as isize));
        assert_eq!((stride(&pl.keep_a, 0), stride(&pl.keep_b, 0)), (1, 1));
        assert_eq!(geometry(&pl), (16, 16, 32, 1, 2048));
    }

    /// Stepped on both sides: the output has lower sector waste than the contraction, so lanes sit
    /// on the contraction instead of the output.
    #[test]
    fn step2_uses_the_contracted_side() {
        let (p, i) = (2048usize, 2048usize);
        let a = layout(&[p, i], &[(2 * i) as isize, 2], 0);
        let b = layout(&[p, i], &[(2 * i) as isize, 2], 0);
        let c = c_layout(&[p]);
        let pl = plan(&a, &b, &c, &[1], &[1]);
        assert_eq!((pl.con_run, pl.step_a, pl.step_b), (i, 2, 2));
        assert_eq!(stride(&pl.keep_a, 0), (2 * i) as isize);
        assert_eq!(geometry(&pl), (32, 8, 256, 1, 2048));
    }

    /// Required case `tpi,pi->ti`: contract the middle axis, keep `t` and the unit-stride `i`.
    #[test]
    fn tpi_pi_to_ti_is_output_coalesced() {
        let (t, p, i) = (6usize, 512usize, 2048usize);
        let (a, b, c) = (c_layout(&[t, p, i]), c_layout(&[p, i]), c_layout(&[t, i]));
        let pl = plan(&a, &b, &c, &[1], &[0]);
        assert_eq!((pl.con_run, pl.step_a, pl.step_b), (p, i as isize, i as isize));
        assert_eq!(stride(&pl.keep_a, 0), 1);
        assert_eq!((stride(&pl.keep_b, 0), pl.keep_b.shape[0]), (1, i as u64));
        assert_eq!(geometry(&pl), (1, 256, 48, 3, 171));
    }

    /// Required case `tpi,pi->tp`: contract the trailing unit axis, so lanes sit on it.
    #[test]
    fn tpi_pi_to_tp_uses_contracted_lanes() {
        let (t, p, i) = (6usize, 512usize, 2048usize);
        let (a, b, c) = (c_layout(&[t, p, i]), c_layout(&[p, i]), c_layout(&[t, p]));
        let pl = plan(&a, &b, &c, &[2], &[1]);
        assert_eq!((pl.con_run, pl.step_a, pl.step_b), (i, 1, 1));
        assert_eq!((stride(&pl.keep_a, 0), stride(&pl.keep_b, 0)), (i as isize, i as isize));
        assert_eq!(geometry(&pl), (32, 8, 384, 1, 2048));

        // Wide output needs no split at all.
        let (a, b, c) = (c_layout(&[t, 2048, 512]), c_layout(&[2048, 512]), c_layout(&[t, 2048]));
        let pl = plan(&a, &b, &c, &[2], &[1]);
        assert_eq!(geometry(&pl), (32, 8, 1536, 1, 512));
    }

    /// Required case `tpi,spi->tsi`: broadcast `t` and `s`, contract `p`, keep unit-stride `i`.
    #[test]
    fn tpi_spi_to_tsi_keeps_broadcast_output_maps() {
        let (t, s, p, i) = (6usize, 6usize, 2048usize, 512usize);
        // a: (t, 1, p, i) -> (t, s, p, i); b: (1, s, p, i) -> (t, s, p, i).
        let a = layout(&[t, s, p, i], &[(p * i) as isize, 0, i as isize, 1], 0);
        let b = layout(&[t, s, p, i], &[0, (p * i) as isize, i as isize, 1], 0);
        let c = c_layout(&[t, s, i]);
        let pl = plan(&a, &b, &c, &[2], &[2]);
        assert_eq!((pl.con_run, pl.step_a, pl.step_b), (p, i as isize, i as isize));
        // Sorted output order: i (stride 1), then s (stride i), then t (stride s*i).
        assert_eq!((stride(&pl.keep_a, 0), stride(&pl.keep_a, 1), stride(&pl.keep_a, 2)), (1, 0, (p * i) as isize));
        assert_eq!((stride(&pl.keep_b, 0), stride(&pl.keep_b, 1), stride(&pl.keep_b, 2)), (1, (p * i) as isize, 0));
        // Both operands broadcast: a ~100 MiB reuse footprint splits into ~8 MiB (one L2) slices.
        assert_eq!(geometry(&pl), (1, 256, 72, 12, 171));

        // Same reuse footprint, wider output: the occupancy target is already met, so only the
        // cache split remains.
        let (t, s, p, i) = (6usize, 6usize, 512usize, 2048usize);
        let a = layout(&[t, s, p, i], &[(p * i) as isize, 0, i as isize, 1], 0);
        let b = layout(&[t, s, p, i], &[0, (p * i) as isize, i as isize, 1], 0);
        let pl = plan(&a, &b, &c_layout(&[t, s, i]), &[2], &[2]);
        assert_eq!(geometry(&pl), (1, 256, 288, 12, 43));
    }

    /// Two contracted axes with opposite memory orders: the permutation search keeps a common run
    /// (`j`) and pushes the mismatched outer axis (`i`) into per-operand maps.
    #[test]
    fn mixed_axis_order_contracts_through_common_run_and_outer_maps() {
        let (t, p, i) = (2usize, 3usize, 8usize);
        let a = c_layout(&[t, p, i]);
        // Shape (i, p), caller axes (1, 0) so the contracted axes are (p, i) in caller order.
        let b = c_layout(&[i, p]);
        let c = c_layout(&[t]);
        let pl = plan(&a, &b, &c, &[1, 2], &[1, 0]);
        assert_eq!((pl.con_run, pl.step_a, pl.step_b), (i, 1, p as isize));
        assert_eq!((pl.con_a.shape[0], stride(&pl.con_a, 0)), (p as u64, i as isize));
        assert_eq!((pl.con_b.shape[0], stride(&pl.con_b, 0)), (p as u64, 1));
        assert_eq!((stride(&pl.keep_a, 0), stride(&pl.keep_b, 0)), ((p * i) as isize, 0));
        assert_eq!(geometry(&pl), (32, 8, 1, 1, 24));
    }

    /// The free-order reduction decomposition takes the unit-step slice even when it is not the
    /// caller-order suffix; the logical decomposition can only fold a suffix.
    #[test]
    fn reduction_decomposition_free_vs_logical() {
        // axes (i, j) have strides (1, 16): a unit run on i, and a constant run of step 16 on j.
        let la = layout(&[8, 8, 8], &[256, 1, 16], 0);
        let (_, lm) = la.dim_split_axes(&[1, 2]).unwrap();
        let lc = layout_for_array_copy(&lm, TensorIterOrder::K).unwrap();

        let free = decompose_contract(&la.dim_split_axes(&[1, 2]).unwrap().0, ContractOrder::Free).unwrap();
        assert_eq!((free.run_len, free.step), (8, 1));
        assert_eq!((free.outer.ndim, free.outer.shape[0], stride(&free.outer, 0)), (1, 8, 16));

        let logical = decompose_contract(&la.dim_split_axes(&[1, 2]).unwrap().0, ContractOrder::Logical).unwrap();
        assert_eq!((logical.run_len, logical.step), (8, 16));
        assert_eq!((logical.outer.ndim, logical.outer.shape[0], stride(&logical.outer, 0)), (1, 8, 1));

        let pf = classify_reduce_k(&la, &lc, &[1, 2], 8, DeviceTuning::test_device()).unwrap();
        let pl = classify_reduce_k_ordered(&la, &lc, &[1, 2], 8, ContractOrder::Logical, DeviceTuning::test_device())
            .unwrap();
        assert_eq!(pf.n_contract, pl.n_contract);
        assert_eq!((pf.con_run, pf.con_step), (8, 1));
        assert_eq!((pl.con_run, pl.con_step), (8, 16));
    }

    /// For a gapped contracted block the value plan takes the unit slice and the outer map carries
    /// the gap; the logical plan also keeps the caller-order index addressable.
    #[test]
    fn gapped_contraction_is_split_into_run_and_outer() {
        let la = layout(&[4, 8, 8], &[128, 16, 1], 0);
        let (las, lm) = la.dim_split_axes(&[1, 2]).unwrap();
        let lc = layout_for_array_copy(&lm, TensorIterOrder::K).unwrap();
        let p = classify_reduce_k(&la, &lc, &[1, 2], 8, DeviceTuning::test_device()).unwrap();
        assert_eq!(p.n_contract, 64);
        assert_eq!((p.con_run, p.con_step), (8, 1));
        assert_eq!((p.con_outer.ndim, p.con_outer.shape[0], stride(&p.con_outer, 0)), (1, 8, 16));

        // Every element is visited exactly once (as a set; the order is free).
        let mut seen = std::collections::BTreeSet::new();
        for m in 0..p.n_contract {
            let outer = m / p.con_run;
            let inner = m - outer * p.con_run;
            let off = (las.offset() as isize) + inner as isize * p.con_step + map_offset(&p.con_outer, outer);
            seen.insert(off);
        }
        for i in 0..8usize {
            for j in 0..8usize {
                assert!(seen.contains(&((i * 16 + j) as isize)));
            }
        }
    }

    /// A logical run's offsets must follow the caller-order C-order ravel index for every `m`.
    #[test]
    fn logical_run_matches_caller_order_ravel_index() {
        // axes (i, j) strides (1, 16): logical suffix is j with step 16, outer i with step 1.
        let la = layout(&[2, 8, 8], &[256, 1, 16], 0);
        let (las, _) = la.dim_split_axes(&[1, 2]).unwrap();
        let run = decompose_contract(&las, ContractOrder::Logical).unwrap();
        assert_eq!((run.run_len, run.step), (8, 16));
        for m in 0..64usize {
            let outer = m / run.run_len;
            let inner = m - outer * run.run_len;
            let got = inner as isize * run.step + map_offset(&run.outer, outer);
            let i = (m / 8) as isize; // axis 1
            let j = (m % 8) as isize; // axis 2
            assert_eq!(got, i + 16 * j, "m={m}");
        }
    }

    /// Tiny outputs raise lanes to fill the block (including lanes above a warp), and the split
    /// supplies the remaining grid.
    #[test]
    fn tiny_outputs_fill_the_block() {
        // Two outputs, huge contraction: one output per block and a split to fill the grid.
        let a = layout(&[2, 1 << 20], &[1 << 20, 1], 0);
        let b = layout(&[2, 1 << 20], &[1 << 20, 1], 0);
        let c = c_layout(&[2]);
        let pl = plan(&a, &b, &c, &[1], &[1]);
        assert_eq!(geometry(&pl), (256, 1, 2, 128, 8192));

        // Full reduction: one output uses all 256 threads.
        let la = c_layout(&[1024]);
        let lc = layout(&[], &[], 0);
        let pl = plan(&la, &la, &lc, &[0], &[0]);
        assert_eq!(geometry(&pl), (256, 1, 1, 1, 1024));

        // One-dimensional dot of 4M elements.
        let la = c_layout(&[4 << 20]);
        let pl = plan(&la, &la, &layout(&[], &[], 0), &[0], &[0]);
        assert_eq!(geometry(&pl), (256, 1, 1, 256, 16384));
    }

    /// Empty contractions are a fill/copy; the maps are still built so the plan is well formed.
    #[test]
    fn empty_contraction_is_a_fill() {
        let a = layout(&[2, 1, 0], &[1, 1, 1], 0);
        let b = layout(&[2, 1, 0], &[1, 1, 1], 0);
        let c = layout(&[2, 3], &[1, 2], 0);
        let pl = plan(&a, &b, &c, &[2], &[2]);
        assert_eq!((pl.n_contract, pl.n_out, pl.lanes, pl.split), (0, 6, 1, 1));
        assert!(pl.c_linear);
        // Axis 0 is dense in the column-major output; the broadcast axis 1 contributes stride 0.
        assert_eq!((pl.keep_a.ndim, pl.keep_a.shape[0], stride(&pl.keep_a, 0)), (2, 2, 1));
        assert_eq!((pl.keep_a.shape[1], stride(&pl.keep_a, 1)), (3, 0));

        let la = c_layout(&[4, 8]);
        let lc = layout(&[], &[], 0);
        let pl = plan(&la, &la, &lc, &[0, 1], &[0, 1]);
        assert_eq!((pl.n_contract, pl.n_out, pl.lanes), (32, 1, 32));
    }

    /// A gapped/permuted output layout uses the write map instead of the linear fast path.
    #[test]
    fn non_linear_output_uses_write_map() {
        let a = layout(&[2, 3, 4], &[128, 32, 1], 0);
        let b = layout(&[2, 3, 4], &[128, 32, 1], 0);
        let c = layout(&[2, 3], &[128, 32], 0);
        let pl = plan(&a, &b, &c, &[2], &[2]);
        assert!(!pl.c_linear);
        assert_eq!((pl.out_c.ndim, pl.out_c.shape[0], stride(&pl.out_c, 0)), (2, 3, 32));
        assert_eq!((pl.out_c.shape[1], stride(&pl.out_c, 1)), (2, 128));
        // Fastest output axis is the strided `b` axis, so lanes stay on the unit contraction.
        assert_eq!((stride(&pl.keep_a, 0), stride(&pl.keep_a, 1)), (32, 128));
        assert_eq!((pl.lanes, pl.outputs_per_block), (4, 64));
    }

    /// Broadcast output views are refused: the kernel must own each output element once.
    #[test]
    fn broadcast_output_is_refused() {
        let a = c_layout(&[2, 3, 4]);
        let b = c_layout(&[2, 3, 4]);
        let c = layout(&[2, 3], &[0, 1], 0);
        let e = classify_vecdot(&a, &b, &c, &[2], &[2], 8, RowMajor, DeviceTuning::test_device()).unwrap_err();
        assert!(format!("{e}").contains("must not be broadcast"), "{e}");
    }

    #[test]
    fn plan_invariants_hold() {
        let shapes = [(6usize, 6usize, 512usize, 2048usize), (6, 6, 2048, 512), (6, 6, 1024, 1024)];
        for (t, _s, p, i) in shapes {
            let a = c_layout(&[t, p, i]);
            let b = c_layout(&[p, i]);
            let c = c_layout(&[t, i]);
            let pl = plan(&a, &b, &c, &[1], &[0]);
            assert!(pl.lanes.is_power_of_two() && pl.lanes <= MAX_LANES);
            assert_eq!(pl.lanes * pl.outputs_per_block, pl.block);
            assert!(pl.split >= 1 && pl.chunk > 0);
            assert_eq!(pl.con_run * map_product(&pl.con_a), pl.n_contract);
            assert_eq!(pl.con_run * map_product(&pl.con_b), pl.n_contract);
            assert_eq!(map_product(&pl.keep_a), pl.n_out);
            assert_eq!(map_product(&pl.keep_b), pl.n_out);
            assert_eq!(map_product(&pl.out_c), pl.n_out);
            assert!(pl.grid_blocks() * pl.outputs_per_block as usize >= pl.n_out);
            assert_eq!(pl.grid_blocks() * pl.split as usize, pl.split as usize * pl.grid_blocks());
        }
    }
}

#[cfg(test)]
mod tests_k {
    use super::*;

    fn layout(shape: &[usize], stride: &[isize]) -> Layout<IxD> {
        Layout::<IxD>::new(shape.to_vec(), stride.to_vec(), 0).unwrap()
    }

    /// The canonical K-order output of `lm`, i.e. what `reduce_axes_setup` passes in.
    fn out_k(lm: &Layout<IxD>) -> Layout<IxD> {
        layout_for_array_copy(lm, TensorIterOrder::K).unwrap()
    }

    fn plan(shape: &[usize], stride: &[isize], axis: isize, itemsize: usize) -> ReducePlanK {
        let la = layout(shape, stride);
        let (_, lm) = la.dim_split_axes(&[axis]).unwrap();
        let lc = out_k(&lm);
        classify_reduce_k(&la, &lc, &[axis], itemsize, DeviceTuning::test_device()).unwrap()
    }

    fn geometry(p: &ReducePlanK) -> (u32, u32, usize, u32, usize) {
        (p.lanes, p.outputs_per_block, p.grid_blocks(), p.split, p.chunk)
    }

    #[test]
    fn c_axis1_lanes_on_the_contracted_run() {
        let p = plan(&[2048, 8192], &[8192, 1], 1, 8);
        assert_eq!(p.keep.ndim, 1);
        assert_eq!((p.keep.shape[0], p.keep.stride[0]), (2048, 8192));
        assert_eq!(p.con_step, 1);
        // 64 lanes fill a 512-block grid; no partial buffer or combine is needed.
        assert_eq!(geometry(&p), (64, 4, 512, 1, 8192));
    }

    #[test]
    fn c_axis0_lanes_on_the_keep_run() {
        let p = plan(&[2048, 8192], &[8192, 1], 0, 8);
        assert_eq!((p.keep.shape[0], p.keep.stride[0]), (8192, 1));
        assert_eq!(p.con_step, 8192);
        assert_eq!(geometry(&p), (1, 256, 32, 4, 512));
    }

    #[test]
    fn f_axis1_lanes_on_the_keep_run() {
        let p = plan(&[2048, 8192], &[1, 2048], 1, 8);
        assert_eq!((p.keep.shape[0], p.keep.stride[0]), (2048, 1));
        assert_eq!(p.con_step, 2048);
        assert_eq!(geometry(&p), (1, 256, 8, 16, 512));
    }

    #[test]
    fn rank3_middle_keep_is_the_unit_axis() {
        // C: keep (axis 0, axis 2) => K order is axis 2 then axis 0.
        let p = plan(&[256, 256, 256], &[65536, 256, 1], 1, 8);
        assert_eq!(p.keep.ndim, 2);
        assert_eq!((p.keep.shape[0], p.keep.stride[0]), (256, 1));
        assert_eq!((p.keep.shape[1], p.keep.stride[1]), (256, 65536));
        assert_eq!(geometry(&p), (1, 256, 256, 1, 256));

        // F: keep (axis 0, axis 2) => K order is axis 0 then axis 2.
        let p = plan(&[256, 256, 256], &[1, 65536, 256], 1, 8);
        assert_eq!((p.keep.shape[0], p.keep.stride[0]), (256, 1));
        assert_eq!((p.keep.shape[1], p.keep.stride[1]), (256, 256));
        assert_eq!(geometry(&p), (1, 256, 256, 1, 256));
    }

    #[test]
    fn full_reduction_fills_one_block_per_contracted_slice() {
        let la = layout(&[4096, 4096], &[4096, 1]);
        let lc = layout(&[], &[]);
        let p = classify_reduce_k(&la, &lc, &[0, 1], 8, DeviceTuning::test_device()).unwrap();
        assert_eq!((p.n_contract, p.n_out), (16_777_216, 1));
        assert_eq!(p.keep.ndim, 0);
        assert_eq!(geometry(&p), (256, 1, 1, 128, 131072));
    }

    #[test]
    fn stride2_uses_the_less_wasteful_side() {
        let p = plan(&[1024, 8192], &[16384, 2], 1, 8);
        assert_eq!(p.con_step, 2);
        assert_eq!((p.keep.shape[0], p.keep.stride[0]), (1024, 16384));
        // 128 groups already reach the value-reduction target, so no split is added.
        assert_eq!(geometry(&p), (32, 8, 128, 1, 8192));
        // The GPU fixture in `reduce_korder_split_and_layout_vs_cpu`: 64 groups already reach the
        // L3-sized target, so no split is added either.
        assert_eq!(geometry(&plan(&[512, 4096], &[8192, 2], 1, 8)), (32, 8, 64, 1, 4096));

        // f32 argmax over a stepped run widens the lane group; f64 stays at 32.
        let la = layout(&[1024, 8192], &[16384, 2]);
        let lc = layout(&[1024], &[1]);
        let f32_arg =
            classify_reduce_k_ordered(&la, &lc, &[1], 4, ContractOrder::Logical, DeviceTuning::test_device()).unwrap();
        assert_eq!(f32_arg.lanes, 128);
        let f64_arg =
            classify_reduce_k_ordered(&la, &lc, &[1], 8, ContractOrder::Logical, DeviceTuning::test_device()).unwrap();
        assert_eq!(f64_arg.lanes, 32);
    }

    #[test]
    fn broadcast_keep_contributes_zero_and_is_still_enumerated() {
        let la = layout(&[2, 3], &[0, 1]);
        let lc = layout(&[2], &[1]);
        let p = classify_reduce_k(&la, &lc, &[1], 8, DeviceTuning::test_device()).unwrap();
        assert_eq!((p.keep.ndim, p.keep.shape[0], p.keep.stride[0]), (1, 2, 0));
        assert_eq!(p.n_out, 2);
        assert_eq!(p.lanes, 4);
    }

    #[test]
    fn empty_sides_are_single_block() {
        let la = layout(&[3, 0], &[0, 1]);
        let lc = layout(&[3], &[1]);
        let p = classify_reduce_k(&la, &lc, &[1], 8, DeviceTuning::test_device()).unwrap();
        assert_eq!((p.n_contract, p.n_out, p.split), (0, 3, 1));

        let la = layout(&[0, 3], &[3, 1]);
        let lc = layout(&[3], &[1]);
        let p = classify_reduce_k(&la, &lc, &[0], 8, DeviceTuning::test_device()).unwrap();
        assert_eq!((p.n_contract, p.n_out, p.split), (0, 3, 1));
    }

    #[test]
    fn k_order_is_required() {
        let la = layout(&[4, 8, 8], &[64, 1, 8]);
        let wrong = layout(&[4], &[2]);
        let e = classify_reduce_k(&la, &wrong, &[1, 2], 8, DeviceTuning::test_device()).unwrap_err();
        assert!(format!("{e}").contains("not K-order"), "{e}");
    }

    #[test]
    fn plan_invariants_hold() {
        let cases: &[(usize, usize)] =
            &[(1, 1), (1, 1000), (8, 8), (1000, 10240), (1023, 11), (4096, 37), (10_000, 999)];
        for &(n_contract, n_out) in cases {
            let shape = [n_contract, n_out];
            let la = layout(&shape, &[n_out as isize, 1]);
            let lc = layout(&[n_out], &[1]);
            let p = classify_reduce_k(&la, &lc, &[0], 8, DeviceTuning::test_device())
                .unwrap_or_else(|e| panic!("({n_contract},{n_out}): {e}"));
            assert!(p.lanes.is_power_of_two() && p.lanes <= MAX_LANES);
            assert_eq!(p.lanes * p.outputs_per_block, p.block);
            assert!(p.split >= 1);
            assert!(p.chunk > 0);
            assert_eq!(p.keep.ndim as usize, if n_out > 1 { 1 } else { 0 });
            if n_out > 1 {
                assert_eq!(p.keep.shape[0], n_out as u64);
            }
        }
    }
}
