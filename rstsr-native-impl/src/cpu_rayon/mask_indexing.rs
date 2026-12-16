//! Whole-tensor boolean-mask indexing kernels (rayon): parallel gather / scatter.
//!
//! The selected trailing blocks are disjoint, so both directions parallelize
//! over the mask visit order after the output offsets are known: `mask_fill`
//! needs no more than the write itself, `mask_select` a per-chunk exclusive
//! prefix of the chunk true-counts.

use crate::cpu_serial::mask_indexing::trailing_offsets;
use crate::prelude_dev::*;

// a mask copy/gather is memory bound; parallelize above ~128 KiB of f64 data
const PARALLEL_SWITCH: usize = 16384;

/// Rayon twin of [`crate::cpu_serial::mask_indexing::mask_select_cpu_serial`]:
/// identical output in the canonical `(count,) + trailing` layout (see there);
/// the mask visit order is split into chunks and the selected blocks are copied
/// in parallel at their prefix-summed output offsets.
pub fn mask_select_cpu_rayon<T>(
    c: &mut [MaybeUninit<T>],
    a: &[T],
    la: &Layout<IxD>,
    mask: &[bool],
    lm: &Layout<IxD>,
    order: FlagOrder,
    pool: Option<&ThreadPool>,
) -> Result<()>
where
    T: Clone + Send + Sync,
{
    let pool = match pool {
        Some(pool) => pool,
        None => return mask_select_cpu_serial(c, a, la, mask, lm, order),
    };
    let dm = lm.ndim();
    let rel = trailing_offsets(la, dm, order);
    let block = rel.len();
    let lm_dim = lm.to_dim::<IxD>()?;
    let nm = lm_dim.size();
    // `nm * block` is `la`'s element count; below the switch the serial scan wins
    if nm == 0 || block == 0 || c.is_empty() || nm * block < PARALLEL_SWITCH {
        return mask_select_cpu_serial(c, a, la, mask, lm, order);
    }

    let la_base = la.offset() as isize;
    let la_stride: &[isize] = &la.stride()[..];
    let rel = &rel;

    // Split the visit order into chunks; a chunk's rank base is the exclusive
    // prefix of the chunk true-counts, so each block gets its visit rank.
    let n_chunks = (pool.current_num_threads() * 4).min(nm);
    let chunk_len = nm.div_ceil(n_chunks);
    let mut chunks: Vec<IndexedIterLayout<IxD>> = Vec::with_capacity(n_chunks);
    let mut cur = IndexedIterLayout::<IxD>::new(&lm_dim, order)?;
    let mut done = 0_usize;
    while done < nm {
        let take = chunk_len.min(nm - done);
        let (lhs, rhs) = cur.split_at(take);
        chunks.push(lhs);
        cur = rhs;
        done += take;
    }

    let counts: Vec<usize> =
        chunks.par_iter().map(|chunk| chunk.clone().filter(|&(_, moff)| mask[moff]).count()).collect();
    let mut offsets = vec![0_usize; counts.len()];
    let mut acc = 0_usize;
    for (offset, &count) in offsets.iter_mut().zip(counts.iter()) {
        *offset = acc;
        acc += count;
    }
    let count = acc;

    let c_ptr = AtomicPtr::new(c.as_mut_ptr());
    let task = || {
        chunks.par_iter().zip(offsets.par_iter()).for_each(|(chunk, &rank0)| {
            let cp = c_ptr.load(Ordering::Relaxed);
            let mut rank = rank0;
            for (index, moff) in chunk.clone() {
                if !mask[moff] {
                    continue;
                }
                let mut base = la_base;
                for (d, &ix) in index.iter().enumerate() {
                    base += ix as isize * la_stride[d];
                }
                let (out_base, out_step) = match order {
                    RowMajor => (rank * block, 1_usize),
                    ColMajor => (rank, count),
                };
                // SAFETY: block `rank` writes the distinct canonical slots
                // `out_base + j * out_step` (`j < block`), one per trailing
                // element; selected mask positions have disjoint source blocks.
                for (j, &r) in rel.iter().enumerate() {
                    unsafe {
                        cp.add(out_base + j * out_step).write(MaybeUninit::new(a[(base + r) as usize].clone()));
                    }
                }
                rank += 1;
            }
        })
    };
    pool.install(task);
    Ok(())
}

/// Rayon twin of [`crate::cpu_serial::mask_indexing::mask_fill_cpu_serial`]:
/// identical output; the selected trailing blocks are written in parallel.
pub fn mask_fill_cpu_rayon<T>(
    a: &mut [T],
    la: &Layout<IxD>,
    mask: &[bool],
    lm: &Layout<IxD>,
    value: T,
    order: FlagOrder,
    pool: Option<&ThreadPool>,
) -> Result<()>
where
    T: Clone + Send + Sync,
{
    if pool.is_none() || a.len() < PARALLEL_SWITCH {
        return mask_fill_cpu_serial(a, la, mask, lm, value, order);
    }

    let dm = lm.ndim();
    let rel = trailing_offsets(la, dm, order);
    let la_base = la.offset() as isize;
    let la_stride: &[isize] = &la.stride()[..];
    let lm_dim = lm.to_dim::<IxD>()?;
    let iter = IndexedIterLayout::<IxD>::new(&lm_dim, order)?;

    let a_ptr = AtomicPtr::new(a.as_mut_ptr());
    let rel = &rel;
    let task = || {
        iter.into_par_iter().for_each(|(index, moff)| {
            if !mask[moff] {
                return;
            }
            let mut base = la_base;
            for (d, &ix) in index.iter().enumerate() {
                base += ix as isize * la_stride[d];
            }
            let p = a_ptr.load(Ordering::Relaxed);
            for &r in rel.iter() {
                // SAFETY: each selected mask position writes its own trailing
                // block; distinct positions have disjoint blocks.
                unsafe {
                    p.add((base + r) as usize).write(value.clone());
                }
            }
        })
    };
    pool.expect("pool checked Some above").install(task);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_select_col_major_small_matches_canonical_placement() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let a = vec![0_i32, 1, 2, 3, 4, 5];
        let la = Layout::<IxD>::new(vec![3, 2], vec![2, 1], 0).unwrap();
        let mask = vec![true, false, true];
        let lm = Layout::<IxD>::new(vec![3], vec![1], 0).unwrap();

        let mut c = vec![MaybeUninit::<i32>::uninit(); 4];
        mask_select_cpu_rayon(&mut c, &a, &la, &mask, &lm, ColMajor, Some(&pool)).unwrap();
        let c: Vec<i32> = c.into_iter().map(|x| unsafe { x.assume_init() }).collect();
        assert_eq!(c, vec![0, 4, 1, 5]);
    }

    /// Past `PARALLEL_SWITCH`, the `ColMajor` result still interleaves the
    /// selected blocks by the count axis (offset `j + count * t`).
    #[test]
    fn mask_select_col_major_parallel_branch_matches_canonical_placement() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let rows = 3_usize;
        let cols = PARALLEL_SWITCH / rows + 1;
        assert!(rows * cols >= PARALLEL_SWITCH);
        let a: Vec<i32> = (0..rows * cols).map(|i| i as i32).collect();
        let la = Layout::<IxD>::new(vec![rows, cols], vec![cols as isize, 1], 0).unwrap();
        let mask = vec![true, false, true];
        let lm = Layout::<IxD>::new(vec![rows], vec![1], 0).unwrap();

        let mut c = vec![MaybeUninit::<i32>::uninit(); 2 * cols];
        mask_select_cpu_rayon(&mut c, &a, &la, &mask, &lm, ColMajor, Some(&pool)).unwrap();
        let c: Vec<i32> = c.into_iter().map(|x| unsafe { x.assume_init() }).collect();
        for t in 0..cols {
            assert_eq!(c[2 * t], a[t], "block 0, element {t}");
            assert_eq!(c[2 * t + 1], a[2 * cols + t], "block 1, element {t}");
        }

        let mut c_row = vec![MaybeUninit::<i32>::uninit(); 2 * cols];
        mask_select_cpu_rayon(&mut c_row, &a, &la, &mask, &lm, RowMajor, Some(&pool)).unwrap();
        let c_row: Vec<i32> = c_row.into_iter().map(|x| unsafe { x.assume_init() }).collect();
        let mut expected_row = a[..cols].to_vec();
        expected_row.extend_from_slice(&a[2 * cols..]);
        assert_eq!(c_row, expected_row);
    }
}
