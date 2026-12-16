//! Whole-tensor boolean-mask indexing kernels (serial).
//!
//! The mask has `dm <= da` axes matching `a`'s leading axes; a `true` selects
//! the trailing block `a[i_0, .., i_{dm-1}, ..]` of size
//! `B = prod(a.shape()[dm..])`. Mask entries are visited in `order` (the
//! device default order); the selected blocks fill the canonical contiguous
//! `(count,) + trailing` result layout for that order, so block `j` (the j-th
//! true entry) sits at logical `out[j, ...]`.

use crate::prelude_dev::*;

/// Relative offsets of the trailing block, in `order` visit sequence.
///
/// The block shape/stride are those of `la.shape()[dm..]` / `la.stride()[dm..]`;
/// offsets are relative to the block base. Empty block (a zero-size axis)
/// yields no offsets.
pub(crate) fn trailing_offsets(la: &Layout<IxD>, dm: usize, order: FlagOrder) -> Vec<isize> {
    let shape: &[usize] = &la.shape()[dm..];
    let stride: &[isize] = &la.stride()[dm..];
    let n = shape.len();
    if shape.contains(&0) {
        return Vec::new();
    }
    if n == 0 {
        return vec![0];
    }
    let total: usize = shape.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut idx = vec![0_usize; n];
    loop {
        out.push((0..n).map(|j| idx[j] as isize * stride[j]).sum());
        let mut carry = true;
        match order {
            // row-major visits the last axis fastest, column-major the first
            RowMajor => {
                for j in (0..n).rev() {
                    idx[j] += 1;
                    if idx[j] < shape[j] {
                        carry = false;
                        break;
                    }
                    idx[j] = 0;
                }
            },
            ColMajor => {
                for j in 0..n {
                    idx[j] += 1;
                    if idx[j] < shape[j] {
                        carry = false;
                        break;
                    }
                    idx[j] = 0;
                }
            },
        }
        if carry {
            break;
        }
    }
    out
}

/// Gather: for every `true` in `mask`, copy the trailing block of `a` into `c`.
///
/// `c` has capacity `count * B` (`count` = number of `true` entries) and is
/// filled in the canonical contiguous layout of `(count,) + trailing` for
/// `order`: block `j` sits at `out[j, ...]`, i.e. offset `j * B + t` under
/// [`RowMajor`] and `j + count * t` under [`ColMajor`], where `t` is the
/// trailing-block offset in `order`.
pub fn mask_select_cpu_serial<T>(
    c: &mut [MaybeUninit<T>],
    a: &[T],
    la: &Layout<IxD>,
    mask: &[bool],
    lm: &Layout<IxD>,
    order: FlagOrder,
) -> Result<()>
where
    T: Clone,
{
    let dm = lm.ndim();
    let rel = trailing_offsets(la, dm, order);
    let block = rel.len();
    if c.is_empty() || block == 0 {
        return Ok(());
    }
    let la_base = la.offset() as isize;
    let lm_dim = lm.to_dim::<IxD>()?;
    let count = if order == ColMajor {
        IndexedIterLayout::<IxD>::new(&lm_dim, order)?.filter(|&(_, moff)| mask[moff]).count()
    } else {
        0
    };
    let mut rank = 0_usize;
    for (index, moff) in IndexedIterLayout::<IxD>::new(&lm_dim, order)? {
        if !mask[moff] {
            continue;
        }
        let mut base = la_base;
        for (d, &ix) in index.iter().enumerate() {
            base += ix as isize * la.stride()[d];
        }
        let (out_base, out_step) = match order {
            RowMajor => (rank * block, 1_usize),
            ColMajor => (rank, count),
        };
        for (t, &r) in rel.iter().enumerate() {
            c[out_base + t * out_step].write(a[(base + r) as usize].clone());
        }
        rank += 1;
    }
    Ok(())
}

/// Scatter a scalar: write `value` into every element selected by `mask`.
pub fn mask_fill_cpu_serial<T>(
    a: &mut [T],
    la: &Layout<IxD>,
    mask: &[bool],
    lm: &Layout<IxD>,
    value: T,
    order: FlagOrder,
) -> Result<()>
where
    T: Clone,
{
    let dm = lm.ndim();
    let rel = trailing_offsets(la, dm, order);
    let la_base = la.offset() as isize;
    let lm_dim = lm.to_dim::<IxD>()?;
    for (index, moff) in IndexedIterLayout::<IxD>::new(&lm_dim, order)? {
        if !mask[moff] {
            continue;
        }
        let mut base = la_base;
        for (d, &ix) in index.iter().enumerate() {
            base += ix as isize * la.stride()[d];
        }
        for &r in rel.iter() {
            a[(base + r) as usize] = value.clone();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `ColMajor` result is laid out `(count,) + trailing`, so block `j` is
    /// the logical slice `out[j, ...]` (memory stride `count`), not a
    /// contiguous chunk.
    #[test]
    fn mask_select_col_major_places_blocks_in_canonical_slots() {
        let a = vec![0_i32, 1, 2, 3, 4, 5];
        let la = Layout::<IxD>::new(vec![3, 2], vec![2, 1], 0).unwrap();
        let mask = vec![true, false, true];
        let lm = Layout::<IxD>::new(vec![3], vec![1], 0).unwrap();

        let mut c = vec![MaybeUninit::<i32>::uninit(); 4];
        mask_select_cpu_serial(&mut c, &a, &la, &mask, &lm, ColMajor).unwrap();
        let c: Vec<i32> = c.into_iter().map(|x| unsafe { x.assume_init() }).collect();
        // logical result [[0, 1], [4, 5]] in F-contiguous layout (strides [1, 2])
        assert_eq!(c, vec![0, 4, 1, 5]);

        let mut c_row = vec![MaybeUninit::<i32>::uninit(); 4];
        mask_select_cpu_serial(&mut c_row, &a, &la, &mask, &lm, RowMajor).unwrap();
        let c_row: Vec<i32> = c_row.into_iter().map(|x| unsafe { x.assume_init() }).collect();
        // row-major layout keeps the selected blocks adjacent
        assert_eq!(c_row, vec![0, 1, 4, 5]);
    }
}
