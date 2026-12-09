//! Naive implementation of matrix transpose

use crate::prelude_dev::*;

use core::slice::{from_raw_parts, from_raw_parts_mut};

const BLOCK_SIZE: usize = 64;

/// The slice a `[rows, cols]` row-major operand stored through `lda` spans.
///
/// The extent is `(rows - 1) * lda + cols`, zero when either dimension is: a
/// padded operand ends inside its last row, so `rows * lda` may reach past its
/// allocation. This is the operand the [`orderchange_out_r2c_ix2_cpu_serial`]
/// family reads and writes; take the shape from the same layout that is handed
/// to the bridge.
///
/// # Safety
/// `a` points at the operand's first element, the whole extent lies in one
/// allocation, and no other reference aliases the returned slice.
pub unsafe fn operand_slice_mut<'a, T>(a: *mut T, rows: usize, cols: usize, lda: usize) -> &'a mut [T] {
    let len = if rows == 0 || cols == 0 { 0 } else { (rows - 1) * lda + cols };
    // SAFETY: the caller guarantees the extent and the exclusive borrow
    from_raw_parts_mut(a, len)
}

/// The immutable twin of [`operand_slice_mut`]: the same extent, handed to a
/// bridge that only reads it.
///
/// # Safety
/// `a` points at the operand's first element and the whole extent lies in one
/// allocation that is not mutated for the returned lifetime.
pub unsafe fn operand_slice<'a, T>(a: *const T, rows: usize, cols: usize, lda: usize) -> &'a [T] {
    let len = if rows == 0 || cols == 0 { 0 } else { (rows - 1) * lda + cols };
    // SAFETY: the caller guarantees the extent and the shared borrow
    from_raw_parts(a, len)
}

/// Change order (row/col-major) a matrix out-place using a naive algorithm.
///
/// Transpose from `a` (row-major) to `c` (col-major).
/// If shape or stride is not compatible, an error will be returned.
pub fn orderchange_out_r2c_ix2_cpu_serial<T>(c: &mut [T], lc: &Layout<Ix2>, a: &[T], la: &Layout<Ix2>) -> Result<()>
where
    T: Clone,
{
    // shape check
    let sc = lc.shape();
    let sa = la.shape();
    rstsr_assert_eq!(sc[0], sa[0], InvalidLayout, "This function requires shape identity")?;
    rstsr_assert_eq!(sc[1], sa[1], InvalidLayout, "This function requires shape identity")?;
    let [nrow, ncol] = *sa;

    // stride check
    rstsr_assert_eq!(lc.stride()[0], 1, InvalidLayout, "This function requires col-major output")?;
    rstsr_assert_eq!(la.stride()[1], 1, InvalidLayout, "This function requires row-major input")?;

    let offset_a = la.offset() as isize;
    let offset_c = lc.offset() as isize;
    let lda = la.stride()[0];
    let ldc = lc.stride()[1];

    (0..ncol).step_by(BLOCK_SIZE).for_each(|j_start| {
        let j_end = (j_start + BLOCK_SIZE).min(ncol);
        let (j_start, j_end) = (j_start as isize, j_end as isize);
        (0..nrow).step_by(BLOCK_SIZE).for_each(|i_start| {
            let i_end = (i_start + BLOCK_SIZE).min(nrow);
            let (i_start, i_end) = (i_start as isize, i_end as isize);
            for j in j_start..j_end {
                for i in i_start..i_end {
                    let src_idx = (offset_a + i * lda + j) as usize;
                    let dst_idx = (offset_c + j * ldc + i) as usize;
                    c[dst_idx] = a[src_idx].clone();
                }
            }
        });
    });

    Ok(())
}

/// Promote-general variants of [`orderchange_out_r2c_ix2_cpu_serial`]: same
/// blocked traversal, but the inner write is `clone().into_cast()` (identity
/// inlined when `TC == TA`, so same-dtype callers pay nothing — the same
/// contract as the promote assign families). The uninit variant writes
/// `MaybeUninit<TC>` slots; this is sound **because the blocked loop covers
/// every output element (i, j) exactly once** (full-coverage by loop
/// construction: `i in 0..nrow`, `j in 0..ncol`, one write per pair).
///
/// All index arithmetic is `isize` (negative slow-axis strides are valid,
/// e.g. flip views); the `usize` cast happens only after the full offset sum,
/// and slice indexing keeps per-access bounds checks.
#[duplicate_item(
    func_name
        TypeC TypeA func_write
    ;
    [orderchange_out_r2c_ix2_promote_cpu_serial]
        [TC] [TA]
        [*ci = ai.clone().into_cast()]
    ;
    [orderchange_out_r2c_ix2_uninit_promote_cpu_serial]
        [MaybeUninit<TC>] [TA]
        [ci.write(ai.clone().into_cast())]
    ;
)]
pub fn func_name<TC, TA>(c: &mut [TypeC], lc: &Layout<Ix2>, a: &[TypeA], la: &Layout<Ix2>) -> Result<()>
where
    TC: Clone,
    TA: Clone + DTypeCastAPI<TC>,
{
    // shape check
    let sc = lc.shape();
    let sa = la.shape();
    rstsr_assert_eq!(sc[0], sa[0], InvalidLayout, "This function requires shape identity")?;
    rstsr_assert_eq!(sc[1], sa[1], InvalidLayout, "This function requires shape identity")?;
    let [nrow, ncol] = *sa;

    // stride check
    rstsr_assert_eq!(lc.stride()[0], 1, InvalidLayout, "This function requires col-major output")?;
    rstsr_assert_eq!(la.stride()[1], 1, InvalidLayout, "This function requires row-major input")?;

    let offset_a = la.offset() as isize;
    let offset_c = lc.offset() as isize;
    let lda = la.stride()[0];
    let ldc = lc.stride()[1];

    (0..ncol).step_by(BLOCK_SIZE).for_each(|j_start| {
        let j_end = (j_start + BLOCK_SIZE).min(ncol);
        let (j_start, j_end) = (j_start as isize, j_end as isize);
        (0..nrow).step_by(BLOCK_SIZE).for_each(|i_start| {
            let i_end = (i_start + BLOCK_SIZE).min(nrow);
            let (i_start, i_end) = (i_start as isize, i_end as isize);
            for j in j_start..j_end {
                for i in i_start..i_end {
                    let src_idx = (offset_a + i * lda + j) as usize;
                    let dst_idx = (offset_c + j * ldc + i) as usize;
                    let ai = &a[src_idx];
                    let ci = &mut c[dst_idx];
                    func_write;
                }
            }
        });
    });

    Ok(())
}

/// Change order (row/col-major) a matrix out-place, promote/uninit variants.
///
/// Col-major-to-row-major wrappers of the `r2c` kernels above: reverse both
/// layouts' axes and delegate. See the r2c functions for the write-once /
/// isize-offset contract.
#[duplicate_item(
    func_name
        TypeC TypeA func_r2c
    ;
    [orderchange_out_c2r_ix2_promote_cpu_serial]
        [TC] [TA]
        [orderchange_out_r2c_ix2_promote_cpu_serial]
    ;
    [orderchange_out_c2r_ix2_uninit_promote_cpu_serial]
        [MaybeUninit<TC>] [TA]
        [orderchange_out_r2c_ix2_uninit_promote_cpu_serial]
    ;
)]
pub fn func_name<TC, TA>(c: &mut [TypeC], lc: &Layout<Ix2>, a: &[TypeA], la: &Layout<Ix2>) -> Result<()>
where
    TC: Clone,
    TA: Clone + DTypeCastAPI<TC>,
{
    let lc = lc.reverse_axes();
    let la = la.reverse_axes();
    func_r2c(c, &lc, a, &la)
}

/// Change order (row/col-major) a matrix out-place using a naive algorithm.
///
/// Transpose from `a` (col-major) to `c` (row-major).
/// If shape or stride is not compatible, an error will be returned.
pub fn orderchange_out_c2r_ix2_cpu_serial<T>(c: &mut [T], lc: &Layout<Ix2>, a: &[T], la: &Layout<Ix2>) -> Result<()>
where
    T: Clone,
{
    let lc = lc.reverse_axes();
    let la = la.reverse_axes();
    orderchange_out_r2c_ix2_cpu_serial(c, &lc, a, &la)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The operand ends inside its last row; the padding after it is not part
    /// of the slice, so a `[2, 3]` operand through `lda = 4` starting at the
    /// second row of a 3x4 buffer is exactly the 7 elements left in it.
    #[test]
    fn operand_slice_stops_inside_the_last_row() {
        let mut buf: Vec<f64> = (0..12).map(|x| x as f64).collect();
        // SAFETY: the operand is the buffer's tail, `[2, 3]` through `lda = 4`
        let a = unsafe { operand_slice_mut(buf.as_mut_ptr().add(5), 2, 3, 4) };
        assert_eq!(a.len(), 7);
        assert_eq!(a[0], 5.0);
        assert_eq!(a[6], 11.0);
    }

    #[test]
    fn operand_slice_of_an_empty_operand_is_empty() {
        let mut buf = [0.0f64; 4];
        // SAFETY: zero-length operands span nothing
        let a = unsafe { operand_slice_mut(buf.as_mut_ptr(), 0, 3, 4) };
        assert!(a.is_empty());
        // SAFETY: zero-length operands span nothing
        let a = unsafe { operand_slice_mut(buf.as_mut_ptr(), 2, 0, 4) };
        assert!(a.is_empty());
    }
}
