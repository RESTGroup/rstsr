//! The row-major bridge of the cuSOLVER builders, the twin of the `RowMajor`
//! arm of the `lapack/` driver bridges of the BLAS devices (LAPACKE's
//! `?ge_trans` pack): a row-major operand is relaid out into a tight
//! column-major scratch holding the same matrix, the routine runs on the
//! scratch with the flags the caller passed — no fill-mode reinterpretation
//! — and the routine's output is relaid out into the caller's buffer. A
//! column-major operand is served as it is.
//!
//! The scratch has the leading dimension `n`, so a padded operand is
//! compacted. The write-back runs only on `info == 0`, the CPU thunk's rule
//! (a sanctioned divergence from LAPACKE, which back-transposes
//! unconditionally): the kernel reads the slot on the device, so the rule
//! costs no host wait. The CPU thunk's other `info` codes are host checks
//! that here raise through `Result` instead — an illegal leading dimension
//! as `InvalidLayout` (what `testify_ld` raises), a failed allocation as
//! `MemoryError` — since device memory is not written from the host.

use crate::buffer::CudaBuffer;
use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernels::transpose::relayout2d;
use crate::linalg::info::InfoSlot;
use crate::prelude_dev::*;

/// A square `[n, n]` operand as the column-major routine sees it: the caller's
/// buffer for a column-major operand, a tight column-major scratch for a
/// row-major one.
pub(crate) struct Packed<T> {
    ptr: *mut T,
    ld: usize,
    /// the scratch of a row-major operand; the caller's buffer otherwise
    scratch: Option<CudaBuffer<T>>,
}

// the pointer is the caller's buffer on the device; the bridge is used from
// one thread per call
unsafe impl<T> Send for Packed<T> {}

impl<T> Packed<T> {
    /// The leading dimension to pass to the routine.
    pub(crate) fn ld(&self) -> usize {
        self.ld
    }

    /// The device pointer to pass to the routine.
    pub(crate) fn ptr(&mut self) -> *mut T {
        self.ptr
    }
}

/// Pack a square operand `[n, n]` as the column-major routine is to see it:
/// a row-major operand (strides `[lda, 1]`) is relaid out into a tight
/// column-major scratch of leading dimension `ld_t = n.max(1)` (the CPU
/// bridge's `lda_t`, so a padded operand is compacted); a column-major one is
/// not copied. `name` is the operand a leading-dimension error names.
///
/// # Safety
/// `a` must be a live `[n, n]` block through its strides; the returned value
/// borrows it and must be dropped before `a` is used again.
pub(crate) unsafe fn pack_r2c<'a, T>(
    device: &DeviceCuda,
    order: FlagOrder,
    mut a: TensorViewMut<'a, T, DeviceCuda, Ix2>,
    name: &str,
) -> Result<Packed<T>>
where
    T: CudaDType,
{
    let [n, _] = *a.shape();
    match order {
        ColMajor => {
            let ld = a.view().testify_ld(ColMajor, name)?;
            Ok(Packed { ptr: a.as_mut_ptr(), ld, scratch: None })
        },
        RowMajor => {
            let lda = a.view().testify_ld(RowMajor, name)?;
            let lda_t = n.max(1);
            let mut scratch = CudaBuffer::<T>::new_f(device.stream(), lda_t * n.max(1))?;
            relayout2d(device, &mut scratch, 0, [1, lda_t], a.raw(), a.layout().offset(), [lda, 1], [n, n], None)?;
            let ptr = scratch.device_ptr_mut();
            Ok(Packed { ptr, ld: lda_t, scratch: Some(scratch) })
        },
    }
}

/// Unpack: relay the column-major scratch's content into the caller's
/// row-major operand (the same matrix, in the caller's storage); a
/// column-major operand is left as the routine wrote it. The write-back is
/// the CPU thunk's: it runs only when the routine's `info` is zero, which
/// the kernel reads on the device (in stream order after the routine), so
/// the host never waits for it. `name` is the operand a leading-dimension
/// error names.
///
/// # Safety
/// `a` must be the operand `packed` was made from, unchanged in layout;
/// `info` the slot the routine was called with, on the same stream.
pub(crate) unsafe fn unpack_c2r<T>(
    device: &DeviceCuda,
    order: FlagOrder,
    packed: &Packed<T>,
    mut a: TensorViewMut<'_, T, DeviceCuda, Ix2>,
    name: &str,
    info: &InfoSlot,
) -> Result<()>
where
    T: CudaDType,
{
    match (order, &packed.scratch) {
        (RowMajor, Some(scratch)) => {
            let [n, _] = *a.shape();
            let lda = a.view().testify_ld(RowMajor, name)?;
            let offset = a.layout().offset();
            relayout2d(device, a.raw_mut(), offset, [lda, 1], scratch, 0, [1, packed.ld], [n, n], Some(info.buf()))
        },
        _ => Ok(()),
    }
}
