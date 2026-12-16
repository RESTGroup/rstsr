//! The row-major bridge of the cuSOLVER builders, the twin of the `RowMajor`
//! arm of the `lapack/` driver bridges of the BLAS devices (LAPACKE's
//! `?ge_trans` pack): a row-major operand is relaid out into a tight
//! column-major scratch holding the same matrix, the routine runs on the
//! scratch with the flags the caller passed — no fill-mode reinterpretation
//! — and the routine's output is relaid out into the caller's buffer. A
//! column-major operand is served as it is.
//!
//! The scratch has the leading dimension `nrow.max(1)`, so a padded operand
//! is compacted. The write-back runs unless the slot's rule calls the value a
//! failure (for `?sytrf`/`?hetrf`, only a negative `info`), the CPU thunk's
//! rule (a sanctioned divergence from LAPACKE, which back-transposes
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

/// A `[nrow, ncol]` operand as the column-major routine sees it: the caller's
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

    pub(crate) fn scratch(&self) -> Option<&CudaBuffer<T>> {
        self.scratch.as_ref()
    }
}

/// Pack an operand `[nrow, ncol]` as the column-major routine is to see it:
/// a row-major operand (strides `[lda, 1]`) is relaid out into a tight
/// column-major scratch of leading dimension `ld_t = nrow.max(1)` (the CPU
/// bridge's `lda_t`, so a padded operand is compacted); a column-major one is
/// not copied. `name` is the operand a leading-dimension error names.
///
/// # Safety
/// `a` must be a live `[nrow, ncol]` block through its strides; the returned value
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
    let [nrow, ncol] = *a.shape();
    match order {
        ColMajor => {
            let ld = a.view().testify_ld(ColMajor, name)?;
            Ok(Packed { ptr: a.as_mut_ptr(), ld, scratch: None })
        },
        RowMajor => {
            let lda = a.view().testify_ld(RowMajor, name)?;
            let lda_t = nrow.max(1);
            let mut scratch = CudaBuffer::<T>::new_f(device.stream(), lda_t * ncol.max(1))?;
            relayout2d(
                device,
                &mut scratch,
                0,
                [1, lda_t],
                a.raw(),
                a.layout().offset(),
                [lda, 1],
                [nrow, ncol],
                None,
            )?;
            let ptr = scratch.device_ptr_mut();
            Ok(Packed { ptr, ld: lda_t, scratch: Some(scratch) })
        },
    }
}

/// A blank tight column-major scratch of `[nrow, ncol]` for a routine
/// *output* the CPU thunk allocates itself (`?gesvd`'s `u_t`/`vt_t`): the
/// routine writes the scratch, [`unpack_c2r`] relays it into the caller's
/// operand. Leading dimension `nrow.max(1)`, as [`pack_r2c`] gives it.
pub(crate) fn output_scratch<T>(device: &DeviceCuda, nrow: usize, ncol: usize) -> Result<Packed<T>>
where
    T: CudaDType,
{
    let ld = nrow.max(1);
    let mut scratch = CudaBuffer::<T>::new_f(device.stream(), ld * ncol.max(1))?;
    Ok(Packed { ptr: scratch.device_ptr_mut(), ld, scratch: Some(scratch) })
}

/// Unpack: relay the column-major scratch's content into the caller's
/// row-major operand (the same matrix, in the caller's storage); a
/// column-major operand is left as the routine wrote it. The write-back is
/// the CPU thunk's: it runs only when the routine's `info` did not fail, the
/// slot's [`crate::linalg::info::InfoRule`] saying what a failure is (any
/// nonzero, or a negative value — `?sytrf`'s complete-factorization case) —
/// the kernel reads the slot on the device, in stream order after the
/// routine, so the host never waits for it. `name` is the operand a
/// leading-dimension error names.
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
            let [nrow, ncol] = *a.shape();
            let lda = a.view().testify_ld(RowMajor, name)?;
            let offset = a.layout().offset();
            relayout2d(
                device,
                a.raw_mut(),
                offset,
                [lda, 1],
                scratch,
                0,
                [1, packed.ld],
                [nrow, ncol],
                Some((info.buf(), info.rule())),
            )
        },
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::info::InfoRule;
    use rstsr::prelude::*;

    /// A rectangular row-major operand is transposed into a tight
    /// column-major scratch of leading dimension `nrow` and transposed back.
    #[test]
    fn a_rectangular_row_major_operand_round_trips() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let (nrow, ncol) = (3usize, 5usize);
        let vals: Vec<f64> = (0..nrow * ncol).map(|k| k as f64 + 0.5).collect();
        let a = rt::asarray((vals.clone(), [nrow, ncol].c(), &device)).into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let info = InfoSlot::new_f(device.stream(), "Lapack TEST", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: `a` is a live 3 x 5 operand, unchanged until the unpack
        let packed = unsafe { pack_r2c(&device, RowMajor, a.view_mut(), "A") }.rstsr_unwrap();
        assert_eq!(packed.ld(), nrow);
        let scratch = packed.scratch().expect("a row-major operand is packed");
        let packed_host: Vec<f64> = crate::transfer::d2h_full(scratch).rstsr_unwrap();
        for i in 0..nrow {
            for j in 0..ncol {
                assert_eq!(packed_host[i + nrow * j], vals[i * ncol + j], "({i}, {j})");
            }
        }
        // SAFETY: the same operand and layout; the slot is zero, so the
        // write-back runs
        unsafe { unpack_c2r(&device, RowMajor, &packed, a.view_mut(), "A", &info) }.rstsr_unwrap();
        let back: Vec<f64> = crate::transfer::d2h_full(a.view().raw()).rstsr_unwrap();
        assert_eq!(back, vals);
    }
}
