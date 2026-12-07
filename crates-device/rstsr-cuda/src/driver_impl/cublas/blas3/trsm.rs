//! The CUDA `trsm` translation: the twin of `driver_impl/cblas/blas3/trsm.rs`
//! — the typed FFI entry ([`CublasTrsmScalar`], the `cblas_*trsm` of the CPU
//! vendor file) and the driver tier (the [`CublasTrsmDriverAPI`] impl). The
//! builder above it (`linalg/blas3/trsm.rs`) holds the seam trait; there is no
//! `_work` tier, as in the CPU file (cblas takes row-major natively).

use crate::cublas_wrap::{flags, with_math_mode, CublasHandle, CublasScalar};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::blas3::trsm::CublasTrsmDriverAPI;
use crate::prelude_dev::*;
use cudarc::cublas::sys::{cublasCtrsm_v2, cublasDtrsm_v2, cublasStrsm_v2, cublasZtrsm_v2};
use duplicate::duplicate_item;
use num::Complex;

/// The scalars `cublas<t>trsm` covers: one routine per dtype. The FFI atom
/// is [`CublasScalar::Atom`], a fact of the library, not of the routine.
pub trait CublasTrsmScalar: CudaBlasFloat + CublasScalar {
    /// One column-major `cublas<t>trsm` call, enqueued on the handle's stream.
    /// The twin of `TRSMDriverAPI::driver_trsm`, which needs no handle: a CPU
    /// device finds its library by itself.
    ///
    /// # Safety
    /// `a`, `b` live device pointers with the extents implied by the call.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trsm(
        blas: &CublasHandle,
        side: FlagSide,
        uplo: FlagUpLo,
        transa: FlagTrans,
        diag: FlagDiag,
        m: usize,
        n: usize,
        alpha: Self,
        a: *const Self,
        lda: usize,
        b: *mut Self,
        ldb: usize,
    ) -> Result<()>;
}

#[duplicate_item(
    T             trsm_func;
   [f32          ] [cublasStrsm_v2];
   [f64          ] [cublasDtrsm_v2];
   [Complex<f32> ] [cublasCtrsm_v2];
   [Complex<f64> ] [cublasZtrsm_v2];
)]
impl CublasTrsmScalar for T {
    #[allow(clippy::too_many_arguments)]
    unsafe fn trsm(
        blas: &CublasHandle,
        side: FlagSide,
        uplo: FlagUpLo,
        transa: FlagTrans,
        diag: FlagDiag,
        m: usize,
        n: usize,
        alpha: Self,
        a: *const Self,
        lda: usize,
        b: *mut Self,
        ldb: usize,
    ) -> Result<()> {
        let trans = flags::trans(transa)?;
        let (m, n, lda, ldb) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(lda)?, i32::try_from(ldb)?);
        let status = with_math_mode(blas, None, |h| unsafe {
            trsm_func(
                h,
                flags::side(side),
                flags::uplo(uplo),
                trans,
                flags::diag(diag),
                m,
                n,
                (&alpha as *const T).cast::<Self::Atom>(),
                a.cast::<Self::Atom>(),
                lda,
                b.cast::<Self::Atom>(),
                ldb,
            )
        })?;
        crate::cublas_wrap::check("trsm", status)
    }
}

/// The driver tier: the CPU's `driver_trsm`, with the handle looked up on the
/// device's stream and the leading dimensions derived from the operands. The
/// library is column-major only; the builder passes `ColMajor` after its own
/// flips.
impl<T> CublasTrsmDriverAPI<T> for DeviceCuda
where
    T: CublasTrsmScalar,
{
    unsafe fn driver_trsm(
        device: &DeviceCuda,
        order: FlagOrder,
        side: FlagSide,
        uplo: FlagUpLo,
        transa: FlagTrans,
        diag: FlagDiag,
        m: usize,
        n: usize,
        alpha: T,
        a: &TensorView<'_, T, DeviceCuda, Ix2>,
        b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    ) -> Result<()> {
        rstsr_assert_eq!(order, ColMajor, RuntimeError)?;
        let lda = a.testify_ld(ColMajor, "A")?;
        let ptr_a = a.as_ptr();
        let mut b_view = b.view_mut();
        let ldb = b_view.testify_ld(ColMajor, "B")?;
        let ptr_b = b_view.as_mut_ptr();
        let blas = device
            .stream()
            .cublas()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cublas: cuBLAS is not available on this device"))?;
        // SAFETY: pointers and extents as checked above
        T::trsm(blas, side, uplo, transa, diag, m, n, alpha, ptr_a, lda, ptr_b, ldb)
    }
}
