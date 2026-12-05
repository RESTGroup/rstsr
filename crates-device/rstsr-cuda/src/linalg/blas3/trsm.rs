//! The CUDA `trsm` builder, a line-for-line twin of
//! `rstsr_blas_traits::blas3::trsm` (the CPU builder cannot be shared: its
//! `BlasDriverBaseAPI` pins `Raw = Vec<T>`).
//!
//! The one substitution is the driver line: `cublas<t>trsm` is enqueued on the
//! stream, under the handle lock with pedantic math pinned where the CUDA 12.9
//! bindings are present, so that the arithmetic never depends on a
//! handle-wide math mode). A `ConjTrans` factor outside
//! the preferred order materializes `conj(Aᵀ)`, as the CPU builder does.

use crate::cublas_wrap::{flags, with_math_mode, CublasHandle, MathMode};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::prelude_dev::*;
use cudarc::cublas::sys::{
    cuDoubleComplex, cuFloatComplex, cublasCtrsm_v2, cublasDtrsm_v2, cublasStrsm_v2, cublasZtrsm_v2,
};
use derive_builder::Builder;
use duplicate::duplicate_item;
use num::Complex;
use rstsr_core::tensor::manipulation::flip_trans::flip_trans;
use std::sync::Arc;

/// The scalars `cublas<t>trsm` covers: one routine per dtype.
pub trait CublasTrsmScalar: CudaBlasFloat {
    /// The FFI atom: the scalar itself, or cudarc's complex type of the same size.
    type Atom;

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
    T             FFIAtom              trsm_func;
   [f32          ] [f32            ] [cublasStrsm_v2];
   [f64          ] [f64            ] [cublasDtrsm_v2];
   [Complex<f32> ] [cuFloatComplex ] [cublasCtrsm_v2];
   [Complex<f64> ] [cuDoubleComplex] [cublasZtrsm_v2];
)]
impl CublasTrsmScalar for T {
    type Atom = FFIAtom;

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
        let status = with_math_mode(blas, Some(MathMode::Pedantic), |h| unsafe {
            trsm_func(
                h,
                flags::side(side),
                flags::uplo(uplo),
                trans,
                flags::diag(diag),
                m,
                n,
                (&alpha as *const T).cast::<FFIAtom>(),
                a.cast::<FFIAtom>(),
                lda,
                b.cast::<FFIAtom>(),
                ldb,
            )
        })?;
        crate::cublas_wrap::check("trsm", status)
    }
}

/// The builder default of `alpha` (the CPU builder's `T::one()`).
fn alpha_one<T: num::Num>() -> T {
    T::one()
}

/// The CUDA twin of `TRSM_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct TRSM_<'a, 'b, T>
where
    T: CudaBlasFloat,
{
    pub a: TensorView<'a, T, DeviceCuda, Ix2>,
    #[builder(setter(into))]
    pub b: TensorReference<'b, T, DeviceCuda, Ix2>,
    #[builder(setter(into), default = "alpha_one::<T>()")]
    pub alpha: T,
    #[builder(setter(into), default = "Left")]
    pub side: FlagSide,
    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
    #[builder(setter(into), default = "NoTrans")]
    pub transa: FlagTrans,
    #[builder(setter(into), default = "NonUnit")]
    pub diag: FlagDiag,
    #[builder(setter(into, strip_option), default = "None")]
    pub order: Option<FlagOrder>,
}

impl<'b, T> TRSM_<'_, 'b, T>
where
    T: CublasTrsmScalar,
{
    /// Solve the triangular system in place (the CPU builder's `run`).
    pub fn run(self) -> Result<TensorMutable2<'b, T, DeviceCuda>> {
        let Self { a, b, alpha, side, uplo, transa, diag, order } = self;
        let uplo = uplo.unwrap_or_else(|| match a.device().default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        // empty B: skip operand transposition and use the guard in internal_run
        let [m, n] = *b.shape();
        if m == 0 || n == 0 {
            let obj = TRSM_ { a, b, alpha, side, uplo: Some(uplo), transa, diag, order: Some(ColMajor) };
            return obj.internal_run();
        }
        // determine preferred layout
        let order_b = (b.c_prefer(), b.f_prefer());
        let order = order.map(|order| match order {
            ColMajor => (true, false),
            RowMajor => (false, true),
        });
        let default_order = b.device().default_order();
        let order = get_output_order(&[order, Some(order_b)], &[], default_order);
        if order == ColMajor {
            let (transa_new, a_cow) = flip_trans(ColMajor, transa, a, false)?;
            let uplo = if transa_new != transa { uplo.flip() } else { uplo };
            let obj = TRSM_ {
                a: a_cow.view(),
                b,
                alpha,
                side,
                uplo: Some(uplo),
                transa: transa_new,
                diag,
                order: Some(ColMajor),
            };
            obj.internal_run()
        } else {
            let (transa_new, a_cow) = flip_trans(RowMajor, transa, a, false)?;
            let uplo = if transa_new != transa { uplo.flip() } else { uplo };
            let obj = TRSM_ {
                a: a_cow.t(),
                b: b.into_reverse_axes(),
                alpha,
                side: side.flip(),
                uplo: Some(uplo.flip()),
                transa: transa_new,
                diag,
                order: Some(ColMajor),
            };
            Ok(obj.internal_run()?.into_reverse_axes())
        }
    }

    /// The column-major body (the CPU builder's `internal_run`).
    pub fn internal_run(self) -> Result<TensorMutable2<'b, T, DeviceCuda>> {
        let Self { a, b, alpha, side, uplo, transa, diag, order } = self;
        // this function only accepts column major
        rstsr_assert_eq!(order, Some(ColMajor), RuntimeError)?;
        // device check
        rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
        rstsr_assert!(uplo.is_some(), InvalidValue, "uplo in internal_run should not be None")?;
        let uplo = uplo.unwrap();
        // initialize intent(hide)
        let [m, n] = *b.shape();
        // perform check
        match side {
            Left => rstsr_assert_eq!(a.shape(), &[m, m], InvalidLayout)?,
            Right => rstsr_assert_eq!(a.shape(), &[n, n], InvalidLayout)?,
        };
        // empty B: nothing to solve (same `Mut` result variant as the main path)
        if m == 0 || n == 0 {
            return overwritable_convert_with_order(b, ColMajor).map(|b| b.clone_to_mut());
        }
        rstsr_assert!(a.f_prefer(), RuntimeError)?;
        let lda = a.testify_ld(ColMajor, "A")?;
        // prepare output
        let mut b = overwritable_convert_with_order(b, ColMajor)?;
        // perform blas
        let ptr_a = a.as_ptr();
        let mut b_view = b.view_mut();
        let ldb = b_view.testify_ld(ColMajor, "B")?;
        let ptr_b = b_view.as_mut_ptr();
        let blas: Arc<CublasHandle> = a
            .device()
            .stream()
            .cublas()
            .cloned()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cublas: cuBLAS is not available on this device"))?;
        // SAFETY: pointers and extents as checked above
        unsafe { T::trsm(&blas, side, uplo, transa, diag, m, n, alpha, ptr_a, lda, ptr_b, ldb)? };
        drop(b_view);
        Ok(b.clone_to_mut())
    }
}

pub type TRSM<'a, 'b, T> = TRSM_Builder<'a, 'b, T>;
pub type STRSM<'a, 'b> = TRSM<'a, 'b, f32>;
pub type DTRSM<'a, 'b> = TRSM<'a, 'b, f64>;
pub type CTRSM<'a, 'b> = TRSM<'a, 'b, Complex<f32>>;
pub type ZTRSM<'a, 'b> = TRSM<'a, 'b, Complex<f64>>;
