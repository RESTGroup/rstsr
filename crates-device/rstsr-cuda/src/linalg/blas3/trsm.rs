//! The CUDA `TRSM_` builder, a line-for-line twin of
//! `rstsr_blas_traits::blas3::trsm` (the CPU builder cannot be shared: its
//! `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls — the
//! typed FFI entry and the driver tier — is `driver_impl/cublas/blas3/trsm.rs`;
//! the seam trait below is the CPU's `TRSMDriverAPI`, redeclared beside the
//! builder (ADR-0013).
//!
//! The one substitution is the driver line: `DeviceCuda::driver_trsm` enqueues
//! `cublas<t>trsm` on the stream under the handle lock, at the handle's own
//! math mode (no call of this crate leaves a mode on the handle). A `ConjTrans`
//! factor outside the preferred order materializes `conj(Aᵀ)`, as the CPU
//! builder does.

use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;
use rstsr_core::tensor::manipulation::flip_trans::flip_trans;

/// The CPU's `TRSMDriverAPI`, the seam between the builder and the
/// translation: the column-major `trsm` call, the operands as views.
pub trait CublasTrsmDriverAPI<T: CudaBlasFloat> {
    /// Solve `op(a)·x = alpha·b` for `x`, overwriting `b`, enqueued on the
    /// device's stream.
    ///
    /// # Safety
    /// `a` a live `m x m` (or `n x n`) operand, `b` a live `m x n` operand,
    /// both on the device's stream.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;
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

    #[builder(setter(into), default = "T::one()")]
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
    T: CudaBlasFloat,
    DeviceCuda: CublasTrsmDriverAPI<T>,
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
        // prepare output
        let mut b = overwritable_convert_with_order(b, ColMajor)?;
        // perform blas
        // SAFETY: pointers and extents as checked above
        unsafe {
            DeviceCuda::driver_trsm(a.device(), ColMajor, side, uplo, transa, diag, m, n, alpha, &a, &mut b)?;
        }
        Ok(b.clone_to_mut())
    }
}

pub type TRSM<'a, 'b, T> = TRSM_Builder<'a, 'b, T>;
pub type STRSM<'a, 'b> = TRSM<'a, 'b, f32>;
pub type DTRSM<'a, 'b> = TRSM<'a, 'b, f64>;
pub type CTRSM<'a, 'b> = TRSM<'a, 'b, Complex<f32>>;
pub type ZTRSM<'a, 'b> = TRSM<'a, 'b, Complex<f64>>;
