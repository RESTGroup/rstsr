//! The CUDA `POTRF_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_solve::potrf` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls — the
//! typed FFI entry, the `_work` tier with the layout branch and the driver
//! tier — is `driver_impl/cusolver/solve/xpotrf.rs`; the seam trait below is the
//! CPU's `POTRFDriverAPI`, redeclared beside the builder (ADR-0013).

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `POTRFDriverAPI`, the seam between the builder and the
/// translation: the workspace query, the workspace and the `_work` call.
pub trait CusolverPotrfDriverAPI<T: CudaBlasFloat> {
    /// Factor the Hermitian matrix `a` in place, enqueued on the device's
    /// stream; `info` is the builder's slot.
    ///
    /// # Safety
    /// `a` a live `n x n` operand on the device's stream.
    unsafe fn driver_potrf(
        device: &DeviceCuda,
        order: FlagOrder,
        uplo: FlagUpLo,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CUDA twin of `POTRF_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct POTRF_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, T> POTRF_<'a, T>
where
    T: CudaBlasFloat + CusolverScalar,
    DeviceCuda: CusolverPotrfDriverAPI<T>,
{
    /// Factor the Hermitian matrix `a` in place (the CPU builder's contract):
    /// a mutable input is written through for every layout; an immutable one
    /// is factored from a copy. A c-prefer buffer is factored through its
    /// transposed view (`uplo` flipped). The call is enqueued, never waited
    /// for: by default a failed matrix is NaN-filled and the first failure is
    /// recorded in the stream's poison slot ([`crate::linalg::poisoned`]);
    /// under the `linalg_check_info` flag the call raises instead.
    pub fn internal_run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> {
        let Self { a, uplo } = self;

        let device = a.device().clone();
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let mut a = overwritable_convert(a)?;
        let layout_order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());

        // perform check
        rstsr_assert_eq!(a.view().nrow(), a.view().ncol(), InvalidLayout, "Lapack POTRF: A must be square")?;

        let n = a.view().nrow();

        // empty A: nothing to factor
        if n == 0 {
            return Ok(a.clone_to_mut());
        }

        // a c-prefer buffer is factored through its transposed view (see the docstring)
        let uplo_call = match layout_order {
            ColMajor => uplo,
            RowMajor => uplo.flip(),
        };

        let lda = a.view().testify_ld(layout_order, "A")?;

        // run driver
        let info = InfoSlot::new_f(device.stream(), "Lapack POTRF", InfoRule::AnyNonzero)?;
        // SAFETY: `a` is a live n x n operand, `lda` its leading dimension
        unsafe { DeviceCuda::driver_potrf(&device, ColMajor, uplo_call, n, &mut a, lda, &info)? };

        // the info contract (the CPU's `map_lapack_info`)
        info.report(&device, a.view())?;

        Ok(a.clone_to_mut())
    }

    /// Factor the Hermitian matrix `a` in place (the CPU builder's `run`).
    pub fn run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> {
        self.internal_run()
    }
}

pub type POTRF<'a, T> = POTRF_Builder<'a, T>;
pub type SPOTRF<'a> = POTRF<'a, f32>;
pub type DPOTRF<'a> = POTRF<'a, f64>;
pub type CPOTRF<'a> = POTRF<'a, Complex<f32>>;
pub type ZPOTRF<'a> = POTRF<'a, Complex<f64>>;
