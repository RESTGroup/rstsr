//! The CUDA `GETRI_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_solve::getri` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls is
//! `driver_impl/cusolver/solve/getri.rs`; the seam trait below is the CPU's
//! `GETRIDriverAPI`, redeclared beside the builder (ADR-0013).
//!
//! The pivots are 0-based in the API (as `?getrf` returns them) and 1-based for
//! the library, so the builder shifts them on the device (the CPU's
//! `ipiv += 1`), as it does for `?gesv`.
//!
//! The inversion's `info` is the solve's (argument-only): a singular `U` is the
//! factorization tier's to report, since `?getrs` does not re-check it.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::linalg::pivots::ipiv_to_one_based;
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `GETRIDriverAPI`, the seam between the builder and the
/// translation: the solve of `A X = I` on the factors `?getrf` left.
pub trait CusolverGetriDriverAPI<T: CudaBlasFloat> {
    /// Invert the factored matrix `a` in place, enqueued on the device's
    /// stream; `ipiv` is the factorization's 1-based `i32` pivots.
    ///
    /// # Safety
    /// `a` a live `n x n` factored operand on the device's stream; `ipiv` `n`
    /// integers.
    unsafe fn driver_getri(
        device: &DeviceCuda,
        order: FlagOrder,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &Tensor<i32, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CUDA twin of `GETRI_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct GETRI_<'a, 'ipiv, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
    pub ipiv: TensorView<'ipiv, i32, DeviceCuda, Ix1>,
}

impl<'a, T> GETRI_<'a, '_, T>
where
    T: CudaBlasFloat + CusolverScalar,
    DeviceCuda: CusolverGetriDriverAPI<T>,
{
    /// Invert the factored matrix `a` in place (the CPU builder's contract):
    /// the solution of `A X = I` replaces the factors.
    pub fn internal_run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> {
        let Self { a, ipiv } = self;

        let device = a.device().clone();
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;
        let mut ipiv = ipiv.into_contig_f(ColMajor)?;

        // perform check
        rstsr_assert_eq!(a.view().nrow(), a.view().ncol(), InvalidLayout, "Lapack GETRI: A must be square")?;

        let n = a.view().nrow();
        rstsr_assert!(ipiv.size() >= n, InvalidLayout, "Lapack GETRI: ipiv must have at least n elements")?;

        // empty A: nothing to invert
        if n == 0 {
            return Ok(a.clone_to_mut());
        }

        // rust is 0-indexed: the library takes the factorization's pivots
        ipiv_to_one_based(&device, ipiv.view_mut())?;

        let lda = a.view().testify_ld(order, "A")?;

        // run driver
        let info = InfoSlot::new_f(device.stream(), "Lapack GETRI", InfoRule::AnyNonzero)?;
        // SAFETY: `a` is a live n x n operand, `ipiv` its pivots
        unsafe { DeviceCuda::driver_getri(&device, order, n, &mut a, lda, &ipiv, &info)? };
        info.report(&device, a.view())?;

        Ok(a.clone_to_mut())
    }

    pub fn run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> {
        self.internal_run()
    }
}

pub type GETRI<'a, 'ipiv, T> = GETRI_Builder<'a, 'ipiv, T>;
pub type SGETRI<'a, 'ipiv> = GETRI<'a, 'ipiv, f32>;
pub type DGETRI<'a, 'ipiv> = GETRI<'a, 'ipiv, f64>;
pub type CGETRI<'a, 'ipiv> = GETRI<'a, 'ipiv, Complex<f32>>;
pub type ZGETRI<'a, 'ipiv> = GETRI<'a, 'ipiv, Complex<f64>>;
