//! The CUDA `SYSV_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_solve::sysv` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls —
//! the composed factorization + solve pair — is
//! `driver_impl/cusolver/solve/sysv.rs`; the seam trait below is the CPU's
//! `SYSVDriverAPI`, redeclared beside the builder (ADR-0013).
//!
//! The `info` contract is the CPU builder's: a singular (or otherwise
//! failing) call fails both outputs, which are NaN-filled and recorded, or
//! raised under the `linalg_check_info` flag. As in the `sytrf` builder, the
//! Hermitian complex form is the generic `Xhetrf` + `Xhetrs` pair (CUDA 13.4)
//! or a refusal.

use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `SYSVDriverAPI`, the seam between the builder and the
/// translation: the factorization, the pivot widening and the solve.
pub trait CusolverSysvDriverAPI<T: CudaBlasFloat, const HERMI: bool> {
    /// Factor the symmetric (or the Hermitian, `HERMI`) matrix `a` and solve
    /// `A X = B` into `b`, enqueued on the device's stream; `ipiv` and `info`
    /// are written on the device.
    ///
    /// # Safety
    /// `a` a live `n x n` operand, `b` a live `n x nrhs` operand, `ipiv` `n`
    /// integers, all on the device's stream.
    unsafe fn driver_sysv(
        device: &DeviceCuda,
        order: FlagOrder,
        uplo: FlagUpLo,
        n: usize,
        nrhs: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
        b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CUDA twin of `SYSV_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct SYSV_<'a, 'b, T, const HERMI: bool>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
    #[builder(setter(into))]
    pub b: TensorReference<'b, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, 'b, T, const HERMI: bool> SYSV_<'a, 'b, T, HERMI>
where
    T: CudaBlasFloat,
    DeviceCuda: CusolverSysvDriverAPI<T, HERMI>,
{
    /// Factor `a` and solve `A X = B` in place (the CPU builder's contract):
    /// a mutable input is written through for every layout; an immutable one
    /// is worked on from a copy. The pivots come back as LAPACK's signed
    /// `ipiv`. A failing call fails both outputs (see the module doc); a call
    /// with no right-hand side only factors.
    #[allow(clippy::type_complexity)]
    pub fn internal_run(
        self,
    ) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>, TensorMutable2<'b, T, DeviceCuda>)>
    {
        let Self { a, b, uplo } = self;

        let device = a.device().clone();
        rstsr_assert!(device.same_device(b.device()), DeviceMismatch)?;
        let mut b = overwritable_convert(b)?;
        let order = get_output_order(&[], &[(b.c_prefer(), b.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });

        let [n, nrhs] = *b.view().shape();
        rstsr_assert_eq!(a.view().shape(), &[n, n], InvalidLayout, "SYSV: A shape")?;

        // empty system: nothing is factored and nothing is solved
        if n == 0 {
            let ipiv = unsafe { empty_f(([n], &device))?.into_dim::<Ix1>() };
            return Ok((a.clone_to_mut(), ipiv, b.clone_to_mut()));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let mut ipiv = unsafe { empty_f(([n], &device))?.into_dim::<Ix1>() };
        // the CPU builder validates B's leading dimension before the driver, so
        // an illegal layout cannot destroy `a` first (the factorization is in place)
        if nrhs > 0 {
            b.view().testify_ld(order, "B")?;
        }

        // run driver
        let info = InfoSlot::new_f(device.stream(), "Lapack SYSV", InfoRule::AnyNonzero)?;
        // SAFETY: `a` is a live n x n operand, `b` n x nrhs, `ipiv` n integers
        unsafe { DeviceCuda::driver_sysv(&device, order, uplo, n, nrhs, &mut a, lda, &mut ipiv, &mut b, &info)? };
        // the info contract (the CPU's `map_lapack_info(info, "Lapack SYSV")`):
        // both outputs depend on the factorization
        info.report(&device, a.view())?;
        info.report(&device, b.view())?;

        Ok((a.clone_to_mut(), ipiv, b.clone_to_mut()))
    }

    #[allow(clippy::type_complexity)]
    pub fn run(
        self,
    ) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>, TensorMutable2<'b, T, DeviceCuda>)>
    {
        self.internal_run()
    }
}

pub type SYSV<'a, 'b, T, const HERMI: bool> = SYSV_Builder<'a, 'b, T, HERMI>;
pub type SSYSV<'a, 'b> = SYSV<'a, 'b, f32, true>;
pub type DSYSV<'a, 'b> = SYSV<'a, 'b, f64, true>;
pub type CSYSV<'a, 'b> = SYSV<'a, 'b, Complex<f32>, false>;
pub type ZSYSV<'a, 'b> = SYSV<'a, 'b, Complex<f64>, false>;
pub type CHESV<'a, 'b> = SYSV<'a, 'b, Complex<f32>, true>;
pub type ZHESV<'a, 'b> = SYSV<'a, 'b, Complex<f64>, true>;
