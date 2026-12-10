//! The CUDA `GEQRF_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_qr::geqrf` (the CPU builder cannot be shared: its
//! `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls is
//! `driver_impl/cusolver/qr/xgeqrf.rs`; the seam trait below is the CPU's
//! `GEQRFDriverAPI`, redeclared beside the builder (ADR-0013).
//!
//! The CPU reads `info` back and fails on any nonzero value (a bad argument);
//! the device's slot carries the same rule, `InfoRule::AnyNonzero`, and the
//! failure is reported through the device's policy: the operand is filled with
//! NaN and the failure recorded for `poisoned_f`, never read back (ADR-0013).

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `GEQRFDriverAPI`, the seam between the builder and the
/// translation: the workspace query, the workspace and the `_work` call.
pub trait CusolverGeqrfDriverAPI<T: CudaBlasFloat> {
    /// Factor the `m x n` operand `a` in place, enqueued on the device's
    /// stream; `tau` receives the `min(m, n)` reflectors' scalars and `info` is
    /// written on the device.
    ///
    /// # Safety
    /// `a` a live `m x n` operand through `lda`; `tau` `min(m, n)` scalars;
    /// both, and `info`, on the device's stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_geqrf(
        device: &DeviceCuda,
        order: FlagOrder,
        m: usize,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        tau: &mut Tensor<T, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CUDA twin of `GEQRF_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct GEQRF_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
}

impl<'a, T> GEQRF_<'a, T>
where
    T: CudaBlasFloat + CusolverScalar,
    DeviceCuda: CusolverGeqrfDriverAPI<T>,
{
    /// Run the QR factorization; returns the factorized matrix (upper
    /// triangle `R`, Householder vectors below) and the scalar factors `tau`.
    #[allow(clippy::type_complexity)]
    pub fn internal_run(self) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<T, DeviceCuda, Ix1>)> {
        let Self { a } = self;

        let device = a.device().clone();
        let mut a = overwritable_convert(a)?;
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());

        let [m, n] = *a.view().shape();
        let k = m.min(n);

        let mut tau = unsafe { empty_f(([k], &device))?.into_dim::<Ix1>() };

        // empty A: no reflectors
        if k == 0 {
            return Ok((a.clone_to_mut(), tau));
        }

        let lda = a.view().testify_ld(order, "A")?;

        // run driver
        let info = InfoSlot::new_f(device.stream(), "Lapack GEQRF", InfoRule::AnyNonzero)?;
        // SAFETY: `a` is a live m x n operand, `tau` has k scalars
        unsafe { DeviceCuda::driver_geqrf(&device, order, m, n, &mut a, lda, &mut tau, &info)? };
        // `?geqrf` defines only `info < 0` (an illegal argument); a positive
        // value is not a failure class, so `tau` has no separate report
        info.report(&device, a.view())?;

        Ok((a.clone_to_mut(), tau))
    }

    /// Run the QR factorization (the CPU builder's `run`).
    #[allow(clippy::type_complexity)]
    pub fn run(self) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<T, DeviceCuda, Ix1>)> {
        self.internal_run()
    }
}

pub type GEQRF<'a, T> = GEQRF_Builder<'a, T>;
pub type SGEQRF<'a> = GEQRF<'a, f32>;
pub type DGEQRF<'a> = GEQRF<'a, f64>;
pub type CGEQRF<'a> = GEQRF<'a, Complex<f32>>;
pub type ZGEQRF<'a> = GEQRF<'a, Complex<f64>>;
