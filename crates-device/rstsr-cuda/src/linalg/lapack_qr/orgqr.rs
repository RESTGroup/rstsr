//! The CUDA `ORGQR_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_qr::orgqr` (the CPU builder cannot be shared: its
//! `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls is
//! `driver_impl/cusolver/qr/orgqr.rs`; the seam trait below is the CPU's
//! `ORGQRDriverAPI`, redeclared beside the builder (ADR-0013).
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

/// The CPU's `ORGQRDriverAPI`, the seam between the builder and the
/// translation: the workspace query, the workspace and the `_work` call.
pub trait CusolverOrgqrDriverAPI<T: CudaBlasFloat> {
    /// Generate the first `k` columns of `Q` in place from the `GEQRF` output
    /// `a` and its `tau`, enqueued on the device's stream; `info` is written on
    /// the device.
    ///
    /// # Safety
    /// `a` a live `m x n` operand through `lda` with `m >= n >= k`; `tau` at
    /// least `k` scalars; both, and `info`, on the device's stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_orgqr(
        device: &DeviceCuda,
        order: FlagOrder,
        m: usize,
        n: usize,
        k: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        tau: &Tensor<T, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CUDA twin of `ORGQR_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct ORGQR_<'a, 'tau, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
    #[builder(setter(into))]
    pub tau: TensorView<'tau, T, DeviceCuda, Ix1>,
    /// Number of reflectors applied (at most `a.ncol()`); defaults to `a.ncol()`.
    /// Columns of `a` beyond `k` receive an orthonormal completion.
    #[builder(setter(into, strip_option), default = "None")]
    pub k: Option<usize>,
}

impl<'a, 'tau, T> ORGQR_<'a, 'tau, T>
where
    T: CudaBlasFloat + CusolverScalar,
    DeviceCuda: CusolverOrgqrDriverAPI<T>,
{
    /// Generate the first `k` columns of `Q` from the output of [`GEQRF_`]; the
    /// result overwrites `a`.
    pub fn internal_run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> {
        let Self { a, tau, k } = self;

        let device = a.device().clone();
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;
        let tau = tau.into_contig_f(ColMajor)?;

        let [m, n] = *a.view().shape();
        let k = k.unwrap_or(n);

        // perform check
        rstsr_assert!(m >= n && n >= k, InvalidLayout, "Lapack ORGQR: requires m >= n >= k, got {m} x {n}, k = {k}")?;
        rstsr_assert!(tau.size() >= k, InvalidLayout, "Lapack ORGQR: tau must have at least k elements")?;

        // nothing to generate
        if k == 0 || m == 0 {
            return Ok(a.clone_to_mut());
        }

        let lda = a.view().testify_ld(order, "A")?;

        // run driver
        let info = InfoSlot::new_f(device.stream(), "Lapack ORGQR", InfoRule::AnyNonzero)?;
        // SAFETY: `a` is a live m x n operand with m >= n >= k, `tau` has k scalars
        unsafe { DeviceCuda::driver_orgqr(&device, order, m, n, k, &mut a, lda, &tau, &info)? };
        info.report(&device, a.view())?;

        Ok(a.clone_to_mut())
    }

    /// Generate `Q` in place (the CPU builder's `run`).
    pub fn run(self) -> Result<TensorMutable2<'a, T, DeviceCuda>> {
        self.internal_run()
    }
}

pub type ORGQR<'a, 'tau, T> = ORGQR_Builder<'a, 'tau, T>;
pub type SORGQR<'a, 'tau> = ORGQR<'a, 'tau, f32>;
pub type DORGQR<'a, 'tau> = ORGQR<'a, 'tau, f64>;
pub type CORGQR<'a, 'tau> = ORGQR<'a, 'tau, Complex<f32>>;
pub type ZORGQR<'a, 'tau> = ORGQR<'a, 'tau, Complex<f64>>;
