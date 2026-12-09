//! The CUDA `GETRF_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_solve::getrf` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls is
//! `driver_impl/cusolver/solve/xgetrf.rs`; the seam trait below is the CPU's
//! `GETRFDriverAPI`, redeclared beside the builder (ADR-0013).
//!
//! The CPU reads `info` back to tell a failed factorization from a complete one
//! with a zero pivot; the device cannot. The two methods differ in the slot's
//! `InfoRule` instead: `run_with_info` keeps `info > 0` as data
//! (`NegativeOnly`, the factors land), `internal_run` fails on it
//! (`AnyNonzero`), as the CPU's `map_lapack_info` does.

use crate::cusolver_wrap::CusolverScalar;
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::linalg::pivots::ipiv_to_zero_based;
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `GETRFDriverAPI`, the seam between the builder and the
/// translation: the workspace query, the workspace and the `_work` call.
pub trait CusolverGetrfDriverAPI<T: CudaBlasFloat> {
    /// Factor the `m x n` matrix `a` in place, enqueued on the device's
    /// stream; `ipiv` (the library's 1-based `i64`, narrowed to the seam's
    /// `i32`) and `info` are written on the device.
    ///
    /// # Safety
    /// `a` a live `m x n` operand on the device's stream; `ipiv` `min(m, n)`
    /// integers.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_getrf(
        device: &DeviceCuda,
        order: FlagOrder,
        m: usize,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CUDA twin of `GETRF_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct GETRF_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
}

impl<'a, T> GETRF_<'a, T>
where
    T: CudaBlasFloat + CusolverScalar,
    DeviceCuda: CusolverGetrfDriverAPI<T>,
{
    /// Factor `a` in place with the given `info` rule: the shared body of the
    /// two public methods.
    #[allow(clippy::type_complexity)]
    fn run_with_rule(
        self,
        rule: InfoRule,
    ) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>)> {
        let Self { a } = self;

        let device = a.device().clone();
        let mut a = overwritable_convert(a)?;
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());

        let [m, n] = *a.view().shape();
        let k = m.min(n);

        // empty A: no pivots
        if k == 0 {
            let ipiv = unsafe { empty_f(([k], &device))?.into_dim::<Ix1>() };
            return Ok((a.clone_to_mut(), ipiv));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let mut ipiv = unsafe { empty_f(([k], &device))?.into_dim::<Ix1>() };

        // run driver
        let info = InfoSlot::new_f(device.stream(), "Lapack GETRF", rule)?;
        // SAFETY: `a` is a live m x n operand, `ipiv` k integers
        unsafe { DeviceCuda::driver_getrf(&device, order, m, n, &mut a, lda, &mut ipiv, &info)? };
        // an illegal argument or a failed row-major bridge leaves no usable
        // factors; `info > 0` follows the rule the caller picked
        info.report(&device, a.view())?;

        // rust is 0-indexed
        ipiv_to_zero_based(&device, ipiv.view_mut())?;

        Ok((a.clone_to_mut(), ipiv))
    }

    /// LU factorization without the singularity check: the factorized matrix
    /// (`L` below the diagonal, unit diagonal not stored, `U` on and above it)
    /// and the 0-based pivots.
    ///
    /// A positive `info` (`U(info, info)` exactly zero) is data: the
    /// factorization is complete and the factors are valid. The device cannot
    /// hand the value back, so it is the CPU's `run_with_info` with the `info`
    /// dropped.
    #[allow(clippy::type_complexity)]
    pub fn run_with_info(self) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>)> {
        self.run_with_rule(InfoRule::NegativeOnly)
    }

    /// LU factorization; an exactly-zero pivot (`info > 0`) is an error.
    #[allow(clippy::type_complexity)]
    pub fn internal_run(self) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>)> {
        self.run_with_rule(InfoRule::AnyNonzero)
    }

    #[allow(clippy::type_complexity)]
    pub fn run(self) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>)> {
        self.internal_run()
    }
}

pub type GETRF<'a, T> = GETRF_Builder<'a, T>;
pub type SGETRF<'a> = GETRF<'a, f32>;
pub type DGETRF<'a> = GETRF<'a, f64>;
pub type CGETRF<'a> = GETRF<'a, Complex<f32>>;
pub type ZGETRF<'a> = GETRF<'a, Complex<f64>>;
