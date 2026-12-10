//! The CUDA `SYTRF_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_solve::sytrf` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls — the
//! typed FFI entry, the `_work` tier with the layout branch and the driver
//! tier — is `driver_impl/cusolver/solve/sytrf.rs`; the seam trait below is the
//! CPU's `SYTRFDriverAPI`, redeclared beside the builder (ADR-0013).
//!
//! The `info` contract is the CPU builder's, with the device's policy: a
//! negative value (an illegal argument, or a failed row-major bridge) fails
//! the factors; a positive value is `D(info, info)` exactly zero with the
//! factorization complete and its factors valid, which is data, not an
//! error. The CPU reads `info` back to tell the two apart; here the slot's
//! [`InfoRule::NegativeOnly`] does, with no host wait.
//!
//! `HERMI` selects the CPU's `?hetrf` for a Hermitian complex operand: the
//! generic `cusolverDnXhetrf` (CUDA 13.4) where the loaded library exports it,
//! a refusal as `UnImplemented` otherwise — the legacy family has no `?hetrf`,
//! and its complex `?sytrf` is the symmetric factorization (no conjugation).
//! Real dtypes are unaffected: a real symmetric matrix is Hermitian, so the
//! symmetric route serves them.

use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `SYTRFDriverAPI`, the seam between the builder and the
/// translation: the workspace query, the workspace and the `_work` call.
pub trait CusolverSytrfDriverAPI<T: CudaBlasFloat, const HERMI: bool> {
    /// Factor the symmetric (or the Hermitian, `HERMI`) matrix `a` in place,
    /// enqueued on the device's stream; `ipiv` and `info` are written on the
    /// device.
    ///
    /// # Safety
    /// `a` a live `n x n` operand on the device's stream; `ipiv` `n` integers.
    unsafe fn driver_sytrf(
        device: &DeviceCuda,
        order: FlagOrder,
        uplo: FlagUpLo,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        ipiv: &mut Tensor<i32, DeviceCuda, Ix1>,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CUDA twin of `SYTRF_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct SYTRF_<'a, T, const HERMI: bool>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, T, const HERMI: bool> SYTRF_<'a, T, HERMI>
where
    T: CudaBlasFloat,
    DeviceCuda: CusolverSytrfDriverAPI<T, HERMI>,
{
    /// Bunch–Kaufman factorization without the singularity check: the packed
    /// factors (`?SYTRF` / `?HETRF`), LAPACK's signed `ipiv` and `info`. The
    /// complex `HERMI` form needs the generic `cusolverDnXhetrf` (see the
    /// module doc).
    ///
    /// `info > 0` reports `D(info, info)` exactly zero: the factorization is
    /// complete and the factors are valid, `D` is singular.
    ///
    /// The device cannot hand `info` back (it lives in device memory, and the
    /// call is never waited for), so the slot carries it with
    /// [`InfoRule::NegativeOnly`]: only a negative value fails the factors
    /// (NaN-filled and recorded, or raised under the `linalg_check_info`
    /// flag). A positive value stays data — the caller cannot see it, but it
    /// is the `ldl` contract: the factors of a singular matrix are valid.
    #[allow(clippy::type_complexity)]
    pub fn run_with_info(self) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>)> {
        let Self { a, uplo } = self;

        let device = a.device().clone();
        let mut a = overwritable_convert(a)?;
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });

        let [n, _] = *a.view().shape();
        rstsr_assert_eq!(a.view().shape(), &[n, n], InvalidLayout, "SYTRF: A shape")?;

        // empty A: no pivots
        if n == 0 {
            let ipiv = unsafe { empty_f(([n], &device))?.into_dim::<Ix1>() };
            return Ok((a.clone_to_mut(), ipiv));
        }

        let lda = a.view().testify_ld(order, "A")?;
        let mut ipiv = unsafe { empty_f(([n], &device))?.into_dim::<Ix1>() };

        // run driver
        let info = InfoSlot::new_f(device.stream(), "Lapack SYTRF", InfoRule::NegativeOnly)?;
        // SAFETY: `a` is a live n x n operand, `ipiv` n integers
        unsafe { DeviceCuda::driver_sytrf(&device, order, uplo, n, &mut a, lda, &mut ipiv, &info)? };
        // an illegal argument or a failed row-major bridge leaves no usable factors
        info.report(&device, a.view())?;

        Ok((a.clone_to_mut(), ipiv))
    }

    /// Bunch–Kaufman factorization; the device's contract is
    /// [`SYTRF_::run_with_info`]'s (the `info` is not read back, so a
    /// singular matrix is not distinguished: its factors are valid).
    #[allow(clippy::type_complexity)]
    pub fn internal_run(self) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>)> {
        self.run_with_info()
    }

    #[allow(clippy::type_complexity)]
    pub fn run(self) -> Result<(TensorMutable2<'a, T, DeviceCuda>, Tensor<i32, DeviceCuda, Ix1>)> {
        self.internal_run()
    }
}

pub type SYTRF<'a, T, const HERMI: bool> = SYTRF_Builder<'a, T, HERMI>;
pub type SSYTRF<'a> = SYTRF<'a, f32, false>;
pub type DSYTRF<'a> = SYTRF<'a, f64, false>;
pub type CSYTRF<'a> = SYTRF<'a, Complex<f32>, false>;
pub type ZSYTRF<'a> = SYTRF<'a, Complex<f64>, false>;
pub type CHETRF<'a> = SYTRF<'a, Complex<f32>, true>;
pub type ZHETRF<'a> = SYTRF<'a, Complex<f64>, true>;
