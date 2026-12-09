//! The CUDA `SYEVD_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_eigh::syevd` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls — the
//! typed FFI entry, the `_work` tier with the layout branch and the driver tier
//! — is `driver_impl/cusolver/eigh/xsyevd.rs`; the seam trait below is the CPU's
//! `SYEVDDriverAPI`, redeclared beside the builder (ADR-0013).

use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `SYEVDDriverAPI`, the seam between the builder and the
/// translation: the workspace query, the workspace and the `_work` call behind
/// the builder's operands, `w` still the CPU's real pointer.
pub trait CusolverSyevdDriverAPI<T: CudaBlasFloat<Real: CudaDType>> {
    /// The Hermitian eigenpairs of `a`, enqueued on the device's stream: `w`
    /// ascending, `a` overwritten with the eigenvectors; `info` is the
    /// builder's slot.
    ///
    /// # Safety
    /// `a` a live `n x n` operand; `w` `n` reals; all on the device's stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_syevd(
        device: &DeviceCuda,
        order: FlagOrder,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        w: *mut T::Real,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CPU builder's output pair: the eigenvalues and the overwritten matrix.
type SyevdOutput<'a, T> =
    (Tensor<<T as num::complex::ComplexFloat>::Real, DeviceCuda, Ix1>, TensorMutable2<'a, T, DeviceCuda>);
/// The CUDA twin of `SYEVD_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct SYEVD_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "'V'")]
    pub jobz: char,
    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, T> SYEVD_<'a, T>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverSyevdDriverAPI<T>,
{
    /// The Hermitian eigenpairs of `a` (the CPU builder's contract): `w`
    /// ascending and `a` overwritten with the eigenvectors, one per column. A
    /// mutable input is written through for every layout; an immutable one is
    /// solved from a copy. The call is enqueued, never waited for: by
    /// default a failed matrix is NaN-filled (both outputs) and the first
    /// failure is recorded in the stream's poison slot
    /// ([`crate::linalg::poisoned`]); under the `linalg_check_info` flag the
    /// call raises instead.
    pub fn internal_run(self) -> Result<SyevdOutput<'a, T>> {
        let Self { a, jobz, uplo } = self;

        let device = a.device().clone();
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let mut a = overwritable_convert(a)?;
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());

        let [n, m] = *a.view().shape();
        rstsr_assert_eq!(n, m, InvalidLayout)?;

        // empty A: no eigenvalues
        if n == 0 {
            let w = zeros_f(([0], &device))?.into_dim::<Ix1>();
            return Ok((w, a.clone_to_mut()));
        }

        let mut w = unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() };
        let ptr_w = w.as_mut_ptr();
        let info = InfoSlot::new_f(device.stream(), "Lapack SYEVD", InfoRule::AnyNonzero)?;

        // run driver
        // SAFETY: `a` is a live n x n operand, `w` is n long
        unsafe { DeviceCuda::driver_syevd(&device, order, jobz, uplo, n, &mut a, ptr_w, &info)? };

        // the info contract (the CPU's `map_lapack_info`), one report per output
        info.report(&device, a.view())?;
        info.report(&device, w.view())?;

        Ok((w, a.clone_to_mut()))
    }

    /// The Hermitian eigenpairs of `a` (the CPU builder's `run`).
    pub fn run(self) -> Result<SyevdOutput<'a, T>> {
        self.internal_run()
    }
}

pub type SYEVD<'a, T> = SYEVD_Builder<'a, T>;
pub type SSYEVD<'a> = SYEVD<'a, f32>;
pub type DSYEVD<'a> = SYEVD<'a, f64>;
pub type CHEEVD<'a> = SYEVD<'a, Complex<f32>>;
pub type ZHEEVD<'a> = SYEVD<'a, Complex<f64>>;
