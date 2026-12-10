//! The CUDA `SYGVD_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_eigh::sygvd` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls — the
//! typed FFI entry, the `_work` tier with the layout branch and the driver tier
//! — is `driver_impl/cusolver/eigh/sygvd.rs`; the seam trait below is the CPU's
//! `SYGVDDriverAPI`, redeclared beside the builder (ADR-0013).

use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `SYGVDDriverAPI`, the seam between the builder and the
/// translation: the workspace query, the workspace and the `_work` call behind
/// the builder's operands, `w` still the CPU's real pointer.
pub trait CusolverSygvdDriverAPI<T: CudaBlasFloat<Real: CudaDType>> {
    /// The generalized Hermitian eigenpairs of `(a, b)`, enqueued on the
    /// device's stream: `w` ascending, `a` overwritten with the eigenvectors,
    /// `b` consumed as scratch; `info` is the builder's slot.
    ///
    /// # Safety
    /// `a`, `b` live `n x n` operands; `w` `n` reals; all on the device's
    /// stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_sygvd(
        device: &DeviceCuda,
        order: FlagOrder,
        itype: i32,
        jobz: char,
        uplo: FlagUpLo,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        w: *mut T::Real,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CPU builder's output pair: the eigenvalues and the overwritten matrix.
type SygvdOutput<'a, T> =
    (Tensor<<T as num::complex::ComplexFloat>::Real, DeviceCuda, Ix1>, TensorMutable2<'a, T, DeviceCuda>);
/// The CUDA twin of `SYGVD_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct SYGVD_<'a, 'b, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
    #[builder(setter(into))]
    pub b: TensorReference<'b, T, DeviceCuda, Ix2>,

    #[builder(setter(into), default = "1")]
    pub itype: i32,
    #[builder(setter(into), default = "'V'")]
    pub jobz: char,
    #[builder(setter(into), default = "None")]
    pub uplo: Option<FlagUpLo>,
}

impl<'a, T> SYGVD_<'a, '_, T>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverSygvdDriverAPI<T>,
{
    /// The generalized Hermitian eigenpairs of `(a, b)` (the CPU builder's
    /// contract): `w` ascending and `a` overwritten with the eigenvectors,
    /// one per column; `b` is consumed as scratch and never written back. A
    /// mutable input is written through for every layout; an immutable one
    /// is solved from a copy. The call is enqueued, never waited for: by
    /// default a failed matrix is NaN-filled (both outputs) and the first
    /// failure is recorded in the stream's poison slot
    /// ([`crate::linalg::poisoned`]); under the `linalg_check_info` flag the
    /// call raises instead.
    pub fn internal_run(self) -> Result<SygvdOutput<'a, T>> {
        let Self { a, b, itype, jobz, uplo } = self;

        rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;
        let device = a.device().clone();
        let uplo = uplo.unwrap_or_else(|| match device.default_order() {
            RowMajor => Lower,
            ColMajor => Upper,
        });
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;
        let mut b = overwritable_convert_with_order(b, order)?;

        let n = a.view().nrow();
        rstsr_assert_eq!(a.view().shape(), &[n, n], InvalidLayout)?;
        rstsr_assert_eq!(b.view().shape(), &[n, n], InvalidLayout)?;

        // empty A: no eigenvalues
        if n == 0 {
            let w = zeros_f(([0], &device))?.into_dim::<Ix1>();
            return Ok((w, a.clone_to_mut()));
        }

        let mut w = unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() };
        let ptr_w = w.as_mut_ptr();
        let info = InfoSlot::new_f(device.stream(), "Lapack SYGVD", InfoRule::AnyNonzero)?;

        // run driver
        // SAFETY: `a` and `b` are live n x n operands, `w` is n long
        unsafe { DeviceCuda::driver_sygvd(&device, order, itype, jobz, uplo, n, &mut a, &mut b, ptr_w, &info)? };

        // the info contract (the CPU's `map_lapack_info`), one report per output
        info.report(&device, a.view())?;
        info.report(&device, w.view())?;

        Ok((w, a.clone_to_mut()))
    }

    /// The generalized Hermitian eigenpairs of `(a, b)` (the CPU builder's `run`).
    pub fn run(self) -> Result<SygvdOutput<'a, T>> {
        self.internal_run()
    }
}

pub type SYGVD<'a, 'b, T> = SYGVD_Builder<'a, 'b, T>;
pub type SSYGVD<'a, 'b> = SYGVD<'a, 'b, f32>;
pub type DSYGVD<'a, 'b> = SYGVD<'a, 'b, f64>;
pub type CHEGVD<'a, 'b> = SYGVD<'a, 'b, Complex<f32>>;
pub type ZHEGVD<'a, 'b> = SYGVD<'a, 'b, Complex<f64>>;
