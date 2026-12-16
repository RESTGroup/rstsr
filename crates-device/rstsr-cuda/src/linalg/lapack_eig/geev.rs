//! The device `GEEV_` builder, a twin of `rstsr_blas_traits::lapack_eig::geev`.
//!
//! Device-specific exception to the closed translation table: real A stays
//! real in the vendor solver, it writes complex W directly, and VR is LAPACK's
//! pair-packed real matrix. A device kernel expands each conjugate pair into
//! RSTSR's complex columns, guarded by `info`.
//!
//! The generic `Xgeev` entry is resolved at run time: on CUDA it requires
//! 12.6 Update 2 (cuSOLVER 11.7) or newer, while HIP probes the loaded
//! hipSOLVER. The runtime query declines a library without the symbol by name.

use crate::device::DeviceCuda;
use crate::driver_impl::cusolver::eig::xgeev::CudaGeevFloat;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;
use rstsr_blas_traits::prelude::*;

pub trait CusolverGeevDriverAPI<T: CudaGeevFloat> {
    /// The standard nonsymmetric eigenpairs of `a`. `w` and `vr` are the
    /// caller's complex outputs; the real pair expansion runs on the device.
    /// `jobvr = 'V'` requires `vr` and `jobvr = 'N'` refuses it (`InvalidValue`
    /// before any call); the real-input path additionally requires non-negative
    /// VR strides (`InvalidLayout` before any call).
    ///
    /// # Safety
    /// Live `n x n` A, `n` eigenvalues, and (when present) a live `n x n` VR
    /// block; `info` is the slot the call reports through. Buffers may live on
    /// another stream of the device: the driver orders the vendor's direct
    /// accesses and the kernel accesses with their allocation streams.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_geev(
        device: &DeviceCuda,
        order: FlagOrder,
        jobvr: char,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        w: &mut TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix1>,
        vr: Option<&mut TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix2>>,
        info: &InfoSlot,
    ) -> Result<()>;
}

type GeevOutput<'a, T> = (
    Tensor<Complex<<T as num::complex::ComplexFloat>::Real>, DeviceCuda, Ix1>,
    Option<Tensor<Complex<<T as num::complex::ComplexFloat>::Real>, DeviceCuda, Ix2>>,
);

/// The device twin of `GEEV_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)]
pub struct GEEV_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
    /// Left eigenvectors are not implemented on this backend.
    #[builder(setter(into), default = "false")]
    pub left: bool,
    #[builder(setter(into), default = "true")]
    pub right: bool,
}

impl<'a, T> GEEV_<'a, T>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
    DeviceCuda: CusolverGeevDriverAPI<T>,
{
    /// Run standard GEEV, returning `(w, vr)` and its unreported info slot.
    pub(in crate::linalg) fn internal_run_with_info(self) -> Result<(GeevOutput<'a, T>, InfoSlot)> {
        let Self { a, left, right } = self;
        rstsr_assert!(
            !left,
            UnImplemented,
            "eig: left and both-sided eigenvectors are not implemented on {}",
            crate::backend::BACKEND
        )?;
        let device = a.device().clone();
        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());
        let mut a = overwritable_convert_with_order(a, order)?;
        let [n, m] = *a.view().shape();
        rstsr_assert_eq!(n, m, InvalidLayout, "Lapack GEEV: A must be square, got {n} x {m}")?;
        let info = InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero)?;
        if n == 0 {
            let w = zeros_f(([0], &device))?.into_dim::<Ix1>();
            let vr = if right { Some(zeros_f(([0, 0], &device))?.into_dim::<Ix2>()) } else { None };
            return Ok(((w, vr), info));
        }
        let mut w: TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix1> =
            TensorMutable::Owned(unsafe { empty_f(([n].c(), &device))?.into_dim::<Ix1>() });
        let mut vr: Option<TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix2>> = if right {
            Some(TensorMutable::Owned(unsafe { empty_f(([n, n], order, &device))?.into_dim::<Ix2>() }))
        } else {
            None
        };
        // SAFETY: live square A, n eigenvalues and optional n x n VR.
        unsafe {
            DeviceCuda::driver_geev(
                &device,
                order,
                if right { 'V' } else { 'N' },
                n,
                &mut a,
                &mut w,
                vr.as_mut(),
                &info,
            )?
        };
        Ok(((w.into_owned(), vr.map(|v| v.into_owned())), info))
    }

    /// Run standard GEEV, returning `(w, vr)`. A mutable input is scratch and
    /// must be treated as destroyed. Left vectors are refused before any call.
    pub fn internal_run(self) -> Result<GeevOutput<'a, T>> {
        let (output, info) = self.internal_run_with_info()?;
        let device = output.0.device().clone();
        info.report(&device, output.0.view())?;
        if let Some(vr) = &output.1 {
            info.report(&device, vr.view())?;
        }
        Ok(output)
    }

    pub fn run(self) -> Result<GeevOutput<'a, T>> {
        self.internal_run()
    }
}

pub type GEEV<'a, T> = GEEV_Builder<'a, T>;
pub type SGEEV<'a> = GEEV<'a, f32>;
pub type DGEEV<'a> = GEEV<'a, f64>;
pub type CGEEV<'a> = GEEV<'a, Complex<f32>>;
pub type ZGEEV<'a> = GEEV<'a, Complex<f64>>;
