//! The CUDA `GESVD_` builder, a line-for-line twin of
//! `rstsr_blas_traits::lapack_svd::gesvd` (the CPU builder cannot be shared:
//! its `BlasDriverBaseAPI` pins `Raw = Vec<T>`). The translation it calls — the
//! generic 64-bit entry, the `_work` tier with the layout branch and the driver
//! tier — is `driver_impl/cusolver/svd/xgesvd.rs`; the seam trait below is the
//! CPU's `GESVDDriverAPI`, redeclared beside the builder (ADR-0013).
//!
//! The two deviations from the CPU text, both visible in `internal_run`: the
//! seam takes the operands as tensors (not pointers), and `superb` comes back
//! zero-filled — cuSOLVER's generic API keeps the bidiagonal data in its
//! workspace and exposes no copy of it, while the CPU backs it up from `work`
//! (`rwork` for the complex dtypes).

use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::{InfoRule, InfoSlot};
use crate::prelude_dev::*;
use derive_builder::Builder;
use num::Complex;

/// The CPU's `GESVDDriverAPI`, the seam between the builder and the
/// translation: `jobu`/`jobvt` ('N' nothing, 'S' thin, 'A' full), `a`
/// destroyed, `s` `min(m, n)` reals, `u`/`vt` written where the flags ask for
/// them, `superb` the bidiagonal data.
pub trait CusolverGesvdDriverAPI<T: CudaBlasFloat<Real: CudaDType>> {
    /// The singular-value decomposition of `a`, enqueued on the device's
    /// stream: `s` descending, `u`/`vt` in the `jobu`/`jobvt` shapes; `info`
    /// is the builder's slot.
    ///
    /// # Safety
    /// `a` a live `m x n` operand; `s` `min(m, n)` reals; `u`/`vt` live at
    /// the shapes the flags ask for; all on the device's stream. There is no
    /// `superb` parameter: cuSOLVER keeps the bidiagonal data in its
    /// workspace and exposes no copy of it.
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_gesvd(
        device: &DeviceCuda,
        order: FlagOrder,
        jobu: char,
        jobvt: char,
        m: usize,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        lda: usize,
        s: &mut Tensor<T::Real, DeviceCuda, Ix1>,
        u: Option<&mut Tensor<T, DeviceCuda, Ix2>>,
        ldu: usize,
        vt: Option<&mut Tensor<T, DeviceCuda, Ix2>>,
        ldvt: usize,
        info: &InfoSlot,
    ) -> Result<()>;
}

/// The CPU builder's output quad: `s`, the two optional factors and `superb`.
#[allow(clippy::type_complexity)]
type GesvdOutput<T> = (
    Tensor<<T as num::complex::ComplexFloat>::Real, DeviceCuda, Ix1>,
    Option<Tensor<T, DeviceCuda, Ix2>>,
    Option<Tensor<T, DeviceCuda, Ix2>>,
    Tensor<<T as num::complex::ComplexFloat>::Real, DeviceCuda, Ix1>,
);

/// The CUDA twin of `GESVD_` (see the module doc).
#[derive(Builder)]
#[builder(pattern = "owned", no_std, build_fn(error = "Error"))]
#[allow(non_camel_case_types)] // the CPU builder's name, kept for the translation
pub struct GESVD_<'a, T>
where
    T: CudaBlasFloat,
{
    #[builder(setter(into))]
    pub a: TensorReference<'a, T, DeviceCuda, Ix2>,
    #[builder(default = "true")]
    pub full_matrices: bool,
    #[builder(default = "true")]
    pub compute_uv: bool,
}

impl<'a, T> GESVD_<'a, T>
where
    T: CudaBlasFloat<Real: CudaDType>,
    DeviceCuda: CusolverGesvdDriverAPI<T>,
{
    /// The singular-value decomposition of `a` (the CPU builder's contract):
    /// `s` descending, `u`/`vt` in the shapes `compute_uv`/`full_matrices`
    /// ask for. A mutable input is factored in place; an immutable one from a
    /// copy. The call is enqueued, never waited for: by default a failed
    /// matrix is recorded in the stream's poison slot
    /// ([`crate::linalg::poisoned`]); under the `linalg_check_info` flag the
    /// call raises instead.
    pub fn internal_run(self) -> Result<GesvdOutput<T>> {
        let Self { a, full_matrices, compute_uv } = self;
        let device = a.device().clone();

        let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());

        // gesvd overwrites its input; clone-or-consume in the call order
        let mut a = overwritable_convert_with_order(a, order)?;
        let jobz = match (compute_uv, full_matrices) {
            (false, _) => 'N',
            (true, false) => 'S',
            (true, true) => 'A',
        };
        let [m, n] = *a.view().shape();
        let minmn = m.min(n);

        let ([u0, u1], [vt0, vt1]) = match jobz {
            'N' => ([0, 0], [0, 0]),
            'S' => ([m, minmn], [minmn, n]),
            'A' => ([m, m], [n, n]),
            _ => unreachable!(),
        };

        if minmn == 0 {
            // zero-size: LAPACK returns identity sub-blocks for U/VT
            let s = zeros_f(([0], &device))?.into_dim::<Ix1>();
            let superb = zeros_f(([0], &device))?.into_dim::<Ix1>();
            if !compute_uv {
                return Ok((s, None, None, superb));
            }
            let u_eye = eye_f((u0, u1, 0isize, order, &device))?.into_dim::<Ix2>();
            let vt_eye = eye_f((vt0, vt1, 0isize, order, &device))?.into_dim::<Ix2>();
            return Ok((s, Some(u_eye), Some(vt_eye), superb));
        }

        // factor buffers in the call order
        let mut u_f = match jobz {
            'N' => None,
            _ => Some(unsafe { empty_f(([u0, u1], order, &device))?.into_dim::<Ix2>() }),
        };
        let mut vt_f = match jobz {
            'N' => None,
            _ => Some(unsafe { empty_f(([vt0, vt1], order, &device))?.into_dim::<Ix2>() }),
        };
        let mut s = unsafe { empty_f(([minmn], &device))?.into_dim::<Ix1>() };
        // cuSOLVER exposes no `superb`: the generic API keeps the bidiagonal
        // data in its workspace, so the slot stays zero-filled
        let superb = zeros_f(([minmn.saturating_sub(1)], &device))?.into_dim::<Ix1>();

        let lda = a.view().testify_ld(order, "A")?;
        let ldu = match u_f.as_ref() {
            Some(u) => u.testify_ld(order, "U")?,
            None => 1,
        };
        let ldvt = match vt_f.as_ref() {
            Some(v) => v.testify_ld(order, "VT")?,
            None => 1,
        };

        let info = InfoSlot::new_f(device.stream(), "Lapack GESVD", InfoRule::AnyNonzero)?;
        // SAFETY: `a` is a live m x n operand, `s`/`superb` are reals, `u`/`vt`
        // live at the shapes the flags ask for
        unsafe {
            DeviceCuda::driver_gesvd(
                &device,
                order,
                jobz,
                jobz,
                m,
                n,
                &mut a,
                lda,
                &mut s,
                u_f.as_mut(),
                ldu,
                vt_f.as_mut(),
                ldvt,
                &info,
            )?
        };
        // the info contract (the CPU's `map_lapack_info`), one report per
        // output; `a` is only the caller's scratch and is not returned
        info.report(&device, s.view())?;
        if let Some(u) = u_f.as_ref() {
            info.report(&device, u.view())?;
        }
        if let Some(vt) = vt_f.as_ref() {
            info.report(&device, vt.view())?;
        }

        if compute_uv {
            Ok((s, u_f, vt_f, superb))
        } else {
            Ok((s, None, None, superb))
        }
    }

    /// The singular-value decomposition of `a` (the CPU builder's `run`).
    pub fn run(self) -> Result<GesvdOutput<T>> {
        self.internal_run()
    }
}

pub type GESVD<'a, T> = GESVD_Builder<'a, T>;
pub type SGESVD<'a> = GESVD<'a, f32>;
pub type DGESVD<'a> = GESVD<'a, f64>;
pub type CGESVD<'a> = GESVD<'a, Complex<f32>>;
pub type ZGESVD<'a> = GESVD<'a, Complex<f64>>;
