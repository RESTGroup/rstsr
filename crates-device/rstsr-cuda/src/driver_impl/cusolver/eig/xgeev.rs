//! The CUDA `geev` translation, tier for tier beside the CPU GEEV driver.
//!
//! Device-specific exception to the closed substitution table: the probe and
//! vendor interface support a real A with complex W and real packed VR. This
//! file keeps that representation through query and compute, then expands the
//! output on the device; no real A is complex-copied.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::x_symbol::{geev_available, geev_entry};
use crate::cusolver_wrap::{flags, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::kernels::eig::postprocess;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_eig::geev::CusolverGeevDriverAPI;
use crate::linalg::layout::{output_scratch, pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use core::ffi::c_void;
use cudarc::cusolver::sys::{cudaDataType, cusolverDnHandle_t, cusolverEigMode_t};
use duplicate::duplicate_item;
use num::Complex;

/// The library atoms of GEEV; the type tags preserve real VR for real A.
pub trait CusolverGeevScalar: CudaBlasFloat<Real: CudaDType> + CusolverScalar {
    type GeevOutput: CudaDType;
    const GEEV_IS_REAL: bool;
    const GEEV_W_TYPE: cudaDataType;
    const GEEV_VR_TYPE: cudaDataType;
}

/// The four GEEV scalars with their complex output representation.
pub trait CudaGeevFloat: CusolverGeevScalar<GeevOutput = Complex<<Self as num::complex::ComplexFloat>::Real>> {}

#[duplicate_item(
    T;
    [f32]; [f64]; [Complex<f32>]; [Complex<f64>];
)]
impl CudaGeevFloat for T {}

#[duplicate_item(
    T          output   is_real w_type vr_type;
    [f32]      [Complex<f32>] [true]  [cudaDataType::CUDA_C_32F] [cudaDataType::CUDA_R_32F];
    [f64]      [Complex<f64>] [true]  [cudaDataType::CUDA_C_64F] [cudaDataType::CUDA_R_64F];
    [Complex<f32>] [Complex<f32>] [false] [cudaDataType::CUDA_C_32F] [cudaDataType::CUDA_C_32F];
    [Complex<f64>] [Complex<f64>] [false] [cudaDataType::CUDA_C_64F] [cudaDataType::CUDA_C_64F];
)]
impl CusolverGeevScalar for T {
    type GeevOutput = output;
    const GEEV_IS_REAL: bool = is_real;
    const GEEV_W_TYPE: cudaDataType = w_type;
    const GEEV_VR_TYPE: cudaDataType = vr_type;
}

/// The LAPACKE `_work` tier on the locked handle. The CPU row-major bridge is
/// kept for A and complex VR; real VR is always a fresh real scratch, written
/// directly to the complex caller output by the pair-expansion kernel.
#[allow(clippy::too_many_arguments)]
unsafe fn geev_work_on_handle<T: CudaGeevFloat>(
    device: &DeviceCuda,
    raw_handle: cusolverDnHandle_t,
    order: FlagOrder,
    jobvr: char,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    w: &mut TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix1>,
    mut vr: Option<&mut TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix2>>,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<CusolverCallOutcome>
where
    Complex<T::Real>: CudaDType,
{
    rstsr_assert!(
        order == ColMajor || a.view().ld(RowMajor).is_none_or(|lda| lda >= n),
        InvalidLayout,
        "Lapack GEEV: illegal leading dimension of A (Fortran argument 5)"
    )?;
    // Allocate memory for temporary array(s) and transpose input matrices.
    let mut packed_a = pack_r2c(device, order, a.view_mut(), "A")?;
    let mut real_vr =
        if jobvr == 'V' && T::GEEV_IS_REAL { Some(output_scratch::<T::Real>(device, n, n)?) } else { None };
    let mut packed_vr = if jobvr == 'V' && !T::GEEV_IS_REAL {
        let vr = vr.as_deref_mut().expect("requested VR");
        Some(pack_r2c(device, order, vr.view_mut(), "VR")?)
    } else {
        None
    };
    let (vr_ptr, ldvr) = if jobvr == 'V' {
        if let Some(real) = &mut real_vr {
            (real.ptr().cast::<c_void>(), real.ld())
        } else {
            (packed_vr.as_mut().expect("requested VR").ptr().cast::<c_void>(), n)
        }
    } else {
        (core::ptr::null_mut(), 1)
    };
    // Call LAPACK function and adjust info.
    let status = unsafe {
        (geev_entry()?.geev)(
            raw_handle,
            params.cu(),
            cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
            flags::jobz(jobvr)?,
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            packed_a.ptr().cast::<c_void>(),
            i64::try_from(packed_a.ld())?,
            T::GEEV_W_TYPE,
            w.view_mut().as_mut_ptr().cast::<c_void>(),
            T::GEEV_VR_TYPE,
            core::ptr::null_mut(),
            1,
            T::GEEV_VR_TYPE,
            vr_ptr,
            i64::try_from(ldvr)?,
            T::CUDA_COMPUTE_TYPE,
            workspace.device_ptr_mut(),
            workspace.device_bytes(),
            workspace.host_ptr_mut(),
            workspace.host_bytes(),
            info.device_ptr(),
        )
    };
    let outcome = match check_or_decline("geev", status)? {
        None => CusolverCallOutcome::Ran,
        Some(status) => CusolverCallOutcome::Declined(status),
    };
    if matches!(outcome, CusolverCallOutcome::Declined(_)) {
        return Ok(outcome);
    }
    // Transpose the destroyed input back only on info == 0.
    unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info)?;
    if T::GEEV_IS_REAL {
        // Device-specific real-to-complex postprocessing, guarded by info.
        postprocess::<T::Real>(
            device,
            info,
            w.view().raw(),
            real_vr.as_ref().map(|p| p.scratch.as_ref().expect("real VR scratch")),
            vr.as_deref_mut().map(|v| v.view_mut()),
            n,
            ldvr,
        )?;
    } else if let Some(packed) = &packed_vr {
        // Transpose output matrices, only on info == 0.
        unpack_c2r(device, order, packed, vr.expect("VR").view_mut(), "VR", info)?;
    }
    Ok(outcome)
}

impl<T> CusolverGeevDriverAPI<T> for DeviceCuda
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_geev(
        device: &DeviceCuda,
        order: FlagOrder,
        jobvr: char,
        n: usize,
        a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
        w: &mut TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix1>,
        mut vr: Option<&mut TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix2>>,
        info: &InfoSlot,
    ) -> Result<()> {
        if !geev_available() {
            return rstsr_raise!(UnImplemented, "cusolver: the generic Xgeev route is unavailable");
        }
        let params = Params::new_f()?;
        run_cusolver_with_rules::<T>(device, "geev", |raw_handle| {
            // Query optimal working array(s) size with the actual packed lds.
            let (a_query, lda_query): (*const T, usize) = match order {
                ColMajor => (a.view().as_ptr(), a.view().testify_ld(ColMajor, "A")?),
                RowMajor => (core::ptr::null(), n.max(1)),
            };
            let ldvr_query = if jobvr == 'V' { n.max(1) } else { 1 };
            let mut device_bytes = 0;
            let mut host_bytes = 0;
            // SAFETY: query pointers are null or live, sizes are host outputs.
            let status = unsafe {
                (geev_entry()?.buffer_size)(
                    raw_handle,
                    params.cu(),
                    cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                    flags::jobz(jobvr)?,
                    i64::try_from(n)?,
                    T::CUDA_DATA_TYPE,
                    a_query.cast::<c_void>(),
                    i64::try_from(lda_query)?,
                    T::GEEV_W_TYPE,
                    core::ptr::null(),
                    T::GEEV_VR_TYPE,
                    core::ptr::null(),
                    1,
                    T::GEEV_VR_TYPE,
                    core::ptr::null(),
                    i64::try_from(ldvr_query)?,
                    T::CUDA_COMPUTE_TYPE,
                    &mut device_bytes,
                    &mut host_bytes,
                )
            };
            if let Some(status) = check_or_decline("geev buffer size", status)? {
                return Ok(CusolverCallOutcome::Declined(status));
            }
            let mut workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
            // SAFETY: live operands and query-sized workspace.
            unsafe {
                geev_work_on_handle(
                    device,
                    raw_handle,
                    order,
                    jobvr,
                    n,
                    a,
                    w,
                    vr.as_deref_mut(),
                    &params,
                    &mut workspace,
                    info,
                )
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::info::InfoRule;
    use rstsr::prelude::*;

    #[test]
    fn builder_writes_real_input_complex_output() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::default();
        for order in [RowMajor, ColMajor] {
            let a = rt::asarray((vec![0.0f64, -1.0, 1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>();
            let (w, vr) = crate::linalg::lapack_eig::geev::GEEV::default().a(a.view()).build().unwrap().run().unwrap();
            let w = crate::transfer::d2h_full(w.raw()).unwrap();
            let vr = crate::transfer::d2h_full(vr.unwrap().raw()).unwrap();
            assert!(w.iter().any(|&z| z.norm() > 0.5), "{order:?}: {w:?} {vr:?}");
        }
    }

    #[test]
    fn resolved_geev_writes_real_input_complex_output() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::default();
        let handle = device.stream().cusolver().unwrap().cu();
        let params = Params::new_f().unwrap();
        let mut a = crate::transfer::h2d_full(&device, vec![0.0f64, 1.0, -1.0, 0.0]).unwrap();
        let mut w = crate::transfer::h2d_full(&device, vec![Complex::new(0.0f64, 0.0); 2]).unwrap();
        let mut vr = crate::transfer::h2d_full(&device, vec![0.0f64; 4]).unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack TEST", InfoRule::AnyNonzero).unwrap();
        let entry = geev_entry().unwrap();
        let (mut db, mut hb) = (0, 0);
        let job = cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR;
        let status = unsafe {
            (entry.buffer_size)(
                handle,
                params.cu(),
                cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                job,
                2,
                cudaDataType::CUDA_R_64F,
                a.device_ptr().cast(),
                2,
                cudaDataType::CUDA_C_64F,
                core::ptr::null(),
                cudaDataType::CUDA_R_64F,
                core::ptr::null(),
                1,
                cudaDataType::CUDA_R_64F,
                core::ptr::null(),
                2,
                cudaDataType::CUDA_R_64F,
                &mut db,
                &mut hb,
            )
        };
        crate::cusolver_wrap::check("geev test query", status).unwrap();
        let mut ws = XWorkspace::new_f(&device, db, hb).unwrap();
        let status = unsafe {
            (entry.geev)(
                handle,
                params.cu(),
                cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                job,
                2,
                cudaDataType::CUDA_R_64F,
                a.device_ptr_mut().cast(),
                2,
                cudaDataType::CUDA_C_64F,
                w.device_ptr_mut().cast(),
                cudaDataType::CUDA_R_64F,
                core::ptr::null_mut(),
                1,
                cudaDataType::CUDA_R_64F,
                vr.device_ptr_mut().cast(),
                2,
                cudaDataType::CUDA_R_64F,
                ws.device_ptr_mut(),
                db,
                ws.host_ptr_mut(),
                hb,
                info.device_ptr(),
            )
        };
        crate::cusolver_wrap::check("geev test", status).unwrap();
        let w = crate::transfer::d2h_full(&w).unwrap();
        let vr = crate::transfer::d2h_full(&vr).unwrap();
        let info = crate::transfer::d2h_full(info.buf()).unwrap();
        assert_eq!(info, vec![0]);
        assert!(w.iter().any(|&z| z.norm() > 0.5), "{w:?} {vr:?}");
    }
}
