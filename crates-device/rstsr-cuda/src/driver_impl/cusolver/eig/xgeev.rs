//! The CUDA `geev` translation, tier for tier beside the CPU GEEV driver: the
//! raw `cusolverDnXgeev` call (`geev_ffi`, the generic entry where the CPU
//! file calls one typed FFI entry per dtype), the `_work` tier with the pack
//! bridge (`geev_work_on_handle` on a caller-supplied handle, `geev_work` on
//! the device's own) and the driver tier with the workspace query, the
//! workspace and the compute call as two statements (the
//! [`CusolverGeevDriverAPI`] impl for [`DeviceCuda`]).
//!
//! Device-specific exception to the closed substitution table: the probe and
//! vendor interface support a real A with complex W and real packed VR. This
//! file keeps that representation through query and compute, then expands the
//! output on the device; no real A is complex-copied.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::x_symbol::{geev_available, geev_entry};
use crate::cusolver_wrap::{check, flags, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::kernels::eig::postprocess;
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_eig::geev::CusolverGeevDriverAPI;
use crate::linalg::layout::{output_scratch, pack_r2c, unpack_c2r};
use crate::prelude_dev::*;
use core::ffi::c_void;
use cudarc::cusolver::sys::{cudaDataType, cusolverDnHandle_t, cusolverEigMode_t, cusolverStatus_t};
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

/// The raw `cusolverDnXgeev` call: `a` is destroyed, `w` gets the `n`
/// eigenvalues, `vr` the packed right eigenvectors where `jobvr` asks for
/// them; `info` is written to device memory.
///
/// # Safety
/// All pointers live on the handle's stream; the workspace is the one the
/// driver tier queried for this shape.
#[allow(clippy::too_many_arguments)]
unsafe fn geev_ffi<T: CudaGeevFloat>(
    raw_handle: cusolverDnHandle_t,
    params: &Params,
    jobvr: char,
    n: usize,
    a: *mut T,
    lda: usize,
    w: *mut Complex<T::Real>,
    vr: *mut Complex<T::Real>,
    ldvr: usize,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<cusolverStatus_t>
where
    Complex<T::Real>: CudaDType,
{
    let entry = geev_entry()?;
    // SAFETY: the caller guarantees the pointers and the workspace
    let status = unsafe {
        (entry.geev)(
            raw_handle,
            params.cu(),
            cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
            flags::jobz(jobvr)?,
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            a.cast::<c_void>(),
            i64::try_from(lda)?,
            T::GEEV_W_TYPE,
            w.cast::<c_void>(),
            T::GEEV_VR_TYPE,
            core::ptr::null_mut(),
            1,
            T::GEEV_VR_TYPE,
            vr.cast::<c_void>(),
            i64::try_from(ldvr)?,
            T::CUDA_COMPUTE_TYPE,
            workspace.device_ptr_mut(),
            workspace.device_bytes(),
            workspace.host_ptr_mut(),
            workspace.host_bytes(),
            info.device_ptr(),
        )
    };
    Ok(status)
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
    let mut packed_a = match order {
        ColMajor => {
            // SAFETY: live column-major block; ld is checked by the pack.
            unsafe { pack_r2c(device, order, a.view_mut(), "A") }?
        },
        RowMajor => {
            // SAFETY: live row-major block; the leading dimension was checked above.
            unsafe { pack_r2c(device, order, a.view_mut(), "A") }?
        },
    };
    let mut real_vr = None;
    let mut packed_vr = None;
    let (vr_ptr, ldvr) = match order {
        ColMajor if jobvr == 'V' && T::GEEV_IS_REAL => {
            real_vr = Some(output_scratch::<T::Real>(device, n, n)?);
            let packed = real_vr.as_mut().expect("real VR scratch");
            (packed.ptr().cast::<Complex<T::Real>>(), packed.ld())
        },
        ColMajor if jobvr == 'V' => {
            let vr = vr.as_deref_mut().expect("requested VR");
            (vr.view_mut().as_mut_ptr().cast::<Complex<T::Real>>(), vr.view().testify_ld(ColMajor, "VR")?)
        },
        RowMajor if jobvr == 'V' && T::GEEV_IS_REAL => {
            real_vr = Some(output_scratch::<T::Real>(device, n, n)?);
            let packed = real_vr.as_mut().expect("real VR scratch");
            (packed.ptr().cast::<Complex<T::Real>>(), packed.ld())
        },
        RowMajor if jobvr == 'V' => {
            // SAFETY: the vendor owns this output-only scratch until unpack.
            packed_vr = Some(output_scratch(device, n, n)?);
            let packed = packed_vr.as_mut().expect("complex VR scratch");
            (packed.ptr(), packed.ld())
        },
        _ => (core::ptr::null_mut::<Complex<T::Real>>(), 1),
    };
    let _w_input = crate::kernel::order_input(w.view().raw(), device.stream())?;
    // Call LAPACK function and adjust info.
    let status = unsafe {
        geev_ffi::<T>(
            raw_handle,
            params,
            jobvr,
            n,
            packed_a.ptr(),
            packed_a.ld(),
            w.view_mut().as_mut_ptr(),
            vr_ptr,
            ldvr,
            workspace,
            info,
        )?
    };
    let outcome = match check_or_decline("geev", status)? {
        None => CusolverCallOutcome::Ran,
        Some(status) => CusolverCallOutcome::Declined(status),
    };
    if matches!(outcome, CusolverCallOutcome::Declined(_)) {
        return Ok(outcome);
    }
    let _w_output = crate::kernel::order_output(w.view().raw(), device.stream())?;
    // Transpose the destroyed input back only on info == 0.
    unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info)?;
    if T::GEEV_IS_REAL {
        // Device-specific real-to-complex postprocessing, guarded by info.
        postprocess::<T::Real>(
            device,
            info,
            w.view().raw(),
            real_vr.as_ref().map(|p| p.scratch().expect("real VR scratch")),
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

/// The LAPACKE `_work` tier of `geev` on the device's own handle.
/// See [`geev_work_on_handle`].
///
/// # Safety
/// See [`geev_work_on_handle`].
#[cfg_attr(not(test), allow(dead_code))] // the tier twin of the CPU `_work`; the drivers run the rules
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn geev_work<T>(
    device: &DeviceCuda,
    order: FlagOrder,
    jobvr: char,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    w: &mut TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix1>,
    vr: Option<&mut TensorMutable<'_, Complex<T::Real>, DeviceCuda, Ix2>>,
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<()>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "cusolver: cuSOLVER is not available on this device"))?;
    // SAFETY: live operands; the workspace is the queried pair
    match unsafe { geev_work_on_handle(device, handle.cu(), order, jobvr, n, a, w, vr, params, workspace, info)? } {
        CusolverCallOutcome::Ran => Ok(()),
        CusolverCallOutcome::Declined(status) => check("geev", status),
    }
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
            let ldvr_query = if jobvr == 'V' {
                match order {
                    ColMajor if !T::GEEV_IS_REAL => {
                        vr.as_ref().expect("requested VR").view().testify_ld(ColMajor, "VR")?
                    },
                    _ => n.max(1),
                }
            } else {
                1
            };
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
    use crate::cusolver_wrap::route::{forced_gate, Gate};
    use crate::linalg::info::InfoRule;
    use rstsr::prelude::*;

    /// The hardware gates: a visible device whose loaded library exports the
    /// generic `Xgeev` route (a pre-12.6 runtime declines every call, so its
    /// contracts are the forced-gate refusal below instead).
    fn hardware_ready() -> bool {
        crate::registry::is_available() && geev_available()
    }

    #[test]
    fn builder_writes_real_input_complex_output() {
        if !hardware_ready() {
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
        if !hardware_ready() {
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

    /// The `_work` tier's leading-dimension check, the CPU thunk's `-5`: a
    /// row-major operand with no legal leading dimension is refused on the
    /// host before anything is enqueued.
    #[test]
    fn work_tier_refuses_a_short_leading_dimension() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        // strides [1, 1] for a [2, 2] block: a row-major leading dimension of
        // 1, below n (the layout is built raw: the tensor API refuses overlap)
        let raw = crate::transfer::h2d_full(&device, vec![1.0f64, 2.0, 3.0, 4.0]).rstsr_unwrap();
        let storage = Storage::new(DataOwned::from(raw), device.clone());
        // SAFETY: a [2, 2] block through [1, 1] lies inside the 4-element buffer
        let layout = unsafe { Layout::new_unchecked([2usize, 2], [1isize, 1], 0) };
        let buf: Tensor<f64, DeviceCuda, Ix2> = unsafe { TensorBase::new_unchecked(storage, layout) };
        let mut a = TensorMutable::Owned(buf);
        let mut w =
            TensorMutable::Owned(rt::asarray((vec![Complex::new(0.0f64, 0.0); 2], [2].c(), &device)).into_dim::<Ix1>());
        let params = Params::new_f().rstsr_unwrap();
        let mut workspace = XWorkspace::new_f(&device, 1, 0).rstsr_unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: live buffers; the call must refuse before enqueuing
        let err = unsafe { geev_work(&device, RowMajor, 'V', 2, &mut a, &mut w, None, &params, &mut workspace, &info) }
            .expect_err("refused");
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");
    }

    /// The driver refuses by name when the generic route is unavailable: the
    /// forced gate pins the pre-12.6 arm, and `driver_geev` raises
    /// `UnImplemented` before any call — the refusal a runtime without the
    /// symbol gets without the pin.
    #[test]
    fn driver_refuses_when_the_generic_route_is_unavailable() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let a = rt::asarray((vec![0.0f64, -1.0, 1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let mut w =
            TensorMutable::Owned(rt::asarray((vec![Complex::new(0.0f64, 0.0); 2], [2].c(), &device)).into_dim::<Ix1>());
        let info = InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero).rstsr_unwrap();
        let err = {
            let _pin = forced_gate(Gate::Legacy);
            // SAFETY: live operands; the driver refuses before any call
            unsafe { DeviceCuda::driver_geev(&device, RowMajor, 'V', 2, &mut a, &mut w, None, &info) }
        }
        .expect_err("the pinned legacy arm has no generic geev");
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
    }
}
