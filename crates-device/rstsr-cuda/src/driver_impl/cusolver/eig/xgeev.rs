//! The device `geev` translation, tier for tier beside the CPU GEEV driver: the
//! raw generic `Xgeev` call (`geev_ffi`, the generic entry where the CPU
//! file calls one typed FFI entry per dtype), the `_work` tier with the pack
//! bridge (`geev_work_on_handle` on a caller-supplied handle, `geev_work` on
//! the device's own) and the driver tier with the workspace query, the
//! workspace and the compute call as two statements (the
//! [`CusolverGeevDriverAPI`] impl for [`DeviceCuda`]).
//!
//! On CUDA, `cusolverDnXgeev` arrived in 12.6 Update 2 (cuSOLVER 11.7): the
//! default build resolves it from the loaded library, and a `dynamic-linking`
//! build can only link it under a CUDA 12.8+ cudarc pin (the first pin that
//! guarantees it). On HIP the same path calls `hipsolverDnXgeev` from the
//! loaded hipSOLVER. The driver adds no host finite check and no host `info`
//! read-back or extra synchronization by default; measured nonfinite inputs
//! pass through with `info = 0` in every CUDA case, so the poison/raise
//! contract is not a nonfinite guarantee.
//!
//! Device-specific exception to the closed substitution table: the probe and
//! vendor interface support a real A with complex W and real packed VR. This
//! file keeps that representation through query and compute, then expands the
//! output on the device; no real A is complex-copied.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::x_symbol::{geev_available, geev_entry, GEEV_REQUIREMENT};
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
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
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

/// The `jobvr`/`vr` pairing the public seam requires: `'V'` needs the caller's
/// VR block and `'N'` refuses one; an invalid `jobvr` is `InvalidValue`.
fn check_vr_pairing(jobvr: char, vr_is_some: bool) -> Result<()> {
    flags::jobz(jobvr)?;
    match (jobvr, vr_is_some) {
        ('V', false) => rstsr_raise!(InvalidValue, "Lapack GEEV: jobvr = 'V' requires a VR output tensor")?,
        ('N', true) => rstsr_raise!(InvalidValue, "Lapack GEEV: jobvr = 'N' does not take a VR output tensor")?,
        _ => {},
    }
    Ok(())
}

/// The real-input path writes the caller's complex VR through the
/// pair-expansion kernel, whose unsigned index arithmetic requires non-negative
/// destination strides.
fn check_real_vr_strides<R: CudaDType>(vr: &TensorMutable<'_, Complex<R>, DeviceCuda, Ix2>) -> Result<()> {
    let strides = *vr.view().layout().stride();
    rstsr_assert!(
        strides.iter().all(|&s| s >= 0),
        InvalidLayout,
        "Lapack GEEV: VR strides must be non-negative for the real input path, got {strides:?}"
    )?;
    Ok(())
}

/// The raw generic `Xgeev` call: cuSOLVER destroys `a` while hipSOLVER leaves
/// it intact, `w` gets the `n` eigenvalues, `vr` the packed right
/// eigenvectors where `jobvr` asks for them; `info` is written to device
/// memory.
///
/// # Safety
/// All pointers are live device addresses ordered by the caller; `jobvr` is
/// `'N'` or `'V'` and `vr`/`ldvr` match it (`vr` is null for `'N'`; for `'V'`
/// it names a live block with leading dimension `ldvr`). The workspace is the
/// one the driver tier queried for this shape.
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
///
/// # Safety
/// `a` is a live `n x n` operand, `w` `n` live eigenvalues and (for
/// `jobvr == 'V'`) `vr` a live `n x n` block. `jobvr = 'V'` requires `vr` and
/// `jobvr = 'N'` refuses it; a mismatched pairing or negative real-path VR
/// strides is `InvalidValue`/`InvalidLayout` before any work. The workspace is
/// the queried pair and `info` is the slot the call writes through. Caller
/// buffers may live on another stream of the device: direct vendor buffers
/// (`ColMajor` A, complex `ColMajor` caller VR), `W` and `info` are ordered
/// with their allocation streams, and the row-major write-back kernels and
/// real pair expansion order their caller operands and destinations too.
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
    check_vr_pairing(jobvr, vr.is_some())?;
    if T::GEEV_IS_REAL && jobvr == 'V' {
        if let Some(v) = vr.as_deref() {
            check_real_vr_strides(v)?;
        }
    }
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
            let vr = vr
                .as_deref_mut()
                .ok_or_else(|| rstsr_error!(InvalidValue, "Lapack GEEV: jobvr = 'V' requires a VR output tensor"))?;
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
    let exec = device.stream();
    let direct_a = order == ColMajor;
    let direct_vr = order == ColMajor && jobvr == 'V' && !T::GEEV_IS_REAL;
    let _a_input = if direct_a { crate::kernel::order_input(a.view().raw(), exec)? } else { None };
    let _vr_input = if direct_vr {
        vr.as_deref().map(|v| crate::kernel::order_input(v.view().raw(), exec)).transpose()?
    } else {
        None
    };
    let _info_input = crate::kernel::order_input(info.buf(), exec)?;
    let _w_input = crate::kernel::order_input(w.view().raw(), exec)?;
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
    let _a_output = if direct_a { crate::kernel::order_output(a.view().raw(), exec)? } else { None };
    let _vr_output = if direct_vr {
        vr.as_deref().map(|v| crate::kernel::order_output(v.view().raw(), exec)).transpose()?
    } else {
        None
    };
    let _info_output = crate::kernel::order_output(info.buf(), exec)?;
    let _w_output = crate::kernel::order_output(w.view().raw(), exec)?;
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
        let vr =
            vr.ok_or_else(|| rstsr_error!(InvalidValue, "Lapack GEEV: jobvr = 'V' requires a VR output tensor"))?;
        unpack_c2r(device, order, packed, vr.view_mut(), "VR", info)?;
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
        .ok_or_else(|| rstsr_error!(UnImplemented, "{}", crate::backend::SOLVER_UNAVAILABLE))?;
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
        check_vr_pairing(jobvr, vr.is_some())?;
        if T::GEEV_IS_REAL && jobvr == 'V' {
            if let Some(v) = vr.as_deref() {
                check_real_vr_strides(v)?;
            }
        }
        if !geev_available() {
            return rstsr_raise!(
                UnImplemented,
                "{}: the generic Xgeev route requires {}",
                crate::backend::SOLVER_LOWER,
                GEEV_REQUIREMENT
            );
        }
        let params = Params::new_f()?;
        run_cusolver_with_rules::<T>(device, "geev", |raw_handle| {
            // Query optimal working array(s) size with the actual packed lds.
            // The sizes are address-independent, so the direct-buffer event
            // guards start around the compute call in the work tier below.
            let (a_query, lda_query): (*const T, usize) = match order {
                ColMajor => (a.view().as_ptr(), a.view().testify_ld(ColMajor, "A")?),
                RowMajor => (core::ptr::null(), n.max(1)),
            };
            let ldvr_query = if jobvr == 'V' {
                match order {
                    ColMajor if !T::GEEV_IS_REAL => {
                        let vr = vr.as_deref().ok_or_else(|| {
                            rstsr_error!(InvalidValue, "Lapack GEEV: jobvr = 'V' requires a VR output tensor")
                        })?;
                        vr.view().testify_ld(ColMajor, "VR")?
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
    /// generic `Xgeev` route. A runtime without it declines every call, so its
    /// contracts are the forced-gate refusal below instead.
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
        let mut vr = TensorMutable::Owned(
            rt::asarray((vec![Complex::new(0.0f64, 0.0); 4], [2, 2].c(), &device)).into_dim::<Ix2>(),
        );
        let params = Params::new_f().rstsr_unwrap();
        let mut workspace = XWorkspace::new_f(&device, 1, 0).rstsr_unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: live buffers; the call must refuse before enqueuing
        let err = unsafe {
            geev_work(&device, RowMajor, 'V', 2, &mut a, &mut w, Some(&mut vr), &params, &mut workspace, &info)
        }
        .expect_err("refused");
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");
    }

    /// The `_work` tier refuses a mismatched `jobvr`/VR pair before packing or
    /// calling the vendor: `'N'` with a VR block, and `'V'` without one.
    #[test]
    fn work_tier_refuses_a_mismatched_vr_pairing() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let a = rt::asarray((vec![0.0f64, -1.0, 1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>();
        let mut a = TensorMutable::Owned(a);
        let mut w =
            TensorMutable::Owned(rt::asarray((vec![Complex::new(0.0f64, 0.0); 2], [2].c(), &device)).into_dim::<Ix1>());
        let mut vr = TensorMutable::Owned(
            rt::asarray((vec![Complex::new(-7.0f64, 0.0); 4], [2, 2].c(), &device)).into_dim::<Ix2>(),
        );
        let params = Params::new_f().rstsr_unwrap();
        let mut workspace = XWorkspace::new_f(&device, 1, 0).rstsr_unwrap();
        let info = InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero).rstsr_unwrap();
        // SAFETY: live buffers; the call must refuse before enqueuing
        let err = unsafe { geev_work(&device, RowMajor, 'V', 2, &mut a, &mut w, None, &params, &mut workspace, &info) }
            .expect_err("'V' needs a VR tensor");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
        // SAFETY: live buffers; the call must refuse before touching VR
        let err = unsafe {
            geev_work(&device, RowMajor, 'N', 2, &mut a, &mut w, Some(&mut vr), &params, &mut workspace, &info)
        }
        .expect_err("'N' refuses a VR tensor");
        assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{err:?}");
        assert_eq!(
            crate::transfer::d2h_full(vr.view().raw()).rstsr_unwrap(),
            vec![Complex::new(-7.0f64, 0.0); 4],
            "the refused VR block must be untouched"
        );
    }

    /// The driver seam refuses inconsistent `jobvr`/VR pairings before the
    /// query: `'V'` with no VR used to panic, and `'N'` with a VR block used to
    /// launch the real pair expansion against a null source.
    #[test]
    fn driver_refuses_a_mismatched_vr_pairing() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let info = InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero).rstsr_unwrap();
        for order in [RowMajor, ColMajor] {
            let mut a = TensorMutable::Owned(
                rt::asarray((vec![0.0f64, -1.0, 1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_contig(order),
            );
            let mut w = TensorMutable::Owned(
                rt::asarray((vec![Complex::new(0.0f64, 0.0); 2], [2].c(), &device)).into_dim::<Ix1>(),
            );
            let mut vr = TensorMutable::Owned(
                rt::asarray((vec![Complex::new(-7.0f64, 0.0); 4], [2, 2].c(), &device))
                    .into_dim::<Ix2>()
                    .into_contig(order),
            );
            // SAFETY: live operands; the driver refuses before any call
            let err = unsafe { DeviceCuda::driver_geev(&device, order, 'V', 2, &mut a, &mut w, None, &info) }
                .expect_err("'V' needs a VR tensor");
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{order:?}: {err:?}");
            // SAFETY: live operands; the driver refuses before touching VR
            let err = unsafe { DeviceCuda::driver_geev(&device, order, 'N', 2, &mut a, &mut w, Some(&mut vr), &info) }
                .expect_err("'N' refuses a VR tensor");
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{order:?}: {err:?}");
            assert_eq!(
                crate::transfer::d2h_full(vr.view().raw()).rstsr_unwrap(),
                vec![Complex::new(-7.0f64, 0.0); 4],
                "{order:?}: the refused VR block must be untouched"
            );
        }
        // the complex input path used to panic on a missing VR in its column-major arm
        for order in [RowMajor, ColMajor] {
            let mut a = TensorMutable::Owned(
                rt::asarray((
                    vec![
                        Complex::new(0.0f64, 0.0),
                        Complex::new(-1.0, 0.0),
                        Complex::new(1.0, 0.0),
                        Complex::new(0.0, 0.0),
                    ],
                    [2, 2].c(),
                    &device,
                ))
                .into_dim::<Ix2>()
                .into_contig(order),
            );
            let mut w = TensorMutable::Owned(
                rt::asarray((vec![Complex::new(0.0f64, 0.0); 2], [2].c(), &device)).into_dim::<Ix1>(),
            );
            let mut vr = TensorMutable::Owned(
                rt::asarray((vec![Complex::new(-7.0f64, 0.0); 4], [2, 2].c(), &device))
                    .into_dim::<Ix2>()
                    .into_contig(order),
            );
            // SAFETY: live operands; the driver refuses before any call
            let err = unsafe { DeviceCuda::driver_geev(&device, order, 'V', 2, &mut a, &mut w, None, &info) }
                .expect_err("'V' needs a VR tensor");
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{order:?}: {err:?}");
            // SAFETY: live operands; the driver refuses before touching VR
            let err = unsafe { DeviceCuda::driver_geev(&device, order, 'N', 2, &mut a, &mut w, Some(&mut vr), &info) }
                .expect_err("'N' refuses a VR tensor");
            assert!(matches!(err.inner, RSTSRError::InvalidValue(_)), "{order:?}: {err:?}");
            assert_eq!(crate::transfer::d2h_full(vr.view().raw()).rstsr_unwrap(), vec![Complex::new(-7.0f64, 0.0); 4]);
        }
    }

    /// The real-input path writes VR through the pair-expansion kernel with
    /// unsigned index arithmetic, so a negative-stride VR layout is refused
    /// before the vendor call; the complex path keeps its own leading-dimension
    /// checks.
    #[test]
    fn real_input_refuses_negative_vr_strides() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let info = InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero).rstsr_unwrap();
        for order in [RowMajor, ColMajor] {
            let mut a = TensorMutable::Owned(
                rt::asarray((vec![0.0f64, -1.0, 1.0, 0.0], [2, 2].c(), &device)).into_dim::<Ix2>().into_contig(order),
            );
            let mut w = TensorMutable::Owned(
                rt::asarray((vec![Complex::new(0.0f64, 0.0); 2], [2].c(), &device)).into_dim::<Ix1>(),
            );
            let vr = rt::asarray((vec![Complex::new(0.0f64, 0.0); 4], [2, 2].c(), &device)).into_dim::<Ix2>();
            let mut vr = TensorMutable::Owned(vr.into_flip(0));
            assert!(vr.view().layout().stride().iter().any(|&s| s < 0));
            // SAFETY: live operands; the stride check refuses before any call
            let err = unsafe { DeviceCuda::driver_geev(&device, order, 'V', 2, &mut a, &mut w, Some(&mut vr), &info) }
                .expect_err("negative VR strides");
            assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{order:?}: {err:?}");
        }
    }

    /// The driver refuses by name when the generic route is unavailable: the
    /// forced gate pins the non-generic arm (the one a runtime without
    /// `Xgeev` takes), and `driver_geev` raises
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
        let mut vr = TensorMutable::Owned(
            rt::asarray((vec![Complex::new(0.0f64, 0.0); 4], [2, 2].c(), &device)).into_dim::<Ix2>(),
        );
        let info = InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero).rstsr_unwrap();
        let err = {
            let _pin = forced_gate(Gate::Legacy);
            // SAFETY: live operands; the driver refuses before any call
            unsafe { DeviceCuda::driver_geev(&device, RowMajor, 'V', 2, &mut a, &mut w, Some(&mut vr), &info) }
        }
        .expect_err("the pinned legacy arm has no generic geev");
        assert!(matches!(err.inner, RSTSRError::UnImplemented(_)), "{err:?}");
        assert!(format!("{err}").contains(crate::cusolver_wrap::x_symbol::GEEV_REQUIREMENT), "{err}");
    }
}
