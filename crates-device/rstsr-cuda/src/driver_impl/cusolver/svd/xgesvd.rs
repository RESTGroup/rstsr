//! The CUDA `gesvd` translation: the twin of `driver_impl/lapack/svd/gesvd.rs`
//! (ADR-0009), tier for tier — the generic 64-bit entry (`dataTypeA` and the
//! compute type select the scalar, where the CPU file calls one typed FFI entry
//! per dtype), the `_work` tier with the layout branch (`gesvd_work`) and the
//! driver tier with query, workspace and the compute call as two statements
//! (the [`CusolverGesvdDriverAPI`] impl for [`DeviceCuda`]).
//!
//! The substitutions the device forces (the substitution table of ADR-0009
//! plus the ones this routine adds):
//! - `info` is device memory, owned by the builder's [`InfoSlot`] and read by the kernels that
//!   write the row-major results back — the CPU thunk's `if *info != 0 { return }` before each
//!   write-back, decided on the device with no host wait.
//! - The operands pass as tensor views rather than pointers.
//! - `superb` has no cuSOLVER counterpart and is not an operand here (the CPU backs it up from
//!   `work`/`rwork`); the builder returns it zero-filled.
//! - The row-major arm's `u_t`/`vt_t` scratch is `output_scratch`, the CPU thunk's
//!   `uninitialized_vec` pair: the routine writes it, then it is relayed into the caller's operand
//!   (the CPU's `orderchange_out_c2r`).
//! - cuSOLVER's `Xgesvd` refuses a wide operand (`m < n`), where the CPU entry takes any shape:
//!   `gesvd_wide` factors the conjugate transpose and relays the factors back (a declared
//!   deviation, not a translation row).
//! - `Xgesvd`'s host workspace is used during the host phase before the call returns; it does not
//!   make the call wait for the device work (measured: the call returns with `cudaStreamQuery`
//!   still `cudaErrorNotReady`), and a nonzero queried host size is no host wait.

use crate::cusolver_wrap::gate::{check_or_decline, run_cusolver_with_rules, CusolverCallOutcome};
use crate::cusolver_wrap::{check, CusolverScalar, Params, XWorkspace};
use crate::device::DeviceCuda;
use crate::dtype::{CudaBlasFloat, CudaDType};
use crate::linalg::info::InfoSlot;
use crate::linalg::lapack_svd::gesvd::CusolverGesvdDriverAPI;
use crate::linalg::layout::{output_scratch, pack_r2c, unpack_c2r, Packed};
use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
use cudarc::cusolver::sys::{self, cusolverDnHandle_t, cusolverStatus_t};
#[cfg(not(rstsr_hip))]
use cudarc::cusolver::sys::{cusolverDnXgesvd, cusolverDnXgesvd_bufferSize};
#[cfg(rstsr_hip)]
use duplicate::duplicate_item;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;
#[cfg(rstsr_hip)]
use num::Complex;

/// The gesvd scalar bound: the generic-X facts on CUDA; on HIP also the
/// typed legacy entry ([`GesvdAtom`]).
#[cfg(not(rstsr_hip))]
use CusolverScalar as GesvdBound;
#[cfg(rstsr_hip)]
use GesvdAtom as GesvdBound;

/// [HIP] The typed legacy `?gesvd` pair (call + workspace query) per scalar.
///
/// ROCm's hipSOLVER has no `Xgesvd`; the legacy typed entries are the device
/// routine. The workspace query answers one device `lwork` (elements of the
/// scalar); the real workspace `rwork` is `min(m, n)` reals.
#[cfg(rstsr_hip)]
pub(crate) trait GesvdAtom: CudaBlasFloat<Real: CudaDType> + CusolverScalar {
    /// The real scalar: of the singular values and of `rwork`.
    type RVal: Copy;
    /// The C element type of the data pointers (the scalar itself, or the
    /// library's complex pair).
    type CAtom: Copy;
    #[allow(clippy::too_many_arguments)]
    unsafe fn call(
        handle: cusolverDnHandle_t,
        jobu: char,
        jobvt: char,
        m: usize,
        n: usize,
        a: *mut Self,
        lda: usize,
        s: *mut Self::RVal,
        u: *mut Self,
        ldu: usize,
        vt: *mut Self,
        ldvt: usize,
        work: *mut Self::CAtom,
        lwork: usize,
        rwork: *mut Self::RVal,
        info: *mut i32,
    ) -> cusolverStatus_t;
    /// The device workspace, in elements of the scalar.
    unsafe fn query(handle: cusolverDnHandle_t, m: usize, n: usize) -> Result<usize>;
}

#[cfg(rstsr_hip)]
#[duplicate_item(
    T                  call_entry                     query_entry                            rval   catom;
    [f32]              [sys::cusolverDnSgesvd]        [sys::cusolverDnSgesvd_bufferSize]     [f32]  [f32];
    [f64]              [sys::cusolverDnDgesvd]        [sys::cusolverDnDgesvd_bufferSize]     [f64]  [f64];
    [Complex<f32>]     [sys::cusolverDnCgesvd]        [sys::cusolverDnCgesvd_bufferSize]     [f32]  [sys::cuComplex];
    [Complex<f64>]     [sys::cusolverDnZgesvd]        [sys::cusolverDnZgesvd_bufferSize]     [f64]  [sys::cuDoubleComplex];
)]
impl GesvdAtom for T {
    type RVal = rval;
    type CAtom = catom;

    #[allow(clippy::too_many_arguments)]
    unsafe fn call(
        handle: cusolverDnHandle_t,
        jobu: char,
        jobvt: char,
        m: usize,
        n: usize,
        a: *mut Self,
        lda: usize,
        s: *mut Self::RVal,
        u: *mut Self,
        ldu: usize,
        vt: *mut Self,
        ldvt: usize,
        work: *mut Self::CAtom,
        lwork: usize,
        rwork: *mut Self::RVal,
        info: *mut i32,
    ) -> cusolverStatus_t {
        let cvt = |x: usize| -> core::ffi::c_int { x as core::ffi::c_int };
        unsafe {
            call_entry(
                handle,
                jobu as core::ffi::c_schar,
                jobvt as core::ffi::c_schar,
                cvt(m),
                cvt(n),
                a.cast::<catom>(),
                cvt(lda),
                s,
                u.cast::<catom>(),
                cvt(ldu),
                vt.cast::<catom>(),
                cvt(ldvt),
                work,
                cvt(lwork),
                rwork,
                info,
            )
        }
    }

    unsafe fn query(handle: cusolverDnHandle_t, m: usize, n: usize) -> Result<usize> {
        let mut lwork: core::ffi::c_int = 0;
        let status = unsafe { query_entry(handle, m as core::ffi::c_int, n as core::ffi::c_int, &mut lwork) };
        check("gesvd buffer size", status)?;
        Ok(lwork.max(0) as usize)
    }
}

/// The generic `?gesvd` call: `a` is destroyed, `s` gets the `min(m, n)`
/// singular values, `u`/`vt` are written where the flags ask for them.
///
/// # Safety
/// All pointers live on the device's stream; the workspace is the one
/// [`CusolverGesvdDriverAPI`] queried for this shape.
#[cfg(not(rstsr_hip))]
#[allow(clippy::too_many_arguments)]
unsafe fn gesvd_ffi<T: CusolverScalar + CudaBlasFloat<Real: CudaDType>>(
    handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    params: &Params,
    jobu: char,
    jobvt: char,
    m: usize,
    n: usize,
    a: *mut T::Atom,
    lda: usize,
    s: *mut T::Real,
    u: *mut T::Atom,
    ldu: usize,
    vt: *mut T::Atom,
    ldvt: usize,
    lwork: usize,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<cudarc::cusolver::sys::cusolverStatus_t> {
    let _ = lwork;
    // SAFETY: the caller guarantees the pointers and the workspace
    let status = unsafe {
        cusolverDnXgesvd(
            handle,
            params.cu(),
            jobu as core::ffi::c_schar,
            jobvt as core::ffi::c_schar,
            i64::try_from(m)?,
            i64::try_from(n)?,
            T::CUDA_DATA_TYPE,
            a.cast::<core::ffi::c_void>(),
            i64::try_from(lda)?,
            T::CUDA_W_TYPE,
            s.cast::<core::ffi::c_void>(),
            T::CUDA_DATA_TYPE,
            u.cast::<core::ffi::c_void>(),
            i64::try_from(ldu)?,
            T::CUDA_DATA_TYPE,
            vt.cast::<core::ffi::c_void>(),
            i64::try_from(ldvt)?,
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

#[cfg(rstsr_hip)]
#[allow(clippy::too_many_arguments)]
unsafe fn gesvd_ffi<T: GesvdBound>(
    handle: cusolverDnHandle_t,
    _params: &Params,
    jobu: char,
    jobvt: char,
    m: usize,
    n: usize,
    a: *mut T,
    lda: usize,
    s: *mut T::RVal,
    u: *mut T,
    ldu: usize,
    vt: *mut T,
    ldvt: usize,
    lwork: usize,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<cusolverStatus_t> {
    let work = workspace.device_ptr_mut().cast::<T::CAtom>();
    let rwork = workspace.device_ptr_mut().byte_add(lwork * core::mem::size_of::<T::CAtom>()).cast::<T::RVal>();
    // SAFETY: the caller guarantees the pointers and the workspace
    Ok(unsafe {
        T::call(
            handle,
            jobu,
            jobvt,
            m,
            n,
            a,
            lda,
            s,
            u,
            ldu,
            vt,
            ldvt,
            work,
            lwork,
            rwork,
            info.device_ptr().cast::<i32>(),
        )
    })
}

/// The LAPACKE `_work` tier of `gesvd`: the layout branch of the CPU thunk.
/// Column-major: the caller's buffers through their leading dimensions.
/// Row-major: the CPU thunk's `-6`/`-9`/`-11` leading-dimension checks (host
/// checks, raised as the builder's `testify_ld` raises them), `A` relaid out
/// into a tight column-major scratch, the routine called with `U`/`VT` in
/// tight column-major scratch of their own, then both relaid out into the
/// caller's operands — on `info == 0` only, which the kernels read on the
/// device.
///
/// # Safety
/// `a` a live `m x n` operand, `s` `min(m, n)` reals, `u`/`vt` live at the
/// shapes the flags ask for; `workspace` the pair the driver tier queried.
#[allow(clippy::too_many_arguments)]
unsafe fn gesvd_work_on_handle<T>(
    device: &DeviceCuda,
    raw_handle: cudarc::cusolver::sys::cusolverDnHandle_t,
    order: FlagOrder,
    jobu: char,
    jobvt: char,
    m: usize,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    lda: usize,
    s: &mut Tensor<T::Real, DeviceCuda, Ix1>,
    mut u: Option<&mut Tensor<T, DeviceCuda, Ix2>>,
    ldu: usize,
    mut vt: Option<&mut Tensor<T, DeviceCuda, Ix2>>,
    ldvt: usize,
    params: &Params,
    lwork: usize,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<CusolverCallOutcome>
where
    T: CudaBlasFloat<Real: CudaDType> + GesvdBound,
{
    // the CPU thunk's leading-dimension checks, Fortran argument numbering
    let nrows_u = match jobu {
        'A' | 'S' => m,
        _ => 0,
    };
    let ncols_u = match jobu {
        'A' => m,
        'S' => m.min(n),
        _ => 0,
    };
    let nrows_vt = match jobvt {
        'A' => n,
        'S' => m.min(n),
        _ => 0,
    };
    let ncols_vt = match jobvt {
        'A' | 'S' => n,
        _ => 0,
    };
    match order {
        ColMajor => {
            // SAFETY: live operands; the workspace is the queried pair
            let status = unsafe {
                gesvd_ffi::<T>(
                    raw_handle,
                    params,
                    jobu,
                    jobvt,
                    m,
                    n,
                    a.view_mut().as_mut_ptr().cast(),
                    lda,
                    s.as_mut_ptr().cast(),
                    u.as_ref().map_or(std::ptr::null_mut(), |u| u.as_ptr().cast_mut().cast()),
                    ldu,
                    vt.as_ref().map_or(std::ptr::null_mut(), |v| v.as_ptr().cast_mut().cast()),
                    ldvt,
                    lwork,
                    workspace,
                    info,
                )?
            };
            Ok(match check_or_decline("gesvd", status)? {
                None => CusolverCallOutcome::Ran,
                Some(status) => CusolverCallOutcome::Declined(status),
            })
        },
        RowMajor => {
            rstsr_assert!(
                lda >= n,
                InvalidLayout,
                "Lapack GESVD: illegal leading dimension of A (Fortran argument 6)"
            )?;
            rstsr_assert!(
                !(jobu == 'A' || jobu == 'S') || ldu >= ncols_u,
                InvalidLayout,
                "Lapack GESVD: illegal leading dimension of U (Fortran argument 9)"
            )?;
            rstsr_assert!(
                !(jobvt == 'A' || jobvt == 'S') || ldvt >= ncols_vt,
                InvalidLayout,
                "Lapack GESVD: illegal leading dimension of VT (Fortran argument 11)"
            )?;
            // tight column-major scratch for A and for the two outputs
            let mut packed_a = pack_r2c(device, order, a.view_mut(), "A")?;
            let mut u_scratch: Option<Packed<T>> = match u.as_ref() {
                Some(_) => Some(output_scratch(device, nrows_u, ncols_u)?),
                None => None,
            };
            let mut vt_scratch: Option<Packed<T>> = match vt.as_ref() {
                Some(_) => Some(output_scratch(device, nrows_vt, ncols_vt)?),
                None => None,
            };
            let ldu_t = nrows_u.max(1);
            let ldvt_t = nrows_vt.max(1);
            // SAFETY: the scratch lives as long as the call; the workspace is
            // the queried pair
            // a declined call returns before the write-backs, which only run
            // on a computed result (the CPU thunk: on `info == 0` only)
            let status = unsafe {
                gesvd_ffi::<T>(
                    raw_handle,
                    params,
                    jobu,
                    jobvt,
                    m,
                    n,
                    packed_a.ptr().cast(),
                    packed_a.ld(),
                    s.as_mut_ptr().cast(),
                    u_scratch.as_mut().map_or(std::ptr::null_mut(), |p| p.ptr().cast()),
                    ldu_t,
                    vt_scratch.as_mut().map_or(std::ptr::null_mut(), |p| p.ptr().cast()),
                    ldvt_t,
                    lwork,
                    workspace,
                    info,
                )?
            };
            let outcome = match check_or_decline("gesvd", status)? {
                None => CusolverCallOutcome::Ran,
                Some(status) => CusolverCallOutcome::Declined(status),
            };
            if matches!(outcome, CusolverCallOutcome::Declined(_)) {
                return Ok(outcome);
            }
            unsafe {
                unpack_c2r(device, order, &packed_a, a.view_mut(), "A", info)?;
                if let (Some(p), Some(u)) = (&u_scratch, u.as_mut()) {
                    unpack_c2r(device, order, p, u.view_mut(), "U", info)?;
                }
                if let (Some(p), Some(vt)) = (&vt_scratch, vt.as_mut()) {
                    unpack_c2r(device, order, p, vt.view_mut(), "VT", info)?;
                }
            }
            Ok(outcome)
        },
    }
}

/// The LAPACKE `_work` tier of `gesvd` on the device's own handle.
/// See [`gesvd_work_on_handle`].
///
/// # Safety
/// See [`gesvd_work_on_handle`].
#[allow(dead_code)] // the tier twin of the CPU `_work`; the drivers run the rules
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gesvd_work<T>(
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
    params: &Params,
    workspace: &mut XWorkspace,
    info: &InfoSlot,
) -> Result<()>
where
    T: CudaBlasFloat<Real: CudaDType> + GesvdBound,
{
    let handle = device
        .stream()
        .cusolver()
        .ok_or_else(|| rstsr_error!(UnImplemented, "{}", crate::backend::SOLVER_UNAVAILABLE))?;
    #[cfg(rstsr_hip)]
    let lwork = unsafe { T::query(handle.cu(), m, n)? };
    #[cfg(not(rstsr_hip))]
    let lwork = 0usize;
    // SAFETY: live operands; the workspace is the queried pair
    match unsafe {
        gesvd_work_on_handle(
            device,
            handle.cu(),
            order,
            jobu,
            jobvt,
            m,
            n,
            a,
            lda,
            s,
            u,
            ldu,
            vt,
            ldvt,
            params,
            lwork,
            workspace,
            info,
        )
    }? {
        CusolverCallOutcome::Ran => Ok(()),
        CusolverCallOutcome::Declined(status) => check("gesvd", status),
    }
}

/// The wide-matrix arm of the driver: cuSOLVER's `Xgesvd` requires `m >= n`,
/// where the CPU's LAPACK entry takes any shape. A wide `A` is factored
/// through its conjugate transpose (`A = U S VT` from `A^H = V S U^H`): the
/// operand is copied conjugate-transposed into a column-major scratch, the
/// jobs are swapped, and `U`/`VT` are relayed back conjugate-transposed. The
/// caller's `a` is not written (the scratch takes the factorization).
///
/// # Safety
/// The operands are live at the shapes the flags ask for; `info` is the
/// builder's slot.
#[allow(clippy::too_many_arguments)]
unsafe fn gesvd_wide<T>(
    device: &DeviceCuda,
    jobu: char,
    jobvt: char,
    m: usize,
    n: usize,
    a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    s: &mut Tensor<T::Real, DeviceCuda, Ix1>,
    u: Option<&mut Tensor<T, DeviceCuda, Ix2>>,
    vt: Option<&mut Tensor<T, DeviceCuda, Ix2>>,
    info: &InfoSlot,
) -> Result<()>
where
    T: CudaBlasFloat<Real: CudaDType> + GesvdBound,
{
    // the transposed operand, tight and column-major
    let mut a_h: Tensor<T, DeviceCuda, Ix2> = zeros_f(([n, m].f(), device))?.into_dim::<Ix2>();
    a_h.assign_f(a.view().into_reverse_axes().conj())?;
    let mut a_h = TensorMutable::Owned(a_h);
    // the swapped problem's U is `V` (n rows), its VT is `U^H` (m by m)
    let mut u_h: Option<Tensor<T, DeviceCuda, Ix2>> = match jobvt {
        'A' => Some(zeros_f(([n, n].f(), device))?.into_dim::<Ix2>()),
        'S' => Some(zeros_f(([n, m].f(), device))?.into_dim::<Ix2>()),
        _ => None,
    };
    let mut vt_h: Option<Tensor<T, DeviceCuda, Ix2>> = match jobu {
        'A' | 'S' => Some(zeros_f(([m, m].f(), device))?.into_dim::<Ix2>()),
        _ => None,
    };
    let ldu = match jobvt {
        'A' | 'S' => n,
        _ => 1,
    };
    let ldvt = match jobu {
        'A' | 'S' => m,
        _ => 1,
    };
    DeviceCuda::driver_gesvd(
        device,
        ColMajor,
        jobvt,
        jobu,
        n,
        m,
        &mut a_h,
        n,
        s,
        u_h.as_mut(),
        ldu,
        vt_h.as_mut(),
        ldvt,
        info,
    )?;
    // `A = (VT')^H S (U')^H`; the relay is unconditional, so a failed
    // factorization leaves the factors unspecified, as the CPU's do
    if let (Some(u), Some(vt_h)) = (u, &vt_h) {
        u.assign_f(vt_h.view().t().conj())?;
    }
    if let (Some(vt), Some(u_h)) = (vt, &u_h) {
        vt.assign_f(u_h.view().t().conj())?;
    }
    Ok(())
}

/// The LAPACKE high tier of `gesvd`: the workspace query (cuSOLVER's
/// `bufferSize` entry, the routine's own query), the workspace, then the
/// compute call through the `_work` tier — two separate statements. The query
/// is sized for the operand the `_work` tier will pass: the caller's leading
/// dimensions under a column-major operand, the tight ones of the scratch
/// under a row-major one.
impl<T> CusolverGesvdDriverAPI<T> for DeviceCuda
where
    T: CudaBlasFloat<Real: CudaDType> + GesvdBound,
{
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
        mut u: Option<&mut Tensor<T, DeviceCuda, Ix2>>,
        ldu: usize,
        mut vt: Option<&mut Tensor<T, DeviceCuda, Ix2>>,
        ldvt: usize,
        info: &InfoSlot,
    ) -> Result<()> {
        // cuSOLVER refuses a wide operand: factor its conjugate transpose, before the rule list
        // takes the handle lock (the recursion enters it again). This arm works on the packed
        // factor, so it skips `_work`'s row-major leading-dimension check, which applies to the
        // caller's `a` before packing.
        if m < n {
            return unsafe { gesvd_wide(device, jobu, jobvt, m, n, a, s, u, vt, info) };
        }
        // the query's leading dimensions follow the arm the call takes
        #[cfg(not(rstsr_hip))]
        let query_shape = {
            let nrows_u = match jobu {
                'A' | 'S' => m,
                _ => 0,
            };
            let nrows_vt = match jobvt {
                'A' => n,
                'S' => m.min(n),
                _ => 0,
            };
            // The row-major arm factors and writes tight scratch, not the caller's
            // buffers; the query's size is address-independent, so that arm passes
            // null for all three operands.
            let row_major = order == RowMajor;
            let a_query = if row_major { std::ptr::null() } else { a.view().as_ptr() };
            let u_query =
                if row_major { std::ptr::null() } else { u.as_ref().map_or(std::ptr::null(), |u| u.as_ptr()) };
            let vt_query =
                if row_major { std::ptr::null() } else { vt.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()) };
            let (lda_query, ldu_query, ldvt_query) =
                if row_major { (m.max(1), nrows_u.max(1), nrows_vt.max(1)) } else { (lda, ldu, ldvt) };
            (row_major, a_query, u_query, vt_query, lda_query, ldu_query, ldvt_query)
        };
        #[cfg(rstsr_hip)]
        let _ = order;
        let params = Params::new_f()?;
        run_cusolver_with_rules::<T>(device, "gesvd", |raw_handle| {
            #[cfg(not(rstsr_hip))]
            let (mut workspace, lwork) = {
                let (row_major, a_query, u_query, vt_query, lda_query, ldu_query, ldvt_query) = query_shape;
                let mut device_bytes = 0;
                let mut host_bytes = 0;
                // SAFETY: the sizes are host outputs; the pointers are null or live operands
                let status = unsafe {
                    cusolverDnXgesvd_bufferSize(
                        raw_handle,
                        params.cu(),
                        jobu as core::ffi::c_schar,
                        jobvt as core::ffi::c_schar,
                        i64::try_from(m)?,
                        i64::try_from(n)?,
                        T::CUDA_DATA_TYPE,
                        a_query.cast::<core::ffi::c_void>(),
                        i64::try_from(lda_query)?,
                        T::CUDA_W_TYPE,
                        s.as_ptr().cast::<core::ffi::c_void>(),
                        T::CUDA_DATA_TYPE,
                        u_query.cast::<core::ffi::c_void>(),
                        i64::try_from(ldu_query)?,
                        T::CUDA_DATA_TYPE,
                        vt_query.cast::<core::ffi::c_void>(),
                        i64::try_from(ldvt_query)?,
                        T::CUDA_COMPUTE_TYPE,
                        &mut device_bytes,
                        &mut host_bytes,
                    )
                };
                if let Some(status) = check_or_decline("gesvd buffer size", status)? {
                    return Ok(CusolverCallOutcome::Declined(status));
                }
                // allocate the pair (a failed allocation is the CPU's `-1010`)
                let workspace = XWorkspace::new_f(device, device_bytes, host_bytes)?;
                let _ = row_major;
                (workspace, 0usize)
            };
            #[cfg(rstsr_hip)]
            let (mut workspace, lwork) = {
                let lwork = unsafe { T::query(raw_handle, m, n)? };
                let rwork_elems = m.min(n).max(1);
                let work_bytes =
                    lwork * core::mem::size_of::<T::CAtom>() + rwork_elems * core::mem::size_of::<T::RVal>();
                (XWorkspace::new_f(device, work_bytes, 0)?, lwork)
            };
            // reborrow the optional outputs: the closure may run per rule
            let u_ref = u.as_deref_mut();
            let vt_ref = vt.as_deref_mut();
            // call the routine
            // SAFETY: live operands; the workspace is the queried pair
            unsafe {
                gesvd_work_on_handle(
                    device,
                    raw_handle,
                    order,
                    jobu,
                    jobvt,
                    m,
                    n,
                    a,
                    lda,
                    s,
                    u_ref,
                    ldu,
                    vt_ref,
                    ldvt,
                    &params,
                    lwork,
                    &mut workspace,
                    info,
                )
            }
        })
    }
}
