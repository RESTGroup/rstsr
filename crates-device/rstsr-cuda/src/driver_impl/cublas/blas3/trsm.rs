//! The CUDA `trsm` translation: the twin of `driver_impl/cblas/blas3/trsm.rs`
//! — the typed FFI entry ([`CublasTrsmScalar`], the `cblas_*trsm` of the CPU
//! vendor file) and the driver tier (the [`CublasTrsmDriverAPI`] impl). The
//! builder above it (`linalg/blas3/trsm.rs`) holds the seam trait; there is no
//! `_work` tier, as in the CPU file (cblas takes row-major natively).
//!
//! The compute rules run through the shared BLAS-3 gate
//! ([`crate::cublas_wrap::gate::blas3_controls`]): every rule of the device's
//! fallback list is attempted in order, and an exhausted list raises
//! `UnImplemented` naming every attempt.

use crate::compute_mode::{resolve_rules_for_output, ComputePolicy, OutputType};
use crate::cublas_wrap::gate::{
    acquire_cublas_workspace, blas3_controls, verify_readback_for, ClassicAsk, CublasRuntime,
};
use crate::cublas_wrap::{
    flags, symbols, with_compute_scope, with_math_mode, CublasHandle, CublasScalar, HandleComputeScope, ScopeOutcome,
};
use crate::device::DeviceCuda;
use crate::dtype::CudaBlasFloat;
use crate::linalg::blas3::trsm::CublasTrsmDriverAPI;
use crate::prelude_dev::*;
use cudarc::cublas::sys::{cublasCtrsm_v2, cublasDtrsm_v2, cublasStrsm_v2, cublasZtrsm_v2};
use duplicate::duplicate_item;
use num::Complex;
use std::sync::Arc;

/// 16-byte-aligned scalar storage: `cublasZtrsm_v2` dispatches into cuBLASLt, which loads a
/// `Complex<f64>` scale with an aligned SIMD load while Rust aligns `Complex<f64>` to 8 bytes.
#[repr(C, align(16))]
struct AlignedScale<T>(T);

/// The converted cuBLAS arguments of one `trsm` call (flags and dimensions).
#[doc(hidden)]
pub struct TrsmArgs {
    side: cudarc::cublas::sys::cublasSideMode_t,
    uplo: cudarc::cublas::sys::cublasFillMode_t,
    trans: cudarc::cublas::sys::cublasOperation_t,
    diag: cudarc::cublas::sys::cublasDiagType_t,
    m: i32,
    n: i32,
    lda: i32,
    ldb: i32,
}

/// Convert the builder's flags and dimensions to cuBLAS's own terms.
fn trsm_args(
    side: FlagSide,
    uplo: FlagUpLo,
    transa: FlagTrans,
    diag: FlagDiag,
    m: usize,
    n: usize,
    lda: usize,
    ldb: usize,
) -> Result<TrsmArgs> {
    Ok(TrsmArgs {
        side: flags::side(side),
        uplo: flags::uplo(uplo),
        trans: flags::trans(transa)?,
        diag: flags::diag(diag),
        m: i32::try_from(m)?,
        n: i32::try_from(n)?,
        lda: i32::try_from(lda)?,
        ldb: i32::try_from(ldb)?,
    })
}

/// The scalars `cublas<t>trsm` covers: one routine per dtype. The FFI atom
/// is [`CublasScalar::Atom`], a fact of the library, not of the routine.
pub trait CublasTrsmScalar: CudaBlasFloat + CublasScalar {
    /// The output storage type this impl serves, as the compute rules key on it.
    const OUTPUT_TYPE: OutputType;

    /// One column-major `cublas<t>trsm` call, enqueued on the handle's stream.
    /// The twin of `TRSMDriverAPI::driver_trsm`, which needs no handle: a CPU
    /// device finds its library by itself.
    ///
    /// # Safety
    /// `a`, `b` live device pointers with the extents implied by the call.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trsm(
        blas: &CublasHandle,
        side: FlagSide,
        uplo: FlagUpLo,
        transa: FlagTrans,
        diag: FlagDiag,
        m: usize,
        n: usize,
        alpha: Self,
        a: *const Self,
        lda: usize,
        b: *mut Self,
        ldb: usize,
    ) -> Result<()>;

    /// The raw FFI call on an already-scoped handle: the caller's compute
    /// scope owns the arithmetic controls and the workspace.
    ///
    /// # Safety
    /// Same contract as [`CublasTrsmScalar::trsm`], with the handle's lock
    /// held by the compute scope.
    #[allow(clippy::too_many_arguments)]
    unsafe fn trsm_on_handle(
        handle: cudarc::cublas::sys::cublasHandle_t,
        args: &TrsmArgs,
        alpha: &Self,
        a: *const Self,
        b: *mut Self,
    ) -> cudarc::cublas::sys::cublasStatus_t;
}

#[duplicate_item(
    T              trsm_func        output_type;
   [f32          ] [cublasStrsm_v2] [OutputType::F32];
   [f64          ] [cublasDtrsm_v2] [OutputType::F64];
   [Complex<f32> ] [cublasCtrsm_v2] [OutputType::C32];
   [Complex<f64> ] [cublasZtrsm_v2] [OutputType::C64];
)]
impl CublasTrsmScalar for T {
    const OUTPUT_TYPE: OutputType = output_type;

    #[allow(clippy::too_many_arguments)]
    unsafe fn trsm(
        blas: &CublasHandle,
        side: FlagSide,
        uplo: FlagUpLo,
        transa: FlagTrans,
        diag: FlagDiag,
        m: usize,
        n: usize,
        alpha: Self,
        a: *const Self,
        lda: usize,
        b: *mut Self,
        ldb: usize,
    ) -> Result<()> {
        let args = trsm_args(side, uplo, transa, diag, m, n, lda, ldb)?;
        let status = with_math_mode(blas, None, |h| unsafe { Self::trsm_on_handle(h, &args, &alpha, a, b) })?;
        crate::cublas_wrap::check("trsm", status)
    }

    unsafe fn trsm_on_handle(
        handle: cudarc::cublas::sys::cublasHandle_t,
        args: &TrsmArgs,
        alpha: &Self,
        a: *const Self,
        b: *mut Self,
    ) -> cudarc::cublas::sys::cublasStatus_t {
        let aligned_alpha = AlignedScale(*alpha);
        unsafe {
            trsm_func(
                handle,
                args.side,
                args.uplo,
                args.trans,
                args.diag,
                args.m,
                args.n,
                (&aligned_alpha.0 as *const T).cast::<Self::Atom>(),
                a.cast::<Self::Atom>(),
                args.lda,
                b.cast::<Self::Atom>(),
                args.ldb,
            )
        }
    }
}

/// The driver tier: the CPU's `driver_trsm`, with the handle looked up on the
/// device's stream and the leading dimensions derived from the operands. The
/// library is column-major only; the builder passes `ColMajor` after its own
/// flips.
///
/// The device's compute rules are tried in order through the BLAS-3 gate; a
/// rule that does not fit (or that the library declines at launch time) is
/// recorded and the next rule is tried. An exhausted list raises
/// `UnImplemented` naming every attempt, `workspace_policy`, and the
/// `ComputePolicy::Effective` escape hatch.
impl<T> CublasTrsmDriverAPI<T> for DeviceCuda
where
    T: CublasTrsmScalar,
{
    #[allow(clippy::too_many_arguments)]
    unsafe fn driver_trsm(
        device: &DeviceCuda,
        order: FlagOrder,
        side: FlagSide,
        uplo: FlagUpLo,
        transa: FlagTrans,
        diag: FlagDiag,
        m: usize,
        n: usize,
        alpha: T,
        a: &TensorView<'_, T, DeviceCuda, Ix2>,
        b: &mut TensorMutable<'_, T, DeviceCuda, Ix2>,
    ) -> Result<()> {
        rstsr_assert_eq!(order, ColMajor, RuntimeError)?;
        let lda = a.testify_ld(ColMajor, "A")?;
        let ptr_a = a.as_ptr();
        let mut b_view = b.view_mut();
        let ldb = b_view.testify_ld(ColMajor, "B")?;
        let ptr_b = b_view.as_mut_ptr();
        let blas = device
            .stream()
            .cublas()
            .ok_or_else(|| rstsr_error!(UnImplemented, "cublas: cuBLAS is not available on this device"))?;
        let args = trsm_args(side, uplo, transa, diag, m, n, lda, ldb)?;
        run_with_rules(device, blas, &args, T::OUTPUT_TYPE, &alpha, ptr_a, ptr_b)
    }
}

/// Attempt the device's compute rules in order, then raise naming every reason.
#[allow(clippy::too_many_arguments)]
unsafe fn run_with_rules<T: CublasTrsmScalar>(
    device: &DeviceCuda,
    blas: &Arc<CublasHandle>,
    args: &TrsmArgs,
    output: OutputType,
    alpha: &T,
    ptr_a: *const T,
    ptr_b: *mut T,
) -> Result<()> {
    let flags = device.flags();
    let rules = resolve_rules_for_output(Some(output), &flags.compute_fallback, None, output.name())?;
    let exec = device.stream();
    let rt = CublasRuntime { cc: device.compute_capability_f()?, version: symbols::cublas_version(blas.raw_handle()) };
    let mut reasons: Vec<String> = Vec::new();
    for rule in &rules {
        let rule_label = match rule.rule_index {
            Some(i) => format!("rule#{i}"),
            None => "built-in".to_string(),
        };
        let label = match rule.rule_index {
            Some(i) => format!("rule#{i} {}: ", rule.mode),
            None => format!("built-in [{}]: ", rule.mode),
        };
        let trace = |verdict: &str| {
            if flags.trace_linalg {
                eprintln!(
                    "[rstsr-cuda linalg] op=trsm family=blas3 output={} rule={} policy={} verdict={verdict}",
                    output.name(),
                    rule_label,
                    rule.mode
                );
            }
        };
        let controls = match blas3_controls(output, rule.mode, &flags, rt) {
            ClassicAsk::Run(controls) => controls,
            ClassicAsk::No(why) => {
                trace(&format!("declined ({why})"));
                reasons.push(format!("{label}{why}"));
                continue;
            },
        };
        // lock order: readback -> workspace -> handle
        let readback =
            if flags.verify_compute && rule.mode.policy == ComputePolicy::Emulated && controls.fixedpoint_emulated {
                Some(exec.lock_mantissa_readback()?)
            } else {
                None
            };
        // only an emulation or performance policy carries a call-scoped workspace; the other
        // policies leave the handle's default pool alone
        let ws = if matches!(rule.mode.policy, ComputePolicy::Emulated | ComputePolicy::Performant) {
            match acquire_cublas_workspace(exec, rule.mode.policy, &flags)? {
                Ok(ws) => Some(ws),
                Err(why) => {
                    trace(&format!("declined ({why})"));
                    reasons.push(format!("{label}{why}"));
                    continue;
                },
            }
        } else {
            None
        };
        let (ws_ptr, ws_guard) = match ws.as_ref().and_then(|w| w.buffer.as_ref()) {
            Some(buffer) => {
                let (ptr, guard) = buffer.read_ptr_on(exec);
                (ptr as *mut core::ffi::c_void, Some(guard))
            },
            None => (core::ptr::null_mut(), None),
        };
        let scope = HandleComputeScope {
            math: controls.math,
            emulation_strategy: controls.emulation_strategy,
            fixedpoint_mantissa: controls.fixedpoint_mantissa,
            mantissa_count_ptr: readback.as_ref().map(|guard| guard.device_ptr_on()),
            workspace: if ws.as_ref().is_some_and(|w| w.bytes > 0) {
                Some((ws_ptr, ws.as_ref().unwrap().bytes))
            } else {
                None
            },
        };
        // SAFETY: the pointers and extents were checked by the driver tier above
        let outcome = with_compute_scope(blas, scope, |h| unsafe { T::trsm_on_handle(h, args, alpha, ptr_a, ptr_b) })?;
        // the workspace guard is dropped before the readback's synchronization
        drop(ws_guard);
        match outcome {
            ScopeOutcome::Called(cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS) => {
                if let Some(guard) = &readback {
                    let verified = verify_readback_for("trsm", rule.mode, guard.sync_and_read()?)?;
                    trace(&match verified {
                        Some(bits) => format!("ran verified={bits}"),
                        None => "ran".to_string(),
                    });
                } else {
                    trace("ran");
                }
                return Ok(());
            },
            ScopeOutcome::Called(status)
                if matches!(
                    status,
                    cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
                        | cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_ARCH_MISMATCH
                ) =>
            {
                trace(&format!("declined (cuBLAS status {status:?})"));
                reasons.push(format!("{label}cuBLAS status {status:?}"));
                continue;
            },
            ScopeOutcome::Called(status) => crate::cublas_wrap::check("trsm", status)?,
            ScopeOutcome::CublasStatus(status) => {
                trace(&format!("declined (cuBLAS status {status:?})"));
                reasons.push(format!("{label}cuBLAS status {status:?}"));
                continue;
            },
            ScopeOutcome::MissingSymbol(sym) => {
                trace(&format!("declined (the loaded libcublas does not export {sym})"));
                reasons.push(format!("{label}the loaded libcublas does not export {sym}"));
                continue;
            },
        }
    }
    rstsr_raise!(
        UnImplemented,
        "cuda trsm: no compute rule serves the output type {output} (workspace_policy {:?}); attempted: {}; \
         append ComputePolicy::Effective to the compute_fallback rules to run with library-default arithmetic",
        flags.workspace_policy,
        reasons.join("; ")
    )?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trsm_scalar_output_types_match() {
        assert_eq!(<f32 as CublasTrsmScalar>::OUTPUT_TYPE, OutputType::F32);
        assert_eq!(<f64 as CublasTrsmScalar>::OUTPUT_TYPE, OutputType::F64);
        assert_eq!(<Complex<f32> as CublasTrsmScalar>::OUTPUT_TYPE, OutputType::C32);
        assert_eq!(<Complex<f64> as CublasTrsmScalar>::OUTPUT_TYPE, OutputType::C64);
    }
}
