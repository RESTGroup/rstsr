//! Row-major matmul and GEMM dispatch shared by the BLAS device crates.
//!
//! `DeviceBLAS::{matmul, matmul_uninit}` enter the row-major functions in this module. The
//! public helpers ([`matmul_row_major_blas`], [`matmul_uninit_row_major_blas`] and
//! [`gemm_blas_ix2_no_conj_dispatch`]) are also callable directly. Under the column-major
//! default order the trait implementation reverses the caller's axes and swaps the two operands
//! before entering these helpers; the vector-shaped and `(1, 1, 0)` paths can likewise swap
//! operands before falling back, so a naive fallback's operand order need not match `a @ b`.
//!
//! The accelerated path is the linked BLAS library, used only when `TA == TB == TC` and the
//! shared type is one of `f32`, `f64`, `Complex<f32>` or `Complex<f64>` (with a symmetric `?syrk`
//! form for a fresh `a @ a.t()`). Mixed-dtype triples, other same-dtype elements and every 1-D
//! inner dot fall back to the naive CPU kernels: [`gemm_blas_ix2_no_conj_dispatch`] and
//! `gemv_blas_ix1_no_conj_dispatch` for matrix products, the naive dot and uninitialized write-only
//! helpers for the dot and `matmul_uninit` entries.
//!
//! ## Mixed-dtype naive notice
//!
//! When a naive fallback returns successfully and the full storage triple is mixed by
//! [`TypeId`] inequality, the module prints one stderr notice through its private `notice` helper
//! with `env!("CARGO_PKG_NAME")` as the backend label, for example `rstsr-openblas: mixed-dtype
//! matmul ran on the naive kernel; cast operands and output to the same supported dtype to use an
//! accelerated path when available (this notice is printed once per backend per process)`. The
//! predicate uses full-triple [`TypeId`] identity, not C type-name equality, so
//! `i64 @ isize -> isize` is mixed. The line is backend-only and intentionally omits the dtype
//! triple, shape and operand order because column-major and vector-shaped paths may swap operands
//! before the naive helper runs; the BLAS devices have no per-attempt trace flag, so callers
//! needing per-call detail must inspect their inputs.
//!
//! The notice is emitted only after a naive helper returns `Ok`: empty quick returns, invalid
//! layouts, invalid transpose flags and errors are silent, while nonempty `k == 0` products and
//! zero-length inner dots are included when the naive helper actually executes. Same-dtype naive
//! routes (for example integer or non-POD products) do not warn. It is unconditional (no flag or
//! environment variable), independent of any tracing, and once per backend crate per process: each
//! BLAS device crate compiles this shared source with its own private `Once`, so a process linking
//! several backends (other BLAS crates, CUDA or HIP) may receive one line per backend, while later
//! calls on the same backend stay silent. CPU serial/Faer devices do not call this helper, and
//! bare-metal `no_std` builds exclude these std-only BLAS crates, so both stay silent.

use crate::matmul_impl::*;
use crate::prelude_dev::*;
use crate::threading::with_num_threads;
use core::any::TypeId;
use core::ops::{Add, Mul};
use core::slice::{from_raw_parts, from_raw_parts_mut};
use core::sync::atomic::{AtomicPtr, Ordering};
use num::{Complex, Zero};
use rayon::prelude::*;

mod notice {
    //! Private per-backend notice for mixed-dtype matmul that ran on the naive kernel.
    //!
    //! Each BLAS device crate compiles this shared source separately, so the private [`Once`] gate
    //! is per backend crate: each backend prints at most one line per process, labelled by its own
    //! crate name (`rstsr-openblas`, ...), and a process linking several backends may receive one
    //! line from each. Later calls on the same backend stay silent.
    //!
    //! The predicate is [`TypeId`] inequality over the full storage triple, not C type-name
    //! equality: `i64` and `isize` are different dtypes here. Emission is tied to the actual
    //! successful naive route, never to a static "no accelerated plan" classification; resolution
    //! queries, empty outputs, invalid triples and errors stay silent. Same-dtype naive routes (for
    //! example a layout fallback or an integer product) do not warn.
    //!
    //! The message is backend-only and deliberately omits the dtype triple, shape and operand
    //! order: a ColMajor or vector-shaped product can swap operands before the naive helper runs,
    //! and the one-time line cannot identify later calls anyway. It is unconditional and
    //! independent of route tracing. CPU serial/Faer devices do not call this helper, and
    //! bare-metal `no_std` builds exclude these std-only BLAS crates, so both stay silent.

    use core::any::TypeId;
    use std::io::Write;
    use std::sync::Once;

    /// The backend-independent body of the mixed-dtype naive-matmul notice.
    const NOTICE_BODY: &str = "mixed-dtype matmul ran on the naive kernel; cast operands and output to the same supported dtype to use an accelerated path when available (this notice is printed once per backend per process)";

    /// The private gate for the BLAS backend crate compiling this source.
    static MIXED_NAIVE_MATMUL_ONCE: Once = Once::new();

    /// Whether `TA x TB -> TC` is a mixed storage triple.
    ///
    /// True when the full [`TypeId`] triple is not all the same type; C type-name equality is
    /// intentionally not used.
    fn is_mixed_dtype_triple<TA: 'static, TB: 'static, TC: 'static>() -> bool {
        !(TypeId::of::<TA>() == TypeId::of::<TB>() && TypeId::of::<TB>() == TypeId::of::<TC>())
    }

    /// The exact notice line for `backend` (a crate name such as `rstsr-openblas`), without a
    /// newline.
    fn mixed_naive_matmul_line(backend: &str) -> String {
        format!("{backend}: {NOTICE_BODY}")
    }

    /// Emit the notice through `sink` at most once for the supplied gate.
    ///
    /// Returns `true` only for the call that wrote the line; later calls return `false`. A write
    /// failure is returned as `false` and still consumes the gate, so a broken sink is not retried.
    /// Passing a fresh [`Once`] makes the gate injectable for tests; production code uses the
    /// shared module-level gate through [`warn_mixed_naive_matmul`].
    fn emit_mixed_naive_matmul_notice(once: &Once, sink: &mut dyn Write, backend: &str) -> bool {
        if once.is_completed() {
            return false;
        }
        let mut emitted = false;
        once.call_once(|| {
            let line = mixed_naive_matmul_line(backend);
            if writeln!(sink, "{line}").is_ok() {
                let _ = sink.flush();
                emitted = true;
            }
        });
        emitted
    }

    /// Print the notice to stderr at most once per process for the BLAS backend crate compiling
    /// this source.
    #[cold]
    #[inline(never)]
    fn warn_mixed_naive_matmul(backend: &str) {
        let stderr = std::io::stderr();
        let mut sink = stderr.lock();
        let _ = emit_mixed_naive_matmul_notice(&MIXED_NAIVE_MATMUL_ONCE, &mut sink, backend);
    }

    /// Notify once per process for this backend crate if `TA x TB -> TC` is mixed and the naive
    /// helper actually served the product.
    ///
    /// The caller invokes this after the naive helper returns successfully; the generic wrapper
    /// only evaluates the pure triple predicate and delegates to the non-generic once gate.
    /// `backend` is the compiling crate's label (`env!("CARGO_PKG_NAME")`).
    #[inline]
    pub(super) fn notify_mixed_naive_matmul<TA: 'static, TB: 'static, TC: 'static>(backend: &str) {
        if is_mixed_dtype_triple::<TA, TB, TC>() {
            warn_mixed_naive_matmul(backend);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use num::Complex;
        use rstsr_blas_traits::prelude_dev::{bf16, f16};
        use std::io;
        use std::sync::Barrier;

        #[test]
        fn mixed_triple_uses_type_ids() {
            assert!(!is_mixed_dtype_triple::<f32, f32, f32>());
            assert!(!is_mixed_dtype_triple::<f64, f64, f64>());
            assert!(!is_mixed_dtype_triple::<Complex<f32>, Complex<f32>, Complex<f32>>());
            assert!(!is_mixed_dtype_triple::<f16, f16, f16>());
            assert!(!is_mixed_dtype_triple::<i64, i64, i64>());
            assert!(is_mixed_dtype_triple::<f32, f64, f64>());
            assert!(is_mixed_dtype_triple::<f16, f16, f32>());
            assert!(is_mixed_dtype_triple::<bf16, bf16, f32>());
            assert!(is_mixed_dtype_triple::<Complex<f32>, Complex<f64>, Complex<f64>>());
            assert!(is_mixed_dtype_triple::<Complex<f64>, Complex<f64>, Complex<f32>>());
            assert!(is_mixed_dtype_triple::<i8, i16, i32>());
            // C type-name equality maps i64/isize to one CUDA name and u64/usize to another; the
            // predicate must still call these mixed.
            assert!(is_mixed_dtype_triple::<i64, isize, isize>());
            assert!(is_mixed_dtype_triple::<u64, usize, usize>());
        }

        #[test]
        fn notice_line_is_backend_only_and_stable() {
            let cuda = mixed_naive_matmul_line("rstsr-cuda");
            let openblas = mixed_naive_matmul_line("rstsr-openblas");
            assert_eq!(
                cuda,
                "rstsr-cuda: mixed-dtype matmul ran on the naive kernel; cast operands and output to the same \
                 supported dtype to use an accelerated path when available (this notice is printed once per backend \
                 per process)"
            );
            assert_eq!(
                openblas,
                "rstsr-openblas: mixed-dtype matmul ran on the naive kernel; cast operands and output to the same \
                 supported dtype to use an accelerated path when available (this notice is printed once per backend \
                 per process)"
            );
            for line in [&cuda, &openblas] {
                assert!(!line.contains('@'), "notice should not show an operand order: {line}");
                assert!(!line.contains(" -> "), "notice should not show a triple: {line}");
                assert!(!line.contains(" x "), "notice should not show a triple: {line}");
            }
        }

        #[test]
        fn injected_once_emits_once_per_gate() {
            let once = Once::new();
            let mut sink = Vec::new();
            assert!(emit_mixed_naive_matmul_notice(&once, &mut sink, "rstsr-cuda"));
            let line = mixed_naive_matmul_line("rstsr-cuda");
            assert_eq!(sink, format!("{line}\n").into_bytes());
            assert!(sink.ends_with(b"\n"));
            assert_eq!(sink.iter().filter(|&&b| b == b'\n').count(), 1);

            let written = sink.clone();
            assert!(!emit_mixed_naive_matmul_notice(&once, &mut sink, "rstsr-cuda"));
            assert_eq!(sink, written, "second call on the same gate writes nothing");

            let fresh = Once::new();
            let mut fresh_sink = Vec::new();
            assert!(emit_mixed_naive_matmul_notice(&fresh, &mut fresh_sink, "rstsr-openblas"));
            assert_eq!(fresh_sink, format!("{}\n", mixed_naive_matmul_line("rstsr-openblas")).into_bytes());
        }

        #[test]
        fn injected_once_is_thread_safe() {
            let once = Once::new();
            let barrier = Barrier::new(8);
            let results = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..8)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut sink = Vec::new();
                            barrier.wait();
                            let emitted = emit_mixed_naive_matmul_notice(&once, &mut sink, "rstsr-cuda");
                            (emitted, sink)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
            });
            let emitted = results.iter().filter(|(emitted, _)| *emitted).count();
            let written: Vec<&Vec<u8>> =
                results.iter().filter(|(_, sink)| !sink.is_empty()).map(|(_, sink)| sink).collect();
            assert_eq!(emitted, 1, "exactly one thread emits");
            assert_eq!(written.len(), 1, "exactly one thread writes");
            assert_eq!(written[0], &format!("{}\n", mixed_naive_matmul_line("rstsr-cuda")).into_bytes());
        }

        struct FailingWriter {
            attempts: usize,
        }

        impl Write for FailingWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                self.attempts += 1;
                Err(io::Error::other("sink failure"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        #[test]
        fn write_failure_is_not_panicking_or_retried() {
            let once = Once::new();
            let mut writer = FailingWriter { attempts: 0 };
            assert!(!emit_mixed_naive_matmul_notice(&once, &mut writer, "rstsr-cuda"));
            assert!(!emit_mixed_naive_matmul_notice(&once, &mut writer, "rstsr-cuda"));
            assert_eq!(writer.attempts, 1, "a failed write is not retried");
        }
    }
}

// code from ndarray
fn same_type<A: 'static, B: 'static>() -> bool {
    TypeId::of::<A>() == TypeId::of::<B>()
}

/// Emit the mixed-dtype naive notice if `TA x TB -> TC` is mixed and the naive helper succeeded.
fn notify_mixed_naive_after<TA: 'static, TB: 'static, TC: 'static>(result: Result<()>) -> Result<()> {
    if result.is_ok() {
        notice::notify_mixed_naive_matmul::<TA, TB, TC>(env!("CARGO_PKG_NAME"));
    }
    result
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_blas_ix2_no_conj_dispatch<TA, TB, TC>(
    c: &mut [TC],
    lc: &Layout<Ix2>,
    a: &[TA],
    la: &Layout<Ix2>,
    b: &[TB],
    lb: &Layout<Ix2>,
    alpha: TC,
    beta: TC,
    pool: Option<&ThreadPool>,
) -> Result<()>
where
    TA: Clone + Send + Sync + 'static,
    TB: Clone + Send + Sync + 'static,
    TC: Clone + Send + Sync + 'static,
    TA: Mul<TB, Output = TC>,
    TB: Mul<TA, Output = TC>,
    TC: Mul<TC, Output = TC> + Add<TC, Output = TC> + Zero + PartialEq,
{
    // check if syrk could be applicable
    let able_syrk = beta == TC::zero()
        && same_type::<TB, TC>()
        && same_type::<TA, TC>()
        && unsafe {
            let a_ptr = a.as_ptr().add(la.offset()) as *const TC;
            let b_ptr = b.as_ptr().add(lb.offset()) as *const TC;
            let equal_ptr = core::ptr::eq(a_ptr, b_ptr);
            let equal_shape = la.shape() == lb.reverse_axes().shape();
            let equal_stride = la.stride() == lb.reverse_axes().stride();
            equal_ptr && equal_shape && equal_stride
        };

    // type check and dispatch
    macro_rules! impl_gemm_dispatch {
        ($ty: ty, $fn_gemm_name: ident, $fn_syrk_name: ident) => {
            if (same_type::<TA, $ty>() && same_type::<TB, $ty>() && same_type::<TC, $ty>()) {
                let a_slice = unsafe { from_raw_parts(a.as_ptr() as *const $ty, a.len()) };
                let b_slice = unsafe { from_raw_parts(b.as_ptr() as *const $ty, b.len()) };
                let c_slice = unsafe { from_raw_parts_mut(c.as_mut_ptr() as *mut $ty, c.len()) };
                let alpha = unsafe { *(&alpha as *const TC as *const $ty) };
                let beta = unsafe { *(&beta as *const TC as *const $ty) };
                if able_syrk {
                    $fn_syrk_name(c_slice, lc, a_slice, la, alpha, pool)?;
                } else {
                    $fn_gemm_name(c_slice, lc, a_slice, la, b_slice, lb, alpha, beta, pool)?;
                }
                return Ok(());
            }
        };
    }

    impl_gemm_dispatch!(f32, gemm_blas_no_conj_f32, syrk_blas_no_conj_f32);
    impl_gemm_dispatch!(f64, gemm_blas_no_conj_f64, syrk_blas_no_conj_f64);
    impl_gemm_dispatch!(Complex<f32>, gemm_blas_no_conj_c32, syrk_blas_no_conj_c32);
    impl_gemm_dispatch!(Complex<f64>, gemm_blas_no_conj_c64, syrk_blas_no_conj_c64);

    // not able to be accelarated by blas_no_conj
    // fallback to naive implementation
    let c_slice = c;
    let a_slice = a;
    let b_slice = b;
    let result = gemm_ix2_naive_cpu_rayon(c_slice, lc, a_slice, la, b_slice, lb, alpha, beta, pool);
    notify_mixed_naive_after::<TA, TB, TC>(result)
}

#[allow(clippy::too_many_arguments)]
fn gemv_blas_ix1_no_conj_dispatch<TA, TB, TC>(
    c: &mut [TC],
    lc: &Layout<Ix1>,
    a: &[TA],
    la: &Layout<Ix2>,
    b: &[TB],
    lb: &Layout<Ix1>,
    transa: FlagTrans,
    alpha: TC,
    beta: TC,
    pool: Option<&ThreadPool>,
) -> Result<()>
where
    TA: Clone + Send + Sync + 'static,
    TB: Clone + Send + Sync + 'static,
    TC: Clone + Send + Sync + 'static,
    TA: Mul<TB, Output = TC>,
    TB: Mul<TA, Output = TC>,
    TC: Mul<TC, Output = TC> + Add<TC, Output = TC> + Zero + PartialEq,
{
    // type check and dispatch
    macro_rules! impl_gemv_dispatch {
        ($ty: ty, $fn_gemv_name: ident) => {
            if (same_type::<TA, $ty>() && same_type::<TB, $ty>() && same_type::<TC, $ty>()) {
                let a_slice = unsafe { from_raw_parts(a.as_ptr() as *const $ty, a.len()) };
                let b_slice = unsafe { from_raw_parts(b.as_ptr() as *const $ty, b.len()) };
                let c_slice = unsafe { from_raw_parts_mut(c.as_mut_ptr() as *mut $ty, c.len()) };
                let alpha = unsafe { *(&alpha as *const TC as *const $ty) };
                let beta = unsafe { *(&beta as *const TC as *const $ty) };
                return $fn_gemv_name(c_slice, lc, a_slice, la, b_slice, lb, transa, alpha, beta, pool);
            }
        };
    }

    impl_gemv_dispatch!(f32, gemv_blas_no_conj_f32);
    impl_gemv_dispatch!(f64, gemv_blas_no_conj_f64);
    impl_gemv_dispatch!(Complex<f32>, gemv_blas_no_conj_c32);
    impl_gemv_dispatch!(Complex<f64>, gemv_blas_no_conj_c64);

    // not able to be accelarated by blas_no_conj (mixed dtypes)
    // fallback to rayon naive gemm, with vector operands promoted
    let lc2 = &lc.dim_insert(1)?;
    let lb2 = &lb.dim_insert(1)?;
    let result = match transa {
        FlagTrans::N => gemm_ix2_naive_cpu_rayon(c, lc2, a, la, b, lb2, alpha, beta, pool),
        FlagTrans::T => gemm_ix2_naive_cpu_rayon(c, lc2, a, &la.reverse_axes(), b, lb2, alpha, beta, pool),
        _ => rstsr_invalid!(transa),
    };
    notify_mixed_naive_after::<TA, TB, TC>(result)
}

/// 2-D BLAS matmul: route to `gemv` when the product collapses to a vector
/// (`m == 1` or `n == 1`), otherwise to `gemm`.
#[allow(clippy::too_many_arguments)]
fn matmul_blas_ix2_no_conj_dispatch<TA, TB, TC>(
    c: &mut [TC],
    lc: &Layout<Ix2>,
    a: &[TA],
    la: &Layout<Ix2>,
    b: &[TB],
    lb: &Layout<Ix2>,
    alpha: TC,
    beta: TC,
    pool: Option<&ThreadPool>,
) -> Result<()>
where
    TA: Clone + Send + Sync + 'static,
    TB: Clone + Send + Sync + 'static,
    TC: Clone + Send + Sync + 'static,
    TA: Mul<TB, Output = TC>,
    TB: Mul<TA, Output = TC>,
    TC: Mul<TC, Output = TC> + Add<TC, Output = TC> + Zero + PartialEq,
{
    if lc.shape()[0] == 1 {
        // c row: c(0, j) = sum_k a(0, k) b(k, j) = b^T a(0, :)
        let lc = &lc.dim_eliminate(0)?;
        let la = &la.dim_eliminate(0)?;
        return gemv_blas_ix1_no_conj_dispatch(c, lc, b, lb, a, la, FlagTrans::T, alpha, beta, pool);
    } else if lc.shape()[1] == 1 {
        // c column: c(i, 0) = sum_k a(i, k) b(k, 0)
        let lc = &lc.dim_eliminate(1)?;
        let lb = &lb.dim_eliminate(1)?;
        return gemv_blas_ix1_no_conj_dispatch(c, lc, a, la, b, lb, FlagTrans::N, alpha, beta, pool);
    }
    gemm_blas_ix2_no_conj_dispatch(c, lc, a, la, b, lb, alpha, beta, pool)
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_row_major_blas<TA, TB, TC, DA, DB, DC>(
    c: &mut [TC],
    lc: &Layout<DC>,
    a: &[TA],
    la: &Layout<DA>,
    b: &[TB],
    lb: &Layout<DB>,
    alpha: TC,
    beta: TC,
    pool: Option<&ThreadPool>,
) -> Result<()>
where
    TA: Clone + Send + Sync + 'static,
    TB: Clone + Send + Sync + 'static,
    TC: Clone + Send + Sync + 'static,
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    TA: Mul<TB, Output = TC>,
    TB: Mul<TA, Output = TC>,
    TC: Mul<TC, Output = TC> + Add<TC, Output = TC> + Zero + PartialEq,
{
    // NOTE: this only works for row-major layout
    // for column-major layout, we need to transpose the input:
    // C = A * B  =>  C^T = B^T * A^T

    // quick return for empty matrix
    // in this case, we do not check the shape of a, b, c
    if lc.size() == 0 {
        return Ok(());
    }

    let nthreads = match pool {
        Some(pool) => pool.current_num_threads(),
        None => 1,
    };

    // handle special cases
    match (la.ndim(), lb.ndim(), lc.ndim()) {
        (1, 1, 0) => {
            // rule 1: vector inner dot
            let la = &la.clone().into_dim::<Ix1>().unwrap();
            let lb = &lb.clone().into_dim::<Ix1>().unwrap();
            let lc = &lc.clone().into_dim::<Ix0>().unwrap();
            let c_num = &mut c[lc.offset()];
            let result =
                with_num_threads(nthreads, || inner_dot_naive_cpu_rayon(c_num, a, la, b, lb, alpha, beta, pool));
            return notify_mixed_naive_after::<TA, TB, TC>(result);
        },
        (2, 1, 1) => {
            // rule 2a: matrix-vector
            let la = &la.clone().into_dim::<Ix2>().unwrap();
            let lb = &lb.clone().into_dim::<Ix1>().unwrap();
            let lc = &lc.clone().into_dim::<Ix1>().unwrap();
            return with_num_threads(nthreads, || {
                gemv_blas_ix1_no_conj_dispatch(c, lc, a, la, b, lb, FlagTrans::N, alpha, beta, pool)
            });
        },
        (1, 2, 1) => {
            // rule 2b: vector-matrix
            let la = &la.clone().into_dim::<Ix1>().unwrap();
            let lb = &lb.clone().into_dim::<Ix2>().unwrap();
            let lc = &lc.clone().into_dim::<Ix1>().unwrap();
            return with_num_threads(nthreads, || {
                gemv_blas_ix1_no_conj_dispatch(c, lc, b, lb, a, la, FlagTrans::T, alpha, beta, pool)
            });
        },
        (2, 2, 2) => {
            // rule 2: matrix multiplication (vector-shaped products go to gemv)
            let la = &la.clone().into_dim::<Ix2>().unwrap();
            let lb = &lb.clone().into_dim::<Ix2>().unwrap();
            let lc = &lc.clone().into_dim::<Ix2>().unwrap();
            return with_num_threads(nthreads, || {
                matmul_blas_ix2_no_conj_dispatch(c, lc, a, la, b, lb, alpha, beta, pool)
            });
        },
        _ => (),
    };

    // handle broadcasted cases
    let cfg = layout_matmul_dyn_row_major_with_lc(&la.to_dim()?, &lb.to_dim()?, &lc.to_dim()?)?;
    // rules 1 and 2 are handled above as fast paths; only the broadcasted
    // rules (3..7) reach here.
    let la_matmul = cfg.la_matmul.into_dim::<Ix2>()?;
    let lb_matmul = cfg.lb_matmul.into_dim::<Ix2>()?;
    let lc_matmul = cfg.lc_matmul.into_dim::<Ix2>()?;
    let la_rest = cfg.la_rest.unwrap();
    let lb_rest = cfg.lb_rest.unwrap();
    let lc_rest = cfg.lc_rest.unwrap();
    // now, lx_rest should have the same shape, while lx_matmul
    // should be matmulable
    // only parallel matmul when lx_rest is small (larger than
    // 2*nthreads), otherwise parallel matmul anyway
    let n_task = la_rest.size();
    let ita_rest = IterLayoutColMajor::new(&la_rest)?;
    let itb_rest = IterLayoutColMajor::new(&lb_rest)?;
    let itc_rest = IterLayoutColMajor::new(&lc_rest)?;
    // a vector-shaped inner product is memory-bound: iterate batches in the
    // main thread and let BLAS use all threads instead of spreading the
    // batches over rayon tasks with single-threaded BLAS
    let vec_inner = lc_matmul.shape()[0] == 1 || lc_matmul.shape()[1] == 1;
    if !vec_inner && n_task >= 4 * nthreads {
        // parallel outer, sequential matmul
        let c_ptr = AtomicPtr::new(c.as_mut_ptr());
        let c_len = c.len();
        let task = || {
            ita_rest.into_par_iter().zip(itb_rest).zip(itc_rest).try_for_each(
                |((ia_rest, ib_rest), ic_rest)| -> Result<()> {
                    // prepare layout
                    let mut la_m = la_matmul.clone();
                    let mut lb_m = lb_matmul.clone();
                    let mut lc_m = lc_matmul.clone();
                    unsafe {
                        la_m.set_offset(ia_rest);
                        lb_m.set_offset(ib_rest);
                        lc_m.set_offset(ic_rest);
                    }
                    // task-local slice handle for this batch, derived from the hoisted
                    // base pointer
                    let c = unsafe { from_raw_parts_mut(c_ptr.load(Ordering::Relaxed), c_len) };
                    // clone alpha and beta
                    let alpha = alpha.clone();
                    let beta = beta.clone();
                    with_num_threads(1, || {
                        matmul_blas_ix2_no_conj_dispatch(c, &lc_m, a, &la_m, b, &lb_m, alpha, beta, None)
                    })
                },
            )
        };
        match pool {
            Some(pool) => pool.install(task),
            None => task(),
        }
    } else {
        // sequential outer, parallel matmul
        with_num_threads(nthreads, || -> Result<()> {
            izip!(ita_rest, itb_rest, itc_rest).try_for_each(|(ia_rest, ib_rest, ic_rest)| {
                // prepare layout
                let mut la_m = la_matmul.clone();
                let mut lb_m = lb_matmul.clone();
                let mut lc_m = lc_matmul.clone();
                unsafe {
                    la_m.set_offset(ia_rest);
                    lb_m.set_offset(ib_rest);
                    lc_m.set_offset(ic_rest);
                }
                // clone alpha and beta
                let alpha = alpha.clone();
                let beta = beta.clone();
                matmul_blas_ix2_no_conj_dispatch(c, &lc_m, a, &la_m, b, &lb_m, alpha, beta, pool)
            })
        })
    }
}

/// Row-major driver of the fresh-output matmul: `c = alpha * (a @ b)` into
/// an uninitialized `c`.
///
/// The BLAS POD types run the existing machinery over the buffer reinterpreted
/// as initialized (`beta = 0` keeps every path write-only — the BLAS non-read
/// convention). Other dtypes use the generic write-only naive fallback.
#[allow(clippy::too_many_arguments)]
pub fn matmul_uninit_row_major_blas<TA, TB, TC, DA, DB, DC>(
    c: &mut [MaybeUninit<TC>],
    lc: &Layout<DC>,
    a: &[TA],
    la: &Layout<DA>,
    b: &[TB],
    lb: &Layout<DB>,
    alpha: TC,
    pool: Option<&ThreadPool>,
) -> Result<()>
where
    TA: Clone + Send + Sync + 'static,
    TB: Clone + Send + Sync + 'static,
    TC: Clone + Send + Sync + 'static,
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    TA: Mul<TB, Output = TC>,
    TB: Mul<TA, Output = TC>,
    TC: Mul<TC, Output = TC> + Add<TC, Output = TC> + Zero + PartialEq,
{
    // quick return for empty matrix
    // in this case, we do not check the shape of a, b, c
    if lc.size() == 0 {
        return Ok(());
    }

    // vector inner dot: the shared naive kernel scales `c` by `beta`, so use
    // the write-only kernel instead
    if let (1, 1, 0) = (la.ndim(), lb.ndim(), lc.ndim()) {
        let la = &la.clone().into_dim::<Ix1>().unwrap();
        let lb = &lb.clone().into_dim::<Ix1>().unwrap();
        let lc = &lc.clone().into_dim::<Ix0>().unwrap();
        let result = inner_dot_naive_uninit_cpu_rayon(c, lc, a, la, b, lb, alpha, pool);
        return notify_mixed_naive_after::<TA, TB, TC>(result);
    }

    // type check and dispatch
    macro_rules! impl_uninit_dispatch {
        ($ty: ty) => {
            if (same_type::<TA, $ty>() && same_type::<TB, $ty>() && same_type::<TC, $ty>()) {
                // SAFETY: `TypeId` equality above proves TA = TB = TC = $ty; the
                // reinterpreted slices have exactly the original lengths, and with
                // `beta = 0` the dispatched routines only write `c` (initializing
                // every slot) — only pointer passing happens before the call.
                let a_slice = unsafe { from_raw_parts(a.as_ptr() as *const $ty, a.len()) };
                let b_slice = unsafe { from_raw_parts(b.as_ptr() as *const $ty, b.len()) };
                let c_slice = unsafe { from_raw_parts_mut(c.as_mut_ptr() as *mut $ty, c.len()) };
                let alpha = unsafe { *(&alpha as *const TC as *const $ty) };
                let beta = <$ty as Zero>::zero();
                return matmul_row_major_blas::<$ty, $ty, $ty, DA, DB, DC>(
                    c_slice, lc, a_slice, la, b_slice, lb, alpha, beta, pool,
                );
            }
        };
    }

    impl_uninit_dispatch!(f32);
    impl_uninit_dispatch!(f64);
    impl_uninit_dispatch!(Complex<f32>);
    impl_uninit_dispatch!(Complex<f64>);

    // not able to be accelarated by blas
    // fallback to naive write-only implementation
    let result = matmul_naive_uninit_cpu_rayon(c, lc, a, la, b, lb, alpha, pool);
    notify_mixed_naive_after::<TA, TB, TC>(result)
}

#[allow(clippy::too_many_arguments)]
impl<TA, TB, TC, DA, DB, DC> DeviceMatMulAPI<TA, TB, TC, DA, DB, DC> for DeviceBLAS
where
    TA: Clone + Send + Sync + 'static,
    TB: Clone + Send + Sync + 'static,
    TC: Clone + Send + Sync + 'static,
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    TA: Mul<TB, Output = TC>,
    TB: Mul<TA, Output = TC>,
    TC: Mul<TC, Output = TC> + Add<TC, Output = TC> + Zero + PartialEq,
    Self: DeviceRawAPI<MaybeUninit<TC>, Raw = Vec<MaybeUninit<TC>>>,
{
    fn matmul(
        &self,
        c: &mut Vec<TC>,
        lc: &Layout<DC>,
        a: &Vec<TA>,
        la: &Layout<DA>,
        b: &Vec<TB>,
        lb: &Layout<DB>,
        alpha: TC,
        beta: TC,
    ) -> Result<()> {
        let default_order = self.default_order();
        let pool = self.get_current_pool();
        match default_order {
            RowMajor => matmul_row_major_blas(c, lc, a, la, b, lb, alpha, beta, pool),
            ColMajor => {
                let la = la.reverse_axes();
                let lb = lb.reverse_axes();
                let lc = lc.reverse_axes();
                matmul_row_major_blas(c, &lc, b, &lb, a, &la, alpha, beta, pool)
            },
        }
    }

    fn matmul_uninit(
        &self,
        c: &mut Vec<MaybeUninit<TC>>,
        lc: &Layout<DC>,
        a: &Vec<TA>,
        la: &Layout<DA>,
        b: &Vec<TB>,
        lb: &Layout<DB>,
        alpha: TC,
    ) -> Result<()> {
        let default_order = self.default_order();
        let pool = self.get_current_pool();
        match default_order {
            RowMajor => matmul_uninit_row_major_blas(c, lc, a, la, b, lb, alpha, pool),
            ColMajor => {
                let la = la.reverse_axes();
                let lb = lb.reverse_axes();
                let lc = lc.reverse_axes();
                matmul_uninit_row_major_blas(c, &lc, b, &lb, a, &la, alpha, pool)
            },
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use rstsr_core::prelude::rstsr_funcs::matmul_from;

    #[test]
    fn test_matmul() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 14.0, 15, &device)).into_shape([3, 5]);
        let b = linspace((0.0, 14.0, 15, &device)).into_shape([5, 3]);
        println!("{:}", &a % &b);

        let a = linspace((0.0, 14.0, 15, &device));
        let b = linspace((0.0, 14.0, 15, &device));
        println!("{:}", &a % &b);

        let a = linspace((0.0, 2.0, 3, &device));
        let b = linspace((0.0, 29.0, 30, &device)).into_shape([2, 3, 5]);
        println!("{:}", &a % &b);

        let a = linspace((0.0, 29.0, 30, &device)).into_shape([2, 3, 5]);
        let b = linspace((0.0, 4.0, 5, &device));
        println!("{:}", &a % &b);

        let a = linspace((0.0, 14.0, 15, &device)).into_shape([5, 3]);
        let b = linspace((0.0, 29.0, 30, &device)).into_shape([2, 3, 5]);
        println!("{:}", &a % &b);

        let a = linspace((0.0, 29.0, 30, &device)).into_shape([2, 3, 5]);
        let b = linspace((0.0, 14.0, 15, &device)).into_shape([5, 3]);
        println!("{:}", &a % &b);
    }

    #[test]
    #[ignore]
    fn parallel_test_full() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([8192, 8192]);
        let b = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([8192, 8192]);
        for _ in 0..10 {
            let start = std::time::Instant::now();
            let _ = &a % &b;
            println!("time: {:?}", start.elapsed());
        }
    }

    #[test]
    #[ignore]
    fn parallel_test_full_512() {
        let device = DeviceBLAS::new(1);
        let a = linspace((0.0, 1.0, 512 * 512, &device)).into_shape([512, 512]);
        let b = linspace((0.0, 1.0, 512 * 512, &device)).into_shape([512, 512]);
        for _ in 0..1000 {
            let start = std::time::Instant::now();
            let c = &a % &b;
            println!("{:?}", c.device());
            println!("time: {:?}", start.elapsed());
        }
    }

    #[test]
    #[ignore]
    fn parallel_test_par_rule7() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([256, 512, 512]);
        let b = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([256, 512, 512]);
        for i in 0..10 {
            let start = std::time::Instant::now();
            let c = &a % &b;
            println!("{:?}", c.layout());
            println!("time: {:?}", start.elapsed());
            if i == 0 {
                println!("{c:?}");
            }
        }
    }

    #[test]
    #[ignore]
    fn parallel_test_par_rule6() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([256, 512, 512]);
        let b = linspace((0.0, 1.0, 512 * 512, &device)).into_shape([512, 512]);
        for i in 0..10 {
            let start = std::time::Instant::now();
            let c = &a % &b;
            println!("{:?}", c.layout());
            println!("time: {:?}", start.elapsed());
            if i == 0 {
                println!("{c:?}");
            }
        }
    }

    #[test]
    #[ignore]
    fn parallel_test_par_rule6_fprefer() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([512, 512, 256]).into_reverse_axes();
        let b = linspace((0.0, 1.0, 512 * 512, &device)).into_shape([512, 512]);
        for i in 0..10 {
            let start = std::time::Instant::now();
            let c = &a % &b;
            println!("{:?}", c.layout());
            println!("time: {:?}", start.elapsed());
            if i == 0 {
                println!("{c:?}");
            }
        }
    }

    #[test]
    fn syrk_correctness() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 1.0, 512 * 512, &device)).into_shape([512, 512]);
        let b = linspace((0.0, 1.0, 512 * 512, &device)).into_shape([512, 512]);
        let c = &a % &a.t();
        let d = &a % &b.t();
        assert!(allclose_f64(&c, &d));

        let device = DeviceBLAS::default();
        let a = linspace((0.0, 1.0, 1024 * 1024, &device)).into_shape([4, 512, 512]);
        let b = linspace((0.0, 1.0, 1024 * 1024, &device)).into_shape([4, 512, 512]);
        let c = &a % &a.swapaxes(-1, -2);
        let d = &a % &b.swapaxes(-1, -2);
        assert!(allclose_f64(&c, &d));
    }

    #[test]
    fn test_matmul_rule7_broadcast() {
        // rule 7 with batch broadcasting: the batch (`rest`) dims of A and B
        // must broadcast against C's batch dims. Previously A/B batch layouts
        // were not broadcast, so e.g. `[1, M, K] @ [B, K, N]` panicked instead
        // of producing `[B, M, N]`.
        let device = DeviceBLAS::default();

        // A broadcasts on the batch axis: [1, M, K] @ [B, K, N] -> [B, M, N]
        let a = linspace((0.0, 14.0, 15, &device)).into_shape([1, 3, 5]);
        let b = linspace((0.0, 29.0, 30, &device)).into_shape([2, 5, 3]);
        let c = &a % &b;
        assert_eq!(c.shape(), &[2, 3, 3]);
        let a_big = a.to_broadcast(vec![2, 3, 5]);
        let c_ref = &a_big % &b;
        assert!(allclose_f64(&c, &c_ref));

        // B broadcasts on the batch axis: [B, M, K] @ [1, K, N] -> [B, M, N]
        let a = linspace((0.0, 29.0, 30, &device)).into_shape([2, 3, 5]);
        let b = linspace((0.0, 14.0, 15, &device)).into_shape([1, 5, 3]);
        let c = &a % &b;
        assert_eq!(c.shape(), &[2, 3, 3]);
        let b_big = b.to_broadcast(vec![2, 5, 3]);
        let c_ref = &a % &b_big;
        assert!(allclose_f64(&c, &c_ref));
    }

    /// `(2,1,1)`: `a @ x` goes through the BLAS-2 `gemv` arm.
    #[test]
    fn gemv_rule2a_matrix_vector() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 11.0, 12, &device)).into_shape([3, 4]);
        let x = asarray((&[1.0f64, 2.0, 3.0, 4.0][..], [4].c(), &device)).into_dim::<Ix1>();

        let y = &a % &x;
        assert_eq!(y.shape(), &[3]);
        let want = asarray((&[20.0f64, 60.0, 100.0][..], [3].c(), &device)).into_dim::<Ix1>();
        assert!(allclose_f64(&y, &want));
    }

    /// `(1,2,1)`: `x @ a` goes through the transposed `gemv` arm.
    #[test]
    fn gemv_rule2b_vector_matrix() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 11.0, 12, &device)).into_shape([3, 4]);
        let x = asarray((&[1.0f64, 2.0, 3.0][..], [3].c(), &device)).into_dim::<Ix1>();

        let y = &x % &a;
        assert_eq!(y.shape(), &[4]);
        let want = asarray((&[32.0f64, 38.0, 44.0, 50.0][..], [4].c(), &device)).into_dim::<Ix1>();
        assert!(allclose_f64(&y, &want));
    }

    /// f-prefer matrix, strided `x` and strided `y`.
    #[test]
    fn gemv_layout_variants() {
        let device = DeviceBLAS::default();
        let want = asarray((&[20.0f64, 60.0, 100.0][..], [3].c(), &device)).into_dim::<Ix1>();
        let x = asarray((&[1.0f64, 2.0, 3.0, 4.0][..], [4].c(), &device)).into_dim::<Ix1>();
        let a = linspace((0.0, 11.0, 12, &device)).into_shape([3, 4]);

        // the same 3x4 matrix stored column-major
        let a_f =
            asarray((&[0.0f64, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0][..], [3, 4].f(), &device))
                .into_dim::<Ix2>();
        assert!(a_f.f_prefer());
        assert!(allclose_f64(&(&a_f % &x), &want));

        // strided `x`: column 0 of a c-prefer [4, 2] buffer
        let base_x = asarray((&[1.0f64, 9.0, 2.0, 9.0, 3.0, 9.0, 4.0, 9.0][..], [4, 2].c(), &device)).into_dim::<Ix2>();
        let x_strided = base_x.i((.., 0));
        assert_eq!(x_strided.stride()[0], 2);
        assert!(allclose_f64(&(&a % &x_strided.into_dim::<Ix1>()), &want));

        // strided `y`: column 0 of a c-prefer [3, 2] buffer
        let mut base_y: Tensor<f64, DeviceBLAS, Ix2> = zeros_f(([3, 2].c(), &device)).unwrap().into_dim();
        matmul_from(base_y.i_mut((.., 0)).into_dim::<Ix1>(), a.view(), x.view(), 1.0, 0.0);
        assert!(allclose_f64(&base_y.i((.., 0)), &want));
        let zero = zeros_f(([3].c(), &device)).unwrap().into_dim::<Ix1>();
        assert!(allclose_f64(&base_y.i((.., 1)), &zero));
    }

    /// `beta != 0` with a strided output: the staging buffer must carry `y` in.
    #[test]
    fn gemv_beta_with_strided_output() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 11.0, 12, &device)).into_shape([3, 4]);
        let x = asarray((&[1.0f64, 2.0, 3.0, 4.0][..], [4].c(), &device)).into_dim::<Ix1>();

        // column 0 of a c-prefer [3, 2] linspace holds [1, 3, 5] at stride 2
        let mut base = linspace((1.0, 6.0, 6, &device)).into_shape([3, 2]);
        matmul_from(base.i_mut((.., 0)).into_dim::<Ix1>(), a.view(), x.view(), 1.0, 2.0);

        let want = asarray((&[22.0f64, 66.0, 110.0][..], [3].c(), &device)).into_dim::<Ix1>();
        assert!(allclose_f64(&base.i((.., 0)), &want));
    }

    /// Empty contraction: zeros for `%`, `beta * c` for `matmul_from`.
    #[test]
    fn gemv_empty_contraction() {
        let device = DeviceBLAS::default();
        let a: Tensor<f64, DeviceBLAS, Ix2> = zeros_f(([3, 0].c(), &device)).unwrap().into_dim();
        let x: Tensor<f64, DeviceBLAS, Ix1> = zeros_f(([0].c(), &device)).unwrap().into_dim();

        let y = &a % &x;
        assert_eq!(y.shape(), &[3]);
        let zero = zeros_f(([3].c(), &device)).unwrap().into_dim::<Ix1>();
        assert!(allclose_f64(&y, &zero));

        let mut c = linspace((1.0, 3.0, 3, &device)).into_shape([3]);
        matmul_from(c.view_mut(), a.view(), x.view(), 1.0, 2.0);
        let want = asarray((&[2.0f64, 4.0, 6.0][..], [3].c(), &device)).into_dim::<Ix1>();
        assert!(allclose_f64(&c, &want));
    }

    #[test]
    fn gemv_complex_matrix_vector() {
        let device = DeviceBLAS::default();
        let a_vals = [Complex::new(1.0, 1.0), Complex::new(2.0, 0.0), Complex::new(3.0, 0.0), Complex::new(4.0, -1.0)];
        let x_vals = [Complex::new(1.0, 0.0), Complex::new(0.0, 1.0)];
        let a = asarray((&a_vals[..], [2, 2].c(), &device)).into_dim::<Ix2>();
        let x = asarray((&x_vals[..], [2].c(), &device)).into_dim::<Ix1>();

        // (1+i)*1 + 2*i = 1+3i ; 3*1 + (4-i)*i = 4+4i
        let y = (&a % &x).to_vec();
        let want = [Complex::new(1.0, 3.0), Complex::new(4.0, 4.0)];
        assert!((0..2).all(|i| (y[i] - want[i]).norm() < 1e-12), "got {:?}", y);
    }

    /// Mixed-dtype BLAS calls fall back to the naive helpers: `f32 @ c32 -> c32` takes the GEMM
    /// fallback, while the fresh-output `c32 @ f32 -> c32` case (`&b % &x`) reaches the write-only
    /// uninitialized (`matmul_uninit`) fallback, not the vector-shaped GEMV arm.
    #[test]
    fn mixed_dtype_naive_fallbacks() {
        let device = DeviceBLAS::default();
        let a_vals = [1.0f32, 2.0, 3.0, 4.0];
        let b_vals =
            [Complex::new(1.0f32, 2.0), Complex::new(3.0, 4.0), Complex::new(5.0, 6.0), Complex::new(7.0, 8.0)];
        let a = asarray((&a_vals[..], [2, 2].c(), &device)).into_dim::<Ix2>();
        let b = asarray((&b_vals[..], [2, 2].c(), &device)).into_dim::<Ix2>();
        let mut c: Tensor<Complex<f32>, DeviceBLAS, Ix2> = zeros_f(([2, 2].c(), &device)).unwrap().into_dim();
        matmul_from(c.view_mut(), a.view(), b.view(), Complex::new(1.0f32, 0.0), Complex::new(0.0f32, 0.0));
        let want =
            [Complex::new(11.0f32, 14.0), Complex::new(17.0, 20.0), Complex::new(23.0, 30.0), Complex::new(37.0, 44.0)];
        let got = c.into_shape([4]).to_vec();
        assert!((0..4).all(|i| (got[i] - want[i]).norm() < 1e-6), "mixed gemm fallback: {got:?}");

        let x_vals = [1.0f32, 2.0];
        let x = asarray((&x_vals[..], [2].c(), &device)).into_dim::<Ix1>();
        let y = &b % &x;
        let want_vec = [Complex::new(7.0f32, 10.0), Complex::new(19.0, 22.0)];
        let got_vec = y.to_vec();
        assert!(
            (0..2).all(|i| (got_vec[i] - want_vec[i]).norm() < 1e-6),
            "mixed write-only uninit fallback: {got_vec:?}"
        );
    }

    /// `(2,2,2)` products with a size-1 output axis collapse to `gemv`; `k == 1`
    /// stays an outer product.
    #[test]
    fn gemv_gemm_shapes_collapse() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 11.0, 12, &device)).into_shape([3, 4]);

        let x_col = linspace((1.0, 4.0, 4, &device)).into_shape([4, 1]);
        let y_col = &a % &x_col;
        assert_eq!(y_col.shape(), &[3, 1]);
        let want_col = asarray((&[20.0f64, 60.0, 100.0][..], [3].c(), &device)).into_dim::<Ix1>();
        assert!(allclose_f64(&y_col.i((.., 0)), &want_col));

        let x_row = linspace((1.0, 3.0, 3, &device)).into_shape([1, 3]);
        let y_row = &x_row % &a;
        assert_eq!(y_row.shape(), &[1, 4]);
        let want_row = asarray((&[32.0f64, 38.0, 44.0, 50.0][..], [4].c(), &device)).into_dim::<Ix1>();
        assert!(allclose_f64(&y_row.i((0, ..)), &want_row));

        let b_col = linspace((1.0, 3.0, 3, &device)).into_shape([3, 1]);
        let dot = &x_row % &b_col;
        assert_eq!(dot.shape(), &[1, 1]);
        assert!(allclose_f64(&dot, &asarray((&[14.0f64][..], [1, 1].c(), &device)).into_dim::<Ix2>()));

        let u = linspace((1.0, 3.0, 3, &device)).into_shape([3, 1]);
        let v = linspace((1.0, 4.0, 4, &device)).into_shape([1, 4]);
        let outer = &u % &v;
        assert_eq!(outer.shape(), &[3, 4]);
        let want =
            asarray((&[1.0f64, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0, 3.0, 6.0, 9.0, 12.0][..], [3, 4].c(), &device))
                .into_dim::<Ix2>();
        assert!(allclose_f64(&outer, &want));
    }

    /// A batch far larger than `4 * nthreads` still runs in the main thread
    /// for vector-shaped products.
    #[test]
    fn gemv_batched_vector_shapes_large_batch() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 3071.0, 3072, &device)).into_shape([256, 3, 4]);
        let b = linspace((1.0, 1024.0, 1024, &device)).into_shape([256, 4, 1]);

        let c = &a % &b;
        assert_eq!(c.shape(), &[256, 3, 1]);
        for i in [0, 127, 255] {
            let c_ref = &a.i(i) % &b.i(i);
            assert!(allclose_f64(&c.i(i), &c_ref));
        }
    }

    /// Neither f- nor c-prefer matrix (broadcast rows) is copied before `gemv`.
    #[test]
    fn gemv_matrix_copy_branch() {
        let device = DeviceBLAS::default();
        let row = asarray((&[1.0f64, 2.0, 3.0, 4.0][..], [1, 4].c(), &device)).into_dim::<Ix2>();
        let a = row.to_broadcast(vec![3, 4]);
        let x = asarray((&[1.0f64, 2.0, 3.0, 4.0][..], [4].c(), &device)).into_dim::<Ix1>();

        let y = &a % &x;
        assert_eq!(y.shape(), &[3]);
        let want = asarray((&[30.0f64, 30.0, 30.0][..], [3].c(), &device)).into_dim::<Ix1>();
        assert!(allclose_f64(&y, &want));
    }

    /// Batched vector-shaped products go through the serial-over-batches path.
    #[test]
    fn gemv_batched_vector_shapes() {
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 23.0, 24, &device)).into_shape([2, 3, 4]);
        let b = linspace((1.0, 8.0, 8, &device)).into_shape([2, 4, 1]);

        let c = &a % &b;
        assert_eq!(c.shape(), &[2, 3, 1]);
        for i in 0..2 {
            let c_ref = &a.i(i) % &b.i(i);
            assert!(allclose_f64(&c.i(i), &c_ref));
        }

        // a 1-D operand broadcast over the batch still takes the gemv path
        let b1 = linspace((1.0, 4.0, 4, &device));
        let c1 = &a % &b1;
        assert_eq!(c1.shape(), &[2, 3]);
        for i in 0..2 {
            let c1_ref = &a.i(i) % &b1;
            assert!(allclose_f64(&c1.i(i), &c1_ref));
        }
    }

    #[test]
    #[ignore]
    fn syrk_efficiency() {
        use std::hint::black_box;
        let device = DeviceBLAS::default();
        let a = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([256, 512, 512]);
        let b = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([256, 512, 512]);
        for _ in 0..10 {
            let start = std::time::Instant::now();
            black_box(&a % &a.swapaxes(-1, -2));
            println!("syrk time: {:?}", start.elapsed());
            let start = std::time::Instant::now();
            black_box(&a % &b.swapaxes(-1, -2));
            println!("gemm time: {:?}", start.elapsed());
        }

        println!("---------------------");
        let a = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([8192, 8192]);
        let b = linspace((0.0, 1.0, 8192 * 8192, &device)).into_shape([8192, 8192]);
        for _ in 0..10 {
            let start = std::time::Instant::now();
            black_box(&a % &a.swapaxes(-1, -2));
            println!("syrk time: {:?}", start.elapsed());
            let start = std::time::Instant::now();
            black_box(&a % &b.swapaxes(-1, -2));
            println!("gemm time: {:?}", start.elapsed());
        }
    }
}
