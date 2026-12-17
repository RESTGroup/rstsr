//! One-time stderr notice for mixed-dtype matmul that ran on the naive kernel.
//!
//! CUDA, HIP and the six BLAS backends all depend on this crate, so the gate lives here: a
//! literal once-per-process notice shared by every linked backend. The first backend that runs a
//! mixed-dtype product on its naive kernel prints its own crate name (`rstsr-cuda`, `rstsr-hip`,
//! `rstsr-openblas`, ...); later backends and later calls stay silent. As usual for a process-wide
//! static, multiple linked copies of this crate (for example separate dylibs or versions) each
//! carry their own gate.
//!
//! The predicate is [`TypeId`] inequality over the full storage triple, not C
//! type-name equality: `i64` and `isize` share one CUDA C name but are different dtypes here.
//! Emission is tied to the actual successful naive route, never to a static "no accelerated plan"
//! classification; resolution queries, empty outputs, invalid triples and errors stay silent.
//! Same-dtype naive routes (for example a layout fallback or an integer product) do not warn.
//!
//! The message is backend-only and deliberately omits the dtype triple, shape and operand order:
//! a ColMajor or vector-shaped BLAS product can swap operands before the naive helper runs, and
//! the one-time line cannot identify later calls anyway. It is unconditional and independent of
//! route tracing. CPU serial/Faer devices do not call this helper, and bare-metal `no_std` builds
//! exclude this std-only crate, so both stay silent. This module is additive public API and is not
//! re-exported from the prelude.

use core::any::TypeId;
use std::io::Write;
use std::sync::Once;

/// The backend-independent body of the mixed-dtype naive-matmul notice.
const NOTICE_BODY: &str = "mixed-dtype matmul ran on the naive kernel; cast operands and output to the same supported dtype to use an accelerated path when available (this notice is printed once per process)";

/// The one gate shared by every backend linked against this crate.
static MIXED_NAIVE_MATMUL_ONCE: Once = Once::new();

/// Whether `TA x TB -> TC` is a mixed storage triple.
///
/// True when the full [`TypeId`] triple is not all the same type; C type-name
/// equality is intentionally not used.
pub fn is_mixed_dtype_triple<TA: 'static, TB: 'static, TC: 'static>() -> bool {
    !(TypeId::of::<TA>() == TypeId::of::<TB>() && TypeId::of::<TB>() == TypeId::of::<TC>())
}

/// The exact notice line for `backend` (a crate name such as `rstsr-cuda`), without a newline.
pub fn mixed_naive_matmul_line(backend: &str) -> String {
    format!("{backend}: {NOTICE_BODY}")
}

/// Emit the notice through `sink` at most once for the supplied gate.
///
/// Returns `true` only for the call that wrote the line; later calls return `false`. A write
/// failure is returned as `false` and still consumes the gate, so a broken sink is not retried.
/// Passing a fresh [`Once`] makes the gate injectable for tests; production code uses the shared
/// module-level gate through [`warn_mixed_naive_matmul`].
pub fn emit_mixed_naive_matmul_notice(once: &Once, sink: &mut dyn Write, backend: &str) -> bool {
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

/// Print the notice to stderr at most once per process.
///
/// This non-generic wrapper owns the single [`Once`] gate; backends call it through
/// [`notify_mixed_naive_matmul`] or after their naive kernel returns successfully.
#[cold]
#[inline(never)]
pub fn warn_mixed_naive_matmul(backend: &str) {
    let stderr = std::io::stderr();
    let mut sink = stderr.lock();
    let _ = emit_mixed_naive_matmul_notice(&MIXED_NAIVE_MATMUL_ONCE, &mut sink, backend);
}

/// Notify once per process if `TA x TB -> TC` is mixed and the naive kernel actually served the
/// product.
///
/// The caller invokes this after the naive route succeeds; the generic wrapper only evaluates the
/// pure triple predicate and delegates to the non-generic once gate. `backend` is the compiling
/// crate's label (`env!("CARGO_PKG_NAME")`).
#[inline]
pub fn notify_mixed_naive_matmul<TA: 'static, TB: 'static, TC: 'static>(backend: &str) {
    if is_mixed_dtype_triple::<TA, TB, TC>() {
        warn_mixed_naive_matmul(backend);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num::Complex;
    use std::io;
    use std::sync::Barrier;

    #[test]
    fn mixed_triple_uses_type_ids() {
        assert!(!is_mixed_dtype_triple::<f32, f32, f32>());
        assert!(!is_mixed_dtype_triple::<f64, f64, f64>());
        assert!(!is_mixed_dtype_triple::<Complex<f32>, Complex<f32>, Complex<f32>>());
        assert!(!is_mixed_dtype_triple::<half::f16, half::f16, half::f16>());
        assert!(!is_mixed_dtype_triple::<i64, i64, i64>());
        assert!(is_mixed_dtype_triple::<f32, f64, f64>());
        assert!(is_mixed_dtype_triple::<half::f16, half::f16, f32>());
        assert!(is_mixed_dtype_triple::<half::bf16, half::bf16, f32>());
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
            "rstsr-cuda: mixed-dtype matmul ran on the naive kernel; cast operands and output to the same supported \
             dtype to use an accelerated path when available (this notice is printed once per process)"
        );
        assert_eq!(
            openblas,
            "rstsr-openblas: mixed-dtype matmul ran on the naive kernel; cast operands and output to the same \
             supported dtype to use an accelerated path when available (this notice is printed once per process)"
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
