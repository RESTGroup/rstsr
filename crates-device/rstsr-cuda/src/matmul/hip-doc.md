Matrix multiplication on [`DeviceHip`](crate::DeviceHip), using the shared
tensor entries (`rt::matmul`, `matmul_from`, `matmul_with_output`, and `%`) and
the per-call policy entries of [`TensorCudaMatMulAPI`].

HIP serves the same layouts and dtype dispatch as the shared implementation,
through hipBLAS, hipBLASLt, and the generated HIP kernels. The default policy
is `Effective`. `Emulated` and `Reduced` refuse with named errors instead of
silently selecting different arithmetic; see the [crate support statement](crate)
for the policy and route matrix. HIP classic and `GemmEx` calls do not attach a
user workspace, while hipBLASLt retains its planned workspace behavior.

A mixed-dtype product that actually completes on the naive kernel prints the
shared one-time stderr notice with the label `rstsr-hip`. The notice is
unconditional and independent of `RSTSR_HIP_LOG` and `RSTSR_HIP_GATE`; its
once-per-process gate is shared with CUDA and the BLAS backends, so the first
backend in the process to run a mixed naive product prints its own label and
later backends and calls stay silent. Resolution queries, empty outputs and
errors do not print it. The shared implementation's matmul page describes the
predicate and coverage; the exact line is
`rstsr-hip: mixed-dtype matmul ran on the naive kernel; cast operands and output to the same supported dtype to use an accelerated path when available (this notice is printed once per process)`.

```rust
use rstsr::prelude::*;
use rstsr::hip::prelude::*;

if !std::panic::catch_unwind(hip::is_available).unwrap_or(false) { return; }
let device = DeviceHip::new(0);
let a = rt::tensor_from_nested!([[1.0, 2.0], [3.0, 4.0]], &device);
let b = rt::tensor_from_nested!([[1.0, 0.0], [1.0, 1.0]], &device);
let c = &a % &b;
# assert_eq!(format!("{c}"), "[[ 3 2]\n [ 7 4]]");
```

Kernel compilation uses `RSTSR_HIP_ARCH`, `RSTSR_HIP_INCLUDE`, and
`RSTSR_HIP_STRICT_FP`; generated code objects are cached under `rstsr/hip`.
Trace and route controls use `RSTSR_HIP_LOG` and `RSTSR_HIP_GATE`; the
mixed-dtype naive notice is separate and unconditional, and with tracing on the
per-attempt trace lines print before the one-time notice.
