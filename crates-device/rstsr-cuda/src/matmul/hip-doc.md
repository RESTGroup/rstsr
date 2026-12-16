Matrix multiplication on [`DeviceHip`](crate::DeviceHip), using the shared
tensor entries (`rt::matmul`, `matmul_from`, `matmul_with_output`, and `%`) and
the per-call policy entries of [`TensorCudaMatMulAPI`].

HIP serves the same layouts and dtype dispatch as the shared implementation,
through hipBLAS, hipBLASLt, and the generated HIP kernels. The default policy
is `Effective`. `Emulated` and `Reduced` refuse with named errors instead of
silently selecting different arithmetic; see the [crate support statement](crate)
for the policy and route matrix. HIP classic and `GemmEx` calls do not attach a
user workspace, while hipBLASLt retains its planned workspace behavior.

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
Trace and route controls use `RSTSR_HIP_LOG` and `RSTSR_HIP_GATE`.
