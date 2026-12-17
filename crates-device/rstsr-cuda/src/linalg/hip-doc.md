Linear algebra on [`DeviceHip`](crate::DeviceHip), with hipBLAS/hipBLASLt BLAS-3
operations and the hipSOLVER builders under `lapack_solve`, `lapack_eigh`,
`lapack_eig`, `lapack_qr`, and `lapack_svd`.

The builders retain the shared device-info and poison protocol. Set the device
`linalg_check_info` flag when a call should synchronously return an error;
otherwise inspect [`poisoned_f`]. hipSOLVER accepts `Effective` only. Complex
Hermitian eigensolvers canonicalize the diagonal's ignored imaginary part
before the vendor call.

The [crate support statement](crate) is authoritative for unsupported routines:
HIP refuses f64/c32/c64 symmetric solves with right-hand sides, complex
Hermitian LDL, left/both-sided and generalized standard `eig`/`eigvals`
requests, and non-finite factorization operands before unsafe vendor calls.
These are explicit capability or safety refusals, not silent CPU fallbacks.
Standard `eig`/`eigvals` use `hipsolverDnXgeev` when the loaded hipSOLVER
exports it; hipSOLVER leaves a mutable input intact, so callers must still
treat it as scratch.

`lstsq` is the shared **normal-range composite** route from the CUDA linalg
tree (thin `GESVD` + device matmul, no vendor `GELSD` builder or driver). The
normal-range contract, the clamped cutoff/rank rule, the guarded `S` path and
the in-place/ownership behavior are in the CUDA linalg docs; on HIP the
`GESVD` seam uses hipSOLVER's typed `?gesvd` entries, and hipSOLVER accepts
`Effective` compute rules only. The shared development cells cover the
normal-range, ownership, nonfinite and `rcond` contracts on both entries; the
HIP-owned policy test covers default f32/f64, GESVD rule-gate refusals
(`Reduced`, `Emulated`, `Performant`, `Pedantic`) and `Effective` rescue. The
shared nonfinite-`A` cell was measured on the tested gfx1201 / HIP 7.17.26434
configuration: all 20 cases take the GESVD `info > 0` path (`guard=0`,
`info=20`), including the eight 2x2 matrix and vector cases that measured CUDA
toolkits route through the invalid-`S` guard (`guard=8`, `info=12`); default
HIP calls record `Lapack GESVD` poison and `linalg_check_info` raises the
info-style error for every case. Exact per-case HIP `info` values are
toolkit-dependent and not pinned. The deterministic no-rollback partial-failure
and policy allocation-witness cells remain CUDA-only because hipSOLVER is
`Effective`-only, so no HIP no-rollback runtime claim is made.

```rust
use rstsr::prelude::*;
use rstsr::hip::prelude::*;

if !std::panic::catch_unwind(hip::is_available).unwrap_or(false) { return; }
let device = DeviceHip::new(0);
let a = rt::asarray((vec![4.0, 0.0, 0.0, 9.0], [2, 2].c(), &device)).into_dim::<Ix2>();
let l = rt::linalg::cho_factor_f(a.view()).unwrap();
# assert_eq!(format!("{}", l.c), "[[ 2 0]\n [ 0 3]]");
assert!(hip::linalg::poisoned_f(&device).unwrap().is_none());
```
