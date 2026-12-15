# RSTSR HIP device

`rstsr-hip` is the HIP/ROCm backend of [RSTSR](https://github.com/RESTGroup/rstsr): device tensors,
hipBLAS/hipBLASLt matmul, hipRTC elementwise kernels, HIP streams/events, pinned host memory, the
hipSOLVER linalg entries, and optional hipTensor einsum/tensordot entries.

## Requirements

- ROCm/HIP 7.x (the shared implementation is compiled against `hiprc 0.2.0`, which requires Rust 1.88).
- `LD_LIBRARY_PATH` pointing at the ROCm libraries (for example `/opt/rocm/lib`) when the crate is
  built with the default runtime loading.
- The installed HIP toolkit and architecture are detected by `hiprc`; the generated-kernel target is
  the device's native `gfx<N>` code object (hipRTC emits `.hsaco`, never PTX).

## Usage

```rust
use rstsr::prelude::*;

let device = rt::hip::device_f(0)?;
let a = rt::arange_f((0.0, 6.0, 1.0, &device))?.into_shape([2, 3]);
let b = rt::arange_f((0.0, 6.0, 1.0, &device))?.into_shape([3, 2]);
let c = &a % &b;
rt::hip::synchronize(&device);
# Ok::<(), rstsr::Error>(())
```

For the facade, enable the `hip` feature (and optionally `hiptensor`) on `rstsr`. The runtime
environment uses the HIP-native `RSTSR_HIP_*` names and the compiled-kernel cache lives under the
`rstsr/hip` subdirectory of the XDG cache.

## Compute policies

The HIP backend reports its own library versions and availability. It has no math-mode/emulation
controls for hipSOLVER and no FP32 BF16x9 or FP64 fixed-point emulation for hipBLAS/hipBLASLt, so
`Emulated` and `Reduced` policies are refused explicitly instead of silently running plain
arithmetic. hipTensor support is optional and off by default; when the installed library and device
cannot serve a contraction (for example the `R_64F` descriptor on `gfx1201` returns
`ARCH_MISMATCH`), the entry declines with `UnImplemented` rather than falling back to the host.

See the crate documentation and `tests/README.md` for the test surface and the known expected
refusals.
