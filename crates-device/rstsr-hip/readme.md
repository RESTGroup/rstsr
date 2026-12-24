# RSTSR HIP device

`rstsr-hip` is the HIP/ROCm backend of [RSTSR](https://github.com/RESTGroup/rstsr): device tensors,
hipBLAS/hipBLASLt matmul, hipRTC elementwise, reduction and cumulative-scan kernels, HIP
streams/events, pinned host memory, the hipSOLVER linalg entries (including standard
`eig`/`eigvals`), and optional hipTensor einsum/tensordot entries. It shares one physical
implementation with `rstsr-cuda` (see [ADR-0018][adr-0018]), with HIP-specific routes and the
documented capability refusals.

## Requirements

- **Rust 1.88** for this crate (and for any `rstsr` build that enables the `hip`/`hiptensor`
  features): `hiprc 0.3.0` requires it. The rest of the RSTSR workspace stays at 1.82.
- `hiprc` is pinned to **exactly 0.3.0**; its `import_as_cuda` layer targets the cudarc 0.19.10
  ABI. The HIP ABI must map onto one of its supported ROCm/DTK nodes; building needs no HIP
  toolkit at all (see below), running needs the HIP runtime
  libraries on the loader path (typically `/opt/rocm/lib`).
- The crate and the facade expose one forwarding feature per hiprc ABI node (`rocm-*` /
  `dtk-*`). Enable at most one across the build graph; with none, hiprc detects the installed
  toolkit. The node selects the bindings, not the runtime libraries, so a DTK build still needs
  the DTK loader environment (or `HIPRC_DTK_LIB_PATH`).
- The generated-kernel target is the device's native `gfx<N>` code object (hipRTC emits `.hsaco`,
  never PTX); the cache lives under `<XDG cache>/rstsr/hip/`.

The tested configurations are two AMD Radeon RX 9070 GPUs (`gfx1201`) on ROCm core 10.2 / HIP
7.17 and a Hygon DCU (`gfx936`) on DTK 26.04-rc4; other hardware and toolkit releases are covered
only by hiprc's ABI compatibility and are not validated. The authoritative support statement —
versions, features, environment variables, policies, and every current refusal — is
[`support.md`](support.md).

**Run every HIP test with `--test-threads=1`, on every host** — all device-crate tests, CPU
BLAS included, are single-threaded. Pass the flag to `--lib`, `--doc`, filtered tests, release
builds, CI commands and the shared/hardware entries; parallel test threads oversubscribe/race CPU
BLAS pools and can deadlock HIP device initialization. See [`tests/README.md`](tests/README.md)
for targets and commands.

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

For the facade, enable the `hip` feature (and optionally `hiptensor`) on `rstsr`. Pin one
`rocm-*` / `dtk-*` ABI node for a deterministic build; a DTK node and `hiptensor` cannot be
combined. `hip` and `cuda` may be enabled together: the device types are distinct nominal
types in distinct namespaces (`rt::hip::*` vs `rt::cuda::*`). The runtime environment uses the
HIP-native `RSTSR_HIP_*` names (`RSTSR_HIP_LOG`, `RSTSR_HIP_GATE`, `RSTSR_HIP_CACHE*`).

## Building without a HIP toolkit

Compilation does not need ROCm installed: the `docs` feature pins the hiprc ABI node
(`rocm-07140`) so the build is deterministic on toolkit-less machines (CI, docs.rs).
An explicit `rocm-*` / `dtk-*` node feature works the same way:

```bash
cargo check -p rstsr-hip --features docs
cargo check -p rstsr-hip --features dtk-26040
```

## Compute policies

The HIP backend reports its own library versions and availability. The default compute policy is
`Effective`. `Emulated` and `Reduced` are refused with named errors where the HIP libraries
expose no matching math-mode/emulation controls — plain arithmetic is never silently run in
place of a requested policy — and hipSOLVER accepts `Effective` only. hipTensor support is
optional and off by default; availability is decided by a cached per-ordinal contraction-plan
probe, and unsupported contractions decline with `UnImplemented` before any real work, with no
host fallback.

See [`support.md`](support.md) for the full policy behavior, the supported linalg surface, the
current refusals (f64/c32/c64 solve-with-RHS, complex Hermitian `ldl`, and left/both-sided or
generalized standard `eig`/`eigvals`), and [`tests/README.md`](tests/README.md) for the test
surface and expected refusals.

## Book guides

The RSTSR book has two task-oriented guides for this backend:

- [CUDA and HIP Streams, Events, and Pinned Memory](https://restgroup.github.io/rstsr/docs/fundamentals/gpu_streams_events_and_pinned_memory):
  the execution model, why `same_device` ignores the stream, event ordering, the synchronization
  scopes, and pinned transfers.
- [CUDA and HIP GEMM and Linalg Compute Policy](https://restgroup.github.io/rstsr/docs/fundamentals/gpu_compute_policy_for_gemm_and_linalg):
  how a GEMM or linalg call chooses its arithmetic, what each policy asks the vendor library for,
  and what is refused.

[adr-0018]: https://github.com/RESTGroup/rstsr/blob/main/rstsr-agents/adr/adr-0018-cuda-hip-shared-source.md
