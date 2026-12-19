# RSTSR CUDA device

`rstsr-cuda` is the CUDA backend of [RSTSR](https://github.com/RESTGroup/rstsr): device tensors,
cuBLAS/cuBLASLt matmul, NVRTC elementwise kernels, CUDA streams/events, pinned host memory, and
the cuTENSOR einsum/tensordot entries.

## Requirements

- A CUDA driver and toolkit supported by `cudarc` (CUDA 12.x or 13.x for the default feature set).
- `nvcc` on `PATH`, or `CUDARC_CUDA_VERSION` set to the cudarc spelling of the target ABI
  (for example `12060` for CUDA 12.6). This is required because `cudarc`'s build script otherwise
  queries `nvcc`.
- `libcutensor.so` on the loader path for the `cutensor` feature; it is opened at first use.

## Usage

```rust
use rstsr::prelude::*;

let device = rt::cuda::device_f(0)?;
let a = rt::arange_f((0.0, 6.0, 1.0, &device))?.into_shape([2, 3]);
let b = rt::arange_f((0.0, 6.0, 1.0, &device))?.into_shape([3, 2]);
let c = &a % &b;
rt::cuda::synchronize(&device);
# Ok::<(), rstsr::Error>(())
```

For the facade, enable the `cuda` (and optionally `cutensor`) feature on `rstsr`; see the
`rstsr-cuda` crate documentation for the device API.

## Book guides

The RSTSR book has two task-oriented guides for this backend:

- [CUDA and HIP Streams, Events, and Pinned Memory](https://restgroup.github.io/rstsr/docs/fundamentals/gpu_streams_events_and_pinned_memory):
  the execution model, why `same_device` ignores the stream, event ordering, the synchronization
  scopes, and pinned transfers.
- [CUDA and HIP GEMM and Linalg Compute Policy](https://restgroup.github.io/rstsr/docs/fundamentals/gpu_compute_policy_for_gemm_and_linalg):
  how a GEMM or linalg call chooses its arithmetic, what each policy asks the vendor library for,
  and what is refused.
