<div align="center">

<img src="https://github.com/RESTGroup/rstsr/raw/main/assets/logo-3-white.png" width="500px" alt="Logo of RSTSR" />

</div>

# RSTSR: An n-Dimensional Rust Tensor Toolkit

<div align="center">

| Resources | Badges |
|--|--|
| User Document | [![User Documentation](https://img.shields.io/badge/docs-github_pages-blue)](https://restgroup.github.io/rstsr/) |
| API Document | [![API Documentation](https://docs.rs/rstsr/badge.svg)](https://docs.rs/rstsr) |
| Crate | [![Crate](https://img.shields.io/crates/v/rstsr.svg)](https://crates.io/crates/rstsr) |

</div>

Welcome to RSTSR, an n-dimensional tensor toolkit library, in native rust.

This crate will be a building block for scientific computation in native Rust, similar to NumPy of Python.

For users coming from NumPy, the [NumPy-RSTSR Cheatsheet](https://docs.rs/rstsr/latest/rstsr/cheatsheet/index.html) will let you quickly be familiar with RSTSR.

## Features

- Simple syntex (looks like NumPy, and some core concepts from rust crate [ndarray](https://github.com/rust-ndarray/ndarray/)).
- % (remainder) as matrix multiplication (you can `&a % &b` to perform `a.matmul(&b)`).
- Allow different devices in framework.
    - CUDA (`rstsr/cuda`) and HIP (`rstsr/hip`) GPU backends are available;
      CUDA supports NVIDIA GPUs, and HIP supports AMD GPUs and Hygon DCUs. See
      [GPU backends](#gpu-backends).
- Support for n-dimensional tensors, broadcasting, basic slicing, reshape, and fancy (advanced) indexing; see the [Array API implementation-status page](https://docs.rs/rstsr/latest/rstsr/array_api_standard/index.html) for detailed indexing constraints.
- Fast on multi-threading CPU.
    - Matmul and linalg operations are provided by backends (such as [faer](https://github.com/sarah-quinones/faer-rs/) or [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS/)).
    - Other cases (summation, element-wise operations) are on-par or even much faster than NumPy (by fast layout iterators and [rayon](https://github.com/rayon-rs/rayon/) threading).
    - Einsum is supported by tblis plugin ([rt::tblis::einsum](https://docs.rs/rstsr/latest/rstsr/prelude/rstsr_funcs/tblis/fn.einsum.html)).
- Either row-major or column-major is supported (controled by cargo feature). Dynamic row/col-major control can also be performed by device setting.
- Near-full coverage of the [Python array API standard](https://data-apis.org/array-api/latest/) in native Rust, with only a few remaining differences, including cases that do not map naturally to Rust's language and type system. The thin Python binding [rstsr-faer-py](https://pypi.org/project/rstsr-faer-py/) is used for Array API conformance. See the [Array API implementation-status page](https://docs.rs/rstsr/latest/rstsr/array_api_standard/index.html) for details.

| Supported devices (backends) | Device type name | Crate | Cargo feature |
|--|--|--|--|
| Naive Serial CPU | `DeviceCpuSerial` | rstsr-core | (always built) |
| Faer | `DeviceFaer` | rstsr-core | `rstsr/faer` |
| OpenBLAS | `DeviceOpenBLAS` | rstsr-openblas | `rstsr/openblas` |
| oneAPI MKL | `DeviceMKL` | rstsr-mkl | `rstsr/mkl` |
| BLIS/FLAME | `DeviceBLIS` | rstsr-blis | `rstsr/blis` |
| AOCL | `DeviceAOCL` | rstsr-aocl | `rstsr/aocl` |
| KML | `DeviceKML` | rstsr-kml | `rstsr/kml` |
| Apple Accelerate | `DeviceAccelerate` | rstsr-accelerate | `rstsr/accelerate` |
| CUDA (NVIDIA GPU) | `DeviceCuda` | rstsr-cuda | `rstsr/cuda` |
| HIP (AMD GPU / Hygon DCU) | `DeviceHip` | rstsr-hip | `rstsr/hip` |

> The CUDA toolkit version follows `nvcc` when the default features are on; pin
> it with `rstsr/cuda-XXXXX` (for example `rstsr/cuda-12060`) or
> `CUDARC_CUDA_VERSION`. With `default-features = false`, choose one of
> `cuda-XXXXX` or `cuda-version-from-build-system` explicitly.

## GPU backends

CUDA and HIP are available as optional GPU backends:

- **CUDA** (`rstsr/cuda`, optional `rstsr/cutensor`): `rstsr-cuda` supports
  NVIDIA GPUs and provides `DeviceCuda` and the `rt::cuda` API: cuBLAS/cuBLASLt
  matmul, NVRTC elementwise kernels, CUDA streams/events, pinned host memory,
  cuSOLVER linalg and optional cuTENSOR contractions. It needs a CUDA
  driver/toolkit supported by `cudarc` (CUDA 12.x or 13.x) and `nvcc`, or
  `CUDARC_CUDA_VERSION` set to the target ABI. See
  [`crates-device/rstsr-cuda`](https://github.com/RESTGroup/rstsr/tree/main/crates-device/rstsr-cuda).
- **HIP** (`rstsr/hip`, optional `rstsr/hiptensor`): `rstsr-hip` supports AMD
  GPUs through ROCm and Hygon DCUs through DTK, and provides `DeviceHip` and the
  `rt::hip` API: hipBLAS/hipBLASLt matmul, hipRTC elementwise, reduction and
  cumulative-scan kernels, HIP streams/events, pinned host memory, hipSOLVER
  linalg and optional hipTensor contractions. It shares the `rstsr-cuda`
  implementation through `hiprc 0.3.0` and requires Rust 1.88 (the rest of the
  workspace stays at 1.82); running needs the HIP runtime libraries on the
  loader path. Both `rstsr` and `rstsr-hip` expose one `rocm-*` / `dtk-*` ABI
  pin feature per hiprc node; enable at most one, or let hiprc detect it. A DTK
  build still needs the DTK loader environment, and `hiptensor` is unavailable
  on DTK. See
  [`crates-device/rstsr-hip`](https://github.com/RESTGroup/rstsr/tree/main/crates-device/rstsr-hip)
  and its
  [support statement](https://github.com/RESTGroup/rstsr/blob/main/crates-device/rstsr-hip/support.md).

The `cuda` and `hip` features can be enabled together; their device types live
in separate namespaces (`rt::cuda::*` and `rt::hip::*`). Unsupported HIP compute
policies and routines refuse with named errors rather than falling back to the
host; the support statement lists them.

## Illustrative Example

To start with, you may try to run the following code:

```rust
use rstsr::prelude::*;

// 3x2 matrix with c-contiguous memory layout
let a = rt::asarray((vec![6., 2., 7., 4., 8., 5.], [3, 2].c()));

// 2x4x3 matrix by arange and reshaping
let b = rt::arange(24.);
let b = b.reshape((-1, 4, 3));
// in one line, you can also
// let b = rt::arange(24.).into_shape((-1, 4, 3));

// broadcasted matrix multiplication
let c = &b % &a;

// print the result
println!("{:6.1}", c);
// output:
// [[[   23.0   14.0]
//   [   86.0   47.0]
//   [  149.0   80.0]
//   [  212.0  113.0]]
//
//  [[  275.0  146.0]
//   [  338.0  179.0]
//   [  401.0  212.0]
//   [  464.0  245.0]]]

// print layout of the result
println!("{:?}", c.layout());
// output:
// 3-Dim (dyn), contiguous: Cc
// shape: [2, 4, 2], stride: [8, 2, 1], offset: 0
```

## Short FAQs

> **Why RSTSR? There seems many numeric and machine-learning libraries in rust already.**

We need a numeric library that supports
- a data structure that supports arbitary types (including complex, half, and arbitary-precision)
- a framework that supports different backends
- fast, at least efficient on server CPU
- supports parallel by threading (specifically rayon)
- large dynamic dimension tensor and its reshape, broadcasting, slicing
- functionality and devices can be extended by crates implementation

And further more,
- looks like, and writes like NumPy
- the framework may not overwhelm chemist scientists

Many crates in native rust done well in some aspects but not all.

This crate gets inspire from [NumPy](https://github.com/data-apis/array-api/), [Array API standard](https://github.com/data-apis/array-api/), [ndarray](https://github.com/rust-ndarray/ndarray/), [candle](https://github.com/huggingface/candle), [Burn](https://github.com/tracel-ai/burn).

> **What is supposed to be supported in near future?**

- Plugins: FFT, HDF5 (the plugins that exist today are `rstsr-tblis` for einsum and `rstsr-cpu-dlpack` for DLPack interop)
- `rstsr-sci-traits`: Optimization, ODE, special functions (today: distance and integration)
- Batched operations and backend-specific optimizations.

> **What's RSTSR meaning?**

RSTSR either refers to
- its relationship with [REST](https://gitee.com/restgroup/rest): **R**EST (rust-based electronic structure toolkit) **S**ubproject for **T**en**s**o**r** support, or
- the functionality itself: an *n*-dimensional **R**u**s**t **T**en**s**o**r** toolkit.

This crate was originally trying to developed a more dev-friendly experience for chemist programmer from numpy/scipy/pytorch. However, scientists and engineers from any discipline are welcomed to try this tensor toolkit.

> **Is there an illustrative project for using RSTSR in real-world project?**

We have applied RSTSR in [REST](https://gitee.com/restgroup/rest), a quantum chemistry program, to achieve state-of-the-art performance on high precision thermochemistry and spectrum simulation.

We refer a project that developed before rstsr v0.1: [showcase of RI-CCSD](https://github.com/ajz34/showcase_rust_riccsd).
File [riccsd.rs](https://github.com/ajz34/showcase_rust_riccsd/blob/master/src/riccsd.rs) is a demonstration of code style to use RSTSR.

> 如果您能阅读简体中文，[REST Workshop：Rust 计算化学程序开发演示](https://github.com/RESTGroup/showcase-workshop-rstsr-ricc) 是更加完整的实战项目。它表明 RSTSR 在开发电子结构程序时，兼备开发效率与运行效率。该项目也可以作为 RSTSR 的代码风格展示。

> **What features will not be implemented?**

We do not support autodiff and lazy-evaluation in far future. In this mean time, we are not very concern on machine-learning applications, but focus more on traditional scientific computing, especially applications in electronic structure.

## Acknowledge

This is a subproject of [REST](https://gitee.com/restgroup/rest), a rust-based electronic structure toolkit. REST is supported by
- NSFC (National Natural Science Foundation of China): 22125301, 22393911, 22393912, 22321003, 22233002;
- Innovation Program for Quantum Science and Technology: 2021ZD0303305;
- robotic AI-Scientist platform of Chinese Academy of Science.

Additionally, RSTSR is also funded by
- NSFC (National Natural Science Foundation of China): 22503020.

## Miscellaneous

Current MSRV (minimal supported rust version) is
- 1.88.0: with the HIP backend (`rstsr/hip`, `rstsr/hiptensor`) or with `rstsr-cpu-dlpack`;
- 1.84.1: with crate faer built;
- 1.82.0: other cases (due to crate `half` and rust language usage of `unsafe extern "C"`).

You are welcomed to raise problems or suggestions in github repo issues or discussions.

## For AI Code Agents

Shared coding-agent instructions (instructions entry, skills, rules, ADRs) live in [`rstsr-agents/`](rstsr-agents/) in this repository and are consumed through symlinks (`.claude`, `.agents`, `CLAUDE.md`, `AGENTS.md`). The directory was formerly the standalone [RESTGroup/rstsr-agents](https://github.com/RESTGroup/rstsr-agents) repository; its history was imported with `git subtree` and the old repository is archived. Local agent state and per-developer configurations are gitignored (the `*.local` convention); setup is documented in [`rstsr-agents/README.md`](rstsr-agents/README.md).

The symlinks are not git-tracked. From this checkout, run `rstsr-agents/skills/agent-setup/scripts/link.sh` (the `agent-setup` skill). From `book/`, run `../rstsr-agents/skills/agent-setup/scripts/link.sh`; from a sibling repository (e.g. `rstsr-ffi`), the target is `../rstsr/rstsr-agents`, so that checkout needs `rstsr` beside it. The script auto-detects these layouts; standalone checkouts are covered by the same README.
