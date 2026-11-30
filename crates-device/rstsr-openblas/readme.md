# RSTSR OpenBLAS device

This crate enables OpenBLAS device.

For more information of OpenBLAS and its usage, we refer to [document of rstsr-openblas-ffi](https://docs.rs/rstsr-openblas-ffi/).

## Usage

```rust
use rstsr_core::prelude::*;
use rstsr_openblas::DeviceOpenBLAS;

// specify the number of threads of 16
let device = DeviceOpenBLAS::new(16);
// if you want to use the default number of threads, use the following line
// let device = DeviceOpenBLAS::default();

let a = rt::linspace((0.0, 1.0, 1048576, &device)).into_shape([16, 256, 256]);
let b = rt::linspace((1.0, 2.0, 1048576, &device)).into_shape([16, 256, 256]);

// by optimized BLAS, the following operation is very fast
let c = &a % &b;

// mean of all elements is also performed in parallel
let c_mean = c.mean_all();

println!("{:?}", c_mean);
assert!((c_mean - 213.2503660477036) < 1e-6);
```

## Important Notes

- We do not provide automatic linkage:
  - Please add `-l openblas` in `RUSTFLAGS`, or `cargo:rustc-link-lib=openblas` in build.rs, or something similar, to your project.
    We do not use external FFI crates `blas` or `blas-sys`, and do not automatically search OpenBLAS library for linking.
  - The `openmp` feature is a default feature (since 0.8.0), so an OpenMP runtime must also be linked: `gomp` on Linux (GNU toolchain), `omp` on macOS (LLVM), `vcomp` on Windows (MSVC).
    Please add `-l gomp` or `-l omp` in `RUSTFLAGS`, or `cargo:rustc-link-lib=gomp` or `cargo:rustc-link-lib=omp` in build.rs, or something similar, to your project.
    We do not use external FFI crate `openmp-sys`, and do not automatically search for OpenMP library for linking.

- Why `openmp` by default, and what it costs you:
  - In our testing, OpenBLAS compiled with OpenMP is generally more efficient than the pthread build, and OpenBLAS binaries built either way are common in the wild; with `openmp` enabled the crate handles both at runtime.
  - The feature is **compatible with a pthread-built OpenBLAS**: the runtime reports `OPENBLAS_THREAD` and the pthread API (`openblas_set_num_threads`) is used; the linked OpenMP runtime simply stays unused.
  - The only cost is the link requirement above. If you do not want it, disable default features and re-enable what you need:

    ```toml
    rstsr-openblas = { version = "0.8", default-features = false, features = ["linalg"] }
    ```

    Note that cargo feature unification is graph-global: if any other crate in your build enables `rstsr-openblas` default features, `openmp` is on for the whole build, and your opt-out alone will not remove the link requirement.
  - With `openmp` (and `dynamic_loading`) disabled, an OpenMP-built OpenBLAS makes the threading API panic with migration guidance. If you cannot link an OpenMP runtime at all, either use a pthread-built OpenBLAS, or enable `dynamic_loading` and resolve everything at runtime.

- Compatibility matrix (verified against OpenBLAS 0.3.34 built both ways, Linux/GNU toolchain):

| OpenBLAS build | `openmp` feature | OpenMP runtime linked | result |
| --- | --- | --- | --- |
| OpenMP | on (default) | yes | works; threading via `omp_*` |
| OpenMP | on | no | link error (`omp_*` undefined; OpenBLAS's own dependency on libgomp does not resolve them for you) |
| OpenMP | off | no | links; threading API panics with guidance |
| pthread | on (default) | yes | works; threading via `openblas_*`, OpenMP runtime unused |
| pthread | on | no | link error (`omp_*` undefined) |
| pthread | off | no | works; no OpenMP runtime needed |

- Thread-count control, and OpenBLAS >= 0.3.34:
  - The OpenMP build is controlled per thread through the OpenMP ICV (`omp_set_num_threads`), so nested rayon pools can each size their own BLAS calls. The pthread build only offers the process-global `openblas_set_num_threads`.
  - Since 0.3.34, `openblas_set_num_threads*` pins the thread count process-wide: OpenBLAS then ignores the ICV
    ([upstream #5806](https://github.com/OpenMathLib/OpenBLAS/issues/5806)), and a call made from a thread whose ICV is
    narrower than the pin spins forever in its GEMM threads instead of returning.
  - Do not mix the two: set a process default with `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`, and size individual calls
    through this crate's `with_blas_num_threads`; do not call `openblas_set_num_threads` in the same process. If a pin is
    detected, `set_num_threads`/`with_blas_num_threads` keep the team at the pinned width and print a one-time warning
    rather than deadlocking.
  - Pin detection reads OpenBLAS's flag symbol by name (it is not in the public headers): from the global scope when
    linked, from the loaded library under `dynamic_loading`. Older releases and pthread builds have no pin; a statically
    linked OpenBLAS does not export the flag, so a pin there goes undetected. The guard is best-effort either way: it only
    covers calls that pass through this crate's `set_num_threads` after the pin, so a call made from a thread whose OpenMP
    setting is already narrower than the pin (for example `OMP_NUM_THREADS=4` plus a later `openblas_set_num_threads(16)`,
    or any linalg call not routed through `with_blas_num_threads`) still hangs.
