Matrix multiplication on [`DeviceCuda`](crate::device::DeviceCuda): `c = alpha * (a @ b) + beta * c`
for the tensor-level entries of `rstsr-core` ([`rt::matmul`], [`rt::matmul_from`],
[`rt::matmul_with_output`], their methods on the tensors and the `%` operator), plus the entries
that name a compute policy per call ([`TensorCudaMatMulAPI`]).

Every product runs through a **chain of drivers**: cuBLASLt, `cublasGemmEx`, the classic cuBLAS
entries, a tiled SIMT kernel and a naive kernel, tried in that order until one takes the problem.
One call therefore serves `f32`/`f64`/complex/half products on the tensor cores, integers and
mixed dtypes on the kernels, and whatever layout cuBLAS cannot express on the kernels that can.
Which routine ran is one flag away ([`CudaRuntimeFlags::trace_matmul`]), and which routines are
allowed is another ([`CudaRuntimeFlags::matmul_drivers`]). A mixed-dtype product that actually
runs on the naive kernel also prints a per-backend one-time, backend-only stderr notice (see
[Mixed-dtype naive notice](#mixed-dtype-naive-notice)); route tracing remains the opt-in
per-attempt record.

The page opens with the entries most programs need, then describes the chain and the type triples
it serves, how to choose the routine and the compute policy, how to overlap uploads with products on
streams, the layouts, the resources the drivers keep, and the numerics.

# Quick start

The entry points are the ones every rstsr device implements, so a program moves between the CPU
devices and `DeviceCuda` by changing the device its tensors live on. Two things differ, both
consequences of the device being asynchronous: a call returns as soon as the product is enqueued,
and the host waits only where it reads a result back (`Display`, `to_scalar`, `to_device` to a CPU
device, [`synchronize`](crate::sync::CudaSyncAPI::synchronize)). The examples below skip on a
machine without a CUDA device, on which [`DeviceCuda::new`](crate::device::DeviceCuda::new)
panics; `is_available` already catches the loader panic of a missing `libcuda`
(`registry::device_count`), so the `catch_unwind` around it in the examples is only a guard.

## A plain product

```rust
use rstsr::prelude::*;
use rstsr::cuda::prelude::*;

// skip without a CUDA device (`is_available` panics when `libcuda` is missing, hence the catch)
if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) {
    return;
}
let device = DeviceCuda::new(0);
let a = rt::tensor_from_nested!([[1.0, 2.0], [3.0, 4.0]], &device);
let b = rt::tensor_from_nested!([[1.0, 0.0], [1.0, 1.0]], &device);
let c = rt::matmul(&a, &b); // also `a.matmul(&b)` and `&a % &b`
println!("{c}"); // `Display` gathers the printed elements; the host waits here
// [[ 3 2]
//  [ 7 4]]
# assert_eq!(format!("{c}"), "[[ 3 2]\n [ 7 4]]");
```

The shape rules are those of [`rt::matmul`] on every device: the last two axes of each operand are
the matrix axes (the first two under column-major, see [Layouts and the default order](#layouts-and-the-default-order)),
leading axes broadcast, and a 1-D operand is promoted to a matrix and dropped again, so `[k] @ [k]`
is the inner product (a rank-0 tensor). The result is a fresh contiguous tensor on the device, of
the dtype `Mul` gives the operands (`f16 × f16 → f16`; an `f32` output of `f16` operands is named
explicitly, see [the compute policy of one call](#the-compute-policy-of-one-call-matmul_with_policy)).

## A GEMM into your own output

[`rt::matmul_from`] writes `c = alpha * (a @ b) + beta * c` into a tensor you hold, which is how a
loop avoids allocating an output per product; with `beta = 0` the previous contents of `c` are
never read (the BLAS convention, so `NaN`s in `c` do not leak), which is also what
[`rt::matmul_with_output`] does with `alpha = 1`. The output may be a strided view, as long as no
element is written twice:

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
# let device = DeviceCuda::new(0);
# let a = rt::tensor_from_nested!([[1.0, 2.0], [3.0, 4.0]], &device);
# let b = rt::tensor_from_nested!([[1.0, 0.0], [1.0, 1.0]], &device);
let mut c: Tensor<f64, DeviceCuda> = rt::full(([2, 2], 1.0, &device));
c.matmul_from(&a, &b, 2.0, 3.0); // c = 2 * (a @ b) + 3 * c
println!("{c}");
// [[ 9 7]
//  [ 17 11]]
# assert_eq!(format!("{c}"), "[[ 9 7]\n [ 17 11]]");

let mut big: Tensor<f64, DeviceCuda> = rt::zeros(([4, 4], &device));
{
    let mut block = big.i_mut(s![1..3, 1..3]); // a strided view into a larger matrix
    a.matmul_with_output(&b, &mut block); // block = a @ b, nothing else of `big` is touched
}
println!("{big}");
// [[ 0 0 0 0]
//  [ 0 3 2 0]
//  [ 0 7 4 0]
//  [ 0 0 0 0]]
# assert_eq!(format!("{big}"), "[[ 0 0 0 0]\n [ 0 3 2 0]\n [ 0 7 4 0]\n [ 0 0 0 0]]");
```

## The compute policy of one call: `matmul_with_policy`

A *compute policy* names the arithmetic a product may use: `Effective` (the library default),
`Performant` or `Emulated` (the vendor's floating-point emulation), `Pedantic` (no shortcuts), or
`Reduced(reduction)` (down-convert the inputs to TF32, FP16 or BF16, or accumulate an `f16`
product in 16 bits). [`rt::matmul`] reads the device's rules (see [Configuration](#configuration));
the entries of [`TensorCudaMatMulAPI`] pass a policy, or an ordered list of policies, per call.

A policy is keyed by the **output** type, and the per-call entries name that output at `out`, so a
mixed-storage product such as `f16 @ f16 -> f32` reads the `f32` rules:

```rust
use rstsr::prelude::*;
use rstsr::cuda::prelude::*; // `ComputePolicy`, `Reduction` and `TensorCudaMatMulAPI` are here

# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
# let device = DeviceCuda::new(0);
// this `f32` product on TF32 tensor cores, whatever the device flags say
let a: Tensor<f32, DeviceCuda> = rt::tensor_from_nested!([[1.0f32, 2.0], [3.0, 4.0]], &device);
let b: Tensor<f32, DeviceCuda> = rt::tensor_from_nested!([[1.0f32, 0.0], [1.0, 1.0]], &device);
let mut c: Tensor<f32, DeviceCuda> = rt::zeros(([2, 2], &device));
c.matmul_from_policy(&a, &b, 1.0, 0.0, ComputePolicy::Reduced(Reduction::Tf32));

// `f16` operands into an `f32` output: `rt::matmul` infers an `f16` output from `Mul`, so the
// output type is named at `out`, and the policy is that of the `f32` output
use half::f16;
let a16 = rt::tensor_from_nested!([[f16::from_f32(1.0), f16::from_f32(2.0)], [f16::from_f32(3.0), f16::from_f32(4.0)]], &device);
let b16 = rt::tensor_from_nested!([[f16::from_f32(1.0), f16::from_f32(0.0)], [f16::from_f32(1.0), f16::from_f32(1.0)]], &device);
let c: Tensor<f32, DeviceCuda> = a16.matmul_with_policy(&b16, ComputePolicy::Pedantic).out::<f32>();
println!("{c}");
// [[ 3 2]
//  [ 7 4]]
# assert_eq!(format!("{c}"), "[[ 3 2]\n [ 7 4]]");
```

The list form, [`TensorCudaMatMulAPI::matmul_with_policies`], replaces the device rules for the
call and is tried in order: a rule that does not fit the type triple is skipped (it never falls
back to another arithmetic), and a list none of whose rules fits is an error naming the triple.
Every entry of the trait has a fallible `_f` twin; the infallible ones panic with the same error
on a shape that does not follow the rules, on mismatched devices, or when no policy in the list
can serve the product.

## Overlapping uploads with products

A pageable `to_device` blocks the host until the copy is done, so uploads and products
issued from one thread alternate. Page-locked host memory ([`DeviceCudaPinned`](crate::pinned::DeviceCudaPinned))
uploads without waiting, and a second stream lets the upload of the next chunk run under the
product of the last one:

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
let base = DeviceCuda::new(0);
let dev_h = base.new_stream(); // uploads
let dev_c = base.new_stream(); // products
let pinned = DeviceCudaPinned::new(0);

// page-locked host chunks, filled before the loop
let chunks: Vec<Tensor<f64, DeviceCudaPinned>> = (0..4)
    .map(|i| pinned.tensor(pinned.from_vec(vec![i as f64; 1 << 20]), [1024, 1024]))
    .collect();

let mut products = Vec::new();
let mut uploads = Vec::new();
for x in &chunks {
    let a = x.to_device(&dev_h); // H2D enqueued on `dev_h`; the host runs on
    let b = a.to_device(&dev_c); // the same buffer, re-tagged onto `dev_c` (no copy)
    products.push(rt::matmul(&b, &b)); // enqueued on `dev_c`, after this upload only
    uploads.push(a); // keep it alive: a free would order `dev_h` behind the product
}
dev_c.synchronize(); // the host waits here, once
# let cpu = DeviceCpuSerial::default();
# let p = products[3].to_device(&cpu);
# assert_eq!(p[&[0usize, 0][..]], 9216.0); // 1024 terms of 3.0 * 3.0
```

On an RTX 5070 Laptop this form runs 4 chunks of `[4096, 4096]` `f32` in 47 ms where the pageable
flow takes 142 ms; the rules behind it, and what breaks the overlap, are in
[Overlapping uploads with products on streams](#overlapping-uploads-with-products-on-streams).

# The entries most programs use

| entry | computes | output | fallible twin |
|---|---|---|---|
| [`rt::matmul`]`(a, b)`, `a.matmul(b)`, `a % b` | `a @ b` | fresh tensor, dtype by `Mul` | [`rt::matmul_f`], `a.matmul_f(b)` |
| [`rt::matmul_with_output`]`(a, b, c)`, `a.matmul_with_output(b, c)` | `c = a @ b` (`c` not read) | `c`, any mutable view | [`rt::matmul_with_output_f`] |
| [`rt::matmul_from`]`(c, a, b, alpha, beta)`, `c.matmul_from(a, b, alpha, beta)` | `c = alpha * (a @ b) + beta * c` | `c`, any mutable view | [`rt::matmul_from_f`] |
| [`TensorCudaMatMulAPI::matmul_from_policy`]`(c, a, b, alpha, beta, policy)` | the GEMM under `policy` | `c` | [`matmul_from_policy_f`](TensorCudaMatMulAPI::matmul_from_policy_f) |
| [`TensorCudaMatMulAPI::matmul_from_policies`]`(c, a, b, alpha, beta, policies)` | the GEMM under the first policy of the list that fits | `c` | [`matmul_from_policies_f`](TensorCudaMatMulAPI::matmul_from_policies_f) |
| [`TensorCudaMatMulAPI::matmul_with_output_policy`]`(a, b, c, policy)` | `c = a @ b` under `policy` | `c` | [`matmul_with_output_policy_f`](TensorCudaMatMulAPI::matmul_with_output_policy_f) |
| [`TensorCudaMatMulAPI::matmul_with_output_policies`]`(a, b, c, policies)` | `c = a @ b` under the list | `c` | [`matmul_with_output_policies_f`](TensorCudaMatMulAPI::matmul_with_output_policies_f) |
| [`TensorCudaMatMulAPI::matmul_with_policy`]`(a, b, policy)`.[`out::<TC>()`](MatMulWithPolicy::out) | `alpha * (a @ b)` into a fresh `TC` output | `Tensor<TC, DeviceCuda, IxD>` | [`out_f`](MatMulWithPolicy::out_f) |
| [`TensorCudaMatMulAPI::matmul_with_policies`]`(a, b, policies)`.[`out::<TC>()`](MatMulWithPolicy::out) | the list form, into a fresh `TC` output | `Tensor<TC, DeviceCuda, IxD>` | [`out_f`](MatMulWithPolicy::out_f) |

[`rt::matmul_from`] and [`rt::matmul_with_output`] carry no `Mul` bound: the operands may have
other dtypes than the output (`f32 @ f64 -> f64`, `f16 @ f16 -> f32`, `c32 @ c64 -> c64`,
`c64 @ c64 -> c32`, `f32 @ c64 -> c64`), and the naive kernel casts each operand to the output
type (complex widths through component casts, real/integer/half operands widened to complex).
[`rt::matmul`] and `%` infer the output from `Mul`, so a product of `f16` operands gives an `f16`
output; name an `f32` one with `matmul_with_output`, with `matmul_from_policy`, or with
[`MatMulWithPolicy::out`]. A mixed-dtype call prints the
[one-time naive notice](#mixed-dtype-naive-notice) only when the naive kernel actually serves it:
for example `f16 @ f16 -> f32` is silent when cuBLASLt or `cublasGemmEx` takes it and warns only
in the fallback.

Related entries: [`rt::tensordot`] is a scheduler over this module (every contraction it plans
runs on the chain); [`rt::vecdot`], [`rt::outer`] and [`rt::trace`] are their own kernels and do
not pass through here. `rt::ext_matmul` (the Array-API mixed-dtype promotion) is not implemented
for `DeviceCuda`. The device-level traits the core functions call,
[`DeviceMatMulAPI::matmul`](rstsr_core::operators::matmul::DeviceMatMulAPI::matmul) and
[`matmul_uninit`](rstsr_core::operators::matmul::DeviceMatMulAPI::matmul_uninit), take raw buffers
and layouts; the implementation is [the chain](#which-cuda-routine-runs).

# Which CUDA routine runs

## The chain

`c = alpha * (a @ b) + beta * c` is served by a chain of drivers, tried in order until one takes
the problem. Which drivers are *candidates* is a pure table of the type triple and the compute
policy; whether a candidate can *express the layout* is answered at run time by each driver, which
declines with a reason and hands the problem on. A driver that declines enqueues nothing, so
fall-through cannot change the answer, and an error is returned only when nothing ran.

| [`MatMulDrivers`] flag | routine | serves | declines when |
|---|---|---|---|
| `CUBLAS_LT` | `cublasLtMatmul`; the algorithm is chosen by `cublasLtMatmulAlgoGetHeuristic` and cached per problem | every cuBLAS triple below, `Reduced(Bf16)` included | the layout has no cuBLAS expression; no algorithm for the problem; `libcublasLt` is not loadable; the workspace could not be allocated |
| `CUBLAS_EX` | `cublasGemmEx` / `cublasGemmStridedBatchedEx`, the compute type as an argument | every cuBLAS triple below; the FP64 fixed-point and FP32 BF16x9 emulations when the loaded library provides them | as above, `libcublas`; an emulation the loaded library has no compute type for |
| `CUBLAS` | the typed entries `cublasSgemm`/`Dgemm`/`Cgemm`/`Zgemm` (and strided-batched), the policy as a handle math mode; `cublasSsyrk`/`Dsyrk`/`Csyrk`/`Zsyrk` for [the symmetric form](#the-symmetric-form) | `f32`, `f64`, `c32`, `c64` | as above; a policy with no handle math mode (`Reduced(Bf16)`; every policy but `Effective` when the loaded library exports no `cublasSetMathMode`) |
| `TILED` | the tiled SIMT kernel (`drivers/tiled.rs`, `64 x 64` tiles of the output) | `f32` and `f64`, one dtype throughout; the output strides are free (a transposed output), and an operand needs a unit-stride or extent-1 axis (a reversed operand whose other axis is contiguous) | a batch that is not one linear run; an operand with no unit-stride axis; more than 65535 row tiles or batch slices |
| `NAIVE` | grid-stride runtime-rank kernel for arbitrary batch rank (a templated rank≤16 fast path covers the common geometry), full layout addressing (`drivers/naive.rs`) | every valid type triple and every layout the rule table admits, at any batch rank | never |

The naive driver accepts everything, so the chain is total for the valid triples of the rule
table. The tiled and naive kernels are policy-agnostic: they compute in the output precision or
better, which
`Effective`, `Pedantic`, `Reduced(..)` and `Performant` allow (a `Performant` rule may answer
without emulation), so a rule with one of those policies can use them. They cannot emulate, so an
`Emulated` rule has the cuBLAS drivers only.

Before the chain, one special form is tried: a fresh output of `a @ a.t()` is half the work of the
gemm and runs as one `?syrk` call when the conditions hold (see
[the symmetric form](#the-symmetric-form)).

## Type triples

The candidate table is keyed by `(a, b) -> c` and the policy. The middle column is what cuBLAS is
told: the storage type of the three matrices and the compute type (the `_PEDANTIC` variants for
`Pedantic`, `CUBLAS_COMPUTE_32F_FAST_*` for `Reduced(Tf32 | Fp16 | Bf16)`,
`CUBLAS_COMPUTE_16F` for `Reduced(Acc16F)`, the emulated compute types for `Emulated` and
`Performant`).

| `(a, b) -> c` | storage, compute | candidates, in order |
|---|---|---|
| `f32 -> f32` | `CUDA_R_32F` | `Effective`/`Pedantic`/`Reduced(..)`/`Performant`: cuBLASLt, `cublasEx`, cuBLAS, tiled, naive; `Emulated`: cuBLASLt, `cublasEx`, cuBLAS |
| `f64 -> f64` | `CUDA_R_64F` | `Effective`/`Pedantic`/`Performant`: cuBLASLt, `cublasEx`, cuBLAS, tiled, naive; `Emulated`: cuBLASLt, `cublasEx`, cuBLAS |
| `Complex<f32> -> Complex<f32>`, `Complex<f64> -> Complex<f64>` | `CUDA_C_32F` / `CUDA_C_64F` | `Effective`/`Pedantic`/`Performant`: cuBLASLt, `cublasEx`, cuBLAS, naive; `Emulated`: cuBLASLt, `cublasEx`, cuBLAS |
| `f16 -> f16`, `bf16 -> bf16` | `CUDA_R_16F` / `CUDA_R_16BF`, `f32` scales (`f16` scales under `Reduced(Acc16F)`) | `Effective`/`Pedantic`/`Performant`/`Reduced(Acc16F)`: cuBLASLt, `cublasEx`, naive |
| `f16 -> f32`, `bf16 -> f32` | half storage, `CUDA_R_32F` output, `f32` scales | `Effective`/`Pedantic`/`Performant`: cuBLASLt, `cublasEx`, naive |
| integers (`i8` to `i64`, `u8` to `u64`, `isize`, `usize`); operands of different dtypes (`f32 @ f64 -> f64`, `f16 @ bf16 -> f32`, `f32 @ Complex<f64> -> Complex<f64>`, `c32 @ c64 -> c64`, `c64 @ c64 -> c32`, ...) | no cuBLAS problem | naive |

`Emulated` is the narrowest policy: it serves `f32 -> f32` on BF16x9 hardware, `f64 -> f64` and
`Complex<f64>` throughout, and never half or mixed storage. `Reduced(Tf32 | Fp16 | Bf16)` applies to
`f32 -> f32` only, and `Reduced(Acc16F)` to `f16 -> f16` only. `Effective`, `Pedantic` and
`Performant` serve every row: `Performant` may answer with plain arithmetic when the vendor cannot
emulate, and half or mixed storage runs on the naive kernel. A policy asked for a triple it cannot
serve is not downgraded: the rule does not fit and the fallback advances (see
[Policies](#policies)).

A mixed triple needs no entry of its own: [`rt::matmul_from`] and [`rt::matmul_with_output`] carry
no `Mul` bound, and the naive kernel casts each operand to the output type (the accumulator is
`f32` for a half output, the output type otherwise) and rounds once. The product is exact for
integers (modulo overflow) and within one rounding of the CPU kernel for the real types; it is
DRAM-bound, which is why the naive driver runs last. When a mixed triple actually runs on the naive
kernel, it triggers the [per-backend one-time notice](#mixed-dtype-naive-notice); callers that
keep one dtype throughout never see it.

## Runtime dtype validity and batch rank

Dtype validity is checked at run time from the C type names, on the same code path for execution
and resolution:

- a complex operand with a non-complex output (including a half output) is refused with
  `InvalidValue`: `cuda matmul: no kernel for triple <ta> x <tb> -> <tc> (<role>: <t> -> <tacc>:
  complex-to-real cast has no kernel)`, where `<tacc>` is `float` for a half output and `<tc>`
  otherwise;
- bool in any role is absent from execution at compile time (`NaiveScalar = CudaDType + Zero` has
  no bool impl); resolution refuses bool triples with `InvalidValue` naming the role;
- real/int/half operands into any output, and mixed complex widths, are valid. The naive kernel
  performs the casts; no copy is materialized.

The guard runs **before** the empty short-circuit, before rule validation and before driver
dispatch, and applies to both `matmul` and `matmul_uninit` (direct raw-buffer calls included). An
`InvalidValue` leaves the output buffer untouched. Error precedence is therefore: geometry/layout
error (`InvalidLayout`) → dtype validity (`InvalidValue`) → empty output (success, rules and
drivers skipped) → malformed compute rule (`InvalidValue`) → driver exhaustion
(`UnImplemented`). Resolution follows the same order and reports invalid requests as
`Err(InvalidValue)` rather than a declined verdict; empty valid requests resolve normally (a route
may report `Ran`).

There is no batch-rank cap. When the naive driver is selected (forced, or after the earlier drivers
decline), raw batch rank over 16, a batch extent over `i32::MAX`, or a flat grid above the shared
block-count cap (`u32::MAX / BLOCK`, 16,777,215 blocks at `BLOCK = 256`, valid on both CUDA and
HIP) takes the runtime-rank grid-stride fallback in the same driver, which shares the validation,
cast and epilogue builders; the templated kernel covers the rest. Under the default chain cuBLAS
can serve an affine or all-singleton rank-17 batch first; non-affine rank-17 batches, forced naive
and rank-17 stacked `matrix_power` use the fallback. `resolve` accepts every rank and reports
naive `Ran` with zero workspace for the fallback. Products whose output batch product or element
count overflows `usize` are `InvalidLayout` errors; a batch extent above `i32::MAX` or a grid above
the block cap is not an error, it just routes to the fallback.

## Mixed-dtype naive notice

A mixed-dtype product that actually runs on the naive kernel prints one backend-only stderr line
per backend per process once the launch and output ordering succeed:

```text
rstsr-cuda: mixed-dtype matmul ran on the naive kernel; cast operands and output to the same supported dtype to use an accelerated path when available (this notice is printed once per backend per process)
```

“Mixed” is full-triple [`TypeId`](core::any::TypeId) inequality (`!(TA == TB == TC)`), not CUDA C
name equality: `i64 @ isize -> isize` is mixed even though both map to `long long`. The notice is
tied to the actual successful `Naive` route, so it covers inherently unaccelerated mixed triples
(`f32 @ f64 -> f64`, `f16 @ bf16 -> f32`, `c32 @ c64 -> c64`, `i64 @ isize -> isize`, ...),
`f16 @ f16 -> f32` and `bf16 @ bf16 -> f32` only when cuBLASLt/`cublasGemmEx` are unavailable,
disabled or decline the layout and naive serves, forced `MatMulDrivers::NAIVE`, layout-fallback
problems that end on naive, nonempty `k == 0` products, and zero-length 1-D dots (lifted to a
`1 x 0 @ 0 x 1` GEMM). It covers `matmul` and `matmul_uninit` through every entry: `rt::matmul`,
`matmul_from`, `matmul_with_output`, `%`, the policy entries, and direct `DeviceMatMulAPI` calls.
Resolution stays silent (`resolve_matmul*` reports `Naive` without printing); empty outputs,
invalid dtype/layout/rule errors, and hard errors or exhaustion print nothing. Same-dtype naive
routes (same-dtype layout fallback, integer products, same-dtype half fallback, forced naive on one
dtype) do not warn. CPU serial and Faer devices do not call this helper, and bare-metal `no_std`
builds exclude the std-only CUDA/HIP and BLAS crates, so those users stay silent as well.

The gate is private per-backend-crate state: CUDA and HIP share this source by symlink but compile
their own copy of the `Once` gate, and each BLAS device crate compiles its own inline gate in the
shared BLAS matmul source. Each backend prints at most one line per process with its own label
(`rstsr-cuda`, `rstsr-hip`, `rstsr-openblas`, ...), so a process that links several backends may
print one line from each; later calls on the same backend stay silent. A separate linked copy of a
backend crate carries its own gate. The notice is unconditional (no flag or environment variable)
and independent of [`trace_matmul`](#trace_matmul): with tracing on, the per-attempt trace lines
print during dispatch and the per-backend one-time notice follows; it never suppresses or replaces
the trace. The message is backend-only and omits the triple, shape and operand order because the
one-time line cannot identify later calls, and per-call route and triple details remain available
from `trace_matmul`.

## The symmetric form

`a @ a.t()` into a fresh output of one type (`f32`, `f64`, `c32`, `c64`) is run as one cuBLAS
`?syrk` call before the chain is tried: `b` must be `a` with reversed strides in the same buffer
(a view, not a copy), `beta` must be zero, and the product unbatched. cuBLAS writes one triangle;
the other is mirrored across the diagonal by a small kernel. Which output types take the form is
[`MatMulUseSyrk`] in [`CudaRuntimeFlags::matmul_use_syrk`], not size:

- `Scientific` (the default): `f64`, `c32` and `c64`, the types that gain 1.3x to 3.6x on an
  RTX 5070 Laptop; `f32` stays on the gemm chain, because cuBLAS's `f32` syrk kernels lose
  against its gemm on thin operands (`k` well below `n`), by up to 2.3x.
- `Allow`: `f32` as well.
- `Disallow`: never; the gemm chain always.

The form follows the policy like any driver: `Effective` and `Pedantic` take it, a policy that
changes the arithmetic (`Reduced(..)`, `Emulated`, `Performant`) declines it, because the typed
`?syrk` entries do not apply a math mode (measured: a `?syrk` under the TF32 math mode is plain
`f32` arithmetic) and the chain's gemm serves the policy instead. A product that looks alike but
is not (`beta != 0`, the conjugate transpose `a @ conj(a).t()` where `b` is another buffer, a copy
of the transpose, a batch) runs the chain as before.

## What cuBLAS cannot express

cuBLAS is column-major with one leading dimension per matrix and no transpose flag for the output,
so the three cuBLAS drivers (which share one argument derivation, `cublas_args.rs`) decline:

- an output whose `n` axis is not the contiguous one (a transposed output view, say): `C` must be
  presentable as `n x m` column-major through `ldc` alone;
- an operand with no unit-stride axis (a 2-D block taken every second element in both directions);
- a negative stride with extent over 1 (a reversed view): no negative leading dimension;
- a batch that is not one linear run per operand (`[4, 3]` with strides `[6, 1]`): the
  strided-batched entries take one step per operand;
- a dimension, a leading dimension or a batch stride over `i32`;
- a broadcast along a matmul axis (a zero stride with extent over 1).

A zero stride on an extent-1 axis is served (the leading dimension floors at 1); a broadcast
*batch* axis is served (step 0). What cuBLAS declines, the tiled kernel takes when it is an `f32`
or `f64` product with a unit-stride (or extent-1) axis on each operand and an affine batch (a
reversed operand whose other axis is contiguous, a transposed output, a broadcast along a matmul
axis whose other axis is contiguous), and the naive kernel takes all of it. A stepped operand (no
unit stride on either axis) or a non-affine batch therefore runs on the naive kernel.

## When no enabled driver can serve

Rules are tried in order; a rule that does not fit the triple advances silently, and exhausting
the list is an error naming the triple, the shape, the output type the rules were keyed on, every
rule and every route's reason, and the `matmul_drivers` and `workspace_policy` knobs. Nothing was
enqueued. This silence is about rule applicability: a fitting rule whose mixed-dtype product
actually runs on the naive route prints the [per-backend one-time notice](#mixed-dtype-naive-notice)
after success; errors and exhaustion are unchanged.
[`rt::matmul`] panics with it, [`rt::matmul_f`] returns it:

```text
cuda matmul: no route can serve f64 x f64 -> f64 (2x2 @ 2x2, batch 1); output type f64;
tried: built-in [Effective]: cublasLt: cannot serve: no column-major expression (stepped or
reversed layout, no unit-stride operand axis, non-affine batch, or a dimension over i32);
matmul_drivers MatMulDrivers(cublasLt); workspace_policy Auto { cap: 536870912 }; append a
rule that accepts another arithmetic (such as ComputePolicy::Effective) to `compute_fallback`,
or pass one in the per-call policy list
```

# Choosing the routine: `matmul_drivers`

Every device value carries its flags; the candidates of a product are filtered by
[`CudaRuntimeFlags::matmul_drivers`] at launch. The set is built from the [`MatMulDrivers`]
constants with `|` and `-` (`all()`, `none()`, `minus`), and a set with one member forces that
driver: a product the driver cannot serve is then the error above, never a different driver.

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
// this device value: the tiled kernel and the naive kernel, nothing from cuBLAS
let mut flags = CudaRuntimeFlags::default();
flags.matmul_drivers = MatMulDrivers::TILED | MatMulDrivers::NAIVE;
let device = DeviceCuda::new(0).with_flags(flags.clone());

// or one driver alone, here `cublasGemmEx`
flags.matmul_drivers = MatMulDrivers::CUBLAS_EX;
let device = DeviceCuda::new(0).with_flags(flags.clone());

// or everything but the classic entries (which also switches the symmetric form off)
flags.matmul_drivers = MatMulDrivers::all() - MatMulDrivers::CUBLAS;
let device = DeviceCuda::new(0).with_flags(flags.clone());
# let _ = (device, flags);
```

Typical uses are benchmarking one routine against another, ruling a library out when a product
looks wrong, and a machine without `libcublas` (where the cuBLAS drivers decline by themselves
and the kernels take over, so nothing has to be set).

The flags are scoped in two layers: a device value pins them with
[`with_flags`](crate::device::DeviceCuda::with_flags), and every device value without an override
reads the process-global default at launch, which [`set_default_flags`] replaces (start from
[`default_flags`] to change one field). `CudaRuntimeFlags` is `#[non_exhaustive]`: build it with
`CudaRuntimeFlags::default()` and assign the fields. Flags are part of the device's identity for
`same_device`, compared as stored: a tensor made on a device value with pinned flags and one made
on the plain device value are *not* `same_device`, even when the pinned flags equal the global
default, and a product of the two is a device mismatch. Upload all operands of a product through
one device value.

To see which routine ran, set [`CudaRuntimeFlags::trace_matmul`]: every attempt then prints one
line to stderr with the triple (`m x k x n`, the batch), the rule (`rule#i` among the declared
rules or per-call policies, `built-in` for the `[Effective]` fallback), the policy, the route tried
and its verdict. The exact format, and the reason a rule that does not fit prints no line, are in
[the trace subsection](#trace_matmul). The symmetric form is an attempt like any other, so it
appears as a `syrk` line before the gemm candidates.

# Configuration

A matmul's arithmetic is configured by two runtime settings on
[`CudaRuntimeFlags`](crate::flags::CudaRuntimeFlags) — an ordered list of compute rules and a
workspace budget — plus per-call entries for a single product. The settings live in the same two
layers as the driver set ([Choosing the routine](#choosing-the-routine-matmul_drivers)): a device
value may pin them with `with_flags`, otherwise it reads the process-global default at launch.
`CudaRuntimeFlags` is `Clone`, not `Copy`.

- `compute_fallback`: the ordered `Vec<ComputeRule>` of arithmetic rules.
- `workspace_policy` / `workspace_oom`: the per-stream GEMM scratch budget and what to do when it
  cannot be allocated.
- [`TensorCudaMatMulAPI`]: per-call entries that replace the device rules for that call's output
  type.

## Rules and their order

A [`ComputeRule`] pairs one output storage type ([`OutputType`]) with a [`ComputeMode`]: a
[`ComputePolicy`] and an optional [`FixedMantissaBits`] count.

A rule applies to a call whose **output storage type exactly matches** its [`OutputType`]. There is
no inheritance: a rule for `f32` does not apply to a `Complex<f32>` output, and a rule for `f64`
does not apply to `Complex<f64>`. A mixed-storage product is keyed by its output, so
`f16 @ f16 -> f32` reads the `f32` rules (see
[the mixed-storage trap](#mixed-storage-products-and-resolve_matmul_as)).

For one call:

1. collect the declared rules whose `output` equals the call's output storage type, in declared
   order;
2. if none match, use the built-in `[ComputePolicy::Effective]` (the built-in fallback for every
   supported output type);
3. otherwise try the matching rules in order; the first one an enabled implementation can honour
   wins;
4. `Effective` is never appended to a non-empty matching list: if no declared rule fits, the call
   fails rather than silently changing its arithmetic.

A rule that does not fit the type triple advances **silently**: the list is a fallback chain, not a
warning mechanism. The failure message reports every rule that was tried (see
[Exhaustion](#exhaustion)); the trace reports the routes that were reached. The list is finite:
exhausting it is an error, not a downgrade. A fitting rule whose mixed-dtype product ends on the
naive route still prints the [per-backend one-time notice](#mixed-dtype-naive-notice) after
success.

[`ComputeRule::for_all`] expands one mode across all six supported output types and
[`ComputeRule::for_types`] across an explicit list, so a user need not hand-write one row per type
when the same arithmetic is wanted everywhere:

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
let mut flags = CudaRuntimeFlags::default();
// every `f32` product of this device on TF32 tensor cores; the other outputs keep the built-in
flags.compute_fallback = ComputeRule::for_types([OutputType::F32], ComputePolicy::Reduced(Reduction::Tf32));
let device = DeviceCuda::new(0).with_flags(flags);
# let _ = device;
```

Per-call entries (`matmul_with_policy`, `matmul_with_policies`, and the `_policy`/`_policies`
forms of `matmul_with_output` and `matmul_from`) **replace** the device rules for that call's output
type and obey the same ordering and exhaustion rule. The other settings — `matmul_drivers`,
`matmul_use_syrk`, `trace_matmul`, `workspace_policy`, `workspace_oom` — still come from the
device flags; a per-call entry changes the arithmetic, not the routes or the budget.

## Policies

| policy | arithmetic |
|---|---|
| `Effective` | the library default; no arithmetic control is touched, so the process environment still applies (see [below](#effective-is-environment-sensitive)) |
| `Performant` | the vendor may use accuracy-preserving emulation when it estimates a win; the strategy is set to `PERFORMANT` explicitly, and a non-emulation result is acceptable |
| `Pedantic` | stricter arithmetic semantics and reduced algorithmic freedom (`*_PEDANTIC` compute types and `CUBLAS_PEDANTIC_MATH`); not a promise of bitwise IEEE equivalence across devices |
| `Reduced(Reduction::Tf32)` | down-convert the `f32` inputs to TF32 |
| `Reduced(Reduction::Fp16)` | down-convert the `f32` inputs to FP16 |
| `Reduced(Reduction::Bf16)` | down-convert the `f32` inputs to BF16 |
| `Reduced(Reduction::Acc16F)` | accumulate an `f16` product in 16 bits |
| `Emulated` | eager floating-point emulation; an emulation-capable algorithm is required, and the rule never falls back to native arithmetic |
| `Emulated` + `FixedMantissaBits(n)` | the same, with `n` retained mantissa bits (see [Retained mantissa bits](#retained-mantissa-bits)) |

`Reduction` is `#[non_exhaustive]`: a future vendor reduction that does not fit its payload becomes
a new `Reduction` variant. `ComputeMode` is also `#[non_exhaustive]`; build one with
`ComputeMode::new(policy)`, `::effective()`, `::performant()`, `::pedantic()`, `::reduced(..)`,
`::emulated()` or `::emulated_fixed(bits)`, or attach a count with `with_precision`.

`precision` is valid only with `Emulated`: any other combination is a configuration error naming
the `precision` field, and a zero bit count is rejected. `None` selects the vendor's dynamic
mantissa control. A fixed count fits `f64`/`c64` outputs; an `f32` output cannot carry one, because
BF16x9 emulation has no mantissa control.

The complete policy × output-type matrix, as asserted by the tests for a product whose operands and
output share one storage type (the policy rows by the matrix test; the fixed-count row by the
fixed-point tests):

| policy | `f32` | `f64` | `c32` | `c64` | `f16` | `bf16` |
|---|---|---|---|---|---|---|
| `Effective` | yes | yes | yes | yes | yes | yes |
| `Pedantic` | yes | yes | yes | yes | yes | yes |
| `Performant` | yes | yes | yes | yes | yes | yes |
| `Reduced(Tf32)` | yes | no | yes | no | no | no |
| `Reduced(Fp16)` | yes | no | no | no | no | no |
| `Reduced(Bf16)` | yes | no | no | no | no | no |
| `Reduced(Acc16F)` | no | no | no | no | yes | no |
| `Emulated` | BF16x9 only | yes | no | yes | no | no |
| `Emulated` + `FixedMantissaBits` | no | yes | no | yes | no | no |

"yes" means the rule fits and the product is within the test's tolerance; "no" means the call is
refused and the message names the triple and the policy.

- `Effective`, `Pedantic` and `Performant` serve every output type. `Performant` may answer with
  plain arithmetic when the vendor cannot emulate; the half and mixed triples it admits run on the
  naive kernel. Integer outputs take no compute rule at all: they always run the naive kernel, and a
  non-`Effective` per-call rule on an integer output is a configuration error.
- `Reduced(Tf32)` applies to `f32 x f32 -> f32` and `Complex<f32> x Complex<f32> -> Complex<f32>`
  (the vendor's TF32 math mode serves the complex product too); `Reduced(Fp16 | Bf16)` to
  `f32 x f32 -> f32` only; `Reduced(Acc16F)` to `f16 x f16 -> f16` only (`bf16` has no 16-bit
  accumulation).
- `Emulated` fits `f32` (BF16x9), real `f64`, and `Complex<f64>`; never `Complex<f32>`, half, or
  mixed storage. `Emulated` on `f32` needs compute capability 10.0 or 10.3 and a loaded
  cuBLAS/cuBLASLt 12.9 or newer, so it is refused on compute capability 12.0. Fixed-point `f64`/`c64`
  emulation needs compute capability 8.0 or newer and cuBLAS/cuBLASLt 13.0 or newer; the classic and
  `cublasGemmEx` routes enforce the compute-capability floor, and cuBLASLt additionally requires an
  algorithm that reports emulation support.

The tests hold `Effective`/`Pedantic` to a relative error of 1e-5 (1e-13 for `f64`, 2e-2 for the
half outputs), `Performant` to 1e-3 (1e-9 for `f64`, 2e-2 for the half outputs),
`Reduced(Tf32)`/`Reduced(Fp16)` to 1e-2, `Reduced(Bf16)` to 5e-2, `Reduced(Acc16F)` to 5e-3 and the
fixed-point emulation to 1e-9 against an `f64` reference.

## Exhaustion

Exhausting the matching rules is an explicit failure, not a warning and not a silent downgrade: the
`_f` entries return it and the infallible entries panic with the same text. Nothing has been
enqueued when it is raised.

The message names the full dtype triple (for example `f64 x f64 -> f64`), the shape, the output type
the rules were keyed on, every rule that was tried with its reason, and the knobs that would change
the outcome: `matmul_drivers` and `workspace_policy`. A sample is in
[When no enabled driver can serve](#when-no-enabled-driver-can-serve).

The reasons are distinct:

- **`does not fit (…)`** — the rule's policy cannot apply to this dtype triple, for example a
  reduced-precision policy on an `f64` output, `Emulated` on a half output, or a fixed mantissa
  count on an `f32` output.
- **`declined (…)`** — a candidate route was reached but refused the problem: no column-major
  expression, no algorithm, a cuBLAS status, or a missing `libcublas`/`libcublasLt`.
- **`no emulation-capable algorithm within <cap> workspace cap`** — cuBLASLt's definitive answer for
  an `Emulated` rule at that budget. It ends the rule's candidate list; the driver chain does not
  retry the classic entries, because that could silently answer native arithmetic. The next declared
  rule may still serve the call, or the list is exhausted.
- **`no enabled driver is a candidate (candidates: …)`** — the rule fits the triple, but
  [`CudaRuntimeFlags::matmul_drivers`](crate::flags::CudaRuntimeFlags::matmul_drivers) excludes every
  route that could take it.

## Workspace policy

The GEMM drivers need scratch memory for some algorithms, and fixed-point emulation needs much more
than the ordinary GEMM kernels. A device configures it with two flags:

| setting | values | default |
|---|---|---|
| `workspace_policy` | `Auto { cap }`, `Fixed(bytes)`, `None` | `Auto { cap: 512 MiB }` |
| `workspace_oom` | `Fail`, `Shrink { floor, steps }` | `Fail` |

`Auto { cap }` is a **ceiling, not a reservation**. The buffer is per stream, grow-only, and is
allocated only when a route needs it; it never exceeds the cap. A route whose requirement exceeds
the cap does not fit. `Fixed(bytes)` gives exactly that budget (and a requirement above it does not
fit); `None` provides no user buffer, so cuBLAS may allocate inside the library (slower, with the
OOM risk inside the library). For an `Emulated` rule, `None` (or any zero-byte budget) is a refusal:
`cublasGemmEx` with no workspace was measured to run native arithmetic while returning success, so
the route refuses instead of launching.

`Auto` uses a **two-tier heuristic query** on cuBLASLt:

1. 32 MiB. This keeps ordinary, non-emulated products on the same algorithms they used before the
   workspace policy existed.
2. the cap, only when the first query finds no algorithm, or when a `Performant` query asked for
   emulation and the chosen algorithm lacks the emulation capability bit.

In practice tier 1 does not return an emulation-capable algorithm, so an `Emulated` rule needs the
second query (and therefore a cap above 32 MiB) to fit. The trace records the tier as `modest`,
`cap`, `fixed` or `none` ([`WorkspaceSizing`]). The classic/`cublasGemmEx` routes do not query: a
non-emulated rule gets the modest tier (32 MiB, or the cap when it is smaller), an emulated one gets
the whole cap, and `Fixed` gets exactly its budget.

The requirement is not a shape estimate. On cuBLASLt it is the `workspaceSize` of the algorithm the
heuristic actually chose for the problem, so it changes with the budget: a smaller budget can yield
a smaller-workspace algorithm rather than a refusal. That is why the policy is budget-driven rather
than a per-shape formula.

When the crate's own allocation fails with an out-of-memory error, `WorkspaceOom::Fail` returns a
`MemoryError` naming the required bytes and both knobs. `WorkspaceOom::Shrink { floor, steps }`
halves the target at most `steps` times, down to `floor`, re-querying cuBLASLt at each budget (the
classic routes simply retry the allocation at the smaller budget) and retrying the allocation; an
`Emulated` rule never shrinks to zero. The ladder applies only to the crate's own workspace
allocation, never to a cuBLAS internal allocation or a device-side failure.

The public queries and controls are:

- `DeviceCuda::gemm_workspace_bytes()` — the bytes currently cached on the device value's stream;
- `DeviceCuda::release_gemm_workspace()` / `release_gemm_workspace_f()` — detach the handle and
  release the cached buffer (its memory returns to the stream's pool in stream order);
- `DeviceCuda::gemm_workspace_requirement::<TA, TB, TC>(m, n, k, batch)` / `_f(..)` — the bytes a
  contiguous `m x k` by `k x n` product would need, computed without allocating or launching; `_f`
  returns the decline reason when no rule and route fits;
- `DeviceCuda::workspace_policy()`, `set_workspace_policy`, `with_workspace_policy`,
  `workspace_oom()`, `set_workspace_oom`, `with_workspace_oom`.

**The buffer is attached to the classic cuBLAS handle for one call only.** It is installed with
`cublasSetWorkspace`, used by the call, and then detached by resetting the handle's stream, which
returns the library to its default workspace pool. Attaching `(NULL, 0)` is never done: that
disables the default pool and makes the routines that need scratch fail. A release does the same
reset before the cached buffer is freed, so the handle can never hold a pointer into freed memory; a
non-GEMM consumer of the same handle (for example the typed `trsm` entries) keeps working after a
GEMM or a release.

## Mixed-storage products and `resolve_matmul_as`

A rule selects by the **output** storage type, not by the input types. This matters most for a
product whose operands and output differ:

- `rt::matmul` and `%` infer the output from `Mul`: `f16 @ f16` gives an `f16` output, so it reads
  the `F16` rules, not the `F32` ones. To get an `f32` output, name it explicitly:
  `matmul_with_output`, `matmul_from`, `matmul_with_policy(..).out::<f32>()`, or
  `matmul_with_output_policy` with an `f32` `c`. The call then reads the `F32` rules.
- A rule keyed on `F16` silently does not apply to `f16 @ f16 -> f32`; a rule keyed on `F32` does.
  There is no fallthrough from one output type to another, and no real-to-complex inheritance
  (`f32` rules do not cover `c32`; `f64` rules do not cover `c64`).

The non-launching query follows the same rule. `resolve_matmul` infers the output through `Mul`, so
for a mixed product use `resolve_matmul_as::<f32, f16, f16, IxD, IxD>(&a, &b)` (or
`resolve_matmul_shapes::<f16, f16, f32>(m, n, k, batch)` for contiguous shapes) to ask about the
`f32` output. `resolve_matmul_as` reports the rule and route the call would take, and the workspace
it would ask for, without launching or allocating.

## `Effective` is environment-sensitive

`Effective` asks for the library default and sets **no** arithmetic control. The process environment is
therefore still in charge: NVIDIA's variables such as `CUBLAS_EMULATION_STRATEGY` and
`CUBLAS_EMULATE_SINGLE_PRECISION` (and the double-precision twin) can change the arithmetic of a
call that requested `Effective`, so the same program can compute differently under a different
environment. `Effective` is not a reproducibility guarantee.

`Pedantic` sets its own `*_PEDANTIC` compute type (or `CUBLAS_PEDANTIC_MATH` on the classic
entries), so the environment cannot override it; it is the environment-proof choice. `Performant`
sets the `PERFORMANT` strategy explicitly, and `Emulated` sets the `EAGER` strategy; neither leaves
the decision to an environment variable.

## Retained mantissa bits

`FixedMantissaBits(n)` is the number of **retained mantissa bits** in fixed-point emulation. It is
not an IEEE significant-bit count: binary64 stores 52 mantissa bits (53 bits of significand
precision including the implicit leading bit), so `FixedMantissaBits(52)` does not mean "exactly
binary64".

- `precision: None` (the default) selects the vendor's **dynamic** control. The library chooses the
  count; observed values on this hardware are about 54–61 bits for real `f64` (the exact number
  depends on the shape, route and chosen algorithm). The vendor silently ignores a dynamic
  maximum-bit cap.
- `precision: Some(n)` selects **fixed** control. The readback equals the request exactly when the
  route honours it (verified for 40, 55 and 8 bits); without `verify_compute`, the count is a
  request, not a verified guarantee.
- A low fixed count is **not a speed knob**. Measured at 2048³ `f64`, fixed 8 bits took 97.6 ms
  against 3.4 ms at 55 bits (about 29x slower) and was far less accurate (1.4e-2 against 1.5e-15
  relative error). Fixed control buys a known precision, not speed.
- `precision` is valid only with `Emulated`; any other policy is a configuration error naming the
  field, and zero is invalid. A fixed count fits `f64`/`c64` outputs; an `f32` output cannot carry
  one, because BF16x9 emulation has no mantissa control.

As a device-wide rule, with the verification flag turned on so the count is proven:

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
let mut flags = CudaRuntimeFlags::default();
// every `f64` product of this device emulated with 55 retained mantissa bits
flags.compute_fallback = vec![ComputeRule::new(OutputType::F64, ComputeMode::emulated_fixed(55))];
flags.verify_compute = true;
let device = DeviceCuda::new(0).with_flags(flags);
let a = rt::asarray((vec![1.0f64; 16], &device)).into_shape([4, 4]);
let b = rt::asarray((vec![0.5f64; 16], &device)).into_shape([4, 4]);
let _ = rt::matmul(&a, &b);
```

For one call only (the device rules stay as they are), and with the default dynamic count:

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
let device = DeviceCuda::new(0);
let a = rt::asarray((vec![1.0f64; 16], &device)).into_shape([4, 4]);
let b = rt::asarray((vec![0.5f64; 16], &device)).into_shape([4, 4]);
// fixed 40 bits for this product
let c = a.matmul_with_policy(&b, ComputeMode::emulated_fixed(40)).out::<f64>();
// the vendor chooses the count for this one
let d = a.matmul_with_policy(&b, ComputeMode::emulated()).out::<f64>();
let _ = (c, d);
```

`ComputeMode::emulated_fixed(n)` is `ComputeMode::emulated().with_precision(FixedMantissaBits(n))`.
To learn the count the vendor actually retained, set `verify_compute` and read `verified=` in the
[`trace_matmul`](#trace_matmul) line.

## Resolving, verifying, and tracing

Invalid requests (geometry, dtype triple, bool triple, malformed rules, invalid output shape) are
`Err(InvalidValue)`/`Err(InvalidLayout)` from the resolution entries as from execution; only a
capability decline (disabled or exhausted route, missing library/policy/capability) is recorded as
`Declined(message)` in the resolution and becomes `UnImplemented` in execution (and from
`gemm_workspace_requirement_f`).

The same policy vocabulary serves the typed BLAS-3 entry (`trsm`) and the cuSOLVER linalg drivers,
with a per-family control surface; see the [linalg compute policy](crate::linalg#compute-policy)
and the [cuTENSOR contractions](crate::einsum#compute-modes).
[`DeviceCuda::compute_capabilities`] reports, without launching anything, what every family's gate
admits on this device and its loaded libraries:

```rust
# use rstsr::prelude::*;
# use rstsr_cuda::prelude_dev::*;
# if !rstsr_cuda::registry::is_available() { return; }
let caps = DeviceCuda::new(0).compute_capabilities();
let tf32_c32 = caps.supports(ComputeOpFamily::Gemm, OutputType::C32, ComputePolicy::Reduced(Reduction::Tf32));
// `Performant` is a cuBLAS strategy: it fits here, and never on cuTENSOR
let performant_gemm = caps.supports(ComputeOpFamily::Gemm, OutputType::F64, ComputePolicy::Performant);
let performant_cutensor = caps.supports(ComputeOpFamily::Cutensor, OutputType::F64, ComputePolicy::Performant);
# assert!(tf32_c32 && performant_gemm && !performant_cutensor);
```

### `resolve_matmul` family

[`MatMulResolution`] is a record of a policy/route resolution: the triple, the output type the
rules were keyed on, the matching rule index (`None` for the built-in `Effective`), the policy and
precision, the route that would run, the workspace it would ask for and how that was sized
([`WorkspaceSizing`]), and the verdict ([`ResolutionVerdict`]: `Ran` or `Declined(message)`).

The entries are:

| entry | what it resolves |
|---|---|
| `DeviceCuda::resolve_matmul::<TA, TB, TC, DA, DB>(&a, &b)` | a product whose output `TC` follows `Mul`; `_f` is the fallible twin |
| `DeviceCuda::resolve_matmul_as::<TC, TA, TB, DA, DB>(&a, &b)` | the same with an explicit output type, for a mixed-storage product; `_f` twin |
| `DeviceCuda::resolve_matmul_with_policies::<TC, TA, TB, DA, DB>(&a, &b, modes)` | a per-call mode list, replacing the device rules; `_f` twin |
| `DeviceCuda::resolve_matmul_shapes::<TA, TB, TC>(m, n, k, batch)` | a contiguous `m x k` by `k x n` product (with an optional leading batch axis), from its shape alone; `_f` twin |
| `DeviceCuda::gemm_workspace_requirement::<TA, TB, TC>(m, n, k, batch)` | just the workspace bytes of that contiguous product; `_f` twin returns the decline reason |

None of these launch a kernel or allocate the GEMM workspace; they may query cuBLASLt and populate
its algorithm cache. When no rule and route fits, the record's `driver` is `None` and `verdict` is
`Declined(message)` with the exhaustion message. A resolution that reports `Ran` means the selected
rule and route can serve the problem; `workspace_bytes` is what the route would ask for. A fresh
output's address is unknown before a launch, so its cuBLASLt alignment class is resolved as the
most-aligned one. `MatMulResolution::trace_line(m, k, n, batch)` formats the same line the trace
flag prints.

### `verify_compute`

`verify_compute` is an opt-in flag that proves a fixed-point emulated product actually emulated. For
an `Emulated` `f64` or `c64` rule on the fixed-point routes, the driver primes a device
mantissa-count slot with a sentinel, wires it into the emulation controls for the one launch,
synchronizes the stream once after the call, and reads the slot:

- if the slot still holds the sentinel (or is non-positive), emulation did not run: the call fails
  with a `RuntimeError`;
- if a fixed mantissa count was requested and the readback differs, the call fails naming both
  counts;
- otherwise the readback is the retained bit count, recorded as `verified` in the resolution and as
  `verified=<bits>` in the trace.

`Performant` accepts both outcomes: it records a positive readback when the vendor emulated and
records nothing when it did not; it never fails the verification. `Emulated` `f32` (BF16x9) has no
mantissa readback, so it is enforced by the capability checks only, not by this tier. Without
`verify_compute`, a successful call proves the route accepted the policy, not that the vendor
emulated.

### `trace_matmul`

Set [`CudaRuntimeFlags::trace_matmul`](crate::flags::CudaRuntimeFlags::trace_matmul) to print one
line to stderr per **attempt**: the syrk attempt and each enabled candidate route. A rule that does
not fit the triple, and a rule whose every candidate is disabled, print no line; the exhaustion
message reports them. The exact formats, from the unit-tested `trace_line`:

```text
[rstsr-cuda matmul] f64 x f64 -> f64 2048x2048x2048 batch 1 rule#0 Emulated prec=fixed(55) cublasLt: ran (ws 308 MiB, cap) verified=55
[rstsr-cuda matmul] f32 x f32 -> f32 4x5x6 batch 2 built-in Effective syrk: ran (ws 0 B, none)
[rstsr-cuda matmul] f64 x f64 -> f64 512x512x512 batch 1 rule#1 Emulated cublasLt: declined (no emulation-capable algorithm within 32 MiB workspace cap)
```

The pieces are: the triple; `m x k x n` and the batch; `rule#i` or `built-in`; the policy; `prec=`
when a fixed count was requested; the route (`syrk`, `cublasLt`, `cublasEx`, `cublas`, `tiled`,
`naive`); `ran (ws …, sizing)` with the workspace and its sizing tier, or `declined (reason)`; and
`verified=<bits>` only under `verify_compute` when the route could read the count back.

Trace is opt-in and per attempt. The [mixed-dtype naive notice](#mixed-dtype-naive-notice) is
separate and unconditional: it does not suppress or replace trace, and when trace is on, the
per-attempt lines print during dispatch before the per-backend one-time notice.

## Which driver serves which policy

| policy | cuBLASLt | `cublasGemmEx` | classic cuBLAS | `?syrk` | tiled/naive |
|---|---|---|---|---|---|
| `Effective` | yes | yes | yes (handle untouched) | yes | yes |
| `Pedantic` | yes | yes | yes, `CUBLAS_PEDANTIC_MATH` (when the loaded library exports it) | yes | yes |
| `Reduced(Tf32)`, `Reduced(Fp16)` | yes | yes | yes, `CUBLAS_TF32_TENSOR_OP_MATH` / `CUBLAS_TENSOR_OP_MATH` (same condition) | declines, the gemm serves it | yes |
| `Reduced(Bf16)` | yes | yes | declines, no math mode converts to bf16 | declines, the gemm serves it | yes |
| `Reduced(Acc16F)` | yes | yes | — (no half entries) | — | yes (the kernel accumulates in `f32`) |
| `Emulated`, `f64`/`c64` | yes, 13.0 or newer; the algorithm must report emulation support | yes, `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` (13.0 or newer) | yes, `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` (13.0 or newer); the typed complex entry emulates too | declines | declines (they cannot emulate) |
| `Emulated`, `f32` | yes, BF16x9 (compute capability 10.0/10.3, cuBLASLt 12.9 or newer) | yes, `CUBLAS_COMPUTE_32F_EMULATED_16BFX9` (same requirements) | yes, `CUBLAS_FP32_EMULATED_BF16X9_MATH` (same requirements) | declines | declines (they cannot emulate) |
| `Performant` | yes; sets `PERFORMANT`, plain arithmetic when emulation is unavailable | yes; same | yes; same | declines | yes, as the layout fallbacks (and the only route for half and mixed storage) |

A driver that cannot express a policy declines, and the next candidate runs; forced alone, the
decline is the error. An `Emulated` rule has no reference fallback: its candidate list is the
cuBLAS drivers only, and a cuBLASLt `no emulation-capable algorithm` answer ends the rule rather
than letting the classic entries answer native arithmetic (see [Exhaustion](#exhaustion)).

The capabilities are checked at run time against the **loaded** libraries and the device, not the
build's feature set: an in-crate symbol lookup, `cublasGetVersion_v2`/`cublasLtGetVersion`, the
device's compute capability, and the cuBLASLt algorithm capability bit. Which bindings `cudarc`
compiles is chosen by `CUDARC_CUDA_VERSION`, an explicit `cuda-XXXXX` feature, or `nvcc`, see the
[crate documentation](crate#running-the-tests); in the default build that pin gates no policy,
because the entries are probed. Under the `dynamic-linking` feature the symbols are linked instead
of probed, and there the pin is the gate: a build pinned below 12.9 has no math-mode entries and
one below 13.0 no fixed-point emulation, so those policies leave the classic driver out of a run
and the chain still serves them on cuBLASLt and `cublasGemmEx`.

## Per-call policies

Through the device flags, the rules apply to every product of the device (the same two layers as
[`matmul_drivers`](crate::flags::CudaRuntimeFlags::matmul_drivers)). A per-call policy, through the
entries of [`TensorCudaMatMulAPI`], **replaces** the device rules for that call's output type and
obeys the same exhaustion rule; `matmul_drivers`, `matmul_use_syrk`, `trace_matmul` and the
workspace settings still come from the device flags.

The entries are `matmul_with_policy` and `matmul_with_policies` (both completed by
`MatMulWithPolicy::out::<TC>()` or the fallible `out_f`), `matmul_with_output_policy` and
`matmul_with_output_policies`, and `matmul_from_policy` and `matmul_from_policies`; the
output-provided and in-place entries have fallible `_f` twins. A single mode is a one-element list;
an empty list selects the built-in `ComputePolicy::Effective`.

# Overlapping uploads with products on streams

Every op is issued on the stream of the device value its tensors carry and returns at once; the
[example above](#overlapping-uploads-with-products) overlaps the upload of chunk `i + 1` with the
product of chunk `i` with four ingredients, each of which the `bench_matmul_stream` benchmark
removes in turn to measure what it buys:

1. **Page-locked host memory.** The pageable `to_device` of a `DeviceCpuSerial` tensor copies
   through a staging buffer and then synchronizes the stream: the host waits for the copy, and for
   everything enqueued before it. A [`DeviceCudaPinned`](crate::pinned::DeviceCudaPinned) tensor
   (`from_vec` / `zeros` / `alloc`, wrapped by `tensor`) uploads through a non-blocking
   copy on the device value's stream; its event orders every later host access (a host read of the
   chunk waits for the copies recorded on it).
2. **Two streams.** [`DeviceCuda::new_stream`](crate::device::DeviceCuda::new_stream) returns a
   device value on a fresh stream of the same ordinal. The upload is issued on `dev_h`; the
   uploaded tensor is re-tagged onto `dev_c` with `to_device`, which for two device values of one
   ordinal is a zero-copy view; the product is then enqueued on `dev_c`, which is made to wait for
   the upload of its operands (an event recorded on `dev_h`), so the two streams proceed
   concurrently. Both device values are `same_device`, so a product may mix their tensors.
3. **Issue order per chunk.** Upload `i`, product `i`, upload `i + 1`, product `i + 1`, ...: an
   event recorded at issue time covers everything enqueued on its stream so far, so a product
   enqueued after all the uploads would wait for all of them, and the overlap is gone. Issue the
   stages per chunk, in stage order.
4. **Uploaded buffers stay alive until the final synchronize.** A device buffer is freed on its
   allocation stream, after the reads recorded on it: dropping the upload of chunk `i` inside the
   loop (correct, nothing breaks) makes `dev_h` wait for the product that reads it before the free,
   and so before the next upload; measured, that alone removes the overlap (76 ms against 47 ms on
   the run above). Keep the uploads in a `Vec` until after `dev_c.synchronize()`.

The products are read back after the synchronize (`to_device` to a CPU device, or a non-blocking
copy into a pinned buffer with `rstsr_cuda::pinned::transfer::d2h_pinned_async`, which is how a
third stream hides the downloads as well; see `bench_streaming`). For 4 chunks of `[4096, 4096]`
`f32` on an RTX 5070 Laptop: uploads 37.5 ms, products 37.2 ms, the pageable flow 142 ms, the
pinned flow on one stream 75 ms, on two streams 47 ms (the bound is the larger phase, 37.5 ms,
plus the first upload). With 8 chunks the same run gives 86 ms against 272 ms.

# Layouts and the default order

Every layout the rule table admits is served: strided and negative strides, broadcast and
non-affine batches, arbitrary batch rank (no cap: when naive is selected, raw batch rank above 16
runs on its runtime-rank fallback; affine or all-singleton rank-17 batches may be served by cuBLAS
first under the default chain), either default order; which driver takes it is
[the chain's](#which-cuda-routine-runs) business. A zero stride is served on an extent-1 axis; a broadcast along a matmul axis has no
cuBLAS expression and runs on the tiled or the naive driver. The inner dot (`[k] @ [k]`) is served as the
`1 x k @ k x 1` GEMM it is, which cuBLAS runs at memory bandwidth.

Where the batch axis sits follows the default order of the operands, as in every rstsr matmul:
the matmul axes are the **last two** axes under row-major and the **first two** under column-major,
so a batch of `[n, k]` matrices is `[p, n, k]` in row-major and `[n, k, p]` in column-major
(`a.transpose(...)` swaps the two matmul axes only: `[0, 2, 1]` and `[1, 0, 2]` respectively). A
tensor built as `[p, n, k]` on a column-major device is a batch of `[k, p]` matrices, and
`a @ a.t()` on it is refused as a shape mismatch. `asarray(..).into_shape(s)` keeps the logical
shape `s` whatever the order; only the strides follow the order, so the data of a column-major
tensor has to be given in column-major positions.

# Resources and thread safety

The cuBLAS drivers share one handle per stream (`cublas_wrap::CublasHandle`), kept behind a
lock: a `cublasHandle_t` is not thread-safe, and every `DeviceCuda::new(0)` of a process runs on
one default stream, so two host threads may enter a `gemm` on one handle at the same time. The
lock is taken by `cublas_wrap::with_math_mode`, which the classic driver and the symmetric form
call: it sets a handle math mode inside the lock and restores the previous mode before the lock
is released (`cublasGemmEx` goes through the same function with no mode); serializing the entries
costs nothing measurable, since a `gemm` returns after enqueueing onto the stream the work was
ordered on anyway. The linalg `trsm` builder enters the same handle through `with_math_mode` as
well, with no mode.
cuBLASLt keeps one handle and one
heuristic cache per ordinal behind a lock of its own, held across the call (a problem is described
to it once, keyed by every descriptor field and the low address bits of the three pointers, since
an algorithm states an alignment requirement per matrix; up to 1024 entries, dropped whole when
full), and one grow-only GEMM workspace per stream, sized by the device's workspace policy and
allocated on the first matmul that stream runs through it: the kernels' scratch memory, so two
streams of one ordinal never share it (see [Workspace policy](#workspace-policy)). A missing
`libcublas` is checked once per stream and a missing `libcublasLt` once per ordinal, both cached:
the drivers decline from then on, and the only missing-library signal is one panic message on
stderr (a mixed product that then lands on the naive route also prints the
[per-backend one-time notice](#mixed-dtype-naive-notice)).

# Numerics

- The cuBLAS drivers compute as [the policy](#policies) says. The tiled and naive kernels
  compute in the output precision or better whatever the policy: `f32` and `f64` products accumulate
  in that type, a half output accumulates in `f32`; they are exact for integers and within one
  rounding of the CPU serial kernel for the real types.
- Operands of different dtypes are cast to the output type in the naive kernel (no copy, no
  cuBLAS): `f16 @ f16 -> f32` accumulates in `f32`, `f32 @ f64 -> f64` rounds the `f32` operand
  to `f64` first, mixed complex widths cast both components to the output width, and a complex
  operand with a non-complex output is refused before launch. The runtime-rank fallback performs
  the same arithmetic and casts as the templated kernel. The first mixed product served by the
  naive kernel also prints the [per-backend one-time notice](#mixed-dtype-naive-notice); it is
  informational and changes no arithmetic.
- Integer products wrap on overflow, with C semantics, as NumPy does; the CPU reference devices
  panic in debug builds.
- The additions of a product are not in the CPU's order, and not in the same order on every driver
  (`Fast*` aside, cuBLASLt's algorithm and the tiled kernel's slab accumulation differ), so
  compare against the CPU with a tolerance, never with `==`; the crate-level page's numerics
  section spells out the three tiers. Reproducibility across runs holds: nothing here draws a
  random seed, and the cuBLASLt algorithm is a pure function of the problem key.

# Benchmarking and tests

```text
cargo bench -p rstsr-cuda --bench bench_matmul          # type triple x shape x driver; the symmetric form and the dot
cargo bench -p rstsr-cuda --bench bench_matmul_stream   # upload / product overlap, with the controls
cargo bench -p rstsr-cuda --bench bench_streaming       # pinned H2D -> compute -> D2H over three streams
cargo test -p rstsr-cuda --test entry_develop test_matmul_policy       # every policy and triple, the layout matrix, both orders
cargo test -p rstsr-cuda --test entry_develop test_matmul_capabilities # capability checks, readback verification, resolution
cargo test -p rstsr-cuda --test entry_develop test_matmul_workspace    # workspace tiers, grow/release, call-scoped attachment
cargo test -p rstsr-cuda --test entry_develop test_matmul_forms       # the symmetric form, the inner dot, mixed dtypes
cargo test -p rstsr-cuda --test entry_develop test_matmul_tiled       # the tiled kernel against cuBLAS
cargo test -p rstsr-cuda --test entry_develop test_matmul_naive       # the naive kernel, the on-device oracle
```

`CUDARC_CUDA_VERSION` picks the cuBLAS bindings `cudarc` compiles, hence what the drivers can
serve (see the [crate documentation](crate#running-the-tests)); left unset, the version comes from
`nvcc`. Without a visible device every hardware test, and every example of this page under
`cargo test -p rstsr-cuda --doc`, skips and passes, so a green run on a machine without a GPU means
nothing ran.

[`rt::matmul`]: rstsr_core::prelude::rt::matmul
[`rt::matmul_f`]: rstsr_core::prelude::rt::matmul_f
[`rt::matmul_from`]: rstsr_core::prelude::rt::matmul_from
[`rt::matmul_from_f`]: rstsr_core::prelude::rt::matmul_from_f
[`rt::matmul_with_output`]: rstsr_core::prelude::rt::matmul_with_output
[`rt::matmul_with_output_f`]: rstsr_core::prelude::rt::matmul_with_output_f
[`rt::tensordot`]: rstsr_core::prelude::rt::tensordot
[`rt::vecdot`]: rstsr_core::prelude::rt::vecdot
[`rt::outer`]: rstsr_core::prelude::rt::outer
[`rt::trace`]: rstsr_core::prelude::rt::trace
[`set_default_flags`]: crate::flags::set_default_flags
[`default_flags`]: crate::flags::default_flags
[`CudaRuntimeFlags::trace_matmul`]: crate::flags::CudaRuntimeFlags::trace_matmul
[`CudaRuntimeFlags::matmul_drivers`]: crate::flags::CudaRuntimeFlags::matmul_drivers
[`CudaRuntimeFlags::matmul_use_syrk`]: crate::flags::CudaRuntimeFlags::matmul_use_syrk
[`CudaRuntimeFlags::compute_fallback`]: crate::flags::CudaRuntimeFlags::compute_fallback
[`ComputeRule`]: crate::compute_mode::ComputeRule
[`ComputeRule::for_all`]: crate::compute_mode::ComputeRule::for_all
[`ComputeRule::for_types`]: crate::compute_mode::ComputeRule::for_types
[`ComputeMode`]: crate::compute_mode::ComputeMode
[`ComputePolicy`]: crate::compute_mode::ComputePolicy
[`Reduction`]: crate::compute_mode::Reduction
[`FixedMantissaBits`]: crate::compute_mode::FixedMantissaBits
[`OutputType`]: crate::compute_mode::OutputType
[`MatMulResolution`]: crate::compute_mode::MatMulResolution
[`ResolutionVerdict`]: crate::compute_mode::ResolutionVerdict
[`WorkspacePolicy`]: crate::compute_mode::WorkspacePolicy
[`WorkspaceOom`]: crate::compute_mode::WorkspaceOom
[`WorkspaceSizing`]: crate::compute_mode::WorkspaceSizing
[`CudaRuntimeFlags`]: crate::flags::CudaRuntimeFlags
[`MatMulWithPolicy`]: crate::matmul::MatMulWithPolicy
[`ComputeOpFamily`]: crate::compute_mode::ComputeOpFamily
[`DeviceCuda::compute_capabilities`]: crate::device::DeviceCuda::compute_capabilities
