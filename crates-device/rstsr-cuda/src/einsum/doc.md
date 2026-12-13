Contraction by subscript on [`DeviceCuda`](crate::device::DeviceCuda): `einsum` and `tensordot`,
computed by cuTENSOR through the wrapper of [`cutensor_wrap`](crate::cutensor_wrap). The entries mirror `rt::tblis`
(the signatures are the same, so a program switches device by moving its tensors), and they back
the tensor-level contraction entries of `rstsr-core` on this device: [`rt::tensordot`] and the
[`DeviceTensordotAPI`] impl run here, the former view-GEMM implementation having been substituted.

There is **one engine**. A contraction is parsed (`opt-einsum-path`'s parser), planned into
steps by `opt-einsum-path`, and every step is one cuTENSOR call: a contraction (two or three
operands), a reduction or a permutation, according to what the step's subscripts say. Nothing falls back to
the matmul chain or to a kernel; without a loadable `libcutensor` (dlopened at first use) both
entries decline by name.

The page opens with the entries most programs need, then describes what a subscript may ask for,
how the engine turns it into steps and prepares the operands, the compute mode and the other
flags, the plan cache, the resources the engine keeps, and the numerics.

# Quick start

The entries are those of `rt::tblis`, on the CUDA device. A call returns as soon as the steps are
enqueued; the host waits where it reads a result back (`Display`, `to_scalar`, `to_device` to a
CPU device, [`synchronize`](crate::sync::CudaSyncAPI::synchronize)). The examples skip on a
machine without a CUDA device, where [`DeviceCuda::new`](crate::device::DeviceCuda::new) panics;
the probe is wrapped in `catch_unwind` because `is_available` panics too when `libcuda` is
missing. They also skip when `libcutensor` is not loadable: without it `einsum_f` returns
`UnImplemented`, so the examples probe
[`cutensor_wrap::handle::is_available`](crate::cutensor_wrap::handle::is_available) before calling
the infallible entries.

## A contraction

```rust
use rstsr::prelude::*;
use rstsr::cuda::prelude::*;

if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) {
    return;
}
if !cuda::cutensor_wrap::handle::is_available() {
    return;
}
let device = DeviceCuda::new(0);
let a = rt::tensor_from_nested!([[1.0, 2.0], [3.0, 4.0]], &device);
let b = rt::tensor_from_nested!([[1.0, 0.0], [1.0, 1.0]], &device);
let c = rt::cuda::einsum("ij,jk->ik", [&a, &b], true, None);
println!("{c}");
// [[ 3 2]
//  [ 7 4]]
# assert_eq!(format!("{c}"), "[[ 3 2]\n [ 7 4]]");
```

`true` is the path optimizer (`opt-einsum-path`'s `auto-hq`; `false` is one step of all the
operands: a contraction for two, a trinary contraction for three, refused for four or more) and
`None` is the memory limit (no limit), see [the contraction path](#the-contraction-path). The
result is a fresh contiguous tensor of the operands' dtype. Operands may be owned tensors or
views (a tuple, an array or a slice of them); the list is same-dtype, see
[Dtypes](#dtypes-mixed-operands-and-ext_tensordot).

`tensordot` is the two-operand form with axes instead of subscripts, and it is the entry
[`rt::tensordot`] runs on this device:

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
# if !cuda::cutensor_wrap::handle::is_available() { return; }
# let device = DeviceCuda::new(0);
let a = rt::arange((12., &device)).into_shape([3, 4]);
let b = rt::arange((20., &device)).into_shape([4, 5]);
let c = rt::cuda::tensordot(&a, &b, 1); // axis 1 of `a` with axis 0 of `b`: "ij,jk->ik"
let d = rt::tensordot(&a, &b, 1); // the rstsr-core entry, the same engine
# assert_eq!(c.shape(), &[3, 5]);
```

## Into your own output

Everything is the **overwrite form**: the output is written by the final step, never
accumulated into, and the previous contents are never read (`NaN`s do not leak). A user output
may be a strided view, as long as it is not a broadcast view and its shape is the contraction's:

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
# if !cuda::cutensor_wrap::handle::is_available() { return; }
# let device = DeviceCuda::new(0);
# let a = rt::tensor_from_nested!([[1.0, 2.0], [3.0, 4.0]], &device);
# let b = rt::tensor_from_nested!([[1.0, 0.0], [1.0, 1.0]], &device);
let mut big: Tensor<f64, DeviceCuda> = rt::zeros(([4, 4], &device));
rt::cuda::einsum_with_output("ij,jk->ik", [&a, &b], true, None, big.i_mut(s![1..3, 1..3]));
println!("{big}");
// [[ 0 0 0 0]
//  [ 0 3 2 0]
//  [ 0 7 4 0]
//  [ 0 0 0 0]]
# assert_eq!(format!("{big}"), "[[ 0 0 0 0]\n [ 0 3 2 0]\n [ 0 7 4 0]\n [ 0 0 0 0]]");

let mut c: Tensor<f64, DeviceCuda> = rt::full(([2, 2], -1.0, &device));
c.einsum_from("ij,jk->ik", [&a, &b], true, None); // `c` is the output, overwritten
# assert_eq!(format!("{c}"), "[[ 3 2]\n [ 7 4]]");
```

Every entry has a fallible `_f` twin; the infallible ones panic with the same error on a malformed
subscript, on extent mismatches between operands, on mismatched devices, on a wrong output shape,
or when `libcutensor` is not loadable.

## A multi-operand contraction

With the path optimizer, three or more operands are contracted as a chain of pairwise steps, in
the order `opt-einsum-path` chooses; the intermediates are fresh contiguous tensors and the last
step writes the output directly, at any strides. (`optimize = false` instead runs three operands as
one cuTENSOR trinary contraction, see [the contraction path](#the-contraction-path).)

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
# if !cuda::cutensor_wrap::handle::is_available() { return; }
# let device = DeviceCuda::new(0);
let a = rt::tensor_from_nested!([[1.0, 2.0], [3.0, 4.0]], &device);
let b = rt::tensor_from_nested!([[1.0, 0.0], [1.0, 1.0]], &device);
let d = rt::tensor_from_nested!([[2.0, 0.0], [1.0, 1.0]], &device);
let e = rt::cuda::einsum("ij,jk,kl->il", [&a, &b, &d], true, None);
println!("{e}");
// [[ 8 2]
//  [ 18 4]]
# assert_eq!(format!("{e}"), "[[ 8 2]\n [ 18 4]]");
```

# The entries most programs use

| entry | computes | output | fallible twin |
|---|---|---|---|
| [`einsum`]`(subscripts, operands, optimize, memory_limit)` | the contraction | fresh tensor | [`einsum_f`] |
| [`einsum_with_output`]`(subscripts, operands, optimize, memory_limit, output)` | the contraction into `output` | `output`, any mutable view | [`einsum_with_output_f`] |
| [`TensorCudaEinsumFromAPI::einsum_from`]`(subscripts, operands, optimize, memory_limit)` | the contraction into `self` | `self` | [`einsum_from_f`](TensorCudaEinsumFromAPI::einsum_from_f) |
| [`tensordot`](tensordot())`(a, b, axes)`, [`rt::tensordot`]`(a, b, axes)` | `a . b` over the axes pair | fresh tensor | [`tensordot_f`](tensordot_f()) |
| [`tensordot_with_output`](tensordot_with_output())`(a, b, axes, output)` | the contraction into `output` | `output`, any mutable view | [`tensordot_with_output_f`](tensordot_with_output_f()) |

`axes` is what [`rt::tensordot`] takes: a single axis number, a pair of numbers, or a pair of
axis lists for a contraction over several axes. [`rt::ext_tensordot`] (the Array-API mixed-dtype
promotion) casts both operands to the promoted type and runs the same engine, see
[Dtypes](#dtypes-mixed-operands-and-ext_tensordot). The device-level trait the core function
calls, [`DeviceTensordotAPI::tensordot`](rstsr_core::operators::linalg::DeviceTensordotAPI::tensordot),
takes raw buffers and layouts; its implementation is the engine of this module.

There is no accumulation entry (no `einsum_from` with `beta`, no `tensordot_from`), no conjugate
parameter, and no per-call compute mode; see [Conjugation](#conjugation) and
[Compute modes](#compute-modes). [`rt::vecdot`], [`rt::outer`] and [`rt::trace`] do not pass
through here; `rt::matmul` is [the cuBLAS chain](crate::matmul).

# What a subscript may ask for

The grammar is NumPy's, by `opt-einsum-path`: comma-separated input terms of axis labels, an
optional `->output`; without the arrow the output is the labels that occur once, in alphabetical
order. Whitespace is ignored. Beyond the plain contraction, three things are served by how the
operands are **prepared**, not by a different kernel:

| the subscript | what cuTENSOR is given |
|---|---|
| a label twice in one term (`"ii->i"`, the trace `"ii->"`, `"iij->ij"`) | the operand as a **diagonal view**: the strides of both occurrences added, the extent their common one. Unequal extents of a repeated label are refused (NumPy's rule). |
| an extent of 1 against a larger extent elsewhere (`"ia,ja->ij"`, a `(m, 1)` operand against a `(k, 1)` one) | the extent-1 axis as a **stride-0 view** of the larger extent (NumPy broadcasting). An operand that arrives with a stride-0 axis of extent over 1 (a broadcast view) is taken as is. |
| `...` (broadcast dims) | expanded by the parser into generated labels: same-rank ellipses share one label each, different ranks get suffix labels; the output's ellipsis is the broadcast of the inputs'. |
| a label in no output (`"ij->j"`, `"ij->"`, `"ij,jk->ik"`'s `j`) | **reduced**: the contraction's summed modes, or a reduction step (`OP_ADD`) when the step has one operand |
| every label kept, reordered (`"ij->ji"`, `"ij->ij"`) | a **permutation** step (an identity permutation is a copy) |
| zero extents | short-circuited before any step: an empty output needs no write; a summed label of extent 0 fills the output with zeros |

A label that appears in the output but in no input (`"i->ij"`, NumPy's broadcast-up) is **refused**
as a malformed subscript: `opt-einsum-path`'s parser rejects it, as tblis does. An operand whose
term has a different number of labels than the operand has dimensions is refused, as is a
contraction of more than 64 labels (cuTENSOR's mode limit).

Reductions of one operand (`"ij->j"`), permutations and the elementwise products (`"ij,ij->ij"`
is a Hadamard, `"i,j->ij"` an outer product: contractions with no summed mode) all run as cuTENSOR
one-shots of their own family; nothing is routed to the matmul chain.

# The contraction path

`optimize` is an `opt_einsum_path::paths::PathOptimizer`, so any of these is accepted: a `bool`
(`true` is `auto-hq`; `false` is one step of all the operands, see below), the names `opt-einsum-path` knows (`&str`:
`"opt-einsum"`, `"greedy"`, `"auto"`, `"auto-hq"`, `"dp"`, ...), or a `Greedy`, `RandomGreedy` or
`DynamicProgramming` value. `memory_limit` is `Into<SizeLimitType>`: `None` (no limit), `true`
(the size of the largest input) or a byte count (`f64`).

One or two operands give one step. Three or more give a chain of **pairwise** steps, each
contracting two operands of the shrinking list into a fresh contiguous intermediate, whose
subscript is the two inputs' labels minus the summed ones; the last step's output is the user's
subscript, written into the output directly (allocated or given, at any strides). Intermediates
are of the operand dtype and contiguous in the device default order. The path decides the
*order* only; how each step runs is the engine's.

`optimize = false` is `opt-einsum-path`'s `NoOptimize`: one step holding every operand, no
intermediate. Two operands run as a contraction and three as one cuTENSOR **trinary contraction**
(`cutensorContractTrinary`, `libcutensor` >= 2.1.1; the labels absent from the output are summed
pairwise or singly, so `"ij,jk,kl->il"`, `"ij,jk,l->ijl"` and `"ij,jk,kl->jl"` are all one call).
Four or more operands in one step are not servable by cuTENSOR and are refused (`RuntimeError`;
`rt::tblis::einsum` contracts that case left to right instead). This differs from tblis only in
that refusal; a pairwise path (`true` or any named optimizer) serves any operand count.

# Compute modes

cuTENSOR computes each step under a *compute descriptor*: the arithmetic and the storage formats
it may down-convert the inputs to. The mode is keyed by the **output** type, as for matmul, but it
is a separate set of flags: the matmul compute rules (`compute_fallback`) are not read here, and a product
and a contraction on one device may use different precisions.

| flag | read by contractions with an output of | variants |
|---|---|---|
| [`CudaRuntimeFlags::cutensor_compute_32f`]: [`CutensorCompute32F`] | `f32`, `Complex<f32>` | `F32` (default), `TF32`, `TF32x3`, `BF16`, `F16`, `F16x4`, `BF16x9` |
| [`CudaRuntimeFlags::cutensor_compute_64f`]: [`CutensorCompute64F`] | `f64`, `Complex<f64>` | `F64` (default), `F32`, `INT8x8` |
| — | `f16`, `bf16` | no flag: `F32` always (operands in the half, accumulation in `f32`) |

The variant names follow cuTENSOR's descriptors, the count-first compensated ones spelled
format-first (`TF32x3` is cuTENSOR's `3XTF32`, `F16x4` its `4X16F`, `BF16x9` its `9X16BF`,
`INT8x8` its `8XINT8`); the trace and the version notes below keep the library's spelling.

- `F32` / `F64`: the strict descriptors, full precision in the output's format.
- `TF32`: the `f32` inputs down-converted to TF32 (10 mantissa bits) for the tensor cores; the
  fastest `f32` path on Ampere and newer, at a relative error around 1e-3 in the crate's tests
  (the tests hold `F32` to 1e-6).
- `TF32x3`: TF32 tensor cores with a 3-pass error compensation, `f32`-like accuracy at about
  a third of `TF32`'s throughput.
- `BF16`, `F16`, `F16x4`, `BF16x9`: down-conversion to `bf16` or `f16`, the last two with
  multi-pass compensation; `INT8x8` (64F): an 8-bit fixed-point emulation. Available from
  cuTENSOR 2.x on, see [resolution](#resolution-and-fallback).
- `Complex<f32>` keeps `TF32`, `TF32x3` and `BF16x9`, and silently resolves the
  `f16` / `bf16` product modes (`BF16`, `F16`, `F16x4`) to `F32`: the library has no complex
  half contraction descriptor.

## Setting a mode

Through the device flags, in the two layers every CUDA flag has: a device value pins them with
[`with_flags`](crate::device::DeviceCuda::with_flags), and a device value without an override
reads the process-global default at the call, which [`set_default_flags`] replaces (start from
[`default_flags`] to change one field).

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
# if !cuda::cutensor_wrap::handle::is_available() { return; }
# let device = DeviceCuda::new(0);
// this device value: every `f32` / `c32` contraction on TF32 tensor cores
let mut flags = CudaRuntimeFlags::default();
flags.cutensor_compute_32f = CutensorCompute32F::TF32;
let dev = DeviceCuda::new(0).with_flags(flags);
let a: Tensor<f32, DeviceCuda> = rt::tensor_from_nested!([[1.0f32, 2.0], [3.0, 4.0]], &dev);
let b: Tensor<f32, DeviceCuda> = rt::tensor_from_nested!([[1.0f32, 0.0], [1.0, 1.0]], &dev);
let c = rt::cuda::einsum("ij,jk->ik", [&a, &b], true, None);
println!("{c}");
// [[ 3 2]
//  [ 7 4]]
# assert_eq!(format!("{c}"), "[[ 3 2]\n [ 7 4]]");

// or the process default, for every device value without an override
// (`set_default_flags` and `default_flags` are in `rt::cuda`)
let mut flags = rt::cuda::default_flags();
flags.cutensor_compute_32f = CutensorCompute32F::TF32;
rt::cuda::set_default_flags(flags);
rt::cuda::set_default_flags(CudaRuntimeFlags::default()); // (restored here; a program sets it once)
```

Flags are part of the device's identity for `same_device`, compared as stored: a tensor made on
a device value with pinned flags and one made on the plain device value are *not* `same_device`,
and a contraction of the two is a device mismatch. Upload all operands through one device value.
The mode of a per-call override (`einsum_with_mode`, the counterpart of the matmul's `matmul_with_policy`)
is not built; the precedence, when it is, is per-call over device flags over the default.

## Resolution and fallback

A descriptor is a symbol of the loaded `libcutensor`, and which symbols exist depends on its
version (`9X16BF` from 2.2, `8XINT8` from 2.4, `4X16F` from 2.5, ...). Resolution is **silent**:
a mode whose symbol the library lacks resolves to the strict descriptor (`F32` / `F64`), with no
error and no warning. Then at run time a step whose plan cuTENSOR declines under the resolved
descriptor is retried **once** with the strict descriptor. Both are visible in
[the trace](#trace_einsum), which names the descriptor that actually ran:

```text
cuda einsum: step [0, 1] x [1, 2] -> [0, 2] [Contract f32 TF32 [1024, 1024] x [1024, 1024] -> [1024, 1024]] planned in 383.2µs, ws 4.0 MiB, ok in 6.2ms
cuda einsum: step [0, 1] x [1, 2] -> [0, 2] (TF32) declined, retrying the strict descriptor
cuda einsum: step [0, 1] x [1, 2] -> [0, 2] [Contract f32 32F [1024, 1024] x [1024, 1024] -> [1024, 1024]] planned in 380.1µs, ws 4.0 MiB, ok in 6.6ms
```

The descent is never silent the other way: a mode the output type cannot serve is resolved before
the call (the complex downgrade above), and a descriptor the hardware declines is reported by
the trace line. An error is returned only when the strict descriptor is declined too.

# Other flags

- [`CudaRuntimeFlags::trace_einsum`]: one line to stderr per step and per retry, with the family,
  the dtype, the resolved descriptor, the operand shapes, the planning time (or `hit`), the
  workspace the plan requires and the step's total time (a failed step's line ends with the
  error instead). The line of a multi-step contraction appears once per step; the engine prints
  nothing on success otherwise.
- [`CudaRuntimeFlags::cutensor_workspace_bytes`]: the workspace budget the plans are created
  within, per stream (the default is 128 MiB, allocated on the first cuTENSOR call of a stream
  and shared with `cutensor_wrap`). A plan that needs more than the budget runs a slower
  algorithm within it; the required size is in the trace line. This is the one flag read by
  `cutensor_wrap` too.

No algorithm or JIT flag: every plan is `CUTENSOR_ALGO_DEFAULT` with JIT off, cuTENSOR's own
heuristic choice. No environment variable is read.

# The step engine

Each step of the path is one cuTENSOR call of one of four families, classified by the step's
operand count and subscripts: a **contraction** when the step has two operands (the summed labels
are cuTENSOR's contracted modes), a **trinary contraction** when it has three (one
`cutensorContractTrinary`; only `optimize = false` gives such a step), a **reduction** when one
operand loses labels (`OP_ADD` over the reduced modes), a **permutation** when one operand keeps
every label (reordered, or copied). Every call
is the overwrite form, `alpha = 1`, `beta = 0`, and cuTENSOR's `C` is the output pointer itself
(the library's own "C is D" form), so the previous contents are never read.

For each operand, the engine builds the layout cuTENSOR sees from the operand's layout and the
term: a diagonal (summed strides), a broadcast (stride 0 on the extent-1 axis, widened to the
larger extent), otherwise the operand's own strides, which may be anything non-negative —
transposed, strided, offset views are served as is, and no operand is copied to make it
contiguous. The output of the final step is written at the output view's strides, whatever they
are. An operand may not be the output (`einsum_from` documents it; overlap is not checked).

The [decline ladder](#resolution-and-fallback) is the only retry: the resolved descriptor, then
the strict one, then — on a cuTENSOR older than 2.6.0, which declines stride-0 inputs — a copy
of the broadcast operands into contiguous temporaries and one more attempt. A decline enqueues
nothing, so a retried step computes the same answer; an error after the ladder names the step.

# The plan cache

Planning a step (descriptors, operation, plan: 20-50 µs and a device synchronization inside
cuTENSOR) would dominate small contractions, so plans are **cached per device ordinal**: keyed by
the family, the dtype, every operand's extents, strides and modes, the compute descriptor's
identity and the workspace budget — everything the planner sees, nothing about the buffers.
Descriptors are declared at the element-size alignment, so one plan serves every buffer of a
shape, whatever its address. A repeated shape executes the cached plan (about 2 µs of host work
plus the launch); a changed shape or a changed compute mode plans once and inserts. Measured on
an RTX 5070 Laptop: a 64³ `f64` product costs 249 µs cold and 28 µs warm, all host overhead
included.

The cache holds up to 256 plans per ordinal; when full it is cleared (plans held by running
steps keep executing). The entries are `Arc<Plan>` and a `Plan` is `Send + Sync` after creation,
so steps of several host threads on one ordinal share the cache, serialized only on the lock
during a lookup or an insert, not during the execute.

# Dtypes, mixed operands and `ext_tensordot`

The served dtypes are those with a cuTENSOR data type: `f32`, `f64`, `Complex<f32>`,
`Complex<f64>`, `f16` and `bf16`. Integers and `bool` have no cuTENSOR descriptor and do not
compile; an integer contraction on this device is `rt::matmul`'s naive kernel or a cast. An
`einsum` operand list is same-dtype (as tblis); a half contraction computes in `f32` and stores
`f16` / `bf16` ([the 16F row above](#compute-modes)).

[`rt::ext_tensordot`] is the mixed-dtype entry: each operand is cast to the promoted type with
`astype` first (`f32 × f64 → f64`, `i32 × f64 → f64`, ...; no copy when an operand already has
the promoted type), and the same-dtype step runs. The two native cuTENSOR mixed-storage
contractions are not used. [`DeviceExtTensordotAPI`] is the trait behind it.

# Conjugation

There is no conjugate parameter, no `conj` entry and no `'`-style subscript: a contraction of a
conjugated operand is prepared by the caller with [`cutensor_wrap`](crate::cutensor_wrap), whose one-shots take the
operator per operand. The trace of the conjugate transpose as one step by hand:

```text
use rstsr_cuda::cutensor_wrap::{self, compute_desc};
let desc = compute_desc::desc_64f()?; // or the device's mode, through the flags
cutensor_wrap::contract(&dev, a.view(), &[0, 1], CUTENSOR_OP_CONJ, a.view(), &[1, 0],
    CUTENSOR_OP_IDENTITY, None, d.view_mut(), &[], 1.0, 0.0, desc, None)?;
```

`cutensor_wrap` is the machine layer under this module: descriptors and plans as RAII objects,
the one-shots, and the refusals named before any cuTENSOR call. Its module page is the reference.

# Layouts and the default order

Input operands may have any strides the engine can express as a cuTENSOR tensor descriptor:
non-negative strides of any pattern, an offset, an extent-1 axis with stride 0. A reversed view
(a negative stride) cannot exist on this crate (`Layout::new` refuses negative strides), and the
wrapper refuses one at descriptor creation as well. The output may be any non-broadcast mutable
view of the contraction's shape. The subscripts name the axes, not their storage order, so an
operand or a given output may be in any order. An allocating entry follows the device default
order for its fresh output and intermediates; a view in another order is a strided output like
any other.

# Resources and thread safety

The engine keeps, per device ordinal: the cuTENSOR handle (dlopened and created once, behind a
lock; a missing `libcutensor` is probed once and cached), the plan cache, and one workspace of
`cutensor_workspace_bytes` per stream, allocated on the first cuTENSOR call of that stream.
Execution is issued on the stream of the device value the operands carry; the handle is locked
around the create calls and the execute, and the plan execute re-validates every operand against
the plan (extent, stride, dtype, alignment) before anything is enqueued.

# Numerics

- Each step computes under its [compute descriptor](#compute-modes): `F32` / `F64` accumulate in
  the output's format, a reduced-precision descriptor down-converts the inputs as it says and
  lowers the accuracy accordingly (`TF32` to about 1e-3 relative, `TF32x3` and the
  compensated modes to near `f32`).
- A half contraction accumulates in `f32` and rounds to the half at the store; a multi-step
  contraction stores each intermediate in the operand dtype, so a half path rounds once per step.
- The additions of a contraction are not in the CPU's order and not in the same order on every
  algorithm cuTENSOR may pick, so compare against the CPU with a tolerance, never with `==`
  (the crate-level page's numerics section gives the tiers); integer-valued data is exact under
  `F32` / `F64` within their range. Reproducibility across runs holds: nothing here draws a
  random seed.

# Benchmarking and tests

```text
cargo bench -p rstsr-cuda --bench bench_einsum      # GEMM shapes vs the cuBLAS chain, non-GEMM, host cost
cargo bench -p rstsr-cuda --bench bench_cutensor    # the wrapper layer itself: one-shot vs held plan
cargo test -p rstsr-cuda --test entry_develop test_einsum         # both entries: the dtype matrix, paths, layouts, refusals
cargo test -p rstsr-cuda --test entry_develop test_cutensor_wrap  # the wrapper: descriptors, plans, shared-plan threads
```

The GEMM-shaped cells of `bench_einsum` are within 0.3 % of the cuBLAS matmul chain on an RTX
5070 Laptop (`f32`, `f64`, `c64` at 1024³, `f64` at 2048³, and a transposed operand). `CUDARC_CUDA_VERSION`
picks the bindings, see the [crate documentation](crate#running-the-tests); the tests need
`libcutensor` on `LD_LIBRARY_PATH`. Without a visible device or a loadable `libcutensor`, every
example of this page under `cargo test -p rstsr-cuda --doc` skips and passes, so a green run on
a machine without a GPU means nothing ran.

[`rt::tensordot`]: rstsr_core::prelude::rt::tensordot
[`rt::ext_tensordot`]: rstsr_core::prelude::rt::ext_tensordot
[`rt::vecdot`]: rstsr_core::prelude::rt::vecdot
[`rt::outer`]: rstsr_core::prelude::rt::outer
[`rt::trace`]: rstsr_core::prelude::rt::trace
[`DeviceTensordotAPI`]: rstsr_core::operators::linalg::DeviceTensordotAPI
[`DeviceExtTensordotAPI`]: rstsr_core::operators::ext_linalg::DeviceExtTensordotAPI
[`set_default_flags`]: crate::flags::set_default_flags
[`default_flags`]: crate::flags::default_flags
[`CudaRuntimeFlags::trace_einsum`]: crate::flags::CudaRuntimeFlags::trace_einsum
[`CudaRuntimeFlags::cutensor_compute_32f`]: crate::flags::CudaRuntimeFlags::cutensor_compute_32f
[`CudaRuntimeFlags::cutensor_compute_64f`]: crate::flags::CudaRuntimeFlags::cutensor_compute_64f
[`CudaRuntimeFlags::cutensor_workspace_bytes`]: crate::flags::CudaRuntimeFlags::cutensor_workspace_bytes
