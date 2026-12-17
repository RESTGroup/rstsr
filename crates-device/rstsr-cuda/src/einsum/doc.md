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
may be a strided view, as long as it is not a broadcast view, its shape is the contraction's, and
its strides are non-negative: a negative-stride output is refused when a step runs (see [Layouts
and the default order](#layouts-and-the-default-order)).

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
step writes the output directly, at any non-negative strides. (`optimize = false` instead runs
three operands as one cuTENSOR trinary contraction, see [the contraction
path](#the-contraction-path).)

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

Rust layouts may carry negative strides (flipped or stepped views), and a diagonal's summed
stride may be negative; the engine adds no dedicated materialization for them. When a step runs,
the descriptor's `tensor descriptor: negative stride ...` refusal is recorded as a decline and
surfaces as `UnImplemented` (`no serving compute rule`) unless an incidental copy applies; see
[Layouts and the default order](#layouts-and-the-default-order).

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
subscript, written into the output directly (allocated or given, at any non-negative strides; a
negative-stride output is refused when a step runs — see [Layouts and the default
order](#layouts-and-the-default-order)). Intermediates are of the operand dtype and contiguous in
the device default order. The path decides the *order* only; how each step runs is the engine's.

`optimize = false` is `opt-einsum-path`'s `NoOptimize`: one step holding every operand, no
intermediate. Two operands run as a contraction and three as one cuTENSOR **trinary contraction**
(`cutensorContractTrinary`, `libcutensor` >= 2.1.1; the labels absent from the output are summed
pairwise or singly, so `"ij,jk,kl->il"`, `"ij,jk,l->ijl"` and `"ij,jk,kl->jl"` are all one call).
Four or more operands in one step are not servable by cuTENSOR and are refused (`RuntimeError`;
`rt::tblis::einsum` contracts that case left to right instead). This differs from tblis only in
that refusal; a pairwise path (`true` or any named optimizer) serves any operand count.

# Compute modes

cuTENSOR computes each step under a *compute descriptor*: the arithmetic and the storage formats
it may down-convert the inputs to. Contractions follow the device's `compute_fallback` rules — the
same per-output policy list the GEMM routes, `trsm` and the cuSOLVER drivers read — keyed by the
**output** type (the rule syntax is in the compute-policy documentation of the flags). The default
of an output type with no matching rule is `Effective`; a product and a contraction on one device
may use different precisions when their output types carry different rules.

Per output type, the policies resolve to descriptors as:

- `Effective` and `Pedantic`: the strict descriptor of the output's format (`32F`, `64F`). For
  `f16` / `bf16` storage the strict descriptor is `32F` as well: the vendor's table lists no
  other descriptor for 16-bit output, and `Pedantic` runs the same `32F` (a documented
  same-descriptor policy).
- `Reduced(Tf32)`: the `TF32` descriptor — the `f32` inputs down-converted to TF32 (10 mantissa
  bits) for the tensor cores, fp32 accumulate. An `f32` / `c32` output only; the fastest `f32`
  path on Ampere and newer, at a relative error around 1e-3 in the crate's tests (the tests hold
  `32F` to 1e-6).
- `Reduced(Fp16)` / `Reduced(Bf16)`: the `16F` / `16BF` descriptors — the inputs down-converted
  to half / bfloat16 products. An `f32` output only: the vendor's table has no complex row for
  these.
- `Reduced(Acc16F)`: 16-bit accumulation, an `f16` output on `16F` and a `bf16` output on `16BF`.
- `Emulated`: the `8XINT8` descriptor for an `f64` / `c64` output — cuTENSOR's 8-bit fixed-point
  FP64 emulation. Hopper and newer by the vendor's documentation (no runtime query exists); a
  fixed mantissa count, `verify_compute == true` (cuTENSOR has no readback), and
  `WorkspacePolicy::None` do not fit; before executing, the plan must ask for a positive workspace
  (`CUTENSOR_PLAN_REQUIRED_WORKSPACE > 0`), since a zero-workspace plan is native `64F` (the rule
  then declines without enqueuing and the list advances).
- `Performant`: never fits — cuTENSOR exposes no performance-strategy control. Spell
  `[Emulated, Effective]` to emulate where possible and run native otherwise.

Every other combination refuses the rule by name: the rule list advances, and a decline is never
a silent downgrade to a stricter descriptor.

## Setting a mode

Through the device flags, in the two layers every CUDA flag has: a device value pins them with
[`with_flags`](crate::device::DeviceCuda::with_flags), and a device value without an override
reads the process-global default at the call, which [`set_default_flags`] replaces (start from
[`default_flags`] to change one field). The `compute_fallback` rules are shared with the GEMM
and linalg routes: a rule for `f32` puts those matmuls on TF32 tensor cores too.

```rust
# use rstsr::prelude::*;
# use rstsr::cuda::prelude::*;
# if !std::panic::catch_unwind(cuda::is_available).unwrap_or(false) { return; }
# if !cuda::cutensor_wrap::handle::is_available() { return; }
# let device = DeviceCuda::new(0);
// this device value: every `f32` / `c32` contraction (and matmul) on TF32 tensor cores
let mut flags = CudaRuntimeFlags::default();
flags.compute_fallback = ComputeRule::for_types(
    [OutputType::F32, OutputType::C32],
    ComputePolicy::Reduced(Reduction::Tf32),
);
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
flags.compute_fallback = ComputeRule::for_all(ComputePolicy::Reduced(Reduction::Tf32));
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
version (`9X16BF` from 2.2, `8XINT8` from 2.4, `4X16F` from 2.5, ...). A rule whose descriptor
symbol the library lacks does not fit: the rule list advances, naming the missing symbol — there
is no silent downgrade to the strict descriptor. Likewise, a step whose descriptor or plan
cuTENSOR declines under the rule's descriptor makes the rule not fit and the list advances; the
one retry inside a rule is the stride-0 layout retry: after a decline, when any operand plan has a
stride-0 broadcast axis, all operands are materialized into contiguous temporaries (the descriptor
stays the rule's own). Only when every rule is exhausted is an error raised, naming the step, the
output type and every attempted rule with its reason, and suggesting `ComputePolicy::Effective`.
Each attempt is visible in [the trace](#trace_einsum):

```text
cuda einsum: rule#0 (Emulated) does not fit: 8XINT8 FP64 emulation requires compute capability 9.0 or newer (Hopper; the vendor's documented requirement, no runtime query exists)
cuda einsum: step [(0, 1)] -> [(0, 2)] [Contract f64 64F [1024, 1024] x [1024, 1024] -> [1024, 1024]] planned in 380.1µs, ws 4.0 MiB, ok in 6.6ms
```

On `Emulated` over an `f64` / `c64` output the proof is the plan: before launching, the plan's
required workspace must be positive, or nothing is enqueued, the rule is recorded as `cuTENSOR
fell back to native 64F at this workspace cap`, and the list advances.

# Other flags

- [`CudaRuntimeFlags::trace_einsum`]: one line to stderr per step and per retry, with the family,
  the dtype, the resolved descriptor, the operand shapes, the planning time (or `hit`), the
  workspace the plan requires and the step's total time (a failed step's line ends with the
  error instead). The line of a multi-step contraction appears once per step; the engine prints
  nothing on success otherwise.
- [`CudaRuntimeFlags::workspace_policy`]: the workspace budget the plans are created within,
  per stream (the default is `Auto { cap: 512 MiB }`; acquired on demand and shared with
  `cutensor_wrap`). A plan that needs more than the budget runs a slower algorithm within it;
  the required size is in the trace line. This is the one flag read by `cutensor_wrap` too.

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
larger extent), otherwise the operand's own strides. Non-negative strides — transposed, strided,
offset views — are served as is, and no operand is copied to make it contiguous. A prepared layout
may carry negative strides (a flipped or stepped view, or a diagonal whose summed stride is
negative); the engine adds no dedicated materialization for it: the descriptor raises
`InvalidValue` (`tensor descriptor: negative stride ...`), the rule walk records that as a
decline, and an exhausted list raises `UnImplemented` (`no serving compute rule`). The output of
the final step is written at the output view's non-negative strides; a negative-stride output is
refused the same way and is never materialized. The stride-0 retry and the mixed-dtype
`ext_tensordot` cast can copy operand data incidentally (see [Layouts and the default
order](#layouts-and-the-default-order)). An operand may not be the output (`einsum_from`
documents it; overlap is not checked).

The [decline ladder](#resolution-and-fallback) is the only retry: the resolved descriptor, then
the strict one, then a layout retry after any decline when at least one prepared operand plan has
a stride-0 broadcast axis. That retry copies **all** operands into contiguous temporaries (not
only the broadcast ones) and attempts the rule once more, so a flipped co-operand can be
materialized and accepted; the output is never copied. A decline enqueues nothing, so a retried
step computes the same answer; an error after the ladder names the step.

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
the promoted type), and the same-dtype step runs. Because the cast of a differing-dtype operand
allocates a dense copy, its negative strides can disappear before the descriptor sees them; an
operand already in the promoted type is borrowed and keeps its strides. The two native cuTENSOR
mixed-storage contractions are not used. [`DeviceExtTensordotAPI`] is the trait behind it.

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

Input operands may have any layout the tensor descriptor accepts: non-negative strides of any
pattern, an offset, an extent-1 axis with stride 0, or a broadcast view with a stride-0 axis of
extent over 1. Rust layouts do carry negative strides — a flipped or stepped view, and a diagonal
whose summed stride may be negative. The entries add no dedicated negative-stride materialization
and never materialize the output: when the library is loaded and a non-empty step carries a
negative stride into descriptor creation, that descriptor raises `InvalidValue` (`tensor
descriptor: negative stride ...`), the rule walk records it as a decline, and an exhausted list
surfaces `UnImplemented` (`... has no serving compute rule (attempted: ...)`) with the descriptor
refusal among its reasons. Only the low-level [`cutensor_wrap`](crate::cutensor_wrap) API surfaces
that descriptor `InvalidValue` directly. Two existing materializations can incidentally copy a
negative input: after a decline on a step where any prepared operand plan has a stride-0 broadcast
axis, the layout retry copies **all** operands into contiguous temporaries (a flipped co-operand
can be accepted; the output is never copied, so a flipped output is still refused); and
mixed-dtype [`rt::ext_tensordot`] casts an operand whose dtype differs from the promoted type into
a dense copy, losing its negative strides, while an operand already in the promoted type is
borrowed and follows the normal refusal. The zero-extent short-circuits noted above run before any
descriptor, so an empty output or a zero-extent summed label returns without that refusal. The
output may be any non-broadcast mutable view of the contraction's shape with non-negative strides
unless a short-circuit returns first. The subscripts name the axes, not their storage order, so an
operand or a given output may be in any order. An allocating entry follows the device default
order for its fresh output and intermediates; a view in another order is a strided output like any
other.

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
[`CudaRuntimeFlags::workspace_policy`]: crate::flags::CudaRuntimeFlags::workspace_policy
