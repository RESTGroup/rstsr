Optional hipTensor `einsum` and `tensordot` entries for
[`DeviceHip`](crate::DeviceHip). The subscript parser, contraction planner,
layout handling, and per-ordinal plan cache are shared with the CUDA backend;
the execution layer uses hipTensor through hiprc's compatibility mapping.

Availability is a runtime property of the installed library and device. HIP
probes a minimal f32 contraction plan once per ordinal. An unavailable probe
makes every tensor entry decline with `UnImplemented` before changing outputs;
there is no host fallback. Capability reporting uses the same verdict.

The shared layout rules apply: rust layouts may carry negative strides (flipped
or stepped views, or a diagonal's summed stride), but the entries add no
dedicated materialization for them. A negative-stride operand or output reaches
the tensor descriptor, whose `tensor descriptor: negative stride ...` refusal
the engine records as a decline; an exhausted rule list surfaces `UnImplemented`
(`no serving compute rule`), while the low-level `cutensor_wrap` API returns
that `InvalidValue` directly. The stride-0 broadcast retry can copy all operands
on a decline and accept a negative operand (the output is never copied), and mixed-dtype
`ext_tensordot` can copy a differing-dtype operand through its cast. Zero-extent
short-circuits run before descriptors, and there is no fallback engine.

```rust
use rstsr::prelude::*;
use rstsr::hip::prelude::*;

if !std::panic::catch_unwind(hip::is_available).unwrap_or(false) { return; }
if !hip::cutensor_wrap::handle::is_available() { return; }
let device = DeviceHip::new(0);
let a = rt::tensor_from_nested!([[1.0f32, 2.0], [3.0, 4.0]], &device);
let b = rt::tensor_from_nested!([[1.0f32, 0.0], [1.0, 1.0]], &device);
let c = rt::hip::einsum("ij,jk->ik", [&a, &b], true, None);
# assert_eq!(c.to_vec(), vec![3.0, 2.0, 7.0, 4.0]);
```

See the [crate support statement](crate) for the tested gfx1201 result and the
compute-descriptor differences. This page makes no universal hardware claim.
