Optional hipTensor `einsum` and `tensordot` entries for
[`DeviceHip`](crate::DeviceHip). The subscript parser, contraction planner,
layout handling, and per-ordinal plan cache are shared with the CUDA backend;
the execution layer uses hipTensor through hiprc's compatibility mapping.

Availability is a runtime property of the installed library and device. HIP
probes a minimal f32 contraction plan once per ordinal. An unavailable probe
makes every tensor entry decline with `UnImplemented` before changing outputs;
there is no host fallback. Capability reporting uses the same verdict.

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
