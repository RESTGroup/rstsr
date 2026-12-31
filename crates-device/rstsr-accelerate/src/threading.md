# Apple Accelerate threading contract

## Summary

Apple Accelerate has **no thread-count API** on any macOS version. What it has (macOS 15.0+)
is a **binary, per-thread model switch**: `BLAS_THREADING_MULTI_THREADED` lets the library pick
its own width for each call, and `BLAS_THREADING_SINGLE_THREADED` executes exactly one thread.
The model is stored per thread (thread-local), takes effect on the next call in both
directions, and never touches other threads. The only process-wide knob is the environment
variable `VECLIB_MAXIMUM_THREADS` (a one-shot cap; see below).

`rstsr-accelerate` maps this switch onto `BlasThreadAPI` as described in [API](#api); everything
`DeviceAccelerate` inherits from `DeviceCpuRayon` (the rayon pool, `new(n)`) governs rstsr's own
parallelism and, indirectly, the model Accelerate gets (see [How rstsr drives the
switch](#how-rstsr-drives-the-switch)).

## API

| call | effect |
|---|---|
| `threading::set_parallel(true)` | `BLASSetThreading(MULTI_THREADED)` on the calling thread |
| `threading::set_parallel(false)` | `BLASSetThreading(SINGLE_THREADED)` — exactly one thread |
| `threading::is_parallel()` | `BLASGetThreading() == MULTI_THREADED` |
| `threading::set_num_threads(n)` | `n == 1` → single; `n == 0` or `n >= 2` → multi |
| `threading::get_num_threads()` | `BLASGetThreading()` as `usize`: `1` single, `0` multi |
| `threading::with_num_threads(n, f)` | save, set, `f`, restore (not restored on panic) |
| `device.set_blas_num_threads(n)` / `.with_blas_num_threads(n, f)` | same, through the trait |

`set_parallel` / `is_parallel` are the **accurate API** — a boolean is all Accelerate can
honor. The `*_num_threads` forms exist for parity with the other device crates and because
rstsr's internal code calls them. `get_num_threads` returns a **model, not a count**: `0`
multi means "the library decides" (its width varies per call and saturates far below the core
count — see the table below), never "zero threads" nor the machine's core count. The model
round-trips exactly through a save/restore, which is what `with_num_threads` needs.

To confine one region (matmul excepted; see below): `device.with_blas_num_threads(1, || ...)` or
`threading::with_num_threads(1, || ...)`. To confine a whole thread permanently, call
`threading::set_parallel(false)` on it once.

## How rstsr drives the switch

By default rstsr's internal parallel code passes a **pool width** — the rayon pool's thread count — into
these APIs, so the model follows the device's rayon configuration automatically (an explicit outer
`with_blas_num_threads` pin overrides this for linalg `ref_impl` calls, not for matmul):

| context | width passed | Accelerate model |
|---|---|---|
| top-level matmul / gemv / unpinned linalg on `DeviceAccelerate::new(0)` or `new(n >= 2)` | pool width (`>= 2`) | multi |
| top-level calls on `DeviceAccelerate::new(1)` | `1` | single |
| inside a rayon region without a pin (parallel iterators, nested pools) | `1` | single |
| each slice of the batched "parallel outer, sequential matmul" path | `1` | single |
| user-level `with_blas_num_threads(1, ‖ expr)` around top-level matmul / gemv / raw drivers | overridden by the inner wrapper (it sets the pool width first) | **multi** — pre-existing on every backend |
| user-level `with_blas_num_threads(1, ‖ expr)` around BLAS linalg `ref_impl` calls | `1` (the pin wins over pool width) | single |

The practical consequences:

- `DeviceAccelerate::new(1)` is the **top-level serial switch**: every BLAS-backed call made
  from a plain thread is single-threaded.
- Inside a rayon region, BLAS calls are always single-threaded; batch parallelism comes from
  rayon, not from Accelerate. This is exactly the nesting that prevents rayon × BLAS
  oversubscription — measured on the machine that produced this contract, a rayon pool of 4
  workers each confining its own BLAS calls lands at ~368 % CPU process-wide, against 823 %
  with 12 hot BLAS threads when uncontrolled, and the main thread keeps its own model
  afterwards.
- A user-level `with_blas_num_threads(1, ..)` wrapped around a top-level matmul call
  does **not** confine it: the internal matmul wrapper runs first and sets the pool width. This is
  pre-existing behaviour on every rstsr BLAS backend, not specific to Accelerate; use
  `new(1)` (or a narrow pool) for top-level matmul confinement. BLAS linalg `ref_impl` calls,
  like raw drivers, do honor that wrapper.

## Observed widths

Widths Accelerate chose on a 12-core M4 Pro (macOS 26.5), FP64 `dgemm`, one caller — an
**observation**, not a contract; expect it to vary across macOS versions and matrices:

| n | threads under multi | speed-up over single |
|--:|--:|--:|
| 512 | 1 | 1.8× |
| 1024 | 3 | 1.8× |
| 2048 | 4 | 2.0× |
| ≥ 3000 | 4 | ~2.1× |

Two things to note: small problems get **one thread** even in the multi model (a real effect on
small rstsr contractions), and FP64 `dgemm` is bandwidth-bound well before 4 threads, so the
ceiling is low regardless of the core count.

## Hazards

1. **Thread-locality is not inherited.** The thread that sets the model must be the thread that
   makes the call. Inside a rayon worker that holds naturally; a *nested* pool spawned inside a
   confined worker gets fresh threads at the default (multi) model, and the confinement
   silently disappears.
2. **A panic leaks the model into the pool.** `with_num_threads` restores only on normal
   return — like every rstsr backend. A panicking task leaves `SINGLE` set on its rayon worker,
   which is then reused: later, unrelated tasks on that worker run single-threaded. Check
   `is_parallel()` after catching a panic if the process mixes confined and unconfined regions.
3. **The setter can fail.** `BLASSetThreading` returns `-1` when the platform has no switch
   (macOS < 15.0). This crate logs one diagnostic line and panics: the caller asked for a model
   and did not get one.
4. **`get_num_threads` is a model, not a count.** `0` multi says nothing about the width of the
   next call. Never compute with it.
5. **Multi does not mean "all cores".** The library picks its own width (see the table above);
   no API exists to raise or lower it. A caller that needs an exact width `n > 1` must own the
   tiling — split the operation into `n` single-threaded calls.

## `VECLIB_MAXIMUM_THREADS`

The environment variable `VECLIB_MAXIMUM_THREADS` is a process-wide **cap**, read **once** at
the first Accelerate call in the process; `setenv` after that is ignored. Only the value `1`
changes behaviour (serial Accelerate for the whole process); values `> 1` are a ceiling that
the library's own heuristic already undershoots. This variable and
`DeviceAccelerate::new(1)`-style confinement are independent; the variable cannot be used to
*raise* the width.

## Porting notes (from OpenBLAS / MKL / AOCL)

- `set_blas_num_threads(1)` and `with_blas_num_threads(1, ..)` translate 1:1 — single-threaded
  is exact and dynamic on all four backends.
- An exact `n > 1`, reading `get_blas_num_threads()` as a width, and config-style queries
  (`openblas_get_config`, `MKL_Get_Max_Threads`) do **not** translate; there is no counterpart.
- MKL's `*_Local`, BLIS's `*_local` and this crate's switch are all thread-local; OpenBLAS's
  setter is process-global — Accelerate behaves like the former.

## Platform floor

`BLASSetThreading` / `BLASGetThreading` require **macOS 15.0 or later**. Statically linked
builds fail at load time (dyld) on older systems; with the `dynamic_loading` feature the loader
panics with a message (`BLASGetThreading` not found). Below the floor the setter panic above is
unreachable — the library itself cannot be loaded. The new LAPACK interface itself is available
since macOS 13.3, but this crate's default feature set includes `thread_api`, so the crate's
floor is 15.0.
