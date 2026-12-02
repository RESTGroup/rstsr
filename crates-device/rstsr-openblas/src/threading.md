# OpenBLAS threading contract

`rstsr-openblas` controls the thread count of the linked OpenBLAS through the
functions in this module.  On an OpenMP build the thread count is an OpenMP
internal control variable (ICV), which is **per calling thread**.  OpenBLAS
0.3.34 and later also has a process-wide **pin** set by an explicit
`openblas_set_num_threads*` call.  The pin and the OpenMP team are independent
settings, and a mismatch between them can hang the process.

This page is the contract for callers of this module and for applications that
call OpenBLAS directly.

## The contract

Let

- `P` be the effective value passed to `openblas_set_num_threads(P)` (also
  `openblas_set_num_threads_` or `openblas_set_num_threads_local`), and
- `T` be the actual OpenMP team size when a threaded OpenBLAS routine launches
  its workers.

A threaded level-3 call launches `Q <= P` queue positions (`Q` is reduced for
small matrices; `Q = 1` is serial).  The workers synchronize per position.  If
`T < Q`, some positions never run and the call spins forever in
`inner_thread` (OpenBLAS issue #5806).

The simple sufficient invariant is:

> **If any code in the process calls `openblas_set_num_threads*(P)`, every
> subsequent threaded OpenBLAS call must run with an OpenMP team of at least
> the current pinned value `P`.**

The pin is an **upper bound** on the number of workers OpenBLAS launches, but a
**lower bound** on the OpenMP team that must be available.  Do not reverse this:
a pin of 4 with a team of 2 deadlocks (the team is narrower than the pin), while
a pin of 4 with a team of 16 is safe; the extra threads idle.

If you cannot guarantee `T >= P`, do not call `openblas_set_num_threads*` at
all.  Control the thread count with `OMP_NUM_THREADS` / `omp_set_num_threads`
or with this module's `set_num_threads` / `with_num_threads` instead.
`OPENBLAS_NUM_THREADS` and the other OpenBLAS environment variables do not set
the pin; only the explicit setter does.  `openblas_set_num_threads_local` is
part of that family: in 0.3.34 it also sets the process-wide pin, so it is not
a per-thread escape.

The setter does **not** call `omp_set_num_threads`.  For example,
`openblas_set_num_threads(4)` with `OMP_NUM_THREADS=1` leaves `P = 4` and
`T = 1`; a large enough GEMM hangs.  `OMP_NUM_THREADS=16` followed by
`openblas_set_num_threads(4)` is safe (`T = 16 >= P = 4`).

### What can make `T` smaller than `P`

- `OMP_NUM_THREADS` or a direct `omp_set_num_threads` call is smaller than `P`.
- The OpenBLAS call is made inside an OpenMP parallel region and nested
  parallelism is disabled (the default): the nested team is 1.
- `OMP_THREAD_LIMIT` is smaller than `P`, or smaller than `Q`.  This can hang
  even without a pin, and also on OpenBLAS 0.3.28.
- The calling thread has a narrow ICV.  ICVs are per-thread while the pin is
  process-wide, so a worker thread set to 1 can hang while the main thread is
  fine.
- `OMP_DYNAMIC` or thread-creation limits reduce the team below `Q`.

`OMP_ADAPTIVE=1` is an OpenBLAS-specific setting that makes OpenBLAS pass
`num_threads(Q)` to the parallel region.  It overrides the ICV for the ordinary
case, but it cannot override `OMP_THREAD_LIMIT` or nested serialization, so it
is not a general guarantee.

### What does not cause this deadlock

- Never calling `openblas_set_num_threads*`: the pin flag stays clear and
  `num_cpu_avail` follows the ICV.  (The `OMP_THREAD_LIMIT` case above is a
  separate queue/team mismatch and can still stall.)
- `P <= T`, including a team wider than the pin.
- `Q <= T` because the matrix is small enough that OpenBLAS reduces the queue
  count to 1 or to a value the team can cover.  Do not use a small GEMM to
  validate the contract: a 64x64 GEMM can complete with `T = 1` and `P = 4`
  while a 128x128 or larger GEMM hangs.
- A pthread build: it has no OpenMP team/ICV mismatch.  (OpenBLAS 0.3.28
  pthread has an unrelated workspace bug when raising the count to 14 or more;
  use 0.3.29+ if you need an old baseline.)
- OpenBLAS before 0.3.34: there is no pin flag, and `num_cpu_avail` follows the
  ICV, so the explicit setter has little effect on an OpenMP build.

## What this module's guard does

On an OpenMP build, `set_num_threads(n)`:

1. reads the pin if it can resolve `blas_is_num_threads_set_explicitly`;
2. if a pin `P` exists and `n != P`, uses `max(n, P)` and warns once (a narrower
   request is widened; a wider request leaves the OpenMP team wider, but
   OpenBLAS still uses at most `P` workers);
3. calls `omp_set_num_threads` with the result for the calling thread.

This protects only calls that go through this module after the pin was set.  It
does **not** protect:

- a direct `cblas_*` or LAPACK call that does not go through `set_num_threads`
  (including one made after a pin set by threadpoolctl or another library);
- an `omp_set_num_threads` call made directly by the application or another
  library;
- a nested parallel region (`omp_set_num_threads(P)` does not enable nesting);
- `OMP_THREAD_LIMIT` below `P` (`omp_set_num_threads` cannot raise the limit);
- macOS with the stock OpenBLAS 0.3.34 dylib, where the pin symbol is hidden
  (see below).

`get_num_threads()` returns the calling thread's OpenMP ICV on an OpenMP build;
it is not the OpenBLAS pin and not necessarily the width OpenBLAS will use.  On
a pthread build it returns `openblas_get_num_threads()`.  Do not use it to
detect a pin.

## macOS

The stock macOS dylib is linked with an exported-symbol list (`osx.def`) that
does not include `blas_is_num_threads_set_explicitly`.  The symbol is present
as a local symbol, but `dlsym(RTLD_DEFAULT, ...)` cannot see it, so the guard is
inert with the stock OpenBLAS 0.3.34 build.  In that case `set_num_threads(n)`
simply sets the OpenMP ICV to `n`; if a pin `P > n` exists, a later large
enough OpenBLAS call can hang.

The same applies to a pin set by any other component in the process, not only
by your own code.  On macOS, either:

- do not call `openblas_set_num_threads*` anywhere in the process, or
- keep the OpenMP team at least as wide as the pinned value (and avoid nested
  OpenBLAS calls and `OMP_THREAD_LIMIT < P`), or
- use a pthread build of OpenBLAS, where this OpenMP pin does not exist.

The guard is a best-effort convenience, not a substitute for the contract.

## A caller checklist

1. Prefer not to call `openblas_set_num_threads*` anywhere in the process.
2. If something may pin OpenBLAS (your code, threadpoolctl, a numerics
   library), keep the OpenMP team at least as wide as that pin at every
   threaded OpenBLAS call.
3. Do not narrow the team after the pin with `omp_set_num_threads` or
   `with_num_threads` unless the result is still `>= P`.
4. Do not call threaded OpenBLAS from inside an OpenMP parallel region while a
   pin is set, unless nested parallelism is enabled with enough threads.
5. Keep `OMP_THREAD_LIMIT >= P` (and `>= Q`), even without a pin.
6. On macOS, assume the guard cannot see the pin and follow 1-5 strictly.

## Examples

These are raw OpenBLAS sequences.  On Linux, calls through this module's
`set_num_threads` may be widened by the guard; the examples assume the guard
did not run or could not see the pin (as on macOS).

```text
OMP_NUM_THREADS=16, openblas_set_num_threads(4), 1024x1024 GEMM  -> safe
OMP_NUM_THREADS=1,  openblas_set_num_threads(4), 1024x1024 GEMM  -> hangs
OMP_NUM_THREADS=12, openblas_set_num_threads(16), 1024x1024 GEMM -> hangs
openblas_set_num_threads(16), omp_set_num_threads(2), 1024x1024  -> hangs
openblas_set_num_threads(16), omp_set_num_threads(16), 1024x1024 -> safe
pin 4, call inside `omp parallel` with default nesting          -> hangs
pin 4, OMP_THREAD_LIMIT=2, 1024x1024 GEMM                       -> hangs
pin 4, OMP_NUM_THREADS=12, 1024x1024 GEMM                       -> safe
```

## See also

- OpenBLAS issue #5806: <https://github.com/OpenMathLib/OpenBLAS/issues/5806>
- OpenBLAS `common_thread.h` (`num_cpu_avail`) and
  `driver/level3/level3_thread.c` (`inner_thread`).
