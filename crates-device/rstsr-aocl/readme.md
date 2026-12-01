# RSTSR AOCL device

This crate enables AMD AOCL device.

For more information of AMD AOCL and its usage, we refer to [document of rstsr-aocl-ffi](https://docs.rs/rstsr-aocl-ffi/).

## Threading

`set_blas_num_threads` / `with_blas_num_threads` use the thread-local BLIS entry
point `bli_thread_set_num_threads_local`, as MKL uses `MKL_Set_Num_Threads_Local`:
a setting only applies to the BLAS calls made by the calling thread and leaves
every other thread (including the main thread) untouched, so nested rayon pools
can each size their own calls. This needs a BLIS build that exports the symbol
(AOCL 5.3 does; a BLIS without it fails to link); `bli_thread_set_num_threads`
is process-global and is not used — do not mix it in the same process.

On exit, `with_blas_num_threads` re-establishes the previous value as the
thread's own setting. `bli_thread_reset()` would clear the override, but it
drops the thread's whole runtime setting back to the process template (losing
an earlier deliberate `set_blas_num_threads` on that thread), so it is not used
for the restore.

A thread without a stored width takes it from OpenMP (`OMP_NUM_THREADS`, or
`omp_set_num_threads`) and follows that live; `BLIS_NUM_THREADS`, a BLIS setter
on the thread, or a `bli_thread_set_num_threads` elsewhere before the thread's
first BLIS call stores one, after which AOCL ignores `omp_set_num_threads` on
that thread until `bli_thread_reset()`.
