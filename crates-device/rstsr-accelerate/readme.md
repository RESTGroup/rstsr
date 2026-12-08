# RSTSR Apple Accelerate device

This crate enables Apple Accelerate device.

For more information of Apple Accelerate and its usage, we refer to [document of rstsr-accelerate-ffi](https://docs.rs/rstsr-accelerate-ffi/).

Requires macOS 15.0 or later (`BLASSetThreading` / `BLASGetThreading`).

## Threading

Accelerate has no thread-count API: `set_blas_num_threads` maps `1` to the single-threaded model
and any other value to the library's multi-threaded model, per calling thread. The boolean form
`threading::set_parallel(bool)` / `is_parallel()` is the accurate API. See the [`threading`
module](crate::threading) documentation for the full contract — what `DeviceAccelerate::new(n)`
controls, how rstsr itself drives the switch, and the pitfalls of a thread-local model.
