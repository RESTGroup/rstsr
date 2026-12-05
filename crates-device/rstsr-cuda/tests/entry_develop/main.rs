//! CUDA development tests: device plumbing, kernels, matmul/einsum drivers, pinned memory and
//! elementwise families. These are backend/hardware checks written while developing the CUDA
//! backend, not the shared `core_func` conformance body; add new CUDA development tests here.

mod test_allclose;
mod test_cusolver_wrap;
mod test_cutensor_wrap;
mod test_device_basic;
mod test_einsum;
mod test_kernels;
mod test_linalg_builders;
mod test_linalg_entries;
mod test_matmul_forms;
mod test_matmul_modes;
mod test_matmul_naive;
mod test_matmul_tiled;
mod test_ops_wave;
mod test_pinned;
mod test_tri;
