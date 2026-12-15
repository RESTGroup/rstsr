//! HIP-only diagonal canonicalization for the complex Hermitian eigensolvers.
//!
//! LAPACK ignores the imaginary parts of the diagonal of a Hermitian input.
//! hipSOLVER's complex D&C eigensolvers do not, so a nonzero diagonal
//! imaginary part changes their results. Zero it on the device before the
//! routine sees the operand; no host read or wait is involved.

use crate::device::DeviceCuda;
use crate::dtype::{is_complex_cname, CudaDType};
use crate::kernel::{assemble_source, make_key, FlatLaunch};
use crate::prelude_dev::*;

const BLOCK: usize = 256;
const MAX_BLOCKS: usize = 1 << 20;

const DIAG_BODY: &str = r#"
extern "C" __global__ void rstsr_eigh_zero_diag_imag(@T@* a, rstsr_usz n, rstsr_usz ld)
{
    for (rstsr_usz i = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (rstsr_usz)gridDim.x * blockDim.x) {
        a[i * ld + i].im = 0;
    }
}
"#;

/// Zero the imaginary part of the diagonal of a live packed complex matrix.
///
/// # Safety
/// `a` must be a live `n x n` matrix with leading dimension `ld` on the
/// device's stream. Real dtypes are a no-op.
#[cfg(rstsr_hip)]
pub(crate) unsafe fn zero_diagonal_imag<T: CudaDType>(
    device: &DeviceCuda,
    a: *mut T,
    n: usize,
    ld: usize,
) -> Result<()> {
    if n == 0 || !is_complex_cname(T::CNAME) {
        return Ok(());
    }
    let src = assemble_source(T::INCLUDES, &DIAG_BODY.replace("@T@", T::CNAME));
    let key = make_key(device.ordinal_obj(), "rstsr_eigh_zero_diag_imag", &src, &[])?;
    let f = device.ordinal_obj().kernel_function(&key)?;
    let grid = n.div_ceil(BLOCK).min(MAX_BLOCKS).max(1) as u32;
    // the caller guarantees the pointer and extents; the launch orders on the
    // device stream before the subsequent eigensolver call
    FlatLaunch::new(device.stream(), &f, 0)
        .explicit_shape((grid, 1, 1), (BLOCK as u32, 1, 1))
        .arg_u64(a as u64)
        .arg_u64(n as u64)
        .arg_u64(ld as u64)
        .launch()
}
