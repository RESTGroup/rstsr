//! The in-place conjugate-transpose kernel: the square matrix buffer of `a`
//! turned into its own conjugate transpose (`a ← aᴴ`), stride-aware, with the
//! conjugation the identity for the real dtypes. It is the row-major
//! `jobz = 'V'` fix-up of `eigh`: served through the `potrf` `uplo` flip, the
//! library writes the eigenvectors of the conjugate matrix, which the buffer
//! reads transposed; this pass restores them.

use crate::device::DeviceCuda;
use crate::dtype::{is_complex_cname, CudaDType};
use crate::kernel::FlatLaunch;
use crate::prelude_dev::*;

/// The in-place exchange `a ← aᴴ`, one thread per element over the whole
/// matrix: the lower triangle swapped with the upper, the diagonal
/// conjugated. Launch-bound sizes only (the tiled entry below takes over
/// from `TILED_FROM`).
const FLAT_BODY: &str = r#"
extern "C" __global__ void rstsr_linalg_conj_transpose_inplace_flat(@T@* data,
    rstsr_usz n, rstsr_usz stride_row, rstsr_usz stride_col)
{
    for (rstsr_usz k = (rstsr_usz)blockIdx.x * blockDim.x + threadIdx.x; k < n * n;
         k += (rstsr_usz)gridDim.x * blockDim.x) {
        rstsr_usz i = k / n;
        rstsr_usz j = k - i * n;
        @T@* p = data + i * stride_row + j * stride_col;
        if (j > i) {
            @T@* q = data + j * stride_row + i * stride_col;
            @T@ t = *p;
            *p = @CONJ@(*q);
            *q = @CONJ@(t);
        } else if (j == i) {
            *p = @CONJ@(*p);
        }
    }
}
"#;

/// The tiled exchange: the matrix in 32 × 32 tiles, one block per tile
/// pair. A block reads its two tiles coalesced into shared memory (the
/// `+ 1` pad keeps the banks conflict-free) and writes both back
/// transposed, so every global access is a full line on each side — the
/// scattered column access of the flat form is what kept that one at half
/// the bandwidth. A diagonal block transposes its single tile in place.
/// Measured on an RTX 5070 Laptop at 4096² (µs): flat 2093, this 834,
/// a same-size clone 829 (f64); 3541 / 1654 / 1677 (c64).
const TILED_BODY: &str = r#"
#define RSTSR_TILE 32
extern "C" __global__ void rstsr_linalg_conj_transpose_inplace_tiled(@T@* data,
    rstsr_usz n, rstsr_usz stride_row, rstsr_usz stride_col)
{
    __shared__ @T@ tile_a[RSTSR_TILE][RSTSR_TILE + 1];
    __shared__ @T@ tile_b[RSTSR_TILE][RSTSR_TILE + 1];
    rstsr_usz bi = blockIdx.y, bj = blockIdx.x;
    rstsr_usz r0 = bi * RSTSR_TILE, c0 = bj * RSTSR_TILE;
    rstsr_usz tx = threadIdx.x, ty = threadIdx.y;
    rstsr_usz r = r0 + ty, c = c0 + tx;
    if (bi == bj) {
        if (r < n && c < n) tile_a[ty][tx] = data[r * stride_row + c * stride_col];
        __syncthreads();
        if (r < n && c < n)
            data[(r0 + tx) * stride_row + (c0 + ty) * stride_col] = @CONJ@(tile_a[ty][tx]);
    } else if (bi < bj) {
        if (r < n && c < n) tile_a[ty][tx] = data[r * stride_row + c * stride_col];
        if (r < n && c < n) tile_b[ty][tx] = data[c * stride_row + r * stride_col];
        __syncthreads();
        if (r < n && c < n) data[r * stride_row + c * stride_col] = @CONJ@(tile_b[ty][tx]);
        if (r < n && c < n) data[c * stride_row + r * stride_col] = @CONJ@(tile_a[ty][tx]);
    }
}
"#;

/// Threads per block of the flat entry.
const BLOCK: usize = 256;
/// The tile side of the tiled entry.
const TILE: usize = 32;
/// Below this order the flat entry runs: one or a few tiles, where the
/// block's barrier costs more than the coalescing saves (n = 64: flat 1.6 µs,
/// tiled 2.3 µs; at 1024 the tiled entry is ahead).
const TILED_FROM: usize = 64;
/// Grid cap of the flat entry; the grid-stride loop covers anything larger.
const MAX_BLOCKS: usize = 1 << 20;

/// `a ← aᴴ` in place on the square matrix buffer of `a` (its own strides; a
/// real dtype conjugates by identity). Enqueues only; nothing waits.
pub(crate) fn transpose_conj_in_place<T: CudaDType>(
    device: &DeviceCuda,
    a: TensorView<'_, T, DeviceCuda, Ix2>,
) -> Result<()> {
    let n = a.nrow();
    rstsr_assert_eq!(n, a.ncol(), InvalidLayout, "the conjugate transpose requires a square matrix")?;
    if n == 0 {
        return Ok(());
    }
    let stride = a.layout().stride();
    let ptr = a.as_ptr() as u64;
    let (sr, sc) = (stride[0] as u64, stride[1] as u64);
    if n < TILED_FROM {
        let f = function::<T>(device, false)?;
        let grid = (n * n / BLOCK + 1).min(MAX_BLOCKS) as u32;
        // SAFETY: `a` is a live view; the launch orders on `exec` only
        FlatLaunch::new(device.stream(), &f, 0)
            .explicit_shape((grid, 1, 1), (BLOCK as u32, 1, 1))
            .arg_u64(ptr)
            .arg_u64(n as u64)
            .arg_u64(sr)
            .arg_u64(sc)
            .launch()
    } else {
        let f = function::<T>(device, true)?;
        let tiles = n.div_ceil(TILE) as u32;
        // half of the blocks (the lower tile pairs) return at once; the
        // diagonal is handled by the block (i, i)
        // SAFETY: `a` is a live view; the launch orders on `exec` only
        FlatLaunch::new(device.stream(), &f, 0)
            .explicit_shape((tiles, tiles, 1), (TILE as u32, TILE as u32, 1))
            .arg_u64(ptr)
            .arg_u64(n as u64)
            .arg_u64(sr)
            .arg_u64(sc)
            .launch()
    }
}

/// The compiled entry, interned per dtype on the ordinal (no source hashing
/// on the call path); `tiled` picks the entry.
fn function<T: CudaDType>(device: &DeviceCuda, tiled: bool) -> Result<std::sync::Arc<cudarc::driver::CudaFunction>> {
    let conj = if is_complex_cname(T::CNAME) { "rstsr_cconj" } else { "" };
    let (name, body) = if tiled {
        ("rstsr_linalg_conj_transpose_inplace_tiled", TILED_BODY)
    } else {
        ("rstsr_linalg_conj_transpose_inplace_flat", FLAT_BODY)
    };
    crate::kernels::elementwise::planned_function(device, name, T::INCLUDES, &format!("{}|{conj}", T::CNAME), || {
        body.replace("@T@", T::CNAME).replace("@CONJ@", conj)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use num::Complex;

    /// Row-major logical host values of a CUDA tensor (the house D2H gather).
    fn host_nd<'a, T, Tr, B, D>(t: &TensorAny<Tr, T, B, D>) -> Vec<T>
    where
        T: Clone + Send + Sync + 'static,
        Tr: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
        D: DimAPI,
        B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
    {
        let contig = t.to_contig(RowMajor);
        DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap()
    }

    /// Render with real substitutions and read it: the real dtypes must take
    /// the identity path (their source cannot name a function the complex
    /// header does not bring), the complex ones the conjugate at every
    /// conjugation site, and nothing may stay unsubstituted.
    #[test]
    fn rendered_source_is_complete() {
        for (cname, complex) in [("double", false), ("rstsr_c64", true)] {
            let conj = if complex { "rstsr_cconj" } else { "" };
            for body in [FLAT_BODY, TILED_BODY] {
                let body = body.replace("@T@", cname).replace("@CONJ@", conj);
                let src = crate::kernel::assemble_source(&[], &body);
                assert!(!body.contains('@'), "{cname}: unsubstituted token");
                let sites = if body.contains("RSTSR_TILE") { TILED_BODY } else { FLAT_BODY }.matches("@CONJ@").count();
                let calls = src.matches("rstsr_cconj(").count();
                assert_eq!(calls, if complex { sites } else { 0 }, "{cname}: {calls} conjugate calls, {sites} sites");
            }
        }
    }

    /// A padded leading dimension: the strides are the caller's, so both
    /// entries must read the logical matrix through them (the `ld > n` branch
    /// of the builders serves a padded block in place).
    #[test]
    fn conj_transpose_honours_the_strides() {
        if !crate::registry::is_available() {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
        use rstsr::prelude::*;
        let device = DeviceCuda::new(0);
        for &(n, ld) in &[(9usize, 13usize), (100, 104)] {
            let data: Vec<f64> = (0..n * ld).map(|k| (k as f64) * 0.25 - 1.0).collect();
            let mut block = rt::asarray((data, [n, ld].f(), &device)).into_dim::<Ix2>();
            let before = host_nd(&block);
            let slot = block.i_mut((..n, ..n)).into_dim::<Ix2>();
            transpose_conj_in_place(&device, slot.view()).rstsr_unwrap();
            drop(slot);
            let after = host_nd(&block);
            let mut max_err = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    max_err = max_err.max((after[i * ld + j] - before[j * ld + i]).abs());
                }
            }
            assert!(max_err < 1e-15, "padded slot n = {n}, ld = {ld}: {max_err}");
        }
    }

    /// The logical matrix must read `aᴴ`: element `(i, j)` gains `conj` of the
    /// original `(j, i)`, in both matrix orders (the strides differ, the
    /// semantics do not) and for the real and complex dtypes; the sizes cover
    /// the flat entry, the tile margins (orders off the 32 grid) and a large
    /// matrix deep in the tiled regime.
    #[test]
    fn conj_transpose_matches_the_host() {
        if !crate::registry::is_available() {
            eprintln!("skipping: no CUDA device visible");
            return;
        }
        use rstsr::prelude::*;
        let device = DeviceCuda::new(0);
        for &n in &[1usize, 2, 3, 17, 63, 64, 65, 96, 257, 2048] {
            for order in [RowMajor, ColMajor] {
                let layout = match order {
                    RowMajor => [n, n].c(),
                    ColMajor => [n, n].f(),
                };
                let data: Vec<f64> = (0..n * n).map(|k| (k as f64) * 0.5 - 3.0).collect();
                let a = rt::asarray((data, layout, &device));
                let before = host_nd(&a);
                transpose_conj_in_place(&device, a.view().into_dim::<Ix2>()).rstsr_unwrap();
                let after = host_nd(&a);
                for i in 0..n {
                    for j in 0..n {
                        let got = after[i * n + j];
                        let want = before[j * n + i];
                        assert!((got - want).abs() < 1e-12, "f64 n = {n} {order:?} ({i}, {j}): {got} vs {want}");
                    }
                }
            }
            let data: Vec<Complex<f64>> =
                (0..n * n).map(|k| Complex::new(k as f64 - 2.0, (k as f64) * 0.25 + 1.0)).collect();
            let a = rt::asarray((data, [n, n].c(), &device));
            let before = host_nd(&a);
            transpose_conj_in_place(&device, a.view().into_dim::<Ix2>()).rstsr_unwrap();
            let after = host_nd(&a);
            for i in 0..n {
                for j in 0..n {
                    let got = after[i * n + j];
                    let want = before[j * n + i].conj();
                    assert!((got - want).norm() < 1e-12, "c64 n = {n} ({i}, {j}): {got} vs {want}");
                }
            }
        }
    }
}
