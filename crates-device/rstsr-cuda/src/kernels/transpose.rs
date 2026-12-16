//! The relayout kernel of the row-major bridge (`linalg::layout`): one 2-D
//! block copied between two storages of the **same logical content**, each
//! side through its own (row, column) strides. It is what the CPU bridges of
//! `lapack/` do with `orderchange_out_{r2c,c2r}_ix2`: a row-major operand
//! becomes a column-major scratch holding the same matrix (the pack), and
//! the routine's column-major output becomes the same matrix in the caller's
//! row-major buffer (the unpack). The transposition lives in the strides,
//! not in the element mapping.

use crate::device::DeviceCuda;
use crate::dtype::CudaDType;
use crate::kernel::{order_input, order_output, FlatLaunch};
use crate::linalg::info::InfoRule;
use crate::prelude_dev::*;
#[cfg(rstsr_hip)]
#[allow(unused_imports)]
use hiprc::import_as_cuda as cudarc;

/// One 32 × 32 tile per block: read through the source strides into shared
/// memory (the `+ 1` pad keeps the banks conflict-free), write each element
/// back at its own `(r, c)` through the destination strides. Either side may
/// be the fast one; the tile makes both passes sector-sequential whichever.
const BODY: &str = r#"
#define RSTSR_TILE 32
// the write-back of a bridged call: skipped when the routine's `info` says
// the call failed (the CPU thunk's early return, read on the device);
// `negative_only` is the routine's rule, as in the poison kernel
extern "C" __global__ void rstsr_relayout2d(@T@* out, const @T@* in,
    rstsr_usz nrow, rstsr_usz ncol,
    rstsr_usz out_stride_row, rstsr_usz out_stride_col,
    rstsr_usz in_stride_row, rstsr_usz in_stride_col, const int* info, int negative_only)
{
    if (info != 0 && (negative_only ? (info[0] < 0) : (info[0] != 0))) {
        return;
    }
    __shared__ @T@ tile[RSTSR_TILE][RSTSR_TILE + 1];
    rstsr_usz r0 = (rstsr_usz)blockIdx.y * RSTSR_TILE;
    rstsr_usz c0 = (rstsr_usz)blockIdx.x * RSTSR_TILE;
    rstsr_usz tx = threadIdx.x, ty = threadIdx.y;
    // `tx` is a source column while reading
    rstsr_usz r = r0 + ty, c = c0 + tx;
    if (r < nrow && c < ncol) {
        tile[ty][tx] = in[r * in_stride_row + c * in_stride_col];
    }
    __syncthreads();
    // `tx` is a destination row while writing; the tile entry read by the
    // mirrored thread holds this element at its own (r, c)
    r = r0 + tx, c = c0 + ty;
    if (r < nrow && c < ncol) {
        out[r * out_stride_row + c * out_stride_col] = tile[tx][ty];
    }
}
"#;

/// The tile side; `blockIdx.y` is capped at 65535 tiles of this many rows.
const TILE: usize = 32;
const MAX_TILES_Y: usize = 65535;

/// `out(r, c) ← in(r, c)` for a logical `[nrow, ncol]` block, each side
/// through its own (row, column) strides from its own base offset — a
/// relayout, not a transpose. Enqueues only; nothing waits. With `info`, the
/// copy is a write-back that the routine's failed `info` cancels ([`InfoRule`]
/// says what a failure is: any nonzero, or a negative value — read on the
/// device, in stream order after the routine). The row count is limited to
/// `65535 · 32` by the grid; a taller operand (the bridge also serves the
/// general-class `getrf`/`geqrf`/`gesvd`) is refused with `InvalidLayout`
/// rather than silently truncated.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relayout2d<T>(
    device: &DeviceCuda,
    out: &mut CudaBuffer<T>,
    out_offset: usize,
    out_strides: [usize; 2],
    input: &CudaBuffer<T>,
    in_offset: usize,
    in_strides: [usize; 2],
    shape: [usize; 2],
    info: Option<(&CudaBuffer<i32>, InfoRule)>,
) -> Result<()>
where
    T: CudaDType,
{
    let [nrow, ncol] = shape;
    if nrow == 0 || ncol == 0 {
        return Ok(());
    }
    rstsr_assert!(
        nrow <= MAX_TILES_Y * TILE,
        InvalidLayout,
        "relayout2d: {} rows exceed the grid's {}-row limit",
        nrow,
        MAX_TILES_Y * TILE
    )?;
    let f = function::<T>(device)?;
    let exec = device.stream();
    // both operands' allocation streams before the launch, the destination's
    // published for host reads after it (no-ops on the allocation stream)
    let _go = order_input(out, exec)?;
    let _gi = order_input(input, exec)?;
    let (_ki, negative_only) = match info {
        Some((buf, rule)) => (Some(order_input(buf, exec)?), rule == InfoRule::NegativeOnly),
        None => (None, false),
    };
    let grid = (ncol.div_ceil(TILE) as u32, nrow.div_ceil(TILE) as u32, 1);
    // the destination is written, so its pointer is taken mutably; the
    // source through the read guard
    let out_ptr = unsafe { out.device_ptr_mut().add(out_offset) };
    // SAFETY: both buffers are live for the `[nrow, ncol]` block through the
    // given offsets and strides (the caller's layouts); the launch orders on
    // `exec` only
    FlatLaunch::new(exec, &f, 0)
        .explicit_shape(grid, (TILE as u32, TILE as u32, 1))
        .arg_u64(out_ptr as u64)
        .arg_ptr(input, in_offset)
        .arg_usize(nrow)
        .arg_usize(ncol)
        .arg_usize(out_strides[0])
        .arg_usize(out_strides[1])
        .arg_usize(in_strides[0])
        .arg_usize(in_strides[1])
        .arg_ptr_opt(info.map(|(buf, _)| buf), 0)
        .arg_i32(negative_only as i32)
        .launch()?;
    let _publish = order_output(out, exec)?;
    Ok(())
}

/// The compiled entry, interned per dtype on the ordinal (no source hashing
/// on the call path).
fn function<T: CudaDType>(device: &DeviceCuda) -> Result<std::sync::Arc<cudarc::driver::CudaFunction>> {
    crate::kernels::elementwise::planned_function(device, "rstsr_relayout2d", T::INCLUDES, T::CNAME, || {
        BODY.replace("@T@", T::CNAME)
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

    /// The rendered source names no unsubstituted token and one shared tile.
    #[test]
    fn rendered_source_is_complete() {
        for cname in ["double", "rstsr_c64"] {
            let body = BODY.replace("@T@", cname);
            let src = crate::kernel::assemble_source(&[], &body);
            assert!(!body.contains('@'), "{cname}: unsubstituted token");
            assert_eq!(src.matches("__shared__").count(), 1, "{cname}");
        }
    }

    /// A non-symmetric `[nrow, ncol]` matrix (so a transpose would be caught):
    /// the bridge's pack (row-major, padded `ld`, into a tight column-major
    /// scratch), the unpack back, every shape and tile margin, both dtypes.
    #[test]
    fn relayout2d_pack_and_unpack() {
        if !crate::registry::is_available() {
            eprintln!("skipping: no {} device visible", crate::backend::BACKEND);
            return;
        }
        use rstsr::prelude::*;
        let device = DeviceCuda::new(0);
        // (nrow, ncol, source ld)
        for &(nrow, ncol, ld) in &[
            (1usize, 1usize, 1usize),
            (2, 3, 3),
            (3, 5, 5),
            (5, 3, 7),
            (17, 17, 17),
            (31, 33, 40),
            (64, 64, 64),
            (65, 65, 65),
            (100, 100, 103),
        ] {
            // M(i, j) = i + 10 j: distinct in both indices
            let data: Vec<f64> = (0..nrow * ld).map(|k| (k / ld) as f64 + 10.0 * (k % ld) as f64).collect();
            let src = rt::asarray((data.clone(), [nrow, ld].c(), &device)).into_dim::<Ix2>();
            let mut scratch = crate::buffer::CudaBuffer::<f64>::new_f(device.stream(), nrow * ncol).rstsr_unwrap();
            let block = src.i((..nrow, ..ncol)).into_dim::<Ix2>();
            // the scratch is M column-major [nrow, ncol], leading dimension nrow
            relayout2d(&device, &mut scratch, 0, [1, nrow], block.raw(), 0, [ld, 1], [nrow, ncol], None).rstsr_unwrap();
            let got: Vec<f64> = crate::transfer::d2h_full(&scratch).rstsr_unwrap();
            // M(r, c) at r + nrow * c
            for r in 0..nrow {
                for c in 0..ncol {
                    assert_eq!(got[r + nrow * c], data[r * ld + c], "pack M({r}, {c}) of {nrow}x{ncol} ld {ld}");
                }
            }
            // the unpack: the column-major scratch (the routine's output, still
            // M here) into a padded row-major buffer, at the same (r, c)
            let mut back = rt::zeros(([nrow, ncol + 2].c(), &device)).into_dim::<Ix2>();
            let mut back_block = back.i_mut((..nrow, ..ncol)).into_dim::<Ix2>();
            relayout2d(&device, back_block.raw_mut(), 0, [ncol + 2, 1], &scratch, 0, [1, nrow], [nrow, ncol], None)
                .rstsr_unwrap();
            drop(back_block);
            let got = host_nd(&back);
            for r in 0..nrow {
                for c in 0..ncol {
                    assert_eq!(got[r * (ncol + 2) + c], data[r * ld + c], "unpack M({r}, {c}) of {nrow}x{ncol}");
                }
            }
        }
        // the complex dtype is a plain copy (no conjugation)
        let (n, ld) = (9usize, 11usize);
        let data: Vec<Complex<f64>> = (0..n * ld).map(|k| Complex::new((k / ld) as f64, (k % ld) as f64)).collect();
        let src = rt::asarray((data.clone(), [n, ld].c(), &device)).into_dim::<Ix2>();
        let mut scratch = crate::buffer::CudaBuffer::<Complex<f64>>::new_f(device.stream(), n * n).rstsr_unwrap();
        let block = src.i((..n, ..n)).into_dim::<Ix2>();
        relayout2d(&device, &mut scratch, 0, [1, n], block.raw(), 0, [ld, 1], [n, n], None).rstsr_unwrap();
        let got: Vec<Complex<f64>> = crate::transfer::d2h_full(&scratch).rstsr_unwrap();
        for r in 0..n {
            for c in 0..n {
                assert_eq!(got[r + n * c], data[r * ld + c], "c64 M({r}, {c}): a plain copy");
            }
        }
    }

    /// The write-back guard: with a failed `info` the destination is left as
    /// it was; otherwise (and with no slot) it is written. The rule decides
    /// what a failure is: any nonzero, or only a negative value (`?sytrf`'s
    /// complete factorization).
    #[test]
    fn relayout2d_write_back_only_on_zero_info() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let (n, ld) = (5usize, 7usize);
        let src = crate::transfer::h2d_full(&device, (0..n * ld).map(|k| k as f64).collect()).rstsr_unwrap();
        let mut scratch = crate::buffer::CudaBuffer::<f64>::new_f(device.stream(), n * n).rstsr_unwrap();
        relayout2d(&device, &mut scratch, 0, [1, n], &src, 0, [ld, 1], [n, n], None).rstsr_unwrap();
        // the slot as the routine leaves it: zero on success, nonzero otherwise
        for (v, rule, written_expected) in [
            (0i32, InfoRule::AnyNonzero, true),
            (3, InfoRule::AnyNonzero, false),
            // the same positive value under the permissive rule is not a failure
            (3, InfoRule::NegativeOnly, true),
            (-2, InfoRule::NegativeOnly, false),
        ] {
            let mut info = crate::linalg::info::InfoSlot::new_f(device.stream(), "Lapack TEST", rule).rstsr_unwrap();
            let mut back = crate::transfer::h2d_full(&device, vec![-1.0f64; n * ld]).rstsr_unwrap();
            if v != 0 {
                let slot = crate::transfer::h2d_full(&device, vec![v]).rstsr_unwrap();
                // SAFETY: a one-element layout over a one-element buffer
                let one = unsafe { Layout::new_unchecked([1], [1], 0) };
                crate::kernels::elementwise::copy_launch(&device, info.buf_mut(), &one, &slot, &one, "a[ia]")
                    .rstsr_unwrap();
            }
            relayout2d(&device, &mut back, 0, [ld, 1], &scratch, 0, [1, n], [n, n], Some((info.buf(), rule)))
                .rstsr_unwrap();
            let got: Vec<f64> = crate::transfer::d2h_full(&back).rstsr_unwrap();
            let written = got[..n].iter().any(|&x| x != -1.0);
            assert_eq!(written, written_expected, "info = {v}, {rule:?}: written back = {written}");
        }
    }

    /// A source taller than the grid's limit is refused, not truncated.
    #[test]
    fn relayout2d_refuses_a_tall_block() {
        if !crate::registry::is_available() {
            return;
        }
        let device = DeviceCuda::new(0);
        let buf = crate::buffer::CudaBuffer::<f64>::new_f(device.stream(), 4).rstsr_unwrap();
        let mut out = crate::buffer::CudaBuffer::<f64>::new_f(device.stream(), 4).rstsr_unwrap();
        let err = relayout2d(&device, &mut out, 0, [1, 1], &buf, 0, [1, 1], [MAX_TILES_Y * TILE + 1, 2], None)
            .expect_err("refused");
        assert!(matches!(err.inner, RSTSRError::InvalidLayout(_)), "{err:?}");
    }
}
