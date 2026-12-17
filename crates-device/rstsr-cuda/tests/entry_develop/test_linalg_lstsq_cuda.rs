//! CUDA-only `lstsq` resource/toolkit check: the large-`m` default-`rcond` clamp.
//! The shared development cells live in `test_linalg_lstsq` (also compiled by
//! the HIP entry).

use crate::backend::prelude_dev::*;
use crate::host_nd;
use rstsr::prelude::*;

fn default_dev(order: FlagOrder) -> DeviceCuda {
    let mut dev = DeviceCuda::default();
    dev.set_default_order(order);
    dev
}

/// With `m = 2^23 + 1` in f32 the default `eps * max(m, n)` exceeds 1 and is
/// clamped to eps: the singular values `[1, 1]` both survive (a literal cutoff
/// would report rank 0). `x = [1, 1]` and the residual sum is `m - 2`.
#[test]
fn default_rcond_huge_m_is_clamped_f32() {
    require_device!();
    let m = 8_388_609usize;
    let n = 2usize;
    // The row-major GESVD bridge packs through `relayout2d`, whose grid admits
    // at most 65535*32 = 2_097_120 rows; m = 2^23+1 exceeds that existing
    // bridge limit, so the clamp cell runs on a column-major device (no pack).
    let order = ColMajor;
    let dev = default_dev(order);
    let a = eye_f((m, n, 0isize, order, &dev)).unwrap().into_dim::<Ix2>();
    let b: Tensor<f32, DeviceCuda, Ix1> = ones_f(([m], &dev)).unwrap().into_dim::<Ix1>();
    let out = rt::linalg::lstsq_f((a.view(), b.view())).expect("large-m default rcond");
    assert_eq!(host_nd(&out.rank), vec![2], "clamped default rank");
    assert_eq!(out.x.shape(), &[n], "x shape");
    assert_eq!(out.s.shape(), &[n], "s shape");
    assert!(out.residuals.shape().is_empty(), "vector residual shape");
    let x = host_nd(&out.x);
    let want = [1.0f32, 1.0f32];
    let xerr = x.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
    assert!(xerr <= 1e-4, "x={x:?}");
    let s = host_nd(&out.s);
    assert!(s.iter().all(|v| v.is_finite()), "s finite: {s:?}");
    let res = host_nd(&out.residuals)[0];
    let want_res = (m - 2) as f32;
    assert!((res - want_res).abs() <= 8e-6 * want_res.abs(), "residual {res} vs expected {want_res}");
}
