//! Wave64 regression: the fused allclose reduction must use a fixed 32-lane
//! subgroup, not the runtime warp size. The kernel runs with a 32-thread block,
//! so on wave64 HIP the old `warpSize` reduction read lanes outside the block
//! and could turn an all-close input into a false result.
//!
//! The reduction is shared by the planned and rank-generic kernels; both are
//! exercised below. On wave32 the test passes with or without the fix.

use rstsr::prelude::*;
use rstsr_hip::prelude_dev::*;

macro_rules! require_hip {
    () => {
        if !::rstsr_hip::registry::is_available() {
            eprintln!("skipping: no HIP device visible");
            return;
        }
    };
}

#[test]
fn allclose_uses_fixed_32_lane_reduction() {
    require_hip!();
    let d = DeviceCuda::new(0);

    // Planned path: two 32-thread blocks, every element close.
    let vals: Vec<f64> = (0..64).map(|i| 1.0 + i as f64 * 0.01).collect();
    let a = rt::asarray((vals.clone(), [8, 8], &d));
    let b = rt::asarray((vals, [8, 8], &d));
    assert!(rt::allclose(&a, &b, None));

    // Rank-generic path: the same reduction tail runs after the 6-D walk.
    let vals: Vec<f64> = (0..729).map(|i| 1.0 + (i % 97) as f64 * 0.001).collect();
    let a_owner = rt::asarray((vals.clone(), [3, 3, 3, 3, 3, 3], &d));
    let b_owner = rt::asarray((vals, [3, 3, 3, 3, 3, 3], &d));
    let a = a_owner.transpose([5, 4, 3, 2, 1, 0]);
    let b = b_owner.transpose([5, 4, 3, 2, 1, 0]);
    assert!(rt::allclose(&a, &b, None));
}
