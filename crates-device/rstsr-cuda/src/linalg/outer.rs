//! `DeviceOuterAPI` for `DeviceCuda`: a planned **binary** launch — the two
//! 1-D operands are widened onto the `(n, m)` output with a zero stride on the
//! axis they do not own, as on the CPU, and the expression is `a[ia] * b[ib]`;
//! no kernel of its own. `DeviceCrossAPI` is in [`crate::linalg::cross`],
//! `DeviceMatMulAPI` in [`crate::matmul`] and `DeviceTensordotAPI` in
//! the `tensordot` module of [`crate::einsum`].

use crate::dtype::{CudaArith, CudaDType};
use crate::kernels::elementwise;
use crate::prelude_dev::*;

impl<TA, TB, TC> DeviceOuterAPI<TA, TB, TC> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>,
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    TC: CudaDType + CudaArith,
{
    fn outer(
        &self,
        c: &mut CudaBuffer<MaybeUninit<TC>>,
        lc: &Layout<Ix2>,
        a: &CudaBuffer<TA>,
        la: &Layout<Ix1>,
        b: &CudaBuffer<TB>,
        lb: &Layout<Ix1>,
    ) -> Result<()> {
        let (n, m) = (la.shape()[0], lb.shape()[0]);
        rstsr_assert_eq!(
            lc.shape(),
            &[n, m],
            InvalidLayout,
            "the outer-product output should have shape (a.len, b.len)"
        )?;

        // Widen both operands onto the (n, m) output: the axis an operand does not own gets stride
        // 0. The plans already handle arbitrary per-axis strides including zero, so this needs no
        // special case downstream — `binary_launch` sees three rank-2 layouts.
        let lam = Layout::<Ix2>::new([n, m], [la.stride()[0], 0], la.offset())?;
        let lbm = Layout::<Ix2>::new([n, m], [0, lb.stride()[0]], lb.offset())?;

        elementwise::binary_launch::<TC, TA, TB>(self, c, lc, a, &lam, b, &lbm, "(a[ia]) * (b[ib])")
    }
}
