//! The cross (`tensor-core`) device expression: `DeviceCrossAPI` over the
//! elementwise kernel families. The direct-device entry assumes the output
//! aliases neither operand and has a nonzero stride on the size-3 `axis`;
//! tensor-level entries allocate a fresh dense output.

use crate::dtype::{CudaArith, CudaDType};
use crate::kernels::elementwise;
use crate::prelude_dev::*;

impl<TA, TB, TC, D> DeviceCrossAPI<TA, TB, TC, D> for DeviceCuda
where
    D: DimAPI,
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>,
    TA: CudaDType + CudaArith,
    TB: CudaDType + CudaArith,
    TC: CudaDType + CudaArith,
{
    fn cross(
        &self,
        c: &mut CudaBuffer<MaybeUninit<TC>>,
        lc: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: &CudaBuffer<TB>,
        lb: &Layout<D>,
        axis: usize,
    ) -> Result<()> {
        // `axis` is already a valid index into the (broadcast) output rank, and all three layouts
        // share one shape with `shape[axis] == 3` — the tier checked both. Callers pass a
        // non-aliasing output with a nonzero `axis` stride; tensor entries allocate it dense.
        elementwise::cross_launch(self, c, lc, a, la, b, lb, axis)
    }
}
