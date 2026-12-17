//! The device entries: the inner function the drivers are dispatched from, and `DeviceMatMulAPI`.

use crate::compute_mode::ComputeMode;
use crate::matmul::drivers::{self, NaiveScalar, Problem};
use crate::matmul::geom::resolve_geom;
use crate::prelude_dev::*;

/// `c = alpha * (a @ b) + beta * c`, using either `override_modes` (if `Some`) or the device's
/// `compute_fallback` rules for output type `TC`.
///
/// `c` is the output buffer: `TC` for the `beta` path, `MaybeUninit<TC>` for the fresh one. With
/// `beta == 0` it is never read, which is the whole of the `matmul_uninit` contract.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_inner<TA, TB, TC, DA, DB, DC, TBuf>(
    device: &DeviceCuda,
    c: &CudaBuffer<TBuf>,
    lc: &Layout<DC>,
    a: &CudaBuffer<TA>,
    la: &Layout<DA>,
    b: &CudaBuffer<TB>,
    lb: &Layout<DB>,
    alpha: TC,
    beta: TC,
    override_modes: Option<&[ComputeMode]>,
) -> Result<()>
where
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    TA: NaiveScalar,
    TB: NaiveScalar,
    TC: NaiveScalar,
    TBuf: 'static,
{
    let geom = resolve_geom(device.default_order(), &lc.to_dim::<IxD>()?, &la.to_dim::<IxD>()?, &lb.to_dim::<IxD>()?)?;
    // Dtype validity precedes the empty short-circuit and rule resolution (error precedence).
    drivers::naive::validate_triple(TA::CNAME, TB::CNAME, TC::CNAME)?;
    if geom.m == 0 || geom.n == 0 || geom.n_batch == 0 {
        return Ok(());
    }
    let problem = Problem {
        device,
        geom,
        c,
        a,
        b,
        alpha,
        beta,
        // `beta == 0` means "do not read c": the `MaybeUninit` slots are written, never touched.
        read_c: !beta.is_zero(),
    };
    drivers::dispatch(&problem, &device.flags(), override_modes)
}

impl<TA, TB, TC, DA, DB, DC> DeviceMatMulAPI<TA, TB, TC, DA, DB, DC> for DeviceCuda
where
    DA: DimAPI,
    DB: DimAPI,
    DC: DimAPI,
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>
        + DeviceRawAPI<MaybeUninit<TC>, Raw = CudaBuffer<MaybeUninit<TC>>>,
    // Every triple that passes the shared validator is accepted: the accelerated drivers serve the
    // ones they can, the naive driver takes the rest (integers, mixed dtypes, mixed complex
    // widths). bool triples and complex operands with non-complex output are refused at call time.
    TA: NaiveScalar,
    TB: NaiveScalar,
    TC: NaiveScalar,
{
    fn matmul(
        &self,
        c: &mut CudaBuffer<TC>,
        lc: &Layout<DC>,
        a: &CudaBuffer<TA>,
        la: &Layout<DA>,
        b: &CudaBuffer<TB>,
        lb: &Layout<DB>,
        alpha: TC,
        beta: TC,
    ) -> Result<()> {
        matmul_inner(self, c, lc, a, la, b, lb, alpha, beta, None)
    }

    fn matmul_uninit(
        &self,
        c: &mut CudaBuffer<MaybeUninit<TC>>,
        lc: &Layout<DC>,
        a: &CudaBuffer<TA>,
        la: &Layout<DA>,
        b: &CudaBuffer<TB>,
        lb: &Layout<DB>,
        alpha: TC,
    ) -> Result<()> {
        matmul_inner(self, c, lc, a, la, b, lb, alpha, <TC as num::Zero>::zero(), None)
    }
}
