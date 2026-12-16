//! Where/clip device-op impls (B7).
//!
//! `where` and `clip` promote their value/bound operands through
//! `DTypePromoteAPI`; the boolean condition never participates.
//!
//! Where arms: tensor-tensor through the planned ternary select; a scalar
//! arm rides the scalar parameter. Clip bound combinations are single-pass
//! fused expressions; both bounds scalar use the dedicated two-scalar
//! kernel.

use crate::buffer::CudaBuffer;
use crate::dtype::{CudaDType, CudaReal};
use crate::kernels::elementwise;
use crate::prelude_dev::*;

// /* #region where */
impl<TX, TY, D> OpWhereAPI<TX, TY, D> for DeviceCuda
where
    Self: DeviceRawAPI<bool, Raw = CudaBuffer<bool>>
        + DeviceRawAPI<TX, Raw = CudaBuffer<TX>>
        + DeviceRawAPI<TY, Raw = CudaBuffer<TY>>
        + DeviceRawAPI<MaybeUninit<TX::Res>, Raw = CudaBuffer<MaybeUninit<TX::Res>>>,
    TX: CudaDType + DTypePromoteAPI<TY>,
    TY: CudaDType,
    TX::Res: CudaDType,
    D: DimAPI,
{
    type TOut = TX::Res;

    fn op_mutd_refa_refb_refc(
        &self,
        d: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        ld: &Layout<D>,
        a: &CudaBuffer<bool>,
        la: &Layout<D>,
        b: &CudaBuffer<TX>,
        lb: &Layout<D>,
        c: &CudaBuffer<TY>,
        lc: &Layout<D>,
    ) -> Result<()> {
        elementwise::where_launch(self, d, ld, a, la, b, lb, c, lc)
    }

    fn op_mutd_refa_refb_numc(
        &self,
        d: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        ld: &Layout<D>,
        a: &CudaBuffer<bool>,
        la: &Layout<D>,
        b: &CudaBuffer<TX>,
        lb: &Layout<D>,
        c: TY,
    ) -> Result<()> {
        elementwise::where_launch_sc(self, d, ld, a, la, b, lb, &c, false)
    }

    fn op_mutd_refa_numb_refc(
        &self,
        d: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        ld: &Layout<D>,
        a: &CudaBuffer<bool>,
        la: &Layout<D>,
        b: TX,
        c: &CudaBuffer<TY>,
        lc: &Layout<D>,
    ) -> Result<()> {
        // d = cond ? b : c is the scalar-c form with an inverted condition
        elementwise::where_launch_sc(self, d, ld, a, la, c, lc, &b, true)
    }
}

// /* #endregion */
// /* #region clip */
use crate::kernels::elementwise::ClipBound;

type ClipOut<TA, TB, TC> = <<TA as DTypePromoteAPI<TB>>::Res as DTypePromoteAPI<TC>>::Res;

/// Clip promotes left-associated: TA -> AB -> TD, TB -> AB -> TD, TC -> TD.
impl<TA, TB, TC, D> OpClipAPI<TA, TB, TC, D> for DeviceCuda
where
    Self: DeviceRawAPI<TA, Raw = CudaBuffer<TA>>
        + DeviceRawAPI<TB, Raw = CudaBuffer<TB>>
        + DeviceRawAPI<TC, Raw = CudaBuffer<TC>>,
    TA: CudaDType + DTypePromoteAPI<TB>,
    TB: CudaDType,
    TC: CudaDType,
    TA::Res: CudaDType + DTypePromoteAPI<TC>,
    <TA::Res as DTypePromoteAPI<TC>>::Res: CudaReal,
    D: DimAPI,
{
    type TOut = ClipOut<TA, TB, TC>;

    fn op_mutd_refa_optrefb_optrefc(
        &self,
        d: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        ld: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: Option<(&CudaBuffer<TB>, &Layout<D>)>,
        c: Option<(&CudaBuffer<TC>, &Layout<D>)>,
    ) -> Result<()> {
        let (ab, a_cast) = clip_expressions::<TA, TB>();
        let a_cast = format!("({}){a_cast}", Self::TOut::CNAME);
        let max_expr = clip_stage(true, Self::TOut::CNAME, &a_cast, TB::CNAME, &ab, "b_raw");
        let min_expr = clip_stage(false, Self::TOut::CNAME, "val", TC::CNAME, Self::TOut::CNAME, "hi_raw");
        let lo = b.map_or(ClipBound::<TB, D>::None, |(buf, lb)| ClipBound::Tensor(buf, lb));
        let hi = c.map_or(ClipBound::<TC, D>::None, |(buf, lc)| ClipBound::Tensor(buf, lc));
        elementwise::clip_launch(
            self,
            d,
            ld,
            a,
            la,
            lo,
            hi,
            &ab,
            <TA::Res as CudaDType>::INCLUDES,
            &max_expr,
            &min_expr,
        )
    }

    fn op_mutd_refa_optrefb_optnumc(
        &self,
        d: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        ld: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: Option<(&CudaBuffer<TB>, &Layout<D>)>,
        c: Option<TC>,
    ) -> Result<()> {
        let (ab, a_cast) = clip_expressions::<TA, TB>();
        let a_cast = format!("({}){a_cast}", Self::TOut::CNAME);
        let max_expr = clip_stage(true, Self::TOut::CNAME, &a_cast, TB::CNAME, &ab, "b_raw");
        let min_expr = clip_stage(false, Self::TOut::CNAME, "val", TC::CNAME, Self::TOut::CNAME, "hi_raw");
        let lo = b.map_or(ClipBound::<TB, D>::None, |(buf, lb)| ClipBound::Tensor(buf, lb));
        let hi = c.as_ref().map_or(ClipBound::<TC, D>::None, |v| ClipBound::Scalar(v));
        elementwise::clip_launch(
            self,
            d,
            ld,
            a,
            la,
            lo,
            hi,
            &ab,
            <TA::Res as CudaDType>::INCLUDES,
            &max_expr,
            &min_expr,
        )
    }

    fn op_mutd_refa_optnumb_optrefc(
        &self,
        d: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        ld: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: Option<TB>,
        c: Option<(&CudaBuffer<TC>, &Layout<D>)>,
    ) -> Result<()> {
        let (ab, a_cast) = clip_expressions::<TA, TB>();
        let a_cast = format!("({}){a_cast}", Self::TOut::CNAME);
        let max_expr = clip_stage(true, Self::TOut::CNAME, &a_cast, TB::CNAME, &ab, "b_raw");
        let min_expr = clip_stage(false, Self::TOut::CNAME, "val", TC::CNAME, Self::TOut::CNAME, "hi_raw");
        let lo = b.as_ref().map_or(ClipBound::<TB, D>::None, |v| ClipBound::Scalar(v));
        let hi = c.map_or(ClipBound::<TC, D>::None, |(buf, lc)| ClipBound::Tensor(buf, lc));
        elementwise::clip_launch(
            self,
            d,
            ld,
            a,
            la,
            lo,
            hi,
            &ab,
            <TA::Res as CudaDType>::INCLUDES,
            &max_expr,
            &min_expr,
        )
    }

    fn op_mutd_refa_optnumb_optnumc(
        &self,
        d: &mut CudaBuffer<MaybeUninit<Self::TOut>>,
        ld: &Layout<D>,
        a: &CudaBuffer<TA>,
        la: &Layout<D>,
        b: Option<TB>,
        c: Option<TC>,
    ) -> Result<()> {
        let (ab, a_cast) = clip_expressions::<TA, TB>();
        let a_cast = format!("({}){a_cast}", Self::TOut::CNAME);
        let max_expr = clip_stage(true, Self::TOut::CNAME, &a_cast, TB::CNAME, &ab, "b_raw");
        let min_expr = clip_stage(false, Self::TOut::CNAME, "val", TC::CNAME, Self::TOut::CNAME, "hi_raw");
        let lo = b.as_ref().map_or(ClipBound::<TB, D>::None, |v| ClipBound::Scalar(v));
        let hi = c.as_ref().map_or(ClipBound::<TC, D>::None, |v| ClipBound::Scalar(v));
        elementwise::clip_launch(
            self,
            d,
            ld,
            a,
            la,
            lo,
            hi,
            &ab,
            <TA::Res as CudaDType>::INCLUDES,
            &max_expr,
            &min_expr,
        )
    }
}

fn clip_expressions<TA, TB>() -> (String, String)
where
    TA: CudaDType + DTypePromoteAPI<TB>,
    TB: CudaDType,
    TA::Res: CudaDType,
{
    let ab = <TA::Res as CudaDType>::CNAME;
    (ab.to_string(), crate::kernels_ops::cast_expr_c(TA::CNAME, ab, "a_raw").rstsr_unwrap())
}

fn clip_stage(max: bool, td: &str, lhs: &str, ty: &str, bound_type: &str, raw: &str) -> String {
    let bound = format!("({td})({})", crate::kernels_ops::cast_expr_c(ty, bound_type, raw).rstsr_unwrap());
    if max {
        crate::kernels::exprs::maximum(td, lhs, &bound)
    } else {
        crate::kernels::exprs::minimum(td, lhs, &bound)
    }
}

// /* #endregion */
