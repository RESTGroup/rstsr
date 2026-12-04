//! Present a 2-D operand of a BLAS/LAPACK-style call in one memory order.

use crate::prelude_dev::*;

/// Present the 2-D `view` in the memory `order` a BLAS/LAPACK-style call runs
/// in, as the trans flag to pass together with the operand. The BLAS layout
/// rule: a view already in `order` is returned unchanged; any other view is
/// returned with reversed axes (the same storage read as the transpose) and
/// its preference changed to `order`, the flag flipped by
/// [`FlagTrans::flip`] (`N` becomes `T`, or `C` when `hermi`). Where the
/// flipped operand would be conjugated (`C`, and `N` with `hermi`), the
/// conjugate is materialized instead — the only case that copies.
///
/// # Errors
/// `InvalidValue` for `ConjNoTrans` on a view not in `order`.
pub fn flip_trans<T, B>(
    order: FlagOrder,
    trans: FlagTrans,
    view: TensorView<'_, T, B, Ix2>,
    hermi: bool,
) -> Result<(FlagTrans, TensorCow<'_, T, B, Ix2>)>
where
    T: Clone,
    B: DeviceAPI<T>
        + DeviceCreationAnyAPI<T>
        + OpAssignArbitaryAPI<T, Ix2, Ix2>
        + OpAssignAPI<T, Ix2>
        + OpConjAPI<T, Ix2, TOut = T>,
{
    // row-major
    if (order == FlagOrder::C && view.c_prefer()) || (order == FlagOrder::F && view.f_prefer()) {
        // tensor is already in the preferred order
        Ok((trans, view.into_cow()))
    } else {
        // otherwise, flip both the tensor and flag, and allocate new tensor if
        // necessary
        match trans {
            FlagTrans::N => Ok((trans.flip(hermi)?, match hermi {
                true => view.into_reverse_axes().change_prefer(order).conj().into_cow(),
                false => view.into_reverse_axes().change_prefer(order),
            })),
            FlagTrans::T => Ok((trans.flip(hermi)?, view.into_reverse_axes().change_prefer(order))),
            FlagTrans::C => Ok((trans.flip(hermi)?, view.into_reverse_axes().change_prefer(order).conj().into_cow())),
            _ => rstsr_invalid!(trans),
        }
    }
}
