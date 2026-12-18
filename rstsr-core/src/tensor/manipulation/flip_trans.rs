//! Present a 2-D operand of a BLAS/LAPACK-style call in one memory order.
//!
//! [`flip_trans`] is a helper for device and BLAS-wrapper implementations, not a user-facing
//! manipulation function: it is not exported by the user prelude.

use crate::prelude_dev::*;

/// Present the 2-D `view` in the memory `order` a BLAS/LAPACK-style call runs in, as the trans
/// flag to pass together with the operand.
///
/// The BLAS layout rule: a view whose layout already prefers `order` ([`TensorBase::c_prefer`] for
/// [`RowMajor`], [`TensorBase::f_prefer`] for [`ColMajor`]) is returned unchanged, with the
/// original flag. Any other view is returned with reversed axes (the same storage read as the
/// transpose) and its preference changed to `order`, and the flag is flipped by
/// [`FlagTrans::flip`]: `N` becomes `T`, or `C` when `hermi` is set, while `T` and `C` become `N`.
///
/// The reversed view is copied only when it is not preferred in `order`. Where the flipped operand
/// has to be conjugated (`C`, and `N` with `hermi`), the conjugate is materialized in a freshly
/// allocated tensor.
///
/// The explicit `order` argument decides the result; the device default order is not consulted.
///
/// # Parameters
///
/// - `order`: the memory order the call runs in ([`RowMajor`] or [`ColMajor`]).
/// - `trans`: the transposition flag of the operand as the caller requested it.
/// - `view`: the 2-D operand.
/// - `hermi`: whether an untransposed operand (`N`) is to be treated as Hermitian, so that the
///   flipped flag becomes `C` and the result is conjugated.
///
/// # Returns
///
/// The flag to pass to the BLAS/LAPACK call, together with the operand to pass with it.
///
/// # Errors
///
/// `InvalidValue` when `trans` is [`FlagTrans::CN`] and the view does not already prefer `order`;
/// a `CN` view that already prefers `order` is returned unchanged.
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
