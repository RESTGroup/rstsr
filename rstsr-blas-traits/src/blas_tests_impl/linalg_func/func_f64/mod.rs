// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

// the host copy of a result, for the tests' element reads
pub(crate) use super::{called_triangle, host, other_triangle};

mod cho_factor;
mod cho_solve;
mod cholesky;
mod coshm;
mod cosm;
mod det;
mod eig;
mod eigh;
mod eigvals;
mod eigvalsh;
mod expm;
mod fractional_matrix_power;
mod funm;
mod inv;
mod ldl;
mod logm;
mod lstsq;
mod lu;
mod lu_factor;
mod lu_solve;
mod matrix_power;
mod matrix_rank;
mod norm;
mod pinv;
mod qr;
mod schur;
mod sinhm;
mod sinm;
mod slogdet;
mod solve_general;
mod solve_symmetric;
mod solve_triangular;
mod sqrtm;
mod svd;
mod svdvals;
mod tanhm;
mod tanm;

/// Shape of a stack in the axis convention of the device order `order`
/// (matrix axes last under `RowMajor`, first under `ColMajor`).
pub(crate) fn stacked(batch: &[usize], inner: &[usize], order: FlagOrder) -> Vec<usize> {
    match order {
        RowMajor => [batch, inner].concat(),
        ColMajor => [inner, batch].concat(),
    }
}

/// A device on which a failed factorization raises the CPU's error. Every
/// BLAS device does; a device with another failure policy provides its own.
pub(crate) fn raising_device(device: &DeviceBLAS) -> DeviceBLAS {
    device.clone()
}

/// The general solve, an oracle of the `cho_solve` tests (`None` on a
/// device that has none: the residual is the check there).
pub(crate) fn general_solve_oracle(
    a: TensorView<'_, f64, DeviceBLAS, Ix2>,
    b: TensorView<'_, f64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<f64, DeviceBLAS, IxD>> {
    Some(rt::linalg::solve_general((a, b)))
}

/// The symmetric solve as an oracle of the `cho_solve` tests.
pub(crate) fn symmetric_solve_oracle(
    a: TensorView<'_, f64, DeviceBLAS, Ix2>,
    b: TensorView<'_, f64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<f64, DeviceBLAS, IxD>> {
    Some(rt::linalg::solve_symmetric((a, b)))
}

/// A stack of logical shape [`stacked`]`(..)` holding the C-ordered data `v`,
/// stored contiguously in the memory order `stored` (`RowMajor`: C-contiguous,
/// `ColMajor`: Fortran-contiguous). The matrix slices are in order for a
/// device exactly when `stored` is the device order.
pub(crate) fn stack_tensor(
    v: &[f64],
    batch: &[usize],
    inner: &[usize],
    order: FlagOrder,
    stored: FlagOrder,
    device: &DeviceBLAS,
) -> Tensor<f64, DeviceBLAS, IxD> {
    let stack = rt::asarray((v.to_vec(), stacked(batch, inner, order).c(), device)).into_owned().into_dyn();
    match stored {
        RowMajor => stack,
        ColMajor => stack.to_contig_f(ColMajor).unwrap().into_owned().into_dyn(),
    }
}
