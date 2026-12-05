// per-device alias defined by the test entry
pub use crate::DeviceBLAS;
pub use rstsr::prelude::*;
pub use rstsr_core::prelude_dev::fingerprint;
pub use rstsr_test_manifest::get_vec;

// the host copy of a result, for the tests' element reads
pub(crate) use super::{called_triangle, host, other_triangle};

#[allow(non_camel_case_types)]
type c64 = num::Complex<f64>;

macro_rules! c64 {
    ($real:expr, $imag:expr) => {
        c64::new($real, $imag)
    };
    ($real:expr) => {
        c64::new($real, 0.0)
    };
}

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
mod generalized_eigh;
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

/// A device on which a failed factorization raises the CPU's error. Every
/// BLAS device does; a device with another failure policy provides its own.
pub(crate) fn raising_device(device: &DeviceBLAS) -> DeviceBLAS {
    device.clone()
}

/// The general solve, an oracle of the `cho_solve` tests (`None` on a
/// device that has none: the residual is the check there).
pub(crate) fn general_solve_oracle(
    a: TensorView<'_, c64, DeviceBLAS, Ix2>,
    b: TensorView<'_, c64, DeviceBLAS, impl DimAPI>,
) -> Option<Tensor<c64, DeviceBLAS, IxD>> {
    Some(rt::linalg::solve_general((a, b)))
}

/// Shape of a stack in the axis convention of the device order `order`
/// (matrix axes last under `RowMajor`, first under `ColMajor`).
pub(crate) fn stacked(batch: &[usize], inner: &[usize], order: FlagOrder) -> Vec<usize> {
    match order {
        RowMajor => [batch, inner].concat(),
        ColMajor => [inner, batch].concat(),
    }
}

/// A stack of logical shape [`stacked`]`(..)` holding the C-ordered data `v`,
/// stored contiguously in the memory order `stored` (`RowMajor`: C-contiguous,
/// `ColMajor`: Fortran-contiguous). The matrix slices are in order for a
/// device exactly when `stored` is the device order.
pub(crate) fn stack_tensor(
    v: &[c64],
    batch: &[usize],
    inner: &[usize],
    order: FlagOrder,
    stored: FlagOrder,
    device: &DeviceBLAS,
) -> Tensor<c64, DeviceBLAS, IxD> {
    let stack = rt::asarray((v.to_vec(), stacked(batch, inner, order).c(), device)).into_owned().into_dyn();
    match stored {
        RowMajor => stack,
        ColMajor => stack.to_contig_f(ColMajor).unwrap().into_owned().into_dyn(),
    }
}
