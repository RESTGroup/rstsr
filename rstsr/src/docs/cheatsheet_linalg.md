# RSTSR ↔ NumPy/SciPy cheat sheet — linear algebra

The `rt::linalg` family, illustrated here on the **faer** device. It requires the
`linalg` feature; the examples use `DeviceFaer`, which additionally requires
`faer`. The CPU BLAS devices (OpenBLAS, MKL, BLIS, AOCL, KML, Accelerate) and
CUDA/HIP (`DeviceCuda`, `DeviceHip`) also implement this family, with additional
entries and overloads; this page is `DeviceFaer`-scoped, and the backend notes
below record where the other device families differ. For core tensor operations
see the [core cheat sheet](crate::cheatsheet).

The page assumes:

```rust,ignore
use rstsr::prelude::*;
let device = DeviceFaer::default(); // requires the `linalg` + `faer` features
```

- Calls take the tensor (or a tuple of arguments) as **one parameter**:
  `rt::linalg::eigh(&a)`, `rt::linalg::eigh((&a, Upper))`.
- **Row-major** throughout. The default triangular `uplo` follows the device
  order: [`Lower`] under `RowMajor` (`[`Upper`]` under `ColMajor`). The enum is
  [`FlagUpLo`], with `FlagUpLo::U` / `FlagUpLo::L` aliased as `Upper` / `Lower`.
- Multi-output functions return a named struct (`EighResult`, `SVDResult`,
  `QrResult`, `SLogDetResult`, `PinvResult`, `EigResult`, `LstsqResult`); each converts to a
  plain tuple with `.into()`.
- Every function has a fallible `_f` twin returning `rt::Result`.

## Hermitian eigenvalue problems

| NumPy / SciPy | RSTSR | Description |
|--|--|--|
| `np.linalg.eigh(a, UPLO='L')` | `rt::linalg::eigh(&a)` | Eigenvalues (ascending) and eigenvectors |
| `np.linalg.eigh(a, UPLO)` | `rt::linalg::eigh((&a, Upper))` | Explicit triangle |
| `scipy.linalg.eigh(a, b)` | `rt::linalg::eigh((&a, &b))` | Generalized `A x = λ B x` |
| `scipy.linalg.eigh(a, b, lower, type=2)` | `rt::linalg::eigh((&a, &b, Lower, 2))` | `A B x = λ x` |
| `scipy.linalg.eigh(a, b, lower, type=3)` | `rt::linalg::eigh((&a, &b, Lower, 3))` | `B A x = λ x` |
| `np.linalg.eigvalsh(a)` | `rt::linalg::eigvalsh(&a)` | Eigenvalues only |

`eigh(...).into()` yields `(eigenvalues, eigenvectors)`.

## General eigenvalue problems

| NumPy / SciPy | RSTSR | Description |
|--|--|--|
| `np.linalg.eig(a)` | `rt::linalg::eig(&a)` | Eigenvalues and (right) eigenvectors |
| `np.linalg.eigvals(a)` | `rt::linalg::eigvals(&a)` | Eigenvalues only |

`eig(...)` returns `EigResult { eigenvalues, left, right }` (complex dtype; `left`
is `None` here), and `.into()` yields `(w, v)`.

## Matrix decomposition

| NumPy / SciPy | RSTSR | Description |
|--|--|--|
| `np.linalg.cholesky(a)` | `rt::linalg::cholesky(&a)` | Lower-factor Cholesky |
| `np.linalg.cholesky(a, upper=True)` | `rt::linalg::cholesky((&a, Upper))` | Upper factor |
| `np.linalg.qr(a)` | `rt::linalg::qr(&a)` | Reduced QR (`Q`, `R`) |
| `scipy.linalg.qr(a, mode="full")` | `rt::linalg::qr((&a, QrMode::Complete))` | Complete QR |
| `np.linalg.svd(a)` | `rt::linalg::svd(&a)` | Full SVD (`U`, `s`, `Vᵀ`) |
| `np.linalg.svd(a, full_matrices=False)` | `rt::linalg::svd((&a, false))` | Reduced SVD |
| `np.linalg.svdvals(a)` | `rt::linalg::svdvals(&a)` | Singular values only |

SciPy spells the complete mode `mode="full"`, while NumPy and the Array API
spell it `mode="complete"`; `QrMode::Complete` follows the latter.

## Solving linear systems

These solve `A X = B`. There is no single `solve`; choose the function matching
the structure of `A`.

| NumPy / SciPy | RSTSR | Description |
|--|--|--|
| `scipy.linalg.solve(a, b)` | `rt::linalg::solve_general((&a, &b))` | General square `A` |
| `scipy.linalg.solve(a, b, overwrite_b=True)` | `rt::linalg::solve_general((&a, b.view_mut()))` | Solve in place into `b` |
| `scipy.linalg.solve_triangular(a, b, lower=True)` | `rt::linalg::solve_triangular((&a, &b, Lower))` | Lower-triangular `A` |
| `scipy.linalg.solve_triangular(a, b, lower=False)` | `rt::linalg::solve_triangular((&a, &b, Upper))` | Upper-triangular `A` |

Note `A` is the **first** argument (RSTSR solves `A x = B`), matching SciPy.

## Other linear-algebra operations

| NumPy / SciPy | RSTSR | Description |
|--|--|--|
| `np.linalg.inv(a)` | `rt::linalg::inv(&a)` | Matrix inverse |
| `np.linalg.pinv(a)` | `rt::linalg::pinv(&a)` | Moore-Penrose pseudoinverse |
| `scipy.linalg.pinv(a, atol, rtol)` | `rt::linalg::pinv((&a, atol, rtol))` | With a singular-value tolerance |
| `np.linalg.det(a)` | `rt::linalg::det(&a)` | Determinant |
| `np.linalg.slogdet(a)` | `rt::linalg::slogdet(&a)` | `(sign, logabsdet)` where `det = sign·e^logabsdet` |
| `np.linalg.matrix_power(a, 2)` | `rt::linalg::matrix_power((&a, 2))` | Integer matrix power |
| `np.linalg.matrix_rank(a)` | `rt::linalg::matrix_rank(&a)` | Rank (number of non-zero singular values) |
| `np.linalg.matrix_norm(a, ord)` | `rt::linalg::matrix_norm((&a, ord))` | Matrix norm (`'fro'`, `1`, `2`, `'nuc'`, ...) |
| `np.linalg.norm(a, ord)` (vector) | `rt::linalg::vector_norm((&a, ord))` | Vector norm (`1`, `2`, `f64::INFINITY`, ...; numeric infinity, not `'inf'`) |

## Backend notes

The tables above show common `DeviceFaer` calls. This section is not a
device-support matrix: naming a device family means an implementation exists in
the current source, not that every dtype, form, or runtime is supported there.
This page states backend scope only; it does not cover per-function ownership,
numerical behavior, runtime requirements, or failure behavior. `DeviceKML`
accepts 2-D inputs only for both standard and generalized `eigvalsh`.

- **Absent from `DeviceFaer`, implemented by the CPU BLAS devices and
  CUDA/HIP**: `lstsq` (CUDA/HIP use a normal-range thin-`GESVD` + matmul
  composite), `solve_symmetric`, `lu` / `lu_factor` / `lu_solve`, `ldl`,
  `cho_factor` / `cho_solve`.
- **Implemented by the CPU BLAS devices only** (no `DeviceFaer` or CUDA/HIP
  entry): `schur`, `sqrtm` / `logm` / `funm` /
  `fractional_matrix_power`, `expm`, `cosm` / `sinm` / `tanm` / `coshm` /
  `sinhm` / `tanhm`.
- **Generalized eigenproblems**: `eigh((a, b, uplo, type))` works on
  `DeviceFaer`, the CPU BLAS devices, and CUDA/HIP; generalized `eigvalsh`
  tuple forms exist on the CPU BLAS devices and CUDA/HIP, not `DeviceFaer`;
  generalized `eig` / `eigvals` (`A v = λ B v`) are CPU BLAS only, and CUDA/HIP
  return `UnImplemented`.
- **Builders**: `EighArgs` (`eigh` / `eigvalsh`) and `SVDArgs` (`svd` /
  `svdvals`) exist on the CPU BLAS devices and CUDA/HIP, not `DeviceFaer`, for
  2-D operands only; `eigvalsh` requires `eigvals_only(true)` and `svdvals`
  requires `full_matrices(None)`.
