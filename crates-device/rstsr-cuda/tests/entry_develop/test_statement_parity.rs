//! Statement parity of the twin bodies (skill `driver-translation-parity` §5,
//! §6): every entry and builder with a device twin is the CPU's text after the
//! declared normalizations below, or its differences are rows of the pair's
//! exception list with the reason the device cannot carry the CPU's statement.
//!
//! A drift on either side fails here (an unlisted difference), and so does a
//! stale row: the list is reviewed state, not an escape hatch.
//!
//! Scope: the bodies of the public functions — the substance of a pair. The
//! API boilerplate (`duplicate_item` tables, the impl blocks that forward to
//! them) is exercised on both devices by the shared conformance suite. The
//! translation files are out of scope: the CPU carries one arm per dtype where
//! the device carries one generic body (§5 rows F and R2), so their parity is
//! §6's side-by-side review, not a line diff.

use std::path::{Path, PathBuf};

/// §5's normalizations, applied to both sides before the diff: the other
/// crate's vocabulary for the same statement.
const SUBSTITUTIONS: &[(&str, &str)] = &[("DeviceCuda", "DeviceBLAS"), ("CudaBuffer<T>", "Vec<T>")];

/// CPU-only lines that carry no statement (row R2: the device bounds the
/// scalar, the CPU names the driver API).
const DROPPED_LINES: &[&str] = &["DeviceBLAS: LapackDriverAPI<T>,"];

/// A CPU entry or builder and its device twin.
struct Pair {
    /// workspace-relative, under `rstsr-linalg-traits` or `rstsr-blas-traits`
    cpu: &'static str,
    /// crate-relative
    dev: &'static str,
    exceptions: &'static [Exception],
}

/// CPU entry functions with no device twin, and why (a whole function, not a
/// statement: the device surface has not reached it yet).
const ABSENT_FUNCTIONS: &[(&str, &str, &str)] = &[];

/// One declared difference of a pair: the CPU statements it removes, the
/// device statements that replace them, and why.
struct Exception {
    cpu: &'static [&'static str],
    dev: &'static [&'static str],
    reason: &'static str,
}

const PAIRS: &[Pair] = &[
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/cholesky.rs", dev: "src/linalg/func_impl/cholesky.rs", exceptions: &[] },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/cho_factor.rs",
        dev: "src/linalg/func_impl/cho_factor.rs",
        exceptions: &[
            Exception {
                cpu: &[
                    "let nthreads = device.get_current_pool().map_or(1, |pool| pool.current_num_threads());",
                    "let task = || -> Result<()> {",
                ],
                dev: &[],
                reason: "the device has no thread pool; the CPU runs every slice under `with_blas_num_threads`",
            },
            Exception {
                cpu: &["Ok(())", "};", "device.with_blas_num_threads(nthreads, task)?;"],
                dev: &[],
                reason: "the device has no thread pool; the CPU runs every slice under `with_blas_num_threads`",
            },
        ],
    },
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/cho_solve.rs", dev: "src/linalg/func_impl/cho_solve.rs", exceptions: &[] },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/solve_triangular.rs",
        dev: "src/linalg/func_impl/solve_triangular.rs",
        exceptions: &[],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/eigh.rs",
        dev: "src/linalg/func_impl/eigh.rs",
        exceptions: &[Exception {
            cpu: &["let (w_i, v_i) = ref_impl_eigh_simple_f(eigh_args)?;"],
            dev: &["let (w_i, v_i) = ref_impl_eigh_generalized_f(eigh_args)?;"],
            reason: "row D: the device binds one driver per routine, so the generalized arm has its own reference impl",
        }],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/eigvalsh.rs",
        dev: "src/linalg/func_impl/eigvalsh.rs",
        exceptions: &[Exception {
            cpu: &["let (w_i, _) = ref_impl_eigh_simple_f(eigh_args)?;"],
            dev: &["let (w_i, _) = ref_impl_eigh_generalized_f(eigh_args)?;"],
            reason: "row D: the device binds one driver per routine, so the generalized arm has its own reference impl",
        }],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/blas3/trsm.rs",
        dev: "src/linalg/blas3/trsm.rs",
        exceptions: &[
            Exception {
                cpu: &["let lda = a.testify_ld(ColMajor, \"A\")?;"],
                dev: &[],
                reason: "row P: the seam takes tensors; the leading dimensions are derived in the driver",
            },
            Exception {
                cpu: &[
                    "let ptr_a = a.as_ptr();",
                    "let mut b_view = b.view_mut();",
                    "let ldb = b_view.testify_ld(ColMajor, \"B\")?;",
                    "let ptr_b = b_view.as_mut_ptr();",
                    "unsafe { B::driver_trsm(ColMajor, side, uplo, transa, diag, m, n, alpha, ptr_a, lda, ptr_b, ldb) };",
                ],
                dev: &[
                    "unsafe {",
                    "DeviceBLAS::driver_trsm(a.device(), ColMajor, side, uplo, transa, diag, m, n, alpha, &a, &mut b)?;",
                    "}",
                ],
                reason: "row P: the seam takes the tensors and the device; the pointer arithmetic is the driver's",
            },
        ],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_solve/gesv.rs",
        dev: "src/linalg/lapack_solve/gesv.rs",
        exceptions: &[
            Exception {
                cpu: &[
                    "let ptr_a = a.view_mut().as_mut_ptr();",
                    "let ptr_ipiv = ipiv.as_mut_ptr();",
                    "let mut b_scratch = if nrhs == 0 { Some(zeros_f(([n.max(1)], &device))?.into_dim::<Ix1>()) } else { None };",
                ],
                dev: &[],
                reason: "row P: the seam takes the tensors; and the device thunk allocates no scratch for a \
                    zero-column `B` — the solution call takes no argument slice, so `nrhs == 0` skips it",
            },
            Exception {
                cpu: &[
                    "let ptr_b = match b_scratch.as_mut() {",
                    "Some(scratch) => scratch.as_mut_ptr(),",
                    "None => b.view_mut().as_mut_ptr(),",
                    "};",
                    "let info = unsafe { B::driver_gesv(order, n, nrhs, ptr_a, lda, ptr_ipiv, ptr_b, ldb) };",
                    "map_lapack_info(info, \"Lapack GESV\")?;",
                    "ipiv -= 1;",
                ],
                dev: &[
                    "let info = InfoSlot::new_f(device.stream(), \"Lapack GESV\", InfoRule::AnyNonzero)?;",
                    "unsafe { DeviceBLAS::driver_gesv(&device, order, n, nrhs, &mut a, lda, &mut ipiv, &mut b, ldb, &info)? };",
                    "info.report(&device, a.view())?;",
                    "ipiv_to_zero_based(&device, ipiv.view_mut())?;",
                ],
                reason: "rows M and P: the info contract is the `InfoSlot` and the seam takes the tensors; the \
                    pivots are shifted on the device (the CPU's `ipiv -= 1` is host code)",
            },
        ],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_solve/getrf.rs",
        dev: "src/linalg/lapack_solve/getrf.rs",
        exceptions: &[
            Exception {
                cpu: &[
                    "let Self { a } = self;",
                    "let device = a.device().clone();",
                    "let mut a = overwritable_convert(a)?;",
                    "let order = get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order());",
                    "let [m, n] = *a.view().shape();",
                    "let k = m.min(n);",
                    "if k == 0 {",
                    "let ipiv = unsafe { empty_f(([k].c(), &device))?.into_dim::<Ix1>() };",
                    "return Ok((a.clone_to_mut(), ipiv, 0));",
                    "}",
                    "let lda = a.view().testify_ld(order, \"A\")?;",
                    "let mut ipiv = unsafe { empty_f(([k].c(), &device))?.into_dim::<Ix1>() };",
                    "let ptr_a = a.view_mut().as_mut_ptr();",
                    "let ptr_ipiv = ipiv.as_mut_ptr();",
                    "let info = unsafe { B::driver_getrf(order, m, n, ptr_a, lda, ptr_ipiv) };",
                    "if info < 0 {",
                    "map_lapack_info(info, \"Lapack GETRF\")?;",
                    "}",
                    "ipiv -= 1;",
                    "Ok((a.clone_to_mut(), ipiv, info))",
                ],
                dev: &["self.run_with_rule(InfoRule::NegativeOnly)"],
                reason: "rows M and P: the two methods share `run_with_rule`, the CPU body with the slot's \
                    rule as an argument (`NegativeOnly` is the CPU's `if info < 0`); a positive `info` is never \
                    read back, so the zero-matrix arm and the return tuple drop it",
            },
            Exception {
                cpu: &[
                    "let (a, ipiv, info) = self.run_with_info()?;",
                    "map_lapack_info(info, \"Lapack GETRF\")?;",
                    "Ok((a, ipiv))",
                ],
                dev: &["self.run_with_rule(InfoRule::AnyNonzero)"],
                reason: "row M: the same body with the `AnyNonzero` rule, which is what the CPU's \
                    `map_lapack_info` of the collected value raises",
            },
        ],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_solve/getri.rs",
        dev: "src/linalg/lapack_solve/getri.rs",
        exceptions: &[
            Exception {
                cpu: &["ipiv += 1;"],
                dev: &["ipiv_to_one_based(&device, ipiv.view_mut())?;"],
                reason: "row P: the pivots live on the device, so the builder's shift is a kernel rather \
                    than host arithmetic",
            },
            Exception {
                cpu: &[
                    "let ptr_a = a.view_mut().as_mut_ptr();",
                    "let ptr_ipiv = ipiv.as_mut_ptr();",
                    "let info = unsafe { B::driver_getri(order, n, ptr_a, lda, ptr_ipiv) };",
                    "map_lapack_info(info, \"Lapack GETRI\")?;",
                ],
                dev: &[
                    "let info = InfoSlot::new_f(device.stream(), \"Lapack GETRI\", InfoRule::AnyNonzero)?;",
                    "unsafe { DeviceBLAS::driver_getri(&device, order, n, &mut a, lda, &ipiv, &info)? };",
                    "info.report(&device, a.view())?;",
                ],
                reason: "rows M and P: the info contract is the `InfoSlot` (argument errors only: `?getrs` \
                    does not re-check the factorization) and the seam takes the tensors",
            },
        ],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_solve/potrf.rs",
        dev: "src/linalg/lapack_solve/potrf.rs",
        exceptions: &[Exception {
            cpu: &[
                "let ptr_a = a.view_mut().as_mut_ptr();",
                "let info = unsafe { B::driver_potrf(ColMajor, uplo_call, n, ptr_a, lda) };",
                "map_lapack_info(info, \"Lapack POTRF\")?;",
            ],
            dev: &[
                "let info = InfoSlot::new_f(device.stream(), \"Lapack POTRF\", InfoRule::AnyNonzero)?;",
                "unsafe { DeviceBLAS::driver_potrf(&device, ColMajor, uplo_call, n, &mut a, lda, &info)? };",
                "info.report(&device, a.view())?;",
            ],
            reason: "rows M and P: the info contract is the `InfoSlot`, and the seam returns `Result`",
        }],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_solve/sytrf.rs",
        dev: "src/linalg/lapack_solve/sytrf.rs",
        exceptions: &[
            Exception {
                cpu: &["return Ok((a.clone_to_mut(), ipiv, 0));"],
                dev: &["return Ok((a.clone_to_mut(), ipiv));"],
                reason: "row M: the empty-matrix arm cannot hand `info` back; `run_with_info` collects it \
                    from the slot, and a positive value is data rather than an error",
            },
            Exception {
                cpu: &[
                    "let ptr_a = a.view_mut().as_mut_ptr();",
                    "let ptr_ipiv = ipiv.as_mut_ptr();",
                    "let info = unsafe { B::driver_sytrf(order, uplo, n, ptr_a, lda, ptr_ipiv) };",
                    "if info < 0 {",
                    "map_lapack_info(info, \"Lapack SYTRF\")?;",
                    "}",
                    "Ok((a.clone_to_mut(), ipiv, info))",
                ],
                dev: &[
                    "let info = InfoSlot::new_f(device.stream(), \"Lapack SYTRF\", InfoRule::NegativeOnly)?;",
                    "unsafe { DeviceBLAS::driver_sytrf(&device, order, uplo, n, &mut a, lda, &mut ipiv, &info)? };",
                    "info.report(&device, a.view())?;",
                    "Ok((a.clone_to_mut(), ipiv))",
                ],
                reason: "rows M and P: the info contract is the `InfoSlot`, whose `NegativeOnly` rule is \
                    the CPU's `if info < 0`; the seam takes the tensors and returns `Result`, and a positive \
                    `info` is never read back",
            },
            Exception {
                cpu: &[
                    "let (a, ipiv, info) = self.run_with_info()?;",
                    "map_lapack_info(info, \"Lapack SYTRF\")?;",
                    "Ok((a, ipiv))",
                ],
                dev: &["self.run_with_info()"],
                reason: "row M: a positive `info` means `D(info, info)` is exactly zero with complete \
                    factors, so there is nothing to raise; the CPU maps every nonzero",
            },
        ],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_solve/sysv.rs",
        dev: "src/linalg/lapack_solve/sysv.rs",
        exceptions: &[Exception {
            cpu: &[
                "let ptr_a = a.view_mut().as_mut_ptr();",
                "let ptr_ipiv = ipiv.as_mut_ptr();",
                "let mut b_scratch = if nrhs == 0 { Some(zeros_f(([n.max(1)], &device))?.into_dim::<Ix1>()) } else { None };",
                "let ldb = if nrhs == 0 {",
                "match order {",
                "RowMajor => 1,",
                "ColMajor => n.max(1),",
                "}",
                "} else {",
                "b.view().testify_ld(order, \"B\")?",
                "};",
                "let ptr_b = match b_scratch.as_mut() {",
                "Some(scratch) => scratch.as_mut_ptr(),",
                "None => b.view_mut().as_mut_ptr(),",
                "};",
                "let info = unsafe { B::driver_sysv(order, uplo, n, nrhs, ptr_a, lda, ptr_ipiv, ptr_b, ldb) };",
                "map_lapack_info(info, \"Lapack SYSV\")?;",
            ],
            dev: &[
                "let info = InfoSlot::new_f(device.stream(), \"Lapack SYSV\", InfoRule::AnyNonzero)?;",
                "unsafe { DeviceBLAS::driver_sysv(&device, order, uplo, n, nrhs, &mut a, lda, &mut ipiv, &mut b, &info)? };",
                "info.report(&device, a.view())?;",
                "info.report(&device, b.view())?;",
            ],
            reason: "rows M and P: the info contract is the `InfoSlot` (reported on both outputs) and the \
                seam takes the tensors; zero `nrhs` skips the solve instead of passing a dummy `B`",
        }],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_eigh/syevd.rs",
        dev: "src/linalg/lapack_eigh/syevd.rs",
        exceptions: &[
            Exception {
                cpu: &["let lda = a.view().testify_ld(order, \"A\")?;"],
                dev: &[],
                reason: "row P: the leading dimension is derived from the tensor in the driver",
            },
            Exception {
                cpu: &["let ptr_a = a.view_mut().as_mut_ptr();"],
                dev: &[],
                reason: "row P: the operand pointer is taken in the driver from the tensor",
            },
            Exception {
                cpu: &[
                    "let info = unsafe { B::driver_syevd(order, jobz, uplo, n, ptr_a, lda, ptr_w) };",
                    "map_lapack_info(info, \"Lapack SYEVD\")?;",
                ],
                dev: &[
                    "let info = InfoSlot::new_f(device.stream(), \"Lapack SYEVD\", InfoRule::AnyNonzero)?;",
                    "unsafe { DeviceBLAS::driver_syevd(&device, order, jobz, uplo, n, &mut a, ptr_w, &info)? };",
                    "info.report(&device, a.view())?;",
                    "info.report(&device, w.view())?;",
                ],
                reason: "rows M and P: the info is the slot, and both outputs report it",
            },
        ],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_eigh/sygvd.rs",
        dev: "src/linalg/lapack_eigh/sygvd.rs",
        exceptions: &[
            Exception {
                cpu: &["let lda = a.view().testify_ld(order, \"A\")?;", "let ldb = b.view().testify_ld(order, \"B\")?;"],
                dev: &[],
                reason: "row P: the leading dimensions are derived from the tensors in the driver",
            },
            Exception {
                cpu: &["let ptr_a = a.view_mut().as_mut_ptr();", "let ptr_b = b.view_mut().as_mut_ptr();"],
                dev: &[],
                reason: "row P: the operand pointers are taken in the driver from the tensors",
            },
            Exception {
                cpu: &[
                    "let info = unsafe { B::driver_sygvd(order, itype, jobz, uplo, n, ptr_a, lda, ptr_b, ldb, ptr_w) };",
                    "map_lapack_info(info, \"Lapack SYGVD\")?;",
                ],
                dev: &[
                    "let info = InfoSlot::new_f(device.stream(), \"Lapack SYGVD\", InfoRule::AnyNonzero)?;",
                    "unsafe { DeviceBLAS::driver_sygvd(&device, order, itype, jobz, uplo, n, &mut a, &mut b, ptr_w, &info)? };",
                    "info.report(&device, a.view())?;",
                    "info.report(&device, w.view())?;",
                ],
                reason: "rows M and P: the info is the slot, and both outputs report it",
            },
        ],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/lu.rs",
        dev: "src/linalg/func_impl/lu.rs",
        exceptions: &[
            Exception {
                cpu: &[
                    "let nthreads = device.get_current_pool().map_or(1, |pool| pool.current_num_threads());",
                    "let task = || -> Result<()> {",
                ],
                dev: &["let mut task = || -> Result<()> {"],
                reason: "the device has no thread pool; calling the loop in place needs a mutable binding",
            },
            Exception {
                cpu: &["device.with_blas_num_threads(nthreads, task)?;"],
                dev: &["task()?;"],
                reason: "the device has no thread pool; the slice loop runs in place",
            },
        ],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/lu_factor.rs",
        dev: "src/linalg/func_impl/lu_factor.rs",
        exceptions: &[
            Exception {
                cpu: &[
                    "let nthreads = device.get_current_pool().map_or(1, |pool| pool.current_num_threads());",
                    "let task = || -> Result<()> {",
                ],
                dev: &["let mut task = || -> Result<()> {"],
                reason: "the device has no thread pool; calling the loop in place needs a mutable binding",
            },
            Exception {
                cpu: &["let (result, ipiv, _info) = ref_impl_lu_factor_f(slice.into())?;"],
                dev: &["let (result, ipiv) = ref_impl_lu_factor_f(slice.into())?;"],
                reason: "the device ref impl reads no `info` back (a singular slice is the builder's rule), so \
                    its tuple carries the pivots alone",
            },
            Exception {
                cpu: &[
                    "let offsets: Vec<usize> = IterLayout::new(piv_slice.layout(), TensorIterOrder::C)?.collect();",
                    "for (dst, &src) in offsets.iter().zip(ipiv.iter()) {",
                    "piv_slice.raw_mut()[*dst] = src;",
                    "}",
                ],
                dev: &["piv_slice.assign_f(ipiv.view())?;"],
                reason: "row M: the pivots stay on the device; the host offset walk is one strided copy kernel",
            },
            Exception {
                cpu: &["device.with_blas_num_threads(nthreads, task)?;"],
                dev: &["task()?;"],
                reason: "the device has no thread pool; the slice loop runs in place",
            },
        ],
    },
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/lu_solve.rs", dev: "src/linalg/func_impl/lu_solve.rs", exceptions: &[] },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/det.rs",
        dev: "src/linalg/func_impl/det.rs",
        exceptions: &[
            Exception {
                cpu: &[
                    "let mut out: Tensor<T, DeviceBLAS, IxD> = zeros_f((stack.batch_shape().to_vec(), &device))?;",
                    "let mut out_offsets = IterLayout::new(out.layout(), TensorIterOrder::C)?;",
                    "for i in 0..stack.len() {",
                ],
                dev: &[
                    "let n = stack.len();",
                    "let mut out: Tensor<T, DeviceBLAS, Ix1> = zeros_f(([n], &device))?.into_dim::<Ix1>();",
                    "for i in 0..n {",
                ],
                reason: "row M: the CPU writes the per-slice value through a host offset table; the device stages \
                    the values flat in the batch's C order and shapes them at the end",
            },
            Exception {
                cpu: &[
                    "let (sign, logabsdet) = ref_impl_slogdet_f(slice.into())?;",
                    "out.raw_mut()[out_offsets.next().unwrap_or(i)] = sign * logabsdet.exp();",
                ],
                dev: &[
                    "let value = ref_impl_det_f(slice.into())?;",
                    "out.i_mut(i).assign_f(value.view().into_dim::<IxD>())?;",
                ],
                reason: "row M: the value is a device scalar (the determinant kernel computes the CPU's \
                    `sign * logabsdet.exp()` in one launch), so the slice writes it with a copy kernel",
            },
            Exception {
                cpu: &["Ok(out)"],
                dev: &["out.into_shape_f(stack.batch_shape())"],
                reason: "row M: the flat staging becomes the batch-shaped output (a layout change, no copy)",
            },
        ],
    },
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/slogdet.rs", dev: "src/linalg/func_impl/slogdet.rs", exceptions: &[] },
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/slogdet.rs", dev: "src/linalg/func_impl/slogdet.rs", exceptions: &[] },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/inv.rs",
        dev: "src/linalg/func_impl/inv.rs",
        exceptions: &[
            Exception {
                cpu: &[
                    "let nthreads = device.get_current_pool().map_or(1, |pool| pool.current_num_threads());",
                    "let task = || -> Result<()> {",
                ],
                dev: &["let mut task = || -> Result<()> {"],
                reason: "the device has no thread pool; calling the loop in place needs a mutable binding",
            },
            Exception {
                cpu: &["device.with_blas_num_threads(nthreads, task)?;"],
                dev: &["task()?;"],
                reason: "the device has no thread pool; the slice loop runs in place",
            },
        ],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/ldl.rs",
        dev: "src/linalg/func_impl/ldl.rs",
        exceptions: &[
            Exception {
                cpu: &[
                    "let nthreads = device.get_current_pool().map_or(1, |pool| pool.current_num_threads());",
                    "let task = || -> Result<()> {",
                ],
                dev: &["let mut task = || -> Result<()> {"],
                reason: "the device has no thread pool; calling the loop in place needs a mutable binding",
            },
            Exception {
                cpu: &["device.with_blas_num_threads(nthreads, task)?;"],
                dev: &["task()?;"],
                reason: "the device has no thread pool; the slice loop runs in place",
            },
        ],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/matrix_power.rs",
        dev: "src/linalg/func_impl/matrix_power.rs",
        exceptions: &[],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_qr/geqrf.rs",
        dev: "src/linalg/lapack_qr/geqrf.rs",
        exceptions: &[Exception {
            cpu: &[
                "let ptr_a = a.view_mut().as_mut_ptr();",
                "let ptr_tau = tau.as_mut_ptr();",
                "let info = unsafe { B::driver_geqrf(order, m, n, ptr_a, lda, ptr_tau) };",
                "map_lapack_info(info, \"Lapack GEQRF\")?;",
            ],
            dev: &[
                "let info = InfoSlot::new_f(device.stream(), \"Lapack GEQRF\", InfoRule::AnyNonzero)?;",
                "unsafe { DeviceBLAS::driver_geqrf(&device, order, m, n, &mut a, lda, &mut tau, &info)? };",
                "info.report(&device, a.view())?;",
            ],
            reason: "rows M and P: the info contract is the `InfoSlot`, and the seam returns `Result`",
        }],
    },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_qr/orgqr.rs",
        dev: "src/linalg/lapack_qr/orgqr.rs",
        exceptions: &[Exception {
            cpu: &[
                "let ptr_a = a.view_mut().as_mut_ptr();",
                "let ptr_tau = tau.as_ptr();",
                "let info = unsafe { B::driver_orgqr(order, m, n, k, ptr_a, lda, ptr_tau) };",
                "map_lapack_info(info, \"Lapack ORGQR\")?;",
            ],
            dev: &[
                "let info = InfoSlot::new_f(device.stream(), \"Lapack ORGQR\", InfoRule::AnyNonzero)?;",
                "unsafe { DeviceBLAS::driver_orgqr(&device, order, m, n, k, &mut a, lda, &tau, &info)? };",
                "info.report(&device, a.view())?;",
            ],
            reason: "rows M and P: the info contract is the `InfoSlot`, and the seam returns `Result`",
        }],
    },
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/qr.rs", dev: "src/linalg/func_impl/qr.rs", exceptions: &[] },
    Pair {
        cpu: "rstsr-blas-traits/src/lapack_svd/gesvd.rs",
        dev: "src/linalg/lapack_svd/gesvd.rs",
        exceptions: &[
            Exception {
                cpu: &["let mut superb = unsafe { empty_f(([minmn.saturating_sub(1)], &device))?.into_dim::<Ix1>() };"],
                dev: &["let superb = zeros_f(([minmn.saturating_sub(1)], &device))?.into_dim::<Ix1>();"],
                reason: "the generic cuSOLVER entry returns no `superb`: the bidiagonal data stays in its \
                         workspace, so the output is the zero-filled slot of the CPU's shape",
            },
            Exception {
                cpu: &["let info = unsafe {", "B::driver_gesvd("],
                dev: &[
                    "let info = InfoSlot::new_f(device.stream(), \"Lapack GESVD\", InfoRule::AnyNonzero)?;",
                    "unsafe {",
                    "DeviceBLAS::driver_gesvd(",
                    "&device,",
                ],
                reason: "rows M and P: the info contract is the `InfoSlot`, and the seam takes the device",
            },
            Exception {
                cpu: &["a.view_mut().as_mut_ptr(),"],
                dev: &["&mut a,"],
                reason: "row P: the operand passes as a tensor, not a pointer",
            },
            Exception {
                cpu: &["s.as_mut_ptr(),", "u_f.as_mut().map_or(std::ptr::null_mut(), |u| u.as_mut_ptr()),"],
                dev: &["&mut s,", "u_f.as_mut(),"],
                reason: "row P: the operands pass as tensors; the seam maps the absent ones itself",
            },
            Exception {
                cpu: &["vt_f.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr()),"],
                dev: &["vt_f.as_mut(),"],
                reason: "row P: see the U operand above",
            },
            Exception {
                cpu: &["superb.as_mut_ptr(),", ")"],
                dev: &["&info,", ")?"],
                reason: "row M: the seam ends with the info slot and returns `Result`; `superb` is no operand \
                         of the generic entry",
            },
            Exception {
                cpu: &["map_lapack_info(info, \"Lapack GESVD\")?;"],
                dev: &["info.report(&device, a.view())?;"],
                reason: "row M: the info lives on the device and is reported per output, without a host wait",
            },
        ],
    },
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/svd.rs", dev: "src/linalg/func_impl/svd.rs", exceptions: &[] },
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/svdvals.rs", dev: "src/linalg/func_impl/svdvals.rs", exceptions: &[] },
    Pair { cpu: "rstsr-linalg-traits/src/blas_impl/pinv.rs", dev: "src/linalg/func_impl/pinv.rs", exceptions: &[] },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/matrix_rank.rs",
        dev: "src/linalg/func_impl/matrix_rank.rs",
        exceptions: &[
            Exception {
                cpu: &["let rb = into_broadcast_f(t.view(), batch_shape)?;"],
                dev: &["let rb = into_broadcast_f(t.view(), batch_shape.clone())?;"],
                reason: "the device's host-side count below uses the batch shape after the tolerance \
                         broadcast, so the broadcast borrows a clone",
            },
            Exception {
                cpu: &["mask.sum_with_args_f((k_ax, false))"],
                dev: &[
                    "let s_stack = StackLayout::new(s.layout(), 1, order)?;",
                    "let k = s_stack.inner_shape()[0];",
                    "let mask_host: Vec<bool> = crate::transfer::d2h_full(mask.view().raw())?;",
                    "let offsets: Vec<usize> =",
                    "(0..s_stack.len()).map(|i| s_stack.slice_layout(i).map(|l| l.offset())).collect::<Result<_>>()?;",
                    "let mut out: Tensor<usize, DeviceBLAS, IxD> = zeros_f((batch_shape.clone(), &device))?;",
                    "let out_stack = StackLayout::new(out.view().layout(), 0, order)?;",
                    "for (i, offset) in offsets.iter().enumerate() {",
                    "let count = (0..k).filter(|&j| mask_host[offset + j]).count();",
                    "let mut slice = stack_slice_at_mut(out.view_mut(), &out_stack, i)?;",
                    "slice.fill(count);",
                    "}",
                    "Ok(out)",
                ],
                reason: "the device has no `bool` reduction (`ReduceAcc` covers the floats only): the mask is \
                         read once and each matrix's count is filled as a scalar",
            },
        ],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/norm.rs",
        dev: "src/linalg/func_impl/norm.rs",
        exceptions: &[
            // the device's reduce kernel contracts one contiguous block, so a
            // strided operand is materialized first (the CPU reduces in place)
            Exception {
                cpu: &[],
                dev: &[
                    "let owned;",
                    "let a = if a.layout().c_contig() || a.layout().f_contig() {",
                    "a",
                    "} else {",
                    "owned = to_contig_f(&a, device.default_order())?.into_owned();",
                    "owned.view().into_dyn()",
                    "};",
                ],
                reason: "row S: the device's reduce kernel contracts one contiguous block; a strided \
                         operand is materialized first (the CPU reduces it in place)",
            },
            Exception {
                cpu: &[],
                dev: &[
                    "let owned;",
                    "let a = if a.layout().c_contig() || a.layout().f_contig() {",
                    "a",
                    "} else {",
                    "owned = to_contig_f(&a, device.default_order())?.into_owned();",
                    "owned.view().into_dyn()",
                    "};",
                ],
                reason: "row S: the same materialization in the vector half",
            },
        ],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/solve_general.rs",
        dev: "src/linalg/func_impl/solve_general.rs",
        exceptions: &[],
    },
    Pair {
        cpu: "rstsr-linalg-traits/src/blas_impl/solve_symmetric.rs",
        dev: "src/linalg/func_impl/solve_symmetric.rs",
        exceptions: &[],
    },
];

fn crate_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn manifest(relative: &str) -> PathBuf {
    crate_dir().join(relative)
}

fn read(relative: &str) -> String {
    let path = manifest(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

fn cpu_read(relative: &str) -> String {
    let path = manifest("../../").join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// The functions of a file whose bodies are the pair's substance: `pub`, and
/// `pub(crate)` where a crate-private bound (the reduce accumulator) keeps the
/// twin from being public.
fn pub_fns(src: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    let mut offset = 0;
    for line in src.split_inclusive('\n') {
        if let Some(name) = pub_fn_name(line) {
            if let Some(open) = src[offset..].find('{') {
                let open = offset + open;
                let close = matching_brace(src, open);
                out.push((name, statements(&src[open + 1..close])));
            }
        }
        offset += line.len();
    }
    out
}

fn pub_fn_name(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix("pub(crate) ").or_else(|| trimmed.strip_prefix("pub "))?;
    let rest = rest.strip_prefix("unsafe ").unwrap_or(rest);
    let rest = rest.strip_prefix("fn ")?;
    let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
    (!name.is_empty()).then_some(name)
}

fn matching_brace(src: &str, open: usize) -> usize {
    let bytes = src.as_bytes();
    let mut depth = 0usize;
    let mut i = open;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
            },
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            },
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            },
            _ => {},
        }
        i += 1;
    }
    panic!("unbalanced braces");
}

fn statements(body: &str) -> Vec<String> {
    body.lines().filter_map(normalize_line).collect()
}

fn normalize_line(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with("//") {
        return None;
    }
    let mut s = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    for (from, to) in SUBSTITUTIONS {
        s = s.replace(from, to);
    }
    if DROPPED_LINES.contains(&s.as_str()) {
        return None;
    }
    Some(unwrap_poison(&s))
}

/// `with_slice_index(i, || f(..))?;` is the device's `f(..)?;`: the wrapper
/// only carries the slice index to the poison slot.
fn unwrap_poison(line: &str) -> String {
    const NEEDLE: &str = "with_slice_index(i, || ";
    let Some(start) = line.find(NEEDLE) else {
        return line.to_string();
    };
    let open = start + "with_slice_index".len();
    let inner_start = start + NEEDLE.len();
    let mut depth = 0usize;
    let mut close = None;
    for (i, c) in line[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            },
            _ => {},
        }
    }
    let Some(close) = close else {
        return line.to_string();
    };
    format!("{}{}{}", &line[..start], &line[inner_start..close], &line[close + 1..])
}

#[derive(Default)]
struct Hunk {
    removed: Vec<String>,
    added: Vec<String>,
}

impl Hunk {
    fn is_empty(&self) -> bool {
        self.removed.is_empty() && self.added.is_empty()
    }
}

/// The difference of two statement lists, as the edit script's runs.
fn lcs_hunks(a: &[String], b: &[String]) -> Vec<Hunk> {
    let (n, m) = (a.len(), b.len());
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a[i] == b[j] { dp[i + 1][j + 1] + 1 } else { dp[i + 1][j].max(dp[i][j + 1]) };
        }
    }
    let mut hunks = Vec::new();
    let mut cur = Hunk::default();
    let (mut i, mut j) = (0, 0);
    while i < n && j < m {
        if a[i] == b[j] {
            if !cur.is_empty() {
                hunks.push(std::mem::take(&mut cur));
            }
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            cur.removed.push(a[i].clone());
            i += 1;
        } else {
            cur.added.push(b[j].clone());
            j += 1;
        }
    }
    cur.removed.extend_from_slice(&a[i..]);
    cur.added.extend_from_slice(&b[j..]);
    if !cur.is_empty() {
        hunks.push(cur);
    }
    hunks
}

fn same(declared: &[&str], found: &[String]) -> bool {
    declared.len() == found.len() && declared.iter().zip(found).all(|(a, b)| *a == b.as_str())
}

fn render(pair: &Pair, name: &str, hunk: &Hunk) -> String {
    let mut s = format!("\n{}: `pub fn {name}`\n  cpu: &[\n", pair.cpu);
    for line in &hunk.removed {
        s.push_str(&format!("      {line:?},\n"));
    }
    s.push_str("  ],\n  dev: &[\n");
    for line in &hunk.added {
        s.push_str(&format!("      {line:?},\n"));
    }
    s.push_str("  ],\n");
    s
}

#[test]
fn the_twin_bodies_are_statement_for_statement() {
    let mut failures = String::new();
    for pair in PAIRS {
        let cpu_src = cpu_read(pair.cpu);
        let dev_src = read(pair.dev);
        let cpu_fns = pub_fns(&cpu_src);
        let dev_fns = pub_fns(&dev_src);
        let mut used = vec![false; pair.exceptions.len()];

        for (name, _) in &cpu_fns {
            if !dev_fns.iter().any(|(dev, _)| dev == name) {
                let declared =
                    ABSENT_FUNCTIONS.iter().any(|(dev, f, reason)| *dev == pair.dev && f == name && !reason.is_empty());
                if !declared {
                    failures.push_str(&format!("\n{}: the twin has no `pub fn {name}`\n", pair.cpu));
                }
            }
        }
        for (name, dev_body) in &dev_fns {
            let Some((_, cpu_body)) = cpu_fns.iter().find(|(cpu, _)| cpu == name) else {
                failures.push_str(&format!("\n{}: `pub fn {name}` has no CPU source\n", pair.cpu));
                continue;
            };
            for hunk in lcs_hunks(cpu_body, dev_body) {
                let matched = pair
                    .exceptions
                    .iter()
                    .enumerate()
                    .position(|(i, e)| !used[i] && same(e.cpu, &hunk.removed) && same(e.dev, &hunk.added));
                match matched {
                    Some(i) => used[i] = true,
                    None => failures.push_str(&render(pair, name, &hunk)),
                }
            }
        }

        for (i, exception) in pair.exceptions.iter().enumerate() {
            if !used[i] {
                failures.push_str(&format!(
                    "\n{}: stale exception ({}), neither side has it any more\n",
                    pair.cpu, exception.reason
                ));
            }
        }
    }
    assert!(failures.is_empty(), "the twin bodies drifted:{failures}");
}

/// Every device entry and builder has a row above, and every row's files exist.
#[test]
fn every_device_entry_and_builder_has_a_parity_row() {
    let mut device = Vec::new();
    let entries = manifest("src/linalg/func_impl");
    collect(&entries, &mut device);
    let linalg = manifest("src/linalg");
    for family in std::fs::read_dir(&linalg).expect("cannot read src/linalg") {
        let family = family.expect("cannot read src/linalg");
        let name = family.file_name().into_string().expect("a directory name");
        let builder = name == "blas3" || name.starts_with("lapack_");
        if family.path().is_dir() && builder {
            collect(&family.path(), &mut device);
        }
    }

    for path in &device {
        assert!(
            PAIRS.iter().any(|pair| pair.dev == path),
            "{path}: a device twin without a statement-parity row (add it to PAIRS)"
        );
    }
    for pair in PAIRS {
        assert!(manifest(pair.dev).is_file(), "{}: the row's device file is missing", pair.dev);
        assert!(manifest("../../").join(pair.cpu).is_file(), "{}: the row's CPU file is missing", pair.cpu);
    }
}

/// Crate-relative paths of the `*.rs` files under `dir`, `mod.rs` excluded.
fn collect(dir: &Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|_| panic!("cannot read {}", dir.display())) {
        let entry = entry.expect("a directory entry");
        let name = entry.file_name().into_string().expect("a file name");
        let path = entry.path();
        if path.is_dir() {
            collect(&path, out);
        } else if name.ends_with(".rs") && name != "mod.rs" {
            out.push(
                path.strip_prefix(crate_dir()).expect("under the crate root").to_string_lossy().replace('\\', "/"),
            );
        }
    }
}
