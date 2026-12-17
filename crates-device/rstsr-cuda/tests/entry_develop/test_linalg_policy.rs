//! Compute policies of the linalg and cuTENSOR drivers, on hardware: the `trsm` typed BLAS-3
//! entry, the cuSOLVER LAPACK drivers (through their builders/entries) and the cuTENSOR
//! contractions, each against the device's declared capability gate
//! ([`DeviceCuda::compute_capabilities`]) rather than a hard-coded compute capability.
//!
//! The contracts under test: default and `Pedantic` arithmetic solve every served dtype; a
//! `Reduced` rule that the family cannot serve is an error naming the rule and suggesting
//! `ComputePolicy::Effective`; `Emulated` follows the capability gate (and cuSOLVER additionally
//! refuses it under `verify_compute`, but never under `WorkspacePolicy::None`); an exhausted
//! rule list names every attempted rule; and appending `ComputePolicy::Effective` rescues a
//! list whose head does not fit. Composite entries (`qr`, `pinv`, `matrix_power`, `lstsq`) resolve
//! the rules per driver call.

use core::ops::{Add, Mul, Sub};

use num::Complex;
use rstsr::prelude::linalg::QrMode;
use rstsr::prelude::*;
use rstsr_cuda::cublas_wrap::CublasScalar;
use rstsr_cuda::cusolver_wrap::CusolverScalar;
use rstsr_cuda::driver_impl::cublas::blas3::trsm::CublasTrsmScalar;
use rstsr_cuda::driver_impl::cusolver::eig::xgeev::CudaGeevFloat;
use rstsr_cuda::driver_impl::cusolver::qr::orgqr::CusolverOrgqrScalar;
use rstsr_cuda::driver_impl::cusolver::solve::sytrf::CusolverSytrfScalar;
use rstsr_cuda::dtype::{CudaBlasFloat, CudaDType};
use rstsr_cuda::prelude_dev::*;

/// Uniform data in `[-1, 1)`, seeded deterministically.
fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

/// A device with the given flag edits pinned on it.
fn dev(edit: impl FnOnce(&mut CudaRuntimeFlags)) -> DeviceCuda {
    let mut flags = CudaRuntimeFlags::default();
    edit(&mut flags);
    DeviceCuda::new(0).with_flags(flags)
}

/// One compute rule for the output storage type of `T`.
fn rule<T: CudaDType>(policy: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    vec![ComputeRule::for_dtype_f::<T>(policy).rstsr_unwrap()]
}

/// Two rules for the output of `T`: the policies in order.
fn rules<T: CudaDType>(first: impl Into<ComputeMode>, second: impl Into<ComputeMode>) -> Vec<ComputeRule> {
    vec![ComputeRule::for_dtype_f::<T>(first).rstsr_unwrap(), ComputeRule::for_dtype_f::<T>(second).rstsr_unwrap()]
}

/// The (flattened) message of a call that must fail.
fn err_msg<T>(res: Result<T>) -> String {
    match res {
        Ok(_) => panic!("the call should have failed"),
        Err(e) => format!("{e:?}").chars().filter(|&c| c != '\n').collect(),
    }
}

/// `max |got - want| / max |want|` over `f64` slices.
fn rel_err(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0, |s: f64, &x| s.max(x.abs()));
    got.iter().zip(want).map(|(&g, &w)| (g - w).abs()).fold(0.0, |e: f64, d| e.max(d)) / scale
}

/// Host arithmetic shared by the `f64` and `Complex<f64>` reconstruction checks: conjugation and
/// a squared magnitude, the only spots where the real and complex paths differ.
trait Host:
    Copy + Send + Sync + 'static + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + num::Zero + num::One
{
    /// The complex conjugate (identity on the reals).
    fn conj(self) -> Self;
    /// The squared magnitude.
    fn norm2(self) -> f64;
}

impl Host for f64 {
    fn conj(self) -> Self {
        self
    }
    fn norm2(self) -> f64 {
        self * self
    }
}

impl Host for f32 {
    fn conj(self) -> Self {
        self
    }
    fn norm2(self) -> f64 {
        (self * self) as f64
    }
}

impl Host for Complex<f64> {
    fn conj(self) -> Self {
        Complex::new(self.re, -self.im)
    }
    fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Row-major `n x n` product of host slices, conjugating `b` when asked (the Hermitian factor).
fn mm<T: Host>(a: &[T], b: &[T], n: usize, conj_b: bool) -> Vec<T> {
    let mut c = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = T::zero();
            for t in 0..n {
                let bv = if conj_b { b[t * n + j].conj() } else { b[t * n + j] };
                acc = acc + a[i * n + t] * bv;
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// Row-major `n x n` matrix times an `n` vector.
fn mv<T: Host>(a: &[T], x: &[T], n: usize) -> Vec<T> {
    (0..n).map(|i| (0..n).map(|j| a[i * n + j] * x[j]).fold(T::zero(), |s, v| s + v)).collect()
}

/// `A A^H` of a row-major `n x n` factor (the Gram product; `a` is indexed by column on the
/// right, unlike [`mm`]).
fn gram<T: Host>(a: &[T], n: usize) -> Vec<T> {
    let mut c = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            c[i * n + j] = (0..n).map(|t| a[i * n + t] * a[j * n + t].conj()).fold(T::zero(), |s, v| s + v);
        }
    }
    c
}

/// The `n x n` identity.
fn eye<T: Host>(n: usize) -> Vec<T> {
    let mut e = vec![T::zero(); n * n];
    for i in 0..n {
        e[i * n + i] = T::one();
    }
    e
}

/// Scaled elementwise distance: `max norm(x - y) / max norm(y)`.
fn vdiff<T: Host>(x: &[T], y: &[T]) -> f64 {
    let scale = y.iter().map(|v| v.norm2()).fold(0.0f64, f64::max).sqrt();
    let d = x.iter().zip(y).map(|(a, b)| (*a - *b).norm2()).fold(0.0f64, f64::max).sqrt();
    if scale == 0.0 {
        d
    } else {
        d / scale
    }
}

/// The read-back lower triangle of a factor: everything above the diagonal is zeroed (the other
/// triangle of an in-place factorization is not part of the result).
fn lower_of<T: Host>(l: &[T], n: usize) -> Vec<T> {
    let mut out = l.to_vec();
    for i in 0..n {
        for j in (i + 1)..n {
            out[i * n + j] = T::zero();
        }
    }
    out
}

/// An SPD (Hermitian for the complex case) host matrix: `M^T M + n I`.
fn spd_real(n: usize, seed: u64) -> Vec<f64> {
    let m = data(n * n, seed);
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] =
                (0..n).map(|t| m[t * n + i] * m[t * n + j]).sum::<f64>() + if i == j { n as f64 } else { 0.0 };
        }
    }
    a
}

/// A Hermitian positive-definite host matrix: `M^H M + n I`, complex parts from the data.
fn spd_herm(n: usize, seed: u64) -> Vec<Complex<f64>> {
    let (re, im) = (data(n * n, seed), data(n * n, seed + 31));
    let m: Vec<Complex<f64>> = re.into_iter().zip(im).map(|(re, im)| Complex::new(re, im)).collect();
    let mut a = vec![Complex::new(0.0, 0.0); n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = Complex::new(0.0, 0.0);
            for t in 0..n {
                acc += m[t * n + i].conj() * m[t * n + j];
            }
            if i == j {
                acc += Complex::new(n as f64, 0.0);
            }
            a[i * n + j] = acc;
        }
    }
    a
}

/// A well-conditioned unit-width lower triangle (diagonal in `2..3`), a known solution and its
/// right-hand side `l @ x`: the triangular system the `trsm` cases solve.
fn tri_system(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let l: Vec<f64> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            if i == j {
                2.0 + 0.5 * ((i * 7) % 5) as f64
            } else if i > j {
                data(n * n, 77)[idx]
            } else {
                0.0
            }
        })
        .collect();
    let x = data(n, 78).into_iter().map(|v| v * 0.5).collect::<Vec<_>>();
    let b = (0..n).map(|i| (0..n).map(|j| l[i * n + j] * x[j]).sum::<f64>()).collect::<Vec<_>>();
    (l, b, x)
}

/// An `n x n` device matrix from host values.
fn mat<T: CudaDType>(v: Vec<T>, d: &DeviceCuda, n: usize) -> Tensor<T, DeviceCuda, Ix2> {
    rt::asarray((v, d)).into_shape([n, n]).into_dim::<Ix2>()
}

/// An `n` device vector from host values.
fn vecn<T: CudaDType>(v: Vec<T>, d: &DeviceCuda) -> Tensor<T, DeviceCuda, Ix1> {
    rt::asarray((v, d)).into_dim::<Ix1>()
}

/// Row-major host values of an `Ix2` device tensor.
fn host2<T: CudaDType, D: rstsr_core::prelude_dev::DimAPI>(t: &Tensor<T, DeviceCuda, D>) -> Vec<T> {
    crate::host_nd(t)
}

/// Row-major host values of an `Ix1` device tensor.
fn host1<T: CudaDType, D: rstsr_core::prelude_dev::DimAPI>(t: &Tensor<T, DeviceCuda, D>) -> Vec<T> {
    crate::host_nd(t)
}

/* #region A. trsm (family Blas3) */

/// One triangular solve on `d`, checked against the known solution.
fn trsm_case<T>(d: &DeviceCuda, to: fn(f64) -> T, of: fn(T) -> f64, tol: f64, what: &str)
where
    T: CublasTrsmScalar,
{
    let n = 8usize;
    let (l, b, x) = tri_system(n);
    let l = mat(l.into_iter().map(to).collect(), d, n);
    let b = vecn(b.into_iter().map(to).collect(), d);
    let want: Vec<f64> = x.iter().map(|v| to(*v)).map(of).collect();
    let y = rt::linalg::solve_triangular_f((l.view(), b.view(), Lower)).rstsr_unwrap();
    let got: Vec<f64> = host1(&y).into_iter().map(of).collect();
    let err = rel_err(&got, &want);
    eprintln!("  [{what}] max rel err {err:.3e}");
    assert!(err <= tol, "{what}: max rel err {err:.3e} > {tol:.1e}");
}

/// The error of a triangular solve on `d` (which must fail).
fn trsm_err<T>(d: &DeviceCuda, to: fn(f64) -> T) -> String
where
    T: CublasTrsmScalar,
{
    let n = 8usize;
    let (l, b, _) = tri_system(n);
    let l = mat(l.into_iter().map(to).collect(), d, n);
    let b = vecn(b.into_iter().map(to).collect(), d);
    err_msg(rt::linalg::solve_triangular_f((l.view(), b.view(), Lower)))
}

/// Default flags and `[Pedantic]` both solve a well-conditioned triangular system in every
/// served dtype.
#[test]
fn trsm_default_and_pedantic_solve_every_dtype() {
    require_device!();
    let plain = dev(|_| ());
    let pedantic = dev(|f| f.compute_fallback = ComputeRule::for_all(ComputePolicy::Pedantic));
    for (d, name) in [(plain, "default"), (pedantic, "pedantic")] {
        trsm_case::<f32>(&d, |x| x as f32, f64::from, 1e-5, &format!("trsm f32 {name}"));
        trsm_case::<f64>(&d, |x| x, |x| x, 1e-12, &format!("trsm f64 {name}"));
        trsm_case::<Complex<f32>>(
            &d,
            |x| Complex::new(x as f32, 0.0),
            |z| z.re as f64,
            1e-5,
            &format!("trsm c32 {name}"),
        );
        trsm_case::<Complex<f64>>(&d, |x| Complex::new(x, 0.0), |z| z.re, 1e-12, &format!("trsm c64 {name}"));
    }
}

/// `Reduced(Tf32)` solves `f32` and `c32`; the same rule on a 64-bit output and the other
/// down-conversions on `c32` are exhausted errors that suggest `ComputePolicy::Effective`.
#[test]
fn trsm_reduced_tf32_fits_f32_and_c32_only() {
    require_device!();
    let d = dev(|f| f.compute_fallback = rule::<f32>(ComputePolicy::Reduced(Reduction::Tf32)));
    trsm_case::<f32>(&d, |x| x as f32, f64::from, 1e-2, "trsm f32 reduced tf32");
    let d = dev(|f| f.compute_fallback = rule::<Complex<f32>>(ComputePolicy::Reduced(Reduction::Tf32)));
    trsm_case::<Complex<f32>>(&d, |x| Complex::new(x as f32, 0.0), |z| z.re as f64, 1e-2, "trsm c32 reduced tf32");

    let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Reduced(Reduction::Tf32)));
    let msg = trsm_err(&d, |x| x);
    assert!(msg.contains("ComputePolicy::Effective"), "f64 tf32: {msg}");
    let d = dev(|f| f.compute_fallback = rule::<Complex<f64>>(ComputePolicy::Reduced(Reduction::Tf32)));
    let msg = trsm_err(&d, |x| Complex::new(x, 0.0));
    assert!(msg.contains("ComputePolicy::Effective"), "c64 tf32: {msg}");

    for reduction in [Reduction::Fp16, Reduction::Bf16] {
        let d = dev(|f| f.compute_fallback = rule::<Complex<f32>>(ComputePolicy::Reduced(reduction)));
        let msg = trsm_err(&d, |x| Complex::new(x as f32, 0.0));
        assert!(msg.contains("ComputePolicy::Effective"), "c32 {reduction}: {msg}");
    }
}

/// `Emulated` follows the capability gate of the `Blas3` family, branching on
/// `compute_capabilities()` rather than a hard-coded compute capability.
#[test]
fn trsm_emulated_follows_capability() {
    require_device!();
    let caps = DeviceCuda::new(0).compute_capabilities();
    if caps.supports(ComputeOpFamily::Blas3, OutputType::F64, ComputePolicy::Emulated) {
        let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Emulated));
        trsm_case::<f64>(&d, |x| x, |x| x, 1e-10, "trsm f64 emulated");
        let d = dev(|f| f.compute_fallback = rule::<Complex<f64>>(ComputePolicy::Emulated));
        trsm_case::<Complex<f64>>(&d, |x| Complex::new(x, 0.0), |z| z.re, 1e-10, "trsm c64 emulated");
        // the emulation needs a workspace: `WorkspacePolicy::None` refuses it
        let d = dev(|f| {
            f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
            f.workspace_policy = WorkspacePolicy::None;
        });
        let msg = trsm_err(&d, |x| x);
        assert!(msg.contains("workspace"), "f64 emulated without workspace: {msg}");
    } else {
        let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Emulated));
        let msg = trsm_err(&d, |x| x);
        assert!(msg.contains("fixed-point") || msg.contains("compute capability"), "f64 emulated: {msg}");
    }

    let d = dev(|f| f.compute_fallback = rule::<f32>(ComputePolicy::Emulated));
    if caps.supports(ComputeOpFamily::Blas3, OutputType::F32, ComputePolicy::Emulated) {
        trsm_case::<f32>(&d, |x| x as f32, f64::from, 1e-4, "trsm f32 emulated");
    } else {
        let msg = trsm_err(&d, |x| x as f32);
        assert!(msg.contains("BF16x9"), "f32 emulated: {msg}");
    }
}

/// A rule list is tried in order: the head that does not fit is skipped for the fitting tail, and
/// a list with no fitting rule is an error naming the rule index and the `Effective` suggestion.
#[test]
fn trsm_exhaustion_names_every_rule() {
    require_device!();
    let d =
        dev(|f| f.compute_fallback = rules::<f64>(ComputePolicy::Reduced(Reduction::Tf32), ComputePolicy::Pedantic));
    trsm_case::<f64>(&d, |x| x, |x| x, 1e-12, "trsm f64 tf32 -> pedantic");

    let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Reduced(Reduction::Tf32)));
    let msg = trsm_err(&d, |x| x);
    assert!(msg.contains("rule#0") && msg.contains("ComputePolicy::Effective"), "{msg}");
}

/// Appending `ComputePolicy::Effective` rescues an `Emulated` head whatever the gate says.
#[test]
fn trsm_effective_appended_rescues_emulated() {
    require_device!();
    let d = dev(|f| f.compute_fallback = rules::<f32>(ComputePolicy::Emulated, ComputePolicy::Effective));
    trsm_case::<f32>(&d, |x| x as f32, f64::from, 1e-5, "trsm f32 emulated -> effective");
}

/* #endregion */

/* #region B. cuSOLVER drivers (family Cusolver) */

/// Every checked reconstruction of one driver set, at the caller's tolerance. The linalg
/// builders resolve `compute_fallback` per driver call, so whatever the flags say each entry
/// below hits its own cuSOLVER routine.
fn cusolver_case<T>(
    data_of: fn(usize, u64) -> Vec<T>,
    name: &str,
    tol: f64,
    edit: impl Fn(&mut CudaRuntimeFlags) + Copy,
) where
    T: CudaBlasFloat + CusolverScalar + CublasScalar + CusolverOrgqrScalar + CusolverSytrfScalar + Host,
    T::Real: CudaDType,
    T: num::NumCast,
    T::Real: num::NumCast,
{
    let n = 6usize;
    let d = dev(edit);
    let av = data_of(n, 1);
    let a = mat(av.clone(), &d, n);

    // cholesky: L L^H = A
    let l = rt::linalg::cholesky(a.view());
    let lv = lower_of(&host2(&l), n);
    let recon = gram(&lv, n);
    let err = vdiff(&recon, &av);
    assert!(err <= tol, "{name} cholesky: rel err {err:.3e} > {tol:.1e}");

    // eigh: A V = V diag(w)
    let res = rt::linalg::eigh_f(a.view()).rstsr_unwrap();
    let w = crate::host_nd(&res.eigenvalues);
    let v = host2(&res.eigenvectors);
    let diag: Vec<T> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            if i == j {
                num::cast::cast::<T::Real, T>(w[j]).expect("eigenvalue casts into the storage type")
            } else {
                T::zero()
            }
        })
        .collect();
    let err = vdiff(&mm(&av, &v, n, false), &mm(&v, &diag, n, false));
    assert!(err <= tol, "{name} eigh: rel err {err:.3e} > {tol:.1e}");

    // lu_factor: P A = L U
    let packed = rt::linalg::lu_factor_f(a.view()).rstsr_unwrap();
    let lu = host2(&packed.lu);
    let piv = crate::host_nd(&packed.piv);
    let mut pa = av.clone();
    for (i, p) in piv.iter().enumerate() {
        for j in 0..n {
            pa.swap(i * n + j, p * n + j);
        }
    }
    let mut l = vec![T::zero(); n * n];
    let mut u = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                l[i * n + j] = T::one();
                u[i * n + j] = lu[i * n + j];
            } else if i > j {
                l[i * n + j] = lu[i * n + j];
            } else {
                u[i * n + j] = lu[i * n + j];
            }
        }
    }
    let err = vdiff(&mm(&l, &u, n, false), &pa);
    assert!(err <= tol, "{name} lu_factor: rel err {err:.3e} > {tol:.1e}");

    // solve_general and solve_symmetric: A x = b
    let bv: Vec<T> = data_of(n, 2).into_iter().take(n).collect();
    let b = vecn(bv.clone(), &d);
    let x = rt::linalg::solve_general_f((a.view(), b.view())).rstsr_unwrap();
    let err = vdiff(&mv(&av, &host1(&x), n), &bv);
    assert!(err <= tol, "{name} solve_general: rel err {err:.3e} > {tol:.1e}");
    let x = rt::linalg::solve_symmetric_f((a.view(), b.view())).rstsr_unwrap();
    let err = vdiff(&mv(&av, &host1(&x), n), &bv);
    assert!(err <= tol, "{name} solve_symmetric: rel err {err:.3e} > {tol:.1e}");

    // ldl: the factored results are complete and finite (the symmetric solve above carries the
    // residual of the family)
    let ldl = rt::linalg::ldl_f(a.view()).rstsr_unwrap();
    assert_eq!(host2(&ldl.lu).len(), n * n, "{name} ldl shape");
    assert_eq!(crate::host_nd(&ldl.perm).len(), n, "{name} ldl perm shape");
    assert!(host2(&ldl.lu).iter().chain(host2(&ldl.d).iter()).all(|v| v.norm2().is_finite()), "{name} ldl finite");

    // qr: A = Q R
    let qr = rt::linalg::qr_f((a.view(), QrMode::Reduced)).rstsr_unwrap();
    let err = vdiff(&mm(&host2(&qr.q), &host2(&qr.r), n, false), &av);
    assert!(err <= tol, "{name} qr: rel err {err:.3e} > {tol:.1e}");

    // svd: A = U diag(s) Vt
    let svd = rt::linalg::svd_f((a.view(), false)).rstsr_unwrap();
    let s: Vec<T::Real> = crate::host_nd(&svd.s);
    let diag_s: Vec<T> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            if i == j {
                num::cast::cast::<T::Real, T>(s[i]).expect("singular value casts into the storage type")
            } else {
                T::zero()
            }
        })
        .collect();
    let err = vdiff(&mm(&mm(&host2(&svd.u), &diag_s, n, false), &host2(&svd.vt), n, false), &av);
    assert!(err <= tol, "{name} svd: rel err {err:.3e} > {tol:.1e}");

    // inv: A A^-1 = I
    let inv = rt::linalg::inv_f(a.view()).rstsr_unwrap();
    let err = vdiff(&mm(&av, &host2(&inv), n, false), &eye::<T>(n));
    assert!(err <= tol, "{name} inv: rel err {err:.3e} > {tol:.1e}");
}

/// Default flags and `[Pedantic]` serve every entry of the driver set on `f64` and `Complex<f64>`
/// (plus an `f32` `cholesky`), within reconstruction tolerances.
#[test]
fn cusolver_default_and_pedantic_every_entry() {
    require_device!();
    let default: fn(&mut CudaRuntimeFlags) = |_| ();
    cusolver_case::<f64>(spd_real, "f64 default", 1e-10, default);
    cusolver_case::<Complex<f64>>(spd_herm, "c64 default", 1e-10, default);
    cusolver_case::<f32>(
        |n, seed| spd_real(n, seed).into_iter().map(|x| x as f32).collect(),
        "f32 default cholesky",
        1e-4,
        default,
    );

    let pedantic: fn(&mut CudaRuntimeFlags) =
        |f: &mut CudaRuntimeFlags| f.compute_fallback = ComputeRule::for_all(ComputePolicy::Pedantic);
    cusolver_case::<f64>(spd_real, "f64 pedantic", 1e-10, pedantic);
    cusolver_case::<Complex<f64>>(spd_herm, "c64 pedantic", 1e-10, pedantic);
    cusolver_case::<f32>(
        |n, seed| spd_real(n, seed).into_iter().map(|x| x as f32).collect(),
        "f32 pedantic cholesky",
        1e-4,
        pedantic,
    );
}

/// cuSOLVER has no reduced-precision math mode: a `Reduced` rule on an `f32` driver call is an
/// exhausted error naming the reason and suggesting `ComputePolicy::Effective`.
#[test]
fn cusolver_reduced_never_fits() {
    require_device!();
    let d = dev(|f| f.compute_fallback = rule::<f32>(ComputePolicy::Reduced(Reduction::Tf32)));
    let n = 6usize;
    let a = mat(spd_real(n, 1).into_iter().map(|x| x as f32).collect(), &d, n);
    let msg = err_msg(rt::linalg::cholesky_f(a.view()));
    assert!(msg.contains("reduced-precision") && msg.contains("ComputePolicy::Effective"), "{msg}");
}

/// `Emulated` follows the capability gate; when it fits, `verify_compute` refuses it (cuSOLVER
/// has no readback) while `WorkspacePolicy::None` still runs (the LAPACK work buffer is
/// independent of the GEMM workspace policy).
#[test]
fn cusolver_emulated_follows_capability_and_verify() {
    require_device!();
    let caps = DeviceCuda::new(0).compute_capabilities();
    let n = 6usize;
    let a64 = spd_real(n, 1);
    if caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated) {
        let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Emulated));
        let a = mat(a64.clone(), &d, n);
        let l = rt::linalg::cholesky_f(a.view()).rstsr_unwrap();
        let err = vdiff(&gram(&lower_of(&host2(&l), n), n), &a64);
        assert!(err <= 1e-6, "f64 emulated cholesky: rel err {err:.3e}");
        rt::linalg::eigh_f(a.view()).rstsr_unwrap();

        let d = dev(|f| {
            f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
            f.verify_compute = true;
        });
        let a = mat(a64.clone(), &d, n);
        let msg = err_msg(rt::linalg::cholesky_f(a.view()));
        assert!(msg.contains("verify_compute"), "emulated with verify_compute: {msg}");

        let d = dev(|f| {
            f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
            f.workspace_policy = WorkspacePolicy::None;
        });
        let a = mat(a64.clone(), &d, n);
        rt::linalg::cholesky_f(a.view()).rstsr_unwrap();
    } else {
        let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Emulated));
        let a = mat(a64, &d, n);
        let msg = err_msg(rt::linalg::cholesky_f(a.view()));
        assert!(msg.contains("fixed-point") || msg.contains("compute capability"), "{msg}");
    }
}

/// Composite entries resolve the rules per driver call: with a rule list whose only entry cannot
/// serve the family they fail, and appending `ComputePolicy::Effective` serves the very same
/// calls.
#[test]
fn composite_entries_resolve_per_driver_call() {
    require_device!();
    let caps = DeviceCuda::new(0).compute_capabilities();
    if caps.supports(ComputeOpFamily::Cusolver, OutputType::F32, ComputePolicy::Emulated) {
        eprintln!("skipping: this runtime serves Cusolver f32 Emulated, the declined-dtype branch is untestable");
        return;
    }
    let n = 6usize;
    let a32: Vec<f32> = spd_real(n, 1).into_iter().map(|x| x as f32).collect();

    let d = dev(|f| f.compute_fallback = rule::<f32>(ComputePolicy::Emulated));
    let a = mat(a32.clone(), &d, n);
    for (what, msg) in [
        ("qr", err_msg(rt::linalg::qr_f((a.view(), QrMode::Reduced)))),
        ("pinv", err_msg(rt::linalg::pinv_f(a.view()))),
        ("matrix_power", err_msg(rt::linalg::matrix_power_f((a.view(), 3)))),
    ] {
        assert!(msg.contains("no compute rule serves") || msg.contains("no route can serve"), "{what}: {msg}");
        assert!(msg.contains("ComputePolicy::Effective"), "{what}: {msg}");
    }

    let d = dev(|f| f.compute_fallback = rules::<f32>(ComputePolicy::Emulated, ComputePolicy::Effective));
    let a = mat(a32.clone(), &d, n);
    let a64: Vec<f64> = a32.iter().map(|x| f64::from(*x)).collect();
    let qr = rt::linalg::qr_f((a.view(), QrMode::Reduced)).rstsr_unwrap();
    let q64: Vec<f64> = host2(&qr.q).into_iter().map(f64::from).collect();
    let r64: Vec<f64> = host2(&qr.r).into_iter().map(f64::from).collect();
    let recon = mm(&q64, &r64, n, false);
    let err = vdiff(&recon, &a64);
    assert!(err <= 1e-4, "qr after rescue: rel err {err:.3e}");
    let pinv = rt::linalg::pinv_f(a.view()).rstsr_unwrap();
    let p64: Vec<f64> = host2(&pinv.pinv).into_iter().map(f64::from).collect();
    let apa = mm(&mm(&a64, &p64, n, false), &a64, n, false);
    let err = vdiff(&apa, &a64);
    assert!(err <= 1e-3, "pinv after rescue: rel err {err:.3e}");
    let cube = rt::linalg::matrix_power_f((a.view(), 3)).rstsr_unwrap();
    let want = mm(&mm(&a64, &a64, n, false), &a64, n, false);
    let c64: Vec<f64> = host2(&cube).into_iter().map(f64::from).collect();
    let err = vdiff(&c64, &want);
    assert!(err <= 1e-4, "matrix_power(3) after rescue: rel err {err:.3e}");
}

/// `Performant` is a procedure policy: the outcome is the same with and without
/// `verify_compute`, and `WorkspacePolicy::None` never refuses it on its own.
#[test]
fn cusolver_performant_is_a_procedure() {
    require_device!();
    let n = 6usize;
    let run = |edit: fn(&mut CudaRuntimeFlags)| {
        let d = dev(|f| {
            f.compute_fallback = rule::<f64>(ComputePolicy::Performant);
            edit(f);
        });
        let a = mat(spd_real(n, 1), &d, n);
        rt::linalg::cholesky_f(a.view()).is_ok()
    };
    let plain = run(|_| ());
    let verified = run(|f| f.verify_compute = true);
    assert_eq!(plain, verified, "verify_compute must not change the Performant outcome");
    let no_ws = run(|f| f.workspace_policy = WorkspacePolicy::None);
    assert!(no_ws || !plain, "WorkspacePolicy::None must not refuse a Performant rule on its own");
    if !plain {
        eprintln!("  [cusolver performant] declined by the capability gate on this runtime");
    }

    // the rescued spelling the documentation recommends: where `Performant` alone does not fit,
    // the next rule the caller wrote serves the same call
    let d = dev(|f| f.compute_fallback = rules::<f32>(ComputePolicy::Performant, ComputePolicy::Effective));
    let a = mat(spd_real(n, 1).into_iter().map(|x| x as f32).collect(), &d, n);
    rt::linalg::cholesky_f(a.view()).rstsr_unwrap();
}

/// `trace_linalg` is exercised (the flag prints one line per driver attempt; asserted only
/// indirectly: the traced call succeeds).
#[test]
fn trace_linalg_exercised() {
    require_device!();
    let d = dev(|f| f.trace_linalg = true);
    let n = 6usize;
    let a = mat(spd_real(n, 1), &d, n);
    rt::linalg::cholesky_f(a.view()).rstsr_unwrap();
}

/* #endregion */

/* #region B2. geev (family Cusolver, standard eig) */

/// The typed rotation `[[0, -1], [1, 0]]`: exact ±1 entries in any dtype,
/// spectrum `±i`.
fn rotation<T>(d: &DeviceCuda) -> Tensor<T, DeviceCuda, Ix2>
where
    T: CudaDType + num::Zero + num::One + core::ops::Neg<Output = T>,
{
    let (zero, one) = (T::zero(), T::one());
    rt::asarray((vec![zero, -one, one, zero], [2, 2].c(), d)).into_dim::<Ix2>()
}

/// The eigenvalues of the typed rotation matrix on `d`, read back to the host.
fn geev_spectrum<T>(d: &DeviceCuda) -> Vec<Complex<T::Real>>
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    let a = rotation::<T>(d);
    let res = rt::linalg::eig(a.view());
    crate::host_nd(&res.eigenvalues)
}

/// The spectrum is exactly `±i` within the typed `tol`, in either order.
fn spectrum_pm_i<R: num::Float + core::fmt::Debug>(w: &[Complex<R>], tol: R, what: &str) {
    let (zero, one) = (R::zero(), R::one());
    assert_eq!(w.len(), 2, "{what}: {w:?}");
    assert!(
        w.iter().any(|z| (z - Complex::new(zero, one)).norm() <= tol)
            && w.iter().any(|z| (z - Complex::new(zero, -one)).norm() <= tol),
        "{what}: {w:?}"
    );
}

/// One GEEV policy cell: the typed rotation solve on `d` is `±i` within `tol`.
fn geev_case<T>(d: &DeviceCuda, tol: f64, what: &str)
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    let tol = num::cast::cast::<f64, T::Real>(tol).unwrap();
    let w = geev_spectrum::<T>(d);
    spectrum_pm_i(&w, tol, what);
}

/// The (flattened) message of a GEEV call on the typed rotation that must fail.
fn geev_err<T>(d: &DeviceCuda) -> String
where
    T: CudaGeevFloat,
    Complex<T::Real>: CudaDType,
{
    let a = rotation::<T>(d);
    err_msg(rt::linalg::eig_f(a.view()))
}

/// Default flags and `[Pedantic]` solve the typed `±i` spectrum in all four
/// input dtypes.
#[test]
fn geev_default_and_pedantic_solve_every_dtype() {
    require_geev!();
    let plain = dev(|_| ());
    let pedantic = dev(|f| f.compute_fallback = ComputeRule::for_all(ComputePolicy::Pedantic));
    for (d, name) in [(&plain, "default"), (&pedantic, "pedantic")] {
        geev_case::<f32>(d, 1e-4, &format!("geev f32 {name}"));
        geev_case::<f64>(d, 1e-10, &format!("geev f64 {name}"));
        geev_case::<Complex<f32>>(d, 1e-4, &format!("geev c32 {name}"));
        geev_case::<Complex<f64>>(d, 1e-10, &format!("geev c64 {name}"));
    }
}

/// A sole `Reduced(Tf32)` rule keyed by the *input* type exhausts the GEEV
/// rule list naming `rule#0` and the `Effective` suggestion, in all four
/// dtypes; the `[Reduced(Tf32), Pedantic]` spelling serves the very same
/// calls. The rules key on the input type, not the complex eigenvalues: a
/// c32-keyed rule never reaches the f32 driver, which falls back to
/// `Effective` and still solves.
#[test]
fn geev_reduced_exhausts_by_input_type_and_pedantic_rescues() {
    require_geev!();
    let exhausts = |msg: String, what: &str| {
        assert!(msg.contains("rule#0") && msg.contains("ComputePolicy::Effective"), "{what}: {msg}");
    };
    let d = dev(|f| f.compute_fallback = rule::<f32>(ComputePolicy::Reduced(Reduction::Tf32)));
    exhausts(geev_err::<f32>(&d), "f32 tf32");
    let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Reduced(Reduction::Tf32)));
    exhausts(geev_err::<f64>(&d), "f64 tf32");
    let d = dev(|f| f.compute_fallback = rule::<Complex<f32>>(ComputePolicy::Reduced(Reduction::Tf32)));
    exhausts(geev_err::<Complex<f32>>(&d), "c32 tf32");
    let d = dev(|f| f.compute_fallback = rule::<Complex<f64>>(ComputePolicy::Reduced(Reduction::Tf32)));
    exhausts(geev_err::<Complex<f64>>(&d), "c64 tf32");

    let d =
        dev(|f| f.compute_fallback = rules::<f32>(ComputePolicy::Reduced(Reduction::Tf32), ComputePolicy::Pedantic));
    geev_case::<f32>(&d, 1e-4, "geev f32 tf32 -> pedantic");
    let d =
        dev(|f| f.compute_fallback = rules::<f64>(ComputePolicy::Reduced(Reduction::Tf32), ComputePolicy::Pedantic));
    geev_case::<f64>(&d, 1e-10, "geev f64 tf32 -> pedantic");
    let d = dev(|f| {
        f.compute_fallback = rules::<Complex<f32>>(ComputePolicy::Reduced(Reduction::Tf32), ComputePolicy::Pedantic);
    });
    geev_case::<Complex<f32>>(&d, 1e-4, "geev c32 tf32 -> pedantic");
    let d = dev(|f| {
        f.compute_fallback = rules::<Complex<f64>>(ComputePolicy::Reduced(Reduction::Tf32), ComputePolicy::Pedantic);
    });
    geev_case::<Complex<f64>>(&d, 1e-10, "geev c64 tf32 -> pedantic");

    let d = dev(|f| f.compute_fallback = rule::<Complex<f32>>(ComputePolicy::Reduced(Reduction::Tf32)));
    geev_case::<f32>(&d, 1e-4, "geev f32 with a c32-keyed rule");
}

/* #endregion */

/* #region D. generalized eigh */

/// The generalized `(a, b)` form of `eigh` follows the flags like every driver: `Pedantic` and
/// default agree, and a `Reduced` rule the family cannot serve is the usual exhausted error.
#[test]
fn generalized_eigh_policy_f64() {
    require_device!();
    let n = 6usize;
    let a_host = spd_real(n, 1);
    let b_host = spd_real(n, 2);
    let dflt = dev(|_| ());
    let a = mat(a_host.clone(), &dflt, n);
    let b = mat(b_host.clone(), &dflt, n);
    let w0 = crate::host_nd(&rt::linalg::eigh_f((a.view(), b.view(), Lower, 1)).rstsr_unwrap().eigenvalues);

    let ped = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Pedantic));
    let a = mat(a_host.clone(), &ped, n);
    let b = mat(b_host.clone(), &ped, n);
    let res = rt::linalg::eigh_f((a.view(), b.view(), Lower, 1)).rstsr_unwrap();
    let w1 = crate::host_nd(&res.eigenvalues);
    let err = w0.iter().zip(&w1).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
    assert!(err <= 1e-10, "generalized eigh pedantic vs default: max diff {err:.3e}");
    // the pedantic result is a genuine solve
    let bv = host2(&res.eigenvectors);
    let recon = mm(&a_host, &bv, n, false);
    let want = mm(&mm(&b_host, &bv, n, false), &diag_of(&w1, n), n, false);
    let err = vdiff(&recon, &want);
    assert!(err <= 1e-10, "generalized eigh residual: rel err {err:.3e}");

    let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Reduced(Reduction::Tf32)));
    let a = mat(a_host.clone(), &d, n);
    let b = mat(b_host.clone(), &d, n);
    let msg = err_msg(rt::linalg::eigh_f((a.view(), b.view(), Lower, 1)));
    assert!(msg.contains("reduced-precision") && msg.contains("ComputePolicy::Effective"), "{msg}");
}

/// A diagonal matrix from the eigenvalues (the `diag` used by the residual checks).
fn diag_of(w: &[f64], n: usize) -> Vec<f64> {
    let mut d = vec![0.0; n * n];
    for (i, v) in w.iter().enumerate() {
        d[i * n + i] = *v;
    }
    d
}

/* #endregion */

/* #region E. lstsq composite (GESVD + matmul) */

/// Row-major `m x n` device matrix from C-order host data, in `order`.
fn mat_mn<T: CudaDType>(v: Vec<T>, m: usize, n: usize, order: FlagOrder, d: &DeviceCuda) -> Tensor<T, DeviceCuda, Ix2> {
    let t = rt::asarray((v, [m, n].c(), d)).into_dim::<Ix2>();
    match order {
        RowMajor => t,
        ColMajor => t.into_contig(ColMajor),
    }
}

/// A full-rank tall system (`m >= n`) with diagonal-dominant `a` and `k` right-hand sides.
fn tall_system(m: usize, n: usize, k: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let noise = data(m * n, seed);
    let a = (0..m * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            if i == j {
                2.5
            } else {
                0.2 * noise[idx]
            }
        })
        .collect();
    let b = data(m * k, seed + 1);
    (a, b)
}

/// A padded `m x n` f64 tensor with leading dimension `ld` in `order`; the
/// non-logical cells hold `-98765.4321`.
fn lstsq_pad(
    v: &[f64],
    m: usize,
    n: usize,
    order: FlagOrder,
    ld: usize,
    d: &DeviceCuda,
) -> Tensor<f64, DeviceCuda, Ix2> {
    const SENTINEL: f64 = -98765.4321;
    let (strides, len): (Vec<isize>, usize) = match order {
        RowMajor => (vec![ld as isize, 1], (m - 1) * ld + n),
        ColMajor => (vec![1, ld as isize], (n - 1) * ld + m),
    };
    let mut raw = vec![SENTINEL; len];
    for i in 0..m {
        for j in 0..n {
            let off = match order {
                RowMajor => i * ld + j,
                ColMajor => j * ld + i,
            };
            raw[off] = v[i * n + j];
        }
    }
    let layout = Layout::<IxD>::new(vec![m, n], strides, 0).rstsr_unwrap();
    rt::asarray((raw, layout, d)).into_dim::<Ix2>()
}

fn raw_f64(t: &Tensor<f64, DeviceCuda, Ix2>) -> Vec<f64> {
    DeviceToCpuAPI::<f64>::to_cpu_vec(t.storage()).rstsr_unwrap()
}

/// The padded ownership check used by the policy cells: at least one logical
/// cell changed, every padding cell still holds the sentinel.
fn assert_padded_destroyed(
    raw_before: &[f64],
    raw_after: &[f64],
    m: usize,
    n: usize,
    order: FlagOrder,
    ld: usize,
    what: &str,
) {
    let mut changed = 0usize;
    let mut logical = vec![false; raw_before.len()];
    for i in 0..m {
        for j in 0..n {
            let off = match order {
                RowMajor => i * ld + j,
                ColMajor => j * ld + i,
            };
            logical[off] = true;
            if raw_before[off] != raw_after[off] {
                changed += 1;
            }
        }
    }
    assert!(changed > 0, "{what}: tall in-order a must be destroyed in place");
    for (idx, ((&b, &a), &is_logical)) in raw_before.iter().zip(raw_after).zip(&logical).enumerate() {
        if !is_logical {
            assert_eq!(b, a, "{what}: padding cell {idx} untouched");
        }
    }
}

/// `lstsq` is a composite entry: `Reduced(Tf32)` is refused at the GESVD driver
/// rule gate (after transient output and GESVD allocations, which are dropped),
/// `[Reduced(Tf32), Effective]` serves the call; cuSOLVER's
/// `Emulated` refusal under `verify_compute` leaves the mutable operand and `b`
/// untouched (the generic no-emulation-verification refusal when f64 emulation
/// is unavailable on CUDA 12.8.2/13.1), and `[Emulated, Effective]` rescues it.
/// `WorkspacePolicy::None`
/// with `MatMulDrivers::CUBLAS` fails deterministically at the second driver
/// (matmul) after GESVD wrote in place, with no rollback; appending `Effective`
/// rescues the whole call. The no-rollback cells require f64 `Emulated`, which
/// CUDA 12.8.2/13.1 in the multi-toolkit gate decline; those cells print an
/// expected-skip line and must be recorded there.
#[test]
fn lstsq_composite_policy_cells() {
    require_device!();
    let (m, n, k) = (8usize, 4usize, 2usize);
    let (a_data, b_data) = tall_system(m, n, k, 101);
    let caps = DeviceCuda::new(0).compute_capabilities();

    // 1. Reduced(Tf32): the GESVD rule gate refuses before the vendor call; no poison is recorded
    //    and nothing survives on return.
    for order in [RowMajor, ColMajor] {
        let mut d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Reduced(Reduction::Tf32)));
        d.set_default_order(order);
        let ld = match order {
            RowMajor => n + 4,
            ColMajor => m + 4,
        };
        let mut a = lstsq_pad(&a_data, m, n, order, ld, &d);
        let b = mat_mn(b_data.clone(), m, k, order, &d);
        let a_before = raw_f64(&a);
        let b_before = host2(&b);
        let msg = err_msg(rt::linalg::lstsq_f((a.view_mut(), b.view())));
        assert!(msg.contains("gesvd"), "Reduced refusal names GESVD: {msg}");
        assert!(msg.contains("rule#0"), "Reduced refusal names rule#0: {msg}");
        assert!(msg.contains("ComputePolicy::Effective"), "Reduced refusal suggests Effective: {msg}");
        assert!(msg.contains("reduced-precision") || msg.contains("no compute rule serves"), "{msg}");
        assert!(raw_f64(&a) == a_before, "Reduced refusal leaves a untouched ({order:?})");
        assert_eq!(host2(&b), b_before, "Reduced refusal leaves b untouched ({order:?})");
        assert!(crate::backend::linalg::poisoned_f(&d).rstsr_unwrap().is_none(), "Reduced refusal records no poison");
    }

    // 2. [Reduced(Tf32), Effective]: the same call succeeds; a is consumed in place.
    for order in [RowMajor, ColMajor] {
        let mut d = dev(|f| {
            f.compute_fallback = rules::<f64>(ComputePolicy::Reduced(Reduction::Tf32), ComputePolicy::Effective);
        });
        d.set_default_order(order);
        let ld = match order {
            RowMajor => n + 4,
            ColMajor => m + 4,
        };
        let mut a = lstsq_pad(&a_data, m, n, order, ld, &d);
        let b = mat_mn(b_data.clone(), m, k, order, &d);
        let a_before = raw_f64(&a);
        let b_before = host2(&b);
        let out = rt::linalg::lstsq_f((a.view_mut(), b.view())).rstsr_unwrap();
        assert_eq!(crate::host_nd(&out.rank), vec![n], "rescued rank ({order:?})");
        assert!(crate::host_nd(&out.x).iter().all(|v| v.is_finite()), "rescued x finite ({order:?})");
        assert_eq!(crate::host_nd(&out.residuals).len(), k, "rescued residual length ({order:?})");
        assert!(crate::host_nd(&out.residuals).iter().all(|v| v.is_finite() && *v >= 0.0));
        assert_padded_destroyed(&a_before, &raw_f64(&a), m, n, order, ld, "reduced+effective");
        assert_eq!(host2(&b), b_before, "rescued b unchanged ({order:?})");
        assert!(crate::backend::linalg::poisoned_f(&d).rstsr_unwrap().is_none(), "rescued call records no poison");
    }

    // 3. Emulated under verify_compute: the gate refuses (generic no-emulation-verification refusal
    //    when f64 emulation is unavailable); operand unchanged. Appending Effective rescues under
    //    the same verify_compute flag.
    let emulated_f64 = caps.supports(ComputeOpFamily::Cusolver, OutputType::F64, ComputePolicy::Emulated);
    for order in [RowMajor, ColMajor] {
        let ld = match order {
            RowMajor => n + 4,
            ColMajor => m + 4,
        };
        let mut d = dev(|f| {
            f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
            f.verify_compute = true;
        });
        d.set_default_order(order);
        let mut a = lstsq_pad(&a_data, m, n, order, ld, &d);
        let b = mat_mn(b_data.clone(), m, k, order, &d);
        let a_before = raw_f64(&a);
        let b_before = host2(&b);
        let msg = err_msg(rt::linalg::lstsq_f((a.view_mut(), b.view())));
        assert!(msg.contains("gesvd"), "Emulated refusal names GESVD: {msg}");
        assert!(msg.contains("rule#0"), "Emulated refusal names rule#0: {msg}");
        assert!(msg.contains("ComputePolicy::Effective"), "Emulated refusal suggests Effective: {msg}");
        if emulated_f64 {
            assert!(msg.contains("verify_compute"), "Emulated refusal under verify_compute: {msg}");
        } else {
            assert!(
                msg.contains("no emulation verification readback or capability bit"),
                "Emulated cap refusal: {msg}"
            );
        }
        assert!(raw_f64(&a) == a_before, "Emulated refusal leaves a untouched ({order:?})");
        assert_eq!(host2(&b), b_before, "Emulated refusal leaves b untouched ({order:?})");
        assert!(crate::backend::linalg::poisoned_f(&d).rstsr_unwrap().is_none(), "Emulated refusal records no poison");

        let mut d = dev(|f| {
            f.compute_fallback = rules::<f64>(ComputePolicy::Emulated, ComputePolicy::Effective);
            f.verify_compute = true;
        });
        d.set_default_order(order);
        let mut a = lstsq_pad(&a_data, m, n, order, ld, &d);
        let b = mat_mn(b_data.clone(), m, k, order, &d);
        let a_before = raw_f64(&a);
        let b_before = host2(&b);
        let out = rt::linalg::lstsq_f((a.view_mut(), b.view())).rstsr_unwrap();
        assert_eq!(crate::host_nd(&out.rank), vec![n], "emulated+effective rank ({order:?})");
        assert!(crate::host_nd(&out.x).iter().all(|v| v.is_finite()), "emulated+effective x finite ({order:?})");
        assert_padded_destroyed(&a_before, &raw_f64(&a), m, n, order, ld, "emulated+effective");
        assert_eq!(host2(&b), b_before, "emulated+effective b unchanged ({order:?})");
        assert!(crate::backend::linalg::poisoned_f(&d).rstsr_unwrap().is_none());
    }

    // 4. f32 Emulated unsupported on this runtime: bare Emulated is refused, [Emulated, Effective]
    //    rescues.
    if !caps.supports(ComputeOpFamily::Cusolver, OutputType::F32, ComputePolicy::Emulated) {
        let a32: Vec<f32> = a_data.iter().map(|x| *x as f32).collect();
        let b32: Vec<f32> = b_data.iter().map(|x| *x as f32).collect();
        let d = dev(|f| f.compute_fallback = rule::<f32>(ComputePolicy::Emulated));
        let a = mat_mn(a32.clone(), m, n, RowMajor, &d);
        let b = mat_mn(b32.clone(), m, k, RowMajor, &d);
        let msg = err_msg(rt::linalg::lstsq_f((a.view(), b.view())));
        assert!(msg.contains("gesvd"), "f32 Emulated refusal names GESVD: {msg}");
        assert!(
            msg.contains("compute capability") || msg.contains("fixed-point") || msg.contains("no compute rule serves"),
            "{msg}"
        );
        let d = dev(|f| {
            f.compute_fallback = rules::<f32>(ComputePolicy::Emulated, ComputePolicy::Effective);
        });
        let a = mat_mn(a32, m, n, RowMajor, &d);
        let b = mat_mn(b32, m, k, RowMajor, &d);
        let out = rt::linalg::lstsq_f((a.view(), b.view())).rstsr_unwrap();
        assert_eq!(crate::host_nd(&out.rank), vec![n], "f32 emulated+effective rank");
        assert!(crate::host_nd(&out.x).iter().all(|v| v.is_finite()), "f32 emulated+effective x finite");
    } else {
        eprintln!("skipping f32 Emulated unsupported branch: this runtime serves Cusolver f32 Emulated");
    }

    // 5. Deterministic partial failure after a successful in-place GESVD: the emulated GESVD
    //    accepts f64 and writes a; matmul under CUBLAS + no workspace fails. No rollback: a stays
    //    destroyed, padding untouched.
    if !emulated_f64 {
        eprintln!(
            "expected skip: lstsq no-rollback cells require f64 Emulated, declined on this runtime; \
             record this condition in the multi-toolkit gate (CUDA 12.8.2/13.1)"
        );
    }
    for order in [RowMajor, ColMajor] {
        let ld = match order {
            RowMajor => n + 4,
            ColMajor => m + 4,
        };
        if emulated_f64 {
            let mut d = dev(|f| {
                f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
                f.workspace_policy = WorkspacePolicy::None;
                f.matmul_drivers = MatMulDrivers::CUBLAS;
            });
            d.set_default_order(order);
            let mut a = lstsq_pad(&a_data, m, n, order, ld, &d);
            let b = mat_mn(b_data.clone(), m, k, order, &d);
            let a_before = raw_f64(&a);
            let b_before = host2(&b);
            let msg = err_msg(rt::linalg::lstsq_f((a.view_mut(), b.view())));
            assert!(msg.contains("cuda matmul"), "partial failure is at matmul: {msg}");
            assert!(msg.contains("emulated policy requires a non-zero workspace"), "{msg}");
            assert!(msg.contains("workspace_policy permits 0 bytes"), "{msg}");
            assert!(!msg.contains("gesvd"), "GESVD did not fail: {msg}");
            assert_padded_destroyed(&a_before, &raw_f64(&a), m, n, order, ld, "partial failure");
            assert_eq!(host2(&b), b_before, "partial failure leaves b unchanged ({order:?})");
            assert!(
                crate::backend::linalg::poisoned_f(&d).rstsr_unwrap().is_none(),
                "partial failure after info=0 GESVD records no poison"
            );
        }

        // Appending Effective rescues under the same workspace/driver flags.
        let mut d = dev(|f| {
            f.compute_fallback = rules::<f64>(ComputePolicy::Emulated, ComputePolicy::Effective);
            f.workspace_policy = WorkspacePolicy::None;
            f.matmul_drivers = MatMulDrivers::CUBLAS;
        });
        d.set_default_order(order);
        let mut a = lstsq_pad(&a_data, m, n, order, ld, &d);
        let b = mat_mn(b_data.clone(), m, k, order, &d);
        let a_before = raw_f64(&a);
        let b_before = host2(&b);
        let out = rt::linalg::lstsq_f((a.view_mut(), b.view())).rstsr_unwrap();
        assert_eq!(crate::host_nd(&out.rank), vec![n], "partial-failure rescue rank ({order:?})");
        assert_eq!(crate::host_nd(&out.residuals).len(), k);
        assert_padded_destroyed(&a_before, &raw_f64(&a), m, n, order, ld, "partial-failure rescue");
        assert_eq!(host2(&b), b_before, "partial-failure rescue b unchanged ({order:?})");
        assert!(crate::backend::linalg::poisoned_f(&d).rstsr_unwrap().is_none());
    }

    // 6. Allocation witness for the refused driver calls and the partial failure: the witness is
    //    the net live delta. Refusals return with net live delta 0 after transient output/GESVD
    //    (and any input-copy) allocations are dropped; the partial failure returns with net live
    //    delta 0 after dropping the result buffers and GESVD/matmul scratch, and no output slice is
    //    written for the failing slice.
    #[cfg(feature = "alloc_trace")]
    {
        // warm-up creates the stream poison slot
        let d0 = dev(|_| ());
        let mut a0 = lstsq_pad(&a_data, m, n, RowMajor, n + 4, &d0);
        let b0 = mat_mn(b_data.clone(), m, k, RowMajor, &d0);
        drop(rt::linalg::lstsq_f((a0.view_mut(), b0.view())).rstsr_unwrap());

        let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Reduced(Reduction::Tf32)));
        let mut a = lstsq_pad(&a_data, m, n, RowMajor, n + 4, &d);
        let b = mat_mn(b_data.clone(), m, k, RowMajor, &d);
        witness!(
            0,
            "Reduced refusal: net live delta 0 (transient outputs/GESVD buffers dropped)",
            rt::linalg::lstsq_f((a.view_mut(), b.view())).err().unwrap()
        );

        let d = dev(|f| {
            f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
            f.verify_compute = true;
        });
        let mut a = lstsq_pad(&a_data, m, n, RowMajor, n + 4, &d);
        let b = mat_mn(b_data.clone(), m, k, RowMajor, &d);
        witness!(
            0,
            "Emulated+verify refusal: net live delta 0 (transient outputs/GESVD buffers dropped)",
            rt::linalg::lstsq_f((a.view_mut(), b.view())).err().unwrap()
        );

        if emulated_f64 {
            let d = dev(|f| {
                f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
                f.workspace_policy = WorkspacePolicy::None;
                f.matmul_drivers = MatMulDrivers::CUBLAS;
            });
            let mut a = lstsq_pad(&a_data, m, n, RowMajor, n + 4, &d);
            let b = mat_mn(b_data.clone(), m, k, RowMajor, &d);
            witness!(
                0,
                "partial failure: net live delta 0 (outputs and GESVD/matmul scratch dropped)",
                rt::linalg::lstsq_f((a.view_mut(), b.view())).err().unwrap()
            );
        } else {
            eprintln!(
                "expected skip: lstsq partial-failure allocation witness requires f64 Emulated, \
                 declined on this runtime; record this condition in the multi-toolkit gate"
            );
        }
    }
}

/* #endregion */

/* #region C. cuTENSOR contractions (family Cutensor) */

#[cfg(cutensor_bindings)]
mod cutensor_policy {
    use super::*;

    fn cutensor_available() -> bool {
        rstsr_cuda::cutensor_wrap::handle::is_available()
    }

    /// Row-major host values of a device tensor of any dim.
    fn to_host<T: CudaDType, D: rstsr_core::prelude_dev::DimAPI>(t: &Tensor<T, DeviceCuda, D>) -> Vec<T> {
        DeviceToCpuAPI::<T>::to_cpu_vec(t.to_contig(RowMajor).storage()).rstsr_unwrap()
    }

    /// `max rel err` over the real parts, then the imaginary parts, of two complex host slices.
    fn rel_err_c(got: &[Complex<f64>], want: &[Complex<f64>]) -> (f64, f64) {
        let re = rel_err(&got.iter().map(|z| z.re).collect::<Vec<_>>(), &want.iter().map(|z| z.re).collect::<Vec<_>>());
        let im = rel_err(&got.iter().map(|z| z.im).collect::<Vec<_>>(), &want.iter().map(|z| z.im).collect::<Vec<_>>());
        (re, im)
    }

    /// One `f32` tensordot against the CPU `f64` oracle of the same (rounded) operands.
    #[test]
    fn cutensor_reduced_tf32_fits_f32_and_c32() {
        require_device!();
        if !cutensor_available() {
            eprintln!("skipping: libcutensor is not loadable");
            return;
        }
        let (m, k, n) = (12usize, 16usize, 9usize);
        let av = data(m * k, 1);
        let bv = data(k * n, 2);

        // f32, tolerance is the TF32 down-conversion
        let d = dev(|f| f.compute_fallback = rule::<f32>(ComputePolicy::Reduced(Reduction::Tf32)));
        let a =
            rt::asarray((av.iter().map(|x| *x as f32).collect::<Vec<_>>(), &d)).into_shape([m, k]).into_dim::<Ix2>();
        let b =
            rt::asarray((bv.iter().map(|x| *x as f32).collect::<Vec<_>>(), &d)).into_shape([k, n]).into_dim::<Ix2>();
        let got = rt::cuda::tensordot_f(a.view(), b.view(), 1).rstsr_unwrap();
        let got: Vec<f64> = to_host(&got).into_iter().map(f64::from).collect();
        let cpu = DeviceCpuSerial::default();
        let ta = rt::asarray((av.iter().map(|x| *x as f32 as f64).collect::<Vec<_>>(), &cpu)).into_shape([m, k]);
        let tb = rt::asarray((bv.iter().map(|x| *x as f32 as f64).collect::<Vec<_>>(), &cpu)).into_shape([k, n]);
        let want =
            DeviceToCpuAPI::<f64>::to_cpu_vec(rt::tensordot(&ta, &tb, 1).to_contig(RowMajor).storage()).rstsr_unwrap();
        let err = rel_err(&got, &want);
        assert!(err <= 1e-2, "f32 tensordot tf32: rel err {err:.3e} > 1e-2");

        // c32
        let to_c64 = |z: Complex<f32>| Complex::new(z.re as f64, z.im as f64);
        let parts = |seed: u64, cnt: usize| -> Vec<Complex<f64>> {
            let (re, im) = (data(cnt, seed), data(cnt, seed + 9));
            re.into_iter().zip(im).map(|(re, im)| Complex::new(re, im)).collect()
        };
        let ac = parts(3, m * k);
        let bc = parts(4, k * n);
        let narrow = |z: Complex<f64>| Complex::new(z.re as f32, z.im as f32);
        let d = dev(|f| f.compute_fallback = rule::<Complex<f32>>(ComputePolicy::Reduced(Reduction::Tf32)));
        let a =
            rt::asarray((ac.iter().map(|z| narrow(*z)).collect::<Vec<_>>(), &d)).into_shape([m, k]).into_dim::<Ix2>();
        let b =
            rt::asarray((bc.iter().map(|z| narrow(*z)).collect::<Vec<_>>(), &d)).into_shape([k, n]).into_dim::<Ix2>();
        let got = rt::cuda::tensordot_f(a.view(), b.view(), 1).rstsr_unwrap();
        let got: Vec<Complex<f64>> = to_host(&got).into_iter().map(to_c64).collect();
        let ta: Tensor<Complex<f64>, _, _> = rt::asarray((ac.clone(), &cpu)).into_shape([m, k]);
        let tb: Tensor<Complex<f64>, _, _> = rt::asarray((bc.clone(), &cpu)).into_shape([k, n]);
        let want = DeviceToCpuAPI::<Complex<f64>>::to_cpu_vec(rt::tensordot(&ta, &tb, 1).to_contig(RowMajor).storage())
            .rstsr_unwrap();
        let (re, im) = rel_err_c(&got, &want);
        assert!(re <= 1e-2 && im <= 1e-2, "c32 tensordot tf32: rel err re {re:.3e}, im {im:.3e}");

        // the other down-conversions have no complex row in the vendor table
        for reduction in [Reduction::Fp16, Reduction::Bf16] {
            let d = dev(|f| f.compute_fallback = rule::<Complex<f32>>(ComputePolicy::Reduced(reduction)));
            let a = rt::asarray((ac.iter().map(|z| narrow(*z)).collect::<Vec<_>>(), &d))
                .into_shape([m, k])
                .into_dim::<Ix2>();
            let b = rt::asarray((bc.iter().map(|z| narrow(*z)).collect::<Vec<_>>(), &d))
                .into_shape([k, n])
                .into_dim::<Ix2>();
            let msg = err_msg(rt::cuda::tensordot_f(a.view(), b.view(), 1));
            assert!(msg.contains("complex"), "{reduction}: {msg}");
        }
    }

    /// `Emulated` on an `f64` contraction follows the capability gate; where it fits it needs a
    /// non-zero workspace.
    #[test]
    fn cutensor_emulated_f64_needs_capability() {
        require_device!();
        if !cutensor_available() {
            eprintln!("skipping: libcutensor is not loadable");
            return;
        }
        let caps = DeviceCuda::new(0).compute_capabilities();
        let (m, k, n) = (10usize, 12usize, 8usize);
        let av = data(m * k, 5);
        let bv = data(k * n, 6);
        let cpu = DeviceCpuSerial::default();
        let ta = rt::asarray((av.clone(), &cpu)).into_shape([m, k]);
        let tb = rt::asarray((bv.clone(), &cpu)).into_shape([k, n]);
        let want =
            DeviceToCpuAPI::<f64>::to_cpu_vec(rt::tensordot(&ta, &tb, 1).to_contig(RowMajor).storage()).rstsr_unwrap();

        let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Emulated));
        let a = rt::asarray((av.clone(), &d)).into_shape([m, k]).into_dim::<Ix2>();
        let b = rt::asarray((bv.clone(), &d)).into_shape([k, n]).into_dim::<Ix2>();
        if caps.supports(ComputeOpFamily::Cutensor, OutputType::F64, ComputePolicy::Emulated) {
            // the gate may pass while the hardware still declines at plan time: both are the
            // contract's answers, the error must name the emulation, not run native arithmetic
            match rt::cuda::tensordot_f(a.view(), b.view(), 1) {
                Ok(got) => {
                    let err = rel_err(&to_host(&got), &want);
                    assert!(err <= 1e-5, "f64 tensordot emulated: rel err {err:.3e}");
                    let d = dev(|f| {
                        f.compute_fallback = rule::<f64>(ComputePolicy::Emulated);
                        f.workspace_policy = WorkspacePolicy::None;
                    });
                    let a = rt::asarray((av.clone(), &d)).into_shape([m, k]).into_dim::<Ix2>();
                    let b = rt::asarray((bv.clone(), &d)).into_shape([k, n]).into_dim::<Ix2>();
                    let msg = err_msg(rt::cuda::tensordot_f(a.view(), b.view(), 1));
                    assert!(msg.contains("workspace"), "emulated without workspace: {msg}");
                },
                Err(e) => {
                    let msg = format!("{e:?}").chars().filter(|&c| c != '\n').collect::<String>();
                    assert!(
                        msg.contains("compute capability") || msg.contains("declined") || msg.contains("native 64F"),
                        "emulated f64 accepted by the gate but failed otherwise: {msg}"
                    );
                    eprintln!("  [cutensor emulated f64] gate passes but the hardware declines at plan time");
                },
            }
        } else {
            let msg = err_msg(rt::cuda::tensordot_f(a.view(), b.view(), 1));
            assert!(msg.contains("compute capability") && msg.contains("ComputePolicy::Effective"), "{msg}");
        }
    }

    /// `Performant` never fits a cuTENSOR contraction; spelled `[Performant, Effective]` the
    /// second rule serves it.
    #[test]
    fn cutensor_performant_never_fits() {
        require_device!();
        if !cutensor_available() {
            eprintln!("skipping: libcutensor is not loadable");
            return;
        }
        let (m, k, n) = (10usize, 12usize, 8usize);
        let av = data(m * k, 7);
        let bv = data(k * n, 8);

        // f64: the refusal, then the rescued spelling
        let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Performant));
        let a = rt::asarray((av.clone(), &d)).into_shape([m, k]).into_dim::<Ix2>();
        let b = rt::asarray((bv.clone(), &d)).into_shape([k, n]).into_dim::<Ix2>();
        let msg = err_msg(rt::cuda::tensordot_f(a.view(), b.view(), 1));
        assert!(msg.contains("no performant strategy") && msg.contains("[Emulated, Effective]"), "{msg}");

        // f32: the same refusal
        let d = dev(|f| f.compute_fallback = rule::<f32>(ComputePolicy::Performant));
        let a =
            rt::asarray((av.iter().map(|x| *x as f32).collect::<Vec<_>>(), &d)).into_shape([m, k]).into_dim::<Ix2>();
        let b =
            rt::asarray((bv.iter().map(|x| *x as f32).collect::<Vec<_>>(), &d)).into_shape([k, n]).into_dim::<Ix2>();
        let msg = err_msg(rt::cuda::tensordot_f(a.view(), b.view(), 1));
        assert!(msg.contains("no performant strategy") && msg.contains("[Emulated, Effective]"), "{msg}");

        let d = dev(|f| {
            f.compute_fallback = rules::<f64>(ComputePolicy::Performant, ComputePolicy::Effective);
        });
        let a = rt::asarray((av, &d)).into_shape([m, k]).into_dim::<Ix2>();
        let b = rt::asarray((bv, &d)).into_shape([k, n]).into_dim::<Ix2>();
        rt::cuda::tensordot_f(a.view(), b.view(), 1).rstsr_unwrap();
    }

    /// A rule that does not fit a multi-operand einsum is exhausted per step: the error names the
    /// rule index, the output dtype and the `Effective` suggestion.
    #[test]
    fn cutensor_exhaustion_names_rule_per_step() {
        require_device!();
        if !cutensor_available() {
            eprintln!("skipping: libcutensor is not loadable");
            return;
        }
        let (m, k, l, n) = (4usize, 6usize, 5usize, 7usize);
        let d = dev(|f| f.compute_fallback = rule::<f64>(ComputePolicy::Reduced(Reduction::Tf32)));
        let a = rt::asarray((data(m * k, 11), &d)).into_shape([m, k]).into_dim::<IxD>();
        let b = rt::asarray((data(k * l, 12), &d)).into_shape([k, l]).into_dim::<IxD>();
        let c = rt::asarray((data(l * n, 13), &d)).into_shape([l, n]).into_dim::<IxD>();
        let msg = err_msg(rt::cuda::einsum_f::<f64>("ij,jk,kl->il", [&a, &b, &c], true, None));
        assert!(msg.contains("rule#0") && msg.contains("f64") && msg.contains("ComputePolicy::Effective"), "{msg}");
    }
}

/* #endregion */
