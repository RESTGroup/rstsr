# # Driver tests in Python

import numpy as np
import os
import scipy


def fingerprint(a):
    return np.dot(np.cos(np.arange(a.size)), np.asarray(a, order="C").ravel())


# Path of npy files in rstsr-test-manifest, resolved relative to this script

script_dir = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(script_dir, "../../../../rstsr-test-manifest/resources/")

# ## make sure of random generation

a_raw = np.load(f"{root}/a-f64.npy")
b_raw = np.load(f"{root}/b-f64.npy")

assert np.isclose(fingerprint(a_raw), 191.28900005103065)
assert np.isclose(fingerprint(b_raw), -51.11100342180723)

# ## eigh driver tests

# ### dsyev*

a = a_raw.copy().reshape(1024, 1024)
w, v, _ = scipy.linalg.lapack.dsyevd(a, lower=True)
assert np.isclose(fingerprint(w), -71.4747209499407)
assert np.isclose(fingerprint(np.abs(v)), -9.903934930318247)
fingerprint(w), fingerprint(np.abs(v))

a = a_raw.copy().reshape(1024, 1024)
w, v, _ = scipy.linalg.lapack.dsyevd(a, lower=False)
assert np.isclose(fingerprint(w), -71.4902453763506)
assert np.isclose(fingerprint(np.abs(v)), 6.973792268793419)
fingerprint(w), fingerprint(np.abs(v))

# ### dsygv*

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
w, v, _ = scipy.linalg.lapack.dsygvd(a, b, uplo='L')
assert np.isclose(fingerprint(w), -89.60433120129908)
assert np.isclose(fingerprint(np.abs(v)), -5.243112559130817)
fingerprint(w), fingerprint(np.abs(v))

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
w, v, _ = scipy.linalg.lapack.dsygvd(a, b, uplo='U')
assert np.isclose(fingerprint(w), -65.27252612342873)
assert np.isclose(fingerprint(np.abs(v)), -7.0849504857534535)
fingerprint(w), fingerprint(np.abs(v))

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
w, v, _ = scipy.linalg.lapack.dsygvd(a, b, uplo='L', itype=2)
assert np.isclose(fingerprint(w), -2437.094304861363)
assert np.isclose(fingerprint(np.abs(v)), -4.108281604767547)
fingerprint(w), fingerprint(np.abs(v))

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
w, v, _ = scipy.linalg.lapack.dsygvd(a, b, uplo='L', itype=3)
assert np.isclose(fingerprint(w), -2437.094304861363)
assert np.isclose(fingerprint(np.abs(v)), 30.756098926747757)
fingerprint(w), fingerprint(np.abs(v))

# ## solve driver tests

# ### gesv

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy()[:1024*512].reshape(1024, 512)
lu, piv, x, _ = scipy.linalg.lapack.dgesv(a, b)
assert np.isclose(fingerprint(lu), 5397.198541468395)
assert np.isclose(fingerprint(piv), -14.694714160751573)
assert np.isclose(fingerprint(x), -1951.253447757597)
fingerprint(lu), fingerprint(piv), fingerprint(x)

# ### getrf, getri

a = a_raw.copy().reshape(1024, 1024)
lu, piv, _ = scipy.linalg.lapack.dgetrf(a)
assert np.isclose(fingerprint(lu), 5397.198541468395)
assert np.isclose(fingerprint(piv), -14.694714160751573)
fingerprint(lu), fingerprint(piv)

inv_a, _ = scipy.linalg.lapack.dgetri(lu, piv)
assert np.isclose(fingerprint(inv_a), 143.3900557703788)
fingerprint(inv_a)

# ### potrf

# Please note that driver implementation in rust does not clean upper/lower triangular.

b = b_raw.copy().reshape(1024, 1024)
c, _ = scipy.linalg.lapack.dpotrf(b, lower=True, clean=0)
assert np.isclose(fingerprint(c), 35.17266259472725)
fingerprint(c)

b = b_raw.copy().reshape(1024, 1024)
c, _ = scipy.linalg.lapack.dpotrf(b, lower=False, clean=0)
assert np.isclose(fingerprint(c), -53.53353704132017)
fingerprint(c)

# ### sysv

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy()[:1024*512].reshape(1024, 512)
udut, piv, x, _ = scipy.linalg.lapack.dsysv(a, b, lower=True)
assert np.isclose(fingerprint(udut), -1201.6472395568974)
assert np.isclose(fingerprint(piv), -16668.7094872639)
assert np.isclose(fingerprint(x), -397.12032355166446)
fingerprint(udut), fingerprint(piv), fingerprint(x)

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy()[:1024*512].reshape(1024, 512)
udut, piv, x, _ = scipy.linalg.lapack.dsysv(a, b, lower=False)
assert np.isclose(fingerprint(udut), 1182.7836118324408)
assert np.isclose(fingerprint(piv), 11905.503011559245)
assert np.isclose(fingerprint(x), -314.4502289190444)
fingerprint(udut), fingerprint(piv), fingerprint(x)

# ## svd driver tests

a = a_raw.copy()[:1024*512].reshape(1024, 512)
u, s, vt, _ = scipy.linalg.lapack.dgesvd(a)
assert np.isclose(fingerprint(np.abs(u)), -1.9368850983570982)
assert np.isclose(fingerprint(s), 33.969339071043095)
assert np.isclose(fingerprint(np.abs(vt)), 13.465522484136157)
fingerprint(np.abs(u)), fingerprint(s), fingerprint(np.abs(vt))

a = a_raw.copy()[:1024*512].reshape(1024, 512)
u, s, vt, _ = scipy.linalg.lapack.dgesvd(a, full_matrices=False)
assert np.isclose(fingerprint(np.abs(u)), -9.144981428076894)
assert np.isclose(fingerprint(s), 33.969339071043095)
assert np.isclose(fingerprint(np.abs(vt)), 13.465522484136157)
fingerprint(np.abs(u)), fingerprint(s), fingerprint(np.abs(vt))

# ## eig driver tests

# the packed real eigenvector matrix of a real driver is expanded to complex
# columns: v(j) = v[:, j] (+|-) 1j * v[:, j + 1] for a conjugate pair


def _unpack_real_eigvecs(v, wi):
    n = v.shape[0]
    out = np.zeros((n, n), dtype=complex)
    j = 0
    while j < n:
        if wi[j] == 0:
            out[:, j] = v[:, j]
            j += 1
        else:
            out[:, j] = v[:, j] + 1j * v[:, j + 1]
            out[:, j + 1] = v[:, j] - 1j * v[:, j + 1]
            j += 2
    return out


# ### dgeev

a = a_raw.copy().reshape(1024, 1024)
wr, wi, vl, vr, info = scipy.linalg.lapack.dgeev(a, compute_vl=1, compute_vr=1)
w = wr + 1j * wi
order = np.argsort(w)
vl = _unpack_real_eigvecs(vl, wi)
vr = _unpack_real_eigvecs(vr, wi)
assert np.isclose(fingerprint(np.sort(w)), -36.380652131982586-116.87071686473277j)
assert np.isclose(fingerprint(np.abs(vl[:, order])), -15.906522814903258)
assert np.isclose(fingerprint(np.abs(vr[:, order])), -12.000277853410061)
fingerprint(np.sort(w)), fingerprint(np.abs(vl[:, order])), fingerprint(np.abs(vr[:, order]))

# ### zgeev

ac = np.load(f"{root}/a-c64.npy").reshape(1024, 1024)
w, vl, vr, info = scipy.linalg.lapack.zgeev(ac, compute_vl=1, compute_vr=1)
order = np.argsort(w)
assert np.isclose(fingerprint(np.sort(w)), -53.51484095091083-871.7616347408099j)
assert np.isclose(fingerprint(np.abs(vl[:, order])), -5.456470679201179)
assert np.isclose(fingerprint(np.abs(vr[:, order])), 4.932401633755345)
fingerprint(np.sort(w)), fingerprint(np.abs(vl[:, order])), fingerprint(np.abs(vr[:, order]))

# ### dggev (256x256, B = M^T M + 256 I well-conditioned; LAPACK scaling kept)

# the real parts of a conjugate pair may differ in the last bit, so the order
# of the two members after sorting is not defined; fingerprint the sorted real
# parts and the sorted |imaginary parts| (robust), not the complex spectrum
m = a_raw.copy()[:256*256].reshape(256, 256)
b = m.T @ m + 256 * np.eye(256)
alphar, alphai, beta, vl, vr, work, info = scipy.linalg.lapack.dggev(m, b, compute_vl=1, compute_vr=1)
alpha = alphar + 1j * alphai
w = alpha / beta
order = np.argsort(w)
vl = _unpack_real_eigvecs(vl, alphai)
vr = _unpack_real_eigvecs(vr, alphai)
# the eigenvector order is backend-dependent and the raw scaling of the GGEV
# vectors differs between LAPACK builds (observed MKL vs OpenBLAS): rescale
# every column to unit 2-norm, then fingerprint the columns of |v| one by one
# and sort (order-invariant)


def _fp_vecs(v):
    v = v / np.linalg.norm(v, axis=0)
    fp = np.array([fingerprint(np.abs(v[:, j])) for j in range(v.shape[1])])
    return fingerprint(np.sort(fp))


assert np.isclose(fingerprint(np.sort(w.real)), -0.03604323300216897)
assert np.isclose(fingerprint(np.sort(np.abs(w.imag))), -0.026149942284387048)
assert np.isclose(_fp_vecs(vl), -0.8719042678843263)
assert np.isclose(_fp_vecs(vr), -1.225589423351893)
fingerprint(np.sort(w.real)), fingerprint(np.sort(np.abs(w.imag))), _fp_vecs(vl), _fp_vecs(vr)

# ### zggev (256x256 leading blocks, B = data + 256 I; LAPACK scaling kept)

ac = np.load(f"{root}/a-c64.npy")[:256*256].reshape(256, 256)
bc = np.load(f"{root}/b-c64.npy")[:256*256].reshape(256, 256) + 256 * np.eye(256)
alpha, beta, vl, vr, rwork, info = scipy.linalg.lapack.zggev(ac, bc, compute_vl=1, compute_vr=1)
w = alpha / beta
# the spectrum is fingerprinted as the independently sorted real and imaginary
# parts, the eigenvectors as above (order-invariant)
assert np.isclose(fingerprint(np.sort(w.real)), -0.11836546248737323)
assert np.isclose(fingerprint(np.sort(w.imag)), -0.11210131721328423)
assert np.isclose(_fp_vecs(vl), -1.3881039015638714)
assert np.isclose(_fp_vecs(vr), -1.9454332085201405)
fingerprint(np.sort(w.real)), fingerprint(np.sort(w.imag)), _fp_vecs(vl), _fp_vecs(vr)

# ## lstsq driver tests

# DGELSD with the rcond default of the entry layer (eps * max(m, n)); the
# workspace sizes come from the same LWORK query the thunk performs. The
# driver reports no residuals when rank < min(m, n), so the rank-deficient
# case is fingerprinted as NaN even though LAPACK leaves values in B(n+1:m).


def _gelsd(a, b, rcond):
    m, n = a.shape
    nrhs = b.shape[1]
    b_buf = np.zeros((max(m, n), nrhs), order="F")
    b_buf[:m] = b
    work, iwork, _ = scipy.linalg.lapack.dgelsd_lwork(m, n, nrhs, cond=rcond)
    x, s, rank, info = scipy.linalg.lapack.dgelsd(
        a.copy(order="F"), b_buf, lwork=int(work), size_iwork=int(iwork), cond=rcond
    )
    assert info == 0
    if m > n and rank == n:
        residuals = np.sum(x[n:m] ** 2, axis=0)
    elif m > n:
        residuals = np.full(nrhs, np.nan)
    else:
        residuals = np.zeros(0)
    return x[:n], s, rank, residuals


a = a_raw.copy()[:1024 * 512].reshape(1024, 512)
b = b_raw.copy()[:1024].reshape(1024, 1)
x, s, rank, residuals = _gelsd(a, b, np.finfo(np.float64).eps * 1024)
assert np.isclose(fingerprint(x), 0.6714195293796388)
assert np.isclose(fingerprint(s), 33.96933907104208)
assert np.isclose(fingerprint(residuals), 495.06381572902126)
assert rank == 512
fingerprint(x), fingerprint(s), rank, fingerprint(residuals)

a = a_raw.copy()[:1024 * 512].reshape(1024, 512)
b = b_raw.copy()[:1024 * 3].reshape(1024, 3)
x, s, rank, residuals = _gelsd(a, b, np.finfo(np.float64).eps * 1024)
assert np.isclose(fingerprint(x), -2.417996890572109)
assert np.isclose(fingerprint(s), 33.96933907104208)
assert np.isclose(fingerprint(residuals), 544.9834618414122)
assert rank == 512
fingerprint(x), fingerprint(s), rank, fingerprint(residuals)

a = a_raw.copy()[:512 * 1024].reshape(512, 1024)
b = b_raw.copy()[:512].reshape(512, 1)
x, s, rank, residuals = _gelsd(a, b, np.finfo(np.float64).eps * 1024)
assert np.isclose(fingerprint(x), 0.1316952775202293)
assert np.isclose(fingerprint(s), 32.27742168207754)
assert residuals.size == 0
assert rank == 512
fingerprint(x), fingerprint(s), rank

a = a_raw.copy()[:1024 * 512].reshape(1024, 512)
a[:, 2] = a[:, 0] + a[:, 1]
b = b_raw.copy()[:1024].reshape(1024, 1)
x, s, rank, residuals = _gelsd(a, b, np.finfo(np.float64).eps * 1024)
assert np.isclose(fingerprint(x), 0.6203201140848792)
assert np.isclose(fingerprint(s), 46.463897960241695)
assert np.isnan(residuals).all()
assert rank == 511
fingerprint(x), fingerprint(s), rank, fingerprint(residuals)

# ### gees

a = a_raw.copy().reshape(1024, 1024)
T, Z = scipy.linalg.schur(a, check_finite=False)
n = T.shape[0]
w = []
j = 0
while j < n:
    if j == n - 1 or T[j + 1, j] == 0.0:
        w.append(T[j, j])
        j += 1
    else:
        a_, b_, c_ = T[j, j], T[j, j + 1], T[j + 1, j]
        w += [a_ + np.sqrt(-b_ * c_) * 1j, a_ - np.sqrt(-b_ * c_) * 1j]
        j += 2
w = np.array(w)
assert np.isclose(fingerprint(np.sort(w.real)), -36.38065213199079)
assert np.isclose(fingerprint(np.sort(np.abs(w.imag))), -19.62391280169458)
fingerprint(np.sort(w.real)), fingerprint(np.sort(np.abs(w.imag)))

ac = np.load(f"{root}/a-c64.npy").copy().reshape(1024, 1024)
Tc, _ = scipy.linalg.schur(ac, check_finite=False)
wc = np.diag(Tc)
assert np.isclose(fingerprint(np.sort(np.abs(wc))), -31.210756124388425)
assert np.isclose(fingerprint(np.sort(wc.real)), -53.51484095090815)
assert np.isclose(fingerprint(np.sort(wc.imag)), -50.617189909624344)
fingerprint(np.sort(np.abs(wc))), fingerprint(np.sort(wc.real)), fingerprint(np.sort(wc.imag))

# ### trsyl
# the ?TRSYL solution is not build-portable (it is fed by build-dependent
# Schur forms), so no fingerprint is pinned here. This section validates the
# same quantity the Rust test asserts, for the 1024 manifest case (A, B the
# Schur forms of the two manifest matrices, C built from both), through
# SciPy's own solve_sylvester; the 128 conformance case is checked below.

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
T1 = scipy.linalg.schur(a, check_finite=False)[0]
T2 = scipy.linalg.schur(b, check_finite=False)[0]
c = 0.5 * a + 0.25 * b
x = scipy.linalg.solve_sylvester(T1, T2, c)
resid = np.abs(T1 @ x + x @ T2 - c).max()
assert resid < 1e-10 * np.abs(c).max()
resid

# ## 128 leading-block references (the conformance test size)
# The 128 blocks below are the conformance sizes; the 1024 sections above
# remain full-manifest provenance.

a128 = a_raw.reshape(1024, 1024)[:128, :128].copy()
b128 = b_raw.reshape(1024, 1024)[:128, :128].copy()


def _close128(name, got, want, rtol=1e-10, atol=1e-8):
    assert np.allclose(got, want, rtol=rtol, atol=atol), (name, got, want)
    print(f"{name:30s}", got)


_w, _v, _ = scipy.linalg.lapack.dsyevd(a128, lower=True)
_close128("dsyev L w 128", fingerprint(_w), 12.86498753393692, rtol=0)
_close128("dsyev L |v| 128", fingerprint(np.abs(_v)), -0.5886799106626028, rtol=0)
_w, _v, _ = scipy.linalg.lapack.dsyevd(a128, lower=False)
_close128("dsyev U w 128", fingerprint(_w), 10.227052325015304, rtol=0)
_close128("dsyev U |v| 128", fingerprint(np.abs(_v)), 4.560611093903164, rtol=0)

_w, _v, _ = scipy.linalg.lapack.dsygvd(a128, b128, uplo="L")
_close128("dsygv 1L w 128", fingerprint(_w), 0.41813321641622125, rtol=0)
_close128("dsygv 1L |v| 128", fingerprint(np.abs(_v)), -1.2784048526909415, rtol=0)
_w, _v, _ = scipy.linalg.lapack.dsygvd(a128, b128, uplo="U")
_close128("dsygv 1U w 128", fingerprint(_w), 0.44686123482949547, rtol=0)
_close128("dsygv 1U |v| 128", fingerprint(np.abs(_v)), 0.9945554572884631, rtol=0)
_w, _v, _ = scipy.linalg.lapack.dsygvd(a128, b128, uplo="L", itype=2)
_close128("dsygv 2L w 128", fingerprint(_w), 295.52074295162356, rtol=0)
_close128("dsygv 2L |v| 128", fingerprint(np.abs(_v)), -0.41016493600592974, rtol=0)
_w, _v, _ = scipy.linalg.lapack.dsygvd(a128, b128, uplo="L", itype=3)
_close128("dsygv 3L w 128", fingerprint(_w), 295.52074295162356, rtol=0)
_close128("dsygv 3L |v| 128", fingerprint(np.abs(_v)), -6.979571885408188, rtol=0)

_wr, _wi, _vl, _vr, _ = scipy.linalg.lapack.dgeev(a128, compute_vl=1, compute_vr=1)
_w = _wr + 1j * _wi
_order = np.argsort(_w)
_vl = _unpack_real_eigvecs(_vl, _wi)
_vr = _unpack_real_eigvecs(_vr, _wi)
_close128("dgeev spectrum 128", fingerprint(np.sort(_w)), 6.77849079086841 - 0.3106342436030687j)
_close128("dgeev |vl| 128", fingerprint(np.abs(_vl[:, _order])), -0.9757937121591793, rtol=0)
_close128("dgeev |vr| 128", fingerprint(np.abs(_vr[:, _order])), 0.1171026058044316, rtol=0)

_ac128 = np.load(f"{root}/a-c64.npy").reshape(1024, 1024)[:128, :128].copy()
_w, _vl, _vr, _ = scipy.linalg.lapack.zgeev(_ac128, compute_vl=1, compute_vr=1)
_order = np.argsort(_w)
_close128("zgeev spectrum 128", fingerprint(np.sort(_w)), 5.307330133498452 + 39.96902133270152j)
_close128("zgeev |vl| 128", fingerprint(np.abs(_vl[:, _order])), -1.1164494139340948, rtol=0)
_close128("zgeev |vr| 128", fingerprint(np.abs(_vr[:, _order])), 3.4440174005631192, rtol=0)

_T1 = scipy.linalg.schur(a128, check_finite=False)[0]
_T2 = scipy.linalg.schur(b128, check_finite=False)[0]
_C = 0.5 * a128 + 0.25 * b128
_X = scipy.linalg.solve_sylvester(_T1, _T2, _C)
_resid = np.abs(_T1 @ _X + _X @ _T2 - _C).max()
assert _resid < 1e-10 * np.abs(_C).max()
print(f"{'dtrsyl residual 128':30s}", _resid)
