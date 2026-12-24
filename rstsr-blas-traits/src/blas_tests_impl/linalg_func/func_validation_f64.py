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

# ## tests

# ### cholesky

b = b_raw.copy().reshape(1024, 1024)
c = np.linalg.cholesky(b)
assert np.isclose(fingerprint(c), 43.21904478556176)
fingerprint(c)

b = b_raw.copy().reshape(1024, 1024)
c = scipy.linalg.cholesky(b, lower=False)
assert np.isclose(fingerprint(c), -25.925655124816647)
fingerprint(c)

# ### eigh

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
w, v = np.linalg.eigh(a)
assert np.isclose(fingerprint(w), -71.4747209499407)
assert np.isclose(fingerprint(np.abs(v)), -9.903934930318247)
fingerprint(w), fingerprint(np.abs(v))

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
w, v = np.linalg.eigh(a, UPLO="U")
assert np.isclose(fingerprint(w), -71.4902453763506)
assert np.isclose(fingerprint(np.abs(v)), 6.973792268793419)
fingerprint(w), fingerprint(np.abs(v))

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
w, v = scipy.linalg.eigh(a, b, lower=True)
assert np.isclose(fingerprint(w), -89.60433120129908)
assert np.isclose(fingerprint(np.abs(v)), -5.243112559130817)
fingerprint(w), fingerprint(np.abs(v))

a = a_raw.copy().reshape(1024, 1024)
b = b_raw.copy().reshape(1024, 1024)
w, v = scipy.linalg.eigh(a, b, lower=False, type=3)
assert np.isclose(fingerprint(w), -2503.84161931662)
assert np.isclose(fingerprint(np.abs(v)), 152.17700520642055)
fingerprint(w), fingerprint(np.abs(v))

# ### eig

a = a_raw.copy().reshape(1024, 1024)
w, v = np.linalg.eig(a)
# a non-Hermitian spectrum is unordered; sort to a canonical order so the
# reference is backend-independent (np.sort / np.argsort on complex sort
# lexicographically by real then imaginary)
order = np.argsort(w)
assert np.isclose(fingerprint(np.sort(w)), -36.380652131982586-116.87071686473277j)
fingerprint(np.sort(w))
# eigenvector columns reordered to the same canonical order, then the
# elementwise absolute value (phase- and sign-invariant) before fingerprinting
assert np.isclose(fingerprint(np.abs(v[:, order])), -12.000277853410061)
fingerprint(np.abs(v[:, order]))

# ### eigvals

a = a_raw.copy().reshape(1024, 1024)
w = np.linalg.eigvals(a)
assert np.isclose(fingerprint(np.sort(w)), -36.380652131982586-116.87071686473277j)
fingerprint(np.sort(w))

# ### eig (left / both)

a = a_raw.copy().reshape(1024, 1024)
w, vl = scipy.linalg.eig(a, left=True, right=False)
order = np.argsort(w)
assert np.isclose(fingerprint(np.sort(w)), -36.380652131982586-116.87071686473277j)
assert np.isclose(fingerprint(np.abs(vl[:, order])), -15.906522814903258)
fingerprint(np.sort(w)), fingerprint(np.abs(vl[:, order]))

a = a_raw.copy().reshape(1024, 1024)
w, vl, vr = scipy.linalg.eig(a, left=True, right=True)
order = np.argsort(w)
assert np.isclose(fingerprint(np.abs(vl[:, order])), -15.906522814903258)
assert np.isclose(fingerprint(np.abs(vr[:, order])), -12.000277853410061)
fingerprint(np.abs(vl[:, order])), fingerprint(np.abs(vr[:, order]))


# ### eig (generalized A v = lambda B v; SciPy rescales the vectors to unit 2-norm)
# 256 x 256 contiguous blocks of the manifest arrays: a full-size QZ solve is
# far costlier than GEEV (the standard problem above uses the 128 leading block)

# the sorted complex order is not robust when distinct eigenvalues share a real
# part, so the spectrum is fingerprinted as the independently sorted real and
# imaginary parts, and the eigenvector block as the sorted per-column
# fingerprints of |v| (both order-invariant)
def _fp_spectrum(w):
    return fingerprint(np.sort(w.real)), fingerprint(np.sort(w.imag))


def _fp_vecs(v):
    fp = np.array([fingerprint(np.abs(v[:, j])) for j in range(v.shape[1])])
    return fingerprint(np.sort(fp))


a = a_raw[:256*256].copy().reshape(256, 256)
b = b_raw[:256*256].reshape(256, 256) @ b_raw[:256*256].reshape(256, 256).T + 256 * np.eye(256)  # SPD, a well-conditioned pencil

w, vr = scipy.linalg.eig(a, b)
assert np.isclose(_fp_spectrum(w)[0], -0.08043969532621999)
assert np.isclose(_fp_spectrum(w)[1], -0.07080695445332981)
assert np.isclose(_fp_vecs(vr), -1.5688154447109144)
_fp_spectrum(w), _fp_vecs(vr)

a = a_raw[:256*256].copy().reshape(256, 256)
b = b_raw[:256*256].reshape(256, 256) @ b_raw[:256*256].reshape(256, 256).T + 256 * np.eye(256)  # SPD, a well-conditioned pencil

w, vl, vr = scipy.linalg.eig(a, b, left=True, right=True)
assert np.isclose(_fp_vecs(vl), -1.2719566873337649)
assert np.isclose(_fp_vecs(vr), -1.5688154447109144)
_fp_vecs(vl), _fp_vecs(vr)

# ### eigvals (generalized)

a = a_raw[:256*256].copy().reshape(256, 256)
b = b_raw[:256*256].reshape(256, 256) @ b_raw[:256*256].reshape(256, 256).T + 256 * np.eye(256)  # SPD, a well-conditioned pencil

w = scipy.linalg.eigvals(a, b)
assert np.isclose(_fp_spectrum(w)[0], -0.08043969532621999)
assert np.isclose(_fp_spectrum(w)[1], -0.07080695445332981)
_fp_spectrum(w)

# ### inv

a = a_raw.copy().reshape(1024, 1024)
a_inv = np.linalg.inv(a)
assert np.isclose(fingerprint(a_inv), 143.39005577037764)
fingerprint(a_inv)

# ### solve_general

a = a_raw.copy().reshape(1024, 1024)
b = b_raw[:1024*512].copy().reshape(1024, 512)
x = np.linalg.solve(a, b)
fingerprint(x)

a = a_raw.copy().reshape(1024, 1024)
b = b_raw[:1024].copy().reshape(1024)
x = np.linalg.solve(a, b)
fingerprint(x)

# ### sovle_symmetric

a = a_raw.copy().reshape(1024, 1024)
b = b_raw[:1024*512].copy().reshape(1024, 512)
x = scipy.linalg.solve(a, b, assume_a="sym", lower=True)
assert np.isclose(fingerprint(x), -397.1203235513806)
fingerprint(x)

a = a_raw.copy().reshape(1024, 1024)
b = b_raw[:1024*512].copy().reshape(1024, 512)
x = scipy.linalg.solve(a, b, assume_a="sym", lower=False)
assert np.isclose(fingerprint(x), -314.45022891879034)
fingerprint(x)

# ### sovle_triangular

a = a_raw[:1024*512].copy().reshape(1024, 512)
b = b_raw.copy().reshape(1024, 1024)
x = scipy.linalg.solve(b, a, assume_a="lower triangular")
assert np.isclose(fingerprint(x), -2.6133848012216587)
fingerprint(x)

a = a_raw[:1024*512].copy().reshape(1024, 512)
b = b_raw.copy().reshape(1024, 1024)
x = scipy.linalg.solve(b, a, assume_a="upper triangular")
assert np.isclose(fingerprint(x), 5.112256818100785)
fingerprint(x)

# ### slogdot

a = a_raw.copy().reshape(1024, 1024)
sgn, logabsdet = np.linalg.slogdet(a)
assert np.isclose(sgn, -1)
assert np.isclose(logabsdet, 3031.1259211802403)
sgn, logabsdet

# ### det

a = a_raw[:25].copy().reshape(5, 5)
det = np.linalg.det(a)
assert np.isclose(det, 3.9699917597338046)
det

np.linalg.slogdet(a)

# ### svd

a = a_raw[:1024*512].copy().reshape(1024, 512)
(u, s, vt) = scipy.linalg.svd(a)
# Columns beyond K of a full U are an arbitrary orthonormal completion;
# fingerprint only the K columns determined by the matrix.
assert u.shape == (1024, 1024)
assert vt.shape == (512, 512)
assert np.isclose(fingerprint(np.abs(u[:, :s.shape[0]])), -9.144981428076894)
assert np.isclose(fingerprint(s), 33.969339071043095)
assert np.isclose(fingerprint(np.abs(vt)), 13.465522484136157)
assert np.allclose(u.conj().T @ u, np.eye(u.shape[0]), rtol=1e-10, atol=1e-10)
assert np.allclose(vt @ vt.conj().T, np.eye(vt.shape[0]), rtol=1e-10, atol=1e-10)
fingerprint(np.abs(u[:, :s.shape[0]])), fingerprint(s), fingerprint(np.abs(vt))

a = a_raw[:1024*512].copy().reshape(1024, 512)
(u, s, vt) = scipy.linalg.svd(a, full_matrices=False)
assert np.isclose(fingerprint(np.abs(u)), -9.144981428076894)
assert np.isclose(fingerprint(s), 33.969339071043095)
assert np.isclose(fingerprint(np.abs(vt)), 13.465522484136157)
fingerprint(np.abs(u)), fingerprint(s), fingerprint(np.abs(vt))

a = a_raw[:1024*512].copy().reshape(1024, 512)
s = scipy.linalg.svd(a, compute_uv=False)
assert np.isclose(fingerprint(s), 33.969339071043095)
fingerprint(s)

a = a_raw[:1024*512].copy().reshape(512, 1024)
(u, s, vt) = scipy.linalg.svd(a, full_matrices=False)
assert np.isclose(fingerprint(np.abs(u)), -3.716931052161584)
assert np.isclose(fingerprint(s), 32.27742168207757)
assert np.isclose(fingerprint(np.abs(vt)), -0.32301437281530243)
fingerprint(np.abs(u)), fingerprint(s), fingerprint(np.abs(vt))

# ### pinv

a = a_raw[:1024*512].copy().reshape(1024, 512)
a_pinv, rank = scipy.linalg.pinv(a, return_rank=True, atol=20, rtol=0.3)
assert np.isclose(fingerprint(a_pinv), 0.0878262837784408)
assert rank == 163
fingerprint(a_pinv), rank

a = a_raw[:1024*512].copy().reshape(512, 1024)
a_pinv, rank = scipy.linalg.pinv(a, return_rank=True, atol=20, rtol=0.3)
assert np.isclose(fingerprint(a_pinv), -0.3244041253699862)
assert rank == 161
fingerprint(a_pinv), rank

# ### qr


def _qr_canon(q, r):
    # Q/R are unique only up to the sign of each column; make R's diagonal
    # real-positive so numpy's and faer's conventions agree
    k = np.diag(r).size
    d = np.diag(r)
    d = d / np.abs(d)
    q = q.copy()
    q[:, :k] = q[:, :k] * d[np.newaxis, :]
    r = r.copy()
    r[:k, :] = r[:k, :] / d[:, np.newaxis]
    return q, r


# tall 1024x512; reduced (default) and complete share the thin Q and R
a = a_raw[:1024*512].copy().reshape(1024, 512)
q, r = np.linalg.qr(a)
q, r = _qr_canon(q, r)
assert np.isclose(fingerprint(np.abs(q[:, :512])), -3.816695392252389)
fingerprint(np.abs(q[:, :512]))
assert np.isclose(fingerprint(r), -245.99004994559718)
fingerprint(r)

a = a_raw[:1024*512].copy().reshape(1024, 512)
q, r = np.linalg.qr(a, mode="complete")
q, r = _qr_canon(q, r)
assert np.isclose(fingerprint(np.abs(q[:, :512])), -3.816695392252389)
fingerprint(np.abs(q[:, :512]))
assert np.isclose(fingerprint(r), -245.99004994559718)
fingerprint(r)

# wide 512x1024
a = a_raw[:1024*512].copy().reshape(512, 1024)
q, r = np.linalg.qr(a)
q, r = _qr_canon(q, r)
assert np.isclose(fingerprint(np.abs(q[:, :512])), -0.9769304656721726)
fingerprint(np.abs(q[:, :512]))
assert np.isclose(fingerprint(r), 405.0109813743518)
fingerprint(r)

a = a_raw[:1024*512].copy().reshape(512, 1024)
q, r = np.linalg.qr(a, mode="complete")
q, r = _qr_canon(q, r)
assert np.isclose(fingerprint(np.abs(q[:, :512])), -0.9769304656721726)
fingerprint(np.abs(q[:, :512]))
assert np.isclose(fingerprint(r), 405.0109813743518)
fingerprint(r)

a = a_raw[:1024*512].copy().reshape(512, 1024)
q, r = np.linalg.qr(a, mode="complete")
q, r = _qr_canon(q, r)
assert np.isclose(fingerprint(np.abs(q[:, :512])), -0.9769304656721726)
fingerprint(np.abs(q[:, :512]))
assert np.isclose(fingerprint(r), 405.0109813743518)
fingerprint(r)

# ### lstsq

# the entry default rcond is eps * max(m, n); a vector right-hand side gives a
# scalar residual (the driver returns none when rank < min(m, n))
eps = np.finfo(np.float64).eps

a = a_raw[:1024*512].copy().reshape(1024, 512)
b = b_raw[:1024].copy().reshape(1024)
x, residuals, rank, s = scipy.linalg.lstsq(a, b, cond=eps*1024, lapack_driver="gelsd", check_finite=False)
assert np.isclose(fingerprint(x), 0.6714195293796388)
assert np.isclose(fingerprint(s), 33.96933907104208)
assert np.isclose(fingerprint(residuals), 495.06381572902126)
assert rank == 512
fingerprint(x), fingerprint(s), fingerprint(residuals), rank

a = a_raw[:1024*512].copy().reshape(1024, 512)
b = b_raw[:1024*3].copy().reshape(1024, 3)
x, residuals, rank, s = scipy.linalg.lstsq(a, b, cond=eps*1024, lapack_driver="gelsd", check_finite=False)
assert np.isclose(fingerprint(x), -2.417996890572109)
assert np.isclose(fingerprint(s), 33.96933907104208)
assert np.isclose(fingerprint(residuals), 544.9834618414125)
assert rank == 512
fingerprint(x), fingerprint(s), fingerprint(residuals), rank

a = a_raw[:512*1024].copy().reshape(512, 1024)
b = b_raw[:512].copy().reshape(512)
x, residuals, rank, s = scipy.linalg.lstsq(a, b, cond=eps*1024, lapack_driver="gelsd", check_finite=False)
assert np.isclose(fingerprint(x), 0.1316952775202293)
assert np.isclose(fingerprint(s), 32.27742168207754)
assert residuals.size == 0
assert rank == 512
fingerprint(x), fingerprint(s), fingerprint(residuals), rank

a = a_raw[:1024*512].copy().reshape(1024, 512)
a[:, 2] = a[:, 0] + a[:, 1]
b = b_raw[:1024].copy().reshape(1024)
x, residuals, rank, s = scipy.linalg.lstsq(a, b, cond=eps*1024, lapack_driver="gelsd", check_finite=False)
assert np.isclose(fingerprint(x), 0.6203201140848792)
assert np.isclose(fingerprint(s), 46.463897960241695)
assert np.isnan(residuals)
assert rank == 511
fingerprint(x), fingerprint(s), rank

# matrix b with a rank-deficient a: every residual column is NaN

a = a_raw[:1024*512].copy().reshape(1024, 512)
a[:, 2] = a[:, 0] + a[:, 1]
b = b_raw[:1024*3].copy().reshape(1024, 3)
x, residuals, rank, s = scipy.linalg.lstsq(a, b, cond=eps*1024, lapack_driver="gelsd", check_finite=False)
assert np.isclose(fingerprint(x), -2.475933070459636)
assert np.isclose(fingerprint(s), 46.463897960241695)
assert np.isnan(residuals).all()
assert rank == 511
fingerprint(x), fingerprint(s), rank, residuals

# an ordinary, well-conditioned system: identity plus a 0.2 * perturbation,
# condition number ~5 (the case the entry tests must agree on across backends)

a = a_raw[:128*64].copy().reshape(128, 64) * 0.2 + np.eye(128, 64)
b = b_raw[:128].copy()
x, residuals, rank, s = scipy.linalg.lstsq(a, b, cond=eps*128, lapack_driver="gelsd", check_finite=False)
assert np.isclose(fingerprint(x), 5.51687243065502)
assert np.isclose(fingerprint(s), 2.711544870405721)
assert np.isclose(fingerprint(residuals), 350.6999231608634)
assert rank == 64
fingerprint(x), fingerprint(s), fingerprint(residuals), rank

# ### lu

# p_indices=True: A = L[P] @ U, P a vector of row indices (0-based)

a = a_raw[:1024*1024].copy().reshape(1024, 1024)
p, l, u = scipy.linalg.lu(a, p_indices=True, check_finite=False)
assert np.isclose(fingerprint(p), -10740.895650398168)
assert np.isclose(fingerprint(l), 57.86561443958445)
assert np.isclose(fingerprint(u), 5339.538409894577)
fingerprint(p), fingerprint(l), fingerprint(u)

a = a_raw[:1024*512].copy().reshape(1024, 512)
p, l, u = scipy.linalg.lu(a, p_indices=True, check_finite=False)
assert np.isclose(fingerprint(p), 7700.11297530026)
assert np.isclose(fingerprint(l), -34.02884676033965)
assert np.isclose(fingerprint(u), -697.3808817705896)
fingerprint(p), fingerprint(l), fingerprint(u)

a = a_raw[:512*1024].copy().reshape(512, 1024)
p, l, u = scipy.linalg.lu(a, p_indices=True, check_finite=False)
assert np.isclose(fingerprint(p), -1288.6783832588026)
assert np.isclose(fingerprint(l), -49.97322299293718)
assert np.isclose(fingerprint(u), -2688.4884623865323)
fingerprint(p), fingerprint(l), fingerprint(u)

# permute_l=True: (P L, U) without P

a = a_raw[:1024*1024].copy().reshape(1024, 1024)
pl, u = scipy.linalg.lu(a, permute_l=True, check_finite=False)
assert np.isclose(fingerprint(pl), -171.8956779075001)
assert np.isclose(fingerprint(u), 5339.538409894577)
fingerprint(pl), fingerprint(u)

# ### lu_factor

a = a_raw[:1024*1024].copy().reshape(1024, 1024)
lu, piv = scipy.linalg.lu_factor(a, check_finite=False)
assert np.isclose(fingerprint(lu), 5397.198541468439)
assert np.isclose(fingerprint(piv.astype(np.float64)), -14.694714160748731)
fingerprint(lu), fingerprint(piv.astype(np.float64))

a = a_raw[:1024*512].copy().reshape(1024, 512)
lu, piv = scipy.linalg.lu_factor(a, check_finite=False)
assert np.isclose(fingerprint(lu), -731.4085927481875)
assert np.isclose(fingerprint(piv.astype(np.float64)), -1903.892619915529)
fingerprint(lu), fingerprint(piv.astype(np.float64))

# ### lu_solve

lu, piv = scipy.linalg.lu_factor(a_raw[:1024*1024].copy().reshape(1024, 1024), check_finite=False)

b = b_raw[:1024].copy()
x = scipy.linalg.lu_solve((lu, piv), b, trans=0, check_finite=False)
assert np.isclose(fingerprint(x), -9.120066438822086)
fingerprint(x)

b = b_raw[:1024*3].copy().reshape(1024, 3)
x = scipy.linalg.lu_solve((lu, piv), b, trans=0, check_finite=False)
assert np.isclose(fingerprint(x), 105.25988778050078)
fingerprint(x)

b = b_raw[:1024].copy()
x = scipy.linalg.lu_solve((lu, piv), b, trans=1, check_finite=False)
assert np.isclose(fingerprint(x), 11.360947052714014)
fingerprint(x)

# ### ldl

a = a_raw[:1024*1024].copy().reshape(1024, 1024)
a = a + a.T
lu, d, perm = scipy.linalg.ldl(a, check_finite=False)
assert np.isclose(fingerprint(lu), 278.035031382680529)
assert np.isclose(fingerprint(d), -1206.931902682589453)
assert np.isclose(fingerprint(perm.astype(np.float64)), -868.556995521615590)
fingerprint(lu), fingerprint(d), fingerprint(perm.astype(np.float64))

a = a_raw[:1024*1024].copy().reshape(1024, 1024)
a = a + a.T
lu, d, perm = scipy.linalg.ldl(a, lower=False, check_finite=False)
assert np.isclose(fingerprint(lu), -40.674750563392962)
assert np.isclose(fingerprint(d), 1613.307271287987533)
assert np.isclose(fingerprint(perm.astype(np.float64)), -1842.922385966796355)
fingerprint(lu), fingerprint(d), fingerprint(perm.astype(np.float64))

# ### cho_factor

b = b_raw[:1024*1024].copy().reshape(1024, 1024)
c, lower = scipy.linalg.cho_factor(b, lower=True, check_finite=False)
assert np.isclose(fingerprint(c), 43.219044785561486)
fingerprint(c)

c, lower = scipy.linalg.cho_factor(b, lower=False, check_finite=False)
assert np.isclose(fingerprint(c), -25.92565512481678)
fingerprint(c)

# ### cho_solve

c, _ = scipy.linalg.cho_factor(b, lower=True, check_finite=False)
b_rhs = a_raw[:1024].copy()
x = scipy.linalg.cho_solve((c, True), b_rhs, check_finite=False)
assert np.isclose(fingerprint(x), 19.90125411229037)
fingerprint(x)

b_rhs = a_raw[:1024*3].copy().reshape(1024, 3)
x = scipy.linalg.cho_solve((c, True), b_rhs, check_finite=False)
assert np.isclose(fingerprint(x), -27.244637228833668)
fingerprint(x)

c, _ = scipy.linalg.cho_factor(b, lower=False, check_finite=False)
b_rhs = a_raw[:1024].copy()
x = scipy.linalg.cho_solve((c, False), b_rhs, check_finite=False)
assert np.isclose(fingerprint(x), 19.90125411229034)
fingerprint(x)

# ### matrix_norm

a = a_raw.copy().reshape(1024, 1024)
n = np.asarray(np.linalg.norm(a, ord="fro"))
assert np.isclose(fingerprint(n), 1024.3940160067925)
print("matrix_norm fro ", fingerprint(n))
n = np.asarray(np.linalg.norm(a, ord=1))
assert np.isclose(fingerprint(n), 896.2903422153938)
print("matrix_norm 1   ", fingerprint(n))
n = np.asarray(np.linalg.norm(a, ord=-1))
assert np.isclose(fingerprint(n), 749.990955316318)
print("matrix_norm -1  ", fingerprint(n))
n = np.asarray(np.linalg.norm(a, ord=np.inf))
assert np.isclose(fingerprint(n), 880.5882890483025)
print("matrix_norm inf ", fingerprint(n))
n = np.asarray(np.linalg.norm(a, ord=-np.inf))
assert np.isclose(fingerprint(n), 751.5018181471687)
print("matrix_norm -inf", fingerprint(n))

a256 = a_raw.copy().reshape(-1)[: 256 * 256].reshape(256, 256)
n = np.asarray(np.linalg.norm(a256, ord="nuc"))
assert np.isclose(fingerprint(n), 3489.4333709872717)
print("matrix_norm nuc ", fingerprint(n))
n = np.asarray(np.linalg.norm(a256, ord=2))
assert np.isclose(fingerprint(n), 31.60505689274653)
print("matrix_norm 2   ", fingerprint(n))
n = np.asarray(np.linalg.norm(a256, ord=-2))
assert np.isclose(fingerprint(n), 0.041947979102626105)
print("matrix_norm -2  ", fingerprint(n))

# ### vector_norm

v = a_raw.copy().reshape(-1)
n = np.asarray(np.linalg.norm(v, ord=2))
assert np.isclose(fingerprint(n), 1024.3940160067925)
print("vector_norm 2   ", fingerprint(n))
n = np.asarray(np.linalg.norm(v, ord=1))
assert np.isclose(fingerprint(n), 837218.0185799017)
print("vector_norm 1   ", fingerprint(n))
n = np.asarray(np.linalg.norm(v, ord=np.inf))
assert np.isclose(fingerprint(n), 4.829436008511157)
print("vector_norm inf ", fingerprint(n))
n = np.asarray(np.linalg.norm(v, ord=-np.inf))
assert np.isclose(fingerprint(n), 7.816432447305714e-07)
print("vector_norm -inf", fingerprint(n))
n = np.asarray(np.linalg.norm(v, ord=3))
assert np.isclose(fingerprint(n), 118.73403684817686)
print("vector_norm 3   ", fingerprint(n))

# ### matrix_rank

a512 = a_raw.copy().reshape(-1)[: 1024 * 512].reshape(1024, 512)
r = np.linalg.matrix_rank(a512)
assert r == 512
print("matrix_rank 1024x512 rank:", r)

# ### matrix_power

a4 = a_raw.copy().reshape(-1)[:16].reshape(4, 4)
p = np.asarray(np.linalg.matrix_power(a4, 0))
assert np.isclose(fingerprint(p), -0.3150972564720475)
print(f"matrix_power 4x4 n=0  ", fingerprint(p))
p = np.asarray(np.linalg.matrix_power(a4, 1))
assert np.isclose(fingerprint(p), -0.5537625095088874)
print(f"matrix_power 4x4 n=1  ", fingerprint(p))
p = np.asarray(np.linalg.matrix_power(a4, 2))
assert np.isclose(fingerprint(p), -3.3066512682104)
print(f"matrix_power 4x4 n=2  ", fingerprint(p))
p = np.asarray(np.linalg.matrix_power(a4, 3))
assert np.isclose(fingerprint(p), 4.312505984257974)
print(f"matrix_power 4x4 n=3  ", fingerprint(p))
p = np.asarray(np.linalg.matrix_power(a4, 5))
assert np.isclose(fingerprint(p), -2.904867370507913)
print(f"matrix_power 4x4 n=5  ", fingerprint(p))
p = np.asarray(np.linalg.matrix_power(a4, -1))
assert np.isclose(fingerprint(p), 1.5318824349546132)
print(f"matrix_power 4x4 n=-1 ", fingerprint(p))
p = np.asarray(np.linalg.matrix_power(a4, -2))
assert np.isclose(fingerprint(p), -4.11401929372348)
print(f"matrix_power 4x4 n=-2 ", fingerprint(p))

a = a_raw.copy().reshape(1024, 1024)
p = np.eye(1024)
assert np.isclose(fingerprint(p), 0.20548286571538066)
print("matrix_power 1024 n=0 ", fingerprint(p))
p = np.asarray(a)
assert np.isclose(fingerprint(p), 191.28900005102713)
print("matrix_power 1024 n=1 ", fingerprint(p))
p = a @ a
assert np.isclose(fingerprint(p), 12608.641272488418)
print("matrix_power 1024 n=2 ", fingerprint(p))
p = np.linalg.inv(a)
assert np.isclose(fingerprint(p), 143.3900557703829)
print("matrix_power 1024 n=-1", fingerprint(p))

# ### schur

a = a_raw.copy().reshape(1024, 1024)
T, Z = scipy.linalg.schur(a, check_finite=False)
# the Schur factors are build-dependent; the spectrum read from T ports.
# T is quasi-triangular: 1x1 blocks, and standardized 2x2 blocks [a b; c a]
# (b*c < 0) whose eigenvalues are a +/- sqrt(-b*c) i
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

# the SciPy docstring 3x3 example: the only fingerprint of the factors
A3 = np.array([[0, 2, 2], [0, 1, 2], [1, 0, 1]], dtype=np.float64)
T3, Z3 = scipy.linalg.schur(A3)
assert np.isclose(fingerprint(T3), 5.3445529165032655)
assert np.isclose(fingerprint(Z3), -0.11951807934842779)
fingerprint(T3), fingerprint(Z3)

# ### sqrtm

import warnings

warnings.simplefilter("ignore")

a = a_raw.copy().reshape(1024, 1024)
# b-f64 made SPD: diag|diag| + triu + triu.T
b = b_raw.copy().reshape(1024, 1024)
spd = b.copy()
for j in range(1024):
    spd[j, j] = abs(b[j, j])
    for i in range(j):
        spd[i, j] = b[i, j]
        spd[j, i] = b[i, j]

s = scipy.linalg.sqrtm(spd)
assert np.isclose(fingerprint(s), -4.459635448230198)
print("sqrtm b-spd 1024      ", fingerprint(s))
assert np.allclose(s @ s, spd, atol=1e-8)

A2 = np.array([[1, 3], [1, 4]], dtype=np.float64)
s2 = np.asarray(scipy.linalg.sqrtm(A2).real)
assert np.isclose(fingerprint(s2), -0.659624506145561)
print("sqrtm docstring 2x2   ", fingerprint(s2))

J = np.array([[0, 1], [-1, 0]], dtype=np.float64)
sj = scipy.linalg.sqrtm(J)
assert sj.dtype == np.float64
assert np.isclose(fingerprint(sj), 0.6833880479784764)
print("sqrtm J (real)        ", fingerprint(sj))

dneg = np.diag([1.0, -2.0, 3.0])
sd = scipy.linalg.sqrtm(dneg)
assert sd.dtype == np.complex128
assert np.allclose(np.diag(sd), np.asarray([1.0, 1.4142135623730951j, 1.7320508075688772]))
print("sqrtm diag(1,-2,3)    ", "complex ok")

# ### logm

l = scipy.linalg.logm(spd)
assert np.isclose(fingerprint(l.real), -3.1371817220735885)
print("logm b-spd 1024 (re)  ", fingerprint(l.real))

l2 = np.asarray(scipy.linalg.logm(A2).real)
assert np.isclose(fingerprint(l2), -1.217333263132545)
print("logm docstring 2x2    ", fingerprint(l2))

lj = scipy.linalg.logm(J)
assert lj.dtype == np.float64
assert np.isclose(fingerprint(lj), 1.502386799672054)
print("logm J (real)         ", fingerprint(lj))

ltri = scipy.linalg.logm(np.array([[1, 1], [0, -1]], dtype=np.float64))
assert ltri.dtype == np.complex128
assert np.allclose(ltri, np.array([[0, -1.5707963267948966j], [0, 3.141592653589793j]]))
print("logm triangular       ", "complex ok")

# ### fractional_matrix_power

f = scipy.linalg.fractional_matrix_power(spd, 0.5)
assert np.isclose(fingerprint(f.real), -4.45963544823039)
print("fmp b-spd 0.5 1024    ", fingerprint(f.real))
f03 = scipy.linalg.fractional_matrix_power(spd, 0.3)
assert np.isclose(fingerprint(f03.real), -1.4424924621186839)
print("fmp b-spd 0.3 1024    ", fingerprint(f03.real))
f2 = scipy.linalg.fractional_matrix_power(A2, 2.0)
assert np.allclose(f2, A2 @ A2)
assert np.isclose(fingerprint(f2), -8.786057030122084)
print("fmp A2 2.0            ", fingerprint(f2))
fj = scipy.linalg.fractional_matrix_power(J, 0.5)
assert fj.dtype == np.complex128
assert np.isclose(fingerprint(fj.real), 0.6833880479784764)
print("fmp J 0.5 (complex)   ", fingerprint(fj.real))

# ### funm

# the 5x5 fixture: sym(a[:25]) + 10 I (the well-separated spectrum)
a5 = a_raw.copy().reshape(-1)[:25].reshape(5, 5)
m5 = np.asarray(a5 + a5.T) * 0.5 + 10.0 * np.eye(5)
e = scipy.linalg.funm(m5, np.exp)
assert np.isclose(fingerprint(e.real), 242475.25420343573)
print("funm exp m5           ", fingerprint(e.real))
x2 = scipy.linalg.funm(A2, lambda x: x * x)
assert np.allclose(x2, A2 @ A2)
print("funm x^2 A2           ", "ok")

# ### matfun regression cells (the review fixes)

# a quasi-triangular 3x3 whose 2x2 block sits under the recursion cut
A3 = np.array([[1, 1, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
s3 = np.asarray(scipy.linalg.sqrtm(A3))
assert s3.dtype == np.float64
assert np.isclose(fingerprint(s3), fingerprint(np.array([[1, 0.5, 0.5 - 2 ** -0.5], [0, 2 ** -0.5, 2 ** -0.5], [0, -(2 ** -0.5), 2 ** -0.5]])))
print("sqrtm A3 (block)      ", fingerprint(s3))
l3 = np.asarray(scipy.linalg.logm(A3))
assert l3.dtype == np.float64
assert np.allclose(l3, [[0, np.pi / 4, -np.pi / 4], [0, 0, np.pi / 2], [0, -np.pi / 2, 0]], atol=1e-13)
print("logm A3 (block)       ", fingerprint(l3))

# a general 4x4 with two complex-pair blocks: Q diag(R, R) Q^T
_Q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((4, 4)))
_R = np.array([[0.3, 1.0], [-1.0, 0.3]])
G = _Q @ np.block([[_R, np.zeros((2, 2))], [np.zeros((2, 2)), _R]]) @ _Q.T
sg = np.asarray(scipy.linalg.sqrtm(G))
assert sg.dtype == np.float64
assert np.allclose(sg @ sg, G, atol=1e-12)
print("sqrtm G (two pairs)   ", fingerprint(sg))
lg = np.asarray(scipy.linalg.logm(G))
assert lg.dtype == np.float64
print("logm G (two pairs)    ", fingerprint(lg))

# the sqrtm shortcut: a standardized block next to a negative eigenvalue
# (SciPy 1.18.1 does not return a square root here; the Rust cell checks X @ X = A)
A5 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, -4]], dtype=np.float64)
print("sqrtm A5 SciPy resid  ", np.abs(scipy.linalg.sqrtm(A5) @ scipy.linalg.sqrtm(A5) - A5).max())

# the batch promotion of a NON-symmetric real slice next to a complex one
stack = np.stack([A2, np.diag([-4.0, 9.0])])
sb = scipy.linalg.sqrtm(stack)
# SciPy promotes the whole batch to complex too (the rstsr batch rule)
assert sb.dtype == np.complex128
assert np.allclose(sb[0], scipy.linalg.sqrtm(A2).real)
print("sqrtm promoted batch  ", fingerprint(sb[0].real), fingerprint(sb[1].real))
lb0 = scipy.linalg.logm(A2).real
fb = scipy.linalg.fractional_matrix_power(A2, 0.5)
assert np.allclose(fb, scipy.linalg.sqrtm(A2).real)
print("fmp promoted batch    ", fingerprint(fb))
print("funm sqrt promoted    ", fingerprint(scipy.linalg.funm(A2, np.sqrt).real))

# the fmp fallback on a NON-symmetric singular matrix
S = np.array([[1, 2], [1, 2]], dtype=np.float64)
fs = scipy.linalg.fractional_matrix_power(S, 0.5)
assert fs.dtype == np.float64
assert np.allclose(fs, S / np.sqrt(3), atol=1e-12)
assert np.allclose(fs @ fs, S, atol=1e-12)
print("fmp fallback S 0.5    ", fingerprint(fs))

# the triangular shortcut of funm / fractional_matrix_power
T = np.array([[4, 2], [0, 9]], dtype=np.float64)
ft = scipy.linalg.fractional_matrix_power(T, 0.5)
assert np.allclose(ft, [[2, 0.4], [0, 3]], atol=1e-12)
print("fmp shortcut T 0.5    ", fingerprint(ft))
et = scipy.linalg.funm(T, np.exp)
assert np.allclose(et, [[np.exp(4), 2 * (np.exp(9) - np.exp(4)) / 5], [0, np.exp(9)]], rtol=1e-12)
print("funm exp shortcut T   ", fingerprint(et))

# sin / cos of the rotation J: J^2 = -I, so sin(J) = sinh(1) J, cos(J) = cosh(1) I
assert np.allclose(scipy.linalg.funm(J, np.sin), np.sinh(1) * J)
assert np.allclose(scipy.linalg.funm(J, np.cos), np.cosh(1) * np.eye(2))
print("funm sin/cos J        ", "ok")

# the a-f64 manifest at 1024 on the complex branch: X @ X = A only (no portable fingerprint)
sa = scipy.linalg.sqrtm(a)
assert sa.dtype == np.complex128
assert np.allclose(sa @ sa, a, atol=1e-8)
print("sqrtm a 1024 resid    ", np.abs(sa @ sa - a).max())

# ### expm

e_spd = scipy.linalg.expm(spd)
assert np.isclose(fingerprint(e_spd.real), -1.5974377075178114e+27, rtol=1e-10)
print("expm b-spd 1024 (re)  ", fingerprint(e_spd.real))

e2 = scipy.linalg.expm(A2)
assert np.isclose(fingerprint(e2), -45.70709111634217)
assert np.allclose(e2, [[21.818928856739998, 78.05063086318573], [26.01687695439524, 99.86955971992576]], rtol=1e-10)
print("expm docstring 2x2    ", fingerprint(e2))

ea = scipy.linalg.expm(a)
assert np.isclose(fingerprint(ea), 19826484069161.39, rtol=1e-10)
print("expm a-f64 1024       ", fingerprint(ea))

# the triangular refresh (Fragment 2.1): the exact diagonal and first
# off-diagonal for upper and lower inputs
T4 = np.triu(np.array([[1.0, 2.0, 0.5, 0.0], [0, 1.0, 3.0, 0.25], [0, 0, 1.0, 4.0], [0, 0, 0, -2.0]]))
et4 = scipy.linalg.expm(T4)
assert np.isclose(fingerprint(et4), 6.298987294522673)
assert np.allclose(np.diag(et4), np.exp([1.0, 1.0, 1.0, -2.0]), rtol=1e-14)
assert np.allclose(np.diag(et4, 1), [2 * np.exp(1), 3 * np.exp(1), 4 * (np.exp(-2) - np.exp(1)) / (-3)], rtol=1e-12)
L4 = np.tril(T4.T)
el4 = scipy.linalg.expm(L4)
assert np.isclose(fingerprint(el4), 2.4475297338399136)
assert np.allclose(np.diag(el4, -1), [2 * np.exp(1), 3 * np.exp(1), 4 * (np.exp(-2) - np.exp(1)) / (-3)], rtol=1e-12)
print("expm T4/L4 refresh    ", "closed forms ok")

# the nilpotent 26-chain: the exact finite series at 32 and 400 (SciPy's
# estimator boundary; the scaling is estimator-driven there)
for n in (32, 400):
    M = np.zeros((n, n))
    for i in range(26):
        M[i, i + 1] = 2.0**20
    R = np.eye(n)
    Tk = np.eye(n)
    for k in range(1, 27):
        Tk = Tk @ M / k
        R = R + Tk
    got = scipy.linalg.expm(M)
    assert np.abs(got - R).max() / np.abs(R).max() < 1e-13
print("expm nilpotent 32/400 ", "series ok")

# the theta-driven scaling on a dense 5x5 with +-60 eigenvalues
big = np.array([
    [3.38156585979727353e+00, -1.76778885853655972e+01, -3.04787222342377504e+01, 1.31730999195473988e+01, 1.72904300762033714e+01],
    [-1.76778885853655972e+01, 8.26566527786484073e+00, -1.34557609398338363e+00, 5.71578595027091296e-01, 1.00149313689599939e+01],
    [-3.04787222342377504e+01, -1.34557609398338363e+00, -1.47737699067118307e+01, 2.83575228373607358e+00, -1.42101382831829071e+00],
    [1.31730999195473988e+01, 5.71578595027091185e-01, 2.83575228373607358e+00, 4.61457538446479703e+01, 2.00048264396079034e+01],
    [1.72904300762033714e+01, 1.00149313689599939e+01, -1.42101382831828982e+00, 2.00048264396079034e+01, -7.01921507559827518e+00],
])
eb = scipy.linalg.expm(big)
assert np.isclose(fingerprint(eb), 3.568781449300351e+25, rtol=1e-10)
print("expm big-norm 5x5     ", fingerprint(eb))

# the degree arms on the funm fixture: the full norm and a small norm
av = a_raw[:25].reshape(5, 5)
sym5 = av + av.T + 10 * np.eye(5)
assert np.isclose(fingerprint(scipy.linalg.expm(sym5)), 1276399.0449210564, rtol=1e-9)
assert np.isclose(fingerprint(scipy.linalg.expm(sym5 * 1e-3)), 3.92841459921127)
print("expm sym5 / small5    ", fingerprint(scipy.linalg.expm(sym5)), fingerprint(scipy.linalg.expm(sym5 * 1e-3)))

# the carried identities
assert np.allclose(scipy.linalg.expm(scipy.linalg.logm(A2)), A2, atol=1e-12)
assert np.allclose(scipy.linalg.funm(A2, np.exp), e2, rtol=1e-10)
assert np.allclose(scipy.linalg.expm(np.array([[2.0]])), [[np.exp(2)]])
assert np.allclose(scipy.linalg.expm(np.diag([2.0, -1.5])), np.diag([np.exp(2), np.exp(-1.5)]))
print("expm identities       ", "ok")

# ### cosm / sinm / tanm / coshm / sinhm / tanhm

a = a_raw.copy().reshape(1024, 1024)

# the 1024 fingerprints (tanm / tanhm have no 1024 cell: tan(A) at this
# norm is pole-ill-conditioned, SciPy warns rcond ~ 1e-19 and a 1e-15 input
# perturbation moves the value by ~100%, so it is not portable)
for name, ref in (("cosm", 97770753711322.94), ("sinm", 167867125092951.2),
                  ("coshm", 153034160739957.03), ("sinhm", -133207676670794.84)):
    v = getattr(scipy.linalg, name)(a)
    assert np.isclose(fingerprint(v), ref, rtol=1e-10), name
    print(f"{name:8s} a-f64 1024     ", fingerprint(v))

# the SciPy docstring fixture [[1, 3], [1, 4]]
a2 = np.array([[1.0, 3.0], [1.0, 4.0]])
cosm_refs = {
    "cosm": [[0.8229822452075919, -0.5888488876833866], [-0.1962829625611288, 0.23413335752420542]],
    "sinm": [[-0.0007137323240958162, -0.7882614613513468], [-0.26275382045044887, -0.7889751936754424]],
    "tanm": [[-2.008769928460253, -8.41880635967569], [-2.806268786558563, -10.42757628813594]],
    "coshm": [[11.245922328477421, 38.762364924592205], [12.9207883081974, 50.008287253069646]],
    "sinhm": [[10.573006528262576, 39.288265938593526], [13.09608864619784, 49.861272466856114]],
    "tanhm": [[0.3428582020052009, 0.5198792564822895], [0.17329308549409497, 0.8627374584874848]],
}
for name, ref in cosm_refs.items():
    v = getattr(scipy.linalg, name)(a2)
    assert np.allclose(v, ref, rtol=1e-9), name
    print(f"{name:8s} docstring 2x2  ", fingerprint(v))

# the rotation by 0.7 (the real branch extracts the parts of expm(iA))
c7, s7 = np.cos(0.7), np.sin(0.7)
rot = np.array([[c7, -s7], [s7, c7]])
rot_refs = {
    "cosm": [[0.8764571085989388, 0.4775723391725123], [-0.4775723391725122, 0.8764571085989388]],
    "sinm": [[0.8411451439160644, -0.4976212186035516], [0.4976212186035515, 0.8411451439160644]],
    "tanm": [[0.5014567695663738, -0.8410030494447731], [0.8410030494447729, 0.5014567695663736]],
    "coshm": [[1.0450628313735013, -0.5054567090910689], [0.5054567090910687, 1.045062831373501]],
    "sinhm": [[0.6729371295784043, -0.7849678615153595], [0.7849678615153595, 0.6729371295784043]],
    "tanhm": [[0.8162614372802152, -0.3563259839414074], [0.35632598394140763, 0.8162614372802152]],
}
for name, ref in rot_refs.items():
    v = getattr(scipy.linalg, name)(rot)
    assert np.allclose(v, ref, rtol=1e-12), name
print("trig rotation 2x2     ", "closed ok")

# the nilpotent 3-chain closed forms: cos(N) = I - N^2/2, the rest = N
N = np.zeros((3, 3))
N[0, 1] = 1.0
N[1, 2] = 1.0
closed = {
    "cosm": np.eye(3) - 0.5 * N @ N,
    "sinm": N,
    "tanm": N,
    "coshm": np.eye(3) + 0.5 * N @ N,
    "sinhm": N,
    "tanhm": N,
}
for name, ref in closed.items():
    v = getattr(scipy.linalg, name)(N)
    assert np.allclose(v, ref, atol=1e-13), name
print("trig nilpotent chain  ", "closed ok")

# the identities on a general 5x5
a5 = a_raw[:25].reshape(5, 5)
eye5 = np.eye(5)
c, s = scipy.linalg.cosm(a5), scipy.linalg.sinm(a5)
assert np.allclose(c @ c + s @ s, eye5, atol=1e-12)
ch, sh = scipy.linalg.coshm(a5), scipy.linalg.sinhm(a5)
assert np.allclose(ch @ ch - sh @ sh, eye5, atol=1e-10)
t, th = scipy.linalg.tanm(a5), scipy.linalg.tanhm(a5)
assert np.allclose(t, s @ np.linalg.inv(c), atol=1e-11)
assert np.allclose(th, sh @ np.linalg.inv(ch), atol=1e-11)
assert np.allclose(scipy.linalg.sinm(-a5), -s, atol=1e-12)
assert np.allclose(scipy.linalg.sinhm(-a5), -sh, atol=1e-10)
print("trig identities       ", "ok")

# ## 128 leading-block references (the conformance test size)
# The 128 blocks below are the conformance sizes; the 1024 sections above
# remain full-manifest provenance.

a128 = a_raw.reshape(1024, 1024)[:128, :128].copy()
b128 = b_raw.reshape(1024, 1024)[:128, :128].copy()
spd128 = b128.copy()
for j in range(128):
    spd128[j, j] = abs(b128[j, j])
    for i in range(j):
        spd128[i, j] = b128[i, j]
        spd128[j, i] = b128[i, j]


def _close128(name, got, want, rtol=1e-10, atol=1e-8):
    assert np.allclose(got, want, rtol=rtol, atol=atol), (name, got, want)
    print(f"{name:30s}", got)


_close128("logm b-spd 128", fingerprint(scipy.linalg.logm(spd128)), -0.6870329585404242)
_close128("sqrtm b-spd 128", fingerprint(scipy.linalg.sqrtm(spd128)), -2.2119410556702546)
_close128("fmp b-spd 0.5 128", fingerprint(scipy.linalg.fractional_matrix_power(spd128, 0.5)), -2.211941055670245)
_close128("fmp b-spd 0.3 128", fingerprint(scipy.linalg.fractional_matrix_power(spd128, 0.3)), -0.619799833799763)
_close128("expm b-spd 128", fingerprint(scipy.linalg.expm(spd128)), -4.6713910580836424e16)
_close128("expm a-f64 128", fingerprint(scipy.linalg.expm(a128)), -225450.1774402913)
_close128("sinm a-f64 128", fingerprint(scipy.linalg.sinm(a128)), -31939.166436734053)
_close128("cosm a-f64 128", fingerprint(scipy.linalg.cosm(a128)), 21470.59986516196)
_close128("sinhm a-f64 128", fingerprint(scipy.linalg.sinhm(a128)), -61171.54717143883)
_close128("coshm a-f64 128", fingerprint(scipy.linalg.coshm(a128)), -164278.6302688526)

_s128 = scipy.linalg.sqrtm(a128.astype(complex))
assert np.allclose(_s128 @ _s128, a128, atol=1e-8)

_t128, _z128 = scipy.linalg.schur(a128, output="real")
_w128 = []
_j = 0
while _j < 128:
    if _j == 127 or _t128[_j + 1, _j] == 0.0:
        _w128.append(complex(_t128[_j, _j], 0.0))
        _j += 1
    else:
        _b, _c = _t128[_j, _j + 1], _t128[_j + 1, _j]
        _im = np.sqrt(-_b * _c)
        _w128.append(complex(_t128[_j, _j], _im))
        _w128.append(complex(_t128[_j, _j], -_im))
        _j += 2
_close128("schur f64 re w 128", fingerprint(np.sort([x.real for x in _w128])), 6.778490790868409, rtol=0)
_close128("schur f64 |im w| 128", fingerprint(np.sort([abs(x.imag) for x in _w128])), 11.875732647594008, rtol=0)

_w128, _vl128, _vr128 = scipy.linalg.eig(a128, left=True, right=True)
_order128 = np.argsort(_w128)
_close128("eig f64 spectrum 128", fingerprint(np.sort(_w128)), 6.77849079086841 - 0.3106342436030687j)
_close128("eig f64 |vl| 128", fingerprint(np.abs(_vl128[:, _order128])), -0.975793712159182, rtol=0)
_close128("eig f64 |vr| 128", fingerprint(np.abs(_vr128[:, _order128])), 0.11710260580443393, rtol=0)
_close128("eigvals f64 128", fingerprint(np.sort(np.linalg.eigvals(a128))), 6.77849079086841 - 0.3106342436030687j)
