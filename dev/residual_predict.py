"""First-order corrected-m bias from a population (prior) error that shears with the true physics  (2026-10-25, CPU).

Theorem (RESIDUAL_DERIVATION.md): if ln P~ = ln P + eps and the model's density is carried by the true transport, then
    m_S = -[ INT P q eps (v.grad W) + INT P dv.grad(W q) + R_s dP_s/(1-P_s) ] / <q^2>_S,
dv = E~[u|D] - E[u|D] = U C_M grad eps (Tweedie, u ~ linear).  Evaluated for eps = a spin-2 width error kappa
(observed spin-2 variance x (1 + kappa)), Gaussian spin-2 conditional, v_1 = -alpha Mr, v_a = -beta_a M1:
    T1 = kappa SUM_{a=f,r} INT p A beta_a d_aW                     (edge, population error itself)
    T2 = kappa SUM_{a=f,r} INT p A beta_a (C11/s2) d_aW            (edge, noise-posterior)
    T3 = kappa SUM_{a=f,r,c} INT W p beta_a C11 d_a(A/s2)          (bulk, noise-posterior spin-0 velocity)
    T4 = kappa INT W p (A/s2^2) SUM_b U_1b (C grad s2)_b           (bulk, noise-posterior spin-2 velocity)
Usage: python dev/residual_predict.py KAPPA
       python dev/residual_predict.py V   (2026-11-05: kappa per cell = -V11/s2, V11 = 4 C_X^2/Mf^2, the centroid shift-mixture
       variance the deterministic centroid layer omits, RESIDUAL_DERIVATION 3; C_X from the targets' cov_odd)"""
import sys
import bfd, fitsio, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
D = "../bfd_cnf_imsims/data"; kappa = sys.argv[1]
t = fitsio.read(f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits", columns=["moments", "cov", "cov_odd"])
m = np.asarray(t["moments"], float)
CM = bfd.MomentCovariance.bulkUnpack(np.asarray(t["cov"][:1], float))[0]
tm = fitsio.read(f"{D}/moments_bulgedisc_g2_bdg2nw.fits", columns=["moments", "dm_dg", "cov"])
mn, dd = np.asarray(tm["moments"], float), np.asarray(tm["dm_dg"], float)
Ct = bfd.MomentCovariance.bulkUnpack(np.asarray(tm["cov"], float)).mean(0)
rng = np.random.default_rng(5)
md = np.concatenate([mn + rng.standard_normal(mn.shape) @ np.linalg.cholesky(CM - Ct).T for _ in range(2)])
dd2 = np.concatenate([dd, dd])
Fe = np.geomspace(1000, 150000, 61); re = np.arange(1.0, 4.6001, 0.05)
Fc, rc = np.sqrt(Fe[1:] * Fe[:-1]), 0.5 * (re[1:] + re[:-1]); dF, dr = np.diff(Fe), np.diff(re)
F, R = np.meshgrid(Fc, rc, indexing="ij"); A2 = dF[:, None] * dr[None, :]
def bins(x):
    i = np.digitize(x[:, 0], Fe) - 1; j = np.digitize(x[:, 1] / x[:, 0], re) - 1
    ok = (i >= 0) & (i < len(Fc)) & (j >= 0) & (j < len(rc)); return ok, i[ok] * len(rc) + j[ok]
def bsum(x, v):
    ok, k = bins(x); return np.bincount(k, v[ok], minlength=F.size).reshape(F.shape)
n = bsum(m, np.ones(len(m))); p = gaussian_filter(n / (len(m) * A2), 1.0)
s2 = bsum(m, 0.5 * (m[:, 2] ** 2 + m[:, 3] ** 2)) / np.maximum(n, 1)
ns = bsum(md, np.ones(len(md)))
alpha = bsum(md, -(0.5 * (dd2[:, 0, 2] + dd2[:, 1, 3])) / md[:, 1]) / np.maximum(ns, 1)
den1 = bsum(md, md[:, 2] ** 2 + md[:, 3] ** 2)
beta = {a: -bsum(md, dd2[:, 0, k] * md[:, 2] + dd2[:, 1, k] * md[:, 3]) / np.maximum(den1, 1e-30) for a, k in (("f", 0), ("r", 1), ("c", 4))}
# d sigma^2/d Mc within bin (regression)
c = m[:, 4]; cs, ccs, s2c = bsum(m, c), bsum(m, c * c), bsum(m, 0.5 * (m[:, 2] ** 2 + m[:, 3] ** 2) * c)
with np.errstate(invalid="ignore", divide="ignore"):
    ds2dc = (s2c / n - s2 * cs / n) / (ccs / n - (cs / n) ** 2)
good = (n > 50) & (ns > 50)
for G_ in [s2, alpha, ds2dc] + list(beta.values()):
    for i in range(G_.shape[0]):
        ok = good[i] & np.isfinite(G_[i])
        G_[i] = np.interp(rc, rc[ok], G_[i][ok]) if ok.sum() > 3 else np.nan
for G_ in [s2, alpha, ds2dc] + list(beta.values()):
    G_[:] = gaussian_filter(np.nan_to_num(G_), 0.7)
Mr = R * F; A = alpha * Mr
def dMf(X): return np.gradient(X, Fc, axis=0) - (R / F) * np.gradient(X, rc, axis=1)
def dMr(X): return np.gradient(X, rc, axis=1) / F
u1 = -A
U1 = {"f": dMf(u1), "r": dMr(u1), "c": 0.0}
gs2 = {"f": dMf(s2), "r": dMr(s2), "c": ds2dc}
idx = {"f": 0, "r": 1, "c": 4}
Cgs2 = {b: sum(CM[idx[b], idx[bb]] * gs2[bb] for bb in "frc") for b in "frc"}
C11 = CM[2, 2]
CX = 0.5 * float(t["cov_odd"][0][0] + t["cov_odd"][0][2])
kap = -4 * CX ** 2 / (F ** 2 * s2) if kappa == "V" else float(kappa) * np.ones_like(F)
def W_and_grad(slo, shi, flo, fhi, ts=0.05, tf=150.0):
    a1, a2 = norm.cdf((R - slo) / ts) - norm.cdf((R - shi) / ts), norm.cdf((F - flo) / tf) - norm.cdf((F - fhi) / tf)
    dWr = (norm.pdf((R - slo) / ts) - norm.pdf((R - shi) / ts)) / ts * a2          # dW/dr at fixed F
    dWF = a1 * (norm.pdf((F - flo) / tf) - norm.pdf((F - fhi) / tf)) / tf             # dW/dF at fixed r
    return a1 * a2, {"f": dWF - (R / F) * dWr, "r": dWr / F}
def terms(win):
    W, dW = W_and_grad(*win)
    I = lambda X: np.nansum(X * A2)
    q2 = I(W * p * A ** 2 / s2)
    T1 = sum(I(kap * p * A * beta[a] * dW[a]) for a in "fr")
    T2 = sum(I(kap * p * A * beta[a] * (C11 / s2) * dW[a]) for a in "fr")
    T3 = sum(I(kap * W * p * beta[a] * C11 * (dMf(A / s2) if a == "f" else dMr(A / s2) if a == "r" else -A * ds2dc / s2 ** 2)) for a in "frc")
    T4 = I(kap * W * p * (A / s2 ** 2) * sum(U1[b] * Cgs2[b] for b in "fr"))
    return [-1e3 * x / q2 for x in (T1, T2, T3, T4)], q2
print(f"kappa = {kappa} (cell kappa at Mr/Mf 2.2-3.3, Mf 2200-3000 / 4500-8000 / 20-90k: "
      f"{np.nanmedian(kap[(R > 2.2) & (R < 3.3) & (F > 2200) & (F < 3000)]):+.4f} {np.nanmedian(kap[(R > 2.2) & (R < 3.3) & (F > 4500) & (F < 8000)]):+.4f} {np.nanmedian(kap[(R > 2.2) & (R < 3.3) & (F > 20000)]):+.5f}); beta_f, beta_r, beta_c medians in 2.2-3.3: "
      f"{np.nanmedian(beta['f'][(R > 2.2) & (R < 3.3)]):.3f} {np.nanmedian(beta['r'][(R > 2.2) & (R < 3.3)]):.3f} {np.nanmedian(beta['c'][(R > 2.2) & (R < 3.3)]):.3f}")
print(f"{'window':>18s} {'T1 edge':>8s} {'T2 edge':>8s} {'T3 bulk':>8s} {'T4 bulk':>8s} {'m (x1e-3)':>10s}  <q^2>model")
for u in (3.3, 3.4, 3.5, 3.6, 3.7, 3.8):
    ts_, q2 = terms((2.2, u, 2200, 90000))
    print(f"{'2.2-' + str(u):>18s} " + " ".join(f"{x:+8.2f}" for x in ts_) + f" {sum(ts_):+10.2f}  {q2:.3f}")
for lo, hi in ((2200, 3000), (3000, 4500), (4500, 8000), (8000, 20000), (20000, 90000)):
    ts_, q2 = terms((2.2, 3.3, lo, hi))
    print(f"{'Mf ' + str(lo) + '-' + str(hi):>18s} " + " ".join(f"{x:+8.2f}" for x in ts_) + f" {sum(ts_):+10.2f}  {q2:.3f}")
