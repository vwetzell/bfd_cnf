"""Evaluate the first-order bias of the spurious kernel term g*dsig (double-counted template-noise shear):
   m_S = N_S / Den_S,  N_S = sum_a |d_a| INT_S dD (d_a P) |w|,  |w| = -d q1/d M1 ~ alpha Mr / sigma^2,
   Den_S = <q1^2>_S ~ INT_S P alpha^2 Mr^2 / sigma^2.
Spin-2 conditional treated as isotropic Gaussian with variance sigma^2(F, r) (observed, incl. noise) for the
EVALUATION only.  P(F, r): histogram of the real g0 targets.  alpha(F, r) = -<dM/dg>/Mr from deep templates."""
import fitsio, numpy as np, sys
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
D = "../bfd_cnf_imsims/data"; S = sys.argv[1]
t = np.asarray(fitsio.read(f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits", columns=["moments"])["moments"], float)
tm = fitsio.read(f"{D}/moments_bulgedisc_g2_bdg2nw.fits", columns=["moments", "dm_dg"])
mn, dd = np.asarray(tm["moments"], float), np.asarray(tm["dm_dg"], float)
dsig = {"DES": (10967.827, 84698.514, 805413.62), "deep": (252.0694, 1946.5936, 18510.512)}
d_f, d_r, d_c = (a - b for a, b in zip(dsig["DES"], dsig["deep"]))       # truth carries the deep term
Fe = np.geomspace(1000, 150000, 91); re = np.arange(1.0, 4.6001, 0.04)
Fc, rc = np.sqrt(Fe[1:] * Fe[:-1]), 0.5 * (re[1:] + re[:-1]); dF, dr = np.diff(Fe), np.diff(re)
F, R = np.meshgrid(Fc, rc, indexing="ij")
def binned(m, vals=None):
    i = np.digitize(m[:, 0], Fe) - 1; j = np.digitize(m[:, 1] / m[:, 0], re) - 1
    ok = (i >= 0) & (i < len(Fc)) & (j >= 0) & (j < len(rc)); k = i[ok] * len(rc) + j[ok]
    n = np.bincount(k, minlength=F.size).reshape(F.shape)
    if vals is None: return n
    return n, [np.bincount(k, v[ok], minlength=F.size).reshape(F.shape) for v in vals]
N = len(t)
s2v = 0.5 * (t[:, 2] ** 2 + t[:, 3] ** 2)
n, (s2s, cs, ccs, s2cs) = binned(t, [s2v, t[:, 4], t[:, 4] ** 2, s2v * t[:, 4]])
p = n / (N * dF[:, None] * dr[None, :])                    # density per unit Mf per unit r, per galaxy
with np.errstate(invalid="ignore", divide="ignore"):
    sig2 = s2s / n; varc = ccs / n - (cs / n) ** 2; dsig2_dc = (s2cs / n - sig2 * cs / n) / varc
import bfd
if "--posterior" in sys.argv:   # posterior-mean velocity at the NOISY target moments: deep templates + N(C_M - C_t,deep)
    CM = bfd.MomentCovariance.bulkUnpack(np.asarray(fitsio.read(f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits", columns=["cov"], rows=[0])["cov"], float))[0]
    Ct = bfd.MomentCovariance.bulkUnpack(np.asarray(fitsio.read(f"{D}/moments_bulgedisc_g2_bdg2nw.fits", columns=["cov"])["cov"], float)).mean(0)
    rng = np.random.default_rng(5); md = np.concatenate([mn + rng.standard_normal(mn.shape) @ np.linalg.cholesky(CM - Ct).T for _ in range(2)])
    vv = np.concatenate([-(0.5 * (dd[:, 0, 2] + dd[:, 1, 3]))] * 2)
    nt_, (vs,) = binned(md, [vv / md[:, 1]])
else:
    nt_, (vs,) = binned(mn, [-(0.5 * (dd[:, 0, 2] + dd[:, 1, 3])) / mn[:, 1]])
with np.errstate(invalid="ignore", divide="ignore"):
    alpha = vs / nt_
alpha = np.where(nt_ > 30, alpha, np.nan)
# fill gaps (sparse corners) by nearest in r at fixed F
for A in (sig2, dsig2_dc, alpha):
    for i in range(A.shape[0]):
        ok = np.isfinite(A[i]) & (n[i] > 30)
        A[i] = np.interp(rc, rc[ok], A[i][ok]) if ok.sum() > 2 else np.nan
w = alpha * R * F / sig2                                     # |w| = alpha Mr / sigma^2
ps = gaussian_filter(p, 1.0)
dpF = np.gradient(ps, Fc, axis=0); dpr = np.gradient(ps, rc, axis=1)
# (F, r) form: INT dF dr |w| [ d_f (dp/dF - p/F) + (d_r - r d_f) dp/dr / F ]  (+ Mc term)
nf = w * d_f * (dpF - ps / F); nr = w * (d_r - R * d_f) * dpr / F
nc = d_c * ps * alpha * R * F * dsig2_dc / sig2 ** 2
den = ps * alpha ** 2 * (R * F) ** 2 / sig2
def win(slo, shi, flo, fhi, ts=0.05, tf=150.0):
    return (norm.cdf((R - slo) / ts) - norm.cdf((R - shi) / ts)) * (norm.cdf((F - flo) / tf) - norm.cdf((F - fhi) / tf))
A = dF[:, None] * dr[None, :]
def m(W):
    g = lambda x: np.nansum(W * x * A)
    D_ = g(den); return 1e3 * g(nf) / D_, 1e3 * g(nr) / D_, 1e3 * g(nc) / D_, 1e3 * (g(nf) + g(nr) + g(nc)) / D_, D_
print(f"d_f d_r d_c (DES - deep) = {d_f:.0f} {d_r:.0f} {d_c:.0f}")
print(f"{'window':>22s} {'m_f':>7s} {'m_r':>7s} {'m_c':>7s} {'m total':>8s}  {'<q1^2> model':>12s}   (x1e-3)")
rows = [(f"Mf {a}-{b}", (2.2, 3.3, a, b)) for a, b in ((2200, 3000), (3000, 4500), (4500, 8000), (8000, 20000), (20000, 90000))]
rows += [(f"r {a}-{b}", (a, b, 2200, 90000)) for a, b in zip([2.2, 2.6, 3.0, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8], [2.6, 3.0, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9])]
rows += [(f"window 2.2-{u}", (2.2, u, 2200, 90000)) for u in (3.3, 3.4, 3.5, 3.6, 3.7, 3.8)]
for lab, wv in rows:
    mf_, mr_, mc_, mt, d_ = m(win(*wv))
    print(f"{lab:>22s} {mf_:+7.2f} {mr_:+7.2f} {mc_:+7.2f} {mt:+8.2f}  {d_:12.4g}")
np.savez(f"{S}/grid.npz", F=F, R=R, p=p, sig2=sig2, alpha=alpha, dsig2_dc=dsig2_dc, n=n)
