"""DIAGNOSTIC: is a Gaussian (mean + covariance) good enough for the centroid marginal inside BFD's likelihood?  CPU.
(2026-10-18)  Per template G (bdg2n copies, window region), exact eq. (pMsG2) up to the common J(M):
  A_exact(M, g) = SUM_u da L(X(u, g); Sigma_X) N(M - M(u, g); C_M)
against   A_mean = W N(M - mu; C_M) / J(mu),   A_gauss = W N(M - mu; C_M + V) / J(mu)
with W, mu, V the J-weighted copy sum / mean / covariance (vcov.py's targets), all lensed at g.  M drawn from the
exact model at g = 0 (copy by weight + C_M noise).  Reports, over (template, M) samples, the error of
log A and of the shear score d log A / dg1 (central difference, +/-H) relative to the rms exact score.
Usage: python dev/gauss_vs_exact.py [NGAL] [NM]
"""
import sys
sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, bfd
from imsims.copies import log_weights_base, log_jacobian

NG = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
NM = int(sys.argv[2]) if len(sys.argv) > 2 else 16
H = 0.02
f = fitsio.FITS("../bfd_cnf_imsims/data/copies_bulgedisc_g2_bdg2n_des15c.fits")
G = f["GALAXIES"].read()
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(G["cov"][:1], np.float64))[0]
sx = np.asarray(G["cov_odd"][0], np.float64)
m0 = np.asarray(G["moments"], np.float64)
s = m0[:, 1] / m0[:, 0]
win = np.flatnonzero((m0[:, 0] > 2200) & (m0[:, 0] < 20000) & (s > 2.2) & (s < 3.5))[:NG]
gal = f["COPIES"].read_column("gal")
rng = np.random.default_rng(3)
Lc = np.linalg.cholesky(cm); Ci = np.linalg.inv(cm)


def lognorm(r, C):
    L = np.linalg.cholesky(C); y = np.linalg.solve(L, r.T).T
    return -0.5 * (y ** 2).sum(-1) - np.log(np.diag(L)).sum()


def lens(c, g):
    q = np.array([0.5 * g * g, 0, 0])
    m = np.asarray(c["moments"], np.float64) + g * c["dm_dg"][:, 0] + 0.5 * g * g * c["d2m_dg2"][:, 0]
    xy = np.asarray(c["xy"], np.float64) + g * c["dxy_dg"][:, 0] + 0.5 * g * g * c["d2xy_dg2"][:, 0]
    det = sx[0] * sx[2] - sx[1] ** 2
    lL = (np.log(c["da"]) - 0.5 * (sx[2] * xy[:, 0] ** 2 - 2 * sx[1] * xy[:, 0] * xy[:, 1] + sx[0] * xy[:, 1] ** 2) / det)
    return m, lL                                            # lL = log(da L(X)); J-weighted: + log J(m)


res = {k: [] for k in ("val_mean", "val_gauss", "score_exact", "score_mean", "score_gauss")}
skew = []
for gi in win:
    a, b = np.searchsorted(gal, [gi, gi + 1])
    c = f["COPIES"].read(rows=np.arange(a, b))
    m_0, lL0 = lens(c, 0.0)
    p = np.exp(lL0 - lL0.max()); p /= p.sum()
    idx = rng.choice(len(p), NM, p=p)
    M = m_0[idx] + rng.standard_normal((NM, 5)) @ Lc.T     # targets drawn from the exact model at g = 0
    out = {}
    for gg in (H, 0.0, -H):
        m, lL = lens(c, gg)
        ok = np.isfinite(lL)
        m, lL = m[ok], lL[ok]
        lJ = log_jacobian(m)
        # exact: SUM_u exp(lL) N(M - m_u; C)
        ln = np.stack([lognorm(Mk - m, cm) for Mk in M])                  # (NM, ncopy)
        t = ln + lL[None]; mx = t.max(1, keepdims=True)
        ex = (mx[:, 0] + np.log(np.exp(t - mx).sum(1)))
        w = np.exp(lL + lJ - (lL + lJ).max()); lW = np.log(w.sum()) + (lL + lJ).max()
        w /= w.sum()
        mu = w @ m; d = m - mu; V = (w[:, None] * d).T @ d
        lJmu = log_jacobian(mu[None])[0]
        me = lW - lJmu + lognorm(M - mu, cm)
        ga = lW - lJmu + lognorm(M - mu, cm + V)
        out[gg] = (ex, me, ga)
        if gg == 0.0:
            skew.append((w @ d[:, :2] ** 3) / np.maximum(np.diag(V)[:2], 1e-30) ** 1.5)
    for j, k in enumerate(("exact", "mean", "gauss")):
        sc = (out[H][j] - out[-H][j]) / (2 * H)
        res["score_" + k].append(sc)
    res["val_mean"].append(out[0.0][1] - out[0.0][0]); res["val_gauss"].append(out[0.0][2] - out[0.0][0])
r = {k: np.concatenate(v) for k, v in res.items()}
fin = np.all([np.isfinite(r[k]) for k in ("score_exact", "score_mean", "score_gauss")], 0)
print(f"finite score samples: {fin.sum()} of {fin.size}")
r = {k: v[fin] for k, v in r.items()}
se = r["score_exact"]
print(f"{len(win)} window templates x {NM} targets; within-template skewness (Mf, Mr) median "
      + " ".join(f"{v:+.2f}" for v in np.median(np.array(skew), 0)))
for k in ("mean", "gauss"):
    v = r["val_" + k]
    print(f"  {k:5s}: log A error  mean {v.mean():+.2e}  rms about mean {v.std():.2e}")
for k in ("mean", "gauss"):
    d = r["score_" + k] - se
    print(f"  {k:5s}: score error / rms exact score  rms {d.std() / se.std():.2e}   mean {d.mean() / se.std():+.2e}"
          f"   (mean error / mean |exact score| {d.mean() / np.abs(se).mean():+.2e})")
