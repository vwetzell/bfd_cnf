"""Known-galaxy shear test of the noisy-target likelihood BEYOND its mean (2026-11-09).  CPU, no flow.

dev/real_vs_copies.py showed the model's MEAN response (copy cloud + J tilt) equals the pixel process to 1e-5.  This
asks whether the full per-galaxy likelihood, as the pipeline represents it, gives an unbiased shear.  For each noiseless
galaxy: K noise fields x antithetic sign, rendered at g1 = +-H and measured as the catalogs are.  Each realisation's D
(first 4 moments; C = the target even covariance) is scored with three per-galaxy likelihoods; Q, R by central finite
differences in g of the copies' exact 2nd-order Taylor lensing (moments and centroid X):
  cloud   l = log SUM_u da_u L(X_u(g)) N(D - M_u(g); C)     the exact (Kac-Rice) model; J(D) is g-free and drops out
  point   l = log N(D - mbar(g); C) - log J(mbar(g))        the flow's representation (f_cen = mbar) + bias.py's 1/J(m)
  notilt  l = log N(D - mbar(g); C)                          the same without any J handling
  mbar(g) = the copies' J-weighted mean (weights da L(X) J(M)), what f_cen regresses on.
Per Mf bin, the known-galaxy one-step estimator m = SUM (Q(D+) - Q(D-))/2H / SUM -(R(D+) + R(D-))/2 - 1.  The cloud
model is exact, so its m is the method's own O(H^2) floor; point - cloud (paired, same realisations) is the cost of the
pipeline's representation of the noisy-target likelihood.
Usage: python dev/known_gal_tilt.py OUT.npz [N_PER_BIN_SCALE] [K] [PROCS]
"""
import os
import sys

sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np
import fitsio
import bfd
from multiprocessing import get_context
from scipy.special import logsumexp
from imsims import sim, copies as CP

D_ = "../bfd_cnf_imsims/data/"
OUT = sys.argv[1]
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5   # 0.001 -> 3+ galaxies per bin (smoke)
K = int(sys.argv[3]) if len(sys.argv) > 3 else 20
PROCS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
N_ALL, SEED, POP, NOISE, H, HG, SRANGE = 500000, 0, "bulgedisc_g2", 2.289, 0.01, 1e-3, 1.5
EDGES = [2200, 3500, 6000, 12000, 30000, 90000]
NBIN = [6000, 6000, 4000, 2000, 1000]
SHARE = np.array([0.175, 0.248, 0.261, 0.205, 0.111])
MODELS = ("cloud", "point", "notilt")
_P = CP._P


def ells(Dobs, cp, Ci, Si, g):
    """(3, nr) log-likelihoods of the realisations Dobs (nr, 4) at shear g under the three models."""
    m, Dm, W, X, DX, WX, da = cp
    M = m + g * Dm + 0.5 * g * g * W
    Xg = X + g * DX + 0.5 * g * g * WX
    lw = np.log(da) - 0.5 * np.einsum("ni,ij,nj->n", Xg, Si, Xg)
    r = Dobs[:, None, :] - M[None, :, :4]
    J = 0.25 * (M[:, 1] ** 2 - M[:, 2] ** 2 - M[:, 3] ** 2)
    # normalised: INT J(D) SUM_u da L N dD = SUM_u da L J(M_u) (Tr(BC) = 0), = 1 detection in the continuum (Kac-Rice)
    cloud = (logsumexp(lw[None, :] - 0.5 * np.einsum("rni,ij,rnj->rn", r, Ci, r), axis=1)
             - logsumexp(lw + np.log(J)))
    wj = np.exp(lw + np.log(J) - (lw + np.log(J)).max()); wj /= wj.sum()
    mb = wj @ M
    rb = Dobs - mb[:4]
    nt = -0.5 * np.einsum("ri,ij,rj->r", rb, Ci, rb)
    return np.stack([cloud, nt - np.log(0.25 * (mb[1] ** 2 - mb[2] ** 2 - mb[3] ** 2)), nt])


def qr(Dobs, cp, Ci, Si):
    lm, l0, lp = (ells(Dobs, cp, Ci, Si, s) for s in (-HG, 0.0, HG))
    return (lp - lm) / (2 * HG), (lp - 2 * l0 + lm) / HG ** 2


def one(args):
    i, g, off = args
    wt = bfd.KBlackmanHarris(weightSigma=sim.WEIGHT_SIGMA)
    _, draw = sim.POPULATIONS[POP]
    gal, gp, gm = (draw(g, shear=(s, 0.0)) for s in (0.0, H, -H))
    mc0 = sim._measure(gal, wt, NOISE)
    cov = mc0.getCovariance(); C = np.asarray(cov.even, float); odd = np.asarray(cov.odd, float)
    kw = dict(sigmaXY=np.sqrt(odd[0, 0]), sigmaFlux=np.sqrt(C[0, 0]), sn_min=0.0, sigmaMax=CP.SIGMA_MAX * SRANGE,
              sigmaStep=CP.SIGMA_STEP / SRANGE, xy_max=CP.XY_MAX, xy_offset=off)
    r = mc0.makeTemplates(**kw)
    if not r[0] or r[1][0] is None:
        return None
    ev = np.array([np.asarray(t.even, float) for t in r[1]]); od = np.array([np.asarray(t.odd, float) for t in r[1]])
    cp = (ev[:, :, _P.D0], ev[:, :, _P.DG1], ev[:, :, _P.DG1DG1], od[:, :, _P.D0], od[:, :, _P.DG1], od[:, :, _P.DG1DG1],
          np.array([t.nda for t in r[1]]))
    Ci, Si = np.linalg.inv(C[:4, :4]), np.linalg.inv(odd)
    meas = lambda img: (lambda mc: (np.asarray(mc.getMoment(0.0, 0.0).even, float)[:4],
                                    sim.fill_row(np.zeros(1, sim.ROW_DTYPE)[0], mc)["badcenter"]))(sim._measure(img, wt, NOISE))
    Dp, Dm_ = [], []
    for k in range(K):
        n = np.random.default_rng([SEED, 7, i, k]).normal(0.0, NOISE, gal.shape)
        for s in (1.0, -1.0):
            (a, ba), (b, bb) = meas(gp + s * n), meas(gm + s * n)
            if not (ba or bb):
                Dp.append(a); Dm_.append(b)
    Qp, Rp = qr(np.array(Dp), cp, Ci, Si)
    Qm, Rm = qr(np.array(Dm_), cp, Ci, Si)
    num = ((Qp - Qm) / (2 * H)).sum(1)          # (3,) per model
    den = (-(Rp + Rm) / 2).sum(1)
    return i, float(np.asarray(mc0.getMoment(0.0, 0.0).even)[0]), num, den, len(Dp)


if __name__ == "__main__":
    T = np.asarray(fitsio.read(D_ + "moments_bulgedisc_g2_bdg2nw.fits", columns=["moments"])["moments"], float)
    sr = T[:, 1] / T[:, 0]
    nb = [max(3, int(n * SCALE)) for n in NBIN]
    rows = np.sort(np.concatenate([np.flatnonzero((T[:, 0] >= lo) & (T[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5))[:n]
                                   for lo, hi, n in zip(EDGES[:-1], EDGES[1:], nb)]))
    sample, _ = sim.POPULATIONS[POP]
    rng = np.random.default_rng(SEED)
    pop = sample(N_ALL, rng)
    offsets = rng.random((N_ALL, 2)) - 0.5
    with get_context("forkserver").Pool(PROCS) as p:
        out = [r for r in p.imap_unordered(one, [(int(i), pop[i], offsets[i]) for i in rows], chunksize=4) if r is not None]
    idx, Mf, num, den, nval = (np.array(v) for v in zip(*out))
    np.savez(OUT, idx=idx, Mf=Mf, num=num, den=den, nval=nval)
    rng = np.random.default_rng(1)
    print(f"{len(idx)} galaxies, {nval.sum()} realisation pairs; known-galaxy m x1e-3 (bootstrap over galaxies)")
    print("Mf bin            n     " + "  ".join(f"{s:>16s}" for s in MODELS) + "     point - cloud    notilt - cloud")
    per = {s: [] for s in MODELS + ("pc", "nc")}
    for b in range(5):
        k = np.flatnonzero((Mf >= EDGES[b]) & (Mf < EDGES[b + 1]))
        bs = rng.integers(0, len(k), (200, len(k)))
        mm = lambda j, kk: num[kk, j].sum(-1) / den[kk, j].sum(-1) - 1
        vals = {s: (mm(j, k), np.std(mm(j, k[bs]))) for j, s in enumerate(MODELS)}
        dpc = mm(1, k) - mm(0, k), np.std(mm(1, k[bs]) - mm(0, k[bs]))
        dnc = mm(2, k) - mm(0, k), np.std(mm(2, k[bs]) - mm(0, k[bs]))
        for s in MODELS:
            per[s].append(vals[s])
        per["pc"].append(dpc); per["nc"].append(dnc)
        print(f"Mf {EDGES[b]:>5}-{EDGES[b + 1]:<5} {len(k):5d}  " + "  ".join(f"{1e3 * v:+8.3f}+-{1e3 * e:.3f}" for v, e in vals.values())
              + f"   {1e3 * dpc[0]:+8.3f}+-{1e3 * dpc[1]:.3f}   {1e3 * dnc[0]:+8.3f}+-{1e3 * dnc[1]:.3f}")
    for s, lab in (("pc", "point - cloud"), ("nc", "notilt - cloud"), ("cloud", "cloud")):
        v, e = np.array(per[s]).T
        print(f"Fisher-share weighted {lab}: {1e3 * SHARE @ v:+.3f} +- {1e3 * np.sqrt(SHARE ** 2 @ e ** 2):.3f} e-3")
    print(f"wrote {OUT}\nKNOWN_GAL DONE", flush=True)
