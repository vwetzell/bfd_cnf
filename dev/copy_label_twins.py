"""Point (collapsed copy-mean) shear labels from noisy vs deep twin copies at a fixed Sigma_X.  (2026-10-26)  CPU, numpy.

The centroid stage's response target is the eq-36-weighted copy mean of the lensed copies, mbar_G(g), at fixed Sigma_X,
plus the noise-G term (built from template dm_dg's noise covariance G).  bdg2w (DES-depth templates) and bdg2nw (deep)
share galaxies and the pixel-noise field scaled by s, so per galaxy, to first order in noise:
  R_w = d mbar/dg1 (noisy copies, Sigma_X - <Sigma_X,t,w>),  R_n (deep copies, Sigma_X - <Sigma_X,t,n>)
  N_R = s (R_w - R_n)/(s - 1)   noise part of the copy label;   R_gal = (s R_n - R_w)/(s - 1)
  N_D = s (D_w - D_n)/(s - 1)   noise part of template dm_dg (what noise-G is built to cancel, validated 10-25)
If N_R = N_D galaxy by galaxy, noise-G cancels the copy label's noise exactly as it does dm_dg's and the current
centroid labels have the same conditional mean as exact ones (option A ~ 0 from the labels).  Reported per bin of the
NOISY template moments (what the label is conditioned on), Mr/Mf 2.2-3.5, M1/g1 and Mr/g1 partials, x1e3 of <R_gal>:
  <N_R>, <N_D>, <N_R - N_D>  and the slope sum(N_R N_D)/sum(N_D N_D) - 1.
Usage: python dev/copy_label_twins.py
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
import fitsio, numpy as np
import bias as B
from collapse_test import atoms

D = "../bfd_cnf_imsims/data/"
NCH = 32
sx_tgt = np.asarray(fitsio.read(D + "targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0], columns=["cov_odd"])["cov_odd"][0], float)


def labels(tag, tdata):
    """Per galaxy id: d mbar/dg1 (5,) at the target Sigma_X minus this catalog's mean template Sigma_X."""
    sx = sx_tgt - B.template_sigma_x(D + tdata)
    Si = np.linalg.inv(np.array([[sx[0], sx[1]], [sx[1], sx[2]]]))
    f = fitsio.FITS(D + f"copies_bulgedisc_g2_{tag}.fits")["COPIES"]
    gal = f.read_column("gal")
    cuts = np.flatnonzero(np.diff(gal)) + 1
    bounds = [0] + [int(cuts[np.searchsorted(cuts, k * len(gal) // NCH)]) for k in range(1, NCH)] + [len(gal)]
    ids, out = [], []
    cols = ["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"]
    for i0, i1 in zip(bounds[:-1], bounds[1:]):
        raw = f.read(columns=cols, rows=np.arange(i0, i1))
        c = {k: np.asarray(raw[k], np.float64) for k in cols[1:]}
        g = np.asarray(raw["gal"], np.int64)
        _, (A, M), st = atoms(c, Si, g)
        ids.append(g[st]); out.append(M[1])
        print(f"  {tag}: rows {i1}/{len(gal)}", file=sys.stderr, flush=True)
    return np.concatenate(ids), np.concatenate(out)


iw, Rw = labels("bdg2w_tn15c", "moments_bulgedisc_g2_bdg2w.fits")
i_n, Rn = labels("bdg2nw_des15c", "moments_bulgedisc_g2_bdg2nw.fits")
ids = np.intersect1d(iw, i_n)
Rw, Rn = Rw[np.searchsorted(iw, ids)], Rn[np.searchsorted(i_n, ids)]
cols = ["moments", "cov", "dm_dg"]
tw = fitsio.read(D + "moments_bulgedisc_g2_bdg2w.fits", columns=cols, rows=ids)
tn = fitsio.read(D + "moments_bulgedisc_g2_bdg2nw.fits", columns=cols, rows=ids)
s = np.sqrt(tw["cov"][:, 0] / tn["cov"][:, 0])[:, None]
Dw, Dn = np.asarray(tw["dm_dg"][:, 0], float), np.asarray(tn["dm_dg"][:, 0], float)
NR, Rg = s * (Rw - Rn) / (s - 1), (s * Rn - Rw) / (s - 1)
ND, Dg = s * (Dw - Dn) / (s - 1), (s * Dn - Dw) / (s - 1)
T = np.asarray(tw["moments"], float)
sr = T[:, 1] / T[:, 0]
ok = np.isfinite(NR).all(1) & np.isfinite(ND).all(1)
print(f"{len(ids)} galaxies in both catalogs, {int((~ok).sum())} non-finite dropped; s median {np.median(s):.2f}")
print(f"copy-mean galaxy label vs template galaxy label (all, M1): <R_gal>/<D_gal> = {Rg[ok, 2].mean() / Dg[ok, 2].mean():.4f}")
FB = [1200, 2200, 3000, 4500, 8000, 20000, 90000]
rng = np.random.default_rng(0)
for k_, lab in ((2, "M1/g1"), (1, "Mr/g1")):
    print(f"\n{lab}: x1e3 of <R_gal> (bootstrap errors), bins in NOISY template moments, Mr/Mf 2.2-3.5")
    for lo, hi in zip(FB[:-1], FB[1:]):
        k = ok & (T[:, 0] >= lo) & (T[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5)
        nr, nd, rg = NR[k, k_], ND[k, k_], Rg[k, k_]
        if lab == "Mr/g1":     # spin-0 partial: mean ~ 0 by isotropy; normalise by rms instead
            norm = np.sqrt((rg ** 2).mean())
        else:
            norm = rg.mean()
        def st(i):
            return np.array([nr[i].mean(), nd[i].mean(), (nr[i] - nd[i]).mean()]) / norm, (nr[i] @ nd[i]) / (nd[i] @ nd[i]) - 1
        (a, sl) = st(slice(None))
        bs = [st(rng.integers(0, k.sum(), k.sum())) for _ in range(100)]
        ea = np.std([b[0] for b in bs], 0); es = np.std([b[1] for b in bs])
        print(f"  Mf {lo:>5}-{hi:<5} n {k.sum():6d}  <N_R> {1e3*a[0]:+7.2f}±{1e3*ea[0]:.2f}  <N_D> {1e3*a[1]:+7.2f}±{1e3*ea[1]:.2f}"
              f"  <N_R-N_D> {1e3*a[2]:+7.2f}±{1e3*ea[2]:.2f}  slope-1 {1e3*sl:+7.1f}±{1e3*es:.1f}"
              f"  rms N_R/N_D {np.sqrt((nr**2).mean()/(nd**2).mean()):.3f}")
