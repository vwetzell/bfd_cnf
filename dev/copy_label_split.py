"""Split the copy label's noise part: R = <D>_w (moment part) + [R - <D>_w] (recentring/weight part, Cov_w(m, l')).
Twins bdg2w tn15c / bdg2nw des15c, first 150k galaxies, Sigma - <Sigma_t> per catalog.  x1e3 of <R_gal>, M1/g1,
bins in noisy template moments, Mr/Mf 2.2-3.5."""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
import fitsio, numpy as np
import bias as B
from collapse_test import atoms
D = "../bfd_cnf_imsims/data/"
sx_t = np.asarray(fitsio.read(D + "targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0], columns=["cov_odd"])["cov_odd"][0], float)
NG = 150000


def run(tag, tdata):
    sx = sx_t - B.template_sigma_x(D + tdata)
    Si = np.linalg.inv(np.array([[sx[0], sx[1]], [sx[1], sx[2]]]))
    f = fitsio.FITS(D + f"copies_bulgedisc_g2_{tag}.fits")["COPIES"]
    gal = f.read_column("gal"); nrow = int(np.searchsorted(gal, NG))
    starts = np.flatnonzero(np.r_[True, np.diff(gal[:nrow]) != 0]); del gal
    edges = list(starts[::20000]) + [nrow]
    cols = ["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"]
    ids, R, Dm = [], [], []
    for i0, i1 in zip(edges[:-1], edges[1:]):
        raw = f.read(columns=cols, rows=np.arange(i0, i1))
        c = {k: np.asarray(raw[k], np.float64) for k in cols[1:]}
        g = np.asarray(raw["gal"], np.int64)
        _, (A, M), st = atoms(c, Si, g)
        X = c["xy"]; m = c["moments"]
        lw = np.log(c["da"]) - 0.5 * np.einsum("ni,ij,nj->n", X, Si, X) + np.log(m[:, 1]**2 - m[:, 2]**2 - m[:, 3]**2)
        seg = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(g)]))
        w = np.exp(lw - np.maximum.reduceat(lw, st)[seg]); W = np.add.reduceat(w, st)
        ids.append(g[st]); R.append(M[1][:, 2]); Dm.append(np.add.reduceat(w * c["dm_dg"][:, 0, 2], st) / W)
    return np.concatenate(ids), np.concatenate(R), np.concatenate(Dm)


iw, Rw, Dmw = run("bdg2w_tn15c", "moments_bulgedisc_g2_bdg2w.fits")
i_n, Rn, Dmn = run("bdg2nw_des15c", "moments_bulgedisc_g2_bdg2nw.fits")
ids = np.intersect1d(iw, i_n); a, b = np.searchsorted(iw, ids), np.searchsorted(i_n, ids)
Rw, Dmw, Rn, Dmn = Rw[a], Dmw[a], Rn[b], Dmn[b]
cols = ["moments", "cov", "dm_dg"]
tw = fitsio.read(D + "moments_bulgedisc_g2_bdg2w.fits", columns=cols, rows=ids)
tn = fitsio.read(D + "moments_bulgedisc_g2_bdg2nw.fits", columns=cols, rows=ids)
s = np.sqrt(tw["cov"][:, 0] / tn["cov"][:, 0])
ex = lambda xw, xn: s * (xw - xn) / (s - 1)
NR, NDm, ND = ex(Rw, Rn), ex(Dmw, Dmn), ex(tw["dm_dg"][:, 0, 2].astype(float), tn["dm_dg"][:, 0, 2].astype(float))
Nwt = NR - NDm
Rg = (s * Rn - Rw) / (s - 1)
wt_g = Rg - (s * Dmn - Dmw) / (s - 1)
T = np.asarray(tw["moments"], float); sr = T[:, 1] / T[:, 0]
print(f"{len(ids)} galaxies")
for lo, hi in zip([1200, 2200, 3000, 4500, 8000], [2200, 3000, 4500, 8000, 20000]):
    k = (T[:, 0] >= lo) & (T[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5)
    r = Rg[k].mean(); f = lambda x: f"{1e3 * x[k].mean() / r:+7.2f}±{1e3 * x[k].std() / np.sqrt(k.sum()) / abs(r):.2f}"
    print(f"Mf {lo:>5}-{hi:<5} n {k.sum():6d}  N_D {f(ND)}  N_<D>w {f(NDm)}  N_<D>w-N_D {f(NDm - ND)}  N_weight {f(Nwt)}"
          f"  | galaxy weight part {1e3 * wt_g[k].mean() / r:+6.1f}")
