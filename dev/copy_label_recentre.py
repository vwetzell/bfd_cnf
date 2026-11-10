"""Does the template's own recentring response remove the noise part of the copy-mean label?  (2026-10-26)  CPU, numpy.

Copies are the template image re-measured about origins c + u around the template's own (noisy) centre c, with
dm_dg / dxy_dg at those FIXED origins.  If the galaxy shears and the template noise does not, the template centre
moves: X_g(c(g)) + X_n(c(g)) = 0 gives v = dc/dg = -J(c)^-1 DX(c).  Every copy then moves with it:
  D'(u)  = D(u)  + grad_u m(u) . v        DX'(u) = DX(u) + grad_u X(u) . v
(so DX'(0) = 0).  grad_u m, grad_u X and DX(0) come from a per-galaxy weighted quadratic fit in u over its own copies
(weights w at the base Sigma).  Uses only the copies; no noise images, no twins -- the twins only score the result.
Label R (as dev/collapse_test.atoms, M1/g1) before and after, noisy (bdg2w tn15c) and deep (bdg2nw des15c) copies;
reported: galaxy part, noise part N_R and its s^2 scaling, x1e3 of the deep template's mean dm_dg.
Usage: python dev/copy_label_recentre.py [NGAL]
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
import fitsio, numpy as np
import bias as B
from collapse_test import log_s

D = "../bfd_cnf_imsims/data/"
NG = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 150000
sx_t = np.asarray(fitsio.read(D + "targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0], columns=["cov_odd"])["cov_odd"][0], float)


def seg_lstsq(Phi, Y, w, st):
    """Per-segment weighted least squares Y ~ Phi beta; Phi (n, p), Y (n, q) -> beta (nseg, p, q)."""
    A = np.add.reduceat(w[:, None, None] * Phi[:, :, None] * Phi[:, None, :], st)
    b = np.add.reduceat(w[:, None, None] * Phi[:, :, None] * Y[:, None, :], st)
    return np.linalg.solve(A + 1e-12 * np.eye(Phi.shape[1]) * np.trace(A, axis1=1, axis2=2)[:, None, None] / Phi.shape[1], b)


def label(m, m1, X, X1, da, Si, st, seg):
    """d mbar/dg1 for M1 (index 2), analytic as collapse_test.atoms: <m1> + Cov_w(m, lw1), lw1 = a1 + dlnJ."""
    j0, j1, _ = log_s(m, m1, m1 * 0)
    lw = np.log(da) - 0.5 * np.einsum("ni,ij,nj->n", X, Si, X) + j0
    w = np.exp(lw - np.maximum.reduceat(lw, st)[seg]); W = np.add.reduceat(w, st)
    av = lambda x: np.add.reduceat(w * x, st) / W
    lw1 = -np.einsum("ni,ij,nj->n", X1, Si, X) + j1
    return av(m1[:, 2]) + av((m[:, 2] - av(m[:, 2])[seg]) * (lw1 - av(lw1)[seg])), w


def run(tag, tdata):
    sx = sx_t - B.template_sigma_x(D + tdata)
    Si = np.linalg.inv(np.array([[sx[0], sx[1]], [sx[1], sx[2]]]))
    f = fitsio.FITS(D + f"copies_bulgedisc_g2_{tag}.fits")["COPIES"]
    gal = f.read_column("gal"); nrow = int(np.searchsorted(gal, NG))
    starts = np.flatnonzero(np.r_[True, np.diff(gal[:nrow]) != 0]); del gal
    edges = list(starts[::20000]) + [nrow]
    cols = ["gal", "u", "moments", "xy", "da", "dm_dg", "dxy_dg"]
    ids, R0, R1 = [], [], []
    for i0, i1 in zip(edges[:-1], edges[1:]):
        c = f.read(columns=cols, rows=np.arange(i0, i1))
        g = np.asarray(c["gal"], np.int64)
        u, m, X = (np.asarray(c[k], float) for k in ("u", "moments", "xy"))
        m1, X1 = np.asarray(c["dm_dg"][:, 0], float), np.asarray(c["dxy_dg"][:, 0], float)
        st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); seg = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(g)]))
        r0, w = label(m, m1, X, X1, c["da"], Si, st, seg)
        # local quadratic fits in u, weighted by the eq-36 weights (the region the label lives in)
        Phi = np.stack([np.ones(len(u)), u[:, 0], u[:, 1], u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 1] ** 2], 1)
        bm = seg_lstsq(Phi, np.concatenate([m, X, X1], 1), w, st)        # (nseg, 6, 5 + 2 + 2)
        J0 = np.transpose(bm[:, 1:3, 5:7], (0, 2, 1))                     # dX/du at u = 0, (nseg, 2 comp, 2 u)
        v = -np.linalg.solve(J0, bm[:, 0, 7:9][:, :, None])[:, :, 0]      # template recentring velocity dc/dg1
        # grad_u of m and X at each copy from the fit: d/du of [1, u0, u1, u0^2, u0 u1, u1^2]
        dPhi0 = np.stack([0 * u[:, 0], 1 + 0 * u[:, 0], 0 * u[:, 0], 2 * u[:, 0], u[:, 1], 0 * u[:, 0]], 1)
        dPhi1 = np.stack([0 * u[:, 0], 0 * u[:, 0], 1 + 0 * u[:, 0], 0 * u[:, 0], u[:, 0], 2 * u[:, 1]], 1)
        G0 = np.einsum("np,npq->nq", dPhi0, bm[seg][:, :, :7]); G1 = np.einsum("np,npq->nq", dPhi1, bm[seg][:, :, :7])
        vel = G0 * v[seg, 0:1] + G1 * v[seg, 1:2]                        # (n, 7): moments then X
        r1, _ = label(m, m1 + vel[:, :5], X, X1 + vel[:, 5:7], c["da"], Si, st, seg)
        ids.append(g[st]); R0.append(r0); R1.append(r1)
    return np.concatenate(ids), np.concatenate(R0), np.concatenate(R1)


if __name__ == "__main__":
    iw, Rw0, Rw1 = run("bdg2w_tn15c", "moments_bulgedisc_g2_bdg2w.fits")
    i_n, Rn0, Rn1 = run("bdg2nw_des15c", "moments_bulgedisc_g2_bdg2nw.fits")
    ids = np.intersect1d(iw, i_n); a, b = np.searchsorted(iw, ids), np.searchsorted(i_n, ids)
    tw = fitsio.read(D + "moments_bulgedisc_g2_bdg2w.fits", columns=["moments", "cov"], rows=ids)
    tn = fitsio.read(D + "moments_bulgedisc_g2_bdg2nw.fits", columns=["cov", "dm_dg"], rows=ids)
    s = np.sqrt(tw["cov"][:, 0] / tn["cov"][:, 0]); T = np.asarray(tw["moments"], float); sr = T[:, 1] / T[:, 0]
    ref = np.asarray(tn["dm_dg"][:, 0, 2], float)
    ok = np.isfinite(Rw1[a]) & np.isfinite(Rn1[b])
    print(f"{len(ids)} galaxies, {int((~ok).sum())} non-finite after the recentring fit")
    print("M1/g1, x1e3 of <deep template dm_dg>; bins in noisy template moments, Mr/Mf 2.2-3.5")
    for lo, hi in zip([1200, 2200, 3000, 4500, 8000], [2200, 3000, 4500, 8000, 20000]):
        k = ok & (T[:, 0] >= lo) & (T[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5)
        r = ref[k].mean(); out = []
        for name, xw, xn in (("before", Rw0[a][k], Rn0[b][k]), ("after", Rw1[a][k], Rn1[b][k])):
            gal = ((s[k] * xn - xw) / (s[k] - 1)).mean() / r
            nz = s[k] * (xw - xn) / (s[k] - 1) / r
            x = s[k] ** 2 - 1; sl = np.polyfit(x, (xw - xn) / r, 1)[0] * np.mean(x)
            out.append(f"{name}: gal {1e3*(gal-1):+6.1f} N_R {1e3*nz.mean():+6.2f}±{1e3*nz.std()/np.sqrt(k.sum()):.2f} s2-slope {1e3*sl:+6.2f}")
        print(f"Mf {lo:>5}-{hi:<5} n {k.sum():6d} | " + " | ".join(out))
