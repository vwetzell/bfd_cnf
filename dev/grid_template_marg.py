"""Template by template: does the eq.-36 centroid marginalisation change with the copy grid at fixed nominal Sigma_X?
(2026-10-17)  CPU, numpy.  Noiseless copies of the same 200k fixed-condition galaxies at --sigma-step 1.0 and 0.5
(--sigma-range 1.0, so grid spacings 1.0 and 0.5 sigma_XY at the nominal Sigma_X = the catalogs' cov_odd).  For every
galaxy, weights w = d2u |J(m(u,g))| N(X(u,g); 0, Sigma_X) (log_weights with X lensed + |J| lensed, as training and the
copy references use) at g1 = 0, +/-H, and per galaxy:
  W        detection integral SUM w
  <m>      weighted mean Mf, Mr, M1 (and <s> = <Mr/Mf>, <e1> = <M1/Mr>)
  sd(m)    weighted sd of Mf, Mr over the shifts (the centroid broadening the flow's centroid layer learns)
  dW/dg, d<e1>/dg, d<M1>/dg   central differences at +/-H
Per-galaxy fine - coarse, relative to the coarse value (or to the population scale for zero-mean quantities): median,
p1/p99, worst; and population means by Mr/Mf band (noiseless g = 0 galaxy moments), Mf 2200-20000.
Usage: python dev/grid_template_marg.py [COARSE] [FINE] [NGAL]
"""
import sys
sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio
from imsims.copies import log_weights, log_jacobian

D = "../bfd_cnf_imsims/data/"
CO = D + (sys.argv[1] if len(sys.argv) > 1 else "copies_bulgedisc_g2_fixed_nl10.fits")
FI = D + (sys.argv[2] if len(sys.argv) > 2 else "copies_bulgedisc_g2_fixed_nl05_200k.fits")
NG = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
H, CH, FLUX = 0.02, 10000, (2200.0, 20000.0)
EDGES = np.array([1.5, 2.2, 2.6, 3.0, 3.2, 3.4, 3.5, 3.6, 4.5])
NAMES = ["W", "Mf", "Mr", "M1", "s", "e1", "sdMf", "sdMr", "dW/dg", "dM1/dg", "de1/dg"]


def per_galaxy(path):
    f = fitsio.FITS(path)
    sx = np.asarray(f["GALAXIES"].read_column("cov_odd")[0], np.float64)
    gal = f["COPIES"].read_column("gal")
    out = np.zeros((NG, len(NAMES)))
    for g0 in range(0, NG, CH):
        r = np.searchsorted(gal, [g0, min(g0 + CH, NG)])
        c = f["COPIES"].read(rows=np.arange(r[0], r[1]))
        m0 = np.asarray(c["moments"], np.float64)
        k = c["gal"] - g0
        n = min(CH, NG - g0)
        res = {}
        for sg in (1, -1, 0):
            g = np.array([sg * H, 0.0])
            m = m0 + g[0] * c["dm_dg"][:, 0] + 0.5 * g[0] ** 2 * c["d2m_dg2"][:, 0]
            lw = log_weights(c, sx, g=g) + log_jacobian(m) - log_jacobian(m0)
            w = np.where(np.isfinite(lw), np.exp(lw), 0.0)
            W = np.bincount(k, w, n)
            mean = lambda x: np.bincount(k, w * x, n) / W
            q = {"W": W, "Mf": mean(m[:, 0]), "Mr": mean(m[:, 1]), "M1": mean(m[:, 2]),
                 "s": mean(m[:, 1] / m[:, 0]), "e1": mean(m[:, 2] / m[:, 1])}
            q["sdMf"] = np.sqrt(np.maximum(mean(m[:, 0] ** 2) - q["Mf"] ** 2, 0))
            q["sdMr"] = np.sqrt(np.maximum(mean(m[:, 1] ** 2) - q["Mr"] ** 2, 0))
            res[sg] = q
        o = out[g0:g0 + n]
        for j, nm in enumerate(NAMES[:8]):
            o[:, j] = res[0][nm]
        o[:, 8] = (res[1]["W"] - res[-1]["W"]) / (2 * H)
        o[:, 9] = (res[1]["M1"] - res[-1]["M1"]) / (2 * H)
        o[:, 10] = (res[1]["e1"] - res[-1]["e1"]) / (2 * H)
    return out, np.asarray(f["GALAXIES"].read(columns=["moments"], rows=np.arange(NG))["moments"], np.float64)


a, mg = per_galaxy(CO)
b, mg2 = per_galaxy(FI)
assert np.allclose(mg, mg2), "GALAXIES tables differ"
s0 = mg[:, 1] / mg[:, 0]
sel = (mg[:, 0] > FLUX[0]) & (mg[:, 0] < FLUX[1]) & np.isfinite(a).all(1) & np.isfinite(b).all(1)
print(f"{CO} vs {FI}: first {NG} galaxies, {sel.sum()} in Mf {FLUX}; fixed nominal Sigma_X; fine - coarse")
# relative to |coarse| for positive quantities; for zero-mean (M1, e1, dW/dg) relative to the population rms
scale = np.array([np.abs(a[sel, j]) if NAMES[j] in ("W", "Mf", "Mr", "s", "sdMf", "sdMr", "dM1/dg", "de1/dg")
                  else np.full(sel.sum(), np.sqrt((a[sel, j] ** 2).mean())) for j in range(len(NAMES))]).T
rel = (b[sel] - a[sel]) / scale
print(f"{'quantity':>8s} {'median':>10s} {'p1':>10s} {'p99':>10s} {'max|.|':>10s}   (per galaxy, relative)")
for j, nm in enumerate(NAMES):
    r = rel[:, j]
    print(f"{nm:>8s} {np.median(r):>+10.2e} {np.percentile(r, 1):>+10.2e} {np.percentile(r, 99):>+10.2e} {np.abs(r).max():>10.2e}")
b_ = np.digitize(s0[sel], EDGES) - 1
cols = ["W", "sdMf", "sdMr", "dM1/dg", "de1/dg"]
print(f"\npopulation band means, fine / coarse - 1 (bands in noiseless Mr/Mf)")
print(f"{'band':>9s} {'n':>7s} " + " ".join(f"{c:>10s}" for c in cols))
for i in range(len(EDGES) - 1):
    k = b_ == i
    if not k.any():
        continue
    print(f"{EDGES[i]:>3.1f}-{EDGES[i + 1]:<4.1f} {k.sum():>7d} " + " ".join(
        f"{b[sel][k, NAMES.index(c)].mean() / a[sel][k, NAMES.index(c)].mean() - 1:>+10.2e}" for c in cols))
