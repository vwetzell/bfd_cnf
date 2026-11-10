"""What is the centroid stage's g_resp label noise made of? (2026-10-30, scatter search)
Per galaxy at the base Sigma_X (GALAXIES cov_odd[0]), the label is the lensed copy-mean response
  R_c = (copy mean(+H) - copy mean(-H)) / 2H        (centroid.weighted_copy_mean(lens=True), H = 0.02)
and the template's OWN analytic response is D = GALAXIES dm_dg[:, 0] (g1).  Reports, per moment and for e1 = M1/Mr:
  - total label variance; variance left after a smooth fit in the template's moments (the regression's noise);
  - same for R_c - D (the template's own response as a control variate) and R_c - beta D (best scalar beta);
  - the copy-MC part (even/odd copy halves).
CPU numpy only.  Usage: python dev/label_noise.py [COPIES] [N_ROWS]
"""
import sys

import fitsio
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "../bfd_cnf_imsims")
import centroid as CM  # noqa: E402

COP = sys.argv[1] if len(sys.argv) > 1 else "../bfd_cnf_imsims/data/copies_bulgedisc_g2_bdg2w_tn15c.fits"
NROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 16_000_000
H = 0.02
f = fitsio.FITS(COP)
cp = f["COPIES"].read(rows=np.arange(NROWS))
cp = cp[cp["gal"] != cp["gal"][-1]]
ng = int(cp["gal"].max()) + 1
gal = f["GALAXIES"].read(rows=np.arange(ng))
sx = np.asarray(gal["cov_odd"][0], np.float64)


def resp(c):
    mp, kp = CM.weighted_copy_mean(c, gal, sx, g=(H, 0.0), lens=True, chunk_size=None)
    mm, km = CM.weighted_copy_mean(c, gal, sx, g=(-H, 0.0), lens=True, chunk_size=None)
    assert np.array_equal(kp, km)
    out = np.full((ng, 6), np.nan)
    out[kp, :5] = (mp - mm) / (2 * H)
    out[kp, 5] = (mp[:, 2] / mp[:, 1] - mm[:, 2] / mm[:, 1]) / (2 * H)
    return out


Rc = resp(cp)
# copy-MC noise: even / odd copies of each galaxy
rank = np.arange(len(cp)) - np.searchsorted(cp["gal"], cp["gal"])
Ra, Rb = resp(cp[rank % 2 == 0]), resp(cp[rank % 2 == 1])
m0 = np.asarray(gal["moments"], np.float64)
D5 = np.asarray(gal["dm_dg"][:, 0], np.float64)
mpt, mmt = m0 + H * D5, m0 - H * D5
D = np.concatenate([D5, ((mpt[:, 2] / mpt[:, 1] - mmt[:, 2] / mmt[:, 1]) / (2 * H))[:, None]], 1)
ok = np.all(np.isfinite(Rc), 1) & np.all(np.isfinite(Ra), 1) & np.all(np.isfinite(Rb), 1) \
    & (m0[:, 0] >= 1200) & (m0[:, 1] / m0[:, 0] >= 1.5)
print(f"{ng} galaxies, {ok.sum()} used (above the template cut), base Sigma_X {np.round(sx, 2)}")

# smooth features of the template's moments: cubic polynomial in standardized (log Mf, Mr/Mf, e1, e2, Mc/Mr)
F = np.stack([np.log(m0[:, 0]), m0[:, 1] / m0[:, 0], m0[:, 2] / m0[:, 1], m0[:, 3] / m0[:, 1], m0[:, 4] / m0[:, 1]], 1)[ok]
F = (F - F.mean(0)) / F.std(0)
cols = [np.ones(len(F))]
for i in range(5):
    cols.append(F[:, i])
    for j in range(i, 5):
        cols.append(F[:, i] * F[:, j])
        for k in range(j, 5):
            cols.append(F[:, i] * F[:, j] * F[:, k])
X = np.stack(cols, 1)


def resid_var(y):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return np.var(y - X @ beta)


names = ("Mf", "Mr", "M1", "M2", "Mc", "e1")
print(f"{'':3s} {'Var R_c':>10s} {'|z resid':>10s} {'R_c-D resid':>12s} {'best beta':>9s} {'R_c-bD resid':>12s} "
      f"{'copy-MC':>10s}   (ratios to R_c's |z residual)")
for a, nm in enumerate(names):
    y, d = Rc[ok, a], D[ok, a]
    v0, v1 = np.var(y), resid_var(y)
    v2 = resid_var(y - d)
    # best beta on the z-residuals
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    rd = d - X @ np.linalg.lstsq(X, d, rcond=None)[0]
    b = np.dot(ry, rd) / np.dot(rd, rd)
    v3 = resid_var(y - b * d)
    vmc = np.var(Ra[ok, a] - Rb[ok, a]) / 4
    print(f"{nm:3s} {v0:10.3e} {v1:10.3e} {v2 / v1:12.4f} {b:9.4f} {v3 / v1:12.4f} {vmc / v1:10.4f}")
print("LABEL NOISE DONE")
