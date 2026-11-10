"""Mean shear vs per-galaxy PSF ellipticity from a saved (merged) PQR.  CPU, numpy only.

Per arm, one BFD solve with the shear linear in the target's own PSF e:
    g_i = t0 + e1_i t1 + e2_i t2        (each t a 2-vector),
i.e. sum_i w_i X_i^T (q_i + r_i X_i theta) = 0 with X_i = [I, e1_i I, e2_i I], plus bias.ghat's
non-selection term for the n_ns excluded targets (population-mean P_s, Q_s, R_s, weighted by the
catalog's E[x], E[x x^T], x = (1, e1, e2)).  Pairing the arms, (theta+ + theta-)/2 gives c and the
leakage matrix alpha_jk = d c_j / d e_psf_k; with alpha = 0 this is bias.py's corrected c exactly.
alpha = (a11 + a22)/2 is the leakage; rot = (a12 - a21)/2 and aniso = (a11 - a22)/2 should vanish by symmetry.
m1 here is at e_psf = 0 (intercept), not bias.py's -- quote m1 from the solve log.
Paired galaxy bootstrap (same resampled rows in both arms); selection-term MC error not in the bar.
Usage: python dev/psfe_slope_pqr.py PQR.npz SOLVE.log POP SIZE_LO SIZE_HI FLUX_LO FLUX_HI [TAPER_S TAPER_F]
"""
import re, sys
import numpy as np, fitsio
sys.path.insert(0, ".")
import bias as B

pqr, log, pop = sys.argv[1:4]
size, flux = tuple(map(float, sys.argv[4:6])), tuple(map(float, sys.argv[6:8]))
B.WINDOW_TAPER = tuple(map(float, sys.argv[8:10])) if len(sys.argv) > 9 else None
G, NBOOT = 0.02, 200

z = np.load(pqr)
path = f"../bfd_cnf_imsims/data/{B.CATALOGS[pop]['plus']}.fits"
cat_m = np.asarray(fitsio.read(path, columns=["moments"])["moments"], np.float64)
obs = fitsio.read(path, ext="OBS", columns=["psf_e1", "psf_e2"])
e_cat = np.stack([obs["psf_e1"], obs["psf_e2"]], 1).astype(np.float64)
key = lambda x: np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()
kc = key(cat_m); order = np.argsort(kc)
row = order[np.searchsorted(kc[order], key(z["obs_plus"]))]
assert np.array_equal(cat_m[row], z["obs_plus"]), "PQR rows not found in the catalog"
e = e_cat[row]

t = open(log).read()
num = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
ps = float(re.search(r"P_s = " + num, t)[1])
qs = np.array(re.search(r"Q_s = \(" + num + r", " + num, t).groups(), float)
rs = np.array(re.search(r"R_s = \[\[" + num + r", " + num + r"\], \[" + num + r", " + num, t).groups(), float).reshape(2, 2)
nns = dict(zip(("plus", "minus"), map(int, re.search(r"excluded \(drives the correction\): plus (\d+), minus (\d+)", t).groups())))

qr = {k: (z[f"{k}_q"], z[f"{k}_r"]) for k in ("plus", "minus")}
finite, sane = B.sane_targets(qr)
keep = finite & sane
x = np.concatenate([np.ones((len(e), 1)), e], 1)[keep]          # (n, 3)
# excluded targets: conditions are independent of the galaxies, so their x moments are the catalog's
xc = np.concatenate([np.ones((len(e_cat), 1)), e_cat], 1)
xbar, xx = xc.mean(0), xc.T @ xc / len(xc)
rns = np.outer(qs, qs) / (1 - ps) ** 2 + rs / (1 - ps)

per = {}
for a in ("plus", "minus"):
    w = B.window_mask(z[f"obs_{a}"], size, flux)[keep].astype(np.float64)
    q, r = qr[a][0][keep], qr[a][1][keep]
    # per-target contributions to the 6-vector and 6x6 normal matrix, flattened (a, j) -> 2a + j
    Qi = np.einsum("i,ia,ij->iaj", w, x, q).reshape(len(w), 6)
    Ri = np.einsum("i,ia,ib,ijk->iajbk", w, x, x, -r).reshape(len(w), 36)
    Q0 = -nns[a] * np.kron(xbar, qs / (1 - ps))
    R0 = nns[a] * np.kron(xx, rns)
    per[a] = (Qi, Ri, Q0, R0)


def solve(cnt=None):
    th = {}
    for a, (Qi, Ri, Q0, R0) in per.items():
        Q = Qi.sum(0) if cnt is None else cnt @ Qi
        R = Ri.sum(0) if cnt is None else cnt @ Ri
        th[a] = np.linalg.solve(R.reshape(6, 6) + R0, Q + Q0)
    c = 0.5 * (th["plus"] + th["minus"])          # shear cancels in the pair
    m1 = (th["plus"][0] - th["minus"][0]) / (2 * G) - 1
    a = c[2:]                                     # a11, a21, a12, a22
    # isotropic leakage (a11 + a22)/2 and its rotated / spin-0-violating parts
    return np.concatenate([[m1], c, [(a[0] + a[3]) / 2, (a[2] - a[1]) / 2, (a[0] - a[3]) / 2]])


est = solve()
rng = np.random.default_rng(0)
n = len(x)
boot = np.array([solve(np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)) for _ in range(NBOOT)])
err = boot.std(0, ddof=1)
names = ["m1", "c1", "c2", "dc1/de1", "dc2/de1", "dc1/de2", "dc2/de2", "alpha", "rot", "aniso"]
print(f"{pqr}  window size {size} flux {flux}  taper {B.WINDOW_TAPER}  {int(keep.sum())} targets, "
      f"psf e1 mean {e[keep, 0].mean():+.4f} sd {e[keep, 0].std():.4f}, e2 mean {e[keep, 1].mean():+.4f} sd {e[keep, 1].std():.4f}")
for k, v, s in zip(names, est, err):
    print(f"  {k:>8s} = {v:+.5f} +/- {s:.5f}   ({v / s:+.1f} sigma)")
