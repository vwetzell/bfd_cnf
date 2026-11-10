"""Paired PSF-leakage slope: the same catalog rows (seed 3: galaxies, pixel noise, size/noise conditions)
rendered under two per-galaxy PSF e distributions, e.g. the desv 1M (sd 0.008) and desv_psfy6 (real Y6
single-exposure sd ~0.045).  Shape noise cancels row by row in the change of each target's windowed score,
    d_i = w'_i q'_i - w_i q_i ,
which is regressed on the row's PSF e change, per arm:  sum_i x_i^T d_i = sum_i x_i^T (-rbar_i) x_i theta,
x_i = [I, de1_i I, de2_i I], rbar = (w r + w' r')/2.  Pairing the arms, (theta+ + theta-)/2 blocks 1, 2 are
alpha_jk = d c_j / d e_psf_k; block 0 is the intercept (the two runs' mean-PSF offset and selection-term
difference).  No selection correction on the response: alpha is low by R_unc/R_corr ~ 1%.  Paired row
bootstrap.  Rows a run did not integrate (pre-filter) carry w ~ 0 and enter as zeros.  numpy only.
Usage: python dev/psfe_paired_slope.py A.npz A_POP B.npz B_POP SIZE_LO SIZE_HI FLUX_LO FLUX_HI [TAPER_S TAPER_F]
"""
import sys
import numpy as np, fitsio
sys.path.insert(0, ".")
import bias as B

(pa, popa, pb, popb), w8 = sys.argv[1:5], sys.argv[5:9]
size, flux = tuple(map(float, w8[:2])), tuple(map(float, w8[2:]))
B.WINDOW_TAPER = tuple(map(float, sys.argv[9:11])) if len(sys.argv) > 10 else None
G, NBOOT = 0.02, 200
key = lambda x: np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()


def load(pqr, pop):
    path = f"../bfd_cnf_imsims/data/{B.CATALOGS[pop]['plus']}.fits"
    cat_m = np.asarray(fitsio.read(path, columns=["moments"])["moments"], np.float64)
    o = fitsio.read(path, ext="OBS", columns=["psf_e1", "psf_e2"])
    z = np.load(pqr)
    kc = key(cat_m); order = np.argsort(kc)
    row = order[np.searchsorted(kc[order], key(z["obs_plus"]))]
    assert np.array_equal(cat_m[row], z["obs_plus"]), f"{pqr}: rows not in {path}"
    finite, sane = B.sane_targets({k: (z[f"{k}_q"], z[f"{k}_r"]) for k in ("plus", "minus")})
    n = len(cat_m); out = {"e": np.stack([o["psf_e1"], o["psf_e2"]], 1).astype(np.float64)}
    for a in ("plus", "minus"):
        w = B.window_mask(z[f"obs_{a}"], size, flux).astype(np.float64) * (finite & sane)
        wq, wr = np.zeros((n, 2)), np.zeros((n, 2, 2))
        wq[row] = w[:, None] * np.nan_to_num(z[f"{a}_q"])
        wr[row] = w[:, None, None] * np.nan_to_num(z[f"{a}_r"])
        out[a] = (wq, wr)
    print(f"{pqr}: {len(row)} integrated rows of {n}, plus-arm window weight {w.sum():.0f} (minus arm)")
    return out


A, Bb = load(pa, popa), load(pb, popb)
de = Bb["e"] - A["e"]
x = np.concatenate([np.ones((len(de), 1)), de], 1)
per = {}
for a in ("plus", "minus"):
    d = Bb[a][0] - A[a][0]
    rbar = -0.5 * (Bb[a][1] + A[a][1])
    per[a] = (np.einsum("ia,ij->iaj", x, d).reshape(len(d), 6),
              np.einsum("ia,ib,ijk->iajbk", x, x, rbar).reshape(len(d), 36))


def solve(cnt=None):
    th = {a: np.linalg.solve((Ri.sum(0) if cnt is None else cnt @ Ri).reshape(6, 6),
                             Qi.sum(0) if cnt is None else cnt @ Qi) for a, (Qi, Ri) in per.items()}
    t = 0.5 * (th["plus"] + th["minus"])
    a = t[2:]                                     # a11, a21, a12, a22
    return np.concatenate([t, [(a[0] + a[3]) / 2, (a[2] - a[1]) / 2, (a[0] - a[3]) / 2]])


est = solve()
rng = np.random.default_rng(0)
n = len(x)
boot = np.array([solve(np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)) for _ in range(NBOOT)])
err = boot.std(0, ddof=1)
print(f"B - A: {pb} - {pa}; window size {size} flux {flux} taper {B.WINDOW_TAPER}; "
      f"de1 mean {de[:, 0].mean():+.4f} sd {de[:, 0].std():.4f}, de2 mean {de[:, 1].mean():+.4f} sd {de[:, 1].std():.4f}")
for k, v, s in zip(["dc1 (intercept)", "dc2 (intercept)", "dc1/de1", "dc2/de1", "dc1/de2", "dc2/de2",
                    "alpha", "rot", "aniso"], est, err):
    print(f"  {k:>16s} = {v:+.6f} +/- {s:.6f}   ({v / s:+.1f} sigma)")
