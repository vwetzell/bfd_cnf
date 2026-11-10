"""PSF ellipticity / size spread on real DES Y6 data, from the reserve-star HSM catalog the BFD_Y6KP_TESTS
PSF-contamination tests read (newest bfd_resstar_piff_with_weights_*.fits, weight stargal_weights > 0).
One row per star per exposure; G*_DATA is HSM on the star, G*_MODEL on the Piff model -- reduced shear g,
so the sims' psf_e (galsim distortion) is e = 2g / (1 + |g|^2) ~ 2g.  Weighted mean / sd per band and
pooled, plus a robust sd (1.4826 MAD) on a random 2M-row subsample.  Streams 5M-row chunks; numpy only.
Usage (Perlmutter): python dev/nersc/resstar_psf_spread.py [CATALOG]"""
import glob, os, sys
import numpy as np, fitsio

path = sys.argv[1] if len(sys.argv) > 1 else max(
    glob.glob("/pscratch/sd/v/vwetzell/BFD_Y6KP_RESSTAR/bfd_resstar_piff_with_weights_*.fits"), key=os.path.getmtime)
COLS = ["BAND", "G1_DATA", "G2_DATA", "G1_MODEL", "G2_MODEL", "T_DATA", "T_MODEL", "stargal_weights"]
Q = ["g1_data", "g2_data", "g1_model", "g2_model", "e1_model", "e2_model", "e1_data", "e2_data", "dT/T_data", "g1_resid", "g2_resid"]
F = fitsio.FITS(path)[1]
n, CH = F.get_nrows(), 5_000_000
rng = np.random.default_rng(0)
acc, sub = {}, []


def quantities(r):
    g = lambda k: np.asarray(r[k], np.float64)
    out = {}
    for s in ("data", "model"):
        g1, g2 = g(f"G1_{s.upper()}"), g(f"G2_{s.upper()}")
        d = 1 + g1 ** 2 + g2 ** 2
        out[f"g1_{s}"], out[f"g2_{s}"], out[f"e1_{s}"], out[f"e2_{s}"] = g1, g2, 2 * g1 / d, 2 * g2 / d
    out["dT/T_data"] = g("T_DATA")                       # normalised by its mean at the end
    out["g1_resid"], out["g2_resid"] = out["g1_data"] - out["g1_model"], out["g2_data"] - out["g2_model"]
    return out


for i0 in range(0, n, CH):
    r = F.read(rows=np.arange(i0, min(i0 + CH, n)), columns=COLS)
    r = r[(r["stargal_weights"] > 0) & np.isfinite(r["G1_DATA"]) & np.isfinite(r["G1_MODEL"]) & (r["T_DATA"] > 0)]
    w = np.asarray(r["stargal_weights"], np.float64)
    qs = quantities(r)
    bands = np.char.strip(np.asarray(r["BAND"]).astype(str))
    for b in ["all"] + sorted(set(bands)):
        s = slice(None) if b == "all" else bands == b
        a = acc.setdefault(b, {"n": 0, "w": 0.0, **{k: np.zeros(2) for k in Q}})
        a["n"] += int(np.size(w[s])); a["w"] += w[s].sum()
        for k in Q:
            a[k] += [(w[s] * qs[k][s]).sum(), (w[s] * qs[k][s] ** 2).sum()]
    take = rng.random(len(w)) < 2e6 / n
    sub.append({k: qs[k][take] for k in Q} | {"w": w[take]})
    print(f"  {min(i0 + CH, n)}/{n} rows", file=sys.stderr, flush=True)

print(f"{path}: {n} star-exposure rows")
sub = {k: np.concatenate([s[k] for s in sub]) for k in sub[0]}
for b, a in acc.items():
    print(f"== band {b}: {a['n']} rows with stargal_weights > 0")
    for k in Q:
        m = a[k][0] / a["w"]; sd = np.sqrt(a[k][1] / a["w"] - m ** 2)
        if k == "dT/T_data":
            print(f"  {'T_data':>10s}: mean {m:.4f}   sd/mean {sd / m:.4f}   (sd(sigma)/sigma ~ {sd / m / 2:.4f})")
            continue
        line = f"  {k:>10s}: mean {m:+.5f}   sd {sd:.5f}"
        if b == "all":
            x = sub[k]
            line += f"   median {np.median(x):+.5f}   robust sd {1.4826 * np.median(np.abs(x - np.median(x))):.5f}"
        print(line)
