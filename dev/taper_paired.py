"""Paired comparison of two window-smoothing prescriptions on ONE saved per-target PQR (2026-10-15):
current (--window-taper 0.05 150) vs flux-scaled (--window-taper 0.0609 150 --window-taper-m0 10000: size
tau = 0.0609 sqrt(max(1 - (1e4/Mf)^2, 0)), hard low-flux edge).  Same targets, same selection seeds, so the
bootstrap runs over the SAME rows for both and the per-seed differences share the selection draws.
N_ns = NPOP_slice - sum w, badcenter rows dropped (as psfe_desv_paired.py).  Pure numpy: safe beside a GPU job.
Usage: python dev/taper_paired.py  (reads logs/desv/bias_x6rA{,_full90k_sd1-3}.log and bias_x6rA_tscaled_sd0-3.log)
"""
import re
import numpy as np, fitsio
from scipy.stats import norm

D, N, G, TAG = "../bfd_cnf_imsims/data/", 300000, 0.02, "1m_desv"
SIZE, FLUX = (2.2, 3.5), (2200.0, 90000.0)
LOGS = {"current": ["logs/desv/bias_x6rA.log"] + [f"logs/desv/bias_x6rA_full90k_sd{s}.log" for s in (1, 2, 3)],
        "scaled": [f"logs/desv/bias_x6rA_tscaled_sd{s}.log" for s in range(4)]}


def w_current(m, ts=0.05, tf=150.0):
    r = m[:, 1] / m[:, 0]
    return ((norm.cdf((r - SIZE[0]) / ts) - norm.cdf((r - SIZE[1]) / ts))
            * (norm.cdf((m[:, 0] - FLUX[0]) / tf) - norm.cdf((m[:, 0] - FLUX[1]) / tf)))


def w_scaled(m, ts=0.0609, tf=150.0, m0=1e4):
    r, mf = m[:, 1] / m[:, 0], m[:, 0]
    tau = ts * np.sqrt(np.maximum(1 - (m0 / mf) ** 2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = lambda d: np.where(tau > 0, norm.cdf(d / tau), (d > 0).astype(float))
        return (ramp(r - SIZE[0]) - ramp(r - SIZE[1])) * ((mf > FLUX[0]) - norm.cdf((mf - FLUX[1]) / tf))


def terms(log):
    t, num = open(log).read(), r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
    ps = float(re.search(r"P_s = " + num, t).group(1))
    qs = np.array(re.search(r"Q_s = \(" + num + r", " + num, t).groups(), float)
    rs = np.array(re.search(r"R_s = \[\[" + num + r", " + num + r"\], \[" + num + r", " + num, t).groups(),
                  float).reshape(2, 2)
    m1 = float(re.search(r"windowed, corrected:\s+m1 = " + num, t).group(1))
    return ps, qs, rs, m1


cat = {a: fitsio.read(D + f"targets_bdg2_{a}_{TAG}.fits", columns=["moments", "badcenter"], rows=range(N))
       for a in ("g1p02", "g1m02", "g0")}
hdr = fitsio.read_header(D + f"targets_bdg2_g1p02_{TAG}.fits", ext=1)
npop = round(hdr["NPOP"] * N / hdr["NAXIS2"])
d = np.load("pqr/desv_tnc15c_x6rA.npz")
where = {r.tobytes(): i for i, r in enumerate(cat["g1p02"]["moments"].astype("<f8"))}
row = np.array([where[r.astype("<f8").tobytes()] for r in d["obs_plus"]])
full = {}
for arm in ("plus", "minus"):
    for k in ("q", "r"):
        a = np.zeros((N,) + d[f"{arm}_{k}"].shape[1:]); a[row] = d[f"{arm}_{k}"]; full[f"{arm}_{k}"] = a
keep = (~np.any([cat[a]["badcenter"].astype(bool) for a in cat], axis=0)).astype(float)
mom = {"plus": cat["g1p02"]["moments"].astype(np.float64), "minus": cat["g1m02"]["moments"].astype(np.float64)}
W = {"current": {k: w_current(v) for k, v in mom.items()}, "scaled": {k: w_scaled(v) for k, v in mom.items()}}
have = np.zeros(N, bool); have[row] = True
for p in W:
    lost = sum((W[p][k] * keep * ~have).sum() for k in W[p])
    print(f"{p:8s}: sum w (plus) {(W[p]['plus'] * keep).sum():.1f}  in-window weight NOT integrated {lost:.2f}")
ST = {p: [terms(l) for l in LOGS[p]] for p in LOGS}


def est(p, st, i):
    ps, qs, rs, _ = st
    g = {}
    for arm in ("plus", "minus"):
        w = W[p][arm][i] * keep[i]
        nns = npop - w.sum() * N / len(i)
        Q = (full[f"{arm}_q"][i] * w[:, None]).sum(0) * N / len(i) - nns * qs / (1 - ps)
        R = (-(full[f"{arm}_r"][i] * w[:, None, None]).sum(0) * N / len(i)
             + nns * (np.outer(qs, qs) / (1 - ps) ** 2 + rs / (1 - ps)))
        g[arm] = np.linalg.solve(R, Q)
    return (g["plus"][0] - g["minus"][0]) / (2 * G) - 1


idx = np.arange(N)
pt = {p: np.array([est(p, st, idx) for st in ST[p]]) for p in ST}
for p in ST:
    print(f"{p:8s}: m1 per seed (re-solve here) " + " ".join(f"{v:+.5f}" for v in pt[p])
          + "   (bias.py log) " + " ".join(f"{st[3]:+.5f}" for st in ST[p])
          + "   P_s " + " ".join(f"{st[0]:.4f}" for st in ST[p]))
rng = np.random.default_rng(0)
boot = np.array([[[est(p, st, i) for st in ST[p]] for p in ST] for i in (rng.choice(idx, N) for _ in range(200))])
mean = boot.mean(2)                                      # (boot, prescription): seed-mean m1
for j, p in enumerate(ST):
    sel = pt[p].std(ddof=1) / 2
    print(f"{p:8s}: m1 = {pt[p].mean():+.5f} +/- {mean[:, j].std():.5f} (targets) +/- {sel:.5f} (selection MC, 4 seeds)")
dd = pt["scaled"] - pt["current"]
print(f"scaled - current: dm1 = {dd.mean():+.5f} +/- {(mean[:, 1] - mean[:, 0]).std():.5f} (targets, paired) "
      f"+/- {dd.std(ddof=1) / 2:.5f} (selection MC, paired seeds);  per seed " + " ".join(f"{v:+.5f}" for v in dd))
print(f"target-error ratio scaled/current: {mean[:, 1].std() / mean[:, 0].std():.3f}")
