"""mx4 stage 1 (2026-11-08, FINAL_VALIDATION_RESULTS "mx4"; rule pre-agreed with the user before any result):
paired Delta m1 = mx4 (centroid --mixed-batch) - clfix4 on pop `fixed`, the same 4 template sets/seeds, bulk+shear stages
identical, ON THE SAME ROWS (finite in all 8 flows), same estimator as dev/final_analysis_clfix4_alpha.py (K-comb of the
per-galaxy PQR, mean selection terms, full90k = mean over the 16 selection seeds).
  sigma_Delta^2 = (paired row bootstrap of the K-comb difference, full90k sd0)^2 + (sd of the per-flow Deltas / sqrt 4)^2
  GO to stage 2 iff Delta - sigma_Delta >= +0.04e-3 (clfix4: m1(g->0) -0.531, sigma 0.253 -> pass needs |m1| <= 0.494).
Usage (Perlmutter, from ~/git_repos/bfd_cnf_cl): python dev/mx4_stage1.py > $SCRATCH/bfd_cnf_desv/mx4/stage1.log
"""
import os
import re
import sys

import numpy as np
import fitsio

sys.path.insert(0, ".")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import bias as B  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D = f"{S}/data"
SETS = ["bdg2w_s7", "bdg2w20_s8", "bdg2w21_s9", "bdg2w22_s10"]
MXFV, MXT = os.environ.get("MX4_FV", f"{S}/mx4"), os.environ.get("MX4_TAG", "bw32mx")   # self-test: clfix4's -> Delta = 0
BASE_FV, BASE_T = os.environ.get("BASE_FV", f"{S}/clfix4"), os.environ.get("BASE_TAG", "bw32cl")   # the "cl" arm: 2026-11-10 mx4af uses mx4
RUNS = {"cl": (BASE_FV, [f"{BASE_T}_{s}" for s in SETS]), "mx": (MXFV, [f"{MXT}_{s}" for s in SETS])}
POP, G, NBOOT, GO = "fixed", 0.02, 200, 0.04e-3
WIN = {"full90k": ((2.2, 3.5), (2200.0, 90000.0)), "sel20k": ((2.2, 3.5), (2200.0, 20000.0)),
       "cv6win": ((2.2, 3.2), (3000.0, 20000.0))}
SEEDS = {"full90k": range(16), "sel20k": [0], "cv6win": [0]}
B.WINDOW_TAPER, B.WINDOW_TAPER_M0, B.G_AXIS = (0.05, 150.0), None, 0
ARMS = ("plus", "minus")
f8 = lambda x: np.ascontiguousarray(np.asarray(x, np.float64))

# --- catalog / PQR / terms / solve: as dev/final_analysis_clfix4_alpha.py ---
files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{POP}"]
rows = {k: fitsio.read(f"{D}/{v}.fits", columns=["moments", "badcenter"]) for k, v in files.items()}
keep = np.ones(len(rows["plus"]), bool)
for v in rows.values():
    keep &= ~v["badcenter"].astype(bool)
npop = int(fitsio.read_header(f"{D}/{files['plus']}.fits", ext=1)["NPOP"])
cat = {k: f8(rows[k]["moments"]) for k in ARMS}
index = {r.tobytes(): i for i, r in enumerate(cat["plus"])}
nout = {w: tuple(npop - round(float(B.window_mask(cat[k][keep], *WIN[w]).sum())) for k in ARMS) for w in WIN}


def pqr(fv, flow):
    z = np.load(f"{fv}/runs/{flow}/{POP}/desv_tnc15c_bw32_1m.npz")
    idx = np.array([index[r.tobytes()] for r in f8(z["obs_plus"])])
    assert np.array_equal(f8(z["obs_minus"]), cat["minus"][idx])
    d = {f"{k}_{x}": f8(z[f"{k}_{x}"]) for k in ARMS for x in "qr"}
    d["w"] = f8(z["prefilter_w"])
    return idx, d


def terms(fv, flow, win, seed):
    log = open(f"{fv}/runs/{flow}/{POP}/solve_{win}_sd{seed}.log").read()
    z = np.load(re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", log).group(1))
    return float(z["ps"]), f8(z["qs"]), f8(z["rs"])


def finite(d):
    ok = np.ones(len(d["plus_q"]), bool)
    for k in ARMS:
        ok &= np.isfinite(d[f"{k}_q"]).all(1) & np.isfinite(d[f"{k}_r"]).reshape(len(ok), -1).all(1)
    return ok


def restrict(idx, d, take_rows):
    pos = {v: i for i, v in enumerate(idx)}
    take = np.array([pos[v] for v in take_rows])
    return {k: v[take] for k, v in d.items()}


combine = lambda ds: {k: np.mean([d[k] for d in ds], axis=0) for k in ds[0]}
mean_terms = lambda ts: (float(np.mean([t[0] for t in ts])), np.mean([t[1] for t in ts], 0), np.mean([t[2] for t in ts], 0))


def solve(d, sel, no, t):
    return B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], G, sel=sel, ns=tuple((n,) + tuple(t) for n in no))[0]


own = {(r, f): pqr(fv, f) for r, (fv, fl) in RUNS.items() for f in fl}
common = np.array(sorted(set.intersection(*(set(i[finite(d)]) for i, d in own.values()))))
per = {key: restrict(i, d, common) for key, (i, d) in own.items()}
del index
print(f"{POP}: {len(common)} rows finite in all 8 flows (of {[len(i) for i, _ in own.values()]})", flush=True)

m = {}   # (run, flow-or-'comb', win) -> m1 (mean over the window's selection seeds)
for w in WIN:
    sel = tuple(B.window_mask(cat[k][common], *WIN[w]) for k in ARMS)
    for r, (fv, fl) in RUNS.items():
        acc = {f: [] for f in fl + ["comb"]}
        for s in SEEDS[w]:
            ts = {f: terms(fv, f, w, s) for f in fl}
            for f in fl:
                acc[f].append(solve(per[(r, f)], sel, nout[w], ts[f]))
            acc["comb"].append(solve(combine([per[(r, f)] for f in fl]), sel, nout[w], mean_terms(list(ts.values()))))
        for f, v in acc.items():
            m[(r, f if f == "comb" else SETS[RUNS[r][1].index(f)], w)] = np.mean(v)

# paired row bootstrap of the K-comb difference, full90k sd0 (bias.bootstrap's arm resample, as the final analysis)
sel0 = tuple(B.window_mask(cat[k][common], *WIN["full90k"]) for k in ARMS)
cases = [(combine([per[(r, f)] for f in fl]), mean_terms([terms(fv, f, "full90k", 0) for f in fl])) for r, (fv, fl) in RUNS.items()]
w0, n = per[("cl", RUNS["cl"][1][0])]["w"], len(common)
rng, bt = np.random.default_rng(0), []
for _ in range(NBOOT):
    c = np.bincount(rng.choice(n, n), minlength=n).astype(np.float64)
    row = []
    for d, t in cases:
        selc = tuple(c * s for s in sel0)
        ns = tuple(((c * w0 * (1 - s)).sum(),) + tuple(t) for s in sel0)
        row.append(B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], G, sel=selc, ns=ns)[0])
    bt.append(row)
bt = np.array(bt)
e_boot = np.std(bt[:, 1] - bt[:, 0], ddof=1)

print("\ncorrected m1 at g1 = +-0.02, x1e-3 (full90k = mean over 16 selection seeds), same rows:")
for w in WIN:
    print(f"-- {w}\n{'':6s}" + "".join(f"{s:>13s}" for s in SETS) + f"{'K-comb':>10s}")
    for r in RUNS:
        print(f"{r:6s}" + "".join(f"{1e3 * m[(r, s, w)]:+13.3f}" for s in SETS) + f"{1e3 * m[(r, 'comb', w)]:+10.3f}")
    print(f"{'mx-cl':6s}" + "".join(f"{1e3 * (m[('mx', s, w)] - m[('cl', s, w)]):+13.3f}" for s in SETS)
          + f"{1e3 * (m[('mx', 'comb', w)] - m[('cl', 'comb', w)]):+10.3f}")
dflow = np.array([m[("mx", s, "full90k")] - m[("cl", s, "full90k")] for s in SETS])
delta = m[("mx", "comb", "full90k")] - m[("cl", "comb", "full90k")]
e_flow = dflow.std(ddof=1) / np.sqrt(len(SETS))
e = np.hypot(e_boot, e_flow)
print(f"\nflow-to-flow sd of m1 (full90k): clfix4 {1e3 * np.std([m[('cl', s, 'full90k')] for s in SETS], ddof=1):.3f}"
      f"  mx4 {1e3 * np.std([m[('mx', s, 'full90k')] for s in SETS], ddof=1):.3f}")
print(f"Delta (K-comb, full90k) = {1e3 * delta:+.3f} +/- {1e3 * e:.3f}e-3  (row bootstrap {1e3 * e_boot:.3f}, "
      f"per-flow sd/2 {1e3 * e_flow:.3f})")
print(f"RULE (pre-agreed): Delta - sigma = {1e3 * (delta - e):+.3f}e-3 vs +0.040 -> "
      f"{'GO to stage 2' if delta - e >= GO else 'STOP'}")
print("MX4 STAGE1 DONE")
