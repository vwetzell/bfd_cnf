"""Which target rows dominate the paired bootstrap error of a seed difference (2026-10-29).  CPU.

FINAL_VALIDATION_RESULTS.md 5.7: the same s11 - s8 pair's paired error is 0.64/0.60e-3 over the rows common to 4 flows
and 0.20/0.19e-3 over the rows common to 5, and only 3-7 rows differ.  Per realisation: the rows common to the 4
bdg2w20 s8/s11 flows (original + MDD) but missing from at least one of the other MDD runs (s12, s10, s13); for each,
which runs lack it, its moments and its first-order contribution c_i to each s11 - s8 difference (dev/concentration.py's
formula, reference = the pair mean).  Bootstrap variance of a difference ~ sum c_i^2 (first order), so each row's
share of sum c^2 says how much of the paired error it carries; the top 10 rows by c^2 are listed too.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/boot_rows.py
"""
import glob
import os
import re
import sys

import numpy as np
import fitsio

sys.path.insert(0, ".")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import bias as B  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D, FV = f"{S}/data", f"{S}/final"
POPS = ["fixed", "fixeds4"]
SIZE, FLUX, G = (2.2, 3.5), (2200.0, 90000.0), 0.02
B.WINDOW_TAPER, B.WINDOW_TAPER_M0, B.G_AXIS = (0.05, 150.0), None, 0
ARMS = ("plus", "minus")
PAIRS = [("bw32wgd_bdg2w20_s8", "bw32wgd_bdg2w20_s11"), ("bw32wgdm_bdg2w20_s8", "bw32wgdm_bdg2w20_s11")]
OTHER = ["bw32wgdm_bdg2w20_s12", "bw32wgdm_bdg2w22_s10", "bw32wgdm_bdg2w22_s13"]
f8 = lambda x: np.ascontiguousarray(np.asarray(x, np.float64))


def rundir(flow, pop):
    for base in (f"{FV}/runs", f"{FV}/nested/runs"):
        if os.path.isdir(f"{base}/{flow}/{pop}"):
            return f"{base}/{flow}/{pop}"


def seed_mean_terms(flow, pop):
    ts = []
    for log in sorted(glob.glob(f"{rundir(flow, pop)}/solve_full90k_sd*.log")):
        z = np.load(re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", open(log).read()).group(1))
        ts.append((float(z["ps"]), f8(z["qs"]), f8(z["rs"])))
    return tuple(np.mean([t[j] for t in ts], 0) for j in range(3))


for pop in POPS:
    files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{pop}"]
    keep = np.ones(1000000, bool)
    for v in files.values():
        keep &= ~fitsio.read(f"{D}/{v}.fits", columns=["badcenter"])["badcenter"].astype(bool)
    npop = fitsio.read_header(f"{D}/{files['plus']}.fits", ext=1)["NPOP"]
    nout = {k: npop - round(float(B.window_mask(f8(fitsio.read(f"{D}/{files[k]}.fits", columns=["moments"])["moments"])[keep],
                                                SIZE, FLUX).sum())) for k in ARMS}
    four = [f for p in PAIRS for f in p]
    zs = {f: np.load(f"{rundir(f, pop)}/desv_tnc15c_bw32_1m.npz") for f in four + OTHER}
    keys = {f: [r.tobytes() for r in f8(z["obs_plus"])] for f, z in zs.items()}
    common = sorted(set.intersection(*(set(keys[f]) for f in four)))
    have = {f: set(keys[f]) for f in OTHER}
    dropped = [k for k in common if not all(k in have[f] for f in OTHER)]
    d = {}
    for f in four:
        pos = {k: i for i, k in enumerate(keys[f])}
        take = np.array([pos[k] for k in common])
        d[f] = {n: f8(zs[f][n])[take] for n in ("plus_q", "plus_r", "minus_q", "minus_r", "moments", "obs_plus", "obs_minus")}
    w = {k: B.window_mask(d[four[0]][f"obs_{k}"], SIZE, FLUX) for k in ARMS}
    idx = {k: i for i, k in enumerate(common)}
    di = np.array([idx[k] for k in dropped], int)
    print(f"\n=== {pop}: {len(common)} rows common to the 4 s8/s11 flows, {len(dropped)} missing from another MDD run")
    m = d[four[0]]["moments"]
    for k, i in zip(dropped, di):
        lack = [f.split("_", 1)[1] for f in OTHER if k not in have[f]]
        print(f"  row {i}: Mf {m[i, 0]:.0f}  Mr/Mf {m[i, 1] / m[i, 0]:.3f}  |e| {np.hypot(m[i, 2], m[i, 3]) / m[i, 1]:.3f}  "
              f"in window (+,-) {w['plus'][i]:.2f},{w['minus'][i]:.2f}  missing from {lack}")
    for fa, fb in PAIRS:
        tm = tuple(0.5 * (a + b) for a, b in zip(seed_mean_terms(fa, pop), seed_mean_terms(fb, pop)))
        ps, qs, rs = tm
        a_q, a_r = qs / (1 - ps), np.outer(qs, qs) / (1 - ps) ** 2 + rs / (1 - ps)
        c = 0.0
        for k in ARMS:
            mq, mr = (0.5 * (d[fa][f"{k}_{n}"] + d[fb][f"{k}_{n}"]) for n in ("q", "r"))
            Rt = -np.tensordot(w[k], mr, 1) + nout[k] * a_r
            gh = np.linalg.solve(Rt, w[k] @ mq - nout[k] * a_q)
            dq, dr = d[fb][f"{k}_q"] - d[fa][f"{k}_q"], d[fb][f"{k}_r"] - d[fa][f"{k}_r"]
            per = w[k][:, None] * (dq + np.einsum("nab,b->na", dr, gh))
            c = c + (1 if k == "plus" else -1) * np.linalg.solve(Rt, per.T)[0]
        c = c / (2 * G)
        c2 = c ** 2
        print(f"  {fb.split('_')[0]} s11 - s8: sum c {1e3 * c.sum():+.3f}e-3   sqrt(sum c^2) {1e3 * np.sqrt(c2.sum()):.3f}e-3   "
              f"without the dropped rows {1e3 * np.sqrt(np.delete(c2, di).sum()):.3f}e-3   dropped rows' share of sum c^2 "
              f"{c2[di].sum() / c2.sum():.3f}   their c (e-3) {np.round(1e3 * c[di], 3).tolist()}")
        top = np.argsort(c2)[::-1][:10]
        print("    top 10 rows by c^2 (row, c e-3, share, Mf, Mr/Mf, |e|, dropped?): " + "; ".join(
            f"{i} {1e3 * c[i]:+.3f} {c2[i] / c2.sum():.3f} {m[i, 0]:.0f} {m[i, 1] / m[i, 0]:.2f} "
            f"{np.hypot(m[i, 2], m[i, 3]) / m[i, 1]:.2f} {'Y' if i in set(di.tolist()) else 'n'}" for i in top))
print("\nBOOT ROWS DONE")
