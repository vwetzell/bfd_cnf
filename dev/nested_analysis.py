"""Nested seed experiment (2026-10-28): seed vs template-set variance of corrected m1 and P_s.  CPU.

Flows on the same galaxies (realisations `fixed` and `fixeds4`, full90k, 16 selection seeds), grouped by template set:
  bdg2w    wgd_s6 (old code, same recipe) and flow 1 (s7)       bdg2w20  flow 2 (s8), s11, s12
  bdg2w21  flow 3 (s9)                                          bdg2w22  flow 4 (s10), s13 [, s14 if solved]
Per flow: m1 (mean over 16 seeds and the 2 realisations), P_s (16-seed mean), and its offset from the all-flow mean
split into the selection-term piece and the targets' piece (first order, as dev/flow_diff_maps.py; exact on the
final run).  Paired errors: one shared resample over the common rows.  Variance components (one-way random effects):
  sigma_seed^2 = pooled within-set variance;  sigma_set^2 = var(set means) - sigma_seed^2 <1/n_set>.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/nested_analysis.py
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
NBOOT = 200
f8 = lambda x: np.ascontiguousarray(np.asarray(x, np.float64))


def rundir(flow, pop):
    if flow == "bw32wgd_s6":
        return f"{S}/full1m_{pop}_bw32wgd_s6_d12"
    for base in (f"{FV}/runs", f"{FV}/nested/runs"):
        if os.path.isdir(f"{base}/{flow}/{pop}"):
            return f"{base}/{flow}/{pop}"
    return None


FLOWS = {"bdg2w": ["bw32wgd_s6", "bw32wgd_bdg2w_s7"],
         "bdg2w20": ["bw32wgd_bdg2w20_s8", "bw32wgd_bdg2w20_s11", "bw32wgd_bdg2w20_s12"],
         "bdg2w21": ["bw32wgd_bdg2w21_s9"],
         "bdg2w22": ["bw32wgd_bdg2w22_s10", "bw32wgd_bdg2w22_s13", "bw32wgd_bdg2w22_s14"]}
if os.environ.get("NESTED_SETS"):   # e.g. "bdg2w20=bw32wgd_bdg2w20_s8,bw32wgd_bdg2w20_s11;bdg2w20m=bw32wgdm_bdg2w20_s8,..."
    FLOWS = {k: v.split(",") for k, v in (x.split("=") for x in os.environ["NESTED_SETS"].split(";"))}
FLOWS = {t: [f for f in fs if all(rundir(f, p) and os.path.exists(f"{rundir(f, p)}/desv_tnc15c_bw32_1m.npz")
                                  for p in POPS)] for t, fs in FLOWS.items()}
ALL = [f for fs in FLOWS.values() for f in fs]
num = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"


def terms_and_m(flow, pop):
    """Per selection seed: (P_s, Q_s, R_s) -- from the sel-cache file when the log names one, else the printed values
    (old wgd runs) -- and the logged corrected m1."""
    out = []
    for log in sorted(glob.glob(f"{rundir(flow, pop)}/solve_full90k_sd*.log")):
        t = open(log).read()
        m1 = float(re.search(r"windowed, corrected:\s+m1 = " + num, t).group(1))
        c = re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", t)
        if c:
            z = np.load(c.group(1))
            out.append(((float(z["ps"]), f8(z["qs"]), f8(z["rs"])), m1))
        else:
            ps = float(re.search(r"P_s = " + num, t).group(1))
            qs = np.array(re.search(r"Q_s = \(" + num + r", " + num, t).groups(), float)
            rs = np.array(re.search(r"R_s = \[\[" + num + r", " + num + r"\], \[" + num + r", " + num, t).groups(),
                          float).reshape(2, 2)
            out.append(((ps, qs, rs), m1))
    return out


def sel_pieces(t):
    ps, qs, rs = t
    return qs / (1 - ps), np.outer(qs, qs) / (1 - ps) ** 2 + rs / (1 - ps)


res = {f: {"m": [], "ps": [], "sel": [], "tgt": []} for f in ALL}
pair_reps = {}
for pop in POPS:
    files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{pop}"]
    keep = np.ones(1000000, bool)
    for v in files.values():
        keep &= ~fitsio.read(f"{D}/{v}.fits", columns=["badcenter"])["badcenter"].astype(bool)
    npop = fitsio.read_header(f"{D}/{files['plus']}.fits", ext=1)["NPOP"]
    nout = {k: npop - round(float(B.window_mask(f8(fitsio.read(f"{D}/{files[k]}.fits", columns=["moments"])["moments"])[keep],
                                                SIZE, FLUX).sum())) for k in ARMS}
    zs = {f: np.load(f"{rundir(f, pop)}/desv_tnc15c_bw32_1m.npz") for f in ALL}
    key = lambda z: [r.tobytes() for r in f8(z["obs_plus"])]
    keys = {f: key(z) for f, z in zs.items()}
    common = sorted(set.intersection(*(set(k) for k in keys.values())))
    d = {}
    for f, z in zs.items():
        pos = {k: i for i, k in enumerate(keys[f])}
        take = np.array([pos[k] for k in common])
        d[f] = {n: f8(z[n])[take] for n in ("plus_q", "plus_r", "minus_q", "minus_r", "obs_plus", "obs_minus", "prefilter_w")}
    w = {k: B.window_mask(d[ALL[0]][f"obs_{k}"], SIZE, FLUX) for k in ARMS}
    TM = {f: terms_and_m(f, pop) for f in ALL}
    T = {f: tuple(np.mean([t[0][j] for t in TM[f]], 0) for j in range(3)) for f in ALL}   # seed-mean terms
    mean = {n: np.mean([d[f][n] for f in ALL], 0) for n in ("plus_q", "plus_r", "minus_q", "minus_r")}
    tm = tuple(np.mean([T[f][j] for f in ALL], 0) for j in range(3))
    a_q, a_r = sel_pieces(tm)
    Rt, gh = {}, {}
    for k in ARMS:
        Rt[k] = -np.tensordot(w[k], mean[f"{k}_r"], 1) + nout[k] * a_r
        gh[k] = np.linalg.solve(Rt[k], w[k] @ mean[f"{k}_q"] - nout[k] * a_q)
    for f in ALL:
        res[f]["m"].append(np.mean([m for _, m in TM[f]]))
        res[f]["ps"].append(T[f][0])
        tg, sl = {}, {}
        for k in ARMS:
            dq, dr = d[f][f"{k}_q"] - mean[f"{k}_q"], d[f][f"{k}_r"] - mean[f"{k}_r"]
            tg[k] = np.linalg.solve(Rt[k], w[k] @ dq + np.einsum("n,nab,b->a", w[k], dr, gh[k]))
            fq, fr = sel_pieces(T[f])
            sl[k] = np.linalg.solve(Rt[k], -nout[k] * (fq - a_q) - nout[k] * (fr - a_r) @ gh[k])
        res[f]["tgt"].append((tg["plus"][0] - tg["minus"][0]) / (2 * G))
        res[f]["sel"].append((sl["plus"][0] - sl["minus"][0]) / (2 * G))
    # paired bootstrap of every flow on one resample (seed-mean selection terms)
    n, rng, reps = len(common), np.random.default_rng(0), []
    wt = d[ALL[0]]["prefilter_w"]
    for _ in range(NBOOT):
        c = np.bincount(rng.choice(n, n), minlength=n).astype(np.float64)
        row = []
        for f in ALL:
            ns = tuple(((c * wt * (1 - w[k])).sum(),) + tuple(T[f]) for k in ARMS)
            row.append(B.bias(d[f]["plus_q"], d[f]["plus_r"], d[f]["minus_q"], d[f]["minus_r"], G,
                              sel=tuple(c * w[k] for k in ARMS), ns=ns)[0])
        reps.append(row)
    pair_reps[pop] = np.array(reps)
    print(f"{pop}: {n} common rows over {len(ALL)} flows", flush=True)

print("\nper flow (x1e-3; m1 = 16-seed mean, mean of the 2 realisations; offsets from the all-flow mean):")
print(f"{'set':8s} {'flow':22s} {'m1':>8s} {'P_s':>9s} {'sel':>7s} {'tgt':>7s}")
for t, fs in FLOWS.items():
    for f in fs:
        r = res[f]
        print(f"{t:8s} {f:22s} {1e3 * np.mean(r['m']):+8.3f} {np.mean(r['ps']):9.5f} {1e3 * np.mean(r['sel']):+7.3f} "
              f"{1e3 * np.mean(r['tgt']):+7.3f}")

def components(q, label):
    v = {f: np.mean(res[f][q]) * (1e3 if q != "ps" else 1e3) for f in ALL}
    within = [(v[f] - np.mean([v[g] for g in fs])) ** 2 for fs in FLOWS.values() if len(fs) > 1 for f in fs]
    dof = sum(len(fs) - 1 for fs in FLOWS.values() if len(fs) > 1)
    s2_seed = np.sum(within) / dof
    means = [np.mean([v[f] for f in fs]) for fs in FLOWS.values()]
    inv_n = np.mean([1 / len(fs) for fs in FLOWS.values()])
    s2_set = np.var(means, ddof=1) - s2_seed * inv_n
    print(f"{label}: sigma_seed {np.sqrt(s2_seed):.3f} ({dof} dof)   sd(set means) {np.std(means, ddof=1):.3f}   "
          f"sigma_set {np.sqrt(max(s2_set, 0)):.3f}{'' if s2_set >= 0 else ' (estimate < 0 -> 0)'}   (x1e-3)")

print("\nvariance components (x1e-3):")
components("m", "m1          ")
components("ps", "P_s         ")
components("sel", "m1 selection")
components("tgt", "m1 targets  ")

print("\npaired differences within each template set (x1e-3, mean of the 2 realisations; paired target-noise error):")
idx = {f: i for i, f in enumerate(ALL)}
for t, fs in FLOWS.items():
    for i in range(len(fs)):
        for j in range(i + 1, len(fs)):
            dm = np.mean(res[fs[j]]["m"]) - np.mean(res[fs[i]]["m"])
            e = np.sqrt(np.sum([np.var(pair_reps[p][:, idx[fs[j]]] - pair_reps[p][:, idx[fs[i]]]) for p in POPS])) / len(POPS)
            print(f"  {t:8s} {fs[j]} - {fs[i]}: {1e3 * dm:+.3f} +/- {1e3 * e:.3f}   "
                  f"(per realisation {', '.join(f'{1e3 * (res[fs[j]]['m'][k] - res[fs[i]]['m'][k]):+.3f}' for k in range(len(POPS)))})")
print("\nNESTED ANALYSIS DONE")
