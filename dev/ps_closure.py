"""P_s closure for the final-validation flows (2026-10-28).  CPU.

Each flow's selection probability P_s (prior draws through the tapered window, under the targets' noise; read from the
sel-cache files its solves used, 16 selection seeds for full90k) against the data's in-window fraction: the tapered
window weight summed over the g = 0 arm of the 8 real realisations (seeds 3-10).  P_s is a g = 0 quantity and the g0
arm is the same galaxies unsheared.  Data fraction quoted over all rows and over rows without `badcenter` (the solves
drop those, ~0.5%).  Then flow P_s offsets against the per-flow m1 offsets of dev/final_analysis.py.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/ps_closure.py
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
D, FV = f"{S}/data", f"{S}/final"
FLOWS = ["bw32wgd_bdg2w_s7", "bw32wgd_bdg2w20_s8", "bw32wgd_bdg2w21_s9", "bw32wgd_bdg2w22_s10"]
POPS = ["fixed"] + [f"fixeds{k}" for k in range(4, 11)]
WIN = {"full90k": ((2.2, 3.5), (2200.0, 90000.0), range(16)), "sel20k": ((2.2, 3.5), (2200.0, 20000.0), [0]),
       "cv6win": ((2.2, 3.2), (3000.0, 20000.0), [0])}
# per-flow m1 offsets from the per-galaxy mean (dev/flow_diff_maps.py closure, x1e-3): total, selection-term piece
M_OFF = {"total": [+0.152, -1.225, -0.542, +1.621], "selection": [+0.258, -0.376, -0.332, +0.446]}
B.WINDOW_TAPER, B.WINDOW_TAPER_M0 = (0.05, 150.0), None


def ps(flow, win, seed):
    log = open(f"{FV}/runs/{flow}/fixed/solve_{win}_sd{seed}.log").read()
    return float(np.load(re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", log).group(1))["ps"])


data = {w: {"all": [], "kept": []} for w in WIN}
for pop in POPS:
    files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{pop}"]
    z = fitsio.read(f"{D}/{files['zero']}.fits", columns=["moments", "badcenter"])
    keep = np.ones(len(z), bool)
    for v in files.values():
        keep &= ~fitsio.read(f"{D}/{v}.fits", columns=["badcenter"])["badcenter"].astype(bool)
    m = np.asarray(z["moments"], np.float64)
    for w, (size, flux, _) in WIN.items():
        wt = B.window_mask(m, size, flux)
        data[w]["all"].append(wt.mean())
        data[w]["kept"].append(wt[keep].mean())

for w, (_, _, seeds) in WIN.items():
    print(f"\n=== {w} ===")
    for k in ("all", "kept"):
        v = np.array(data[w][k])
        print(f"data in-window fraction ({k:4s} rows): {v.mean():.5f} +/- {v.std(ddof=1) / np.sqrt(len(v)):.5f} "
              f"(8 realisations, sd {v.std(ddof=1):.5f})")
    ref = np.mean(data[w]["kept"]); ref_e = np.std(data[w]["kept"], ddof=1) / np.sqrt(len(POPS))
    dps = []
    for i, f in enumerate(FLOWS):
        p = np.array([ps(f, w, s) for s in seeds])
        e = p.std(ddof=1) / np.sqrt(len(p)) if len(p) > 1 else float("nan")
        dps.append(p.mean() - ref)
        print(f"  flow {i + 1}: P_s {p.mean():.5f} +/- {e:.5f}   P_s - data {1e3 * (p.mean() - ref):+.3f}e-3 "
              f"({(p.mean() - ref) / np.hypot(e if np.isfinite(e) else 0, ref_e):+.1f} sigma)")
    if w == "full90k":
        dps = np.array(dps) * 1e3
        for k, v in M_OFF.items():
            v = np.array(v)
            r = np.corrcoef(dps, v)[0, 1]
            slope = np.polyfit(dps, v, 1)[0]
            print(f"  corr(P_s - data, m1 offset {k}) = {r:+.2f}; slope {slope:+.2f} (m1 per unit P_s, both x1e-3)")
