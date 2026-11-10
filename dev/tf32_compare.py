"""Per-target Q, R and corrected m1 across the dev/tf32_test.sh runs (pure numpy).
Usage: python dev/tf32_compare.py"""
import re
import numpy as np

runs = ["highest_A", "highest_B", "default_A", "default_B"]
d = {r: np.load(f"pqr/tf32_{r}.npz") for r in runs}
txt = {r: open(f"logs/desv/tf32_{r}.log").read() for r in runs}
for r in runs:
    assert np.array_equal(d[r]["obs_plus"], d[runs[0]]["obs_plus"]), "target rows differ"
num = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
for r in runs:
    m = re.search(r"windowed, corrected:\s+m1 = " + num + r" \+/- " + num + r"\s+c1 = " + num, txt[r])
    rs = re.search(r"R_s = \[\[" + num, txt[r])
    print(f"{r:10s} n={len(d[r]['plus_q'])}  m1 {float(m[1]):+.6f} +/- {float(m[2]):.5f}  c1 {float(m[3]):+.2e}  R_s11 {float(rs[1]):+.6f}")
print()
for i, a in enumerate(runs):
    for b in runs[i + 1:]:
        line = []
        for arm in ("plus", "minus"):
            q, q2 = d[a][f"{arm}_q"], d[b][f"{arm}_q"]
            r, r2 = d[a][f"{arm}_r"].reshape(len(q), -1), d[b][f"{arm}_r"].reshape(len(q), -1)
            dq = np.abs(q - q2) / np.abs(q2).mean(0)
            dr = np.abs(r - r2) / np.abs(r2).mean(0)
            sq = (q - q2).sum(0) / np.abs(q2.sum(0))
            sr = (r - r2).sum(0) / np.abs(r2.sum(0))
            line.append(f"{arm}: |dQ_i| p50/p99 {np.median(dq):.1e}/{np.percentile(dq, 99):.1e}  "
                        f"|dR_i| p50/p99 {np.median(dr):.1e}/{np.percentile(dr, 99):.1e}  "
                        f"sum dQ1/|Q1| {sq[0]:+.1e}  sum dR11/|R11| {sr[0]:+.1e}")
        print(f"{a} vs {b}\n   " + "\n   ".join(line))
