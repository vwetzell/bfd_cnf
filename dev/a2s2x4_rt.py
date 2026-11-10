"""Per a2s2x4 flow and window, on fixed: the conditional solve's R_t (= -sum s r + N_win K) and g_hat per arm, for first-order
rebuilds of a row subset's change (dev/j0b_local/support/ana.py).  Seed-mean selection terms (16 seeds; small32/faint3k 4).
Usage (Perlmutter, ~/git_repos/bfd_cnf_si): python dev/a2s2x4_rt.py  -> $S/a2s2x4/rt_fixed.npz"""
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "dev")
import final_analysis_a2s2x4 as F  # noqa: E402

B = F.B
B.SEL_LIKELIHOOD = "conditional"
F.WIN.update(small32=((2.2, 3.2), (2200.0, 20000.0)), faint3k=((2.2, 3.5), (3000.0, 20000.0)))
SEEDS = {"full90k": range(16), "sel20k": range(16), "cv6win": range(16), "small32": range(4), "faint3k": range(4)}
cat = F.catalog("fixed")
out = {}
for f in F.A2:
    i, d = F.pqr(f, "fixed", cat)
    ok = F.finite(d)
    d = {k: v[ok] for k, v in d.items()}
    for w in F.WIN:
        ps, qs, rs = F.mean_terms([F.terms(f, "fixed", w, s)[0] for s in SEEDS[w]])
        K, b = rs / ps - np.outer(qs, qs) / ps ** 2, qs / ps
        m = 0.0
        for k, sg in (("plus", 1), ("minus", -1)):
            s = B.window_mask(cat[k][i[ok]], *F.WIN[w])
            Rt = -np.tensordot(s, d[f"{k}_r"], 1) + s.sum() * K
            gh = np.linalg.solve(Rt, s @ d[f"{k}_q"] - s.sum() * b)
            out[f"{f}|{w}|Rt_{k}"], out[f"{f}|{w}|gh_{k}"] = Rt, gh
            m += sg * gh[0] / (2 * F.G2)
        out[f"{f}|{w}|m"] = m - 1
        print(f"{f} {w}: m1(0.02) {1e3 * (m - 1):+.3f}e-3", flush=True)
np.savez(os.path.expandvars("$SCRATCH/bfd_cnf_desv/a2s2x4/rt_fixed.npz"), **out)
print("RT DONE")
