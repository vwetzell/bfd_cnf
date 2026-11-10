"""Paired comparison of the --spin2-cloud diagnostic re-solves (final/cloud_diag/<flow>/fixed) against the final-run
solves of the same flow on the same targets (final/runs/<flow>/fixed), 2026-10-30.  Rows matched by observed moments
(as dev/final_analysis.py), each run's own cached selection terms, shared bootstrap resample -> paired error on
Delta m1 = cloud - base.  Usage (Perlmutter, from ~/git_repos/bfd_cnf_diag): python dev/cloud_diag_paired.py"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, ".")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import bias as B  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
FV = f"{S}/final"
sys.argv = sys.argv[:1]
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("fa_defs", "dev/final_analysis.py")
src = open("dev/final_analysis.py").read()
defs = src[:src.index("def load_pop(pop):")]                       # constants and helpers only, not the analysis
fa = {}
exec(compile(defs, "final_analysis_defs", "exec"), fa)
FLOWS = ["bw32wgd_bdg2w20_s8", "bw32wgd_bdg2w22_s10"]
SOLVES = [("full90k", s) for s in range(4)] + [("sel20k", 0), ("cv6win", 0)]
cat = fa["catalog"]("fixed")


def load(root, flow):
    z = np.load(f"{root}/{flow}/fixed/desv_tnc15c_bw32_1m.npz")
    idx = np.array([cat["index"][r.tobytes()] for r in fa["f8"](z["obs_plus"])])
    d = {f"{k}_{x}": fa["f8"](z[f"{k}_{x}"]) for k in fa["ARMS"] for x in "qr"}
    d["w"] = fa["f8"](z["prefilter_w"])
    return idx, d


def terms(root, flow, win, seed):
    log = open(f"{root}/{flow}/fixed/solve_{win}_sd{seed}.log").read()
    path = re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", log).group(1)
    z = np.load(path)
    m1 = float(re.search(r"windowed, corrected:\s+m1 = ([-+][\d.]+)", log).group(1))
    return (float(z["ps"]), fa["f8"](z["qs"]), fa["f8"](z["rs"])), m1, path


for flow in FLOWS:
    ib, db = load(f"{FV}/runs", flow)
    ic, dc = load(f"{FV}/cloud_diag", flow)
    rows = np.intersect1d(ib, ic)
    db, dc = fa["restrict"](ib, db, rows), fa["restrict"](ic, dc, rows)
    ok = fa["finite"](db) & fa["finite"](dc)
    rows, db, dc = rows[ok], {k: v[ok] for k, v in db.items()}, {k: v[ok] for k, v in dc.items()}
    print(f"\n=== {flow}: {len(rows)} common rows")
    for win, sd in SOLVES:
        tb, mb_log, pb = terms(f"{FV}/runs", flow, win, sd)
        tc, mc_log, pc = terms(f"{FV}/cloud_diag", flow, win, sd)
        sel, nout = fa["setup"](cat, rows, win)
        mb = fa["solve"](db, sel, nout, tb, fa["G2"])[0]
        mc = fa["solve"](dc, sel, nout, tc, fa["G2"])[0]
        bt = fa["boot"]([(db, sel, nout, tb, fa["G2"], db["w"]), (dc, sel, nout, tc, fa["G2"], dc["w"])], len(rows))
        dm = bt[:, 1, 0] - bt[:, 0, 0]
        print(f"  {win:8s} sd{sd}: m1 base {1e3 * mb:+.3f} (log {1e3 * mb_log:+.3f})  cloud {1e3 * mc:+.3f} (log {1e3 * mc_log:+.3f})"
              f"   Delta {1e3 * (mc - mb):+.3f} +- {1e3 * dm.std():.3f} e-3   (same selection terms: {pb == pc})")
print("PAIRED DONE")
