"""Edge scan, offline solve (2026-11-09).  Rule: FINAL_VALIDATION_RESULTS.md "Edge scan".
Selection terms per window come from the local GPU runs (dev/j0b_local/edge_scan/<win>.log, parsed into TERMS json);
the per-target PQR are mx4 s7's saved ones.  Per window: m1(0.02) on fixed/fixeds4/fixeds7, alpha on matched
fixeds7/fixeds7g05 rows, m0 = <m1(0.02)> - alpha 0.02^2; differences vs 'base' with a paired row bootstrap.
Run on Perlmutter from ~/git_repos/bfd_cnf_cl:  TERMS=edge_terms.json python dev/edge_scan_ana.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "dev")
import final_analysis_ch3 as F  # noqa: E402

B, S = F.B, F.S
S7 = (f"{S}/mx4", "bw32mx_bdg2w_s7")
T = json.load(open(os.environ["TERMS"]))
B.G_AXIS = 0
NB = 100
OUT = f"{S}/ch3x/edge_scan.json"


def terms(w):
    t = T[w]
    return float(t["ps"]), np.array(t["qs"], float), np.array(t["rs"], float)


def sel(cat, rows, w):
    F.taper("full90k")
    return tuple(B.window_mask(cat[k][rows], tuple(T[w]["size"]), tuple(T[w]["flux"])) for k in F.ARMS)


data = {}
for pop in F.BASE + ["fixeds7g05"]:
    cat, own, common, per = F.load([S7], pop)
    data[pop] = (cat, common, per[S7])
rr = np.intersect1d(data["fixeds7"][1], data["fixeds7g05"][1])
sub = {p: F.restrict(data[p][1], data[p][2], rr) for p in ("fixeds7", "fixeds7g05")}
wins = list(T)


def m_all(cw=None):
    """{win: (m02 mean over 3 pops, alpha)} with optional per-pop / matched-row bootstrap counts cw."""
    out = {}
    for w in wins:
        t = terms(w)
        ms = []
        for p in F.BASE:
            cat, common, d = data[p]
            s = sel(cat, common, w)
            c = None if cw is None else cw[p]
            ms.append(float(F.solve(d, s if c is None else tuple(c * x for x in s), (0, 0), t, F.G2)[0]))
        s2, s5 = sel(data["fixeds7"][0], rr, w), sel(data["fixeds7g05"][0], rr, w)
        c = None if cw is None else cw["rr"]
        f = lambda x: x if c is None else tuple(c * y for y in x)
        a = (float(F.solve(sub["fixeds7g05"], f(s5), (0, 0), t, F.G5)[0]) - float(F.solve(sub["fixeds7"], f(s2), (0, 0), t, F.G2)[0])) / (F.G5 ** 2 - F.G2 ** 2)
        out[w] = (float(np.mean(ms)), a, ms)
    return out


base = m_all()
rng = np.random.default_rng(0)
bt = []
for _ in range(NB):
    cw = {p: np.bincount(rng.choice(len(data[p][1]), len(data[p][1])), minlength=len(data[p][1])).astype(float) for p in F.BASE}
    cw["rr"] = np.bincount(rng.choice(len(rr), len(rr)), minlength=len(rr)).astype(float)
    bt.append(m_all(cw))
res = {}
m0 = lambda v: v[0] - v[1] * F.G2 ** 2
for w in wins:
    d0 = np.array([m0(b[w]) - m0(b["base"]) for b in bt])
    d2 = np.array([b[w][0] - b["base"][0] for b in bt])
    res[w] = {"size": T[w]["size"], "flux": T[w]["flux"], "m02": base[w][0], "m02_pops": base[w][2], "alpha": base[w][1],
              "m0": m0(base[w]), "dm0": m0(base[w]) - m0(base["base"]), "dm0_err": float(d0.std(ddof=1)),
              "dm02": base[w][0] - base["base"][0], "dm02_err": float(d2.std(ddof=1)),
              "m0_err": float(np.std([m0(b[w]) for b in bt], ddof=1))}
    r = res[w]
    print(f"{w:10s} size {r['size']} flux {r['flux']}: m1(0.02) {1e3 * r['m02']:+.3f}  alpha {r['alpha']:.2f}  m0 {1e3 * r['m0']:+.3f} +- {1e3 * r['m0_err']:.3f}"
          f"  | vs base: d m1(0.02) {1e3 * r['dm02']:+.3f} +- {1e3 * r['dm02_err']:.3f}  d m0 {1e3 * r['dm0']:+.3f} +- {1e3 * r['dm0_err']:.3f}", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print(f"wrote {OUT}\nEDGE ANA DONE", flush=True)
