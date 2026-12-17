"""Size-offset retrain, minimal paired solve: analysis (2026-11-09).  Rule: FINAL_VALIDATION_RESULTS.md "Size-offset retrain".
Rows: the first NT of `fixed` solved by the new flow (so) and mx4 s7 (mx) with the same seed and draws
($SCRATCH/bfd_cnf_desv/sofix/runs/{so,mx}/pqr.npz).  m1(0.02) per flow at full90k and floor 2.6 (seed-0 terms from each
run's logs), paired row bootstrap of: so - mx (full90k), each flow's floor shift, and the difference of the floor shifts;
plus where so - mx comes from (selection terms, then the per-target PQR by flux x size cell).
Run on Perlmutter from ~/git_repos/bfd_cnf_cl:  python dev/sofix_ana.py
"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, "dev")
import final_analysis_ch3 as F  # noqa: E402

B = F.B
O = os.environ.get("SOFIX_O", os.path.expandvars("$SCRATCH/bfd_cnf_desv/sofix"))
WINS = {"full90k": ((2.2, 3.5), (2200.0, 90000.0)), "floor26": ((2.6, 3.5), (2200.0, 90000.0))}
if os.environ.get("SN"):   # 2026-11-11: + the S/N bins (sofix.sh sn), paired so - mx per bin
    WINS.update({w: F.WIN[w] for w in ("sn1", "sn2", "sn3")})
B.G_AXIS = 0
NB = 200
cat = F.catalog("fixed")


def load(tag):
    z = np.load(f"{O}/runs/{tag}/pqr.npz")
    idx = np.array([cat["index"][r.tobytes()] for r in F.f8(z["obs_plus"])])
    d = {f"{k}_{x}": F.f8(z[f"{k}_{x}"]) for k in F.ARMS for x in "qr"}
    t = {}
    for w in WINS:
        log = open(f"{O}/runs/{tag}/solve_{w}_sd0.log").read()
        zz = np.load(re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", log).group(1))
        t[w] = (float(zz["ps"]), F.f8(zz["qs"]), F.f8(zz["rs"]))
        t[w + "_logged"] = float(re.search(r"windowed, corrected:\s+m1 = ([-+][\d.]+)", log).group(1))
    return idx, d, t


(i_so, d_so, t_so), (i_mx, d_mx, t_mx) = load("so"), load("mx")
ok = lambda d: F.finite(d)
common = np.array(sorted(set(i_so[ok(d_so)]) & set(i_mx[ok(d_mx)])))
D = {"so": F.restrict(i_so, d_so, common), "mx": F.restrict(i_mx, d_mx, common)}
T = {"so": t_so, "mx": t_mx}
sel = {w: F.selmask(cat, common, w) if w == "full90k" or w.startswith("sn") else
       tuple(B.window_mask(cat[k][common], *WINS[w]) for k in F.ARMS) for w in WINS}
F.taper("full90k")
m1 = lambda f, w, c=None: float(F.solve(D[f], sel[w] if c is None else tuple(c * s for s in sel[w]), (0, 0), T[f][w], F.G2)[0])
vals = {(f, w): m1(f, w) for f in D for w in WINS}
print(f"{len(common)} common rows (of {len(i_so)} / {len(i_mx)}); bias.py's own m1 (own rows): "
      + "  ".join(f"{f} {w} {1e3 * T[f][w + '_logged']:+.3f}" for f in D for w in WINS))
rng = np.random.default_rng(0)
bt = []
for _ in range(NB):
    c = np.bincount(rng.choice(len(common), len(common)), minlength=len(common)).astype(float)
    bt.append({(f, w): m1(f, w, c) for f in D for w in WINS})
q = lambda fn: (fn(vals), float(np.std([fn(b) for b in bt], ddof=1)))
d_full = q(lambda v: v["so", "full90k"] - v["mx", "full90k"])
fl_so = q(lambda v: v["so", "floor26"] - v["so", "full90k"])
fl_mx = q(lambda v: v["mx", "floor26"] - v["mx", "full90k"])
dd = q(lambda v: (v["so", "floor26"] - v["so", "full90k"]) - (v["mx", "floor26"] - v["mx", "full90k"]))
for (f, w), v in vals.items():
    print(f"  m1(0.02) {f} {w}: {1e3 * v:+.3f}")
print(f"so - mx (full90k): {1e3 * d_full[0]:+.3f} +- {1e3 * d_full[1]:.3f} e-3")
print(f"floor shift (floor 2.6 - full90k): mx {1e3 * fl_mx[0]:+.3f} +- {1e3 * fl_mx[1]:.3f}   so {1e3 * fl_so[0]:+.3f} +- {1e3 * fl_so[1]:.3f}"
      f"   so - mx {1e3 * dd[0]:+.3f} +- {1e3 * dd[1]:.3f} e-3")
for w in [w for w in WINS if w.startswith("sn")]:
    dw = q(lambda v: v["so", w] - v["mx", w])
    print(f"so - mx ({w}): {1e3 * dw[0]:+.3f} +- {1e3 * dw[1]:.3f} e-3   (mx {1e3 * vals['mx', w]:+.3f}, so {1e3 * vals['so', w]:+.3f})")
v_a = d_full[0] > 2 * d_full[1]
v_b = abs(fl_so[0]) < abs(fl_mx[0]) and (abs(fl_mx[0]) - abs(fl_so[0])) > 2 * dd[1]
print(f"RULE: (a) so - mx > 0 at >= 2 sigma: {'YES' if v_a else 'NO'};  (b) floor shift shrinks by >= 2 sigma: {'YES' if v_b else 'NO'}"
      f"  -> {'IMPROVED WHERE WANTED' if v_a and v_b else 'NOT SHOWN'}")

# where so - mx comes from (full90k): selection terms, then the PQR by cell (rows take so's values)
mm = 0.5 * (cat["plus"][common] + cat["minus"][common])
FE, RE = (4704.0, 14111.0), (2.6, 2.8, 3.2)
cell = np.digitize(mm[:, 0], FE) * 4 + np.digitize(mm[:, 1] / mm[:, 0], RE)
base = vals["mx", "full90k"]
print("contributions to so - mx (full90k), x1e-3:")
print(f"  selection terms   {1e3 * (float(F.solve(D['mx'], sel['full90k'], (0, 0), T['so']['full90k'], F.G2)[0]) - base):+.3f}")
for a, fa in enumerate(("Mf<4.7k", "Mf4.7-14k", "Mf>14k")):
    row = []
    for b_, rb in enumerate(("r<2.6", "2.6-2.8", "2.8-3.2", ">3.2")):
        k = cell == a * 4 + b_
        hyb = {key: np.where(k.reshape((-1,) + (1,) * (v.ndim - 1)), D["so"][key], v) for key, v in D["mx"].items()}
        row.append(f"{rb} {1e3 * (float(F.solve(hyb, sel['full90k'], (0, 0), T['mx']['full90k'], F.G2)[0]) - base):+.3f}")
    print(f"  {fa:10s} " + "  ".join(row))
print("SOFIX ANA DONE")
