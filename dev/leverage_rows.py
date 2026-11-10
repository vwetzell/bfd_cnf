"""High-leverage rows of the ch3 estimator (2026-11-09).  Existing per-target PQR only; CPU (Perlmutter login node).
Per pop (fixed fixeds4 fixeds7 fixeds7g05), on the rows finite in all five flows (4 mx4 DES + hsn):
  infl_i = d m1 / d(weight of row i in both arms) (linear, selection terms fixed, seed-mean terms), split into its
  numerator part (q) and denominator part (r).  m is scale-free in the weights, so SUM infl = 0; removing a set S moves
  m by ~ -SUM_S infl.  Reports, for the K-comb and each flow: concentration (removal shift of the top-k |infl| rows,
  linear and exact), tail index (Hill, top 1000), cross-flow agreement on the top rows, and the top rows' features vs all
  rows.  -> $SCRATCH/bfd_cnf_desv/ch3x/leverage_rows.{json,npz}
Run from ~/git_repos/bfd_cnf_cl:  python dev/leverage_rows.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "dev")
import final_analysis_ch3 as F  # noqa: E402

B, S = F.B, F.S
DES = [(f"{S}/mx4", t) for t in ("bw32mx_bdg2w_s7", "bw32mx_bdg2w20_s8", "bw32mx_bdg2w21_s9", "bw32mx_bdg2w22_s10")]
HSN = (f"{S}/ch3x", "bw32mxn_bdg2nw_s7")
ALL = DES + [HSN]
KS = (10, 30, 100, 300, 1000, 3000, 10000)
NTOP = 300
B.G_AXIS = 0
OUT = f"{S}/ch3x/leverage_rows"


def tmean(f, pop):
    return F.mean_terms([F.terms(f, pop, "full90k", s)[0] for s in range(16)])


def influence(d, sel, t, g):
    """(total, q part, r part) per row: d m1 / d(row weight), conditional-likelihood estimator, terms fixed."""
    ps, qs, rs = t
    C = rs / ps - np.outer(qs, qs) / ps ** 2
    parts = []
    for k, s in zip(F.ARMS, sel):
        q, r = d[f"{k}_q"], d[f"{k}_r"].reshape(len(s), 2, 2)
        A = -np.tensordot(s, r, 1) + s.sum() * C
        Ai = np.linalg.inv(A)
        gh = Ai @ (s @ q - s.sum() * qs / ps)
        vq = (q - qs / ps) @ Ai.T
        vr = np.einsum("nij,j->ni", r - C, gh) @ Ai.T
        parts.append((s * vq[:, 0], s * vr[:, 0]))
    g2 = 2 * g
    iq, ir = (parts[0][0] - parts[1][0]) / g2, (parts[0][1] - parts[1][1]) / g2
    return iq + ir, iq, ir


def m1(d, sel, t, g):
    return float(F.solve(d, sel, (0, 0), t, g)[0])


res, store = {}, {}
for pop in F.BASE + ["fixeds7g05"]:
    g = F.G5 if pop.endswith("g05") else F.G2
    cat, own, common, per = F.load(ALL, pop)
    sel = F.selmask(cat, common, "full90k")
    t = {f: tmean(f, pop) for f in ALL}
    who = {**{f[1][-3:].lstrip("_"): (per[f], t[f]) for f in DES}, "hsn": (per[HSN], t[HSN])}
    who["comb"] = (F.combine([per[f] for f in DES]), F.mean_terms([t[f] for f in DES]))
    win = (sel[0] + sel[1]) > 0.02
    mm = 0.5 * (cat["plus"][common] + cat["minus"][common])
    feat = {"Mf": mm[:, 0], "r": mm[:, 1] / mm[:, 0], "e": np.hypot(mm[:, 2], mm[:, 3]) / mm[:, 1],
            "c": mm[:, 4] / mm[:, 1], "w": 0.5 * (sel[0] + sel[1]),
            "dD": np.linalg.norm((cat["plus"][common] - cat["minus"][common])[:, :4] / mm[:, :1], axis=1)}
    r = {"n_rows": int(len(common)), "n_window": int(win.sum())}
    infl = {}
    for k, (d, tt) in who.items():
        tot, iq, ir = influence(d, sel, tt, g)
        infl[k] = tot
        a = np.argsort(-np.abs(tot))
        m0 = m1(d, sel, tt, g)
        conc = {}
        for kk in KS:
            drop = np.zeros(len(tot), bool); drop[a[:kk]] = True
            exact = m1(d, tuple(s * ~drop for s in sel), tt, g) - m0 if kk in (100, 300, 1000) else None
            conc[kk] = {"lin": float(-tot[a[:kk]].sum()), "exact": exact, "q": float(-iq[a[:kk]].sum()),
                        "r": float(-ir[a[:kk]].sum()), "pos": int((tot[a[:kk]] > 0).sum())}
        x = np.sort(np.abs(tot))[::-1][:1001]
        hill = float(1.0 / np.mean(np.log(x[:1000] / x[1000])))
        r[k] = {"m": m0, "conc": conc, "hill_alpha": hill, "sd_infl": float(tot.std()),
                "top_frac_var": {kk: float((tot[a[:kk]] ** 2).sum() / (tot ** 2).sum()) for kk in (30, 300, 3000)}}
        print(f"{pop} {k:5s}: m {1e3 * m0:+.3f}  remove top-k |infl| (lin / exact, x1e-3): "
              + " ".join(f"{kk}:{1e3 * conc[kk]['lin']:+.2f}" + (f"/{1e3 * conc[kk]['exact']:+.2f}" if conc[kk]['exact'] is not None else "")
                         for kk in KS)
              + f"  | q {1e3 * conc[300]['q']:+.2f} r {1e3 * conc[300]['r']:+.2f} (top300)  pos {conc[300]['pos']}/300"
              + f"  Hill alpha {hill:.2f}  var top30/300 {r[k]['top_frac_var'][30]:.2f}/{r[k]['top_frac_var'][300]:.2f}", flush=True)
    # cross-flow agreement on the K-comb's top rows
    top = np.argsort(-np.abs(infl["comb"]))[:NTOP]
    names = ["s7", "s8", "s9", "s10", "hsn"]
    cm = np.corrcoef([infl[n][top] for n in names])
    r["top_corr"] = {"names": names, "corr": cm.tolist()}
    r["top_sum_per_flow"] = {n: float(-infl[n][top].sum()) for n in names + ["comb"]}
    print(f"  top{NTOP} (comb) removal shift per flow: " + " ".join(f"{n} {1e3 * v:+.2f}" for n, v in r["top_sum_per_flow"].items())
          + f"   corr(DES flows) mean {np.mean(cm[:4, :4][np.triu_indices(4, 1)]):.2f}, corr(hsn, s7) {cm[4, 0]:.2f}", flush=True)
    # features: top rows vs all window rows
    q = lambda v, kk: np.percentile(v[kk], [10, 50, 90]).round(3).tolist()
    r["features"] = {f: {"top": q(v, top), "window": q(v, win)} for f, v in feat.items()}
    for f, v in r["features"].items():
        print(f"    {f:3s} top p10/50/90 {v['top']}   window {v['window']}", flush=True)
    sgn = np.sign(infl["comb"][top])
    for f in ("Mf", "r", "e"):
        print(f"    {f} median: positive-infl top rows {np.median(feat[f][top][sgn > 0]):.3f}  negative {np.median(feat[f][top][sgn < 0]):.3f}", flush=True)
    res[pop] = r
    store[pop] = {"rows": common[top], "infl": np.array([infl[n][top] for n in names + ["comb"]]),
                  **{f: v[top] for f, v in feat.items()},
                  "q1p": who["comb"][0]["plus_q"][top, 0], "q1m": who["comb"][0]["minus_q"][top, 0],
                  "r11p": who["comb"][0]["plus_r"].reshape(-1, 4)[top, 0], "r11m": who["comb"][0]["minus_r"].reshape(-1, 4)[top, 0],
                  "q1p_h": who["hsn"][0]["plus_q"][top, 0], "q1m_h": who["hsn"][0]["minus_q"][top, 0],
                  "infl_all_comb_hist": np.histogram(infl["comb"], bins=np.r_[-np.logspace(-3, -9, 61), np.logspace(-9, -3, 61)])[0]}
json.dump(res, open(OUT + ".json", "w"), indent=1, default=float)
np.savez(OUT + ".npz", **{f"{p}__{k}": v for p, d in store.items() for k, v in d.items()})
print(f"wrote {OUT}.json/.npz\nLEVERAGE DONE", flush=True)
