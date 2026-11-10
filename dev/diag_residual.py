"""Residual-bias diagnosis (2026-11-09).  Pre-agreed rules: FINAL_VALIDATION_RESULTS.md "Residual diagnosis".
D1 template-noise A/B (hsn s7 vs mx4 s7, trimmed), D2 decomposition (selection terms + flux x size bins of the PQR),
D3 selection curvature against the rendered catalogs.  Existing per-target PQR only; CPU.
Run on Perlmutter from ~/git_repos/bfd_cnf_cl:   python dev/diag_residual.py  ->  $SCRATCH/bfd_cnf_desv/ch3x/diag_residual.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "dev")
import final_analysis_ch3 as F  # noqa: E402

B, S = F.B, F.S
DES = [(f"{S}/mx4", t) for t in ("bw32mx_bdg2w_s7", "bw32mx_bdg2w20_s8", "bw32mx_bdg2w21_s9", "bw32mx_bdg2w22_s10")]
S7, HSN, MXU = DES[0], (f"{S}/ch3x", "bw32mxn_bdg2nw_s7"), (f"{S}/ch3x", "bw32mxu_bdg2w_s7")
G2, G5, NB, KMAD = F.G2, F.G5, 100, 50.0
FE, RE = (4704.0, 14111.0), (2.8, 3.2)
B.G_AXIS = 0
assert B.SEL_LIKELIHOOD == "conditional"
OUT = os.environ.get("OUT", f"{S}/ch3x/diag_residual.json")
TRIM = os.environ.get("TRIM", "either")   # "diff" (post hoc, 2026-11-09): flag on the two flows' influence DIFFERENCE,
                                          # keeping rows both flows give the same large leverage (bright galaxies)
res = {}


def tmean(f, pop):
    return F.mean_terms([F.terms(f, pop, "full90k", s)[0] for s in range(16)])


def m1(d, sel, t, g):
    return float(F.solve(d, sel, (0, 0), t, g)[0])


def influence(d, sel, t, g):
    """per-row d m1 / d(row weight) of the paired conditional-likelihood estimator, selection terms held fixed"""
    ps, qs, rs = t
    out = []
    for k, s in zip(F.ARMS, sel):
        q, r = d[f"{k}_q"], d[f"{k}_r"].reshape(len(s), 2, 2)
        C = rs / ps - np.outer(qs, qs) / ps ** 2
        A = -np.tensordot(s, r, 1) + s.sum() * C
        gh = np.linalg.solve(A, s @ q - s.sum() * qs / ps)
        v = q - qs / ps + np.einsum("nij,j->ni", r - C, gh)
        out.append(s * np.linalg.solve(A, v.T)[0])
    return (out[0] - out[1]) / (2 * g)


def flag(x):
    mad = 1.4826 * np.median(np.abs(x - np.median(x)))
    return np.abs(x - np.median(x)) > KMAD * mad


def pairdata(flows, pop):
    cat, own, common, per = F.load(flows, pop)
    sel = F.selmask(cat, common, "full90k")
    t = {f: tmean(f, pop) for f in flows}
    g = G5 if pop.endswith("g05") else G2
    infl = [influence(per[f], sel, t[f], g) for f in flows]
    bad = flag(infl[1] - infl[0]) if TRIM == "diff" else np.any([flag(x) for x in infl], 0)
    mm = 0.5 * (cat["plus"][common] + cat["minus"][common])
    print(f"  {pop}: trim {TRIM}: {bad.sum()} rows (flagged alone: {[int(flag(x).sum()) for x in infl]}); trimmed rows' "
          f"Mf quartiles {np.percentile(mm[bad, 0], [25, 50, 75]).round(0).tolist() if bad.any() else []}", flush=True)
    cell = np.digitize(mm[:, 0], FE) * 3 + np.digitize(mm[:, 1] / mm[:, 0], RE)
    return dict(cat=cat, common=common, per=per, sel=sel, t=t, g=g, bad=bad, cell=cell)


def trimmed(sel, bad):
    return tuple(s * ~bad for s in sel)


def boot_pair(A, Bf, P, sel, nb=NB, seed=0):
    """paired bootstrap of m1(B) - m1(A) on P's rows -> sd"""
    rng, n, out = np.random.default_rng(seed), len(P["common"]), []
    for _ in range(nb):
        c = np.bincount(rng.choice(n, n), minlength=n).astype(np.float64)
        sc = tuple(c * s for s in sel)
        out.append(m1(P["per"][Bf], sc, P["t"][Bf], P["g"]) - m1(P["per"][A], sc, P["t"][A], P["g"]))
    return float(np.std(out, ddof=1)), out


def decompose(A, Bf, P, sel, nb=50):
    """contributions to m1(B) - m1(A): the selection terms, then each 3x3 PQR cell (rows take B's values)"""
    dA, dB, g = P["per"][A], P["per"][Bf], P["g"]
    hyb = lambda mask: {k: np.where(mask.reshape((-1,) + (1,) * (v.ndim - 1)), dB[k], v) for k, v in dA.items()}

    def parts(sc):
        base = m1(dA, sc, P["t"][A], g)
        v = [m1(dA, sc, P["t"][Bf], g) - base] + [m1(hyb(P["cell"] == c), sc, P["t"][A], g) - base for c in range(9)]
        return np.array(v + [m1(dB, sc, P["t"][Bf], g) - base])
    rng, n = np.random.default_rng(1), len(P["common"])
    bt = [parts(tuple(np.bincount(rng.choice(n, n), minlength=n) * s for s in sel)) for _ in range(nb)]
    return parts(sel), np.std(bt, 0, ddof=1)


if os.environ.get("SELFTEST"):   # influence() against a finite difference of m1 on synthetic PQR
    rng = np.random.default_rng(0); n = 2000
    d = {f"{k}_q": rng.normal(size=(n, 2)) + (0.2 if k == "plus" else -0.2) * np.array([10.0, 0]) for k in F.ARMS}
    d.update({f"{k}_r": -10 * np.eye(2) + 0.5 * rng.normal(size=(n, 2, 2)) for k in F.ARMS})
    sel, t = (rng.uniform(size=n), rng.uniform(size=n)), (0.4, np.array([0.01, -0.02]), np.array([[0.3, 0.01], [0.01, 0.2]]))
    h, inf = 1e-6, influence(d, sel, t, G2)
    for i in (3, 17, 999):   # scale row i's weight by (1 + h) in both arms
        e = 1 + h * (np.arange(n) == i)
        fd = (m1(d, (sel[0] * e, sel[1] * e), t, G2) - m1(d, sel, t, G2)) / h
        print(f"SELFTEST row {i}: influence {inf[i]:+.4e}  finite diff {fd:+.4e}", flush=True)
        assert abs(fd - inf[i]) < 1e-3 * abs(inf).max(), "influence() disagrees with the finite difference"
    sys.exit(0)

LAB = ["sel_terms"] + [f"Mf{a}_r{b}" for a in ("<4.7k", "4.7-14k", ">14k") for b in ("<2.8", "2.8-3.2", ">3.2")] + ["total"]
pr = lambda s, v, e: print(f"  {s:>16s} {1e3 * v:+8.3f} +- {1e3 * e:.3f}", flush=True)

# ---------------- D1 + D2: hsn s7 vs mx4 s7 ----------------
print("D1/D2: hsn s7 - mx4 s7", flush=True)
P = {p: pairdata([S7, HSN], p) for p in F.BASE + ["fixeds7g05"]}
d1 = {}
for tag, use_trim in (("untrimmed", False), ("trimmed", True)):
    r = {}
    for p in F.BASE:
        Q = P[p]; sel = trimmed(Q["sel"], Q["bad"]) if use_trim else Q["sel"]
        e, bt = boot_pair(S7, HSN, Q, sel)
        r[p] = dict(m_s7=m1(Q["per"][S7], sel, Q["t"][S7], G2), m_hsn=m1(Q["per"][HSN], sel, Q["t"][HSN], G2), err=e,
                    n_trim=int(Q["bad"].sum()), boot=bt)
        r[p]["delta"] = r[p]["m_hsn"] - r[p]["m_s7"]
    # alpha on matched fixeds7 / fixeds7g05 rows, trim = union
    a2, a5 = P["fixeds7"], P["fixeds7g05"]
    rr = np.intersect1d(a2["common"], a5["common"])
    sub = lambda Q: ({f: F.restrict(Q["common"], Q["per"][f], rr) for f in (S7, HSN)},
                     F.selmask(Q["cat"], rr, "full90k"), dict(zip(Q["common"], Q["bad"])))
    (p2, s2, b2), (p5, s5, b5) = sub(a2), sub(a5)
    badr = np.array([b2[i] or b5[i] for i in rr]) if use_trim else np.zeros(len(rr), bool)
    s2, s5 = trimmed(s2, badr), trimmed(s5, badr)
    al = {f[1]: (m1(p5[f], s5, a5["t"][f], G5) - m1(p2[f], s2, a2["t"][f], G2)) / (G5 ** 2 - G2 ** 2) for f in (S7, HSN)}
    rng, n, bta = np.random.default_rng(2), len(rr), []
    for _ in range(NB):
        c = np.bincount(rng.choice(n, n), minlength=n).astype(np.float64)
        x = [(m1(p5[f], tuple(c * s for s in s5), a5["t"][f], G5) - m1(p2[f], tuple(c * s for s in s2), a2["t"][f], G2))
             / (G5 ** 2 - G2 ** 2) for f in (S7, HSN)]
        bta.append(x)
    bta = np.array(bta)
    m02 = {k: np.mean([r[p][f"m_{k}"] for p in F.BASE]) for k in ("s7", "hsn")}
    d02 = m02["hsn"] - m02["s7"]
    e02 = np.sqrt(sum(r[p]["err"] ** 2 for p in F.BASE)) / 3
    da, ea = al[HSN[1]] - al[S7[1]], float(np.std(bta[:, 1] - bta[:, 0], ddof=1))
    d0 = d02 - da * G2 ** 2
    e0 = float(np.sqrt(e02 ** 2 + (ea * G2 ** 2) ** 2))
    for p in F.BASE:
        del r[p]["boot"]
    d1[tag] = dict(pops=r, m02=m02, d02=d02, e02=e02, alpha=al, alpha_err=[float(x) for x in bta.std(0, ddof=1)],
                   d_alpha=da, e_alpha=ea, d0=d0, e0=e0, n_trim_alpha=int(badr.sum()))
    print(f" {tag}: per-pop delta " + " ".join(f"{p} {1e3 * r[p]['delta']:+.3f}+-{1e3 * r[p]['err']:.3f} (trim {r[p]['n_trim']})"
                                         for p in F.BASE), flush=True)
    print(f" {tag}: m(0.02) s7 {1e3 * m02['s7']:+.3f} hsn {1e3 * m02['hsn']:+.3f} delta {1e3 * d02:+.3f}+-{1e3 * e02:.3f}; "
          f"alpha s7 {al[S7[1]]:.2f} hsn {al[HSN[1]]:.2f} d {da:+.2f}+-{ea:.2f}; DELTA0 {1e3 * d0:+.3f} +- {1e3 * e0:.3f}", flush=True)
t = d1["trimmed"]
res["D1"] = d1
res["D1"]["verdict"] = ("TEMPLATE-NOISE" if t["d0"] >= 0.35e-3 and t["d0"] >= 2 * t["e0"] else
                        "COMMON" if t["d0"] + 2 * t["e0"] < 0.35e-3 else "INCONCLUSIVE")
print(f"D1 VERDICT: {res['D1']['verdict']}", flush=True)
if os.environ.get("D1ONLY"):
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    print(f"wrote {OUT}\nDIAG DONE", flush=True)
    sys.exit(0)

res["D2_hsn"] = {}
for p in F.BASE:
    Q = P[p]
    v, e = decompose(S7, HSN, Q, trimmed(Q["sel"], Q["bad"]))
    res["D2_hsn"][p] = dict(zip(LAB, zip(v.tolist(), e.tolist())))
    print(f" D2 hsn-s7 {p} (trimmed):", flush=True)
    for s, a, b in zip(LAB, v, e):
        pr(s, a, b)
del P

# ---------------- D2: no-correction flow (mxu) vs mx4 s7, fixed ----------------
print("D2: mxu s7 - mx4 s7 (fixed)", flush=True)
Q = pairdata([S7, MXU], "fixed")
v, e = decompose(S7, MXU, Q, Q["sel"])
res["D2_mxu"] = dict(zip(LAB, zip(v.tolist(), e.tolist())))
for s, a, b in zip(LAB, v, e):
    pr(s, a, b)
del Q

# ---------------- D3: selection curvature vs the catalogs ----------------
print("D3: selection curvature", flush=True)
c2, c5 = F.catalog("fixeds7"), F.catalog("fixeds7g05")
assert len(c2["plus"]) == len(c5["plus"])
keep = c2["keep"] & c5["keep"]
res["D3"] = {"corr_Mf_rows": float(np.corrcoef(c2["plus"][keep, 0], c5["plus"][keep, 0])[0, 1]),
             "corr_e1_rows": float(np.corrcoef(c2["plus"][keep, 2] / c2["plus"][keep, 0], c5["plus"][keep, 2] / c5["plus"][keep, 0])[0, 1])}
w = {(c, k): F.selmask(cat, np.flatnonzero(keep), "full90k")[i] for c, cat in (("2", c2), ("5", c5)) for i, k in enumerate(F.ARMS)}
wsum2, wsum5 = 0.5 * (w["2", "plus"] + w["2", "minus"]), 0.5 * (w["5", "plus"] + w["5", "minus"])
kap = lambda a, b: 2 * np.log(b.sum() / a.sum()) / (G5 ** 2 - G2 ** 2)
k_emp = float(kap(wsum2, wsum5))
rng, n = np.random.default_rng(3), len(wsum2)
kb = [kap(wsum2 * c, wsum5 * c) for c in (np.bincount(rng.choice(n, n), minlength=n) for _ in range(200))]
res["D3"].update(k_emp=k_emp, k_emp_err=float(np.std(kb, ddof=1)), N2=float(wsum2.sum()), N5=float(wsum5.sum()),
                 dN_odd_2=float((w["2", "plus"] - w["2", "minus"]).sum()), dN_odd_5=float((w["5", "plus"] - w["5", "minus"]).sum()))
kf = {}
for f in DES + [HSN]:
    ps, qs, rs = tmean(f, "fixeds7")
    kf[f[1]] = dict(k=float(rs[0, 0] / ps - (qs[0] / ps) ** 2), ps=float(ps), qs1=float(qs[0]), rs11=float(rs[0, 0]))
res["D3"]["k_flow"] = kf
print(f" kappa_emp {k_emp:+.4f} +- {res['D3']['k_emp_err']:.4f}  (N(0.02) {wsum2.sum():.1f}, N(0.05) {wsum5.sum():.1f}; "
      f"row corr Mf {res['D3']['corr_Mf_rows']:.4f} e1 {res['D3']['corr_e1_rows']:.4f})", flush=True)
for k, x in kf.items():
    print(f"  {k}: kappa_flow {x['k']:+.4f}  ps {x['ps']:.5f} qs1 {x['qs1']:+.2e} rs11 {x['rs11']:+.4e}", flush=True)
# delta m_sel: K-comb m(0.02) with kappa_emp vs kappa_flow, round pops
dms, slope = [], []
for p in F.BASE:
    cat, own, common, per = F.load(DES, p)
    sel = F.selmask(cat, common, "full90k")
    d = F.combine([per[f] for f in DES])
    ps, qs, rs = F.mean_terms([tmean(f, p) for f in DES])
    sub_k = lambda k: (ps, qs, np.array([[ps * (k + (qs[0] / ps) ** 2), rs[0, 1]], [rs[1, 0], rs[1, 1]]]))
    k0 = rs[0, 0] / ps - (qs[0] / ps) ** 2
    m_f, m_e, m_e1 = (m1(d, sel, (ps, qs, rs), G2), m1(d, sel, sub_k(k_emp), G2), m1(d, sel, sub_k(k_emp + 0.01), G2))
    dms.append(m_e - m_f); slope.append((m_e1 - m_e) / 0.01)
    print(f"  {p}: m(kappa_flow {k0:+.4f}) {1e3 * m_f:+.3f}  m(kappa_emp) {1e3 * m_e:+.3f}  dm/dkappa {slope[-1]:+.4f}", flush=True)
dm, de = float(np.mean(dms)), float(abs(np.mean(slope)) * res["D3"]["k_emp_err"])
res["D3"].update(dm_sel=dm, dm_sel_err=de, dm_dkappa=float(np.mean(slope)),
                 verdict="SELECTION" if dm >= 0.35e-3 and dm >= 2 * de else "NOT SELECTION" if dm + 2 * de < 0.35e-3 else "INCONCLUSIVE")
print(f"D3: dm_sel {1e3 * dm:+.3f} +- {1e3 * de:.3f}  VERDICT {res['D3']['verdict']}", flush=True)
json.dump(res, open(OUT, "w"), indent=1, default=float)
print(f"wrote {OUT}\nDIAG DONE", flush=True)
