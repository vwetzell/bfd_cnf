"""FINAL_VALIDATION_PLAN.md 3.4, block A: the pre-registered analysis, offline from the saved per-target PQRs
(final/runs/<flow>/<pop>/desv_tnc15c_bw32_1m.npz) and the cached selection terms each solve log names.  CPU only.
(2026-10-28)

The corrected solve is bias.py's own, rebuilt from its parts and checked against every logged full90k sd0 m1:
  targets   rows of the 1M catalog with no `badcenter` in any arm; window weights = bias.window_mask (taper
            0.05 / 150) on each arm's observed moments; N_ns = NPOP - sum of the in-window weight over all kept rows;
  terms     (P_s, Q_s, R_s) from the sel-cache .npz, flow-only, per flow x window x selection seed;
  estimate  bias.bias / the same paired resampling as bias.bootstrap (multiplicities c, N_ns per replicate).
Analysis steps (3.4):
  1. per flow: corrected m1 at +-0.02, mean over 16 selection seeds and the 8 realisations;
  2. per flow: alpha from the +-0.05 arm on matched galaxies (seeds 7, 8): m(0.05) - m(0.02) = alpha (0.05^2 - 0.02^2);
  3. flows combined per galaxy: Q, R averaged over the K flows on the rows every flow integrated, selection terms
     averaged over flows (the estimator is linear in both), solved as one catalog;
  4. errors: target noise from the scatter of the combined m1 between realisations, flow error from the spread of
     the per-flow means / sqrt(K), selection noise from the spread over the 16 seeds / 4; in quadrature;
  5. m2 from the g2 arm (bias.G_AXIS = 1), c1 and c2 from every arm;
  6. paired checks: flow differences on the same galaxies, and m2 - m1, with the resample shared.
Hard-window alpha needs hard-window selection terms (not computed by the run); alpha here is the taper window's.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/final_analysis.py > $SCRATCH/bfd_cnf_desv/final/analysis.log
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
D, FV = f"{S}/data", os.environ.get("FINAL_FV", f"{S}/final")   # final4: FINAL_FV=$S/final4
FLOWS = os.environ.get("FINAL_FLOWS", "bw32wgd_bdg2w_s7 bw32wgd_bdg2w20_s8 bw32wgd_bdg2w21_s9 bw32wgd_bdg2w22_s10").split()
K = len(FLOWS)
BASE = ["fixed"] + [f"fixeds{k}" for k in range(4, 11)]
WIN = {"full90k": ((2.2, 3.5), (2200.0, 90000.0)), "sel20k": ((2.2, 3.5), (2200.0, 20000.0)),
       "cv6win": ((2.2, 3.2), (3000.0, 20000.0))}
SEEDS = {"full90k": range(16), "sel20k": [0], "cv6win": [0]}
NBOOT, G2, G5 = 200, 0.02, 0.05
B.WINDOW_TAPER, B.WINDOW_TAPER_M0 = (0.05, 150.0), None
ARMS = ("plus", "minus")
f8 = lambda x: np.ascontiguousarray(np.asarray(x, np.float64))


def catalog(pop):
    files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{pop}"]
    rows = {k: fitsio.read(f"{D}/{v}.fits", columns=["moments", "badcenter"]) for k, v in files.items()}
    keep = np.ones(len(rows["plus"]), bool)
    for v in rows.values():
        keep &= ~v["badcenter"].astype(bool)
    npop = fitsio.read_header(f"{D}/{files['plus']}.fits", ext=1)["NPOP"]
    c = {k: f8(rows[k]["moments"]) for k in ARMS}
    c["keep"], c["npop"] = keep, int(npop)
    c["index"] = {r.tobytes(): i for i, r in enumerate(c["plus"])}
    c["nout"] = {w: {k: c["npop"] - round(float(B.window_mask(c[k][keep], *WIN[w]).sum())) for k in ARMS} for w in WIN}
    return c


def pqr(flow, pop, cat):
    z = np.load(f"{FV}/runs/{flow}/{pop}/desv_tnc15c_bw32_1m.npz")
    idx = np.array([cat["index"][r.tobytes()] for r in f8(z["obs_plus"])])
    assert np.array_equal(f8(z["obs_minus"]), cat["minus"][idx])
    d = {f"{k}_{x}": f8(z[f"{k}_{x}"]) for k in ARMS for x in "qr"}
    d["w"] = f8(z["prefilter_w"])
    return idx, d


def terms(flow, pop, win, seed):
    log = open(f"{FV}/runs/{flow}/{pop}/solve_{win}_sd{seed}.log").read()
    path = re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", log).group(1)
    z = np.load(path)
    m1 = float(re.search(r"windowed, corrected:\s+m1 = ([-+][\d.]+)", log).group(1))
    return (float(z["ps"]), f8(z["qs"]), f8(z["rs"])), m1


def setup(cat, rows, win):
    """Window weights of the integrated rows and the catalog's N_ns, per arm."""
    sel = tuple(B.window_mask(cat[k][rows], *WIN[win]) for k in ARMS)
    return sel, tuple(cat["nout"][win][k] for k in ARMS)


def solve(d, sel, nout, t, g):
    ns = tuple((n,) + tuple(t) for n in nout)
    return np.array(B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], g, sel=sel, ns=ns))


def boot(cases, n_rows, seed=0):
    """Replicates of every case on the SAME resample (bias.bootstrap's arm_resample): cases = [(d, sel, nout, t, g, w)],
    all on the same n_rows rows.  Returns (n_boot, n_case, 3)."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(NBOOT):
        c = np.bincount(rng.choice(n_rows, n_rows), minlength=n_rows).astype(np.float64)
        row = []
        for d, sel, nout, t, g, w in cases:
            selc = tuple(c * s for s in sel)
            ns = tuple(((c * w * (1 - s)).sum(),) + tuple(t) for s in sel)
            row.append(B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], g, sel=selc, ns=ns))
        out.append(row)
    return np.array(out)


def restrict(idx, d, rows):
    pos = {v: i for i, v in enumerate(idx)}
    take = np.array([pos[v] for v in rows])
    return {k: v[take] for k, v in d.items()}


def combine(ds):
    return {k: np.mean([d[k] for d in ds], axis=0) for k in ds[0]}


def mean_terms(ts):
    return (float(np.mean([t[0] for t in ts])), np.mean([t[1] for t in ts], 0), np.mean([t[2] for t in ts], 0))


def finite(d):
    ok = np.ones(len(d["plus_q"]), bool)
    for k in ARMS:
        ok &= np.isfinite(d[f"{k}_q"]).all(1) & np.isfinite(d[f"{k}_r"]).reshape(len(ok), -1).all(1)
    return ok


def load_pop(pop):
    """Catalog, every flow's PQR restricted to the rows ALL flows integrated (finite in all), and each flow's own."""
    cat = catalog(pop)
    own = {f: pqr(f, pop, cat) for f in FLOWS}
    common = sorted(set.intersection(*(set(i[finite(d)]) for i, d in own.values())))
    common = np.array(common)
    per = {f: restrict(i, d, common) for f, (i, d) in own.items()}
    del cat["index"]   # 1M-entry dict; not needed past the row mapping
    return cat, own, common, per


res = {}          # (quantity, flow-or-'comb', pop, win, seed) -> (m, c1, c2)
check = []
for pop in BASE + ["fixeds7g2", "fixeds8g2", "fixeds7g05", "fixeds8g05"]:
    g = G5 if pop.endswith("g05") else G2
    B.G_AXIS = 1 if pop.endswith("g2") else 0
    cat, own, common, per = load_pop(pop)
    for win in WIN:
        sel_c, nout = setup(cat, common, win)
        for s in SEEDS[win]:
            ts = {}
            for f in FLOWS:
                ts[f], m_log = terms(f, pop, win, s)
                if win == "full90k" and s == 0:   # bias.py's own number, on the flow's own integrated rows
                    i, d = own[f]
                    ok = finite(d)
                    sel_o, _ = setup(cat, i[ok], win)
                    m_off = solve({k: v[ok] for k, v in d.items()}, sel_o, nout, ts[f], g)[0]
                    check.append((f, pop, m_log, m_off))
                res[("m", f, pop, win, s)] = solve(per[f], sel_c, nout, ts[f], g)
            res[("m", "comb", pop, win, s)] = solve(combine(list(per.values())), sel_c, nout,
                                                    mean_terms(list(ts.values())), g)
    print(f"{pop}: {len(common)} common rows; comb full90k sd0 m = {res[('m', 'comb', pop, 'full90k', 0)][0]:+.5f}",
          flush=True)
    res[("rows", pop)] = common
    res[("cat", pop)] = (cat, per)

dev = np.array([abs(a - b) for _, _, a, b in check])
print(f"\nCHECK offline vs bias.py (full90k sd0, own rows): max |diff| {dev.max():.2e} over {len(check)} solves "
      f"(logged to 5 decimals)")
for f, p, a, b in check:
    if abs(a - b) > 1e-5:
        print(f"  MISMATCH {f} {p}: log {a:+.5f} offline {b:+.6f}")

who = FLOWS + ["comb"]
lab = {f: f"flow{i + 1}" for i, f in enumerate(FLOWS)} | {"comb": "K-comb"}
mseed = lambda f, p, w: np.mean([res[("m", f, p, w, s)][0] for s in SEEDS[w]])
cseed = lambda f, p, w, j: np.mean([res[("m", f, p, w, s)][j] for s in SEEDS[w]])

print("\n=== 1. corrected m1 at g1 = +-0.02 (x1e-3; full90k = mean over 16 selection seeds) ===")
for w in WIN:
    print(f"-- {w}")
    print(f"{'pop':10s}" + "".join(f"{lab[f]:>9s}" for f in who))
    for p in BASE:
        print(f"{p:10s}" + "".join(f"{1e3 * mseed(f, p, w):+9.3f}" for f in who))
    print(f"{'mean':10s}" + "".join(f"{1e3 * np.mean([mseed(f, p, w) for p in BASE]):+9.3f}" for f in who))

print("\n=== 2. alpha on matched galaxies (full90k, taper window; paired bootstrap at sd0) ===")
alpha = {}
for f in who:
    a_s, e_s = [], []
    for s7 in ("fixeds7", "fixeds8"):
        cat2, per2 = res[("cat", s7)]
        cat5, per5 = res[("cat", s7 + "g05")]
        rows = np.intersect1d(res[("rows", s7)], res[("rows", s7 + "g05")])
        pick = lambda per, p: (combine([restrict(res[('rows', p)], per[x], rows) for x in FLOWS]) if f == "comb"
                               else restrict(res[("rows", p)], per[f], rows))
        d2, d5 = pick(per2, s7), pick(per5, s7 + "g05")
        sel2, n2 = setup(cat2, rows, "full90k")
        sel5, n5 = setup(cat5, rows, "full90k")
        B.G_AXIS = 0
        dm = []
        for s in SEEDS["full90k"]:
            tt = mean_terms([terms(x, s7, "full90k", s)[0] for x in FLOWS]) if f == "comb" else terms(f, s7, "full90k", s)[0]
            t5 = mean_terms([terms(x, s7 + "g05", "full90k", s)[0] for x in FLOWS]) if f == "comb" \
                else terms(f, s7 + "g05", "full90k", s)[0]
            dm.append(solve(d5, sel5, n5, t5, G5)[0] - solve(d2, sel2, n2, tt, G2)[0])
            if s == 0:
                t2_0, t5_0 = tt, t5
        w2 = res[("cat", s7)][1][FLOWS[0]]["w"]
        w2 = restrict(res[("rows", s7)], {"w": w2}, rows)["w"]
        bt = boot([(d2, sel2, n2, t2_0, G2, w2), (d5, sel5, n5, t5_0, G5, w2)], len(rows))
        e = np.std(bt[:, 1, 0] - bt[:, 0, 0])
        a_s.append(np.mean(dm) / (G5 ** 2 - G2 ** 2)); e_s.append(e / (G5 ** 2 - G2 ** 2))
    alpha[f] = (np.mean(a_s), np.sqrt(np.sum(np.square(e_s))) / 2)
    print(f"{lab[f]:>7s}: alpha s7 {a_s[0]:.2f} +/- {e_s[0]:.2f}   s8 {a_s[1]:.2f} +/- {e_s[1]:.2f}   "
          f"mean {alpha[f][0]:.2f} +/- {alpha[f][1]:.2f}")

print("\n=== 3-4. m1 at g -> 0 and the error budget (full90k) ===")
m_flow = {f: np.mean([mseed(f, p, "full90k") for p in BASE]) for f in who}
m0 = {f: m_flow[f] - alpha[f][0] * G2 ** 2 for f in who}
per_real = np.array([mseed("comb", p, "full90k") for p in BASE]) - alpha["comb"][0] * G2 ** 2
e_target = per_real.std(ddof=1) / np.sqrt(len(BASE))
e_flow = np.std([m0[f] for f in FLOWS], ddof=1) / np.sqrt(K)
seed_curve = np.array([np.mean([res[("m", "comb", p, "full90k", s)][0] for p in BASE]) for s in range(16)])
e_sel = seed_curve.std(ddof=1) / 4
e_alpha = alpha["comb"][1] * G2 ** 2
e_tot = np.sqrt(e_target ** 2 + e_flow ** 2 + e_sel ** 2 + e_alpha ** 2)
for f in who:
    print(f"{lab[f]:>7s}: m1(0.02) {1e3 * m_flow[f]:+.3f}   alpha {alpha[f][0]:.2f}   m1(g->0) {1e3 * m0[f]:+.3f}")
print(f"K-comb m1(g->0) = {1e3 * m0['comb']:+.3f}  +/- {1e3 * e_target:.3f} (target) +/- {1e3 * e_flow:.3f} (flow) "
      f"+/- {1e3 * e_sel:.3f} (selection) +/- {1e3 * e_alpha:.3f} (alpha)  = +/- {1e3 * e_tot:.3f} total")
print(f"  mean of per-flow m1(g->0) {1e3 * np.mean([m0[f] for f in FLOWS]):+.3f} (vs per-galaxy combination above)")
sd_flow = np.std([m0[f] for f in FLOWS], ddof=1)
print(f"  flow-to-flow sd {1e3 * sd_flow:.3f} per flow (budget 0.5); chi2 vs 0.5 = "
      f"{np.sum((np.array([m0[f] for f in FLOWS]) - np.mean([m0[f] for f in FLOWS])) ** 2) / 0.5e-3 ** 2:.1f} on {K - 1} dof")
print(f"  criterion |m1| < 1e-3 at 2 sigma: |m1| + 2 sigma = {1e3 * (abs(m0['comb']) + 2 * e_tot):.3f}e-3; "
      f"sigma <= 0.35e-3: {1e3 * e_tot:.3f}e-3")

print("\n=== 5. m2 (g2 arm) and c1, c2 (full90k, 16-seed means, x1e-3) ===")
B.G_AXIS = 1
for f in who:
    m2 = [mseed(f, p, "full90k") for p in ("fixeds7g2", "fixeds8g2")]
    m1 = [mseed(f, p, "full90k") for p in ("fixeds7", "fixeds8")]
    print(f"{lab[f]:>7s}: m2 s7 {1e3 * m2[0]:+.3f} s8 {1e3 * m2[1]:+.3f}  mean {1e3 * np.mean(m2):+.3f}   "
          f"m1 same seeds {1e3 * np.mean(m1):+.3f}   m2 - m1 {1e3 * (np.mean(m2) - np.mean(m1)):+.3f}")
m2c = np.mean([mseed("comb", p, "full90k") for p in ("fixeds7g2", "fixeds8g2")]) - alpha["comb"][0] * G2 ** 2
print(f"K-comb m2(g->0) {1e3 * m2c:+.3f}")
for p in BASE + ["fixeds7g2", "fixeds8g2", "fixeds7g05", "fixeds8g05"]:
    print(f"  c1/c2 {p:11s} K-comb {1e3 * cseed('comb', p, 'full90k', 1):+.4f} / {1e3 * cseed('comb', p, 'full90k', 2):+.4f}")
c1 = np.array([cseed("comb", p, "full90k", 1) for p in BASE]); c2 = np.array([cseed("comb", p, "full90k", 2) for p in BASE])
print(f"  g1 arms: c1 {1e3 * c1.mean():+.4f} +/- {1e3 * c1.std(ddof=1) / np.sqrt(len(c1)):.4f}   "
      f"c2 {1e3 * c2.mean():+.4f} +/- {1e3 * c2.std(ddof=1) / np.sqrt(len(c2)):.4f}")

print("\n=== 6. paired checks (sd0, shared resample) ===")
B.G_AXIS = 0
diffs = {}
for p in BASE:
    cat, per = res[("cat", p)]
    rows = res[("rows", p)]
    sel, nout = setup(cat, rows, "full90k")
    cases = [(per[f], sel, nout, terms(f, p, "full90k", 0)[0], G2, per[FLOWS[0]]["w"]) for f in FLOWS]
    bt = boot(cases, len(rows))
    for a in range(K):
        for b in range(a + 1, K):
            d = np.mean([res[("m", FLOWS[b], p, "full90k", s)][0] - res[("m", FLOWS[a], p, "full90k", s)][0]
                         for s in range(16)])
            diffs.setdefault((a, b), []).append((d, np.std(bt[:, b, 0] - bt[:, a, 0])))
print("flow b - flow a, pooled over the 8 realisations (x1e-3):")
for (a, b), v in diffs.items():
    v = np.array(v)
    print(f"  flow{b + 1} - flow{a + 1}: {1e3 * v[:, 0].mean():+.3f} +/- {1e3 * np.sqrt(np.sum(v[:, 1] ** 2)) / len(v):.3f}"
          f"   (realisation scatter sd {1e3 * v[:, 0].std(ddof=1):.3f}, mean single-realisation paired error "
          f"{1e3 * v[:, 1].mean():.3f})")
print("m2 - m1 on the same galaxies (sd0 terms, paired):")
for f in who:
    out = []
    for s7 in ("fixeds7", "fixeds8"):
        rows = np.intersect1d(res[("rows", s7)], res[("rows", s7 + "g2")])
        cat1, per1 = res[("cat", s7)]
        catg, perg = res[("cat", s7 + "g2")]
        pick = lambda per, p: (combine([restrict(res[('rows', p)], per[x], rows) for x in FLOWS]) if f == "comb"
                               else restrict(res[("rows", p)], per[f], rows))
        d1, dg = pick(per1, s7), pick(perg, s7 + "g2")
        sel1, n1 = setup(cat1, rows, "full90k")
        selg, ng = setup(catg, rows, "full90k")
        t1 = mean_terms([terms(x, s7, "full90k", 0)[0] for x in FLOWS]) if f == "comb" else terms(f, s7, "full90k", 0)[0]
        tg = mean_terms([terms(x, s7 + "g2", "full90k", 0)[0] for x in FLOWS]) if f == "comb" \
            else terms(f, s7 + "g2", "full90k", 0)[0]
        w = restrict(res[("rows", s7)], {"w": per1[FLOWS[0]]["w"]}, rows)["w"]
        reps = []
        rng = np.random.default_rng(1)
        for _ in range(NBOOT):   # m1 needs G_AXIS 0, m2 G_AXIS 1, on one resample
            c = np.bincount(rng.choice(len(rows), len(rows)), minlength=len(rows)).astype(np.float64)
            vals = []
            for d, sel, nn, t, ax in ((d1, sel1, n1, t1, 0), (dg, selg, ng, tg, 1)):
                B.G_AXIS = ax
                ns = tuple(((c * w * (1 - s_)).sum(),) + tuple(t) for s_ in sel)
                vals.append(B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], G2,
                                   sel=tuple(c * s_ for s_ in sel), ns=ns)[0])
            reps.append(vals[1] - vals[0])
        B.G_AXIS = 0; m1v = solve(d1, sel1, n1, t1, G2)[0]
        B.G_AXIS = 1; m2v = solve(dg, selg, ng, tg, G2)[0]
        out.append((m2v - m1v, np.std(reps)))
    out = np.array(out)
    print(f"  {lab[f]:>7s}: s7 {1e3 * out[0, 0]:+.3f} +/- {1e3 * out[0, 1]:.3f}   s8 {1e3 * out[1, 0]:+.3f} +/- "
          f"{1e3 * out[1, 1]:.3f}   mean {1e3 * out[:, 0].mean():+.3f} +/- {1e3 * np.sqrt(np.sum(out[:, 1] ** 2)) / 2:.3f}")
B.G_AXIS = 0
print("\nFINAL ANALYSIS DONE")
