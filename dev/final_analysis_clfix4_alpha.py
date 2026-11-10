"""clfix4 FINAL analysis with the measured alpha (2026-11-08; FINAL_VALIDATION_RESULTS.md 5.21, rule pre-agreed before
launch): gls4/ana/final_analysis_j0.py (J0, 2026-11-01) cut to clfix4.
  - 3 realisations (fixed, fixeds4, fixeds7), full90k at 16 selection seeds, conditional selection likelihood (the logs');
  - alpha = [m1(0.05) - m1(0.02)] / (0.05^2 - 0.02^2) on rows matched between fixeds7 and fixeds7g05, paired bootstrap;
  - m1(g->0) = m1(0.02) - alpha 0.02^2;  budget: target from a ROW BOOTSTRAP of the K-comb per realisation (the
    pre-agreed convention; the 3-realisation scatter is reported beside it), flow sd/sqrt(4), selection over the 16
    seeds, alpha;  FINAL PASS if |m1(g->0)| + 2 sigma <= 1.0e-3.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_cl):
  FINAL_FV=$S/clfix4 FINAL_FLOWS="bw32cl_bdg2w_s7 bw32cl_bdg2w20_s8 bw32cl_bdg2w21_s9 bw32cl_bdg2w22_s10" \
      python dev/final_analysis_clfix4_alpha.py > $S/clfix4/analysis_alpha.log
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
BASE = ["fixed", "fixeds4", "fixeds7"]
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
for pop in BASE + ["fixeds7g05"]:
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
    if pop in BASE:   # row bootstrap of the K-comb full90k sd0 (target error, pre-agreed convention)
        sel0, n0 = setup(cat, common, "full90k")
        t0 = mean_terms([terms(f, pop, "full90k", 0)[0] for f in FLOWS])
        bt = boot([(combine(list(per.values())), sel0, n0, t0, g, per[FLOWS[0]]["w"])], len(common))
        res[("bootvar", pop)] = np.var(bt[:, 0, 0], ddof=1)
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
    for s7 in ("fixeds7",):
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
    alpha[f] = (np.mean(a_s), np.sqrt(np.sum(np.square(e_s))) / len(e_s))
    print(f"{lab[f]:>7s}: alpha s7 {a_s[0]:.2f} +/- {e_s[0]:.2f}")

print("\n=== 3-4. m1 at g -> 0 and the error budget (full90k) ===")
m_flow = {f: np.mean([mseed(f, p, "full90k") for p in BASE]) for f in who}
m0 = {f: m_flow[f] - alpha[f][0] * G2 ** 2 for f in who}
per_real = np.array([mseed("comb", p, "full90k") for p in BASE]) - alpha["comb"][0] * G2 ** 2
e_real = per_real.std(ddof=1) / np.sqrt(len(BASE))          # reported only
e_target = np.sqrt(sum(res[("bootvar", p)] for p in BASE)) / len(BASE)
e_flow = np.std([m0[f] for f in FLOWS], ddof=1) / np.sqrt(K)
seed_curve = np.array([np.mean([res[("m", "comb", p, "full90k", s)][0] for p in BASE]) for s in range(16)])
e_sel = seed_curve.std(ddof=1) / 4
e_alpha = alpha["comb"][1] * G2 ** 2
e_tot = np.sqrt(e_target ** 2 + e_flow ** 2 + e_sel ** 2 + e_alpha ** 2)
for f in who:
    print(f"{lab[f]:>7s}: m1(0.02) {1e3 * m_flow[f]:+.3f}   alpha {alpha[f][0]:.2f}   m1(g->0) {1e3 * m0[f]:+.3f}")
print(f"K-comb m1(g->0) = {1e3 * m0['comb']:+.3f}  +/- {1e3 * e_target:.3f} (target, row bootstrap; 3-realisation "
      f"scatter {1e3 * e_real:.3f}) +/- {1e3 * e_flow:.3f} (flow) "
      f"+/- {1e3 * e_sel:.3f} (selection) +/- {1e3 * e_alpha:.3f} (alpha)  = +/- {1e3 * e_tot:.3f} total")
print(f"  mean of per-flow m1(g->0) {1e3 * np.mean([m0[f] for f in FLOWS]):+.3f} (vs per-galaxy combination above)")
sd_flow = np.std([m0[f] for f in FLOWS], ddof=1)
print(f"  flow-to-flow sd {1e3 * sd_flow:.3f} per flow (budget 0.5); chi2 vs 0.5 = "
      f"{np.sum((np.array([m0[f] for f in FLOWS]) - np.mean([m0[f] for f in FLOWS])) ** 2) / 0.5e-3 ** 2:.1f} on {K - 1} dof")
print(f"  criterion |m1| < 1e-3 at 2 sigma: |m1| + 2 sigma = {1e3 * (abs(m0['comb']) + 2 * e_tot):.3f}e-3; "
      f"sigma <= 0.35e-3: {1e3 * e_tot:.3f}e-3")

print(f"\nRULE (pre-agreed): |m1(g->0)| + 2 sigma = {1e3 * (abs(m0['comb']) + 2 * e_tot):.3f}e-3 -> "
      f"{'PASS' if abs(m0['comb']) + 2 * e_tot <= 1e-3 else 'FAIL'};  K-comb m1(0.02) = {1e3 * m_flow['comb']:+.3f}e-3")
print("\nCLFIX4 ALPHA ANALYSIS DONE")
