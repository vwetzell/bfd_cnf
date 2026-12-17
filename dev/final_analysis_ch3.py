"""Dissertation chapter 3 numbers (2026-11-08, user-approved plan): dev/final_analysis_clfix4_alpha.py generalised, with
the SAME estimator (K-comb of the per-galaxy PQR, mean selection terms, full90k = mean over 16 selection seeds,
conditional selection likelihood, taper (0.05, 150), alpha from rows matched between fixeds7 and fixeds7g05, target error
from a row bootstrap of the K-comb).  Flows are ROOT:TAG pairs (PQR at ROOT/runs/TAG/POP/desv_tnc15c_bw32_1m.npz).

MODE=main (default)  FLOWS="root:tag ..."  [FLOW_SD=<per-flow sd of m1(g->0), for K = 1>]  [NOCEN=root:tag]  OUT=x.json [NO_PSFY6=1: round pops only]
  m1(0.02), alpha, m1(g->0) +- budget (round: fixed fixeds4 fixeds7); psfy6 (varied) m1, c1, c2; S/N bins (sn1-3, if
  solved); per-flow values for the figure; the selection terms' contribution; PSF-e leakage (11 equal-population bins of
  PSF e1 / e2, psfy6 minus the same galaxies' fixed rows, WLS slope) -> OUT and OUT with .npz (also for NOCEN's flow).
MODE=pair  REF=root:tag ALT=root:tag ALPHA=<a> ALPHA_ERR=<e>  OUT=x.json   (pop fixed, paired on the same rows)
MODE=taper FLOWS=... OUT=x.json   (pop fixed: solves half_sd0-3 at taper (0.025, 75) vs full90k sd0-3 at (0.05, 150))
SELFTEST: MODE=main on clfix4's flows (no psfy6 there) reproduces clfix4/analysis_alpha.log (+0.583, 2.78, -0.531 +- 0.253).
Run on Perlmutter from ~/git_repos/bfd_cnf_cl (CPU JAX).
"""
import json
import os
import re
import sys

import numpy as np
import fitsio

sys.path.insert(0, ".")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import bias as B  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D = f"{S}/data"
MODE = os.environ.get("MODE", "main")
OUT = os.environ.get("OUT", "ch3_numbers.json")
parse = lambda s: [tuple(x.rsplit(":", 1)) for x in s.split()]
BASE = ["fixed", "fixeds4", "fixeds7"]
VARIED = ["psfy6", "psfy6s4", "psfy6s7"]   # same galaxies + noise as BASE, varied PSF/noise; the solved ones are averaged like BASE
WIN = {"full90k": ((2.2, 3.5), (2200.0, 90000.0)), "sel20k": ((2.2, 3.5), (2200.0, 20000.0)),
       "cv6win": ((2.2, 3.2), (3000.0, 20000.0)), "half": ((2.2, 3.5), (2200.0, 90000.0)),
       "sn1": ((2.2, 3.5), (2200.0, 4704.0)), "sn2": ((2.2, 3.5), (4704.0, 14111.0)), "sn3": ((2.2, 3.5), (14111.0, 90000.0)),
       "sn1s": ((2.2, 3.1), (2200.0, 4704.0)), "sn1l": ((3.1, 3.5), (2200.0, 4704.0))}   # 11-11: faint bin split at its median size
SEEDS = {"full90k": range(16), "sel20k": [0], "cv6win": [0], "half": range(4), "sn1": range(4), "sn2": range(4), "sn3": range(4), "sn1s": range(4), "sn1l": range(4)}
SNW = ("sn1", "sn2", "sn3", "sn1s", "sn1l")
TAPER = {"half": (0.025, 75.0)}          # every other window: (0.05, 150)
NBOOT, G2, G5 = 200, 0.02, 0.05
ARMS = ("plus", "minus")
PSFY6 = ((-0.0059, -0.0094, 0.40, 2.289), (0.0427, 0.0459, 0.020, 0.28))   # dev/desv_psfy6.sh OBS (logs/desv/psfy6_render.log)
f8 = lambda x: np.ascontiguousarray(np.asarray(x, np.float64))


def taper(win):
    B.WINDOW_TAPER, B.WINDOW_TAPER_M0 = TAPER.get(win, (0.05, 150.0)), None


taper("full90k")


def catalog(pop):
    files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{pop}"]
    rows = {k: fitsio.read(f"{D}/{v}.fits", columns=["moments", "badcenter"]) for k, v in files.items()}
    keep = np.ones(len(rows["plus"]), bool)
    for v in rows.values():
        keep &= ~v["badcenter"].astype(bool)
    c = {k: f8(rows[k]["moments"]) for k in ARMS}
    c["keep"], c["npop"] = keep, int(fitsio.read_header(f"{D}/{files['plus']}.fits", ext=1)["NPOP"])
    c["index"] = {r.tobytes(): i for i, r in enumerate(c["plus"])}
    return c


def nout(cat, win, rowmask=None):
    """Catalog rows outside the window per arm (N_ns), optionally within a row subset (a PSF-e bin)."""
    taper(win)
    m = cat["keep"] if rowmask is None else cat["keep"] & rowmask
    n = cat["npop"] if rowmask is None else int(rowmask.sum())
    out = tuple(n - round(float(B.window_mask(cat[k][m], *WIN[win]).sum())) for k in ARMS)
    taper("full90k")
    return out


def pqr(spec, pop, cat):
    root, tag = spec
    z = np.load(f"{root}/runs/{tag}/{pop}/desv_tnc15c_bw32_1m.npz")
    idx = np.array([cat["index"][r.tobytes()] for r in f8(z["obs_plus"])])
    assert np.array_equal(f8(z["obs_minus"]), cat["minus"][idx])
    d = {f"{k}_{x}": f8(z[f"{k}_{x}"]) for k in ARMS for x in "qr"}
    d["w"] = f8(z["prefilter_w"])
    return idx, d


def terms(spec, pop, win, seed):
    root, tag = spec
    log = open(f"{root}/runs/{tag}/{pop}/solve_{win}_sd{seed}.log").read()
    z = np.load(re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", log).group(1))
    return (float(z["ps"]), f8(z["qs"]), f8(z["rs"])), float(re.search(r"windowed, corrected:\s+m1 = ([-+][\d.]+)", log).group(1))


def has(spec, pop, win, seed=0):
    return os.path.exists(f"{spec[0]}/runs/{spec[1]}/{pop}/solve_{win}_sd{seed}.log")


def finite(d):
    ok = np.ones(len(d["plus_q"]), bool)
    for k in ARMS:
        ok &= np.isfinite(d[f"{k}_q"]).all(1) & np.isfinite(d[f"{k}_r"]).reshape(len(ok), -1).all(1)
    return ok


def restrict(idx, d, rows):
    pos = {v: i for i, v in enumerate(idx)}
    take = np.array([pos[v] for v in rows])
    return {k: v[take] for k, v in d.items()}


combine = lambda ds: {k: np.mean([d[k] for d in ds], axis=0) for k in ds[0]}
mean_terms = lambda ts: (float(np.mean([t[0] for t in ts])), np.mean([t[1] for t in ts], 0), np.mean([t[2] for t in ts], 0))


def selmask(cat, rows, win, extra=None):
    taper(win)
    s = tuple(B.window_mask(cat[k][rows], *WIN[win]) * (1.0 if extra is None else extra) for k in ARMS)
    taper("full90k")
    return s


def solve(d, sel, no, t, g, with_sel=True):
    ns = tuple((n,) + tuple(t) for n in no) if with_sel else None
    return np.array(B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], g, sel=sel, ns=ns))


def boot(cases, n_rows, nboot=NBOOT, seed=0):
    """cases = [(d, sel, nout, t, g, w)] on the same n_rows rows -> (nboot, n_case, 3), one resample shared by all."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(nboot):
        c = np.bincount(rng.choice(n_rows, n_rows), minlength=n_rows).astype(np.float64)
        out.append([B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], g, sel=tuple(c * s for s in sel),
                           ns=tuple(((c * w * (1 - s)).sum(),) + tuple(t) for s in sel)) for d, sel, no, t, g, w in cases])
    return np.array(out)


def load(flows, pop):
    cat = catalog(pop)
    own = {f: pqr(f, pop, cat) for f in flows}
    common = np.array(sorted(set.intersection(*(set(i[finite(d)]) for i, d in own.values()))))
    per = {f: restrict(i, d, common) for f, (i, d) in own.items()}
    del cat["index"]
    return cat, own, common, per


def mseeds(flows, pop, win, cat, common, per, g, who="comb"):
    """m (and c) of one flow or the K-comb, mean over the window's seeds -> (m, c1, c2), per-seed m list."""
    sel, no = selmask(cat, common, win), nout(cat, win)
    vals = []
    for s in SEEDS[win]:
        if who == "comb":
            vals.append(solve(combine([per[f] for f in flows]), sel, no, mean_terms([terms(f, pop, win, s)[0] for f in flows]), g))
        else:
            vals.append(solve(per[who], sel, no, terms(who, pop, win, s)[0], g))
    return np.mean(vals, 0), [v[0] for v in vals]


def main():
    flows = parse(os.environ["FLOWS"]); K = len(flows); lab = [t for _, t in flows]
    res, rows, cats = {"flows": lab, "K": K}, {}, {}
    check = []
    pops = BASE + ["fixeds7g05"] + ([p for p in VARIED if has(flows[0], p, "full90k")] if not os.environ.get("NO_PSFY6") else [])
    for pop in pops:
        g = G5 if pop.endswith("g05") else G2
        B.G_AXIS = 0
        cat, own, common, per = load(flows, pop)
        rows[pop], cats[pop] = common, (cat, per)
        r = {"n_rows": int(len(common))}
        for win in ["full90k", "sel20k", "cv6win"] + [w for w in SNW if has(flows[0], pop, w)]:
            mc, seedm = mseeds(flows, pop, win, cat, common, per, g)
            pf = {t: mseeds(flows, pop, win, cat, common, per, g, who=f) for f, t in zip(flows, lab)}
            r[win] = {"comb": mc.tolist(), "seed_m": seedm, "flows": {t: v[0].tolist() for t, v in pf.items()},
                      "flows_seed_m": {t: v[1] for t, v in pf.items()}}
        for f in flows:   # bias.py's own number on the flow's own rows (full90k sd0)
            i, d = own[f]; ok = finite(d)
            check.append((f[1], pop, terms(f, pop, "full90k", 0)[1],
                          solve({k: v[ok] for k, v in d.items()}, selmask(cat, i[ok], "full90k"), nout(cat, "full90k"),
                                terms(f, pop, "full90k", 0)[0], g)[0]))
        sel0, no0 = selmask(cat, common, "full90k"), nout(cat, "full90k")
        t0 = mean_terms([terms(f, pop, "full90k", 0)[0] for f in flows])
        bt = boot([(combine([per[f] for f in flows]), sel0, no0, t0, g, per[flows[0]]["w"])], len(common))
        r["bootvar"] = bt[:, 0, :].var(0, ddof=1).tolist()        # (m, c1, c2) target variance, K-comb, sd0
        r["nosel_m"] = float(solve(combine([per[f] for f in flows]), sel0, no0, t0, g, with_sel=False)[0])
        res[pop] = r
        print(f"{pop}: {len(common)} rows; comb full90k m = {1e3 * r['full90k']['comb'][0]:+.3f}e-3", flush=True)
    res["check_max_diff"] = float(max(abs(a - b) for _, _, a, b in check))
    print(f"CHECK offline vs bias.py (full90k sd0, own rows): max |diff| {res['check_max_diff']:.2e}")

    # alpha on matched rows (fixeds7, fixeds7g05), per flow and K-comb, paired bootstrap at sd0
    rr = np.intersect1d(rows["fixeds7"], rows["fixeds7g05"])
    alpha = {}
    for who in [*flows, "comb"]:
        pick = lambda p: (combine([restrict(rows[p], cats[p][1][f], rr) for f in flows]) if who == "comb"
                          else restrict(rows[p], cats[p][1][who], rr))
        d2, d5 = pick("fixeds7"), pick("fixeds7g05")
        s2, n2 = selmask(cats["fixeds7"][0], rr, "full90k"), nout(cats["fixeds7"][0], "full90k")
        s5, n5 = selmask(cats["fixeds7g05"][0], rr, "full90k"), nout(cats["fixeds7g05"][0], "full90k")
        tt = lambda p, s: mean_terms([terms(f, p, "full90k", s)[0] for f in flows]) if who == "comb" else terms(who, p, "full90k", s)[0]
        dm = [solve(d5, s5, n5, tt("fixeds7g05", s), G5)[0] - solve(d2, s2, n2, tt("fixeds7", s), G2)[0] for s in range(16)]
        w2 = restrict(rows["fixeds7"], {"w": cats["fixeds7"][1][flows[0]]["w"]}, rr)["w"]
        bt = boot([(d2, s2, n2, tt("fixeds7", 0), G2, w2), (d5, s5, n5, tt("fixeds7g05", 0), G5, w2)], len(rr))
        key = "comb" if who == "comb" else who[1]
        alpha[key] = (float(np.mean(dm) / (G5 ** 2 - G2 ** 2)), float(np.std(bt[:, 1, 0] - bt[:, 0, 0]) / (G5 ** 2 - G2 ** 2)))
    res["alpha"] = alpha
    a, ea = alpha["comb"]
    # 2026-11-11 (H2 of the step-back): alpha per S/N bin, K-comb, same matched rows, where fixeds7 AND fixeds7g05 have the
    #   bin's solves (sn_af.sh: seeds 0-3).  ponytail: K-comb only; per-flow alpha_sn if the bins disagree with the global.
    res["alpha_sn"] = {}
    d2, d5 = (combine([restrict(rows[p], cats[p][1][f], rr) for f in flows]) for p in ("fixeds7", "fixeds7g05"))
    w2 = restrict(rows["fixeds7"], {"w": cats["fixeds7"][1][flows[0]]["w"]}, rr)["w"]
    for w in [w for w in SNW if w in res["fixeds7"] and w in res["fixeds7g05"]]:
        s2, n2 = selmask(cats["fixeds7"][0], rr, w), nout(cats["fixeds7"][0], w)
        s5, n5 = selmask(cats["fixeds7g05"][0], rr, w), nout(cats["fixeds7g05"][0], w)
        tw = lambda p, s: mean_terms([terms(f, p, w, s)[0] for f in flows])
        dm = [solve(d5, s5, n5, tw("fixeds7g05", s), G5)[0] - solve(d2, s2, n2, tw("fixeds7", s), G2)[0] for s in range(4)]
        bt = boot([(d2, s2, n2, tw("fixeds7", 0), G2, w2), (d5, s5, n5, tw("fixeds7g05", 0), G5, w2)], len(rr), nboot=100)
        res["alpha_sn"][w] = (float(np.mean(dm) / (G5 ** 2 - G2 ** 2)), float(np.std(bt[:, 1, 0] - bt[:, 0, 0]) / (G5 ** 2 - G2 ** 2)))
        print(f"alpha {w}: {res['alpha_sn'][w][0]:.2f} +- {res['alpha_sn'][w][1]:.2f} (global {a:.2f})", flush=True)

    # round: m1(0.02), m1(g->0), budget (the pre-agreed convention)
    m02 = {t: float(np.mean([res[p]["full90k"]["flows"][t][0] for p in BASE])) for t in lab}
    m02["comb"] = float(np.mean([res[p]["full90k"]["comb"][0] for p in BASE]))
    m0 = {t: m02[t] - alpha[t][0] * G2 ** 2 for t in lab}
    m0["comb"] = m02["comb"] - a * G2 ** 2
    e_target = float(np.sqrt(sum(res[p]["bootvar"][0] for p in BASE)) / len(BASE))
    sd_flow = float(np.std([m0[t] for t in lab], ddof=1)) if K > 1 else float(os.environ["FLOW_SD"])
    e_flow = sd_flow / np.sqrt(K)
    e_sel = float(np.std([np.mean([res[p]["full90k"]["seed_m"][s] for p in BASE]) for s in range(16)], ddof=1) / 4)
    e_alpha = ea * G2 ** 2
    e_tot = float(np.sqrt(e_target ** 2 + e_flow ** 2 + e_sel ** 2 + e_alpha ** 2))
    e_02 = float(np.sqrt(e_target ** 2 + e_flow ** 2 + e_sel ** 2))
    res["round"] = {"m02": m02, "m0": m0, "e02": e_02, "e_target": e_target, "sd_flow": sd_flow, "e_flow": e_flow,
                    "e_sel": e_sel, "e_alpha": e_alpha, "e_tot": e_tot,
                    "sel_contribution": float(np.mean([res[p]["full90k"]["comb"][0] - res[p]["nosel_m"] for p in BASE])),
                    "rule": "PASS" if abs(m0["comb"]) + 2 * e_tot <= 1e-3 else "FAIL", "rule_value": abs(m0["comb"]) + 2 * e_tot,
                    "m_eff_4alpha_sg2": 4 * a * G2 ** 2}
    # per-flow figure bars: the shared target noise (K-comb bootstrap) + that flow's selection-seed scatter
    res["round"]["flow_err"] = {t: float(np.sqrt(e_target ** 2 + (np.std([np.mean([res[p]["full90k"]["flows_seed_m"][t][s] for p in BASE])
                                                                           for s in range(16)], ddof=1) / 4) ** 2)) for t in lab}
    # round c1, c2: mean over the round pops, like m1(0.02); bars = K-comb target bootstrap (as the varied row)
    res["round"]["c"] = {t: [float(np.mean([res[p]["full90k"]["flows"][t][j] for p in BASE])) for j in (1, 2)] for t in lab}
    res["round"]["c"]["comb"] = [float(np.mean([res[p]["full90k"]["comb"][j] for p in BASE])) for j in (1, 2)]
    res["round"]["e_c"] = [float(np.sqrt(sum(res[p]["bootvar"][j] for p in BASE)) / len(BASE)) for j in (1, 2)]

    # S/N bins (round pops that have them), alpha g^2 removed with the global alpha
    sn = {}
    for w in SNW:
        ps = [p for p in BASE if w in res[p]]
        if ps:
            v = float(np.mean([res[p][w]["comb"][0] for p in ps])) - a * G2 ** 2
            sb = [np.mean([res[p][w]["seed_m"][s] for p in ps]) for s in range(4)]
            cat, per = cats[ps[0]]
            bt = boot([(combine([per[f] for f in flows]), selmask(cat, rows[ps[0]], w), nout(cat, w),
                        mean_terms([terms(f, ps[0], w, 0)[0] for f in flows]), G2, per[flows[0]]["w"])], len(rows[ps[0]]), nboot=100)
            sn[w] = {"m0": v, "err": float(np.sqrt(bt[:, 0, 0].var(ddof=1) / len(ps) + np.var(sb, ddof=1) / 4)), "pops": ps,
                     "e_flow": sn_eflow(res, w, ps, lab)}   # this bin's own flow scatter (6x the full window's in sn1)
            if w in res["alpha_sn"]:   # H2: the bin's own alpha instead of the global one
                sn[w]["m0_own_alpha"] = v + (a - res["alpha_sn"][w][0]) * G2 ** 2
                sn[w]["e_own_alpha"] = res["alpha_sn"][w][1] * G2 ** 2
    res["snbins"] = sn

    # varied PSF and noise: m1(0.02), m1(g->0), c1, c2, averaged over the solved VARIED sets exactly as the round row over BASE
    VS = [p for p in VARIED if p in res]
    if VS:
        mean = lambda f: [float(np.mean([f(res[p]["full90k"])[j] for p in VS])) for j in range(3)]
        cm = mean(lambda r: r["comb"])
        ev = [float(np.sqrt(sum(res[p]["bootvar"][j] for p in VS)) / len(VS)) for j in range(3)]
        e_s = float(np.std([np.mean([res[p]["full90k"]["seed_m"][s] for p in VS]) for s in range(16)], ddof=1) / 4)
        fm = {t: mean(lambda r: r["flows"][t]) for t in lab}
        res["varied"] = {"pops": VS, "m02": cm[0], "m0": cm[0] - a * G2 ** 2,
                         "e_tot": float(np.sqrt(ev[0] ** 2 + e_flow ** 2 + e_s ** 2 + e_alpha ** 2)),
                         "c1": cm[1], "c2": cm[2], "e_c1": ev[1], "e_c2": ev[2],
                         "flows": {t: {"m0": fm[t][0] - alpha[t][0] * G2 ** 2, "c1": fm[t][1], "c2": fm[t][2]} for t in lab}}
        res["leakage"] = leakage(flows, rows, cats, "comb")   # psfy6 (seed 3) vs fixed only
        if os.environ.get("NOCEN"):
            nc = parse(os.environ["NOCEN"])
            catn, ownn, commonn, pern = load(nc, "psfy6")
            res["leakage_nocen"] = leakage(nc, {**rows, "psfy6": commonn}, {**cats, "psfy6": (catn, pern)}, "comb",
                                           ref=(flows, rows, cats))
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    print(f"\nK-comb round: m1(0.02) {1e3 * m02['comb']:+.3f}  alpha {a:.2f} +- {ea:.2f}  m1(g->0) {1e3 * m0['comb']:+.3f} +- "
          f"{1e3 * e_tot:.3f} (target {1e3 * e_target:.3f}, flow {1e3 * sd_flow:.3f}/sqrt{K}, sel {1e3 * e_sel:.3f}, alpha "
          f"{1e3 * e_alpha:.3f})  RULE {res['round']['rule']} ({1e3 * res['round']['rule_value']:.3f})")
    if "varied" in res:
        v = res["varied"]
        print(f"varied: m1(g->0) {1e3 * v['m0']:+.3f} +- {1e3 * v['e_tot']:.3f}  c1 {1e3 * v['c1']:+.3f} c2 {1e3 * v['c2']:+.3f}; "
              f"leakage slopes c1/e1 {res['leakage']['slope'][0]:+.2e} +- {res['leakage']['slope_err'][0]:.1e}, "
              f"c2/e2 {res['leakage']['slope'][1]:+.2e} +- {res['leakage']['slope_err'][1]:.1e}")
    print(f"wrote {OUT}\nCH3 ANALYSIS DONE")


def sn_eflow(res, w, ps, lab):
    """per-flow m of S/N bin w (mean over pops ps) -> sd over flows / sqrt K (alpha g^2 is common to all, drops out)."""
    return float(np.std([np.mean([res[p][w]["flows"][t][0] for p in ps]) for t in lab], ddof=1) / np.sqrt(len(lab)))


def leakage(flows, rows, cats, who, ref=None, nbins=11):
    """c(psfy6) - c(fixed) of the same galaxies in equal-population bins of PSF e1 (for c1) and e2 (for c2).
    Per-row PSF e from imsims.sim.sample_obs(NPOP, 3, mean, sd) -- the generator of the psfy6 conditions.
    `ref`: (flows, rows, cats) of the fixed reference, when it comes from other flows (the no-centroid line)."""
    sys.path.insert(0, "../bfd_cnf_imsims")
    from imsims import sim
    mean, sd = PSFY6
    catv, perv = cats["psfy6"]
    rf_flows, rf_rows, rf_cats = ref if ref else (flows, rows, cats)
    catf, perf = rf_cats["fixed"]
    obs = sim.sample_obs(catv["npop"], 3, mean, sd)
    common = np.intersect1d(rows["psfy6"], rf_rows["fixed"])
    dv = combine([restrict(rows["psfy6"], perv[f], common) for f in flows])
    df = combine([restrict(rf_rows["fixed"], perf[f], common) for f in rf_flows])
    tv = mean_terms([terms(f, "psfy6", "full90k", 0)[0] for f in flows])
    tf = mean_terms([terms(f, "fixed", "full90k", 0)[0] for f in rf_flows])
    out = {"x": [], "y": [], "e": []}
    for comp, col in ((1, "psf_e1"), (2, "psf_e2")):
        e_all = obs[col]
        edges = np.quantile(e_all[common], np.linspace(0, 1, nbins + 1))
        xs, ys, es = [], [], []
        for b in range(nbins):
            inbin_rows = (e_all >= edges[b]) & (e_all <= edges[b + 1] if b == nbins - 1 else e_all < edges[b + 1])
            ib = inbin_rows[common].astype(np.float64)
            sv, sf = selmask(catv, common, "full90k", ib), selmask(catf, common, "full90k", ib)
            nv, nf = nout(catv, "full90k", inbin_rows), nout(catf, "full90k", inbin_rows)
            yv = solve(dv, sv, nv, tv, G2)[comp] - solve(df, sf, nf, tf, G2)[comp]
            # N_ns of a PSF-e bin counts only that bin's rows: the prefilter weight is zeroed outside the bin
            bt = boot([(dv, sv, nv, tv, G2, dv["w"] * ib), (df, sf, nf, tf, G2, df["w"] * ib)], len(common), nboot=100, seed=b)
            xs.append(float(e_all[common][ib > 0].mean())); ys.append(float(yv))
            es.append(float(np.std(bt[:, 0, comp] - bt[:, 1, comp], ddof=1)))
        A = np.c_[xs, np.ones(nbins)] / np.array(es)[:, None]
        cov = np.linalg.inv(A.T @ A)
        p = cov @ A.T @ (np.array(ys) / np.array(es))
        out["x"].append(xs); out["y"].append(ys); out["e"].append(es)
        out.setdefault("slope", []).append(float(p[0])); out.setdefault("slope_err", []).append(float(np.sqrt(cov[0, 0])))
        out.setdefault("fit", []).append([p.tolist(), cov.tolist()])
    np.savez(OUT.replace(".json", f"_leakage_{'nocen' if ref else 'cen'}.npz"),
             **{k: np.array(v, dtype=object if k == "fit" else float) for k, v in out.items()})
    return out


def pair():
    ref, alt = parse(os.environ["REF"])[0], parse(os.environ["ALT"])[0]
    a, ea = float(os.environ["ALPHA"]), float(os.environ["ALPHA_ERR"])
    B.G_AXIS = 0
    cat, own, common, per = load([ref, alt], "fixed")
    v = {f[1]: mseeds([f], "fixed", "full90k", cat, common, per, G2, who=f)[0][0] for f in (ref, alt)}
    sel0, no0 = selmask(cat, common, "full90k"), nout(cat, "full90k")
    bt = boot([(per[f], sel0, no0, terms(f, "fixed", "full90k", 0)[0], G2, per[ref]["w"]) for f in (ref, alt)], len(common))
    res = {"ref": ref[1], "alt": alt[1], "m02": v, "m0": {k: x - a * G2 ** 2 for k, x in v.items()},
           "delta": v[alt[1]] - v[ref[1]], "delta_err": float(np.std(bt[:, 1, 0] - bt[:, 0, 0], ddof=1)),
           "e_target": float(np.std(bt[:, 1, 0], ddof=1)), "alpha": [a, ea], "n_rows": int(len(common))}
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"pair fixed: ref {1e3 * v[ref[1]]:+.3f}  alt {1e3 * v[alt[1]]:+.3f}  delta {1e3 * res['delta']:+.3f} +- "
          f"{1e3 * res['delta_err']:.3f} e-3 (at 0.02)\nwrote {OUT}\nCH3 ANALYSIS DONE")


def shift():
    """MODE=shift FLOWS=... OUT=x.json: varied - round PSF on the SAME galaxy rows, per seed pair (fixed/psfy6, ...), K-comb.
    Error = shared row bootstrap of the difference (+) per-flow scatter of the difference / sqrt K (+) selection-seed scatter;
    averaged over the solved pairs like the round row.  alpha g^2 cancels in the difference."""
    flows = parse(os.environ["FLOWS"]); K = len(flows)
    B.G_AXIS = 0
    out = {}
    for rp, vp in zip(BASE, VARIED):
        if not has(flows[0], vp, "full90k"):
            continue
        (cr, _, rr, pr), (cv, _, rv, pv) = load(flows, rp), load(flows, vp)
        com = np.intersect1d(rr, rv)
        dr = {f: restrict(rr, pr[f], com) for f in flows}; dv = {f: restrict(rv, pv[f], com) for f in flows}
        sr, nr, sv, nv = selmask(cr, com, "full90k"), nout(cr, "full90k"), selmask(cv, com, "full90k"), nout(cv, "full90k")
        tr = lambda p, s, fs: mean_terms([terms(f, p, "full90k", s)[0] for f in fs])
        d = lambda fs, s: solve(combine([dv[f] for f in fs]), sv, nv, tr(vp, s, fs), G2) - solve(combine([dr[f] for f in fs]), sr, nr, tr(rp, s, fs), G2)
        seeds = np.array([d(flows, s) for s in range(16)])                 # K-comb, per selection seed
        perf = np.array([np.mean([d([f], s) for s in range(4)], 0) for f in flows])
        bt = boot([(combine([dr[f] for f in flows]), sr, nr, tr(rp, 0, flows), G2, dr[flows[0]]["w"]),
                   (combine([dv[f] for f in flows]), sv, nv, tr(vp, 0, flows), G2, dv[flows[0]]["w"])], len(com))
        out[vp] = {"n_rows": int(len(com)), "delta": seeds.mean(0).tolist(), "e_rows": (bt[:, 1] - bt[:, 0]).std(0, ddof=1).tolist(),
                   "e_flow": (perf.std(0, ddof=1) / np.sqrt(K)).tolist(), "e_sel": (seeds.std(0, ddof=1) / 4).tolist()}
        print(f"{vp}-{rp}: " + "  ".join(f"{n} {1e3 * out[vp]['delta'][j]:+.3f} (rows {1e3 * out[vp]['e_rows'][j]:.3f}, flow "
              f"{1e3 * out[vp]['e_flow'][j]:.3f}, sel {1e3 * out[vp]['e_sel'][j]:.3f})" for j, n in enumerate(("m", "c1", "c2"))), flush=True)
    P = list(out); n = len(P)
    mean = np.mean([out[p]["delta"] for p in P], 0)
    er = np.sqrt(sum(np.square(out[p]["e_rows"]) for p in P)) / n
    ef = np.mean([out[p]["e_flow"] for p in P], 0)   # ponytail: flow scatter is shared across sets, not averaged down
    es = np.sqrt(sum(np.square(out[p]["e_sel"]) for p in P)) / n
    out["comb"] = {"pops": P, "delta": mean.tolist(), "err": np.sqrt(er ** 2 + ef ** 2 + es ** 2).tolist(),
                   "e_rows": er.tolist(), "e_flow": ef.tolist(), "e_sel": es.tolist()}
    json.dump(out, open(OUT, "w"), indent=1)
    print("comb varied - round x1e-3: " + "  ".join(f"{n} {1e3 * mean[j]:+.3f} +- {1e3 * out['comb']['err'][j]:.3f}"
                                                    for j, n in enumerate(("m", "c1", "c2"))) + f"\nwrote {OUT}\nCH3 ANALYSIS DONE")


def taper_check():
    flows = parse(os.environ["FLOWS"])
    B.G_AXIS = 0
    cat, own, common, per = load(flows, "fixed")
    comb = combine([per[f] for f in flows])
    m = {}
    for win, base in (("half", "half"), ("full90k", "full90k")):
        sel, no = selmask(cat, common, win), nout(cat, win)
        m[win] = [solve(comb, sel, no, mean_terms([terms(f, "fixed", base, s)[0] for f in flows]), G2)[0] for s in range(4)]
    sh, nh = selmask(cat, common, "half"), nout(cat, "half")
    sf, nf = selmask(cat, common, "full90k"), nout(cat, "full90k")
    bt = boot([(comb, sh, nh, mean_terms([terms(f, "fixed", "half", 0)[0] for f in flows]), G2, per[flows[0]]["w"]),
               (comb, sf, nf, mean_terms([terms(f, "fixed", "full90k", 0)[0] for f in flows]), G2, per[flows[0]]["w"])], len(common))
    res = {"m_half": float(np.mean(m["half"])), "m_full": float(np.mean(m["full90k"])),
           "delta": float(np.mean(m["half"]) - np.mean(m["full90k"])),
           "delta_err_rows": float(np.std(bt[:, 0, 0] - bt[:, 1, 0], ddof=1)),
           "delta_seed_sd": float(np.std(np.subtract(m["half"], m["full90k"]), ddof=1) / 2)}
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"taper: half {1e3 * res['m_half']:+.4f}  full {1e3 * res['m_full']:+.4f}  delta {1e3 * res['delta']:+.4f} +- "
          f"{1e3 * res['delta_err_rows']:.4f} (rows) e-3\nwrote {OUT}\nCH3 ANALYSIS DONE")


if __name__ == "__main__":   # importable (dev/diag_residual.py)
    {"main": main, "pair": pair, "taper": taper_check, "shift": shift}[MODE]()
