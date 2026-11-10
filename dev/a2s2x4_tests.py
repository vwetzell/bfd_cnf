"""Offline follow-up tests on the a2s2x4 + J0 saved PQRs (2026-11-06, RESULTS 5.21).  CPU only, conditional likelihood
(the default; binomial moved the K-comb by 0.02e-3).  Same rows / loaders as dev/final_analysis_a2s2x4.py.
  win   window consistency + additive bias: corrected and uncorrected m1, c1, c2 in full90k / sel20k / cv6win for every
        flow and both K-combs, all on one shared row resample -> paired window differences and the size of the
        selection correction, with bootstrap errors (sd0 terms; full90k point values also with 16-seed-mean terms).
  band  paired decompositions, EXACT per row: for estimators A, B on the same rows and window,
          ghat_A - ghat_B = Rt_A^-1 sum_i [psi_i^A(ghat_B) - psi_i^B(ghat_B)],
          psi_i(g) = s_i (q_i + r_i g) - s_i (Q_s/P_s + K g),   K = R_s/P_s - Q_s Q_s^T / P_s^2,
        split into q / r / selection parts, binned by flux x size and by |e| (arm-mean observed moments).  Pairs:
        a2s2x4 - J0 (K-comb and per flow) and each a2s2x4 flow - the other three.  16-seed-mean terms.
  infl  galaxy-by-galaxy influence across the 8 flows: correlations, top-100 overlaps, the K-comb's top-100 rows
        removed from EVERY flow (exact re-solve; same shift everywhere = a target property), each flow's own top 100
        removed from the flow and from the K-comb (paired: the flow-specific part), and where the tail sits.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_si): python dev/a2s2x4_tests.py {win|band|infl} > $S/a2s2x4/test_<mode>.log
"""
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "dev")
import final_analysis_a2s2x4 as F  # noqa: E402

B = F.B
B.SEL_LIKELIHOOD = "conditional"
MODE = sys.argv[1]
if os.environ.get("SEL16"):   # sel20k / cv6win selection seeds 1-15 (dev/nersc/a2s2x4_sel16.sh, solved on fixed only)
    F.SEEDS.update(sel20k=range(16), cv6win=range(16))
    _terms = F.terms

    def _fixed_terms(flow, pop, win, seed):   # the terms are target-independent (fixeds4's sd0 = cache hits of fixed's)
        p = pop if os.path.exists(f"{F.RUNS[flow]}/{pop}/solve_{win}_sd{seed}.log") else "fixed"
        return _terms(flow, p, win, seed)
    F.terms = _fixed_terms
if os.environ.get("SPLIT"):   # the two strips cv6win drops from sel20k (dev/nersc/a2s2x4_split.sh, seeds 0-3, on fixed)
    F.WIN.update(small32=((2.2, 3.2), (2200.0, 20000.0)), faint3k=((2.2, 3.5), (3000.0, 20000.0)))
    F.SEEDS.update(small32=range(4), faint3k=range(4))
if os.environ.get("SCAN"):    # size-ceiling scan Mr/Mf 2.2-c x Mf 2200-20000 (dev/nersc/a2s2x4_scan.sh, seeds 0-3, on fixed)
    for c in (30, 31, 33, 34):
        F.WIN[f"c{c}"] = ((2.2, c / 10), (2200.0, 20000.0))
        F.SEEDS[f"c{c}"] = range(4)
A2, J0, ALL, BASE, G = F.A2, F.J0, F.A2 + F.J0, F.BASE, F.G2
lab = {f: ("a" if f in A2 else "j") + f.rsplit("_s", 1)[1] for f in ALL} | {"a2": "a2comb", "j0": "j0comb"}
FE, SE, EE = [2200, 4000, 8000, 20000, 90000], [2.2, 2.6, 3.0, 3.5], [0, 0.1, 0.2, 0.3, 0.5, 1.5]


def load(pop):
    cat = F.catalog(pop)
    own = {f: F.pqr(f, pop, cat) for f in ALL}
    common = np.array(sorted(set.intersection(*(set(i[F.finite(d)]) for i, d in own.values()))))
    per = {f: F.restrict(i, d, common) for f, (i, d) in own.items()}
    del cat["index"], own
    per["a2"], per["j0"] = F.combine([per[f] for f in A2]), F.combine([per[f] for f in J0])
    obs = 0.5 * (cat["plus"][common] + cat["minus"][common])
    print(f"{pop}: {len(common)} common rows", flush=True)
    return cat, common, per, obs


TF = A2 if os.environ.get("SEL16") else ALL   # flows with terms at every seed used (J0 has sel20k/cv6win sd0 only)


def terms_of(pop, win, seeds):
    t = {f: F.mean_terms([F.terms(f, pop, win, s)[0] for s in seeds]) for f in TF}
    t["a2"] = F.mean_terms([t[f] for f in A2])
    if TF is ALL:
        t["j0"] = F.mean_terms([t[f] for f in J0])
    return t


def sel_of(cat, common, win):
    return tuple(B.window_mask(cat[k][common], *F.WIN[win]) for k in F.ARMS), \
        tuple(cat["nout"][win][k] for k in F.ARMS)


def full(d, sel, t, c, corrected=True):
    """(m1, c1, c2) at row multiplicities c (bias.bootstrap's convention)."""
    ns = tuple(((c * d["w"] * (1 - s)).sum(),) + tuple(t) for s in sel) if corrected else None
    return np.array(B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], G, sel=tuple(c * s for s in sel), ns=ns))


def pooled(x):          # x: {pop: value or (NBOOT,) array} -> mean over pops
    return np.mean([x[p] for p in BASE], axis=0)


# --------------------------------------------------------------------------------------------------------------- win
if MODE == "win":
    EST = TF + (["a2", "j0"] if TF is ALL else ["a2"])
    pt, bt = {}, {}
    for pop in BASE:
        cat, common, per, obs = load(pop)
        n = len(common)
        for win in F.WIN:
            sel, nout = sel_of(cat, common, win)
            t0 = terms_of(pop, win, [0])
            t16 = terms_of(pop, win, F.SEEDS[win])
            for e in EST:
                pt[(pop, win, e, "corr")] = F.solve(per[e], sel, nout, t16[e])
                pt[(pop, win, e, "unc")] = np.array(B.bias(per[e]["plus_q"], per[e]["plus_r"], per[e]["minus_q"],
                                                           per[e]["minus_r"], G, sel=sel))
            for s in F.SEEDS[win]:           # per-seed solves: the selection-MC error, paired across windows by seed
                ts = terms_of(pop, win, [s])
                for e in EST:
                    pt[(pop, win, e, "sd", s)] = F.solve(per[e], sel, nout, ts[e])[0]
            rng = np.random.default_rng(0)       # SAME seed for every window -> windows paired
            reps = []
            for _ in range(F.NBOOT):
                c = np.bincount(rng.choice(n, n), minlength=n).astype(np.float64)
                reps.append([[full(per[e], sel, t0[e], c, k) for k in (True, False)] for e in EST])
            reps = np.array(reps)                # (NBOOT, est, corr/unc, 3)
            for i, e in enumerate(EST):
                bt[(pop, win, e, "corr")], bt[(pop, win, e, "unc")] = reps[:, i, 0], reps[:, i, 1]
            print(f"  {pop} {win} done", flush=True)
        del per
    P = lambda win, e, k, j=0: pooled({p: pt[(p, win, e, k)][j] for p in BASE})
    E = lambda f: np.std(pooled({p: f(p) for p in BASE}), ddof=1)       # bootstrap sd of a pooled replicate quantity
    W = list(F.WIN)
    print("\n=== corrected m1(0.02) per window (x1e-3, pooled fixed+fixeds4; full90k 16-seed terms, others sd0) "
          "+/- target (boot) ===")
    print(f"{'est':8s}" + "".join(f"{w:>18s}" for w in W))
    for e in EST:
        print(f"{lab[e]:8s}" + "".join(f"{1e3 * P(w, e, 'corr'):+10.3f} +/-{1e3 * E(lambda p: bt[(p, w, e, 'corr')][:, 0]):.3f}"
                                       for w in W))
    print("\n=== paired window differences of corrected m1(0.02) (x1e-3; alpha may differ by window: alpha 3 -> "
          "0.1 change in alpha = 0.04) ===")
    pairs = [("sel20k", "full90k"), ("cv6win", "full90k"), ("cv6win", "sel20k")]
    if "c30" in F.WIN:   # ceiling scan: adjacent ceilings, i.e. each 0.1 strip's contribution
        pairs = [("c31", "c30"), ("small32", "c31"), ("c33", "small32"), ("c34", "c33"), ("sel20k", "c34")]
    elif "small32" in F.WIN:   # small strip (Mr/Mf 3.2-3.5) and faint strip (Mf 2200-3000), each removed alone and after the other
        pairs = [("cv6win", "sel20k"), ("small32", "sel20k"), ("faint3k", "sel20k"), ("cv6win", "faint3k"), ("cv6win", "small32")]
    print(f"{'est':8s}" + "".join(f"{a + '-' + b:>22s}" for a, b in pairs))
    for e in EST:
        print(f"{lab[e]:8s}" + "".join(
            f"{1e3 * (P(a, e, 'corr') - P(b, e, 'corr')):+12.3f} +/-{1e3 * E(lambda p: bt[(p, a, e, 'corr')][:, 0] - bt[(p, b, e, 'corr')][:, 0]):.3f}"
            for a, b in pairs))
    if all(len(F.SEEDS[w]) > 1 for w in W):
        ser = lambda w, e: np.array([pooled({p: pt[(p, w, e, "sd", s)] for p in BASE}) for s in F.SEEDS[w]])
        print("\n=== with the selection-MC error (all seeds per window; differences on common seeds, paired): m1(0.02) and differences, "
              "x1e-3, +/- target (boot) +/- selection = total ===")
        print(f"{'est':8s}" + "".join(f"{w:>30s}" for w in W) + "".join(f"{a + '-' + b:>34s}" for a, b in pairs))
        for e in EST:
            row = ""
            for w in W:   # mean of the per-seed solves, selection error from their scatter
                tg, sl = E(lambda p: bt[(p, w, e, 'corr')][:, 0]), ser(w, e).std(ddof=1) / np.sqrt(len(F.SEEDS[w]))
                row += f"{1e3 * ser(w, e).mean():+8.3f} +/-{1e3 * tg:.3f} +/-{1e3 * sl:.3f} ={1e3 * np.hypot(tg, sl):.3f}"
            for a, b in pairs:   # on the seeds both windows have, paired by seed
                tg = E(lambda p: bt[(p, a, e, 'corr')][:, 0] - bt[(p, b, e, 'corr')][:, 0])
                n = min(len(F.SEEDS[a]), len(F.SEEDS[b]))
                dd = ser(a, e)[:n] - ser(b, e)[:n]
                sl, d = dd.std(ddof=1) / np.sqrt(n), dd.mean()
                row += f"{1e3 * d:+10.3f} +/-{1e3 * tg:.3f} +/-{1e3 * sl:.3f} ={1e3 * np.hypot(tg, sl):.3f} ({d / np.hypot(tg, sl):+.1f}s)"
            print(f"{lab[e]:8s}" + row)
        print("  per-seed selection sd of m1(0.02) (pooled pops, K-comb): " + "  ".join(
            f"{w} {1e3 * ser(w, 'a2').std(ddof=1):.3f}" for w in W))
    print("\n=== selection correction = corrected - uncorrected windowed m1(0.02) (x1e-3) ===")
    print(f"{'est':8s}" + "".join(f"{w:>18s}" for w in W))
    for e in EST:
        print(f"{lab[e]:8s}" + "".join(
            f"{1e3 * (P(w, e, 'corr') - P(w, e, 'unc')):+10.3f} +/-{1e3 * E(lambda p: bt[(p, w, e, 'corr')][:, 0] - bt[(p, w, e, 'unc')][:, 0]):.3f}"
            for w in W))
    print("\n=== additive bias c1, c2 (x1e-4, corrected; pooled; per pop in brackets) ===")
    for w in W:
        print(f"-- {w}")
        for e in EST:
            s = []
            for j, nm in ((1, "c1"), (2, "c2")):
                pp = ", ".join("%+.2f" % (1e4 * pt[(p, w, e, "corr")][j]) for p in BASE)
                s.append(f"{nm} {1e4 * P(w, e, 'corr', j):+6.2f} +/- {1e4 * E(lambda p: bt[(p, w, e, 'corr')][:, j]):.2f} [{pp}]")
            print(f"  {lab[e]:8s} " + "   ".join(s))

# -------------------------------------------------------------------------------------------------------------- band
if MODE == "band":
    PAIRS = [("a2", "j0")] + list(zip(A2, J0)) + [(f, "rest_" + f) for f in A2]
    acc = {}                                              # (pair, part) -> {pop: per-row contributions}, plus binning
    for pop in BASE:
        cat, common, per, obs = load(pop)
        sel, nout = sel_of(cat, common, "full90k")
        t = terms_of(pop, "full90k", F.SEEDS["full90k"])
        for f in A2:
            rest = [x for x in A2 if x != f]
            per["rest_" + f], t["rest_" + f] = F.combine([per[x] for x in rest]), F.mean_terms([t[x] for x in rest])
        fx = np.clip(np.digitize(obs[:, 0], FE) - 1, 0, 3)
        sz = np.clip(np.digitize(obs[:, 1] / obs[:, 0], SE) - 1, 0, 2)
        ee = np.clip(np.digitize(np.hypot(obs[:, 2], obs[:, 3]) / obs[:, 1], EE) - 1, 0, len(EE) - 2)
        acc[("bins", pop)] = (fx + 4 * sz, ee)
        for a, b in PAIRS:
            parts = {k: 0.0 for k in ("q", "r", "sel")}
            direct = F.solve(per[a], sel, nout, t[a])[0] - F.solve(per[b], sel, nout, t[b])[0]
            for k, s, sg in (("plus", sel[0], 1.0), ("minus", sel[1], -1.0)):
                out = {}
                for e in (a, b):
                    ps, qs, rs = t[e]
                    Kt, bb = rs / ps - np.outer(qs, qs) / ps ** 2, qs / ps
                    nw = s.sum()
                    Rt = -np.tensordot(s, per[e][f"{k}_r"], 1) + nw * Kt
                    out[e] = (Rt, np.linalg.solve(Rt, s @ per[e][f"{k}_q"] - nw * bb), Kt, bb)
                RtA, (gB, KB, bB), (KA, bA) = out[a][0], out[b][1:], out[a][2:]
                Rinv = np.linalg.inv(RtA)[0] * sg / (2 * G)       # row 0 of Rt_A^-1, times the m1 weight
                parts["q"] = parts["q"] + s * ((per[a][f"{k}_q"] - per[b][f"{k}_q"]) @ Rinv)
                parts["r"] = parts["r"] + s * (np.einsum("nab,b->na", per[a][f"{k}_r"] - per[b][f"{k}_r"], gB) @ Rinv)
                parts["sel"] = parts["sel"] - s * ((bA - bB + (KA - KB) @ gB) @ Rinv)
            tot = parts["q"] + parts["r"] + parts["sel"]
            assert abs(tot.sum() - direct) < 1e-6 + 1e-3 * abs(direct), (a, b, tot.sum(), direct)
            for k, v in parts.items():
                acc[((a, b), k, pop)] = v
        print(f"  {pop}: decompositions check against direct solves", flush=True)
        del per
    plab = lambda a, b: f"{lab[a]}-{lab[b]}" if not b.startswith("rest_") else f"{lab[a]}-rest"
    print("\n=== totals (x1e-3, pooled): pair = q + r + sel; first-order target error ===")
    for a, b in PAIRS:
        v = {k: pooled({p: acc[((a, b), k, p)].sum() for p in BASE}) for k in ("q", "r", "sel")}
        err = np.sqrt(sum(((acc[((a, b), "q", p)] + acc[((a, b), "r", p)] + acc[((a, b), "sel", p)]) ** 2).sum()
                          for p in BASE)) / len(BASE)
        print(f"  {plab(a, b):14s} total {1e3 * sum(v.values()):+.3f} +/- {1e3 * err:.3f}   q {1e3 * v['q']:+.3f}  "
              f"r {1e3 * v['r']:+.3f}  sel {1e3 * v['sel']:+.3f}")
    for nm, j, labs in (("flux x size (Mf 2.2-4k / 4-8k / 8-20k / 20-90k  x  Mr/Mf 2.2-2.6 / 2.6-3.0 / 3.0-3.5)", 0,
                         [f"{FE[i % 4] / 1e3:g}-{FE[i % 4 + 1] / 1e3:g}k x {SE[i // 4]}-{SE[i // 4 + 1]}" for i in range(12)]),
                        ("|e|", 1, [f"|e| {EE[i]}-{EE[i + 1]}" for i in range(len(EE) - 1)])):
        print(f"\n=== contributions by {nm} (x1e-3, pooled, +/- first-order target) ===")
        print(f"{'bin':22s}" + "".join(f"{plab(a, b):>16s}" for a, b in PAIRS))
        for i, lb in enumerate(labs):
            row = []
            for a, b in PAIRS:
                c = {p: (acc[((a, b), "q", p)] + acc[((a, b), "r", p)] + acc[((a, b), "sel", p)])[acc[("bins", p)][j] == i]
                     for p in BASE}
                row.append(f"{1e3 * pooled({p: c[p].sum() for p in BASE}):+8.3f}+/-{1e3 * np.sqrt(sum((c[p] ** 2).sum() for p in BASE)) / 2:.2f}")
            print(f"{lb:22s}" + "".join(f"{r:>16s}" for r in row))

# -------------------------------------------------------------------------------------------------------------- infl
if MODE == "infl":
    EST = ALL + ["a2", "j0"]
    NT = F.NTOP
    store = {}
    for pop in BASE:
        cat, common, per, obs = load(pop)
        n = len(common)
        sel, _ = sel_of(cat, common, "full90k")
        t = terms_of(pop, "full90k", F.SEEDS["full90k"])
        raw = {e: F.influence(per[e], sel, t[e]) for e in EST}
        cen = {e: raw[e] - raw[e].mean() for e in EST}
        top = {e: np.argsort(-np.abs(cen[e]))[:NT] for e in EST}
        one = np.ones(n)
        base = {e: F.solve_c(per[e], sel, t[e], one) for e in EST}

        def curve(e, rows):           # exact shift of e's m1 as rows[0..j) are removed, j = 0..NT
            c, out = one.copy(), [0.0]
            for r in rows:
                c[r] = 0.0
                out.append(F.solve_c(per[e], sel, t[e], c) - base[e])
            return np.array(out)
        store[pop] = dict(
            corr=np.corrcoef(np.array([cen[e] for e in EST])),
            overlap=np.array([[len(np.intersect1d(top[a], top[b])) for b in EST] for a in EST]),
            comb_rm={e: curve(e, top["a2"]) for e in EST},                       # K-comb's top rows out of everyone
            own_rm={f: (curve(f, top[f]), curve("a2", top[f])) for f in A2},     # flow's own rows: flow vs K-comb
            absc={e: np.abs(cen[e][top[e]]) for e in ["a2"] + A2},
            skew=float(((cen["a2"] / cen["a2"].std()) ** 3).mean()),
            share=[float((cen["a2"][np.argsort(-np.abs(cen["a2"]))[:k]] ** 2).sum() / (cen["a2"] ** 2).sum()) for k in (100, 1000)],
            tail=[obs[np.argsort(-cen["a2"])[:1000]], obs[np.argsort(cen["a2"])[:1000]], obs[sel[0] > 0.5]],
            top5=(common[top["a2"][:5]], 1e3 * raw["a2"][top["a2"][:5]]))
        print(f"  {pop} done", flush=True)
        del per
    print("\n=== influence correlation across rows (K-comb/flows, conditional, 16-seed terms; fixed / fixeds4) ===")
    print(f"{'':8s}" + "".join(f"{lab[e]:>13s}" for e in EST))
    for i, a in enumerate(EST):
        print(f"{lab[a]:8s}" + "".join(f"{store['fixed']['corr'][i, j]:6.2f}/{store['fixeds4']['corr'][i, j]:<6.2f}"
                                       for j in range(len(EST))))
    print(f"\n=== top-{NT} |influence| row overlaps (fixed / fixeds4) ===")
    print(f"{'':8s}" + "".join(f"{lab[e]:>9s}" for e in EST))
    for i, a in enumerate(EST):
        print(f"{lab[a]:8s}" + "".join(f"{store['fixed']['overlap'][i, j]:4d}/{store['fixeds4']['overlap'][i, j]:<4d}"
                                       for j in range(len(EST))))

    def pool_shift(get_abs, get_curve):     # pooled top-NT by |infl|/2 over both pops, exact per-pop curves
        allv = np.concatenate([get_abs(p) / 2 for p in BASE])
        cut = np.sort(allv)[-NT]
        nj = {p: int((get_abs(p) / 2 >= cut).sum()) for p in BASE}
        return np.mean([get_curve(p)[nj[p]] for p in BASE]), nj
    print(f"\n=== the K-comb's pooled top-{NT} rows removed from every estimator (x1e-3; same shift = target property) ===")
    for e in EST:
        sh, nj = pool_shift(lambda p: store[p]["absc"]["a2"], lambda p: store[p]["comb_rm"][e])
        print(f"  {lab[e]:8s} {1e3 * sh:+.3f}   ({nj['fixed']}/{nj['fixeds4']} rows)")
    print(f"\n=== each a2s2x4 flow's OWN pooled top-{NT} rows removed: flow, K-comb, flow-specific (flow - K-comb) ===")
    for f in A2:
        shf, nj = pool_shift(lambda p: store[p]["absc"][f], lambda p: store[p]["own_rm"][f][0])
        shc, _ = pool_shift(lambda p: store[p]["absc"][f], lambda p: store[p]["own_rm"][f][1])
        print(f"  {lab[f]:8s} flow {1e3 * shf:+.3f}   K-comb {1e3 * shc:+.3f}   flow-specific {1e3 * (shf - shc):+.3f}"
              f"   ({nj['fixed']}/{nj['fixeds4']} rows)")
    print("\n=== K-comb influence distribution and where its tails sit ===")
    for p in BASE:
        s = store[p]
        print(f"  {p}: skewness {s['skew']:+.1f}; top-100 / top-1000 |infl| rows carry {100 * s['share'][0]:.1f}% / "
              f"{100 * s['share'][1]:.1f}% of the variance; top-5 rows {s['top5'][0]} infl {np.round(s['top5'][1], 3)}")
        for nm, o in zip(("top-1000 positive", "top-1000 negative", "all in-window"), s["tail"]):
            print(f"      {nm:18s} median Mf {np.median(o[:, 0]):8.0f}  Mr/Mf {np.median(o[:, 1] / o[:, 0]):.3f}  "
                  f"|e| {np.median(np.hypot(o[:, 2], o[:, 3]) / o[:, 1]):.3f}  Mc/Mr {np.median(o[:, 4] / o[:, 1]):.3f}")

print(f"\nA2S2X4 TESTS {MODE} DONE")
