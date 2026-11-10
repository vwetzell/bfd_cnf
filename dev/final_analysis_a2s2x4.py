"""FINAL_VALIDATION_RESULTS.md 5.21 a2s2x4 analysis (2026-11-06): gls4/ana/final_analysis_j0.py cut to this run.
  - 2 realisations (fixed, fixeds4); alpha FIXED at the local A2s value 3.06 +- 0.18 (stage 2 dropped, pre-agreed:
    local 3.06 vs J0 2.95 +- 0.18; the bar is J0's bootstrap);
  - both selection likelihoods (bias.SEL_LIKELIHOOD; the a2s2x4 logs are conditional, J0's binomial);
  - every solve on the rows ALL 8 flows (4 a2s2x4 + 4 J0, same template sets and seeds) integrated, so a2s2x4 - J0 is
    paired on the same galaxies, noise and resample;
  - target error from a row bootstrap of the K-comb (2 realisations give 1 dof), flow error sd/sqrt(K), selection from
    the 16 seeds, alpha;
  - decision rule's influence check: per a2s2x4 flow, the pooled (fixed + fixeds4) full90k sd0 m1 re-solved without its
    top-100 |first-order influence| rows (exact re-solve, bootstrap N_ns/N_win convention).
Usage (Perlmutter, from ~/git_repos/bfd_cnf_si): python dev/final_analysis_a2s2x4.py > $S/a2s2x4/analysis.log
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
D = f"{S}/data"
SETS = ["bdg2w_s7", "bdg2w20_s8", "bdg2w21_s9", "bdg2w22_s10"]
A2, J0 = [f"bw32o2_{s}" for s in SETS], [f"bw32j0_{s}" for s in SETS]
RUNS = {**{f: f"{S}/a2s2x4/runs/{f}" for f in A2}, **{f: f"{S}/j0/runs/{f}" for f in J0}}
K, BASE, LIKS = len(SETS), ["fixed", "fixeds4"], ("binomial", "conditional")
LOGLIK = {f: "conditional" for f in A2} | {f: "binomial" for f in J0}
WIN = {"full90k": ((2.2, 3.5), (2200.0, 90000.0)), "sel20k": ((2.2, 3.5), (2200.0, 20000.0)),
       "cv6win": ((2.2, 3.2), (3000.0, 20000.0))}
SEEDS = {"full90k": range(16), "sel20k": [0], "cv6win": [0]}
NBOOT, G2, ALPHA, ALPHA_E, NTOP = 200, 0.02, 3.06, 0.18, 100
B.WINDOW_TAPER, B.WINDOW_TAPER_M0, B.G_AXIS = (0.05, 150.0), None, 0
ARMS = ("plus", "minus")
f8 = lambda x: np.ascontiguousarray(np.asarray(x, np.float64))


def catalog(pop):
    files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{pop}"]
    rows = {k: fitsio.read(f"{D}/{v}.fits", columns=["moments", "badcenter"]) for k, v in files.items()}
    keep = np.ones(len(rows["plus"]), bool)
    for v in rows.values():
        keep &= ~v["badcenter"].astype(bool)
    c = {k: f8(rows[k]["moments"]) for k in ARMS}
    c["keep"], c["npop"] = keep, int(fitsio.read_header(f"{D}/{files['plus']}.fits", ext=1)["NPOP"])
    c["index"] = {r.tobytes(): i for i, r in enumerate(c["plus"])}
    c["nout"] = {w: {k: c["npop"] - round(float(B.window_mask(c[k][keep], *WIN[w]).sum())) for k in ARMS} for w in WIN}
    return c


def pqr(flow, pop, cat):
    z = np.load(f"{RUNS[flow]}/{pop}/desv_tnc15c_bw32_1m.npz")
    idx = np.array([cat["index"][r.tobytes()] for r in f8(z["obs_plus"])])
    assert np.array_equal(f8(z["obs_minus"]), cat["minus"][idx])
    d = {f"{k}_{x}": f8(z[f"{k}_{x}"]) for k in ARMS for x in "qr"}
    d["w"] = f8(z["prefilter_w"])
    return idx, d


def terms(flow, pop, win, seed):
    log = open(f"{RUNS[flow]}/{pop}/solve_{win}_sd{seed}.log").read()
    z = np.load(re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", log).group(1))
    m1 = float(re.search(r"windowed, corrected:\s+m1 = ([-+][\d.]+)", log).group(1))
    return (float(z["ps"]), f8(z["qs"]), f8(z["rs"])), m1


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


def solve(d, sel, nout, t):
    return np.array(B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], G2, sel=sel,
                           ns=tuple((n,) + tuple(t) for n in nout)))


def solve_c(d, sel, t, c):
    """bias.bootstrap's convention: row multiplicities c, N_ns = sum c w (1 - s) per arm."""
    return B.bias(d["plus_q"], d["plus_r"], d["minus_q"], d["minus_r"], G2, sel=tuple(c * s for s in sel),
                  ns=tuple(((c * d["w"] * (1 - s)).sum(),) + tuple(t) for s in sel))[0]


def influence(d, sel, t):
    """First-order d m1 / d c_i (c_i = row multiplicity) under B.SEL_LIKELIHOOD, in solve_c's convention."""
    ps, qs, rs = t
    out = 0.0
    for k, s, sg in (("plus", sel[0], 1.0), ("minus", sel[1], -1.0)):
        q, r, w = d[f"{k}_q"], d[f"{k}_r"], d["w"]
        if B.SEL_LIKELIHOOD == "conditional":
            n, A, b = s.sum(), rs / ps - np.outer(qs, qs) / ps ** 2, qs / ps
            dn = s
        else:
            n, A, b = (w * (1 - s)).sum(), np.outer(qs, qs) / (1 - ps) ** 2 + rs / (1 - ps), qs / (1 - ps)
            dn = w * (1 - s)
        Rt = -np.tensordot(s, r, 1) + n * A
        gh = np.linalg.solve(Rt, s @ q - n * b)
        v = s[:, None] * (q + np.einsum("nab,b->na", r, gh)) - dn[:, None] * (b + A @ gh)
        out = out + sg * np.linalg.solve(Rt, v.T)[0] / (2 * G2)
    return out


def main():
    res, check, boots, infl = {}, [], {}, {}
    for pop in BASE:
        cat = catalog(pop)
        own = {f: pqr(f, pop, cat) for f in A2 + J0}
        common = np.array(sorted(set.intersection(*(set(i[finite(d)]) for i, d in own.values()))))
        n_a2 = len(set.intersection(*(set(own[f][0][finite(own[f][1])]) for f in A2)))
        per = {f: restrict(i, d, common) for f, (i, d) in own.items()}
        del cat["index"]
        print(f"{pop}: {len(common)} rows integrated by all 8 flows ({n_a2} by the 4 a2s2x4 flows)", flush=True)
        for lik in LIKS:
            B.SEL_LIKELIHOOD = lik
            for win in WIN:
                sel = tuple(B.window_mask(cat[k][common], *WIN[win]) for k in ARMS)
                nout = tuple(cat["nout"][win][k] for k in ARMS)
                for s in SEEDS[win]:
                    ts = {f: terms(f, pop, win, s) for f in A2 + J0}
                    for f in A2 + J0:
                        if win == "full90k" and s == 0 and lik == LOGLIK[f]:   # bias.py's own number on the flow's own rows
                            i, d = own[f]
                            ok = finite(d)
                            sel_o = tuple(B.window_mask(cat[k][i[ok]], *WIN[win]) for k in ARMS)
                            check.append((f, pop, ts[f][1], solve({k: v[ok] for k, v in d.items()}, sel_o, nout, ts[f][0])[0]))
                        res[(lik, f, pop, win, s)] = solve(per[f], sel, nout, ts[f][0])
                    for tag, fl in (("a2", A2), ("j0", J0)):
                        res[(lik, tag, pop, win, s)] = solve(combine([per[f] for f in fl]), sel, nout,
                                                             mean_terms([ts[f][0] for f in fl]))
                if win != "full90k":
                    continue
                # paired row bootstrap at sd0: every flow and both K-combs on the SAME resample
                t0 = {f: terms(f, pop, win, 0)[0] for f in A2 + J0}
                cases = [(per[f], t0[f]) for f in A2 + J0] + [
                    (combine([per[f] for f in fl]), mean_terms([t0[f] for f in fl])) for fl in (A2, J0)]
                rng, n = np.random.default_rng(0), len(common)
                bt = []
                for _ in range(NBOOT):
                    c = np.bincount(rng.choice(n, n), minlength=n).astype(np.float64)
                    bt.append([solve_c(d, sel, t, c) for d, t in cases])
                boots[(lik, pop)] = np.array(bt)          # (NBOOT, 2K + 2): A2..., J0..., comb a2, comb j0
                # influence: exact shift of this pop's sd0 m1 when its top-j rows (by |infl - mean|) are removed, j = 0..NTOP
                for f in A2:
                    raw = influence(per[f], sel, t0[f])
                    e = raw - raw.mean()
                    top = np.argsort(-np.abs(e))[:NTOP]
                    c, base, shift = np.ones(n), solve_c(per[f], sel, t0[f], np.ones(n)), [0.0]
                    for j in top:
                        c[j] = 0.0
                        shift.append(solve_c(per[f], sel, t0[f], c) - base)
                    infl[(lik, f, pop)] = (np.abs(e[top]), np.array(shift), common[top[:5]], raw[top[:5]], -raw[top].sum())
            print(f"  {lik}: comb a2 full90k sd0 {1e3 * res[(lik, 'a2', pop, 'full90k', 0)][0]:+.3f}e-3, "
                  f"j0 {1e3 * res[(lik, 'j0', pop, 'full90k', 0)][0]:+.3f}e-3", flush=True)
        del cat, own, per

    dev = np.array([abs(a - b) for _, _, a, b in check])
    print(f"\nCHECK offline vs bias.py (full90k sd0, own rows, the log's own likelihood): max |diff| {dev.max():.2e} over "
          f"{len(check)} solves (logged to 5 decimals)")
    for f, p, a, b in check:
        if abs(a - b) > 1e-5:
            print(f"  MISMATCH {f} {p}: log {a:+.5f} offline {b:+.6f}")

    lab = {f: f"s{f.rsplit('_s', 1)[1]}" for f in A2 + J0} | {"a2": "K-comb", "j0": "K-comb"}
    mseed = lambda lik, f, p, w: np.mean([res[(lik, f, p, w, s)][0] for s in SEEDS[w]])
    ia2 = {f: i for i, f in enumerate(A2)} | {"a2": 2 * K}
    ij0 = {f: K + i for i, f in enumerate(J0)} | {"j0": 2 * K + 1}
    for lik in LIKS:
        print(f"\n################ selection likelihood: {lik} ################")
        for tag, fl in (("a2s2x4", A2 + ["a2"]), ("J0", J0 + ["j0"])):
            print(f"\n=== 1. {tag}: corrected m1 at g1 = +-0.02 (x1e-3; full90k = mean over 16 selection seeds) ===")
            for w in WIN:
                print(f"-- {w}\n{'pop':10s}" + "".join(f"{lab[f]:>9s}" for f in fl))
                for p in BASE:
                    print(f"{p:10s}" + "".join(f"{1e3 * mseed(lik, f, p, w):+9.3f}" for f in fl))
                print(f"{'mean':10s}" + "".join(f"{1e3 * np.mean([mseed(lik, f, p, w) for p in BASE]):+9.3f}" for f in fl))

        print(f"\n=== 3-4. a2s2x4 m1 at g -> 0 (full90k, alpha {ALPHA} +- {ALPHA_E}) and the error budget ===")
        m0 = {f: np.mean([mseed(lik, f, p, "full90k") for p in BASE]) - ALPHA * G2 ** 2 for f in A2 + J0 + ["a2", "j0"]}
        bsd = lambda i: np.sqrt(sum(np.var(boots[(lik, p)][:, i], ddof=1) for p in BASE)) / len(BASE)
        e_target = bsd(ia2["a2"])
        e_real = abs(np.diff([mseed(lik, "a2", p, "full90k") for p in BASE])[0]) / 2   # 1 dof, for comparison only
        sd_flow = np.std([m0[f] for f in A2], ddof=1)
        e_flow = sd_flow / np.sqrt(K)
        curve = np.array([np.mean([res[(lik, "a2", p, "full90k", s)][0] for p in BASE]) for s in range(16)])
        e_sel, e_alpha = curve.std(ddof=1) / 4, ALPHA_E * G2 ** 2
        e_tot = np.sqrt(e_target ** 2 + e_flow ** 2 + e_sel ** 2 + e_alpha ** 2)
        for f in A2:
            print(f"  {lab[f]:>6s}: m1(0.02) {1e3 * (m0[f] + ALPHA * G2 ** 2):+.3f}   m1(g->0) {1e3 * m0[f]:+.3f}   "
                  f"target (boot) +/- {1e3 * bsd(ia2[f]):.3f}")
        print(f"  K-comb m1(g->0) = {1e3 * m0['a2']:+.3f}  +/- {1e3 * e_target:.3f} (target, boot; realisation half-diff "
              f"{1e3 * e_real:.3f}) +/- {1e3 * e_flow:.3f} (flow) +/- {1e3 * e_sel:.3f} (selection) +/- {1e3 * e_alpha:.3f} "
              f"(alpha)  = +/- {1e3 * e_tot:.3f} total")
        print(f"  mean of per-flow m1(g->0) {1e3 * np.mean([m0[f] for f in A2]):+.3f}; flow-to-flow sd {1e3 * sd_flow:.3f} "
              f"per flow = the single-flow systematic")
        print(f"  RULE |m1| + 2 sigma = {1e3 * (abs(m0['a2']) + 2 * e_tot):.3f}e-3  (< 1.000: "
              f"{'PASS' if abs(m0['a2']) + 2 * e_tot < 1e-3 else 'FAIL'})")

        print("\n=== J0-paired: a2s2x4 - J0, same galaxies/noise/resample (full90k, 16-seed means, 2 pops; x1e-3) ===")
        for f, g in zip(A2 + ["a2"], J0 + ["j0"]):
            dlt = np.mean([mseed(lik, f, p, "full90k") - mseed(lik, g, p, "full90k") for p in BASE])
            e = np.sqrt(sum(np.var(boots[(lik, p)][:, ia2[f]] - boots[(lik, p)][:, ij0[g]], ddof=1) for p in BASE)) / 2
            print(f"  {lab[f]:>6s}: a2s2x4 {1e3 * (m0[f] + ALPHA * G2 ** 2):+.3f}  J0 {1e3 * (m0[g] + ALPHA * G2 ** 2):+.3f}"
                  f"  diff {1e3 * dlt:+.3f} +/- {1e3 * e:.3f} (target)")
        print(f"  J0 per-flow sd {1e3 * np.std([m0[f] for f in J0], ddof=1):.3f} vs a2s2x4 {1e3 * sd_flow:.3f}")

        print(f"\n=== influence: pooled sd0 m1 shift when each a2s2x4 flow's top-{NTOP} |influence| rows go (rule: <= 0.5e-3) ===")
        for f in A2:
            a = {p: infl[(lik, f, p)] for p in BASE}
            allv = np.concatenate([a[p][0] / len(BASE) for p in BASE])          # pooled m1 = mean over pops
            cut = np.sort(allv)[-NTOP]
            nj = {p: int((a[p][0] / len(BASE) >= cut).sum()) for p in BASE}
            sh = np.mean([a[p][1][nj[p]] for p in BASE])
            per_pop = "  ".join(f"{p} top-{NTOP} {1e3 * a[p][1][-1]:+.3f} (1st-order -sum infl {1e3 * a[p][4]:+.3f}; rows {a[p][2]} "
                                f"infl {np.round(1e3 * a[p][3], 3)})" for p in BASE)
            print(f"  {lab[f]:>6s}: pooled shift {1e3 * sh:+.3f}e-3 ({nj['fixed']}/{nj['fixeds4']} rows) "
                  f"{'PASS' if abs(sh) <= 0.5e-3 else 'FAIL'}\n          {per_pop}")

    print("\nA2S2X4 ANALYSIS DONE")


if __name__ == "__main__":
    main()
