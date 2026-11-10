"""Truth-free decomposition of corrected m per window (RESIDUAL_DERIVATION.md eqs. 1-3, conditional likelihood), a2s2x4 flows
on fixed + fixeds4, from the saved PQRs and seed-mean selection terms (2026-11-06, RESULTS 5.21).  CPU.
Conditional likelihood, first order in the model's log-density error eps (Q_s = 0, isotropic window):
    m_S = -[<q eps_g> + <(R/P) eps> - R_s dP_s/P_s] / <q^2>,     <X> = int W P X  (per galaxy of the population)
each piece measured without truth:
    score:    alignment a = A / sum W q~^2 - 1 = -(<q eps_g> + <eps_g^2>)/<q^2>,  A = (sum W q~|+g - sum W q~|-g)/2g
    density:  Delta_F = sum W (q~^2 + r~)/N_pop - R~_s = -<(R/P) eps>          (selection Fisher identity)
    norm:     dP_s/P_s = P~_s (flow) / P_s(empirical: sum W over the catalog / N_pop) - 1
so m_pred = a + Delta_F/<q^2> + R_s dP_s/(P_s <q^2>)  (+ <eps_g^2>/<q^2>, second order, dropped).  The importance-sampling
inflation of q~^2 enters a and Delta_F with opposite signs and cancels in m_pred.  Compared with each window's measured m.
Usage (Perlmutter, ~/git_repos/bfd_cnf_si): python dev/a2s2x4_diag.py > $S/a2s2x4/diag.log"""
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "dev")
import final_analysis_a2s2x4 as F  # noqa: E402

B = F.B
B.SEL_LIKELIHOOD = "conditional"
F.WIN.update(small32=((2.2, 3.2), (2200.0, 20000.0)), faint3k=((2.2, 3.5), (3000.0, 20000.0)))
SEEDS = {"full90k": range(16), "sel20k": range(16), "cv6win": range(16), "small32": range(4), "faint3k": range(4)}
if os.environ.get("SCAN"):    # size-ceiling scan (dev/nersc/a2s2x4_scan.sh)
    for c in (30, 31, 33, 34):
        F.WIN[f"c{c}"] = ((2.2, c / 10), (2200.0, 20000.0))
        SEEDS[f"c{c}"] = range(4)
G = F.G2


def terms(f, pop, w):   # fixeds4 reuses fixed's (target-independent) terms where its own logs do not exist
    p = pop if os.path.exists(f"{F.RUNS[f]}/{pop}/solve_{w}_sd{SEEDS[w][-1]}.log") else "fixed"
    return F.mean_terms([F.terms(f, p, w, s)[0] for s in SEEDS[w]])


acc = {}
for pop in F.BASE:
    cat = F.catalog(pop)
    own = {f: F.pqr(f, pop, cat) for f in F.A2}
    common = np.array(sorted(set.intersection(*(set(i[F.finite(d)]) for i, d in own.values()))))
    per = {f: F.restrict(i, d, common) for f, (i, d) in own.items()}
    per["comb"] = F.combine([per[f] for f in F.A2])
    for w in F.WIN:
        sel = {k: B.window_mask(cat[k][common], *F.WIN[w]) for k in F.ARMS}
        nwin_cat = np.mean([float(B.window_mask(cat[k][cat["keep"]], *F.WIN[w]).sum()) for k in F.ARMS])
        ps_emp = nwin_cat / cat["npop"]
        tt = {f: terms(f, pop, w) for f in F.A2}
        tt["comb"] = F.mean_terms(list(tt.values()))
        for e in F.A2 + ["comb"]:
            d, (ps, qs, rs) = per[e], tt[e]
            sq = 0.5 * sum((sel[k] * d[f"{k}_q"][:, 0] ** 2).sum() for k in F.ARMS)
            sqr = 0.5 * sum((sel[k] * (d[f"{k}_q"][:, 0] ** 2 + d[f"{k}_r"][:, 0, 0])).sum() for k in F.ARMS)
            A = ((sel["plus"] * d["plus_q"][:, 0]).sum() - (sel["minus"] * d["minus_q"][:, 0]).sum()) / (2 * G)
            m = F.solve(d, (sel["plus"], sel["minus"]), (0, 0), (ps, qs, rs))[0]
            acc[(pop, w, e)] = dict(q2=sq / cat["npop"], a=A / sq - 1, dF=sqr / cat["npop"] - rs[0, 0], rs=rs[0, 0],
                                    dps=ps / ps_emp - 1, ps=ps, m=m)
    print(f"{pop} done", flush=True)
    del cat, own, per

print("\n=== per window, pooled fixed + fixeds4 (x1e-3 unless noted): measured m1(0.02) and the truth-free decomposition ===")
print("    m_pred = score a + density Delta_F/<q^2> + norm R_s dP_s/(P_s <q^2>)")
for e in F.A2 + ["comb"]:
    print(f"-- {e}")
    for w in F.WIN:
        v = {k: np.mean([acc[(p, w, e)][k] for p in F.BASE]) for k in acc[(F.BASE[0], w, e)]}
        dens, norm_ = v["dF"] / v["q2"], v["rs"] * v["dps"] / v["q2"]
        pred = v["a"] + dens + norm_
        print(f"  {w:8s} m {1e3 * v['m']:+7.3f}   pred {1e3 * pred:+8.3f} = score {1e3 * v['a']:+8.3f} + density {1e3 * dens:+8.3f}"
              f" + norm {1e3 * norm_:+7.3f}   [<q^2> {v['q2']:.4f}  Delta_F {v['dF']:+.5f}  R_s {v['rs']:.4f}  P_s {v['ps']:.4f}"
              f"  dP_s/P_s {1e3 * v['dps']:+.2f}e-3]")
for e in ["comb"]:
    g = lambda w, k: np.mean([acc[(p, w, e)][k] for p in F.BASE])
    print(f"\n  K-comb small32 - sel20k: m {1e3 * (g('small32', 'm') - g('sel20k', 'm')):+.3f}   score "
          f"{1e3 * (g('small32', 'a') - g('sel20k', 'a')):+.3f}   density "
          f"{1e3 * (g('small32', 'dF') / g('small32', 'q2') - g('sel20k', 'dF') / g('sel20k', 'q2')):+.3f}   norm "
          f"{1e3 * (g('small32', 'rs') * g('small32', 'dps') / g('small32', 'q2') - g('sel20k', 'rs') * g('sel20k', 'dps') / g('sel20k', 'q2')):+.3f}")
if "c30" in F.WIN:   # each 0.1 strip's numerator per unit of its Fisher information (additive in W)
    ladder = ["c30", "c31", "small32", "c33", "c34", "sel20k"]
    print("\n=== ceiling ladder (Mf 2200-20000): m(c) and each 0.1 strip's local m = d(m <q^2>)/d<q^2> (x1e-3) ===")
    for e in F.A2 + ["comb"]:
        g = lambda w, k: np.mean([acc[(p, w, e)][k] for p in F.BASE])
        num = lambda w: (g(w, "a") * g(w, "q2") + g(w, "dF") + g(w, "rs") * g(w, "dps"))   # = m_pred <q^2>
        row = "  ".join(f"{w} {1e3 * g(w, 'm'):+.2f}" for w in ladder)
        loc = "  ".join(f"{a}->{b} {1e3 * (num(b) - num(a)) / (g(b, 'q2') - g(a, 'q2')):+.1f} (score "
                        f"{1e3 * (g(b, 'a') * g(b, 'q2') - g(a, 'a') * g(a, 'q2')) / (g(b, 'q2') - g(a, 'q2')):+.1f}, dens "
                        f"{1e3 * (g(b, 'dF') - g(a, 'dF')) / (g(b, 'q2') - g(a, 'q2')):+.1f})" for a, b in zip(ladder, ladder[1:]))
        print(f"-- {e}: m(c): {row}\n   local: {loc}")
print("DIAG DONE")
