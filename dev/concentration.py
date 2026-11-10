"""Concentration of a same-template-set seed difference in individual galaxies (2026-10-28).  CPU.

For a pair of flows A, B trained on the same templates (nested seed experiment), the first-order per-galaxy
contribution to m1(B) - m1(A) through the targets' Q, R (as dev/flow_diff_maps.py, reference = the pair mean):
  c_i = [R_tot^-1 w_i (dq_i + dr_i g_hat)]_plus,0 - [...]_minus,0, over 2g,   dq = q_B - q_A.
Reports per realisation: sum c (= target piece), top-k share and the sum left after dropping the top-k |c|, the
kurtosis of c, the 20 largest galaxies (Mf, Mr/Mf, |e|), and binned sums in (log Mf, Mr/Mf) and |e|.  Spike vs broad:
a spike problem leaves ~0 once a handful of galaxies are dropped; a broad shift survives dropping the top 1%.
Pairs: s11 - s8 (the large one, +2.8e-3) and controls s13 - s10, s12 - s8.
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/concentration.py
"""
import glob
import os
import re
import sys

import numpy as np
import fitsio

sys.path.insert(0, ".")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import bias as B  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D, FV = f"{S}/data", f"{S}/final"
POPS = ["fixed", "fixeds4"]
SIZE, FLUX, G = (2.2, 3.5), (2200.0, 90000.0), 0.02
B.WINDOW_TAPER, B.WINDOW_TAPER_M0, B.G_AXIS = (0.05, 150.0), None, 0
ARMS = ("plus", "minus")
PAIRS = [("bw32wgd_bdg2w20_s8", "bw32wgd_bdg2w20_s11"), ("bw32wgd_bdg2w22_s10", "bw32wgd_bdg2w22_s13"),
         ("bw32wgd_bdg2w20_s8", "bw32wgd_bdg2w20_s12")]
TOPK = [1, 10, 100, 1000, 10000]
FE = np.linspace(np.log10(2200), np.log10(9.0e4), 9)
RE = np.linspace(2.2, 3.5, 14)
EE = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01])
f8 = lambda x: np.ascontiguousarray(np.asarray(x, np.float64))


def rundir(flow, pop):
    for base in (f"{FV}/runs", f"{FV}/nested/runs"):
        if os.path.isdir(f"{base}/{flow}/{pop}"):
            return f"{base}/{flow}/{pop}"


def seed_mean_terms(flow, pop):
    ts = []
    for log in sorted(glob.glob(f"{rundir(flow, pop)}/solve_full90k_sd*.log")):
        z = np.load(re.search(r"selection terms: (?:cache hit|cached) (\S+\.npz)", open(log).read()).group(1))
        ts.append((float(z["ps"]), f8(z["qs"]), f8(z["rs"])))
    return tuple(np.mean([t[j] for t in ts], 0) for j in range(3))


out = {}
for pop in POPS:
    files = B.CATALOGS[f"bulgedisc_g2w_1m_desv_{pop}"]
    keep = np.ones(1000000, bool)
    for v in files.values():
        keep &= ~fitsio.read(f"{D}/{v}.fits", columns=["badcenter"])["badcenter"].astype(bool)
    npop = fitsio.read_header(f"{D}/{files['plus']}.fits", ext=1)["NPOP"]
    nout = {k: npop - round(float(B.window_mask(f8(fitsio.read(f"{D}/{files[k]}.fits", columns=["moments"])["moments"])[keep],
                                                SIZE, FLUX).sum())) for k in ARMS}
    for fa, fb in PAIRS:
        za, zb = (np.load(f"{rundir(f, pop)}/desv_tnc15c_bw32_1m.npz") for f in (fa, fb))
        ka, kb = ([r.tobytes() for r in f8(z["obs_plus"])] for z in (za, zb))
        pb = {k: i for i, k in enumerate(kb)}
        ia = np.array([i for i, k in enumerate(ka) if k in pb]); ib = np.array([pb[ka[i]] for i in ia])
        d = {f: {n: f8(z[n])[ix] for n in ("plus_q", "plus_r", "minus_q", "minus_r", "moments", "obs_plus", "obs_minus")}
             for f, z, ix in ((fa, za, ia), (fb, zb, ib))}
        assert np.array_equal(d[fa]["obs_minus"], d[fb]["obs_minus"]), "pair not row-aligned"
        w = {k: B.window_mask(d[fa][f"obs_{k}"], SIZE, FLUX) for k in ARMS}
        tm = tuple(0.5 * (a + b) for a, b in zip(seed_mean_terms(fa, pop), seed_mean_terms(fb, pop)))
        ps, qs, rs = tm
        a_q, a_r = qs / (1 - ps), np.outer(qs, qs) / (1 - ps) ** 2 + rs / (1 - ps)
        c = 0.0
        for k in ARMS:
            mq, mr = (0.5 * (d[fa][f"{k}_{n}"] + d[fb][f"{k}_{n}"]) for n in ("q", "r"))
            Rt = -np.tensordot(w[k], mr, 1) + nout[k] * a_r
            gh = np.linalg.solve(Rt, w[k] @ mq - nout[k] * a_q)
            dq, dr = d[fb][f"{k}_q"] - d[fa][f"{k}_q"], d[fb][f"{k}_r"] - d[fa][f"{k}_r"]
            per = w[k][:, None] * (dq + np.einsum("nab,b->na", dr, gh))
            c = c + (1 if k == "plus" else -1) * np.linalg.solve(Rt, per.T).T[:, 0] / (2 * G)
        out[(fa, fb, pop)] = (c, d[fa]["moments"])

name = lambda f: f.split("_")[-1]
for fa, fb in PAIRS:
    print(f"\n===== {name(fb)} - {name(fa)}  (x1e-3) =====")
    for pop in POPS:
        c, m = out[(fa, fb, pop)]
        nz = c[c != 0]
        o = np.argsort(-np.abs(c))
        tot = c.sum()
        kurt = np.mean((nz - nz.mean()) ** 4) / np.var(nz) ** 2
        print(f"{pop}: target piece {1e3 * tot:+.3f} over {len(nz)} in-window galaxies; kurtosis {kurt:.0f} (Gaussian 3)")
        print("  drop top-k |c|:  " + "  ".join(f"k={k}: left {1e3 * (tot - c[o[:k]].sum()):+.3f}" for k in TOPK))
        print("  top-k share:     " + "  ".join(f"k={k}: {c[o[:k]].sum() / tot:+.2f}" for k in TOPK))
        # sign-split: is the sum a net of large opposite contributions?
        print(f"  positive sum {1e3 * c[c > 0].sum():+.3f}, negative sum {1e3 * c[c < 0].sum():+.3f}; "
              f"rms per galaxy {1e3 * np.sqrt(np.mean(nz ** 2)):.4f}; sqrt(N)*rms {1e3 * np.sqrt(np.sum(nz ** 2)):.3f}")
        if (fa, fb) == PAIRS[0]:
            lf, rr, ee = np.log10(m[:, 0]), m[:, 1] / m[:, 0], np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
            print("  20 largest |c|:   c(e-3)   Mf      Mr/Mf  |e|")
            for i in o[:20]:
                print(f"                  {1e3 * c[i]:+.4f}  {m[i, 0]:7.0f}  {rr[i]:.3f}  {ee[i]:.3f}")
            H = np.zeros((len(FE) - 1, len(RE) - 1))
            i1, i2 = np.digitize(lf, FE) - 1, np.digitize(rr, RE) - 1
            ok = (i1 >= 0) & (i1 < len(FE) - 1) & (i2 >= 0) & (i2 < len(RE) - 1)
            np.add.at(H, (i1[ok], i2[ok]), c[ok])
            print("  binned sum (rows log10 Mf " + " ".join(f"{x:.2f}" for x in FE[:-1]) + "; cols Mr/Mf from 2.2 by 0.1):")
            for r in range(len(FE) - 1):
                print(f"    {FE[r]:.2f} " + " ".join(f"{1e3 * x:+6.3f}" for x in H[r]))
            ie = np.digitize(ee, EE) - 1
            print("  |e| bins: " + "  ".join(f"[{EE[j]:.1f},{EE[j + 1]:.1f}) {1e3 * c[ie == j].sum():+.3f}"
                                             for j in range(len(EE) - 1)))
            np.savez(f"{FV}/nested/concentration_{name(fb)}_{name(fa)}_{pop}.npz", c=c, moments=m)
print("\nCONCENTRATION DONE")
