"""Offline re-solve of saved full1m runs with the selection-conditional likelihood.  (2026-10-24)
For every solve_<name>.log in each RUN dir: the flow's own P_s, Q_s, R_s and N_ns from the log, the window from the
log, the per-target Q/R and observed moments from the run's PQR.  m1 with bias.py's binomial term (eq. 45-46, must
reproduce the log) and with --selection-likelihood conditional, plus a paired bootstrap of (conditional - binomial).
Usage: python dev/resolve_conditional.py RUN [RUN ...]
"""
import glob, os, re, sys
sys.path.insert(0, ".")
import numpy as np
import bias as B

B.WINDOW_TAPER = (0.05, 150.0)
num = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
NB = 200
for run in sys.argv[1:]:
    z = np.load(f"{run}/desv_tnc15c_bw32_1m.npz")
    qr = {k: (z[f"{k}_q"], z[f"{k}_r"]) for k in ("plus", "minus")}
    fin, sane = B.sane_targets(qr); keep = fin & sane
    q = {a: (qr[a][0][keep], qr[a][1][keep]) for a in qr}
    obs = {a: z[f"obs_{a}"][keep] for a in ("plus", "minus")}
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, keep.sum(), keep.sum()) for _ in range(NB)]
    print(f"\n== {os.path.basename(run)}  ({keep.sum()} targets)")
    print(f"{'solve':>18s} {'log':>9s} {'binomial':>9s} {'conditional':>12s} {'cond - binom':>16s}  N_win/N_ns")
    for log in sorted(glob.glob(f"{run}/solve_*.log")):
        txt = open(log).read()
        if "P_s = " not in txt:
            continue
        ps = float(re.search(r"P_s = " + num, txt)[1])
        qs = np.array(re.search(r"Q_s = \(" + num + r", " + num, txt).groups(), float)
        rs = np.array(re.search(r"R_s = \[\[" + num + r", " + num + r"\], \[" + num + r", " + num, txt).groups(),
                      float).reshape(2, 2)
        nns = list(map(int, re.search(r"excluded \(drives the correction\): plus (\d+), minus (\d+)", txt).groups()))
        size = tuple(map(float, re.search(r"window: size \(" + num + r", " + num, txt).groups()))
        flux = tuple(map(float, re.search(r"flux \(" + num + r", " + num, txt).groups()))
        mlog = float(re.search(r"windowed, corrected: +m1 = " + num, txt)[1])
        sel = {a: B.window_mask(obs[a], size, flux) for a in obs}

        def m1(idx=slice(None)):
            s = (sel["plus"][idx], sel["minus"][idx])
            args = (q["plus"][0][idx], q["plus"][1][idx], q["minus"][0][idx], q["minus"][1][idx], 0.02)
            out = []
            for mode in ("binomial", "conditional"):
                B.SEL_LIKELIHOOD = mode
                out.append(B.bias(*args, sel=s, ns=((nns[0], ps, qs, rs), (nns[1], ps, qs, rs)))[0])
            B.SEL_LIKELIHOOD = "binomial"
            return out
        mb, mc = m1()
        d = np.array([np.subtract(*m1(b)[::-1]) for b in boot])
        nwin = float(np.sum(sel["plus"]))
        print(f"{os.path.basename(log)[6:-4]:>18s} {mlog:+9.5f} {mb:+9.5f} {mc:+12.5f} {mc - mb:+9.5f}+/-{d.std():.5f}"
              f"  {nwin:.0f}/{nns[0]}")
