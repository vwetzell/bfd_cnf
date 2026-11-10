"""Split a paired two-run window-dependence gap into target terms vs selection terms.  CPU.
(2026-10-18)  Two bias.py runs on the SAME targets (e.g. bdg2d vs bdg2n flows, fixed-condition 1M), each saved with
--save-pqr and re-solved per window.  m1 is recomputed for every (targets of run i, selection terms + N_ns of run j)
pair, so (window - sel20k) of A minus B splits into a target-term part (targets swapped, selection terms held) and a
selection-term part (selection terms swapped, targets held).  Paired galaxy bootstrap over rows kept in both runs.
Usage: PYTHONPATH=. JAX_PLATFORMS=cpu python dev/swap_sel_terms.py PQR_A LOGDIR_A PQR_B LOGDIR_B
"""
import re, sys, numpy as np, bias as B
B.WINDOW_TAPER = (0.05, 150.0)
num = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
W = {"sel20k": ((2.2, 3.5), (2200, 20000)), **{f"sz{c}": ((2.2, int(c) / 10), (2200, 20000)) for c in ("34", "33", "32", "31", "30")},
     "fl3k": ((2.2, 3.5), (3000, 20000)), "cv6win": ((2.2, 3.2), (3000, 20000))}
runs = [(sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])]
Z, K = [], []
for pqr, _ in runs:
    z = np.load(pqr); qr = {a: (z[f"{a}_q"], z[f"{a}_r"]) for a in ("plus", "minus")}
    f, s = B.sane_targets(qr); Z.append((z, qr)); K.append(f & s)
k = K[0] & K[1]
print(f"rows kept in both {k.sum()}, only A {(K[0] & ~k).sum()}, only B {(K[1] & ~k).sum()}")
setups = []
for (pqr, logs), (z, qr) in zip(runs, Z):
    q = {a: (qr[a][0][k], qr[a][1][k]) for a in qr}; st = {}
    for nm, (sz, fl) in W.items():
        t = open(f"{logs}/solve_{nm}_sd0.log").read()
        ps = float(re.search(r"P_s = " + num, t)[1]); qs = np.array(re.search(r"Q_s = \(" + num + r", " + num, t).groups(), float)
        rs = np.array(re.search(r"R_s = \[\[" + num + r", " + num + r"\], \[" + num + r", " + num, t).groups(), float).reshape(2, 2)
        n = list(map(int, re.search(r"excluded \(drives the correction\): plus (\d+), minus (\d+)", t).groups()))
        st[nm] = (tuple(B.window_mask(z[f"obs_{a}"], sz, fl)[k] for a in ("plus", "minus")), ((n[0], ps, qs, rs), (n[1], ps, qs, rs)))
    setups.append((q, st))


def m1(idx):
    out = {}
    for i in (0, 1):
        q = setups[i][0]
        for j in (0, 1):
            for nm in W:
                s_ = setups[i][1][nm][0]; ns = setups[j][1][nm][1]
                out[(i, j, nm)] = B.bias(q["plus"][0][idx], q["plus"][1][idx], q["minus"][0][idx], q["minus"][1][idx], 0.02,
                                         sel=(s_[0][idx], s_[1][idx]), ns=ns)[0]
    return out


N = int(k.sum()); pt = m1(np.arange(N))
rng = np.random.default_rng(0); bs = [m1(rng.integers(0, N, N)) for _ in range(100)]
for nm in W:
    t = setups[0][1][nm][1][0]; u = setups[1][1][nm][1][0]
    print(f"{nm:8s} A: N_ns {t[0]} P_s {t[1]:.4f} Q_s1 {t[2][0]:+.2e} R_s11 {t[3][0, 0]:+.5f} | "
          f"B: N_ns {u[0]} P_s {u[1]:.4f} Q_s1 {u[2][0]:+.2e} R_s11 {u[3][0, 0]:+.5f}")
dd = lambda r, a, b, nm: (r[a + (nm,)] - r[a + ("sel20k",)]) - (r[b + (nm,)] - r[b + ("sel20k",)])
print(f"\n(window - sel20k), A - B;  A = {runs[0][1]}, B = {runs[1][1]}")
cols = [("total", (0, 0), (1, 1)), ("targets|sel B", (0, 1), (1, 1)), ("targets|sel A", (0, 0), (1, 0)),
        ("sel terms|tgt A", (0, 0), (0, 1)), ("sel terms|tgt B", (1, 0), (1, 1))]
print(f"{'window':8s} " + " ".join(f"{c[0]:>18s}" for c in cols))
for nm in W:
    if nm == "sel20k":
        continue
    cells = []
    for _, a, b in cols:
        v = dd(pt, a, b, nm); e = np.std([dd(x, a, b, nm) for x in bs]); cells.append(f"{v:+.5f}+/-{e:.5f}")
    print(f"{nm:8s} " + " ".join(f"{c:>18s}" for c in cells))
