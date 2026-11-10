"""Per-(Mf, Mr/Mf) cell read-out of dev/resp_vs_sigmax.py's OUT_size1.npz (2026-11-09 night): for each flow, at the base
size, 1e3 (<full flow>/<label> - 1) and the shear stage alone vs D0, with a template bootstrap.  Usage: python dev/resp_cells.py OUT_size1.npz"""
import sys
import numpy as np
z = np.load(sys.argv[1], allow_pickle=True)
m0 = z["m0"]; Mf, r = m0[:, 0], m0[:, 1] / m0[:, 0]
FE, RE = [2200, 3500, 6000, 12000], [2.2, 2.4, 2.6, 2.8, 3.2, 3.5]
rng = np.random.default_rng(0)
ref = str(z["names"][0])
for nm in z["names"]:
    full, L, sh, D0 = z[str(nm)][:4]
    print(f"== {nm}: 1e3 (<full>/<L> - 1)  |  shear stage vs D0  |  paired full - {ref} (/L), per cell")
    for i in range(3):
        row = []
        for j in range(5):
            k = np.flatnonzero((Mf > FE[i]) & (Mf < FE[i + 1]) & (r > RE[j]) & (r < RE[j + 1]))
            if len(k) < 30:
                row.append("   n/a   "); continue
            f = lambda a, b: 1e3 * (a[k].mean() / b[k].mean() - 1)
            bs = [1e3 * (full[k[b]].mean() / L[k[b]].mean() - 1) for b in (rng.integers(0, len(k), len(k)) for _ in range(200))]
            fr0 = z[ref][0]
            pd = 1e3 * (full[k] - fr0[k]).mean() / L[k].mean()
            pe = np.std([1e3 * (full[k[b]] - fr0[k[b]]).mean() / L[k[b]].mean() for b in (rng.integers(0, len(k), len(k)) for _ in range(200))])
            row.append(f"{f(full, L):+6.2f}+-{np.std(bs):4.2f} | {f(sh, D0):+6.2f} | vs {ref[:6]} {pd:+5.2f}+-{pe:4.2f}")
        print(f"  Mf {FE[i]}-{FE[i + 1]}: " + "   ".join(row))
