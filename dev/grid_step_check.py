"""Paired grid-step comparison of the eq.-35 model (dev/target_noise_model.py SAVE= outputs on the same galaxies,
the same noise realisations and the same galaxy chunks): model(fine) / model(coarse) and each / targets, e1 flux at
each Mr/Mf ceiling and band masses, jackknife over the shared chunks.  (2026-10-17)
Usage: python dev/grid_step_check.py COARSE.npz FINE.npz"""
import sys
import numpy as np
NB, CEIL, H = 9, [3.0, 3.1, 3.2, 3.3, 3.4, 3.5], 0.02


def val(P, M, Z):
    band = np.stack([Z[:NB, 0] / Z[-1, 0], (P[:NB, 1] / P[:NB, 0] - M[:NB, 1] / M[:NB, 0]) / (2 * H)], 1)
    ceil = (P[NB:-1, 1] / P[-1, 0] - M[NB:-1, 1] / M[-1, 0]) / (2 * H)
    return np.concatenate([band.ravel(), ceil])


a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
n = len(a["tgt"])
for lab, x, y in (("fine / coarse", b["exact"], a["exact"]), ("coarse / targets", a["exact"], a["tgt"]),
                  ("fine / targets", b["exact"], b["tgt"])):
    X, Y = x.sum(0), y.sum(0)
    v = val(*X) / val(*Y)
    jk = np.array([val(*(X - x[i])) / val(*(Y - y[i])) for i in range(n)])
    e = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
    print(f"\n{lab}:  ceiling e1 flux " + "  ".join(f"{c}: {v[2 * NB + j]:.4f}+/-{e[2 * NB + j]:.4f}" for j, c in enumerate(CEIL)))
    print(f"   band mass    " + "  ".join(f"{v[2 * i]:.4f}+/-{e[2 * i]:.4f}" for i in range(NB)))
