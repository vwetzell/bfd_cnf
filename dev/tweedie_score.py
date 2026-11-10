"""Tweedie test of the bulk's score at the size tail (2026-11-09 night, FINAL_VALIDATION_RESULTS.md "noise-G target").
bdg2nw's template noise is bdg2w's pixel field scaled by c = 0.1522 (<(Mf_w - Mf_nw)^2 / C_ff> = 0.7156 vs 0.7187), so
    E[n_w | m_w] = E[m_w - m_nw | m_w] / (1 - c)
is measured directly, and Tweedie says it equals -Sigma_m grad log p_w(m_w), p_w the noisy-template density = the bulk.
Per (Mf, Mr/Mf) cell and moment slot: measured <n_w> vs the bulk's -Sigma_m score, in units of the cell's mean sqrt(Sigma_kk).
A slot/cell where the bulk's prediction overshoots the measurement is where the noise-G term (G . score) over-corrects.
Usage: python dev/tweedie_score.py SHEAR_FLOW
"""
import sys

sys.path.insert(0, ".")
import numpy as np
import fitsio
import jax.numpy as jnp
import jax.random as jr
import bfd
import bulk
import shear

D = "../bfd_cnf_imsims/data/"
C = 0.1522
w = fitsio.read(D + "moments_bulgedisc_g2_bdg2w.fits", columns=["moments", "cov"])
mn = fitsio.read(D + "moments_bulgedisc_g2_bdg2nw.fits", columns=["moments"])["moments"].astype(np.float64)
m = w["moments"].astype(np.float64)
Mf, r = m[:, 0], m[:, 1] / m[:, 0]
FE, RE = [2200, 3500, 6000, 12000], [2.2, 2.4, 2.6, 2.8, 3.2, 3.5]
sel = (Mf > FE[0]) & (Mf < FE[-1]) & (r > RE[0]) & (r < RE[-1])
idx = np.flatnonzero(sel)
S = np.asarray(bfd.MomentCovariance.bulkUnpack(w["cov"][idx]), np.float64)
S = S[0] if S.ndim == 4 else S          # (n, 5, 5) even-moment covariance
assert S.shape[1:] == (5, 5), S.shape
flow = bulk.load_flow(sys.argv[1], shear.load(D + "moments_bulgedisc_g2_bdg2w.fits")[0], key=jr.key(0), shear=True)
sc = np.concatenate([np.asarray(shear.bulk_score(flow, jnp.asarray(m[idx[i:i + 50000]]))) for i in range(0, len(idx), 50000)])
pred = -np.einsum("nij,nj->ni", S, sc)                    # Tweedie: E[n | m_w]
meas = (m[idx] - mn[idx]) / (1.0 - C)
bf, br = np.digitize(Mf[idx], FE) - 1, np.digitize(r[idx], RE) - 1
names = ["Mf", "Mr", "M1", "M2", "Mc"]
rng = np.random.default_rng(0)
print("per cell: <n_w>/sigma measured vs bulk Tweedie prediction, slots Mf Mr Mc (spin-2 M1, M2 should be ~0); ratio pred/meas")
for i in range(3):
    for j in range(5):
        k = (bf == i) & (br == j)
        if k.sum() < 50:
            continue
        sig = np.sqrt(np.mean(S[k][:, [0, 1, 4], [0, 1, 4]], 0))
        out = []
        for s_, slot in enumerate((0, 1, 4)):
            a, b = meas[k, slot] / sig[s_], pred[k, slot] / sig[s_]
            bs = [a[t].mean() for t in (rng.integers(0, len(a), len(a)) for _ in range(200))]
            out.append(f"{names[slot]} {a.mean():+.4f}+-{np.std(bs):.4f} vs {b.mean():+.4f}")
        print(f"Mf {FE[i]}-{FE[i + 1]} r {RE[j]}-{RE[j + 1]} n {k.sum():5d}: " + " | ".join(out))
print("TWEEDIE DONE")
