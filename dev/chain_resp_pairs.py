"""Paired full-chain e-response maps of centroid-stage flows on the same templates (2026-10-31, FINAL_VALIDATION 5.17).
dev/resp_pair.py's quantity -- per window template m, the chain's transport velocity at fixed latent, v = d/dg
T(T^-1(m; c(0)); c(g)), c = [g, the desv_fixed targets' Sigma_X], er = (v[g1,M1] + v[g2,M2]) / (2 Mr) -- but binned
flux x |e| like dev/shear_misfit_pairs.py, so a tilt that cancels in the window mean shows.  B - A for each
consecutive pair on the command line, with paired standard errors.
Usage: python dev/chain_resp_pairs.py TRAIN_DATA A1.eqx B1.eqx [A2.eqx B2.eqx ...]   (env N_TEMPLATES, SX_FROM)
"""
import os
import sys

import equinox as eqx
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
import bias as B  # noqa: E402
import bulk  # noqa: E402
import shear  # noqa: E402

TD, FLOWS = sys.argv[1], sys.argv[2:]
NT = int(os.environ.get("N_TEMPLATES", 40000))
SXF = os.environ.get("SX_FROM", "../bfd_cnf_imsims/data/targets_bdg2w_g0_1m_desv_fixed.fits")
SXV = jnp.asarray(fitsio.read(SXF, rows=[0])["cov_odd"][0], jnp.float32)
FE = np.array([2200, 4000, 7000, 12000, 20000, 40000, 90001.0])
EE = np.array([0, 0.1, 0.2, 0.3, 0.5])
m_all, _, _ = shear.load(TD)
rr = m_all[:, 1] / m_all[:, 0]
keep = np.asarray(bulk.selected(m_all, (1200.0, 1.5))) & (m_all[:, 0] >= 2200) & (m_all[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5)
m = m_all[np.flatnonzero(keep)[:NT]]
e = np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
ib, ie = np.digitize(m[:, 0], FE) - 1, np.digitize(e, EE) - 1
cells = {"window": np.ones(len(m), bool), "bright-round": (m[:, 0] >= 7000) & (e < 0.2),
         "bright-ellip": (m[:, 0] >= 7000) & (e >= 0.3) & (e < 0.5), "Mf4000-round": (m[:, 0] >= 4000) & (m[:, 0] < 7000) & (e < 0.2),
         "faint-round": (m[:, 0] < 4000) & (e < 0.2)}


def er_of(path):
    fl = bulk.load_flow(path, m_all[:20000], key=jr.key(0), shear=True, centroid=True)
    bij = fl.bijection
    cond = lambda g: B.condition(g, SXV)

    def one(mi):
        z = bij.inverse(mi, cond(jnp.zeros(2)))
        return jax.jacfwd(lambda g: bij.transform(z, cond(g)))(jnp.zeros(2)).T
    f = eqx.filter_jit(jax.vmap(one))
    v = np.concatenate([np.asarray(f(jnp.asarray(m[i:i + 4096], jnp.float32)), np.float64) for i in range(0, len(m), 4096)])
    return (v[:, 0, 2] + v[:, 1, 3]) / (2 * m[:, 1])


ers = {p: er_of(p) for p in FLOWS}
print(f"{len(m)} window templates; mean er {np.mean(ers[FLOWS[0]]):+.4f}")
for a, b in zip(FLOWS[0::2], FLOWS[1::2]):
    d = ers[b] - ers[a]
    print(f"\n===== {os.path.basename(b)} - {os.path.basename(a)}, d er x1e-4 =====")
    print("  " + "  ".join(f"{k} {1e4 * d[c].mean():+6.2f} [{1e4 * d[c].std() / np.sqrt(c.sum()):.2f}]" for k, c in cells.items()))
    for j in range(len(FE) - 1):
        print(f"     Mf {int(FE[j]):>6d}  " + " ".join(f"{1e4 * d[(ib == j) & (ie == q)].mean():+7.1f}" for q in range(len(EE) - 1)))
    print(f"  cell rms {1e4 * np.sqrt(np.mean([d[(ib == j) & (ie == q)].mean() ** 2 for j in range(len(FE) - 1) for q in range(len(EE) - 1)])):.2f}")
print("\nCHAIN PAIRS DONE")
