"""Paired chain shear response of two or more centroid-stage flows on the same templates (2026-10-30, scatter search).
dev/dmdg_seeds.py's quantity: per template m, the full chain's transport velocity at fixed latent,
v = d/dg T(T^-1(m; c(0)); c(g)) at g = 0, c = [g, the desv_fixed targets' Sigma_X]; er = (v[g1,M1] + v[g2,M2]) / (2 Mr).
Reports er per flow and the paired differences vs the FIRST flow by |e| bin, in the solve window and the hot region
(Mf 9k-20k, Mr/Mf 2.9-3.4), with standard errors over templates.  Delta m1 ~ 2.4 x (window-mean Delta er) (RESULTS 5.8).
Usage: python dev/resp_pair.py TRAIN_DATA FLOW_A FLOW_B [FLOW_C ...]   (env N_TEMPLATES, default 120000; SX_FROM)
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
NMAX = int(os.environ.get("N_TEMPLATES", 120000))
SXF = os.environ.get("SX_FROM", "../bfd_cnf_imsims/data/targets_bdg2w_g0_1m_desv_fixed.fits")
SXV = jnp.asarray(fitsio.read(SXF, rows=[0])["cov_odd"][0], jnp.float32)
m_all, _, _ = shear.load(TD)
rr = m_all[:, 1] / m_all[:, 0]
keep = np.asarray(bulk.selected(m_all, (1200.0, 1.5))) & (m_all[:, 0] >= 2200) & (m_all[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5)
m = m_all[np.flatnonzero(keep)[:NMAX]]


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


ers = [er_of(p) for p in FLOWS]
e = np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
EB = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.6]
regions = {"window": np.ones(len(m), bool),
           "hot": (m[:, 0] >= 9000) & (m[:, 0] < 20000) & (m[:, 1] / m[:, 0] >= 2.9) & (m[:, 1] / m[:, 0] < 3.4)}
for rn, rm in regions.items():
    bins = [rm & (e >= lo) & (e < hi) for lo, hi in zip(EB[:-1], EB[1:])]
    print(f"=== {rn} ({rm.sum()} templates)   |e| " + " ".join(f"{lo:.2f}-{hi:.2f}".rjust(10) for lo, hi in zip(EB[:-1], EB[1:]))
          + "      all")
    print(f"{'N':40s} " + " ".join(f"{b.sum():10d}" for b in bins))
    for p, x in zip(FLOWS, ers):
        print(f"{os.path.basename(p)[:40]:40s} " + " ".join(f"{x[b].mean():+10.4f}" for b in bins) + f" {x[rm].mean():+10.4f}")
    for p, x in zip(FLOWS[1:], ers[1:]):
        d = x - ers[0]
        print(f"{('- first: ' + os.path.basename(p))[:40]:40s} " + " ".join(f"{d[b].mean():+10.5f}" for b in bins)
              + f" {d[rm].mean():+10.5f}")
        print(f"{'   se':40s} " + " ".join(f"{d[b].std() / np.sqrt(max(b.sum(), 1)):10.5f}" for b in bins)
              + f" {d[rm].std() / np.sqrt(rm.sum()):10.5f}")
print("RESP PAIR DONE")
