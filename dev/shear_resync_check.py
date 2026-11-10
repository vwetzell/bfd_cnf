"""Does the centroid graft's re-whitening change the frozen shear layer's response? (2026-10-31, scatter search)
centroid.py main calls bulk.sync_chart_constants(flow, m_train=ALL --train-data rows), recomputing the shear layer's
coefficient-net whitening (coeffs.u_mean/u_white); shear.py trained it with train_set[0] (the first 90%).  bias.py
loads the centroid checkpoint as is, so solves use the re-whitened layer, while the shear-stage checks (dmdg_seeds)
used the standalone shear checkpoints.  Per template (window, template cut): er = (dM1/dg1 + dM2/dg2) / (2 Mr) of
models.shear.dm_dg for (a) the standalone shear stage, (b) the same layer inside the centroid chain; by |e| bin.
Usage: python dev/shear_resync_check.py TRAIN_DATA TAG:SEED[:SHEAR_TAG] ...   (flows from $FLOWS_DIR; SHEAR_TAG default
bw32wgd, the frozen shear stage the centroid chain was grafted from)
"""
import os
import sys

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
import bulk  # noqa: E402
import shear  # noqa: E402
from models.shear import dm_dg  # noqa: E402

TD, SPECS = sys.argv[1], sys.argv[2:]
FL = os.path.expandvars(os.environ.get("FLOWS_DIR", "$SCRATCH/bfd_cnf_desv/flows"))
t = os.path.basename(TD).split("_")[-1][:-5]
m_all, _, _ = shear.load(TD)
rr = m_all[:, 1] / m_all[:, 0]
keep = np.asarray(bulk.selected(m_all, (1200.0, 1.5))) & (m_all[:, 0] >= 2200) & (m_all[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5)
m = m_all[np.flatnonzero(keep)[:int(os.environ.get("N_TEMPLATES", 20000))]]
e = np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
EB = [0, 0.05, 0.1, 0.15, 0.2, 0.3]
bins = [(e >= lo) & (e < hi) for lo, hi in zip(EB[:-1], EB[1:])]


def er(fl):
    bij = fl.bijection.bijection.bijections
    sh = [b for b in bij if type(b).__name__ == "ShearResponse"][0]
    q = np.concatenate([np.asarray(jax.jit(jax.vmap(lambda x: dm_dg(sh, x, bij[0])[0]))(jnp.asarray(m[i:i + 2000], jnp.float32)),
                                   np.float64) for i in range(0, len(m), 2000)])
    return (q[:, 0, 2] + q[:, 1, 3]) / (2 * m[:, 1]), sh


print(f"{t}: {len(m)} window templates;  |e| bins {EB}")
res = {}
for spec in SPECS:
    tag, s, stag = (spec.split(":") + ["bw32wgd"])[:3]
    sf = bulk.load_flow(f"{FL}/shear_{stag}_{t}_s{s}.eqx", m_all[:20000], key=jr.key(0), shear=True)
    cf = bulk.load_flow(f"{FL}/centroid_n15c_{tag}_{t}_s{s}.eqx", m_all[:20000], key=jr.key(0), shear=True, centroid=True)
    (a, sa), (b, sb) = er(sf), er(cf)
    du = float(jnp.max(jnp.abs(sa.coeffs.u_mean.tree - sb.coeffs.u_mean.tree))) if hasattr(sa.coeffs.u_mean, "tree") else float("nan")
    res[s] = (a, b)
    print(f"s{s}: standalone er " + " ".join(f"{a[w].mean():+.5f}" for w in bins)
          + f"\n     chain - standalone " + " ".join(f"{(b - a)[w].mean():+.6f}" for w in bins)
          + f"   (all {(b - a).mean():+.6f}; max |du_mean| {du:.2e})")
ks = list(res)
for k in ks[1:]:
    print(f"s{k} - s{ks[0]}: standalone " + " ".join(f"{(res[k][0] - res[ks[0]][0])[w].mean():+.6f}" for w in bins)
          + "\n          chain shear " + " ".join(f"{(res[k][1] - res[ks[0]][1])[w].mean():+.6f}" for w in bins))
print("RESYNC CHECK DONE")
