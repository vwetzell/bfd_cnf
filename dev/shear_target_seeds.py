"""Are the shear stages' seed differences optimisation, or their TARGETS differing through each seed's own bulk score
in the noise-G term? (2026-10-31, scatter search).  Per window template: target er (dm_dg + noise-G with that seed's
frozen bulk score), the standalone shear stage's er, and their difference; seed-vs-first differences of both, by |e|.
Usage: python dev/shear_target_seeds.py TRAIN_DATA NOISE_G TAG:SEED [TAG:SEED ...]   (flows from $FLOWS_DIR)
"""
import os
import sys

import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
import bulk  # noqa: E402
import shear  # noqa: E402
from models.shear import dm_dg  # noqa: E402

TD, NG, SPECS = sys.argv[1], sys.argv[2], sys.argv[3:]
FL = os.path.expandvars(os.environ.get("FLOWS_DIR", "$SCRATCH/bfd_cnf_desv/flows"))
t = os.path.basename(TD).split("_")[-1][:-5]
m_all, q_all, _ = shear.load(TD)
cff = fitsio.read(TD, columns=["moments", "cov"])
cff = cff["cov"][bulk.physical(np.asarray(cff["moments"], np.float64)), 0]
rr = m_all[:, 1] / m_all[:, 0]
keep = np.asarray(bulk.selected(m_all, (1200.0, 1.5))) & (m_all[:, 0] >= 2200) & (m_all[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5)
idx = np.flatnonzero(keep)[:int(os.environ.get("N_TEMPLATES", 20000))]
m, q, cff = m_all[idx], q_all[idx], cff[idx]
e = np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
EB = [0, 0.05, 0.1, 0.15, 0.2, 0.3]
bins = [(e >= lo) & (e < hi) for lo, hi in zip(EB[:-1], EB[1:])]
er = lambda v: (v[:, 0, 2] + v[:, 1, 3]) / (2 * m[:, 1])
fmt = lambda x: " ".join(f"{x[w].mean():+.6f}" for w in bins) + f"   all {x.mean():+.6f}"
res = {}
print(f"{t}: {len(m)} window templates; |e| bins {EB}; raw dm_dg er {fmt(er(q))}")
for spec in SPECS:
    tag, s = spec.split(":")
    fl = bulk.load_flow(f"{FL}/shear_{tag}_{t}_s{s}.eqx", m_all[:20000], key=jr.key(0), shear=True)
    bij = fl.bijection.bijection.bijections
    tgt = q + shear.noise_g_term(shear.bulk_score(fl, jnp.asarray(m)), cff, NG)
    v = np.concatenate([np.asarray(jax.jit(jax.vmap(lambda x: dm_dg(bij[1], x, bij[0])[0]))(jnp.asarray(m[i:i + 2000], jnp.float32)),
                                   np.float64) for i in range(0, len(m), 2000)])
    res[s] = (er(tgt), er(v))
    print(f"s{s}: target {fmt(res[s][0])}\n     shear - target {fmt(res[s][1] - res[s][0])}")
ks = list(res)
for k in ks[1:]:
    print(f"s{k} - s{ks[0]}: target {fmt(res[k][0] - res[ks[0]][0])}\n               shear  {fmt(res[k][1] - res[ks[0]][1])}")
print("TARGET SEEDS DONE")
