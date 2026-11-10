"""Shear-stage misfit maps and paired seed differences (2026-10-31, FINAL_VALIDATION_RESULTS 5.17).
er = (v[g1,M1] + v[g2,M2]) / (2 Mr) of each standalone shear stage (models.shear.dm_dg) minus its own target's (dm_dg +
noise-G with the stage's own bulk score), per window template, by flux x |e|, in-sample (training rows) and held out
(last 10%); val NLL (shear.val_nll, fixed key).  Then B - A for each consecutive pair of flows on the command line.
Usage: python dev/shear_misfit_pairs.py TRAIN_DATA NOISE_G A1.eqx B1.eqx [A2.eqx B2.eqx ...]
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

TD, NG, FLOWS = sys.argv[1], sys.argv[2], sys.argv[3:]
CUT, NT = (1200.0, 1.5), 40000
FE = np.array([2200, 4000, 7000, 12000, 20000, 40000, 90001.0])
EE = np.array([0, 0.1, 0.2, 0.3, 0.5])
m_all, q_all, r_all = shear.load(TD)
t_ = fitsio.read(TD, columns=["moments", "cov"])
cff = t_["cov"][bulk.physical(np.asarray(t_["moments"], np.float64)), 0]
n_train = int(0.9 * len(m_all))
rr = m_all[:, 1] / m_all[:, 0]
win = np.asarray(bulk.selected(m_all, CUT)) & (m_all[:, 0] >= 2200) & (m_all[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5)
sets = {"in": np.flatnonzero(win[:n_train])[:NT], "out": n_train + np.flatnonzero(win[n_train:])[:NT]}
er = lambda v, m: (v[:, 0, 2] + v[:, 1, 3]) / (2 * m[:, 1])


def cells(m):
    e = np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
    return ({"window": np.ones(len(m), bool), "bright-round": (m[:, 0] >= 7000) & (e < 0.2),
             "bright-ellip": (m[:, 0] >= 7000) & (e >= 0.3) & (e < 0.5), "Mf4000-round": (m[:, 0] >= 4000) & (m[:, 0] < 7000) & (e < 0.2),
             "faint-ellip": (m[:, 0] < 4000) & (e >= 0.3) & (e < 0.5)}, np.digitize(m[:, 0], FE) - 1, np.digitize(e, EE) - 1)


res = {}
for path in FLOWS:
    fl = bulk.load_flow(path, m_all[:20000], key=jr.key(0), shear=True)
    bij = fl.bijection.bijection.bijections
    f = jax.jit(jax.vmap(lambda x: dm_dg(bij[1], x, bij[0])[0]))
    out = {}
    for lab, ix in sets.items():
        m = m_all[ix]
        tgt = q_all[ix] + shear.noise_g_term(shear.bulk_score(fl, jnp.asarray(m)), cff[ix], NG)
        v = np.concatenate([np.asarray(f(jnp.asarray(m[i:i + 2000], jnp.float32)), np.float64) for i in range(0, len(m), 2000)])
        out[lab] = er(v, m) - er(tgt, m)
    va = slice(n_train, n_train + 20000)
    d_ = shear.noise_g_term(shear.bulk_score(fl, jnp.asarray(m_all[va])), cff[va], NG)
    d_ = np.where(np.asarray(bulk.selected(m_all[va], CUT))[:, None, None], d_, 0.0)
    nll = shear.val_nll(fl, (jnp.asarray(m_all[va]), jnp.asarray(q_all[va] + d_), jnp.asarray(r_all[va])), jr.key(7), cut=CUT)
    res[path] = out
    c, ib, ie = cells(m_all[sets["in"]])
    co, _, _ = cells(m_all[sets["out"]])
    print(f"\n{os.path.basename(path)}: val NLL {nll:.5f}; misfit x1e-4 in / out: " +
          "  ".join(f"{k} {1e4 * out['in'][c[k]].mean():+6.1f}/{1e4 * out['out'][co[k]].mean():+6.1f}" for k in c), flush=True)
    for j in range(len(FE) - 1):
        print(f"   Mf {int(FE[j]):>6d}  " + " ".join(f"{1e4 * out['in'][(ib == j) & (ie == q)].mean():+7.1f}" for q in range(len(EE) - 1)))
for a, b in zip(FLOWS[0::2], FLOWS[1::2]):
    print(f"\n===== {os.path.basename(b)} - {os.path.basename(a)}, x1e-4 =====")
    for lab in ("in", "out"):
        d = res[b][lab] - res[a][lab]
        c, ib, ie = cells(m_all[sets[lab]])
        print(f"  {lab}: " + "  ".join(f"{k} {1e4 * d[c[k]].mean():+6.2f} [{1e4 * d[c[k]].std() / np.sqrt(c[k].sum()):.2f}]" for k in c))
        if lab == "in":
            for j in range(len(FE) - 1):
                print(f"     Mf {int(FE[j]):>6d}  " + " ".join(f"{1e4 * d[(ib == j) & (ie == q)].mean():+7.1f}" for q in range(len(EE) - 1)))
print("\nMISFIT PAIRS DONE")
