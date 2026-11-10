"""Are the bright-galaxy holes folds of the bulk's bending Spin2CouplingLayer?  (2026-10-29, CPU)

FINAL_VALIDATION_RESULTS.md 5.9: log P = -inf on an interval in |e| inside bulk.physical, finite on both sides.  The
only bulk layer with a free shape in |e| is the first EquivariantAutoregressiveLayer's Spin2CouplingLayer (bend=True):
T(q) = q exp(2 h(q)), log-det term log1p(2 q dh/dq) -- -inf/NaN wherever mono = 1 + 2 q dh/dq <= 0, which the free
parameterisation does not exclude (models/bijections.check_monotone).  Walks the data -> base chain of each frozen
bulk+shear flow at g = 0 (flow.bijection is Invert(Chain([chart, shear, *bulk])), so log_prob applies the chain's
`transform` in list order), recording each layer's log-det and, at the bend layer, mono at its own input.
(1) The |e| scans through the two galaxies: per point, log P, mono, and which layer (if any) is non-finite.
(2) Every flow in use, over all targets' observed moments (fixed realisation, both arms): fraction with log P = -inf,
    with mono <= 0, with mono < 0.1, and whether every -inf point is a fold (mono <= 0).
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/bend_fold_check.py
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
from models.bijections import EquivariantAutoregressiveLayer  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D, FL, FV = f"{S}/data", f"{S}/flows", f"{S}/final"
FLOWS = [("bdg2w20", 8), ("bdg2w20", 11), ("bdg2w20", 12), ("bdg2w22", 10), ("bdg2w22", 13), ("bdg2w22", 14),
         ("bdg2w21", 9), ("bdg2w", 7)]
GALS = {"fixed": 59240.26, "fixeds4": 42127.34}
SCAN = np.linspace(0.8, 1.2, 17)
CH = 8192


def walker(fl):
    chain = fl.bijection.bijection.bijections
    base = fl.base_dist

    def one(x):
        c = jnp.zeros(2)
        lads, mono = [], jnp.nan
        for lay in chain:
            if isinstance(lay, EquivariantAutoregressiveLayer) and lay.spin2.bend:
                x, l0 = lay.spin0.transform_and_log_det(x)
                q = x[3] ** 2 + x[4] ** 2
                mono = 1.0 + 2.0 * q * jax.grad(lambda t: lay.spin2._h(x, t))(q)
                x, l2 = lay.spin2.transform_and_log_det(x)
                lads.append(l0 + l2)
                continue
            try:
                x, l = lay.transform_and_log_det(x, c)
            except TypeError:
                x, l = lay.transform_and_log_det(x)
            lads.append(l)
        lads = jnp.stack(lads)
        return base.log_prob(x) + lads.sum(), mono, lads
    return jax.jit(jax.vmap(one)), [type(l).__name__ for l in chain]


def obs_of(pop, mf):
    z = np.load(f"{FV}/runs/bw32wgd_bdg2w20_s8/{pop}/desv_tnc15c_bw32_1m.npz")
    i = int(np.argmin(np.abs(z["moments"][:, 0] - mf)))
    return np.asarray(z["obs_plus"][i], np.float64)


z = np.load(f"{FV}/runs/bw32wgd_bdg2w20_s8/fixed/desv_tnc15c_bw32_1m.npz")
targets = np.concatenate([z["obs_plus"], z["obs_minus"]]).astype(np.float32)
for t, s in FLOWS:
    path = f"{FL}/shear_bw32wgd_{t}_s{s}.eqx"
    fl = bulk.load_flow(path, shear.load(f"{D}/moments_bulgedisc_g2_{t}.fits")[0][:20000], key=jr.key(0), shear=True)
    f, names = walker(fl)
    print(f"\n=== {t} s{s}  (chain: {' '.join(n[:12] for n in names)})", flush=True)
    for pop, mf in GALS.items():
        m = obs_of(pop, mf)
        pts = np.stack([np.r_[m[:2], m[2:4] * k, m[4]] for k in SCAN]).astype(np.float32)
        lp, mono, lads = (np.asarray(a) for a in f(jnp.asarray(pts)))
        ref = np.asarray(jax.vmap(lambda x: fl.log_prob(x, condition=jnp.zeros(2)))(jnp.asarray(pts)))
        bad = [",".join(names[j][:10] for j in np.flatnonzero(~np.isfinite(l))) or "-" for l in lads]
        print(f"  {pop} |e| scan  log P  " + " ".join(f"{v:7.1f}" for v in lp))
        print(f"  {'':16s}flow.lp " + " ".join(f"{v:7.1f}" for v in ref))
        print(f"  {'':16s}mono    " + " ".join(f"{v:7.3f}" for v in mono))
        print(f"  {'':16s}non-finite layer: " + " ".join(bad))
    out = [f(jnp.asarray(targets[i:i + CH])) for i in range(0, len(targets), CH)]
    lp = np.concatenate([np.asarray(o[0]) for o in out]); mono = np.concatenate([np.asarray(o[1]) for o in out])
    inf = ~np.isfinite(lp)
    print(f"  targets ({len(targets)} obs points): log P -inf {inf.mean():.2e} ({inf.sum()})   mono<=0 {np.mean(mono <= 0):.2e}   "
          f"mono<0.1 {np.mean(mono < 0.1):.2e}   -inf that are folds {np.mean(mono[inf] <= 0) if inf.any() else float('nan'):.3f}   "
          f"min mono {np.nanmin(mono):.3f}", flush=True)
print("\nFOLD CHECK DONE")
