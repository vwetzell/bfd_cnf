"""Numerical check of shear.qs_from_parts / qs_path_loss_analytic against the autodiff qs_of / qs_path_loss on a
real trained shear-stage flow (2026-10-30).  float64 throughout (flow leaves cast), so agreement is judged at
roundoff, not float32 noise.  Also per-template scatter of ls: analytic (deterministic) vs random directions.
Usage: python dev/qs_analytic_numcheck.py [FLOW] [DATA]
"""
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
import bulk  # noqa: E402
import shear  # noqa: E402

FLOW = sys.argv[1] if len(sys.argv) > 1 else "flows/shear_bw32wgdn_bdg2w20_s8.eqx"
DATA = sys.argv[2] if len(sys.argv) > 2 else "../bfd_cnf_imsims/data/moments_bulgedisc_g2_bdg2w20.fits"
N = 256

m, q, r = shear.load(DATA)
fl = bulk.load_flow(FLOW, m[:20000], key=jr.key(0), shear=True)   # float32 on disk: load, THEN go to float64
jax.config.update("jax_enable_x64", True)
fl = jax.tree.map(lambda a: a.astype(jnp.float64) if eqx.is_inexact_array(a) else a, fl)
rows = np.random.default_rng(1).choice(len(m), N, replace=False)
m, q, r = (jnp.asarray(a[rows], jnp.float64) for a in (m, q, r))
lp = lambda x, g: fl.log_prob(x, condition=g)
layer, chart, L = shear._shear_layer(fl), shear._chart(fl), shear.bulk_logp_chart(fl)

# 1. Q, S at the template points
Qd, Sd = jax.jit(jax.vmap(lambda x: shear.qs_of(lp, x)))(m)
Qa, Sa = jax.jit(jax.vmap(lambda x: shear.qs_from_parts(layer, chart.transform(x), jax.grad(L)(chart.transform(x)),
                                                        jax.hessian(L)(chart.transform(x)))))(m)
rel = lambda a, b: float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
print(f"Q: max |analytic - autodiff| / max |autodiff| = {rel(Qa, Qd):.2e}   S: {rel(Sa, Sd):.2e}")

# 2. the per-template losses
terms = shear.qs_bulk_terms(fl, m, q, r)
la = np.asarray(jax.jit(jax.vmap(lambda c, a, b, d: jnp.stack(shear.qs_path_loss_analytic(layer, chart, c, a, b, d))))(
    terms, m, q, r))
lf = np.asarray(jax.jit(jax.vmap(lambda a, b, d: jnp.stack(shear.qs_path_loss(lp, a, b, d))))(m, q, r))
for j, n in enumerate(("lq", "ls")):
    e = np.abs(la[:, j] - lf[:, j]) / np.maximum(np.abs(lf[:, j]), 1e-12)
    print(f"{n}: per-template relative diff  median {np.median(e):.2e}  max {e.max():.2e}   mean analytic "
          f"{la[:, j].mean():.6g} autodiff {lf[:, j].mean():.6g}")

# 3. scatter: deterministic vs random-direction estimator (the extra noise the directions add)
u, v = jr.rademacher(jr.key(3), (2, N, 2), dtype=m.dtype)
lu = np.asarray(jax.jit(jax.vmap(lambda a, b, d, uu, vv: jnp.stack(shear.qs_path_loss_uv(lp, a, b, d, uu, vv))))(
    m, q, r, u, v))
for j, n in enumerate(("lq", "ls")):
    print(f"{n}: per-template sd  analytic {la[:, j].std():.4g}   random directions {lu[:, j].std():.4g}   "
          f"(direction noise sd {np.std(lu[:, j] - la[:, j]):.4g})")
print("NUMCHECK DONE")
