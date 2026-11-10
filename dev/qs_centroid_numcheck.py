"""Numerical check of shear.qc_frozen_terms / qc_from_parts / q_path_loss_centroid against autodiff of the full
centroid-stage flow (2026-10-30), float64.  Points: real templates with their own dm_dg as the shear path (the
algebra does not care what the points are); Sigma_X: the desv_fixed targets' base one and two others.
Usage: python dev/qs_centroid_numcheck.py [FLOW]
"""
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

FLOW = sys.argv[1] if len(sys.argv) > 1 else "flows/centroid_n15c_bw32wgdn_bdg2w20_s8.eqx"
D = "../bfd_cnf_imsims/data"
m, q, r = shear.load(f"{D}/moments_bulgedisc_g2_bdg2w20.fits")
fl = bulk.load_flow(FLOW, m[:20000], key=jr.key(0), shear=True, centroid=True, adapter=True)
sx0 = np.asarray(fitsio.read(f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0])["cov_odd"][0], np.float64)
jax.config.update("jax_enable_x64", True)
fl = jax.tree.map(lambda a: a.astype(jnp.float64) if eqx.is_inexact_array(a) else a, fl)
rows = np.random.default_rng(2).choice(len(m), 256, replace=False)
mm, qq = jnp.asarray(m[rows], jnp.float64), jnp.asarray(q[rows], jnp.float64)
_, _, adapter, _ = shear._centroid_parts(fl)
for name, sx in (("base", sx0), ("1.2x", sx0 * 1.44), ("elliptical", sx0 * np.array([1.1, 0.05, 0.9]))):
    sxj = jnp.asarray(sx)
    cond0 = B.condition(jnp.zeros(2), sxj)
    lp = lambda x, g: fl.log_prob(x, condition=B.condition(g, sxj))
    Qd = np.asarray(jax.jit(jax.vmap(lambda x: jax.grad(lp, 1)(x, jnp.zeros(2))))(mm))
    terms = shear.qc_frozen_terms(fl, mm, qq, cond0)
    z1, _, Fy, _, Fg, _ = jax.vmap(shear._unpack_qc)(terms)
    Qa = np.asarray(jax.jit(jax.vmap(lambda a, b, c: shear.qc_from_parts(adapter, a, b, c, sxj)))(z1, Fy, Fg))
    la = np.asarray(jax.jit(jax.vmap(lambda c, a, b: shear.q_path_loss_centroid(adapter, c, a, b, sxj)))(terms, mm, qq))
    lf = np.asarray(jax.jit(jax.vmap(lambda a, b: shear.qs_path_loss(lp, a, b, jnp.zeros((3, 5)), second=False)[0]))(mm, qq))
    e = np.abs(la - lf) / np.maximum(np.abs(lf), 1e-12)
    print(f"Sigma_X {name:10s}: Q max rel diff {np.max(np.abs(Qa - Qd)) / np.max(np.abs(Qd)):.2e}   "
          f"lq per-template rel diff median {np.median(e):.2e} max {e.max():.2e}   mean lq {la.mean():.6g} / {lf.mean():.6g}")
print("CENTROID NUMCHECK DONE")
