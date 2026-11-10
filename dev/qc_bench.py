"""Centroid phase-2 Q loss: precompute rate and per-step cost (value + adapter-parameter gradient, float32), analytic
vs autodiff through the full chain (2026-10-30).  Usage: python dev/qc_bench.py"""
import sys
import time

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

D = "../bfd_cnf_imsims/data"
m, q, r = shear.load(f"{D}/moments_bulgedisc_g2_bdg2w20.fits")
fl = bulk.load_flow("flows/centroid_n15c_bw32wgdn_bdg2w20_s8.eqx", m[:20000], key=jr.key(0), shear=True, centroid=True, adapter=True)
sx = jnp.asarray(fitsio.read(f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0])["cov_odd"][0], jnp.float32)
cond0 = B.condition(jnp.zeros(2), sx)
m, q = jnp.asarray(m[:16384]), jnp.asarray(q[:16384])
f = lambda a, b: jax.block_until_ready(shear.qc_frozen_terms(fl, a, b, cond0))
t = time.time(); f(m[:512], q[:512]); tc = time.time() - t
t = time.time(); terms = f(m, q); tr = time.time() - t
print(f"precompute: compile+512 {tc:.0f} s; 16384 points {tr:.1f} s (one call, so includes one compile) -> "
      f"compute-only rate ~{16384 / max(tr - tc, 1e-3):.0f} points/s")
_, _, adapter, _ = shear._centroid_parts(fl)
spec = jax.tree.map(lambda _: False, fl)
spec = eqx.tree_at(lambda f_: f_.bijection.bijection.bijections[2], spec, replace=jax.tree.map(eqx.is_inexact_array, adapter))
params, static = eqx.partition(fl, spec)
for Bn in (2048, 8192):
    for kind in ("analytic", "autodiff"):
        def L(p):
            mo = eqx.combine(p, static)
            if kind == "analytic":
                ad = shear._centroid_parts(mo)[2]
                l = jax.vmap(lambda c, a, b: shear.q_path_loss_centroid(ad, c, a, b, sx))(terms[:Bn], m[:Bn], q[:Bn])
            else:
                lp = lambda x, g: mo.log_prob(x, condition=B.condition(g, sx))
                l = jax.vmap(lambda a, b: shear.qs_path_loss(lp, a, b, jnp.zeros((3, 5)), second=False)[0])(m[:Bn], q[:Bn])
            return jnp.mean(l)
        g = eqx.filter_jit(jax.value_and_grad(L))
        t = time.time(); jax.block_until_ready(g(params)); tc = time.time() - t
        t = time.time()
        for _ in range(5):
            jax.block_until_ready(g(params))
        print(f"batch {Bn:5d} {kind:8s}: compile {tc:6.1f} s   step {(time.time() - t) / 5 * 1e3:8.1f} ms", flush=True)
print("QC BENCH DONE")
