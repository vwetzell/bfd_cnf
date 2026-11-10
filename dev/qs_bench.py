"""Compile and step time (value + parameter gradient, float32, 256 templates) of the three q/s loss versions, and the
one-off qs_bulk_terms precompute rate (2026-10-30).  Usage: python dev/qs_bench.py"""
import sys
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
import bulk  # noqa: E402
import shear  # noqa: E402

m, q, r = shear.load("../bfd_cnf_imsims/data/moments_bulgedisc_g2_bdg2w20.fits")
fl = bulk.load_flow("flows/shear_bw32wgdn_bdg2w20_s8.eqx", m[:20000], key=jr.key(0), shear=True)
m, q, r = (jnp.asarray(a[:8192]) for a in (m, q, r))
B = 256
params, static = eqx.partition(fl, shear._trainable(fl, True))
u, v = jr.rademacher(jr.key(1), (2, B, 2), dtype=m.dtype)

t = time.time(); terms = jax.block_until_ready(shear.qs_bulk_terms(fl, m[:512], q[:512], r[:512])); tc = time.time() - t
t = time.time(); terms = jax.block_until_ready(shear.qs_bulk_terms(fl, m, q, r)); tr = time.time() - t
print(f"precompute: first call (compile + 512) {tc:.1f} s; 8192 templates {tr:.2f} s -> 450k in ~{tr / 8192 * 450e3:.0f} s")


def mk(kind):
    def L(p):
        mo = eqx.combine(p, static)
        lp = lambda x, g: mo.log_prob(x, condition=g)
        if kind == "full":
            l = jax.vmap(lambda a, b, c: jnp.stack(shear.qs_path_loss(lp, a, b, c)))(m[:B], q[:B], r[:B])
        elif kind == "rand":
            l = jax.vmap(lambda a, b, c, uu, vv: jnp.stack(shear.qs_path_loss_uv(lp, a, b, c, uu, vv)))(m[:B], q[:B], r[:B], u, v)
        else:
            layer, chart = shear._shear_layer(mo), shear._chart(mo)
            l = jax.vmap(lambda tt, a, b, c: jnp.stack(shear.qs_path_loss_analytic(layer, chart, tt, a, b, c)))(
                terms[:B], m[:B], q[:B], r[:B])
        return jnp.sum(jnp.mean(l, 0))
    return eqx.filter_jit(jax.value_and_grad(L))


for kind in ("analytic", "rand", "full"):
    f = mk(kind)
    t = time.time(); jax.block_until_ready(f(params)); tc = time.time() - t
    t = time.time()
    for _ in range(10):
        jax.block_until_ready(f(params))
    print(f"{kind:8s} Q+S: compile {tc:7.1f} s   step {(time.time() - t) / 10 * 1e3:7.1f} ms", flush=True)
print("BENCH DONE")
