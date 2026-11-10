"""TF32 vs full-float32 matmuls on the x6r flow (2026-10-15): log p, d log p/dg, d2 log p/dg2 at g = 0 for
the first N selected bdg2d templates at the desv targets' mean Sigma_X.  One process per call; compare the
saved npz files across processes and precisions with --compare.
Usage: BFD_MATMUL_PRECISION=default|highest python dev/tf32_logp.py OUT.npz [N]
       python dev/tf32_logp.py --compare A.npz B.npz ...
"""
import os
import sys
import time

import numpy as np

if sys.argv[1] == "--compare":
    d = {p: np.load(p) for p in sys.argv[2:]}
    names = list(d)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = d[a], d[b]
            ok = np.isfinite(x["lp"]) & np.isfinite(y["lp"])
            dl = np.abs(x["lp"] - y["lp"])[ok]
            rq = np.abs(x["q"] - y["q"])[ok] / np.maximum(np.abs(y["q"][ok]).mean(0), 1e-30)
            rr = np.abs(x["r"] - y["r"])[ok].reshape(ok.sum(), -1) / np.maximum(np.abs(y["r"][ok]).reshape(ok.sum(), -1).mean(0), 1e-30)
            print(f"{os.path.basename(a):>22s} vs {os.path.basename(b):<22s} |dlogp| median {np.median(dl):.2e} "
                  f"p99 {np.percentile(dl, 99):.2e} max {dl.max():.2e}   |dQ|/<|Q|> p99 {np.percentile(rq, 99):.2e}   "
                  f"|dR|/<|R|> p99 {np.percentile(rr, 99):.2e}")
    for p in names:
        print(f"{os.path.basename(p)}: {float(d[p]['sec']):.1f} s steady-state ({int(d[p]['n'])} points)")
    sys.exit()

sys.path.insert(0, ".")
import fitsio  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402

import bias as B  # noqa: E402  (sets the precision from BFD_MATMUL_PRECISION)
import bulk  # noqa: E402
import shear  # noqa: E402

prec = os.environ.get("BFD_MATMUL_PRECISION", "highest")
jax.config.update("jax_default_matmul_precision", prec)
out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
D = "../bfd_cnf_imsims/data/"
m = np.asarray(shear.load(D + "moments_bulgedisc_g2_bdg2d.fits")[0], np.float64)
fl = bulk.load_flow("flows/desm/centroid_tnc15c_x6r.eqx", m[:20000], key=jr.key(0), shear=True, centroid=True)
x = jnp.asarray(m[bulk.selected(m, (1200.0, 1.5))][:n], jnp.float32)
sx = jnp.asarray(np.asarray(fitsio.read(D + "targets_bdg2_g0_1m_desv.fits", columns=["cov_odd"])["cov_odd"],
                            np.float64).mean(0), jnp.float32)
lp = lambda xi, g: fl.log_prob(xi, condition=B.condition(g, sx))
f = jax.jit(jax.vmap(lambda xi: (lp(xi, jnp.zeros(2)), jax.grad(lp, 1)(xi, jnp.zeros(2)),
                                 jax.hessian(lp, 1)(xi, jnp.zeros(2)))))
bs = 8192
jax.block_until_ready(f(x[:bs]))                  # compile
t = time.time()
res = [f(x[i:i + bs]) for i in range(0, len(x) - bs + 1, bs)]
jax.block_until_ready(res)
sec = time.time() - t
lpv, q, r = (np.concatenate([np.asarray(z[k]) for z in res]) for k in range(3))
np.savez(out, lp=lpv, q=q, r=r, sec=sec, n=len(lpv), prec=prec)
print(f"{prec}: {len(lpv)} points, {sec:.1f} s, nonfinite {np.sum(~np.isfinite(lpv))}")
