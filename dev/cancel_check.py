"""Stage 1 of the centroid-response cancellation (2026-11-09, FINAL_VALIDATION_RESULTS.md "implicit ellipticity response is
an artifact"): on a trained chain, with the adapter's learned part OFF, check that the analytic displacement
    w_cancel(x, z, g) = (I - J_F(x)) v(z) g
(J_F the Sigma_X layer's forward Jacobian at the data/copy-mean point x, v(z) the shear stage's template velocity at the
template point z) makes the copy mean's generative response equal the template's own velocity exactly:
    x(g) solves  S(F(x) + w_cancel(x, F(x), g), g) = xi  (fixed latent),  dx/dg = v.
Reported per (Mf, Mr/Mf) cell: |dx/dg - v| / |v| without and with w_cancel, in chart coordinates.
Usage: python dev/cancel_check.py CENTROID_FLOW [NG]
"""
import os
import sys

sys.path.insert(0, "."); sys.path.insert(0, "dev")
import numpy as np
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr

import bulk
import centroid as C
import shear

FLOW = sys.argv[1]
NG = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
D = "../bfd_cnf_imsims/data/"
m_train = shear.load(D + "moments_bulgedisc_g2_bdg2w.fits")[0]
flow = bulk.load_flow(FLOW, m_train, key=jr.key(2), shear=True, centroid=True, flux_sas=None, adapter=True)
chart, F, S = C._chart(flow), C._sigmax_layer(flow), C._shear_layer(flow)
sx0 = jnp.asarray(fitsio.read(D + "copies_bulgedisc_g2_bdg2w_tn15c.fits", ext="GALAXIES", rows=[0], columns=["cov_odd"])["cov_odd"][0], jnp.float32)
cond = lambda g1: jnp.concatenate([jnp.stack([g1, jnp.float32(0.0)]), sx0])
T = np.asarray(fitsio.read(D + "moments_bulgedisc_g2_bdg2w.fits", columns=["moments"])["moments"], np.float64)
Mf, r = T[:, 0], T[:, 1] / T[:, 0]
sel = np.flatnonzero((Mf > 2200) & (Mf < 9e4) & (r > 2.2) & (r < 3.5))[:NG]
zt = jax.vmap(chart.transform)(jnp.asarray(T[sel], jnp.float32))          # template points (chart coords)


def v_of(z):
    """template velocity under the shear stage at z (g1 direction): d/dg S^-1(S(z, 0), g) at 0."""
    xi = S.transform(z, cond(jnp.float32(0.0)))
    return jax.jvp(lambda g: S.inverse(xi, cond(g)), (jnp.float32(0.0),), (jnp.float32(1.0),))[1]


def resp(z, cancel):
    """dx/dg at 0 of the generative map x(g) = F^-1(z(g)) with z(g) = S^-1(xi, g) - w_cancel (adapter's learned part off)."""
    xi = S.transform(z, cond(jnp.float32(0.0)))
    x0 = F.inverse_and_log_det(z, cond(jnp.float32(0.0)))[0]
    JF = jax.jacfwd(lambda x: F.transform_and_log_det(x, cond(jnp.float32(0.0)))[0])(x0)
    v = v_of(z)
    def xg(g):
        zg = S.inverse(xi, cond(g))
        if cancel:   # first order suffices for dx/dg at 0: w_cancel = (I - J_F(x0)) v g, x0 the g = 0 point
            zg = zg - (jnp.eye(5) - JF) @ v * g
        return F.inverse_and_log_det(zg, cond(jnp.float32(0.0)))[0]
    return jax.jvp(xg, (jnp.float32(0.0),), (jnp.float32(1.0),))[1], v


f = jax.jit(jax.vmap(lambda z: (resp(z, False), resp(z, True))))
(d0, v), (d1, _) = f(zt)
d0, d1, v = (np.asarray(a, np.float64) for a in (d0, d1, v))
m = T[sel]; fe, re_ = [2200, 3500, 6000, 12000], [2.2, 2.6, 3.0, 3.5]
bf, br = np.digitize(m[:, 0], fe) - 1, np.digitize(m[:, 1] / m[:, 0], re_) - 1
print("relative response deviation |dx/dg - v| / |v| in chart coords, mean per cell (and the e1-slot mean signed deviation / |v_e1|):")
for i in range(3):
    for j in range(3):
        k = (bf == i) & (br == j)
        if k.sum() < 20:
            continue
        rel = lambda d: np.mean(np.linalg.norm(d[k] - v[k], axis=1) / np.linalg.norm(v[k], axis=1))
        e1 = lambda d: np.mean((d[k, 3] - v[k, 3])) / np.mean(np.abs(v[k, 3]))
        print(f"  Mf {fe[i]}-{fe[i+1]} r {re_[j]}-{re_[j+1]} n {k.sum():5d}: no cancel {rel(d0):.3e} (e1 {e1(d0):+.3e})   with w_cancel {rel(d1):.3e} (e1 {e1(d1):+.3e})")
print("CANCEL CHECK DONE")
