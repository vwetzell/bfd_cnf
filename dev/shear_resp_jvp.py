"""Is the shear stage's -0.37e-3 under-response (resp_vs_sigmax SPLIT=1, 2026-11-08) a first-derivative error or the
flow's cubic term at H = 0.02?  Same templates as resp_vs_sigmax (bdg2w, 2200 < Mf < 9e4, 2.2 < Mr/Mf < 3.5, cut).
Per flow, 1e3 (<dM+/dg1> / <D0> - 1), D0 = dm_dg + noise-G (the shear stage's own target):
  jvp     exact derivative of chart^-1(shear^-1(u, g)) at g = 0 (what the estimator's Q uses)
  FD(H)   (m(+H) - m(-H)) / 2H at H = 0.02, 0.01, 0.005 (cubic term ~ H^2)
PRE-AGREED: jvp ~ 0 and FD ~ H^2 -> cubic term, the first derivative is right; jvp ~ FD(0.02) -> first-derivative error.
Usage: python dev/shear_resp_jvp.py CENTROID_FLOW...   (env NG, default 500000)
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

NG = int(os.environ.get("NG", 500000))
D = "../bfd_cnf_imsims/data/"
TD, COP, NOISEG = D + "moments_bulgedisc_g2_bdg2w.fits", D + "copies_bulgedisc_g2_bdg2w_tn15c.fits", D + "noiseG_bulgedisc_g2_bdg2w.npz"
SEL, CUT, HS = ((2200.0, 9e4), (2.2, 3.5)), (1200.0, 1.5), (0.02, 0.01, 0.005)
sx0 = jnp.asarray(fitsio.read(COP, ext="GALAXIES", rows=[0], columns=["cov_odd"])["cov_odd"][0], jnp.float32)
t = fitsio.read(TD, columns=["moments", "cov", "dm_dg"], rows=np.arange(NG))
m0 = np.asarray(t["moments"], np.float64); sr = m0[:, 1] / m0[:, 0]
sel = (m0[:, 0] > SEL[0][0]) & (m0[:, 0] < SEL[0][1]) & (sr > SEL[1][0]) & (sr < SEL[1][1]) & np.asarray(bulk.selected(m0, CUT))
m0, cff, dm = m0[sel], np.asarray(t["cov"][sel, 0], np.float64), np.asarray(t["dm_dg"][sel, 0, 2], np.float64)
m_train = shear.load(TD)[0]
bs = np.random.default_rng(0).integers(0, len(m0), (200, len(m0)))
print(f"{len(m0)} templates", flush=True)
J, DD = [], []

for path in sys.argv[1:]:
    name = os.path.basename(path).replace("centroid_n15c_", "").replace(".eqx", "")
    prior = bulk.load_flow(os.path.join(os.path.dirname(path), f"shear_{name}.eqx"), m_train, key=jr.key(0), shear=True)
    D0 = dm + np.asarray(shear.noise_g_term(shear.bulk_score(prior, jnp.asarray(m0)), cff, NOISEG))[:, 0, 2]
    flow = bulk.load_flow(path, m_train, key=jr.key(2), shear=True, centroid=True, flux_sas=None, adapter=True)
    chart, sh = C._chart(flow), C._shear_layer(flow)
    cond = lambda g: jnp.concatenate([jnp.stack([g, 0.0]), sx0])

    @jax.jit
    def batch(mm):
        def one(mm_):
            u = sh.transform(chart.transform(mm_), cond(jnp.float32(0.0)))
            mg = lambda g: chart.inverse(sh.inverse(u, cond(g)))[2]
            out = [jax.jvp(mg, (jnp.float32(0.0),), (jnp.float32(1.0),))[1]]
            return jnp.stack(out + [(mg(jnp.float32(h)) - mg(jnp.float32(-h))) / (2 * h) for h in HS])
        return jax.vmap(one)(mm)
    n, pad = len(m0), (-len(m0)) % 8192
    mp = jnp.asarray(np.concatenate([m0, np.repeat(m0[:1], pad, 0)]), jnp.float32)
    R = np.concatenate([np.asarray(batch(mp[i:i + 8192]), np.float64) for i in range(0, n + pad, 8192)])[:n]
    v = [(1e3 * (R[:, k].mean() / D0.mean() - 1), 1e3 * np.std(R[bs, k].mean(1) / D0[bs].mean(1))) for k in range(R.shape[1])]
    dd = 1e3 * np.std((R[bs, 1].mean(1) - R[bs, 0].mean(1)) / D0[bs].mean(1))
    print(f"{name}: jvp {v[0][0]:+.3f} +- {v[0][1]:.2f}   " + "   ".join(f"FD({h}) {x:+.3f}" for h, (x, _) in zip(HS, v[1:]))
          + f"   FD(0.02) - jvp {v[1][0] - v[0][0]:+.3f} +- {dd:.3f}  (x1e-3)", flush=True)
    J.append(R[:, 0] / D0.mean())   # per template, normalised by the window mean target
    DD.append(D0 / D0.mean())
# 2026-11-08 test 2: the exact-slope error by Mf bin, per flow and 4-flow mean (paired bootstrap over templates)
J, DD = np.array(J), np.array(DD)
print(f"\nEXACT SLOPE (jvp) vs D0 by Mf bin, x1e-3:  " + "  ".join(os.path.basename(p_)[14:-4] for p_ in sys.argv[1:]) + "  | mean")
for lo, hi in [(2200, 3500), (3500, 6000), (6000, 12000), (12000, 30000), (30000, 90000)]:
    m = (m0[:, 0] >= lo) & (m0[:, 0] < hi); b = np.random.default_rng(1).integers(0, m.sum(), (200, m.sum()))
    per = 1e3 * (J[:, m].mean(1) / DD[:, m].mean(1) - 1)
    mb = 1e3 * (J[:, m][:, b].mean((0, 2)) / DD[:, m][:, b].mean((0, 2)) - 1)
    print(f"  Mf {lo:5d}-{hi:5d} n {m.sum():6d}: " + " ".join(f"{x:+6.2f}" for x in per) + f"  | {per.mean():+6.2f} +- {mb.std():.2f}")
print("SHEAR JVP DONE")
