"""Shear-stage seed test of --q-loss (2026-10-30): converged shear stages on one bulk, two seeds with and without
the analytic Q loss.  On held-out window templates (selected, Mf 2200-90000, Mr/Mf 2.2-3.5):
  - the held-out Q loss per flow (unbiased estimate of E[w|Q - Q*|^2] up to a flow-independent constant)
  - the seed-to-seed difference in Q projected on the response, a Fisher-weighted proxy for the per-flow m1 offset:
    dm = E[(Q1_a - Q1_b) Q1_ref] / E[Q1_ref^2] with Q1_ref the arm's seed mean (component g1).
Usage: python dev/qs_seed_test.py FLOW_s8_base FLOW_s9_base FLOW_s8_q FLOW_s9_q"""
import sys

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import equinox as eqx

sys.path.insert(0, ".")
import bulk  # noqa: E402
import shear  # noqa: E402

D = "../bfd_cnf_imsims/data"
M = f"{D}/moments_bulgedisc_g2_bdg2w20.fits"
m, q, r = shear.load(M)
n = int(0.9 * len(m))
cov = bulk.load_cov(M)
_, c_ref = bulk.noise_scale(cov)
ALL = len(sys.argv) > 5 and sys.argv[5] == "all"     # "all": every window template (train + held-out) for the proxy
off = 0 if ALL else n
mv = np.asarray(m[off:])
win = (np.asarray(bulk.selected(mv, (1200.0, 1.5))) & (mv[:, 0] >= 2200) & (mv[:, 0] < 90000)
       & (mv[:, 1] / mv[:, 0] >= 2.2) & (mv[:, 1] / mv[:, 0] < 3.5))
rows = np.where(win)[0] if ALL else np.where(win)[0][:20000]
mv, qv, rv = (jnp.asarray(a[off:][rows]) for a in (m, q, r))
fl0 = bulk.load_flow(sys.argv[1], m[:n], key=jr.key(0), shear=True)
qv = qv + jnp.asarray(shear.noise_g_term(shear.bulk_score(fl0, mv), cov[off:][rows, 0], f"{D}/noiseG_bulgedisc_g2_bdg2w20.npz"))
w = lambda x: bulk.sel_prob(x, jnp.asarray(c_ref), (1200.0, 1.5))
terms = shear.qs_bulk_terms(fl0, mv, qv, rv)          # same frozen bulk for all four flows
print(f"{len(rows)} held-out window templates", flush=True)

out = {}
for path in sys.argv[1:5]:
    fl = bulk.load_flow(path, m[:n], key=jr.key(0), shear=True)
    lay, cha = shear._shear_layer(fl), shear._chart(fl)
    f = eqx.filter_jit(jax.vmap(lambda c, a, b, d: jnp.stack(shear.qs_path_loss_analytic(lay, cha, c, a, b, d, w, second=False))))
    lq = np.concatenate([np.asarray(f(terms[i:i + 2000], mv[i:i + 2000], qv[i:i + 2000], rv[i:i + 2000]))[:, 0]
                         for i in range(0, len(rows), 2000)])
    lp = lambda x, g: fl.log_prob(x, condition=g)
    Q = np.concatenate([np.asarray(eqx.filter_jit(jax.vmap(lambda x: jax.grad(lp, 1)(x, jnp.zeros(2))))(mv[i:i + 2000]))
                        for i in range(0, len(rows), 2000)])
    out[path] = (lq, Q)
    print(f"{path.split('/')[-1]:36s} held-out lq {lq.mean():9.4f}", flush=True)

p = sys.argv[1:5]
base_l = out[p[0]][0]
for path in p[1:]:
    d = out[path][0] - base_l
    print(f"held-out lq {path.split('/')[-1]:24s} - base s8: {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f}")
for name, (a, b) in (("baseline", (p[0], p[1])), ("q-loss", (p[2], p[3]))):
    la, Qa = out[a]; lb, Qb = out[b]
    ref = 0.5 * (Qa[:, 0] + Qb[:, 0])
    d = (Qa[:, 0] - Qb[:, 0]) * ref
    dm, se = d.mean() / np.mean(ref ** 2), d.std() / np.sqrt(len(d)) / np.mean(ref ** 2)
    print(f"{name:8s}: seed-to-seed Q1 offset proxy {1e3 * dm:+.3f} +- {1e3 * se:.3f} e-3   "
          f"rms per-template dQ1 / rms Q1 {np.sqrt(np.mean((Qa[:, 0] - Qb[:, 0]) ** 2) / np.mean(ref ** 2)):.4f}   "
          f"held-out lq {la.mean():.4f} / {lb.mean():.4f}")
print("SEED TEST DONE")
