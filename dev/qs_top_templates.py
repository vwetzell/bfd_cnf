"""Who carries the --q-loss gradient variance? (2026-10-30, after dev/qs_grad_noise.py: top 0.1% of templates = 43%.)
Same 4096 selected training templates and converged flow as qs_grad_noise.py.  For the templates with the largest
per-template q-term gradient, and for typical ones:
  - moments, S/N, selection weight w
  - lq split into its two parts, w|Q|^2 and -2 d(wQ)(phi) (model-driven vs template-derivative-driven)
  - flow Q vs the baseline (no q-loss) flow's Q at the same point
  - template derivative D vs the layer's own dm/dg u (rms of D, of the residual D - u), in units of the moments
  - bulk log-density at the template and its percentile; |bulk score|
  - local template density: number of training templates within a chart-space radius (percentile)
Usage: python dev/qs_top_templates.py [FLOW] [BASE_FLOW]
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

FLOW = sys.argv[1] if len(sys.argv) > 1 else "flows/qs_seed/shear_q_s9.eqx"
BASE = sys.argv[2] if len(sys.argv) > 2 else "flows/qs_seed/shear_base_s9.eqx"
N, Q_LOSS, CUT = 4096, 1e4, (1200.0, 1.5)
D = "../bfd_cnf_imsims/data"
M = f"{D}/moments_bulgedisc_g2_bdg2w20.fits"

m, q, r = shear.load(M)
n = int(0.9 * len(m))
cov = bulk.load_cov(M)
_, c_ref = bulk.noise_scale(cov)
fl = bulk.load_flow(FLOW, m[:n], key=jr.key(0), shear=True)
fb = bulk.load_flow(BASE, m[:n], key=jr.key(0), shear=True)
mt, qt, rt = (jnp.asarray(a[:n]) for a in (m, q, r))
qt = qt + jnp.asarray(shear.noise_g_term(shear.bulk_score(fl, mt), cov[:n, 0], f"{D}/noiseG_bulgedisc_g2_bdg2w20.npz"))
w = lambda x: bulk.sel_prob(x, jnp.asarray(c_ref), CUT)
u2 = jnp.sum(jnp.einsum("nk,nak->na", shear.bulk_score(fl, mt[:4096]), qt[:4096]) ** 2, 1)
nQ = float(jnp.mean(jax.vmap(w)(mt[:4096]) * u2))
sel = np.where(np.asarray(bulk.selected(np.asarray(mt), CUT)))[0]
rows = np.random.default_rng(0).choice(sel, N, replace=False)           # the qs_grad_noise.py rows
mm, qq, rr = mt[rows], qt[rows], rt[rows]
terms = shear.qs_bulk_terms(fl, mm, qq, rr)
params, static = eqx.partition(fl, shear._trainable(fl, True))


def lq_of(p, c, a, b, d):
    mo = eqx.combine(p, static)
    return Q_LOSS * shear.qs_path_loss_analytic(shear._shear_layer(mo), shear._chart(mo), c, a, b, d, w, second=False)[0] / nQ


gn = []
gfun = eqx.filter_jit(jax.vmap(jax.grad(lq_of), in_axes=(None, 0, 0, 0, 0)))
for i in range(0, N, 256):
    G = gfun(params, terms[i:i + 256], mm[i:i + 256], qq[i:i + 256], rr[i:i + 256])
    gn.append(np.asarray(sum(jnp.sum(l.reshape(l.shape[0], -1) ** 2, 1) for l in jax.tree.leaves(G))))
gn = np.concatenate(gn)

lay, cha = shear._shear_layer(fl), shear._chart(fl)


def parts(c, a, b, d):
    G0, Gt, Gtt, H0, Ht, Htt = shear._unpack_terms(c)
    def wq(t):
        x = shear.shear_path(a, b, d, t)
        G = G0 + Gt @ t + 0.5 * jnp.einsum("iab,a,b->i", Gtt, t, t)
        H = H0 + Ht @ t + 0.5 * jnp.einsum("ijab,a,b->ij", Htt, t, t)
        Q, _ = shear.qs_from_parts(lay, cha.transform(x), G, H)
        return w(x) * Q
    z = jnp.zeros(2)
    wQ = wq(z)
    return wQ, jnp.sum(wQ * wQ) / w(a), -2.0 * jnp.trace(jax.jacfwd(wq)(z))


wQ, p1, p2 = (np.asarray(x) for x in eqx.filter_jit(jax.vmap(parts))(terms, mm, qq, rr))
Qf = np.asarray(eqx.filter_jit(jax.vmap(lambda x: jax.grad(lambda g: fl.log_prob(x, condition=g))(jnp.zeros(2))))(mm))
Qb = np.asarray(eqx.filter_jit(jax.vmap(lambda x: jax.grad(lambda g: fb.log_prob(x, condition=g))(jnp.zeros(2))))(mm))
uq = np.asarray(eqx.filter_jit(jax.vmap(lambda a: shear.dm_dg(lay, a, cha)[0]))(mm))       # layer dm/dg (2, 5)
Lb = shear.bulk_logp_chart(fl)
xi = np.asarray(jax.vmap(cha.transform)(mm))
lpb = np.asarray(jax.vmap(Lb)(jnp.asarray(xi)))
sc = np.asarray(jnp.linalg.norm(jax.vmap(jax.grad(Lb))(jnp.asarray(xi)), axis=1))
xi_all = np.asarray(jax.vmap(cha.transform)(mt[::10]))                                       # 45k reference templates
R = np.median(np.linalg.norm(xi_all[:2000, None] - xi_all[None, 2000:4000], axis=2)) * 0.1
dens = np.array([(np.linalg.norm(xi_all - x, axis=1) < R).sum() for x in xi])
pct = lambda v, x: 100.0 * np.mean(v < x)
mo = np.asarray(mm, np.float64)
snr = mo[:, 0] / np.sqrt(cov[:n][rows, 0])
e = np.hypot(mo[:, 2], mo[:, 3]) / mo[:, 1]
ww = np.asarray(jax.vmap(w)(mm))
dD = np.asarray(qq)                                                                          # (N, 2, 5)
rel = lambda v: np.sqrt(np.mean((v / mo[:, None, :]) ** 2, axis=(1, 2)))                     # rms in units of the moments

order = np.argsort(gn)[::-1]
print(f"{N} templates; q-term |grad|^2 share of the top 4 / 41: {gn[order[:4]].sum() / gn.sum():.3f} / {gn[order[:41]].sum() / gn.sum():.3f}")
print(f"chart-space radius for the density count {R:.3f}; typical count median {np.median(dens):.0f}")
hdr = (f"{'rank':>4} {'|g|^2 sh':>8} {'Mf':>9} {'Mr/Mf':>6} {'|e|':>6} {'Mc/Mr':>6} {'S/N':>7} {'w':>5} {'w|Q|^2':>9} "
       f"{'-2d(wQ)':>10} {'Q1 flow':>8} {'Q1 base':>8} {'|D|rel':>7} {'|D-u|rel':>8} {'logp pct':>8} {'|score|':>8} {'dens pct':>8}")
print(hdr)
for rank, i in list(enumerate(order[:12])) + [("med", order[N // 2]), ("med", order[N // 2 + 1])]:
    print(f"{rank!s:>4} {gn[i] / gn.sum():8.4f} {mo[i, 0]:9.0f} {mo[i, 1] / mo[i, 0]:6.3f} {e[i]:6.3f} {mo[i, 4] / mo[i, 1]:6.3f} "
          f"{snr[i]:7.1f} {ww[i]:5.2f} {p1[i]:9.2f} {p2[i]:10.2f} {Qf[i, 0]:8.2f} {Qb[i, 0]:8.2f} {rel(dD[i:i + 1])[0]:7.4f} "
          f"{rel(dD[i:i + 1] - uq[i:i + 1])[0]:8.4f} {pct(lpb, lpb[i]):8.1f} {sc[i]:8.2f} {pct(dens, dens[i]):8.1f}")
top = order[:41]
print(f"\ntop-41 vs all: median |score| {np.median(sc[top]):.2f} vs {np.median(sc):.2f};  median logp pct "
      f"{np.median([pct(lpb, lpb[i]) for i in top]):.1f};  median density pct {np.median([pct(dens, dens[i]) for i in top]):.1f};  "
      f"median |p2|/|p1| {np.median(np.abs(p2[top]) / np.maximum(np.abs(p1[top]), 1e-9)):.2f} vs {np.median(np.abs(p2) / np.maximum(np.abs(p1), 1e-9)):.2f}")
print("TOP TEMPLATES DONE")
