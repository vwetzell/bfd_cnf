"""Gradient noise of the shear-stage loss terms at a converged flow (2026-10-30): is the --q-loss term's minibatch
gradient noise-dominated at qs_batch 256?  Per-template gradients (w.r.t. the trainable shear-layer parameters) of
  q term   q_loss * lq_i / nQ                       (qs_path_loss_analytic, as in shear.train)
  deriv    deriv_weight * per-template dm/dg+d2m/dg2 misfit (shear.train's `per`)
  nll      -log p(x_i | g_i) on a lensed selected template
over N random training templates.  Signal |mean g|^2, noise tr Cov(g_i); minibatch SNR(B) = |mean|^2 / (trCov / B).
Usage: python dev/qs_grad_noise.py [FLOW] [N]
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
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
D = "../bfd_cnf_imsims/data"
M = f"{D}/moments_bulgedisc_g2_bdg2w20.fits"
Q_LOSS, DERIV_W, CUT = 1e4, 1e4, (1200.0, 1.5)

m, q, r = shear.load(M)
n = int(0.9 * len(m))
cov = bulk.load_cov(M)
_, c_ref = bulk.noise_scale(cov)
fl = bulk.load_flow(FLOW, m[:n], key=jr.key(0), shear=True)
mt, qt, rt = (jnp.asarray(a[:n]) for a in (m, q, r))
qt = qt + jnp.asarray(shear.noise_g_term(shear.bulk_score(fl, mt), cov[:n, 0], f"{D}/noiseG_bulgedisc_g2_bdg2w20.npz"))
nq, nr = shear.partial_norms(mt, qt, rt)
w = lambda x: bulk.sel_prob(x, jnp.asarray(c_ref), CUT)
u2 = jnp.sum(jnp.einsum("nk,nak->na", shear.bulk_score(fl, mt[:4096]), qt[:4096]) ** 2, 1)
nQ = float(jnp.mean(jax.vmap(w)(mt[:4096]) * u2))

sel = np.where(np.asarray(bulk.selected(np.asarray(mt), CUT)))[0]
rows = np.random.default_rng(0).choice(sel, N, replace=False)          # selected rows: every term is defined there
mm, qq, rr = mt[rows], qt[rows], rt[rows]
terms = shear.qs_bulk_terms(fl, mm, qq, rr)
gg = shear.sample_g(jr.key(5), N)
xx = shear.lens(mm, qq, rr, gg)
params, static = eqx.partition(fl, shear._trainable(fl, True))


def per_template(p, c, a, b, d, x, g):
    mo = eqx.combine(p, static)
    lay, cha = shear._shear_layer(mo), shear._chart(mo)
    lq = shear.qs_path_loss_analytic(lay, cha, c, a, b, d, w, second=False)[0]
    dq, dr = shear.dm_dg(lay, a, cha)
    s = shear._scale(a[None])[0][None, :]
    per = jnp.mean(((dq - b) / s / nq) ** 2) + jnp.mean(((dr - d) / s / nr) ** 2)
    return jnp.stack([Q_LOSS * lq / nQ, DERIV_W * per, -mo.log_prob(x, condition=g)])


jac = eqx.filter_jit(jax.vmap(jax.jacrev(per_template), in_axes=(None, 0, 0, 0, 0, 0, 0)))
flat = lambda tree: jnp.concatenate([l.reshape(l.shape[0], 3, -1) for l in jax.tree.leaves(tree)], -1)
s1 = s2 = 0.0
norms = []
for i in range(0, N, 256):
    G = flat(jac(params, terms[i:i + 256], mm[i:i + 256], qq[i:i + 256], rr[i:i + 256], xx[i:i + 256], gg[i:i + 256]))
    G = np.asarray(G, np.float64)                      # (b, 3 terms, P)
    s1 = s1 + G.sum(0)
    s2 = s2 + (G ** 2).sum(0)
    norms.append((G ** 2).sum(-1))                # (b, 3): |g_i|^2 (mean is ~1-2% of the noise sd)
mean = s1 / N
trcov = (s2 / N - mean ** 2).sum(-1)
sig = (mean ** 2).sum(-1)
print(f"flow {FLOW}, {N} selected training templates, {mean.shape[-1]} trainable parameters")
for k, name in enumerate(("q term", "deriv", "nll")):
    snr = lambda B: sig[k] / (trcov[k] / B)
    print(f"{name:7s}: |mean grad| {np.sqrt(sig[k]):.4g}   per-template noise sd {np.sqrt(trcov[k]):.4g}   SNR at B = "
          + "  ".join(f"{B}: {snr(B):.3g}" for B in (256, 1024, 2048, 4096, 8192, 16384)))
tot = mean.sum(0)
print(f"|sum of mean grads| {np.linalg.norm(tot):.4g}  (converged: the terms' means should largely cancel)")
for k, name in enumerate(("q term", "deriv", "nll")):
    B = {"q term": 256, "deriv": 8192, "nll": 16384}[name]
    print(f"  {name:7s} minibatch noise sd at its training batch {B}: {np.sqrt(trcov[k] / B):.4g}")
norms = np.concatenate(norms)
mo = np.asarray(mm, np.float64)
props = {"Mf": mo[:, 0], "Mr/Mf": mo[:, 1] / mo[:, 0], "|e|": np.hypot(mo[:, 2], mo[:, 3]) / mo[:, 1],
         "Mc/Mr": mo[:, 4] / mo[:, 1], "S/N": mo[:, 0] / np.sqrt(cov[:n][rows, 0])}
for k, name in enumerate(("q term", "deriv")):
    v = np.sort(norms[:, k])[::-1]; tot = v.sum()
    print(f"\n{name}: share of gradient variance in the top 0.1% / 1% / 10% of templates: "
          f"{v[:max(1, N // 1000)].sum() / tot:.3f} / {v[:N // 100].sum() / tot:.3f} / {v[:N // 10].sum() / tot:.3f}")
    top = np.argsort(norms[:, k])[::-1][:N // 100]
    for pn, pv in props.items():
        print(f"   {pn:6s} top-1% median {np.median(pv[top]):10.4g}   all median {np.median(pv):10.4g}   "
              f"top-1% range {pv[top].min():.4g}-{pv[top].max():.4g}")
    order = np.argsort(props["S/N"])
    q5 = np.array_split(order, 5)
    print("   variance share by S/N quintile (low -> high): " + "  ".join(f"{norms[ix, k].sum() / tot:.3f}" for ix in q5))
print("GRAD NOISE DONE")
