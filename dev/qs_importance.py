"""Importance-sampled minibatches for the --q-loss term (2026-10-30): how much gradient variance would they remove?
Draw template i with probability pi_i, weight 1/(N pi_i): unbiased, single-draw variance
  V(pi) = (1/N^2) sum_i |g_i|^2 / pi_i - |gbar|^2        (uniform: (1/N) sum |g_i|^2 - |gbar|^2)
g_i = per-template q-term gradient at the TARGET flow.  pi from: the target's own |g_i| (oracle bound), a different
training run's |g_i| (q-loss seed 8) and the baseline flow's (stale proxies -- what a periodic refresh would have),
and flux-bin stratification from a proxy; each mixed with uniform (alpha).  Same 4096 rows as dev/qs_grad_noise.py.
Usage: python dev/qs_importance.py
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

TARGET, PROXIES = "flows/qs_seed/shear_q_s9.eqx", {"q s8": "flows/qs_seed/shear_q_s8.eqx", "base s9": "flows/qs_seed/shear_base_s9.eqx"}
N, Q_LOSS, CUT = 4096, 1e4, (1200.0, 1.5)
D = "../bfd_cnf_imsims/data"
M = f"{D}/moments_bulgedisc_g2_bdg2w20.fits"
m, q, r = shear.load(M)
n = int(0.9 * len(m))
cov = bulk.load_cov(M)
_, c_ref = bulk.noise_scale(cov)
mt, qt, rt = (jnp.asarray(a[:n]) for a in (m, q, r))
w = lambda x: bulk.sel_prob(x, jnp.asarray(c_ref), CUT)
sel = np.where(np.asarray(bulk.selected(np.asarray(mt), CUT)))[0]
rows = np.random.default_rng(0).choice(sel, N, replace=False)


def grads(path):
    fl = bulk.load_flow(path, m[:n], key=jr.key(0), shear=True)
    qa = qt + jnp.asarray(shear.noise_g_term(shear.bulk_score(fl, mt), cov[:n, 0], f"{D}/noiseG_bulgedisc_g2_bdg2w20.npz"))
    u2 = jnp.sum(jnp.einsum("nk,nak->na", shear.bulk_score(fl, mt[:4096]), qa[:4096]) ** 2, 1)
    nQ = float(jnp.mean(jax.vmap(w)(mt[:4096]) * u2))
    mm, qq, rr = mt[rows], qa[rows], rt[rows]
    terms = shear.qs_bulk_terms(fl, mm, qq, rr)
    params, static = eqx.partition(fl, shear._trainable(fl, True))

    def lq(p, c, a, b, d):
        mo = eqx.combine(p, static)
        return Q_LOSS * shear.qs_path_loss_analytic(shear._shear_layer(mo), shear._chart(mo), c, a, b, d, w, second=False)[0] / nQ

    gf = eqx.filter_jit(jax.vmap(jax.grad(lq), in_axes=(None, 0, 0, 0, 0)))
    norms, s1 = [], 0.0
    for i in range(0, N, 256):
        G = gf(params, terms[i:i + 256], mm[i:i + 256], qq[i:i + 256], rr[i:i + 256])
        G = np.concatenate([np.asarray(l).reshape(l.shape[0], -1) for l in jax.tree.leaves(G)], 1).astype(np.float64)
        norms.append((G ** 2).sum(1))
        s1 = s1 + G.sum(0)
    return np.sqrt(np.concatenate(norms)), s1 / N


gn, gbar = grads(TARGET)
proxy = {k: grads(p)[0] for k, p in PROXIES.items()}
mb = float((gbar ** 2).sum())
V = lambda pi: np.sum(gn ** 2 / pi) / N ** 2 - mb
Vu = V(np.full(N, 1.0 / N))
print(f"target {TARGET}: |gbar|^2 {mb:.4g}, uniform single-draw variance {Vu:.4g}, SNR at B=256 {mb / (Vu / 256):.3f}")
print(f"proxy vs target |g_i| rank correlation: " + "  ".join(
    f"{k} {np.corrcoef(np.argsort(np.argsort(v)), np.argsort(np.argsort(gn)))[0, 1]:.3f}" for k, v in proxy.items()))
mf = np.asarray(mt[rows][:, 0])
edges = np.quantile(mf, np.linspace(0, 1, 21))
fb = np.clip(np.searchsorted(edges, mf, side="right") - 1, 0, 19)


def report(name, s):
    out = []
    for a in (0.0, 0.1, 0.3, 0.5):
        pi = a / N + (1 - a) * s / s.sum()
        out.append(f"a={a}: x{Vu / V(pi):.2f} (SNR@256 {mb / (V(pi) / 256):.2f})")
    print(f"{name:26s} variance reduction  " + "   ".join(out))


report("oracle (target's own |g|)", gn)
for k, v in proxy.items():
    report(f"proxy {k} per-template", v)
    bin_rms = np.array([np.sqrt(np.mean(v[fb == b] ** 2)) for b in range(20)])
    report(f"proxy {k} flux bins", bin_rms[fb])
print("IMPORTANCE DONE")
