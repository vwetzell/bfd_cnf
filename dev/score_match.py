"""Score-free noise-G: fit the template density's score s(m) = grad log p_w(m) by Hyvarinen score matching (2026-11-09
night, FINAL_VALIDATION_RESULTS.md "shear stage under-responds at the size tail"): minimise E[|s|^2 / 2 + div s] over the
noisy templates, whose optimum is the TRUE score with no density model (integration by parts; boundary terms only at the
support's edge, far below the window).  The bulk flow's score fails Tweedie at faint flux by ~0.05/sigma in Mr, Mc; this
estimate is then checked the same two ways against the bdg2nw twin (noise field x c = 0.1522):
  (1) Tweedie: E[n_w | m_w] = E[m_w - m_nw | m_w]/(1 - c) vs -Sigma_m s, per cell, slots Mf Mr Mc (sigma units);
  (2) the noise-G term cff G s vs the needed -E[Delta]/(1 - c), spin-2 x1e3 of <dm_dg> (dev/noiseg_empirical.py's units).
Works in standardised coordinates u = (m - mu)/sd (linear, so s_m = s_u / sd).  MLP width/depth, steps from env.
Writes OUT.npz: per template (all physical rows) s_m, so shear.py can use it in place of the bulk score.
Usage: python dev/score_match.py OUT.npz [SHEAR_FLOW for the bulk-score comparison]
"""
import os
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import optax
import bfd
import bulk
import shear

OUT = sys.argv[1]
D = "../bfd_cnf_imsims/data/"
C = 0.1522
W, DEP, STEPS, B = (int(os.environ.get(k, v)) for k, v in (("WIDTH", 128), ("DEPTH", 4), ("STEPS", 30000), ("BATCH", 4096)))
w = fitsio.read(D + "moments_bulgedisc_g2_bdg2w.fits", columns=["moments", "cov", "dm_dg"])
nw = fitsio.read(D + "moments_bulgedisc_g2_bdg2nw.fits", columns=["moments", "dm_dg"])
m_all = w["moments"].astype(np.float64)
phys = np.asarray(bulk.physical(m_all))
m = m_all[phys]
mu, sd = m.mean(0), m.std(0)
u = jnp.asarray((m - mu) / sd, jnp.float32)
n_tr = int(0.9 * len(u))


class Score(eqx.Module):
    mlp: eqx.nn.MLP

    def __init__(self, key):
        self.mlp = eqx.nn.MLP(5, 5, W, DEP, activation=jax.nn.silu, key=key)

    def __call__(self, x):
        return self.mlp(x)


def sm_loss(net, xb):
    def one(x):
        s, jvp_tr = net(x), jnp.trace(jax.jacfwd(net)(x))
        return 0.5 * jnp.sum(s * s) + jvp_tr
    return jnp.mean(jax.vmap(one)(xb))


net = Score(jr.key(0))
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.warmup_cosine_decay_schedule(0.0, 1e-3, 1000, STEPS, 1e-5)))
st = opt.init(eqx.filter(net, eqx.is_inexact_array))


@eqx.filter_jit
def step(net, st, key):
    xb = u[jr.randint(key, (B,), 0, n_tr)]
    l, g = eqx.filter_value_and_grad(sm_loss)(net, xb)
    up, st = opt.update(g, st, eqx.filter(net, eqx.is_inexact_array))
    return eqx.apply_updates(net, up), st, l


t0, key, ema = time.time(), jr.key(1), None
for i in range(STEPS):
    key, k = jr.split(key)
    net, st, l = step(net, st, k)
    ema = float(l) if ema is None else 0.99 * ema + 0.01 * float(l)
    if (i + 1) % 2000 == 0:
        val = float(eqx.filter_jit(sm_loss)(net, u[n_tr:n_tr + 20000]))
        print(f"step {i + 1}  train SM loss (ema) {ema:.4f}  val {val:.4f}  {time.time() - t0:.0f} s", flush=True)

su = np.concatenate([np.asarray(eqx.filter_jit(jax.vmap(net))(u[i:i + 50000])) for i in range(0, len(u), 50000)])
s_m = su / sd                                            # grad_m log p = grad_u log p / sd
full = np.full((len(m_all), 5), np.nan); full[phys] = s_m
np.savez(OUT, score=full, mu=mu, sd=sd)
print(f"wrote {OUT}", flush=True)

# ---- checks against the twin, in the window cells
Mf, r = m_all[:, 0], m_all[:, 1] / m_all[:, 0]
FE, RE = [2200, 3500, 6000, 12000], [2.2, 2.4, 2.6, 2.8, 3.2, 3.5]
sel = phys & (Mf > FE[0]) & (Mf < FE[-1]) & (r > RE[0]) & (r < RE[-1])
idx = np.flatnonzero(sel)
Sig = np.asarray(bfd.MomentCovariance.bulkUnpack(w["cov"][idx]), np.float64)
Sig = Sig[0] if Sig.ndim == 4 else Sig
cff = np.asarray(w["cov"].reshape(len(w), -1)[idx, 0], np.float64)
scores = {"score-matched": full[idx]}
if len(sys.argv) > 2:
    flow = bulk.load_flow(sys.argv[2], shear.load(D + "moments_bulgedisc_g2_bdg2w.fits")[0], key=jr.key(0), shear=True)
    scores["bulk flow"] = np.concatenate([np.asarray(shear.bulk_score(flow, jnp.asarray(m_all[idx[i:i + 50000]])))
                                          for i in range(0, len(idx), 50000)])
meas = (m_all[idx] - nw["moments"][idx].astype(np.float64)) / (1 - C)
Sw = np.stack([w["dm_dg"][idx, 0, 2], w["dm_dg"][idx, 1, 3]], 1).astype(np.float64)
Sn = np.stack([nw["dm_dg"][idx, 0, 2], nw["dm_dg"][idx, 1, 3]], 1).astype(np.float64)
need = -(Sw - Sn) / (1 - C)                               # the exact noise-part correction, spin-2
bf, br = np.digitize(Mf[idx], FE) - 1, np.digitize(r[idx], RE) - 1
G = np.load(D + "noiseG_bulgedisc_g2_bdg2w.npz")["G"]
terms = {k: np.stack([v[:, 0, 2], v[:, 1, 3]], 1) for k, v in
         ((k, cff[:, None, None] * np.einsum("gij,nj->ngi", G, s)) for k, s in scores.items())}
rng = np.random.default_rng(0)
print("\n(1) Tweedie, <n_w>/sigma: measured | " + " | ".join(scores) + "   (slots Mr, Mc)")
print("(2) noise-G term vs needed, x1e3 of <dm_dg>: needed | " + " | ".join(scores))
for i in range(3):
    for j in range(5):
        k = (bf == i) & (br == j)
        if k.sum() < 50:
            continue
        sig = np.sqrt(np.mean(Sig[k][:, [1, 4], [1, 4]], 0))
        tw = [f"{meas[k, s_].mean() / sig[a]:+.3f}" + "".join(
            f"/{(-np.einsum('ij,nj->ni', np.eye(5), np.einsum('nij,nj->ni', Sig[k], sc[k]))[:, s_]).mean() / sig[a]:+.3f}"
            for sc in scores.values()) for a, s_ in enumerate((1, 4))]
        den = Sw[k].sum()
        bs = np.std([need[k][b].sum() / Sw[k][b].sum() for b in (rng.integers(0, k.sum(), k.sum()) for _ in range(200))]) * 1e3
        ng = f"{1e3 * need[k].sum() / den:+.2f}+-{bs:.2f}" + "".join(f" {1e3 * t[k].sum() / den:+.2f}" for t in terms.values())
        print(f"Mf {FE[i]}-{FE[i + 1]} r {RE[j]}-{RE[j + 1]} n {k.sum():5d}: (1) Mr {tw[0]}  Mc {tw[1]}   (2) {ng}")
print("SCORE MATCH DONE")
