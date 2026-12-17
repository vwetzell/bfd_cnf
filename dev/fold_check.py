"""Fold gate for free-bend flows (2026-12-17, fb4 pre-agreed TRAIN rule; dev/j0b_local/freebend/checks.py's 'folds' part).

usage: python dev/fold_check.py SHEAR_FLOW TEMPLATES TARGETS.fits [TARGETS.fits ...]
The bend's 1 + 2 q dh/dq and log P (g = 0) at every target's OBSERVED moments.  PASS iff no point has mono <= 0 and no
log P is non-finite above the template cut (1200, 1.5) (below it are unphysical noisy moments, Mr <= 0 or Mc <= 0, outside
the chart's domain; the prior is never used there).  Prints one 'fold gate ... PASS|FAIL' line."""
import sys
sys.path.insert(0, ".")
import numpy as np, jax, jax.numpy as jnp, fitsio
import bulk
from models.bijections import EquivariantAutoregressiveLayer

fpath, tpl, tgts = sys.argv[1], sys.argv[2], sys.argv[3:]
m_tr = bulk._split(bulk.load_moments(tpl))[0]
fl = bulk.load_flow(fpath, m_tr, key=jax.random.key(0), **{**bulk.net_kw(fpath), "shear": True})
ch = fl.bijection.bijection.bijections
k = [i for i, b in enumerate(ch) if isinstance(b, EquivariantAutoregressiveLayer) and b.spin2.bend][0]; Lb = ch[k]


def mono(v):
    for b in ch[:k]:
        v = b.transform(v, jnp.zeros(2)) if b.cond_shape else b.transform(v)
    v = Lb.spin0.transform(v); q = v[3] ** 2 + v[4] ** 2
    return 1.0 + 2.0 * q * jax.grad(lambda t: Lb.spin2._h(v, t))(q)


fm = jax.jit(jax.vmap(mono)); fp = jax.jit(jax.vmap(lambda v: fl.log_prob(v, condition=jnp.zeros(2))))
X = np.concatenate([np.asarray(fitsio.read(t, columns=["moments"])["moments"], np.float64) for t in tgts])
mo, lp = [], []
for a in range(0, len(X), 16384):
    xb = jnp.asarray(X[a:a + 16384], jnp.float32); mo.append(np.asarray(fm(xb))); lp.append(np.asarray(fp(xb)))
mo, lp = np.concatenate(mo), np.concatenate(lp)
sel = bulk.selected(X, (1200.0, 1.5))
nf, nnf = int(np.sum(mo <= 0)), int(np.sum(~np.isfinite(lp) & sel))
ok = nf == 0 and nnf == 0
print(f"fold gate {fpath}: {len(X):,} target points  n mono<=0 {nf}  frac mono<0.1 {np.mean(mo < 0.1):.2e}  "
      f"n non-finite logP above cut {nnf} (all rows {int(np.sum(~np.isfinite(lp)))})  min mono {np.nanmin(mo):.3f}  -> {'PASS' if ok else 'FAIL'}", flush=True)
