"""Exact last-layer least squares for a frozen shear stage's coherent response (2026-10-31, FINAL_VALIDATION_RESULTS 5.17).

SGD leaves the shear stage's coherent response (E[dm_dg + noise-G | m] at the 1e-3 level) wherever minibatch noise
stops it: the per-template deriv regression is ~49% irreducible scatter, so that direction is nearly flat
(dev/nersc deriv_refit.py).  The layer's dm/dg is linear in the coefficient net's LAST Linear layer up to the rational
squash (identity for spin-0, ~0.3% for spin-2), so the Q part of shear.py's deriv loss restricted to that layer is a
weighted least-squares problem: accumulate its normal equations over all training templates in float64 (one pass) and
solve; Gauss-Newton repeats for the squash.  Same estimand and loss normalisation as shear.train (per-partial
partial_norms, _scale, template cut, noise-G target); only the R part and the NLL are left out (corrected m depends on
P and dP/dg errors; d2P errors cancel against R_s), and both are reported before/after.
Reports per flow: Q-part loss, R-part loss, val NLL, and the misfit (layer - target er, x1e-4) in window templates
in-sample and held out; then the paired seed difference.  Pass: s11 - s8 bright-round within ~0.3e-4.
Usage: python dev/shear_lastlayer.py TRAIN_DATA NOISE_G SHEAR_A.eqx SHEAR_B.eqx [...]   (writes <flow>_ll.eqx beside each)
"""
import os
import shutil
import sys

import equinox as eqx
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
import bulk  # noqa: E402
import shear  # noqa: E402
from models.shear import dm_dg  # noqa: E402

TD, NG, FLOWS = sys.argv[1], sys.argv[2], sys.argv[3:]
CUT, CH, NGN, NEV = (1200.0, 1.5), 1024, 3, 40000
jax.config.update("jax_default_matmul_precision", "highest")   # TF32 would cost the normal equations their 1e-3 signal
FE = np.array([2200, 4000, 7000, 12000, 20000, 40000, 90001.0])
EE = np.array([0, 0.1, 0.2, 0.3, 0.5])

m_all, q_all, r_all = shear.load(TD)
t_ = fitsio.read(TD, columns=["moments", "cov"])
cff = t_["cov"][bulk.physical(np.asarray(t_["moments"], np.float64)), 0]
n_train = int(0.9 * len(m_all))
rr = m_all[:, 1] / m_all[:, 0]
win = np.asarray(bulk.selected(m_all, CUT)) & (m_all[:, 0] >= 2200) & (m_all[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5)
ev_in = np.flatnonzero(win[:n_train])[:NEV]
ev_out = n_train + np.flatnonzero(win[n_train:])[:NEV]


def cells(m):
    e = np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
    return {"window": np.ones(len(m), bool), "bright-round": (m[:, 0] >= 7000) & (e < 0.2),
            "bright-ellip": (m[:, 0] >= 7000) & (e >= 0.3) & (e < 0.5),
            "faint-ellip": (m[:, 0] < 4000) & (e >= 0.3) & (e < 0.5)}, np.digitize(m[:, 0], FE) - 1, np.digitize(e, EE) - 1


def q_only(layer, m, chart):
    f = lambda g: chart.inverse(layer.shear(chart.transform(m), g))
    return jax.jacfwd(f)(jnp.zeros(2)).T            # (2, 5), dm_dg's first output without the second-order pass


def chunked(x, fill):
    """Host array -> device (n_chunks, CH, ...), padded with `fill` rows: one transfer, then everything stays on device."""
    nc = -(-len(x) // CH)
    pad = np.broadcast_to(fill, (nc * CH - len(x),) + x.shape[1:])
    return jnp.asarray(np.concatenate([x, pad]).reshape((nc, CH) + x.shape[1:]), jnp.float32)


def on_device_map(fn, x, fill):
    """fn over CH-row chunks of x inside one jitted lax.map; one transfer in, one out."""
    return np.asarray(jax.jit(lambda xs: jax.lax.map(fn, xs))(chunked(x, fill))).reshape((-1,) + fn_shape(fn, x))[:len(x)]


fn_shape = lambda fn, x: jax.eval_shape(fn, jax.ShapeDtypeStruct((CH,) + x.shape[1:], jnp.float32)).shape[1:]


er = lambda v, m: (v[:, 0, 2] + v[:, 1, 3]) / (2 * m[:, 1])
# GLS=1: weight the Q residual by the inverse conditional covariance of its target given m (generalised least squares)
# instead of shear.train's per-partial RMS -- the efficient estimator of the same conditional mean.  Covariance per
# (log Mf, |e|) cell of the per-template target (raw dm_dg, so identical for every flow; the noise-G term is a smooth
# function of m and adds no scatter), in each template's own e-frame (spin-2 rotation of g and M1/M2 by -arg(e), so
# isotropy is respected), about a quadratic fit in the standardised invariants within the cell (FINAL_VALIDATION 5.17).
GLS = os.environ.get("GLS") == "1"


def rot_R(m):
    b = -np.arctan2(m[:, 3], m[:, 2])
    c, s_ = np.cos(b), np.sin(b)
    return np.stack([np.stack([c, -s_], -1), np.stack([s_, c], -1)], -2)          # (n, 2, 2)


def rotate(q, R, xp=np):
    """(n, 2, 5[, P]) partials dM_k/dg_a in each template's e-frame: g index by R, the M1/M2 pair by R as well."""
    out = xp.einsum("nab,nb...->na...", R, q)
    s2 = xp.einsum("nak...,nbk->nab...", out[:, :, 2:4], R)
    return xp.concatenate([out[:, :, :2], s2, out[:, :, 4:]], axis=2)


def gls_tables(m, q, sc, sel, nfb=8, eb=(0, 0.1, 0.2, 0.3, 0.5, 1.01), nmin=300):
    y = rotate(q / sc, rot_R(m)).reshape(len(m), 10)
    lf, e = np.log10(m[:, 0]), np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
    fb = np.linspace(np.log10(CUT[0]), lf[sel].max() + 1e-9, nfb + 1)
    ne = len(eb) - 1
    ci = np.clip(np.digitize(lf, fb) - 1, 0, nfb - 1) * ne + np.clip(np.digitize(e, eb) - 1, 0, ne - 1)
    tabs, worst = np.zeros((nfb * ne, 10, 10)), []
    for c in range(nfb * ne):
        b = sel & (ci == c)
        if b.sum() < nmin:
            b = sel & (ci // ne == c // ne)                                     # sparse cell: its flux row's covariance
        x = np.stack([lf[b], m[b, 1] / m[b, 0], m[b, 4] / m[b, 1], e[b]], 1)
        x = (x - x.mean(0)) / (x.std(0) + 1e-12)
        X = np.concatenate([np.ones((b.sum(), 1)), x, x ** 2,
                            np.stack([x[:, i] * x[:, j] for i in range(4) for j in range(i + 1, 4)], 1)], 1)
        r_ = y[b] - X @ np.linalg.lstsq(X, y[b], rcond=None)[0]
        C = r_.T @ r_ / (b.sum() - X.shape[1])
        lam, U = np.linalg.eigh(C)
        # Exact identities have ZERO conditional variance and are dropped (pseudo-inverse), not floored: dM2/dg1 = dM1/dg2
        # in every template (the symmetric spin-2 block, var 1e-18 of max), which the layer also satisfies.
        keep = lam > lam.max() * 1e-10
        worst.append(lam[keep].min() / lam.max())
        tabs[c] = np.where(keep[:, None], U.T / np.sqrt(np.where(keep, lam, 1.0))[:, None], 0.0)
    print(f"  GLS: {nfb * ne} cells; eigenvalue ratio min/max per cell: median {np.median(worst):.1e}, smallest "
          f"{min(worst):.1e} (exact-identity directions dropped)", flush=True)
    return tabs, ci


res = {}
for path in FLOWS:
    name = os.path.basename(path)[:-4]
    flow = bulk.load_flow(path, m_all[:20000], key=jr.key(0), shear=True)
    chart, layer0 = shear._chart(flow), shear._shear_layer(flow)
    d_ = shear.noise_g_term(shear.bulk_score(flow, jnp.asarray(m_all)), cff, NG)
    d_ = np.where(np.asarray(bulk.selected(m_all, CUT))[:, None, None], d_, 0.0)
    qt_all = q_all + d_
    mt, qt, rt = m_all[:n_train], qt_all[:n_train], r_all[:n_train]
    nq, nr = (np.asarray(x, np.float64) for x in shear.partial_norms(jnp.asarray(mt), jnp.asarray(qt), jnp.asarray(rt)))
    sel = np.asarray(bulk.selected(mt, CUT))
    sc = np.asarray(shear._scale(jnp.asarray(mt)), np.float64)[:, None, :]      # (n, 1, 5)
    W0, b0 = layer0.coeffs.net.layers[-1].weight, layer0.coeffs.net.layers[-1].bias
    shapeW, P = W0.shape, W0.size + b0.size
    put = lambda th: eqx.tree_at(lambda l: (l.coeffs.net.layers[-1].weight, l.coeffs.net.layers[-1].bias), layer0,
                                 (th[:W0.size].reshape(shapeW), th[W0.size:]))
    qfun = lambda th: jax.vmap(lambda m: q_only(put(th), m, chart))
    rfun = lambda th: jax.vmap(lambda m: dm_dg(put(th), m, chart)[1])
    fill = mt[sel][0]                                                       # a valid row for padding (masked out)
    nc = -(-n_train // CH)
    Md, Qd = chunked(mt, fill), chunked(qt, qt[sel][0])
    Wd = chunked(1.0 / (sc * nq) * np.ones((1, 2, 1)), 0.0)                 # per-partial normalisation, (n, 2, 5)
    OKd = jnp.asarray(np.concatenate([sel, np.zeros(nc * CH - n_train, bool)]).reshape(nc, CH))
    if GLS:
        tabs, ci = gls_tables(mt, q_all[:n_train], sc, sel)
        Tb = jnp.asarray(tabs, jnp.float32)
        Sd, Rd = chunked(1.0 / sc, 1.0), chunked(rot_R(mt), np.eye(2))
        Cd = jnp.asarray(np.concatenate([ci, np.zeros(nc * CH - n_train, int)]).reshape(nc, CH))
        whiten = lambda x, s_, R, c: jnp.einsum("nij,nj...->ni...", Tb[c], rotate(x * s_.reshape(s_.shape + (1,) * (x.ndim - 3)),
                                                                                    R, jnp).reshape((x.shape[0], 10) + x.shape[3:]))
    else:
        Sd = Rd = Cd = OKd

    @jax.jit
    def normal_eq(th):
        """Sum over all training chunks of J^T J and J^T rho, on device, Kahan-compensated float32 accumulators."""
        def body(carry, xs):
            A, Ac, g, gc = carry
            m, q, w, ok, s_, R, c = xs
            J = jax.vmap(lambda mi: jax.jacfwd(lambda t: q_only(put(t), mi, chart))(th))(m)      # (CH, 2, 5, P)
            r = qfun(th)(m) - q
            if GLS:
                J = jnp.where(ok[:, None, None], whiten(J, s_, R, c), 0.0).reshape(-1, P)
                r = jnp.where(ok[:, None], whiten(r, s_, R, c), 0.0).reshape(-1)
            else:
                J = jnp.where(ok[:, None, None, None], J * w[..., None], 0.0).reshape(-1, P)
                r = jnp.where(ok[:, None, None], r * w, 0.0).reshape(-1)
            y = J.T @ J - Ac; t = A + y; Ac = (t - A) - y; A = t
            y2 = J.T @ r - gc; t2 = g + y2; gc = (t2 - g) - y2; g = t2
            return (A, Ac, g, gc), None
        z2, z1 = jnp.zeros((P, P)), jnp.zeros(P)
        (A, _, g, _), _ = jax.lax.scan(body, (z2, z2, z1, z1), (Md, Qd, Wd, OKd, Sd, Rd, Cd))
        return A, g

    def report(th, tag):
        out = {}
        for lab, ev in (("in", ev_in), ("out", ev_out)):
            me = m_all[ev]
            v = on_device_map(qfun(th), me, me[0]).astype(np.float64)
            x = er(v, me) - er(qt_all[ev], me)
            out[lab] = (x, me)
        sub = np.flatnonzero(sel)[:: max(1, sel.sum() // 60000)]
        vq = on_device_map(qfun(th), mt[sub], mt[sub][0]).astype(np.float64)
        vr = on_device_map(rfun(th), mt[sub], mt[sub][0]).astype(np.float64)
        LQ = np.mean(((vq - qt[sub]) / sc[sub] / nq) ** 2)
        LR = np.mean(((vr - rt[sub]) / sc[sub] / nr) ** 2)
        model = eqx.tree_at(lambda f: shear._shear_layer(f), flow, put(th))
        va = slice(n_train, n_train + 20000)
        nll = shear.val_nll(model, (jnp.asarray(m_all[va]), jnp.asarray(qt_all[va]), jnp.asarray(r_all[va])), jr.key(7), cut=CUT)
        c_in, _, _ = cells(out["in"][1]); c_out, _, _ = cells(out["out"][1])
        print(f"  {tag:10s} Q-loss {LQ:.6f}  R-loss {LR:.6f}  val NLL {nll:.5f} | misfit x1e-4 in / out: " +
              "  ".join(f"{k} {1e4 * out['in'][0][c_in[k]].mean():+6.1f}/{1e4 * out['out'][0][c_out[k]].mean():+6.1f}" for k in c_in),
              flush=True)
        return out, model

    th = jnp.concatenate([W0.ravel(), b0])
    print(f"\n=== {name}: last layer {shapeW} + bias = {P} parameters; {sel.sum()} selected training templates", flush=True)
    out0, _ = report(th, "before")
    for it in range(NGN):
        A, g = (np.asarray(x, np.float64) for x in normal_eq(th))          # one P x P transfer per Gauss-Newton step
        A = 0.5 * (A + A.T)
        ev_, U = np.linalg.eigh(A)
        keep = ev_ > ev_.max() * 1e-12
        step = -(U[:, keep] @ ((U[:, keep].T @ g) / ev_[keep]))
        th = th + jnp.asarray(step, jnp.float32)
        print(f"  GN {it + 1}: cond {ev_.max() / ev_[keep].min():.2e} ({(~keep).sum()} null dirs), |step|/|theta| "
              f"{np.linalg.norm(step) / float(jnp.linalg.norm(th)):.2e}", flush=True)
        out1, model = report(th, f"after GN{it + 1}")
    outp = path[:-4] + ("_gls.eqx" if GLS else "_ll.eqx")
    eqx.tree_serialise_leaves(outp, model)
    if os.path.exists(path + ".json"):
        shutil.copy(path + ".json", outp + ".json")
    res[name] = (out0, out1)

names = list(res)
for nb in names[1:]:
    print(f"\n===== {nb} - {names[0]}, misfit difference x1e-4 (in-sample window templates), before -> after =====")
    for which, k in (("before", 0), ("after", 1)):
        xa, ma = res[names[0]][k]["in"]; xb, _ = res[nb][k]["in"]
        d = xb - xa
        c, ib, ie = cells(ma)
        print(f"  {which}: " + "  ".join(f"{lab} {1e4 * d[c[lab]].mean():+6.2f}" for lab in c))
        for j in range(len(FE) - 1):
            print(f"     Mf {int(FE[j]):>6d}  " + " ".join(f"{1e4 * d[(ib == j) & (ie == q)].mean():+7.1f}" for q in range(len(EE) - 1)))
print("\nLAST LAYER DONE")
