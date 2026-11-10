"""DIAGNOSTIC: which training stage loses the second-order shear response?  GPU.
(2026-10-18)  dev/cell_rs.py: both bw32 centroid flows' R_s11 runs ~0.02 below their own copies at sel20k, spread
over every cell.  Here the SHEAR-stage flows (no centroid layer) against the templates they were trained on, lensed
by their exact dm_dg / d2m_dg2 (shear.lens) -- that stage's own training target, no copies, no centroid
marginalisation.  Same cells, kernel K = C_M - <C_tmpl>, taper, jac full, h = 0.005, bias.py's draw filters.
The centroid-stage numbers (flow vs copies) are re-read from logs/desv/cell_rs_sums.npz.
Usage: XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. python dev/stage_rs.py
"""
import sys
sys.path.insert(0, ".")
import numpy as np, fitsio, bfd, jax, jax.numpy as jnp, jax.random as jr, equinox as eqx
import bias as B, bulk, shear

D = "../bfd_cnf_imsims/data/"
H, NCH, BATCH, NBG = 0.005, 32, 131072, 4
B.WINDOW_TAPER = (0.05, 150.0)
SB, FB = [2.2, 2.6, 3.0, 3.5], [2200, 3000, 5000, 20000]
WIN = {"sel20k": ((2.2, 3.5), (2200, 20000))}
for i in range(3):
    for j in range(3):
        WIN[f"s{SB[i]}-{SB[i + 1]} f{FB[j]}-{FB[j + 1]}"] = ((SB[i], SB[i + 1]), (FB[j], FB[j + 1]))
STENCIL = (0.0, H, -H)
STAGES = {"d": ("flows/desm/shear_bw32.eqx", "moments_bulgedisc_g2_bdg2d.fits"),
          "n": ("flows/desm/shear_bw32n.eqx", "moments_bulgedisc_g2_bdg2n.fits")}
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(fitsio.read(D + "copies_bulgedisc_g2_fixed_nl10.fits", "GALAXIES",
                                                            columns=["cov"], rows=[0])["cov"], np.float64))[0]

S, Wt = {}, {}


def acc(name, ci, si, Fv, w):
    w = np.where(np.isfinite(Fv).all(0), w, 0.0)
    Wt[name][ci, si] += w.sum()
    S[name][ci, si] += (np.where(w > 0, Fv, 0.0) * w).sum(1)


key = jr.key(7)
for tag, (fp, tmpl) in STAGES.items():
    kk = jnp.asarray(cm - B.template_cov(D + tmpl), jnp.float32)
    F = jax.jit(lambda m: jnp.stack([B.window_prob(m, kk, size, flux) for size, flux in WIN.values()]))
    tm, tdm, td2m = (np.asarray(v) for v in shear.load(D + tmpl))
    density = B.build_support_density(tm)
    for name in (f"shear_flow_{tag}", f"templates_{tag}"):
        S[name] = np.zeros((NCH, 3, len(WIN))); Wt[name] = np.zeros((NCH, 3))
    # templates: each lensed by its own exact derivatives (equal weights)
    gb = [k * len(tm) // NCH for k in range(NCH + 1)]
    for ci in range(NCH):
        sl = slice(gb[ci], gb[ci + 1])
        for si, g1 in enumerate(STENCIL):
            g = jnp.broadcast_to(jnp.array([g1, 0.0], jnp.float32), (gb[ci + 1] - gb[ci], 2))
            m = shear.lens(jnp.asarray(tm[sl], jnp.float32), jnp.asarray(tdm[sl], jnp.float32), jnp.asarray(td2m[sl], jnp.float32), g)
            acc(f"templates_{tag}", ci, si, np.asarray(F(m), np.float64), np.ones(gb[ci + 1] - gb[ci]))
    # shear-stage flow draws, condition = g only
    flow = bulk.load_flow(fp, tm[:20000], shear=True)
    draw = eqx.filter_jit(jax.vmap(lambda z, c: flow.bijection.transform(z, c)))
    for ci in range(NCH):
        for bi in range(NBG):
            z = flow.base_dist.sample(jr.fold_in(key, ci * NBG + bi), (BATCH,))
            ms = [np.asarray(draw(z, jnp.broadcast_to(jnp.array([g1, 0.0], jnp.float32), (BATCH, 2))), np.float64)
                  for g1 in STENCIL]
            ok = np.all([np.isfinite(m).all(-1) for m in ms], 0)
            ok[ok] = np.all([B.in_support_density(m[ok], density) for m in ms], 0)
            for si, m in enumerate(ms):
                acc(f"shear_flow_{tag}", ci, si,
                    np.asarray(F(jnp.asarray(np.where(ok[:, None], m, 1.0), jnp.float32)), np.float64), ok.astype(np.float64))
    print(f"  stage {tag} done", flush=True)
    del flow, draw

c = np.load("logs/desv/cell_rs_sums.npz")
for k in ("flow_d", "flow_n", "cop_d", "cop_n"):
    S[k], Wt[k] = c[f"S_{k}"][0], c[f"W_{k}"]
np.savez("logs/desv/stage_rs_sums.npz", **{f"S_{k}": v for k, v in S.items()}, **{f"W_{k}": v for k, v in Wt.items()})


def rs(S_, W_):
    P = S_ / W_[:, None]
    return (P[1] - 2 * P[0] + P[2]) / H ** 2


val = {k: rs(S[k].sum(0), Wt[k].sum(0)) for k in S}
rep = {k: np.array([rs(S[k].sum(0) - S[k][i], Wt[k].sum(0) - Wt[k][i]) for i in range(NCH)]) for k in S}
err = lambda r: np.sqrt((NCH - 1) / NCH * ((r - r.mean(0)) ** 2).sum(0))
pairs = [("shear_flow_d", "templates_d"), ("shear_flow_n", "templates_n"), ("flow_d", "cop_d"), ("flow_n", "cop_n")]
print(f"\nR_s11 per cell, flow minus its own training target (jackknife errors in quadrature)")
print(f"{'cell':22s} {'R_s templates_d':>15s} " + " ".join(f"{a + ' - ' + b:>27s}" for a, b in pairs))
for w, nm in enumerate(WIN):
    cells = [f"{val[a][w] - val[b][w]:+.5f}+/-{np.hypot(err(rep[a][:, w]), err(rep[b][:, w])):.5f}" for a, b in pairs]
    print(f"{nm:22s} {val['templates_d'][w]:+15.5f} " + " ".join(f"{x:>27s}" for x in cells))
