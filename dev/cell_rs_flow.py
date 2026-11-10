"""Cell R_s11 of one centroid flow against the bdg2n copies (dev/cell_rs.py's saved cop_n sums) and the old bw32n
flow (its saved flow_n sums), same machinery and draws as dev/cell_rs.py (2026-10-19).  GPU.
The copies reference is the per-template-renormalised one (dev/cell_rs_renorm.py) when its sums exist -- the raw
copies' normalisation leaks the faint templates' grid-truncation mass loss into every cell.  The flow's own sums are
saved next to it (logs/desv/cell_rs_flow_<name>.npz) and reused on a rerun.
Usage: XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. python dev/cell_rs_flow.py FLOW TEMPLATES
"""
import os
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
fp, tmpl = sys.argv[1:3]
f0 = fitsio.FITS(D + "copies_bulgedisc_g2_fixed_nl10.fits")
sx = np.asarray(f0["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f0["GALAXIES"].read_column("cov")[:1], np.float64))[0]
kk = jnp.asarray(cm - B.template_cov(D + tmpl), jnp.float32)
F = jax.jit(lambda m: jnp.stack([B.window_prob(m, kk, size, flux) for size, flux in WIN.values()]))
mt = np.asarray(shear.load(D + tmpl)[0])
density = B.build_support_density(mt)
flow = bulk.load_flow(fp, mt[:20000], shear=True, centroid=True)
draw = eqx.filter_jit(jax.vmap(lambda z, c: flow.bijection.transform(z, c)))
Sn, Wn = np.zeros((NCH, 3, len(WIN))), np.zeros((NCH, 3))
key = jr.key(7)
own = f"logs/desv/cell_rs_flow_{os.path.basename(fp).removesuffix('.eqx')}.npz"
if os.path.exists(own):
    Sn, Wn = np.load(own)["S"], np.load(own)["W"]
for ci in range(0 if not os.path.exists(own) else NCH, NCH):
    for bi in range(NBG):
        z = flow.base_dist.sample(jr.fold_in(key, ci * NBG + bi), (BATCH,))
        ms = [np.asarray(draw(z, jnp.broadcast_to(B.condition(jnp.array([g1, 0.0], jnp.float32), jnp.asarray(sx, jnp.float32)),
                                                (BATCH, 5))), np.float64) for g1 in STENCIL]
        ok = np.all([np.isfinite(m).all(-1) for m in ms], 0)
        ok[ok] = np.all([B.in_support_density(m[ok], density) for m in ms], 0)
        for si, m in enumerate(ms):
            Fv = np.asarray(F(jnp.asarray(np.where(ok[:, None], m, 1.0), jnp.float32)), np.float64)
            w = np.where(np.isfinite(Fv).all(0), ok.astype(np.float64), 0.0)
            Wn[ci, si] += w.sum(); Sn[ci, si] += (np.where(w > 0, Fv, 0.0) * w).sum(1)
np.savez(own, S=Sn, W=Wn)
c = np.load("logs/desv/cell_rs_sums.npz")
S = {"new": Sn, "old": c["S_flow_n"][0], "cop": c["S_cop_n"][0]}
W = {"new": Wn, "old": c["W_flow_n"], "cop": c["W_cop_n"]}
if os.path.exists("logs/desv/cell_rs_renorm_sums.npz"):
    rn = np.load("logs/desv/cell_rs_renorm_sums.npz")
    S["cop"], W["cop"] = rn["S_cop_renorm"], rn["W_cop_renorm"]
    print("copies reference: per-template renormalised (dev/cell_rs_renorm.py)")
rs = lambda S_, W_: (lambda P: (P[1] - 2 * P[0] + P[2]) / H ** 2)(S_ / W_[:, None])
val = {k: rs(S[k].sum(0), W[k].sum(0)) for k in S}
rep = {k: np.array([rs(S[k].sum(0) - S[k][i], W[k].sum(0) - W[k][i]) for i in range(NCH)]) for k in S}
err = lambda r: np.sqrt((NCH - 1) / NCH * ((r - r.mean(0)) ** 2).sum(0))
print(f"\nR_s11 per cell: {fp} (new) and bw32n (old) minus the bdg2n copies")
print(f"{'cell':22s} {'R_s copies':>11s} {'new - copies':>17s} {'old - copies':>17s} {'new - old':>17s}")
for w, nm in enumerate(WIN):
    d = lambda a, b: f"{val[a][w] - val[b][w]:+.5f}+/-{np.hypot(err(rep[a][:, w]), err(rep[b][:, w])):.5f}"
    print(f"{nm:22s} {val['cop'][w]:+11.5f} {d('new', 'cop'):>17s} {d('old', 'cop'):>17s} {d('new', 'old'):>17s}")
