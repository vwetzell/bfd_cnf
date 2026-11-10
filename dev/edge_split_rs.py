"""DIAGNOSTIC: split the selection response R_s11 by window edge, flows vs truth.  GPU.
(2026-10-18)  dev/truth_selection_terms.py: both bw32 flows' R_s11 sit 0.006-0.017 below the truth (noiseless copies
of the fixed targets' own galaxies), window dependent.  Edge E's share of R_s(W) is R_s(W) - R_s(W without E): moving E
to the population's edge removes only E's boundary flux (the interior carries none, total mass is shear invariant).
Same machinery as bias.py's flow selection terms: P(g) = E[window_prob(m, K)] over m ~ p(m | g, Sigma_X), taper
0.05 150, --window-jacobian full, g1 stencil (0, +/-0.005), K = C_M - <C_tmpl> (each flow's own; C_M for the truth).
  flow   2^24 draws per stencil point, base noise shared by both flows and all points (paired), 32-group jackknife
  exact  noiseless copies, weights d2u J(m(u, g)) N(X(u, g); 0, Sigma_X), global self-normalised, 32 galaxy chunks
Usage: XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. python dev/edge_split_rs.py
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, bfd, jax, jax.numpy as jnp, jax.random as jr, equinox as eqx
import bias as B, bulk, shear
from imsims.copies import lens_xy, log_jacobian

D = "../bfd_cnf_imsims/data/"
H, NCH, SUB, BATCH, NBG = 0.005, 32, 262144, 131072, 4
B.WINDOW_TAPER = (0.05, 150.0)
BIG = 1e9
WIN = {}
for lab, c in (("s20", 3.5), ("s30", 3.0)):
    WIN[lab] = ((2.2, c), (2200, 20000))
    WIN[lab + "_noceil"] = ((2.2, BIG), (2200, 20000))
    WIN[lab + "_nofloor"] = ((0.0, c), (2200, 20000))
    WIN[lab + "_nocap"] = ((2.2, c), (2200, BIG))
EDGES = ["ceil", "floor", "cap"]   # flux floor = the remainder: moving it to Mf -> 0 pulls in the faint region
STENCIL = (0.0, H, -H)
FLOWS = {"bdg2d": ("flows/desm/centroid_tnc15c_bw32.eqx", "moments_bulgedisc_g2_bdg2d.fits"),
         "bdg2n": ("flows/desm/centroid_n15c_bw32n.eqx", "moments_bulgedisc_g2_bdg2n.fits")}

f0 = fitsio.FITS(D + "copies_bulgedisc_g2_fixed_nl10.fits")
sx = np.asarray(f0["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f0["GALAXIES"].read_column("cov")[:1], np.float64))[0]


def make_F(k):
    kk = jnp.asarray(k, jnp.float32)
    return jax.jit(lambda m: jnp.stack([B.window_prob(m, kk, size, flux) for size, flux in WIN.values()]))


S = {k: np.zeros((NCH, 3, len(WIN))) for k in ["exact", *FLOWS]}
Wt = {k: np.zeros((NCH, 3)) for k in S}


def acc(name, ci, si, Fv, w):
    w = np.where(np.isfinite(Fv).all(0), w, 0.0)          # bias.py drops non-finite selection draws
    Wt[name][ci, si] += w.sum()
    S[name][ci, si] += (np.where(w > 0, Fv, 0.0) * w).sum(1)


key = jr.key(7)
NDROP = {}
for name, (fp, tmpl) in FLOWS.items():
    F = make_F(cm - B.template_cov(D + tmpl))
    mt = np.asarray(shear.load(D + tmpl)[0])
    density = B.build_support_density(mt)                  # bias.py's selection-draw guard, from the flow's own templates
    flow = bulk.load_flow(fp, mt[:20000], shear=True, centroid=True)
    draw = eqx.filter_jit(jax.vmap(lambda z, c: flow.bijection.transform(z, c)))
    NDROP[name] = 0
    for ci in range(NCH):
        for bi in range(NBG):
            z = flow.base_dist.sample(jr.fold_in(key, ci * NBG + bi), (BATCH,))
            ms = [np.asarray(draw(z, jnp.broadcast_to(B.condition(jnp.array([g1, 0.0], jnp.float32),
                                                                 jnp.asarray(sx, jnp.float32)), (BATCH, 5))), np.float64)
                  for g1 in STENCIL]
            ok = np.all([np.isfinite(m).all(-1) for m in ms], 0)      # as bias.selection_terms: every stencil point
            ok[ok] = np.all([B.in_support_density(m[ok], density) for m in ms], 0)
            NDROP[name] += int((~ok).sum())
            for si, m in enumerate(ms):
                acc(name, ci, si, np.asarray(F(jnp.asarray(np.where(ok[:, None], m, 1.0), jnp.float32)), np.float64),
                    ok.astype(np.float64))
    print(f"  {name} done, dropped {NDROP[name]} of {NCH * NBG * BATCH} draws", flush=True)
    del flow, draw

F = make_F(cm)
gal = f0["COPIES"].read_column("gal")
ng = int(gal.max()) + 1
gb = np.searchsorted(gal, [k * ng // NCH for k in range(NCH + 1)])
for ci in range(NCH):
    c = f0["COPIES"].read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"],
                          rows=np.arange(gb[ci], gb[ci + 1]))
    for si, g1 in enumerate(STENCIL):
        ml = np.asarray(c["moments"], np.float64) + g1 * c["dm_dg"][:, 0] + 0.5 * g1 * g1 * c["d2m_dg2"][:, 0]
        x = lens_xy(c, np.array([g1, 0.0]))
        det = sx[0] * sx[2] - sx[1] ** 2
        lw = (np.log(c["da"]) + log_jacobian(ml)
              - 0.5 * (sx[2] * x[:, 0] ** 2 - 2 * sx[1] * x[:, 0] * x[:, 1] + sx[0] * x[:, 1] ** 2) / det)
        Fv = np.concatenate([np.asarray(F(jnp.asarray(ml[j:j + SUB], jnp.float32)), np.float64)
                             for j in range(0, len(ml), SUB)], axis=1)
        acc("exact", ci, si, Fv, np.where(np.isfinite(lw), np.exp(lw), 0.0))
    print(f"  exact chunk {ci + 1}/{NCH}", file=sys.stderr, flush=True)
np.savez("logs/desv/edge_split_rs_sums.npz", **{f"S_{k}": v for k, v in S.items()}, **{f"W_{k}": v for k, v in Wt.items()})


def rs(S_, W_):
    P = S_ / W_[:, None]
    d = dict(zip(WIN, (P[1] - 2 * P[0] + P[2]) / H ** 2))
    out = []
    for lab in ("s20", "s30"):
        e = [d[lab] - d[f"{lab}_no{x}"] for x in EDGES]
        out += [d[lab]] + e + [d[lab] - sum(e)]
    return np.array(out)


val = {k: rs(S[k].sum(0), Wt[k].sum(0)) for k in S}
rep = {k: np.array([rs(S[k].sum(0) - S[k][i], Wt[k].sum(0) - Wt[k][i]) for i in range(NCH)]) for k in S}
err = lambda r: np.sqrt((NCH - 1) / NCH * ((r - r.mean(0)) ** 2).sum(0))
rows = ["R_s11 total", "ceiling edge", "size floor 2.2", "flux cap 20000", "flux floor+corners"]
for wi, lab in enumerate(("sel20k (ceiling 3.5)", "sz30 (ceiling 3.0)")):
    print(f"\n{lab}: R_s11 by edge (jackknife errors; flow - exact errors in quadrature)")
    print(f"{'':16s} {'exact':>17s} {'bdg2d':>17s} {'bdg2n':>17s} {'bdg2d - exact':>17s} {'bdg2n - exact':>17s} {'bdg2d - bdg2n':>17s}")
    for ri, rn in enumerate(rows):
        k = wi * 5 + ri
        cells = [f"{val[s][k]:+.5f}+/-{err(rep[s][:, k]):.5f}" for s in ("exact", "bdg2d", "bdg2n")]
        for s in ("bdg2d", "bdg2n"):
            cells.append(f"{val[s][k] - val['exact'][k]:+.5f}+/-{np.hypot(err(rep[s][:, k]), err(rep['exact'][:, k])):.5f}")
        cells.append(f"{val['bdg2d'][k] - val['bdg2n'][k]:+.5f}+/-{err(rep['bdg2d'][:, k] - rep['bdg2n'][:, k]):.5f}")
        print(f"{rn:16s} " + " ".join(f"{x:>17s}" for x in cells))
