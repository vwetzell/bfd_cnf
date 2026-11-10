"""DIAGNOSTIC: where the flows' selection response R_s11 goes wrong -- a cell map, flows vs their copies vs truth.  GPU.
(2026-10-18)  dev/edge_split_rs.py: both bw32 flows under-respond at the flux floor (-0.027, the same in both), mostly
at Mr/Mf < 3.0.  Here the sel20k window is tiled into cells (Mr/Mf 2.2-2.6-3.0-3.5 x Mf 2200-3000-5000-20000; tapered
edges are complementary, so the cells sum to sel20k) and R_s11 = d2/dg1^2 E[window_prob] is computed per cell, with
bias.py's selection machinery (taper 0.05 150, jac full, h = 0.005, K = C_M - <C_tmpl>):
  flow_d/n  the bdg2d / bdg2n bw32 flows, 2^24 paired draws, finite + k-NN support at every stencil point (as bias.py)
  cop_d/n   each flow's own training copies (tn15c / des15c), eq-36 weights at the fixed Sigma_X, own kernel
  exact     noiseless copies of the fixed targets' own galaxies, kernel C_M (the truth)
flow - copies is the flow's fidelity to its data; copies - exact is the data (+ deconvolution) against truth.
Spill: the same sums restricted to draws/copies whose g = 0 moments lie in the censored region (below
--template-cut 1200 1.5), where a flow is shaped by the censored likelihood only.
Usage: XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. python dev/cell_rs.py
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, bfd, jax, jax.numpy as jnp, jax.random as jr, equinox as eqx
import bias as B, bulk, shear
from imsims.copies import lens_xy, log_jacobian

D = "../bfd_cnf_imsims/data/"
H, NCH, SUB, BATCH, NBG = 0.005, 32, 262144, 131072, 4
B.WINDOW_TAPER = (0.05, 150.0)
CUT = (1200.0, 1.5)
SB, FB = [2.2, 2.6, 3.0, 3.5], [2200, 3000, 5000, 20000]
WIN = {"sel20k": ((2.2, 3.5), (2200, 20000))}
for i in range(3):
    for j in range(3):
        WIN[f"s{SB[i]}-{SB[i + 1]} f{FB[j]}-{FB[j + 1]}"] = ((SB[i], SB[i + 1]), (FB[j], FB[j + 1]))
STENCIL = (0.0, H, -H)
FLOWS = {"flow_d": ("flows/desm/centroid_tnc15c_bw32.eqx", "moments_bulgedisc_g2_bdg2d.fits"),
         "flow_n": ("flows/desm/centroid_n15c_bw32n.eqx", "moments_bulgedisc_g2_bdg2n.fits")}
COPIES = {"cop_d": ("copies_bulgedisc_g2_bdg2d_tn15c.fits", "moments_bulgedisc_g2_bdg2d.fits"),
          "cop_n": ("copies_bulgedisc_g2_bdg2n_des15c.fits", "moments_bulgedisc_g2_bdg2n.fits"),
          "exact": ("copies_bulgedisc_g2_fixed_nl10.fits", None)}

f0 = fitsio.FITS(D + "copies_bulgedisc_g2_fixed_nl10.fits")
sx = np.asarray(f0["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f0["GALAXIES"].read_column("cov")[:1], np.float64))[0]
kern = lambda tmpl: cm if tmpl is None else cm - B.template_cov(D + tmpl)


def make_F(k):
    kk = jnp.asarray(k, jnp.float32)
    return jax.jit(lambda m: jnp.stack([B.window_prob(m, kk, size, flux) for size, flux in WIN.values()]))


names = list(FLOWS) + list(COPIES)
S = {k: np.zeros((2, NCH, 3, len(WIN))) for k in names}   # [all, censored-region only]
Wt = {k: np.zeros((NCH, 3)) for k in names}


def acc(name, ci, si, Fv, w, cens):
    w = np.where(np.isfinite(Fv).all(0), w, 0.0)
    Wt[name][ci, si] += w.sum()
    Fw = np.where(w > 0, Fv, 0.0) * w
    S[name][0, ci, si] += Fw.sum(1)
    S[name][1, ci, si] += Fw[:, cens].sum(1)


key = jr.key(7)
for name, (fp, tmpl) in FLOWS.items():
    F = make_F(kern(tmpl))
    mt = np.asarray(shear.load(D + tmpl)[0])
    density = B.build_support_density(mt)
    flow = bulk.load_flow(fp, mt[:20000], shear=True, centroid=True)
    draw = eqx.filter_jit(jax.vmap(lambda z, c: flow.bijection.transform(z, c)))
    for ci in range(NCH):
        for bi in range(NBG):
            z = flow.base_dist.sample(jr.fold_in(key, ci * NBG + bi), (BATCH,))
            ms = [np.asarray(draw(z, jnp.broadcast_to(B.condition(jnp.array([g1, 0.0], jnp.float32),
                                                                 jnp.asarray(sx, jnp.float32)), (BATCH, 5))), np.float64)
                  for g1 in STENCIL]
            ok = np.all([np.isfinite(m).all(-1) for m in ms], 0)
            ok[ok] = np.all([B.in_support_density(m[ok], density) for m in ms], 0)
            cens = ok & ~bulk.selected(np.where(ok[:, None], ms[0], 1.0), CUT)
            for si, m in enumerate(ms):
                acc(name, ci, si, np.asarray(F(jnp.asarray(np.where(ok[:, None], m, 1.0), jnp.float32)), np.float64),
                    ok.astype(np.float64), cens)
    print(f"  {name} done", flush=True)
    del flow, draw

for name, (cf, tmpl) in COPIES.items():
    F = make_F(kern(tmpl))
    f = fitsio.FITS(D + cf)
    gal = f["COPIES"].read_column("gal")
    ng = int(gal.max()) + 1
    gb = np.searchsorted(gal, [k * ng // NCH for k in range(NCH + 1)])
    for ci in range(NCH):
        c = f["COPIES"].read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"],
                             rows=np.arange(gb[ci], gb[ci + 1]))
        cens = ~bulk.selected(np.asarray(c["moments"], np.float64), CUT)
        for si, g1 in enumerate(STENCIL):
            ml = np.asarray(c["moments"], np.float64) + g1 * c["dm_dg"][:, 0] + 0.5 * g1 * g1 * c["d2m_dg2"][:, 0]
            x = lens_xy(c, np.array([g1, 0.0]))
            det = sx[0] * sx[2] - sx[1] ** 2
            lw = (np.log(c["da"]) + log_jacobian(ml)
                  - 0.5 * (sx[2] * x[:, 0] ** 2 - 2 * sx[1] * x[:, 0] * x[:, 1] + sx[0] * x[:, 1] ** 2) / det)
            Fv = np.concatenate([np.asarray(F(jnp.asarray(ml[j:j + SUB], jnp.float32)), np.float64)
                                 for j in range(0, len(ml), SUB)], axis=1)
            acc(name, ci, si, Fv, np.where(np.isfinite(lw), np.exp(lw), 0.0), cens)
        print(f"  {name} chunk {ci + 1}/{NCH}", file=sys.stderr, flush=True)
    print(f"  {name} done", flush=True)
np.savez("logs/desv/cell_rs_sums.npz", **{f"S_{k}": v for k, v in S.items()}, **{f"W_{k}": v for k, v in Wt.items()})


def rs(S_, W_):
    P = S_ / W_[:, None]
    return np.concatenate([(P[1] - 2 * P[0] + P[2]) / H ** 2, P[0]])


nw = len(WIN)
val = {(k, a): rs(S[k][a].sum(0), Wt[k].sum(0)) for k in names for a in (0, 1)}
rep = {(k, a): np.array([rs(S[k][a].sum(0) - S[k][a][i], Wt[k].sum(0) - Wt[k][i]) for i in range(NCH)])
       for k in names for a in (0, 1)}
err = lambda r: np.sqrt((NCH - 1) / NCH * ((r - r.mean(0)) ** 2).sum(0))
cmp = [("flow_d", "exact"), ("flow_n", "exact"), ("flow_d", "cop_d"), ("flow_n", "cop_n"), ("cop_d", "exact"),
       ("cop_n", "exact"), ("flow_d", "flow_n")]
print(f"\nR_s11 per cell (errors: jackknife over {NCH} groups, in quadrature for differences)")
print(f"{'cell':22s} {'P_s exact':>9s} {'R_s exact':>17s} " + " ".join(f"{a + '-' + b:>17s}" for a, b in cmp))
for w, nm in enumerate(WIN):
    cells = []
    for a, b in cmp:
        d = val[(a, 0)][w] - val[(b, 0)][w]
        e = (err(rep[(a, 0)][:, w] - rep[(b, 0)][:, w]) if (a, b) == ("flow_d", "flow_n")
             else np.hypot(err(rep[(a, 0)][:, w]), err(rep[(b, 0)][:, w])))
        cells.append(f"{d:+.5f}+/-{e:.5f}")
    print(f"{nm:22s} {val[('exact', 0)][nw + w]:9.4f} {val[('exact', 0)][w]:+9.5f}+/-{err(rep[('exact', 0)][:, w]):.5f} "
          + " ".join(f"{c:>17s}" for c in cells))
print(f"\nsum of cells - sel20k (tiling check): " + " ".join(
    f"{k} {val[(k, 0)][1:nw].sum() - val[(k, 0)][0]:+.1e}" for k in names))
print(f"\ncensored-region share of R_s11 (draws/copies with g = 0 moments below the template cut)")
print(f"{'cell':22s} " + " ".join(f"{k:>17s}" for k in names))
for w, nm in enumerate(WIN):
    print(f"{nm:22s} " + " ".join(f"{val[(k, 1)][w]:+.5f}+/-{err(rep[(k, 1)][:, w]):.5f}" for k in names))
