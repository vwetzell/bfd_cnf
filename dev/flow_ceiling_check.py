"""Does each flow reproduce its own copies' size-ceiling e1 flux once deconvolved?  GPU for flow draws, then numpy.
(2026-10-18)  Toy 2 (dev/template_noise_toys.py) found bias.py's deconvolution of the real noisy-template
population exact at every ceiling (+/-0.0005), so the bdg2d-vs-bdg2n ceiling trend should be in what the flows
learned.  The functional is the toys' (Mf 2200-20000, ceiling e1 flux d/dg1 E[e1 1(2.2 < Mr/Mf < c)] / reference
mass) in TARGET space, through bias.py's model: draws m ~ p(m | g, Sigma_X) at the fixed targets' Sigma_X, kernel
K(g) = C_M - Sigma_t(g) (each flow's own <C_tmpl> and G), weight J(M) / J(m), --template-cut 1200 1.5 on m.
  flow   the flow's own draws, base and kernel noise shared by both flows and all arms (paired)
  copies the flow's training copies (tn15c for bdg2d, des15c for bdg2n): eq-36 weights d2u N(X(u, g); 0, Sigma_X)
         (template J cancels against 1/J(m)), lensed by their own derivatives, same kernel and cut
Also each flow against toy 2's references for the fixed galaxies (logs/desv/toy2_1m.npz: exact truth, t2 noisy
copies), which carry the 1M-galaxy sampling of THOSE galaxies.  Diagnostic only (copies/truth are never flow input).
Usage: python dev/flow_ceiling_check.py   (env NB = flow batches of 131072 per jackknife group, default 4)
"""
import os, sys
sys.path.insert(0, "."); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, bfd, jax, jax.numpy as jnp, jax.random as jr, equinox as eqx
import bias as B, bulk, shear
from imsims.copies import lens_xy

D = "../bfd_cnf_imsims/data/"
FLOWS = {"bdg2d": ("flows/desm/centroid_tnc15c_bw32.eqx", "moments_bulgedisc_g2_bdg2d.fits",
                   "noiseG_bulgedisc_g2_bdg2d.npz", "copies_bulgedisc_g2_bdg2d_tn15c.fits"),
         "bdg2n": ("flows/desm/centroid_n15c_bw32n.eqx", "moments_bulgedisc_g2_bdg2n.fits",
                   "noiseG_bulgedisc_g2_bdg2n.npz", "copies_bulgedisc_g2_bdg2n_des15c.fits")}
H, NCH, BATCH, NBG = 0.02, 32, 131072, int(os.environ.get("NB", 4))
CUT = (1200.0, 1.5)
FLUX, REF = (2200.0, 20000.0), (1.5, 4.5)
EDGES = np.array([2.2, 2.6, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.8])
CEIL = [3.0, 3.1, 3.2, 3.3, 3.4, 3.5]
NBD = len(EDGES) - 1
ARMS = (1, -1, 0)
J = lambda m: 0.25 * (m[..., 1] ** 2 - m[..., 2] ** 2 - m[..., 3] ** 2)


def stats(m, w):   # as dev/template_noise_toys.py
    s, e1 = m[:, 1] / m[:, 0], m[:, 2] / m[:, 1]
    f = (m[:, 0] > FLUX[0]) & (m[:, 0] < FLUX[1])
    b = np.digitize(s, EDGES) - 1
    out = np.zeros((NBD + len(CEIL) + 1, 2))
    for i in range(NBD):
        k = f & (b == i)
        out[i] = w[k].sum(), (w[k] * e1[k]).sum()
    for j, c in enumerate(CEIL):
        k = f & (s > EDGES[0]) & (s < c)
        out[NBD + j] = w[k].sum(), (w[k] * e1[k]).sum()
    out[-1, 0] = w[f & (s > REF[0]) & (s < REF[1])].sum()
    return out


def val(P, M, Z):
    band = np.stack([Z[:NBD, 0] / Z[-1, 0], (P[:NBD, 1] / P[:NBD, 0] - M[:NBD, 1] / M[:NBD, 0]) / (2 * H)], 1)
    ceil = (P[NBD:-1, 1] / P[-1, 0] - M[NBD:-1, 1] / M[-1, 0]) / (2 * H)
    return np.concatenate([band.ravel(), ceil])


def jk(a):
    """value and leave-one-group-out jackknife replicates of val over groups a (NCH, 3, rows, 2)."""
    A = a.sum(0)
    return val(*A), np.array([val(*(A - a[i])) for i in range(len(a))])


def weight(m, M):
    w = np.maximum(J(M), 0.0) / J(m)
    return np.where(bulk.selected(m, CUT) & (J(m) > 0) & np.isfinite(w), w, 0.0)


f0 = fitsio.FITS(D + "copies_bulgedisc_g2_fixed_nl10.fits")
sx = np.asarray(f0["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f0["GALAXIES"].read_column("cov")[:1], np.float64))[0]
Lk = {}
for name, (_, tmpl, gf, _) in FLOWS.items():
    ct = B.template_cov(D + tmpl)
    dsig = B.template_noise_g(D + gf, ct)                 # dK/dg
    Lk[name] = {sg: np.linalg.cholesky(cm - ct + sg * H * dsig[0]) for sg in ARMS}
    print(f"{name}: C_tmpl/C_M (Mf) {ct[0, 0] / cm[0, 0]:.4f}", flush=True)

# ---- flow draws (GPU)
res = {k: np.zeros((NCH, 3, NBD + len(CEIL) + 1, 2)) for k in FLOWS}
key = jr.key(2026)
for name, (fp, tmpl, _, _) in FLOWS.items():
    flow = bulk.load_flow(fp, np.asarray(shear.load(D + tmpl)[0])[:20000], shear=True, centroid=True)
    draw = eqx.filter_jit(jax.vmap(lambda z, c: flow.bijection.transform(z, c)))
    for gi in range(NCH):
        for bi in range(NBG):
            k = jr.fold_in(key, gi * NBG + bi)
            z = flow.base_dist.sample(k, (BATCH,))         # same key -> same base draws for both flows
            zk = np.asarray(jr.normal(jr.fold_in(k, 1), (BATCH, 5)), np.float64)
            for ai, sg in enumerate(ARMS):
                c = jnp.broadcast_to(B.condition(jnp.array([sg * H, 0.0], jnp.float32), jnp.asarray(sx, jnp.float32)), (BATCH, 5))
                m = np.asarray(draw(z, c), np.float64)
                M = m + zk @ Lk[name][sg].T
                res[name][gi, ai] += stats(M, weight(m, M))
        print(f"  {name} flow group {gi + 1}/{NCH}", file=sys.stderr, flush=True)
    del flow, draw

# ---- copies (numpy)
cop = {k: np.zeros((NCH, 3, NBD + len(CEIL) + 1, 2)) for k in FLOWS}
rng = np.random.default_rng(11)
for name, (_, _, _, cf) in FLOWS.items():
    f = fitsio.FITS(D + cf)
    gal = f["COPIES"].read_column("gal")
    ng = int(gal.max()) + 1
    zk = rng.standard_normal((ng, 5))                      # one kernel draw per template, shared by its copies and arms
    gb = np.searchsorted(gal, [k * ng // NCH for k in range(NCH + 1)])
    for gi in range(NCH):
        c = f["COPIES"].read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"],
                             rows=np.arange(gb[gi], gb[gi + 1]))
        lda = np.log(c["da"])
        for ai, sg in enumerate(ARMS):
            m = np.asarray(c["moments"], np.float64) + sg * H * c["dm_dg"][:, 0] + 0.5 * (sg * H) ** 2 * c["d2m_dg2"][:, 0]
            x = lens_xy(c, np.array([sg * H, 0.0]))
            det = sx[0] * sx[2] - sx[1] ** 2
            lw = lda - 0.5 * (sx[2] * x[:, 0] ** 2 - 2 * sx[1] * x[:, 0] * x[:, 1] + sx[0] * x[:, 1] ** 2) / det
            M = m + zk[c["gal"]] @ Lk[name][sg].T
            w = np.where(np.isfinite(lw), np.exp(lw), 0.0) * weight(m, M) * J(m)   # copies: J(m) cancels 1/J(m)
            cop[name][gi, ai] += stats(M, np.where(np.isfinite(w), w, 0.0))
        print(f"  {name} copies group {gi + 1}/{NCH}", file=sys.stderr, flush=True)

np.savez("logs/desv/flow_ceiling_check.npz", **{f"flow_{k}": v for k, v in res.items()}, **{f"cop_{k}": v for k, v in cop.items()})
toy = np.load("logs/desv/toy2_1m.npz")
refs = {"exact": jk(toy["exact"]), "t2": jk(toy["t2"])}
fl = {k: jk(v) for k, v in res.items()}
co = {k: jk(v) for k, v in cop.items()}
e = lambda r: np.sqrt((NCH - 1) / NCH * ((r - r.mean(0)) ** 2).sum(0))
k0 = 2 * NBD
print(f"\nceiling e1 flux, each ceiling minus at 3.5 (jackknife over {NCH} groups; independent errors in quadrature)")
print(f"{'':>8s} " + " ".join(f"{h:>17s}" for h in ["flow bdg2d", "flow bdg2n", "bdg2d - bdg2n", "copies bdg2d",
                                                   "copies bdg2n", "exact (toy2)", "t2 (toy2)"]))
d = lambda v, r, j: (v[k0 + j] - v[k0 + 5], r[:, k0 + j] - r[:, k0 + 5])
for j, c in enumerate(CEIL[:-1]):
    cells = []
    for v, r in [fl["bdg2d"], fl["bdg2n"]]:
        x, xr = d(v, r, j); cells.append(f"{x:+.4f}+/-{e(xr):.4f}")
    (xa, ra), (xb, rb) = d(*fl["bdg2d"], j), d(*fl["bdg2n"], j)
    cells.append(f"{xa - xb:+.4f}+/-{e(ra - rb):.4f}")                       # paired: same draws
    for v, r in [co["bdg2d"], co["bdg2n"], refs["exact"], refs["t2"]]:
        x, xr = d(v, r, j); cells.append(f"{x:+.4f}+/-{e(xr):.4f}")
    print(f"{c:>8.2f} " + " ".join(f"{s:>17s}" for s in cells))
print(f"\nflow minus its copies, and flow minus exact truth (each ceiling minus at 3.5)")
for j, c in enumerate(CEIL[:-1]):
    out = []
    for nm in FLOWS:
        (x, xr), (y, yr) = d(*fl[nm], j), d(*co[nm], j)
        out.append(f"{nm} - copies {x - y:+.4f}+/-{np.hypot(e(xr), e(yr)):.4f}")
        (y, yr) = d(*refs["exact"], j)
        out.append(f"{nm} - exact {x - y:+.4f}+/-{np.hypot(e(xr), e(yr)):.4f}")
    print(f"{c:>8.2f}  " + "   ".join(out))
print(f"\nabsolute ceiling e1 flux")
for j, c in enumerate(CEIL):
    print(f"{c:>8.2f} " + " ".join(f"{nm} {v[k0 + j]:+.5f}" for nm, (v, _) in
                                  [("flow_d", fl["bdg2d"]), ("flow_n", fl["bdg2n"]), ("cop_d", co["bdg2d"]),
                                   ("cop_n", co["bdg2n"]), ("exact", refs["exact"])]))
