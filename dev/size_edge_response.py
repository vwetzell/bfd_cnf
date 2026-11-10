"""Truth-free check at the size edge: does the flow's shear response match the template copies' in Mr/Mf bands?
(2026-10-17)  GPU (flow draws), numpy for the copies.

The desv size-ceiling scan on the 1M bw32 PQR found corrected m1 rising as the Mr/Mf ceiling moves into the
population (+0.0005 at 3.4, +0.0013 at 3.0, vs 3.5), not as a fixed fraction of the selection correction.  The
corrected m only feels P and dP/dg along the window boundary, so compare them directly, flow vs reference,
inside Mf 2200-20000:
  frac_b      band mass at g = 0 over the mass in Mf 2200-20000, Mr/Mf 1.5-4.5
  de1/dg_b    d<e1>_b/dg1, band-conditional mean, central difference at g1 = +/-H
  ceiling c   d/dg1 of E[e1 1(2.2 < Mr/Mf < c)] / reference mass -- the unconditional e1 flux of each scanned
              window's size range, i.e. what its selection term integrates
Flow: full flow (bulk + shear + centroid), common base draws at +/-H, 0, each draw at a random target Sigma_X.
Reference: the culled noisy-template copies (tn15c, the centroid stage's own data), each galaxy at a random
target Sigma_X, lensed by its own dm_dg/d2m_dg2, eq-36 weights at g with |J| lensed
([[copies-g-weights-freeze-J]]).  Jackknife errors over chunks (whole galaxies for the copies).
NOISE=1: (weights carry window_prob's J(M)/E[J(M)], as the selection terms do) every flow draw / copy galaxy is assigned one target row (its Sigma_X AND its kernel C_M - <C_tmpl>,
exactly the selection terms' --deconvolve-templates kernel) and gets N(0, kernel) added to its even moments,
the same realisation at +/-H and 0.  Adds the target catalogs themselves (1M, +/-0.02 arms, diagnostic only):
copies+kernel vs targets tests the deconvolution independent of the flow; flow vs copies tests the flow.
Usage: [NOISE=1] python dev/size_edge_response.py [FLOW]   (default flows/desm/centroid_tnc15c_bw32.eqx)
"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "../bfd_cnf_imsims")
import os
import numpy as np, fitsio, jax, jax.numpy as jnp, jax.random as jr, equinox as eqx
import bias as B, bulk, shear
from imsims.copies import log_weights, log_jacobian

D = "../bfd_cnf_imsims/data/"
FLOW = sys.argv[1] if len(sys.argv) > 1 else "flows/desm/centroid_tnc15c_bw32.eqx"
H = 0.02
NCH, CH = int(os.environ.get("NCH", 32)), int(os.environ.get("CH", 500_000))   # env: quick test sizes
FLUX, REF = (2200.0, 20000.0), (1.5, 4.5)
EDGES = np.array([2.2, 2.6, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.8])
CEIL = [3.0, 3.1, 3.2, 3.3, 3.4, 3.5]
rng = np.random.default_rng(0)
sx_t = np.asarray(fitsio.read(D + "targets_bdg2_g0_1m_desv.fits", columns=["cov_odd"])["cov_odd"], np.float64)
NOISE = os.environ.get("NOISE") == "1"
if NOISE:
    import bfd
    kern = np.asarray(bfd.MomentCovariance.bulkUnpack(fitsio.read(D + "targets_bdg2_g0_1m_desv.fits", columns=["cov"])["cov"]))
    kern = kern - B.template_cov(D + B.TRAIN_DATA["bulgedisc_g2n_1m_desv"])
    L_t = np.linalg.cholesky(kern)
    trb_t = 0.25 * (kern[:, 1, 1] - kern[:, 2, 2] - kern[:, 3, 3]); del kern   # Tr(B K), B = diag(0, 1/4, -1/4, -1/4)
J = lambda m: 0.25 * (m[:, 1] ** 2 - m[:, 2] ** 2 - m[:, 3] ** 2)
# window_prob(jac="full")'s per-draw weight J(M)/E[J(M)] = J(m + n)/(J(m) + Tr(B K)) on a noiseless draw m
jw = lambda m, eps, t: J(m + eps) / (J(m) + trb_t[t]) if NOISE else 1.0
noise = lambda t: np.einsum("nij,nj->ni", L_t[t], rng.standard_normal((len(t), 5))) if NOISE else 0.0


def stats(m, w):
    """per band: sum w, sum w e1; then per ceiling: sum w e1 over 2.2 < s < c; last: reference-region mass."""
    s, e1 = m[:, 1] / m[:, 0], m[:, 2] / m[:, 1]
    f = (m[:, 0] > FLUX[0]) & (m[:, 0] < FLUX[1])
    b = np.digitize(s, EDGES) - 1
    out = np.zeros((len(EDGES) - 1 + len(CEIL) + 1, 2))
    for i in range(len(EDGES) - 1):
        k = f & (b == i)
        out[i] = w[k].sum(), (w[k] * e1[k]).sum()
    for j, c in enumerate(CEIL):
        k = f & (s > EDGES[0]) & (s < c)
        out[len(EDGES) - 1 + j] = w[k].sum(), (w[k] * e1[k]).sum()
    out[-1, 0] = w[f & (s > REF[0]) & (s < REF[1])].sum()
    return out


def summarize(p, m, z):
    """(chunks, rows, 2) sums at +H, -H, 0 -> per band (frac, cond. response), per ceiling flux; jackknife."""
    nb = len(EDGES) - 1
    def val(P, M, Z):
        band = np.stack([Z[:nb, 0] / Z[-1, 0], (P[:nb, 1] / P[:nb, 0] - M[:nb, 1] / M[:nb, 0]) / (2 * H)], 1)
        ceil = (P[nb:-1, 1] / P[-1, 0] - M[nb:-1, 1] / M[-1, 0]) / (2 * H)
        return band, ceil
    P, M, Z = p.sum(0), m.sum(0), z.sum(0)
    v = val(P, M, Z)
    jk = [val(P - p[i], M - m[i], Z - z[i]) for i in range(len(p))]
    n = len(p)
    err = [np.sqrt((n - 1) / n * ((np.array([j[k] for j in jk]) - v[k]) ** 2).sum(0)) for k in (0, 1)]
    return v, err


mt = shear.load(D + B.TRAIN_DATA["bulgedisc_g2n_1m_desv"])[0]
fl = bulk.load_flow(FLOW, mt, key=jr.key(0), shear=True, centroid=True)
tr = eqx.filter_jit(jax.vmap(lambda z, c: fl.bijection.transform(z, c)))
acc = [[], [], []]
for i in range(NCH):
    z = fl.base_dist.sample(jr.key(500 + i), (CH,))
    t = rng.integers(0, len(sx_t), CH)
    sx = jnp.asarray(sx_t[t], jnp.float32)
    eps = noise(t)
    out = []
    for g in (H, -H, 0.0):
        c = jax.vmap(B.condition, in_axes=(None, 0))(jnp.array([g, 0.0], jnp.float32), sx)
        out.append(np.asarray(tr(z, c), np.float64) + eps)
    ok = np.all([np.isfinite(o).all(1) for o in out], 0)
    for a, o in zip(acc, out):
        a.append(stats(o[ok], np.ones(ok.sum()) * (jw(o[ok] - eps[ok], eps[ok], t[ok]) if NOISE else 1.0)))
flow_res = summarize(*map(np.array, acc))
print(f"flow done: {NCH} x {CH} draws", flush=True)

f = fitsio.FITS(D + "copies_bulgedisc_g2_bdg2d_tn15c.fits")["COPIES"]
gal = f.read_column("gal", rows=np.arange(int(os.environ.get("NROWS", f.get_nrows()))))
cuts = np.flatnonzero(np.diff(gal)) + 1                   # galaxy boundaries; chunks never split one
bounds = [0] + [int(cuts[np.searchsorted(cuts, k * len(gal) // NCH)]) for k in range(1, NCH)] + [len(gal)]
t_gal = rng.integers(0, len(sx_t), int(gal.max()) + 1)
sx_gal = sx_t[t_gal]
acc = [[], [], []]
for i0, i1 in zip(bounds[:-1], bounds[1:]):
    c = f.read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"], rows=np.arange(i0, i1))
    m0 = np.asarray(c["moments"], np.float64)
    sx = sx_gal[c["gal"]]
    eps = noise(t_gal[c["gal"]])
    for a, sg in zip(acc, (1, -1, 0)):
        ml = m0 + sg * H * c["dm_dg"][:, 0] + 0.5 * H * H * sg * sg * c["d2m_dg2"][:, 0]
        lw = log_weights(c, sx, g=np.array([sg * H, 0.0])) + log_jacobian(ml) - log_jacobian(m0)
        a.append(stats(ml + eps, np.where(np.isfinite(lw), np.exp(lw), 0.0) * jw(ml, eps, t_gal[c["gal"]])))
    print(f"  copies rows {i1}/{len(gal)}", file=sys.stderr, flush=True)
ref_res = summarize(*map(np.array, acc))
print("copies done", flush=True)
if NOISE:
    tg = {a: fitsio.read(D + f"targets_bdg2_{a}_1m_desv.fits", columns=["moments", "badcenter"]) for a in ("g1p02", "g1m02", "g0")}
    keep = ~np.any([tg[a]["badcenter"].astype(bool) for a in tg], axis=0)
    acc = [[], [], []]
    for idx in np.array_split(np.flatnonzero(keep), NCH):
        for a, arm in zip(acc, ("g1p02", "g1m02", "g0")):
            a.append(stats(np.asarray(tg[arm]["moments"][idx], np.float64), np.ones(len(idx))))
    tgt_res = summarize(*map(np.array, acc))
    print("targets done", flush=True)
print()

(vf, cf), (ef, ecf) = flow_res
(vr, cr), (er, ecr) = ref_res
ratio = lambda a, b, ea, eb: (a / b, np.abs(a / b) * np.hypot(ea / a, eb / b))
print(f"{FLOW}: Mf {FLUX}, H = {H}; noise kernel {'C_M - <C_tmpl>' if NOISE else 'none (template level)'}; ratio = flow / copies")
print(f"{'Mr/Mf band':>11s} {'frac flow':>10s} {'copies':>8s} {'ratio':>16s}   {'de1/dg flow':>12s} {'copies':>8s} {'ratio':>16s}")
for b in range(len(EDGES) - 1):
    r0, e0 = ratio(vf[b, 0], vr[b, 0], ef[b, 0], er[b, 0])
    r1, e1 = ratio(vf[b, 1], vr[b, 1], ef[b, 1], er[b, 1])
    print(f"{EDGES[b]:>5.2f}-{EDGES[b + 1]:<5.2f} {vf[b, 0]:>10.5f} {vr[b, 0]:>8.5f} {r0:>8.4f}+/-{e0:.4f}   "
          f"{vf[b, 1]:>12.4f} {vr[b, 1]:>8.4f} {r1:>8.4f}+/-{e1:.4f}")
print(f"\n{'ceiling':>8s} {'e1 flux flow':>13s} {'copies':>9s} {'ratio':>16s}   (d/dg1 E[e1 1(2.2 < Mr/Mf < c)] / ref mass)")
for j, c in enumerate(CEIL):
    r, e = ratio(cf[j], cr[j], ecf[j], ecr[j])
    print(f"{c:>8.2f} {cf[j]:>13.5f} {cr[j]:>9.5f} {r:>8.4f}+/-{e:.4f}")
if NOISE:
    (vt, ct), (et, ect) = tgt_res
    print(f"\ncopies+kernel vs targets (deconvolution check) and flow vs targets")
    print(f"{'Mr/Mf band':>11s} {'frac copies/tgt':>17s} {'de1/dg copies/tgt':>18s} {'frac flow/tgt':>16s} {'de1/dg flow/tgt':>16s}")
    for b in range(len(EDGES) - 1):
        q = [ratio(v[b, k], vt[b, k], e[b, k], et[b, k]) for v, e in ((vr, er), (vf, ef)) for k in (0, 1)]
        print(f"{EDGES[b]:>5.2f}-{EDGES[b + 1]:<5.2f} " + " ".join(f"{r:>8.4f}+/-{x:.4f}" for r, x in q))
    print(f"\n{'ceiling':>8s} {'e1 flux targets':>16s} {'copies/tgt':>17s} {'flow/tgt':>17s}")
    for j, c in enumerate(CEIL):
        (r1, e1), (r2, e2) = ratio(cr[j], ct[j], ecr[j], ect[j]), ratio(cf[j], ct[j], ecf[j], ect[j])
        print(f"{c:>8.2f} {ct[j]:>16.5f} {r1:>8.4f}+/-{e1:.4f} {r2:>8.4f}+/-{e2:.4f}")
