"""DIAGNOSTIC: what the per-template Sigma_X marginalization (centroid stage) loses, template by template.  GPU.
(2026-10-19)  The bw32n / bw32nc centroid flows' R_s11 sits ~0.025 below their own copies at sel20k (dev/cell_rs.py,
dev/cell_rs_flow.py), exact after the shear stage (dev/stage_rs.py).  Here every bdg2n template T is followed at the
fixed targets' Sigma_X and g1 in (0, +h, -h):
  copies   its copies at FIXED u, lensed by their own dm_dg/d2m_dg2, eq.-36 weights w_i(g) = da J(m_i(g)) N(X_i(g))
  mean     the copies' weighted mean path mbar_T(g) = SUM w_i(g) m_i(g) / Z_T(g), Z_T = SUM w_i(g)
  flow     the flow's OWN layers on the template itself: y(g) = shear^-1(shear(chart(m_T), 0), g) (its template-space
           point at g), then adapter^-1 and the centroid layer^-1 at (g, Sigma_X), chart^-1 -> m'_T(g)
and the window probability F (bias.window_prob, kernel C_M - <C_tmpl>, taper 0.05 150, jac full) summed over templates:
  R_copies = d2/dg2 [SUM_T SUM_i w_i F(m_i) / SUM_T Z_T]      (the copies' own R_s, = dev/cell_rs.py's cop_n)
  R_meanZ  = d2/dg2 [SUM_T Z_T F(mbar_T) / SUM_T Z_T]         (a deterministic map onto the mean path, template mass Z_T(g))
  R_mean1  = d2/dg2 [mean_T F(mbar_T)]                        (the same, equal template weights: an exact pushforward)
  R_flow   = d2/dg2 [mean_T F(m'_T)]                          (the flow's actual map)
so  copies - meanZ = within-template spread (no deterministic map can carry it), meanZ - mean1 = the g-dependence of
each template's mass, mean1 - flow = the trained layer's map error.  Templates with copy weight only (all others drop).
Also per template: mbar - m'_T at g = 0 and its first/second g-derivatives, in units of the copies' own spread.
Usage: XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. python dev/template_rs.py FLOW
"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, bfd, jax, jax.numpy as jnp, equinox as eqx
import bias as B, bulk, shear
from imsims.copies import lens_xy, log_jacobian

D = "../bfd_cnf_imsims/data/"
H, NCH, SUB = 0.005, 32, 262144
B.WINDOW_TAPER = (0.05, 150.0)
SB, FB = [2.2, 2.6, 3.0, 3.5], [2200, 3000, 5000, 20000]
WIN = {"sel20k": ((2.2, 3.5), (2200, 20000))}
for i in range(3):
    for j in range(3):
        WIN[f"s{SB[i]}-{SB[i + 1]} f{FB[j]}-{FB[j + 1]}"] = ((SB[i], SB[i + 1]), (FB[j], FB[j + 1]))
STENCIL = (0.0, H, -H)
fp = sys.argv[1]
TMPL, COP = "moments_bulgedisc_g2_bdg2n.fits", "copies_bulgedisc_g2_bdg2n_des15c.fits"
f0 = fitsio.FITS(D + "copies_bulgedisc_g2_fixed_nl10.fits")
sx = np.asarray(f0["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f0["GALAXIES"].read_column("cov")[:1], np.float64))[0]
kk = jnp.asarray(cm - B.template_cov(D + TMPL), jnp.float32)
F = jax.jit(lambda m: jnp.stack([B.window_prob(m, kk, size, flux) for size, flux in WIN.values()]))
Fn = lambda m: np.concatenate([np.asarray(F(jnp.asarray(m[j:j + SUB], jnp.float32)), np.float64)
                               for j in range(0, len(m), SUB)], axis=1)

mt_all = np.asarray(fitsio.read(D + TMPL, columns=["moments"])["moments"], np.float64)
flow = bulk.load_flow(fp, np.asarray(shear.load(D + TMPL)[0])[:20000], shear=True, centroid=True)
chart, cen, adp, shr = flow.bijection.bijection.bijections[:4]
sxj = jnp.asarray(sx, jnp.float32)


@eqx.filter_jit
def flow_map(m):
    """the flow's own image of templates m (n, 5) at g1 in STENCIL: (3, n, 5)"""
    c0 = B.condition(jnp.zeros(2, jnp.float32), sxj)

    def one(mi):
        b = shr.transform(chart.transform(mi), c0)        # the template's base point under the shear layer
        out = []
        for g1 in STENCIL:
            c = B.condition(jnp.array([g1, 0.0], jnp.float32), sxj)
            y = shr.inverse(b, c)                          # template-space point at g
            out.append(chart.inverse(cen.inverse(adp.inverse(y, c), c)))
        return jnp.stack(out)

    return jnp.swapaxes(jax.vmap(one)(m), 0, 1)


det = sx[0] * sx[2] - sx[1] ** 2
f = fitsio.FITS(D + COP)
gal = f["COPIES"].read_column("gal")
ng = len(mt_all)
gb = np.searchsorted(gal, [k * ng // NCH for k in range(NCH + 1)])
KEYS = ("copies", "meanZ", "mean1", "flow")
S = {k: np.zeros((NCH, 3, len(WIN))) for k in KEYS}
W = {k: np.zeros((NCH, 3)) for k in KEYS}
dev = []        # per template: (mbar - m') at g=0, d/dg, d2/dg2 (5 each), copy spread sd (5), Mf, Mr/Mf
for ci in range(NCH):
    c = f["COPIES"].read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"],
                         rows=np.arange(gb[ci], gb[ci + 1]))
    t0 = ci * ng // NCH
    k = c["gal"] - t0
    nt = (ci + 1) * ng // NCH - t0
    ml, Z, mbar, wl = [], [], [], []
    for g1 in STENCIL:
        m = np.asarray(c["moments"], np.float64) + g1 * c["dm_dg"][:, 0] + 0.5 * g1 * g1 * c["d2m_dg2"][:, 0]
        x = lens_xy(c, np.array([g1, 0.0]))
        lw = (np.log(c["da"]) + log_jacobian(m)
              - 0.5 * (sx[2] * x[:, 0] ** 2 - 2 * sx[1] * x[:, 0] * x[:, 1] + sx[0] * x[:, 1] ** 2) / det)
        w = np.where(np.isfinite(lw), np.exp(lw), 0.0)
        z_ = np.bincount(k, w, nt)
        ml.append(m); wl.append(w); Z.append(z_)
        mbar.append(np.stack([np.bincount(k, w * m[:, j], nt) for j in range(5)], 1) / np.where(z_ > 0, z_, 1.0)[:, None])
    ok_t = (Z[0] > 0) & (Z[1] > 0) & (Z[2] > 0)
    mp = np.asarray(flow_map(jnp.asarray(mt_all[t0:t0 + nt], jnp.float32)), np.float64)
    ok_t &= np.isfinite(mp).all((0, 2))
    for si in range(3):
        okc = ok_t[k]
        Fc = Fn(ml[si])
        wc = np.where(okc & np.isfinite(Fc).all(0), wl[si], 0.0)
        S["copies"][ci, si] += (np.where(wc > 0, Fc, 0.0) * wc).sum(1); W["copies"][ci, si] += wc.sum()
        Fm = Fn(np.where(ok_t[:, None], mbar[si], 1.0))
        zt = np.where(ok_t, Z[si], 0.0)
        S["meanZ"][ci, si] += (Fm * zt).sum(1); W["meanZ"][ci, si] += zt.sum()
        S["mean1"][ci, si] += (Fm * ok_t).sum(1); W["mean1"][ci, si] += ok_t.sum()
        Ff = Fn(np.where(ok_t[:, None], mp[si], 1.0))
        S["flow"][ci, si] += (Ff * ok_t).sum(1); W["flow"][ci, si] += ok_t.sum()
    d = [mbar[s_] - mp[s_] for s_ in range(3)]
    var = np.stack([np.bincount(k, wl[0] * (ml[0][:, j] - mbar[0][k, j]) ** 2, nt) for j in range(5)], 1) / np.where(Z[0] > 0, Z[0], 1.0)[:, None]
    tm = mt_all[t0:t0 + nt]
    dev.append(np.concatenate([d[0], (d[1] - d[2]) / (2 * H), (d[1] + d[2] - 2 * d[0]) / H ** 2, np.sqrt(var),
                               tm[:, :1], tm[:, 1:2] / tm[:, :1]], 1)[ok_t])
    print(f"  chunk {ci + 1}/{NCH}", file=sys.stderr, flush=True)
np.savez("logs/desv/template_rs_sums.npz", dev=np.concatenate(dev), **{f"S_{k}": v for k, v in S.items()},
         **{f"W_{k}": v for k, v in W.items()})

rs = lambda S_, W_: (lambda P: (P[1] - 2 * P[0] + P[2]) / H ** 2)(S_ / W_[:, None])
val = {k: rs(S[k].sum(0), W[k].sum(0)) for k in KEYS}
rep = {k: np.array([rs(S[k].sum(0) - S[k][i], W[k].sum(0) - W[k][i]) for i in range(NCH)]) for k in KEYS}
err = lambda r: np.sqrt((NCH - 1) / NCH * ((r - r.mean(0)) ** 2).sum(0))
pairs = [("copies", "meanZ", "spread"), ("meanZ", "mean1", "template mass"), ("mean1", "flow", "map error"),
         ("copies", "flow", "total")]
print(f"\nR_s11 decomposition per cell (jackknife over {NCH} template chunks, paired)")
print(f"{'cell':22s} {'R_s copies':>11s} " + " ".join(f"{p[2]:>19s}" for p in pairs))
for w, nm in enumerate(WIN):
    cells = [f"{val[a][w] - val[b][w]:+.5f}+/-{err(rep[a][:, w] - rep[b][:, w]):.5f}" for a, b, _ in pairs]
    print(f"{nm:22s} {val['copies'][w]:+11.5f} " + " ".join(f"{x:>19s}" for x in cells))
dv = np.concatenate(dev)
sd = dv[:, 15:20]
print(f"\nper-template mean path minus flow map ({len(dv)} templates), median |.| / copy spread sd, slots [Mf Mr M1 M2 Mc]:")
for lab, sl in (("g = 0     ", slice(0, 5)), ("d/dg1     ", slice(5, 10)), ("d2/dg1^2  ", slice(10, 15))):
    print(f"  {lab} " + " ".join(f"{np.median(np.abs(dv[:, sl][:, j]) / sd[:, j]):.3e}" for j in range(5))
          + "   mean (signed)/sd " + " ".join(f"{np.mean(dv[:, sl][:, j] / sd[:, j]):+.3e}" for j in range(5)))
