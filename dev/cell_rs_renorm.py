"""The bdg2n copies' cell R_s11 with each template's copy weights renormalised to its own mass at every g (2026-10-19).
dev/template_rs.py: faint templates' copy grids do not cover the Sigma_X Gaussian, so under shear their mass slides off
the grid and the raw population normalisation SUM_T Z_T(g) leaks into every cell (sel20k R_s -0.028 raw vs -0.055).
A flow represents each template once, independent of g -- the reference is P(g) = mean_T SUM_i w_i(g) F(m_i(g)) / Z_T(g).
Same cells, kernel, taper, stencil and 32 template chunks as dev/cell_rs.py.  CPU + GPU (window_prob).
Usage: XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. python dev/cell_rs_renorm.py  -> logs/desv/cell_rs_renorm_sums.npz
"""
import sys
sys.path.insert(0, ".")
sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, bfd, jax, jax.numpy as jnp
import bias as B
from imsims.copies import lens_xy, log_jacobian

D = "../bfd_cnf_imsims/data/"
H, NCH, SUB = 0.005, 32, 262144
B.WINDOW_TAPER = (0.05, 150.0)
SB, FB = [2.2, 2.6, 3.0, 3.5], [2200, 3000, 5000, 20000]
WIN = {"sel20k": ((2.2, 3.5), (2200, 20000))}
for i in range(3):
    for j in range(3):
        WIN[f"s{SB[i]}-{SB[i + 1]} f{FB[j]}-{FB[j + 1]}"] = ((SB[i], SB[i + 1]), (FB[j], FB[j + 1]))
f0 = fitsio.FITS(D + "copies_bulgedisc_g2_fixed_nl10.fits")
sx = np.asarray(f0["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f0["GALAXIES"].read_column("cov")[:1], np.float64))[0]
kk = jnp.asarray(cm - B.template_cov(D + "moments_bulgedisc_g2_bdg2n.fits"), jnp.float32)
F = jax.jit(lambda m: jnp.stack([B.window_prob(m, kk, size, flux) for size, flux in WIN.values()]))
det = sx[0] * sx[2] - sx[1] ** 2
f = fitsio.FITS(D + "copies_bulgedisc_g2_bdg2n_des15c.fits")
gal = f["COPIES"].read_column("gal")
ng = int(gal.max()) + 1
gb = np.searchsorted(gal, [k * ng // NCH for k in range(NCH + 1)])
S, W = np.zeros((NCH, 3, len(WIN))), np.zeros((NCH, 3))
for ci in range(NCH):
    c = f["COPIES"].read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"],
                         rows=np.arange(gb[ci], gb[ci + 1]))
    k = c["gal"] - ci * ng // NCH
    nt = (ci + 1) * ng // NCH - ci * ng // NCH
    Z, SF = [], []
    for g1 in (0.0, H, -H):
        m = np.asarray(c["moments"], np.float64) + g1 * c["dm_dg"][:, 0] + 0.5 * g1 * g1 * c["d2m_dg2"][:, 0]
        x = lens_xy(c, np.array([g1, 0.0]))
        lw = (np.log(c["da"]) + log_jacobian(m)
              - 0.5 * (sx[2] * x[:, 0] ** 2 - 2 * sx[1] * x[:, 0] * x[:, 1] + sx[0] * x[:, 1] ** 2) / det)
        w = np.where(np.isfinite(lw), np.exp(lw), 0.0)
        Fv = np.concatenate([np.asarray(F(jnp.asarray(m[j:j + SUB], jnp.float32)), np.float64)
                             for j in range(0, len(m), SUB)], axis=1)
        w = np.where(np.isfinite(Fv).all(0), w, 0.0)
        Z.append(np.bincount(k, w, nt))
        SF.append(np.stack([np.bincount(k, w * np.where(np.isfinite(Fv[i]), Fv[i], 0.0), nt) for i in range(len(WIN))]))
    ok = (Z[0] > 0) & (Z[1] > 0) & (Z[2] > 0)
    for si in range(3):
        S[ci, si] = (SF[si][:, ok] / Z[si][ok]).sum(1)
        W[ci, si] = ok.sum()
    print(f"  chunk {ci + 1}/{NCH}", file=sys.stderr, flush=True)
np.savez("logs/desv/cell_rs_renorm_sums.npz", S_cop_renorm=S, W_cop_renorm=W)
print("wrote logs/desv/cell_rs_renorm_sums.npz")
