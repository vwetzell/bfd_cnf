"""How far below the target window do templates still feed the selection terms?  (2026-10-24, CPU)
Every physical template of TD, lensed by its own dm_dg/d2m_dg2 (no centroid layer), through bias.window_prob (taper
0.05 150, jac full, kernel = the fixed targets' C_M - <C_tmpl>): per-template F at g1 = 0, +/-h, so per-template
contributions to P_s, Q_s1 and R_s11.  Reported: the share of each carried by templates with MEASURED template Mf below
a floor, for a ladder of floors -- the floor a real template set must be complete and correctly modelled above.
Usage: JAX_PLATFORMS=cpu python dev/template_flux_floor.py TD TARGETS_G0
"""
import sys
sys.path.insert(0, ".")
import numpy as np, fitsio, jax, jax.numpy as jnp, bfd
import bias as B, bulk

B.WINDOW_TAPER = (0.05, 150.0)
H = 0.01
WIN = {"full90k": ((2.2, 3.5), (2200, 90000)), "sel20k": ((2.2, 3.5), (2200, 20000)), "cv6win": ((2.2, 3.2), (3000, 20000))}
FLOORS = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]
t = fitsio.read(sys.argv[1], columns=["moments", "dm_dg", "d2m_dg2"])
m0 = np.asarray(t["moments"], np.float64); ok = bulk.physical(m0) & (m0[:, 0] > 0)
m0, dm, d2m = m0[ok], np.asarray(t["dm_dg"], np.float64)[ok, 0], np.asarray(t["d2m_dg2"], np.float64)[ok, 0]
k = np.asarray(bfd.MomentCovariance.bulkUnpack(fitsio.read(sys.argv[2], columns=["cov"], rows=[0])["cov"])[0], np.float64)
k = jnp.asarray(k - B.template_cov(sys.argv[1]), jnp.float32)
print(f"{len(m0)} physical templates; target sigma_Mf {np.sqrt(k[0, 0] + B.template_cov(sys.argv[1])[0, 0]):.0f}")
F = jax.jit(lambda m, s, f: B.window_prob(m, k, s, f), static_argnums=(1, 2))
for name, (s, f) in WIN.items():
    Fg = []
    for g in (0.0, H, -H):
        ml = m0 + g * dm + 0.5 * g * g * d2m
        Fg.append(np.concatenate([np.asarray(F(jnp.asarray(ml[i:i + 65536], jnp.float32), s, f), np.float64)
                                  for i in range(0, len(ml), 65536)]))
    f0, fp, fm = Fg
    good = np.isfinite(f0) & np.isfinite(fp) & np.isfinite(fm)
    p, q, r = f0, (fp - fm) / (2 * H), (fp - 2 * f0 + fm) / H ** 2
    print(f"\n{name}: P_s {p[good].mean():.4f}  R_s11 {r[good].mean():+.4f}  (non-finite {(~good).sum()}); F range [{f0[good].min():.3g}, {f0[good].max():.3g}]")
    print(f"{'Mf floor':>9s} {'templates below':>16s} {'P_s share':>10s} {'R_s11 share':>12s} {'|R_s11| share':>14s}")
    for fl in FLOORS:
        b = good & (m0[:, 0] < fl)
        print(f"{fl:>9d} {b.sum() / good.sum():>16.4f} {p[b].sum() / p[good].sum():>10.2e} "
              f"{r[b].sum() / r[good].sum():>+12.2e} {np.abs(r[b]).sum() / np.abs(r[good]).sum():>14.2e}")
