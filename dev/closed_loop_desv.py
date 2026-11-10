"""Closed loop at desv depth: synthetic targets drawn from the flow itself, with the real desv rows' conditions.
(2026-10-17)  The flow IS the truth, so a window dependence that survives here is the estimator's own numerics
(per-target integration, J / deconvolution handling, selection-term implementation), not flow fidelity.

Row i of every arm carries the real desv row i's conditions: its Sigma_X is the flow condition, its C_M and
cov_odd are copied, and its noise is drawn with the kernel bias.py's TARGET likelihood uses,
K_i(g) = C_M,i - Sigma_t(g) (--deconvolve-templates --template-noise-g), so total noise is C_M as in reality.
J tilt (paper pMsG2): per row n ~ N(0, K) J(m+n) / (J(m) + Tr(B K)), by rejection with bound KMAX = 8 from 96 candidates.
Base draws, noise candidates and uniforms are common to the arms (paired, like the rendered catalogs).
Written in the desv layout (plus the OBS extension) as pop bulgedisc_g2n_1m_desv_closed.
Usage: python dev/closed_loop_desv.py [--flow F] [--n N] [--seed S]
"""
import argparse, os, sys
sys.path.insert(0, ".")
import numpy as np, fitsio, jax, jax.numpy as jnp, jax.random as jr, equinox as eqx, bfd
import bias as B, bulk, shear

D = os.environ.get("DATA", "../bfd_cnf_imsims/data")
p = argparse.ArgumentParser()
# 2026-10-25: --real/--pop/--noise-g for other populations (bdg2w: --real bulgedisc_g2w_1m_desv_fixed
# --pop bulgedisc_g2w_1m_desv_closed --noise-g noiseG_bulgedisc_g2_bdg2w.npz)
p.add_argument("--real", default="bulgedisc_g2n_1m_desv")
p.add_argument("--pop", default="bulgedisc_g2n_1m_desv_closed")
p.add_argument("--noise-g", default="noiseG_bulgedisc_g2_bdg2d.npz")
# 2026-10-25: --train = the TRUTH flow's template catalog (chart data and C_t of the noise kernel); default --real's
p.add_argument("--train", default=None)
# 2026-10-25: the exact model (FLOW_STRUCTURE_DERIVATION D1/D2): --no-kernel-g draws the noise with K = k0 (no
# second template-noise shear on top of the flow's noise-G), --deconvolve-sigmax conditions the truth flow on
# Sigma_X - <Sigma_X,t> of --train, so its copies' template jitter is not counted twice
p.add_argument("--no-kernel-g", action="store_true")
p.add_argument("--deconvolve-sigmax", action="store_true")
p.add_argument("--flow", default="flows/desm/centroid_tnc15c_bw32.eqx")
p.add_argument("--n", type=int, default=1_000_000)
p.add_argument("--seed", type=int, default=11)
p.add_argument("--batch", type=int, default=131072)
# 2026-10-27: --g for the O(g^2) test of the exact-model floor (same --seed = same galaxies and noise at another shear)
p.add_argument("--g", type=float, default=0.02)
a = p.parse_args()
REAL, POP = a.real, a.pop

train = f"{D}/{a.train or B.TRAIN_DATA[REAL]}"
flow = bulk.load_flow(a.flow, np.asarray(shear.load(train)[0])[:20000], shear=True, centroid=True)
draw = eqx.filter_jit(jax.vmap(lambda z, c: flow.bijection.transform(z, c)))
src = f"{D}/{B.CATALOGS[REAL]['zero']}.fits"
real = fitsio.read(src, ext=1, rows=np.arange(a.n))
obs = fitsio.read(src, ext="OBS", rows=np.arange(a.n))
hdr = fitsio.read_header(src, ext=1)
sx = np.asarray(real["cov_odd"], np.float64)
if a.deconvolve_sigmax:
    sx = sx - B.template_sigma_x(train)
    assert (sx[:, 0] > 0).all() and (sx[:, 0] * sx[:, 2] > sx[:, 1] ** 2).all()
sx = sx.astype(np.float32)
c_tmpl = B.template_cov(train)
k0 = np.asarray(bfd.MomentCovariance.bulkUnpack(real["cov"]), np.float64) - c_tmpl
dsig = B.template_noise_g(f"{D}/{a.noise_g}", c_tmpl)
rng = np.random.default_rng(a.seed)
KMAX, NC = 8.0, 96
eps = rng.standard_normal((a.n, NC, 5)).astype(np.float32)
u = rng.random((a.n, NC), dtype=np.float32)
z = flow.base_dist.sample(jr.key(a.seed), (a.n,))
J = lambda d: 0.25 * (d[..., 1] ** 2 - d[..., 2] ** 2 - d[..., 3] ** 2)
for arm, g1 in (("plus", a.g), ("minus", -a.g), ("zero", 0.0)):
    K = k0 if a.no_kernel_g else k0 + g1 * dsig[0]
    L = np.linalg.cholesky(K).astype(np.float32)
    trbk = 0.25 * (K[:, 1, 1] - K[:, 2, 2] - K[:, 3, 3])
    m = np.concatenate([np.asarray(draw(z[i:i + a.batch],
                                        jax.vmap(B.condition, in_axes=(None, 0))(jnp.array([g1, 0.0], jnp.float32),
                                                                                 jnp.asarray(sx[i:i + a.batch]))), np.float64)
                        for i in range(0, a.n, a.batch)])
    noise = np.empty((a.n, 5))
    clip = none = 0
    for i in range(0, a.n, a.batch):
        sl = slice(i, i + a.batch)
        cand = np.einsum("nij,nkj->nki", L[sl], eps[sl]).astype(np.float64)
        r = J(m[sl, None] + cand) / (J(m[sl]) + trbk[sl])[:, None]
        r = np.where(np.isfinite(r), np.maximum(r, 0.0), 1.0)
        ok = u[sl] < r / KMAX
        clip += int((r > KMAX).sum()); none += int((~ok.any(1)).sum())
        noise[sl] = cand[np.arange(len(r)), ok.argmax(1)]
    out = np.zeros(a.n, dtype=real.dtype)
    out["moments"] = m + noise
    bad = ~np.isfinite(out["moments"]).all(1)
    out["moments"][bad] = 0.0
    for col in ("cov", "cov_odd", "nda"):
        out[col] = real[col]
    out["badcenter"] = bad
    h = {k: hdr[k] for k in hdr.keys() if k in ("PIXSCALE", "WTSIGMA", "PSFSIGMA", "NOISESIG", "PSFE1", "PSFE2",
                                                "PSFPROF", "MOFBETA", "POPKIND", "IMGNOISE", "SIG_XY", "VAROBS")}
    h.update(G1=g1, G2=0.0, SEED=a.seed, NPOP=a.n, CLOSEDLP=os.path.basename(a.flow), CLOSEDJ=True,
             CLKERNG=not a.no_kernel_g, CLDECSX=a.deconvolve_sigmax, PSRC=bulk.POINT_SOURCE, PSRC_MC=bulk.POINT_SOURCE_MC)
    path = f"{D}/{B.CATALOGS[POP][arm]}.fits"
    fitsio.write(path, out, header=h, clobber=True)
    fitsio.write(path, obs, extname="OBS")
    print(f"{arm:5s} g1={g1:+.2f} wrote {path}: {bad.sum()} non-finite, J ratio > {KMAX:g} in {clip / (NC * a.n):.1e} of "
          f"candidates, {none} rows with no acceptance (kept candidate 0)", flush=True)
