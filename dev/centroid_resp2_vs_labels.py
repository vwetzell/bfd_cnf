"""Second order: the trained flow's d2 mbar/dg1^2 vs the copy-mean label's, per template.  (2026-10-26)  GPU, one job.

Section 12.14 left the faint residual in -sum r (the g-Hessian of log P), with the first-order response right.  The
g_resp term supervises only (m+ - m-)/2H, so the chain's second order comes from the shear stage's d2m_dg2 plus
whatever the centroid adapter does at O(g^2), unsupervised.  Per template (bdg2w, tn15c copies, Sigma_w as
dev/centroid_resp_vs_labels.py):
  flow   (m+ + m- - 2 m0)/H^2 of the same generative path (m0 = the path at g = 0), and (m+ - m-)/2H
  label  d2 mbar/dg1^2 and d mbar/dg1 of the lensed copy mean, analytic (dev/collapse_test.atoms, FD-checked)
Reported per bin of template Mf, Mr/Mf 2.2-3.5, per moment slot (f r 1 2 c): <flow - label>, x1e3 of |<label>| for
the spin-0 slots (f r c) and of rms(label) for the spin-2 ones (1 2); first-order M1 repeated as the cross-check.
Usage: python dev/centroid_resp2_vs_labels.py CENTROID_FLOW... [--ng NGAL] [--h H]
"""
import os, sys
sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, jax, jax.numpy as jnp, jax.random as jr
import bias as B, bulk, shear, centroid as C
from collapse_test import atoms
jax.config.update("jax_enable_x64", False)   # collapse_test turns it on; the flows are f32

argv = sys.argv[1:]
NG, H = 500000, 0.02
for flag in ("--ng", "--h"):
    if flag in argv:
        k = argv.index(flag); v = argv[k + 1]; del argv[k:k + 2]
        NG, H = (int(v), H) if flag == "--ng" else (NG, float(v))
FLOWS = argv
D = "../bfd_cnf_imsims/data/"
# 2026-10-27: TD=/COP= env override (e.g. the deep nwg flow: moments_bulgedisc_g2_bdg2nw.fits, copies_..._bdg2nw_des15c.fits)
TD = D + os.environ.get("TD", "moments_bulgedisc_g2_bdg2w.fits")
COP = D + os.environ.get("COP", "copies_bulgedisc_g2_bdg2w_tn15c.fits")
sx_t = np.asarray(fitsio.read(D + "targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0], columns=["cov_odd"])["cov_odd"][0], float)
sx = sx_t - B.template_sigma_x(TD)
Si = np.linalg.inv(np.array([[sx[0], sx[1]], [sx[1], sx[2]]]))

f = fitsio.FITS(COP)["COPIES"]
gal = f.read_column("gal"); nrow = int(np.searchsorted(gal, NG))
starts = np.flatnonzero(np.r_[True, np.diff(gal[:nrow]) != 0]); del gal
edges = list(starts[::20000]) + [nrow]
cols = ["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"]
ids, L1, L2 = [], [], []
for i0, i1 in zip(edges[:-1], edges[1:]):
    raw = f.read(columns=cols, rows=np.arange(i0, i1))
    c = {k: np.asarray(raw[k], np.float64) for k in cols[1:]}
    g = np.asarray(raw["gal"], np.int64)
    _, (A, M), st = atoms(c, Si, g)
    ids.append(g[st]); L1.append(M[1]); L2.append(M[2])
    print(f"  labels: rows {i1}/{nrow}", file=sys.stderr, flush=True)
ids, L1, L2 = np.concatenate(ids), np.concatenate(L1), np.concatenate(L2)
m0 = np.asarray(fitsio.read(TD, columns=["moments"], rows=ids)["moments"], float)
ok = np.isfinite(L1).all(1) & np.isfinite(L2).all(1) & np.asarray(bulk.selected(m0, (1200.0, 1.5)))
ids, L1, L2, m0 = ids[ok], L1[ok], L2[ok], m0[ok]

m_train = shear.load(TD)[0]
c_pm = [jnp.concatenate([jnp.array([s_, 0.0], jnp.float32), jnp.asarray(sx, jnp.float32)]) for s_ in (H, -H, 0.0)]


def flow_derivs(path):
    flow = bulk.load_flow(path, m_train, key=jr.key(2), shear=True, centroid=True, flux_sas=None, adapter=True)
    chart, sh, layer, ad = C._chart(flow), C._shear_layer(flow), C._sigmax_layer(flow), C._adapter_layer(flow)
    # 11-02: NOADAPTER=1 drops the centroid adapter's g-dependence (it is the identity at g = 0): shear layer alone
    noad = bool(os.environ.get("NOADAPTER"))
    inv = lambda zz, cc: layer.inverse_and_log_det(zz if noad else ad.inverse_and_log_det(zz, cc)[0], cc)[0]

    @jax.jit
    def one(mm):
        u = sh.transform(chart.transform(mm), c_pm[2])
        mp, mn, mz = (chart.inverse(inv(sh.inverse(u, c), c)) for c in c_pm)
        return jnp.stack([(mp - mn) / (2 * H), (mp + mn - 2 * mz) / H ** 2])
    out = np.concatenate([np.asarray(jax.vmap(one)(jnp.asarray(m0[i:i + 8192], jnp.float32)), float)
                          for i in range(0, len(m0), 8192)])
    return out[:, 0], out[:, 1]


res = {p.rsplit("/", 1)[-1].replace("centroid_n15c_", "").replace(".eqx", ""): flow_derivs(p) for p in FLOWS}
if os.environ.get("DUMP"):   # 11-02: per-template arrays for the per-cell comparison (dev/j0b_local/resp_cells.py)
    np.savez(os.environ["DUMP"], ids=ids, m0=m0, L1=L1, L2=L2, **{f"{n}__{k}": d for n, v in res.items() for k, d in zip("12", v)})
sr = m0[:, 1] / m0[:, 0]
rng = np.random.default_rng(0)
print(f"{len(ids)} templates (first {NG} galaxies, template cut), Sigma_w {np.round(sx, 1)}, H {H}")
print("x1e3 of |<label>| (f r c) or rms(label) (1 2), bootstrap errors; bins in template Mf, Mr/Mf 2.2-3.5")
for lo, hi in zip([1200, 2200, 3000, 4500, 8000, 20000, 40000], [2200, 3000, 4500, 8000, 20000, 40000, 90000]):   # 11-02: + the bright bins (RESULTS 5.21)
    k = np.flatnonzero((m0[:, 0] >= lo) & (m0[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5))
    bs = rng.integers(0, len(k), (200, len(k)))
    nrm2 = np.array([abs(L2[k, j].mean()) if j in (0, 1, 4) else L2[k, j].std() for j in range(5)])

    def fm(x, nrm):
        return f"{1e3 * x[k].mean() / nrm:+7.1f}±{1e3 * np.std(x[k][bs].mean(1)) / nrm:.1f}"
    print(f"  Mf {lo}-{hi}  n {len(k)}   label d2: " + " ".join(f"{L2[k, j].mean():+.3e}" for j in range(5)))
    for n, (d1, d2) in res.items():
        print(f"    {n:>11s}  d2 (f r 1 2 c) " + " ".join(fm(d2[:, j] - L2[:, j], nrm2[j]) for j in range(5))
              + f"   | d1 M1 {fm(d1[:, 2] - L1[:, 2], abs(L1[k, 2].mean()))}")
    if len(res) > 1:
        (_, (a1, a2)), (_, (b1, b2)) = list(res.items())[0], list(res.items())[-1]
        print(f"    {'last-first':>11s}  d2 (f r 1 2 c) " + " ".join(fm(b2[:, j] - a2[:, j], nrm2[j]) for j in range(5))
              + f"   | d1 M1 {fm(b1[:, 2] - a1[:, 2], abs(L1[k, 2].mean()))}")
