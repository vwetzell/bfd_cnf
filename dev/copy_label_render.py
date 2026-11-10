"""Separate the noisy copy-mean label's error into noise shearing and cloud geometry.  (2026-10-26)  DIAGNOSTIC ONLY, CPU.

Re-renders N bdg2w galaxies exactly as `imsims.copies.make_copies` did for copies_bulgedisc_g2_bdg2w_tn15c (same
population draw, grid phase, template noise level and field), and per galaxy builds three M1/g1 copy-mean labels
(dev/copy_label_recentre.label):
  R_cur  noisy template copies, their own (noise-sheared) dm_dg / dxy_dg, weights at Sigma - <Sigma_t,w>  (the pipeline)
  R_b    the SAME copies, origins, moments and weights, but galaxy-only derivatives D_G, DX_G: the noiseless galaxy
         image measured about each noisy copy's absolute origin ("galaxy shears, template noise does not")
  R_gal  noiseless galaxy copies at the full Sigma (the galaxy's own marginalised response: the reference)
  (a) = R_cur - R_b   noise-shear error          (b) = R_b - R_gal   noisy-cloud geometry vs the galaxy's cloud
Reported per bin of the noisy template moments, x1e3 of <D_G> (the galaxy's template dm_dg).  No flow is trained on
any of this; it only locates the error.  Sanity: the re-rendered noisy template moments equal the catalog's.
Usage: python dev/copy_label_render.py [NGAL] [PROCS]
"""
import os, sys
sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np, fitsio, bfd
from multiprocessing import get_context
from imsims import sim, copies as CP
import bias as B
from copy_label_recentre import label

D = "../bfd_cnf_imsims/data/"
N_ALL, SEED, POP, TN, TNSD, NOISE, SRANGE = 500000, 0, "bulgedisc_g2", 0.611, 0.055, 2.289, 1.5
NGAL = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
PROCS = int(sys.argv[2]) if len(sys.argv) > 2 else 16
_P = CP._P


def tcols(tlist):
    ev = np.array([np.asarray(t.even, float) for t in tlist]); od = np.array([np.asarray(t.odd, float) for t in tlist])
    return (ev[:, :, _P.D0], ev[:, :, _P.DG1], od[:, :, _P.D0], od[:, :, _P.DG1], np.array([t.nda for t in tlist]))


def one(args):
    i, g, off, tn = args
    wt = bfd.KBlackmanHarris(weightSigma=sim.WEIGHT_SIGMA)
    _, draw = sim.POPULATIONS[POP]
    gal = draw(g, shear=(0.0, 0.0))
    noisy = gal + sim._row_noise(SEED, i, float(tn), gal.shape)
    mcI = sim._measure(noisy, wt, NOISE)
    row = np.zeros(1, dtype=sim.ROW_DTYPE)[0]; sim.fill_row(row, mcI)
    sxy, sfl = np.sqrt(row["cov_odd"][0]), np.sqrt(row["cov"][0])
    kw = dict(sigmaXY=sxy, sigmaFlux=sfl, sn_min=0.0, sigmaMax=CP.SIGMA_MAX * SRANGE, sigmaStep=CP.SIGMA_STEP / SRANGE,
              xy_max=CP.XY_MAX, xy_offset=off)
    shift = np.array(mcI.xyshift, float)
    res = mcI.makeTemplates(**kw)
    if not res[0] or res[1][0] is None:
        return None
    _, tl, xy, _ = res
    m, D_, X, DX, da = tcols(tl)
    # makeTemplates recentres again (a no-op after _measure's recenter, up to fsolve tolerance); its shift is in the
    # stored kval already, so the noisy copies' absolute origins are shift + xy with shift = everything applied so far
    mcG = sim._measure(gal, wt, NOISE, recenter=False)
    tot = shift + np.asarray(mcI.recenter()[0], float)      # == shift: recenter at X = 0 returns ~0
    mcG._set_shifted(tot[0], tot[1])
    tg = [mcG.getTemplate(u[0], u[1]) for u in xy]
    _, DG, _, DXG, _ = tcols(tg)
    # the galaxy's own cloud at the full Sigma
    mc0 = sim._measure(gal, wt, NOISE)
    r0 = mc0.makeTemplates(**kw)
    if not r0[0] or r0[1][0] is None:
        return None
    m0, D0, X0, DX0, da0 = tcols(r0[1])
    tmpl_dg = np.asarray(mc0.getTemplate(0.0, 0.0).even, float)[:, _P.DG1]
    return i, np.asarray(row["moments"]), (m, D_, X, DX, da, DG, DXG), (m0, D0, X0, DX0, da0), tmpl_dg[2]


def lab(m, m1, X, X1, da, sx):
    Si = np.linalg.inv(np.array([[sx[0], sx[1]], [sx[1], sx[2]]]))
    st = np.array([0]); seg = np.zeros(len(m), int)
    return label(m, m1, X, X1, da, Si, st, seg)[0][0]


if __name__ == "__main__":
    T = np.asarray(fitsio.read(D + "moments_bulgedisc_g2_bdg2w.fits", columns=["moments"])["moments"], float)
    sr = T[:, 1] / T[:, 0]
    # all of Mf 2200-3000 (where the signature is), NGAL each from 1200-2200 and 3000-4500
    inb = lambda lo, hi: np.flatnonzero((T[:, 0] >= lo) & (T[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5))
    rows = np.sort(np.concatenate([inb(1200, 2200)[:NGAL], inb(2200, 3000), inb(3000, 4500)[:NGAL]]))
    sample, _ = sim.POPULATIONS[POP]
    rng = np.random.default_rng(SEED)
    pop = sample(N_ALL, rng)
    offsets = rng.random((N_ALL, 2)) - 0.5
    tn = sim.sample_obs(N_ALL, SEED, (0.0, 0.0, 0.40, TN), (0.0, 0.0, 0.0, TNSD))["noise_sigma"]
    with get_context("forkserver").Pool(PROCS) as p:
        out = [r for r in p.imap(one, [(int(i), pop[i], offsets[i], tn[i]) for i in rows], chunksize=8) if r is not None]
    sx_t = np.asarray(fitsio.read(D + "targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0], columns=["cov_odd"])["cov_odd"][0], float)
    sx_w = sx_t - B.template_sigma_x(D + "moments_bulgedisc_g2_bdg2w.fits")
    idx = np.array([o[0] for o in out]); mom = np.array([o[1] for o in out])
    dmax = np.max(np.abs(mom - T[idx]) / np.abs(T[idx]).max(1, keepdims=True))
    print(f"{len(out)} of {len(rows)} galaxies rendered; max |re-rendered - catalog| template moment (rel) {dmax:.2e}")
    assert dmax < 1e-5, "re-render does not reproduce the catalog"
    Rc, Rb, Rg, ref = (np.array(v) for v in zip(*[(lab(c[0], c[1], c[2], c[3], c[4], sx_w), lab(c[0], c[5], c[2], c[6], c[4], sx_w),
                                                    lab(z[0], z[1], z[2], z[3], z[4], sx_t), t) for _, _, c, z, t in out]))
    np.savez("logs/copy_label_render.npz", idx=idx, Rc=Rc, Rb=Rb, Rg=Rg, ref=ref, T=mom)
    srr = mom[:, 1] / mom[:, 0]
    print("M1/g1, x1e3 of <galaxy template dm_dg>; bins in noisy template moments, Mr/Mf 2.2-3.5")
    for lo, hi in zip([1200, 2200, 3000, 4500], [2200, 3000, 4500, 8000]):
        k = (mom[:, 0] >= lo) & (mom[:, 0] < hi) & (srr >= 2.2) & (srr < 3.5)
        r = ref[k].mean(); f = lambda x: f"{1e3 * x[k].mean() / r:+7.2f}±{1e3 * x[k].std() / np.sqrt(k.sum()) / abs(r):.2f}"
        print(f"  Mf {lo:>5}-{hi:<5} n {k.sum():5d}  (a) noise shear {f(Rc - Rb)}  (b) cloud geometry {f(Rb - Rg)}"
              f"  total {f(Rc - Rg)}   R_gal/D_G - 1 {1e3 * (Rg[k].mean() / r - 1):+6.1f}")
