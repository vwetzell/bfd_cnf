"""Checks of centroid.py --g-resp-cv on a trained chain (2026-10-30, scatter search).
At the base Sigma_X, for the galaxies in the first N_ROWS copy rows (above the template cut), the g_resp residual
d - label per z-slot (label = chart(lensed copy mean +H) - chart(... -H), d = the chain's response) two ways:
  old: d through the frozen shear layer's lensed point (train_sigmax as before)
  cv:  d through each template's own target path m0 +/- H (dm_dg + noise-G) + H^2/2 d2m_dg2
1. plumbing: cv fed the SHEAR layer's own lensed point (mapped back to moments) must equal old;
2. per-slot residual variance, total and after a cubic fit in the template's moments (the label noise the
   regression must average), old vs cv;
3. the coherent residual (mean, e1 slot) by |e| bin in the window, old vs cv: their difference is the shear stage's
   misfit to its own target, which cv no longer compensates.
Usage: python dev/cv_check.py [FLOW] [COPIES] [TRAIN_DATA] [NOISE_G|none] [N_ROWS]
"""
import sys

import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from flowjax.bijections import Chain, Invert
from flowjax.distributions import Transformed

sys.path.insert(0, ".")
sys.path.insert(0, "../bfd_cnf_imsims")
import bias as B  # noqa: E402
import bulk  # noqa: E402
import centroid as CM  # noqa: E402
import shear  # noqa: E402

FLOW = sys.argv[1] if len(sys.argv) > 1 else "flows/centroid_n15c_bw32wgd_bdg2w_s7.eqx"
COP = sys.argv[2] if len(sys.argv) > 2 else "../bfd_cnf_imsims/data/copies_bulgedisc_g2_bdg2w_tn15c.fits"
TD = sys.argv[3] if len(sys.argv) > 3 else "../bfd_cnf_imsims/data/moments_bulgedisc_g2_bdg2w.fits"
NG = sys.argv[4] if len(sys.argv) > 4 else "../bfd_cnf_imsims/data/noiseG_bulgedisc_g2_bdg2w.npz"
NROWS = int(sys.argv[5]) if len(sys.argv) > 5 else 16_000_000
H = 0.02
f = fitsio.FITS(COP)
cp = f["COPIES"].read(rows=np.arange(NROWS))
cp = cp[cp["gal"] != cp["gal"][-1]]
ng = int(cp["gal"].max()) + 1
gal = f["GALAXIES"].read(rows=np.arange(ng))
sx = np.asarray(gal["cov_odd"][0], np.float64)
mp, kp = CM.weighted_copy_mean(cp, gal, sx, g=(H, 0.0), lens=True, chunk_size=None)
mm, km = CM.weighted_copy_mean(cp, gal, sx, g=(-H, 0.0), lens=True, chunk_size=None)
del cp
td = fitsio.read(TD, columns=["moments", "cov", "dm_dg", "d2m_dg2"], rows=np.arange(ng))
assert np.array_equal(td["moments"], gal["moments"])
m0 = np.asarray(gal["moments"], np.float64)[kp]
sel = np.asarray(bulk.selected(m0, (1200.0, 1.5)))
m0, mp, mm, td = m0[sel], mp[sel], mm[sel], td[kp][sel]
n = len(m0)
m_train = shear.load(TD)[0]
fl = bulk.load_flow(FLOW, m_train, key=jr.key(0), shear=True, centroid=True, adapter=True)
bij = fl.bijection.bijection.bijections
chart, sxl, adapter, sh = bij[0], bij[1], bij[2], bij[3]
D = np.asarray(td["dm_dg"][:, 0], np.float64)
if NG != "none":
    bulk_flow = Transformed(fl.base_dist, Invert(Chain([chart] + list(bij[4:])).merge_chains()))
    gs = jax.jit(jax.vmap(jax.grad(bulk_flow.log_prob)))
    score = np.concatenate([np.asarray(gs(jnp.asarray(m0[i:i + 4096], jnp.float32))) for i in range(0, n, 4096)])
    D = D + shear.noise_g_term(score, td["cov"][:, 0], NG)[:, 0]
W = np.asarray(td["d2m_dg2"][:, 0], np.float64)
mtp, mtm = m0 + H * D + 0.5 * H * H * W, m0 - H * D + 0.5 * H * H * W

f32 = lambda a: jnp.asarray(a, jnp.float32)
cp_, cm_, c0 = (B.condition(jnp.array([s_, 0.0]), f32(sx)) for s_ in (H, -H, 0.0))
inv = lambda y, c: sxl.inverse_and_log_det(adapter.inverse_and_log_det(y, c)[0], c)[0]
T = jax.vmap(chart.transform)
Ti = jax.vmap(chart.inverse)


@jax.jit
def resid(m, a, b, ytp, ytm):
    zb, label = T(m), T(a) - T(b)
    old = jax.vmap(lambda z: inv(sh.inverse(z, cp_), cp_) - inv(sh.inverse(z, cm_), cm_))(zb) - label
    cv = jax.vmap(lambda yp, ym: inv(yp, cp_) - inv(ym, cm_))(ytp, ytm) - label
    # plumbing: the shear layer's own lensed point, through chart^-1 then chart again
    shp = T(Ti(jax.vmap(lambda z: sh.inverse(z, cp_))(zb)))
    shm = T(Ti(jax.vmap(lambda z: sh.inverse(z, cm_))(zb)))
    plumb = jax.vmap(lambda yp, ym: inv(yp, cp_) - inv(ym, cm_))(shp, shm) - label
    return old, cv, plumb, label


out = [resid(f32(m0[i:i + 4096]), f32(mp[i:i + 4096]), f32(mm[i:i + 4096]),
             T(f32(mtp[i:i + 4096])), T(f32(mtm[i:i + 4096]))) for i in range(0, n, 4096)]
old, cv, plumb, lab = (np.concatenate([np.asarray(o[k], np.float64) for o in out]) for k in range(4))
ok = np.all(np.isfinite(old), 1) & np.all(np.isfinite(cv), 1)
old, cv, plumb, lab, m0 = old[ok], cv[ok], plumb[ok], lab[ok], m0[ok]
print(f"{n} galaxies above the cut, {ok.sum()} finite; flow {FLOW}")
print(f"1. plumbing: max |cv(shear point) - old| / rms old = {np.max(np.abs(plumb - old)) / old.std():.2e}")

F = np.stack([np.log(m0[:, 0]), m0[:, 1] / m0[:, 0], m0[:, 2] / m0[:, 1], m0[:, 3] / m0[:, 1], m0[:, 4] / m0[:, 1]], 1)
F = (F - F.mean(0)) / F.std(0)
cols = [np.ones(len(F))]
for i in range(5):
    cols.append(F[:, i])
    for j in range(i, 5):
        cols.append(F[:, i] * F[:, j])
        for k in range(j, 5):
            cols.append(F[:, i] * F[:, j] * F[:, k])
X = np.stack(cols, 1)
rv = lambda y: np.var(y - X @ np.linalg.lstsq(X, y, rcond=None)[0])
print("2. residual variance per z-slot: total old / cv, |z-residual old / cv, ratio cv/old of the |z-residual")
for s_ in range(5):
    vo, vc = rv(old[:, s_]), rv(cv[:, s_])
    print(f"   z{s_}: {old[:, s_].var():.3e} / {cv[:, s_].var():.3e}   {vo:.3e} / {vc:.3e}   {vc / vo:.4f}")
e = np.hypot(m0[:, 2], m0[:, 3]) / m0[:, 1]
mf, rr = m0[:, 0], m0[:, 1] / m0[:, 0]
win = (mf >= 2200) & (mf < 90000) & (rr >= 2.2) & (rr < 3.5)
print("3. window mean residual, slot z3 (spin-2 e1), by |e| bin: old / cv / (cv - old)  [x 1/(2H) = d z3/dg1 units]")
for lo, hi in ((0, .05), (.05, .1), (.1, .15), (.15, .2), (.2, .3), (.3, .5)):
    b = win & (e >= lo) & (e < hi)
    o, c, l_ = old[b, 3] / (2 * H), cv[b, 3] / (2 * H), lab[b, 3] / (2 * H)
    print(f"   |e| {lo:.2f}-{hi:.2f} (n {b.sum():6d}): {o.mean():+.5f} +- {o.std() / np.sqrt(b.sum()):.5f}  "
          f"{c.mean():+.5f} +- {c.std() / np.sqrt(b.sum()):.5f}  {(c - o).mean():+.5f}   label mean {l_.mean():+.4f}")
print("CV CHECK 3 DONE")
# 4. where the smooth part of the cv residual lives: z3 residual mean (per unit g, / |label|) by flux and size bins,
#    all galaxies above the cut with |e| < 0.2, plus the residual's within-bin sd
lab3 = lab[:, 3] / (2 * H)
e_ok = e < 0.2
print("4. cv z3 residual / |label| by Mf (|e| < 0.2, all sizes): mean, sd within bin, n   [old in brackets]")
for lo, hi in ((1200, 1600), (1600, 2200), (2200, 3000), (3000, 5000), (5000, 9000), (9000, 20000), (20000, 90000), (90000, 1e9)):
    b = e_ok & (mf >= lo) & (mf < hi)
    r, ro = cv[b, 3] / (2 * H) / np.abs(lab3[b]), old[b, 3] / (2 * H) / np.abs(lab3[b])
    print(f"   Mf {lo:6.0f}-{hi:<9.0f} {r.mean():+.5f} sd {r.std():.4f} n {b.sum():6d}   [{ro.mean():+.5f} sd {ro.std():.4f}]")
print("   by Mr/Mf (Mf >= 2200, |e| < 0.2):")
for lo, hi in ((1.5, 2.2), (2.2, 2.6), (2.6, 3.0), (3.0, 3.5), (3.5, 4.0)):
    b = e_ok & (mf >= 2200) & (rr >= lo) & (rr < hi)
    r, ro = cv[b, 3] / (2 * H) / np.abs(lab3[b]), old[b, 3] / (2 * H) / np.abs(lab3[b])
    print(f"   Mr/Mf {lo:.1f}-{hi:.1f} {r.mean():+.5f} sd {r.std():.4f} n {b.sum():6d}   [{ro.mean():+.5f} sd {ro.std():.4f}]")
print("CV CHECK 4 DONE")
