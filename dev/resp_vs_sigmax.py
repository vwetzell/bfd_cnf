"""Flow vs copy-mean shear response across the trained Delta Sigma_X range (2026-11-08; dissertation ch.3
fig:cnf_response_accuracy).  GPU for the flows, CPU for the copies.

Grid inside the centroid stage's training range (train_chain.sh: base Sigma_X = the copies' GALAXIES cov_odd, sizes
x[1/1.5, 1.5], ellipticity <= 0.10):  7 round sizes, and |e| = 0.025 ... 0.10 at 4 orientations at the base size.
For every selected template (bdg2w, tn15c copies; 2200 < Mf < 9e4, 2.2 < Mr/Mf < 3.5) and grid point:
  label  d<M+>/dg1 of the weighted mean of its copies lensed by +-H with their own derivatives, (m+ - m-)/2H, corrected
         for the template image noise as the centroid stage is: + the noise-G term (scored by each flow's own shear-stage
         bulk, as in training) - c_rec, the recentring term, RECOMPUTED at this Delta Sigma_X from the exact K
         (training applies the base-Sigma_X c_rec at every grid point; the base-c_rec label is reported too).
  flow   d M+/dg1 of the generative chain (as dev/centroid_resp_vs_labels.py): shear layer forward at g = 0, then back
         through shear^-1, adapter^-1, centroid^-1 at g1 = +-H and this Delta Sigma_X, (m+ - m-)/2H.
Reported per grid point: 1e3 (<flow>/<label> - 1), with a paired bootstrap error over templates, and the size of the
centroid effect itself, 1e3 (<label>/<template's own corrected dM+/dg1> - 1).
SPLIT=1 (2026-11-08, chasing the size-1 under-response): also (s) the shear stage alone, chart^-1(shear^-1(u, g=+-H))
  vs its own target D0 = dm_dg + noise-G, and (c) the centroid step alone on the g_resp_cv training path, adapter^-1 ->
  centroid^-1 of the template's analytic lensed points m +- H D + H^2 W / 2, vs the label; per-template size-1 values of
  full / s / c go to OUT_size1.npz.
Usage: python dev/resp_vs_sigmax.py OUT.npz CENTROID_FLOW...   (env NG = first NG galaxies, default 200000;
       ELL=1 adds the 16 elliptical points.  Defaults run in ~3.5 min for 4 flows on the local 4080; NG=500000 ELL=1 took ~15 min before the single-jit change)
"""
import os
import sys
import time

sys.path.insert(0, "."); sys.path.insert(0, "dev"); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np
import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr

import bulk
import centroid as C
import shear
from copy_label_corr import fit_JH, c_rec

OUT, FLOWS = sys.argv[1], sys.argv[2:]
NG = int(os.environ.get("NG", 200000))
ELL = os.environ.get("ELL", "") == "1"
SPLIT = os.environ.get("SPLIT", "") == "1"
JVP = os.environ.get("JVP", "") == "1"   # 2026-11-08: flow = exact d/dg1 at g = 0 (jax.jvp), not (m(+H) - m(-H))/2H, whose
                                         # shear-layer cubic term is a -0.24e-3 artifact against the cubic-free labels   # ponytail: elliptical grid off by default -- it does not move the isotropic mean response
D = "../bfd_cnf_imsims/data/"
TD, COP, NOISEG = D + "moments_bulgedisc_g2_bdg2w.fits", D + "copies_bulgedisc_g2_bdg2w_tn15c.fits", D + "noiseG_bulgedisc_g2_bdg2w.npz"
KX = os.environ.get("KX", "flows/clfix4/copy_label_K_exact.npz")
CRB = os.environ.get("CRB", "flows/clfix4/copylabelcorr_bulgedisc_g2_bdg2w_tn15c.npz")
H, SEL, CUT = 0.02, ((2200.0, 9e4), (2.2, 3.5)), (1200.0, 1.5)

# ---- the grid (Sigma_X as [C00, C01, C11])
f = fitsio.FITS(COP)
gal_all = f["GALAXIES"].read(rows=np.arange(NG))
sx0 = np.asarray(gal_all["cov_odd"][0], np.float64)
SIZES = [1 / 1.5, 1 / 1.35, 1 / 1.2, 1.0, 1.2, 1.35, 1.5]
EMAGS, THETAS = [0.025, 0.05, 0.075, 0.10], [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
grid = [("size", s, 0.0, 0.0, sx0 * s * s) for s in SIZES]
grid += [] if not ELL else [("ell", 1.0, e, th, np.asarray(C._aniso_sigma_x(sx0, e, th), np.float64)) for e in EMAGS for th in THETAS]
print(f"base Sigma_X {np.round(sx0, 1)}; {len(grid)} grid points", flush=True)

# ---- the exact K, projected as copy_label_corr.build does
K = np.load(KX)
s3, I2, A2 = np.diag([1.0, -1.0]), np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]])
pr = lambda M_, B_: np.sum(M_ * B_) / np.sum(B_ * B_) * B_
K1 = pr(K["K1"], s3)
K2 = np.stack([pr(K["K2"][0], s3), pr(K["K2"][1], s3), pr(K["K2"][2], I2), pr(K["K2"][3], A2), pr(K["K2"][4], s3)])

# ---- selected templates
t = fitsio.read(TD, columns=["moments", "cov", "dm_dg"] + (["d2m_dg2"] if SPLIT else []), rows=np.arange(NG))
m0all, cffall = np.asarray(t["moments"], np.float64), np.asarray(t["cov"][:, 0], np.float64)
sr = m0all[:, 1] / m0all[:, 0]
sel = ((m0all[:, 0] > SEL[0][0]) & (m0all[:, 0] < SEL[0][1]) & (sr > SEL[1][0]) & (sr < SEL[1][1])
       & np.asarray(bulk.selected(m0all, CUT)))
crb_all = np.load(CRB)["c"][:NG, 2]
dmall = np.asarray(t["dm_dg"][:, 0, 2], np.float64)              # template's own dM+/dg1
# ORACLE=1 (2026-11-09 night, FINAL_VALIDATION_RESULTS "shear stage under-responds at the size tail"): bdg2nw is bdg2w's
# galaxies with the template noise field scaled by c, so (D_nw - D_w)/(1 - c) is each template's exact noise part (with
# sign): it replaces the score-based noise-G term in the label and in D0, which then measure the flow against the TRUTH.
ORACLE, TWIN_C = os.environ.get("ORACLE", "") == "1", 0.1522
twin_dm = (np.asarray(fitsio.read(TD.replace("bdg2w", "bdg2nw"), columns=["dm_dg"], rows=np.arange(NG))["dm_dg"][:, 0, 2],
                      np.float64) if ORACLE else None)

# ---- labels, chunked over galaxies; only the selected galaxies' copies are used
gcol = f["COPIES"].read(columns=["gal"])["gal"]
nrow = int(np.searchsorted(gcol, NG))
st = np.flatnonzero(np.r_[True, np.diff(gcol[:nrow]) != 0]); del gcol
edges = list(st[::10000]) + [nrow]
lab = np.full((len(grid), NG), np.nan)          # raw (m+ - m-)/2H, M+ slot
crec = np.full((len(grid), NG), np.nan)         # c_rec at each grid point, M+ slot
t0 = time.time()
for i0, i1 in zip(edges[:-1], edges[1:]):
    c = f["COPIES"].read(rows=np.arange(i0, i1))
    c = c[sel[c["gal"]]]
    if not len(c):
        continue
    uniq, inv = np.unique(c["gal"], return_inverse=True)     # selected galaxies, renumbered without gaps
    c["gal"] = inv
    gal_ = gal_all[uniq]
    sxl = [p[4] for p in grid]
    cache = {}
    mp = C.weighted_copy_mean_many(c, gal_, sxl, g_list=[(H, 0.0)] * len(sxl), lens=True, prep_cache=cache)
    cache = {}
    mm = C.weighted_copy_mean_many(c, gal_, sxl, g_list=[(-H, 0.0)] * len(sxl), lens=True, prep_cache=cache)
    for k, ((tp, kp), (tm, km)) in enumerate(zip(mp, mm)):
        assert np.array_equal(kp, km)
        idx = uniq[np.flatnonzero(kp)]
        lab[k, idx] = (tp[:, 2] - tm[:, 2]) / (2 * H)
        S = np.array([[sxl[k][0], sxl[k][1]], [sxl[k][1], sxl[k][2]]])
        gg, J, Hh, ok = fit_JH(c, np.linalg.inv(S))
        cr = c_rec(J, Hh, K1, K2)[:, 2] * cffall[uniq[gg]]
        crec[k, uniq[gg[ok]]] = cr[ok]
    print(f"  labels: galaxies {uniq[-1] + 1}/{NG}  {time.time() - t0:.0f} s", flush=True)
del c, cache

# ---- flows
m_train = shear.load(TD)[0]
ids = np.flatnonzero(sel & np.isfinite(lab).all(0) & np.isfinite(crec).all(0) & np.isfinite(crb_all))
m0 = m0all[ids]
print(f"{len(ids)} selected templates with labels at every grid point", flush=True)


def make_resp(flow):
    """jit once per flow; Delta Sigma_X is an argument, so the grid does not recompile."""
    chart, sh, layer, ad = C._chart(flow), C._shear_layer(flow), C._sigmax_layer(flow), C._adapter_layer(flow)
    inv = lambda zz, cc: layer.inverse_and_log_det(ad.inverse_and_log_det(zz, cc)[0], cc)[0]

    @jax.jit
    def batch(mm, sx):
        cs = [jnp.concatenate([jnp.array([s_, 0.0], jnp.float32), sx]) for s_ in (H, -H, 0.0)]

        def one(mm_):
            u = sh.transform(chart.transform(mm_), cs[2])
            if JVP:
                cg = lambda g: jnp.concatenate([jnp.stack([g, jnp.float32(0.0)]), sx])
                fg = lambda g: chart.inverse(inv(sh.inverse(u, cg(g)), cg(g)))
                return jax.jvp(fg, (jnp.float32(0.0),), (jnp.float32(1.0),))[1]
            a, b = (chart.inverse(inv(sh.inverse(u, cc), cc)) for cc in cs[:2])
            return (a - b) / (2 * H)
        return jax.vmap(one)(mm)
    @jax.jit
    def batch_split(mm, yp, ym, sx):   # (shear stage alone, centroid step alone on the g_resp_cv path)
        cs = [jnp.concatenate([jnp.array([s_, 0.0], jnp.float32), sx]) for s_ in (H, -H, 0.0)]

        def one(mm_, yp_, ym_):
            u = sh.transform(chart.transform(mm_), cs[2])
            if JVP:   # 2026-11-09: the shear stage's EXACT slope (no cubic FD artifact), as dev/shear_resp_jvp.py
                cgs = lambda g: jnp.concatenate([jnp.stack([g, jnp.float32(0.0)]), sx])
                s_ = jax.jvp(lambda g: chart.inverse(sh.inverse(u, cgs(g))), (jnp.float32(0.0),), (jnp.float32(1.0),))[1]
            else:
                s_ = (chart.inverse(sh.inverse(u, cs[0])) - chart.inverse(sh.inverse(u, cs[1]))) / (2 * H)
            c_ = (chart.inverse(inv(chart.transform(yp_), cs[0])) - chart.inverse(inv(chart.transform(ym_), cs[1]))) / (2 * H)
            # 2026-11-09: the same path WITHOUT the adapter (g-blind Sigma_X layer only): the implicit response
            inv0 = lambda zz, cc: layer.inverse_and_log_det(zz, cc)[0]
            c0_ = (chart.inverse(inv0(chart.transform(yp_), cs[0])) - chart.inverse(inv0(chart.transform(ym_), cs[1]))) / (2 * H)
            return jnp.stack([s_, c_, c0_])
        return jax.vmap(one)(mm, yp, ym)
    n = len(m0)
    pad = (-n) % 8192
    blk = lambda a: jnp.asarray(np.concatenate([a, np.repeat(a[:1], pad, 0)]), jnp.float32)   # one block shape
    mp = blk(m0)
    full = lambda sx: np.concatenate([np.asarray(batch(mp[i:i + 8192], jnp.asarray(sx, jnp.float32)), np.float64)
                                      for i in range(0, n + pad, 8192)])[:n, 2]
    if not SPLIT:
        return full, None
    yp, ym = blk(YP), blk(YM)
    split = lambda sx: np.concatenate([np.asarray(batch_split(mp[i:i + 8192], yp[i:i + 8192], ym[i:i + 8192],
                                                              jnp.asarray(sx, jnp.float32)), np.float64)
                                       for i in range(0, n + pad, 8192)])[:n, :, 2]
    return full, split


rng = np.random.default_rng(0)
bs = rng.integers(0, len(ids), (200, len(ids)))
names, ratio, err, ratio_b, cen = [], [], [], [], []
r_sh, e_sh, r_cv, e_cv, dump = [], [], [], [], {}
rb_ratio = lambda a, b: (1e3 * (a.mean() / b.mean() - 1), 1e3 * np.std(a[bs].mean(1) / b[bs].mean(1)))
for path in FLOWS:
    name = os.path.basename(path).replace("centroid_n15c_", "").replace(".eqx", "")
    shear_path = os.path.join(os.path.dirname(path), f"shear_{name}.eqx")
    prior = bulk.load_flow(shear_path, m_train, key=jr.key(0), shear=True)
    ngt = np.asarray(shear.noise_g_term(shear.bulk_score(prior, jnp.asarray(m0)), cffall[ids], NOISEG))[:, 0, 2]
    if ORACLE:   # 2026-11-09 night: the template-noise correction from the twin, not the bulk's score (D_nw - D_w)/(1 - c)
        ngt = (twin_dm[ids] - dmall[ids]) / (1.0 - TWIN_C)
    flow = bulk.load_flow(path, m_train, key=jr.key(2), shear=True, centroid=True, flux_sas=None, adapter=True)
    if SPLIT:   # the g_resp_cv training path (centroid.py --g-resp-cv): m +- H D + H^2 W / 2, D = dm_dg + noise-G (g1)
        Dv = np.asarray(t["dm_dg"][ids][:, 0], np.float64) + np.asarray(
            shear.noise_g_term(shear.bulk_score(prior, jnp.asarray(m0)), cffall[ids], NOISEG))[:, 0]
        Wv = np.asarray(t["d2m_dg2"][ids][:, 0], np.float64)
        YP, YM = m0 + H * Dv + 0.5 * H * H * Wv, m0 - H * Dv + 0.5 * H * H * Wv
    resp, split = make_resp(flow)
    r_, e_, rb_, ce_ = [], [], [], []
    D0 = dmall[ids] + ngt                                  # template's own corrected response: no centroid marginalization
    for k, p in enumerate(grid):
        fr = resp(p[4])
        L = lab[k, ids] + ngt - crec[k, ids]                 # corrected at this Delta Sigma_X
        if SPLIT:
            sc = split(p[4])
            if k == 0:
                a_, b_ = rb_ratio(sc[:, 0], D0); r_sh.append(a_); e_sh.append(b_)
                print(f"  {name} SHEAR STAGE alone vs its target D0: {a_:+.2f} +- {b_:.2f} e-3", flush=True)
            a_, b_ = rb_ratio(sc[:, 1], L); r_cv.append(a_); e_cv.append(b_)
            print(f"  {name} {p[0]:4s} size {p[1]:.3f}: CENTROID alone on the cv path vs label {a_:+.2f} +- {b_:.2f} e-3", flush=True)
            if p[0] == "size" and p[1] == 1.0:
                dump[name] = np.stack([fr, L, sc[:, 0], D0, sc[:, 1], sc[:, 2]])
        Lb = lab[k, ids] + ngt - crb_all[ids]                # base-Sigma_X c_rec, as in training
        d = fr - L
        r_.append(1e3 * d.mean() / L.mean())
        e_.append(1e3 * np.std(d[bs].mean(1) / L[bs].mean(1)))
        rb_.append(1e3 * (fr - Lb).mean() / Lb.mean())
        ce_.append(1e3 * (L.mean() / D0.mean() - 1))
        print(f"  {name} {p[0]:4s} size {p[1]:.3f} |e| {p[2]:.3f} th {p[3]:.3f}: flow/label - 1 = {r_[-1]:+.2f} "
              f"+- {e_[-1]:.2f} e-3 (base c_rec {rb_[-1]:+.2f}); copies/template - 1 {ce_[-1]:+.2f} e-3; <label> {L.mean():+.4g}", flush=True)
    names.append(name); ratio.append(r_); err.append(e_); ratio_b.append(rb_); cen.append(ce_)
if SPLIT:
    nf = len(names)
    np.savez(OUT.replace(".npz", "_size1.npz"), names=names, ids=ids, m0=m0, rows="full L shear D0 cvpath cvpath_noadapter",
             **{n: dump[n] for n in names}, ratio_sh=np.array(r_sh), err_sh=np.array(e_sh),
             ratio_cv=np.array(r_cv).reshape(nf, -1), err_cv=np.array(e_cv).reshape(nf, -1))
np.savez(OUT, names=names, ratio=np.array(ratio), err=np.array(err), ratio_base_crec=np.array(ratio_b), centroid_effect=np.array(cen),
         kind=[p[0] for p in grid], size=[p[1] for p in grid], emag=[p[2] for p in grid], theta=[p[3] for p in grid],
         sx=np.array([p[4] for p in grid]), n_templates=len(ids), NG=NG)
print(f"wrote {OUT}\nRESP_VS_SIGMAX DONE", flush=True)
