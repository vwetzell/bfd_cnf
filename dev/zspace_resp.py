"""Response misfit of the centroid step in the TRAINING coordinates (chart z, all 5 slots) vs in raw moments, base
Sigma_X, faint templates (2026-11-09).  Question: does the g_resp objective (per-template MSE over the 5 chart slots,
per-slot normalised) point the opposite way to the moment-space truth for large faint galaxies?
Per template (Mf 2200-6000, Mr/Mf 2.2-3.5, first NG galaxies), labels exactly as centroid.py builds them at the base
Sigma_X: copy means lensed by +-H, + noise-G term, - c_rec (all 5 moments).  For each flow, the centroid step on the
g_resp_cv path (template's own lensed points m0 +- H D + H^2 W / 2 through adapter^-1 -> SigmaX^-1), with and without
the adapter.  Reports per (Mf, Mr/Mf) cell: the systematic misfit per z slot / dr_scale, its loss share, and the M+
misfit, for each flow.
Usage: python dev/zspace_resp.py OUT.npz name=path[:si] ...   (':si' loads with BFD_ADAPTER_SI=1)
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

OUT, SPECS = sys.argv[1], sys.argv[2:]
NG = int(os.environ.get("NG", 200000))
D = "../bfd_cnf_imsims/data/"
TD, COP, NOISEG = D + "moments_bulgedisc_g2_bdg2w.fits", D + "copies_bulgedisc_g2_bdg2w_tn15c.fits", D + "noiseG_bulgedisc_g2_bdg2w.npz"
KX = "flows/clfix4/copy_label_K_exact.npz"
H, CUT = 0.02, (1200.0, 1.5)
DR = np.array([2.829e-03, 3.014e-02, 6.061e-02, 5.181e-02, 1.623e-02])   # base-only g_resp dr_scale (train_B.log)
FE, RE = [2200, 3500, 6000], [2.2, 2.4, 2.6, 2.8, 3.2, 3.5]

f = fitsio.FITS(COP)
gal_all = f["GALAXIES"].read(rows=np.arange(NG))
sx0 = np.asarray(gal_all["cov_odd"][0], np.float64) * float(os.environ.get("SXS", 1.0)) ** 2   # SXS: Sigma_X scale (2026-11-09)
K = np.load(KX)
s3, I2, A2 = np.diag([1.0, -1.0]), np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]])
pr = lambda M_, B_: np.sum(M_ * B_) / np.sum(B_ * B_) * B_
K1 = pr(K["K1"], s3)
K2 = np.stack([pr(K["K2"][0], s3), pr(K["K2"][1], s3), pr(K["K2"][2], I2), pr(K["K2"][3], A2), pr(K["K2"][4], s3)])
t = fitsio.read(TD, columns=["moments", "cov", "dm_dg", "d2m_dg2"], rows=np.arange(NG))
m0all, cffall = np.asarray(t["moments"], np.float64), np.asarray(t["cov"][:, 0], np.float64)
sr = m0all[:, 1] / m0all[:, 0]
sel = (m0all[:, 0] > FE[0]) & (m0all[:, 0] < FE[-1]) & (sr > RE[0]) & (sr < RE[-1]) & np.asarray(bulk.selected(m0all, CUT))

# labels (5 moments) at the base Sigma_X: (m+ - m-)/2H and c_rec
gcol = f["COPIES"].read(columns=["gal"])["gal"]
nrow = int(np.searchsorted(gcol, NG))
st = np.flatnonzero(np.r_[True, np.diff(gcol[:nrow]) != 0]); del gcol
edges = list(st[::10000]) + [nrow]
lab, crec = np.full((NG, 5), np.nan), np.full((NG, 5), np.nan)
tpa, tma = np.full((NG, 5), np.nan), np.full((NG, 5), np.nan)   # absolute copy means at +-H
t0 = time.time()
S = np.array([[sx0[0], sx0[1]], [sx0[1], sx0[2]]])
for i0, i1 in zip(edges[:-1], edges[1:]):
    c = f["COPIES"].read(rows=np.arange(i0, i1))
    c = c[sel[c["gal"]]]
    if not len(c):
        continue
    uniq, inv = np.unique(c["gal"], return_inverse=True)
    c["gal"] = inv
    (tp, kp), = C.weighted_copy_mean_many(c, gal_all[uniq], [sx0], g_list=[(H, 0.0)], lens=True, prep_cache={})
    (tm, km), = C.weighted_copy_mean_many(c, gal_all[uniq], [sx0], g_list=[(-H, 0.0)], lens=True, prep_cache={})
    idx = uniq[np.flatnonzero(kp)]
    lab[idx] = (tp - tm) / (2 * H)
    tpa[idx], tma[idx] = tp, tm
    gg, J, Hh, ok = fit_JH(c, np.linalg.inv(S))
    crec[uniq[gg[ok]]] = (c_rec(J, Hh, K1, K2) * cffall[uniq[gg]][:, None])[ok]
print(f"labels {time.time() - t0:.0f} s", flush=True)
ids = np.flatnonzero(sel & np.isfinite(lab).all(1) & np.isfinite(crec).all(1))
m0 = m0all[ids]
m_train = shear.load(TD)[0]


def chain(spec):
    name, path = spec.split("=", 1)
    si = path.endswith(":si")
    path = path[:-3] if si else path
    if si:
        os.environ["BFD_ADAPTER_SI"] = "1"
    else:
        os.environ.pop("BFD_ADAPTER_SI", None)
    nm = os.path.basename(path).replace("centroid_n15c_", "").replace(".eqx", "")
    prior = bulk.load_flow(os.path.join(os.path.dirname(path), f"shear_{nm}.eqx"), m_train, key=jr.key(0), shear=True)
    flow = bulk.load_flow(path, m_train, key=jr.key(2), shear=True, centroid=True, flux_sas=None, adapter=True)
    os.environ.pop("BFD_ADAPTER_SI", None)
    return name, prior, flow


res = {"ids": ids, "m0": m0}
for spec in SPECS:
    name, prior, flow = chain(spec)
    ngt = np.asarray(shear.noise_g_term(shear.bulk_score(prior, jnp.asarray(m0)), cffall[ids], NOISEG))[:, 0]   # (n, 5)
    L = lab[ids] + ngt - crec[ids]                                                # label response, 5 moments
    Dv = np.asarray(t["dm_dg"][ids][:, 0], np.float64) + ngt
    W = np.asarray(t["d2m_dg2"][ids][:, 0], np.float64)
    YP, YM = m0 + H * Dv + 0.5 * H * H * W, m0 - H * Dv + 0.5 * H * H * W
    MP, MM = tpa[ids] + H * (ngt - crec[ids]), tma[ids] - H * (ngt - crec[ids])  # the training target's endpoints (centroid.py)
    chart, layer, ad = C._chart(flow), C._sigmax_layer(flow), C._adapter_layer(flow)
    cs = [jnp.concatenate([jnp.array([s_, 0.0], jnp.float32), jnp.asarray(sx0, jnp.float32)]) for s_ in (H, -H)]
    inv_a = lambda zz, cc: layer.inverse_and_log_det(ad.inverse_and_log_det(zz, cc)[0], cc)[0]
    inv_0 = lambda zz, cc: layer.inverse_and_log_det(zz, cc)[0]
    tz = jax.jit(jax.vmap(chart.transform))
    run = lambda fn, Y, cc: np.asarray(jax.jit(jax.vmap(lambda y: fn(chart.transform(y), cc)))(jnp.asarray(Y, jnp.float32)), np.float64)
    tgt = np.asarray(tz(jnp.asarray(MP, jnp.float32)) - tz(jnp.asarray(MM, jnp.float32)), np.float64)
    pa = run(inv_a, YP, cs[0]) - run(inv_a, YM, cs[1])
    p0 = run(inv_0, YP, cs[0]) - run(inv_0, YM, cs[1])
    cm = jax.jit(jax.vmap(chart.inverse))
    mom = lambda fn: (np.asarray(cm(jnp.asarray(run(fn, YP, cs[0]), jnp.float32)), np.float64)
                      - np.asarray(cm(jnp.asarray(run(fn, YM, cs[1]), jnp.float32)), np.float64)) / (2 * H)
    res[name] = {"tgt": tgt, "pa": pa, "p0": p0, "L": L, "ma": mom(inv_a), "m0p": mom(inv_0)}
    # position check (2026-11-09): where the flow puts the copy mean vs where it is, and what the z-space TARGET implies
    # in moments when placed at each position
    zP, zM = np.asarray(tz(jnp.asarray(MP, jnp.float32)), np.float64), np.asarray(tz(jnp.asarray(MM, jnp.float32)), np.float64)
    uP, uM = run(inv_a, YP, cs[0]), run(inv_a, YM, cs[1])
    c_l, c_f = 0.5 * (zP + zM), 0.5 * (uP + uM)
    inv_m = lambda zz: np.asarray(cm(jnp.asarray(zz, jnp.float32)), np.float64)
    R_l = (inv_m(c_l + tgt / 2) - inv_m(c_l - tgt / 2)) / (2 * H)     # target at the label's own position (~ L)
    R_f = (inv_m(c_f + tgt / 2) - inv_m(c_f - tgt / 2)) / (2 * H)     # the same z-space target at the FLOW's position
    zt = np.asarray(tz(jnp.asarray(m0, jnp.float32)), np.float64)        # the template's own position
    res[name].update({"dpos": c_f - c_l, "R_l": R_l, "R_f": R_f, "shift_l": c_l - zt, "shift_f": c_f - zt})
    print(f"{name}: done", flush=True)

Mf, r = m0[:, 0], m0[:, 1] / m0[:, 0]
bf, br = np.digitize(Mf, FE) - 1, np.digitize(r, RE) - 1
for i in range(2):
    for j in range(5):
        k = (bf == i) & (br == j)
        print(f"\nMf {FE[i]}-{FE[i + 1]}, Mr/Mf {RE[j]}-{RE[j + 1]}  (n {k.sum()})   systematic misfit per slot / dr_scale (z0 z1 z2 z3 z4),"
              f" loss share sum(mean^2), and M+ misfit (moments, x1e-3)")
        for name in [s.split("=")[0] for s in SPECS]:
            R = res[name]
            for lab_, P, Mm in (("adapter", R["pa"], R["ma"]), ("no adapter", R["p0"], R["m0p"])):
                d = (P[k] - R["tgt"][k]).mean(0) / DR
                mp_ = 1e3 * (Mm[k, 2].mean() / R["L"][k, 2].mean() - 1)
                print(f"   {name:5s} {lab_:10s}: " + " ".join(f"{x:+.4f}" for x in d) + f"   loss {np.sum(d ** 2):.2e}   M+ {mp_:+6.2f}")
            if "dpos" in R:
                rl = 1e3 * (R["R_l"][k, 2].mean() / R["L"][k, 2].mean() - 1); rf = 1e3 * (R["R_f"][k, 2].mean() / R["L"][k, 2].mean() - 1)
                print(f"   {name:5s} position: flow - label (z slots) " + " ".join(f"{x:+.4f}" for x in R["dpos"][k].mean(0))
                      + f"  | z-target in M+ at label pos {rl:+6.2f}, at FLOW pos {rf:+6.2f} (x1e-3 vs L)")
                sl, sf = R["shift_l"][k, 1].mean(), R["shift_f"][k, 1].mean()
                print(f"   {name:5s} copy-mean shift in z1: label {sl:+.4f}  flow {sf:+.4f}  captured {sf / sl:.2f}")
np.savez(OUT, **{"ids": ids, "m0": m0}, **{f"{n}__{k}": v for n in [s.split('=')[0] for s in SPECS] for k, v in res[n].items()})
print(f"wrote {OUT}\nZSPACE DONE", flush=True)
