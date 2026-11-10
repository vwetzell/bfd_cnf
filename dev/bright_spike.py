"""Two diagnostics after FINAL_VALIDATION_RESULTS.md 5.8 (2026-10-29).  CPU.

(A) The bright galaxies that dominate the paired bootstrap error (fixed Mf 59240, fixeds4 Mf 42127; |e| ~0.4,
Mr/Mf ~2.3-2.5): their integrated R is 100-1000x the median in the bdg2w20 flows (guard-dropped in s12) and normal
in bdg2w22, identically for original and MDD flows.  Here, at each galaxy's observed moments: a 1-D scan in |e| and
in Mf of the point-evaluated log P(m | g = 0) and its g1-derivatives q1, r11 (exact autodiff, no noise kernel), for the
shear-stage chain (bulk + shear) and the full chain (+ adapter + centroid at the targets' Sigma_X), per flow; and
the number of training templates near the galaxy in each template set, against the same count for ordinary window
galaxies of similar flux.
(B) Why the MDD retrain moves the window e-response: the saved copies comparison (gresp_copies_mdd5.npy) split by
template flux and S/N; per flow the window residual (flow - copies, d e1/dg1) per Mf bin, and over all templates the
unweighted mean vs the MDD's own S/N-weighted mean (w = 1/(2.18/SNR + 0.0048)).
Usage (Perlmutter, from ~/git_repos/bfd_cnf_final): python dev/bright_spike.py
"""
import os
import sys

import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
import bias as B  # noqa: E402
import bulk  # noqa: E402
import shear  # noqa: E402

S = os.path.expandvars("$SCRATCH/bfd_cnf_desv")
D, FL, FV = f"{S}/data", f"{S}/flows", f"{S}/final"
SXV = jnp.asarray(fitsio.read(f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits", rows=[0])["cov_odd"][0], jnp.float32)
GALS = {"fixed": 59240.26, "fixeds4": 42127.34}          # true Mf of the two galaxies (guard_dropped in the s12 runs)
FLOWS = [("bdg2w20", 8), ("bdg2w20", 11), ("bdg2w20", 12), ("bdg2w22", 10), ("bdg2w22", 13)]
SCAN = np.linspace(0.8, 1.2, 17)
f8 = lambda x: np.asarray(x, np.float64)


def obs_of(pop, mf):
    z = np.load(f"{FV}/runs/bw32wgd_bdg2w20_s8/{pop}/desv_tnc15c_bw32_1m.npz")
    i = int(np.argmin(np.abs(z["moments"][:, 0] - mf)))
    assert abs(z["moments"][i, 0] - mf) < 0.5
    return f8(z["obs_plus"][i]), f8(z["moments"][i])


def derivs(fl, cond_of):
    def lp(m, g1):
        return fl.log_prob(m, condition=cond_of(jnp.array([g1, 0.0], jnp.float32)))
    q = jax.grad(lp, 1)
    r = jax.grad(q, 1)
    return jax.jit(jax.vmap(lambda m: jnp.stack([lp(m, 0.0), q(m, 0.0), r(m, 0.0)])))


def scans(m):
    e = np.hypot(m[2], m[3]) / m[1]
    out = {}
    for name, f in (("|e| x", lambda s: np.r_[m[:2], m[2:4] * s, m[4]]), ("Mf x", lambda s: np.r_[m[0] * s, m[1:]])):
        out[name] = np.stack([f(s) for s in SCAN]).astype(np.float32)
    return out, e


print("=== (A) bright galaxies")
tmpl = {t: shear.load(f"{D}/moments_bulgedisc_g2_{t}.fits")[0] for t in ("bdg2w20", "bdg2w22")}
for pop, mf in GALS.items():
    mo, mt = obs_of(pop, mf)
    sc, e0 = scans(mo)
    print(f"\n--- {pop}: observed Mf {mo[0]:.0f}  Mr/Mf {mo[1] / mo[0]:.3f}  |e| {e0:.3f}  (true Mf {mt[0]:.0f})")
    for t, m in tmpl.items():
        def near(c):
            rr, ee = m[:, 1] / m[:, 0], np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
            return int(np.sum((np.abs(np.log(m[:, 0] / c[0])) < 0.1) & (np.abs(rr - c[1] / c[0]) < 0.1)
                              & (np.abs(ee - np.hypot(c[2], c[3]) / c[1]) < 0.05)))
        print(f"  templates near it in {t}: {near(mo)} (of {len(m)})")
    for t, s in FLOWS:
        m_train = tmpl[t]
        for stage, path, kw, cond_of in (
                ("bulk+shear", f"{FL}/shear_bw32wgd_{t}_s{s}.eqx", dict(shear=True), lambda g: g),
                ("full chain", f"{FL}/centroid_n15c_bw32wgd_{t}_s{s}.eqx", dict(shear=True, centroid=True, adapter=True),
                 lambda g: B.condition(g, SXV))):
            fl = bulk.load_flow(path, m_train[:20000], key=jr.key(0), **kw)
            f = derivs(fl, cond_of)
            for name, pts in sc.items():
                v = np.asarray(f(jnp.asarray(pts)))
                print(f"  {t} s{s:<3d}{stage:11s} {name:6s} q1  " + " ".join(f"{x:+7.1f}" for x in v[:, 1]))
                print(f"  {'':22s}{name:6s} r11 " + " ".join(f"{x:+7.0f}" for x in v[:, 2]))
    print(f"  (scan factors {np.round(SCAN, 3).tolist()}; the galaxy is at 1.0)")

print("\n=== (B) copies comparison by flux and S/N")
res = np.load(f"{FV}/nested/gresp_copies_mdd5.npy", allow_pickle=True)[0]
FB = [2200, 3000, 5000, 9000, 20000, 90000]
for t, r in res.items():
    m0, rcp = r["m0"], r["r_cp"]
    cov = fitsio.read(f"{D}/moments_bulgedisc_g2_{t}.fits", columns=["cov"], rows=np.arange(len(m0)))["cov"][:, 0]
    snr = m0[:, 0] / np.sqrt(cov)
    w = 1.0 / (2.18 / np.maximum(snr, 1.0) + 0.0048)
    sel = np.asarray(bulk.selected(m0, (1200.0, 1.5))) & np.isfinite(rcp)
    rr = m0[:, 1] / m0[:, 0]
    win = sel & (m0[:, 0] >= 2200) & (m0[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5)
    bins = [win & (m0[:, 0] >= a) & (m0[:, 0] < b) for a, b in zip(FB[:-1], FB[1:])]
    print(f"\n--- {t}: window by Mf " + " ".join(f"{a}-{b}".rjust(11) for a, b in zip(FB[:-1], FB[1:]))
          + "   | all templates: unweighted, S/N-weighted (MDD w)")
    print(f"{'N':24s}" + " ".join(f"{b.sum():11d}" for b in bins))
    for s, rf in r["r_fl"].items():
        d = rf - rcp
        print(f"{'flow ' + s + ' - copies':24s}" + " ".join(f"{d[b].mean():+11.5f}" for b in bins)
              + f"   | {d[sel].mean():+.5f}  {np.average(d[sel], weights=w[sel]):+.5f}")
print("\nBRIGHT SPIKE DONE")
