"""How much of the eq.-36 copy cloud does the deterministic centroid map miss? (2026-10-30)
Per galaxy, at the centroid stage's base training Sigma_X (GALAXIES cov_odd[0], as centroid.py's main):
  cloud = the galaxy's shifted copies m(u), weighted w(u) = d2u |J(u)| N(X(u); 0, Sigma_X) (imsims.copies.log_weights)
  map   = the trained flow's centroid step applied to the template, chart -> SigmaXBlockLayer^-1 -> chart^-1
Reports per moment: cloud mean vs map (the training target, should agree); the population variance the map
produces vs the cloud's (= Var_i(cloud mean) + E_i[cloud variance], paired over the same galaxies); the cloud's
own spread relative to the population and to the target noise; and the cloud's skewness / one-sidedness.
CPU numpy for the cloud, JAX for the map.  Usage: python dev/cloud_deficit.py [FLOW] [COPIES] [N_ROWS]
"""
import sys

import fitsio
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "../bfd_cnf_imsims")
import bias as B  # noqa: E402
import bulk  # noqa: E402
from imsims import copies as CP  # noqa: E402

FLOW = sys.argv[1] if len(sys.argv) > 1 else "flows/centroid_n15c_bw32wgd_bdg2w_s7.eqx"
COP = sys.argv[2] if len(sys.argv) > 2 else "../bfd_cnf_imsims/data/copies_bulgedisc_g2_bdg2w_tn15c.fits"
NROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 12_000_000
CUT = (1200.0, 1.5)
NAMES = ("Mf", "Mr", "M1", "M2", "Mc")

f = fitsio.FITS(COP)
gal_t = f["GALAXIES"].read(columns=["moments", "cov", "cov_odd"])
sx = np.asarray(gal_t["cov_odd"][0], np.float64)
cp = f["COPIES"].read(columns=["gal", "u", "moments", "xy", "da"], rows=np.arange(NROWS))
last = cp["gal"][-1]
cp = cp[cp["gal"] != last]                                       # drop the possibly truncated last galaxy
ids, starts, counts = np.unique(cp["gal"], return_index=True, return_counts=True)
m0 = np.asarray(gal_t["moments"][ids], np.float64)
keep = np.asarray(bulk.selected(m0, CUT))
lw = CP.log_weights(cp, sx)
print(f"{len(ids)} galaxies ({keep.sum()} pass the template cut), {len(cp)} copies, base Sigma_X {np.round(sx, 2)}")

mom = np.asarray(cp["moments"], np.float64)
mu = np.zeros((len(ids), 5)); var = np.zeros((len(ids), 5)); m3 = np.zeros((len(ids), 5))
below = np.zeros((len(ids), 5)); neff = np.zeros(len(ids))
for k, (s, c) in enumerate(zip(starts, counts)):
    w = np.exp(lw[s:s + c] - lw[s:s + c].max()); w /= w.sum()
    x = mom[s:s + c]
    mu[k] = w @ x
    d = x - mu[k]
    var[k] = w @ d ** 2
    m3[k] = w @ d ** 3
    below[k] = w @ (x < m0[k])                                    # weight on copies below the template's own value
    neff[k] = 1.0 / np.sum(w ** 2)

fl = bulk.load_flow(FLOW, m0[:20000], key=jr.key(0), shear=True, centroid=True, adapter=True)
bij = fl.bijection.bijection.bijections
chart, sxl = bij[0], bij[1]
cond = B.condition(jnp.zeros(2), jnp.asarray(sx, jnp.float32))
mapf = jax.jit(jax.vmap(lambda m: chart.inverse(sxl.inverse(chart.transform(m), cond))))
mp = np.concatenate([np.asarray(mapf(jnp.asarray(m0[i:i + 4096], jnp.float32)), np.float64) for i in range(0, len(m0), 4096)])

K = keep & np.all(np.isfinite(mp), 1) & np.all(np.isfinite(mu), 1)
cov_t = np.asarray(gal_t["cov"][ids], np.float64)                 # per-galaxy target C_M (packed, bfd order)
diag_idx = [0, 5, 9, 12, 14]                                      # packed 5x5 upper triangle: ff, rr, 11, 22, cc
cm = cov_t[:, diag_idx]
print(f"used {K.sum()} galaxies; median effective copies per cloud {np.median(neff[K]):.0f}\n")
print(f"{'':4s} {'map-mean/sd_cl':>14s} {'popvar map/cloud':>17s} {'cloud sd / pop sd':>18s} {'cloud sd / C_M sd':>18s} "
      f"{'cloud skew':>11s} {'wt below m0':>12s}")
for a, nm in enumerate(NAMES):
    sd_cl = np.sqrt(var[K, a])
    off = np.median((mp[K, a] - mu[K, a]) / sd_cl)
    vmap_ = np.var(mp[K, a]); vcl = np.var(mu[K, a]) + np.mean(var[K, a])
    rel_pop = np.sqrt(np.mean(var[K, a]) / vcl)
    rel_cm = np.median(sd_cl / np.sqrt(cm[K, a]))
    skew = np.median(m3[K, a] / np.maximum(var[K, a], 1e-30) ** 1.5)
    print(f"{nm:4s} {off:14.3f} {vmap_ / vcl:17.5f} {rel_pop:18.4f} {rel_cm:18.4f} {skew:11.3f} {np.median(below[K, a]):12.3f}")
# spin-2 population variance in the shear-carrying ellipticity e = (M1, M2)/Mr
e_cl = mu[K, 2:4] / mu[K, 1:2]
e_mp = mp[K, 2:4] / mp[K, 1:2]
ve_cl = np.var(e_cl, 0) + np.mean((var[K, 2:4]) / mu[K, 1:2] ** 2, 0)
print(f"\nellipticity e1, e2: population variance map / cloud {np.var(e_mp, 0) / ve_cl}  (cloud adds "
      f"{np.mean(var[K, 2:4] / mu[K, 1:2] ** 2, 0) / ve_cl} of the cloud total)")
rat = 0.5 * (var[K, 2] / cm[K, 2] + var[K, 3] / cm[K, 3])          # cloud variance / target noise variance, M1 M2
mf, rr = m0[K, 0], m0[K, 1] / m0[K, 0]
print(f"\nM1/M2 cloud var / C_M var: median {np.median(rat):.5f}  mean {rat.mean():.5f}  p10/p90 {np.percentile(rat, 10):.5f}/{np.percentile(rat, 90):.5f}")
win = (mf >= 2200) & (mf < 90000) & (rr >= 2.2) & (rr < 3.5)
print(f"  in the window (Mf 2200-90000, Mr/Mf 2.2-3.5): median {np.median(rat[win]):.5f}  mean {rat[win].mean():.5f}  (n {win.sum()})")
for lo, hi in ((1200, 2200), (2200, 3000), (3000, 5000), (5000, 9000), (9000, 20000), (20000, 90000)):
    b = win | True
    b = (mf >= lo) & (mf < hi) & (rr >= 2.2) & (rr < 3.5)
    print(f"  Mf {lo:6d}-{hi:<6d}: median {np.median(rat[b]):.5f}  (n {b.sum()})")
for lo, hi in ((1.5, 2.2), (2.2, 2.8), (2.8, 3.5), (3.5, 4.0)):
    b = (rr >= lo) & (rr < hi) & (mf >= 2200)
    print(f"  Mr/Mf {lo}-{hi}: median {np.median(rat[b]):.5f}  (n {b.sum()})")
np.save("flows/cloud_ratio.npy", np.stack([mf, rr, rat], 1))
print("CLOUD DEFICIT DONE")
