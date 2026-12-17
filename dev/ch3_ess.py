"""Dissertation ch.3 (settings section): how much the 1/|J(M_n)| draw weight lowers the effective number of draws
N~ = (sum w)^2 / sum w^2 of the per-target integral (eq. cnf_is).  Same draws, bias.py's own pieces: mixture_draws
(alpha 0.5, 8192 draws), Delta C_M = C_M - <C_M, templates>, Delta Sigma_X = Sigma_X - <Sigma_X, templates>, the DES-depth
flow 1 (mx4 bw32mx_bdg2w_s7); N~ with log_wt (as bias.py's own ESS print) and with log_wt - log J(draw) (TARGET_JAC, what
the estimate uses).  Selected fixed targets (zero arm, 2200 < Mf < 9e4, 2.2 < Mr/Mf < 3.5), the first NT of them.
Usage: python dev/ch3_ess.py [NT]   (local GPU)
"""
import sys

sys.path.insert(0, ".")
import numpy as np
import fitsio
import jax.numpy as jnp
import jax.random as jr

import bias as B
import bulk
import shear

NT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
D = "../bfd_cnf_imsims/data"
TD = f"{D}/moments_bulgedisc_g2_bdg2w.fits"
TG = f"{D}/targets_bdg2w_g0_1m_desv_fixed.fits"
import os  # 11-12: FLOW env (final recipe: flows/mx4af/centroid_n15c_bw32af_bdg2w_s7.eqx)
flow = bulk.load_flow(os.environ.get("FLOW", "flows/mx4/centroid_n15c_bw32mx_bdg2w_s7.eqx"), shear.load(TD)[0], key=jr.key(0), shear=True,
                      centroid=True, flux_sas=None)
t = fitsio.read(TG, columns=["moments", "cov_odd", "badcenter"])
m = np.asarray(t["moments"], np.float64)
sel = (m[:, 0] > 2200) & (m[:, 0] < 9e4) & (m[:, 1] / m[:, 0] > 2.2) & (m[:, 1] / m[:, 0] < 3.5) & ~t["badcenter"].astype(bool)
idx = np.flatnonzero(sel)[:NT]
m = m[idx]
cov = B.load_cov(TG)
cov = (cov if cov.ndim == 2 else cov[idx]) - B.template_cov(TD)
sx = np.asarray(t["cov_odd"][idx], np.float64) - B.template_sigma_x(TD)
e0, e1 = [], []
for i in range(0, NT, 100):   # 100 targets x 8192 draws per block (500 OOMs a 16 GB card)
    sl = slice(i, i + 100)
    c_ = cov if cov.ndim == 2 else cov[sl]
    d, lw = B.mixture_draws(flow, m[sl], c_, 8192, 0.5, 1001 + i, sigma_x=sx[sl])
    e0.append(np.asarray(B.ess(flow, m[sl], d, lw, 25, sx[sl])))
    e1.append(np.asarray(B.ess(flow, m[sl], d, np.asarray(lw) - np.asarray(B._log_jac(jnp.asarray(d))), 25, sx[sl])))
e0, e1 = np.concatenate(e0), np.concatenate(e1)
r = e1 / e0
print(f"{len(r)} selected fixed targets, 8192 draws: N~ without 1/J median {np.median(e0):.0f}, with {np.median(e1):.0f}")
print(f"  N~ lowered by the 1/|J| factor: median {100 * (1 - np.median(r)):.2f}%  (per-target median of 1 - ratio "
      f"{100 * np.median(1 - r):.2f}%);  worst target: factor {np.max(e0 / e1):.2f};  99.9th pct factor {np.percentile(e0 / e1, 99.9):.2f}")
worst = np.argmax(e0 / e1)
print(f"  worst target: Mf {m[worst, 0]:.0f}  Mr/Mf {m[worst, 1] / m[worst, 0]:.2f}  N~ {e0[worst]:.0f} -> {e1[worst]:.0f}")
print("CH3 ESS DONE")
