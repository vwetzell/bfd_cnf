"""G2 = Cov(noise in d2m_dg2, noise in the moments) per unit template C_ff: the second-order counterpart of
dev/noise_G.py's G, for shear.py --noise-g2 (2026-11-03, TEMPLATE_NOISE_HIGHER_ORDER.md section 2).

A noisy template's d2m_dg2 shears its own pixel noise at second order, and that noise is correlated with the moment
noise, so a layer regressed onto W_T learns E[W_T | T] = E[w | T] - cbar G2 grad log p_t(T) (Tweedie, as for G).
Exact, as noise_G.py's _block_exact: bfd's getTemplate is linear in kval, white noise has E[Re kval(k) Re kval(k')] =
kvar(k) delta_kk', so E[d2m_dg2[ab, i] m_j] = the DG_ab column of getTemplate on kval := f_j kvar.  No galaxy and no
noiseless template -- allowed for noisy-template flows.  For a catalog with ONE PSF and weight (pixel noise may vary
per template, e.g. bdg2w) G and G2 per unit C_ff are the same for every template, so one evaluation is exact; G is recomputed as the check against
the catalog's noiseG file.

  python dev/noise_G2.py TEMPLATES.fits NOISE_G.npz OUT.npz
"""
import os
import sys

import fitsio
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bfd_cnf_imsims"))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from imsims import sim  # noqa: E402

import bfd  # noqa: E402
from bfd.pqr import Pqr  # noqa: E402

tpath, gpath, out = sys.argv[1:4]
h = fitsio.read_header(tpath, 1)
want = {"WTSIGMA": sim.WEIGHT_SIGMA, "PSFSIGMA": sim.PSF_SIGMA, "PSFE1": sim.PSF_E[0], "PSFE2": sim.PSF_E[1]}
bad = {k: (h[k], v) for k, v in want.items() if k in h and h[k] != v}
assert not bad, f"templates were measured with other settings than sim's defaults: {bad}"
noise = float(h["NOISESIG"])
cov_cat = np.asarray(fitsio.read(tpath, columns=["cov"], rows=np.arange(1000))["cov"], float)
# per-template pixel noise may vary (VAROBS: noise only, PSF fixed): then every C_M is the same shape scaled, and G, G2 per
# unit C_ff are one constant -- check the shape, not the scale
shape = cov_cat / cov_cat[:, :1]
assert np.allclose(shape, shape[0], rtol=1e-5, atol=1e-12), "templates do not share one PSF/weight: use a per-template G2"

wt = bfd.KBlackmanHarris(weightSigma=sim.WEIGHT_SIGMA)
mc = sim._measure(np.zeros((sim.STAMP_N, sim.STAMP_N)), wt, noise, recenter=False)
c = mc.getCovariance().pack()
assert np.allclose(c / c[0], shape[0], rtol=1e-5, atol=1e-12), "this measurement does not reproduce the catalog's C_M shape"
mc._set_wt_f()
g1, g2 = np.zeros((2, 5, 5)), np.zeros((3, 5, 5))
for j in range(5):
    mc._kval = (mc._wt_f_even[j] * mc._kvar).astype(complex)
    e = np.asarray(mc.getTemplate(0.0, 0.0).even, float)
    g1[:, :, j] = e[:, [Pqr.DG1, Pqr.DG2]].T
    g2[:, :, j] = e[:, [Pqr.DG1DG1, Pqr.DG1DG2, Pqr.DG2DG2]].T
G, G2 = g1 / c[0], g2 / c[0]
Gref = np.load(gpath)["G"]
err = np.abs(G - Gref).max() / np.abs(Gref).max()
print(f"check: G recomputed vs {os.path.basename(gpath)}: max |diff| / max |G| = {err:.2e}")
assert err < 1e-3, "recomputed G does not match the catalog's noise-G file"
np.set_printoptions(precision=4, suppress=True)
print("G2 per unit C_ff, g1g1 rows f r 1 2 c x cols f r 1 2 c:\n", G2[0])
np.savez(out, G2=G2, G=G, tmpl=os.path.basename(tpath), noise=noise, cff=c[0], exact=True)
print(f"wrote {out}")
