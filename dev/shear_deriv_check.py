"""Are bfd's analytic shear derivatives right at the 0.1% level?  (2026-10-17)  CPU, numpy.
The exact eq.-35 model built from the TRUE galaxies' copies (dev/target_noise_model.py) over-predicts the rendered
targets' window e1 response by 0.36% +/- 0.11% at every Mr/Mf ceiling; template copies and the flow show the same
excess.  Common to all three: moments lensed by bfd's dm_dg / d2m_dg2, where the targets are sheared in the image.
Here the same 1M fixed-condition galaxies are rendered NOISELESS at g1 = 0, +/-H (image-level shear, seed 3) and
the finite differences are compared with the g = 0 render's own derivatives, per Mr/Mf band (of the g = 0 moments)
inside Mf 2200-20000:
  d1   (M(+H) - M(-H)) / 2H        vs dm_dg[g1]   -> ratio of band means, for Mf, Mr, M1, and e1 = M1/Mr, s = Mr/Mf
  d2   (M(+H) + M(-H) - 2 M(0)) / H^2   vs d2m_dg2[g1g1]
  Taylor: M(0) + H dm + H^2/2 d2m vs M(+H): band-mean residual / band-mean response
FD truncation is O(H^2) relative ~ 4e-4 * (third/first derivative scale).
Usage: python dev/shear_deriv_check.py [TAG]   (default desv_fixed_nl: targets_bdg2_{g0,g1p02,g1m02}_1m_TAG.fits)
"""
import sys
import numpy as np, fitsio

D = "../bfd_cnf_imsims/data/"
TAG = sys.argv[1] if len(sys.argv) > 1 else "desv_fixed_nl"
H, FLUX, NCH = 0.02, (2200.0, 20000.0), 32
EDGES = np.array([1.5, 2.2, 2.6, 3.0, 3.2, 3.4, 3.5, 3.6, 3.8, 4.5])
cols = ["moments", "dm_dg", "d2m_dg2", "badcenter", "xyshift"]
z, p, m = (fitsio.read(f"{D}targets_bdg2_{a}_1m_{TAG}.fits", columns=cols) for a in ("g0", "g1p02", "g1m02"))
ok = ~(z["badcenter"] | p["badcenter"] | m["badcenter"])
print(f"{TAG}: {(~ok).sum()} badcenter dropped; |xyshift| max {np.abs(z['xyshift']).max():.2e} (g0), "
      f"{np.abs(p['xyshift']).max():.2e} (+g)")
M0, Mp, Mm = (np.asarray(a["moments"][ok], np.float64) for a in (z, p, m))
d1a, d2a = np.asarray(z["dm_dg"][ok, 0], np.float64), np.asarray(z["d2m_dg2"][ok, 0], np.float64)
d1f, d2f = (Mp - Mm) / (2 * H), (Mp + Mm - 2 * M0) / H ** 2
tay = M0 + H * d1a + 0.5 * H * H * d2a - Mp
# derived: e1 = M1/Mr and s = Mr/Mf (chain rule for the analytic side, FD on the rendered side)
e1 = lambda M: M[:, 2] / M[:, 1]
s = lambda M: M[:, 1] / M[:, 0]
de1a = d1a[:, 2] / M0[:, 1] - M0[:, 2] * d1a[:, 1] / M0[:, 1] ** 2
dsa = d1a[:, 1] / M0[:, 0] - M0[:, 1] * d1a[:, 0] / M0[:, 0] ** 2
de1f, dsf = (e1(Mp) - e1(Mm)) / (2 * H), (s(Mp) - s(Mm)) / (2 * H)
sel = (M0[:, 0] > FLUX[0]) & (M0[:, 0] < FLUX[1])
b = np.digitize(s(M0), EDGES) - 1
ch = np.arange(len(M0)) % NCH


def rat(num, den, k):
    """band-mean ratio num/den with a jackknife over NCH interleaved chunks."""
    N = np.bincount(ch[k], num[k], NCH); Dn = np.bincount(ch[k], den[k], NCH)
    v = N.sum() / Dn.sum()
    jk = (N.sum() - N) / (Dn.sum() - Dn)
    return v, np.sqrt((NCH - 1) / NCH * ((jk - jk.mean()) ** 2).sum())


rows = [("dMf", d1f[:, 0], d1a[:, 0]), ("dMr", d1f[:, 1], d1a[:, 1]), ("dM1", d1f[:, 2], d1a[:, 2]),
        ("de1", de1f, de1a), ("ds", dsf, dsa), ("d2M1", d2f[:, 2], d2a[:, 2]), ("d2Mr", d2f[:, 1], d2a[:, 1])]
print(f"FD / analytic, band means (+/- jackknife), Mf {FLUX}; bands in g = 0 Mr/Mf")
print(f"{'band':>10s} {'n':>7s} " + " ".join(f"{r[0]:>16s}" for r in rows) + f" {'Taylor resid M1':>16s}")
for i in range(len(EDGES) - 1):
    k = sel & (b == i)
    out = [rat(f, a, k) for _, f, a in rows]
    t = rat(tay[:, 2], H * d1a[:, 2], k)
    print(f"{EDGES[i]:>4.1f}-{EDGES[i + 1]:<4.1f} {k.sum():>7d} " + " ".join(f"{v:>8.5f}+/-{e:.5f}" for v, e in out)
          + f" {t[0]:>+8.5f}+/-{t[1]:.5f}")
k = sel & (s(M0) > 2.2) & (s(M0) < 3.5)
out = [rat(f, a, k) for _, f, a in rows]
print(f"{'2.2-3.5':>10s} {k.sum():>7d} " + " ".join(f"{v:>8.5f}+/-{e:.5f}" for v, e in out))
q = np.abs(de1f - de1a)[k] / np.abs(de1a[k]).mean()
print(f"per-galaxy |de1 FD - analytic| / mean|de1|, 2.2-3.5: p50 {np.median(q):.2e}  p99 {np.percentile(q, 99):.2e}")
