"""Exact template shear derivatives from the template's own image, for ANY weight.  (2026-10-21)  CPU.
bfd's appendix-C derivatives move the shear onto W by parts and drop the boundary term at kmax, so they are exact only
if W(kmax) = 0.  Harris's window steps by 6e-5 there (Nuttall's by 0), and the dropped term is the whole Harris
derivative error (dev/shear_deriv_check.py: de1 FD/analytic 0.998 in Mr/Mf 2.2-3.5, 0.975 at 3.8-4.5).
Here the derivative is taken on the galaxy instead: lensed by S(g) (galsim), G~_g(k) = G~(S k), so
  dG~/dg1 = L G~,  d2G~/dg1^2 = L^2 G~,  L = kx d/dkx - ky d/dky      (S'' = 1 is the k.grad term inside L^2)
with grad G~ and the Hessian from x- and xx-weighted images (FT[x f] = i d/dk FT[f]) through bfd.simpleImage, PSF
derivatives included (G~ = I~/T~).  bfd's moments are linear in kval, so MomentCalculator on kval = L G~ (L^2 G~) IS
the exact dM/dg1 (d2M/dg1^2) in bfd's own conventions.  The boundary correction is (exact - analytic).
Per galaxy: bfd analytic, exact-k, and image FD at g1 = +/-H (recenter off: concentric galaxies, xyshift ~1e-10).
Usage: [BFD_WEIGHT=harris] python dev/kspace_deriv_check.py N [procs]
"""
import os, sys
import numpy as np

sys.path.insert(0, "../bfd_cnf_imsims")
from imsims import sim  # noqa: E402  (applies BFD_WEIGHT)
import bfd  # noqa: E402

H, N = 0.02, int(sys.argv[1]) if len(sys.argv) > 1 else 20000
PROCS = int(sys.argv[2]) if len(sys.argv) > 2 else 24
EDGES = np.array([1.5, 2.2, 2.6, 3.0, 3.2, 3.4, 3.5, 3.6, 3.8, 4.5])


def kvals(img, psf, n):
    """kd for img, plus the deconvolved k-derivatives of img: grad (2) and Hessian (xx, xy, yy)."""
    ctr = (n / 2, n / 2)
    yy, xx = (np.mgrid[0:n, 0:n] - n / 2) * sim.PIXEL_SCALE           # sky units about the origin (axis 1 = x)
    K = lambda f, p=psf: bfd.simpleImage(f, ctr, psf, pixel_scale=sim.PIXEL_SCALE, pad_factor=sim.PAD_FACTOR,
                                         pixel_noise=sim.NOISE_SIGMA).kval
    kd = bfd.simpleImage(img, ctr, psf, pixel_scale=sim.PIXEL_SCALE, pad_factor=sim.PAD_FACTOR,
                         pixel_noise=sim.NOISE_SIGMA)
    s = psf.sum()
    G = kd.kval
    # FT[x_a f] = c d/dk_a FT[f], c = +/-i by bfd's FFT sign: fixed in __main__ (the wrong sign misses FD by 200%)
    gI = [K(xx * img), K(yy * img)]
    gT = [K(xx * psf) / s, K(yy * psf) / s]                          # (d T~ / T~) up to the same factor
    hI = {"xx": K(xx * xx * img), "xy": K(xx * yy * img), "yy": K(yy * yy * img)}
    hT = {"xx": K(xx * xx * psf) / s, "xy": K(xx * yy * psf) / s, "yy": K(yy * yy * psf) / s}
    # G = I/T: grad G = gI - G gT ; Hess G = hI - gI_a gT_b - gI_b gT_a - G (hT - 2 gT_a gT_b)   (all in "x-moment" units)
    gG = [gI[a] - G * gT[a] for a in (0, 1)]
    idx = {"xx": (0, 0), "xy": (0, 1), "yy": (1, 1)}
    hG = {k: hI[k] - gI[a] * gT[b] - gI[b] * gT[a] - G * (hT[k] - 2 * gT[a] * gT[b]) for k, (a, b) in idx.items()}
    return kd, G, gG, hG


def one(args):
    lo, hi, pop, conv = args
    n = sim.STAMP_N
    wt = bfd.KBlackmanHarris(weightSigma=sim.WEIGHT_SIGMA)
    psf = bfd.drawGauss(sim.psf_cov(), shape=(n, n), ctr=(n / 2, n / 2))
    out = np.zeros((hi - lo, 7, 5))      # M0, d1 bfd, d1 exact, d1 FD, d2 bfd, d2 exact, d2 FD
    for j in range(hi - lo):
        g = pop[j]
        img = sim.draw_bulge_disc(g)
        kd, G, gG, hG = kvals(img, psf, n)
        mc = bfd.MomentCalculator(kd, wt)
        M0 = np.asarray(mc.getMoment(0.0, 0.0).even, float)
        t = np.asarray(mc.getTemplate(0.0, 0.0).even, float)
        kx, ky = kd.kx, kd.ky
        # FT[x f] = c d/dk FT[f] with c = +/-i: grad_true = gG / c, Hess_true = hG / c^2 = -hG
        c = 1j * conv
        Gx, Gy = gG[0] / c, gG[1] / c
        Gxx, Gxy, Gyy = (hG[k] / c ** 2 for k in ("xx", "xy", "yy"))
        L1 = kx * Gx - ky * Gy
        L2 = kx * kx * Gxx - 2 * kx * ky * Gxy + ky * ky * Gyy + kx * Gx + ky * Gy
        mom = lambda kv: np.asarray(bfd.MomentCalculator(
            bfd.KData(kv, kx, ky, kd.d2k, kd.conjugate, kvar=kd.kvar), wt).getMoment(0.0, 0.0).even, float)
        Mp = np.asarray(sim._measure(sim.draw_bulge_disc(g, shear=(H, 0.0)), wt, recenter=False).getMoment(0, 0).even, float)
        Mm = np.asarray(sim._measure(sim.draw_bulge_disc(g, shear=(-H, 0.0)), wt, recenter=False).getMoment(0, 0).even, float)
        out[j] = [M0, t[:, bfd.pqr.Pqr.DG1], mom(L1), (Mp - Mm) / (2 * H),
                  t[:, bfd.pqr.Pqr.DG1DG1], mom(L2), (Mp + Mm - 2 * M0) / H ** 2]
    return out


def run(pop, conv):
    from multiprocessing import get_context
    cuts = np.linspace(0, len(pop), PROCS * 4 + 1).astype(int)
    jobs = [(a, b, pop[a:b], conv) for a, b in zip(cuts, cuts[1:]) if b > a]
    with get_context("spawn").Pool(PROCS) as p:
        return np.concatenate(p.map(one, jobs))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sim.PSF_E, sim.PSF_SIGMA = (0.0, 0.0), 0.40
    sample, _ = sim.POPULATIONS["bulgedisc_g2"]
    pop = sample(N, np.random.default_rng(3))
    # sign convention of FT[x f] vs d/dk: pick the one under which exact-k reproduces FD on the first galaxies
    trial = {c: one((0, 50, pop[:50], c)) for c in (1, -1)}
    err = {c: np.abs(r[:, 2, 2] / r[:, 3, 2] - 1).mean() for c, r in trial.items()}
    conv = min(err, key=err.get)
    print(f"weight {os.environ.get('BFD_WEIGHT', 'default')}  coeffs {bfd.KBlackmanHarris.coeffs}; "
          f"FT sign {conv:+d} (mean |exact/FD - 1| on dM1, 50 galaxies: +1 {err[1]:.2e}, -1 {err[-1]:.2e})")
    r = run(pop, conv)
    M0 = r[:, 0]
    s = M0[:, 1] / M0[:, 0]
    sel = (M0[:, 0] > 2200) & (M0[:, 0] < 20000)
    b = np.digitize(s, EDGES) - 1
    names = ["Mf", "Mr", "M1"]
    print(f"band-mean ratios, Mf 2200-20000, {N} galaxies;  FD/bfd | FD/exact  (d1 = d/dg1, d2 = d2/dg1^2)")
    print(f"{'band':>9s} {'n':>6s} " + " ".join(f"{'d1' + m:>17s}" for m in names) + " " +
          " ".join(f"{'d2' + m:>17s}" for m in ("Mr", "M1")))
    def line(lab, k):
        f = lambda fd, x, i: fd[k, i].sum() / x[k, i].sum()
        c1 = " ".join(f"{f(r[:, 3], r[:, 1], i):.5f}|{f(r[:, 3], r[:, 2], i):.5f}" for i in (0, 1, 2))
        c2 = " ".join(f"{f(r[:, 6], r[:, 4], i):.5f}|{f(r[:, 6], r[:, 5], i):.5f}" for i in (1, 2))
        print(f"{lab:>9s} {k.sum():>6d} {c1} {c2}")
    for i in range(len(EDGES) - 1):
        line(f"{EDGES[i]:.1f}-{EDGES[i + 1]:.1f}", sel & (b == i))
    line("2.2-3.5", sel & (s > 2.2) & (s < 3.5))
    rel = np.abs(r[:, 2, 2] - r[:, 3, 2]) / np.abs(r[sel, 3, 2]).mean()
    print(f"per-galaxy |dM1 exact - FD| / mean|dM1 FD|: p50 {np.median(rel[sel]):.2e} p99 {np.percentile(rel[sel], 99):.2e}")
    np.save(f"logs/desv/kspace_deriv_{os.environ.get('BFD_WEIGHT', 'default')}.npy", r)
