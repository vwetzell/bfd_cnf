"""Template noise vs the additive-Gaussian model, from the bdg2w / bdg2nw twins (same noise field scaled by s per row).
Noise part of the DES-depth template N = s (Mw - Mn)/(s - 1), galaxy part Mg = (s Mn - Mw)/(s - 1) (exact for linear
moments at a common centre; recentring breaks it).  z = N / sqrt(diag C_w): additive Gaussian => mean 0, var 1, skew 0,
kurt 0, independent of the galaxy.  Bins on the galaxy part, Mr/Mf 2.2-3.5."""
import fitsio, numpy as np, bfd
D = '../bfd_cnf_imsims/data/'
cols = ['moments', 'cov', 'cov_odd', 'xyshift']
w, n = (fitsio.read(D + f'moments_bulgedisc_g2_{t}.fits', columns=cols) for t in ('bdg2w', 'bdg2nw'))
Mw, Mn = (np.asarray(x['moments'], float) for x in (w, n))
s = np.sqrt(w['cov'][:, 0] / n['cov'][:, 0])[:, None]
N, Mg = s * (Mw - Mn) / (s - 1), (s * Mn - Mw) / (s - 1)
Cw = np.asarray(bfd.MomentCovariance.bulkUnpack(w['cov']), float)
z = N / np.sqrt(np.einsum('nii->ni', Cw))
# centroid: shift should scale by s
xw, xn = np.asarray(w['xyshift'], float), np.asarray(n['xyshift'], float)
xr = (xw - s * xn)                          # nonlinear part of the noisy template's recentring
sr = Mg[:, 1] / Mg[:, 0]
FB = [1200, 2200, 3000, 4500, 8000, 20000, 90000]
lab = ['Mf', 'Mr', 'M1', 'M2', 'Mc']
print(f"s median {np.median(s):.3f} (range {s.min():.2f}-{s.max():.2f})")
for lo, hi in zip(FB[:-1], FB[1:]):
    k = (Mg[:, 0] >= lo) & (Mg[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5)
    zz = z[k]; m = zz.mean(0); v = zz.var(0)
    sk = ((zz - m) ** 3).mean(0) / v ** 1.5; ku = ((zz - m) ** 4).mean(0) / v ** 2 - 3
    snr = np.median(Mg[k, 0] / np.sqrt(w['cov'][k, 0]))
    print(f"Mf {lo:>5}-{hi:<5} n {k.sum():6d} tmpl S/N {snr:5.1f}  centroid nonlin rms/|shift| "
          f"{np.sqrt((xr[k]**2).sum(1).mean() / (xw[k]**2).sum(1).mean()):.3f}")
    for name, a in (('mean', m), ('var-1', v - 1), ('skew', sk), ('kurt', ku)):
        print(f"   {name:>6s} " + "  ".join(f"{l} {x:+.4f}" for l, x in zip(lab, a)))
# galaxy dependence of the noise variance at faint flux, by size
k0 = (Mg[:, 0] >= 2200) & (Mg[:, 0] < 4500)
print("var(z)-1 at Mf 2200-4500 by Mr/Mf band:")
for lo, hi in zip([1.5, 2.2, 2.6, 3.0, 3.3, 3.5], [2.2, 2.6, 3.0, 3.3, 3.5, 3.9]):
    k = k0 & (sr >= lo) & (sr < hi)
    print(f"  {lo}-{hi} n {k.sum():6d} " + "  ".join(f"{l} {x:+.4f}" for l, x in zip(lab, z[k].var(0) - 1))
          + "   mean " + "  ".join(f"{x:+.3f}" for x in z[k].mean(0)))
# Is the mean the Kac-Rice J(T) tilt (which the 1/J weight on every prior draw cancels)?  First order:
# E[N | G] = C_w grad log J(Mg), grad log J = (0, 2Mr, -2M1, -2M2, 0) / (Mr^2 - M1^2 - M2^2)
J = Mg[:, 1] ** 2 - Mg[:, 2] ** 2 - Mg[:, 3] ** 2
gl = np.stack([0 * J, 2 * Mg[:, 1], -2 * Mg[:, 2], -2 * Mg[:, 3], 0 * J], 1) / J[:, None]
zp = np.einsum('nij,nj->ni', Cw, gl) / np.sqrt(np.einsum('nii->ni', Cw))
print("\nmean z: measured / J-tilt prediction / excess (x1e3), Mr/Mf 2.2-3.5")
for lo, hi in zip(FB[:-1], FB[1:]):
    k = (Mg[:, 0] >= lo) & (Mg[:, 0] < hi) & (sr >= 2.2) & (sr < 3.5)
    a, b = z[k].mean(0), zp[k].mean(0); e = z[k].std(0) / np.sqrt(k.sum())
    print(f"Mf {lo:>5}-{hi:<5} " + "  ".join(f"{l} {1e3*x:+5.1f}/{1e3*y:+5.1f}/{1e3*(x-y):+5.1f}±{1e3*ee:.1f}"
                                         for l, x, y, ee in zip(lab, a, b, e)))
