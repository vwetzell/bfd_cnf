"""Is there enough information in the templates?  Per flux x |e| window cell: scatter of each training template's
target er = (dm_dg[g1,M1] + dm_dg[g2,M2]) / (2 Mr) about a quadratic fit in (log Mf, Mr/Mf, Mc/Mr, |e|) within the cell
(the cell's own trend removed), standard error of the cell's conditional mean = sd / sqrt(n), relative to |<er>|; then
an m1 floor = k * sum_b W_b se_b/|er_b| (coherent, conservative) and k * sqrt(sum (W_b se_b/|er_b|)^2) (independent
cells), with k = 0.88 m1 per 1e-3 relative response and W_b the Fisher weights (resp_predict).  noise-G term omitted
(0.2-0.4% of dm_dg rms)."""
import numpy as np, fitsio
t = fitsio.read("flows/lastlayer/moments_bulgedisc_g2_bdg2w20.fits", columns=["moments", "dm_dg"])
m, d = np.asarray(t["moments"], np.float64), np.asarray(t["dm_dg"], np.float64)
n_tr = int(0.9 * len(m)); m, d = m[:n_tr], d[:n_tr]
rr = m[:, 1] / m[:, 0]; e = np.hypot(m[:, 2], m[:, 3]) / np.maximum(m[:, 1], 1e-9)
win = (m[:, 0] >= 2200) & (m[:, 0] < 90000) & (rr >= 2.2) & (rr < 3.5) & (rr >= 1.5)
er = (d[:, 0, 2] + d[:, 1, 3]) / (2 * m[:, 1])
FE = np.array([2200, 4000, 7000, 12000, 20000, 40000, 90001.0]); EE = np.array([0, 0.1, 0.2, 0.3, 0.5])
W = np.array([[.083, .102, .038, .010], [.128, .098, .023, .005], [.114, .065, .014, .003],
              [.079, .041, .009, .002], [.067, .036, .008, .002], [.042, .024, .005, .002]])
DIFF = np.array([[-3.9, 5.3, 13.2, 40.5], [-1.2, .5, 4.8, 1.6], [4.3, 4.5, 4.6, -18.2],
                 [6.8, 3.7, -3.7, -34.1], [9.0, .1, -13.4, -38.0], [9.5, -2.2, -17.0, -40.8]])   # s11 - s8 shear misfit, x1e-4
k = 0.88
rel_se = np.zeros((6, 4)); print("cell: n, <er>, resid sd (x1e-4), se of mean (x1e-4), |s11-s8| (x1e-4), ratio diff/se")
for j in range(6):
    for q in range(4):
        b = win & (m[:, 0] >= FE[j]) & (m[:, 0] < FE[j + 1]) & (e >= EE[q]) & (e < EE[q + 1])
        x = np.stack([np.log(m[b, 0]), rr[b], m[b, 4] / m[b, 1], e[b]], 1); x = (x - x.mean(0)) / (x.std(0) + 1e-12)
        X = np.concatenate([np.ones((b.sum(), 1)), x, x ** 2, np.stack([x[:, i] * x[:, j_] for i in range(4) for j_ in range(i + 1, 4)], 1)], 1)
        res = er[b] - X @ np.linalg.lstsq(X, er[b], rcond=None)[0]
        sd = res.std(ddof=X.shape[1]); se = sd / np.sqrt(b.sum()); mu = er[b].mean()
        rel_se[j, q] = se / abs(mu)
        print(f"  Mf {int(FE[j]):>6d} |e| {EE[q]:.1f}-{EE[q+1]:.1f}: n {b.sum():7d}  <er> {mu:+.4f}  sd {1e4*sd:7.1f}  se {1e4*se:5.2f}"
              f"  |diff| {abs(DIFF[j, q]):5.1f}  ratio {abs(DIFF[j, q]) / (1e4 * se):6.1f}")
print(f"\nm1 floor from template-sample noise in the conditional mean (x1e-3): coherent {k * 1e3 * np.sum(W * rel_se):.3f}, "
      f"independent cells {k * 1e3 * np.sqrt(np.sum((W * rel_se) ** 2)):.3f}")
print(f"seed-difference m1 implied by the s11 - s8 shear misfit map: {k * 1e3 * np.sum(W * (1e-4 * DIFF) / 0.45):+.3f} (|er| ~ 0.45)")
