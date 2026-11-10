"""Is the DES-depth noisy-template flow too broad at faint flux?  (2026-10-25)  GPU.

The paired deconvolution closed loop (truth = deep bw32nwg flow) shows the DES-depth bw32wg flow's per-target
curvature -sum r 18% low at Mf 2200-3000, i.e. a too-broad likelihood.  bw32wg should model P_true (x) N(C_t,DES);
bw32nwg models P_true (x) N(C_t,deep).  So compare, per flux bin inside Mr/Mf 2.2-3.3, at g = 0:
  T  (template space):  wg flow  vs  nwg flow + N(C_t,DES - C_t,deep)  vs  the DES-depth template catalog itself
  O  (observed space):  wg + N(C_M - C_t,DES)  vs  nwg + N(C_M - C_t,deep)       (C_M from real target rows)
Stats per bin: fraction of draws, mean and sd of Mr/Mf, sd of M1/Mr, sd of Mc/Mr.  Errors: 200-group bootstrap.
Usage: DATA=... python dev/density_broadening.py WG_FLOW WG_TEMPLATES NWG_FLOW NWG_TEMPLATES TARGET_G0_FITS
"""
import os
import sys
sys.path.insert(0, ".")
import equinox as eqx, fitsio, jax, jax.numpy as jnp, jax.random as jr, numpy as np, bfd
import bias as B
import bulk, shear

N, BATCH, NG = 2_000_000, 65536, 200
FB = [2200, 3000, 4500, 8000, 20000, 90000]


def ct_mean(path):
    return bfd.MomentCovariance.bulkUnpack(np.asarray(fitsio.read(path, columns=["cov"])["cov"], float)).mean(0)


def sample(flow_path, td, sx, seed=7):
    flow = bulk.load_flow(flow_path, np.asarray(shear.load(td)[0])[:20000], shear=True, centroid=True)

    @eqx.filter_jit
    def draw(z, s):
        return jax.vmap(lambda zi, si: flow.bijection.transform(zi, B.condition(jnp.zeros(2), si)))(z, s)
    z = flow.base_dist.sample(jr.key(seed), (len(sx),))
    m = np.concatenate([np.asarray(draw(z[i:i + BATCH], sx[i:i + BATCH]), np.float64) for i in range(0, len(sx), BATCH)])
    m[~np.isfinite(m).all(1)] = 1.0     # Mr/Mf = 1: outside every bin
    return m


def noise(C, eps):
    return np.einsum("...ij,nj->ni", np.linalg.cholesky(C), eps)


def stats(m, grp):
    """(bins, 4 stats, NG+1): full value then bootstrap replicates."""
    rng = np.random.default_rng(3); rep = np.vstack([np.ones(NG), rng.multinomial(NG, np.full(NG, 1 / NG), 300)])
    s, e, c = m[:, 1] / m[:, 0], m[:, 2] / m[:, 1], m[:, 4] / m[:, 1]
    out = []
    for lo, hi in zip(FB[:-1], FB[1:]):
        w = ((s >= 2.2) & (s < 3.3) & (m[:, 0] >= lo) & (m[:, 0] < hi)).astype(float)
        b = lambda x: rep @ np.bincount(grp, x * w, NG)
        n, tot = b(np.ones_like(s)), rep @ np.bincount(grp, minlength=NG).astype(float)
        mean = lambda x: b(x) / n
        sd = lambda x: np.sqrt(mean(x * x) - mean(x) ** 2)
        out.append([n / tot, mean(s), sd(s), sd(e), sd(c)])
    return np.array(out)    # (bins, 5, reps)


def show(name, a, b):
    print(f"\n{name}   (ratio b/a - 1 x1e3 for fraction and sd's; difference x1e3 for mean Mr/Mf)")
    print(f"  {'Mf bin':12s} {'frac':>14s} {'<Mr/Mf>':>14s} {'sd Mr/Mf':>14s} {'sd M1/Mr':>14s} {'sd Mc/Mr':>14s}")
    for k, (lo, hi) in enumerate(zip(FB[:-1], FB[1:])):
        cells = []
        for j in range(5):
            d = (b[k, j] - a[k, j]) if j == 1 else (b[k, j] / a[k, j] - 1)
            cells.append(f"{1e3 * d[0]:+7.1f}±{1e3 * d[1:].std():<5.1f}")
        print(f"  {lo:>5}-{hi:<6} " + " ".join(cells))


if __name__ == "__main__":
    wg, td_w, nwg, td_n, tgt = sys.argv[1:6]
    rng = np.random.default_rng(0)
    tm = fitsio.read(td_w, columns=["moments", "cov_odd"])
    sx = jnp.asarray(np.asarray(tm["cov_odd"], np.float32)[np.arange(N) % len(tm)])
    ctw, ctn = ct_mean(td_w), ct_mean(td_n)
    print(f"C_t,DES / C_t,deep (Mf): {ctw[0, 0]:.4g} / {ctn[0, 0]:.4g}")
    mw, mn = sample(wg, td_w, sx), sample(nwg, td_n, sx)
    eps = rng.standard_normal((N, 5)); grp = rng.integers(0, NG, N)
    mn_t = mn + noise(ctw - ctn, eps)
    cat = np.asarray(shear.load(td_w)[0])
    sw, sn, sc = stats(mw, grp), stats(mn_t, grp), stats(cat, rng.integers(0, NG, len(cat)))
    show("T: nwg + N(C_t,DES - C_t,deep) = a,  wg flow = b", sn, sw)
    show("T: DES-depth template catalog = a,  wg flow = b", sc, sw)
    show("T: DES-depth template catalog = a,  nwg + N(dC_t) = b", sc, sn)
    t = fitsio.read(tgt, columns=["cov", "badcenter"])
    C = bfd.MomentCovariance.bulkUnpack(np.asarray(t["cov"][~t["badcenter"].astype(bool)], float))
    row = np.arange(N) % len(C)
    eps2 = rng.standard_normal((N, 5))
    ow = mw + np.einsum("nij,nj->ni", np.linalg.cholesky(C - ctw)[row], eps2)
    on = mn + np.einsum("nij,nj->ni", np.linalg.cholesky(C - ctn)[row], eps2)
    show("O: nwg + N(C_M - C_t,deep) = a,  wg + N(C_M - C_t,DES) = b", stats(on, grp), stats(ow, grp))
