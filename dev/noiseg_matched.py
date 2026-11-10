"""Is the noise-G term the right size?  Exact answer from row-matched templates.  (2026-10-25)  GPU.

bdg2w (DES-depth, noise sigma_w) and bdg2nw (deep, sigma_n) are the same galaxies with the same pixel-noise field
scaled (seed 0; noise from default_rng([seed, 1, i])).  Moments and bfd dm_dg are linear in the image, so per row the
noise part of the DES-depth derivative is N = s (D_w - D_n) / (s - 1), s = sigma_w / sigma_n (from C_ff), exact up to
the noise-dependent recentring.  shear.noise_g_term (nt) is the flow-score estimate of -E[N | T] that the shear and
centroid stages add to D_w ("template noise does not shear").  Per bin of the NOISY moments, x1e3:
  slope   sum(-N).nt / sum nt.nt - 1   per partial (0 if nt = E[-N | T])
  mean    <D_w + nt - D_gal> / <D_gal> for dM1/dg1, dM2/dg2 pooled: the trained target's mean-response error;
          the same with nt = 0 (raw) for reference.  D_gal = (s D_n - D_w) / (s - 1).
Score: the final flow's own grad log p at g = 0 and the template's Sigma_X (training used the shear-stage bulk).
Usage: python dev/noiseg_matched.py FLOW TEMPLATES_W TEMPLATES_N NOISE_G_W
"""
import sys
sys.path.insert(0, ".")
import equinox as eqx, fitsio, jax, jax.numpy as jnp, numpy as np
import bias as B
import bulk, shear

NMAX, BATCH, NG = 300_000, 4096, 100
PART = {"Mf/g1": (0, 0), "Mr/g1": (0, 1), "M1/g1": (0, 2), "M2/g2": (1, 3), "Mc/g1": (0, 4)}
FB, SB = [1200, 2200, 3000, 4500, 8000, 20000, 90000], [2.2, 2.6, 3.0, 3.3, 3.5, 3.7, 3.9]

if __name__ == "__main__":
    fpath, tw, tn, ngp = sys.argv[1:5]
    cols = ["moments", "cov", "cov_odd", "dm_dg"]
    w, n = fitsio.read(tw, columns=cols), fitsio.read(tn, columns=cols)
    mw, mn = np.asarray(w["moments"], np.float64), np.asarray(n["moments"], np.float64)
    assert np.corrcoef(mw[:, 0], mn[:, 0])[0, 1] > 0.9999, "templates are not row-matched"
    sr = mw[:, 1] / mw[:, 0]
    rows = np.flatnonzero(bulk.physical(mw) & bulk.physical(mn) & (mw[:, 0] >= FB[0]) & (mw[:, 0] < FB[-1])
                          & (sr >= SB[0]) & (sr < SB[-1]))[:NMAX]
    m = mw[rows]
    s = np.sqrt(w["cov"][rows, 0] / n["cov"][rows, 0])[:, None, None]
    sc = np.stack([mn[rows, 0], mn[rows, 1], mn[rows, 1], mn[rows, 1], mn[rows, 4]], -1)[:, None, :]
    Dw, Dn = np.asarray(w["dm_dg"][rows], np.float64), np.asarray(n["dm_dg"][rows], np.float64)
    N = s * (Dw - Dn) / (s - 1)
    Dg = Dw - N
    flow = bulk.load_flow(fpath, mw[bulk.physical(mw)][:20000], shear=True, centroid=True)
    sc_f = eqx.filter_jit(jax.vmap(jax.grad(lambda mi, si: flow.log_prob(mi, B.condition(jnp.zeros(2), si)))))
    sx = jnp.asarray(np.asarray(w["cov_odd"][rows], np.float32))
    score = np.concatenate([np.asarray(sc_f(jnp.asarray(m[i:i + BATCH], jnp.float32), sx[i:i + BATCH]), np.float64)
                            for i in range(0, len(m), BATCH)])
    nt = shear.noise_g_term(score, w["cov"][rows, 0], ngp)
    print(f"{len(rows)} matched rows, {np.sum(~np.isfinite(nt).all((1, 2)))} non-finite nt; s = {s.mean():.3f} +/- {s.std():.3f}")
    print(f"rms nt / rms N  (g1: f r 1 2 c) {np.round((nt[:, 0] / sc[:, 0]).std(0) / (N[:, 0] / sc[:, 0]).std(0), 4)}")
    nt = np.where(np.isfinite(nt), nt, 0.0)
    Ns, nts = -N / sc, nt / sc
    grp = np.random.default_rng(0).integers(0, NG, len(m))
    rep = np.vstack([np.ones(NG), np.random.default_rng(1).multinomial(NG, np.full(NG, 1 / NG), 300)])
    b = lambda x, k: rep @ np.bincount(grp, x * k, NG)
    cell = lambda x: f"{1e3 * x[0]:+7.1f}±{1e3 * x[1:].std():<5.1f}"
    s_ = m[:, 1] / m[:, 0]
    bins = [(f"Mf {lo}-{hi}", (s_ >= 2.2) & (s_ < 3.3) & (m[:, 0] >= lo) & (m[:, 0] < hi)) for lo, hi in zip(FB[:-1], FB[1:])]
    bins += [(f"Mr/Mf {lo}-{hi}", (s_ >= lo) & (s_ < hi) & (m[:, 0] >= 2200)) for lo, hi in zip(SB[:-1], SB[1:])]
    print(f"\nbinned by noisy moments, x1e3.  slope = sum(-N).nt/sum nt.nt - 1 per partial; "
          f"mean err = <D_w + nt - D_gal>/<D_gal> (M1,M2 pooled), raw = same without nt")
    print(f"{'bin':>18s} {'n':>7s} " + " ".join(f"{k:>14s}" for k in PART) + f" {'mean err':>14s} {'raw':>14s}")
    for lab, k in bins:
        k = k.astype(float); cs = []
        for i, j in PART.values():
            cs.append(cell(b(Ns[:, i, j] * nts[:, i, j], k) / b(nts[:, i, j] ** 2, k) - 1))
        dg = b(Dg[:, 0, 2] + Dg[:, 1, 3], k)
        err = b(Dw[:, 0, 2] + nt[:, 0, 2] - Dg[:, 0, 2] + Dw[:, 1, 3] + nt[:, 1, 3] - Dg[:, 1, 3], k) / dg
        raw = b(Dw[:, 0, 2] - Dg[:, 0, 2] + Dw[:, 1, 3] - Dg[:, 1, 3], k) / dg
        print(f"{lab:>18s} {int(k.sum()):>7d} " + " ".join(f"{c:>14s}" for c in cs) + f" {cell(err):>14s} {cell(raw):>14s}")
