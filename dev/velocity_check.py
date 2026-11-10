"""Does the flow's shear transport match the templates' dm_dg?  (2026-10-25)  GPU.

The paired closed loop shows the DES-depth bw32wg flow's per-target score ~2% weak against the deep-template truth
flow, in every flux bin, while its g = 0 density matches (dev/density_broadening.py).  The score is set by the
transport v(m) = dm/dg at fixed latent.  The shear stage regresses v onto each template's bfd dm_dg plus the noise-G
Tweedie term (shear.noise_g_term, "template noise does not shear").  Here, per (Mf, Mr/Mf, |e|) bin of template
moments, for the full flow (shear layer + centroid adapter, jacfwd of transform(inverse(m, 0), g) at g = 0):
  slope   sum v.t / sum v.v   over all 10 partials (0 if v = E[t | m], noise in t does not dilute it) (each moment / _scale), t = raw dm_dg  and  t = dm_dg + noise term
  mean    <v>/<t> - 1 for dM1/dg1 (the spin-0 bins' mean response)
If DEEP is given and its rows are the same galaxies (Mf corr > 0.999), t = the deep template's dm_dg (galaxy-only
response, the physical target for "galaxy shears, noise does not") is added as a third reference.
Usage: python dev/velocity_check.py FLOW TEMPLATES NOISE_G [DEEP_TEMPLATES]
"""
import sys
sys.path.insert(0, ".")
import equinox as eqx, fitsio, jax, jax.numpy as jnp, numpy as np
import bias as B
import bulk, shear

N, BATCH, NG = 200_000, 4096, 100
FB, SB, EB = [2200, 3000, 4500, 8000, 20000, 90000], [2.2, 3.3, 3.6, 3.9], [0.0, 0.2, 0.4, 1.0]


def physical_rows(path):
    t = fitsio.read(path, columns=["moments", "cov", "cov_odd", "dm_dg"])
    ok = bulk.physical(np.asarray(t["moments"], np.float64))
    return t[ok]


def velocity(flow, m, sx):
    def one(mi, si):
        z = flow.bijection.inverse(mi, B.condition(jnp.zeros(2), si))
        return jax.jacfwd(lambda g: flow.bijection.transform(z, B.condition(g, si)))(jnp.zeros(2)).T   # (2, 5)
    f = eqx.filter_jit(jax.vmap(one))
    return np.concatenate([np.asarray(f(m[i:i + BATCH], sx[i:i + BATCH]), np.float64) for i in range(0, len(m), BATCH)])


if __name__ == "__main__":
    fpath, td, ngp = sys.argv[1:4]
    t = physical_rows(td)
    m_all = np.asarray(t["moments"], np.float64)
    flow = bulk.load_flow(fpath, m_all[:20000], shear=True, centroid=True)
    s = m_all[:, 1] / m_all[:, 0]
    keep = np.flatnonzero((m_all[:, 0] >= FB[0]) & (m_all[:, 0] < FB[-1]) & (s >= SB[0]) & (s < SB[-1]))[:N]
    m = m_all[keep]
    sc = np.asarray(shear._scale(jnp.asarray(m)))[:, None, :]
    v = velocity(flow, jnp.asarray(m, jnp.float32), jnp.asarray(np.asarray(t["cov_odd"][keep], np.float32)))
    raw = np.asarray(t["dm_dg"][keep], np.float64)
    # the final flow's own grad log p_t at g = 0 (the chain scored with its shear-stage bulk; same density at g = 0)
    sc_f = eqx.filter_jit(jax.vmap(jax.grad(lambda mi, si: flow.log_prob(mi, B.condition(jnp.zeros(2), si)))))
    sxk = jnp.asarray(np.asarray(t["cov_odd"][keep], np.float32))
    score = np.concatenate([np.asarray(sc_f(jnp.asarray(m[i:i + BATCH], jnp.float32), sxk[i:i + BATCH]), np.float64)
                            for i in range(0, len(m), BATCH)])
    nt = shear.noise_g_term(score, t["cov"][keep, 0], ngp)
    refs = {"raw dm_dg": raw, "dm_dg + noiseG": raw + nt}
    if len(sys.argv) > 4:
        d = physical_rows(sys.argv[4])
        if len(d) == len(t) and np.corrcoef(d["moments"][:, 0], t["moments"][:, 0])[0, 1] > 0.999:
            refs["deep galaxy dm_dg"] = np.asarray(d["dm_dg"][keep], np.float64)
        else:
            print("DEEP rows are not the same galaxies; skipped")
    print(f"{fpath}: {len(m)} templates, {np.sum(~np.isfinite(v).all((1, 2)))} non-finite v; "
          f"rms noise term / rms dm_dg (g1: f r 1 2 c) {np.round((nt[:, 0] / sc[:, 0]).std(0) / (raw[:, 0] / sc[:, 0]).std(0), 4)}")
    v = np.where(np.isfinite(v), v, 0.0)
    e = np.hypot(m[:, 2], m[:, 3]) / m[:, 1]
    grp = np.random.default_rng(0).integers(0, NG, len(m))
    rep = np.vstack([np.ones(NG), np.random.default_rng(1).multinomial(NG, np.full(NG, 1 / NG), 300)])
    b = lambda x, w: rep @ np.bincount(grp, x * w, NG)
    hdr = "".join(f"{k + ' slope':>24s}{'<dM1/dg1>':>13s}" for k in refs)
    for lab, idx, edges, col in (("Mf", 0, FB, m[:, 0]), ("Mr/Mf", 1, SB, m[:, 1] / m[:, 0]), ("|e|", 2, EB, e)):
        print(f"\nby {lab}  (x1e3; slope - 1 and mean ratio - 1)\n{'bin':>16s} {'n':>7s}{hdr}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            w = ((col >= lo) & (col < hi)).astype(float)
            cells = []
            for tr in refs.values():
                sl = b(np.sum(v / sc * tr / sc, (1, 2)), w) / b(np.sum((v / sc) ** 2, (1, 2)), w) - 1   # 0 if v = E[t | m]
                mr = b(v[:, 0, 2], w) / b(tr[:, 0, 2], w) - 1
                cells += [f"{1e3 * sl[0]:+9.1f}±{1e3 * sl[1:].std():<5.1f}", f"{1e3 * mr[0]:+7.1f}±{1e3 * mr[1:].std():<4.1f}"]
            print(f"{lo:>7g}-{hi:<8g} {int(w.sum()):>7d}" + "".join(f"{c:>24s}" if i % 2 == 0 else f"{c:>13s}" for i, c in enumerate(cells)))
