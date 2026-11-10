"""Is the shear stage's noise-G TARGET right at the faint size tail? (2026-11-09 night, FINAL_VALIDATION_RESULTS.md "What is
left in the corner": the stage captures 21% / 113% / 73% / 101% / 101% of the noise-G term across the faint row, and the
term jumps between adjacent size bins.)

bdg2w (template noise 0.611) and bdg2nw (0.093) are the SAME galaxies in the same order, so per template
    Delta = dm_dg(bdg2w) - dm_dg(bdg2nw)
is the noise part of the noisy templates' measured shear response (minus bdg2nw's own, (0.093/0.611)^2 = 2.3% as large).
The noise-G term models E[Delta | m_w] = G . grad log p_w(m_w) with the bulk's score.  Binned on the NOISY moments m_w,
per (Mf, Mr/Mf) cell: <Delta>/<dm_dg_w> (x1e-3, spin-2: M1 under g1 and M2 under g2 combined) against the same ratio
for the noise-G term (stage 2, GPU) and the shear stage's own prediction.
Usage: python dev/noiseg_empirical.py [SHEAR_FLOW]   (no flow: empirical side only, numpy; with a flow: + noise-G term
and the stage's own response, JAX)
"""
import sys

sys.path.insert(0, ".")
import numpy as np
import fitsio

D = "../bfd_cnf_imsims/data/"
cols = ["moments", "dm_dg", "cov"]
w = fitsio.read(D + "moments_bulgedisc_g2_bdg2w.fits", columns=cols)
nw = fitsio.read(D + "moments_bulgedisc_g2_bdg2nw.fits", columns=["dm_dg"])
m = w["moments"].astype(np.float64)
Dw, Dn = w["dm_dg"].astype(np.float64), nw["dm_dg"].astype(np.float64)
Mf, r = m[:, 0], m[:, 1] / m[:, 0]
FE, RE = [2200, 3500, 6000, 12000], [2.2, 2.4, 2.6, 2.8, 3.2, 3.5]
sel = (Mf > FE[0]) & (Mf < FE[-1]) & (r > RE[0]) & (r < RE[-1])
bf, br = np.digitize(Mf, FE) - 1, np.digitize(r, RE) - 1


def spin2(d):   # (n, 2, 5) -> per template the spin-2 response pair (dM1/dg1, dM2/dg2)
    return np.stack([d[:, 0, 2], d[:, 1, 3]], 1)


def ratio(num, den, k, nboot=200, seed=0):
    """1e3 <num>/<den> over templates k (both spin-2 slots pooled) and a bootstrap error."""
    a, b = num[k].ravel(), den[k].ravel()
    est = 1e3 * a.sum() / b.sum()
    rng = np.random.default_rng(seed)
    bs = [1e3 * a[i].sum() / b[i].sum() for i in (rng.integers(0, len(a), len(a)) for _ in range(nboot))]
    return est, np.std(bs)


extra = {}
if len(sys.argv) > 1:   # noise-G term and the shear stage's own response at the template points (GPU)
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import bulk
    import shear
    flow = bulk.load_flow(sys.argv[1], shear.load(D + "moments_bulgedisc_g2_bdg2w.fits")[0], key=jr.key(0), shear=True)
    idx = np.flatnonzero(sel)
    sc = np.concatenate([np.asarray(shear.bulk_score(flow, jnp.asarray(m[idx[i:i + 50000]])))
                         for i in range(0, len(idx), 50000)])
    ng = np.asarray(shear.noise_g_term(sc, np.asarray(w["cov"][idx, 0], np.float64), D + "noiseG_bulgedisc_g2_bdg2w.npz"))
    full = np.zeros_like(Dw)
    full[idx] = ng   # (n, 2, 5) if noise_g_term returns both shear components
    extra["noise-G term"] = spin2(full)
    print("noise-G term shape", ng.shape, flush=True)
    # the shear stage's own velocity at the noisy template point, in moments: m(g) = chart^-1(S^-1(S(chart(m), 0), g))
    bij = flow.bijection.bijection.bijections
    chart = bij[0]
    S = next(b for b in bij if type(b).__name__ == "ShearResponse")
    def vel(mi):
        u = S.transform(chart.transform(mi), jnp.zeros(2, mi.dtype))
        mg = lambda g: chart.inverse(S.inverse(u, g))
        return jax.jacfwd(mg)(jnp.zeros(2, mi.dtype)).T          # (2, 5): row a = dm/dg_a
    vf = jax.jit(jax.vmap(vel))
    us = np.concatenate([np.asarray(vf(jnp.asarray(m[idx[i:i + 20000]], jnp.float32)), np.float64)
                         for i in range(0, len(idx), 20000)])
    U = np.zeros_like(Dw); U[idx] = us
    extra["stage - nw"] = spin2(U) - spin2(Dn)
    extra["D0 - nw"] = spin2(Dw) + spin2(full) - spin2(Dn)
    extra["stage - D0"] = spin2(U) - spin2(Dw) - spin2(full)
    # bdg2nw's noise is bdg2w's field scaled by c (<(Mf_w - Mf_nw)^2/C_ff> = 0.7156 vs (1-c)^2 = 0.7187), so the
    # per-template noise-free response is (D_nw - c D_w)/(1 - c): the stage's error against the truth
    c_ = 0.1522
    extra["stage - oracle"] = spin2(U) - (spin2(Dn) - c_ * spin2(Dw)) / (1 - c_)
    extra["D0 - oracle"] = spin2(Dw) + spin2(full) - (spin2(Dn) - c_ * spin2(Dw)) / (1 - c_)

print("1e3 x <num> / <dm_dg_w>, spin-2 (dM1/dg1, dM2/dg2 pooled), binned on the NOISY moments; +- bootstrap")
print(f"{'cell':28s} {'n':>6s} {'Delta=w-nw':>14s} {'nw/w - 1':>14s}" + "".join(f" {k:>16s}" for k in extra))
S_w, S_n = spin2(Dw), spin2(Dn)
for i in range(len(FE) - 1):
    for j in range(len(RE) - 1):
        k = sel & (bf == i) & (br == j)
        if k.sum() < 50:
            continue
        e, s = ratio(S_w - S_n, S_w, k)
        line = f"Mf {FE[i]}-{FE[i + 1]} r {RE[j]}-{RE[j + 1]}".ljust(28) + f" {k.sum():6d} {e:+8.2f}+-{s:4.2f}"
        e2, s2 = ratio(S_n - S_w, S_w, k)
        line += f" {e2:+8.2f}+-{s2:4.2f}"
        for nm, v in extra.items():
            e3, s3 = ratio(v, S_w, k)
            line += f" {e3:+10.2f}+-{s3:4.2f}"
        print(line)
print("NOISEG EMPIRICAL DONE")
