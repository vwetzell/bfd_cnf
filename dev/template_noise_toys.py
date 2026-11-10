"""Template-noise toys: is the size-ceiling m1 trend in the deconvolution, or in what the flow learns?  CPU, numpy.
(2026-10-18)  The fixed-condition targets give a ceiling trend with the bdg2d (noisy-template) flow and none with the
bdg2n (near-noiseless) flow, same targets and flags.  With the flow out of the loop, bias.py's target model is
    P(M|g) = J(M) INT p_t(m|g) / J(m) N(M; m, K(g)) dm,   K(g) = C_M - Sigma_t(g) (--deconvolve-templates --template-noise-g)
and p_t = J(m) x (copies' eq-36 sum), so the template J cancels: each template copy carries d2u N(X_t(u, g); 0, Sigma_X)
and is convolved with K.  Truth (eq. 35, noiseless copies of the SAME 1M galaxies as the fixed targets):
d2u N(X(u, g); 0, Sigma_X) J(M), M = m(u, g) + N(0, C_M).  Models, paired per galaxy (shared target/kernel noise z):
  exact  noiseless copies, kernel C_M                                        (the truth)
  t1x    toy 1: + Gaussian odd template noise N(0, <Sigma_X,tmpl>), one draw per galaxy shared by its copies, on X,
         antithetic +/- pairs.  (Gaussian EVEN template noise + kernel K(g) is N(0, C_M) exactly in every arm, so it
         is an identity and not run.)
  t2+/-  toy 2: copies of NOISY template images (copies build --template-noise 0.611 0.055, same galaxies; t2- the
         negated pixel field, TMPL_NOISE_SIGN=-1), lensed by their own derivatives, culled (Mf<0, Mr<0 or |e|>1 in
         >= 1% of copies), kernel K(g); t2 = their average (antithetic: odd orders in the template noise cancel)
<C_tmpl>, <Sigma_X,tmpl>, G: the production values (bdg2d templates, noiseG_bulgedisc_g2_bdg2d.npz).
Statistics as dev/target_noise_model.py: band mass/de1-dg, and the ceiling e1 flux d/dg1 E[e1 1(2.2 < Mr/Mf < c)] /
reference mass in Mf 2200-20000; each model over exact, paired jackknife over 32 galaxy chunks.  Diagnostic only.
Usage: [NGAL=n] [R=4] [SAVE=out.npz] python dev/template_noise_toys.py [NOISY_COPIES NEGATED_COPIES]   (none: toy 1 only)
"""
import os, sys
sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, bfd
from imsims.copies import lens_xy

D = "../bfd_cnf_imsims/data/"
CP0 = D + "copies_bulgedisc_g2_fixed_nl10.fits"
CP2 = [D + x for x in sys.argv[1:3]]
TMPL = D + "moments_bulgedisc_g2_bdg2d.fits"
H, R, NCH = 0.02, int(os.environ.get("R", 4)), 32
FLUX, REF = (2200.0, 20000.0), (1.5, 4.5)
EDGES = np.array([2.2, 2.6, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.8])
CEIL = [3.0, 3.1, 3.2, 3.3, 3.4, 3.5]
NB = len(EDGES) - 1
J = lambda m: 0.25 * (m[..., 1] ** 2 - m[..., 2] ** 2 - m[..., 3] ** 2)
ARMS = (1, -1, 0)


def stats(m, w):
    """per band: sum w, sum w e1; per ceiling: sum w, sum w e1 over 2.2 < s < c; last row: reference mass."""
    s, e1 = m[:, 1] / m[:, 0], m[:, 2] / m[:, 1]
    f = (m[:, 0] > FLUX[0]) & (m[:, 0] < FLUX[1])
    b = np.digitize(s, EDGES) - 1
    out = np.zeros((NB + len(CEIL) + 1, 2))
    for i in range(NB):
        k = f & (b == i)
        out[i] = w[k].sum(), (w[k] * e1[k]).sum()
    for j, c in enumerate(CEIL):
        k = f & (s > EDGES[0]) & (s < c)
        out[NB + j] = w[k].sum(), (w[k] * e1[k]).sum()
    out[-1, 0] = w[f & (s > REF[0]) & (s < REF[1])].sum()
    return out


def val(P, M, Z):
    band = np.stack([Z[:NB, 0] / Z[-1, 0], (P[:NB, 1] / P[:NB, 0] - M[:NB, 1] / M[:NB, 0]) / (2 * H)], 1)
    ceil = (P[NB:-1, 1] / P[-1, 0] - M[NB:-1, 1] / M[-1, 0]) / (2 * H)
    return np.concatenate([band.ravel(), ceil])


def log_nx(x, sx):
    """log N(x; 0, Sigma) for packed Sigma = [xx, xy, yy], up to a constant common to every model."""
    det = sx[0] * sx[2] - sx[1] ** 2
    q = (sx[2] * x[:, 0] ** 2 - 2 * sx[1] * x[:, 0] * x[:, 1] + sx[0] * x[:, 1] ** 2) / det
    return -0.5 * q - 0.5 * np.log(det)


def lens_m(c, g1):
    return np.asarray(c["moments"], np.float64) + g1 * c["dm_dg"][:, 0] + 0.5 * g1 ** 2 * c["d2m_dg2"][:, 0]


f0 = fitsio.FITS(CP0)
ng = int(os.environ.get("NGAL", 0)) or f0["GALAXIES"].get_nrows()
sx = np.asarray(f0["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f0["GALAXIES"].read_column("cov")[:1], np.float64))[0]
t = fitsio.read(TMPL, columns=["cov", "cov_odd"])
ct = np.asarray(bfd.MomentCovariance.bulkUnpack(np.asarray(t["cov"], np.float64)), np.float64).mean(0)
sxt = np.asarray(t["cov_odd"], np.float64).mean(0)
G = np.load(D + "noiseG_bulgedisc_g2_bdg2d.npz")["G"].astype(np.float64)
dsig_t = ct[0, 0] * (G[0] + G[0].T)                     # d Sigma_t / d g1  (bias.template_noise_g = minus this)
Lm = np.linalg.cholesky(cm)
Lk = {sg: np.linalg.cholesky(cm - ct - sg * H * dsig_t) for sg in ARMS}
print(f"C_tmpl/C_M (Mf) {ct[0, 0] / cm[0, 0]:.4f}, Sigma_X,t/Sigma_X (xx) {sxt[0] / sx[0]:.4f}; {ng} galaxies, R = {R}",
      flush=True)
rng = np.random.default_rng(7)
z = rng.standard_normal((ng, R, 5))                     # target / kernel noise, shared by every model
zx = rng.standard_normal((ng, R, 2)) @ np.linalg.cholesky(np.array([[sxt[0], sxt[1]], [sxt[1], sxt[2]]])).T

gb = [k * ng // NCH for k in range(NCH + 1)]
names = ["exact", "t1x"] + (["t2+", "t2-"] if CP2 else [])
mod = {k: np.zeros((NCH, 3, NB + len(CEIL) + 1, 2)) for k in names}


def add(name, ci, ai, m, lw, gal, L):
    """convolve weighted copies m (log weight lw, galaxy index gal) with kernel draws z L^T, R realisations."""
    w0 = np.where(np.isfinite(lw), np.exp(lw), 0.0)
    for r in range(R):
        M = m + z[gal, r] @ L.T
        mod[name][ci, ai] += stats(M, w0 * np.maximum(J(M), 0.0)) / R


FILES = [(fitsio.FITS(p), None) for p in [CP0] + CP2]
GALS = [f["COPIES"].read_column("gal") for f, _ in FILES]


def copies(k, ci):
    b = np.searchsorted(GALS[k], gb[ci:ci + 2])
    return FILES[k][0]["COPIES"].read(rows=np.arange(b[0], b[1]))


ncull = {}
for ci in range(NCH):
    c = copies(0, ci)
    gal = c["gal"].astype(np.int64)
    lda = np.log(c["da"])
    for ai, sg in enumerate(ARMS):
        m = lens_m(c, sg * H)
        x = lens_xy(c, np.array([sg * H, 0.0]))
        add("exact", ci, ai, m, lda + log_nx(x, sx), gal, Lm)
        for r in range(R):   # t1x: antithetic odd noise, +/- averaged, kernel C_M (even part is the identity)
            M = m + z[gal, r] @ Lm.T
            jm = np.maximum(J(M), 0.0)
            for sgn in (1, -1):
                lw = lda + log_nx(x + sgn * zx[gal, r], sx)
                mod["t1x"][ci, ai] += stats(M, np.where(np.isfinite(lw), np.exp(lw), 0.0) * jm) / (2 * R)
    for k, name in ((1, "t2+"), (2, "t2-")):
        if len(FILES) <= k:
            continue
        c = copies(k, ci)
        gal = c["gal"].astype(np.int64)
        m0 = np.asarray(c["moments"], np.float64)
        bad = (m0[:, 0] < 0) | (m0[:, 1] < 0) | (np.hypot(m0[:, 2], m0[:, 3]) > m0[:, 1])
        u, inv = np.unique(gal, return_inverse=True)
        fb = np.bincount(inv, bad) / np.bincount(inv)
        keep = fb[inv] < 0.01
        ncull[name] = ncull.get(name, 0) + int((fb >= 0.01).sum())
        c, gal = c[keep], gal[keep]
        for ai, sg in enumerate(ARMS):
            m = lens_m(c, sg * H)
            lw = np.log(c["da"]) + log_nx(lens_xy(c, np.array([sg * H, 0.0])), sx)
            lw = np.where(J(m) > 0, lw, -np.inf)          # p_t / J(m): zero where the template J is not positive
            add(name, ci, ai, m, lw, gal, Lk[sg])
    print(f"  chunk {ci + 1}/{NCH}", file=sys.stderr, flush=True)
print(f"culled templates: {ncull}", flush=True)
if CP2:
    mod["t2"] = 0.5 * (mod["t2+"] + mod["t2-"])
    names.append("t2")


def paired(a, b):
    A, Bt = a.sum(0), b.sum(0)
    v = val(*A) / val(*Bt)
    jk = np.array([val(*(A - a[i])) / val(*(Bt - b[i])) for i in range(NCH)])
    return v, val(*A), np.sqrt((NCH - 1) / NCH * ((jk - jk.mean(0)) ** 2).sum(0)), jk


res = {k: paired(mod[k], mod["exact"]) for k in names[1:]}
if os.environ.get("SAVE"):
    np.savez(os.environ["SAVE"], **mod)
ex = val(*mod["exact"].sum(0))
print(f"\nmodel / exact, paired jackknife over {NCH} galaxy chunks; Mf {FLUX}, H = {H}")
print(f"{'Mr/Mf band':>11s} {'frac exact':>10s} " + " ".join(f"{'frac ' + k:>17s}" for k in res)
      + f" {'de1/dg exact':>12s} " + " ".join(f"{'de1/dg ' + k:>17s}" for k in res))
for b in range(NB):
    print(f"{EDGES[b]:>5.2f}-{EDGES[b + 1]:<5.2f} {ex[2 * b]:>10.5f} "
          + " ".join(f"{v[2 * b]:>8.4f}+/-{e[2 * b]:.4f}" for v, _, e, _ in res.values())
          + f" {ex[2 * b + 1]:>12.4f} " + " ".join(f"{v[2 * b + 1]:>8.4f}+/-{e[2 * b + 1]:.4f}" for v, _, e, _ in res.values()))
print(f"\n{'ceiling':>8s} {'e1 flux exact':>13s} " + " ".join(f"{k:>17s}" for k in res))
for j, c in enumerate(CEIL):
    k = 2 * NB + j
    print(f"{c:>8.2f} {ex[k]:>13.5f} " + " ".join(f"{v[k]:>8.4f}+/-{e[k]:.4f}" for v, _, e, _ in res.values()))
k5 = 2 * NB + len(CEIL) - 1
print(f"\nmodel/exact ratio at each ceiling minus at 3.5 (paired jackknife):")
print(f"{'ceiling':>8s} " + " ".join(f"{k:>18s}" for k in res))
for j, c in enumerate(CEIL[:-1]):
    out = []
    for v, _, _, jk in res.values():
        d = jk[:, 2 * NB + j] - jk[:, k5]
        out.append(f"{v[2 * NB + j] - v[k5]:>+9.4f}+/-{np.sqrt((NCH - 1) / NCH * ((d - d.mean()) ** 2).sum()):.4f}")
    print(f"{c:>8.2f} " + " ".join(f"{o:>18s}" for o in out))
