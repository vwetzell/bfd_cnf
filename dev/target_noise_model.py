"""Does BFD's noisy-target model (paper eq. 35-36) reproduce rendered noisy targets at the size edge?  CPU, no flow.
(2026-10-17)  The fixed-condition desv run (dev/desv_fixed.sh) kept the real-desv size-ceiling dependence that the
closed loop (flow as truth) lacks, so the gap is between rendered images and the model: either (1) the target noise
model -- recentred noisy moments = J(M) SUM_u d2u N(X(u); 0, Sigma_X) N(M - m(u); C_M) -- or (2) the template-noise
deconvolution.  This tests (1) alone, with the TRUE galaxies: shifted copies of the same 1M noiseless galaxies as
targets_*_1m_desv_fixed (copies build --seed 3 --noise-sigma 2.289 --sigma-range 1.0, no template noise; row aligned,
checked), each copy lensed to g1 = +/-0.02, 0 by its own dm_dg/d2m_dg2 (X lensed in log_weights), weight
d2u N(X(u,g); 0, Sigma_X) |J(m(u,g) + n)| with R even-noise realisations n ~ N(0, C_M) per galaxy (shared by its copies
and the three arms).  Diagnostic only (noiseless truth, never a flow input).
Compared with the rendered noisy targets of the same galaxies (each arm's own badcenter rows dropped), paired
jackknife over galaxy chunks:
  frac_b     band mass at g = 0 over the Mr/Mf 1.5-4.5 mass, inside Mf 2200-20000
  de1/dg_b   band-conditional d<e1>/dg1
  ceiling c  d/dg1 E[e1 1(2.2 < Mr/Mf < c)] / reference mass -- the e1 flux the size windows' selection terms integrate
Two model normalisations: 'exact' (eq. 35 as written; each galaxy's mass is its detection integral) and 'unit'
(each galaxy, realisation and arm self-normalised to one detection).
Usage: [NGAL=n] [SAVE=out.npz] python dev/target_noise_model.py [COPIES] [TARGET_TAG]   (defaults copies_bulgedisc_g2_fixed_nl10.fits, desv_fixed)
"""
import os, sys
sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, bfd
from imsims.copies import log_weights

D = "../bfd_cnf_imsims/data/"
CP = D + (sys.argv[1] if len(sys.argv) > 1 else "copies_bulgedisc_g2_fixed_nl10.fits")
TAG = sys.argv[2] if len(sys.argv) > 2 else "desv_fixed"
H, R, NCH = 0.02, int(os.environ.get("R", 4)), 32
FLUX, REF = (2200.0, 20000.0), (1.5, 4.5)
EDGES = np.array([2.2, 2.6, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.8])
CEIL = [3.0, 3.1, 3.2, 3.3, 3.4, 3.5]
NB = len(EDGES) - 1
J = lambda m: 0.25 * (m[..., 1] ** 2 - m[..., 2] ** 2 - m[..., 3] ** 2)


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


f = fitsio.FITS(CP)
gal = f["COPIES"].read_column("gal")
ng = int(os.environ.get("NGAL", 0)) or f["GALAXIES"].get_nrows()   # env NGAL: first NGAL galaxies only
gal = gal[:np.searchsorted(gal, ng)]
sx = np.asarray(f["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f["GALAXIES"].read_column("cov")[:1], np.float64))[0]
L = np.linalg.cholesky(cm)
gb = [k * ng // NCH for k in range(NCH + 1)]             # galaxy-index chunk edges: the same for any copies file
bounds = [int(x) for x in np.searchsorted(gal, gb)]     # copies are sorted by gal
rng = np.random.default_rng(7)
eps = (rng.standard_normal((ng, R, 5)) @ L.T)           # even-moment noise per galaxy and realisation
mod = {k: np.zeros((NCH, 3, NB + len(CEIL) + 1, 2)) for k in ("exact", "unit")}
for ci, (i0, i1) in enumerate(zip(bounds[:-1], bounds[1:])):
    c = f["COPIES"].read(rows=np.arange(i0, i1))
    m0 = np.asarray(c["moments"], np.float64)
    _, inv = np.unique(c["gal"], return_inverse=True); n_g = int(inv.max()) + 1
    for ai, sg in enumerate((1, -1, 0)):
        g = np.array([sg * H, 0.0])
        ml = m0 + g[0] * c["dm_dg"][:, 0] + 0.5 * g[0] ** 2 * c["d2m_dg2"][:, 0]
        lw0 = log_weights(c, sx, g=g) - np.log(np.abs(J(m0)))   # d2u N(X(u, g); 0, Sigma_X), |J| replaced below
        w0 = np.where(np.isfinite(lw0), np.exp(lw0), 0.0)
        for r in range(R):
            M = ml + eps[c["gal"], r]
            w = w0 * np.maximum(J(M), 0.0)                      # eq. 35: J on the noisy recentred moments
            mod["exact"][ci, ai] += stats(M, w) / R
            tot = np.bincount(inv, weights=w, minlength=n_g)
            mod["unit"][ci, ai] += stats(M, np.where(tot[inv] > 0, w / tot[inv], 0.0)) / R
    print(f"  chunk {ci + 1}/{NCH}: copies {i1}/{len(gal)}", file=sys.stderr, flush=True)

tgt = np.zeros((NCH, 3, NB + len(CEIL) + 1, 2))
for ai, arm in enumerate(("g1p02", "g1m02", "g0")):
    t = fitsio.read(f"{D}targets_bdg2_{arm}_1m_{TAG}.fits", columns=["moments", "badcenter"], rows=np.arange(ng))
    ok = ~t["badcenter"].astype(bool)
    for ci in range(NCH):
        k = np.arange(gb[ci], gb[ci + 1]); k = k[ok[k]]
        tgt[ci, ai] = stats(np.asarray(t["moments"][k], np.float64), np.ones(len(k)))
    print(f"targets {arm}: {(~ok).sum()} badcenter dropped", flush=True)


def paired(a, b):
    """ratio val(a)/val(b) with a leave-one-chunk-out jackknife over the SAME galaxy chunks."""
    A, Bt = a.sum(0), b.sum(0)
    v = val(*A) / val(*Bt)
    jk = np.array([val(*(A - a[i])) / val(*(Bt - b[i])) for i in range(NCH)])
    return v, val(*A), val(*Bt), np.sqrt((NCH - 1) / NCH * ((jk - jk.mean(0)) ** 2).sum(0)), jk


print(f"\n{CP} (R = {R} noise realisations per galaxy) vs rendered targets_*_1m_{TAG}; Mf {FLUX}, H = {H}; "
      f"ratio = model / targets, paired jackknife over {NCH} galaxy chunks")
res = {k: paired(mod[k], tgt) for k in mod}
if os.environ.get("SAVE"):
    np.savez(os.environ["SAVE"], tgt=tgt, **mod)
print(f"{'Mr/Mf band':>11s} {'frac tgt':>9s} " + " ".join(f"{'frac ' + k:>17s}" for k in res)
      + f" {'de1/dg tgt':>11s} " + " ".join(f"{'de1/dg ' + k:>17s}" for k in res))
for b in range(NB):
    t0, t1 = res["exact"][2][2 * b], res["exact"][2][2 * b + 1]
    print(f"{EDGES[b]:>5.2f}-{EDGES[b + 1]:<5.2f} {t0:>9.5f} "
          + " ".join(f"{v[2 * b]:>8.4f}+/-{e[2 * b]:.4f}" for v, _, _, e, _ in res.values())
          + f" {t1:>11.4f} " + " ".join(f"{v[2 * b + 1]:>8.4f}+/-{e[2 * b + 1]:.4f}" for v, _, _, e, _ in res.values()))
print(f"\n{'ceiling':>8s} {'e1 flux tgt':>12s} " + " ".join(f"{k:>17s}" for k in res))
for j, c in enumerate(CEIL):
    k = 2 * NB + j
    print(f"{c:>8.2f} {res['exact'][2][k]:>12.5f} " + " ".join(f"{v[k]:>8.4f}+/-{e[k]:.4f}" for v, _, _, e, _ in res.values()))
v, _, _, _, jk = res["exact"]
k5 = 2 * NB + len(CEIL) - 1
print(f"\nexact model/targets ratio at each ceiling minus at 3.5 (paired jackknife):")
for j, c in enumerate(CEIL[:-1]):
    d = jk[:, 2 * NB + j] - jk[:, k5]
    print(f"{c:>8.2f} {v[2 * NB + j] - v[k5]:>+9.4f} +/- {np.sqrt((NCH - 1) / NCH * ((d - d.mean()) ** 2).sum()):.4f}")
