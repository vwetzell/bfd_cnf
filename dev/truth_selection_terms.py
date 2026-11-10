"""DIAGNOSTIC: true selection terms for the fixed-condition targets, and which flow's terms carry the ceiling trend.
(2026-10-18)  dev/swap_sel_terms.py put the bdg2d-vs-bdg2n size-ceiling gap entirely in the flows' selection terms.
Here P_s, Q_s1, R_s11 come from copies of the SAME 1M galaxies as the fixed targets, through bias.py's own
window_prob (taper 0.05 150, --window-jacobian full) on the g1 stencil (0, +/-h), h = 0.005, global self-normalised
at each stencil point (a flow's density is normalised at every g):
  exact  noiseless copies, kernel C_M                         (the truth)
  t2     noisy-template copies (+ and negated pixel field, averaged), culled as the toys, kernel C_M - <C_tmpl>
         (bdg2d's: what --deconvolve-templates gives the selection terms; noise G leaves the (Mf, Mr) block alone)
Copy weight d2u J(m(u, g)) N(X(u, g); 0, Sigma_X) -- p(m|g) as the flow models it; window_prob's full J restores
J(M)/J(m).  Each run's targets (A, B) are then re-solved per window with each set of terms (isotropic: R_s22 = R_s11,
R_s12 = Q_s2 = 0) and N_ns from that run's solve log.  Jackknife over 32 galaxy chunks for the copies' terms.
Usage: PYTHONPATH=. JAX_PLATFORMS=cpu python dev/truth_selection_terms.py PQR_A LOGDIR_A PQR_B LOGDIR_B
"""
import re, sys
sys.path.insert(0, "."); sys.path.insert(0, "../bfd_cnf_imsims")
import numpy as np, fitsio, jax, jax.numpy as jnp, bfd
import bias as B
from imsims.copies import lens_xy, log_jacobian

D = "../bfd_cnf_imsims/data/"
H, NCH, SUB = 0.005, 32, 262144
B.WINDOW_TAPER = (0.05, 150.0)
WIN = {"sel20k": ((2.2, 3.5), (2200, 20000)), **{f"sz{c}": ((2.2, int(c) / 10), (2200, 20000)) for c in ("34", "33", "32", "31", "30")},
       "fl3k": ((2.2, 3.5), (3000, 20000)), "cv6win": ((2.2, 3.2), (3000, 20000))}
STENCIL = (0.0, H, -H)
runs = [(sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])]

f0 = fitsio.FITS(D + "copies_bulgedisc_g2_fixed_nl10.fits")
sx = np.asarray(f0["GALAXIES"].read_column("cov_odd")[0], np.float64)
cm = bfd.MomentCovariance.bulkUnpack(np.asarray(f0["GALAXIES"].read_column("cov")[:1], np.float64))[0]
ct = B.template_cov(D + "moments_bulgedisc_g2_bdg2d.fits")
SRC = {"exact": (["copies_bulgedisc_g2_fixed_nl10.fits"], cm),
       "t2": (["copies_bulgedisc_g2_fixed_tn10.fits", "copies_bulgedisc_g2_fixed_tn10m.fits"], cm - ct)}


def make_F(k):
    kk = jnp.asarray(k, jnp.float32)
    return jax.jit(lambda m: jnp.stack([B.window_prob(m, kk, size, flux) for size, flux in WIN.values()]))


S = {k: np.zeros((NCH, len(STENCIL), len(WIN))) for k in SRC}
NBAD = {k: 0 for k in SRC}
W = {k: np.zeros((NCH, len(STENCIL))) for k in SRC}
for name, (files, kern) in SRC.items():
    F = make_F(kern)
    for fn in files:
        f = fitsio.FITS(D + fn)
        gal = f["COPIES"].read_column("gal")
        ng = int(gal.max()) + 1
        gb = np.searchsorted(gal, [k * ng // NCH for k in range(NCH + 1)])
        for ci in range(NCH):
            c = f["COPIES"].read(columns=["gal", "moments", "xy", "da", "dm_dg", "d2m_dg2", "dxy_dg", "d2xy_dg2"],
                                 rows=np.arange(gb[ci], gb[ci + 1]))
            if name != "exact":   # cull rule, as dev/template_noise_toys.py
                m0 = np.asarray(c["moments"], np.float64)
                bad = (m0[:, 0] < 0) | (m0[:, 1] < 0) | (np.hypot(m0[:, 2], m0[:, 3]) > m0[:, 1])
                _, inv = np.unique(c["gal"], return_inverse=True)
                c = c[(np.bincount(inv, bad) / np.bincount(inv))[inv] < 0.01]
            for si, g1 in enumerate(STENCIL):
                ml = np.asarray(c["moments"], np.float64) + g1 * c["dm_dg"][:, 0] + 0.5 * g1 * g1 * c["d2m_dg2"][:, 0]
                x = lens_xy(c, np.array([g1, 0.0]))
                det = sx[0] * sx[2] - sx[1] ** 2
                lw = (np.log(c["da"]) + log_jacobian(ml)
                      - 0.5 * (sx[2] * x[:, 0] ** 2 - 2 * sx[1] * x[:, 0] * x[:, 1] + sx[0] * x[:, 1] ** 2) / det)
                w = np.where(np.isfinite(lw), np.exp(lw), 0.0)
                Fv = np.concatenate([np.asarray(F(jnp.asarray(ml[j:j + SUB], jnp.float32)), np.float64)
                                     for j in range(0, len(ml), SUB)], axis=1)
                bad = ~np.isfinite(Fv).all(0) & (w > 0)   # bias.py drops non-finite selection draws the same way
                w = np.where(bad, 0.0, w)
                NBAD[name] += int(bad.sum())
                W[name][ci, si] += w.sum()
                S[name][ci, si] += (np.where(w > 0, Fv, 0.0) * w).sum(1)
            print(f"  {name} {fn} chunk {ci + 1}/{NCH}", file=sys.stderr, flush=True)
print(f"non-finite window_prob copies dropped (copy x stencil): {NBAD}", flush=True)
np.savez("logs/desv/truth_selection_terms_sums.npz", **{f"S_{k}": v for k, v in S.items()}, **{f"W_{k}": v for k, v in W.items()})


def terms(S_, W_):
    P = S_ / W_[:, None]
    return P[0], (P[1] - P[2]) / (2 * H), (P[1] - 2 * P[0] + P[2]) / H ** 2


num = r"([-+]?[\d.]+(?:e[-+]?\d+)?)"
Z, K = [], []
for pqr, _ in runs:
    z = np.load(pqr); qr = {a: (z[f"{a}_q"], z[f"{a}_r"]) for a in ("plus", "minus")}
    fi, sa = B.sane_targets(qr); Z.append((z, qr)); K.append(fi & sa)
keep = K[0] & K[1]
setup = []
for (pqr, logs), (z, qr) in zip(runs, Z):
    q = {a: (qr[a][0][keep], qr[a][1][keep]) for a in qr}; st = {}
    for nm, (sz, fl) in WIN.items():
        t = open(f"{logs}/solve_{nm}_sd0.log").read()
        ft = (float(re.search(r"P_s = " + num, t)[1]), float(re.search(r"Q_s = \(" + num, t)[1]),
              float(re.search(r"R_s = \[\[" + num, t)[1]))
        n = list(map(int, re.search(r"excluded \(drives the correction\): plus (\d+), minus (\d+)", t).groups()))
        st[nm] = (tuple(B.window_mask(z[f"obs_{a}"], sz, fl)[keep] for a in ("plus", "minus")), n, ft)
    setup.append((q, st))


def m1(i, nm, ps, qs, rs):
    q, st = setup[i]
    sel, n, _ = st[nm]
    t = (ps, np.array([qs, 0.0]), np.array([[rs, 0.0], [0.0, rs]]))
    return B.bias(q["plus"][0], q["plus"][1], q["minus"][0], q["minus"][1], 0.02, sel=sel, ns=((n[0],) + t, (n[1],) + t))[0]


err = lambda v: np.sqrt((NCH - 1) / NCH * ((v - v.mean(0)) ** 2).sum(0))
tt = {k: terms(S[k].sum(0), W[k].sum(0)) for k in SRC}
tj = {k: [terms(S[k].sum(0) - S[k][i], W[k].sum(0) - W[k][i]) for i in range(NCH)] for k in SRC}
print(f"\nselection terms (h = {H}, taper {B.WINDOW_TAPER}, jac full); copies' errors = jackknife over {NCH} galaxy chunks")
print(f"{'window':8s} {'P_s A':>7s} {'P_s B':>7s} {'P_s exact':>9s} {'P_s t2':>7s}   {'R_s11 A':>9s} {'R_s11 B':>9s} "
      f"{'R_s11 exact':>17s} {'R_s11 t2':>17s}   {'Q_s1 exact':>10s} {'Q_s1 t2':>10s}")
for k, nm in enumerate(WIN):
    fa, fb = setup[0][1][nm][2], setup[1][1][nm][2]
    re_ = {s: err(np.array([j[2][k] for j in tj[s]])) for s in SRC}
    print(f"{nm:8s} {fa[0]:7.4f} {fb[0]:7.4f} {tt['exact'][0][k]:9.4f} {tt['t2'][0][k]:7.4f}   {fa[2]:+9.5f} {fb[2]:+9.5f} "
          f"{tt['exact'][2][k]:+9.5f}+/-{re_['exact']:.5f} {tt['t2'][2][k]:+9.5f}+/-{re_['t2']:.5f}   "
          f"{tt['exact'][1][k]:+10.2e} {tt['t2'][1][k]:+10.2e}")

print(f"\nm1 per window: targets of run A / B with flow A, flow B, exact and t2 selection terms; then window - sel20k")
res = {}
for i, lab in ((0, "A"), (1, "B")):
    for nm in WIN:
        fa, fb = setup[0][1][nm][2], setup[1][1][nm][2]
        k = list(WIN).index(nm)
        res[(lab, "flowA", nm)] = m1(i, nm, *fa)
        res[(lab, "flowB", nm)] = m1(i, nm, *fb)
        for s in SRC:
            res[(lab, s, nm)] = m1(i, nm, tt[s][0][k], tt[s][1][k], tt[s][2][k])
            res[(lab, s + "_jk", nm)] = np.array([m1(i, nm, j[0][k], j[1][k], j[2][k]) for j in tj[s]])
cols = ["flowA", "flowB", "exact", "t2"]
for lab in ("A", "B"):
    print(f"\ntargets {lab} ({runs[0 if lab == 'A' else 1][1]})")
    print(f"{'window':8s} " + " ".join(f"{c:>18s}" for c in cols) + "   (window - sel20k) " + " ".join(f"{c:>18s}" for c in cols))
    for nm in WIN:
        a = []
        b = []
        for c in cols:
            v = res[(lab, c, nm)]
            d = v - res[(lab, c, "sel20k")]
            if c in SRC:
                a.append(f"{v:+.5f}+/-{err(res[(lab, c + '_jk', nm)]):.5f}")
                b.append(f"{d:+.5f}+/-{err(res[(lab, c + '_jk', nm)] - res[(lab, c + '_jk', 'sel20k')]):.5f}")
            else:
                a.append(f"{v:+.5f}"); b.append(f"{d:+.5f}")
        print(f"{nm:8s} " + " ".join(f"{x:>18s}" for x in a) + "                    " + " ".join(f"{x:>18s}" for x in b))
